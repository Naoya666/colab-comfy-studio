"""Background streaming executor, replayable cursor SSE buffer, checkpointing, and startup reconciliation for LLM assistant."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, AsyncIterator

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from .common import APIError
from .db import AssetRow, LlmGenerationRow, LlmStageRow, utc_isoformat, utcnow
from .gpu.repository import GpuJobRow, Repository
from .integrations.openai_compat import (
    LlmApiError,
    LlmCancelledError,
    get_llm_defaults,
    redact_llm_text,
    resolve_provider_runtime,
    stream_chat_completion_sync,
)
from .llm_image_prep import (
    MAX_IMAGE_BYTES,
    bind_llm_stages,
    delete_generation_thumbs,
    delete_llm_stage,
    encode_image_for_llm,
    enforce_payload_budget,
    make_thumb_bytes,
    persist_generation_thumb,
    read_bound_stage_bytes,
    sweep_llm_stages,
    unbind_llm_stages,
)
from .llm_presets import (
    get_preset,
    output_format_instruction,
    parse_llm_output,
    render_preset_messages,
    resolve_output_mode,
)
from .llm_workflow_context import build_moss_layout_context, build_workflow_context
from .reverse_stage import delete_stage as delete_reverse_stage
from .security import hash_request
from .storage import asset_path

log = logging.getLogger("studio.llm.runner")

MAX_WORKERS = 6
MAX_INFLIGHT = 24
RING_BUFFER_MAX_BYTES = 256 * 1024
MAX_SSE_CHUNK_BYTES = 16 * 1024
CHECKPOINT_CHAR_THRESHOLD = 1024
CHECKPOINT_INTERVAL_SECONDS = 2.0

_EXECUTOR = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="llm-gen")
_STATE_LOCK = threading.Lock()
_ACTIVE_STREAMS: dict[str, "_LiveStreamState"] = {}
_ACTIVE_FUTURES: dict[str, Future[None]] = {}

_IDEMPOTENCY_GUARD_LOCK = threading.Lock()
_IDEMPOTENCY_LOCKS: dict[tuple[str, str], list[Any]] = {}


@contextlib.contextmanager
def _idempotency_guard(owner_id: str, key: str):
    lk_key = (owner_id, key)
    with _IDEMPOTENCY_GUARD_LOCK:
        entry = _IDEMPOTENCY_LOCKS.get(lk_key)
        if entry is None:
            entry = [threading.Lock(), 0]
            _IDEMPOTENCY_LOCKS[lk_key] = entry
        entry[1] += 1
        lock = entry[0]
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
        with _IDEMPOTENCY_GUARD_LOCK:
            cur = _IDEMPOTENCY_LOCKS.get(lk_key)
            if cur is not None:
                cur[1] -= 1
                if cur[1] <= 0:
                    _IDEMPOTENCY_LOCKS.pop(lk_key, None)


class _LiveStreamState:
    def __init__(self, generation_id: str, owner_id: str) -> None:
        self.generation_id = generation_id
        self.owner_id = owner_id
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.done_event = threading.Event()
        self.seq = 0
        self.ring: deque[tuple[int, str, dict[str, Any], int]] = deque()
        self.ring_bytes = 0
        self.evicted = False
        self.state = "running"
        self.raw_output = ""
        self.thinking = ""
        self.parsed: dict[str, Any] = {
            "positive": "",
            "negative": "",
            "json_output": None,
            "json_schema_warnings": [],
            "fallback_used": False,
            "parse_warning": "",
        }
        self.usage: dict[str, int] | None = None
        self.truncated = False
        self.duration_ms = 0
        self.error_code = ""
        self.error_message = ""
        self.warnings: list[str] = []

    def push(self, event_type: str, payload: dict[str, Any]) -> int:
        encoded_size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        with self.lock:
            self.seq += 1
            seq = self.seq
            self.ring.append((seq, event_type, payload, encoded_size))
            self.ring_bytes += encoded_size
            while self.ring_bytes > RING_BUFFER_MAX_BYTES and len(self.ring) > 1:
                _, _, _, dropped = self.ring.popleft()
                self.ring_bytes -= dropped
                self.evicted = True
            return seq

    def append_delta(self, field: str, event_type: str, piece: str) -> int:
        payload = {"delta": piece}
        encoded_size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        with self.lock:
            if field == "thinking":
                self.thinking += piece
            else:
                self.raw_output += piece
            self.seq += 1
            seq = self.seq
            self.ring.append((seq, event_type, payload, encoded_size))
            self.ring_bytes += encoded_size
            while self.ring_bytes > RING_BUFFER_MAX_BYTES and len(self.ring) > 1:
                _, _, _, dropped = self.ring.popleft()
                self.ring_bytes -= dropped
                self.evicted = True
            return seq

    def snapshot_payload(self) -> tuple[int, dict[str, Any]]:
        with self.lock:
            return self.seq, {
                "seq": self.seq,
                "generation_id": self.generation_id,
                "state": self.state,
                "thinking": self.thinking,
                "raw_output": self.raw_output,
                "parsed": dict(self.parsed),
                "usage": dict(self.usage) if self.usage else None,
                "truncated": self.truncated,
                "duration_ms": self.duration_ms,
                "error_code": self.error_code,
                "error_message": self.error_message,
                "warnings": list(self.warnings),
            }

    def can_replay_after(self, after_seq: int) -> bool:
        with self.lock:
            if after_seq < 0 or after_seq > self.seq:
                return False
            if after_seq == self.seq:
                return True
            if not self.ring:
                return False
            oldest_seq = self.ring[0][0]
            return after_seq >= oldest_seq - 1

    def read_after(self, after_seq: int) -> list[tuple[int, str, dict[str, Any]]]:
        with self.lock:
            return [(s, t, p) for s, t, p, _ in self.ring if s > after_seq]


def _update_generation_if_running(
    store, owner_id: str, generation_id: str, patch: dict[str, Any]
) -> dict[str, Any] | None:
    """Atomically update an llm_generations row only while its DB state is still 'running'."""
    with store.db_lock():
        with store.Session.begin() as session:
            store.begin_immediate(session)
            row = session.scalar(
                select(LlmGenerationRow).where(
                    LlmGenerationRow.id == generation_id,
                    LlmGenerationRow.owner_id == owner_id,
                )
            )
            if row is None or row.state != "running":
                return None
            row.data = {**(row.data or {}), **dict(patch)}
            if "state" in patch:
                row.state = patch["state"]
            if "project_id" in patch:
                row.project_id = patch["project_id"]
            row.version += 1
            row.updated_at = utcnow()
            session.flush()
            return store._row(row)


def _split_utf8_chunks(text: str, max_bytes: int = MAX_SSE_CHUNK_BYTES) -> list[str]:
    if not text:
        return []
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_bytes = 0
    for ch in text:
        b = len(ch.encode("utf-8"))
        if cur and cur_bytes + b > max_bytes:
            chunks.append("".join(cur))
            cur = [ch]
            cur_bytes = b
        else:
            cur.append(ch)
            cur_bytes += b
    if cur:
        chunks.append("".join(cur))
    return chunks


def _public_generation(row: dict[str, Any], *, include_detail: bool = False) -> dict[str, Any]:
    attached = []
    for idx, img in enumerate(row.get("attached_images") or []):
        if not isinstance(img, dict):
            continue
        attached.append(
            {
                "index": idx,
                "label": str(img.get("label") or f"图{idx + 1}"),
                "source": str(img.get("source") or "stage"),
                "asset_id": img.get("asset_id"),
                "width": img.get("width"),
                "height": img.get("height"),
                "has_thumb": bool(img.get("thumb_relpath")),
                "thumb_url": f"/api/llm/generations/{row['id']}/thumbs/{idx}" if img.get("thumb_relpath") else None,
            }
        )
    summary: dict[str, Any] = {
        "id": row["id"],
        "project_id": row.get("project_id"),
        "state": str(row.get("state") or "running"),
        "workflow_id": row.get("workflow_id"),
        "workflow_key": str(row.get("workflow_key") or ""),
        "workflow_version": str(row.get("workflow_version") or ""),
        "workflow_title": str(row.get("workflow_title") or ""),
        "dialect": str(row.get("dialect") or "natural"),
        "effective_slots": row.get("effective_slots") or {},
        "provider_id": row.get("provider_id"),
        "provider_version": row.get("provider_version"),
        "provider_name": str(row.get("provider_name") or ""),
        "canonical_target": str(row.get("canonical_target") or ""),
        "model": str(row.get("model") or ""),
        "preset_id": str(row.get("preset_id") or ""),
        "preset_name": str(row.get("preset_name") or ""),
        "output_mode": str(row.get("output_mode") or "single"),
        "parent_generation_id": row.get("parent_generation_id"),
        "user_input": str(row.get("user_input") or ""),
        "attached_images": attached,
        "parsed": row.get("parsed")
        or {
            "positive": "",
            "negative": "",
            "json_output": None,
            "json_schema_warnings": [],
            "fallback_used": False,
            "parse_warning": "",
        },
        "usage": row.get("usage"),
        "truncated": bool(row.get("truncated", False)),
        "duration_ms": int(row.get("duration_ms") or 0),
        "error_code": str(row.get("error_code") or ""),
        "error_message": str(row.get("error_message") or ""),
        "warnings": list(row.get("warnings") or []),
        "started_at": row.get("started_at"),
        "finished_at": row.get("finished_at"),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
    }
    if include_detail:
        summary["raw_output"] = str(row.get("raw_output") or "")
        summary["thinking"] = str(row.get("thinking") or "")
        summary["rendered_messages_preview"] = list(row.get("rendered_messages_preview") or [])
        summary["last_seq"] = int(row.get("last_seq") or 0)
        summary["checkpoint_at"] = row.get("checkpoint_at")
    return summary


def _find_by_idempotency(store, owner_id: str, idempotency_key: str) -> dict[str, Any] | None:
    with store.db_lock(), store.Session() as session:
        row = session.scalar(
            select(LlmGenerationRow).where(
                LlmGenerationRow.owner_id == owner_id,
                LlmGenerationRow.idempotency_key == idempotency_key,
            )
        )
        return store._row(row) if row is not None else None


def _rollback_unlaunched_generation(store, owner_id: str, generation_id: str, stage_ids: list[str]) -> None:
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        unbind_llm_stages(session, owner_id, generation_id, stage_ids)
        row = session.get(LlmGenerationRow, generation_id)
        if row is not None and row.owner_id == owner_id:
            session.delete(row)
    delete_generation_thumbs(owner_id, generation_id)


def _enforce_retention(store, owner_id: str) -> None:
    try:
        defaults = get_llm_defaults(store, owner_id)
        limit = int(defaults.get("retention_max_generations") or 500)
        rows = store.list("llm_generations", owner_id)
        terminal = [r for r in rows if r.get("state") in {"completed", "cancelled", "failed"}]
        if len(terminal) <= limit:
            return
        for old in terminal[limit:]:
            try:
                store.delete("llm_generations", old["id"], owner_id)
                delete_generation_thumbs(owner_id, old["id"])
            except Exception:
                continue
    except Exception:
        pass


def _execute_generation(
    store,
    owner_id: str,
    generation_id: str,
    live: _LiveStreamState,
    runtime_ctx: dict[str, Any],
) -> None:
    started_mono = time.monotonic()
    stage_ids: list[str] = list(runtime_ctx["stage_ids"])
    provider_id: str = runtime_ctx["provider_id"]
    expected_version: int = runtime_ctx["expected_provider_version"]
    expected_target: str = runtime_ctx["expected_target"]
    model: str = runtime_ctx["model"]
    preset: dict[str, Any] = runtime_ctx["preset"]
    resolved_mode: str = runtime_ctx["resolved_mode"]
    effective_slots: dict[str, Any] = runtime_ctx["effective_slots"]
    macros: dict[str, str] = runtime_ctx["macros"]
    attached_specs: list[dict[str, Any]] = runtime_ctx["attached_specs"]
    image_max_edge: int = runtime_ctx["image_max_edge"]
    image_jpeg_quality: int = runtime_ctx["image_jpeg_quality"]

    secrets_for_redact: list[str] = []
    prefill_text = ""

    def _cleanup_stages() -> None:
        for sid in stage_ids:
            with contextlib.suppress(Exception):
                delete_llm_stage(store, owner_id, sid, generation_id=generation_id)

    def _finish_db(
        final_state: str,
        *,
        raw_output: str,
        thinking: str,
        parsed: dict[str, Any],
        usage: dict[str, int] | None,
        truncated: bool,
        warnings: list[str],
        error_code: str = "",
        error_message: str = "",
        rendered_preview: list[dict[str, Any]] | None = None,
        attached_meta: list[dict[str, Any]] | None = None,
    ) -> None:
        duration_ms = int((time.monotonic() - started_mono) * 1000)
        finished_iso = utc_isoformat(utcnow())
        with live.lock:
            live.state = final_state
            live.raw_output = raw_output
            live.thinking = thinking
            live.parsed = parsed
            live.usage = usage
            live.truncated = truncated
            live.duration_ms = duration_ms
            live.error_code = error_code
            live.error_message = error_message
            live.warnings = list(warnings)
            last_seq = live.seq

        patch: dict[str, Any] = {
            "state": final_state,
            "raw_output": raw_output,
            "thinking": thinking,
            "parsed": parsed,
            "usage": usage,
            "truncated": truncated,
            "duration_ms": duration_ms,
            "error_code": error_code,
            "error_message": error_message,
            "warnings": list(warnings),
            "last_seq": last_seq + 1,
            "finished_at": finished_iso,
        }
        if rendered_preview is not None:
            patch["rendered_messages_preview"] = rendered_preview
        if attached_meta is not None:
            patch["attached_images"] = attached_meta

        updated = None
        with contextlib.suppress(Exception):
            updated = _update_generation_if_running(store, owner_id, generation_id, patch)
        if updated is None:
            # Already transitioned to a terminal state (e.g. cancelled concurrently); do not overwrite or emit conflicting terminal event.
            live.done_event.set()
            return

        event_type = (
            "done"
            if final_state == "completed"
            else ("cancelled" if final_state == "cancelled" else "error")
        )
        live.push(
            event_type,
            {
                "generation_id": generation_id,
                "state": final_state,
                "parsed": parsed,
                "thinking": thinking,
                "raw_output": raw_output,
                "usage": usage,
                "truncated": truncated,
                "duration_ms": duration_ms,
                "error_code": error_code,
                "error_message": error_message,
                "warnings": list(warnings),
            },
        )
        live.done_event.set()

    try:
        if live.cancel_event.is_set():
            raise LlmCancelledError()

        # Second verification of provider target & version right before sending upstream
        provider = store.get("llm_providers", provider_id, owner_id)
        if (
            not provider
            or provider.get("state") != "enabled"
            or int(provider.get("version") or 0) != expected_version
            or str(provider.get("canonical_target") or "") != expected_target
        ):
            raise APIError("LLM_PROVIDER_CHANGED", "渠道配置已在排队期间发生变更，已中止本次发送", 409)

        endpoint, api_key, extra_headers = resolve_provider_runtime(provider)
        if api_key:
            secrets_for_redact.append(api_key)
        secrets_for_redact.extend(extra_headers.values())

        # Prepare attached images (encode to JPEG data URL + persist 400px EXIF-free WebP thumbs)
        encoded_images: list[dict[str, str]] = []
        attached_meta: list[dict[str, Any]] = []
        for idx, spec in enumerate(attached_specs):
            if live.cancel_event.is_set():
                raise LlmCancelledError()
            source = spec["source"]
            label = spec["label"]
            if source == "stage":
                raw_bytes, staged_thumb = read_bound_stage_bytes(store, owner_id, spec["stage_id"], generation_id)
                thumb_bytes = staged_thumb if staged_thumb else make_thumb_bytes(raw_bytes)
                data_url, w, h = encode_image_for_llm(
                    raw_bytes, max_edge=image_max_edge, jpeg_quality=image_jpeg_quality
                )
                relpath = persist_generation_thumb(owner_id, generation_id, idx, thumb_bytes)
                encoded_images.append({"label": label, "data_url": data_url})
                attached_meta.append(
                    {
                        "label": label,
                        "source": "stage",
                        "stage_id": spec["stage_id"],
                        "asset_id": None,
                        "thumb_relpath": relpath,
                        "width": w,
                        "height": h,
                    }
                )
            else:  # asset or workflow_ref (backed by AssetRow)
                asset = store.get("assets", spec["asset_id"], owner_id)
                if not asset:
                    raise APIError("LLM_ASSET_UNAVAILABLE", "所选参考图片已不存在", 410)
                if not str(asset.get("mime") or "").lower().startswith("image/"):
                    raise APIError("LLM_IMAGE_INVALID", "所选素材不是图片文件", 422)
                fp = asset_path(asset)
                if not fp.is_file():
                    raise APIError("LLM_ASSET_UNAVAILABLE", "所选参考图片本地文件不可读取", 410)
                with fp.open("rb") as fh:
                    raw_bytes = fh.read(MAX_IMAGE_BYTES + 1)
                if len(raw_bytes) > MAX_IMAGE_BYTES:
                    raise APIError("LLM_IMAGE_TOO_LARGE", "所选参考图片体积超过 20 MiB 限制", 413)
                thumb_bytes = make_thumb_bytes(raw_bytes)
                data_url, w, h = encode_image_for_llm(
                    raw_bytes, max_edge=image_max_edge, jpeg_quality=image_jpeg_quality
                )
                relpath = persist_generation_thumb(owner_id, generation_id, idx, thumb_bytes)
                encoded_images.append({"label": label, "data_url": data_url})
                attached_meta.append(
                    {
                        "label": label,
                        "source": source,
                        "stage_id": None,
                        "asset_id": spec["asset_id"],
                        "thumb_relpath": relpath,
                        "width": w,
                        "height": h,
                    }
                )

        # Render messages & enforce 12 MiB payload budget
        rendered = render_preset_messages(
            preset,
            macros,
            images=encoded_images,
            supports_prefill=bool(provider.get("supports_prefill", True)),
        )
        messages = rendered["messages"]
        preview_messages = rendered["preview_messages"]
        prefill_text = rendered["prefill_text"]
        render_warnings: list[str] = list(rendered["warnings"])

        enforce_payload_budget(messages)

        if live.cancel_event.is_set():
            raise LlmCancelledError()

        # Persist preview & thumbnails metadata before streaming
        if _update_generation_if_running(
            store,
            owner_id,
            generation_id,
            {
                "rendered_messages_preview": preview_messages,
                "attached_images": attached_meta,
                "warnings": render_warnings,
            },
        ) is None:
            raise LlmCancelledError()

        # Periodic checkpointing state
        last_checkpoint_time = time.monotonic()
        chars_since_checkpoint = 0

        def _maybe_checkpoint(force: bool = False) -> None:
            nonlocal last_checkpoint_time, chars_since_checkpoint
            now_m = time.monotonic()
            if not force and chars_since_checkpoint < CHECKPOINT_CHAR_THRESHOLD and (
                now_m - last_checkpoint_time < CHECKPOINT_INTERVAL_SECONDS
            ):
                return
            with live.lock:
                raw_snap = live.raw_output
                think_snap = live.thinking
                seq_snap = live.seq
            with contextlib.suppress(Exception):
                _update_generation_if_running(
                    store,
                    owner_id,
                    generation_id,
                    {
                        "raw_output": raw_snap,
                        "thinking": think_snap,
                        "last_seq": seq_snap,
                        "checkpoint_at": utc_isoformat(utcnow()),
                    },
                )
            last_checkpoint_time = now_m
            chars_since_checkpoint = 0

        def on_thinking(delta: str) -> None:
            nonlocal chars_since_checkpoint
            for piece in _split_utf8_chunks(delta):
                live.append_delta("thinking", "thinking_delta", piece)
                chars_since_checkpoint += len(piece)
            _maybe_checkpoint()

        def on_content(delta: str) -> None:
            nonlocal chars_since_checkpoint
            for piece in _split_utf8_chunks(delta):
                live.append_delta("raw_output", "content_delta", piece)
                chars_since_checkpoint += len(piece)
            _maybe_checkpoint()

        result = stream_chat_completion_sync(
            endpoint,
            model=model,
            messages=messages,
            api_key=api_key,
            extra_headers=extra_headers,
            sampling=preset.get("sampling"),
            supports_stream_usage=bool(provider.get("supports_stream_usage", True)),
            timeout_seconds=float(provider.get("timeout_seconds") or 120),
            on_thinking_delta=on_thinking,
            on_content_delta=on_content,
            cancel_event=live.cancel_event,
        )

        all_warnings = render_warnings + list(result.get("warnings") or [])
        if result.get("truncated"):
            all_warnings.append("输出长度触及 128 KiB 安全上限，已自动截断并保留已生成内容。")

        parsed, combined_thinking = parse_llm_output(
            result["raw_output"],
            resolved_mode=resolved_mode,
            postprocess=preset.get("postprocess"),
            prefill_text=prefill_text,
            existing_thinking=result["thinking"],
            json_schema=effective_slots.get("json_schema"),
        )
        _finish_db(
            "completed",
            raw_output=result["raw_output"],
            thinking=combined_thinking,
            parsed=parsed,
            usage=result.get("usage"),
            truncated=bool(result.get("truncated", False)),
            warnings=all_warnings,
            rendered_preview=preview_messages,
            attached_meta=attached_meta,
        )
        _enforce_retention(store, owner_id)

    except LlmCancelledError:
        with live.lock:
            partial_raw = live.raw_output
            partial_thinking = live.thinking
        parsed, combined_thinking = parse_llm_output(
            partial_raw,
            resolved_mode=resolved_mode,
            postprocess=preset.get("postprocess"),
            prefill_text=prefill_text if partial_raw else "",
            existing_thinking=partial_thinking,
            json_schema=effective_slots.get("json_schema"),
        )
        _finish_db(
            "cancelled",
            raw_output=partial_raw,
            thinking=combined_thinking,
            parsed=parsed,
            usage=None,
            truncated=False,
            warnings=list(live.warnings),
            error_code="LLM_CANCELLED",
            error_message="已手动停止生成，保留已接收的部分结果",
        )
    except (APIError, LlmApiError) as exc:
        with live.lock:
            partial_raw = live.raw_output
            partial_thinking = live.thinking
        parsed, combined_thinking = parse_llm_output(
            partial_raw,
            resolved_mode=resolved_mode,
            postprocess=preset.get("postprocess"),
            prefill_text=prefill_text if partial_raw else "",
            existing_thinking=partial_thinking,
            json_schema=effective_slots.get("json_schema"),
        )
        _finish_db(
            "failed",
            raw_output=partial_raw,
            thinking=combined_thinking,
            parsed=parsed,
            usage=None,
            truncated=False,
            warnings=list(live.warnings),
            error_code=exc.code,
            error_message=redact_llm_text(exc.message, secrets=secrets_for_redact),
        )
    except Exception as exc:
        log.warning("llm generation %s failed (%s)", generation_id, type(exc).__name__)
        with live.lock:
            partial_raw = live.raw_output
            partial_thinking = live.thinking
        parsed, combined_thinking = parse_llm_output(
            partial_raw,
            resolved_mode=resolved_mode,
            postprocess=preset.get("postprocess"),
            prefill_text=prefill_text if partial_raw else "",
            existing_thinking=partial_thinking,
            json_schema=effective_slots.get("json_schema"),
        )
        _finish_db(
            "failed",
            raw_output=partial_raw,
            thinking=combined_thinking,
            parsed=parsed,
            usage=None,
            truncated=False,
            warnings=list(live.warnings),
            error_code="LLM_INTERNAL_ERROR",
            error_message=redact_llm_text(str(exc) or "提示词生成发生内部错误", secrets=secrets_for_redact),
        )
    finally:
        _cleanup_stages()
        with _STATE_LOCK:
            _ACTIVE_FUTURES.pop(generation_id, None)
            # Keep live buffer briefly only while active; once terminal DB has full snapshot
            _ACTIVE_STREAMS.pop(generation_id, None)


def start_generation(
    store,
    owner_id: str,
    payload: dict[str, Any],
    *,
    idempotency_key: str,
) -> dict[str, Any]:
    if not idempotency_key or not (1 <= len(idempotency_key) <= 200):
        raise APIError("IDEMPOTENCY_REQUIRED", "必须提供 1~200 字符的 Idempotency-Key 请求头", 422)
    if not isinstance(payload, dict):
        raise APIError("LLM_REQUEST_INVALID", "请求参数必须是 JSON 对象", 422)

    req_hash = hash_request(payload)

    with _idempotency_guard(owner_id, idempotency_key):
        # 1. Check idempotency BEFORE stage validation
        existing = _find_by_idempotency(store, owner_id, idempotency_key)
        if existing is not None:
            if existing.get("request_hash") != req_hash:
                raise APIError("IDEMPOTENCY_CONFLICT", "相同 Idempotency-Key 不能用于不同请求参数", 409)
            return {
                "generation_id": existing["id"],
                "state": existing.get("state") or "running",
                "reused": True,
                "generation": _public_generation(existing, include_detail=True),
            }

        defaults = get_llm_defaults(store, owner_id)

        # 2. Resolve preset
        preset_id = str(payload.get("preset_id") or defaults.get("default_creation_preset_id") or "builtin:creation_smart_expand")
        preset = get_preset(store, owner_id, preset_id)
        if preset.get("scope") != "creation":
            raise APIError("LLM_PRESET_SCOPE_INVALID", "所选预设不属于创作提示词助手作用域", 422)

        # 3. Validate attached images list
        raw_attached = payload.get("attached_images") or []
        if not isinstance(raw_attached, list):
            raise APIError("LLM_ATTACHMENTS_INVALID", "attached_images 必须是数组", 422)
        max_images = int(defaults.get("max_attached_images") or 4)
        if len(raw_attached) > max_images:
            raise APIError("LLM_TOO_MANY_IMAGES", f"单次最多附带 {max_images} 张图片", 422)

        attached_specs: list[dict[str, Any]] = []
        stage_ids: list[str] = []
        asset_ids: list[str] = []
        for idx, item in enumerate(raw_attached):
            if not isinstance(item, dict):
                raise APIError("LLM_ATTACHMENTS_INVALID", "附图条目格式无效", 422)
            source = str(item.get("source") or "").strip()
            label = str(item.get("label") or f"图{idx + 1}").strip()[:60]
            if source == "stage":
                sid = str(item.get("stage_id") or "").strip()
                if not sid:
                    raise APIError("LLM_ATTACHMENTS_INVALID", "临时附图缺少 stage_id", 422)
                stage_ids.append(sid)
                attached_specs.append({"source": "stage", "stage_id": sid, "asset_id": None, "label": label})
            elif source in {"asset", "workflow_ref"}:
                aid = str(item.get("asset_id") or "").strip()
                if not aid:
                    raise APIError("LLM_ATTACHMENTS_INVALID", "作品/参考图缺少 asset_id", 422)
                asset_ids.append(aid)
                attached_specs.append({"source": source, "stage_id": None, "asset_id": aid, "label": label})
            else:
                raise APIError("LLM_ATTACHMENTS_INVALID", "附图 source 仅支持 stage、asset 或 workflow_ref", 422)

        has_images = len(attached_specs) > 0

        # 4. Resolve provider & enforce expected target anti-tampering
        provider_id = (
            str(payload.get("provider_id") or "").strip()
            or str(payload.get("expected_provider_id") or "").strip()
            or (str(preset.get("provider_id") or "").strip() if not has_images else "")
            or (str(defaults.get("default_vision_provider_id") or "").strip() if has_images else "")
            or str(defaults.get("default_text_provider_id") or "").strip()
        )
        if not provider_id:
            raise APIError(
                "LLM_PROVIDER_REQUIRED",
                "请先在设置中配置并指派默认 LLM 渠道（附带图片时需配置支持视觉的渠道）",
                422,
            )
        provider = store.get("llm_providers", provider_id, owner_id)
        if not provider or provider.get("state") != "enabled":
            raise APIError("LLM_PROVIDER_UNAVAILABLE", "所选 LLM 渠道不存在或已停用", 409)

        model = (
            str(payload.get("model_override") or "").strip()
            or str(preset.get("model_override") or "").strip()
            or str(provider.get("model") or "").strip()
        )
        if not model:
            raise APIError("LLM_MODEL_REQUIRED", "所选渠道未配置默认模型名称", 422)

        exp_pid = payload.get("expected_provider_id")
        exp_ver = payload.get("expected_provider_version")
        exp_target = payload.get("expected_target")
        exp_model = payload.get("expected_model")
        if exp_pid is not None and str(exp_pid) != provider["id"]:
            raise APIError("LLM_PROVIDER_CHANGED", "发送目标渠道已变更，请确认后重新提交", 409)
        if exp_ver is not None and int(exp_ver) != int(provider.get("version") or 0):
            raise APIError("LLM_PROVIDER_CHANGED", "渠道配置版本已变更，请刷新确认发送目标", 409)
        if exp_target is not None and str(exp_target) != str(provider.get("canonical_target") or ""):
            raise APIError("LLM_PROVIDER_CHANGED", "渠道目标地址已变更，请确认后重新提交", 409)
        if exp_model is not None and str(exp_model) != model:
            raise APIError("LLM_PROVIDER_CHANGED", "目标模型已变更，请确认后重新提交", 409)

        if has_images and not provider.get("supports_vision"):
            raise APIError("LLM_VISION_UNSUPPORTED", "当前所选渠道未启用视觉能力，请切换至支持视觉的渠道", 422)

        # 5. Build workflow context & follow-up draft macros
        project_id = str(payload.get("project_id") or "").strip() or None
        workflow_id = str(payload.get("workflow_id") or "").strip() or None
        params_snapshot = payload.get("params_snapshot") if isinstance(payload.get("params_snapshot"), dict) else {}

        wf_ctx = build_workflow_context(
            store,
            owner_id,
            project_id=project_id,
            workflow_id=workflow_id,
            params_snapshot=params_snapshot,
        )
        effective_slots = wf_ctx["effective_slots"]
        resolved_mode = resolve_output_mode(str(preset.get("output_mode") or "auto"), effective_slots)

        parent_generation_id = str(payload.get("parent_generation_id") or "").strip() or None
        parent_parsed: dict[str, Any] = {}
        if parent_generation_id:
            parent_row = store.get("llm_generations", parent_generation_id, owner_id)
            if not parent_row:
                raise APIError("NOT_FOUND", "追问引用记录不存在", 404)
            parent_parsed = parent_row.get("parsed") if isinstance(parent_row.get("parsed"), dict) else {}

        draft_pos = payload.get("draft_positive")
        draft_neg = payload.get("draft_negative")
        draft_json = payload.get("draft_json")

        prev_pos = str(draft_pos) if draft_pos is not None else str(parent_parsed.get("positive") or "")
        prev_neg = str(draft_neg) if draft_neg is not None else str(parent_parsed.get("negative") or "")
        if draft_json is not None:
            prev_json = (
                json.dumps(draft_json, ensure_ascii=False, indent=2)
                if isinstance(draft_json, (dict, list))
                else str(draft_json)
            )
        elif parent_parsed.get("json_output") is not None:
            prev_json = json.dumps(parent_parsed["json_output"], ensure_ascii=False, indent=2)
        else:
            prev_json = ""

        attached_info = (
            ", ".join(f"[{spec['label']}]" for spec in attached_specs) if attached_specs else ""
        )
        user_input = str(payload.get("user_input") or "").strip()
        if len(user_input) > 16000:
            raise APIError("LLM_INPUT_TOO_LONG", "用户输入不能超过 16000 字符", 422)
        if not user_input and not has_images and not str(payload.get("current_prompt") or "").strip():
            raise APIError("LLM_INPUT_REQUIRED", "请输入想法、微调指令或附带参考图", 422)

        macros: dict[str, str] = {
            "workflow_context": wf_ctx["workflow_context"],
            "workflow_models": wf_ctx["workflow_models"],
            "workflow_slots": wf_ctx["workflow_slots"],
            "workflow_notes": wf_ctx["workflow_notes"],
            "workflow_raw_json": wf_ctx["workflow_raw_json"],
            "dialect": wf_ctx["dialect"],
            "dialect_guide": wf_ctx["dialect_guide"],
            "lora_triggers": wf_ctx["lora_triggers"],
            "fixed_prompts": wf_ctx["fixed_prompts"],
            "json_schema": wf_ctx["json_schema"],
            "moss_layout_context": build_moss_layout_context(params_snapshot, str(payload.get("current_prompt") or "")),
            "current_prompt": str(payload.get("current_prompt") or ""),
            "current_negative_prompt": str(payload.get("current_negative_prompt") or ""),
            "attached_images_info": attached_info,
            "user_input": user_input,
            "previous_positive": prev_pos,
            "previous_negative": prev_neg,
            "previous_json": prev_json,
            "output_format_instruction": output_format_instruction(resolved_mode, preset.get("postprocess") or {}),
        }

        # Validate prefill compatibility up front before creating DB record
        render_preset_messages(
            preset,
            macros,
            images=[],
            supports_prefill=bool(provider.get("supports_prefill", True)),
        )

        # 6. Reserve concurrency slot
        generation_id = f"llmg_{uuid.uuid4().hex[:24]}"
        live = _LiveStreamState(generation_id, owner_id)
        with _STATE_LOCK:
            if len(_ACTIVE_STREAMS) >= MAX_INFLIGHT:
                raise APIError("LLM_QUEUE_FULL", "当前提示词助手并发任务过多，请稍后重试", 429)
            _ACTIVE_STREAMS[generation_id] = live

        launched = False
        try:
            # 7. Single atomic DB transaction: verify project/assets, insert generation, bind all stages
            now_iso = utc_isoformat(utcnow())
            gen_data = {
                "request_hash": req_hash,
                "workflow_id": wf_ctx["workflow_id"],
                "workflow_key": wf_ctx["workflow_key"],
                "workflow_version": wf_ctx["workflow_version"],
                "workflow_title": wf_ctx["workflow_title"],
                "dialect": wf_ctx["dialect"],
                "effective_slots": effective_slots,
                "provider_id": provider["id"],
                "provider_version": int(provider.get("version") or 0),
                "provider_name": str(provider.get("name") or ""),
                "canonical_target": str(provider.get("canonical_target") or ""),
                "model": model,
                "preset_id": preset["id"],
                "preset_name": str(preset.get("name") or ""),
                "output_mode": resolved_mode,
                "parent_generation_id": parent_generation_id,
                "user_input": user_input,
                "attached_images": [
                    {
                        "label": s["label"],
                        "source": s["source"],
                        "stage_id": s["stage_id"],
                        "asset_id": s["asset_id"],
                        "thumb_relpath": None,
                        "width": None,
                        "height": None,
                    }
                    for s in attached_specs
                ],
                "rendered_messages_preview": [],
                "raw_output": "",
                "thinking": "",
                "truncated": False,
                "last_seq": 0,
                "parsed": {
                    "positive": "",
                    "negative": "",
                    "json_output": None,
                    "json_schema_warnings": [],
                    "fallback_used": False,
                    "parse_warning": "",
                },
                "usage": None,
                "duration_ms": 0,
                "error_code": "",
                "error_message": "",
                "warnings": [],
                "started_at": now_iso,
                "checkpoint_at": None,
                "finished_at": None,
            }

            try:
                with store.db_lock(), store.Session.begin() as session:
                    store.begin_immediate(session)
                    for aid in dict.fromkeys(asset_ids):
                        asset_row = session.scalar(
                            select(AssetRow).where(AssetRow.id == aid, AssetRow.owner_id == owner_id).with_for_update()
                        )
                        if asset_row is not None and not str((asset_row.data or {}).get("mime") or "").lower().startswith("image/"):
                            raise APIError("LLM_IMAGE_INVALID", "所选素材不是图片文件，无法作为提示词参考图", 422)
                        try:
                            readable = asset_row is not None and asset_path(asset_row.data).is_file()
                        except (ValueError, OSError):
                            readable = False
                        if not readable:
                            raise APIError("LLM_ASSET_UNAVAILABLE", "所选作品/参考图已不可用，请重新选择", 410)
                    if stage_ids:
                        bind_llm_stages(session, owner_id, generation_id, stage_ids)
                    row = LlmGenerationRow(
                        id=generation_id,
                        owner_id=owner_id,
                        project_id=None,
                        state="running",
                        version=0,
                        idempotency_key=idempotency_key,
                        data=gen_data,
                        created_at=utcnow(),
                        updated_at=utcnow(),
                    )
                    session.add(row)
                    session.flush()
            except IntegrityError as exc:
                existing = _find_by_idempotency(store, owner_id, idempotency_key)
                if existing is not None:
                    if existing.get("request_hash") != req_hash:
                        raise APIError("IDEMPOTENCY_CONFLICT", "相同 Idempotency-Key 不能用于不同请求参数", 409) from exc
                    return {
                        "generation_id": existing["id"],
                        "state": existing.get("state") or "running",
                        "reused": True,
                        "generation": _public_generation(existing, include_detail=True),
                    }
                raise

            runtime_ctx = {
                "stage_ids": stage_ids,
                "provider_id": provider["id"],
                "expected_provider_version": int(provider.get("version") or 0),
                "expected_target": str(provider.get("canonical_target") or ""),
                "model": model,
                "preset": preset,
                "resolved_mode": resolved_mode,
                "effective_slots": effective_slots,
                "macros": macros,
                "attached_specs": attached_specs,
                "image_max_edge": int(defaults.get("image_max_edge") if defaults.get("image_max_edge") is not None else 1536),
                "image_jpeg_quality": int(defaults.get("image_jpeg_quality") or 85),
            }
            try:
                future = _EXECUTOR.submit(_execute_generation, store, owner_id, generation_id, live, runtime_ctx)
                with _STATE_LOCK:
                    _ACTIVE_FUTURES[generation_id] = future
                launched = True
            except Exception:
                _rollback_unlaunched_generation(store, owner_id, generation_id, stage_ids)
                raise

            return {
                "generation_id": generation_id,
                "state": "running",
                "reused": False,
                "generation": _public_generation(
                    {"id": generation_id, "project_id": None, "state": "running", **gen_data},
                    include_detail=True,
                ),
            }
        finally:
            if not launched:
                with _STATE_LOCK:
                    _ACTIVE_STREAMS.pop(generation_id, None)


def wait_generation(generation_id: str, timeout: float = 10.0) -> bool:
    """Test helper: wait for an active generation worker to finish."""
    with _STATE_LOCK:
        future = _ACTIVE_FUTURES.get(generation_id)
    if future is None:
        return True
    try:
        future.result(timeout=timeout)
        return True
    except TimeoutError:
        return False
    except Exception:
        return True


def cancel_generation(store, owner_id: str, generation_id: str) -> dict[str, Any]:
    row = store.get("llm_generations", generation_id, owner_id)
    if not row:
        raise APIError("NOT_FOUND", "提示词生成记录不存在", 404)
    if row.get("state") in {"completed", "cancelled", "failed"}:
        return _public_generation(row, include_detail=True)

    with _STATE_LOCK:
        live = _ACTIVE_STREAMS.get(generation_id)
        future = _ACTIVE_FUTURES.get(generation_id)

    cancelled_before_start = False
    if live is not None:
        live.cancel_event.set()
    if future is not None:
        cancelled_before_start = bool(future.cancel())
    if live is not None and not cancelled_before_start:
        live.done_event.wait(timeout=2.0)

    fresh = store.get("llm_generations", generation_id, owner_id) or row
    if fresh.get("state") == "running":
        # Fallback if cancelled before start, running in another worker, or thread didn't finish within wait window
        if live is not None:
            with live.lock:
                raw_out = live.raw_output or str(fresh.get("raw_output") or "")
                thinking = live.thinking or str(fresh.get("thinking") or "")
                last_seq = live.seq
        else:
            raw_out = str(fresh.get("raw_output") or "")
            thinking = str(fresh.get("thinking") or "")
            last_seq = int(fresh.get("last_seq") or 0)
        parsed, combined_thinking = parse_llm_output(
            raw_out,
            resolved_mode=str(fresh.get("output_mode") or "single"),
            existing_thinking=thinking,
            json_schema=(fresh.get("effective_slots") or {}).get("json_schema"),
        )
        updated = _update_generation_if_running(
            store,
            owner_id,
            generation_id,
            {
                "state": "cancelled",
                "raw_output": raw_out,
                "parsed": parsed,
                "thinking": combined_thinking,
                "error_code": "LLM_CANCELLED",
                "error_message": "已手动停止生成，保留已接收的部分结果",
                "last_seq": last_seq + 1,
                "finished_at": utc_isoformat(utcnow()),
            },
        )
        if updated is not None:
            fresh = updated
            if live is not None:
                with live.lock:
                    live.state = "cancelled"
                    live.raw_output = raw_out
                    live.thinking = combined_thinking
                    live.parsed = parsed
                    live.error_code = "LLM_CANCELLED"
                    live.error_message = "已手动停止生成，保留已接收的部分结果"
                live.push(
                    "cancelled",
                    {
                        "generation_id": generation_id,
                        "state": "cancelled",
                        "parsed": parsed,
                        "thinking": combined_thinking,
                        "raw_output": raw_out,
                        "usage": None,
                        "truncated": False,
                        "duration_ms": int(fresh.get("duration_ms") or 0),
                        "error_code": "LLM_CANCELLED",
                        "error_message": "已手动停止生成，保留已接收的部分结果",
                        "warnings": list(fresh.get("warnings") or []),
                    },
                )
                live.done_event.set()
            # Clean up any bound stages for this generation
            stage_ids_to_clean: set[str] = set()
            for img in fresh.get("attached_images") or []:
                if isinstance(img, dict) and img.get("stage_id"):
                    stage_ids_to_clean.add(str(img["stage_id"]))
            with contextlib.suppress(Exception):
                with store.db_lock(), store.Session() as session:
                    bound_rows = session.scalars(
                        select(LlmStageRow).where(LlmStageRow.owner_id == owner_id, LlmStageRow.state == "bound")
                    ).all()
                    for st_row in bound_rows:
                        if (st_row.data or {}).get("bound_generation_id") == generation_id:
                            stage_ids_to_clean.add(str(st_row.id))
            for sid in stage_ids_to_clean:
                with contextlib.suppress(Exception):
                    delete_llm_stage(store, owner_id, sid, generation_id=generation_id)
        else:
            fresh = store.get("llm_generations", generation_id, owner_id) or fresh

    if cancelled_before_start:
        with _STATE_LOCK:
            _ACTIVE_FUTURES.pop(generation_id, None)
            _ACTIVE_STREAMS.pop(generation_id, None)
    return _public_generation(fresh, include_detail=True)


def _format_sse(seq: int, event_type: str, payload: dict[str, Any]) -> str:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"id: {seq}\nevent: {event_type}\ndata: {body}\n\n"


async def stream_generation_sse(
    store,
    owner_id: str,
    generation_id: str,
    *,
    after_seq: int | None = None,
) -> AsyncIterator[str]:
    with _STATE_LOCK:
        live = _ACTIVE_STREAMS.get(generation_id)

    row = store.get("llm_generations", generation_id, owner_id)
    if not row:
        raise APIError("NOT_FOUND", "提示词生成记录不存在", 404)
    if live is not None and live.owner_id != owner_id:
        live = None

    cursor = -1
    if live is not None and after_seq is not None and live.can_replay_after(after_seq):
        cursor = after_seq
    elif live is not None:
        snap_seq, snap_payload = live.snapshot_payload()
        yield _format_sse(snap_seq, "snapshot", snap_payload)
        cursor = snap_seq
        if snap_payload["state"] in {"completed", "cancelled", "failed"}:
            return
    else:
        # Not in active memory (already terminal or cross-process): re-read DB after live is None so no TOCTOU
        row = store.get("llm_generations", generation_id, owner_id) or row
        snap_seq = int(row.get("last_seq") or 1)
        snap_payload = {
            "seq": snap_seq,
            "generation_id": generation_id,
            "state": str(row.get("state") or "failed"),
            "thinking": str(row.get("thinking") or ""),
            "raw_output": str(row.get("raw_output") or ""),
            "parsed": row.get("parsed") or {},
            "usage": row.get("usage"),
            "truncated": bool(row.get("truncated", False)),
            "duration_ms": int(row.get("duration_ms") or 0),
            "error_code": str(row.get("error_code") or ""),
            "error_message": str(row.get("error_message") or ""),
            "warnings": list(row.get("warnings") or []),
        }
        yield _format_sse(snap_seq, "snapshot", snap_payload)
        return

    last_heartbeat = time.monotonic()
    while True:
        events = live.read_after(cursor)
        if events:
            for seq, ev_type, payload in events:
                yield _format_sse(seq, ev_type, payload)
                cursor = seq
                if ev_type in {"done", "cancelled", "error"}:
                    return
            last_heartbeat = time.monotonic()
        else:
            if live.done_event.is_set():
                # Drain any final events before exiting
                tail = live.read_after(cursor)
                for seq, ev_type, payload in tail:
                    yield _format_sse(seq, ev_type, payload)
                    cursor = seq
                return
            if time.monotonic() - last_heartbeat >= 15.0:
                yield ": keepalive\n\n"
                last_heartbeat = time.monotonic()
            await asyncio.sleep(0.05)


def list_generations(
    store,
    owner_id: str,
    *,
    project_id: str | None = None,
    workflow_key: str | None = None,
    state: str | None = None,
    q: str | None = None,
    limit: int = 50,
    offset: int = 0,
    include_summary: bool = False,
) -> dict[str, Any]:
    rows = store.list("llm_generations", owner_id, project_id=project_id or None)
    wf_filter = (workflow_key or "").strip()
    state_filter = (state or "").strip()
    query = (q or "").strip().lower()

    filtered: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for row in rows:
        if wf_filter and str(row.get("workflow_key") or "") != wf_filter:
            continue
        if query:
            parsed = row.get("parsed") if isinstance(row.get("parsed"), dict) else {}
            hay = " ".join(
                [
                    str(row.get("id") or ""),
                    str(row.get("provider_name") or ""),
                    str(row.get("error_message") or ""),
                    str(row.get("user_input") or ""),
                    str(parsed.get("positive") or ""),
                    str(parsed.get("negative") or ""),
                    str(row.get("workflow_title") or ""),
                    str(row.get("workflow_key") or ""),
                    str(row.get("preset_name") or ""),
                    str(row.get("model") or ""),
                ]
            ).lower()
            if query not in hay:
                continue
        row_state = str(row.get("state") or "running")
        counts[row_state] = counts.get(row_state, 0) + 1
        if state_filter == "failed_cancelled":
            if row_state not in {"failed", "cancelled"}:
                continue
        elif state_filter and row_state != state_filter:
            continue
        filtered.append(row)

    total = len(filtered)
    lim = max(1, min(200, int(limit)))
    off = max(0, int(offset))
    page = [_public_generation(r, include_detail=False) for r in filtered[off : off + lim]]
    result = {"items": page, "total": total, "limit": lim, "offset": off}
    if include_summary:
        # Tab counts precede state filtering. Cleanup uses exactly the matching
        # terminal IDs, independent of pagination and later state transitions.
        result["state_counts"] = counts
        result["terminal_ids"] = [
            r["id"] for r in filtered if r.get("state") in {"completed", "failed", "cancelled"}
        ]
    return result


def get_generation_detail(store, owner_id: str, generation_id: str) -> dict[str, Any]:
    row = store.get("llm_generations", generation_id, owner_id)
    if not row:
        raise APIError("NOT_FOUND", "提示词生成记录不存在", 404)
    return _public_generation(row, include_detail=True)


def delete_generation(store, owner_id: str, generation_id: str) -> bool:
    row = store.get("llm_generations", generation_id, owner_id)
    if not row:
        raise APIError("NOT_FOUND", "提示词生成记录不存在", 404)
    if row.get("state") == "running":
        raise APIError("LLM_GENERATION_RUNNING", "进行中的生成任务不能直接删除，请先停止", 409)
    store.delete("llm_generations", generation_id, owner_id)
    delete_generation_thumbs(owner_id, generation_id)
    return True


def clear_generations(
    store,
    owner_id: str,
    *,
    project_id: str | None = None,
    state: str | None = None,
    older_than_days: int | None = None,
    generation_ids: set[str] | None = None,
) -> dict[str, Any]:
    rows = store.list("llm_generations", owner_id, project_id=project_id or None)
    cutoff_iso = None
    if older_than_days is not None and older_than_days > 0:
        from datetime import timedelta

        cutoff_iso = utc_isoformat(utcnow() - timedelta(days=int(older_than_days)))

    deleted = 0
    thumbs_deleted = 0
    for row in rows:
        if generation_ids is not None and row["id"] not in generation_ids:
            continue
        row_state = str(row.get("state") or "")
        if row_state not in {"completed", "failed", "cancelled"}:
            continue
        if state and row_state != state:
            continue
        if cutoff_iso and str(row.get("created_at") or "") > cutoff_iso:
            continue
        try:
            store.delete("llm_generations", row["id"], owner_id)
            thumbs_deleted += delete_generation_thumbs(owner_id, row["id"])
            deleted += 1
        except Exception:
            continue
    return {"deleted": deleted, "thumbs_deleted": thumbs_deleted}


def reconcile_llm_on_startup(store) -> dict[str, int]:
    """Startup reconciliation: recover interrupted running llm_generations & llm_api reverse jobs, sweep stages."""
    reconciled_gens = 0
    reconciled_reverse = 0

    # 1. Reconcile running llm_generations
    with store.db_lock(), store.Session() as session:
        running_gens = session.scalars(select(LlmGenerationRow).where(LlmGenerationRow.state == "running")).all()
        gen_targets = [(g.owner_id, g.id) for g in running_gens]

    for owner_id, gen_id in gen_targets:
        row = store.get("llm_generations", gen_id, owner_id)
        if not row or row.get("state") != "running":
            continue
        raw_out = str(row.get("raw_output") or "")
        thinking = str(row.get("thinking") or "")
        parsed, combined_thinking = parse_llm_output(
            raw_out,
            resolved_mode=str(row.get("output_mode") or "single"),
            existing_thinking=thinking,
            json_schema=(row.get("effective_slots") or {}).get("json_schema"),
        )
        store.update(
            "llm_generations",
            gen_id,
            {
                "state": "failed",
                "parsed": parsed,
                "thinking": combined_thinking,
                "error_code": "SERVER_RESTART_INTERRUPTED",
                "error_message": "服务重启导致生成中断，已保留重启前已保存的部分内容",
                "finished_at": utc_isoformat(utcnow()),
            },
            owner_id,
        )
        for img in row.get("attached_images") or []:
            if isinstance(img, dict) and img.get("stage_id"):
                with contextlib.suppress(Exception):
                    delete_llm_stage(store, owner_id, str(img["stage_id"]), generation_id=gen_id)
        reconciled_gens += 1

    # 2. Reconcile non-terminal llm_api reverse GpuJobRows
    terminal_states = {"completed", "failed", "failed_final", "cancelled"}
    repo = Repository(store)
    with store.db_lock(), store.Session() as session:
        non_terminal_jobs = session.scalars(
            select(GpuJobRow).where(GpuJobRow.state.notin_(terminal_states))
        ).all()
        reverse_targets = [
            (j.owner_id, j.id, (j.data or {}).get("reverse_stage_id"))
            for j in non_terminal_jobs
            if isinstance(j.data, dict)
            and j.data.get("job_kind") == "image_reverse"
            and j.data.get("provider") == "llm_api"
        ]

    now = time.time()
    for owner_id, job_id, stage_id in reverse_targets:
        with contextlib.suppress(Exception):
            repo.transition_job(
                job_id,
                owner_id,
                "failed",
                "视觉反推因服务重启中断",
                {
                    "error_code": "SERVER_RESTART_INTERRUPTED",
                    "error_message": "服务重启导致 LLM 视觉反推中断，请重新提交",
                    "stage_progress": None,
                    "stage_detail": None,
                    "execution_ended_at": now,
                    "actual_units": 0.0,
                },
                now,
            )
            reconciled_reverse += 1
        if stage_id:
            with contextlib.suppress(Exception):
                delete_reverse_stage(store, owner_id, str(stage_id), job_id=job_id)

    # 3. Sweep expired/orphaned llm-stage files
    swept_stages = sweep_llm_stages(store)
    return {
        "reconciled_generations": reconciled_gens,
        "reconciled_reverse_jobs": reconciled_reverse,
        "swept_stages": swept_stages,
    }
