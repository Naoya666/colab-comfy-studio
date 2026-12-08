"""Bounded background execution and cancellation for OpenAI-compatible VLM image reverse jobs."""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from .common import APIError
from .gpu.json_prompt import strip_markdown_json_fence
from .gpu.repository import Repository
from .gpu.reverse_models import PROMPTS
from .gpu.scheduler_reverse import clean_result
from .integrations.openai_compat import (
    LlmApiError,
    LlmCancelledError,
    get_llm_defaults,
    redact_llm_text,
    resolve_provider_runtime,
    stream_chat_completion_sync,
)
from .llm_image_prep import REVERSE_MAX_EDGE, encode_image_for_llm, enforce_payload_budget
from .llm_presets import get_preset, parse_llm_output, render_preset_messages
from .reverse_stage import delete_stage, read_job_image

log = logging.getLogger("studio.reverse.llm_api")

DEFAULT_TASK_TIMEOUT_SECONDS = 300.0
MAX_WORKERS = 4
MAX_INFLIGHT_JOBS = 16

_EXECUTOR = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="llm-reverse")
_LOCK = threading.Lock()
_ACTIVE_CANCELS: dict[str, threading.Event] = {}
_ACTIVE_FUTURES: dict[str, Future[None]] = {}


class LlmReverseQueueFullError(LlmApiError):
    def __init__(self) -> None:
        super().__init__(
            "LLM_QUEUE_FULL",
            "当前 LLM 视觉反推并发任务过多，请稍后重试",
            429,
        )


def reserve_llm_reverse_slot(job_id: str, *, store: Any) -> threading.Event:
    with _LOCK:
        pending = (
            [ident for ident, future in _ACTIVE_FUTURES.items() if not future.running()]
            if len(_ACTIVE_CANCELS) >= MAX_INFLIGHT_JOBS
            else []
        )
    if pending:
        pending_jobs = Repository(store).list_jobs_by_ids(None, pending)
        for ident, job in pending_jobs.items():
            if job.get("cancel_requested") or job.get("state") in {"cancelled", "failed", "completed"}:
                cancel_llm_reverse_job(ident)

    with _LOCK:
        existing = _ACTIVE_CANCELS.get(job_id)
        if existing is not None:
            return existing
        if len(_ACTIVE_CANCELS) >= MAX_INFLIGHT_JOBS:
            raise LlmReverseQueueFullError()
        cancel_event = threading.Event()
        _ACTIVE_CANCELS[job_id] = cancel_event
        return cancel_event


def release_llm_reverse_slot(job_id: str) -> None:
    with _LOCK:
        if job_id not in _ACTIVE_FUTURES:
            _ACTIVE_CANCELS.pop(job_id, None)


def cancel_llm_reverse_job(job_id: str) -> bool:
    with _LOCK:
        event = _ACTIVE_CANCELS.get(job_id)
        if event is None:
            return False
        event.set()
        future = _ACTIVE_FUTURES.get(job_id)
        if future is not None and future.cancel():
            _ACTIVE_FUTURES.pop(job_id, None)
            _ACTIVE_CANCELS.pop(job_id, None)
        return True


def wait_llm_reverse_job(job_id: str, timeout: float = 10.0) -> bool:
    with _LOCK:
        future = _ACTIVE_FUTURES.get(job_id)
    if future is None:
        return True
    try:
        future.result(timeout=timeout)
        return True
    except TimeoutError:
        return False
    except Exception:
        return True


def _execute_llm_reverse_job(store: Any, owner_id: str, job_id: str, cancel_event: threading.Event) -> None:
    repo = Repository(store)
    started = time.time()
    stage_id: str | None = None
    secrets_for_redact: list[str] = []

    try:
        job = repo.get("jobs", job_id, owner_id)
        if not job or job.get("state") in {"completed", "failed", "cancelled"}:
            return
        stage_id = job.get("reverse_stage_id")
        if job.get("cancel_requested") or cancel_event.is_set():
            repo.transition_job(
                job_id,
                owner_id,
                "cancelled",
                "LLM 视觉反推已取消",
                {"stage_progress": None, "stage_detail": None, "actual_units": 0.0},
                time.time(),
                expected_state="running",
            )
            return

        req = job.get("reverse_request") or {}
        provider_id = str(req.get("llm_provider_id") or "")
        expected_version = req.get("llm_provider_version")
        expected_target = str(req.get("llm_canonical_target") or "")
        model = str(req.get("llm_model") or "")
        preset_id = str(req.get("llm_preset_id") or "builtin:reverse_default")
        style = str(req.get("output_style") or "english_detailed")
        extra_instruction = str(req.get("extra_instruction") or "").strip()

        # Re-verify provider right before sending HTTP
        provider = store.get("llm_providers", provider_id, owner_id)
        if (
            not provider
            or provider.get("state") != "enabled"
            or not provider.get("supports_vision")
            or (expected_version is not None and int(provider.get("version") or 0) != int(expected_version))
            or (expected_target and str(provider.get("canonical_target") or "") != expected_target)
        ):
            raise LlmApiError("LLM_PROVIDER_CHANGED", "视觉渠道配置已变更或不可用，请重新提交反推", 409)

        endpoint, api_key, extra_headers = resolve_provider_runtime(provider)
        if api_key:
            secrets_for_redact.append(api_key)
        secrets_for_redact.extend(extra_headers.values())

        preset = get_preset(store, owner_id, preset_id)
        defaults = get_llm_defaults(store, owner_id)
        img_max_edge = int(defaults.get("image_max_edge") if defaults.get("image_max_edge") is not None else 1536)
        img_quality = int(defaults.get("image_jpeg_quality") or 85)

        raw_image = read_job_image(store, job)
        data_url, _, _ = encode_image_for_llm(
            raw_image,
            max_edge=img_max_edge,
            jpeg_quality=img_quality,
            cap_edge=REVERSE_MAX_EDGE,
        )

        schema_spec = (job.get("snapshot") or {}).get("schema_spec")
        json_schema_text = (
            json.dumps(schema_spec, ensure_ascii=False, indent=2) if schema_spec is not None else ""
        )

        macros = {
            "output_style": style,
            "output_style_instruction": PROMPTS.get(style, PROMPTS["english_detailed"]),
            "json_schema": json_schema_text,
            "user_input": extra_instruction,
            "attached_images_info": "[图1 · 待反推图片]",
        }
        rendered = render_preset_messages(
            preset,
            macros,
            images=[{"label": "待反推图片", "data_url": data_url}],
            supports_prefill=bool(provider.get("supports_prefill", True)),
        )
        enforce_payload_budget(rendered["messages"])

        last_progress_update = 0.0
        received_chars = 0

        def _update_detail(delta: str) -> None:
            nonlocal last_progress_update, received_chars
            received_chars += len(delta)
            now_t = time.monotonic()
            if now_t - last_progress_update < 0.8:
                return
            last_progress_update = now_t
            if cancel_event.is_set():
                return
            current = repo.get("jobs", job_id, owner_id)
            if not current or current.get("state") != "running" or current.get("cancel_requested"):
                cancel_event.set()
                return
            progress = min(92.0, 15.0 + min(75.0, received_chars / 20.0))
            repo.update(
                "jobs",
                job_id,
                {
                    "stage_progress": round(progress, 1),
                    "stage_detail": f"正在接收 {provider.get('name') or model} 视觉分析结果（已收 {received_chars} 字）…",
                },
                owner_id,
            )

        raw_deadline = job.get("task_deadline_epoch")
        deadline_epoch = float(raw_deadline) if raw_deadline is not None else (started + DEFAULT_TASK_TIMEOUT_SECONDS)
        remaining = deadline_epoch - time.time()
        if remaining <= 0:
            raise LlmApiError("LLM_API_TIMEOUT", "LLM 视觉反推等待超时，请重试", 504)
        timeout_s = min(float(provider.get("timeout_seconds") or 120), remaining)

        stream_result = stream_chat_completion_sync(
            endpoint,
            model=model,
            messages=rendered["messages"],
            api_key=api_key or None,
            extra_headers=extra_headers,
            sampling=preset.get("sampling"),
            supports_stream_usage=bool(provider.get("supports_stream_usage", True)),
            timeout_seconds=timeout_s,
            on_thinking_delta=_update_detail,
            on_content_delta=_update_detail,
            cancel_event=cancel_event,
        )

        fresh = repo.get("jobs", job_id, owner_id)
        if not fresh or fresh.get("state") != "running" or fresh.get("cancel_requested") or cancel_event.is_set():
            if fresh and fresh.get("state") == "running":
                repo.transition_job(
                    job_id,
                    owner_id,
                    "cancelled",
                    "LLM 视觉反推已取消",
                    {"stage_progress": None, "stage_detail": None, "actual_units": 0.0},
                    time.time(),
                    expected_state="running",
                )
            return

        parsed_mode = "workflow_json" if style == "workflow_json" else "single"
        parsed, combined_thinking = parse_llm_output(
            stream_result["raw_output"],
            resolved_mode=parsed_mode,
            postprocess=preset.get("postprocess"),
            prefill_text=rendered["prefill_text"],
            existing_thinking=stream_result["thinking"],
            json_schema=schema_spec.get("json_schema") if isinstance(schema_spec, dict) else None,
        )

        prompt_text = str(parsed.get("positive") or "").strip()
        if style == "workflow_json":
            prompt_text = strip_markdown_json_fence(prompt_text)

        now = time.time()
        elapsed = round(max(0.01, now - started), 3)
        raw_result: dict[str, Any] = {
            "prompt_text": prompt_text,
            "inference_seconds": elapsed,
            "thinking": combined_thinking,
            "usage": stream_result.get("usage"),
            "llm_provider_name": str(provider.get("name") or ""),
            "llm_model": model,
            "llm_preset_id": preset["id"],
            "llm_preset_name": str(preset.get("name") or ""),
            "truncated": bool(stream_result.get("truncated", False)),
        }
        cleaned = clean_result(fresh, raw_result)
        repo.transition_job(
            job_id,
            owner_id,
            "completed",
            "LLM 视觉反推完成",
            {
                "reverse_result": cleaned,
                "stage_progress": None,
                "stage_detail": None,
                "execution_ended_at": now,
                "execution_seconds": elapsed,
                "worker_timings": {"reverse_infer": elapsed},
                "actual_units": 0.0,
            },
            now,
            expected_state="running",
        )
    except LlmCancelledError:
        now = time.time()
        repo.transition_job(
            job_id,
            owner_id,
            "cancelled",
            "LLM 视觉反推已取消",
            {
                "stage_progress": None,
                "stage_detail": None,
                "execution_ended_at": now,
                "execution_seconds": round(max(0.0, now - started), 3),
                "actual_units": 0.0,
            },
            now,
            expected_state="running",
        )
    except (LlmApiError, APIError) as exc:
        now = time.time()
        elapsed = round(max(0.0, now - started), 3)
        repo.transition_job(
            job_id,
            owner_id,
            "failed",
            "LLM 视觉反推失败",
            {
                "error_code": exc.code,
                "error_message": redact_llm_text(exc.message, secrets=secrets_for_redact),
                "stage_progress": None,
                "stage_detail": None,
                "execution_ended_at": now,
                "execution_seconds": elapsed,
                "worker_timings": {"reverse_infer": elapsed},
                "actual_units": 0.0,
            },
            now,
            expected_state="running",
        )
    except Exception as exc:
        now = time.time()
        elapsed = round(max(0.0, now - started), 3)
        log.warning("llm_api reverse job %s failed (%s)", job_id, type(exc).__name__)
        repo.transition_job(
            job_id,
            owner_id,
            "failed",
            "LLM 视觉反推失败",
            {
                "error_code": "LLM_REVERSE_INTERNAL_ERROR",
                "error_message": redact_llm_text(str(exc) or "LLM 视觉反推失败，请重试", secrets=secrets_for_redact),
                "stage_progress": None,
                "stage_detail": None,
                "execution_ended_at": now,
                "execution_seconds": elapsed,
                "worker_timings": {"reverse_infer": elapsed},
                "actual_units": 0.0,
            },
            now,
            expected_state="running",
        )
    finally:
        if stage_id:
            try:
                delete_stage(store, owner_id, stage_id, job_id=job_id)
            except Exception:
                log.warning("failed to delete reverse stage %s for llm_api job %s", stage_id, job_id)
        with _LOCK:
            _ACTIVE_CANCELS.pop(job_id, None)
            _ACTIVE_FUTURES.pop(job_id, None)


def launch_llm_reverse_job(
    store: Any,
    owner_id: str,
    job_id: str,
    *,
    cancel_event: threading.Event | None = None,
) -> Future[None]:
    with _LOCK:
        if cancel_event is None:
            existing = _ACTIVE_CANCELS.get(job_id)
            if existing is not None:
                cancel_event = existing
            else:
                if len(_ACTIVE_CANCELS) >= MAX_INFLIGHT_JOBS:
                    raise LlmReverseQueueFullError()
                cancel_event = threading.Event()
                _ACTIVE_CANCELS[job_id] = cancel_event
        else:
            _ACTIVE_CANCELS.setdefault(job_id, cancel_event)
        try:
            future = _EXECUTOR.submit(_execute_llm_reverse_job, store, owner_id, job_id, cancel_event)
        except Exception:
            _ACTIVE_CANCELS.pop(job_id, None)
            raise
        _ACTIVE_FUTURES[job_id] = future
    return future
