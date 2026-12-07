"""Agent-friendly CLI (`ccs` / `studio-cli`) for Colab GPU Studio.

Outputs structured JSON to stdout and lightweight progress messages to stderr so
Coding Agents (T3 Code, Codex CLI, AGY CLI) and humans can drive model onboarding,
Native ComfyUI, Native/Creation SillyTavern APIs, and image generation without SSH.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from .agent_client import (
    DEFAULT_LARGE_SEED,
    StudioClient,
    StudioClientError,
    has_st_placeholders,
    load_json_file,
    parse_workflow_ref,
    substitute_st_placeholders,
)

CONFIG_PATH = Path.home() / ".config" / "colab-comfy-studio" / "cli.json"
_STEM_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_ACTIVE_JOB_STATES = frozenset({"queued", "validating", "waiting_for_capacity", "allocating", "running"})
_PROMPT_KEY_RE = re.compile(r"(?:^|_)(?:prompt|caption)(?:$|_)", re.IGNORECASE)
_NEGATIVE_KEY_RE = re.compile(r"neg", re.IGNORECASE)


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _format_bytes(num: Any) -> str:
    if not isinstance(num, (int, float)) or isinstance(num, bool) or num < 0:
        return "?"
    units = ("B", "KB", "MB", "GB", "TB")
    val = float(num)
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.1f} TB"


class _ThrottledProgress:
    """Emit stderr progress lines on state changes or after min_interval seconds."""

    def __init__(self, *, min_interval: float = 10.0):
        self.min_interval = min_interval
        self._last_sig: Any = None
        self._last_emit: float = 0.0

    def emit(self, signature: Any, message: str, *, force: bool = False) -> None:
        now = time.monotonic()
        if force or signature != self._last_sig or (now - self._last_emit) >= self.min_interval:
            _stderr(message)
            self._last_sig = signature
            self._last_emit = now


def _make_native_start_logger() -> Any:
    printer = _ThrottledProgress(min_interval=10.0)

    def _log(s: dict[str, Any]) -> None:
        job = s.get("job") if isinstance(s.get("job"), dict) else {}
        ready = bool(s.get("ready"))
        state = s.get("state") or job.get("state")
        stage = s.get("stage") or job.get("stage")
        gpu = s.get("gpu_reported")
        sig = (ready, state, stage, gpu)
        parts = [f"ready={ready}", f"state={state}"]
        if stage:
            parts.append(f"stage={stage}")
        if gpu:
            parts.append(f"gpu={gpu}")
        printer.emit(sig, f"[native] {' '.join(parts)}", force=ready or state in {"failed", "cancelled"})

    return _log


def _make_native_prep_logger(ident: str) -> Any:
    printer = _ThrottledProgress(min_interval=10.0)
    short = str(ident)[:8]

    def _log(s: dict[str, Any]) -> None:
        state = s.get("state")
        models = s.get("models") if isinstance(s.get("models"), list) else []
        total_cnt = len(models)
        ready_cnt = sum(1 for m in models if isinstance(m, dict) and m.get("state") == "ready")
        failed_cnt = sum(1 for m in models if isinstance(m, dict) and m.get("state") == "failed")
        skipped_cnt = sum(1 for m in models if isinstance(m, dict) and m.get("state") == "skipped_disk_limit")
        active = [m for m in models if isinstance(m, dict) and m.get("state") == "downloading"]

        active_desc: list[str] = []
        pct_buckets: list[tuple[str, int]] = []
        for item in active[:3]:
            fname = Path(str(item.get("name") or "?")).name
            done_b = item.get("bytes")
            tot_b = item.get("total")
            if isinstance(done_b, (int, float)) and isinstance(tot_b, (int, float)) and tot_b > 0:
                pct = int(min(100, (done_b / tot_b) * 100))
                pct_buckets.append((fname, pct // 5))
                active_desc.append(f"{fname} {_format_bytes(done_b)}/{_format_bytes(tot_b)} ({pct}%)")
            else:
                pct_buckets.append((fname, -1))
                active_desc.append(fname)
        if len(active) > 3:
            active_desc.append(f"+{len(active) - 3} more")

        summary = [f"state={state}"]
        if total_cnt:
            summary.append(f"ready={ready_cnt}/{total_cnt}")
        if failed_cnt:
            summary.append(f"failed={failed_cnt}")
        if skipped_cnt:
            summary.append(f"disk_skipped={skipped_cnt}")
        line = f"[native-prep {short}] {' '.join(summary)}"
        if active_desc:
            line += " | downloading: " + ", ".join(active_desc)
        sig = (state, ready_cnt, failed_cnt, skipped_cnt, tuple(pct_buckets))
        printer.emit(sig, line, force=state in {"ready", "completed", "failed", "cancelled", "partial_disk_limit"})

    return _log


def _make_native_run_logger(prefix: str = "native-run") -> Any:
    printer = _ThrottledProgress(min_interval=10.0)

    def _log(p: dict[str, Any]) -> None:
        pid = str(p.get("prompt_id") or "")[:8]
        state = p.get("state") or "running"
        pos = p.get("queue_position")
        pending = p.get("queue_pending")
        elapsed = p.get("elapsed_s")
        parts = [f"state={state}"]
        if pos is not None:
            parts.append(f"pos={pos}")
        if pending is not None and state == "queued":
            parts.append(f"pending={pending}")
        if elapsed is not None:
            parts.append(f"elapsed={int(elapsed)}s")
        sig = (state, pos)
        printer.emit(sig, f"[{prefix} {pid}] {' '.join(parts)}")

    return _log


def _make_model_wait_logger(model_id: str) -> Any:
    printer = _ThrottledProgress(min_interval=10.0)
    short = str(model_id)[:8]

    def _log(m: dict[str, Any]) -> None:
        model_state = m.get("state")
        task = m.get("task") if isinstance(m.get("task"), dict) else {}
        task_state = task.get("state")
        done_b = task.get("bytes")
        tot_b = task.get("total")
        speed = task.get("speed")
        attempt = task.get("attempt")
        parts = [f"state={task_state or model_state}"]
        pct_bucket = -1
        if isinstance(done_b, (int, float)) and isinstance(tot_b, (int, float)) and tot_b > 0:
            pct = int(min(100, (done_b / tot_b) * 100))
            pct_bucket = pct // 5
            parts.append(f"{_format_bytes(done_b)}/{_format_bytes(tot_b)} ({pct}%)")
        elif isinstance(done_b, (int, float)) and done_b > 0:
            parts.append(_format_bytes(done_b))
        if isinstance(speed, (int, float)) and speed > 0:
            parts.append(f"{_format_bytes(speed)}/s")
        if isinstance(attempt, int) and attempt > 1:
            parts.append(f"attempt={attempt}")
        sig = (model_state, task_state, pct_bucket, attempt)
        printer.emit(
            sig,
            f"[model {short}] {' '.join(parts)}",
            force=model_state in {"ready", "failed", "cancelled"},
        )

    return _log


def _make_models_batch_wait_logger() -> Any:
    printer = _ThrottledProgress(min_interval=10.0)

    def _log(progress: dict[str, Any]) -> None:
        total = int(progress.get("total") or 0)
        ready = int(progress.get("ready") or 0)
        failed = int(progress.get("failed") or 0)
        cancelled = int(progress.get("cancelled") or 0)
        active = progress.get("active") if isinstance(progress.get("active"), list) else []
        parts = [f"ready={ready}/{total}"]
        if failed:
            parts.append(f"failed={failed}")
        if cancelled:
            parts.append(f"cancelled={cancelled}")
        active_desc: list[str] = []
        pct_buckets: list[tuple[str, int]] = []
        for item in active[:3]:
            fname = Path(str(item.get("filename") or item.get("id") or "?")).name
            task = item.get("task") if isinstance(item.get("task"), dict) else {}
            done_b = task.get("bytes")
            tot_b = task.get("total")
            if isinstance(done_b, (int, float)) and isinstance(tot_b, (int, float)) and tot_b > 0:
                pct = int(min(100, (done_b / tot_b) * 100))
                pct_buckets.append((fname, pct // 5))
                active_desc.append(f"{fname} {_format_bytes(done_b)}/{_format_bytes(tot_b)} ({pct}%)")
            else:
                pct_buckets.append((fname, -1))
                active_desc.append(f"{fname}({item.get('state')})")
        if len(active) > 3:
            active_desc.append(f"+{len(active) - 3} more")
        line = f"[models-wait] {' '.join(parts)}"
        if active_desc:
            line += " | " + ", ".join(active_desc)
        sig = (ready, failed, cancelled, tuple(pct_buckets))
        printer.emit(sig, line, force=(ready + failed + cancelled) >= total)

    return _log


def _make_job_wait_logger(prefix: str = "job") -> Any:
    printer = _ThrottledProgress(min_interval=10.0)

    def _log(j: dict[str, Any]) -> None:
        jid = str(j.get("id") or "")[:8]
        state = j.get("state")
        stage = j.get("stage")
        retry_info = j.get("allocation_retry") if isinstance(j.get("allocation_retry"), dict) else None
        attempt = retry_info.get("attempt") if retry_info else None
        retries_used = retry_info.get("retries_used") if retry_info else None
        last_err = retry_info.get("last_error_code") if retry_info else None
        parts = [f"state={state}"]
        if stage:
            parts.append(f"stage={stage}")
        if retry_info and (retry_info.get("active") or (retries_used or 0) > 0):
            if attempt is not None:
                parts.append(f"attempt={attempt}")
            if retries_used is not None:
                parts.append(f"retries={retries_used}")
            if last_err:
                parts.append(f"last_err={last_err}")
        sig = (state, stage, attempt, retries_used, last_err)
        printer.emit(
            sig,
            f"[{prefix} {jid}] {' '.join(parts)}",
            force=state in {"completed", "failed", "cancelled"},
        )

    return _log


def _redact_api_access(data: Any) -> Any:
    """Mask path_code and any URL containing it unless --show-secrets is explicitly passed."""
    if not isinstance(data, dict):
        return data
    raw_code = data.get("path_code")
    secret = raw_code if isinstance(raw_code, str) and raw_code.strip() else None

    def _scrub(obj: Any) -> Any:
        if isinstance(obj, str):
            if secret and secret in obj:
                return obj.replace(secret, "<redacted>")
            return obj
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k == "path_code" and isinstance(v, str) and v:
                    out[k] = f"{v[:4]}...<redacted>" if len(v) > 8 else "<redacted>"
                else:
                    out[k] = _scrub(v)
            return out
        if isinstance(obj, list):
            return [_scrub(item) for item in obj]
        return obj

    scrubbed = _scrub(data)
    if secret:
        scrubbed["secrets_redacted"] = True
    return scrubbed


def _extract_param_keys(manifest: dict[str, Any]) -> list[str]:
    raw_params = manifest.get("parameters")
    if isinstance(raw_params, dict):
        return [str(k) for k in raw_params.keys()]
    if isinstance(raw_params, list):
        keys: list[str] = []
        for item in raw_params:
            if isinstance(item, dict):
                name = item.get("name") or item.get("parameter") or item.get("id")
                if isinstance(name, str) and name:
                    keys.append(name)
        return keys
    return []


def _summarize_workflow_row(row: dict[str, Any]) -> dict[str, Any]:
    manifest = row.get("manifest") if isinstance(row.get("manifest"), dict) else {}
    return {
        "id": row.get("id"),
        "workflow_key": row.get("workflow_key"),
        "workflow_version": row.get("workflow_version"),
        "model_id": row.get("model_id"),
        "title": manifest.get("title") or row.get("title"),
        "modality": manifest.get("modality") or row.get("modality"),
        "state": row.get("state"),
        "active": bool(row.get("active")),
        "review_approved": bool(row.get("review_approved")),
        "smoke_test_kind": row.get("smoke_test_kind"),
        "compute_spec": manifest.get("compute_spec"),
        "parameter_keys": _extract_param_keys(manifest),
        "updated_at": row.get("updated_at"),
    }


def _summarize_account_row(row: dict[str, Any]) -> dict[str, Any]:
    active_cnt = int(row.get("active_instance_count") or 0)
    return {
        "account_id": row.get("account_id"),
        "alias": row.get("alias"),
        "status": row.get("status"),
        "enabled": row.get("enabled"),
        "archived": bool(row.get("archived")),
        "allow_allocation": bool(row.get("allow_allocation")),
        "colab_connected": bool(row.get("colab_connected")),
        "colab_auth_state": row.get("colab_auth_state"),
        "drive_connected": bool(row.get("drive_connected")),
        "drive_account_id": row.get("drive_account_id"),
        "drive_account_alias": row.get("drive_account_alias"),
        "active_instance_count": active_cnt,
        "instance_count": int(row.get("instance_count") or 0),
        "idle": active_cnt == 0,
    }


def _summarize_job_row(row: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "id": row.get("id"),
        "state": row.get("state"),
        "stage": row.get("stage"),
        "workflow_key": row.get("workflow_key"),
        "workflow_version": row.get("workflow_version"),
        "model_id": row.get("model_id"),
        "provider": row.get("provider"),
        "account_id": row.get("account_id"),
        "account_alias_snapshot": row.get("account_alias_snapshot"),
        "instance_id": row.get("instance_id"),
        "gpu_reported": row.get("gpu_reported"),
        "error_code": row.get("error_code"),
        "error_message": row.get("error_message"),
        "created_at": row.get("created_at"),
        "completed_at": row.get("completed_at"),
    }
    if row.get("allocation_retry") is not None:
        summary["allocation_retry"] = row["allocation_retry"]
    return summary


_ACTIVE_MODEL_STATES = frozenset({"pending", "resolving", "downloading", "verifying", "uploading"})
_NATIVE_STATUS_BULKY_KEYS = frozenset(
    {"events", "timeouts", "model_storage_defaults", "native_ssh_account_eligibility", "timing_details"}
)


def _summarize_native_status(raw: Any, *, include_events: bool = False, full: bool = False) -> Any:
    if full or not isinstance(raw, dict):
        return raw
    events = raw.get("events") if isinstance(raw.get("events"), list) else []
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k in _NATIVE_STATUS_BULKY_KEYS:
            continue
        out[k] = v
    if include_events:
        out["events"] = events
    else:
        out["event_count"] = len(events)
        if events:
            out["last_event"] = events[0]
    return out


def _summarize_model_library_item(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row.get("id"),
        "filename": row.get("filename"),
        "model_type": row.get("model_type"),
        "state": row.get("state"),
        "size": row.get("size"),
        "architecture": row.get("architecture"),
        "source": row.get("source"),
    }


def _summarize_inspect_dep(dep: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "node_id",
        "node_type",
        "field",
        "model_type",
        "reference",
        "required",
        "status",
        "match_kind",
        "source_hint",
        "source_hint_via",
        "air_urn",
        "matched_library_models",
        "near_duplicates",
    )
    return {k: dep[k] for k in keep if k in dep and dep[k] not in (None, [], {})}


def _add_single_model_item(
    client: StudioClient,
    *,
    url: str,
    model_type: str | None,
    filename: str | None = None,
    sha256: str | None = None,
    no_prepare: bool = False,
) -> dict[str, Any]:
    resolved = client.resolve_model_url(url, model_type=model_type)
    files = resolved.get("files") or []
    chosen = None
    if filename:
        chosen = next(
            (f for f in files if f.get("filename") == filename or Path(str(f.get("filename") or "")).name == filename),
            None,
        )
    if chosen is None and len(files) == 1:
        chosen = files[0]
    if chosen is None and files and not filename:
        return {
            "requires_selection": True,
            "message": "该链接包含多个文件，请使用 --filename 指定要入库的文件",
            "files": files,
        }
    payload: dict[str, Any] = {
        "model_type": model_type or (chosen or {}).get("model_type") or "checkpoints",
        "download_url": (chosen or {}).get("download_url") or url,
        "source_url": (chosen or {}).get("source_url") or url,
        "filename": filename or (chosen or {}).get("filename") or Path(url.split("?")[0]).name,
    }
    if chosen:
        for field in ("source", "source_identity", "expected_sha256", "expected_size", "display_name"):
            if chosen.get(field) is not None:
                payload[field] = chosen[field]
    if sha256:
        payload["expected_sha256"] = sha256
    created = client.add_library_model(payload)
    model_id = created.get("id") or (created.get("model") or {}).get("id")
    created_state = created.get("state") or (created.get("model") or {}).get("state")
    prepared = None
    if model_id and not no_prepare and created_state != "ready":
        prepared = client.prepare_library_model(str(model_id))
    return {
        "created": created,
        "prepare": prepared,
        "model_id": str(model_id) if model_id else None,
        "state": created_state,
    }


def _resolve_workflow_param_names(row: dict[str, Any]) -> tuple[str, str, str]:
    """Return (prompt_key, negative_key, seed_key) for a workflow row."""
    manifest = row.get("manifest") if isinstance(row.get("manifest"), dict) else {}
    keys = _extract_param_keys(manifest)
    prompt_key = (
        "prompt"
        if "prompt" in keys
        else next((k for k in keys if _PROMPT_KEY_RE.search(k) and "neg" not in k.lower()), "prompt")
    )
    if "negative_prompt" in keys:
        negative_key = "negative_prompt"
    elif "negative" in keys:
        negative_key = "negative"
    else:
        negative_key = next((k for k in keys if _NEGATIVE_KEY_RE.search(k)), "negative_prompt")
    if "seed" in keys:
        seed_key = "seed"
    elif "noise_seed" in keys:
        seed_key = "noise_seed"
    else:
        seed_key = "seed"
    return prompt_key, negative_key, seed_key


def _emit(data: Any, *, compact: bool = False) -> None:
    if compact:
        print(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    else:
        print(json.dumps(data, ensure_ascii=False, indent=2))


def _read_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_config(data: dict[str, Any]) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(CONFIG_PATH, 0o600)
    except OSError:
        pass


def _resolve_connection(args: argparse.Namespace) -> tuple[str, str]:
    cfg = _read_config()
    base_url = (
        getattr(args, "base_url", None)
        or os.getenv("STUDIO_BASE_URL")
        or cfg.get("base_url")
        or "http://127.0.0.1:8788"
    )
    token = (
        getattr(args, "token", None)
        or os.getenv("STUDIO_API_TOKEN")
        or cfg.get("token")
        or ""
    )
    return str(base_url).rstrip("/"), str(token).strip()


def _parse_kv(items: list[str] | None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for raw in items or []:
        key, sep, val = raw.partition("=")
        if not sep or not key.strip():
            raise StudioClientError(f"参数格式应为 key=value，收到：{raw!r}", code="CLI_INPUT")
        k = key.strip()
        try:
            parsed = json.loads(val)
        except ValueError:
            parsed = val
        result[k] = parsed
    return result


def _parse_refs(items: list[str] | None) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    for raw in items or []:
        key, sep, path = raw.partition("=")
        if not sep or not key.strip() or not path.strip():
            raise StudioClientError(f"参考图格式应为 param_key=./file.png，收到：{raw!r}", code="CLI_INPUT")
        refs.append((key.strip(), path.strip()))
    return refs


def _gpu_spec(gpu: str | None) -> dict[str, str] | None:
    if not gpu:
        return None
    norm = gpu.strip().upper()
    if norm in {"CPU", "NONE"}:
        return {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"}
    if norm in {"T4_HIGHMEM", "T4-HIGHMEM", "T4 HIGHMEM"}:
        return {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"}
    return {"variant": "VARIANT_GPU", "accelerator": norm, "shape": "SHAPE_STANDARD"}


def _fuzzy_stem(name: str) -> list[str]:
    stem = Path(name).stem.lower()
    tokens = [t for t in _STEM_CLEAN_RE.split(stem) if len(t) >= 2 and t not in {"fp8", "fp16", "bf16", "safetensors", "ckpt", "pt", "gguf", "comfy", "v1", "v2"}]
    return tokens


def _find_near_duplicates(dep: dict[str, Any], library_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ref = str(dep.get("reference") or "")
    ref_tokens = set(_fuzzy_stem(ref))
    if not ref_tokens:
        return []
    dep_type = dep.get("model_type")
    matches: list[tuple[float, dict[str, Any]]] = []
    for item in library_items:
        if item.get("state") != "ready":
            continue
        if dep_type and item.get("model_type") and item.get("model_type") != dep_type:
            continue
        cand_tokens = set(_fuzzy_stem(str(item.get("filename") or "")))
        if not cand_tokens:
            continue
        overlap = ref_tokens & cand_tokens
        if not overlap:
            continue
        score = len(overlap) / max(len(ref_tokens), len(cand_tokens))
        if score >= 0.45 or len(overlap) >= 2:
            matches.append(
                (
                    score,
                    {
                        "id": item.get("id"),
                        "filename": item.get("filename"),
                        "model_type": item.get("model_type"),
                        "size": item.get("size"),
                        "similarity": round(score, 2),
                    },
                )
            )
    matches.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _, entry in matches[:5]]


def _resolve_workflow_row(client: StudioClient, ident: str, version: str | None = None) -> dict[str, Any]:
    rows = client.list_workflows()
    exact_id = next((r for r in rows if r.get("id") == ident), None)
    if exact_id:
        return exact_id
    by_key = [r for r in rows if r.get("workflow_key") == ident]
    if version is not None:
        by_ver = [r for r in by_key if str(r.get("workflow_version")) == str(version)]
        if by_ver:
            return by_ver[0]
    published_active = [r for r in by_key if r.get("state") == "published" and r.get("active")]
    if published_active:
        return published_active[0]
    published = [r for r in by_key if r.get("state") == "published"]
    if published:
        return published[0]
    if by_key:
        return by_key[0]
    raise StudioClientError(f"找不到工作流：{ident}", code="WORKFLOW_NOT_FOUND")


# ── Command Handlers ─────────────────────────────────────────────────────────


def _cmd_config(args: argparse.Namespace) -> Any:
    cfg = _read_config()
    if args.config_cmd == "show":
        base_url, token = _resolve_connection(args)
        masked = f"{token[:6]}...{token[-4:]}" if len(token) > 12 else ("***" if token else "")
        return {
            "config_path": str(CONFIG_PATH),
            "base_url": base_url,
            "token_configured": bool(token),
            "token_preview": masked,
        }
    if args.config_cmd == "set":
        if args.set_base_url:
            cfg["base_url"] = args.set_base_url.rstrip("/")
        if args.set_token is not None:
            cfg["token"] = args.set_token.strip()
        _write_config(cfg)
        return {"saved": True, "config_path": str(CONFIG_PATH), "base_url": cfg.get("base_url")}
    raise StudioClientError("未知的 config 子命令")


def _cmd_status(client: StudioClient, _args: argparse.Namespace) -> Any:
    health = client.health()
    settings_data = client.settings()
    usage_data = client.usage()
    instances = client.list_instances()
    active_instances = [
        {
            "id": inst.get("id"),
            "instance_pool": inst.get("instance_pool"),
            "state": inst.get("state"),
            "gpu_reported": inst.get("gpu_reported"),
            "account_alias_snapshot": inst.get("account_alias_snapshot"),
            "retention_mode": inst.get("retention_mode"),
            "current_job_id": inst.get("current_job_id"),
            "idle_deadline_at": inst.get("idle_deadline_at"),
            "hard_deadline_at": inst.get("hard_deadline_at"),
        }
        for inst in instances
        if isinstance(inst, dict) and not inst.get("runtime_deleted") and inst.get("state") != "deleted"
    ]
    native_st = client.native_status()
    usage_summary = {
        k: usage_data.get(k)
        for k in (
            "timezone",
            "local_date",
            "today_actual_cu",
            "history_actual_cu",
            "daily_cap_cu",
            "balance_floor_cu",
            "active_sessions",
            "fuse",
            "cu_guard",
        )
        if isinstance(usage_data, dict) and k in usage_data
    }
    return {
        "health": health,
        "real_enabled": settings_data.get("real_enabled"),
        "storage": settings_data.get("storage"),
        "usage": usage_summary,
        "native": {
            "active": bool(
                native_st.get("instance_id")
                or native_st.get("ready")
                or native_st.get("state") not in {None, "stopped", "deleted"}
            ),
            "state": native_st.get("state"),
            "stage": native_st.get("stage"),
            "ready": native_st.get("ready"),
            "instance_id": native_st.get("instance_id"),
            "gpu_reported": native_st.get("gpu_reported"),
        },
        "active_instances": active_instances,
        "total_instance_records": len(instances),
    }


def _cmd_models(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.models_cmd
    if sub == "list":
        data = client.list_model_library(
            model_type=args.model_type,
            query=args.query,
            state=args.state,
            architecture=args.architecture,
        )
        if not isinstance(data, dict):
            return data
        items = data.get("items") if isinstance(data.get("items"), list) else []
        if args.summary:
            out: dict[str, Any] = {}
            if "statistics" in data:
                out["statistics"] = data["statistics"]
            out["matched_count"] = len(items)
            out["items"] = [_summarize_model_library_item(m) for m in items if isinstance(m, dict)]
            for extra_k, extra_v in data.items():
                if extra_k not in {"statistics", "items", "types"}:
                    out[extra_k] = extra_v
            return out
        ordered: dict[str, Any] = {}
        if "statistics" in data:
            ordered["statistics"] = data["statistics"]
        for k, v in data.items():
            if k != "statistics":
                ordered[k] = v
        return ordered
    if sub == "inspect":
        src = args.source
        if src.startswith(("http://", "https://")):
            payload = {"url": src}
        else:
            raw = load_json_file(src)
            payload = raw if isinstance(raw, dict) else {"workflow": raw}
        result = client.inspect_workflow_models(payload)
        lib = client.list_model_library()
        lib_items = lib.get("items") or []
        by_id = {item.get("id"): item for item in lib_items if isinstance(item, dict) and item.get("id")}
        exact_ready, suspected_duplicates, missing_with_hint, missing_no_source = [], [], [], []
        for dep in result.get("dependencies") or []:
            if dep.get("status") == "matched":
                exact_ready.append({**dep, "match_kind": "identity"})
                continue
            if dep.get("status") == "needs_confirmation" and dep.get("candidates"):
                ready_cands = [
                    {
                        "id": by_id[cid].get("id"),
                        "filename": by_id[cid].get("filename"),
                        "relative_path": by_id[cid].get("relative_path") or by_id[cid].get("filename"),
                        "model_type": by_id[cid].get("model_type"),
                        "size": by_id[cid].get("size"),
                    }
                    for cid in dep["candidates"]
                    if cid in by_id and by_id[cid].get("state") == "ready"
                ]
                mk = dep.get("match_kind")
                if ready_cands and (mk == "exact_filename" or (mk is None and len(ready_cands) == 1)):
                    exact_ready.append({**dep, "match_kind": mk or "exact_filename", "matched_library_models": ready_cands})
                    continue
                if ready_cands:
                    enriched_cand = {**dep, "matched_library_models": ready_cands}
                    suspected_duplicates.append(enriched_cand)
                    if dep.get("source_hint"):
                        missing_with_hint.append(enriched_cand)
                    else:
                        missing_no_source.append(enriched_cand)
                    continue
            near = _find_near_duplicates(dep, lib_items)
            enriched = {**dep, "near_duplicates": near}
            if near:
                suspected_duplicates.append(enriched)
            if dep.get("source_hint"):
                missing_with_hint.append(enriched)
            else:
                missing_no_source.append(enriched)
        dedupe_report = {
            "ready_exact": [_summarize_inspect_dep(d) for d in exact_ready] if args.summary else exact_ready,
            "suspected_duplicates": (
                [_summarize_inspect_dep(d) for d in suspected_duplicates] if args.summary else suspected_duplicates
            ),
            "missing_with_hint": (
                [_summarize_inspect_dep(d) for d in missing_with_hint] if args.summary else missing_with_hint
            ),
            "missing_no_source": (
                [_summarize_inspect_dep(d) for d in missing_no_source] if args.summary else missing_no_source
            ),
        }
        ordered_inspect: dict[str, Any] = {}
        for k in (
            "models_ready",
            "models_ready_strict",
            "models_ready_by_filename",
            "summary",
            "warnings",
            "format",
            "node_count",
            "civitai_air_hints",
        ):
            if k in result:
                ordered_inspect[k] = result[k]
        ordered_inspect["dedupe_report"] = dedupe_report
        if not args.summary:
            for k, v in result.items():
                if k not in ordered_inspect:
                    ordered_inspect[k] = v
        return ordered_inspect
    if sub == "search":
        return client.search_models(args.query)
    if sub == "resolve":
        return client.resolve_model_url(args.url, model_type=args.model_type)
    if sub == "tasks":
        return {"tasks": client.list_model_tasks()}
    if sub == "prepare":
        task = client.prepare_library_model(args.model_id, action=args.action)
        if args.wait:
            final_model = client.wait_library_model(
                args.model_id,
                timeout=args.timeout,
                on_progress=_make_model_wait_logger(args.model_id),
            )
            return {"prepare": task, "final": final_model}
        return {"prepare": task}
    if sub == "wait":
        target_ids = list(args.model_ids or [])
        if args.all_active:
            lib = client.list_model_library()
            active_ids = [
                str(item["id"])
                for item in (lib.get("items") or [])
                if isinstance(item, dict) and item.get("id") and item.get("state") in _ACTIVE_MODEL_STATES
            ]
            target_ids = list(dict.fromkeys([*target_ids, *active_ids]))
        if not target_ids:
            if args.all_active:
                return {
                    "all_ready": True,
                    "summary": {"total": 0, "ready": 0, "failed": 0, "cancelled": 0},
                    "models": [],
                }
            raise StudioClientError("请提供至少一个 model_id，或使用 --all-active", code="CLI_INPUT")
        return client.wait_library_models(
            target_ids,
            timeout=args.timeout,
            on_progress=_make_models_batch_wait_logger(),
        )
    if sub == "cancel-task":
        return client.cancel_model_task(args.task_id)
    if sub == "add":
        urls = list(args.urls or [])
        batch_specs: list[dict[str, Any]] = []
        if args.from_json:
            raw_batch = load_json_file(args.from_json)
            if isinstance(raw_batch, dict):
                raw_batch = raw_batch.get("items") or raw_batch.get("models") or []
            if not isinstance(raw_batch, list) or not raw_batch:
                raise StudioClientError("--from-json 文件必须包含非空模型对象数组", code="CLI_INPUT")
            for idx, entry in enumerate(raw_batch):
                if not isinstance(entry, dict) or not entry.get("url"):
                    raise StudioClientError(f"--from-json 第 {idx + 1} 项缺少 url 字段", code="CLI_INPUT")
                batch_specs.append(
                    {
                        "url": str(entry["url"]),
                        "model_type": entry.get("model_type") or entry.get("type") or args.model_type,
                        "filename": entry.get("filename"),
                        "sha256": entry.get("sha256") or entry.get("expected_sha256"),
                    }
                )
        for u in urls:
            batch_specs.append(
                {
                    "url": u,
                    "model_type": args.model_type,
                    "filename": args.filename if len(urls) == 1 and not args.from_json else None,
                    "sha256": args.sha256 if len(urls) == 1 and not args.from_json else None,
                }
            )
        if not batch_specs:
            raise StudioClientError("请提供 --url（可重复）或 --from-json <file>", code="CLI_INPUT")

        # Preserve exact single-model response contract when adding a single --url without --from-json.
        if len(batch_specs) == 1 and not args.from_json:
            spec = batch_specs[0]
            if not spec["model_type"]:
                raise StudioClientError("单条入库必须提供 --type", code="CLI_INPUT")
            outcome = _add_single_model_item(
                client,
                url=spec["url"],
                model_type=spec["model_type"],
                filename=spec["filename"],
                sha256=spec["sha256"],
                no_prepare=args.no_prepare,
            )
            if outcome.get("requires_selection"):
                return outcome
            created = outcome["created"]
            prepared = outcome["prepare"]
            model_id = outcome["model_id"]
            if args.wait and model_id:
                final_model = client.wait_library_model(
                    model_id,
                    timeout=args.timeout,
                    on_progress=_make_model_wait_logger(model_id),
                )
                return {"created": created, "prepare": prepared, "final": final_model}
            if prepared is not None:
                return {"created": created, "prepare": prepared}
            return created

        # Batch ingestion path: enqueue all items concurrently, then optionally wait on all IDs together.
        results: list[dict[str, Any]] = []
        wait_ids: list[str] = []
        for spec in batch_specs:
            if not spec.get("model_type"):
                results.append(
                    {
                        "url": spec["url"],
                        "ok": False,
                        "error": "缺少 model_type（可在 JSON 条目中指定 type/model_type 或传 --type 作为默认值）",
                    }
                )
                continue
            try:
                outcome = _add_single_model_item(
                    client,
                    url=spec["url"],
                    model_type=str(spec["model_type"]),
                    filename=spec.get("filename"),
                    sha256=spec.get("sha256"),
                    no_prepare=args.no_prepare,
                )
                if outcome.get("requires_selection"):
                    results.append({"url": spec["url"], "ok": False, **outcome})
                else:
                    mid = outcome.get("model_id")
                    if mid:
                        wait_ids.append(mid)
                    results.append(
                        {
                            "url": spec["url"],
                            "ok": True,
                            "model_id": mid,
                            "created": outcome["created"],
                            **({"prepare": outcome["prepare"]} if outcome.get("prepare") is not None else {}),
                        }
                    )
            except StudioClientError as exc:
                results.append({"url": spec["url"], "ok": False, **exc.to_dict()})

        wait_result = None
        if args.wait and wait_ids:
            wait_result = client.wait_library_models(
                wait_ids,
                timeout=args.timeout,
                on_progress=_make_models_batch_wait_logger(),
            )
        ok_count = sum(1 for r in results if r.get("ok"))
        failed_count = len(results) - ok_count
        summary: dict[str, Any] = {
            "total": len(results),
            "submitted": ok_count,
            "failed": failed_count,
        }
        if args.wait:
            summary["all_ready"] = (
                failed_count == 0
                and ok_count == len(results)
                and wait_result is not None
                and bool(wait_result.get("all_ready"))
            )
        payload = {
            "summary": summary,
            "results": results,
            **({"wait": wait_result} if wait_result is not None else {}),
        }
        batch_ok = failed_count == 0 and (not args.wait or bool(summary.get("all_ready")))
        return _ExitResult(payload, exit_code=0 if batch_ok else 1)
    raise StudioClientError("未知的 models 子命令")


def _build_native_prep_payload(workflow_path: str | None, ref: str | None) -> dict[str, Any]:
    if bool(workflow_path) == bool(ref):
        raise StudioClientError("请提供本地工作流文件路径，或使用 --ref comfy:<name>.json（二选一）", code="CLI_INPUT")
    if ref:
        return {"workflow_ref": parse_workflow_ref(ref)}
    raw = load_json_file(str(workflow_path))
    if (
        isinstance(raw, dict)
        and set(raw).issubset({"workflow", "workflow_ref", "dependencies"})
        and ("workflow" in raw) != ("workflow_ref" in raw)
    ):
        return raw
    return {"workflow": raw}


def _cmd_native(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.native_cmd
    if sub == "status":
        return _summarize_native_status(
            client.native_status(),
            include_events=args.events,
            full=args.full,
        )
    if sub == "telemetry":
        return client.native_telemetry(refresh=args.refresh)
    if sub == "start":
        payload: dict[str, Any] = {}
        if args.gpu:
            payload["spec"] = _gpu_spec(args.gpu)
        if args.account_id:
            payload["account_id"] = args.account_id
        if args.storage:
            payload["model_storage_mode"] = args.storage
        if args.idle_minutes is not None:
            payload["retain_idle_minutes"] = args.idle_minutes
        if args.max_minutes is not None:
            payload["max_runtime_minutes"] = args.max_minutes
        started = client.native_start(payload)
        if args.wait:
            ready = client.wait_native_ready(timeout=args.timeout, on_progress=_make_native_start_logger())
            return {"started": started, "status": ready}
        return started
    if sub == "prep":
        payload = _build_native_prep_payload(args.workflow, args.ref)
        started = client.native_prep_models(payload)
        ident = started.get("id") or started.get("job_id")
        if args.wait and ident:
            final = client.wait_native_prep(
                str(ident),
                timeout=args.timeout,
                on_progress=_make_native_prep_logger(str(ident)),
            )
            return {"started": started, "final": final}
        return started
    if sub in {"workflows", "workflow"}:
        wf_sub = args.native_workflows_cmd
        if wf_sub == "list":
            return client.native_workflows_list(refresh=args.refresh)
        if wf_sub == "pull":
            raw_bytes, meta = client.native_workflows_pull(args.name)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(raw_bytes)
                return {**meta, "saved_to": str(out_path.resolve())}
            try:
                content: Any = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                content = raw_bytes.decode("utf-8", errors="replace")
            return {**meta, "workflow": content}
        if wf_sub == "push":
            src_path = Path(args.file)
            if not src_path.is_file():
                raise StudioClientError(f"本地工作流文件不存在：{src_path}", code="FILE_NOT_FOUND")
            target_name = args.name or src_path.name
            return client.native_workflows_push(
                target_name,
                src_path.read_bytes(),
                overwrite=args.overwrite,
                refresh=not args.no_refresh,
                via_userdata=args.userdata,
                sync_local=src_path if args.sync_local else None,
            )
        raise StudioClientError("未知的 native workflows 子命令")
    if sub == "object-info":
        data = client.native_object_info(nodes=args.node)
        if args.keys_only and isinstance(data, dict):
            return {"node_count": len(data), "nodes": sorted(data.keys())}
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return {"saved_to": str(out_path.resolve()), "node_count": len(data) if isinstance(data, dict) else 0}
        return data
    if sub == "plugins":
        return client.native_plugins(include_live=not args.no_live)
    if sub == "logs":
        return client.native_logs(tail=args.tail, raw=args.raw)
    if sub == "queue":
        if args.clear or args.delete:
            action = client.native_queue_update(clear=args.clear, delete_ids=args.delete)
            return {"updated": True, "response": action, "queue": client.native_queue()}
        q = client.native_queue()
        running = q.get("queue_running") if isinstance(q, dict) and isinstance(q.get("queue_running"), list) else []
        pending = q.get("queue_pending") if isinstance(q, dict) and isinstance(q.get("queue_pending"), list) else []
        return {
            "running_count": len(running),
            "pending_count": len(pending),
            "running_prompt_ids": [item[1] for item in running if isinstance(item, list) and len(item) >= 2],
            "pending_prompt_ids": [item[1] for item in pending if isinstance(item, list) and len(item) >= 2],
            "raw": q,
        }
    if sub == "interrupt":
        return client.native_interrupt(prompt_id=args.prompt_id)
    if sub == "history":
        return client.native_history(args.prompt_id, max_items=args.max_items)
    if sub == "wait":
        return client.native_wait(
            args.prompt_id,
            out_dir=args.out,
            timeout=args.timeout,
            on_progress=_make_native_run_logger("native-wait"),
        )
    if sub == "free-memory":
        return client.native_free_memory()
    if sub == "restart":
        return client.native_restart(instance_id=args.instance_id)
    if sub == "run":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        prep_result: dict[str, Any] | None = None
        if args.prep:
            try:
                started_prep = client.native_prep_models({"workflow": graph})
                prep_id = started_prep.get("id") or started_prep.get("job_id")
                if prep_id:
                    final_prep = client.wait_native_prep(
                        str(prep_id),
                        timeout=args.prep_timeout,
                        on_progress=_make_native_prep_logger(str(prep_id)),
                    )
                    prep_result = {"started": started_prep, "final": final_prep}
                    if final_prep.get("state") not in {"ready", "completed"}:
                        raise StudioClientError(
                            final_prep.get("message") or f"原生模型预热未就绪：{final_prep.get('state')}",
                            code="NATIVE_PREP_FAILED",
                            detail=final_prep,
                        )
                else:
                    prep_result = {"started": started_prep}
            except StudioClientError as exc:
                if exc.code == "NATIVE_NOT_LOCAL":
                    _stderr("[native-prep] skipped (drive_mount mode)")
                    prep_result = {"skipped": True, "reason": "drive_mount"}
                else:
                    raise
        run_res = client.native_run(
            graph,
            out_dir=args.out,
            timeout=args.timeout,
            on_progress=_make_native_run_logger("native-run"),
        )
        if prep_result is not None:
            return {**run_res, "prep": prep_result}
        return run_res
    raise StudioClientError("未知的 native 子命令")


def _cmd_native_api(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.native_api_cmd
    if sub == "settings":
        data = client.native_api_settings()
        return data if args.show_secrets else _redact_api_access(data)
    if sub == "template":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        placeholders = {
            "prompt": not args.no_prompt,
            "negative_prompt": not args.no_negative,
            "seed": not args.no_seed,
            "width": not args.no_width,
            "height": not args.no_height,
        }
        result = client.native_api_check(
            graph,
            check_live_nodes=not args.no_live_check,
            generate_template=True,
            placeholders=placeholders,
        )
        if args.out and isinstance(result.get("template"), dict):
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result["template"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            result = {**result, "saved_to": str(out_path.resolve())}
        return result
    if sub == "check":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        key_id = "__weak__" if args.weak else args.key_id
        res = client.native_api_check(
            graph,
            key_id=key_id,
            check_live_nodes=not args.no_live_check,
            generate_template=False,
        )
        if args.summary and isinstance(res, dict):
            mi = res.get("model_inspection") if isinstance(res.get("model_inspection"), dict) else {}
            non_ready = [
                _summarize_inspect_dep(d)
                for d in (mi.get("dependencies") or [])
                if isinstance(d, dict)
                and d.get("required", True)
                and not d.get("disabled")
                and d.get("status") != "matched"
                and not (d.get("status") == "needs_confirmation" and d.get("match_kind") == "exact_filename")
            ]
            return {
                "ok": res.get("ok"),
                "valid_graph": res.get("valid_graph"),
                "node_count": res.get("node_count"),
                "warnings": res.get("warnings"),
                "known_markers": res.get("known_markers"),
                "unknown_markers": res.get("unknown_markers"),
                "approved_check": res.get("approved_check"),
                "live_nodes": res.get("live_nodes"),
                "models_ready": mi.get("models_ready"),
                "models_ready_strict": mi.get("models_ready_strict"),
                "model_summary": mi.get("summary"),
                "non_ready_dependencies": non_ready,
            }
        return res
    if sub == "test":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        return client.native_api_test(
            graph,
            prompt=args.prompt,
            negative=args.negative,
            nl=args.nl,
            seed=args.seed,
            width=args.width,
            height=args.height,
            out_dir=args.out,
            timeout=args.timeout,
            on_progress=_make_native_run_logger("native-api-test"),
        )
    raise StudioClientError("未知的 native-api 子命令")


def _cmd_workflow(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.workflow_cmd
    if sub == "list":
        rows = client.list_workflows(model_id=args.model_id)
        if args.state:
            rows = [r for r in rows if isinstance(r, dict) and r.get("state") == args.state]
        if args.active_only:
            rows = [r for r in rows if isinstance(r, dict) and r.get("active")]
        if not args.full:
            rows = [_summarize_workflow_row(r) for r in rows if isinstance(r, dict)]
        return {"workflows": rows}
    if sub == "get":
        return _resolve_workflow_row(client, args.workflow, version=args.version)
    if sub == "schema":
        row = _resolve_workflow_row(client, args.workflow)
        return client.workflow_schema(row["id"])
    if sub == "scaffold":
        raw_graph = load_json_file(args.api_graph)
        payload: dict[str, Any] = {
            "api_graph": raw_graph,
            "from_native": args.from_native,
            "version": args.version,
        }
        if args.object_info:
            payload["object_info"] = load_json_file(args.object_info)
        if args.key:
            payload["workflow_key"] = args.key
        if args.model_id:
            payload["model_id"] = args.model_id
        if args.title:
            payload["title"] = args.title
        if args.gpu:
            payload["compute_spec"] = _gpu_spec(args.gpu)
        result = client.scaffold_workflow(payload)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result["draft"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return {"saved_to": str(out_path.resolve()), "report": result["report"]}
        return result
    if sub == "upsert":
        bundle = load_json_file(args.draft)
        return client.upsert_workflow_draft(
            bundle,
            workflow_id=args.workflow_id,
            auto_validate=not args.no_validate,
        )
    if sub == "validate":
        return client.validate_workflow(args.workflow_id)
    if sub == "deps":
        return client.workflow_dependencies(args.workflow_id)
    if sub == "review":
        wf = _resolve_workflow_row(client, args.workflow_id)
        model_review = None
        if not args.skip_model:
            models = client.list_registered_models()
            model_row = next((m for m in models if m.get("model_id") == wf.get("model_id")), None)
            if model_row and not (model_row.get("review_approved") and model_row.get("license_accepted")):
                model_review = client.review_model(model_row["id"], confirmed=True, license_accepted=True)
        wf_review = client.review_workflow(wf["id"], confirmed=True)
        return {"model_review": model_review, "workflow_review": wf_review}
    if sub == "smoke":
        wf = _resolve_workflow_row(client, args.workflow_id)
        project_id = client.ensure_project(args.project_id)
        params = _parse_kv(args.param)
        asset_ids: list[str] = []
        for param_key, file_path in _parse_refs(args.ref):
            uploaded = client.upload_asset(project_id, file_path)
            aid = uploaded["id"]
            params[param_key] = aid
            asset_ids.append(aid)
        spec = {"key": _gpu_spec(args.gpu)} if args.gpu else None
        job = client.real_smoke(
            wf["id"],
            project_id=project_id,
            params=params,
            asset_ids=asset_ids,
            spec=spec,
            account_id=args.account_id,
        )
        if not args.wait:
            return {"job": job}
        final_job = client.wait_job(
            job["id"],
            timeout=args.timeout,
            wait_lease_deleted=True,
            max_attempts=args.max_attempts,
            on_progress=_make_job_wait_logger("smoke"),
        )
        saved = []
        if args.out and final_job.get("state") == "completed":
            saved = client.download_job_outputs(final_job["id"], args.out)
        return {"job": final_job, "outputs": saved}
    if sub == "publish":
        wf = _resolve_workflow_row(client, args.workflow_id)
        accepted = None
        if args.smoke_job:
            accepted = client.accept_smoke(wf["id"], args.smoke_job, confirmed=True)
        published = client.publish_workflow(wf["id"], confirmed=True)
        return {"accepted_smoke": accepted, "published": published}
    if sub == "delete":
        return client.delete_workflow(args.workflow_id)
    raise StudioClientError("未知的 workflow 子命令")


def _cmd_creation_api(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.creation_api_cmd
    if sub == "status":
        data = client.creation_api_status()
        return data if args.show_secrets else _redact_api_access(data)
    if sub == "export":
        wf = _resolve_workflow_row(client, args.workflow)
        tpl = client.creation_api_template(
            wf["id"],
            include_prompt=not args.no_prompt,
            include_negative=not args.no_negative,
            include_width=not args.no_width,
            include_height=not args.no_height,
            include_seed=not args.no_seed,
            prompt_prefix=args.prompt_prefix or "",
        )
        api_template = tpl["api_template"]
        placeholders = tpl.get("placeholders") if isinstance(tpl.get("placeholders"), dict) else {}
        saved_to = None
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(api_template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            saved_to = str(out_path.resolve())
        orig_w = (placeholders.get("%width%") or {}).get("original")
        orig_h = (placeholders.get("%height%") or {}).get("original")
        sample_w = args.width if args.width is not None else (orig_w if isinstance(orig_w, int) and not isinstance(orig_w, bool) else 1024)
        sample_h = args.height if args.height is not None else (orig_h if isinstance(orig_h, int) and not isinstance(orig_h, bool) else 1024)
        sample_seed = args.seed
        sample_graph = substitute_st_placeholders(
            api_template,
            prompt="sample verification prompt",
            negative="",
            seed=sample_seed,
            width=sample_w,
            height=sample_h,
        )
        key_id = "__weak_default__" if args.weak else args.key_id
        check_res = client.creation_api_check(sample_graph, key_id=key_id)
        return {
            "workflow": tpl["workflow"],
            "placeholders": placeholders,
            "json_params": tpl.get("json_params") or [],
            "saved_to": saved_to,
            "api_template": None if saved_to else api_template,
            "check": check_res,
        }
    if sub == "check":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        did_sub = False
        sample_values: dict[str, Any] | None = None
        if not args.no_substitute and (args.substitute or has_st_placeholders(graph)):
            did_sub = True
            sample_values = {
                "prompt": args.prompt,
                "negative": args.negative,
                **({"nl": args.nl} if args.nl is not None else {}),
                "seed": args.seed,
                "width": args.width,
                "height": args.height,
            }
            graph = substitute_st_placeholders(
                graph,
                prompt=args.prompt,
                negative=args.negative,
                nl=args.nl,
                seed=args.seed,
                width=args.width,
                height=args.height,
            )
        key_id = "__weak_default__" if args.weak else args.key_id
        res = client.creation_api_check(graph, key_id=key_id)
        if isinstance(res, dict):
            return {
                **res,
                "substituted": did_sub,
                **({"sample_values": sample_values} if sample_values is not None else {}),
            }
        return res
    if sub == "authorize":
        status = client.creation_api_status()
        key_row = next((k for k in (status.get("keys") or []) if k.get("id") == args.key_id), None)
        if not key_row:
            raise StudioClientError(f"找不到创作 API Key：{args.key_id}", code="KEY_NOT_FOUND")
        wf_ids = list(key_row.get("workflow_ids") or [])
        for wid in args.add or []:
            resolved = _resolve_workflow_row(client, wid)["id"]
            if resolved not in wf_ids:
                wf_ids.append(resolved)
        for wid in args.remove or []:
            resolved = _resolve_workflow_row(client, wid)["id"]
            wf_ids = [item for item in wf_ids if item != resolved]
        return client.creation_api_update_key(key_row["id"], name=key_row["name"], workflow_ids=wf_ids)
    if sub == "warmup":
        wf = _resolve_workflow_row(client, args.workflow)
        started = client.creation_api_warmup(wf["id"])
        if args.wait and started.get("id"):
            client.wait_job(
                started["id"],
                timeout=args.timeout,
                on_progress=_make_job_wait_logger("warmup"),
            )
            return client.creation_api_warmup_status(started["id"])
        return started
    if sub == "test":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        wf_id = _resolve_workflow_row(client, args.workflow_id)["id"] if args.workflow_id else None
        return client.creation_api_test(
            graph,
            prompt=args.prompt,
            negative=args.negative,
            nl=args.nl,
            seed=args.seed,
            width=args.width,
            height=args.height,
            workflow_id=wf_id,
            key_id=args.key_id,
            out_dir=args.out,
            timeout=args.timeout,
            on_progress=_make_native_run_logger("creation-api-test"),
        )
    raise StudioClientError("未知的 creation-api 子命令")


def _cmd_accounts(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.accounts_cmd
    if sub == "list":
        rows = client.list_accounts()
        if not args.include_archived:
            rows = [r for r in rows if isinstance(r, dict) and not r.get("archived")]
        if args.idle_only:
            rows = [r for r in rows if isinstance(r, dict) and int(r.get("active_instance_count") or 0) == 0]
        if not args.full:
            rows = [_summarize_account_row(r) for r in rows if isinstance(r, dict)]
        return {"accounts": rows}
    raise StudioClientError("未知的 accounts 子命令")


def _cmd_jobs(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.jobs_cmd
    if sub == "list":
        rows = client.list_jobs(project_id=args.project_id, include_cleared=args.include_cleared)
        if args.active:
            rows = [r for r in rows if isinstance(r, dict) and str(r.get("state") or "").lower() in _ACTIVE_JOB_STATES]
        if not args.full:
            rows = [_summarize_job_row(r) for r in rows if isinstance(r, dict)]
        return {"jobs": rows}
    if sub == "status":
        if args.wait:
            job = client.wait_job(
                args.job_id,
                timeout=args.timeout,
                max_attempts=args.max_attempts,
                on_progress=_make_job_wait_logger("job"),
            )
        else:
            job = client.get_job(args.job_id)
        saved = []
        if args.out and job.get("state") == "completed":
            saved = client.download_job_outputs(job["id"], args.out)
        return {"job": job, "outputs": saved}
    if sub == "cancel":
        return client.cancel_job(args.job_id)
    raise StudioClientError("未知的 jobs 子命令")


def _cmd_gen(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.gen_cmd
    if sub == "run":
        wf = _resolve_workflow_row(client, args.workflow, version=args.version)
        project_id = client.ensure_project(args.project_id)
        params = _parse_kv(args.param)
        prompt_key, negative_key, seed_key = _resolve_workflow_param_names(wf)
        if args.prompt is not None:
            params[prompt_key] = args.prompt
        if args.negative is not None:
            params[negative_key] = args.negative
        if args.seed is not None:
            params[seed_key] = args.seed
        asset_ids: list[str] = []
        for param_key, file_path in _parse_refs(args.ref):
            uploaded = client.upload_asset(project_id, file_path)
            aid = uploaded["id"]
            params[param_key] = aid
            asset_ids.append(aid)
        policy: dict[str, Any] = {"provider": args.provider}
        if args.gpu:
            policy["compute_spec"] = _gpu_spec(args.gpu)
        if args.lifecycle:
            policy["lifecycle"] = args.lifecycle
        if args.account_id:
            policy["account_id"] = args.account_id
        if args.instance_id:
            policy["instance_id"] = args.instance_id
        payload: dict[str, Any] = {
            "project_id": project_id,
            "model_id": wf["model_id"],
            "workflow_key": wf["workflow_key"],
            "workflow_version": wf["workflow_version"],
            "params": params,
            "asset_ids": asset_ids,
            "execution_policy": policy,
        }
        job = client.submit_job(payload)
        if not args.wait:
            return {"job": job}
        final_job = client.wait_job(
            job["id"],
            timeout=args.timeout,
            max_attempts=args.max_attempts,
            on_progress=_make_job_wait_logger("gen"),
        )
        saved = []
        if args.out and final_job.get("state") == "completed":
            saved = client.download_job_outputs(final_job["id"], args.out)
        return {"job": final_job, "outputs": saved}
    if sub == "job":
        if args.wait:
            job = client.wait_job(
                args.job_id,
                timeout=args.timeout,
                max_attempts=args.max_attempts,
                on_progress=_make_job_wait_logger("job"),
            )
        else:
            job = client.get_job(args.job_id)
        saved = []
        if args.out and job.get("state") == "completed":
            saved = client.download_job_outputs(job["id"], args.out)
        return {"job": job, "outputs": saved}
    if sub == "cancel":
        return client.cancel_job(args.job_id)
    if sub == "gallery":
        return {"items": client.gallery(project_id=args.project_id, query=args.query)}
    if sub == "download":
        path = client.download_asset(args.asset_id, args.out)
        return {"asset_id": args.asset_id, "saved_to": path}
    raise StudioClientError("未知的 gen 子命令")


def _cmd_instances(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.instances_cmd
    if sub == "list":
        rows = client.list_instances()
        if not getattr(args, "include_all", False):
            rows = [r for r in rows if isinstance(r, dict) and not r.get("runtime_deleted") and r.get("state") != "deleted"]
        return {"instances": rows}
    if sub == "stop":
        return client.stop_instance(args.instance_id)
    if sub == "transfer":
        if args.preview:
            return client.transfer_instance_preview(args.instance_id, args.target)
        return client.transfer_instance(args.instance_id, {"target_pool": args.target, "confirmed": True})
    raise StudioClientError("未知的 instances 子命令")


# ── Parser Builder ───────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ccs",
        description="Colab GPU Studio Agent CLI (JSON stdout, HTTPS API, no SSH required)",
    )
    parser.add_argument("--base-url", help="Studio root URL (or env STUDIO_BASE_URL)")
    parser.add_argument("--token", help="STUDIO_API_TOKEN (or env STUDIO_API_TOKEN)")
    parser.add_argument("--compact", action="store_true", help="Compact single-line JSON output")

    sub = parser.add_subparsers(dest="command", required=True)

    # config
    p_cfg = sub.add_parser("config", help="Manage local CLI connection profile")
    cfg_sub = p_cfg.add_subparsers(dest="config_cmd", required=True)
    cfg_sub.add_parser("show", help="Show resolved base URL and token status")
    p_cfg_set = cfg_sub.add_parser("set", help="Save base URL / token to ~/.config/colab-comfy-studio/cli.json")
    p_cfg_set.add_argument("--set-base-url", dest="set_base_url", help="Studio base URL")
    p_cfg_set.add_argument("--set-token", dest="set_token", help="STUDIO_API_TOKEN")

    # status
    sub.add_parser("status", help="Preflight summary: health, CU usage, native status, instances")

    # models
    p_m = sub.add_parser("models", aliases=["model"], help="Model Library inspection, dedupe, search, resolve, and ingestion")
    m_sub = p_m.add_subparsers(dest="models_cmd", required=True)
    p_ml = m_sub.add_parser("list", help="List models in Studio Model Library")
    p_ml.add_argument("--type", dest="model_type")
    p_ml.add_argument("--q", dest="query")
    p_ml.add_argument("--state", help="Filter by model state (e.g. ready, pending, failed)")
    p_ml.add_argument("--architecture", help="Filter by model architecture")
    p_ml.add_argument("--summary", action="store_true", help="Return compact summary items with statistics first")
    p_mi = m_sub.add_parser("inspect", help="Inspect workflow JSON/URL models & near-duplicates in library")
    p_mi.add_argument("source", help="Path to workflow JSON or remote URL")
    p_mi.add_argument("--summary", action="store_true", help="Compact summary + dedupe_report without duplicate raw dependencies")
    p_ms = m_sub.add_parser("search", help="Search Hugging Face / Civitai for candidate models")
    p_ms.add_argument("query")
    p_mr = m_sub.add_parser("resolve", help="Resolve a model URL into downloadable files")
    p_mr.add_argument("url")
    p_mr.add_argument("--type", dest="model_type")
    p_ma = m_sub.add_parser("add", help="Register, enqueue (/prepare), and optionally wait for one or more models in Model Library")
    p_ma.add_argument("--url", dest="urls", action="append", help="Model URL (repeatable for batch ingestion)")
    p_ma.add_argument("--type", dest="model_type", help="Model type (required for --url; optional default for --from-json)")
    p_ma.add_argument("--from-json", help="Batch JSON file containing list of {url, type/model_type, filename?, sha256?}")
    p_ma.add_argument("--filename")
    p_ma.add_argument("--sha256")
    p_ma.add_argument("--no-prepare", action="store_true", help="Only create metadata record without calling /prepare")
    p_ma.add_argument("--wait", action="store_true")
    p_ma.add_argument("--timeout", type=float, default=1800.0)
    p_mprep = m_sub.add_parser("prepare", help="Enqueue or retry /prepare download task for an existing model ID")
    p_mprep.add_argument("model_id")
    p_mprep.add_argument("--action", choices=["prepare", "verify"], default="prepare")
    p_mprep.add_argument("--wait", action="store_true")
    p_mprep.add_argument("--timeout", type=float, default=1800.0)
    p_mwait = m_sub.add_parser("wait", help="Concurrently wait for one or more library model IDs to finish ingestion")
    p_mwait.add_argument("model_ids", nargs="*", help="Model library IDs to wait for")
    p_mwait.add_argument("--all-active", action="store_true", help="Wait for all currently active/in-progress library models")
    p_mwait.add_argument("--timeout", type=float, default=1800.0)
    m_sub.add_parser("tasks", help="List model download/upload tasks")
    p_mct = m_sub.add_parser("cancel-task", help="Cancel a pending/active model download task")
    p_mct.add_argument("task_id")

    # native
    p_n = sub.add_parser("native", help="Native ComfyUI lifecycle, model prep, and direct execution")
    n_sub = p_n.add_subparsers(dest="native_cmd", required=True)
    p_nst = n_sub.add_parser("status", help="Get native ComfyUI session status (compact by default; pass --events or --full)")
    p_nst.add_argument("--events", action="store_true", help="Include full recent lifecycle events list")
    p_nst.add_argument("--full", action="store_true", help="Return full raw status payload including events and static option tables")
    p_nt = n_sub.add_parser("telemetry", help="Get native ComfyUI VRAM/RAM/queue telemetry")
    p_nt.add_argument("--refresh", action="store_true")
    p_ns = n_sub.add_parser("start", help="Start native ComfyUI session")
    p_ns.add_argument("--gpu")
    p_ns.add_argument("--account-id")
    p_ns.add_argument("--storage", choices=["local", "drive_mount"])
    p_ns.add_argument("--idle-minutes", type=int)
    p_ns.add_argument("--max-minutes", type=int)
    p_ns.add_argument("--wait", action="store_true")
    p_ns.add_argument("--timeout", type=float, default=600.0)
    p_np = n_sub.add_parser("prep", help="Prepare workflow models onto native local SSD")
    p_np.add_argument("workflow", nargs="?", help="Path to local workflow JSON (canvas or API)")
    p_np.add_argument("--ref", help="Drive workflow reference (e.g. comfy:demo.json or warmup:demo.json)")
    p_np.add_argument("--wait", action="store_true")
    p_np.add_argument("--timeout", type=float, default=900.0)

    p_nw = n_sub.add_parser("workflows", aliases=["workflow"], help="List, pull, and push ComfyUI userdata/Drive workflows")
    nw_sub = p_nw.add_subparsers(dest="native_workflows_cmd", required=True)
    p_nwl = nw_sub.add_parser("list", help="List saved native ComfyUI workflows")
    p_nwl.add_argument("--refresh", action="store_true", help="Refresh rclone VFS cache before listing")
    p_nwpull = nw_sub.add_parser("pull", help="Pull a workflow JSON from ComfyUI userdata/workflows")
    p_nwpull.add_argument("name", help="Workflow relative path (e.g. demo.json or folder/demo.json)")
    p_nwpull.add_argument("-o", "--out", help="Write raw workflow bytes to local file")
    p_nwpush = nw_sub.add_parser("push", help="Push a local workflow JSON to ComfyUI workflows and verify SHA-256")
    p_nwpush.add_argument("file", help="Path to local workflow JSON file")
    p_nwpush.add_argument("--name", help="Remote workflow name/path (default: local filename)")
    p_nwpush.add_argument("--overwrite", action="store_true", help="Overwrite if target workflow already exists")
    p_nwpush.add_argument("--no-refresh", action="store_true", help="Skip post-push workflow list refresh")
    p_nwpush.add_argument("--userdata", action="store_true", help="Write directly to /comfy/native/userdata")
    p_nwpush.add_argument("--sync-local", action="store_true", help="Write canonicalized readback bytes back to local file when json_equal")

    p_noi = n_sub.add_parser("object-info", help="Fetch live /object_info from native ComfyUI")
    p_noi.add_argument("--node", action="append", help="Filter by node class_type (repeatable)")
    p_noi.add_argument("--keys-only", action="store_true", help="Only list available node class names")
    p_noi.add_argument("-o", "--out")
    p_npl = n_sub.add_parser("plugins", help="List persisted Studio plugins and live ComfyUI-Manager extensions")
    p_npl.add_argument("--no-live", action="store_true", help="Skip live /v2/customnode/installed query")
    p_nlog = n_sub.add_parser("logs", help="Tail recent ComfyUI runtime logs via /internal/logs/raw")
    p_nlog.add_argument("--tail", type=int, default=200, help="Number of trailing lines to return (default: 200)")
    p_nlog.add_argument("--raw", action="store_true", help="Include raw structured log entries")
    p_nq = n_sub.add_parser("queue", help="Inspect, delete items from, or clear the native ComfyUI queue")
    p_nq.add_argument("--clear", action="store_true", help="Clear pending queue items")
    p_nq.add_argument("--delete", nargs="+", help="Delete specific prompt IDs from pending queue")
    p_nint = n_sub.add_parser("interrupt", help="Interrupt the currently executing native ComfyUI prompt")
    p_nint.add_argument("--prompt-id", help="Optional specific prompt_id to interrupt")
    p_nhist = n_sub.add_parser("history", help="Inspect native ComfyUI execution history")
    p_nhist.add_argument("prompt_id", nargs="?", help="Optional specific prompt_id")
    p_nhist.add_argument("--max-items", type=int, help="Max history items when listing all")
    p_nwait = n_sub.add_parser("wait", help="Resume waiting on an existing prompt_id and download outputs")
    p_nwait.add_argument("prompt_id")
    p_nwait.add_argument("--out")
    p_nwait.add_argument("--timeout", type=float, default=600.0)
    n_sub.add_parser("free-memory", help="Free VRAM and node cache on native ComfyUI")
    p_nres = n_sub.add_parser("restart", help="Restart ComfyUI process on active native instance")
    p_nres.add_argument("--instance-id", help="Optional instance ID (auto-detected from native status if omitted)")
    p_nr = n_sub.add_parser("run", help="Run an API graph on native ComfyUI and download outputs")
    p_nr.add_argument("workflow")
    p_nr.add_argument("--prep", action="store_true", help="Prepare models on local SSD before submitting prompt")
    p_nr.add_argument("--prep-timeout", type=float, default=900.0, help="Timeout for --prep stage (default: 900s)")
    p_nr.add_argument("--out")
    p_nr.add_argument("--timeout", type=float, default=600.0)

    # native-api (SillyTavern Native Relay)
    p_na = sub.add_parser("native-api", help="SillyTavern Native Relay API template, validation, and testing")
    na_sub = p_na.add_subparsers(dest="native_api_cmd", required=True)
    p_nas = na_sub.add_parser("settings", help="Inspect native API access URLs, keys, and settings (redacted by default)")
    p_nas.add_argument("--show-secrets", action="store_true", help="Show unredacted path_code and tokenized URLs")
    p_nat = na_sub.add_parser("template", help="Generate SillyTavern placeholder JSON from a native API graph")
    p_nat.add_argument("workflow")
    p_nat.add_argument("-o", "--out")
    p_nat.add_argument("--no-prompt", action="store_true")
    p_nat.add_argument("--no-negative", action="store_true")
    p_nat.add_argument("--no-seed", action="store_true")
    p_nat.add_argument("--no-width", action="store_true")
    p_nat.add_argument("--no-height", action="store_true")
    p_nat.add_argument("--no-live-check", action="store_true")
    p_nac = na_sub.add_parser("check", help="Validate a SillyTavern native template against placeholders & live nodes")
    p_nac.add_argument("workflow")
    p_nac.add_argument("--key-id")
    p_nac.add_argument("--weak", action="store_true", help="Check against weak_workflow approved template")
    p_nac.add_argument("--no-live-check", action="store_true")
    p_nac.add_argument("--summary", action="store_true", help="Return compact check summary and only non-ready model dependencies")
    p_natest = na_sub.add_parser("test", help="Substitute placeholders and run end-to-end on /comfy/native")
    p_natest.add_argument("workflow")
    p_natest.add_argument("--prompt", default="a quiet studio test scene")
    p_natest.add_argument("--negative", default="")
    p_natest.add_argument("--nl", default=None, help="Optional replacement for %%nl%% placeholder (default: newline '\\n'; pass text for dual-prompt workflows)")
    p_natest.add_argument("--seed", type=int, default=42)
    p_natest.add_argument("--width", type=int, default=1024)
    p_natest.add_argument("--height", type=int, default=1024)
    p_natest.add_argument("--out")
    p_natest.add_argument("--timeout", type=float, default=600.0)

    # workflow (Creation Mode)
    p_w = sub.add_parser("workflow", aliases=["workflows"], help="Creation-mode workflow scaffold, upsert, review, smoke, and publish")
    w_sub = p_w.add_subparsers(dest="workflow_cmd", required=True)
    p_wl = w_sub.add_parser("list", help="List workflows (compact summary by default; pass --full for api_graph/object_info)")
    p_wl.add_argument("--model-id")
    p_wl.add_argument("--state", help="Filter by workflow state (draft, validated, published)")
    p_wl.add_argument("--active-only", action="store_true", help="Only show active published versions")
    p_wl.add_argument("--full", action="store_true", help="Return full rows including api_graph and object_info")
    p_wg = w_sub.add_parser("get", help="Get full workflow record by ID or workflow_key")
    p_wg.add_argument("workflow")
    p_wg.add_argument("--version")
    p_wsc = w_sub.add_parser("schema", help="Get parameter schema for a workflow")
    p_wsc.add_argument("workflow")
    p_ws = w_sub.add_parser("scaffold", help="Generate creation-mode draft + compliance report from API graph")
    p_ws.add_argument("api_graph")
    p_ws.add_argument("--from-native", action="store_true", help="Require live native /object_info fetch")
    p_ws.add_argument("--object-info", help="Local object_info JSON file")
    p_ws.add_argument("--key", help="workflow_key override")
    p_ws.add_argument("--model-id", help="model_id override")
    p_ws.add_argument("--version", default="1.0.0")
    p_ws.add_argument("--title")
    p_ws.add_argument("--gpu", default="L4")
    p_ws.add_argument("-o", "--out", help="Write generated draft JSON to file")
    p_wu = w_sub.add_parser("upsert", help="Import new draft or update existing unpublished draft + validate")
    p_wu.add_argument("draft")
    p_wu.add_argument("--workflow-id")
    p_wu.add_argument("--no-validate", action="store_true")
    p_wv = w_sub.add_parser("validate", help="Validate workflow draft")
    p_wv.add_argument("workflow_id")
    p_wd = w_sub.add_parser("deps", help="Inspect workflow model dependencies")
    p_wd.add_argument("workflow_id")
    p_wr = w_sub.add_parser("review", help="Review model (if needed) and workflow")
    p_wr.add_argument("workflow_id")
    p_wr.add_argument("--skip-model", action="store_true")
    p_wsm = w_sub.add_parser("smoke", help="Run real GPU smoke test and wait for completion + lease release")
    p_wsm.add_argument("workflow_id")
    p_wsm.add_argument("--project-id")
    p_wsm.add_argument("--gpu")
    p_wsm.add_argument("--account-id")
    p_wsm.add_argument("--param", action="append", help="key=value parameter override")
    p_wsm.add_argument("--ref", action="append", help="param_key=./local_image.png")
    p_wsm.add_argument("--wait", action="store_true")
    p_wsm.add_argument("--max-attempts", type=int, help="Auto-cancel smoke job if GPU allocation retries reach N")
    p_wsm.add_argument("--out")
    p_wsm.add_argument("--timeout", type=float, default=900.0)
    p_wp = w_sub.add_parser("publish", help="Accept smoke (optional) and publish workflow")
    p_wp.add_argument("workflow_id")
    p_wp.add_argument("--smoke-job")
    p_wdel = w_sub.add_parser("delete", help="Delete a workflow draft")
    p_wdel.add_argument("workflow_id")

    # creation-api (SillyTavern Creation Relay)
    p_ca = sub.add_parser("creation-api", help="SillyTavern Creation Relay API export, check, authorize, and test")
    ca_sub = p_ca.add_subparsers(dest="creation_api_cmd", required=True)
    p_cas = ca_sub.add_parser("status", help="Inspect creation API status, keys, and URLs (redacted by default)")
    p_cas.add_argument("--show-secrets", action="store_true", help="Show unredacted path_code and tokenized URLs")
    p_cae = ca_sub.add_parser("export", help="Export SillyTavern template (all 6 placeholders) and verify match")
    p_cae.add_argument("workflow")
    p_cae.add_argument("-o", "--out")
    p_cae.add_argument("--key-id")
    p_cae.add_argument("--weak", action="store_true", help="Check match against default weak channel")
    p_cae.add_argument("--prompt-prefix", help="Prepend trigger words before %%nl%%%%prompt%%")
    p_cae.add_argument("--no-prompt", action="store_true")
    p_cae.add_argument("--no-negative", action="store_true")
    p_cae.add_argument("--no-width", action="store_true")
    p_cae.add_argument("--no-height", action="store_true")
    p_cae.add_argument("--no-seed", action="store_true")
    p_cae.add_argument("--width", type=int, help="Sample width for built-in verification check")
    p_cae.add_argument("--height", type=int, help="Sample height for built-in verification check")
    p_cae.add_argument("--seed", type=int, default=DEFAULT_LARGE_SEED, help="Sample seed (default: 53-bit SillyTavern seed)")
    p_cac = ca_sub.add_parser("check", help="Check SillyTavern JSON matching against published creation workflows")
    p_cac.add_argument("workflow")
    p_cac.add_argument("--key-id")
    p_cac.add_argument("--weak", action="store_true", help="Check against default weak channel")
    p_cac.add_argument("--substitute", action="store_true", help="Force placeholder substitution (auto-enabled when placeholders are present)")
    p_cac.add_argument("--no-substitute", action="store_true", help="Disable automatic placeholder substitution")
    p_cac.add_argument("--prompt", default="sample verification prompt")
    p_cac.add_argument("--negative", default="")
    p_cac.add_argument("--nl", default=None, help="Optional replacement for %%nl%% placeholder (default: newline '\\n')")
    p_cac.add_argument("--seed", type=int, default=DEFAULT_LARGE_SEED)
    p_cac.add_argument("--width", type=int, default=1024)
    p_cac.add_argument("--height", type=int, default=1024)
    p_caa = ca_sub.add_parser("authorize", help="Add/remove authorized workflow IDs on a creation API key")
    p_caa.add_argument("--key-id", required=True)
    p_caa.add_argument("--add", action="append")
    p_caa.add_argument("--remove", action="append")
    p_caw = ca_sub.add_parser("warmup", help="Warm up a published workflow on creation pool")
    p_caw.add_argument("workflow")
    p_caw.add_argument("--wait", action="store_true")
    p_caw.add_argument("--timeout", type=float, default=600.0)
    p_cat = ca_sub.add_parser("test", help="Run end-to-end test through /comfy/creation")
    p_cat.add_argument("workflow")
    p_cat.add_argument("--workflow-id")
    p_cat.add_argument("--key-id")
    p_cat.add_argument("--prompt", default="a quiet studio test scene")
    p_cat.add_argument("--negative", default="")
    p_cat.add_argument("--nl", default=None, help="Optional replacement for %%nl%% placeholder (default: newline '\\n')")
    p_cat.add_argument("--seed", type=int, default=42)
    p_cat.add_argument("--width", type=int, default=1024)
    p_cat.add_argument("--height", type=int, default=1024)
    p_cat.add_argument("--out")
    p_cat.add_argument("--timeout", type=float, default=600.0)

    # accounts
    p_acc = sub.add_parser("accounts", aliases=["account"], help="Inspect sanitized Google Colab/Drive accounts and active instance counts")
    acc_sub = p_acc.add_subparsers(dest="accounts_cmd", required=True)
    p_accl = acc_sub.add_parser("list", help="List accounts (sanitized summary by default)")
    p_accl.add_argument("--idle-only", action="store_true", help="Only show accounts with 0 active instances")
    p_accl.add_argument("--include-archived", action="store_true", help="Include archived accounts")
    p_accl.add_argument("--full", action="store_true", help="Return full public account records")

    # jobs
    p_j = sub.add_parser("jobs", aliases=["job"], help="List, inspect/wait, or cancel Studio jobs (smoke, warmup, generation)")
    j_sub = p_j.add_subparsers(dest="jobs_cmd", required=True)
    p_jl = j_sub.add_parser("list", help="List jobs (compact summary by default)")
    p_jl.add_argument("--active", action="store_true", help="Only show active/in-progress jobs")
    p_jl.add_argument("--project-id")
    p_jl.add_argument("--include-cleared", action="store_true")
    p_jl.add_argument("--full", action="store_true")
    p_js = j_sub.add_parser("status", help="Inspect or wait on a job by ID")
    p_js.add_argument("job_id")
    p_js.add_argument("--wait", action="store_true")
    p_js.add_argument("--max-attempts", type=int, help="Auto-cancel job if GPU allocation retries reach N")
    p_js.add_argument("--out")
    p_js.add_argument("--timeout", type=float, default=900.0)
    p_jc = j_sub.add_parser("cancel", help="Cancel a job by ID")
    p_jc.add_argument("job_id")

    # gen (Daily generation)
    p_g = sub.add_parser("gen", help="Creation-mode image/video generation and gallery management")
    g_sub = p_g.add_subparsers(dest="gen_cmd", required=True)
    p_gr = g_sub.add_parser("run", help="Submit a creation-mode generation job")
    p_gr.add_argument("workflow", help="workflow_key or workflow ID")
    p_gr.add_argument("--version")
    p_gr.add_argument("--project-id")
    p_gr.add_argument("--provider", choices=["colab", "mock"], default="colab")
    p_gr.add_argument("--gpu")
    p_gr.add_argument("--lifecycle", choices=["save", "batch", "smart", "retain"])
    p_gr.add_argument("--account-id")
    p_gr.add_argument("--instance-id")
    p_gr.add_argument("--prompt")
    p_gr.add_argument("--negative")
    p_gr.add_argument("--seed", type=int)
    p_gr.add_argument("--param", action="append")
    p_gr.add_argument("--ref", action="append")
    p_gr.add_argument("--wait", action="store_true")
    p_gr.add_argument("--max-attempts", type=int, help="Auto-cancel job if GPU allocation retries reach N")
    p_gr.add_argument("--out")
    p_gr.add_argument("--timeout", type=float, default=900.0)
    p_gj = g_sub.add_parser("job", help="Inspect or wait on an existing job")
    p_gj.add_argument("job_id")
    p_gj.add_argument("--wait", action="store_true")
    p_gj.add_argument("--max-attempts", type=int, help="Auto-cancel job if GPU allocation retries reach N")
    p_gj.add_argument("--out")
    p_gj.add_argument("--timeout", type=float, default=900.0)
    p_gc = g_sub.add_parser("cancel", help="Cancel a job")
    p_gc.add_argument("job_id")
    p_gg = g_sub.add_parser("gallery", help="List/search generated gallery works")
    p_gg.add_argument("--project-id")
    p_gg.add_argument("--q", dest="query")
    p_gd = g_sub.add_parser("download", help="Download a Studio asset by ID")
    p_gd.add_argument("asset_id")
    p_gd.add_argument("-o", "--out", required=True)

    # instances
    p_i = sub.add_parser("instances", aliases=["instance"], help="Inspect, stop, or domain-transfer GPU instances")
    i_sub = p_i.add_subparsers(dest="instances_cmd", required=True)
    p_il = i_sub.add_parser("list", help="List active GPU instances (pass --all for deleted history)")
    p_il.add_argument("--all", dest="include_all", action="store_true", help="Include deleted historical instances")
    p_is = i_sub.add_parser("stop", help="Stop an instance")
    p_is.add_argument("instance_id")
    p_it = i_sub.add_parser("transfer", help="Domain-transfer an instance between native and creation")
    p_it.add_argument("instance_id")
    p_it.add_argument("--target", choices=["creation", "native"], required=True)
    p_it.add_argument("--preview", action="store_true")

    return parser


class _ExitResult:
    """Wrapper allowing a CLI handler to emit structured JSON while returning a non-zero exit code."""

    def __init__(self, payload: Any, exit_code: int = 0) -> None:
        self.payload = payload
        self.exit_code = exit_code


def main(argv: list[str] | None = None, *, client: StudioClient | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "config":
            _emit(_cmd_config(args), compact=args.compact)
            return 0
        owns_client = client is None
        if owns_client:
            base_url, token = _resolve_connection(args)
            client = StudioClient(base_url, token)
        try:
            dispatch = {
                "status": _cmd_status,
                "models": _cmd_models,
                "model": _cmd_models,
                "native": _cmd_native,
                "native-api": _cmd_native_api,
                "workflow": _cmd_workflow,
                "workflows": _cmd_workflow,
                "creation-api": _cmd_creation_api,
                "accounts": _cmd_accounts,
                "account": _cmd_accounts,
                "jobs": _cmd_jobs,
                "job": _cmd_jobs,
                "gen": _cmd_gen,
                "instances": _cmd_instances,
                "instance": _cmd_instances,
            }
            result = dispatch[args.command](client, args)
            exit_code = 0
            if isinstance(result, _ExitResult):
                exit_code = result.exit_code
                result = result.payload
            _emit(result, compact=args.compact)
            return exit_code
        finally:
            if owns_client and client is not None:
                client.close()
    except StudioClientError as exc:
        _emit({"ok": False, **exc.to_dict()}, compact=args.compact)
        return 1
    except Exception as exc:
        _emit({"ok": False, "error": str(exc), "code": "CLI_ERROR"}, compact=args.compact)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
