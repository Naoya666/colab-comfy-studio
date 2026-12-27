"""Shared agent service facade for Colab GPU Studio CLI (`ccs`) and MCP server (`ccs-mcp`).

Centralizes connection config, compact summarization, secret redaction, model dedupe,
multimodal thumbnail generation, and multi-step orchestration so CLI and MCP stay in sync.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .canvas import api_graph_to_canvas  # noqa: F401
from .client import (
    StudioClient,
    StudioClientError,
    load_json_file,
    parse_workflow_ref,
)

CONFIG_PATH = Path.home() / ".config" / "colab-comfy-studio" / "cli.json"
ACTIVE_JOB_STATES = frozenset({"queued", "validating", "waiting_for_capacity", "allocating", "running"})
ACTIVE_MODEL_STATES = frozenset({"pending", "resolving", "downloading", "verifying", "uploading"})

_STEM_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_CIVITAI_SHORTCODE_RE = re.compile(r"\.(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{4}$")
_UTF8_CJK_HEX_RE = re.compile(r"(?:E[3-9A-D][89AB][0-9A-F][89AB][0-9A-F])+")
_CAMEL_LOWER_UPPER_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_ACRONYM_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_ASCII_OR_CJK_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")
_HEX_UPPER_CHARS = frozenset("0123456789ABCDEF")
_STEM_STOPWORDS = frozenset({"fp8", "fp16", "bf16", "safetensors", "ckpt", "pt", "gguf", "comfy", "v1", "v2"})
_NATIVE_STATUS_BULKY_KEYS = frozenset(
    {"events", "timeouts", "model_storage_defaults", "native_ssh_account_eligibility", "timing_details"}
)
_ALLOC_RETRY_SUCCEEDED_KEEP_KEYS = (
    "enabled",
    "active",
    "phase",
    "allocation_channel",
    "attempt",
    "retries_used",
    "max_retries",
    "max_allocation_attempts",
    "total_attempts_used",
    "max_total_attempts",
    "max_attempts_per_account",
    "current_spec",
    "current_account_id",
    "current_account_alias",
    "updated_at",
)
_JOB_DETAIL_BULKY_KEYS = frozenset({"events", "logs", "timing_details", "attempts", "prompt_composition"})
_LOCAL_MODEL_RULES: dict[str, dict[str, str]] = {
    "CheckpointLoaderSimple": {"ckpt_name": "checkpoints"},
    "CheckpointLoader": {"ckpt_name": "checkpoints"},
    "Checkpoint Loader with Name (Image Saver)": {"ckpt_name": "checkpoints"},
    "UNETLoader": {"unet_name": "diffusion_models"},
    "UNet loader with Name (Image Saver)": {"unet_name": "diffusion_models"},
    "DiffusionModelLoader": {"unet_name": "diffusion_models"},
    "UnetLoaderGGUF": {"unet_name": "diffusion_models"},
    "VAELoader": {"vae_name": "vae"},
    "CLIPLoader": {"clip_name": "text_encoders"},
    "DualCLIPLoader": {"clip_name1": "text_encoders", "clip_name2": "text_encoders"},
    "TripleCLIPLoader": {"clip_name1": "text_encoders", "clip_name2": "text_encoders", "clip_name3": "text_encoders"},
    "QuadrupleCLIPLoader": {f"clip_name{i}": "text_encoders" for i in range(1, 5)},
    "LoraLoader": {"lora_name": "loras"},
    "LoraLoaderModelOnly": {"lora_name": "loras"},
    "Lora Loader Stack (rgthree)": {f"lora_{i:02d}": "loras" for i in range(1, 5)},
    "CR LoRA Stack": {f"lora_name_{i}": "loras" for i in range(1, 4)},
}
_LOCAL_WIDGET_SLOTS: dict[str, list[str]] = {
    "CheckpointLoaderSimple": ["ckpt_name"],
    "CheckpointLoader": ["config_name", "ckpt_name"],
    "Checkpoint Loader with Name (Image Saver)": ["ckpt_name"],
    "UNETLoader": ["unet_name", "weight_dtype"],
    "UNet loader with Name (Image Saver)": ["unet_name", "weight_dtype"],
    "DiffusionModelLoader": ["unet_name", "weight_dtype"],
    "UnetLoaderGGUF": ["unet_name"],
    "VAELoader": ["vae_name"],
    "CLIPLoader": ["clip_name", "type", "device"],
    "DualCLIPLoader": ["clip_name1", "clip_name2", "type", "device"],
    "TripleCLIPLoader": ["clip_name1", "clip_name2", "clip_name3"],
    "QuadrupleCLIPLoader": ["clip_name1", "clip_name2", "clip_name3", "clip_name4"],
    "LoraLoader": ["lora_name", "strength_model", "strength_clip"],
    "LoraLoaderModelOnly": ["lora_name", "strength_model"],
    "Lora Loader Stack (rgthree)": [
        "lora_01", "strength_01", "lora_02", "strength_02",
        "lora_03", "strength_03", "lora_04", "strength_04",
    ],
    "CR LoRA Stack": [
        "switch_1", "lora_name_1", "model_weight_1", "clip_weight_1",
        "switch_2", "lora_name_2", "model_weight_2", "clip_weight_2",
        "switch_3", "lora_name_3", "model_weight_3", "clip_weight_3",
    ],
}
_LOCAL_LORA_TAG_RE = re.compile(r"<lora:([^:<>]+):([^<>]+)>")
_LOCAL_SAMPLER_CLASSES = frozenset(
    {"KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced", "KSamplerSelect", "BasicScheduler"}
)
_PURE_INT_RE = re.compile(r"^[+-]?\d+$")


def coerce_int_seed(value: int | float | str | None, *, field_name: str = "seed") -> int | None:
    """Losslessly parse an int, exact integral float, or numeric string seed (handles 53-bit+ and sci-notation)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise StudioClientError(f"{field_name} 必须为整数或纯数字字符串", code="CLI_INPUT")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        raise StudioClientError(f"{field_name} 必须为整数（收到非整数浮点 {value!r}）", code="CLI_INPUT")
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        if _PURE_INT_RE.fullmatch(cleaned):
            return int(cleaned)
        try:
            dec = Decimal(cleaned)
        except InvalidOperation:
            dec = None
        if dec is not None and dec.is_finite() and dec == dec.to_integral_value():
            return int(dec)
    raise StudioClientError(f"{field_name} 必须为整数或纯数字字符串（收到 {value!r}）", code="CLI_INPUT")


def read_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    if not config_path.is_file():
        return {}
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_config(data: dict[str, Any], config_path: Path = CONFIG_PATH) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(config_path, 0o600)
    except OSError:
        pass


def resolve_connection(
    *,
    base_url: str | None = None,
    token: str | None = None,
    config_path: Path = CONFIG_PATH,
) -> tuple[str, str]:
    cfg = read_config(config_path)
    resolved_url = base_url or os.getenv("STUDIO_BASE_URL") or cfg.get("base_url") or "http://127.0.0.1:8788"
    resolved_token = token or os.getenv("STUDIO_API_TOKEN") or cfg.get("token") or ""
    return str(resolved_url).rstrip("/"), str(resolved_token).strip()


def normalize_allocation_channel(channel: str | None) -> str | None:
    """Map CLI/MCP channel shorthand ('cli' | 'rest') or canonical values to 'colab_cli' | 'colab_rest'."""
    if channel is None:
        return None
    norm = str(channel).strip().lower()
    if not norm:
        return None
    if norm in {"cli", "colab_cli"}:
        return "colab_cli"
    if norm in {"rest", "colab_rest"}:
        return "colab_rest"
    raise StudioClientError(
        f"不支持的抢卡通道 {channel!r}（仅支持 cli / rest 或 colab_cli / colab_rest）",
        code="CLI_INPUT",
    )


def gpu_spec(gpu: str | None) -> dict[str, str] | None:
    if not gpu:
        return None
    norm = gpu.strip().upper()
    if norm in {"CPU", "NONE"}:
        return {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"}
    if norm in {"T4_HIGHMEM", "T4-HIGHMEM", "T4 HIGHMEM"}:
        return {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"}
    return {"variant": "VARIANT_GPU", "accelerator": norm, "shape": "SHAPE_STANDARD"}


def redact_api_access(data: Any) -> Any:
    """Mask path_code and any URL containing it so secrets are never leaked by default."""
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


def _truncate_text(value: Any, max_chars: int = 180) -> Any:
    if not isinstance(value, str) or len(value) <= max_chars:
        return value
    extra = len(value) - max_chars
    head = max(24, max_chars - 24)
    return f"{value[:head]}... (+{extra} chars)"


def _compact_spec_label(raw: Any) -> str | None:
    if isinstance(raw, str):
        return raw.strip() or None
    if not isinstance(raw, dict):
        return None
    inner = raw.get("key") if isinstance(raw.get("key"), dict) else raw
    acc = str(inner.get("accelerator") or "").strip().upper()
    variant = str(inner.get("variant") or "").strip().upper()
    shape = str(inner.get("shape") or "").strip().upper()
    if variant.endswith("CPU") or acc == "NONE":
        return "CPU"
    if not acc:
        return None
    if "HIGHMEM" in shape and acc == "T4":
        return "T4_HIGHMEM"
    return acc


def summarize_allocation_retry(raw: Any, *, full: bool = False) -> Any:
    """Compact allocation_retry for default status/list views (full history kept in full=True)."""
    if full or not isinstance(raw, dict):
        return raw
    if raw.get("phase") == "succeeded":
        compact = {k: raw[k] for k in _ALLOC_RETRY_SUCCEEDED_KEEP_KEYS if k in raw and raw[k] is not None}
        spec_lbl = _compact_spec_label(raw.get("current_spec"))
        if spec_lbl:
            compact["current_spec"] = spec_lbl
        history = raw.get("history")
        if isinstance(history, list):
            compact["history_count"] = len(history)
        return compact
    out: dict[str, Any] = {}
    for k in (
        "enabled",
        "active",
        "phase",
        "allocation_channel",
        "attempt",
        "retries_used",
        "max_retries",
        "max_allocation_attempts",
        "total_attempts_used",
        "max_total_attempts",
        "max_attempts_per_account",
        "cooldown_until",
        "cooldown_scope",
        "earliest_recovery_at",
        "cu_unverified_retries",
        "interval_seconds",
        "next_retry_at",
        "current_account_alias",
        "next_account_alias",
        "last_error_code",
        "stop_reason",
        "updated_at",
    ):
        if k in raw and raw[k] is not None:
            out[k] = raw[k]
    for spec_field in ("current_spec", "next_spec", "last_failed_spec"):
        label = _compact_spec_label(raw.get(spec_field))
        if label:
            out[spec_field] = label
    if isinstance(raw.get("candidate_specs"), list) and raw["candidate_specs"]:
        labels = [lbl for lbl in (_compact_spec_label(s) for s in raw["candidate_specs"]) if lbl]
        if labels:
            out["candidate_specs"] = labels
    if raw.get("last_error_message"):
        out["last_error_message"] = _truncate_text(str(raw["last_error_message"]), 200)
    excluded = raw.get("excluded_accounts")
    if isinstance(excluded, dict) and excluded:
        out["excluded_accounts"] = {
            str(k): (v.get("code") or v.get("reason") if isinstance(v, dict) else v)
            for k, v in list(excluded.items())[:10]
        }
    history = raw.get("history")
    if isinstance(history, list) and history:
        out["history_count"] = len(history)
        recent: list[dict[str, Any]] = []
        for entry in history[-2:]:
            if not isinstance(entry, dict):
                continue
            item: dict[str, Any] = {}
            for hk in ("attempt", "at", "ts", "timestamp", "account_alias", "error_code", "http_status", "outcome"):
                if hk in entry and entry[hk] is not None:
                    item[hk] = entry[hk]
            spec_lbl = _compact_spec_label(entry.get("spec"))
            if spec_lbl:
                item["spec"] = spec_lbl
            msg = entry.get("error_message") or entry.get("message")
            if isinstance(msg, str) and msg.strip():
                item["error_message"] = _truncate_text(msg.strip(), 160)
            recent.append(item)
        if recent:
            out["recent_history"] = recent
    return out


def _compact_params_summary(params: Any) -> Any:
    if not isinstance(params, dict):
        return params
    out: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, str):
            out[k] = _truncate_text(v, 160)
        elif isinstance(v, list) and len(v) > 8:
            out[k] = [*(_truncate_text(x, 80) if isinstance(x, str) else x for x in v[:6]), f"... (+{len(v) - 6} items)"]
        elif isinstance(v, dict) and len(v) > 8:
            trimmed = {sk: _truncate_text(sv, 80) if isinstance(sv, str) else sv for sk, sv in list(v.items())[:6]}
            trimmed["_truncated_keys"] = len(v) - 6
            out[k] = trimmed
        else:
            out[k] = v
    return out


def _compact_gpu_diagnostics(diag: Any) -> dict[str, Any] | None:
    if not isinstance(diag, dict) or not diag:
        return None
    keep = (
        "ok",
        "status",
        "gpu_name",
        "gpu_reported",
        "vram_total_mb",
        "vram_free_mb",
        "driver_version",
        "cuda_version",
        "torch_cuda_available",
        "error",
        "error_code",
    )
    out: dict[str, Any] = {}
    for k in keep:
        if k in diag and diag[k] is not None:
            v = diag[k]
            out[k] = _truncate_text(v, 200) if isinstance(v, str) else v
    return out or None


def summarize_job_detail(
    job: Any,
    *,
    include_events: bool = False,
    full: bool = False,
) -> Any:
    if full or not isinstance(job, dict):
        return job
    events = job.get("events") if isinstance(job.get("events"), list) else []
    attempts = job.get("attempts") if isinstance(job.get("attempts"), list) else []
    has_resolved = isinstance(job.get("resolved_params"), dict) and bool(job.get("resolved_params"))
    out: dict[str, Any] = {}
    for k, v in job.items():
        if k in _JOB_DETAIL_BULKY_KEYS:
            continue
        if k == "allocation_retry":
            compact_retry = summarize_allocation_retry(v, full=False)
            if compact_retry is not None:
                out[k] = compact_retry
            continue
        if k == "resolved_params":
            if isinstance(v, dict) and v:
                out[k] = _compact_params_summary(v)
            continue
        if k == "params":
            # Avoid duplicating raw params when resolved_params already covers them.
            if not has_resolved and isinstance(v, dict) and v:
                out[k] = _compact_params_summary(v)
            continue
        if k == "gpu_diagnostics":
            compact_diag = _compact_gpu_diagnostics(v)
            if compact_diag is not None:
                out[k] = compact_diag
            continue
        if k in {"error_message", "stage_detail"} and isinstance(v, str):
            out[k] = _truncate_text(v, 500)
            continue
        out[k] = v
    if include_events:
        out["events"] = events
    else:
        if events:
            out["event_count"] = len(events)
            out["last_event"] = events[-1]
    if attempts:
        out["attempt_count"] = len(attempts)
    return out


def summarize_native_queue(q: Any, *, full: bool = False) -> dict[str, Any]:
    running = q.get("queue_running") if isinstance(q, dict) and isinstance(q.get("queue_running"), list) else []
    pending = q.get("queue_pending") if isinstance(q, dict) and isinstance(q.get("queue_pending"), list) else []
    out: dict[str, Any] = {
        "running_count": len(running),
        "pending_count": len(pending),
        "running_prompt_ids": [item[1] for item in running if isinstance(item, list) and len(item) >= 2],
        "pending_prompt_ids": [item[1] for item in pending if isinstance(item, list) and len(item) >= 2],
    }
    if full:
        out["raw"] = q
    return out


def summarize_native_plugins(data: Any, *, full: bool = False) -> Any:
    """Compact ``native_plugins`` output by stripping bulky ``history`` snapshots unless ``full=True``."""
    if full or not isinstance(data, dict):
        return data

    def _compact_studio(studio: Any) -> Any:
        if not isinstance(studio, dict):
            return studio
        out = dict(studio)
        manifest = out.get("manifest")
        if isinstance(manifest, dict):
            m_compact = {k: v for k, v in manifest.items() if k != "snapshot"}
            plugins_list = manifest.get("plugins")
            if isinstance(plugins_list, list):
                m_compact["plugin_count"] = len(plugins_list)
            out["manifest"] = m_compact
        raw_history = out.pop("history", None)
        if isinstance(raw_history, list):
            out["history_count"] = len(raw_history)
            out["recent_history"] = [
                {
                    "generation": h.get("generation"),
                    "backed_up_at": h.get("backed_up_at"),
                    "plugin_count": len(h.get("plugins") or []) if isinstance(h.get("plugins"), list) else h.get("plugin_count"),
                }
                for h in raw_history[:3]
                if isinstance(h, dict)
            ]
        return out

    res = dict(data)
    if "studio" in res:
        res["studio"] = _compact_studio(res["studio"])
    elif "history" in res or "manifest" in res:
        res = _compact_studio(res)
    return res


def summarize_native_history(hist: Any, *, full: bool = False) -> Any:
    if full or not isinstance(hist, dict):
        return hist
    out: dict[str, Any] = {}
    for pid, entry in hist.items():
        if not isinstance(entry, dict):
            out[pid] = entry
            continue
        item: dict[str, Any] = {}
        if "status" in entry:
            item["status"] = entry["status"]
        if "outputs" in entry:
            item["outputs"] = entry["outputs"]
        if "meta" in entry:
            item["meta"] = entry["meta"]
        out[pid] = item
    return out


def summarize_gallery_items(
    items: list[dict[str, Any]],
    *,
    limit: int | None = 20,
    full: bool = False,
) -> dict[str, Any]:
    total = len(items)
    sliced = items[:limit] if (limit is not None and limit >= 0) else items
    if full:
        return {"total": total, "returned": len(sliced), "items": sliced}
    compact_keys = (
        "id",
        "drive_file_id",
        "source",
        "filename",
        "subfolder",
        "mime",
        "mime_type",
        "size",
        "width",
        "height",
        "origin",
        "workflow_key",
        "workflow_title",
        "workflow_version",
        "favorite",
        "source_job_id",
        "job_id",
        "created_at",
        "modified_at",
    )
    compact = [
        {k: row[k] for k in compact_keys if k in row and row[k] is not None}
        if isinstance(row, dict)
        else row
        for row in sliced
    ]
    return {"total": total, "returned": len(compact), "items": compact}


def summarize_gallery_page(page: dict[str, Any], *, full: bool = False) -> dict[str, Any]:
    raw_items = page.get("items") if isinstance(page.get("items"), list) else []
    out: dict[str, Any] = {
        k: page[k]
        for k in ("source", "total", "returned", "offset", "limit", "has_more", "next_offset")
        if k in page
    }
    if full:
        out["items"] = raw_items
        return out
    summarized = summarize_gallery_items(raw_items, limit=None, full=False)
    out["items"] = summarized["items"]
    return out


def summarize_create_schema(schema: Any, *, full: bool = False) -> Any:
    if full or not isinstance(schema, dict):
        return schema
    fields_raw = schema.get("fields") if isinstance(schema.get("fields"), list) else []
    compact_fields: list[dict[str, Any]] = []
    for f in fields_raw:
        if not isinstance(f, dict):
            continue
        item = {
            k: f[k]
            for k in (
                "id",
                "key",
                "name",
                "label",
                "role",
                "kind",
                "type",
                "widget_type",
                "node_id",
                "class_type",
                "input_name",
                "min",
                "max",
                "step",
                "required",
                "optional",
                "virtual",
                "image_role",
                "group",
                "section",
            )
            if k in f and f[k] is not None
        }
        if "default" in f:
            val = f["default"]
            item["default"] = _truncate_text(val, 240) if isinstance(val, str) else val
        if isinstance(f.get("options"), list):
            opts = f["options"]
            item["options"] = opts[:30]
            if len(opts) > 30:
                item["options_total"] = len(opts)
        compact_fields.append(item)

    avail = schema.get("available_inputs") if isinstance(schema.get("available_inputs"), list) else []
    presets = schema.get("presets") if isinstance(schema.get("presets"), list) else []
    compact_presets = [
        {k: p[k] for k in ("id", "name", "description", "updated_at") if k in p and p[k] is not None}
        if isinstance(p, dict)
        else p
        for p in presets
    ]
    out: dict[str, Any] = {}
    for k in (
        "runnable",
        "format",
        "source",
        "path",
        "source_origin",
        "display_name",
        "description",
        "category",
        "preset_id",
        "cover_asset_id",
        "bound_api_path",
        "bound_api_stale",
        "canvas_captured_api_available",
        "paired_api_workflow",
        "reason",
        "node_count",
        "video_profile",
        "object_info_source",
        "fixed_prompts",
        "llm_prompt_notes",
    ):
        if k in schema and schema[k] is not None:
            out[k] = _truncate_text(schema[k], 400) if k in {"description", "llm_prompt_notes"} and isinstance(schema[k], str) else schema[k]
    out["fields"] = compact_fields
    out["presets"] = compact_presets
    out["available_inputs_count"] = len(avail)
    return out


def summarize_workspace_overview(overview: Any, *, full: bool = False) -> Any:
    if full or not isinstance(overview, dict):
        return overview
    out: dict[str, Any] = {}
    for k in (
        "drive_connected",
        "drive_account_id",
        "drive_account_alias",
        "offline_writable",
        "lock_reason",
        "recovery_plan_id",
        "cached_at",
        "cache_source",
        "cache_stale",
        "cache_refreshing",
        "cached",
        "cache_age_seconds",
        "refreshed_at",
        "message",
    ):
        if k in overview and overview[k] is not None:
            out[k] = overview[k]
    if "workflow_categories" in overview and overview["workflow_categories"] is not None:
        out["workflow_categories"] = overview["workflow_categories"]
    elif "categories" in overview and overview["categories"] is not None:
        out["workflow_categories"] = overview["categories"]
    if "categories" in overview and overview["categories"] is not None:
        out["categories"] = overview["categories"]
    if isinstance(overview.get("plugin_state"), dict):
        out["plugin_state"] = overview["plugin_state"]
    wfs = overview.get("workflows")
    if isinstance(wfs, dict):
        compact_wfs: dict[str, Any] = {}
        for bucket in ("active", "warmup", "archived"):
            rows = wfs.get(bucket)
            if not isinstance(rows, list):
                continue
            compact_wfs[bucket] = [
                {
                    k: row[k]
                    for k in (
                        "source",
                        "path",
                        "display_name",
                        "category",
                        "bound_api_path",
                        "preset_id",
                        "favorite",
                        "hidden",
                        "size",
                        "modified_at",
                        "node_count",
                    )
                    if k in row and row[k] is not None
                }
                for row in rows
                if isinstance(row, dict)
            ]
        out["workflows"] = compact_wfs
    plugins = overview.get("plugins")
    if isinstance(plugins, dict):
        out["plugins"] = {
            k: len(v) if isinstance(v, list) else v
            for k, v in plugins.items()
            if k
            in {
                "active",
                "disabled",
                "archived",
                "generation",
                "history",
                "count",
                "total_active_archive_bytes",
                "total_active_import_seconds",
            }
        }
    elif isinstance(plugins, list):
        out["plugin_count"] = len(plugins)
    env_caches = overview.get("env_caches")
    _env_item_keys = (
        "key",
        "schema",
        "size_bytes",
        "size",
        "created_at",
        "updated_at",
        "complete",
        "flags",
        "gpu_tag",
    )
    if isinstance(env_caches, dict):
        compact_ec: dict[str, Any] = {}
        for k in ("total_bytes", "count", "item_count", "oversized_threshold_bytes", "current_schema"):
            if k in env_caches and env_caches[k] is not None:
                compact_ec[k] = env_caches[k]
        raw_items = env_caches.get("items")
        if isinstance(raw_items, list):
            compact_items = [
                {k: c[k] for k in _env_item_keys if k in c and c[k] is not None} if isinstance(c, dict) else c
                for c in raw_items
            ]
            compact_ec["items"] = compact_items
            if "count" not in compact_ec and "item_count" not in compact_ec:
                compact_ec["count"] = len(compact_items)
        out["env_caches"] = compact_ec
    elif isinstance(env_caches, list):
        out["env_caches"] = [
            {k: c[k] for k in _env_item_keys if k in c and c[k] is not None} if isinstance(c, dict) else c
            for c in env_caches
        ]
    if isinstance(overview.get("orphan_objects"), dict):
        out["orphan_objects"] = overview["orphan_objects"]
    return out


def summarize_native_presets(data: Any, *, full: bool = False) -> Any:
    if full or not isinstance(data, dict):
        return data
    presets = data.get("presets") if isinstance(data.get("presets"), list) else []
    compact = [
        {
            k: p[k]
            for k in (
                "id",
                "title",
                "tier",
                "category",
                "default_category",
                "default_path",
                "description",
                "installed",
                "installed_path",
                "installed_source",
                "min_vram_gb",
                "tags",
            )
            if k in p and p[k] is not None
        }
        for p in presets
        if isinstance(p, dict)
    ]
    return {
        "total": len(compact),
        "installed_count": sum(1 for p in compact if p.get("installed")),
        **({"drive_account_id": data["drive_account_id"]} if data.get("drive_account_id") else {}),
        "presets": compact,
    }


def parse_key_value_overrides(pairs: list[str] | None) -> dict[str, Any]:
    """Parse CLI `--set key=value` overrides into typed values (JSON-aware with str fallback)."""
    out: dict[str, Any] = {}
    for raw in pairs or []:
        if "=" not in raw:
            raise StudioClientError(f"--set 参数必须为 key=value 格式（收到 {raw!r}）", code="CLI_INPUT")
        k, v_str = raw.split("=", 1)
        key = k.strip()
        if not key:
            raise StudioClientError(f"--set 键名不能为空（收到 {raw!r}）", code="CLI_INPUT")
        stripped = v_str.strip()
        if stripped in {"true", "false", "null"} or (
            stripped and (stripped[0] in "[{\"-0123456789")
        ):
            try:
                out[key] = json.loads(stripped)
                continue
            except ValueError:
                pass
        out[key] = v_str
    return out


def prepare_and_submit_native_create(
    client: StudioClient,
    *,
    path: str,
    source: str = "comfy",
    values: dict[str, Any] | None = None,
    images: dict[str, str] | None = None,
    videos: dict[str, str] | None = None,
    batch_count: int = 1,
    randomize_seed: bool = False,
    account_id: str | None = None,
    prep: bool = False,
    prep_timeout: float = 300.0,
    on_prep_progress: Any = None,
) -> dict[str, Any]:
    """Upload optional image/video inputs, optionally prepare models, and submit Native Quick-Create prompts."""
    merged_values: dict[str, Any] = dict(values or {})
    uploaded_images: dict[str, Any] = {}
    for field_key, img_ref in (images or {}).items():
        ref_str = str(img_ref or "").strip()
        if not ref_str:
            continue
        if ref_str.startswith("native:"):
            up = client.native_create_upload_image(studio_asset_id=ref_str)
        elif ref_str.startswith("asset:"):
            up = client.native_create_upload_image(studio_asset_id=ref_str.removeprefix("asset:").strip())
        elif Path(ref_str).is_file():
            up = client.native_create_upload_image(file_path=ref_str)
        else:
            up = client.native_create_upload_image(studio_asset_id=ref_str)
        uploaded_images[field_key] = up
        if isinstance(up, dict) and up.get("name"):
            subf = str(up.get("subfolder") or "").strip("/")
            merged_values[field_key] = f"{subf}/{up['name']}" if subf else str(up["name"])

    uploaded_videos: dict[str, Any] = {}
    for field_key, vid_ref in (videos or {}).items():
        ref_str = str(vid_ref or "").strip()
        if not ref_str:
            continue
        if ref_str.startswith("native:"):
            up = client.native_create_upload_video(studio_asset_id=ref_str)
        elif ref_str.startswith("asset:"):
            up = client.native_create_upload_video(studio_asset_id=ref_str.removeprefix("asset:").strip())
        elif Path(ref_str).is_file():
            up = client.native_create_upload_video(file_path=ref_str)
        else:
            up = client.native_create_upload_video(studio_asset_id=ref_str)
        uploaded_videos[field_key] = up
        if isinstance(up, dict) and up.get("name"):
            subf = str(up.get("subfolder") or "").strip("/")
            merged_values[field_key] = f"{subf}/{up['name']}" if subf else str(up["name"])

    prep_result: dict[str, Any] | None = None
    if prep:
        started_prep = client.native_create_prepare(
            path,
            source=source,
            values=merged_values,
            account_id=account_id,
        )
        if isinstance(started_prep, dict) and started_prep.get("skipped"):
            prep_result = {"skipped": True, "started": started_prep}
        else:
            prep_id = started_prep.get("id") or started_prep.get("job_id") if isinstance(started_prep, dict) else None
            prep_state = started_prep.get("state") if isinstance(started_prep, dict) else None
            if prep_id and prep_state not in {"ready", "completed"}:
                final_prep = client.wait_native_prep(
                    str(prep_id),
                    timeout=prep_timeout,
                    on_progress=on_prep_progress,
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

    submitted = client.native_create_submit(
        path,
        source=source,
        values=merged_values,
        batch_count=batch_count,
        randomize_seed=randomize_seed,
        account_id=account_id,
    )
    items = submitted.get("items") if isinstance(submitted, dict) and isinstance(submitted.get("items"), list) else []
    prompt_ids = [str(it["prompt_id"]) for it in items if isinstance(it, dict) and it.get("prompt_id")]
    if not prompt_ids:
        raise StudioClientError("原生快捷创作未返回 prompt_id", detail=submitted)
    return {
        "submitted": submitted,
        "prompt_ids": prompt_ids,
        **({"uploaded_images": uploaded_images} if uploaded_images else {}),
        **({"uploaded_videos": uploaded_videos} if uploaded_videos else {}),
        **({"prep": prep_result} if prep_result is not None else {}),
    }


def extract_workflow_fingerprint_local(doc: Any) -> dict[str, Any]:
    """Client-side lightweight workflow recipe fingerprint (no backend imports required)."""
    empty: dict[str, Any] = {
        "checkpoints": [],
        "diffusion_models": [],
        "text_encoders": [],
        "vae": [],
        "active_loras": [],
        "inactive_lora_count": 0,
        "samplers": [],
        "digest": "",
    }
    if not isinstance(doc, dict) or not doc:
        return empty
    checkpoints: set[str] = set()
    diffusion_models: set[str] = set()
    text_encoders: set[str] = set()
    vae: set[str] = set()
    active_loras: dict[str, dict[str, Any]] = {}
    inactive_loras = 0
    samplers: set[str] = set()

    def _is_finite_number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    def _is_visual_graph(obj: Any) -> bool:
        return isinstance(obj, dict) and isinstance(obj.get("nodes"), list)

    def _is_api_graph(obj: Any) -> bool:
        return (
            isinstance(obj, dict)
            and bool(obj)
            and all(isinstance(v, dict) and isinstance(v.get("class_type"), str) for v in obj.values())
        )

    def _parse_lora_tags(text: str) -> list[dict[str, Any]]:
        parsed: list[dict[str, Any]] = []
        for match in _LOCAL_LORA_TAG_RE.finditer(text):
            name = match.group(1).strip()
            if not name:
                continue
            parts = [p.strip() for p in match.group(2).split(":")]
            entry: dict[str, Any] = {"name": name, "active": True}
            try:
                if parts and parts[0]:
                    entry["strength"] = float(parts[0])
                if len(parts) > 1 and parts[1]:
                    entry["clipStrength"] = float(parts[1])
            except ValueError:
                pass
            parsed.append(entry)
        return parsed

    def _lora_strength_spec(cls: str, field: str, source: dict[str, Any]) -> tuple[list[Any], Any, Any]:
        if cls == "Lora Loader Stack (rgthree)" and field.startswith("lora_"):
            slot = field.split("_", 1)[1]
            keys: tuple[str, ...] = (f"strength_{slot}",)
            sm = source.get(f"strength_{slot}")
            sc = None
        elif cls == "CR LoRA Stack" and field.startswith("lora_name_"):
            slot = field.rsplit("_", 1)[-1]
            keys = (f"model_weight_{slot}", f"clip_weight_{slot}")
            sm = source.get(f"model_weight_{slot}")
            sc = source.get(f"clip_weight_{slot}")
        else:
            keys = ("strength_model", "strength_clip")
            sm = source.get("strength_model")
            sc = source.get("strength_clip")
        raw_strengths = [source[k] for k in keys if k in source]
        return raw_strengths, sm, sc

    def _record_model(
        mtype: str,
        ref: Any,
        *,
        active: bool = True,
        strength_model: Any = None,
        strength_clip: Any = None,
        raw_strengths: list[Any] | None = None,
        require_nonzero_strength: bool = False,
    ) -> None:
        nonlocal inactive_loras
        if not isinstance(ref, str):
            return
        clean = ref.strip()
        if not clean or clean.lower() in {"none", "none.safetensors", "disabled"}:
            return
        name = Path(clean.replace("\\", "/")).name
        if mtype == "loras":
            if active:
                if require_nonzero_strength:
                    numeric = [v for v in (raw_strengths or []) if _is_finite_number(v)]
                    if not any(v != 0 for v in numeric):
                        active = False
                elif raw_strengths and all(_is_finite_number(v) and v == 0 for v in raw_strengths):
                    active = False
            if not active:
                inactive_loras += 1
                return
            entry: dict[str, Any] = {"name": name}
            if _is_finite_number(strength_model):
                entry["strength_model"] = round(float(strength_model), 3)
            if _is_finite_number(strength_clip):
                entry["strength_clip"] = round(float(strength_clip), 3)
            active_loras.setdefault(name.lower(), entry)
            return
        if not active:
            return
        if mtype == "checkpoints":
            checkpoints.add(name)
        elif mtype == "diffusion_models":
            diffusion_models.add(name)
        elif mtype == "text_encoders":
            text_encoders.add(name)
        elif mtype == "vae":
            vae.add(name)

    def _scan_api_graph(graph: dict[str, Any]) -> None:
        for node in graph.values():
            if not isinstance(node, dict):
                continue
            cls = str(node.get("class_type") or "")
            inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
            if cls in _LOCAL_MODEL_RULES:
                for field, mtype in _LOCAL_MODEL_RULES[cls].items():
                    val = inputs.get(field)
                    if not isinstance(val, str):
                        continue
                    active = True
                    if cls == "CR LoRA Stack" and field.startswith("lora_name_"):
                        idx = field.rsplit("_", 1)[-1]
                        active = str(inputs.get(f"switch_{idx}", "On")).strip().lower() != "off"
                    raw_strengths, sm, sc = (
                        _lora_strength_spec(cls, field, inputs) if mtype == "loras" else ([], None, None)
                    )
                    _record_model(
                        mtype,
                        val,
                        active=active,
                        strength_model=sm,
                        strength_clip=sc,
                        raw_strengths=raw_strengths,
                    )
            elif cls in {"Power Lora Loader (rgthree)", "Power Lora Loader"}:
                for k, v in inputs.items():
                    if re.fullmatch(r"lora_\d+", str(k)) and isinstance(v, dict) and "lora" in v:
                        on = v.get("on") is not False
                        raw_strengths = [v[sk] for sk in ("strength", "strengthTwo") if _is_finite_number(v.get(sk))]
                        _record_model(
                            "loras",
                            v.get("lora"),
                            active=on,
                            strength_model=v.get("strength"),
                            strength_clip=v.get("strengthTwo"),
                            raw_strengths=raw_strengths,
                            require_nonzero_strength=True,
                        )
            elif cls in {"Lora Loader (LoraManager)", "Lora Stacker (LoraManager)"}:
                loras_list = inputs.get("loras")
                if isinstance(loras_list, dict):
                    loras_list = loras_list.get("__value__")
                structured = [
                    item for item in (loras_list if isinstance(loras_list, list) else [])
                    if isinstance(item, dict) and isinstance(item.get("name"), str)
                ]
                if not structured:
                    text = inputs.get("text")
                    if isinstance(text, str) and "<lora:" in text:
                        structured = _parse_lora_tags(text)
                for item in structured:
                    raw_strengths = [
                        item[sk] for sk in ("strength", "clipStrength") if _is_finite_number(item.get(sk))
                    ]
                    _record_model(
                        "loras",
                        item.get("name"),
                        active=item.get("active", True) is not False,
                        strength_model=item.get("strength"),
                        strength_clip=item.get("clipStrength"),
                        raw_strengths=raw_strengths,
                    )
            if cls in _LOCAL_SAMPLER_CLASSES:
                sname = inputs.get("sampler_name")
                sched = inputs.get("scheduler")
                if isinstance(sname, str) and sname.strip():
                    combo = f"{sname.strip()}/{sched.strip()}" if isinstance(sched, str) and sched.strip() else sname.strip()
                    samplers.add(combo)

    def _scan_visual_nodes(
        raw_nodes: Any,
        subgraphs: dict[str, dict[str, Any]],
        *,
        parent_bypassed: bool = False,
        stack: frozenset[str] = frozenset(),
    ) -> None:
        if not isinstance(raw_nodes, list):
            return
        for node in raw_nodes:
            if not isinstance(node, dict):
                continue
            bypassed = parent_bypassed or (node.get("mode") in (2, 4))
            cls = str(node.get("type") or "")
            if cls and cls in subgraphs and cls not in stack and len(stack) < 8:
                _scan_visual_nodes(
                    subgraphs[cls].get("nodes"),
                    subgraphs,
                    parent_bypassed=bypassed,
                    stack=stack | {cls},
                )
                continue
            wv = node.get("widgets_values")
            if cls in _LOCAL_WIDGET_SLOTS and isinstance(wv, list):
                slots = _LOCAL_WIDGET_SLOTS[cls]
                mapping = {slots[i]: wv[i] for i in range(min(len(slots), len(wv)))}
                for field, mtype in _LOCAL_MODEL_RULES.get(cls, {}).items():
                    val = mapping.get(field)
                    if not isinstance(val, str):
                        continue
                    active = not bypassed
                    if cls == "CR LoRA Stack" and field.startswith("lora_name_"):
                        idx = field.rsplit("_", 1)[-1]
                        active = active and str(mapping.get(f"switch_{idx}", "On")).strip().lower() != "off"
                    raw_strengths, sm, sc = (
                        _lora_strength_spec(cls, field, mapping) if mtype == "loras" else ([], None, None)
                    )
                    _record_model(
                        mtype,
                        val,
                        active=active,
                        strength_model=sm,
                        strength_clip=sc,
                        raw_strengths=raw_strengths,
                    )
            elif cls in {"Power Lora Loader (rgthree)", "Power Lora Loader"} and isinstance(wv, list):
                for item in wv:
                    if isinstance(item, dict) and "lora" in item:
                        raw_strengths = [
                            item[sk] for sk in ("strength", "strengthTwo") if _is_finite_number(item.get(sk))
                        ]
                        _record_model(
                            "loras",
                            item.get("lora"),
                            active=(not bypassed) and (item.get("on") is not False),
                            strength_model=item.get("strength"),
                            strength_clip=item.get("strengthTwo"),
                            raw_strengths=raw_strengths,
                            require_nonzero_strength=True,
                        )
            elif cls in {"Lora Loader (LoraManager)", "Lora Stacker (LoraManager)"} and isinstance(wv, list):
                structured: list[dict[str, Any]] = []
                text_items: list[str] = []
                for item in wv:
                    if isinstance(item, list):
                        for sub in item:
                            if isinstance(sub, dict) and isinstance(sub.get("name"), str):
                                structured.append(sub)
                    elif isinstance(item, dict) and isinstance(item.get("__value__"), list):
                        for sub in item["__value__"]:
                            if isinstance(sub, dict) and isinstance(sub.get("name"), str):
                                structured.append(sub)
                    elif isinstance(item, str) and "<lora:" in item:
                        text_items.append(item)
                if not structured:
                    for text in text_items:
                        structured.extend(_parse_lora_tags(text))
                for sub in structured:
                    raw_strengths = [
                        sub[sk] for sk in ("strength", "clipStrength") if _is_finite_number(sub.get(sk))
                    ]
                    _record_model(
                        "loras",
                        sub.get("name"),
                        active=(not bypassed) and (sub.get("active", True) is not False),
                        strength_model=sub.get("strength"),
                        strength_clip=sub.get("clipStrength"),
                        raw_strengths=raw_strengths,
                    )

    api_graph = None
    visual = None
    extraction = doc.get("image_extraction") if isinstance(doc.get("image_extraction"), dict) else {}
    for cand in (doc.get("api_graph"), extraction.get("prompt"), doc.get("prompt")):
        if _is_api_graph(cand):
            api_graph = cand
            break
    if api_graph is None:
        for cand in (extraction.get("workflow"), doc.get("editable_graph"), doc.get("workflow"), doc):
            if _is_visual_graph(cand):
                visual = cand
                break
    if api_graph is None and visual is None and _is_api_graph(doc):
        api_graph = doc

    if api_graph:
        _scan_api_graph(api_graph)
    elif visual:
        defs = visual.get("definitions")
        raw_subgraphs = (defs.get("subgraphs") or ()) if isinstance(defs, dict) else ()
        subgraphs = {
            sg["id"]: sg
            for sg in raw_subgraphs
            if isinstance(sg, dict) and isinstance(sg.get("id"), str) and isinstance(sg.get("nodes"), list)
        }
        _scan_visual_nodes(visual.get("nodes"), subgraphs)

    sorted_ckpts = sorted(checkpoints, key=str.lower)
    sorted_unets = sorted(diffusion_models, key=str.lower)
    sorted_clips = sorted(text_encoders, key=str.lower)
    sorted_vaes = sorted(vae, key=str.lower)
    sorted_loras = [active_loras[k] for k in sorted(active_loras.keys())]
    canonical = {
        "checkpoints": [x.lower() for x in sorted_ckpts],
        "diffusion_models": [x.lower() for x in sorted_unets],
        "text_encoders": [x.lower() for x in sorted_clips],
        "vae": [x.lower() for x in sorted_vaes],
        "active_loras": [x["name"].lower() for x in sorted_loras],
    }
    has_any = any(canonical.values())
    digest = (
        hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
        if has_any
        else ""
    )
    return {
        "checkpoints": sorted_ckpts,
        "diffusion_models": sorted_unets,
        "text_encoders": sorted_clips,
        "vae": sorted_vaes,
        "active_loras": sorted_loras,
        "inactive_lora_count": inactive_loras,
        "samplers": sorted(samplers),
        "digest": digest,
    }


def list_native_workflow_fingerprints(
    client: StudioClient,
    *,
    refresh: bool = False,
    compare_path: str | None = None,
    compare_workflow: dict[str, Any] | None = None,
    query: str | None = None,
    limit: int | None = None,
    offset: int = 0,
    full: bool = False,
) -> dict[str, Any]:
    """List or compare Native ComfyUI workflow recipe fingerprints."""
    listed = client.native_workflows_list(refresh=refresh)
    raw_items: list[dict[str, Any]] = []
    if isinstance(listed, dict):
        if isinstance(listed.get("workflows"), list):
            raw_items = [w for w in listed["workflows"] if isinstance(w, dict)]
        else:
            for bucket in ("active", "studio_db", "warmup", "archived"):
                rows = listed.get(bucket)
                if isinstance(rows, list):
                    raw_items.extend(w for w in rows if isinstance(w, dict))

    entries: list[dict[str, Any]] = []
    for item in raw_items:
        fp = item.get("fingerprint") if isinstance(item.get("fingerprint"), dict) else None
        src = str(item.get("source") or "comfy")
        if fp is None and src in {"comfy", "warmup"} and item.get("path"):
            try:
                raw_bytes, _ = client.native_workflows_pull(str(item["path"]), source=src)
                parsed = json.loads(raw_bytes.decode("utf-8"))
                fp = extract_workflow_fingerprint_local(parsed)
            except Exception:
                fp = None
        entries.append(
            {
                "pool": "native",
                "source": item.get("source") or "comfy",
                "path": item.get("path"),
                "node_count": item.get("node_count"),
                "fingerprint": fp,
            }
        )

    has_compare = bool(compare_path or compare_workflow is not None)
    out: dict[str, Any] = {
        "count": len(entries),
    }

    if not has_compare:
        filtered = entries
        q = (query or "").strip().lower()
        if q:
            def _matches_entry(e: dict[str, Any]) -> bool:
                if q in str(e.get("path") or "").lower():
                    return True
                fp_obj = e.get("fingerprint") if isinstance(e.get("fingerprint"), dict) else {}
                for k in ("checkpoints", "diffusion_models", "text_encoders", "vae"):
                    if any(q in str(x).lower() for x in (fp_obj.get(k) or [])):
                        return True
                if any(q in str(item.get("name") or "").lower() for item in (fp_obj.get("active_loras") or []) if isinstance(item, dict)):
                    return True
                return False

            filtered = [e for e in filtered if _matches_entry(e)]
        total_filtered = len(filtered)
        start = max(0, int(offset or 0))
        if limit is not None and limit > 0:
            sliced = filtered[start : start + int(limit)]
            has_more = (start + len(sliced)) < total_filtered
            out["total"] = total_filtered
            out["returned"] = len(sliced)
            out["offset"] = start
            out["limit"] = int(limit)
            out["has_more"] = has_more
            if has_more:
                out["next_offset"] = start + len(sliced)
            out["workflows"] = sliced
        else:
            out["total"] = total_filtered
            out["returned"] = len(filtered[start:])
            out["workflows"] = filtered[start:]
    elif full:
        out["workflows"] = entries

    if has_compare:
        target_doc = compare_workflow if compare_workflow is not None else load_json_file(str(compare_path))
        target_label = str(compare_path) if compare_path else "<inline workflow>"
        target_fp = extract_workflow_fingerprint_local(target_doc)
        target_bases = {
            x.lower()
            for x in (
                *target_fp.get("checkpoints", []),
                *target_fp.get("diffusion_models", []),
            )
        }
        target_loras = {str(item.get("name") or "").lower() for item in target_fp.get("active_loras", [])}
        exact_matches: list[dict[str, Any]] = []
        similar_matches: list[dict[str, Any]] = []

        for entry in entries:
            fp = entry.get("fingerprint")
            if not isinstance(fp, dict):
                continue
            ref = {
                "source": entry.get("source"),
                "path": entry.get("path"),
            }
            if target_fp["digest"] and fp.get("digest") == target_fp["digest"]:
                exact_matches.append({**ref, "digest": fp["digest"]})
                continue
            cand_bases = {
                x.lower()
                for x in (*fp.get("checkpoints", []), *fp.get("diffusion_models", []))
            }
            cand_loras = {str(item.get("name") or "").lower() for item in fp.get("active_loras", [])}
            shared_bases = sorted(target_bases & cand_bases)
            shared_loras = sorted(target_loras & cand_loras)
            if shared_bases or shared_loras:
                similar_matches.append(
                    {
                        **ref,
                        "shared_base_models": shared_bases,
                        "shared_active_loras": shared_loras,
                        "digest": fp.get("digest"),
                    }
                )
        similar_matches.sort(
            key=lambda m: len(m["shared_base_models"]) * 2 + len(m["shared_active_loras"]),
            reverse=True,
        )
        out["compare"] = {
            "target": target_label,
            "pools_checked": ["native"],
            "fingerprint": target_fp,
            "exact_matches": exact_matches,
            "similar_matches": similar_matches,
        }
    return out


def _summarize_account_rest_quota(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    keys = (
        "google_sub_group",
        "gcp_project_key",
        "window_1m_attempts",
        "window_1m_limit",
        "window_4h_succeeded",
        "window_4h_attempts",
        "window_4h_limit",
        "window_24h_succeeded",
        "window_24h_attempts",
        "window_24h_limit",
        "enforce_local_window_limits",
        "local_window_count_mode",
        "active_cooldown_until",
        "active_cooldown_scope",
        "can_send_now",
        "next_ready_at",
        "block_reason",
        "error_code",
    )
    return {k: raw[k] for k in keys if k in raw and raw[k] is not None}


def summarize_rest_quota_overview(raw: Any, *, full: bool = False) -> Any:
    """Compact GET /api/gpu/compute/rest-quota payload for CLI/Agent inspection."""
    if full or not isinstance(raw, dict):
        return raw
    accounts_out: list[dict[str, Any]] = []
    for item in raw.get("accounts") or []:
        if not isinstance(item, dict):
            continue
        entry: dict[str, Any] = {
            "account_id": item.get("account_id"),
            "alias": item.get("alias"),
            "enabled": item.get("enabled"),
            "allow_allocation": bool(item.get("allow_allocation")),
            "colab_cli_connected": bool(item.get("colab_cli_connected")),
            "colab_rest_connected": bool(item.get("colab_rest_connected")),
            "colab_rest_auth_state": item.get("colab_rest_auth_state"),
            "rest_ready": bool(item.get("rest_ready")),
        }
        if item.get("reason_code"):
            entry["reason_code"] = item["reason_code"]
        if item.get("google_sub_group"):
            entry["google_sub_group"] = item["google_sub_group"]
        if item.get("gcp_project_key"):
            entry["gcp_project_key"] = item["gcp_project_key"]
        quota_snap = _summarize_account_rest_quota(item.get("rest_quota"))
        if quota_snap is not None:
            entry["rest_quota"] = quota_snap
        accounts_out.append(entry)
    return {
        "summary": raw.get("summary") or {},
        "settings": raw.get("settings") or {},
        "accounts": accounts_out,
        "projects": raw.get("projects") or [],
    }


def summarize_account_row(row: dict[str, Any]) -> dict[str, Any]:
    active_cnt = int(row.get("active_instance_count") or 0)
    raw_rest_quota = row.get("rest_quota")
    if raw_rest_quota is None and isinstance(row.get("authorization"), dict):
        colab_rest_auth = row["authorization"].get("colab_rest")
        if isinstance(colab_rest_auth, dict):
            raw_rest_quota = colab_rest_auth.get("rest_quota")
    out: dict[str, Any] = {
        "account_id": row.get("account_id"),
        "alias": row.get("alias"),
        "status": row.get("status"),
        "enabled": row.get("enabled"),
        "archived": bool(row.get("archived")),
        "allow_allocation": bool(row.get("allow_allocation")),
        "disallowed_allocations": list(row.get("disallowed_allocations") or []),
        "eligible_gpus": list(row.get("eligible_gpus") or []),
        "colab_connected": bool(row.get("colab_connected")),
        "colab_auth_state": row.get("colab_auth_state"),
        "colab_rest_connected": bool(row.get("colab_rest_connected")),
        "colab_rest_auth_state": row.get("colab_rest_auth_state"),
        "rest_quota": _summarize_account_rest_quota(raw_rest_quota),
        "drive_connected": bool(row.get("drive_connected")),
        "drive_account_id": row.get("drive_account_id"),
        "drive_account_alias": row.get("drive_account_alias"),
        "active_instance_count": active_cnt,
        "instance_count": int(row.get("instance_count") or 0),
        "idle": active_cnt == 0,
    }
    return out


def summarize_job_row(row: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "id": row.get("id"),
        "job_kind": row.get("job_kind"),
        "allocation_channel": row.get("allocation_channel"),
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
        summary["allocation_retry"] = summarize_allocation_retry(row["allocation_retry"], full=False)
    return {
        k: v
        for k, v in summary.items()
        if (k != "job_kind" or v is not None) and (k != "allocation_channel" or v is not None)
    }


def summarize_native_status(raw: Any, *, include_events: bool = False, full: bool = False) -> Any:
    if full or not isinstance(raw, dict):
        return raw
    events = raw.get("events") if isinstance(raw.get("events"), list) else []
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k in _NATIVE_STATUS_BULKY_KEYS:
            continue
        if k == "allocation_retry":
            out[k] = summarize_allocation_retry(v, full=False)
            continue
        out[k] = v
    if include_events:
        out["events"] = events
    else:
        out["event_count"] = len(events)
        if events:
            out["last_event"] = events[0]
    return out


def compact_workflow_prefs_item(item: dict[str, Any]) -> dict[str, Any]:
    """Strip default empty/false/null keys from a single native workflow preference record."""
    return {k: v for k, v in item.items() if v is not None and v is not False and v != [] and v != {}}


def extract_prefs_patch_keys(patch_payload: dict[str, Any]) -> list[str]:
    """Extract canonical 'source:path' workflow keys touched by a workflow-prefs patch payload."""
    raw_items = patch_payload.get("items")
    keys: list[str] = []
    seen: set[str] = set()
    if isinstance(raw_items, dict):
        for k in raw_items:
            if isinstance(k, str) and k.strip() and k not in seen:
                seen.add(k)
                keys.append(k)
    elif isinstance(raw_items, list):
        for row in raw_items:
            if not isinstance(row, dict):
                continue
            src = str(row.get("source") or "comfy").strip() or "comfy"
            pth = str(row.get("path") or "").strip().lstrip("/")
            if not pth:
                continue
            key = f"{src}:{pth}"
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def summarize_workflow_prefs(
    raw: Any,
    *,
    full: bool = False,
    query: str | None = None,
    path: str | None = None,
    updated_keys: Iterable[str] | None = None,
) -> Any:
    """Compact native workflow prefs payload by stripping default empty fields or scoping to updated keys."""
    if not isinstance(raw, dict):
        return raw
    all_items = raw.get("items")
    if not isinstance(all_items, dict):
        return raw
    if full and updated_keys is None and not query and not path:
        return raw

    base: dict[str, Any] = {}
    for k in ("drive_account_id", "categories", "schema_version", "updated_at"):
        if k in raw and raw[k] is not None:
            base[k] = raw[k]

    if updated_keys is not None:
        if full:
            return raw
        wanted = list(dict.fromkeys(str(k) for k in updated_keys if isinstance(k, str) and k.strip()))
        updated_map: dict[str, Any] = {}
        for k in wanted:
            entry = all_items.get(k)
            if isinstance(entry, dict):
                updated_map[k] = compact_workflow_prefs_item(entry)
            else:
                updated_map[k] = {}
        out: dict[str, Any] = {
            **base,
            "updated_items": updated_map,
            "total_items": len(all_items),
        }
        return out

    clean_path = path.strip() if isinstance(path, str) and path.strip() else None
    clean_query = query.strip().lower() if isinstance(query, str) and query.strip() else None
    compact_items: dict[str, Any] = {}
    for k, v in all_items.items():
        if not isinstance(v, dict):
            continue
        if clean_path:
            k_suffix = k.split(":", 1)[1] if ":" in k else k
            if k != clean_path and k_suffix != clean_path:
                continue
        if clean_query:
            hay = " ".join(
                str(x or "")
                for x in (k, v.get("display_name"), v.get("category"), v.get("description"), v.get("bound_api_path"))
            ).lower()
            if clean_query not in hay:
                continue
        compacted = v if full else compact_workflow_prefs_item(v)
        if compacted or clean_path:
            compact_items[k] = compacted

    return {
        **base,
        "total_items": len(all_items),
        "returned_items": len(compact_items),
        "items": compact_items,
    }


def summarize_hf_files_result(raw: Any, *, full: bool = False) -> Any:
    """Compact search_hf_files output by hoisting shared repo/revision and deduplicating identical URLs."""
    if full or not isinstance(raw, dict):
        return raw
    matches = raw.get("matches")
    if not isinstance(matches, list):
        return raw
    repos = raw.get("repos") if isinstance(raw.get("repos"), list) else []
    single_repo_id: str | None = None
    single_revision: str | None = None
    if len(repos) == 1 and isinstance(repos[0], dict) and repos[0].get("repo_id"):
        single_repo_id = str(repos[0]["repo_id"])
        rev_val = repos[0].get("revision")
        single_revision = str(rev_val) if isinstance(rev_val, str) and rev_val else None

    compact_matches: list[dict[str, Any]] = []
    for row in matches:
        if not isinstance(row, dict):
            compact_matches.append(row)
            continue
        item: dict[str, Any] = {}
        if not single_repo_id and row.get("repo_id"):
            item["repo_id"] = row["repo_id"]
        path_val = row.get("path")
        filename_val = row.get("filename")
        if path_val:
            item["path"] = path_val
        if filename_val and filename_val != path_val:
            item["filename"] = filename_val
        mtype = row.get("model_type")
        if mtype and mtype != "unknown":
            item["model_type"] = mtype
        if row.get("expected_size") is not None:
            item["expected_size"] = row["expected_size"]
        if row.get("expected_sha256"):
            item["expected_sha256"] = row["expected_sha256"]
        dl_url = row.get("download_url")
        src_url = row.get("source_url")
        if dl_url:
            item["download_url"] = dl_url
        if src_url and src_url != dl_url:
            item["source_url"] = src_url
        if row.get("exact_match") is True:
            item["exact_match"] = True
        compact_matches.append(item)

    out: dict[str, Any] = {}
    if single_repo_id:
        out["repo_id"] = single_repo_id
        if single_revision:
            out["revision"] = single_revision
    out["repos"] = repos
    for k in ("total_matched", "returned", "truncated", "missing_filenames"):
        if k in raw and raw[k] is not None:
            out[k] = raw[k]
    if raw.get("warnings"):
        out["warnings"] = raw["warnings"]
    out["matches"] = compact_matches
    return out


def summarize_model_library_item(
    row: dict[str, Any],
    *,
    fields: Iterable[str] | None = None,
) -> dict[str, Any]:
    if fields is not None:
        wanted = [str(f).strip() for f in fields if isinstance(f, str) and str(f).strip()]
        if wanted:
            projected: dict[str, Any] = {}
            for key in wanted:
                if key == "source_url":
                    val = row.get("original_source_url") or row.get("source_url") or row.get("download_url")
                else:
                    val = row.get(key)
                if val is not None and val != [] and val != {}:
                    projected[key] = val
            return projected

    out: dict[str, Any] = {
        "id": row.get("id"),
        "filename": row.get("filename"),
        "model_type": row.get("model_type"),
        "state": row.get("state"),
        "size": row.get("size"),
        "architecture": row.get("architecture"),
        "source": row.get("source"),
    }
    raw_triggers = row.get("trigger_words")
    if isinstance(raw_triggers, list):
        clean_triggers = [str(t).strip() for t in raw_triggers if isinstance(t, str) and t.strip()]
        if clean_triggers:
            out["trigger_words"] = clean_triggers[:12]
            if len(clean_triggers) > 12:
                out["trigger_words_total"] = len(clean_triggers)
    src_url = row.get("original_source_url") or row.get("source_url") or row.get("download_url")
    if isinstance(src_url, str) and src_url.strip():
        out["source_url"] = src_url.strip()
    return out


def summarize_model_wait_item(row: Any) -> Any:
    if not isinstance(row, dict):
        return row
    state = row.get("state")
    sha = row.get("sha256")
    integrity = row.get("integrity")
    if integrity is None:
        if state == "ready" and isinstance(sha, str) and sha.strip():
            integrity = "verified"
        elif state == "remote_only":
            integrity = "remote_only"
        elif state in {"failed", "cancelled"}:
            integrity = state
    err = row.get("error") or row.get("error_message") or row.get("last_error")
    out: dict[str, Any] = {
        "id": row.get("id"),
        "filename": row.get("filename"),
        "model_type": row.get("model_type"),
        "state": state,
        "size": row.get("size") or row.get("expected_size"),
    }
    if isinstance(sha, str) and sha.strip():
        out["sha256"] = sha.strip()
    if integrity is not None:
        out["integrity"] = integrity
    if err:
        out["error"] = err
    return out


def summarize_models_wait_output(result: Any, *, full: bool = False) -> Any:
    if full or not isinstance(result, dict):
        return result
    models = result.get("models")
    if not isinstance(models, list):
        return result
    return {
        **result,
        "models": [summarize_model_wait_item(m) for m in models],
    }


def summarize_model_ingest_item(item: Any, *, full: bool = False) -> Any:
    if full or not isinstance(item, dict):
        return item
    if item.get("requires_selection"):
        files = item.get("files") if isinstance(item.get("files"), list) else []
        compact_files = [
            {
                k: f.get(k)
                for k in ("filename", "display_name", "expected_size", "model_type", "download_url")
                if isinstance(f, dict) and f.get(k) is not None
            }
            for f in files[:25]
        ]
        out_sel: dict[str, Any] = {
            "url": item.get("url"),
            "ok": False,
            "requires_selection": True,
            "message": item.get("message"),
            "file_count": len(files),
            "files": compact_files,
        }
        return out_sel
    created = item.get("created") if isinstance(item.get("created"), dict) else {}
    created_model = created.get("model") if isinstance(created.get("model"), dict) else created
    prepared = item.get("prepare") if isinstance(item.get("prepare"), dict) else {}
    out: dict[str, Any] = {
        "ok": bool(item.get("ok")),
    }
    if item.get("model_id") or created_model.get("id"):
        out["id"] = item.get("model_id") or created_model.get("id")
    if created_model.get("filename"):
        out["filename"] = created_model.get("filename")
    if created_model.get("model_type"):
        out["model_type"] = created_model.get("model_type")
    state = item.get("state") or created_model.get("state")
    if state is not None:
        out["state"] = state
    size = created_model.get("size") or created_model.get("expected_size")
    if size is not None:
        out["size"] = size
    sha = created_model.get("sha256")
    if isinstance(sha, str) and sha.strip():
        out["sha256"] = sha.strip()
        if state == "ready":
            out["integrity"] = "verified"
    if prepared.get("id"):
        out["task_id"] = prepared.get("id")
    if prepared.get("state"):
        out["task_state"] = prepared.get("state")
    if not out["ok"]:
        if item.get("url"):
            out["url"] = item.get("url")
        if item.get("code"):
            out["code"] = item.get("code")
        err = item.get("error") or item.get("message")
        if err:
            out["error"] = err
    return out


def summarize_inspect_dep(
    dep: dict[str, Any],
    *,
    omit_near_duplicates: bool = False,
    max_near_duplicates: int | None = None,
) -> dict[str, Any]:
    keep = (
        "node_id",
        "node_type",
        "field",
        "model_type",
        "reference",
        "required",
        "disabled",
        "status",
        "effective_status",
        "match_kind",
        "suggested_reference",
        "source_hint",
        "source_hint_via",
        "air_urn",
        "matched_library_models",
        "duplicate_library_ids",
        "near_duplicates",
    )
    out = {k: dep[k] for k in keep if k in dep and dep[k] not in (None, [], {})}
    # Avoid confusing `status: "needs_confirmation"` on already-ready filename matches in compact view.
    if out.get("effective_status") in {"ready", "ready_by_filename"} and out.get("status") == "needs_confirmation":
        out.pop("status", None)
    if omit_near_duplicates:
        near = out.pop("near_duplicates", None)
        matched = out.pop("matched_library_models", None)
        if near or matched:
            out["in_suspected_duplicates"] = True
            top_list = matched if isinstance(matched, list) and matched else near
            if isinstance(top_list, list) and top_list and isinstance(top_list[0], dict):
                top_fn = top_list[0].get("filename")
                if top_fn:
                    out["top_near_duplicate"] = top_fn
    elif max_near_duplicates is not None and isinstance(out.get("near_duplicates"), list):
        out["near_duplicates"] = out["near_duplicates"][: max(1, int(max_near_duplicates))]
    return out


def _is_cjk_like_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
    )


def _decode_civitai_utf8_hex(text: str) -> str:
    """Decode Civitai-style uppercase UTF-8 hex runs (e.g. E585B6E4B889 -> '其三') safely."""

    def _replace(match: re.Match[str]) -> str:
        raw_hex = match.group(0)
        # Avoid slicing an isolated 6-hex chunk out of the middle of an uppercase hash.
        if len(raw_hex) == 6:
            start, end = match.span()
            left_hex = start > 0 and text[start - 1] in _HEX_UPPER_CHARS
            right_hex = end < len(text) and text[end] in _HEX_UPPER_CHARS
            if left_hex and right_hex:
                return raw_hex
        try:
            decoded = bytes.fromhex(raw_hex).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return raw_hex
        if decoded and all(_is_cjk_like_char(ch) for ch in decoded):
            return f" {decoded} "
        return raw_hex

    return _UTF8_CJK_HEX_RE.sub(_replace, text)


def _fuzzy_stem(name: str) -> list[str]:
    clean_name = Path(str(name).replace("\\", "/")).name
    stem = Path(clean_name).stem
    # Strip trailing Civitai/mirror 4-char random shortcode suffix (e.g. `.Ng66`).
    stem = _CIVITAI_SHORTCODE_RE.sub("", stem)
    # Restore Civitai-encoded uppercase UTF-8 hex CJK runs before lowercasing/splitting.
    stem = _decode_civitai_utf8_hex(stem)
    # Split camelCase & acronym boundaries before lowercasing.
    stem = _CAMEL_ACRONYM_RE.sub(r"\1 \2", stem)
    stem = _CAMEL_LOWER_UPPER_RE.sub(r"\1 \2", stem)
    lowered = stem.lower()
    tokens: list[str] = []
    for tok in _ASCII_OR_CJK_TOKEN_RE.findall(lowered):
        if _is_cjk_like_char(tok[0]):
            tokens.append(tok)
        elif len(tok) >= 2 and tok not in _STEM_STOPWORDS:
            tokens.append(tok)
    return tokens


def _ready_basename_matches(dep: dict[str, Any], library_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    raw_ref = str(dep.get("reference") or "").strip()
    if not raw_ref:
        return []
    ref_basename = Path(raw_ref.replace("\\", "/")).name.lower()
    if not ref_basename:
        return []
    dep_type = dep.get("model_type")
    exp_sha = str(dep.get("expected_sha256") or "").strip().lower()
    exp_size = dep.get("expected_size")
    matches: list[dict[str, Any]] = []
    for item in library_items:
        if not isinstance(item, dict) or item.get("state") != "ready":
            continue
        if dep_type and dep_type != "unknown" and item.get("model_type") and item.get("model_type") != dep_type:
            continue
        if exp_sha:
            cand_sha = str(item.get("sha256") or item.get("expected_sha256") or "").strip().lower()
            if not cand_sha or cand_sha != exp_sha:
                continue
        if isinstance(exp_size, int) and not isinstance(exp_size, bool) and exp_size > 0:
            cand_size = item.get("size")
            if isinstance(cand_size, int) and not isinstance(cand_size, bool) and cand_size > 0 and cand_size != exp_size:
                continue
        cand_name = Path(str(item.get("filename") or "").replace("\\", "/")).name.lower()
        if cand_name == ref_basename:
            matches.append(
                {
                    "id": item.get("id"),
                    "filename": item.get("filename"),
                    "relative_path": item.get("relative_path") or item.get("filename"),
                    "model_type": item.get("model_type"),
                    "size": item.get("size"),
                    "drive_file_id": item.get("drive_file_id"),
                    "sha256": item.get("sha256"),
                }
            )
    return matches


def _candidates_physically_unique(candidates: list[dict[str, Any]]) -> bool:
    if len(candidates) <= 1:
        return bool(candidates)
    phys_keys: set[tuple[str, str]] = set()
    for c in candidates:
        did = str(c.get("drive_file_id") or "").strip()
        sha = str(c.get("sha256") or "").strip().lower()
        if not did or not sha:
            return False
        phys_keys.add((did, sha))
    return len(phys_keys) == 1


def _unique_suggested_reference(dep: dict[str, Any], candidates: list[dict[str, Any]]) -> str | None:
    if isinstance(dep.get("suggested_reference"), str) and dep["suggested_reference"].strip():
        return dep["suggested_reference"].strip()
    if not _candidates_physically_unique(candidates):
        return None
    paths = {
        str(c.get("relative_path") or c.get("filename") or "").strip()
        for c in candidates
        if isinstance(c, dict) and str(c.get("relative_path") or c.get("filename") or "").strip()
    }
    if len(paths) == 1:
        return next(iter(paths))
    return None


def find_near_duplicates(dep: dict[str, Any], library_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def load_workflow_input(
    *,
    workflow_path: str | None = None,
    workflow: dict[str, Any] | None = None,
    unwrap_prompt: bool = True,
) -> dict[str, Any]:
    """Load a workflow JSON dict from either an inline dict or a local file path."""
    if workflow is not None:
        raw = workflow
    elif workflow_path:
        path = Path(workflow_path)
        if not path.is_file():
            raise StudioClientError(f"本地工作流文件不存在：{path}", code="FILE_NOT_FOUND")
        raw = load_json_file(path)
    else:
        raise StudioClientError("请提供 workflow（JSON 对象）或 workflow_path（本地文件路径）", code="CLI_INPUT")
    if not isinstance(raw, dict):
        raise StudioClientError("工作流 JSON 顶层必须是对象", code="CLI_INPUT")
    if unwrap_prompt and isinstance(raw.get("prompt"), dict):
        return raw["prompt"]
    return raw


def build_native_prep_payload(
    *,
    workflow_path: str | None = None,
    ref: str | None = None,
    workflow: dict[str, Any] | None = None,
) -> dict[str, Any]:
    provided = sum(bool(x is not None and x != "") for x in (workflow_path, ref, workflow))
    if provided != 1:
        raise StudioClientError(
            "请提供 workflow_path、workflow 或 ref（例如 comfy:demo.json），三选一",
            code="CLI_INPUT",
        )
    if ref:
        return {"workflow_ref": parse_workflow_ref(ref)}
    raw = workflow if workflow is not None else load_json_file(str(workflow_path))
    if (
        isinstance(raw, dict)
        and set(raw).issubset({"workflow", "workflow_ref", "dependencies"})
        and ("workflow" in raw) != ("workflow_ref" in raw)
    ):
        return raw
    return {"workflow": raw}


def make_preview_thumbnail(
    blob: bytes,
    *,
    max_dim: int = 1024,
    quality: int = 82,
) -> tuple[bytes, str, dict[str, Any]] | None:
    """Create a bounded WebP/JPEG preview thumbnail and image metadata for MCP ImageContent.

    Returns ``(thumb_bytes, mime_type, metadata)`` when ``blob`` is a decodable image,
    or ``None`` for non-image binaries (video/audio/etc.).
    """
    sha256 = hashlib.sha256(blob).hexdigest()
    try:
        from PIL import Image, ImageOps
    except Exception:
        return None
    try:
        with Image.open(io.BytesIO(blob)) as img:
            img = ImageOps.exif_transpose(img)
            orig_w, orig_h = img.size
            if orig_w <= 0 or orig_h <= 0:
                return None
            work = img.copy()
            cap = max(128, min(int(max_dim), 2048))
            if max(orig_w, orig_h) > cap:
                work.thumbnail((cap, cap), Image.Resampling.LANCZOS)
            thumb_w, thumb_h = work.size
            out = io.BytesIO()
            fmt = "WEBP"
            mime = "image/webp"
            if work.mode not in {"RGB", "RGBA"}:
                work = work.convert("RGBA" if "A" in work.getbands() else "RGB")
            try:
                work.save(out, format=fmt, quality=quality, method=4)
            except Exception:
                out = io.BytesIO()
                fmt = "JPEG"
                mime = "image/jpeg"
                work.convert("RGB").save(out, format=fmt, quality=quality, optimize=True)
            thumb_bytes = out.getvalue()
            return (
                thumb_bytes,
                mime,
                {
                    "width": orig_w,
                    "height": orig_h,
                    "bytes": len(blob),
                    "sha256": sha256,
                    "thumb_width": thumb_w,
                    "thumb_height": thumb_h,
                    "thumb_bytes": len(thumb_bytes),
                    "thumb_mime_type": mime,
                },
            )
    except Exception:
        return None


def get_studio_status(client: StudioClient) -> dict[str, Any]:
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
    usage_summary: dict[str, Any] = {
        k: usage_data.get(k)
        for k in (
            "timezone",
            "local_date",
            "today_actual_cu",
            "history_actual_cu",
            "daily_limit",
            "active_runtimes",
            "active_sessions",
            "guard",
            "daily_cap_cu",
            "balance_floor_cu",
            "fuse",
            "cu_guard",
        )
        if isinstance(usage_data, dict) and k in usage_data
    }
    if isinstance(usage_data, dict):
        guard_obj = usage_data.get("guard")
        if isinstance(guard_obj, dict):
            usage_summary.setdefault("daily_cap_cu", guard_obj.get("daily_limit_cu"))
            usage_summary.setdefault("balance_floor_cu", guard_obj.get("min_balance_cu"))
        if isinstance(usage_data.get("accounts"), list):
            usage_summary["accounts"] = [
                {
                    k: row.get(k)
                    for k in ("account_id", "alias", "balance", "below_floor", "colab_connected", "colab_auth_state", "balance_stale", "error")
                    if k in row
                }
                for row in usage_data["accounts"]
                if isinstance(row, dict)
            ]
        ccu_obj = usage_data.get("ccu")
        if isinstance(ccu_obj, dict):
            usage_summary["ccu"] = {
                k: v for k, v in ccu_obj.items() if k != "snapshots"
            }
    rest_summary = native_st.get("rest_quota_summary") if isinstance(native_st, dict) else None
    rest_channels: dict[str, Any] | None = None
    if isinstance(rest_summary, dict):
        rest_channels = {
            k: rest_summary.get(k)
            for k in (
                "bound_accounts",
                "ready_accounts",
                "distinct_google_subs",
                "window_4h_succeeded",
                "window_4h_attempts",
                "window_24h_succeeded",
                "window_24h_attempts",
                "active_cooldown_count",
                "earliest_ready_at",
                "retry_enabled",
                "enforce_local_window_limits",
            )
            if k in rest_summary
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
                or str(native_st.get("state") or "").lower() in ACTIVE_JOB_STATES
            ),
            "state": native_st.get("state"),
            "stage": native_st.get("stage"),
            "ready": native_st.get("ready"),
            "instance_id": native_st.get("instance_id"),
            "gpu_reported": native_st.get("gpu_reported"),
            "allocation_channel": native_st.get("allocation_channel"),
        },
        **({"rest_channels": rest_channels} if rest_channels is not None else {}),
        "active_instances": active_instances,
        "total_instance_records": len(instances),
    }


def list_accounts_data(
    client: StudioClient,
    *,
    idle_only: bool = False,
    include_archived: bool = False,
    full: bool = False,
) -> dict[str, Any]:
    rows = client.list_accounts()
    if not include_archived:
        rows = [r for r in rows if isinstance(r, dict) and not r.get("archived")]
    if idle_only:
        rows = [r for r in rows if isinstance(r, dict) and int(r.get("active_instance_count") or 0) == 0]
    if not full:
        rows = [summarize_account_row(r) for r in rows if isinstance(r, dict)]
    return {"accounts": rows}


def list_models_data(
    client: StudioClient,
    *,
    model_type: str | None = None,
    query: str | None = None,
    state: str | None = None,
    architecture: str | None = None,
    filenames: list[str] | None = None,
    filenames_only: bool = False,
    limit: int | None = None,
    offset: int = 0,
    summary: bool = False,
    fields: list[str] | None = None,
) -> Any:
    data = client.list_model_library(
        model_type=model_type,
        query=query,
        state=state,
        architecture=architecture,
    )
    if not isinstance(data, dict):
        return data
    items = [m for m in (data.get("items") or []) if isinstance(m, dict)]
    missing_filenames: list[str] | None = None
    if filenames:
        normalized_requests = [
            (raw.strip(), Path(raw.strip().replace("\\", "/")).name.lower())
            for raw in filenames
            if isinstance(raw, str) and raw.strip()
        ]
        wanted_basenames = {bn for _, bn in normalized_requests if bn}
        wanted_exact = {raw.replace("\\", "/").lstrip("/").lower() for raw, _ in normalized_requests}
        matched_items: list[dict[str, Any]] = []
        matched_basenames: set[str] = set()
        matched_exact: set[str] = set()
        for m in items:
            fn = str(m.get("filename") or "").strip()
            rel = str(m.get("relative_path") or fn).strip().replace("\\", "/").lstrip("/")
            bn = Path(fn.replace("\\", "/")).name.lower()
            if bn in wanted_basenames or rel.lower() in wanted_exact or fn.lower() in wanted_exact:
                matched_items.append(m)
                if bn:
                    matched_basenames.add(bn)
                if rel:
                    matched_exact.add(rel.lower())
                if fn:
                    matched_exact.add(fn.lower())
        items = matched_items
        missing_filenames = [
            raw
            for raw, bn in normalized_requests
            if bn not in matched_basenames and raw.replace("\\", "/").lstrip("/").lower() not in matched_exact
        ]

    total = len(items)
    start = max(0, int(offset or 0))
    if limit is not None and limit > 0:
        sliced = items[start : start + int(limit)]
        has_more = (start + len(sliced)) < total
    else:
        sliced = items[start:]
        has_more = False

    page_meta: dict[str, Any] = {
        "total": total,
        "matched_count": total,
        "returned": len(sliced),
        "offset": start,
        **({"limit": int(limit)} if limit is not None and limit > 0 else {}),
        "has_more": has_more,
        **({"next_offset": start + len(sliced)} if has_more else {}),
    }

    if filenames_only:
        out_names: dict[str, Any] = {
            **page_meta,
            "filenames": [str(m.get("filename") or "") for m in sliced if m.get("filename")],
        }
        if missing_filenames is not None:
            out_names["missing_filenames"] = missing_filenames
        return out_names
    if summary or fields:
        out: dict[str, Any] = {}
        if isinstance(data.get("statistics"), dict):
            stats = dict(data["statistics"])
            if isinstance(stats.get("by_type"), dict):
                stats["by_type"] = {
                    k: v
                    for k, v in stats["by_type"].items()
                    if isinstance(v, dict) and int(v.get("count") or 0) > 0
                }
            out["statistics"] = stats
        out.update(page_meta)
        if missing_filenames is not None:
            out["missing_filenames"] = missing_filenames
        out["items"] = [summarize_model_library_item(m, fields=fields) for m in sliced]
        for extra_k, extra_v in data.items():
            if extra_k not in {"statistics", "items", "types"}:
                out[extra_k] = extra_v
        return out
    ordered: dict[str, Any] = {}
    if "statistics" in data:
        ordered["statistics"] = data["statistics"]
    ordered.update(page_meta)
    ordered["items"] = sliced
    if missing_filenames is not None:
        ordered["missing_filenames"] = missing_filenames
    for k, v in data.items():
        if k not in {"statistics", "items"}:
            ordered[k] = v
    return ordered


def inspect_models_with_dedupe(
    client: StudioClient,
    source: str | dict[str, Any],
    *,
    summary: bool = False,
    include_optional: bool = False,
) -> dict[str, Any]:
    if isinstance(source, dict):
        payload = source
    elif isinstance(source, str) and source.startswith(("http://", "https://")):
        payload = {"url": source}
    else:
        raw = load_json_file(str(source))
        payload = raw if isinstance(raw, dict) else {"workflow": raw}
    result = client.inspect_workflow_models(payload)
    lib = client.list_model_library()
    lib_items = lib.get("items") or []
    by_id = {item.get("id"): item for item in lib_items if isinstance(item, dict) and item.get("id")}
    exact_ready, ready_needs_path_rewrite, suspected_duplicates, missing_with_hint, missing_no_source = [], [], [], [], []
    optional_collapsed = 0
    collapse_optional = summary and not include_optional
    duplicate_library_records_detected = 0

    def _collapse_physical_duplicates(raw_cands: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
        nonlocal duplicate_library_records_detected
        if len(raw_cands) <= 1:
            return raw_cands, []
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        unkeyed: list[dict[str, Any]] = []
        for cand in raw_cands:
            src = by_id.get(cand.get("id")) if isinstance(cand, dict) else None
            did = str((src or cand).get("drive_file_id") or "").strip()
            sha = str((src or cand).get("sha256") or "").strip().lower()
            if did and sha:
                grouped.setdefault((did, sha), []).append(cand)
            else:
                unkeyed.append(cand)
        collapsed: list[dict[str, Any]] = []
        dup_ids: list[str] = []
        for members in grouped.values():
            collapsed.append(members[0])
            if len(members) > 1:
                extra = [str(m["id"]) for m in members[1:] if m.get("id")]
                dup_ids.extend(extra)
                duplicate_library_records_detected += len(extra)
        collapsed.extend(unkeyed)
        return collapsed, dup_ids

    for dep in result.get("dependencies") or []:
        is_optional = (dep.get("required") is False) or bool(dep.get("disabled"))
        if collapse_optional and is_optional:
            optional_collapsed += 1
            continue
        if dep.get("status") == "matched":
            exact_ready.append({**dep, "match_kind": "identity", "effective_status": "ready"})
            continue
        if dep.get("status") == "needs_confirmation" and dep.get("candidates"):
            ready_cands = [
                {
                    "id": by_id[cid].get("id"),
                    "filename": by_id[cid].get("filename"),
                    "relative_path": by_id[cid].get("relative_path") or by_id[cid].get("filename"),
                    "model_type": by_id[cid].get("model_type"),
                    "size": by_id[cid].get("size") or by_id[cid].get("expected_size"),
                    "state": by_id[cid].get("state"),
                }
                for cid in dep["candidates"]
                if cid in by_id and by_id[cid].get("state") in {"ready", "remote_only"}
            ]
            collapsed_cands, dup_ids = _collapse_physical_duplicates(ready_cands)
            mk = dep.get("match_kind")
            if collapsed_cands and (mk == "exact_filename" or (mk is None and len(collapsed_cands) == 1)):
                exact_ready.append(
                    {
                        **dep,
                        "match_kind": mk or "exact_filename",
                        "effective_status": "ready_by_filename",
                        "matched_library_models": collapsed_cands,
                        **({"duplicate_library_ids": dup_ids} if dup_ids else {}),
                    }
                )
                continue
            if collapsed_cands and mk == "path_mismatch":
                # Trust the server's explicit suggested_reference on path_mismatch; do not override a server rejection
                # (e.g. SHA-256/size/source-identity conflict or physically distinct duplicates).
                suggested_ref = (
                    dep["suggested_reference"].strip()
                    if isinstance(dep.get("suggested_reference"), str) and dep["suggested_reference"].strip()
                    else None
                )
                if suggested_ref:
                    ready_needs_path_rewrite.append(
                        {
                            **dep,
                            "match_kind": "path_mismatch",
                            "effective_status": "ready_by_basename_strip_prefix",
                            "suggested_reference": suggested_ref,
                            "matched_library_models": collapsed_cands,
                            **({"duplicate_library_ids": dup_ids} if dup_ids else {}),
                        }
                    )
                    continue
            if collapsed_cands:
                enriched_cand = {
                    **dep,
                    "matched_library_models": collapsed_cands,
                    **({"duplicate_library_ids": dup_ids} if dup_ids else {}),
                }
                suspected_duplicates.append(enriched_cand)
                if dep.get("source_hint"):
                    missing_with_hint.append(enriched_cand)
                else:
                    missing_no_source.append(enriched_cand)
                continue
        # Client-side basename fallback (also protects against older servers that didn't strip Windows '\\' prefixes).
        basename_cands = _ready_basename_matches(dep, lib_items)
        if basename_cands:
            suggested_ref = _unique_suggested_reference(dep, basename_cands)
            collapsed_base, dup_base_ids = _collapse_physical_duplicates(basename_cands)
            if suggested_ref:
                ready_needs_path_rewrite.append(
                    {
                        **dep,
                        "match_kind": "path_mismatch",
                        "effective_status": "ready_by_basename_strip_prefix",
                        "suggested_reference": suggested_ref,
                        "matched_library_models": collapsed_base,
                        **({"duplicate_library_ids": dup_base_ids} if dup_base_ids else {}),
                    }
                )
                continue
            enriched_base = {
                **dep,
                "matched_library_models": collapsed_base,
                **({"duplicate_library_ids": dup_base_ids} if dup_base_ids else {}),
            }
            suspected_duplicates.append(enriched_base)
            if dep.get("source_hint"):
                missing_with_hint.append(enriched_base)
            else:
                missing_no_source.append(enriched_base)
            continue
        near = find_near_duplicates(dep, lib_items)
        enriched = {**dep, "near_duplicates": near}
        if near:
            suspected_duplicates.append(enriched)
        if dep.get("source_hint"):
            missing_with_hint.append(enriched)
        else:
            missing_no_source.append(enriched)
    dedupe_report: dict[str, Any] = {
        "ready_exact": [summarize_inspect_dep(d) for d in exact_ready] if summary else exact_ready,
        "ready_needs_path_rewrite": (
            [summarize_inspect_dep(d) for d in ready_needs_path_rewrite] if summary else ready_needs_path_rewrite
        ),
        "suspected_duplicates": (
            [summarize_inspect_dep(d, max_near_duplicates=3) for d in suspected_duplicates]
            if summary
            else suspected_duplicates
        ),
        "missing_with_hint": (
            [summarize_inspect_dep(d, omit_near_duplicates=True) for d in missing_with_hint]
            if summary
            else missing_with_hint
        ),
        "missing_no_source": (
            [summarize_inspect_dep(d, omit_near_duplicates=True) for d in missing_no_source]
            if summary
            else missing_no_source
        ),
    }
    if optional_collapsed:
        dedupe_report["optional_collapsed_count"] = optional_collapsed
    if duplicate_library_records_detected:
        dedupe_report["duplicate_library_records_detected"] = duplicate_library_records_detected
        dedupe_report["duplicate_library_hint"] = (
            "检测到多条模型库索引指向同一物理文件（已自动去重展示）；可调用 models_ingest(action='deduplicate', dry_run=True) 预览合并清理。"
        )
    ordered_inspect: dict[str, Any] = {}
    for k in (
        "models_ready",
        "models_ready_strict",
        "models_ready_by_filename",
        "summary",
        "warnings",
        "compatibility_warnings",
        "format",
        "node_count",
        "civitai_air_hints",
    ):
        if k in result:
            if k == "summary" and isinstance(result[k], dict):
                s_copy = dict(result[k])
                s_copy.setdefault("ready_by_identity", s_copy.get("ready", 0))
                ordered_inspect[k] = s_copy
            else:
                ordered_inspect[k] = result[k]
    if ordered_inspect.get("models_ready") is True and ordered_inspect.get("models_ready_strict") is False:
        ordered_inspect["readiness_note"] = (
            "所有必需模型均已按精确文件名命中模型库就绪文件（普通 API JSON 无内嵌 SHA-256，因此 ready_by_identity=0 属正常现象）。"
        )
    ordered_inspect["dedupe_report"] = dedupe_report
    if not summary:
        for k, v in result.items():
            if k not in ordered_inspect:
                ordered_inspect[k] = v
    return ordered_inspect


def add_single_model_item(
    client: StudioClient,
    *,
    url: str,
    model_type: str | None,
    filename: str | None = None,
    sha256: str | None = None,
    no_prepare: bool = False,
    remote_only: bool = False,
) -> dict[str, Any]:
    resolved = client.resolve_model_url(url, model_type=model_type)
    files = resolved.get("files") or []
    chosen = None
    if filename:
        chosen = next(
            (f for f in files if f.get("filename") == filename or Path(str(f.get("filename") or "")).name == filename),
            None,
        )
        if chosen is None and files:
            available = [str(f.get("filename") or "") for f in files if f.get("filename")]
            preview = "、".join(available[:10])
            if len(available) > 10:
                preview += f" 等共 {len(available)} 个文件"
            raise StudioClientError(
                f"链接解析结果中未找到指定文件「{filename}」" + (f"（可选：{preview}）" if preview else ""),
                code="CLI_INPUT",
                detail={"filename": filename, "available_files": available},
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
    if remote_only:
        payload["remote_only"] = True
    created = client.add_library_model(payload)
    model_id = created.get("id") or (created.get("model") or {}).get("id")
    created_state = created.get("state") or (created.get("model") or {}).get("state")
    prepared = None
    if model_id and not no_prepare and not remote_only and created_state not in {"ready", "remote_only"}:
        prepared = client.prepare_library_model(str(model_id))
    return {
        "created": created,
        "prepare": prepared,
        "model_id": str(model_id) if model_id else None,
        "state": created_state,
    }


def summarize_native_api_check(res: dict[str, Any]) -> dict[str, Any]:
    mi = res.get("model_inspection") if isinstance(res.get("model_inspection"), dict) else {}
    non_ready = [
        summarize_inspect_dep(d)
        for d in (mi.get("dependencies") or [])
        if isinstance(d, dict)
        and d.get("required", True)
        and not d.get("disabled")
        and d.get("status") != "matched"
        and not (d.get("status") == "needs_confirmation" and d.get("match_kind") == "exact_filename")
    ]
    out: dict[str, Any] = {
        "ok": res.get("ok"),
        "valid_graph": res.get("valid_graph"),
        "node_count": res.get("node_count"),
        "warnings": res.get("warnings"),
        "compatibility_warnings": res.get("compatibility_warnings") or mi.get("compatibility_warnings") or [],
        "known_markers": res.get("known_markers"),
        "unknown_markers": res.get("unknown_markers"),
        "approved_check": res.get("approved_check"),
        "live_nodes": res.get("live_nodes"),
        "models_ready": mi.get("models_ready"),
        "models_ready_strict": mi.get("models_ready_strict"),
        "model_summary": mi.get("summary"),
        "non_ready_dependencies": non_ready,
    }
    return out


def summarize_native_api_template(
    res: dict[str, Any],
    *,
    saved_to: str | None = None,
    full: bool = False,
) -> dict[str, Any]:
    if full or not isinstance(res, dict):
        return {**res, **({"saved_to": saved_to} if saved_to else {})}
    out = summarize_native_api_check(res)
    if "template_bindings" in res:
        out["template_bindings"] = res["template_bindings"]
    if "placeholders" in res:
        out["placeholders"] = res["placeholders"]
    if saved_to:
        out["saved_to"] = saved_to
    elif "template" in res:
        out["template"] = res["template"]
    return out


def submit_image_reverse_job(
    client: StudioClient,
    *,
    file_path: str | None = None,
    asset_id: str | None = None,
    url: str | None = None,
    model_key: str | None = None,
    tag_model_key: str | None = None,
    provider: str = "hf_space",
    output_style: str = "danbooru_tags",
    target_mode: str | None = None,
    target_instance_id: str | None = None,
    gpu: str | None = None,
    account_id: str | None = None,
    account_selection_strategy: str | None = None,
    lifecycle: str = "smart",
    llm_provider_id: str | None = None,
    llm_preset_id: str | None = None,
    expected_provider_version: int | None = None,
    expected_target: str | None = None,
    expected_model: str | None = None,
    workflow_id: str | None = None,
    extra_instruction: str = "",
    wd14_general_threshold: float | None = None,
    wd14_character_threshold: float | None = None,
    wd14_general_mcut: bool | None = None,
    wd14_character_mcut: bool | None = None,
    wd14_keep_rating: bool | None = None,
    wd14_replace_underscores: bool | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    sources = sum(bool(x) for x in (file_path, asset_id, url))
    if sources != 1:
        raise StudioClientError("图片反推需提供 file_path、asset_id 或 url（三选一）", code="CLI_INPUT")
    if file_path:
        staged = client.reverse_stage_file(file_path)
    elif asset_id:
        staged = client.reverse_stage_asset(asset_id)
    else:
        staged = client.reverse_stage_url(str(url))

    stage_id = staged.get("staged_image_id") or staged.get("id")
    if not stage_id:
        raise StudioClientError("图片暂存未返回 staged_image_id", detail=staged)

    resolved_model_key = (model_key or "").strip() or (
        "llm-api-vision" if provider == "llm_api" else "wd14-eva02-large-v3"
    )
    resolved_target_mode = target_mode
    if not resolved_target_mode:
        if provider == "hf_space":
            resolved_target_mode = "hf_space"
        elif provider == "llm_api":
            resolved_target_mode = "llm_api"
        elif target_instance_id:
            resolved_target_mode = "reuse_instance"
        else:
            resolved_target_mode = "create_new"

    payload: dict[str, Any] = {
        "staged_image_id": str(stage_id),
        "model_key": resolved_model_key,
        "provider": provider,
        "target_mode": resolved_target_mode,
        "output_style": output_style,
        "lifecycle": lifecycle,
        "extra_instruction": extra_instruction,
    }
    if tag_model_key:
        payload["tag_model_key"] = tag_model_key
    if target_instance_id:
        payload["target_instance_id"] = target_instance_id
    if account_id:
        payload["account_id"] = account_id
    if account_selection_strategy:
        payload["account_selection_strategy"] = account_selection_strategy
    if llm_provider_id:
        payload["llm_provider_id"] = llm_provider_id
    if llm_preset_id:
        payload["llm_preset_id"] = llm_preset_id
    if expected_provider_version is not None:
        payload["expected_provider_version"] = int(expected_provider_version)
    if expected_target:
        payload["expected_target"] = expected_target
    if expected_model:
        payload["expected_model"] = expected_model
    if workflow_id:
        payload["workflow_id"] = workflow_id
    if resolved_target_mode == "create_new":
        payload["compute_spec"] = gpu_spec(gpu or ("NONE" if provider == "mock" else "T4"))
    elif gpu:
        payload["compute_spec"] = gpu_spec(gpu)

    optional_wd14 = {
        "wd14_general_threshold": wd14_general_threshold,
        "wd14_character_threshold": wd14_character_threshold,
        "wd14_general_mcut": wd14_general_mcut,
        "wd14_character_mcut": wd14_character_mcut,
        "wd14_keep_rating": wd14_keep_rating,
        "wd14_replace_underscores": wd14_replace_underscores,
    }
    for k, v in optional_wd14.items():
        if v is not None:
            payload[k] = v

    job = client.reverse_submit(payload, idempotency_key=idempotency_key)
    staged_summary = {k: v for k, v in staged.items() if k != "thumbnail"} if isinstance(staged, dict) else staged
    return {"staged": staged_summary, "job": job}
