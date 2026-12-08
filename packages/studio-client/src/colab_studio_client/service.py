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
from pathlib import Path
from typing import Any

from .canvas import api_graph_to_canvas  # noqa: F401
from .client import (
    DEFAULT_LARGE_SEED,
    StudioClient,
    StudioClientError,
    load_json_file,
    parse_workflow_ref,
    substitute_st_placeholders,
)

CONFIG_PATH = Path.home() / ".config" / "colab-comfy-studio" / "cli.json"
ACTIVE_JOB_STATES = frozenset({"queued", "validating", "waiting_for_capacity", "allocating", "running"})
ACTIVE_MODEL_STATES = frozenset({"pending", "resolving", "downloading", "verifying", "uploading"})

_STEM_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_PROMPT_KEY_RE = re.compile(r"(?:^|_)(?:prompt|caption)(?:$|_)", re.IGNORECASE)
_NEGATIVE_KEY_RE = re.compile(r"neg", re.IGNORECASE)
_NATIVE_STATUS_BULKY_KEYS = frozenset(
    {"events", "timeouts", "model_storage_defaults", "native_ssh_account_eligibility", "timing_details"}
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


def coerce_int_seed(value: int | str | None, *, field_name: str = "seed") -> int | None:
    """Losslessly parse an int or decimal-string seed (prevents JS/JSON float rounding on 53-bit seeds)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise StudioClientError(f"{field_name} 必须为整数或纯数字字符串", code="CLI_INPUT")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if _PURE_INT_RE.fullmatch(cleaned):
            return int(cleaned)
    raise StudioClientError(f"{field_name} 必须为整数或纯数字字符串（收到 {value!r}）", code="CLI_INPUT")


def coerce_workflow_params(
    workflow_row: dict[str, Any] | None,
    params: dict[str, Any] | None,
) -> dict[str, Any]:
    """Losslessly convert pure-integer strings inside params for integer/seed workflow parameters."""
    if not params:
        return {}
    manifest = workflow_row.get("manifest") if isinstance(workflow_row, dict) else None
    param_defs = manifest.get("parameters") if isinstance(manifest, dict) else None
    int_keys: set[str] = set()
    if isinstance(param_defs, dict):
        for name, spec in param_defs.items():
            if isinstance(spec, dict) and str(spec.get("type") or "").strip().lower() == "integer":
                int_keys.add(str(name))
    out: dict[str, Any] = {}
    for k, v in params.items():
        key_str = str(k)
        key_lower = key_str.lower()
        is_int_target = (
            key_str in int_keys
            or key_lower in {"seed", "noise_seed"}
            or key_lower.endswith("_seed")
        )
        if is_int_target and isinstance(v, str):
            cleaned = v.strip()
            if _PURE_INT_RE.fullmatch(cleaned):
                out[k] = int(cleaned)
                continue
        out[k] = v
    return out


def build_transfer_payload(
    target_pool: str,
    *,
    confirmed: bool = True,
    retain_idle_minutes: int | None = None,
    creation_options: dict[str, Any] | None = None,
    native_options: dict[str, Any] | None = None,
    model_storage_mode: str | None = None,
    cache_gb: int | None = None,
    cache_max_age_minutes: int | None = None,
    max_runtime_minutes: int | None = None,
    plugin_generation: str | None = None,
    expected_version: int | None = None,
) -> dict[str, Any]:
    """Build a normalized payload for POST /api/gpu/instances/{id}/transfer."""
    payload: dict[str, Any] = {
        "target_pool": target_pool,
        "confirmed": confirmed,
    }
    if expected_version is not None:
        payload["expected_version"] = int(expected_version)
    if target_pool == "creation":
        opts = dict(creation_options or {})
        if retain_idle_minutes is not None:
            opts["retain_idle_minutes"] = int(retain_idle_minutes)
        if opts:
            payload["creation_options"] = opts
    elif target_pool == "native":
        opts = dict(native_options or {})
        if retain_idle_minutes is not None:
            opts["retain_idle_minutes"] = int(retain_idle_minutes)
        if model_storage_mode is not None:
            opts["model_storage_mode"] = model_storage_mode
        if cache_gb is not None:
            opts["cache_gb"] = int(cache_gb)
        if cache_max_age_minutes is not None:
            opts["cache_max_age_minutes"] = int(cache_max_age_minutes)
        if max_runtime_minutes is not None:
            opts["max_runtime_minutes"] = int(max_runtime_minutes)
        if plugin_generation is not None:
            opts["plugin_generation"] = plugin_generation
        if opts:
            payload["native_options"] = opts
    return payload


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


def extract_param_keys(manifest: dict[str, Any]) -> list[str]:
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


def resolve_workflow_param_names(row: dict[str, Any]) -> tuple[str, str, str]:
    """Return (prompt_key, negative_key, seed_key) for a workflow row."""
    manifest = row.get("manifest") if isinstance(row.get("manifest"), dict) else {}
    keys = extract_param_keys(manifest)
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


def _summarize_dependency_scan(scan: Any) -> dict[str, int] | None:
    if not isinstance(scan, list) or not scan:
        return None
    counts = {
        "total": 0,
        "matched": 0,
        "needs_confirmation": 0,
        "unresolved": 0,
        "manual_review": 0,
        "other": 0,
    }
    for dep in scan:
        if not isinstance(dep, dict):
            continue
        counts["total"] += 1
        st = str(dep.get("status") or "")
        if st in counts:
            counts[st] += 1
        else:
            counts["other"] += 1
    if counts["other"] == 0:
        counts.pop("other")
    return counts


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
    """Compact allocation_retry for default job status/list views (full history kept in full=True)."""
    if full or not isinstance(raw, dict):
        return raw
    out: dict[str, Any] = {}
    for k in (
        "enabled",
        "active",
        "phase",
        "attempt",
        "retries_used",
        "max_retries",
        "max_allocation_attempts",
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


def summarize_workflow_models(row: dict[str, Any]) -> dict[str, list[str]] | None:
    """Extract ultra-lightweight base model + active LoRA basenames for a Creation Mode workflow."""
    if not isinstance(row, dict):
        return None
    fp = extract_workflow_fingerprint_local(row)
    base_models = [*fp.get("checkpoints", []), *fp.get("diffusion_models", [])]
    active_loras = [str(item["name"]) for item in fp.get("active_loras", []) if isinstance(item, dict) and item.get("name")]
    if not base_models and not active_loras:
        manifest = row.get("manifest") if isinstance(row.get("manifest"), dict) else {}
        deps_obj = manifest.get("dependencies") if isinstance(manifest.get("dependencies"), dict) else {}
        weights = manifest.get("weight_files") or deps_obj.get("weight_files") or []
        if isinstance(weights, list):
            for w in weights:
                if not isinstance(w, dict):
                    continue
                target = str(w.get("target") or "").replace("\\", "/")
                if not target:
                    continue
                bn = Path(target).name
                low = target.lower()
                if low.startswith(("checkpoints/", "diffusion_models/", "unet/")):
                    if bn not in base_models:
                        base_models.append(bn)
                elif low.startswith("loras/"):
                    if bn not in active_loras:
                        active_loras.append(bn)
    out: dict[str, list[str]] = {}
    if base_models:
        out["base_models"] = base_models
    if active_loras:
        out["active_loras"] = active_loras
    return out or None


def summarize_workflow_list_item(row: dict[str, Any], *, include_models: bool = True) -> dict[str, Any]:
    """Ultra-slim projection for `workflow_list` so large catalogs stay compact."""
    manifest = row.get("manifest") if isinstance(row.get("manifest"), dict) else {}
    out: dict[str, Any] = {
        "id": row.get("id"),
        "workflow_key": row.get("workflow_key"),
        "workflow_version": row.get("workflow_version"),
        "title": manifest.get("title") or row.get("title"),
        "model_id": row.get("model_id"),
        "state": row.get("state"),
        "active": bool(row.get("active")),
    }
    accel = _compact_spec_label(manifest.get("compute_spec"))
    if accel:
        out["accelerator"] = accel
    modality = manifest.get("modality") or row.get("modality")
    if modality and modality != "image":
        out["modality"] = modality
    if include_models:
        models_summary = summarize_workflow_models(row)
        if models_summary:
            out["models_summary"] = models_summary
    return out


def summarize_workflow_row(row: dict[str, Any]) -> dict[str, Any]:
    manifest = row.get("manifest") if isinstance(row.get("manifest"), dict) else {}
    out: dict[str, Any] = {
        "id": row.get("id"),
        "workflow_key": row.get("workflow_key"),
        "workflow_version": row.get("workflow_version"),
        "model_id": row.get("model_id"),
        "title": manifest.get("title") or row.get("title"),
        "modality": manifest.get("modality") or row.get("modality"),
        "state": row.get("state"),
        "active": bool(row.get("active")),
        "review_approved": bool(row.get("review_approved")),
        "smoke_test_passed": bool(row.get("smoke_test_passed")),
        "smoke_test_kind": row.get("smoke_test_kind"),
        "compute_spec": manifest.get("compute_spec"),
        "parameter_keys": extract_param_keys(manifest),
        "updated_at": row.get("updated_at"),
    }
    if row.get("smoke_job_id"):
        out["smoke_job_id"] = row.get("smoke_job_id")
    if row.get("sha256"):
        out["sha256"] = row.get("sha256")
    dep_summary = _summarize_dependency_scan(row.get("model_dependency_scan"))
    if dep_summary is not None:
        out["dependency_summary"] = dep_summary
    if row.get("model_auto_registered") is not None:
        out["model_auto_registered"] = bool(row.get("model_auto_registered"))
    if row.get("import_weight_summary") is not None:
        out["import_weight_summary"] = row.get("import_weight_summary")
    return out


def summarize_registered_model_row(row: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "id",
        "model_id",
        "display_name",
        "enabled",
        "review_approved",
        "license_accepted",
        "license_status",
        "source_kind",
        "modality",
        "updated_at",
    )
    return {k: row[k] for k in keep if k in row}


def summarize_workflow_upsert(result: dict[str, Any], *, full: bool = False) -> dict[str, Any]:
    if full or not isinstance(result, dict):
        return result
    wf = result.get("workflow")
    val = result.get("validation")
    return {
        "action": result.get("action"),
        "workflow": summarize_workflow_row(wf) if isinstance(wf, dict) else wf,
        "validation": summarize_workflow_row(val) if isinstance(val, dict) else val,
        "validation_error": result.get("validation_error"),
    }


def summarize_workflow_review(
    model_review: Any,
    workflow_review: Any,
    *,
    full: bool = False,
) -> dict[str, Any]:
    if full:
        return {"model_review": model_review, "workflow_review": workflow_review}
    return {
        "model_review": summarize_registered_model_row(model_review) if isinstance(model_review, dict) else model_review,
        "workflow_review": summarize_workflow_row(workflow_review) if isinstance(workflow_review, dict) else workflow_review,
    }


def summarize_workflow_publish(
    accepted_smoke: Any,
    published: Any,
    *,
    full: bool = False,
) -> dict[str, Any]:
    if full:
        return {"accepted_smoke": accepted_smoke, "published": published}
    return {
        "accepted_smoke": summarize_workflow_row(accepted_smoke) if isinstance(accepted_smoke, dict) else accepted_smoke,
        "published": summarize_workflow_row(published) if isinstance(published, dict) else published,
    }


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


def summarize_creation_api_status(
    data: Any,
    *,
    show_secrets: bool = False,
    full: bool = False,
) -> Any:
    base = data if show_secrets else redact_api_access(data)
    if full or not isinstance(base, dict):
        return base
    out: dict[str, Any] = {}
    for k in ("url", "path_code", "urls", "secrets_redacted", "listener", "config", "default_project_id", "keys"):
        if k in base:
            out[k] = base[k]
    workflows = base.get("workflows")
    if isinstance(workflows, list):
        out["workflow_count"] = len(workflows)
        max_inline = 20
        out["workflows"] = [
            {
                fk: w[fk]
                for fk in ("id", "workflow_key", "workflow_version", "title", "model_id", "modality")
                if fk in w
            }
            if isinstance(w, dict)
            else w
            for w in workflows[:max_inline]
        ]
        if len(workflows) > max_inline:
            out["workflows_truncated"] = True
    warmups = base.get("warmups")
    if isinstance(warmups, list):
        active_warmups = [
            w
            for w in warmups
            if isinstance(w, dict)
            and (w.get("ready") or str(w.get("state") or "").lower() in ACTIVE_JOB_STATES)
        ]
        out["warmup_total_count"] = len(warmups)
        out["warmups"] = active_warmups
    pool_instances = base.get("pool_instances")
    if isinstance(pool_instances, list):
        active_pool = [
            inst
            for inst in pool_instances
            if isinstance(inst, dict) and not inst.get("runtime_deleted") and inst.get("state") != "deleted"
        ]
        out["pool_instance_total_count"] = len(pool_instances)
        out["pool_instances"] = active_pool
    return out


def summarize_creation_api_check(data: Any, *, full: bool = False) -> Any:
    if full or not isinstance(data, dict):
        return data
    if data.get("status") != "matched":
        return data
    diffs = data.get("differences")
    if not isinstance(diffs, list) or not diffs:
        return data
    out = {k: v for k, v in data.items() if k != "differences"}
    out["differences_collapsed"] = True
    out["unmatched_workflow_count"] = len(diffs)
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
        "filename",
        "mime",
        "mime_type",
        "size",
        "width",
        "height",
        "workflow_key",
        "workflow_version",
        "project_id",
        "source_job_id",
        "job_id",
        "created_at",
    )
    compact = [
        {k: row[k] for k in compact_keys if k in row and row[k] is not None}
        if isinstance(row, dict)
        else row
        for row in sliced
    ]
    return {"total": total, "returned": len(compact), "items": compact}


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


def _fingerprint_from_creation_row(row: dict[str, Any]) -> dict[str, Any]:
    fp = extract_workflow_fingerprint_local(row)
    if fp.get("digest"):
        return fp
    # Fallback to manifest.dependencies.weight_files when api_graph is absent.
    manifest = row.get("manifest") if isinstance(row.get("manifest"), dict) else {}
    deps_obj = manifest.get("dependencies") if isinstance(manifest.get("dependencies"), dict) else {}
    weights = manifest.get("weight_files") or deps_obj.get("weight_files") or []
    if not isinstance(weights, list) or not weights:
        return fp
    ckpts: set[str] = set()
    unets: set[str] = set()
    clips: set[str] = set()
    vaes: set[str] = set()
    loras: dict[str, dict[str, Any]] = {}
    for w in weights:
        if not isinstance(w, dict):
            continue
        target = str(w.get("target") or "").replace("\\", "/").strip("/")
        if not target:
            continue
        bn = Path(target).name
        low = target.lower()
        if low.startswith("checkpoints/"):
            ckpts.add(bn)
        elif low.startswith(("diffusion_models/", "unet/")):
            unets.add(bn)
        elif low.startswith(("text_encoders/", "clip/")):
            clips.add(bn)
        elif low.startswith("vae/"):
            vaes.add(bn)
        elif low.startswith("loras/"):
            loras.setdefault(bn.lower(), {"name": bn})
    sorted_ckpts = sorted(ckpts, key=str.lower)
    sorted_unets = sorted(unets, key=str.lower)
    sorted_clips = sorted(clips, key=str.lower)
    sorted_vaes = sorted(vaes, key=str.lower)
    sorted_loras = [loras[k] for k in sorted(loras.keys())]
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
        "inactive_lora_count": 0,
        "samplers": [],
        "digest": digest,
    }


def list_native_workflow_fingerprints(
    client: StudioClient,
    *,
    refresh: bool = False,
    compare_path: str | None = None,
    compare_workflow: dict[str, Any] | None = None,
    include_creation: bool = True,
    creation_state: str | None = "published",
    query: str | None = None,
    limit: int | None = None,
    offset: int = 0,
    full: bool = False,
) -> dict[str, Any]:
    """List or cross-pool compare workflow recipe fingerprints (Native ComfyUI + Creation Mode)."""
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
        if fp is None and item.get("source") in {None, "comfy"} and item.get("path"):
            try:
                raw_bytes, _ = client.native_workflows_pull(str(item["path"]))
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

    creation_entries: list[dict[str, Any]] = []
    pools_checked: list[str] = ["native"]
    creation_warning: str | None = None
    has_compare = bool(compare_path or compare_workflow is not None)
    if include_creation and (has_compare or full):
        try:
            wf_rows = client.list_workflows()
            if isinstance(wf_rows, list):
                pools_checked.append("creation")
                state_filter = (creation_state or "").strip().lower()
                for row in wf_rows:
                    if not isinstance(row, dict):
                        continue
                    if state_filter and state_filter != "all" and str(row.get("state") or "").lower() != state_filter:
                        continue
                    manifest = row.get("manifest") if isinstance(row.get("manifest"), dict) else {}
                    fp = _fingerprint_from_creation_row(row)
                    creation_entries.append(
                        {
                            "pool": "creation",
                            "source": "creation",
                            "workflow_id": row.get("id"),
                            "workflow_key": row.get("workflow_key"),
                            "workflow_version": row.get("workflow_version"),
                            "title": manifest.get("title") or row.get("title"),
                            "model_id": row.get("model_id"),
                            "state": row.get("state"),
                            "active": bool(row.get("active")),
                            "fingerprint": fp,
                        }
                    )
        except Exception as exc:
            creation_warning = f"Creation Mode workflows unavailable for cross-pool compare: {exc}"

    out: dict[str, Any] = {
        "count": len(entries),
    }
    if "creation" in pools_checked:
        out["creation_count"] = len(creation_entries)
    if creation_warning:
        out["warnings"] = [creation_warning]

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
        if full and creation_entries:
            out["creation_workflows"] = creation_entries
    elif full:
        out["workflows"] = entries
        if creation_entries:
            out["creation_workflows"] = creation_entries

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

        def _entry_ref(entry: dict[str, Any]) -> dict[str, Any]:
            if entry.get("pool") == "creation":
                return {
                    "source": "creation",
                    "workflow_id": entry.get("workflow_id"),
                    "workflow_key": entry.get("workflow_key"),
                    "workflow_version": entry.get("workflow_version"),
                    "title": entry.get("title"),
                    "state": entry.get("state"),
                    "active": entry.get("active"),
                }
            return {
                "source": entry.get("source"),
                "path": entry.get("path"),
            }

        for entry in (*entries, *creation_entries):
            fp = entry.get("fingerprint")
            if not isinstance(fp, dict):
                continue
            if target_fp["digest"] and fp.get("digest") == target_fp["digest"]:
                exact_matches.append({**_entry_ref(entry), "digest": fp["digest"]})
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
                        **_entry_ref(entry),
                        "shared_base_models": shared_bases,
                        "shared_active_loras": shared_loras,
                        "digest": fp.get("digest"),
                    }
                )
        similar_matches.sort(
            key=lambda m: (len(m["shared_base_models"]) * 2 + len(m["shared_active_loras"]), m.get("source") == "creation"),
            reverse=True,
        )
        out["compare"] = {
            "target": target_label,
            "pools_checked": pools_checked,
            "fingerprint": target_fp,
            "exact_matches": exact_matches,
            "similar_matches": similar_matches,
        }
    return out


def summarize_account_row(row: dict[str, Any]) -> dict[str, Any]:
    active_cnt = int(row.get("active_instance_count") or 0)
    return {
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
        "drive_connected": bool(row.get("drive_connected")),
        "drive_account_id": row.get("drive_account_id"),
        "drive_account_alias": row.get("drive_account_alias"),
        "active_instance_count": active_cnt,
        "instance_count": int(row.get("instance_count") or 0),
        "idle": active_cnt == 0,
    }


def summarize_job_row(row: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "id": row.get("id"),
        "job_kind": row.get("job_kind"),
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
    return {k: v for k, v in summary.items() if k != "job_kind" or v is not None}


def summarize_native_status(raw: Any, *, include_events: bool = False, full: bool = False) -> Any:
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


def summarize_model_library_item(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row.get("id"),
        "filename": row.get("filename"),
        "model_type": row.get("model_type"),
        "state": row.get("state"),
        "size": row.get("size"),
        "architecture": row.get("architecture"),
        "source": row.get("source"),
    }


def summarize_model_wait_item(row: Any) -> Any:
    if not isinstance(row, dict):
        return row
    state = row.get("state")
    sha = row.get("sha256")
    integrity = row.get("integrity")
    if integrity is None:
        if state == "ready" and isinstance(sha, str) and sha.strip():
            integrity = "verified"
        elif state in {"failed", "cancelled"}:
            integrity = state
    err = row.get("error") or row.get("error_message") or row.get("last_error")
    out: dict[str, Any] = {
        "id": row.get("id"),
        "filename": row.get("filename"),
        "model_type": row.get("model_type"),
        "state": state,
        "size": row.get("size"),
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


def summarize_scaffold_report(report: Any, *, full: bool = False) -> Any:
    if full or not isinstance(report, dict):
        return report
    out: dict[str, Any] = {}
    for k in (
        "param_preset",
        "node_summary",
        "reviewed_custom_nodes",
        "dangerous_nodes",
        "unsupported_custom_nodes",
        "custom_nodes_pins",
        "object_info_source",
        "missing_object_info_classes",
        "compatibility_warnings",
        "resolved_weight_count",
        "filename_matched_models",
        "missing_models",
        "validation_ok",
        "validation_error",
        "ready_for_review",
        "blockers",
    ):
        if k in report:
            out[k] = report[k]
    mi = report.get("model_inspection")
    if isinstance(mi, dict):
        mi_summary: dict[str, Any] = {}
        for mk in ("models_ready", "models_ready_strict", "models_ready_by_filename", "summary"):
            if mk in mi:
                mi_summary[mk] = mi[mk]
        if mi_summary:
            out["model_inspection_summary"] = mi_summary
    return out


def summarize_inspect_dep(dep: dict[str, Any]) -> dict[str, Any]:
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
    return out


def _fuzzy_stem(name: str) -> list[str]:
    clean_name = Path(str(name).replace("\\", "/")).name
    stem = Path(clean_name).stem.lower()
    return [
        t
        for t in _STEM_CLEAN_RE.split(stem)
        if len(t) >= 2 and t not in {"fp8", "fp16", "bf16", "safetensors", "ckpt", "pt", "gguf", "comfy", "v1", "v2"}
    ]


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


def resolve_workflow_row(client: StudioClient, ident: str, version: str | None = None) -> dict[str, Any]:
    rows = client.list_workflows()
    exact_id = next((r for r in rows if r.get("id") == ident), None)
    if exact_id:
        if version is not None and str(exact_id.get("workflow_version")) != str(version):
            raise StudioClientError(
                f"找不到工作流 {ident} 的指定版本：{version}",
                code="WORKFLOW_NOT_FOUND",
            )
        return exact_id
    by_key = [r for r in rows if r.get("workflow_key") == ident]
    if version is not None:
        by_ver = [r for r in by_key if str(r.get("workflow_version")) == str(version)]
        if by_ver:
            return by_ver[0]
        raise StudioClientError(
            f"找不到工作流 {ident} 的指定版本：{version}",
            code="WORKFLOW_NOT_FOUND",
        )
    published_active = [r for r in by_key if r.get("state") == "published" and r.get("active")]
    if published_active:
        return published_active[0]
    published = [r for r in by_key if r.get("state") == "published"]
    if published:
        return published[0]
    if by_key:
        return by_key[0]
    raise StudioClientError(f"找不到工作流：{ident}", code="WORKFLOW_NOT_FOUND")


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


def list_workflows_data(
    client: StudioClient,
    *,
    model_id: str | None = None,
    state: str | None = None,
    active_only: bool = False,
    query: str | None = None,
    limit: int | None = None,
    offset: int = 0,
    include_models: bool = True,
    full: bool = False,
) -> dict[str, Any]:
    rows = client.list_workflows(model_id=model_id)
    rows = [r for r in rows if isinstance(r, dict)]
    if state:
        rows = [r for r in rows if r.get("state") == state]
    if active_only:
        rows = [r for r in rows if r.get("active")]
    q = (query or "").strip().lower()
    if q:
        def _matches_wf(r: dict[str, Any]) -> bool:
            manifest = r.get("manifest") if isinstance(r.get("manifest"), dict) else {}
            haystack = " ".join(
                str(x or "")
                for x in (
                    r.get("id"),
                    r.get("workflow_key"),
                    r.get("model_id"),
                    manifest.get("title"),
                    r.get("title"),
                )
            ).lower()
            if q in haystack:
                return True
            ms = summarize_workflow_models(r) or {}
            for names in ms.values():
                if any(q in str(n).lower() for n in names):
                    return True
            return False

        rows = [r for r in rows if _matches_wf(r)]

    total = len(rows)
    start = max(0, int(offset or 0))
    if limit is not None and limit > 0:
        sliced = rows[start : start + int(limit)]
        has_more = (start + len(sliced)) < total
    else:
        sliced = rows[start:]
        has_more = False

    projected = (
        sliced
        if full
        else [summarize_workflow_list_item(r, include_models=include_models) for r in sliced]
    )
    out: dict[str, Any] = {
        "total": total,
        "returned": len(projected),
        "offset": start,
        **({"limit": int(limit)} if limit is not None and limit > 0 else {}),
        "has_more": has_more,
        **({"next_offset": start + len(projected)} if has_more else {}),
        "workflows": projected,
    }
    return out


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
    if summary:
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
        out["items"] = [summarize_model_library_item(m) for m in sliced]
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
                    "size": by_id[cid].get("size"),
                }
                for cid in dep["candidates"]
                if cid in by_id and by_id[cid].get("state") == "ready"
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
            [summarize_inspect_dep(d) for d in suspected_duplicates] if summary else suspected_duplicates
        ),
        "missing_with_hint": [summarize_inspect_dep(d) for d in missing_with_hint] if summary else missing_with_hint,
        "missing_no_source": [summarize_inspect_dep(d) for d in missing_no_source] if summary else missing_no_source,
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


def export_creation_api_template(
    client: StudioClient,
    workflow: str,
    *,
    out_path: str | Path | None = None,
    key_id: str | None = None,
    weak: bool = False,
    prompt_prefix: str = "",
    prompt_nl_position: str = "before",
    negative_prefix: str = "",
    keep_negative_base: bool = False,
    include_prompt: bool = True,
    include_negative: bool = True,
    include_width: bool = True,
    include_height: bool = True,
    include_seed: bool = True,
    width: int | None = None,
    height: int | None = None,
    seed: int = DEFAULT_LARGE_SEED,
    full: bool = False,
) -> dict[str, Any]:
    wf = resolve_workflow_row(client, workflow)
    tpl = client.creation_api_template(
        wf["id"],
        include_prompt=include_prompt,
        include_negative=include_negative,
        include_width=include_width,
        include_height=include_height,
        include_seed=include_seed,
        prompt_prefix=prompt_prefix,
        prompt_nl_position=prompt_nl_position,
        negative_prefix=negative_prefix,
        keep_negative_base=keep_negative_base,
    )
    api_template = tpl["api_template"]
    placeholders = tpl.get("placeholders") if isinstance(tpl.get("placeholders"), dict) else {}
    saved_to = None
    if out_path:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(api_template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        saved_to = str(dest.resolve())
    orig_w = (placeholders.get("%width%") or {}).get("original")
    orig_h = (placeholders.get("%height%") or {}).get("original")
    sample_w = width if width is not None else (orig_w if isinstance(orig_w, int) and not isinstance(orig_w, bool) else 1024)
    sample_h = height if height is not None else (orig_h if isinstance(orig_h, int) and not isinstance(orig_h, bool) else 1024)
    sample_graph = substitute_st_placeholders(
        api_template,
        prompt="sample verification prompt",
        negative="",
        seed=seed,
        width=sample_w,
        height=sample_h,
    )
    effective_key_id = "__weak_default__" if weak else key_id
    check_res = summarize_creation_api_check(
        client.creation_api_check(sample_graph, key_id=effective_key_id),
        full=full,
    )
    return {
        "workflow": tpl["workflow"],
        "placeholders": placeholders,
        "json_params": tpl.get("json_params") or [],
        "saved_to": saved_to,
        "api_template": None if saved_to else api_template,
        "check": check_res,
    }


def submit_generation_job(
    client: StudioClient,
    workflow: str,
    *,
    version: str | None = None,
    project_id: str | None = None,
    provider: str = "colab",
    gpu: str | None = None,
    lifecycle: str | None = None,
    account_id: str | None = None,
    instance_id: str | None = None,
    prompt: str | None = None,
    negative: str | None = None,
    seed: int | str | None = None,
    params: dict[str, Any] | None = None,
    refs: dict[str, str] | list[tuple[str, str]] | None = None,
    ref_asset_ids: dict[str, str] | None = None,
    max_attempts: int | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    wf = resolve_workflow_row(client, workflow, version=version)
    resolved_project = client.ensure_project(project_id)
    merged_params = coerce_workflow_params(wf, params)
    prompt_key, negative_key, seed_key = resolve_workflow_param_names(wf)
    if prompt is not None:
        merged_params[prompt_key] = prompt
    if negative is not None:
        merged_params[negative_key] = negative
    if seed is not None:
        merged_params[seed_key] = coerce_int_seed(seed, field_name="seed")

    asset_ids: list[str] = []
    ref_pairs = list(refs.items()) if isinstance(refs, dict) else list(refs or [])
    for param_key, file_path in ref_pairs:
        uploaded = client.upload_asset(resolved_project, file_path)
        aid = uploaded["id"]
        merged_params[param_key] = aid
        asset_ids.append(aid)
    for param_key, aid in (ref_asset_ids or {}).items():
        merged_params[param_key] = aid
        if aid not in asset_ids:
            asset_ids.append(aid)

    policy: dict[str, Any] = {"provider": provider}
    if gpu:
        policy["compute_spec"] = gpu_spec(gpu)
    if lifecycle:
        policy["lifecycle"] = lifecycle
    if account_id:
        policy["account_id"] = account_id
    if instance_id:
        policy["instance_id"] = instance_id
    if max_attempts is not None and provider == "colab":
        policy["max_allocation_attempts"] = int(max_attempts)

    payload: dict[str, Any] = {
        "project_id": resolved_project,
        "model_id": wf["model_id"],
        "workflow_key": wf["workflow_key"],
        "workflow_version": wf["workflow_version"],
        "params": merged_params,
        "asset_ids": asset_ids,
        "execution_policy": policy,
    }
    return client.submit_job(payload, idempotency_key=idempotency_key)


def submit_image_reverse_job(
    client: StudioClient,
    *,
    file_path: str | None = None,
    asset_id: str | None = None,
    url: str | None = None,
    project_id: str | None = None,
    model_key: str = "wd14-eva02-large-v3",
    tag_model_key: str | None = None,
    provider: str = "hf_space",
    output_style: str = "danbooru_tags",
    target_mode: str | None = None,
    target_instance_id: str | None = None,
    gpu: str | None = None,
    account_id: str | None = None,
    lifecycle: str = "smart",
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
    resolved_project = client.ensure_project(project_id)
    if file_path:
        staged = client.reverse_stage_file(file_path)
    elif asset_id:
        staged = client.reverse_stage_asset(asset_id)
    else:
        staged = client.reverse_stage_url(str(url))

    stage_id = staged.get("staged_image_id") or staged.get("id")
    if not stage_id:
        raise StudioClientError("图片暂存未返回 staged_image_id", detail=staged)

    resolved_target_mode = target_mode
    if not resolved_target_mode:
        if provider == "hf_space":
            resolved_target_mode = "hf_space"
        elif target_instance_id:
            resolved_target_mode = "reuse_instance"
        else:
            resolved_target_mode = "create_new"

    payload: dict[str, Any] = {
        "project_id": resolved_project,
        "staged_image_id": str(stage_id),
        "model_key": model_key,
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
    if workflow_id:
        payload["workflow_id"] = resolve_workflow_row(client, workflow_id)["id"]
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
