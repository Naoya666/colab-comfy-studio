"""Shared agent service facade for Colab GPU Studio CLI (`ccs`) and MCP server (`ccs-mcp`).

Centralizes connection config, compact summarization, secret redaction, model dedupe,
multimodal thumbnail generation, and multi-step orchestration so CLI and MCP stay in sync.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from pathlib import Path
from typing import Any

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


def summarize_workflow_row(row: dict[str, Any]) -> dict[str, Any]:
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
        "parameter_keys": extract_param_keys(manifest),
        "updated_at": row.get("updated_at"),
    }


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
        summary["allocation_retry"] = row["allocation_retry"]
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


def summarize_inspect_dep(dep: dict[str, Any]) -> dict[str, Any]:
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


def _fuzzy_stem(name: str) -> list[str]:
    stem = Path(name).stem.lower()
    return [
        t
        for t in _STEM_CLEAN_RE.split(stem)
        if len(t) >= 2 and t not in {"fp8", "fp16", "bf16", "safetensors", "ckpt", "pt", "gguf", "comfy", "v1", "v2"}
    ]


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
    full: bool = False,
) -> dict[str, Any]:
    rows = client.list_workflows(model_id=model_id)
    if state:
        rows = [r for r in rows if isinstance(r, dict) and r.get("state") == state]
    if active_only:
        rows = [r for r in rows if isinstance(r, dict) and r.get("active")]
    if not full:
        rows = [summarize_workflow_row(r) for r in rows if isinstance(r, dict)]
    return {"workflows": rows}


def list_models_data(
    client: StudioClient,
    *,
    model_type: str | None = None,
    query: str | None = None,
    state: str | None = None,
    architecture: str | None = None,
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
    items = data.get("items") if isinstance(data.get("items"), list) else []
    if summary:
        out: dict[str, Any] = {}
        if "statistics" in data:
            out["statistics"] = data["statistics"]
        out["matched_count"] = len(items)
        out["items"] = [summarize_model_library_item(m) for m in items if isinstance(m, dict)]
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


def inspect_models_with_dedupe(
    client: StudioClient,
    source: str | dict[str, Any],
    *,
    summary: bool = False,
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
        near = find_near_duplicates(dep, lib_items)
        enriched = {**dep, "near_duplicates": near}
        if near:
            suspected_duplicates.append(enriched)
        if dep.get("source_hint"):
            missing_with_hint.append(enriched)
        else:
            missing_no_source.append(enriched)
    dedupe_report = {
        "ready_exact": [summarize_inspect_dep(d) for d in exact_ready] if summary else exact_ready,
        "suspected_duplicates": (
            [summarize_inspect_dep(d) for d in suspected_duplicates] if summary else suspected_duplicates
        ),
        "missing_with_hint": [summarize_inspect_dep(d) for d in missing_with_hint] if summary else missing_with_hint,
        "missing_no_source": [summarize_inspect_dep(d) for d in missing_no_source] if summary else missing_no_source,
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


def export_creation_api_template(
    client: StudioClient,
    workflow: str,
    *,
    out_path: str | Path | None = None,
    key_id: str | None = None,
    weak: bool = False,
    prompt_prefix: str = "",
    include_prompt: bool = True,
    include_negative: bool = True,
    include_width: bool = True,
    include_height: bool = True,
    include_seed: bool = True,
    width: int | None = None,
    height: int | None = None,
    seed: int = DEFAULT_LARGE_SEED,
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
    check_res = client.creation_api_check(sample_graph, key_id=effective_key_id)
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
    seed: int | None = None,
    params: dict[str, Any] | None = None,
    refs: dict[str, str] | list[tuple[str, str]] | None = None,
    ref_asset_ids: dict[str, str] | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    wf = resolve_workflow_row(client, workflow, version=version)
    resolved_project = client.ensure_project(project_id)
    merged_params = dict(params or {})
    prompt_key, negative_key, seed_key = resolve_workflow_param_names(wf)
    if prompt is not None:
        merged_params[prompt_key] = prompt
    if negative is not None:
        merged_params[negative_key] = negative
    if seed is not None:
        merged_params[seed_key] = seed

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
