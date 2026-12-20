"""VPS-side metadata store for native ComfyUI workflow organization.

Stores per-workflow warmup visibility (hidden), primary architecture category,
favorite pinning, and last model-preparation timestamp in the VPS SQLite
settings table, isolated per (owner_id, drive_account_id).

Because this module never mutates Google Drive files, all reads and writes are
safe both while a native ComfyUI GPU runtime is online and while it is offline.
"""
from __future__ import annotations

import json
import logging
import posixpath
import re
import time
from typing import Any

from app.common import APIError

from . import native
from .node_persistence import digest

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
API_CACHE_SCHEMA_VERSION = 1
API_CACHE_KIND = "native_workflow_api_cache"
CAPTURED_API_SCHEMA_VERSION = 1
CAPTURED_API_KIND = "native_captured_canvas_api"
MAX_CATEGORIES = 64
MAX_CATEGORY_LEN = 48
MAX_DISPLAY_NAME_LEN = 120
MAX_DESCRIPTION_LEN = 600
MAX_LLM_NOTES_LEN = 4000
MAX_ASSET_ID_LEN = 207
MAX_ITEMS = 2000
MAX_CACHED_API_DOCS = 64
MAX_CAPTURED_API_DOCS = 32
MAX_CACHED_API_JSON_BYTES = 1024 * 1024
MAX_CACHED_API_TOTAL_BYTES = 12 * 1024 * 1024
MAX_CACHED_OBJECT_INFO_NODES = 400
MAX_CACHED_OBJECT_INFO_BYTES = 4 * 1024 * 1024
MAX_PRESETS_PER_WORKFLOW = 64
MAX_PRESET_NAME_LEN = 80
MAX_FIXED_PROMPT_TEXT_LEN = 6000
VALID_SOURCES = frozenset({"comfy", "warmup"})
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_MULTILINE_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ASSET_ID_RE = re.compile(r"^(?:native:[A-Za-z0-9_-]{1,200}|[A-Za-z0-9][A-Za-z0-9._-]{0,127})$")
_PRESET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{16,128}$")
_VALID_SEPARATORS = frozenset({"comma", "newline", "space"})
_VALID_POSITIONS = frozenset({"prefix", "suffix"})


def prefs_settings_key(owner_id: str, drive_account_id: str | None = None) -> str:
    """Return VPS settings record ID for native workflow preferences."""
    account = drive_account_id.strip() if isinstance(drive_account_id, str) and drive_account_id.strip() else None
    if not account:
        return "native-workflow-prefs-" + digest(owner_id)[:32]
    return "native-workflow-prefs-" + digest(f"{owner_id}:{account}")[:32]


def resolve_drive_account_id(
    repo,
    owner_id: str,
    *,
    lease: dict | None = None,
    account_id: str | None = None,
) -> str | None:
    """Resolve the Drive account scope matching native runtime / workspace manager."""
    if isinstance(account_id, str) and account_id.strip():
        return account_id.strip()
    active_lease = lease if lease is not None else native.active_lease(repo, owner_id)
    if active_lease:
        resolved = native.resolve_lease_drive_account_id(repo, owner_id, lease=active_lease)
        if resolved:
            return resolved
    try:
        from . import native_workspace

        preferred = native_workspace._preferred_native_drive_account(repo, owner_id)
        resolved, _ = native_workspace.resolve_owner_drive_account(
            repo, owner_id, preferred_account_id=preferred
        )
        return resolved
    except Exception:
        return None


def workflow_key(source: str, path: str) -> str:
    return f"{source}:{path}"


def validate_category_name(raw: Any) -> str:
    if not isinstance(raw, str):
        raise APIError("WORKFLOW_PREFS_INVALID", "架构分类名称必须为字符串", 422)
    cleaned = _CONTROL_CHARS_RE.sub("", raw).strip()
    if not cleaned:
        raise APIError("WORKFLOW_PREFS_INVALID", "架构分类名称不能为空", 422)
    if len(cleaned) > MAX_CATEGORY_LEN:
        raise APIError("WORKFLOW_PREFS_INVALID", f"架构分类名称不能超过 {MAX_CATEGORY_LEN} 个字符", 422)
    return cleaned


def validate_workflow_ref(source: Any, raw_path: Any) -> tuple[str, str]:
    if not isinstance(source, str) or source not in VALID_SOURCES:
        raise APIError("WORKFLOW_PREFS_INVALID", "工作流来源无效，仅支持 comfy 或 warmup", 422)
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise APIError("WORKFLOW_PREFS_INVALID", "工作流路径无效", 422)
    cleaned = raw_path.strip()
    if cleaned.startswith("/") or "\\" in cleaned or _CONTROL_CHARS_RE.search(cleaned):
        raise APIError("WORKFLOW_PREFS_INVALID", "工作流路径无效", 422)
    norm = posixpath.normpath(cleaned)
    parts = norm.split("/")
    if (
        norm in {".", ".."}
        or norm.startswith("../")
        or len(norm) > 255
        or any(not p or p in {".", ".."} or len(p) > 200 for p in parts)
    ):
        raise APIError("WORKFLOW_PREFS_INVALID", "工作流路径无效", 422)
    return source, norm


def _clean_optional_text(raw: Any, *, field: str, max_len: int, multiline: bool = False) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise APIError("WORKFLOW_PREFS_INVALID", f"{field} 必须为字符串", 422)
    pattern = _MULTILINE_CONTROL_RE if multiline else _CONTROL_CHARS_RE
    cleaned = pattern.sub("", raw).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        raise APIError("WORKFLOW_PREFS_INVALID", f"{field} 不能超过 {max_len} 个字符", 422)
    return cleaned


def _clean_cover_asset_id(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise APIError("WORKFLOW_PREFS_INVALID", "cover_asset_id 必须为字符串", 422)
    cleaned = raw.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_ASSET_ID_LEN or not _ASSET_ID_RE.fullmatch(cleaned):
        raise APIError("WORKFLOW_PREFS_INVALID", "cover_asset_id 格式无效", 422)
    return cleaned


def _clean_form_fields(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > 32:
        raise APIError("WORKFLOW_PREFS_INVALID", "form_fields 必须为至多 32 项的数组", 422)
    cleaned: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise APIError("WORKFLOW_PREFS_INVALID", "form_fields 中的每一项必须为对象", 422)
        node_id = _CONTROL_CHARS_RE.sub("", str(entry.get("node_id") or "")).strip()[:64]
        input_name = _CONTROL_CHARS_RE.sub("", str(entry.get("input_name") or "")).strip()[:120]
        if not node_id or not input_name:
            raise APIError("WORKFLOW_PREFS_INVALID", "form_fields 需要有效的 node_id 和 input_name", 422)
        pair = (node_id, input_name)
        if pair in seen:
            continue
        seen.add(pair)
        label_raw = entry.get("label")
        label = _CONTROL_CHARS_RE.sub("", label_raw).strip()[:80] if isinstance(label_raw, str) else ""
        kind_raw = entry.get("kind")
        kind = str(kind_raw).strip() if isinstance(kind_raw, str) and kind_raw.strip() in {"text", "textarea", "int", "float", "bool", "seed", "select", "image"} else ""
        item: dict[str, Any] = {"node_id": node_id, "input_name": input_name}
        if label:
            item["label"] = label
        if kind:
            item["kind"] = kind
        cleaned.append(item)
    return cleaned


def _normalize_form_fields_lenient(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for entry in raw[:32]:
        if not isinstance(entry, dict):
            continue
        node_id = _CONTROL_CHARS_RE.sub("", str(entry.get("node_id") or "")).strip()[:64]
        input_name = _CONTROL_CHARS_RE.sub("", str(entry.get("input_name") or "")).strip()[:120]
        if not node_id or not input_name or (node_id, input_name) in seen:
            continue
        seen.add((node_id, input_name))
        item: dict[str, Any] = {"node_id": node_id, "input_name": input_name}
        if isinstance(entry.get("label"), str) and entry["label"].strip():
            item["label"] = _CONTROL_CHARS_RE.sub("", entry["label"]).strip()[:80]
        if isinstance(entry.get("kind"), str) and entry["kind"].strip() in {"text", "textarea", "int", "float", "bool", "seed", "select", "image"}:
            item["kind"] = entry["kind"].strip()
        out.append(item)
    return out


def _normalize_fixed_slot_lenient(raw: Any) -> dict[str, Any]:
    slot = raw if isinstance(raw, dict) else {}
    enabled = bool(slot.get("enabled"))
    position = str(slot.get("position") or "prefix")
    if position not in _VALID_POSITIONS:
        position = "prefix"
    separator = str(slot.get("separator") or "comma")
    if separator not in _VALID_SEPARATORS:
        separator = "comma"
    text_raw = slot.get("text")
    text = _MULTILINE_CONTROL_RE.sub("", text_raw)[:MAX_FIXED_PROMPT_TEXT_LEN] if isinstance(text_raw, str) else ""
    prefix_raw = slot.get("prefix")
    prefix = _MULTILINE_CONTROL_RE.sub("", prefix_raw)[:MAX_FIXED_PROMPT_TEXT_LEN] if isinstance(prefix_raw, str) else ""
    suffix_raw = slot.get("suffix")
    suffix = _MULTILINE_CONTROL_RE.sub("", suffix_raw)[:MAX_FIXED_PROMPT_TEXT_LEN] if isinstance(suffix_raw, str) else ""
    out: dict[str, Any] = {
        "enabled": enabled,
        "text": text,
        "position": position,
        "separator": separator,
    }
    if prefix:
        out["prefix"] = prefix
    if suffix:
        out["suffix"] = suffix
    return out


def _normalize_fixed_prompts_lenient(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    pos = _normalize_fixed_slot_lenient(raw.get("positive"))
    neg = _normalize_fixed_slot_lenient(raw.get("negative"))
    has_any = (
        pos["enabled"]
        or bool(pos["text"].strip())
        or bool(pos.get("prefix", "").strip())
        or bool(pos.get("suffix", "").strip())
        or neg["enabled"]
        or bool(neg["text"].strip())
        or bool(neg.get("prefix", "").strip())
        or bool(neg.get("suffix", "").strip())
    )
    if not has_any:
        return None
    return {"positive": pos, "negative": neg}


def _clean_preset_values(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in list(raw.items())[:120]:
        if not isinstance(k, str) or not k.strip() or len(k) > 120:
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            if isinstance(v, str) and len(v) > 20000:
                v = v[:20000]
            out[k] = v
    return out


def _normalize_presets_lenient(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in raw[:MAX_PRESETS_PER_WORKFLOW]:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("id") or "").strip()
        if not pid or not _PRESET_ID_RE.fullmatch(pid) or pid in seen_ids:
            continue
        name_raw = row.get("name")
        name = _CONTROL_CHARS_RE.sub("", name_raw).strip()[:MAX_PRESET_NAME_LEN] if isinstance(name_raw, str) else ""
        if not name:
            continue
        seen_ids.add(pid)
        cover_raw = row.get("cover_asset_id")
        cover_id = cover_raw.strip() if isinstance(cover_raw, str) and _ASSET_ID_RE.fullmatch(cover_raw.strip()) else None
        ts_c = row.get("created_at")
        ts_u = row.get("updated_at")
        entry: dict[str, Any] = {
            "id": pid,
            "name": name,
            "starred": bool(row.get("starred")),
            "cover_asset_id": cover_id,
            "include_main_prompt": bool(row.get("include_main_prompt")),
            "values": _clean_preset_values(row.get("values")),
            "fixed_prompts": _normalize_fixed_prompts_lenient(row.get("fixed_prompts")),
            "created_at": round(float(ts_c), 3) if isinstance(ts_c, (int, float)) and not isinstance(ts_c, bool) else None,
            "updated_at": round(float(ts_u), 3) if isinstance(ts_u, (int, float)) and not isinstance(ts_u, bool) else None,
        }
        out.append(entry)
    return out


def _clean_bound_api_path(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise APIError("WORKFLOW_PREFS_INVALID", "bound_api_path 必须为字符串", 422)
    cleaned = raw.strip()
    if not cleaned:
        return None
    _, norm = validate_workflow_ref("warmup", cleaned)
    return norm


def _clean_bound_api_path_lenient(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        _, norm = validate_workflow_ref("warmup", raw)
        return norm
    except APIError:
        return None


def _clean_optional_timestamp(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return round(float(raw), 3)
    return None


def _clean_optional_digest(raw: Any) -> str | None:
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned and _HEX64_RE.fullmatch(cleaned):
            return cleaned
    return None


def _clean_preset_id(raw: Any) -> str | None:
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise APIError("WORKFLOW_PREFS_INVALID", "preset_id 必须为字符串", 422)
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    if len(cleaned) > 80 or not re.fullmatch(r"[a-z0-9._-]+", cleaned):
        raise APIError("WORKFLOW_PREFS_INVALID", "preset_id 格式无效", 422)
    return cleaned


def _clean_preset_id_lenient(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if not cleaned or len(cleaned) > 80 or not re.fullmatch(r"[a-z0-9._-]+", cleaned):
        return None
    return cleaned


def _empty_item() -> dict[str, Any]:
    return {
        "category": None,
        "hidden": False,
        "favorite": False,
        "last_prepared_at": None,
        "display_name": None,
        "description": None,
        "cover_asset_id": None,
        "llm_prompt_notes": None,
        "preset_id": None,
        "form_fields": [],
        "fixed_prompts": None,
        "presets": [],
        "bound_api_path": None,
        "bound_api_canvas_mtime": None,
        "bound_api_canvas_digest": None,
        "bound_api_updated_at": None,
    }


def _is_default_item(item: dict[str, Any]) -> bool:
    return (
        item.get("category") is None
        and not item.get("hidden")
        and not item.get("favorite")
        and item.get("last_prepared_at") is None
        and item.get("display_name") is None
        and item.get("description") is None
        and item.get("cover_asset_id") is None
        and item.get("llm_prompt_notes") is None
        and item.get("preset_id") is None
        and not item.get("form_fields")
        and item.get("fixed_prompts") is None
        and not item.get("presets")
        and item.get("bound_api_path") is None
    )


def _normalize_doc(raw: Any, drive_account_id: str | None) -> dict[str, Any]:
    doc = raw if isinstance(raw, dict) else {}
    categories: list[str] = []
    seen_lower: dict[str, str] = {}
    for entry in doc.get("categories") or []:
        if not isinstance(entry, str):
            continue
        cleaned = _CONTROL_CHARS_RE.sub("", entry).strip()
        if not cleaned or len(cleaned) > MAX_CATEGORY_LEN:
            continue
        low = cleaned.lower()
        if low in seen_lower:
            continue
        seen_lower[low] = cleaned
        categories.append(cleaned)
        if len(categories) >= MAX_CATEGORIES:
            break

    items: dict[str, dict[str, Any]] = {}
    raw_items = doc.get("items")
    if isinstance(raw_items, dict):
        for key, val in raw_items.items():
            if not isinstance(key, str) or ":" not in key or not isinstance(val, dict):
                continue
            src, path = key.split(":", 1)
            if src not in VALID_SOURCES or not path:
                continue
            cat_raw = val.get("category")
            cat: str | None = None
            if isinstance(cat_raw, str) and cat_raw.strip():
                matched = seen_lower.get(cat_raw.strip().lower())
                if matched is not None:
                    cat = matched
            hidden = bool(val.get("hidden"))
            favorite = bool(val.get("favorite"))
            ts_raw = val.get("last_prepared_at")
            last_prepared_at: float | None = None
            if isinstance(ts_raw, (int, float)) and not isinstance(ts_raw, bool) and ts_raw > 0:
                last_prepared_at = round(float(ts_raw), 3)
            display_name: str | None = None
            if isinstance(val.get("display_name"), str):
                dn = _CONTROL_CHARS_RE.sub("", val["display_name"]).strip()[:MAX_DISPLAY_NAME_LEN]
                display_name = dn or None
            description: str | None = None
            if isinstance(val.get("description"), str):
                desc = _MULTILINE_CONTROL_RE.sub("", val["description"]).strip()[:MAX_DESCRIPTION_LEN]
                description = desc or None
            cover_asset_id: str | None = None
            if isinstance(val.get("cover_asset_id"), str):
                cid = val["cover_asset_id"].strip()
                if cid and _ASSET_ID_RE.fullmatch(cid):
                    cover_asset_id = cid
            llm_prompt_notes: str | None = None
            if isinstance(val.get("llm_prompt_notes"), str):
                notes = _MULTILINE_CONTROL_RE.sub("", val["llm_prompt_notes"]).strip()[:MAX_LLM_NOTES_LEN]
                llm_prompt_notes = notes or None
            preset_id = _clean_preset_id_lenient(val.get("preset_id"))
            form_fields = _normalize_form_fields_lenient(val.get("form_fields"))
            fixed_prompts = _normalize_fixed_prompts_lenient(val.get("fixed_prompts"))
            presets = _normalize_presets_lenient(val.get("presets"))
            bound_api_path = _clean_bound_api_path_lenient(val.get("bound_api_path")) if src == "comfy" else None
            bound_api_canvas_mtime = _clean_optional_timestamp(val.get("bound_api_canvas_mtime")) if bound_api_path else None
            bound_api_canvas_digest = _clean_optional_digest(val.get("bound_api_canvas_digest")) if bound_api_path else None
            bound_api_updated_at = _clean_optional_timestamp(val.get("bound_api_updated_at")) if bound_api_path else None
            norm_item = {
                "category": cat,
                "hidden": hidden,
                "favorite": favorite,
                "last_prepared_at": last_prepared_at,
                "display_name": display_name,
                "description": description,
                "cover_asset_id": cover_asset_id,
                "llm_prompt_notes": llm_prompt_notes,
                "preset_id": preset_id,
                "form_fields": form_fields,
                "fixed_prompts": fixed_prompts,
                "presets": presets,
                "bound_api_path": bound_api_path,
                "bound_api_canvas_mtime": bound_api_canvas_mtime,
                "bound_api_canvas_digest": bound_api_canvas_digest,
                "bound_api_updated_at": bound_api_updated_at,
            }
            if not _is_default_item(norm_item):
                items[key] = norm_item
                if len(items) >= MAX_ITEMS:
                    break

    return {
        "schema": SCHEMA_VERSION,
        "drive_account_id": drive_account_id,
        "categories": categories,
        "items": items,
    }


def load_prefs(repo, owner_id: str, drive_account_id: str | None = None) -> dict[str, Any]:
    key = prefs_settings_key(owner_id, drive_account_id)
    saved = repo.store.get("settings", key, owner_id)
    if saved is None and drive_account_id is not None:
        # Backward fallback only if explicitly migrated or unset; isolated per account otherwise.
        saved = {}
    return _normalize_doc(saved, drive_account_id)


def _mutate_prefs(
    repo,
    owner_id: str,
    drive_account_id: str | None,
    mutator,
    *,
    timeout: float = 2.0,
) -> dict[str, Any]:
    key = prefs_settings_key(owner_id, drive_account_id)
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        with repo.store.dispatch_lock() as acquired:
            if acquired:
                existing = repo.store.get("settings", key, owner_id)
                doc = _normalize_doc(existing, drive_account_id)
                mutator(doc)
                normalized = _normalize_doc(doc, drive_account_id)
                normalized["updated_at"] = round(time.time(), 3)
                if existing is not None:
                    repo.store.update("settings", key, normalized, owner_id)
                else:
                    repo.store.create("settings", owner_id, normalized, record_id=key)
                return {
                    "schema": normalized["schema"],
                    "drive_account_id": normalized["drive_account_id"],
                    "categories": normalized["categories"],
                    "items": normalized["items"],
                }
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise APIError("SCHEDULER_BUSY", "服务短暂繁忙，无法保存工作流分类设置，请稍后重试", 503, True)
        time.sleep(min(0.02, remaining))


def _find_category(categories: list[str], name: str) -> str | None:
    low = name.lower()
    for cat in categories:
        if cat.lower() == low:
            return cat
    return None


def update_prefs(
    repo,
    owner_id: str,
    payload: dict[str, Any],
    *,
    drive_account_id: str | None = None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise APIError("WORKFLOW_PREFS_INVALID", "请求体格式无效", 422)
    allowed = {
        "account_id",
        "add_category",
        "rename_category",
        "delete_category",
        "reorder_categories",
        "items",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise APIError("WORKFLOW_PREFS_INVALID", "包含不支持的参数字段", 422)

    add_cat = validate_category_name(payload["add_category"]) if "add_category" in payload and payload["add_category"] is not None else None

    rename_pair: tuple[str, str] | None = None
    if "rename_category" in payload and payload["rename_category"] is not None:
        rc = payload["rename_category"]
        if not isinstance(rc, dict) or set(rc) != {"from", "to"}:
            raise APIError("WORKFLOW_PREFS_INVALID", "rename_category 需包含 from 和 to", 422)
        rename_pair = (validate_category_name(rc["from"]), validate_category_name(rc["to"]))

    del_cat = validate_category_name(payload["delete_category"]) if "delete_category" in payload and payload["delete_category"] is not None else None

    reorder_list: list[str] | None = None
    if "reorder_categories" in payload and payload["reorder_categories"] is not None:
        raw_order = payload["reorder_categories"]
        if not isinstance(raw_order, list):
            raise APIError("WORKFLOW_PREFS_INVALID", "reorder_categories 必须为数组", 422)
        reorder_list = [validate_category_name(x) for x in raw_order]

    parsed_items: list[dict[str, Any]] = []
    if "items" in payload and payload["items"] is not None:
        raw_items = payload["items"]
        if isinstance(raw_items, dict):
            # Also accept the {"comfy:<path>": {...}} dict shape returned by GET /workflow-prefs.
            converted_items: list[dict[str, Any]] = []
            for k, v in raw_items.items():
                if not isinstance(k, str) or ":" not in k or not isinstance(v, dict):
                    raise APIError("WORKFLOW_PREFS_INVALID", "items 字典格式需为 {'comfy:<path>': {...}}", 422)
                src_k, path_k = k.split(":", 1)
                converted_items.append({"source": src_k, "path": path_k, **v})
            raw_items = converted_items
        if not isinstance(raw_items, list) or len(raw_items) > 500:
            raise APIError("WORKFLOW_PREFS_INVALID", "items 必须为至多 500 项的数组", 422)
        for row in raw_items:
            if not isinstance(row, dict):
                raise APIError("WORKFLOW_PREFS_INVALID", "items 中的每一项必须为对象", 422)
            row_unknown = set(row) - {
                "source",
                "path",
                "category",
                "hidden",
                "favorite",
                "display_name",
                "description",
                "cover_asset_id",
                "llm_prompt_notes",
                "preset_id",
                "form_fields",
            }
            if row_unknown:
                raise APIError("WORKFLOW_PREFS_INVALID", "工作流更新项包含不支持的字段", 422)
            src, norm_path = validate_workflow_ref(row.get("source"), row.get("path"))
            entry: dict[str, Any] = {"key": workflow_key(src, norm_path)}
            if "category" in row:
                if row["category"] is None or (isinstance(row["category"], str) and not row["category"].strip()):
                    entry["category"] = None
                else:
                    entry["category"] = validate_category_name(row["category"])
            if "hidden" in row:
                if type(row["hidden"]) is not bool:
                    raise APIError("WORKFLOW_PREFS_INVALID", "hidden 必须为布尔值", 422)
                entry["hidden"] = row["hidden"]
            if "favorite" in row:
                if type(row["favorite"]) is not bool:
                    raise APIError("WORKFLOW_PREFS_INVALID", "favorite 必须为布尔值", 422)
                entry["favorite"] = row["favorite"]
            if "display_name" in row:
                entry["display_name"] = _clean_optional_text(
                    row["display_name"], field="display_name", max_len=MAX_DISPLAY_NAME_LEN
                )
            if "description" in row:
                entry["description"] = _clean_optional_text(
                    row["description"], field="description", max_len=MAX_DESCRIPTION_LEN, multiline=True
                )
            if "cover_asset_id" in row:
                entry["cover_asset_id"] = _clean_cover_asset_id(row["cover_asset_id"])
            if "llm_prompt_notes" in row:
                entry["llm_prompt_notes"] = _clean_optional_text(
                    row["llm_prompt_notes"], field="llm_prompt_notes", max_len=MAX_LLM_NOTES_LEN, multiline=True
                )
            if "preset_id" in row:
                entry["preset_id"] = _clean_preset_id(row["preset_id"])
            if "form_fields" in row:
                entry["form_fields"] = _clean_form_fields(row["form_fields"])
            parsed_items.append(entry)

    def _apply(doc: dict[str, Any]) -> None:
        cats: list[str] = doc["categories"]
        items: dict[str, dict[str, Any]] = doc["items"]

        if add_cat is not None:
            if _find_category(cats, add_cat) is None:
                if len(cats) >= MAX_CATEGORIES:
                    raise APIError("WORKFLOW_PREFS_LIMIT", f"最多支持 {MAX_CATEGORIES} 个架构分类", 422)
                cats.append(add_cat)

        if rename_pair is not None:
            old_name, new_name = rename_pair
            actual_old = _find_category(cats, old_name)
            if actual_old is None:
                raise APIError("WORKFLOW_CATEGORY_NOT_FOUND", f"找不到架构分类：{old_name}", 404)
            collision = _find_category(cats, new_name)
            if collision is not None and collision != actual_old:
                raise APIError("WORKFLOW_CATEGORY_EXISTS", f"架构分类已存在：{collision}", 409)
            idx = cats.index(actual_old)
            cats[idx] = new_name
            for item in items.values():
                if item.get("category") == actual_old:
                    item["category"] = new_name

        if del_cat is not None:
            actual_del = _find_category(cats, del_cat)
            if actual_del is not None:
                cats.remove(actual_del)
                for key in list(items):
                    if items[key].get("category") == actual_del:
                        items[key]["category"] = None
                        if _is_default_item(items[key]):
                            items.pop(key, None)

        if reorder_list is not None:
            if len(reorder_list) != len(cats):
                raise APIError("WORKFLOW_PREFS_INVALID", "reorder_categories 数量与现有分类不一致", 422)
            resolved_order: list[str] = []
            seen: set[str] = set()
            for name in reorder_list:
                matched = _find_category(cats, name)
                if matched is None or matched in seen:
                    raise APIError("WORKFLOW_PREFS_INVALID", "reorder_categories 与现有分类不匹配", 422)
                seen.add(matched)
                resolved_order.append(matched)
            doc["categories"] = resolved_order
            cats = doc["categories"]

        for update in parsed_items:
            key = update["key"]
            cur = dict(items.get(key) or _empty_item())
            if "category" in update:
                cat_val = update["category"]
                if cat_val is None:
                    cur["category"] = None
                else:
                    matched = _find_category(cats, cat_val)
                    if matched is None:
                        if len(cats) >= MAX_CATEGORIES:
                            raise APIError("WORKFLOW_PREFS_LIMIT", f"最多支持 {MAX_CATEGORIES} 个架构分类", 422)
                        cats.append(cat_val)
                        matched = cat_val
                    cur["category"] = matched
            if "hidden" in update:
                cur["hidden"] = update["hidden"]
            if "favorite" in update:
                cur["favorite"] = update["favorite"]
            for meta_field in ("display_name", "description", "cover_asset_id", "llm_prompt_notes", "preset_id", "form_fields"):
                if meta_field in update:
                    cur[meta_field] = update[meta_field]

            if _is_default_item(cur):
                items.pop(key, None)
            else:
                if key not in items and len(items) >= MAX_ITEMS:
                    raise APIError("WORKFLOW_PREFS_LIMIT", f"工作流配置记录已达上限（{MAX_ITEMS}）", 422)
                items[key] = cur

    return _mutate_prefs(repo, owner_id, drive_account_id, _apply)


def record_workflow_prepared(
    repo,
    owner_id: str,
    source: str,
    raw_path: str,
    *,
    drive_account_id: str | None = None,
    prepared_at: float | None = None,
) -> float:
    src, norm_path = validate_workflow_ref(source, raw_path)
    key = workflow_key(src, norm_path)
    ts = round(float(time.time() if prepared_at is None else prepared_at), 3)

    def _apply(doc: dict[str, Any]) -> None:
        items = doc["items"]
        cur = dict(items.get(key) or _empty_item())
        cur["last_prepared_at"] = ts
        if key not in items and len(items) >= MAX_ITEMS:
            # Evict the oldest non-customized timestamp-only entry if full.
            evictable = [
                (k, v.get("last_prepared_at") or 0.0)
                for k, v in items.items()
                if _is_default_item({**v, "last_prepared_at": None})
            ]
            if evictable:
                evictable.sort(key=lambda pair: pair[1])
                items.pop(evictable[0][0], None)
        if key in items or len(items) < MAX_ITEMS:
            items[key] = cur

    _mutate_prefs(repo, owner_id, drive_account_id, _apply, timeout=1.5)
    return ts


def clear_cover_asset(repo, owner_id: str, asset_id: str) -> int:
    """Clear cover_asset_id references when a Studio gallery asset is deleted."""
    if not asset_id:
        return 0
    cleared = 0
    try:
        rows = repo.store.list("settings", owner_id)
    except Exception:
        return 0
    for row in rows:
        rid = str(row.get("id") or "")
        if not rid.startswith("native-workflow-prefs-"):
            continue
        items = row.get("items")
        if not isinstance(items, dict):
            continue
        if not any(
            isinstance(v, dict)
            and (
                v.get("cover_asset_id") == asset_id
                or any(isinstance(p, dict) and p.get("cover_asset_id") == asset_id for p in (v.get("presets") or []))
            )
            for v in items.values()
        ):
            continue
        drive_account_id = row.get("drive_account_id")

        def _clear(doc: dict[str, Any]) -> None:
            nonlocal cleared
            for k in list(doc["items"]):
                item = doc["items"][k]
                if item.get("cover_asset_id") == asset_id:
                    item["cover_asset_id"] = None
                    cleared += 1
                for preset in item.get("presets") or []:
                    if isinstance(preset, dict) and preset.get("cover_asset_id") == asset_id:
                        preset["cover_asset_id"] = None
                        cleared += 1
                if _is_default_item(item):
                    doc["items"].pop(k, None)

        try:
            _mutate_prefs(repo, owner_id, drive_account_id, _clear, timeout=1.5)
        except Exception:
            log.debug("Failed clearing native workflow cover_asset_id=%s", asset_id, exc_info=True)
    return cleared


def _apply_pref_fields(row: dict[str, Any], pref: dict[str, Any]) -> dict[str, Any]:
    return {
        **row,
        "category": pref.get("category"),
        "hidden": bool(pref.get("hidden")),
        "favorite": bool(pref.get("favorite")),
        "last_prepared_at": pref.get("last_prepared_at"),
        "display_name": pref.get("display_name"),
        "description": pref.get("description"),
        "cover_asset_id": pref.get("cover_asset_id"),
        "llm_prompt_notes": pref.get("llm_prompt_notes"),
        "preset_id": pref.get("preset_id"),
        "form_fields": list(pref.get("form_fields") or []),
        "bound_api_path": pref.get("bound_api_path"),
        "bound_api_canvas_mtime": pref.get("bound_api_canvas_mtime"),
        "bound_api_canvas_digest": pref.get("bound_api_canvas_digest"),
        "bound_api_updated_at": pref.get("bound_api_updated_at"),
    }


def merge_workflows_with_prefs(
    workflows: list[dict[str, Any]],
    prefs: dict[str, Any],
) -> dict[str, Any]:
    items_map = prefs.get("items") if isinstance(prefs.get("items"), dict) else {}
    categories = list(prefs.get("categories") or [])
    enriched: list[dict[str, Any]] = []
    for wf in workflows:
        if not isinstance(wf, dict):
            continue
        src = str(wf.get("source") or "")
        path = str(wf.get("path") or "")
        pref = items_map.get(workflow_key(src, path)) or {}
        enriched.append(_apply_pref_fields(wf, pref))
    return {
        "workflows": enriched,
        "categories": categories,
    }


def enrich_workspace_overview(
    overview: dict[str, Any],
    repo,
    owner_id: str,
) -> dict[str, Any]:
    """Attach fresh VPS workflow preferences, API bindings, and local cache metadata onto an overview."""
    drive_account_id = overview.get("drive_account_id")
    prefs = load_prefs(repo, owner_id, drive_account_id)
    items_map = prefs["items"]
    categories = list(prefs["categories"])

    workflows_section = overview.get("workflows")
    if not isinstance(workflows_section, dict):
        return {**overview, "workflow_categories": categories}

    api_cache = load_api_cache(repo, owner_id, drive_account_id)
    captured_map = load_captured_canvas_apis(repo, owner_id, drive_account_id)

    raw_warmups = workflows_section.get("warmup") if isinstance(workflows_section.get("warmup"), list) else []
    warmup_by_path: dict[str, dict[str, Any]] = {}
    for w in raw_warmups:
        if isinstance(w, dict) and isinstance(w.get("path"), str) and w["path"]:
            warmup_by_path[w["path"]] = w

    # Map bound warmup api_path -> owning canvas workflow path (prefer active over archived)
    bound_to_canvas: dict[str, str] = {}
    active_paths = {
        str(row.get("path") or "")
        for row in (workflows_section.get("active") or [])
        if isinstance(row, dict) and row.get("path")
    }
    archived_paths = {
        str(row.get("path") or "")
        for row in (workflows_section.get("archived") or [])
        if isinstance(row, dict) and row.get("path")
    }
    for key, pref in items_map.items():
        if not key.startswith("comfy:"):
            continue
        cpath = key[len("comfy:") :]
        bpath = pref.get("bound_api_path")
        if not bpath:
            continue
        if cpath in active_paths:
            bound_to_canvas[bpath] = cpath
        elif cpath in archived_paths and bpath not in bound_to_canvas:
            bound_to_canvas[bpath] = cpath

    def _enrich_canvas_list(rows: Any) -> list[dict[str, Any]]:
        if not isinstance(rows, list):
            return []
        out: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            path = str(row.get("path") or "")
            pref = items_map.get(workflow_key("comfy", path)) or {}
            enriched = _apply_pref_fields(row, pref)
            bpath = pref.get("bound_api_path")
            warmup_row = warmup_by_path.get(bpath) if bpath else None
            warmup_readable = bool(warmup_row is not None and warmup_row.get("readable", True))
            cached_api = api_cache.get(bpath) if bpath else None
            bound_exists = bool(bpath and (warmup_readable or cached_api is not None))

            # Drift check: canvas modified_at newer than bind time or recipe digest changed
            bound_stale = False
            if bound_exists:
                canvas_mtime = row.get("modified_at")
                bind_mtime = pref.get("bound_api_canvas_mtime")
                if (
                    isinstance(canvas_mtime, (int, float))
                    and isinstance(bind_mtime, (int, float))
                    and float(canvas_mtime) > float(bind_mtime) + 1.0
                ):
                    bound_stale = True
                fp_obj = row.get("fingerprint") if isinstance(row.get("fingerprint"), dict) else None
                cur_digest = fp_obj.get("digest") if fp_obj else None
                bind_digest = pref.get("bound_api_canvas_digest")
                if cur_digest and bind_digest and cur_digest != bind_digest:
                    bound_stale = True

            bound_node_count = None
            bound_api_fp = None
            if warmup_row is not None:
                bound_node_count = warmup_row.get("node_count")
                bound_api_fp = warmup_row.get("api_fingerprint")
            if cached_api is not None:
                if bound_node_count is None:
                    bound_node_count = cached_api.get("node_count")
                if not bound_api_fp:
                    bound_api_fp = cached_api.get("api_fingerprint")

            captured = captured_map.get(path)
            captured_available = False
            captured_at = None
            if isinstance(captured, dict) and isinstance(captured.get("api_graph"), dict):
                captured_at = captured.get("captured_at")
                cap_fp = captured.get("api_fingerprint")
                bind_ts = pref.get("bound_api_updated_at") or 0.0
                if not bound_exists:
                    captured_available = True
                elif (
                    isinstance(captured_at, (int, float))
                    and float(captured_at) > float(bind_ts) + 0.5
                    and (not bound_api_fp or not cap_fp or cap_fp != bound_api_fp)
                ):
                    captured_available = True

            enriched["bound_api_exists"] = bound_exists
            enriched["bound_api_stale"] = bound_stale
            enriched["bound_api_node_count"] = bound_node_count
            enriched["bound_api_fingerprint"] = bound_api_fp
            enriched["api_runnable"] = bound_exists
            enriched["canvas_captured_api_available"] = captured_available
            enriched["canvas_captured_api_at"] = captured_at
            out.append(enriched)
        return out

    def _enrich_warmup_list(rows: Any) -> list[dict[str, Any]]:
        if not isinstance(rows, list):
            return []
        out: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            path = str(row.get("path") or "")
            pref = items_map.get(workflow_key("warmup", path)) or {}
            enriched = _apply_pref_fields(row, pref)
            cached_api = api_cache.get(path)
            enriched["bound_to_canvas_path"] = bound_to_canvas.get(path)
            enriched["api_runnable"] = bool(row.get("readable", True))
            enriched["api_fingerprint"] = row.get("api_fingerprint") or (
                cached_api.get("api_fingerprint") if isinstance(cached_api, dict) else None
            )
            out.append(enriched)
        return out

    return {
        **overview,
        "workflow_categories": categories,
        "workflows": {
            **workflows_section,
            "active": _enrich_canvas_list(workflows_section.get("active")),
            "archived": _enrich_canvas_list(workflows_section.get("archived")),
            "warmup": _enrich_warmup_list(raw_warmups),
        },
    }


def save_workflow_fixed_prompts(
    repo,
    owner_id: str,
    source: str,
    raw_path: str,
    fixed_prompts: Any,
    *,
    drive_account_id: str | None = None,
) -> dict[str, Any] | None:
    """Persist per-workflow fixed prompts (prefix/suffix) in VPS native workflow prefs."""
    src, norm_path = validate_workflow_ref(source, raw_path)
    key = workflow_key(src, norm_path)
    normalized_fp = _normalize_fixed_prompts_lenient(fixed_prompts)

    def _apply(doc: dict[str, Any]) -> None:
        items = doc["items"]
        cur = dict(items.get(key) or _empty_item())
        cur["fixed_prompts"] = normalized_fp
        if _is_default_item(cur):
            items.pop(key, None)
        else:
            if key not in items and len(items) >= MAX_ITEMS:
                raise APIError("WORKFLOW_PREFS_LIMIT", f"工作流配置记录已达上限（{MAX_ITEMS}）", 422)
            items[key] = cur

    _mutate_prefs(repo, owner_id, drive_account_id, _apply)
    return normalized_fp


def upsert_workflow_preset(
    repo,
    owner_id: str,
    source: str,
    raw_path: str,
    payload: dict[str, Any],
    *,
    preset_id: str | None = None,
    drive_account_id: str | None = None,
) -> dict[str, Any]:
    """Create or update a per-workflow parameter preset in VPS native workflow prefs."""
    from uuid import uuid4

    if not isinstance(payload, dict):
        raise APIError("WORKFLOW_PRESET_INVALID", "预设请求体格式无效", 422)
    src, norm_path = validate_workflow_ref(source, raw_path)
    key = workflow_key(src, norm_path)
    now = round(time.time(), 3)
    saved_ref: dict[str, Any] = {}

    def _apply(doc: dict[str, Any]) -> None:
        items = doc["items"]
        cur = dict(items.get(key) or _empty_item())
        presets: list[dict[str, Any]] = list(cur.get("presets") or [])

        if preset_id:
            idx = next((i for i, p in enumerate(presets) if p.get("id") == preset_id), -1)
            if idx < 0:
                raise APIError("WORKFLOW_PRESET_NOT_FOUND", "找不到指定的参数预设", 404)
            existing = dict(presets[idx])
            if "name" in payload and payload["name"] is not None:
                cleaned_name = _CONTROL_CHARS_RE.sub("", str(payload["name"])).strip()[:MAX_PRESET_NAME_LEN]
                if not cleaned_name:
                    raise APIError("WORKFLOW_PRESET_INVALID", "预设名称不能为空", 422)
                existing["name"] = cleaned_name
            if "starred" in payload and payload["starred"] is not None:
                existing["starred"] = bool(payload["starred"])
            if "cover_asset_id" in payload:
                existing["cover_asset_id"] = _clean_cover_asset_id(payload["cover_asset_id"])
            if "include_main_prompt" in payload and payload["include_main_prompt"] is not None:
                existing["include_main_prompt"] = bool(payload["include_main_prompt"])
            if "values" in payload and payload["values"] is not None:
                existing["values"] = _clean_preset_values(payload["values"])
            if "fixed_prompts" in payload:
                existing["fixed_prompts"] = _normalize_fixed_prompts_lenient(payload["fixed_prompts"])
            existing["updated_at"] = now
            presets[idx] = existing
            saved_ref["preset"] = existing
        else:
            raw_name = payload.get("name")
            cleaned_name = _CONTROL_CHARS_RE.sub("", str(raw_name or "")).strip()[:MAX_PRESET_NAME_LEN]
            if not cleaned_name:
                raise APIError("WORKFLOW_PRESET_INVALID", "预设名称不能为空", 422)
            if len(presets) >= MAX_PRESETS_PER_WORKFLOW:
                raise APIError("WORKFLOW_PRESET_LIMIT", f"单个工作流最多保存 {MAX_PRESETS_PER_WORKFLOW} 个预设", 422)
            new_preset: dict[str, Any] = {
                "id": f"np_{uuid4().hex[:12]}",
                "name": cleaned_name,
                "starred": bool(payload.get("starred")),
                "cover_asset_id": _clean_cover_asset_id(payload.get("cover_asset_id")),
                "include_main_prompt": bool(payload.get("include_main_prompt")),
                "values": _clean_preset_values(payload.get("values")),
                "fixed_prompts": _normalize_fixed_prompts_lenient(payload.get("fixed_prompts")),
                "created_at": now,
                "updated_at": now,
            }
            presets.insert(0, new_preset)
            saved_ref["preset"] = new_preset

        cur["presets"] = presets
        if key not in items and len(items) >= MAX_ITEMS:
            raise APIError("WORKFLOW_PREFS_LIMIT", f"工作流配置记录已达上限（{MAX_ITEMS}）", 422)
        items[key] = cur

    _mutate_prefs(repo, owner_id, drive_account_id, _apply)
    return saved_ref["preset"]


def delete_workflow_preset(
    repo,
    owner_id: str,
    source: str,
    raw_path: str,
    preset_id: str,
    *,
    drive_account_id: str | None = None,
) -> bool:
    """Delete a per-workflow preset from VPS native workflow prefs."""
    src, norm_path = validate_workflow_ref(source, raw_path)
    key = workflow_key(src, norm_path)
    deleted_flag = {"deleted": False}

    def _apply(doc: dict[str, Any]) -> None:
        items = doc["items"]
        cur = items.get(key)
        if not cur:
            return
        cur = dict(cur)
        before = list(cur.get("presets") or [])
        after = [p for p in before if p.get("id") != preset_id]
        if len(after) != len(before):
            deleted_flag["deleted"] = True
            cur["presets"] = after
            if _is_default_item(cur):
                items.pop(key, None)
            else:
                items[key] = cur

    _mutate_prefs(repo, owner_id, drive_account_id, _apply)
    return deleted_flag["deleted"]


def object_info_cache_key(owner_id: str, drive_account_id: str | None = None) -> str:
    account = drive_account_id.strip() if isinstance(drive_account_id, str) and drive_account_id.strip() else None
    if not account:
        return "native-object-info-" + digest(owner_id)[:32]
    return "native-object-info-" + digest(f"{owner_id}:{account}")[:32]


def load_cached_object_info(repo, owner_id: str, drive_account_id: str | None = None) -> dict[str, Any] | None:
    key = object_info_cache_key(owner_id, drive_account_id)
    row = repo.store.get("settings", key, owner_id)
    if isinstance(row, dict) and isinstance(row.get("nodes"), dict):
        return row["nodes"]
    return None


def _acquire_dispatch_lock_retry(repo, *, timeout: float = 1.5):
    from contextlib import contextmanager

    @contextmanager
    def _ctx():
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            with repo.store.dispatch_lock() as acquired:
                if acquired:
                    yield True
                    return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                yield False
                return
            time.sleep(min(0.02, remaining))

    return _ctx()


def save_cached_object_info(
    repo,
    owner_id: str,
    nodes: dict[str, Any],
    drive_account_id: str | None = None,
    *,
    merge: bool = False,
) -> None:
    if not isinstance(nodes, dict) or not nodes:
        return
    key = object_info_cache_key(owner_id, drive_account_id)
    try:
        with _acquire_dispatch_lock_retry(repo, timeout=1.5) as acquired:
            if not acquired:
                return
            existing = repo.store.get("settings", key, owner_id)
            merged_nodes = dict(nodes)
            if merge and isinstance(existing, dict) and isinstance(existing.get("nodes"), dict):
                merged_nodes = {**existing["nodes"], **nodes}
            if len(merged_nodes) > MAX_CACHED_OBJECT_INFO_NODES:
                # Keep the most recently updated/inserted keys (dict preserves insertion order).
                kept_keys = list(merged_nodes.keys())[-MAX_CACHED_OBJECT_INFO_NODES:]
                merged_nodes = {k: merged_nodes[k] for k in kept_keys}
            raw_size = len(json.dumps(merged_nodes, ensure_ascii=False).encode("utf-8"))
            while raw_size > MAX_CACHED_OBJECT_INFO_BYTES and len(merged_nodes) > 1:
                oldest_key = next(iter(merged_nodes))
                merged_nodes.pop(oldest_key, None)
                raw_size = len(json.dumps(merged_nodes, ensure_ascii=False).encode("utf-8"))
            doc = {"nodes": merged_nodes, "updated_at": round(time.time(), 3), "drive_account_id": drive_account_id}
            if existing is not None:
                repo.store.update("settings", key, doc, owner_id)
            else:
                repo.store.create("settings", owner_id, doc, record_id=key)
    except Exception:
        log.debug("Failed persisting native object_info cache", exc_info=True)


# ──────────────────── Canvas ↔ API Binding & Local Persisted API Cache ────────────────────


def default_workflow_title(path: str) -> str:
    base = str(path or "").rsplit("/", 1)[-1]
    if base.lower().endswith(".json"):
        base = base[:-5]
    return base or path


def resolve_workflow_display_title(
    repo,
    owner_id: str,
    wf_key: str,
    *,
    drive_account_id: str | None = None,
) -> str:
    if not isinstance(wf_key, str) or ":" not in wf_key:
        return str(wf_key or "")
    _, path = wf_key.split(":", 1)
    try:
        prefs = load_prefs(repo, owner_id, drive_account_id)
        pref = prefs["items"].get(wf_key) or {}
        dn = pref.get("display_name")
        if isinstance(dn, str) and dn.strip():
            return dn.strip()
    except Exception:
        pass
    return default_workflow_title(path)


def set_workflow_api_binding(
    repo,
    owner_id: str,
    canvas_path: str,
    *,
    api_path: str,
    canvas_mtime: float | None = None,
    canvas_digest: str | None = None,
    cover_asset_id_if_empty: str | None = None,
    drive_account_id: str | None = None,
) -> dict[str, Any]:
    """Bind a warmup API workflow path onto a canvas workflow (`comfy:<canvas_path>`)."""
    _, norm_canvas = validate_workflow_ref("comfy", canvas_path)
    _, norm_api = validate_workflow_ref("warmup", api_path)
    key = workflow_key("comfy", norm_canvas)
    now = round(time.time(), 3)
    clean_mtime = _clean_optional_timestamp(canvas_mtime)
    clean_digest = _clean_optional_digest(canvas_digest)
    clean_cover = _clean_cover_asset_id(cover_asset_id_if_empty) if cover_asset_id_if_empty else None
    cover_assigned = {"flag": False}

    def _apply(doc: dict[str, Any]) -> None:
        items = doc["items"]
        cur = dict(items.get(key) or _empty_item())
        cur["bound_api_path"] = norm_api
        cur["bound_api_canvas_mtime"] = clean_mtime
        cur["bound_api_canvas_digest"] = clean_digest
        cur["bound_api_updated_at"] = now
        if clean_cover and not cur.get("cover_asset_id"):
            cur["cover_asset_id"] = clean_cover
            cover_assigned["flag"] = True
        if key not in items and len(items) >= MAX_ITEMS:
            raise APIError("WORKFLOW_PREFS_LIMIT", f"工作流配置记录已达上限（{MAX_ITEMS}）", 422)
        items[key] = cur

    prefs = _mutate_prefs(repo, owner_id, drive_account_id, _apply)
    result = dict(prefs["items"].get(key) or _empty_item())
    if cover_assigned["flag"]:
        result["_cover_assigned"] = True
    return result


def clear_workflow_api_binding(
    repo,
    owner_id: str,
    canvas_path: str,
    *,
    drive_account_id: str | None = None,
) -> bool:
    """Remove `bound_api_path` from a canvas workflow."""
    _, norm_canvas = validate_workflow_ref("comfy", canvas_path)
    key = workflow_key("comfy", norm_canvas)
    removed = {"flag": False}

    def _apply(doc: dict[str, Any]) -> None:
        items = doc["items"]
        cur = items.get(key)
        if not cur or not cur.get("bound_api_path"):
            return
        cur = dict(cur)
        cur["bound_api_path"] = None
        cur["bound_api_canvas_mtime"] = None
        cur["bound_api_canvas_digest"] = None
        cur["bound_api_updated_at"] = None
        removed["flag"] = True
        if _is_default_item(cur):
            items.pop(key, None)
        else:
            items[key] = cur

    _mutate_prefs(repo, owner_id, drive_account_id, _apply)
    return removed["flag"]


def clear_bindings_for_api_path(
    repo,
    owner_id: str,
    api_path: str,
    *,
    drive_account_id: str | None = None,
) -> int:
    """Clear any canvas workflow binding pointing to a deleted warmup API file."""
    try:
        _, norm_api = validate_workflow_ref("warmup", api_path)
    except APIError:
        return 0
    cleared = {"count": 0}

    def _apply(doc: dict[str, Any]) -> None:
        items = doc["items"]
        for k in list(items):
            cur = items[k]
            if cur.get("bound_api_path") != norm_api:
                continue
            cur = dict(cur)
            cur["bound_api_path"] = None
            cur["bound_api_canvas_mtime"] = None
            cur["bound_api_canvas_digest"] = None
            cur["bound_api_updated_at"] = None
            cleared["count"] += 1
            if _is_default_item(cur):
                items.pop(k, None)
            else:
                items[k] = cur

    try:
        _mutate_prefs(repo, owner_id, drive_account_id, _apply, timeout=1.5)
    except Exception:
        log.debug("Failed clearing bindings for warmup path=%s", norm_api, exc_info=True)
    return cleared["count"]


def find_exclusive_bound_warmup_paths(
    repo,
    owner_id: str,
    canvas_paths: list[str],
    *,
    drive_account_id: str | None = None,
) -> list[str]:
    """Return companion warmup API paths exclusively bound to `canvas_paths`.

    A bound warmup file qualifies as an exclusive companion when:
    - No other `comfy:*` workflow outside `canvas_paths` binds to it, AND
    - Either its path matches the canvas path (e.g. preset/dual-import companion)
      or its own `warmup:<path>` pref has no user-curated title/category/favorite.
    """
    norm_canvases: set[str] = set()
    for raw in canvas_paths:
        try:
            _, norm = validate_workflow_ref("comfy", raw)
            norm_canvases.add(norm)
        except APIError:
            continue
    if not norm_canvases:
        return []
    try:
        prefs = load_prefs(repo, owner_id, drive_account_id)
    except Exception:
        return []
    items = prefs.get("items") if isinstance(prefs.get("items"), dict) else {}

    other_bound: set[str] = set()
    candidates: list[tuple[str, str]] = []
    for k, val in items.items():
        if not isinstance(val, dict) or not k.startswith("comfy:"):
            continue
        cpath = k[len("comfy:") :]
        bpath = val.get("bound_api_path")
        if not isinstance(bpath, str) or not bpath.strip():
            continue
        if cpath in norm_canvases:
            candidates.append((cpath, bpath))
        else:
            other_bound.add(bpath)

    result: list[str] = []
    seen: set[str] = set()
    for cpath, bpath in candidates:
        if bpath in seen or bpath in other_bound:
            continue
        wpref = items.get(workflow_key("warmup", bpath))
        is_curated_standalone = isinstance(wpref, dict) and bool(
            wpref.get("display_name") or wpref.get("category") or wpref.get("favorite")
        )
        if bpath == cpath or not is_curated_standalone:
            seen.add(bpath)
            result.append(bpath)
    return result


def remove_workflow_prefs(
    repo,
    owner_id: str,
    refs: list[tuple[str, str]],
    *,
    drive_account_id: str | None = None,
) -> int:
    """Delete persisted preference entries for permanently removed workflows."""
    keys: set[str] = set()
    for src, raw_path in refs:
        try:
            norm_src, norm_path = validate_workflow_ref(src, raw_path)
            keys.add(workflow_key(norm_src, norm_path))
        except APIError:
            continue
    if not keys:
        return 0
    removed = {"count": 0}

    def _apply(doc: dict[str, Any]) -> None:
        items = doc["items"]
        for k in list(keys):
            if k in items:
                items.pop(k, None)
                removed["count"] += 1

    try:
        _mutate_prefs(repo, owner_id, drive_account_id, _apply, timeout=1.5)
    except Exception:
        log.debug("Failed removing workflow prefs for keys=%s", sorted(keys), exc_info=True)
    return removed["count"]


def rename_workflow_prefs(
    repo,
    owner_id: str,
    source: str,
    old_path: str,
    new_path: str,
    *,
    drive_account_id: str | None = None,
) -> bool:
    """Migrate persisted workflow preferences, API bindings, and local API cache across a rename."""
    pref_source = "comfy" if source == "archived" else source
    if pref_source not in {"comfy", "warmup"}:
        return False
    old_src, old_norm = validate_workflow_ref(pref_source, old_path)
    new_src, new_norm = validate_workflow_ref(pref_source, new_path)
    if old_norm == new_norm:
        return False
    old_key = workflow_key(old_src, old_norm)
    new_key = workflow_key(new_src, new_norm)
    changed = {"hit": False}

    def _apply(doc: dict[str, Any]) -> None:
        items = doc["items"]
        if old_key in items:
            items[new_key] = items.pop(old_key)
            changed["hit"] = True
        if pref_source == "warmup":
            for key, item in items.items():
                if key.startswith("comfy:") and isinstance(item, dict) and item.get("bound_api_path") == old_norm:
                    item["bound_api_path"] = new_norm
                    changed["hit"] = True

    try:
        _mutate_prefs(repo, owner_id, drive_account_id, _apply, timeout=1.5)
    except Exception:
        log.debug("Failed renaming workflow prefs %s -> %s", old_key, new_key, exc_info=True)

    if pref_source == "warmup":
        try:
            cached = get_cached_api_doc(repo, owner_id, old_norm, drive_account_id=drive_account_id)
            if isinstance(cached, dict) and isinstance(cached.get("api_graph"), dict):
                upsert_cached_api_doc(
                    repo,
                    owner_id,
                    new_norm,
                    cached["api_graph"],
                    file_id=cached.get("file_id"),
                    modified_at=cached.get("modified_at"),
                    size_bytes=cached.get("size_bytes"),
                    drive_account_id=drive_account_id,
                )
            remove_cached_api_doc(repo, owner_id, old_norm, drive_account_id=drive_account_id)
        except Exception:
            log.debug("Failed migrating cached warmup API doc %s -> %s", old_norm, new_norm, exc_info=True)
    return changed["hit"]


def set_cover_if_empty(
    repo,
    owner_id: str,
    source: str,
    raw_path: str,
    cover_asset_id: str,
    *,
    drive_account_id: str | None = None,
) -> bool:
    """Auto-assign cover_asset_id ONLY if the workflow currently has no cover set."""
    try:
        src, norm_path = validate_workflow_ref(source, raw_path)
        clean_cover = _clean_cover_asset_id(cover_asset_id)
    except APIError:
        return False
    if not clean_cover:
        return False
    key = workflow_key(src, norm_path)
    assigned = {"ok": False}

    def _apply(doc: dict[str, Any]) -> None:
        items = doc["items"]
        cur = dict(items.get(key) or _empty_item())
        if cur.get("cover_asset_id"):
            return
        cur["cover_asset_id"] = clean_cover
        if key not in items and len(items) >= MAX_ITEMS:
            return
        items[key] = cur
        assigned["ok"] = True

    try:
        _mutate_prefs(repo, owner_id, drive_account_id, _apply, timeout=1.0)
    except Exception:
        log.debug("Failed auto-setting cover for %s", key, exc_info=True)
        return False
    return assigned["ok"]


def api_cache_key(owner_id: str, drive_account_id: str | None = None) -> str:
    account = drive_account_id.strip() if isinstance(drive_account_id, str) and drive_account_id.strip() else None
    if not account:
        return "native-workflow-api-cache-" + digest(owner_id)[:32]
    return "native-workflow-api-cache-" + digest(f"{owner_id}:{account}")[:32]


def _compute_api_fingerprint(api_graph: dict[str, Any]) -> str | None:
    try:
        from app import native_api

        return native_api.workflow_switch_fingerprint(api_graph)
    except Exception:
        return None


def load_api_cache(
    repo,
    owner_id: str,
    drive_account_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load persisted local SQLite cache of warmup/bound API workflow JSONs."""
    key = api_cache_key(owner_id, drive_account_id)
    try:
        row = repo.store.get("settings", key, owner_id)
    except Exception:
        return {}
    if (
        not isinstance(row, dict)
        or row.get("kind") != API_CACHE_KIND
        or row.get("schema") != API_CACHE_SCHEMA_VERSION
    ):
        return {}
    items = row.get("items")
    if not isinstance(items, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for k, v in items.items():
        if isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("api_graph"), dict):
            out[k] = v
    return out


def get_cached_api_doc(
    repo,
    owner_id: str,
    api_path: str,
    *,
    expected_mtime: float | None = None,
    expected_size: int | None = None,
    drive_account_id: str | None = None,
) -> dict[str, Any] | None:
    try:
        _, norm_api = validate_workflow_ref("warmup", api_path)
    except APIError:
        return None
    cache = load_api_cache(repo, owner_id, drive_account_id)
    entry = cache.get(norm_api)
    if not isinstance(entry, dict) or not isinstance(entry.get("api_graph"), dict):
        return None
    if (
        expected_mtime is not None
        and entry.get("modified_at") is not None
        and abs(float(entry["modified_at"]) - float(expected_mtime)) > 0.5
    ):
        return None
    if (
        expected_size is not None
        and entry.get("size_bytes") is not None
        and int(entry["size_bytes"]) != int(expected_size)
    ):
        return None
    return entry


def upsert_cached_api_doc(
    repo,
    owner_id: str,
    api_path: str,
    api_graph: dict[str, Any],
    *,
    file_id: str | None = None,
    modified_at: float | None = None,
    size_bytes: int | None = None,
    drive_account_id: str | None = None,
) -> dict[str, Any] | None:
    """Persist an API workflow JSON in VPS SQLite cache for zero-Drive-latency reads."""
    if not isinstance(api_graph, dict) or not api_graph:
        return None
    try:
        _, norm_api = validate_workflow_ref("warmup", api_path)
        raw_bytes = json.dumps(api_graph, ensure_ascii=False).encode("utf-8")
    except Exception:
        return None
    if len(raw_bytes) > MAX_CACHED_API_JSON_BYTES:
        return None

    api_fp = _compute_api_fingerprint(api_graph)
    now = round(time.time(), 3)
    entry: dict[str, Any] = {
        "path": norm_api,
        "file_id": str(file_id) if isinstance(file_id, str) and file_id else None,
        "modified_at": _clean_optional_timestamp(modified_at),
        "size_bytes": int(size_bytes) if isinstance(size_bytes, int) and size_bytes >= 0 else len(raw_bytes),
        "node_count": len(api_graph),
        "api_fingerprint": api_fp,
        "updated_at": now,
        "api_graph": api_graph,
    }
    key = api_cache_key(owner_id, drive_account_id)
    try:
        with _acquire_dispatch_lock_retry(repo, timeout=1.5) as acquired:
            if not acquired:
                return entry
            existing = repo.store.get("settings", key, owner_id)
            items = dict(existing.get("items")) if isinstance(existing, dict) and isinstance(existing.get("items"), dict) else {}
            items[norm_api] = entry
            ordered = sorted(
                items.items(),
                key=lambda kv: float((kv[1] or {}).get("updated_at") or 0.0),
                reverse=True,
            )[:MAX_CACHED_API_DOCS]
            bounded: dict[str, Any] = {}
            total_bytes = 0
            for k_item, v_item in ordered:
                est = int((v_item or {}).get("size_bytes") or 0) or len(
                    json.dumps(v_item, ensure_ascii=False).encode("utf-8")
                )
                if bounded and total_bytes + est > MAX_CACHED_API_TOTAL_BYTES:
                    break
                bounded[k_item] = v_item
                total_bytes += est
            items = bounded
            doc = {
                "schema": API_CACHE_SCHEMA_VERSION,
                "kind": API_CACHE_KIND,
                "drive_account_id": drive_account_id,
                "updated_at": now,
                "items": items,
            }
            if existing is not None:
                repo.store.update("settings", key, doc, owner_id)
            else:
                repo.store.create("settings", owner_id, doc, record_id=key)
    except Exception:
        log.debug("Failed persisting native workflow API cache for path=%s", norm_api, exc_info=True)
    return entry


def remove_cached_api_doc(
    repo,
    owner_id: str,
    api_path: str,
    *,
    drive_account_id: str | None = None,
) -> None:
    try:
        _, norm_api = validate_workflow_ref("warmup", api_path)
    except APIError:
        return
    key = api_cache_key(owner_id, drive_account_id)
    try:
        with _acquire_dispatch_lock_retry(repo, timeout=1.5) as acquired:
            if not acquired:
                return
            existing = repo.store.get("settings", key, owner_id)
            if not isinstance(existing, dict) or not isinstance(existing.get("items"), dict):
                return
            items = dict(existing["items"])
            if norm_api not in items:
                return
            items.pop(norm_api, None)
            doc = {**existing, "items": items, "updated_at": round(time.time(), 3)}
            repo.store.update("settings", key, doc, owner_id)
    except Exception:
        log.debug("Failed removing cached API doc path=%s", norm_api, exc_info=True)


def captured_api_cache_key(owner_id: str, drive_account_id: str | None = None) -> str:
    account = drive_account_id.strip() if isinstance(drive_account_id, str) and drive_account_id.strip() else None
    if not account:
        return "native-captured-canvas-api-" + digest(owner_id)[:32]
    return "native-captured-canvas-api-" + digest(f"{owner_id}:{account}")[:32]


def load_captured_canvas_apis(
    repo,
    owner_id: str,
    drive_account_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    key = captured_api_cache_key(owner_id, drive_account_id)
    try:
        row = repo.store.get("settings", key, owner_id)
    except Exception:
        return {}
    if (
        not isinstance(row, dict)
        or row.get("kind") != CAPTURED_API_KIND
        or row.get("schema") != CAPTURED_API_SCHEMA_VERSION
    ):
        return {}
    items = row.get("items")
    if not isinstance(items, dict):
        return {}
    return {
        k: v
        for k, v in items.items()
        if isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("api_graph"), dict)
    }


def get_captured_canvas_api(
    repo,
    owner_id: str,
    canvas_path: str,
    *,
    drive_account_id: str | None = None,
) -> dict[str, Any] | None:
    try:
        _, norm_canvas = validate_workflow_ref("comfy", canvas_path)
    except APIError:
        return None
    return load_captured_canvas_apis(repo, owner_id, drive_account_id).get(norm_canvas)


def save_captured_canvas_api(
    repo,
    owner_id: str,
    canvas_path: str,
    api_graph: dict[str, Any],
    *,
    drive_account_id: str | None = None,
) -> dict[str, Any] | None:
    """Record the latest API graph observed when the user ran a canvas workflow in Native ComfyUI.

    Does NOT overwrite `bound_api_path`; the user explicitly decides whether to promote/sync it.
    """
    if not isinstance(api_graph, dict) or not api_graph:
        return None
    try:
        _, norm_canvas = validate_workflow_ref("comfy", canvas_path)
        raw_bytes = json.dumps(api_graph, ensure_ascii=False).encode("utf-8")
    except Exception:
        return None
    if len(raw_bytes) > MAX_CACHED_API_JSON_BYTES:
        return None

    now = round(time.time(), 3)
    entry: dict[str, Any] = {
        "canvas_path": norm_canvas,
        "captured_at": now,
        "node_count": len(api_graph),
        "api_fingerprint": _compute_api_fingerprint(api_graph),
        "api_graph": api_graph,
    }
    key = captured_api_cache_key(owner_id, drive_account_id)
    try:
        with _acquire_dispatch_lock_retry(repo, timeout=1.5) as acquired:
            if not acquired:
                return entry
            existing = repo.store.get("settings", key, owner_id)
            items = dict(existing.get("items")) if isinstance(existing, dict) and isinstance(existing.get("items"), dict) else {}
            items[norm_canvas] = entry
            ordered = sorted(
                items.items(),
                key=lambda kv: float((kv[1] or {}).get("captured_at") or 0.0),
                reverse=True,
            )[:MAX_CAPTURED_API_DOCS]
            bounded: dict[str, Any] = {}
            total_bytes = 0
            for k_item, v_item in ordered:
                est = len(json.dumps(v_item, ensure_ascii=False).encode("utf-8"))
                if bounded and total_bytes + est > MAX_CACHED_API_TOTAL_BYTES:
                    break
                bounded[k_item] = v_item
                total_bytes += est
            items = bounded
            doc = {
                "schema": CAPTURED_API_SCHEMA_VERSION,
                "kind": CAPTURED_API_KIND,
                "drive_account_id": drive_account_id,
                "updated_at": now,
                "items": items,
            }
            if existing is not None:
                repo.store.update("settings", key, doc, owner_id)
            else:
                repo.store.create("settings", owner_id, doc, record_id=key)
    except Exception:
        log.debug("Failed saving captured canvas API for %s", norm_canvas, exc_info=True)
    return entry


def clear_captured_canvas_api(
    repo,
    owner_id: str,
    canvas_path: str,
    *,
    drive_account_id: str | None = None,
) -> None:
    try:
        _, norm_canvas = validate_workflow_ref("comfy", canvas_path)
    except APIError:
        return
    key = captured_api_cache_key(owner_id, drive_account_id)
    try:
        with _acquire_dispatch_lock_retry(repo, timeout=1.5) as acquired:
            if not acquired:
                return
            existing = repo.store.get("settings", key, owner_id)
            if not isinstance(existing, dict) or not isinstance(existing.get("items"), dict):
                return
            items = dict(existing["items"])
            if norm_canvas not in items:
                return
            items.pop(norm_canvas, None)
            repo.store.update("settings", key, {**existing, "items": items, "updated_at": round(time.time(), 3)}, owner_id)
    except Exception:
        log.debug("Failed clearing captured canvas API for %s", norm_canvas, exc_info=True)


def _resolve_read_only_drive_account_id(repo, owner_id: str, drive_account_id: str | None = None) -> str | None:
    """Resolve drive_account_id from existing SQLite settings/leases without mutating accounts or leases."""
    if isinstance(drive_account_id, str) and drive_account_id.strip():
        return drive_account_id.strip()
    try:
        rows = repo.store.list("settings", owner_id)
        for kind in ("native_workspace_cache", API_CACHE_KIND):
            for row in rows:
                if isinstance(row, dict) and row.get("kind") == kind and row.get("drive_account_id"):
                    return str(row["drive_account_id"])
        for row in rows:
            rid = str(row.get("id") or "")
            if rid.startswith("native-workflow-prefs-") and row.get("drive_account_id"):
                return str(row["drive_account_id"])
    except Exception:
        pass
    return None


def build_workflow_lookup_index(
    repo,
    owner_id: str,
    drive_account_id: str | None = None,
) -> dict[str, Any]:
    """Build a pure SQLite-backed lookup index for fast workflow matching (zero Drive calls, zero DB writes).

    Maps:
    - `by_canvas_uuid`: ComfyUI canvas `workflow.id` -> {workflow_key, workflow_title, canvas_path}
    - `by_api_fingerprint`: `workflow_switch_fingerprint` -> {workflow_key, workflow_title, bound_api_path?}
      (Note: bound warmup APIs resolve directly to their owning canvas `comfy:<path>` key!)
    - `by_recipe_digest`: unique `fingerprint.digest` -> {workflow_key, workflow_title}
    - `titles_by_key`: `workflow_key` -> display title
    """
    from . import native_workspace_cache

    resolved_acc = _resolve_read_only_drive_account_id(repo, owner_id, drive_account_id)

    prefs = load_prefs(repo, owner_id, resolved_acc)
    items_map = prefs["items"]
    api_cache = load_api_cache(repo, owner_id, resolved_acc)
    ws_cache = native_workspace_cache.load_persisted_workspace_cache(repo, owner_id, resolved_acc) or {}
    ws_overview = ws_cache.get("overview_snapshot") if isinstance(ws_cache.get("overview_snapshot"), dict) else {}
    ws_workflows = ws_overview.get("workflows") if isinstance(ws_overview.get("workflows"), dict) else {}

    titles_by_key: dict[str, str] = {}
    uuid_candidates: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    by_api_fingerprint: dict[str, dict[str, Any]] = {}
    recipe_candidates: dict[str, list[tuple[int, dict[str, Any]]]] = {}

    def _title_for(src: str, path: str) -> str:
        k = workflow_key(src, path)
        pref = items_map.get(k) or {}
        dn = pref.get("display_name")
        title = dn.strip() if isinstance(dn, str) and dn.strip() else default_workflow_title(path)
        titles_by_key[k] = title
        return title

    def _priority_tier(bucket_name: str, wkey: str) -> int:
        is_hidden = bool((items_map.get(wkey) or {}).get("hidden"))
        if bucket_name == "active":
            return 1 if is_hidden else 0
        if bucket_name == "warmup":
            return 1 if is_hidden else 0
        return 2  # archived

    def _select_unique_best(
        candidates: list[tuple[int, dict[str, Any]]],
    ) -> dict[str, Any] | None:
        if not candidates:
            return None
        best_tier = min(tier for tier, _ in candidates)
        best = [entry for tier, entry in candidates if tier == best_tier]
        unique_keys = {e["workflow_key"] for e in best if isinstance(e.get("workflow_key"), str)}
        if len(unique_keys) == 1:
            return best[0]
        return None

    # Reverse map: bound warmup path -> owning canvas workflow info
    bound_to_canvas_info: dict[str, dict[str, Any]] = {}
    for k, pref in items_map.items():
        if not k.startswith("comfy:"):
            continue
        cpath = k[len("comfy:") :]
        title = _title_for("comfy", cpath)
        bpath = pref.get("bound_api_path")
        if bpath:
            bound_to_canvas_info[bpath] = {
                "workflow_key": k,
                "workflow_title": title,
                "canvas_path": cpath,
                "bound_api_path": bpath,
            }

    for bucket_name in ("active", "archived"):
        for row in ws_workflows.get(bucket_name) or []:
            if not isinstance(row, dict) or not row.get("path"):
                continue
            cpath = str(row["path"])
            wkey = workflow_key("comfy", cpath)
            title = _title_for("comfy", cpath)
            tier = _priority_tier(bucket_name, wkey)
            entry = {"workflow_key": wkey, "workflow_title": title, "canvas_path": cpath}
            wf_uuid = row.get("workflow_uuid")
            if isinstance(wf_uuid, str) and wf_uuid.strip():
                uuid_candidates.setdefault(wf_uuid.strip().lower(), []).append((tier, entry))
            fp = row.get("fingerprint") if isinstance(row.get("fingerprint"), dict) else None
            rd = fp.get("digest") if fp else None
            if isinstance(rd, str) and rd:
                recipe_candidates.setdefault(rd, []).append((tier, entry))

    # Index warmup files from workspace cache AND local API cache
    for row in ws_workflows.get("warmup") or []:
        if not isinstance(row, dict) or not row.get("path"):
            continue
        wpath = str(row["path"])
        owner_info = bound_to_canvas_info.get(wpath)
        if owner_info:
            info = owner_info
        else:
            wkey = workflow_key("warmup", wpath)
            title = _title_for("warmup", wpath)
            info = {"workflow_key": wkey, "workflow_title": title}
        api_fp = row.get("api_fingerprint")
        if isinstance(api_fp, str) and api_fp:
            by_api_fingerprint[api_fp] = info
        fp = row.get("fingerprint") if isinstance(row.get("fingerprint"), dict) else None
        rd = fp.get("digest") if fp else None
        if isinstance(rd, str) and rd and not owner_info:
            tier = _priority_tier("warmup", info["workflow_key"])
            recipe_candidates.setdefault(rd, []).append((tier, info))

    for wpath, cached_doc in api_cache.items():
        if not isinstance(cached_doc, dict):
            continue
        api_fp = cached_doc.get("api_fingerprint")
        if not isinstance(api_fp, str) or not api_fp:
            continue
        owner_info = bound_to_canvas_info.get(wpath)
        if owner_info:
            by_api_fingerprint[api_fp] = owner_info
        elif api_fp not in by_api_fingerprint:
            wkey = workflow_key("warmup", wpath)
            title = _title_for("warmup", wpath)
            by_api_fingerprint[api_fp] = {"workflow_key": wkey, "workflow_title": title}

    by_canvas_uuid: dict[str, dict[str, Any]] = {}
    for uid, cands in uuid_candidates.items():
        picked = _select_unique_best(cands)
        if picked is not None:
            by_canvas_uuid[uid] = picked

    by_recipe_digest: dict[str, dict[str, Any]] = {}
    for rd, cands in recipe_candidates.items():
        picked = _select_unique_best(cands)
        if picked is not None:
            by_recipe_digest[rd] = picked

    return {
        "drive_account_id": resolved_acc,
        "by_canvas_uuid": by_canvas_uuid,
        "by_api_fingerprint": by_api_fingerprint,
        "by_recipe_digest": by_recipe_digest,
        "titles_by_key": titles_by_key,
    }


def list_active_workflows_without_cover(
    repo,
    owner_id: str,
    drive_account_id: str | None = None,
) -> set[str]:
    """Return workflow_keys for visible active workflows (and unbound warmups) that currently have no cover."""
    from . import native_workspace_cache

    resolved_acc = _resolve_read_only_drive_account_id(repo, owner_id, drive_account_id)
    prefs = load_prefs(repo, owner_id, resolved_acc)
    items_map = prefs["items"]
    ws_cache = native_workspace_cache.load_persisted_workspace_cache(repo, owner_id, resolved_acc) or {}
    ws_overview = ws_cache.get("overview_snapshot") if isinstance(ws_cache.get("overview_snapshot"), dict) else {}
    ws_workflows = ws_overview.get("workflows") if isinstance(ws_overview.get("workflows"), dict) else {}

    bound_warmups = {
        str(pref.get("bound_api_path"))
        for k, pref in items_map.items()
        if k.startswith("comfy:") and pref.get("bound_api_path")
    }
    missing: set[str] = set()
    for row in ws_workflows.get("active") or []:
        if not isinstance(row, dict) or not row.get("path"):
            continue
        wkey = workflow_key("comfy", str(row["path"]))
        pref = items_map.get(wkey) or {}
        if pref.get("hidden") or pref.get("cover_asset_id"):
            continue
        missing.add(wkey)
    for row in ws_workflows.get("warmup") or []:
        if not isinstance(row, dict) or not row.get("path"):
            continue
        wpath = str(row["path"])
        if wpath in bound_warmups:
            continue
        wkey = workflow_key("warmup", wpath)
        pref = items_map.get(wkey) or {}
        if pref.get("hidden") or pref.get("cover_asset_id"):
            continue
        missing.add(wkey)
    return missing

