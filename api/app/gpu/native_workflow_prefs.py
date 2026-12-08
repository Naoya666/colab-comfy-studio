"""VPS-side metadata store for native ComfyUI workflow organization.

Stores per-workflow warmup visibility (hidden), primary architecture category,
favorite pinning, and last model-preparation timestamp in the VPS SQLite
settings table, isolated per (owner_id, drive_account_id).

Because this module never mutates Google Drive files, all reads and writes are
safe both while a native ComfyUI GPU runtime is online and while it is offline.
"""
from __future__ import annotations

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
MAX_CATEGORIES = 64
MAX_CATEGORY_LEN = 48
MAX_DISPLAY_NAME_LEN = 120
MAX_DESCRIPTION_LEN = 600
MAX_LLM_NOTES_LEN = 4000
MAX_ASSET_ID_LEN = 128
MAX_ITEMS = 2000
MAX_PRESETS_PER_WORKFLOW = 64
MAX_PRESET_NAME_LEN = 80
MAX_FIXED_PROMPT_TEXT_LEN = 6000
VALID_SOURCES = frozenset({"comfy", "warmup"})
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_MULTILINE_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ASSET_ID_RE = re.compile(r"^(?:native:)?[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_PRESET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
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
        "form_fields": [],
        "fixed_prompts": None,
        "presets": [],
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
        and not item.get("form_fields")
        and item.get("fixed_prompts") is None
        and not item.get("presets")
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
            form_fields = _normalize_form_fields_lenient(val.get("form_fields"))
            fixed_prompts = _normalize_fixed_prompts_lenient(val.get("fixed_prompts"))
            presets = _normalize_presets_lenient(val.get("presets"))
            norm_item = {
                "category": cat,
                "hidden": hidden,
                "favorite": favorite,
                "last_prepared_at": last_prepared_at,
                "display_name": display_name,
                "description": description,
                "cover_asset_id": cover_asset_id,
                "llm_prompt_notes": llm_prompt_notes,
                "form_fields": form_fields,
                "fixed_prompts": fixed_prompts,
                "presets": presets,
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
            for meta_field in ("display_name", "description", "cover_asset_id", "llm_prompt_notes", "form_fields"):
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
                if v.get("category") is None
                and not v.get("hidden")
                and not v.get("favorite")
                and v.get("display_name") is None
                and v.get("description") is None
                and v.get("cover_asset_id") is None
                and v.get("llm_prompt_notes") is None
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
        "form_fields": list(pref.get("form_fields") or []),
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
    """Attach fresh VPS workflow preferences onto a workspace overview response."""
    drive_account_id = overview.get("drive_account_id")
    prefs = load_prefs(repo, owner_id, drive_account_id)
    items_map = prefs["items"]
    categories = list(prefs["categories"])

    workflows_section = overview.get("workflows")
    if not isinstance(workflows_section, dict):
        return {**overview, "workflow_categories": categories}

    def _enrich_list(rows: Any, *, pref_source_override: str | None = None) -> list[dict[str, Any]]:
        if not isinstance(rows, list):
            return []
        out: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            src = pref_source_override or str(row.get("source") or "")
            path = str(row.get("path") or "")
            pref = items_map.get(workflow_key(src, path)) or {}
            out.append(_apply_pref_fields(row, pref))
        return out

    return {
        **overview,
        "workflow_categories": categories,
        "workflows": {
            **workflows_section,
            "active": _enrich_list(workflows_section.get("active")),
            "archived": _enrich_list(workflows_section.get("archived"), pref_source_override="comfy"),
            "warmup": _enrich_list(workflows_section.get("warmup")),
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


def save_cached_object_info(
    repo,
    owner_id: str,
    nodes: dict[str, Any],
    drive_account_id: str | None = None,
) -> None:
    if not isinstance(nodes, dict) or not nodes:
        return
    key = object_info_cache_key(owner_id, drive_account_id)
    doc = {"nodes": nodes, "updated_at": round(time.time(), 3), "drive_account_id": drive_account_id}
    try:
        with repo.store.dispatch_lock() as acquired:
            if not acquired:
                return
            existing = repo.store.get("settings", key, owner_id)
            if existing is not None:
                repo.store.update("settings", key, doc, owner_id)
            else:
                repo.store.create("settings", owner_id, doc, record_id=key)
    except Exception:
        log.debug("Failed persisting native object_info cache", exc_info=True)

