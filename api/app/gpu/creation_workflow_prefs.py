"""VPS-side metadata store for Creation Mode workflow organization.

Stores per-workflow_key base-model family, favorite pinning, Creation Mode
visibility (hidden — never affects Creation Relay / SillyTavern API), cover
image override / suppression, custom display title, short note, and last-used
timestamp in the VPS SQLite settings table, isolated per owner_id.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable

from app.common import APIError

from .node_persistence import digest

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
MAX_FAMILIES = 64
MAX_FAMILY_LEN = 48
MAX_WORKFLOW_KEY_LEN = 160
MAX_TITLE_LEN = 120
MAX_NOTE_LEN = 240
MAX_LLM_PROMPT_NOTES_LEN = 2000
MAX_ITEMS = 2000
DEFAULT_FAMILIES: tuple[str, ...] = (
    "Krea2",
    "MOSS",
    "Anima",
    "Illustrious",
    "Flux",
    "SDXL",
    "超分修复",
    "视频",
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_MULTILINE_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def prefs_settings_key(owner_id: str) -> str:
    """Return VPS settings record ID for Creation Mode workflow preferences."""
    return "creation-workflow-prefs-" + digest(f"creation:{owner_id}")[:32]


def validate_family_name(raw: Any) -> str:
    if not isinstance(raw, str):
        raise APIError("WORKFLOW_PREFS_INVALID", "底模家族名称必须为字符串", 422)
    cleaned = _CONTROL_CHARS_RE.sub("", raw).strip()
    if not cleaned:
        raise APIError("WORKFLOW_PREFS_INVALID", "底模家族名称不能为空", 422)
    if len(cleaned) > MAX_FAMILY_LEN:
        raise APIError("WORKFLOW_PREFS_INVALID", f"底模家族名称不能超过 {MAX_FAMILY_LEN} 个字符", 422)
    return cleaned


def validate_workflow_key(raw: Any) -> str:
    if not isinstance(raw, str):
        raise APIError("WORKFLOW_PREFS_INVALID", "workflow_key 必须为字符串", 422)
    cleaned = _CONTROL_CHARS_RE.sub("", raw).strip()
    if not cleaned:
        raise APIError("WORKFLOW_PREFS_INVALID", "workflow_key 不能为空", 422)
    if len(cleaned) > MAX_WORKFLOW_KEY_LEN:
        raise APIError("WORKFLOW_PREFS_INVALID", f"workflow_key 不能超过 {MAX_WORKFLOW_KEY_LEN} 个字符", 422)
    return cleaned


def _validate_optional_text(raw: Any, *, max_len: int, label: str, multiline: bool = False) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise APIError("WORKFLOW_PREFS_INVALID", f"{label}必须为字符串", 422)
    pattern = _MULTILINE_CONTROL_CHARS_RE if multiline else _CONTROL_CHARS_RE
    cleaned = pattern.sub("" if multiline else " ", raw).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        raise APIError("WORKFLOW_PREFS_INVALID", f"{label}不能超过 {max_len} 个字符", 422)
    return cleaned


def _empty_item() -> dict[str, Any]:
    return {
        "family": None,
        "hidden": False,
        "favorite": False,
        "cover_asset_id": None,
        "cover_disabled": False,
        "display_title": None,
        "short_note": None,
        "llm_prompt_notes": None,
        "last_used_at": None,
    }


def _is_default_item(item: dict[str, Any]) -> bool:
    return (
        item.get("family") is None
        and not item.get("hidden")
        and not item.get("favorite")
        and item.get("cover_asset_id") is None
        and not item.get("cover_disabled")
        and item.get("display_title") is None
        and item.get("short_note") is None
        and item.get("llm_prompt_notes") is None
        and item.get("last_used_at") is None
    )


def _normalize_doc(raw: Any) -> dict[str, Any]:
    is_fresh = not isinstance(raw, dict) or "families" not in raw
    doc = raw if isinstance(raw, dict) else {}
    raw_families = DEFAULT_FAMILIES if is_fresh else (doc.get("families") or [])

    families: list[str] = []
    seen_lower: dict[str, str] = {}
    for entry in raw_families:
        if not isinstance(entry, str):
            continue
        cleaned = _CONTROL_CHARS_RE.sub("", entry).strip()
        if not cleaned or len(cleaned) > MAX_FAMILY_LEN:
            continue
        low = cleaned.lower()
        if low in seen_lower:
            continue
        seen_lower[low] = cleaned
        families.append(cleaned)
        if len(families) >= MAX_FAMILIES:
            break

    items: dict[str, dict[str, Any]] = {}
    raw_items = doc.get("items")
    if isinstance(raw_items, dict):
        for raw_key, val in raw_items.items():
            if not isinstance(raw_key, str) or not isinstance(val, dict):
                continue
            key = _CONTROL_CHARS_RE.sub("", raw_key).strip()
            if not key or len(key) > MAX_WORKFLOW_KEY_LEN:
                continue

            fam_raw = val.get("family")
            fam: str | None = None
            if isinstance(fam_raw, str) and fam_raw.strip():
                matched = seen_lower.get(fam_raw.strip().lower())
                if matched is not None:
                    fam = matched

            hidden = bool(val.get("hidden"))
            favorite = bool(val.get("favorite"))
            cover_disabled = bool(val.get("cover_disabled"))

            cover_raw = val.get("cover_asset_id")
            cover_asset_id: str | None = None
            if not cover_disabled and isinstance(cover_raw, str) and cover_raw.strip():
                cover_asset_id = cover_raw.strip()[:128]

            title_raw = val.get("display_title")
            display_title = (
                _CONTROL_CHARS_RE.sub(" ", title_raw).strip()[:MAX_TITLE_LEN] or None
                if isinstance(title_raw, str)
                else None
            )

            note_raw = val.get("short_note")
            short_note = (
                _CONTROL_CHARS_RE.sub(" ", note_raw).strip()[:MAX_NOTE_LEN] or None
                if isinstance(note_raw, str)
                else None
            )

            llm_notes_raw = val.get("llm_prompt_notes")
            llm_prompt_notes = (
                _MULTILINE_CONTROL_CHARS_RE.sub("", llm_notes_raw).strip()[:MAX_LLM_PROMPT_NOTES_LEN] or None
                if isinstance(llm_notes_raw, str)
                else None
            )

            ts_raw = val.get("last_used_at")
            last_used_at: float | None = None
            if isinstance(ts_raw, (int, float)) and not isinstance(ts_raw, bool) and ts_raw > 0:
                last_used_at = round(float(ts_raw), 3)

            norm_item = {
                "family": fam,
                "hidden": hidden,
                "favorite": favorite,
                "cover_asset_id": cover_asset_id,
                "cover_disabled": cover_disabled,
                "display_title": display_title,
                "short_note": short_note,
                "llm_prompt_notes": llm_prompt_notes,
                "last_used_at": last_used_at,
            }
            if not _is_default_item(norm_item):
                items[key] = norm_item
                if len(items) >= MAX_ITEMS:
                    break

    return {
        "schema": SCHEMA_VERSION,
        "families": families,
        "items": items,
    }


def _find_family(families: list[str], name: str) -> str | None:
    low = name.lower()
    for fam in families:
        if fam.lower() == low:
            return fam
    return None


def load_prefs(repo, owner_id: str) -> dict[str, Any]:
    key = prefs_settings_key(owner_id)
    saved = repo.store.get("settings", key, owner_id)
    return _normalize_doc(saved)


def _asset_has_viewable_thumb(asset: dict[str, Any]) -> bool:
    if not str(asset.get("mime") or "").lower().startswith("image/"):
        return False
    if asset.get("local_offloaded") is True:
        try:
            from app.storage import pinned_thumb_path

            return pinned_thumb_path(asset).is_file()
        except Exception:
            return False
    return True


def compute_auto_covers(repo, owner_id: str) -> dict[str, str]:
    """Compute best fallback cover asset_id per workflow_key (favorited > latest)."""
    raw_assets = repo.store.list("assets", owner_id)
    sourced: list[tuple[dict[str, Any], str]] = []
    for asset in raw_assets:
        source_job_id = asset.get("source_job_id") or asset.get("gpu_job_id")
        if not source_job_id:
            continue
        if not _asset_has_viewable_thumb(asset):
            continue
        sourced.append((asset, str(source_job_id)))

    if not sourced:
        return {}

    job_map = repo.list_jobs_by_ids(owner_id, [jid for _, jid in sourced])
    best: dict[str, tuple[tuple[int, str, str], str]] = {}
    for asset, source_job_id in sourced:
        job = job_map.get(source_job_id)
        wf_key = str((job or {}).get("workflow_key") or asset.get("workflow_key") or "").strip()
        if not wf_key:
            continue
        is_mock = bool(
            asset.get("mock")
            or (asset.get("metadata") or {}).get("mock")
            or (job or {}).get("provider") == "mock"
        )
        if is_mock and wf_key != "demo-mock":
            continue
        rank = (
            1 if asset.get("favorite") else 0,
            str(asset.get("created_at") or ""),
            str(asset.get("id") or ""),
        )
        prev = best.get(wf_key)
        if prev is None or rank > prev[0]:
            best[wf_key] = (rank, str(asset["id"]))

    return {wf_key: asset_id for wf_key, (_, asset_id) in best.items()}


def enrich_prefs(repo, owner_id: str, prefs: dict[str, Any]) -> dict[str, Any]:
    """Attach auto_covers and validate manual cover_asset_id references."""
    items = prefs.get("items") or {}
    manual_ids = [
        str(item["cover_asset_id"])
        for item in items.values()
        if isinstance(item, dict) and item.get("cover_asset_id")
    ]
    valid_covers = repo.store.get_many("assets", manual_ids, owner_id) if manual_ids else {}

    sanitized_items: dict[str, dict[str, Any]] = {}
    for wf_key, item in items.items():
        if not isinstance(item, dict):
            continue
        copy = dict(item)
        cid = copy.get("cover_asset_id")
        if cid:
            asset = valid_covers.get(str(cid))
            if not asset or not str(asset.get("mime") or "").lower().startswith("image/"):
                copy["cover_asset_id"] = None
        sanitized_items[wf_key] = copy

    return {
        "schema": prefs.get("schema", SCHEMA_VERSION),
        "families": list(prefs.get("families") or []),
        "items": sanitized_items,
        "auto_covers": compute_auto_covers(repo, owner_id),
    }


def load_prefs_enriched(repo, owner_id: str) -> dict[str, Any]:
    return enrich_prefs(repo, owner_id, load_prefs(repo, owner_id))


def _mutate_prefs(
    repo,
    owner_id: str,
    mutator: Callable[[dict[str, Any]], None],
    *,
    timeout: float = 2.0,
) -> dict[str, Any]:
    key = prefs_settings_key(owner_id)
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        with repo.store.dispatch_lock() as acquired:
            if acquired:
                existing = repo.store.get("settings", key, owner_id)
                doc = _normalize_doc(existing)
                mutator(doc)
                normalized = _normalize_doc(doc)
                normalized["updated_at"] = round(time.time(), 3)
                if existing is not None:
                    repo.store.update("settings", key, normalized, owner_id)
                else:
                    repo.store.create("settings", owner_id, normalized, record_id=key)
                return {
                    "schema": normalized["schema"],
                    "families": normalized["families"],
                    "items": normalized["items"],
                }
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise APIError("SCHEDULER_BUSY", "服务短暂繁忙，无法保存工作流整理设置，请稍后重试", 503, True)
        time.sleep(min(0.02, remaining))


def update_prefs(
    repo,
    owner_id: str,
    payload: dict[str, Any],
    *,
    validate_cover_asset: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise APIError("WORKFLOW_PREFS_INVALID", "请求体格式无效", 422)
    allowed = {
        "add_family",
        "rename_family",
        "delete_family",
        "reorder_families",
        "items",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise APIError("WORKFLOW_PREFS_INVALID", "包含不支持的参数字段", 422)

    add_fam = (
        validate_family_name(payload["add_family"])
        if "add_family" in payload and payload["add_family"] is not None
        else None
    )

    rename_pair: tuple[str, str] | None = None
    if "rename_family" in payload and payload["rename_family"] is not None:
        rc = payload["rename_family"]
        if not isinstance(rc, dict) or set(rc) != {"from", "to"}:
            raise APIError("WORKFLOW_PREFS_INVALID", "rename_family 需包含 from 和 to", 422)
        rename_pair = (validate_family_name(rc["from"]), validate_family_name(rc["to"]))

    del_fam = (
        validate_family_name(payload["delete_family"])
        if "delete_family" in payload and payload["delete_family"] is not None
        else None
    )

    reorder_list: list[str] | None = None
    if "reorder_families" in payload and payload["reorder_families"] is not None:
        raw_order = payload["reorder_families"]
        if not isinstance(raw_order, list):
            raise APIError("WORKFLOW_PREFS_INVALID", "reorder_families 必须为数组", 422)
        reorder_list = [validate_family_name(x) for x in raw_order]

    parsed_items: list[dict[str, Any]] = []
    if "items" in payload and payload["items"] is not None:
        raw_items = payload["items"]
        if not isinstance(raw_items, list) or len(raw_items) > 500:
            raise APIError("WORKFLOW_PREFS_INVALID", "items 必须为至多 500 项的数组", 422)
        allowed_item_fields = {
            "workflow_key",
            "family",
            "hidden",
            "favorite",
            "cover_asset_id",
            "cover_disabled",
            "display_title",
            "short_note",
            "llm_prompt_notes",
            "touch_used",
        }
        for row in raw_items:
            if not isinstance(row, dict):
                raise APIError("WORKFLOW_PREFS_INVALID", "items 中的每一项必须为对象", 422)
            row_unknown = set(row) - allowed_item_fields
            if row_unknown:
                raise APIError("WORKFLOW_PREFS_INVALID", "工作流更新项包含不支持的字段", 422)
            wf_key = validate_workflow_key(row.get("workflow_key"))
            entry: dict[str, Any] = {"workflow_key": wf_key}
            if "family" in row:
                if row["family"] is None or (isinstance(row["family"], str) and not row["family"].strip()):
                    entry["family"] = None
                else:
                    entry["family"] = validate_family_name(row["family"])
            if "hidden" in row:
                if type(row["hidden"]) is not bool:
                    raise APIError("WORKFLOW_PREFS_INVALID", "hidden 必须为布尔值", 422)
                entry["hidden"] = row["hidden"]
            if "favorite" in row:
                if type(row["favorite"]) is not bool:
                    raise APIError("WORKFLOW_PREFS_INVALID", "favorite 必须为布尔值", 422)
                entry["favorite"] = row["favorite"]
            if "cover_disabled" in row:
                if type(row["cover_disabled"]) is not bool:
                    raise APIError("WORKFLOW_PREFS_INVALID", "cover_disabled 必须为布尔值", 422)
                entry["cover_disabled"] = row["cover_disabled"]
            if "cover_asset_id" in row:
                raw_cover = row["cover_asset_id"]
                if raw_cover is None or (isinstance(raw_cover, str) and not raw_cover.strip()):
                    entry["cover_asset_id"] = None
                elif isinstance(raw_cover, str):
                    cover_id = raw_cover.strip()
                    if validate_cover_asset is not None:
                        cover_id = validate_cover_asset(cover_id)
                    entry["cover_asset_id"] = cover_id
                else:
                    raise APIError("WORKFLOW_PREFS_INVALID", "cover_asset_id 必须为字符串或 null", 422)
            if "display_title" in row:
                entry["display_title"] = _validate_optional_text(
                    row["display_title"], max_len=MAX_TITLE_LEN, label="自定义标题"
                )
            if "short_note" in row:
                entry["short_note"] = _validate_optional_text(
                    row["short_note"], max_len=MAX_NOTE_LEN, label="简短备注"
                )
            if "llm_prompt_notes" in row:
                entry["llm_prompt_notes"] = _validate_optional_text(
                    row["llm_prompt_notes"],
                    max_len=MAX_LLM_PROMPT_NOTES_LEN,
                    label="LLM 提示词备注",
                    multiline=True,
                )
            if "touch_used" in row:
                if type(row["touch_used"]) is not bool:
                    raise APIError("WORKFLOW_PREFS_INVALID", "touch_used 必须为布尔值", 422)
                if row["touch_used"]:
                    entry["last_used_at"] = round(time.time(), 3)
            parsed_items.append(entry)

    def _apply(doc: dict[str, Any]) -> None:
        fams: list[str] = doc["families"]
        items: dict[str, dict[str, Any]] = doc["items"]

        if add_fam is not None:
            if _find_family(fams, add_fam) is None:
                if len(fams) >= MAX_FAMILIES:
                    raise APIError("WORKFLOW_PREFS_LIMIT", f"最多支持 {MAX_FAMILIES} 个底模家族", 422)
                fams.append(add_fam)

        if rename_pair is not None:
            old_name, new_name = rename_pair
            actual_old = _find_family(fams, old_name)
            if actual_old is None:
                raise APIError("WORKFLOW_FAMILY_NOT_FOUND", f"找不到底模家族：{old_name}", 404)
            collision = _find_family(fams, new_name)
            if collision is not None and collision != actual_old:
                raise APIError("WORKFLOW_FAMILY_EXISTS", f"底模家族已存在：{collision}", 409)
            idx = fams.index(actual_old)
            fams[idx] = new_name
            for item in items.values():
                if item.get("family") == actual_old:
                    item["family"] = new_name

        if del_fam is not None:
            actual_del = _find_family(fams, del_fam)
            if actual_del is not None:
                fams.remove(actual_del)
                for key in list(items):
                    if items[key].get("family") == actual_del:
                        items[key]["family"] = None
                        if _is_default_item(items[key]):
                            items.pop(key, None)

        if reorder_list is not None:
            reordered: list[str] = []
            seen: set[str] = set()
            for name in reorder_list:
                actual = _find_family(fams, name)
                if actual is not None and actual not in seen:
                    seen.add(actual)
                    reordered.append(actual)
            for existing in fams:
                if existing not in seen:
                    reordered.append(existing)
            fams[:] = reordered

        for entry in parsed_items:
            wf_key = entry["workflow_key"]
            current = dict(items.get(wf_key) or _empty_item())

            if "family" in entry:
                target_fam = entry["family"]
                if target_fam is None:
                    current["family"] = None
                else:
                    actual = _find_family(fams, target_fam)
                    if actual is None:
                        if len(fams) >= MAX_FAMILIES:
                            raise APIError("WORKFLOW_PREFS_LIMIT", f"最多支持 {MAX_FAMILIES} 个底模家族", 422)
                        fams.append(target_fam)
                        actual = target_fam
                    current["family"] = actual

            if "hidden" in entry:
                current["hidden"] = entry["hidden"]
            if "favorite" in entry:
                current["favorite"] = entry["favorite"]
            if "display_title" in entry:
                current["display_title"] = entry["display_title"]
            if "short_note" in entry:
                current["short_note"] = entry["short_note"]
            if "llm_prompt_notes" in entry:
                current["llm_prompt_notes"] = entry["llm_prompt_notes"]
            if "last_used_at" in entry:
                current["last_used_at"] = entry["last_used_at"]

            # Cover semantics:
            # - Setting cover_asset_id to an asset pins it and clears cover_disabled (unless cover_disabled=True also sent).
            # - Setting cover_disabled=True clears cover_asset_id and suppresses auto-fallback cover.
            if "cover_asset_id" in entry:
                current["cover_asset_id"] = entry["cover_asset_id"]
                if entry["cover_asset_id"] is not None and "cover_disabled" not in entry:
                    current["cover_disabled"] = False
            if "cover_disabled" in entry:
                current["cover_disabled"] = entry["cover_disabled"]
                if entry["cover_disabled"]:
                    current["cover_asset_id"] = None

            if _is_default_item(current):
                items.pop(wf_key, None)
            else:
                if wf_key not in items and len(items) >= MAX_ITEMS:
                    raise APIError("WORKFLOW_PREFS_LIMIT", f"最多支持保存 {MAX_ITEMS} 条工作流整理偏好", 422)
                items[wf_key] = current

    updated = _mutate_prefs(repo, owner_id, _apply)
    return enrich_prefs(repo, owner_id, updated)


def touch_last_used(repo, owner_id: str, workflow_key: str | None, *, timeout: float = 0.3) -> None:
    """Best-effort update of last_used_at for a workflow_key (never raises)."""
    if not isinstance(workflow_key, str) or not workflow_key.strip():
        return
    cleaned = _CONTROL_CHARS_RE.sub("", workflow_key).strip()[:MAX_WORKFLOW_KEY_LEN]
    if not cleaned:
        return
    now_ts = round(time.time(), 3)

    def _apply(doc: dict[str, Any]) -> None:
        items: dict[str, dict[str, Any]] = doc["items"]
        current = dict(items.get(cleaned) or _empty_item())
        current["last_used_at"] = now_ts
        if cleaned in items or len(items) < MAX_ITEMS:
            items[cleaned] = current

    try:
        _mutate_prefs(repo, owner_id, _apply, timeout=timeout)
    except Exception:
        log.debug("touch_last_used skipped for workflow_key=%s", cleaned, exc_info=True)


def clear_cover_asset(repo, owner_id: str, asset_id: str | None, *, timeout: float = 0.5) -> None:
    """Best-effort removal of a deleted asset from workflow cover overrides."""
    if not isinstance(asset_id, str) or not asset_id.strip():
        return
    target = asset_id.strip()

    def _apply(doc: dict[str, Any]) -> None:
        items: dict[str, dict[str, Any]] = doc["items"]
        for key in list(items):
            if items[key].get("cover_asset_id") == target:
                items[key]["cover_asset_id"] = None
                if _is_default_item(items[key]):
                    items.pop(key, None)

    try:
        _mutate_prefs(repo, owner_id, _apply, timeout=timeout)
    except Exception:
        log.debug("clear_cover_asset skipped for asset_id=%s", target, exc_info=True)
