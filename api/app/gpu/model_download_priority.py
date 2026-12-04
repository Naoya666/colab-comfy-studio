"""Global model download priority setting (Google Drive vs external links).

Applies across:
- Native ComfyUI local mode (supports live hot-sync to running sessions)
- Creation mode / reviewed workflows (runtime dual-source lookup + fallback)
- Image reverse models (Drive cache vs pinned Hugging Face direct download)
"""

from __future__ import annotations

import logging
from typing import Any

from app.db import utc_isoformat, utcnow

log = logging.getLogger("studio.model_download_priority")

SETTINGS_PREFIX = "model-download-priority:"
DRIVE_FIRST = "drive_first"
EXTERNAL_FIRST = "external_first"
VALID_PRIORITIES = (DRIVE_FIRST, EXTERNAL_FIRST)
DEFAULT_PRIORITY = DRIVE_FIRST


def _base_store(store):
    return store.store if hasattr(store, "store") else store


def _settings_record_id(owner_id: str) -> str:
    return f"{SETTINGS_PREFIX}{owner_id}"


def normalize_priority(value: Any, *, default: str = DEFAULT_PRIORITY) -> str:
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in VALID_PRIORITIES:
            return cleaned
    return default


def validate_priority(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("下载优先级必须为 drive_first（云盘优先）或 external_first（外链优先）")
    cleaned = value.strip().lower()
    if cleaned not in VALID_PRIORITIES:
        raise ValueError("下载优先级必须为 drive_first（云盘优先）或 external_first（外链优先）")
    return cleaned


def _get_row(base, record_id: str, owner_id: str) -> dict | None:
    if base is None or not hasattr(base, "get"):
        return None
    try:
        try:
            row = base.get("settings", record_id, owner_id)
        except TypeError:
            row = base.get("settings", record_id)
    except Exception:
        return None
    return row if isinstance(row, dict) else None


def model_download_priority_settings(store, owner_id: str) -> dict[str, Any]:
    base = _base_store(store)
    row = _get_row(base, _settings_record_id(owner_id), owner_id)
    priority = normalize_priority((row or {}).get("priority"))
    updated_at = (row or {}).get("updated_at")
    return {
        "priority": priority,
        "default": DEFAULT_PRIORITY,
        "updated_at": updated_at if isinstance(updated_at, str) and updated_at else None,
    }


def get_model_download_priority(store, owner_id: str) -> str:
    return model_download_priority_settings(store, owner_id)["priority"]


def save_model_download_priority_settings(store, owner_id: str, priority: Any) -> dict[str, Any]:
    validated = validate_priority(priority)
    base = _base_store(store)
    record_id = _settings_record_id(owner_id)
    now_iso = utc_isoformat(utcnow())
    payload = {
        "kind": "model_download_priority",
        "priority": validated,
        "updated_at": now_iso,
    }

    def _persist() -> None:
        existing = _get_row(base, record_id, owner_id)
        if existing:
            base.update("settings", record_id, payload, owner_id)
        else:
            base.create("settings", owner_id, payload, record_id=record_id)

    if hasattr(base, "dispatch_lock"):
        with base.dispatch_lock() as acquired:
            if not acquired:
                raise RuntimeError("调度正在同步，请稍后重试保存模型下载优先级")
            _persist()
    else:
        _persist()

    return model_download_priority_settings(base, owner_id)
