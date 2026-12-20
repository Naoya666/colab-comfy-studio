"""In-memory and SQLite-persisted cache and invalidation layer for Native ComfyUI workspace.

Strictly unidirectional leaf module: depends only on the Python standard library,
``native_drive_scope``, and ``node_persistence.digest``. No Google Drive, ORM,
FastAPI, or ``native_workspace`` imports.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from .native_drive_scope import DEFAULT_NATIVE_DRIVE_SUBDIR, native_drive_subdir
from .node_persistence import digest

log = logging.getLogger(__name__)

OVERVIEW_CACHE_TTL_SECONDS = 30.0
PERSISTED_CACHE_SCHEMA = 1
PERSISTED_CACHE_KIND = "native_workspace_cache"
MAX_PERSISTED_WORKFLOW_FILES = 2000

_OVERVIEW_LOCK = threading.Lock()
_OVERVIEW_CACHE: dict[tuple[str, str, int, str, str], tuple[float, dict[str, Any]]] = {}
_OVERVIEW_GEN: dict[str, int] = {}
_GLOBAL_OVERVIEW_GEN: list[int] = [0]

_HISTORY_CACHE_LOCK = threading.Lock()
_HISTORY_JSON_CACHE: dict[tuple[str, str, str, str], dict[str, Any]] = {}

_BG_REFRESH_LOCK = threading.Lock()
_BG_REFRESH_INFLIGHT: set[tuple[str, str, int, str]] = set()


def workspace_cache_key(
    owner_id: str,
    drive_account_id: str | None = None,
    *,
    subdir: str | None = None,
) -> str:
    acc = drive_account_id.strip() if isinstance(drive_account_id, str) and drive_account_id.strip() else None
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    if resolved_subdir == DEFAULT_NATIVE_DRIVE_SUBDIR:
        if not acc:
            return "native-workspace-cache-" + digest(owner_id)[:32]
        return "native-workspace-cache-" + digest(f"{owner_id}:{acc}")[:32]
    scope = f"{owner_id}:{acc}:{resolved_subdir}" if acc else f"{owner_id}::{resolved_subdir}"
    return "native-workspace-cache-" + digest(scope)[:32]


def load_persisted_workspace_cache(
    repo,
    owner_id: str,
    drive_account_id: str | None = None,
) -> dict[str, Any] | None:
    try:
        saved = repo.store.get("settings", workspace_cache_key(owner_id, drive_account_id), owner_id)
    except Exception:
        return None
    if (
        not isinstance(saved, dict)
        or saved.get("kind") != PERSISTED_CACHE_KIND
        or saved.get("schema") != PERSISTED_CACHE_SCHEMA
    ):
        return None
    if drive_account_id is not None and saved.get("drive_account_id") != drive_account_id:
        return None
    return saved


def save_persisted_workspace_cache(
    repo,
    owner_id: str,
    drive_account_id: str | None,
    *,
    keep_history: int,
    overview_payload: dict[str, Any],
    workflow_files: dict[str, dict[str, Any]],
    vault_signature: str | None = None,
) -> None:
    key = workspace_cache_key(owner_id, drive_account_id)
    trimmed_files = dict(list(workflow_files.items())[:MAX_PERSISTED_WORKFLOW_FILES])
    doc = {
        "schema": PERSISTED_CACHE_SCHEMA,
        "kind": PERSISTED_CACHE_KIND,
        "drive_account_id": drive_account_id,
        "updated_at": time.time(),
        "keep_history": int(keep_history),
        "invalidated": False,
        "vault_signature": vault_signature,
        "workflow_files": trimmed_files,
        "overview_snapshot": overview_payload,
    }
    try:
        existing = repo.store.get("settings", key, owner_id)
        if existing:
            repo.store.update("settings", key, doc, owner_id)
        else:
            repo.store.create("settings", owner_id, doc, record_id=key)
    except Exception:
        log.debug("Failed persisting native workspace cache for owner=%s", owner_id, exc_info=True)


def mark_persisted_cache_invalidated(
    repo,
    owner_id: str,
    drive_account_id: str | None = None,
) -> None:
    try:
        rows = repo.store.list("settings", owner_id)
    except Exception:
        return
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("kind") != PERSISTED_CACHE_KIND
            or row.get("schema") != PERSISTED_CACHE_SCHEMA
        ):
            continue
        if drive_account_id is not None and row.get("drive_account_id") != drive_account_id:
            continue
        rec_id = row.get("id")
        if not isinstance(rec_id, str) or not rec_id:
            continue
        if row.get("invalidated") is True:
            continue
        try:
            # Mark overview snapshot stale while preserving per-file workflow_files cache for fast incremental rebuilds.
            patched = {**row, "invalidated": True, "updated_at": time.time()}
            repo.store.update("settings", rec_id, patched, owner_id)
        except Exception:
            log.debug("Failed invalidating persisted workspace cache id=%s", rec_id, exc_info=True)


def overview_epoch(owner_id: str) -> tuple[int, int]:
    return (_GLOBAL_OVERVIEW_GEN[0], _OVERVIEW_GEN.get(owner_id, 0))


def capture_overview_epoch(owner_id: str) -> tuple[int, int]:
    with _OVERVIEW_LOCK:
        return overview_epoch(owner_id)


def get_cached_overview(
    cache_key: tuple[str, str, int, str, str],
    *,
    now: float | None = None,
    ttl_seconds: float = OVERVIEW_CACHE_TTL_SECONDS,
) -> dict[str, Any] | None:
    current = time.time() if now is None else now
    with _OVERVIEW_LOCK:
        cached = _OVERVIEW_CACHE.get(cache_key)
        if cached and current - cached[0] < ttl_seconds:
            return cached[1]
    return None


def commit_cached_overview_if_fresh(
    owner_id: str,
    cache_key: tuple[str, str, int, str, str],
    payload: dict[str, Any],
    *,
    build_epoch: tuple[int, int],
    store_in_memory: bool = True,
    now: float | None = None,
) -> bool:
    with _OVERVIEW_LOCK:
        still_fresh = overview_epoch(owner_id) == build_epoch
        if store_in_memory and still_fresh:
            _OVERVIEW_CACHE[cache_key] = (time.time() if now is None else now, payload)
        return still_fresh


def get_cached_history_json(hist_key: tuple[str, str, str, str]) -> dict[str, Any] | None:
    with _HISTORY_CACHE_LOCK:
        return _HISTORY_JSON_CACHE.get(hist_key)


def set_cached_history_json(hist_key: tuple[str, str, str, str], doc: dict[str, Any]) -> None:
    with _HISTORY_CACHE_LOCK:
        _HISTORY_JSON_CACHE[hist_key] = doc


def invalidate_workspace_cache(
    owner_id: str | None = None,
    *,
    repo=None,
    drive_account_id: str | None = None,
) -> None:
    with _OVERVIEW_LOCK:
        if owner_id is None:
            _GLOBAL_OVERVIEW_GEN[0] += 1
            _OVERVIEW_CACHE.clear()
        else:
            _OVERVIEW_GEN[owner_id] = _OVERVIEW_GEN.get(owner_id, 0) + 1
            for key in [k for k in _OVERVIEW_CACHE if k[0] == owner_id]:
                _OVERVIEW_CACHE.pop(key, None)
    with _HISTORY_CACHE_LOCK:
        if owner_id is None:
            _HISTORY_JSON_CACHE.clear()
        else:
            for key in [k for k in _HISTORY_JSON_CACHE if k[0] == owner_id]:
                _HISTORY_JSON_CACHE.pop(key, None)
    if repo is not None and owner_id is not None:
        mark_persisted_cache_invalidated(repo, owner_id, drive_account_id=drive_account_id)


def schedule_background_overview_refresh(
    refresh_fn: Callable[[], Any],
    owner_id: str,
    account_id: str | None,
    keep_history: int,
    *,
    subdir: str | None = None,
) -> bool:
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    bg_key = (owner_id, str(account_id or "default"), int(keep_history), resolved_subdir)
    with _BG_REFRESH_LOCK:
        if bg_key in _BG_REFRESH_INFLIGHT:
            return True
        _BG_REFRESH_INFLIGHT.add(bg_key)

    def _run() -> None:
        try:
            refresh_fn()
        except Exception:
            log.debug("Background workspace overview refresh failed for owner=%s", owner_id, exc_info=True)
        finally:
            with _BG_REFRESH_LOCK:
                _BG_REFRESH_INFLIGHT.discard(bg_key)

    thread = threading.Thread(target=_run, name="workspace-overview-refresh", daemon=True)
    thread.start()
    return True
