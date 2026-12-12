"""Offline workspace management for native ComfyUI workflows, plugins, and build caches.

All reads and writes talk directly to Google Drive (drive.file scope) and the VPS database
without starting a Colab GPU runtime or consuming CU. Every mutation strictly enforces an
offline write lock mutually exclusive with native ComfyUI leases and startup admission.
"""
from __future__ import annotations

import json
import logging
import posixpath
import re
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from typing import Any

from app.common import APIError

from . import native
from .drive import FOLDER_MIME, DriveError, DriveStorage
from .drive_usage import (
    _bulk_list_app_entries,
    _find_owner_folder_readonly,
    invalidate_drive_usage_cache,
    resolve_owner_drive_account,
)
from .google import GoogleError
from .native_drive_scope import (
    DEFAULT_NATIVE_DRIVE_SUBDIR,
    assert_drive_write_in_native_subdir,
    native_drive_subdir,
)
from .node_persistence import digest

log = logging.getLogger(__name__)

MAX_WORKFLOW_JSON_BYTES = 20 * 1024 * 1024
ENV_CACHE_OVERSIZED_BYTES = 500 * 1024 * 1024
CURRENT_ENV_CACHE_SCHEMA = 4
DEFAULT_KEEP_HISTORY = 5
MAX_HISTORY_ENTRIES = 20
OVERVIEW_CACHE_TTL_SECONDS = 30.0
PERSISTED_CACHE_SCHEMA = 1
PERSISTED_CACHE_KIND = "native_workspace_cache"
MAX_PERSISTED_WORKFLOW_FILES = 2000
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_BUILTIN_VIRTUAL_NODES = frozenset(
    {
        "Note",
        "MarkdownNote",
        "Reroute",
        "PrimitiveNode",
        "PrimitiveString",
        "PrimitiveInt",
        "PrimitiveFloat",
        "PrimitiveBoolean",
        "GraphInput",
        "GraphOutput",
    }
)
_BUILTIN_CNR_IDS = frozenset({"comfy-core"})

_OVERVIEW_LOCK = threading.Lock()
_OVERVIEW_CACHE: dict[tuple[str, str, int, str], tuple[float, dict[str, Any]]] = {}
_HISTORY_CACHE_LOCK = threading.Lock()
_HISTORY_JSON_CACHE: dict[tuple[str, str, str, str], dict[str, Any]] = {}
_BG_REFRESH_LOCK = threading.Lock()
_BG_REFRESH_INFLIGHT: set[tuple[str, str, int, str]] = set()


def _workspace_cache_key(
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


def _load_persisted_workspace_cache(
    repo,
    owner_id: str,
    drive_account_id: str | None = None,
) -> dict[str, Any] | None:
    try:
        saved = repo.store.get("settings", _workspace_cache_key(owner_id, drive_account_id), owner_id)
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


def _save_persisted_workspace_cache(
    repo,
    owner_id: str,
    drive_account_id: str | None,
    *,
    keep_history: int,
    overview_payload: dict[str, Any],
    workflow_files: dict[str, dict[str, Any]],
) -> None:
    key = _workspace_cache_key(owner_id, drive_account_id)
    trimmed_files = dict(list(workflow_files.items())[:MAX_PERSISTED_WORKFLOW_FILES])
    doc = {
        "schema": PERSISTED_CACHE_SCHEMA,
        "kind": PERSISTED_CACHE_KIND,
        "drive_account_id": drive_account_id,
        "updated_at": time.time(),
        "keep_history": int(keep_history),
        "invalidated": False,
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


def _mark_persisted_cache_invalidated(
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


_OVERVIEW_GEN: dict[str, int] = {}
_GLOBAL_OVERVIEW_GEN: list[int] = [0]


def _overview_epoch(owner_id: str) -> tuple[int, int]:
    return (_GLOBAL_OVERVIEW_GEN[0], _OVERVIEW_GEN.get(owner_id, 0))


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
        _mark_persisted_cache_invalidated(repo, owner_id, drive_account_id=drive_account_id)


def _schedule_background_overview_refresh(
    repo,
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
            get_workspace_overview(
                repo,
                owner_id,
                refresh=True,
                keep_history=keep_history,
                account_id=account_id,
                background_refresh=False,
            )
        except Exception:
            log.debug("Background workspace overview refresh failed for owner=%s", owner_id, exc_info=True)
        finally:
            with _BG_REFRESH_LOCK:
                _BG_REFRESH_INFLIGHT.discard(bg_key)

    thread = threading.Thread(target=_run, name="workspace-overview-refresh", daemon=True)
    thread.start()
    return True


def _settings_key(owner_id: str, drive_account_id: str | None = None) -> str:
    return native.plugin_settings_key(owner_id, drive_account_id)


def _load_plugin_settings(repo, owner_id: str, drive_account_id: str | None = None) -> dict[str, Any]:
    saved = repo.store.get("settings", _settings_key(owner_id, drive_account_id), owner_id) or {}
    if not isinstance(saved, dict):
        return {}
    if drive_account_id is not None:
        recorded_acc = saved.get("drive_account_id")
        if recorded_acc != drive_account_id:
            return {}
    return saved


def _disabled_entries_digest(entries: list[dict[str, Any]]) -> str:
    canonical = sorted(entries, key=lambda row: str((row.get("entry") or {}).get("path") or ""))
    return digest(canonical)


def _update_plugin_settings(
    repo,
    owner_id: str,
    drive_account_id: str | None,
    mutate: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    write_lease: _WorkspaceWriteLease | None = None,
    settings_key: str | None = None,
    timeout: float = 2.0,
    fail_on_timeout: bool = False,
    fail_on_lock_lost: bool = False,
) -> bool:
    if write_lease is not None and write_lease._lost.is_set():
        if fail_on_lock_lost:
            raise APIError("NATIVE_WORKSPACE_LOCK_LOST", "离线工作区写锁已失效或原生实例已启动，已中止后续写入", 409)
        return False
    key = settings_key or _settings_key(owner_id, drive_account_id)
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        with repo.store.dispatch_lock() as acquired:
            if acquired:
                if write_lease is not None:
                    status, new_exp = native._verify_and_renew_workspace_write_lock_locked(
                        repo,
                        owner_id,
                        write_lease.lock_id,
                        ttl_seconds=write_lease.ttl_seconds,
                    )
                    if status != "renewed" or new_exp is None:
                        write_lease.mark_lost()
                        if fail_on_lock_lost:
                            raise APIError("NATIVE_WORKSPACE_LOCK_LOST", "离线工作区写锁已失效或原生实例已启动，已中止后续写入", 409)
                        return False
                    write_lease.record_expiry(new_exp)
                saved = repo.store.get("settings", key, owner_id) or {}
                data = mutate(dict(saved))
                if drive_account_id is not None:
                    data["drive_account_id"] = drive_account_id
                if saved:
                    repo.store.update("settings", key, data, owner_id)
                else:
                    repo.store.create("settings", owner_id, data, record_id=key)
                return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if write_lease is not None and write_lease.is_locally_expired():
                write_lease.mark_lost()
                if fail_on_lock_lost:
                    raise APIError("NATIVE_WORKSPACE_LOCK_LOST", "离线工作区写锁已过期，已中止后续写入", 409)
                return False
            if fail_on_timeout:
                raise APIError("SCHEDULER_BUSY", "调度锁短暂繁忙，无法记录插件提交状态，请稍后重试", 503, True)
            return False
        time.sleep(min(0.02, remaining))


def _int_or_zero(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else 0
    except (TypeError, ValueError):
        return 0


def _iso_to_epoch(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        return datetime.fromisoformat(raw).timestamp()
    except ValueError:
        return None


def _validate_workflow_relpath(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise APIError("WORKSPACE_INVALID_PATH", "工作流路径无效", 422)
    cleaned = raw.strip()
    if (
        cleaned.startswith("/")
        or "\\" in cleaned
        or ":" in cleaned
        or any(ord(c) < 32 or ord(c) == 127 for c in cleaned)
    ):
        raise APIError("WORKSPACE_INVALID_PATH", "工作流路径无效", 422)
    norm = posixpath.normpath(cleaned)
    parts = norm.split("/")
    if (
        len(norm) > 255
        or norm in {".", ".."}
        or norm.startswith("../")
        or any(not p or p in {".", ".."} or p.startswith(".") or len(p) > 200 for p in parts)
    ):
        raise APIError("WORKSPACE_INVALID_PATH", "工作流路径无效", 422)
    if not norm.lower().endswith(".json"):
        raise APIError("WORKSPACE_INVALID_PATH", "仅支持 .json 工作流文件", 422)
    return norm


def _validate_plugin_path(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise APIError("WORKSPACE_INVALID_PLUGIN", "插件名称无效", 422)
    cleaned = raw.strip()
    if (
        cleaned.startswith("/")
        or "\\" in cleaned
        or ":" in cleaned
        or any(ord(c) < 32 or ord(c) == 127 for c in cleaned)
    ):
        raise APIError("WORKSPACE_INVALID_PLUGIN", "插件名称无效", 422)
    norm = posixpath.normpath(cleaned)
    parts = norm.split("/")
    if (
        len(norm) > 255
        or norm in {".", ".."}
        or norm.startswith("../")
        or len(parts) > 2
        or any(not p or p in {".", ".."} or len(p) > 200 for p in parts)
    ):
        raise APIError("WORKSPACE_INVALID_PLUGIN", "插件名称无效", 422)
    return norm


def _normalize_alnum(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _strip_plugin_decorators(path: str) -> str:
    base = path
    if base.startswith(".disabled/"):
        base = base[len(".disabled/") :]
    elif base.startswith("disabled/"):
        base = base[len("disabled/") :]
    if base.endswith(".disabled"):
        base = base[: -len(".disabled")]
    if base.endswith(".py"):
        base = base[:-3]
    return base


def _build_plugin_lookup(plugin_paths: list[str]) -> dict[str, str]:
    """Map normalized cnr_id/aux_id variants to exact installed/disabled plugin paths."""
    lookup: dict[str, str] = {}
    for p in plugin_paths:
        core = _strip_plugin_decorators(p)
        variants = {
            p.lower(),
            core.lower(),
            _normalize_alnum(core),
        }
        compact = _normalize_alnum(core)
        if compact.startswith("comfyui") and len(compact) > 7:
            variants.add(compact[7:])
        for v in variants:
            if v and v not in lookup:
                lookup[v] = p
    return lookup


def _match_plugin_by_meta(cnr_id: Any, aux_id: Any, lookup: dict[str, str]) -> str | None:
    candidates: list[str] = []
    if isinstance(cnr_id, str) and cnr_id.strip() and cnr_id.strip() not in _BUILTIN_CNR_IDS:
        candidates.append(cnr_id.strip())
    if isinstance(aux_id, str) and aux_id.strip():
        raw = aux_id.strip()
        candidates.append(raw)
        if "/" in raw:
            candidates.append(raw.rsplit("/", 1)[-1])
    for cand in candidates:
        low = cand.lower()
        if low in lookup:
            return lookup[low]
        compact = _normalize_alnum(cand)
        if compact in lookup:
            return lookup[compact]
        if compact.startswith("comfyui") and compact[7:] in lookup:
            return lookup[compact[7:]]
    return None


def extract_workflow_dependencies(
    workflow: Any,
    *,
    telemetry_node_map: dict[str, str],
    plugin_lookup: dict[str, str],
    known_plugins: set[str],
) -> dict[str, Any]:
    """Extract custom node plugin dependencies from UI graph JSON (incl. subgraphs) or API prompt JSON."""
    if not isinstance(workflow, dict):
        return {"node_count": 0, "plugins": [], "plugin_nodes": {}, "unresolved_nodes": []}

    raw_nodes: list[tuple[str, int, Any, Any]] = []
    subgraph_ids: set[str] = set()

    def _collect_graph(graph: dict[str, Any], depth: int = 0) -> None:
        if depth > 64:
            return
        defs = graph.get("definitions")
        if isinstance(defs, dict):
            subgraphs = defs.get("subgraphs")
            if isinstance(subgraphs, list):
                for sg in subgraphs:
                    if isinstance(sg, dict):
                        sg_id = sg.get("id")
                        if isinstance(sg_id, str) and sg_id:
                            subgraph_ids.add(sg_id)
                        _collect_graph(sg, depth + 1)
        nodes = graph.get("nodes")
        if isinstance(nodes, list):
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                ntype = node.get("type")
                if not isinstance(ntype, str) or not ntype:
                    continue
                props = node.get("properties") if isinstance(node.get("properties"), dict) else {}
                mode = node.get("mode", 0)
                mode_int = mode if isinstance(mode, int) and not isinstance(mode, bool) else 0
                raw_nodes.append((ntype, mode_int, props.get("cnr_id"), props.get("aux_id")))

    if isinstance(workflow.get("nodes"), list):
        _collect_graph(workflow)
    else:
        for item in workflow.values():
            if isinstance(item, dict) and isinstance(item.get("class_type"), str) and item["class_type"]:
                raw_nodes.append((item["class_type"], 0, None, None))

    plugin_nodes: dict[str, set[str]] = {}
    unresolved_seen: set[tuple[str, str, str]] = set()
    unresolved_nodes: list[dict[str, Any]] = []
    counted_nodes = 0

    for ntype, _mode, cnr_id, aux_id in raw_nodes:
        if ntype in subgraph_ids:
            continue
        counted_nodes += 1
        if ntype in _BUILTIN_VIRTUAL_NODES:
            continue

        # Tier 1: exact runtime node_map from telemetry
        mapped = telemetry_node_map.get(ntype)
        if mapped:
            target = mapped if mapped in known_plugins else plugin_lookup.get(_normalize_alnum(_strip_plugin_decorators(mapped)))
            if target:
                plugin_nodes.setdefault(target, set()).add(ntype)
                continue

        # Tier 2: static properties cnr_id / aux_id (catches frontend virtual nodes like KJNodes GetNode/SetNode & day-1 fallback)
        meta_match = _match_plugin_by_meta(cnr_id, aux_id, plugin_lookup)
        if meta_match:
            plugin_nodes.setdefault(meta_match, set()).add(ntype)
            continue

        # Ignore explicit built-in core nodes
        if isinstance(cnr_id, str) and cnr_id in _BUILTIN_CNR_IDS and not aux_id:
            continue

        # Tier 3: explicitly tagged third-party node not matched to any installed/disabled plugin
        has_third_party_hint = bool(
            (isinstance(cnr_id, str) and cnr_id.strip() and cnr_id.strip() not in _BUILTIN_CNR_IDS)
            or (isinstance(aux_id, str) and aux_id.strip())
        )
        if has_third_party_hint:
            key = (ntype, str(cnr_id or ""), str(aux_id or ""))
            if key not in unresolved_seen:
                unresolved_seen.add(key)
                unresolved_nodes.append(
                    {
                        "type": ntype,
                        "cnr_id": cnr_id if isinstance(cnr_id, str) else None,
                        "aux_id": aux_id if isinstance(aux_id, str) else None,
                    }
                )

    unresolved_nodes.sort(key=lambda item: item["type"])
    return {
        "node_count": counted_nodes,
        "plugins": sorted(plugin_nodes),
        "plugin_nodes": {k: sorted(v) for k, v in sorted(plugin_nodes.items())},
        "unresolved_nodes": unresolved_nodes,
    }


def _strip_manifest_plugin_entry(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep only canonical node_persistence manifest plugin fields."""
    entry = dict(raw)
    for extra_key in ("disabled_at", "disabled_reason", "source_generation", "origin"):
        entry.pop(extra_key, None)
    return entry


def _validate_manifest_doc(doc: Any, *, label: str = "manifest") -> dict[str, Any]:
    if not isinstance(doc, dict) or doc.get("schema") != 1 or not isinstance(doc.get("plugins"), list):
        raise APIError("WORKSPACE_MANIFEST_INVALID", f"Drive 插件清单（{label}）格式无效", 502)
    expected = digest(doc["plugins"])
    if doc.get("generation") != expected:
        raise APIError("WORKSPACE_MANIFEST_INVALID", f"Drive 插件清单（{label}）校验和不一致", 502)
    return doc


def _parse_disabled_doc(doc: Any) -> list[dict[str, Any]]:
    if not isinstance(doc, dict) or doc.get("schema") != 1 or not isinstance(doc.get("plugins"), list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in doc["plugins"]:
        if not isinstance(item, dict):
            continue
        entry = item.get("entry")
        if not isinstance(entry, dict):
            continue
        path = entry.get("path")
        archive = entry.get("archive")
        if not isinstance(path, str) or not path or not isinstance(archive, str) or not _HEX64_RE.fullmatch(archive):
            continue
        if path in seen:
            continue
        seen.add(path)
        out.append(
            {
                "entry": _strip_manifest_plugin_entry(entry),
                "disabled_at": _iso_to_epoch(item.get("disabled_at")),
                "source_generation": item.get("source_generation") if isinstance(item.get("source_generation"), str) else None,
                "origin": item.get("origin") if isinstance(item.get("origin"), str) else "studio_offline",
            }
        )
    out.sort(key=lambda row: row["entry"]["path"])
    return out


class _WorkspaceDrive:
    """Thin Google Drive v3 helper built on DriveStorage for `<native_drive_subdir>/` management."""

    def __init__(
        self,
        storage: DriveStorage,
        owner_id: str,
        *,
        write_guard: Callable[[], None] | None = None,
        native_subdir: str | None = None,
    ):
        self.storage = storage
        self.owner_id = owner_id
        self._write_guard = write_guard
        self.native_subdir = native_drive_subdir(native_subdir)
        self._owner_fid: str | None = None
        self._native_subdir_fid: str | None = None
        self._verified_folders: set[str] = set()
        self._verified_files: set[str] = set()

    def _assert_writable(self) -> None:
        if self._write_guard is not None:
            self._write_guard()

    def _ensure_native_subdir_fid(self) -> str | None:
        if self._native_subdir_fid:
            return self._native_subdir_fid
        owner_fid = self._owner_fid or self.find_owner_folder(create=False)
        if not owner_fid:
            return None
        return self.find_native_subdir_folder(owner_fid, create=False)

    def register_verified_tree(
        self,
        nc_fid: str,
        children_map: dict[str, list[dict[str, Any]]],
    ) -> None:
        if not nc_fid:
            return
        self._native_subdir_fid = nc_fid
        self._verified_folders.add(nc_fid)
        stack = [nc_fid]
        seen: set[str] = {nc_fid}
        while stack:
            cur = stack.pop()
            for child in children_map.get(cur, ()):
                cid = child.get("id")
                if not isinstance(cid, str) or not cid:
                    continue
                if child.get("mimeType") == FOLDER_MIME:
                    self._verified_folders.add(cid)
                    if cid not in seen:
                        seen.add(cid)
                        stack.append(cid)
                else:
                    self._verified_files.add(cid)

    def _assert_parent_in_boundary(self, parent_id: str) -> None:
        if parent_id in self._verified_folders:
            return
        nc_fid = self._ensure_native_subdir_fid()
        assert_drive_write_in_native_subdir(
            self.storage,
            native_subdir_folder_id=nc_fid,
            target_id=parent_id,
            owner_folder_id=self._owner_fid,
            subdir=self.native_subdir,
        )
        self._verified_folders.add(parent_id)

    def _assert_file_in_boundary(self, file_id: str, *, allow_trashed: bool = False) -> None:
        if file_id in self._verified_files:
            return
        nc_fid = self._ensure_native_subdir_fid()
        assert_drive_write_in_native_subdir(
            self.storage,
            native_subdir_folder_id=nc_fid,
            target_id=file_id,
            owner_folder_id=self._owner_fid,
            subdir=self.native_subdir,
            allow_trashed=allow_trashed,
        )
        self._verified_files.add(file_id)

    @contextmanager
    def _guarded_storage(self):
        if self._write_guard is None:
            yield
            return
        prev = getattr(self.storage, "_write_guard", None)
        self.storage._write_guard = self._write_guard
        try:
            yield
        finally:
            self.storage._write_guard = prev

    def prime_token(self) -> None:
        self.storage.google.access_token("drive")

    def find_owner_folder(self, *, create: bool = False) -> str | None:
        if create:
            with self._guarded_storage():
                fid = self.storage._owner_folder()
        else:
            fid = _find_owner_folder_readonly(self.storage, self.owner_id)
        if fid:
            self._owner_fid = fid
        return fid

    def find_native_subdir_folder(self, owner_fid: str, *, create: bool = False) -> str | None:
        if owner_fid:
            self._owner_fid = owner_fid
        fid = self.find_child_folder(owner_fid, self.native_subdir, create=create)
        if fid:
            self._native_subdir_fid = fid
            self._verified_folders.add(fid)
        return fid

    def list_children(self, parent_id: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            params: dict[str, str] = {
                "q": f"'{self.storage._q(parent_id)}' in parents and trashed = false",
                "pageSize": "1000",
                "fields": "nextPageToken,files(id,name,mimeType,size,modifiedTime,parents)",
            }
            if page_token:
                params["pageToken"] = page_token
            response = self.storage._request("GET", self.storage.base_url + "/files", params=params)
            payload = self.storage._ensure_ok(response, "目录列表查询")
            for item in payload.get("files") or []:
                if isinstance(item, dict) and item.get("id"):
                    out.append(item)
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        if parent_id in self._verified_folders:
            for item in out:
                cid = str(item["id"])
                if item.get("mimeType") == FOLDER_MIME:
                    self._verified_folders.add(cid)
                else:
                    self._verified_files.add(cid)
        return out

    def find_child_folder(self, parent_id: str, name: str, *, create: bool = False) -> str | None:
        if create:
            if self._owner_fid and parent_id == self._owner_fid:
                if name != self.native_subdir:
                    raise APIError(
                        "DRIVE_WRITE_BOUNDARY_VIOLATION",
                        f"拒绝在根目录创建非当前原生目录 {name!r}（当前配置：{self.native_subdir}）",
                        403,
                    )
            else:
                self._assert_parent_in_boundary(parent_id)
            with self._guarded_storage():
                fid = self.storage._folder(name, parent_id)
        else:
            fid = self.storage._find_folder(name, parent_id)
        if fid:
            if self._owner_fid and parent_id == self._owner_fid and name == self.native_subdir:
                self._native_subdir_fid = fid
                self._verified_folders.add(fid)
            elif parent_id in self._verified_folders:
                self._verified_folders.add(fid)
        return fid

    def find_folder_path(self, root_id: str, parts: tuple[str, ...], *, create: bool = False) -> str | None:
        cur = root_id
        for part in parts:
            nxt = self.find_child_folder(cur, part, create=create)
            if not nxt:
                return None
            cur = nxt
        return cur

    def find_files_by_name(self, parent_id: str, name: str) -> list[dict[str, Any]]:
        q = (
            f"name = '{self.storage._q(name)}' and mimeType != '{FOLDER_MIME}' "
            f"and trashed = false and '{self.storage._q(parent_id)}' in parents"
        )
        response = self.storage._request(
            "GET",
            self.storage.base_url + "/files",
            params={"q": q, "pageSize": "20", "fields": "files(id,name,mimeType,size,modifiedTime,parents)"},
        )
        payload = self.storage._ensure_ok(response, "文件查询")
        files = [item for item in (payload.get("files") or []) if isinstance(item, dict) and item.get("id")]
        files.sort(key=lambda item: _iso_to_epoch(item.get("modifiedTime")) or 0.0, reverse=True)
        if parent_id in self._verified_folders:
            for item in files:
                self._verified_files.add(str(item["id"]))
        return files

    def download_bytes(self, file_id: str, *, max_bytes: int = MAX_WORKFLOW_JSON_BYTES, known_size: int | None = None) -> bytes:
        if known_size is not None and known_size > max_bytes:
            raise APIError("WORKSPACE_FILE_TOO_LARGE", f"文件超过大小上限（{max_bytes // (1024 * 1024)} MiB）", 413)
        token = self.storage.google.access_token("drive")
        url = self.storage.base_url + f"/files/{file_id}"
        for attempt in range(2):
            headers = {"Authorization": "Bearer " + token, "Accept": "application/octet-stream"}
            buf = bytearray()
            try:
                with self.storage.client.stream("GET", url, params={"alt": "media"}, headers=headers) as response:
                    if response.status_code == 401 and attempt == 0:
                        try:
                            refreshed = self.storage.google.access_token("drive", failed_token=token)
                        except TypeError:
                            refreshed = None
                        if isinstance(refreshed, str) and refreshed and refreshed != token:
                            token = refreshed
                            continue
                    if response.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                        time.sleep(0.3)
                        continue
                    if response.status_code < 200 or response.status_code >= 300:
                        raise DriveError(f"Drive 文件下载失败（HTTP {response.status_code}）")
                    cl_raw = response.headers.get("content-length")
                    if cl_raw is not None:
                        try:
                            if int(cl_raw) > max_bytes:
                                raise APIError("WORKSPACE_FILE_TOO_LARGE", f"文件超过大小上限（{max_bytes // (1024 * 1024)} MiB）", 413)
                        except ValueError:
                            pass
                    for chunk in response.iter_bytes(65536):
                        if not chunk:
                            continue
                        buf.extend(chunk)
                        if len(buf) > max_bytes:
                            raise APIError("WORKSPACE_FILE_TOO_LARGE", f"文件超过大小上限（{max_bytes // (1024 * 1024)} MiB）", 413)
                    return bytes(buf)
            except APIError:
                raise
            except DriveError:
                raise
            except Exception as exc:
                if attempt == 0:
                    time.sleep(0.3)
                    continue
                raise DriveError("Drive 文件下载连接失败") from exc
        raise DriveError("Drive 文件下载失败")

    def download_json(self, file_id: str, *, max_bytes: int = MAX_WORKFLOW_JSON_BYTES, known_size: int | None = None) -> Any:
        raw = self.download_bytes(file_id, max_bytes=max_bytes, known_size=known_size)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("JSON 解析失败") from exc

    def write_json_inplace(self, parent_id: str, name: str, payload: dict[str, Any]) -> str:
        """Update existing Drive file in place (preventing duplicate same-name files) or create atomically."""
        self._assert_writable()
        self._assert_parent_in_boundary(parent_id)
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        existing = self.find_files_by_name(parent_id, name)
        if existing:
            primary_id = existing[0]["id"]
            response = self.storage._request(
                "PATCH",
                self.storage.upload_url + f"/files/{primary_id}",
                params={"uploadType": "media", "fields": "id,name,size,modifiedTime"},
                content=raw,
                headers={"Content-Type": "application/json; charset=utf-8"},
                retryable=True,
                before_attempt=self._write_guard,
            )
            self.storage._ensure_ok(response, f"更新文件 {name}")
            # Clean up any legacy duplicate files with the exact same name in this folder.
            for dup in existing[1:]:
                try:
                    self.trash_file(dup["id"])
                except (DriveError, GoogleError):
                    pass
            return primary_id

        boundary = "studio-ws-" + uuid.uuid4().hex
        meta_bytes = json.dumps(
            {"name": name, "parents": [parent_id], "mimeType": "application/json"},
            ensure_ascii=False,
        ).encode("utf-8")
        body = (
            f"--{boundary}\r\n"
            f"Content-Type: application/json; charset=UTF-8\r\n\r\n"
        ).encode("utf-8") + meta_bytes + (
            f"\r\n--{boundary}\r\n"
            f"Content-Type: application/json; charset=UTF-8\r\n\r\n"
        ).encode("utf-8") + raw + f"\r\n--{boundary}--\r\n".encode("utf-8")
        response = self.storage._request(
            "POST",
            self.storage.upload_url + "/files",
            params={"uploadType": "multipart", "fields": "id,name,size,modifiedTime"},
            content=body,
            headers={"Content-Type": f"multipart/related; boundary={boundary}"},
            retryable=False,
            before_attempt=self._write_guard,
        )
        created = self.storage._ensure_ok(response, f"创建文件 {name}")
        file_id = created.get("id")
        if not isinstance(file_id, str) or not file_id:
            raise DriveError(f"Drive 创建文件 {name} 响应无效")
        self._verified_files.add(file_id)
        return file_id

    def move_file(self, file_id: str, src_parent: str, dst_parent: str) -> None:
        self._assert_parent_in_boundary(src_parent)
        self._assert_parent_in_boundary(dst_parent)
        self._assert_file_in_boundary(file_id)
        response = self.storage._request(
            "PATCH",
            self.storage.base_url + f"/files/{file_id}",
            params={"addParents": dst_parent, "removeParents": src_parent, "fields": "id,parents"},
            json_body={},
            retryable=False,
            before_attempt=self._write_guard,
        )
        self.storage._ensure_ok(response, "移动工作流文件")

    def restore_move(self, file_id: str, name: str, src_parent: str, dst_parent: str) -> None:
        if not any(item["id"] == file_id for item in self.find_files_by_name(src_parent, name)):
            self.move_file(file_id, dst_parent, src_parent)

    def trash_file(self, file_id: str, *, trashed: bool = True) -> None:
        self._assert_file_in_boundary(file_id, allow_trashed=not trashed)
        response = self.storage._request(
            "PATCH",
            self.storage.base_url + f"/files/{file_id}",
            params={"fields": "id,trashed"},
            json_body={"trashed": trashed},
            retryable=True,
            before_attempt=self._write_guard,
        )
        self.storage._ensure_ok(response, "移入回收站" if trashed else "从回收站恢复")

    def restore_json(self, parent_id: str, name: str, previous: dict[str, Any] | None) -> None:
        existing = self.find_files_by_name(parent_id, name)
        if previous is None:
            for item in existing:
                self.trash_file(item["id"])
            return
        needs_write = True
        if existing:
            try:
                needs_write = self.download_json(existing[0]["id"]) != previous
            except (ValueError, APIError):
                needs_write = True
        if needs_write:
            self.write_json_inplace(parent_id, name, previous)

    def delete_file_permanent(self, file_id: str) -> None:
        self._assert_file_in_boundary(file_id, allow_trashed=True)
        response = self.storage._request(
            "DELETE",
            self.storage.base_url + f"/files/{file_id}",
            retryable=False,
            before_attempt=self._write_guard,
        )
        if response.status_code in {200, 204, 404}:
            return
        raise DriveError(f"Drive 删除文件失败（HTTP {response.status_code}）")

    def locate_workflow_file(self, root_folder_id: str, relpath: str) -> tuple[dict[str, Any], str] | None:
        parts = relpath.split("/")
        cur = root_folder_id
        for folder_name in parts[:-1]:
            cur = self.find_child_folder(cur, folder_name, create=False)
            if not cur:
                return None
        matches = self.find_files_by_name(cur, parts[-1])
        if not matches:
            return None
        return matches[0], cur


def _preferred_native_drive_account(repo, owner_id: str) -> str | None:
    """Prefer the Drive account used by the latest native ComfyUI lease/job when no explicit account is requested."""
    try:
        leases = [row for row in repo.list("leases", owner_id) if row.get("native_comfy")]
    except Exception:
        leases = []
    if leases:
        leases.sort(
            key=lambda row: _iso_to_epoch(row.get("updated_at") or row.get("created_at")) or float(row.get("created_epoch") or 0.0),
            reverse=True,
        )
        for row in leases:
            acc = native.resolve_lease_drive_account_id(repo, owner_id, lease=row)
            if isinstance(acc, str) and acc.strip():
                return acc.strip()
    try:
        jobs = [row for row in repo.list("jobs", owner_id) if (row.get("snapshot") or {}).get("native_comfy")]
    except Exception:
        jobs = []
    if jobs:
        jobs.sort(
            key=lambda row: _iso_to_epoch(row.get("updated_at") or row.get("created_at")) or 0.0,
            reverse=True,
        )
        for row in jobs:
            acc = row.get("drive_account_id") or row.get("account_id")
            if isinstance(acc, str) and acc.strip():
                return acc.strip()
    return None


def _resolve_explicit_drive_account(repo, owner_id: str, account_id: str) -> tuple[str, str]:
    """Strictly resolve an explicitly requested account's configured Drive source without cross-account fallback."""
    from .accounts import AccountService

    accounts = AccountService(repo, owner_id)
    account_list = accounts.list()
    by_id = {row["account_id"]: row for row in account_list}
    if account_id not in by_id:
        raise APIError("ACCOUNT_NOT_FOUND", f"指定的 Google 账号不存在：{account_id}", 404)
    resolved = accounts.resolve_drive_account_id(account_id)
    target = by_id.get(resolved or "")
    if not target or not (target.get("authorization") or {}).get("drive", {}).get("connected"):
        raise APIError("ACCOUNT_DRIVE_UNAVAILABLE", "指定账号未连接 Google Drive，已拒绝回退到其他账号", 409)
    return target["account_id"], target.get("alias") or target["account_id"]


def _open_drive(
    repo,
    owner_id: str,
    drive: DriveStorage | None = None,
    *,
    account_id: str | None = None,
) -> tuple[DriveStorage | None, bool, str | None, str | None]:
    if drive is not None:
        return drive, False, drive.account_id, drive.account_id or "默认 Drive 账号"
    if account_id is not None:
        explicit = account_id.strip() if isinstance(account_id, str) else ""
        if not explicit:
            raise APIError("WORKSPACE_INVALID_INPUT", "account_id 格式无效", 422)
        resolved_account_id, account_alias = _resolve_explicit_drive_account(repo, owner_id, explicit)
    else:
        preferred = _preferred_native_drive_account(repo, owner_id)
        resolved_account_id, account_alias = resolve_owner_drive_account(repo, owner_id, preferred_account_id=preferred)
        if resolved_account_id is None and account_alias is None:
            return None, False, None, None
    storage = DriveStorage(
        {"id": "native-workspace", "owner_id": owner_id},
        repo,
        account_id=resolved_account_id,
    )
    return storage, True, resolved_account_id, account_alias


_default_open_drive = _open_drive


def _open_drive_for(
    repo,
    owner_id: str,
    drive: DriveStorage | None = None,
    *,
    account_id: str | None = None,
) -> tuple[DriveStorage | None, bool, str | None, str | None]:
    if _open_drive is not _default_open_drive and account_id is None:
        return _open_drive(repo, owner_id, drive=drive)
    return _open_drive(repo, owner_id, drive=drive, account_id=account_id)


class _WorkspaceWriteLease:
    """Active offline write lock lease with background heartbeat renewal and fail-closed mutation fencing."""

    def __init__(
        self,
        repo,
        owner_id: str,
        lock_id: str,
        *,
        ttl_seconds: float = native.WORKSPACE_WRITE_LOCK_TTL_SECONDS,
        renew_interval: float | None = None,
        busy_retry_interval: float = 1.0,
    ):
        self.repo = repo
        self.owner_id = owner_id
        self.lock_id = lock_id
        self.ttl_seconds = float(ttl_seconds)
        self._interval = float(renew_interval) if renew_interval is not None else max(1.0, min(25.0, self.ttl_seconds / 3.0))
        self._busy_retry_interval = max(0.05, float(busy_retry_interval))
        self._state_lock = threading.Lock()
        self._expires_at = time.time() + self.ttl_seconds
        self._stop = threading.Event()
        self._lost = threading.Event()
        self._thread = threading.Thread(target=self._heartbeat_loop, name="workspace-lock-renew", daemon=True)
        self._thread.start()

    def record_expiry(self, new_exp: float) -> None:
        with self._state_lock:
            self._expires_at = max(self._expires_at, new_exp)

    def is_locally_expired(self) -> bool:
        with self._state_lock:
            return time.time() >= self._expires_at

    def mark_lost(self) -> None:
        self._lost.set()

    def _heartbeat_loop(self) -> None:
        wait_for = self._interval
        while not self._stop.wait(wait_for):
            try:
                status, new_exp = native.renew_workspace_write_lock_status(
                    self.repo,
                    self.owner_id,
                    self.lock_id,
                    ttl_seconds=self.ttl_seconds,
                    timeout=0.5,
                )
            except Exception:
                status, new_exp = "busy", None
            if status == "renewed" and new_exp is not None:
                self.record_expiry(new_exp)
                wait_for = self._interval
            elif status == "lost":
                self.mark_lost()
                return
            else:
                # Transient dispatch_lock contention: do NOT declare the lease lost while
                # its known TTL has not yet expired; retry promptly instead.
                if self.is_locally_expired():
                    self.mark_lost()
                    return
                wait_for = self._busy_retry_interval

    def ensure_held(self) -> None:
        if self._lost.is_set():
            raise APIError("NATIVE_WORKSPACE_LOCK_LOST", "离线工作区写锁已失效或原生实例已启动，已中止后续写入", 409)
        status, new_exp = native.renew_workspace_write_lock_status(
            self.repo,
            self.owner_id,
            self.lock_id,
            ttl_seconds=self.ttl_seconds,
            timeout=2.0,
        )
        if status == "renewed" and new_exp is not None:
            self.record_expiry(new_exp)
            return
        if status == "lost":
            self.mark_lost()
            raise APIError("NATIVE_WORKSPACE_LOCK_LOST", "离线工作区写锁已失效或原生实例已启动，已中止后续写入", 409)
        # Transient dispatch_lock contention: fail closed for this attempt without falsely
        # marking an unexpired lease permanently lost (allowing safe rollback if lock clears).
        if self.is_locally_expired():
            self.mark_lost()
            raise APIError("NATIVE_WORKSPACE_LOCK_LOST", "离线工作区写锁已过期，已中止后续写入", 409)
        raise APIError("SCHEDULER_BUSY", "调度锁短暂繁忙，无法复核写锁状态，请稍后重试", 503, True)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


@contextmanager
def _offline_write_guard(repo, owner_id: str, *, reason: str):
    lock_id = native.acquire_workspace_write_lock(repo, owner_id, reason=reason)
    lease = _WorkspaceWriteLease(repo, owner_id, lock_id)
    try:
        yield lease
    finally:
        lease.close()
        native.release_workspace_write_lock(repo, owner_id, lock_id)


@contextmanager
def _drive_changes():
    undo: list[Callable[[], None]] = []
    try:
        yield undo
    except Exception as exc:
        if isinstance(exc, APIError) and exc.code == "NATIVE_WORKSPACE_LOCK_LOST":
            raise
        rollback_failed = False
        for restore in reversed(undo):
            try:
                restore()
            except Exception:
                log.exception("Could not roll back offline workspace write")
                rollback_failed = True
        if rollback_failed:
            raise APIError("WORKSPACE_ROLLBACK_FAILED", "Drive 写入失败且未能完全撤销，请刷新工作区核对文件状态", 502)
        raise


def _tree_find_child(children_map: dict[str, list[dict[str, Any]]], parent_id: str, name: str, *, is_folder: bool) -> dict[str, Any] | None:
    matches = []
    for item in children_map.get(parent_id, ()):
        if item.get("name") != name:
            continue
        mime = str(item.get("mimeType") or "")
        if is_folder and mime == FOLDER_MIME:
            matches.append(item)
        elif not is_folder and mime != FOLDER_MIME:
            matches.append(item)
    if not matches:
        return None
    matches.sort(key=lambda row: _iso_to_epoch(row.get("modifiedTime")) or 0.0, reverse=True)
    return matches[0]


def _tree_walk_json(children_map: dict[str, list[dict[str, Any]]], root_id: str | None) -> list[dict[str, Any]]:
    if not root_id:
        return []
    results: list[dict[str, Any]] = []
    seen_folders: set[str] = set()

    def _walk(fid: str, prefix: str) -> None:
        if fid in seen_folders:
            return
        seen_folders.add(fid)
        items = sorted(children_map.get(fid, ()), key=lambda x: str(x.get("name") or ""))
        for item in items:
            iid = str(item.get("id") or "")
            name = str(item.get("name") or "")
            mime = str(item.get("mimeType") or "")
            if not iid or not name:
                continue
            if mime == FOLDER_MIME:
                _walk(iid, f"{prefix}{name}/")
            elif name.lower().endswith(".json"):
                results.append(
                    {
                        "id": iid,
                        "path": f"{prefix}{name}",
                        "parent_id": fid,
                        "size_bytes": _int_or_zero(item.get("size")),
                        "modified_at": _iso_to_epoch(item.get("modifiedTime")),
                    }
                )

    _walk(root_id, "")
    return results


def _read_plugins_bundle(
    wdrive: _WorkspaceDrive,
    children_map: dict[str, list[dict[str, Any]]],
    plugins_fid: str | None,
    saved_settings: dict[str, Any],
    *,
    strict: bool = False,
    strict_core: bool = False,
    allow_saved_fallback: bool = True,
) -> dict[str, Any]:
    require_core = strict or strict_core
    head_file: dict[str, Any] | None = None
    history_files_present = False
    head_manifest: dict[str, Any] | None = None
    pending_manifest: dict[str, Any] | None = None
    disabled_entries: list[dict[str, Any]] = []
    objects_map: dict[str, dict[str, Any]] = {}  # sha256 -> {id, name, size_bytes, modified_at, duplicates}
    history_entries: list[dict[str, Any]] = []

    if plugins_fid:
        wdrive.prime_token()
        head_file = _tree_find_child(children_map, plugins_fid, "head.json", is_folder=False)
        pending_file = _tree_find_child(children_map, plugins_fid, "pending.json", is_folder=False)
        disabled_file = _tree_find_child(children_map, plugins_fid, "disabled.json", is_folder=False)

        objects_dir = _tree_find_child(children_map, plugins_fid, "objects", is_folder=True)
        if objects_dir:
            for item in children_map.get(objects_dir["id"], ()):
                name = str(item.get("name") or "")
                if not name.endswith(".tar.gz"):
                    continue
                sha = name[: -len(".tar.gz")]
                if not _HEX64_RE.fullmatch(sha):
                    continue
                size_bytes = _int_or_zero(item.get("size"))
                if item.get("size") is not None and size_bytes <= 0:
                    continue
                entry = {
                    "id": str(item["id"]),
                    "name": name,
                    "sha256": sha,
                    "size_bytes": size_bytes,
                    "modified_at": _iso_to_epoch(item.get("modifiedTime")),
                }
                if sha not in objects_map:
                    objects_map[sha] = {**entry, "duplicate_ids": []}
                else:
                    objects_map[sha]["duplicate_ids"].append(entry["id"])

        def _safe_load(file_meta: dict[str, Any] | None, *, fail_fast: bool = False) -> Any:
            if not file_meta:
                return None
            try:
                return wdrive.download_json(file_meta["id"], max_bytes=4 * 1024 * 1024, known_size=_int_or_zero(file_meta.get("size")))
            except Exception as exc:
                if fail_fast:
                    raise APIError("WORKSPACE_MANIFEST_UNREADABLE", f"无法读取 Drive 插件清单：{file_meta['name']}", 502) from exc
                return None

        def _verify_manifest(doc: Any, meta: dict[str, Any]) -> None:
            label = meta["name"]
            manifest = _validate_manifest_doc(doc, label=label)
            if any(
                not isinstance(plugin, dict)
                or not isinstance(plugin.get("archive"), str)
                or not _HEX64_RE.fullmatch(plugin["archive"])
                for plugin in manifest["plugins"]
            ):
                raise APIError("WORKSPACE_MANIFEST_INVALID", f"Drive 插件清单（{label}）包含无效归档", 502)

        with ThreadPoolExecutor(max_workers=4) as pool:
            f_head = pool.submit(_safe_load, head_file, fail_fast=require_core)
            f_pending = pool.submit(_safe_load, pending_file, fail_fast=require_core)
            f_disabled = pool.submit(_safe_load, disabled_file, fail_fast=require_core)
            raw_head = f_head.result()
            raw_pending = f_pending.result()
            raw_disabled = f_disabled.result()

        if isinstance(raw_head, dict) and raw_head.get("schema") == 1 and isinstance(raw_head.get("plugins"), list):
            head_manifest = raw_head
        if isinstance(raw_pending, dict) and raw_pending.get("schema") == 1 and isinstance(raw_pending.get("plugins"), list):
            pending_manifest = raw_pending
        disabled_entries = _parse_disabled_doc(raw_disabled)
        if require_core:
            if head_file:
                _verify_manifest(raw_head, head_file)
            if pending_file:
                _verify_manifest(raw_pending, pending_file)
            if disabled_file and (
                not isinstance(raw_disabled, dict) or raw_disabled.get("schema") != 1
                or not isinstance(raw_disabled.get("plugins"), list)
                or len(disabled_entries) != len(raw_disabled["plugins"])
            ):
                raise APIError("WORKSPACE_MANIFEST_INVALID", "Drive 插件清单（disabled.json）格式无效", 502)

        history_dir = _tree_find_child(children_map, plugins_fid, "history", is_folder=True)
        if history_dir:
            hist_files = [
                item
                for item in children_map.get(history_dir["id"], ())
                if str(item.get("name") or "").endswith(".json")
                and _HEX64_RE.fullmatch(str(item.get("name") or "")[: -len(".json")])
            ]
            hist_files.sort(key=lambda row: _iso_to_epoch(row.get("modifiedTime")) or 0.0, reverse=True)
            to_fetch = hist_files[:MAX_HISTORY_ENTRIES]
            history_files_present = bool(to_fetch)

            def _load_hist(meta: dict[str, Any]) -> dict[str, Any] | None:
                gen = str(meta["name"])[: -len(".json")]
                hist_key = (wdrive.owner_id, str(wdrive.storage.account_id or "default"), gen, wdrive.native_subdir)
                with _HISTORY_CACHE_LOCK:
                    cached = _HISTORY_JSON_CACHE.get(hist_key)
                if cached is not None and not strict:
                    return cached
                doc = _safe_load(meta, fail_fast=strict)
                if strict:
                    _verify_manifest(doc, meta)
                    if doc["generation"] != gen:
                        raise APIError("WORKSPACE_MANIFEST_INVALID", f"Drive 历史清单（{meta['name']}）校验和不一致", 502)
                if isinstance(doc, dict) and doc.get("schema") == 1 and isinstance(doc.get("plugins"), list):
                    if not doc.get("backed_up_at"):
                        doc = {**doc, "backed_up_at": _iso_to_epoch(meta.get("modifiedTime")) or 0.0}
                    with _HISTORY_CACHE_LOCK:
                        _HISTORY_JSON_CACHE[hist_key] = doc
                    return doc
                return None

            with ThreadPoolExecutor(max_workers=6) as pool:
                for loaded in pool.map(_load_hist, to_fetch):
                    if loaded is not None:
                        history_entries.append(loaded)

    if allow_saved_fallback:
        # Only fall back to account-scoped VPS cache when Drive has corresponding files whose
        # non-strict download transiently failed — never fabricate manifests on an empty Drive.
        if head_file is not None and head_manifest is None and isinstance(saved_settings.get("manifest"), dict):
            head_manifest = saved_settings["manifest"]
        if history_files_present and not history_entries and isinstance(saved_settings.get("history"), list):
            history_entries = [h for h in saved_settings["history"] if isinstance(h, dict) and isinstance(h.get("plugins"), list)]

    # Deduplicate history by generation and sort newest first
    dedup_hist: dict[str, dict[str, Any]] = {}
    for h in history_entries:
        gen = h.get("generation")
        if isinstance(gen, str) and _HEX64_RE.fullmatch(gen):
            if gen not in dedup_hist or float(h.get("backed_up_at") or 0) > float(dedup_hist[gen].get("backed_up_at") or 0):
                dedup_hist[gen] = h
    sorted_history = sorted(dedup_hist.values(), key=lambda item: float(item.get("backed_up_at") or 0.0), reverse=True)[:MAX_HISTORY_ENTRIES]

    effective_manifest = pending_manifest or head_manifest or {"schema": 1, "plugins": [], "generation": digest([])}
    return {
        "head": head_manifest,
        "pending": pending_manifest,
        "effective": effective_manifest,
        "disabled": disabled_entries,
        "history": sorted_history,
        "objects": objects_map,
    }


def _compute_orphan_objects(
    bundle: dict[str, Any],
    *,
    keep_history: int = DEFAULT_KEEP_HISTORY,
) -> dict[str, Any]:
    keep = max(1, min(int(keep_history), MAX_HISTORY_ENTRIES))
    protected: set[str] = set()
    for manifest in (bundle.get("head"), bundle.get("pending"), bundle.get("effective")):
        if isinstance(manifest, dict):
            for p in manifest.get("plugins") or []:
                if isinstance(p, dict) and isinstance(p.get("archive"), str):
                    protected.add(p["archive"])
    for d in bundle.get("disabled") or []:
        arch = (d.get("entry") or {}).get("archive")
        if isinstance(arch, str):
            protected.add(arch)
    for h in (bundle.get("history") or [])[:keep]:
        for p in h.get("plugins") or []:
            if isinstance(p, dict) and isinstance(p.get("archive"), str):
                protected.add(p["archive"])

    objects_map: dict[str, dict[str, Any]] = bundle.get("objects") or {}
    orphan_items = []
    protected_bytes = 0
    for sha, meta in sorted(objects_map.items()):
        if sha in protected:
            protected_bytes += meta["size_bytes"]
        else:
            orphan_items.append(
                {
                    "id": meta["id"],
                    "sha256": sha,
                    "name": meta["name"],
                    "size_bytes": meta["size_bytes"],
                    "modified_at": meta["modified_at"],
                    "duplicate_ids": meta.get("duplicate_ids") or [],
                }
            )
    orphan_items.sort(key=lambda item: item["size_bytes"], reverse=True)
    return {
        "keep_history": keep,
        "total_objects_count": len(objects_map),
        "total_objects_bytes": sum(m["size_bytes"] for m in objects_map.values()),
        "protected_count": len(objects_map) - len(orphan_items),
        "protected_bytes": protected_bytes,
        "orphan_count": len(orphan_items),
        "orphan_bytes": sum(item["size_bytes"] for item in orphan_items),
        "items": orphan_items,
    }


def _read_env_caches(
    wdrive: _WorkspaceDrive,
    children_map: dict[str, list[dict[str, Any]]],
    env_cache_fid: str | None,
) -> list[dict[str, Any]]:
    if not env_cache_fid:
        return []
    by_key: dict[str, dict[str, Any]] = {}
    for item in children_map.get(env_cache_fid, ()):
        name = str(item.get("name") or "")
        iid = str(item.get("id") or "")
        if not iid:
            continue
        if name.endswith(".tar.gz"):
            key = name[: -len(".tar.gz")]
            slot = by_key.setdefault(key, {"key": key, "tar_files": [], "meta_files": []})
            slot["tar_files"].append(item)
        elif name.endswith(".meta.json"):
            key = name[: -len(".meta.json")]
            slot = by_key.setdefault(key, {"key": key, "tar_files": [], "meta_files": []})
            slot["meta_files"].append(item)

    wdrive.prime_token()

    def _hydrate(slot: dict[str, Any]) -> dict[str, Any]:
        key = slot["key"]
        tar_files = sorted(slot["tar_files"], key=lambda r: _iso_to_epoch(r.get("modifiedTime")) or 0.0, reverse=True)
        meta_files = sorted(slot["meta_files"], key=lambda r: _iso_to_epoch(r.get("modifiedTime")) or 0.0, reverse=True)
        tar_primary = tar_files[0] if tar_files else None
        meta_primary = meta_files[0] if meta_files else None

        meta_doc: dict[str, Any] = {}
        if meta_primary:
            try:
                parsed = wdrive.download_json(meta_primary["id"], max_bytes=2 * 1024 * 1024)
                if isinstance(parsed, dict):
                    meta_doc = parsed
            except Exception:
                meta_doc = {}

        size_bytes = _int_or_zero(tar_primary.get("size")) if tar_primary else _int_or_zero(meta_doc.get("size"))
        schema = meta_doc.get("schema")
        if not isinstance(schema, int):
            m = re.match(r"^native-env-v(\d+)-", key)
            schema = int(m.group(1)) if m else None
        spec = meta_doc.get("spec") if isinstance(meta_doc.get("spec"), dict) else {}
        created_at = (
            _iso_to_epoch(meta_doc.get("created_at"))
            or (_iso_to_epoch(tar_primary.get("modifiedTime")) if tar_primary else None)
            or (_iso_to_epoch(meta_primary.get("modifiedTime")) if meta_primary else None)
        )
        complete = bool(tar_primary and meta_primary)
        flags: list[str] = []
        if not complete:
            flags.append("incomplete")
        if schema is not None and schema < CURRENT_ENV_CACHE_SCHEMA:
            flags.append("legacy_schema")
        if size_bytes > ENV_CACHE_OVERSIZED_BYTES:
            flags.append("oversized")
        if len(tar_files) > 1 or len(meta_files) > 1:
            flags.append("duplicate_files")

        return {
            "key": key,
            "schema": schema,
            "size_bytes": size_bytes,
            "created_at": created_at,
            "complete": complete,
            "flags": flags,
            "comfy_commit": spec.get("comfy_commit"),
            "python": spec.get("python"),
            "gpu_tag": spec.get("gpu_tag") or spec.get("gpu"),
            "added_count": meta_doc.get("added_count"),
            "overlay_count": meta_doc.get("overlay_count"),
            "file_ids": [str(f["id"]) for f in [*tar_files, *meta_files]],
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        caches = list(pool.map(_hydrate, by_key.values()))
    caches.sort(key=lambda item: float(item.get("created_at") or 0.0), reverse=True)
    return caches


def _studio_published_workflows(
    repo,
    owner_id: str,
    *,
    telemetry_node_map: dict[str, str],
    plugin_lookup: dict[str, str],
    known_plugins: set[str],
) -> list[dict[str, Any]]:
    # Creation Mode published workflows were removed in the Native-unified refactor.
    return []


def _scan_drive_workflows(
    wdrive: _WorkspaceDrive,
    children_map: dict[str, list[dict[str, Any]]],
    native_comfy_fid: str | None,
    *,
    telemetry_node_map: dict[str, str],
    plugin_lookup: dict[str, str],
    known_plugins: set[str],
    strict_drive_errors: bool = False,
    cached_files: dict[str, dict[str, Any]] | None = None,
    out_cache_files: dict[str, dict[str, Any]] | None = None,
    out_warmup_docs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    if not native_comfy_fid:
        return {"active": [], "archived": [], "warmup": []}

    user_dir = _tree_find_child(children_map, native_comfy_fid, "user", is_folder=True)
    default_dir = _tree_find_child(children_map, user_dir["id"], "default", is_folder=True) if user_dir else None
    comfy_wf_dir = _tree_find_child(children_map, default_dir["id"], "workflows", is_folder=True) if default_dir else None
    archived_dir = _tree_find_child(children_map, native_comfy_fid, "workflows-archived", is_folder=True)
    warmup_dir = _tree_find_child(children_map, native_comfy_fid, "warmup", is_folder=True)

    tasks: list[tuple[str, dict[str, Any]]] = []
    for meta in _tree_walk_json(children_map, comfy_wf_dir["id"] if comfy_wf_dir else None):
        tasks.append(("comfy", meta))
    for meta in _tree_walk_json(children_map, archived_dir["id"] if archived_dir else None):
        tasks.append(("archived", meta))
    for meta in _tree_walk_json(children_map, warmup_dir["id"] if warmup_dir else None):
        tasks.append(("warmup", meta))

    if not tasks:
        return {"active": [], "archived": [], "warmup": []}

    plugin_sig = digest({"plugins": sorted(known_plugins), "node_map": telemetry_node_map})
    cache_lookup = cached_files if isinstance(cached_files, dict) else {}

    cached_results: list[tuple[str, dict[str, Any]]] = []
    miss_tasks: list[tuple[str, dict[str, Any]]] = []

    for source, meta in tasks:
        fid = str(meta.get("id") or "")
        cached = cache_lookup.get(fid)
        if (
            isinstance(cached, dict)
            and cached.get("parse_error") is None
            and meta.get("modified_at") is not None
            and cached.get("modified_at") == meta.get("modified_at")
            and cached.get("size_bytes") == meta.get("size_bytes")
            and cached.get("plugin_signature") == plugin_sig
        ):
            fp = cached.get("fingerprint")
            wf_uuid = cached.get("workflow_uuid")
            api_fp = cached.get("api_fingerprint")
            item = {
                "id": fid,
                "source": source,
                "path": meta["path"],
                "size_bytes": meta["size_bytes"],
                "modified_at": meta["modified_at"],
                "node_count": int(cached.get("node_count") or 0),
                "plugins": list(cached.get("plugins") or []),
                "plugin_nodes": dict(cached.get("plugin_nodes") or {}),
                "unresolved_nodes": list(cached.get("unresolved_nodes") or []),
                **({"fingerprint": fp} if isinstance(fp, dict) else {}),
                **({"workflow_uuid": wf_uuid} if isinstance(wf_uuid, str) and wf_uuid else {}),
                **({"api_fingerprint": api_fp} if isinstance(api_fp, str) and api_fp else {}),
                "parse_error": None,
            }
            cached_results.append((source, item))
            if out_cache_files is not None and len(out_cache_files) < MAX_PERSISTED_WORKFLOW_FILES:
                out_cache_files[fid] = cached
        else:
            miss_tasks.append((source, meta))

    def _inspect(pair: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
        from app import native_api

        from .model_dependencies import _is_api_prompt_graph, _is_visual_workflow
        from .workflow_lint import extract_workflow_fingerprint

        source, meta = pair
        parse_error: str | None = None
        deps = {"node_count": 0, "plugins": [], "plugin_nodes": {}, "unresolved_nodes": []}
        fingerprint: dict[str, Any] | None = None
        workflow_uuid: str | None = None
        api_fingerprint: str | None = None
        warmup_api_doc: dict[str, Any] | None = None
        try:
            doc = wdrive.download_json(meta["id"], max_bytes=MAX_WORKFLOW_JSON_BYTES, known_size=meta["size_bytes"])
            deps = extract_workflow_dependencies(
                doc,
                telemetry_node_map=telemetry_node_map,
                plugin_lookup=plugin_lookup,
                known_plugins=known_plugins,
            )
            fingerprint = extract_workflow_fingerprint(doc)
            if isinstance(doc, dict):
                raw_id = doc.get("id")
                if isinstance(raw_id, str) and 4 <= len(raw_id.strip()) <= 128:
                    workflow_uuid = raw_id.strip()
                api_candidate: dict[str, Any] | None = None
                if _is_api_prompt_graph(doc) and not _is_visual_workflow(doc):
                    api_candidate = doc
                elif isinstance(doc.get("prompt"), dict) and _is_api_prompt_graph(doc["prompt"]):
                    api_candidate = doc["prompt"]
                if api_candidate is not None:
                    api_fingerprint = native_api.workflow_switch_fingerprint(api_candidate)
                    if source == "warmup":
                        warmup_api_doc = api_candidate
        except APIError as exc:
            parse_error = exc.message
        except (DriveError, GoogleError):
            if strict_drive_errors:
                raise
            parse_error = "工作流 JSON 解析失败"
        except Exception:
            parse_error = "工作流 JSON 解析失败"
        item = {
            "id": meta["id"],
            "source": source,
            "path": meta["path"],
            "size_bytes": meta["size_bytes"],
            "modified_at": meta["modified_at"],
            "node_count": deps["node_count"],
            "plugins": deps["plugins"],
            "plugin_nodes": deps["plugin_nodes"],
            "unresolved_nodes": deps["unresolved_nodes"],
            **({"fingerprint": fingerprint} if fingerprint is not None else {}),
            **({"workflow_uuid": workflow_uuid} if workflow_uuid else {}),
            **({"api_fingerprint": api_fingerprint} if api_fingerprint else {}),
            "parse_error": parse_error,
        }
        cache_entry = (
            {
                "modified_at": meta["modified_at"],
                "size_bytes": meta["size_bytes"],
                "plugin_signature": plugin_sig,
                "node_count": deps["node_count"],
                "plugins": deps["plugins"],
                "plugin_nodes": deps["plugin_nodes"],
                "unresolved_nodes": deps["unresolved_nodes"],
                **({"fingerprint": fingerprint} if fingerprint is not None else {}),
                **({"workflow_uuid": workflow_uuid} if workflow_uuid else {}),
                **({"api_fingerprint": api_fingerprint} if api_fingerprint else {}),
                "parse_error": None,
            }
            if parse_error is None and meta.get("modified_at") is not None
            else None
        )
        return source, item, cache_entry, warmup_api_doc

    buckets: dict[str, list[dict[str, Any]]] = {"active": [], "archived": [], "warmup": []}
    for source, item in cached_results:
        if source == "comfy":
            buckets["active"].append(item)
        elif source == "archived":
            buckets["archived"].append(item)
        else:
            buckets["warmup"].append(item)

    if miss_tasks:
        wdrive.prime_token()
        with ThreadPoolExecutor(max_workers=6) as pool:
            for source, item, cache_entry, warmup_api_doc in pool.map(_inspect, miss_tasks):
                if source == "comfy":
                    buckets["active"].append(item)
                elif source == "archived":
                    buckets["archived"].append(item)
                else:
                    buckets["warmup"].append(item)
                    if warmup_api_doc is not None and out_warmup_docs is not None:
                        out_warmup_docs[str(item["path"])] = {
                            "file_id": item["id"],
                            "modified_at": item.get("modified_at"),
                            "size_bytes": item.get("size_bytes"),
                            "api_graph": warmup_api_doc,
                        }
                if (
                    cache_entry is not None
                    and out_cache_files is not None
                    and len(out_cache_files) < MAX_PERSISTED_WORKFLOW_FILES
                ):
                    out_cache_files[str(item["id"])] = cache_entry

    for bucket in buckets.values():
        bucket.sort(key=lambda item: item["path"])
    return buckets


def _build_overview_payload(
    repo,
    owner_id: str,
    wdrive: _WorkspaceDrive,
    *,
    account_id: str | None,
    account_alias: str | None,
    keep_history: int = DEFAULT_KEEP_HISTORY,
    deactivated_workflow_ids: frozenset[str] = frozenset(),
    activated_workflow_ids: frozenset[str] = frozenset(),
    strict_drive_errors: bool = False,
    cached_workflow_files: dict[str, dict[str, Any]] | None = None,
    out_workflow_files: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    saved = _load_plugin_settings(repo, owner_id, account_id)
    telemetry = saved.get("telemetry") if isinstance(saved.get("telemetry"), dict) else None
    telemetry_node_map = telemetry.get("node_map") if isinstance((telemetry or {}).get("node_map"), dict) else {}
    import_times = telemetry.get("import_times") if isinstance((telemetry or {}).get("import_times"), dict) else {}
    telemetry_plugins = telemetry.get("plugins") if isinstance((telemetry or {}).get("plugins"), dict) else {}

    owner_fid = wdrive.find_owner_folder(create=False)
    children_map: dict[str, list[dict[str, Any]]] = {}
    native_comfy_fid: str | None = None
    plugins_fid: str | None = None
    env_cache_fid: str | None = None

    if owner_fid:
        children_map, truncated = _bulk_list_app_entries(wdrive.storage)
        if strict_drive_errors and truncated:
            raise APIError("WORKSPACE_DRIVE_INCOMPLETE", "Drive 文件列表不完整，无法准确校验插件依赖", 502)
        nc_dir = _tree_find_child(children_map, owner_fid, wdrive.native_subdir, is_folder=True)
        if nc_dir:
            native_comfy_fid = nc_dir["id"]
            wdrive.register_verified_tree(native_comfy_fid, children_map)
            pl_dir = _tree_find_child(children_map, native_comfy_fid, "plugins", is_folder=True)
            if pl_dir:
                plugins_fid = pl_dir["id"]
            ec_dir = _tree_find_child(children_map, native_comfy_fid, "env-cache", is_folder=True)
            if ec_dir:
                env_cache_fid = ec_dir["id"]

    bundle = _read_plugins_bundle(
        wdrive,
        children_map,
        plugins_fid,
        saved,
        strict_core=strict_drive_errors,
        allow_saved_fallback=not strict_drive_errors,
    )
    effective_plugins = [p for p in (bundle["effective"].get("plugins") or []) if isinstance(p, dict) and p.get("path")]
    disabled_list = bundle["disabled"]
    objects_map = bundle["objects"]

    all_plugin_paths = [p["path"] for p in effective_plugins] + [d["entry"]["path"] for d in disabled_list]
    known_plugins = set(all_plugin_paths)
    plugin_lookup = _build_plugin_lookup(all_plugin_paths)

    fresh_warmup_docs: dict[str, dict[str, Any]] = {}
    wf_buckets = _scan_drive_workflows(
        wdrive,
        children_map,
        native_comfy_fid,
        telemetry_node_map=telemetry_node_map,
        plugin_lookup=plugin_lookup,
        known_plugins=known_plugins,
        strict_drive_errors=strict_drive_errors,
        cached_files=cached_workflow_files,
        out_cache_files=out_workflow_files,
        out_warmup_docs=fresh_warmup_docs,
    )
    if fresh_warmup_docs:
        try:
            from . import native_workflow_prefs

            for wpath, meta_doc in fresh_warmup_docs.items():
                native_workflow_prefs.upsert_cached_api_doc(
                    repo,
                    owner_id,
                    wpath,
                    meta_doc["api_graph"],
                    file_id=meta_doc.get("file_id"),
                    modified_at=meta_doc.get("modified_at"),
                    size_bytes=meta_doc.get("size_bytes"),
                    drive_account_id=account_id,
                )
        except Exception:
            log.debug("Failed persisting scanned warmup API docs", exc_info=True)
    studio_wfs = _studio_published_workflows(
        repo,
        owner_id,
        telemetry_node_map=telemetry_node_map,
        plugin_lookup=plugin_lookup,
        known_plugins=known_plugins,
    )

    used_by_active: dict[str, list[dict[str, str]]] = {}
    used_by_archived: dict[str, list[dict[str, str]]] = {}
    for wf in [*wf_buckets["active"], *wf_buckets["warmup"], *studio_wfs]:
        if wf["source"] != "studio_db" and wf["id"] in deactivated_workflow_ids:
            continue
        for p in wf["plugins"]:
            used_by_active.setdefault(p, []).append({"source": wf["source"], "path": wf["path"]})
    for wf in wf_buckets["archived"]:
        for p in wf["plugins"]:
            if wf["id"] in activated_workflow_ids:
                used_by_active.setdefault(p, []).append({"source": "comfy", "path": wf["path"]})
            else:
                used_by_archived.setdefault(p, []).append({"source": wf["source"], "path": wf["path"]})

    def _decorate_plugin(entry: dict[str, Any], *, is_disabled_list: bool, disabled_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        path = str(entry["path"])
        archive = str(entry.get("archive") or "")
        obj = objects_map.get(archive)
        archive_size = obj["size_bytes"] if obj else 0
        archive_present = obj is not None
        active_refs = used_by_active.get(path, [])
        archived_refs = used_by_archived.get(path, [])
        t_meta = telemetry_plugins.get(path) or telemetry_plugins.get(_strip_plugin_decorators(path)) or {}
        imp_sec = import_times.get(path)
        if imp_sec is None:
            imp_sec = import_times.get(_strip_plugin_decorators(path))
        js_count = t_meta.get("js_count") if isinstance(t_meta.get("js_count"), int) else None
        node_count = t_meta.get("node_count") if isinstance(t_meta.get("node_count"), int) else None

        if is_disabled_list:
            category = "disabled"
        elif entry.get("enabled") is False:
            category = "manager_disabled"
        elif active_refs:
            category = "in_use"
        elif archived_refs:
            category = "archived_only"
        elif js_count is None or js_count > 0:
            category = "unused_ui"
        else:
            category = "unused"

        return {
            "path": path,
            "version": entry.get("version"),
            "repo": entry.get("repo"),
            "commit": entry.get("commit"),
            "enabled": bool(entry.get("enabled", True)) and not is_disabled_list,
            "archive": archive,
            "archive_size_bytes": archive_size,
            "archive_present": archive_present,
            "status_category": category,
            "used_by_active": active_refs,
            "used_by_archived": archived_refs,
            "import_seconds": imp_sec,
            "node_count": node_count,
            "js_count": js_count,
            "has_requirements": t_meta.get("has_requirements"),
            "has_install_py": t_meta.get("has_install_py"),
            "disabled_at": (disabled_meta or {}).get("disabled_at"),
            "origin": (disabled_meta or {}).get("origin"),
        }

    active_plugin_rows = [_decorate_plugin(p, is_disabled_list=False) for p in effective_plugins]
    disabled_plugin_rows = [_decorate_plugin(d["entry"], is_disabled_list=True, disabled_meta=d) for d in disabled_list]

    head_gen = (bundle["head"] or {}).get("generation")
    pending_gen = (bundle["pending"] or {}).get("generation")
    effective_gen = bundle["effective"].get("generation")
    has_pending_changes = bool(pending_gen and head_gen != pending_gen)

    history_rows = []
    for h in bundle["history"]:
        gen = str(h.get("generation") or "")
        h_plugins = [p for p in (h.get("plugins") or []) if isinstance(p, dict)]
        missing = [str(p.get("path") or p.get("archive")) for p in h_plugins if str(p.get("archive") or "") not in objects_map]
        total_size = sum(objects_map[str(p.get("archive"))]["size_bytes"] for p in h_plugins if str(p.get("archive")) in objects_map)
        history_rows.append(
            {
                "generation": gen,
                "backed_up_at": _iso_to_epoch(h.get("backed_up_at")),
                "plugin_count": len(h_plugins),
                "total_archive_bytes": total_size,
                "is_head": bool(head_gen and gen == head_gen),
                "is_pending": bool(pending_gen and gen == pending_gen),
                "restorable": len(missing) == 0,
                "missing_archives": missing,
            }
        )

    env_caches = _read_env_caches(wdrive, children_map, env_cache_fid)
    orphan_objects = _compute_orphan_objects(bundle, keep_history=keep_history)

    return {
        "drive_connected": True,
        "drive_account_id": account_id,
        "drive_account_alias": account_alias,
        "cached_at": time.time(),
        "plugin_state": {
            "head_generation": head_gen,
            "pending_generation": pending_gen,
            "effective_generation": effective_gen,
            "has_pending_offline_changes": has_pending_changes,
            "telemetry_available": telemetry is not None,
            "telemetry_collected_at": _iso_to_epoch((telemetry or {}).get("collected_at")),
            "telemetry_gpu": (telemetry or {}).get("gpu_reported"),
            "telemetry_generation": (telemetry or {}).get("generation"),
        },
        "workflows": {
            "active": wf_buckets["active"],
            "archived": wf_buckets["archived"],
            "warmup": wf_buckets["warmup"],
            "studio_published": studio_wfs,
        },
        "plugins": {
            "active": active_plugin_rows,
            "disabled": disabled_plugin_rows,
            "history": history_rows,
            "total_active_archive_bytes": sum(r["archive_size_bytes"] for r in active_plugin_rows),
            "total_active_import_seconds": round(
                sum(float(r["import_seconds"]) for r in active_plugin_rows if isinstance(r["import_seconds"], (int, float))),
                2,
            ),
        },
        "env_caches": {
            "oversized_threshold_bytes": ENV_CACHE_OVERSIZED_BYTES,
            "current_schema": CURRENT_ENV_CACHE_SCHEMA,
            "total_bytes": sum(c["size_bytes"] for c in env_caches),
            "items": env_caches,
        },
        "orphan_objects": orphan_objects,
    }


def get_workspace_overview(
    repo,
    owner_id: str,
    *,
    refresh: bool = False,
    keep_history: int = DEFAULT_KEEP_HISTORY,
    account_id: str | None = None,
    drive: DriveStorage | None = None,
    background_refresh: bool = True,
) -> dict[str, Any]:
    from . import native_workflow_prefs, recovery

    keep = max(1, min(int(keep_history), MAX_HISTORY_ENTRIES))
    offline_writable, lock_reason = native.workspace_offline_status(repo, owner_id)
    active_rec = recovery.active_plan(repo, owner_id, pool="native") if not offline_writable else None
    recovery_plan_id = active_rec.get("plan_id") if active_rec else None
    storage, owns_storage, resolved_account_id, account_alias = _open_drive_for(
        repo, owner_id, drive=drive, account_id=account_id
    )
    if storage is None:
        return {
            "offline_writable": offline_writable,
            "lock_reason": lock_reason,
            "recovery_plan_id": recovery_plan_id,
            "drive_connected": False,
            "drive_account_id": None,
            "drive_account_alias": None,
            "cached_at": time.time(),
            "cache_source": "none",
            "cache_stale": False,
            "cache_refreshing": False,
            "message": "尚未连接 Google Drive 账号，请先在「设置 → Google 账号」完成 Drive 授权。",
            "workflow_categories": [],
            "plugin_state": {
                "head_generation": None,
                "pending_generation": None,
                "effective_generation": None,
                "has_pending_offline_changes": False,
                "telemetry_available": False,
                "telemetry_collected_at": None,
                "telemetry_gpu": None,
                "telemetry_generation": None,
            },
            "workflows": {"active": [], "archived": [], "warmup": [], "studio_published": []},
            "plugins": {"active": [], "disabled": [], "history": [], "total_active_archive_bytes": 0, "total_active_import_seconds": 0.0},
            "env_caches": {"oversized_threshold_bytes": ENV_CACHE_OVERSIZED_BYTES, "current_schema": CURRENT_ENV_CACHE_SCHEMA, "total_bytes": 0, "items": []},
            "orphan_objects": {"keep_history": keep, "total_objects_count": 0, "total_objects_bytes": 0, "protected_count": 0, "protected_bytes": 0, "orphan_count": 0, "orphan_bytes": 0, "items": []},
        }

    resolved_subdir = native_drive_subdir()
    cache_key = (owner_id, str(resolved_account_id or "default"), keep, resolved_subdir)
    now = time.time()
    if not refresh and drive is None:
        with _OVERVIEW_LOCK:
            cached = _OVERVIEW_CACHE.get(cache_key)
            if cached and now - cached[0] < OVERVIEW_CACHE_TTL_SECONDS:
                if owns_storage:
                    storage.close()
                enriched = native_workflow_prefs.enrich_workspace_overview(cached[1], repo, owner_id)
                return {
                    **enriched,
                    "offline_writable": offline_writable,
                    "lock_reason": lock_reason,
                    "recovery_plan_id": recovery_plan_id,
                    "cache_source": "memory",
                    "cache_stale": False,
                    "cache_refreshing": False,
                }

    persisted = _load_persisted_workspace_cache(repo, owner_id, resolved_account_id)
    if (
        not refresh
        and drive is None
        and persisted is not None
        and not persisted.get("invalidated")
        and isinstance(persisted.get("overview_snapshot"), dict)
        and int(persisted.get("keep_history") or 0) == keep
    ):
        if owns_storage:
            storage.close()
        refreshing = (
            _schedule_background_overview_refresh(repo, owner_id, resolved_account_id, keep)
            if background_refresh
            else False
        )
        enriched = native_workflow_prefs.enrich_workspace_overview(
            persisted["overview_snapshot"], repo, owner_id
        )
        return {
            **enriched,
            "offline_writable": offline_writable,
            "lock_reason": lock_reason,
            "recovery_plan_id": recovery_plan_id,
            "cache_source": "persisted",
            "cache_stale": True,
            "cache_refreshing": refreshing,
        }

    cached_workflow_files = (
        persisted.get("workflow_files")
        if isinstance(persisted, dict) and isinstance(persisted.get("workflow_files"), dict)
        else None
    )
    next_workflow_files: dict[str, dict[str, Any]] = {}

    with _OVERVIEW_LOCK:
        build_epoch = _overview_epoch(owner_id)

    try:
        wdrive = _WorkspaceDrive(storage, owner_id)
        payload = _build_overview_payload(
            repo,
            owner_id,
            wdrive,
            account_id=resolved_account_id,
            account_alias=account_alias,
            keep_history=keep,
            cached_workflow_files=cached_workflow_files,
            out_workflow_files=next_workflow_files,
        )
        still_fresh = True
        with _OVERVIEW_LOCK:
            still_fresh = _overview_epoch(owner_id) == build_epoch
            if drive is None and still_fresh:
                _OVERVIEW_CACHE[cache_key] = (time.time(), payload)
        if still_fresh:
            _save_persisted_workspace_cache(
                repo,
                owner_id,
                resolved_account_id,
                keep_history=keep,
                overview_payload=payload,
                workflow_files=next_workflow_files,
            )
        enriched = native_workflow_prefs.enrich_workspace_overview(payload, repo, owner_id)
        return {
            **enriched,
            "offline_writable": offline_writable,
            "lock_reason": lock_reason,
            "recovery_plan_id": recovery_plan_id,
            "cache_source": "drive",
            "cache_stale": False,
            "cache_refreshing": False,
        }
    except (DriveError, GoogleError) as exc:
        raise APIError("WORKSPACE_DRIVE_ERROR", f"读取 Google Drive 工作区失败：{exc}", 502) from exc
    finally:
        if owns_storage:
            storage.close()


def _mirror_committed_manifest(
    repo,
    owner_id: str,
    drive_account_id: str | None,
    manifest: dict[str, Any],
    *,
    existing_history: list[dict[str, Any]],
    now: float,
    clear_pending_commit_id: str | None = None,
    write_lease: _WorkspaceWriteLease | None = None,
    fail_on_lock_lost: bool = False,
) -> None:
    new_gen = manifest["generation"]
    try:
        def _apply(saved: dict[str, Any]) -> dict[str, Any]:
            history = list(saved.get("history") or [])
            if not history:
                history = list(existing_history)
            if not history or history[-1].get("generation") != new_gen:
                history = [*history, manifest][-MAX_HISTORY_ENTRIES:]
            status = dict(saved.get("status") or {})
            head_gen = (saved.get("manifest") or {}).get("generation")
            status["pending_generation"] = new_gen
            status["restart_required"] = bool(head_gen and head_gen != new_gen)
            data = {
                **saved,
                "status": status,
                "history": history,
                "offline_pending": {
                    "generation": new_gen,
                    "updated_at": now,
                    "manifest": manifest,
                },
            }
            if clear_pending_commit_id is not None:
                cur_pc = saved.get("pending_commit")
                if isinstance(cur_pc, dict) and cur_pc.get("id") == clear_pending_commit_id:
                    data["pending_commit"] = None
            return data

        mirrored = _update_plugin_settings(
            repo,
            owner_id,
            drive_account_id,
            _apply,
            write_lease=write_lease,
            timeout=2.0,
            fail_on_timeout=fail_on_lock_lost,
            fail_on_lock_lost=fail_on_lock_lost,
        )
        if not mirrored:
            log.warning("Skipped or timed out mirroring Drive plugin manifest")
    except APIError:
        if fail_on_lock_lost:
            raise
    except Exception:
        log.exception("Could not mirror committed Drive plugin manifest")


def _clear_pending_commit(
    repo,
    owner_id: str,
    drive_account_id: str | None,
    commit_id: str,
    *,
    write_lease: _WorkspaceWriteLease | None = None,
    settings_key: str | None = None,
    fail_on_lock_lost: bool = False,
) -> None:
    try:
        def _clear(saved: dict[str, Any]) -> dict[str, Any]:
            cur = saved.get("pending_commit")
            if isinstance(cur, dict) and cur.get("id") == commit_id:
                return {**saved, "pending_commit": None}
            return saved

        _update_plugin_settings(
            repo,
            owner_id,
            drive_account_id,
            _clear,
            write_lease=write_lease,
            settings_key=settings_key,
            timeout=2.0,
            fail_on_timeout=fail_on_lock_lost,
            fail_on_lock_lost=fail_on_lock_lost,
        )
    except APIError:
        if fail_on_lock_lost:
            raise
    except Exception:
        log.exception("Could not clear pending plugin commit journal")


def _reconcile_pending_plugin_commit(
    repo,
    owner_id: str,
    drive_account_id: str | None,
    wdrive: _WorkspaceDrive,
    plugins_fid: str,
    *,
    write_lease: _WorkspaceWriteLease | None = None,
) -> bool:
    """Reconcile any unfinished plugin manifest commit (two-file or single-file) under the active write lock."""
    saved = _load_plugin_settings(repo, owner_id, drive_account_id)
    journal = saved.get("pending_commit")
    journal_legacy_key: str | None = None
    if not (isinstance(journal, dict) and isinstance(journal.get("id"), str) and journal["id"]):
        journal = None
        # Upgrade compatibility: 95fc412 stored default_account_id's pending_commit in the legacy
        # user-level key WITH explicit drive_account_id == default_account_id. Only pick up rows
        # explicitly tagged for this exact default account (never untagged pre-isolation rows).
        if drive_account_id is not None:
            from .accounts import AccountService

            if drive_account_id == AccountService.default_account_id(owner_id):
                legacy_key = _settings_key(owner_id, None)
                legacy_row = repo.store.get("settings", legacy_key, owner_id) or {}
                if isinstance(legacy_row, dict) and legacy_row.get("drive_account_id") == drive_account_id:
                    legacy_journal = legacy_row.get("pending_commit")
                    if (
                        isinstance(legacy_journal, dict)
                        and isinstance(legacy_journal.get("id"), str)
                        and legacy_journal["id"]
                    ):
                        journal = legacy_journal
                        journal_legacy_key = legacy_key
    if journal is None:
        return False

    commit_id = journal["id"]
    target_pending = journal.get("target_pending")
    target_disabled = journal.get("target_disabled")
    disabled_changed = journal.get("disabled_changed")
    if disabled_changed is None:
        disabled_changed = target_disabled is not None

    def _clear_journal() -> None:
        _clear_pending_commit(
            repo,
            owner_id,
            drive_account_id,
            commit_id,
            write_lease=write_lease,
            settings_key=journal_legacy_key,
            fail_on_lock_lost=True,
        )

    def _mirror_and_clear(now_ts: float) -> None:
        _mirror_committed_manifest(
            repo,
            owner_id,
            drive_account_id,
            target_pending,
            existing_history=[],
            now=now_ts,
            clear_pending_commit_id=None if journal_legacy_key else commit_id,
            write_lease=write_lease,
            fail_on_lock_lost=True,
        )
        if journal_legacy_key is not None:
            _clear_journal()

    if (
        not isinstance(target_pending, dict)
        or not isinstance(target_pending.get("generation"), str)
        or not isinstance(target_pending.get("plugins"), list)
        or (
            disabled_changed
            and (
                not isinstance(target_disabled, dict)
                or not isinstance(target_disabled.get("plugins"), list)
            )
        )
    ):
        _clear_journal()
        return False

    def _read_optional_json(name: str) -> Any:
        matches = wdrive.find_files_by_name(plugins_fid, name)
        if not matches:
            return None
        try:
            return wdrive.download_json(matches[0]["id"], max_bytes=4 * 1024 * 1024)
        except Exception as exc:
            raise APIError("WORKSPACE_MANIFEST_UNREADABLE", f"无法读取 Drive 插件清单：{name}", 502) from exc

    cur_head = _read_optional_json("head.json")
    cur_pending = _read_optional_json("pending.json")
    cur_disabled = _read_optional_json("disabled.json")

    if cur_head is not None:
        _validate_manifest_doc(cur_head, label="head.json")
    if cur_pending is not None:
        _validate_manifest_doc(cur_pending, label="pending.json")
    cur_disabled_entries = _parse_disabled_doc(cur_disabled)
    if cur_disabled is not None and (
        not isinstance(cur_disabled, dict)
        or cur_disabled.get("schema") != 1
        or not isinstance(cur_disabled.get("plugins"), list)
        or len(cur_disabled_entries) != len(cur_disabled["plugins"])
    ):
        raise APIError("WORKSPACE_MANIFEST_INVALID", "Drive 插件清单（disabled.json）格式无效", 502)

    cur_head_gen = cur_head["generation"] if isinstance(cur_head, dict) else None
    cur_pending_gen = cur_pending["generation"] if isinstance(cur_pending, dict) else None
    cur_disabled_present = cur_disabled is not None
    cur_disabled_digest = _disabled_entries_digest(cur_disabled_entries)

    base_head_gen = journal.get("base_head_generation")
    base_pending_gen = journal.get("base_pending_generation")
    target_gen = target_pending["generation"]
    action = str(journal.get("action") or "")
    now = time.time()

    def _ensure_history_written() -> None:
        history_fid = wdrive.find_child_folder(plugins_fid, "history", create=True)
        assert history_fid is not None
        history_name = f"{target_gen}.json"
        if not wdrive.find_files_by_name(history_fid, history_name):
            wdrive.write_json_inplace(history_fid, history_name, target_pending)
        with _HISTORY_CACHE_LOCK:
            _HISTORY_JSON_CACHE[(owner_id, str(drive_account_id or wdrive.storage.account_id or "default"), target_gen, wdrive.native_subdir)] = target_pending

    # Single-file pending.json commit (e.g. removing active-only plugins without touching disabled.json).
    if not disabled_changed:
        if cur_pending_gen == target_gen:
            _ensure_history_written()
            _mirror_and_clear(now)
            invalidate_workspace_cache(owner_id, repo=repo)
            invalidate_drive_usage_cache(owner_id)
            return True
        _clear_journal()
        return False

    base_disabled_present = bool(journal.get("base_disabled_present"))
    base_disabled_doc = journal.get("base_disabled_doc")
    base_disabled_entries = _parse_disabled_doc(base_disabled_doc)
    base_disabled_digest = journal.get("base_disabled_digest") or _disabled_entries_digest(base_disabled_entries)

    target_disabled_entries = _parse_disabled_doc(target_disabled)
    target_disabled_digest = journal.get("target_disabled_digest") or _disabled_entries_digest(target_disabled_entries)

    # State A: Both target files already landed on Drive.
    if cur_pending_gen == target_gen and cur_disabled_present and cur_disabled_digest == target_disabled_digest:
        _ensure_history_written()
        _mirror_and_clear(now)
        return False

    # State B: Neither file changed from base -> earlier failure left Drive untouched.
    if (
        cur_head_gen == base_head_gen
        and cur_pending_gen == base_pending_gen
        and cur_disabled_present == base_disabled_present
        and cur_disabled_digest == base_disabled_digest
    ):
        _clear_journal()
        return False

    # State C: pending.json already committed, disabled.json still at base -> roll forward disabled.json.
    if (
        cur_head_gen == base_head_gen
        and cur_pending_gen == target_gen
        and cur_disabled_present == base_disabled_present
        and cur_disabled_digest == base_disabled_digest
    ):
        _ensure_history_written()
        wdrive.write_json_inplace(plugins_fid, "disabled.json", target_disabled)
        _mirror_and_clear(now)
        invalidate_workspace_cache(owner_id, repo=repo)
        invalidate_drive_usage_cache(owner_id)
        return True

    # State D: disabled.json landed while pending.json is still at base.
    if (
        cur_head_gen == base_head_gen
        and cur_pending_gen == base_pending_gen
        and cur_disabled_present
        and cur_disabled_digest == target_disabled_digest
    ):
        if action == "disable":
            # Pre-staged disable without committed pending.json: undo pre-stage cleanly.
            wdrive.restore_json(plugins_fid, "disabled.json", base_disabled_doc)
            _clear_journal()
            invalidate_workspace_cache(owner_id, repo=repo)
            invalidate_drive_usage_cache(owner_id)
            return True
        # Defensive roll-forward for enable / rollback / remove if disabled.json changed before pending.json.
        objects_fid = wdrive.find_child_folder(plugins_fid, "objects", create=False)
        existing_archives: set[str] = set()
        if objects_fid:
            for item in wdrive.list_children(objects_fid):
                name = str(item.get("name") or "")
                if name.endswith(".tar.gz"):
                    sha = name[: -len(".tar.gz")]
                    if _HEX64_RE.fullmatch(sha):
                        existing_archives.add(sha)
        missing = [
            str(p.get("path") or p.get("archive"))
            for p in target_pending["plugins"]
            if isinstance(p, dict) and str(p.get("archive") or "") not in existing_archives
        ]
        if missing:
            raise APIError(
                "PLUGIN_ARCHIVE_MISSING",
                f"恢复未完成插件提交时缺少归档对象：{'、'.join(missing[:5])}",
                409,
            )
        _ensure_history_written()
        wdrive.write_json_inplace(plugins_fid, "pending.json", target_pending)
        _mirror_and_clear(now)
        invalidate_workspace_cache(owner_id, repo=repo)
        invalidate_drive_usage_cache(owner_id)
        return True

    # State E: head.json advanced (e.g., native ComfyUI booted between lock loss and now).
    effective_doc = cur_pending or cur_head
    active_paths = {
        str(p["path"])
        for p in ((effective_doc or {}).get("plugins") or [])
        if isinstance(p, dict) and isinstance(p.get("path"), str)
    }
    if action in {"enable", "rollback"} and cur_disabled_present == base_disabled_present and cur_disabled_digest == base_disabled_digest:
        removed_paths = {d["entry"]["path"] for d in base_disabled_entries} - {d["entry"]["path"] for d in target_disabled_entries}
        if removed_paths and removed_paths.issubset(active_paths):
            cleaned_disabled = [d for d in cur_disabled_entries if d["entry"]["path"] not in removed_paths]
            wdrive.write_json_inplace(
                plugins_fid,
                "disabled.json",
                {
                    "schema": 1,
                    "updated_at": now,
                    "plugins": sorted(cleaned_disabled, key=lambda row: row["entry"]["path"]),
                },
            )
            _clear_journal()
            invalidate_workspace_cache(owner_id, repo=repo)
            invalidate_drive_usage_cache(owner_id)
            return True
    if action == "disable" and cur_disabled_present and cur_disabled_digest == target_disabled_digest:
        added_paths = {d["entry"]["path"] for d in target_disabled_entries} - {d["entry"]["path"] for d in base_disabled_entries}
        if added_paths and added_paths.issubset(active_paths):
            wdrive.restore_json(plugins_fid, "disabled.json", base_disabled_doc)
            _clear_journal()
            invalidate_workspace_cache(owner_id, repo=repo)
            invalidate_drive_usage_cache(owner_id)
            return True

    # Drive diverged independently; discard obsolete pending commit journal.
    _clear_journal()
    return False


def _commit_plugin_manifest(
    repo,
    owner_id: str,
    wdrive: _WorkspaceDrive,
    plugins_fid: str,
    *,
    action: str,
    drive_account_id: str | None,
    new_plugins: list[dict[str, Any]],
    new_disabled: list[dict[str, Any]],
    disabled_changed: bool,
    base_snapshot: Any,
    base_head_generation: str | None,
    base_pending_generation: str | None,
    existing_history: list[dict[str, Any]],
    write_lease: _WorkspaceWriteLease | None = None,
) -> dict[str, Any]:
    normalized_plugins = sorted(
        [_strip_manifest_plugin_entry(p) for p in new_plugins],
        key=lambda item: item["path"],
    )
    new_gen = digest(normalized_plugins)
    now = time.time()
    manifest = {
        "schema": 1,
        "plugins": normalized_plugins,
        "snapshot": base_snapshot if isinstance(base_snapshot, dict) else {"git_custom_nodes": {}},
        "backed_up_at": now,
        "generation": new_gen,
    }

    disabled_doc: dict[str, Any] | None = None
    if disabled_changed:
        disabled_doc = {
            "schema": 1,
            "updated_at": now,
            "plugins": sorted(new_disabled, key=lambda row: row["entry"]["path"]),
        }

    # Always write the additive side before the subtractive side so mid-commit lock loss
    # can never remove a plugin from both pending.json and disabled.json simultaneously.
    writes: dict[str, dict[str, Any]] = {}
    if action == "disable":
        if disabled_doc is not None:
            writes["disabled.json"] = disabled_doc
        writes["pending.json"] = manifest
    else:
        writes["pending.json"] = manifest
        if disabled_doc is not None:
            writes["disabled.json"] = disabled_doc

    previous = {}
    for name in writes:
        existing = wdrive.find_files_by_name(plugins_fid, name)
        if existing:
            try:
                previous[name] = wdrive.download_json(existing[0]["id"])
            except ValueError as exc:
                raise APIError("WORKSPACE_MANIFEST_INVALID", f"Drive 插件清单（{name}）JSON 格式无效", 502) from exc
        else:
            previous[name] = None

    pending_commit_id = uuid.uuid4().hex
    prev_disabled_entries = _parse_disabled_doc(previous.get("disabled.json")) if disabled_doc is not None else []
    journal_record = {
        "id": pending_commit_id,
        "action": action,
        "created_at": now,
        "base_head_generation": base_head_generation,
        "base_pending_generation": base_pending_generation,
        "disabled_changed": disabled_doc is not None,
        "base_disabled_present": previous.get("disabled.json") is not None if disabled_doc is not None else False,
        "base_disabled_digest": _disabled_entries_digest(prev_disabled_entries) if disabled_doc is not None else None,
        "base_disabled_doc": previous.get("disabled.json") if disabled_doc is not None else None,
        "target_pending": manifest,
        "target_disabled": disabled_doc,
        "target_disabled_digest": _disabled_entries_digest(_parse_disabled_doc(disabled_doc)) if disabled_doc is not None else None,
    }
    _update_plugin_settings(
        repo,
        owner_id,
        drive_account_id,
        lambda saved: {**saved, "pending_commit": journal_record},
        write_lease=write_lease,
        timeout=2.0,
        fail_on_timeout=True,
        fail_on_lock_lost=True,
    )

    history_fid = wdrive.find_child_folder(plugins_fid, "history", create=True)
    assert history_fid is not None
    history_name = f"{new_gen}.json"
    try:
        with _drive_changes() as undo:
            if not wdrive.find_files_by_name(history_fid, history_name):
                undo.append(partial(wdrive.restore_json, history_fid, history_name, None))
                wdrive.write_json_inplace(history_fid, history_name, manifest)
            for name, payload in writes.items():
                undo.append(partial(wdrive.restore_json, plugins_fid, name, previous[name]))
                wdrive.write_json_inplace(plugins_fid, name, payload)
    except Exception as exc:
        # Preserve pending_commit when rollback was skipped (lock lost) or incomplete so the
        # next locked operation can reconcile Drive; clear it if rollback restored Drive cleanly.
        if pending_commit_id is not None and not (
            isinstance(exc, APIError) and exc.code in {"NATIVE_WORKSPACE_LOCK_LOST", "WORKSPACE_ROLLBACK_FAILED"}
        ):
            _clear_pending_commit(
                repo, owner_id, drive_account_id, pending_commit_id, write_lease=write_lease, fail_on_lock_lost=False
            )
        raise

    with _HISTORY_CACHE_LOCK:
        _HISTORY_JSON_CACHE[(owner_id, str(drive_account_id or wdrive.storage.account_id or "default"), new_gen, wdrive.native_subdir)] = manifest

    # Mirror offline pending state to account-scoped VPS settings and clear pending_commit.
    _mirror_committed_manifest(
        repo,
        owner_id,
        drive_account_id,
        manifest,
        existing_history=existing_history,
        now=now,
        clear_pending_commit_id=pending_commit_id,
        write_lease=write_lease,
        fail_on_lock_lost=False,
    )

    invalidate_workspace_cache(owner_id, repo=repo)
    invalidate_drive_usage_cache(owner_id)
    return manifest


def _check_plugins_in_use(
    repo,
    owner_id: str,
    wdrive: _WorkspaceDrive,
    paths: list[str],
    *,
    drive_account_id: str | None = None,
    deactivated_workflow_ids: frozenset[str] = frozenset(),
    activated_workflow_ids: frozenset[str] = frozenset(),
) -> None:
    resolved_account = drive_account_id if drive_account_id is not None else wdrive.storage.account_id
    overview = _build_overview_payload(
        repo, owner_id, wdrive,
        account_id=resolved_account,
        account_alias=resolved_account,
        deactivated_workflow_ids=deactivated_workflow_ids,
        activated_workflow_ids=activated_workflow_ids,
        strict_drive_errors=True,
    )
    in_use = {row["path"] for row in overview["plugins"]["active"] if row["used_by_active"]}
    conflicts = [path for path in paths if path in in_use]
    if conflicts:
        names = "、".join(conflicts[:5])
        raise APIError("PLUGIN_IN_USE", f"以下插件仍被活跃工作流引用，需二次确认强制操作：{names}", 409)


def _execute_plugin_mutation(
    repo,
    owner_id: str,
    wdrive: _WorkspaceDrive,
    *,
    action: str,
    paths: list[str],
    force_in_use: bool = False,
    drive_account_id: str | None = None,
    write_lease: _WorkspaceWriteLease | None = None,
) -> dict[str, Any]:
    if action not in {"disable", "enable", "remove", "purge_disabled"}:
        raise APIError("WORKSPACE_INVALID_ACTION", "不支持的插件操作类型", 422)
    clean_paths = list(dict.fromkeys(_validate_plugin_path(p) for p in paths))
    if not clean_paths:
        raise APIError("WORKSPACE_INVALID_PLUGIN", "请至少选择一个插件", 422)

    resolved_account = drive_account_id if drive_account_id is not None else wdrive.storage.account_id
    owner_fid = wdrive.find_owner_folder(create=False)
    if not owner_fid:
        raise APIError("WORKSPACE_NOT_FOUND", "Drive 中尚无原生 ComfyUI 插件记录", 404)
    nc_fid = wdrive.find_native_subdir_folder(owner_fid, create=False)
    plugins_fid = wdrive.find_child_folder(nc_fid, "plugins", create=False) if nc_fid else None
    if not plugins_fid:
        raise APIError("WORKSPACE_NOT_FOUND", "Drive 中尚无原生 ComfyUI 插件清单", 404)

    _reconcile_pending_plugin_commit(
        repo, owner_id, resolved_account, wdrive, plugins_fid, write_lease=write_lease
    )

    saved = _load_plugin_settings(repo, owner_id, resolved_account)
    children_map, truncated = _bulk_list_app_entries(wdrive.storage)
    if truncated:
        raise APIError("WORKSPACE_DRIVE_INCOMPLETE", "Drive 文件列表不完整，无法安全修改插件清单", 502)
    wdrive.register_verified_tree(nc_fid, children_map)
    bundle = _read_plugins_bundle(
        wdrive,
        children_map,
        plugins_fid,
        saved,
        strict_core=True,
        allow_saved_fallback=False,
    )

    base_manifest = bundle["pending"] or bundle["head"]
    if base_manifest is None:
        raise APIError("WORKSPACE_NOT_FOUND", "尚未找到可编辑的插件清单（head.json / pending.json）", 404)
    _validate_manifest_doc(base_manifest, label="pending/head")

    active_by_path = {str(p["path"]): _strip_manifest_plugin_entry(p) for p in base_manifest["plugins"] if isinstance(p, dict) and p.get("path")}
    disabled_by_path = {d["entry"]["path"]: d for d in bundle["disabled"]}
    objects_map = bundle["objects"]

    if action in {"disable", "remove"} and not force_in_use:
        _check_plugins_in_use(repo, owner_id, wdrive, clean_paths, drive_account_id=resolved_account)

    now = time.time()
    changed_paths: list[str] = []
    disabled_changed = False

    if action == "disable":
        for path in clean_paths:
            entry = active_by_path.pop(path, None)
            if entry is None:
                continue
            origin = "manager_migrated" if entry.get("enabled") is False else "studio_offline"
            disabled_by_path[path] = {
                "entry": entry,
                "disabled_at": now,
                "source_generation": base_manifest["generation"],
                "origin": origin,
            }
            disabled_changed = True
            changed_paths.append(path)
    elif action == "enable":
        for path in clean_paths:
            record = disabled_by_path.get(path)
            if record is None:
                continue
            if path in active_by_path:
                raise APIError(
                    "PLUGIN_ALREADY_ACTIVE",
                    f"插件 {path} 已在启用列表中，请先处理冲突后再恢复",
                    409,
                )
            entry = record["entry"]
            archive = str(entry.get("archive") or "")
            if archive not in objects_map:
                raise APIError(
                    "PLUGIN_ARCHIVE_MISSING",
                    f"插件 {path} 的归档对象已不存在，无法离线恢复，请重新在 Manager 安装",
                    409,
                )
            active_by_path[path] = _strip_manifest_plugin_entry(entry)
            disabled_by_path.pop(path, None)
            disabled_changed = True
            changed_paths.append(path)
    elif action == "remove":
        for path in clean_paths:
            removed_any = False
            if path in active_by_path:
                active_by_path.pop(path)
                removed_any = True
            if path in disabled_by_path:
                disabled_by_path.pop(path)
                disabled_changed = True
                removed_any = True
            if removed_any:
                changed_paths.append(path)
    elif action == "purge_disabled":
        for path in clean_paths:
            if path in disabled_by_path:
                disabled_by_path.pop(path)
                disabled_changed = True
                changed_paths.append(path)

    if not changed_paths:
        return {
            "action": action,
            "changed_paths": [],
            "generation": base_manifest["generation"],
            "active_count": len(active_by_path),
            "disabled_count": len(disabled_by_path),
            "no_op": True,
        }

    if action == "purge_disabled":
        wdrive.write_json_inplace(
            plugins_fid,
            "disabled.json",
            {
                "schema": 1,
                "updated_at": now,
                "plugins": sorted(disabled_by_path.values(), key=lambda row: row["entry"]["path"]),
            },
        )
        invalidate_workspace_cache(owner_id, repo=repo)
        invalidate_drive_usage_cache(owner_id)
        return {
            "action": action,
            "changed_paths": changed_paths,
            "generation": base_manifest["generation"],
            "active_count": len(active_by_path),
            "disabled_count": len(disabled_by_path),
            "no_op": False,
        }

    manifest = _commit_plugin_manifest(
        repo,
        owner_id,
        wdrive,
        plugins_fid,
        action=action,
        drive_account_id=resolved_account,
        new_plugins=list(active_by_path.values()),
        new_disabled=list(disabled_by_path.values()),
        disabled_changed=disabled_changed,
        base_snapshot=base_manifest.get("snapshot"),
        base_head_generation=(bundle["head"] or {}).get("generation"),
        base_pending_generation=(bundle["pending"] or {}).get("generation"),
        existing_history=bundle["history"],
        write_lease=write_lease,
    )
    return {
        "action": action,
        "changed_paths": changed_paths,
        "generation": manifest["generation"],
        "active_count": len(manifest["plugins"]),
        "disabled_count": len(disabled_by_path),
        "no_op": False,
    }


def apply_plugin_action(
    repo,
    owner_id: str,
    *,
    action: str,
    paths: list[str],
    force_in_use: bool = False,
    account_id: str | None = None,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    with _offline_write_guard(repo, owner_id, reason=f"plugins:{action}") as write_lease:
        storage, owns_storage, resolved_account_id, _ = _open_drive_for(repo, owner_id, drive=drive, account_id=account_id)
        if storage is None:
            raise APIError("DRIVE_NOT_CONNECTED", "尚未连接 Google Drive 账号", 503)
        try:
            wdrive = _WorkspaceDrive(storage, owner_id, write_guard=write_lease.ensure_held)
            return _execute_plugin_mutation(
                repo,
                owner_id,
                wdrive,
                action=action,
                paths=paths,
                force_in_use=force_in_use,
                drive_account_id=resolved_account_id,
                write_lease=write_lease,
            )
        except APIError:
            raise
        except (DriveError, GoogleError) as exc:
            raise APIError("WORKSPACE_DRIVE_ERROR", f"写入插件清单失败：{exc}", 502) from exc
        finally:
            if owns_storage:
                storage.close()


def apply_workflow_action(
    repo,
    owner_id: str,
    *,
    action: str,
    items: list[dict[str, Any]],
    overwrite: bool = False,
    also_plugins: dict[str, Any] | None = None,
    account_id: str | None = None,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    if action not in {"archive", "restore", "trash"}:
        raise APIError("WORKSPACE_INVALID_ACTION", "不支持的工作流操作类型", 422)
    if not isinstance(items, list) or not items:
        raise APIError("WORKSPACE_INVALID_INPUT", "请至少选择一个工作流", 422)

    validated: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            raise APIError("WORKSPACE_INVALID_INPUT", "工作流条目格式无效", 422)
        source = item.get("source")
        relpath = _validate_workflow_relpath(item.get("path"))
        if action == "archive" and source != "comfy":
            raise APIError("WORKSPACE_INVALID_ACTION", "仅支持停用归档原生工作流目录中的文件", 422)
        if action == "restore" and source != "archived":
            raise APIError("WORKSPACE_INVALID_ACTION", "仅支持从已停用归档目录恢复工作流", 422)
        if action == "trash" and source not in {"comfy", "archived", "warmup"}:
            raise APIError("WORKSPACE_INVALID_ACTION", "仅支持删除 Drive 中的原生/归档/预热工作流", 422)
        pair = (str(source), relpath)
        if pair not in seen:
            seen.add(pair)
            validated.append(pair)

    plugin_paths: list[str] = []
    if also_plugins is not None:
        if not isinstance(also_plugins, dict):
            raise APIError("WORKSPACE_INVALID_INPUT", "联动插件参数格式无效", 422)
        if also_plugins.get("action") not in {"disable", "remove"}:
            raise APIError("WORKSPACE_INVALID_ACTION", "联动插件仅支持离线停用或卸载", 422)
        if not isinstance(also_plugins.get("paths"), list):
            raise APIError("WORKSPACE_INVALID_INPUT", "联动插件列表必须为数组", 422)
        plugin_paths = list(dict.fromkeys(_validate_plugin_path(path) for path in also_plugins["paths"]))

    with _offline_write_guard(repo, owner_id, reason=f"workflows:{action}") as write_lease:
        storage, owns_storage, resolved_account_id, _ = _open_drive_for(repo, owner_id, drive=drive, account_id=account_id)
        if storage is None:
            raise APIError("DRIVE_NOT_CONNECTED", "尚未连接 Google Drive 账号", 503)
        try:
            wdrive = _WorkspaceDrive(storage, owner_id, write_guard=write_lease.ensure_held)
            owner_fid = wdrive.find_owner_folder(create=False)
            if not owner_fid:
                raise APIError("WORKSPACE_NOT_FOUND", "Drive 中尚无原生 ComfyUI 目录", 404)
            nc_fid = wdrive.find_native_subdir_folder(owner_fid, create=False)
            if not nc_fid:
                raise APIError("WORKSPACE_NOT_FOUND", "Drive 中尚无原生 ComfyUI 目录", 404)

            source_roots: dict[str, str | None] = {
                "comfy": wdrive.find_folder_path(nc_fid, ("user", "default", "workflows"), create=False),
                "archived": wdrive.find_folder_path(nc_fid, ("workflows-archived",), create=False),
                "warmup": wdrive.find_folder_path(nc_fid, ("warmup",), create=False),
            }

            processed: list[dict[str, Any]] = []
            changes: list[tuple[dict[str, Any], str, str | None, tuple[str, ...], list[dict[str, Any]]]] = []
            deactivated_ids: set[str] = set()
            activated_ids: set[str] = set()
            trashed_canvas_without_counterpart: list[str] = []
            trashed_warmup_paths: set[str] = set()
            for source, relpath in validated:
                src_root = source_roots.get(source)
                if not src_root:
                    raise APIError("WORKSPACE_NOT_FOUND", f"未找到工作流：{relpath}", 404)
                located = wdrive.locate_workflow_file(src_root, relpath)
                if not located:
                    raise APIError("WORKSPACE_NOT_FOUND", f"未找到工作流：{relpath}", 404)
                file_meta, src_parent = located

                if action == "trash":
                    changes.append((file_meta, src_parent, None, (), []))
                    deactivated_ids.add(file_meta["id"])
                    processed.append({"source": source, "path": relpath, "action": "trash"})
                    if source == "warmup":
                        trashed_warmup_paths.add(relpath)
                    elif source in {"comfy", "archived"}:
                        other_src = "archived" if source == "comfy" else "comfy"
                        other_root = source_roots.get(other_src)
                        other_exists = bool(
                            other_root
                            and (other_src, relpath) not in seen
                            and wdrive.locate_workflow_file(other_root, relpath) is not None
                        )
                        if not other_exists:
                            trashed_canvas_without_counterpart.append(relpath)
                else:
                    dst_key = "archived" if action == "archive" else "comfy"
                    dst_root = source_roots[dst_key]
                    parts = relpath.split("/")
                    subdirs = tuple(parts[:-1])
                    dst_parent = wdrive.find_folder_path(dst_root, subdirs, create=False) if dst_root else None
                    existing = wdrive.find_files_by_name(dst_parent, parts[-1]) if dst_parent else []
                    if existing and not overwrite:
                        raise APIError(
                            "WORKFLOW_CONFLICT",
                            f"目标目录已存在同名工作流：{relpath}",
                            409,
                        )
                    changes.append((file_meta, src_parent, dst_key, subdirs, existing))
                    deactivated_ids.update(dup["id"] for dup in existing)
                    if action == "archive":
                        deactivated_ids.add(file_meta["id"])
                    else:
                        activated_ids.add(file_meta["id"])
                    processed.append({"source": source, "path": relpath, "action": action, "target_source": dst_key})

            # When trashing canvas workflows that have no remaining copy in active/archived,
            # also trash their exclusively-bound companion warmup API files in the same Drive transaction
            # so they don't leak as orphaned raw-named pure-API workflows.
            companion_warmup_paths: list[str] = []
            if action == "trash" and trashed_canvas_without_counterpart:
                try:
                    from . import native_workflow_prefs

                    companion_warmup_paths = native_workflow_prefs.find_exclusive_bound_warmup_paths(
                        repo,
                        owner_id,
                        trashed_canvas_without_counterpart,
                        drive_account_id=resolved_account_id,
                    )
                except Exception:
                    log.debug("Failed resolving companion warmup files for trash", exc_info=True)
                    companion_warmup_paths = []
                warmup_root = source_roots.get("warmup")
                for wpath in companion_warmup_paths:
                    if wpath in trashed_warmup_paths:
                        continue
                    trashed_warmup_paths.add(wpath)
                    if warmup_root:
                        wloc = wdrive.locate_workflow_file(warmup_root, wpath)
                        if wloc:
                            wmeta, wparent = wloc
                            changes.append((wmeta, wparent, None, (), []))
                            deactivated_ids.add(wmeta["id"])
                            processed.append(
                                {"source": "warmup", "path": wpath, "action": "trash", "companion": True}
                            )

            plugin_result = None
            if plugin_paths:
                wf_plugins_fid = wdrive.find_child_folder(nc_fid, "plugins", create=False)
                if wf_plugins_fid:
                    _reconcile_pending_plugin_commit(
                        repo, owner_id, resolved_account_id, wdrive, wf_plugins_fid, write_lease=write_lease
                    )
            if plugin_paths and not also_plugins.get("force_in_use"):
                _check_plugins_in_use(
                    repo, owner_id, wdrive, plugin_paths,
                    drive_account_id=resolved_account_id,
                    deactivated_workflow_ids=frozenset(deactivated_ids),
                    activated_workflow_ids=frozenset(activated_ids),
                )
            try:
                with _drive_changes() as undo:
                    for file_meta, src_parent, dst_key, subdirs, existing in changes:
                        file_id = file_meta["id"]
                        if dst_key is None:
                            undo.append(partial(wdrive.trash_file, file_id, trashed=False))
                            wdrive.trash_file(file_id)
                            continue
                        dst_root = source_roots[dst_key]
                        if not dst_root:
                            root_parts = ("workflows-archived",) if dst_key == "archived" else ("user", "default", "workflows")
                            dst_root = wdrive.find_folder_path(nc_fid, root_parts, create=True)
                            assert dst_root is not None
                            source_roots[dst_key] = dst_root
                        dst_parent = wdrive.find_folder_path(dst_root, subdirs, create=True)
                        assert dst_parent is not None
                        for dup in existing:
                            undo.append(partial(wdrive.trash_file, dup["id"], trashed=False))
                            wdrive.trash_file(dup["id"])
                        undo.append(partial(wdrive.restore_move, file_id, file_meta["name"], src_parent, dst_parent))
                        wdrive.move_file(file_id, src_parent, dst_parent)
                    if plugin_paths:
                        plugin_result = _execute_plugin_mutation(
                            repo, owner_id, wdrive,
                            action=also_plugins["action"], paths=plugin_paths, force_in_use=True,
                            drive_account_id=resolved_account_id,
                            write_lease=write_lease,
                        )
            finally:
                invalidate_workspace_cache(owner_id, repo=repo)
                invalidate_drive_usage_cache(owner_id)

            if action == "trash":
                try:
                    from . import native_workflow_prefs

                    pref_refs_to_remove: list[tuple[str, str]] = [
                        ("comfy", cpath) for cpath in trashed_canvas_without_counterpart
                    ]
                    for wpath in sorted(trashed_warmup_paths):
                        pref_refs_to_remove.append(("warmup", wpath))
                        native_workflow_prefs.remove_cached_api_doc(
                            repo, owner_id, wpath, drive_account_id=resolved_account_id
                        )
                        native_workflow_prefs.clear_bindings_for_api_path(
                            repo, owner_id, wpath, drive_account_id=resolved_account_id
                        )
                    if pref_refs_to_remove:
                        native_workflow_prefs.remove_workflow_prefs(
                            repo, owner_id, pref_refs_to_remove, drive_account_id=resolved_account_id
                        )
                except Exception:
                    log.debug("Failed cleaning workflow prefs/API cache after trash", exc_info=True)

            return {
                "action": action,
                "processed": processed,
                "plugins_result": plugin_result,
            }
        except APIError:
            raise
        except (DriveError, GoogleError) as exc:
            raise APIError("WORKSPACE_DRIVE_ERROR", f"工作流操作失败：{exc}", 502) from exc
        finally:
            if owns_storage:
                storage.close()


def rollback_plugins(
    repo,
    owner_id: str,
    *,
    generation: str,
    account_id: str | None = None,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    if not isinstance(generation, str) or not _HEX64_RE.fullmatch(generation):
        raise APIError("WORKSPACE_INVALID_GENERATION", "目标快照 generation 必须为 64 位 SHA256", 422)

    with _offline_write_guard(repo, owner_id, reason="plugins:rollback") as write_lease:
        storage, owns_storage, resolved_account_id, _ = _open_drive_for(repo, owner_id, drive=drive, account_id=account_id)
        if storage is None:
            raise APIError("DRIVE_NOT_CONNECTED", "尚未连接 Google Drive 账号", 503)
        try:
            wdrive = _WorkspaceDrive(storage, owner_id, write_guard=write_lease.ensure_held)
            owner_fid = wdrive.find_owner_folder(create=False)
            nc_fid = wdrive.find_native_subdir_folder(owner_fid, create=False) if owner_fid else None
            plugins_fid = wdrive.find_child_folder(nc_fid, "plugins", create=False) if nc_fid else None
            if not plugins_fid:
                raise APIError("WORKSPACE_NOT_FOUND", "Drive 中尚无插件历史记录", 404)

            _reconcile_pending_plugin_commit(
                repo, owner_id, resolved_account_id, wdrive, plugins_fid, write_lease=write_lease
            )

            history_fid = wdrive.find_child_folder(plugins_fid, "history", create=False)
            if not history_fid:
                raise APIError("WORKSPACE_NOT_FOUND", "未找到历史快照目录", 404)
            hist_files = wdrive.find_files_by_name(history_fid, f"{generation}.json")
            if not hist_files:
                raise APIError("WORKSPACE_NOT_FOUND", f"未找到指定历史快照：{generation[:8]}", 404)

            try:
                target_doc = wdrive.download_json(hist_files[0]["id"], max_bytes=4 * 1024 * 1024)
            except ValueError as exc:
                raise APIError("WORKSPACE_MANIFEST_INVALID", f"Drive 历史清单（{generation[:8]}）JSON 格式无效", 502) from exc
            target_manifest = _validate_manifest_doc(
                target_doc,
                label=f"history/{generation[:8]}",
            )
            if target_manifest["generation"] != generation:
                raise APIError("WORKSPACE_MANIFEST_INVALID", "历史快照 generation 与文件内容不匹配", 502)

            saved = _load_plugin_settings(repo, owner_id, resolved_account_id)
            children_map, truncated = _bulk_list_app_entries(wdrive.storage)
            if truncated:
                raise APIError("WORKSPACE_DRIVE_INCOMPLETE", "Drive 文件列表不完整，无法安全回滚插件快照", 502)
            wdrive.register_verified_tree(nc_fid, children_map)
            bundle = _read_plugins_bundle(
                wdrive,
                children_map,
                plugins_fid,
                saved,
                strict_core=True,
                allow_saved_fallback=False,
            )
            objects_map = bundle["objects"]

            missing = [
                str(p.get("path") or p.get("archive"))
                for p in target_manifest["plugins"]
                if isinstance(p, dict) and str(p.get("archive") or "") not in objects_map
            ]
            if missing:
                raise APIError(
                    "ROLLBACK_ARCHIVE_MISSING",
                    f"该历史快照缺少以下插件归档（可能已被清理），无法回滚：{'、'.join(missing[:5])}",
                    409,
                )

            restored_paths = {str(p["path"]) for p in target_manifest["plugins"] if isinstance(p, dict) and p.get("path")}
            remaining_disabled = [d for d in bundle["disabled"] if d["entry"]["path"] not in restored_paths]
            disabled_changed = len(remaining_disabled) != len(bundle["disabled"])

            manifest = _commit_plugin_manifest(
                repo,
                owner_id,
                wdrive,
                plugins_fid,
                action="rollback",
                drive_account_id=resolved_account_id,
                new_plugins=target_manifest["plugins"],
                new_disabled=remaining_disabled,
                disabled_changed=disabled_changed,
                base_snapshot=target_manifest.get("snapshot"),
                base_head_generation=(bundle["head"] or {}).get("generation"),
                base_pending_generation=(bundle["pending"] or {}).get("generation"),
                existing_history=bundle["history"],
                write_lease=write_lease,
            )
            return {
                "generation": manifest["generation"],
                "plugin_count": len(manifest["plugins"]),
            }
        except APIError:
            raise
        except (DriveError, GoogleError) as exc:
            raise APIError("WORKSPACE_DRIVE_ERROR", f"回滚插件快照失败：{exc}", 502) from exc
        finally:
            if owns_storage:
                storage.close()


def delete_env_caches(
    repo,
    owner_id: str,
    *,
    keys: list[str] | None = None,
    delete_all: bool = False,
    account_id: str | None = None,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    clean_keys = [k.strip() for k in (keys or []) if isinstance(k, str) and k.strip()]
    if not delete_all and not clean_keys:
        raise APIError("WORKSPACE_INVALID_INPUT", "请指定要删除的缓存 Key 或选择清空全部缓存", 422)
    for k in clean_keys:
        if "/" in k or "\\" in k or ".." in k:
            raise APIError("WORKSPACE_INVALID_INPUT", "缓存 Key 格式无效", 422)

    with _offline_write_guard(repo, owner_id, reason="env_cache:delete") as write_lease:
        storage, owns_storage, _, _ = _open_drive_for(repo, owner_id, drive=drive, account_id=account_id)
        if storage is None:
            raise APIError("DRIVE_NOT_CONNECTED", "尚未连接 Google Drive 账号", 503)
        deleted_files = 0
        try:
            wdrive = _WorkspaceDrive(storage, owner_id, write_guard=write_lease.ensure_held)
            owner_fid = wdrive.find_owner_folder(create=False)
            nc_fid = wdrive.find_native_subdir_folder(owner_fid, create=False) if owner_fid else None
            ec_fid = wdrive.find_child_folder(nc_fid, "env-cache", create=False) if nc_fid else None
            if not ec_fid:
                return {"deleted_keys": [], "deleted_files": 0, "freed_bytes": 0}

            files = wdrive.list_children(ec_fid)
            target_set = set(clean_keys)
            deleted_keys: set[str] = set()
            freed_bytes = 0
            for item in files:
                name = str(item.get("name") or "")
                key = None
                if name.endswith(".tar.gz"):
                    key = name[: -len(".tar.gz")]
                elif name.endswith(".meta.json"):
                    key = name[: -len(".meta.json")]
                if not delete_all and (key is None or key not in target_set):
                    continue
                if key is None and not delete_all:
                    continue
                wdrive.delete_file_permanent(str(item["id"]))
                deleted_files += 1
                freed_bytes += _int_or_zero(item.get("size"))
                if key:
                    deleted_keys.add(key)

            return {
                "deleted_keys": sorted(deleted_keys),
                "deleted_files": deleted_files,
                "freed_bytes": freed_bytes,
            }
        except APIError:
            raise
        except (DriveError, GoogleError) as exc:
            raise APIError("WORKSPACE_DRIVE_ERROR", f"清理构建缓存失败：{exc}", 502) from exc
        finally:
            if deleted_files > 0:
                invalidate_workspace_cache(owner_id, repo=repo)
                invalidate_drive_usage_cache(owner_id)
            if owns_storage:
                storage.close()


def cleanup_orphan_objects(
    repo,
    owner_id: str,
    *,
    keep_history: int = DEFAULT_KEEP_HISTORY,
    dry_run: bool = False,
    account_id: str | None = None,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    if type(keep_history) is not int or not 1 <= keep_history <= MAX_HISTORY_ENTRIES:
        raise APIError("WORKSPACE_INVALID_INPUT", f"keep_history 必须为 1 到 {MAX_HISTORY_ENTRIES} 之间的整数", 422)

    def _run_scan_and_delete(
        storage: DriveStorage,
        resolved_account_id: str | None,
        write_lease: _WorkspaceWriteLease | None = None,
    ) -> dict[str, Any]:
        write_guard = write_lease.ensure_held if write_lease is not None else None
        wdrive = _WorkspaceDrive(storage, owner_id, write_guard=write_guard)
        owner_fid = wdrive.find_owner_folder(create=False)
        if not owner_fid:
            return {"dry_run": dry_run, "keep_history": keep_history, "deleted_count": 0, "freed_bytes": 0, "items": []}
        if write_lease is not None:
            nc_fid = wdrive.find_native_subdir_folder(owner_fid, create=False)
            plugins_fid = wdrive.find_child_folder(nc_fid, "plugins", create=False) if nc_fid else None
            if plugins_fid:
                _reconcile_pending_plugin_commit(
                    repo, owner_id, resolved_account_id, wdrive, plugins_fid, write_lease=write_lease
                )
        saved = _load_plugin_settings(repo, owner_id, resolved_account_id)
        children_map, truncated = _bulk_list_app_entries(wdrive.storage)
        if truncated:
            raise APIError("WORKSPACE_DRIVE_INCOMPLETE", "Drive 文件列表不完整，无法安全清理插件归档", 502)
        nc_dir = _tree_find_child(children_map, owner_fid, wdrive.native_subdir, is_folder=True)
        if nc_dir:
            wdrive.register_verified_tree(nc_dir["id"], children_map)
        pl_dir = _tree_find_child(children_map, nc_dir["id"], "plugins", is_folder=True) if nc_dir else None
        if not pl_dir:
            return {"dry_run": dry_run, "keep_history": keep_history, "deleted_count": 0, "freed_bytes": 0, "items": []}

        bundle = _read_plugins_bundle(wdrive, children_map, pl_dir["id"], saved, strict=True, allow_saved_fallback=False)
        report = _compute_orphan_objects(bundle, keep_history=keep_history)
        if dry_run:
            return {
                "dry_run": True,
                "keep_history": report["keep_history"],
                "deleted_count": report["orphan_count"],
                "freed_bytes": report["orphan_bytes"],
                "protected_count": report["protected_count"],
                "items": report["items"],
            }

        deleted_count = 0
        freed_bytes = 0
        try:
            for item in report["items"]:
                wdrive.delete_file_permanent(item["id"])
                for dup_id in item.get("duplicate_ids") or []:
                    wdrive.delete_file_permanent(dup_id)
                deleted_count += 1
                freed_bytes += item["size_bytes"]
        finally:
            if deleted_count > 0:
                invalidate_workspace_cache(owner_id, repo=repo)
                invalidate_drive_usage_cache(owner_id)

        return {
            "dry_run": False,
            "keep_history": report["keep_history"],
            "deleted_count": deleted_count,
            "freed_bytes": freed_bytes,
            "protected_count": report["protected_count"],
            "items": report["items"],
        }

    if dry_run:
        storage, owns_storage, resolved_account_id, _ = _open_drive_for(repo, owner_id, drive=drive, account_id=account_id)
        if storage is None:
            raise APIError("DRIVE_NOT_CONNECTED", "尚未连接 Google Drive 账号", 503)
        try:
            return _run_scan_and_delete(storage, resolved_account_id)
        except (DriveError, GoogleError) as exc:
            raise APIError("WORKSPACE_DRIVE_ERROR", f"扫描孤立归档失败：{exc}", 502) from exc
        finally:
            if owns_storage:
                storage.close()

    with _offline_write_guard(repo, owner_id, reason="orphan_objects:cleanup") as write_lease:
        storage, owns_storage, resolved_account_id, _ = _open_drive_for(repo, owner_id, drive=drive, account_id=account_id)
        if storage is None:
            raise APIError("DRIVE_NOT_CONNECTED", "尚未连接 Google Drive 账号", 503)
        try:
            return _run_scan_and_delete(storage, resolved_account_id, write_lease=write_lease)
        except APIError:
            raise
        except (DriveError, GoogleError) as exc:
            raise APIError("WORKSPACE_DRIVE_ERROR", f"清理孤立归档失败：{exc}", 502) from exc
        finally:
            if owns_storage:
                storage.close()


_WORKFLOW_SOURCE_ROOTS: dict[str, tuple[str, ...]] = {
    "comfy": ("user", "default", "workflows"),
    "archived": ("workflows-archived",),
    "warmup": ("warmup",),
}


def read_workflow_content(
    repo,
    owner_id: str,
    *,
    source: str,
    path: str,
    account_id: str | None = None,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    """Read a native ComfyUI workflow JSON directly from Google Drive (safe online or offline)."""
    if source not in _WORKFLOW_SOURCE_ROOTS:
        raise APIError("WORKSPACE_INVALID_SOURCE", "工作流来源无效，仅支持 comfy / archived / warmup", 422)
    relpath = _validate_workflow_relpath(path)
    storage, owns_storage, resolved_account_id, _ = _open_drive_for(repo, owner_id, drive=drive, account_id=account_id)
    if storage is None:
        raise APIError("DRIVE_NOT_CONNECTED", "尚未连接 Google Drive 账号", 503)
    try:
        wdrive = _WorkspaceDrive(storage, owner_id)
        owner_fid = wdrive.find_owner_folder(create=False)
        nc_fid = wdrive.find_native_subdir_folder(owner_fid, create=False) if owner_fid else None
        if not nc_fid:
            raise APIError("WORKSPACE_NOT_FOUND", "尚未在 Google Drive 中找到原生工作流目录", 404)
        root_fid = wdrive.find_folder_path(nc_fid, _WORKFLOW_SOURCE_ROOTS[source], create=False)
        if not root_fid:
            raise APIError("WORKSPACE_NOT_FOUND", f"未找到工作流：{relpath}", 404)
        parts = relpath.split("/")
        parent_fid = wdrive.find_folder_path(root_fid, tuple(parts[:-1]), create=False) if len(parts) > 1 else root_fid
        if not parent_fid:
            raise APIError("WORKSPACE_NOT_FOUND", f"未找到工作流：{relpath}", 404)
        matches = wdrive.find_files_by_name(parent_fid, parts[-1])
        if not matches:
            raise APIError("WORKSPACE_NOT_FOUND", f"未找到工作流：{relpath}", 404)
        file_meta = matches[0]
        known_size = _int_or_zero(file_meta.get("size")) or None
        try:
            parsed = wdrive.download_json(file_meta["id"], known_size=known_size)
        except ValueError as exc:
            raise APIError("WORKFLOW_INVALID_JSON", f"工作流文件 JSON 解析失败：{exc}", 422) from exc
        if not isinstance(parsed, dict):
            raise APIError("WORKFLOW_INVALID_JSON", "工作流 JSON 根节点必须是对象", 422)
        return {
            "source": source,
            "path": relpath,
            "workflow": parsed,
            "file_id": file_meta["id"],
            "size_bytes": _int_or_zero(file_meta.get("size")),
            "modified_at": _iso_to_epoch(file_meta.get("modifiedTime")),
            "drive_account_id": resolved_account_id,
            "source_origin": "drive",
        }
    except APIError:
        raise
    except (DriveError, GoogleError) as exc:
        raise APIError("WORKSPACE_DRIVE_ERROR", f"读取工作流失败：{exc}", 502) from exc
    finally:
        if owns_storage:
            storage.close()


def import_workflow_offline(
    repo,
    owner_id: str,
    *,
    path: str,
    workflow: dict[str, Any],
    target: str = "comfy",
    overwrite: bool = False,
    account_id: str | None = None,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    """Write a native ComfyUI workflow JSON directly to Google Drive while native runtime is offline."""
    if target not in {"comfy", "warmup"}:
        raise APIError("WORKSPACE_INVALID_SOURCE", "目标目录仅支持 comfy 或 warmup", 422)
    relpath = _validate_workflow_relpath(path)
    if not isinstance(workflow, dict) or not workflow:
        raise APIError("WORKFLOW_INVALID_JSON", "请提供有效的工作流 JSON 对象", 422)
    try:
        encoded_size = len(json.dumps(workflow, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise APIError("WORKFLOW_INVALID_JSON", "工作流 JSON 包含非法数值（如 NaN / Infinity）", 422) from exc
    max_import_bytes = min(MAX_WORKFLOW_JSON_BYTES, 16 * 1024 * 1024)
    if encoded_size > max_import_bytes:
        raise APIError("WORKSPACE_FILE_TOO_LARGE", f"工作流 JSON 超过 {max_import_bytes // (1024 * 1024)} MiB 大小上限", 413)

    with _offline_write_guard(repo, owner_id, reason="workflows:import") as write_lease:
        storage, owns_storage, resolved_account_id, _ = _open_drive_for(repo, owner_id, drive=drive, account_id=account_id)
        if storage is None:
            raise APIError("DRIVE_NOT_CONNECTED", "尚未连接 Google Drive 账号", 503)
        try:
            wdrive = _WorkspaceDrive(storage, owner_id, write_guard=write_lease.ensure_held)
            owner_fid = wdrive.find_owner_folder(create=True)
            assert owner_fid is not None
            nc_fid = wdrive.find_native_subdir_folder(owner_fid, create=True)
            assert nc_fid is not None
            root_fid = wdrive.find_folder_path(nc_fid, _WORKFLOW_SOURCE_ROOTS[target], create=True)
            assert root_fid is not None
            parts = relpath.split("/")
            parent_fid = (
                wdrive.find_folder_path(root_fid, tuple(parts[:-1]), create=True)
                if len(parts) > 1
                else root_fid
            )
            assert parent_fid is not None
            existing = wdrive.find_files_by_name(parent_fid, parts[-1])
            if existing and not overwrite:
                raise APIError("WORKFLOW_CONFLICT", f"工作流「{relpath}」已存在，如需覆盖请勾选覆盖选项", 409)
            file_id = wdrive.write_json_inplace(parent_fid, parts[-1], workflow)
            if target == "warmup":
                try:
                    from . import native_workflow_prefs
                    from .model_dependencies import _is_api_prompt_graph, _is_visual_workflow

                    api_candidate = (
                        workflow
                        if _is_api_prompt_graph(workflow) and not _is_visual_workflow(workflow)
                        else (workflow.get("prompt") if isinstance(workflow.get("prompt"), dict) and _is_api_prompt_graph(workflow["prompt"]) else None)
                    )
                    if api_candidate is not None:
                        native_workflow_prefs.upsert_cached_api_doc(
                            repo,
                            owner_id,
                            relpath,
                            api_candidate,
                            file_id=file_id,
                            modified_at=time.time(),
                            size_bytes=encoded_size,
                            drive_account_id=resolved_account_id,
                        )
                except Exception:
                    log.debug("Failed persisting imported warmup API doc to local cache", exc_info=True)
            invalidate_workspace_cache(owner_id, repo=repo)
            invalidate_drive_usage_cache(owner_id)
            return {
                "mode": "offline",
                "source": target,
                "path": relpath,
                "file_id": file_id,
                "size_bytes": encoded_size,
                "drive_account_id": resolved_account_id,
            }
        except APIError:
            raise
        except (DriveError, GoogleError) as exc:
            raise APIError("WORKSPACE_DRIVE_ERROR", f"写入 Google Drive 工作流失败：{exc}", 502) from exc
        finally:
            if owns_storage:
                storage.close()
