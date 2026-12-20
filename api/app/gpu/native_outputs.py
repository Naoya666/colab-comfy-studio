"""Browse, favorite, thumbnail-cache, stream, import, and trash Native ComfyUI Drive outputs."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlsplit
from zoneinfo import ZoneInfo

import httpx
from PIL import Image, ImageOps

from app.common import APIError
from app.config import settings
from app.presenters import public_asset
from app.storage import save_asset

from .drive import FOLDER_MIME, DriveError, DriveStorage
from .drive_crypto import AuthenticationError, FormatError, IntegrityError
from .drive_encrypted_reader import (
    _GLOBAL_THUMB_DECODE_SEMAPHORE,
    DriveEncryptedReader,
    EncryptedObjectUnavailableError,
    EncryptedReaderError,
    EncryptedReaderVaultError,
    HeaderReadResult,
    RemoteObjectMeta,
    RemoteVersionChangedError,
    UpstreamRangeError,
    detect_actual_media_mime,
    is_encrypted_drive_candidate,
)
from .drive_encrypted_reader import (
    STATUS_CATEGORY_CONFLICT as ENC_STATUS_CATEGORY_CONFLICT,
)
from .drive_encrypted_reader import (
    STATUS_LEGACY_X25519 as ENC_STATUS_LEGACY_X25519,
)
from .drive_encrypted_reader import (
    STATUS_MISSING_KEY as ENC_STATUS_MISSING_KEY,
)
from .drive_encrypted_reader import (
    STATUS_OK as ENC_STATUS_OK,
)
from .drive_encrypted_reader import (
    STATUS_PLAINTEXT as ENC_STATUS_PLAINTEXT,
)
from .drive_encrypted_reader import (
    STATUS_PROPERTY_CONFLICT as ENC_STATUS_PROPERTY_CONFLICT,
)
from .drive_encrypted_reader import (
    STATUS_UNSUPPORTED_VERSION as ENC_STATUS_UNSUPPORTED_VERSION,
)
from .drive_encrypted_reader import (
    STATUS_VAULT_ERROR as ENC_STATUS_VAULT_ERROR,
)
from .drive_usage import invalidate_drive_usage_cache, resolve_owner_drive_account
from .drive_vault import VaultScope
from .google import GoogleError
from .native_drive_scope import DEFAULT_NATIVE_DRIVE_SUBDIR, native_drive_subdir

log = logging.getLogger(__name__)

FILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,200}$")
MEDIA_MIMES = frozenset({
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "video/mp4",
    "video/webm",
})
EXT_TO_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}

LIST_CACHE_TTL = 60.0
BG_SYNC_ERROR_COOLDOWN = 15.0
MAX_OUTPUT_FILES = 3000
MAX_OUTPUT_FOLDERS = 250
MAX_OUTPUT_DEPTH = 6
MAX_BULK_PAGES = 25
MAX_SUBTREE_PAGES_PER_FOLDER = 25
MAX_CHANGE_PAGES = 20
MAX_THUMB_SOURCE_BYTES = 32 * 1024 * 1024
PREVIEW_MAX_DIM = 1600
PREVIEW_WEBP_QUALITY = 88
MAX_PREVIEW_SOURCE_BYTES = 64 * 1024 * 1024
_MAX_PREVIEW_PIXELS = 40_000_000
_PREVIEW_MTIME_TOUCH_INTERVAL = 60.0

SNAPSHOT_SCHEMA = 1
SNAPSHOT_KIND = "native_outputs_index"

_OUTPUT_ITEM_FIELDS = (
    "id,name,mimeType,size,version,headRevisionId,parents,md5Checksum,createdTime,modifiedTime,thumbnailLink,appProperties,"
    "imageMediaMetadata(width,height),videoMediaMetadata(width,height,durationMillis)"
)

_LIST_LOCK = threading.Lock()
_LIST_CACHE: dict[tuple[str, str | None, str], tuple[float, list[dict[str, Any]], str | None]] = {}
_SNAPSHOT_META: dict[tuple[str, str | None, str], dict[str, Any]] = {}
_SCAN_LOCKS_GUARD = threading.Lock()
_SCAN_LOCKS: dict[tuple[str, str | None, str], threading.Lock] = {}
_BG_SYNC_GUARD = threading.Lock()
_BG_SYNC_INFLIGHT: set[tuple[str, str | None, str]] = set()
_BG_SYNC_ERRORS: dict[tuple[str, str | None, str], tuple[float, str]] = {}
_SNAPSHOT_DB_LOCK = threading.Lock()
_IMGBED_MAP_LOCK = threading.Lock()
_FAVORITES_LOCK = threading.Lock()
_DAILY_STATS_LOCK = threading.Lock()
_CACHE_GEN: dict[tuple[str, str | None, str], int] = {}
_OWNER_CACHE_GEN: dict[str, int] = {}
_GLOBAL_CACHE_GEN: list[int] = [0]
_PREVIEW_LOCKS_GUARD = threading.Lock()
_PREVIEW_LOCKS: dict[tuple[str, str, str], tuple[threading.Lock, int]] = {}
_PREVIEW_TRIM_LOCK = threading.Lock()


def _outputs_cache_key(
    owner_id: str,
    account_id: str | None,
    subdir: str | None = None,
) -> tuple[str, str | None, str]:
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    return (owner_id, account_id, resolved_subdir)


def _snapshot_cache_generation(cache_key: tuple[str, str | None, str]) -> tuple[int, int, int]:
    return (
        _GLOBAL_CACHE_GEN[0],
        _OWNER_CACHE_GEN.get(cache_key[0], 0),
        _CACHE_GEN.get(cache_key, 0),
    )


def _extract_store(obj: Any):
    """Unwrap Repository / DriveStorage / Store to the underlying Store if available."""
    seen: set[int] = set()
    cur = obj
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        nxt = getattr(cur, "store", None)
        if nxt is None:
            break
        cur = nxt
    if cur is not None and hasattr(cur, "get") and hasattr(cur, "create") and hasattr(cur, "update"):
        return cur
    return None


def _snapshot_key(owner_id: str, account_id: str | None, subdir: str | None = None) -> str:
    acct = account_id if account_id else "__default__"
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    if resolved_subdir == DEFAULT_NATIVE_DRIVE_SUBDIR:
        raw = f"{owner_id}\x00{acct}"
    else:
        raw = f"{owner_id}\x00{acct}\x00{resolved_subdir}"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:32]
    return f"native-outputs-index:{digest}"


def _load_persisted_snapshot(
    store: Any,
    owner_id: str,
    account_id: str | None,
    *,
    subdir: str | None = None,
) -> dict[str, Any] | None:
    st = _extract_store(store)
    if st is None:
        return None
    key = _snapshot_key(owner_id, account_id, subdir=subdir)
    try:
        with _SNAPSHOT_DB_LOCK:
            row = st.get("settings", key, owner_id)
    except Exception:  # noqa: BLE001 - best-effort persistent cache
        return None
    if not isinstance(row, dict) or row.get("kind") != SNAPSHOT_KIND:
        return None
    if row.get("schema") != SNAPSHOT_SCHEMA:
        return None
    synced_at = row.get("synced_at")
    items = row.get("items")
    if not isinstance(synced_at, (int, float)) or not isinstance(items, list):
        return None
    output_folder_id = row.get("output_folder_id")
    if output_folder_id is not None and not isinstance(output_folder_id, str):
        output_folder_id = None
    change_page_token = row.get("change_page_token")
    if not isinstance(change_page_token, str) or not change_page_token.strip():
        change_page_token = None
    raw_folders = row.get("folders")
    folders: dict[str, dict[str, Any]] = {}
    if isinstance(raw_folders, dict):
        for fid, meta in raw_folders.items():
            if isinstance(fid, str) and fid and isinstance(meta, dict):
                folders[fid] = {
                    "name": str(meta.get("name") or ""),
                    "parent": meta.get("parent") if isinstance(meta.get("parent"), str) else None,
                    "subfolder": str(meta.get("subfolder") or ""),
                    "depth": int(meta.get("depth") or 0),
                }
    normalized_items = [dict(item) for item in items if isinstance(item, dict) and item.get("id")]
    return {
        "synced_at": float(synced_at),
        "items": normalized_items,
        "output_folder_id": output_folder_id,
        "folders": folders,
        "change_page_token": change_page_token,
        "account_alias": row.get("account_alias"),
    }


def _save_persisted_snapshot(
    store: Any,
    owner_id: str,
    account_id: str | None,
    account_alias: str | None,
    *,
    synced_at: float,
    items: list[dict[str, Any]],
    output_folder_id: str | None,
    folders: dict[str, dict[str, Any]],
    change_page_token: str | None,
    subdir: str | None = None,
) -> None:
    st = _extract_store(store)
    if st is None:
        return
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    key = _snapshot_key(owner_id, account_id, subdir=resolved_subdir)
    payload = {
        "schema": SNAPSHOT_SCHEMA,
        "kind": SNAPSHOT_KIND,
        "account_id": account_id,
        "account_alias": account_alias,
        "native_drive_subdir": resolved_subdir,
        "output_folder_id": output_folder_id,
        "change_page_token": change_page_token,
        "synced_at": float(synced_at),
        "folders": folders,
        "items": items,
    }
    try:
        with _SNAPSHOT_DB_LOCK:
            existing = st.get("settings", key, owner_id)
            if existing:
                st.update("settings", key, payload, owner_id)
            else:
                st.create("settings", owner_id, payload, record_id=key)
    except Exception:  # noqa: BLE001 - best-effort persistent cache
        log.debug("Failed saving native outputs snapshot for owner=%s", owner_id, exc_info=True)


def _delete_persisted_snapshots(
    store: Any,
    owner_id: str,
    account_id: str | None = None,
    *,
    subdir: str | None = None,
) -> None:
    st = _extract_store(store)
    if st is None:
        return
    try:
        with _SNAPSHOT_DB_LOCK:
            if account_id is not None:
                key = _snapshot_key(owner_id, account_id, subdir=subdir)
                if st.get("settings", key, owner_id) is not None:
                    st.delete("settings", key, owner_id)
                return
            for row in st.list("settings", owner_id):
                if isinstance(row, dict) and row.get("kind") == SNAPSHOT_KIND and row.get("id"):
                    if subdir is not None:
                        row_subdir = row.get("native_drive_subdir") or DEFAULT_NATIVE_DRIVE_SUBDIR
                        if row_subdir != subdir:
                            continue
                    st.delete("settings", str(row["id"]), owner_id)
    except Exception:  # noqa: BLE001 - best-effort cleanup
        log.debug("Failed clearing persisted native outputs snapshot for owner=%s", owner_id, exc_info=True)


def _scan_lock_for(cache_key: tuple[str, str | None, str]) -> threading.Lock:
    with _SCAN_LOCKS_GUARD:
        lock = _SCAN_LOCKS.get(cache_key)
        if lock is None:
            lock = threading.Lock()
            _SCAN_LOCKS[cache_key] = lock
        return lock


def invalidate_native_outputs_cache(
    owner_id: str | None = None,
    *,
    store: Any = None,
    account_id: str | None = None,
    subdir: str | None = None,
) -> None:
    with _LIST_LOCK:
        if owner_id is None:
            _GLOBAL_CACHE_GEN[0] += 1
            _LIST_CACHE.clear()
            _SNAPSHOT_META.clear()
        else:
            if account_id is None and subdir is None:
                _OWNER_CACHE_GEN[owner_id] = _OWNER_CACHE_GEN.get(owner_id, 0) + 1
            else:
                target_subdirs = {subdir} if subdir is not None else {
                    native_drive_subdir(),
                    *{k[2] for k in _LIST_CACHE.keys() if k[0] == owner_id and (account_id is None or k[1] == account_id)},
                    *{k[2] for k in _SNAPSHOT_META.keys() if k[0] == owner_id and (account_id is None or k[1] == account_id)},
                    *{k[2] for k in _CACHE_GEN.keys() if k[0] == owner_id and (account_id is None or k[1] == account_id)},
                }
                for sub in target_subdirs:
                    if account_id is not None:
                        ck = (owner_id, account_id, sub)
                        _CACHE_GEN[ck] = _CACHE_GEN.get(ck, 0) + 1
                    else:
                        for k in list(_CACHE_GEN.keys()):
                            if k[0] == owner_id and k[2] == sub:
                                _CACHE_GEN[k] = _CACHE_GEN.get(k, 0) + 1
            for key in [
                k for k in list(_LIST_CACHE.keys())
                if k[0] == owner_id
                and (account_id is None or k[1] == account_id)
                and (subdir is None or k[2] == subdir)
            ]:
                _LIST_CACHE.pop(key, None)
            for key in [
                k for k in list(_SNAPSHOT_META.keys())
                if k[0] == owner_id
                and (account_id is None or k[1] == account_id)
                and (subdir is None or k[2] == subdir)
            ]:
                _SNAPSHOT_META.pop(key, None)
    with _BG_SYNC_GUARD:
        if owner_id is None:
            _BG_SYNC_ERRORS.clear()
        else:
            for key in [
                k for k in list(_BG_SYNC_ERRORS.keys())
                if k[0] == owner_id
                and (account_id is None or k[1] == account_id)
                and (subdir is None or k[2] == subdir)
            ]:
                _BG_SYNC_ERRORS.pop(key, None)
    if store is not None and owner_id is not None:
        _delete_persisted_snapshots(store, owner_id, account_id=account_id, subdir=subdir)


def _favorites_key(owner_id: str) -> str:
    return "native-output-favorites:" + hashlib.sha256(owner_id.encode()).hexdigest()[:32]


def _load_favorites(store, owner_id: str) -> set[str]:
    row = store.get("settings", _favorites_key(owner_id), owner_id) or {}
    ids = row.get("ids")
    if isinstance(ids, dict):
        return {str(k) for k, v in ids.items() if v}
    if isinstance(ids, list):
        return {str(k) for k in ids if isinstance(k, str)}
    return set()


def _save_favorites(store, owner_id: str, fav_ids: set[str]) -> None:
    key = _favorites_key(owner_id)
    payload = {"kind": "native_output_favorites", "ids": {fid: True for fid in sorted(fav_ids)}}
    existing = store.get("settings", key, owner_id)
    if existing:
        store.update("settings", key, payload, owner_id)
    else:
        store.create("settings", owner_id, payload, record_id=key)


def _mutate_favorites(store, owner_id: str, mutator) -> set[str]:
    with _FAVORITES_LOCK:
        if hasattr(store, "dispatch_lock"):
            deadline = time.monotonic() + 1.5
            while True:
                with store.dispatch_lock() as acquired:
                    if acquired:
                        favs = _load_favorites(store, owner_id)
                        changed = mutator(favs)
                        if changed:
                            _save_favorites(store, owner_id, favs)
                        return favs
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.02, remaining))
        favs = _load_favorites(store, owner_id)
        changed = mutator(favs)
        if changed:
            _save_favorites(store, owner_id, favs)
        return favs


def _imgbed_map_key(owner_id: str) -> str:
    return "native-output-imgbed:" + hashlib.sha256(owner_id.encode()).hexdigest()[:32]


def load_native_output_imgbed_map(store, owner_id: str) -> dict[str, dict[str, Any]]:
    with _IMGBED_MAP_LOCK:
        row = store.get("settings", _imgbed_map_key(owner_id), owner_id) or {}
    raw = row.get("items")
    if not isinstance(raw, dict):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for fid, rec in raw.items():
        if isinstance(fid, str) and isinstance(rec, dict) and rec.get("remote_id"):
            result[fid] = dict(rec)
    return result


def get_native_output_imgbed(store, owner_id: str, file_id: str) -> dict[str, Any] | None:
    return load_native_output_imgbed_map(store, owner_id).get(file_id)


def set_native_output_imgbed(
    store,
    owner_id: str,
    file_id: str,
    record: dict[str, Any] | None,
) -> dict[str, Any] | None:
    key = _imgbed_map_key(owner_id)
    with _IMGBED_MAP_LOCK:
        existing = store.get("settings", key, owner_id)
        raw = existing.get("items") if isinstance(existing, dict) else None
        mapping: dict[str, dict[str, Any]] = {}
        if isinstance(raw, dict):
            for fid, rec in raw.items():
                if isinstance(fid, str) and isinstance(rec, dict) and rec.get("remote_id"):
                    mapping[fid] = dict(rec)
        if record is None:
            if file_id not in mapping:
                return None
            mapping.pop(file_id, None)
        else:
            mapping[file_id] = dict(record)
        payload = {"kind": "native_output_imgbed", "items": mapping}
        if existing:
            store.update("settings", key, payload, owner_id)
        else:
            store.create("settings", owner_id, payload, record_id=key)
    return dict(record) if record is not None else None


def _infer_media_mime(name: str, mime: str) -> str | None:
    if mime in MEDIA_MIMES:
        return mime
    suffix = Path(name).suffix.lower()
    return EXT_TO_MIME.get(suffix)


def _int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def _thumb_dir(owner_id: str) -> Path:
    owner_hash = hashlib.sha256(owner_id.encode()).hexdigest()[:20]
    path = (settings.data_dir / "native-thumb-cache" / owner_hash).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _thumb_path(owner_id: str, file_id: str, revision: str) -> Path:
    safe_rev = re.sub(r"[^A-Za-z0-9_-]+", "", revision)[:32] or "v0"
    root = _thumb_dir(owner_id)
    target = (root / f"{file_id}-{safe_rev}.webp").resolve()
    if not target.is_relative_to(root):
        raise APIError("INVALID_FILE_ID", "无效的缩略图路径", 400)
    return target


def _clear_thumbs(owner_id: str, file_id: str) -> None:
    root = _thumb_dir(owner_id)
    for item in root.glob(f"{file_id}-*.webp"):
        item.unlink(missing_ok=True)


def native_preview_cache_root() -> Path:
    root = (settings.data_dir / "native-preview-cache").resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _preview_dir(owner_id: str) -> Path:
    owner_hash = hashlib.sha256(owner_id.encode()).hexdigest()[:20]
    path = (native_preview_cache_root() / owner_hash).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_revision_token(revision: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "", str(revision or ""))[:32] or "v0"


def _preview_path(owner_id: str, file_id: str, revision: str) -> Path:
    safe_rev = _safe_revision_token(revision)
    root = _preview_dir(owner_id)
    target = (root / f"{file_id}-{safe_rev}.webp").resolve()
    if not target.is_relative_to(root):
        raise APIError("INVALID_FILE_ID", "无效的预览图路径", 400)
    return target


def _clear_previews(owner_id: str, file_id: str) -> None:
    root = (settings.data_dir / "native-preview-cache").resolve()
    owner_hash = hashlib.sha256(owner_id.encode()).hexdigest()[:20]
    owner_dir = (root / owner_hash).resolve()
    if not owner_dir.is_dir() or not owner_dir.is_relative_to(root):
        return
    for item in owner_dir.glob(f"{file_id}-*.webp"):
        item.unlink(missing_ok=True)


def _preview_url_for(file_id: str, mime: str, revision: str | None) -> str | None:
    norm_mime = str(mime or "").lower()
    if not norm_mime.startswith("image/") or norm_mime == "image/gif":
        return None
    rev = str(revision or "0")
    return f"/api/gpu/native/outputs/{quote(file_id, safe='')}/preview?v={quote(rev[:16], safe='')}"


@contextmanager
def _preview_flight_lock(owner_id: str, file_id: str, safe_rev: str):
    key = (owner_id, file_id, safe_rev)
    with _PREVIEW_LOCKS_GUARD:
        entry = _PREVIEW_LOCKS.get(key)
        if entry is None:
            lock = threading.Lock()
            _PREVIEW_LOCKS[key] = (lock, 1)
        else:
            lock, refs = entry
            _PREVIEW_LOCKS[key] = (lock, refs + 1)
    try:
        with lock:
            yield
    finally:
        with _PREVIEW_LOCKS_GUARD:
            cur = _PREVIEW_LOCKS.get(key)
            if cur is not None:
                cur_lock, refs = cur
                if refs <= 1:
                    _PREVIEW_LOCKS.pop(key, None)
                else:
                    _PREVIEW_LOCKS[key] = (cur_lock, refs - 1)


def _preview_cache_max_bytes() -> int:
    return max(1, int(settings.native_preview_cache_mb)) * 1024 * 1024


def _touch_cache_mtime(path: Path) -> None:
    try:
        st = path.stat()
        if (time.time() - st.st_mtime) > _PREVIEW_MTIME_TOUCH_INTERVAL:
            os.utime(path, None)
    except OSError:
        pass


def trim_native_preview_cache(
    *,
    max_bytes: int | None = None,
    exclude_path: Path | None = None,
    root: Path | None = None,
) -> int:
    """Evict least-recently-used preview WebP files globally across all owners when over budget."""
    limit = _preview_cache_max_bytes() if max_bytes is None else max(0, int(max_bytes))
    cache_root = (
        root.resolve()
        if root is not None
        else (settings.data_dir / "native-preview-cache").resolve()
    )
    if not cache_root.is_dir() or cache_root.is_symlink():
        return 0
    exclude_resolved: Path | None = None
    if exclude_path is not None:
        try:
            exclude_resolved = exclude_path.resolve()
        except OSError:
            exclude_resolved = None
    entries: list[tuple[float, int, Path]] = []
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(cache_root, followlinks=False):
        dir_p = Path(dirpath)
        dirnames[:] = [d for d in dirnames if not (dir_p / d).is_symlink()]
        for name in filenames:
            if name.startswith(".") or not name.endswith(".webp"):
                continue
            fp = dir_p / name
            try:
                if fp.is_symlink():
                    continue
                st_info = fp.lstat()
                if not os.path.isfile(fp):
                    continue
            except OSError:
                continue
            total_bytes += int(st_info.st_size)
            try:
                if exclude_resolved is not None and fp.resolve() == exclude_resolved:
                    continue
            except OSError:
                pass
            entries.append((float(st_info.st_mtime), int(st_info.st_size), fp))
    if total_bytes <= limit:
        return 0
    entries.sort(key=lambda item: item[0])
    removed = 0
    for _mtime, sz, fp in entries:
        if total_bytes <= limit:
            break
        try:
            fp.unlink(missing_ok=True)
        except OSError:
            continue
        total_bytes -= sz
        removed += 1
    return removed


def _schedule_preview_cache_trim(exclude_path: Path | None = None) -> None:
    if not _PREVIEW_TRIM_LOCK.acquire(blocking=False):
        return
    captured_root = (settings.data_dir / "native-preview-cache").resolve()
    captured_limit = _preview_cache_max_bytes()

    def _worker() -> None:
        try:
            trim_native_preview_cache(
                max_bytes=captured_limit,
                exclude_path=exclude_path,
                root=captured_root,
            )
        except Exception:  # noqa: BLE001
            log.debug("Native preview cache trim failed", exc_info=True)
        finally:
            _PREVIEW_TRIM_LOCK.release()

    threading.Thread(target=_worker, name="native-preview-lru-trim", daemon=True).start()


def _find_owner_folder(drive: DriveStorage, owner_id: str) -> str | None:
    root_id = None
    files = drive._repo_files()
    for row in files:
        if row.get("kind") == "drive_folder" and row.get("folder_key") == "owner" and drive._account_matches(row):
            remote_id = row.get("remote_id")
            if isinstance(remote_id, str) and remote_id:
                return remote_id
    for row in files:
        if row.get("kind") == "drive_root" and drive._account_matches(row):
            remote_id = row.get("remote_id") or row.get("root_id")
            if isinstance(remote_id, str) and remote_id:
                root_id = remote_id
                break
    if not root_id:
        root_id = drive._find_folder("AI-Studio", "root")
    if not root_id:
        return None
    return drive._find_folder(owner_id, root_id)


def _find_output_folder(
    drive: DriveStorage,
    owner_id: str,
    *,
    subdir: str | None = None,
) -> str | None:
    owner_folder = _find_owner_folder(drive, owner_id)
    if not owner_folder:
        return None
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    native_folder = drive._find_folder(resolved_subdir, owner_folder)
    if not native_folder:
        return None
    return drive._find_folder("output", native_folder)


def _get_encrypted_reader() -> DriveEncryptedReader:
    """Return a scoped VPS encrypted Drive reader (patchable in tests)."""
    return DriveEncryptedReader()


def scope_for_output(
    owner_id: str,
    account_id: str | None,
    subdir: str | None = None,
) -> VaultScope:
    """Build the strict encryption ``VaultScope`` for a Native ComfyUI output owner/account/subdir."""
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    normalized_acct = str(account_id).strip() if account_id else "default"
    return VaultScope(owner_id, normalized_acct or "default", resolved_subdir)


def remote_meta_from_output_item(item: dict[str, Any]) -> RemoteObjectMeta:
    """Reconstruct ``RemoteObjectMeta`` from an indexed encrypted output item."""
    raw_props = item.get("remote_app_properties")
    props = dict(raw_props) if isinstance(raw_props, dict) else {}
    raw_size = item.get("remote_size")
    size = int(raw_size) if isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size >= 0 else None
    raw_version = item.get("drive_version")
    version = str(raw_version).strip() if raw_version not in (None, "") else None
    raw_head_rev = item.get("drive_head_revision_id")
    head_revision_id = str(raw_head_rev).strip() if isinstance(raw_head_rev, str) and raw_head_rev.strip() else None
    raw_md5 = item.get("remote_md5")
    md5 = str(raw_md5).strip().lower() if isinstance(raw_md5, str) and raw_md5.strip() else None
    return RemoteObjectMeta(
        file_id=str(item["id"]),
        name=str(item.get("remote_name") or item.get("filename") or ""),
        parent_relpath=str(item.get("parent_relpath") or "") or None,
        size=size,
        version=version,
        head_revision_id=head_revision_id,
        md5_checksum=md5,
        modified_time=str(item.get("modified_at") or "") or None,
        app_properties=props,
    )


def _api_error_for_encrypted_status(status: str, *, key_id: str | None = None, reason: str | None = None) -> APIError:
    detail = f"：{reason}" if reason else ""
    if status == ENC_STATUS_MISSING_KEY:
        kid_text = f"（指纹 {key_id}）" if key_id else ""
        return APIError("ENCRYPTED_KEY_MISSING", f"缺少解密密钥{kid_text}，请先在设置页导入对应密钥备份", 409)
    if status == ENC_STATUS_LEGACY_X25519:
        return APIError("ENCRYPTED_LEGACY_UNSUPPORTED", "检测到旧版 X25519 实验密文，已隔离且不支持当前版本读取", 422)
    if status == ENC_STATUS_UNSUPPORTED_VERSION:
        return APIError("ENCRYPTED_VERSION_UNSUPPORTED", f"不支持的加密容器版本{detail}", 422)
    if status in {ENC_STATUS_PROPERTY_CONFLICT, ENC_STATUS_CATEGORY_CONFLICT}:
        return APIError("ENCRYPTED_OBJECT_CONFLICT", f"加密对象属性或受管目录类别冲突，已隔离{detail}", 409)
    if status == ENC_STATUS_VAULT_ERROR:
        return APIError("VAULT_ERROR", f"密钥环异常，已阻断读取{detail}", 409)
    return APIError("ENCRYPTED_OBJECT_CORRUPT", f"加密对象损坏或完整性校验失败，已隔离{detail}", 422)


def translate_encrypted_read_error(exc: Exception) -> APIError:
    """Translate encrypted Drive reader / crypto exceptions into fail-closed ``APIError``."""
    if isinstance(exc, APIError):
        return exc
    if isinstance(exc, EncryptedObjectUnavailableError):
        return _api_error_for_encrypted_status(exc.status, key_id=exc.key_id, reason=exc.reason)
    if isinstance(exc, EncryptedReaderVaultError):
        return APIError(exc.code or "VAULT_ERROR", f"密钥环校验失败，已阻断读取：{exc}", 409)
    if isinstance(exc, RemoteVersionChangedError):
        return APIError("DRIVE_VERSION_CHANGED", "云端加密文件在读取期间发生变化，请刷新后重试", 409, True)
    if isinstance(exc, UpstreamRangeError):
        status = exc.status_code if exc.status_code in {404, 410, 416} else 502
        return APIError("DRIVE_STREAM_FAILED", f"读取 Drive 加密切片失败：{exc}", status, True)
    if isinstance(exc, (AuthenticationError, FormatError, IntegrityError)):
        return APIError("ENCRYPTED_OBJECT_CORRUPT", f"密文认证或完整性校验失败：{exc}", 422)
    if isinstance(exc, EncryptedReaderError):
        return APIError("ENCRYPTED_READ_FAILED", f"加密文件读取失败：{exc}", 502, True)
    raise exc


def assert_readable_output_item(item: dict[str, Any]) -> None:
    """Fail closed if an encrypted output item is isolated (missing_key/corrupt/conflict/etc.)."""
    if not item.get("encrypted"):
        return
    status = str(item.get("encrypted_status") or ENC_STATUS_OK)
    if not item.get("readable", True) or status != ENC_STATUS_OK:
        raise _api_error_for_encrypted_status(
            status,
            key_id=item.get("key_id"),
            reason=item.get("encrypted_error"),
        )


def _build_encrypted_output_item(
    entry: dict[str, Any],
    result: HeaderReadResult,
    account_id: str | None,
    account_alias: str | None,
    *,
    parent_id: str | None,
    parent_relpath: str,
) -> dict[str, Any] | None:
    fid = str(entry.get("id") or result.file_id or "")
    remote_name = str(entry.get("name") or "")
    if not fid:
        return None
    if result.status == ENC_STATUS_PLAINTEXT:
        # Truly plaintext object that happened to be inspected.
        plain_sub = parent_relpath[len("output/") :] if parent_relpath.startswith("output/") else ""
        return _build_output_item(entry, plain_sub, account_id, account_alias, parent_id=parent_id)

    resolved_parent = parent_id
    if not resolved_parent:
        parents = entry.get("parents")
        if isinstance(parents, list):
            resolved_parent = next((p for p in parents if isinstance(p, str) and p), None)
    raw_app_props = entry.get("appProperties")
    remote_props = dict(raw_app_props) if isinstance(raw_app_props, dict) else {}
    remote_size = _int_or_none(entry.get("size"))
    remote_md5 = entry.get("md5Checksum")
    drive_version = str(entry["version"]).strip() if entry.get("version") not in (None, "") else None
    drive_head_revision_id = str(entry["headRevisionId"]).strip() if entry.get("headRevisionId") else None
    modified = entry.get("modifiedTime") or entry.get("createdTime")
    created = entry.get("createdTime")

    if result.readable and result.metadata is not None:
        meta = result.metadata
        media_mime = _infer_media_mime(meta.filename, meta.mime)
        if not media_mime:
            # Non-media encrypted ancillary file (e.g. .txt/.json) is excluded from media gallery
            # just like plaintext non-media files, while remaining accessible to migration/offline tools.
            return None
        if "/" in meta.relpath:
            logical_sub, logical_name = meta.relpath.rsplit("/", 1)
        else:
            logical_sub, logical_name = "", meta.relpath
        rev_token = hashlib.sha256(
            f"enc:{result.remote_version}:{meta.plain_sha256}".encode("utf-8")
        ).hexdigest()[:24]
        width = _int_or_none(meta.raw.get("width"))
        height = _int_or_none(meta.raw.get("height"))
        embedded_attr = meta.raw.get("attribution") if isinstance(meta.raw.get("attribution"), dict) else None
        item_doc: dict[str, Any] = {
            "id": fid,
            "filename": logical_name,
            "subfolder": logical_sub,
            "path": meta.relpath,
            "mime": media_mime,
            "size": meta.plain_size,
            "width": width,
            "height": height,
            "md5": None,  # Never expose ciphertext MD5 as plaintext MD5
            "plain_sha256": meta.plain_sha256,
            "modified_at": meta.raw.get("modified_at") or modified,
            "created_at": meta.raw.get("created_at") or created,
            "thumbnail_link": None,  # NEVER use Drive native thumbnailLink for ciphertext
            "revision": rev_token,
            "thumbnail_url": f"/api/gpu/native/outputs/{quote(fid, safe='')}/thumbnail?v={quote(rev_token[:16], safe='')}",
            "preview_url": _preview_url_for(fid, media_mime, rev_token),
            "content_url": f"/api/gpu/native/outputs/{quote(fid, safe='')}/content",
            "parent_id": resolved_parent,
            "parent_relpath": parent_relpath,
            "account_id": account_id,
            "account_alias": account_alias,
            "encrypted": True,
            "readable": True,
            "encrypted_status": ENC_STATUS_OK,
            "key_id": result.key_id,
            "has_thumb": result.has_thumb,
            "remote_name": remote_name,
            "remote_version": result.remote_version,
            "remote_size": result.remote_size if result.remote_size is not None else remote_size,
            "remote_md5": remote_md5,
            "drive_version": drive_version,
            "drive_head_revision_id": drive_head_revision_id,
            "remote_app_properties": remote_props,
        }
        if embedded_attr:
            item_doc["embedded_attribution"] = dict(embedded_attr)
        return item_doc

    # Isolated encrypted object (missing_key, corrupt, unsupported_version, legacy_x25519, conflict, vault_error):
    # visible in gallery with explicit status/key_id/reason, strictly unreadable, never falls back to ciphertext.
    return {
        "id": fid,
        "filename": remote_name or fid,
        "subfolder": "",
        "path": remote_name or fid,
        "mime": "application/octet-stream",
        "size": 0,
        "width": None,
        "height": None,
        "md5": None,
        "modified_at": modified,
        "created_at": created,
        "thumbnail_link": None,
        "revision": f"iso-{result.status}",
        "thumbnail_url": None,
        "preview_url": None,
        "content_url": None,
        "parent_id": resolved_parent,
        "parent_relpath": parent_relpath,
        "account_id": account_id,
        "account_alias": account_alias,
        "encrypted": True,
        "readable": False,
        "encrypted_status": result.status,
        "encrypted_error": result.reason,
        "encrypted_error_code": result.error_code,
        "key_id": result.key_id,
        "has_thumb": False,
        "remote_name": remote_name,
        "remote_version": result.remote_version,
        "remote_size": result.remote_size if result.remote_size is not None else remote_size,
        "remote_md5": remote_md5,
        "drive_version": drive_version,
        "remote_app_properties": remote_props,
    }


def _resolve_encrypted_candidates(
    drive: DriveStorage,
    owner_id: str | None,
    account_id: str | None,
    account_alias: str | None,
    candidates: list[tuple[dict[str, Any], str, str | None]],
    *,
    subdir: str | None = None,
) -> list[dict[str, Any]]:
    """Batch-inspect encrypted output candidates (bounded to cold-start concurrency 4) and build items."""
    if not candidates:
        return []
    resolved_owner = owner_id or getattr(drive, "owner_id", None) or "default"
    scope = scope_for_output(resolved_owner, account_id, subdir=subdir)
    reader = _get_encrypted_reader()
    remote_metas: list[RemoteObjectMeta] = []
    for entry, parent_relpath, _parent_id in candidates:
        remote_metas.append(RemoteObjectMeta.from_drive_dict(entry, parent_relpath=parent_relpath))

    results = reader.inspect_headers_batch(
        drive,
        scope,
        remote_metas,
        expected_category="output",
        use_cache=True,
    )
    built_items: list[dict[str, Any]] = []
    for (entry, parent_relpath, parent_id), hdr_res in zip(candidates, results, strict=True):
        item = _build_encrypted_output_item(
            entry,
            hdr_res,
            account_id,
            account_alias,
            parent_id=parent_id,
            parent_relpath=parent_relpath,
        )
        if item is not None:
            built_items.append(item)
    return built_items


def _build_output_item(
    entry: dict[str, Any],
    subfolder: str,
    account_id: str | None,
    account_alias: str | None,
    *,
    parent_id: str | None = None,
) -> dict[str, Any] | None:
    fid = str(entry.get("id") or "")
    name = str(entry.get("name") or "")
    raw_mime = str(entry.get("mimeType") or "")
    if not fid or not name:
        return None
    mime = _infer_media_mime(name, raw_mime)
    if not mime:
        return None
    img_meta = entry.get("imageMediaMetadata") if isinstance(entry.get("imageMediaMetadata"), dict) else {}
    vid_meta = entry.get("videoMediaMetadata") if isinstance(entry.get("videoMediaMetadata"), dict) else {}
    width = _int_or_none(img_meta.get("width") or vid_meta.get("width"))
    height = _int_or_none(img_meta.get("height") or vid_meta.get("height"))
    rel_path = f"{subfolder}/{name}" if subfolder else name
    md5 = entry.get("md5Checksum")
    modified = entry.get("modifiedTime") or entry.get("createdTime")
    rev = str(md5 or modified or "0")
    resolved_parent = parent_id
    if not resolved_parent:
        parents = entry.get("parents")
        if isinstance(parents, list):
            resolved_parent = next((p for p in parents if isinstance(p, str) and p), None)
    raw_app_props = entry.get("appProperties")
    app_properties: dict[str, str] = {}
    if isinstance(raw_app_props, dict):
        for k in ("st_l", "st_rh", "st_p", "st_u"):
            v = raw_app_props.get(k)
            if isinstance(v, str) and v.strip():
                app_properties[k] = v.strip()
    item_doc = {
        "id": fid,
        "filename": name,
        "subfolder": subfolder,
        "path": rel_path,
        "mime": mime,
        "size": _int_or_none(entry.get("size")) or 0,
        "width": width,
        "height": height,
        "md5": md5,
        "modified_at": modified,
        "created_at": entry.get("createdTime"),
        "thumbnail_link": entry.get("thumbnailLink"),
        "revision": rev,
        "thumbnail_url": f"/api/gpu/native/outputs/{quote(fid, safe='')}/thumbnail?v={quote(rev[:16], safe='')}",
        "preview_url": _preview_url_for(fid, mime, rev),
        "content_url": f"/api/gpu/native/outputs/{quote(fid, safe='')}/content",
        "parent_id": resolved_parent,
        "account_id": account_id,
        "account_alias": account_alias,
    }
    if app_properties:
        item_doc["app_properties"] = app_properties
    return item_doc


def _bulk_scan_output_tree(
    drive: DriveStorage,
    owner_folder: str,
    account_id: str | None,
    account_alias: str | None,
) -> tuple[list[dict[str, Any]], str | None] | None:
    """Legacy full-Drive scan helper retained for compatibility with direct callers/tests."""
    fields = f"nextPageToken,files({_OUTPUT_ITEM_FIELDS})"
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    page_token: str | None = None
    pages = 0
    while True:
        if pages >= MAX_BULK_PAGES:
            return None
        params: dict[str, str] = {
            "q": "trashed = false",
            "pageSize": "1000",
            "fields": fields,
        }
        if page_token:
            params["pageToken"] = page_token
        response = drive._request("GET", drive.base_url + "/files", params=params)
        payload = drive._ensure_ok(response, "原生作品目录读取")
        pages += 1
        for entry in payload.get("files") or []:
            if not isinstance(entry, dict):
                continue
            parents = entry.get("parents")
            if isinstance(parents, list):
                for parent_id in parents:
                    if isinstance(parent_id, str) and parent_id:
                        children[parent_id].append(entry)
        page_token = payload.get("nextPageToken")
        if not page_token:
            break

    resolved_subdir = native_drive_subdir()
    native_folder = next(
        (e["id"] for e in children.get(owner_folder, ()) if e.get("mimeType") == FOLDER_MIME and e.get("name") == resolved_subdir and e.get("id")),
        None,
    )
    if not native_folder:
        return [], None
    output_folder = next(
        (e["id"] for e in children.get(native_folder, ()) if e.get("mimeType") == FOLDER_MIME and e.get("name") == "output" and e.get("id")),
        None,
    )
    if not output_folder:
        return [], None

    items: list[dict[str, Any]] = []
    enc_candidates: list[tuple[dict[str, Any], str, str | None]] = []
    seen: set[str] = set()
    queue: deque[tuple[str, str, int]] = deque([(output_folder, "", 0)])
    visited_folders = 0
    while queue and visited_folders < MAX_OUTPUT_FOLDERS:
        folder_id, subfolder, depth = queue.popleft()
        visited_folders += 1
        parent_relpath = f"output/{subfolder}" if subfolder else "output"
        for entry in children.get(folder_id, ()):
            fid = str(entry.get("id") or "")
            name = str(entry.get("name") or "")
            if not fid or not name or fid in seen:
                continue
            if entry.get("mimeType") == FOLDER_MIME:
                if depth < MAX_OUTPUT_DEPTH:
                    next_sub = f"{subfolder}/{name}" if subfolder else name
                    queue.append((fid, next_sub, depth + 1))
                continue
            if is_encrypted_drive_candidate(
                name=name,
                parent_relpath=parent_relpath,
                app_properties=entry.get("appProperties"),
            ):
                seen.add(fid)
                enc_candidates.append((entry, parent_relpath, folder_id))
                continue
            built = _build_output_item(entry, subfolder, account_id, account_alias, parent_id=folder_id)
            if built is not None:
                seen.add(fid)
                items.append(built)
    if enc_candidates:
        items.extend(
            _resolve_encrypted_candidates(
                drive,
                getattr(drive, "owner_id", None),
                account_id,
                account_alias,
                enc_candidates,
                subdir=resolved_subdir,
            )
        )
    items.sort(key=lambda row: str(row.get("modified_at") or ""), reverse=True)
    return items[:MAX_OUTPUT_FILES], output_folder


_DEFAULT_BULK_SCAN_OUTPUT_TREE = _bulk_scan_output_tree


def _fetch_changes_start_page_token(drive: DriveStorage) -> str | None:
    """Fetch current Google Drive Changes API startPageToken (returns None if unsupported)."""
    try:
        response = drive._request("GET", drive.base_url + "/changes/startPageToken")
    except (DriveError, GoogleError, AttributeError):
        return None
    if getattr(response, "status_code", 0) != 200:
        return None
    try:
        payload = drive._json(response)
    except (DriveError, ValueError, TypeError, AttributeError):
        return None
    token = payload.get("startPageToken")
    return token.strip() if isinstance(token, str) and token.strip() else None


def _bfs_scan_folder_subtree(
    drive: DriveStorage,
    root_folder_id: str,
    account_id: str | None,
    account_alias: str | None,
    *,
    base_subfolder: str = "",
    base_depth: int = 0,
    base_name: str = "output",
    base_parent: str | None = None,
    max_folders: int = MAX_OUTPUT_FOLDERS,
    owner_id: str | None = None,
    subdir: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Scan strictly inside `root_folder_id` and its descendants (never touches other Drive trees)."""
    folders: dict[str, dict[str, Any]] = {
        root_folder_id: {
            "name": base_name,
            "parent": base_parent,
            "subfolder": base_subfolder,
            "depth": base_depth,
        }
    }
    items: list[dict[str, Any]] = []
    enc_candidates: list[tuple[dict[str, Any], str, str | None]] = []
    seen_files: set[str] = set()
    queue: deque[tuple[str, str, int]] = deque([(root_folder_id, base_subfolder, base_depth)])
    visited_folders = 0
    fields = f"nextPageToken,files({_OUTPUT_ITEM_FIELDS})"

    while queue and visited_folders < max_folders:
        folder_id, subfolder, depth = queue.popleft()
        visited_folders += 1
        parent_relpath = f"output/{subfolder}" if subfolder else "output"
        page_token: str | None = None
        pages = 0
        while pages < MAX_SUBTREE_PAGES_PER_FOLDER:
            params: dict[str, str] = {
                "q": f"'{drive._q(folder_id)}' in parents and trashed = false",
                "pageSize": "1000",
                "orderBy": "modifiedTime desc",
                "fields": fields,
            }
            if page_token:
                params["pageToken"] = page_token
            response = drive._request("GET", drive.base_url + "/files", params=params)
            payload = drive._ensure_ok(response, "原生作品目录读取")
            pages += 1
            for entry in payload.get("files") or []:
                if not isinstance(entry, dict):
                    continue
                fid = str(entry.get("id") or "")
                name = str(entry.get("name") or "")
                raw_mime = str(entry.get("mimeType") or "")
                if not fid or not name:
                    continue
                if raw_mime == FOLDER_MIME:
                    if depth < MAX_OUTPUT_DEPTH and fid not in folders and len(folders) < max_folders:
                        next_sub = f"{subfolder}/{name}" if subfolder else name
                        folders[fid] = {
                            "name": name,
                            "parent": folder_id,
                            "subfolder": next_sub,
                            "depth": depth + 1,
                        }
                        queue.append((fid, next_sub, depth + 1))
                    continue
                if fid in seen_files:
                    continue
                if is_encrypted_drive_candidate(
                    name=name,
                    parent_relpath=parent_relpath,
                    app_properties=entry.get("appProperties"),
                ):
                    seen_files.add(fid)
                    enc_candidates.append((entry, parent_relpath, folder_id))
                    continue
                built = _build_output_item(entry, subfolder, account_id, account_alias, parent_id=folder_id)
                if built is None:
                    continue
                seen_files.add(fid)
                items.append(built)
            page_token = payload.get("nextPageToken")
            if not page_token:
                break

    if enc_candidates:
        items.extend(
            _resolve_encrypted_candidates(
                drive,
                owner_id or getattr(drive, "owner_id", None),
                account_id,
                account_alias,
                enc_candidates,
                subdir=subdir,
            )
        )

    return items, folders


def _scan_output_subtree(
    drive: DriveStorage,
    owner_id: str,
    account_id: str | None,
    account_alias: str | None,
    *,
    subdir: str | None = None,
) -> tuple[list[dict[str, Any]], str | None, dict[str, dict[str, Any]], str | None]:
    """Capture Changes API startPageToken and scan ONLY `<native_drive_subdir>/output/` subtree."""
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    start_page_token = _fetch_changes_start_page_token(drive)
    owner_folder = _find_owner_folder(drive, owner_id)
    if not owner_folder:
        return [], None, {}, None
    native_folder = drive._find_folder(resolved_subdir, owner_folder)
    output_folder = drive._find_folder("output", native_folder) if native_folder else None
    if not output_folder:
        return [], None, {}, None

    items, folders = _bfs_scan_folder_subtree(
        drive,
        output_folder,
        account_id,
        account_alias,
        base_subfolder="",
        base_depth=0,
        base_name="output",
        base_parent=native_folder,
        owner_id=owner_id,
        subdir=resolved_subdir,
    )
    items.sort(key=lambda row: str(row.get("modified_at") or ""), reverse=True)
    return items[:MAX_OUTPUT_FILES], output_folder, folders, start_page_token


def _incremental_sync_output_tree(
    drive: DriveStorage,
    *,
    output_folder_id: str,
    change_page_token: str,
    folders: dict[str, dict[str, Any]],
    items: list[dict[str, Any]],
    account_id: str | None,
    account_alias: str | None,
    owner_id: str | None = None,
    subdir: str | None = None,
) -> tuple[list[dict[str, Any]], str, dict[str, dict[str, Any]], str] | None:
    """Apply Google Drive Changes API delta onto the cached `output/` subtree snapshot.

    Returns ``None`` when the token is invalid/expired or the output root changed so the
    caller can cleanly fall back to a targeted ``output/`` subtree scan.
    """
    if not output_folder_id or not change_page_token or output_folder_id not in folders:
        return None
    if any(not item.get("parent_id") for item in items):
        return None

    fields = f"nextPageToken,newStartPageToken,changes(fileId,removed,file({_OUTPUT_ITEM_FIELDS},trashed))"
    all_changes: list[dict[str, Any]] = []
    page_token: str | None = change_page_token
    new_start_page_token: str | None = None
    pages = 0

    while page_token:
        if pages >= MAX_CHANGE_PAGES:
            return None
        params = {
            "pageToken": page_token,
            "pageSize": "1000",
            "includeRemoved": "true",
            "restrictToMyDrive": "true",
            "spaces": "drive",
            "fields": fields,
        }
        response = drive._request("GET", drive.base_url + "/changes", params=params)
        if response.status_code in {400, 404, 410}:
            return None
        payload = drive._ensure_ok(response, "原生作品增量同步")
        pages += 1
        for entry in payload.get("changes") or []:
            if isinstance(entry, dict) and entry.get("fileId"):
                all_changes.append(entry)
        next_tok = payload.get("nextPageToken")
        if isinstance(next_tok, str) and next_tok:
            page_token = next_tok
            continue
        candidate_new = payload.get("newStartPageToken")
        if isinstance(candidate_new, str) and candidate_new.strip():
            new_start_page_token = candidate_new.strip()
        page_token = None

    if not new_start_page_token:
        return None

    if not all_changes:
        return list(items), output_folder_id, {k: dict(v) for k, v in folders.items()}, new_start_page_token

    # Keep the latest change per fileId while preserving order.
    changes_by_id: dict[str, dict[str, Any]] = {}
    for ch in all_changes:
        fid = str(ch.get("fileId") or "")
        if fid:
            changes_by_id[fid] = ch

    # If the output root itself was trashed, removed, or renamed, force a clean subtree rescan.
    root_change = changes_by_id.get(output_folder_id)
    if root_change is not None:
        rf = root_change.get("file") if isinstance(root_change.get("file"), dict) else None
        if (
            bool(root_change.get("removed"))
            or rf is None
            or bool(rf.get("trashed"))
            or rf.get("mimeType") != FOLDER_MIME
            or rf.get("name") != "output"
        ):
            return None

    old_folders = {k: dict(v) for k, v in folders.items()}
    root_meta = old_folders[output_folder_id]

    # Step A: Rebuild folder hierarchy reachable from output_folder_id.
    candidate_folders: dict[str, dict[str, Any]] = {
        fid: {"name": str(meta.get("name") or ""), "parent": meta.get("parent")}
        for fid, meta in old_folders.items()
        if fid != output_folder_id
    }
    for fid, ch in changes_by_id.items():
        if fid == output_folder_id:
            continue
        f = ch.get("file") if isinstance(ch.get("file"), dict) else None
        is_gone = bool(ch.get("removed")) or f is None or bool(f.get("trashed"))
        if is_gone:
            candidate_folders.pop(fid, None)
            continue
        if f.get("mimeType") == FOLDER_MIME:
            parents = f.get("parents")
            parent_id = next((p for p in parents if isinstance(p, str) and p), None) if isinstance(parents, list) else None
            candidate_folders[fid] = {
                "name": str(f.get("name") or ""),
                "parent": parent_id,
            }
        elif fid in candidate_folders:
            candidate_folders.pop(fid, None)

    children_by_parent: dict[str, list[str]] = defaultdict(list)
    for fid, meta in candidate_folders.items():
        pid = meta.get("parent")
        if isinstance(pid, str) and pid:
            children_by_parent[pid].append(fid)

    new_folders: dict[str, dict[str, Any]] = {
        output_folder_id: {
            "name": "output",
            "parent": root_meta.get("parent"),
            "subfolder": "",
            "depth": 0,
        }
    }
    queue: deque[tuple[str, str, int]] = deque([(output_folder_id, "", 0)])
    while queue and len(new_folders) < MAX_OUTPUT_FOLDERS:
        cur_id, cur_sub, cur_depth = queue.popleft()
        if cur_depth >= MAX_OUTPUT_DEPTH:
            continue
        for child_id in children_by_parent.get(cur_id, ()):
            if child_id in new_folders or len(new_folders) >= MAX_OUTPUT_FOLDERS:
                continue
            cmeta = candidate_folders[child_id]
            cname = cmeta["name"]
            if not cname:
                continue
            next_sub = f"{cur_sub}/{cname}" if cur_sub else cname
            new_folders[child_id] = {
                "name": cname,
                "parent": cur_id,
                "subfolder": next_sub,
                "depth": cur_depth + 1,
            }
            queue.append((child_id, next_sub, cur_depth + 1))

    # Step B: Prune items in removed/moved-out folders and update subfolder paths for renamed/moved folders.
    items_by_id: dict[str, dict[str, Any]] = {}
    had_deletions = False
    for row in items:
        fid = str(row.get("id") or "")
        pid = row.get("parent_id")
        if not fid or not isinstance(pid, str) or pid not in new_folders:
            had_deletions = True
            continue
        updated_row = dict(row)
        expected_sub = new_folders[pid]["subfolder"]
        if updated_row.get("encrypted"):
            updated_row["parent_relpath"] = f"output/{expected_sub}" if expected_sub else "output"
        elif updated_row.get("subfolder") != expected_sub:
            updated_row["subfolder"] = expected_sub
            fname = str(updated_row.get("filename") or "")
            updated_row["path"] = f"{expected_sub}/{fname}" if expected_sub else fname
        items_by_id[fid] = updated_row

    # Step C: Scan any brand-new subfolders newly attached beneath `output/` so moved-in folders
    # with pre-existing files are completely indexed.
    added_folder_ids = set(new_folders.keys()) - set(old_folders.keys())
    top_new_folders = [
        fid for fid in added_folder_ids
        if new_folders[fid].get("parent") in old_folders
    ]
    for new_fid in top_new_folders:
        remaining_slots = max(1, MAX_OUTPUT_FOLDERS - len(new_folders) + 1)
        fmeta = new_folders[new_fid]
        sub_items, sub_folders = _bfs_scan_folder_subtree(
            drive,
            new_fid,
            account_id,
            account_alias,
            base_subfolder=fmeta["subfolder"],
            base_depth=int(fmeta["depth"]),
            base_name=fmeta["name"],
            base_parent=fmeta.get("parent"),
            max_folders=remaining_slots,
            owner_id=owner_id,
            subdir=subdir,
        )
        for sf_id, sf_meta in sub_folders.items():
            if len(new_folders) < MAX_OUTPUT_FOLDERS or sf_id in new_folders:
                new_folders[sf_id] = sf_meta
        for sub_item in sub_items:
            items_by_id[sub_item["id"]] = sub_item

    # Step D: Apply file-level creations, updates, moves, and deletions.
    enc_delta_candidates: list[tuple[dict[str, Any], str, str | None]] = []
    for fid, ch in changes_by_id.items():
        if fid in new_folders:
            continue
        f = ch.get("file") if isinstance(ch.get("file"), dict) else None
        is_gone = bool(ch.get("removed")) or f is None or bool(f.get("trashed"))
        if is_gone:
            if items_by_id.pop(fid, None) is not None:
                had_deletions = True
            continue
        if f.get("mimeType") == FOLDER_MIME:
            if items_by_id.pop(fid, None) is not None:
                had_deletions = True
            continue
        parents = f.get("parents") if isinstance(f.get("parents"), list) else []
        matched_parent = next((p for p in parents if isinstance(p, str) and p in new_folders), None)
        if matched_parent is not None:
            phys_sub = new_folders[matched_parent]["subfolder"]
            parent_relpath = f"output/{phys_sub}" if phys_sub else "output"
            if is_encrypted_drive_candidate(
                name=str(f.get("name") or ""),
                parent_relpath=parent_relpath,
                app_properties=f.get("appProperties"),
            ):
                enc_delta_candidates.append((f, parent_relpath, matched_parent))
                continue
            built = _build_output_item(
                f,
                phys_sub,
                account_id,
                account_alias,
                parent_id=matched_parent,
            )
            if built is not None:
                items_by_id[fid] = built
            elif items_by_id.pop(fid, None) is not None:
                had_deletions = True
        elif items_by_id.pop(fid, None) is not None:
            had_deletions = True

    if enc_delta_candidates:
        resolved_enc = _resolve_encrypted_candidates(
            drive,
            owner_id or getattr(drive, "owner_id", None),
            account_id,
            account_alias,
            enc_delta_candidates,
            subdir=subdir,
        )
        resolved_enc_ids = {row["id"] for row in resolved_enc}
        for row in resolved_enc:
            items_by_id[row["id"]] = row
        for entry, _pr, _pid in enc_delta_candidates:
            cid = str(entry.get("id") or "")
            if cid and cid not in resolved_enc_ids and items_by_id.pop(cid, None) is not None:
                had_deletions = True

    if had_deletions and len(items) >= MAX_OUTPUT_FILES:
        return None

    sorted_items = sorted(
        items_by_id.values(),
        key=lambda row: str(row.get("modified_at") or ""),
        reverse=True,
    )[:MAX_OUTPUT_FILES]
    return sorted_items, output_folder_id, new_folders, new_start_page_token


def _hydrate_cache_for_key(
    store: Any,
    owner_id: str,
    account_id: str | None,
    account_alias: str | None = None,
    *,
    subdir: str | None = None,
) -> tuple[float, list[dict[str, Any]], str | None, dict[str, Any]] | None:
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    cache_key = _outputs_cache_key(owner_id, account_id, resolved_subdir)
    with _LIST_LOCK:
        cached = _LIST_CACHE.get(cache_key)
        if cached is not None:
            meta = dict(_SNAPSHOT_META.get(cache_key) or {})
            return cached[0], cached[1], cached[2], meta

    snap = _load_persisted_snapshot(store, owner_id, account_id, subdir=resolved_subdir)
    if snap is None:
        return None

    items = snap["items"]
    if account_alias is not None and snap.get("account_alias") != account_alias:
        items = [{**item, "account_alias": account_alias} for item in items]
    meta = {
        "folders": snap["folders"],
        "change_page_token": snap["change_page_token"],
        "sync_mode": "persisted",
    }
    with _LIST_LOCK:
        existing = _LIST_CACHE.get(cache_key)
        if existing is not None:
            return existing[0], existing[1], existing[2], dict(_SNAPSHOT_META.get(cache_key) or {})
        _LIST_CACHE[cache_key] = (snap["synced_at"], items, snap["output_folder_id"])
        _SNAPSHOT_META[cache_key] = meta
    return snap["synced_at"], items, snap["output_folder_id"], dict(meta)


def _commit_sync_result(
    store: Any,
    owner_id: str,
    account_id: str | None,
    account_alias: str | None,
    *,
    synced_at: float,
    items: list[dict[str, Any]],
    output_folder_id: str | None,
    folders: dict[str, dict[str, Any]],
    change_page_token: str | None,
    sync_mode: str,
    expected_gen: tuple[int, int, int] | None = None,
    subdir: str | None = None,
) -> bool:
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    cache_key = _outputs_cache_key(owner_id, account_id, resolved_subdir)
    with _LIST_LOCK:
        if expected_gen is not None and _snapshot_cache_generation(cache_key) != expected_gen:
            return False
        _LIST_CACHE[cache_key] = (synced_at, items, output_folder_id)
        _SNAPSHOT_META[cache_key] = {
            "folders": folders,
            "change_page_token": change_page_token,
            "sync_mode": sync_mode,
        }
    with _BG_SYNC_GUARD:
        _BG_SYNC_ERRORS.pop(cache_key, None)
    _save_persisted_snapshot(
        store,
        owner_id,
        account_id,
        account_alias,
        synced_at=synced_at,
        items=items,
        output_folder_id=output_folder_id,
        folders=folders,
        change_page_token=change_page_token,
        subdir=resolved_subdir,
    )
    st = _extract_store(store)
    if st is not None:
        _persist_drive_daily_images(st, owner_id, items, synced_at)
    return True


def _remove_item_from_cached_snapshot(
    store: Any,
    owner_id: str,
    account_id: str | None,
    account_alias: str | None,
    file_id: str,
    *,
    subdir: str | None = None,
) -> None:
    """Remove a trashed item from memory cache and persisted SQLite snapshot without losing the change cursor."""
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    cache_key = _outputs_cache_key(owner_id, account_id, resolved_subdir)
    with _scan_lock_for(cache_key):
        updated_items: list[dict[str, Any]] | None = None
        synced_at: float | None = None
        output_folder_id: str | None = None
        meta: dict[str, Any] = {}

        with _LIST_LOCK:
            _CACHE_GEN[cache_key] = _CACHE_GEN.get(cache_key, 0) + 1
            cached = _LIST_CACHE.get(cache_key)
            if cached is not None:
                synced_at, cur_items, output_folder_id = cached
                updated_items = [row for row in cur_items if row.get("id") != file_id]
                _LIST_CACHE[cache_key] = (synced_at, updated_items, output_folder_id)
                meta = dict(_SNAPSHOT_META.get(cache_key) or {})

        if updated_items is None:
            snap = _load_persisted_snapshot(store, owner_id, account_id, subdir=resolved_subdir)
            if snap is None:
                return
            synced_at = snap["synced_at"]
            output_folder_id = snap["output_folder_id"]
            updated_items = [row for row in snap["items"] if row.get("id") != file_id]
            meta = {
                "folders": snap["folders"],
                "change_page_token": snap["change_page_token"],
            }

        _save_persisted_snapshot(
            store,
            owner_id,
            account_id,
            account_alias,
            synced_at=float(synced_at or time.time()),
            items=updated_items,
            output_folder_id=output_folder_id,
            folders=meta.get("folders") if isinstance(meta.get("folders"), dict) else {},
            change_page_token=meta.get("change_page_token") if isinstance(meta.get("change_page_token"), str) else None,
            subdir=resolved_subdir,
        )
        st = _extract_store(store)
        if st is not None:
            _persist_drive_daily_images(st, owner_id, updated_items, float(synced_at or time.time()))


def _scan_output_tree(
    drive: DriveStorage,
    owner_id: str,
    account_id: str | None,
    account_alias: str | None,
    *,
    force_refresh: bool = False,
    subdir: str | None = None,
) -> tuple[list[dict[str, Any]], str | None, float]:
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    cache_key = _outputs_cache_key(owner_id, account_id, resolved_subdir)
    store = _extract_store(drive)
    now = time.time()
    if not force_refresh:
        with _LIST_LOCK:
            cached = _LIST_CACHE.get(cache_key)
            if cached and now - cached[0] < LIST_CACHE_TTL:
                return cached[1], cached[2], cached[0]

    # Single-flight lock per (owner, account, subdir) prevents concurrent requests
    # from triggering duplicate Drive directory scans on a cold/stale cache.
    with _scan_lock_for(cache_key):
        now = time.time()
        if not force_refresh:
            with _LIST_LOCK:
                cached = _LIST_CACHE.get(cache_key)
                if cached and now - cached[0] < LIST_CACHE_TTL:
                    return cached[1], cached[2], cached[0]

        # Preserve compatibility when tests monkeypatch `_bulk_scan_output_tree`.
        if _bulk_scan_output_tree is not _DEFAULT_BULK_SCAN_OUTPUT_TREE:
            owner_folder = _find_owner_folder(drive, owner_id)
            if not owner_folder:
                with _LIST_LOCK:
                    _LIST_CACHE[cache_key] = (now, [], None)
                return [], None, now
            bulk = _bulk_scan_output_tree(drive, owner_folder, account_id, account_alias)
            if bulk is not None:
                items, output_folder = bulk
                scanned_at = time.time()
                with _LIST_LOCK:
                    _LIST_CACHE[cache_key] = (scanned_at, items, output_folder)
                return items, output_folder, scanned_at

        with _LIST_LOCK:
            scan_gen = _snapshot_cache_generation(cache_key)

        hydrated = _hydrate_cache_for_key(store, owner_id, account_id, account_alias, subdir=resolved_subdir)
        if not force_refresh and hydrated is not None and now - hydrated[0] < LIST_CACHE_TTL:
            return hydrated[1], hydrated[2], hydrated[0]

        # Fast path: incremental sync via Google Drive Changes API when we have a valid cursor.
        if hydrated is not None:
            _, prev_items, prev_out_folder, prev_meta = hydrated
            prev_token = prev_meta.get("change_page_token")
            prev_folders = prev_meta.get("folders")
            if (
                isinstance(prev_out_folder, str)
                and prev_out_folder
                and isinstance(prev_token, str)
                and prev_token
                and isinstance(prev_folders, dict)
                and prev_out_folder in prev_folders
            ):
                delta = _incremental_sync_output_tree(
                    drive,
                    output_folder_id=prev_out_folder,
                    change_page_token=prev_token,
                    folders=prev_folders,
                    items=prev_items,
                    account_id=account_id,
                    account_alias=account_alias,
                    owner_id=owner_id,
                    subdir=resolved_subdir,
                )
                if delta is not None:
                    items, output_folder, folders, new_token = delta
                    synced_at = time.time()
                    _commit_sync_result(
                        store,
                        owner_id,
                        account_id,
                        account_alias,
                        synced_at=synced_at,
                        items=items,
                        output_folder_id=output_folder,
                        folders=folders,
                        change_page_token=new_token,
                        sync_mode="incremental",
                        expected_gen=scan_gen,
                        subdir=resolved_subdir,
                    )
                    return items, output_folder, synced_at

        # Cold start or token reset: scan ONLY `<native_drive_subdir>/output/` subtree and capture fresh token.
        items, output_folder, folders, start_token = _scan_output_subtree(
            drive, owner_id, account_id, account_alias, subdir=resolved_subdir,
        )
        synced_at = time.time()
        _commit_sync_result(
            store,
            owner_id,
            account_id,
            account_alias,
            synced_at=synced_at,
            items=items,
            output_folder_id=output_folder,
            folders=folders,
            change_page_token=start_token,
            sync_mode="subtree",
            expected_gen=scan_gen,
            subdir=resolved_subdir,
        )
        return items, output_folder, synced_at


_DEFAULT_SCAN_OUTPUT_TREE = _scan_output_tree


def _is_bg_sync_inflight(cache_key: tuple[str, str | None, str]) -> bool:
    with _BG_SYNC_GUARD:
        return cache_key in _BG_SYNC_INFLIGHT


def _trigger_background_sync(
    repo,
    owner_id: str,
    account_id: str | None,
    account_alias: str | None,
    *,
    drive: DriveStorage | None = None,
    subdir: str | None = None,
) -> bool:
    """Kick off a single-flight background sync for a stale snapshot. Returns True if syncing."""
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    cache_key = _outputs_cache_key(owner_id, account_id, resolved_subdir)
    now = time.time()
    with _BG_SYNC_GUARD:
        if cache_key in _BG_SYNC_INFLIGHT:
            return True
        last_err = _BG_SYNC_ERRORS.get(cache_key)
        if last_err is not None and now - last_err[0] < BG_SYNC_ERROR_COOLDOWN:
            return False
        _BG_SYNC_INFLIGHT.add(cache_key)

    def _worker() -> None:
        storage = None
        owns = False
        try:
            storage, acc_id, acc_alias, owns = _open_drive(repo, owner_id, drive=drive)
            if acc_id != account_id:
                return
            _scan_output_tree(
                storage,
                owner_id,
                acc_id,
                acc_alias or account_alias,
                force_refresh=True,
                subdir=resolved_subdir,
            )
        except Exception as exc:  # noqa: BLE001 - background refresh must never crash process
            log.debug("Background native outputs sync failed owner=%s: %s", owner_id, exc)
            with _BG_SYNC_GUARD:
                _BG_SYNC_ERRORS[cache_key] = (time.time(), str(exc)[:200])
        finally:
            if owns and storage is not None and getattr(storage, "_owns_client", False):
                try:
                    storage.client.close()
                except Exception:  # noqa: BLE001
                    pass
            with _BG_SYNC_GUARD:
                _BG_SYNC_INFLIGHT.discard(cache_key)

    thread = threading.Thread(
        target=_worker,
        name=f"native-outputs-sync-{owner_id[:8]}",
        daemon=True,
    )
    thread.start()
    return True


def _public_output_item(
    item: dict[str, Any],
    favorites: set[str],
    imgbed_map: dict[str, dict[str, Any]] | None = None,
    attribution_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    attr = (attribution_map or {}).get(item["id"]) or {}
    is_encrypted = bool(item.get("encrypted"))
    is_readable = bool(item.get("readable", True))
    out: dict[str, Any] = {
        "id": item["id"],
        "filename": item["filename"],
        "subfolder": item["subfolder"],
        "path": item["path"],
        "mime": item["mime"],
        "size": item["size"],
        "width": item.get("width"),
        "height": item.get("height"),
        "md5": item.get("md5"),
        "modified_at": item.get("modified_at"),
        "created_at": item.get("created_at"),
        "favorite": item["id"] in favorites,
        "imgbed": (imgbed_map or {}).get(item["id"]),
        "workflow_key": attr.get("workflow_key") or None,
        "workflow_title": attr.get("workflow_title") or None,
        "origin": attr.get("origin") or None,
        "api_key_name": attr.get("api_key_name") or None,
        "thumbnail_url": item.get("thumbnail_url"),
        "preview_url": (
            item["preview_url"]
            if "preview_url" in item
            else _preview_url_for(
                str(item["id"]),
                str(item.get("mime") or ""),
                str(item.get("revision") or item.get("md5") or item.get("modified_at") or "0"),
            )
        ),
        "content_url": item.get("content_url"),
        "account_id": item.get("account_id"),
        "account_alias": item.get("account_alias"),
        "storage_state": item.get("storage_state") or "on_drive",
        "offloaded_at": item.get("offloaded_at"),
        "offload_upload_mode": item.get("offload_upload_mode"),
        "encrypted": is_encrypted,
        "readable": is_readable,
    }
    if is_encrypted:
        out["encrypted_status"] = item.get("encrypted_status") or ENC_STATUS_OK
        out["key_id"] = item.get("key_id")
        if item.get("encrypted_error"):
            out["encrypted_error"] = item.get("encrypted_error")
        if item.get("encrypted_error_code"):
            out["encrypted_error_code"] = item.get("encrypted_error_code")
    return out


def format_native_output_item(store, owner_id: str, item: dict[str, Any]) -> dict[str, Any]:
    from . import native_output_attribution

    favorites = _load_favorites(store, owner_id)
    imgbed_map = load_native_output_imgbed_map(store, owner_id)
    attr_map = native_output_attribution.load_attribution_map(store, owner_id)
    return _public_output_item(item, favorites, imgbed_map, attr_map)


def _open_drive(repo, owner_id: str, *, drive: DriveStorage | None = None) -> tuple[DriveStorage, str | None, str | None, bool]:
    if drive is not None:
        if hasattr(repo, "store") and drive.account_id is not None:
            from .drive_account_migration import assert_target_not_publish_guarded

            assert_target_not_publish_guarded(
                repo.store, owner_id, drive.account_id, subdir=native_drive_subdir(), for_read=True
            )
        return drive, drive.account_id, drive.account_id or "默认 Drive 账号", False
    account_id, account_alias = resolve_owner_drive_account(repo, owner_id)
    if account_id is None and account_alias is None:
        raise APIError("DRIVE_NOT_CONNECTED", "尚未连接 Google Drive 账号，请先在「设置」中完成授权", 409)
    if hasattr(repo, "store") and account_id is not None:
        from .drive_account_migration import assert_target_not_publish_guarded

        assert_target_not_publish_guarded(
            repo.store, owner_id, account_id, subdir=native_drive_subdir(), for_read=True
        )
    storage = DriveStorage({"id": "native-outputs", "owner_id": owner_id}, repo, account_id=account_id)
    return storage, account_id, account_alias, True


def _open_physical_output_drive(
    repo,
    owner_id: str,
    account_id: str,
    *,
    subdir: str | None = None,
    drive: DriveStorage | None = None,
) -> tuple[DriveStorage, str, str, bool]:
    """Open a physical ``DriveStorage`` pinned to ``account_id`` (no compute delegation) for output access (§5.2)."""
    resolved_subdir = str(subdir or native_drive_subdir()).strip()
    if hasattr(repo, "store"):
        from .drive_account_migration import assert_target_not_publish_guarded

        assert_target_not_publish_guarded(
            repo.store, owner_id, account_id, subdir=resolved_subdir, for_read=True
        )
    if drive is not None and drive.account_id in {None, account_id}:
        return drive, account_id, account_id or "默认 Drive 账号", False
    from .drive_usage import resolve_physical_drive_account

    resolved_id, alias, _meta = resolve_physical_drive_account(repo, owner_id, account_id)
    storage = DriveStorage.for_physical_account(repo, owner_id, resolved_id, job_id="native-outputs-physical")
    return storage, resolved_id, alias, True


_DEFAULT_OPEN_DRIVE = _open_drive


def drive_daily_images_setting_key(owner_id: str) -> str:
    return f"native-drive-daily-images:{owner_id}"


def _normalize_native_image_path(subfolder: Any, filename: Any, fallback_path: Any = None) -> str:
    fname = str(filename or "").strip().replace("\\", "/").lstrip("/")
    if fname:
        sub = str(subfolder or "").strip().replace("\\", "/").strip("/")
        return f"{sub}/{fname}" if sub else fname
    return str(fallback_path or "").strip().replace("\\", "/").strip("/")


def _persist_drive_daily_images(
    store,
    owner_id: str,
    items: list[dict[str, Any]],
    scanned_at: float,
) -> dict[str, int]:
    """Persist per-day image counts and normalized paths from Google Drive `native-comfy/output/`."""
    tz = ZoneInfo(settings.studio_timezone)
    by_day: dict[str, int] = {}
    paths_by_day: dict[str, list[str]] = {}
    for item in items:
        if not str(item.get("mime") or "").startswith("image/"):
            continue
        raw_ts = item.get("created_at") or item.get("modified_at")
        if not isinstance(raw_ts, str) or not raw_ts:
            continue
        try:
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        day = dt.astimezone(tz).date().isoformat()
        by_day[day] = by_day.get(day, 0) + 1
        rel = _normalize_native_image_path(item.get("subfolder"), item.get("filename"), item.get("path"))
        if rel:
            paths_by_day.setdefault(day, []).append(rel)

    key = drive_daily_images_setting_key(owner_id)
    payload = {
        "kind": "native_drive_daily_images",
        "updated_at": float(scanned_at),
        "total_images": sum(by_day.values()),
        "by_day": by_day,
        "paths_by_day": {day: sorted(vals) for day, vals in paths_by_day.items()},
    }
    try:
        with _DAILY_STATS_LOCK:
            existing = store.get("settings", key, owner_id)
            if existing:
                store.update("settings", key, payload, owner_id)
            else:
                store.create("settings", owner_id, payload, record_id=key)
    except Exception:  # noqa: BLE001 - best-effort analytics cache
        pass
    return by_day


def sync_native_drive_daily_images(
    repo,
    owner_id: str,
    *,
    min_interval_seconds: float = 300.0,
    force: bool = False,
    drive: DriveStorage | None = None,
) -> dict[str, int] | None:
    """Refresh persisted daily Drive image counts when stale (safe no-op if Drive is disconnected)."""
    if not force:
        existing = repo.store.get("settings", drive_daily_images_setting_key(owner_id), owner_id) or {}
        updated_at = existing.get("updated_at")
        if isinstance(updated_at, (int, float)) and time.time() - float(updated_at) < min_interval_seconds:
            by_day = existing.get("by_day")
            return dict(by_day) if isinstance(by_day, dict) else {}
    try:
        storage, account_id, account_alias, owns = _open_drive(repo, owner_id, drive=drive)
    except (APIError, DriveError, GoogleError):
        return None
    try:
        raw_items, _, cached_at = _scan_output_tree(
            storage, owner_id, account_id, account_alias, force_refresh=force,
        )
        return _persist_drive_daily_images(repo.store, owner_id, raw_items, cached_at)
    except (APIError, DriveError, GoogleError):
        return None
    finally:
        if owns:
            storage.close()


VALID_ORIGIN_TOKENS = frozenset({"create", "canvas", "external", "unknown"})


def parse_origin_filter(origin: str) -> tuple[str, set[str] | None]:
    """Parse the gallery `origin` query value.

    Accepts `"all"`, `"hide_external"` (legacy), or a comma-separated subset of
    `{"create", "canvas", "external", "unknown"}`.
    """
    raw = (origin or "").strip().lower()
    if not raw or raw == "all":
        return ("all", None)
    if raw == "hide_external":
        return ("hide_external", None)
    tokens = [part.strip() for part in raw.split(",") if part.strip()]
    if not tokens or any(tok not in VALID_ORIGIN_TOKENS for tok in tokens):
        raise ValueError(f"invalid origin filter: {origin!r}")
    selected = set(tokens)
    if selected == VALID_ORIGIN_TOKENS:
        return ("all", None)
    return ("multi", selected)


def _item_local_date(row: dict[str, Any], tz: ZoneInfo) -> str | None:
    raw_ts = row.get("modified_at") or row.get("created_at")
    if not isinstance(raw_ts, str) or not raw_ts:
        return None
    try:
        dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(tz).date().isoformat()


def list_native_outputs(
    repo,
    owner_id: str,
    *,
    refresh: bool = False,
    limit: int = 48,
    offset: int = 0,
    media_type: str = "all",
    favorite: str = "all",
    imgbed: str = "all",
    query: str = "",
    subfolder: str = "",
    workflow_key: str = "",
    origin: str = "all",
    storage: str = "all",
    sort: str = "newest",
    start_date: str | None = None,
    end_date: str | None = None,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    from . import native_output_attribution

    tz = ZoneInfo(settings.studio_timezone)
    storage_filter = str(storage or "all").strip()
    local_date = datetime.now(tz).date().isoformat()
    start_day = (start_date or "").strip() or None
    end_day = (end_date or "").strip() or None
    if start_day and end_day and start_day > end_day:
        raise APIError("INVALID_DATE_RANGE", "起始日期不能晚于终止日期", 422)

    try:
        storage, account_id, account_alias, owns = _open_drive(repo, owner_id, drive=drive)
    except APIError as exc:
        if exc.code == "DRIVE_NOT_CONNECTED":
            return {
                "connected": False,
                "account_id": None,
                "account_alias": None,
                "items": [],
                "total": 0,
                "total_all": 0,
                "filtered_total_bytes": 0,
                "drive_total_bytes": 0,
                "offloaded_count": 0,
                "subfolders": [],
                "workflow_counts": [],
                "origin_counts": {"create": 0, "canvas": 0, "external": 0, "unknown": 0},
                "has_more": False,
                "cached_at": time.time(),
                "local_date": local_date,
                "syncing": False,
                "message": exc.message,
            }
        raise
    try:
        resolved_subdir = native_drive_subdir()
        cache_key = _outputs_cache_key(owner_id, account_id, resolved_subdir)
        syncing = False
        sync_mode = "cache"
        if _scan_output_tree is not _DEFAULT_SCAN_OUTPUT_TREE:
            raw_items, _, cached_at = _scan_output_tree(
                storage, owner_id, account_id, account_alias, force_refresh=refresh,
            )
            sync_mode = "custom"
            _persist_drive_daily_images(repo.store, owner_id, raw_items, cached_at)
        else:
            hydrated = _hydrate_cache_for_key(
                repo.store, owner_id, account_id, account_alias, subdir=resolved_subdir,
            )
            now = time.time()
            if not refresh and hydrated is not None and (now - hydrated[0]) < LIST_CACHE_TTL:
                cached_at, raw_items, _, _ = hydrated
                syncing = _is_bg_sync_inflight(cache_key)
                sync_mode = "cache"
            elif not refresh and hydrated is not None:
                cached_at, raw_items, _, _ = hydrated
                syncing = _trigger_background_sync(
                    repo,
                    owner_id,
                    account_id,
                    account_alias,
                    drive=drive,
                    subdir=resolved_subdir,
                )
                sync_mode = "stale_cache"
            else:
                raw_items, _, cached_at = _scan_output_tree(
                    storage,
                    owner_id,
                    account_id,
                    account_alias,
                    force_refresh=refresh,
                    subdir=resolved_subdir,
                )
                with _LIST_LOCK:
                    sync_mode = str((_SNAPSHOT_META.get(cache_key) or {}).get("sync_mode") or "subtree")
                syncing = False
        favorites = _load_favorites(repo.store, owner_id)
        imgbed_map = load_native_output_imgbed_map(repo.store, owner_id)

        # Merge drive_offloaded records and cross-account physical locations (§5.2).
        # Only self-heal redundant offloaded rows when backed by a fresh live Drive scan
        # strictly newer than offloaded_at; NEVER delete offloaded rows based on cached or
        # persisted snapshots (which may pre-date a recent offload).
        from . import drive_outputs_governance

        redirected_old_ids = drive_outputs_governance.list_active_redirect_old_ids(repo.store, owner_id)
        if redirected_old_ids:
            raw_items = [r for r in raw_items if str(r.get("id") or "") not in redirected_old_ids]
        for r in raw_items:
            r.setdefault("subdir", resolved_subdir)

        active_drive_ids = {str(r["id"]) for r in raw_items}
        if drive is None and _open_drive is _DEFAULT_OPEN_DRIVE:
            secondary_map = drive_outputs_governance.list_secondary_output_locations(
                repo.store,
                owner_id,
                primary_account_id=account_id,
                subdir=resolved_subdir,
            )
            for sec_acct, sec_fids in sorted(secondary_map.items()):
                sec_storage: DriveStorage | None = None
                owns_sec = False
                try:
                    sec_storage, _, sec_alias, owns_sec = _open_physical_output_drive(
                        repo, owner_id, sec_acct, subdir=resolved_subdir
                    )
                    sec_hydrated = (
                        _hydrate_cache_for_key(
                            repo.store, owner_id, sec_acct, sec_alias, subdir=resolved_subdir
                        )
                        if not refresh and _scan_output_tree is _DEFAULT_SCAN_OUTPUT_TREE
                        else None
                    )
                    if sec_hydrated is not None and (time.time() - sec_hydrated[0]) < LIST_CACHE_TTL:
                        sec_items = sec_hydrated[1]
                    elif _scan_output_tree is _DEFAULT_SCAN_OUTPUT_TREE:
                        sec_items, _, _ = _scan_output_tree(
                            sec_storage,
                            owner_id,
                            sec_acct,
                            sec_alias,
                            force_refresh=refresh,
                            subdir=resolved_subdir,
                        )
                    else:
                        sec_items, _, _ = _scan_output_tree(
                            sec_storage, owner_id, sec_acct, sec_alias, force_refresh=refresh
                        )
                    for srow in sec_items:
                        sid = str(srow.get("id") or "")
                        if sid in sec_fids and sid not in active_drive_ids and sid not in redirected_old_ids:
                            srow_copy = {**srow, "account_id": sec_acct, "account_alias": sec_alias, "subdir": resolved_subdir}
                            raw_items.append(srow_copy)
                            active_drive_ids.add(sid)
                except (APIError, DriveError, GoogleError):
                    log.debug("Skipping unreachable secondary physical output account %s", sec_acct, exc_info=True)
                finally:
                    if owns_sec and sec_storage is not None and getattr(sec_storage, "_owns_client", False):
                        sec_storage.client.close()

        offloaded_rows = drive_outputs_governance.list_offloaded_outputs(repo.store, owner_id)
        is_fresh_live_scan = sync_mode not in {"cache", "stale_cache"}
        merged_items: list[dict[str, Any]] = list(raw_items)
        active_offloaded_count = 0
        for off in offloaded_rows:
            oid = str(off["id"])
            if oid in redirected_old_ids:
                continue
            if oid in active_drive_ids:
                if is_fresh_live_scan and off.get("state") == "offloaded":
                    can_self_heal = True
                    raw_off_at = off.get("offloaded_at")
                    if isinstance(raw_off_at, str) and raw_off_at.strip():
                        try:
                            off_dt = datetime.fromisoformat(raw_off_at.strip().replace("Z", "+00:00"))
                            if off_dt.tzinfo is None:
                                off_dt = off_dt.replace(tzinfo=timezone.utc)
                            # Require scan timestamp strictly newer than offloaded_at (1s clock margin)
                            if float(cached_at or 0.0) <= off_dt.timestamp() + 1.0:
                                can_self_heal = False
                        except ValueError:
                            can_self_heal = False
                    if can_self_heal:
                        drive_outputs_governance.delete_offloaded_output_row(
                            repo.store, owner_id, oid, remove_thumb=True
                        )
                        continue
                if not is_fresh_live_scan:
                    # Stale snapshot still holds the pre-offload Drive entry; prefer the newer offloaded row
                    merged_items = [m for m in merged_items if str(m.get("id")) != oid]
                else:
                    continue
            active_offloaded_count += 1
            if oid not in imgbed_map and isinstance(off.get("imgbed"), dict):
                imgbed_map[oid] = off["imgbed"]
            merged_items.append(off)

        merged_items.sort(
            key=lambda r: (str(r.get("modified_at") or r.get("created_at") or ""), str(r.get("id") or "")),
            reverse=True,
        )

        by_acct_groups: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
        for mrow in merged_items:
            by_acct_groups[mrow.get("account_id") or account_id].append(mrow)
        attr_map: dict[str, dict[str, Any]] = {}
        for grp_acct, grp_items in by_acct_groups.items():
            attr_map.update(
                native_output_attribution.bind_and_resolve_attributions(
                    repo, owner_id, grp_items, drive_account_id=grp_acct,
                )
            )
        subfolders = sorted({row["subfolder"] for row in merged_items if row.get("subfolder")})

        # Compute summary counts across all outputs for filter dropdowns
        wf_counter: dict[str, dict[str, Any]] = {}
        unassigned_wf_count = 0
        origin_counts = {"create": 0, "canvas": 0, "external": 0, "unknown": 0}
        for row in merged_items:
            attr = attr_map.get(row["id"]) or {}
            wkey = attr.get("workflow_key")
            if isinstance(wkey, str) and wkey:
                entry = wf_counter.get(wkey)
                if entry is None:
                    wf_counter[wkey] = {
                        "workflow_key": wkey,
                        "workflow_title": attr.get("workflow_title") or wkey.split(":", 1)[-1],
                        "count": 1,
                    }
                else:
                    entry["count"] += 1
            else:
                unassigned_wf_count += 1
            orig = attr.get("origin")
            if orig in ("create", "canvas", "external"):
                origin_counts[orig] += 1
            else:
                origin_counts["unknown"] += 1

        workflow_counts = sorted(
            wf_counter.values(),
            key=lambda e: (-int(e["count"]), str(e["workflow_title"]).lower()),
        )
        if unassigned_wf_count > 0:
            workflow_counts.append({
                "workflow_key": "__unassigned__",
                "workflow_title": "未归属工作流",
                "count": unassigned_wf_count,
            })

        q = query.strip().lower()
        wf_filter = workflow_key.strip()
        try:
            origin_mode, origin_set = parse_origin_filter(origin)
        except ValueError:
            origin_mode, origin_set = ("all", None)
        filtered = []
        for row in merged_items:
            is_fav = row["id"] in favorites
            is_imgbed = row["id"] in imgbed_map
            attr = attr_map.get(row["id"]) or {}
            row_wf_key = attr.get("workflow_key") or ""
            row_wf_title = attr.get("workflow_title") or ""
            row_origin = attr.get("origin") or ""
            row_origin_bucket = row_origin if row_origin in ("create", "canvas", "external") else "unknown"
            row_api_key = attr.get("api_key_name") or ""
            if media_type == "image" and not row["mime"].startswith("image/"):
                continue
            if media_type == "video" and not row["mime"].startswith("video/"):
                continue
            if favorite == "only" and not is_fav:
                continue
            if favorite == "unfavorited" and is_fav:
                continue
            if imgbed == "only" and not is_imgbed:
                continue
            if imgbed == "not_uploaded" and is_imgbed:
                continue
            if subfolder and row["subfolder"] != subfolder:
                continue
            if wf_filter == "__unassigned__":
                if row_wf_key:
                    continue
            elif wf_filter and row_wf_key != wf_filter:
                continue
            if origin_mode == "hide_external":
                if row_origin == "external":
                    continue
            elif origin_mode == "multi" and origin_set is not None:
                if row_origin_bucket not in origin_set:
                    continue
            if start_day or end_day:
                item_day = _item_local_date(row, tz)
                if not item_day:
                    continue
                if start_day and item_day < start_day:
                    continue
                if end_day and item_day > end_day:
                    continue
            if q and q not in f"{row['filename']} {row['subfolder']} {row_wf_title} {row_wf_key} {row_api_key}".lower():
                continue
            item_pub = _public_output_item(row, favorites, imgbed_map, attr_map)
            item_storage = item_pub.get("storage_state") or "on_drive"
            if storage_filter == "on_drive" and item_storage != "on_drive":
                continue
            if storage_filter == "offloaded" and item_storage != "drive_offloaded":
                continue
            filtered.append(item_pub)
        if sort == "largest":
            filtered.sort(
                key=lambda item: (
                    -int(item.get("size") or 0),
                    str(item.get("modified_at") or item.get("created_at") or ""),
                    str(item.get("id") or ""),
                )
            )
        drive_total_bytes = sum(max(0, int(row.get("size") or 0)) for row in raw_items)
        filtered_total_bytes = sum(max(0, int(item.get("size") or 0)) for item in filtered)
        bounded_limit = max(1, min(int(limit), 200))
        bounded_offset = max(0, int(offset))
        page = filtered[bounded_offset : bounded_offset + bounded_limit]
        return {
            "connected": True,
            "account_id": account_id,
            "account_alias": account_alias,
            "items": page,
            "total": len(filtered),
            "total_all": len(merged_items),
            "filtered_total_bytes": filtered_total_bytes,
            "drive_total_bytes": drive_total_bytes,
            "offloaded_count": active_offloaded_count,
            "subfolders": subfolders,
            "workflow_counts": workflow_counts,
            "origin_counts": origin_counts,
            "has_more": bounded_offset + len(page) < len(filtered),
            "cached_at": cached_at,
            "local_date": local_date,
            "syncing": syncing,
            "sync_mode": sync_mode,
        }
    except (DriveError, GoogleError) as exc:
        return {
            "connected": False,
            "account_id": account_id,
            "account_alias": account_alias,
            "items": [],
            "total": 0,
            "total_all": 0,
            "filtered_total_bytes": 0,
            "drive_total_bytes": 0,
            "offloaded_count": 0,
            "subfolders": [],
            "workflow_counts": [],
            "origin_counts": {"create": 0, "canvas": 0, "external": 0, "unknown": 0},
            "has_more": False,
            "cached_at": time.time(),
            "local_date": local_date,
            "syncing": False,
            "message": str(exc)[:200],
        }
    finally:
        if owns and storage._owns_client:
            storage.client.close()


def resolve_output_item(
    repo,
    owner_id: str,
    file_id: str,
    *,
    drive: DriveStorage | None = None,
) -> tuple[dict[str, Any], DriveStorage, bool]:
    """Verify that file_id resides inside AI-Studio/<owner>/<subdir>/output/ (resolving redirects & physical disks)."""
    items, storage, owns = resolve_output_items(repo, owner_id, [file_id], drive=drive)
    return items[0], storage, owns


def resolve_output_items_with_storages(
    repo,
    owner_id: str,
    file_ids: list[str],
    *,
    drive: DriveStorage | None = None,
) -> tuple[list[dict[str, Any]], dict[str | None, DriveStorage], list[DriveStorage]]:
    """Resolve output items grouped by physical account & subdir (§5.2 #3).

    Returns ``(ordered_items, storages_by_account_id, owned_storages_to_close)``.
    """
    from . import drive_outputs_governance

    if not file_ids:
        raise APIError("INVALID_FILE_ID", "请至少指定一个原生作品文件 ID", 422)
    for fid in file_ids:
        if not isinstance(fid, str) or not FILE_ID_RE.fullmatch(fid or ""):
            raise APIError("INVALID_FILE_ID", "无效的原生作品文件 ID", 400)

    store = getattr(repo, "store", repo)
    default_subdir = native_drive_subdir()
    use_physical_routing = drive is None and _open_drive is _DEFAULT_OPEN_DRIVE

    resolved_targets: list[dict[str, Any]] = []
    for fid in file_ids:
        target = drive_outputs_governance.resolve_output_redirect_target(store, owner_id, fid)
        resolved_fid = str(target["file_id"])
        if not FILE_ID_RE.fullmatch(resolved_fid):
            raise APIError("INVALID_FILE_ID", "无效的原生作品文件 ID", 400)
        resolved_targets.append(target)

    storages_by_acct: dict[str | None, DriveStorage] = {}
    aliases_by_acct: dict[str | None, str | None] = {}
    owned_storages: list[DriveStorage] = []

    try:
        groups: dict[tuple[str | None, str], list[str]] = defaultdict(list)
        for t in resolved_targets:
            phys_acct = str(t["target_account_id"]).strip() if (use_physical_routing and t.get("target_account_id")) else None
            sub = str(t.get("subdir") or default_subdir).strip()
            rfid = str(t["file_id"])
            if rfid not in groups[(phys_acct, sub)]:
                groups[(phys_acct, sub)].append(rfid)

        primary_acct_resolved = False
        primary_acct_id: str | None = None

        resolved_by_group_fid: dict[tuple[str | None, str, str], dict[str, Any]] = {}
        for (grp_acct, grp_subdir), grp_fids in groups.items():
            if grp_acct is None:
                if not primary_acct_resolved:
                    p_storage, p_acct, p_alias, p_owns = _open_drive(repo, owner_id, drive=drive)
                    primary_acct_resolved = True
                    primary_acct_id = p_acct
                    storages_by_acct[p_acct] = p_storage
                    storages_by_acct[None] = p_storage
                    aliases_by_acct[p_acct] = p_alias
                    aliases_by_acct[None] = p_alias
                    if p_owns:
                        owned_storages.append(p_storage)
                storage = storages_by_acct[None]
                eff_acct = primary_acct_id
                eff_alias = aliases_by_acct[None]
            else:
                if grp_acct not in storages_by_acct:
                    s_storage, s_acct, s_alias, s_owns = _open_physical_output_drive(
                        repo, owner_id, grp_acct, subdir=grp_subdir, drive=drive
                    )
                    storages_by_acct[s_acct] = s_storage
                    aliases_by_acct[s_acct] = s_alias
                    if s_owns:
                        owned_storages.append(s_storage)
                storage = storages_by_acct[grp_acct]
                eff_acct = grp_acct
                eff_alias = aliases_by_acct[grp_acct]

            items: list[dict[str, Any]] | None = None
            if _scan_output_tree is _DEFAULT_SCAN_OUTPUT_TREE:
                hydrated = _hydrate_cache_for_key(
                    store, owner_id, eff_acct, eff_alias, subdir=grp_subdir,
                )
                if hydrated is not None:
                    items = hydrated[1]
            if items is None:
                if _scan_output_tree is _DEFAULT_SCAN_OUTPUT_TREE:
                    items, _, _ = _scan_output_tree(
                        storage, owner_id, eff_acct, eff_alias, force_refresh=False, subdir=grp_subdir,
                    )
                else:
                    items, _, _ = _scan_output_tree(storage, owner_id, eff_acct, eff_alias, force_refresh=False)
            by_id = {row["id"]: row for row in items}
            missing = [fid for fid in grp_fids if fid not in by_id]
            if missing:
                if _scan_output_tree is _DEFAULT_SCAN_OUTPUT_TREE:
                    items, _, _ = _scan_output_tree(
                        storage, owner_id, eff_acct, eff_alias, force_refresh=True, subdir=grp_subdir,
                    )
                else:
                    items, _, _ = _scan_output_tree(storage, owner_id, eff_acct, eff_alias, force_refresh=True)
                by_id = {row["id"]: row for row in items}
                missing = [fid for fid in grp_fids if fid not in by_id]
            if missing:
                raise APIError("NOT_FOUND", f"原生作品不存在或不在 {grp_subdir}/output 目录内", 404)
            for fid in grp_fids:
                row_copy = dict(by_id[fid])
                row_copy["subdir"] = grp_subdir
                if eff_acct and not row_copy.get("account_id"):
                    row_copy["account_id"] = eff_acct
                resolved_by_group_fid[(grp_acct, grp_subdir, fid)] = row_copy

        ordered: list[dict[str, Any]] = []
        for t in resolved_targets:
            phys_acct = str(t["target_account_id"]).strip() if (use_physical_routing and t.get("target_account_id")) else None
            sub = str(t.get("subdir") or default_subdir).strip()
            ordered.append(resolved_by_group_fid[(phys_acct, sub, str(t["file_id"]))])
        return ordered, storages_by_acct, owned_storages
    except BaseException:
        for st_obj in owned_storages:
            if getattr(st_obj, "_owns_client", False):
                st_obj.client.close()
        raise


def resolve_output_items(
    repo,
    owner_id: str,
    file_ids: list[str],
    *,
    drive: DriveStorage | None = None,
) -> tuple[list[dict[str, Any]], DriveStorage, bool]:
    """Verify that every file_id resides inside AI-Studio/<owner>/<subdir>/output/."""
    ordered, storages_by_acct, owned_storages = resolve_output_items_with_storages(
        repo, owner_id, file_ids, drive=drive
    )
    first_acct = ordered[0].get("account_id") if ordered else None
    chosen = storages_by_acct.get(first_acct) or storages_by_acct.get(None) or next(iter(storages_by_acct.values()))
    owns_chosen = chosen in owned_storages
    for st_obj in owned_storages:
        if st_obj is not chosen and getattr(st_obj, "_owns_client", False):
            st_obj.client.close()
    return ordered, chosen, owns_chosen


def set_native_output_favorite(
    repo,
    owner_id: str,
    file_id: str,
    favorite: bool,
    *,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    from . import drive_outputs_governance
    from .drive_account_migration import assert_no_active_account_migration

    assert_no_active_account_migration(repo.store, owner_id, operation="business_write")
    target = drive_outputs_governance.resolve_output_redirect_target(repo.store, owner_id, file_id)
    resolved_id = str(target["file_id"])
    offloaded = drive_outputs_governance.get_offloaded_output(repo.store, owner_id, resolved_id)
    if offloaded is not None:
        def _toggle_off(fav_set: set[str]) -> bool:
            if favorite:
                if resolved_id in fav_set:
                    return False
                fav_set.add(resolved_id)
                return True
            if resolved_id not in fav_set:
                return False
            fav_set.discard(resolved_id)
            return True

        favs = _mutate_favorites(repo.store, owner_id, _toggle_off)
        imgbed_map = load_native_output_imgbed_map(repo.store, owner_id)
        if resolved_id not in imgbed_map and isinstance(offloaded.get("imgbed"), dict):
            imgbed_map[resolved_id] = offloaded["imgbed"]
        from . import native_output_attribution

        attr_map = native_output_attribution.load_attribution_map(repo.store, owner_id)
        return _public_output_item(offloaded, favs, imgbed_map, attr_map)

    item, storage, owns = resolve_output_item(repo, owner_id, resolved_id, drive=drive)
    try:
        def _toggle(fav_set: set[str]) -> bool:
            if favorite:
                if resolved_id in fav_set:
                    return False
                fav_set.add(resolved_id)
                return True
            if resolved_id not in fav_set:
                return False
            fav_set.discard(resolved_id)
            return True

        favs = _mutate_favorites(repo.store, owner_id, _toggle)
        imgbed_map = load_native_output_imgbed_map(repo.store, owner_id)
        from . import native_output_attribution

        attr_map = native_output_attribution.load_attribution_map(repo.store, owner_id)
        return _public_output_item(item, favs, imgbed_map, attr_map)
    finally:
        if owns and storage._owns_client:
            storage.client.close()


_MAX_THUMB_PIXELS = 40_000_000
_ALLOWED_GOOGLE_THUMB_SUFFIXES = (".googleusercontent.com", ".google.com", ".googleapis.com")


def _is_allowed_google_thumb_url(url: str) -> bool:
    if not isinstance(url, str) or not url.startswith("https://"):
        return False
    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username or parsed.password:
        return False
    host = parsed.hostname.lower().rstrip(".")
    return any(host == suffix[1:] or host.endswith(suffix) for suffix in _ALLOWED_GOOGLE_THUMB_SUFFIXES)


def _fetch_bounded_thumb_bytes(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    *,
    max_bytes: int = MAX_THUMB_SOURCE_BYTES,
) -> bytes | None:
    current = url
    req_headers = dict(headers)
    for _ in range(4):
        if not _is_allowed_google_thumb_url(current):
            return None
        current_host = (urlsplit(current).hostname or "").lower()
        with client.stream("GET", current, headers=req_headers, timeout=15.0, follow_redirects=False) as resp:
            if resp.status_code in {301, 302, 303, 307, 308}:
                loc = resp.headers.get("location")
                if not loc:
                    return None
                next_url = urljoin(current, loc)
                if not _is_allowed_google_thumb_url(next_url):
                    return None
                next_host = (urlsplit(next_url).hostname or "").lower()
                if next_host != current_host:
                    req_headers.pop("Authorization", None)
                current = next_url
                continue
            if resp.status_code != 200:
                return None
            ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            if not ctype.startswith("image/"):
                return None
            cl = resp.headers.get("content-length")
            if cl and cl.isdecimal() and int(cl) > max_bytes:
                return None
            buf = bytearray()
            for chunk in resp.iter_bytes(65536):
                if not chunk:
                    continue
                if len(buf) + len(chunk) > max_bytes:
                    return None
                buf.extend(chunk)
            return bytes(buf) if buf else None
    return None


def _lanczos_resample():
    return getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)


def _webp_mode_image(image: Image.Image, *, preserve_alpha: bool = False) -> Image.Image:
    if preserve_alpha and (
        image.mode in ("RGBA", "LA")
        or (image.mode == "P" and "transparency" in getattr(image, "info", {}))
    ):
        return image.convert("RGBA")
    return image.convert("RGB")


def _encode_webp_thumbnail(raw_bytes: bytes) -> bytes:
    with Image.open(io.BytesIO(raw_bytes)) as image:
        if image.width * image.height > _MAX_THUMB_PIXELS:
            raise ValueError("image dimensions exceed thumbnail safety limit")
        image.thumbnail((480, 480))
        out = io.BytesIO()
        mode = "RGBA" if image.mode in {"RGBA", "LA"} else "RGB"
        image.convert(mode).save(out, "WEBP", quality=80)
        return out.getvalue()


def _encode_webp_hd_preview(
    raw_bytes: bytes,
    *,
    max_dim: int = PREVIEW_MAX_DIM,
    quality: int = PREVIEW_WEBP_QUALITY,
    also_thumbnail: bool = False,
) -> tuple[bytes | None, bytes | None]:
    """Encode a 1600px HD WebP preview (preserving alpha); optionally also build a 480px WebP thumbnail.

    Returns ``(None, None)`` for animated images (GIF / animated WebP) so callers can serve
    original bytes without stripping animation frames.
    """
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        if getattr(opened, "is_animated", False) and getattr(opened, "n_frames", 1) > 1:
            return None, None
        if opened.width * opened.height > _MAX_PREVIEW_PIXELS:
            raise ValueError("image dimensions exceed preview safety limit")
        image = ImageOps.exif_transpose(opened)
        hd = _webp_mode_image(image, preserve_alpha=True)
        hd.thumbnail((max_dim, max_dim), _lanczos_resample())
        out_hd = io.BytesIO()
        hd.save(out_hd, "WEBP", quality=quality)
        hd_bytes = out_hd.getvalue()

        thumb_bytes: bytes | None = None
        if also_thumbnail:
            thumb = _webp_mode_image(image, preserve_alpha=True)
            thumb.thumbnail((480, 480), _lanczos_resample())
            out_thumb = io.BytesIO()
            thumb.save(out_thumb, "WEBP", quality=80)
            thumb_bytes = out_thumb.getvalue()

        return hd_bytes, thumb_bytes


def _atomic_write_bytes(target: Path, payload: bytes) -> bool:
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(payload)
        tmp.replace(target)
        return True
    except OSError:
        tmp.unlink(missing_ok=True)
        return False


def _cached_item_for_account(
    owner_id: str,
    account_id: str | None,
    file_id: str,
    *,
    repo: Any = None,
    allow_stale: bool = True,
    subdir: str | None = None,
) -> dict[str, Any] | None:
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    cache_key = _outputs_cache_key(owner_id, account_id, resolved_subdir)
    now = time.time()
    with _LIST_LOCK:
        cached = _LIST_CACHE.get(cache_key)
        if cached is not None and (allow_stale or now - cached[0] < LIST_CACHE_TTL):
            for row in cached[1]:
                if row.get("id") == file_id:
                    return row
            return None
    if allow_stale and repo is not None:
        hydrated = _hydrate_cache_for_key(repo, owner_id, account_id, subdir=resolved_subdir)
        if hydrated is not None:
            for row in hydrated[1]:
                if row.get("id") == file_id:
                    return row
    return None


def get_native_output_thumbnail(
    repo,
    owner_id: str,
    file_id: str,
    *,
    drive: DriveStorage | None = None,
) -> tuple[bytes, str]:
    from app.storage import native_pinned_thumb_path

    from . import drive_outputs_governance

    if not FILE_ID_RE.fullmatch(file_id or ""):
        raise APIError("INVALID_FILE_ID", "无效的原生作品文件 ID", 400)
    store = getattr(repo, "store", repo)
    target = drive_outputs_governance.resolve_output_redirect_target(store, owner_id, file_id)
    resolved_id = str(target["file_id"])
    target_acct = target.get("target_account_id")
    target_subdir = target.get("subdir") or native_drive_subdir()
    if target_acct and hasattr(repo, "store"):
        from .drive_account_migration import assert_target_not_publish_guarded

        assert_target_not_publish_guarded(
            repo.store, owner_id, target_acct, subdir=target_subdir, for_read=True
        )
    pinned = native_pinned_thumb_path(owner_id, resolved_id)
    if pinned.is_file():
        offloaded = drive_outputs_governance.get_offloaded_output(store, owner_id, resolved_id)
        if offloaded is not None:
            return pinned.read_bytes(), "image/webp"
    file_id = resolved_id
    # Fast path: verify the owner's current Drive binding first, then serve from the
    # matching account's directory cache / persisted SQLite snapshot + local disk thumbnail
    # without opening DriveStorage or scanning Google Drive.
    if drive is None and _open_drive is _DEFAULT_OPEN_DRIVE:
        if target_acct:
            account_id = str(target_acct)
        else:
            account_id, account_alias = resolve_owner_drive_account(repo, owner_id)
            if account_id is None and account_alias is None:
                raise APIError("DRIVE_NOT_CONNECTED", "尚未连接 Google Drive 账号，请先在「设置」中完成授权", 409)
        cached_item = _cached_item_for_account(
            owner_id, account_id, file_id, repo=repo, allow_stale=True, subdir=target_subdir
        )
        if cached_item is not None:
            if cached_item.get("encrypted"):
                assert_readable_output_item(cached_item)
                enc_scope = scope_for_output(owner_id, account_id, subdir=target_subdir)
                enc_ver = str(cached_item.get("remote_version") or "")
                if enc_ver:
                    cached_hdr = _get_encrypted_reader().cache.get(enc_scope, file_id, enc_ver, load_thumb=True)
                    if cached_hdr is not None and cached_hdr.readable:
                        if cached_hdr.has_thumb and cached_hdr.thumb_webp is not None:
                            return cached_hdr.thumb_webp, "image/webp"
                        from .drive_encrypted_reader import (
                            ENCRYPTED_PLACEHOLDER_MIME,
                            ENCRYPTED_PLACEHOLDER_SVG,
                        )

                        return ENCRYPTED_PLACEHOLDER_SVG, ENCRYPTED_PLACEHOLDER_MIME
            else:
                fast_file = _thumb_path(owner_id, file_id, str(cached_item.get("revision") or "0"))
                if fast_file.is_file():
                    return fast_file.read_bytes(), "image/webp"

    item, storage, owns = resolve_output_item(repo, owner_id, file_id, drive=drive)
    try:
        if item.get("encrypted"):
            assert_readable_output_item(item)
            enc_scope = scope_for_output(
                owner_id, item.get("account_id") or storage.account_id, subdir=item.get("subdir")
            )
            remote_meta = remote_meta_from_output_item(item)
            try:
                thumb_res = _get_encrypted_reader().get_thumbnail(
                    storage,
                    enc_scope,
                    remote_meta,
                    expected_category="output",
                    use_cache=True,
                    allow_placeholder=True,
                )
            except Exception as exc:
                raise translate_encrypted_read_error(exc) from exc
            return thumb_res.data, thumb_res.media_type

        cache_file = _thumb_path(owner_id, file_id, str(item.get("revision") or "0"))
        if cache_file.is_file():
            return cache_file.read_bytes(), "image/webp"

        raw_thumb: bytes | None = None
        thumb_link = item.get("thumbnail_link")
        if isinstance(thumb_link, str) and _is_allowed_google_thumb_url(thumb_link):
            resized_link = re.sub(r"=s\d+$", "=s480", thumb_link)
            token = storage.google.access_token("drive")
            for headers in ({"Authorization": "Bearer " + token}, {}):
                try:
                    fetched = _fetch_bounded_thumb_bytes(storage.client, resized_link, headers)
                    if fetched:
                        raw_thumb = fetched
                        break
                except httpx.HTTPError:
                    continue

        if raw_thumb is None and item["mime"].startswith("image/"):
            declared_size = int(item.get("size") or 0)
            if 0 <= declared_size <= MAX_THUMB_SOURCE_BYTES:
                token = storage.google.access_token("drive")
                media_url = f"{storage.base_url}/files/{quote(file_id, safe='')}?alt=media"
                for attempt in range(2):
                    try:
                        with storage.client.stream(
                            "GET",
                            media_url,
                            headers={"Authorization": "Bearer " + token, "Accept": "*/*"},
                            timeout=30.0,
                            follow_redirects=False,
                        ) as resp:
                            if resp.status_code == 401 and attempt == 0:
                                try:
                                    refreshed = storage.google.access_token(
                                        "drive",
                                        refresh_mode="recover_401",
                                        failed_token=token,
                                    )
                                except TypeError:
                                    refreshed = None
                                except Exception:
                                    refreshed = None
                                if isinstance(refreshed, str) and refreshed and refreshed != token:
                                    token = refreshed
                                    continue
                                break
                            if resp.status_code == 200:
                                cl = resp.headers.get("content-length")
                                if not (cl and cl.isdecimal() and int(cl) > MAX_THUMB_SOURCE_BYTES):
                                    buf = bytearray()
                                    exceeded = False
                                    for chunk in resp.iter_bytes(65536):
                                        if not chunk:
                                            continue
                                        if len(buf) + len(chunk) > MAX_THUMB_SOURCE_BYTES:
                                            exceeded = True
                                            break
                                        buf.extend(chunk)
                                    if not exceeded and buf:
                                        raw_thumb = bytes(buf)
                            break
                    except httpx.HTTPError:
                        break
                if raw_thumb is not None and item["mime"] == "image/png":
                    try:
                        from . import native_output_attribution

                        native_output_attribution.backfill_attribution_from_png_bytes(
                            repo,
                            owner_id,
                            file_id,
                            raw_thumb,
                            mime=item["mime"],
                            drive_account_id=item.get("account_id"),
                        )
                    except Exception:
                        pass

        if raw_thumb is None:
            raise APIError("THUMBNAIL_UNAVAILABLE", "暂时无法生成该原生作品的缩略图", 404)

        try:
            webp = _encode_webp_thumbnail(raw_thumb)
        except Exception as exc:  # noqa: BLE001
            raise APIError("THUMBNAIL_UNAVAILABLE", "无法解码原生作品缩略图", 404) from exc

        tmp = cache_file.with_name(f"{cache_file.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_bytes(webp)
            tmp.replace(cache_file)
        except OSError:
            tmp.unlink(missing_ok=True)
        return webp, "image/webp"
    finally:
        if owns and storage._owns_client:
            storage.client.close()


def get_native_output_preview(
    repo,
    owner_id: str,
    file_id: str,
    *,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    """Return a 1600px HD WebP preview (with global LRU disk cache), or signal content fallback."""
    from app import imgbed_routes
    from app.integrations.imgbed import ImgBedError

    from . import drive_outputs_governance

    if not FILE_ID_RE.fullmatch(file_id or ""):
        raise APIError("INVALID_FILE_ID", "无效的原生作品文件 ID", 400)

    store = getattr(repo, "store", repo)
    target = (
        drive_outputs_governance.resolve_output_redirect_target(store, owner_id, file_id)
        if store is not None
        else {"file_id": file_id, "target_account_id": None, "subdir": None}
    )
    resolved_id = str(target["file_id"])
    target_acct = target.get("target_account_id")
    target_subdir = target.get("subdir") or native_drive_subdir()
    if target_acct and hasattr(repo, "store"):
        from .drive_account_migration import assert_target_not_publish_guarded

        assert_target_not_publish_guarded(
            repo.store, owner_id, target_acct, subdir=target_subdir, for_read=True
        )

    offloaded = (
        drive_outputs_governance.get_offloaded_output(store, owner_id, resolved_id)
        if store is not None
        else None
    )
    if offloaded is not None:
        mime = str(offloaded.get("mime") or "image/png").lower()
        if not mime.startswith("image/") or mime == "image/gif":
            return {"kind": "fallback_content", "file_id": resolved_id}
        declared_size = int(offloaded.get("size") or 0)
        if declared_size > MAX_PREVIEW_SOURCE_BYTES:
            return {"kind": "fallback_content", "file_id": resolved_id}
        rev = str(offloaded.get("md5") or offloaded.get("modified_at") or offloaded.get("offloaded_at") or "0")
        safe_rev = _safe_revision_token(rev)
        cache_file = _preview_path(owner_id, resolved_id, rev)
        if cache_file.is_file():
            _touch_cache_mtime(cache_file)
            return {
                "kind": "bytes",
                "data": cache_file.read_bytes(),
                "media_type": "image/webp",
                "file_id": resolved_id,
                "rev": safe_rev,
                "cached": True,
            }
        with _preview_flight_lock(owner_id, resolved_id, safe_rev):
            if cache_file.is_file():
                _touch_cache_mtime(cache_file)
                return {
                    "kind": "bytes",
                    "data": cache_file.read_bytes(),
                    "media_type": "image/webp",
                    "file_id": resolved_id,
                    "rev": safe_rev,
                    "cached": True,
                }
            ib = get_native_output_imgbed(store, owner_id, resolved_id) or offloaded.get("imgbed")
            if not isinstance(ib, dict) or not ib.get("url"):
                raise APIError("IMGBED_NOT_UPLOADED", "该托管作品缺少有效的图床链接", 404)
            with imgbed_routes._open_client(store, owner_id) as (ib_client, cfg):
                allow_auth = imgbed_routes._sites_match(ib.get("base_url"), cfg.get("base_url"))
                try:
                    raw_bytes, _ctype = ib_client.download_file(
                        str(ib["url"]),
                        max_bytes=MAX_PREVIEW_SOURCE_BYTES,
                        allow_auth=allow_auth,
                    )
                except ImgBedError as exc:
                    imgbed_routes._raise_imgbed_error(exc)
            try:
                hd_bytes, _ = _encode_webp_hd_preview(raw_bytes, also_thumbnail=False)
            except Exception:  # noqa: BLE001
                return {"kind": "fallback_content", "file_id": resolved_id}
            if hd_bytes is None:
                return {
                    "kind": "bytes",
                    "data": raw_bytes,
                    "media_type": mime,
                    "file_id": resolved_id,
                    "rev": safe_rev,
                    "cached": False,
                    "fallback": True,
                }
            if _atomic_write_bytes(cache_file, hd_bytes):
                _schedule_preview_cache_trim(exclude_path=cache_file)
            return {
                "kind": "bytes",
                "data": hd_bytes,
                "media_type": "image/webp",
                "file_id": resolved_id,
                "rev": safe_rev,
                "cached": False,
            }

    file_id = resolved_id
    # Fast path: serve from local preview cache using owner's cached Drive index without touching Drive.
    if drive is None and _open_drive is _DEFAULT_OPEN_DRIVE:
        if target_acct:
            account_id = str(target_acct)
        else:
            account_id, account_alias = resolve_owner_drive_account(repo, owner_id)
            if account_id is None and account_alias is None:
                raise APIError("DRIVE_NOT_CONNECTED", "尚未连接 Google Drive 账号，请先在「设置」中完成授权", 409)
        cached_item = _cached_item_for_account(
            owner_id, account_id, file_id, repo=repo, allow_stale=True, subdir=target_subdir
        )
        if cached_item is not None:
            if cached_item.get("encrypted"):
                assert_readable_output_item(cached_item)
            cached_mime = str(cached_item.get("mime") or "").lower()
            if not cached_mime.startswith("image/") or cached_mime == "image/gif":
                return {"kind": "fallback_content", "file_id": file_id}
            rev = str(cached_item.get("revision") or "0")
            cache_rev = f"enc-preview-{rev}" if cached_item.get("encrypted") else rev
            fast_file = _preview_path(owner_id, file_id, cache_rev)
            if fast_file.is_file():
                _touch_cache_mtime(fast_file)
                return {
                    "kind": "bytes",
                    "data": fast_file.read_bytes(),
                    "media_type": "image/webp",
                    "file_id": file_id,
                    "rev": _safe_revision_token(cache_rev),
                    "cached": True,
                }

    item, storage, owns = resolve_output_item(repo, owner_id, file_id, drive=drive)
    try:
        is_encrypted = bool(item.get("encrypted"))
        if is_encrypted:
            assert_readable_output_item(item)
        mime = str(item.get("mime") or "").lower()
        if not mime.startswith("image/") or mime == "image/gif":
            return {"kind": "fallback_content", "file_id": file_id}
        declared_size = int(item.get("size") or 0)
        if declared_size > MAX_PREVIEW_SOURCE_BYTES:
            return {"kind": "fallback_content", "file_id": file_id}

        rev = str(item.get("revision") or "0")
        cache_rev = f"enc-preview-{rev}" if is_encrypted else rev
        safe_rev = _safe_revision_token(cache_rev)
        cache_file = _preview_path(owner_id, file_id, cache_rev)
        if cache_file.is_file():
            _touch_cache_mtime(cache_file)
            return {
                "kind": "bytes",
                "data": cache_file.read_bytes(),
                "media_type": "image/webp",
                "file_id": file_id,
                "rev": safe_rev,
                "cached": True,
            }

        with _preview_flight_lock(owner_id, file_id, safe_rev):
            if cache_file.is_file():
                _touch_cache_mtime(cache_file)
                return {
                    "kind": "bytes",
                    "data": cache_file.read_bytes(),
                    "media_type": "image/webp",
                    "file_id": file_id,
                    "rev": safe_rev,
                    "cached": True,
                }

            try:
                raw_bytes = download_native_output_item_bytes(
                    item,
                    storage,
                    max_bytes=MAX_PREVIEW_SOURCE_BYTES,
                    owner_id=owner_id,
                )
            except APIError as exc:
                if exc.code == "PAYLOAD_TOO_LARGE":
                    return {"kind": "fallback_content", "file_id": file_id}
                raise

            if is_encrypted:
                actual_mime = detect_actual_media_mime(raw_bytes)
                if actual_mime is None or not actual_mime.startswith("image/"):
                    raise APIError("UNSUPPORTED_MEDIA", "加密作品实际内容类型与受支持的预览图片格式不匹配", 422)

            if mime == "image/png":
                try:
                    from . import native_output_attribution

                    native_output_attribution.backfill_attribution_from_png_bytes(
                        repo,
                        owner_id,
                        file_id,
                        raw_bytes,
                        mime=mime,
                        drive_account_id=item.get("account_id"),
                    )
                except Exception:
                    pass

            thumb_file = _thumb_path(owner_id, file_id, rev)
            need_thumb = (not is_encrypted) and (not thumb_file.is_file())
            try:
                if is_encrypted:
                    with _GLOBAL_THUMB_DECODE_SEMAPHORE:
                        hd_bytes, thumb_bytes = _encode_webp_hd_preview(
                            raw_bytes,
                            also_thumbnail=False,
                        )
                else:
                    hd_bytes, thumb_bytes = _encode_webp_hd_preview(
                        raw_bytes,
                        also_thumbnail=need_thumb,
                    )
            except Exception:  # noqa: BLE001
                return {"kind": "fallback_content", "file_id": file_id}

            if hd_bytes is None:
                return {
                    "kind": "bytes",
                    "data": raw_bytes,
                    "media_type": mime,
                    "file_id": file_id,
                    "rev": safe_rev,
                    "cached": False,
                    "fallback": True,
                }

            if thumb_bytes is not None and not thumb_file.is_file():
                _atomic_write_bytes(thumb_file, thumb_bytes)
            if _atomic_write_bytes(cache_file, hd_bytes):
                _schedule_preview_cache_trim(exclude_path=cache_file)

            return {
                "kind": "bytes",
                "data": hd_bytes,
                "media_type": "image/webp",
                "file_id": file_id,
                "rev": safe_rev,
                "cached": False,
            }
    finally:
        if owns and storage._owns_client:
            storage.client.close()


def download_native_output_item_bytes(
    item: dict[str, Any],
    storage: DriveStorage,
    *,
    max_bytes: int | None = None,
    token: str | None = None,
    owner_id: str | None = None,
) -> bytes:
    limit = max_bytes or settings.max_upload_bytes
    declared = int(item.get("size") or 0)
    if declared > limit:
        raise APIError("PAYLOAD_TOO_LARGE", "原生作品超过大小限制，无法读取", 413)
    if item.get("encrypted"):
        assert_readable_output_item(item)
        resolved_owner = owner_id or getattr(storage, "owner_id", None)
        if not resolved_owner:
            raise APIError("ENCRYPTED_READ_FAILED", "缺少加密读取作用域所属用户", 500)
        scope = scope_for_output(
            resolved_owner,
            item.get("account_id") or getattr(storage, "account_id", None),
            subdir=item.get("subdir"),
        )
        remote_meta = remote_meta_from_output_item(item)
        try:
            _opened, raw_bytes = _get_encrypted_reader().read_decrypted_bytes(
                storage,
                scope,
                remote_meta,
                max_bytes=limit,
                expected_category="output",
                use_cache=True,
                verify_version=True,
            )
            return raw_bytes
        except ValueError as exc:
            raise APIError("PAYLOAD_TOO_LARGE", "原生作品超过大小限制，无法读取", 413) from exc
        except Exception as exc:
            raise translate_encrypted_read_error(exc) from exc
    access_token = token or storage.google.access_token("drive")
    file_id = str(item["id"])
    url = f"{storage.base_url}/files/{quote(file_id, safe='')}?alt=media"
    for attempt in range(2):
        buf = bytearray()
        with storage.client.stream("GET", url, headers={"Authorization": "Bearer " + access_token}, timeout=60.0) as resp:
            if resp.status_code == 401 and attempt == 0:
                try:
                    refreshed = storage.google.access_token(
                        "drive",
                        refresh_mode="recover_401",
                        failed_token=access_token,
                    )
                except TypeError:
                    refreshed = None
                except Exception:
                    refreshed = None
                if isinstance(refreshed, str) and refreshed and refreshed != access_token:
                    access_token = refreshed
                    continue
            if resp.status_code < 200 or resp.status_code >= 300:
                raise APIError("DRIVE_DOWNLOAD_FAILED", f"读取 Drive 原生作品失败（HTTP {resp.status_code}）", 502)
            for chunk in resp.iter_bytes(65536):
                buf.extend(chunk)
                if len(buf) > limit:
                    raise APIError("PAYLOAD_TOO_LARGE", "原生作品超过大小限制，无法读取", 413)
        return bytes(buf)
    raise APIError("DRIVE_DOWNLOAD_FAILED", "读取 Drive 原生作品失败（HTTP 401）", 502)


def download_native_output_bytes(
    repo,
    owner_id: str,
    file_id: str,
    *,
    max_bytes: int | None = None,
    drive: DriveStorage | None = None,
) -> tuple[dict[str, Any], bytes]:
    from app import imgbed_routes
    from app.integrations.imgbed import ImgBedError

    from . import drive_outputs_governance

    store = getattr(repo, "store", None)
    target = (
        drive_outputs_governance.resolve_output_redirect_target(store, owner_id, file_id)
        if store is not None
        else {"file_id": file_id}
    )
    resolved_id = str(target["file_id"])
    offloaded = (
        drive_outputs_governance.get_offloaded_output(store, owner_id, resolved_id)
        if store is not None
        else None
    )
    if offloaded is not None:
        ib = get_native_output_imgbed(store, owner_id, resolved_id) or offloaded.get("imgbed")
        if not isinstance(ib, dict) or not ib.get("url"):
            raise APIError(
                "ASSET_DRIVE_OFFLOADED",
                "该作品 Drive 原图已释放且缺少有效图床链接，请先拉回 Google Drive 后再使用",
                409,
            )
        limit = max_bytes if max_bytes is not None else settings.max_upload_bytes
        with imgbed_routes._open_client(store, owner_id) as (ib_client, cfg):
            allow_auth = imgbed_routes._sites_match(ib.get("base_url"), cfg.get("base_url"))
            try:
                raw, _ctype = ib_client.download_file(
                    str(ib["url"]),
                    max_bytes=limit,
                    allow_auth=allow_auth,
                )
            except ImgBedError as exc:
                imgbed_routes._raise_imgbed_error(exc)
        return offloaded, raw

    item, storage, owns = resolve_output_item(repo, owner_id, resolved_id, drive=drive)
    effective_id = str(item.get("id") or resolved_id)
    try:
        raw = download_native_output_item_bytes(item, storage, max_bytes=max_bytes, owner_id=owner_id)
        if str(item.get("mime") or "") == "image/png":
            try:
                from . import native_output_attribution

                native_output_attribution.backfill_attribution_from_png_bytes(
                    repo,
                    owner_id,
                    effective_id,
                    raw,
                    mime="image/png",
                    drive_account_id=item.get("account_id"),
                )
            except Exception:
                pass
        return item, raw
    finally:
        if owns and storage._owns_client:
            storage.client.close()


def import_native_output_as_reference(
    repo,
    owner_id: str,
    file_id: str,
    project_id: str | None = None,
    *,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    item, content = download_native_output_bytes(
        repo, owner_id, file_id, max_bytes=settings.max_upload_bytes, drive=drive,
    )
    asset = save_asset(
        repo.store,
        owner_id,
        project_id,
        content,
        item["filename"],
        metadata={
            "native_drive_file_id": item["id"],
            "native_subfolder": item["subfolder"],
            "native_source": "drive",
        },
    )
    return public_asset(asset)


def _verify_output_parent_chain(
    storage: DriveStorage,
    owner_id: str,
    file_id: str,
    *,
    subdir: str | None = None,
) -> None:
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    output_folder = _find_output_folder(storage, owner_id, subdir=resolved_subdir)
    current_id = file_id
    # The gallery scans at most MAX_OUTPUT_DEPTH folders beneath the output root.
    for depth in range(MAX_OUTPUT_DEPTH + 1):
        if not output_folder or not FILE_ID_RE.fullmatch(current_id):
            break
        response = storage._request(
            "GET",
            f"{storage.base_url}/files/{quote(current_id, safe='')}",
            params={"fields": "name,parents,trashed,mimeType,appProperties"},
        )
        if response.status_code == 404:
            break
        metadata = storage._ensure_ok(response, "原生作品目录验证")
        mime = metadata.get("mimeType") or ""
        if depth == 0:
            expected_type = bool(
                _infer_media_mime(metadata.get("name") or "", mime)
                or is_encrypted_drive_candidate(
                    name=metadata.get("name"),
                    app_properties=metadata.get("appProperties"),
                )
            )
        else:
            expected_type = mime == FOLDER_MIME
        if metadata.get("trashed") or not expected_type:
            break
        parents = metadata.get("parents")
        if not isinstance(parents, list) or len(parents) != 1 or not isinstance(parents[0], str):
            break
        current_id = parents[0]
        if current_id == output_folder:
            return
    raise APIError("NOT_FOUND", f"原生作品不存在或不在 {resolved_subdir}/output 目录内", 404)


def trash_native_output(
    repo,
    owner_id: str,
    file_id: str,
    *,
    permanent: bool = False,
    delete_imgbed: bool = False,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    from . import drive_outputs_governance
    from .drive_account_migration import assert_no_active_account_migration

    target = drive_outputs_governance.resolve_output_redirect_target(repo.store, owner_id, file_id)
    resolved_id = str(target["file_id"])
    assert_no_active_account_migration(
        repo.store,
        owner_id,
        account_id=target.get("target_account_id"),
        subdir=target.get("subdir"),
        operation="business_write",
    )
    offloaded = drive_outputs_governance.get_offloaded_output(repo.store, owner_id, resolved_id)
    if offloaded is not None:
        return drive_outputs_governance.delete_offloaded_output_record(
            repo, owner_id, resolved_id, delete_imgbed=delete_imgbed
        )

    item, storage, owns = resolve_output_item(repo, owner_id, resolved_id, drive=drive)
    try:
        assert_no_active_account_migration(
            repo.store,
            owner_id,
            account_id=item.get("account_id") or storage.account_id,
            subdir=item.get("subdir"),
            operation="business_write",
        )
        _verify_output_parent_chain(storage, owner_id, resolved_id, subdir=item.get("subdir"))
        if delete_imgbed:
            from app import imgbed_routes
            from app.integrations.imgbed import ImgBedError

            fresh_imgbed = get_native_output_imgbed(repo.store, owner_id, resolved_id)
            if isinstance(fresh_imgbed, dict) and fresh_imgbed.get("remote_id"):
                with imgbed_routes._open_client(repo.store, owner_id) as (ib_client, cfg):
                    imgbed_routes._assert_matching_site(fresh_imgbed, cfg, action_label="删除图床副本")
                    try:
                        ib_client.delete_file(str(fresh_imgbed["remote_id"]))
                    except ImgBedError as exc:
                        imgbed_routes._raise_imgbed_error(exc)

        if permanent:
            response = storage._request(
                "DELETE",
                f"{storage.base_url}/files/{quote(resolved_id, safe='')}",
                retryable=False,
            )
            if response.status_code not in {200, 204, 404}:
                storage._ensure_ok(response, "永久删除")
        else:
            response = storage._request(
                "PATCH",
                f"{storage.base_url}/files/{quote(resolved_id, safe='')}",
                json_body={"trashed": True},
                params={"fields": "id,trashed"},
                retryable=False,
            )
            if response.status_code != 404:
                storage._ensure_ok(response, "移入回收站")
        def _discard_fav(fav_set: set[str]) -> bool:
            if resolved_id in fav_set:
                fav_set.discard(resolved_id)
                return True
            return False

        _mutate_favorites(repo.store, owner_id, _discard_fav)
        set_native_output_imgbed(repo.store, owner_id, resolved_id, None)
        try:
            from . import native_output_attribution

            native_output_attribution.delete_file_attributions(repo.store, owner_id, [resolved_id])
        except Exception:
            pass
        _clear_thumbs(owner_id, resolved_id)
        _clear_previews(owner_id, resolved_id)
        if item.get("encrypted"):
            try:
                enc_scope = scope_for_output(
                    owner_id, item.get("account_id") or storage.account_id, subdir=item.get("subdir")
                )
                _get_encrypted_reader().cache.invalidate_file(enc_scope, resolved_id)
            except Exception:
                pass
        try:
            from sqlalchemy import select

            from app.db import DriveOutputLocationRow

            with repo.store.db_lock(), repo.store.Session.begin() as loc_sess:
                repo.store.begin_immediate(loc_sess)
                loc_row = loc_sess.scalar(
                    select(DriveOutputLocationRow).where(
                        DriveOutputLocationRow.owner_id == owner_id,
                        DriveOutputLocationRow.file_id == resolved_id,
                    )
                )
                if loc_row is not None:
                    loc_sess.delete(loc_row)
        except Exception:
            pass
        _remove_item_from_cached_snapshot(
            repo.store,
            owner_id,
            item.get("account_id"),
            item.get("account_alias"),
            resolved_id,
            subdir=item.get("subdir"),
        )
        invalidate_drive_usage_cache(owner_id)
        return {"deleted": True, "id": resolved_id, "filename": item["filename"], "permanent": permanent}
    finally:
        if owns and storage._owns_client:
            storage.client.close()


def backfill_native_output_attributions(
    repo,
    owner_id: str,
    *,
    max_scan: int = 300,
    force_rescan: bool = False,
    only_missing_covers: bool = False,
    refresh: bool = False,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    """Scan historical Drive PNG outputs via HTTP Range reads to backfill workflow attributions & empty covers."""
    from . import native_output_attribution

    storage, account_id, account_alias, owns = _open_drive(repo, owner_id, drive=drive)
    try:
        raw_items, _, _ = _scan_output_tree(
            storage, owner_id, account_id, account_alias, force_refresh=refresh,
        )
        result = native_output_attribution.backfill_attributions_batch(
            repo,
            owner_id,
            raw_items,
            storage,
            max_scan=max_scan,
            force_rescan=force_rescan,
            only_missing_covers=only_missing_covers,
            drive_account_id=account_id,
        )
        result["account_id"] = account_id
        result["account_alias"] = account_alias
        return result
    finally:
        if owns and storage._owns_client:
            storage.client.close()


def _sanitize_json_numbers(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _sanitize_json_numbers(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_json_numbers(v) for v in val]
    return val


def _parse_json_chunk(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    return _sanitize_json_numbers(parsed)


def _is_valid_api_prompt_graph(obj: Any) -> bool:
    if not isinstance(obj, dict) or not obj:
        return False
    if isinstance(obj.get("nodes"), list):
        return False
    node_hits = 0
    for value in obj.values():
        if isinstance(value, dict) and isinstance(value.get("class_type"), str) and value["class_type"].strip():
            inputs = value.get("inputs")
            if inputs is None or isinstance(inputs, dict):
                node_hits += 1
    return node_hits > 0


def extract_native_output_workflow(
    repo,
    owner_id: str,
    file_id: str,
    *,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    """Extract embedded ComfyUI API prompt / UI workflow from a Drive PNG via fast HTTP Range reads."""
    from . import native_output_attribution

    item, storage, owns = resolve_output_item(repo, owner_id, file_id, drive=drive)
    effective_id = str(item.get("id") or file_id)
    try:
        if item.get("encrypted"):
            assert_readable_output_item(item)
        mime = str(item.get("mime") or "")
        filename = str(item.get("filename") or "")
        if mime != "image/png" and not filename.lower().endswith(".png"):
            raise APIError(
                "UNSUPPORTED_MEDIA",
                "仅支持从 PNG 原图提取 ComfyUI 工作流元数据",
                422,
            )
        file_size = int(item.get("size") or 0)
        if item.get("encrypted"):
            enc_scope = scope_for_output(
                owner_id, item.get("account_id") or storage.account_id, subdir=item.get("subdir")
            )
            remote_meta = remote_meta_from_output_item(item)
            sniffer = native_output_attribution.StreamingPngTextSniffer()
            try:
                with _get_encrypted_reader().open_decrypted_stream(
                    storage,
                    enc_scope,
                    remote_meta,
                    range_header=None,
                    expected_category="output",
                    use_cache=True,
                    verify_version=True,
                ) as dec_stream:
                    for piece in dec_stream.iter_bytes():
                        sniffer.feed(piece)
                        if sniffer.done:
                            break
            except APIError:
                raise
            except Exception as exc:
                raise translate_encrypted_read_error(exc) from exc
            chunks = dict(sniffer.chunks) if sniffer.saw_signature else {}
        else:
            try:
                chunks = native_output_attribution.fetch_png_metadata_chunks_via_range(
                    storage,
                    effective_id,
                    file_size=file_size,
                    require_workflow=True,
                )
            except APIError:
                raise
            except Exception as exc:
                log.warning("Failed Range PNG metadata read for file_id=%s: %s", effective_id, exc)
                raise APIError("DRIVE_READ_FAILED", "读取 PNG 元数据失败，请稍后重试", 502) from exc

        if chunks:
            try:
                if native_output_attribution.needs_png_backfill(repo.store, owner_id, effective_id):
                    native_output_attribution.backfill_attribution_from_png_chunks(
                        repo,
                        owner_id,
                        effective_id,
                        chunks,
                        drive_account_id=item.get("account_id"),
                    )
            except Exception:
                pass

        workflow_key = item.get("workflow_key")
        workflow_title = item.get("workflow_title")
        try:
            attr_rec = native_output_attribution.load_attribution_map(repo.store, owner_id).get(effective_id)
            if isinstance(attr_rec, dict):
                workflow_key = attr_rec.get("workflow_key") or workflow_key
                workflow_title = attr_rec.get("workflow_title") or workflow_title
                if workflow_key and not workflow_title:
                    from . import native_workflow_prefs

                    prefs = native_workflow_prefs.load_prefs(
                        repo,
                        owner_id,
                        drive_account_id=item.get("account_id"),
                    )
                    pref_entry = (prefs.get("items") or {}).get(workflow_key)
                    if isinstance(pref_entry, dict):
                        fallback_title = pref_entry.get("display_name") or pref_entry.get("title")
                        if fallback_title:
                            workflow_title = str(fallback_title)
        except Exception:
            pass

        raw_prompt = _parse_json_chunk(chunks.get("prompt"))
        raw_workflow = _parse_json_chunk(chunks.get("workflow"))

        api_graph = raw_prompt if _is_valid_api_prompt_graph(raw_prompt) else None
        if api_graph is None and _is_valid_api_prompt_graph(raw_workflow):
            api_graph = raw_workflow
        ui_graph = raw_workflow if isinstance(raw_workflow, dict) and isinstance(raw_workflow.get("nodes"), list) else None

        return {
            "file_id": effective_id,
            "filename": filename,
            "mime": mime or "image/png",
            "workflow_key": workflow_key,
            "workflow_title": workflow_title,
            "has_api_graph": api_graph is not None,
            "api_graph": api_graph,
            "api_node_count": len(api_graph) if api_graph else 0,
            "has_ui_graph": ui_graph is not None,
            "ui_graph": ui_graph,
            "ui_node_count": len(ui_graph.get("nodes") or []) if ui_graph else 0,
        }
    finally:
        if owns and storage._owns_client:
            storage.client.close()
