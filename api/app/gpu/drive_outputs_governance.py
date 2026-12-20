"""Google Drive Native ComfyUI outputs storage governance, Way-A ImgBed offload, and idempotent Drive restore."""

from __future__ import annotations

import hashlib
import io
import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

from PIL import Image
from sqlalchemy import select

from app import imgbed_routes
from app.common import APIError
from app.config import settings
from app.db import (
    DriveCleanupPreviewRow,
    DriveOutputLocationRow,
    DriveWorkspaceEntryRow,
    NativeOffloadedOutputRow,
    NativeOutputRedirectRow,
    SettingRow,
    utc_isoformat,
    utcnow,
)
from app.integrations.imgbed import ImgBedError
from app.storage import (
    ALLOWED as ALLOWED_MEDIA_MIMES,
)
from app.storage import (
    asset_mutation_lock,
    delete_native_pinned_thumb,
    write_native_pinned_thumb_from_bytes,
)

from . import drive_crypto, drive_encryption_config, drive_usage, native_output_attribution, native_outputs
from . import drive_storage_governance as dsg
from .drive import DriveStorage
from .drive_vault import DriveVaultError, DriveVaultStore, VaultScope
from .native_drive_scope import (
    assert_drive_account_matches,
    assert_drive_write_in_native_subdir,
    native_drive_subdir,
)

_VALID_AGE_DAYS = frozenset({0, 7, 14, 30, 60, 90})


def _is_encrypted_output_row(row: dict[str, Any] | None) -> bool:
    if not isinstance(row, dict):
        return False
    if row.get("encrypted") is True:
        return True
    if row.get("encrypted_status") not in (None, "", "plaintext"):
        return True
    fname = str(row.get("filename") or "").strip().lower()
    if fname.endswith(drive_crypto.DRIVE_ENCRYPTED_EXT):
        return True
    sub = str(row.get("subfolder") or "").strip().replace("\\", "/").strip("/")
    if sub == "_enc" or sub.startswith("_enc/"):
        return True
    return False


def _ensure_encrypted_output_month_folder(
    storage: DriveStorage,
    owner_id: str,
    *,
    month_str: str | None = None,
) -> tuple[str, str, str]:
    """Ensure ``AI-Studio/<owner>/<subdir>/output/_enc/<YYYY-MM>`` exists and verify write boundary."""
    resolved_subdir = native_drive_subdir()
    root_id = storage._folder("AI-Studio", "root")
    owner_fid = storage._folder(owner_id, root_id)
    nc_fid = storage._folder(resolved_subdir, owner_fid)
    out_fid = storage._folder("output", nc_fid)
    enc_fid = storage._folder("_enc", out_fid)
    resolved_month = month_str or datetime.now(timezone.utc).strftime("%Y-%m")
    month_fid = storage._folder(resolved_month, enc_fid)
    assert_drive_write_in_native_subdir(
        storage,
        native_subdir_folder_id=nc_fid,
        target_id=month_fid,
        owner_folder_id=owner_fid,
        subdir=resolved_subdir,
    )
    return month_fid, nc_fid, owner_fid


def _try_generate_drive_file_id(storage: DriveStorage) -> str | None:
    """Best-effort Drive v3 ``files.generateIds`` for idempotent encrypted restore."""
    try:
        resp = dsg._drive_request_with_backoff(
            storage,
            "GET",
            storage.base_url + "/files/generateIds",
            params={"count": "1", "space": "drive"},
            max_attempts=2,
        )
        if resp is None or resp.status_code != 200:
            return None
        payload = storage._json(resp)
        ids = payload.get("ids") if isinstance(payload, dict) else None
        if isinstance(ids, list) and ids and isinstance(ids[0], str) and ids[0].strip():
            return ids[0].strip()
    except Exception:
        return None
    return None


def _upload_encrypted_output_multipart(
    storage: DriveStorage,
    *,
    parent_folder_id: str,
    filename: str,
    ciphertext: bytes,
    app_properties: dict[str, str],
    file_id: str | None = None,
) -> dict[str, Any]:
    boundary = f"studio_enc_restore_{uuid.uuid4().hex}"
    meta: dict[str, Any] = {
        "name": filename,
        "parents": [parent_folder_id],
        "mimeType": drive_crypto.DRIVE_ENCRYPTED_MIME,
        "appProperties": dict(app_properties),
    }
    if file_id:
        meta["id"] = file_id
    body = (
        f"--{boundary}\r\n"
        "Content-Type: application/json; charset=UTF-8\r\n\r\n"
        f"{json.dumps(meta, ensure_ascii=False)}\r\n"
        f"--{boundary}\r\n"
        f"Content-Type: {drive_crypto.DRIVE_ENCRYPTED_MIME}\r\n\r\n"
    ).encode("utf-8") + ciphertext + f"\r\n--{boundary}--\r\n".encode("utf-8")

    resp = storage._request(
        "POST",
        storage.upload_url + "/files",
        params={"uploadType": "multipart", "fields": "id,name,mimeType,size,md5Checksum,version,modifiedTime,createdTime,parents,appProperties"},
        content=body,
        headers={"Content-Type": f"multipart/related; boundary={boundary}"},
        retryable=False,
    )
    return storage._ensure_ok(resp, "加密作品拉回 Drive 上传")


def _build_canonical_output_relpath(subfolder: str, filename: str, fallback_id: str) -> str:
    clean_name = str(filename or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    if not clean_name or clean_name in {".", ".."}:
        clean_name = f"{fallback_id}.png"
    clean_segs = [
        seg.strip()
        for seg in str(subfolder or "").replace("\\", "/").split("/")
        if seg.strip() and seg.strip() not in {".", ".."}
    ]
    if clean_segs and clean_segs[0] == "_enc":
        clean_segs = clean_segs[1:]
    candidate = "/".join([*clean_segs, clean_name]) if clean_segs else clean_name
    try:
        return drive_crypto.validate_relpath("output", candidate)
    except drive_crypto.FormatError:
        safe_base = f"restored-{fallback_id[:16]}.png"
        return drive_crypto.validate_relpath("output", safe_base)


def _store_of(repo):
    return getattr(repo, "store", repo)


def offloaded_row_id(owner_id: str, file_id: str) -> str:
    digest = hashlib.sha256(f"{owner_id}\0{file_id}".encode("utf-8")).hexdigest()[:32]
    return f"nfo_{digest}"


def redirect_row_id(owner_id: str, old_file_id: str) -> str:
    digest = hashlib.sha256(f"{owner_id}\0{old_file_id}".encode("utf-8")).hexdigest()[:32]
    return f"nfr_{digest}"


def _parse_iso_dt(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _imgbed_upload_mode(rec: dict[str, Any] | None) -> str:
    if not isinstance(rec, dict):
        return "original"
    raw = str(rec.get("upload_mode") or rec.get("mode") or "original").strip().lower()
    return "stripped" if raw == "stripped" else "original"


# ---------------------------------------------------------------------------
# Offloaded Output Persistence & Redirect Resolution
# ---------------------------------------------------------------------------


def resolve_output_redirect(store, owner_id: str, file_id: str, *, max_hops: int = 5) -> str:
    """Resolve old_file_id -> new_file_id chain created when offloaded outputs are restored to Drive."""
    current = str(file_id or "").strip()
    if not current or not hasattr(store, "Session"):
        return current
    visited: set[str] = {current}
    with store.db_lock():
        with store.Session() as session:
            for _ in range(max_hops):
                row = session.scalar(
                    select(NativeOutputRedirectRow).where(
                        NativeOutputRedirectRow.owner_id == owner_id,
                        NativeOutputRedirectRow.old_file_id == current,
                    )
                )
                if row is None or not row.new_file_id or row.new_file_id in visited:
                    break
                current = row.new_file_id
                visited.add(current)
    return current


def output_location_row_id(owner_id: str, file_id: str) -> str:
    return hashlib.sha256(f"drive-output-location:{owner_id}:{file_id}".encode()).hexdigest()


def resolve_output_redirect_target(
    store_or_repo,
    owner_id: str,
    file_id: str,
    *,
    max_hops: int = 16,
) -> dict[str, Any]:
    """Resolve an owner-scoped output ID to its final file ID and physical Drive location.

    Follows ``NativeOutputRedirectRow`` chains (detecting cycles and excessive depth), then
    reconciles with ``DriveOutputLocationRow`` without guessing when account ownership is
    missing or ambiguous.
    """
    owner = str(owner_id or "").strip()
    requested = str(file_id or "").strip()
    if not owner or not requested:
        raise APIError("VALIDATION_ERROR", "owner_id 与 file_id 不能为空", 422)
    store = _store_of(store_or_repo)
    if not hasattr(store, "Session"):
        return {
            "requested_file_id": requested,
            "file_id": requested,
            "redirected": False,
            "hops": 0,
            "origin_account_id": None,
            "target_account_id": None,
            "subdir": None,
            "migration_job_id": None,
            "remote_version": None,
            "location_known": False,
        }

    current = requested
    visited: set[str] = {current}
    hops = 0
    origin_account_id: str | None = None
    target_account_id: str | None = None
    subdir: str | None = None
    migration_job_id: str | None = None

    with store.db_lock(), store.Session() as session:
        while True:
            row = session.scalar(
                select(NativeOutputRedirectRow).where(
                    NativeOutputRedirectRow.owner_id == owner,
                    NativeOutputRedirectRow.old_file_id == current,
                )
            )
            if row is None or not row.new_file_id:
                break
            next_id = str(row.new_file_id).strip()
            if not next_id:
                break
            if next_id in visited:
                raise APIError(
                    "REDIRECT_CYCLE_DETECTED",
                    f"检测到作品重定向环路（{requested} -> {next_id}），已拒绝猜测目标位置",
                    409,
                )
            hops += 1
            if hops > max_hops:
                raise APIError(
                    "REDIRECT_DEPTH_EXCEEDED",
                    f"作品重定向链深度超过上限（{max_hops}），请先修复重定向记录",
                    409,
                )
            rdata = row.data if isinstance(row.data, dict) else {}
            if origin_account_id is None:
                raw_origin = rdata.get("origin_account_id") or rdata.get("source_account_id")
                if isinstance(raw_origin, str) and raw_origin.strip():
                    origin_account_id = raw_origin.strip()
            raw_target = rdata.get("target_account_id") or rdata.get("drive_account_id")
            if isinstance(raw_target, str) and raw_target.strip():
                target_account_id = raw_target.strip()
            raw_subdir = rdata.get("subdir") or rdata.get("native_subdir")
            if isinstance(raw_subdir, str) and raw_subdir.strip():
                subdir = raw_subdir.strip()
            raw_job = rdata.get("migration_job_id")
            if isinstance(raw_job, str) and raw_job.strip():
                migration_job_id = raw_job.strip()
            visited.add(next_id)
            current = next_id

        loc_row = session.scalar(
            select(DriveOutputLocationRow).where(
                DriveOutputLocationRow.owner_id == owner,
                DriveOutputLocationRow.file_id == current,
            )
        )
        remote_version: str | None = None
        if loc_row is not None:
            loc_acct = str(loc_row.account_id or "").strip() or None
            if target_account_id is not None and loc_acct is not None and target_account_id != loc_acct:
                raise APIError(
                    "REDIRECT_LOCATION_CONFLICT",
                    f"作品 {current} 的重定向目标账号（{target_account_id}）与物理位置索引（{loc_acct}）冲突",
                    409,
                )
            if target_account_id is None:
                target_account_id = loc_acct
            if subdir is None and loc_row.subdir:
                subdir = str(loc_row.subdir)
            if migration_job_id is None and loc_row.migration_job_id:
                migration_job_id = str(loc_row.migration_job_id)
            remote_version = loc_row.remote_version

        # Backfill missing account on legacy redirects from verified ownership records (§5.2 #2);
        # refuse to guess when multiple physical accounts hold outputs and ownership is ambiguous.
        if hops > 0 and target_account_id is None:
            inferred_accts: set[str] = set()
            off_row = session.scalar(
                select(NativeOffloadedOutputRow).where(
                    NativeOffloadedOutputRow.owner_id == owner,
                    NativeOffloadedOutputRow.file_id == current,
                )
            )
            if off_row is not None and isinstance(off_row.account_id, str) and off_row.account_id.strip():
                inferred_accts.add(off_row.account_id.strip())
            attr_row = session.get(SettingRow, f"native-output-attribution:{owner}")
            if attr_row is not None and isinstance(attr_row.data, dict):
                by_fid = attr_row.data.get("by_file_id")
                if isinstance(by_fid, dict):
                    rec = by_fid.get(current)
                    if isinstance(rec, dict) and isinstance(rec.get("drive_account_id"), str) and rec["drive_account_id"].strip():
                        inferred_accts.add(rec["drive_account_id"].strip())
            if len(inferred_accts) == 1:
                target_account_id = next(iter(inferred_accts))
            elif len(inferred_accts) > 1:
                raise APIError(
                    "REDIRECT_ACCOUNT_AMBIGUOUS",
                    f"旧作品重定向（{requested} -> {current}）存在多份冲突账号归属记录，拒绝猜测目标物理盘",
                    409,
                )
            else:
                distinct_loc_accts = {
                    str(a).strip()
                    for a in session.scalars(
                        select(DriveOutputLocationRow.account_id).where(
                            DriveOutputLocationRow.owner_id == owner,
                        ).distinct()
                    ).all()
                    if isinstance(a, str) and a.strip()
                }
                if len(distinct_loc_accts) > 1:
                    raise APIError(
                        "REDIRECT_ACCOUNT_AMBIGUOUS",
                        f"旧作品重定向（{requested} -> {current}）缺少账号归属且当前存在多物理盘映射，拒绝猜测目标盘",
                        409,
                    )

    return {
        "requested_file_id": requested,
        "file_id": current,
        "redirected": hops > 0,
        "hops": hops,
        "origin_account_id": origin_account_id,
        "target_account_id": target_account_id,
        "subdir": subdir,
        "migration_job_id": migration_job_id,
        "remote_version": remote_version,
        "location_known": target_account_id is not None,
    }


def list_active_redirect_old_ids(store_or_repo, owner_id: str) -> set[str]:
    """Return all ``old_file_id``s that have an active redirect for ``owner_id``."""
    store = _store_of(store_or_repo)
    if not hasattr(store, "Session"):
        return set()
    with store.db_lock(), store.Session() as session:
        rows = session.scalars(
            select(NativeOutputRedirectRow.old_file_id).where(
                NativeOutputRedirectRow.owner_id == str(owner_id or "").strip(),
            )
        ).all()
        return {str(fid).strip() for fid in rows if isinstance(fid, str) and fid.strip()}


def list_secondary_output_locations(
    store_or_repo,
    owner_id: str,
    *,
    primary_account_id: str | None,
    subdir: str,
) -> dict[str, set[str]]:
    """Return ``{account_id: {file_id, ...}}`` for tracked outputs on physical disks other than ``primary_account_id``."""
    store = _store_of(store_or_repo)
    if not hasattr(store, "Session"):
        return {}
    owner = str(owner_id or "").strip()
    primary = str(primary_account_id or "").strip() or None
    target_subdir = str(subdir or native_drive_subdir()).strip()
    with store.db_lock(), store.Session() as session:
        redirected_old = {
            str(fid).strip()
            for fid in session.scalars(
                select(NativeOutputRedirectRow.old_file_id).where(
                    NativeOutputRedirectRow.owner_id == owner,
                )
            ).all()
            if isinstance(fid, str) and fid.strip()
        }
        loc_rows = session.scalars(
            select(DriveOutputLocationRow).where(
                DriveOutputLocationRow.owner_id == owner,
                DriveOutputLocationRow.subdir == target_subdir,
            )
        ).all()
        grouped: dict[str, set[str]] = {}
        for row in loc_rows:
            acct = str(row.account_id or "").strip()
            fid = str(row.file_id or "").strip()
            if not acct or not fid or fid in redirected_old:
                continue
            if primary is not None and acct == primary:
                continue
            grouped.setdefault(acct, set()).add(fid)
        return grouped


def list_offloaded_outputs(store, owner_id: str) -> list[dict[str, Any]]:
    if not hasattr(store, "Session"):
        return []
    with store.db_lock():
        with store.Session() as session:
            rows = session.scalars(
                select(NativeOffloadedOutputRow)
                .where(
                    NativeOffloadedOutputRow.owner_id == owner_id,
                    NativeOffloadedOutputRow.state.in_(("offloaded", "offloading")),
                )
                .order_by(NativeOffloadedOutputRow.source_created_at.desc())
            ).all()
            return [_offloaded_row_to_dict(r) for r in rows]


def get_offloaded_output(store, owner_id: str, file_id: str) -> dict[str, Any] | None:
    if not hasattr(store, "Session"):
        return None
    with store.db_lock():
        with store.Session() as session:
            row = session.scalar(
                select(NativeOffloadedOutputRow).where(
                    NativeOffloadedOutputRow.owner_id == owner_id,
                    NativeOffloadedOutputRow.file_id == file_id,
                )
            )
            return _offloaded_row_to_dict(row) if row is not None else None


def _offloaded_row_to_dict(row: NativeOffloadedOutputRow) -> dict[str, Any]:
    data = dict(row.data or {})
    fid = row.file_id
    imgbed = data.get("imgbed") if isinstance(data.get("imgbed"), dict) else None
    upload_mode = _imgbed_upload_mode(imgbed)
    return {
        "row_id": row.id,
        "id": fid,
        "file_id": fid,
        "account_id": row.account_id,
        "account_alias": data.get("account_alias"),
        "state": row.state,
        "storage_state": "drive_offloaded",
        "offloaded_at": data.get("offloaded_at"),
        "offload_delete_mode": data.get("offload_delete_mode"),
        "offload_upload_mode": upload_mode,
        "filename": data.get("filename") or f"{fid}.png",
        "subfolder": data.get("subfolder") or "",
        "path": data.get("path") or data.get("filename") or fid,
        "mime": data.get("mime") or "image/png",
        "size": int(data.get("original_size") or data.get("size") or 0),
        "width": data.get("width"),
        "height": data.get("height"),
        "md5": data.get("md5"),
        "created_at": data.get("created_at") or utc_isoformat(row.source_created_at),
        "modified_at": data.get("modified_at") or data.get("created_at") or utc_isoformat(row.source_created_at),
        "pinned_thumb_key": data.get("pinned_thumb_key"),
        "imgbed": imgbed,
        "restore_attempt_token": data.get("restore_attempt_token"),
        "thumbnail_url": f"/api/gpu/native/outputs/{fid}/thumbnail",
        "preview_url": native_outputs._preview_url_for(
            fid,
            str(data.get("mime") or "image/png"),
            str(data.get("md5") or data.get("modified_at") or data.get("offloaded_at") or "0"),
        ),
        "content_url": f"/api/gpu/native/outputs/{fid}/content",
    }


def delete_offloaded_output_row(store, owner_id: str, file_id: str, *, remove_thumb: bool = True) -> bool:
    deleted = False
    with store.db_lock():
        with store.Session.begin() as session:
            store.begin_immediate(session)
            row = session.scalar(
                select(NativeOffloadedOutputRow).where(
                    NativeOffloadedOutputRow.owner_id == owner_id,
                    NativeOffloadedOutputRow.file_id == file_id,
                )
            )
            if row is not None:
                session.delete(row)
                deleted = True
    if remove_thumb:
        delete_native_pinned_thumb(owner_id, file_id)
    return deleted


def delete_offloaded_output_record(
    repo,
    owner_id: str,
    file_id: str,
    *,
    delete_imgbed: bool = False,
) -> dict[str, Any]:
    """Delete a drive_offloaded output record (and optionally its remote ImgBed copy)."""
    store = _store_of(repo)
    with asset_mutation_lock(owner_id, f"native:{file_id}"):
        rec = get_offloaded_output(store, owner_id, file_id)
        if rec is None:
            raise APIError("NOT_FOUND", "托管作品记录不存在", 404)
        imgbed_deleted = False
        if delete_imgbed:
            fresh_imgbed = native_outputs.get_native_output_imgbed(store, owner_id, file_id) or rec.get("imgbed")
            if isinstance(fresh_imgbed, dict) and fresh_imgbed.get("remote_id"):
                with imgbed_routes._open_client(store, owner_id) as (client, cfg):
                    imgbed_routes._assert_matching_site(
                        fresh_imgbed, cfg, action_label="删除远端图床副本", allow_force_unlink_hint=False
                    )
                    try:
                        client.delete_file(str(fresh_imgbed["remote_id"]))
                        imgbed_deleted = True
                    except ImgBedError as exc:
                        imgbed_routes._raise_imgbed_error(exc)
        delete_offloaded_output_row(store, owner_id, file_id, remove_thumb=True)
        native_outputs._clear_previews(owner_id, file_id)
        native_outputs._mutate_favorites(store, owner_id, lambda favs: (favs.discard(file_id) or True) if file_id in favs else False)
        native_outputs.set_native_output_imgbed(store, owner_id, file_id, None)
        native_outputs.invalidate_native_outputs_cache(owner_id, store=store, account_id=rec.get("account_id"))
        return {
            "deleted": True,
            "id": file_id,
            "storage_state": "drive_offloaded",
            "imgbed_deleted": imgbed_deleted,
        }


# ---------------------------------------------------------------------------
# Outputs Storage Portrait (GET /api/gpu/storage/drive/outputs/summary)
# ---------------------------------------------------------------------------


def _load_drive_outputs_for_account(
    repo,
    owner_id: str,
    *,
    account_id: str | None = None,
    refresh: bool = False,
    drive: DriveStorage | None = None,
) -> tuple[list[dict[str, Any]], str | None, str | None, str | None, float]:
    """Load Drive native outputs via incremental cache for the strictly resolved account."""
    if drive is not None:
        resolved_account_id = drive.account_id
        account_alias = resolved_account_id or "默认 Drive 账号"
        storage = drive
        owns = False
    else:
        resolved_account_id, account_alias, _ = drive_usage.resolve_explicit_drive_account(
            repo, owner_id, account_id
        )
        if resolved_account_id is None and account_alias is None:
            return [], None, None, None, 0.0
        storage = DriveStorage(
            {"id": "outputs-gov", "owner_id": owner_id},
            repo,
            account_id=resolved_account_id,
        )
        owns = True

    try:
        owner_folder = drive_usage._find_owner_folder_readonly(storage, owner_id)
        if native_outputs._scan_output_tree is not native_outputs._DEFAULT_SCAN_OUTPUT_TREE:
            raw_items, _, cached_at = native_outputs._scan_output_tree(
                storage, owner_id, resolved_account_id, account_alias, force_refresh=refresh
            )
        else:
            hydrated = native_outputs._hydrate_cache_for_key(
                _store_of(repo), owner_id, resolved_account_id, account_alias
            )
            if not refresh and hydrated is not None:
                cached_at, raw_items, _, _ = hydrated
            else:
                raw_items, _, cached_at = native_outputs._scan_output_tree(
                    storage, owner_id, resolved_account_id, account_alias, force_refresh=refresh
                )
        return list(raw_items), resolved_account_id, account_alias, owner_folder, float(cached_at or 0.0)
    finally:
        if owns and storage._owns_client:
            storage.client.close()


def outputs_storage_summary(
    repo,
    owner_id: str,
    *,
    account_id: str | None = None,
    refresh: bool = False,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    store = _store_of(repo)
    raw_items, resolved_account_id, account_alias, owner_folder, cached_at = _load_drive_outputs_for_account(
        repo, owner_id, account_id=account_id, refresh=refresh, drive=drive
    )
    all_offloaded_rows = list_offloaded_outputs(store, owner_id)
    if resolved_account_id is not None:
        from .accounts import AccountService

        default_acct = AccountService.default_account_id(owner_id)
        offloaded_rows = [
            r
            for r in all_offloaded_rows
            if (r.get("account_id") or default_acct) == resolved_account_id
        ]
    else:
        offloaded_rows = all_offloaded_rows if account_alias is not None else []
    if resolved_account_id is None and account_alias is None and not offloaded_rows:
        return {
            "connected": False,
            "account_id": None,
            "account_alias": None,
            "scanned_at": None,
            "totals": {
                "drive_count": 0,
                "drive_bytes": 0,
                "image_count": 0,
                "image_bytes": 0,
                "video_count": 0,
                "video_bytes": 0,
                "favorited_count": 0,
                "favorited_bytes": 0,
                "unfavorited_count": 0,
                "unfavorited_bytes": 0,
                "imgbed_original_count": 0,
                "imgbed_original_bytes": 0,
                "imgbed_stripped_count": 0,
                "imgbed_stripped_bytes": 0,
                "offloaded_count": 0,
                "offloaded_original_bytes": 0,
                "encrypted_count": 0,
                "encrypted_bytes": 0,
            },
            "by_month": [],
            "by_workflow": [],
            "by_subfolder": [],
            "top_largest": [],
        }

    favorites = native_outputs._load_favorites(store, owner_id)
    imgbed_map = native_outputs.load_native_output_imgbed_map(store, owner_id)
    attr_map = native_output_attribution.bind_and_resolve_attributions(
        repo, owner_id, raw_items, drive_account_id=resolved_account_id
    )

    totals = {
        "drive_count": len(raw_items),
        "drive_bytes": 0,
        "image_count": 0,
        "image_bytes": 0,
        "video_count": 0,
        "video_bytes": 0,
        "favorited_count": 0,
        "favorited_bytes": 0,
        "unfavorited_count": 0,
        "unfavorited_bytes": 0,
        "imgbed_original_count": 0,
        "imgbed_original_bytes": 0,
        "imgbed_stripped_count": 0,
        "imgbed_stripped_bytes": 0,
        "offloaded_count": len(offloaded_rows),
        "offloaded_original_bytes": sum(int(r.get("size") or 0) for r in offloaded_rows),
        "encrypted_count": 0,
        "encrypted_bytes": 0,
    }

    months: dict[str, dict[str, Any]] = {}
    workflows: dict[str, dict[str, Any]] = {}
    subfolders: dict[str, dict[str, Any]] = {}
    enriched_for_top: list[dict[str, Any]] = []

    for row in raw_items:
        fid = str(row["id"])
        size = max(0, int(row.get("size") or 0))
        mime = str(row.get("mime") or "")
        is_img = mime.startswith("image/")
        is_vid = mime.startswith("video/")
        is_enc = _is_encrypted_output_row(row)
        is_fav = fid in favorites
        ib = imgbed_map.get(fid)
        ib_mode = _imgbed_upload_mode(ib) if isinstance(ib, dict) and ib.get("url") else None
        attr = attr_map.get(fid) or {}
        wkey = str(attr.get("workflow_key") or "__unassigned__")
        wtitle = str(attr.get("workflow_title") or ("未归属工作流" if wkey == "__unassigned__" else wkey))
        sub = str(row.get("subfolder") or "(根目录)")
        raw_ts = str(row.get("modified_at") or row.get("created_at") or "")
        month = raw_ts[:7] if len(raw_ts) >= 7 and raw_ts[4] == "-" else "未知月份"

        totals["drive_bytes"] += size
        if is_enc:
            totals["encrypted_count"] += 1
            totals["encrypted_bytes"] += size
        if is_img:
            totals["image_count"] += 1
            totals["image_bytes"] += size
        elif is_vid:
            totals["video_count"] += 1
            totals["video_bytes"] += size

        if is_fav:
            totals["favorited_count"] += 1
            totals["favorited_bytes"] += size
        else:
            totals["unfavorited_count"] += 1
            totals["unfavorited_bytes"] += size

        if is_img and not is_enc and ib_mode == "original":
            totals["imgbed_original_count"] += 1
            totals["imgbed_original_bytes"] += size
        elif is_img and not is_enc and ib_mode == "stripped":
            totals["imgbed_stripped_count"] += 1
            totals["imgbed_stripped_bytes"] += size

        m_entry = months.setdefault(month, {"month": month, "count": 0, "bytes": 0, "image_count": 0, "video_count": 0})
        m_entry["count"] += 1
        m_entry["bytes"] += size
        if is_img:
            m_entry["image_count"] += 1
        elif is_vid:
            m_entry["video_count"] += 1

        w_entry = workflows.setdefault(wkey, {"workflow_key": wkey, "workflow_title": wtitle, "count": 0, "bytes": 0})
        w_entry["count"] += 1
        w_entry["bytes"] += size

        s_entry = subfolders.setdefault(sub, {"subfolder": sub, "count": 0, "bytes": 0})
        s_entry["count"] += 1
        s_entry["bytes"] += size

        enriched_for_top.append(
            {
                "id": fid,
                "filename": row.get("filename"),
                "subfolder": row.get("subfolder") or "",
                "path": row.get("path") or row.get("filename"),
                "mime": mime,
                "size": size,
                "favorite": is_fav,
                "modified_at": row.get("modified_at") or row.get("created_at"),
                "workflow_key": None if wkey == "__unassigned__" else wkey,
                "workflow_title": wtitle,
                "imgbed_mode": ib_mode,
                "thumbnail_url": row.get("thumbnail_url") or f"/api/gpu/native/outputs/{fid}/thumbnail",
                "encrypted": is_enc,
                "readable": bool(row.get("readable", True)),
                **({"encrypted_status": row.get("encrypted_status"), "key_id": row.get("key_id")} if is_enc else {}),
            }
        )

    enriched_for_top.sort(key=lambda r: (-int(r["size"]), str(r.get("modified_at") or "")))
    by_month = sorted(months.values(), key=lambda x: x["month"], reverse=True)
    by_workflow = sorted(workflows.values(), key=lambda x: (-int(x["bytes"]), -int(x["count"])))
    by_subfolder = sorted(subfolders.values(), key=lambda x: (-int(x["bytes"]), -int(x["count"])))

    return {
        "connected": True,
        "account_id": resolved_account_id,
        "account_alias": account_alias,
        "owner_folder_id": owner_folder,
        "scanned_at": cached_at,
        "totals": totals,
        "by_month": by_month,
        "by_workflow": by_workflow,
        "by_subfolder": by_subfolder,
        "top_largest": enriched_for_top[:50],
    }


# ---------------------------------------------------------------------------
# Strategy Previews (4 output governance actions)
# ---------------------------------------------------------------------------


def build_outputs_preview(
    repo,
    owner_id: str,
    *,
    account_id: str | None,
    action: str,
    delete_mode: str,
    params: dict[str, Any],
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    store = _store_of(repo)
    raw_items, resolved_account_id, _, owner_folder_id, _ = _load_drive_outputs_for_account(
        repo, owner_id, account_id=account_id, refresh=False, drive=drive
    )
    from .drive_account_migration import assert_no_active_account_migration

    assert_no_active_account_migration(
        store, owner_id, account_id=resolved_account_id, operation="governance_cleanup"
    )
    favorites = native_outputs._load_favorites(store, owner_id)
    imgbed_map = native_outputs.load_native_output_imgbed_map(store, owner_id)
    attr_map = native_output_attribution.bind_and_resolve_attributions(
        repo, owner_id, raw_items, drive_account_id=resolved_account_id
    )

    candidates: list[dict[str, Any]] = []
    warnings: list[str] = []
    protected_skipped_count = 0
    extra_meta: dict[str, Any] = {}
    now = utcnow()

    if action == "outputs_unfavorited_by_age":
        raw_days = params.get("older_than_days", 30)
        try:
            older_than_days = int(raw_days)
        except (TypeError, ValueError) as exc:
            raise APIError("VALIDATION_ERROR", "older_than_days 必须为整数", 422) from exc
        if older_than_days < 0 or older_than_days > 3650:
            raise APIError("VALIDATION_ERROR", "older_than_days 范围无效", 422)
        media_type = str(params.get("media_type") or "all").strip()
        if media_type not in {"all", "image", "video"}:
            raise APIError("VALIDATION_ERROR", "media_type 无效", 422)
        wf_filter = str(params.get("workflow_key") or "").strip()
        sub_filter = str(params.get("subfolder") or "").strip()
        cutoff = now - timedelta(days=older_than_days) if older_than_days > 0 else None

        for row in raw_items:
            fid = str(row["id"])
            mime = str(row.get("mime") or "")
            if media_type == "image" and not mime.startswith("image/"):
                continue
            if media_type == "video" and not mime.startswith("video/"):
                continue
            if sub_filter and str(row.get("subfolder") or "") != sub_filter:
                continue
            attr = attr_map.get(fid) or {}
            if wf_filter == "__unassigned__":
                if attr.get("workflow_key"):
                    continue
            elif wf_filter and attr.get("workflow_key") != wf_filter:
                continue
            if fid in favorites:
                protected_skipped_count += 1
                continue
            if cutoff is not None:
                dt = _parse_iso_dt(row.get("modified_at") or row.get("created_at"))
                if dt is None or dt > cutoff:
                    continue
            size = max(0, int(row.get("size") or 0))
            candidates.append(
                {
                    "target_id": fid,
                    "drive_file_id": fid,
                    "label": str(row.get("path") or row.get("filename") or fid),
                    "bytes": size,
                    "quota_bytes": size,
                    "md5": row.get("md5"),
                    "version": 0,
                }
            )

    elif action in {"outputs_offload_imgbed", "outputs_offload_single"}:
        include_favorited = bool(params.get("include_favorited", False))
        allow_stripped = bool(params.get("allow_stripped", False))
        raw_days = params.get("older_than_days", 0)
        try:
            older_than_days = int(raw_days)
        except (TypeError, ValueError) as exc:
            raise APIError("VALIDATION_ERROR", "older_than_days 必须为整数", 422) from exc
        if older_than_days < 0 or older_than_days > 3650:
            raise APIError("VALIDATION_ERROR", "older_than_days 必须在 0 到 3650 之间", 422)
        cutoff = now - timedelta(days=older_than_days) if older_than_days > 0 else None

        target_single_id = str(params.get("file_id") or "").strip() if action == "outputs_offload_single" else ""
        if action == "outputs_offload_single" and not target_single_id:
            raise APIError("VALIDATION_ERROR", "缺少 file_id", 422)

        stripped_excluded_count = 0
        stripped_included_count = 0
        encrypted_excluded_count = 0

        for row in raw_items:
            fid = str(row["id"])
            if target_single_id and fid != target_single_id:
                continue
            if _is_encrypted_output_row(row):
                if target_single_id:
                    raise APIError(
                        "ENCRYPTED_OUTPUT_OFFLOAD_FORBIDDEN",
                        "客户端加密作品禁止 offload 到外部图床并释放 Drive 密文原件，以防明文外发与降级风险",
                        409,
                    )
                encrypted_excluded_count += 1
                protected_skipped_count += 1
                continue
            mime = str(row.get("mime") or "")
            if not mime.startswith("image/"):
                if target_single_id:
                    raise APIError("VALIDATION_ERROR", "仅支持对图片作品执行图床托管释放", 422)
                continue
            ib = imgbed_map.get(fid)
            if not isinstance(ib, dict) or not ib.get("url") or not ib.get("remote_id"):
                if target_single_id:
                    raise APIError("IMGBED_NOT_UPLOADED", "该作品尚未上传到外部图床，无法释放 Drive 原图", 409)
                continue
            if action == "outputs_offload_imgbed" and not include_favorited and fid in favorites:
                protected_skipped_count += 1
                continue
            if cutoff is not None:
                dt = _parse_iso_dt(row.get("modified_at") or row.get("created_at"))
                if dt is None or dt > cutoff:
                    continue
            mode = _imgbed_upload_mode(ib)
            if mode == "stripped" and not allow_stripped:
                stripped_excluded_count += 1
                if target_single_id:
                    raise APIError(
                        "STRIPPED_CONFIRMATION_REQUIRED",
                        "该图片以去元数据（stripped）模式上传到图床，拉回 Drive 时仅能恢复不含 ComfyUI 工作流元数据的副本；请勾选独立确认 allow_stripped=true 后重试",
                        409,
                    )
                continue
            if mode == "stripped":
                stripped_included_count += 1
            size = max(0, int(row.get("size") or 0))
            candidates.append(
                {
                    "target_id": fid,
                    "drive_file_id": fid,
                    "label": str(row.get("path") or row.get("filename") or fid),
                    "bytes": size,
                    "quota_bytes": size,
                    "md5": row.get("md5"),
                    "version": 0,
                    "upload_mode": mode,
                }
            )

        if target_single_id and not candidates:
            raise APIError("NOT_FOUND", "作品不存在或已不在 Google Drive 中", 404)

        extra_meta["stripped_excluded_count"] = stripped_excluded_count
        extra_meta["stripped_included_count"] = stripped_included_count
        extra_meta["encrypted_excluded_count"] = encrypted_excluded_count
        if encrypted_excluded_count > 0:
            warnings.append(
                f"已自动排除 {encrypted_excluded_count} 件客户端加密作品：加密作品禁止自动 offload 到外部图床。"
            )
        if stripped_excluded_count > 0:
            warnings.append(
                f"另有 {stripped_excluded_count} 张去元数据（stripped）上传的作品已默认排除；如需一并释放请单独勾选确认，且拉回时仅能恢复无工作流副本。"
            )
        if stripped_included_count > 0:
            warnings.append(
                f"本次包含 {stripped_included_count} 张去元数据（stripped）图床副本：释放 Drive 原图后，后续拉回 Google Drive 仅能恢复不含 ComfyUI 工作流元数据的副本。"
            )
        warnings.append("执行前将逐项实际下载并核验图床远端图片解码与一致性；远端不可用或校验失败的作品将自动跳过并保留 Drive 原图。")

    elif action == "outputs_by_selection":
        raw_ids = params.get("file_ids")
        if not isinstance(raw_ids, list) or not raw_ids:
            raise APIError("VALIDATION_ERROR", "请至少指定一个作品文件 ID", 422)
        by_id = {str(r["id"]): r for r in raw_items}
        fav_hit = 0
        for raw_fid in dict.fromkeys(str(i).strip() for i in raw_ids if str(i).strip()):
            row = by_id.get(raw_fid)
            if not row:
                protected_skipped_count += 1
                continue
            if raw_fid in favorites:
                fav_hit += 1
            size = max(0, int(row.get("size") or 0))
            candidates.append(
                {
                    "target_id": raw_fid,
                    "drive_file_id": raw_fid,
                    "label": str(row.get("path") or row.get("filename") or raw_fid),
                    "bytes": size,
                    "quota_bytes": size,
                    "md5": row.get("md5"),
                    "version": 0,
                }
            )
        if fav_hit > 0:
            warnings.append(f"注意：所选项目中包含 {fav_hit} 件已收藏作品，确认后将被一并清理！")

    if delete_mode == "trash":
        warnings.append("默认「移入回收站」暂不释放 Drive 配额，确认后可在「Studio 回收站」统一彻底清空。")
    else:
        warnings.append("已选择「永久删除」：将立即释放 Google Drive 配额且不可从回收站恢复。")

    return {
        "candidates": candidates,
        "warnings": warnings,
        "protected_skipped_count": protected_skipped_count,
        "owner_folder_id": owner_folder_id,
        "extra_meta": extra_meta,
    }


# ---------------------------------------------------------------------------
# Remote ImgBed Verification & Way-A Safe Offload Execution
# ---------------------------------------------------------------------------


def _verify_and_download_imgbed_copy(
    store,
    owner_id: str,
    *,
    imgbed_rec: dict[str, Any],
    original_item: dict[str, Any],
    upload_mode: str,
) -> tuple[bytes | None, dict[str, Any] | None, str | None]:
    """Actually download remote ImgBed copy and verify HTTP 200, Pillow decode, dimensions, and original hash/size.

    Returns (bytes, verify_meta, error_reason). On any verification failure returns (None, None, reason).
    """
    url = str(imgbed_rec.get("url") or "").strip()
    if not url:
        return None, None, "缺少图床远端链接，已保留 Drive 原图"

    try:
        with imgbed_routes._open_client(store, owner_id) as (client, cfg):
            allow_auth = imgbed_routes._sites_match(imgbed_rec.get("base_url"), cfg.get("base_url"))
            if not allow_auth and imgbed_rec.get("base_url") and cfg.get("base_url"):
                return None, None, "图床记录所属站点与当前配置不一致，已保留 Drive 原图"
            content, _ctype = client.download_file(
                url,
                max_bytes=settings.max_upload_bytes,
                allow_auth=allow_auth,
            )
    except (ImgBedError, APIError) as exc:
        msg = getattr(exc, "message", str(exc))
        return None, None, f"图床远端下载核验失败（{msg[:100]}），已保留 Drive 原图"
    except Exception as exc:
        return None, None, f"图床远端核验异常（{str(exc)[:100]}），已保留 Drive 原图"

    if not content:
        return None, None, "图床远端返回空文件，已保留 Drive 原图"

    try:
        with Image.open(io.BytesIO(content)) as im:
            im.verify()
        with Image.open(io.BytesIO(content)) as im:
            width, height = im.size
            detected_mime = Image.MIME.get(im.format)
    except Exception:
        return None, None, "图床远端文件无法解码为有效图片，已保留 Drive 原图"

    if not detected_mime or detected_mime not in ALLOWED_MEDIA_MIMES or not detected_mime.startswith("image/"):
        return None, None, f"图床远端图片格式不受支持（{detected_mime or 'unknown'}），已保留 Drive 原图"

    server_compress = bool(imgbed_rec.get("server_compress"))
    orig_w = original_item.get("width")
    orig_h = original_item.get("height")
    if not server_compress and orig_w and orig_h:
        if int(orig_w) != int(width) or int(orig_h) != int(height):
            return None, None, "图床远端图片尺寸与原作品不一致，已保留 Drive 原图"

    remote_md5 = hashlib.md5(content).hexdigest()
    remote_sha256 = hashlib.sha256(content).hexdigest()

    if upload_mode == "original" and not server_compress:
        orig_md5 = str(original_item.get("md5") or "").strip().lower()
        orig_size = int(original_item.get("size") or 0)
        if orig_md5 and remote_md5 != orig_md5:
            return None, None, "远端内容与原图哈希不一致，已保留 Drive 原图"
        if not orig_md5 and orig_size > 0 and len(content) != orig_size:
            return None, None, "远端内容与原图大小不一致，已保留 Drive 原图"

    verify_meta = {
        "verified_at": utc_isoformat(utcnow()),
        "verified_sha256": remote_sha256,
        "verified_md5": remote_md5,
        "verified_size": len(content),
        "verified_dimensions": [int(width), int(height)],
        "detected_mime": detected_mime,
    }
    return content, verify_meta, None


def execute_output_item(
    repo,
    owner_id: str,
    *,
    job_id: str,
    account_id: str | None,
    owner_folder_id: str | None,
    action: str,
    delete_mode: str,
    params: dict[str, Any],
    item_id: str,
    item_data: dict[str, Any],
    storage: DriveStorage,
) -> None:
    store = _store_of(repo)
    file_id = str(item_data.get("drive_file_id") or item_data.get("target_id") or "")
    remote_op = str(item_data.get("remote_op") or ("permanent_delete" if delete_mode == "permanent" else "trash"))

    if action in {"outputs_unfavorited_by_age", "outputs_by_selection"}:
        with asset_mutation_lock(owner_id, f"native:{file_id}"):
            if action == "outputs_unfavorited_by_age":
                if file_id in native_outputs._load_favorites(store, owner_id):
                    dsg._update_item_state(
                        store,
                        item_id,
                        state="skipped",
                        patch={"skip_reason": "作品在预演后被加入收藏，已保护跳过"},
                    )
                    return

            remote_state, remote_meta = dsg._probe_drive_file_state(storage, file_id, owner_folder_id=owner_folder_id)
            if remote_state == "uncertain":
                dsg._update_item_state(
                    store,
                    item_id,
                    state="uncertain_reconcile",
                    patch={"attempt_count": 1, "last_error": "执行前无法确认作品文件状态，待对账"},
                )
                return
            if remote_state != "active" or remote_meta is None:
                dsg._update_item_state(store, item_id, state="skipped", patch={"skip_reason": "作品文件已不在活跃目录中"})
                return
            if owner_folder_id:
                resolved_subdir = native_drive_subdir()
                under_owner, rel_path = dsg._verify_parent_chain_under_folder(storage, remote_meta, owner_folder_id)
                if not under_owner or not rel_path.startswith(f"{resolved_subdir}/output/"):
                    dsg._update_item_state(
                        store,
                        item_id,
                        state="skipped",
                        patch={"skip_reason": f"作品不在 {resolved_subdir}/output/ 目录内，已保护跳过"},
                    )
                    return

            dsg._update_item_state(store, item_id, state="in_progress", patch={"attempt_count": 1})
            outcome, msg = dsg._remote_delete_or_trash(
                storage, file_id, remote_op=remote_op, owner_folder_id=owner_folder_id
            )
            if outcome == "succeeded":
                native_outputs._mutate_favorites(store, owner_id, lambda favs: (favs.discard(file_id) or True) if file_id in favs else False)
                native_outputs.set_native_output_imgbed(store, owner_id, file_id, None)
                from . import native_workflow_prefs

                try:
                    native_workflow_prefs.clear_cover_asset(repo, owner_id, f"native:{file_id}")
                except Exception:
                    pass
                dsg._update_item_state(store, item_id, state="succeeded")
            elif outcome == "failed":
                dsg._update_item_state(store, item_id, state="failed", patch={"last_error": msg})
            else:
                dsg._update_item_state(store, item_id, state="uncertain_reconcile", patch={"last_error": msg})
        return

    # outputs_offload_imgbed / outputs_offload_single (Way A: drive_offloaded)
    allow_stripped = bool(params.get("allow_stripped", False))
    include_favorited = bool(params.get("include_favorited", False))

    with asset_mutation_lock(owner_id, f"native:{file_id}"):
        if action == "outputs_offload_imgbed" and not include_favorited:
            if file_id in native_outputs._load_favorites(store, owner_id):
                dsg._update_item_state(
                    store,
                    item_id,
                    state="skipped",
                    patch={"skip_reason": "作品在预演后被加入收藏，已保护跳过"},
                )
                return

        fresh_imgbed = native_outputs.get_native_output_imgbed(store, owner_id, file_id)
        if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("url") or not fresh_imgbed.get("remote_id"):
            dsg._update_item_state(
                store,
                item_id,
                state="skipped",
                patch={"skip_reason": "作品已取消图床绑定，已保留 Drive 原图"},
            )
            return

        upload_mode = _imgbed_upload_mode(fresh_imgbed)
        if upload_mode == "stripped" and not allow_stripped:
            dsg._update_item_state(
                store,
                item_id,
                state="skipped",
                patch={"skip_reason": "未勾选允许去元数据（stripped）释放，已保留 Drive 原图"},
            )
            return

        # Locate latest metadata from active Drive snapshot
        raw_items, _, account_alias, _, _ = _load_drive_outputs_for_account(
            repo, owner_id, account_id=account_id, refresh=False, drive=storage
        )
        orig_item = next((r for r in raw_items if str(r.get("id")) == file_id), None)
        if orig_item is None:
            dsg._update_item_state(
                store,
                item_id,
                state="skipped",
                patch={"skip_reason": "作品原图已不在 Drive 活跃目录中"},
            )
            return
        if _is_encrypted_output_row(orig_item):
            dsg._update_item_state(
                store,
                item_id,
                state="skipped",
                patch={"skip_reason": "客户端加密作品禁止自动 offload 到外部图床，已保留 Drive 密文原件"},
            )
            return

        # Mandatory real remote verification (download + Pillow verify + dims + original md5/size)
        remote_bytes, verify_meta, verify_err = _verify_and_download_imgbed_copy(
            store,
            owner_id,
            imgbed_rec=fresh_imgbed,
            original_item=orig_item,
            upload_mode=upload_mode,
        )
        if verify_err or remote_bytes is None or verify_meta is None:
            dsg._update_item_state(
                store,
                item_id,
                state="skipped",
                patch={"skip_reason": verify_err or "图床远端校验失败，已保留 Drive 原图", "remote_unverified": True},
            )
            return

        # Step 1: Atomically write 480px WebP pinned thumbnail (reusing verified remote bytes!)
        try:
            thumb_path = write_native_pinned_thumb_from_bytes(owner_id, file_id, remote_bytes)
        except Exception as exc:
            dsg._update_item_state(
                store,
                item_id,
                state="failed",
                patch={"last_error": f"写入固定缩略图失败：{str(exc)[:120]}"},
            )
            return

        # Step 2: Persist transitional native_offloaded_outputs(state="offloading") BEFORE touching Drive
        row_id = offloaded_row_id(owner_id, file_id)
        now = utcnow()
        src_created = _parse_iso_dt(orig_item.get("created_at") or orig_item.get("modified_at")) or now
        offload_payload = {
            "filename": orig_item.get("filename"),
            "subfolder": orig_item.get("subfolder") or "",
            "path": orig_item.get("path") or orig_item.get("filename"),
            "mime": orig_item.get("mime") or verify_meta["detected_mime"],
            "original_size": int(orig_item.get("size") or 0),
            "width": orig_item.get("width") or verify_meta["verified_dimensions"][0],
            "height": orig_item.get("height") or verify_meta["verified_dimensions"][1],
            "md5": orig_item.get("md5"),
            "created_at": orig_item.get("created_at"),
            "modified_at": orig_item.get("modified_at"),
            "account_alias": account_alias,
            "offloaded_at": utc_isoformat(now),
            "offload_delete_mode": delete_mode,
            "pinned_thumb_key": thumb_path.name,
            "imgbed": {
                **fresh_imgbed,
                "upload_mode": upload_mode,
                **verify_meta,
            },
            "offload_job_id": job_id,
        }
        with store.db_lock():
            with store.Session.begin() as session:
                store.begin_immediate(session)
                existing = session.get(NativeOffloadedOutputRow, row_id)
                if existing is None:
                    session.add(
                        NativeOffloadedOutputRow(
                            id=row_id,
                            owner_id=owner_id,
                            account_id=account_id,
                            file_id=file_id,
                            state="offloading",
                            source_created_at=src_created,
                            data=offload_payload,
                            version=0,
                            created_at=now,
                            updated_at=now,
                        )
                    )
                else:
                    existing.account_id = account_id
                    existing.state = "offloading"
                    existing.data = offload_payload
                    existing.version += 1
                    existing.updated_at = now

        dsg._update_item_state(store, item_id, state="in_progress", patch={"attempt_count": 1})

        # Step 3: Delete/trash original on Google Drive
        outcome, msg = dsg._remote_delete_or_trash(
            storage, file_id, remote_op=remote_op, owner_folder_id=owner_folder_id
        )
        if outcome == "succeeded":
            with store.db_lock():
                with store.Session.begin() as session:
                    store.begin_immediate(session)
                    rec = session.get(NativeOffloadedOutputRow, row_id)
                    if rec is not None:
                        rec.state = "offloaded"
                        rec.version += 1
                        rec.updated_at = utcnow()
            native_outputs.invalidate_native_outputs_cache(owner_id, store=store, account_id=account_id)
            dsg._update_item_state(store, item_id, state="succeeded")
        elif outcome == "failed":
            # Definite non-transport refusal (400/403): Drive file was untouched -> safe to clean up transitional row
            delete_offloaded_output_row(store, owner_id, file_id, remove_thumb=True)
            dsg._update_item_state(store, item_id, state="failed", patch={"last_error": msg})
        else:
            # Transport timeout / 5xx / ambiguous 404 -> NEVER delete native_offloaded_outputs!
            dsg._update_item_state(store, item_id, state="uncertain_reconcile", patch={"last_error": msg})


def reconcile_offloaded_output_item(
    repo,
    owner_id: str,
    *,
    item_id: str,
    file_id: str,
    removed: bool,
) -> None:
    store = _store_of(repo)
    row_id = offloaded_row_id(owner_id, file_id)
    if removed:
        rec_account_id: str | None = None
        with store.db_lock():
            with store.Session.begin() as session:
                store.begin_immediate(session)
                rec = session.get(NativeOffloadedOutputRow, row_id)
                if rec is not None:
                    rec_account_id = rec.account_id
                    rec.state = "offloaded"
                    rec.version += 1
                    rec.updated_at = utcnow()
        native_outputs.invalidate_native_outputs_cache(owner_id, store=store, account_id=rec_account_id)
        dsg._update_item_state(
            store, item_id, state="succeeded", patch={"reconcile_note": "已对账确认 Drive 原图已移除并进入图床托管态"}
        )
    else:
        delete_offloaded_output_row(store, owner_id, file_id, remove_thumb=True)
        dsg._update_item_state(
            store,
            item_id,
            state="failed",
            patch={"last_error": "对账确认 Drive 原图未被删除，已取消托管记录（可安全重试）", "reconcile_note": "remote_still_present"},
        )


# ---------------------------------------------------------------------------
# Idempotent Restore from ImgBed back to Google Drive + Old-ID Redirects
# ---------------------------------------------------------------------------


def _find_restored_file_by_token(
    storage: DriveStorage,
    parent_folder_id: str,
    restore_token: str,
) -> dict[str, Any] | None:
    q = (
        f"'{storage._q(parent_folder_id)}' in parents and trashed = false "
        f"and appProperties has {{ key='studio_restore_token' and value='{storage._q(restore_token)}' }}"
    )
    resp = dsg._drive_request_with_backoff(
        storage,
        "GET",
        storage.base_url + "/files",
        params={"q": q, "pageSize": "5", "fields": "files(id,name,mimeType,size,md5Checksum,modifiedTime,createdTime,appProperties)"},
    )
    if resp is None or resp.status_code != 200:
        return None
    files = (storage._json(resp).get("files") or [])
    return files[0] if files and isinstance(files[0], dict) else None


def _upload_image_multipart_with_app_properties(
    storage: DriveStorage,
    *,
    parent_folder_id: str,
    filename: str,
    mime: str,
    content: bytes,
    app_properties: dict[str, str],
) -> dict[str, Any]:
    boundary = f"studio_restore_{uuid.uuid4().hex}"
    meta = {
        "name": filename,
        "parents": [parent_folder_id],
        "mimeType": mime,
        "appProperties": app_properties,
    }
    body = (
        f"--{boundary}\r\n"
        "Content-Type: application/json; charset=UTF-8\r\n\r\n"
        f"{json.dumps(meta, ensure_ascii=False)}\r\n"
        f"--{boundary}\r\n"
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")

    resp = storage._request(
        "POST",
        storage.upload_url + "/files",
        params={"uploadType": "multipart", "fields": "id,name,mimeType,size,md5Checksum,modifiedTime,createdTime,appProperties"},
        content=body,
        headers={"Content-Type": f"multipart/related; boundary={boundary}"},
        retryable=False,
    )
    return storage._ensure_ok(resp, "作品拉回 Drive 上传")


def _ensure_output_subfolder(storage: DriveStorage, owner_id: str, subfolder: str) -> str:
    root_id = storage._folder("AI-Studio", "root")
    owner_fid = storage._folder(owner_id, root_id)
    nc_fid = storage._folder(native_drive_subdir(), owner_fid)
    out_fid = storage._folder("output", nc_fid)
    current = out_fid
    for seg in [s.strip() for s in str(subfolder or "").replace("\\", "/").split("/") if s.strip() and s.strip() not in {".", ".."}]:
        current = storage._folder(seg, current)
    return current


@contextmanager
def _reference_migration_locks(store, *, dispatch_timeout: float = 2.0):
    """Acquire in-process and cross-process locks in canonical deadlock-free order."""
    with (
        native_outputs._FAVORITES_LOCK,
        native_outputs._IMGBED_MAP_LOCK,
        native_output_attribution._LOCK,
    ):
        already_in_dispatch = bool(getattr(getattr(store, "_dispatch_state", None), "depth", 0))
        if already_in_dispatch or not hasattr(store, "dispatch_lock"):
            yield
            return
        deadline = time.monotonic() + max(0.0, float(dispatch_timeout))
        while True:
            with store.dispatch_lock() as acquired:
                if acquired:
                    yield
                    return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise APIError(
                    "SCHEDULER_BUSY",
                    "服务短暂繁忙，无法提交元数据迁移事务，请稍后重试",
                    503,
                    True,
                )
            time.sleep(min(0.02, remaining))


def _has_rich_attribution(rec: Any) -> bool:
    return isinstance(rec, dict) and bool(rec.get("workflow_key") or rec.get("origin"))


def _merge_workflow_pref_item(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge legacy workflow pref fields into an already-present target entry without clobbering newer edits."""
    merged = dict(existing)
    for field, val in incoming.items():
        if field == "presets":
            cur_presets = list(merged.get("presets") or []) if isinstance(merged.get("presets"), list) else []
            seen_ids = {p.get("id") for p in cur_presets if isinstance(p, dict) and p.get("id")}
            for preset in val if isinstance(val, list) else []:
                if isinstance(preset, dict) and preset.get("id") and preset["id"] not in seen_ids:
                    cur_presets.append(dict(preset))
                    seen_ids.add(preset["id"])
            merged["presets"] = cur_presets
        elif field == "form_fields":
            if not merged.get("form_fields") and isinstance(val, list) and val:
                merged["form_fields"] = list(val)
        elif merged.get(field) in (None, False, "", []):
            if val not in (None, False, "", []):
                merged[field] = val
    return merged


def _pick_source_record(mapping: dict[str, Any], old_file_id: str, extra_source_ids: list[str]) -> tuple[Any, bool]:
    """Pop all superseded IDs from ``mapping`` and return ``(best_record, popped_any)``."""
    found = False
    chosen: Any = None
    if old_file_id in mapping:
        chosen = mapping.pop(old_file_id)
        found = True
    for sid in extra_source_ids:
        if sid in mapping:
            cand = mapping.pop(sid)
            if not found:
                chosen = cand
                found = True
            elif not _has_rich_attribution(chosen) and _has_rich_attribution(cand):
                chosen = cand
    return chosen, found


def migrate_output_references_atomic(
    store_or_repo,
    owner_id: str,
    *,
    old_file_id: str | None = None,
    new_file_id: str | None = None,
    category: str = "output",
    drive_account_id: str | None = None,
    native_subdir: str | None = None,
    delete_offloaded_row_id: str | None = None,
    create_redirect: bool | None = None,
    redirect_metadata: dict[str, Any] | None = None,
    workflow_migration: dict[str, Any] | None = None,
    workspace_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically migrate output/workflow references in one DB transaction without requiring offloaded rows.

    Shared by ImgBed Drive restore and Drive client-side encryption migration (encrypt / rekey / decrypt).
    Handles:
    - Favorites (`native-output-favorites:*`, dict and legacy list shapes)
    - ImgBed mappings (`native-output-imgbed:*`)
    - Output attributions (`native-output-attribution:*` `by_file_id` + legacy `items`, plus workflow_key rewrites)
    - Workflow covers (`cover_asset_id` and `presets[*].cover_asset_id` across `native-workflow-prefs-*`)
    - `native_output_redirects` insertion and full redirect chain compression (with self-loop / cycle removal)
    - Workflow preferences, canvas↔API bindings (`bound_api_path`), local warmup API cache (`file_id` & path),
      and captured canvas API cache updates
    - Optional atomic `drive_workspace_entries` upsert/move
    - Optional `native_offloaded_outputs` deletion (only when ``delete_offloaded_row_id`` is explicitly passed)

    Idempotent and re-entrant: repeated calls with the same arguments produce zero duplicate rows and
    avoid unnecessary version bumps.
    """
    owner = str(owner_id or "").strip()
    if not owner:
        raise ValueError("owner_id must be a non-empty string")
    store = _store_of(store_or_repo)

    old_fid = str(old_file_id).strip() if old_file_id is not None and str(old_file_id).strip() else None
    new_fid = str(new_file_id).strip() if new_file_id is not None and str(new_file_id).strip() else None
    if (old_fid is None) != (new_fid is None):
        raise ValueError("old_file_id and new_file_id must both be provided when migrating a file ID")
    id_changed = bool(old_fid and new_fid and old_fid != new_fid)

    norm_category = str(category or "output").strip().lower() or "output"
    should_redirect = (norm_category == "output") if create_redirect is None else bool(create_redirect)
    scoped_account = str(drive_account_id).strip() if isinstance(drive_account_id, str) and drive_account_id.strip() else None
    extra_redir_meta = (
        {str(k): v for k, v in redirect_metadata.items() if str(k) not in {"old_file_id", "new_file_id"}}
        if isinstance(redirect_metadata, dict)
        else {}
    )

    # Validate workflow_migration and workspace_entry BEFORE entering the DB transaction.
    from . import native_workflow_prefs

    wf_spec: dict[str, Any] | None = None
    if workflow_migration is not None:
        if not isinstance(workflow_migration, dict):
            raise ValueError("workflow_migration must be a dict")
        raw_src = str(workflow_migration.get("source") or norm_category).strip().lower()
        if raw_src in {"comfy", "workflow", "archived"}:
            pref_source = "comfy"
        elif raw_src == "warmup":
            pref_source = "warmup"
        else:
            raise ValueError(f"Unsupported workflow_migration source: {raw_src!r}")

        raw_old_path = workflow_migration.get("old_path")
        raw_new_path = workflow_migration.get("new_path")
        old_wf_path: str | None = None
        new_wf_path: str | None = None
        if raw_old_path is not None and str(raw_old_path).strip():
            _, old_wf_path = native_workflow_prefs.validate_workflow_ref(pref_source, str(raw_old_path))
        if raw_new_path is not None and str(raw_new_path).strip():
            _, new_wf_path = native_workflow_prefs.validate_workflow_ref(pref_source, str(raw_new_path))
        if old_wf_path is None and new_wf_path is not None:
            old_wf_path = new_wf_path
        elif new_wf_path is None and old_wf_path is not None:
            new_wf_path = old_wf_path

        has_bound_api_update = "bound_api_path" in workflow_migration
        explicit_bound_api_path: str | None = None
        if has_bound_api_update:
            if pref_source != "comfy":
                raise ValueError("bound_api_path update is only valid for comfy/workflow/archived sources")
            raw_bpath = workflow_migration.get("bound_api_path")
            if raw_bpath is not None and str(raw_bpath).strip():
                _, explicit_bound_api_path = native_workflow_prefs.validate_workflow_ref("warmup", str(raw_bpath))

        wf_spec = {
            "pref_source": pref_source,
            "old_path": old_wf_path,
            "new_path": new_wf_path,
            "path_changed": bool(old_wf_path and new_wf_path and old_wf_path != new_wf_path),
            "old_key": native_workflow_prefs.workflow_key(pref_source, old_wf_path) if old_wf_path else None,
            "new_key": native_workflow_prefs.workflow_key(pref_source, new_wf_path) if new_wf_path else None,
            "has_bound_api_update": has_bound_api_update,
            "bound_api_path": explicit_bound_api_path,
            "bound_api_canvas_mtime": native_workflow_prefs._clean_optional_timestamp(
                workflow_migration.get("bound_api_canvas_mtime")
            ),
            "bound_api_canvas_digest": native_workflow_prefs._clean_optional_digest(
                workflow_migration.get("bound_api_canvas_digest")
            ),
            "bound_api_updated_at": native_workflow_prefs._clean_optional_timestamp(
                workflow_migration.get("bound_api_updated_at")
            ),
            "modified_at": native_workflow_prefs._clean_optional_timestamp(workflow_migration.get("modified_at")),
            "size_bytes": (
                int(workflow_migration["size_bytes"])
                if isinstance(workflow_migration.get("size_bytes"), int)
                and not isinstance(workflow_migration.get("size_bytes"), bool)
                and int(workflow_migration["size_bytes"]) >= 0
                else None
            ),
            "invalidate_api_cache": bool(workflow_migration.get("invalidate_api_cache")),
        }

    ws_spec: dict[str, Any] | None = None
    if workspace_entry is not None:
        if not isinstance(workspace_entry, dict):
            raise ValueError("workspace_entry must be a dict")
        ws_cat = str(workspace_entry.get("category") or norm_category).strip().lower()
        ws_rel = str(workspace_entry.get("relpath") or "").strip()
        if not ws_cat or not ws_rel:
            raise ValueError("workspace_entry requires non-empty category and relpath")
        ws_acct = str(workspace_entry.get("account_id") or scoped_account or "").strip()
        if not ws_acct:
            raise ValueError("workspace_entry requires drive_account_id or workspace_entry.account_id")
        ws_subdir = str(workspace_entry.get("subdir") or native_subdir or native_drive_subdir()).strip()
        ws_old_rel = str(workspace_entry.get("old_relpath") or "").strip() or None
        ws_fid = str(workspace_entry.get("file_id") or new_fid or "").strip() or None
        ws_encrypted = bool(workspace_entry.get("encrypted", False))
        ws_sup_fid = (
            str(workspace_entry["supersedes_file_id"]).strip()
            if workspace_entry.get("supersedes_file_id")
            else None
        )
        ws_sup_ver = (
            str(workspace_entry["supersedes_version"]).strip()
            if workspace_entry.get("supersedes_version")
            else None
        )
        ws_state = str(workspace_entry.get("state") or "active").strip() or "active"
        ws_meta = (
            dict(workspace_entry["meta_json"])
            if isinstance(workspace_entry.get("meta_json"), dict)
            else {"encryption_status": "ok" if ws_encrypted else "plaintext"}
        )
        ws_spec = {
            "account_id": ws_acct,
            "subdir": ws_subdir,
            "category": ws_cat,
            "relpath": ws_rel,
            "old_relpath": ws_old_rel,
            "file_id": ws_fid,
            "remote_version": (
                str(workspace_entry["remote_version"]) if workspace_entry.get("remote_version") is not None else None
            ),
            "remote_md5": (
                str(workspace_entry["remote_md5"]) if workspace_entry.get("remote_md5") is not None else None
            ),
            "plain_size": (
                int(workspace_entry["plain_size"]) if workspace_entry.get("plain_size") is not None else None
            ),
            "plain_sha256": (
                str(workspace_entry["plain_sha256"]) if workspace_entry.get("plain_sha256") is not None else None
            ),
            "encrypted": ws_encrypted,
            "key_id": str(workspace_entry["key_id"]) if workspace_entry.get("key_id") is not None else None,
            "supersedes_file_id": ws_sup_fid,
            "supersedes_version": ws_sup_ver,
            "state": ws_state,
            "conflict_json": (
                dict(workspace_entry["conflict_json"])
                if isinstance(workspace_entry.get("conflict_json"), dict)
                else None
            ),
            "deleted_at": workspace_entry.get("deleted_at"),
            "meta_json": ws_meta,
        }

    now = utcnow()
    now_ts = round(time.time(), 3)
    fav_key = native_outputs._favorites_key(owner)
    imgbed_key = native_outputs._imgbed_map_key(owner)
    target_prefs_key = (
        native_workflow_prefs.prefs_settings_key(owner, scoped_account) if scoped_account is not None else None
    )
    target_api_cache_key = (
        native_workflow_prefs.api_cache_key(owner, scoped_account) if scoped_account is not None else None
    )
    target_captured_key = (
        native_workflow_prefs.captured_api_cache_key(owner, scoped_account) if scoped_account is not None else None
    )

    summary: dict[str, Any] = {
        "old_file_id": old_fid,
        "new_file_id": new_fid,
        "category": norm_category,
        "changed": False,
        "favorites_migrated": False,
        "imgbed_migrated": False,
        "attribution_migrated": False,
        "workflow_covers_updated": 0,
        "workflow_prefs_updated": 0,
        "workflow_bindings_updated": 0,
        "workflow_api_cache_updated": 0,
        "captured_canvas_api_updated": 0,
        "redirect_created": False,
        "redirect_updated": False,
        "redirects_compressed": 0,
        "redirects_deleted_cycle": 0,
        "offloaded_deleted": False,
        "workspace_entry_updated": False,
    }

    with _reference_migration_locks(store):
        with store.db_lock():
            with store.Session.begin() as session:
                store.begin_immediate(session)

                # 1. Redirect insertion + full incoming redirect chain compression (prevents multi-hop & cycles)
                incoming_old_ids: list[str] = []
                if id_changed and should_redirect:
                    assert old_fid is not None and new_fid is not None
                    incoming_rows: list[NativeOutputRedirectRow] = []
                    seen_old_ids: set[str] = {old_fid}
                    frontier: set[str] = {old_fid}
                    for _ in range(32):
                        if not frontier:
                            break
                        batch = session.scalars(
                            select(NativeOutputRedirectRow).where(
                                NativeOutputRedirectRow.owner_id == owner,
                                NativeOutputRedirectRow.new_file_id.in_(sorted(frontier)),
                            )
                        ).all()
                        next_frontier: set[str] = set()
                        for r in batch:
                            if r.old_file_id not in seen_old_ids:
                                seen_old_ids.add(r.old_file_id)
                                incoming_rows.append(r)
                                next_frontier.add(r.old_file_id)
                        frontier = next_frontier

                    # Ensure new_fid never has an outgoing redirect (prevents self-loops / cycles).
                    stale_self = session.scalar(
                        select(NativeOutputRedirectRow).where(
                            NativeOutputRedirectRow.owner_id == owner,
                            NativeOutputRedirectRow.old_file_id == new_fid,
                        )
                    )
                    deleted_ids: set[str] = set()
                    if stale_self is not None:
                        deleted_ids.add(stale_self.id)
                        session.delete(stale_self)
                        summary["redirects_deleted_cycle"] += 1
                        summary["changed"] = True

                    for r in incoming_rows:
                        if r.old_file_id == new_fid:
                            if r.id not in deleted_ids:
                                deleted_ids.add(r.id)
                                session.delete(r)
                                summary["redirects_deleted_cycle"] += 1
                                summary["changed"] = True
                            continue
                        incoming_old_ids.append(r.old_file_id)
                        if r.new_file_id != new_fid or r.state != "active":
                            r.new_file_id = new_fid
                            r.state = "active"
                            r.data = {
                                **(r.data if isinstance(r.data, dict) else {}),
                                "old_file_id": r.old_file_id,
                                "new_file_id": new_fid,
                                "compressed_via": old_fid,
                                **extra_redir_meta,
                            }
                            r.version += 1
                            r.updated_at = now
                            summary["redirects_compressed"] += 1
                            summary["changed"] = True

                    existing_redir = session.scalar(
                        select(NativeOutputRedirectRow).where(
                            NativeOutputRedirectRow.owner_id == owner,
                            NativeOutputRedirectRow.old_file_id == old_fid,
                        )
                    )
                    if existing_redir is None:
                        session.add(
                            NativeOutputRedirectRow(
                                id=redirect_row_id(owner, old_fid),
                                owner_id=owner,
                                old_file_id=old_fid,
                                new_file_id=new_fid,
                                state="active",
                                data={
                                    "old_file_id": old_fid,
                                    "new_file_id": new_fid,
                                    **extra_redir_meta,
                                },
                                version=0,
                                created_at=now,
                                updated_at=now,
                            )
                        )
                        summary["redirect_created"] = True
                        summary["changed"] = True
                    elif existing_redir.new_file_id != new_fid or existing_redir.state != "active":
                        existing_redir.new_file_id = new_fid
                        existing_redir.state = "active"
                        existing_redir.data = {
                            **(existing_redir.data if isinstance(existing_redir.data, dict) else {}),
                            "old_file_id": old_fid,
                            "new_file_id": new_fid,
                            **extra_redir_meta,
                        }
                        existing_redir.version += 1
                        existing_redir.updated_at = now
                        summary["redirect_updated"] = True
                        summary["changed"] = True

                extra_source_ids = sorted(set(incoming_old_ids))
                all_source_ids = ({old_fid} | set(extra_source_ids)) if (id_changed and old_fid) else set()
                old_cover_refs = {f"native:{sid}" for sid in all_source_ids}
                new_cover_ref = f"native:{new_fid}" if new_fid else None

                # 2. Favorites (supports dict and legacy list formats)
                if id_changed and old_fid and new_fid:
                    fav_row = session.scalar(
                        select(SettingRow).where(SettingRow.id == fav_key, SettingRow.owner_id == owner)
                    )
                    if fav_row is not None and isinstance(fav_row.data, dict):
                        raw_ids = fav_row.data.get("ids")
                        if isinstance(raw_ids, dict):
                            if any(sid in raw_ids for sid in all_source_ids):
                                next_ids = dict(raw_ids)
                                was_fav = False
                                for sid in all_source_ids:
                                    if sid in next_ids:
                                        if next_ids.pop(sid, False):
                                            was_fav = True
                                if was_fav:
                                    next_ids[new_fid] = True
                                if next_ids != raw_ids:
                                    fav_row.data = {**fav_row.data, "ids": next_ids}
                                    fav_row.version += 1
                                    fav_row.updated_at = now
                                    summary["favorites_migrated"] = True
                                    summary["changed"] = True
                        elif isinstance(raw_ids, list):
                            if any(sid in raw_ids for sid in all_source_ids):
                                next_set = {str(x) for x in raw_ids if isinstance(x, str)}
                                for sid in all_source_ids:
                                    next_set.discard(sid)
                                next_set.add(new_fid)
                                fav_row.data = {
                                    **fav_row.data,
                                    "ids": {fid: True for fid in sorted(next_set)},
                                }
                                fav_row.version += 1
                                fav_row.updated_at = now
                                summary["favorites_migrated"] = True
                                summary["changed"] = True

                    # 3. ImgBed mapping
                    ib_row = session.scalar(
                        select(SettingRow).where(SettingRow.id == imgbed_key, SettingRow.owner_id == owner)
                    )
                    if ib_row is not None and isinstance(ib_row.data, dict):
                        items = ib_row.data.get("items")
                        if isinstance(items, dict) and any(sid in items for sid in all_source_ids):
                            next_items = dict(items)
                            chosen_rec, popped_any = _pick_source_record(next_items, old_fid, extra_source_ids)
                            if popped_any:
                                if new_fid not in next_items and chosen_rec is not None:
                                    next_items[new_fid] = chosen_rec
                                if next_items != items:
                                    ib_row.data = {**ib_row.data, "items": next_items}
                                    ib_row.version += 1
                                    ib_row.updated_at = now
                                    summary["imgbed_migrated"] = True
                                    summary["changed"] = True

                # 4. Settings scan: attributions, pending prompts, workflow prefs/covers/bindings, API caches
                owner_settings = session.scalars(select(SettingRow).where(SettingRow.owner_id == owner)).all()
                matched_target_prefs_row = False
                for srow in owner_settings:
                    sid = str(srow.id or "")
                    sdata = srow.data if isinstance(srow.data, dict) else {}

                    if sid.startswith("native-output-attribution"):
                        next_sdata = dict(sdata)
                        attr_changed = False

                        # Primary storage: by_file_id
                        if id_changed and old_fid and new_fid:
                            by_fid = next_sdata.get("by_file_id")
                            if isinstance(by_fid, dict) and any(sid_k in by_fid for sid_k in all_source_ids):
                                next_by_fid = dict(by_fid)
                                chosen_attr, popped_any = _pick_source_record(next_by_fid, old_fid, extra_source_ids)
                                if popped_any:
                                    existing_target = next_by_fid.get(new_fid)
                                    if new_fid not in next_by_fid or (
                                        not _has_rich_attribution(existing_target)
                                        and _has_rich_attribution(chosen_attr)
                                    ):
                                        next_by_fid[new_fid] = chosen_attr
                                    if next_by_fid != by_fid:
                                        next_sdata["by_file_id"] = next_by_fid
                                        attr_changed = True
                                        summary["attribution_migrated"] = True

                            # Backward-compat legacy "items" dict if present
                            legacy_items = next_sdata.get("items")
                            if isinstance(legacy_items, dict) and any(sid_k in legacy_items for sid_k in all_source_ids):
                                next_legacy = dict(legacy_items)
                                chosen_leg, popped_leg = _pick_source_record(next_legacy, old_fid, extra_source_ids)
                                if popped_leg:
                                    if new_fid not in next_legacy and chosen_leg is not None:
                                        next_legacy[new_fid] = chosen_leg
                                    if next_legacy != legacy_items:
                                        next_sdata["items"] = next_legacy
                                        attr_changed = True
                                        summary["attribution_migrated"] = True

                        # Rewrite workflow_key across attribution buckets when a workflow path changed
                        if wf_spec and wf_spec["path_changed"] and wf_spec["old_key"] and wf_spec["new_key"]:
                            old_wk = wf_spec["old_key"]
                            new_wk = wf_spec["new_key"]
                            for bucket_name in ("by_file_id", "by_relpath", "by_lease_relhash"):
                                bucket = next_sdata.get(bucket_name)
                                if not isinstance(bucket, dict):
                                    continue
                                bucket_changed = False
                                next_bucket = dict(bucket)
                                for bk, bval in bucket.items():
                                    if not isinstance(bval, dict) or bval.get("workflow_key") != old_wk:
                                        continue
                                    rec_acc = bval.get("drive_account_id")
                                    if scoped_account and rec_acc and str(rec_acc) != scoped_account:
                                        continue
                                    next_bucket[bk] = {**bval, "workflow_key": new_wk}
                                    bucket_changed = True
                                if bucket_changed:
                                    next_sdata[bucket_name] = next_bucket
                                    attr_changed = True
                                    summary["attribution_migrated"] = True

                        if attr_changed:
                            next_sdata["updated_at"] = now_ts
                            srow.data = next_sdata
                            srow.version += 1
                            srow.updated_at = now
                            summary["changed"] = True

                    elif sid.startswith("native-output-pending-prompts"):
                        if wf_spec and wf_spec["path_changed"] and wf_spec["old_key"] and wf_spec["new_key"]:
                            prompts = sdata.get("prompts")
                            if isinstance(prompts, dict):
                                p_changed = False
                                next_prompts = dict(prompts)
                                for pid, pval in prompts.items():
                                    if not isinstance(pval, dict) or pval.get("workflow_key") != wf_spec["old_key"]:
                                        continue
                                    rec_acc = pval.get("drive_account_id")
                                    if scoped_account and rec_acc and str(rec_acc) != scoped_account:
                                        continue
                                    next_prompts[pid] = {**pval, "workflow_key": wf_spec["new_key"]}
                                    p_changed = True
                                if p_changed:
                                    srow.data = {**sdata, "prompts": next_prompts, "updated_at": now_ts}
                                    srow.version += 1
                                    srow.updated_at = now
                                    summary["attribution_migrated"] = True
                                    summary["changed"] = True

                    elif sid.startswith("native-workflow-prefs-"):
                        items = sdata.get("items") if isinstance(sdata.get("items"), dict) else {}
                        row_changed = False
                        next_items: dict[str, Any] = {}

                        # 4a. Output cover references across all of owner's workflow prefs
                        for k, val in items.items():
                            if isinstance(val, dict):
                                vcopy = dict(val)
                                if old_cover_refs and new_cover_ref:
                                    if vcopy.get("cover_asset_id") in old_cover_refs:
                                        vcopy["cover_asset_id"] = new_cover_ref
                                        summary["workflow_covers_updated"] += 1
                                        row_changed = True
                                    if isinstance(vcopy.get("presets"), list):
                                        new_presets = []
                                        for p in vcopy["presets"]:
                                            if isinstance(p, dict) and p.get("cover_asset_id") in old_cover_refs:
                                                new_presets.append({**p, "cover_asset_id": new_cover_ref})
                                                summary["workflow_covers_updated"] += 1
                                                row_changed = True
                                            else:
                                                new_presets.append(p)
                                        vcopy["presets"] = new_presets
                                next_items[k] = vcopy
                            else:
                                next_items[k] = val

                        # 4b. Scoped workflow pref key rename & API binding updates
                        is_target_prefs = (target_prefs_key is None) or (sid == target_prefs_key)
                        if is_target_prefs and wf_spec is not None:
                            matched_target_prefs_row = True
                            if wf_spec["path_changed"] and wf_spec["old_key"] and wf_spec["new_key"]:
                                old_wk = wf_spec["old_key"]
                                new_wk = wf_spec["new_key"]
                                if old_wk in next_items:
                                    moved = next_items.pop(old_wk)
                                    if new_wk in next_items and isinstance(next_items[new_wk], dict) and isinstance(moved, dict):
                                        next_items[new_wk] = _merge_workflow_pref_item(next_items[new_wk], moved)
                                    else:
                                        next_items[new_wk] = moved
                                    summary["workflow_prefs_updated"] += 1
                                    row_changed = True
                                if wf_spec["pref_source"] == "warmup":
                                    for k, val in list(next_items.items()):
                                        if (
                                            k.startswith("comfy:")
                                            and isinstance(val, dict)
                                            and val.get("bound_api_path") == wf_spec["old_path"]
                                        ):
                                            next_items[k] = {**val, "bound_api_path": wf_spec["new_path"]}
                                            summary["workflow_bindings_updated"] += 1
                                            row_changed = True

                            if wf_spec["has_bound_api_update"] and wf_spec["new_key"]:
                                target_wk = wf_spec["new_key"]
                                existing_item = next_items.get(target_wk)
                                cur = dict(existing_item) if isinstance(existing_item, dict) else native_workflow_prefs._empty_item()
                                before_item = dict(cur)
                                bpath = wf_spec["bound_api_path"]
                                if bpath:
                                    cur["bound_api_path"] = bpath
                                    if wf_spec["bound_api_canvas_mtime"] is not None:
                                        cur["bound_api_canvas_mtime"] = wf_spec["bound_api_canvas_mtime"]
                                    if wf_spec["bound_api_canvas_digest"] is not None:
                                        cur["bound_api_canvas_digest"] = wf_spec["bound_api_canvas_digest"]
                                    if wf_spec["bound_api_updated_at"] is not None:
                                        cur["bound_api_updated_at"] = wf_spec["bound_api_updated_at"]
                                    elif cur.get("bound_api_updated_at") is None:
                                        cur["bound_api_updated_at"] = now_ts
                                    if existing_item is None or cur != before_item:
                                        next_items[target_wk] = cur
                                        summary["workflow_bindings_updated"] += 1
                                        row_changed = True
                                else:
                                    if cur.get("bound_api_path") is not None:
                                        cur["bound_api_path"] = None
                                        cur["bound_api_canvas_mtime"] = None
                                        cur["bound_api_canvas_digest"] = None
                                        cur["bound_api_updated_at"] = None
                                        if native_workflow_prefs._is_default_item(cur):
                                            next_items.pop(target_wk, None)
                                        else:
                                            next_items[target_wk] = cur
                                        summary["workflow_bindings_updated"] += 1
                                        row_changed = True

                        if row_changed:
                            srow.data = {**sdata, "items": next_items, "updated_at": now_ts}
                            srow.version += 1
                            srow.updated_at = now
                            summary["changed"] = True

                    elif sid.startswith("native-workflow-api-cache-"):
                        is_target_cache = (target_api_cache_key is None) or (sid == target_api_cache_key)
                        is_warmup_op = (norm_category == "warmup") or (
                            wf_spec is not None and wf_spec["pref_source"] == "warmup"
                        )
                        if not is_target_cache or not is_warmup_op:
                            continue
                        items = sdata.get("items")
                        if not isinstance(items, dict):
                            continue
                        next_items = dict(items)
                        cache_changed = False

                        if wf_spec and wf_spec["path_changed"] and wf_spec["old_path"] and wf_spec["new_path"]:
                            old_p = wf_spec["old_path"]
                            new_p = wf_spec["new_path"]
                            if old_p in next_items:
                                moved_doc = next_items.pop(old_p)
                                if isinstance(moved_doc, dict) and new_p not in next_items:
                                    next_items[new_p] = {**moved_doc, "path": new_p}
                                cache_changed = True
                                summary["workflow_api_cache_updated"] += 1

                        if wf_spec and wf_spec["invalidate_api_cache"] and wf_spec["new_path"]:
                            if wf_spec["new_path"] in next_items:
                                next_items.pop(wf_spec["new_path"], None)
                                cache_changed = True
                                summary["workflow_api_cache_updated"] += 1
                        else:
                            for k, val in list(next_items.items()):
                                if not isinstance(val, dict):
                                    continue
                                matches_fid = bool(id_changed and val.get("file_id") in all_source_ids)
                                matches_path = bool(wf_spec and wf_spec["new_path"] and k == wf_spec["new_path"])
                                if not (matches_fid or matches_path):
                                    continue
                                updated_entry = dict(val)
                                entry_changed = False
                                if new_fid and updated_entry.get("file_id") != new_fid:
                                    updated_entry["file_id"] = new_fid
                                    entry_changed = True
                                if wf_spec and wf_spec["modified_at"] is not None and updated_entry.get("modified_at") != wf_spec["modified_at"]:
                                    updated_entry["modified_at"] = wf_spec["modified_at"]
                                    entry_changed = True
                                if wf_spec and wf_spec["size_bytes"] is not None and updated_entry.get("size_bytes") != wf_spec["size_bytes"]:
                                    updated_entry["size_bytes"] = wf_spec["size_bytes"]
                                    entry_changed = True
                                if entry_changed:
                                    updated_entry["updated_at"] = now_ts
                                    next_items[k] = updated_entry
                                    cache_changed = True
                                    summary["workflow_api_cache_updated"] += 1

                        if cache_changed:
                            srow.data = {**sdata, "items": next_items, "updated_at": now_ts}
                            srow.version += 1
                            srow.updated_at = now
                            summary["changed"] = True

                    elif sid.startswith("native-captured-canvas-api-"):
                        is_target_cap = (target_captured_key is None) or (sid == target_captured_key)
                        if (
                            is_target_cap
                            and wf_spec is not None
                            and wf_spec["pref_source"] == "comfy"
                            and wf_spec["path_changed"]
                            and wf_spec["old_path"]
                            and wf_spec["new_path"]
                        ):
                            items = sdata.get("items")
                            if isinstance(items, dict) and wf_spec["old_path"] in items:
                                next_items = dict(items)
                                moved_cap = next_items.pop(wf_spec["old_path"])
                                if isinstance(moved_cap, dict) and wf_spec["new_path"] not in next_items:
                                    next_items[wf_spec["new_path"]] = {**moved_cap, "canvas_path": wf_spec["new_path"]}
                                srow.data = {**sdata, "items": next_items, "updated_at": now_ts}
                                srow.version += 1
                                srow.updated_at = now
                                summary["captured_canvas_api_updated"] += 1
                                summary["changed"] = True

                # Create prefs row if an explicit non-null bound_api_path was requested and no prefs row existed yet
                if (
                    not matched_target_prefs_row
                    and wf_spec is not None
                    and wf_spec["has_bound_api_update"]
                    and wf_spec["bound_api_path"]
                    and wf_spec["new_key"]
                ):
                    new_prefs_id = target_prefs_key or native_workflow_prefs.prefs_settings_key(owner, scoped_account)
                    cur = native_workflow_prefs._empty_item()
                    cur["bound_api_path"] = wf_spec["bound_api_path"]
                    cur["bound_api_canvas_mtime"] = wf_spec["bound_api_canvas_mtime"]
                    cur["bound_api_canvas_digest"] = wf_spec["bound_api_canvas_digest"]
                    cur["bound_api_updated_at"] = wf_spec["bound_api_updated_at"] or now_ts
                    prefs_doc = {
                        "schema": native_workflow_prefs.SCHEMA_VERSION,
                        "drive_account_id": scoped_account,
                        "categories": [],
                        "items": {wf_spec["new_key"]: cur},
                        "updated_at": now_ts,
                    }
                    session.add(
                        SettingRow(
                            id=new_prefs_id,
                            owner_id=owner,
                            data=prefs_doc,
                            version=0,
                            created_at=now,
                            updated_at=now,
                        )
                    )
                    summary["workflow_bindings_updated"] += 1
                    summary["changed"] = True

                # 5. Optional atomic DriveWorkspaceEntryRow upsert / path move
                if ws_spec is not None:
                    ws_row = session.scalar(
                        select(DriveWorkspaceEntryRow).where(
                            DriveWorkspaceEntryRow.owner_id == owner,
                            DriveWorkspaceEntryRow.account_id == ws_spec["account_id"],
                            DriveWorkspaceEntryRow.subdir == ws_spec["subdir"],
                            DriveWorkspaceEntryRow.category == ws_spec["category"],
                            DriveWorkspaceEntryRow.relpath == ws_spec["relpath"],
                        )
                    )
                    ws_moved = False
                    if ws_spec["old_relpath"] and ws_spec["old_relpath"] != ws_spec["relpath"]:
                        old_ws_row = session.scalar(
                            select(DriveWorkspaceEntryRow).where(
                                DriveWorkspaceEntryRow.owner_id == owner,
                                DriveWorkspaceEntryRow.account_id == ws_spec["account_id"],
                                DriveWorkspaceEntryRow.subdir == ws_spec["subdir"],
                                DriveWorkspaceEntryRow.category == ws_spec["category"],
                                DriveWorkspaceEntryRow.relpath == ws_spec["old_relpath"],
                            )
                        )
                        if old_ws_row is not None:
                            if ws_row is None:
                                old_ws_row.relpath = ws_spec["relpath"]
                                ws_row = old_ws_row
                                ws_moved = True
                            else:
                                session.delete(old_ws_row)
                                summary["workspace_entry_updated"] = True
                                summary["changed"] = True

                    if ws_row is None:
                        session.add(
                            DriveWorkspaceEntryRow(
                                id=uuid.uuid4().hex,
                                owner_id=owner,
                                account_id=ws_spec["account_id"],
                                subdir=ws_spec["subdir"],
                                category=ws_spec["category"],
                                relpath=ws_spec["relpath"],
                                file_id=ws_spec["file_id"],
                                remote_version=ws_spec["remote_version"],
                                remote_md5=ws_spec["remote_md5"],
                                plain_size=ws_spec["plain_size"],
                                plain_sha256=ws_spec["plain_sha256"],
                                encrypted=ws_spec["encrypted"],
                                key_id=ws_spec["key_id"],
                                supersedes_file_id=ws_spec["supersedes_file_id"],
                                supersedes_version=ws_spec["supersedes_version"],
                                state=ws_spec["state"],
                                conflict_json=ws_spec["conflict_json"],
                                deleted_at=ws_spec["deleted_at"],
                                meta_json=ws_spec["meta_json"],
                                version=0,
                                created_at=now,
                                updated_at=now,
                            )
                        )
                        summary["workspace_entry_updated"] = True
                        summary["changed"] = True
                    else:
                        desired_cols = {
                            "file_id": ws_spec["file_id"],
                            "remote_version": ws_spec["remote_version"],
                            "remote_md5": ws_spec["remote_md5"],
                            "plain_size": ws_spec["plain_size"],
                            "plain_sha256": ws_spec["plain_sha256"],
                            "encrypted": ws_spec["encrypted"],
                            "key_id": ws_spec["key_id"],
                            "supersedes_file_id": ws_spec["supersedes_file_id"],
                            "supersedes_version": ws_spec["supersedes_version"],
                            "state": ws_spec["state"],
                            "conflict_json": ws_spec["conflict_json"],
                            "deleted_at": ws_spec["deleted_at"],
                            "meta_json": ws_spec["meta_json"],
                        }
                        ws_changed = ws_moved or any(
                            getattr(ws_row, col) != val for col, val in desired_cols.items()
                        )
                        if ws_changed:
                            for col, val in desired_cols.items():
                                setattr(ws_row, col, val)
                            ws_row.version = int(ws_row.version or 0) + 1
                            ws_row.updated_at = now
                            summary["workspace_entry_updated"] = True
                            summary["changed"] = True

                # 6. Optional NativeOffloadedOutputRow deletion (only when explicitly requested by ImgBed restore)
                if delete_offloaded_row_id:
                    off_row = session.get(NativeOffloadedOutputRow, delete_offloaded_row_id)
                    if off_row is not None and off_row.owner_id == owner:
                        session.delete(off_row)
                        summary["offloaded_deleted"] = True
                        summary["changed"] = True

    return summary


def migrate_output_references_batch_in_session(
    session,
    owner_id: str,
    *,
    source_account_id: str,
    target_account_id: str,
    native_subdir: str | None = None,
    file_id_map: dict[str, str] | None = None,
    output_file_ids: set[str] | list[str] | None = None,
    redirect_metadata: dict[str, Any] | None = None,
    workflow_migrations: list[dict[str, Any]] | None = None,
    workspace_entries: list[dict[str, Any]] | None = None,
    migrated_output_locations: list[dict[str, Any]] | None = None,
    retained_output_locations: list[dict[str, Any]] | None = None,
    offloaded_file_ids: set[str] | list[str] | None = None,
    delete_offloaded_row_ids: list[str] | None = None,
    migration_job_id: str | None = None,
    migrate_workflow_prefs: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Batch-migrate output/workflow/workspace/offloaded references inside a caller-owned DB session.

    Strictly performs DB operations ONLY (no network I/O, no Vault writes, no internal commits,
    no lock acquisition). Designed for ``execute_cross_account_cutover`` so the entire cutover
    commits or rolls back as a single atomic database transaction.
    """
    owner = str(owner_id or "").strip()
    src_acct = str(source_account_id or "").strip()
    dst_acct = str(target_account_id or "").strip()
    if not owner or not src_acct or not dst_acct:
        raise ValueError("owner_id, source_account_id, and target_account_id must be non-empty strings")

    resolved_subdir = str(native_subdir or native_drive_subdir()).strip()
    ts_now = now or utcnow()
    now_ts = round(ts_now.timestamp(), 3)

    # Normalize old_file_id -> new_file_id map (only distinct non-empty pairs)
    clean_id_map: dict[str, str] = {}
    for raw_old, raw_new in (file_id_map or {}).items():
        old_id = str(raw_old or "").strip()
        new_id = str(raw_new or "").strip()
        if not old_id or not new_id:
            raise ValueError("file_id_map entries must have non-empty old and new file IDs")
        if old_id != new_id:
            clean_id_map[old_id] = new_id

    output_id_set: set[str] = (
        {str(fid).strip() for fid in output_file_ids if str(fid).strip()}
        if output_file_ids is not None
        else set(clean_id_map.keys())
    )
    extra_redir_meta = (
        {str(k): v for k, v in redirect_metadata.items() if str(k) not in {"old_file_id", "new_file_id"}}
        if isinstance(redirect_metadata, dict)
        else {}
    )
    from . import native_workflow_prefs

    summary: dict[str, Any] = {
        "changed": False,
        "redirects_created": 0,
        "redirects_updated": 0,
        "redirects_compressed": 0,
        "redirects_deleted_cycle": 0,
        "favorites_migrated": 0,
        "imgbed_migrated": 0,
        "attributions_migrated": 0,
        "workflow_covers_updated": 0,
        "workflow_prefs_migrated": 0,
        "workflow_api_cache_migrated": 0,
        "captured_canvas_api_migrated": 0,
        "workspace_entries_upserted": 0,
        "offloaded_migrated": 0,
        "offloaded_deleted": 0,
        "output_locations_upserted": 0,
    }

    # Pre-validate workspace entries before mutating anything
    normalized_ws_entries: list[dict[str, Any]] = []
    for entry in workspace_entries or []:
        if not isinstance(entry, dict):
            raise ValueError("workspace_entries elements must be dicts")
        ws_cat = str(entry.get("category") or "").strip().lower()
        ws_rel = str(entry.get("relpath") or "").strip()
        if not ws_cat or not ws_rel:
            raise ValueError("workspace_entries element requires non-empty category and relpath")
        ws_acct = str(entry.get("account_id") or dst_acct).strip()
        ws_subdir = str(entry.get("subdir") or resolved_subdir).strip()
        ws_encrypted = bool(entry.get("encrypted", False))
        normalized_ws_entries.append(
            {
                "account_id": ws_acct,
                "subdir": ws_subdir,
                "category": ws_cat,
                "relpath": ws_rel,
                "file_id": str(entry["file_id"]).strip() if entry.get("file_id") else None,
                "remote_version": str(entry["remote_version"]) if entry.get("remote_version") is not None else None,
                "remote_md5": str(entry["remote_md5"]) if entry.get("remote_md5") is not None else None,
                "plain_size": int(entry["plain_size"]) if entry.get("plain_size") is not None else None,
                "plain_sha256": str(entry["plain_sha256"]) if entry.get("plain_sha256") is not None else None,
                "encrypted": ws_encrypted,
                "key_id": str(entry["key_id"]) if entry.get("key_id") is not None else None,
                "supersedes_file_id": str(entry["supersedes_file_id"]).strip() if entry.get("supersedes_file_id") else None,
                "supersedes_version": str(entry["supersedes_version"]).strip() if entry.get("supersedes_version") else None,
                "state": str(entry.get("state") or "active").strip() or "active",
                "conflict_json": dict(entry["conflict_json"]) if isinstance(entry.get("conflict_json"), dict) else None,
                "deleted_at": entry.get("deleted_at"),
                "meta_json": (
                    dict(entry["meta_json"])
                    if isinstance(entry.get("meta_json"), dict)
                    else {"encryption_status": "ok" if ws_encrypted else "plaintext"}
                ),
            }
        )

    # 1. Batch redirect insertion & A -> B -> C chain compression (preserving original source account)
    # Build effective old_id -> new_id map including incoming compressed IDs for metadata rewrites
    effective_old_to_new: dict[str, str] = dict(clean_id_map)
    if clean_id_map:
        all_owner_redirects = session.scalars(
            select(NativeOutputRedirectRow).where(NativeOutputRedirectRow.owner_id == owner)
        ).all()
        by_old: dict[str, NativeOutputRedirectRow] = {r.old_file_id: r for r in all_owner_redirects}
        by_new: dict[str, list[NativeOutputRedirectRow]] = {}
        for r in all_owner_redirects:
            by_new.setdefault(r.new_file_id, []).append(r)

        new_targets_set = set(clean_id_map.values())
        # Remove any stale outgoing redirect from a new target ID (prevents self-loops / cycles)
        for new_fid in sorted(new_targets_set):
            stale = by_old.pop(new_fid, None)
            if stale is not None:
                session.delete(stale)
                summary["redirects_deleted_cycle"] += 1
                summary["changed"] = True

        for old_fid, new_fid in sorted(clean_id_map.items()):
            if old_fid not in output_id_set:
                continue
            # Find all transitive incoming redirects pointing to old_fid
            incoming_rows: list[NativeOutputRedirectRow] = []
            seen: set[str] = {old_fid}
            frontier: list[str] = [old_fid]
            for _ in range(32):
                if not frontier:
                    break
                next_frontier: list[str] = []
                for fid in frontier:
                    for r in by_new.get(fid, ()):
                        if r.old_file_id not in seen and r.old_file_id in by_old:
                            seen.add(r.old_file_id)
                            incoming_rows.append(r)
                            next_frontier.append(r.old_file_id)
                frontier = next_frontier

            for r in incoming_rows:
                if r.old_file_id == new_fid:
                    if r.old_file_id in by_old:
                        by_old.pop(r.old_file_id, None)
                        session.delete(r)
                        summary["redirects_deleted_cycle"] += 1
                        summary["changed"] = True
                    continue
                effective_old_to_new[r.old_file_id] = new_fid
                prev_data = r.data if isinstance(r.data, dict) else {}
                origin_acct = str(
                    prev_data.get("origin_account_id")
                    or prev_data.get("source_account_id")
                    or src_acct
                )
                r.new_file_id = new_fid
                r.state = "active"
                r.data = {
                    **prev_data,
                    "old_file_id": r.old_file_id,
                    "new_file_id": new_fid,
                    "origin_account_id": origin_acct,
                    "source_account_id": src_acct,
                    "target_account_id": dst_acct,
                    "subdir": resolved_subdir,
                    "compressed_via": old_fid,
                    **({"migration_job_id": migration_job_id} if migration_job_id else {}),
                    **extra_redir_meta,
                }
                r.version += 1
                r.updated_at = ts_now
                summary["redirects_compressed"] += 1
                summary["changed"] = True

            existing = by_old.get(old_fid)
            redir_data = {
                "old_file_id": old_fid,
                "new_file_id": new_fid,
                "origin_account_id": (
                    str((existing.data or {}).get("origin_account_id") or (existing.data or {}).get("source_account_id") or src_acct)
                    if existing is not None and isinstance(existing.data, dict)
                    else src_acct
                ),
                "source_account_id": src_acct,
                "target_account_id": dst_acct,
                "subdir": resolved_subdir,
                **({"migration_job_id": migration_job_id} if migration_job_id else {}),
                **extra_redir_meta,
            }
            if existing is None:
                row = NativeOutputRedirectRow(
                    id=redirect_row_id(owner, old_fid),
                    owner_id=owner,
                    old_file_id=old_fid,
                    new_file_id=new_fid,
                    state="active",
                    data=redir_data,
                    version=0,
                    created_at=ts_now,
                    updated_at=ts_now,
                )
                session.add(row)
                by_old[old_fid] = row
                summary["redirects_created"] += 1
                summary["changed"] = True
            else:
                existing.new_file_id = new_fid
                existing.state = "active"
                existing.data = {**(existing.data if isinstance(existing.data, dict) else {}), **redir_data}
                existing.version += 1
                existing.updated_at = ts_now
                summary["redirects_updated"] += 1
                summary["changed"] = True

    # 2. Favorites batch rewrite
    if effective_old_to_new:
        fav_key = native_outputs._favorites_key(owner)
        fav_row = session.scalar(select(SettingRow).where(SettingRow.id == fav_key, SettingRow.owner_id == owner))
        if fav_row is not None and isinstance(fav_row.data, dict):
            raw_ids = fav_row.data.get("ids")
            if isinstance(raw_ids, dict):
                next_ids = dict(raw_ids)
                migrated_fav = 0
                for old_fid, new_fid in effective_old_to_new.items():
                    if old_fid in next_ids:
                        val = next_ids.pop(old_fid, False)
                        if val:
                            next_ids[new_fid] = True
                            migrated_fav += 1
                if next_ids != raw_ids:
                    fav_row.data = {**fav_row.data, "ids": next_ids}
                    fav_row.version += 1
                    fav_row.updated_at = ts_now
                    summary["favorites_migrated"] = migrated_fav
                    summary["changed"] = True
            elif isinstance(raw_ids, list):
                next_set = {str(x) for x in raw_ids if isinstance(x, str)}
                migrated_fav = 0
                for old_fid, new_fid in effective_old_to_new.items():
                    if old_fid in next_set:
                        next_set.discard(old_fid)
                        next_set.add(new_fid)
                        migrated_fav += 1
                if migrated_fav > 0:
                    fav_row.data = {**fav_row.data, "ids": {fid: True for fid in sorted(next_set)}}
                    fav_row.version += 1
                    fav_row.updated_at = ts_now
                    summary["favorites_migrated"] = migrated_fav
                    summary["changed"] = True

        # 3. ImgBed mapping batch rewrite
        imgbed_key = native_outputs._imgbed_map_key(owner)
        ib_row = session.scalar(select(SettingRow).where(SettingRow.id == imgbed_key, SettingRow.owner_id == owner))
        if ib_row is not None and isinstance(ib_row.data, dict):
            items = ib_row.data.get("items")
            if isinstance(items, dict):
                next_items = dict(items)
                migrated_ib = 0
                for old_fid, new_fid in effective_old_to_new.items():
                    if old_fid in next_items:
                        rec = next_items.pop(old_fid)
                        if new_fid not in next_items and rec is not None:
                            next_items[new_fid] = rec
                        migrated_ib += 1
                if next_items != items:
                    ib_row.data = {**ib_row.data, "items": next_items}
                    ib_row.version += 1
                    ib_row.updated_at = ts_now
                    summary["imgbed_migrated"] = migrated_ib
                    summary["changed"] = True

    # 4. Settings scan: attributions, covers, workflow prefs/API caches
    cover_map = {f"native:{old_fid}": f"native:{new_fid}" for old_fid, new_fid in effective_old_to_new.items()}
    wf_key_map: dict[str, str] = {}
    wf_path_map: dict[tuple[str, str], str] = {}
    for wm in workflow_migrations or []:
        if not isinstance(wm, dict):
            continue
        raw_src = str(wm.get("source") or "comfy").strip().lower()
        pref_source = "warmup" if raw_src == "warmup" else "comfy"
        old_p = str(wm.get("old_path") or "").strip()
        new_p = str(wm.get("new_path") or old_p).strip()
        if old_p and new_p and old_p != new_p:
            wf_key_map[native_workflow_prefs.workflow_key(pref_source, old_p)] = native_workflow_prefs.workflow_key(pref_source, new_p)
            wf_path_map[(pref_source, old_p)] = new_p

    owner_settings = session.scalars(select(SettingRow).where(SettingRow.owner_id == owner)).all()
    settings_by_id = {str(r.id): r for r in owner_settings}

    for srow in owner_settings:
        sid = str(srow.id or "")
        sdata = srow.data if isinstance(srow.data, dict) else {}

        if sid.startswith("native-output-attribution"):
            next_sdata = dict(sdata)
            attr_changed = False
            if effective_old_to_new:
                by_fid = next_sdata.get("by_file_id")
                if isinstance(by_fid, dict):
                    next_by_fid = dict(by_fid)
                    for old_fid, new_fid in effective_old_to_new.items():
                        if old_fid in next_by_fid:
                            rec = next_by_fid.pop(old_fid)
                            if isinstance(rec, dict):
                                rec = {**rec, "drive_account_id": dst_acct}
                            existing_target = next_by_fid.get(new_fid)
                            if new_fid not in next_by_fid or (
                                not _has_rich_attribution(existing_target) and _has_rich_attribution(rec)
                            ):
                                next_by_fid[new_fid] = rec
                            attr_changed = True
                            summary["attributions_migrated"] += 1
                    if attr_changed:
                        next_sdata["by_file_id"] = next_by_fid

                legacy_items = next_sdata.get("items")
                if isinstance(legacy_items, dict):
                    next_legacy = dict(legacy_items)
                    leg_changed = False
                    for old_fid, new_fid in effective_old_to_new.items():
                        if old_fid in next_legacy:
                            rec = next_legacy.pop(old_fid)
                            if isinstance(rec, dict):
                                rec = {**rec, "drive_account_id": dst_acct}
                            if new_fid not in next_legacy and rec is not None:
                                next_legacy[new_fid] = rec
                            leg_changed = True
                            summary["attributions_migrated"] += 1
                    if leg_changed:
                        next_sdata["items"] = next_legacy
                        attr_changed = True

            if wf_key_map:
                for bucket_name in ("by_file_id", "by_relpath", "by_lease_relhash"):
                    bucket = next_sdata.get(bucket_name)
                    if not isinstance(bucket, dict):
                        continue
                    next_bucket = dict(bucket)
                    b_changed = False
                    for bk, bval in bucket.items():
                        if not isinstance(bval, dict):
                            continue
                        new_wk = wf_key_map.get(str(bval.get("workflow_key") or ""))
                        if not new_wk:
                            continue
                        rec_acc = bval.get("drive_account_id")
                        if rec_acc and str(rec_acc) not in {src_acct, dst_acct}:
                            continue
                        next_bucket[bk] = {**bval, "workflow_key": new_wk, "drive_account_id": dst_acct}
                        b_changed = True
                    if b_changed:
                        next_sdata[bucket_name] = next_bucket
                        attr_changed = True

            if attr_changed:
                next_sdata["updated_at"] = now_ts
                srow.data = next_sdata
                srow.version += 1
                srow.updated_at = ts_now
                summary["changed"] = True

        elif sid.startswith("native-workflow-prefs-") and cover_map:
            items = sdata.get("items") if isinstance(sdata.get("items"), dict) else {}
            row_changed = False
            next_items: dict[str, Any] = {}
            for k, val in items.items():
                if isinstance(val, dict):
                    vcopy = dict(val)
                    cov = vcopy.get("cover_asset_id")
                    if cov in cover_map:
                        vcopy["cover_asset_id"] = cover_map[cov]
                        summary["workflow_covers_updated"] += 1
                        row_changed = True
                    if isinstance(vcopy.get("presets"), list):
                        new_presets = []
                        for p in vcopy["presets"]:
                            if isinstance(p, dict) and p.get("cover_asset_id") in cover_map:
                                new_presets.append({**p, "cover_asset_id": cover_map[p["cover_asset_id"]]})
                                summary["workflow_covers_updated"] += 1
                                row_changed = True
                            else:
                                new_presets.append(p)
                        vcopy["presets"] = new_presets
                    next_items[k] = vcopy
                else:
                    next_items[k] = val
            if row_changed:
                srow.data = {**sdata, "items": next_items, "updated_at": now_ts}
                srow.version += 1
                srow.updated_at = ts_now
                summary["changed"] = True

    # 4b. Merge source account workflow prefs & API caches into target account without clobbering B's existing entries
    if migrate_workflow_prefs and src_acct != dst_acct:
        src_prefs_key = native_workflow_prefs.prefs_settings_key(owner, src_acct)
        dst_prefs_key = native_workflow_prefs.prefs_settings_key(owner, dst_acct)
        src_prefs_row = settings_by_id.get(src_prefs_key)
        if src_prefs_row is not None and isinstance(src_prefs_row.data, dict):
            src_items = src_prefs_row.data.get("items") if isinstance(src_prefs_row.data.get("items"), dict) else {}
            src_cats = list(src_prefs_row.data.get("categories") or [])
            dst_prefs_row = settings_by_id.get(dst_prefs_key)
            dst_data = dict(dst_prefs_row.data) if (dst_prefs_row is not None and isinstance(dst_prefs_row.data, dict)) else {
                "schema": native_workflow_prefs.SCHEMA_VERSION,
                "drive_account_id": dst_acct,
                "categories": [],
                "items": {},
            }
            dst_items = dict(dst_data.get("items") or {})
            dst_cats = list(dst_data.get("categories") or [])
            seen_cats = {c.get("id") if isinstance(c, dict) else c for c in dst_cats}
            for cat in src_cats:
                cid = cat.get("id") if isinstance(cat, dict) else cat
                if cid not in seen_cats:
                    dst_cats.append(cat)
                    seen_cats.add(cid)
            for k, val in src_items.items():
                target_k = wf_key_map.get(k, k)
                vcopy = dict(val) if isinstance(val, dict) else val
                if isinstance(vcopy, dict):
                    cov = vcopy.get("cover_asset_id")
                    if cov in cover_map:
                        vcopy["cover_asset_id"] = cover_map[cov]
                    bpath = vcopy.get("bound_api_path")
                    if bpath and ("warmup", bpath) in wf_path_map:
                        vcopy["bound_api_path"] = wf_path_map[("warmup", bpath)]
                if target_k in dst_items and isinstance(dst_items[target_k], dict) and isinstance(vcopy, dict):
                    dst_items[target_k] = _merge_workflow_pref_item(dst_items[target_k], vcopy)
                else:
                    dst_items[target_k] = vcopy
                summary["workflow_prefs_migrated"] += 1
            dst_data["drive_account_id"] = dst_acct
            dst_data["categories"] = dst_cats
            dst_data["items"] = dst_items
            dst_data["updated_at"] = now_ts
            if dst_prefs_row is None:
                session.add(
                    SettingRow(
                        id=dst_prefs_key,
                        owner_id=owner,
                        data=dst_data,
                        version=0,
                        created_at=ts_now,
                        updated_at=ts_now,
                    )
                )
            else:
                dst_prefs_row.data = dst_data
                dst_prefs_row.version += 1
                dst_prefs_row.updated_at = ts_now
            summary["changed"] = True

        # Merge API cache (rewriting file_ids to new B file_ids)
        src_api_key = native_workflow_prefs.api_cache_key(owner, src_acct)
        dst_api_key = native_workflow_prefs.api_cache_key(owner, dst_acct)
        src_api_row = settings_by_id.get(src_api_key)
        if src_api_row is not None and isinstance(src_api_row.data, dict):
            src_api_items = src_api_row.data.get("items") if isinstance(src_api_row.data.get("items"), dict) else {}
            dst_api_row = settings_by_id.get(dst_api_key)
            dst_api_data = dict(dst_api_row.data) if (dst_api_row is not None and isinstance(dst_api_row.data, dict)) else {
                "drive_account_id": dst_acct,
                "items": {},
            }
            dst_api_items = dict(dst_api_data.get("items") or {})
            for pkey, entry in src_api_items.items():
                target_p = wf_path_map.get(("warmup", pkey), pkey)
                if isinstance(entry, dict):
                    ecopy = dict(entry)
                    ecopy["path"] = target_p
                    old_fid = str(ecopy.get("file_id") or "")
                    if old_fid in effective_old_to_new:
                        ecopy["file_id"] = effective_old_to_new[old_fid]
                    if target_p not in dst_api_items:
                        dst_api_items[target_p] = ecopy
                        summary["workflow_api_cache_migrated"] += 1
            if summary["workflow_api_cache_migrated"] > 0:
                dst_api_data["drive_account_id"] = dst_acct
                dst_api_data["items"] = dst_api_items
                dst_api_data["updated_at"] = now_ts
                if dst_api_row is None:
                    session.add(
                        SettingRow(
                            id=dst_api_key,
                            owner_id=owner,
                            data=dst_api_data,
                            version=0,
                            created_at=ts_now,
                            updated_at=ts_now,
                        )
                    )
                else:
                    dst_api_row.data = dst_api_data
                    dst_api_row.version += 1
                    dst_api_row.updated_at = ts_now
                summary["changed"] = True

        # Merge captured canvas API cache
        src_cap_key = native_workflow_prefs.captured_api_cache_key(owner, src_acct)
        dst_cap_key = native_workflow_prefs.captured_api_cache_key(owner, dst_acct)
        src_cap_row = settings_by_id.get(src_cap_key)
        if src_cap_row is not None and isinstance(src_cap_row.data, dict):
            src_cap_items = src_cap_row.data.get("items") if isinstance(src_cap_row.data.get("items"), dict) else {}
            dst_cap_row = settings_by_id.get(dst_cap_key)
            dst_cap_data = dict(dst_cap_row.data) if (dst_cap_row is not None and isinstance(dst_cap_row.data, dict)) else {
                "drive_account_id": dst_acct,
                "items": {},
            }
            dst_cap_items = dict(dst_cap_data.get("items") or {})
            for pkey, entry in src_cap_items.items():
                target_p = wf_path_map.get(("comfy", pkey), pkey)
                if isinstance(entry, dict) and target_p not in dst_cap_items:
                    dst_cap_items[target_p] = {**entry, "canvas_path": target_p}
                    summary["captured_canvas_api_migrated"] += 1
            if summary["captured_canvas_api_migrated"] > 0:
                dst_cap_data["drive_account_id"] = dst_acct
                dst_cap_data["items"] = dst_cap_items
                dst_cap_data["updated_at"] = now_ts
                if dst_cap_row is None:
                    session.add(
                        SettingRow(
                            id=dst_cap_key,
                            owner_id=owner,
                            data=dst_cap_data,
                            version=0,
                            created_at=ts_now,
                            updated_at=ts_now,
                        )
                    )
                else:
                    dst_cap_row.data = dst_cap_data
                    dst_cap_row.version += 1
                    dst_cap_row.updated_at = ts_now
                summary["changed"] = True

    # 5. Batch DriveWorkspaceEntryRow upserts under target scope (A's rows remain untouched!)
    for ws in normalized_ws_entries:
        ws_row = session.scalar(
            select(DriveWorkspaceEntryRow).where(
                DriveWorkspaceEntryRow.owner_id == owner,
                DriveWorkspaceEntryRow.account_id == ws["account_id"],
                DriveWorkspaceEntryRow.subdir == ws["subdir"],
                DriveWorkspaceEntryRow.category == ws["category"],
                DriveWorkspaceEntryRow.relpath == ws["relpath"],
            )
        )
        if ws_row is None:
            session.add(
                DriveWorkspaceEntryRow(
                    id=uuid.uuid4().hex,
                    owner_id=owner,
                    account_id=ws["account_id"],
                    subdir=ws["subdir"],
                    category=ws["category"],
                    relpath=ws["relpath"],
                    file_id=ws["file_id"],
                    remote_version=ws["remote_version"],
                    remote_md5=ws["remote_md5"],
                    plain_size=ws["plain_size"],
                    plain_sha256=ws["plain_sha256"],
                    encrypted=ws["encrypted"],
                    key_id=ws["key_id"],
                    supersedes_file_id=ws["supersedes_file_id"],
                    supersedes_version=ws["supersedes_version"],
                    state=ws["state"],
                    conflict_json=ws["conflict_json"],
                    deleted_at=ws["deleted_at"],
                    meta_json=ws["meta_json"],
                    version=0,
                    created_at=ts_now,
                    updated_at=ts_now,
                )
            )
        else:
            for col in (
                "file_id",
                "remote_version",
                "remote_md5",
                "plain_size",
                "plain_sha256",
                "encrypted",
                "key_id",
                "supersedes_file_id",
                "supersedes_version",
                "state",
                "conflict_json",
                "deleted_at",
                "meta_json",
            ):
                setattr(ws_row, col, ws[col])
            ws_row.version = int(ws_row.version or 0) + 1
            ws_row.updated_at = ts_now
        summary["workspace_entries_upserted"] += 1
        summary["changed"] = True

    # 6. Selected NativeOffloadedOutputRow account updates (never touches unselected rows!)
    if offloaded_file_ids:
        selected_off = {str(fid).strip() for fid in offloaded_file_ids if str(fid).strip()}
        if selected_off:
            off_rows = session.scalars(
                select(NativeOffloadedOutputRow).where(
                    NativeOffloadedOutputRow.owner_id == owner,
                    NativeOffloadedOutputRow.file_id.in_(sorted(selected_off)),
                )
            ).all()
            for off_row in off_rows:
                if off_row.account_id not in {src_acct, None, ""}:
                    continue
                off_row.account_id = dst_acct
                off_row.data = {**(off_row.data if isinstance(off_row.data, dict) else {}), "account_id": dst_acct}
                off_row.version += 1
                off_row.updated_at = ts_now
                summary["offloaded_migrated"] += 1
                summary["changed"] = True

    for del_id in delete_offloaded_row_ids or []:
        off_row = session.get(NativeOffloadedOutputRow, del_id)
        if off_row is not None and off_row.owner_id == owner:
            session.delete(off_row)
            summary["offloaded_deleted"] += 1
            summary["changed"] = True

    # 7. Durable DriveOutputLocationRow upserts for both migrated B outputs and retained A outputs
    all_locations: list[tuple[str, dict[str, Any]]] = []
    for loc in migrated_output_locations or []:
        all_locations.append((dst_acct, loc))
    for loc in retained_output_locations or []:
        all_locations.append((src_acct, loc))

    for default_acct, loc in all_locations:
        if not isinstance(loc, dict):
            continue
        fid = str(loc.get("file_id") or "").strip()
        if not fid:
            continue
        acct = str(loc.get("account_id") or default_acct).strip()
        loc_subdir = str(loc.get("subdir") or resolved_subdir).strip()
        remote_ver = str(loc["remote_version"]) if loc.get("remote_version") is not None else None
        loc_meta = dict(loc["meta_json"]) if isinstance(loc.get("meta_json"), dict) else {}
        existing_loc = session.scalar(
            select(DriveOutputLocationRow).where(
                DriveOutputLocationRow.owner_id == owner,
                DriveOutputLocationRow.file_id == fid,
            )
        )
        if existing_loc is None:
            session.add(
                DriveOutputLocationRow(
                    id=output_location_row_id(owner, fid),
                    owner_id=owner,
                    file_id=fid,
                    account_id=acct,
                    subdir=loc_subdir,
                    remote_version=remote_ver,
                    migration_job_id=migration_job_id,
                    meta_json=loc_meta,
                    version=0,
                    created_at=ts_now,
                    updated_at=ts_now,
                )
            )
        else:
            existing_loc.account_id = acct
            existing_loc.subdir = loc_subdir
            existing_loc.remote_version = remote_ver
            if migration_job_id:
                existing_loc.migration_job_id = migration_job_id
            if loc_meta:
                existing_loc.meta_json = {**(existing_loc.meta_json or {}), **loc_meta}
            existing_loc.version += 1
            existing_loc.updated_at = ts_now
        summary["output_locations_upserted"] += 1
        summary["changed"] = True

    return summary


def invalidate_migrated_references_caches(
    store_or_repo,
    owner_id: str,
    *,
    old_file_id: str | None = None,
    new_file_id: str | None = None,
    category: str = "output",
    drive_account_id: str | None = None,
    native_subdir: str | None = None,
) -> None:
    """Post-commit cache and thumbnail cleanup after ``migrate_output_references_atomic`` succeeds."""
    owner = str(owner_id or "").strip()
    if not owner:
        return
    store = _store_of(store_or_repo)
    norm_category = str(category or "output").strip().lower() or "output"
    resolved_subdir = str(native_subdir or native_drive_subdir()).strip()

    for raw_fid in (old_file_id, new_file_id):
        fid = str(raw_fid or "").strip()
        if not fid:
            continue
        if norm_category == "output":
            native_outputs._clear_thumbs(owner, fid)
            native_outputs._clear_previews(owner, fid)
        if drive_account_id:
            try:
                from . import drive_encrypted_reader

                scope = VaultScope(owner, drive_account_id, resolved_subdir)
                drive_encrypted_reader.EncryptedMetadataCache().invalidate_file(scope, fid)
            except Exception:
                pass

    if norm_category == "output":
        native_outputs.invalidate_native_outputs_cache(
            owner, store=store, account_id=drive_account_id, subdir=resolved_subdir
        )
    elif norm_category in {"workflow", "archived", "warmup", "user", "input"}:
        try:
            from . import native_workspace_cache

            native_workspace_cache.invalidate_workspace_cache(
                owner, repo=store_or_repo if hasattr(store_or_repo, "store") else None, drive_account_id=drive_account_id
            )
        except Exception:
            pass

    drive_usage.invalidate_drive_usage_cache(owner, drive_account_id, store=store)


def _migrate_output_metadata_atomic(
    store,
    owner_id: str,
    *,
    old_file_id: str,
    new_file_id: str,
    offloaded_row_id_val: str | None = None,
) -> dict[str, Any]:
    """Backward-compatible wrapper around ``migrate_output_references_atomic``."""
    return migrate_output_references_atomic(
        store,
        owner_id,
        old_file_id=old_file_id,
        new_file_id=new_file_id,
        category="output",
        delete_offloaded_row_id=offloaded_row_id_val,
    )


def restore_offloaded_output_to_drive(
    repo,
    owner_id: str,
    file_id: str,
    *,
    drive: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
) -> dict[str, Any]:
    """Idempotently restore a drive_offloaded image from ImgBed back into Google Drive.

    Follows the active scope's client-side encryption policy: when encryption is enabled,
    seals the restored image as a fresh ``.cgsenc`` v1 container under ``output/_enc/YYYY-MM/``
    using the active vault key and strictly spec-compliant ``appProperties`` (fail-closed on
    vault errors, never falling back to plaintext).
    """
    store = _store_of(repo)
    from .drive_account_migration import assert_no_active_account_migration

    assert_no_active_account_migration(store, owner_id, operation="business_write")

    with asset_mutation_lock(owner_id, f"native:{file_id}"):
        # Check if already restored & redirected
        redirected = resolve_output_redirect(store, owner_id, file_id)
        if redirected != file_id:
            return {
                "restored": False,
                "already_restored": True,
                "old_file_id": file_id,
                "new_file_id": redirected,
                "reused_existing_upload": False,
            }

        row_id = offloaded_row_id(owner_id, file_id)
        with store.db_lock():
            with store.Session.begin() as session:
                store.begin_immediate(session)
                rec = session.get(NativeOffloadedOutputRow, row_id)
                if rec is None:
                    raise APIError("NOT_FOUND", "该作品未处于图床托管态，无需拉回 Google Drive", 404)
                rdata = dict(rec.data or {})
                token = str(rdata.get("restore_attempt_token") or "").strip()
                if not token:
                    token = uuid.uuid4().hex
                    rdata["restore_attempt_token"] = token
                rec.state = "restoring"
                rec.data = rdata
                rec.version += 1
                rec.updated_at = utcnow()
                account_id = rec.account_id
                filename = str(rdata.get("filename") or f"{file_id}.png")
                subfolder = str(rdata.get("subfolder") or "")
                imgbed_rec = rdata.get("imgbed") if isinstance(rdata.get("imgbed"), dict) else None
                saved_target_file_id = str(rdata.get("restore_target_file_id") or "").strip() or None

        storage: DriveStorage | None = None
        owns_storage = drive is None
        resolved_acct = account_id
        try:
            if drive is None and account_id:
                resolved_acct, _, _ = drive_usage.resolve_explicit_drive_account(repo, owner_id, account_id)

            storage = drive or DriveStorage(
                {"id": f"restore-{file_id}", "owner_id": owner_id},
                repo,
                account_id=resolved_acct,
            )
            effective_acct = resolved_acct if resolved_acct is not None else getattr(storage, "account_id", None)
            if resolved_acct is not None:
                assert_drive_account_matches(storage, resolved_acct)

            resolved_subdir = native_drive_subdir()
            scope = VaultScope(owner_id, effective_acct or "default", resolved_subdir)
            enc_cfg = drive_encryption_config.load_encryption_config(store, scope)
            encrypt_enabled = bool(enc_cfg.get("enabled"))
            active_key_id: str | None = None
            active_mk: bytes | None = None

            if encrypt_enabled:
                vstore = vault if vault is not None else DriveVaultStore()
                try:
                    active_key_id, active_mk = vstore.get_active_key(scope)
                except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
                    raise drive_encryption_config._translate_vault_error(exc) from exc

            reused = False
            new_file_id = ""

            if encrypt_enabled:
                assert active_key_id is not None and active_mk is not None
                target_folder_id, _nc_fid, owner_fid = _ensure_encrypted_output_month_folder(storage, owner_id)
                if saved_target_file_id:
                    st_remote, meta_remote = dsg._probe_drive_file_state(
                        storage, saved_target_file_id, owner_folder_id=owner_fid
                    )
                    if st_remote == "active" and meta_remote is not None:
                        under_owner, rel_path = dsg._verify_parent_chain_under_folder(
                            storage, meta_remote, owner_fid
                        )
                        if under_owner and rel_path.startswith(f"{resolved_subdir}/output/_enc/"):
                            new_file_id = saved_target_file_id
                            reused = True

                if not new_file_id:
                    fresh_imgbed = native_outputs.get_native_output_imgbed(store, owner_id, file_id) or imgbed_rec
                    if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("url"):
                        raise APIError("IMGBED_NOT_UPLOADED", "缺少图床远端链接，无法拉回 Google Drive", 409)
                    with imgbed_routes._open_client(store, owner_id) as (client, cfg):
                        allow_auth = imgbed_routes._sites_match(fresh_imgbed.get("base_url"), cfg.get("base_url"))
                        try:
                            content, _ctype = client.download_file(
                                str(fresh_imgbed["url"]),
                                max_bytes=settings.max_upload_bytes,
                                allow_auth=allow_auth,
                            )
                        except ImgBedError as exc:
                            imgbed_routes._raise_imgbed_error(exc)
                    # Strict Pillow image verification
                    try:
                        with Image.open(io.BytesIO(content)) as im:
                            im.verify()
                        with Image.open(io.BytesIO(content)) as im:
                            width, height = im.size
                            detected_mime = Image.MIME.get(im.format)
                    except Exception as exc:
                        raise APIError("IMGBED_INVALID_IMAGE", f"拉回文件不是有效图片：{exc}", 422) from exc
                    if not detected_mime or detected_mime not in ALLOWED_MEDIA_MIMES or not detected_mime.startswith("image/"):
                        raise APIError("IMGBED_INVALID_IMAGE", f"不支持的图片格式：{detected_mime or 'unknown'}", 422)

                    relpath = _build_canonical_output_relpath(subfolder, filename, file_id)
                    thumb_webp = drive_crypto.generate_webp_thumbnail(content)
                    extra_meta: dict[str, Any] = {
                        "created_at": utc_isoformat(utcnow()),
                        "width": int(width),
                        "height": int(height),
                    }
                    ciphertext = drive_crypto.encrypt_bytes(
                        content,
                        mk=active_mk,
                        cat="output",
                        relpath=relpath,
                        mime=detected_mime,
                        thumb_webp=thumb_webp,
                        extra_meta=extra_meta,
                    )
                    opened, verified_plain = drive_crypto.decrypt_bytes(ciphertext, {active_key_id: active_mk})
                    expected_sha = hashlib.sha256(content).hexdigest()
                    if (
                        opened.metadata.cat != "output"
                        or opened.metadata.relpath != relpath
                        or opened.metadata.plain_sha256 != expected_sha
                        or verified_plain != content
                    ):
                        raise APIError("OUTPUT_ENCRYPT_VERIFY_FAILED", "拉回作品加密容器自检失败，已中止上传", 500)

                    prealloc_id = saved_target_file_id or _try_generate_drive_file_id(storage)
                    if prealloc_id and prealloc_id != saved_target_file_id:
                        with store.db_lock():
                            with store.Session.begin() as session:
                                store.begin_immediate(session)
                                rec_upd = session.get(NativeOffloadedOutputRow, row_id)
                                if rec_upd is not None:
                                    rec_upd.data = {**(rec_upd.data or {}), "restore_target_file_id": prealloc_id}
                                    rec_upd.version += 1
                                    rec_upd.updated_at = utcnow()

                    enc_filename = f"{uuid.uuid4().hex}{drive_crypto.DRIVE_ENCRYPTED_EXT}"
                    uploaded = _upload_encrypted_output_multipart(
                        storage,
                        parent_folder_id=target_folder_id,
                        filename=enc_filename,
                        ciphertext=ciphertext,
                        app_properties=drive_crypto.build_drive_app_properties("output", active_key_id),
                        file_id=prealloc_id,
                    )
                    new_file_id = str(uploaded.get("id") or "")
                    if not new_file_id:
                        raise APIError("DRIVE_UPLOAD_FAILED", "拉回 Google Drive 未返回新文件 ID", 502)
            else:
                target_folder_id = _ensure_output_subfolder(storage, owner_id, subfolder)

                # Timeout retry deduplication: check if a prior timed-out upload already succeeded!
                existing_remote = _find_restored_file_by_token(storage, target_folder_id, token)
                if existing_remote is not None and existing_remote.get("id"):
                    new_file_id = str(existing_remote["id"])
                    reused = True
                else:
                    fresh_imgbed = native_outputs.get_native_output_imgbed(store, owner_id, file_id) or imgbed_rec
                    if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("url"):
                        raise APIError("IMGBED_NOT_UPLOADED", "缺少图床远端链接，无法拉回 Google Drive", 409)
                    with imgbed_routes._open_client(store, owner_id) as (client, cfg):
                        allow_auth = imgbed_routes._sites_match(fresh_imgbed.get("base_url"), cfg.get("base_url"))
                        try:
                            content, _ctype = client.download_file(
                                str(fresh_imgbed["url"]),
                                max_bytes=settings.max_upload_bytes,
                                allow_auth=allow_auth,
                            )
                        except ImgBedError as exc:
                            imgbed_routes._raise_imgbed_error(exc)
                    # Strict Pillow image verification
                    try:
                        with Image.open(io.BytesIO(content)) as im:
                            im.verify()
                        with Image.open(io.BytesIO(content)) as im:
                            detected_mime = Image.MIME.get(im.format)
                    except Exception as exc:
                        raise APIError("IMGBED_INVALID_IMAGE", f"拉回文件不是有效图片：{exc}", 422) from exc
                    if not detected_mime or detected_mime not in ALLOWED_MEDIA_MIMES or not detected_mime.startswith("image/"):
                        raise APIError("IMGBED_INVALID_IMAGE", f"不支持的图片格式：{detected_mime or 'unknown'}", 422)

                    uploaded = _upload_image_multipart_with_app_properties(
                        storage,
                        parent_folder_id=target_folder_id,
                        filename=filename,
                        mime=detected_mime,
                        content=content,
                        app_properties={
                            "studio_restore_token": token,
                            "studio_origin_file_id": file_id,
                        },
                    )
                    new_file_id = str(uploaded.get("id") or "")
                    if not new_file_id:
                        raise APIError("DRIVE_UPLOAD_FAILED", "拉回 Google Drive 未返回新文件 ID", 502)

            # Atomic migration of metadata + redirect compression + delete offloaded row
            migrate_output_references_atomic(
                store,
                owner_id,
                old_file_id=file_id,
                new_file_id=new_file_id,
                category="output",
                drive_account_id=resolved_acct,
                native_subdir=resolved_subdir,
                delete_offloaded_row_id=row_id,
                redirect_metadata={"reason": "imgbed_restore"},
            )
            delete_native_pinned_thumb(owner_id, file_id)
            invalidate_migrated_references_caches(
                repo,
                owner_id,
                old_file_id=file_id,
                new_file_id=new_file_id,
                category="output",
                drive_account_id=resolved_acct,
                native_subdir=resolved_subdir,
            )

            return {
                "restored": True,
                "already_restored": False,
                "old_file_id": file_id,
                "new_file_id": new_file_id,
                "reused_existing_upload": reused,
                "upload_mode": _imgbed_upload_mode(imgbed_rec),
                "encrypted": encrypt_enabled,
                **({"key_id": active_key_id} if encrypt_enabled and active_key_id else {}),
            }
        except Exception:
            # Revert state from 'restoring' back to 'offloaded' while preserving restore_attempt_token for idempotent retry!
            try:
                with store.db_lock():
                    with store.Session.begin() as session:
                        store.begin_immediate(session)
                        rec = session.get(NativeOffloadedOutputRow, row_id)
                        if rec is not None and rec.state == "restoring":
                            rec.state = "offloaded"
                            rec.version += 1
                            rec.updated_at = utcnow()
            except Exception:
                pass
            raise
        finally:
            if owns_storage and storage is not None and storage._owns_client:
                storage.client.close()


def offload_single_output_to_imgbed(
    repo,
    owner_id: str,
    file_id: str,
    *,
    body: dict[str, Any],
    idempotency_key: str,
    drive: DriveStorage | None = None,
) -> tuple[dict[str, Any], int]:
    """Single-output offload using preview_id OR explicit fingerprint + confirmed=true."""
    if body.get("confirmed") is not True:
        raise APIError("CONFIRMATION_REQUIRED", "释放原图操作必须明确确认 confirmed=true", 422)
    idem = str(idempotency_key or "").strip()
    if not idem:
        raise APIError("IDEMPOTENCY_KEY_REQUIRED", "写操作必须提供 Idempotency-Key 请求头", 422)

    from .drive_account_migration import assert_no_active_account_migration

    assert_no_active_account_migration(_store_of(repo), owner_id, operation="governance_cleanup")

    preview_id = str(body.get("preview_id") or "").strip()
    if preview_id:
        store = _store_of(repo)
        with store.db_lock():
            with store.Session() as session:
                prow = session.scalar(
                    select(DriveCleanupPreviewRow).where(
                        DriveCleanupPreviewRow.id == preview_id,
                        DriveCleanupPreviewRow.owner_id == owner_id,
                    )
                )
                if prow is not None:
                    pdata = dict(prow.data or {})
                    cands = list(pdata.get("candidates") or [])
                    if (
                        str(pdata.get("action") or "") != "outputs_offload_single"
                        or len(cands) != 1
                        or str(cands[0].get("target_id") or "") != str(file_id)
                    ):
                        raise APIError(
                            "PREVIEW_TARGET_MISMATCH",
                            "预演批次与当前目标作品不匹配，请重新发起单图释放",
                            409,
                        )
        return dsg.execute_cleanup(
            repo,
            owner_id,
            preview_id=preview_id,
            confirmed=True,
            idempotency_key=idem,
            drive=drive,
            force_sync=True,
        )

    expected_file_id = str(body.get("expected_drive_file_id") or "").strip()
    if expected_file_id != file_id:
        raise APIError("FINGERPRINT_MISMATCH", "作品文件指纹不匹配，请刷新后重试", 409)

    delete_mode = str(body.get("delete_mode") or "trash").strip().lower()
    allow_stripped = bool(body.get("allow_stripped", False))
    expected_account_id = body.get("expected_account_id")

    preview = dsg.preview_cleanup(
        repo,
        owner_id,
        account_id=str(expected_account_id or "") or None,
        action="outputs_offload_single",
        delete_mode=delete_mode,
        params={"file_id": file_id, "allow_stripped": allow_stripped},
        drive=drive,
    )
    return dsg.execute_cleanup(
        repo,
        owner_id,
        preview_id=preview["preview_id"],
        confirmed=True,
        idempotency_key=idem,
        drive=drive,
        force_sync=True,
    )
