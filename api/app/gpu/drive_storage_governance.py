"""Google Drive Storage Governance write-safety engine, preview_id binding, state machine, and startup reconciler."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.common import APIError
from app.db import (
    DriveCleanupItemRow,
    DriveCleanupJobRow,
    DriveCleanupPreviewRow,
    NativeOffloadedOutputRow,
    utc_isoformat,
    utcnow,
)

from . import drive_usage, model_dependencies
from .drive import FOLDER_MIME, DriveError, DriveStorage, _DriveTransportError
from .google import GoogleError
from .hashing import digest
from .model_library import ACTIVE as ACTIVE_MODEL_DOWNLOAD_STATES
from .model_library import ModelLibrary, external_source
from .model_sources import ModelError, Sources
from .native_drive_scope import (
    assert_drive_account_matches,
    is_canary_drive_subdir,
    native_drive_subdir,
    protected_drive_roots,
)

logger = logging.getLogger(__name__)

PREVIEW_TTL_SECONDS = 600  # 10 minutes
SYNC_EXECUTION_THRESHOLD = 30
MAX_WORKERS = 4
RETRY_MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = (1.0, 2.0, 4.0)
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

VALID_DELETE_MODES = frozenset({"trash", "permanent"})

# Reference analysis cache: (owner_id, account_scope, workflows_digest, models_digest, training_refs_digest, subdir) -> analysis dict
_REF_CACHE_LOCK = threading.Lock()
_REF_CACHE: dict[tuple[str, ...], dict[str, Any]] = {}
_REF_CACHE_MAX_ENTRIES = 64

_ACTIVE_INSTANCE_STATES = frozenset(
    {"requested", "allocating", "preparing", "ready", "busy", "retained_idle", "releasing", "quarantined"}
)
_ACTIVE_JOB_STATES = frozenset({"queued", "validating", "waiting_for_capacity", "running", "preparing"})


def invalidate_model_reference_cache(owner_id: str | None = None) -> None:
    with _REF_CACHE_LOCK:
        if owner_id is None:
            _REF_CACHE.clear()
            return
        for key in [k for k in _REF_CACHE if k[0] == owner_id]:
            _REF_CACHE.pop(key, None)


def _store_of(repo):
    return getattr(repo, "store", repo)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _retry_delay(response, attempt: int, sleeper) -> None:
    delay = RETRY_BACKOFF_SECONDS[min(attempt, len(RETRY_BACKOFF_SECONDS) - 1)]
    if response is not None:
        raw = response.headers.get("Retry-After")
        if raw:
            try:
                parsed = float(raw.strip())
                if parsed >= 0:
                    delay = min(parsed, 15.0)
            except ValueError:
                pass
    sleeper(delay)


def _drive_request_with_backoff(
    drive: DriveStorage,
    method: str,
    url: str,
    *,
    params=None,
    json_body=None,
    max_attempts: int = RETRY_MAX_ATTEMPTS,
):
    """Execute a Drive API call with 429/5xx Retry-After / exponential backoff."""
    last_response = None
    for attempt in range(max_attempts):
        response = drive._request(
            method,
            url,
            params=params,
            json_body=json_body,
            retryable=False,
        )
        if response.status_code not in RETRYABLE_STATUS_CODES:
            return response
        last_response = response
        if attempt + 1 < max_attempts:
            _retry_delay(response, attempt, drive.sleeper)
    return last_response


def _probe_owner_folder_healthy(drive: DriveStorage, owner_folder_id: str | None) -> bool:
    """Distinguish real 404 (file gone) from credential/permission loss 404."""
    if not owner_folder_id:
        return False
    try:
        resp = _drive_request_with_backoff(
            drive,
            "GET",
            drive.base_url + "/files/" + quote(owner_folder_id, safe=""),
            params={"fields": "id,trashed,mimeType"},
            max_attempts=2,
        )
        if resp is None or resp.status_code != 200:
            return False
        payload = drive._json(resp)
        return payload.get("id") == owner_folder_id and payload.get("trashed") is not True
    except Exception:
        return False


def _probe_drive_file_state(
    drive: DriveStorage,
    file_id: str,
    *,
    owner_folder_id: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Inspect real remote state of a Drive file for reconciliation.

    Returns one of:
    - ("active", meta): file exists and trashed=False
    - ("trashed", meta): file exists and trashed=True
    - ("deleted", None): 404 confirmed while credentials and owner_folder_id are healthy
    - ("uncertain", None): transport/5xx error or 404 with unhealthy owner_folder_id
    """
    try:
        resp = _drive_request_with_backoff(
            drive,
            "GET",
            drive.base_url + "/files/" + quote(file_id, safe=""),
            params={
                "fields": "id,name,mimeType,size,quotaBytesUsed,trashed,explicitlyTrashed,parents,ownedByMe,capabilities(canDelete,canUntrash)",
            },
            max_attempts=2,
        )
    except (DriveError, GoogleError, Exception):
        return "uncertain", None

    if resp is None:
        return "uncertain", None
    if resp.status_code == 200:
        try:
            meta = drive._json(resp)
        except DriveError:
            return "uncertain", None
        if meta.get("trashed") is True:
            return "trashed", meta
        return "active", meta
    if resp.status_code == 404:
        # Drive returns 404 both for deleted files AND for lost permissions/revoked access.
        if _probe_owner_folder_healthy(drive, owner_folder_id):
            return "deleted", None
        return "uncertain", None
    return "uncertain", None


def _verify_parent_chain_under_folder(
    drive: DriveStorage,
    file_meta: dict[str, Any],
    target_root_folder_id: str,
    *,
    max_depth: int = 16,
) -> tuple[bool, str]:
    """Walk parent IDs upward on Drive to verify file_meta lives inside target_root_folder_id."""
    if not target_root_folder_id:
        return False, ""
    parents = [p for p in (file_meta.get("parents") or []) if isinstance(p, str) and p]
    if not parents:
        return False, ""
    visited: set[str] = set()
    queue: list[tuple[str, list[str]]] = [(pid, []) for pid in parents]
    while queue:
        current, trail = queue.pop(0)
        if current == target_root_folder_id:
            parts = [*reversed(trail), str(file_meta.get("name") or file_meta.get("id") or "")]
            return True, "/".join(p for p in parts if p)
        if current in visited or len(trail) >= max_depth:
            continue
        visited.add(current)
        try:
            resp = _drive_request_with_backoff(
                drive,
                "GET",
                drive.base_url + "/files/" + quote(current, safe=""),
                params={"fields": "id,name,parents"},
                max_attempts=2,
            )
        except (DriveError, GoogleError):
            continue
        if resp is None or resp.status_code != 200:
            continue
        try:
            parent_meta = drive._json(resp)
        except DriveError:
            continue
        pname = str(parent_meta.get("name") or "")
        for gp in parent_meta.get("parents") or []:
            if isinstance(gp, str) and gp and gp not in visited:
                queue.append((gp, [*trail, pname]))
    return False, ""


# ---------------------------------------------------------------------------
# 3-State Model Reference Analysis (Spec Section 3.4)
# ---------------------------------------------------------------------------


def _extract_model_hits_from_inspect(inspect_result: dict[str, Any]) -> tuple[set[str], bool]:
    """Capture ALL matched model IDs from inspect_workflow (including resolved_candidate.id and single-candidate hits)."""
    hit_ids: set[str] = set()
    has_manual_review = False
    for dep in inspect_result.get("dependencies") or []:
        if not isinstance(dep, dict):
            continue
        status = dep.get("status")
        if status == "manual_review":
            has_manual_review = True
        if status == "matched" and isinstance(dep.get("model_id"), str) and dep["model_id"]:
            hit_ids.add(dep["model_id"])
        resolved = dep.get("resolved_candidate")
        if isinstance(resolved, dict) and isinstance(resolved.get("id"), str) and resolved["id"]:
            hit_ids.add(resolved["id"])
        candidates = dep.get("candidates")
        if isinstance(candidates, list) and len(candidates) == 1:
            c0 = candidates[0]
            if isinstance(c0, dict) and isinstance(c0.get("id"), str) and c0["id"]:
                hit_ids.add(c0["id"])
    return hit_ids, has_manual_review


def analyze_model_references(
    repo,
    owner_id: str,
    *,
    account_id: str | None = None,
    models: list[dict[str, Any]] | None = None,
    drive: DriveStorage | None = None,
    workflow_docs: list[dict[str, Any]] | None = None,
    force_refresh: bool = False,
    vault: Any = None,
    reader: Any = None,
) -> dict[str, Any]:
    """Compute 3-state model reference status (referenced | unreferenced | unknown).

    Covers canvas (``comfy``), archived (``archived``), and API/bound (``warmup``) workflows
    across both plaintext and ``.cgsenc`` v1 encrypted containers.
    Never treats incomplete/failed/missing-key/corrupt/conflicted workflow scans or manual_review
    nodes as 'unreferenced'.
    """
    if models is None:
        lib = ModelLibrary(repo, owner_id)
        try:
            models = lib.models()
        finally:
            lib.close()

    models_digest = digest(
        sorted(
            (
                str(m.get("id") or ""),
                str(m.get("state") or ""),
                str(m.get("model_type") or ""),
                str(m.get("filename") or ""),
                str(m.get("relative_path") or ""),
                str(m.get("sha256") or ""),
            )
            for m in models
        )
    )

    active_refs: dict[str, list[dict[str, Any]]] = {str(m["id"]): [] for m in models if m.get("id")}
    archived_refs: dict[str, list[dict[str, Any]]] = {str(m["id"]): [] for m in models if m.get("id")}
    failed_workflows: list[dict[str, str]] = []
    missing_key_workflows: list[dict[str, Any]] = []
    corrupt_workflows: list[dict[str, Any]] = []
    conflict_workflows: list[dict[str, Any]] = []
    manual_review_workflows: list[str] = []
    scan_truncated = False
    scan_error: str | None = None
    scanned_workflow_count = 0

    # Stage 2: protect base models / LoRAs referenced by active/resumable train_runs & active fizgig_sessions
    training_ref_pairs: list[tuple[str, dict[str, Any]]] = []
    if hasattr(repo, "store"):
        from .train_repository import TrainRepository

        training_ref_pairs = TrainRepository(repo.store).list_referenced_base_model_refs(owner_id)
        for mid, ref_entry in training_ref_pairs:
            if mid in active_refs:
                active_refs[mid].append(ref_entry)
    training_refs_digest = digest(
        sorted(
            (mid, str(ref.get("workflow_id") or ""), str(ref.get("source") or ""))
            for mid, ref in training_ref_pairs
        )
    )

    if workflow_docs is not None:
        # Direct injection path (used in tests or pre-loaded callers)
        for wf in workflow_docs:
            wf_path = str(wf.get("path") or wf.get("id") or "workflow.json")
            wf_source = str(wf.get("source") or "comfy")
            enc_status = str(wf.get("encryption_status") or "")
            if wf.get("conflict") or enc_status == "conflict":
                reason = str(wf.get("conflict_reason") or wf.get("parse_error") or "工作流存在明密文或路径冲突")
                conflict_workflows.append({"path": wf_path, "source": wf_source, "reason": reason})
                failed_workflows.append({"path": wf_path, "reason": reason})
                continue
            if wf.get("missing_key") or enc_status == "missing_key":
                kid = wf.get("key_id")
                reason = str(
                    wf.get("parse_error")
                    or (f"缺少加密工作流解密密钥（指纹 {str(kid)[:12]}）" if kid else "缺少加密工作流解密密钥")
                )
                missing_key_workflows.append({"path": wf_path, "source": wf_source, "key_id": kid, "reason": reason})
                failed_workflows.append({"path": wf_path, "reason": reason})
                continue
            if wf.get("readable") is False or (
                wf.get("encrypted") and enc_status not in {"", "ok", "plaintext"}
            ):
                reason = str(wf.get("parse_error") or f"加密工作流不可读（{enc_status or 'corrupt'}）")
                corrupt_workflows.append({"path": wf_path, "source": wf_source, "status": enc_status or "corrupt", "reason": reason})
                failed_workflows.append({"path": wf_path, "reason": reason})
                continue
            if wf.get("parse_error"):
                failed_workflows.append({"path": wf_path, "reason": str(wf["parse_error"])})
                continue
            payload = wf.get("payload")
            if not isinstance(payload, dict):
                failed_workflows.append({"path": wf_path, "reason": "工作流 JSON 格式无效"})
                continue
            try:
                inspected = model_dependencies.inspect_workflow(payload, models)
            except Exception as exc:
                failed_workflows.append({"path": wf_path, "reason": str(exc)[:160]})
                continue
            scanned_workflow_count += 1
            hits, has_manual = _extract_model_hits_from_inspect(inspected)
            if has_manual and wf_source != "archived":
                manual_review_workflows.append(wf_path)
            ref_entry = {
                "workflow_id": str(wf.get("id") or wf_path),
                "source": wf_source,
                "path": wf_path,
            }
            target_map = archived_refs if wf_source == "archived" else active_refs
            for mid in hits:
                if mid in target_map:
                    target_map[mid].append(ref_entry)
    else:
        from . import drive_crypto, native_workspace
        from .drive_encrypted_reader import (
            STATUS_MISSING_KEY,
            EncryptedObjectUnavailableError,
            EncryptedReaderError,
        )

        resolved_account_id: str | None = None
        if drive is not None:
            resolved_account_id = drive.account_id
            storage = drive
            owns_storage = False
        else:
            try:
                resolved_account_id, alias, _ = drive_usage.resolve_explicit_drive_account(
                    repo, owner_id, account_id
                )
            except APIError as exc:
                scan_error = exc.message
                storage = None
                owns_storage = False
            else:
                if resolved_account_id is None and alias is None:
                    scan_error = "尚未连接 Google Drive，无法扫描工作流引用"
                    storage = None
                    owns_storage = False
                else:
                    storage = DriveStorage(
                        {"id": "model-refs", "owner_id": owner_id},
                        repo,
                        account_id=resolved_account_id,
                    )
                    owns_storage = True

        if storage is not None:
            try:
                owner_folder = drive_usage._find_owner_folder_readonly(storage, owner_id)
                resolved_subdir = native_drive_subdir()
                scope = native_workspace._workspace_vault_scope(owner_id, resolved_account_id, resolved_subdir)
                vault_sig = native_workspace._vault_cache_signature(
                    repo, owner_id, resolved_account_id, resolved_subdir
                )
                enc_reader = (
                    reader
                    if reader is not None
                    else native_workspace._get_workspace_encrypted_reader(vault=vault)
                )
                if owner_folder:
                    children_map, scan_truncated = drive_usage._bulk_list_app_entries(storage)
                    native_comfy = native_workspace._tree_find_child(
                        children_map, owner_folder, resolved_subdir, is_folder=True
                    )
                    wdrive = native_workspace._WorkspaceDrive(storage, owner_id, native_subdir=resolved_subdir)
                    tasks: list[tuple[str, Any]] = []
                    digest_entries: list[tuple[Any, ...]] = []
                    if native_comfy:
                        nc_id = native_comfy["id"]
                        for src in ("comfy", "archived", "warmup"):
                            view = native_workspace.build_workflow_logical_view(
                                wdrive,
                                scope,
                                source=src,
                                nc_fid=nc_id,
                                children_map=children_map,
                                reader=enc_reader,
                                vault=vault,
                            )
                            for iso in view.isolated:
                                iso_status = str(iso.get("encryption_status") or "corrupt")
                                iso_path = str(iso.get("name") or iso.get("file_id") or "")
                                iso_kid = iso.get("key_id")
                                iso_reason = str(iso.get("reason") or f"加密工作流不可读（{iso_status}）")
                                digest_entries.append(("iso", src, str(iso.get("file_id") or ""), iso_status, str(iso_kid or "")))
                                if iso_status == STATUS_MISSING_KEY:
                                    missing_key_workflows.append(
                                        {"path": iso_path, "source": src, "file_id": iso.get("file_id"), "key_id": iso_kid, "reason": iso_reason}
                                    )
                                else:
                                    corrupt_workflows.append(
                                        {"path": iso_path, "source": src, "file_id": iso.get("file_id"), "status": iso_status, "reason": iso_reason}
                                    )
                                failed_workflows.append({"path": iso_path, "reason": iso_reason})
                            for res_conf in view.reserved_conflicts:
                                cpath = str(res_conf.get("reserved_path") or res_conf.get("name") or res_conf.get("file_id") or "")
                                creason = str(res_conf.get("reason") or "存在受管加密保留目录重名冲突")
                                digest_entries.append(("res_conf", src, str(res_conf.get("file_id") or ""), cpath))
                                conflict_workflows.append({"path": cpath, "source": src, "reason": creason})
                                failed_workflows.append({"path": cpath, "reason": creason})
                            seen_conflict_paths: set[str] = set()
                            for entry in view.entries:
                                digest_entries.append(
                                    (
                                        "entry",
                                        src,
                                        entry.file_id,
                                        entry.relpath,
                                        entry.remote_version,
                                        int(entry.size_bytes or 0),
                                        bool(entry.encrypted),
                                        str(entry.key_id or ""),
                                        entry.encryption_status,
                                        bool(entry.conflict),
                                    )
                                )
                                if entry.conflict:
                                    seen_conflict_paths.add(entry.relpath)
                                    creason = f"工作流存在明密文或路径冲突（{entry.conflict_reason}）"
                                    conflict_workflows.append({"path": entry.relpath, "source": src, "reason": creason})
                                    failed_workflows.append({"path": entry.relpath, "reason": creason})
                                    continue
                                if not entry.readable:
                                    if entry.encryption_status == STATUS_MISSING_KEY:
                                        reason = (
                                            f"缺少加密工作流解密密钥（指纹 {entry.key_id[:12]}）"
                                            if entry.key_id
                                            else "缺少加密工作流解密密钥"
                                        )
                                        missing_key_workflows.append(
                                            {"path": entry.relpath, "source": src, "file_id": entry.file_id, "key_id": entry.key_id, "reason": reason}
                                        )
                                    else:
                                        reason = f"加密工作流不可读（{entry.encryption_status}）"
                                        corrupt_workflows.append(
                                            {"path": entry.relpath, "source": src, "file_id": entry.file_id, "status": entry.encryption_status, "reason": reason}
                                        )
                                    failed_workflows.append({"path": entry.relpath, "reason": reason})
                                    continue
                                tasks.append((src, entry))
                            for conf in view.conflicts:
                                cpath = str(conf.get("path") or "")
                                if cpath in seen_conflict_paths:
                                    continue
                                creason = str(conf.get("reason") or "工作流存在明密文或路径冲突")
                                digest_entries.append(("conf", src, cpath, creason))
                                conflict_workflows.append({"path": cpath, "source": src, "reason": creason})
                                failed_workflows.append({"path": cpath, "reason": creason})

                    wf_digest = digest(sorted(digest_entries))
                    cache_key = (
                        owner_id,
                        str(resolved_account_id or "default"),
                        wf_digest,
                        models_digest,
                        training_refs_digest,
                        resolved_subdir,
                        vault_sig,
                    )
                    if not force_refresh and not scan_truncated and vault is None and reader is None:
                        with _REF_CACHE_LOCK:
                            cached = _REF_CACHE.get(cache_key)
                            if cached is not None:
                                return cached

                    def _inspect_one(pair: tuple[str, Any]):
                        src, entry = pair
                        try:
                            if entry.encrypted:
                                _, raw_plain = enc_reader.read_decrypted_bytes(
                                    storage,
                                    scope,
                                    entry.remote_meta or entry.file_id,
                                    max_bytes=native_workspace.MAX_WORKFLOW_JSON_BYTES,
                                    parent_relpath=entry.parent_relpath or native_workspace._WORKFLOW_ENC_PARENT_RELPATH[src],
                                    expected_category=entry.category,
                                    use_cache=True,
                                )
                                try:
                                    doc = json.loads(raw_plain.decode("utf-8"))
                                except (UnicodeDecodeError, ValueError) as exc:
                                    raise ValueError("加密工作流 JSON 解析失败") from exc
                                if not isinstance(doc, dict):
                                    raise ValueError("加密工作流 JSON 格式无效")
                            else:
                                doc = wdrive.download_json(
                                    entry.file_id,
                                    max_bytes=native_workspace.MAX_WORKFLOW_JSON_BYTES,
                                    known_size=entry.size_bytes,
                                )
                            inspected = model_dependencies.inspect_workflow(doc, models)
                            hits, has_manual = _extract_model_hits_from_inspect(inspected)
                            return src, entry, hits, has_manual, None, None, None
                        except EncryptedObjectUnavailableError as exc:
                            return src, entry, set(), False, f"加密工作流不可读（{exc.status}）：{exc.reason}", exc.status, exc.key_id
                        except (EncryptedReaderError, drive_crypto.DriveCryptoError) as exc:
                            return src, entry, set(), False, f"加密工作流验解失败：{exc}", "corrupt", entry.key_id
                        except APIError as exc:
                            return src, entry, set(), False, exc.message, "parse_error", entry.key_id
                        except Exception as exc:
                            return src, entry, set(), False, str(exc)[:160], "parse_error", entry.key_id

                    if tasks:
                        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(tasks))) as pool:
                            for src, entry, hits, has_manual, err, err_kind, err_kid in pool.map(_inspect_one, tasks):
                                wf_path = str(entry.relpath or entry.file_id or "")
                                if err:
                                    if err_kind == STATUS_MISSING_KEY:
                                        missing_key_workflows.append(
                                            {"path": wf_path, "source": src, "file_id": entry.file_id, "key_id": err_kid, "reason": err}
                                        )
                                    elif err_kind and err_kind != "parse_error":
                                        corrupt_workflows.append(
                                            {"path": wf_path, "source": src, "file_id": entry.file_id, "status": err_kind, "reason": err}
                                        )
                                    failed_workflows.append({"path": wf_path, "reason": err})
                                    continue
                                scanned_workflow_count += 1
                                if has_manual and src != "archived":
                                    manual_review_workflows.append(wf_path)
                                ref_entry = {
                                    "workflow_id": str(entry.file_id or wf_path),
                                    "source": src,
                                    "path": wf_path,
                                    **({"encrypted": True} if entry.encrypted else {}),
                                }
                                target_map = archived_refs if src == "archived" else active_refs
                                for mid in hits:
                                    if mid in target_map:
                                        target_map[mid].append(ref_entry)

                    result = _build_reference_result(
                        models=models,
                        active_refs=active_refs,
                        archived_refs=archived_refs,
                        scanned_workflow_count=scanned_workflow_count,
                        scan_truncated=scan_truncated,
                        scan_error=scan_error,
                        failed_workflows=failed_workflows,
                        manual_review_workflows=manual_review_workflows,
                        missing_key_workflows=missing_key_workflows,
                        corrupt_workflows=corrupt_workflows,
                        conflict_workflows=conflict_workflows,
                    )
                    if not scan_truncated and not scan_error and vault is None and reader is None:
                        with _REF_CACHE_LOCK:
                            if len(_REF_CACHE) >= _REF_CACHE_MAX_ENTRIES:
                                _REF_CACHE.pop(next(iter(_REF_CACHE)))
                            _REF_CACHE[cache_key] = result
                    return result
            except (DriveError, GoogleError) as exc:
                scan_error = f"扫描 Drive 工作流失败：{str(exc)[:160]}"
            finally:
                if owns_storage and storage._owns_client:
                    storage.client.close()

    return _build_reference_result(
        models=models,
        active_refs=active_refs,
        archived_refs=archived_refs,
        scanned_workflow_count=scanned_workflow_count,
        scan_truncated=scan_truncated,
        scan_error=scan_error,
        failed_workflows=failed_workflows,
        manual_review_workflows=manual_review_workflows,
        missing_key_workflows=missing_key_workflows,
        corrupt_workflows=corrupt_workflows,
        conflict_workflows=conflict_workflows,
    )


def _build_reference_result(
    *,
    models: list[dict[str, Any]],
    active_refs: dict[str, list[dict[str, Any]]],
    archived_refs: dict[str, list[dict[str, Any]]],
    scanned_workflow_count: int,
    scan_truncated: bool,
    scan_error: str | None,
    failed_workflows: list[dict[str, str]],
    manual_review_workflows: list[str],
    missing_key_workflows: list[dict[str, Any]] | None = None,
    corrupt_workflows: list[dict[str, Any]] | None = None,
    conflict_workflows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    missing_list = list(missing_key_workflows or [])
    corrupt_list = list(corrupt_workflows or [])
    conflict_list = list(conflict_workflows or [])
    missing_key_ids = sorted(
        {
            str(item["key_id"])
            for item in missing_list
            if isinstance(item.get("key_id"), str) and item["key_id"]
        }
    )

    unknown_reasons: list[str] = []
    if scan_error:
        unknown_reasons.append(scan_error)
    if scan_truncated:
        unknown_reasons.append("Drive 目录扫描达到分页上限，可能存在未遍历工作流")
    if missing_list:
        kid_hint = (
            f"（指纹：{', '.join(kid[:12] for kid in missing_key_ids[:3])}）"
            if missing_key_ids
            else ""
        )
        unknown_reasons.append(f"{len(missing_list)} 个加密工作流缺少解密密钥{kid_hint}")
    if conflict_list:
        unknown_reasons.append(f"{len(conflict_list)} 个工作流存在明密文或保留目录冲突")
    if corrupt_list:
        unknown_reasons.append(f"{len(corrupt_list)} 个加密工作流损坏或不可读")
    other_failed_count = max(0, len(failed_workflows) - len(missing_list) - len(conflict_list) - len(corrupt_list))
    if other_failed_count > 0:
        unknown_reasons.append(f"{other_failed_count} 个工作流解析失败或超出大小上限")
    elif failed_workflows and not (missing_list or conflict_list or corrupt_list):
        unknown_reasons.append(f"{len(failed_workflows)} 个工作流解析失败或超出大小上限")
    if manual_review_workflows:
        unknown_reasons.append(f"{len(manual_review_workflows)} 个活跃工作流包含无法自动解析的自定义加载节点")

    scan_complete = len(unknown_reasons) == 0
    reference_analysis_incomplete = not scan_complete
    unknown_reason = "；".join(unknown_reasons) if unknown_reasons else None

    by_model: dict[str, dict[str, Any]] = {}
    for m in models:
        mid = str(m.get("id") or "")
        if not mid:
            continue
        act = active_refs.get(mid, [])
        arc = archived_refs.get(mid, [])
        if act:
            state = "referenced"
            reason = None
        elif scan_complete:
            state = "unreferenced"
            reason = None
        else:
            state = "unknown"
            reason = unknown_reason
        by_model[mid] = {
            "reference_state": state,
            "reference_count": len(act),
            "active_references": act,
            "archived_references": arc,
            "reference_unknown_reason": reason,
        }

    return {
        "scan_complete": scan_complete,
        "reference_analysis_incomplete": reference_analysis_incomplete,
        "unknown_reason": unknown_reason,
        "incomplete_reasons": unknown_reasons,
        "scanned_workflow_count": scanned_workflow_count,
        "truncated": scan_truncated,
        "failed_workflows": failed_workflows,
        "manual_review_workflows": manual_review_workflows,
        "missing_key_ids": missing_key_ids,
        "missing_key_workflows": missing_list,
        "corrupt_workflows": corrupt_list,
        "conflict_workflows": conflict_list,
        "by_model": by_model,
    }


# ---------------------------------------------------------------------------
# External Source Reachability & Runtime Protection Checks
# ---------------------------------------------------------------------------


def _active_model_download_ids(repo, owner_id: str) -> set[str]:
    return {
        str(t.get("model_id"))
        for t in repo.list("model_downloads", owner_id)
        if t.get("state") in ACTIVE_MODEL_DOWNLOAD_STATES and t.get("model_id")
    }


def _has_active_native_runtime_or_jobs(repo, owner_id: str) -> tuple[bool, str | None]:
    for inst in repo.list("instances", owner_id):
        if inst.get("runtime_deleted"):
            continue
        if inst.get("instance_pool") == "native" and str(inst.get("state") or "").lower() in _ACTIVE_INSTANCE_STATES:
            return True, "当前存在运行中的原生 ComfyUI 实例"
    for job in repo.list("jobs", owner_id):
        if str(job.get("state") or "").lower() in _ACTIVE_JOB_STATES:
            return True, "当前存在排队或运行中的创作/准备任务"
    return False, None


def _model_source_url(model: dict[str, Any]) -> str | None:
    ext = external_source(model)
    if isinstance(ext, dict) and ext.get("url"):
        return str(ext["url"])
    for key in ("original_source_url", "source_url", "download_url"):
        val = model.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def verify_model_external_source(lib: ModelLibrary, model: dict[str, Any]) -> tuple[bool, str | None]:
    """Lightweight metadata/range reachability check (never downloads weight body)."""
    ext = external_source(model)
    url = _model_source_url(model)
    if not url:
        return False, "该模型没有有效的外部下载源（Hugging Face / Civitai / 直链）"

    source = str((ext.get("source") if isinstance(ext, dict) else None) or model.get("source") or "").lower()
    expected_size = model.get("size") or model.get("expected_size")
    expected_sha = str(model.get("sha256") or model.get("expected_sha256") or "").strip().lower()

    try:
        if (
            source in {"huggingface", "civitai", "civitai_red"}
            or "huggingface.co" in url
            or "civitai.com" in url
            or "civitai.red" in url
        ):
            files = Sources(lib.http).resolve({"url": url, "model_type": model.get("model_type")})
            if not files:
                return False, "外部下载源未找到对应权重文件（可能已删除或私有化）"
            target_name = str(model.get("filename") or "").lower()
            matched = next(
                (f for f in files if str(f.get("filename") or "").lower() == target_name),
                files[0] if len(files) == 1 else None,
            )
            if matched is None:
                return False, "外部下载源中未匹配到同名模型文件"
            remote_size = matched.get("expected_size") or matched.get("size")
            if expected_size and remote_size and int(remote_size) != int(expected_size):
                return False, "外部源与当前 Drive 权重文件大小不一致，已禁止卸载"
            remote_sha = str(matched.get("expected_sha256") or matched.get("sha256") or "").strip().lower()
            if expected_sha and remote_sha and remote_sha != expected_sha:
                return False, "外部源与当前 Drive 权重校验和不一致，已禁止卸载"
            return True, None

        probe = lib.http.probe_range(url)
        if not isinstance(probe, dict) or not probe:
            return False, "外部直链探测失败（可能已失效或返回 404/403）"
        status_code = probe.get("status_code")
        if status_code not in {200, 206}:
            return False, f"外部直链不可取回（HTTP {status_code or '未知'}），已禁止卸载"
        content_type = str(probe.get("content_type") or "").split(";", 1)[0].strip().lower()
        if content_type in {"text/html", "application/xhtml+xml"}:
            return False, "外部直链返回 HTML 页面而非权重文件，已禁止卸载"
        remote_size: int | None = None
        content_range = str(probe.get("content_range") or "").strip()
        if "/" in content_range:
            total_part = content_range.rsplit("/", 1)[-1].strip()
            if total_part.isdigit():
                remote_size = int(total_part)
        if remote_size is None and status_code == 200:
            raw_cl = str(probe.get("content_length") or "").strip()
            if raw_cl.isdigit():
                remote_size = int(raw_cl)
        if remote_size is None:
            fallback_size = probe.get("total_size") or probe.get("size")
            if fallback_size is not None and str(fallback_size).isdigit():
                remote_size = int(fallback_size)
        if expected_size and remote_size and int(remote_size) != int(expected_size):
            return False, "外部直链文件大小与当前记录不一致，已禁止卸载"
        return True, None
    except ModelError as exc:
        return False, f"外部下载源不可取回：{str(exc)[:140]}"
    except Exception as exc:
        return False, f"外部下载源探测失败：{str(exc)[:140]}"


def evaluate_model_offload_eligibility(
    model: dict[str, Any],
    *,
    all_models: list[dict[str, Any]],
    active_download_ids: set[str],
    selected_ids: set[str] | None = None,
) -> tuple[bool, str | None]:
    mid = str(model.get("id") or "")
    if model.get("state") != "ready":
        return False, f"模型当前状态为 {model.get('state')}，仅 ready 状态可转云端引用"
    did = model.get("drive_file_id")
    if not did:
        return False, "模型尚未写入 Google Drive"
    if not model.get("managed_file"):
        return False, "非托管外部导入模型，不支持通过治理中心删除 Drive 物理文件"
    if mid in active_download_ids:
        return False, "模型存在活跃下载或校验任务，请先取消后再操作"
    if not _model_source_url(model):
        return False, "缺少外部下载来源，卸载将导致无法重新取回"
    sharers = [
        m for m in all_models
        if m.get("id") != mid and m.get("drive_file_id") == did
    ]
    if sharers:
        if selected_ids is None or any(str(s.get("id")) not in selected_ids for s in sharers):
            return False, "存在其他模型库条目共享同一 Drive 物理文件，请先执行「模型库去重」或一并选中共享条目"
    return True, None


# ---------------------------------------------------------------------------
# Model Storage Governance View (GET /api/gpu/storage/drive/models)
# ---------------------------------------------------------------------------


def list_models_governance(
    repo,
    owner_id: str,
    *,
    account_id: str | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    resolved_account_id, account_alias, _ = drive_usage.resolve_explicit_drive_account(
        repo, owner_id, account_id
    )
    if resolved_account_id is None and account_alias is None:
        return {
            "connected": False,
            "account_id": None,
            "account_alias": None,
            "reference_scan": {
                "scan_complete": False,
                "reference_analysis_incomplete": True,
                "unknown_reason": "尚未连接 Google Drive",
                "incomplete_reasons": ["尚未连接 Google Drive"],
                "missing_key_ids": [],
                "missing_key_count": 0,
                "corrupt_count": 0,
                "conflict_count": 0,
            },
            "models": [],
            "models_other": [],
            "summary": {
                "total_models": 0,
                "on_drive_count": 0,
                "on_drive_bytes": 0,
                "remote_only_count": 0,
                "unreferenced_count": 0,
                "unreferenced_bytes": 0,
                "unknown_ref_count": 0,
                "offloadable_count": 0,
                "offloadable_bytes": 0,
                "models_other_count": 0,
                "models_other_bytes": 0,
            },
        }

    usage_report = drive_usage.collect_drive_usage(
        repo,
        owner_id,
        force_refresh=refresh,
        account_id=resolved_account_id,
        strict_account=True,
    )
    details = usage_report.get("details") if isinstance(usage_report.get("details"), dict) else {}
    models_other = list(details.get("models_other") or [])

    lib = ModelLibrary(repo, owner_id)
    try:
        all_models = lib.models()
    finally:
        lib.close()

    from .accounts import AccountService

    default_acct = AccountService.default_account_id(owner_id)
    scoped_models = [
        m
        for m in all_models
        if not m.get("drive_file_id")
        or not resolved_account_id
        or (m.get("drive_account_id") or default_acct) == resolved_account_id
    ]
    ref_analysis = analyze_model_references(
        repo,
        owner_id,
        account_id=resolved_account_id,
        models=all_models,
        force_refresh=refresh,
    )
    ref_by_model = ref_analysis.get("by_model") or {}
    active_downloads = _active_model_download_ids(repo, owner_id)
    runtime_active, runtime_reason = _has_active_native_runtime_or_jobs(repo, owner_id)

    items: list[dict[str, Any]] = []
    for m in scoped_models:
        mid = str(m["id"])
        ref_info = ref_by_model.get(mid) or {
            "reference_state": "unknown",
            "reference_count": 0,
            "active_references": [],
            "archived_references": [],
            "reference_unknown_reason": ref_analysis.get("unknown_reason"),
        }
        can_offload, blocked_reason = evaluate_model_offload_eligibility(
            m,
            all_models=all_models,
            active_download_ids=active_downloads,
        )
        ext = external_source(m)
        items.append(
            {
                "id": mid,
                "display_name": m.get("display_name") or m.get("filename") or mid,
                "filename": m.get("filename"),
                "relative_path": m.get("relative_path") or m.get("filename"),
                "model_type": m.get("model_type"),
                "architecture": m.get("architecture"),
                "state": m.get("state"),
                "version": int(m.get("version") or 0),
                "size": int(m.get("size") or m.get("expected_size") or 0),
                "managed_file": bool(m.get("managed_file")),
                "drive_file_id": m.get("drive_file_id"),
                "drive_account_id": m.get("drive_account_id") or resolved_account_id,
                "external_source": ext,
                "has_external_source": bool(_model_source_url(m)),
                "reference_state": ref_info["reference_state"],
                "reference_count": int(ref_info["reference_count"]),
                "active_references": ref_info["active_references"],
                "archived_references": ref_info["archived_references"],
                "reference_unknown_reason": ref_info.get("reference_unknown_reason"),
                "can_offload_remote": can_offload,
                "offload_blocked_reason": blocked_reason,
                "active_download": mid in active_downloads,
                "created_at": m.get("created_at"),
            }
        )

    items.sort(key=lambda x: (-int(x["size"]), str(x["display_name"]).lower()))

    on_drive = [i for i in items if i.get("drive_file_id")]
    unreferenced_on_drive = [i for i in on_drive if i["reference_state"] == "unreferenced"]
    offloadable = [i for i in on_drive if i["can_offload_remote"]]
    summary = {
        "total_models": len(items),
        "on_drive_count": len(on_drive),
        "on_drive_bytes": sum(int(i["size"]) for i in on_drive),
        "remote_only_count": sum(1 for i in items if i["state"] == "remote_only"),
        "unreferenced_count": len(unreferenced_on_drive),
        "unreferenced_bytes": sum(int(i["size"]) for i in unreferenced_on_drive),
        "unknown_ref_count": sum(1 for i in on_drive if i["reference_state"] == "unknown"),
        "offloadable_count": len(offloadable),
        "offloadable_bytes": sum(int(i["size"]) for i in offloadable),
        "models_other_count": len(models_other),
        "models_other_bytes": sum(int(i.get("size") or 0) for i in models_other),
        "runtime_active": runtime_active,
        "runtime_warning": runtime_reason,
    }

    return {
        "connected": True,
        "account_id": resolved_account_id,
        "account_alias": account_alias,
        "scanned_at": usage_report.get("scanned_at") or usage_report.get("cached_at"),
        "reference_scan": {
            "scan_complete": bool(ref_analysis.get("scan_complete")),
            "reference_analysis_incomplete": bool(
                ref_analysis.get("reference_analysis_incomplete", not ref_analysis.get("scan_complete"))
            ),
            "unknown_reason": ref_analysis.get("unknown_reason"),
            "incomplete_reasons": ref_analysis.get("incomplete_reasons") or [],
            "scanned_workflow_count": int(ref_analysis.get("scanned_workflow_count") or 0),
            "truncated": bool(ref_analysis.get("truncated")),
            "failed_workflows": ref_analysis.get("failed_workflows") or [],
            "manual_review_workflows": ref_analysis.get("manual_review_workflows") or [],
            "missing_key_ids": ref_analysis.get("missing_key_ids") or [],
            "missing_key_count": len(ref_analysis.get("missing_key_workflows") or []),
            "corrupt_count": len(ref_analysis.get("corrupt_workflows") or []),
            "conflict_count": len(ref_analysis.get("conflict_workflows") or []),
            "missing_key_workflows": ref_analysis.get("missing_key_workflows") or [],
            "corrupt_workflows": ref_analysis.get("corrupt_workflows") or [],
            "conflict_workflows": ref_analysis.get("conflict_workflows") or [],
        },
        "models": items,
        "models_other": models_other,
        "summary": summary,
    }


def list_misc_governance(
    repo,
    owner_id: str,
    *,
    account_id: str | None = None,
    refresh: bool = False,
    drive: DriveStorage | None = None,
) -> dict[str, Any]:
    """Return native-comfy/input/ (with online protection status), studio_other subdirs, and env-cache/plugins summary."""
    if drive is not None:
        resolved_account_id = drive.account_id
        account_alias = resolved_account_id or "默认 Drive 账号"
    else:
        resolved_account_id, account_alias, _ = drive_usage.resolve_explicit_drive_account(
            repo, owner_id, account_id
        )
        if resolved_account_id is None and account_alias is None:
            return {
                "connected": False,
                "account_id": None,
                "account_alias": None,
                "scanned_at": None,
                "runtime_active": False,
                "runtime_protection_reason": None,
                "native_input": {"total_count": 0, "total_bytes": 0, "items": []},
                "studio_other": {"total_count": 0, "total_bytes": 0, "by_subdir": [], "items": []},
                "env_cache": {"count": 0, "bytes": 0},
                "plugins": {"count": 0, "bytes": 0},
                "migration_staging": {"count": 0, "bytes": 0, "quota_bytes": 0},
            }

    usage_report = drive_usage.collect_drive_usage(
        repo,
        owner_id,
        force_refresh=refresh,
        drive=drive,
        account_id=resolved_account_id,
        strict_account=True,
    )
    details = usage_report.get("details") if isinstance(usage_report.get("details"), dict) else {}
    by_cat = {c["key"]: c for c in (usage_report.get("categories") or [])}
    native_input_items = list(details.get("native_input") or [])
    studio_other_items = list(details.get("studio_other") or [])
    runtime_active, runtime_reason = _has_active_native_runtime_or_jobs(repo, owner_id)

    subdirs: dict[str, dict[str, Any]] = {}
    for item in studio_other_items:
        top = str(item.get("top_dir") or "(根目录)")
        entry = subdirs.setdefault(top, {"sub_dir": top, "count": 0, "bytes": 0, "quota_bytes": 0})
        entry["count"] += 1
        entry["bytes"] += int(item.get("size") or 0)
        entry["quota_bytes"] += int(item.get("quota_bytes") or item.get("size") or 0)
    by_subdir = sorted(subdirs.values(), key=lambda s: (-int(s["bytes"]), s["sub_dir"]))

    env_cat = by_cat.get("native_env_cache") or {}
    plg_cat = by_cat.get("native_plugins") or {}

    return {
        "connected": bool(usage_report.get("connected")),
        "account_id": resolved_account_id,
        "account_alias": account_alias,
        "scanned_at": usage_report.get("scanned_at") or usage_report.get("cached_at"),
        "runtime_active": runtime_active,
        "runtime_protection_reason": runtime_reason,
        "native_input": {
            "total_count": len(native_input_items),
            "total_bytes": sum(int(i.get("size") or 0) for i in native_input_items),
            "items": native_input_items,
        },
        "studio_other": {
            "total_count": len(studio_other_items),
            "total_bytes": sum(int(i.get("size") or 0) for i in studio_other_items),
            "by_subdir": by_subdir,
            "items": studio_other_items,
        },
        "env_cache": {
            "count": int(env_cat.get("count") or 0),
            "bytes": int(env_cat.get("bytes") or 0),
            "quota_bytes": int(env_cat.get("quota_bytes") or env_cat.get("bytes") or 0),
        },
        "plugins": {
            "count": int(plg_cat.get("count") or 0),
            "bytes": int(plg_cat.get("bytes") or 0),
            "quota_bytes": int(plg_cat.get("quota_bytes") or plg_cat.get("bytes") or 0),
        },
        "migration_staging": dict(
            usage_report.get("migration_staging") or {"count": 0, "bytes": 0, "quota_bytes": 0}
        ),
    }


# ---------------------------------------------------------------------------
# Unified Preview Issuance (preview_id binding, TTL 10 min)
# ---------------------------------------------------------------------------


def _sweep_expired_previews(store, owner_id: str) -> None:
    now = utcnow()
    try:
        with store.db_lock():
            with store.Session.begin() as session:
                store.begin_immediate(session)
                rows = session.scalars(
                    select(DriveCleanupPreviewRow).where(
                        DriveCleanupPreviewRow.owner_id == owner_id,
                        DriveCleanupPreviewRow.state == "active",
                        DriveCleanupPreviewRow.expires_at < now,
                    )
                ).all()
                for row in rows:
                    row.state = "expired"
                    row.updated_at = now
    except Exception:
        pass


def preview_cleanup(
    repo,
    owner_id: str,
    *,
    account_id: str | None = None,
    action: str,
    delete_mode: str = "trash",
    params: dict[str, Any] | None = None,
    drive: DriveStorage | None = None,
    target_drive: DriveStorage | None = None,
    physical_account: bool = False,
    migration_job_id: str | None = None,
) -> dict[str, Any]:
    """Build and persist a strongly-bound preview_id freezing account, root, action, mode, and exact candidates."""
    params = dict(params or {})
    action = str(action or "").strip()
    delete_mode = str(delete_mode or "trash").strip().lower()
    if delete_mode not in VALID_DELETE_MODES:
        raise APIError("VALIDATION_ERROR", "delete_mode 必须为 trash 或 permanent", 422)

    store = _store_of(repo)
    owns_physical_drive = False
    scoped_mig_job_id = str(migration_job_id or "").strip() or None
    if scoped_mig_job_id is not None:
        if action != "trash_delete":
            raise APIError(
                "TRASH_SCOPE_RESTRICTED",
                "按迁移作业限域的永久删除仅允许使用 trash_delete，禁止 trash_empty 或其他动作",
                409,
            )
        physical_account = True

    if physical_account:
        resolved_account_id, account_alias, _ = drive_usage.resolve_physical_drive_account(
            repo, owner_id, account_id
        )
        if drive is not None:
            if str(getattr(drive, "account_id", "") or "") != resolved_account_id:
                raise APIError("PHYSICAL_ACCOUNT_CHANGED", "物理 Drive 客户端与目标源账号不匹配", 409)
        else:
            drive = DriveStorage.for_physical_account(repo, owner_id, resolved_account_id)
            owns_physical_drive = True
    elif drive is not None:
        resolved_account_id = drive.account_id
        account_alias = resolved_account_id or "默认 Drive 账号"
    else:
        resolved_account_id, account_alias, _ = drive_usage.resolve_explicit_drive_account(
            repo, owner_id, account_id
        )
        if resolved_account_id is None and account_alias is None:
            raise APIError("DRIVE_ACCOUNT_NOT_CONNECTED", "尚未连接 Google Drive 账号", 409)

    from . import drive_account_migration

    if scoped_mig_job_id is None:
        drive_account_migration.assert_no_active_account_migration(
            store, owner_id, account_id=resolved_account_id, operation="governance_cleanup"
        )
    else:
        drive_account_migration.require_migration_capability("permanent_delete_enabled")
        approved_mig_items = drive_account_migration.validate_migration_source_trash_candidates(
            store,
            owner_id,
            job_id=scoped_mig_job_id,
            requested_file_ids=params.get("file_ids"),
        )
        for item in approved_mig_items:
            if item["source_account_id"] != resolved_account_id:
                raise APIError(
                    "TRASH_SCOPE_RESTRICTED",
                    "请求清理的物理账号与迁移作业记录的源账号不一致，已拒绝",
                    409,
                )
        from .drive_account_migration_cleanup import assert_cleanup_workloads_idle

        if approved_mig_items:
            assert_cleanup_workloads_idle(
                repo,
                owner_id,
                source_account_id=resolved_account_id,
                target_account_id=str(approved_mig_items[0]["target_account_id"]),
                subdir=native_drive_subdir(),
                allow_job_id=scoped_mig_job_id,
            )
        params["file_ids"] = [item["old_file_id"] for item in approved_mig_items]

    _sweep_expired_previews(store, owner_id)

    candidates: list[dict[str, Any]] = []
    warnings: list[str] = []
    protected_skipped_count = 0
    extra_meta: dict[str, Any] = {}
    if physical_account:
        extra_meta["physical_account"] = True
    if scoped_mig_job_id is not None:
        extra_meta["migration_job_id"] = scoped_mig_job_id
    owner_folder_id: str | None = None

    resolved_subdir = native_drive_subdir()
    canary_mode = is_canary_drive_subdir(resolved_subdir)

    # Dispatch by action family
    if action in {"trash_empty", "trash_delete", "trash_restore"}:
        if action in {"trash_empty", "trash_delete"}:
            delete_mode = "permanent"
        else:
            delete_mode = "trash"  # restore does not delete
        report = drive_usage.collect_drive_usage(
            repo,
            owner_id,
            force_refresh=True if drive is not None else False,
            drive=drive,
            account_id=resolved_account_id,
            strict_account=True,
        )
        owner_folder_id = report.get("owner_folder_id")
        details = report.get("details") if isinstance(report.get("details"), dict) else {}
        raw_cleanable = list(details.get("trash_cleanable") or [])
        restricted = list(details.get("trash_restricted") or [])
        if canary_mode:
            canary_prefix = f"{resolved_subdir}/"
            cleanable = [
                item for item in raw_cleanable
                if str(item.get("path") or "").startswith(canary_prefix)
            ]
            canary_blocked = [
                item for item in raw_cleanable
                if not str(item.get("path") or "").startswith(canary_prefix)
            ]
            restricted.extend(canary_blocked)
        else:
            cleanable = raw_cleanable
        cleanable_by_id = {str(item["id"]): item for item in cleanable}
        restricted_by_id = {str(item["id"]): item for item in restricted}

        raw_ids = params.get("file_ids")
        if action == "trash_empty" and not raw_ids:
            selected = cleanable
        else:
            if not isinstance(raw_ids, list) or not raw_ids:
                raise APIError("VALIDATION_ERROR", "请至少指定一个回收站文件 ID", 422)
            selected = []
            for raw_fid in raw_ids:
                fid = str(raw_fid or "").strip()
                if fid in cleanable_by_id:
                    selected.append(cleanable_by_id[fid])
                elif fid in restricted_by_id:
                    protected_skipped_count += 1
                else:
                    protected_skipped_count += 1
            if not selected and protected_skipped_count > 0:
                raise APIError(
                    "TRASH_SCOPE_RESTRICTED",
                    "所选回收站项属于受限项（文件夹、隐式删除、无权删除或无法证明归属 AI-Studio 目录），已拒绝自动清理",
                    409,
                )

        if restricted:
            warnings.append(
                f"另有 {len(restricted)} 项受限回收站对象（文件夹、隐式删除或未验证归属）已自动排除，请前往 Google Drive 网页版处理。"
            )
        if action in {"trash_empty", "trash_delete"}:
            warnings.append("清空 Studio 回收站属于永久删除，立即释放 Google Drive 配额且不可恢复。")

        if scoped_mig_job_id is not None:
            from .drive_account_migration_cleanup import (
                _fetch_file_meta_safe,
                verify_migration_permanent_delete_candidate,
            )

            verified_selected: list[dict[str, Any]] = []
            rejection_reasons: list[str] = []
            for item in selected:
                fid_chk = str(item["id"])
                st_k, _, live_meta_a, _ = _fetch_file_meta_safe(drive, fid_chk)
                if st_k != "ok" or live_meta_a is None:
                    protected_skipped_count += 1
                    rejection_reasons.append("无法实时读取源盘回收站文件元数据")
                    continue
                ok_cand, rej_reason = verify_migration_permanent_delete_candidate(
                    repo,
                    owner_id,
                    migration_job_id=scoped_mig_job_id,
                    old_file_id=fid_chk,
                    live_source_meta=live_meta_a,
                    target_drive=target_drive,
                )
                if not ok_cand:
                    protected_skipped_count += 1
                    if rej_reason:
                        rejection_reasons.append(rej_reason)
                    continue
                verified_selected.append(item)
            if not verified_selected and protected_skipped_count > 0:
                detail = rejection_reasons[0] if rejection_reasons else "所选文件未通过迁移回收凭证或目标副本安全校验"
                raise APIError("TRASH_SCOPE_RESTRICTED", detail, 409)
            selected = verified_selected

        for item in selected:
            candidates.append(
                {
                    "target_id": str(item["id"]),
                    "drive_file_id": str(item["id"]),
                    "label": str(item.get("path") or item.get("name") or item["id"]),
                    "bytes": int(item.get("size") or 0),
                    "quota_bytes": int(item.get("quota_bytes") or item.get("size") or 0),
                    "md5": None,
                    "version": 0,
                    "proven_via": item.get("proven_via"),
                }
            )

    elif action in {"models_offload_remote", "models_delete"}:
        if canary_mode:
            raise APIError(
                "CANARY_MODELS_READONLY",
                f"Canary 隔离模式（{resolved_subdir}）下生产 models/ 目录严格只读，禁止修改或清理模型文件",
                403,
            )
        only_unreferenced = bool(params.get("only_unreferenced") or params.get("unreferenced_only"))
        raw_ids = params.get("model_ids")
        if not only_unreferenced and (not isinstance(raw_ids, list) or not raw_ids):
            raise APIError("VALIDATION_ERROR", "请至少指定一个模型 ID", 422)
        selected_ids = (
            list(dict.fromkeys(str(i).strip() for i in raw_ids if str(i).strip()))
            if isinstance(raw_ids, list)
            else []
        )

        report = drive_usage.collect_drive_usage(
            repo,
            owner_id,
            force_refresh=False,
            drive=drive,
            account_id=resolved_account_id,
            strict_account=True,
        )
        owner_folder_id = report.get("owner_folder_id")

        lib = ModelLibrary(repo, owner_id)
        try:
            all_models = lib.models()
            by_id = {str(m["id"]): m for m in all_models}
            active_downloads = _active_model_download_ids(repo, owner_id)
            runtime_active, runtime_reason = _has_active_native_runtime_or_jobs(repo, owner_id)
            confirm_references = bool(params.get("confirm_references"))
            ref_analysis = analyze_model_references(
                repo,
                owner_id,
                account_id=resolved_account_id,
                models=all_models,
                drive=drive,
            )
            ref_incomplete = bool(
                ref_analysis.get("reference_analysis_incomplete", not ref_analysis.get("scan_complete"))
            )
            if only_unreferenced and ref_incomplete:
                reason_text = ref_analysis.get("unknown_reason") or "存在缺钥、损坏、冲突或未完成索引的工作流"
                raise APIError(
                    "REFERENCE_ANALYSIS_INCOMPLETE",
                    f"工作流引用分析不完整（{reason_text}），已阻断基于「未引用」的模型自动清理",
                    409,
                )
            ref_by_model = ref_analysis.get("by_model") or {}
            from .accounts import AccountService

            default_acct = AccountService.default_account_id(owner_id)
            if only_unreferenced and not selected_ids:
                selected_ids = [
                    str(m["id"])
                    for m in all_models
                    if m.get("drive_file_id")
                    and (not resolved_account_id or str(m.get("drive_account_id") or default_acct or "") == str(resolved_account_id))
                    and (ref_by_model.get(str(m["id"])) or {}).get("reference_state") == "unreferenced"
                ]
            selected_id_set = set(selected_ids)

            blocked_details: list[dict[str, str]] = []
            for mid in selected_ids:
                row = by_id.get(mid)
                if not row:
                    protected_skipped_count += 1
                    blocked_details.append({"id": mid, "reason": "模型不存在"})
                    continue
                if resolved_account_id and row.get("drive_file_id"):
                    row_effective_acct = str(row.get("drive_account_id") or default_acct or "")
                    if row_effective_acct and row_effective_acct != str(resolved_account_id):
                        protected_skipped_count += 1
                        blocked_details.append({"id": mid, "reason": "模型物理文件属于其他 Google Drive 账号，请切换到对应账号操作"})
                        continue
                if mid in active_downloads:
                    protected_skipped_count += 1
                    blocked_details.append({"id": mid, "reason": "模型存在活跃下载/校验任务"})
                    continue
                if only_unreferenced:
                    ref_info = ref_by_model.get(mid) or {}
                    if ref_info.get("reference_state") != "unreferenced":
                        protected_skipped_count += 1
                        blocked_details.append({"id": mid, "reason": "模型并非确认无引用状态，已保护跳过"})
                        continue
                if action == "models_offload_remote":
                    ok_elig, reason = evaluate_model_offload_eligibility(
                        row,
                        all_models=all_models,
                        active_download_ids=active_downloads,
                        selected_ids=selected_id_set,
                    )
                    if not ok_elig:
                        protected_skipped_count += 1
                        blocked_details.append({"id": mid, "reason": reason or "不可转为云端引用"})
                        continue
                    ok_ext, ext_reason = verify_model_external_source(lib, row)
                    if not ok_ext:
                        protected_skipped_count += 1
                        blocked_details.append({"id": mid, "reason": ext_reason or "外部下载源不可用"})
                        continue
                else:
                    # models_delete
                    if not row.get("drive_file_id"):
                        protected_skipped_count += 1
                        blocked_details.append({"id": mid, "reason": "模型无 Drive 物理文件"})
                        continue
                    if not row.get("managed_file"):
                        protected_skipped_count += 1
                        blocked_details.append({"id": mid, "reason": "非托管外部导入文件，请仅移除索引或在 Drive 手动管理"})
                        continue
                    sharers = [m for m in all_models if m.get("id") != mid and m.get("drive_file_id") == row["drive_file_id"]]
                    if sharers and any(str(s.get("id")) not in selected_id_set for s in sharers):
                        protected_skipped_count += 1
                        blocked_details.append({"id": mid, "reason": "与其他模型条目共享 Drive 物理文件"})
                        continue
                    ref_info = ref_by_model.get(mid) or {}
                    if ref_info.get("reference_state") == "referenced" and not confirm_references:
                        protected_skipped_count += 1
                        blocked_details.append({"id": mid, "reason": f"被 {ref_info.get('reference_count', 1)} 个活跃工作流引用，需确认忽略引用"})
                        continue
                    if ref_info.get("reference_state") == "unknown" and ref_incomplete and not confirm_references:
                        protected_skipped_count += 1
                        blocked_details.append(
                            {
                                "id": mid,
                                "reason": f"工作流引用分析不完整（{ref_info.get('reference_unknown_reason') or ref_analysis.get('unknown_reason') or '存在不可读工作流'}），无法确认模型未被引用，已阻断自动清理",
                            }
                        )
                        continue

                size = int(row.get("size") or row.get("expected_size") or 0)
                candidates.append(
                    {
                        "target_id": mid,
                        "drive_file_id": str(row.get("drive_file_id") or ""),
                        "label": str(row.get("display_name") or row.get("filename") or mid),
                        "bytes": size,
                        "quota_bytes": size,
                        "md5": row.get("drive_md5"),
                        "version": int(row.get("version") or 0),
                        "model_type": row.get("model_type"),
                    }
                )
            if runtime_active:
                warnings.append(f"运行保护提醒：{runtime_reason}。请确认当前画布未正在加载这些模型权重。")
            if blocked_details:
                extra_meta["blocked_items"] = blocked_details
                if not candidates:
                    raise APIError(
                        "CLEANUP_BLOCKED",
                        blocked_details[0]["reason"],
                        409,
                    )
                warnings.append(f"已跳过 {len(blocked_details)} 个受保护或外链校验未通过的模型。")
        finally:
            lib.close()

        if delete_mode == "trash":
            warnings.append("默认「移入回收站」暂不释放 Drive 配额，确认后可在「Studio 回收站」统一彻底清空。")
        else:
            warnings.append("已选择「永久删除」：将立即释放 Google Drive 配额且不可从回收站恢复。")

    elif action == "models_other_cleanup":
        if canary_mode:
            raise APIError(
                "CANARY_MODELS_READONLY",
                f"Canary 隔离模式（{resolved_subdir}）下生产 models/ 目录严格只读，禁止清理未索引模型文件",
                403,
            )
        report = drive_usage.collect_drive_usage(
            repo,
            owner_id,
            force_refresh=True if drive is not None else False,
            drive=drive,
            account_id=resolved_account_id,
            strict_account=True,
        )
        owner_folder_id = report.get("owner_folder_id")
        details = report.get("details") if isinstance(report.get("details"), dict) else {}
        wild_files = list(details.get("models_other") or [])
        wild_by_id = {str(item["id"]): item for item in wild_files}

        lib = ModelLibrary(repo, owner_id)
        try:
            indexed_ids = {str(m["drive_file_id"]) for m in lib.models() if m.get("drive_file_id")}
        finally:
            lib.close()

        raw_ids = params.get("file_ids")
        if not isinstance(raw_ids, list) or not raw_ids:
            selected = wild_files
        else:
            selected = []
            for fid in raw_ids:
                fid_s = str(fid or "").strip()
                if fid_s in wild_by_id:
                    selected.append(wild_by_id[fid_s])
                else:
                    protected_skipped_count += 1

        for item in selected:
            fid = str(item["id"])
            path = str(item.get("path") or "")
            if fid in indexed_ids or path.startswith("models/native-index/"):
                protected_skipped_count += 1
                continue
            candidates.append(
                {
                    "target_id": fid,
                    "drive_file_id": fid,
                    "label": path or str(item.get("name") or fid),
                    "bytes": int(item.get("size") or 0),
                    "quota_bytes": int(item.get("quota_bytes") or item.get("size") or 0),
                    "md5": None,
                    "version": 0,
                }
            )
        if delete_mode == "trash":
            warnings.append("默认「移入回收站」暂不释放 Drive 配额，确认后可在「Studio 回收站」统一彻底清空。")
        else:
            warnings.append("已选择「永久删除」：将立即释放 Google Drive 配额且不可恢复。")

    elif action in {
        "outputs_unfavorited_by_age",
        "outputs_offload_imgbed",
        "outputs_by_selection",
        "outputs_offload_single",
    }:
        from . import drive_outputs_governance

        out_res = drive_outputs_governance.build_outputs_preview(
            repo,
            owner_id,
            account_id=resolved_account_id,
            action=action,
            delete_mode=delete_mode,
            params=params,
            drive=drive,
        )
        candidates = out_res["candidates"]
        warnings = out_res["warnings"]
        protected_skipped_count = out_res["protected_skipped_count"]
        owner_folder_id = out_res.get("owner_folder_id")
        extra_meta.update(out_res.get("extra_meta") or {})

    elif action in {"native_input_cleanup", "studio_other_cleanup"}:
        if action == "studio_other_cleanup" and canary_mode:
            raise APIError(
                "CANARY_SCOPE_RESTRICTED",
                f"Canary 隔离模式下仅允许治理 {resolved_subdir}/ 目录，禁止清理其他顶层目录",
                403,
            )
        report = drive_usage.collect_drive_usage(
            repo,
            owner_id,
            force_refresh=True if drive is not None else False,
            drive=drive,
            account_id=resolved_account_id,
            strict_account=True,
        )
        owner_folder_id = report.get("owner_folder_id")
        details = report.get("details") if isinstance(report.get("details"), dict) else {}

        if action == "native_input_cleanup":
            runtime_active, runtime_reason = _has_active_native_runtime_or_jobs(repo, owner_id)
            if runtime_active:
                raise APIError(
                    "RUNTIME_ACTIVE_PROTECTED",
                    f"{runtime_reason}，为防止清理正在被画布或任务读取的参考素材，请先停止原生 ComfyUI 实例后再清理 {resolved_subdir}/input/。",
                    409,
                )
            pool_items = list(details.get("native_input") or [])
        else:
            pool_items = list(details.get("studio_other") or [])

        by_id = {str(item["id"]): item for item in pool_items}
        raw_ids = params.get("file_ids")
        sub_dir = str(params.get("sub_dir") or "").strip().strip("/")
        if isinstance(raw_ids, list) and raw_ids:
            selected = []
            for fid in raw_ids:
                fid_s = str(fid or "").strip()
                if fid_s in by_id:
                    selected.append(by_id[fid_s])
                else:
                    protected_skipped_count += 1
        elif sub_dir:
            selected = [
                item for item in pool_items
                if str(item.get("path") or "").startswith(sub_dir + "/") or str(item.get("top_dir") or "") == sub_dir
            ]
        else:
            selected = pool_items

        protected_roots = protected_drive_roots(resolved_subdir)
        for item in selected:
            fid = str(item["id"])
            path = str(item.get("path") or "")
            if action == "studio_other_cleanup":
                top = path.split("/", 1)[0] if path else ""
                if top in protected_roots:
                    protected_skipped_count += 1
                    continue
            candidates.append(
                {
                    "target_id": fid,
                    "drive_file_id": fid,
                    "label": path or str(item.get("name") or fid),
                    "bytes": int(item.get("size") or 0),
                    "quota_bytes": int(item.get("quota_bytes") or item.get("size") or 0),
                    "md5": None,
                    "version": 0,
                }
            )
        if delete_mode == "trash":
            warnings.append("默认「移入回收站」暂不释放 Drive 配额，确认后可在「Studio 回收站」统一彻底清空。")
        else:
            warnings.append("已选择「永久删除」：将立即释放 Google Drive 配额且不可恢复。")
    else:
        raise APIError("VALIDATION_ERROR", f"不支持的治理动作：{action}", 422)

    preview_id = f"dcp_{uuid.uuid4().hex[:24]}"
    now = utcnow()
    expires_at = now + timedelta(seconds=PREVIEW_TTL_SECONDS)
    estimated_bytes = sum(int(c.get("bytes") or 0) for c in candidates)
    estimated_quota_bytes = sum(int(c.get("quota_bytes") or c.get("bytes") or 0) for c in candidates)

    preview_data = {
        "owner_folder_id": owner_folder_id,
        "account_alias": account_alias,
        "action": action,
        "delete_mode": delete_mode,
        "params": params,
        "warnings": warnings,
        "protected_skipped_count": protected_skipped_count,
        "estimated_bytes": estimated_bytes,
        "estimated_quota_bytes": estimated_quota_bytes,
        "candidates": candidates,
        **extra_meta,
    }

    with store.db_lock():
        with store.Session.begin() as session:
            store.begin_immediate(session)
            row = DriveCleanupPreviewRow(
                id=preview_id,
                owner_id=owner_id,
                account_id=resolved_account_id,
                state="active",
                expires_at=expires_at,
                data=preview_data,
                version=0,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            session.flush()

    releases_quota = delete_mode == "permanent" and action != "trash_restore"
    response_payload: dict[str, Any] = {
        "preview_id": preview_id,
        "expires_at": utc_isoformat(expires_at),
        "ttl_seconds": PREVIEW_TTL_SECONDS,
        "account_id": resolved_account_id,
        "account_alias": account_alias,
        "action": action,
        "delete_mode": delete_mode,
        "releases_quota_immediately": releases_quota,
        "item_count": len(candidates),
        "estimated_bytes": estimated_bytes,
        "estimated_quota_bytes": estimated_quota_bytes,
        "protected_skipped_count": protected_skipped_count,
        "warnings": warnings,
        "samples": [
            {
                "id": c["target_id"],
                "label": c["label"],
                "bytes": c["bytes"],
                **({"upload_mode": c["upload_mode"]} if c.get("upload_mode") else {}),
            }
            for c in candidates[:15]
        ],
        **extra_meta,
    }
    if owns_physical_drive and drive is not None and getattr(drive, "_owns_client", False):
        drive.client.close()
    return response_payload


# ---------------------------------------------------------------------------
# Unified Execution Engine (preview_id + Idempotency-Key + Persistent State Machine)
# ---------------------------------------------------------------------------


def _serialize_job(job_row: DriveCleanupJobRow, item_rows: list[DriveCleanupItemRow]) -> dict[str, Any]:
    data = dict(job_row.data or {})
    counts = {"pending": 0, "in_progress": 0, "succeeded": 0, "skipped": 0, "failed": 0, "uncertain_reconcile": 0}
    items_out: list[dict[str, Any]] = []
    for item in item_rows:
        st = str(item.state or "pending")
        if st in counts:
            counts[st] += 1
        idata = dict(item.data or {})
        items_out.append(
            {
                "id": item.id,
                "state": st,
                "target_id": idata.get("target_id"),
                "drive_file_id": idata.get("drive_file_id"),
                "label": idata.get("label"),
                "bytes": int(idata.get("bytes") or 0),
                "quota_bytes": int(idata.get("quota_bytes") or 0),
                "remote_op": idata.get("remote_op"),
                "attempt_count": int(idata.get("attempt_count") or 0),
                "last_error": idata.get("last_error"),
                "skip_reason": idata.get("skip_reason"),
                "reconcile_note": idata.get("reconcile_note"),
            }
        )
    return {
        "job_id": job_row.id,
        "preview_id": job_row.preview_id,
        "account_id": job_row.account_id,
        "account_alias": data.get("account_alias"),
        "action": data.get("action"),
        "delete_mode": data.get("delete_mode"),
        "state": job_row.state,
        "total_count": len(item_rows),
        "processed_count": counts["succeeded"] + counts["skipped"] + counts["failed"] + counts["uncertain_reconcile"],
        "succeeded_count": counts["succeeded"],
        "skipped_count": counts["skipped"],
        "failed_count": counts["failed"],
        "uncertain_count": counts["uncertain_reconcile"],
        "freed_bytes": int(data.get("freed_bytes") or 0),
        "freed_quota_bytes": int(data.get("freed_quota_bytes") or 0),
        "started_at": data.get("started_at"),
        "finished_at": data.get("finished_at"),
        "error_summary": data.get("error_summary"),
        "items": items_out,
    }


def _update_item_state(
    store,
    item_id: str,
    *,
    state: str,
    patch: dict[str, Any] | None = None,
) -> None:
    now = utcnow()
    with store.db_lock():
        with store.Session.begin() as session:
            store.begin_immediate(session)
            row = session.get(DriveCleanupItemRow, item_id)
            if row is None:
                return
            row.state = state
            if patch:
                row.data = {**(row.data or {}), **patch}
            row.version += 1
            row.updated_at = now


def _finalize_job_state(store, job_id: str) -> dict[str, Any]:
    now = utcnow()
    with store.db_lock():
        with store.Session.begin() as session:
            store.begin_immediate(session)
            job_row = session.get(DriveCleanupJobRow, job_id)
            if job_row is None:
                raise APIError("NOT_FOUND", "清理作业不存在", 404)
            items = list(
                session.scalars(
                    select(DriveCleanupItemRow).where(DriveCleanupItemRow.job_id == job_id)
                ).all()
            )
            succeeded = [i for i in items if i.state == "succeeded"]
            skipped = [i for i in items if i.state == "skipped"]
            failed = [i for i in items if i.state == "failed"]
            uncertain = [i for i in items if i.state in {"uncertain_reconcile", "in_progress", "pending"}]

            freed_bytes = sum(int((i.data or {}).get("bytes") or 0) for i in succeeded)
            freed_quota_bytes = sum(int((i.data or {}).get("quota_bytes") or 0) for i in succeeded)

            if uncertain:
                final_state = "needs_reconcile"
            elif failed:
                final_state = "completed_with_errors" if (succeeded or skipped) else "failed"
            else:
                final_state = "completed"

            errors = [
                str((i.data or {}).get("last_error"))
                for i in (*failed, *uncertain)
                if (i.data or {}).get("last_error")
            ]
            job_row.state = final_state
            job_row.data = {
                **(job_row.data or {}),
                "total_count": len(items),
                "processed_count": len(succeeded) + len(skipped) + len(failed) + len(uncertain),
                "succeeded_count": len(succeeded),
                "skipped_count": len(skipped),
                "failed_count": len(failed),
                "uncertain_count": len(uncertain),
                "freed_bytes": freed_bytes,
                "freed_quota_bytes": freed_quota_bytes,
                "finished_at": utc_isoformat(now),
                "error_summary": errors[0] if errors else None,
            }
            job_row.version += 1
            job_row.updated_at = now
            session.flush()
            return _serialize_job(job_row, items)


def _remote_delete_or_trash(
    drive: DriveStorage,
    file_id: str,
    *,
    remote_op: str,
    owner_folder_id: str | None,
    forbid_404_as_success: bool = False,
) -> tuple[str, str | None]:
    """Perform Drive trash / permanent_delete / untrash with strict 404 & transport semantics.

    Returns (outcome, message):
    - ("succeeded", None)
    - ("failed", reason): definite non-transport client error (400/403)
    - ("uncertain", reason): transport timeout / 5xx / 404 with unhealthy owner_folder_id
    """
    url = drive.base_url + "/files/" + quote(file_id, safe="")
    try:
        if remote_op == "permanent_delete":
            resp = _drive_request_with_backoff(drive, "DELETE", url)
        elif remote_op == "untrash":
            resp = _drive_request_with_backoff(drive, "PATCH", url, json_body={"trashed": False})
        else:
            resp = _drive_request_with_backoff(drive, "PATCH", url, json_body={"trashed": True})
    except _DriveTransportError as exc:
        return "uncertain", f"Drive 传输超时或中断，状态待对账：{str(exc)[:120]}"
    except (DriveError, GoogleError) as exc:
        return "uncertain", f"Drive 请求异常，状态待对账：{str(exc)[:120]}"

    if resp is None:
        return "uncertain", "Drive 未返回响应，状态待对账"
    if 200 <= resp.status_code < 300:
        return "succeeded", None
    if resp.status_code == 404:
        if forbid_404_as_success:
            return "uncertain", "Drive 返回 404，按跨账号迁移安全规范不直接视为删除成功，转入待对账"
        if remote_op in {"trash", "permanent_delete"} and _probe_owner_folder_healthy(drive, owner_folder_id):
            return "succeeded", None
        return "uncertain", "Drive 返回 404 且根目录可达性异常，状态待对账"
    if resp.status_code in RETRYABLE_STATUS_CODES or resp.status_code >= 500:
        return "uncertain", f"Drive 服务端错误（HTTP {resp.status_code}），状态待对账"
    return "failed", f"Drive 拒绝操作（HTTP {resp.status_code}）"


def _execute_single_item(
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
    drive: DriveStorage | None = None,
    target_drive: DriveStorage | None = None,
    physical_account: bool = False,
    migration_job_id: str | None = None,
) -> None:
    store = _store_of(repo)
    target_id = str(item_data.get("target_id") or "")
    drive_file_id = str(item_data.get("drive_file_id") or "")
    remote_op = str(item_data.get("remote_op") or ("permanent_delete" if delete_mode == "permanent" else "trash"))

    storage: DriveStorage | None = None
    owns_storage = drive is None
    resolved_subdir = native_drive_subdir()
    canary_mode = is_canary_drive_subdir(resolved_subdir)
    try:
        if drive is not None:
            storage = drive
        elif (physical_account or migration_job_id) and account_id:
            storage = DriveStorage.for_physical_account(repo, owner_id, account_id)
        else:
            storage = DriveStorage(
                {"id": f"cleanup-{job_id}", "owner_id": owner_id},
                repo,
                account_id=account_id,
            )
        assert_drive_account_matches(storage, account_id)
        if action in {"trash_empty", "trash_delete", "trash_restore"}:
            # Re-verify live Drive metadata before touching any trash item!
            state, meta = _probe_drive_file_state(storage, drive_file_id, owner_folder_id=owner_folder_id)
            if state == "uncertain":
                _update_item_state(
                    store,
                    item_id,
                    state="uncertain_reconcile",
                    patch={"attempt_count": 1, "last_error": "执行前无法核验回收站文件状态，待对账"},
                )
                return
            if state != "trashed" or meta is None:
                _update_item_state(
                    store,
                    item_id,
                    state="skipped",
                    patch={"skip_reason": "文件已不在回收站中（可能已被恢复或删除）"},
                )
                return
            mime = str(meta.get("mimeType") or "")
            caps = meta.get("capabilities") if isinstance(meta.get("capabilities"), dict) else {}
            if mime == FOLDER_MIME or mime.startswith("application/vnd.google-apps."):
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "文件夹或 Google 文档项，禁止自动清理"})
                return
            if meta.get("explicitlyTrashed") is not True:
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "非显式移入回收站文件，已跳过"})
                return
            if meta.get("ownedByMe") is not True:
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "非当前账号所有文件，已跳过"})
                return
            if action in {"trash_empty", "trash_delete"} and caps.get("canDelete") is not True:
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "无永久删除权限，已跳过"})
                return
            if action == "trash_restore" and caps.get("canUntrash") is not True:
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "无恢复权限，已跳过"})
                return

            if migration_job_id:
                from .drive_account_migration_cleanup import (
                    _fetch_file_meta_safe,
                    record_migration_permanent_delete_outcome,
                    verify_migration_permanent_delete_candidate,
                )

                st_full, _, full_meta, _ = _fetch_file_meta_safe(storage, drive_file_id)
                if st_full != "ok" or full_meta is None:
                    _update_item_state(
                        store,
                        item_id,
                        state="uncertain_reconcile",
                        patch={"attempt_count": 1, "last_error": "执行前无法完整读取回收凭证元数据，待对账"},
                    )
                    return
                ok_mig, mig_reason = verify_migration_permanent_delete_candidate(
                    repo,
                    owner_id,
                    migration_job_id=migration_job_id,
                    old_file_id=drive_file_id,
                    live_source_meta=full_meta,
                    target_drive=target_drive,
                )
                if not ok_mig:
                    _update_item_state(
                        store,
                        item_id,
                        state="skipped",
                        patch={"skip_reason": mig_reason or "未通过迁移永久删除复核"},
                    )
                    return

            # Re-verify ownership proof via parent chain or Studio index
            proven = False
            trash_rel_path = ""
            if owner_folder_id:
                proven, trash_rel_path = _verify_parent_chain_under_folder(storage, meta, owner_folder_id)
            if canary_mode:
                if not proven or not trash_rel_path.startswith(f"{resolved_subdir}/"):
                    _update_item_state(
                        store,
                        item_id,
                        state="skipped",
                        patch={"skip_reason": f"Canary 隔离模式下仅允许治理 {resolved_subdir}/ 内回收站文件，已保护跳过"},
                    )
                    return
            elif not proven:
                hist = drive_usage._collect_historical_studio_ids(repo, owner_id, set())
                proven = drive_file_id in hist
            if not proven:
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "无法证明归属 AI-Studio 目录，已跳过"})
                return

            _update_item_state(store, item_id, state="in_progress", patch={"attempt_count": 1})
            op_name = "untrash" if action == "trash_restore" else "permanent_delete"
            outcome, msg = _remote_delete_or_trash(
                storage,
                drive_file_id,
                remote_op=op_name,
                owner_folder_id=owner_folder_id,
                forbid_404_as_success=bool(migration_job_id),
            )
            if outcome == "succeeded":
                _update_item_state(store, item_id, state="succeeded")
                if migration_job_id and op_name == "permanent_delete":
                    from .drive_account_migration_cleanup import record_migration_permanent_delete_outcome

                    record_migration_permanent_delete_outcome(
                        store,
                        owner_id,
                        migration_job_id=migration_job_id,
                        cleanup_job_id=job_id,
                        old_file_id=drive_file_id,
                        outcome="succeeded",
                    )
            elif outcome == "failed":
                _update_item_state(store, item_id, state="failed", patch={"last_error": msg})
            else:
                _update_item_state(store, item_id, state="uncertain_reconcile", patch={"last_error": msg})
                if migration_job_id and op_name == "permanent_delete":
                    from .drive_account_migration_cleanup import record_migration_permanent_delete_outcome

                    record_migration_permanent_delete_outcome(
                        store,
                        owner_id,
                        migration_job_id=migration_job_id,
                        cleanup_job_id=job_id,
                        old_file_id=drive_file_id,
                        outcome="uncertain",
                        reason=msg,
                    )
            return

        if action in {"models_offload_remote", "models_delete"}:
            if canary_mode:
                _update_item_state(
                    store,
                    item_id,
                    state="skipped",
                    patch={"skip_reason": f"Canary 隔离模式（{resolved_subdir}）下生产 models/ 目录严格只读，已保护跳过"},
                )
                return
            row = repo.get("model_library", target_id, owner_id)
            if not row:
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "模型记录已不存在"})
                return
            expected_fp = item_data.get("expected_fingerprint") or {}
            if row.get("drive_file_id") != drive_file_id:
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "模型绑定 Drive 文件已变更"})
                return
            if expected_fp.get("version") is not None and int(row.get("version") or 0) != int(expected_fp["version"]):
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "模型记录在预演后已被修改，已跳过"})
                return
            if target_id in _active_model_download_ids(repo, owner_id):
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "模型存在活跃下载/校验任务，已跳过"})
                return
            if action == "models_offload_remote" and row.get("state") != "ready":
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": f"模型状态已变为 {row.get('state')}，已跳过"})
                return

            # Step 1: persist transitional state BEFORE Drive write
            _update_item_state(store, item_id, state="in_progress", patch={"attempt_count": 1})
            if action == "models_offload_remote":
                repo.update(
                    "model_library",
                    target_id,
                    {
                        "state": "offloading",
                        "offload_job_id": job_id,
                        "offload_drive_file_id": drive_file_id,
                        "offload_drive_account_id": account_id,
                    },
                    owner_id,
                )

            # Step 2: execute Drive write
            outcome, msg = _remote_delete_or_trash(
                storage,
                drive_file_id,
                remote_op=remote_op,
                owner_folder_id=owner_folder_id,
            )

            # Step 3: converge or leave uncertain_reconcile
            if outcome == "succeeded":
                if action == "models_offload_remote":
                    repo.update(
                        "model_library",
                        target_id,
                        {
                            "state": "remote_only",
                            "drive_file_id": None,
                            "drive_account_id": None,
                            "error": None,
                            "offload_job_id": None,
                            "offload_drive_file_id": None,
                            "offload_drive_account_id": None,
                        },
                        owner_id,
                    )
                else:
                    try:
                        store.delete("gpu_model_library", target_id, owner_id)
                    except KeyError:
                        pass
                _update_item_state(store, item_id, state="succeeded")
            elif outcome == "failed":
                if action == "models_offload_remote":
                    repo.update(
                        "model_library",
                        target_id,
                        {
                            "state": "ready",
                            "offload_job_id": None,
                            "offload_drive_file_id": None,
                            "offload_drive_account_id": None,
                        },
                        owner_id,
                    )
                _update_item_state(store, item_id, state="failed", patch={"last_error": msg})
            else:
                # Transport / 5xx / ambiguous 404 -> keep offloading & uncertain_reconcile!
                _update_item_state(store, item_id, state="uncertain_reconcile", patch={"last_error": msg})
            return

        if action in {"models_other_cleanup", "native_input_cleanup", "studio_other_cleanup"}:
            if action == "native_input_cleanup":
                runtime_active, runtime_reason = _has_active_native_runtime_or_jobs(repo, owner_id)
                if runtime_active:
                    _update_item_state(store, item_id, state="skipped", patch={"skip_reason": f"{runtime_reason}，已保护跳过"})
                    return

            state, meta = _probe_drive_file_state(storage, drive_file_id, owner_folder_id=owner_folder_id)
            if state == "uncertain":
                _update_item_state(store, item_id, state="uncertain_reconcile", patch={"attempt_count": 1, "last_error": "执行前无法核验文件状态，待对账"})
                return
            if state != "active" or meta is None:
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "文件已不在原目录中"})
                return
            if str(meta.get("mimeType") or "") == FOLDER_MIME:
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "禁止通过文件清理删除文件夹"})
                return
            if not owner_folder_id:
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "缺少 AI-Studio 根目录边界信息，已安全跳过"})
                return
            under_owner, rel_path = _verify_parent_chain_under_folder(storage, meta, owner_folder_id)
            if not under_owner:
                _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "文件已移出 AI-Studio 目录，已跳过"})
                return
            if action == "models_other_cleanup":
                if canary_mode:
                    _update_item_state(
                        store,
                        item_id,
                        state="skipped",
                        patch={"skip_reason": f"Canary 隔离模式（{resolved_subdir}）下生产 models/ 目录严格只读，已保护跳过"},
                    )
                    return
                if not rel_path.startswith("models/") or rel_path.startswith("models/native-index/"):
                    _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "文件不在 models/ 可清理范围内"})
                    return
                lib = ModelLibrary(repo, owner_id)
                try:
                    if any(m.get("drive_file_id") == drive_file_id for m in lib.models()):
                        _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "文件已被模型库索引，已跳过"})
                        return
                finally:
                    lib.close()
            elif action == "native_input_cleanup":
                if not rel_path.startswith(f"{resolved_subdir}/input/"):
                    _update_item_state(store, item_id, state="skipped", patch={"skip_reason": f"文件不在 {resolved_subdir}/input/ 内"})
                    return
            elif action == "studio_other_cleanup":
                if canary_mode:
                    _update_item_state(
                        store,
                        item_id,
                        state="skipped",
                        patch={"skip_reason": f"Canary 隔离模式下仅允许治理 {resolved_subdir}/ 目录，已保护跳过"},
                    )
                    return
                top = rel_path.split("/", 1)[0] if rel_path else ""
                if top in protected_drive_roots(resolved_subdir):
                    _update_item_state(store, item_id, state="skipped", patch={"skip_reason": "受保护核心目录文件，已跳过"})
                    return

            _update_item_state(store, item_id, state="in_progress", patch={"attempt_count": 1})
            outcome, msg = _remote_delete_or_trash(
                storage,
                drive_file_id,
                remote_op=remote_op,
                owner_folder_id=owner_folder_id,
            )
            if outcome == "succeeded":
                _update_item_state(store, item_id, state="succeeded")
            elif outcome == "failed":
                _update_item_state(store, item_id, state="failed", patch={"last_error": msg})
            else:
                _update_item_state(store, item_id, state="uncertain_reconcile", patch={"last_error": msg})
            return

        if action in {
            "outputs_unfavorited_by_age",
            "outputs_offload_imgbed",
            "outputs_by_selection",
            "outputs_offload_single",
        }:
            from . import drive_outputs_governance

            drive_outputs_governance.execute_output_item(
                repo,
                owner_id,
                job_id=job_id,
                account_id=account_id,
                owner_folder_id=owner_folder_id,
                action=action,
                delete_mode=delete_mode,
                params=params,
                item_id=item_id,
                item_data=item_data,
                storage=storage,
            )
            return

        _update_item_state(store, item_id, state="failed", patch={"last_error": f"不支持的动作 {action}"})
    except Exception as exc:
        logger.warning("Drive cleanup item %s in job %s failed unexpectedly: %s", item_id, job_id, exc)
        cur_state = None
        try:
            with store.db_lock():
                with store.Session() as session:
                    row = session.get(DriveCleanupItemRow, item_id)
                    cur_state = row.state if row is not None else None
        except Exception:
            cur_state = None
        next_state = "uncertain_reconcile" if cur_state == "in_progress" else "failed"
        try:
            _update_item_state(
                store,
                item_id,
                state=next_state,
                patch={"last_error": f"清理执行异常：{str(exc)[:200]}"},
            )
        except Exception:
            pass
    finally:
        if owns_storage and storage is not None and storage._owns_client:
            storage.client.close()


def _run_cleanup_job(
    repo,
    owner_id: str,
    job_id: str,
    *,
    drive: DriveStorage | None = None,
    target_drive: DriveStorage | None = None,
) -> dict[str, Any]:
    store = _store_of(repo)
    with store.db_lock():
        with store.Session.begin() as session:
            store.begin_immediate(session)
            job_row = session.get(DriveCleanupJobRow, job_id)
            if job_row is None:
                raise APIError("NOT_FOUND", "清理作业不存在", 404)
            job_data = dict(job_row.data or {})
            account_id = job_row.account_id
            owner_folder_id = job_data.get("owner_folder_id")
            action = str(job_data.get("action") or "")
            delete_mode = str(job_data.get("delete_mode") or "trash")
            params = dict(job_data.get("params") or {})
            is_physical = bool(job_data.get("physical_account"))
            mig_job_id = str(job_data.get("migration_job_id") or "").strip() or None
            job_row.state = "running"
            job_row.data = {**job_data, "started_at": utc_isoformat(utcnow())}
            job_row.version += 1
            job_row.updated_at = utcnow()
            items = [
                (i.id, dict(i.data or {}))
                for i in session.scalars(
                    select(DriveCleanupItemRow).where(
                        DriveCleanupItemRow.job_id == job_id,
                        DriveCleanupItemRow.state == "pending",
                    )
                ).all()
            ]

    try:
        if items:
            workers = 1 if (drive is not None or target_drive is not None or mig_job_id is not None or len(items) == 1) else min(MAX_WORKERS, len(items))
            if workers <= 1:
                for item_id, item_data in items:
                    _execute_single_item(
                        repo,
                        owner_id,
                        job_id=job_id,
                        account_id=account_id,
                        owner_folder_id=owner_folder_id,
                        action=action,
                        delete_mode=delete_mode,
                        params=params,
                        item_id=item_id,
                        item_data=item_data,
                        drive=drive,
                        target_drive=target_drive,
                        physical_account=is_physical,
                        migration_job_id=mig_job_id,
                    )
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    future_to_item = {
                        pool.submit(
                            _execute_single_item,
                            repo,
                            owner_id,
                            job_id=job_id,
                            account_id=account_id,
                            owner_folder_id=owner_folder_id,
                            action=action,
                            delete_mode=delete_mode,
                            params=params,
                            item_id=item_id,
                            item_data=item_data,
                            drive=None,
                            target_drive=None,
                            physical_account=is_physical,
                            migration_job_id=mig_job_id,
                        ): item_id
                        for item_id, item_data in items
                    }
                    for fut in as_completed(future_to_item):
                        try:
                            fut.result()
                        except Exception as exc:
                            failed_item_id = future_to_item[fut]
                            logger.warning("Drive cleanup worker error in job %s item %s: %s", job_id, failed_item_id, exc)
                            try:
                                _update_item_state(
                                    store,
                                    failed_item_id,
                                    state="uncertain_reconcile",
                                    patch={"last_error": f"后台清理线程异常：{str(exc)[:200]}"},
                                )
                            except Exception:
                                pass
    finally:
        drive_usage.invalidate_drive_usage_cache(owner_id, account_id, store=store)
        invalidate_model_reference_cache(owner_id)
        if action.startswith("outputs_") or action == "trash_restore":
            from . import native_outputs

            native_outputs.invalidate_native_outputs_cache(owner_id, store=store, account_id=account_id)
        final_payload = _finalize_job_state(store, job_id)
    return final_payload


def execute_cleanup(
    repo,
    owner_id: str,
    *,
    preview_id: str,
    confirmed: bool,
    idempotency_key: str,
    drive: DriveStorage | None = None,
    target_drive: DriveStorage | None = None,
    force_sync: bool = False,
) -> tuple[dict[str, Any], int]:
    """Execute a preview_id-bound cleanup job with Idempotency-Key deduplication.

    Returns (job_payload, http_status) where http_status is 200 (synchronous) or 202 (async background).
    """
    if confirmed is not True:
        raise APIError("CONFIRMATION_REQUIRED", "清理操作必须明确确认 confirmed=true", 422)
    idem = str(idempotency_key or "").strip()
    if not idem or len(idem) > 200:
        raise APIError("IDEMPOTENCY_KEY_REQUIRED", "写操作必须提供有效的 Idempotency-Key 请求头", 422)
    pid = str(preview_id or "").strip()
    if not pid:
        raise APIError("PREVIEW_REQUIRED", "缺少 preview_id，请先执行预演", 422)

    store = _store_of(repo)
    now = utcnow()

    # 1. Check existing job by (owner_id, idempotency_key) first (idempotent replay)
    with store.db_lock():
        with store.Session() as session:
            existing_job = session.scalar(
                select(DriveCleanupJobRow).where(
                    DriveCleanupJobRow.owner_id == owner_id,
                    DriveCleanupJobRow.idempotency_key == idem,
                )
            )
            if existing_job is not None:
                if existing_job.preview_id != pid:
                    raise APIError("IDEMPOTENCY_CONFLICT", "Idempotency-Key 已绑定其他预演批次", 409)
                items = list(
                    session.scalars(
                        select(DriveCleanupItemRow).where(DriveCleanupItemRow.job_id == existing_job.id)
                    ).all()
                )
                status = 202 if existing_job.state in {"queued", "running"} else 200
                return _serialize_job(existing_job, items), status

    # 2. Atomically validate & consume preview_id and create job + items
    job_id = f"dcj_{uuid.uuid4().hex[:24]}"
    candidate_count = 0
    resolved_account_id: str | None = None

    try:
        with store.db_lock():
            with store.Session.begin() as session:
                store.begin_immediate(session)
                # Re-check idempotency inside write transaction
                existing_job = session.scalar(
                    select(DriveCleanupJobRow).where(
                        DriveCleanupJobRow.owner_id == owner_id,
                        DriveCleanupJobRow.idempotency_key == idem,
                    )
                )
                if existing_job is not None:
                    if existing_job.preview_id != pid:
                        raise APIError("IDEMPOTENCY_CONFLICT", "Idempotency-Key 已绑定其他预演批次", 409)
                    items = list(
                        session.scalars(
                            select(DriveCleanupItemRow).where(DriveCleanupItemRow.job_id == existing_job.id)
                        ).all()
                    )
                    status = 202 if existing_job.state in {"queued", "running"} else 200
                    return _serialize_job(existing_job, items), status

                preview_row = session.scalar(
                    select(DriveCleanupPreviewRow).where(
                        DriveCleanupPreviewRow.id == pid,
                        DriveCleanupPreviewRow.owner_id == owner_id,
                    )
                )
                if preview_row is None:
                    raise APIError("PREVIEW_NOT_FOUND", "预演批次不存在或不属于当前用户，请重新预演", 404)
                if preview_row.state == "consumed":
                    raise APIError("PREVIEW_ALREADY_CONSUMED", "该预演批次已执行，请重新发起预演", 409)
                exp = _as_utc(preview_row.expires_at)
                if preview_row.state != "active" or (exp is not None and exp < now):
                    preview_row.state = "expired"
                    preview_row.updated_at = now
                    session.flush()
                    raise APIError("PREVIEW_EXPIRED", "预演已过期（超过 10 分钟），请重新预演以核验最新状态", 409)

                resolved_account_id = preview_row.account_id
                pdata = dict(preview_row.data or {})
                is_physical_preview = bool(pdata.get("physical_account"))
                mig_job_id = pdata.get("migration_job_id")
                if not mig_job_id:
                    from . import drive_account_migration

                    drive_account_migration.assert_no_active_account_migration(
                        store, owner_id, account_id=resolved_account_id, operation="governance_cleanup"
                    )
                else:
                    from . import drive_account_migration

                    drive_account_migration.require_migration_capability("permanent_delete_enabled")
                    drive_account_migration.assert_no_active_account_migration(
                        store, owner_id, account_id=resolved_account_id, operation="governance_cleanup"
                    )
                # Re-verify strict account usability before consuming preview (no silent fallback)
                if drive is None and resolved_account_id:
                    if is_physical_preview:
                        drive_usage.resolve_physical_drive_account(repo, owner_id, resolved_account_id)
                    else:
                        drive_usage.resolve_explicit_drive_account(repo, owner_id, resolved_account_id)

                action = str(pdata.get("action") or "")
                delete_mode = str(pdata.get("delete_mode") or "trash")
                candidates = list(pdata.get("candidates") or [])
                candidate_count = len(candidates)

                preview_row.state = "consumed"
                preview_row.version += 1
                preview_row.updated_at = now

                job_row = DriveCleanupJobRow(
                    id=job_id,
                    owner_id=owner_id,
                    account_id=resolved_account_id,
                    preview_id=pid,
                    idempotency_key=idem,
                    state="queued",
                    data={
                        "action": action,
                        "delete_mode": delete_mode,
                        "account_alias": pdata.get("account_alias"),
                        "owner_folder_id": pdata.get("owner_folder_id"),
                        "params": pdata.get("params") or {},
                        "physical_account": is_physical_preview,
                        **({"migration_job_id": mig_job_id} if mig_job_id else {}),
                        "total_count": candidate_count,
                        "processed_count": 0,
                        "succeeded_count": 0,
                        "skipped_count": 0,
                        "failed_count": 0,
                        "uncertain_count": 0,
                        "freed_bytes": 0,
                        "freed_quota_bytes": 0,
                    },
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
                session.add(job_row)

                remote_op = (
                    "untrash"
                    if action == "trash_restore"
                    else ("permanent_delete" if delete_mode == "permanent" else "trash")
                )
                created_items: list[DriveCleanupItemRow] = []
                for cand in candidates:
                    item_row = DriveCleanupItemRow(
                        id=f"dci_{uuid.uuid4().hex[:24]}",
                        owner_id=owner_id,
                        job_id=job_id,
                        state="pending",
                        data={
                            "target_id": cand.get("target_id"),
                            "drive_file_id": cand.get("drive_file_id"),
                            "label": cand.get("label"),
                            "bytes": int(cand.get("bytes") or 0),
                            "quota_bytes": int(cand.get("quota_bytes") or cand.get("bytes") or 0),
                            "expected_fingerprint": {
                                "md5": cand.get("md5"),
                                "version": cand.get("version"),
                                "upload_mode": cand.get("upload_mode"),
                                "size": cand.get("bytes"),
                            },
                            "remote_op": remote_op,
                            "attempt_count": 0,
                        },
                        version=0,
                        created_at=now,
                        updated_at=now,
                    )
                    session.add(item_row)
                    created_items.append(item_row)
                session.flush()
                queued_payload = _serialize_job(job_row, created_items)
    except IntegrityError:
        # Concurrent duplicate Idempotency-Key won the unique insert
        with store.db_lock():
            with store.Session() as session:
                existing_job = session.scalar(
                    select(DriveCleanupJobRow).where(
                        DriveCleanupJobRow.owner_id == owner_id,
                        DriveCleanupJobRow.idempotency_key == idem,
                    )
                )
                if existing_job is not None:
                    if existing_job.preview_id != pid:
                        raise APIError("IDEMPOTENCY_CONFLICT", "Idempotency-Key 已绑定其他预演批次", 409)
                    items = list(
                        session.scalars(
                            select(DriveCleanupItemRow).where(DriveCleanupItemRow.job_id == existing_job.id)
                        ).all()
                    )
                    status = 202 if existing_job.state in {"queued", "running"} else 200
                    return _serialize_job(existing_job, items), status
        raise

    # 3. Run synchronously for small batches (<= 30 items) or asynchronously in background thread for > 30
    if force_sync or drive is not None or target_drive is not None or candidate_count <= SYNC_EXECUTION_THRESHOLD:
        done = _run_cleanup_job(repo, owner_id, job_id, drive=drive, target_drive=target_drive)
        return done, 200

    worker = threading.Thread(
        target=_run_cleanup_job,
        args=(repo, owner_id, job_id),
        daemon=True,
        name=f"drive-cleanup-{job_id[:12]}",
    )
    worker.start()
    return queued_payload, 202


def get_cleanup_job(repo, owner_id: str, job_id: str) -> dict[str, Any]:
    store = _store_of(repo)
    with store.db_lock():
        with store.Session() as session:
            job_row = session.scalar(
                select(DriveCleanupJobRow).where(
                    DriveCleanupJobRow.id == job_id,
                    DriveCleanupJobRow.owner_id == owner_id,
                )
            )
            if job_row is None:
                raise APIError("NOT_FOUND", "清理作业不存在", 404)
            items = list(
                session.scalars(
                    select(DriveCleanupItemRow).where(DriveCleanupItemRow.job_id == job_id)
                ).all()
            )
            return _serialize_job(job_row, items)


# ---------------------------------------------------------------------------
# Reconciliation & Startup Recovery (Spec Section 2.2.5 & Section 6.2)
# ---------------------------------------------------------------------------


def reconcile_cleanup_job(
    repo,
    owner_id: str,
    job_id: str,
    *,
    drive: DriveStorage | None = None,
    allow_active: bool = False,
) -> dict[str, Any]:
    """Reconcile any uncertain_reconcile / interrupted items of a cleanup job against live Drive state."""
    store = _store_of(repo)
    with store.db_lock():
        with store.Session.begin() as session:
            store.begin_immediate(session)
            job_row = session.scalar(
                select(DriveCleanupJobRow).where(
                    DriveCleanupJobRow.id == job_id,
                    DriveCleanupJobRow.owner_id == owner_id,
                )
            )
            if job_row is None:
                raise APIError("NOT_FOUND", "清理作业不存在", 404)
            if not allow_active and job_row.state in {"queued", "running", "reconciling"}:
                raise APIError(
                    "CLEANUP_JOB_ACTIVE",
                    "清理作业正在执行或对账中，请等待当前阶段结束后再试",
                    409,
                )
            job_data = dict(job_row.data or {})
            account_id = job_row.account_id
            owner_folder_id = job_data.get("owner_folder_id")
            action = str(job_data.get("action") or "")
            is_physical = bool(job_data.get("physical_account"))
            mig_job_id = str(job_data.get("migration_job_id") or "").strip() or None
            job_row.state = "reconciling"
            job_row.updated_at = utcnow()
            pending_items = [
                (i.id, i.state, dict(i.data or {}))
                for i in session.scalars(
                    select(DriveCleanupItemRow).where(
                        DriveCleanupItemRow.job_id == job_id,
                        DriveCleanupItemRow.state.in_(("uncertain_reconcile", "in_progress", "pending")),
                    )
                ).all()
            ]

    if not pending_items:
        return _finalize_job_state(store, job_id)

    if drive is not None:
        storage = drive
    elif (is_physical or mig_job_id) and account_id:
        storage = DriveStorage.for_physical_account(repo, owner_id, account_id)
    else:
        storage = DriveStorage(
            {"id": f"reconcile-{job_id}", "owner_id": owner_id},
            repo,
            account_id=account_id,
        )
    owns_storage = drive is None
    try:
        for item_id, prev_state, idata in pending_items:
            target_id = str(idata.get("target_id") or "")
            drive_file_id = str(idata.get("drive_file_id") or "")
            remote_op = str(idata.get("remote_op") or "trash")

            if prev_state == "pending":
                _update_item_state(
                    store,
                    item_id,
                    state="failed",
                    patch={"last_error": "作业在执行到该项前已中断，请重新预演执行", "reconcile_note": "interrupted_before_start"},
                )
                continue

            remote_state, _ = _probe_drive_file_state(
                storage,
                drive_file_id,
                owner_folder_id=owner_folder_id,
            )
            if remote_state == "uncertain":
                _update_item_state(
                    store,
                    item_id,
                    state="uncertain_reconcile",
                    patch={"reconcile_note": "对账时 Drive 仍不可达或根目录异常，请稍后重试对账"},
                )
                continue

            removed = (
                (remote_op == "permanent_delete" and remote_state == "deleted")
                or (remote_op == "trash" and remote_state in {"trashed", "deleted"})
            )
            restored = remote_op == "untrash" and remote_state == "active"

            if action == "models_offload_remote":
                row = repo.get("model_library", target_id, owner_id)
                if removed:
                    if row is not None:
                        repo.update(
                            "model_library",
                            target_id,
                            {
                                "state": "remote_only",
                                "drive_file_id": None,
                                "drive_account_id": None,
                                "error": None,
                                "offload_job_id": None,
                                "offload_drive_file_id": None,
                                "offload_drive_account_id": None,
                            },
                            owner_id,
                        )
                    _update_item_state(store, item_id, state="succeeded", patch={"reconcile_note": "已对账确认远端文件已移除并转为 remote_only"})
                else:
                    if row is not None and row.get("state") == "offloading":
                        repo.update(
                            "model_library",
                            target_id,
                            {
                                "state": "ready",
                                "offload_job_id": None,
                                "offload_drive_file_id": None,
                                "offload_drive_account_id": None,
                            },
                            owner_id,
                        )
                    _update_item_state(
                        store,
                        item_id,
                        state="failed",
                        patch={"last_error": "对账确认 Drive 文件未被移除，已恢复为 ready", "reconcile_note": "remote_still_present"},
                    )
            elif action == "models_delete":
                if removed:
                    try:
                        store.delete("gpu_model_library", target_id, owner_id)
                    except KeyError:
                        pass
                    _update_item_state(store, item_id, state="succeeded", patch={"reconcile_note": "已对账确认远端文件已删除并移除索引"})
                else:
                    _update_item_state(store, item_id, state="failed", patch={"last_error": "对账确认 Drive 文件仍存在", "reconcile_note": "remote_still_present"})
            elif action in {"outputs_offload_imgbed", "outputs_offload_single"}:
                from . import drive_outputs_governance

                drive_outputs_governance.reconcile_offloaded_output_item(
                    repo,
                    owner_id,
                    item_id=item_id,
                    file_id=drive_file_id,
                    removed=removed,
                )
            elif action == "trash_restore":
                if restored:
                    _update_item_state(store, item_id, state="succeeded", patch={"reconcile_note": "已对账确认文件已从回收站恢复"})
                else:
                    _update_item_state(store, item_id, state="failed", patch={"last_error": "对账确认文件仍在回收站中", "reconcile_note": "still_trashed"})
            elif mig_job_id and remote_op == "permanent_delete":
                # §1.1, §6.4.3, §6.4.5: Under drive.file, HTTP 404 cannot prove permanent deletion -> keep unknown/uncertain!
                if remote_state == "deleted":
                    _update_item_state(
                        store,
                        item_id,
                        state="uncertain_reconcile",
                        patch={
                            "last_error": "Drive 返回 404，在 drive.file 授权边界下无法证明永久删除，归入未知状态",
                            "reconcile_note": "drive_404_cannot_prove_deleted_under_drive_file",
                        },
                    )
                    from .drive_account_migration_cleanup import record_migration_permanent_delete_outcome

                    record_migration_permanent_delete_outcome(
                        store,
                        owner_id,
                        migration_job_id=mig_job_id,
                        cleanup_job_id=job_id,
                        old_file_id=drive_file_id,
                        outcome="uncertain",
                        reason="404_not_assumed_deleted",
                    )
                else:
                    _update_item_state(
                        store,
                        item_id,
                        state="failed",
                        patch={"last_error": "对账确认远端文件仍存在于源盘回收站中", "reconcile_note": "remote_still_present"},
                    )
            else:
                if removed:
                    _update_item_state(store, item_id, state="succeeded", patch={"reconcile_note": "已对账确认远端文件已移除"})
                else:
                    _update_item_state(store, item_id, state="failed", patch={"last_error": "对账确认远端文件仍存在", "reconcile_note": "remote_still_present"})
    finally:
        if owns_storage and storage._owns_client:
            storage.client.close()

    drive_usage.invalidate_drive_usage_cache(owner_id, account_id, store=store)
    invalidate_model_reference_cache(owner_id)
    if action.startswith("outputs_") or action == "trash_restore":
        from . import native_outputs

        native_outputs.invalidate_native_outputs_cache(owner_id, store=store, account_id=account_id)
    return _finalize_job_state(store, job_id)


def mark_interrupted_drive_governance_on_startup(store) -> bool:
    """Fast local-DB pass in lifespan: mark crashed active jobs needs_reconcile and check pending recovery work."""
    has_work = False
    with store.db_lock():
        with store.Session.begin() as session:
            store.begin_immediate(session)
            rows = session.scalars(
                select(DriveCleanupJobRow).where(
                    DriveCleanupJobRow.state.in_(("queued", "running", "reconciling", "needs_reconcile"))
                )
            ).all()
            for r in rows:
                has_work = True
                if r.state in {"queued", "running", "reconciling"}:
                    r.state = "needs_reconcile"
                    r.updated_at = utcnow()
            if not has_work:
                stuck_output = session.scalar(
                    select(NativeOffloadedOutputRow.id).where(
                        NativeOffloadedOutputRow.state.in_(("offloading", "restoring"))
                    )
                )
                if stuck_output is not None:
                    has_work = True
    if not has_work:
        try:
            for m in store.list("gpu_model_library"):
                if m.get("state") == "offloading" and m.get("owner_id"):
                    has_work = True
                    break
        except Exception:
            pass
    return has_work


def reconcile_drive_governance_on_startup(store, *, drive_factory=None) -> dict[str, int]:
    """Startup reconciler registered in main.py lifespan (Spec Section 6.2).

    Recovers interrupted drive_cleanup_jobs, offloading model_library rows, and
    offloading/restoring native_offloaded_outputs without leaving dangling states.
    """
    from .repository import Repository

    repo = Repository(store)
    stats = {"jobs_reconciled": 0, "models_reconciled": 0, "outputs_reconciled": 0}

    # 1. Sweep expired previews & recover queued/running/needs_reconcile jobs
    job_targets: list[tuple[str, str, str | None]] = []
    with store.db_lock():
        with store.Session() as session:
            rows = session.scalars(
                select(DriveCleanupJobRow).where(
                    DriveCleanupJobRow.state.in_(("queued", "running", "reconciling", "needs_reconcile"))
                )
            ).all()
            for r in rows:
                if r.owner_id:
                    job_targets.append((r.owner_id, r.id, r.account_id))

    for owner_id, job_id, account_id in job_targets:
        try:
            custom_drive = drive_factory(owner_id, account_id) if drive_factory else None
            reconcile_cleanup_job(repo, owner_id, job_id, drive=custom_drive, allow_active=True)
            stats["jobs_reconciled"] += 1
        except Exception as exc:
            logger.warning("Startup reconcile for drive cleanup job %s deferred: %s", job_id, exc)
            try:
                with store.db_lock():
                    with store.Session.begin() as session:
                        store.begin_immediate(session)
                        jr = session.get(DriveCleanupJobRow, job_id)
                        if jr is not None:
                            jr.state = "needs_reconcile"
                            jr.updated_at = utcnow()
            except Exception:
                pass

    # 2. Recover standalone model_library rows stuck in 'offloading'
    try:
        all_models = store.list("gpu_model_library")
    except Exception:
        all_models = []
    for m in all_models:
        if m.get("state") != "offloading" or not m.get("owner_id"):
            continue
        owner_id = str(m["owner_id"])
        mid = str(m["id"])
        fid = str(m.get("offload_drive_file_id") or m.get("drive_file_id") or "")
        acct = m.get("offload_drive_account_id") or m.get("drive_account_id")
        if not fid:
            continue
        storage = drive_factory(owner_id, acct) if drive_factory else DriveStorage(
            {"id": f"reconcile-model-{mid}", "owner_id": owner_id}, repo, account_id=acct
        )
        owns = drive_factory is None
        try:
            owner_folder = drive_usage._find_owner_folder_readonly(storage, owner_id)
            remote_state, _ = _probe_drive_file_state(storage, fid, owner_folder_id=owner_folder)
            if remote_state in {"trashed", "deleted"}:
                repo.update(
                    "model_library",
                    mid,
                    {
                        "state": "remote_only",
                        "drive_file_id": None,
                        "drive_account_id": None,
                        "error": None,
                        "offload_job_id": None,
                        "offload_drive_file_id": None,
                        "offload_drive_account_id": None,
                    },
                    owner_id,
                )
                stats["models_reconciled"] += 1
            elif remote_state == "active":
                repo.update(
                    "model_library",
                    mid,
                    {
                        "state": "ready",
                        "offload_job_id": None,
                        "offload_drive_file_id": None,
                        "offload_drive_account_id": None,
                    },
                    owner_id,
                )
                stats["models_reconciled"] += 1
        except Exception as exc:
            logger.warning("Startup reconcile for offloading model %s deferred: %s", mid, exc)
        finally:
            if owns and storage._owns_client:
                storage.client.close()

    # 3. Recover standalone native_offloaded_outputs rows stuck in 'offloading' or 'restoring'
    output_targets: list[tuple[str, str, str, str | None, str]] = []
    with store.db_lock():
        with store.Session() as session:
            rows = session.scalars(
                select(NativeOffloadedOutputRow).where(
                    NativeOffloadedOutputRow.state.in_(("offloading", "restoring"))
                )
            ).all()
            for r in rows:
                if r.owner_id:
                    output_targets.append((r.owner_id, r.id, r.file_id, r.account_id, str(r.state or "")))

    for owner_id, row_id, fid, acct, st in output_targets:
        storage = drive_factory(owner_id, acct) if drive_factory else DriveStorage(
            {"id": f"reconcile-out-{row_id}", "owner_id": owner_id}, repo, account_id=acct
        )
        owns = drive_factory is None
        try:
            owner_folder = drive_usage._find_owner_folder_readonly(storage, owner_id)
            if st == "offloading":
                remote_state, _ = _probe_drive_file_state(storage, fid, owner_folder_id=owner_folder)
                if remote_state in {"trashed", "deleted"}:
                    with store.db_lock():
                        with store.Session.begin() as session:
                            store.begin_immediate(session)
                            rec = session.get(NativeOffloadedOutputRow, row_id)
                            if rec is not None and rec.state == "offloading":
                                rec.state = "offloaded"
                                rec.version += 1
                                rec.updated_at = utcnow()
                    stats["outputs_reconciled"] += 1
                elif remote_state == "active":
                    from . import drive_outputs_governance

                    with store.db_lock():
                        with store.Session.begin() as session:
                            store.begin_immediate(session)
                            rec = session.get(NativeOffloadedOutputRow, row_id)
                            if rec is not None and rec.state == "offloading":
                                session.delete(rec)
                    drive_outputs_governance.delete_native_pinned_thumb(owner_id, fid)
                    stats["outputs_reconciled"] += 1
            elif st == "restoring":
                # Reset interrupted restoring back to offloaded (restore_attempt_token is preserved for idempotent retry)
                with store.db_lock():
                    with store.Session.begin() as session:
                        store.begin_immediate(session)
                        rec = session.get(NativeOffloadedOutputRow, row_id)
                        if rec is not None and rec.state == "restoring":
                            rec.state = "offloaded"
                            rec.version += 1
                            rec.updated_at = utcnow()
                stats["outputs_reconciled"] += 1
        except Exception as exc:
            logger.warning("Startup reconcile for offloaded output %s deferred: %s", fid, exc)
        finally:
            if owns and storage._owns_client:
                storage.client.close()

    return stats


# ---------------------------------------------------------------------------
# Single-Model Offload Helper (shared by POST /api/gpu/model-library/{id}/offload-remote)
# ---------------------------------------------------------------------------


def offload_single_model_to_remote(
    repo,
    owner_id: str,
    model_id: str,
    *,
    body: dict[str, Any],
    idempotency_key: str,
    drive: DriveStorage | None = None,
) -> tuple[dict[str, Any], int]:
    """Single-model offload using either a preview_id OR exact resource fingerprint (no backdoors)."""
    if body.get("confirmed") is not True:
        raise APIError("CONFIRMATION_REQUIRED", "卸载操作必须明确确认 confirmed=true", 422)
    idem = str(idempotency_key or "").strip()
    if not idem:
        raise APIError("IDEMPOTENCY_KEY_REQUIRED", "写操作必须提供 Idempotency-Key 请求头", 422)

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
                        str(pdata.get("action") or "") != "models_offload_remote"
                        or len(cands) != 1
                        or str(cands[0].get("target_id") or "") != str(model_id)
                    ):
                        raise APIError(
                            "PREVIEW_TARGET_MISMATCH",
                            "预演批次与当前目标模型不匹配，请重新发起单模型卸载",
                            409,
                        )
        return execute_cleanup(
            repo,
            owner_id,
            preview_id=preview_id,
            confirmed=True,
            idempotency_key=idem,
            drive=drive,
            force_sync=True,
        )

    # Exact resource fingerprint path (expected_account_id + expected_drive_file_id + expected_version)
    expected_account_id = body.get("expected_account_id")
    expected_drive_file_id = str(body.get("expected_drive_file_id") or "").strip()
    expected_version = body.get("expected_version")
    delete_mode = str(body.get("delete_mode") or "trash").strip().lower()
    if not expected_drive_file_id or expected_version is None or isinstance(expected_version, bool):
        raise APIError(
            "FINGERPRINT_REQUIRED",
            "必须提供 preview_id 或精确资源指纹（expected_account_id、expected_drive_file_id、expected_version）",
            422,
        )

    row = repo.get("model_library", model_id, owner_id)
    if not row:
        raise APIError("NOT_FOUND", "模型不存在", 404)
    if str(row.get("drive_file_id") or "") != expected_drive_file_id:
        raise APIError("FINGERPRINT_MISMATCH", "模型绑定的 Drive 文件已变化，请刷新后重试", 409)
    if int(row.get("version") or 0) != int(expected_version):
        raise APIError("FINGERPRINT_MISMATCH", "模型记录已被修改，请刷新后重试", 409)
    from .accounts import AccountService

    default_acct = AccountService.default_account_id(owner_id)
    row_acct = row.get("drive_account_id")
    effective_row_acct = str(row_acct or default_acct or "")
    if expected_account_id and effective_row_acct and effective_row_acct != str(expected_account_id):
        raise APIError("FINGERPRINT_MISMATCH", "模型所属 Google Drive 账号不匹配", 409)

    preview = preview_cleanup(
        repo,
        owner_id,
        account_id=str(expected_account_id or row_acct or "") or None,
        action="models_offload_remote",
        delete_mode=delete_mode,
        params={"model_ids": [model_id]},
        drive=drive,
    )
    return execute_cleanup(
        repo,
        owner_id,
        preview_id=preview["preview_id"],
        confirmed=True,
        idempotency_key=idem,
        drive=drive,
        force_sync=True,
    )
