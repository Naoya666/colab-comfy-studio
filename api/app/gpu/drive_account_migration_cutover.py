"""Phase 1B cross-account Google Drive migration cutover, target publish/withdrawal,
uncovered dependency enforcement, restart reconciliation, and post-commit validation.

Import drive_account_migration helpers inside functions because that module re-exports our commands.

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§4.1–§4.5, §5.1–§5.3, §6.2–§6.3, §7.2, §8).
"""

from __future__ import annotations

import contextlib
import json
import secrets
import uuid
from datetime import datetime, timedelta
from typing import Any, Callable
from urllib.parse import quote

from sqlalchemy import select

from app.db import (
    DriveAccountMigrationCommandRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    DriveAccountMigrationPreviewRow,
    DriveAccountMigrationRefRow,
    DriveWorkspaceEntryRow,
    NativeOffloadedOutputRow,
    SettingRow,
    Store,
    utc_isoformat,
    utcnow,
)
from app.errors import APIError

from . import (
    account_lifecycle,
    drive_crypto,
    drive_encrypted_reader,
    drive_encryption_config,
    drive_encryption_session,
    drive_outputs_governance,
    drive_usage,
    native,
)
from .accounts import AccountService
from .drive import FOLDER_MIME, DriveStorage
from .drive_account_migration_controls import (
    _assert_expected_version,
    _check_existing_command_in_tx,
    _require_idempotency_key,
)
from .drive_account_migration_jobs_db import compute_account_migration_item_counts
from .drive_account_migration_rules import (
    DEFAULT_LEASE_TTL_SECONDS,
    DEFAULT_PREVIEW_TTL_SECONDS,
    parse_nonnegative_int,
)
from .drive_account_migration_staging import (
    _PauseAccountJobSignal,
    _RuntimeMetrics,
)
from .drive_account_migration_upload import (
    _AccountMigrationLeaseContext,
    _create_verified_target_folder,
    _fetch_file_meta,
    _generate_single_file_id,
    _stream_readback_hash,
    _verify_source_item_unchanged,
)
from .drive_encrypted_reader import DriveEncryptedReader, RemoteObjectMeta
from .drive_vault import (
    KEY_STATE_ACTIVE,
    KEY_STATE_DECRYPT_ONLY,
    DriveVaultError,
    DriveVaultStore,
    VaultScope,
)
from .native_drive_scope import native_drive_subdir
from .repository import GpuAccountRow, GpuFileRow, ModelLibraryRow, Repository
from .train_repository import (
    ACTIVE_FIZGIG_SESSION_STATES,
    FizgigSessionRow,
    TrainDatasetRow,
    TrainRunRow,
    is_uncleaned_train_run_row,
)

INPUT_LOADER_NODE_TYPES = frozenset(
    {
        "LoadImage",
        "LoadImageMask",
        "LoadImageOutput",
        "VHS_LoadVideo",
        "VHS_LoadVideoPath",
        "VHS_LoadAudioUpload",
        "LoadAudio",
        "LoadVideo",
    }
)


def _extract_workflow_input_candidates(doc: Any) -> set[str]:
    """Conservatively extract local ``input/`` relative filenames referenced by a ComfyUI workflow JSON."""
    refs: set[str] = set()
    if not isinstance(doc, dict):
        return refs

    def _clean_ref(val: Any) -> str | None:
        if not isinstance(val, str):
            return None
        s = val.strip().replace("\\", "/")
        if not s or "://" in s or s.endswith(" [output]") or s.endswith(" [temp]"):
            return None
        if s.endswith(" [input]"):
            s = s[: -len(" [input]")].strip()
        s = s.lstrip("/")
        if not s or ".." in s.split("/"):
            return None
        return s

    # UI graph format (`nodes` list)
    nodes = doc.get("nodes")
    if isinstance(nodes, list):
        for node in nodes:
            if not isinstance(node, dict):
                continue
            ntype = str(node.get("type") or "").strip()
            if ntype not in INPUT_LOADER_NODE_TYPES:
                continue
            wvals = node.get("widgets_values")
            if isinstance(wvals, list) and wvals:
                cand = _clean_ref(wvals[0])
                if cand:
                    refs.add(cand)
            elif isinstance(wvals, dict):
                for key in ("image", "video", "audio", "file"):
                    cand = _clean_ref(wvals.get(key))
                    if cand:
                        refs.add(cand)

    # API prompt format (`{node_id: {class_type, inputs}}`)
    for val in doc.values():
        if not isinstance(val, dict):
            continue
        ctype = str(val.get("class_type") or "").strip()
        if ctype not in INPUT_LOADER_NODE_TYPES:
            continue
        inputs = val.get("inputs")
        if isinstance(inputs, dict):
            for key in ("image", "video", "audio", "file"):
                cand = _clean_ref(inputs.get(key))
                if cand:
                    refs.add(cand)

    return refs


def _download_small_json_from_drive(drive: DriveStorage, file_id: str, *, max_bytes: int = 2 * 1024 * 1024) -> Any:
    resp = drive._request(
        "GET",
        f"{drive.base_url}/files/{quote(file_id, safe='')}",
        params={"alt": "media"},
        retryable=True,
    )
    if resp.status_code != 200 or len(resp.content) > max_bytes:
        return None
    try:
        return json.loads(resp.content.decode("utf-8"))
    except Exception:
        return None


def inspect_phase1b_uncovered_dependencies(
    repo: Repository,
    owner_id: str,
    *,
    source_account_id: str,
    target_account_id: str,
    subdir: str,
    src_drive: DriveStorage,
    dst_drive: DriveStorage | None = None,
    src_subdir_id: str | None = None,
    dst_subdir_id: str | None = None,
    src_permission_id: str = "",
    dst_permission_id: str = "",
    include_native_input: bool = False,
    src_input_sync_policy: str = "encrypted",
    rebind_source: bool = True,
    switch_default_storage: bool = False,
    effective_default_storage: str | None = None,
    vault_store: DriveVaultStore | None = None,
    stage: str | None = None,
) -> dict[str, Any]:
    """Detect uncovered plugins, models, datasets, training/Fizgig, encrypted subdirs, or workflow inputs (§5.3, §8).

    In Phase 1B (``extended_assets_enabled == False``), jobs with uncovered dependencies on Source A
    may only run isolated copy verification (``copy_only``) and MUST NOT execute business cutover.
    """
    from .drive_account_migration import (
        _store_of,
        _walk_subtree_files_readonly,
        get_migration_capabilities,
        list_folder_children_complete,
    )

    caps = get_migration_capabilities(stage)
    extended_enabled = bool(caps.get("extended_assets_enabled"))
    store = _store_of(repo)
    src_scope = VaultScope(owner_id, source_account_id, subdir)
    vstore = vault_store or DriveVaultStore()

    uncovered_plugins: list[str] = []
    uncovered_models: list[str] = []
    uncovered_datasets: list[str] = []
    uncovered_train_runs: list[str] = []
    active_fizgig_sessions: list[str] = []
    other_encrypted_subdirs: list[str] = []
    uncovered_workflow_inputs: list[str] = []

    with store.db_lock(), store.Session() as session:
        cur_default = effective_default_storage
        if cur_default is None:
            import hashlib

            storage_ident = hashlib.sha256(f"model-storage:{owner_id}".encode()).hexdigest()
            srow = session.get(GpuFileRow, storage_ident)
            if srow is not None and srow.owner_id == owner_id:
                cur_default = (srow.data or {}).get("account_id")
            if not cur_default:
                cur_default = AccountService.default_account_id(owner_id)

        if not extended_enabled:
            for mrow in session.scalars(select(ModelLibraryRow).where(ModelLibraryRow.owner_id == owner_id)).all():
                mdata = mrow.data or {}
                m_acct = mdata.get("account_id") or mdata.get("drive_account_id") or cur_default
                if m_acct == source_account_id:
                    uncovered_models.append(str(mrow.id))

            for drow in session.scalars(
                select(TrainDatasetRow).where(
                    TrainDatasetRow.owner_id == owner_id,
                    TrainDatasetRow.state != "deleted",
                )
            ).all():
                d_acct = (drow.data or {}).get("drive_account_id") or cur_default
                if d_acct == source_account_id:
                    uncovered_datasets.append(str(drow.id))

            # Check saved plugin settings for source account
            pl_setting_key = f"native-workspace-plugins:{owner_id}:{source_account_id}"
            pl_row = session.get(SettingRow, pl_setting_key)
            if pl_row is not None and isinstance(pl_row.data, dict):
                saved_eff = pl_row.data.get("committed_manifest") or {}
                if isinstance(saved_eff, dict) and saved_eff.get("plugins"):
                    for p in saved_eff["plugins"]:
                        if isinstance(p, dict) and p.get("path"):
                            uncovered_plugins.append(str(p["path"]))
                        elif isinstance(p, str) and p:
                            uncovered_plugins.append(p)

        for trow in session.scalars(
            select(TrainRunRow).where(
                TrainRunRow.owner_id == owner_id,
                TrainRunRow.state != "deleted",
            )
        ).all():
            t_acct = (trow.data or {}).get("drive_account_id") or cur_default
            if t_acct == source_account_id and is_uncleaned_train_run_row(trow):
                uncovered_train_runs.append(str(trow.id))

        for frow in session.scalars(
            select(FizgigSessionRow).where(
                FizgigSessionRow.owner_id == owner_id,
                FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)),
            )
        ).all():
            f_acct = (frow.data or {}).get("drive_account_id") or cur_default
            if f_acct == source_account_id:
                active_fizgig_sessions.append(str(frow.id))

        enc_subdirs, _enc_jobs = account_lifecycle._find_active_drive_encryption_protections(
            session, owner_id, source_account_id
        )
        if rebind_source or switch_default_storage:
            other_encrypted_subdirs = sorted(sd for sd in enc_subdirs if sd != subdir)

    # Inspect remote source A plugins/ & unmigrated input/ dependencies
    if src_subdir_id:
        top_children = list_folder_children_complete(src_drive, src_subdir_id, include_trashed=False)
        top_by_name: dict[str, list[dict[str, Any]]] = {}
        for ch in top_children:
            top_by_name.setdefault(str(ch.get("name") or ""), []).append(ch)

        if not extended_enabled:
            pl_dirs = [g for g in top_by_name.get("plugins", []) if g.get("mimeType") == FOLDER_MIME]
            if len(pl_dirs) == 1:
                pl_children = list_folder_children_complete(src_drive, str(pl_dirs[0]["id"]), include_trashed=False)
                for pch in pl_children:
                    pname = str(pch.get("name") or "")
                    pmime = str(pch.get("mimeType") or "")
                    if pname in {"head.json", "pending.json"} and pmime != FOLDER_MIME:
                        doc = _download_small_json_from_drive(src_drive, str(pch["id"]))
                        if isinstance(doc, dict):
                            plist = doc.get("plugins")
                            if isinstance(plist, list) and plist:
                                for p in plist:
                                    label = str(p.get("path") if isinstance(p, dict) else p)
                                    if label and label not in uncovered_plugins:
                                        uncovered_plugins.append(label)
                        else:
                            uncovered_plugins.append(f"plugins/{pname}")
                    elif pname == "objects" and pmime == FOLDER_MIME:
                        obj_children = list_folder_children_complete(src_drive, str(pch["id"]), include_trashed=False)
                        for och in obj_children:
                            oname = str(och.get("name") or "")
                            if oname.endswith(".tar.gz") and f"objects/{oname}" not in uncovered_plugins and not uncovered_plugins:
                                uncovered_plugins.append(f"objects/{oname}")

        # Check workflow input dependencies when native_input is NOT migrated (§2.2, §5.3)
        if not include_native_input and src_input_sync_policy != drive_encryption_config.INPUT_SYNC_POLICY_EPHEMERAL:
            in_dirs = [g for g in top_by_name.get("input", []) if g.get("mimeType") == FOLDER_MIME]
            if len(in_dirs) == 1:
                in_files, _, _ = _walk_subtree_files_readonly(
                    src_drive,
                    str(in_dirs[0]["id"]),
                    bucket="native_input",
                    category="input",
                    prefix="input",
                    self_permission_id=src_permission_id,
                )
                if in_files:
                    reader = DriveEncryptedReader(vault=vstore)
                    src_input_relpaths: set[str] = set()
                    enc_in = [f for f in in_files if f.get("source_encrypted")]
                    for f in in_files:
                        if not f.get("source_encrypted"):
                            lrel = str(f.get("logical_relpath") or "")
                            if lrel:
                                src_input_relpaths.add(lrel)
                    if enc_in:
                        in_hdrs = reader.inspect_headers_batch(
                            src_drive,
                            src_scope,
                            [
                                RemoteObjectMeta.from_drive_dict(
                                    f["_raw_drive_meta"], parent_relpath=str(f.get("parent_relpath") or "")
                                )
                                for f in enc_in
                            ],
                            use_cache=True,
                        )
                        for h in in_hdrs:
                            if h.readable and h.metadata is not None and h.metadata.relpath:
                                src_input_relpaths.add(str(h.metadata.relpath))

                    if src_input_relpaths:
                        # Check if target B already has alternative copies in B's input/
                        dst_input_relpaths: set[str] = set()
                        if dst_drive is not None and dst_subdir_id:
                            dst_top = list_folder_children_complete(dst_drive, dst_subdir_id, include_trashed=False)
                            dst_in_dirs = [
                                g for g in dst_top if g.get("name") == "input" and g.get("mimeType") == FOLDER_MIME
                            ]
                            if len(dst_in_dirs) == 1:
                                dst_in_files, _, _ = _walk_subtree_files_readonly(
                                    dst_drive,
                                    str(dst_in_dirs[0]["id"]),
                                    bucket="native_input",
                                    category="input",
                                    prefix="input",
                                    self_permission_id=dst_permission_id,
                                )
                                dst_scope = VaultScope(owner_id, target_account_id, subdir)
                                dst_enc_in = [f for f in dst_in_files if f.get("source_encrypted")]
                                for f in dst_in_files:
                                    if not f.get("source_encrypted") and f.get("logical_relpath"):
                                        dst_input_relpaths.add(str(f["logical_relpath"]))
                                if dst_enc_in:
                                    d_hdrs = reader.inspect_headers_batch(
                                        dst_drive,
                                        dst_scope,
                                        [
                                            RemoteObjectMeta.from_drive_dict(
                                                f["_raw_drive_meta"],
                                                parent_relpath=str(f.get("parent_relpath") or ""),
                                            )
                                            for f in dst_enc_in
                                        ],
                                        use_cache=True,
                                    )
                                    for h in d_hdrs:
                                        if h.readable and h.metadata is not None and h.metadata.relpath:
                                            dst_input_relpaths.add(str(h.metadata.relpath))

                        # Inspect workflows in user/ and warmup/ on Source A for references to unmigrated inputs
                        wf_files: list[dict[str, Any]] = []
                        for wf_top_name, wf_cat in (("user", "user"), ("warmup", "warmup")):
                            w_hits = [g for g in top_by_name.get(wf_top_name, []) if g.get("mimeType") == FOLDER_MIME]
                            if len(w_hits) == 1:
                                wf_sub, _, _ = _walk_subtree_files_readonly(
                                    src_drive,
                                    str(w_hits[0]["id"]),
                                    bucket="native_workspace",
                                    category=wf_cat,
                                    prefix=wf_top_name,
                                    self_permission_id=src_permission_id,
                                )
                                wf_files.extend(wf_sub)

                        referenced_inputs: set[str] = set()
                        for wf in wf_files:
                            if int(wf.get("source_size") or 0) > 2 * 1024 * 1024:
                                continue
                            doc = None
                            if wf.get("source_encrypted"):
                                with contextlib.suppress(Exception):
                                    _opened, raw_b = reader.read_decrypted_bytes(
                                        src_drive,
                                        src_scope,
                                        RemoteObjectMeta.from_drive_dict(
                                            wf["_raw_drive_meta"],
                                            parent_relpath=str(wf.get("parent_relpath") or ""),
                                        ),
                                        max_bytes=2 * 1024 * 1024,
                                        use_cache=True,
                                    )
                                    doc = json.loads(raw_b.decode("utf-8"))
                            elif str(wf.get("source_name") or "").lower().endswith(".json"):
                                doc = _download_small_json_from_drive(src_drive, str(wf["old_file_id"]))
                            if isinstance(doc, dict):
                                for cand in _extract_workflow_input_candidates(doc):
                                    if cand in src_input_relpaths and cand not in dst_input_relpaths:
                                        referenced_inputs.add(cand)
                        uncovered_workflow_inputs = sorted(referenced_inputs)

    summary_messages: list[str] = []
    if uncovered_plugins:
        summary_messages.append(f"源账号存在 {len(uncovered_plugins)} 项插件依赖（Phase 2 开放插件迁移前禁止切流）")
    if uncovered_models:
        summary_messages.append(f"源账号存在 {len(uncovered_models)} 项模型库依赖（Phase 2 开放模型迁移前禁止切流）")
    if uncovered_datasets:
        summary_messages.append(f"源账号存在 {len(uncovered_datasets)} 个炼丹数据集依赖（Phase 2 开放数据集迁移前禁止切流）")
    if uncovered_train_runs:
        summary_messages.append(f"源账号存在 {len(uncovered_train_runs)} 条未清理炼丹记录")
    if active_fizgig_sessions:
        summary_messages.append(f"源账号存在 {len(active_fizgig_sessions)} 个活跃原生 Fizgig 会话")
    if other_encrypted_subdirs:
        summary_messages.append(f"源账号仍有其他已启用客户端加密的子目录（{'、'.join(other_encrypted_subdirs)}）")
    if uncovered_workflow_inputs:
        summary_messages.append(
            f"工作流引用了 {len(uncovered_workflow_inputs)} 个未勾选迁移的 input/ 输入文件（{', '.join(uncovered_workflow_inputs[:5])}）"
        )

    has_uncovered = bool(
        uncovered_plugins
        or uncovered_models
        or uncovered_datasets
        or uncovered_train_runs
        or active_fizgig_sessions
        or other_encrypted_subdirs
        or uncovered_workflow_inputs
    )
    return {
        "has_uncovered": has_uncovered,
        "plugins": sorted(set(uncovered_plugins)),
        "models": sorted(set(uncovered_models)),
        "datasets": sorted(set(uncovered_datasets)),
        "train_runs": sorted(set(uncovered_train_runs)),
        "fizgig_sessions": sorted(set(active_fizgig_sessions)),
        "other_encrypted_subdirs": other_encrypted_subdirs,
        "workflow_inputs": uncovered_workflow_inputs,
        "summary_messages": summary_messages,
    }


def scan_target_formal_tree_readonly(
    dst_drive: DriveStorage,
    *,
    dst_scope: VaultScope,
    dst_subdir_id: str | None,
    dst_permission_id: str,
    vault_store: DriveVaultStore | None = None,
    ignore_file_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Enumerate existing formal files on Target B (excluding ``_migration_staging``) to detect conflicts or reuse (§6.1, §4.3)."""
    from .drive_account_migration import (
        ENCRYPTABLE_CATEGORIES,
        STAGING_RESERVED_DIR,
        _walk_subtree_files_readonly,
        list_folder_children_complete,
    )

    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    by_relpath: dict[str, dict[str, Any]] = {}
    by_logical_canon: dict[tuple[str, str], dict[str, Any]] = {}
    ignore_ids = ignore_file_ids or set()

    if not dst_subdir_id:
        return {
            "blockers": blockers,
            "warnings": warnings,
            "by_relpath": by_relpath,
            "by_logical_canon": by_logical_canon,
        }

    top_children = list_folder_children_complete(dst_drive, dst_subdir_id, include_trashed=False)
    top_by_name: dict[str, list[dict[str, Any]]] = {}
    for ch in top_children:
        cname = str(ch.get("name") or "")
        if cname == STAGING_RESERVED_DIR:
            continue
        top_by_name.setdefault(cname, []).append(ch)

    for name, group in top_by_name.items():
        if len(group) > 1 and name in {"user", "warmup", "workflows-archived", "output", "input", "plugins"}:
            blockers.append(
                {
                    "code": "DUPLICATE_FOLDER_CONFLICT",
                    "message": f"目标原生目录下存在 {len(group)} 个同名目录「{name}」",
                    "folder_ids": [str(g.get("id") or "") for g in group],
                }
            )

    formal_plan = (
        ("user", "native_workspace", "user"),
        ("warmup", "native_workspace", "warmup"),
        ("workflows-archived", "native_workspace", "archived"),
        ("output", "native_outputs", "output"),
        ("input", "native_input", "input"),
        ("plugins", "native_plugins", "plugin"),
    )
    raw_target_files: list[dict[str, Any]] = []
    for folder_name, bucket_name, cat_name in formal_plan:
        hits = [g for g in top_by_name.get(folder_name, []) if g.get("mimeType") == FOLDER_MIME]
        if len(hits) == 1:
            f_list, f_blockers, f_warnings = _walk_subtree_files_readonly(
                dst_drive,
                str(hits[0]["id"]),
                bucket=bucket_name,
                category=cat_name,
                prefix=folder_name,
                self_permission_id=dst_permission_id,
            )
            # Convert source-shared warnings on target B into SHARED_TARGET_BLOCKED (§6.1)
            for fw in f_warnings:
                if fw.get("code") == "SOURCE_FILE_SHARED":
                    blockers.append(
                        {
                            "code": "SHARED_TARGET_BLOCKED",
                            "message": f"目标现有文件「{fw.get('path')}」存在外部共享权限，首版要求目标对象权限仅含 B 自身",
                            "file_id": fw.get("file_id"),
                            "path": fw.get("path"),
                        }
                    )
                else:
                    warnings.append(fw)
            blockers.extend(f_blockers)
            for f in f_list:
                if f["old_file_id"] in ignore_ids:
                    continue
                raw_target_files.append(f)

    vstore = vault_store or DriveVaultStore()
    reader = DriveEncryptedReader(vault=vstore)
    enc_files = [f for f in raw_target_files if f.get("source_encrypted")]
    if enc_files:
        hdrs = reader.inspect_headers_batch(
            dst_drive,
            dst_scope,
            [
                RemoteObjectMeta.from_drive_dict(
                    f["_raw_drive_meta"],
                    parent_relpath=str(f.get("parent_relpath") or ""),
                )
                for f in enc_files
            ],
            use_cache=False,
        )
        for ef, hres in zip(enc_files, hdrs, strict=True):
            if hres.readable and hres.metadata is not None:
                ef["category"] = hres.metadata.cat
                ef["logical_relpath"] = hres.metadata.relpath
                ef["plain_sha256"] = str(hres.metadata.plain_sha256)
                ef["plain_size"] = int(hres.metadata.plain_size)
                ckey = (hres.metadata.cat, drive_crypto.canonical_collision_key(hres.metadata.relpath))
                by_logical_canon[ckey] = ef
            else:
                blockers.append(
                    {
                        "code": "TARGET_CORRUPT_OR_MISSING_KEY",
                        "file_id": ef["old_file_id"],
                        "path": ef.get("source_relpath"),
                        "message": f"目标目录既有密文「{ef.get('source_relpath')}」无法由目标密钥环验证读取（{hres.status}）",
                    }
                )

    for tf in raw_target_files:
        rel = str(tf.get("source_relpath") or "")
        if rel:
            by_relpath[rel] = tf
        if not tf.get("source_encrypted") and tf.get("category") in ENCRYPTABLE_CATEGORIES:
            lrel = str(tf.get("logical_relpath") or "")
            if lrel:
                with contextlib.suppress(drive_crypto.FormatError):
                    norm_l = drive_crypto.validate_relpath(str(tf["category"]), lrel)
                    ckey = (str(tf["category"]), drive_crypto.canonical_collision_key(norm_l))
                    by_logical_canon[ckey] = tf

    return {
        "blockers": blockers,
        "warnings": warnings,
        "by_relpath": by_relpath,
        "by_logical_canon": by_logical_canon,
    }


def _compute_target_encryption_config_patch(
    *,
    enc_mode: str,
    src_enc: dict[str, Any],
    dst_enc: dict[str, Any],
    opts: dict[str, Any],
    dst_active_kid: str | None,
    dst_active_confirmed: bool,
    dst_has_any_keys: bool,
    blockers: list[dict[str, Any]],
) -> dict[str, Any]:
    """Determine Target B's post-cutover encryption config patch and validate policy compatibility (§2.1, §4.4)."""
    dst_already_enabled = bool(dst_enc.get("enabled"))
    target_write_opt = opts.get("target_new_write_encryption")
    desired_input_policy = str(
        dst_enc.get("input_sync_policy")
        if dst_enc.get("ever_enabled")
        else (src_enc.get("input_sync_policy") or drive_encryption_config.INPUT_SYNC_POLICY_ENCRYPTED)
    )
    if (
        opts.get("include_scope", {}).get("native_input")
        and src_enc.get("input_sync_policy") != drive_encryption_config.INPUT_SYNC_POLICY_EPHEMERAL
        and dst_enc.get("ever_enabled")
        and dst_enc.get("input_sync_policy") == drive_encryption_config.INPUT_SYNC_POLICY_EPHEMERAL
    ):
        blockers.append(
            {
                "code": "INCOMPATIBLE_TARGET_INPUT_POLICY",
                "message": "目标账号输入同步策略为 ephemeral，不支持恢复历史 input/，请先修改目标输入策略或取消勾选历史输入",
            }
        )

    if enc_mode in {"encrypt_plaintext_only", "reencrypt_all"}:
        if not dst_active_kid or not dst_active_confirmed:
            blockers.append(
                {
                    "code": "MISSING_KEY",
                    "message": f"模式 {enc_mode} 切流前要求目标账号活动密钥已生成并完成备份确认",
                }
            )
        return {
            "enabled": True,
            "input_sync_policy": desired_input_policy,
            "active_key_id": dst_active_kid,
            "vault_initialized": True,
            "ever_enabled": True,
        }

    # enc_mode == "preserve": NEVER automatically turn off B's existing encryption (§2.1)!
    if dst_already_enabled:
        if target_write_opt is False:
            blockers.append(
                {
                    "code": "INCOMPATIBLE_TARGET_ENCRYPTION_POLICY",
                    "message": "preserve 模式禁止自动关闭目标账号 B 已启用的客户端加密",
                }
            )
        if not dst_active_kid or not dst_active_confirmed:
            blockers.append(
                {
                    "code": "MISSING_KEY",
                    "message": "目标账号 B 已启用客户端加密，但缺少已确认备份的活动密钥",
                }
            )
        return {
            "enabled": True,
            "input_sync_policy": str(dst_enc.get("input_sync_policy") or desired_input_policy),
            "active_key_id": dst_active_kid,
            "vault_initialized": True,
            "ever_enabled": True,
        }

    # dst_already_enabled is False
    if src_enc.get("enabled") and target_write_opt is None:
        blockers.append(
            {
                "code": "TARGET_WRITE_POLICY_UNSPECIFIED",
                "message": "源账号已启用客户端加密；preserve 模式切流前必须明确指定 target_new_write_encryption（true 或 false）",
            }
        )
    enable_new_writes = bool(target_write_opt) if target_write_opt is not None else False
    if enable_new_writes and (not dst_active_kid or not dst_active_confirmed):
        blockers.append(
            {
                "code": "MISSING_KEY",
                "message": "选择在目标账号 B 开启新文件加密写入（target_new_write_encryption=true）时，B 必须具备已确认备份的活动密钥",
            }
        )
    return {
        "enabled": enable_new_writes,
        "input_sync_policy": desired_input_policy,
        "active_key_id": dst_active_kid if enable_new_writes else dst_enc.get("active_key_id"),
        "vault_initialized": bool(enable_new_writes or dst_has_any_keys or dst_enc.get("vault_initialized")),
        "ever_enabled": bool(enable_new_writes or dst_enc.get("ever_enabled")),
    }


def _move_drive_file_parents_and_rename(
    drive: DriveStorage,
    *,
    file_id: str,
    add_parent_id: str,
    remove_parent_id: str,
    new_name: str,
) -> dict[str, Any]:
    """Move a file between folders and update its name on physical Google Drive v3."""
    params: dict[str, str] = {
        "fields": "id,name,mimeType,parents,trashed,ownedByMe,driveId,shared,version,headRevisionId,size,md5Checksum,sha256Checksum,appProperties,permissions(id,type,role,deleted)",
    }
    if add_parent_id != remove_parent_id:
        params["addParents"] = add_parent_id
        params["removeParents"] = remove_parent_id
    resp = drive._request(
        "PATCH",
        f"{drive.base_url}/files/{quote(file_id, safe='')}",
        params=params,
        json_body={"name": new_name},
        retryable=False,
    )
    return drive._ensure_ok(resp, "迁移目标对象发布移动")


def withdraw_uncommitted_published_items(
    store: Store,
    *,
    owner_id: str,
    job_id: str,
    dst_drive: DriveStorage,
    dst_permission_id: str,
) -> dict[str, Any]:
    """Reconcile by ID and move unmodified ``created`` objects back to ``_migration_staging/<job_id>`` (§4.2, §6.3, T07).

    Strictly forbidden after ``cutover_committed_at`` is set. Never touches ``reused`` or ``metadata_only``
    objects, and never overwrites/moves objects that were externally modified after publish.
    """
    from .drive_account_migration import _has_external_sharing

    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        if job.cutover_committed_at is not None:
            raise APIError("CUTOVER_ALREADY_COMMITTED", "已完成切流提交的作业禁止撤回目标发布对象", 409)
        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow)
                .where(DriveAccountMigrationItemRow.job_id == job_id)
                .order_by(DriveAccountMigrationItemRow.created_at.asc(), DriveAccountMigrationItemRow.id.asc())
            ).all()
        )

    withdrawn_count = 0
    isolated_items: list[dict[str, Any]] = []

    for it in items:
        if it.target_origin != "created":
            continue
        pub_ev = dict(it.publish_evidence_json or {})
        if it.checkpoint != "published" and not pub_ev:
            continue
        imeta = dict(it.meta_json or {})
        staged_parent_id = str(pub_ev.get("staged_parent_id") or imeta.get("staged_parent_id") or "").strip()
        staged_name = str(pub_ev.get("staged_remote_name") or imeta.get("staged_remote_name") or "").strip()
        formal_parent_id = str(pub_ev.get("intended_parent_id") or it.target_parent_id or "").strip()
        formal_name = str(pub_ev.get("intended_name") or "").strip()
        fid = str(it.new_file_id or "").strip()

        if not fid or not staged_parent_id or not staged_name:
            isolated_items.append(
                {
                    "item_id": it.id,
                    "new_file_id": fid or None,
                    "reason": "MISSING_STAGING_EVIDENCE",
                    "message": "缺少完整的隔离暂存回退元数据，保持发布保护隔离",
                }
            )
            continue

        try:
            st_code, meta = _fetch_file_meta(dst_drive, fid)
        except Exception as exc:
            isolated_items.append(
                {
                    "item_id": it.id,
                    "new_file_id": fid,
                    "reason": "REMOTE_RECONCILE_FAILED",
                    "message": f"查询目标文件状态失败：{str(exc)[:140]}",
                }
            )
            continue

        if st_code != 200 or meta is None or meta.get("trashed") is True:
            isolated_items.append(
                {
                    "item_id": it.id,
                    "new_file_id": fid,
                    "reason": "TARGET_MISSING_OR_TRASHED",
                    "message": "已发布目标副本已被外部删除或移入回收站，保持隔离对账",
                }
            )
            continue

        if meta.get("ownedByMe") is False or meta.get("driveId") or _has_external_sharing(meta, dst_permission_id):
            isolated_items.append(
                {
                    "item_id": it.id,
                    "new_file_id": fid,
                    "reason": "OWNERSHIP_OR_SHARING_CHANGED",
                    "message": "目标副本所有权或共享状态已改变，拒绝触碰",
                }
            )
            continue

        parents = list(meta.get("parents") or [])
        rem_name = str(meta.get("name") or "")
        rem_size = parse_nonnegative_int(meta.get("size"))
        rem_sha = str(meta.get("sha256Checksum") or "").strip().lower()
        rem_md5 = str(meta.get("md5Checksum") or "").strip().lower()
        rem_rev = str(meta.get("headRevisionId") or "").strip()
        exp_md5 = str(imeta.get("target_remote_md5") or imeta.get("target_md5") or "").strip().lower()
        exp_rev = str(imeta.get("target_revision") or "").strip()

        content_intact = (
            (it.target_size is None or rem_size == int(it.target_size))
            and (not it.target_digest or not rem_sha or rem_sha == it.target_digest.lower())
            and (not exp_md5 or not rem_md5 or rem_md5 == exp_md5)
            and (not exp_rev or not rem_rev or rem_rev == exp_rev)
        )
        if not content_intact:
            isolated_items.append(
                {
                    "item_id": it.id,
                    "new_file_id": fid,
                    "reason": "TARGET_MODIFIED_EXTERNALLY",
                    "message": "目标副本内容或修订版本已被外部修改，保持隔离不撤回",
                }
            )
            continue

        # Case 1: Already back in staging folder with staged name!
        if staged_parent_id in parents and formal_parent_id not in parents and rem_name == staged_name:
            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                row = session.get(DriveAccountMigrationItemRow, it.id)
                if row is not None:
                    row.target_parent_id = staged_parent_id
                    row.target_version = str(meta.get("version") or "") or row.target_version
                    row.checkpoint = "verified"
                    row.publish_evidence_json = {
                        **pub_ev,
                        "state": "withdrawn",
                        "withdrawn_at": utc_isoformat(utcnow()),
                    }
                    row.updated_at = utcnow()
            withdrawn_count += 1
            continue

        # Case 2: Located at expected formal parent with expected formal name -> move back to staging!
        if formal_parent_id and formal_parent_id in parents and (not formal_name or rem_name == formal_name):
            try:
                moved = _move_drive_file_parents_and_rename(
                    dst_drive,
                    file_id=fid,
                    add_parent_id=staged_parent_id,
                    remove_parent_id=formal_parent_id,
                    new_name=staged_name,
                )
            except Exception as exc:
                isolated_items.append(
                    {
                        "item_id": it.id,
                        "new_file_id": fid,
                        "reason": "WITHDRAW_MOVE_FAILED",
                        "message": f"移回隔离暂存失败：{str(exc)[:140]}",
                    }
                )
                continue

            moved_parents = list(moved.get("parents") or [])
            if staged_parent_id not in moved_parents or str(moved.get("name") or "") != staged_name:
                isolated_items.append(
                    {
                        "item_id": it.id,
                        "new_file_id": fid,
                        "reason": "WITHDRAW_VERIFY_MISMATCH",
                        "message": "移回暂存后父目录或文件名核验不符，保持发布保护隔离",
                    }
                )
                continue

            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                row = session.get(DriveAccountMigrationItemRow, it.id)
                if row is not None:
                    row.target_parent_id = staged_parent_id
                    row.target_version = str(moved.get("version") or "") or row.target_version
                    row.checkpoint = "verified"
                    row.publish_evidence_json = {
                        **pub_ev,
                        "state": "withdrawn",
                        "withdrawn_at": utc_isoformat(utcnow()),
                    }
                    row.updated_at = utcnow()
            withdrawn_count += 1
            continue

        isolated_items.append(
            {
                "item_id": it.id,
                "new_file_id": fid,
                "reason": "TARGET_MOVED_EXTERNALLY",
                "message": "目标副本已不在预期正式目录或名称已被外部改动，保持隔离不撤回",
            }
        )

    return {
        "all_withdrawn": len(isolated_items) == 0,
        "withdrawn_count": withdrawn_count,
        "isolated_items": isolated_items,
    }


def _ensure_formal_target_folder_hierarchy(
    dst_drive: DriveStorage,
    *,
    owner_id: str,
    subdir: str,
    dst_permission_id: str,
    folder_segments: list[str],
    job_id: str,
    folder_cache: dict[tuple[str, ...], str],
    lease_ctx: _AccountMigrationLeaseContext,
) -> tuple[str, str]:
    """Ensure ``AI-Studio/<owner_id>/<subdir>/<folder_segments...>`` exists on Target B during publish.

    Returns ``(owner_folder_id, leaf_folder_id)``.
    """
    from .drive_account_migration import _has_external_sharing, list_folder_children_complete

    base_chain = ("AI-Studio", owner_id, subdir)
    full_chain = (*base_chain, *folder_segments)

    parent_id = "root"
    owner_folder_id = ""
    built: list[str] = []

    for idx, seg in enumerate(full_chain):
        built.append(seg)
        cache_key = tuple(built)
        if cache_key in folder_cache:
            parent_id = folder_cache[cache_key]
            if idx == 1:
                owner_folder_id = parent_id
            continue

        lease_ctx.assert_alive_and_renew()
        matches = list_folder_children_complete(
            dst_drive,
            parent_id,
            include_trashed=False,
            name_filter=seg,
            folders_only=False,
        )
        folders = [m for m in matches if m.get("mimeType") == FOLDER_MIME]
        non_folders = [m for m in matches if m.get("mimeType") != FOLDER_MIME]
        if non_folders:
            raise APIError(
                "TARGET_DRIFTED",
                f"目标目录路径「{'/'.join(built)}」出现同名文件冲突，已中止发布",
                409,
            )
        if len(folders) > 1:
            raise APIError(
                "DUPLICATE_FOLDER_CONFLICT",
                f"目标目录路径「{'/'.join(built)}」存在多个同名目录冲突，已中止发布",
                409,
            )
        if len(folders) == 1:
            node = folders[0]
            if node.get("ownedByMe") is False or node.get("driveId") or _has_external_sharing(node, dst_permission_id):
                raise APIError(
                    "SHARED_TARGET_BLOCKED",
                    f"目标目录「{'/'.join(built)}」存在外部共享或非目标账号所有，已中止发布",
                    409,
                )
            fid = str(node["id"])
        else:
            prealloc_fid = _generate_single_file_id(dst_drive)
            created = _create_verified_target_folder(
                dst_drive,
                parent_id=parent_id,
                name=seg,
                prealloc_id=prealloc_fid,
                expected_permission_id=dst_permission_id,
                app_properties={"cgs_mig_created": "1", "cgs_mig_pub_job": job_id},
            )
            fid = str(created["id"])

        folder_cache[cache_key] = fid
        parent_id = fid
        if idx == 1:
            owner_folder_id = fid

    return owner_folder_id, parent_id


def _ensure_formal_owner_folder_hierarchy(
    dst_drive: DriveStorage,
    *,
    owner_id: str,
    dst_permission_id: str,
    folder_segments: list[str],
    job_id: str,
    folder_cache: dict[tuple[str, ...], str],
    lease_ctx: _AccountMigrationLeaseContext,
) -> tuple[str, str]:
    """Ensure ``AI-Studio/<owner_id>/<folder_segments...>`` exists on Target B (models/, datasets/).

    Returns ``(owner_folder_id, leaf_folder_id)``.
    """
    from .drive_account_migration import _has_external_sharing, list_folder_children_complete

    base_chain = ("AI-Studio", owner_id)
    full_chain = (*base_chain, *folder_segments)

    parent_id = "root"
    owner_folder_id = ""
    built: list[str] = []

    for idx, seg in enumerate(full_chain):
        built.append(seg)
        cache_key = tuple(built)
        if cache_key in folder_cache:
            parent_id = folder_cache[cache_key]
            if idx == 1:
                owner_folder_id = parent_id
            continue

        lease_ctx.assert_alive_and_renew()
        matches = list_folder_children_complete(
            dst_drive,
            parent_id,
            include_trashed=False,
            name_filter=seg,
            folders_only=False,
        )
        folders = [m for m in matches if m.get("mimeType") == FOLDER_MIME]
        non_folders = [m for m in matches if m.get("mimeType") != FOLDER_MIME]
        if non_folders:
            raise APIError(
                "TARGET_DRIFTED",
                f"目标目录路径「{'/'.join(built)}」出现同名文件冲突，已中止发布",
                409,
            )
        if len(folders) > 1:
            raise APIError(
                "DUPLICATE_FOLDER_CONFLICT",
                f"目标目录路径「{'/'.join(built)}」存在多个同名目录冲突，已中止发布",
                409,
            )
        if len(folders) == 1:
            node = folders[0]
            if node.get("ownedByMe") is False or node.get("driveId") or _has_external_sharing(node, dst_permission_id):
                raise APIError(
                    "SHARED_TARGET_BLOCKED",
                    f"目标目录「{'/'.join(built)}」存在外部共享或非目标账号所有，已中止发布",
                    409,
                )
            fid = str(node["id"])
        else:
            prealloc_fid = _generate_single_file_id(dst_drive)
            created = _create_verified_target_folder(
                dst_drive,
                parent_id=parent_id,
                name=seg,
                prealloc_id=prealloc_fid,
                expected_permission_id=dst_permission_id,
                app_properties={"cgs_mig_created": "1", "cgs_mig_pub_job": job_id},
            )
            fid = str(created["id"])

        folder_cache[cache_key] = fid
        parent_id = fid
        if idx == 1:
            owner_folder_id = fid

    return owner_folder_id, parent_id


def preview_migration_cutover(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    excluded_groups: list[str] | None = None,
    excluded_file_ids: list[str] | None = None,
    excluded_offloaded_file_ids: list[str] | None = None,
    target_new_write_encryption: bool | None = None,
    confirm_target_config_impact: bool = False,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    ttl_seconds: int = DEFAULT_PREVIEW_TTL_SECONDS,
    stage: str | None = None,
    now: datetime | None = None,
    verify_external_source_fn: Callable[..., tuple[bool, str | None]] | None = None,
) -> dict[str, Any]:
    """Read-only final pre-cutover verification & short-lived cutover preview issuance (§4.3, §7.2)."""
    from .drive_account_migration import (
        ENCRYPTABLE_CATEGORIES,
        STAGING_RESERVED_DIR,
        _has_external_sharing,
        _sha256_json,
        _store_of,
        _walk_subtree_files_readonly,
        detect_scope_drift_after_pause,
        get_migration_capabilities,
        list_folder_children_complete,
        probe_physical_drive_identity,
        require_migration_capability,
        sweep_expired_migration_previews,
        verify_physical_identity_unchanged,
    )

    require_migration_capability("cutover_enabled", stage=stage)
    caps = get_migration_capabilities(stage)
    store = _store_of(repo)
    current = now or utcnow()
    sweep_expired_migration_previews(store, owner_id, now=current)

    excl_groups = {str(g).strip() for g in (excluded_groups or []) if str(g).strip()}
    unknown_groups = {
        g
        for g in excl_groups
        if g != "native_outputs" and not (caps.get("extended_assets_enabled") and g.startswith("dataset:"))
    }
    if unknown_groups:
        raise APIError(
            "DEPENDENCY_BLOCKED",
            f"仅允许在切流预演跳过独立可选作品组（native_outputs）或整组可选数据集（dataset:<id>），禁止跳过核心依赖组：{', '.join(sorted(unknown_groups))}",
            409,
        )
    excl_fids = {str(f).strip() for f in (excluded_file_ids or []) if str(f).strip()}
    excl_off_fids = {str(f).strip() for f in (excluded_offloaded_file_ids or []) if str(f).strip()}

    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        if job.phase_mode == "copy_only":
            raise APIError("MIGRATION_PHASE_DISABLED", "隔离复制验证作业（copy_only）禁止升级为业务切流", 409)
        if job.cutover_committed_at is not None:
            raise APIError("CUTOVER_ALREADY_COMMITTED", "该迁移作业已完成切流提交", 409)
        if job.state != "awaiting_cutover":
            raise APIError("INVALID_JOB_STATE", f"当前作业状态（{job.state}）不允许生成切流预演，需处于 awaiting_cutover", 409)

        init_prev = session.get(DriveAccountMigrationPreviewRow, job.preview_id)
        if init_prev is None:
            raise APIError("PREVIEW_NOT_FOUND", "找不到初始迁移预演快照", 404)

        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow)
                .where(DriveAccountMigrationItemRow.job_id == job_id)
                .order_by(DriveAccountMigrationItemRow.created_at.asc(), DriveAccountMigrationItemRow.id.asc())
            ).all()
        )
        refs = list(
            session.scalars(
                select(DriveAccountMigrationRefRow)
                .where(DriveAccountMigrationRefRow.job_id == job_id)
                .order_by(DriveAccountMigrationRefRow.created_at.asc(), DriveAccountMigrationRefRow.id.asc())
            ).all()
        )
        src_id = str(job.source_account_id)
        dst_id = str(job.target_account_id)
        subdir = str(job.subdir)
        job_version = int(job.version or 0)
        frozen_src_identity = dict(job.source_identity_json or {})
        frozen_dst_identity = dict(job.target_identity_json or {})
        opts = dict(job.options_json or {})
        if target_new_write_encryption is not None:
            opts = {**opts, "target_new_write_encryption": bool(target_new_write_encryption)}
        topology = dict(job.topology_json or {})
        key_prep = dict(job.key_prep_json or {})
        init_scope = dict(init_prev.scope_json or {})

    from .drive_account_migration_colab import find_migration_relay_instances

    unresolved_relays = find_migration_relay_instances(repo, owner_id, job_id=job_id, include_deleted=False)
    if unresolved_relays:
        raise APIError(
            "RECONCILE_REQUIRED",
            "存在尚未确认销毁的 Colab CPU 中转实例，为防止滞后请求并发写入已阻断切流，请待实例对账完成后再试",
            409,
        )

    # Validate item-level optional exclusions
    mandatory_excluded = [
        it.old_file_id for it in items if it.old_file_id in excl_fids and it.bucket != "native_outputs"
    ]
    if mandatory_excluded:
        raise APIError(
            "DEPENDENCY_BLOCKED",
            f"禁止在切流时跳过必需工作区或非可选条目：{', '.join(mandatory_excluded[:5])}",
            409,
        )

    selected_items: list[DriveAccountMigrationItemRow] = []
    skipped_items: list[DriveAccountMigrationItemRow] = []
    for it in items:
        if it.bucket in excl_groups or (it.group_id and it.group_id in excl_groups) or it.old_file_id in excl_fids:
            skipped_items.append(it)
        else:
            selected_items.append(it)

    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    not_ready = [
        it.old_file_id
        for it in selected_items
        if it.state != "done" or it.checkpoint not in {"verified", "verified_reuse", "reference_ready", "published"}
    ]
    if not_ready:
        blockers.append(
            {
                "code": "ITEMS_NOT_READY",
                "file_ids": not_ready[:20],
                "message": f"仍有 {len(not_ready)} 个选中条目尚未完成传输与校验，不能切流",
            }
        )

    owns_src = source_storage is None
    owns_dst = target_storage is None
    src_drive = source_storage or DriveStorage.for_physical_account(repo, owner_id, src_id)
    dst_drive = target_storage or DriveStorage.for_physical_account(repo, owner_id, dst_id)

    try:
        if str(getattr(src_drive, "account_id", "")) != src_id:
            raise APIError("PHYSICAL_ACCOUNT_CHANGED", "源物理存储客户端账号不匹配", 409)
        if str(getattr(dst_drive, "account_id", "")) != dst_id:
            raise APIError("PHYSICAL_ACCOUNT_CHANGED", "目标物理存储客户端账号不匹配", 409)
        _, _, src_meta = drive_usage.resolve_physical_drive_account(repo, owner_id, src_id)
        _, _, dst_meta = drive_usage.resolve_physical_drive_account(repo, owner_id, dst_id)

        live_src_id = probe_physical_drive_identity(
            src_drive, owner_id, subdir=subdir, oauth_config_id=src_meta.get("oauth_config_id"), is_target=False
        )
        live_dst_id = probe_physical_drive_identity(
            dst_drive, owner_id, subdir=subdir, oauth_config_id=dst_meta.get("oauth_config_id"), is_target=True
        )
        blockers.extend(live_src_id["blockers"])
        blockers.extend(live_dst_id["blockers"])

        try:
            verify_physical_identity_unchanged(src_drive, frozen_src_identity)
        except APIError as exc:
            blockers.append({"code": exc.code, "message": f"源账号身份变化：{exc.message}"})
        try:
            verify_physical_identity_unchanged(dst_drive, frozen_dst_identity)
        except APIError as exc:
            blockers.append({"code": exc.code, "message": f"目标账号身份变化：{exc.message}"})
        for fkey, exp_fid in (frozen_src_identity.get("folders") or {}).items():
            if exp_fid and live_src_id["folders"].get(fkey) != exp_fid:
                blockers.append({"code": "SOURCE_DRIFTED", "message": f"源账号目录 {fkey} ID 已改变，已阻断切流"})
        for fkey, exp_fid in (frozen_dst_identity.get("folders") or {}).items():
            if exp_fid and live_dst_id["folders"].get(fkey) != exp_fid:
                blockers.append({"code": "TARGET_DRIFTED", "message": f"目标账号既有目录 {fkey} ID 已改变，已阻断切流"})

        src_pid = str(live_src_id.get("permission_id") or "")
        dst_pid = str(live_dst_id.get("permission_id") or "")
        src_scope = VaultScope(owner_id, src_id, subdir)
        dst_scope = VaultScope(owner_id, dst_id, subdir)
        vstore = vault or DriveVaultStore()
        metrics = _RuntimeMetrics()

        # 1. Re-verify every selected item on both A and B (§4.3 #1)
        staging_job_folder_id = str(key_prep.get("staging_job_folder_id") or "").strip()
        for it in selected_items:
            if it.target_origin == "metadata_only":
                continue
            try:
                _verify_source_item_unchanged(src_drive, it, expected_permission_id=src_pid)
            except Exception as exc:
                blockers.append(
                    {
                        "code": getattr(exc, "code", "SOURCE_DRIFTED"),
                        "file_id": it.old_file_id,
                        "message": getattr(exc, "message", str(exc)),
                    }
                )
                continue

            if not it.new_file_id:
                blockers.append(
                    {
                        "code": "TARGET_DRIFTED",
                        "file_id": it.old_file_id,
                        "message": f"条目 {it.old_file_id} 缺少目标文件 ID",
                    }
                )
                continue

            st_b, meta_b = _fetch_file_meta(dst_drive, it.new_file_id)
            if st_b != 200 or meta_b is None or meta_b.get("trashed") is True:
                blockers.append(
                    {
                        "code": "TARGET_DRIFTED",
                        "file_id": it.old_file_id,
                        "new_file_id": it.new_file_id,
                        "message": f"目标文件 {it.new_file_id} 在等待切流期间被删除或移入回收站",
                    }
                )
                continue
            if meta_b.get("ownedByMe") is False or meta_b.get("driveId") or _has_external_sharing(meta_b, dst_pid):
                blockers.append(
                    {
                        "code": "SHARED_TARGET_BLOCKED",
                        "file_id": it.old_file_id,
                        "new_file_id": it.new_file_id,
                        "message": f"目标文件 {it.new_file_id} 所有权或外部共享权限异常",
                    }
                )
                continue

            imeta = dict(it.meta_json or {})
            parents_b = list(meta_b.get("parents") or [])
            if it.target_origin == "created" and it.checkpoint != "published":
                exp_parent = str(imeta.get("staged_parent_id") or it.target_parent_id or staging_job_folder_id)
                exp_name = str(imeta.get("staged_remote_name") or "")
                if (exp_parent and exp_parent not in parents_b) or (
                    exp_name and str(meta_b.get("name") or "") != exp_name
                ):
                    blockers.append(
                        {
                            "code": "TARGET_DRIFTED",
                            "file_id": it.old_file_id,
                            "new_file_id": it.new_file_id,
                            "message": f"目标暂存副本 {it.new_file_id} 已被外部移动或改名",
                        }
                    )
                    continue

            exp_sz = int(it.target_size if it.target_size is not None else (it.source_size or 0))
            if parse_nonnegative_int(meta_b.get("size")) != exp_sz:
                blockers.append(
                    {
                        "code": "TARGET_DRIFTED",
                        "file_id": it.old_file_id,
                        "new_file_id": it.new_file_id,
                        "message": f"目标副本 {it.new_file_id} 字节长度已被外部修改",
                    }
                )
                continue
            if it.target_digest:
                rem_sha = str(meta_b.get("sha256Checksum") or "").strip().lower()
                if len(rem_sha) == 64:
                    if rem_sha != it.target_digest.lower():
                        blockers.append(
                            {
                                "code": "TARGET_DRIFTED",
                                "file_id": it.old_file_id,
                                "new_file_id": it.new_file_id,
                                "message": f"目标副本 {it.new_file_id} 摘要已被外部修改",
                            }
                        )
                        continue
                else:
                    _, rb_sha, _ = _stream_readback_hash(dst_drive, it.new_file_id, expected_size=exp_sz, metrics=metrics)
                    if rb_sha.lower() != it.target_digest.lower():
                        blockers.append(
                            {
                                "code": "TARGET_DRIFTED",
                                "file_id": it.old_file_id,
                                "new_file_id": it.new_file_id,
                                "message": f"目标副本 {it.new_file_id} 回读摘要已被外部修改",
                            }
                        )
                        continue

            crypto_op = str(imeta.get("crypto_op") or ("cipher_passthrough" if it.source_encrypted else "plain_copy"))
            if crypto_op in {"cipher_passthrough", "seal_plaintext", "reencrypt_ciphertext"}:
                reader = DriveEncryptedReader(vault=vstore)
                hres = reader.inspect_header(
                    dst_drive,
                    dst_scope,
                    RemoteObjectMeta.from_drive_dict(
                        meta_b, parent_relpath=f"{STAGING_RESERVED_DIR}/{job_id}"
                    ),
                    expected_category=it.category,
                    use_cache=False,
                )
                if not hres.readable or hres.metadata is None or hres.key_id != it.target_key_id:
                    blockers.append(
                        {
                            "code": "MISSING_KEY" if hres.status == drive_encrypted_reader.STATUS_MISSING_KEY else "CORRUPT_CIPHERTEXT",
                            "file_id": it.old_file_id,
                            "new_file_id": it.new_file_id,
                            "message": f"目标密文 {it.new_file_id} 无法由目标账号密钥环解密核验（{hres.status}）",
                        }
                    )

        # 2. Full paginated rescan of A for external new core files (§4.3 #1, T03, T07)
        src_subdir_id = live_src_id["folders"].get("subdir_folder_id")
        known_source_ids = (
            {it.old_file_id for it in items}
            | {str(x.get("old_file_id")) for x in (init_scope.get("superseded_plaintexts") or []) if isinstance(x, dict)}
            | {str(x.get("old_file_id")) for x in (init_scope.get("retained_unreadable") or []) if isinstance(x, dict)}
            | set(str(x) for x in (init_scope.get("retained_outputs_ids") or []))
            | set(str(x) for x in (init_scope.get("plugin_unreferenced_archive_ids") or []))
            | set(str(x) for x in (opts.get("excluded_file_ids") or []))
        )
        if src_subdir_id:
            src_top = list_folder_children_complete(src_drive, src_subdir_id, include_trashed=False)
            src_top_map: dict[str, list[dict[str, Any]]] = {}
            for ch in src_top:
                src_top_map.setdefault(str(ch.get("name") or ""), []).append(ch)
            core_live_ids: set[str] = set()
            core_scan_plan = [("user", "user"), ("warmup", "warmup"), ("workflows-archived", "archived")]
            if caps.get("extended_assets_enabled") and opts.get("include_scope", {}).get("native_plugins"):
                core_scan_plan.append(("plugins", "plugin"))
            if opts.get("include_scope", {}).get("native_input") and (
                (init_scope.get("source_encryption") or {}).get("input_sync_policy")
                != drive_encryption_config.INPUT_SYNC_POLICY_EPHEMERAL
            ):
                core_scan_plan.append(("input", "input"))
            for fname, fcat in core_scan_plan:
                hits = [g for g in src_top_map.get(fname, []) if g.get("mimeType") == FOLDER_MIME]
                if len(hits) == 1:
                    f_list, f_blk, _ = _walk_subtree_files_readonly(
                        src_drive,
                        str(hits[0]["id"]),
                        bucket="native_workspace",
                        category=fcat,
                        prefix=fname,
                        self_permission_id=src_pid,
                    )
                    blockers.extend(f_blk)
                    for f in f_list:
                        core_live_ids.add(str(f["old_file_id"]))
            drift_res = detect_scope_drift_after_pause(
                frozen_item_ids=known_source_ids,
                current_remote_ids=core_live_ids,
                core_remote_ids=core_live_ids,
            )
            if drift_res["blocked"]:
                blockers.append(
                    {
                        "code": "SOURCE_DRIFTED",
                        "added_core_file_ids": drift_res["added_core_file_ids"],
                        "message": f"等待切流期间源端新增了 {len(drift_res['added_core_file_ids'])} 个核心文件，请终止当前作业并重新预演",
                    }
                )

        # 3. Full paginated rescan of Target B formal directories for conflicts (§4.3 #1)
        dst_subdir_id = live_dst_id["folders"].get("subdir_folder_id")
        own_new_ids = {str(it.new_file_id) for it in items if it.new_file_id}
        dst_formal = scan_target_formal_tree_readonly(
            dst_drive,
            dst_scope=dst_scope,
            dst_subdir_id=dst_subdir_id,
            dst_permission_id=dst_pid,
            vault_store=vstore,
            ignore_file_ids={str(it.new_file_id) for it in selected_items if it.target_origin == "created" and it.new_file_id},
        )
        blockers.extend(dst_formal["blockers"])
        warnings.extend(dst_formal["warnings"])

        for it in selected_items:
            if it.target_origin != "created":
                continue
            if (it.meta_json or {}).get("target_root") == "owner":
                continue
            tpath = str(it.target_path or "")
            if tpath in dst_formal["by_relpath"]:
                hit = dst_formal["by_relpath"][tpath]
                if hit["old_file_id"] not in own_new_ids:
                    blockers.append(
                        {
                            "code": "TARGET_DRIFTED",
                            "file_id": it.old_file_id,
                            "target_path": tpath,
                            "message": f"目标正式路径「{tpath}」出现计划外同名文件（{hit['old_file_id']}），已阻断切流",
                        }
                    )
            imeta = dict(it.meta_json or {})
            lrel = str(imeta.get("logical_relpath") or "")
            if it.category in ENCRYPTABLE_CATEGORIES and it.category != "output" and lrel:
                with contextlib.suppress(drive_crypto.FormatError):
                    norm_l = drive_crypto.validate_relpath(str(it.category), lrel)
                    ckey = (str(it.category), drive_crypto.canonical_collision_key(norm_l))
                    if ckey in dst_formal["by_logical_canon"]:
                        hit = dst_formal["by_logical_canon"][ckey]
                        if hit["old_file_id"] not in own_new_ids:
                            blockers.append(
                                {
                                    "code": "TARGET_DRIFTED",
                                    "file_id": it.old_file_id,
                                    "logical_relpath": norm_l,
                                    "message": f"目标工作区逻辑路径「{norm_l}」出现计划外冲突文件，已阻断切流",
                                }
                            )

        # 4. Re-verify encryption configs, Vault keys, uncovered Phase 1B dependencies, and topology (§4.3 #2)
        src_enc = drive_encryption_config.load_encryption_config(store, src_scope)
        dst_enc = drive_encryption_config.load_encryption_config(store, dst_scope)
        exp_src_pv = int((init_scope.get("source_encryption") or {}).get("policy_version") or 0)
        exp_dst_pv = int((init_scope.get("target_encryption") or {}).get("policy_version") or 0)
        if int(src_enc.get("policy_version") or 0) != exp_src_pv:
            blockers.append({"code": "POLICY_VERSION_CONFLICT", "message": "源账号加密策略版本已变化，请重新预演"})
        if int(dst_enc.get("policy_version") or 0) != exp_dst_pv:
            blockers.append({"code": "POLICY_VERSION_CONFLICT", "message": "目标账号加密策略版本已变化，请重新预演"})

        dst_active_kid: str | None = None
        dst_active_confirmed = False
        dst_usable_kids: set[str] = set()
        try:
            dst_vst = vstore.get_status(dst_scope)
            if dst_vst.vault_present:
                dst_active_kid = dst_vst.active_key_id
                for k in dst_vst.keys:
                    if k.state in {KEY_STATE_ACTIVE, KEY_STATE_DECRYPT_ONLY}:
                        dst_usable_kids.add(k.key_id)
                    if k.key_id == dst_vst.active_key_id and k.backup_confirmed:
                        dst_active_confirmed = True
        except (DriveVaultError, drive_crypto.InvalidKeyError) as exc:
            blockers.append({"code": "VAULT_CORRUPT", "message": f"目标账号密钥环读取失败：{str(exc)[:140]}"})

        enc_mode = str(opts.get("encryption_mode") or "preserve")
        effective_dst_active_kid = dst_active_kid or dst_enc.get("active_key_id")
        target_enc_patch = _compute_target_encryption_config_patch(
            enc_mode=enc_mode,
            src_enc=src_enc,
            dst_enc=dst_enc,
            opts=opts,
            dst_active_kid=effective_dst_active_kid,
            dst_active_confirmed=dst_active_confirmed,
            dst_has_any_keys=bool(dst_usable_kids),
            blockers=blockers,
        )
        if enc_mode == "preserve" and dst_enc.get("enabled"):
            has_plain_encryptable = any(
                it.category in ENCRYPTABLE_CATEGORIES
                and str((it.meta_json or {}).get("crypto_op") or "plain_copy") == "plain_copy"
                for it in selected_items
            )
            if has_plain_encryptable:
                blockers.append(
                    {
                        "code": "INCOMPATIBLE_TARGET_ENCRYPTION_POLICY",
                        "message": "目标账号 B 已启用加密写入，preserve 模式迁入历史明文不兼容，请改选 encrypt_plaintext_only 或 reencrypt_all 重新预演",
                    }
                )

        target_dependents = list(topology.get("target_existing_dependents") or [])
        if (
            target_dependents
            and bool(target_enc_patch.get("enabled")) != bool(dst_enc.get("enabled"))
            and not confirm_target_config_impact
            and opts.get("confirm_target_config_impact") is not True
        ):
            blockers.append(
                {
                    "code": "CONFIRMATION_REQUIRED",
                    "target_existing_dependents": target_dependents,
                    "message": f"本次切流将修改目标账号 B 的加密策略并影响既有绑定账号（{', '.join(target_dependents)}），需显式确认 confirm_target_config_impact=true",
                }
            )

        rebind_ids = list(topology.get("rebind_account_ids") or [])
        will_switch_default = bool(topology.get("will_switch_default_storage", False))
        exp_default_storage = topology.get("effective_default_storage_account_id") or topology.get(
            "current_default_storage_account_id"
        )

        # Live Phase 1B uncovered dependency check (§5.3, §8 Phase 1B)
        include_in_eff = bool(opts.get("include_scope", {}).get("native_input")) and ("native_input" not in excl_groups)
        uncovered = inspect_phase1b_uncovered_dependencies(
            repo,
            owner_id,
            source_account_id=src_id,
            target_account_id=dst_id,
            subdir=subdir,
            src_drive=src_drive,
            dst_drive=dst_drive,
            src_subdir_id=src_subdir_id,
            dst_subdir_id=dst_subdir_id,
            src_permission_id=src_pid,
            dst_permission_id=dst_pid,
            include_native_input=include_in_eff,
            src_input_sync_policy=str(src_enc.get("input_sync_policy") or "encrypted"),
            rebind_source=(src_id in rebind_ids),
            switch_default_storage=will_switch_default,
            effective_default_storage=exp_default_storage,
            vault_store=vstore,
            stage=stage,
        )
        if uncovered["has_uncovered"]:
            blockers.append(
                {
                    "code": "DEPENDENCY_BLOCKED",
                    "uncovered_dependencies": uncovered,
                    "message": "存在未覆盖的插件、模型、数据集或训练依赖，Phase 1B 禁止执行业务切流："
                    + "；".join(uncovered["summary_messages"]),
                }
            )

        # Phase 2 extended asset cutover planning: models, datasets, plugin settings (§5.1, §5.4, §5.5)
        model_updates_plan: list[dict[str, Any]] = []
        retained_model_ids: list[str] = []
        dataset_updates_plan: list[dict[str, Any]] = []
        retained_dataset_ids: list[str] = []
        plugin_settings_migration: dict[str, Any] | None = None

        if caps.get("extended_assets_enabled"):
            from . import drive_account_migration_extended as ext_mig

            selected_by_old = {str(it.old_file_id): it for it in selected_items}
            model_updates_plan, retained_model_ids, mod_blks = ext_mig.build_model_cutover_plan(
                repo,
                owner_id=owner_id,
                job_id=job_id,
                source_account_id=src_id,
                target_account_id=dst_id,
                selected_items_by_old_id=selected_by_old,
                refs=refs,
                src_drive=src_drive,
                fetch_file_meta_fn=_fetch_file_meta,
                verify_external_source_fn=verify_external_source_fn,
            )
            blockers.extend(mod_blks)

            dataset_updates_plan, retained_dataset_ids, ds_blks = ext_mig.verify_datasets_for_cutover(
                store,
                owner_id=owner_id,
                source_account_id=src_id,
                target_account_id=dst_id,
                refs=refs,
                selected_items=selected_items,
                excluded_groups=excl_groups,
                src_drive=src_drive,
                fetch_file_meta_fn=_fetch_file_meta,
            )
            blockers.extend(ds_blks)

            # Check owner-rooted Target B paths for unexpected conflicts before publishing
            dst_owner_fid = live_dst_id["folders"].get("owner_folder_id")
            if dst_owner_fid:
                for it in selected_items:
                    if it.target_origin != "created" or (it.meta_json or {}).get("target_root") != "owner":
                        continue
                    tpath = str(it.target_path or "").strip("/")
                    segs = [s for s in tpath.split("/") if s]
                    hit_b, hit_blks = ext_mig._lookup_child_path_readonly(
                        dst_drive,
                        dst_owner_fid,
                        segs,
                        permission_id=dst_pid,
                        list_children_fn=list_folder_children_complete,
                        has_external_sharing_fn=_has_external_sharing,
                    )
                    blockers.extend(hit_blks)
                    if hit_b is not None and str(hit_b.get("id") or "") not in own_new_ids:
                        blockers.append(
                            {
                                "code": "TARGET_DRIFTED",
                                "file_id": it.old_file_id,
                                "target_path": tpath,
                                "message": f"目标正式路径「{tpath}」出现计划外同名文件（{hit_b.get('id')}），已阻断切流",
                            }
                        )

            pl_ref = next((r for r in refs if r.entity_type == "plugin_settings"), None)
            if pl_ref is not None and isinstance(pl_ref.mapping_json, dict):
                plugin_settings_migration = dict(pl_ref.mapping_json)

        covered_model_ids = {str(m["model_id"]) for m in model_updates_plan if m.get("model_id")}
        covered_dataset_ids = {str(d["dataset_id"]) for d in dataset_updates_plan if d.get("dataset_id")}

        # Dry-run DB topology check via read-only rollback session
        with store.db_lock(), store.Session() as check_sess:
            try:
                account_lifecycle.validate_cross_account_cutover_in_tx(
                    check_sess,
                    owner_id,
                    source_account_id=src_id,
                    target_account_id=dst_id,
                    subdir=subdir,
                    rebind_account_ids=rebind_ids,
                    switch_default_storage=will_switch_default,
                    covered_model_ids=covered_model_ids,
                    retained_model_ids=set(retained_model_ids),
                    covered_dataset_ids=covered_dataset_ids,
                    retained_dataset_ids=set(retained_dataset_ids),
                    expected_default_storage_account_id=exp_default_storage if will_switch_default else None,
                )
            except APIError as exc:
                if not any(b.get("code") == exc.code and b.get("message") == exc.message for b in blockers):
                    blockers.append({"code": exc.code, "message": exc.message})

        # Compute retained outputs on A (initial retained + newly skipped optional items) & verify A access!
        init_retained_ids = list(init_scope.get("retained_outputs_ids") or [])
        init_retained_vers = dict(init_scope.get("retained_outputs_versions") or {})
        retained_map: dict[str, str | None] = {str(fid): init_retained_vers.get(str(fid)) for fid in init_retained_ids}
        for sk in skipped_items:
            if sk.bucket == "native_outputs":
                retained_map[sk.old_file_id] = sk.source_version
        for urec in init_scope.get("retained_unreadable") or []:
            if isinstance(urec, dict) and urec.get("bucket") == "native_outputs" and urec.get("old_file_id"):
                retained_map.setdefault(str(urec["old_file_id"]), None)

        for rfid in sorted(retained_map):
            st_r, meta_r = _fetch_file_meta(src_drive, rfid)
            if st_r != 200 or meta_r is None or meta_r.get("trashed") is True:
                blockers.append(
                    {
                        "code": "DEPENDENCY_BLOCKED",
                        "file_id": rfid,
                        "message": f"保留在源端 A 的未迁作品 {rfid} 无法验证读取路径，禁止切流",
                    }
                )
            else:
                retained_map[rfid] = str(meta_r.get("version") or "") or retained_map[rfid]

        # Compute selected offloaded outputs
        init_offloaded = [
            str(fid)
            for fid in (init_scope.get("selected_offloaded_ids") or [])
            if str(fid) and str(fid) not in excl_off_fids
        ]
        if "native_outputs" in excl_groups:
            selected_offloaded_ids: list[str] = []
        else:
            selected_offloaded_ids = sorted(set(init_offloaded))

        file_id_map = {
            it.old_file_id: str(it.new_file_id)
            for it in selected_items
            if it.new_file_id and it.old_file_id != it.new_file_id
        }
        output_file_ids = sorted(
            it.old_file_id for it in selected_items if it.bucket == "native_outputs" and it.new_file_id
        )
        retained_output_locations = [
            {"file_id": rfid, "account_id": src_id, "subdir": subdir, "remote_version": retained_map[rfid]}
            for rfid in sorted(retained_map)
        ]

        diff_summary = {
            "excluded_groups": sorted(excl_groups),
            "excluded_file_ids": sorted(it.old_file_id for it in skipped_items),
            "excluded_offloaded_file_ids": sorted(excl_off_fids),
            "selected_file_count": len(selected_items),
            "skipped_file_count": len(skipped_items),
            "retained_output_count_on_source": len(retained_output_locations),
            "selected_offloaded_count": len(selected_offloaded_ids),
            "model_updates_count": len(model_updates_plan),
            "retained_model_count": len(retained_model_ids),
            "dataset_updates_count": len(dataset_updates_plan),
            "retained_dataset_count": len(retained_dataset_ids),
            "rebind_account_ids": rebind_ids,
            "will_switch_default_storage": will_switch_default,
        }

        if blockers:
            return {
                "preview_id": None,
                "can_proceed": False,
                "expires_at": None,
                "manifest_digest": None,
                "blockers": blockers,
                "warnings": warnings,
                "diff": diff_summary,
            }

        # Deterministic final manifest digest — excludes system-mutated publish Drive versions (§4.3 #3)!
        manifest_payload = {
            "job_id": job_id,
            "owner_id": owner_id,
            "source_account_id": src_id,
            "target_account_id": dst_id,
            "subdir": subdir,
            "selected_items": [
                {
                    "item_id": it.id,
                    "old_file_id": it.old_file_id,
                    "new_file_id": it.new_file_id,
                    "bucket": it.bucket,
                    "category": it.category,
                    "target_path": it.target_path,
                    "target_digest": it.target_digest,
                    "target_size": it.target_size,
                    "target_key_id": it.target_key_id,
                    "target_origin": it.target_origin,
                }
                for it in selected_items
            ],
            "skipped_item_ids": [it.id for it in skipped_items],
            "file_id_map": file_id_map,
            "output_file_ids": output_file_ids,
            "retained_output_ids": [r["file_id"] for r in retained_output_locations],
            "offloaded_file_ids": selected_offloaded_ids,
            "model_updates": model_updates_plan,
            "retained_model_ids": retained_model_ids,
            "dataset_updates": dataset_updates_plan,
            "retained_dataset_ids": retained_dataset_ids,
            "plugin_settings_migration": plugin_settings_migration,
            "rebind_account_ids": sorted(rebind_ids),
            "switch_default_storage": will_switch_default,
            "target_encryption_config": target_enc_patch,
        }
        manifest_digest = _sha256_json(manifest_payload)

        required_vault_fps = sorted(
            {str(it.target_key_id) for it in selected_items if it.target_key_id}
            | ({str(target_enc_patch["active_key_id"])} if target_enc_patch.get("active_key_id") else set())
        )
        cutover_scope_doc = {
            "job_id": job_id,
            "expected_job_version": job_version,
            "manifest_digest": manifest_digest,
            "selected_item_ids": [it.id for it in selected_items],
            "skipped_item_ids": [it.id for it in skipped_items],
            "expected_source_policy_version": int(src_enc.get("policy_version") or 0),
            "expected_target_policy_version": int(dst_enc.get("policy_version") or 0),
            "expected_prepared_vault_fingerprints": required_vault_fps,
            "expected_default_storage_account_id": exp_default_storage if will_switch_default else None,
            "target_encryption_config": target_enc_patch,
            "file_id_map": file_id_map,
            "output_file_ids": output_file_ids,
            "retained_output_locations": retained_output_locations,
            "offloaded_file_ids": selected_offloaded_ids,
            "model_updates": model_updates_plan,
            "retained_model_ids": retained_model_ids,
            "dataset_updates": dataset_updates_plan,
            "retained_dataset_ids": retained_dataset_ids,
            "plugin_settings_migration": plugin_settings_migration,
            "rebind_account_ids": rebind_ids,
            "switch_default_storage": will_switch_default,
            "diff": diff_summary,
        }

        cutover_preview_id = f"migcut-{uuid.uuid4().hex[:24]}"
        expires_at = current + timedelta(seconds=max(60, int(ttl_seconds)))

        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            session.add(
                DriveAccountMigrationPreviewRow(
                    id=cutover_preview_id,
                    owner_id=owner_id,
                    kind="cutover",
                    job_id=job_id,
                    expires_at=expires_at,
                    consumed_at=None,
                    snapshot_digest=manifest_digest,
                    scope_json=cutover_scope_doc,
                    options_json=opts,
                    report_json={"warnings": warnings, "diff": diff_summary},
                    state="ready",
                    created_at=current,
                    updated_at=current,
                )
            )

        return {
            "preview_id": cutover_preview_id,
            "can_proceed": True,
            "expires_at": utc_isoformat(expires_at),
            "manifest_digest": manifest_digest,
            "blockers": [],
            "warnings": warnings,
            "diff": diff_summary,
            "target_encryption_config": target_enc_patch,
        }
    finally:
        if owns_src and getattr(src_drive, "_owns_client", False):
            src_drive.client.close()
        if owns_dst and getattr(dst_drive, "_owns_client", False):
            dst_drive.client.close()


def _run_automated_post_cutover_checks(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
) -> dict[str, Any]:
    """Automated non-GPU verification of Target B & retained Source A after DB commit (§4.5)."""
    from .drive_account_migration import (
        _has_external_sharing,
        _store_of,
        list_folder_children_complete,
        probe_physical_drive_identity,
        replay_post_cutover_cache_invalidation,
    )

    store = _store_of(repo)
    replay_post_cutover_cache_invalidation(store, owner_id, job_id)

    with store.db_lock(), store.Session() as session:
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        if job.cutover_committed_at is None:
            raise APIError("INVALID_JOB_STATE", "迁移作业尚未完成切流提交，无法执行提交后验收", 409)

        src_id = str(job.source_account_id)
        dst_id = str(job.target_account_id)
        subdir = str(job.subdir)
        cut_summary = dict(job.cutover_summary_json or {})
        topology = dict(job.topology_json or {})
        prev_val = dict(job.validation_json or {})
        items = list(
            session.scalars(
                select(DriveAccountMigrationItemRow)
                .where(
                    DriveAccountMigrationItemRow.job_id == job_id,
                    DriveAccountMigrationItemRow.state == "done",
                )
                .order_by(DriveAccountMigrationItemRow.created_at.asc(), DriveAccountMigrationItemRow.id.asc())
            ).all()
        )
        ws_rows = list(
            session.scalars(
                select(DriveWorkspaceEntryRow).where(
                    DriveWorkspaceEntryRow.owner_id == owner_id,
                    DriveWorkspaceEntryRow.account_id == dst_id,
                    DriveWorkspaceEntryRow.subdir == subdir,
                    DriveWorkspaceEntryRow.state == "active",
                )
            ).all()
        )
        acct_rows = {
            r.id: dict(r.data or {})
            for r in session.scalars(select(GpuAccountRow).where(GpuAccountRow.owner_id == owner_id)).all()
        }
        import hashlib

        storage_ident = hashlib.sha256(f"model-storage:{owner_id}".encode()).hexdigest()
        srow = session.get(GpuFileRow, storage_ident)
        cur_default_storage = (
            (srow.data or {}).get("account_id") if srow is not None and srow.owner_id == owner_id else None
        )
        offloaded_b = {
            r.file_id
            for r in session.scalars(
                select(NativeOffloadedOutputRow).where(
                    NativeOffloadedOutputRow.owner_id == owner_id,
                    NativeOffloadedOutputRow.account_id == dst_id,
                )
            ).all()
        }

    failures: list[dict[str, Any]] = []
    checks: dict[str, bool] = {}

    owns_src = source_storage is None
    owns_dst = target_storage is None
    src_drive: DriveStorage | None = source_storage
    dst_drive: DriveStorage | None = target_storage
    vstore = vault or DriveVaultStore()
    dst_scope = VaultScope(owner_id, dst_id, subdir)

    try:
        # 1. Verify Target B physical authorization & folder chain
        try:
            _, _, dst_meta = drive_usage.resolve_physical_drive_account(repo, owner_id, dst_id)
            if dst_drive is None:
                dst_drive = DriveStorage.for_physical_account(repo, owner_id, dst_id)
            live_dst = probe_physical_drive_identity(
                dst_drive, owner_id, subdir=subdir, oauth_config_id=dst_meta.get("oauth_config_id"), is_target=True
            )
            if live_dst["blockers"]:
                for blk in live_dst["blockers"]:
                    failures.append(blk)
                checks["target_authorization"] = False
            else:
                checks["target_authorization"] = True
        except Exception as exc:
            checks["target_authorization"] = False
            failures.append({"code": "TARGET_AUTH_FAILED", "message": f"目标账号授权校验失败：{str(exc)[:160]}"})
            live_dst = {"folders": {}, "permission_id": ""}

        # 2. Verify Target B encryption policy, active key & startup restore manifest (§4.5)
        dst_enc = drive_encryption_config.load_encryption_config(store, dst_scope)
        startup_ok = True
        if dst_enc.get("enabled"):
            try:
                vst = vstore.get_status(dst_scope)
                active_entry = next((k for k in vst.keys if k.key_id == dst_enc.get("active_key_id")), None)
                if not vst.vault_present or active_entry is None or not active_entry.backup_confirmed:
                    startup_ok = False
                    failures.append(
                        {"code": "MISSING_KEY", "message": "目标账号已启用加密写入，但活动密钥缺失或未确认备份"}
                    )
            except Exception as exc:
                startup_ok = False
                failures.append({"code": "VAULT_CORRUPT", "message": f"目标密钥环校验失败：{str(exc)[:140]}"})

        if dst_drive is not None and checks.get("target_authorization"):
            try:
                include_in = dst_enc.get("input_sync_policy") == drive_encryption_config.INPUT_SYNC_POLICY_ENCRYPTED
                _req_kids, missing_kids, _ = drive_encryption_session.discover_required_session_key_ids(
                    dst_drive,
                    dst_scope,
                    include_input=include_in,
                    owner_folder_id=live_dst.get("folders", {}).get("owner_folder_id"),
                    vault=vstore,
                )
                if missing_kids:
                    startup_ok = False
                    failures.append(
                        {
                            "code": "MISSING_KEY",
                            "key_ids": sorted(missing_kids),
                            "message": f"目标启动恢复目录存在缺钥对象：{', '.join(sorted(missing_kids))}",
                        }
                    )
            except Exception as exc:
                startup_ok = False
                failures.append(
                    {"code": "STARTUP_MANIFEST_FAILED", "message": f"目标工作区启动恢复清单校验失败：{str(exc)[:160]}"}
                )
        checks["startup_manifest_and_keys"] = startup_ok

        # 3. Verify published / reused target files & output redirects
        files_ok = True
        redirects_ok = True
        dst_pid = str(live_dst.get("permission_id") or "")
        ws_by_fid = {str(w.file_id): w for w in ws_rows if w.file_id}

        if dst_drive is not None and checks.get("target_authorization"):
            for it in items:
                if it.target_origin == "metadata_only" or not it.new_file_id:
                    continue
                st_b, meta_b = _fetch_file_meta(dst_drive, it.new_file_id)
                exp_name = str(it.target_path or "").rsplit("/", 1)[-1]
                exp_sz = int(it.target_size if it.target_size is not None else (it.source_size or 0))
                if (
                    st_b != 200
                    or meta_b is None
                    or meta_b.get("trashed") is True
                    or meta_b.get("ownedByMe") is False
                    or _has_external_sharing(meta_b, dst_pid)
                    or (it.target_parent_id and it.target_parent_id not in (meta_b.get("parents") or []))
                    or (exp_name and str(meta_b.get("name") or "") != exp_name)
                    or parse_nonnegative_int(meta_b.get("size")) != exp_sz
                ):
                    files_ok = False
                    failures.append(
                        {
                            "code": "TARGET_DRIFTED",
                            "file_id": it.old_file_id,
                            "new_file_id": it.new_file_id,
                            "message": f"目标对象 {it.new_file_id} 验收失败（缺失、被移位、权限异常或长度变化）",
                        }
                    )
                    continue
                if it.target_digest:
                    rem_sha = str(meta_b.get("sha256Checksum") or "").strip().lower()
                    if len(rem_sha) == 64 and rem_sha != it.target_digest.lower():
                        files_ok = False
                        failures.append(
                            {
                                "code": "TARGET_DRIFTED",
                                "file_id": it.old_file_id,
                                "new_file_id": it.new_file_id,
                                "message": f"目标对象 {it.new_file_id} 摘要已被修改",
                            }
                        )
                if it.category in {"workflow", "archived", "warmup", "user", "input"} and it.new_file_id not in ws_by_fid:
                    files_ok = False
                    failures.append(
                        {
                            "code": "WORKSPACE_INDEX_MISSING",
                            "new_file_id": it.new_file_id,
                            "message": f"目标工作区索引缺少文件 {it.new_file_id}",
                        }
                    )
                if it.bucket == "native_outputs":
                    try:
                        rt = drive_outputs_governance.resolve_output_redirect_target(store, owner_id, it.old_file_id)
                        nt = drive_outputs_governance.resolve_output_redirect_target(store, owner_id, it.new_file_id)
                        if (
                            rt["file_id"] != it.new_file_id
                            or rt["target_account_id"] != dst_id
                            or nt["file_id"] != it.new_file_id
                            or nt["target_account_id"] != dst_id
                        ):
                            redirects_ok = False
                            failures.append(
                                {
                                    "code": "REDIRECT_MISMATCH",
                                    "old_file_id": it.old_file_id,
                                    "new_file_id": it.new_file_id,
                                    "message": f"作品历史链接重定向或物理盘定位核验不符：{it.old_file_id} -> {it.new_file_id}",
                                }
                            )
                    except APIError as exc:
                        redirects_ok = False
                        failures.append({"code": exc.code, "message": exc.message})
        else:
            files_ok = False
        checks["published_files_and_workspace_index"] = files_ok
        checks["output_redirects_and_locations"] = redirects_ok

        # 4. Verify delegations, default storage, third-account preservation & offloaded outputs
        topo_ok = True
        for aid in cut_summary.get("rebound_accounts") or []:
            if (acct_rows.get(aid) or {}).get("drive_account_id") != dst_id:
                topo_ok = False
                failures.append(
                    {"code": "DELEGATION_MISMATCH", "account_id": aid, "message": f"算力账号 {aid} 委托未指向目标 B"}
                )
        if cut_summary.get("default_storage_switched") and cur_default_storage != dst_id:
            topo_ok = False
            failures.append({"code": "DEFAULT_STORAGE_MISMATCH", "message": "默认存储账号未指向目标 B"})
        for third_aid in topology.get("untouched_third_accounts") or []:
            cur_d = (acct_rows.get(third_aid) or {}).get("drive_account_id")
            if cur_d in {src_id, dst_id}:
                topo_ok = False
                failures.append(
                    {"code": "THIRD_ACCOUNT_MUTATED", "account_id": third_aid, "message": f"第三账号绑定 {third_aid} 异常变动"}
                )
        checks["delegation_and_topology"] = topo_ok
        checks["offloaded_outputs_count"] = len(offloaded_b) >= int(
            (cut_summary.get("ref_summary") or {}).get("offloaded_migrated") or 0
        )
        if not checks["offloaded_outputs_count"]:
            failures.append({"code": "OFFLOADED_MISMATCH", "message": "已选图床托管记录未完整切入目标账号"})

        # 5. Verify retained source outputs on A remain physically accessible (§4.5, §5.2)
        retained_ok = True
        retained_locs = drive_outputs_governance.list_secondary_output_locations(
            store, owner_id, primary_account_id=dst_id, subdir=subdir
        ).get(src_id, set())
        if retained_locs:
            try:
                if src_drive is None:
                    src_drive = DriveStorage.for_physical_account(repo, owner_id, src_id)
                for rfid in sorted(retained_locs):
                    st_r, meta_r = _fetch_file_meta(src_drive, rfid)
                    if st_r != 200 or meta_r is None or meta_r.get("trashed") is True:
                        retained_ok = False
                        failures.append(
                            {
                                "code": "RETAINED_SOURCE_UNREADABLE",
                                "file_id": rfid,
                                "message": f"保留在源盘 A 的作品 {rfid} 无法访问",
                            }
                        )
            except Exception as exc:
                retained_ok = False
                failures.append(
                    {"code": "RETAINED_SOURCE_UNREADABLE", "message": f"源盘 A 保留对象访问校验失败：{str(exc)[:140]}"}
                )
        checks["retained_source_accessible"] = retained_ok

        # 6. Phase 2 extended asset validation: plugins, models (copied/remote_only/retained), datasets (§4.5, §5.1, §5.4, §5.5)
        from . import drive_account_migration_extended as ext_mig

        plugin_items = [it for it in items if it.bucket == "native_plugins"]
        if plugin_items and dst_drive is not None and checks.get("target_authorization"):
            pl_ok, pl_fails = ext_mig.validate_migrated_plugins_on_target(
                store,
                owner_id=owner_id,
                target_account_id=dst_id,
                dst_drive=dst_drive,
                dst_subdir_id=live_dst.get("folders", {}).get("subdir_folder_id"),
                migrated_plugin_items=plugin_items,
                list_children_fn=list_folder_children_complete,
            )
            checks["plugins_and_archives"] = pl_ok
            failures.extend(pl_fails)

        if src_drive is None:
            with contextlib.suppress(Exception):
                src_drive = DriveStorage.for_physical_account(repo, owner_id, src_id)

        mod_ok, mod_fails = ext_mig.validate_migrated_and_retained_models(
            repo,
            owner_id=owner_id,
            job_id=job_id,
            source_account_id=src_id,
            target_account_id=dst_id,
            src_drive=src_drive,
            dst_drive=dst_drive,
            fetch_file_meta_fn=_fetch_file_meta,
        )
        checks["models_and_remote_sources"] = mod_ok
        failures.extend(mod_fails)

        ds_ok, ds_fails = ext_mig.validate_migrated_and_retained_datasets(
            store,
            owner_id=owner_id,
            job_id=job_id,
            source_account_id=src_id,
            target_account_id=dst_id,
            src_drive=src_drive,
            dst_drive=dst_drive,
            fetch_file_meta_fn=_fetch_file_meta,
        )
        checks["datasets_and_members"] = ds_ok
        failures.extend(ds_fails)

        passed = len(failures) == 0
        return {
            "passed": passed,
            "checked_at": utc_isoformat(utcnow()),
            "checks": checks,
            "failures": failures,
            "gpu_validation_launched_automatically": False,
            "gpu_validation_sessions": list(prev_val.get("gpu_validation_sessions") or []),
        }
    finally:
        if owns_src and src_drive is not None and getattr(src_drive, "_owns_client", False):
            src_drive.client.close()
        if owns_dst and dst_drive is not None and getattr(dst_drive, "_owns_client", False):
            dst_drive.client.close()


def execute_migration_cutover(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    preview_id: str,
    confirmed: bool,
    idempotency_key: str,
    expected_version: int | None = None,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
    publish_fault_hook: Callable[[str, DriveAccountMigrationItemRow | None], None] | None = None,
    cutover_fault_hook: Callable[[str], None] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Publish verified staged files onto Target B, run final checks, and commit single-TX cutover (§4.2–§4.5, §7.2)."""
    from .drive_account_migration import (
        _as_utc,
        _has_external_sharing,
        _sha256_json,
        _store_of,
        execute_cross_account_cutover,
        list_folder_children_complete,
        probe_physical_drive_identity,
        public_migration_job,
        require_migration_capability,
        update_migration_guard_phase_in_tx,
        verify_physical_identity_unchanged,
    )

    require_migration_capability("cutover_enabled")
    if confirmed is not True:
        raise APIError("CONFIRMATION_REQUIRED", "执行业务切流必须显式确认 confirmed=true", 422)
    idem = _require_idempotency_key(idempotency_key, "执行业务切流")
    cpid = str(preview_id or "").strip()
    if not cpid:
        raise APIError("VALIDATION_ERROR", "preview_id 不能为空", 422)

    store = _store_of(repo)
    current = now or utcnow()
    req_hash = _sha256_json(
        {
            "action": "cutover",
            "job_id": job_id,
            "preview_id": cpid,
            "confirmed": True,
            "expected_version": expected_version,
        }
    )

    # 1. Check idempotency ledger BEFORE checking preview expiry (§7.2)
    with store.db_lock(), store.Session() as session:
        existing_cmd = session.scalar(
            select(DriveAccountMigrationCommandRow).where(
                DriveAccountMigrationCommandRow.owner_id == owner_id,
                DriveAccountMigrationCommandRow.idempotency_key == idem,
            )
        )
        if existing_cmd is not None:
            if existing_cmd.request_hash != req_hash:
                raise APIError("IDEMPOTENCY_CONFLICT", "相同 Idempotency-Key 已用于不同切流请求参数", 409)
            if isinstance(existing_cmd.result_json, dict):
                return {**existing_cmd.result_json, "replayed": True}

    ws_lock_id = native.acquire_workspace_write_lock(
        repo,
        owner_id,
        reason=f"drive_account_migration:{job_id}",
    )
    from .drive_account_migration_colab import find_migration_relay_instances

    if find_migration_relay_instances(repo, owner_id, job_id=job_id, include_deleted=False):
        with contextlib.suppress(Exception):
            native.release_workspace_write_lock(repo, owner_id, ws_lock_id)
        raise APIError(
            "RECONCILE_REQUIRED",
            "存在尚未确认销毁的 Colab CPU 中转实例，禁止进入发布切流阶段",
            409,
        )
    owns_src = source_storage is None
    owns_dst = target_storage is None
    src_drive: DriveStorage | None = source_storage
    dst_drive: DriveStorage | None = target_storage

    try:
        # 2. Atomically consume cutover preview, acquire fenced lease, and enter restart-safe `publishing` guard!
        lease_token = secrets.token_urlsafe(32)
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            replayed = _check_existing_command_in_tx(
                session, owner_id=owner_id, idempotency_key=idem, request_hash=req_hash
            )
            if replayed is not None:
                return replayed

            job = session.scalar(
                select(DriveAccountMigrationJobRow)
                .where(
                    DriveAccountMigrationJobRow.id == job_id,
                    DriveAccountMigrationJobRow.owner_id == owner_id,
                )
                .with_for_update()
            )
            if job is None:
                raise APIError("NOT_FOUND", "迁移作业不存在", 404)
            _assert_expected_version(job, expected_version)
            if job.phase_mode == "copy_only":
                raise APIError("MIGRATION_PHASE_DISABLED", "隔离复制验证作业（copy_only）禁止执行业务切流", 409)
            if job.cutover_committed_at is not None:
                raise APIError("CUTOVER_ALREADY_COMMITTED", "该迁移作业已完成切流提交，禁止重复切流", 409)
            if job.state != "awaiting_cutover":
                raise APIError("INVALID_JOB_STATE", f"当前作业状态（{job.state}）不允许执行切流", 409)
            if source_storage is not None and str(getattr(source_storage, "account_id", "")) != str(
                job.source_account_id
            ):
                raise APIError("PHYSICAL_ACCOUNT_CHANGED", "源物理存储客户端账号不匹配", 409)
            if target_storage is not None and str(getattr(target_storage, "account_id", "")) != str(
                job.target_account_id
            ):
                raise APIError("PHYSICAL_ACCOUNT_CHANGED", "目标物理存储客户端账号不匹配", 409)

            cprev = session.scalar(
                select(DriveAccountMigrationPreviewRow)
                .where(
                    DriveAccountMigrationPreviewRow.id == cpid,
                    DriveAccountMigrationPreviewRow.owner_id == owner_id,
                )
                .with_for_update()
            )
            if cprev is None:
                raise APIError("PREVIEW_NOT_FOUND", "切流预演快照不存在或不属于当前用户", 404)
            if cprev.kind != "cutover" or cprev.job_id != job_id:
                raise APIError("PREVIEW_KIND_MISMATCH", "必须提供绑定当前迁移作业的切流预演快照", 409)
            if cprev.consumed_at is not None or cprev.state == "consumed":
                raise APIError("PREVIEW_ALREADY_CONSUMED", "该切流预演快照已被消费，请重新生成切流预演", 409)
            cexp = _as_utc(cprev.expires_at)
            if cexp is None or cexp <= current or cprev.state == "expired":
                cprev.state = "expired"
                cprev.updated_at = current
                raise APIError("PREVIEW_EXPIRED", "切流预演快照已过期，请重新生成切流预演", 409)

            cut_doc = dict(cprev.scope_json or {})
            manifest_digest = str(cut_doc.get("manifest_digest") or cprev.snapshot_digest or "").strip()
            skipped_item_ids = set(str(x) for x in (cut_doc.get("skipped_item_ids") or []))
            selected_item_ids = [str(x) for x in (cut_doc.get("selected_item_ids") or [])]

            all_items = list(
                session.scalars(
                    select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)
                ).all()
            )
            for it in all_items:
                if it.id in skipped_item_ids:
                    it.state = "cancelled"
                    it.cleanup_eligible = False
                    it.updated_at = current

            cprev.consumed_at = current
            cprev.state = "consumed"
            cprev.updated_at = current

            lease_epoch = int(job.lease_epoch or 0) + 1
            job.lease_epoch = lease_epoch
            job.lease_token = lease_token
            job.lease_until = current + timedelta(seconds=DEFAULT_LEASE_TTL_SECONDS)
            job.state = "publishing"
            job.publish_guard_json = {
                "cutover_preview_id": cpid,
                "manifest_digest": manifest_digest,
                "started_at": utc_isoformat(current),
            }
            counts = compute_account_migration_item_counts(all_items)
            job.progress_json = {**(job.progress_json or {}), **counts, "stage": "publishing"}
            job.version = int(job.version or 0) + 1
            job.updated_at = current

            update_migration_guard_phase_in_tx(
                session,
                owner_id=owner_id,
                job_id=job_id,
                guard_phase="publishing",
                publish_scope={"committed": False, "manifest_digest": manifest_digest, "cutover_preview_id": cpid},
                now=current,
            )

            src_id = str(job.source_account_id)
            dst_id = str(job.target_account_id)
            subdir = str(job.subdir)
            frozen_src_identity = dict(job.source_identity_json or {})
            frozen_dst_identity = dict(job.target_identity_json or {})
            opts_for_cut = dict(cprev.options_json or job.options_json or {})
            session.flush()

        lease_ctx = _AccountMigrationLeaseContext(
            repo,
            owner_id,
            job_id,
            lease_epoch=lease_epoch,
            lease_token=lease_token,
            workspace_lock_id=ws_lock_id,
            lease_ttl_seconds=DEFAULT_LEASE_TTL_SECONDS,
            allowed_states=("publishing", "cutting_over"),
            stopping=None,
        )

        if src_drive is None:
            src_drive = DriveStorage.for_physical_account(repo, owner_id, src_id)
        if dst_drive is None:
            dst_drive = DriveStorage.for_physical_account(repo, owner_id, dst_id)
        vstore = vault or DriveVaultStore()
        dst_scope = VaultScope(owner_id, dst_id, subdir)

        def _handle_precommit_domain_failure(exc: APIError) -> None:
            """Withdraw unmodified published items back to staging if uncommitted; else isolate in repair_required."""
            with store.db_lock(), store.Session() as chk_sess:
                j_chk = chk_sess.get(DriveAccountMigrationJobRow, job_id)
                if j_chk is None or j_chk.cutover_committed_at is not None:
                    return
                cur_dst_pid = str((j_chk.target_identity_json or {}).get("permission_id") or "")

            wres = {"all_withdrawn": False, "withdrawn_count": 0, "isolated_items": [{"reason": "NO_DRIVE"}]}
            if dst_drive is not None and cur_dst_pid:
                with contextlib.suppress(Exception):
                    wres = withdraw_uncommitted_published_items(
                        store,
                        owner_id=owner_id,
                        job_id=job_id,
                        dst_drive=dst_drive,
                        dst_permission_id=cur_dst_pid,
                    )

            with store.db_lock(), store.Session.begin() as rec_sess:
                store.begin_immediate(rec_sess)
                j_rec = rec_sess.get(DriveAccountMigrationJobRow, job_id, with_for_update=True)
                if j_rec is None or j_rec.cutover_committed_at is not None or j_rec.lease_epoch != lease_epoch:
                    return
                now_r = utcnow()
                if wres["all_withdrawn"]:
                    j_rec.state = "awaiting_cutover"
                    j_rec.lease_token = None
                    j_rec.lease_until = None
                    j_rec.publish_guard_json = {}
                    j_rec.progress_json = {
                        **(j_rec.progress_json or {}),
                        "stage": "awaiting_cutover",
                        "last_cutover_error_code": exc.code,
                        "last_cutover_error_message": exc.message[:240],
                        "withdrawn_count": wres["withdrawn_count"],
                    }
                    j_rec.version = int(j_rec.version or 0) + 1
                    j_rec.updated_at = now_r
                    update_migration_guard_phase_in_tx(
                        rec_sess,
                        owner_id=owner_id,
                        job_id=job_id,
                        guard_phase="active",
                        publish_scope=None,
                        now=now_r,
                    )
                else:
                    j_rec.state = "repair_required"
                    j_rec.lease_token = None
                    j_rec.lease_until = None
                    j_rec.progress_json = {
                        **(j_rec.progress_json or {}),
                        "stage": "repair_required",
                        "last_cutover_error_code": exc.code,
                        "last_cutover_error_message": exc.message[:240],
                        "isolated_items": wres["isolated_items"],
                    }
                    j_rec.version = int(j_rec.version or 0) + 1
                    j_rec.updated_at = now_r
                    update_migration_guard_phase_in_tx(
                        rec_sess,
                        owner_id=owner_id,
                        job_id=job_id,
                        guard_phase="repair_required",
                        publish_scope={"committed": False, "isolated_items": wres["isolated_items"]},
                        now=now_r,
                    )

        try:
            # 3. Re-verify physical identities & live uncovered dependencies right before publishing (§4.3)
            _, _, src_meta = drive_usage.resolve_physical_drive_account(repo, owner_id, src_id)
            _, _, dst_meta = drive_usage.resolve_physical_drive_account(repo, owner_id, dst_id)
            live_src_id = probe_physical_drive_identity(
                src_drive, owner_id, subdir=subdir, oauth_config_id=src_meta.get("oauth_config_id"), is_target=False
            )
            live_dst_id = probe_physical_drive_identity(
                dst_drive, owner_id, subdir=subdir, oauth_config_id=dst_meta.get("oauth_config_id"), is_target=True
            )
            if live_src_id["blockers"]:
                b0 = live_src_id["blockers"][0]
                raise APIError(b0["code"], b0["message"], 409)
            if live_dst_id["blockers"]:
                b0 = live_dst_id["blockers"][0]
                raise APIError(b0["code"], b0["message"], 409)
            verify_physical_identity_unchanged(src_drive, frozen_src_identity)
            verify_physical_identity_unchanged(dst_drive, frozen_dst_identity)
            for fkey, exp_fid in (frozen_src_identity.get("folders") or {}).items():
                if exp_fid and live_src_id["folders"].get(fkey) != exp_fid:
                    raise APIError("SOURCE_DRIFTED", f"源账号目录 {fkey} ID 已改变，已中止切流", 409)
            for fkey, exp_fid in (frozen_dst_identity.get("folders") or {}).items():
                if exp_fid and live_dst_id["folders"].get(fkey) != exp_fid:
                    raise APIError("TARGET_DRIFTED", f"目标账号既有目录 {fkey} ID 已改变，已中止切流", 409)

            src_pid = str(live_src_id.get("permission_id") or "")
            dst_pid = str(live_dst_id.get("permission_id") or "")

            src_live_enc = drive_encryption_config.load_encryption_config(
                store, VaultScope(owner_id, src_id, subdir)
            )
            uncovered_live = inspect_phase1b_uncovered_dependencies(
                repo,
                owner_id,
                source_account_id=src_id,
                target_account_id=dst_id,
                subdir=subdir,
                src_drive=src_drive,
                dst_drive=dst_drive,
                src_subdir_id=live_src_id["folders"].get("subdir_folder_id"),
                dst_subdir_id=live_dst_id["folders"].get("subdir_folder_id"),
                src_permission_id=src_pid,
                dst_permission_id=dst_pid,
                include_native_input=bool((opts_for_cut.get("include_scope") or {}).get("native_input")),
                src_input_sync_policy=str(src_live_enc.get("input_sync_policy") or "encrypted"),
                rebind_source=(src_id in (cut_doc.get("rebind_account_ids") or [])),
                switch_default_storage=bool(cut_doc.get("switch_default_storage")),
                effective_default_storage=cut_doc.get("expected_default_storage_account_id"),
                vault_store=vstore,
            )
            if uncovered_live["has_uncovered"]:
                raise APIError(
                    "DEPENDENCY_BLOCKED",
                    "切流前检测到新增未覆盖依赖：" + "；".join(uncovered_live["summary_messages"]),
                    409,
                )

            folder_cache: dict[tuple[str, ...], str] = {}
            if live_dst_id["folders"].get("ai_studio_id"):
                folder_cache[("AI-Studio",)] = str(live_dst_id["folders"]["ai_studio_id"])
            if live_dst_id["folders"].get("owner_folder_id"):
                folder_cache[("AI-Studio", owner_id)] = str(live_dst_id["folders"]["owner_folder_id"])
            if live_dst_id["folders"].get("subdir_folder_id"):
                folder_cache[("AI-Studio", owner_id, subdir)] = str(live_dst_id["folders"]["subdir_folder_id"])

            dst_owner_folder_id, _ = _ensure_formal_target_folder_hierarchy(
                dst_drive,
                owner_id=owner_id,
                subdir=subdir,
                dst_permission_id=dst_pid,
                folder_segments=[],
                job_id=job_id,
                folder_cache=folder_cache,
                lease_ctx=lease_ctx,
            )

            # 4. Publish each selected item onto B's formal directory tree with persisted intent (§4.2, §6.2)
            with store.db_lock(), store.Session() as session:
                items_by_id = {
                    r.id: r
                    for r in session.scalars(
                        select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)
                    ).all()
                }
            ordered_selected = [items_by_id[iid] for iid in selected_item_ids if iid in items_by_id]

            workspace_entries_plan: list[dict[str, Any]] = []
            migrated_output_locations_plan: list[dict[str, Any]] = []
            published_so_far = 0

            for it in ordered_selected:
                lease_ctx.assert_alive_and_renew()
                if publish_fault_hook is not None:
                    publish_fault_hook("before_item_publish", it)

                if it.target_origin == "metadata_only":
                    continue

                # Re-verify source A item has not drifted before moving target item!
                try:
                    _verify_source_item_unchanged(src_drive, it, expected_permission_id=src_pid)
                except Exception as exc:
                    raise APIError(
                        getattr(exc, "code", "SOURCE_DRIFTED"),
                        getattr(exc, "message", str(exc)),
                        409,
                    ) from exc

                assert it.new_file_id is not None
                tpath = str(it.target_path or "").strip("/")
                path_parts = [seg for seg in tpath.split("/") if seg]
                if not path_parts:
                    raise APIError("VALIDATION_ERROR", f"条目 {it.id} 缺少有效目标路径", 422)
                parent_segs = path_parts[:-1]
                formal_name = path_parts[-1]
                imeta = dict(it.meta_json or {})

                if it.target_origin == "reused":
                    st_b, meta_b = _fetch_file_meta(dst_drive, it.new_file_id)
                    exp_sz = int(it.target_size if it.target_size is not None else (it.source_size or 0))
                    if (
                        st_b != 200
                        or meta_b is None
                        or meta_b.get("trashed") is True
                        or meta_b.get("ownedByMe") is False
                        or _has_external_sharing(meta_b, dst_pid)
                        or parse_nonnegative_int(meta_b.get("size")) != exp_sz
                    ):
                        raise APIError("TARGET_DRIFTED", f"目标复用对象 {it.new_file_id} 状态异常，已中止切流", 409)
                    pub_ver = str(meta_b.get("version") or "") or it.target_version
                    pub_md5 = str(meta_b.get("md5Checksum") or imeta.get("target_remote_md5") or "") or None
                    parents_b = list(meta_b.get("parents") or [])
                    formal_parent_id = parents_b[0] if parents_b else (it.target_parent_id or "")
                    can_trash_src = bool(imeta.get("can_trash", True)) and not bool(imeta.get("forbid_source_cleanup", False))
                    with store.db_lock(), store.Session.begin() as session:
                        store.begin_immediate(session)
                        lease_ctx.assert_fenced_in_session(session, allowed_states=("publishing",))
                        row = session.get(DriveAccountMigrationItemRow, it.id)
                        assert row is not None
                        row.target_parent_id = formal_parent_id or row.target_parent_id
                        row.target_version = pub_ver
                        row.cleanup_eligible = can_trash_src
                        row.updated_at = utcnow()
                else:
                    # Created item: ensure formal parent folder, verify no unexpected collision, record intent, move, verify!
                    if imeta.get("target_root") == "owner":
                        _, formal_parent_id = _ensure_formal_owner_folder_hierarchy(
                            dst_drive,
                            owner_id=owner_id,
                            dst_permission_id=dst_pid,
                            folder_segments=parent_segs,
                            job_id=job_id,
                            folder_cache=folder_cache,
                            lease_ctx=lease_ctx,
                        )
                    else:
                        _, formal_parent_id = _ensure_formal_target_folder_hierarchy(
                            dst_drive,
                            owner_id=owner_id,
                            subdir=subdir,
                            dst_permission_id=dst_pid,
                            folder_segments=parent_segs,
                            job_id=job_id,
                            folder_cache=folder_cache,
                            lease_ctx=lease_ctx,
                        )
                    existing_same_name = list_folder_children_complete(
                        dst_drive, formal_parent_id, include_trashed=False, name_filter=formal_name
                    )
                    unexpected = [m for m in existing_same_name if str(m.get("id") or "") != it.new_file_id]
                    if unexpected:
                        raise APIError(
                            "TARGET_DRIFTED",
                            f"目标正式目录出现计划外同名文件「{tpath}」，已中止发布并撤回",
                            409,
                        )

                    staged_parent_id = str(imeta.get("staged_parent_id") or it.target_parent_id or "").strip()
                    staged_name = str(imeta.get("staged_remote_name") or "").strip()
                    pre_pub_version = it.target_version

                    # Record move intent BEFORE touching Drive (§4.2)
                    intent_doc = {
                        "state": "moving",
                        "staged_parent_id": staged_parent_id,
                        "staged_remote_name": staged_name,
                        "pre_publish_version": pre_pub_version,
                        "intended_parent_id": formal_parent_id,
                        "intended_name": formal_name,
                        "recorded_at": utc_isoformat(utcnow()),
                    }
                    with store.db_lock(), store.Session.begin() as session:
                        store.begin_immediate(session)
                        lease_ctx.assert_fenced_in_session(session, allowed_states=("publishing",))
                        row = session.get(DriveAccountMigrationItemRow, it.id)
                        assert row is not None
                        row.publish_evidence_json = intent_doc
                        row.updated_at = utcnow()

                    lease_ctx.assert_alive_and_renew()
                    moved = _move_drive_file_parents_and_rename(
                        dst_drive,
                        file_id=it.new_file_id,
                        add_parent_id=formal_parent_id,
                        remove_parent_id=staged_parent_id,
                        new_name=formal_name,
                    )
                    moved_parents = list(moved.get("parents") or [])
                    exp_sz = int(it.target_size if it.target_size is not None else (it.source_size or 0))
                    if (
                        moved.get("trashed") is True
                        or moved.get("ownedByMe") is False
                        or _has_external_sharing(moved, dst_pid)
                        or formal_parent_id not in moved_parents
                        or (staged_parent_id != formal_parent_id and staged_parent_id in moved_parents)
                        or str(moved.get("name") or "") != formal_name
                        or parse_nonnegative_int(moved.get("size")) != exp_sz
                    ):
                        raise APIError("TARGET_DRIFTED", f"发布后复查目标对象 {it.new_file_id} 位置或完整性不符", 409)

                    pub_ver = str(moved.get("version") or "") or pre_pub_version
                    pub_md5 = str(moved.get("md5Checksum") or imeta.get("target_remote_md5") or "") or None
                    can_trash_src = bool(imeta.get("can_trash", True)) and not bool(imeta.get("forbid_source_cleanup", False))
                    with store.db_lock(), store.Session.begin() as session:
                        store.begin_immediate(session)
                        lease_ctx.assert_fenced_in_session(session, allowed_states=("publishing",))
                        row = session.get(DriveAccountMigrationItemRow, it.id)
                        assert row is not None
                        row.target_parent_id = formal_parent_id
                        row.target_version = pub_ver
                        row.checkpoint = "published"
                        row.cleanup_eligible = can_trash_src
                        row.publish_evidence_json = {
                            **intent_doc,
                            "state": "published",
                            "published_version": pub_ver,
                            "published_at": utc_isoformat(utcnow()),
                        }
                        row.updated_at = utcnow()

                    published_so_far += 1
                    if publish_fault_hook is not None:
                        publish_fault_hook("after_item_publish", it)

                crypto_op = str(imeta.get("crypto_op") or ("cipher_passthrough" if it.source_encrypted else "plain_copy"))
                is_target_enc = crypto_op in {"cipher_passthrough", "seal_plaintext", "reencrypt_ciphertext"}
                lrel = str(imeta.get("logical_relpath") or it.source_relpath or "")

                if it.category in {"workflow", "archived", "warmup", "user", "input"} and lrel:
                    workspace_entries_plan.append(
                        {
                            "account_id": dst_id,
                            "subdir": subdir,
                            "category": str(it.category),
                            "relpath": lrel,
                            "file_id": it.new_file_id,
                            "remote_version": pub_ver,
                            "remote_md5": pub_md5,
                            "plain_size": int(it.plain_size if it.plain_size is not None else (it.source_size or 0)),
                            "plain_sha256": it.plain_sha256,
                            "encrypted": is_target_enc,
                            "key_id": it.target_key_id if is_target_enc else None,
                            "state": "active",
                        }
                    )
                elif it.bucket == "native_outputs":
                    migrated_output_locations_plan.append(
                        {
                            "file_id": it.new_file_id,
                            "account_id": dst_id,
                            "subdir": subdir,
                            "remote_version": pub_ver,
                        }
                    )

            if publish_fault_hook is not None:
                publish_fault_hook("after_all_published_before_startup_verify", None)

            # 4b. Ensure Target B datasets/<dataset_id>/images/ folders exist & record BOTH folder IDs (§5.5)
            dataset_updates_for_tx: list[dict[str, Any]] = []
            for raw_dspec in list(cut_doc.get("dataset_updates") or []):
                dspec = dict(raw_dspec)
                did = str(dspec.get("dataset_id") or "").strip()
                if not did:
                    continue
                _, imgs_fid = _ensure_formal_owner_folder_hierarchy(
                    dst_drive,
                    owner_id=owner_id,
                    dst_permission_id=dst_pid,
                    folder_segments=["datasets", did, "images"],
                    job_id=job_id,
                    folder_cache=folder_cache,
                    lease_ctx=lease_ctx,
                )
                ds_fid = folder_cache.get(("AI-Studio", owner_id, "datasets", did))
                if not ds_fid or not imgs_fid:
                    raise APIError("TARGET_DRIFTED", f"无法验证目标数据集目录 datasets/{did}/images", 409)
                dspec["patch"] = {
                    **dict(dspec.get("patch") or {}),
                    "drive_folder_id": ds_fid,
                    "drive_images_folder_id": imgs_fid,
                }
                dataset_updates_for_tx.append(dspec)

            # 5. Final pre-commit startup manifest & Vault key verification on Target B (§4.3 #2)
            lease_ctx.assert_alive_and_renew()
            target_enc_cfg = dict(cut_doc.get("target_encryption_config") or {})
            include_in_startup = (
                target_enc_cfg.get("input_sync_policy") == drive_encryption_config.INPUT_SYNC_POLICY_ENCRYPTED
            )
            try:
                _req_kids, missing_kids, _ = drive_encryption_session.discover_required_session_key_ids(
                    dst_drive,
                    dst_scope,
                    include_input=include_in_startup,
                    owner_folder_id=dst_owner_folder_id,
                    vault=vstore,
                )
            except Exception as exc:
                raise APIError(
                    "DEPENDENCY_BLOCKED",
                    f"目标账号工作区启动恢复清单校验未通过：{str(exc)[:180]}",
                    409,
                ) from exc
            if missing_kids:
                raise APIError(
                    "MISSING_KEY",
                    f"目标账号工作区启动恢复目录缺少解密密钥：{', '.join(sorted(missing_kids))}",
                    409,
                )

            # Transition publishing -> cutting_over right before the single DB transaction
            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                j_pre = lease_ctx.assert_fenced_in_session(session, allowed_states=("publishing",))
                j_pre.state = "cutting_over"
                j_pre.progress_json = {**(j_pre.progress_json or {}), "stage": "cutting_over"}
                j_pre.version = int(j_pre.version or 0) + 1
                j_pre.updated_at = utcnow()
                expected_tx_version = int(j_pre.version)
                update_migration_guard_phase_in_tx(
                    session,
                    owner_id=owner_id,
                    job_id=job_id,
                    guard_phase="cutting_over",
                    publish_scope={"committed": False, "manifest_digest": manifest_digest, "cutover_preview_id": cpid},
                    now=utcnow(),
                )
                session.flush()

            final_cutover_plan = {
                "expected_source_policy_version": cut_doc["expected_source_policy_version"],
                "expected_target_policy_version": cut_doc["expected_target_policy_version"],
                "expected_prepared_vault_fingerprints": cut_doc["expected_prepared_vault_fingerprints"],
                "expected_default_storage_account_id": cut_doc.get("expected_default_storage_account_id"),
                "target_encryption_config": target_enc_cfg,
                "plugin_settings_migration": cut_doc.get("plugin_settings_migration"),
                "file_id_map": cut_doc.get("file_id_map") or {},
                "output_file_ids": cut_doc.get("output_file_ids") or [],
                "workspace_entries": workspace_entries_plan,
                "migrated_output_locations": migrated_output_locations_plan,
                "retained_output_locations": cut_doc.get("retained_output_locations") or [],
                "offloaded_file_ids": cut_doc.get("offloaded_file_ids") or [],
                "model_updates": cut_doc.get("model_updates") or [],
                "retained_model_ids": cut_doc.get("retained_model_ids") or [],
                "dataset_updates": dataset_updates_for_tx,
                "retained_dataset_ids": cut_doc.get("retained_dataset_ids") or [],
                "rebind_account_ids": cut_doc.get("rebind_account_ids") or [],
                "switch_default_storage": bool(cut_doc.get("switch_default_storage", False)),
                "migrate_workflow_prefs": True,
            }

            # 6. Single-transaction atomic DB cutover (§4.4)
            execute_cross_account_cutover(
                store,
                owner_id,
                job_id=job_id,
                expected_version=expected_tx_version,
                lease_epoch=lease_epoch,
                lease_token=lease_token,
                manifest_digest=manifest_digest,
                cutover_plan=final_cutover_plan,
                fault_hook=cutover_fault_hook,
            )
        except _PauseAccountJobSignal as sig:
            api_exc = APIError("LEASE_LOST", f"{sig.code}: {sig.message}", 409)
            _handle_precommit_domain_failure(api_exc)
            raise api_exc from sig
        except APIError as exc:
            _handle_precommit_domain_failure(exc)
            raise
    finally:
        with contextlib.suppress(Exception):
            native.release_workspace_write_lock(repo, owner_id, ws_lock_id)
        if owns_src and src_drive is not None and getattr(src_drive, "_owns_client", False):
            src_drive.client.close()
        if owns_dst and dst_drive is not None and getattr(dst_drive, "_owns_client", False):
            dst_drive.client.close()

    # 7. Post-commit (short workspace lock already released!): run initial automated validation & record command (§4.5)
    val_report = _run_automated_post_cutover_checks(
        repo,
        owner_id,
        job_id,
        source_storage=source_storage,
        target_storage=target_storage,
        vault=vault,
    )
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job_after = session.scalar(
            select(DriveAccountMigrationJobRow)
            .where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
            .with_for_update()
        )
        assert job_after is not None
        now_post = utcnow()
        next_phase = "validating" if val_report["passed"] else "repair_required"
        job_after.state = next_phase
        job_after.lease_token = None
        job_after.lease_until = None
        job_after.validation_json = val_report
        job_after.progress_json = {**(job_after.progress_json or {}), "stage": next_phase}
        job_after.version = int(job_after.version or 0) + 1
        job_after.updated_at = now_post
        update_migration_guard_phase_in_tx(
            session,
            owner_id=owner_id,
            job_id=job_id,
            guard_phase=next_phase,
            publish_scope={"committed": True, "manifest_digest": manifest_digest},
            now=now_post,
        )
        res = public_migration_job(job_after)
        session.add(
            DriveAccountMigrationCommandRow(
                id=uuid.uuid4().hex,
                owner_id=owner_id,
                idempotency_key=idem,
                action="cutover",
                request_hash=req_hash,
                job_id=job_id,
                state="completed",
                result_json=res,
                created_at=now_post,
                updated_at=now_post,
            )
        )
        session.flush()
        return {**res, "replayed": False}


def validate_migration_job(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    idempotency_key: str | None = None,
    expected_version: int | None = None,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
) -> dict[str, Any]:
    """Re-run automated post-commit validation on ``validating`` or post-commit ``repair_required`` jobs (§4.5, §7.2)."""
    from .drive_account_migration import (
        _sha256_json,
        _store_of,
        public_migration_job,
        require_migration_capability,
        update_migration_guard_phase_in_tx,
    )

    require_migration_capability("cutover_enabled")
    store = _store_of(repo)
    idem = str(idempotency_key or "").strip() or None
    req_hash = _sha256_json({"action": "validate", "job_id": job_id, "expected_version": expected_version})

    with store.db_lock(), store.Session() as session:
        if idem:
            replayed = _check_existing_command_in_tx(
                session, owner_id=owner_id, idempotency_key=idem, request_hash=req_hash
            )
            if replayed is not None:
                return replayed
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        _assert_expected_version(job, expected_version)
        if job.cutover_committed_at is None or job.state not in {"validating", "repair_required"}:
            raise APIError(
                "INVALID_JOB_STATE",
                f"仅已完成切流提交且处于 validating / repair_required 的作业可执行验收检查（当前：{job.state}）",
                409,
            )

    val_report = _run_automated_post_cutover_checks(
        repo,
        owner_id,
        job_id,
        source_storage=source_storage,
        target_storage=target_storage,
        vault=vault,
    )

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        if idem:
            replayed = _check_existing_command_in_tx(
                session, owner_id=owner_id, idempotency_key=idem, request_hash=req_hash
            )
            if replayed is not None:
                return replayed
        job = session.scalar(
            select(DriveAccountMigrationJobRow)
            .where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
            .with_for_update()
        )
        assert job is not None
        now = utcnow()
        next_phase = "validating" if val_report["passed"] else "repair_required"
        job.state = next_phase
        job.validation_json = val_report
        job.progress_json = {**(job.progress_json or {}), "stage": next_phase}
        job.version = int(job.version or 0) + 1
        job.updated_at = now
        update_migration_guard_phase_in_tx(
            session,
            owner_id=owner_id,
            job_id=job_id,
            guard_phase=next_phase,
            publish_scope={"committed": True},
            now=now,
        )
        res = public_migration_job(job)
        if idem:
            session.add(
                DriveAccountMigrationCommandRow(
                    id=uuid.uuid4().hex,
                    owner_id=owner_id,
                    idempotency_key=idem,
                    action="validate",
                    request_hash=req_hash,
                    job_id=job_id,
                    state="completed",
                    result_json=res,
                    created_at=now,
                    updated_at=now,
                )
            )
        session.flush()
        return {**res, "replayed": False}


def accept_migration_job(
    repo: Repository,
    owner_id: str,
    job_id: str,
    *,
    idempotency_key: str,
    abandon_source_cleanup: bool = False,
    expected_version: int | None = None,
    source_storage: DriveStorage | None = None,
    target_storage: DriveStorage | None = None,
    vault: DriveVaultStore | None = None,
) -> dict[str, Any]:
    """Confirm post-cutover validation, release persistent guard, and finalize job (§4.5, §7.2)."""
    from .drive_account_migration import (
        _sha256_json,
        _store_of,
        get_migration_capabilities,
        public_migration_job,
        release_migration_guard_in_tx,
        require_migration_capability,
        update_migration_guard_phase_in_tx,
    )

    require_migration_capability("cutover_enabled")
    idem = _require_idempotency_key(idempotency_key, "确认迁移验收")
    store = _store_of(repo)
    req_hash = _sha256_json(
        {
            "action": "accept",
            "job_id": job_id,
            "abandon_source_cleanup": bool(abandon_source_cleanup),
            "expected_version": expected_version,
        }
    )

    with store.db_lock(), store.Session() as session:
        replayed = _check_existing_command_in_tx(
            session, owner_id=owner_id, idempotency_key=idem, request_hash=req_hash
        )
        if replayed is not None:
            return replayed
        job = session.scalar(
            select(DriveAccountMigrationJobRow).where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
        )
        if job is None:
            raise APIError("NOT_FOUND", "迁移作业不存在", 404)
        _assert_expected_version(job, expected_version)
        if job.cutover_committed_at is None or (
            job.state != "validating"
            and not (job.state == "awaiting_cleanup" and abandon_source_cleanup)
        ):
            raise APIError(
                "INVALID_JOB_STATE",
                f"仅通过验收检查且处于 validating（或放弃源端回收的 awaiting_cleanup）作业允许确认验收（当前：{job.state}）",
                409,
            )
        needs_live_val = job.state == "validating" and (job.validation_json or {}).get("passed") is not True

    if needs_live_val:
        val_report = _run_automated_post_cutover_checks(
            repo,
            owner_id,
            job_id,
            source_storage=source_storage,
            target_storage=target_storage,
            vault=vault,
        )
        if not val_report["passed"]:
            with store.db_lock(), store.Session.begin() as session:
                store.begin_immediate(session)
                j_fail = session.get(DriveAccountMigrationJobRow, job_id, with_for_update=True)
                if j_fail is not None:
                    now_f = utcnow()
                    j_fail.state = "repair_required"
                    j_fail.validation_json = val_report
                    j_fail.progress_json = {**(j_fail.progress_json or {}), "stage": "repair_required"}
                    j_fail.version = int(j_fail.version or 0) + 1
                    j_fail.updated_at = now_f
                    update_migration_guard_phase_in_tx(
                        session,
                        owner_id=owner_id,
                        job_id=job_id,
                        guard_phase="repair_required",
                        publish_scope={"committed": True},
                        now=now_f,
                    )
            raise APIError(
                "VALIDATION_NOT_PASSED",
                "提交后自动验收检查未通过，已转入修复状态（repair_required），未通过检查无法确认验收",
                409,
            )
    else:
        val_report = None

    caps = get_migration_capabilities()
    with store.db_lock(), store.Session() as pre_sess:
        j_info = pre_sess.get(DriveAccountMigrationJobRow, job_id)
        tgt_acct_pre = str(j_info.target_account_id) if j_info is not None else ""
        src_acct_pre = str(j_info.source_account_id) if j_info is not None else ""
        subdir_pre = str(j_info.subdir) if j_info is not None else native_drive_subdir()
    retained_on_source = sorted(
        drive_outputs_governance.list_secondary_output_locations(
            store,
            owner_id,
            primary_account_id=tgt_acct_pre,
            subdir=subdir_pre,
        ).get(src_acct_pre, set())
    )

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        replayed = _check_existing_command_in_tx(
            session, owner_id=owner_id, idempotency_key=idem, request_hash=req_hash
        )
        if replayed is not None:
            return replayed

        job = session.scalar(
            select(DriveAccountMigrationJobRow)
            .where(
                DriveAccountMigrationJobRow.id == job_id,
                DriveAccountMigrationJobRow.owner_id == owner_id,
            )
            .with_for_update()
        )
        assert job is not None
        _assert_expected_version(job, expected_version)
        if val_report is not None:
            job.validation_json = val_report
        if (job.validation_json or {}).get("passed") is not True:
            raise APIError("VALIDATION_NOT_PASSED", "验收检查尚未通过，禁止确认验收", 409)

        init_prev = session.get(DriveAccountMigrationPreviewRow, job.preview_id)
        init_scope = dict(init_prev.scope_json or {}) if init_prev is not None else {}
        opts = dict(job.options_json or {})
        src_disp = str(opts.get("source_disposition") or "keep")

        now = utcnow()
        enter_cleanup = (
            src_disp == "trash_after_verify"
            and not abandon_source_cleanup
            and bool(caps.get("source_trash_enabled"))
        )
        next_state = "awaiting_cleanup" if enter_cleanup else "completed"

        kp = dict(job.key_prep_json or {})
        prev_fin = dict(job.finalization_json or {})
        job.state = next_state
        job.lease_token = None
        job.lease_until = None
        job.progress_json = {**(job.progress_json or {}), "stage": next_state}
        job.finalization_json = {
            **prev_fin,
            "accepted_at": prev_fin.get("accepted_at") or utc_isoformat(now),
            "source_preserved": True,
            "source_disposition_effective": "trash_after_verify" if enter_cleanup else "keep",
            **(
                {"source_cleanup_abandoned_at": utc_isoformat(now)}
                if abandon_source_cleanup
                else {}
            ),
            "retained_outputs_on_source": retained_on_source,
            "superseded_plaintexts": list(init_scope.get("superseded_plaintexts") or []),
            "retained_unreadable": list(init_scope.get("retained_unreadable") or []),
            "unscanned_scopes": list(init_scope.get("unscanned_scopes") or []),
            "added_readonly_key_ids": list(kp.get("added_readonly_key_ids") or []),
        }
        job.version = int(job.version or 0) + 1
        job.updated_at = now

        # Release persistent publish protection so normal business operations resume (§4.5)!
        release_migration_guard_in_tx(session, owner_id=owner_id, job_id=job_id)

        res = public_migration_job(job)
        session.add(
            DriveAccountMigrationCommandRow(
                id=uuid.uuid4().hex,
                owner_id=owner_id,
                idempotency_key=idem,
                action="accept",
                request_hash=req_hash,
                job_id=job_id,
                state="completed",
                result_json=res,
                created_at=now,
                updated_at=now,
            )
        )
        session.flush()
        return {**res, "replayed": False}
