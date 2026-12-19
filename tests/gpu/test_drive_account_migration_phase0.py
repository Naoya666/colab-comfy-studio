"""Phase 0 tests for Google Drive cross-account migration foundation (T01, T02, T03, T06 + HTTP gate).

Covers:
- T01: Physical Drive account resolution & storage, same Google principal block, principal drift
       detection, revoked token block, shared target parent block, duplicate folders block,
       incompleteSearch fail-closed, read-only preview never creating folders on brand-new B.
- T02: Encrypted A protection preserved on normal mutations; physical resolution ignores A->B
       delegation and reads A's own credentials/trash; job-scoped trash_delete rejects empty IDs,
       other owner, other job, metadata_only, B files, and unrelated A trash files.
- T03: Cross-process owner mutex (at most 1 active job), idempotency replay after preview expiry
       & param conflict 409, lease_epoch fencing against stale workers, write-path guard integration,
       scope drift after pause ("preview only shrinks, never expands").
- T06: Single-transaction atomic cutover with deterministic crash injection at every step,
       all-or-nothing rollback on pre-commit failure, restart reconciliation via cutover_committed_at,
       batch reference migration + A->B->C redirect compression + cycle/depth detection,
       selective delegation/default-storage switching leaving third account C untouched.
- HTTP API Phase 0 contract: /eligibility & /preview open read-only with no-store; mutating routes
  strictly blocked by MIGRATION_PHASE_DISABLED (403); no secret/token/path leaks in job responses.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from app.db import (
    DriveAccountMigrationGuardRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    DriveAccountMigrationPreviewRow,
    DriveOutputLocationRow,
    DriveWorkspaceEntryRow,
    NativeOffloadedOutputRow,
    NativeOutputRedirectRow,
    SettingRow,
    Store,
)
from app.errors import APIError
from app.gpu import (
    account_lifecycle,
    drive_encryption_config,
    drive_outputs_governance,
    drive_storage_governance,
    drive_usage,
    native,
    native_outputs,
    native_workflow_prefs,
)
from app.gpu import (
    drive_account_migration as dam,
)
from app.gpu.accounts import AccountService
from app.gpu.drive import DriveStorage
from app.gpu.drive_vault import VaultScope
from app.gpu.repository import GpuAccountRow, GpuFileRow, ModelLibraryRow, Repository
from app.gpu.train_repository import TrainDatasetItemRow, TrainDatasetRow
from app.main import app as fastapi_app
from app.security import encrypt_secret
from fastapi.testclient import TestClient
from sqlalchemy import select

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner-mig"
SUBDIR = "native-comfy"


def _make_store_and_repo(tmp_path: Path) -> tuple[Store, Repository]:
    store = Store(f"sqlite:///{tmp_path / 'mig_phase0.db'}")
    repo = Repository(store)
    return store, repo


def _create_account_with_drive(
    repo: Repository,
    owner_id: str,
    account_id: str,
    alias: str,
    *,
    drive_account_id: str | None = None,
    drive_connected: bool = True,
    drive_auth_state: str = "healthy",
    revoked: bool = False,
    archived: bool = False,
    enabled: bool = True,
) -> dict[str, Any]:
    acct_data: dict[str, Any] = {
        "account_id": account_id,
        "alias": alias,
        "enabled": enabled,
        "archived": archived,
        "allow_allocation": True,
        "drive_account_id": drive_account_id,
        "drive_auth_state": drive_auth_state if drive_connected else "not_connected",
        "drive_connected": drive_connected and drive_auth_state == "healthy",
    }
    row = repo.create("accounts", owner_id, acct_data, record_id=account_id)
    if drive_connected:
        repo.create(
            "credentials",
            owner_id,
            {
                "provider": "google",
                "purpose": "drive",
                "account_id": account_id,
                "client_id": f"cid-{account_id}",
                "encrypted_client_secret": encrypt_secret("secret"),
                "encrypted_refresh_token": encrypt_secret(f"rt-{account_id}"),
                "encrypted_access_token": encrypt_secret(f"at-{account_id}"),
                "expires_at": 4102444800,
                "scope": "https://www.googleapis.com/auth/drive.file",
                "auth_state": drive_auth_state,
                "revoked": revoked,
            },
        )
    return row


def _seed_source_drive(drive: MockDriveV3, owner_id: str = OWNER, subdir: str = SUBDIR) -> dict[str, str]:
    subdir_fid = drive.ensure_path(["AI-Studio", owner_id, subdir])
    user_fid = drive.mkdir("user", subdir_fid)
    wf_fid = drive.mkdir("workflows", user_fid)
    out_fid = drive.mkdir("output", subdir_fid)
    wf_file = drive.put_file("demo.json", wf_fid, b'{"nodes":[]}', mime="application/json")
    out_file = drive.put_file("img1.png", out_fid, b"\x89PNG\r\n\x1a\n" + b"A" * 64, mime="image/png")
    return {
        "subdir_fid": subdir_fid,
        "user_fid": user_fid,
        "wf_fid": wf_fid,
        "out_fid": out_fid,
        "wf_file": wf_file,
        "out_file": out_file,
    }


# ---------------------------------------------------------------------------
# T01: Physical identity binding, principal check, sharing, dupes, pagination
# ---------------------------------------------------------------------------


def test_t01_physical_resolution_strict_no_delegation_or_legacy_fallback(tmp_path: Path):
    store, repo = _make_store_and_repo(tmp_path)
    try:
        _create_account_with_drive(repo, OWNER, "acct-b", "Account B")
        _create_account_with_drive(repo, OWNER, "acct-a", "Account A", drive_account_id="acct-b")
        # Legacy unscoped credential must NEVER be borrowed by physical resolution
        default_id = AccountService.default_account_id(OWNER)
        repo.create(
            "accounts",
            OWNER,
            {"account_id": default_id, "alias": "Legacy Default", "enabled": True},
            record_id=default_id,
        )
        repo.create(
            "credentials",
            OWNER,
            {
                "provider": "google",
                "purpose": "drive",
                "account_id": None,
                "encrypted_refresh_token": encrypt_secret("legacy-rt"),
                "scope": "https://www.googleapis.com/auth/drive.file",
                "auth_state": "healthy",
            },
        )

        # Explicit resolution follows delegation A -> B, whereas physical resolution pins strictly to A!
        exp_id, _, _ = drive_usage.resolve_explicit_drive_account(repo, OWNER, "acct-a")
        assert exp_id == "acct-b"

        phys_id, phys_alias, phys_meta = drive_usage.resolve_physical_drive_account(repo, OWNER, "acct-a")
        assert phys_id == "acct-a"
        assert phys_alias == "Account A"
        assert phys_meta["delegated_to"] == "acct-b"

        # DriveStorage.for_physical_account binds strictly to A without spoofing external_adopted
        phys_storage = DriveStorage.for_physical_account(repo, OWNER, "acct-a")
        try:
            assert phys_storage.account_id == "acct-a"
            assert phys_storage.job.get("runtime_origin") != "external_adopted"
            assert phys_storage.google.strict_physical is True
        finally:
            phys_storage.client.close()

        # Rejects None, blank, "default", unknown account, other owner, and unscoped legacy slot
        for bad_id in (None, "", "   ", "default", "nonexistent"):
            with pytest.raises(APIError):
                drive_usage.resolve_physical_drive_account(repo, OWNER, bad_id)

        with pytest.raises(APIError) as exc_info:
            drive_usage.resolve_physical_drive_account(repo, OWNER, default_id)
        assert exc_info.value.code == "DRIVE_ACCOUNT_NOT_CONNECTED"

        with pytest.raises(APIError) as exc_other:
            drive_usage.resolve_physical_drive_account(repo, "other-owner", "acct-a")
        assert exc_other.value.code == "DRIVE_ACCOUNT_NOT_FOUND"
    finally:
        store.engine.dispose()


def test_t01_preview_blocks_same_principal_shared_target_dupes_incomplete_and_revoked(tmp_path: Path):
    store, repo = _make_store_and_repo(tmp_path)
    try:
        _create_account_with_drive(repo, OWNER, "acct-a", "Source A")
        _create_account_with_drive(repo, OWNER, "acct-b", "Target B")

        # 1. Brand-new B with NO AI-Studio folder -> read-only preview succeeds, records "missing", zero writes on B!
        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-B", user_email="b@example.com")
        _seed_source_drive(drive_a)

        res_ok = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )
        assert res_ok["can_proceed"] is True
        assert res_ok["preview_id"] is not None
        assert res_ok["estimates"]["total_files"] == 2
        tgt_id_snap = res_ok["scope"]["target_identity"]
        assert tgt_id_snap["folder_status"] == "missing"
        assert tgt_id_snap["nearest_parent_id"] == "root"
        assert tgt_id_snap["missing_segments"] == ["AI-Studio", OWNER, SUBDIR]
        # Verify strictly read-only: ZERO POST/PATCH/PUT/DELETE requests on A or B!
        assert all(req["method"] == "GET" for req in drive_a.request_log)
        assert all(req["method"] == "GET" for req in drive_b.request_log)
        assert len(drive_b.files) == 0

        # 2. Two local accounts authorizing the SAME Google principal -> blocked, preview_id=None
        drive_b_same = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        res_same = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b_same.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )
        assert res_same["can_proceed"] is False
        assert res_same["preview_id"] is None
        assert any(b["code"] == "SAME_GOOGLE_PRINCIPAL" for b in res_same["blockers"])

        # 3. Principal changed after preview -> verify_physical_identity_unchanged blocks with PHYSICAL_ACCOUNT_CHANGED
        drive_a_swapped = MockDriveV3(permission_id="perm-DIFFERENT", user_email="other@example.com")
        with pytest.raises(APIError) as exc_swap:
            dam.verify_physical_identity_unchanged(
                drive_a_swapped.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                res_ok["scope"]["source_identity"],
            )
        assert exc_swap.value.code == "PHYSICAL_ACCOUNT_CHANGED"

        # 4. Shared parent directory on target B -> blocked with SHARED_TARGET_BLOCKED
        drive_b_shared = MockDriveV3(permission_id="perm-B", user_email="b@example.com")
        drive_b_shared.mkdir(
            "AI-Studio",
            "root",
            shared=True,
            permissions=[
                {"id": "perm-B", "type": "user", "role": "owner"},
                {"id": "perm-OTHER", "type": "user", "role": "writer"},
            ],
        )
        res_shared = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b_shared.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )
        assert res_shared["can_proceed"] is False
        assert res_shared["preview_id"] is None
        assert any(b["code"] == "SHARED_TARGET_BLOCKED" for b in res_shared["blockers"])

        # 5. Duplicate folders on source A -> blocked with DUPLICATE_FOLDER_CONFLICT
        drive_a_dup = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        ai_root = drive_a_dup.mkdir("AI-Studio", "root")
        drive_a_dup.mkdir(OWNER, ai_root)
        drive_a_dup.mkdir(OWNER, ai_root, allow_duplicate=True)
        res_dup = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            source_storage=drive_a_dup.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )
        assert res_dup["can_proceed"] is False
        assert res_dup["preview_id"] is None
        assert any(b["code"] == "DUPLICATE_FOLDER_CONFLICT" for b in res_dup["blockers"])

        # 6. incompleteSearch=true during pagination -> fails closed with INCOMPLETE_ENUMERATION
        drive_a_inc = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        _seed_source_drive(drive_a_inc)
        drive_a_inc.incomplete_search_remaining = 1
        with pytest.raises(APIError) as exc_inc:
            dam.preview_account_migration(
                repo,
                OWNER,
                source_account_id="acct-a",
                target_account_id="acct-b",
                source_storage=drive_a_inc.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            )
        assert exc_inc.value.code == "INCOMPLETE_ENUMERATION"

        # 7. Token revoked on source A -> blocked without fallback
        creds = repo.list("credentials", OWNER)
        a_cred = next(c for c in creds if c.get("account_id") == "acct-a" and c.get("purpose") == "drive")
        repo.update("credentials", a_cred["id"], {"revoked": True}, OWNER)
        with pytest.raises(APIError) as exc_rev:
            drive_usage.resolve_physical_drive_account(repo, OWNER, "acct-a")
        assert exc_rev.value.code == "DRIVE_ACCOUNT_NOT_CONNECTED"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# T02: Encrypted A protection + physical isolation after A->B + job-scoped trash_delete
# ---------------------------------------------------------------------------


def test_t02_encrypted_account_protection_and_job_scoped_physical_trash_delete(tmp_path: Path):
    store, repo = _make_store_and_repo(tmp_path)
    try:
        _create_account_with_drive(repo, OWNER, "acct-a", "Source A")
        _create_account_with_drive(repo, OWNER, "acct-b", "Target B")

        # Enable client-side encryption on A
        scope_a = VaultScope(OWNER, "acct-a", SUBDIR)
        drive_encryption_config._save_encryption_config(
            store,
            scope_a,
            {
                "enabled": True,
                "input_sync_policy": "encrypted",
                "policy_version": 1,
                "active_key_id": "key-a-1",
                "vault_initialized": True,
                "ever_enabled": True,
            },
        )

        # Normal delegation mutation on encrypted A is STILL blocked by protect_encryption_account_mutation
        svc = AccountService(repo, OWNER)
        with pytest.raises(APIError) as exc_enc:
            account_lifecycle.protect_encryption_account_mutation(svc, "acct-a")
        assert exc_enc.value.code == "DRIVE_ENCRYPTION_ACCOUNT_IN_USE"

        # Simulate committed migration A -> B (A now delegates compute to B, while keeping own Drive credentials)
        repo.update("accounts", "acct-a", {"drive_account_id": "acct-b"}, OWNER)

        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-B", user_email="b@example.com")
        a_out = drive_a.ensure_path(["AI-Studio", OWNER, SUBDIR, "output"])
        b_out = drive_b.ensure_path(["AI-Studio", OWNER, SUBDIR, "output"])

        a_migrated_trashed = drive_a.put_file("mig.png", a_out, b"mig-bytes", file_id="a-mig-1", trashed=True, explicitly_trashed=True)
        a_unrelated_trashed = drive_a.put_file("old.png", a_out, b"old-bytes", file_id="a-unrel-1", trashed=True, explicitly_trashed=True)
        b_unrelated_trashed = drive_b.put_file("b_trash.png", b_out, b"b-bytes", file_id="b-trash-1", trashed=True, explicitly_trashed=True)

        now = datetime.now(timezone.utc)
        with store.Session.begin() as session:
            session.add(
                DriveAccountMigrationPreviewRow(
                    id="prev-t02",
                    owner_id=OWNER,
                    kind="initial",
                    expires_at=now + timedelta(minutes=15),
                    consumed_at=now,
                    snapshot_digest="d-t02",
                    state="consumed",
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                DriveAccountMigrationJobRow(
                    id="job-t02",
                    owner_id=OWNER,
                    preview_id="prev-t02",
                    idempotency_key="idem-t02",
                    request_hash="h-t02",
                    source_account_id="acct-a",
                    target_account_id="acct-b",
                    subdir=SUBDIR,
                    cutover_committed_at=now,
                    state="awaiting_cleanup",
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                DriveAccountMigrationItemRow(
                    id="item-t02-ok",
                    preview_id="prev-t02",
                    job_id="job-t02",
                    owner_id=OWNER,
                    old_file_id=a_migrated_trashed,
                    new_file_id="b-new-1",
                    bucket="native_outputs",
                    target_origin="created",
                    cleanup_eligible=True,
                    checkpoint="published",
                    state="done",
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                DriveAccountMigrationItemRow(
                    id="item-t02-meta",
                    preview_id="prev-t02",
                    job_id="job-t02",
                    owner_id=OWNER,
                    old_file_id="meta-only-1",
                    new_file_id=None,
                    bucket="models_with_source",
                    target_origin="metadata_only",
                    cleanup_eligible=False,
                    checkpoint="reference_ready",
                    state="done",
                    created_at=now,
                    updated_at=now,
                )
            )

        # Empty IDs, other owner, other job, metadata_only, unrelated A trash, and B trash are ALL rejected!
        with pytest.raises(APIError) as exc_empty:
            dam.validate_migration_source_trash_candidates(store, OWNER, job_id="job-t02", requested_file_ids=[])
        assert exc_empty.value.code == "VALIDATION_ERROR"

        with pytest.raises(APIError) as exc_owner:
            dam.validate_migration_source_trash_candidates(
                store, "other-owner", job_id="job-t02", requested_file_ids=[a_migrated_trashed]
            )
        assert exc_owner.value.code == "NOT_FOUND"

        for bad_fid in (a_unrelated_trashed, b_unrelated_trashed, "meta-only-1"):
            with pytest.raises(APIError) as exc_bad:
                dam.validate_migration_source_trash_candidates(
                    store, OWNER, job_id="job-t02", requested_file_ids=[bad_fid]
                )
            assert exc_bad.value.code == "TRASH_SCOPE_RESTRICTED"

        # trash_empty is forbidden for migration-scoped cleanup
        with pytest.raises(APIError) as exc_te:
            drive_storage_governance.preview_cleanup(
                repo,
                OWNER,
                account_id="acct-a",
                action="trash_empty",
                delete_mode="permanent",
                params={"file_ids": [a_migrated_trashed]},
                drive=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                migration_job_id="job-t02",
            )
        assert exc_te.value.code == "TRASH_SCOPE_RESTRICTED"

        # Valid job-scoped trash_delete on physical A lists ONLY a_migrated_trashed (never B's trash or unrelated A trash!)
        preview = drive_storage_governance.preview_cleanup(
            repo,
            OWNER,
            account_id="acct-a",
            action="trash_delete",
            delete_mode="permanent",
            params={"file_ids": [a_migrated_trashed]},
            drive=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            migration_job_id="job-t02",
        )
        assert preview["account_id"] == "acct-a"
        assert preview["item_count"] == 1
        assert preview["samples"][0]["id"] == a_migrated_trashed
        assert len(drive_b.request_log) == 0
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# T03: Concurrency mutex, idempotency, lease fencing, write-path guards, drift
# ---------------------------------------------------------------------------


def test_t03_mutex_idempotency_lease_fencing_guards_and_drift(tmp_path: Path):
    store, repo = _make_store_and_repo(tmp_path)
    try:
        _create_account_with_drive(repo, OWNER, "acct-a", "Source A")
        _create_account_with_drive(repo, OWNER, "acct-b", "Target B")

        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-B", user_email="b@example.com")
        seeded = _seed_source_drive(drive_a)

        prev1 = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )
        prev2 = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )
        assert prev1["preview_id"] and prev2["preview_id"]

        # 1. Concurrent creation from two previews -> ONLY ONE wins the owner guard PK!
        def _try_create(pid: str, idem: str):
            return dam.consume_preview_and_create_job(
                store,
                OWNER,
                preview_id=pid,
                idempotency_key=idem,
                request_payload={"confirmed": True},
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_try_create, prev1["preview_id"], "idem-race-1")
            f2 = pool.submit(_try_create, prev2["preview_id"], "idem-race-2")
            outcomes = []
            for fut in (f1, f2):
                try:
                    outcomes.append(("ok", fut.result()))
                except APIError as err:
                    outcomes.append(("err", err.code))

        ok_results = [val for kind, val in outcomes if kind == "ok"]
        err_codes = [val for kind, val in outcomes if kind == "err"]
        assert len(ok_results) == 1
        assert err_codes == ["MIGRATION_ALREADY_ACTIVE"]
        winner = ok_results[0]
        winner_pid = winner["preview_id"]
        winner_idem = "idem-race-1" if winner_pid == prev1["preview_id"] else "idem-race-2"
        job_id = winner["id"]

        # 2. Idempotent replay succeeds EVEN AFTER preview is consumed/expired; different params -> 409!
        replayed = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=winner_pid,
            idempotency_key=winner_idem,
            request_payload={"confirmed": True},
            now=datetime.now(timezone.utc) + timedelta(hours=2),
        )
        assert replayed["id"] == job_id
        assert replayed["replayed"] is True

        with pytest.raises(APIError) as exc_idem:
            dam.consume_preview_and_create_job(
                store,
                OWNER,
                preview_id=winner_pid,
                idempotency_key=winner_idem,
                request_payload={"confirmed": True, "extra": "mutated"},
            )
        assert exc_idem.value.code == "IDEMPOTENCY_CONFLICT"

        # 3. Lease epoch fencing: old worker with stale epoch/token CANNOT renew or advance state!
        t0 = datetime.now(timezone.utc)
        lease1 = dam.acquire_job_lease(store, OWNER, job_id, expected_states=("queued",), ttl_seconds=60, now=t0)
        assert lease1["lease_epoch"] == 1
        # Active lease blocks concurrent takeover
        with pytest.raises(APIError) as exc_held:
            dam.acquire_job_lease(store, OWNER, job_id, expected_states=("queued",), ttl_seconds=60, now=t0 + timedelta(seconds=10))
        assert exc_held.value.code == "LEASE_HELD"

        # After expiry, worker 2 takes over with epoch=2
        lease2 = dam.acquire_job_lease(store, OWNER, job_id, expected_states=("queued",), ttl_seconds=60, now=t0 + timedelta(seconds=120))
        assert lease2["lease_epoch"] == 2
        assert lease2["lease_token"] != lease1["lease_token"]

        # Stale worker 1 fails with LEASE_LOST
        with pytest.raises(APIError) as exc_stale_renew:
            dam.renew_job_lease(
                store, OWNER, job_id, lease_epoch=lease1["lease_epoch"], lease_token=lease1["lease_token"], now=t0 + timedelta(seconds=125)
            )
        assert exc_stale_renew.value.code == "LEASE_LOST"

        with pytest.raises(APIError) as exc_stale_adv:
            dam.advance_job_state(
                store,
                OWNER,
                job_id,
                expected_state="queued",
                expected_version=lease1["version"],
                lease_epoch=lease1["lease_epoch"],
                lease_token=lease1["lease_token"],
                new_state="running",
                now=t0 + timedelta(seconds=125),
            )
        assert exc_stale_adv.value.code == "LEASE_LOST"

        # Current worker 2 advances cleanly
        adv = dam.advance_job_state(
            store,
            OWNER,
            job_id,
            expected_state="queued",
            expected_version=lease2["version"],
            lease_epoch=lease2["lease_epoch"],
            lease_token=lease2["lease_token"],
            new_state="running",
            now=t0 + timedelta(seconds=125),
        )
        assert adv["state"] == "running"

        # 4. Write-path guards block encryption config, account mutation, governance cleanup, model storage, and native offline edit
        idle, code, _ = drive_encryption_config.check_scope_idle(repo, VaultScope(OWNER, "acct-a", SUBDIR))
        assert idle is False
        assert code == "ACCOUNT_MIGRATION_IN_PROGRESS"

        with pytest.raises(APIError) as exc_acct:
            account_lifecycle.protect_encryption_account_mutation(AccountService(repo, OWNER), "acct-a")
        assert exc_acct.value.code == "ACCOUNT_MIGRATION_IN_PROGRESS"

        with pytest.raises(APIError) as exc_gov:
            drive_storage_governance.preview_cleanup(
                repo,
                OWNER,
                account_id="acct-a",
                action="trash_empty",
                delete_mode="permanent",
                drive=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            )
        assert exc_gov.value.code == "ACCOUNT_MIGRATION_IN_PROGRESS"

        writable, _ = native.workspace_offline_status(repo, OWNER)
        assert writable is False

        # Credential revocation is NEVER blocked by migration guard (§4.2)
        dam.assert_no_active_account_migration(store, OWNER, account_id="acct-a", operation="credential_revoke")

        # 5. Scope drift after pause: newly added core file blocks resume and never expands existing job!
        drift = dam.detect_scope_drift_after_pause(
            frozen_item_ids={seeded["wf_file"], seeded["out_file"]},
            current_remote_ids={seeded["wf_file"], seeded["out_file"], "new-core-wf-999"},
            core_remote_ids={seeded["wf_file"], "new-core-wf-999"},
        )
        assert drift["blocked"] is True
        assert drift["error_code"] == "SOURCE_DRIFTED"
        assert drift["added_core_file_ids"] == ["new-core-wf-999"]
        assert drift["requires_repreview"] is True
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# T06: Atomic single-TX cutover, crash injection, restart reconcile, redirects
# ---------------------------------------------------------------------------


def _setup_cutover_fixture(tmp_path: Path):
    store, repo = _make_store_and_repo(tmp_path)
    _create_account_with_drive(repo, OWNER, "acct-a", "Source A")
    _create_account_with_drive(repo, OWNER, "acct-b", "Target B")
    _create_account_with_drive(repo, OWNER, "acct-c", "Third C")
    _create_account_with_drive(repo, OWNER, "acct-d", "Compute D -> A", drive_account_id="acct-a")
    _create_account_with_drive(repo, OWNER, "acct-e", "Compute E -> C", drive_account_id="acct-c")

    # Default storage initially points to A
    storage_ident = hashlib.sha256(f"model-storage:{OWNER}".encode()).hexdigest()
    repo.create("files", OWNER, {"kind": "model_library_storage", "account_id": "acct-a"}, record_id=storage_ident)

    # Enable encryption on A
    scope_a = VaultScope(OWNER, "acct-a", SUBDIR)
    drive_encryption_config._save_encryption_config(
        store,
        scope_a,
        {
            "enabled": True,
            "input_sync_policy": "encrypted",
            "policy_version": 2,
            "active_key_id": "key-a-1",
            "vault_initialized": True,
            "ever_enabled": True,
        },
    )

    # Favorites, ImgBed, attribution, workflow prefs, prior redirect (origin -> old-1), offloaded rows, model, dataset
    now = datetime.now(timezone.utc)
    with store.Session.begin() as session:
        session.add(
            SettingRow(
                id=native_outputs._favorites_key(OWNER),
                owner_id=OWNER,
                data={"ids": {"old-out-1": True, "retained-out-2": True}},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            SettingRow(
                id=native_outputs._imgbed_map_key(OWNER),
                owner_id=OWNER,
                data={"items": {"old-out-1": {"url": "https://img.example/1.png"}}},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            SettingRow(
                id=f"native-output-attribution:{OWNER}",
                owner_id=OWNER,
                data={"by_file_id": {"old-out-1": {"workflow_key": "comfy:demo.json", "drive_account_id": "acct-a"}}},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            SettingRow(
                id=native_workflow_prefs.prefs_settings_key(OWNER, "acct-a"),
                owner_id=OWNER,
                data={
                    "schema": native_workflow_prefs.SCHEMA_VERSION,
                    "drive_account_id": "acct-a",
                    "categories": [{"id": "cat-a", "name": "Cat A"}],
                    "items": {"comfy:demo.json": {"cover_asset_id": "native:old-out-1", "starred": True}},
                },
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        # Existing B workflow pref MUST be preserved (not clobbered!)
        session.add(
            SettingRow(
                id=native_workflow_prefs.prefs_settings_key(OWNER, "acct-b"),
                owner_id=OWNER,
                data={
                    "schema": native_workflow_prefs.SCHEMA_VERSION,
                    "drive_account_id": "acct-b",
                    "categories": [{"id": "cat-b", "name": "Cat B"}],
                    "items": {"comfy:b_existing.json": {"starred": True}},
                },
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        # Existing redirect: orig-0 -> old-out-1 (from earlier account X) to test chain compression X -> A -> B!
        session.add(
            NativeOutputRedirectRow(
                id=drive_outputs_governance.redirect_row_id(OWNER, "orig-0"),
                owner_id=OWNER,
                old_file_id="orig-0",
                new_file_id="old-out-1",
                state="active",
                data={"old_file_id": "orig-0", "new_file_id": "old-out-1", "origin_account_id": "acct-x", "source_account_id": "acct-x", "target_account_id": "acct-a"},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            NativeOffloadedOutputRow(
                id="off-selected",
                owner_id=OWNER,
                account_id="acct-a",
                file_id="off-f1",
                state="offloaded",
                data={"account_id": "acct-a", "filename": "off1.png"},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            NativeOffloadedOutputRow(
                id="off-unselected",
                owner_id=OWNER,
                account_id="acct-a",
                file_id="off-f2",
                state="offloaded",
                data={"account_id": "acct-a", "filename": "off2.png"},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            ModelLibraryRow(
                id="model-1",
                owner_id=OWNER,
                state="ready",
                data={"account_id": "acct-a", "drive_file_id": "old-model-f1", "name": "demo.safetensors"},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            TrainDatasetRow(
                id="ds-1",
                owner_id=OWNER,
                state="ready",
                data={"drive_account_id": "acct-a", "drive_folder_id": "old-ds-fld"},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            TrainDatasetItemRow(
                id="ds-item-1",
                owner_id=OWNER,
                dataset_id="ds-1",
                state="ready",
                data={"drive_account_id": "acct-a", "drive_file_id": "old-ds-img-1", "caption": "hello"},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        # Seed preview, job in publishing state, and active guard
        session.add(
            DriveAccountMigrationPreviewRow(
                id="prev-cut",
                owner_id=OWNER,
                kind="initial",
                job_id="job-cut",
                expires_at=now + timedelta(minutes=15),
                consumed_at=now,
                snapshot_digest="snap-cut",
                state="consumed",
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            DriveAccountMigrationJobRow(
                id="job-cut",
                owner_id=OWNER,
                preview_id="prev-cut",
                idempotency_key="idem-cut",
                request_hash="req-cut",
                source_account_id="acct-a",
                target_account_id="acct-b",
                subdir=SUBDIR,
                key_prep_json={"keys_ready": True, "target_key_ids": ["key-b-1", "key-a-1"]},
                publish_guard_json={"manifest_digest": "manifest-digest-1"},
                state="publishing",
                version=3,
                lease_epoch=2,
                lease_token="tok-cut-secret",
                lease_until=now + timedelta(minutes=5),
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            DriveAccountMigrationGuardRow(
                owner_id=OWNER,
                job_id="job-cut",
                source_account_id="acct-a",
                target_account_id="acct-b",
                subdir=SUBDIR,
                guard_phase="publishing",
                created_at=now,
                updated_at=now,
            )
        )

    cutover_plan = {
        "expected_source_policy_version": 2,
        "expected_target_policy_version": 0,
        "expected_prepared_vault_fingerprints": ["key-b-1"],
        "expected_default_storage_account_id": "acct-a",
        "target_encryption_config": {
            "enabled": True,
            "input_sync_policy": "encrypted",
            "active_key_id": "key-b-1",
            "vault_initialized": True,
            "ever_enabled": True,
        },
        "file_id_map": {"old-out-1": "new-out-1"},
        "output_file_ids": ["old-out-1"],
        "workspace_entries": [
            {
                "category": "workflow",
                "relpath": "demo.json",
                "file_id": "new-wf-1",
                "encrypted": True,
                "key_id": "key-b-1",
            }
        ],
        "migrated_output_locations": [
            {"file_id": "new-out-1", "account_id": "acct-b", "subdir": SUBDIR, "remote_version": "5"}
        ],
        "retained_output_locations": [
            {"file_id": "retained-out-2", "account_id": "acct-a", "subdir": SUBDIR, "remote_version": "1"}
        ],
        "offloaded_file_ids": ["off-f1"],
        "model_updates": [
            {"model_id": "model-1", "patch": {"account_id": "acct-b", "drive_file_id": "new-model-f1"}}
        ],
        "dataset_updates": [
            {
                "dataset_id": "ds-1",
                "patch": {"drive_folder_id": "new-ds-fld"},
                "item_drive_file_map": {"ds-item-1": "new-ds-img-1"},
            }
        ],
        "rebind_account_ids": ["acct-a", "acct-d"],
        "switch_default_storage": True,
    }
    return store, repo, cutover_plan


@pytest.mark.parametrize(
    "crash_point",
    [
        "after_validation",
        "after_target_encryption_config",
        "after_output_references",
        "after_models_and_datasets",
        "after_rebind_before_commit",
        "before_commit",
    ],
)
def test_t06_cutover_pre_commit_crash_rolls_back_atomically(tmp_path: Path, crash_point: str):
    store, _repo, plan = _setup_cutover_fixture(tmp_path)
    try:
        class _InjectedCrash(RuntimeError):
            pass

        def _hook(stage_name: str) -> None:
            if stage_name == crash_point:
                raise _InjectedCrash(f"crash at {stage_name}")

        with pytest.raises(_InjectedCrash):
            dam.execute_cross_account_cutover(
                store,
                OWNER,
                job_id="job-cut",
                expected_version=3,
                lease_epoch=2,
                lease_token="tok-cut-secret",
                manifest_digest="manifest-digest-1",
                cutover_plan=plan,
                fault_hook=_hook,
            )

        # Verify ZERO partial mutations committed!
        with store.Session() as session:
            job = session.get(DriveAccountMigrationJobRow, "job-cut")
            assert job is not None
            assert job.cutover_committed_at is None
            assert job.state == "publishing"

            # Favorites still have old-out-1
            fav = session.get(SettingRow, native_outputs._favorites_key(OWNER))
            assert "old-out-1" in fav.data["ids"]
            assert "new-out-1" not in fav.data["ids"]

            # Account A and D delegations unchanged
            assert (session.get(GpuAccountRow, "acct-a").data or {}).get("drive_account_id") is None
            assert (session.get(GpuAccountRow, "acct-d").data or {}).get("drive_account_id") == "acct-a"

            # Default storage unchanged
            storage_ident = hashlib.sha256(f"model-storage:{OWNER}".encode()).hexdigest()
            assert (session.get(GpuFileRow, storage_ident).data or {}).get("account_id") == "acct-a"

            # Target B encryption config not written
            b_cfg = drive_encryption_config.load_encryption_config(store, VaultScope(OWNER, "acct-b", SUBDIR))
            assert b_cfg["enabled"] is False
            assert b_cfg["policy_version"] == 0

            # Model & dataset untouched
            assert (session.get(ModelLibraryRow, "model-1").data or {}).get("account_id") == "acct-a"
            assert (session.get(TrainDatasetRow, "ds-1").data or {}).get("drive_account_id") == "acct-a"

        # Restart reconciliation reports uncommitted & publish protection still active
        rec = dam.reconcile_cutover_status_on_restart(store, OWNER, "job-cut")
        assert rec["committed"] is False
        assert rec["can_rollback_publish"] is True
        assert rec["guard_phase"] == "publishing"
        with pytest.raises(APIError) as exc_prot:
            dam.assert_target_not_publish_guarded(store, OWNER, "acct-b", SUBDIR)
        assert exc_prot.value.code == "TARGET_PUBLISH_PROTECTED"
    finally:
        store.engine.dispose()


def test_t06_cutover_post_commit_crash_reconciles_and_verifies_all_state(tmp_path: Path):
    store, _repo, plan = _setup_cutover_fixture(tmp_path)
    try:
        class _PostCommitCrash(RuntimeError):
            pass

        def _hook(stage_name: str) -> None:
            if stage_name == "after_commit_before_cache_invalidation":
                raise _PostCommitCrash("crash after DB commit, before cache invalidation")

        with pytest.raises(_PostCommitCrash):
            dam.execute_cross_account_cutover(
                store,
                OWNER,
                job_id="job-cut",
                expected_version=3,
                lease_epoch=2,
                lease_token="tok-cut-secret",
                manifest_digest="manifest-digest-1",
                cutover_plan=plan,
                fault_hook=_hook,
            )

        # Restart reconciler sees cutover_committed_at, replays cache invalidation, forbids rollback!
        rec = dam.reconcile_cutover_status_on_restart(store, OWNER, "job-cut")
        assert rec["committed"] is True
        assert rec["can_rollback_publish"] is False
        assert rec["cache_invalidation_replayed"] is True
        assert rec["state"] == "validating"

        # Second cutover attempt is strictly rejected (no duplicate rebind!)
        with pytest.raises(APIError) as exc_dup:
            dam.execute_cross_account_cutover(
                store,
                OWNER,
                job_id="job-cut",
                expected_version=4,
                lease_epoch=2,
                lease_token="tok-cut-secret",
                manifest_digest="manifest-digest-1",
                cutover_plan=plan,
            )
        assert exc_dup.value.code == "CUTOVER_ALREADY_COMMITTED"

        # Verify ALL committed DB state!
        with store.Session() as session:
            # 1. A encryption config untouched, B encryption config enabled with policy_version=1
            a_cfg = drive_encryption_config.load_encryption_config(store, VaultScope(OWNER, "acct-a", SUBDIR))
            b_cfg = drive_encryption_config.load_encryption_config(store, VaultScope(OWNER, "acct-b", SUBDIR))
            assert a_cfg["enabled"] is True and a_cfg["policy_version"] == 2 and a_cfg["active_key_id"] == "key-a-1"
            assert b_cfg["enabled"] is True and b_cfg["policy_version"] == 1 and b_cfg["active_key_id"] == "key-b-1"

            # 2. Favorites, ImgBed, attribution migrated; retained-out-2 kept
            fav = session.get(SettingRow, native_outputs._favorites_key(OWNER))
            assert fav.data["ids"] == {"new-out-1": True, "retained-out-2": True}
            ib = session.get(SettingRow, native_outputs._imgbed_map_key(OWNER))
            assert "new-out-1" in ib.data["items"] and "old-out-1" not in ib.data["items"]
            attr = session.get(SettingRow, f"native-output-attribution:{OWNER}")
            assert attr.data["by_file_id"]["new-out-1"]["drive_account_id"] == "acct-b"

            # 3. Workflow prefs merged into B without clobbering B's existing workflow!
            b_prefs = session.get(SettingRow, native_workflow_prefs.prefs_settings_key(OWNER, "acct-b"))
            assert "comfy:b_existing.json" in b_prefs.data["items"]
            assert b_prefs.data["items"]["comfy:demo.json"]["cover_asset_id"] == "native:new-out-1"

            # 4. Workspace entry created under B
            ws = session.scalar(
                select(DriveWorkspaceEntryRow).where(
                    DriveWorkspaceEntryRow.owner_id == OWNER,
                    DriveWorkspaceEntryRow.account_id == "acct-b",
                    DriveWorkspaceEntryRow.relpath == "demo.json",
                )
            )
            assert ws is not None and ws.file_id == "new-wf-1"

            # 5. Selected offloaded row moved to B, unselected stayed on A
            assert session.get(NativeOffloadedOutputRow, "off-selected").account_id == "acct-b"
            assert session.get(NativeOffloadedOutputRow, "off-unselected").account_id == "acct-a"

            # 6. Model & dataset updated
            assert (session.get(ModelLibraryRow, "model-1").data or {})["drive_file_id"] == "new-model-f1"
            assert (session.get(TrainDatasetRow, "ds-1").data or {})["drive_account_id"] == "acct-b"
            assert (session.get(TrainDatasetItemRow, "ds-item-1").data or {})["drive_file_id"] == "new-ds-img-1"

            # 7. Delegations: A & D rebound to B, third account E -> C untouched!
            assert (session.get(GpuAccountRow, "acct-a").data or {})["drive_account_id"] == "acct-b"
            assert (session.get(GpuAccountRow, "acct-d").data or {})["drive_account_id"] == "acct-b"
            assert (session.get(GpuAccountRow, "acct-e").data or {})["drive_account_id"] == "acct-c"

            # 8. Default storage switched to B
            storage_ident = hashlib.sha256(f"model-storage:{OWNER}".encode()).hexdigest()
            assert (session.get(GpuFileRow, storage_ident).data or {})["account_id"] == "acct-b"

        # 9. Redirect chain compression (orig-0 -> new-out-1 preserving origin acct-x) & direct location resolution!
        t_orig = drive_outputs_governance.resolve_output_redirect_target(store, OWNER, "orig-0")
        assert t_orig["file_id"] == "new-out-1"
        assert t_orig["origin_account_id"] == "acct-x"
        assert t_orig["target_account_id"] == "acct-b"
        assert t_orig["hops"] == 1  # compressed directly to final target!

        t_old = drive_outputs_governance.resolve_output_redirect_target(store, OWNER, "old-out-1")
        assert t_old["file_id"] == "new-out-1"
        assert t_old["target_account_id"] == "acct-b"

        t_retained = drive_outputs_governance.resolve_output_redirect_target(store, OWNER, "retained-out-2")
        assert t_retained["file_id"] == "retained-out-2"
        assert t_retained["redirected"] is False
        assert t_retained["target_account_id"] == "acct-a"
    finally:
        store.engine.dispose()


def test_redirect_target_detects_cycles_and_location_conflicts(tmp_path: Path):
    store, _repo = _make_store_and_repo(tmp_path)
    try:
        now = datetime.now(timezone.utc)
        with store.Session.begin() as session:
            session.add(
                NativeOutputRedirectRow(
                    id="cyc-1", owner_id=OWNER, old_file_id="f-a", new_file_id="f-b",
                    state="active", data={}, version=0, created_at=now, updated_at=now,
                )
            )
            session.add(
                NativeOutputRedirectRow(
                    id="cyc-2", owner_id=OWNER, old_file_id="f-b", new_file_id="f-a",
                    state="active", data={}, version=0, created_at=now, updated_at=now,
                )
            )
            session.add(
                NativeOutputRedirectRow(
                    id="conf-1", owner_id=OWNER, old_file_id="f-x", new_file_id="f-y",
                    state="active", data={"target_account_id": "acct-b"}, version=0, created_at=now, updated_at=now,
                )
            )
            session.add(
                DriveOutputLocationRow(
                    id="loc-conf", owner_id=OWNER, file_id="f-y", account_id="acct-c",
                    subdir=SUBDIR, version=0, created_at=now, updated_at=now,
                )
            )

        with pytest.raises(APIError) as exc_cyc:
            drive_outputs_governance.resolve_output_redirect_target(store, OWNER, "f-a")
        assert exc_cyc.value.code == "REDIRECT_CYCLE_DETECTED"

        with pytest.raises(APIError) as exc_conf:
            drive_outputs_governance.resolve_output_redirect_target(store, OWNER, "f-x")
        assert exc_conf.value.code == "REDIRECT_LOCATION_CONFLICT"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# Phase 0 HTTP API & Feature Gate Contract
# ---------------------------------------------------------------------------


def test_phase0_http_routes_eligibility_and_phase_gating(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DRIVE_ACCOUNT_MIGRATION_STAGE", "phase0")
    store, repo = _make_store_and_repo(tmp_path)
    try:
        _create_account_with_drive(repo, "owner", "acct-a", "Source A")
        _create_account_with_drive(repo, "owner", "acct-b", "Target B")

        from app.common import current_user, get_store

        fastapi_app.dependency_overrides[get_store] = lambda: store
        fastapi_app.dependency_overrides[current_user] = lambda: {"id": "owner", "role": "admin"}
        try:
            client = TestClient(fastapi_app)
            r_elig = client.get("/api/drive/account-migration/eligibility")
            assert r_elig.status_code == 200
            assert "no-store" in r_elig.headers.get("cache-control", "")
            elig_data = r_elig.json()["data"]
            assert elig_data["capabilities"]["stage"] == "phase0"
            assert elig_data["capabilities"]["preview_enabled"] is True
            assert elig_data["capabilities"]["copy_enabled"] is False
            assert elig_data["capabilities"]["cutover_enabled"] is False
            assert elig_data["capabilities"]["source_trash_enabled"] is False
            assert len(elig_data["accounts"]) == 2

            # Direct calls to mutating endpoints MUST be blocked in Phase 0 (§8)
            for path in (
                "/api/drive/account-migration/jobs",
                "/api/drive/account-migration/jobs/j1/cutover",
                "/api/drive/account-migration/jobs/j1/cleanup",
                "/api/drive/account-migration/jobs/j1/cleanup-preview",
            ):
                resp = client.post(path, json={"preview_id": "p1", "confirmed": True})
                assert resp.status_code == 403
                assert resp.json()["code"] == "MIGRATION_PHASE_DISABLED"

            # Job serializer never leaks lease_token or upload_session_ref
            now = datetime.now(timezone.utc)
            with store.Session.begin() as session:
                session.add(
                    DriveAccountMigrationPreviewRow(
                        id="p-sec", owner_id="owner", kind="initial",
                        expires_at=now + timedelta(minutes=15), snapshot_digest="d",
                        created_at=now, updated_at=now,
                    )
                )
                session.add(
                    DriveAccountMigrationJobRow(
                        id="j-sec", owner_id="owner", preview_id="p-sec",
                        idempotency_key="ik-sec", request_hash="rh",
                        source_account_id="acct-a", target_account_id="acct-b", subdir=SUBDIR,
                        lease_token="TOP_SECRET_LEASE_TOKEN",
                        created_at=now, updated_at=now,
                    )
                )
            r_job = client.get("/api/drive/account-migration/jobs/j-sec")
            assert r_job.status_code == 200
            assert "TOP_SECRET_LEASE_TOKEN" not in r_job.text
            assert "lease_token" not in r_job.json()["data"]
        finally:
            fastapi_app.dependency_overrides.clear()
    finally:
        store.engine.dispose()
