"""R4a baseline contract tests for Drive cross-account migration copy, controls, and cleanup boundaries.

Uses ``MockDriveV3`` to exercise the public migration service and its staging and upload helpers.
1. Local staging security, leak reconciliation, streaming hashing, and disk budget checks.
2. Resumable upload chunking, offset persistence, zero-byte upload, session URI validation,
   409 target reconciliation, and 410 expired-session recovery.
3. Lifecycle control commands: pause, transport preview, resume, retry-failed, and cancel
   (state transitions, fencing, idempotency replay/conflict, optimistic version checks).
4. Strict authorization independence between pre-cutover ``target_staged`` residual cleanup
   and post-cutover ``source_trash`` recovery (no merged gate, no cross-preview replay).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import uuid
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from app.config import settings as app_settings
from app.db import (
    DriveAccountMigrationAttemptRow,
    DriveAccountMigrationGuardRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    Store,
    utcnow,
)
from app.errors import APIError
from app.gpu import drive_account_migration as dam
from app.gpu import drive_account_migration_copy as dam_copy
from app.gpu import drive_account_migration_staging as dam_staging
from app.gpu import drive_account_migration_upload as dam_upload
from app.gpu import drive_usage, native
from app.gpu.drive_vault import DriveVaultStore
from app.gpu.repository import Repository
from app.security import encrypt_secret
from sqlalchemy import select

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner-r4a"
SUBDIR = "native-comfy"
DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])


def _setup_env(
    tmp_path: Path,
    monkeypatch,
    *,
    stage: str = "phase4",
) -> tuple[Store, Repository, DriveVaultStore]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(app_settings, "data_dir", data_dir)
    monkeypatch.setattr(app_settings, "drive_vault_dir", None)
    monkeypatch.setenv("DRIVE_ACCOUNT_MIGRATION_STAGE", stage)
    monkeypatch.delenv("DRIVE_ACCOUNT_MIGRATION_ENABLE_SOURCE_CLEANUP", raising=False)
    drive_usage.invalidate_drive_usage_cache()

    store = Store(f"sqlite:///{tmp_path / 'mig_r4a.db'}")
    repo = Repository(store)
    vault = DriveVaultStore(data_dir=data_dir)
    return store, repo, vault


def _create_account(
    repo: Repository,
    account_id: str,
    alias: str,
    *,
    owner_id: str = OWNER,
) -> None:
    repo.create(
        "accounts",
        owner_id,
        {
            "account_id": account_id,
            "alias": alias,
            "enabled": True,
            "archived": False,
            "allow_allocation": True,
            "drive_account_id": None,
            "drive_auth_state": "healthy",
            "drive_connected": True,
        },
        record_id=account_id,
    )
    repo.create(
        "credentials",
        owner_id,
        {
            "provider": "google",
            "purpose": "drive",
            "account_id": account_id,
            "client_id": f"cid-{account_id}",
            "encrypted_client_secret": encrypt_secret("mock-client-secret"),
            "encrypted_refresh_token": encrypt_secret(f"rt-{account_id}"),
            "encrypted_access_token": encrypt_secret(f"at-{account_id}"),
            "expires_at": 4102444800,
            "scope": "https://www.googleapis.com/auth/drive.file",
            "auth_state": "healthy",
            "revoked": False,
        },
        record_id=f"cred-{account_id}",
    )


def _create_seeded_job(
    store: Store,
    repo: Repository,
    vault: DriveVaultStore,
    *,
    drive_a: MockDriveV3,
    drive_b: MockDriveV3,
    files: dict[str, bytes] | None = None,
    options: dict[str, Any] | None = None,
    phase_mode: str = "full",
    idem_key: str = "idem-create-r4a",
) -> tuple[dict[str, Any], dict[str, str]]:
    lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
    seeded = files or {
        "wf_a.json": b'{"workflow":"r4a-alpha"}',
        "wf_b.json": b'{"workflow":"r4a-beta"}',
    }
    file_ids: dict[str, str] = {}
    for name, payload in seeded.items():
        file_ids[name] = drive_a.put_file(name, lay_a["workflows"], payload, mime="application/json")

    prev = dam.preview_account_migration(
        repo,
        OWNER,
        source_account_id="acct-a",
        target_account_id="acct-b",
        options=options or {"encryption_mode": "preserve"},
        source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
        target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        vault=vault,
    )
    assert prev["can_proceed"] is True, f"unexpected blockers: {prev.get('blockers')}"

    job = dam.consume_preview_and_create_job(
        store,
        OWNER,
        preview_id=prev["preview_id"],
        idempotency_key=idem_key,
        request_payload={"confirmed": True},
        phase_mode=phase_mode,
        vault=vault,
    )
    return job, file_ids


# ---------------------------------------------------------------------------
# 1. Local staging security, leak reconciliation, hashing & disk budget
# ---------------------------------------------------------------------------


def test_r4a_staging_security_reconciliation_hashing_and_disk_budget(tmp_path: Path, monkeypatch):
    _setup_env(tmp_path, monkeypatch)

    # Valid staging dir creation with 0o700 permissions
    idir = dam_staging._prepare_item_staging_dir("job-r4a-01", "item-r4a-01")
    assert idir.is_dir()
    if os.name != "nt":
        assert (os.stat(idir).st_mode & 0o777) == 0o700

    # Path traversal rejected
    with pytest.raises(dam_staging._ItemTransferFailure) as exc_bad:
        dam_staging._prepare_item_staging_dir("../escape", "item-1")
    assert exc_bad.value.code == "STAGING_PATH_INVALID"

    # Symlink rejection on item staging directory
    symlink_target = tmp_path / "outside_dir"
    symlink_target.mkdir()
    job_dir = idir.parent
    evil_item = job_dir / "item-symlink"
    evil_item.symlink_to(symlink_target)
    with pytest.raises(dam_staging._ItemTransferFailure) as exc_sym:
        dam_staging._prepare_item_staging_dir("job-r4a-01", "item-symlink")
    assert exc_sym.value.code == "STAGING_SYMLINK_REJECTED"
    evil_item.unlink()

    # Streaming file hash matches hashlib and rejects symlinks
    payload = b"stream-hash-payload-" * 4096
    data_file = idir / "staged.bin"
    data_file.write_bytes(payload)
    sz, sha_hex, md5_hex = dam_staging._hash_regular_file_streaming(data_file)
    assert sz == len(payload)
    assert sha_hex == hashlib.sha256(payload).hexdigest()
    assert md5_hex == hashlib.md5(payload).hexdigest()

    link_file = idir / "link.bin"
    link_file.symlink_to(data_file)
    with pytest.raises(OSError):
        dam_staging._hash_regular_file_streaming(link_file)
    link_file.unlink()

    # Usage measurement, runtime metrics sampling, and snap-leak reconciliation
    snap_leak = idir / "source.snap"
    snap_leak.write_bytes(b"leaked-snapshot")
    used_bytes, used_files = dam_staging._measure_job_staging_usage("job-r4a-01")
    assert used_files == 2
    assert used_bytes == len(payload) + len(b"leaked-snapshot")

    metrics = dam_staging._RuntimeMetrics.from_progress({"download_bytes": 100, "retry_count": 1})
    metrics.sample_memory_and_staging("job-r4a-01")
    patch = metrics.to_progress_patch()
    assert patch["download_bytes"] == 100
    assert patch["retry_count"] == 1
    assert patch["peak_staging_bytes"] >= used_bytes

    rec_keep = dam_staging._reconcile_job_local_staging("job-r4a-01", expect_empty=False)
    assert rec_keep["snap_leaks_detected"] is True
    assert not snap_leak.exists()
    assert rec_keep["remaining_files"] == 1
    assert rec_keep["remaining_bytes"] == len(payload)

    rec_empty = dam_staging._reconcile_job_local_staging("job-r4a-01", expect_empty=True)
    assert rec_empty["reconciled"] is True
    assert rec_empty["remaining_files"] == 0
    assert rec_empty["remaining_bytes"] == 0

    # Disk budget exact threshold check (free == required + margin passes; 1 byte short fails)
    margin = 1024
    ok_exact, free_exact = dam_staging._check_local_disk_budget(
        required_bytes=4096,
        safety_margin_bytes=margin,
        disk_usage_fn=lambda _p: DiskUsage(10_000, 4_880, 5120),
    )
    assert ok_exact is True
    assert free_exact == 5120

    ok_short, free_short = dam_staging._check_local_disk_budget(
        required_bytes=4096,
        safety_margin_bytes=margin,
        disk_usage_fn=lambda _p: DiskUsage(10_000, 4_881, 5119),
    )
    assert ok_short is False
    assert free_short == 5119


# ---------------------------------------------------------------------------
# 2. Resumable upload, zero-byte upload, URI check, 409 & 410 reconciliation
# ---------------------------------------------------------------------------


def test_r4a_resumable_upload_chunk_resume_zero_byte_uri_409_and_410(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-B", user_email="b@example.com")
        dst_storage = drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b")

        # Validate session URI trust boundary and Range header parsing
        assert dam_upload._parse_range_confirmed_offset("bytes=0-262143") == 262144
        assert dam_upload._parse_range_confirmed_offset("bytes=10-20") == 0
        assert dam_upload._parse_range_confirmed_offset(None) == 0

        with pytest.raises(dam_staging._ItemTransferFailure) as exc_uri:
            dam_upload._validate_resumable_session_uri(dst_storage, "https://evil.example.com/upload/session")
        assert exc_uri.value.code == "INVALID_UPLOAD_SESSION"
        with pytest.raises(dam_staging._ItemTransferFailure) as exc_http:
            dam_upload._validate_resumable_session_uri(dst_storage, "http://www.googleapis.com/upload/session")
        assert exc_http.value.code == "INVALID_UPLOAD_SESSION"

        # Create a real job + lease context to exercise _resumable_upload_attempt directly
        job, _ = _create_seeded_job(
            store, repo, vault, drive_a=drive_a, drive_b=drive_b, idem_key="idem-r4a-up"
        )
        job_id = job["id"]
        lease = dam.acquire_job_lease(store, OWNER, job_id, ttl_seconds=120)
        with store.Session.begin() as s:
            j_up = s.get(DriveAccountMigrationJobRow, job_id)
            assert j_up is not None
            j_up.state = "running"
        ws_lock = native.acquire_workspace_write_lock(
            repo, OWNER, reason=f"drive_account_migration:{job_id}", ttl_seconds=120.0
        )
        try:
            lease_ctx = dam_upload._AccountMigrationLeaseContext(
                repo,
                OWNER,
                job_id,
                lease_epoch=lease["lease_epoch"],
                lease_token=lease["lease_token"],
                workspace_lock_id=ws_lock,
            )
            assert lease_ctx.lease_ttl_seconds == 120
            assert lease_ctx.workspace_lock_ttl_seconds == 120.0
            stg_folder = drive_b.ensure_path(["stg-r4a"], root="root")
            with store.Session() as s:
                first_item = s.scalar(
                    select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)
                )
                assert first_item is not None
                item_id = first_item.id

            # Case A: Multi-chunk upload (600 KiB @ 256 KiB chunks) interrupted after chunk 1, then resumed!
            payload = os.urandom(600 * 1024)
            digest = hashlib.sha256(payload).hexdigest()
            staged_path = tmp_path / "multi_chunk.bin"
            staged_path.write_bytes(payload)
            pregen_id = dam_upload._generate_single_file_id(dst_storage)
            att_id = f"att-{uuid.uuid4().hex[:12]}"
            now = utcnow()
            with store.Session.begin() as s:
                s.add(
                    DriveAccountMigrationAttemptRow(
                        id=att_id,
                        item_id=item_id,
                        job_id=job_id,
                        owner_id=OWNER,
                        attempt=1,
                        lease_epoch=lease["lease_epoch"],
                        state="active",
                        new_file_id=pregen_id,
                        target_size=len(payload),
                        target_digest=digest,
                        confirmed_offset=0,
                        staged_path=str(staged_path),
                        meta_json={"staged_remote_name": "multi.bin"},
                        created_at=now,
                        updated_at=now,
                    )
                )

            class _StopMidUpload(RuntimeError):
                pass

            offsets_seen: list[int] = []

            def _stop_after_chunk1(ev: str, off: int) -> None:
                if ev == "after_chunk_308":
                    offsets_seen.append(off)
                    if len(offsets_seen) == 1:
                        raise _StopMidUpload("interrupt after first 256 KiB")

            metrics = dam_staging._RuntimeMetrics()
            with pytest.raises(_StopMidUpload):
                dam_upload._resumable_upload_attempt(
                    store,
                    dst_storage,
                    attempt_id=att_id,
                    new_file_id=pregen_id,
                    staged_path=staged_path,
                    target_size=len(payload),
                    target_digest=digest,
                    staged_parent_id=stg_folder,
                    staged_remote_name="multi.bin",
                    target_mime="application/octet-stream",
                    app_properties={"cgs_test": "1"},
                    expected_permission_id="perm-B",
                    lease_ctx=lease_ctx,
                    metrics=metrics,
                    chunk_bytes=256 * 1024,
                    upload_hook=_stop_after_chunk1,
                )

            with store.Session() as s:
                att_mid = s.get(DriveAccountMigrationAttemptRow, att_id)
                assert att_mid is not None
                assert att_mid.confirmed_offset == 256 * 1024
                assert att_mid.upload_session_ref and "https://" not in att_mid.upload_session_ref

            # Resume from server-confirmed 256 KiB offset and finalize
            final_meta = dam_upload._resumable_upload_attempt(
                store,
                dst_storage,
                attempt_id=att_id,
                new_file_id=pregen_id,
                staged_path=staged_path,
                target_size=len(payload),
                target_digest=digest,
                staged_parent_id=stg_folder,
                staged_remote_name="multi.bin",
                target_mime="application/octet-stream",
                app_properties={"cgs_test": "1"},
                expected_permission_id="perm-B",
                lease_ctx=lease_ctx,
                metrics=metrics,
                chunk_bytes=256 * 1024,
            )
            assert final_meta["id"] == pregen_id
            assert drive_b.get_bytes(pregen_id) == payload

            # Case B: Zero-byte file resumable upload succeeds cleanly
            zero_path = tmp_path / "empty.bin"
            zero_path.write_bytes(b"")
            zero_digest = hashlib.sha256(b"").hexdigest()
            zero_fid = dam_upload._generate_single_file_id(dst_storage)
            att_zero_id = f"att-{uuid.uuid4().hex[:12]}"
            with store.Session.begin() as s:
                s.add(
                    DriveAccountMigrationAttemptRow(
                        id=att_zero_id,
                        item_id=item_id,
                        job_id=job_id,
                        owner_id=OWNER,
                        attempt=2,
                        lease_epoch=lease["lease_epoch"],
                        state="active",
                        new_file_id=zero_fid,
                        target_size=0,
                        target_digest=zero_digest,
                        confirmed_offset=0,
                        staged_path=str(zero_path),
                        meta_json={"staged_remote_name": "empty.bin"},
                        created_at=now,
                        updated_at=now,
                    )
                )
            zero_meta = dam_upload._resumable_upload_attempt(
                store,
                dst_storage,
                attempt_id=att_zero_id,
                new_file_id=zero_fid,
                staged_path=zero_path,
                target_size=0,
                target_digest=zero_digest,
                staged_parent_id=stg_folder,
                staged_remote_name="empty.bin",
                target_mime="application/octet-stream",
                app_properties=None,
                expected_permission_id="perm-B",
                lease_ctx=lease_ctx,
                metrics=metrics,
            )
            assert zero_meta["id"] == zero_fid
            assert drive_b.get_bytes(zero_fid) == b""

            # Case C: 409 Conflict reconciles identical target by pregen ID; mismatched content fails closed!
            att_409_ok = f"att-{uuid.uuid4().hex[:12]}"
            with store.Session.begin() as s:
                s.add(
                    DriveAccountMigrationAttemptRow(
                        id=att_409_ok,
                        item_id=item_id,
                        job_id=job_id,
                        owner_id=OWNER,
                        attempt=3,
                        lease_epoch=lease["lease_epoch"],
                        state="active",
                        new_file_id=pregen_id,
                        target_size=len(payload),
                        target_digest=digest,
                        confirmed_offset=0,
                        staged_path=str(staged_path),
                        meta_json={"staged_remote_name": "multi.bin"},
                        created_at=now,
                        updated_at=now,
                    )
                )
            rec_409 = dam_upload._resumable_upload_attempt(
                store,
                dst_storage,
                attempt_id=att_409_ok,
                new_file_id=pregen_id,
                staged_path=staged_path,
                target_size=len(payload),
                target_digest=digest,
                staged_parent_id=stg_folder,
                staged_remote_name="multi.bin",
                target_mime="application/octet-stream",
                app_properties=None,
                expected_permission_id="perm-B",
                lease_ctx=lease_ctx,
                metrics=metrics,
            )
            assert rec_409["id"] == pregen_id

            with pytest.raises(dam_staging._ItemTransferFailure) as exc_409_bad:
                dam_upload._resumable_upload_attempt(
                    store,
                    dst_storage,
                    attempt_id=att_409_ok,
                    new_file_id=pregen_id,
                    staged_path=staged_path,
                    target_size=len(payload),
                    target_digest="0" * 64,
                    staged_parent_id=stg_folder,
                    staged_remote_name="wrong-name.bin",
                    target_mime="application/octet-stream",
                    app_properties=None,
                    expected_permission_id="perm-B",
                    lease_ctx=lease_ctx,
                    metrics=metrics,
                )
            assert exc_409_bad.value.code == "TARGET_ID_CONFLICT"

            # Case D: Expired session (410 Gone) clears upload_session_ref & re-initiates cleanly
            fresh_payload = b"fresh-410-recovery-" * 1024
            fresh_digest = hashlib.sha256(fresh_payload).hexdigest()
            fresh_path = tmp_path / "fresh_410.bin"
            fresh_path.write_bytes(fresh_payload)
            fresh_fid = dam_upload._generate_single_file_id(dst_storage)
            att_410 = f"att-{uuid.uuid4().hex[:12]}"
            expired_uri = f"{dst_storage.upload_url}/files?uploadType=resumable&upload_id=expired-r4a"
            with store.Session.begin() as s:
                s.add(
                    DriveAccountMigrationAttemptRow(
                        id=att_410,
                        item_id=item_id,
                        job_id=job_id,
                        owner_id=OWNER,
                        attempt=4,
                        lease_epoch=lease["lease_epoch"],
                        state="active",
                        new_file_id=fresh_fid,
                        target_size=len(fresh_payload),
                        target_digest=fresh_digest,
                        confirmed_offset=4096,
                        upload_session_ref=encrypt_secret(expired_uri),
                        staged_path=str(fresh_path),
                        meta_json={"staged_remote_name": "fresh_410.bin"},
                        created_at=now,
                        updated_at=now,
                    )
                )
            meta_410 = dam_upload._resumable_upload_attempt(
                store,
                dst_storage,
                attempt_id=att_410,
                new_file_id=fresh_fid,
                staged_path=fresh_path,
                target_size=len(fresh_payload),
                target_digest=fresh_digest,
                staged_parent_id=stg_folder,
                staged_remote_name="fresh_410.bin",
                target_mime="application/octet-stream",
                app_properties=None,
                expected_permission_id="perm-B",
                lease_ctx=lease_ctx,
                metrics=metrics,
            )
            assert meta_410["id"] == fresh_fid
            assert drive_b.get_bytes(fresh_fid) == fresh_payload
        finally:
            native.release_workspace_write_lock(repo, OWNER, ws_lock)
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 3. Lifecycle controls: pause, transport preview, resume, retry-failed, cancel
# ---------------------------------------------------------------------------


def test_r4a_lifecycle_controls_pause_transport_resume_retry_and_cancel(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, stage="phase4")
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-B", user_email="b@example.com")

        job, _ = _create_seeded_job(
            store, repo, vault, drive_a=drive_a, drive_b=drive_b, idem_key="idem-ctrl-create"
        )
        job_id = job["id"]
        v0 = job["version"]

        # Simulate an in_progress item before pausing
        with store.Session.begin() as s:
            first_it = s.scalar(
                select(DriveAccountMigrationItemRow)
                .where(DriveAccountMigrationItemRow.job_id == job_id)
                .order_by(DriveAccountMigrationItemRow.id.asc())
            )
            assert first_it is not None
            first_it.state = "in_progress"
            jrow = s.get(DriveAccountMigrationJobRow, job_id)
            jrow.state = "running"
            jrow.lease_token = "live-token"
            jrow.lease_until = datetime.now(timezone.utc) + timedelta(seconds=60)

        # Pause rejects stale expected_version and missing idempotency key
        with pytest.raises(APIError) as exc_ver:
            dam.pause_migration_job(store, OWNER, job_id, idempotency_key="idem-pause-badver", expected_version=v0 + 99)
        assert exc_ver.value.code == "VERSION_CONFLICT"

        with pytest.raises(APIError) as exc_idem:
            dam.pause_migration_job(store, OWNER, job_id, idempotency_key="   ", expected_version=v0)
        assert exc_idem.value.code == "IDEMPOTENCY_KEY_REQUIRED"

        # Pause succeeds: bumps lease_epoch, clears lease, resets in_progress -> pending, updates guard
        paused = dam.pause_migration_job(store, OWNER, job_id, idempotency_key="idem-pause-1", expected_version=v0)
        assert paused["state"] == "paused"
        assert paused["replayed"] is False
        assert paused["version"] == v0 + 1

        paused_replay = dam.pause_migration_job(store, OWNER, job_id, idempotency_key="idem-pause-1", expected_version=v0)
        assert paused_replay["replayed"] is True
        assert paused_replay["state"] == "paused"

        with pytest.raises(APIError) as exc_conflict:
            dam.pause_migration_job(store, OWNER, job_id, idempotency_key="idem-pause-1", expected_version=v0 + 1)
        assert exc_conflict.value.code == "IDEMPOTENCY_CONFLICT"

        with store.Session() as s:
            jrow = s.get(DriveAccountMigrationJobRow, job_id)
            guard = s.get(DriveAccountMigrationGuardRow, OWNER)
            items = list(s.scalars(select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)).all())
            assert jrow.lease_token is None and jrow.lease_until is None
            assert guard is not None and guard.guard_phase == "paused"
            assert all(it.state == "pending" for it in items)

        # Transport preview rejects scope expansion and encryption_mode mutation
        with pytest.raises(APIError) as exc_scope:
            dam.preview_migration_transport(
                repo,
                OWNER,
                job_id,
                transport="local",
                raw_payload={"transport": "local", "include_scope": {"native_outputs": True}},
            )
        assert exc_scope.value.code == "SCOPE_EXPANSION_FORBIDDEN"

        with pytest.raises(APIError) as exc_enc:
            dam.preview_migration_transport(
                repo,
                OWNER,
                job_id,
                transport="local",
                raw_payload={"transport": "local", "encryption_mode": "reencrypt_all"},
            )
        assert exc_enc.value.code == "ENCRYPTION_MODE_IMMUTABLE"

        # Transport preview detects insufficient VPS disk budget
        tprev_low = dam.preview_migration_transport(
            repo,
            OWNER,
            job_id,
            transport="local",
            disk_usage_fn=lambda _p: DiskUsage(10_000, 9_999, 1),
            disk_safety_margin_bytes=1024,
        )
        assert tprev_low["can_proceed"] is False
        assert any(b["code"] == "INSUFFICIENT_STAGING_DISK" for b in tprev_low["blockers"])

        # Valid local transport preview -> resume consumes preview and re-activates guard
        preview_at = utcnow()
        tprev_ok = dam.preview_migration_transport(
            repo,
            OWNER,
            job_id,
            transport="local",
            small_file_local_threshold_mb=8,
            disk_usage_fn=lambda _p: DiskUsage(10**10, 0, 10**10),
            now=preview_at,
        )
        assert tprev_ok["expires_at"] == (preview_at + timedelta(seconds=900)).isoformat()
        assert tprev_ok["can_proceed"] is True
        assert tprev_ok["preview_id"]

        resumed = dam.resume_migration_job(
            repo,
            OWNER,
            job_id,
            idempotency_key="idem-resume-1",
            expected_version=paused["version"],
            transport_preview_id=tprev_ok["preview_id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
            disk_usage_fn=lambda _p: DiskUsage(10**10, 0, 10**10),
        )
        assert resumed["state"] == "queued"
        assert resumed["replayed"] is False
        assert resumed["options"]["small_file_local_threshold_mb"] == 8

        resumed_replay = dam.resume_migration_job(
            repo,
            OWNER,
            job_id,
            idempotency_key="idem-resume-1",
            expected_version=paused["version"],
            transport_preview_id=tprev_ok["preview_id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
            disk_usage_fn=lambda _p: DiskUsage(10**10, 0, 10**10),
        )
        assert resumed_replay["replayed"] is True

        with store.Session() as s:
            guard_active = s.get(DriveAccountMigrationGuardRow, OWNER)
            assert guard_active is not None and guard_active.guard_phase == "active"

        # Retry-failed: pause first, verify NO_FAILED_ITEMS rejection, then mark one item failed & retry!
        paused2 = dam.pause_migration_job(
            store, OWNER, job_id, idempotency_key="idem-pause-2", expected_version=resumed["version"]
        )
        with pytest.raises(APIError) as exc_nofail:
            dam.retry_failed_migration_items(
                repo, OWNER, job_id, idempotency_key="idem-retry-none", expected_version=paused2["version"]
            )
        assert exc_nofail.value.code == "NO_FAILED_ITEMS"

        with store.Session.begin() as s:
            it_fail = s.scalar(
                select(DriveAccountMigrationItemRow)
                .where(DriveAccountMigrationItemRow.job_id == job_id)
                .order_by(DriveAccountMigrationItemRow.id.asc())
            )
            it_fail.state = "failed"
            it_fail.error_code = "DOWNLOAD_TRANSPORT_ERROR"
            it_fail.meta_json = {**(it_fail.meta_json or {}), "error_message": "transient"}
            jrow = s.get(DriveAccountMigrationJobRow, job_id)
            jrow.state = "failed"

        retried = dam.retry_failed_migration_items(
            repo, OWNER, job_id, idempotency_key="idem-retry-1", expected_version=paused2["version"]
        )
        assert retried["state"] == "queued"
        assert retried["replayed"] is False
        with store.Session() as s:
            items_after_retry = list(
                s.scalars(select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)).all()
            )
            assert all(it.state == "pending" and it.error_code is None for it in items_after_retry)
            assert all("error_message" not in (it.meta_json or {}) for it in items_after_retry)

        retried_replay = dam.retry_failed_migration_items(
            repo, OWNER, job_id, idempotency_key="idem-retry-1", expected_version=paused2["version"]
        )
        assert retried_replay["replayed"] is True

        # Cancel: cancels active upload session via DELETE, cleans local staging, releases guard, keeps source untouched!
        stg_dir = dam_staging._prepare_item_staging_dir(job_id, "item-cancel-check")
        (stg_dir / "temp.bin").write_bytes(b"cleanup-on-cancel")

        dst_storage = drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b")
        sess_init = dst_storage._request(
            "POST",
            f"{dst_storage.upload_url}/files",
            params={"uploadType": "resumable"},
            json_body={"id": "cancel-fid-1", "name": "cancel.bin", "parents": ["root"]},
            headers={"X-Upload-Content-Type": "application/octet-stream", "X-Upload-Content-Length": "10"},
            retryable=False,
        )
        assert sess_init.status_code == 200
        sess_uri = sess_init.headers["Location"]
        with store.Session.begin() as s:
            first_it = s.scalar(select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id))
            s.add(
                DriveAccountMigrationAttemptRow(
                    id=f"att-cancel-{uuid.uuid4().hex[:8]}",
                    item_id=first_it.id,
                    job_id=job_id,
                    owner_id=OWNER,
                    attempt=1,
                    lease_epoch=1,
                    state="active",
                    new_file_id="cancel-fid-1",
                    target_size=10,
                    target_digest="a" * 64,
                    confirmed_offset=0,
                    upload_session_ref=encrypt_secret(sess_uri),
                    staged_path=str(stg_dir / "temp.bin"),
                    meta_json={},
                    created_at=utcnow(),
                    updated_at=utcnow(),
                )
            )

        cancelled = dam.cancel_migration_job(
            repo,
            OWNER,
            job_id,
            idempotency_key="idem-cancel-1",
            expected_version=retried["version"],
            target_storage=dst_storage,
        )
        assert cancelled["state"] == "cancelled"
        assert cancelled["replayed"] is False
        assert cancelled["finalization"]["target_staged_retained_by_default"] is True
        assert cancelled["finalization"]["source_untouched"] is True

        cancelled_replay = dam.cancel_migration_job(
            repo,
            OWNER,
            job_id,
            idempotency_key="idem-cancel-1",
            expected_version=retried["version"],
            target_storage=dst_storage,
        )
        assert cancelled_replay["replayed"] is True

        # Local staging reconciled empty, guard released, upload session DELETE called
        assert dam_staging._measure_job_staging_usage(job_id) == (0, 0)
        with store.Session() as s:
            assert s.get(DriveAccountMigrationGuardRow, OWNER) is None
        assert any(r["method"] == "DELETE" for r in drive_b.request_log)
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 4. Independent authorization boundaries: pre-cutover target_staged vs post-cutover source_trash
# ---------------------------------------------------------------------------


def test_r4a_cleanup_authorization_boundaries_remain_strictly_independent(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, stage="phase1a")
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-B", user_email="b@example.com")

        # Pre-cutover copy_only job under phase1a (copy_enabled=True, source_trash_enabled=False)
        job, _ = _create_seeded_job(
            store,
            repo,
            vault,
            drive_a=drive_a,
            drive_b=drive_b,
            phase_mode="copy_only",
            idem_key="idem-auth-p1a",
        )
        job_id = job["id"]
        res = dam.run_account_migration_job(
            repo,
            job_id,
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert res["state"] == "copy_verified"

        # 4a. Under phase1a, target_staged preview works while source_trash is strictly 403 disabled!
        preview_at = utcnow()
        tprev = dam.preview_migration_cleanup(
            repo,
            OWNER,
            job_id,
            action="target_staged",
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            now=preview_at,
        )
        assert tprev["expires_at"] == (preview_at + timedelta(seconds=900)).isoformat()
        assert tprev["action"] == "target_staged"
        assert tprev["eligible_count"] == 2

        with pytest.raises(APIError) as exc_src_dis:
            dam.preview_migration_cleanup(
                repo,
                OWNER,
                job_id,
                action="source_trash",
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            )
        assert exc_src_dis.value.code == "MIGRATION_PHASE_DISABLED"
        assert exc_src_dis.value.status == 403

        # 4b. Even when stage=phase4 & source cleanup toggle enabled, uncommitted job STILL blocks source_trash!
        monkeypatch.setenv("DRIVE_ACCOUNT_MIGRATION_STAGE", "phase4")
        monkeypatch.setenv("DRIVE_ACCOUNT_MIGRATION_ENABLE_SOURCE_CLEANUP", "1")
        with pytest.raises(APIError) as exc_uncommitted:
            dam.preview_migration_cleanup(
                repo,
                OWNER,
                job_id,
                action="source_trash",
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            )
        assert exc_uncommitted.value.code == "INVALID_JOB_STATE"

        # 4c. Cross-action preview misuse: passing a target_staged preview_id to source_trash MUST fail!
        with pytest.raises(APIError) as exc_cross:
            dam.execute_migration_cleanup(
                repo,
                OWNER,
                job_id,
                action="source_trash",
                preview_id=tprev["preview_id"],
                confirmed=True,
                idempotency_key="idem-cross-preview",
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            )
        assert exc_cross.value.code in {"PREVIEW_KIND_MISMATCH", "INVALID_JOB_STATE"}

        # 4d. Executing target_staged requires confirmed=True and ONLY trashes Target B (zero DELETE, zero A writes)
        with pytest.raises(APIError) as exc_unconf:
            dam.execute_migration_cleanup(
                repo,
                OWNER,
                job_id,
                action="target_staged",
                preview_id=tprev["preview_id"],
                confirmed=False,
                idempotency_key="idem-tclean-unconf",
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            )
        assert exc_unconf.value.code == "CONFIRMATION_REQUIRED"

        tclean = dam.execute_migration_cleanup(
            repo,
            OWNER,
            job_id,
            action="target_staged",
            preview_id=tprev["preview_id"],
            confirmed=True,
            idempotency_key="idem-tclean-ok",
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )
        assert tclean["trashed_count"] == 2
        assert tclean["source_untouched"] is True
        assert len(drive_b.deleted_calls) == 0
        assert all(r["method"] == "GET" for r in drive_a.request_log)

        # 4e. Once cutover_committed_at is set (post-cutover job), target_staged & cancel are BOTH strictly rejected!
        with store.Session.begin() as s:
            jrow = s.get(DriveAccountMigrationJobRow, job_id)
            jrow.cutover_committed_at = utcnow()
            jrow.state = "awaiting_cleanup"
            jrow.validation_json = {"passed": False}
            jrow.finalization_json = {**(jrow.finalization_json or {}), "source_disposition_effective": "keep"}

        with pytest.raises(APIError) as exc_post_target:
            dam.preview_migration_cleanup(
                repo,
                OWNER,
                job_id,
                action="target_staged",
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            )
        assert exc_post_target.value.code == "INVALID_JOB_STATE"

        with pytest.raises(APIError) as exc_post_cancel:
            dam.cancel_migration_job(repo, OWNER, job_id, idempotency_key="idem-cancel-post")
        assert exc_post_cancel.value.code == "CUTOVER_ALREADY_COMMITTED"

        # Post-cutover source_trash STILL independently enforces validation_json.passed & accepted_at!
        with pytest.raises(APIError) as exc_not_val:
            dam.preview_migration_cleanup(
                repo,
                OWNER,
                job_id,
                action="source_trash",
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            )
        assert exc_not_val.value.code == "VALIDATION_NOT_PASSED"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 5. Standalone module parity & subprocess import isolation guards (R4a)
# ---------------------------------------------------------------------------


def test_r4a_single_source_of_truth_symbol_identity():
    from app.gpu import drive_account_migration_cleanup as dam_cleanup
    from app.gpu import drive_account_migration_controls as dam_controls
    from app.gpu import drive_account_migration_target_cleanup as dam_tclean

    assert dam.prepare_job_keys is dam_copy.prepare_job_keys
    assert dam.run_account_migration_job is dam_copy.run_account_migration_job

    # Staging & signals parity
    for sym in (
        "DEFAULT_VPS_STAGING_SAFETY_MARGIN_BYTES",
        "_PauseAccountJobSignal",
        "_ItemDriftConflict",
        "_ItemTransferFailure",
        "_RuntimeMetrics",
        "_prepare_item_staging_dir",
        "_cleanup_item_staging",
        "_reconcile_job_local_staging",
        "_check_local_disk_budget",
        "_hash_regular_file_streaming",
    ):
        assert getattr(dam_copy, sym) is getattr(dam_staging, sym), f"staging parity mismatch: {sym}"

    # Upload, lease fencing & drift verification parity
    for sym in (
        "DEFAULT_UPLOAD_CHUNK_BYTES",
        "DEFAULT_WORKSPACE_LOCK_TTL_SECONDS",
        "_AccountMigrationLeaseContext",
        "_fetch_file_meta",
        "_generate_single_file_id",
        "_stream_download_to_path",
        "_stream_readback_hash",
        "_validate_resumable_session_uri",
        "_parse_range_confirmed_offset",
        "_cancel_resumable_session_best_effort",
        "_create_verified_target_folder",
        "_verify_source_item_unchanged",
        "verify_job_scope_and_verified_targets",
        "_reconcile_remote_target_by_id",
        "_resumable_upload_attempt",
    ):
        assert getattr(dam_copy, sym) is getattr(dam_upload, sym), f"upload parity mismatch: {sym}"
    assert dam.verify_job_scope_and_verified_targets is dam_upload.verify_job_scope_and_verified_targets

    # Controls parity
    for sym in (
        "pause_migration_job",
        "preview_migration_transport",
        "resume_migration_job",
        "retry_failed_migration_items",
        "cancel_migration_job",
    ):
        assert getattr(dam, sym) is getattr(dam_controls, sym), f"facade controls mismatch: {sym}"

    # Target staged cleanup vs post-cutover source trash parity & separation
    for sym in (
        "preview_target_staged_cleanup",
        "execute_target_staged_cleanup",
        "preview_migration_cleanup",
        "execute_migration_cleanup",
    ):
        assert getattr(dam, sym) is getattr(dam_tclean, sym), f"facade cleanup mismatch: {sym}"

    assert dam_tclean.preview_target_staged_cleanup is not dam_cleanup.preview_source_trash_cleanup
    assert dam_tclean.execute_target_staged_cleanup is not dam_cleanup.execute_source_trash_cleanup


@pytest.mark.parametrize(
    ("module_name", "forbidden_loaded"),
    [
        (
            "app.gpu.drive_account_migration_rules",
            (
                "app.gpu.drive_account_migration", "app.gpu.drive_account_migration_copy",
                "app.gpu.drive", "app.gpu.drive_crypto", "app.gpu.drive_encryption_config",
                "app.db", "sqlalchemy", "httpx", "cryptography", "fastapi",
            ),
        ),
        (
            "app.gpu.drive_account_migration_copy",
            ("app.gpu.drive_account_migration", "app.gpu.drive_account_migration_cutover"),
        ),
        (
            "app.gpu.drive_account_migration_cutover",
            ("app.gpu.drive_account_migration", "app.gpu.drive_account_migration_copy"),
        ),
        (
            "app.gpu.drive_account_migration_extended",
            ("app.gpu.drive_account_migration", "app.gpu.drive_account_migration_copy"),
        ),
        (
            "app.gpu.drive_account_migration_staging",
            (
                "app.gpu.drive_account_migration",
                "app.gpu.drive_account_migration_copy",
                "app.gpu.drive_account_migration_upload",
                "app.gpu.drive_account_migration_controls",
                "app.gpu.drive_account_migration_target_cleanup",
                "app.gpu.drive_account_migration_cleanup",
                "app.gpu.drive",
                "app.gpu.native",
                "httpx",
                "fastapi",
                "starlette",
                "PIL",
            ),
        ),
        (
            "app.gpu.drive_account_migration_upload",
            (
                "app.gpu.drive_account_migration",
                "app.gpu.drive_account_migration_copy",
                "app.gpu.drive_account_migration_controls",
                "app.gpu.drive_account_migration_target_cleanup",
                "app.gpu.drive_account_migration_cleanup",
                "app.gpu.native",
                "fastapi",
                "starlette",
                "PIL",
            ),
        ),
        (
            "app.gpu.drive_account_migration_controls",
            (
                "app.gpu.drive_account_migration",
                "app.gpu.drive_account_migration_copy",
                "app.gpu.drive_account_migration_target_cleanup",
                "app.gpu.drive_account_migration_cleanup",
                "app.gpu.native",
                "fastapi",
                "starlette",
                "PIL",
            ),
        ),
        (
            "app.gpu.drive_account_migration_target_cleanup",
            (
                "app.gpu.drive_account_migration",
                "app.gpu.drive_account_migration_copy",
                "app.gpu.drive_account_migration_cleanup",
                "app.gpu.native",
                "fastapi",
                "starlette",
                "PIL",
            ),
        ),
        (
            "app.gpu.drive_account_migration_cleanup",
            (
                "app.gpu.drive_account_migration",
                "app.gpu.drive_account_migration_copy",
                "app.gpu.drive_account_migration_target_cleanup",
                "PIL",
            ),
        ),
    ],
)
def test_r4a_standalone_subprocess_import_isolation_and_zero_cycles(
    module_name: str,
    forbidden_loaded: tuple[str, ...],
):
    api_dir = Path(__file__).resolve().parents[2] / "api"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(api_dir)
    code = (
        "import importlib, json, sys\n"
        f"importlib.import_module({module_name!r})\n"
        f"loaded = {{m: (m in sys.modules) for m in {list(forbidden_loaded)!r}}}\n"
        "print(json.dumps(loaded))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    leaked = [m for m, present in loaded.items() if present]
    assert leaked == [], f"{module_name} unexpectedly imported: {leaked}"


def test_migration_nonnegative_integer_inputs():
    from app.gpu.drive_account_migration_rules import parse_nonnegative_int

    assert parse_nonnegative_int(0) == 0
    assert parse_nonnegative_int("0") == 0
    assert parse_nonnegative_int("42") == 42
    for invalid in (None, False, True, -1, "-2", "abc", [], {}):
        assert parse_nonnegative_int(invalid) is None


def test_migration_preview_expiry_and_renewal_boundaries(tmp_path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-B", user_email="b@example.com")
        layout = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        drive_a.put_file("wf.json", layout["workflows"], b"{}", mime="application/json")
        start = utcnow()
        preview = dam.preview_account_migration(
            repo, OWNER, source_account_id="acct-a", target_account_id="acct-b",
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault, now=start,
        )
        expiry = start + timedelta(seconds=900)
        assert preview["expires_at"] == expiry.isoformat()
        with pytest.raises(APIError) as expired:
            dam.consume_preview_and_create_job(
                store, OWNER, preview_id=preview["preview_id"], idempotency_key="expired",
                request_payload={"confirmed": True}, vault=vault, now=expiry,
            )
        assert expired.value.code == "PREVIEW_EXPIRED"

        job, _ = _create_seeded_job(store, repo, vault, drive_a=drive_a, drive_b=drive_b)
        job_id = job["id"]
        start = utcnow()
        first = dam.acquire_job_lease(store, OWNER, job_id, now=start)
        assert first["lease_until"] == (start + timedelta(seconds=120)).isoformat()
        credentials = {"lease_epoch": first["lease_epoch"], "lease_token": first["lease_token"]}
        renewed = dam.renew_job_lease(store, OWNER, job_id, **credentials, now=start + timedelta(seconds=90))
        takeover = start + timedelta(seconds=210)
        assert renewed["lease_until"] == takeover.isoformat()
        with pytest.raises(APIError) as held:
            dam.acquire_job_lease(store, OWNER, job_id, now=takeover - timedelta(seconds=1))
        assert held.value.code == "LEASE_HELD"
        second = dam.acquire_job_lease(store, OWNER, job_id, now=takeover)
        assert second["lease_epoch"] == first["lease_epoch"] + 1
        with pytest.raises(APIError) as stale:
            dam.renew_job_lease(store, OWNER, job_id, **credentials, now=takeover)
        assert stale.value.code == "LEASE_LOST"
    finally:
        store.engine.dispose()


def test_r4a_standalone_pure_helpers_and_direct_target_cleanup_guards(tmp_path: Path, monkeypatch):
    from app.gpu import drive_account_migration_controls as dam_controls
    from app.gpu import drive_account_migration_target_cleanup as dam_tclean

    # Standalone upload helper checks
    assert dam_upload._parse_range_confirmed_offset("bytes=0-0") == 1
    assert dam_upload._parse_range_confirmed_offset("bytes=0-1048575") == 1048576
    assert dam_upload._parse_range_confirmed_offset("invalid") == 0

    # Standalone controls idempotency/version guards
    assert dam_controls._require_idempotency_key("  idem-ok  ", "测试") == "idem-ok"
    with pytest.raises(APIError) as exc_long:
        dam_controls._require_idempotency_key("x" * 201, "测试")
    assert exc_long.value.code == "IDEMPOTENCY_KEY_REQUIRED"

    # Standalone target cleanup rejects unknown action cleanly without falling through
    store, repo, _vault = _setup_env(tmp_path, monkeypatch, stage="phase4")
    try:
        with pytest.raises(APIError) as exc_act_p:
            dam_tclean.preview_migration_cleanup(repo, OWNER, "job-none", action="permanent_delete")
        assert exc_act_p.value.code == "VALIDATION_ERROR"
        with pytest.raises(APIError) as exc_act_e:
            dam_tclean.execute_migration_cleanup(
                repo,
                OWNER,
                "job-none",
                preview_id="p1",
                confirmed=True,
                idempotency_key="idem-bad-act",
                action="permanent_delete",
            )
        assert exc_act_e.value.code == "VALIDATION_ERROR"
    finally:
        store.engine.dispose()
