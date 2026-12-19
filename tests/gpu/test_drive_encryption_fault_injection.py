"""Full 8-checkpoint fault injection and end-to-end SHA-256 parity suite for Phase 4d.

Covers §6 / §9 / §10 exit criteria:
- Process crash & watchdog lease recovery before AND after every single checkpoint
  (pending -> id_allocated -> staged -> uploaded -> verified -> metadata_migrated ->
   source_trashed -> done).
- Network timeouts, disconnects, Drive 409/429/404 (404 is NEVER treated as trash success).
- Drive quota insufficient (pauses for batching, NEVER empties Drive trash) & VPS local disk full.
- Workspace write-lock loss & safe re-acquisition on resume.
- External source modification (version/digest/parent drift) preserves originals & isolates conflicts.
- Resumable chunk faults: 308 offset resume, lost final-chunk response reconciliation, and
  deleted local staged file invalidating old upload session & re-staging from offset 0.
- Full encrypt -> rekey -> offline scripts/cgs_decrypt.py multi-key restore -> decrypt cycle
  with 100% SHA-256 parity and full preservation of favorites, attribution, ImgBed mapping,
  workflow covers, prefs/bindings, and compressed 1-hop redirect chains.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
from collections import namedtuple
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.db import (
    DriveEncryptionItemRow,
    DriveEncryptionJobRow,
    NativeOutputRedirectRow,
    Store,
    utcnow,
)
from app.gpu import (
    drive_crypto,
    drive_encryption_config,
    native,
    native_output_attribution,
    native_outputs,
    native_workflow_prefs,
)
from app.gpu import drive_encryption_migration as dem
from app.gpu.drive import DriveStorage, _DriveTransportError
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.repository import Repository
from app.gpu.scheduler_watchdog import WatchdogScheduler
from app.security import decrypt_secret
from cryptography.fernet import Fernet
from PIL import Image
from sqlalchemy import select

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner-4d-fi"
ACCOUNT_ID = "acc-fi-1"
SUBDIR = "native-comfy"
REPO_ROOT = Path(__file__).resolve().parents[2]
DECRYPT_SCRIPT = REPO_ROOT / "scripts" / "cgs_decrypt.py"

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


class _SimulatedCrash(BaseException):
    """Simulates abrupt worker process termination at an exact checkpoint boundary."""


class _FakeGoogle:
    def access_token(self, *_args: Any, **_kwargs: Any) -> str:
        return "mock-access-token-4d"


def _make_png(color: tuple[int, int, int] = (60, 140, 220), size: tuple[int, int] = (64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_storage(repo: Repository, mock_drive: MockDriveV3) -> DriveStorage:
    return DriveStorage(
        {"id": "fi-mig", "owner_id": OWNER, "account_id": ACCOUNT_ID},
        repo,
        owner_id=OWNER,
        account_id=ACCOUNT_ID,
        client=mock_drive.httpx_client(),
        google=_FakeGoogle(),
        sleeper=lambda _s: None,
    )


def _setup_fi_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app.config import settings

    fernet_key = Fernet.generate_key().decode()
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ENCRYPTION_KEY", fernet_key)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "drive_vault_dir", tmp_path / "vault")
    monkeypatch.setattr(settings, "encryption_key", fernet_key)
    monkeypatch.delenv("NATIVE_DRIVE_SUBDIR", raising=False)

    store = Store(f"sqlite:///{tmp_path / 'fi4d.db'}")
    repo = Repository(store)
    repo.create(
        "accounts",
        OWNER,
        {
            "account_id": ACCOUNT_ID,
            "provider": "google",
            "alias": "FI Drive",
            "enabled": True,
            "archived": False,
            "allow_allocation": True,
            "drive_enabled": True,
            "drive_connected": True,
            "is_default_drive": True,
        },
        record_id=ACCOUNT_ID,
    )
    repo.create(
        "credentials",
        OWNER,
        {
            "account_id": ACCOUNT_ID,
            "provider": "google",
            "purpose": "drive",
            "revoked": False,
            "auth_state": "healthy",
            "encrypted_refresh_token": "enc-refresh",
            "scope": "https://www.googleapis.com/auth/drive.file",
            "expires_at": 9999999999,
        },
        record_id=f"cred-drive-{ACCOUNT_ID}",
    )

    scope = VaultScope(OWNER, ACCOUNT_ID, SUBDIR)
    vault = DriveVaultStore()
    gen = drive_encryption_config.generate_encryption_key(
        repo, OWNER, account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
    )
    v1_kid = gen["key"]["key_id"]
    v1_backup = gen["backup_content"]
    drive_encryption_config.confirm_encryption_key_backup(
        repo,
        OWNER,
        key_id=v1_kid,
        backup_content=v1_backup,
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )
    drive_encryption_config.update_encryption_config(
        repo,
        OWNER,
        expected_policy_version=0,
        confirmed=True,
        enabled=True,
        active_key_id=v1_kid,
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )
    return store, repo, scope, vault, v1_kid, v1_backup


def _count_live_cgsenc_in_mock(mock_drive: MockDriveV3) -> list[str]:
    return [
        fid
        for fid, meta in mock_drive.files.items()
        if not meta.get("trashed") and str(meta.get("name") or "").endswith(".cgsenc")
    ]


def _assert_never_hard_deleted(mock_drive: MockDriveV3) -> None:
    hard_deletes = [
        req for req in mock_drive.request_log if req.get("method") == "DELETE" and "/files/" in str(req.get("path"))
    ]
    assert hard_deletes == [], f"Permanent DELETE must NEVER be called: {hard_deletes}"


# ---------------------------------------------------------------------------
# 1. Crash & Watchdog Lease Recovery at ALL 14 before/after Checkpoint Hooks
# ---------------------------------------------------------------------------

ALL_CHECKPOINT_HOOKS = (
    "before_id_allocated",
    "after_id_allocated",
    "before_staged",
    "after_staged",
    "before_uploaded",
    "after_uploaded",
    "before_verified",
    "after_verified",
    "before_metadata_migrated",
    "after_metadata_migrated",
    "before_source_trashed",
    "after_source_trashed",
    "before_done",
    "after_done",
)


@pytest.mark.parametrize("crash_stage", ALL_CHECKPOINT_HOOKS)
def test_fault_injection_crash_and_watchdog_recovery_at_every_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash_stage: str
):
    store, repo, scope, vault, _v1_kid, _v1_backup = _setup_fi_env(tmp_path, monkeypatch)
    mock_drive = MockDriveV3()
    storage = _make_storage(repo, mock_drive)

    out_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "output"])
    png_bytes = _make_png((10, 180, 90))
    orig_id = mock_drive.put_file("hero.png", out_dir, png_bytes, mime="image/png")

    # Seed favorite, attribution, and pre-existing redirect to verify strict idempotency across crash/resume
    native_outputs._save_favorites(store, OWNER, {orig_id})
    attr_doc = native_output_attribution._load_attr_doc(store, OWNER)
    attr_doc["by_file_id"][orig_id] = {
        "workflow_key": "wf-hero",
        "workflow_title": "Hero WF",
        "origin": "native_ui",
    }
    native_output_attribution._save_attr_doc(store, OWNER, attr_doc)
    with store.Session.begin() as session:
        session.add(
            NativeOutputRedirectRow(
                id="redir-pre-0",
                owner_id=OWNER,
                old_file_id="legacy-origin-0",
                new_file_id=orig_id,
                data={"reason": "historical"},
                created_at=utcnow(),
                updated_at=utcnow(),
            )
        )

    prev = dem.create_migration_preview(
        repo, OWNER, direction="encrypt", account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
    )
    job, created = dem.start_migration_job(
        repo,
        OWNER,
        preview_id=prev["preview_id"],
        confirmed=True,
        idempotency_key=f"idem-crash-{crash_stage}",
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )
    assert created is True

    fired = {"crashed": False}

    def _crash_once(stage: str, _item: DriveEncryptionItemRow) -> None:
        if stage == crash_stage and not fired["crashed"]:
            fired["crashed"] = True
            raise _SimulatedCrash(f"simulated crash at {stage}")

    with pytest.raises(_SimulatedCrash):
        dem.run_migration_job(
            repo,
            job["id"],
            drive=storage,
            vault=vault,
            checkpoint_hook=_crash_once,
            disk_safety_margin_bytes=0,
        )
    assert fired["crashed"] is True

    # Simulate stale worker lease -> WatchdogScheduler safely converges running job to paused
    with store.Session.begin() as session:
        jrow = session.get(DriveEncryptionJobRow, job["id"])
        assert jrow is not None and jrow.state == "running"
        jrow.lease_until = utcnow() - timedelta(seconds=30)

    wd = WatchdogScheduler(repo)
    wd_res = wd.watchdog()
    assert wd_res["acquired"] is True
    assert wd_res["recovered"] >= 1

    paused = dem.get_migration_job(store, OWNER, job["id"])
    assert paused["state"] == "paused"
    assert paused["progress"]["pause_reason"] == "LEASE_EXPIRED_RECOVERED"

    # Resume and run to completion
    dem.control_migration_job(repo, OWNER, job["id"], action="resume")
    final = dem.run_migration_job(repo, job["id"], drive=storage, vault=vault, disk_safety_margin_bytes=0)
    assert final["state"] == "completed"
    assert final["progress"]["completed_items"] == 1
    assert final["progress"]["failed_items"] == 0
    assert final["progress"]["conflict_items"] == 0

    # Zero duplicate encrypted objects; original trashed & NEVER hard-deleted
    live_enc = _count_live_cgsenc_in_mock(mock_drive)
    assert len(live_enc) == 1
    new_id = live_enc[0]
    assert mock_drive.files[orig_id]["trashed"] is True
    _assert_never_hard_deleted(mock_drive)

    # Decrypt cloud object and verify SHA-256 matches original byte-for-byte
    keyring = vault.get_keyring(scope)
    dec_buf = io.BytesIO()
    opened = drive_crypto.decrypt_stream(io.BytesIO(mock_drive.content[new_id]), keyring, out_stream=dec_buf)
    assert opened.metadata.plain_sha256 == _sha256(png_bytes)
    assert _sha256(dec_buf.getvalue()) == _sha256(png_bytes)

    # Favorites, attribution, and 1-hop compressed redirects are idempotent (zero duplicates!)
    favs = native_outputs._load_favorites(store, OWNER)
    assert new_id in favs and orig_id not in favs
    attr_map = native_output_attribution.load_attribution_map(store, OWNER)
    assert new_id in attr_map and attr_map[new_id]["workflow_key"] == "wf-hero"
    with store.Session() as session:
        redirs = session.scalars(
            select(NativeOutputRedirectRow).where(NativeOutputRedirectRow.owner_id == OWNER)
        ).all()
        by_old = {r.old_file_id: r.new_file_id for r in redirs}
        assert by_old == {"legacy-origin-0": new_id, orig_id: new_id}

    store.engine.dispose()


# ---------------------------------------------------------------------------
# 2. Drive 409 Prealloc Reconciliation, 429 Rate Limit, Network Timeout & 404 != Success
# ---------------------------------------------------------------------------


def test_fault_injection_drive_409_429_timeout_and_404_never_equals_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, scope, vault, _v1_kid, _v1_backup = _setup_fi_env(tmp_path, monkeypatch)
    mock_drive = MockDriveV3()
    storage = _make_storage(repo, mock_drive)

    out_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "output"])
    raw_409 = b"payload-for-409-reconcile" * 16
    raw_429 = b"payload-for-429-backoff" * 16
    raw_404 = b"payload-for-404-not-success" * 16
    raw_to_ok = b"payload-for-trash-timeout-actually-trashed" * 16
    raw_to_live = b"payload-for-trash-timeout-still-live" * 16

    fid_409 = mock_drive.put_file("f409.txt", out_dir, raw_409, mime="text/plain")
    fid_429 = mock_drive.put_file("f429.txt", out_dir, raw_429, mime="text/plain")
    fid_404 = mock_drive.put_file("f404.txt", out_dir, raw_404, mime="text/plain")
    fid_to_ok = mock_drive.put_file("fto_ok.txt", out_dir, raw_to_ok, mime="text/plain")
    fid_to_live = mock_drive.put_file("fto_live.txt", out_dir, raw_to_live, mime="text/plain")

    prev = dem.create_migration_preview(
        repo, OWNER, direction="encrypt", account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
    )
    job, _ = dem.start_migration_job(
        repo,
        OWNER,
        preview_id=prev["preview_id"],
        confirmed=True,
        idempotency_key="idem-http-faults",
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )

    orig_request = storage._request
    fault_state = {
        "injected_409": False,
        "injected_429": False,
        "injected_404": False,
        "injected_to_ok": False,
        "injected_to_live": False,
    }
    item_by_old = {it["old_file_id"]: it for it in job["items"]}

    def _faulty_request(method: str, url: str, *args: Any, **kwargs: Any):
        # 1) Drive 409 on resumable init for fid_409 after pre-uploading exact staged blob to pre-allocated ID
        if (
            method == "POST"
            and "/upload/" in url
            and isinstance(kwargs.get("json_body"), dict)
            and not fault_state["injected_409"]
        ):
            with store.Session() as session:
                i409 = session.get(DriveEncryptionItemRow, item_by_old[fid_409]["id"])
                if i409 and i409.new_file_id == kwargs["json_body"].get("id") and i409.staged_path:
                    fault_state["injected_409"] = True
                    staged_bytes = Path(i409.staged_path).read_bytes()
                    mock_drive.put_file(
                        kwargs["json_body"]["name"],
                        kwargs["json_body"]["parents"][0],
                        staged_bytes,
                        mime=kwargs["json_body"]["mimeType"],
                        file_id=i409.new_file_id,
                        app_properties=kwargs["json_body"].get("appProperties"),
                    )
                    return httpx.Response(409, json={"error": {"code": 409, "message": "duplicate id"}})

        # 2) Drive 429 on first resumable PUT chunk for fid_429
        if method == "PUT" and "/upload/" in url and not fault_state["injected_429"]:
            with store.Session() as session:
                i429 = session.get(DriveEncryptionItemRow, item_by_old[fid_429]["id"])
                if i429 and i429.state == "in_progress" and i429.checkpoint == "staged":
                    fault_state["injected_429"] = True
                    return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")

        # 3) Drive 404 on PATCH trashed=true for fid_404 -> MUST mark conflict, NEVER done!
        if method == "PATCH" and f"/files/{fid_404}" in url and not fault_state["injected_404"]:
            fault_state["injected_404"] = True
            return httpx.Response(404, json={"error": {"code": 404, "message": "not found"}})

        # 4) Trash PATCH timeout where Drive ACTUALLY committed trashed=true before connection dropped
        if method == "PATCH" and f"/files/{fid_to_ok}" in url and not fault_state["injected_to_ok"]:
            fault_state["injected_to_ok"] = True
            orig_request(method, url, *args, **kwargs)
            raise _DriveTransportError("simulated read timeout after remote trash commit")

        # 5) Trash PATCH timeout where Drive did NOT commit trashed=true (source still live)
        if method == "PATCH" and f"/files/{fid_to_live}" in url and not fault_state["injected_to_live"]:
            fault_state["injected_to_live"] = True
            raise _DriveTransportError("simulated connect timeout before remote trash")

        return orig_request(method, url, *args, **kwargs)

    monkeypatch.setattr(storage, "_request", _faulty_request)

    r1 = dem.run_migration_job(repo, job["id"], drive=storage, vault=vault, disk_safety_margin_bytes=0)
    assert all(fault_state.values()), fault_state
    assert r1["state"] == "partial"

    by_old_1 = {it["old_file_id"]: it for it in r1["items"]}
    # 409 reconciled cleanly with zero duplicates!
    assert by_old_1[fid_409]["state"] == "done"
    # Trash timeout after remote commit reconciled via probe -> done!
    assert by_old_1[fid_to_ok]["state"] == "done"
    # 404 on trash NEVER treated as success -> conflict!
    assert by_old_1[fid_404]["state"] == "conflict"
    assert by_old_1[fid_404]["error_code"] == "SOURCE_404_ON_TRASH"
    # 429 and pre-commit trash timeout marked failed (retryable!)
    assert by_old_1[fid_429]["state"] == "failed"
    assert by_old_1[fid_429]["error_code"] == "UPLOAD_RETRYABLE_HTTP_429"
    assert by_old_1[fid_to_live]["state"] == "failed"
    assert by_old_1[fid_to_live]["error_code"] == "TRASH_TRANSPORT_ERROR"

    # Retry failed items -> fid_429 and fid_to_live complete; fid_404 remains conflict (never silently resolved)
    dem.control_migration_job(repo, OWNER, job["id"], action="retry-failed")
    r2 = dem.run_migration_job(repo, job["id"], drive=storage, vault=vault, disk_safety_margin_bytes=0)
    by_old_2 = {it["old_file_id"]: it for it in r2["items"]}
    assert by_old_2[fid_409]["state"] == "done"
    assert by_old_2[fid_429]["state"] == "done"
    assert by_old_2[fid_to_ok]["state"] == "done"
    assert by_old_2[fid_to_live]["state"] == "done"
    assert by_old_2[fid_404]["state"] == "conflict"
    assert r2["state"] == "partial"
    assert r2["progress"]["completed_items"] == 4
    assert r2["progress"]["conflict_items"] == 1
    assert r2["progress"]["failed_items"] == 0

    # Exactly 5 live .cgsenc targets exist (zero duplicates across 409/429/retries) and zero hard deletes
    assert len(_count_live_cgsenc_in_mock(mock_drive)) == 5
    _assert_never_hard_deleted(mock_drive)
    store.engine.dispose()


# ---------------------------------------------------------------------------
# 3. Drive Quota Insufficient & VPS Disk Insufficient (Pause, Batch, Never Empty Trash)
# ---------------------------------------------------------------------------


def test_fault_injection_quota_and_vps_disk_exhaustion_pause_and_never_empty_trash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, scope, vault, _v1_kid, _v1_backup = _setup_fi_env(tmp_path, monkeypatch)
    mock_drive = MockDriveV3()
    storage = _make_storage(repo, mock_drive)

    out_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "output"])
    # Pre-existing trashed file that MUST NEVER be purged by migration
    pre_trashed_id = mock_drive.put_file(
        "old-user-trash.bin", out_dir, b"T" * 4096, mime="application/octet-stream", trashed=True
    )
    chunk_payload = b"Q" * 16_384
    f1 = mock_drive.put_file("q1.bin", out_dir, chunk_payload, mime="application/octet-stream")
    f2 = mock_drive.put_file("q2.bin", out_dir, chunk_payload, mime="application/octet-stream")
    f3 = mock_drive.put_file("q3.bin", out_dir, chunk_payload, mime="application/octet-stream")

    prev = dem.create_migration_preview(
        repo, OWNER, direction="encrypt", account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
    )
    job, _ = dem.start_migration_job(
        repo,
        OWNER,
        preview_id=prev["preview_id"],
        confirmed=True,
        idempotency_key="idem-quota-disk",
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )

    # Phase A: Tight Drive quota -> allows file 1, blocks file 2 with DRIVE_QUOTA_INSUFFICIENT
    quota_state = {"available": 250_000, "calls": 0}

    def _fake_quota(_storage: DriveStorage) -> dict[str, int | None]:
        quota_state["calls"] += 1
        # After 1st file is allowed, simulate remaining Drive quota dropping too low for 2nd file
        avail = quota_state["available"] if quota_state["calls"] <= 1 else 1024
        return {
            "limit": 1_000_000,
            "usage": 1_000_000 - avail,
            "usage_in_drive": 900_000 - avail,
            "usage_in_trash": 100_000,
            "available": avail,
        }

    monkeypatch.setattr(dem, "_fetch_drive_quota_safe", _fake_quota)
    res_q = dem.run_migration_job(repo, job["id"], drive=storage, vault=vault, disk_safety_margin_bytes=0)
    assert res_q["state"] == "paused"
    assert res_q["progress"]["pause_reason"] == "DRIVE_QUOTA_INSUFFICIENT"
    assert res_q["progress"]["completed_items"] == 1
    # Drive trash MUST NEVER be emptied!
    assert pre_trashed_id in mock_drive.files and mock_drive.files[pre_trashed_id]["trashed"] is True
    _assert_never_hard_deleted(mock_drive)

    # Phase B: Drive quota freed, but VPS local disk space insufficient -> pauses with VPS_DISK_INSUFFICIENT
    monkeypatch.setattr(
        dem,
        "_fetch_drive_quota_safe",
        lambda _s: {
            "limit": 10_000_000,
            "usage": 100_000,
            "usage_in_drive": 50_000,
            "usage_in_trash": 50_000,
            "available": 9_900_000,
        },
    )
    dem.control_migration_job(repo, OWNER, job["id"], action="resume")
    res_d = dem.run_migration_job(
        repo,
        job["id"],
        drive=storage,
        vault=vault,
        disk_usage_fn=lambda _p: _DiskUsage(total=1_000_000, used=999_000, free=1_000),
        disk_safety_margin_bytes=64 * 1024,
    )
    assert res_d["state"] == "paused"
    assert res_d["progress"]["pause_reason"] == "VPS_DISK_INSUFFICIENT"
    # Item 2 was already staged before Phase A paused on quota -> resumed & completed; Item 3 paused on VPS disk!
    assert res_d["progress"]["completed_items"] == 2

    # Phase C: VPS disk freed -> resumes cleanly and finishes remaining 2 files
    dem.control_migration_job(repo, OWNER, job["id"], action="resume")
    res_done = dem.run_migration_job(
        repo,
        job["id"],
        drive=storage,
        vault=vault,
        disk_usage_fn=lambda _p: _DiskUsage(total=10_000_000, used=100_000, free=9_900_000),
        disk_safety_margin_bytes=64 * 1024,
    )
    assert res_done["state"] == "completed"
    assert res_done["progress"]["completed_items"] == 3
    for fid in (f1, f2, f3):
        assert mock_drive.files[fid]["trashed"] is True
    assert pre_trashed_id in mock_drive.files
    _assert_never_hard_deleted(mock_drive)
    store.engine.dispose()


# ---------------------------------------------------------------------------
# 4. Workspace Lock Loss & External Source Modification (Original Protection)
# ---------------------------------------------------------------------------


def test_fault_injection_workspace_lock_lost_and_external_source_modification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, scope, vault, _v1_kid, _v1_backup = _setup_fi_env(tmp_path, monkeypatch)
    mock_drive = MockDriveV3()
    storage = _make_storage(repo, mock_drive)

    out_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "output"])
    other_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "output", "moved"])
    for idx in range(4):
        mock_drive.put_file(f"item_{idx}.bin", out_dir, bytes([65 + idx]) * 2048, mime="application/octet-stream")

    prev = dem.create_migration_preview(
        repo, OWNER, direction="encrypt", account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
    )
    job, _ = dem.start_migration_job(
        repo,
        OWNER,
        preview_id=prev["preview_id"],
        confirmed=True,
        idempotency_key="idem-lock-extmod",
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )
    # Assign roles strictly in DB processing order (created_at asc, id asc) for 100% determinism
    ordered_fids = [it["old_file_id"] for it in sorted(job["items"], key=lambda it: it["id"])]
    fid_lock, fid_mod_late, fid_moved, fid_sibling = ordered_fids

    # 1) Force workspace write lock loss right before uploading fid_lock -> job pauses cleanly
    lock_stolen = {"done": False}

    def _steal_lock_hook(stage: str, it: DriveEncryptionItemRow) -> None:
        if stage == "before_uploaded" and it.old_file_id == fid_lock and not lock_stolen["done"]:
            lock_stolen["done"] = True
            # Expire/overwrite lock in DB to simulate lock loss
            for row in store.list("settings", OWNER):
                if "workspace_write_lock" in str(row.get("id") or "") or row.get("kind") == "workspace_write_lock":
                    store.update("settings", row["id"], {"lock_id": "hijacked-by-other", "expires_at": 0.0}, OWNER)

    orig_renew = native.renew_workspace_write_lock_status

    def _mock_renew(*args: Any, **kwargs: Any):
        if lock_stolen["done"]:
            return "lost", 0.0
        return orig_renew(*args, **kwargs)

    monkeypatch.setattr(native, "renew_workspace_write_lock_status", _mock_renew)
    r_paused = dem.run_migration_job(
        repo, job["id"], drive=storage, vault=vault, checkpoint_hook=_steal_lock_hook, disk_safety_margin_bytes=0
    )
    assert lock_stolen["done"] is True
    assert r_paused["state"] == "paused"
    assert r_paused["progress"]["pause_reason"] == "WORKSPACE_LOCK_LOST"
    assert mock_drive.files[fid_lock]["trashed"] is False

    # Restore lock renewal & inject external modifications on fid_mod_late (before trash) and fid_moved (before stage)
    monkeypatch.setattr(native, "renew_workspace_write_lock_status", orig_renew)
    mutated = {"late": False, "moved": False}

    def _external_mutate_hook(stage: str, it: DriveEncryptionItemRow) -> None:
        if stage == "before_source_trashed" and it.old_file_id == fid_mod_late and not mutated["late"]:
            mutated["late"] = True
            new_bytes = b"EXTERNALLY-EDITED-CONTENT!" * 80
            mock_drive.content[fid_mod_late] = new_bytes
            mock_drive.files[fid_mod_late]["size"] = str(len(new_bytes))
            mock_drive.files[fid_mod_late]["md5Checksum"] = hashlib.md5(new_bytes).hexdigest()
            mock_drive.files[fid_mod_late]["version"] = str(int(mock_drive.files[fid_mod_late].get("version", 1)) + 1)
        if stage == "before_staged" and it.old_file_id == fid_moved and not mutated["moved"]:
            mutated["moved"] = True
            mock_drive.files[fid_moved]["parents"] = [other_dir]

    dem.control_migration_job(repo, OWNER, job["id"], action="resume")
    r_fin = dem.run_migration_job(
        repo, job["id"], drive=storage, vault=vault, checkpoint_hook=_external_mutate_hook, disk_safety_margin_bytes=0
    )
    assert mutated == {"late": True, "moved": True}
    assert r_fin["state"] == "partial"

    by_old = {it["old_file_id"]: it for it in r_fin["items"]}
    # Healthy files completed even though siblings had conflicts
    assert by_old[fid_lock]["state"] == "done"
    assert by_old[fid_sibling]["state"] == "done"
    assert mock_drive.files[fid_lock]["trashed"] is True
    assert mock_drive.files[fid_sibling]["trashed"] is True

    # Externally modified & moved originals MUST be preserved (trashed=False) and marked conflict!
    assert by_old[fid_mod_late]["state"] == "conflict"
    assert by_old[fid_mod_late]["error_code"] in {"SOURCE_VERSION_CHANGED", "SOURCE_DIGEST_CHANGED"}
    assert mock_drive.files[fid_mod_late]["trashed"] is False

    assert by_old[fid_moved]["state"] == "conflict"
    assert by_old[fid_moved]["error_code"] == "SOURCE_PARENT_CHANGED"
    assert mock_drive.files[fid_moved]["trashed"] is False

    assert r_fin["progress"]["remaining_plaintext_warning"]
    _assert_never_hard_deleted(mock_drive)
    store.engine.dispose()


# ---------------------------------------------------------------------------
# 5. Resumable Upload Faults: 308 Offset Resume, Lost Final Chunk & Missing Staged File
# ---------------------------------------------------------------------------


def test_fault_injection_resumable_upload_308_lost_final_chunk_and_deleted_staged_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, scope, vault, _v1_kid, _v1_backup = _setup_fi_env(tmp_path, monkeypatch)
    mock_drive = MockDriveV3()
    storage = _make_storage(repo, mock_drive)

    out_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "output"])
    # 600 KiB -> 3 chunks at 256 KiB granularity!
    big_a = os.urandom(600 * 1024)
    big_b = os.urandom(600 * 1024)
    fid_a = mock_drive.put_file("big_a.bin", out_dir, big_a, mime="application/octet-stream")
    fid_b = mock_drive.put_file("big_b.bin", out_dir, big_b, mime="application/octet-stream")

    prev = dem.create_migration_preview(
        repo, OWNER, direction="encrypt", account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
    )
    job, _ = dem.start_migration_job(
        repo,
        OWNER,
        preview_id=prev["preview_id"],
        confirmed=True,
        idempotency_key="idem-resumable-faults",
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )
    item_a_id = next(it["id"] for it in job["items"] if it["old_file_id"] == fid_a)
    item_b_id = next(it["id"] for it in job["items"] if it["old_file_id"] == fid_b)

    orig_request = storage._request
    events = {
        "a_chunk2_dropped": False,
        "a_final_response_lost": False,
        "b_staged_deleted_mid_upload": False,
        "a_chunk1_put_count": 0,
    }

    def _resumable_fault_request(method: str, url: str, *args: Any, **kwargs: Any):
        hdrs = kwargs.get("headers") or {}
        cr = str(hdrs.get("Content-Range") or "")

        if method == "PUT" and "/upload/" in url and cr.startswith("bytes "):
            with store.Session() as session:
                ia = session.get(DriveEncryptionItemRow, item_a_id)
                ib = session.get(DriveEncryptionItemRow, item_b_id)
                active_a = ia is not None and ia.state == "in_progress"
                active_b = ib is not None and ib.state == "in_progress"
                ia_session_ref = ia.upload_session_ref if ia else None
                ib_staged = ib.staged_path if ib else None

            if active_a:
                if cr.startswith("bytes 0-"):
                    events["a_chunk1_put_count"] += 1
                    # Verify encrypted upload_session_ref was persisted BEFORE chunk 1
                    assert ia_session_ref is not None
                    assert "http" not in ia_session_ref
                    assert decrypt_secret(ia_session_ref).startswith("https://")
                # Drop network on chunk 2 (offset 262144) the first time -> forces 308 resume
                if cr.startswith("bytes 262144-") and not events["a_chunk2_dropped"]:
                    events["a_chunk2_dropped"] = True
                    raise _DriveTransportError("simulated mid-upload disconnect at chunk 2")
                # On final chunk, commit upload on Drive then lose HTTP response!
                if not cr.startswith("bytes */") and not events["a_final_response_lost"]:
                    range_part, total_str = cr[len("bytes "):].split("/", 1)
                    _start_s, end_s = range_part.split("-", 1)
                    if int(end_s) == int(total_str) - 1:
                        events["a_final_response_lost"] = True
                        resp = orig_request(method, url, *args, **kwargs)
                        assert resp.status_code in {200, 201}
                        raise _DriveTransportError("simulated lost HTTP response after final chunk landed")

            if active_b and cr.startswith("bytes 262144-") and not events["b_staged_deleted_mid_upload"]:
                # Delete local staged ciphertext file mid-upload and drop network ->
                # retry MUST check Drive (not landed), invalidate stale session, and re-stage from offset 0!
                events["b_staged_deleted_mid_upload"] = True
                if ib_staged:
                    Path(ib_staged).unlink(missing_ok=True)
                raise _DriveTransportError("simulated crash + lost local staged file mid-upload")

        return orig_request(method, url, *args, **kwargs)

    monkeypatch.setattr(storage, "_request", _resumable_fault_request)

    # Run 1: both items fail mid-upload with persisted state (A has encrypted session + offset 262144; B lost staged file)
    r1 = dem.run_migration_job(
        repo,
        job["id"],
        drive=storage,
        vault=vault,
        upload_chunk_bytes=256 * 1024,
        disk_safety_margin_bytes=0,
    )
    assert r1["state"] == "failed"
    assert events["a_chunk2_dropped"] is True
    assert events["b_staged_deleted_mid_upload"] is True

    with store.Session() as session:
        ia = session.get(DriveEncryptionItemRow, item_a_id)
        assert ia is not None
        assert ia.upload_session_ref is not None
        assert ia.confirmed_offset == 256 * 1024

    # Run 2 (retry-failed):
    # - A resumes from offset 262144 (does NOT re-send chunk 1!), loses final response, reconciles by pre-allocated ID -> done!
    # - B detects missing staged file, verifies Drive target not landed, invalidates stale session & rewinds to id_allocated!
    dem.control_migration_job(repo, OWNER, job["id"], action="retry-failed")
    r2 = dem.run_migration_job(
        repo,
        job["id"],
        drive=storage,
        vault=vault,
        upload_chunk_bytes=256 * 1024,
        disk_safety_margin_bytes=0,
    )
    assert r2["state"] == "partial"
    assert events["a_final_response_lost"] is True
    assert events["a_chunk1_put_count"] == 1  # Chunk 1 was NOT re-uploaded after 308 resume!
    by_old_2 = {it["old_file_id"]: it for it in r2["items"]}
    assert by_old_2[fid_a]["state"] == "done"
    assert by_old_2[fid_b]["state"] == "failed"
    assert by_old_2[fid_b]["error_code"] == "STAGED_FILE_MISSING"
    assert by_old_2[fid_b]["checkpoint"] == "id_allocated"
    with store.Session() as session:
        ib = session.get(DriveEncryptionItemRow, item_b_id)
        assert ib is not None
        assert ib.upload_session_ref is None
        assert ib.confirmed_offset == 0

    # Run 3 (retry-failed): B re-stages from Drive source and uploads cleanly from offset 0 -> completed!
    dem.control_migration_job(repo, OWNER, job["id"], action="retry-failed")
    r3 = dem.run_migration_job(
        repo,
        job["id"],
        drive=storage,
        vault=vault,
        upload_chunk_bytes=256 * 1024,
        disk_safety_margin_bytes=0,
    )
    assert r3["state"] == "completed"

    # Verify zero duplicates and exact SHA-256 of both decrypted objects
    live_enc = _count_live_cgsenc_in_mock(mock_drive)
    assert len(live_enc) == 2
    by_old = {it["old_file_id"]: it for it in r3["items"]}
    keyring = vault.get_keyring(scope)
    for orig_fid, orig_bytes in ((fid_a, big_a), (fid_b, big_b)):
        target_fid = by_old[orig_fid]["new_file_id"]
        assert target_fid is not None
        out_buf = io.BytesIO()
        drive_crypto.decrypt_stream(io.BytesIO(mock_drive.content[target_fid]), keyring, out_stream=out_buf)
        assert _sha256(out_buf.getvalue()) == _sha256(orig_bytes)

    _assert_never_hard_deleted(mock_drive)
    store.engine.dispose()


# ---------------------------------------------------------------------------
# 6. Full Lifecycle: encrypt -> rekey -> scripts/cgs_decrypt.py -> decrypt (100% SHA-256 + Metadata)
# ---------------------------------------------------------------------------


def test_full_encrypt_rekey_offline_cgs_decrypt_and_decrypt_rollback_sha256_and_metadata_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, scope, vault, v1_kid, v1_backup = _setup_fi_env(tmp_path, monkeypatch)
    mock_drive = MockDriveV3()
    storage = _make_storage(repo, mock_drive)

    # Seed all 6 §2 categories including non-media sidecar and 0-byte file
    out_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "output"])
    wf_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "user", "default", "workflows"])
    arch_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "workflows-archived"])
    warm_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "warmup"])
    inp_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "input"])
    usr_dir = mock_drive.ensure_path(["AI-Studio", OWNER, SUBDIR, "user", "default"])

    originals: dict[tuple[str, str], bytes] = {
        ("output", "render.png"): _make_png((200, 90, 40)),
        ("output", "render.txt"): b"prompt sidecar: masterpiece, dramatic lighting\n",
        ("output", "empty_marker.txt"): b"",
        ("workflow", "canvas_main.json"): json.dumps({"nodes": [{"id": 1, "type": "KSampler"}]}).encode("utf-8"),
        ("archived", "old_v1.json"): json.dumps({"nodes": [], "archived": True}).encode("utf-8"),
        ("warmup", "api_bind.json"): json.dumps({"1": {"class_type": "CheckpointLoaderSimple"}}).encode("utf-8"),
        ("input", "ref_pose.png"): _make_png((20, 20, 240), size=(32, 32)),
        ("user", "default/comfy.settings.json"): json.dumps({"Comfy.Theme": "dark"}).encode("utf-8"),
    }

    orig_ids: dict[tuple[str, str], str] = {}
    orig_ids[("output", "render.png")] = mock_drive.put_file(
        "render.png", out_dir, originals[("output", "render.png")], mime="image/png"
    )
    orig_ids[("output", "render.txt")] = mock_drive.put_file(
        "render.txt", out_dir, originals[("output", "render.txt")], mime="text/plain"
    )
    orig_ids[("output", "empty_marker.txt")] = mock_drive.put_file(
        "empty_marker.txt", out_dir, originals[("output", "empty_marker.txt")], mime="text/plain"
    )
    orig_ids[("workflow", "canvas_main.json")] = mock_drive.put_file(
        "canvas_main.json", wf_dir, originals[("workflow", "canvas_main.json")], mime="application/json"
    )
    orig_ids[("archived", "old_v1.json")] = mock_drive.put_file(
        "old_v1.json", arch_dir, originals[("archived", "old_v1.json")], mime="application/json"
    )
    orig_ids[("warmup", "api_bind.json")] = mock_drive.put_file(
        "api_bind.json", warm_dir, originals[("warmup", "api_bind.json")], mime="application/json"
    )
    orig_ids[("input", "ref_pose.png")] = mock_drive.put_file(
        "ref_pose.png", inp_dir, originals[("input", "ref_pose.png")], mime="image/png"
    )
    orig_ids[("user", "default/comfy.settings.json")] = mock_drive.put_file(
        "comfy.settings.json", usr_dir, originals[("user", "default/comfy.settings.json")], mime="application/json"
    )

    render_orig_id = orig_ids[("output", "render.png")]
    # Seed rich metadata associations on render.png + workflow cover/binding
    native_outputs._save_favorites(store, OWNER, {render_orig_id})
    attr_doc = native_output_attribution._load_attr_doc(store, OWNER)
    attr_doc["by_file_id"][render_orig_id] = {
        "workflow_key": "comfy:canvas_main.json",
        "workflow_title": "Canvas Main",
        "origin": "native_ui",
    }
    native_output_attribution._save_attr_doc(store, OWNER, attr_doc)
    native_outputs.set_native_output_imgbed(
        store,
        OWNER,
        render_orig_id,
        {"url": "https://img.example/render.png", "remote_id": "rem-1", "upload_mode": "original"},
    )
    native_workflow_prefs.update_prefs(
        repo,
        OWNER,
        {
            "items": [
                {
                    "source": "comfy",
                    "path": "canvas_main.json",
                    "cover_asset_id": f"native:{render_orig_id}",
                }
            ]
        },
        drive_account_id=ACCOUNT_ID,
    )
    native_workflow_prefs.set_workflow_api_binding(
        repo,
        OWNER,
        "canvas_main.json",
        api_path="api_bind.json",
        drive_account_id=ACCOUNT_ID,
    )
    with store.Session.begin() as session:
        session.add(
            NativeOutputRedirectRow(
                id="redir-chain-0",
                owner_id=OWNER,
                old_file_id="ancient-id-0",
                new_file_id=render_orig_id,
                data={"reason": "v0"},
                created_at=utcnow(),
                updated_at=utcnow(),
            )
        )

    # Step 1: Encrypt all 6 categories (including history input) under v1
    p_enc = dem.create_migration_preview(
        repo,
        OWNER,
        direction="encrypt",
        history_input_mode="encrypt",
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        drive=storage,
        vault=vault,
    )
    assert p_enc["confirmable"] is True
    assert p_enc["total_files"] == len(originals)
    j_enc, _ = dem.start_migration_job(
        repo,
        OWNER,
        preview_id=p_enc["preview_id"],
        confirmed=True,
        idempotency_key="idem-e2e-enc",
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )
    res_enc = dem.run_migration_job(repo, j_enc["id"], drive=storage, vault=vault, disk_safety_margin_bytes=0)
    assert res_enc["state"] == "completed"
    enc_v1_render_id = next(it["new_file_id"] for it in res_enc["items"] if it["old_file_id"] == render_orig_id)
    assert enc_v1_render_id is not None

    # Step 2: Rotate to v2 key (v1 becomes decrypt_only) and rekey half the files first to test multi-key offline restore
    gen2 = drive_encryption_config.generate_encryption_key(
        repo, OWNER, account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
    )
    v2_kid = gen2["key"]["key_id"]
    v2_backup = gen2["backup_content"]
    drive_encryption_config.confirm_encryption_key_backup(
        repo,
        OWNER,
        key_id=v2_kid,
        backup_content=v2_backup,
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )
    drive_encryption_config.update_encryption_config(
        repo,
        OWNER,
        expected_policy_version=1,
        confirmed=True,
        active_key_id=v2_kid,
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )

    p_rekey_partial = dem.create_migration_preview(
        repo, OWNER, direction="rekey", account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
    )
    assert p_rekey_partial["total_files"] == len(originals)
    # Rekey only output + workflow to v2 right now (leaving archived/warmup/input/user on v1)
    p_rekey_subset = dem.create_migration_preview(
        repo,
        OWNER,
        direction="rekey",
        categories=["output", "workflow"],
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        drive=storage,
        vault=vault,
    )
    j_rekey_sub, _ = dem.start_migration_job(
        repo,
        OWNER,
        preview_id=p_rekey_subset["preview_id"],
        confirmed=True,
        idempotency_key="idem-e2e-rekey-sub",
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )
    res_rekey_sub = dem.run_migration_job(
        repo, j_rekey_sub["id"], drive=storage, vault=vault, disk_safety_margin_bytes=0
    )
    assert res_rekey_sub["state"] == "completed"
    enc_v2_render_id = next(it["new_file_id"] for it in res_rekey_sub["items"] if it["old_file_id"] == enc_v1_render_id)
    assert enc_v2_render_id is not None

    # Step 3: Independent offline recovery with scripts/cgs_decrypt.py using BOTH v1.key and v2.key!
    downloaded_dir = tmp_path / "offline-dl"
    restored_dir = tmp_path / "offline-restored"
    downloaded_dir.mkdir(parents=True, exist_ok=True)
    for fid in _count_live_cgsenc_in_mock(mock_drive):
        (downloaded_dir / mock_drive.files[fid]["name"]).write_bytes(mock_drive.content[fid])
    v1_key_file = tmp_path / "v1.key"
    v2_key_file = tmp_path / "v2.key"
    v1_key_file.write_text(v1_backup, encoding="utf-8")
    v2_key_file.write_text(v2_backup, encoding="utf-8")

    for subcmd in ("inspect", "verify"):
        proc = subprocess.run(
            [
                sys.executable,
                str(DECRYPT_SCRIPT),
                subcmd,
                "--key-file",
                str(v1_key_file),
                "--key-file",
                str(v2_key_file),
                "--input",
                str(downloaded_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        assert proc.returncode == 0

    proc_dec = subprocess.run(
        [
            sys.executable,
            str(DECRYPT_SCRIPT),
            "decrypt",
            "--key-file",
            str(v1_key_file),
            "--key-file",
            str(v2_key_file),
            "--input",
            str(downloaded_dir),
            "--output",
            str(restored_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert proc_dec.returncode == 0

    cat_to_disk = {
        "output": restored_dir / "output",
        "workflow": restored_dir / "user" / "default" / "workflows",
        "archived": restored_dir / "workflows-archived",
        "warmup": restored_dir / "warmup",
        "input": restored_dir / "input",
        "user": restored_dir / "user",
    }
    for (cat, rel), expected_bytes in originals.items():
        restored_fp = cat_to_disk[cat] / rel
        assert restored_fp.is_file(), f"missing offline restored file: {restored_fp}"
        assert _sha256(restored_fp.read_bytes()) == _sha256(expected_bytes)

    # Step 4: Decrypt rollback of all mixed v1+v2 encrypted objects back to plaintext Drive paths
    p_dec = dem.create_migration_preview(
        repo, OWNER, direction="decrypt", account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
    )
    assert p_dec["confirmable"] is True
    assert p_dec["total_files"] == len(originals)
    j_dec, _ = dem.start_migration_job(
        repo,
        OWNER,
        preview_id=p_dec["preview_id"],
        confirmed=True,
        confirm_plaintext_exposure=True,
        idempotency_key="idem-e2e-decrypt",
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )
    res_dec = dem.run_migration_job(repo, j_dec["id"], drive=storage, vault=vault, disk_safety_margin_bytes=0)
    assert res_dec["state"] == "completed"
    assert res_dec["progress"]["completed_items"] == len(originals)
    assert _count_live_cgsenc_in_mock(mock_drive) == []

    # Verify EVERY decrypted plaintext file on Drive matches original SHA-256 100%
    final_by_key: dict[tuple[str, str], str] = {}
    for it in res_dec["items"]:
        final_by_key[(it["category"], it["relpath"])] = it["new_file_id"]
    for key, expected_bytes in originals.items():
        fid = final_by_key[key]
        assert mock_drive.files[fid]["trashed"] is False
        assert _sha256(mock_drive.content[fid]) == _sha256(expected_bytes)

    # Verify ALL associations & compressed 1-hop redirects point directly to final plaintext render.png!
    final_render_id = final_by_key[("output", "render.png")]
    assert final_render_id in native_outputs._load_favorites(store, OWNER)
    assert native_output_attribution.load_attribution_map(store, OWNER)[final_render_id]["workflow_title"] == "Canvas Main"
    assert native_outputs.get_native_output_imgbed(store, OWNER, final_render_id)["remote_id"] == "rem-1"
    prefs = native_workflow_prefs.load_prefs(repo, OWNER, ACCOUNT_ID)["items"]
    assert prefs["comfy:canvas_main.json"]["cover_asset_id"] == f"native:{final_render_id}"
    assert prefs["comfy:canvas_main.json"]["bound_api_path"] == "api_bind.json"

    with store.Session() as session:
        redirs = {
            r.old_file_id: r.new_file_id
            for r in session.scalars(
                select(NativeOutputRedirectRow).where(NativeOutputRedirectRow.owner_id == OWNER)
            ).all()
        }
    for historical_id in ("ancient-id-0", render_orig_id, enc_v1_render_id, enc_v2_render_id):
        assert redirs[historical_id] == final_render_id

    _assert_never_hard_deleted(mock_drive)
    store.engine.dispose()
