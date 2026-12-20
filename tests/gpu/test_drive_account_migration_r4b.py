"""R4b failure-recovery & boundary contract tests for Google Drive cross-account migration.

Covers every R4b scenario in ``docs/specs/REFACTORING_ROADMAP.md`` using ``MockDriveV3`` without
logging or persisting real credentials, keys, or user file contents:
1. Transport interruptions (download ``ConnectError``, mid-chunk resumable PUT ``ReadTimeout``)
   and clean checkpoint recovery without duplicate target objects.
2. Credential invalidation (HTTP 401/403 during mid-chunk upload & stream readback -> immediate
   safe pause ``DRIVE_ACCOUNT_REAUTH_REQUIRED`` preserving checkpoints; ``stop_migration_on_credential_revoke``
   fencing active jobs).
3. Same ``Idempotency-Key`` replay / conflict and stale ``expected_version`` conflict across the
   full lifecycle (create, pause, resume, retry-failed, cancel, cutover, target_staged cleanup,
   and source_trash cleanup).
4. Source file drift during copy, pause-before-resume, and pre-cutover without mutating Source A
   or committing cutover.
5. Wrong physical account, swapped physical identity, cross-owner isolation, and separate resolution
   of physical Drive accounts vs compute delegation accounts (``drive_account_id``).
6. Default source retention (``source_disposition == 'keep'``) and confirmed scoped permanent delete
   strictly bound to ``(migration_job_id, physical source account, confirmed file manifest)``.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.config import settings as app_settings
from app.db import (
    DriveAccountMigrationAttemptRow,
    DriveAccountMigrationGuardRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    Store,
)
from app.errors import APIError
from app.gpu import drive_account_migration as dam
from app.gpu import drive_account_migration_upload as dam_upload
from app.gpu import drive_storage_governance, drive_usage, native_outputs, native_workspace_cache
from app.gpu.drive import DriveStorage
from app.gpu.drive_vault import DriveVaultStore
from app.gpu.google import GoogleOAuthError, GoogleService
from app.gpu.repository import Repository
from app.security import encrypt_secret
from sqlalchemy import select

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner-r4b"
SUBDIR = "native-comfy-r4b"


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
    monkeypatch.delenv("DRIVE_MIGRATION_SOURCE_CLEANUP_ENABLED", raising=False)
    monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", SUBDIR)
    drive_usage.invalidate_drive_usage_cache()
    native_outputs.invalidate_native_outputs_cache()
    native_workspace_cache.invalidate_workspace_cache()

    store = Store(f"sqlite:///{tmp_path / 'mig_r4b.db'}")
    repo = Repository(store)
    vault = DriveVaultStore(data_dir=data_dir)
    return store, repo, vault


def _create_account(
    repo: Repository,
    account_id: str,
    alias: str,
    *,
    owner_id: str = OWNER,
    drive_account_id: str | None = None,
    with_drive_cred: bool = True,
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
            "drive_account_id": drive_account_id,
            "drive_auth_state": "healthy" if with_drive_cred else "unconnected",
            "drive_connected": with_drive_cred,
        },
        record_id=account_id,
    )
    if with_drive_cred:
        repo.create(
            "credentials",
            owner_id,
            {
                "provider": "google",
                "purpose": "drive",
                "account_id": account_id,
                "client_id": f"cid-{account_id}",
                "encrypted_client_secret": encrypt_secret("mock-secret"),
                "encrypted_refresh_token": encrypt_secret(f"rt-{account_id}"),
                "encrypted_access_token": encrypt_secret(f"tok-{account_id}"),
                "expires_at": int(time.time()) + 3600,
                "scope": "https://www.googleapis.com/auth/drive.file",
                "auth_state": "healthy",
                "revoked": False,
            },
            record_id=f"cred-drive-{account_id}",
        )


def _install_physical_drive_router(monkeypatch, mapping: dict[str, MockDriveV3]) -> None:
    orig_for_physical = DriveStorage.for_physical_account.__func__
    for acct_id, mdrv in mapping.items():
        if not mdrv.valid_access_tokens:
            mdrv.valid_access_tokens.add(f"tok-{acct_id}")

    def _mock_for_physical(cls, r, oid, acct_id, **kwargs):
        if kwargs.get("client") is not None:
            return orig_for_physical(cls, r, oid, acct_id, **kwargs)
        mock_drv = mapping.get(str(acct_id))
        if mock_drv is None:
            raise AssertionError(f"unexpected physical account {acct_id}")
        cli = mock_drv.httpx_client()

        class _MockPhysGoogle(GoogleService):
            def access_token(self, purpose: str = "drive", **kw: Any) -> str:
                return sorted(mock_drv.valid_access_tokens)[0] if mock_drv.valid_access_tokens else f"tok-{acct_id}"

        return orig_for_physical(
            cls,
            r,
            oid,
            acct_id,
            client=cli,
            google=_MockPhysGoogle(r, oid, account_id=str(acct_id), client=cli, strict_physical=True),
        )

    monkeypatch.setattr(DriveStorage, "for_physical_account", classmethod(_mock_for_physical))


def _mutate_mock_file(drive: MockDriveV3, file_id: str, new_bytes: bytes) -> None:
    meta = drive.files[file_id]
    drive.content[file_id] = new_bytes
    meta["size"] = str(len(new_bytes))
    meta["md5Checksum"] = hashlib.md5(new_bytes).hexdigest()
    meta["sha256Checksum"] = hashlib.sha256(new_bytes).hexdigest()
    meta["version"] = str(int(meta.get("version") or "1") + 1)
    meta["headRevisionId"] = f"rev-{meta['version']}-{file_id[:6]}"


def _seed_preview_and_create(
    store: Store,
    repo: Repository,
    vault: DriveVaultStore,
    *,
    drive_a: MockDriveV3,
    drive_b: MockDriveV3,
    files: dict[str, bytes] | None = None,
    options: dict[str, Any] | None = None,
    phase_mode: str = "full",
    idem_key: str = "idem-r4b-create",
    source_account_id: str = "acct-a",
    target_account_id: str = "acct-b",
) -> tuple[dict[str, Any], dict[str, str]]:
    lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
    seeded = files or {
        "wf_one.json": b'{"workflow":"r4b-one"}',
        "wf_two.json": b'{"workflow":"r4b-two"}',
    }
    file_ids: dict[str, str] = {}
    for name, content in seeded.items():
        file_ids[name] = drive_a.put_file(name, lay_a["workflows"], content, mime="application/json")

    prev = dam.preview_account_migration(
        repo,
        OWNER,
        source_account_id=source_account_id,
        target_account_id=target_account_id,
        options=options if options is not None else {"encryption_mode": "preserve"},
        source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id=source_account_id),
        target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id=target_account_id),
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
# 1. Transport Interruption (Download ConnectError + Mid-Chunk PUT ReadTimeout)
# ---------------------------------------------------------------------------


def test_r4b_transport_interruption_download_and_chunk_upload_recovery(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, stage="phase4")
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        drive_a = MockDriveV3(permission_id="perm-r4b-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-r4b-B", user_email="b@example.com")

        big_wf = b'{"workflow":"chunked","pad":"' + (b"X" * (560 * 1024)) + b'"}'
        job, _ = _seed_preview_and_create(
            store,
            repo,
            vault,
            drive_a=drive_a,
            drive_b=drive_b,
            files={"big_wf.json": big_wf},
            phase_mode="copy_only",
            idem_key="idem-r4b-transport",
        )
        job_id = job["id"]

        # Inject 1 download ConnectError on Source A and 1 mid-chunk ReadTimeout on Target B
        dl_fault = {"raised": False}
        ul_fault = {"puts": 0, "raised": False}

        src_storage = drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a")
        dst_storage = drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b")
        src_storage.max_retries = 2
        src_storage.sleeper = lambda _s: None

        orig_src_stream = src_storage.client.stream

        def _faulty_src_stream(method: str, url: str, *args, **kwargs):
            if method == "GET" and kwargs.get("params", {}).get("alt") == "media" and not dl_fault["raised"]:
                dl_fault["raised"] = True
                raise httpx.ConnectError("simulated download disconnect")
            return orig_src_stream(method, url, *args, **kwargs)

        orig_dst_request = dst_storage._request

        def _faulty_dst_request(method: str, url: str, *args, **kwargs):
            if method == "PUT" and "uploadType=resumable" in url:
                ul_fault["puts"] += 1
                if ul_fault["puts"] == 2 and not ul_fault["raised"]:
                    ul_fault["raised"] = True
                    raise httpx.ReadTimeout("simulated mid-chunk PUT timeout")
            return orig_dst_request(method, url, *args, **kwargs)

        monkeypatch.setattr(src_storage.client, "stream", _faulty_src_stream)
        monkeypatch.setattr(dst_storage, "_request", _faulty_dst_request)

        # First run: download recovers on retry; mid-chunk PUT timeout fails item cleanly while preserving attempt + offset
        res1 = dam.run_account_migration_job(
            repo,
            job_id,
            source_storage=src_storage,
            target_storage=dst_storage,
            vault=vault,
            upload_chunk_bytes=256 * 1024,
        )
        assert dl_fault["raised"] is True
        assert ul_fault["raised"] is True
        assert res1["state"] in {"paused", "failed"}

        with store.Session() as s:
            att1 = s.scalar(
                select(DriveAccountMigrationAttemptRow).where(DriveAccountMigrationAttemptRow.job_id == job_id)
            )
            item1 = s.scalar(
                select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)
            )
            assert att1 is not None and att1.confirmed_offset == 256 * 1024
            assert item1 is not None and item1.state == "failed"
            assert item1.error_code == "UPLOAD_TRANSPORT_ERROR"
            preserved_fid = att1.new_file_id

        # Retry failed item -> resumes from 256 KiB confirmed offset using the SAME pre-generated file ID (zero duplicate!)
        retried = dam.retry_failed_migration_items(
            repo, OWNER, job_id, idempotency_key="idem-r4b-transport-retry", expected_version=res1["version"]
        )
        assert retried["state"] == "queued"

        res2 = dam.run_account_migration_job(
            repo,
            job_id,
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
            upload_chunk_bytes=256 * 1024,
        )
        assert res2["state"] == "copy_verified"

        with store.Session() as s:
            atts = list(
                s.scalars(
                    select(DriveAccountMigrationAttemptRow).where(DriveAccountMigrationAttemptRow.job_id == job_id)
                ).all()
            )
            item_done = s.scalar(
                select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)
            )
            assert len(atts) == 1
            assert atts[0].new_file_id == preserved_fid
            assert atts[0].state == "completed"
            assert item_done.checkpoint == "verified"
            assert item_done.state == "done"
            assert item_done.new_file_id == preserved_fid

        assert drive_b.get_bytes(preserved_fid) == big_wf
        assert hashlib.sha256(drive_b.get_bytes(preserved_fid)).hexdigest() == hashlib.sha256(big_wf).hexdigest()
        assert all(req["method"] == "GET" for req in drive_a.request_log)
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 2. Credential Invalidation (401/403 Mid-Upload & Readback + Revocation Hook)
# ---------------------------------------------------------------------------


def _track_token_refresh(monkeypatch, storage: DriveStorage, drive: MockDriveV3) -> list[str]:
    refreshes = []

    def access_token(purpose, **kwargs):
        if kwargs.get("failed_token") is not None:
            refreshes.append(kwargs["failed_token"])
            drive.valid_access_tokens.add("refreshed")
        return "refreshed" if refreshes else "original"

    monkeypatch.setattr(storage.google, "access_token", access_token)
    return refreshes


@pytest.mark.parametrize(
    "statuses",
    [(403,), (401, 200), (401, 401), (401,)],
    ids=["forbidden", "refresh-success", "refresh-rejected", "last-attempt-401"],
)
def test_source_download_auth_and_checkpoint_recovery(tmp_path: Path, monkeypatch, statuses):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        drive_a = MockDriveV3(permission_id="perm-A", initial_access_token="original")
        drive_b = MockDriveV3(permission_id="perm-B")
        content = b'{"workflow":"download"}'
        job, ids = _seed_preview_and_create(
            store, repo, vault, drive_a=drive_a, drive_b=drive_b,
            files={"wf.json": content}, phase_mode="copy_only",
        )
        src = drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a")
        dst = drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b")
        src.max_retries = 1 if statuses == (401,) else 3
        media_url = f"/files/{ids['wf.json']}?alt=media"
        for status in statuses:
            if status != 200:
                drive_a.inject_error(media_url, status, method="GET")

        refreshes = _track_token_refresh(monkeypatch, src, drive_a)
        media_headers = []

        def record_media(request: httpx.Request):
            if media_url in str(request.url):
                media_headers.append(request.headers["authorization"])

        src.client.event_hooks["request"].append(record_media)
        storage = dict(source_storage=src, target_storage=dst, vault=vault)
        result = dam.run_account_migration_job(repo, job["id"], **storage)
        assert [r["status"] for r in drive_a.request_log if media_url in r["url"]] == list(statuses)
        assert refreshes == (["original"] if statuses[0] == 401 else [])
        assert media_headers == (["Bearer original", "Bearer refreshed"] if len(statuses) == 2 else ["Bearer original"])

        items = select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job["id"])
        attempts = select(DriveAccountMigrationAttemptRow).where(DriveAccountMigrationAttemptRow.job_id == job["id"])
        with store.Session() as session:
            item = session.scalars(items).one()
            attempt = session.scalars(attempts).one()
            file_id = attempt.new_file_id
            assert file_id and item.new_file_id == file_id
            if statuses[-1] != 200:
                assert result["state"] == "paused"
                assert result["progress"]["pause_reason"] == "DRIVE_ACCOUNT_REAUTH_REQUIRED"
                assert result["progress"]["pause_message"] == f"源账号凭据已失效或权限不足（HTTP {statuses[-1]}）"
                assert (item.state, item.checkpoint) == ("pending", "id_allocated")
                assert (attempt.state, attempt.confirmed_offset) == ("active", 0)
                assert not drive_b.content

        if statuses[-1] != 200:
            resumed = dam.resume_migration_job(
                repo, OWNER, job["id"], idempotency_key="resume-download",
                expected_version=result["version"], **storage,
            )
            assert resumed["state"] == "queued"
            result = dam.run_account_migration_job(repo, job["id"], **storage)

        assert result["state"] == "copy_verified"
        with store.Session() as session:
            item = session.scalars(items).one()
            attempt = session.scalars(attempts).one()
            assert (item.state, item.checkpoint) == ("done", "verified")
            assert (attempt.state, attempt.confirmed_offset) == ("completed", len(content))
            assert item.new_file_id == attempt.new_file_id == file_id
        assert drive_b.content == {file_id: content}
        assert all(req["method"] == "GET" for req in drive_a.request_log)
    finally:
        store.engine.dispose()


@pytest.mark.parametrize("operation,source", [("download", "源账号"), ("readback", "远端流式回读")])
def test_first_401_on_last_stream_attempt(tmp_path: Path, monkeypatch, operation, source):
    # A successful refresh must not turn a final 401 into a per-item transfer failure.
    store, repo, _ = _setup_env(tmp_path, monkeypatch)
    try:
        _create_account(repo, "acct-a", "Source A")
        drive = MockDriveV3(initial_access_token="original")
        storage = drive.make_physical_drive_storage(repo, OWNER, account_id="acct-a")
        storage.max_retries = 2
        storage.sleeper = lambda _: None
        refreshes = _track_token_refresh(monkeypatch, storage, drive)
        for status in (503, 401):
            drive.inject_error("/files/test?alt=media", status, method="GET")
        metrics = dam_upload._RuntimeMetrics()
        with pytest.raises(dam_upload._PauseAccountJobSignal) as exc:
            if operation == "download":
                dam_upload._stream_download_to_path(
                    storage, "test", tmp_path / "source.snap", expected_size=1, metrics=metrics
                )
            else:
                dam_upload._stream_readback_hash(storage, "test", expected_size=1, metrics=metrics)
        assert exc.value.code == "DRIVE_ACCOUNT_REAUTH_REQUIRED"
        assert exc.value.target_state == "paused"
        assert exc.value.message == f"{source}凭据已失效或权限不足（HTTP 401）"
        assert [r["status"] for r in drive.request_log] == [503, 401]
        assert refreshes == ["original"]
        assert metrics.retry_count == 1
    finally:
        store.engine.dispose()


def test_r4b_credential_invalidation_401_403_pauses_job_and_revocation_fences_active_worker(
    tmp_path: Path, monkeypatch
):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, stage="phase4")
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        drive_a = MockDriveV3(permission_id="perm-r4b-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-r4b-B", user_email="b@example.com")

        big_wf = b'{"workflow":"reauth","pad":"' + (b"R" * (560 * 1024)) + b'"}'
        job, _ = _seed_preview_and_create(
            store,
            repo,
            vault,
            drive_a=drive_a,
            drive_b=drive_b,
            files={"reauth_wf.json": big_wf},
            phase_mode="copy_only",
            idem_key="idem-r4b-reauth",
        )
        job_id = job["id"]

        # 2a. Inject HTTP 403 on Target B mid-chunk PUT right after first 256 KiB chunk receives 308 -> PAUSED!
        def _revoke_after_chunk1(ev: str, off: int) -> None:
            if ev == "after_chunk_308":
                drive_b.inject_error("/upload/drive/v3/files", 403, method="PUT", count=1)

        paused_res = dam.run_account_migration_job(
            repo,
            job_id,
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
            upload_chunk_bytes=256 * 1024,
            upload_hook=_revoke_after_chunk1,
        )
        assert paused_res["state"] == "paused"
        assert paused_res["progress"]["pause_reason"] == "DRIVE_ACCOUNT_REAUTH_REQUIRED"

        with store.Session() as s:
            guard = s.get(DriveAccountMigrationGuardRow, OWNER)
            item = s.scalar(select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id))
            att = s.scalar(
                select(DriveAccountMigrationAttemptRow).where(DriveAccountMigrationAttemptRow.job_id == job_id)
            )
            assert guard is not None and guard.guard_phase == "paused"
            assert item is not None and item.state == "pending"  # NOT marked failed!
            assert att is not None and att.confirmed_offset == 256 * 1024

        # 2b. Verify _stream_readback_hash also converts persistent 401/403 into _PauseAccountJobSignal
        drive_b.inject_error("/drive/v3/files/any-file-id", 403, method="GET", count=1)
        dst_revoked = drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b")
        with pytest.raises(dam_upload._PauseAccountJobSignal) as exc_rb:
            dam_upload._stream_readback_hash(
                dst_revoked, "any-file-id", expected_size=10, metrics=dam_upload._RuntimeMetrics()
            )
        assert exc_rb.value.code == "DRIVE_ACCOUNT_REAUTH_REQUIRED"

        # Token restored -> resume -> completes cleanly from checkpoint!
        resumed = dam.resume_migration_job(
            repo,
            OWNER,
            job_id,
            idempotency_key="idem-r4b-reauth-resume",
            expected_version=paused_res["version"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert resumed["state"] == "queued"

        # 2c. Exercise stop_migration_on_credential_revoke while job is queued/active -> fences epoch & pauses guard
        with store.Session() as s:
            epoch_before = int(s.get(DriveAccountMigrationJobRow, job_id).lease_epoch or 0)
        stopped = dam.stop_migration_on_credential_revoke(store, OWNER, "acct-b", purpose="drive")
        assert stopped is True
        with store.Session() as s:
            j_stopped = s.get(DriveAccountMigrationJobRow, job_id)
            g_stopped = s.get(DriveAccountMigrationGuardRow, OWNER)
            assert j_stopped.state == "paused"
            assert int(j_stopped.lease_epoch or 0) > epoch_before
            assert g_stopped is not None and g_stopped.guard_phase == "paused"

        # Resume again and finish cleanly
        resumed2 = dam.resume_migration_job(
            repo,
            OWNER,
            job_id,
            idempotency_key="idem-r4b-reauth-resume-2",
            expected_version=int(j_stopped.version or 0),
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert resumed2["state"] == "queued"

        done = dam.run_account_migration_job(
            repo,
            job_id,
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
            upload_chunk_bytes=256 * 1024,
        )
        assert done["state"] == "copy_verified"
        assert all(req["method"] == "GET" for req in drive_a.request_log)
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 3. Idempotency Replay/Conflict & Version Conflict Across Full Lifecycle
# ---------------------------------------------------------------------------


def test_r4b_idempotency_replay_conflict_and_version_conflict_full_lifecycle(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, stage="phase4")
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        repo.create(
            "files",
            OWNER,
            {"kind": "model_library_storage", "account_id": "acct-a"},
            record_id=hashlib.sha256(f"model-storage:{OWNER}".encode()).hexdigest(),
        )
        drive_a = MockDriveV3(permission_id="perm-r4b-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-r4b-B", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        wf1_id = drive_a.put_file("idem_a.json", lay_a["workflows"], b'{"v":1}', mime="application/json")
        wf2_id = drive_a.put_file("idem_b.json", lay_a["workflows"], b'{"v":2}', mime="application/json")

        prev = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "preserve", "source_disposition": "trash_after_verify"},
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert prev["can_proceed"] is True

        # Create job: replay succeeds without creating second job; different payload raises 409 IDEMPOTENCY_CONFLICT
        job = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev["preview_id"],
            idempotency_key="r4b-idem-create",
            request_payload={"confirmed": True},
            phase_mode="full",
            vault=vault,
        )
        job_id = job["id"]
        job_replay = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev["preview_id"],
            idempotency_key="r4b-idem-create",
            request_payload={"confirmed": True},
            phase_mode="full",
            vault=vault,
        )
        assert job_replay["replayed"] is True and job_replay["id"] == job_id

        with pytest.raises(APIError) as exc_create_conf:
            dam.consume_preview_and_create_job(
                store,
                OWNER,
                preview_id=prev["preview_id"],
                idempotency_key="r4b-idem-create",
                request_payload={"confirmed": True, "extra": "mutated"},
                phase_mode="full",
                vault=vault,
            )
        assert exc_create_conf.value.code == "IDEMPOTENCY_CONFLICT"

        # Copy -> awaiting_cutover
        copied = dam.run_account_migration_job(
            repo,
            job_id,
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert copied["state"] == "awaiting_cutover"
        with store.Session() as s:
            items_ver = list(
                s.scalars(select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)).all()
            )
            assert {it.checkpoint for it in items_ver} == {"verified"}

        # Cutover preview -> stale version conflict -> cutover commit -> idempotent replay + conflict
        cprev = dam.preview_migration_cutover(
            repo,
            OWNER,
            job_id,
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert cprev["can_proceed"] is True

        with pytest.raises(APIError) as exc_cut_ver:
            dam.execute_migration_cutover(
                repo,
                OWNER,
                job_id,
                preview_id=cprev["preview_id"],
                confirmed=True,
                idempotency_key="r4b-idem-cutover-badver",
                expected_version=copied["version"] + 50,
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                vault=vault,
            )
        assert exc_cut_ver.value.code == "VERSION_CONFLICT"

        cut = dam.execute_migration_cutover(
            repo,
            OWNER,
            job_id,
            preview_id=cprev["preview_id"],
            confirmed=True,
            idempotency_key="r4b-idem-cutover",
            expected_version=copied["version"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert cut["state"] == "validating"
        assert cut["cutover_committed_at"] is not None

        cut_replay = dam.execute_migration_cutover(
            repo,
            OWNER,
            job_id,
            preview_id=cprev["preview_id"],
            confirmed=True,
            idempotency_key="r4b-idem-cutover",
            expected_version=copied["version"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert cut_replay["replayed"] is True

        with pytest.raises(APIError) as exc_cut_conf:
            dam.execute_migration_cutover(
                repo,
                OWNER,
                job_id,
                preview_id=cprev["preview_id"],
                confirmed=True,
                idempotency_key="r4b-idem-cutover",
                expected_version=copied["version"] + 1,
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                vault=vault,
            )
        assert exc_cut_conf.value.code == "IDEMPOTENCY_CONFLICT"

        with store.Session() as s:
            items_pub = list(
                s.scalars(select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)).all()
            )
            assert {it.checkpoint for it in items_pub} == {"published"}

        # Validate -> Accept -> Source trash cleanup (stale version conflict + replay + conflict)
        val = dam.validate_migration_job(
            repo,
            OWNER,
            job_id,
            idempotency_key="r4b-idem-val",
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert val["validation"]["passed"] is True

        acc = dam.accept_migration_job(
            repo,
            OWNER,
            job_id,
            idempotency_key="r4b-idem-acc",
            abandon_source_cleanup=False,
        )
        assert acc["state"] == "awaiting_cleanup"

        sprev = dam.preview_migration_cleanup(
            repo,
            OWNER,
            job_id,
            action="source_trash",
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert sprev["eligible_count"] == 2
        assert {e["old_file_id"] for e in sprev["eligible_items"]} == {wf1_id, wf2_id}

        with pytest.raises(APIError) as exc_st_ver:
            dam.execute_migration_cleanup(
                repo,
                OWNER,
                job_id,
                action="source_trash",
                preview_id=sprev["preview_id"],
                confirmed=True,
                idempotency_key="r4b-idem-strash-badver",
                expected_version=acc["version"] + 99,
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                vault=vault,
            )
        assert exc_st_ver.value.code == "VERSION_CONFLICT"

        strash = dam.execute_migration_cleanup(
            repo,
            OWNER,
            job_id,
            action="source_trash",
            preview_id=sprev["preview_id"],
            confirmed=True,
            idempotency_key="r4b-idem-strash",
            expected_version=acc["version"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert strash["trashed_count"] == 2
        assert len(drive_a.deleted_calls) == 0  # source_trash NEVER issues permanent DELETE!

        patch_count_after_first = sum(1 for r in drive_a.request_log if r["method"] == "PATCH")
        strash_replay = dam.execute_migration_cleanup(
            repo,
            OWNER,
            job_id,
            action="source_trash",
            preview_id=sprev["preview_id"],
            confirmed=True,
            idempotency_key="r4b-idem-strash",
            expected_version=acc["version"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert strash_replay["replayed"] is True
        assert sum(1 for r in drive_a.request_log if r["method"] == "PATCH") == patch_count_after_first

        with pytest.raises(APIError) as exc_st_conf:
            dam.execute_migration_cleanup(
                repo,
                OWNER,
                job_id,
                action="source_trash",
                preview_id=sprev["preview_id"],
                confirmed=True,
                idempotency_key="r4b-idem-strash",
                selected_file_ids=[wf1_id],
                expected_version=acc["version"],
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                vault=vault,
            )
        assert exc_st_conf.value.code == "IDEMPOTENCY_CONFLICT"

        with store.Session() as s:
            items_trashed = list(
                s.scalars(select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id)).all()
            )
            assert {it.checkpoint for it in items_trashed} == {"source_trashed"}
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 4. Source File Drift During Copy, Pause-Before-Resume, and Pre-Cutover
# ---------------------------------------------------------------------------


def test_r4b_source_file_drift_isolated_during_copy_blocks_resume_and_blocks_cutover(
    tmp_path: Path, monkeypatch
):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, stage="phase4")
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        drive_a = MockDriveV3(permission_id="perm-r4b-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-r4b-B", user_email="b@example.com")

        # 4a. Source file modified before copy -> item isolated as conflict/SOURCE_DRIFTED, Source A untouched
        job1, fids1 = _seed_preview_and_create(
            store,
            repo,
            vault,
            drive_a=drive_a,
            drive_b=drive_b,
            files={"drift_copy.json": b'{"v":1}'},
            phase_mode="copy_only",
            idem_key="idem-r4b-drift-1",
        )
        _mutate_mock_file(drive_a, fids1["drift_copy.json"], b'{"v":2,"mutated":true}')
        res_drift_copy = dam.run_account_migration_job(
            repo,
            job1["id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert res_drift_copy["state"] in {"failed", "paused"}
        with store.Session() as s:
            it_c = s.scalar(
                select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job1["id"])
            )
            assert it_c is not None and it_c.state == "conflict" and it_c.error_code == "SOURCE_DRIFTED"
        dam.cancel_migration_job(
            repo,
            OWNER,
            job1["id"],
            idempotency_key="idem-r4b-drift-1-cancel",
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )

        # 4b. Core file modified during pause -> resume blocks with SOURCE_DRIFTED;
        #     core file modified right before cutover -> cutover blocks without committing cutover_committed_at!
        drive_a2 = MockDriveV3(permission_id="perm-r4b-A2", user_email="a2@example.com")
        drive_b2 = MockDriveV3(permission_id="perm-r4b-B2", user_email="b2@example.com")
        job2, fids2 = _seed_preview_and_create(
            store,
            repo,
            vault,
            drive_a=drive_a2,
            drive_b=drive_b2,
            files={"wf_a.json": b'{"w":"a"}', "wf_b.json": b'{"w":"b"}'},
            phase_mode="full",
            idem_key="idem-r4b-drift-2",
        )
        # Copy first item only, pause, then mutate wf_a.json -> resume MUST reject with SOURCE_DRIFTED
        res_partial = dam.run_account_migration_job(
            repo,
            job2["id"],
            source_storage=drive_a2.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b2.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
            max_items=1,
        )
        assert res_partial["state"] in {"queued", "paused"}
        if res_partial["state"] != "paused":
            res_partial = dam.pause_migration_job(
                store, OWNER, job2["id"], idempotency_key="idem-r4b-drift-pause"
            )
        # Identify which file already verified and mutate it on Source A
        with store.Session() as s:
            done_item = s.scalar(
                select(DriveAccountMigrationItemRow).where(
                    DriveAccountMigrationItemRow.job_id == job2["id"],
                    DriveAccountMigrationItemRow.state == "done",
                )
            )
            assert done_item is not None
            verified_old_fid = done_item.old_file_id
        orig_content = drive_a2.get_bytes(verified_old_fid)
        orig_ver = drive_a2.files[verified_old_fid]["version"]
        orig_rev = drive_a2.files[verified_old_fid].get("headRevisionId")
        _mutate_mock_file(drive_a2, verified_old_fid, orig_content + b" ")

        with pytest.raises(APIError) as exc_resume_drift:
            dam.resume_migration_job(
                repo,
                OWNER,
                job2["id"],
                idempotency_key="idem-r4b-drift-resume",
                source_storage=drive_a2.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b2.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                vault=vault,
            )
        assert exc_resume_drift.value.code == "SOURCE_DRIFTED"
        assert orig_ver != drive_a2.files[verified_old_fid]["version"] or orig_rev != drive_a2.files[verified_old_fid]["headRevisionId"]

        # Cancel job2 and test pre-cutover source drift on job3
        dam.cancel_migration_job(
            repo,
            OWNER,
            job2["id"],
            idempotency_key="idem-r4b-drift-2-cancel",
            target_storage=drive_b2.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )

        drive_a3 = MockDriveV3(permission_id="perm-r4b-A3", user_email="a3@example.com")
        drive_b3 = MockDriveV3(permission_id="perm-r4b-B3", user_email="b3@example.com")
        job3, fids3 = _seed_preview_and_create(
            store,
            repo,
            vault,
            drive_a=drive_a3,
            drive_b=drive_b3,
            files={"cut_drift.json": b'{"stage":"cutover"}'},
            phase_mode="full",
            idem_key="idem-r4b-drift-3",
        )
        copied3 = dam.run_account_migration_job(
            repo,
            job3["id"],
            source_storage=drive_a3.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b3.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert copied3["state"] == "awaiting_cutover"
        cprev3 = dam.preview_migration_cutover(
            repo,
            OWNER,
            job3["id"],
            source_storage=drive_a3.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b3.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert cprev3["can_proceed"] is True

        # Mutate source file AFTER cutover preview -> execute_migration_cutover MUST reject without committing!
        _mutate_mock_file(drive_a3, fids3["cut_drift.json"], b'{"stage":"drifted"}')
        with pytest.raises(APIError) as exc_cut_drift:
            dam.execute_migration_cutover(
                repo,
                OWNER,
                job3["id"],
                preview_id=cprev3["preview_id"],
                confirmed=True,
                idempotency_key="idem-r4b-drift-3-cut",
                source_storage=drive_a3.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b3.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                vault=vault,
            )
        assert exc_cut_drift.value.code == "SOURCE_DRIFTED"
        with store.Session() as s:
            j3 = s.get(DriveAccountMigrationJobRow, job3["id"])
            assert j3.cutover_committed_at is None
            assert j3.state == "awaiting_cutover"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 5. Wrong Account, Cross-Owner Isolation & Physical vs Compute Delegation
# ---------------------------------------------------------------------------


def test_r4b_wrong_account_cross_owner_and_physical_vs_compute_delegation_resolution(
    tmp_path: Path, monkeypatch
):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, stage="phase4")
    try:
        _create_account(repo, "acct-a", "Physical A")
        _create_account(repo, "acct-b", "Physical B")
        # Compute account C delegates Drive to Physical A and has NO physical Drive credential of its own!
        _create_account(repo, "acct-compute", "Compute C", drive_account_id="acct-a", with_drive_cred=False)
        repo.create(
            "files",
            OWNER,
            {"kind": "model_library_storage", "account_id": "acct-a"},
            record_id=hashlib.sha256(f"model-storage:{OWNER}".encode()).hexdigest(),
        )

        # 5a. Physical Drive resolution vs compute delegation resolution stay strictly separate!
        deleg_id, _deleg_alias, _ = drive_usage.resolve_explicit_drive_account(repo, OWNER, "acct-compute")
        assert deleg_id == "acct-a"

        with pytest.raises((APIError, GoogleOAuthError)):
            DriveStorage.for_physical_account(repo, OWNER, "acct-compute")

        # Delegated compute account cannot be used as physical migration source/target
        drive_a = MockDriveV3(permission_id="perm-r4b-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-r4b-B", user_email="b@example.com")
        drive_c = MockDriveV3(permission_id="perm-r4b-C", user_email="c@example.com")
        drive_a.seed_native_layout(OWNER, subdir=SUBDIR)

        with pytest.raises(APIError) as exc_phys_mismatch:
            dam.preview_account_migration(
                repo,
                OWNER,
                source_account_id="acct-a",
                target_account_id="acct-b",
                source_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                vault=vault,
            )
        assert exc_phys_mismatch.value.code == "PHYSICAL_ACCOUNT_CHANGED"

        # Seed valid job (acct-a -> acct-b)
        job, _ = _seed_preview_and_create(
            store,
            repo,
            vault,
            drive_a=drive_a,
            drive_b=drive_b,
            files={"deleg_wf.json": b'{"deleg":true}'},
            phase_mode="full",
            idem_key="idem-r4b-acct",
        )
        job_id = job["id"]

        # 5b. Cross-owner isolation returns 404 NOT_FOUND without mutating job
        with pytest.raises(APIError) as exc_xowner:
            dam.pause_migration_job(store, "other-owner", job_id, idempotency_key="idem-xowner")
        assert exc_xowner.value.code == "NOT_FOUND" and exc_xowner.value.status == 404

        # 5c. Wrong physical account passed to run_account_migration_job -> pauses cleanly with PHYSICAL_ACCOUNT_CHANGED
        paused_wrong = dam.run_account_migration_job(
            repo,
            job_id,
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_c.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            vault=vault,
        )
        assert paused_wrong["state"] == "paused"
        assert paused_wrong["progress"]["pause_reason"] == "PHYSICAL_ACCOUNT_CHANGED"

        # 5d. Wrong physical account passed to resume_migration_job -> rejects with 409 PHYSICAL_ACCOUNT_CHANGED
        with pytest.raises(APIError) as exc_res_wrong:
            dam.resume_migration_job(
                repo,
                OWNER,
                job_id,
                idempotency_key="idem-r4b-res-wrong",
                source_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                vault=vault,
            )
        assert exc_res_wrong.value.code == "PHYSICAL_ACCOUNT_CHANGED"

        # Resume with correct accounts and copy to awaiting_cutover
        resumed = dam.resume_migration_job(
            repo,
            OWNER,
            job_id,
            idempotency_key="idem-r4b-res-ok",
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert resumed["state"] == "queued"

        copied = dam.run_account_migration_job(
            repo,
            job_id,
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert copied["state"] == "awaiting_cutover"

        # 5e. Wrong physical account passed to preview_migration_cutover & execute_migration_cutover -> rejected BEFORE consuming preview!
        with pytest.raises(APIError) as exc_cprev_wrong:
            dam.preview_migration_cutover(
                repo,
                OWNER,
                job_id,
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_c.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                vault=vault,
            )
        assert exc_cprev_wrong.value.code == "PHYSICAL_ACCOUNT_CHANGED"

        cprev = dam.preview_migration_cutover(
            repo,
            OWNER,
            job_id,
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert cprev["can_proceed"] is True

        with pytest.raises(APIError) as exc_cexec_wrong:
            dam.execute_migration_cutover(
                repo,
                OWNER,
                job_id,
                preview_id=cprev["preview_id"],
                confirmed=True,
                idempotency_key="idem-r4b-cut-wrong",
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_c.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                vault=vault,
            )
        assert exc_cexec_wrong.value.code == "PHYSICAL_ACCOUNT_CHANGED"

        # Preview was NOT consumed and job stayed awaiting_cutover -> cutover succeeds with right accounts!
        cut = dam.execute_migration_cutover(
            repo,
            OWNER,
            job_id,
            preview_id=cprev["preview_id"],
            confirmed=True,
            idempotency_key="idem-r4b-cut-ok",
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert cut["state"] == "validating"
        assert cut["cutover_committed_at"] is not None

        # Atomic cutover transaction rebound compute account C's drive_account_id from acct-a -> acct-b!
        comp_after = repo.get("accounts", "acct-compute", OWNER)
        assert comp_after is not None and comp_after["drive_account_id"] == "acct-b"
        deleg_after, _, _ = drive_usage.resolve_explicit_drive_account(repo, OWNER, "acct-compute")
        assert deleg_after == "acct-b"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 6. Default Source Retention (keep) & Confirmed Scoped Permanent Delete Binding
# ---------------------------------------------------------------------------


def test_r4b_default_keep_source_and_scoped_permanent_delete_binding(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, stage="phase4")
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        _create_account(repo, "acct-c", "Target C")
        repo.create(
            "files",
            OWNER,
            {"kind": "model_library_storage", "account_id": "acct-a"},
            record_id=hashlib.sha256(f"model-storage:{OWNER}".encode()).hexdigest(),
        )

        # ---- Part A: Default source_disposition == 'keep' leaves Source A 100% untouched ----
        drive_a1 = MockDriveV3(permission_id="perm-keep-A", user_email="a1@example.com")
        drive_b1 = MockDriveV3(permission_id="perm-keep-B", user_email="b1@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a1, "acct-b": drive_b1})

        job_keep, _ = _seed_preview_and_create(
            store,
            repo,
            vault,
            drive_a=drive_a1,
            drive_b=drive_b1,
            files={"keep_wf.json": b'{"keep":true}'},
            options={"encryption_mode": "preserve"},  # intentionally omit source_disposition!
            phase_mode="full",
            idem_key="idem-r4b-keep",
        )
        assert job_keep["options"]["source_disposition"] == "keep"

        copied_k = dam.run_account_migration_job(
            repo,
            job_keep["id"],
            source_storage=drive_a1.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b1.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert copied_k["state"] == "awaiting_cutover"
        cprev_k = dam.preview_migration_cutover(
            repo,
            OWNER,
            job_keep["id"],
            source_storage=drive_a1.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b1.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        dam.execute_migration_cutover(
            repo,
            OWNER,
            job_keep["id"],
            preview_id=cprev_k["preview_id"],
            confirmed=True,
            idempotency_key="idem-r4b-keep-cut",
            source_storage=drive_a1.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b1.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        dam.validate_migration_job(
            repo,
            OWNER,
            job_keep["id"],
            idempotency_key="idem-r4b-keep-val",
            source_storage=drive_a1.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b1.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        acc_k = dam.accept_migration_job(repo, OWNER, job_keep["id"], idempotency_key="idem-r4b-keep-acc")
        assert acc_k["state"] == "completed"
        assert all(req["method"] == "GET" for req in drive_a1.request_log)

        with pytest.raises(APIError) as exc_keep:
            dam.preview_migration_cleanup(
                repo,
                OWNER,
                job_keep["id"],
                action="source_trash",
                source_storage=drive_a1.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b1.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            )
        assert exc_keep.value.code == "SOURCE_DISPOSITION_KEEP"

        # ---- Part B: Scoped permanent delete strictly bound to (job, physical account, confirmed manifest) ----
        # Reset storage binding to acct-b -> acct-c for a fresh trash_after_verify migration
        drive_src = MockDriveV3(permission_id="perm-perm-B", user_email="src@example.com")
        drive_dst = MockDriveV3(permission_id="perm-perm-C", user_email="dst@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-b": drive_src, "acct-c": drive_dst})

        lay_src = drive_src.seed_native_layout(OWNER, subdir=SUBDIR)
        wf1_id = drive_src.put_file("pdel_1.json", lay_src["workflows"], b'{"pdel":1}', mime="application/json")
        wf2_id = drive_src.put_file("pdel_2.json", lay_src["workflows"], b'{"pdel":2}', mime="application/json")
        unrelated_id = drive_src.put_file(
            "unrelated_trash.json", lay_src["workflows"], b'{"unrelated":true}', mime="application/json"
        )
        # Pre-trash unrelated file directly on Drive (NOT part of migration job!)
        drive_src.files[unrelated_id]["trashed"] = True
        drive_src.files[unrelated_id]["explicitlyTrashed"] = True
        drive_src.files[unrelated_id]["trashedTime"] = "2026-12-20T00:00:00Z"

        prev_p = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-b",
            target_account_id="acct-c",
            options={"encryption_mode": "preserve", "source_disposition": "trash_after_verify"},
            source_storage=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            target_storage=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            vault=vault,
        )
        assert prev_p["can_proceed"] is True
        job_p = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev_p["preview_id"],
            idempotency_key="idem-r4b-pdel-create",
            request_payload={"confirmed": True},
            phase_mode="full",
            vault=vault,
        )
        job_p_id = job_p["id"]

        dam.run_account_migration_job(
            repo,
            job_p_id,
            source_storage=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            target_storage=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            vault=vault,
        )
        cprev_p = dam.preview_migration_cutover(
            repo,
            OWNER,
            job_p_id,
            source_storage=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            target_storage=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            vault=vault,
        )
        dam.execute_migration_cutover(
            repo,
            OWNER,
            job_p_id,
            preview_id=cprev_p["preview_id"],
            confirmed=True,
            idempotency_key="idem-r4b-pdel-cut",
            source_storage=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            target_storage=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            vault=vault,
        )
        dam.validate_migration_job(
            repo,
            OWNER,
            job_p_id,
            idempotency_key="idem-r4b-pdel-val",
            source_storage=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            target_storage=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            vault=vault,
        )
        dam.accept_migration_job(
            repo, OWNER, job_p_id, idempotency_key="idem-r4b-pdel-acc", abandon_source_cleanup=False
        )
        sprev_p = dam.preview_migration_cleanup(
            repo,
            OWNER,
            job_p_id,
            action="source_trash",
            source_storage=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            target_storage=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            vault=vault,
        )
        strash_p = dam.execute_migration_cleanup(
            repo,
            OWNER,
            job_p_id,
            action="source_trash",
            preview_id=sprev_p["preview_id"],
            confirmed=True,
            idempotency_key="idem-r4b-pdel-strash",
            source_storage=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            target_storage=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            vault=vault,
        )
        assert strash_p["trashed_count"] == 2

        # 6a. Scoped permanent delete rejects non-trash_delete action (trash_empty)
        with pytest.raises(APIError) as exc_act:
            drive_storage_governance.preview_cleanup(
                repo,
                OWNER,
                action="trash_empty",
                delete_mode="permanent",
                account_id="acct-b",
                physical_account=True,
                migration_job_id=job_p_id,
                drive=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                target_drive=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            )
        assert exc_act.value.code == "TRASH_SCOPE_RESTRICTED"

        # 6b. Scoped permanent delete rejects wrong physical account (acct-c instead of source acct-b)
        with pytest.raises(APIError) as exc_wrong_acct:
            drive_storage_governance.preview_cleanup(
                repo,
                OWNER,
                action="trash_delete",
                delete_mode="permanent",
                params={"file_ids": [wf1_id]},
                account_id="acct-c",
                physical_account=True,
                migration_job_id=job_p_id,
                drive=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
                target_drive=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            )
        assert exc_wrong_acct.value.code == "TRASH_SCOPE_RESTRICTED"

        # 6c. Scoped permanent delete rejects unrelated trashed file outside confirmed job manifest
        with pytest.raises(APIError) as exc_unrel:
            drive_storage_governance.preview_cleanup(
                repo,
                OWNER,
                action="trash_delete",
                delete_mode="permanent",
                params={"file_ids": [unrelated_id]},
                account_id="acct-b",
                physical_account=True,
                migration_job_id=job_p_id,
                drive=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                target_drive=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            )
        assert exc_unrel.value.code == "TRASH_SCOPE_RESTRICTED"

        # 6d. Scoped permanent delete rejects cross-job ID binding (job_keep paired with job_p's file)
        with pytest.raises(APIError) as exc_xjob:
            drive_storage_governance.preview_cleanup(
                repo,
                OWNER,
                action="trash_delete",
                delete_mode="permanent",
                params={"file_ids": [wf1_id]},
                account_id="acct-b",
                physical_account=True,
                migration_job_id=job_keep["id"],
                drive=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                target_drive=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            )
        assert exc_xjob.value.code == "TRASH_SCOPE_RESTRICTED"

        # 6e. Confirmed scoped permanent delete deletes ONLY selected wf1_id on acct-b; preserves wf2_id, unrelated_id & Target C!
        gprev = drive_storage_governance.preview_cleanup(
            repo,
            OWNER,
            action="trash_delete",
            delete_mode="permanent",
            params={"file_ids": [wf1_id]},
            account_id="acct-b",
            physical_account=True,
            migration_job_id=job_p_id,
            drive=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            target_drive=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
        )
        assert gprev["item_count"] == 1
        assert [c["id"] for c in gprev["samples"]] == [wf1_id]

        grun, gstatus = drive_storage_governance.execute_cleanup(
            repo,
            OWNER,
            preview_id=gprev["preview_id"],
            confirmed=True,
            idempotency_key="idem-r4b-pdel-exec",
            drive=drive_src.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            target_drive=drive_dst.make_physical_drive_storage(repo, OWNER, account_id="acct-c"),
            force_sync=True,
        )
        assert gstatus == 200
        assert grun["state"] == "completed"
        assert drive_src.deleted_calls == [wf1_id]
        assert wf2_id in drive_src.files and drive_src.files[wf2_id]["trashed"] is True
        assert unrelated_id in drive_src.files and drive_src.files[unrelated_id]["trashed"] is True
        assert len(drive_dst.deleted_calls) == 0

        report = dam.build_source_cleanup_report(store, OWNER, job_p_id)
        pdel_ids = {e["old_file_id"] for e in report["permanently_deleted"]}
        quota_ids = {e["old_file_id"] for e in report["still_using_quota"]}
        assert pdel_ids == {wf1_id}
        assert quota_ids == {wf2_id}
        assert unrelated_id not in pdel_ids
    finally:
        store.engine.dispose()
