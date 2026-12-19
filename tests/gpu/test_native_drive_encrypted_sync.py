"""Comprehensive Phase 3c tests for encrypted Colab Drive sync (`native_drive_sync.py` & `native_drive_client.py`).

Covers:
1. Transactional `sync-queue.db` upgrade from legacy v1 schema + pausing unverified legacy jobs + scope boundary enforcement.
2. Encrypted boot hydrate across `workflow`/`user`/`warmup`/`input` (multi-key v1+v2), zero re-upload on first unmodified boot,
   hydrate crash-recovery reconciliation (`hydrate_records`), and blocking scan before hydrate finishes.
3. Encrypted output upload naming (`output/_enc/YYYY-MM/<uuid>.cgsenc`), strict `appProperties` hygiene (no `st_*`/filename),
   embedded WebP thumbnail, dual-track `completed_uploads` attribution, and zero master-key leakage audit.
4. `input_sync_policy=encrypted` (plaintext budget + temp disk precheck + background backfill) vs
   `input_sync_policy=ephemeral` (0 listing/hydrate/backfill/scan/flush/retry + verified local cleanup on drain/stop).
5. Encrypted resumable upload recovery (308/Range resume on `cipher_size`), lost-staging invalidation (never resuming old
   session with new ciphertext), and lost-staging post-commit deduplication via `pregen_file_id`.
6. Online first edit of legacy plaintext (`supersedes`), repeated in-place PATCH preserving `supersedes`, §5.4 coexistence merge,
   external modification conflict detection, and protected conflict copies (no `.conflict-` leaked in Drive names/properties).
7. Encrypted SQLite WAL snapshot upload, disabled-after-enabled dual-read & keep-encrypted semantics,
   `warmup/` explicit delete with legacy-plaintext 409 guard & verified `trash_legacy`, and fail-closed guards.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import socket
import sqlite3
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
from app.gpu import drive_crypto
from app.gpu.native_drive_client import (
    RESUMABLE_CHUNK_GRANULARITY,
    DriveConflictError,
    DriveSecurityError,
    NativeDriveClient,
)
from app.gpu.native_drive_sync import (
    NativeDriveSyncDaemon,
    SyncEncryptionKeyStore,
)

from tests.gpu.mock_drive_v3 import MockDriveV3


class _FakeClock:
    def __init__(self, start: float = 1_766_100_000.0) -> None:  # 2025-12-18 UTC
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeMonotonic:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _disk_usage(free_gb: float, total_gb: float = 200.0):
    free = int(free_gb * 1024**3)
    total = int(total_gb * 1024**3)
    return SimpleNamespace(total=total, used=max(0, total - free), free=free)


def _make_client(
    mock_drive: MockDriveV3,
    owner_folder_id: str,
    *,
    subdir: str = "native-comfy-canary",
    lease_id: str = "lease-enc-3c-001",
    clock: _FakeClock | None = None,
) -> NativeDriveClient:
    clk = clock or _FakeClock()
    return NativeDriveClient(
        client_id=mock_drive.client_id,
        client_secret=mock_drive.client_secret,
        refresh_token=mock_drive.refresh_token,
        owner_folder_id=owner_folder_id,
        native_drive_subdir=subdir,
        access_token="mock-access-token-1",
        expires_at=clk.now + 3600.0,
        lease_id=lease_id,
        clock=clk,
        sleeper=lambda _: None,
        rng=lambda: 0.5,
        urlopen=mock_drive.urlopen,
        use_httpx=False,
    )


def _make_policy_and_keys(
    *,
    keys: dict[str, bytes],
    active_key_id: str | None,
    enabled: bool = True,
    ever_enabled: bool = True,
    input_sync_policy: str = "encrypted",
    policy_version: int = 1,
    subdir: str = "native-comfy-canary",
    scope_digest: str | None = None,
    lease_id: str = "lease-enc-3c-001",
    required_key_ids: list[str] | None = None,
    requires_key_delivery: bool = True,
) -> tuple[dict, SyncEncryptionKeyStore]:
    digest = scope_digest or hashlib.sha256(f'["owner-1","acc-1","{subdir}"]'.encode("utf-8")).hexdigest()
    req_ids = list(required_key_ids) if required_key_ids is not None else sorted(keys.keys())
    policy = {
        "protocol_version": 1,
        "scope_digest": digest,
        "owner_id": "owner-1",
        "drive_account_id": "acc-1",
        "native_drive_subdir": subdir,
        "lease_id": lease_id,
        "enabled": enabled,
        "ever_enabled": ever_enabled,
        "input_sync_policy": input_sync_policy,
        "policy_version": policy_version,
        "active_key_id": active_key_id,
        "required_key_ids": req_ids,
        "delivered_key_ids": sorted(keys.keys()),
        "requires_key_delivery": requires_key_delivery,
    }
    ks = SyncEncryptionKeyStore(policy, keys)
    return policy, ks


def _put_encrypted_file(
    mock_drive: MockDriveV3,
    parent_id: str,
    *,
    mk: bytes,
    cat: str,
    cat_relpath: str,
    plaintext: bytes,
    mime: str = "application/json",
    supersedes: dict | None = None,
    modified: str | None = None,
) -> str:
    extra = {"supersedes": supersedes} if supersedes is not None else None
    ct = drive_crypto.encrypt_bytes(
        plaintext,
        mk=mk,
        cat=cat,
        relpath=cat_relpath,
        mime=mime,
        extra_meta=extra,
    )
    kid = drive_crypto.key_id_hex(mk)
    name = drive_crypto.generate_encrypted_filename()
    props = drive_crypto.build_drive_app_properties(cat, kid)
    return mock_drive.put_file(
        name,
        parent_id,
        ct,
        mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
        app_properties=props,
        modified=modified,
    )


def _assert_no_key_leak(data: bytes | str, keys: list[bytes]) -> None:
    raw = data.encode("utf-8", errors="ignore") if isinstance(data, str) else bytes(data)
    for mk in keys:
        assert mk not in raw, "Raw master key bytes leaked!"
        assert mk.hex().encode("ascii") not in raw, "Hex master key leaked!"
        assert drive_crypto.encode_key_b64url(mk).encode("ascii") not in raw, "Base64url master key leaked!"


def _make_tiny_png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    img = Image.new("RGB", (64, 48), color=(42, 128, 210))
    img.save(buf, format="PNG")
    return buf.getvalue()


def _raw_http_json(
    addr: str,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    payload: dict | None = None,
) -> tuple[int, dict]:
    host, port_str = addr.rsplit(":", 1)
    hdrs = {"Accept": "application/json", "Connection": "close"}
    if headers:
        hdrs.update(headers)
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
        hdrs["Content-Length"] = str(len(body))
    conn = http.client.HTTPConnection(host, int(port_str), timeout=10.0)
    try:
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        return int(resp.status), json.loads(raw.decode("utf-8")) if raw else {}
    finally:
        conn.close()


@pytest.fixture
def allow_loopback_http(monkeypatch: pytest.MonkeyPatch, allow_ipv4_loopback):
    def _create_conn(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None, *, all_errors=False):
        host, port = address
        if host != "127.0.0.1":
            raise AssertionError(f"Offline test forbids non-loopback host: {host!r}")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT and timeout is not None:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(("127.0.0.1", int(port)))
            return sock
        except BaseException:
            sock.close()
            raise

    monkeypatch.setattr(socket, "create_connection", _create_conn)


# ---------------------------------------------------------------------------
# 1. SQLite sync-queue.db transactional upgrade & scope/policy guards (§5.2, §5.3)
# ---------------------------------------------------------------------------


def test_sync_queue_db_transactional_upgrade_and_legacy_job_pause(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")
    root = tmp_path / "root"
    root.mkdir(parents=True)
    db_path = root / "sync-queue.db"

    # Create a legacy v1 sync-queue.db with only original columns & an in-flight plaintext upload job.
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE file_baselines (
            relpath TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            drive_file_id TEXT NOT NULL,
            md5 TEXT NOT NULL,
            size INTEGER NOT NULL,
            remote_modified_time TEXT,
            local_mtime_ns INTEGER NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE upload_jobs (
            job_id TEXT PRIMARY KEY,
            relpath TEXT NOT NULL,
            category TEXT NOT NULL,
            op TEXT NOT NULL,
            local_mtime_ns INTEGER NOT NULL,
            local_size INTEGER NOT NULL,
            local_md5 TEXT NOT NULL,
            expected_file_id TEXT,
            expected_md5 TEXT,
            pregen_file_id TEXT,
            upload_session_uri TEXT,
            confirmed_offset INTEGER NOT NULL DEFAULT 0,
            app_props_json TEXT,
            snapshot_path TEXT,
            prompt_id TEXT,
            state TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            next_retry_at REAL NOT NULL DEFAULT 0,
            last_error TEXT,
            drive_file_id TEXT,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE pregen_id_pool (file_id TEXT PRIMARY KEY, created_at REAL NOT NULL);
        CREATE TABLE completed_uploads (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT UNIQUE NOT NULL,
            lease_id TEXT NOT NULL,
            relpath TEXT NOT NULL,
            relpath_hash TEXT NOT NULL,
            category TEXT NOT NULL,
            drive_file_id TEXT NOT NULL,
            md5 TEXT NOT NULL,
            size INTEGER NOT NULL,
            prompt_id TEXT,
            uploaded_at REAL NOT NULL
        );
        CREATE TABLE input_backfill_queue (
            relpath TEXT PRIMARY KEY,
            drive_file_id TEXT NOT NULL,
            md5 TEXT,
            size INTEGER NOT NULL,
            remote_modified_time TEXT,
            state TEXT NOT NULL,
            sort_order INTEGER NOT NULL DEFAULT 0,
            updated_at REAL NOT NULL
        );
        CREATE TABLE sync_meta (key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_at REAL NOT NULL);
        """
    )
    conn.execute(
        "INSERT INTO file_baselines VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("user/default/workflows/old.json", "user", "fid-old-1", "a" * 32, 128, "2026-12-01T00:00:00Z", 1000, 100.0),
    )
    conn.execute(
        """
        INSERT INTO upload_jobs VALUES (
            'legacy-job-1', 'output/old.png', 'output', 'upload_new',
            2000, 512, 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', NULL, NULL,
            'pregen-legacy-1', 'https://www.googleapis.com/upload/drive/v3/files?upload_id=legacy', 256,
            NULL, NULL, NULL, 'uploading', 1, 0, NULL, NULL, 100.0, 100.0
        )
        """
    )
    conn.commit()
    conn.close()

    mk = drive_crypto.generate_master_key()
    kid = drive_crypto.key_id_hex(mk)
    policy, ks = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
    clk = _FakeClock()
    mono = _FakeMonotonic()

    daemon = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.0,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        encryption_policy=policy,
        key_store=ks,
    )
    try:
        # 1. Legacy plaintext baseline migrated with both local and remote values initialized.
        base = daemon.store.get_baseline("user/default/workflows/old.json")
        assert base is not None
        assert base["local_md5"] == "a" * 32
        assert base["remote_md5"] == "a" * 32
        assert base["local_size"] == 128
        assert base["remote_size"] == 128
        assert base["remote_relpath"] == "user/default/workflows/old.json"
        assert base["encrypted"] == 0

        # 2. Pre-upgrade legacy active job MUST be paused for review, never resumed under new encryption policy.
        job = daemon.store.get_job("legacy-job-1")
        assert job is not None
        assert job["state"] == "paused_review"
        assert daemon.process_one_job(ignore_backoff=True) is False
        assert mock_drive.request_log == []

        # 3. Drain MUST fail-closed while paused_review jobs exist.
        drain_res = daemon.drain(timeout=1.0, wait_open_writes_sec=0.1)
        assert drain_res["drained"] is False
        assert drain_res["reason"] == "paused_review_jobs"

        # 4. Zero master key material anywhere in sync-queue.db or sync-status.json.
        _assert_no_key_leak(db_path.read_bytes(), [mk])
        _assert_no_key_leak((root / "sync-status.json").read_bytes(), [mk])
    finally:
        daemon.stop()

    # 5. Cross-scope queue DB reuse must fail-closed!
    foreign_policy, foreign_ks = _make_policy_and_keys(
        keys={kid: mk},
        active_key_id=kid,
        scope_digest="f" * 64,
    )
    with pytest.raises(DriveSecurityError, match="different encryption scope_digest"):
        NativeDriveSyncDaemon(
            root,
            _make_client(mock_drive, ids["owner"], clock=clk),
            port=0,
            clock=clk,
            monotonic=mono,
            encryption_policy=foreign_policy,
            key_store=foreign_ks,
        )


# ---------------------------------------------------------------------------
# 2. Encrypted boot hydrate, multi-key, zero re-upload & crash recovery (§5.2)
# ---------------------------------------------------------------------------


def test_encrypted_hydrate_zero_reupload_and_crash_recovery(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")

    mk_v1 = drive_crypto.generate_master_key()
    kid_v1 = drive_crypto.key_id_hex(mk_v1)
    mk_v2 = drive_crypto.generate_master_key()
    kid_v2 = drive_crypto.key_id_hex(mk_v2)

    # Create managed encrypted folders on Drive
    enc_wf_dir = mock_drive.mkdir("_enc_workflows", ids["user"])
    enc_user_dir = mock_drive.mkdir("_enc", ids["user"])
    enc_warmup_dir = mock_drive.mkdir("_enc", ids["warmup"])
    enc_input_dir = mock_drive.mkdir("_enc", ids["input"])

    wf_bytes = b'{"nodes": [{"id": 7, "type": "KSampler"}]}'
    tpl_bytes = b'{"templates": ["portrait"]}'
    warmup_bytes = b'{"1": {"class_type": "CheckpointLoaderSimple", "inputs": {}}}'
    input_bytes = _make_tiny_png()

    # Also build a real SQLite DB in user/_enc/
    tmp_db = tmp_path / "seed_plugin.sqlite"
    with sqlite3.connect(str(tmp_db)) as c:
        c.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)")
        c.execute("INSERT INTO kv VALUES ('prompt_preset', 'cinematic')")
        c.commit()
    sqlite_bytes = tmp_db.read_bytes()

    fid_wf = _put_encrypted_file(mock_drive, enc_wf_dir, mk=mk_v1, cat="workflow", cat_relpath="canvas.json", plaintext=wf_bytes)
    fid_tpl = _put_encrypted_file(mock_drive, enc_user_dir, mk=mk_v1, cat="user", cat_relpath="default/comfy.templates.json", plaintext=tpl_bytes)
    fid_db = _put_encrypted_file(mock_drive, enc_user_dir, mk=mk_v1, cat="user", cat_relpath="default/plugin.sqlite", plaintext=sqlite_bytes, mime="application/octet-stream")
    fid_warmup = _put_encrypted_file(mock_drive, enc_warmup_dir, mk=mk_v2, cat="warmup", cat_relpath="api_wf.json", plaintext=warmup_bytes)
    fid_input = _put_encrypted_file(mock_drive, enc_input_dir, mk=mk_v2, cat="input", cat_relpath="ref.png", plaintext=input_bytes, mime="image/png")

    policy, ks = _make_policy_and_keys(keys={kid_v1: mk_v1, kid_v2: mk_v2}, active_key_id=kid_v2)
    clk = _FakeClock()
    mono = _FakeMonotonic()
    root = tmp_path / "root"

    daemon = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.0,
        category_debounce_sec={"output": 0.0, "warmup": 0.0, "user": 0.0, "input": 0.0},
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        disk_usage_fn=lambda _: _disk_usage(80.0),
        encryption_policy=policy,
        key_store=ks,
    )
    try:
        summary = daemon.hydrate(concurrency=2)
        assert summary["user_count"] == 3
        assert summary["warmup_count"] == 1
        assert summary["input_hydrated_count"] == 1

        ws = root / "workspace" / "native-comfy-canary"
        assert (ws / "user" / "default" / "workflows" / "canvas.json").read_bytes() == wf_bytes
        assert (ws / "user" / "default" / "comfy.templates.json").read_bytes() == tpl_bytes
        assert (ws / "user" / "default" / "plugin.sqlite").read_bytes() == sqlite_bytes
        assert (ws / "warmup" / "api_wf.json").read_bytes() == warmup_bytes
        assert (ws / "input" / "ref.png").read_bytes() == input_bytes
        # Managed _enc directories MUST NOT appear in local workspace!
        assert not (ws / "user" / "_enc_workflows").exists()
        assert not (ws / "user" / "_enc").exists()
        assert not (ws / "warmup" / "_enc").exists()
        assert not (ws / "input" / "_enc").exists()

        # Verify split local plaintext vs remote ciphertext baselines
        b_wf = daemon.store.get_baseline("user/default/workflows/canvas.json")
        assert b_wf is not None
        assert b_wf["drive_file_id"] == fid_wf
        assert b_wf["encrypted"] == 1
        assert b_wf["key_id"] == kid_v1
        assert b_wf["local_size"] == len(wf_bytes)
        assert b_wf["remote_size"] > len(wf_bytes)
        assert b_wf["local_md5"] == hashlib.md5(wf_bytes).hexdigest()
        assert b_wf["remote_md5"] == mock_drive.files[fid_wf]["md5Checksum"]
        assert b_wf["remote_relpath"].startswith("user/_enc_workflows/")

        assert daemon.store.get_baseline("user/default/comfy.templates.json")["drive_file_id"] == fid_tpl
        assert daemon.store.get_baseline("user/default/plugin.sqlite")["drive_file_id"] == fid_db
        assert daemon.store.get_baseline("warmup/api_wf.json")["drive_file_id"] == fid_warmup
        assert daemon.store.get_baseline("input/ref.png")["drive_file_id"] == fid_input

        # CRITICAL EXIT CRITERION: First unmodified boot MUST produce 0 workflow/user/warmup/input re-uploads!
        uploads_before = sum(1 for r in mock_drive.request_log if "/upload/drive/v3/files" in r["path"])
        assert daemon.scan_once(bypass_debounce=True) == 0
        mono.advance(5.0)
        assert daemon.scan_once(bypass_debounce=True) == 0
        assert daemon.process_one_job(ignore_backoff=True) is False
        uploads_after = sum(1 for r in mock_drive.request_log if "/upload/drive/v3/files" in r["path"])
        assert uploads_after == uploads_before == 0

        # Simulate crash between local file write and SQLite baseline commit:
        daemon.store.delete_baseline("user/default/workflows/canvas.json")
        daemon.store._conn.execute(
            "UPDATE hydrate_records SET state = 'in_progress' WHERE relpath = ?",
            ("user/default/workflows/canvas.json",),
        )
        daemon.store._conn.commit()
        daemon.store.set_meta("hydrate_state", {"completed": False})
    finally:
        daemon.stop()

    # Restart daemon: scanning MUST be blocked while hydrate_state.completed is False;
    # hydrate() reconciles baseline via hydrate_records without re-downloading canvas.json!
    policy2, ks2 = _make_policy_and_keys(keys={kid_v1: mk_v1, kid_v2: mk_v2}, active_key_id=kid_v2)
    daemon2 = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.0,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        disk_usage_fn=lambda _: _disk_usage(80.0),
        encryption_policy=policy2,
        key_store=ks2,
    )
    try:
        assert daemon2.scan_once(bypass_debounce=True) == 0
        dl_before = sum(
            1
            for r in mock_drive.request_log
            if r["method"] == "GET" and f"/files/{fid_wf}" in r["path"] and "alt=media" in r["path"] and not r["headers"].get("range")
        )
        daemon2.hydrate(concurrency=1)
        dl_after = sum(
            1
            for r in mock_drive.request_log
            if r["method"] == "GET" and f"/files/{fid_wf}" in r["path"] and "alt=media" in r["path"] and not r["headers"].get("range")
        )
        assert dl_after == dl_before  # Reconciled from disk SHA256, zero full re-download!
        assert daemon2.store.get_baseline("user/default/workflows/canvas.json")["drive_file_id"] == fid_wf
        assert daemon2.scan_once(bypass_debounce=True) == 0
    finally:
        daemon2.stop()


# ---------------------------------------------------------------------------
# 3. Encrypted output upload: UUID naming, appProperties hygiene, thumbnail & attribution (§2.3)
# ---------------------------------------------------------------------------


def test_encrypted_output_upload_zero_metadata_leak_and_attribution(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")

    mk = drive_crypto.generate_master_key()
    kid = drive_crypto.key_id_hex(mk)
    policy, ks = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
    clk = _FakeClock()
    mono = _FakeMonotonic()
    root = tmp_path / "root"

    daemon = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], lease_id="lease-attr-777", clock=clk),
        port=0,
        file_settle_sec=0.1,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        encryption_policy=policy,
        key_store=ks,
    )
    try:
        ws = daemon.ensure_local_workspace()
        png_bytes = _make_tiny_png()
        out_path = ws / "output" / "portraits" / "secret_prompt_name_001.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(png_bytes)
        daemon.register_prompt_id("output/portraits/secret_prompt_name_001.png", "prompt-secret-999")

        res = daemon.flush(timeout=5.0)
        assert res["flushed"] is True

        remote_outputs = daemon.client.list_folder("output", recursive=True)
        assert len(remote_outputs) == 1
        item = remote_outputs[0]

        # Strict §2.3 naming & property rules:
        assert item["relpath"].startswith("output/_enc/2025-12/")
        assert item["name"].endswith(".cgsenc")
        assert "secret_prompt_name" not in item["relpath"]
        assert item["mimeType"] == "application/octet-stream"
        props = item["appProperties"]
        assert props == {"cgs_enc": "1", "cgs_cat": "output", "cgs_kid": kid}
        for forbidden in ("st_l", "st_rh", "st_u", "st_p"):
            assert forbidden not in props

        # Full cryptographic verification of uploaded Drive object
        cipher_bytes = mock_drive.get_bytes(item["id"])
        opened, plain = drive_crypto.decrypt_bytes(cipher_bytes, {kid: mk})
        assert plain == png_bytes
        assert opened.metadata.cat == "output"
        assert opened.metadata.relpath == "portraits/secret_prompt_name_001.png"
        assert opened.metadata.mime == "image/png"
        assert opened.thumb_webp is not None and len(opened.thumb_webp) > 0

        # Dual-track attribution via completed_uploads uses logical workspace path + real drive_file_id
        comps = daemon.store.get_completions()
        assert len(comps) == 1
        assert comps[0]["drive_file_id"] == item["id"]
        assert comps[0]["relpath"] == "output/portraits/secret_prompt_name_001.png"
        assert comps[0]["prompt_id"] == "prompt-secret-999"
        assert comps[0]["encrypted"] == 1
        assert comps[0]["key_id"] == kid

        # Staging directory cleaned up after completion & 0700 mode enforced
        assert stat.S_IMODE(os.stat(root / "enc-staging").st_mode) == 0o700
        assert list((root / "enc-staging").iterdir()) == []

        # Zero key leakage across all local persistence & Drive metadata
        _assert_no_key_leak((root / "sync-queue.db").read_bytes(), [mk])
        _assert_no_key_leak((root / "sync-status.json").read_bytes(), [mk])
        _assert_no_key_leak(json.dumps(mock_drive.files), [mk])
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 4. Input policies: `encrypted` vs `ephemeral` (§2.2)
# ---------------------------------------------------------------------------


def test_input_sync_policy_encrypted_budget_and_backfill(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")
    enc_in_dir = mock_drive.mkdir("_enc", ids["input"])

    mk = drive_crypto.generate_master_key()
    kid = drive_crypto.key_id_hex(mk)
    payload_new = b"N" * (600 * 1024)
    payload_mid = b"M" * (600 * 1024)
    payload_old = b"O" * (600 * 1024)

    _put_encrypted_file(mock_drive, enc_in_dir, mk=mk, cat="input", cat_relpath="old.bin", plaintext=payload_old, mime="application/octet-stream", modified="2026-12-10T01:00:00Z")
    _put_encrypted_file(mock_drive, enc_in_dir, mk=mk, cat="input", cat_relpath="mid.bin", plaintext=payload_mid, mime="application/octet-stream", modified="2026-12-11T01:00:00Z")
    _put_encrypted_file(mock_drive, enc_in_dir, mk=mk, cat="input", cat_relpath="new.bin", plaintext=payload_new, mime="application/octet-stream", modified="2026-12-12T01:00:00Z")

    policy, ks = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid, input_sync_policy="encrypted")
    clk = _FakeClock()
    mono = _FakeMonotonic()
    root = tmp_path / "root"

    # Boot budget 1 MiB (fits 1 x 600 KiB newest file); max cap 2 MiB (fits all 3 x 600 KiB = 1.8 MiB plaintext).
    daemon = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        input_hydrate_boot_mb=1,
        input_hydrate_max_mb=2,
        file_settle_sec=0.0,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        disk_usage_fn=lambda _: _disk_usage(50.0),
        encryption_policy=policy,
        key_store=ks,
    )
    try:
        summary = daemon.hydrate(concurrency=1)
        assert summary["input_hydrated_count"] == 1
        assert summary["input_pending_backfill"] == 2
        ws_in = root / "workspace" / "native-comfy-canary" / "input"
        assert (ws_in / "new.bin").read_bytes() == payload_new
        assert not (ws_in / "mid.bin").exists()
        assert not (ws_in / "old.bin").exists()

        # Background backfill decrypts remaining inputs one by one
        assert daemon.backfill_one_input() is True
        assert (ws_in / "mid.bin").read_bytes() == payload_mid
        assert daemon.backfill_one_input() is True
        assert (ws_in / "old.bin").read_bytes() == payload_old
        assert daemon.backfill_one_input() is False

        # Uploading a new local input encrypts into input/_enc/<uuid>.cgsenc
        (ws_in / "fresh_ref.png").write_bytes(_make_tiny_png())
        assert daemon.flush(relpath="input/fresh_ref.png", timeout=5.0)["flushed"] is True
        remote_inputs = daemon.client.list_folder("input", recursive=True)
        assert len(remote_inputs) == 4
        assert all(it["relpath"].startswith("input/_enc/") and it["name"].endswith(".cgsenc") for it in remote_inputs)
    finally:
        daemon.stop()


def test_input_sync_policy_ephemeral_zero_drive_activity_and_cleanup(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")
    enc_in_dir = mock_drive.mkdir("_enc", ids["input"])

    mk = drive_crypto.generate_master_key()
    kid = drive_crypto.key_id_hex(mk)
    remote_in_id = _put_encrypted_file(
        mock_drive,
        enc_in_dir,
        mk=mk,
        cat="input",
        cat_relpath="cloud_only.png",
        plaintext=_make_tiny_png(),
        mime="image/png",
    )

    policy, ks = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid, input_sync_policy="ephemeral")
    clk = _FakeClock()
    mono = _FakeMonotonic()
    root = tmp_path / "root"

    daemon = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.0,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        encryption_policy=policy,
        key_store=ks,
    )
    try:
        # Seed a stale queued input job to verify ephemeral skips old queue retries too!
        daemon.store.enqueue_job(
            relpath="input/stale_queue.png",
            category="input",
            op="upsert",
            local_mtime_ns=1,
            local_size=10,
            local_md5="c" * 32,
            encrypted=True,
            key_id=kid,
            remote_relpath="input/_enc/stale.cgsenc",
        )

        # Hydrate MUST NOT list or download anything from Drive input/!
        summary = daemon.hydrate(concurrency=1)
        assert summary["input_ephemeral"] is True
        assert summary["input_hydrated_count"] == 0
        assert summary["input_paused_reason"] == "ephemeral"
        input_dir_queries = [
            r for r in mock_drive.request_log if ids["input"] in r["path"] or enc_in_dir in r["path"] or remote_in_id in r["path"]
        ]
        assert input_dir_queries == []

        # Create local scratch inputs and verify scan/backfill/flush/recover all ignore input/ completely!
        ws_in = root / "workspace" / "native-comfy-canary" / "input"
        (ws_in / "local_ephemeral.png").write_bytes(b"ephemeral-only-bytes")
        (ws_in / "nested").mkdir()
        (ws_in / "nested" / "sub.txt").write_text("scratch", encoding="utf-8")

        assert daemon.backfill_one_input() is False
        assert daemon.scan_once(bypass_debounce=True) == 0
        flush_in = daemon.flush(relpath="input/local_ephemeral.png", timeout=2.0)
        assert flush_in["flushed"] is True and flush_in["skipped"] is True and flush_in["reason"] == "ephemeral_input"
        assert daemon.process_one_job(ignore_backoff=True) is False
        assert daemon.recover_incomplete_jobs()["checked"] == 0

        # Still ZERO requests touching Drive input/ and cloud input remains untouched!
        assert len(mock_drive.children(enc_in_dir)) == 1
        assert mock_drive.files[remote_in_id]["trashed"] is False

        # Drain & stop MUST clean and verify local input/ is empty (§2.2)!
        drain_res = daemon.drain(timeout=2.0, wait_open_writes_sec=0.1)
        assert drain_res["drained"] is True
    finally:
        daemon.stop()

    ws_in = root / "workspace" / "native-comfy-canary" / "input"
    assert list(ws_in.iterdir()) == []


# ---------------------------------------------------------------------------
# 5. Encrypted resumable upload & lost-staging recovery (§5.3)
# ---------------------------------------------------------------------------


def test_encrypted_resumable_upload_and_lost_staging_recovery(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True, strict_chunk_alignment=True)
    ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")

    mk = drive_crypto.generate_master_key()
    kid = drive_crypto.key_id_hex(mk)
    clk = _FakeClock()
    mono = _FakeMonotonic()
    root = tmp_path / "root"

    payload_bytes = os.urandom(RESUMABLE_CHUNK_GRANULARITY * 2 + 12345)

    # --- Subcase A: Normal crash mid-resumable chunked upload -> resumes SAME staged ciphertext ---
    policy1, ks1 = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
    client1 = _make_client(mock_drive, ids["owner"], clock=clk)
    daemon1 = NativeDriveSyncDaemon(
        root,
        client1,
        port=0,
        file_settle_sec=0.0,
        media_settle_sec=0.0,
        upload_chunk_bytes=RESUMABLE_CHUNK_GRANULARITY,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        encryption_policy=policy1,
        key_store=ks1,
    )
    ws = daemon1.ensure_local_workspace()
    clip = ws / "output" / "clip_resume.mp4"
    clip.write_bytes(payload_bytes)
    assert daemon1.scan_once(bypass_debounce=True) == 1
    job = daemon1.store.list_due_jobs(clk.now)[0]
    job_id = job["job_id"]
    pregen_id = daemon1.store.allocate_pregen_id_for_job(job_id, client1.generate_ids)
    staged_path, sealed = daemon1._seal_local_file(
        clip, container_cat="output", cat_relpath="clip_resume.mp4", mk=mk, job_prefix="stage"
    )
    remote_rel = job["remote_relpath"]
    daemon1.store.mark_job_staged(
        job_id,
        staged_cipher_path=str(staged_path),
        cipher_md5=sealed.cipher_md5,
        cipher_size=sealed.cipher_size,
        plain_sha256=sealed.metadata.plain_sha256,
        remote_relpath=remote_rel,
        key_id=kid,
    )

    # Send ONLY chunk 1 (256 KiB) of the staged ciphertext, then crash!
    parent_rel, fname = remote_rel.rsplit("/", 1)
    parent_id = client1.ensure_folder(parent_rel)
    session_uri = client1._initiate_resumable_session(
        method="POST",
        url="https://www.googleapis.com/upload/drive/v3/files",
        metadata={
            "id": pregen_id,
            "name": fname,
            "parents": [parent_id],
            "mimeType": "application/octet-stream",
            "appProperties": drive_crypto.build_drive_app_properties("output", kid),
        },
        mime_type="application/octet-stream",
        total_size=sealed.cipher_size,
    )
    chunk1 = staged_path.read_bytes()[:RESUMABLE_CHUNK_GRANULARITY]
    resp = client1._authed_request(
        "PUT",
        session_uri,
        headers={
            "Content-Type": "application/octet-stream",
            "Content-Length": str(len(chunk1)),
            "Content-Range": f"bytes 0-{len(chunk1) - 1}/{sealed.cipher_size}",
        },
        body=chunk1,
        retryable=False,
    )
    assert resp.status_code == 308
    daemon1.store.mark_job_uploading(job_id, session_uri, confirmed_offset=0)
    daemon1.store.close()

    # Restart daemon2 with intact staged ciphertext -> probes 308/Range, resumes from 256 KiB!
    policy2, ks2 = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
    daemon2 = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.0,
        upload_chunk_bytes=RESUMABLE_CHUNK_GRANULARITY,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        encryption_policy=policy2,
        key_store=ks2,
    )
    try:
        rec = daemon2.recover_incomplete_jobs()
        assert rec["resumed"] == 1
        assert daemon2.store.get_job(job_id)["confirmed_offset"] == RESUMABLE_CHUNK_GRANULARITY
        assert daemon2.process_one_job(ignore_backoff=True) is True
        assert daemon2.store.get_job(job_id)["state"] == "completed"
        assert mock_drive.files[pregen_id]["md5Checksum"] == sealed.cipher_md5
        _, plain = drive_crypto.decrypt_bytes(mock_drive.get_bytes(pregen_id), {kid: mk})
        assert plain == payload_bytes
    finally:
        daemon2.stop()

    # --- Subcase B: Staged ciphertext LOST mid-upload -> MUST invalidate old session & re-seal from 0 ---
    root_b = tmp_path / "root_b"
    policy_b1, ks_b1 = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
    client_b1 = _make_client(mock_drive, ids["owner"], clock=clk)
    daemon_b1 = NativeDriveSyncDaemon(
        root_b,
        client_b1,
        port=0,
        file_settle_sec=0.0,
        media_settle_sec=0.0,
        upload_chunk_bytes=RESUMABLE_CHUNK_GRANULARITY,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        encryption_policy=policy_b1,
        key_store=ks_b1,
    )
    ws_b = daemon_b1.ensure_local_workspace()
    clip_b = ws_b / "output" / "clip_lost_stage.mp4"
    clip_b.write_bytes(payload_bytes)
    assert daemon_b1.scan_once(bypass_debounce=True) == 1
    job_b = daemon_b1.store.list_due_jobs(clk.now)[0]
    job_b_id = job_b["job_id"]
    pregen_b = daemon_b1.store.allocate_pregen_id_for_job(job_b_id, client_b1.generate_ids)
    staged_b, sealed_b = daemon_b1._seal_local_file(
        clip_b, container_cat="output", cat_relpath="clip_lost_stage.mp4", mk=mk, job_prefix="stage"
    )
    remote_rel_b = job_b["remote_relpath"]
    daemon_b1.store.mark_job_staged(
        job_b_id,
        staged_cipher_path=str(staged_b),
        cipher_md5=sealed_b.cipher_md5,
        cipher_size=sealed_b.cipher_size,
        plain_sha256=sealed_b.metadata.plain_sha256,
        remote_relpath=remote_rel_b,
        key_id=kid,
    )
    p_rel_b, fname_b = remote_rel_b.rsplit("/", 1)
    p_id_b = client_b1.ensure_folder(p_rel_b)
    old_session_uri = client_b1._initiate_resumable_session(
        method="POST",
        url="https://www.googleapis.com/upload/drive/v3/files",
        metadata={
            "id": pregen_b,
            "name": fname_b,
            "parents": [p_id_b],
            "mimeType": "application/octet-stream",
            "appProperties": drive_crypto.build_drive_app_properties("output", kid),
        },
        mime_type="application/octet-stream",
        total_size=sealed_b.cipher_size,
    )
    c1_b = staged_b.read_bytes()[:RESUMABLE_CHUNK_GRANULARITY]
    resp_b = client_b1._authed_request(
        "PUT",
        old_session_uri,
        headers={
            "Content-Type": "application/octet-stream",
            "Content-Length": str(len(c1_b)),
            "Content-Range": f"bytes 0-{len(c1_b) - 1}/{sealed_b.cipher_size}",
        },
        body=c1_b,
        retryable=False,
    )
    assert resp_b.status_code == 308
    daemon_b1.store.mark_job_uploading(job_b_id, old_session_uri, confirmed_offset=RESUMABLE_CHUNK_GRANULARITY)
    # Delete staged file before crash!
    staged_b.unlink()
    daemon_b1.store.close()

    old_upload_id = old_session_uri.split("upload_id=", 1)[1]
    policy_b2, ks_b2 = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
    daemon_b2 = NativeDriveSyncDaemon(
        root_b,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.0,
        upload_chunk_bytes=RESUMABLE_CHUNK_GRANULARITY,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        encryption_policy=policy_b2,
        key_store=ks_b2,
    )
    try:
        rec_b = daemon_b2.recover_incomplete_jobs()
        assert rec_b["reset_lost_staging"] == 1
        reset_job = daemon_b2.store.get_job(job_b_id)
        assert reset_job["upload_session_uri"] is None
        assert reset_job["confirmed_offset"] == 0
        assert reset_job["staged_cipher_path"] is None

        # Execute job: MUST start brand-new session from offset 0 (never touch old_upload_id!)
        req_count_before = len(mock_drive.request_log)
        assert daemon_b2.process_one_job(ignore_backoff=True) is True
        new_reqs = mock_drive.request_log[req_count_before:]
        assert not any(old_upload_id in r["path"] for r in new_reqs)

        assert daemon_b2.store.get_job(job_b_id)["state"] == "completed"
        # Fresh ciphertext (different md5 because fresh FK/salt/nonce), valid decryption!
        assert mock_drive.files[pregen_b]["md5Checksum"] != sealed_b.cipher_md5
        _, plain_b = drive_crypto.decrypt_bytes(mock_drive.get_bytes(pregen_b), {kid: mk})
        assert plain_b == payload_bytes
    finally:
        daemon_b2.stop()

    # --- Subcase C: Staged file deleted AFTER Drive already committed pregen_file_id -> zero duplicate upload ---
    root_c = tmp_path / "root_c"
    policy_c1, ks_c1 = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
    client_c1 = _make_client(mock_drive, ids["owner"], clock=clk)
    daemon_c1 = NativeDriveSyncDaemon(
        root_c,
        client_c1,
        port=0,
        file_settle_sec=0.0,
        media_settle_sec=0.0,
        clock=clk,
        monotonic=mono,
        encryption_policy=policy_c1,
        key_store=ks_c1,
    )
    ws_c = daemon_c1.ensure_local_workspace()
    clip_c = ws_c / "output" / "clip_already_landed.mp4"
    clip_c.write_bytes(payload_bytes)
    assert daemon_c1.scan_once(bypass_debounce=True) == 1
    job_c = daemon_c1.store.list_due_jobs(clk.now)[0]
    job_c_id = job_c["job_id"]
    pregen_c = daemon_c1.store.allocate_pregen_id_for_job(job_c_id, client_c1.generate_ids)
    staged_c, sealed_c = daemon_c1._seal_local_file(
        clip_c, container_cat="output", cat_relpath="clip_already_landed.mp4", mk=mk, job_prefix="stage"
    )
    remote_rel_c = job_c["remote_relpath"]
    daemon_c1.store.mark_job_staged(
        job_c_id,
        staged_cipher_path=str(staged_c),
        cipher_md5=sealed_c.cipher_md5,
        cipher_size=sealed_c.cipher_size,
        plain_sha256=sealed_c.metadata.plain_sha256,
        remote_relpath=remote_rel_c,
        key_id=kid,
    )
    # Complete upload on Drive wire, then delete staging & crash BEFORE SQLite marks completed!
    client_c1.upload_new_immutable(
        remote_rel_c,
        staged_c,
        pregen_id=pregen_c,
        app_props=drive_crypto.build_drive_app_properties("output", kid),
        mime_type="application/octet-stream",
    )
    staged_c.unlink()
    daemon_c1.store.close()

    uploads_before_c = sum(1 for r in mock_drive.request_log if "/upload/drive/v3/files" in r["path"])
    policy_c2, ks_c2 = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
    daemon_c2 = NativeDriveSyncDaemon(
        root_c,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.0,
        clock=clk,
        monotonic=mono,
        encryption_policy=policy_c2,
        key_store=ks_c2,
    )
    try:
        rec_c = daemon_c2.recover_incomplete_jobs()
        assert rec_c["already_completed"] == 1
        assert daemon_c2.store.get_job(job_c_id)["state"] == "completed"
        uploads_after_c = sum(1 for r in mock_drive.request_log if "/upload/drive/v3/files" in r["path"])
        assert uploads_after_c == uploads_before_c
    finally:
        daemon_c2.stop()


# ---------------------------------------------------------------------------
# 6. Online supersedes, in-place PATCH, coexistence merge & protected conflict copy (§5.4)
# ---------------------------------------------------------------------------


def test_online_supersedes_coexistence_merge_and_protected_conflict_copy(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")

    # Seed legacy plaintext workflow on Drive
    legacy_bytes = b'{"nodes": [{"id": 1, "title": "v1-plain"}]}'
    legacy_fid = mock_drive.put_file("legacy.json", ids["workflows"], legacy_bytes, mime="application/json")

    mk = drive_crypto.generate_master_key()
    kid = drive_crypto.key_id_hex(mk)
    clk = _FakeClock()
    mono = _FakeMonotonic()
    root = tmp_path / "root"

    policy, ks = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
    daemon = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.0,
        category_debounce_sec={"output": 0.0, "warmup": 0.0, "user": 0.0, "input": 0.0},
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        encryption_policy=policy,
        key_store=ks,
    )
    try:
        daemon.hydrate(concurrency=1)
        wf_local = root / "workspace" / "native-comfy-canary" / "user" / "default" / "workflows" / "legacy.json"
        assert wf_local.read_bytes() == legacy_bytes

        # 1. Online first edit of legacy plaintext -> creates NEW ciphertext with supersedes, leaves legacy untouched!
        v2_bytes = b'{"nodes": [{"id": 1, "title": "v2-encrypted"}]}'
        wf_local.write_bytes(v2_bytes)
        assert daemon.flush(relpath="user/default/workflows/legacy.json", timeout=5.0)["flushed"] is True

        assert mock_drive.files[legacy_fid]["trashed"] is False
        assert mock_drive.get_bytes(legacy_fid) == legacy_bytes

        base1 = daemon.store.get_baseline("user/default/workflows/legacy.json")
        assert base1["encrypted"] == 1
        enc_fid = base1["drive_file_id"]
        assert enc_fid != legacy_fid
        assert base1["remote_relpath"].startswith("user/_enc_workflows/")

        opened1, plain1 = drive_crypto.decrypt_bytes(mock_drive.get_bytes(enc_fid), {kid: mk})
        assert plain1 == v2_bytes
        sup1 = opened1.metadata.raw.get("supersedes")
        assert isinstance(sup1, dict)
        assert sup1["file_id"] == legacy_fid
        assert sup1["relpath"] == "legacy.json"
        assert sup1["category"] == "workflow"
        assert sup1["scope_digest"] == policy["scope_digest"]
        assert sup1["md5"] == hashlib.md5(legacy_bytes).hexdigest()

        # 2. Second edit -> in-place PATCH on SAME enc_fid, fresh FK/salt/nonce, supersedes preserved!
        v3_bytes = b'{"nodes": [{"id": 1, "title": "v3-patched"}]}'
        wf_local.write_bytes(v3_bytes)
        assert daemon.flush(relpath="user/default/workflows/legacy.json", timeout=5.0)["flushed"] is True
        base2 = daemon.store.get_baseline("user/default/workflows/legacy.json")
        assert base2["drive_file_id"] == enc_fid
        opened2, plain2 = drive_crypto.decrypt_bytes(mock_drive.get_bytes(enc_fid), {kid: mk})
        assert plain2 == v3_bytes
        assert opened2.header.salt != opened1.header.salt
        assert opened2.metadata.raw.get("supersedes") == sup1

        # 3. A fresh session now sees headRevisionId for the original v= proof.
        assert sup1["remote_version"].startswith("v=")
        mock_drive.files[legacy_fid].update(headRevisionId="plain-rev-1", version="2")
        root2 = tmp_path / "root2"
        p2, ks2 = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
        daemon2 = NativeDriveSyncDaemon(
            root2,
            _make_client(mock_drive, ids["owner"], clock=clk),
            port=0,
            file_settle_sec=0.0,
            clock=clk,
            monotonic=mono,
            encryption_policy=p2,
            key_store=ks2,
        )
        try:
            daemon2.hydrate(concurrency=1)
            wf_local2 = root2 / "workspace" / "native-comfy-canary" / "user" / "default" / "workflows" / "legacy.json"
            assert wf_local2.read_bytes() == v3_bytes
            assert daemon2.scan_once(bypass_debounce=True) == 0
        finally:
            daemon2.stop()

        # 4. Remote drift on encrypted workflow -> preserves remote untouched & creates PROTECTED conflict copy!
        remote_edit_bytes = b'{"nodes": [{"id": 99, "title": "remote-offline-edit"}]}'
        remote_ct = drive_crypto.encrypt_bytes(
            remote_edit_bytes, mk=mk, cat="workflow", relpath="legacy.json", mime="application/json"
        )
        mock_drive.content[enc_fid] = remote_ct
        mock_drive.files[enc_fid]["md5Checksum"] = hashlib.md5(remote_ct).hexdigest()
        mock_drive.files[enc_fid]["size"] = str(len(remote_ct))
        mock_drive.files[enc_fid]["version"] = "99"

        local_conflict_bytes = b'{"nodes": [{"id": 77, "title": "local-colab-edit"}]}'
        wf_local.write_bytes(local_conflict_bytes)
        assert daemon.flush(relpath="user/default/workflows/legacy.json", timeout=5.0)["flushed"] is True

        # Remote original untouched!
        assert mock_drive.get_bytes(enc_fid) == remote_ct
        enc_wfs = daemon.client.list_folder("user/_enc_workflows", recursive=False)
        assert len(enc_wfs) == 2
        conflict_obj = next(it for it in enc_wfs if it["id"] != enc_fid)
        # NO `.conflict-` leaked in Drive filename or appProperties!
        assert ".conflict-" not in conflict_obj["name"]
        assert conflict_obj["name"].endswith(".cgsenc")
        assert conflict_obj["appProperties"] == {"cgs_enc": "1", "cgs_cat": "workflow", "cgs_kid": kid}
        c_opened, c_plain = drive_crypto.decrypt_bytes(mock_drive.get_bytes(conflict_obj["id"]), {kid: mk})
        assert c_plain == local_conflict_bytes
        assert c_opened.metadata.relpath.startswith("legacy.conflict-") and c_opened.metadata.relpath.endswith(".json")
        assert daemon.get_status()["conflict_copies"] == 1
        # No infinite conflict loop!
        mono.advance(5.0)
        assert daemon.scan_once(bypass_debounce=True) == 0

        # 5. External modification of legacy plaintext breaks supersedes proof -> hydrate MUST fail-closed with 409!
        mock_drive.content[legacy_fid] = b'{"nodes": [{"id": 1, "title": "externally-tampered-plain"}]}'
        mock_drive.files[legacy_fid]["md5Checksum"] = hashlib.md5(mock_drive.content[legacy_fid]).hexdigest()
        mock_drive.files[legacy_fid]["size"] = str(len(mock_drive.content[legacy_fid]))
        mock_drive.files[legacy_fid]["version"] = "5"

        root3 = tmp_path / "root3"
        p3, ks3 = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
        daemon3 = NativeDriveSyncDaemon(
            root3,
            _make_client(mock_drive, ids["owner"], clock=clk),
            port=0,
            clock=clk,
            monotonic=mono,
            encryption_policy=p3,
            key_store=ks3,
        )
        try:
            with pytest.raises(DriveConflictError, match="coexistence conflict"):
                daemon3.hydrate(concurrency=1)
        finally:
            daemon3.stop()
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 7. SQLite snapshot, disabled-after-enabled, warmup delete & fail-closed guards
# ---------------------------------------------------------------------------


def test_sqlite_encrypted_snapshot_disabled_mode_warmup_delete_and_fail_closed(
    tmp_path: Path,
    allow_loopback_http,
):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")

    mk = drive_crypto.generate_master_key()
    kid = drive_crypto.key_id_hex(mk)
    clk = _FakeClock()
    mono = _FakeMonotonic()

    # A) Unknown input_sync_policy fails closed!
    bad_policy, bad_ks = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid, input_sync_policy="unknown_mode")
    with pytest.raises(DriveSecurityError, match="Unknown or missing input_sync_policy"):
        NativeDriveSyncDaemon(
            tmp_path / "bad_pol",
            _make_client(mock_drive, ids["owner"], clock=clk),
            port=0,
            encryption_policy=bad_policy,
            key_store=bad_ks,
        )

    # B) Encrypted objects on Drive without keys MUST fail closed (never plaintext fallback)!
    enc_wf_dir = mock_drive.mkdir("_enc_workflows", ids["user"])
    enc_wf_fid = _put_encrypted_file(
        mock_drive,
        enc_wf_dir,
        mk=mk,
        cat="workflow",
        cat_relpath="protected.json",
        plaintext=b'{"v": 1}',
    )
    plain_daemon = NativeDriveSyncDaemon(
        tmp_path / "no_key",
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        clock=clk,
        monotonic=mono,
    )
    try:
        with pytest.raises(DriveSecurityError, match="without decryption keys"):
            plain_daemon.hydrate(concurrency=1)
    finally:
        plain_daemon.stop()

    # C) Disabled-after-enabled: existing encrypted workflow stays encrypted on edit; new files write plaintext!
    dis_policy, dis_ks = _make_policy_and_keys(
        keys={kid: mk},
        active_key_id=kid,
        enabled=False,
        ever_enabled=True,
        requires_key_delivery=True,
    )
    dis_root = tmp_path / "disabled_mode"
    dis_daemon = NativeDriveSyncDaemon(
        dis_root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.0,
        category_debounce_sec={"output": 0.0, "warmup": 0.0, "user": 0.0, "input": 0.0},
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        encryption_policy=dis_policy,
        key_store=dis_ks,
    )
    try:
        dis_daemon.hydrate(concurrency=1)
        ws_d = dis_root / "workspace" / "native-comfy-canary"
        # Edit existing encrypted workflow -> MUST remain encrypted on same enc_wf_fid!
        (ws_d / "user" / "default" / "workflows" / "protected.json").write_bytes(b'{"v": 2}')
        # Create brand-new independent output -> writes plaintext!
        (ws_d / "output" / "plain_after_disable.txt").write_bytes(b"plain-ok")
        assert dis_daemon.flush(timeout=5.0)["flushed"] is True

        _, dec_wf = drive_crypto.decrypt_bytes(mock_drive.get_bytes(enc_wf_fid), {kid: mk})
        assert dec_wf == b'{"v": 2}'
        plain_out = dis_daemon.client.find_file("output/plain_after_disable.txt")
        assert plain_out is not None
        assert mock_drive.get_bytes(plain_out["id"]) == b"plain-ok"
    finally:
        dis_daemon.stop()

    # D) SQLite WAL encrypted snapshot + warmup explicit delete (409 on unresolved legacy, 200 on verified trash_legacy)
    enc_root = tmp_path / "enc_full"
    enc_policy, enc_ks = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
    enc_daemon = NativeDriveSyncDaemon(
        enc_root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.0,
        category_debounce_sec={"output": 0.0, "warmup": 0.0, "user": 0.0, "input": 0.0},
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        encryption_policy=enc_policy,
        key_store=enc_ks,
    )
    # Seed a legacy plaintext warmup file on Drive
    legacy_warmup_bytes = b'{"1": {"class_type": "Old"}}'
    legacy_warmup_fid = mock_drive.put_file("sup_api.json", ids["warmup"], legacy_warmup_bytes, mime="application/json")
    try:
        enc_daemon.hydrate(concurrency=1)
        addr = enc_daemon.start(run_recovery=False, start_worker=False)
        headers = {"Authorization": f"Bearer {enc_daemon.sync_token}"}
        ws_e = enc_root / "workspace" / "native-comfy-canary"

        # SQLite WAL snapshot encrypted into user/_enc/
        db_file = ws_e / "user" / "default" / "live_state.sqlite"
        db_file.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(db_file)) as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
            c.execute("INSERT INTO items VALUES (1, 'secret-row')")
            c.commit()
        assert enc_daemon.flush(relpath="user/default/live_state.sqlite", timeout=5.0)["flushed"] is True
        db_base = enc_daemon.store.get_baseline("user/default/live_state.sqlite")
        assert db_base["encrypted"] == 1
        assert db_base["remote_relpath"].startswith("user/_enc/")
        _, dec_db_bytes = drive_crypto.decrypt_bytes(mock_drive.get_bytes(db_base["drive_file_id"]), {kid: mk})
        restored_db = tmp_path / "restored.sqlite"
        restored_db.write_bytes(dec_db_bytes)
        with sqlite3.connect(str(restored_db)) as c:
            assert c.execute("SELECT name FROM items").fetchall() == [("secret-row",)]

        # Modify legacy warmup -> creates superseding encrypted warmup in warmup/_enc/
        (ws_e / "warmup" / "sup_api.json").write_bytes(b'{"1": {"class_type": "New"}}')
        assert enc_daemon.flush(relpath="warmup/sup_api.json", timeout=5.0)["flushed"] is True
        w_base = enc_daemon.store.get_baseline("warmup/sup_api.json")
        assert w_base["encrypted"] == 1
        enc_w_fid = w_base["drive_file_id"]

        # POST /delete WITHOUT trash_legacy -> HTTP 409 because legacy plaintext still exists at same path!
        code_409, body_409 = _raw_http_json(
            addr,
            "POST",
            "/delete",
            headers=headers,
            payload={"category": "warmup", "relpath": "warmup/sup_api.json"},
        )
        assert code_409 == 409, body_409
        assert mock_drive.files[enc_w_fid]["trashed"] is False
        assert mock_drive.files[legacy_warmup_fid]["trashed"] is False

        # POST /delete WITH trash_legacy=True -> HTTP 200, BOTH encrypted & verified superseded legacy trashed!
        code_200, body_200 = _raw_http_json(
            addr,
            "POST",
            "/delete",
            headers=headers,
            payload={"category": "warmup", "relpath": "warmup/sup_api.json", "trash_legacy": True},
        )
        assert code_200 == 200, body_200
        assert set(body_200["trashed_file_ids"]) == {enc_w_fid, legacy_warmup_fid}
        assert mock_drive.files[enc_w_fid]["trashed"] is True
        assert mock_drive.files[legacy_warmup_fid]["trashed"] is True
        assert not (ws_e / "warmup" / "sup_api.json").exists()
    finally:
        enc_daemon.stop()

    # E) Legacy X25519 experimental file on Drive MUST be isolated (fail-closed, never restored as plaintext)
    mock_drive_x = MockDriveV3(enforce_auth=True)
    ids_x = mock_drive_x.seed_native_layout("owner-1", subdir="native-comfy-canary")
    enc_wf_x = mock_drive_x.mkdir("_enc_workflows", ids_x["user"])
    mock_drive_x.put_file(
        "legacy.cgsenc",
        enc_wf_x,
        b'{"scheme":"x25519-aes256gcm-v1","ephemeral_pubkey":"abc"}',
        mime="application/octet-stream",
    )
    px, ksx = _make_policy_and_keys(keys={kid: mk}, active_key_id=kid)
    dx = NativeDriveSyncDaemon(
        tmp_path / "x25519",
        _make_client(mock_drive_x, ids_x["owner"], clock=clk),
        port=0,
        encryption_policy=px,
        key_store=ksx,
    )
    try:
        with pytest.raises(DriveSecurityError, match="legacy_x25519"):
            dx.hydrate(concurrency=1)
    finally:
        dx.stop()
