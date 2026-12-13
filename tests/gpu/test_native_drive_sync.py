"""Unit and integration tests for Phase 3: Native Drive API sync daemon (`native_drive_sync.py`)
and `native_models.py` workspace/5573 integration.
"""

from __future__ import annotations

import ast
import hashlib
import http.client
import json
import os
import socket
import sqlite3
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from app.gpu import mcp, native_models
from app.gpu.native_drive_client import (
    RESUMABLE_CHUNK_GRANULARITY,
    NativeDriveClient,
)
from app.gpu.native_drive_sync import (
    NativeDriveSyncDaemon,
    SyncQueueStore,
    create_sqlite_snapshot,
    ensure_sync_token,
    read_sync_token,
    request_sync_control,
    scan_open_writes,
)

from tests.gpu.mock_drive_v3 import MockDriveV3

SYNC_MODULE_PATH = Path(__file__).resolve().parents[2] / "api" / "app" / "gpu" / "native_drive_sync.py"
CLIENT_MODULE_PATH = Path(__file__).resolve().parents[2] / "api" / "app" / "gpu" / "native_drive_client.py"


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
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


def _make_client(
    mock_drive: MockDriveV3,
    owner_folder_id: str,
    *,
    subdir: str = "native-comfy",
    lease_id: str = "lease-sync-test-001",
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


def _disk_usage(free_gb: float, total_gb: float = 200.0):
    free = int(free_gb * 1024**3)
    total = int(total_gb * 1024**3)
    return SimpleNamespace(total=total, used=max(0, total - free), free=free)


def _make_fake_proc_open_fd(
    proc_root: Path,
    pid: int,
    fd_num: int,
    target_path: Path,
    *,
    flags_octal: str,
) -> None:
    fd_dir = proc_root / str(pid) / "fd"
    fdinfo_dir = proc_root / str(pid) / "fdinfo"
    fd_dir.mkdir(parents=True, exist_ok=True)
    fdinfo_dir.mkdir(parents=True, exist_ok=True)
    link = fd_dir / str(fd_num)
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(target_path)
    (fdinfo_dir / str(fd_num)).write_text(f"pos:\t0\nflags:\t{flags_octal}\nmnt_id:\t42\n", encoding="utf-8")


@pytest.fixture
def allow_loopback_http(monkeypatch: pytest.MonkeyPatch, allow_ipv4_loopback):
    """Allow `socket.create_connection` strictly to 127.0.0.1 (delegating through allow_ipv4_loopback)."""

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


# ---------------------------------------------------------------------------
# 1. Pure stdlib & standalone Colab VM import + bootstrap delivery
# ---------------------------------------------------------------------------


def test_pure_stdlib_top_level_imports():
    """Module-level imports in native_drive_sync.py must be pure Python stdlib (+ sibling client)."""
    tree = ast.parse(SYNC_MODULE_PATH.read_text(encoding="utf-8"))
    top_level_modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_modules.add(node.module.split(".")[0])
    non_stdlib = top_level_modules - set(sys.stdlib_module_names)
    assert not non_stdlib, f"Non-stdlib top-level imports found: {sorted(non_stdlib)}"


def test_standalone_import_without_site_packages(tmp_path: Path):
    """native_drive_sync.py + native_drive_client.py must import cleanly under `python -S`."""
    (tmp_path / "native_drive_client.py").write_bytes(CLIENT_MODULE_PATH.read_bytes())
    (tmp_path / "native_drive_sync.py").write_bytes(SYNC_MODULE_PATH.read_bytes())
    script = (
        f"import sys; sys.path.insert(0, {str(tmp_path)!r}); "
        f"import native_drive_sync as m; "
        f"assert hasattr(m, 'NativeDriveSyncDaemon') and hasattr(m, 'SyncQueueStore')"
    )
    proc = subprocess.run([sys.executable, "-S", "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Standalone -S import failed: {proc.stderr}"


def test_mcp_bootstrap_delivers_native_drive_sync():
    payload = {
        "snapshot": {"native_comfy": True, "manifest": {"comfy_commit": "abc123"}},
        "native_secrets": {"model_storage_mode": "local"},
    }
    script = mcp.build_bootstrap_code(str(uuid.uuid4()), payload, worker_source="# worker\n")
    assert "native_drive_sync.py" in script
    assert "native_drive_client.py" in script


# ---------------------------------------------------------------------------
# 2. Token security & SQLite WAL schema / permissions
# ---------------------------------------------------------------------------


def test_sync_token_and_sqlite_wal_permissions(tmp_path: Path):
    token = ensure_sync_token(tmp_path)
    assert len(token) == 64  # 256-bit hex
    assert read_sync_token(tmp_path) == token
    assert ensure_sync_token(tmp_path) == token  # idempotent
    assert stat.S_IMODE(os.stat(tmp_path / "sync-token").st_mode) == 0o600

    store = SyncQueueStore(tmp_path / "sync-queue.db")
    try:
        mode = stat.S_IMODE(os.stat(tmp_path / "sync-queue.db").st_mode)
        assert mode == 0o600
        jmode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(jmode).lower() == "wal"
        tables = {
            r[0]
            for r in store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {"file_baselines", "upload_jobs", "pregen_id_pool", "completed_uploads", "input_backfill_queue"} <= tables
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Boot Hydrate + input/ dual-threshold disk protection
# ---------------------------------------------------------------------------


def test_boot_hydrate_user_warmup_bounded_input_and_empty_output(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")

    # Seed user/ (including nested workflows + ignored comfyui.log & -wal/-shm)
    wf_dir = mock_drive.ensure_path(["default", "workflows"], ids["user"])
    wf_bytes = b'{"nodes": [{"id": 1}]}'
    mock_drive.put_file("canvas.json", wf_dir, wf_bytes, mime="application/json")
    mock_drive.put_file("comfyui.log", ids["user"], b"log noise", mime="text/plain")
    mock_drive.put_file("comfyui_8188.log", ids["user"], b"log noise 2", mime="text/plain")
    mock_drive.put_file("manager.db-wal", ids["user"], b"wal noise")
    mock_drive.put_file("manager.db-shm", ids["user"], b"shm noise")
    mock_drive.put_file("temp.tmp", ids["user"], b"tmp noise")

    # Seed warmup/
    warmup_bytes = b'{"1": {"class_type": "KSampler"}}'
    mock_drive.put_file("api_preset.json", ids["warmup"], warmup_bytes, mime="application/json")

    # Seed output/ (must NOT be downloaded on boot!)
    mock_drive.put_file("ComfyUI_00001_.png", ids["output"], b"\x89PNGold-output", mime="image/png")

    # Seed input/ with 3 files of 600 KiB each (oldest -> newest)
    # Boot budget = 1 MiB (1024 KiB) -> only newest 1 file fits at boot; older 2 deferred to backfill.
    old_data = b"A" * (600 * 1024)
    mid_data = b"B" * (600 * 1024)
    new_data = b"C" * (600 * 1024)
    mock_drive.put_file("old_ref.png", ids["input"], old_data, mime="image/png")
    mock_drive.put_file("mid_ref.png", ids["input"], mid_data, mime="image/png")
    mock_drive.put_file("new_ref.png", ids["input"], new_data, mime="image/png")

    clk = _FakeClock()
    mono = _FakeMonotonic()
    client = _make_client(mock_drive, ids["owner"], subdir="native-comfy-canary", clock=clk)
    daemon = NativeDriveSyncDaemon(
        tmp_path,
        client,
        port=0,
        input_hydrate_boot_mb=1,
        input_hydrate_max_mb=10,
        local_min_free_gb=20,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
        disk_usage_fn=lambda _: _disk_usage(100.0),
    )
    try:
        summary = daemon.hydrate(concurrency=2)
        ws = tmp_path / "workspace" / "native-comfy-canary"

        # user/ and warmup/ restored; ignored files excluded
        assert (ws / "user" / "default" / "workflows" / "canvas.json").read_bytes() == wf_bytes
        assert not (ws / "user" / "comfyui.log").exists()
        assert not (ws / "user" / "comfyui_8188.log").exists()
        assert not (ws / "user" / "manager.db-wal").exists()
        assert not (ws / "user" / "manager.db-shm").exists()
        assert not (ws / "user" / "temp.tmp").exists()
        assert (ws / "warmup" / "api_preset.json").read_bytes() == warmup_bytes

        # output/ stays empty (historical outputs never downloaded)
        assert list((ws / "output").iterdir()) == []

        # input/ hydrated newest first within 1 MiB boot budget
        assert summary["input_hydrated_count"] == 1
        assert summary["input_pending_backfill"] == 2
        assert (ws / "input" / "new_ref.png").read_bytes() == new_data
        assert not (ws / "input" / "mid_ref.png").exists()
        assert not (ws / "input" / "old_ref.png").exists()

        # Re-scanning immediately after hydrate must NOT enqueue redundant uploads!
        assert daemon.scan_once(bypass_debounce=True) == 0
        mono.advance(5.0)
        assert daemon.scan_once(bypass_debounce=True) == 0
        assert daemon.store.get_counts()["uploads_queued"] == 0

        # Background backfill pulls mid_ref then old_ref cleanly
        assert daemon.backfill_one_input() is True
        assert (ws / "input" / "mid_ref.png").read_bytes() == mid_data
        assert daemon.backfill_one_input() is True
        assert (ws / "input" / "old_ref.png").read_bytes() == old_data
        assert daemon.backfill_one_input() is False
        assert daemon.get_status()["input_hydrate"]["pending_backfill"] == 0
    finally:
        daemon.stop()


def test_input_backfill_dual_disk_budget_circuit_breakers(tmp_path: Path):
    """Test BOTH circuit breakers: (1) NATIVE_INPUT_HYDRATE_MAX_MB cap, (2) max(local_min_free_gb, 20) GiB floor."""
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")

    chunk_1mb = b"X" * (1024 * 1024)
    mock_drive.put_file("img1.png", ids["input"], chunk_1mb, mime="image/png")
    mock_drive.put_file("img2.png", ids["input"], chunk_1mb, mime="image/png")
    mock_drive.put_file("img3.png", ids["input"], chunk_1mb, mime="image/png")

    # Case 1: max_mb = 2 MiB hard cap -> 3rd 1 MiB file triggers disk_budget pause.
    free_gb_holder = [50.0]
    daemon = NativeDriveSyncDaemon(
        tmp_path / "case1",
        _make_client(mock_drive, ids["owner"]),
        port=0,
        input_hydrate_boot_mb=1,
        input_hydrate_max_mb=2,
        local_min_free_gb=10,  # must still enforce hard floor max(10, 20) = 20 GiB!
        disk_usage_fn=lambda _: _disk_usage(free_gb_holder[0]),
    )
    try:
        assert daemon.min_free_bytes == 20 * 1024**3
        daemon.hydrate(concurrency=1)
        assert daemon.get_status()["input_hydrate"]["hydrated_count"] == 1
        assert daemon.get_status()["input_hydrate"]["pending_backfill"] == 2
        assert daemon.backfill_one_input() is True  # now at 2 MiB
        assert daemon.backfill_one_input() is False  # 3 MiB > 2 MiB cap -> paused!
        st = daemon.get_status()["input_hydrate"]
        assert st["paused_reason"] == "disk_budget"
        assert st["pending_backfill"] == 1
    finally:
        daemon.stop()

    # Case 2: local SSD free space drops below 20 GiB -> immediately pauses with disk_budget.
    free_gb_holder[0] = 19.5
    daemon2 = NativeDriveSyncDaemon(
        tmp_path / "case2",
        _make_client(mock_drive, ids["owner"]),
        port=0,
        input_hydrate_boot_mb=10,
        input_hydrate_max_mb=2048,
        local_min_free_gb=5,  # floor is max(5, 20) = 20 GiB
        disk_usage_fn=lambda _: _disk_usage(free_gb_holder[0]),
    )
    try:
        summary = daemon2.hydrate(concurrency=1)
        assert summary["input_hydrated_count"] == 0
        assert summary["input_paused_reason"] == "disk_budget"
        assert daemon2.backfill_one_input() is False
        assert daemon2.get_status()["input_hydrate"]["paused_reason"] == "disk_budget"
    finally:
        daemon2.stop()


# ---------------------------------------------------------------------------
# 4. Anti-partial-write (/proc fdinfo + two-sample stability) & ignored files
# ---------------------------------------------------------------------------


def test_anti_partial_write_open_fd_and_two_sample_stability(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    clk = _FakeClock()
    mono = _FakeMonotonic()
    fake_proc = tmp_path / "fake_proc"
    fake_proc.mkdir()

    daemon = NativeDriveSyncDaemon(
        tmp_path / "root",
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=1.0,
        media_settle_sec=1.5,
        proc_root=fake_proc,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
    )
    try:
        ws = daemon.ensure_local_workspace()
        img = ws / "output" / "ComfyUI_00001_.png"
        vid = ws / "output" / "render.mp4"
        img.write_bytes(b"\x89PNG-part1")
        vid.write_bytes(b"FTYP-mp4-video-bytes")

        # Ignored files & symlinks must never be enqueued
        (ws / "output" / "partial.tmp").write_bytes(b"tmp")
        (ws / "output" / "dl.part").write_bytes(b"part")
        (ws / "user" / "comfyui_8188.log").write_bytes(b"log")
        (ws / "user" / "save.lock").write_bytes(b"lock")
        ext_secret = tmp_path / "outside_secret.txt"
        ext_secret.write_text("secret", encoding="utf-8")
        (ws / "user" / "evil_link.json").symlink_to(ext_secret)

        # Simulate open write fd (O_WRONLY = 0100001) on img, and open read-only fd (0100000) on vid.
        _make_fake_proc_open_fd(fake_proc, 1234, 7, img, flags_octal="0100001")
        _make_fake_proc_open_fd(fake_proc, 1234, 8, vid, flags_octal="0100000")
        assert scan_open_writes(ws, proc_root=fake_proc) == {"output/ComfyUI_00001_.png"}

        # Tick 1: img blocked by open write fd; vid recorded sample 1.
        assert daemon.scan_once() == 0
        mono.advance(1.0)
        # Tick 2 (1.0s): vid is media (.mp4), needs >= 1.5s! img still open.
        assert daemon.scan_once() == 0
        mono.advance(0.6)
        # Tick 3 (1.6s): vid now passes 1.5s media stability and enqueues; img still blocked by open write fd.
        assert daemon.scan_once() == 1
        assert daemon.process_one_job() is True
        assert daemon.store.get_baseline("output/render.mp4") is not None
        assert daemon.store.get_baseline("output/ComfyUI_00001_.png") is None

        # Close write fd and finish writing img
        (fake_proc / "1234" / "fd" / "7").unlink()
        img.write_bytes(b"\x89PNG-complete-image-data")
        assert scan_open_writes(ws, proc_root=fake_proc) == set()

        # Sample 1 after close
        assert daemon.scan_once() == 0
        mono.advance(0.5)
        # Mutate img mid-settle -> resets stability timer!
        img.write_bytes(b"\x89PNG-complete-image-data-v2")
        assert daemon.scan_once() == 0
        mono.advance(0.6)
        # Only 0.6s since v2 -> still waiting for 1.0s
        assert daemon.scan_once() == 0
        mono.advance(0.5)
        # 1.1s since v2 -> stable and enqueued!
        assert daemon.scan_once() == 1
        assert daemon.process_one_job() is True

        # Verify Drive has ONLY render.mp4 and ComfyUI_00001_.png (zero ignored/symlink files!)
        remote_outputs = daemon.client.list_folder("output", recursive=True)
        assert {item["name"] for item in remote_outputs} == {"ComfyUI_00001_.png", "render.mp4"}
        assert daemon.client.list_folder("user", recursive=True) == []
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 5. SQLite transactional snapshot upload (WAL mode)
# ---------------------------------------------------------------------------


def test_sqlite_wal_snapshot_upload_and_sidecar_exclusion(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    clk = _FakeClock()
    mono = _FakeMonotonic()

    daemon = NativeDriveSyncDaemon(
        tmp_path / "root",
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        category_debounce_sec={"output": 0.0, "warmup": 0.0, "user": 2.0, "input": 2.0},
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
    )
    try:
        ws = daemon.ensure_local_workspace()
        db_path = ws / "user" / "comfyui_state.db"

        # Keep an open WAL-mode SQLite connection with uncheckpointed rows in -wal!
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.execute("CREATE TABLE prefs (k TEXT PRIMARY KEY, v TEXT)")
        conn.execute("INSERT INTO prefs VALUES ('theme', 'dark'), ('lang', 'zh')")
        conn.commit()
        assert Path(str(db_path) + "-wal").is_file()

        try:
            # First scan starts 2s debounce
            assert daemon.scan_once() == 0
            mono.advance(2.1)
            # Second scan takes consistent sqlite_snapshot() and enqueues upsert
            assert daemon.scan_once() == 1
            assert daemon.process_one_job() is True

            # Verify Drive contains comfyui_state.db and NO -wal / -shm / -journal files!
            remote_user = daemon.client.list_folder("user", recursive=True)
            assert [item["name"] for item in remote_user] == ["comfyui_state.db"]

            # Download from Drive and verify ALL WAL-committed rows are intact!
            downloaded = tmp_path / "restored.db"
            daemon.client.download_file(remote_user[0]["id"], downloaded)
            verify_conn = sqlite3.connect(str(downloaded))
            try:
                rows = dict(verify_conn.execute("SELECT k, v FROM prefs").fetchall())
                assert rows == {"theme": "dark", "lang": "zh"}
            finally:
                verify_conn.close()

            # Staging snapshot directory must be clean after job completion
            assert list(daemon.snapshots_dir.iterdir()) == []

            # Add another WAL-only row without checkpointing; daemon detects WAL change and PATCHes in-place!
            conn.execute("INSERT INTO prefs VALUES ('zoom', '125')")
            conn.commit()
            assert daemon.scan_once() == 0
            mono.advance(2.1)
            assert daemon.scan_once() == 1
            assert daemon.process_one_job() is True

            remote_user_after = daemon.client.list_folder("user", recursive=True)
            assert len(remote_user_after) == 1  # PATCH in-place, same file ID
            assert remote_user_after[0]["id"] == remote_user[0]["id"]

            downloaded2 = tmp_path / "restored_v2.db"
            daemon.client.download_file(remote_user_after[0]["id"], downloaded2)
            verify_conn2 = sqlite3.connect(str(downloaded2))
            try:
                rows2 = dict(verify_conn2.execute("SELECT k, v FROM prefs").fetchall())
                assert rows2 == {"theme": "dark", "lang": "zh", "zoom": "125"}
            finally:
                verify_conn2.close()
        finally:
            conn.close()
    finally:
        daemon.stop()


def test_create_sqlite_snapshot_rejects_corrupt_file(tmp_path: Path):
    bad = tmp_path / "corrupt.db"
    bad.write_bytes(b"not-a-sqlite-file")
    with pytest.raises(Exception):
        create_sqlite_snapshot(bad, tmp_path / "out.db")
    assert not (tmp_path / "out.db").exists()


# ---------------------------------------------------------------------------
# 6. Output immutability, appProperties, upsert conflict copy, no auto-delete
# ---------------------------------------------------------------------------


def test_output_append_only_app_properties_and_no_auto_delete(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    # Pre-existing historical output with the SAME filename
    old_id = mock_drive.put_file("ComfyUI_00001_.png", ids["output"], b"\x89PNG-historical-v1", mime="image/png")

    clk = _FakeClock()
    mono = _FakeMonotonic()
    daemon = NativeDriveSyncDaemon(
        tmp_path / "root",
        _make_client(mock_drive, ids["owner"], lease_id="lease-xyz-999", clock=clk),
        port=0,
        file_settle_sec=0.5,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
    )
    try:
        ws = daemon.ensure_local_workspace()
        out_file = ws / "output" / "ComfyUI_00001_.png"
        out_bytes = b"\x89PNG-brand-new-v2"
        out_file.write_bytes(out_bytes)
        daemon.register_prompt_id("output/ComfyUI_00001_.png", "prompt-abc-123")

        assert daemon.scan_once() == 0
        mono.advance(0.6)
        assert daemon.scan_once() == 1
        assert daemon.process_one_job() is True

        # Both historical and new ComfyUI_00001_.png MUST coexist (old never overwritten or trashed!)
        remote_outputs = daemon.client.list_folder("output", recursive=True)
        assert len(remote_outputs) == 2
        by_id = {item["id"]: item for item in remote_outputs}
        assert old_id in by_id
        assert mock_drive.files[old_id]["trashed"] is False
        assert mock_drive.content[old_id] == b"\x89PNG-historical-v1"

        new_item = next(item for fid, item in by_id.items() if fid != old_id)
        assert new_item["name"] == "ComfyUI_00001_.png"
        assert mock_drive.content[new_item["id"]] == out_bytes

        # Check compact appProperties (<= 124 UTF-8 bytes per pair)
        props = new_item["appProperties"]
        assert props["st_l"] == "lease-xyz-999"
        assert len(props["st_rh"]) == 24
        assert props["st_p"] == "prompt-abc-123"
        assert int(props["st_u"]) == int(clk.now)
        for k, v in props.items():
            assert len(k.encode("utf-8")) + len(v.encode("utf-8")) <= 124

        # Check completed_uploads dual-track attribution record
        comps = daemon.store.get_completions(since_seq=0)
        assert len(comps) == 1
        assert comps[0]["drive_file_id"] == new_item["id"]
        assert comps[0]["lease_id"] == "lease-xyz-999"
        assert comps[0]["relpath"] == "output/ComfyUI_00001_.png"
        assert comps[0]["prompt_id"] == "prompt-abc-123"

        # Now delete files locally across output/, user/, input/, warmup/ -> MUST NOT delete on Drive!
        user_file = ws / "user" / "settings.json"
        user_file.write_text('{"a": 1}', encoding="utf-8")
        input_file = ws / "input" / "ref.png"
        input_file.write_bytes(b"ref-bytes")
        warmup_file = ws / "warmup" / "w1.json"
        warmup_file.write_text('{"1": {}}', encoding="utf-8")

        daemon.flush(timeout=5.0)
        out_file.unlink()
        user_file.unlink()
        input_file.unlink()
        warmup_file.unlink()

        mono.advance(5.0)
        assert daemon.scan_once(bypass_debounce=True) == 0
        assert mock_drive.trashed_calls == []
        assert mock_drive.deleted_calls == []
        assert len(daemon.client.list_folder("output", recursive=True)) == 2
        assert len(daemon.client.list_folder("user", recursive=True)) == 1
        assert len(daemon.client.list_folder("input", recursive=True)) == 1
        assert len(daemon.client.list_folder("warmup", recursive=True)) == 1
    finally:
        daemon.stop()


def test_upsert_remote_drift_creates_conflict_copy_without_looping(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    remote_id = mock_drive.put_file("prefs.json", ids["user"], b'{"v": 1}', mime="application/json")

    clk = _FakeClock()
    mono = _FakeMonotonic()
    daemon = NativeDriveSyncDaemon(
        tmp_path / "root",
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.1,
        category_debounce_sec={"output": 0.0, "warmup": 0.0, "user": 0.0, "input": 0.0},
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
    )
    try:
        daemon.hydrate(concurrency=1)
        local_file = tmp_path / "root" / "workspace" / "native-comfy" / "user" / "prefs.json"
        assert local_file.read_bytes() == b'{"v": 1}'

        # Simulate concurrent offline edit directly on Google Drive
        mock_drive.content[remote_id] = b'{"v": "remote-web-edit"}'
        mock_drive.files[remote_id]["md5Checksum"] = hashlib.md5(b'{"v": "remote-web-edit"}').hexdigest()
        mock_drive.files[remote_id]["size"] = str(len(b'{"v": "remote-web-edit"}'))

        # Edit locally on VM
        local_file.write_bytes(b'{"v": "vm-local-edit"}')
        res = daemon.flush(relpath="user/prefs.json", timeout=5.0)
        assert res["flushed"] is True

        remote_user = daemon.client.list_folder("user", recursive=True)
        names = sorted(item["name"] for item in remote_user)
        assert len(names) == 2
        assert "prefs.json" in names
        conflict_name = next(n for n in names if ".conflict-" in n)
        assert conflict_name.startswith("prefs.conflict-") and conflict_name.endswith(".json")
        # Remote edit preserved untouched!
        assert mock_drive.content[remote_id] == b'{"v": "remote-web-edit"}'
        assert daemon.get_status()["conflict_copies"] == 1

        # Subsequent scans MUST NOT create duplicate conflict copies!
        mono.advance(5.0)
        assert daemon.scan_once(bypass_debounce=True) == 0
        mono.advance(5.0)
        assert daemon.scan_once(bypass_debounce=True) == 0
        assert len(daemon.client.list_folder("user", recursive=True)) == 2
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 7. Crash Recovery & Idempotency (zero duplicate outputs)
# ---------------------------------------------------------------------------


def test_crash_recovery_after_upload_before_sqlite_commit_creates_no_duplicate(tmp_path: Path):
    """Simulate process crash AFTER Drive commit with pregen_file_id BEFORE SQLite marks completed."""
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    root = tmp_path / "root"
    clk = _FakeClock()
    mono = _FakeMonotonic()

    daemon1 = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.1,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
    )
    ws = daemon1.ensure_local_workspace()
    img = ws / "output" / "crash_test.png"
    img_bytes = b"\x89PNG-crash-idempotent-payload"
    img.write_bytes(img_bytes)

    # Enqueue job and pre-allocate pregen_file_id in SQLite
    daemon1.scan_once(bypass_debounce=True)
    mono.advance(0.2)
    assert daemon1.scan_once(bypass_debounce=True) == 1
    due = daemon1.store.list_due_jobs(clk.now)
    assert len(due) == 1
    job_id = due[0]["job_id"]
    pregen_id = daemon1.store.allocate_pregen_id_for_job(job_id, daemon1.client.generate_ids)
    assert daemon1.store.get_job(job_id)["state"] == "id_allocated"

    # Simulate Drive upload succeeding on the wire, THEN daemon crashes before committing `completed`!
    uploaded_meta = daemon1.client.upload_new_immutable(
        "output/crash_test.png",
        img,
        pregen_id=pregen_id,
    )
    assert uploaded_meta["id"] == pregen_id
    daemon1.store.close()  # abrupt crash before mark_job_completed!

    # Restart a fresh daemon on the SAME root & sync-queue.db
    upload_posts_before = sum(
        1 for req in mock_drive.request_log if req["method"] == "POST" and "/upload/drive/v3/files" in req["path"]
    )
    daemon2 = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.1,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
    )
    try:
        stats = daemon2.recover_incomplete_jobs()
        assert stats["already_completed"] == 1
        assert daemon2.store.get_job(job_id)["state"] == "completed"
        assert daemon2.store.get_baseline("output/crash_test.png")["drive_file_id"] == pregen_id
        assert len(daemon2.store.get_completions()) == 1

        # Zero additional POST uploads & only 1 file in Drive!
        upload_posts_after = sum(
            1 for req in mock_drive.request_log if req["method"] == "POST" and "/upload/drive/v3/files" in req["path"]
        )
        assert upload_posts_after == upload_posts_before
        remote_outputs = daemon2.client.list_folder("output", recursive=True)
        assert len(remote_outputs) == 1
        assert remote_outputs[0]["id"] == pregen_id
    finally:
        daemon2.stop()


def test_crash_recovery_mid_resumable_308_and_expired_410_session(tmp_path: Path):
    """Simulate crash mid-chunked upload: (A) resumes via 308/Range, (B) recovers expired 410 via same pregen_id."""
    mock_drive = MockDriveV3(enforce_auth=True, strict_chunk_alignment=True)
    ids = mock_drive.seed_native_layout("owner-1")
    root = tmp_path / "root"
    clk = _FakeClock()
    mono = _FakeMonotonic()

    payload_bytes = os.urandom(RESUMABLE_CHUNK_GRANULARITY * 2 + 12345)
    client1 = _make_client(mock_drive, ids["owner"], clock=clk)
    daemon1 = NativeDriveSyncDaemon(
        root,
        client1,
        port=0,
        file_settle_sec=0.1,
        upload_chunk_bytes=RESUMABLE_CHUNK_GRANULARITY,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
    )
    ws = daemon1.ensure_local_workspace()
    video = ws / "output" / "big_clip.mp4"
    video.write_bytes(payload_bytes)

    # Enqueue & allocate pregen_file_id
    md5_hex = hashlib.md5(payload_bytes).hexdigest()
    st = video.stat()
    job_id, _, _ = daemon1.store.enqueue_job(
        relpath="output/big_clip.mp4",
        category="output",
        op="upload_new",
        local_mtime_ns=st.st_mtime_ns,
        local_size=len(payload_bytes),
        local_md5=md5_hex,
    )
    pregen_id = daemon1.store.allocate_pregen_id_for_job(job_id, client1.generate_ids)

    # Manually initiate a resumable session and send ONLY chunk 1 (256 KiB), then simulate crash!
    parent_id = client1.ensure_folder("output")
    session_uri = client1._initiate_resumable_session(
        method="POST",
        url="https://www.googleapis.com/upload/drive/v3/files",
        metadata={"id": pregen_id, "name": "big_clip.mp4", "parents": [parent_id], "mimeType": "video/mp4"},
        mime_type="video/mp4",
        total_size=len(payload_bytes),
    )
    resp = client1._authed_request(
        "PUT",
        session_uri,
        headers={
            "Content-Type": "video/mp4",
            "Content-Length": str(RESUMABLE_CHUNK_GRANULARITY),
            "Content-Range": f"bytes 0-{RESUMABLE_CHUNK_GRANULARITY - 1}/{len(payload_bytes)}",
        },
        body=payload_bytes[:RESUMABLE_CHUNK_GRANULARITY],
        retryable=False,
    )
    assert resp.status_code == 308
    daemon1.store.mark_job_uploading(job_id, session_uri, confirmed_offset=0)  # even stale offset 0!
    daemon1.store.close()

    # Restart daemon2 -> recovery probes 308/Range, discovers confirmed_offset == 256 KiB, finishes seamlessly!
    daemon2 = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.1,
        upload_chunk_bytes=RESUMABLE_CHUNK_GRANULARITY,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
    )
    try:
        stats = daemon2.recover_incomplete_jobs()
        assert stats["resumed"] == 1
        assert daemon2.store.get_job(job_id)["confirmed_offset"] == RESUMABLE_CHUNK_GRANULARITY
        assert daemon2.process_one_job() is True
        assert daemon2.store.get_job(job_id)["state"] == "completed"
        assert mock_drive.content[pregen_id] == payload_bytes
        assert len(daemon2.client.list_folder("output", recursive=True)) == 1
    finally:
        daemon2.stop()

    # Part B: expired session (410 Gone) recovery reuses the SAME pregen_file_id
    root_b = tmp_path / "root_b"
    client_b = _make_client(mock_drive, ids["owner"], clock=clk)
    daemon_b1 = NativeDriveSyncDaemon(
        root_b,
        client_b,
        port=0,
        file_settle_sec=0.1,
        upload_chunk_bytes=RESUMABLE_CHUNK_GRANULARITY,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
    )
    ws_b = daemon_b1.ensure_local_workspace()
    clip2 = ws_b / "output" / "clip_expired.mp4"
    clip2_bytes = b"Z" * (RESUMABLE_CHUNK_GRANULARITY + 512)
    clip2.write_bytes(clip2_bytes)
    st2 = clip2.stat()
    job_id_b, _, _ = daemon_b1.store.enqueue_job(
        relpath="output/clip_expired.mp4",
        category="output",
        op="upload_new",
        local_mtime_ns=st2.st_mtime_ns,
        local_size=len(clip2_bytes),
        local_md5=hashlib.md5(clip2_bytes).hexdigest(),
    )
    pregen_b = daemon_b1.store.allocate_pregen_id_for_job(job_id_b, client_b.generate_ids)
    uri_b = client_b._initiate_resumable_session(
        method="POST",
        url="https://www.googleapis.com/upload/drive/v3/files",
        metadata={"id": pregen_b, "name": "clip_expired.mp4", "parents": [parent_id], "mimeType": "video/mp4"},
        mime_type="video/mp4",
        total_size=len(clip2_bytes),
    )
    # Mark session expired in MockDriveV3 (returns 410 Gone)
    sid_b = uri_b.split("upload_id=")[-1]
    mock_drive.sessions[sid_b].expired = True
    daemon_b1.store.mark_job_uploading(job_id_b, uri_b, confirmed_offset=0)
    daemon_b1.store.close()

    daemon_b2 = NativeDriveSyncDaemon(
        root_b,
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.1,
        upload_chunk_bytes=RESUMABLE_CHUNK_GRANULARITY,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
    )
    try:
        stats_b = daemon_b2.recover_incomplete_jobs()
        assert stats_b["reset_expired"] == 1
        assert daemon_b2.store.get_job(job_id_b)["pregen_file_id"] == pregen_b
        assert daemon_b2.store.get_job(job_id_b)["upload_session_uri"] is None
        assert daemon_b2.process_one_job() is True
        assert daemon_b2.store.get_job(job_id_b)["state"] == "completed"
        assert mock_drive.content[pregen_b] == clip2_bytes
    finally:
        daemon_b2.stop()


# ---------------------------------------------------------------------------
# 8. HTTP Control Plane (127.0.0.1:5573): Bearer Auth, Redaction, /flush, /drain, /delete
# ---------------------------------------------------------------------------


def test_http_control_plane_auth_redaction_flush_drain_and_delete(tmp_path: Path, allow_loopback_http):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    root = tmp_path / "root"
    client = _make_client(mock_drive, ids["owner"])
    daemon = NativeDriveSyncDaemon(
        root,
        client,
        port=0,
        file_settle_sec=0.05,
        media_settle_sec=0.05,
        category_debounce_sec={"output": 0.0, "warmup": 10.0, "user": 10.0, "input": 10.0},
        scan_interval_sec=0.1,
    )
    addr = daemon.start(run_recovery=True, start_worker=False)
    try:
        # 1. Missing or wrong Bearer token -> 401 on EVERY endpoint
        for method, path in (
            ("GET", "/status"),
            ("GET", "/completions"),
            ("POST", "/flush"),
            ("POST", "/drain"),
            ("POST", "/delete"),
        ):
            code_no_auth, _ = _raw_http_json(addr, method, path, payload={} if method == "POST" else None)
            assert code_no_auth == 401
            code_bad_auth, _ = _raw_http_json(
                addr,
                method,
                path,
                headers={"Authorization": "Bearer wrong-token"},
                payload={} if method == "POST" else None,
            )
            assert code_bad_auth == 401

        # 2. Authenticated /status must NEVER expose secrets or session URIs
        code, st = request_sync_control(root, "GET", "/status")
        assert code == 200
        assert st["ok"] is True
        serialized = json.dumps(st) + (root / "sync-status.json").read_text(encoding="utf-8")
        for secret_val in (
            mock_drive.client_secret,
            mock_drive.refresh_token,
            "mock-access-token-1",
            daemon.sync_token,
            "upload_id=",
        ):
            assert secret_val not in serialized

        # 3. Authenticated /flush bypasses 10s debounce and uploads warmup/ immediately
        ws = daemon.ensure_local_workspace()
        w_file = ws / "warmup" / "preset_a.json"
        w_file.write_text('{"1": {"class_type": "CLIPTextEncode"}}', encoding="utf-8")
        code, flush_res = request_sync_control(
            root, "POST", "/flush", payload={"relpath": "warmup/preset_a.json", "timeout": 10.0}
        )
        assert code == 200
        assert flush_res["flushed"] is True
        remote_warmups = daemon.client.list_folder("warmup", recursive=True)
        assert len(remote_warmups) == 1
        warmup_fid = remote_warmups[0]["id"]

        # 4. Authenticated /delete enforces strict category allowlist & path traversal safety
        for bad_cat, bad_rel in (
            ("output", "output/ComfyUI_00001_.png"),
            ("user", "user/default/workflows/wf.json"),
            ("input", "input/ref.png"),
            ("models", "models/ckpt.safetensors"),
        ):
            code_forbid, _ = request_sync_control(
                root, "POST", "/delete", payload={"category": bad_cat, "relpath": bad_rel}
            )
            assert code_forbid == 403

        for bad_rel in ("warmup/../user/a.json", "/etc/passwd", "user/other.json"):
            code_bad, _ = request_sync_control(
                root, "POST", "/delete", payload={"category": "warmup", "relpath": bad_rel}
            )
            assert code_bad == 400

        # Valid warmup/ delete soft-trashes on Drive & removes local file + baseline
        code_del, del_res = request_sync_control(
            root, "POST", "/delete", payload={"category": "warmup", "relpath": "warmup/preset_a.json"}
        )
        assert code_del == 200
        assert del_res["deleted"] is True
        assert warmup_fid in del_res["trashed_file_ids"]
        assert mock_drive.files[warmup_fid]["trashed"] is True
        assert not w_file.exists()
        assert daemon.store.get_baseline("warmup/preset_a.json") is None

        # 5. Authenticated /drain flushes pending outputs and returns 200 drained=True
        out_img = ws / "output" / "final_shot.png"
        out_img.write_bytes(b"\x89PNG-final-before-stop")
        code_drain, drain_res = request_sync_control(root, "POST", "/drain", payload={"timeout": 10.0})
        assert code_drain == 200
        assert drain_res["drained"] is True
        assert drain_res["status"]["uploads_queued"] == 0
        assert drain_res["status"]["uploads_in_progress"] == 0
        assert drain_res["status"]["errored_files"] == 0
        assert len(daemon.client.list_folder("output", recursive=True)) == 1

        # Check /completions endpoint returns the confirmed upload record
        code_comp, comp_res = request_sync_control(root, "GET", "/completions?since_seq=0")
        assert code_comp == 200
        assert any(c["relpath"] == "output/final_shot.png" for c in comp_res["completions"])
    finally:
        daemon.stop()


def test_drain_rescans_after_upload_for_late_closed_files(tmp_path, monkeypatch):
    drive = MockDriveV3(enforce_auth=True)
    client = _make_client(drive, drive.seed_native_layout("owner-1")["owner"])
    mono = _FakeMonotonic()
    daemon = NativeDriveSyncDaemon(
        tmp_path, client, proc_root=tmp_path / "proc", monotonic=mono, sleeper=mono.advance,
        file_settle_sec=0.02, media_settle_sec=0.02,
    )
    try:
        workspace = daemon.ensure_local_workspace()
        (workspace / "output/first.png").write_bytes(b"first")
        upload = client.upload_new_immutable

        def upload_with_late_write(relpath, *args, **kwargs):
            result = upload(relpath, *args, **kwargs)
            if relpath == "output/first.png":
                (workspace / "output/last.png").write_bytes(b"late output")
            return result

        monkeypatch.setattr(client, "upload_new_immutable", upload_with_late_write)
        assert daemon.drain(timeout=3)["drained"] is True
        for name in ("first.png", "last.png"):
            assert len(client.find_files(f"output/{name}")) == 1
    finally:
        daemon.stop()


def test_drain_fails_closed_on_upload_errors_and_open_writes(tmp_path: Path, allow_loopback_http):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    fake_proc = tmp_path / "proc"
    fake_proc.mkdir()

    # Case A: open write handle never closes -> /drain returns 503 open_writes_timeout
    root_a = tmp_path / "root_a"
    daemon_a = NativeDriveSyncDaemon(
        root_a,
        _make_client(mock_drive, ids["owner"]),
        port=0,
        file_settle_sec=0.05,
        proc_root=fake_proc,
    )
    daemon_a.start(run_recovery=True, start_worker=False)
    try:
        ws = daemon_a.ensure_local_workspace()
        writing_file = ws / "output" / "in_progress.mp4"
        writing_file.write_bytes(b"writing...")
        _make_fake_proc_open_fd(fake_proc, 9999, 3, writing_file, flags_octal="0100002")

        code, res = request_sync_control(
            root_a, "POST", "/drain", payload={"timeout": 0.6, "wait_open_writes_sec": 0.2}
        )
        assert code == 503
        assert res["drained"] is False
        assert res["reason"] == "open_writes_timeout"
        assert res["status"]["open_writes"] == 1
    finally:
        daemon_a.stop()

    # Case B: persistent Drive 503 failures exhaust retries -> /drain returns 503 errored_files
    mock_drive.inject_error("/upload/drive/v3/files", 503, method="POST", count=50)
    root_b = tmp_path / "root_b"
    daemon_b = NativeDriveSyncDaemon(
        root_b,
        _make_client(mock_drive, ids["owner"]),
        port=0,
        file_settle_sec=0.02,
        max_job_attempts=2,
    )
    daemon_b.start(run_recovery=True, start_worker=False)
    try:
        ws_b = daemon_b.ensure_local_workspace()
        (ws_b / "output" / "failing.png").write_bytes(b"\x89PNG-fail")
        code, res = request_sync_control(root_b, "POST", "/drain", payload={"timeout": 5.0})
        assert code == 503
        assert res["drained"] is False
        assert res["reason"] == "errored_files"
        assert res["status"]["errored_files"] == 1
    finally:
        daemon_b.stop()


# ---------------------------------------------------------------------------
# 9. End-to-End `native_models.py` <-> `native_drive_sync.py` Integration
# ---------------------------------------------------------------------------


def test_native_models_workflows_integrate_with_local_workspace_and_5573_sync(tmp_path: Path, allow_loopback_http):
    assert not hasattr(native_models.LocalModels, "_refresh_workflows_vfs")

    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")
    root = tmp_path / "native"

    daemon = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"], subdir="native-comfy-canary"),
        port=0,
        file_settle_sec=0.05,
        category_debounce_sec={"output": 0.0, "warmup": 30.0, "user": 30.0, "input": 30.0},
    )
    addr = daemon.start(run_recovery=True, start_worker=False)
    try:
        cfg = {
            "catalog": [],
            "channel": "ch-test",
            "drive_auth": {},
            "tokens": {},
            "drive_account": "acc-1",
            "models_folder": "models-folder",
            "native_drive_subdir": "native-comfy-canary",
            "sync_addr": addr,
            "directories": {},
            "rules": [],
        }
        models = native_models.LocalModels(
            root,
            tmp_path / "models",
            cfg,
        )

        # 1. Save a visual workflow -> writes to workspace/native-comfy-canary/user/default/workflows & flushes to Drive!
        ui_wf = {"nodes": [{"id": 1, "type": "CheckpointLoaderSimple", "widgets_values": ["a.safetensors"]}]}
        saved_ui = models.save_workflow("canvas_one", ui_wf)
        assert saved_ui["source"] == "comfy"
        assert (root / "workspace" / "native-comfy-canary" / "user" / "default" / "workflows" / "canvas_one.json").is_file()
        remote_user = daemon.client.list_folder("user/default/workflows", recursive=True)
        assert [f["name"] for f in remote_user] == ["canvas_one.json"]

        # 2. Save an API warmup workflow -> writes to workspace/native-comfy-canary/warmup & flushes to Drive!
        api_wf = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "a.safetensors"}}}
        saved_api = models.save_workflow("tavern_preset", api_wf)
        assert saved_api["source"] == "warmup"
        remote_warmup = daemon.client.list_folder("warmup", recursive=True)
        assert len(remote_warmup) == 1
        warmup_fid = remote_warmup[0]["id"]
        assert remote_warmup[0]["name"] == "tavern_preset.json"

        # 3. list_workflows reads local workspace without 5572 VFS RPC
        listed = models.list_workflows(refresh=True)
        assert {(w["source"], w["path"]) for w in listed} == {
            ("comfy", "canvas_one.json"),
            ("warmup", "tavern_preset.json"),
        }

        # 4. delete_workflow("warmup", ...) calls authenticated 5573 /delete -> trashed on Drive + deleted locally!
        deleted = models.delete_workflow("warmup", "tavern_preset.json")
        assert deleted == {"deleted": True, "source": "warmup", "path": "tavern_preset.json"}
        assert not (root / "workspace" / "native-comfy-canary" / "warmup" / "tavern_preset.json").exists()
        assert mock_drive.files[warmup_fid]["trashed"] is True

        # 5. If sync daemon is down when sync-token exists, delete_workflow fails closed (does not silently unlink)!
        models.save_workflow("must_not_orphan", api_wf)
        daemon.stop()
        with pytest.raises(native_models.ModelError, match="同步服务"):
            models.delete_workflow("warmup", "must_not_orphan.json")
        assert (root / "workspace" / "native-comfy-canary" / "warmup" / "must_not_orphan.json").is_file()
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 10. Edge Cases: Batch generateIds Pooling, Background Worker, Backfill Local
#     Safety, Boot Timeout, Symlink Delete Rejection & CLI Subcommands
# ---------------------------------------------------------------------------


def test_pregen_id_pool_batches_20_ids_and_reuses_across_jobs(tmp_path: Path):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    clk = _FakeClock()
    mono = _FakeMonotonic()
    daemon = NativeDriveSyncDaemon(
        tmp_path / "root",
        _make_client(mock_drive, ids["owner"], clock=clk),
        port=0,
        file_settle_sec=0.05,
        clock=clk,
        monotonic=mono,
        sleeper=lambda s: mono.advance(s),
    )
    try:
        ws = daemon.ensure_local_workspace()
        for idx in range(3):
            (ws / "output" / f"img_{idx}.png").write_bytes(f"png-data-{idx}".encode())
        daemon.scan_once(bypass_debounce=True)
        mono.advance(0.1)
        assert daemon.scan_once(bypass_debounce=True) == 3
        for _ in range(3):
            assert daemon.process_one_job() is True

        gen_calls = [req for req in mock_drive.request_log if "/files/generateIds" in req["path"]]
        assert len(gen_calls) == 1
        assert "count=20" in gen_calls[0]["url"]
        remaining_pool = daemon.store._conn.execute("SELECT COUNT(*) FROM pregen_id_pool").fetchone()[0]
        assert remaining_pool == 17
        assert len(daemon.client.list_folder("output", recursive=True)) == 3
    finally:
        daemon.stop()


def test_background_worker_uploads_and_backfills_without_clobbering_local_input(
    tmp_path: Path, allow_loopback_http
):
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    mock_drive.put_file("older.png", ids["input"], b"OLD-REMOTE" * 100, mime="image/png")
    mock_drive.put_file("newer.png", ids["input"], b"NEW-REMOTE" * 100, mime="image/png")

    root = tmp_path / "root"

    # Boot timeout triggers immediately after 1st file -> defers older.png to background backfill
    hydrate_calls = [0]
    real_mono = time.monotonic

    def _timeout_on_second() -> float:
        hydrate_calls[0] += 1
        # Call 1 sets boot_deadline = start + 1.0; Call 2 checks before 1st file; Call 3 expires before 2nd file.
        return 100.0 if hydrate_calls[0] <= 2 else 105.0

    daemon_boot = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"]),
        port=0,
        input_hydrate_boot_timeout_sec=1.0,
        monotonic=_timeout_on_second,
        disk_usage_fn=lambda _: _disk_usage(100.0),
    )
    try:
        summary = daemon_boot.hydrate(concurrency=1)
        assert summary["input_hydrated_count"] == 1
        assert summary["input_pending_backfill"] == 1
    finally:
        daemon_boot.stop()

    # User writes a local version of older.png before background backfill runs -> must NOT be overwritten!
    ws = root / "workspace" / "native-comfy"
    (ws / "input" / "older.png").write_bytes(b"LOCAL-USER-VERSION")

    daemon = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"]),
        port=0,
        scan_interval_sec=0.05,
        file_settle_sec=0.05,
        category_debounce_sec={"output": 0.0, "warmup": 0.0, "user": 0.0, "input": 0.0},
        disk_usage_fn=lambda _: _disk_usage(100.0),
    )
    daemon.start(run_recovery=True, start_worker=True)
    try:
        (ws / "output" / "live_gen.png").write_bytes(b"\x89PNG-live-worker")
        deadline = real_mono() + 5.0
        while real_mono() < deadline:
            code, st = request_sync_control(root, "GET", "/status")
            assert code == 200
            if st["completed_count"] >= 1 and st["input_hydrate"]["pending_backfill"] == 0:
                break
            time.sleep(0.05)

        assert (ws / "input" / "older.png").read_bytes() == b"LOCAL-USER-VERSION"
        assert any(item["name"] == "live_gen.png" for item in daemon.client.list_folder("output", recursive=True))
    finally:
        daemon.stop()


def test_delete_rejects_symlink_inside_warmup_and_cli_subcommands_work(
    tmp_path: Path, allow_loopback_http, capsys
):
    from app.gpu import native_drive_sync as sync_mod

    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    root = tmp_path / "root"
    outside = tmp_path / "sensitive.json"
    outside.write_text('{"secret": true}', encoding="utf-8")

    daemon = NativeDriveSyncDaemon(
        root,
        _make_client(mock_drive, ids["owner"]),
        port=0,
        file_settle_sec=0.02,
    )
    daemon.start(run_recovery=True, start_worker=False)
    try:
        ws = daemon.ensure_local_workspace()
        (ws / "warmup" / "evil_link.json").symlink_to(outside)

        code, _ = request_sync_control(
            root, "POST", "/delete", payload={"category": "warmup", "relpath": "warmup/evil_link.json"}
        )
        assert code == 400
        assert outside.is_file()

        # Verify CLI subcommands (status, flush, drain) work end-to-end via sync-state.json + sync-token
        (ws / "warmup" / "cli_preset.json").write_text('{"1": {}}', encoding="utf-8")
        assert sync_mod.main(["flush", "--root", str(root), "--relpath", "warmup/cli_preset.json", "--timeout", "5"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["flushed"] is True

        assert sync_mod.main(["status", "--root", str(root)]) == 0
        st_out = json.loads(capsys.readouterr().out)
        assert st_out["ok"] is True

        assert sync_mod.main(["delete", "--root", str(root), "--category", "warmup", "--relpath", "warmup/cli_preset.json"]) == 0
        del_out = json.loads(capsys.readouterr().out)
        assert del_out["deleted"] is True

        assert sync_mod.main(["drain", "--root", str(root), "--timeout", "5"]) == 0
        drain_out = json.loads(capsys.readouterr().out)
        assert drain_out["drained"] is True
    finally:
        daemon.stop()


def test_superseded_failed_job_clears_errored_count_and_hydrate_meta_persists(tmp_path: Path):
    """Completing a newer job for the same relpath supersedes stale failed rows, and hydrate status persists across processes."""
    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    mock_drive.put_file("seed_ref.png", ids["input"], b"\x89PNG-ref-data", mime="image/png")

    root = tmp_path / "root"
    daemon1 = NativeDriveSyncDaemon(root, _make_client(mock_drive, ids["owner"]), port=0, file_settle_sec=0.02)
    try:
        summary = daemon1.hydrate(concurrency=1)
        assert summary["input_hydrated_count"] == 1
    finally:
        daemon1.stop()

    # Fresh daemon (simulating `hydrate` -> `serve` subprocess handoff) inherits boot_completed=True
    daemon2 = NativeDriveSyncDaemon(root, _make_client(mock_drive, ids["owner"]), port=0, file_settle_sec=0.02)
    try:
        st = daemon2.get_status()
        assert st["input_hydrate"]["boot_completed"] is True
        assert st["input_hydrate"]["hydrated_count"] == 1

        # Simulate a stale failed job followed by a succeeding job for the same relpath
        ws = daemon2.ensure_local_workspace()
        wf = ws / "user" / "default" / "workflows" / "edit.json"
        wf.parent.mkdir(parents=True, exist_ok=True)
        wf.write_bytes(b'{"v": 1}')
        st1 = wf.stat()
        old_id, _, _ = daemon2.store.enqueue_job(
            relpath="user/default/workflows/edit.json",
            category="user",
            op="upsert",
            local_mtime_ns=st1.st_mtime_ns,
            local_size=st1.st_size,
            local_md5=hashlib.md5(b'{"v": 1}').hexdigest(),
        )
        daemon2.store.mark_job_retry_or_failed(
            old_id, error_msg="stale transient mismatch", next_retry_at=0.0, permanent=True
        )
        assert daemon2.get_status()["errored_files"] == 1
        assert daemon2.get_status()["ok"] is False

        wf.write_bytes(b'{"v": 2}')
        st2 = wf.stat()
        new_id, _, _ = daemon2.store.enqueue_job(
            relpath="user/default/workflows/edit.json",
            category="user",
            op="upsert",
            local_mtime_ns=st2.st_mtime_ns,
            local_size=st2.st_size,
            local_md5=hashlib.md5(b'{"v": 2}').hexdigest(),
        )
        assert daemon2.process_one_job() is True
        assert daemon2.store.get_job(new_id)["state"] == "completed"
        assert daemon2.store.get_job(old_id)["state"] == "superseded"
        st_after = daemon2.get_status()
        assert st_after["errored_files"] == 0
        assert st_after["last_error"] is None
        assert st_after["ok"] is True
    finally:
        daemon2.stop()


def test_publish_state_file_prepends_python_executable_for_py_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import sys as _sys

    mock_drive = MockDriveV3(enforce_auth=True)
    ids = mock_drive.seed_native_layout("owner-1")
    root = tmp_path / "root"
    daemon = NativeDriveSyncDaemon(root, _make_client(mock_drive, ids["owner"]), port=0)
    try:
        monkeypatch.setattr(_sys, "argv", ["/content/ai-studio/native/native_drive_sync.py", "serve", "--root", str(root)])
        daemon._publish_state_file()
        doc = json.loads((root / "sync-state.json").read_text(encoding="utf-8"))
        assert doc["sync_args"][0] == _sys.executable
        assert doc["sync_args"][1] == "/content/ai-studio/native/native_drive_sync.py"
    finally:
        daemon.stop()



