"""Phase 4 comprehensive tests: unified stop/drain gate, zero-rclone teardown, and dual-track attribution."""
from __future__ import annotations

import asyncio
import json
import socket
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from app.db import Store
from app.gpu import (
    native,
    native_drain,
    native_drive_client,
    native_drive_sync,
    native_health,
    native_output_attribution,
    native_outputs,
    native_runtime,
    native_ssh,
    runtime_worker,
)
from app.gpu.compute import GpuConfig
from app.gpu.instances import InstanceService
from app.gpu.native_connection import SSH, NativeSshSessionRef
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler

from tests.gpu.mock_drive_v3 import MockDriveV3


def _make_repo(tmp_path: Path, name: str = "phase4.db") -> tuple[Store, Repository]:
    store = Store(f"sqlite:///{tmp_path / name}")
    return store, Repository(store)


def _seed_native_lease_and_instance(
    repo: Repository,
    *,
    lease_id: str = "lease-p4",
    instance_id: str = "inst-p4",
    job_id: str = "job-p4",
    lease_state: str = "idle",
    instance_state: str = "retained_idle",
    now: float = 1000.0,
    extra_lease: dict | None = None,
    extra_instance: dict | None = None,
) -> tuple[dict, dict, dict]:
    job = repo.create(
        "jobs",
        "owner",
        {
            "state": "completed",
            "provider": "colab",
            "account_id": "acc-1",
            "instance_id": instance_id,
            "lease_id": lease_id,
            "snapshot": {"native_comfy": True, "native_connection_mode": SSH},
            "execution_policy": {"provider": "colab", "lifecycle": "retain", "retain_idle_minutes": 60},
        },
        record_id=job_id,
    )
    inst_doc = {
        "state": instance_state,
        "instance_pool": "native",
        "provider": "colab",
        "account_id": "acc-1",
        "lease_id": lease_id,
        "native_comfy": True,
        "native_ready": True,
        "manual_stop_requested": False,
        "retain_idle_minutes": 60,
        "idle_deadline_at": now + 3600,
        "hard_deadline_at": now + 7200,
        **(extra_instance or {}),
    }
    inst = repo.create("instances", "owner", inst_doc, record_id=instance_id)
    lease_doc = {
        "state": lease_state,
        "provider": "colab",
        "account_id": "acc-1",
        "owner_job_id": job_id,
        "native_bootstrap_job_id": job_id,
        "instance_id": instance_id,
        "runtime_id": "rt-p4",
        "request_id": "req-p4",
        "handle": {"runtime_id": "rt-p4", "request_id": "req-p4", "runtime_name": "runtimes/rt-p4"},
        "native_comfy": True,
        "native_connection_mode": SSH,
        "native_ready": True,
        "native_boot_id": "boot-abc",
        "native_last_busy": now,
        "native_idle_minutes": 60,
        "idle_deadline_at": now + 3600,
        "deadline_epoch": now + 7200,
        **(extra_lease or {}),
    }
    lease = repo.create("leases", "owner", lease_doc, record_id=lease_id)
    return job, inst, lease


# ---------------------------------------------------------------------------
# 1. instance_routes.py & native_ssh.session_snapshot: keep SSH alive while draining
# ---------------------------------------------------------------------------


def test_manual_stop_keeps_ssh_alive_for_native_drain_but_closes_on_force_stop(tmp_path, monkeypatch):
    from app import instance_routes
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    store, repo = _make_repo(tmp_path, "stop-route.db")
    try:
        _, inst, lease = _seed_native_lease_and_instance(repo)
        service = InstanceService(repo, clock=lambda: 1000.0)
        app = FastAPI()
        app.state.repo = repo
        app.state.instance_service = service
        app.include_router(instance_routes.router)
        app.dependency_overrides[instance_routes.current_user] = lambda: {"id": "owner"}

        closed_leases: list[str] = []
        monkeypatch.setattr(native, "close_ssh_session", lambda lease_obj: closed_leases.append(lease_obj["id"]))

        with TestClient(app) as client:
            # 1. Normal stop on active native instance: MUST NOT close SSH prematurely.
            res = client.post(
                f"/api/gpu/instances/{inst['id']}/stop",
                json={"confirmed": True, "key": "stop-key-1"},
            )
            assert res.status_code == 202, res.text
            assert closed_leases == []
            updated_inst = repo.get("instances", inst["id"], "owner")
            updated_lease = repo.get("leases", lease["id"], "owner")
            assert updated_inst["state"] == "releasing"
            assert updated_inst["manual_stop_requested"] is True
            assert updated_inst["native_draining"] is True
            assert updated_lease["native_draining"] is True

            # SSH session_snapshot MUST remain forwardable while draining!
            ref = NativeSshSessionRef.from_lease(updated_lease)
            assert ref is not None
            snap, _ = native_ssh.session_snapshot(repo, ref)
            assert snap is not None and snap["id"] == lease["id"]

            # Once drained, session_snapshot cuts off.
            repo.update("leases", lease["id"], {"native_sync_drained_at": 1005.0}, "owner")
            snap_after, _ = native_ssh.session_snapshot(repo, ref)
            assert snap_after is None

            # 2. Quarantine -> second stop (force_stop=True) MUST close SSH immediately.
            repo.update("leases", lease["id"], {"state": "quarantined", "native_sync_drained_at": None}, "owner")
            repo.update("instances", inst["id"], {"state": "quarantined", "quarantine_reason": "drain_failed"}, "owner")
            res2 = client.post(
                f"/api/gpu/instances/{inst['id']}/stop",
                json={"confirmed": True, "key": "stop-key-2"},
            )
            assert res2.status_code == 202, res2.text
            assert closed_leases == [lease["id"]]
            assert repo.get("leases", lease["id"], "owner")["force_stop"] is True
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 2. ensure_native_drained(): 4-row Termination Semantics Matrix
# ---------------------------------------------------------------------------


def test_ensure_native_drained_normal_stop_waits_then_allows_and_binds_completions(tmp_path, monkeypatch):
    store, repo = _make_repo(tmp_path, "drain-normal.db")
    try:
        _, inst, lease = _seed_native_lease_and_instance(repo)
        native_output_attribution.record_prompt_attribution(
            store,
            "owner",
            "prompt-1",
            workflow_key="comfy:portrait.json",
            workflow_title="Portrait",
            origin="create",
            lease_id=lease["id"],
        )
        native_output_attribution.record_prompt_outputs(
            store, "owner", "prompt-1", [("", "ComfyUI_00001_.png")], lease_id=lease["id"]
        )

        calls: list[dict] = []
        responses = iter([
            ("busy", "queue_busy", {"uploads_queued": 1}, []),
            (
                "drained",
                None,
                {"ok": True, "uploads_queued": 0, "uploads_in_progress": 0, "errored_files": 0},
                [
                    {
                        "seq": 1,
                        "lease_id": lease["id"],
                        "relpath": "output/ComfyUI_00001_.png",
                        "relpath_hash": native_output_attribution.output_relpath_hash("ComfyUI_00001_.png"),
                        "category": "output",
                        "drive_file_id": "drive-file-001",
                        "md5": "abc",
                        "size": 123,
                        "prompt_id": None,
                        "uploaded_at": 1005.0,
                    }
                ],
            ),
        ])

        def fake_drain(r, lease_obj, *, timeout, wait_open_writes_sec, fast_mode=False, client=None):
            calls.append({"lease_id": lease_obj["id"], "fast_mode": fast_mode, "timeout": timeout})
            return next(responses)

        monkeypatch.setattr(native, "_drain_remote", fake_drain)
        now = [1000.0]

        # Attempt 1: busy -> wait
        assert native.ensure_native_drained(repo, lease, clock=lambda: now[0], check_remote=False) == "wait"
        fresh = repo.get("leases", lease["id"], "owner")
        assert fresh["native_draining"] is True
        assert fresh.get("native_sync_drained_at") is None
        assert repo.get("instances", inst["id"], "owner")["native_draining"] is True

        # Attempt 2: drained -> allow + completions bound to by_file_id!
        now[0] = 1005.0
        assert native.ensure_native_drained(repo, fresh, clock=lambda: now[0], check_remote=False) == "allow"
        fresh2 = repo.get("leases", lease["id"], "owner")
        assert fresh2["native_sync_drained_at"] == 1005.0
        assert fresh2["native_sync_completions_seq"] == 1
        attr_map = native_output_attribution.load_attribution_map(store, "owner")
        assert attr_map["drive-file-001"]["workflow_key"] == "comfy:portrait.json"
        assert attr_map["drive-file-001"]["bound_via"] == "sync_completion_lease"

        # Attempt 3: already drained -> immediate allow without another RPC
        assert native.ensure_native_drained(repo, fresh2, clock=lambda: 1010.0, check_remote=False) == "allow"
        assert len(calls) == 2
    finally:
        store.engine.dispose()


def test_ensure_native_drained_fail_closed_quarantine_on_errored_timeout_and_unreachable(tmp_path, monkeypatch):
    store, repo = _make_repo(tmp_path, "drain-quarantine.db")
    try:
        # Case A: errored_files -> immediate Fail-Closed quarantine
        _, inst_a, lease_a = _seed_native_lease_and_instance(
            repo, lease_id="lease-err", instance_id="inst-err", job_id="job-err"
        )
        monkeypatch.setattr(
            native,
            "_drain_remote",
            lambda *a, **kw: ("errored", "errored_files", {"errored_files": 2}, []),
        )
        assert native.ensure_native_drained(repo, lease_a, clock=lambda: 1000.0, check_remote=False) == "quarantined"
        assert repo.get("leases", "lease-err", "owner")["state"] == "quarantined"
        assert repo.get("instances", "inst-err", "owner")["state"] == "quarantined"
        assert "errored_files" in repo.get("leases", "lease-err", "owner")["quarantine_reason"]

        # Case B: unreachable while remote still alive -> wait during grace, then quarantine
        _, inst_b, lease_b = _seed_native_lease_and_instance(
            repo, lease_id="lease-unr", instance_id="inst-unr", job_id="job-unr"
        )
        monkeypatch.setattr(
            native,
            "_drain_remote",
            lambda *a, **kw: ("unreachable", "sync_daemon_unreachable", None, []),
        )
        monkeypatch.setattr(native_health, "runtime_deleted", lambda *a, **kw: False)
        assert native.ensure_native_drained(repo, lease_b, clock=lambda: 2000.0, check_remote=True) == "wait"
        assert repo.get("leases", "lease-unr", "owner")["state"] != "quarantined"
        assert (
            native.ensure_native_drained(
                repo,
                repo.get("leases", "lease-unr", "owner"),
                clock=lambda: 2000.0 + native_drain.NATIVE_DRAIN_UNREACHABLE_GRACE_SECONDS + 1.0,
                check_remote=True,
            )
            == "quarantined"
        )
        assert repo.get("leases", "lease-unr", "owner")["state"] == "quarantined"
        assert repo.get("instances", "inst-unr", "owner")["state"] == "quarantined"

        # Case C: unreachable when remote confirmed missing -> Row 4 allows release!
        _, _, lease_c = _seed_native_lease_and_instance(
            repo, lease_id="lease-miss", instance_id="inst-miss", job_id="job-miss"
        )
        monkeypatch.setattr(native_health, "runtime_deleted", lambda *a, **kw: True)
        assert native.ensure_native_drained(repo, lease_c, clock=lambda: 3000.0, check_remote=True) == "allow"
        assert repo.get("leases", "lease-miss", "owner")["native_remote_deleted_verified_at"] == 3000.0

        # Case D: busy exceeding 180s drain budget -> Fail-Closed quarantine
        _, _, lease_d = _seed_native_lease_and_instance(
            repo, lease_id="lease-to", instance_id="inst-to", job_id="job-to"
        )
        monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("busy", "open_writes_timeout", None, []))
        monkeypatch.setattr(native_health, "runtime_deleted", lambda *a, **kw: False)
        assert native.ensure_native_drained(repo, lease_d, clock=lambda: 4000.0, check_remote=True) == "wait"
        assert (
            native.ensure_native_drained(
                repo,
                repo.get("leases", "lease-to", "owner"),
                clock=lambda: 4000.0 + native_drain.NATIVE_DRAIN_TIMEOUT_SECONDS + 1.0,
                check_remote=True,
            )
            == "quarantined"
        )
        assert repo.get("leases", "lease-to", "owner")["state"] == "quarantined"
    finally:
        store.engine.dispose()


def test_ensure_native_drained_force_stop_and_hard_balance_floor(tmp_path, monkeypatch):
    store, repo = _make_repo(tmp_path, "drain-force-hard.db")
    try:
        # Row 2: force_stop skips drain completely
        _, _, lease_f = _seed_native_lease_and_instance(
            repo, lease_id="lease-force", instance_id="inst-force", job_id="job-force", extra_lease={"force_stop": True}
        )
        monkeypatch.setattr(
            native, "_drain_remote", lambda *a, **kw: pytest.fail("force_stop must not invoke _drain_remote")
        )
        assert native.ensure_native_drained(repo, lease_f, clock=lambda: 1000.0) == "allow"

        # Row 3: hard_balance_floor performs ONE bounded 10s fast drain then allows release even if incomplete
        _, _, lease_h = _seed_native_lease_and_instance(
            repo,
            lease_id="lease-hard",
            instance_id="inst-hard",
            job_id="job-hard",
            extra_lease={"cu_fuse": "hard_balance_floor", "force_stop": True},
            extra_instance={"cu_fuse": "hard_balance_floor", "force_stop": True},
        )
        # SSH snapshot stays open for the 10s bounded fast drain!
        ref_h = NativeSshSessionRef.from_lease(lease_h)
        assert ref_h is not None
        snap_h, _ = native_ssh.session_snapshot(repo, ref_h)
        assert snap_h is not None

        hard_calls: list[dict] = []

        def fake_hard_drain(r, lease_obj, *, timeout, wait_open_writes_sec, fast_mode=False, client=None):
            hard_calls.append({"timeout": timeout, "fast_mode": fast_mode})
            return "busy", "drain_timeout", {"uploads_queued": 2}, []

        monkeypatch.setattr(native, "_drain_remote", fake_hard_drain)
        assert native.ensure_native_drained(repo, lease_h, clock=lambda: 2000.0) == "allow"
        assert hard_calls == [{"timeout": native_drain.NATIVE_HARD_FUSE_DRAIN_TIMEOUT_SECONDS, "fast_mode": True}]
        saved_h = repo.get("leases", "lease-hard", "owner")
        assert saved_h["native_hard_fuse_drain_done"] == 2000.0
        assert "hard_balance_floor_fast_drain_incomplete" in saved_h["native_drain_error"]
        # After fast drain completes, SSH snapshot closes cleanly.
        snap_h_after, _ = native_ssh.session_snapshot(repo, ref_h)
        assert snap_h_after is None
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 3. scheduler.py & scheduler_watchdog.py sealing (no bypass before delete)
# ---------------------------------------------------------------------------


def test_scheduler_and_watchdog_both_gate_provider_delete_on_ensure_native_drained(tmp_path, monkeypatch):
    store, repo = _make_repo(tmp_path, "drain-seal.db")
    try:
        # Part A: scheduler_watchdog._cleanup_orphan_lease with native_ready=False, native_draining=True
        _, inst, lease = _seed_native_lease_and_instance(
            repo,
            lease_id="lease-seal",
            instance_id="inst-seal",
            job_id="job-seal",
            lease_state="idle",
            instance_state="releasing",
            extra_lease={"native_ready": False, "native_draining": True},
            extra_instance={"manual_stop_requested": True, "native_draining": True},
        )
        deleted_handles: list[dict] = []
        closed_ssh: list[str] = []

        class FakeProvider:
            def inspect(self, handle):
                return {"deleted": False, "status": "present"}

            def delete(self, handle):
                deleted_handles.append(handle)
                return {"deleted": True}

        monkeypatch.setattr(native, "close_ssh_session", lambda lease_obj: closed_ssh.append(lease_obj["id"]))
        # Bypass protect_lease to prove _cleanup_orphan_lease itself enforces ensure_native_drained before delete!
        monkeypatch.setattr(native, "protect_lease", lambda *a, **kw: False)
        monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("busy", "uploads_in_progress", None, []))

        now = [1000.0]
        sched = Scheduler(
            repo,
            provider_factory=lambda job: FakeProvider(),
            clock=lambda: now[0],
            config=GpuConfig(enabled=True, real_enabled=True),
        )
        monkeypatch.setattr(sched, "_inspect_runtime", lambda *a, **kw: "present")

        # Drain returns wait -> MUST NOT delete VM!
        assert sched._cleanup_orphan_lease(repo.get("leases", lease["id"], "owner")) is False
        assert deleted_handles == []
        assert closed_ssh == []

        # Drain returns errored -> Fail-Closed quarantine, MUST NOT delete VM!
        now[0] = 1010.0
        monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("errored", "errored_files", {"errored_files": 1}, []))
        assert sched._cleanup_orphan_lease(repo.get("leases", lease["id"], "owner")) is False
        assert deleted_handles == []
        assert repo.get("leases", lease["id"], "owner")["state"] == "quarantined"
        assert repo.get("instances", inst["id"], "owner")["state"] == "quarantined"

        # Part B: once drained -> closes SSH and deletes cleanly
        _, inst2, lease2 = _seed_native_lease_and_instance(
            repo,
            lease_id="lease-seal2",
            instance_id="inst-seal2",
            job_id="job-seal2",
            lease_state="idle",
            instance_state="releasing",
            extra_lease={"native_ready": False, "native_draining": True},
            extra_instance={"manual_stop_requested": True, "native_draining": True},
        )
        monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("drained", None, {"ok": True}, []))
        assert sched._cleanup_orphan_lease(repo.get("leases", lease2["id"], "owner")) is True
        assert closed_ssh == ["lease-seal2"]
        assert len(deleted_handles) == 1
        assert repo.get("leases", lease2["id"], "owner")["state"] == "deleted"
        assert repo.get("instances", inst2["id"], "owner")["state"] == "deleted"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 4. VM-side EXTENSION /studio_native/sync/drain & /completions against real sync daemon
# ---------------------------------------------------------------------------


def _load_extension_handlers(root: Path, *, queue_payload: dict, lease_id: str, manager_idle: bool = True):
    routes: dict[tuple[str, str], object] = {}

    class FakeRoutes:
        def get(self, path):
            def deco(fn):
                routes[("GET", path)] = fn
                return fn

            return deco

        def post(self, path):
            def deco(fn):
                routes[("POST", path)] = fn
                return fn

            return deco

    fake_server = SimpleNamespace(routes=FakeRoutes(), app=SimpleNamespace(middlewares=[], on_startup=[]))
    import sys
    import types

    server_mod = types.ModuleType("server")
    server_mod.PromptServer = SimpleNamespace(instance=fake_server)
    aiohttp_mod = types.ModuleType("aiohttp")

    class _FakeResp:
        def __init__(self, data, status=200):
            self.status = status
            self.text = json.dumps(data)
            self.data = data

    aiohttp_mod.web = SimpleNamespace(
        json_response=lambda data, status=200: _FakeResp(data, status=status),
        middleware=lambda fn: fn,
        HTTPClientError=Exception,
    )
    np_mod = types.ModuleType("node_persistence")
    np_mod.install = lambda *_a, **_kw: SimpleNamespace(
        boot_scan_done=SimpleNamespace(is_set=lambda: True),
        status=lambda use_cache=True: {"durable": True, "backup_failed": False},
    )

    old_server = sys.modules.get("server")
    old_aiohttp = sys.modules.get("aiohttp")
    old_np = sys.modules.get("node_persistence")
    sys.modules["server"] = server_mod
    sys.modules["aiohttp"] = aiohttp_mod
    sys.modules["node_persistence"] = np_mod
    try:
        src = native_runtime.EXTENSION.replace('Path("/content/ai-studio/native")', f"Path({str(root)!r})")
        ns: dict = {}
        exec(compile(src, "studio_native_state_test.py", "exec"), ns)
    finally:
        if old_server is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = old_server
        if old_aiohttp is None:
            sys.modules.pop("aiohttp", None)
        else:
            sys.modules["aiohttp"] = old_aiohttp
        if old_np is None:
            sys.modules.pop("node_persistence", None)
        else:
            sys.modules["node_persistence"] = old_np

    real_urlopen = ns["urlopen"]

    def fake_urlopen(req, timeout=5):
        import io

        url = req if isinstance(req, str) else req.full_url
        if "127.0.0.1:8188/queue" in url:
            return io.BytesIO(json.dumps(queue_payload).encode())
        if "127.0.0.1:8188/manager/queue/status" in url:
            return io.BytesIO(
                json.dumps({"is_processing": not manager_idle, "total_count": 0, "done_count": 0}).encode()
            )
        return real_urlopen(req, timeout=timeout)

    ns["urlopen"] = fake_urlopen
    ns["LEASE_ID"] = lease_id
    return ns, routes


def test_vm_extension_sync_drain_and_completions_with_live_daemon(tmp_path, monkeypatch, allow_ipv4_loopback):
    def _loopback_create_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):
        host, port = address
        if host not in {"127.0.0.1", "localhost"}:
            raise AssertionError(f"Unexpected non-loopback connection: {address}")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT and timeout is not None:
            sock.settimeout(timeout)
        sock.connect(("127.0.0.1", int(port)))
        return sock

    monkeypatch.setattr(socket, "create_connection", _loopback_create_connection)

    mock_drive = MockDriveV3(enforce_auth=True)
    owner_folder_id = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")["owner"]
    root = tmp_path / "native"
    root.mkdir()
    (root / "restart-lease").write_text("lease-live-1")
    token = native_runtime.ensure_sync_token(root)
    client = native_drive_client.NativeDriveClient(
        client_id=mock_drive.client_id,
        client_secret=mock_drive.client_secret,
        refresh_token=mock_drive.refresh_token,
        owner_folder_id=owner_folder_id,
        native_drive_subdir="native-comfy-canary",
        access_token="mock-access-token-1",
        expires_at=time.time() + 3600.0,
        lease_id="lease-live-1",
        urlopen=mock_drive.urlopen,
        use_httpx=False,
    )
    daemon = native_drive_sync.NativeDriveSyncDaemon(
        root,
        client,
        port=0,
        sync_token=token,
        file_settle_sec=0.01,
        media_settle_sec=0.01,
        scan_interval_sec=0.05,
    )
    daemon.start(run_recovery=False, start_worker=False)
    try:
        # Write a fresh output file into local SSD workspace
        out_file = daemon.workspace_subdir / "output" / "ComfyUI_00001_.png"
        out_file.write_bytes(b"\x89PNG\r\n\x1a\nfake-image-bytes")

        queue_state = {"queue_running": [["job1"]], "queue_pending": []}
        ns, routes = _load_extension_handlers(root, queue_payload=queue_state, lease_id="lease-live-1")
        boot_id = ns["BOOT_ID"]

        class FakeReq:
            def __init__(self, payload=None, query=None):
                self._payload = payload or {}
                self.query = query or {}

            async def json(self):
                return self._payload

        # 1. Wrong lease_id -> 409
        r_bad = asyncio.run(routes[("POST", "/studio_native/sync/drain")](FakeReq({"lease_id": "wrong"})))
        assert r_bad.status == 409

        # 2. Busy ComfyUI queue -> 409 queue_busy
        r_busy = asyncio.run(
            routes[("POST", "/studio_native/sync/drain")](FakeReq({"lease_id": "lease-live-1", "boot_id": boot_id}))
        )
        assert r_busy.status == 409
        assert json.loads(r_busy.text)["reason"] == "queue_busy"

        # 3. Queue idle -> /studio_native/sync/drain flushes file to Mock Drive and returns completions!
        queue_state["queue_running"] = []
        r_ok = asyncio.run(
            routes[("POST", "/studio_native/sync/drain")](
                FakeReq({"lease_id": "lease-live-1", "boot_id": boot_id, "timeout": 15.0})
            )
        )
        assert r_ok.status == 200, r_ok.text
        body = json.loads(r_ok.text)
        assert body["drained"] is True
        assert body["status"]["uploads_queued"] == 0
        assert body["status"]["errored_files"] == 0
        assert len(body["completions"]) == 1
        comp = body["completions"][0]
        assert comp["relpath"] == "output/ComfyUI_00001_.png"
        assert comp["lease_id"] == "lease-live-1"
        assert comp["drive_file_id"]

        # 4. GET /studio_native/sync/completions returns the same confirmed record
        r_comp = asyncio.run(
            routes[("GET", "/studio_native/sync/completions")](FakeReq(query={"lease_id": "lease-live-1", "since_seq": "0"}))
        )
        assert r_comp.status == 200
        assert len(json.loads(r_comp.text)["completions"]) == 1
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 5. runtime_worker.run_teardown(): 5573 flush + graceful stop + fail-closed checks
# ---------------------------------------------------------------------------


def test_runtime_worker_teardown_flushes_5573_and_fails_closed_on_pending_db(tmp_path, monkeypatch):
    studio_root = tmp_path / "ai-studio"
    native_root = studio_root / "native"
    native_root.mkdir(parents=True)
    exec_dir = studio_root / "exec-1"
    exec_dir.mkdir(parents=True)

    # Case A: clean_native_only with sync daemon stopped and pending job in sync-queue.db -> MUST ABORT!
    db_path = native_root / "sync-queue.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE upload_jobs (job_id TEXT PRIMARY KEY, state TEXT NOT NULL)")
    conn.execute("INSERT INTO upload_jobs VALUES ('j1', 'uploading')")
    conn.commit()
    conn.close()

    monkeypatch.setattr(runtime_worker, "_check_port_free", lambda port, host="127.0.0.1": True)
    monkeypatch.setattr(runtime_worker, "_native_open_writes", lambda _w: False)
    monkeypatch.setattr(runtime_worker, "_scan_matching_pids", lambda _pred: [])

    res_abort = runtime_worker.run_teardown(
        {"from_pool": "native", "clean_native_only": True, "allow_mock_gpu": True},
        exec_dir,
        home_dir=tmp_path / "home",
        mountinfo_path=tmp_path / "no-mountinfo",
    )
    assert res_abort["cleaned"] is False
    assert res_abort["state"] == "aborted_unsynced"
    assert "drive_sync_db_pending_jobs" in res_abort["teardown_report"]["reason"]
    assert native_root.is_dir()  # MUST NOT delete native_root!

    # Case B: full native teardown flushes 5573 pre-stop and post-ComfyUI-stop, stops sync daemon, cleans directory
    flush_calls: list[str] = []

    def fake_wait_drained(nroot: Path, *, timeout: float | None = None):
        flush_calls.append(f"flush:{timeout}")
        return None

    stopped_pids: list[int] = []
    monkeypatch.setattr(runtime_worker, "_wait_drive_sync_drained", fake_wait_drained)
    monkeypatch.setattr(runtime_worker, "_local_native_sync_check", lambda nroot: (flush_calls.append("pre_check") or True, None))
    monkeypatch.setattr(runtime_worker, "_stop_pid_verified", lambda pid, sid=None, **kw: (stopped_pids.append(int(pid)) or True))
    monkeypatch.setattr(runtime_worker, "_check_port_free", lambda port, host="127.0.0.1": port != 5573 if len(flush_calls) < 2 else True)
    monkeypatch.setattr(runtime_worker, "verify_vm_purity", lambda *a, **kw: {"ok": True, "mounts_ok": True, "ports_ok": True, "gpu_compute_ok": True, "gpu_alive_ok": True, "site_snapshot_ok": True, "user_site_ok": True, "errors": [], "actual_baseline_digest": "a" * 64})
    (native_root / "state.json").write_text(json.dumps({"pid": 111, "watchdog_pid": 222, "sync_pid": 333}))

    res_ok = runtime_worker.run_teardown(
        {"from_pool": "native", "expected_baseline_digest": "a" * 64, "allow_mock_gpu": True},
        exec_dir,
        home_dir=tmp_path / "home",
        mountinfo_path=tmp_path / "no-mountinfo",
    )
    assert res_ok["cleaned"] is True
    assert "stopped_watchdog" in res_ok["teardown_report"]["steps"]
    assert "verified_local_sync" in res_ok["teardown_report"]["steps"]
    assert "stopped_native_comfy" in res_ok["teardown_report"]["steps"]
    assert "stopped_drive_sync" in res_ok["teardown_report"]["steps"]
    assert stopped_pids == [222, 111, 333]
    assert not native_root.exists()


# ---------------------------------------------------------------------------
# 6. Dual-track exact attribution: appProperties compensation & anti-cross-contamination
# ---------------------------------------------------------------------------


def test_dual_track_attribution_app_properties_prevents_same_filename_cross_contamination(tmp_path):
    store, repo = _make_repo(tmp_path, "attr-dual.db")
    try:
        assert "appProperties" in native_outputs._OUTPUT_ITEM_FIELDS

        # VM A (lease-A) runs workflow A -> generates ComfyUI_00001_.png
        native_output_attribution.record_prompt_attribution(
            store,
            "owner",
            "prompt-A",
            workflow_key="comfy:wf_a.json",
            workflow_title="Workflow A",
            origin="create",
            lease_id="lease-A",
        )
        native_output_attribution.record_prompt_outputs(
            store, "owner", "prompt-A", [("", "ComfyUI_00001_.png")], lease_id="lease-A"
        )

        # VM B (lease-B) runs workflow B -> ALSO generates ComfyUI_00001_.png (overwrites by_relpath!)
        native_output_attribution.record_prompt_attribution(
            store,
            "owner",
            "prompt-B",
            workflow_key="comfy:wf_b.json",
            workflow_title="Workflow B",
            origin="canvas",
            lease_id="lease-B",
        )
        native_output_attribution.record_prompt_outputs(
            store, "owner", "prompt-B", [("", "ComfyUI_00001_.png")], lease_id="lease-B"
        )

        # VM C (lease-C) runs prompt-C and gets reclaimed BEFORE /history/prompt-C is polled,
        # but Drive file carries st_p=prompt-C in appProperties!
        native_output_attribution.record_prompt_attribution(
            store,
            "owner",
            "prompt-C",
            workflow_key="comfy:wf_c.json",
            workflow_title="Workflow C",
            origin="create",
            lease_id="lease-C",
        )

        # Build output items from Drive entries carrying native_drive_client.build_output_app_properties()
        props_a = native_drive_client.build_output_app_properties("lease-A", "output/ComfyUI_00001_.png")
        props_b = native_drive_client.build_output_app_properties("lease-B", "output/ComfyUI_00001_.png")
        props_c = native_drive_client.build_output_app_properties(
            "lease-C", "output/ComfyUI_00001_.png", prompt_id="prompt-C"
        )
        props_unknown = native_drive_client.build_output_app_properties("lease-unknown", "output/ComfyUI_00001_.png")

        items = [
            native_outputs._build_output_item(
                {"id": "fid-A", "name": "ComfyUI_00001_.png", "mimeType": "image/png", "appProperties": props_a},
                "",
                "acc-1",
                "main",
            ),
            native_outputs._build_output_item(
                {"id": "fid-B", "name": "ComfyUI_00001_.png", "mimeType": "image/png", "appProperties": props_b},
                "",
                "acc-1",
                "main",
            ),
            native_outputs._build_output_item(
                {"id": "fid-C", "name": "ComfyUI_00001_.png", "mimeType": "image/png", "appProperties": props_c},
                "",
                "acc-1",
                "main",
            ),
            native_outputs._build_output_item(
                {"id": "fid-X", "name": "ComfyUI_00001_.png", "mimeType": "image/png", "appProperties": props_unknown},
                "",
                "acc-1",
                "main",
            ),
        ]
        assert all(item is not None for item in items)

        resolved = native_output_attribution.bind_and_resolve_attributions(
            repo, "owner", items, drive_account_id="acc-1"
        )
        # Exact attribution with ZERO cross-contamination!
        assert resolved["fid-A"]["workflow_key"] == "comfy:wf_a.json"
        assert resolved["fid-A"]["bound_via"] == "app_properties_lease"
        assert resolved["fid-B"]["workflow_key"] == "comfy:wf_b.json"
        assert resolved["fid-B"]["bound_via"] == "app_properties_lease"
        assert resolved["fid-C"]["workflow_key"] == "comfy:wf_c.json"
        assert resolved["fid-C"]["bound_via"] == "app_properties_prompt"
        # Unknown lease MUST NOT hijack lease-B's by_relpath entry!
        assert "fid-X" not in resolved
    finally:
        store.engine.dispose()


def test_native_relay_allows_sync_drain_and_sync_completions():
    from app.gpu import native_relay

    assert native_relay.POST_PATHS.fullmatch("studio_native/sync/drain") is not None
    assert native_relay.GET_PATHS.fullmatch("studio_native/sync/completions") is not None
    # Legacy index endpoint is retired and must not be forwarded
    assert native_relay.POST_PATHS.fullmatch("studio_native/index") is None


def test_local_native_sync_check_waits_for_drive_drain_when_busy_reason_is_drive(tmp_path, monkeypatch):
    """When /studio_native/state reports busy_reason='drive', teardown must flush 5573 instead of aborting early."""
    native_root = tmp_path / "native"
    native_root.mkdir()
    monkeypatch.setattr(runtime_worker, "_native_open_writes", lambda _w: False)

    def fake_http_json(url: str, timeout: float = 5):
        if url.endswith("/queue"):
            return {"queue_running": [], "queue_pending": []}
        if "/studio_native/state" in url:
            return {"busy": True, "busy_reason": "drive", "plugins": {"durable": True, "backup_failed": False}}
        raise AssertionError(url)

    waited = []
    monkeypatch.setattr(runtime_worker, "_http_json", fake_http_json)
    monkeypatch.setattr(runtime_worker, "_wait_drive_sync_drained", lambda nroot, timeout=15.0: waited.append(timeout) or None)

    ok, reason = runtime_worker._local_native_sync_check(native_root)
    assert ok is True and reason is None
    assert len(waited) == 1


def test_non_first_page_instance_drive_drain_manual_stop_watchdog_and_transfer(tmp_path, monkeypatch):
    """An active native instance pushed to page 2 by >20 newer deleted instances must still enforce
    Drive drain on manual stop, Watchdog orphan cleanup, and domain transfer without relying on page-1 visibility."""
    from datetime import datetime, timedelta, timezone

    from app import instance_routes
    from app.gpu.repository import GpuInstanceRow
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import update

    store, repo = _make_repo(tmp_path, "page2-drain.db")
    try:
        # 1. Seed active native instance first (older timestamp -> pushed to page 2!)
        _, inst, lease = _seed_native_lease_and_instance(
            repo,
            lease_id="lease-page2",
            instance_id="inst-page2",
            job_id="job-page2",
            lease_state="idle",
            instance_state="retained_idle",
            now=1000.0,
            extra_lease={"native_drive_sync": {"pending_files": 2, "errored_files": 0}},
        )
        # Seed 25 newer deleted instances so inst-page2 is #26 (strictly off page 1 & off 20-item overview recent list)
        base_dt = datetime(2026, 12, 13, 2, 0, 0, tzinfo=timezone.utc)
        with store.Session.begin() as s:
            s.execute(
                update(GpuInstanceRow)
                .where(GpuInstanceRow.id == inst["id"])
                .values(created_at=base_dt - timedelta(hours=2), updated_at=base_dt - timedelta(hours=2))
            )
        for idx in range(25):
            row = repo.create(
                "instances",
                "owner",
                {"state": "deleted", "provider": "colab", "account_id": "acc-1", "runtime_deleted": True},
                record_id=f"inst-hist-{idx:02d}",
            )
            ts = base_dt + timedelta(seconds=idx)
            with store.Session.begin() as s:
                s.execute(
                    update(GpuInstanceRow)
                    .where(GpuInstanceRow.id == row["id"])
                    .values(created_at=ts, updated_at=ts)
                )

        # Verify inst-page2 is NOT in page 1 of /history/instances nor in overview.recent_instances,
        # yet overview aggregation accurately reports active_instances_count=1 and native_ready=True.
        ov = repo.get_overview_summary("owner", recent_limit=20)
        assert ov["active_instances_count"] == 1
        assert ov["has_active_instances"] is True
        assert ov["native_ready"] is True
        assert inst["id"] not in {i["id"] for i in ov["recent_instances"]}

        service = InstanceService(repo, clock=lambda: 1000.0)
        app = FastAPI()
        app.state.repo = repo
        app.state.instance_service = service
        app.include_router(instance_routes.router)
        app.dependency_overrides[instance_routes.current_user] = lambda: {"id": "owner"}

        closed_ssh: list[str] = []
        deleted_handles: list[dict] = []
        monkeypatch.setattr(native, "close_ssh_session", lambda lease_obj: closed_ssh.append(lease_obj["id"]))

        with TestClient(app) as client:
            p1 = client.get("/api/gpu/history/instances", params={"limit": 20}).json()["data"]
            assert inst["id"] not in {i["id"] for i in p1["items"]}
            assert p1["next_cursor"] is not None
            p2 = client.get("/api/gpu/history/instances", params={"limit": 20, "cursor": p1["next_cursor"]}).json()["data"]
            assert inst["id"] in {i["id"] for i in p2["items"]}
            active_page = client.get("/api/gpu/history/instances", params={"active_only": "true", "limit": 20}).json()["data"]
            assert [i["id"] for i in active_page["items"]] == [inst["id"]]

            # 2. Manual stop on page-2 instance keeps SSH alive for drain
            stop_res = client.post(
                f"/api/gpu/instances/{inst['id']}/stop",
                json={"confirmed": True, "key": "stop-page2-1"},
            )
            assert stop_res.status_code == 202, stop_res.text
            assert closed_ssh == []
            assert repo.get("instances", inst["id"], "owner")["state"] == "releasing"
            assert repo.get("leases", lease["id"], "owner")["native_draining"] is True

        # 3. Watchdog cleanup path re-reads full lease by owner_id and gates on ensure_native_drained()
        class FakeProvider:
            def inspect(self, handle):
                return {"deleted": False, "status": "present"}

            def delete(self, handle):
                deleted_handles.append(handle)
                return {"deleted": True}

        monkeypatch.setattr(native, "protect_lease", lambda *a, **kw: False)
        monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("busy", "uploads_in_progress", None, []))
        now_box = [1005.0]
        sched = Scheduler(
            repo,
            provider_factory=lambda job: FakeProvider(),
            clock=lambda: now_box[0],
            config=GpuConfig(enabled=True, real_enabled=True),
        )
        monkeypatch.setattr(sched, "_inspect_runtime", lambda *a, **kw: "present")

        # While pending files exist -> wait -> MUST NOT close SSH or delete VM
        assert sched._cleanup_orphan_lease(repo.get("leases", lease["id"], "owner")) is False
        assert closed_ssh == []
        assert deleted_handles == []

        # 4. Domain transfer local sync check still waits on busy_reason=drive independently of pagination
        native_root = tmp_path / "native-transfer"
        native_root.mkdir()
        monkeypatch.setattr(runtime_worker, "_native_open_writes", lambda _w: False)
        waited: list[float] = []
        monkeypatch.setattr(
            runtime_worker,
            "_http_json",
            lambda url, timeout=5: (
                {"queue_running": [], "queue_pending": []}
                if url.endswith("/queue")
                else {"busy": True, "busy_reason": "drive", "plugins": {"durable": True, "backup_failed": False}}
            ),
        )
        monkeypatch.setattr(runtime_worker, "_wait_drive_sync_drained", lambda _r, timeout=15.0: waited.append(timeout) or None)
        ok, reason = runtime_worker._local_native_sync_check(native_root)
        assert ok is True and reason is None and len(waited) == 1

        # 5. Once remote drain completes -> Watchdog binds completions, closes SSH, and deletes cleanly
        completions = [
            {
                "file_id": "fid-page2-1",
                "relpath": "ComfyUI/output/page2_art.png",
                "prompt_id": "prompt-page2",
                "size_bytes": 2048,
                "uploaded_at": 1008.0,
            }
        ]
        native_output_attribution.record_prompt_attribution(
            store,
            "owner",
            "prompt-page2",
            workflow_key="comfy:page2.json",
            workflow_title="Page2Art",
            origin="native_comfy",
        )
        now_box[0] = 1020.0
        monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("drained", None, {"ok": True}, completions))
        assert sched._cleanup_orphan_lease(repo.get("leases", lease["id"], "owner")) is True
        assert closed_ssh == [lease["id"]]
        assert len(deleted_handles) == 1
        assert repo.get("leases", lease["id"], "owner")["state"] == "deleted"
        assert repo.get("instances", inst["id"], "owner")["state"] == "deleted"
    finally:
        store.engine.dispose()
