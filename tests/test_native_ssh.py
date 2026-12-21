import asyncio
import time
from collections import Counter

import httpx
import pytest
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu import native_admission, native_config, native_drain
from app.gpu.native_connection import CLOUDFLARE, SSH, NativeSshSessionRef, resolve_lease_connection_mode
from app.gpu.native_relay import InternalRelayAuth, create_relay
from app.gpu.native_ssh import ColabSshTunnelManager, asyncssh, proxy_host
from app.gpu.repository import Repository
from websockets.asyncio.server import serve


@pytest.fixture
def repo(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'studio.sqlite'}")
    yield Repository(store)
    store.engine.dispose()


def test_fresh_setup_and_legacy_fallback(repo, monkeypatch):
    monkeypatch.setattr(settings, "native_comfy_connection_mode", "")
    monkeypatch.setattr(settings, "native_comfy_backend_url", "")
    monkeypatch.delenv("NATIVE_COMFY_CONNECTION_MODE", raising=False)
    monkeypatch.delenv("NATIVE_COMFY_TUNNEL_TOKEN_FILE", raising=False)
    cfg = native_config.resolve(repo, "owner")
    assert (cfg.connection_mode, cfg.connection_mode_source) == (SSH, "default")
    assert cfg.tunnel_configured and cfg.native_comfy_commit == native_config.RECOMMENDED_COMFY_COMMIT
    repo.store.create("settings", "owner", {
        "kind": "native_setup", "native_comfy_backend_url": "https://legacy.example.test",
        "encrypted_tunnel_token": "unreadable", "encrypted_access_client_secret": "unreadable",
    }, record_id="native-setup:owner")
    assert native_config.resolve(repo, "owner", strict_decrypt=False).connection_mode == CLOUDFLARE
    native_config.save_setup(repo, "owner", {"connection_mode": SSH})
    assert native_config.resolve(repo, "owner").connection_mode == SSH
    row = repo.store.get("settings", "native-setup:owner", "owner")
    assert row["encrypted_tunnel_token"] == row["encrypted_access_client_secret"] == "unreadable"
    assert resolve_lease_connection_mode({"native_comfy": True}) == CLOUDFLARE
    repo.create("instances", "owner", {"state": "transferring", "transfer_state": {"to_pool": "native"}})
    monkeypatch.setenv("NATIVE_COMFY_CONNECTION_MODE", CLOUDFLARE)
    with pytest.raises(APIError, match="NATIVE_SETUP_LOCKED"):
        native_config.clear_setup(repo, "owner")


@pytest.mark.parametrize(("balance", "reason"), [
    (0, native_admission.CU_REQUIRED), (-1, native_admission.CU_REQUIRED),
    (None, native_admission.CU_UNVERIFIED), (float("nan"), native_admission.CU_UNVERIFIED), (1, None),
])
def test_cu_reason(balance, reason):
    assert native_admission.balance_reason({"balance": balance, "sampled_at": time.time()}) == reason
    assert native_admission.balance_reason({"balance": 12, "sampled_at": time.time() - 301}) == native_admission.CU_UNVERIFIED


@pytest.mark.parametrize("url", [
    "http://foo.prod.r.colab.dev", "https://foo.prod.r.colab.dev.example.com", "https://localhost",
    "https://user@foo.prod.r.colab.dev", "https://foo.prod.r.colab.dev:22", "https://foo.prod.r.colab.dev/?x=1",
])
def test_proxy_host_checks(url):
    with pytest.raises(ValueError):
        proxy_host(url)
    assert proxy_host("https://foo.prod.r.colab.dev") == "foo.prod.r.colab.dev"


class ForwardOnlyServer(asyncssh.SSHServer):
    def __init__(self, local_service_port):
        self.local_service_port = local_service_port
        self.connection = None

    def connection_made(self, conn):
        self.connection = conn

    def begin_auth(self, username):
        assert username == "root"
        return False

    def connection_requested(self, dest_host, dest_port, *origin):
        assert (dest_host, dest_port) == ("127.0.0.1", 8188)
        return self.connection.forward_connection("127.0.0.1", self.local_service_port)


@pytest.mark.asyncio
async def test_ssh_single_flight_pinning_and_generation_fence(repo, allow_ipv4_loopback):
    host_key = asyncssh.generate_private_key("ssh-ed25519")
    other_key = asyncssh.generate_private_key("ssh-ed25519")
    startup_block = asyncio.Event()
    handshakes = Counter()
    async def service(reader, writer):
        assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"GET /system_stats HTTP/1.1")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    http = await asyncio.start_server(service, "127.0.0.1", 0)
    sshd = await asyncssh.create_server(
        lambda: ForwardOnlyServer(http.sockets[0].getsockname()[1]),
        "127.0.0.1", 0, server_host_keys=[host_key], encoding=None,
    )

    async def bridge(ws):
        handshakes["ws"] += 1
        assert ws.request.headers["X-Colab-Ssh-Pubkey"].startswith("ssh-ed25519 ")
        await startup_block.wait()
        reader, writer = await asyncio.open_connection("127.0.0.1", sshd.get_port())

        async def from_client():
            async for data in ws:
                writer.write(data)
                await writer.drain()

        async def to_client():
            while data := await reader.read(65536):
                await ws.send(data)

        tasks = [asyncio.create_task(from_client()), asyncio.create_task(to_client())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            writer.close()
            await writer.wait_closed()

    attested = [host_key.export_public_key().decode().strip()]
    lease = repo.create("leases", "owner", {
        "state": "active", "native_comfy": True, "native_connection_mode": SSH,
        "native_bootstrap_job_id": "first", "domain_generation": 1, "native_ready": True,
        "account_id": "test-account", "ssh_host_pubkeys": attested,
    })
    first = NativeSshSessionRef.from_lease(lease)
    async with serve(bridge, "127.0.0.1", 0) as server:
        server_port = server.sockets[0].getsockname()[1]
        manager = ColabSshTunnelManager(
            repo, credentials=lambda *_: (f"http://127.0.0.1:{server_port}", "test-token", time.time() + 3600),
            validate_proxy=lambda _: f"127.0.0.1:{server_port}",
        )
        try:
            first_wait, _ = await manager.ensure_tunnel(first, wait_timeout=0.05)
            assert first_wait.status == "pending"
            startup_block.set()
            results = await asyncio.gather(*(manager.ensure_tunnel(first) for _ in range(6)))
            assert all(status.status == "ready" and entry is results[0][1] for status, entry in results)
            assert handshakes["ws"] == 1
            async with asyncio.timeout(3):
                reader, writer = await asyncio.open_connection("127.0.0.1", results[0][1].local_port)
                try:
                    writer.write(b"GET /system_stats HTTP/1.1\r\nHost: local\r\n\r\n")
                    await writer.drain()
                    assert (await reader.read()).endswith(b"\r\n\r\nok")
                finally:
                    writer.close()
                    await writer.wait_closed()
            repo.update("leases", lease["id"], {"native_draining": True}, "owner")
            assert not await manager.close_lease(first)
            assert (await manager.ensure_tunnel(first))[1] is results[0][1]
            new_lease = repo.update("leases", lease["id"], {
                "native_bootstrap_job_id": "second", "domain_generation": 3,
                "ssh_host_pubkeys": [other_key.export_public_key().decode().strip()],
            }, "owner")
            second = NativeSshSessionRef.from_lease(new_lease)
            status, entry = await manager.ensure_tunnel(second)
            assert entry is None and status.error_code == "NATIVE_SSH_HOSTKEY_MISMATCH"
            assert await manager.close_lease(first)
            assert results[0][1].conn.is_closed()
            assert (await manager.ensure_tunnel(first))[0].error_code == "NATIVE_SSH_SESSION_CHANGED"
        finally:
            await manager.shutdown()
            sshd.close()
            await sshd.wait_closed()
            http.close()
            await http.wait_closed()


@pytest.mark.asyncio
async def test_relay_signature_replay_and_allowlist():
    class Manager:
        async def ensure_tunnel(self, ref):
            from app.gpu.native_connection import NativeProbe
            return NativeProbe("pending"), None

        async def close_lease(self, ref):
            return ref.native_bootstrap_job_id == "old"

    app = create_relay(Manager(), "relay-test-key")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://internal") as client:
        auth = InternalRelayAuth("relay-test-key")
        path = "/_internal/native-ssh/lease/2/job"
        assert (await client.post(path + "/ensure")).status_code == 401
        request = client.build_request("POST", path + "/ensure?raw=a%2Fb", content=b"{}")
        signed = next(auth.auth_flow(request))
        assert (await client.send(signed)).json()["status"] == "pending"
        assert (await client.send(signed)).status_code == 401
        assert (await client.post(path + "/ensure?raw=a/b", content=b"{}", headers=signed.headers)).status_code == 401
        assert (await client.post(path + "/ensure?raw=a%2Fb", content=b"[]", headers=signed.headers)).status_code == 401
        assert (await client.post(path + "/close", auth=auth)).status_code == 409
        assert (await client.post("/_internal/native-ssh/lease/1/old/close", auth=auth)).status_code == 204
        assert (await client.get(path + "/proxy/workflows", auth=auth)).status_code == 404
        assert (await client.get(path + "/proxy/object_info/Foo", auth=auth)).status_code == 503


def test_bootstrap_pin_requires_completed_execution_and_immutable_keys(repo, tmp_path, capsys):
    import json
    from uuid import uuid4

    from app.gpu.mcp import build_poll_code
    from app.gpu.runtime_worker import _status
    from app.gpu.scheduler import Scheduler

    execution = str(uuid4())
    vm = tmp_path / "vm"
    job = repo.create_job("owner", {"kind": "native-comfy"}, "pin-test")[0]
    lease = repo.create("leases", "owner", {
        "state": "active", "native_comfy": True, "native_connection_mode": SSH,
        "owner_job_id": job["id"], "native_bootstrap_job_id": job["id"], "domain_generation": 7,
    })
    job = repo.update("jobs", job["id"], {
        "state": "running", "lease_id": lease["id"], "execution_id": execution,
        "snapshot": {"native_comfy": True, "native_connection_mode": SSH},
    }, "owner")
    key = asyncssh.generate_private_key("ssh-ed25519").export_public_key().decode().strip()
    _status(vm / execution, "running", execution_id=execution, ssh_host_pubkeys=[key])
    _status(vm / execution, "completed", timings={"native_tunnel": 1})
    exec(build_poll_code(execution).replace('"/content/ai-studio"', repr(str(vm))))
    result = json.loads(capsys.readouterr().out)
    scheduler = Scheduler(repo)
    _, _, error = scheduler._record_native_ssh_probe(job, lease, {**result, "execution_id": str(uuid4())})
    assert error.error_code == "NATIVE_SSH_SESSION_CHANGED"
    assert repo.get("leases", lease["id"], "owner").get("ssh_host_pubkeys") is None
    fresh, pinned, error = scheduler._record_native_ssh_probe(job, lease, result)
    assert error is None and pinned["ssh_host_pubkeys"] == [key]
    start = fresh["native_proxy_wait_started"]
    _, _, error = scheduler._record_native_ssh_probe(job, pinned, {**result, "ssh_host_pubkeys": ["ssh-ed25519 bad"]})
    assert error.error_code == "NATIVE_SSH_HOSTKEY_MISMATCH"
    assert repo.get("jobs", job["id"], "owner")["native_proxy_wait_started"] == start
    assert repo.get("leases", lease["id"], "owner")["ssh_host_pubkeys"] == [key]


@pytest.mark.parametrize(("balance", "reason"), [
    (0, native_admission.CU_REQUIRED), (-0.1, native_admission.CU_REQUIRED),
    (None, native_admission.CU_UNVERIFIED), (1, None),
])
def test_admit_rechecks_live_cu_and_freezes_ssh_mode(repo, monkeypatch, balance, reason):
    from app.gpu import ccu, native
    from app.gpu.accounts import AccountService
    from app.gpu.colab import _CLI_PUBLIC_CLIENT_ID
    from app.gpu.scheduler import Scheduler
    from app.security import encrypt_secret
    from cryptography.fernet import Fernet

    owner = "owner"
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    monkeypatch.setenv("NATIVE_COMFY_CONNECTION_MODE", SSH)
    account = AccountService(repo, owner).create({"alias": "CLI", "allow_allocation": True}, "cli")["account_id"]
    for purpose in ("colab", "drive"):
        repo.create("credentials", owner, {
            "provider": "google", "purpose": purpose, "account_id": account,
            "client_id": _CLI_PUBLIC_CLIENT_ID, "expires_at": 2**31,
            "encrypted_access_token": encrypt_secret("test"), "encrypted_refresh_token": encrypt_secret("test"),
        })

    use_cli = native_admission.cli_authorized
    monkeypatch.setattr(native_admission, "cli_authorized", lambda *args, **kwargs: False)
    body = {"account_id": account, "spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}}}
    with pytest.raises(APIError, match=native_admission.CLI_REQUIRED):
        native.admit(repo, owner, body, "v1beta")
    assert not repo.list("leases", owner) and not repo.list("jobs", owner)
    monkeypatch.setattr(native_admission, "cli_authorized", use_cli)

    def sample(*_args, **_kwargs):
        if balance is None:
            return None
        data = {"balance": balance, "sampled_at": time.time()}
        with ccu.transaction(repo, owner) as session:
            ccu.setting(session, ccu._snapshot_key(owner, account), data, owner)
        return data

    monkeypatch.setattr(ccu, "sample_and_record", sample)
    if reason:
        with pytest.raises(APIError, match=reason) as exc:
            native.admit(repo, owner, body, "real-time")
        assert exc.value.status == (503 if reason == native_admission.CU_UNVERIFIED else 409)
        assert not repo.list("leases", owner) and not repo.list("jobs", owner)
    else:
        job = native.admit(repo, owner, body, "real-time")
        assert job["execution_policy"]["native_connection_mode"] == job["snapshot"]["native_connection_mode"] == SSH
        lease = Scheduler(repo)._ensure_lease(job)
        assert lease["native_connection_mode"] == SSH
        assert lease["domain_generation"] == 0 and lease["native_bootstrap_job_id"] == job["id"]


@pytest.mark.parametrize(("status", "expected"), [
    (403, "NATIVE_SSH_FORBIDDEN"),
    (404, "NATIVE_SSH_UNSUPPORTED"),
    (429, "NATIVE_SSH_SESSION_LIMIT"),
    (502, "NATIVE_SSH_TRANSIENT"),
])
def test_ssh_handshake_statuses_are_structured_and_redacted(status, expected):
    from types import SimpleNamespace

    result = ColabSshTunnelManager._http_failure(SimpleNamespace(
        status_code=status, body=b'{"error":"private upstream text","limit":1}',
    ))
    assert result.error_code == expected
    assert result.status == ("terminal_error" if status in (403, 404) else "retryable_error")
    assert "private upstream text" not in result.error_message
    if status == 429:
        assert "1" in result.error_message


def test_daily_limit_keeps_native_ssh_forwardable_until_queue_drains(repo, monkeypatch):
    from app.gpu.cu_guard import CuGuardService
    from app.gpu.native_ssh import session_snapshot

    lease = repo.create("leases", "owner", {
        "state": "idle", "native_comfy": True, "native_connection_mode": SSH, "native_ready": True,
        "native_bootstrap_job_id": "bootstrap",
    })
    instance = repo.create("instances", "owner", {
        "state": "retained_idle", "lease_id": lease["id"], "instance_pool": "native", "provider": "colab",
    })
    repo.update("leases", lease["id"], {"instance_id": instance["id"]}, "owner")
    monkeypatch.setattr(CuGuardService, "state_in", lambda *_args, **_kwargs: {
        "soft_tripped": True, "hard_tripped_accounts": [], "daily_message": "test daily limit",
    })
    ref = NativeSshSessionRef.from_lease(lease)
    assert CuGuardService(repo).enforce("owner")
    current, _ = session_snapshot(repo, ref)
    assert current["native_draining"] and current["state"] == "idle"
    assert repo.get("instances", instance["id"], "owner")["state"] == "retained_idle"


def test_native_ssh_pending_probe_preserves_outputs_until_ready(repo, monkeypatch):
    from uuid import uuid4

    from app.gpu import native
    from app.gpu.native_connection import NativeProbe
    from app.gpu.scheduler import Scheduler

    key = asyncssh.generate_private_key("ssh-ed25519").export_public_key().decode().strip()
    execution = str(uuid4())
    instance = repo.create("instances", "owner", {
        "state": "running", "instance_pool": "native", "provider": "colab", "native_comfy": True,
    })
    job = repo.create("jobs", "owner", {
        "state": "running", "execution_id": execution, "instance_id": instance["id"],
        "snapshot": {"native_comfy": True, "native_connection_mode": SSH},
        "execution_policy": {"native_connection_mode": SSH, "retain_idle_minutes": 30},
    })
    lease = repo.create("leases", "owner", {
        "state": "active", "owner_job_id": job["id"], "instance_id": instance["id"],
        "native_comfy": True, "native_connection_mode": SSH, "native_bootstrap_job_id": job["id"],
        "domain_generation": 2, "deadline_epoch": time.time() + 3600, "handle": {"runtime_id": "rt-1"},
    })
    job = repo.update("jobs", job["id"], {"lease_id": lease["id"]}, "owner")
    repo.update("instances", instance["id"], {"lease_id": lease["id"], "current_job_id": job["id"]}, "owner")

    poll_calls = 0

    class FakeExecutor:
        def poll(self, _handle, _job):
            nonlocal poll_calls
            poll_calls += 1
            return {
                "state": "completed",
                "execution_id": execution,
                "ssh_host_pubkeys": [key],
                "timings": {"native_tunnel": 1.2},
                "outputs": [{"filename": "native-ready.json", "mime": "application/json", "content": b'{"ok":true}'}],
            }

    probes = iter([NativeProbe("pending"), NativeProbe("ready")])
    monkeypatch.setattr(native, "probe_ready", lambda *_args, **_kwargs: next(probes))
    scheduler = Scheduler(repo)
    monkeypatch.setattr(scheduler, "_executor", lambda _job: FakeExecutor())

    first = scheduler._run(job)
    assert poll_calls == 1
    assert first["state"] == "running" and first["stage"] == "native_tunnel"
    assert first.get("native_proxy_wait_started") is not None
    assert repo.get("leases", lease["id"], "owner")["ssh_host_pubkeys"] == [key]

    second = scheduler._run(first)
    assert poll_calls == 1
    assert second["state"] == "uploading"
    assert second.get("error_code") is None
    assert second.get("native_completed_outputs") is None
    assert repo.get("leases", lease["id"], "owner")["native_ready"] is True


def test_protect_lease_drains_and_fails_closed_when_instance_already_releasing(repo, monkeypatch):
    from app.gpu import native

    instance = repo.create("instances", "owner", {
        "state": "releasing", "instance_pool": "native", "provider": "colab",
        "native_comfy": True, "native_ready": True, "manual_stop_requested": False,
    })
    lease = repo.create("leases", "owner", {
        "state": "active", "instance_id": instance["id"], "native_comfy": True,
        "native_connection_mode": SSH, "native_ready": True, "native_bootstrap_job_id": "boot-1",
        "deadline_epoch": time.time() + 3600,
    })
    monkeypatch.setattr(native, "busy_state_for", lambda *_args, **_kwargs: ("unknown", "relay_503"))
    monkeypatch.setattr(native, "_default_busy", object())
    now = [1000.0]
    # During unreachable grace window, keep protecting (do NOT blindly destroy VM).
    assert native.protect_lease(repo, lease, clock=lambda: now[0], check_remote=False) is True
    assert repo.get("leases", lease["id"], "owner")["native_draining"] is True
    # After unreachable grace window expires, Fail-Closed quarantine (still never blindly release).
    now[0] += native_drain.NATIVE_DRAIN_UNREACHABLE_GRACE_SECONDS + 1.0
    assert native.protect_lease(repo, repo.get("leases", lease["id"], "owner"), clock=lambda: now[0], check_remote=False) is True
    assert repo.get("leases", lease["id"], "owner")["state"] == "quarantined"
    assert repo.get("instances", instance["id"], "owner")["state"] == "quarantined"
    # Force-stop explicitly bypasses drain and releases immediately.
    repo.update("leases", lease["id"], {"force_stop": True}, "owner")
    assert native.protect_lease(repo, repo.get("leases", lease["id"], "owner"), clock=lambda: now[0], check_remote=False) is False


@pytest.mark.asyncio
async def test_ready_lease_404_retries_after_cooldown_but_startup_and_hostkey_stay_terminal(repo, monkeypatch):
    from app.gpu import native_ssh
    from app.gpu.native_connection import NativeProbe

    key = asyncssh.generate_private_key("ssh-ed25519").export_public_key().decode().strip()

    # 1. Already-ready lease: HTTP 404 is cached during cooldown, then retried once cooldown expires.
    ready_lease = repo.create("leases", "owner", {
        "state": "idle", "native_comfy": True, "native_connection_mode": SSH,
        "native_bootstrap_job_id": "boot-ready", "domain_generation": 0, "native_ready": True,
        "account_id": "acc-1", "ssh_host_pubkeys": [key],
    })
    ready_ref = NativeSshSessionRef.from_lease(ready_lease)
    monkeypatch.setattr(native_ssh, "READY_TERMINAL_RETRY_COOLDOWN_SECONDS", 30.0)

    clock = {"now": 1000.0}
    monkeypatch.setattr(native_ssh.time, "monotonic", lambda: clock["now"])

    class FakeEntry:
        healthy = True
        local_port = 18188
        token_expires_at = time.time() + 3600
        ws = conn = listener = None
        pump_tasks = ()

    connect_calls = []

    async def fake_connect(self, ref, lease, *, force_refresh):
        connect_calls.append(ref.lease_id)
        if len(connect_calls) == 1:
            return NativeProbe("terminal_error", "NATIVE_SSH_UNSUPPORTED", "此 Colab 运行时未启用 SSH，可切换 Cloudflare Tunnel", 404), None
        return NativeProbe("ready"), FakeEntry()

    manager = ColabSshTunnelManager(repo)
    monkeypatch.setattr(ColabSshTunnelManager, "_connect", fake_connect)
    try:
        r1, e1 = await manager.ensure_tunnel(ready_ref)
        assert e1 is None and r1.error_code == "NATIVE_SSH_UNSUPPORTED" and len(connect_calls) == 1

        # Within cooldown: cached, no new connect attempt.
        clock["now"] = 1015.0
        r2, e2 = await manager.ensure_tunnel(ready_ref)
        assert e2 is None and r2.error_code == "NATIVE_SSH_UNSUPPORTED" and len(connect_calls) == 1

        # After cooldown: retries and recovers when upstream is healthy again.
        clock["now"] = 1031.0
        r3, e3 = await manager.ensure_tunnel(ready_ref)
        assert r3.status == "ready" and e3 is not None and len(connect_calls) == 2

        # 2. Startup (non-ready) lease: 404 stays permanently terminal even after cooldown.
        boot_job = repo.create("jobs", "owner", {
            "state": "running", "snapshot": {"native_comfy": True, "native_connection_mode": SSH},
            "native_proxy_wait_started": time.time(),
        })
        boot_lease = repo.create("leases", "owner", {
            "state": "active", "owner_job_id": boot_job["id"], "native_comfy": True,
            "native_connection_mode": SSH, "native_bootstrap_job_id": boot_job["id"],
            "domain_generation": 0, "native_ready": False, "account_id": "acc-1",
            "ssh_host_pubkeys": [key], "deadline_epoch": time.time() + 3600,
        })
        repo.update("jobs", boot_job["id"], {"lease_id": boot_lease["id"]}, "owner")
        boot_ref = NativeSshSessionRef.from_lease(boot_lease)

        boot_calls = 0

        async def always_404(self, ref, lease, *, force_refresh):
            nonlocal boot_calls
            boot_calls += 1
            return NativeProbe("terminal_error", "NATIVE_SSH_UNSUPPORTED", "此 Colab 运行时未启用 SSH，可切换 Cloudflare Tunnel", 404), None

        monkeypatch.setattr(ColabSshTunnelManager, "_connect", always_404)
        b1, _ = await manager.ensure_tunnel(boot_ref)
        assert b1.error_code == "NATIVE_SSH_UNSUPPORTED" and boot_calls == 1
        clock["now"] = 2000.0
        b2, _ = await manager.ensure_tunnel(boot_ref)
        assert b2.error_code == "NATIVE_SSH_UNSUPPORTED" and boot_calls == 1

        # 3. Security error (host key mismatch) on ready lease NEVER retries even after cooldown.
        mismatch_lease = repo.create("leases", "owner", {
            "state": "idle", "native_comfy": True, "native_connection_mode": SSH,
            "native_bootstrap_job_id": "boot-mismatch", "domain_generation": 0, "native_ready": True,
            "account_id": "acc-1", "ssh_host_pubkeys": [key],
        })
        mismatch_ref = NativeSshSessionRef.from_lease(mismatch_lease)
        mismatch_calls = 0

        async def always_mismatch(self, ref, lease, *, force_refresh):
            nonlocal mismatch_calls
            mismatch_calls += 1
            return native_ssh.MISMATCH, None

        monkeypatch.setattr(ColabSshTunnelManager, "_connect", always_mismatch)
        m1, _ = await manager.ensure_tunnel(mismatch_ref)
        assert m1.error_code == "NATIVE_SSH_HOSTKEY_MISMATCH" and mismatch_calls == 1
        clock["now"] = 3000.0
        m2, _ = await manager.ensure_tunnel(mismatch_ref)
        assert m2.error_code == "NATIVE_SSH_HOSTKEY_MISMATCH" and mismatch_calls == 1
    finally:
        await manager.shutdown()
