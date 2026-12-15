"""Colab bootstrap must survive a cold proxy without launching a second worker."""

import json
import time
import uuid
from unittest.mock import MagicMock, Mock

import httpx
import pytest
import websockets.sync.client
from app.db import Store
from app.gpu import mcp
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler


@pytest.fixture
def loading():
    repo = Repository(Store("sqlite://"))
    job = repo.create("jobs", "owner", {
        "state": "loading", "provider": "colab", "snapshot": {"native_comfy": True},
    })
    lease = repo.create("leases", "owner", {
        "owner_job_id": job["id"], "provider": "colab", "state": "active",
        "runtime_id": "vm", "tunnel_endpoint": "ep", "kernel_id": "k",
        "handle": {"runtime_name": "runtimes/vm", "owner_id": "owner"},
    })
    job = repo.update("jobs", job["id"], {"lease_id": lease["id"]}, "owner")
    now = [100.0]
    executor = Mock()
    executor.start.side_effect = mcp.MCPTransient("temporary")
    scheduler = Scheduler(repo, executor_factory=lambda _: executor, clock=lambda: now[0])
    return repo, job, scheduler, executor, now


def test_restart_during_loading_preserves_identity_and_frees_worker(loading):
    repo, job, scheduler, executor, now = loading
    assert scheduler.tick()["state"] == "loading"
    first = repo.get("jobs", job["id"], "owner")
    assert first["start_retry_at"] == 102 and first["start_retry_count"] == 1
    execution_id = first["execution_id"]
    assert repo.get("executions", execution_id, "owner")["state"] == "starting"
    restarted = Scheduler(repo, executor_factory=lambda _: executor, clock=lambda: now[0])
    other = repo.create("jobs", "owner", {"state": "queued", "provider": "mock"})
    assert restarted.tick()["job_id"] == other["id"]
    assert executor.start.call_count == 1
    now[0] = 102
    executor.start.side_effect = None
    executor.start.return_value = {"execution_id": execution_id}
    result = restarted._load(first)
    assert result["state"] == "running"
    assert result["start_retry_count"] == result["start_retry_at"] == 0
    assert result["execution_id"] == execution_id and result["lease_id"] == job["lease_id"]
    assert [call.args[2] for call in executor.start.call_args_list] == [execution_id] * 2
    assert len(repo.list("executions", "owner")) == 1


def test_finite_retries(loading):
    _, job, scheduler, executor, now = loading
    for delay in (2, 4, 8, 16):
        job = scheduler._load(job)
        assert job["state"] == "loading" and job["start_retry_at"] == now[0] + delay
        now[0] += delay
    result = scheduler._load(job)
    assert result["state"] == "cleaning_up" and result["error_code"] == "gpu_start_failed"
    assert executor.start.call_count == 5


def test_new_attempt_clears_backoff():
    repo = Repository(Store("sqlite://"))
    job = repo.create("jobs", "owner", {
        "state": "failed", "provider": "mock", "start_retry_at": 105, "start_retry_count": 1,
    })
    retry = repo.retry_attempt(job["id"], "owner", "new")
    assert "start_retry_at" not in retry and "start_retry_count" not in retry


def test_start_budget_includes_downtime(loading):
    _, job, scheduler, executor, now = loading
    job = scheduler._load(job)
    now[0] += 120
    assert scheduler._load(job)["error_code"] == "gpu_start_failed"
    assert executor.start.call_count == 1


@pytest.mark.parametrize("change", [{"cancel_requested": True}, {"deadline_epoch": 99}])
def test_claim_backoff_never_delays_cancel_or_expiry(loading, change):
    repo, job, scheduler, executor, _ = loading
    scheduler._load(job)
    repo.update("jobs", job["id"], change, "owner")
    claimed, _ = scheduler._claim_next_job()
    assert claimed["id"] == job["id"]
    scheduler._cleanup = Mock(return_value={"state": "cleaning_up"})
    assert scheduler._advance(claimed)["state"] == "cleaning_up"
    assert executor.start.call_count == 1


def test_permanent_failure_and_lost_claim(loading):
    repo, job, scheduler, executor, _ = loading
    def lose_claim(*args):
        repo.update("jobs", job["id"], {"claim_token": "new"}, "owner")
        raise mcp.MCPTransient("temporary")

    executor.start.side_effect = lose_claim
    job = scheduler._load(job)
    assert job["claim_token"] == "new" and "start_retry_at" not in job
    executor.start.side_effect = mcp.MCPError("permanent")
    assert scheduler._load(job)["error_code"] == "gpu_start_failed"


def test_scheduled_bootstrap_one_attempt_per_tick_then_pending_then_recovered(loading, monkeypatch):
    repo, job, scheduler, _, now = loading
    ex = mcp.MCPGPUExecutor(repo, "owner", google=object())
    scheduler.executor_factory = lambda _: ex
    monkeypatch.setattr("app.gpu.native.runtime_secrets", lambda *_: {})
    monkeypatch.setattr(mcp, "build_bootstrap_code", lambda *_: "code")
    calls = Mock(side_effect=[
        mcp.MCPTransient("tcp"), {"stdout": '{"existing":true,"pending":true}'},
        {"stdout": '{"existing":true,"pending":false}'},
    ])
    monkeypatch.setattr(ex, "_execute_tunnel_code", calls)
    for delay in (2, 4):
        job = scheduler._load(job)
        assert job["state"] == "loading", job.get("error_message")
        now[0] += delay
    assert scheduler._load(job)["state"] == "running"
    assert calls.call_count == 3
    assert 113 < calls.call_args.kwargs["bootstrap_deadline"] - time.monotonic() <= 114
    ex.close()


@pytest.mark.parametrize(("phase", "message"), [
    ("tcp_connect", "TCP 连接"), ("ws_handshake", "握手"), ("ws_connect", "WebSocket 建连"),
    ("ws_send", "发送"), ("kernel_exec", "Kernel 执行"),
])
def test_timeout_phases_are_distinct_and_safe(monkeypatch, caplog, phase, message):
    monkeypatch.setenv("NATIVE_FAST_CONTROL_PLANE", "1")
    with httpx.Client() as client:
        ex = mcp.MCPGPUExecutor(object(), "owner", google=object(), client=client)
        monkeypatch.setattr(ex, "_refresh_tunnel_proxy", lambda _: ("https://example.test", "private-value"))
        tcp = Mock(return_value=None if phase == "ws_connect" else object())
        monkeypatch.setattr(mcp, "_connect_ipv4_socket", tcp)
        connect = MagicMock()
        monkeypatch.setattr(websockets.sync.client, "connect", connect)
        ws = connect.return_value.__enter__.return_value
        target = {"tcp_connect": tcp, "ws_handshake": connect, "ws_connect": connect,
                  "ws_send": ws.send, "kernel_exec": ws.recv}[phase]
        target.side_effect = TimeoutError("private-value")
        with pytest.raises(mcp.MCPTransient, match=message) as error:
            ex._execute_tunnel_code({"kernel_id": "k"}, "code", bootstrap_deadline=time.monotonic() + 60)
        assert tcp.call_args.args[1] == 15
        assert f"phase={phase}" in caplog.text
        assert "private-value" not in caplog.text + str(error.value)
        with pytest.raises(mcp.MCPTransient):
            ex._execute_tunnel_code({"kernel_id": "k"}, "poll")
        assert tcp.call_args.args[1] == 6


def test_http_timeout_and_remaining_budget(monkeypatch, caplog):
    monkeypatch.setenv("NATIVE_FAST_CONTROL_PLANE", "1")
    limits = []

    def timeout(request):
        limits.append(request.extensions["timeout"]["read"])
        raise httpx.ReadTimeout("private-value")

    with httpx.Client(transport=httpx.MockTransport(timeout)) as client:
        ex = mcp.MCPGPUExecutor(object(), "owner", google=object(), client=client)
        monkeypatch.setattr(ex, "_refresh_tunnel_proxy", lambda _: ("https://example.test", "private-value"))
        for deadline in (None, time.monotonic() + 60, time.monotonic() + 3):
            with pytest.raises(mcp.MCPTransient, match="HTTP 超时"):
                ex._execute_tunnel_code({}, "code", bootstrap_deadline=deadline)
        assert limits[:2] == [8, 20] and 0 < limits[2] <= 3
        assert "ReadTimeout phase=kernel_list" in caplog.text and "private-value" not in caplog.text
        with pytest.raises(mcp.MCPTransient, match="已耗尽"):
            ex._execute_tunnel_code({}, "code", bootstrap_deadline=time.monotonic() - 1)
        assert len(limits) == 3


def test_interrupted_reservation_does_not_launch_again(tmp_path, capsys, monkeypatch):
    execution = str(uuid.uuid4())
    root = tmp_path / execution
    root.mkdir()
    (root / ".worker.lock").touch()
    code = mcp.build_bootstrap_code(execution, {}, "pass").replace("/content/ai-studio", str(tmp_path))
    launch = Mock(side_effect=AssertionError("duplicate launch"))
    monkeypatch.setattr("subprocess.Popen", launch)
    for state in (None, "reserved", "launched"):
        if state:
            (root / "marker.json").write_text(json.dumps({"state": state, "execution_id": execution}))
        exec(code, {})
        result = json.loads(capsys.readouterr().out)
        assert result["existing"] and result["pending"] == (state != "launched")
    launch.assert_not_called()


def test_cancel_after_handshake_prevents_bootstrap_send(monkeypatch):
    monkeypatch.setenv("NATIVE_FAST_CONTROL_PLANE", "1")
    with httpx.Client() as client:
        ex = mcp.MCPGPUExecutor(object(), "owner", google=object(), client=client)
        monkeypatch.setattr(ex, "_refresh_tunnel_proxy", lambda _: ("https://example.test", "private-value"))
        monkeypatch.setattr(mcp, "_connect_ipv4_socket", lambda *_: None)
        connect = MagicMock()
        monkeypatch.setattr(websockets.sync.client, "connect", connect)
        with pytest.raises(mcp.MCPStartAborted):
            ex._execute_tunnel_code(
                {"kernel_id": "k"}, "code", bootstrap_deadline=time.monotonic() + 60,
                check_allowed=Mock(side_effect=mcp.MCPStartAborted("cancel")),
            )
        connect.return_value.__enter__.return_value.send.assert_not_called()
