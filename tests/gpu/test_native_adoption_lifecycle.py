"""Offline regressions for external runtime handoff, bootstrap and release."""

import time
from types import SimpleNamespace

import httpx
import pytest
import test_native_external_adoption as fixtures
from app import native_routes
from app.errors import APIError
from app.gpu import ccu, native
from app.gpu import native_external_adoption as adoption
from app.gpu.accounts import AccountService
from app.gpu.colab import ColabError, GoogleColabProvider
from app.gpu.drive import DriveStorage
from app.gpu.mcp import MCPError, MCPGPUExecutor, MCPTransient
from app.gpu.native_connection import CLOUDFLARE, SSH
from app.gpu.scheduler import Scheduler
from app.security import encrypt_secret

OWNER = "owner-1"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    store, repo = fixtures._setup_env(tmp_path, monkeypatch)
    monkeypatch.setenv("NATIVE_COMFY_CONNECTION_MODE", SSH)
    monkeypatch.setattr(native, "close_ssh_session", lambda lease: None)
    account = "acc-1"
    fixtures._seed_account(repo, account_id=account)
    upstream = fixtures.FakeUpstream()
    row = upstream.make_assignment("gpu-l4-abcd0001", started_at="2026-01-01", nbh="one")
    upstream.assignments = [row]
    fixtures._bind_upstream(monkeypatch, upstream)
    result = adoption.discover_external_runtimes(repo, OWNER, account)
    body = dict(
        account_id=account, confirm_full_control=True, candidate_id=result["items"][0]["candidate_id"]
    )

    def submit(**overrides):
        return adoption.adopt_external_runtime(
            repo, OWNER, {**body, **overrides}, "test-key", http_client_factory=upstream.make_client
        )

    def provider(job=None):
        return GoogleColabProvider(repo, OWNER, account_id=account, client=upstream.make_client())

    scheduler = Scheduler(repo, config=fixtures.GpuConfig(real_enabled=True), provider_factory=provider)
    yield SimpleNamespace(
        repo=repo,
        upstream=upstream,
        row=row,
        account=account,
        submit=submit,
        provider=provider,
        scheduler=scheduler,
    )
    store.engine.dispose()


@pytest.fixture
def adopted(setup):
    result = setup.submit()
    setup.job = setup.repo.get("jobs", result["job_id"], OWNER)
    setup.lease = setup.repo.get("leases", setup.job["lease_id"], OWNER)
    return setup


def rotate_auth(ctx):
    cred = next(c for c in ctx.repo.list("credentials", OWNER) if c["purpose"] == "colab")
    ctx.repo.update("credentials", cred["id"], {"encrypted_refresh_token": encrypt_secret("changed")}, OWNER)


def test_reject_ambiguous_endpoint_at_submit(setup):
    setup.upstream.assignments.append(
        setup.upstream.make_assignment(setup.row["endpoint"], nbh="two", accelerator="T4")
    )
    with pytest.raises(APIError) as caught:
        setup.submit()
    assert caught.value.status == 409


def test_changed_creation_marker_prevents_unassign(adopted):
    adopted.row["startedAt"] = "2026-12-01"
    with pytest.raises(ColabError):
        adopted.provider().delete(adopted.lease["handle"])
    assert not adopted.upstream.unassigned_endpoints


def test_404_while_still_listed_keeps_occupancy(adopted, monkeypatch):
    upstream, repo, job = adopted.upstream, adopted.repo, adopted.job
    original = upstream.handler

    def simulate_404(req):
        if "/unassign/" in req.url.path:
            upstream.counts[f"{req.method} {req.url.path}"] += 1
            return httpx.Response(404)
        return original(req)

    monkeypatch.setattr(upstream, "handler", simulate_404)
    adopted.scheduler.instances.stop(OWNER, job["instance_id"], "stop-key")
    job = repo.get("jobs", job["id"], OWNER)
    assert job["cancel_requested"]
    adopted.scheduler._advance(job)
    lease = repo.get("leases", job["lease_id"], OWNER)
    assert upstream.assignments and upstream.counts["GET /tun/m/unassign/" + adopted.row["endpoint"]]
    assert lease["state"] != "deleted" and lease["adopted_endpoint_key"]


def test_lost_handle_is_not_evidence_of_deletion(adopted):
    repo, job = adopted.repo, adopted.job
    repo.update("leases", job["lease_id"], {"handle": None}, OWNER)
    adopted.scheduler._prepare(job)
    lease = repo.get("leases", job["lease_id"], OWNER)
    assert lease["state"] == "quarantined" and lease["adopted_endpoint_key"]
    assert repo.get("instances", job["instance_id"], OWNER)["remote_delete_unconfirmed"]


def test_mcp_cache_checks_subject(adopted):
    rotate_auth(adopted)
    executor = MCPGPUExecutor(
        adopted.repo, OWNER, account_id=adopted.account, client=adopted.upstream.make_client()
    )
    with pytest.raises((ColabError, MCPError)):
        executor._refresh_tunnel_proxy(adopted.lease)


def test_mcp_requires_fresh_token_after_expiry(adopted):
    del adopted.row["runtimeProxyInfo"]["token"]
    lease = adopted.repo.update(
        "leases", adopted.lease["id"], {"proxy_token_expires_at": time.time() - 60}, OWNER
    )
    executor = MCPGPUExecutor(
        adopted.repo, OWNER, account_id=adopted.account, client=adopted.upstream.make_client()
    )
    with pytest.raises((ColabError, MCPError)):
        executor._refresh_tunnel_proxy(lease)


def test_heartbeat_checks_subject_before_request(adopted):
    rotate_auth(adopted)
    with pytest.raises(ColabError):
        adopted.provider().keep_alive(adopted.lease, tfe_only=True)
    assert not any(req["path"].endswith("/keep-alive/") for req in adopted.upstream.requests)


def test_drive_does_not_follow_post_commit_rebind(adopted, monkeypatch):
    repo = adopted.repo
    fixtures._seed_account(repo, account_id="other", alias="Other", cli_auth=False)
    AccountService(repo, OWNER).update(adopted.account, {"drive_account_id": "other"})
    seen = []

    def intercept_cache(drive):
        seen.append(drive.account_id)
        raise APIError("OFFLINE_PROBE", "Offline probe", 409)

    monkeypatch.setattr(DriveStorage, "model_cache", intercept_cache)
    with pytest.raises(APIError) as caught:
        native.runtime_secrets(repo, adopted.job)
    assert caught.value.code == "OFFLINE_PROBE"
    assert seen == [adopted.job["native_drive_account_id"]]


def test_real_bootstrap_failure_produces_retryable_standby(adopted):
    class FailingExecutor:
        def start(self, *args, **kwargs):
            raise MCPError("test bootstrap failure")

    scheduler = adopted.scheduler
    scheduler.executor_factory = lambda job: FailingExecutor()
    failed = scheduler._load(scheduler._prepare(adopted.job))
    assert failed["error_code"] == "gpu_start_failed"
    final = scheduler._cleanup(failed)
    assert final["state"] == "failed"
    standby = native_routes._load_status_snapshot(adopted.repo, OWNER)[-1]
    assert standby and standby["instance_id"] == adopted.job["instance_id"]
    retry = native.admit(
        adopted.repo,
        OWNER,
        {
            "account_id": adopted.account,
            "instance_id": standby["instance_id"],
            "spec": adopted.job["requested_spec"],
            "max_runtime_minutes": 999,
        },
        "retry-key",
    )
    for _ in range(6):
        if retry["state"] == "loading":
            break
        retry = scheduler._advance(retry)
    assert retry["state"] == "loading", (retry["state"], retry.get("error_message"))
    assert retry["lease_id"] == adopted.lease["id"]
    assert retry["instance_id"] == adopted.job["instance_id"]
    assert retry["native_drive_account_id"] == adopted.job["native_drive_account_id"]
    assert retry["hard_deadline_at"] <= adopted.job["hard_deadline_at"]
    assert not any(req["path"].endswith("/assign") for req in adopted.upstream.requests)


def test_stop_before_boot_does_not_wait_for_nonexistent_sync_agent(adopted, monkeypatch):
    adopted.scheduler.instances.stop(OWNER, adopted.job["instance_id"], "stop-key")
    monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("unreachable", "no_agent", None, []))
    lease = adopted.repo.get("leases", adopted.lease["id"], OWNER)
    assert not lease.get("kernel_id") and not adopted.job.get("execution_id")
    decision = native.ensure_native_drained(
        adopted.repo, lease, clock=lambda: time.time() + 35, check_remote=False
    )
    assert decision == "allow"
    job = adopted.repo.get("jobs", adopted.job["id"], OWNER)
    assert job["cancel_requested"]
    adopted.scheduler._advance(job)
    released = adopted.repo.get("leases", lease["id"], OWNER)
    assert released["state"] == "deleted"
    assert not released.get("adopted_endpoint_key")
    assert adopted.upstream.unassigned_endpoints == [adopted.row["endpoint"]]


def test_cloudflare_needs_fresh_balance(setup, monkeypatch):
    monkeypatch.setenv("NATIVE_COMFY_CONNECTION_MODE", CLOUDFLARE)
    monkeypatch.setattr(fixtures.settings, "native_comfy_backend_url", "https://fake.example.org")
    monkeypatch.setattr(
        native,
        "secret_file",
        lambda name: '{"client_id":"fixture","client_secret":"fixture"}' if "ACCESS" in name else "fixture",
    )
    with monkeypatch.context() as missing_balance:
        missing_balance.setattr(ccu, "sample_account_balance", lambda *args: None)
        with pytest.raises(APIError) as caught:
            setup.submit()
        assert caught.value.code == adoption.native_admission.CU_UNVERIFIED
    setup.upstream.balance = 0
    with pytest.raises(APIError) as caught:
        setup.submit()
    assert caught.value.code == adoption.native_admission.CU_REQUIRED
    assert not setup.repo.list("leases", OWNER)
    setup.upstream.balance = 2.75
    job = setup.repo.get("jobs", setup.submit()["job_id"], OWNER)
    assert job["execution_policy"]["native_connection_mode"] == CLOUDFLARE
    assert job["ccu_before"] == 2.75


def test_replay_survives_runtime_disable(adopted, monkeypatch):
    monkeypatch.setenv("GPU_REAL_ENABLED", "0")
    monkeypatch.setattr(fixtures.settings, "native_comfy_idle_minutes", 71)
    count = len(adopted.upstream.requests)
    assert adopted.submit()["job_id"] == adopted.job["id"]
    with pytest.raises(APIError) as caught:
        adopted.submit(max_runtime_minutes=999)
    assert caught.value.code == "IDEMPOTENCY_CONFLICT"
    assert len(adopted.upstream.requests) == count


@pytest.mark.parametrize("misses", [1, 2], ids=["dispatch-lock", "transaction"])
def test_replay_after_concurrent_commit(adopted, monkeypatch, misses):
    # Simulate a competing submit becoming visible only under the lock or in the transaction.
    monkeypatch.setattr(fixtures.settings, "native_comfy_idle_minutes", 71)
    lookup = adopted.repo.get_by_idempotency_key

    def delayed_lookup(*args, **kwargs):
        nonlocal misses
        if misses:
            misses -= 1
            return None
        return lookup(*args, **kwargs)

    monkeypatch.setattr(adopted.repo, "get_by_idempotency_key", delayed_lookup)
    assert adopted.submit()["job_id"] == adopted.job["id"]
    assert len(adopted.repo.list("leases", OWNER)) == 1
    assert len(adopted.repo.list("jobs", OWNER)) == 1


def test_legacy_default_auth_change_is_detected(tmp_path, monkeypatch):
    store, repo = fixtures._setup_env(tmp_path, monkeypatch)
    account = AccountService.default_account_id(OWNER)
    fixtures._seed_account(repo, account_id=account)
    cred = next(c for c in repo.list("credentials", OWNER) if c["purpose"] == "colab")
    repo.update("credentials", cred["id"], {"account_id": None}, OWNER)
    assert adoption.native_admission.cli_authorized(repo, OWNER, account)
    before = adoption._account_auth_subject(repo, OWNER, account)
    repo.update("credentials", cred["id"], {"encrypted_refresh_token": encrypt_secret("changed")}, OWNER)
    after = adoption._account_auth_subject(repo, OWNER, account)
    store.engine.dispose()
    assert before != after


def test_missing_endpoint_does_not_confirm_release(adopted):
    lease = adopted.repo.update("leases", adopted.lease["id"], {"tunnel_endpoint": None}, OWNER)
    with pytest.raises(ColabError):
        adopted.provider().delete(lease["handle"])
    assert not adopted.upstream.unassigned_endpoints

    executor = MCPGPUExecutor(
        adopted.repo, OWNER, account_id=adopted.account, client=adopted.upstream.make_client()
    )
    with pytest.raises(MCPError):
        executor._tunnel_lease(lease["handle"])


def test_watchdog_keeps_occupancy_when_handle_is_lost(adopted):
    lease = adopted.repo.update("leases", adopted.lease["id"], {"handle": None}, OWNER)
    assert not adopted.scheduler._cleanup_orphan_lease(lease)
    fresh = adopted.repo.get("leases", lease["id"], OWNER)
    assert fresh["state"] == "quarantined" and fresh["adopted_endpoint_key"]
    assert fresh["remote_delete_unconfirmed"] and not adopted.upstream.unassigned_endpoints


def test_stop_wins_over_stale_loading_worker(adopted):
    loading = adopted.scheduler._prepare(adopted.job)
    assert loading["state"] == "loading"
    adopted.scheduler.instances.stop(OWNER, loading["instance_id"], "stop-key")
    with pytest.raises(ValueError, match="stopping"):
        adopted.repo.prepare_execution(loading["id"], OWNER, loading["lease_id"], time.time())
    assert not adopted.repo.get("jobs", loading["id"], OWNER).get("execution_id")
    assert not adopted.upstream.created_kernels


def test_dirty_sync_still_blocks_early_stop(adopted, monkeypatch):
    monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("unreachable", "no_agent", None, []))
    adopted.scheduler.instances.stop(OWNER, adopted.job["instance_id"], "stop-key")
    lease = adopted.repo.update(
        "leases",
        adopted.lease["id"],
        {
            "native_bootstrap_failed": True,
            "native_drive_sync": {"pending_files": 1},
        },
        OWNER,
    )
    assert native.ensure_native_drained(adopted.repo, lease, clock=time.time, check_remote=False) != "allow"


def test_assignment_changed_during_unassign_challenge(adopted, monkeypatch):
    original = adopted.upstream.handler

    def change_target(request):
        response = original(request)
        if request.method == "GET" and "/unassign/" in request.url.path:
            adopted.row["startedAt"] = "2026-12-01"
        return response

    monkeypatch.setattr(adopted.upstream, "handler", change_target)
    with pytest.raises(ColabError):
        adopted.provider().delete(adopted.lease["handle"])
    assert not adopted.upstream.unassigned_endpoints


def test_nbh_collision_before_commit_and_after_handoff(setup):
    duplicate = setup.upstream.make_assignment("gpu-l4-abcd0002", nbh="one")
    setup.upstream.assignments.append(duplicate)
    with pytest.raises(APIError) as caught:
        setup.submit()
    assert caught.value.code == "CANDIDATE_STALE"
    setup.upstream.assignments.pop()
    job = setup.repo.get("jobs", setup.submit()["job_id"], OWNER)
    lease = setup.repo.get("leases", job["lease_id"], OWNER)
    setup.upstream.assignments.append(duplicate)
    with pytest.raises(ColabError):
        setup.provider().delete(lease["handle"])
    assert not setup.upstream.unassigned_endpoints


@pytest.mark.parametrize("ttl", [0, -1, "invalid"])
def test_invalid_token_expiry_cannot_refresh_cache(adopted, ttl):
    adopted.row["runtimeProxyInfo"]["tokenExpiresInSeconds"] = ttl
    with pytest.raises(ColabError):
        adopted.provider()._resolve_proxy_credentials(adopted.lease)


def test_stale_retry_does_not_allocate_another_vm(setup):
    with pytest.raises(APIError) as caught:
        native.admit(
            setup.repo,
            OWNER,
            {
                "account_id": setup.account,
                "instance_id": "retired",
                "spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            },
            "retry-key",
        )
    assert caught.value.code == "INSTANCE_CONFLICT"
    assert not setup.repo.list("jobs", OWNER)


@pytest.mark.parametrize(
    ("outcome", "expected_snippet"),
    [
        (httpx.ConnectError("connect failed"), "网络连接失败"),
        (httpx.ReadTimeout("read timed out"), "响应超时"),
        (httpx.Response(503, text="upstream unavailable"), "HTTP 503"),
        (httpx.Response(429, text="rate limited"), "HTTP 429"),
        (httpx.Response(200, text="<html>bad gateway</html>"), "无效 JSON"),
    ],
    ids=["connect_error", "read_timeout", "http_503", "http_429", "invalid_json"],
)
def test_adopted_proxy_refresh_transient_errors_raise_mcp_transient(adopted, monkeypatch, outcome, expected_snippet):
    original = adopted.upstream.handler

    def fail_assignments(request):
        if request.url.path == "/tun/m/assignments":
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return original(request)

    monkeypatch.setattr(adopted.upstream, "handler", fail_assignments)
    executor = MCPGPUExecutor(
        adopted.repo, OWNER, account_id=adopted.account, client=adopted.upstream.make_client()
    )
    with pytest.raises(MCPTransient, match=expected_snippet):
        executor._refresh_tunnel_proxy(adopted.lease)


def test_non_adopted_expired_proxy_refresh_network_error_raises_mcp_transient(adopted, monkeypatch):
    lease = adopted.repo.update(
        "leases",
        adopted.lease["id"],
        {"runtime_origin": None, "proxy_token_expires_at": time.time() - 60},
        OWNER,
    )
    original = adopted.upstream.handler

    def fail_assignments(request):
        if request.url.path == "/tun/m/assignments":
            raise httpx.ConnectError("connect failed")
        return original(request)

    monkeypatch.setattr(adopted.upstream, "handler", fail_assignments)
    executor = MCPGPUExecutor(
        adopted.repo, OWNER, account_id=adopted.account, client=adopted.upstream.make_client()
    )
    with pytest.raises(MCPTransient, match="网络连接失败"):
        executor._refresh_tunnel_proxy(lease)


@pytest.mark.parametrize(
    "case",
    ["auth_rotated", "identity_changed", "missing_token", "http_401", "http_403", "http_400", "runtime_missing"],
)
def test_adopted_proxy_refresh_permanent_and_security_errors_stay_fail_closed(adopted, monkeypatch, case):
    original = adopted.upstream.handler
    if case == "auth_rotated":
        rotate_auth(adopted)
    elif case == "identity_changed":
        adopted.row["startedAt"] = "2026-12-01"
    elif case == "missing_token":
        del adopted.row["runtimeProxyInfo"]["token"]
    elif case == "runtime_missing":
        adopted.upstream.assignments.clear()
    elif case in {"http_401", "http_403", "http_400"}:
        status = {"http_401": 401, "http_403": 403, "http_400": 400}[case]

        def fail_status(request):
            if request.url.path == "/tun/m/assignments":
                return httpx.Response(status, text="rejected")
            return original(request)

        monkeypatch.setattr(adopted.upstream, "handler", fail_status)

    executor = MCPGPUExecutor(
        adopted.repo, OWNER, account_id=adopted.account, client=adopted.upstream.make_client()
    )
    if case == "http_401":
        monkeypatch.setattr(executor.google, "access_token", lambda *a, **kw: "refreshed-access-token")
    with pytest.raises(ColabError) as caught:
        executor._refresh_tunnel_proxy(adopted.lease)
    assert not isinstance(caught.value, MCPTransient)


def test_adopted_poll_recovers_from_transient_connect_error_via_inner_and_scheduler_retries(adopted, monkeypatch):
    from unittest.mock import MagicMock

    import websockets.sync.client

    lease = adopted.repo.update("leases", adopted.lease["id"], {"kernel_id": "kern-1"}, OWNER)
    job = adopted.repo.update(
        "jobs",
        adopted.job["id"],
        {"state": "running", "execution_id": "11111111-1111-4111-8111-111111111111"},
        OWNER,
    )
    original = adopted.upstream.handler
    failures_remaining = {"n": 4}

    def flaky_assignments(request):
        if request.url.path == "/tun/m/assignments" and failures_remaining["n"] > 0:
            failures_remaining["n"] -= 1
            raise httpx.ConnectError("transient connect error")
        return original(request)

    monkeypatch.setattr(adopted.upstream, "handler", flaky_assignments)
    monkeypatch.setattr("app.gpu.mcp.time.sleep", lambda _: None)
    monkeypatch.setattr("app.gpu.mcp._connect_ipv4_socket", lambda *_: None)

    class FakeWS:
        def __init__(self):
            self._msg_id = None
            self._replies = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def send(self, raw):
            req = MCPGPUExecutor._ws_unpack_default(raw)
            self._msg_id = req["header"]["msg_id"]
            payload = '{"execution_id":"11111111-1111-4111-8111-111111111111","state":"running","stage":"native_plugins_deps"}\n'
            self._replies = [
                MCPGPUExecutor._ws_pack_default({
                    "header": {"msg_type": "stream"},
                    "parent_header": {"msg_id": self._msg_id},
                    "content": {"name": "stdout", "text": payload},
                }),
                MCPGPUExecutor._ws_pack_default({
                    "header": {"msg_type": "execute_reply"},
                    "parent_header": {"msg_id": self._msg_id},
                    "content": {"status": "ok"},
                }),
                MCPGPUExecutor._ws_pack_default({
                    "header": {"msg_type": "status"},
                    "parent_header": {"msg_id": self._msg_id},
                    "content": {"execution_state": "idle"},
                }),
            ]

        def recv(self, timeout=None):
            return self._replies.pop(0)

    monkeypatch.setattr(websockets.sync.client, "connect", MagicMock(side_effect=lambda *a, **kw: FakeWS()))

    now = [1000.0]
    executor = MCPGPUExecutor(
        adopted.repo, OWNER, account_id=adopted.account, client=adopted.upstream.make_client()
    )
    scheduler = Scheduler(
        adopted.repo,
        config=fixtures.GpuConfig(real_enabled=True),
        provider_factory=adopted.provider,
        executor_factory=lambda _: executor,
        clock=lambda: now[0],
    )

    # First scheduler poll exhausts all 3 inner attempts (failures 1..3) -> durable poll retry, NOT failure.
    first = scheduler._run(job)
    assert first["state"] == "running"
    assert first["poll_retry_count"] == 1
    assert first["poll_retry_at"] > now[0]
    assert first.get("error_code") is None
    assert failures_remaining["n"] == 1

    # Advance past backoff: attempt 1 fails (failure 4), inner retry attempt 2 succeeds!
    now[0] = first["poll_retry_at"] + 1.0
    recovered = scheduler._run(first)
    assert recovered["state"] == "running"
    assert recovered["stage"] == "native_plugins_deps"
    assert recovered["poll_retry_count"] == 0
    assert recovered["poll_retry_at"] == 0
    assert failures_remaining["n"] == 0
    assert lease["id"] == recovered["lease_id"]


def test_adopted_start_retries_on_transient_proxy_refresh_connect_error(adopted, monkeypatch):
    loading = adopted.scheduler._prepare(adopted.job)
    assert loading["state"] == "loading"
    original = adopted.upstream.handler

    def fail_assignments(request):
        if request.url.path == "/tun/m/assignments":
            raise httpx.ConnectError("transient connect error")
        return original(request)

    monkeypatch.setattr(adopted.upstream, "handler", fail_assignments)
    monkeypatch.setattr("app.gpu.native.runtime_secrets", lambda *_: {})
    now = [2000.0]
    executor = MCPGPUExecutor(
        adopted.repo, OWNER, account_id=adopted.account, client=adopted.upstream.make_client()
    )
    scheduler = Scheduler(
        adopted.repo,
        config=fixtures.GpuConfig(real_enabled=True),
        provider_factory=adopted.provider,
        executor_factory=lambda _: executor,
        clock=lambda: now[0],
    )
    retried = scheduler._load(loading)
    assert retried["state"] == "loading"
    assert retried["start_retry_count"] == 1
    assert retried["start_retry_at"] == now[0] + 2
    assert retried.get("error_code") is None


def test_adopted_poll_fails_closed_immediately_on_identity_mismatch(adopted):
    job = adopted.repo.update(
        "jobs",
        adopted.job["id"],
        {"state": "running", "execution_id": "22222222-2222-4222-8222-222222222222"},
        OWNER,
    )
    adopted.repo.update("leases", adopted.lease["id"], {"kernel_id": "kern-1"}, OWNER)
    adopted.row["startedAt"] = "2026-12-01"
    executor = MCPGPUExecutor(
        adopted.repo, OWNER, account_id=adopted.account, client=adopted.upstream.make_client()
    )
    scheduler = Scheduler(
        adopted.repo,
        config=fixtures.GpuConfig(real_enabled=True),
        provider_factory=adopted.provider,
        executor_factory=lambda _: executor,
    )
    failed = scheduler._run(job)
    assert failed["state"] == "cleaning_up"
    assert failed["error_code"] == "gpu_poll_failed"
    assert not failed.get("poll_retry_count")
