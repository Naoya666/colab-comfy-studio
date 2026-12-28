"""End-to-end regression tests for Colab REST credential and allocation safeguards."""

import time

import httpx
import pytest
from app.gpu import colab_rest_quota as quota
from app.gpu.accounts import AccountService
from app.gpu.google import GoogleOAuthError, GoogleService
from app.presenters import public_job, public_job_summary
from app.security import decrypt_secret

from tests.gpu import test_colab_rest_phase1_auth as auth
from tests.gpu import test_colab_rest_phase3_quota_retry as runtime


@pytest.fixture
def account(monkeypatch, offline_gate):
    auth._setup_env(monkeypatch)
    store, repo = runtime._make_store()
    aid = AccountService.default_account_id(auth.OWNER)
    auth._seed_account(repo, aid)
    return store, repo, aid


def authorize_bob(google):
    return google._save_cli_credential(
        client_id=auth.CLI_CLIENT_ID,
        client_secret=auth.CLI_CLIENT_SECRET,
        access="bob-access",
        refresh="bob-refresh",
        expires_in=3600,
        scope="openid https://www.googleapis.com/auth/colaboratory",
        google_sub="bob",
    )


def test_default_account_disconnect_protects_live_lease(account, monkeypatch):
    store, repo, aid = account
    auth._seed_cli(repo, aid)
    cred = auth._seed_rest(repo, aid)
    lease = repo.create(
        "leases",
        auth.OWNER,
        dict(
            provider="colab",
            account_id=aid,
            allocation_channel="colab_rest",
            state="active",
        ),
    )
    client = auth._make_app(store, repo)
    body = {"purpose": "colab_rest"}
    scoped = client.post(
        f"/api/gpu/accounts/{aid}/auth/disconnect", json=body, headers={"Idempotency-Key": "scoped"}
    )
    assert scoped.status_code == 409
    app = auth.main.app
    monkeypatch.setitem(
        app.dependency_overrides, auth.current_user, lambda: dict(id=auth.OWNER, role="admin")
    )
    monkeypatch.setitem(app.dependency_overrides, auth.get_store, lambda: store)
    legacy = auth.TestClient(app).post("/api/gpu/auth/google/disconnect", json=body)
    revoked = repo.get("credentials", cred["id"], auth.OWNER)["revoked"]
    assert (legacy.status_code, revoked, repo.get("leases", lease["id"], auth.OWNER)["state"]) == (
        409,
        False,
        "active",
    )


def test_unknown_legacy_subject_is_locked_during_active_lease(account):
    _, repo, aid = account
    auth._seed_cli(repo, aid, google_sub=None)
    repo.create(
        "leases",
        auth.OWNER,
        dict(
            provider="colab",
            account_id=aid,
            allocation_channel="colab_cli",
            state="active",
            tunnel_endpoint="gpu-t4-old",
        ),
    )
    google = GoogleService(repo, auth.OWNER, account_id=aid)
    with pytest.raises(GoogleOAuthError):
        authorize_bob(google)


def test_stale_userinfo_cannot_relabel_new_cli_token(account, monkeypatch):
    _, repo, aid = account
    auth._seed_cli(repo, aid, google_sub=None)
    google = GoogleService(repo, auth.OWNER, account_id=aid)

    def slow_userinfo(token):
        if token == "cli-access":
            authorize_bob(google)
        return "alice", None

    monkeypatch.setattr(google, "_fetch_google_identity", slow_userinfo)
    accepted = False
    try:
        google.start("colab_rest")
        state = next(x for x in repo.list("credentials", auth.OWNER) if x["purpose"] == "_oauth_state")
        google._persist_web_oauth_tokens(
            state,
            dict(access_token="alice-rest", refresh_token="alice-refresh"),
            client_id=auth.WEB_CLIENT_ID,
        )
        accepted = quota.rest_credential_identity(
            repo.get("accounts", aid, auth.OWNER), repo.list("credentials", auth.OWNER)
        )[0]
    except GoogleOAuthError:
        pass
    cred = google._credential("colab")
    assert decrypt_secret(cred["encrypted_refresh_token"]) == "bob-refresh"
    assert (cred["google_sub"], accepted) == ("bob", False)


def test_drive_only_slot_unknown_identity_defaults_to_local_disconnect(account):
    _, repo, aid = account
    auth._seed_cli(repo, aid)
    auth._seed_rest(repo, aid)
    auth._seed_account(repo, "drive-only")
    calls = []

    def handler(req):
        calls.append(req.url.path)
        return httpx.Response(200, json={})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        google = GoogleService(repo, auth.OWNER, account_id="drive-only", client=client)
        google._persist_web_oauth_tokens(
            dict(owner_id=auth.OWNER, account_id="drive-only", oauth_purpose="drive"),
            dict(access_token="drive", refresh_token="drive-refresh"),
            client_id=auth.WEB_CLIENT_ID,
        )
        result = AccountService(repo, auth.OWNER).disconnect_purpose(
            "drive-only",
            {"purpose": "drive"},
            google_factory=lambda: google,
        )
    assert (result["revoke_remote"], calls) == (False, [])


@pytest.mark.parametrize(
    "scenario",
    [
        "post_412",
        "get_429",
        "identity_read",
        "missing_subject",
        "missing_reservation",
        "pool_timeout",
        "pool_after_401",
        "read_timeout",
        "pending_rate",
        "immediate_rate",
        "pending_user_rate",
        "pending_ok",
        "pending_no_stock",
    ],
)
def test_create_accounting(monkeypatch, offline_gate, scenario):
    runtime._setup_native_env(monkeypatch)
    monkeypatch.setattr(runtime.native, "close_ssh_session", lambda *args, **kwargs: None)
    store, repo = runtime._make_store()
    owner = runtime.OWNER
    runtime._seed_account(repo, "A", "A", cu_balance=80.0)
    runtime._seed_account(repo, "B", "B", cu_balance=50.0)
    limit = 2 if scenario.startswith("pending_") or scenario == "immediate_rate" else 1
    quota.save_rest_allocation_retry_settings(store, owner, {"enabled": True, "max_total_attempts": limit})

    def sample(r, o, acct, src, **kw):
        data = dict(balance=80.0 if acct == "A" else 50.0, sampled_at=time.time(), error=None)
        with runtime.ccu.transaction(r, o) as session:
            runtime.ccu.setting(session, runtime.ccu._snapshot_key(o, acct), data, o)
        return data

    monkeypatch.setattr(runtime.ccu, "sample_and_record", sample)
    posts = []
    clients = []

    def factory(job):
        acct = job["account_id"]

        def handler(req):
            if req.url.path.endswith("/runtimespecs"):
                if scenario == "get_429":
                    return httpx.Response(429, json={})
                return httpx.Response(
                    200, json={"runtimeSpecs": [{"key": runtime.SPEC_L4, "eligible": True}]}
                )
            rate_limited = scenario in {"pending_rate", "immediate_rate", "pending_user_rate"} and acct == "A"
            limit_name = "PerUserPerProject" if scenario == "pending_user_rate" else "PerProject"
            rate_error = {
                "code": 8,
                "message": "PRIVATE_PROVIDER_MESSAGE",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "RATE_LIMIT_EXCEEDED",
                        "metadata": {"quota_limit": "CreateRuntimeRequestsPerMinute" + limit_name},
                    }
                ],
            }
            if req.method == "POST":
                if scenario == "pool_timeout":
                    raise httpx.PoolTimeout("no connection")
                if scenario == "pool_after_401" and posts:
                    raise httpx.PoolTimeout("no second connection")
                posts.append(acct)
                if scenario == "pool_after_401":
                    return httpx.Response(401)
                if scenario == "read_timeout":
                    raise httpx.ReadTimeout("response lost")
                if scenario == "immediate_rate":
                    return httpx.Response(
                        200, json={"name": "operations/op-" + acct, "done": True, "error": rate_error}
                    )
                if scenario.startswith("pending_"):
                    return httpx.Response(200, json={"name": "operations/op-" + acct, "done": False})
                return httpx.Response(412, json={})
            out_of_stock = scenario == "pending_no_stock" and acct == "A"
            if req.url.path.startswith("/v1/operations/"):
                done = {"name": "operations/op-" + acct, "done": True}
                if rate_limited:
                    done["error"] = rate_error
                elif out_of_stock:
                    detail = {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "NO_RUNTIMES",
                    }
                    done["error"] = {"code": 8, "details": [detail]}
                return httpx.Response(200, json=done)
            if (
                req.url.path.startswith("/v1beta/runtimes/")
                and scenario.startswith("pending_")
                and not out_of_stock
                and not rate_limited
            ):
                return httpx.Response(
                    200,
                    json={
                        "runtimeSpec": runtime.SPEC_L4,
                        "connectionInfo": {
                            "url": "https://8080-gpu-l4-test.prod.r.colab.dev",
                            "token": "fake",
                            "expireTime": "2099-01-01T00:00:00Z",
                        },
                    },
                )
            return httpx.Response(404, json={})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        clients.append(client)
        google = GoogleService(repo, owner, account_id=acct, client=client)
        if scenario == "pool_after_401":
            monkeypatch.setattr(google, "access_token", lambda *args, **kwargs: "fake")
        if scenario == "missing_reservation":
            monkeypatch.setattr(quota, "mark_rest_create_sent", lambda *args: False)
        if scenario in {"identity_read", "missing_subject"}:
            original = google._credential

            def read(purpose, *args, **kwargs):
                if purpose == "colab_rest" and "account_id" in kwargs:
                    if scenario == "missing_subject":
                        return {**original(purpose, *args, **kwargs), "google_sub": ""}
                    raise RuntimeError("simulated credential lookup failure before reservation")
                return original(purpose, *args, **kwargs)

            monkeypatch.setattr(google, "_credential", read)
        return runtime.GoogleColabProvider(
            repo, owner, account_id=acct, allocation_channel="colab_rest", google=google, client=client
        )

    job = runtime.native.admit(
        repo, owner, {"allocation_channel": "colab_rest", "spec": {"key": runtime.SPEC_L4}}, "audit-case"
    )
    sched = runtime.Scheduler(
        repo,
        provider_factory=factory,
        executor_factory=lambda j: runtime.MockGPUExecutor(),
        config=runtime.GpuConfig(enabled=True, real_enabled=True, create_retries=0),
    )
    try:
        for _ in range(20):
            sched.tick()
            cur = repo.get("jobs", job["id"], owner)
            if cur["state"] in ("failed", "running", "loading"):
                break
    finally:
        for client in clients:
            client.close()
    with store.Session() as session:
        events = [
            row.state
            for row in session.scalars(
                runtime.select(runtime.ColabRestQuotaEventRow).order_by(
                    runtime.ColabRestQuotaEventRow.reserved_at_epoch
                )
            )
        ]
    used = (cur.get("allocation_retry") or {}).get("total_attempts_used")
    if scenario == "post_412":
        assert (len(posts), used) == (1, 1)
        assert cur["error_code"] == quota.ERR_ATTEMPT_BUDGET_EXHAUSTED
    elif scenario == "get_429":
        assert posts == [] and used == 0
        assert cur["state"] == "waiting_for_capacity"
        assert cur["retry_not_before_epoch"] > time.time()
    elif scenario in {"identity_read", "missing_subject", "missing_reservation"}:
        assert not posts and used == 0
        assert cur["error_code"] == "colab_rest_reservation_failed"
    elif scenario == "pool_timeout":
        assert not posts and events == ["failed_before_send"] and used == 0
        assert cur["state"] == "waiting_for_capacity"
        assert not [lease for lease in repo.list("leases", owner) if lease["state"] != "deleted"]
    elif scenario == "pool_after_401":
        assert posts == ["A"] and events == ["failed_unknown"] and used == 1
        assert cur["state"] == "failed"
    elif scenario == "read_timeout":
        assert posts == ["A"] and events == ["sent"]
        assert cur["state"] == "cleanup_pending"
    elif scenario in {"immediate_rate", "pending_rate"}:
        assert posts == ["A"] and events == ["rate_limited_project"] and used == 1
        assert cur["state"] == "waiting_for_capacity"
        retry = cur["allocation_retry"]
        assert retry["cooldown_scope"] == "project"
        assert retry["last_error_code"] == quota.ERR_RATE_LIMITED
        assert "PRIVATE_PROVIDER_MESSAGE" not in str(retry)
    elif scenario == "pending_user_rate":
        assert posts == ["A", "B"] and events == ["rate_limited_user", "succeeded"] and used == 2
    elif scenario == "pending_ok":
        assert events == ["succeeded"] and used == 1
    elif scenario == "pending_no_stock":
        assert posts == ["A", "B"] and events == ["no_runtimes", "succeeded"] and cur["state"] == "loading"
        assert used == 2 and cur["allocation_retry"]["attempts_by_account"] == {"A": 1, "B": 1}


@pytest.mark.parametrize(
    "invalid",
    [
        {"revoke_remote": "false", "confirm_project_scope_revoke": "false"},
        {"revoke_remote": True, "confirm_project_scope_revoke": "false"},
        {"revoke_remote": None},
    ],
)
def test_legacy_disconnect_rejects_non_boolean_options(account, monkeypatch, invalid):
    store, repo, aid = account
    auth._seed_cli(repo, aid)
    auth._seed_rest(repo, aid)
    drive = auth._seed_drive(repo, aid)
    revoked = []

    def record(self, cred):
        revoked.append(cred["purpose"])
        return True

    monkeypatch.setattr(GoogleService, "revoke_credential", record)
    app = auth.main.app
    monkeypatch.setitem(
        app.dependency_overrides, auth.current_user, lambda: dict(id=auth.OWNER, role="admin")
    )
    monkeypatch.setitem(app.dependency_overrides, auth.get_store, lambda: store)
    response = auth.TestClient(app).post(
        "/api/gpu/auth/google/disconnect",
        json={"purpose": "colab_rest", **invalid},
    )
    drive_state = repo.get("credentials", drive["id"], auth.OWNER)["auth_state"]
    assert (response.status_code, revoked, drive_state) == (422, [], "healthy")


def test_legacy_cli_can_reauthorize_only_after_verifying_old_token(account, monkeypatch):
    _, repo, aid = account
    auth._seed_cli(repo, aid, google_sub=None)
    repo.create("leases", auth.OWNER, {"account_id": aid, "state": "cleanup_pending", "provider": "colab"})
    google = GoogleService(repo, auth.OWNER, account_id=aid)
    checked = []

    def verify(token):
        checked.append(token)
        return "bob", None

    monkeypatch.setattr(google, "_fetch_google_identity", verify)
    authorize_bob(google)
    assert checked == ["cli-access"]
    assert google._credential("colab")["google_sub"] == "bob"


def test_confirmed_drive_revoke_still_protects_other_slots_live_lease(account, monkeypatch):
    _, repo, aid = account
    auth._seed_rest(repo, aid)
    auth._seed_account(repo, "storage")
    drive = auth._seed_drive(repo, "storage")
    google = GoogleService(repo, auth.OWNER, account_id="storage")
    monkeypatch.setattr(google, "revoke_credential", lambda _: pytest.fail("unexpected remote revoke"))
    original = google._commit_refresh

    def create_lease_before_commit(*args, **kwargs):
        # Simulate a lease appearing after the route's preflight.
        repo.create(
            "leases",
            auth.OWNER,
            {
                "state": "creating",
                "allocation_channel": "colab_rest",
                "provider": "colab",
            },
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(google, "_commit_refresh", create_lease_before_commit)
    with pytest.raises(GoogleOAuthError) as denied:
        google.disconnect("drive", revoke_remote=True, confirm_project_scope_revoke=True)
    assert (denied.value.status_code, denied.value.error_code) == (409, "ACCOUNT_ACTIVE_LEASE_EXISTS")
    assert not repo.get("credentials", drive["id"], auth.OWNER)["revoked"]


@pytest.mark.parametrize("operation", ["archive", "disconnect", "delete"])
def test_bulk_removal_preserves_shared_drive_project(account, monkeypatch, operation):
    _, repo, aid = account
    auth._seed_rest(repo, aid)
    auth._seed_drive(repo, aid)
    service = AccountService(repo, auth.OWNER)
    monkeypatch.setattr(
        GoogleService, "revoke_credential", lambda *_: pytest.fail("unexpected remote revoke")
    )
    if operation == "archive":
        auth.lifecycle_change(service, aid, "archive", {"revoke_remote": True})
    elif operation == "disconnect":
        assert not service.disconnect(aid)["remote_confirmed"]
    else:
        service.delete(aid, revoke_remote=True)


@pytest.mark.parametrize("subject,shared", [("sub-alice", True), ("bob", False)])
def test_drive_uses_its_own_verified_subject(account, monkeypatch, subject, shared):
    _, repo, aid = account
    auth._seed_rest(repo, aid, google_sub="sub-alice")
    auth._seed_account(repo, "storage")
    auth._seed_cli(repo, "storage", google_sub="sub-alice")
    google = GoogleService(repo, auth.OWNER, account_id="storage")
    monkeypatch.setattr(google, "_fetch_google_identity", lambda _: (subject, None))
    google._persist_web_oauth_tokens(
        dict(owner_id=auth.OWNER, account_id="storage", oauth_purpose="drive"),
        dict(
            access_token="drive",
            refresh_token="refresh",
            scope="openid https://www.googleapis.com/auth/drive.file",
        ),
        client_id=auth.WEB_CLIENT_ID,
    )
    assert google._credential("drive")["google_sub"] == subject
    assert bool(google.shared_web_oauth_siblings("drive")) is shared


def test_last_job_attempt_is_reserved_atomically(tmp_path, offline_gate):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    store, repo = runtime._make_store(tmp_path)
    job = runtime._seed_rest_job(repo, max_allocation_attempts=1)
    quota.save_rest_allocation_retry_settings(
        store, runtime.OWNER, {"enabled": True, "max_total_attempts": 5}
    )
    start = Barrier(2)

    def reserve(account):
        start.wait(timeout=5)
        return quota.reserve_rest_create_slot(
            store,
            runtime.OWNER,
            request_id="req-" + account,
            job_id=job["id"],
            lease_id="l-" + account,
            account_id=account,
            google_sub="sub-" + account,
            gcp_project_key="project-" + account,
            spec_id="L4",
            now=1_800_000_000,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, ("A", "B")))
    assert sum(r["reserved"] for r in results) == 1
    rejected = next(r for r in results if not r["reserved"])
    assert rejected["quota"]["error_code"] == quota.ERR_ATTEMPT_BUDGET_EXHAUSTED
    with store.Session() as session:
        assert sum(quota.job_attempts_in_tx(session, runtime.OWNER, job["id"]).values()) == 1


def test_repeated_spec_rate_limits_stop_without_spending_creation_budget(offline_gate):
    store, repo = runtime._make_store()
    now = 1_800_000_000.0
    owner = runtime.OWNER
    runtime._seed_account(repo, "A", "A", cu_balance=80.0, cu_sampled_at=now)
    quota.save_rest_allocation_retry_settings(store, owner, {"enabled": True, "max_total_attempts": 1})
    job = runtime._seed_rest_job(repo, account_id="A", state="cleaning_up")
    for failure in range(1, 4):
        job = repo.update("jobs", job["id"], {"account_id": "A", "state": "cleaning_up"}, owner)
        deferred = runtime.allocation_retry.maybe_defer_allocation_retry(
            repo,
            job,
            None,
            now,
            error_code="COLAB_REST_RATE_LIMITED",
            error_details={"http_status": 429, "phase": "list_specs"},
        )
        saved = repo.get("jobs", job["id"], owner)
        retry = saved["allocation_retry"]
        assert retry["total_attempts_used"] == 0 and retry["attempts_by_account"] == {}
        if failure < 3:
            assert deferred and deferred["retry_not_before_epoch"] >= now + 65
            now = deferred["retry_not_before_epoch"]
        else:
            assert deferred is None and retry["phase"] == "aborted"
            assert saved["error_code"] == "COLAB_REST_RATE_LIMITED"


def test_job_channel_survives_public_serialization(offline_gate):
    job = {"id": "example", "allocation_channel": "colab_rest", "provider": "colab", "state": "queued"}
    assert [fn(job).get("allocation_channel") for fn in (public_job, public_job_summary)] == [
        "colab_rest"
    ] * 2


def test_choose_ready_project_before_deduplicating_subject(monkeypatch, offline_gate):
    runtime._setup_native_env(monkeypatch)
    store, repo = runtime._make_store()
    owner = runtime.OWNER
    for aid, balance, project in [("A", 80, "1111"), ("B", 50, "2222")]:
        runtime._seed_account(
            repo,
            aid,
            aid,
            google_sub="same",
            cu_balance=balance,
            gcp_client_id=project + "-app.apps.googleusercontent.com",
        )
    now = time.time()
    quota.reserve_rest_create_slot(
        store,
        owner,
        request_id="older",
        lease_id="l",
        job_id="j",
        account_id="other",
        google_sub="other",
        gcp_project_key="1111",
        spec_id="L4",
        now=now - 1,
    )
    quota.mark_rest_create_rate_limited(store, owner, "older", scope="project", now=now)
    overview = quota.rest_quota_overview(repo, owner)
    assert [a["account_id"] for a in overview["accounts"] if a["rest_ready"]] == ["B"]
    job = runtime._seed_rest_job(repo)
    monkeypatch.setattr(runtime.native_admission, "verify_live", lambda *a, **kw: now)
    assert runtime.native_admission.select_verified_account(repo, job)[0] == "B"
    with store.Session() as session:
        candidates = runtime.allocation_retry._resolve_rest_candidates_in_tx(
            repo,
            session,
            owner,
            job,
            now=now,
            rest_cfg=quota.rest_allocation_retry_settings(store, owner),
            excluded_ids=set(),
            ineligible_pairs=set(),
            attempts_by_account={},
            target_spec=runtime.SPEC_L4,
        )
    assert [e["account_id"] for e in candidates["ready_now"]] == ["B"]
    assert candidates["short_wait"] == []


def test_bootstrap_retry_does_not_require_new_create_quota(monkeypatch, offline_gate):
    runtime._setup_native_env(monkeypatch)
    store, repo = runtime._make_store()
    owner = runtime.OWNER
    runtime._seed_account(repo, "A", "A")
    now = time.time()
    common = dict(
        allocation_channel="colab_rest", account_id="A", idle_deadline_at=now + 600, provider="colab"
    )
    repo.create(
        "instances",
        owner,
        dict(
            **common,
            state="retained_idle",
            native_bootstrap_failed=True,
            runtime_spec_reported={"key": runtime.SPEC_L4},
            lease_id="lease-a",
            instance_pool="native",
        ),
        record_id="inst-a",
    )
    repo.create(
        "leases",
        owner,
        dict(
            **common,
            state="idle",
            native_ready=False,
            native_comfy=True,
            instance_id="inst-a",
            allocation_confirmed=True,
            handle={"runtime_name": "runtimes/live"},
        ),
        record_id="lease-a",
    )
    quota.save_rest_allocation_retry_settings(
        store, owner, {"enforce_local_window_limits": True, "quota_per_user_per_4hours": 1}
    )
    quota.reserve_rest_create_slot(
        store,
        owner,
        request_id="previous",
        lease_id="lease-a",
        job_id="original",
        account_id="A",
        google_sub="sub-A",
        gcp_project_key="123456789012",
        spec_id="L4",
        now=now - 200,
    )
    quota.mark_rest_create_outcome(store, owner, "previous", state="succeeded", now=now - 190)
    job = runtime.native.admit(
        repo,
        owner,
        dict(allocation_channel="colab_rest", spec={"key": runtime.SPEC_L4}, instance_id="inst-a"),
        "retry-bootstrap",
    )
    assert job["native_standby_retry"] and job["requested_instance_id"] == "inst-a"
    assert "retry_not_before_epoch" not in job
    monkeypatch.setattr(
        runtime.ccu, "sample_and_record", lambda *args, **kwargs: runtime.ccu.snapshots(repo, owner)["A"]
    )
    sched = runtime.Scheduler(
        repo,
        provider_factory=lambda _: pytest.fail("standby must not create a new runtime"),
        executor_factory=lambda j: runtime.MockGPUExecutor(),
        config=runtime.GpuConfig(enabled=True, real_enabled=True, create_retries=0),
    )
    assert not job.get("instance_id")
    job = repo.update("jobs", job["id"], {"state": "waiting_for_capacity"}, owner)
    claimed = sched._allocate_instance(job)
    assert claimed.get("lease_id") == "lease-a", claimed.get("error_message")
    assert claimed["instance_id"] == "inst-a" and claimed["selection_reason"] == "requested_instance"
    assert repo.get("leases", "lease-a", owner)["owner_job_id"] == job["id"]


def test_initial_wait_is_visible_in_native_status(monkeypatch, offline_gate):
    runtime._setup_native_env(monkeypatch)
    store, repo = runtime._make_store()
    owner = runtime.OWNER
    runtime._seed_account(repo, "A", "A")
    quota.save_rest_allocation_retry_settings(store, owner, {"enabled": True})
    quota.reserve_rest_create_slot(
        store,
        owner,
        request_id="previous",
        lease_id="lease",
        job_id="original",
        account_id="A",
        google_sub="sub-A",
        gcp_project_key="123456789012",
        spec_id="L4",
    )
    job = runtime.native.admit(
        repo, owner, dict(allocation_channel="colab_rest", spec={"key": runtime.SPEC_L4}), "throttled-first"
    )
    assert job["retry_not_before_epoch"] > time.time()
    summary = repo.list_history_jobs_page(owner)["items"][0]
    assert public_job_summary(summary)["allocation_channel"] == "colab_rest"
    assert public_job_summary(summary)["allocation_retry"]["next_retry_at"] == job["retry_not_before_epoch"]
    sched = runtime.Scheduler(
        repo,
        executor_factory=lambda j: runtime.MockGPUExecutor(),
        config=runtime.GpuConfig(enabled=True, real_enabled=True, create_retries=0),
    )
    sched.tick()
    sched.tick()
    client = runtime._build_test_client(store, repo)
    status = client.get("/api/gpu/native/status").json()["data"]
    assert status["state"] == "waiting_for_capacity"
    assert (status.get("allocation_retry") or {}).get("next_retry_at") == job["retry_not_before_epoch"]

    retry = status["allocation_retry"]
    assert retry["active"] and retry["phase"] == "waiting"
    assert retry["total_attempts_used"] == 0 and retry["next_spec"] == runtime.SPEC_L4
