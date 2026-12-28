from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from app import telegram_notify
from app.common import APIError
from app.db import Store
from app.gpu import account_admission as admission
from app.gpu import ccu
from app.gpu.account_health import require_drive_account
from app.gpu.account_lifecycle import bindings, change
from app.gpu.accounts import AccountService
from app.gpu.colab import GoogleColabProvider
from app.gpu.credential_lifecycle import acknowledge_auth_lost, handle_lease_auth_failure
from app.gpu.drive import DriveStorage
from app.gpu.google import GoogleAuthStateError, GoogleService, GoogleTransientRefreshError
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.security import decrypt_secret, encrypt_secret

OWNER = "credential-lifecycle-owner"
NOW = 2_000_000_000


@pytest.fixture
def repo(tmp_path):
    return Repository(Store(f"sqlite:///{tmp_path / 'studio.sqlite'}"))


def account(repo, ident, *, allowed=True, shared=None):
    return repo.create("accounts", OWNER, {
        "account_id": ident, "alias": ident, "enabled": True, "allow_allocation": allowed, "drive_account_id": shared,
    }, record_id=ident)


def credential(repo, ident, purpose="colab", *, access="old", refresh="refresh"):
    return repo.create("credentials", OWNER, {
        "provider": "google", "purpose": purpose, "account_id": ident, "auth_channel": "colab_cli",
        "client_id": "764086051850-fixture", "encrypted_client_secret": encrypt_secret("secret"),
        "encrypted_access_token": encrypt_secret(access), "encrypted_refresh_token": encrypt_secret(refresh),
        "expires_at": NOW + 3600,
    })


def oauth(repo, ident, handler):
    return GoogleService(repo, OWNER, account_id=ident, clock=lambda: NOW,
                         client=httpx.Client(transport=httpx.MockTransport(handler)))


def notification_config(repo):
    telegram_notify.save_config(repo, OWNER, {"enabled": True, "bot_token": "123456:abcdefghijklmnopqrstuv", "chat_id": "123456"})


def test_ccu_401_detects_revocation_on_tick_and_keeps_last_balance(repo, monkeypatch):
    account(repo, "primary")
    stored = credential(repo, "primary")
    notification_config(repo)
    ccu.sample_and_record(repo, OWNER, "primary", "manual", now=NOW - 60,
                          sampler=lambda *_: {"balance": 37.5, "assignments": 0})
    monkeypatch.setattr(ccu, "sampling_enabled", lambda: True)
    calls = []

    def upstream(request):
        calls.append(request.url.path)
        if request.url.path == "/token":
            return httpx.Response(400, json={"error": "invalid_grant", "error_description": "private-body"})
        assert request.headers["Authorization"] == "Bearer old"
        return httpx.Response(401)

    client = httpx.Client(transport=httpx.MockTransport(upstream))
    google = GoogleService(repo, OWNER, account_id="primary", clock=lambda: NOW, client=client)
    monkeypatch.setattr("app.gpu.colab.GoogleColabProvider", lambda *args, **kwargs:
                        GoogleColabProvider(*args, **kwargs, client=client, google=google))
    result = ccu.tick_ccu(repo, OWNER, now=NOW)
    value = result["snapshots"]["primary"]
    assert value["balance"] == 37.5 and value["balance_stale"]
    assert (value["error"], value["error_code"], value["consecutive_failures"]) == ("reauth_required", "invalid_grant", 0)
    assert ccu.balance_snapshots(repo, OWNER)["primary"]["balance"] == 37.5
    assert ccu.summarize(result["snapshots"])["stale_balance"] == 37.5
    assert calls == ["/tun/m/ccu-info", "/token"]
    assert repo.get("credentials", stored["id"], OWNER)["auth_subreason"] == "token_expired_or_revoked"
    assert repo.get("accounts", "primary", OWNER)["auth_status"] == "needs_reauth"
    deliveries = telegram_notify.list_recent_deliveries(repo, OWNER)
    assert [row["event_key"] for row in deliveries] == ["account_auth_revoked"]
    assert "private-body" not in str(deliveries)
    with pytest.raises(APIError) as error:
        admission._validate_allocation(repo, {"id": OWNER}, {"provider": "colab"})
    assert error.value.code == "ALL_ACCOUNTS_REAUTH_REQUIRED"



@pytest.mark.parametrize("purpose", ["colab", "drive", "drive_media"])
def test_valid_cached_token_401_retries_once_with_refreshed_token(repo, purpose):
    account(repo, "primary")
    credential(repo, "primary", "drive" if purpose.startswith("drive") else "colab")
    calls = []

    def upstream(request):
        calls.append(request.url.path)
        if request.url.path == "/token":
            return httpx.Response(200, json={"access_token": "fresh"})
        if request.headers["Authorization"] == "Bearer old":
            return httpx.Response(401)
        if purpose == "drive_media":
            return httpx.Response(200, content=b"example")
        return httpx.Response(200, json={"currentBalance": 3})

    google = oauth(repo, "primary", upstream)
    if purpose == "colab":
        provider = GoogleColabProvider(repo, OWNER, account_id="primary", client=google.client, google=google)
        assert provider.subscription()["paidComputeUnitsBalance"] == 3
    else:
        storage = DriveStorage({"id": "x", "owner_id": OWNER}, repo, account_id="primary", client=google.client, google=google)
        if purpose == "drive":
            assert storage._request("GET", storage.base_url + "/about").json()["currentBalance"] == 3
        else:
            assert storage._media_download("fixture", 7)[0] == 7
    assert len(calls) == 3 and calls[1] == "/token"
    assert google.status()["colab" if purpose == "colab" else "drive"]["auth_state"] == "healthy"


@pytest.mark.parametrize("status", [200, 400, 429, 503, "timeout", "html"])
def test_401_single_flight_across_repository_connections(repo, status, monkeypatch):
    account(repo, "primary")
    credential(repo, "primary")
    barrier = threading.Barrier(5)
    calls = []

    def upstream(request):
        calls.append(request.url.path)
        time.sleep(0.03)
        if status == 200:
            return httpx.Response(200, json={"access_token": "fresh"})
        if status == "timeout":
            raise httpx.ReadTimeout("upstream timeout")
        if status == "html":
            return httpx.Response(400, html="<html>not oauth</html>")
        return httpx.Response(status, json={"error": "invalid_grant"})

    def recover(_):
        other = Repository(Store(str(repo.store.engine.url)))
        google = oauth(other, "primary", upstream)
        barrier.wait(timeout=5)
        try:
            return google.access_token("colab", refresh_mode="recover_401", failed_token="old")
        except GoogleAuthStateError:
            return "dead"
        except GoogleTransientRefreshError:
            return "transient"

    from contextlib import contextmanager

    original_lock = Store.upload_lock
    contention = threading.Event()

    @contextmanager
    def observe_lock(store, identity):
        with original_lock(store, identity) as acquired:
            if not acquired:
                contention.set()
            yield acquired

    monkeypatch.setattr(Store, "upload_lock", observe_lock)
    with ThreadPoolExecutor(max_workers=5) as pool:
        with repo.store.upload_lock(f"google-oauth-refresh:{OWNER}:primary:colab") as acquired:
            assert acquired
            attempts = [pool.submit(recover, index) for index in range(5)]
            assert contention.wait(5)
            assert not calls
        outcomes = [attempt.result(timeout=5) for attempt in attempts]
    assert calls == ["/token"]
    assert outcomes == ["fresh" if status == 200 else "dead" if status == 400 else "transient"] * 5
    assert GoogleService(repo, OWNER, account_id="primary").status()["colab"]["auth_state"] == (
        "reauth_required" if status == 400 else "healthy"
    )


@pytest.mark.parametrize("late_success", [True, False])
def test_version_guard_adopts_new_import_even_if_old_refresh_finishes_late(repo, late_success):
    account(repo, "primary")
    stored = credential(repo, "primary")
    entered, resume = threading.Event(), threading.Event()

    def old_exchange(_):
        entered.set()
        assert resume.wait(5)
        return httpx.Response(200, json={"access_token": "late"}) if late_success else httpx.Response(400, json={"error": "invalid_grant"})

    old = oauth(repo, "primary", old_exchange)
    new = oauth(
        repo,
        "primary",
        lambda req: httpx.Response(200, json={"sub": "sub-primary", "email": "primary@example.com"})
        if req.url.path == "/v1/userinfo"
        else httpx.Response(200, json={"access_token": "imported"}),
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        attempt = pool.submit(old.access_token, "colab", refresh_mode="manual_probe")
        assert entered.wait(5)
        try:
            new.import_colab_cli({
                "client_id": "764086051850-fixture", "client_secret": "new-client-secret", "refresh_token": "new-refresh",
            })
        finally:
            resume.set()
        assert attempt.result(timeout=5) == "imported"
    after = repo.get("credentials", stored["id"], OWNER)
    assert decrypt_secret(after["encrypted_refresh_token"]) == "new-refresh"
    assert after["auth_state"] == "healthy"


@pytest.mark.parametrize("payload,state,reason", [
    ({"error": "invalid_client"}, "client_misconfigured", "oauth_client_misconfigured"),
    ({"error": "invalid_grant", "error_subtype": "invalid_rapt"}, "reauth_required", "reauth_policy_expired"),
])
def test_client_and_policy_errors_pause_cleanup_then_recheck(repo, payload, state, reason):
    account(repo, "primary")
    credential(repo, "primary")
    instance, lease, _ = leased_instance(repo)
    google = oauth(repo, "primary", lambda _: httpx.Response(400, json=payload))
    with pytest.raises(GoogleAuthStateError) as error:
        google.access_token("colab", refresh_mode="manual_probe")
    assert (error.value.auth_state, error.value.auth_subreason) == (state, reason)
    assert handle_lease_auth_failure(repo, lease, NOW, cleanup=True) == "paused"
    assert repo.get("instances", instance["id"], OWNER)["cleanup_next_epoch"] == NOW + 1800
    with pytest.raises(APIError, match="仅凭证失效"):
        acknowledge_auth_lost(repo, OWNER, instance["id"], NOW)
    repaired = oauth(repo, "primary", lambda _: httpx.Response(200, json={"access_token": "repaired"}))
    assert repaired.access_token("colab", refresh_mode="manual_probe") == "repaired"
    assert repo.get("leases", lease["id"], OWNER)["cleanup_next_epoch"] == NOW


def leased_instance(repo):
    job = repo.create("jobs", OWNER, {"state": "running", "provider": "colab", "account_id": "primary"})
    instance = repo.create("instances", OWNER, {"state": "busy", "provider": "colab", "account_id": "primary",
                                               "instance_pool": "native", "current_job_id": job["id"]})
    lease = repo.create("leases", OWNER, {"state": "active", "provider": "colab", "account_id": "primary",
                                         "instance_id": instance["id"], "owner_job_id": job["id"],
                                         "runtime_id": "fixture-runtime", "request_id": "fixture-request",
                                         "native_comfy": True, "handle": {"runtime_name": "runtimes/fixture"}})
    instance = repo.update("instances", instance["id"], {"lease_id": lease["id"]}, OWNER)
    repo.update("jobs", job["id"], {"instance_id": instance["id"], "lease_id": lease["id"]}, OWNER)
    return instance, lease, job


@pytest.mark.parametrize("reauthorize", [True, False])
def test_watchdog_isolation_allows_backup_and_supports_both_exits(repo, reauthorize):
    account(repo, "primary")
    account(repo, "backup")
    credential(repo, "primary")
    credential(repo, "backup")
    credential(repo, "backup", "drive")
    instance, lease, job = leased_instance(repo)
    google = oauth(repo, "primary", lambda _: httpx.Response(400, json={"error": "invalid_grant"}))
    with pytest.raises(GoogleAuthStateError):
        google.access_token("colab", refresh_mode="manual_probe")
    scheduler = Scheduler(repo, clock=lambda: NOW)
    assert scheduler._inspect_runtime(lease) == "stale"
    assert repo.get("jobs", job["id"], OWNER)["error_code"] == "colab_auth_revoked"
    assert not scheduler._has_capacity_blocker({"id": "next", "account_id": "backup"})
    assert scheduler._has_capacity_blocker({"id": "same", "account_id": "primary"})
    assert admission._validate_allocation(repo, {"id": OWNER}, {"provider": "colab"})["account_id"] == "backup"
    from app.gpu import recovery

    with ccu.transaction(repo, OWNER) as session:
        backup = recovery._select_recovery_account(repo, session, OWNER, "primary", True, "native", NOW)
        assert backup["account_id"] == "backup"
        assert recovery._select_recovery_account(repo, session, OWNER, "primary", False, "native", NOW) is None

    with pytest.raises(APIError) as error:
        admission._validate_allocation(repo, {"id": OWNER}, {"provider": "colab", "account_id": "primary"})
    assert error.value.code == "ACCOUNT_COLAB_REAUTH_REQUIRED"
    service = AccountService(repo, OWNER)
    with pytest.raises(APIError) as error:
        change(service, "primary", "archive", {})
    assert error.value.code == "ACCOUNT_HAS_ACTIVE_RESOURCES"
    if reauthorize:
        repaired = oauth(repo, "primary", lambda _: httpx.Response(200, json={"access_token": "fixed"}))
        assert repaired.access_token("colab", refresh_mode="manual_probe") == "fixed"
        assert repo.get("instances", instance["id"], OWNER)["state"] == "cleanup_pending"
        assert repo.get("leases", lease["id"], OWNER)["state"] == "cleanup_pending"
        class ReleasedRuntime:
            def inspect(self, handle):
                assert handle["runtime_name"] == "runtimes/fixture"
                return {"deleted": True, "missing": True}

        watchdog = Scheduler(repo, clock=lambda: NOW + 1, provider_factory=lambda _: ReleasedRuntime())
        watchdog.watchdog()
        ended = repo.get("instances", instance["id"], OWNER)
        assert ended["state"] == "deleted" and ended["runtime_deleted"] is True

    else:
        for _ in range(2):
            result = acknowledge_auth_lost(repo, OWNER, instance["id"], NOW)
            assert result["state"] == "deleted" and result["runtime_deleted"] is False
            assert result["remote_delete_source"] == "local_writeoff_auth_lost"
        assert change(service, "primary", "archive", {})["archived"]
        assert repo.get("jobs", job["id"], OWNER)["state"] == "failed"


def test_drive_independence_protection_and_atomic_migration(repo):
    account(repo, "shared", allowed=False)
    account(repo, "primary", shared="shared")
    account(repo, "backup")
    credential(repo, "primary")
    credential(repo, "backup")
    drive = credential(repo, "shared", "drive")
    service = AccountService(repo, OWNER)
    for kind in ("creation-api", "native-api"):
        repo.store.create("settings", OWNER, {"policy": {"account_id": "primary", "auto_start": True, "gpu": {"key": "gpu"}}},
                          record_id=f"{kind}:{OWNER}")
    from app.gpu.model_library import ModelLibrary
    from app.gpu.model_transfer_colab import transfer_settings_id

    ModelLibrary(repo, OWNER).save_storage("shared")
    repo.create("model_library", OWNER, {"drive_file_id": "fixture"})
    repo.create("files", OWNER, {"account_id": "primary"}, record_id=transfer_settings_id(OWNER))
    for operation in (lambda: change(service, "shared", "archive", {}), lambda: service.disconnect("shared"),
                      lambda: service.delete("shared"), lambda: change(service, "shared", "replace", {
                          "target_account_id": "backup", "migrate_kinds": ["model_library_storage"],
                      })):
        with pytest.raises(APIError) as error:
            operation()
        assert error.value.code == "MODEL_LIBRARY_STORAGE_IN_USE"
    assert not repo.get("credentials", drive["id"], OWNER).get("revoked")
    result = change(service, "primary", "replace", {
        "target_account_id": "backup", "migrate_kinds": ["native_api", "model_transfer"],
        "copy_account_settings": {"drive_account_id": True}, "archive_source": True,
    }, "replace-key")
    assert result["archived"] and len(result["migrated"]) == 2
    assert service.require("backup")["drive_account_id"] == "shared"
    row = repo.store.get("settings", f"native-api:{OWNER}", OWNER)
    assert row["policy"] == {"account_id": "backup", "auto_start": True, "gpu": {"key": "gpu"}}
    assert bindings(service, "shared")["bindings"][0]["model_count"] == 1
    google = oauth(repo, "shared", lambda _: httpx.Response(400, json={"error": "invalid_grant"}))
    with pytest.raises(GoogleAuthStateError):
        google.access_token("drive", refresh_mode="manual_probe")
    assert admission._validate_allocation(repo, {"id": OWNER}, {"provider": "colab"})["account_id"] == "backup"
    with pytest.raises(APIError) as error:
        require_drive_account(repo, OWNER, "backup")
    assert error.value.code == "DRIVE_ACCOUNT_REAUTH_REQUIRED"


def test_manual_probe_route_refreshes_unexpired_token_and_clears_auth_failure(repo, monkeypatch):
    from app import account_routes
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    account(repo, "primary")
    credential(repo, "primary")
    revoked = oauth(repo, "primary", lambda _: httpx.Response(400, json={"error": "invalid_grant"}))
    with pytest.raises(GoogleAuthStateError):
        revoked.access_token("colab", refresh_mode="manual_probe")
    refreshed = []

    def upstream(request):
        refreshed.append(request.url.path)
        return httpx.Response(200, json={"access_token": "fixed"})

    monkeypatch.setattr(account_routes, "service_google", lambda *_: oauth(repo, "primary", upstream))
    monkeypatch.setattr(ccu, "sample_account_balance", lambda *_: {"status": "ok", "balance": 24.0})
    app = FastAPI()
    app.state.repo = repo
    app.include_router(account_routes.router)
    app.dependency_overrides[account_routes.get_current_user_for_tests] = lambda: {"id": OWNER}
    path = "/api/gpu/accounts/primary/auth/check"
    with TestClient(app) as client:
        result = client.post(path, json={"purpose": "colab"})
        assert result.status_code == 200
        assert result.json()["data"]["colab_ok"]
        assert result.json()["data"]["balance"] == 24
        assert client.post(path, json={"purpose": "colab"}).status_code == 429
    assert refreshed == ["/token"]
    assert repo.get("accounts", "primary", OWNER)["connected"] is True


def test_native_admission_and_instance_allocation_bypass_other_accounts_auth_quarantine(repo, monkeypatch):
    from app.gpu import native
    from app.gpu.account_selection import DEFAULT_GPU_STRATEGY
    from app.gpu.compute import GpuConfig
    from app.gpu.instances import InstanceService

    account(repo, "primary")
    account(repo, "backup")
    credential(repo, "primary")
    credential(repo, "backup")
    credential(repo, "backup", "drive")
    instance, lease, _ = leased_instance(repo)
    revoked = oauth(repo, "primary", lambda _: httpx.Response(400, json={"error": "invalid_grant"}))
    with pytest.raises(GoogleAuthStateError):
        revoked.access_token("colab", refresh_mode="manual_probe")
    assert handle_lease_auth_failure(repo, lease, NOW) == "quarantined"
    spec = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
    body = {"spec": {"key": spec}}
    config = GpuConfig(enabled=True, real_enabled=True, unit_rate=0.1)
    validated = (config, {"retain_idle_minutes": 20, "max_runtime_minutes": 60}, {}, "a" * 40, None, DEFAULT_GPU_STRATEGY, "cloudflare_tunnel", "colab_cli")
    monkeypatch.setattr(native, "_validate_admit_request", lambda *args, **kwargs: validated)
    job = native._admit_locked(repo, OWNER, body, "native-backup-idem")
    assert job["warnings"] and job["auto_select_account"]
    allocated = InstanceService(repo, config=config).allocate(job)
    assert allocated["account_id"] == "backup"
    assert repo.get("instances", instance["id"], OWNER)["state"] == "quarantined"
