"""Phase 1 tests: dual-credential model, strict google_sub identity checks,
safe project-scoped disconnect isolation, legacy entry closure, and REST probe.
"""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from app import account_routes, main, oauth_config_routes
from app.common import APIError, current_user, get_store
from app.config import settings
from app.db import Store
from app.gpu.account_lifecycle import change as lifecycle_change
from app.gpu.accounts import AccountService
from app.gpu.credential_lifecycle import handle_lease_auth_failure
from app.gpu.google import (
    COLAB_REST_SCOPES,
    GoogleAuthStateError,
    GoogleOAuthError,
    GoogleService,
    extract_gcp_project_key,
    extract_gcp_project_number,
    mask_google_email,
    parse_service_disabled_error,
)
from app.gpu.repository import Repository
from app.security import decrypt_secret, encrypt_secret
from cryptography.fernet import Fernet
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

OWNER = "phase1-owner"
NOW = 2_000_000_000
WEB_CLIENT_ID = "123456789012-webapp.apps.googleusercontent.com"
WEB_CLIENT_SECRET = "web-oauth-secret-123"
CLI_CLIENT_ID = "764086051850-cli.apps.googleusercontent.com"
CLI_CLIENT_SECRET = "cli-oauth-secret-123"


def _setup_env(monkeypatch):
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(settings, "site_url", "https://studio.example")
    monkeypatch.setenv("GPU_GOOGLE_CLIENT_ID", WEB_CLIENT_ID)
    monkeypatch.setenv("GPU_GOOGLE_CLIENT_SECRET", WEB_CLIENT_SECRET)
    monkeypatch.setenv("GPU_COLAB_CLI_CLIENT_ID", CLI_CLIENT_ID)
    monkeypatch.setenv("GPU_COLAB_CLI_CLIENT_SECRET", CLI_CLIENT_SECRET)
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)


def _seed_account(repo: Repository, account_id: str, alias: str | None = None) -> dict:
    return repo.create(
        "accounts",
        OWNER,
        {"account_id": account_id, "alias": alias or account_id, "enabled": True, "allow_allocation": True},
        record_id=account_id,
    )


def _seed_cli(
    repo: Repository,
    account_id: str,
    *,
    google_sub: str | None = "sub-alice",
    google_email: str | None = "al***e@gmail.com",
    access: str = "cli-access",
    refresh: str = "cli-refresh",
    auth_channel: str = "colab_cli",
    auth_state: str = "healthy",
) -> dict:
    data = {
        "provider": "google",
        "purpose": "colab",
        "account_id": account_id,
        "auth_channel": auth_channel,
        "client_id": CLI_CLIENT_ID if auth_channel == "colab_cli" else None,
        "encrypted_client_secret": encrypt_secret(CLI_CLIENT_SECRET) if auth_channel == "colab_cli" else None,
        "encrypted_access_token": encrypt_secret(access),
        "encrypted_refresh_token": encrypt_secret(refresh),
        "expires_at": NOW + 3600,
        "scope": "openid https://www.googleapis.com/auth/colaboratory",
        "auth_state": auth_state,
        "revoked": False,
        "credential_version": 1,
    }
    if google_sub is not None:
        data["google_sub"] = google_sub
    if google_email is not None:
        data["google_email"] = google_email
    return repo.create("credentials", OWNER, data)


def _seed_rest(
    repo: Repository,
    account_id: str,
    *,
    google_sub: str = "sub-alice",
    access: str = "rest-access",
    refresh: str = "rest-refresh",
    client_id: str = WEB_CLIENT_ID,
) -> dict:
    return repo.create(
        "credentials",
        OWNER,
        {
            "provider": "google",
            "purpose": "colab_rest",
            "account_id": account_id,
            "auth_channel": "web_oauth",
            "client_id": client_id,
            "gcp_project_number": extract_gcp_project_number(client_id),
            "gcp_project_key": extract_gcp_project_key(client_id),
            "encrypted_client_secret": None,
            "encrypted_access_token": encrypt_secret(access),
            "encrypted_refresh_token": encrypt_secret(refresh),
            "expires_at": NOW + 3600,
            "scope": " ".join(COLAB_REST_SCOPES),
            "google_sub": google_sub,
            "google_email": "al***e@gmail.com",
            "auth_state": "healthy",
            "revoked": False,
        },
    )


def _seed_drive(
    repo: Repository,
    account_id: str,
    *,
    access: str = "drive-access",
    refresh: str = "drive-refresh",
    client_id: str | None = WEB_CLIENT_ID,
) -> dict:
    return repo.create(
        "credentials",
        OWNER,
        {
            "provider": "google",
            "purpose": "drive",
            "account_id": account_id,
            "auth_channel": "web_oauth",
            "client_id": None,
            "gcp_project_number": extract_gcp_project_number(client_id) if client_id else None,
            "gcp_project_key": extract_gcp_project_key(client_id) if client_id else None,
            "encrypted_client_secret": None,
            "encrypted_access_token": encrypt_secret(access),
            "encrypted_refresh_token": encrypt_secret(refresh),
            "expires_at": NOW + 3600,
            "scope": "https://www.googleapis.com/auth/drive.file",
            "auth_state": "healthy",
            "revoked": False,
        },
    )


def _make_app(st: Store, repo: Repository, mock_http: httpx.Client | None = None, monkeypatch=None):
    app = FastAPI()

    @app.exception_handler(APIError)
    async def api_error_handler(_request: Request, exc: APIError):
        return JSONResponse(
            {"data": None, "error": {"code": exc.code, "message": exc.message, "detail": exc.detail}},
            status_code=exc.status,
        )

    app.state.store = st
    app.state.repo = repo
    app.include_router(account_routes.router)
    app.include_router(oauth_config_routes.router)
    app.dependency_overrides[account_routes.get_current_user_for_tests] = lambda: {"id": OWNER, "role": "admin"}
    app.dependency_overrides[current_user] = lambda: {"id": OWNER, "role": "admin"}
    app.dependency_overrides[get_store] = lambda: st
    if mock_http is not None and monkeypatch is not None:
        monkeypatch.setattr(
            account_routes,
            "service_google",
            lambda _req, owner_id, acc_id: GoogleService(
                repo, owner_id, account_id=acc_id, client=mock_http, clock=lambda: NOW,
            ),
        )
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Helpers & Legacy Web OAuth Entry Closure (P1-9)
# ---------------------------------------------------------------------------


def test_helpers_project_extraction_masking_and_service_disabled_parser():
    assert extract_gcp_project_number(WEB_CLIENT_ID) == "123456789012"
    assert extract_gcp_project_key(WEB_CLIENT_ID) == "123456789012"
    assert extract_gcp_project_number("non-numeric-id") is None
    assert len(extract_gcp_project_key("non-numeric-id") or "") == 16
    assert mask_google_email("alice.smith@gmail.com") == "al***h@gmail.com"
    assert mask_google_email("ab@example.com") == "a*@example.com"
    assert mask_google_email("invalid") is None

    disabled_resp = httpx.Response(
        403,
        json={
            "error": {
                "code": 403,
                "status": "PERMISSION_DENIED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "SERVICE_DISABLED",
                        "metadata": {
                            "service": "colaboratory.googleapis.com",
                            "activationUrl": "https://console.developers.google.com/apis/api/colaboratory.googleapis.com/overview?project=123456789012",
                        },
                    }
                ],
            }
        },
    )
    parsed = parse_service_disabled_error(disabled_resp)
    assert parsed == {
        "error_code": "COLAB_REST_API_DISABLED",
        "activation_url": "https://console.developers.google.com/apis/api/colaboratory.googleapis.com/overview?project=123456789012",
        "service": "colaboratory.googleapis.com",
    }

    # Untrusted activationUrl must be discarded (no open redirect).
    evil_resp = httpx.Response(
        403,
        json={
            "error": {
                "details": [
                    {
                        "reason": "SERVICE_DISABLED",
                        "metadata": {"activationUrl": "https://evil.example/phish"},
                    }
                ]
            }
        },
    )
    parsed_evil = parse_service_disabled_error(evil_resp)
    assert parsed_evil is not None
    assert parsed_evil["error_code"] == "COLAB_REST_API_DISABLED"
    assert parsed_evil["activation_url"] is None


def test_legacy_web_oauth_colab_routes_return_422_purpose_moved(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    st = Store(f"sqlite:///{tmp_path / 'legacy_close.sqlite'}")
    repo = Repository(st)
    _seed_account(repo, "acc-1")
    client = _make_app(st, repo)

    r_start = client.post(
        "/api/gpu/accounts/acc-1/auth/colab/start",
        json={"purpose": "colab"},
        headers={"Idempotency-Key": "legacy-start"},
    )
    assert r_start.status_code == 422
    assert r_start.json()["error"]["code"] == "COLAB_WEB_OAUTH_PURPOSE_MOVED"

    r_complete = client.post(
        "/api/gpu/accounts/acc-1/auth/colab/complete",
        json={"purpose": "colab", "code": "abc", "state": "xyz"},
        headers={"Idempotency-Key": "legacy-complete"},
    )
    assert r_complete.status_code == 422
    assert r_complete.json()["error"]["code"] == "COLAB_WEB_OAUTH_PURPOSE_MOVED"

    # Also verify legacy /api/gpu/auth/google/start in main.py rejects purpose="colab".
    monkeypatch.setattr(main, "get_store", lambda: st)
    main_client = TestClient(main.app)
    main.app.dependency_overrides[current_user] = lambda: {"id": OWNER, "role": "admin"}
    main.app.dependency_overrides[get_store] = lambda: st
    try:
        r_main = main_client.post("/api/gpu/auth/google/start", json={"purpose": "colab"})
        assert r_main.status_code == 422
        assert r_main.json()["error"]["code"] == "COLAB_WEB_OAUTH_PURPOSE_MOVED"
    finally:
        main.app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 2. Strict Google Identity (google_sub), Backfill, Refresh Reuse, Active Lock (P0-3)
# ---------------------------------------------------------------------------


def test_colab_rest_requires_healthy_cli_base_and_backfills_legacy_cli_sub(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    repo = Repository(Store(f"sqlite:///{tmp_path / 'cli_base.sqlite'}"))
    _seed_account(repo, "acc-1")

    http_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/v1/userinfo":
            assert request.headers["Authorization"] == "Bearer cli-access"
            return httpx.Response(200, json={"sub": "sub-backfilled", "email": "bob@gmail.com"})
        return httpx.Response(404)

    google = GoogleService(
        repo, OWNER, account_id="acc-1",
        client=httpx.Client(transport=httpx.MockTransport(handler)), clock=lambda: NOW,
    )

    # No CLI credential at all -> 409 COLAB_CLI_BASE_REQUIRED.
    with pytest.raises(GoogleOAuthError) as exc:
        google.start("colab_rest")
    assert exc.value.error_code == "COLAB_CLI_BASE_REQUIRED"
    assert exc.value.status_code == 409

    # Legacy web_oauth in colab slot is NOT a CLI base -> 409 COLAB_CLI_BASE_REQUIRED.
    legacy = _seed_cli(repo, "acc-1", auth_channel="web_oauth", google_sub="sub-legacy")
    with pytest.raises(GoogleOAuthError) as exc:
        google.start("colab_rest")
    assert exc.value.error_code == "COLAB_CLI_BASE_REQUIRED"
    repo.update("credentials", legacy["id"], {"revoked": True}, OWNER)

    # Legacy CLI credential without google_sub -> automatically backfills via userinfo.
    cli_row = _seed_cli(repo, "acc-1", google_sub=None, google_email=None)
    started = google.start("colab_rest")
    assert http_calls == ["GET /v1/userinfo"]
    params = parse_qs(urlparse(started["authorization_url"]).query)
    assert set(params["scope"][0].split()) == set(COLAB_REST_SCOPES)
    refreshed_cli = repo.get("credentials", cli_row["id"], OWNER)
    assert refreshed_cli["google_sub"] == "sub-backfilled"
    assert refreshed_cli["google_email"] == "b***b@gmail.com"


def test_missing_sub_and_same_email_different_sub_are_rejected_fail_closed(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    repo = Repository(Store(f"sqlite:///{tmp_path / 'sub_fail_closed.sqlite'}"))
    _seed_account(repo, "acc-1")
    _seed_cli(repo, "acc-1", google_sub="sub-alice-real", google_email="al***e@gmail.com")

    mode = {"case": "no_sub"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return httpx.Response(
                200,
                json={
                    "access_token": "tok-new",
                    "refresh_token": "ref-new",
                    "expires_in": 3600,
                    "scope": " ".join(COLAB_REST_SCOPES),
                },
            )
        if request.url.path == "/v1/userinfo":
            if mode["case"] == "no_sub":
                return httpx.Response(200, json={"email": "alice@gmail.com"})  # missing sub!
            if mode["case"] == "different_sub_same_email":
                return httpx.Response(200, json={"sub": "sub-imposter", "email": "alice@gmail.com"})
            return httpx.Response(200, json={"sub": "sub-alice-real", "email": "alice@gmail.com"})
        return httpx.Response(404)

    google = GoogleService(
        repo, OWNER, account_id="acc-1",
        client=httpx.Client(transport=httpx.MockTransport(handler)), clock=lambda: NOW,
    )

    # Case 1: missing google_sub -> 422 GOOGLE_IDENTITY_UNAVAILABLE.
    s1 = google.start("colab_rest")
    with pytest.raises(GoogleOAuthError) as e1:
        google.complete_web_oauth("colab_rest", code="code-1", state=s1["state"])
    assert e1.value.error_code == "GOOGLE_IDENTITY_UNAVAILABLE"
    assert e1.value.status_code == 422
    assert google._credential("colab_rest") is None

    # Case 2: identical email, different sub -> 409 ACCOUNT_IDENTITY_MISMATCH (no email fallback!).
    mode["case"] = "different_sub_same_email"
    s2 = google.start("colab_rest")
    with pytest.raises(GoogleOAuthError) as e2:
        google.complete_web_oauth("colab_rest", code="code-2", state=s2["state"])
    assert e2.value.error_code == "ACCOUNT_IDENTITY_MISMATCH"
    assert e2.value.status_code == 409
    assert google._credential("colab_rest") is None

    # Case 3: matching sub succeeds and stores metadata.
    mode["case"] = "match"
    s3 = google.start("colab_rest")
    res = google.complete_web_oauth("colab_rest", code="code-3", state=s3["state"])
    assert res["connected"] is True
    cred = google._credential("colab_rest")
    assert cred["google_sub"] == "sub-alice-real"
    assert cred["gcp_project_number"] == "123456789012"
    assert cred["encrypted_client_secret"] is None


def test_missing_refresh_token_only_reuses_when_google_sub_matches(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    repo = Repository(Store(f"sqlite:///{tmp_path / 'refresh_reuse.sqlite'}"))
    _seed_account(repo, "acc-1")
    _seed_cli(repo, "acc-1", google_sub="sub-alice")
    _seed_rest(repo, "acc-1", google_sub="sub-alice", refresh="old-rest-refresh")
    _seed_drive(repo, "acc-1", refresh="old-drive-refresh")

    current_sub = {"sub": "sub-alice"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            # Omit refresh_token on re-consent.
            return httpx.Response(
                200,
                json={"access_token": "fresh-access", "expires_in": 3600, "scope": " ".join(COLAB_REST_SCOPES)},
            )
        if request.url.path == "/v1/userinfo":
            return httpx.Response(200, json={"sub": current_sub["sub"], "email": "alice@gmail.com"})
        return httpx.Response(404)

    google = GoogleService(
        repo, OWNER, account_id="acc-1",
        client=httpx.Client(transport=httpx.MockTransport(handler)), clock=lambda: NOW,
    )

    # Same google_sub -> reusing old refresh_token is allowed.
    s_same = google.start("colab_rest")
    google.complete_web_oauth("colab_rest", code="c1", state=s_same["state"])
    assert decrypt_secret(google._credential("colab_rest")["encrypted_refresh_token"]) == "old-rest-refresh"

    # CLI re-auth without refresh_token and DIFFERENT google_sub -> rejected with 409 GOOGLE_REFRESH_TOKEN_REQUIRED!
    current_sub["sub"] = "sub-bob"
    s_cli = google.start_colab_cli()
    with pytest.raises(GoogleOAuthError) as exc_cli:
        google.complete_colab_cli("c-cli", s_cli["state"])
    assert exc_cli.value.error_code == "GOOGLE_REFRESH_TOKEN_REQUIRED"
    assert exc_cli.value.status_code == 409
    assert decrypt_secret(google._credential("colab")["encrypted_refresh_token"]) == "cli-refresh"

    # Drive re-auth without refresh_token (no google_sub) -> rejected with 409 GOOGLE_REFRESH_TOKEN_REQUIRED!
    s_drive = google.start("drive")
    with pytest.raises(GoogleOAuthError) as exc_drive:
        google.complete_web_oauth("drive", code="c-drv", state=s_drive["state"])
    assert exc_drive.value.error_code == "GOOGLE_REFRESH_TOKEN_REQUIRED"
    assert exc_drive.value.status_code == 409


def test_active_lease_locks_cross_subject_reauth_and_idle_switch_invalidates_rest(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    repo = Repository(Store(f"sqlite:///{tmp_path / 'lease_lock.sqlite'}"))
    _seed_account(repo, "acc-1")
    _seed_cli(repo, "acc-1", google_sub="sub-alice")
    _seed_rest(repo, "acc-1", google_sub="sub-alice")

    # Create an active colab_rest lease on acc-1.
    lease = repo.create(
        "leases",
        OWNER,
        {
            "state": "active",
            "provider": "colab",
            "account_id": "acc-1",
            "allocation_channel": "colab_rest",
            "handle": {"runtime_name": "runtimes/r1"},
        },
    )

    def bob_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return httpx.Response(
                200,
                json={
                    "access_token": "bob-access",
                    "refresh_token": "bob-refresh",
                    "expires_in": 3600,
                    "scope": "openid https://www.googleapis.com/auth/colaboratory",
                },
            )
        if request.url.path == "/v1/userinfo":
            return httpx.Response(200, json={"sub": "sub-bob", "email": "bob@gmail.com"})
        return httpx.Response(404)

    google_bob = GoogleService(
        repo, OWNER, account_id="acc-1",
        client=httpx.Client(transport=httpx.MockTransport(bob_handler)), clock=lambda: NOW,
    )

    # While active REST lease exists, switching CLI to sub-bob MUST fail with 409 ACCOUNT_ACTIVE_LEASE_IDENTITY_LOCKED.
    s_cli = google_bob.start_colab_cli()
    with pytest.raises(GoogleOAuthError) as exc_lock:
        google_bob.complete_colab_cli("bob-code", s_cli["state"])
    assert exc_lock.value.error_code == "ACCOUNT_ACTIVE_LEASE_IDENTITY_LOCKED"
    assert exc_lock.value.status_code == 409
    assert google_bob._credential("colab")["google_sub"] == "sub-alice"

    # Once lease is deleted, switching CLI to sub-bob succeeds AND marks old colab_rest as reauth_required(identity_mismatch).
    repo.update("leases", lease["id"], {"state": "deleted"}, OWNER)
    s_cli2 = google_bob.start_colab_cli()
    google_bob.complete_colab_cli("bob-code-2", s_cli2["state"])
    cli_after = google_bob._credential("colab")
    rest_after = google_bob._credential("colab_rest")
    assert cli_after["google_sub"] == "sub-bob"
    assert cli_after["credential_version"] == 2
    assert rest_after["auth_state"] == "reauth_required"
    assert rest_after["auth_subreason"] == "identity_mismatch"
    assert rest_after["expires_at"] == 0
    # Top-level account status stays 'connected' (CLI base is healthy), while colab_rest shows reauth_required.
    acct_pub = AccountService(repo, OWNER).list()[0]
    assert acct_pub["status"] == "connected"
    assert acct_pub["colab_connected"] is True
    assert acct_pub["colab_rest_connected"] is False
    assert acct_pub["colab_rest_auth_state"] == "reauth_required"
    assert acct_pub["authorization"]["colab_rest"]["auth_subreason"] == "identity_mismatch"


def test_lease_auth_failure_isolates_colab_rest_and_colab_cli_leases(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    repo = Repository(Store(f"sqlite:///{tmp_path / 'lease_isolation.sqlite'}"))
    _seed_account(repo, "acc-1")
    _seed_cli(repo, "acc-1", google_sub="sub-alice")
    _seed_rest(repo, "acc-1", google_sub="sub-alice")

    # Create one REST lease and one CLI lease on the same account.
    inst_rest = repo.create(
        "instances", OWNER,
        {"state": "busy", "provider": "colab", "account_id": "acc-1", "allocation_channel": "colab_rest"},
    )
    lease_rest = repo.create(
        "leases", OWNER,
        {
            "state": "active", "provider": "colab", "account_id": "acc-1",
            "instance_id": inst_rest["id"], "allocation_channel": "colab_rest",
            "handle": {"runtime_name": "runtimes/rest-1"},
        },
    )
    repo.update("instances", inst_rest["id"], {"lease_id": lease_rest["id"]}, OWNER)

    inst_cli = repo.create(
        "instances", OWNER,
        {"state": "busy", "provider": "colab", "account_id": "acc-1", "allocation_channel": "colab_cli"},
    )
    lease_cli = repo.create(
        "leases", OWNER,
        {
            "state": "active", "provider": "colab", "account_id": "acc-1",
            "instance_id": inst_cli["id"], "allocation_channel": "colab_cli",
            "tunnel_endpoint": "m-s-cli-1",
        },
    )
    repo.update("instances", inst_cli["id"], {"lease_id": lease_cli["id"]}, OWNER)

    # Revoke ONLY colab_rest via invalid_grant.
    google_fail = GoogleService(
        repo, OWNER, account_id="acc-1",
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(400, json={"error": "invalid_grant"}))),
        clock=lambda: NOW,
    )
    with pytest.raises(GoogleAuthStateError):
        google_fail.access_token("colab_rest", refresh_mode="manual_probe")

    # handle_lease_auth_failure quarantines ONLY the REST lease; CLI lease is completely unaffected!
    assert handle_lease_auth_failure(repo, lease_rest, NOW) == "quarantined"
    assert handle_lease_auth_failure(repo, lease_cli, NOW) is None
    assert repo.get("leases", lease_rest["id"], OWNER)["state"] == "quarantined"
    assert repo.get("instances", inst_rest["id"], OWNER)["state"] == "quarantined"
    assert repo.get("leases", lease_cli["id"], OWNER)["state"] == "active"

    # Re-authorizing/recovering colab_rest resumes cleanup ONLY on the REST lease/instance.
    google_ok = GoogleService(
        repo, OWNER, account_id="acc-1",
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"access_token": "rest-fixed"}))),
        clock=lambda: NOW,
    )
    assert google_ok.access_token("colab_rest", refresh_mode="manual_probe") == "rest-fixed"
    assert repo.get("leases", lease_rest["id"], OWNER)["state"] == "cleanup_pending"
    assert repo.get("instances", inst_rest["id"], OWNER)["state"] == "cleanup_pending"
    assert repo.get("leases", lease_cli["id"], OWNER)["state"] == "active"


# ---------------------------------------------------------------------------
# 3. Safe Disconnect Isolation & Shared GCP Project Protection (P0-2)
# ---------------------------------------------------------------------------


def test_disconnect_colab_rest_defaults_local_only_and_protects_drive(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    st = Store(f"sqlite:///{tmp_path / 'disconnect_iso.sqlite'}")
    repo = Repository(st)
    _seed_account(repo, "acc-1")
    _seed_cli(repo, "acc-1", google_sub="sub-alice")
    _seed_rest(repo, "acc-1", google_sub="sub-alice")
    _seed_drive(repo, "acc-1")

    revoked_tokens: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "revoke" in str(request.url):
            revoked_tokens.append(request.content.decode())
            return httpx.Response(200)
        return httpx.Response(200, json={})

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = _make_app(st, repo, mock_http, monkeypatch)

    # 1. Active REST lease blocks disconnecting colab_rest -> 409 ACCOUNT_ACTIVE_LEASE_EXISTS.
    active_lease = repo.create(
        "leases", OWNER,
        {"state": "active", "provider": "colab", "account_id": "acc-1", "allocation_channel": "colab_rest"},
    )
    r_blocked = client.post(
        "/api/gpu/accounts/acc-1/auth/disconnect",
        json={"purpose": "colab_rest"},
        headers={"Idempotency-Key": "disc-blocked"},
    )
    assert r_blocked.status_code == 409
    assert r_blocked.json()["error"]["code"] == "ACCOUNT_ACTIVE_LEASE_EXISTS"
    repo.update("leases", active_lease["id"], {"state": "deleted"}, OWNER)

    # 2. Default disconnect of colab_rest is local-only (ZERO calls to Google revoke), Drive stays healthy!
    r_local = client.post(
        "/api/gpu/accounts/acc-1/auth/disconnect",
        json={"purpose": "colab_rest"},
        headers={"Idempotency-Key": "disc-rest-local"},
    )
    assert r_local.status_code == 200, r_local.text
    data = r_local.json()["data"]
    assert data["disconnected"] is True
    assert data["revoke_remote"] is False
    assert data["status"] == "local_only"
    assert "shared_project_notice" in data
    assert revoked_tokens == []
    status = GoogleService(repo, OWNER, account_id="acc-1").status()
    assert status["colab_rest"]["connected"] is False
    assert status["drive"]["connected"] is True
    assert status["colab"]["connected"] is True

    # 3. Re-seed colab_rest, then request explicit revoke_remote=True without confirmation -> 409!
    _seed_rest(repo, "acc-1", google_sub="sub-alice")
    r_need_confirm = client.post(
        "/api/gpu/accounts/acc-1/auth/disconnect",
        json={"purpose": "colab_rest", "revoke_remote": True},
        headers={"Idempotency-Key": "disc-rest-need-confirm"},
    )
    assert r_need_confirm.status_code == 409
    assert r_need_confirm.json()["error"]["code"] == "PROJECT_SCOPE_REVOKE_CONFIRMATION_REQUIRED"
    assert r_need_confirm.json()["error"]["detail"]["affected_credentials"] == [
        {"account_id": "acc-1", "purpose": "drive"}
    ]
    assert revoked_tokens == []

    # 4. With confirm_project_scope_revoke=True -> revokes remotely AND marks sibling Drive reauth_required!
    r_confirmed = client.post(
        "/api/gpu/accounts/acc-1/auth/disconnect",
        json={"purpose": "colab_rest", "revoke_remote": True, "confirm_project_scope_revoke": True},
        headers={"Idempotency-Key": "disc-rest-confirmed"},
    )
    assert r_confirmed.status_code == 200, r_confirmed.text
    assert r_confirmed.json()["data"]["remote_confirmed"] is True
    assert len(revoked_tokens) == 1
    status_after = GoogleService(repo, OWNER, account_id="acc-1").status()
    assert status_after["colab_rest"]["connected"] is False
    assert status_after["drive"]["auth_state"] == "reauth_required"
    assert status_after["drive"]["auth_subreason"] == "project_scope_revoked"


def test_disconnect_drive_defaults_local_only_when_same_sub_has_colab_rest_and_oauth_config_protects_rest(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    st = Store(f"sqlite:///{tmp_path / 'drive_rest_shared.sqlite'}")
    repo = Repository(st)
    _seed_account(repo, "acc-drive")
    _seed_account(repo, "acc-compute")
    _seed_cli(repo, "acc-drive", google_sub="sub-shared")
    _seed_drive(repo, "acc-drive")
    _seed_cli(repo, "acc-compute", google_sub="sub-shared")
    _seed_rest(repo, "acc-compute", google_sub="sub-shared")

    revoked_tokens: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "revoke" in str(request.url):
            revoked_tokens.append(request.content.decode())
            return httpx.Response(200)
        return httpx.Response(200, json={})

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = _make_app(st, repo, mock_http, monkeypatch)

    # Disconnecting drive on acc-drive defaults to local_only because acc-compute (same google_sub, same GCP project) has colab_rest!
    r_drive = client.post(
        "/api/gpu/accounts/acc-drive/auth/disconnect",
        json={"purpose": "drive"},
        headers={"Idempotency-Key": "disc-drive-shared"},
    )
    assert r_drive.status_code == 200, r_drive.text
    assert r_drive.json()["data"]["revoke_remote"] is False
    assert r_drive.json()["data"]["status"] == "local_only"
    assert revoked_tokens == []
    assert GoogleService(repo, OWNER, account_id="acc-compute").status()["colab_rest"]["connected"] is True

    # oauth_config_routes must block replacing Web OAuth config while colab_rest is connected!
    r_cfg = client.post(
        "/api/gpu/auth/google/config",
        json={
            "confirmed": True,
            "client_id": "999999999999-other.apps.googleusercontent.com",
            "client_secret": "other-secret-1234",
        },
    )
    assert r_cfg.status_code == 409

    # Archiving acc-compute revokes local colab_rest credential and clears projection.
    archived = lifecycle_change(AccountService(repo, OWNER), "acc-compute", "archive", {"revoke_remote": True})
    assert archived["archived"] is True
    assert GoogleService(repo, OWNER, account_id="acc-compute").status()["colab_rest"]["connected"] is False


# ---------------------------------------------------------------------------
# 4. Read-only colab_rest Probe & 403 SERVICE_DISABLED Parsing (§3.5)
# ---------------------------------------------------------------------------


def test_colab_rest_complete_and_auth_check_readonly_probe_and_service_disabled(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    st = Store(f"sqlite:///{tmp_path / 'rest_probe.sqlite'}")
    repo = Repository(st)
    _seed_account(repo, "acc-1")
    _seed_cli(repo, "acc-1", google_sub="sub-alice")

    api_state = {"disabled": True}
    seen_requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, str(request.url)))
        if request.url.path == "/token":
            return httpx.Response(
                200,
                json={
                    "access_token": "rest-tok-1",
                    "refresh_token": "rest-ref-1",
                    "expires_in": 3600,
                    "scope": " ".join(COLAB_REST_SCOPES),
                },
            )
        if request.url.path == "/v1/userinfo":
            return httpx.Response(200, json={"sub": "sub-alice", "email": "alice@gmail.com"})
        if request.url.path == "/v1beta/subscription":
            if api_state["disabled"]:
                return httpx.Response(
                    403,
                    json={
                        "error": {
                            "code": 403,
                            "status": "PERMISSION_DENIED",
                            "details": [
                                {
                                    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                                    "reason": "SERVICE_DISABLED",
                                    "metadata": {
                                        "service": "colaboratory.googleapis.com",
                                        "activationUrl": "https://console.developers.google.com/apis/api/colaboratory.googleapis.com/overview?project=123456789012",
                                    },
                                }
                            ],
                        }
                    },
                )
            return httpx.Response(200, json={"name": "subscription", "tier": "SUBSCRIPTION_TIER_PRO"})
        if request.url.path == "/v1beta/runtimespecs":
            return httpx.Response(
                200,
                json={
                    "runtimeSpecs": [
                        {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}, "eligible": True},
                        {"key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}, "eligible": True},
                        {"key": {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"}, "eligible": False},
                    ]
                },
            )
        return httpx.Response(404)

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = _make_app(st, repo, mock_http, monkeypatch)

    # Start + complete colab_rest when Colaboratory API is disabled -> saves credential & surfaces COLAB_REST_API_DISABLED + activation_url.
    s_resp = client.post(
        "/api/gpu/accounts/acc-1/auth/colab_rest/start",
        json={"purpose": "colab_rest"},
        headers={"Idempotency-Key": "rest-start-1"},
    )
    assert s_resp.status_code == 200, s_resp.text
    state = s_resp.json()["data"]["state"]

    c_resp = client.post(
        "/api/gpu/accounts/acc-1/auth/colab_rest/complete",
        json={"purpose": "colab_rest", "code": "4/0ARestCode", "state": state},
        headers={"Idempotency-Key": "rest-complete-1"},
    )
    assert c_resp.status_code == 200, c_resp.text
    cdata = c_resp.json()["data"]
    assert cdata["connected"] is True
    assert cdata["probe_ok"] is False
    assert cdata["error_code"] == "COLAB_REST_API_DISABLED"
    assert cdata["activation_url"] == "https://console.developers.google.com/apis/api/colaboratory.googleapis.com/overview?project=123456789012"

    # After user enables API in GCP Console, /auth/check with purpose='colab_rest' succeeds read-only.
    api_state["disabled"] = False
    chk_resp = client.post(
        "/api/gpu/accounts/acc-1/auth/check",
        json={"purpose": "colab_rest"},
    )
    assert chk_resp.status_code == 200, chk_resp.text
    chk_data = chk_resp.json()["data"]
    assert chk_data["colab_rest_ok"] is True
    assert chk_data["checks"]["colab_rest"]["subscription_tier"] == "SUBSCRIPTION_TIER_PRO"
    assert chk_data["checks"]["colab_rest"]["eligible_gpus"] == ["L4", "A100"]

    # Verify ZERO POST requests were ever sent to /v1beta/runtimes (zero creation quota consumed).
    assert not any(method == "POST" and "/v1beta/runtimes" in url for method, url in seen_requests)


def test_concurrent_cli_swap_between_rest_start_and_complete_is_rejected_atomically(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    repo = Repository(Store(f"sqlite:///{tmp_path / 'concurrent_swap.sqlite'}"))
    _seed_account(repo, "acc-1")
    _seed_cli(repo, "acc-1", google_sub="sub-alice")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return httpx.Response(
                200,
                json={
                    "access_token": "tok-alice",
                    "refresh_token": "ref-alice",
                    "expires_in": 3600,
                    "scope": " ".join(COLAB_REST_SCOPES),
                },
            )
        if request.url.path == "/v1/userinfo":
            return httpx.Response(200, json={"sub": "sub-alice", "email": "alice@gmail.com"})
        return httpx.Response(404)

    google = GoogleService(
        repo, OWNER, account_id="acc-1",
        client=httpx.Client(transport=httpx.MockTransport(handler)), clock=lambda: NOW,
    )
    started = google.start("colab_rest")

    # Concurrently CLI credential switches to sub-bob before colab_rest completes.
    cli_cred = google._credential("colab")
    repo.update("credentials", cli_cred["id"], {"google_sub": "sub-bob"}, OWNER)

    with pytest.raises(GoogleOAuthError) as exc:
        google.complete_web_oauth("colab_rest", code="4/0ACode", state=started["state"])
    assert exc.value.error_code == "ACCOUNT_IDENTITY_MISMATCH"
    assert exc.value.status_code == 409
    assert google._credential("colab_rest") is None


def test_legacy_web_oauth_colab_credential_with_unreleased_lease_is_protected(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    repo = Repository(Store(f"sqlite:///{tmp_path / 'legacy_lease_protect.sqlite'}"))
    _seed_account(repo, "acc-1")
    _seed_cli(repo, "acc-1", auth_channel="web_oauth", google_sub=None)
    repo.create(
        "leases",
        OWNER,
        {
            "state": "cleanup_pending",
            "provider": "colab",
            "account_id": "acc-1",
            "operation_name": "operations/legacy-rest-1",
        },
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return httpx.Response(
                200,
                json={
                    "access_token": "cli-tok",
                    "refresh_token": "cli-ref",
                    "expires_in": 3600,
                    "scope": "openid https://www.googleapis.com/auth/colaboratory",
                },
            )
        if request.url.path == "/v1/userinfo":
            return httpx.Response(200, json={"sub": "sub-new", "email": "new@gmail.com"})
        return httpx.Response(404)

    google = GoogleService(
        repo, OWNER, account_id="acc-1",
        client=httpx.Client(transport=httpx.MockTransport(handler)), clock=lambda: NOW,
    )
    started = google.start_colab_cli()
    with pytest.raises(GoogleOAuthError) as exc:
        google.complete_colab_cli("4/0ACode", started["state"])
    assert exc.value.error_code == "ACCOUNT_ACTIVE_LEASE_IDENTITY_LOCKED"
    assert exc.value.status_code == 409
    assert google._credential("colab")["auth_channel"] == "web_oauth"


def test_different_gcp_project_drive_is_not_treated_as_shared_project_sibling(tmp_path, monkeypatch):
    _setup_env(monkeypatch)
    repo = Repository(Store(f"sqlite:///{tmp_path / 'diff_project.sqlite'}"))
    _seed_account(repo, "acc-1")
    _seed_account(repo, "acc-2")
    _seed_cli(repo, "acc-1", google_sub="sub-same")
    _seed_rest(repo, "acc-1", google_sub="sub-same", client_id="111111111111-projA.apps.googleusercontent.com")
    _seed_cli(repo, "acc-2", google_sub="sub-same")
    _seed_drive(repo, "acc-2", client_id="222222222222-projB.apps.googleusercontent.com")

    revoked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "revoke" in str(request.url):
            revoked.append(request.content.decode())
            return httpx.Response(200)
        return httpx.Response(200)

    google = GoogleService(
        repo, OWNER, account_id="acc-1",
        client=httpx.Client(transport=httpx.MockTransport(handler)), clock=lambda: NOW,
    )
    # Explicit revoke_remote=True succeeds WITHOUT needing confirmation because acc-2's Drive is on a different GCP project.
    assert google.disconnect("colab_rest", revoke_remote=True) is True
    assert len(revoked) == 1
    assert GoogleService(repo, OWNER, account_id="acc-2").status()["drive"]["connected"] is True
