from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from app.account_routes import get_current_user_for_tests
from app.account_routes import router as account_router
from app.db import Store
from app.gpu.accounts import AccountService
from app.gpu.google import GoogleOAuthError, GoogleService
from app.gpu.repository import Repository
from app.security import decrypt_secret
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _configure_web_oauth(monkeypatch, redirect_uri: str = "http://localhost:8000/api/gpu/auth/google/callback"):
    monkeypatch.setenv("GPU_GOOGLE_CLIENT_ID", "web-client-id.apps.googleusercontent.com")
    monkeypatch.setenv("GPU_GOOGLE_CLIENT_SECRET", "web-client-secret-value")
    monkeypatch.setattr("app.config.settings.site_url", redirect_uri.removesuffix("/api/gpu/auth/google/callback"))


def test_web_oauth_start_returns_cross_device_metadata_and_complete_supports_callback_url_and_retry(tmp_path, monkeypatch):
    _configure_web_oauth(monkeypatch)
    repo = Repository(Store("sqlite:///" + str(tmp_path / "web_oauth_complete.db")))
    attempts: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        attempts.append(form)
        if form["code"] == "typo-code":
            return httpx.Response(400, json={"error": "invalid_grant", "error_description": "secret upstream detail"})
        assert form["code"] == "4/0ADriveValidCode"
        assert form["client_id"] == "web-client-id.apps.googleusercontent.com"
        assert form["client_secret"] == "web-client-secret-value"
        assert form["redirect_uri"] == "http://localhost:8000/api/gpu/auth/google/callback"
        assert form["grant_type"] == "authorization_code"
        assert len(form["code_verifier"]) > 20
        return httpx.Response(
            200,
            json={
                "access_token": "drive-access-secret",
                "refresh_token": "drive-refresh-secret",
                "expires_in": 3600,
                "scope": "https://www.googleapis.com/auth/drive.file",
                "token_type": "Bearer",
            },
        )

    service = GoogleService(
        repo,
        "owner-1",
        account_id="acc-drive-1",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    started = service.start("drive")
    assert started["purpose"] == "drive"
    assert started["expires_in"] == 600
    assert started["expires_at"] > 0
    assert started["redirect_uri"] == "http://localhost:8000/api/gpu/auth/google/callback"
    parsed = urlparse(started["authorization_url"])
    params = parse_qs(parsed.query)
    assert params["state"] == [started["state"]]
    assert params["scope"] == ["openid https://www.googleapis.com/auth/drive.file"]

    # Google error redirect yields a clear message without consuming the state.
    with pytest.raises(GoogleOAuthError, match="access_denied"):
        service.complete_web_oauth(
            "drive",
            callback_url=f"http://localhost:8000/api/gpu/auth/google/callback?error=access_denied&state={started['state']}",
        )

    # Typo code fails cleanly and leaves the state reusable for retry.
    with pytest.raises(GoogleOAuthError, match="无效"):
        service.complete_web_oauth("drive", code="typo-code", state=started["state"])

    # Pasting full callback URL from another device extracts both code and state.
    pasted_url = (
        f"http://localhost:8000/api/gpu/auth/google/callback"
        f"?state={started['state']}&code=4/0ADriveValidCode&scope=https://www.googleapis.com/auth/drive.file"
    )
    completed = service.complete_web_oauth("drive", callback_url=pasted_url)
    assert completed == {
        "purpose": "drive",
        "auth_channel": "web_oauth",
        "connected": True,
        "owner_id": "owner-1",
        "account_id": "acc-drive-1",
    }
    assert "drive-access-secret" not in str(completed)
    assert "drive-refresh-secret" not in str(completed)
    assert len(attempts) == 2

    cred = service._credential("drive", account_id="acc-drive-1")
    assert cred is not None
    assert decrypt_secret(cred["encrypted_access_token"]) == "drive-access-secret"
    assert decrypt_secret(cred["encrypted_refresh_token"]) == "drive-refresh-secret"
    assert service.status()["drive"]["connected"] is True

    # State is permanently consumed after completion.
    with pytest.raises(GoogleOAuthError, match="已完成使用或已失效"):
        service.complete_web_oauth("drive", callback_url=pasted_url)


def test_web_oauth_complete_enforces_owner_account_purpose_and_channel_isolation(tmp_path, monkeypatch):
    _configure_web_oauth(monkeypatch)
    monkeypatch.setenv("GPU_COLAB_CLI_CLIENT_ID", "764086051850-testcli.apps.googleusercontent.com")
    monkeypatch.setenv("GPU_COLAB_CLI_CLIENT_SECRET", "test-cli-secret-value")
    repo = Repository(Store("sqlite:///" + str(tmp_path / "web_oauth_isolation.db")))

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "tok",
                "refresh_token": "ref",
                "expires_in": 3600,
                "scope": "https://www.googleapis.com/auth/drive.file",
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    s_a = GoogleService(repo, "owner-1", account_id="acc-a", client=client)
    s_b = GoogleService(repo, "owner-1", account_id="acc-b", client=client)
    s_other_owner = GoogleService(repo, "owner-2", account_id="acc-a", client=client)

    started_drive = s_a.start("drive")

    with pytest.raises(GoogleOAuthError, match="不匹配"):
        s_b.complete_web_oauth("drive", code="4/0ACode", state=started_drive["state"])

    with pytest.raises(GoogleOAuthError, match="无效"):
        s_other_owner.complete_web_oauth("drive", code="4/0ACode", state=started_drive["state"])

    with pytest.raises(GoogleOAuthError, match="不匹配"):
        s_a.complete_web_oauth("colab_rest", code="4/0ACode", state=started_drive["state"])

    with pytest.raises(GoogleOAuthError) as moved_err:
        s_a.complete_web_oauth("colab", code="4/0ACode", state=started_drive["state"])
    assert moved_err.value.error_code == "COLAB_WEB_OAUTH_PURPOSE_MOVED"

    # CLI state cannot be consumed by web OAuth callback or manual complete.
    started_cli = s_a.start_colab_cli()
    with pytest.raises(GoogleOAuthError, match="state"):
        GoogleService(repo, None, client=client).callback("4/0ACode", started_cli["state"])
    with pytest.raises(GoogleOAuthError, match="无效"):
        s_a.complete_web_oauth("colab_rest", code="4/0ACode", state=started_cli["state"])

    # Original drive state is still valid for the intended owner/account/purpose.
    completed = s_a.complete_web_oauth("drive", code="4/0ACode", state=started_drive["state"])
    assert completed["connected"] is True


def test_account_routes_web_oauth_start_and_manual_complete_idempotent(tmp_path, monkeypatch):
    _configure_web_oauth(monkeypatch, "https://studio.example/api/gpu/auth/google/callback")
    st = Store("sqlite:///" + str(tmp_path / "web_oauth_route.db"))
    repo = Repository(st)
    account = AccountService(repo, "owner-1").create({"alias": "十四（drive账号）"}, "create-14")
    account_id = account["account_id"]

    token_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal token_calls
        token_calls += 1
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        assert form["code"] == "4/0ARouteCode"
        return httpx.Response(
            200,
            json={
                "access_token": "route-access-secret",
                "refresh_token": "route-refresh-secret",
                "expires_in": 3600,
                "scope": "https://www.googleapis.com/auth/drive.file",
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    from app import account_routes

    monkeypatch.setattr(
        account_routes,
        "service_google",
        lambda _req, owner_id, acc_id: GoogleService(repo, owner_id, account_id=acc_id, client=mock_client),
    )

    app = FastAPI()
    app.state.store = st
    app.include_router(account_router)
    app.dependency_overrides[get_current_user_for_tests] = lambda: {"id": "owner-1", "role": "admin"}
    client = TestClient(app)

    start_resp = client.post(
        f"/api/gpu/accounts/{account_id}/auth/drive/start",
        json={"purpose": "drive"},
        headers={"Idempotency-Key": "drive-start-1"},
    )
    assert start_resp.status_code == 200
    start_data = start_resp.json()["data"]
    assert start_data["authorization_url"].startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    assert start_data["purpose"] == "drive"
    assert start_data["redirect_uri"] == "https://studio.example/api/gpu/auth/google/callback"
    assert start_data["expires_in"] == 600

    # Missing callback_url and code returns 422.
    bad_resp = client.post(
        f"/api/gpu/accounts/{account_id}/auth/drive/complete",
        json={"purpose": "drive"},
        headers={"Idempotency-Key": "drive-complete-bad"},
    )
    assert bad_resp.status_code == 422

    callback_url = f"https://studio.example/api/gpu/auth/google/callback?state={start_data['state']}&code=4/0ARouteCode"
    comp_resp_1 = client.post(
        f"/api/gpu/accounts/{account_id}/auth/drive/complete",
        json={"purpose": "drive", "callback_url": callback_url},
        headers={"Idempotency-Key": "drive-complete-1"},
    )
    assert comp_resp_1.status_code == 200
    assert comp_resp_1.json()["data"] == {
        "account_id": account_id,
        "purpose": "drive",
        "auth_channel": "web_oauth",
        "connected": True,
    }
    assert "route-access-secret" not in comp_resp_1.text
    assert "route-refresh-secret" not in comp_resp_1.text

    # Replaying with the same idempotency key returns the cached result without hitting Google again.
    comp_resp_2 = client.post(
        f"/api/gpu/accounts/{account_id}/auth/drive/complete",
        json={"purpose": "drive", "callback_url": callback_url},
        headers={"Idempotency-Key": "drive-complete-1"},
    )
    assert comp_resp_2.status_code == 200
    assert comp_resp_2.json()["data"] == comp_resp_1.json()["data"]
    assert token_calls == 1
