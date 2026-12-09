"""Tests for optional OIDC (Authentik) login, configurable session TTL, and session recovery."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from app import oidc
from app.config import settings
from app.db import Store, StudioSessionRow
from app.main import app
from app.security import read_session, sign_session
from app.studio_sessions import _token_id
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fastapi.testclient import TestClient


def _generate_rsa_jwk(kid: str = "rsa-key-1"):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk_dict = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    jwk_dict.update({"kid": kid, "use": "sig", "alg": "RS256"})
    return private_key, jwk_dict


def _generate_ec_jwk(kid: str = "ec-key-1"):
    private_key = ec.generate_private_key(ec.SECP256R1())
    jwk_dict = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(private_key.public_key()))
    jwk_dict.update({"kid": kid, "use": "sig", "alg": "ES256"})
    return private_key, jwk_dict


def _configure_oidc(monkeypatch, **overrides):
    oidc.clear_oidc_caches()
    defaults = {
        "site_url": "https://studio.example.com",
        "studio_password": "local-fallback-password",
        "session_secret": "oidc-test-session-secret-32-bytes-min",
        "studio_session_ttl_seconds": 43200,
        "oidc_session_max_age_seconds": 900,
        "oidc_enabled": True,
        "oidc_provider_name": "Authentik",
        "oidc_issuer_url": "https://auth.example.com/application/o/colab-studio/",
        "oidc_client_id": "colab-studio-client",
        "oidc_client_secret": "colab-studio-secret",
        "oidc_token_endpoint_auth_method": "",
        "oidc_redirect_uri": "",
        "oidc_scopes": "openid profile email",
        "oidc_auto_redirect": True,
        "oidc_disable_password_login": False,
        "oidc_allowed_emails": "owner@example.com",
        "oidc_allowed_groups": "",
        "oidc_allowed_subs": "",
        "oidc_allow_any_authenticated": False,
    }
    defaults.update(overrides)
    for key, value in defaults.items():
        monkeypatch.setattr(settings, key, value)
    app.state.store = Store("sqlite:///:memory:")
    app.dependency_overrides.clear()


def _install_mock_idp(
    monkeypatch,
    *,
    issuer: str = "https://auth.example.com/application/o/colab-studio/",
    jwks_provider=None,
    token_handler=None,
    userinfo_handler=None,
    metadata=None,
):
    base = issuer.rstrip("/")
    discovery = {
        "issuer": issuer,
        "authorization_endpoint": f"{base}/authorize/",
        "token_endpoint": f"{base}/token/",
        "jwks_uri": f"{base}/jwks/",
        "userinfo_endpoint": f"{base}/userinfo/",
        **(metadata or {}),
    }
    captured = {"token_forms": [], "token_auth": [], "jwks_fetches": 0, "userinfo_fetches": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == f"{base}/.well-known/openid-configuration":
            return httpx.Response(200, json=discovery)
        if url == discovery["jwks_uri"]:
            captured["jwks_fetches"] += 1
            return httpx.Response(200, json={"keys": jwks_provider()})
        if url == discovery["token_endpoint"]:
            form = {k: v[0] for k, v in parse_qs(request.content.decode("utf-8")).items()}
            captured["token_forms"].append(form)
            captured["token_auth"].append(request.headers.get("Authorization"))
            return token_handler(form)
        if url == discovery["userinfo_endpoint"]:
            captured["userinfo_fetches"] += 1
            if userinfo_handler:
                return userinfo_handler(request)
            return httpx.Response(404, json={"error": "not_found"})
        return httpx.Response(404, json={"error": f"unexpected url {url}"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        oidc,
        "_make_http_client",
        lambda: httpx.AsyncClient(transport=transport, timeout=5.0, follow_redirects=False),
    )
    return captured


def test_auth_config_defaults_and_session_ttl_and_restore(monkeypatch):
    _configure_oidc(
        monkeypatch,
        oidc_enabled=False,
        studio_session_ttl_seconds=86400,
        oidc_disable_password_login=True,
    )

    with TestClient(app, base_url="https://studio.example.com") as client:
        # When OIDC is disabled, password login remains enabled even if disable flag is set.
        cfg = client.get("/api/auth/config")
        assert cfg.status_code == 200
        assert cfg.json() == {
            "oidc_enabled": False,
            "provider_name": "Authentik",
            "auto_redirect": False,
            "password_enabled": True,
            "login_url": None,
        }

        # Unauthenticated session restore returns 401.
        assert client.post("/api/auth/session").status_code == 401

        # Password login honors STUDIO_SESSION_TTL_SECONDS.
        login_resp = client.post("/api/auth/login", json={"password": "local-fallback-password"})
        assert login_resp.status_code == 200
        login_body = login_resp.json()
        assert login_body["expires_in"] == 86400
        token = login_body["access_token"]
        payload = read_session(token)
        assert payload is not None
        assert payload["exp"] - payload["iat"] == 86400

        # Same-origin session restore recovers access_token from HttpOnly cookie.
        restore_resp = client.post(
            "/api/auth/session",
            headers={"Origin": "https://studio.example.com", "Sec-Fetch-Site": "same-origin"},
        )
        assert restore_resp.status_code == 200
        restored = restore_resp.json()
        assert restored["access_token"] == token
        assert 86300 <= restored["expires_in"] <= 86400

        # Cross-site session restore is rejected.
        cross_site = client.post(
            "/api/auth/session",
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert cross_site.status_code == 403

        cross_origin = client.post(
            "/api/auth/session",
            headers={"Origin": "https://evil.example.com"},
        )
        assert cross_origin.status_code == 403

        # Non-studio cookies (e.g. native-session) cannot be restored into a Studio session.
        native_token = sign_session(
            {
                "uid": "owner",
                "aud": "https://comfy.example.com",
                "purpose": "native-session",
                "iat": int(time.time()),
                "exp": int(time.time()) + 3600,
            }
        )
        client.cookies.set("studio_session", native_token)
        assert client.post("/api/auth/session").status_code == 401


def test_oidc_full_rs256_pkce_flow_and_session_recovery(monkeypatch):
    _configure_oidc(
        monkeypatch,
        studio_session_ttl_seconds=7200,
        oidc_session_max_age_seconds=1800,
        oidc_allowed_emails="Owner@Example.com",
    )
    priv_key, jwk_dict = _generate_rsa_jwk("rsa-1")
    recorded_nonce = {}

    def token_handler(form):
        id_token = jwt.encode(
            {
                "iss": "https://auth.example.com/application/o/colab-studio/",
                "sub": "authentik-user-42",
                "aud": "colab-studio-client",
                "exp": int(time.time()) + 300,
                "iat": int(time.time()),
                "nonce": recorded_nonce["value"],
                "email": "owner@example.com",
                "email_verified": True,
            },
            priv_key,
            algorithm="RS256",
            headers={"kid": "rsa-1"},
        )
        return httpx.Response(200, json={"id_token": id_token, "access_token": "ak-access-1"})

    captured = _install_mock_idp(
        monkeypatch,
        jwks_provider=lambda: [jwk_dict],
        token_handler=token_handler,
    )

    with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
        cfg = client.get("/api/auth/config").json()
        assert cfg == {
            "oidc_enabled": True,
            "provider_name": "Authentik",
            "auto_redirect": True,
            "password_enabled": True,
            "login_url": "/api/auth/oidc/login",
        }

        start = client.get("/api/auth/oidc/login", params={"next": "/#gallery"})
        assert start.status_code == 302
        auth_loc = urlsplit(start.headers["location"])
        auth_qs = parse_qs(auth_loc.query)
        assert auth_loc.scheme == "https"
        assert auth_loc.netloc == "auth.example.com"
        assert auth_qs["client_id"] == ["colab-studio-client"]
        assert auth_qs["redirect_uri"] == ["https://studio.example.com/api/auth/oidc/callback"]
        assert auth_qs["code_challenge_method"] == ["S256"]
        assert auth_qs["scope"] == ["openid profile email"]
        state = auth_qs["state"][0]
        recorded_nonce["value"] = auth_qs["nonce"][0]

        # Each pending transaction has its own signed, HttpOnly cookie.
        state_cookie_name = f"__Host-studio_oidc_{state}"
        state_cookie = client.cookies.get(state_cookie_name)
        assert state_cookie
        assert "HttpOnly" in start.headers["set-cookie"] and "Secure" in start.headers["set-cookie"]
        state_payload = read_session(state_cookie)
        assert state_payload["purpose"] == "oidc-state"
        assert state_payload["state"] == state
        expected_challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(state_payload["cv"].encode("ascii")).digest())
            .decode("ascii")
            .rstrip("=")
        )
        assert auth_qs["code_challenge"] == [expected_challenge]

        # Complete callback.
        cb = client.get(f"/api/auth/oidc/callback?code=auth-code-123&state={state}")
        assert cb.status_code == 303
        assert cb.headers["location"] == "/#gallery"
        assert len(captured["token_forms"]) == 1
        assert captured["token_forms"][0]["code"] == "auth-code-123"
        assert "client_secret" not in captured["token_forms"][0]
        assert captured["token_auth"] == [
            "Basic " + base64.b64encode(b"colab-studio-client:colab-studio-secret").decode(),
        ]
        assert captured["token_forms"][0]["code_verifier"] == state_payload["cv"]

        # State cookie should be cleared; studio_session cookie should be set with configured TTL.
        set_cookies = cb.headers.get_list("set-cookie")
        assert any("studio_session=" in c and "Max-Age=1800" in c for c in set_cookies)
        assert any(c.startswith(f"{state_cookie_name}=") and "Max-Age=0" in c for c in set_cookies)

        # Frontend restores Bearer token from studio_session cookie and can call write APIs.
        restored = client.post("/api/auth/session")
        assert restored.status_code == 200
        bearer = restored.json()["access_token"]
        assert client.get("/api/me", headers={"Authorization": f"Bearer {bearer}"}).json() == {
            "id": "owner",
            "role": "admin",
        }
        create_account = client.post(
            "/api/gpu/accounts",
            json={"alias": "OIDC Account"},
            headers={"Authorization": f"Bearer {bearer}", "Idempotency-Key": "oidc-create-account"},
        )
        assert create_account.status_code == 201

        # Local logout clears Studio session without redirecting to Authentik.
        logout = client.post("/api/auth/logout")
        assert logout.status_code == 200
        assert logout.json() == {"logged_out": True}
        assert client.post("/api/auth/session").status_code == 401
        assert client.get("/api/me", headers={"Authorization": f"Bearer {bearer}"}).status_code == 401


def test_oidc_es256_and_jwks_rotation_and_userinfo_groups(monkeypatch):
    _configure_oidc(
        monkeypatch,
        oidc_allowed_emails="",
        oidc_allowed_groups="studio-owners",
    )
    _, old_jwk = _generate_ec_jwk("ec-old")
    new_priv, new_jwk = _generate_ec_jwk("ec-new")
    current_keys = [old_jwk]
    recorded_nonce = {}

    def token_handler(_form):
        # Rotate key right before signing to verify forced JWKS refresh on unknown kid.
        current_keys[:] = [new_jwk]
        id_token = jwt.encode(
            {
                "iss": "https://auth.example.com/application/o/colab-studio/",
                "sub": "ec-user-9",
                "aud": "colab-studio-client",
                "exp": int(time.time()) + 300,
                "iat": int(time.time()),
                "nonce": recorded_nonce["value"],
                "groups": [],
            },
            new_priv,
            algorithm="ES256",
            headers={"kid": "ec-new"},
        )
        return httpx.Response(200, json={"id_token": id_token, "access_token": "ak-access-ec"})

    def userinfo_handler(request: httpx.Request):
        assert request.headers.get("Authorization") == "Bearer ak-access-ec"
        return httpx.Response(200, json={"sub": "ec-user-9", "groups": ["users", "studio-owners"]})

    captured = _install_mock_idp(
        monkeypatch,
        jwks_provider=lambda: list(current_keys),
        token_handler=token_handler,
        userinfo_handler=userinfo_handler,
        metadata={"id_token_signing_alg_values_supported": ["ES256"]},
    )

    # Pre-warm JWKS cache with old key and backdate last refresh past throttle window.
    with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
        start = client.get("/api/auth/oidc/login")
        qs = parse_qs(urlsplit(start.headers["location"]).query)
        recorded_nonce["value"] = qs["nonce"][0]

        # Seed old key into cache to simulate rotation after prior logins.
        with oidc._cache_lock:
            jwks_uri = "https://auth.example.com/application/o/colab-studio/jwks/"
            oidc._jwks_cache[jwks_uri] = (time.monotonic() + 3600, jwt.PyJWKSet.from_dict({"keys": [old_jwk]}))
            oidc._jwks_last_refresh[jwks_uri] = time.monotonic() - 120

        cb = client.get(f"/api/auth/oidc/callback?code=c1&state={qs['state'][0]}")
        assert cb.status_code == 303
        assert cb.headers["location"] == "/"
        assert captured["jwks_fetches"] == 1
        assert captured["userinfo_fetches"] == 1
        assert client.post("/api/auth/session").status_code == 200


def test_oidc_fail_closed_allowlist_and_security_rejections(monkeypatch):
    # 1. Fail-closed when no allowlist and allow_any_authenticated=False.
    _configure_oidc(
        monkeypatch,
        oidc_allowed_emails="",
        oidc_allowed_groups="",
        oidc_allowed_subs="",
        oidc_allow_any_authenticated=False,
    )
    priv_key, jwk_dict = _generate_rsa_jwk("rsa-sec")
    _install_mock_idp(monkeypatch, jwks_provider=lambda: [jwk_dict], token_handler=lambda _: httpx.Response(500))

    with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
        start = client.get("/api/auth/oidc/login")
        assert start.status_code == 303
        assert start.headers["location"] == "/?oidc_error=oidc_policy_unconfigured"

    # 2. Unverified email rejected even if email matches.
    _configure_oidc(monkeypatch, oidc_allowed_emails="owner@example.com")
    recorded_nonce = {}

    def make_token_handler(claims_override, *, alg="RS256", key=None, kid="rsa-sec"):
        def _handler(_form):
            claims = {
                "iss": "https://auth.example.com/application/o/colab-studio/",
                "sub": "user-1",
                "aud": "colab-studio-client",
                "exp": int(time.time()) + 300,
                "iat": int(time.time()),
                "nonce": recorded_nonce["value"],
                "email": "owner@example.com",
                "email_verified": False,
            }
            claims.update(claims_override)
            headers = {"kid": kid} if kid else None
            tok = jwt.encode(claims, key or priv_key, algorithm=alg, headers=headers)
            return httpx.Response(200, json={"id_token": tok})

        return _handler

    _install_mock_idp(
        monkeypatch,
        jwks_provider=lambda: [jwk_dict],
        token_handler=make_token_handler({"email_verified": False}),
    )
    with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
        start = client.get("/api/auth/oidc/login?next=//evil.example.com")
        qs = parse_qs(urlsplit(start.headers["location"]).query)
        recorded_nonce["value"] = qs["nonce"][0]

        # Wrong state is rejected.
        bad_state = client.get("/api/auth/oidc/callback?code=abc&state=wrong-state")
        assert bad_state.status_code == 303
        assert bad_state.headers["location"] == "/?oidc_error=invalid_state"

        # Start again and verify unverified email is forbidden.
        start2 = client.get("/api/auth/oidc/login")
        qs2 = parse_qs(urlsplit(start2.headers["location"]).query)
        recorded_nonce["value"] = qs2["nonce"][0]
        cb = client.get(f"/api/auth/oidc/callback?code=abc&state={qs2['state'][0]}")
        assert cb.status_code == 303
        assert cb.headers["location"] == "/?oidc_error=forbidden"
        assert client.post("/api/auth/session").status_code == 401

        # Provider error query param maps safely.
        cancel = client.get("/api/auth/oidc/login")
        cancel_state = parse_qs(urlsplit(cancel.headers["location"]).query)["state"][0]
        err_cb = client.get("/api/auth/oidc/callback", params={"error": "access_denied", "state": cancel_state})
        assert err_cb.status_code == 303
        assert err_cb.headers["location"] == "/?oidc_error=access_denied"

    # 3. Wrong nonce & HS256 algorithm confusion are rejected.
    for case_handler in (
        make_token_handler({"email_verified": True, "nonce": "wrong-nonce"}),
        make_token_handler({"email_verified": True, "iat": None}),
        make_token_handler({"email_verified": True, "aud": ["colab-studio-client", "other"], "azp": "colab-studio-client"}),
        make_token_handler({"email_verified": True}, alg="HS256", key="colab-studio-secret-32-bytes-hmac-key", kid=None),
    ):
        _install_mock_idp(monkeypatch, jwks_provider=lambda: [jwk_dict], token_handler=case_handler)
        with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
            start = client.get("/api/auth/oidc/login")
            qs = parse_qs(urlsplit(start.headers["location"]).query)
            recorded_nonce["value"] = qs["nonce"][0]
            cb = client.get(f"/api/auth/oidc/callback?code=abc&state={qs['state'][0]}")
            assert cb.status_code == 303
            assert cb.headers["location"] == "/?oidc_error=invalid_token"


def test_oidc_disable_password_login_and_allow_any_and_sub_allowlist(monkeypatch):
    _configure_oidc(
        monkeypatch,
        oidc_disable_password_login=True,
        oidc_allowed_emails="",
        oidc_allowed_subs="sub-owner-99",
    )
    priv_key, jwk_dict = _generate_rsa_jwk("rsa-sub")
    recorded_nonce = {}

    def token_handler(_form):
        tok = jwt.encode(
            {
                "iss": "https://auth.example.com/application/o/colab-studio/",
                "sub": "sub-owner-99",
                "aud": "colab-studio-client",
                "exp": int(time.time()) + 300,
                "iat": int(time.time()),
                "nonce": recorded_nonce["value"],
            },
            priv_key,
            algorithm="RS256",
            headers={"kid": "rsa-sub"},
        )
        return httpx.Response(200, json={"id_token": tok})

    _install_mock_idp(monkeypatch, jwks_provider=lambda: [jwk_dict], token_handler=token_handler)

    with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
        assert client.get("/api/auth/config").json()["password_enabled"] is False
        pw = client.post("/api/auth/login", json={"password": "local-fallback-password"})
        assert pw.status_code == 403
        assert pw.json()["code"] == "PASSWORD_LOGIN_DISABLED"

        # Unsafe next URL is sanitized to '/'.
        start = client.get("/api/auth/oidc/login?next=//evil.example.com/phish")
        qs = parse_qs(urlsplit(start.headers["location"]).query)
        recorded_nonce["value"] = qs["nonce"][0]
        cb = client.get(f"/api/auth/oidc/callback?code=ok&state={qs['state'][0]}")
        assert cb.status_code == 303
        assert cb.headers["location"] == "/"
        assert client.post("/api/auth/session").status_code == 200


@pytest.mark.parametrize("site_url,issuer,override", [
    ("http://studio.example.com", "https://auth.example.com", ""),
    ("https://studio.example.com", "http://auth.example.com", ""),
    ("https://studio.example.com", "https://auth.example.com", "https://other.example.com/callback"),
])
def test_oidc_requires_safe_callback_and_issuer(monkeypatch, site_url, issuer, override):
    _configure_oidc(monkeypatch, site_url=site_url, oidc_issuer_url=issuer, oidc_redirect_uri=override)
    monkeypatch.setattr(settings, "environment", "development")
    with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
        start = client.get("/api/auth/oidc/login")
        assert start.headers["location"] == "/?oidc_error=oidc_misconfigured"
        assert not start.headers.get_list("set-cookie")


def test_oidc_tracks_independent_browser_transactions_and_post_auth(monkeypatch):
    _configure_oidc(monkeypatch, oidc_allowed_subs="owner-sub", oidc_allowed_emails="")
    key, jwk = _generate_rsa_jwk()
    nonces = {}

    def token_handler(form):
        return httpx.Response(200, json={"id_token": jwt.encode({
            "iss": settings.oidc_issuer_url, "sub": "owner-sub", "aud": settings.oidc_client_id,
            "iat": int(time.time()), "exp": int(time.time()) + 300, "nonce": nonces[form["code"]],
        }, key, algorithm="RS256", headers={"kid": jwk["kid"]})})

    captured = _install_mock_idp(
        monkeypatch, jwks_provider=lambda: [jwk], token_handler=token_handler,
        metadata={"token_endpoint_auth_methods_supported": ["client_secret_post"]},
    )
    with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
        states = []
        codes = ("first", "second")
        starts = [
            client.build_request(
                "GET", "/api/auth/oidc/login", params={"reauthenticate": True, "next": f"/#{code}"}
            )
            for code in codes
        ]
        for code, request in zip(codes, starts, strict=True):
            start = client.send(request)
            params = parse_qs(urlsplit(start.headers["location"]).query)
            assert params["prompt"] == ["login"]
            nonces[code] = params["nonce"][0]
            states.append((code, params["state"][0]))

        callbacks = [
            client.build_request("GET", "/api/auth/oidc/callback", params={"code": code, "state": state})
            for code, state in states
        ]
        for code, callback in zip(codes, callbacks, strict=True):
            cb = client.send(callback)
            assert cb.headers["location"] == f"/#{code}"
            assert client.post("/api/auth/session").is_success
        assert not any(name.startswith("__Host-studio_oidc_") for name in client.cookies)
        assert captured["token_auth"] == [None, None]
        assert all(form["client_secret"] == settings.oidc_client_secret for form in captured["token_forms"])


def test_oidc_logout_events_revoke_only_the_target_provider_session(monkeypatch):
    from app.studio_sessions import issue_studio_session

    _configure_oidc(monkeypatch)
    key, jwk = _generate_rsa_jwk()
    _install_mock_idp(monkeypatch, jwks_provider=lambda: [jwk])
    now = int(time.time())
    identity = {"iss": settings.oidc_issuer_url, "sub": "owner-sub", "iat": now}
    target, _ = issue_studio_session(app.state.store, identity={**identity, "sid": "target"})
    other, _ = issue_studio_session(app.state.store, identity={**identity, "sid": "other"})
    claims = {
        "iss": identity["iss"], "sub": identity["sub"], "aud": settings.oidc_client_id,
        "sid": "target", "iat": now, "jti": "logout-event", "exp": now + 300,
        "events": {"http://schemas.openid.net/event/backchannel-logout": {}},
    }
    logout_token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": jwk["kid"]})
    with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
        target_header = {"Authorization": f"Bearer {target}"}
        other_header = {"Authorization": f"Bearer {other}"}
        assert client.get("/api/me", headers=target_header).is_success
        for _ in range(2):
            assert client.post("/api/auth/oidc/backchannel-logout", data={"logout_token": logout_token}).is_success
        assert client.get("/api/me", headers=target_header).status_code == 401
        assert client.get("/api/me", headers=other_header).is_success
        monkeypatch.setattr(settings, "oidc_allowed_emails", "updated@example.com")
        assert client.get("/api/me", headers=other_header).status_code == 401


def test_enrich_email_keeps_verification_bound_to_its_address(monkeypatch):
    _configure_oidc(monkeypatch)
    claims = {"sub": "owner-sub", "email": "owner@example.com"}
    trusted = {"sub": "owner-sub", "email": "owner@example.com", "email_verified": True}
    assert oidc.is_identity_allowed(oidc._enrich_claims(claims, trusted))[0]
    for profile in ({**trusted, "email": "other@example.com"}, {"email_verified": True}):
        assert not oidc.is_identity_allowed(oidc._enrich_claims(claims, profile))[0]


def test_oidc_bounds_state_cookies_and_next_length(monkeypatch):
    _configure_oidc(monkeypatch, oidc_allowed_subs="owner-sub", oidc_allowed_emails="")
    _, jwk = _generate_rsa_jwk()
    _install_mock_idp(monkeypatch, jwks_provider=lambda: [jwk])
    with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
        large_unicode_next = "/" + "汉" * 100
        allowed_unicode_next = "/" + "汉" * 80
        expected = {}
        for path in (["/" + "a" * 1024, large_unicode_next, allowed_unicode_next] * 3):
            res = client.get("/api/auth/oidc/login", params={"next": path})
            assert res.status_code == 302
            assert all(len(value.encode("ascii")) < 4096 for value in res.headers.get_list("set-cookie"))
            state = parse_qs(urlsplit(res.headers["location"]).query)["state"][0]
            expected[f"__Host-studio_oidc_{state}"] = path if path == allowed_unicode_next else "/"
        active = [name for name in client.cookies if name.startswith("__Host-studio_oidc_")]
        assert set(active) == set(list(expected)[-4:])
        for name in active:
            assert read_session(client.cookies.get(name))["next"] == expected[name]


def test_oidc_verifies_rs384_when_jwk_omits_optional_alg(monkeypatch):
    _configure_oidc(monkeypatch, oidc_allowed_subs="owner-sub", oidc_allowed_emails="")
    key, jwk = _generate_rsa_jwk()
    jwk_no_alg = {k: v for k, v in jwk.items() if k != "alg"}
    recorded_nonce = {}

    def token_handler(_form):
        now = int(time.time())
        tok = jwt.encode(
            {
                "iss": settings.oidc_issuer_url,
                "sub": "owner-sub",
                "aud": settings.oidc_client_id,
                "iat": now,
                "exp": now + 300,
                "nonce": recorded_nonce["value"],
            },
            key,
            algorithm="RS384",
            headers={"kid": jwk_no_alg["kid"]},
        )
        return httpx.Response(200, json={"id_token": tok})

    _install_mock_idp(
        monkeypatch,
        jwks_provider=lambda: [jwk_no_alg],
        token_handler=token_handler,
        metadata={"id_token_signing_alg_values_supported": ["RS256", "RS384"]},
    )
    with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
        start = client.get("/api/auth/oidc/login")
        qs = parse_qs(urlsplit(start.headers["location"]).query)
        recorded_nonce["value"] = qs["nonce"][0]
        cb = client.get("/api/auth/oidc/callback", params={"code": "c1", "state": qs["state"][0]})
        assert cb.status_code == 303
        assert cb.headers["location"] == "/"

        now = int(time.time())
        logout_tok = jwt.encode(
            {
                "iss": settings.oidc_issuer_url,
                "sub": "owner-sub",
                "aud": settings.oidc_client_id,
                "iat": now,
                "exp": now + 300,
                "jti": "logout-rs384-1",
                "events": {"http://schemas.openid.net/event/backchannel-logout": {}},
            },
            key,
            algorithm="RS384",
            headers={"kid": jwk_no_alg["kid"]},
        )
        bc = client.post("/api/auth/oidc/backchannel-logout", data={"logout_token": logout_tok})
        assert bc.status_code == 200


def test_password_rotation_and_clearing_revoke_existing_password_sessions(monkeypatch):
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-rotate")
    monkeypatch.setattr(settings, "oidc_enabled", False)
    monkeypatch.setattr(settings, "studio_password", "initial-secret-1")
    with TestClient(app, base_url="https://studio.example.com") as client:
        res = client.post("/api/auth/login", json={"password": "initial-secret-1"})
        assert res.status_code == 200
        tok = res.json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}
        assert client.get("/api/me", headers=headers).status_code == 200

        # Rotating STUDIO_PASSWORD invalidates existing password session immediately.
        monkeypatch.setattr(settings, "studio_password", "rotated-secret-2")
        assert client.get("/api/me", headers=headers).status_code == 401

        # Clearing STUDIO_PASSWORD also invalidates existing password session.
        monkeypatch.setattr(settings, "studio_password", "")
        assert client.get("/api/me", headers=headers).status_code == 401


@pytest.mark.parametrize("stored", [False, True])
def test_legacy_password_sessions_require_fresh_login(monkeypatch, stored):
    _configure_oidc(monkeypatch, oidc_enabled=False)
    now = int(time.time())
    payload = {"uid": "owner", "role": "admin", "purpose": "studio-session", "iat": now, "exp": now + 300}
    if stored:
        payload.update(auth="password", jti="legacy-session")
    token = sign_session(payload)
    if stored:
        with app.state.store.Session.begin() as session:
            session.add(StudioSessionRow(id=_token_id(token), expires_at=payload["exp"]))
    with TestClient(app, base_url="https://studio.example.com", cookies={"studio_session": token}) as client:
        assert client.get("/api/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
        assert client.post("/api/auth/session").status_code == 401


def test_native_ticket_requires_active_studio_parent(monkeypatch):
    from app import studio_sessions

    _configure_oidc(monkeypatch)
    monkeypatch.setattr(settings, "native_comfy_url", "https://native.example.com")
    with TestClient(app, base_url="https://studio.example.com") as client:
        login = client.post("/api/auth/login", json={"password": settings.studio_password})
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        monkeypatch.setattr(studio_sessions, "studio_session_ref", lambda _store, _raw: None)
        assert client.post("/api/gpu/native/ticket", headers=headers).status_code == 401


def test_native_session_inherits_studio_ttl_and_revocation(monkeypatch):
    from app.native_proxy import identity as native_identity
    from app.studio_sessions import issue_studio_session

    _configure_oidc(monkeypatch, oidc_session_max_age_seconds=900)
    monkeypatch.setattr(settings, "native_comfy_url", "https://native.example.com")
    key, jwk = _generate_rsa_jwk()
    _install_mock_idp(monkeypatch, jwks_provider=lambda: [jwk])

    with TestClient(app, base_url="https://studio.example.com", follow_redirects=False) as client:
        now = int(time.time())
        session_tok, _ = issue_studio_session(
            app.state.store,
            identity={"iss": settings.oidc_issuer_url, "sub": "owner-sub", "sid": "sid-native-1", "iat": now},
        )
        ticket_resp = client.post("/api/gpu/native/ticket", headers={"Authorization": f"Bearer {session_tok}"})
        assert ticket_resp.status_code == 200
        ticket = ticket_resp.json()["data"]["ticket"]

        # Exchange handoff ticket on Native host -> studio_native cookie must inherit <= 900s expiry and ss_id.
        exchange = client.post(
            "https://native.example.com/_studio/session",
            content=f"ticket={ticket}",
            headers={"Origin": "https://studio.example.com", "Content-Type": "application/x-www-form-urlencoded"},
        )
        assert exchange.status_code == 303
        native_cookie = exchange.cookies.get("studio_native")
        assert native_cookie
        native_payload = read_session(native_cookie)
        assert native_payload["exp"] - native_payload["iat"] <= 900
        assert native_identity({}, {"studio_native": native_cookie}, native_url="https://native.example.com", store=app.state.store) == "owner"

        # Revoking parent Studio session immediately invalidates studio_native!
        client.post("/api/auth/logout", headers={"Authorization": f"Bearer {session_tok}"})
        assert native_identity({}, {"studio_native": native_cookie}, native_url="https://native.example.com", store=app.state.store) is None

