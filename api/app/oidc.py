"""Optional OpenID Connect (OIDC) authentication (e.g. Authentik) using httpx + PyJWT."""

from __future__ import annotations

import base64
import hashlib
import secrets
import threading
import time
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx
import jwt
from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse

from .common import APIError
from .config import settings
from .security import read_session, sign_session

router = APIRouter(prefix="/api/auth/oidc", tags=["auth"])

_OIDC_STATE_COOKIE = "studio_oidc_state"
_OIDC_STATE_TTL_SECONDS = 600
_CACHE_TTL_SECONDS = 3600
_JWKS_MIN_REFRESH_INTERVAL_SECONDS = 30
_ALLOWED_ID_TOKEN_ALGS = frozenset(
    {"RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "PS256", "PS384", "PS512", "EdDSA"}
)
_LOCAL_HTTP_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

_cache_lock = threading.Lock()
_discovery_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_jwks_cache: dict[str, tuple[float, jwt.PyJWKSet]] = {}
_jwks_last_refresh: dict[str, float] = {}


def clear_oidc_caches() -> None:
    """Clear in-memory OIDC discovery and JWKS caches (primarily for tests)."""
    with _cache_lock:
        _discovery_cache.clear()
        _jwks_cache.clear()
        _jwks_last_refresh.clear()


def _parse_csv(raw: str, *, lower: bool = False) -> frozenset[str]:
    values = []
    for part in (raw or "").split(","):
        item = part.strip()
        if item:
            values.append(item.lower() if lower else item)
    return frozenset(values)


def is_oidc_configured() -> bool:
    return bool(
        settings.oidc_enabled
        and settings.oidc_issuer_url.strip()
        and settings.oidc_client_id.strip()
    )


def has_access_policy() -> bool:
    return bool(
        settings.oidc_allow_any_authenticated
        or _parse_csv(settings.oidc_allowed_emails, lower=True)
        or _parse_csv(settings.oidc_allowed_groups)
        or _parse_csv(settings.oidc_allowed_subs)
    )


def is_password_login_enabled() -> bool:
    if not settings.studio_password:
        return False
    if is_oidc_configured() and settings.oidc_disable_password_login:
        return False
    return True


def auth_config_payload() -> dict[str, Any]:
    oidc_active = is_oidc_configured()
    provider_name = settings.oidc_provider_name.strip() or "Authentik"
    return {
        "oidc_enabled": oidc_active,
        "provider_name": provider_name,
        "auto_redirect": bool(oidc_active and settings.oidc_auto_redirect),
        "password_enabled": is_password_login_enabled(),
        "login_url": "/api/auth/oidc/login" if oidc_active else None,
    }


def _validate_endpoint_url(url: str, *, label: str) -> str:
    cleaned = (url or "").strip()
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not cleaned or not host or parsed.username or parsed.password or parsed.fragment:
        raise APIError("OIDC_MISCONFIGURED", f"无效的 OIDC {label} 地址", 500)
    if scheme == "https":
        return cleaned
    if scheme == "http" and (
        host in _LOCAL_HTTP_HOSTS or settings.environment in {"development", "offline-test"}
    ):
        return cleaned
    raise APIError("OIDC_MISCONFIGURED", f"OIDC {label} 必须使用 HTTPS", 500)


def _normalized_issuer_url() -> str:
    issuer = _validate_endpoint_url(settings.oidc_issuer_url, label="Issuer URL")
    if urlsplit(issuer).query:
        raise APIError("OIDC_MISCONFIGURED", "OIDC Issuer URL 不能包含查询参数", 500)
    return issuer


def redirect_uri() -> str:
    configured = settings.oidc_redirect_uri.strip()
    if configured:
        return _validate_endpoint_url(configured, label="Redirect URI")
    return settings.site_url.rstrip("/") + "/api/auth/oidc/callback"


def _normalized_scopes() -> str:
    parts = [s for s in (settings.oidc_scopes or "").split() if s]
    if "openid" not in parts:
        parts.insert(0, "openid")
    return " ".join(parts)


def _safe_next_path(value: str | None) -> str:
    if not value:
        return "/"
    trimmed = value.strip()
    if not trimmed.startswith("/") or trimmed.startswith("//") or "\\" in trimmed:
        return "/"
    if any(ch in trimmed for ch in ("\r", "\n")):
        return "/"
    return trimmed


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _make_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=10.0, follow_redirects=False)


async def _get_discovery(issuer_url: str) -> dict[str, Any]:
    cache_key = issuer_url.rstrip("/")
    now = time.monotonic()
    with _cache_lock:
        cached = _discovery_cache.get(cache_key)
        if cached and cached[0] > now:
            return cached[1]

    discovery_url = f"{cache_key}/.well-known/openid-configuration"
    try:
        async with _make_http_client() as client:
            resp = await client.get(discovery_url, headers={"Accept": "application/json"})
    except httpx.HTTPError as exc:
        raise APIError("OIDC_UNAVAILABLE", "无法连接身份提供商获取 OIDC 配置", 502) from exc

    if resp.status_code != 200:
        raise APIError("OIDC_UNAVAILABLE", f"身份提供商 OIDC 配置请求失败（HTTP {resp.status_code}）", 502)
    try:
        data = resp.json()
    except ValueError as exc:
        raise APIError("OIDC_UNAVAILABLE", "身份提供商返回了无效的 OIDC 配置", 502) from exc

    if not isinstance(data, dict):
        raise APIError("OIDC_UNAVAILABLE", "身份提供商返回了无效的 OIDC 配置", 502)

    discovered_issuer = str(data.get("issuer") or "").strip()
    if not discovered_issuer or discovered_issuer.rstrip("/") != cache_key:
        raise APIError("OIDC_MISCONFIGURED", "OIDC Discovery 返回的 issuer 与配置不匹配", 502)

    for field in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
        endpoint = str(data.get(field) or "").strip()
        if not endpoint:
            raise APIError("OIDC_MISCONFIGURED", f"OIDC Discovery 缺少 {field}", 502)
        _validate_endpoint_url(endpoint, label=field)

    userinfo_endpoint = str(data.get("userinfo_endpoint") or "").strip()
    if userinfo_endpoint:
        _validate_endpoint_url(userinfo_endpoint, label="userinfo_endpoint")

    with _cache_lock:
        _discovery_cache[cache_key] = (now + _CACHE_TTL_SECONDS, data)
    return data


async def _get_jwks(jwks_uri: str, *, force_refresh: bool = False) -> jwt.PyJWKSet:
    now = time.monotonic()
    with _cache_lock:
        cached = _jwks_cache.get(jwks_uri)
        last_refresh = _jwks_last_refresh.get(jwks_uri, 0.0)
        if cached and not force_refresh and cached[0] > now:
            return cached[1]
        if cached and force_refresh and (now - last_refresh) < _JWKS_MIN_REFRESH_INTERVAL_SECONDS:
            return cached[1]

    try:
        async with _make_http_client() as client:
            resp = await client.get(jwks_uri, headers={"Accept": "application/json"})
    except httpx.HTTPError as exc:
        raise APIError("OIDC_UNAVAILABLE", "无法从身份提供商获取 JWKS 公钥", 502) from exc

    if resp.status_code != 200:
        raise APIError("OIDC_UNAVAILABLE", f"JWKS 请求失败（HTTP {resp.status_code}）", 502)
    try:
        jwks_data = resp.json()
        jwk_set = jwt.PyJWKSet.from_dict(jwks_data)
    except Exception as exc:
        raise APIError("OIDC_INVALID_TOKEN", "无法解析身份提供商 JWKS 公钥", 502) from exc

    with _cache_lock:
        _jwks_cache[jwks_uri] = (now + _CACHE_TTL_SECONDS, jwk_set)
        _jwks_last_refresh[jwks_uri] = now
    return jwk_set


def _select_jwk(jwk_set: jwt.PyJWKSet, kid: str | None) -> jwt.PyJWK | None:
    if kid:
        try:
            return jwk_set[kid]
        except KeyError:
            return None
    signing_keys = [k for k in jwk_set.keys if getattr(k, "public_key_use", None) in (None, "sig")]
    if len(signing_keys) == 1:
        return signing_keys[0]
    if len(jwk_set.keys) == 1:
        return jwk_set.keys[0]
    return None


async def _verify_id_token(
    id_token: str,
    *,
    discovery: dict[str, Any],
    expected_nonce: str,
) -> dict[str, Any]:
    try:
        header = jwt.get_unverified_header(id_token)
    except jwt.PyJWTError as exc:
        raise APIError("OIDC_INVALID_TOKEN", "id_token 头部格式无效", 401) from exc

    alg = str(header.get("alg") or "")
    if alg not in _ALLOWED_ID_TOKEN_ALGS:
        raise APIError("OIDC_INVALID_TOKEN", "不支持的 id_token 签名算法", 401)

    kid = header.get("kid")
    kid_str = str(kid) if isinstance(kid, str) and kid else None
    jwks_uri = str(discovery["jwks_uri"])

    jwk_set = await _get_jwks(jwks_uri, force_refresh=False)
    signing_key = _select_jwk(jwk_set, kid_str)
    if signing_key is None:
        jwk_set = await _get_jwks(jwks_uri, force_refresh=True)
        signing_key = _select_jwk(jwk_set, kid_str)
    if signing_key is None:
        raise APIError("OIDC_INVALID_TOKEN", "未找到匹配的 JWKS 验签公钥", 401)

    client_id = settings.oidc_client_id.strip()
    expected_issuer = str(discovery["issuer"])
    try:
        claims = jwt.decode(
            id_token,
            signing_key.key,
            algorithms=[alg],
            audience=client_id,
            issuer=expected_issuer,
            leeway=30,
            options={"require": ["exp", "iss", "sub", "aud"]},
        )
    except jwt.PyJWTError as exc:
        raise APIError("OIDC_INVALID_TOKEN", "id_token 签名或声明校验失败", 401) from exc

    nonce = claims.get("nonce")
    if not isinstance(nonce, str) or not nonce or not secrets.compare_digest(nonce, expected_nonce):
        raise APIError("OIDC_INVALID_TOKEN", "id_token nonce 校验失败", 401)

    aud = claims.get("aud")
    if isinstance(aud, list) and len(aud) > 1:
        azp = claims.get("azp")
        if not isinstance(azp, str) or not secrets.compare_digest(azp, client_id):
            raise APIError("OIDC_INVALID_TOKEN", "id_token azp 与客户端不匹配", 401)

    return claims


async def _fetch_userinfo(userinfo_endpoint: str, access_token: str, expected_sub: str) -> dict[str, Any]:
    try:
        async with _make_http_client() as client:
            resp = await client.get(
                userinfo_endpoint,
                headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json"},
            )
    except httpx.HTTPError:
        return {}
    if resp.status_code != 200:
        return {}
    try:
        data = resp.json()
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    userinfo_sub = data.get("sub")
    if not isinstance(userinfo_sub, str) or not secrets.compare_digest(userinfo_sub, expected_sub):
        raise APIError("OIDC_INVALID_TOKEN", "userinfo sub 与 id_token 不匹配", 401)
    return data


def _extract_groups(claims: dict[str, Any]) -> set[str]:
    raw_groups = claims.get("groups")
    if isinstance(raw_groups, list):
        return {str(g).strip() for g in raw_groups if isinstance(g, str) and g.strip()}
    return set()


def is_identity_allowed(claims: dict[str, Any]) -> tuple[bool, str]:
    allowed_emails = _parse_csv(settings.oidc_allowed_emails, lower=True)
    allowed_groups = _parse_csv(settings.oidc_allowed_groups)
    allowed_subs = _parse_csv(settings.oidc_allowed_subs)

    if not allowed_emails and not allowed_groups and not allowed_subs:
        if settings.oidc_allow_any_authenticated:
            return True, ""
        return False, "oidc_policy_unconfigured"

    sub = str(claims.get("sub") or "").strip()
    if allowed_subs and sub and sub in allowed_subs:
        return True, ""

    email = str(claims.get("email") or "").strip().lower()
    email_verified = claims.get("email_verified")
    if allowed_emails and email and email_verified is True and email in allowed_emails:
        return True, ""

    groups = _extract_groups(claims)
    if allowed_groups and groups.intersection(allowed_groups):
        return True, ""

    return False, "forbidden"


def _error_redirect(code: str) -> RedirectResponse:
    response = RedirectResponse(f"/?{urlencode({'oidc_error': code})}", status_code=303)
    response.delete_cookie(
        _OIDC_STATE_COOKIE,
        path="/api/auth/oidc",
        httponly=True,
        secure=settings.site_url.startswith("https://"),
        samesite="lax",
    )
    return response


@router.get("/login")
async def oidc_login(next: str = "/"):
    if not is_oidc_configured():
        raise APIError("OIDC_DISABLED", "未启用或未完整配置 OIDC 登录", 404)
    if not has_access_policy():
        return _error_redirect("oidc_policy_unconfigured")

    issuer_url = _normalized_issuer_url()
    try:
        discovery = await _get_discovery(issuer_url)
    except APIError:
        return _error_redirect("oidc_unavailable")

    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(48)
    next_path = _safe_next_path(next)
    now = int(time.time())

    state_token = sign_session(
        {
            "purpose": "oidc-state",
            "state": state,
            "nonce": nonce,
            "cv": code_verifier,
            "next": next_path,
            "iat": now,
            "exp": now + _OIDC_STATE_TTL_SECONDS,
        }
    )

    params = {
        "response_type": "code",
        "client_id": settings.oidc_client_id.strip(),
        "redirect_uri": redirect_uri(),
        "scope": _normalized_scopes(),
        "state": state,
        "nonce": nonce,
        "code_challenge": _pkce_challenge(code_verifier),
        "code_challenge_method": "S256",
    }
    auth_endpoint = str(discovery["authorization_endpoint"])
    sep = "&" if "?" in auth_endpoint else "?"
    target_url = f"{auth_endpoint}{sep}{urlencode(params)}"

    response = RedirectResponse(target_url, status_code=302)
    response.set_cookie(
        _OIDC_STATE_COOKIE,
        state_token,
        httponly=True,
        secure=settings.site_url.startswith("https://"),
        samesite="lax",
        max_age=_OIDC_STATE_TTL_SECONDS,
        path="/api/auth/oidc",
    )
    return response


@router.get("/callback")
async def oidc_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    if not is_oidc_configured():
        raise APIError("OIDC_DISABLED", "未启用或未完整配置 OIDC 登录", 404)

    if error:
        safe_code = "access_denied" if error == "access_denied" else "oidc_error"
        return _error_redirect(safe_code)

    raw_state_cookie = request.cookies.get(_OIDC_STATE_COOKIE, "")
    state_payload = read_session(raw_state_cookie)
    if (
        not state_payload
        or state_payload.get("purpose") != "oidc-state"
        or not isinstance(state_payload.get("state"), str)
        or not isinstance(state_payload.get("nonce"), str)
        or not isinstance(state_payload.get("cv"), str)
        or not code
        or not state
        or not secrets.compare_digest(state_payload["state"], state)
    ):
        return _error_redirect("invalid_state")

    issuer_url = _normalized_issuer_url()
    try:
        discovery = await _get_discovery(issuer_url)
    except APIError:
        return _error_redirect("oidc_unavailable")

    token_form = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri(),
        "client_id": settings.oidc_client_id.strip(),
        "code_verifier": state_payload["cv"],
    }
    if settings.oidc_client_secret.strip():
        token_form["client_secret"] = settings.oidc_client_secret.strip()

    try:
        async with _make_http_client() as client:
            token_resp = await client.post(
                str(discovery["token_endpoint"]),
                data=token_form,
                headers={"Accept": "application/json"},
            )
    except httpx.HTTPError:
        return _error_redirect("token_exchange_failed")

    if token_resp.status_code != 200:
        return _error_redirect("token_exchange_failed")

    try:
        token_data = token_resp.json()
    except ValueError:
        return _error_redirect("token_exchange_failed")

    id_token = token_data.get("id_token") if isinstance(token_data, dict) else None
    access_token = token_data.get("access_token") if isinstance(token_data, dict) else None
    if not isinstance(id_token, str) or not id_token:
        return _error_redirect("invalid_token")

    try:
        claims = await _verify_id_token(
            id_token,
            discovery=discovery,
            expected_nonce=state_payload["nonce"],
        )
    except APIError as exc:
        return _error_redirect("oidc_unavailable" if exc.code == "OIDC_UNAVAILABLE" else "invalid_token")

    # Enrich missing email/groups claims from /userinfo when needed for allowlist matching.
    userinfo_endpoint = str(discovery.get("userinfo_endpoint") or "").strip()
    needs_groups = bool(_parse_csv(settings.oidc_allowed_groups)) and not _extract_groups(claims)
    needs_email = bool(_parse_csv(settings.oidc_allowed_emails, lower=True)) and (
        not claims.get("email") or claims.get("email_verified") is None
    )
    if (needs_groups or needs_email) and userinfo_endpoint and isinstance(access_token, str) and access_token:
        try:
            userinfo = await _fetch_userinfo(userinfo_endpoint, access_token, str(claims["sub"]))
        except APIError:
            return _error_redirect("invalid_token")
        merged = dict(claims)
        for key in ("email", "email_verified", "groups"):
            if key in userinfo and (key not in merged or merged[key] is None):
                merged[key] = userinfo[key]
        claims = merged

    allowed, deny_reason = is_identity_allowed(claims)
    if not allowed:
        return _error_redirect(deny_reason)

    now = int(time.time())
    ttl = settings.studio_session_ttl_seconds
    session_token = sign_session(
        {
            "uid": "owner",
            "role": "admin",
            "purpose": "studio-session",
            "auth": "oidc",
            "iat": now,
            "exp": now + ttl,
        }
    )

    next_path = _safe_next_path(state_payload.get("next"))
    response = RedirectResponse(next_path, status_code=303)
    response.set_cookie(
        "studio_session",
        session_token,
        httponly=True,
        secure=settings.site_url.startswith("https://"),
        samesite="lax",
        max_age=ttl,
        path="/",
    )
    response.delete_cookie(
        _OIDC_STATE_COOKIE,
        path="/api/auth/oidc",
        httponly=True,
        secure=settings.site_url.startswith("https://"),
        samesite="lax",
    )
    return response
