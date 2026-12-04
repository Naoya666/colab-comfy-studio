"""Optional OpenID Connect (OIDC) authentication (e.g. Authentik) using httpx + PyJWT."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import math
import re
import secrets
import threading
import time
from typing import Any
from urllib.parse import quote_plus, urlencode, urlsplit

import httpx
import jwt
from fastapi import APIRouter, Form, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import RedirectResponse, Response

from .common import APIError, get_store
from .config import settings
from .security import read_session, sign_session
from .studio_sessions import issue_studio_session, password_login_blocked, record_oidc_logout

router = APIRouter(prefix="/api/auth/oidc", tags=["auth"])

_STATE_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")
_OIDC_STATE_TTL_SECONDS = 600
_MAX_PENDING_OIDC_STATES = 4
_MAX_NEXT_PATH_LENGTH = 256
_CACHE_TTL_SECONDS = 3600
_JWKS_MIN_REFRESH_INTERVAL_SECONDS = 30
_BACKCHANNEL_RATE_WINDOW_SECONDS = 60.0
_BACKCHANNEL_RATE_MAX_REQUESTS = 30
_BACKCHANNEL_RATE_MAX_KEYS = 2048
_ALLOWED_ID_TOKEN_ALGS = frozenset(
    {"RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "PS256", "PS384", "PS512", "EdDSA"}
)
_LOCAL_HTTP_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_BACKCHANNEL_EVENT = "http://schemas.openid.net/event/backchannel-logout"

_cache_lock = threading.Lock()
_discovery_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_jwks_cache: dict[str, tuple[float, jwt.PyJWKSet]] = {}
_jwks_last_refresh: dict[str, float] = {}
_jwks_fetch_locks: dict[tuple[int, str], asyncio.Lock] = {}
_backchannel_limits: dict[str, list[float]] = {}


def clear_oidc_caches() -> None:
    """Clear in-memory OIDC discovery and JWKS caches (primarily for tests)."""
    with _cache_lock:
        _discovery_cache.clear()
        _jwks_cache.clear()
        _jwks_last_refresh.clear()
        _jwks_fetch_locks.clear()
        _backchannel_limits.clear()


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
    return bool(settings.studio_password) and not password_login_blocked()


def auth_config_payload() -> dict[str, Any]:
    oidc_active = is_oidc_configured()
    auto_redirect = oidc_active and settings.oidc_auto_redirect and has_access_policy() and bool(settings.session_secret)
    if auto_redirect:
        try:
            _normalized_issuer_url()
            redirect_uri()
        except APIError:
            auto_redirect = False
    provider_name = settings.oidc_provider_name.strip() or "Authentik"
    return {
        "oidc_enabled": oidc_active,
        "provider_name": provider_name,
        "auto_redirect": auto_redirect,
        "password_enabled": is_password_login_enabled(),
        "login_url": "/api/auth/oidc/login" if oidc_active else None,
    }


def _validate_endpoint_url(url: str, *, label: str, allow_loopback: bool = True) -> str:
    cleaned = (url or "").strip()
    try:
        parsed = urlsplit(cleaned)
        parsed.port  # Validate the port before passing the URL to httpx or the browser.
    except ValueError as exc:
        raise APIError("OIDC_MISCONFIGURED", f"无效的 OIDC {label} 地址", 500) from exc
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if (
        not cleaned or not host or parsed.username is not None or parsed.password is not None
        or "#" in cleaned or "\\" in cleaned or any(ord(ch) <= 32 for ch in cleaned)
    ):
        raise APIError("OIDC_MISCONFIGURED", f"无效的 OIDC {label} 地址", 500)
    if scheme == "https":
        return cleaned
    if scheme == "http" and allow_loopback and host in _LOCAL_HTTP_HOSTS:
        return cleaned
    raise APIError("OIDC_MISCONFIGURED", f"OIDC {label} 必须使用 HTTPS", 500)


def _normalized_issuer_url() -> str:
    issuer = _validate_endpoint_url(settings.oidc_issuer_url, label="Issuer URL")
    if "?" in issuer:
        raise APIError("OIDC_MISCONFIGURED", "OIDC Issuer URL 不能包含查询参数", 500)
    if len(issuer) > 512:
        raise APIError("OIDC_MISCONFIGURED", "OIDC Issuer URL 过长", 500)
    return issuer


def redirect_uri() -> str:
    site = _validate_endpoint_url(settings.site_url, label="SITE_URL")
    site_parts = urlsplit(site)
    if site_parts.path not in ("", "/") or "?" in site:
        raise APIError("OIDC_MISCONFIGURED", "OIDC 的 SITE_URL 必须是站点根地址", 500)
    configured = settings.oidc_redirect_uri.strip()
    callback = _validate_endpoint_url(
        configured or site.rstrip("/") + "/api/auth/oidc/callback", label="Redirect URI"
    )
    callback_parts = urlsplit(callback)
    site_origin = (site_parts.scheme, site_parts.hostname, site_parts.port or (443 if site_parts.scheme == "https" else 80))
    callback_origin = (
        callback_parts.scheme, callback_parts.hostname,
        callback_parts.port or (443 if callback_parts.scheme == "https" else 80),
    )

    if callback_origin != site_origin:
        raise APIError("OIDC_MISCONFIGURED", "OIDC 回调必须与 SITE_URL 同源", 500)
    return callback


def _normalized_scopes() -> str:
    parts = [s for s in (settings.oidc_scopes or "").split() if s]
    if "openid" not in parts:
        parts.insert(0, "openid")
    return " ".join(parts)


def _safe_next_path(value: str | None) -> str:
    if not value:
        return "/"
    trimmed = value.strip()
    if len(trimmed) > _MAX_NEXT_PATH_LENGTH:
        return "/"
    if not trimmed.startswith("/") or trimmed.startswith("//") or "\\" in trimmed:
        return "/"
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in trimmed):
        return "/"
    return trimmed


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _make_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=10.0, follow_redirects=False)


async def _get_discovery(issuer_url: str) -> dict[str, Any]:
    cache_key = issuer_url
    now = time.monotonic()
    with _cache_lock:
        cached = _discovery_cache.get(cache_key)
        if cached and cached[0] > now:
            return cached[1]

    discovery_url = f"{issuer_url.rstrip('/')}/.well-known/openid-configuration"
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

    if data.get("issuer") != issuer_url:
        raise APIError("OIDC_MISCONFIGURED", "OIDC Discovery 返回的 issuer 与配置不匹配", 502)

    allow_loopback = urlsplit(issuer_url).scheme == "http"
    for field in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
        endpoint = data.get(field)
        if not isinstance(endpoint, str) or not endpoint:
            raise APIError("OIDC_MISCONFIGURED", f"OIDC Discovery 缺少 {field}", 502)
        data[field] = _validate_endpoint_url(endpoint, label=field, allow_loopback=allow_loopback)

    if isinstance(data.get("userinfo_endpoint"), str) and data["userinfo_endpoint"]:
        data["userinfo_endpoint"] = _validate_endpoint_url(
            data["userinfo_endpoint"], label="userinfo_endpoint", allow_loopback=allow_loopback
        )

    with _cache_lock:
        _discovery_cache[cache_key] = (now + _CACHE_TTL_SECONDS, data)
    return data


def _jwks_lock_for(jwks_uri: str) -> asyncio.Lock:
    loop_id = id(asyncio.get_running_loop())
    key = (loop_id, jwks_uri)
    with _cache_lock:
        if len(_jwks_fetch_locks) > 128:
            _jwks_fetch_locks.clear()
        lock = _jwks_fetch_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _jwks_fetch_locks[key] = lock
        return lock


async def _get_jwks(jwks_uri: str, *, force_refresh: bool = False) -> jwt.PyJWKSet:
    now = time.monotonic()
    with _cache_lock:
        cached = _jwks_cache.get(jwks_uri)
        last_refresh = _jwks_last_refresh.get(jwks_uri, 0.0)
        if cached and not force_refresh and cached[0] > now:
            return cached[1]
        if cached and force_refresh and (now - last_refresh) < _JWKS_MIN_REFRESH_INTERVAL_SECONDS:
            return cached[1]

    async with _jwks_lock_for(jwks_uri):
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

        done = time.monotonic()
        with _cache_lock:
            _jwks_cache[jwks_uri] = (done + _CACHE_TTL_SECONDS, jwk_set)
            _jwks_last_refresh[jwks_uri] = done
        return jwk_set


def _jwk_matches_alg(key: jwt.PyJWK, alg: str) -> bool:
    raw = getattr(key, "_jwk_data", None)
    raw_alg = raw.get("alg") if isinstance(raw, dict) else None
    if raw_alg is not None:
        return raw_alg == alg
    kty = raw.get("kty") if isinstance(raw, dict) else None
    if alg in {"RS256", "RS384", "RS512", "PS256", "PS384", "PS512"}:
        return kty == "RSA"
    if alg == "ES256":
        return kty == "EC" and isinstance(raw, dict) and raw.get("crv") == "P-256"
    if alg == "ES384":
        return kty == "EC" and isinstance(raw, dict) and raw.get("crv") == "P-384"
    if alg == "ES512":
        return kty == "EC" and isinstance(raw, dict) and raw.get("crv") == "P-521"
    if alg == "EdDSA":
        return kty == "OKP"
    return key.algorithm_name == alg


def _select_jwk(jwk_set: jwt.PyJWKSet, kid: str | None, alg: str) -> jwt.PyJWK | None:
    keys = [
        key for key in jwk_set.keys
        if key.public_key_use in (None, "sig") and _jwk_matches_alg(key, alg)
        and (kid is None or key.key_id == kid)
    ]
    return keys[0] if len(keys) == 1 else None


async def _verify_provider_token(
    token: str,
    *,
    discovery: dict[str, Any],
    required_claims: list[str],
) -> dict[str, Any]:
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise APIError("OIDC_INVALID_TOKEN", "OIDC Token 头部格式无效", 401) from exc

    alg = header.get("alg")
    advertised = discovery.get("id_token_signing_alg_values_supported", ["RS256"])
    if not isinstance(alg, str) or alg not in _ALLOWED_ID_TOKEN_ALGS or (
        not isinstance(advertised, list) or alg not in advertised
    ):
        raise APIError("OIDC_INVALID_TOKEN", "OIDC Token 需要受支持的非对称签名算法", 401)
    kid = header.get("kid")
    if kid is not None and (not isinstance(kid, str) or not kid):
        raise APIError("OIDC_INVALID_TOKEN", "OIDC Token kid 无效", 401)

    client_id = settings.oidc_client_id.strip()
    for force_refresh in (False, True):
        keys = await _get_jwks(discovery["jwks_uri"], force_refresh=force_refresh)
        signing_key = _select_jwk(keys, kid, alg)
        if signing_key is None:
            continue
        try:
            claims = jwt.decode(
                token, signing_key.key, algorithms=[alg], audience=client_id, issuer=discovery["issuer"],
                leeway=30, options={"require": required_claims},
            )
        except jwt.InvalidSignatureError:
            continue
        except (jwt.PyJWTError, TypeError, ValueError, OverflowError) as exc:
            raise APIError("OIDC_INVALID_TOKEN", "OIDC Token 声明校验失败", 401) from exc
        break
    else:
        raise APIError("OIDC_INVALID_TOKEN", "OIDC Token 验签失败", 401)

    aud = claims.get("aud")
    if aud != client_id and aud != [client_id]:
        raise APIError("OIDC_INVALID_TOKEN", "OIDC Token 包含未信任的 audience", 401)
    if "azp" in claims and claims["azp"] != client_id:
        raise APIError("OIDC_INVALID_TOKEN", "OIDC Token azp 与客户端不匹配", 401)
    for field in ("iat", "exp"):
        value = claims.get(field)
        if field in claims and not (type(value) is int or type(value) is float and math.isfinite(value)):
            raise APIError("OIDC_INVALID_TOKEN", f"OIDC Token {field} 无效", 401)
    return claims


def _valid_identifier(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 255 and value.isascii()


async def _verify_id_token(
    id_token: str, *, discovery: dict[str, Any], expected_nonce: str,
) -> dict[str, Any]:
    claims = await _verify_provider_token(
        id_token, discovery=discovery, required_claims=["exp", "iss", "sub", "aud", "iat", "nonce"],
    )
    if claims["nonce"] != expected_nonce or "events" in claims:
        raise APIError("OIDC_INVALID_TOKEN", "id_token nonce 或令牌类型无效", 401)
    if not _valid_identifier(claims["sub"]) or ("sid" in claims and not _valid_identifier(claims["sid"])):
        raise APIError("OIDC_INVALID_TOKEN", "id_token sub 或 sid 无效", 401)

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
    if userinfo_sub != expected_sub:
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

    sub = claims.get("sub")
    if allowed_subs and sub and sub in allowed_subs:
        return True, ""

    email = _email(claims)
    email_verified = claims.get("email_verified")
    if allowed_emails and email and email_verified is True and email in allowed_emails:
        return True, ""

    groups = _extract_groups(claims)
    if allowed_groups and groups.intersection(allowed_groups):
        return True, ""

    return False, "forbidden"


def _email(claims: dict[str, Any]) -> str:
    value = claims.get("email")
    return value.strip().lower() if isinstance(value, str) else ""


def _enrich_claims(claims: dict[str, Any], userinfo: dict[str, Any]) -> dict[str, Any]:
    merged = dict(claims)
    token_email, profile_email = _email(claims), _email(userinfo)
    if token_email and profile_email and token_email != profile_email:
        merged["email_verified"] = False
    elif (
        (not token_email or claims.get("email_verified") is None)
        and profile_email and userinfo.get("email_verified") is True
    ):
        merged.update(email=profile_email, email_verified=True)
    if not _extract_groups(claims) and _extract_groups(userinfo):
        merged["groups"] = userinfo["groups"]
    return merged


def _state_cookie_name(callback_uri: str) -> str:
    prefix = "__Host-" if urlsplit(callback_uri).scheme == "https" else ""
    return f"{prefix}studio_oidc"


def _clear_state_cookie(response: RedirectResponse, cookie: str) -> None:
    response.delete_cookie(cookie, path="/", httponly=True, secure=cookie.startswith("__Host-"), samesite="lax")


def _read_pending_states(raw: str, now: int) -> list[dict[str, Any]]:
    payload = read_session(raw) if raw else None
    if not payload or payload.get("purpose") != "oidc-states" or not isinstance(payload.get("items"), list):
        return []
    valid: list[dict[str, Any]] = []
    for item in payload["items"]:
        if (
            isinstance(item, dict)
            and isinstance(item.get("state"), str)
            and isinstance(item.get("nonce"), str)
            and isinstance(item.get("cv"), str)
            and isinstance(item.get("exp"), int)
            and item["exp"] > now
        ):
            valid.append(item)
    return valid[-_MAX_PENDING_OIDC_STATES:]


def _write_pending_states(response: RedirectResponse, cookie: str, items: list[dict[str, Any]], now: int) -> None:
    active = [item for item in items if isinstance(item.get("exp"), int) and item["exp"] > now][-_MAX_PENDING_OIDC_STATES:]
    if not active:
        _clear_state_cookie(response, cookie)
        return
    max_exp = max(int(item["exp"]) for item in active)
    token = sign_session({"purpose": "oidc-states", "items": active, "iat": now, "exp": max_exp})
    response.set_cookie(
        cookie,
        token,
        httponly=True,
        secure=cookie.startswith("__Host-"),
        samesite="lax",
        max_age=max(1, max_exp - now),
        path="/",
    )


def _error_redirect(
    code: str,
    cookie: str | None = None,
    remaining_states: list[dict[str, Any]] | None = None,
) -> RedirectResponse:
    response = RedirectResponse(f"/?{urlencode({'oidc_error': code})}", status_code=303)
    if cookie:
        if remaining_states:
            _write_pending_states(response, cookie, remaining_states, int(time.time()))
        else:
            _clear_state_cookie(response, cookie)
    return response


def _token_endpoint_auth(discovery: dict[str, Any], token_form: dict[str, str]) -> httpx.BasicAuth | None:
    secret = settings.oidc_client_secret
    advertised = discovery.get("token_endpoint_auth_methods_supported")
    method = settings.oidc_token_endpoint_auth_method.strip()
    if not method:
        if not secret:
            method = "none"
        elif isinstance(advertised, list) and "client_secret_basic" not in advertised and "client_secret_post" in advertised:
            method = "client_secret_post"
        else:
            method = "client_secret_basic"
    if advertised is not None and (not isinstance(advertised, list) or method not in advertised):
        raise APIError("OIDC_MISCONFIGURED", "身份提供商不支持所选的客户端认证方式", 500)
    if method == "none" and not secret:
        return None
    if method == "client_secret_post" and secret:
        token_form["client_secret"] = secret
        return None
    if method == "client_secret_basic" and secret:
        client_id = token_form.pop("client_id")
        return httpx.BasicAuth(quote_plus(client_id), quote_plus(secret))
    raise APIError("OIDC_MISCONFIGURED", "无效的 OIDC 客户端认证配置", 500)


@router.get("/login")
async def oidc_login(request: Request, next: str = "/", reauthenticate: bool = False):
    if not is_oidc_configured():
        raise APIError("OIDC_DISABLED", "未启用或未完整配置 OIDC 登录", 404)
    if not has_access_policy():
        return _error_redirect("oidc_policy_unconfigured")

    try:
        callback_uri = redirect_uri()
        discovery = await _get_discovery(_normalized_issuer_url())
        _token_endpoint_auth(discovery, {"client_id": settings.oidc_client_id.strip()})
        if not settings.session_secret:
            raise APIError("OIDC_MISCONFIGURED", "未配置 SESSION_SECRET", 500)
    except APIError as exc:
        return _error_redirect("oidc_unavailable" if exc.code == "OIDC_UNAVAILABLE" else "oidc_misconfigured")

    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(48)
    next_path = _safe_next_path(next)
    now = int(time.time())

    cookie = _state_cookie_name(callback_uri)
    pending = _read_pending_states(request.cookies.get(cookie, ""), now)
    pending.append(
        {
            "state": state,
            "nonce": nonce,
            "cv": code_verifier,
            "next": next_path,
            "exp": now + _OIDC_STATE_TTL_SECONDS,
        }
    )

    params = {
        "response_type": "code",
        "client_id": settings.oidc_client_id.strip(),
        "redirect_uri": callback_uri,
        "scope": _normalized_scopes(),
        "state": state,
        "nonce": nonce,
        "code_challenge": _pkce_challenge(code_verifier),
        "code_challenge_method": "S256",
    }
    if reauthenticate:
        params["prompt"] = "login"
    target_url = str(httpx.URL(discovery["authorization_endpoint"]).copy_merge_params(params))

    response = RedirectResponse(target_url, status_code=302)
    _write_pending_states(response, cookie, pending, now)
    return response


@router.get("/callback")
async def oidc_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    iss: str | None = None,
):
    if not is_oidc_configured():
        raise APIError("OIDC_DISABLED", "未启用或未完整配置 OIDC 登录", 404)

    if not state or not _STATE_PATTERN.fullmatch(state):
        return _error_redirect("invalid_state")
    try:
        callback_uri = redirect_uri()
    except APIError:
        return _error_redirect("oidc_misconfigured")
    cookie = _state_cookie_name(callback_uri)
    now = int(time.time())
    pending = _read_pending_states(request.cookies.get(cookie, ""), now)
    state_payload = next((item for item in pending if secrets.compare_digest(item["state"], state)), None)
    if state_payload is None:
        return _error_redirect("invalid_state")
    remaining = [item for item in pending if not secrets.compare_digest(item["state"], state)]
    if error:
        safe_code = "access_denied" if error == "access_denied" else "oidc_error"
        return _error_redirect(safe_code, cookie, remaining)
    if not code:
        return _error_redirect("invalid_state", cookie, remaining)

    try:
        issuer_url = _normalized_issuer_url()
        discovery = await _get_discovery(issuer_url)
    except APIError as exc:
        return _error_redirect("oidc_unavailable" if exc.code == "OIDC_UNAVAILABLE" else "oidc_misconfigured", cookie, remaining)
    if (iss is not None or discovery.get("authorization_response_iss_parameter_supported") is True) and iss != issuer_url:
        return _error_redirect("invalid_state", cookie, remaining)

    token_form = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": callback_uri,
        "client_id": settings.oidc_client_id.strip(),
        "code_verifier": state_payload["cv"],
    }
    try:
        auth = _token_endpoint_auth(discovery, token_form)
    except APIError:
        return _error_redirect("oidc_misconfigured", cookie, remaining)

    try:
        async with _make_http_client() as client:
            token_resp = await client.post(
                str(discovery["token_endpoint"]),
                data=token_form,
                auth=auth,
                headers={"Accept": "application/json"},
            )
    except httpx.HTTPError:
        return _error_redirect("token_exchange_failed", cookie, remaining)

    if token_resp.status_code != 200:
        return _error_redirect("token_exchange_failed", cookie, remaining)

    try:
        token_data = token_resp.json()
    except ValueError:
        return _error_redirect("token_exchange_failed", cookie, remaining)

    id_token = token_data.get("id_token") if isinstance(token_data, dict) else None
    access_token = token_data.get("access_token") if isinstance(token_data, dict) else None
    if not isinstance(id_token, str) or not id_token:
        return _error_redirect("invalid_token", cookie, remaining)

    try:
        claims = await _verify_id_token(
            id_token,
            discovery=discovery,
            expected_nonce=state_payload["nonce"],
        )
    except APIError as exc:
        return _error_redirect("oidc_unavailable" if exc.code == "OIDC_UNAVAILABLE" else "invalid_token", cookie, remaining)

    # Enrich missing email/groups claims from /userinfo when needed for allowlist matching.
    userinfo_endpoint = str(discovery.get("userinfo_endpoint") or "").strip()
    needs_groups = bool(_parse_csv(settings.oidc_allowed_groups)) and not _extract_groups(claims)
    needs_email = bool(_parse_csv(settings.oidc_allowed_emails, lower=True)) and (
        not _email(claims) or claims.get("email_verified") is None
    )
    if (needs_groups or needs_email) and userinfo_endpoint and isinstance(access_token, str) and access_token:
        try:
            userinfo = await _fetch_userinfo(userinfo_endpoint, access_token, str(claims["sub"]))
        except APIError:
            return _error_redirect("invalid_token", cookie, remaining)
        claims = _enrich_claims(claims, userinfo)

    allowed, deny_reason = is_identity_allowed(claims)
    if not allowed:
        return _error_redirect(deny_reason, cookie, remaining)

    session_token, ttl = await run_in_threadpool(
        issue_studio_session, get_store(request), identity=claims,
    )

    next_path = _safe_next_path(state_payload.get("next"))
    response = RedirectResponse(next_path, status_code=303)
    response.set_cookie(
        "studio_session",
        session_token,
        httponly=True,
        secure=cookie.startswith("__Host-"),
        samesite="lax",
        max_age=ttl,
        path="/",
    )
    _write_pending_states(response, cookie, remaining, int(time.time()))
    return response


def _check_backchannel_rate_limit(request: Request) -> None:
    key = request.client.host if request.client else "unknown"
    now_mono = time.monotonic()
    cutoff = now_mono - _BACKCHANNEL_RATE_WINDOW_SECONDS
    with _cache_lock:
        if len(_backchannel_limits) >= _BACKCHANNEL_RATE_MAX_KEYS:
            stale = [k for k, ts_list in _backchannel_limits.items() if not ts_list or ts_list[-1] <= cutoff]
            for k in stale:
                _backchannel_limits.pop(k, None)
            while len(_backchannel_limits) >= _BACKCHANNEL_RATE_MAX_KEYS:
                _backchannel_limits.pop(next(iter(_backchannel_limits)), None)
        recent = [t for t in _backchannel_limits.get(key, []) if t > cutoff]
        if len(recent) >= _BACKCHANNEL_RATE_MAX_REQUESTS:
            _backchannel_limits[key] = recent
            raise APIError("RATE_LIMITED", "请求过于频繁，请稍后重试", 429)
        recent.append(now_mono)
        _backchannel_limits[key] = recent


@router.post("/backchannel-logout")
async def oidc_backchannel_logout(request: Request, logout_token: str = Form(max_length=16384)) -> Response:
    if not is_oidc_configured():
        raise APIError("OIDC_DISABLED", "未启用或未完整配置 OIDC 登录", 404)
    _check_backchannel_rate_limit(request)
    try:
        discovery = await _get_discovery(_normalized_issuer_url())
        claims = await _verify_provider_token(
            logout_token, discovery=discovery, required_claims=["iss", "aud", "iat", "jti", "events"],
        )
        events = claims["events"]
        if (
            "nonce" in claims or not _valid_identifier(claims["jti"]) or claims["iat"] < time.time() - 600
            or not isinstance(events, dict) or not isinstance(events.get(_BACKCHANNEL_EVENT), dict)
            or not ("sub" in claims or "sid" in claims)
            or any(field in claims and not _valid_identifier(claims[field]) for field in ("sub", "sid"))
        ):
            raise APIError("OIDC_INVALID_TOKEN", "OIDC Logout Token 声明无效", 400)
    except APIError as exc:
        if exc.code != "OIDC_INVALID_TOKEN":
            raise
        raise APIError("OIDC_INVALID_TOKEN", "OIDC Logout Token 校验失败", 400) from exc
    await run_in_threadpool(record_oidc_logout, get_store(request), claims)
    return Response(status_code=200)
