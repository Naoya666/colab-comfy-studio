"""Browser sessions shared by the Studio login, restore and API routes."""

import hashlib
import hmac
import secrets
import time
from urllib.parse import urlsplit

from sqlalchemy import delete, or_, select
from sqlalchemy.exc import IntegrityError

from .config import settings
from .db import Store, StudioOidcLogoutRow, StudioSessionRow
from .security import hash_request, read_session, sign_session


def is_https_site() -> bool:
    return urlsplit(settings.site_url.strip()).scheme.lower() == "https"


def password_login_blocked() -> bool:
    return settings.oidc_enabled and settings.oidc_disable_password_login


def _password_digest() -> str:
    if not settings.studio_password:
        return ""
    key = (settings.session_secret or "studio-password-binding").encode("utf-8")
    return hmac.new(key, settings.studio_password.encode("utf-8"), hashlib.sha256).hexdigest()


def _oidc_policy() -> str:
    return hash_request([
        settings.oidc_issuer_url.strip(), settings.oidc_client_id.strip(),
        settings.oidc_allowed_emails, settings.oidc_allowed_subs, settings.oidc_allowed_groups,
        settings.oidc_allow_any_authenticated, settings.oidc_session_max_age_seconds,
    ])


def _token_id(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def _read_cookie_or_bearer(raw: str) -> dict | None:
    payload = read_session(raw)
    if (
        not payload or not payload.get("uid") or not payload.get("jti")
        or payload.get("aud") is not None or payload.get("purpose") != "studio-session"
    ):
        return None
    return payload


def _check_session_record(
    store: Store | None,
    *,
    session_id: str,
    is_oidc: bool,
    pw_digest: str | None = None,
) -> bool:
    if store is None:
        return False
    if is_oidc:
        if not settings.oidc_enabled:
            return False
    else:
        if password_login_blocked() or not settings.studio_password:
            return False
        if not isinstance(pw_digest, str) or not secrets.compare_digest(pw_digest, _password_digest()):
            return False
    with store.db_lock(), store.Session() as db:
        row = db.get(StudioSessionRow, session_id)
        if row is None or row.expires_at <= time.time():
            return False
        if not is_oidc:
            return True
        if row.oidc_policy != _oidc_policy():
            return False
        logout = StudioOidcLogoutRow
        matching_session = or_(
            (logout.provider_session.is_(None)) & (logout.subject == row.oidc_subject),
            (logout.provider_session.is_not(None)) & (logout.provider_session == row.oidc_provider_session),
        )
        if row.oidc_provider_session is None:
            matching_session = logout.subject == row.oidc_subject
        event = db.scalar(select(logout.id).where(
            logout.issuer == row.oidc_issuer, logout.issued_at >= row.oidc_issued_at,
            matching_session,
        ).limit(1))
        return event is None


def issue_studio_session(
    store: Store,
    *,
    identity: dict | None = None,
    reauth_at: int | None = None,
) -> tuple[str, int]:
    now = int(time.time())
    ttl = settings.studio_session_ttl_seconds
    if identity is not None:
        ttl = min(ttl, settings.oidc_session_max_age_seconds)
    auth_ts = int(reauth_at) if reauth_at is not None else now
    claims: dict[str, object] = {
        "uid": "owner", "role": "admin", "purpose": "studio-session",
        "auth": "oidc" if identity is not None else "password", "jti": secrets.token_urlsafe(24),
        "iat": now, "reauth_at": auth_ts, "exp": now + ttl,
    }
    if identity is None:
        claims["pw"] = _password_digest()
    raw = sign_session(claims)
    row = StudioSessionRow(id=_token_id(raw), expires_at=now + ttl)
    if identity is not None:
        row.oidc_issuer = identity["iss"]
        row.oidc_subject = identity["sub"]
        row.oidc_provider_session = identity.get("sid")
        row.oidc_issued_at = int(identity["iat"])
        row.oidc_policy = _oidc_policy()
    with store.db_lock(), store.Session.begin() as db:
        store.begin_immediate(db)
        db.execute(delete(StudioSessionRow).where(StudioSessionRow.expires_at <= now))
        db.add(row)
    return raw, ttl


def read_studio_session(store: Store | None, raw: str) -> dict | None:
    payload = _read_cookie_or_bearer(raw)
    if payload is None or store is None:
        return None
    is_oidc = payload.get("auth") == "oidc"
    if not _check_session_record(
        store,
        session_id=_token_id(raw),
        is_oidc=is_oidc,
        pw_digest=payload.get("pw"),
    ):
        return None
    return payload


def studio_session_ref(store: Store | None, raw: str) -> dict | None:
    payload = read_studio_session(store, raw)
    if payload is None:
        return None
    is_oidc = payload.get("auth") == "oidc"
    return {
        "sid": _token_id(raw),
        "auth": "oidc" if is_oidc else "password",
        "exp": int(payload["exp"]),
        "pw": payload.get("pw"),
    }


def is_studio_session_active(
    store: Store | None,
    *,
    session_id: str,
    auth: str = "password",
    pw_digest: str | None = None,
) -> bool:
    if not session_id:
        return False
    return _check_session_record(
        store,
        session_id=session_id,
        is_oidc=(auth == "oidc"),
        pw_digest=pw_digest,
    )


def revoke_studio_session(store: Store, raw: str) -> None:
    payload = _read_cookie_or_bearer(raw)
    if payload is None:
        return
    with store.db_lock(), store.Session.begin() as db:
        store.begin_immediate(db)
        db.execute(delete(StudioSessionRow).where(StudioSessionRow.id == _token_id(raw)))


def record_oidc_logout(store: Store, claims: dict) -> None:
    now = int(time.time())
    record_id = hash_request([claims["iss"], claims["jti"]])
    try:
        with store.db_lock(), store.Session.begin() as db:
            store.begin_immediate(db)
            db.execute(delete(StudioOidcLogoutRow).where(StudioOidcLogoutRow.expires_at <= now))
            db.add(StudioOidcLogoutRow(
                id=record_id, issuer=claims["iss"], subject=claims.get("sub"),
                provider_session=claims.get("sid"), issued_at=int(claims["iat"]),
                # Events also reject in-flight callbacks issued before the logout.
                expires_at=now + settings.oidc_session_max_age_seconds + 600,
            ))
    except IntegrityError:
        # Authentik may retry a previously delivered event.
        pass


def session_auth_timestamp(payload: dict | None) -> int | None:
    """Return the most recent interactive authentication timestamp for a Studio session."""
    if not isinstance(payload, dict):
        return None
    for field in ("reauth_at", "iat"):
        val = payload.get(field)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def check_recent_reauth(
    payload: dict | None,
    *,
    max_age_seconds: int | None = None,
    now: float | None = None,
) -> tuple[bool, int]:
    """Check whether ``payload`` was authenticated within the recent re-authentication window.

    Returns ``(is_recent, remaining_seconds)``. Rejects missing timestamps, stale sessions,
    and timestamps far in the future.
    """
    limit = int(
        settings.drive_encryption_reauth_max_age_seconds
        if max_age_seconds is None
        else max_age_seconds
    )
    auth_ts = session_auth_timestamp(payload)
    if auth_ts is None:
        return False, 0
    current = time.time() if now is None else float(now)
    age = current - auth_ts
    if age < -30 or age > limit:
        return False, 0
    remaining = max(0, int(limit - max(0.0, age)))
    return True, remaining


def inspect_request_reauth(
    store: Store | None,
    authorization: str,
    *,
    cookie_token: str = "",
    allow_cookie: bool = False,
    max_age_seconds: int | None = None,
    now: float | None = None,
) -> dict:
    """Inspect interactive re-authentication state for status/UI display without raising."""
    limit = int(
        settings.drive_encryption_reauth_max_age_seconds
        if max_age_seconds is None
        else max_age_seconds
    )
    raw = authorization[7:] if authorization.startswith("Bearer ") else ""
    if raw and settings.studio_api_token and secrets.compare_digest(raw, settings.studio_api_token):
        return {
            "recent": False,
            "expires_in_seconds": 0,
            "max_age_seconds": limit,
            "auth_method": "api_token",
        }
    if not raw and allow_cookie:
        raw = cookie_token
    payload = read_studio_session(store, raw) if raw else None
    if not payload:
        return {
            "recent": False,
            "expires_in_seconds": 0,
            "max_age_seconds": limit,
            "auth_method": None,
        }
    recent, remaining = check_recent_reauth(payload, max_age_seconds=limit, now=now)
    return {
        "recent": recent,
        "expires_in_seconds": remaining,
        "max_age_seconds": limit,
        "auth_method": str(payload.get("auth") or "password"),
    }
