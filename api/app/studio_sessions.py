"""Browser sessions shared by the Studio login, restore and API routes."""

import hashlib
import secrets
import time

from sqlalchemy import delete, or_, select
from sqlalchemy.exc import IntegrityError

from .config import settings
from .db import Store, StudioOidcLogoutRow, StudioSessionRow
from .security import hash_request, read_session, sign_session


def password_login_blocked() -> bool:
    return settings.oidc_enabled and settings.oidc_disable_password_login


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
        not payload or not payload.get("uid") or payload.get("aud") is not None
        or payload.get("purpose") not in (None, "studio-session")
    ):
        return None
    return payload


def issue_studio_session(store: Store, *, identity: dict | None = None) -> tuple[str, int]:
    now = int(time.time())
    ttl = settings.studio_session_ttl_seconds
    if identity is not None:
        ttl = min(ttl, settings.oidc_session_max_age_seconds)
    raw = sign_session({
        "uid": "owner", "role": "admin", "purpose": "studio-session",
        "auth": "oidc" if identity is not None else "password", "jti": secrets.token_urlsafe(24),
        "iat": now, "exp": now + ttl,
    })
    row = StudioSessionRow(id=_token_id(raw), expires_at=now + ttl)
    if identity is not None:
        row.oidc_issuer = identity["iss"]
        row.oidc_subject = identity["sub"]
        row.oidc_provider_session = identity.get("sid")
        row.oidc_issued_at = int(identity["iat"])
        row.oidc_policy = _oidc_policy()
    with store.db_lock(), store.Session.begin() as db:
        db.execute(delete(StudioSessionRow).where(StudioSessionRow.expires_at <= now))
        db.add(row)
    return raw, ttl


def read_studio_session(store: Store | None, raw: str) -> dict | None:
    payload = _read_cookie_or_bearer(raw)
    if payload is None or store is None:
        return None
    is_oidc = payload.get("auth") == "oidc"
    if (is_oidc and not settings.oidc_enabled) or (not is_oidc and password_login_blocked()):
        return None
    with store.db_lock(), store.Session() as db:
        row = db.get(StudioSessionRow, _token_id(raw))
        if not payload.get("jti"):
            # Legacy password sessions have no record until explicitly revoked.
            return payload if not is_oidc and row is None else None
        if row is None or row.expires_at <= time.time():
            return None
        if not is_oidc:
            return payload
        if row.oidc_policy != _oidc_policy():
            return None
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
        return None if event else payload


def revoke_studio_session(store: Store, raw: str) -> None:
    payload = _read_cookie_or_bearer(raw)
    if payload is None:
        return
    record_id = _token_id(raw)
    try:
        with store.db_lock(), store.Session.begin() as db:
            if payload.get("jti"):
                db.execute(delete(StudioSessionRow).where(StudioSessionRow.id == record_id))
            elif payload.get("auth") != "oidc" and db.get(StudioSessionRow, record_id) is None:
                db.add(StudioSessionRow(id=record_id, expires_at=int(payload["exp"])))
    except IntegrityError:
        # Another logout already wrote the revocation for this legacy token.
        pass


def record_oidc_logout(store: Store, claims: dict) -> None:
    now = int(time.time())
    record_id = hash_request([claims["iss"], claims["jti"]])
    try:
        with store.db_lock(), store.Session.begin() as db:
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
