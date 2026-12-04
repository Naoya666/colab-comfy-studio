import secrets
import time

from app.db import StudioSessionRow
from app.security import sign_session
from app.studio_sessions import _password_digest, _token_id


def issue_test_studio_session(store, uid, role):
    """Create a stored session for tests exercising owner isolation or non-admin roles."""
    now = int(time.time())
    expires = now + 3600
    token = sign_session({
        "uid": uid, "role": role, "purpose": "studio-session", "auth": "password",
        "jti": secrets.token_urlsafe(24), "pw": _password_digest(), "iat": now, "exp": expires,
    })
    with store.Session.begin() as session:
        session.add(StudioSessionRow(id=_token_id(token), expires_at=expires))
    return token
