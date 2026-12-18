"""Shared authenticated API primitives; no import of the application composition root."""

import secrets
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse

from .config import settings
from .errors import APIError
from .studio_sessions import inspect_request_reauth, read_studio_session


def envelope(data=None, error=None, request_id=None):
    return {"data": data, "error": error, "request_id": request_id or str(uuid.uuid4())}


def ok(data, request=None, status=200):
    return JSONResponse(
        envelope(data, request_id=getattr(getattr(request, "state", None), "request_id", None)),
        status_code=status,
    )


def get_store(request: Request):
    return request.app.state.store


def current_user(request: Request):
    authorization = request.headers.get("Authorization", "")
    raw = authorization[7:] if authorization.startswith("Bearer ") else ""
    if raw and settings.studio_api_token and secrets.compare_digest(raw, settings.studio_api_token):
        return {"id": "owner", "role": "admin", "api_client": True}
    if not raw and request.method in {"GET", "HEAD"}:
        raw = request.cookies.get("studio_session", "")
    payload = read_studio_session(getattr(request.app.state, "store", None), raw) if raw else None
    if not payload:
        raise APIError("UNAUTHENTICATED", "请先登录独立 GPU 工作台", 401)
    return {"id": payload["uid"], "role": payload.get("role", "user")}


def own(st, kind, record_id, user):
    value = st.get(kind, record_id, user["id"])
    if not value:
        raise APIError("NOT_FOUND", "资源不存在或不属于当前用户", 404)
    return value


def admin(user):
    if user.get("role") != "admin":
        raise APIError("FORBIDDEN", "此操作需要管理员确认", 403)


def require_recent_reauth(request: Request, user: dict | None = None) -> dict:
    """Enforce recent interactive re-authentication for high-sensitivity key/rollback operations.

    Rejects static ``STUDIO_API_TOKEN`` clients, cookie-only write requests, and stale sessions
    outside ``settings.drive_encryption_reauth_max_age_seconds``.
    """
    resolved_user = user if user is not None else current_user(request)
    admin(resolved_user)
    if resolved_user.get("api_client"):
        raise APIError(
            "REAUTH_REQUIRED",
            "此高敏感操作需要本人近期交互式重新认证，不支持静态 API Token",
            403,
            detail={"reauth_required": True, "auth_method": "api_token"},
        )
    info = inspect_request_reauth(
        getattr(request.app.state, "store", None),
        request.headers.get("Authorization", ""),
        allow_cookie=False,
    )
    if not info["recent"]:
        raise APIError(
            "REAUTH_REQUIRED",
            "为保护主密钥与加密配置，请先完成近期重新认证后再执行此操作",
            403,
            detail={
                "reauth_required": True,
                "max_age_seconds": info["max_age_seconds"],
                "auth_method": info["auth_method"],
            },
        )
    return info
