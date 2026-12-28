"""Independent personal AI Studio API."""

from __future__ import annotations

import gzip
import io
import logging
import os
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.datastructures import Headers, MutableHeaders

from . import __version__
from .account_routes import router as account_router
from .agent_routes import AGENT_TOOLS
from .agent_routes import router as agent_router
from .asset_routes import assets_router, gallery_router
from .common import APIError, admin, current_user, envelope, get_store, ok, own
from .compute_routes import _require_account
from .compute_routes import router as compute_router
from .config import settings
from .db import Store
from .drive_account_migration_routes import router as drive_account_migration_router
from .drive_encryption_routes import router as drive_encryption_router
from .drive_storage_routes import router as drive_storage_router
from .gpu.compute import GpuConfig, MockColabProvider
from .gpu.google import GoogleAuthStateError, GoogleError
from .gpu.rates import dynamic_rate_map, resolve_rate_info
from .gpu.repository import DEFAULT_HISTORY_LIMIT, InvalidCursorError, Repository
from .gpu.scheduler import Scheduler
from .history_routes import router as history_router
from .imgbed_routes import router as imgbed_router
from .instance_routes import router as instance_router
from .job_history import job_timing_details
from .llm_routes import llm_router
from .llm_routes import settings_router as llm_settings_router
from .llm_runner import reconcile_llm_on_startup
from .model_library_routes import router as model_library_router
from .native_outputs_routes import router as native_outputs_router
from .native_proxy import NativeHostMiddleware
from .native_routes import router as native_router
from .oauth_config_routes import router as oauth_config_router
from .oidc import auth_config_payload
from .oidc import router as oidc_router
from .presenters import public_asset, public_job, public_job_summary, public_overview
from .prompt_library_routes import router as prompt_library_router
from .recovery_routes import router as recovery_router
from .reverse_routes import hf_settings_router as reverse_hf_settings_router
from .reverse_routes import router as reverse_router
from .reverse_stage import sweep_stages
from .storage_routes import router as local_storage_router
from .studio_sessions import (
    is_https_site,
    issue_studio_session,
    password_login_blocked,
    read_studio_session,
    revoke_studio_session,
)
from .telegram_routes import router as telegram_router
from .train_routes import router as train_router


def usage(st, owner):
    from .gpu.ccu import usage_summary

    return usage_summary(Repository(st), owner)


def usage_overview(st, owner):
    from .gpu.ccu import usage_overview as ccu_usage_overview

    return ccu_usage_overview(Repository(st), owner)


@asynccontextmanager
async def lifespan(app):
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("asyncssh").setLevel(logging.WARNING)
    if not getattr(app.state, "store", None):
        app.state.store = Store(settings.database_url)
    from .gpu.instances import InstanceService

    app.state.repo = Repository(app.state.store)
    app.state.instance_service = InstanceService(app.state.repo, config=GpuConfig.from_env())
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    sweep_stages(app.state.store)
    reconcile_llm_on_startup(app.state.store)
    from .gpu.drive_storage_governance import (
        mark_interrupted_drive_governance_on_startup,
        reconcile_drive_governance_on_startup,
    )

    try:
        pending_startup_reconcile = mark_interrupted_drive_governance_on_startup(app.state.store)
    except Exception:
        pending_startup_reconcile = False
        logging.getLogger(__name__).warning("Drive governance startup mark failed", exc_info=True)
    if pending_startup_reconcile:
        def _bg_drive_reconcile(target_store) -> None:
            try:
                reconcile_drive_governance_on_startup(target_store)
            except Exception:
                logging.getLogger(__name__).warning("Drive governance startup reconcile failed", exc_info=True)

        threading.Thread(
            target=_bg_drive_reconcile,
            args=(app.state.store,),
            daemon=True,
            name="drive-governance-startup-reconcile",
        ).start()
    from .gpu import native_relay, native_ssh
    from .port_listeners import PortListenerManager

    app.state.port_listeners = PortListenerManager(app)
    await app.state.port_listeners.start_from_store(app.state.store)
    manager = app.state.native_ssh_tunnels = native_ssh.ColabSshTunnelManager(app.state.repo)
    previous_manager = native_ssh.api_manager
    native_ssh.api_manager = manager
    try:
        async with native_relay.listen(manager) as listening:
            app.state.native_ssh_relay_listening = listening
            yield
    finally:
        if native_ssh.api_manager is manager:
            native_ssh.api_manager = previous_manager
        await manager.shutdown()
        await app.state.port_listeners.shutdown()
        outputs_client = getattr(app.state, "_native_outputs_http_client", None)
        if outputs_client is not None:
            await outputs_client.aclose()
            app.state._native_outputs_http_client = None
        from .prompt_library import close_prompt_index_pool

        close_prompt_index_pool()


app = FastAPI(title="Colab GPU Studio", version=__version__, lifespan=lifespan)
router = APIRouter()
_login_limits: dict[str, list[float]] = {}
_login_limits_lock = threading.Lock()
_MAX_LOGIN_LIMIT_KEYS = 4096


@app.middleware("http")
async def security_context(request, call_next):
    request.state.request_id = str(uuid.uuid4())
    try:
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("Origin")
            if origin and origin.rstrip("/") != settings.site_url.rstrip("/"):
                from urllib.parse import urlsplit

                parsed_origin = urlsplit(origin)
                if (parsed_origin.scheme.lower(), parsed_origin.netloc.lower()) != (
                    request.url.scheme.lower(),
                    request.url.netloc.lower(),
                ):
                    raise APIError("CSRF_ORIGIN", "跨站写入被拒绝", 403)
        raw_cl = request.headers.get("Content-Length")
        if raw_cl is not None:
            try:
                content_length = int(raw_cl.strip())
            except ValueError as exc:
                raise APIError("VALIDATION_ERROR", "无效的 Content-Length 请求头", 400) from exc
            max_body_bytes = settings.max_upload_bytes
            req_path = request.url.path.rstrip("/")
            if req_path == "/api/gpu/native/create/upload-video":
                max_body_bytes = max(max_body_bytes, 128 * 1024 * 1024)
            elif (
                request.method == "PUT"
                and req_path.startswith("/api/gpu/train/datasets/")
                and "/import/zip/" in req_path
                and "/chunks/" in req_path
            ):
                max_body_bytes = int(settings.lora_dataset_upload_chunk_mb) * 1024 * 1024
            if content_length < 0 or content_length > max_body_bytes + 1048576:
                raise APIError("PAYLOAD_TOO_LARGE", "请求超过上传限制", 413)
        response = await call_next(request)
    except APIError as exc:
        response = error_response(request, exc)
    response.headers["X-Request-ID"] = request.state.request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    # A same-origin referrer policy turns cross-origin form POST Origin into
    # "null" in browsers, breaking the signed native-host login handoff.
    # HTML documents may send only their origin cross-site; API responses keep
    # the stricter policy. NativeHostMiddleware still requires exact Origin.
    response.headers["Referrer-Policy"] = (
        "strict-origin-when-cross-origin"
        if response.headers.get("content-type", "").startswith("text/html")
        else "same-origin"
    )
    response.headers["X-Frame-Options"] = "DENY"
    if request.url.path.startswith("/api/") and "cache-control" not in response.headers:
        response.headers["Cache-Control"] = "private, no-store"
    return response


_NON_COMPRESSIBLE_PREFIXES = ("image/", "video/", "audio/")
_NON_COMPRESSIBLE_TYPES = frozenset(
    {
        "application/octet-stream",
        "text/event-stream",
        "application/zip",
        "application/gzip",
        "application/x-sqlite3",
    }
)


def _accepts_gzip(header_value: str) -> bool:
    if not header_value:
        return False
    for part in header_value.split(","):
        token, *params = [seg.strip() for seg in part.split(";")]
        if token.lower() != "gzip":
            continue
        q = 1.0
        for param in params:
            if param.lower().startswith("q="):
                try:
                    q = float(param[2:].strip())
                except ValueError:
                    q = 0.0
        if q > 0.0:
            return True
    return False


def _prepare_gzip_headers(headers: MutableHeaders) -> None:
    headers["Content-Encoding"] = "gzip"
    if "accept-ranges" in headers:
        del headers["accept-ranges"]
    etag = headers.get("etag")
    if etag and not etag.startswith("W/"):
        headers["ETag"] = f"W/{etag}"
    headers.add_vary_header("Accept-Encoding")


class SelectiveGZipMiddleware:
    """Compress JSON/text/JS/CSS responses >= minimum_size while leaving media/range streams untouched."""

    def __init__(self, app, *, minimum_size: int = 1024, compresslevel: int = 5):
        self.app = app
        self.minimum_size = minimum_size
        self.compresslevel = compresslevel

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = str(scope.get("method", "GET")).upper()
        accepts_gzip = method != "HEAD" and _accepts_gzip(Headers(scope=scope).get("accept-encoding", ""))

        initial_message = None
        passthrough = False
        gzip_buffer: io.BytesIO | None = None
        gzip_file: gzip.GzipFile | None = None

        async def send_wrapper(message):
            nonlocal initial_message, passthrough, gzip_buffer, gzip_file
            msg_type = message["type"]
            if msg_type == "http.response.start":
                status = message.get("status", 200)
                headers = Headers(raw=message.get("headers", []))
                ctype = headers.get("content-type", "").split(";", 1)[0].strip().lower()
                compressible = not (
                    status < 200
                    or status in {204, 206, 304}
                    or "content-encoding" in headers
                    or ctype.startswith(_NON_COMPRESSIBLE_PREFIXES)
                    or ctype in _NON_COMPRESSIBLE_TYPES
                )
                if not compressible or not accepts_gzip:
                    if compressible:
                        MutableHeaders(raw=message["headers"]).add_vary_header("Accept-Encoding")
                    passthrough = True
                    await send(message)
                    return
                initial_message = message
                return
            if msg_type == "http.response.body":
                if passthrough or initial_message is None:
                    await send(message)
                    return
                body = message.get("body", b"")
                more_body = message.get("more_body", False)
                if gzip_file is None and not more_body:
                    # Single-chunk response (JSONResponse, small text, FileResponse single body):
                    if len(body) < self.minimum_size:
                        passthrough = True
                        MutableHeaders(raw=initial_message["headers"]).add_vary_header("Accept-Encoding")
                        await send(initial_message)
                        await send(message)
                        return
                    compressed = gzip.compress(body, compresslevel=self.compresslevel)
                    headers = MutableHeaders(raw=initial_message["headers"])
                    _prepare_gzip_headers(headers)
                    headers["Content-Length"] = str(len(compressed))
                    await send(initial_message)
                    await send({"type": "http.response.body", "body": compressed, "more_body": False})
                    return
                if gzip_file is None:
                    gzip_buffer = io.BytesIO()
                    gzip_file = gzip.GzipFile(mode="wb", fileobj=gzip_buffer, compresslevel=self.compresslevel)
                    headers = MutableHeaders(raw=initial_message["headers"])
                    _prepare_gzip_headers(headers)
                    if "content-length" in headers:
                        del headers["content-length"]
                    await send(initial_message)
                if body:
                    gzip_file.write(body)
                    if more_body:
                        gzip_file.flush()
                if not more_body:
                    gzip_file.close()
                chunk = gzip_buffer.getvalue()
                gzip_buffer.seek(0)
                gzip_buffer.truncate()
                await send({"type": "http.response.body", "body": chunk, "more_body": more_body})
                return
            await send(message)

        await self.app(scope, receive, send_wrapper)


class ImmutableStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if response.status_code in {200, 304}:
            response.headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
        return response


def error_response(request, exc):
    error = {"code": exc.code, "message": exc.message, "retryable": exc.retryable}
    if getattr(exc, "detail", None) is not None:
        error["detail"] = exc.detail
    result = envelope(error=error, request_id=getattr(request.state, "request_id", None))
    result.update(code=exc.code, message=exc.message)
    return JSONResponse(result, status_code=exc.status)


@app.exception_handler(APIError)
async def api_error(request, exc):
    return error_response(request, exc)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    # Do not return rejected input values (they may contain secrets).
    return error_response(
        request, APIError("VALIDATION_ERROR", "请求格式错误，请检查参数类型与必填字段", 422)
    )


@app.exception_handler(ValueError)
async def value_error(request, exc):
    return error_response(request, APIError("VALIDATION_ERROR", str(exc)[:300], 422))


@app.exception_handler(KeyError)
async def key_error(request, exc):
    return error_response(request, APIError("NOT_FOUND", "资源不存在", 404))


@app.exception_handler(Exception)
async def internal_error(request, exc):
    return error_response(request, APIError("INTERNAL_ERROR", "后台操作失败，请查看已脱敏的任务事件", 500))


@app.get("/api/health")
def health(st=Depends(get_store)):
    from sqlalchemy import text

    with st.engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return {"status": "ok", "version": __version__, "application": "colab-gpu-studio", "independent": True}


class Login(BaseModel):
    password: str = Field(min_length=1, max_length=1024)


@app.get("/api/auth/config")
def auth_config():
    return auth_config_payload()


@app.post("/api/auth/session")
def restore_session(request: Request):
    if request.headers.get("Sec-Fetch-Site", "").strip().lower() == "cross-site":
        raise APIError("CSRF_ORIGIN", "跨站会话恢复被拒绝", 403)
    raw = request.cookies.get("studio_session", "")
    payload = read_studio_session(get_store(request), raw) if raw else None
    if not payload:
        raise APIError("UNAUTHENTICATED", "当前会话无效或已过期", 401)
    expires_in = max(1, int(payload["exp"] - time.time()))
    return JSONResponse({"access_token": raw, "token_type": "bearer", "expires_in": expires_in})


@app.post("/api/auth/login")
def login(body: Login, request: Request):
    if password_login_blocked():
        raise APIError("PASSWORD_LOGIN_DISABLED", "已禁用密码登录，请使用单点登录", 403)
    key = request.client.host if request.client else "unknown"
    now_mono = time.monotonic()
    cutoff = now_mono - 60
    with _login_limits_lock:
        if len(_login_limits) >= _MAX_LOGIN_LIMIT_KEYS:
            stale_keys = [k for k, ts_list in _login_limits.items() if not ts_list or ts_list[-1] <= cutoff]
            for stale in stale_keys:
                _login_limits.pop(stale, None)
            while len(_login_limits) >= _MAX_LOGIN_LIMIT_KEYS:
                _login_limits.pop(next(iter(_login_limits)), None)
        previous = [t for t in _login_limits.get(key, []) if t > cutoff]
        if len(previous) >= 10:
            _login_limits[key] = previous
            raise APIError("RATE_LIMITED", "登录尝试过于频繁，请稍后重试", 429)
        previous.append(now_mono)
        _login_limits[key] = previous
    if not settings.studio_password or not secrets.compare_digest(body.password, settings.studio_password):
        raise APIError("INVALID_CREDENTIALS", "密码不正确或尚未初始化", 401)
    token, ttl = issue_studio_session(get_store(request))
    response = JSONResponse({"access_token": token, "token_type": "bearer", "expires_in": ttl})
    response.set_cookie(
        "studio_session",
        token,
        httponly=True,
        secure=is_https_site(),
        samesite="lax",
        max_age=ttl,
        path="/",
    )
    return response


@app.post("/api/auth/reauth")
def reauth(body: Login, request: Request, user=Depends(current_user)):
    admin(user)
    if user.get("api_client"):
        raise APIError("REAUTH_REQUIRED", "静态 API Token 不支持交互式密码重认证", 403)
    if password_login_blocked():
        raise APIError("PASSWORD_LOGIN_DISABLED", "已禁用密码登录，请通过单点登录重新认证", 403)
    key = request.client.host if request.client else "unknown"
    now_mono = time.monotonic()
    cutoff = now_mono - 60
    with _login_limits_lock:
        if len(_login_limits) >= _MAX_LOGIN_LIMIT_KEYS:
            stale_keys = [k for k, ts_list in _login_limits.items() if not ts_list or ts_list[-1] <= cutoff]
            for stale in stale_keys:
                _login_limits.pop(stale, None)
            while len(_login_limits) >= _MAX_LOGIN_LIMIT_KEYS:
                _login_limits.pop(next(iter(_login_limits)), None)
        previous = [t for t in _login_limits.get(key, []) if t > cutoff]
        if len(previous) >= 10:
            _login_limits[key] = previous
            raise APIError("RATE_LIMITED", "重认证尝试过于频繁，请稍后重试", 429)
        previous.append(now_mono)
        _login_limits[key] = previous
    if not settings.studio_password or not secrets.compare_digest(body.password, settings.studio_password):
        raise APIError("INVALID_CREDENTIALS", "密码不正确，重认证失败", 401)
    token, ttl = issue_studio_session(get_store(request))
    response = JSONResponse(
        {
            "access_token": token,
            "token_type": "bearer",
            "expires_in": ttl,
            "reauth_expires_in": settings.drive_encryption_reauth_max_age_seconds,
        },
        headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
    )
    response.set_cookie(
        "studio_session",
        token,
        httponly=True,
        secure=is_https_site(),
        samesite="lax",
        max_age=ttl,
        path="/",
    )
    return response


@app.post("/api/auth/logout")
def logout(request: Request):
    cookie = request.cookies.get("studio_session", "")
    authorization = request.headers.get("Authorization", "")
    bearer = authorization.removeprefix("Bearer ") if authorization.startswith("Bearer ") else ""
    for raw in {cookie, bearer} - {""}:
        revoke_studio_session(get_store(request), raw)
    response = JSONResponse({"logged_out": True})
    response.delete_cookie(
        "studio_session",
        path="/",
        httponly=True,
        secure=is_https_site(),
        samesite="lax",
    )
    return response


@app.get("/api/me")
def me(user=Depends(current_user)):
    return user


_TERMINAL_JOB_STATES = {
    "completed",
    "succeeded",
    "failed",
    "failed_final",
    "cancelled",
    "cancelled_local",
    "blocked",
}
_FAILED_JOB_STATES = {"failed", "failed_final", "cancelled", "cancelled_local", "blocked"}


@router.get("/overview")
def gpu_overview(
    request: Request,
    recent_limit: int = DEFAULT_HISTORY_LIMIT,
    user=Depends(current_user),
    st=Depends(get_store),
):
    if recent_limit < 1 or recent_limit > DEFAULT_HISTORY_LIMIT:
        raise APIError("INVALID_PARAMETER", f"recent_limit 必须在 1 到 {DEFAULT_HISTORY_LIMIT} 之间", 400)
    data = Repository(st).get_overview_summary(user["id"], recent_limit=recent_limit)
    return ok(public_overview(data), request)


@router.get("/overview/usage")
def gpu_overview_usage(
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    return ok(usage_overview(st, user["id"]), request)


@router.get("/history/jobs")
def history_jobs(
    request: Request,
    limit: int = DEFAULT_HISTORY_LIMIT,
    cursor: str | None = None,
    state: str | None = None,
    active_only: bool = False,
    system: str = "all",
    include_cleared: bool = False,
    user=Depends(current_user),
    st=Depends(get_store),
):
    try:
        page = Repository(st).list_history_jobs_page(
            user["id"],
            limit=limit,
            cursor=cursor,
            state=state,
            active_only=active_only,
            system=system,
            include_cleared=include_cleared,
        )
    except InvalidCursorError as exc:
        raise APIError("INVALID_CURSOR", str(exc), 400) from exc
    return ok(
        {
            "items": [public_job_summary(item) for item in page["items"]],
            "next_cursor": page["next_cursor"],
        },
        request,
    )


@router.get("/jobs")
def jobs(
    request: Request,
    include_cleared: bool = False,
    user=Depends(current_user),
    st=Depends(get_store),
):
    rows = Repository(st).list("jobs", user["id"])
    if not include_cleared:
        rows = [
            j
            for j in rows
            if j.get("history_cleared_at") is None or str(j.get("state") or "").lower() not in _TERMINAL_JOB_STATES
        ]
    return ok([public_job(j) for j in rows], request)


@router.post("/jobs/history/clear")
def clear_job_history(
    request: Request,
    body: dict | None = None,
    user=Depends(current_user),
    st=Depends(get_store),
):
    payload = body if isinstance(body, dict) else {}
    scope = str(payload.get("scope") or "all_terminal")
    if scope not in {"all_terminal", "failed_cancelled", "mock"}:
        raise APIError("VALIDATION_ERROR", "无效的任务清理范围")
    raw_ids = payload.get("job_ids")
    target_ids: set[str] | None = None
    if raw_ids is not None:
        if not isinstance(raw_ids, list) or len(raw_ids) > 500 or any(not isinstance(item, str) for item in raw_ids):
            raise APIError("VALIDATION_ERROR", "job_ids 格式无效")
        target_ids = set(raw_ids)
    include_system = bool(payload.get("include_system"))
    repo = Repository(st)
    rows = repo.list_by_states("jobs", _TERMINAL_JOB_STATES, user["id"])
    now = time.time()
    cleared = 0
    failed_ids: list[str] = []
    for row in rows:
        state = str(row.get("state") or "").lower()
        if state not in _TERMINAL_JOB_STATES or row.get("history_cleared_at") is not None:
            continue
        if target_ids is not None:
            if row["id"] not in target_ids:
                continue
        else:
            if not include_system:
                snap = row.get("snapshot") or {}
                wf_key = str(row.get("workflow_key") or "")
                if snap.get("native_comfy") is True or snap.get("system_smoke") is True or wf_key.startswith("system/"):
                    continue
            if scope == "failed_cancelled" and state not in _FAILED_JOB_STATES:
                continue
            if scope == "mock" and row.get("provider") != "mock":
                continue
        patch: dict[str, object] = {"history_cleared_at": now}
        if row.get("job_kind") == "image_reverse":
            from .reverse_stage import delete_job_thumbnail

            try:
                delete_job_thumbnail(user["id"], row["id"])
            except OSError as exc:
                if target_ids is not None and len(target_ids) == 1:
                    raise APIError("REVERSE_THUMB_DELETE_FAILED", "删除反推缩略图失败，请稍后重试", 500) from exc
                failed_ids.append(row["id"])
                continue
            if isinstance(row.get("reverse_request"), dict):
                req_data = dict(row["reverse_request"])
                if isinstance(req_data.get("source_summary"), dict):
                    req_data["source_summary"] = {**req_data["source_summary"], "has_thumbnail": False}
                    patch["reverse_request"] = req_data
        repo.update("jobs", row["id"], patch, user["id"])
        cleared += 1
    result_body: dict[str, object] = {"cleared": cleared}
    if failed_ids:
        result_body["failed_ids"] = failed_ids
        result_body["failed_count"] = len(failed_ids)
    return ok(result_body, request)


@router.get("/jobs/{job_id}")
def get_job(job_id: str, request: Request, user=Depends(current_user), st=Depends(get_store)):
    repo = Repository(st)
    job = own(repo, "jobs", job_id, user)
    result = public_job(job)
    result["events"] = repo.list_events_for_job(user["id"], job_id, asc=True)
    result["logs"] = result["events"]
    now = time.time()
    timing_details = job_timing_details(job, result["events"], now=now)
    result["timing_details"] = timing_details
    result["timings"] = {
        name: value["seconds"]
        for name, value in timing_details.items()
        if value.get("status") == "completed" and value.get("seconds") is not None
    }
    allowed = {"id", "state", "attempt", "started_at", "finished_at", "error_code"}
    result["attempts"] = sorted(
        [{k: v for k, v in row.items() if k in allowed} for row in repo.list_executions_for_job(user["id"], job_id)],
        key=lambda row: row.get("attempt", 0),
    )
    return ok(result, request)


@router.get("/jobs/{job_id}/events")
def job_events(job_id: str, request: Request, user=Depends(current_user), st=Depends(get_store)):
    repo = Repository(st)
    own(repo, "jobs", job_id, user)
    return ok(repo.list_events_for_job(user["id"], job_id, asc=True), request)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request, user=Depends(current_user), st=Depends(get_store)):
    own(Repository(st), "jobs", job_id, user)
    return ok(public_job(Scheduler(st).cancel(user["id"], job_id)), request)


@router.get('/jobs/{job_id}/attempts')
def job_attempts(job_id: str, request: Request, user=Depends(current_user), st=Depends(get_store)):
    repo = Repository(st)
    own(repo, "jobs", job_id, user)
    allowed = {"id", "job_id", "state", "attempt", "started_at", "finished_at", "error_code", "created_at"}
    rows = [{k: v for k, v in row.items() if k in allowed} for row in repo.list_executions_for_job(user["id"], job_id)]
    return ok(sorted(rows, key=lambda row: row.get("attempt", 0)), request)


@router.get("/jobs/{job_id}/outputs")
def outputs(job_id: str, request: Request, user=Depends(current_user), st=Depends(get_store)):
    job = own(Repository(st), "jobs", job_id, user)
    output_ids = job.get("output_asset_ids", [])
    asset_map = st.get_many("assets", output_ids, user["id"]) if hasattr(st, "get_many") else {}
    rows = [asset_map[aid] if aid in asset_map else own(st, "assets", aid, user) for aid in output_ids]
    return ok([public_asset(a) for a in rows], request)


@router.get("/usage")
def get_usage(request: Request, user=Depends(current_user), st=Depends(get_store)):
    return ok(usage(st, user["id"]), request)


@router.get("/settings")
def get_settings(request: Request, user=Depends(current_user), st=Depends(get_store)):
    from .gpu.google import GoogleService

    cfg = GpuConfig.from_env()
    return ok(
        {
            "offline_mode": os.getenv("STUDIO_OFFLINE_TEST") == "1",
            "provider_default": "mock",
            "real_enabled": cfg.real_enabled,
            "google": GoogleService(Repository(st), user["id"]).status(),
            "budget": usage(st, user["id"]),
            "storage": os.getenv("GPU_STORAGE", "local"),
            "independent": True,
        },
        request,
    )


@router.get("/compute/specs")
def compute_specs(
    request: Request,
    provider: str = "mock",
    account_id: str | None = None,
    user=Depends(current_user),
    st=Depends(get_store),
):
    if provider == "mock":
        return ok(MockColabProvider().list_specs(), request)
    if provider != "colab":
        raise APIError("PROVIDER_INVALID", "不支持该 Provider")
    if os.getenv("STUDIO_OFFLINE_TEST") == "1":
        raise APIError("OFFLINE_MODE", "站点处于离线测试模式，不能连接 Colab。可改查模拟 GPU。", status=409)
    if not GpuConfig.from_env().real_enabled:
        raise APIError("REAL_GPU_DISABLED", "真实 GPU 未启用，不能连接 Colab。可改查模拟 GPU。", status=409)
    repo = Repository(st)
    _require_account(repo, user["id"], account_id, require_allocation=False)
    from .gpu.colab import GoogleColabProvider
    from .gpu.specs import record_discovered_gpu_specs

    try:
        specs = GoogleColabProvider(repo, user["id"], account_id=account_id or None).list_specs()
        dyn_rates = dynamic_rate_map(repo, user["id"])
        for spec in specs:
            info = resolve_rate_info(spec, dynamic_rates=dyn_rates)
            spec["reference_rate_hourly"] = info["hourly_rate"]
            spec["rate_source"] = info["rate_source"]
            spec["static_reference_rate_hourly"] = info["static_reference_rate_hourly"]
            spec["rate_sample_count"] = info["sample_count"]
            spec["rate_stale_window"] = info["stale_window"]
            spec["rate_latest_local_date"] = info["latest_local_date"]
            spec["rate_window_days"] = info["window_days"]
        try:
            record_discovered_gpu_specs(st, user["id"], specs)
        except Exception:
            pass
        return ok(specs, request)
    except APIError:
        raise
    except Exception as exc:
        raise APIError("COLAB_CHECK_FAILED", f"检查 Colab GPU 失败：{str(exc)[:160]}", status=502, retryable=True) from exc


@router.get("/compute/subscription")
def subscription(
    request: Request,
    account_id: str | None = None,
    user=Depends(current_user),
    st=Depends(get_store),
):
    from .gpu.colab import GoogleColabProvider

    repo = Repository(st)
    _require_account(repo, user["id"], account_id, require_allocation=False)
    return ok(GoogleColabProvider(repo, user["id"], account_id=account_id or None).subscription(), request)


@router.post("/admin/compute/stop")
def emergency_stop(request: Request, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    return ok(Scheduler(st).stop(user["id"]), request)


@router.post("/auth/google/start")
def google_start(body: dict, request: Request, user=Depends(current_user), st=Depends(get_store)):
    from .gpu.google import GoogleService

    purpose = (body or {}).get("purpose") if isinstance(body, dict) else None
    if purpose == "colab":
        raise APIError(
            "COLAB_WEB_OAUTH_PURPOSE_MOVED",
            "历史 Web OAuth 不再支持写入 colab 主槽位；请使用 Colab CLI 授权或 purpose='colab_rest'",
            422,
        )
    result = GoogleService(Repository(st), user["id"]).start(purpose)
    return ok({"authorization_url": result["authorization_url"]}, request)


@router.get("/auth/google/callback")
def google_callback(code: str, state: str, st=Depends(get_store)):
    from .gpu.google import GoogleService

    GoogleService(Repository(st), None).callback(code, state)
    return RedirectResponse("/?google=connected", status_code=303)


@router.post("/auth/google/disconnect")
def google_disconnect(body: dict, request: Request, user=Depends(current_user), st=Depends(get_store)):
    from .gpu.google import GoogleService

    payload = body if isinstance(body, dict) else {}
    if "revoke_remote" in payload and not isinstance(payload["revoke_remote"], bool):
        raise APIError("VALIDATION_ERROR", "revoke_remote必须为布尔值", 422)
    return ok(
        GoogleService(Repository(st), user["id"]).disconnect(
            payload.get("purpose"),
            revoke_remote=payload.get("revoke_remote", None),
            confirm_project_scope_revoke=payload.get("confirm_project_scope_revoke", False),
        ),
        request,
    )


app.include_router(account_router)
app.include_router(oidc_router)
app.include_router(instance_router)
app.include_router(recovery_router)
app.include_router(native_outputs_router)
app.include_router(native_router)
app.add_middleware(SelectiveGZipMiddleware, minimum_size=1024)
app.add_middleware(NativeHostMiddleware, studio_app=app)
app.include_router(history_router)
app.include_router(compute_router)
app.include_router(reverse_router)
app.include_router(reverse_hf_settings_router)
app.include_router(oauth_config_router)
app.include_router(model_library_router)
app.include_router(drive_account_migration_router)
app.include_router(drive_encryption_router)
app.include_router(drive_storage_router)
app.include_router(local_storage_router)
app.include_router(telegram_router)
app.include_router(imgbed_router)
app.include_router(assets_router)
app.include_router(prompt_library_router)
app.include_router(llm_settings_router)
app.include_router(llm_router)
app.include_router(train_router)


@app.exception_handler(GoogleAuthStateError)
async def google_auth_state_error(request, exc):
    from .gpu.account_health import account_error

    code = "OAUTH_CLIENT_MISCONFIGURED" if exc.auth_state == "client_misconfigured" else (
        "DRIVE_ACCOUNT_REAUTH_REQUIRED"
        if exc.purpose == "drive"
        else "ACCOUNT_COLAB_REST_REAUTH_REQUIRED"
        if exc.purpose == "colab_rest"
        else "ACCOUNT_COLAB_REAUTH_REQUIRED"
    )
    return error_response(request, account_error(code))


@app.exception_handler(GoogleError)
async def google_error(request, exc):
    code = getattr(exc, "error_code", None) or "GOOGLE_REQUEST_FAILED"
    status = getattr(exc, "status_code", None) or 422
    detail = getattr(exc, "detail", None)
    return error_response(request, APIError(code, str(exc)[:250], status, detail=detail))


router.include_router(gallery_router)
router.include_router(agent_router)
app.include_router(router, prefix="/api/gpu")
# Canonical task-book endpoints are available too; provider switches keep /api/jobs unchanged.
app.include_router(router, prefix="/api", include_in_schema=False)

# Same-origin production PWA. The API always registers before the SPA fallback.

_static_root = Path(__file__).resolve().parents[2] / "web" / "dist"
if not _static_root.exists():
    _static_root = Path(__file__).resolve().parents[3] / "web" / "dist"
if _static_root.exists():
    if (_static_root / "assets").exists():
        app.mount("/assets", ImmutableStaticFiles(directory=_static_root / "assets"), name="web-assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise APIError("NOT_FOUND", "接口不存在", 404)
        target = (_static_root / path).resolve()
        if path and target.is_relative_to(_static_root.resolve()) and target.is_file():
            if target.suffix == ".webmanifest":
                return FileResponse(target, media_type="application/manifest+json")
            return FileResponse(target)
        return FileResponse(_static_root / "index.html", headers={"Cache-Control": "no-cache"})

__all__ = ["AGENT_TOOLS", "app", "security_context"]
