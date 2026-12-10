"""Authenticated reverse proxy for Native Fizgig WebUI (127.0.0.1:8081 over Native SSH only).

Implements the PoC-4 frozen passwordless gateway protocol:
- Studio user authentication + strict owner_id verification
- One-time signed handoff JTI replay protection (`POST /_studio/fizgig-session`)
- Rewrites `Host: 127.0.0.1:8081` & injects `Cookie: fizgig_session=HMAC-SHA256(web_session_key, FIZGIG_PASSWORD)`
- Strips client Cookie & upstream Set-Cookie so the browser never sees Fizgig password or upstream cookie
- Zero frontend HTML rewriting; streams HTTP, SSE (`/api/log`), Byte-Range, and large uploads
- Throttled 30s `last_proxy_activity_at` heartbeat update on allowed requests
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import http.cookiejar
import logging
import secrets
import time
from urllib.parse import parse_qs, urlsplit

import httpx
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, RedirectResponse, StreamingResponse

from .api_access import match_gateway_route
from .common import APIError
from .config import settings
from .db import utc_isoformat, utcnow
from .gpu.native_connection import NativeSshSessionRef
from .gpu.train_repository import ACTIVE_FIZGIG_SESSION_STATES, TrainRepository
from .native_proxy import _is_allowed_handoff_origin, clean_headers
from .security import decrypt_secret, read_session, sign_session

_log = logging.getLogger("studio.fizgig.proxy")
_ACTIVITY_THROTTLE_SECONDS = 30.0


class _NoStoreCookieJar(http.cookiejar.CookieJar):
    def extract_cookies(self, response, request):
        return None


def compute_fizgig_session_cookie(web_session_key: str, fizgig_password: str) -> str:
    """Compute PoC-4 frozen Fizgig session cookie value: HMAC-SHA256(web_session_key, FIZGIG_PASSWORD)."""
    return hmac.new(
        str(web_session_key).encode("utf-8"),
        str(fizgig_password).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def fizgig_public_url() -> str:
    raw = (settings.lora_fizgig_public_url or "").strip().rstrip("/")
    if raw:
        return raw
    port = int(settings.lora_fizgig_listen_port or 0)
    if port > 0:
        parsed_site = urlsplit(settings.site_url or "http://127.0.0.1:8788")
        host = parsed_site.hostname or "127.0.0.1"
        scheme = parsed_site.scheme if parsed_site.scheme in {"http", "https"} else "http"
        return f"{scheme}://{host}:{port}"
    return ""


def _parse_bearer(auth_header: str) -> tuple[bool, str]:
    raw = (auth_header or "").strip()
    if not raw:
        return False, ""
    scheme, sep, token = raw.partition(" ")
    if sep and scheme.lower() == "bearer":
        return True, token.strip()
    return False, ""


def fizgig_identity(headers, cookies, *, public_url: str, store=None) -> tuple[str | None, str | None]:
    """Return ``(owner_id, bound_session_id)`` from signed ``studio_fizgig`` cookie or admin Bearer token."""
    is_bearer, bearer_token = _parse_bearer(headers.get("authorization", ""))
    if is_bearer and bearer_token and settings.studio_api_token and secrets.compare_digest(bearer_token, settings.studio_api_token):
        return "owner", None
    if headers.get("authorization", "").strip():
        return None, None
    value = read_session(cookies.get("studio_fizgig", ""))
    if not value or value.get("purpose") != "fizgig-session":
        return None, None
    if public_url and str(value.get("aud") or "").rstrip("/") != public_url.rstrip("/"):
        return None, None
    ss_id = value.get("ss_id")
    if ss_id and store is not None:
        from .studio_sessions import is_studio_session_active

        if not is_studio_session_active(
            store,
            session_id=str(ss_id),
            auth=str(value.get("ss_auth") or "password"),
            pw_digest=value.get("ss_pw"),
        ):
            return None, None
    uid = value.get("uid")
    sid = value.get("sid")
    return (str(uid) if uid else None), (str(sid) if sid else None)


def check_fizgig_origin(headers, *, public_url: str) -> None:
    origin = headers.get("origin")
    resolved = public_url.rstrip("/")
    if origin:
        if resolved and origin.rstrip("/") != resolved:
            raise APIError("CSRF_ORIGIN", "跨站请求被拒绝", 403)
        return
    sec_fetch_site = (headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site in {"cross-site", "same-site"}:
        raise APIError("CSRF_ORIGIN", "跨站请求被拒绝", 403)


class FizgigGateway:
    def __init__(self, studio_app):
        self.studio_app = studio_app
        self._http_client: httpx.AsyncClient | None = None
        self._used_handoff_jtis: dict[str, float] = {}
        self._last_activity_flush: dict[str, float] = {}

    def http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(None, connect=15.0),
                follow_redirects=False,
                trust_env=False,
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
                cookies=_NoStoreCookieJar(),
            )
        return self._http_client

    async def close(self) -> None:
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    def _maybe_touch_activity(self, store, owner_id: str, session_id: str, instance_id: str | None) -> None:
        now_mono = time.monotonic()
        last = self._last_activity_flush.get(session_id, 0.0)
        if now_mono - last < _ACTIVITY_THROTTLE_SECONDS:
            return
        self._last_activity_flush[session_id] = now_mono
        now_iso = utc_isoformat(utcnow())
        try:
            TrainRepository(store).update_fizgig_session(
                owner_id,
                session_id,
                {"last_proxy_activity_at": now_iso},
            )
            if instance_id:
                repo = getattr(self.studio_app.state, "repo", None)
                if repo is not None:
                    repo.update(
                        "instances",
                        instance_id,
                        {"last_proxy_activity_at": now_iso, "last_seen_at": time.time()},
                        owner_id,
                    )
        except Exception:
            pass

    async def _resolve_upstream(self, repo, session: dict) -> tuple[str, int, object | None]:
        """Resolve loopback upstream origin via Native SSH tunnel (or test override)."""
        override = getattr(self.studio_app.state, "_fizgig_upstream_override", None)
        if isinstance(override, str) and override.strip():
            parsed = urlsplit(override.strip())
            return override.strip().rstrip("/"), int(parsed.port or 8081), None

        lease_id = session.get("lease_id")
        if not lease_id:
            raise APIError("FIZGIG_NOT_READY", "原生 Fizgig 会话尚未建立租约", 503)
        lease = await asyncio.to_thread(repo.get, "leases", lease_id, session["owner_id"])
        if not lease:
            raise APIError("FIZGIG_NOT_READY", "原生 Fizgig 租约已失效", 503)
        ref = NativeSshSessionRef.from_lease(lease)
        manager = getattr(self.studio_app.state, "native_ssh_tunnels", None)
        if ref is None or manager is None:
            raise APIError("NATIVE_SSH_UNAVAILABLE", "原生 Fizgig 仅支持 Native SSH 隧道，当前服务不可用", 503)
        try:
            result, entry = await manager.ensure_tunnel(ref, wait_timeout=15.0)
        except TypeError:
            result, entry = await manager.ensure_tunnel(ref)
        if entry is None:
            raise APIError(
                result.error_code or "NATIVE_SSH_PENDING",
                result.error_message or "原生 Fizgig SSH 隧道正在建立中",
                409 if result.http_status == 409 else 503,
                result.status != "terminal_error",
            )
        return f"http://127.0.0.1:{entry.local_port}", int(session.get("remote_port") or 8081), entry

    async def handle(self, scope, receive, send, *, entry: str) -> None:
        if scope["type"] != "http":
            return
        headers = httpx.Headers(scope["headers"])
        request = Request(scope, receive)
        try:
            if not settings.lora_training_enabled:
                raise APIError("LORA_TRAINING_DISABLED", "服务端已关闭炼丹工作台", 403)
            if not settings.lora_fizgig_native_enabled:
                raise APIError("FIZGIG_NATIVE_DISABLED", "服务端已关闭原生 Fizgig 交互工作台", 403)

            repo = self.studio_app.state.repo
            pub_url = fizgig_public_url()
            if not pub_url:
                raise APIError("FIZGIG_NOT_CONFIGURED", "未配置原生 Fizgig 访问地址（LORA_FIZGIG_PUBLIC_URL / LORA_FIZGIG_LISTEN_PORT）", 503)

            # 1. One-time signed handoff endpoint (POST /_studio/fizgig-session)
            if scope["path"] == "/_studio/fizgig-session":
                if request.method != "POST":
                    raise APIError("METHOD_NOT_ALLOWED", "仅支持 POST 交接登录", 405)
                if not _is_allowed_handoff_origin(headers.get("origin", ""), settings.site_url):
                    raise APIError("CSRF_ORIGIN", "请从 Studio 打开原生 Fizgig 工作台", 403)
                chunks: list[bytes] = []
                total_len = 0
                async for chunk in request.stream():
                    total_len += len(chunk)
                    if total_len > 8192:
                        raise APIError("PAYLOAD_TOO_LARGE", "登录请求过大", 413)
                    chunks.append(chunk)
                raw_body = b"".join(chunks)
                try:
                    decoded = raw_body.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise APIError("VALIDATION_ERROR", "登录请求编码无效", 400) from exc
                raw_ticket = parse_qs(decoded).get("ticket", [""])[0]
                ticket = read_session(raw_ticket)
                if (
                    not ticket
                    or not ticket.get("uid")
                    or not ticket.get("sid")
                    or ticket.get("purpose") != "fizgig-handoff"
                    or str(ticket.get("aud") or "").rstrip("/") != pub_url.rstrip("/")
                ):
                    raise APIError("UNAUTHENTICATED", "原生 Fizgig 登录凭证无效或已过期，请从 Studio 重新打开", 401)

                jti = ticket.get("jti")
                now_ts = time.time()
                if self._used_handoff_jtis:
                    self._used_handoff_jtis = {k: v for k, v in self._used_handoff_jtis.items() if v > now_ts}
                if not isinstance(jti, str) or not jti:
                    raise APIError("UNAUTHENTICATED", "登录凭证缺少防重放标识", 401)
                if jti in self._used_handoff_jtis:
                    raise APIError("UNAUTHENTICATED", "登录凭证已被使用，请从 Studio 重新打开", 401)
                self._used_handoff_jtis[jti] = float(ticket.get("exp") or (now_ts + 60.0))

                # Validate owner & session existence
                session_row = await asyncio.to_thread(
                    TrainRepository(repo.store).get_fizgig_session,
                    str(ticket["uid"]),
                    str(ticket["sid"]),
                )
                if not session_row or session_row.get("state") not in ACTIVE_FIZGIG_SESSION_STATES:
                    raise APIError("FIZGIG_SESSION_INACTIVE", "原生 Fizgig 会话不存在或已关闭", 404)

                now_int = int(now_ts)
                max_age = 43200
                ss_id = ticket.get("ss_id")
                if ss_id:
                    from .studio_sessions import is_studio_session_active

                    parent_ok = await asyncio.to_thread(
                        is_studio_session_active,
                        repo.store,
                        session_id=str(ss_id),
                        auth=str(ticket.get("ss_auth") or "password"),
                        pw_digest=ticket.get("ss_pw"),
                    )
                    ss_exp = ticket.get("ss_exp")
                    if not parent_ok or (isinstance(ss_exp, (int, float)) and ss_exp <= now_int):
                        raise APIError("UNAUTHENTICATED", "主会话已失效，请重新登录 Studio", 401)
                    if isinstance(ss_exp, (int, float)):
                        max_age = min(max_age, max(1, int(ss_exp - now_int)))

                claims: dict = {
                    "uid": str(ticket["uid"]),
                    "sid": str(ticket["sid"]),
                    "aud": pub_url.rstrip("/"),
                    "purpose": "fizgig-session",
                    "iat": now_int,
                    "exp": now_int + max_age,
                }
                if ss_id:
                    claims["ss_id"] = str(ss_id)
                    claims["ss_auth"] = str(ticket.get("ss_auth") or "password")
                    if ticket.get("ss_pw") is not None:
                        claims["ss_pw"] = ticket["ss_pw"]
                cookie_val = sign_session(claims)
                resp = RedirectResponse("/", status_code=303)
                resp.set_cookie(
                    "studio_fizgig",
                    cookie_val,
                    max_age=max_age,
                    secure=pub_url.startswith("https://"),
                    httponly=True,
                    samesite="lax",
                )
                resp.headers["Cache-Control"] = "no-store"
                return await resp(scope, receive, send)

            # 2. Authenticate Studio user & verify owner_id
            owner_id, bound_sid = await asyncio.to_thread(
                fizgig_identity, headers, request.cookies, public_url=pub_url, store=repo.store
            )
            if not owner_id:
                raise APIError("UNAUTHENTICATED", "请从 Studio 打开原生 Fizgig 工作台", 401)
            if request.method not in {"GET", "HEAD", "OPTIONS"}:
                check_fizgig_origin(headers, public_url=pub_url)

            train_repo = TrainRepository(repo.store)
            if bound_sid:
                session_row = await asyncio.to_thread(train_repo.get_fizgig_session, owner_id, bound_sid)
            else:
                session_row = await asyncio.to_thread(train_repo.get_active_fizgig_session, owner_id)
            if not session_row:
                raise APIError("FIZGIG_SESSION_NOT_FOUND", "当前没有属于您的活跃原生 Fizgig 会话", 404)
            if session_row.get("owner_id") != owner_id:
                raise APIError("FORBIDDEN", "无权访问其他用户的原生 Fizgig 会话", 403)
            if session_row.get("state") == "suspended_for_headless":
                raise APIError("FIZGIG_SUSPENDED", "当前实例正在执行轻炼丹 Headless 训练，原生 Fizgig 已暂时挂起", 409)
            if session_row.get("state") not in {"ready", "training", "draining"}:
                raise APIError("FIZGIG_NOT_READY", "原生 Fizgig 工作台正在启动或已关闭", 503)

            # 3. Resolve Native SSH loopback tunnel & inject PoC-4 passwordless session cookie
            upstream_base, remote_port, tunnel_entry = await self._resolve_upstream(repo, session_row)
            enc_key = session_row.get("encrypted_web_session_key")
            enc_pwd = session_row.get("encrypted_fizgig_password")
            if not enc_key or not enc_pwd:
                raise APIError("FIZGIG_AUTH_MISSING", "原生 Fizgig 会话认证密钥缺失", 503)
            web_session_key = decrypt_secret(str(enc_key))
            fizgig_password = decrypt_secret(str(enc_pwd))
            fizgig_cookie = compute_fizgig_session_cookie(web_session_key, fizgig_password)

            # Async throttled activity heartbeat (max 1 DB write / 30s)
            asyncio.create_task(
                asyncio.to_thread(
                    self._maybe_touch_activity,
                    repo.store,
                    owner_id,
                    session_row["id"],
                    session_row.get("instance_id"),
                )
            )

            raw_path = scope.get("raw_path")
            path_str = raw_path.decode("ascii") if isinstance(raw_path, bytes) and raw_path else scope.get("path", "/")
            query_bytes = scope.get("query_string", b"")
            query_str = query_bytes.decode("ascii") if query_bytes else ""
            target_url = upstream_base + path_str + (f"?{query_str}" if query_str else "")

            fwd_headers = clean_headers(headers, request=True)
            fwd_headers = [(k, v) for k, v in fwd_headers if k.lower() not in {"origin", "referer", "cookie", "host"}]
            fwd_headers.append(("Host", f"127.0.0.1:{remote_port}"))
            fwd_headers.append(("Origin", f"http://127.0.0.1:{remote_port}"))
            fwd_headers.append(("Cookie", f"fizgig_session={fizgig_cookie}"))

            client = self.http_client()

            async def _body_iter():
                try:
                    async for chunk in request.stream():
                        if chunk:
                            yield chunk
                except ClientDisconnect:
                    return

            req_content = None if request.method in {"GET", "HEAD"} else _body_iter()
            if tunnel_entry is not None:
                tunnel_entry.active_streams += 1
            try:
                upstream_req = client.build_request(
                    request.method,
                    target_url,
                    headers=fwd_headers,
                    content=req_content,
                )
                upstream_resp = await client.send(upstream_req, stream=True)
            except httpx.HTTPError as exc:
                if tunnel_entry is not None:
                    tunnel_entry.active_streams = max(0, tunnel_entry.active_streams - 1)
                _log.warning("Fizgig proxy upstream error (%s)", type(exc).__name__)
                raise APIError("FIZGIG_UPSTREAM_UNAVAILABLE", "原生 Fizgig 上游服务暂不可用", 502) from exc

            resp_headers = clean_headers(upstream_resp.headers, request=False)
            resp_headers_dict: dict[str, str] = {}
            for k, v in resp_headers:
                if k.lower() == "set-cookie":
                    continue
                resp_headers_dict[k] = v
            resp_headers_dict.setdefault("Cache-Control", "no-store")
            resp_headers_dict["X-Content-Type-Options"] = "nosniff"

            async def _stream_response():
                try:
                    if upstream_resp.is_stream_consumed:
                        if upstream_resp.content:
                            yield upstream_resp.content
                    else:
                        async for chunk in upstream_resp.aiter_raw():
                            yield chunk
                finally:
                    await upstream_resp.aclose()
                    if tunnel_entry is not None:
                        tunnel_entry.active_streams = max(0, tunnel_entry.active_streams - 1)

            streaming = StreamingResponse(
                _stream_response(),
                status_code=upstream_resp.status_code,
                headers=resp_headers_dict,
                media_type=upstream_resp.headers.get("content-type"),
            )
            return await streaming(scope, receive, send)
        except APIError as exc:
            return await JSONResponse(
                {"error": exc.code, "message": exc.message},
                status_code=exc.status,
                headers={"Cache-Control": "no-store"},
            )(scope, receive, send)


def get_fizgig_gateway(studio_app) -> FizgigGateway:
    gateway = getattr(studio_app.state, "_fizgig_gateway", None)
    if gateway is None:
        gateway = FizgigGateway(studio_app)
        studio_app.state._fizgig_gateway = gateway
    return gateway


async def dispatch_fizgig_scope(studio_app, scope, receive, send, *, dedicated_port: bool = False) -> bool:
    pub_url = (settings.lora_fizgig_public_url or "").strip().rstrip("/")
    matched = match_gateway_route(
        scope,
        kind="fizgig",
        dedicated_host_url=pub_url,
        dedicated_port=dedicated_port,
    )
    if matched is None:
        return False
    gateway = get_fizgig_gateway(studio_app)
    await gateway.handle(matched["scope"], receive, send, entry=matched["entry"])
    return True
