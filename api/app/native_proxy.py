"""Full host and subpath/port reverse proxy adapted from FireTable/comfy-colab-kit apps/gate/proxy.py.

MIT design attribution: docs/licenses/comfy-colab-kit.txt. FastAPI/httpx adapter;
no frontend rewriting, raw encoded paths, streamed bodies, binary WebSockets.
"""
from __future__ import annotations

import asyncio
import http.cookiejar
import json
import logging
import posixpath
import re
import secrets
import time
import uuid
from urllib.parse import quote, urlencode, urlsplit

import httpx
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.websockets import WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from . import native_api, native_model_api
from .api_access import (
    check_weak_origin,
    cors_headers_for,
    is_native_weak_allowed,
    is_trusted_local_client,
    match_gateway_route,
    peek_path_code,
)
from .common import APIError
from .config import settings
from .gpu import native, native_config, native_keepalive, native_lease_rules
from .security import read_session, sign_session

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
       "trailers", "transfer-encoding", "upgrade", "host"}
PRIVATE = {"authorization", "cookie", "x-api-key", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto"}
_GATEWAY_OWNED_RESPONSE_HEADERS = {
    "set-cookie",
    "cache-control",
    "x-content-type-options",
    "access-control-allow-origin",
    "access-control-allow-methods",
    "access-control-allow-headers",
    "access-control-allow-credentials",
    "access-control-expose-headers",
    "access-control-max-age",
}
_LOOPBACK_STUDIO_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_AUTO_FREE_SETTLE_SECONDS = 0.35
_log = logging.getLogger("studio.native.proxy")


class _NoStoreCookieJar(http.cookiejar.CookieJar):
    def extract_cookies(self, response, request):
        return None


def _normalized_gateway_path(scope: dict) -> str:
    raw_path = scope.get("raw_path")
    if isinstance(raw_path, bytes) and raw_path:
        try:
            url_path = httpx.URL("http://x" + raw_path.decode("ascii")).path
        except (UnicodeDecodeError, httpx.InvalidURL):
            url_path = scope.get("path", "/")
    else:
        url_path = scope.get("path", "/")
    norm = posixpath.normpath(url_path or "/")
    norm = re.sub(r"/{2,}", "/", norm)
    return norm if norm.startswith("/") else "/" + norm


def _parse_bearer(auth_header: str) -> tuple[bool, str]:
    raw = (auth_header or "").strip()
    if not raw:
        return False, ""
    scheme, sep, token = raw.partition(" ")
    if sep and scheme.lower() == "bearer":
        return True, token.strip()
    return False, ""


def _header_bytes(name: str, value: str) -> bytes:
    try:
        return value.encode("latin1")
    except UnicodeEncodeError:
        if name.lower() == "content-disposition":
            import re
            match = re.search(r'filename="([^"]+)"', value)
            if match:
                raw_name = match.group(1)
                ascii_fallback = raw_name.encode("ascii", "replace").decode("ascii").replace('"', "_")
                utf8_star = quote(raw_name, safe="")
                rewritten = value[:match.start()] + f'filename="{ascii_fallback}"; filename*=UTF-8\'\'{utf8_star}' + value[match.end():]
                try:
                    return rewritten.encode("latin1")
                except UnicodeEncodeError:
                    pass
        return value.encode("latin1", "replace")


def clean_headers(headers, *, request=False):
    connection = set(headers.get("connection", "").lower().replace(" ", "").split(","))
    return [(k, v) for k, v in headers.multi_items()
            if k.lower() not in HOP | connection
            and not (request and (k.lower() in PRIVATE or k.lower().startswith((
                "cf-", "sec-fetch-", "sec-websocket", "x-studio-restart-", "x-studio-model-",
            ))))
            and not (not request and k.lower() in _GATEWAY_OWNED_RESPONSE_HEADERS)]


def _effective_port(parsed) -> int | None:
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is not None:
        return port
    scheme = parsed.scheme.lower()
    if scheme == "http":
        return 80
    if scheme == "https":
        return 443
    return None


def _is_allowed_handoff_origin(origin: str, site_url: str) -> bool:
    clean_origin = (origin or "").strip().rstrip("/")
    clean_site = (site_url or "").strip().rstrip("/")
    if not clean_origin or not clean_site:
        return False
    parsed_origin = urlsplit(clean_origin)
    parsed_site = urlsplit(clean_site)
    origin_scheme = parsed_origin.scheme.lower()
    site_scheme = parsed_site.scheme.lower()
    if origin_scheme not in {"http", "https"} or origin_scheme != site_scheme:
        return False
    if (
        not parsed_origin.hostname
        or parsed_origin.username
        or parsed_origin.password
        or parsed_origin.path
        or parsed_origin.query
        or parsed_origin.fragment
    ):
        return False
    if not parsed_site.hostname:
        return False
    origin_port = _effective_port(parsed_origin)
    site_port = _effective_port(parsed_site)
    if origin_port is None or origin_port != site_port:
        return False
    origin_host = parsed_origin.hostname.lower()
    site_host = parsed_site.hostname.lower()
    if origin_host == site_host:
        return True
    return site_host in _LOOPBACK_STUDIO_HOSTS and origin_host in _LOOPBACK_STUDIO_HOSTS


def identity(headers, cookies, *, native_url: str | None = None, store=None):
    is_bearer, bearer_token = _parse_bearer(headers.get("authorization", ""))
    if is_bearer and bearer_token and settings.studio_api_token and secrets.compare_digest(bearer_token, settings.studio_api_token):
        return "owner"
    resolved_url = (native_url if native_url is not None else settings.native_comfy_url).rstrip("/")
    value = read_session(cookies.get("studio_native", ""))
    if resolved_url and value and value.get("purpose") == "native-session" and value.get("aud") == resolved_url:
        ss_id = value.get("ss_id")
        if ss_id:
            from .studio_sessions import is_studio_session_active

            if not is_studio_session_active(
                store,
                session_id=str(ss_id),
                auth=str(value.get("ss_auth") or "password"),
                pw_digest=value.get("ss_pw"),
            ):
                return None
        return value.get("uid")
    return None


def check_origin(headers, *, native_url: str | None = None):
    origin = headers.get("origin")
    resolved_url = (native_url if native_url is not None else settings.native_comfy_url).rstrip("/")
    if origin:
        if origin.rstrip("/") != resolved_url:
            raise APIError("CSRF_ORIGIN", "跨站请求被拒绝", 403)
        return
    sec_fetch_site = (headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site in {"cross-site", "same-site"}:
        raise APIError("CSRF_ORIGIN", "跨站请求被拒绝", 403)


class NativeGateway:
    def __init__(self, studio_app):
        self.studio_app = studio_app
        self._http_client = None
        self._http_client_proxy_key = None
        self._upstream_failures: dict[str, list[float]] = {}
        self._used_handoff_jtis: dict[str, float] = {}
        self._last_prompt_fingerprints: dict[str, str] = {}
        self._workflow_switch_locks: dict[str, asyncio.Lock] = {}

    def reset_workflow_fingerprint(self, lease_id: str | None) -> None:
        if lease_id:
            self._last_prompt_fingerprints.pop(str(lease_id), None)

    def record_workflow_fingerprint(self, lease_id: str | None, fingerprint: str | None) -> None:
        if not lease_id or not fingerprint:
            return
        lid = str(lease_id)
        if len(self._last_prompt_fingerprints) >= 32 and lid not in self._last_prompt_fingerprints:
            self._last_prompt_fingerprints.pop(next(iter(self._last_prompt_fingerprints)), None)
        self._last_prompt_fingerprints[lid] = fingerprint

    async def _maybe_auto_free_on_workflow_switch(
        self,
        client: httpx.AsyncClient,
        base: str,
        auth: dict[str, str],
        lease: dict,
        fingerprint: str | None,
    ) -> bool:
        lid = str(lease.get("id") or "")
        if not lid or not fingerprint:
            return False
        lock = self._workflow_switch_locks.setdefault(lid, asyncio.Lock())
        async with lock:
            previous = self._last_prompt_fingerprints.get(lid)
            if not previous or previous == fingerprint:
                return False
            try:
                q_req = client.build_request("GET", base + "/queue", headers=auth, timeout=5)
                q_req.headers.pop("cookie", None)
                q_res = await client.send(q_req)
                if not q_res.is_success:
                    return False
                q_data = json.loads(q_res.content)
                running = q_data.get("queue_running") if isinstance(q_data, dict) else None
                pending = q_data.get("queue_pending") if isinstance(q_data, dict) else None
                if not isinstance(running, list) or not isinstance(pending, list):
                    return False
                if running or pending:
                    _log.info(
                        "Skipping auto-free on workflow switch for lease %s: queue busy (running=%d, pending=%d)",
                        lid, len(running), len(pending),
                    )
                    return False
                free_headers = {**auth, "Origin": base, "Content-Type": "application/json"}
                f_req = client.build_request(
                    "POST",
                    base + "/free",
                    headers=free_headers,
                    content=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                    timeout=15,
                )
                f_req.headers.pop("cookie", None)
                f_res = await client.send(f_req)
                if not f_res.is_success:
                    _log.warning("Auto-free on workflow switch returned HTTP %s for lease %s", f_res.status_code, lid)
                    return False
                self._last_prompt_fingerprints.pop(lid, None)
                if _AUTO_FREE_SETTLE_SECONDS > 0:
                    await asyncio.sleep(_AUTO_FREE_SETTLE_SECONDS)
                _log.info("Auto-freed models and node cache on API workflow switch for lease %s", lid)
                return True
            except Exception as exc:
                _log.warning("Auto-free on workflow switch failed for lease %s: %s", lid, exc)
                return False

    def _note_upstream_failure(self, repo, lease: dict | None) -> None:
        if not isinstance(lease, dict) or not lease.get("id") or not lease.get("owner_id"):
            return
        lid = str(lease["id"])
        now = time.time()
        recent = [ts for ts in self._upstream_failures.get(lid, []) if now - ts <= 10.0]
        recent.append(now)
        self._upstream_failures[lid] = recent[-10:]
        if len(recent) >= 3:
            self._upstream_failures[lid] = []
            try:
                native_keepalive.record_runtime_check_hint(repo, lid, lease["owner_id"], now=now)
            except Exception:
                pass

    def _clear_upstream_failures(self, lease: dict | None) -> None:
        if isinstance(lease, dict) and lease.get("id"):
            self._upstream_failures.pop(str(lease["id"]), None)

    def http_client(self):
        from .net_proxy import httpx_proxy_kwargs, proxy_cache_key

        key = proxy_cache_key("default")
        if self._http_client is None or self._http_client.is_closed or self._http_client_proxy_key != key:
            limits = httpx.Limits(max_connections=100, max_keepalive_connections=100)
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(None, connect=15),
                follow_redirects=False,
                limits=limits,
                cookies=_NoStoreCookieJar(),
                **httpx_proxy_kwargs("default", trust_env=False, limits=limits, is_async=True),
            )
            self._http_client_proxy_key = key
        return self._http_client

    async def close(self):
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
            self._http_client_proxy_key = None

    def _resolve_weak_access(self, repo, scope, headers, route_token: str | None) -> tuple[str, dict, dict[str, str]]:
        owner = "owner"
        pol = native_api.policy(repo.store, owner)
        if route_token:
            if pol["auth_mode"] not in {"url_path", "local_open"}:
                raise APIError("UNAUTHENTICATED", "当前未启用原生 ComfyUI 路径短码模式", 401)
            expected = peek_path_code(repo.store, f"native-api:{owner}", owner)
            if not expected or not secrets.compare_digest(route_token, expected):
                raise APIError("UNAUTHENTICATED", "原生 ComfyUI 路径短码无效或已重置", 401)
            cors = check_weak_origin(headers, via_token=True)
            return owner, pol, cors

        if pol["auth_mode"] != "local_open":
            raise APIError("UNAUTHENTICATED", "请从 Studio 的原生 ComfyUI 入口登录，API 使用 Bearer Token", 401)
        if not is_trusted_local_client(scope, headers, allow_lan=bool(pol.get("allow_lan"))):
            raise APIError(
                "UNAUTHENTICATED",
                "当前仅允许本机免密访问；局域网/容器互通请开启「允许局域网/容器私网访问」或改用 URL 路径短 Token 模式",
                401,
            )
        native_url = native_config.public_url(repo, owner)
        cors = check_weak_origin(
            headers,
            via_token=False,
            allowed_origins=pol.get("allowed_origins"),
            extra_trusted_urls=(native_url,) if native_url else (),
        )
        return owner, pol, cors

    def _preflight_cors(self, repo, scope, headers, route_token: str | None) -> dict[str, str]:
        req_headers = headers.get("access-control-request-headers", "").lower()
        if "authorization" in req_headers:
            return cors_headers_for(headers.get("origin"), wildcard_fallback=True)
        _, _, cors = self._resolve_weak_access(repo, scope, headers, route_token)
        return cors

    async def handle(self, scope, receive, send, *, entry: str, route_token: str | None):
        if scope["type"] == "websocket":
            return await self.websocket(scope, receive, send, route_token=route_token)
        headers = httpx.Headers(scope["headers"])
        request = Request(scope, receive)
        cors_headers: dict[str, str] = {}
        try:
            repo = self.studio_app.state.repo
            native_url = native_config.public_url(repo)
            if scope["path"] == "/_studio/session":
                if entry != "host" or not native_url:
                    raise APIError("NOT_FOUND", "接口不存在", 404)
                if request.method != "POST" or not _is_allowed_handoff_origin(headers.get("origin", ""), settings.site_url):
                    raise APIError("CSRF_ORIGIN", "请从 Studio 打开原生 ComfyUI", 403)
                chunks: list[bytes] = []
                total_len = 0
                async for chunk in request.stream():
                    total_len += len(chunk)
                    if total_len > 8192:
                        raise APIError("PAYLOAD_TOO_LARGE", "登录请求过大", 413)
                    chunks.append(chunk)
                raw = b"".join(chunks)
                try:
                    decoded = raw.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise APIError("VALIDATION_ERROR", "登录请求编码无效", 400) from exc
                from urllib.parse import parse_qs
                ticket = read_session(parse_qs(decoded).get("ticket", [""])[0])
                if not ticket or not ticket.get("uid") or ticket.get("purpose") != "native-handoff" or ticket.get("aud") != native_url:
                    raise APIError("UNAUTHENTICATED", "登录凭证已过期，请从 Studio 重新打开", 401)
                jti = ticket.get("jti")
                now_ts = time.time()
                if self._used_handoff_jtis:
                    self._used_handoff_jtis = {k: v for k, v in self._used_handoff_jtis.items() if v > now_ts}
                if isinstance(jti, str) and jti:
                    if jti in self._used_handoff_jtis:
                        raise APIError("UNAUTHENTICATED", "登录凭证已被使用，请从 Studio 重新打开", 401)
                    self._used_handoff_jtis[jti] = float(ticket.get("exp") or (now_ts + 60))
                now = int(now_ts)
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
                    if not parent_ok or (isinstance(ss_exp, (int, float)) and ss_exp <= now):
                        raise APIError("UNAUTHENTICATED", "主会话已失效，请重新登录 Studio", 401)
                    if isinstance(ss_exp, (int, float)):
                        max_age = min(max_age, max(1, int(ss_exp - now)))
                session_claims: dict = {
                    "uid": ticket["uid"],
                    "aud": ticket["aud"],
                    "purpose": "native-session",
                    "iat": now,
                    "exp": now + max_age,
                }
                if ss_id:
                    session_claims["ss_id"] = str(ss_id)
                    session_claims["ss_auth"] = str(ticket.get("ss_auth") or "password")
                    if ticket.get("ss_pw") is not None:
                        session_claims["ss_pw"] = ticket["ss_pw"]
                token = sign_session(session_claims)
                response = RedirectResponse("/", status_code=303)
                is_https = native_url.startswith("https://")
                response.set_cookie("studio_native", token, max_age=max_age, secure=is_https, httponly=True, samesite="lax")
                response.headers["Cache-Control"] = "no-store"
                return await response(scope, receive, send)

            if request.method == "OPTIONS" and headers.get("access-control-request-method"):
                cors_headers = await asyncio.to_thread(self._preflight_cors, repo, scope, headers, route_token)
                return await Response(
                    status_code=204 if cors_headers else 403,
                    headers={"Cache-Control": "no-store", **cors_headers},
                )(scope, receive, send)

            auth = headers.get("authorization", "")
            is_bearer, bearer_token = _parse_bearer(auth)
            is_admin_token = bool(
                is_bearer
                and bearer_token
                and settings.studio_api_token
                and secrets.compare_digest(bearer_token, settings.studio_api_token)
            )
            key = None
            weak_policy = None
            if is_bearer and bearer_token.startswith("nca_") and not is_admin_token:
                key = await asyncio.to_thread(native_api.authenticate, repo.store, bearer_token)
                cors_headers = cors_headers_for(headers.get("origin"), wildcard_fallback=True)
            elif auth.strip() and not is_admin_token:
                # Fail closed whenever an explicit Authorization header is present and invalid:
                # never silently downgrade revoked/malformed Bearer keys into weak/local_open access.
                raise APIError("UNAUTHENTICATED", "无效的 Authorization 凭据", 401)
            owner = (
                key["owner_id"]
                if key
                else await asyncio.to_thread(identity, headers, request.cookies, native_url=native_url, store=repo.store)
            )
            if not owner:
                owner, weak_policy, cors_headers = await asyncio.to_thread(
                    self._resolve_weak_access, repo, scope, headers, route_token
                )

            norm_path = _normalized_gateway_path(scope)
            internal_path = (norm_path.removeprefix("/api") if norm_path.startswith("/api/") else norm_path).rstrip("/") or "/"
            if internal_path == "/studio_native" or internal_path.startswith("/studio_native/"):
                raise APIError("NOT_FOUND", "接口不存在", 404)

            if weak_policy is not None:
                if scope["path"] == "/_studio/api/status":
                    lease = await asyncio.to_thread(native.active_lease, repo, owner)
                    return await JSONResponse(
                        {"ready": bool(lease and lease.get("native_ready") and not native_lease_rules.restart_active(lease))},
                        headers={"Cache-Control": "no-store", **cors_headers},
                    )(scope, receive, send)
                if not is_native_weak_allowed(scope["path"], scope.get("raw_path"), method=request.method):
                    raise APIError("NATIVE_API_FORBIDDEN", "弱鉴权与免鉴权模式仅开放标准推理、队列、历史、取图、传图与 WebSocket 接口", 403)
            elif request.method not in {"GET", "HEAD", "OPTIONS"}:
                if key:
                    cors_headers = cors_headers_for(headers.get("origin"), wildcard_fallback=True)
                else:
                    check_origin(headers, native_url=native_url)
            elif not key and internal_path in {"/manager/reboot", "/v2/manager/reboot", "/manager/queue/start"}:
                sec_site = headers.get("sec-fetch-site", "").lower()
                if sec_site and sec_site != "same-origin":
                    raise APIError("CSRF_ORIGIN", "跨站控制请求被拒绝", 403)

            path, file, payload, payload_rewritten = None, None, None, False
            if key:
                path = native_api.scope_path(scope["path"], request.method, scope["query_string"])
                await asyncio.to_thread(native_api.touch, repo.store, key)
            lease = await asyncio.to_thread(native.active_lease, repo, owner)
            if (path or scope["path"]) == "/_studio/api/status":
                return await JSONResponse(
                    {"ready": bool(lease and lease.get("native_ready") and not native_lease_rules.restart_active(lease))},
                    headers={"Cache-Control": "no-store", **cors_headers},
                )(scope, receive, send)

            submit = request.method == "POST" and internal_path == "/prompt"
            if key and submit:
                _, graph = await self.read_prompt(request)
                payload = json.dumps(native_api.submission(key, graph), allow_nan=False).encode()
                payload_rewritten = True
            elif weak_policy is not None and submit and weak_policy.get("weak_workflow_mode") == "approved":
                _, graph = await self.read_prompt(request)
                payload = json.dumps(native_api.weak_submission(weak_policy, graph), allow_nan=False).encode()
                payload_rewritten = True

            if lease and submit and not lease.get("native_ready"):
                await self.check_stopping(repo, lease, owner)
            if not lease or not lease.get("native_ready"):
                if not submit or (not key and not is_admin_token and weak_policy is None):
                    raise APIError("NATIVE_NOT_READY", "请在 Studio 启动原生 ComfyUI", 503)
                if not key:
                    values = weak_policy or await asyncio.to_thread(native_api.policy, repo.store, owner)
                    if not values["auto_start"]:
                        raise APIError("NATIVE_NOT_READY", "请在 Studio 启动原生 ComfyUI", 503)
                    if payload is None:
                        raw_bytes, graph = await self.read_prompt(request)
                        if weak_policy is not None:
                            payload = json.dumps(native_api.weak_submission(weak_policy, graph), allow_nan=False).encode()
                            payload_rewritten = True
                        else:
                            native_api.submission({"mode": "trusted"}, graph)
                            payload = raw_bytes
                lease = await self.wait_for_start(
                    request, repo, owner, key,
                    api_key_label="weak-api" if weak_policy is not None else None,
                )
            if request.method not in {"GET", "HEAD", "OPTIONS"} and internal_path not in {"/interrupt", "/queue"}:
                await self.check_stopping(repo, lease, owner)
            if key:
                if path.startswith("/history/"):
                    prompt_id = path.rsplit("/", 1)[1]
                    record = await asyncio.to_thread(
                        repo.store.get, native_api.PROMPTS, native_api.prompt_record_id(key, lease, prompt_id), owner,
                    )
                    if not record:
                        raise APIError("NATIVE_API_NOT_FOUND", "任务不存在或已结束会话", 404)
                if path == "/view":
                    file = native_api.view_tuple(scope["query_string"].decode("ascii"))
                    record = await asyncio.to_thread(
                        repo.store.get, native_api.PROMPTS, native_api.view_id(key, lease, file), owner,
                    )
                    if not record:
                        raise APIError("NATIVE_API_NOT_FOUND", "图片不存在或不属于当前接入 Key", 404)
            local = False
            model_listing = internal_path == "/object_info" or internal_path.startswith(("/models/", "/object_info/"))
            if submit or (request.method == "GET" and model_listing):
                storage = await asyncio.to_thread(native.lease_storage, repo, lease)
                local = storage["model_storage_mode"] == "local"
            auto_free_enabled = False
            prompt_fingerprint = None
            prompt_attribution = None
            is_api_prompt = bool(key or weak_policy is not None or is_admin_token)
            if submit:
                if weak_policy is not None:
                    auto_free_enabled = bool(weak_policy.get("auto_free_on_workflow_switch"))
                else:
                    pol = await asyncio.to_thread(native_api.policy, repo.store, owner)
                    auto_free_enabled = bool(pol.get("auto_free_on_workflow_switch"))
            if submit and payload is None:
                req_ct = headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if local:
                    payload, _ = await self.read_prompt(request, limit=16 * 1024**2)
                elif not req_ct or "json" in req_ct or req_ct == "text/plain":
                    payload = await self.read_raw_body(request, limit=16 * 1024**2)
            if submit and payload is not None:
                is_external_client = bool(key or weak_policy is not None)
                api_key_label = (key.get("name") if isinstance(key, dict) else None) or ("外部 API" if weak_policy is not None else None)
                lease_drive_account = lease.get("native_drive_account_id") or lease.get("drive_account_id")
                try:
                    prompt_attribution = await asyncio.to_thread(
                        self._inspect_prompt_attribution,
                        repo,
                        owner,
                        payload,
                        is_external=is_external_client,
                        api_key_name=api_key_label,
                        drive_account_id=lease_drive_account,
                    )
                except Exception:
                    prompt_attribution = None
                if auto_free_enabled:
                    try:
                        prompt_fingerprint = native_api.workflow_switch_fingerprint(json.loads(payload))
                    except (ValueError, TypeError):
                        prompt_fingerprint = None
            return await self.http(
                request, lease, scope, receive, send,
                key=key, path=path, file=file, payload=payload, payload_rewritten=payload_rewritten,
                local=local, cors_headers=cors_headers,
                prompt_fingerprint=prompt_fingerprint,
                auto_free_on_switch=bool(auto_free_enabled and is_api_prompt),
                prompt_attribution=prompt_attribution,
            )
        except APIError as exc:
            err_headers = {
                "Cache-Control": "no-store",
                **({"Retry-After": "5"} if exc.code == "NATIVE_STARTING" else {}),
                **cors_headers,
            }
            return await JSONResponse(
                {"error": exc.code, "message": exc.message}, status_code=exc.status, headers=err_headers,
            )(scope, receive, send)

    @staticmethod
    async def check_stopping(repo, lease, owner):
        instance = await asyncio.to_thread(repo.get, "instances", lease.get("instance_id"), owner)
        if (lease.get("native_draining") or (instance or {}).get("manual_stop_requested")
                or time.time() >= float(lease.get("deadline_epoch") or float("inf"))):
            raise APIError("NATIVE_DRAINING", "会话已到运行时限或正在停止；等待已有任务及同步结束后重启", 409)

    @staticmethod
    async def read_raw_body(request, limit=16 * 1024**2) -> bytes:
        body = bytearray()
        try:
            async for chunk in request.stream():
                if len(body) + len(chunk) > limit:
                    raise APIError("PAYLOAD_TOO_LARGE", f"工作流请求不能超过 {limit // 1024**2} MiB", 413)
                body.extend(chunk)
        except ClientDisconnect as exc:
            raise APIError("NATIVE_REQUEST_CLOSED", "连接已关闭，工作流未提交", 499) from exc
        return bytes(body)

    @staticmethod
    async def read_prompt(request, limit=native_api.MAX_WORKFLOW_BYTES):
        body = bytearray()
        try:
            async for chunk in request.stream():
                if len(body) + len(chunk) > limit:
                    raise APIError("PAYLOAD_TOO_LARGE", f"工作流请求不能超过 {limit // 1024**2} MiB", 413)
                body.extend(chunk)
            data = json.loads(body)
            json.dumps(data, allow_nan=False)
        except ClientDisconnect as exc:
            raise APIError("NATIVE_REQUEST_CLOSED", "连接已关闭，工作流未提交", 499) from exc
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise APIError("NATIVE_API_INPUT", "请求必须为有效的 JSON 工作流", 400) from exc
        return bytes(body), data

    async def wait_for_start(self, request, repo, owner, key, *, api_key_label=None):
        deadline = time.monotonic() + native_api.START_WAIT_SECONDS
        admission_deadline = min(deadline, time.monotonic() + 2)
        while True:
            try:
                if api_key_label:
                    job = await asyncio.to_thread(
                        native_api.request_start, repo, owner, key, api_key_label=api_key_label
                    )
                else:
                    job = await asyncio.to_thread(native_api.request_start, repo, owner, key)
                break
            except APIError as exc:
                if exc.code != "SCHEDULER_BUSY" or time.monotonic() >= admission_deadline:
                    raise
                await asyncio.sleep(0.1)
        if not job:
            raise APIError("NATIVE_NOT_READY", "请在 Studio 启动原生 ComfyUI", 503)
        while True:
            if await request.is_disconnected():
                raise APIError("NATIVE_REQUEST_CLOSED", "连接已关闭，工作流未提交", 499)
            current = await asyncio.to_thread(repo.get, "jobs", job["id"], owner) or job
            if current.get("state") in native.TERMINAL - {"completed"}:
                from .gpu import native_admission

                error_code = current.get("error_code")
                if error_code in native_admission.MESSAGES:
                    raise native_admission.error(error_code)
                raise APIError("NATIVE_START_FAILED", "原生 ComfyUI 启动失败，请在 Studio 查看启动记录", 503)
            lease = await asyncio.to_thread(native.active_lease, repo, owner)
            if lease:
                if lease.get("native_ready"):
                    if key:
                        await asyncio.to_thread(native_api.live_key, repo.store, key)
                    return lease
                await self.check_stopping(repo, lease, owner)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise APIError("NATIVE_STARTING", "原生 ComfyUI 正在启动，工作流尚未提交，请就绪后重试", 503)
            await asyncio.sleep(min(remaining, 1))

    @staticmethod
    def target(scope, repo=None, owner="owner", *, backend=None):
        base, auth = backend if backend is not None else native.backend_for(repo, owner)
        raw_path = scope.get("raw_path")
        raw = raw_path.decode("ascii") if raw_path else quote(scope["path"], safe="/")
        query = scope.get("query_string", b"").decode("ascii")
        return base + raw + ("?" + query if query else ""), base, auth

    @staticmethod
    def _inspect_prompt_attribution(
        repo,
        owner: str,
        payload_bytes: bytes,
        *,
        is_external: bool,
        api_key_name: str | None = None,
        drive_account_id: str | None = None,
    ) -> dict | None:
        """Read-only inspection of incoming /prompt for workflow attribution and canvas API capture.

        Never mutates the proxied payload bytes, preserving exact upstream client contracts.
        """
        from .gpu import native_workflow_prefs

        body = json.loads(payload_bytes)
        if not isinstance(body, dict):
            return None
        graph = body.get("prompt")
        if not native_api.is_graph(graph):
            return None

        extra_data = body.get("extra_data") if isinstance(body.get("extra_data"), dict) else {}
        extra_pnginfo = extra_data.get("extra_pnginfo") if isinstance(extra_data.get("extra_pnginfo"), dict) else {}
        if not is_external and isinstance(extra_pnginfo.get("studio_meta"), dict):
            return dict(extra_pnginfo["studio_meta"])

        lookup = native_workflow_prefs.build_workflow_lookup_index(repo, owner, drive_account_id=drive_account_id)
        resolved_drive_acc = lookup.get("drive_account_id")
        origin = "external" if is_external else "canvas"
        matched_key: str | None = None
        matched_title: str | None = None
        matched_canvas_path: str | None = None

        if origin == "canvas":
            wf_chunk = extra_pnginfo.get("workflow")
            if isinstance(wf_chunk, dict) and isinstance(wf_chunk.get("id"), str) and wf_chunk["id"].strip():
                hit = (lookup.get("by_canvas_uuid") or {}).get(wf_chunk["id"].strip().lower())
                if isinstance(hit, dict) and hit.get("workflow_key"):
                    matched_key = hit["workflow_key"]
                    matched_title = hit.get("workflow_title")
                    matched_canvas_path = hit.get("canvas_path")

        if matched_key is None:
            fp = native_api.workflow_switch_fingerprint(graph)
            if fp:
                hit = (lookup.get("by_api_fingerprint") or {}).get(fp)
                if isinstance(hit, dict) and hit.get("workflow_key"):
                    matched_key = hit["workflow_key"]
                    matched_title = hit.get("workflow_title")
                    if origin == "canvas":
                        matched_canvas_path = hit.get("canvas_path")

        if matched_key is None:
            try:
                from .gpu.workflow_lint import extract_workflow_fingerprint

                recipe = extract_workflow_fingerprint(graph)
                rd = recipe.get("digest") if isinstance(recipe, dict) else None
                if isinstance(rd, str) and rd:
                    hit = (lookup.get("by_recipe_digest") or {}).get(rd)
                    if isinstance(hit, dict) and hit.get("workflow_key"):
                        matched_key = hit["workflow_key"]
                        matched_title = hit.get("workflow_title")
                        if origin == "canvas":
                            matched_canvas_path = hit.get("canvas_path")
            except Exception:
                pass

        if origin == "canvas" and matched_canvas_path:
            # Capture the latest canvas run's compiled API graph WITHOUT overwriting user's bound API
            native_workflow_prefs.save_captured_canvas_api(
                repo, owner, matched_canvas_path, graph, drive_account_id=resolved_drive_acc
            )

        return {
            "workflow_key": matched_key,
            "workflow_title": matched_title,
            "origin": origin,
            **({"api_key_name": api_key_name} if api_key_name else {}),
        }

    async def http(
        self, request, lease, scope, receive, send,
        *, key=None, path=None, file=None, payload=None, payload_rewritten=False, local=False, cors_headers=None,
        prompt_fingerprint=None, auto_free_on_switch=False, prompt_attribution=None,
    ):
        cors_headers = cors_headers or {}
        repo = self.studio_app.state.repo
        transport = await native.backend_target_async(repo, lease["owner_id"], lease, self.studio_app)
        url, base, auth = self.target(scope, backend=(transport.base_url, transport.headers))
        if key:
            url = base + quote(path, safe="/")
            if file:
                url += "?" + urlencode(dict(zip(("filename", "subfolder", "type"), file)))
        headers = clean_headers(httpx.Headers(scope["headers"]), request=True)
        # Strip client Origin/Referer before adding upstream Origin, and rewrite Python-urllib
        # User-Agent which Cloudflare Browser Integrity Check blocks with 403 error code 1010.
        headers = [
            (k, "colab-gpu-studio-proxy/1.0" if k.lower() == "user-agent" and "python-urllib" in v.lower() else v)
            for k, v in headers
            if k.lower() not in {"origin", "referer"}
        ]
        headers += list(auth.items()) + [("Origin", base)]
        norm_http_path = _normalized_gateway_path(scope)
        normalized_internal = (norm_http_path.removeprefix("/api") if norm_http_path.startswith("/api/") else norm_http_path).rstrip("/") or "/"
        path = path or normalized_internal
        mutating = request.method not in {"GET", "HEAD", "OPTIONS"} or (
            request.method == "GET" and path in {"/manager/reboot", "/v2/manager/reboot", "/manager/queue/start"}
        )
        if payload is not None:
            if payload_rewritten:
                headers = [(k, v) for k, v in headers if k.lower() not in {"content-length", "content-type", "content-encoding"}]
                headers.append(("Content-Type", "application/json"))
            else:
                headers = [(k, v) for k, v in headers if k.lower() not in {"content-length"}]
        if key:
            headers = [(k, v) for k, v in headers if k.lower() != "accept-encoding"]
            headers.append(("Accept-Encoding", "identity"))
        stop_heartbeat = asyncio.Event()
        write_id = uuid.uuid4().hex if mutating else None

        async def activity():
            while not stop_heartbeat.is_set():
                try:
                    await asyncio.wait_for(stop_heartbeat.wait(), 10)
                except TimeoutError:
                    await asyncio.to_thread(native.update_write, repo, lease, write_id)
        if transport.entry:
            transport.entry.active_streams += 1
        try:
            if mutating:
                await asyncio.to_thread(
                    native.begin_write, repo, lease,
                    allow_stopping=normalized_internal in {"/interrupt", "/queue"},
                    write_id=write_id,
                )
        except BaseException:
            if transport.entry:
                transport.entry.active_streams -= 1
            raise
        heartbeat = asyncio.create_task(activity()) if mutating else None
        downstream_started = False
        reservation = None
        prompt_submitted = False
        try:
            client = self.http_client()
            if key and mutating:
                reservation = await self.reserve_prompt(client, base, auth, repo, key, lease)
            if local:
                channel = native_model_api.headers(base, auth, lease, repo=repo)
                if request.method == "POST":
                    parsed_prompt_body = json.loads(payload)
                    from .gpu import native_presets
                    auto_explicit = native_presets.explicit_dependencies_for_graph(
                        parsed_prompt_body.get("prompt") if isinstance(parsed_prompt_body, dict) else None
                    )
                    task = await native_model_api.start(client, base, channel, repo, lease, parsed_prompt_body, auto_explicit, visual=False)
                    last_res_refresh = time.monotonic()
                    while True:
                        if await request.is_disconnected():
                            # The shared download can still be used by other requests. This prompt has never been sent.
                            return
                        if reservation and time.monotonic() - last_res_refresh >= 45:
                            await asyncio.to_thread(native_api.refresh_reservation, repo.store, key, lease, reservation)
                            last_res_refresh = time.monotonic()
                        state = await native_model_api.rpc(client, "GET", base, channel, "/prepare/" + task["id"])
                        if state["state"] != "preparing":
                            break
                        await asyncio.sleep(1)
                    if state["state"] != "ready":
                        from .gpu.native_models import model_problem

                        failures = [r for r in state["models"] if r["state"] != "ready"]
                        message = state.get("message") or "、".join(
                            f"{r['category']}/{r['name']} · {r.get('error') or r['state']}" for r in failures
                        )[:3000]
                        problem = {**model_problem(message), "models": state["models"]}
                        return await JSONResponse(problem, status_code=422, headers=cors_headers)(scope, receive, send)
                    if await request.is_disconnected():
                        return
                    fresh = await asyncio.to_thread(native.active_lease, repo, lease["owner_id"])
                    if (not fresh or fresh["id"] != lease["id"] or not fresh.get("native_ready")
                            or native_lease_rules.restart_active(fresh)):
                        raise APIError("NATIVE_SESSION_CHANGED", "模型准备期间原生会话已改变，请重新提交", 409)
                    await self.check_stopping(repo, fresh, lease["owner_id"])
                    if key:
                        await asyncio.to_thread(native_api.live_key, repo.store, key)
                    headers.extend([("X-Studio-Model-Channel", channel["X-Studio-Model-Channel"]),
                                    ("X-Studio-Model-Prepared", task["id"])])
                else:
                    context = await asyncio.to_thread(native_model_api.runtime_context, repo, lease, credentials=False)
                    await native_model_api.rpc(client, "POST", base, channel, "/catalog", body=context)
            if auto_free_on_switch and prompt_fingerprint and request.method == "POST" and normalized_internal == "/prompt":
                freed = await self._maybe_auto_free_on_workflow_switch(client, base, auth, lease, prompt_fingerprint)
                if freed:
                    from . import native_routes
                    native_routes.invalidate_telemetry_cache(lease.get("owner_id"), lease.get("instance_id"))
            retryable = (not mutating and request.method in {"GET", "HEAD"}
                         and request.headers.get("content-length", "0") == "0"
                         and "transfer-encoding" not in request.headers)
            for attempt in range(3 if retryable else 1):
                req = client.build_request(request.method, httpx.URL(url), headers=headers,
                                           content=payload if payload is not None else None if retryable else request.stream(),
                                           timeout=45 if key else httpx.USE_CLIENT_DEFAULT)
                # The pool must never replay upstream cookies on another browser request.
                req.headers.pop("cookie", None)
                try:
                    response = await client.send(req, stream=True)
                except httpx.TransportError:
                    await asyncio.to_thread(self._note_upstream_failure, repo, lease)
                    if not retryable or attempt == 2:
                        raise
                    await asyncio.sleep(0.2 * (attempt + 1))
                    continue
                if response.status_code in {502, 503}:
                    await asyncio.to_thread(self._note_upstream_failure, repo, lease)
                elif response.status_code < 500:
                    self._clear_upstream_failures(lease)
                if retryable and response.status_code in {502, 503, 504} and attempt < 2:
                    await response.aclose()
                    await asyncio.sleep(0.2 * (attempt + 1))
                    continue
                break
            try:
                if response.is_redirect:
                    loc = response.headers.get("location", "")
                    if key or "cloudflareaccess.com" in loc.lower():
                        raise APIError("NATIVE_UPSTREAM_UNAVAILABLE", "原生 ComfyUI 返回了意外的重定向", 502)
                if response.is_success:
                    if request.method == "POST" and normalized_internal == "/free":
                        self.reset_workflow_fingerprint(lease.get("id"))
                    elif request.method == "POST" and normalized_internal == "/prompt" and prompt_fingerprint:
                        self.record_workflow_fingerprint(lease.get("id"), prompt_fingerprint)
                    elif request.method == "GET" and normalized_internal == "/view":
                        viewed_file = file if native_api.is_native_output_image(file) else native_api.extract_view_output_image(
                            scope.get("query_string", b"").decode("ascii", errors="ignore")
                        )
                        if viewed_file is not None:
                            try:
                                await asyncio.to_thread(
                                    native_api.record_native_output_files,
                                    repo.store,
                                    lease["owner_id"],
                                    lease,
                                    [viewed_file],
                                )
                            except Exception:  # noqa: BLE001 - never break image streaming on stats failure
                                pass
                if key and response.is_success and (reservation or path.startswith("/history/")):
                    data = await self.read_upstream_json(response)
                    if reservation:
                        prompt_id = data.get("prompt_id")
                        if not isinstance(prompt_id, str) or not native_api.PROMPT_ID.fullmatch(prompt_id):
                            raise APIError("NATIVE_UPSTREAM_UNAVAILABLE", "ComfyUI 未返回有效任务 ID", 502)
                        prompt_submitted = True
                        await asyncio.to_thread(native_api.finish_submission, repo.store, key, lease, reservation, prompt_id)
                        reservation = None
                        if isinstance(prompt_attribution, dict):
                            try:
                                from .gpu import native_output_attribution

                                await asyncio.to_thread(
                                    native_output_attribution.record_prompt_attribution,
                                    repo.store,
                                    lease["owner_id"],
                                    prompt_id,
                                    workflow_key=prompt_attribution.get("workflow_key"),
                                    workflow_title=prompt_attribution.get("workflow_title"),
                                    origin=str(prompt_attribution.get("origin") or "external"),
                                    api_key_name=prompt_attribution.get("api_key_name"),
                                    lease_id=lease.get("id"),
                                )
                            except Exception:
                                pass
                    else:
                        prompt_id = path.rsplit("/", 1)[1]
                        item = data.get(prompt_id)
                        await asyncio.to_thread(native_api.register_outputs, repo.store, key, lease, item)
                        try:
                            from .gpu import native_output_attribution

                            pairs = native_output_attribution.extract_history_output_pairs(item)
                            if pairs:
                                await asyncio.to_thread(
                                    native_output_attribution.record_prompt_outputs,
                                    repo.store,
                                    lease["owner_id"],
                                    prompt_id,
                                    pairs,
                                    lease_id=lease.get("id"),
                                )
                                await asyncio.to_thread(native.sync_output_completions, repo, lease)
                        except Exception:
                            pass
                        data = {prompt_id: item} if item is not None else {}
                    return await JSONResponse(
                        data, status_code=response.status_code, headers={"Cache-Control": "no-store", **cors_headers}
                    )(scope, receive, send)
                if not key and response.status_code == 200:
                    resp_ct = (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                    raw_cl_hdr = response.headers.get("content-length")
                    try:
                        resp_cl = int(raw_cl_hdr) if raw_cl_hdr is not None else None
                    except ValueError:
                        resp_cl = None
                    is_json_response = "json" in resp_ct
                    within_cap = resp_cl is None or (0 <= resp_cl <= 16 * 1024**2)
                    is_prompt_post = request.method == "POST" and normalized_internal == "/prompt" and isinstance(prompt_attribution, dict)
                    is_single_history_get = (
                        request.method == "GET"
                        and normalized_internal.startswith("/history/")
                        and len(normalized_internal.split("/")) == 3
                    )
                    if is_json_response and within_cap and (is_prompt_post or is_single_history_get):
                        buf = bytearray()
                        overflowed = False
                        async for chunk in response.aiter_bytes():
                            if len(buf) + len(chunk) > 16 * 1024**2:
                                overflowed = True
                                buf.extend(chunk)
                                break
                            buf.extend(chunk)
                        if not overflowed:
                            raw_body = bytes(buf)
                            try:
                                data = json.loads(raw_body)
                                if isinstance(data, dict):
                                    from .gpu import native_output_attribution

                                    if is_prompt_post:
                                        pid = data.get("prompt_id")
                                        if isinstance(pid, str) and native_api.PROMPT_ID.fullmatch(pid):
                                            await asyncio.to_thread(
                                                native_output_attribution.record_prompt_attribution,
                                                repo.store,
                                                lease["owner_id"],
                                                pid,
                                                workflow_key=prompt_attribution.get("workflow_key"),
                                                workflow_title=prompt_attribution.get("workflow_title"),
                                                origin=str(prompt_attribution.get("origin") or "canvas"),
                                                api_key_name=prompt_attribution.get("api_key_name"),
                                                lease_id=lease.get("id"),
                                            )
                                    else:
                                        pid = normalized_internal.rsplit("/", 1)[1]
                                        pairs = native_output_attribution.extract_history_output_pairs(data.get(pid))
                                        if pairs:
                                            await asyncio.to_thread(
                                                native_output_attribution.record_prompt_outputs,
                                                repo.store,
                                                lease["owner_id"],
                                                pid,
                                                pairs,
                                                lease_id=lease.get("id"),
                                            )
                                            await asyncio.to_thread(native.sync_output_completions, repo, lease)
                            except Exception:
                                pass
                            cleaned = [
                                (k, v) for k, v in clean_headers(response.headers)
                                if k.lower() not in {"content-length", "content-encoding"}
                            ]
                            cleaned += [("X-Content-Type-Options", "nosniff"), ("Cache-Control", "no-store")]
                            for ck, cv in cors_headers.items():
                                cleaned.append((ck, cv))
                            resp_obj = Response(content=raw_body, status_code=response.status_code)
                            cleaned.append(("Content-Length", str(len(raw_body))))
                            resp_obj.raw_headers = [(k.lower().encode("latin1"), _header_bytes(k, v)) for k, v in cleaned]
                            downstream_started = True
                            return await resp_obj(scope, receive, send)
                        # Overflowed >16 MiB: stream buffered prefix + remainder without attribution.
                        prefix_bytes = bytes(buf)

                        async def _stream_rest():
                            yield prefix_bytes
                            async for rest_chunk in response.aiter_bytes():
                                yield rest_chunk

                        cleaned = [
                            (k, v) for k, v in clean_headers(response.headers)
                            if k.lower() not in {"content-length", "content-encoding"}
                        ]
                        cleaned += [("X-Content-Type-Options", "nosniff"), ("Cache-Control", "no-store")]
                        for ck, cv in cors_headers.items():
                            cleaned.append((ck, cv))
                        downstream = StreamingResponse(_stream_rest(), status_code=response.status_code)
                        downstream.raw_headers = [(k.lower().encode("latin1"), _header_bytes(k, v)) for k, v in cleaned]
                        downstream_started = True
                        return await downstream(scope, receive, send)
                response_headers = clean_headers(response.headers)
                public_origin = (native_config.public_url(repo, lease["owner_id"]) or settings.site_url).rstrip("/")
                base_host = urlsplit(base).netloc
                public_host = urlsplit(public_origin).netloc

                def _rewrite_location(val: str) -> str:
                    rewritten = val.replace(base, public_origin)
                    if base_host and public_host and base_host in rewritten:
                        rewritten = rewritten.replace(base_host, public_host)
                    return rewritten

                response_headers = [(k, _rewrite_location(v) if k.lower() == "location" else v)
                                    for k, v in response_headers]
                response_headers += [("X-Content-Type-Options", "nosniff"), ("Cache-Control", "no-store")]
                for ck, cv in cors_headers.items():
                    response_headers.append((ck, cv))
                downstream = StreamingResponse(response.aiter_raw(), status_code=response.status_code)
                downstream.raw_headers = [(k.lower().encode("latin1"), _header_bytes(k, v)) for k, v in response_headers]
                downstream_started = True
                await downstream(scope, receive, send)
            finally:
                await response.aclose()
        except httpx.HTTPError:
            # Never include backend URLs/service credentials in browser-visible errors.
            if not downstream_started:
                await JSONResponse(
                    {"error": "NATIVE_UPSTREAM_UNAVAILABLE"}, status_code=502, headers=cors_headers
                )(scope, receive, send)
        finally:
            if transport.entry:
                transport.entry.active_streams -= 1
            stop_heartbeat.set()
            try:
                if heartbeat:
                    try:
                        await heartbeat
                    finally:
                        await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)
            finally:
                if reservation and not prompt_submitted:
                    try:
                        await asyncio.to_thread(native_api.finish_submission, repo.store, key, lease, reservation)
                    except Exception:
                        pass

    @staticmethod
    async def read_upstream_json(response):
        try:
            data = json.loads(await response.aread())
            if not isinstance(data, dict):
                raise ValueError
            return data
        except (ValueError, RecursionError) as exc:
            raise APIError("NATIVE_UPSTREAM_UNAVAILABLE", "原生 ComfyUI 返回了无效响应", 502) from exc

    async def reserve_prompt(self, client, base, auth, repo, key, lease):
        reservation = await asyncio.to_thread(native_api.reserve, repo.store, key, lease)
        if reservation:
            return reservation
        current = await asyncio.to_thread(native_api.live_key, repo.store, key)
        request = client.build_request("GET", base + "/queue", headers=auth, timeout=8)
        request.headers.pop("cookie", None)
        response = await client.send(request)
        if not response.is_success:
            raise APIError("NATIVE_UPSTREAM_UNAVAILABLE", "暂时无法检查 ComfyUI 队列", 502)
        data = await self.read_upstream_json(response)
        queues = [data.get(name) for name in ("queue_running", "queue_pending")]
        if any(not isinstance(queue, list) for queue in queues):
            raise APIError("NATIVE_UPSTREAM_UNAVAILABLE", "暂时无法检查 ComfyUI 队列", 502)
        queued = {entry[1] for queue in queues for entry in queue
                  if isinstance(entry, list) and len(entry) > 1 and isinstance(entry[1], str)}
        observed = {ident: entry["prompt"] for ident, entry in current.get("active", {}).items()
                    if entry.get("prompt") and entry["prompt"] not in queued}
        reservation = await asyncio.to_thread(native_api.reserve, repo.store, key, lease, observed)
        if not reservation:
            raise APIError("NATIVE_API_CONCURRENCY", "已达到此 Key 的并行任务上限，请等待任务完成", 429)
        return reservation

    async def websocket(self, scope, receive, send, *, route_token: str | None = None):
        ws = WebSocket(scope, receive, send)
        close_code = 1000
        try:
            repo = self.studio_app.state.repo
            native_url = native_config.public_url(repo)
            owner = await asyncio.to_thread(identity, ws.headers, ws.cookies, native_url=native_url, store=repo.store)
            if owner:
                check_origin(ws.headers, native_url=native_url)
            else:
                if ws.headers.get("authorization", "").strip():
                    close_code = 1008
                    return await ws.close(code=1008)
                if not is_native_weak_allowed(scope["path"], scope.get("raw_path"), websocket=True):
                    close_code = 1008
                    return await ws.close(code=1008)
                owner, _, _ = await asyncio.to_thread(
                    self._resolve_weak_access, repo, scope, ws.headers, route_token
                )
            lease = await asyncio.to_thread(native.active_lease, repo, owner) if owner else None
            if not lease or not lease.get("native_ready"):
                close_code = 1008
                return await ws.close(code=1008)
            transport = await native.backend_target_async(repo, lease["owner_id"], lease, self.studio_app)
            url, base, auth = self.target(scope, backend=(transport.base_url, transport.headers))
            headers = clean_headers(httpx.Headers(scope["headers"]), request=True)
            headers = [(k, v) for k, v in headers if k.lower() not in {"origin", "referer"}]
            headers += list(auth.items())
            protocols = scope.get("subprotocols") or None
            from .net_proxy import resolve_outbound_proxy

            ws_proxy = (
                None
                if transport.mode == native.SSH
                else resolve_outbound_proxy("default", target_url=url)
            )
            async with connect(
                re.sub(r"^http", "ws", url, count=1),
                origin=base,
                additional_headers=headers,
                subprotocols=protocols,
                max_size=32 * 1024 * 1024,
                compression=None,
                open_timeout=15,
                ping_timeout=90 if transport.mode == native.SSH else 20,
                proxy=ws_proxy,
            ) as upstream:
                await ws.accept(subprotocol=upstream.subprotocol)

                async def browser_to_upstream():
                    while True:
                        message = await ws.receive()
                        if message["type"] == "websocket.disconnect":
                            return
                        data_bytes = message.get("bytes")
                        if data_bytes is not None:
                            await upstream.send(data_bytes)
                        else:
                            text_data = message.get("text")
                            if text_data is not None:
                                await upstream.send(text_data)

                async def upstream_to_browser():
                    async for message in upstream:
                        if isinstance(message, bytes):
                            await ws.send_bytes(message)
                        else:
                            await ws.send_text(message)
                tasks = [asyncio.create_task(browser_to_upstream()), asyncio.create_task(upstream_to_browser())]
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        except (APIError, OSError, TimeoutError, ConnectionClosed, InvalidHandshake, WebSocketDisconnect) as exc:
            close_code = 1008 if isinstance(exc, APIError) else (1000 if isinstance(exc, WebSocketDisconnect) else 1011)
            if ws.application_state.name == "CONNECTING":
                try:
                    await ws.close(code=1008)
                except Exception:
                    pass
        except Exception:
            close_code = 1011
            raise
        finally:
            if ws.application_state.name != "DISCONNECTED":
                try:
                    await ws.close(code=close_code)
                except Exception:
                    pass


def get_native_gateway(studio_app) -> NativeGateway:
    gateway = getattr(studio_app.state, "_native_gateway", None)
    if gateway is None:
        gateway = NativeGateway(studio_app)
        studio_app.state._native_gateway = gateway
    return gateway


async def dispatch_native_scope(studio_app, scope, receive, send, *, dedicated_port: bool = False) -> bool:
    repo = getattr(studio_app.state, "repo", None)
    matched = match_gateway_route(
        scope,
        kind="native",
        dedicated_host_url=native_config.public_url(repo),
        dedicated_port=dedicated_port,
    )
    if matched is None:
        return False
    gateway = get_native_gateway(studio_app)
    await gateway.handle(
        matched["scope"], receive, send, entry=matched["entry"], route_token=matched["route_token"]
    )
    return True


class NativeHostMiddleware:
    def __init__(self, app, studio_app):
        self.app = app
        self.studio_app = studio_app

    @property
    def _http_client(self):
        gateway = getattr(self.studio_app.state, "_native_gateway", None)
        return gateway._http_client if gateway is not None else None

    @_http_client.setter
    def _http_client(self, value):
        gateway = getattr(self.studio_app.state, "_native_gateway", None)
        if gateway is not None:
            gateway._http_client = value

    def http_client(self):
        return get_native_gateway(self.studio_app).http_client()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            try:
                return await self.app(scope, receive, send)
            finally:
                gateway = getattr(self.studio_app.state, "_native_gateway", None)
                if gateway is not None:
                    await gateway.close()
                fg_gateway = getattr(self.studio_app.state, "_fizgig_gateway", None)
                if fg_gateway is not None:
                    await fg_gateway.close()
        if scope["type"] in {"http", "websocket"}:
            path = _normalized_gateway_path(scope)
            if path == "/_internal/native-ssh" or path.startswith("/_internal/native-ssh/"):
                if scope["type"] == "websocket":
                    return await WebSocket(scope, receive, send).close(code=1008)
                return await Response(status_code=404)(scope, receive, send)
            handled = await dispatch_native_scope(self.studio_app, scope, receive, send, dedicated_port=False)
            if handled:
                return
            if scope["type"] == "http":
                from .fizgig_proxy import dispatch_fizgig_scope

                fg_handled = await dispatch_fizgig_scope(self.studio_app, scope, receive, send, dedicated_port=False)
                if fg_handled:
                    return
        return await self.app(scope, receive, send)
