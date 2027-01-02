"""Private ASGI listener for worker/watchdog Native SSH control requests."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import socket
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from urllib.parse import urlsplit

import httpx

from app.config import settings

from .native_connection import NativeSshSessionRef

log = logging.getLogger(__name__)
ANNOUNCEMENT = ".internal-relay.json"
MAX_BODY = 16 * 1024 * 1024
WINDOW = 30
NONCE_LIMIT = 32768
SIGNED_HEADERS = ("x-studio-internal-ts", "x-studio-internal-nonce", "x-studio-internal-auth")
FORWARDED_HEADERS = {"accept", "content-type", "x-studio-model-channel", "x-studio-restart-id", "x-studio-restart-lease", "x-studio-restart-boot"}
GET_PATHS = re.compile(
    r"(?:system_stats|queue|studio_native/(?:state|plugin-telemetry|sync/completions|models/(?:inventory|prepare/[^/]+))"
    r"|object_info(?:/[^/]+)?|models/[^/]+|(?:v2/)?manager/queue/status"
    r"|api/(?:schema|prefs))"
)
POST_PATHS = re.compile(
    r"(?:studio_native/(?:sync/drain|models/(?:catalog|prepare|restore))|(?:v2/)?manager/reboot|free)"
)


def signature(key, method, raw_path, query, body, ts, nonce):
    message = b"\n".join((
        b"native-ssh-relay:v1", method.encode("ascii"), raw_path, query,
        hashlib.sha256(body).hexdigest().encode(), ts.encode(), nonce.encode(),
    ))
    return hmac.new(key.encode(), message, hashlib.sha256).hexdigest()


class InternalRelayAuth(httpx.Auth):
    requires_request_body = True

    def __init__(self, key=None):
        self.key = settings.encryption_key if key is None else key

    def auth_flow(self, request):
        ts, nonce = str(int(time.time())), secrets.token_hex(16)
        request.headers.update(dict(zip(SIGNED_HEADERS, (ts, nonce, signature(
            self.key, request.method, request.url.raw_path.partition(b"?")[0],
            request.url.query, request.content, ts, nonce,
        )))))
        yield request


@dataclass(frozen=True)
class NativeBackendTarget:
    base_url: str
    headers: dict
    mode: str
    session_ref: NativeSshSessionRef | None = None
    auth: httpx.Auth | None = None
    entry: object | None = None

    def client(self, **kwargs):
        if self.mode == "native_ssh" or self.auth is not None:
            return httpx.Client(auth=self.auth, trust_env=False, follow_redirects=False, **kwargs)
        from ..net_proxy import httpx_proxy_kwargs

        return httpx.Client(
            auth=self.auth,
            follow_redirects=False,
            **httpx_proxy_kwargs("default", target_url=self.base_url, trust_env=False),
            **kwargs,
        )


def docker_environment():
    return os.path.exists("/.dockerenv")


def relay_url():
    if settings.studio_internal_relay_url:
        value = settings.studio_internal_relay_url.rstrip("/")
        parsed = urlsplit(value)
        if parsed.scheme != "http" or not parsed.hostname or parsed.username is not None or parsed.path or parsed.query or parsed.fragment:
            raise ValueError("STUDIO_INTERNAL_RELAY_URL must be an internal HTTP origin")
        return value
    if not settings.studio_internal_relay_port:
        return None
    try:
        data = json.loads((settings.data_dir / ANNOUNCEMENT).read_text())
        return data["docker_url" if docker_environment() else "loopback_url"]
    except (OSError, ValueError, TypeError, KeyError):
        host = "api" if docker_environment() else "127.0.0.1"
        return f"http://{host}:{settings.studio_internal_relay_port}"


def check_local_relay():
    port = settings.studio_internal_relay_port
    ref = NativeSshSessionRef("diagnostic", 0, "diagnostic")
    try:
        with httpx.Client(auth=InternalRelayAuth(), trust_env=False, follow_redirects=False, timeout=2) as client:
            response = client.post(f"http://127.0.0.1:{port}{ref.path}/ensure")
            return response.is_success and response.json().get("error_code") == "NATIVE_SSH_SESSION_CHANGED"
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


def create_relay(manager, key):
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response
    from starlette.routing import Route

    nonces = {}

    async def authenticate(request):
        ts, nonce, auth = (request.headers.get(name, "") for name in SIGNED_HEADERS)
        now = time.time()
        if (not key or not re.fullmatch(r"[0-9]{1,16}", ts) or abs(now - int(ts)) > WINDOW
                or not re.fullmatch(r"[a-f0-9]{32}", nonce) or not re.fullmatch(r"[a-f0-9]{64}", auth)):
            return Response(status_code=401)
        body = bytearray()
        try:
            async with asyncio.timeout(10):
                async for chunk in request.stream():
                    if len(body) + len(chunk) > MAX_BODY:
                        return Response(status_code=413)
                    body.extend(chunk)
        except TimeoutError:
            return Response(status_code=408)
        now = time.time()
        if abs(now - int(ts)) > WINDOW:
            return Response(status_code=401)
        expected = signature(key, request.method, request.scope["raw_path"], request.scope["query_string"], body, ts, nonce)
        if not hmac.compare_digest(auth, expected):
            return Response(status_code=401)
        for pair, expires in list(nonces.items()):
            if expires < now:
                del nonces[pair]
        pair = (ts, nonce)
        if pair in nonces:
            return Response(status_code=401)
        if len(nonces) >= NONCE_LIMIT:
            return Response(status_code=503)
        nonces[pair] = int(ts) + WINDOW
        return bytes(body)

    async def handle(action: str, request: Request):
        body = await authenticate(request)
        if isinstance(body, Response):
            return body
        params = request.path_params
        ref = NativeSshSessionRef(params["lease_id"], params["generation"], params["job_id"])
        if action == "close":
            closed = await manager.close_lease(ref)
            return Response(status_code=204 if closed else 409)
        subpath = params.get("subpath")
        if subpath is not None:
            allowed = {"GET": GET_PATHS, "POST": POST_PATHS}.get(request.method)
            if not allowed or not allowed.fullmatch(subpath) or any(part in {".", ".."} for part in subpath.split("/")):
                return Response(status_code=404)
        result, entry = await manager.ensure_tunnel(ref)
        if action == "ensure":
            return JSONResponse(asdict(result))
        if not entry:
            return JSONResponse(asdict(result), status_code=503)
        base = f"http://127.0.0.1:{entry.local_port}"
        parts = request.scope["raw_path"].split(b"/", 7)
        if len(parts) != 8 or parts[6] != b"proxy":
            return Response(status_code=404)
        raw_path = parts[7]
        query = request.scope["query_string"]
        target = base + "/" + raw_path.decode("ascii") + ("?" + query.decode("ascii") if query else "")
        headers = {name: value for name, value in request.headers.items() if name in FORWARDED_HEADERS}
        headers["origin"] = base
        entry.active_streams += 1
        try:
            client = request.app.state.client
            extensions = None
            if subpath == "studio_native/sync/drain":
                extensions = {"timeout": httpx.Timeout(195.0, connect=10.0).as_dict()}
            upstream = client.build_request(request.method, target, content=body, headers=headers, extensions=extensions)
            upstream.headers.pop("cookie", None)
            response = await client.send(upstream)
        except httpx.HTTPError:
            return JSONResponse({"error_code": "NATIVE_SSH_TRANSIENT"}, status_code=503)
        finally:
            entry.active_streams -= 1
        return Response(response.content, status_code=response.status_code, media_type=response.headers.get("content-type"))

    prefix = "/_internal/native-ssh/{lease_id}/{generation:int}/{job_id}"
    return Starlette(routes=[
        Route(prefix + "/ensure", partial(handle, "ensure"), methods=["POST"]),
        Route(prefix + "/close", partial(handle, "close"), methods=["POST"]),
        Route(prefix + "/proxy/{subpath:path}", partial(handle, "proxy"), methods=["GET", "POST"]),
    ])


@asynccontextmanager
async def listen(manager):
    import uvicorn

    class _RelayServer(uvicorn.Server):
        @contextmanager
        def capture_signals(self):
            yield

    path = settings.data_dir / ANNOUNCEMENT
    port = settings.studio_internal_relay_port
    if not port:
        path.unlink(missing_ok=True)
        yield False
        return
    host = "0.0.0.0" if docker_environment() else "127.0.0.1"
    try:
        listener = socket.create_server((host, port))
    except OSError as exc:
        log.error("Native SSH relay failed to bind %s:%s (%s)", host, port, exc.strerror)
        yield False
        return
    app = create_relay(manager, settings.encryption_key)
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=30) as client:
        app.state.client = client
        server = _RelayServer(uvicorn.Config(app, host=host, port=port, lifespan="off", access_log=False, log_config=None))
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(5):
                while not server.started and not task.done():
                    await asyncio.sleep(0.025)
            if server.started:
                temp = path.with_name(f"{ANNOUNCEMENT}.{os.getpid()}.tmp")
                temp.write_text(json.dumps({
                    "port": port, "docker_url": f"http://api:{port}",
                    "loopback_url": f"http://127.0.0.1:{port}", "started_at": time.time(),
                }))
                temp.replace(path)
            yield server.started
        finally:
            server.should_exit = True
            await asyncio.gather(task, return_exceptions=True)
            listener.close()
            path.unlink(missing_ok=True)
