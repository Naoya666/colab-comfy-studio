"""Comprehensive tests for three-tier API auth, subpaths, dedicated ports, CORS/CSRF, and Native WS/upload/Manager isolation."""

from __future__ import annotations

import asyncio
import json
import signal
import socket
from contextlib import asynccontextmanager

import httpx
import pytest
from app import native_proxy
from app.api_access import is_native_blocked_path
from app.config import settings
from app.db import Store
from app.gpu import native
from app.gpu.repository import Repository
from app.main import app
from app.port_listeners import PortListenerManager
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_native_weak_modes_allow_ws_and_upload_while_blocking_manager(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "site_url", "http://127.0.0.1:8788")
    monkeypatch.setattr(settings, "native_comfy_url", "")
    monkeypatch.setattr(settings, "studio_api_token", "admin-test")
    monkeypatch.setattr(native, "backend", lambda: ("https://internal.example.test", {"CF-Access-Client-Id": "id", "CF-Access-Client-Secret": "sec"}))
    monkeypatch.setattr(native, "model_channel", lambda lease_id: "trusted-runtime-channel")

    store = Store(f"sqlite:///{tmp_path / 'native.db'}")
    monkeypatch.setattr(app.state, "store", store, raising=False)
    repo = Repository(store)

    upstream_calls = []

    class StreamBytes(httpx.AsyncByteStream):
        def __init__(self, data: bytes):
            self.data = data

        async def __aiter__(self):
            yield self.data

    async def upstream(req: httpx.Request):
        assert req.headers["origin"] == "https://internal.example.test"
        body = await req.aread()
        if req.url.path == "/studio_native/models/prepare":
            return httpx.Response(202, json={"id": "prep-1"})
        if req.url.path == "/studio_native/models/prepare/prep-1":
            return httpx.Response(200, json={"state": "ready", "models": []})
        upstream_calls.append((req.method, req.url.raw_path.decode("ascii"), body))
        if req.url.path in {"/prompt", "/api/prompt"}:
            parsed = json.loads(body)
            payload = json.dumps({"prompt_id": "p-weak-1", "client_id": parsed.get("client_id")}).encode()
            return httpx.Response(200, stream=StreamBytes(payload), headers={"Content-Type": "application/json"})
        if req.url.path == "/upload/image":
            return httpx.Response(200, stream=StreamBytes(b'{"name":"ref.png"}'), headers={"Content-Type": "application/json"})
        return httpx.Response(200, stream=StreamBytes(b'{"system":{"os":"linux"}}'), headers={"Content-Type": "application/json"})

    original_client = httpx.AsyncClient
    monkeypatch.setattr(native_proxy.httpx, "AsyncClient", lambda **kw: original_client(transport=httpx.MockTransport(upstream), **kw))

    class FakeUpstreamWS:
        subprotocol = None

        def __init__(self):
            self.q = asyncio.Queue()

        async def send(self, msg):
            await self.q.put(msg)

        def __aiter__(self):
            return self

        async def __anext__(self):
            return await self.q.get()

    ws_targets = []

    @asynccontextmanager
    async def fake_ws_connect(url, **kwargs):
        ws_targets.append(url)
        yield FakeUpstreamWS()

    monkeypatch.setattr(native_proxy, "connect", fake_ws_connect)

    admin_auth = {"Authorization": "Bearer admin-test"}
    settings_url = "/api/gpu/native/api-settings"

    with TestClient(app, base_url="http://127.0.0.1:8788") as client:
        repo.create("leases", "owner", {
            "state": "idle", "native_ready": True, "native_comfy": True, "instance_id": "inst-1",
        })

        # Strict mode rejects subpath without auth
        assert client.get("/comfy/native/system_stats").status_code == 401

        # Enable url_path mode
        current = client.get(settings_url, headers=admin_auth).json()["data"]["policy"]
        saved = client.put(settings_url, headers=admin_auth, json={**current, "auth_mode": "url_path"})
        assert saved.status_code == 200, saved.text
        meta = client.get(settings_url, headers=admin_auth).json()["data"]
        code = meta["path_code"]
        assert code

        # Full generation endpoints work over /comfy/n/<code>: system_stats, upload/image, prompt, view, queue, interrupt, AND WebSocket /ws!
        assert client.get(f"/comfy/n/{code}/system_stats").status_code == 200
        upload = client.post(f"/comfy/n/{code}/upload/image", content=b"PNGDATA", headers={"Content-Type": "application/octet-stream"})
        assert upload.status_code == 200 and upload.json()["name"] == "ref.png"

        prompt_res = client.post(
            f"/comfy/n/{code}/prompt",
            headers={"Origin": "https://st.sakumoyu.com"},
            json={"prompt": {"1": {"class_type": "KSampler", "inputs": {}}}, "client_id": "ws-client-1"},
        )
        assert prompt_res.status_code == 200
        assert prompt_res.json()["client_id"] == "ws-client-1"
        assert prompt_res.headers["access-control-allow-origin"] == "https://st.sakumoyu.com"

        approved = {"1": {"class_type": "KSampler", "inputs": {}}}
        assert client.put(settings_url, headers=admin_auth, json={
            **saved.json()["data"], "weak_workflow_mode": "approved", "weak_workflow": approved,
        }).status_code == 200
        prompt_calls = len(upstream_calls)
        assert client.post(f"/comfy/n/{code}/api/prompt/", json={
            "prompt": {"1": {"class_type": "Example", "inputs": {}}},
        }).status_code == 403
        assert len(upstream_calls) == prompt_calls

        with client.websocket_connect(f"/comfy/n/{code}/ws?clientId=ws-client-1") as ws:
            ws.send_text('{"ping":1}')
            assert ws.receive_text() == '{"ping":1}'
            ws.send_bytes(b"\x01\x02latent")
            assert ws.receive_bytes() == b"\x01\x02latent"
        assert ws_targets[-1] == "wss://internal.example.test/ws?clientId=ws-client-1"

        # Manager, customnode, reboot, and internal endpoints are HARD BLOCKED in weak modes!
        for forbidden in (
            "/manager/queue/status",
            "/v2/manager/queue/install_model",
            "/api/v2/manager/reboot",
            "/customnode/install",
            "/v2/customnode/install",
            "/reboot",
            "/_studio/session",
        ):
            resp = client.post(f"/comfy/n/{code}{forbidden}", json={})
            assert resp.status_code in {403, 404}, f"expected block on {forbidden}, got {resp.status_code}"
        assert not any("manager" in p or "customnode" in p for _, p, _ in upstream_calls)

        # WebSocket on blocked path is rejected too
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"/comfy/n/{code}/manager/ws"):
                pass

        # Enable local_open mode and verify /comfy/native/ws and HTTP work locally without code
        assert client.put(settings_url, headers=admin_auth, json={**current, "auth_mode": "local_open"}).status_code == 200
        assert client.get("/comfy/native/system_stats").status_code == 200
        with client.websocket_connect("/comfy/native/ws?clientId=local-ws") as ws:
            ws.send_text("hello")
            assert ws.receive_text() == "hello"
        # Manager remains blocked in local_open mode too!
        assert client.post("/comfy/native/customnode/install", json={}).status_code == 403


def test_weak_native_path_rejects_ambiguous_representations():
    assert is_native_blocked_path("/files/./image", b"/files/./image")
    assert is_native_blocked_path("/files//image", b"/files//image")
    assert is_native_blocked_path("/files/image", b"/files%2Fimage")
    assert is_native_blocked_path("/files/image", b"/other/image")
    assert not is_native_blocked_path("/files/图像.png", b"/files/%E5%9B%BE%E5%83%8F.png")


@pytest.mark.asyncio
async def test_dedicated_listener_leaves_main_process_signal_handlers_untouched():
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    manager = PortListenerManager(app)
    try:
        await manager.apply("creation", 0)
        assert manager._listeners["creation"].server.started
        assert all(signal.getsignal(sig) == handler for sig, handler in before.items())
    finally:
        await manager.shutdown()


