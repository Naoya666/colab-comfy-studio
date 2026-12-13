"""Tests for native ComfyUI manual memory/cache clearing and API workflow-switch auto-free."""

from __future__ import annotations

import json

import httpx
import pytest
from app import native_api, native_proxy, native_routes
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu import native
from app.gpu.repository import Repository
from app.native_proxy import NativeHostMiddleware, get_native_gateway
from app.native_routes import router
from app.security import sign_session
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.testclient import TestClient

ADMIN = {"Authorization": "Bearer studio-admin"}

WORKFLOW_SDXL_A = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl_a.safetensors"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat in rain", "clip": ["1", 1]}},
    "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "seed": 111}},
}
WORKFLOW_SDXL_A_DIFF_PROMPT = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl_a.safetensors"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a dog on beach", "clip": ["1", 1]}},
    "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "seed": 999}},
}
WORKFLOW_SDXL_B_DIFF_CKPT = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl_b.safetensors"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a dog on beach", "clip": ["1", 1]}},
    "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "seed": 999}},
}
WORKFLOW_FLUX = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux_dev.safetensors", "weight_dtype": "fp8_e4m3fn"}},
    "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": "t5xxl.safetensors", "clip_name2": "clip_l.safetensors"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "cyberpunk street", "clip": ["2", 0]}},
}


@pytest.fixture
def native_server(monkeypatch):
    monkeypatch.setattr(settings, "studio_api_token", "studio-admin")
    monkeypatch.setattr(settings, "session_secret", "test-session-secret")
    monkeypatch.setattr(settings, "native_comfy_url", "https://comfy.example.test")
    monkeypatch.setattr(settings, "site_url", "https://studio.example.test")
    monkeypatch.setattr(native, "backend", lambda: ("https://internal.example.test", {"CF-Access-Client-Id": "id"}))
    monkeypatch.setattr(native_routes, "_FREE_MEMORY_SETTLE_DELAYS", ())
    monkeypatch.setattr(native_proxy, "_AUTO_FREE_SETTLE_SECONDS", 0)
    native_routes.invalidate_telemetry_cache()

    app = FastAPI()
    app.include_router(router)
    app.add_middleware(NativeHostMiddleware, studio_app=app)
    store = Store("sqlite:///:memory:")
    app.state.repo = Repository(store)
    lease = app.state.repo.create(
        "leases",
        "owner",
        {
            "state": "idle",
            "native_ready": True,
            "native_comfy": True,
            "instance_id": "inst-native-mem",
            "account_id": "acc-1",
            "native_model_storage": {"model_storage_mode": "local", "cache_gb": 20, "cache_max_age_minutes": 60},
        },
        record_id="lease-native-mem",
    )

    @app.exception_handler(APIError)
    async def api_error(request, exc):
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)

    try:
        with TestClient(app, base_url=settings.site_url) as client:
            yield client, app, app.state.repo, lease
    finally:
        native_routes.invalidate_telemetry_cache()
        store.engine.dispose()


class _JsonStream(httpx.AsyncByteStream):
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode()

    async def __aiter__(self):
        yield self._raw


def _make_trusted_key(client):
    resp = client.post(
        "/api/gpu/native/api-keys",
        headers=ADMIN,
        json={"name": "sillytavern", "mode": "trusted", "auto_start": False},
    )
    assert resp.status_code == 201
    token = resp.json()["data"]["token"]
    return {"Authorization": f"Bearer {token}"}


def test_workflow_switch_fingerprint_behavior():
    fp_a1 = native_api.workflow_switch_fingerprint({"prompt": WORKFLOW_SDXL_A})
    fp_a2 = native_api.workflow_switch_fingerprint({"prompt": WORKFLOW_SDXL_A_DIFF_PROMPT})
    fp_b = native_api.workflow_switch_fingerprint({"prompt": WORKFLOW_SDXL_B_DIFF_CKPT})
    fp_flux = native_api.workflow_switch_fingerprint({"prompt": WORKFLOW_FLUX})

    assert fp_a1 is not None
    assert fp_a1 == fp_a2
    assert fp_a1 != fp_b
    assert fp_a1 != fp_flux
    assert fp_b != fp_flux
    assert native_api.workflow_switch_fingerprint({"prompt": {}}) is None


def test_manual_free_memory_endpoint_idle_and_busy_and_errors(native_server, monkeypatch):
    client, app, repo, lease = native_server

    # Input validation
    assert client.post("/api/gpu/native/free-memory", headers=ADMIN, json={"bad": True}).status_code == 422
    assert client.post(
        "/api/gpu/native/free-memory",
        headers=ADMIN,
        json={"unload_models": False, "free_memory": False},
    ).status_code == 422

    # Not ready -> 409
    repo.update("leases", lease["id"], {"native_ready": False}, "owner")
    assert client.post("/api/gpu/native/free-memory", headers=ADMIN).status_code == 409
    repo.update("leases", lease["id"], {"native_ready": True}, "owner")

    # Idle queue: before shows high VRAM/RAM, after /free drops both
    freed_flag = {"done": False, "queue_running": []}
    seen_free_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/free" and request.method == "POST":
            body = json.loads(request.content.decode())
            seen_free_payloads.append(body)
            freed_flag["done"] = True
            return httpx.Response(200)
        if request.url.path == "/system_stats":
            vram_used = 1 * 1024**3 if freed_flag["done"] else 14 * 1024**3
            ram_used = 3 * 1024**3 if freed_flag["done"] else 11 * 1024**3
            return httpx.Response(
                200,
                json={
                    "system": {"ram_total": 32 * 1024**3, "ram_free": 32 * 1024**3 - ram_used},
                    "devices": [
                        {
                            "name": "NVIDIA L4",
                            "type": "cuda",
                            "vram_total": 24 * 1024**3,
                            "vram_free": 24 * 1024**3 - vram_used,
                        }
                    ],
                },
            )
        if request.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": freed_flag["queue_running"], "queue_pending": []})
        if request.url.path == "/studio_native/state":
            return httpx.Response(200, json={"busy": bool(freed_flag["queue_running"]), "disk_free_bytes": 80 * 1024**3})
        return httpx.Response(404)

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **kw: orig_client(*a, transport=httpx.MockTransport(handler), **kw),
    )

    gw = get_native_gateway(app)
    gw.record_workflow_fingerprint(lease["id"], "fp-old")

    resp = client.post("/api/gpu/native/free-memory", headers=ADMIN)
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    assert data["ok"] is True
    assert data["deferred_by_queue"] is False
    assert data["vram_freed_bytes"] == 13 * 1024**3
    assert data["ram_freed_bytes"] == 8 * 1024**3
    assert data["after"]["vram_used_bytes"] == 1 * 1024**3
    assert data["after"]["ram_used_bytes"] == 3 * 1024**3
    assert seen_free_payloads == [{"unload_models": True, "free_memory": True}]
    assert lease["id"] not in gw._last_prompt_fingerprints

    # Busy queue -> deferred_by_queue is True
    freed_flag["done"] = False
    freed_flag["queue_running"] = [["p-running"]]
    resp_busy = client.post("/api/gpu/native/free-memory", headers=ADMIN, json={"unload_models": True, "free_memory": True})
    assert resp_busy.status_code == 200
    assert resp_busy.json()["data"]["deferred_by_queue"] is True


def test_api_auto_free_on_workflow_switch(native_server, monkeypatch):
    client, app, repo, lease = native_server
    key_auth = _make_trusted_key(client)
    comfy = settings.native_comfy_url

    # Default policy has auto_free_on_workflow_switch=False
    initial = client.get("/api/gpu/native/api-settings", headers=ADMIN).json()["data"]["policy"]
    assert initial["auto_free_on_workflow_switch"] is False

    # Invalid boolean rejected
    assert client.put(
        "/api/gpu/native/api-settings",
        headers=ADMIN,
        json={"auto_free_on_workflow_switch": "yes"},
    ).status_code == 422

    calls = []
    queue_state = {"running": [], "pending": []}
    prompt_seq = {"n": 0}

    monkeypatch.setattr(native, "model_channel", lambda lease_id: "trusted-runtime-channel")

    async def upstream(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/studio_native/models/prepare":
            return httpx.Response(202, json={"id": "prep-1"})
        if req.url.path == "/studio_native/models/prepare/prep-1":
            return httpx.Response(200, json={"state": "ready", "models": []})
        calls.append((req.method, req.url.path))
        if req.url.path == "/queue":
            return httpx.Response(
                200,
                json={"queue_running": queue_state["running"], "queue_pending": queue_state["pending"]},
            )
        if req.url.path == "/free":
            body = json.loads(await req.aread())
            assert body == {"unload_models": True, "free_memory": True}
            return httpx.Response(200)
        if req.url.path == "/prompt":
            prompt_seq["n"] += 1
            return httpx.Response(
                200,
                stream=_JsonStream({"prompt_id": f"p-{prompt_seq['n']}"}),
                headers={"Content-Type": "application/json"},
            )
        return httpx.Response(404)

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        native_proxy.httpx,
        "AsyncClient",
        lambda **kwargs: orig_client(transport=httpx.MockTransport(upstream), **kwargs),
    )

    # 1. Feature OFF: switching workflows never calls /free
    assert client.post(f"{comfy}/prompt", headers=key_auth, json={"prompt": WORKFLOW_SDXL_A}).status_code == 200
    assert client.post(f"{comfy}/prompt", headers=key_auth, json={"prompt": WORKFLOW_FLUX}).status_code == 200
    assert ("POST", "/free") not in calls

    # 2. Enable feature (use fresh key so concurrency pruning /queue doesn't mix into call log)
    key_auth = _make_trusted_key(client)
    saved = client.put(
        "/api/gpu/native/api-settings",
        headers=ADMIN,
        json={"auto_free_on_workflow_switch": True},
    )
    assert saved.status_code == 200
    assert saved.json()["data"]["auto_free_on_workflow_switch"] is True
    calls.clear()

    # First prompt after enabling -> records fingerprint, no /free
    assert client.post(f"{comfy}/prompt", headers=key_auth, json={"prompt": WORKFLOW_SDXL_A}).status_code == 200
    assert calls == [("POST", "/prompt")]
    calls.clear()

    # Same workflow, different prompt text & seed -> no /free
    assert client.post(f"{comfy}/prompt", headers=key_auth, json={"prompt": WORKFLOW_SDXL_A_DIFF_PROMPT}).status_code == 200
    assert calls == [("POST", "/prompt")]
    calls.clear()

    # Switch checkpoint -> triggers /queue check + /free BEFORE /prompt
    assert client.post(f"{comfy}/prompt", headers=key_auth, json={"prompt": WORKFLOW_SDXL_B_DIFF_CKPT}).status_code == 200
    assert calls == [("GET", "/queue"), ("POST", "/free"), ("POST", "/prompt")]
    calls.clear()

    # Switch to Flux while queue is busy -> checks /queue, skips /free, still submits /prompt
    queue_state["running"] = [["p-busy"]]
    assert client.post(f"{comfy}/prompt", headers=key_auth, json={"prompt": WORKFLOW_FLUX}).status_code == 200
    assert calls == [("GET", "/queue"), ("POST", "/prompt")]
    calls.clear()

    # Native UI (cookie session) runs SDXL A -> records fingerprint without auto-freeing
    queue_state["running"] = []
    cookie_token = sign_session({"uid": "owner", "aud": comfy, "purpose": "native-session", "iat": 1, "exp": 9999999999})
    ui_headers = {"Origin": comfy, "Cookie": f"studio_native={cookie_token}"}
    assert client.post(f"{comfy}/prompt", headers=ui_headers, json={"prompt": WORKFLOW_SDXL_A}).status_code == 200
    assert calls == [("POST", "/prompt")]
    calls.clear()

    # Next API prompt switches from Native UI's SDXL A to Flux -> auto-frees!
    key_auth_2 = _make_trusted_key(client)
    assert client.post(f"{comfy}/prompt", headers=key_auth_2, json={"prompt": WORKFLOW_FLUX}).status_code == 200
    assert calls == [("GET", "/queue"), ("POST", "/free"), ("POST", "/prompt")]
