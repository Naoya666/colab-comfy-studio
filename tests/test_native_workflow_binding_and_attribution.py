"""Tests for unified canvas↔API workflow binding, local persisted API cache,
SillyTavern template export, 3-layer output attribution, auto-cover, and gallery filtering.
"""
from __future__ import annotations

import io
import json
import struct
import time
import zlib

import httpx
import pytest
from app import native_api, native_proxy
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu import (
    native,
    native_output_attribution,
    native_outputs,
    native_workflow_prefs,
    native_workspace,
    native_workspace_cache,
    native_workspace_rules,
)
from app.gpu.repository import Repository
from app.native_outputs_routes import router as outputs_router
from app.native_proxy import NativeHostMiddleware
from app.native_routes import router as native_router
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image
from starlette.testclient import TestClient

ADMIN = {"Authorization": "Bearer studio-admin"}

CANVAS_UUID = "11111111-2222-3333-4444-555555555555"

SAMPLE_CANVAS = {
    "id": CANVAS_UUID,
    "last_node_id": 6,
    "last_link_id": 4,
    "nodes": [
        {"id": 1, "type": "CheckpointLoaderSimple", "widgets_values": ["model.safetensors"]},
        {"id": 2, "type": "CLIPTextEncode", "title": "Positive Prompt", "widgets_values": ["a cat"]},
        {"id": 3, "type": "CLIPTextEncode", "title": "Negative Prompt", "widgets_values": ["blurry"]},
        {"id": 4, "type": "EmptyLatentImage", "widgets_values": [832, 1216, 1]},
        {"id": 5, "type": "KSampler", "widgets_values": [42, "fixed", 20, 7.0, "euler", "normal", 1.0]},
        {"id": 6, "type": "SaveImage", "widgets_values": ["ComfyUI"]},
    ],
    "links": [],
}

SAMPLE_API = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "model.safetensors"}},
    "2": {
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "Positive Prompt"},
        "inputs": {"text": "a cat", "clip": ["1", 1]},
    },
    "3": {
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "Negative Prompt"},
        "inputs": {"text": "blurry", "clip": ["1", 1]},
    },
    "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
    "5": {
        "class_type": "KSampler",
        "inputs": {
            "model": ["1", 0],
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["4", 0],
            "seed": 42,
            "steps": 20,
            "cfg": 7.0,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
        },
    },
    "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "ComfyUI"}},
}

PURE_API_ONLY = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "standalone.safetensors"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "standalone prompt", "clip": ["1", 1]}},
}


def _make_png_with_text(text_chunks: dict[str, str]) -> bytes:
    """Create a valid 4x4 PNG containing specified tEXt chunks."""
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(120, 180, 220)).save(buf, format="PNG")
    raw = buf.getvalue()
    # Insert tEXt chunks right before IEND (last 12 bytes)
    extra = bytearray()
    for key, val in text_chunks.items():
        data = key.encode("latin-1") + b"\x00" + val.encode("utf-8")
        crc = zlib.crc32(b"tEXt" + data) & 0xFFFFFFFF
        extra.extend(struct.pack(">I", len(data)) + b"tEXt" + data + struct.pack(">I", crc))
    return raw[:-12] + bytes(extra) + raw[-12:]


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("NATIVE_COMFY_CONNECTION_MODE", "cloudflare_tunnel")
    monkeypatch.setattr(settings, "studio_api_token", "studio-admin")
    monkeypatch.setattr(settings, "native_comfy_url", "https://comfy.example.test")
    monkeypatch.setattr(settings, "site_url", "https://studio.example.test")
    monkeypatch.setattr(native, "backend", lambda: ("https://internal.example.test", {}))

    app = FastAPI()
    app.include_router(native_router)
    app.include_router(outputs_router)
    app.add_middleware(NativeHostMiddleware, studio_app=app)
    store = Store("sqlite:///:memory:")
    repo = Repository(store)
    app.state.repo = repo

    @app.exception_handler(APIError)
    async def api_error(request, exc):
        return JSONResponse({"error": exc.code, "message": exc.message}, status_code=exc.status)

    # In-memory fake offline Drive store for workflows
    drive_files: dict[tuple[str, str], dict] = {}

    def fake_import_offline(repo_arg, owner_id, *, path, workflow, target="comfy", overwrite=False, account_id=None, drive=None):
        norm = native_workspace_rules.validate_workflow_relpath(path)
        key = (target, norm)
        if key in drive_files and not overwrite:
            raise APIError("WORKFLOW_CONFLICT", "exists", 409)
        drive_files[key] = workflow
        fid = f"fid-{target}-{norm}"
        if target == "warmup":
            native_workflow_prefs.upsert_cached_api_doc(
                repo_arg, owner_id, norm, workflow, file_id=fid, modified_at=time.time(), drive_account_id="acc-1"
            )
        return {
            "mode": "offline",
            "source": target,
            "path": norm,
            "file_id": fid,
            "size_bytes": len(json.dumps(workflow)),
            "drive_account_id": "acc-1",
        }

    def fake_read_content(repo_arg, owner_id, *, source, path, account_id=None, drive=None):
        norm = native_workspace_rules.validate_workflow_relpath(path)
        doc = drive_files.get((source, norm))
        if doc is None:
            raise APIError("WORKSPACE_NOT_FOUND", "not found", 404)
        return {
            "source": source,
            "path": norm,
            "file_id": f"fid-{source}-{norm}",
            "source_origin": "drive",
            "workflow": doc,
            "drive_account_id": "acc-1",
        }

    monkeypatch.setattr(native_workspace, "import_workflow_offline", fake_import_offline)
    monkeypatch.setattr(native_workspace, "read_workflow_content", fake_read_content)
    monkeypatch.setattr(native_workflow_prefs, "resolve_drive_account_id", lambda *a, **kw: "acc-1")

    try:
        with TestClient(app, base_url=settings.site_url) as client:
            yield client, repo, drive_files
    finally:
        store.engine.dispose()


def test_dual_import_bind_cache_drift_and_tavern_export(env):
    client, repo, drive_files = env

    # 1. Dual import: canvas + companion API graph in one call (like importing a ComfyUI PNG)
    resp = client.post(
        "/api/gpu/native/workflows/import",
        headers=ADMIN,
        json={
            "path": "portrait.json",
            "workflow": SAMPLE_CANVAS,
            "api_workflow": SAMPLE_API,
            "bind_api": True,
            "target": "comfy",
            "metadata": {"display_name": "人像画布", "category": "Anima"},
        },
    )
    assert resp.status_code == 201
    data = resp.json()["data"]
    assert data["bound_api_path"] == "portrait.json"
    assert ("comfy", "portrait.json") in drive_files
    assert ("warmup", "portrait.json") in drive_files

    # Verify local SQLite API cache was populated immediately
    cached = native_workflow_prefs.get_cached_api_doc(repo, "owner", "portrait.json", drive_account_id="acc-1")
    assert cached is not None
    assert cached["node_count"] == 6
    assert cached["api_fingerprint"] == native_api.workflow_switch_fingerprint(SAMPLE_API)

    # 2. Enrich overview: bound warmup is folded onto canvas, standalone pure-API stays independent
    raw_overview = {
        "drive_account_id": "acc-1",
        "workflows": {
            "active": [
                {
                    "id": "fid-comfy-portrait.json",
                    "source": "comfy",
                    "path": "portrait.json",
                    "modified_at": time.time() - 5,
                    "node_count": 6,
                    "plugins": [],
                    "plugin_nodes": {},
                    "unresolved_nodes": [],
                    "workflow_uuid": CANVAS_UUID,
                }
            ],
            "archived": [],
            "warmup": [
                {
                    "id": "fid-warmup-portrait.json",
                    "source": "warmup",
                    "path": "portrait.json",
                    "modified_at": time.time(),
                    "node_count": 6,
                    "plugins": [],
                    "plugin_nodes": {},
                    "unresolved_nodes": [],
                },
                {
                    "id": "fid-warmup-pure.json",
                    "source": "warmup",
                    "path": "pure.json",
                    "modified_at": time.time(),
                    "node_count": 2,
                    "plugins": [],
                    "plugin_nodes": {},
                    "unresolved_nodes": [],
                },
            ],
        },
    }
    enriched = native_workflow_prefs.enrich_workspace_overview(raw_overview, repo, "owner")
    canvas_item = enriched["workflows"]["active"][0]
    assert canvas_item["bound_api_path"] == "portrait.json"
    assert canvas_item["bound_api_exists"] is True
    assert canvas_item["bound_api_stale"] is False
    assert canvas_item["api_runnable"] is True

    warmups = {w["path"]: w for w in enriched["workflows"]["warmup"]}
    assert warmups["portrait.json"]["bound_to_canvas_path"] == "portrait.json"
    assert warmups["pure.json"]["bound_to_canvas_path"] is None

    # 3. Drift detection: canvas modified later than bind time -> bound_api_stale=True
    raw_overview["workflows"]["active"][0]["modified_at"] = time.time() + 120
    drifted = native_workflow_prefs.enrich_workspace_overview(raw_overview, repo, "owner")
    assert drifted["workflows"]["active"][0]["bound_api_stale"] is True

    # 4. Quick-Create /create/schema reads bound API from local SQLite cache directly (even if Drive file absent!)
    drive_files.pop(("warmup", "portrait.json"))
    schema_resp = client.get("/api/gpu/native/create/schema?source=comfy&path=portrait.json", headers=ADMIN)
    assert schema_resp.status_code == 200
    schema = schema_resp.json()["data"]
    assert schema["runnable"] is True
    assert schema["source_origin"] == "local_cache"
    assert schema["bound_api_path"] == "portrait.json"
    assert schema["display_name"] == "人像画布"

    # 5. Save fixed prompts on canvas workflow & export SillyTavern template
    fp_resp = client.put(
        "/api/gpu/native/create/fixed-prompts",
        headers=ADMIN,
        json={
            "source": "comfy",
            "path": "portrait.json",
            "fixed_prompts": {
                "positive": {"enabled": True, "prefix": "masterpiece", "suffix": "best quality", "separator": "comma"},
                "negative": {"enabled": False, "text": ""},
            },
        },
    )
    assert fp_resp.status_code == 200

    tavern_resp = client.get("/api/gpu/native/workflows/export-tavern?source=comfy&path=portrait.json", headers=ADMIN)
    assert tavern_resp.status_code == 200
    tavern = tavern_resp.json()["data"]
    assert tavern["filename"] == "portrait.tavern.json"
    assert set(tavern["replaced"]) == {"%prompt%", "%negative_prompt%", "%width%", "%height%", "%seed%"}
    tmpl = tavern["template"]
    assert tmpl["2"]["inputs"]["text"] == "masterpiece, %prompt%, best quality"
    assert tmpl["3"]["inputs"]["text"] == "%negative_prompt%"
    assert tmpl["4"]["inputs"]["width"] == "%width%"
    assert tmpl["4"]["inputs"]["height"] == "%height%"
    assert tmpl["5"]["inputs"]["seed"] == "%seed%"

    # Rendered SillyTavern template produces the EXACT same workflow_switch_fingerprint!
    rendered = json.loads(json.dumps(tmpl))
    rendered["2"]["inputs"]["text"] = "masterpiece, silver hair girl, best quality"
    rendered["3"]["inputs"]["text"] = "lowres"
    rendered["4"]["inputs"]["width"] = 1024
    rendered["4"]["inputs"]["height"] = 1024
    rendered["5"]["inputs"]["seed"] = 999999
    assert native_api.workflow_switch_fingerprint(rendered) == native_api.workflow_switch_fingerprint(SAMPLE_API)

    # 6. Unbind API clears binding cleanly
    unbind_resp = client.delete("/api/gpu/native/workflows/bind-api?canvas_path=portrait.json", headers=ADMIN)
    assert unbind_resp.status_code == 200
    assert unbind_resp.json()["data"]["unbound"] is True
    prefs_after = native_workflow_prefs.load_prefs(repo, "owner", "acc-1")
    assert prefs_after["items"]["comfy:portrait.json"]["bound_api_path"] is None


def test_attribution_auto_cover_external_tavern_and_gallery_filters(env, monkeypatch):
    client, repo, _ = env

    # Seed persisted workspace cache + binding + local API cache
    native_workspace_cache.save_persisted_workspace_cache(
        repo,
        "owner",
        "acc-1",
        keep_history=5,
        overview_payload={
            "drive_account_id": "acc-1",
            "workflows": {
                "active": [
                    {
                        "id": "fid-comfy-portrait.json",
                        "source": "comfy",
                        "path": "portrait.json",
                        "modified_at": 1000.0,
                        "node_count": 6,
                        "workflow_uuid": CANVAS_UUID,
                    }
                ],
                "archived": [],
                "warmup": [],
            },
        },
        workflow_files={},
    )
    native_workflow_prefs.update_prefs(
        repo,
        "owner",
        {"items": [{"source": "comfy", "path": "portrait.json", "display_name": "人像主画布"}]},
        drive_account_id="acc-1",
    )
    native_workflow_prefs.upsert_cached_api_doc(repo, "owner", "portrait.json", SAMPLE_API, drive_account_id="acc-1")
    native_workflow_prefs.set_workflow_api_binding(
        repo, "owner", "portrait.json", api_path="portrait.json", canvas_mtime=1000.0, drive_account_id="acc-1"
    )

    # 1. External (SillyTavern) prompt matches bound canvas workflow via fingerprint,
    #    records origin="external", and MUST NOT auto-assign workflow cover!
    native_output_attribution.record_prompt_attribution(
        repo.store,
        "owner",
        "pid-ext-1",
        workflow_key="comfy:portrait.json",
        workflow_title="人像主画布",
        origin="external",
        api_key_name="SillyTavern",
    )
    native_output_attribution.record_prompt_outputs(repo.store, "owner", "pid-ext-1", [("", "tavern_001.png")])

    items_step1 = [
        {
            "id": "file-ext-1",
            "filename": "tavern_001.png",
            "subfolder": "",
            "path": "tavern_001.png",
            "mime": "image/png",
            "size": 1024,
            "thumbnail_url": "/t1",
            "content_url": "/c1",
        }
    ]
    resolved1 = native_output_attribution.bind_and_resolve_attributions(
        repo, "owner", items_step1, drive_account_id="acc-1"
    )
    assert resolved1["file-ext-1"]["workflow_key"] == "comfy:portrait.json"
    assert resolved1["file-ext-1"]["origin"] == "external"
    # External/SillyTavern output MUST NOT auto-assign cover!
    prefs1 = native_workflow_prefs.load_prefs(repo, "owner", "acc-1")
    assert prefs1["items"]["comfy:portrait.json"]["cover_asset_id"] is None

    # 2. Studio Quick-Create output appears -> auto-assigns cover because workflow has no cover yet!
    native_output_attribution.record_prompt_attribution(
        repo.store,
        "owner",
        "pid-create-1",
        workflow_key="comfy:portrait.json",
        workflow_title="人像主画布",
        origin="create",
    )
    native_output_attribution.record_prompt_outputs(repo.store, "owner", "pid-create-1", [("sub", "create_001.png")])
    items_step2 = [
        *items_step1,
        {
            "id": "file-create-1",
            "filename": "create_001.png",
            "subfolder": "sub",
            "path": "sub/create_001.png",
            "mime": "image/png",
            "size": 2048,
            "thumbnail_url": "/t2",
            "content_url": "/c2",
        },
    ]
    native_output_attribution.bind_and_resolve_attributions(repo, "owner", items_step2, drive_account_id="acc-1")
    prefs2 = native_workflow_prefs.load_prefs(repo, "owner", "acc-1")
    assert prefs2["items"]["comfy:portrait.json"]["cover_asset_id"] == "native:file-create-1"

    # 3. Second create output appears -> MUST NOT overwrite existing cover!
    native_output_attribution.record_relpath_attribution(
        repo.store,
        "owner",
        "create_002.png",
        workflow_key="comfy:portrait.json",
        workflow_title="人像主画布",
        origin="create",
    )
    items_step3 = [
        {
            "id": "file-create-2",
            "filename": "create_002.png",
            "subfolder": "",
            "path": "create_002.png",
            "mime": "image/png",
            "size": 2048,
            "thumbnail_url": "/t3",
            "content_url": "/c3",
        },
        *items_step2,
    ]
    native_output_attribution.bind_and_resolve_attributions(repo, "owner", items_step3, drive_account_id="acc-1")
    prefs3 = native_workflow_prefs.load_prefs(repo, "owner", "acc-1")
    assert prefs3["items"]["comfy:portrait.json"]["cover_asset_id"] == "native:file-create-1"

    # 4. PNG lazy backfill recovers attribution from embedded ComfyUI workflow UUID
    png_bytes = _make_png_with_text({"workflow": json.dumps(SAMPLE_CANVAS)})
    backfilled = native_output_attribution.backfill_attribution_from_png_bytes(
        repo, "owner", "file-old-png", png_bytes, drive_account_id="acc-1"
    )
    assert backfilled is not None
    assert backfilled["workflow_key"] == "comfy:portrait.json"
    assert backfilled["origin"] == "canvas"

    # 5. Gallery API filtering by workflow_key and origin (including hide_external)
    all_fake_items = [
        *items_step3,
        {
            "id": "file-old-png",
            "filename": "old.png",
            "subfolder": "",
            "path": "old.png",
            "mime": "image/png",
            "size": 1000,
            "thumbnail_url": "/t4",
            "content_url": "/c4",
        },
        {
            "id": "file-unassigned",
            "filename": "misc.png",
            "subfolder": "",
            "path": "misc.png",
            "mime": "image/png",
            "size": 1000,
            "thumbnail_url": "/t5",
            "content_url": "/c5",
        },
    ]

    class _DummyStorage:
        _owns_client = False

    monkeypatch.setattr(native_outputs, "_open_drive", lambda *a, **kw: (_DummyStorage(), "acc-1", "drive", False))
    monkeypatch.setattr(native_outputs, "_scan_output_tree", lambda *a, **kw: (all_fake_items, "out-fid", time.time()))

    r_all = client.get("/api/gpu/native/outputs", headers=ADMIN).json()["data"]
    assert r_all["total"] == 5
    assert r_all["origin_counts"] == {"create": 2, "canvas": 1, "external": 1, "unknown": 1}
    assert any(w["workflow_key"] == "comfy:portrait.json" and w["count"] == 4 for w in r_all["workflow_counts"])
    assert any(w["workflow_key"] == "__unassigned__" and w["count"] == 1 for w in r_all["workflow_counts"])

    r_hide_ext = client.get("/api/gpu/native/outputs?origin=hide_external", headers=ADMIN).json()["data"]
    assert r_hide_ext["total"] == 4
    assert all(item["origin"] != "external" for item in r_hide_ext["items"])

    r_only_ext = client.get("/api/gpu/native/outputs?origin=external", headers=ADMIN).json()["data"]
    assert [item["id"] for item in r_only_ext["items"]] == ["file-ext-1"]

    r_multi_no_ext = client.get("/api/gpu/native/outputs?origin=create,canvas,unknown", headers=ADMIN).json()["data"]
    assert r_multi_no_ext["total"] == 4
    assert all(item["origin"] != "external" for item in r_multi_no_ext["items"])

    r_multi_create_canvas = client.get("/api/gpu/native/outputs?origin=create,canvas", headers=ADMIN).json()["data"]
    assert r_multi_create_canvas["total"] == 3
    assert {item["origin"] for item in r_multi_create_canvas["items"]} == {"create", "canvas"}

    r_only_unknown = client.get("/api/gpu/native/outputs?origin=unknown", headers=ADMIN).json()["data"]
    assert [item["id"] for item in r_only_unknown["items"]] == ["file-unassigned"]

    r_invalid_origin = client.get("/api/gpu/native/outputs?origin=create,bogus", headers=ADMIN)
    assert r_invalid_origin.status_code == 422

    r_unassigned = client.get("/api/gpu/native/outputs?workflow_key=__unassigned__", headers=ADMIN).json()["data"]
    assert [item["id"] for item in r_unassigned["items"]] == ["file-unassigned"]


def test_proxy_captures_canvas_api_without_overwriting_and_attributes_external_tavern(env, monkeypatch):
    from app.security import sign_session

    client, repo, _ = env
    lease = repo.create(
        "leases",
        "owner",
        {
            "state": "idle",
            "native_ready": True,
            "native_comfy": True,
            "instance_id": "inst-1",
            "native_drive_account_id": "acc-1",
        },
    )
    native_workspace_cache.save_persisted_workspace_cache(
        repo,
        "owner",
        "acc-1",
        keep_history=5,
        overview_payload={
            "drive_account_id": "acc-1",
            "workflows": {
                "active": [
                    {
                        "id": "fid-comfy-portrait.json",
                        "source": "comfy",
                        "path": "portrait.json",
                        "modified_at": 1000.0,
                        "node_count": 6,
                        "workflow_uuid": CANVAS_UUID,
                    }
                ],
                "archived": [],
                "warmup": [],
            },
        },
        workflow_files={},
    )
    native_workflow_prefs.upsert_cached_api_doc(repo, "owner", "portrait.json", SAMPLE_API, drive_account_id="acc-1")
    native_workflow_prefs.set_workflow_api_binding(
        repo, "owner", "portrait.json", api_path="portrait.json", canvas_mtime=1000.0, drive_account_id="acc-1"
    )

    # Create a trusted external API key simulating SillyTavern
    k_resp = client.post(
        "/api/gpu/native/api-keys",
        headers=ADMIN,
        json={"name": "SillyTavern", "mode": "trusted", "auto_start": False},
    )
    assert k_resp.status_code == 201
    tavern_auth = {"Authorization": f"Bearer {k_resp.json()['data']['token']}"}

    monkeypatch.setattr(native, "model_channel", lambda lease_id: "trusted-runtime-channel")

    async def upstream(req):
        if req.url.path == "/studio_native/models/prepare":
            return httpx.Response(202, json={"id": "prep-1"})
        if req.url.path == "/studio_native/models/prepare/prep-1":
            return httpx.Response(200, json={"state": "ready", "models": []})
        if req.url.path in ("/prompt", "/api/prompt"):
            body = json.loads(await req.aread())
            pid = "pid-canvas-run" if "extra_data" in body else "pid-tavern-run"
            return httpx.Response(200, json={"prompt_id": pid})
        if req.url.path == "/history/pid-tavern-run":
            return httpx.Response(
                200,
                json={"pid-tavern-run": {"outputs": {"6": {"images": [{"filename": "st_01.png", "subfolder": "", "type": "output"}]}}}},
            )
        if req.url.path == "/history/pid-canvas-run":
            return httpx.Response(
                200,
                json={"pid-canvas-run": {"outputs": {"6": {"images": [{"filename": "cv_01.png", "subfolder": "", "type": "output"}]}}}},
            )
        return httpx.Response(200, json={})

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(native_proxy.httpx, "AsyncClient", lambda **kw: orig_client(transport=httpx.MockTransport(upstream), **kw))

    # 1. SillyTavern submits rendered prompt -> matched via fingerprint to comfy:portrait.json, origin="external"
    tavern_rendered = json.loads(json.dumps(SAMPLE_API))
    tavern_rendered["2"]["inputs"]["text"] = "different tavern prompt"
    tavern_rendered["5"]["inputs"]["seed"] = 777777
    p1 = client.post(f"{settings.native_comfy_url}/prompt", headers=tavern_auth, json={"prompt": tavern_rendered})
    assert p1.status_code == 200
    assert p1.json()["prompt_id"] == "pid-tavern-run"
    h1 = client.get(f"{settings.native_comfy_url}/history/pid-tavern-run", headers=tavern_auth)
    assert h1.status_code == 200

    # 2. Browser user runs updated canvas in Native ComfyUI -> captured API saved WITHOUT overwriting bound API!
    monkeypatch.setattr(settings, "session_secret", "test-secret-key")
    client.cookies.set(
        "studio_native",
        sign_session({"uid": "owner", "aud": settings.native_comfy_url, "purpose": "native-session", "exp": 2**31}),
        domain="comfy.example.test",
    )
    updated_canvas_api = json.loads(json.dumps(SAMPLE_API))
    updated_canvas_api["1"]["inputs"]["ckpt_name"] = "v2_model.safetensors"
    p2 = client.post(
        f"{settings.native_comfy_url}/api/prompt",
        headers={"Origin": settings.native_comfy_url},
        json={"prompt": updated_canvas_api, "extra_data": {"extra_pnginfo": {"workflow": SAMPLE_CANVAS}}},
    )
    assert p2.status_code == 200
    assert p2.json()["prompt_id"] == "pid-canvas-run"
    h2 = client.get(f"{settings.native_comfy_url}/history/pid-canvas-run", headers={"Origin": settings.native_comfy_url})
    assert h2.status_code == 200

    # Verify bound API was NOT silently overwritten, while captured API IS available
    cached_bound = native_workflow_prefs.get_cached_api_doc(repo, "owner", "portrait.json", drive_account_id="acc-1")
    assert cached_bound["api_graph"]["1"]["inputs"]["ckpt_name"] == "model.safetensors"
    captured = native_workflow_prefs.get_captured_canvas_api(repo, "owner", "portrait.json", drive_account_id="acc-1")
    assert captured is not None
    assert captured["api_graph"]["1"]["inputs"]["ckpt_name"] == "v2_model.safetensors"

    # Verify both outputs were recorded with accurate origins & workflow keys!
    resolved = native_output_attribution.bind_and_resolve_attributions(
        repo,
        "owner",
        [
            {"id": "f-st", "filename": "st_01.png", "subfolder": "", "mime": "image/png"},
            {"id": "f-cv", "filename": "cv_01.png", "subfolder": "", "mime": "image/png"},
        ],
        drive_account_id="acc-1",
    )
    assert resolved["f-st"]["workflow_key"] == "comfy:portrait.json"
    assert resolved["f-st"]["origin"] == "external"
    assert resolved["f-st"]["api_key_name"] == "SillyTavern"
    assert resolved["f-cv"]["workflow_key"] == "comfy:portrait.json"
    assert resolved["f-cv"]["origin"] == "canvas"
    # Canvas run auto-covered empty cover, external did not
    assert native_workflow_prefs.load_prefs(repo, "owner", "acc-1")["items"]["comfy:portrait.json"]["cover_asset_id"] == "native:f-cv"

    # 3. Promote captured API explicitly via bind-api use_captured=True (offline after stopping lease)
    repo.update("leases", lease["id"], {"state": "deleted", "native_ready": False}, "owner")
    promo = client.post(
        "/api/gpu/native/workflows/bind-api",
        headers=ADMIN,
        json={"canvas_path": "portrait.json", "use_captured": True},
    )
    assert promo.status_code == 200
    cached_after = native_workflow_prefs.get_cached_api_doc(repo, "owner", "portrait.json", drive_account_id="acc-1")
    assert cached_after["api_graph"]["1"]["inputs"]["ckpt_name"] == "v2_model.safetensors"
    assert native_workflow_prefs.get_captured_canvas_api(repo, "owner", "portrait.json", drive_account_id="acc-1") is None


def test_lookup_index_prefers_visible_active_over_hidden_and_archived(env):
    _, repo, _ = env

    # Hide backup workflow in prefs
    native_workflow_prefs.update_prefs(
        repo,
        "owner",
        {
            "account_id": "acc-1",
            "items": [
                {"source": "comfy", "path": "main-backup.json", "hidden": True},
                {"source": "comfy", "path": "main.json", "display_name": "主工作流"},
            ],
        },
        drive_account_id="acc-1",
    )

    # Persist workspace cache where:
    # 1) main.json (visible) and main-backup.json (hidden) share BOTH UUID and recipe digest
    # 2) twin-a.json and twin-b.json (both visible) share the same UUID but have DIFFERENT recipe digests
    native_workspace_cache.save_persisted_workspace_cache(
        repo,
        "owner",
        "acc-1",
        keep_history=20,
        overview_payload={
            "workflows": {
                "active": [
                    {
                        "path": "main.json",
                        "workflow_uuid": "aaaa-1111",
                        "fingerprint": {"digest": "rd-shared-with-backup"},
                    },
                    {
                        "path": "main-backup.json",
                        "workflow_uuid": "aaaa-1111",
                        "fingerprint": {"digest": "rd-shared-with-backup"},
                    },
                    {
                        "path": "twin-a.json",
                        "workflow_uuid": "bbbb-2222",
                        "fingerprint": {"digest": "rd-twin-a"},
                    },
                    {
                        "path": "twin-b.json",
                        "workflow_uuid": "bbbb-2222",
                        "fingerprint": {"digest": "rd-twin-b"},
                    },
                ],
                "archived": [
                    {
                        "path": "main-archived.json",
                        "workflow_uuid": "aaaa-1111",
                        "fingerprint": {"digest": "rd-shared-with-backup"},
                    }
                ],
                "warmup": [],
            }
        },
        workflow_files={},
    )

    lookup = native_workflow_prefs.build_workflow_lookup_index(repo, "owner", "acc-1")
    # Visible active wins over hidden backup & archived copy for BOTH UUID and recipe digest
    assert lookup["by_canvas_uuid"]["aaaa-1111"]["workflow_key"] == "comfy:main.json"
    assert lookup["by_recipe_digest"]["rd-shared-with-backup"]["workflow_key"] == "comfy:main.json"
    # Ambiguous same-tier UUID between twin-a and twin-b is excluded from by_canvas_uuid,
    # allowing unique recipe digests to disambiguate them accurately.
    assert "bbbb-2222" not in lookup["by_canvas_uuid"]
    assert lookup["by_recipe_digest"]["rd-twin-a"]["workflow_key"] == "comfy:twin-a.json"
    assert lookup["by_recipe_digest"]["rd-twin-b"]["workflow_key"] == "comfy:twin-b.json"


def _make_png_with_pre_idat_text(text_chunks: dict[str, str]) -> bytes:
    """Create a valid PNG with tEXt chunks right after IHDR (before IDAT), matching ComfyUI/Pillow."""
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(90, 140, 210)).save(buf, format="PNG")
    raw = buf.getvalue()
    # IHDR is always bytes 8..33 (8 sig + 4 len + 4 type + 13 data + 4 crc = 33)
    extra = bytearray()
    for key, val in text_chunks.items():
        data = key.encode("latin-1") + b"\x00" + val.encode("utf-8")
        crc = zlib.crc32(b"tEXt" + data) & 0xFFFFFFFF
        extra.extend(struct.pack(">I", len(data)) + b"tEXt" + data + struct.pack(">I", crc))
    return raw[:33] + bytes(extra) + raw[33:]


def test_streaming_png_sniffer_and_content_route_backfill(env, monkeypatch):
    from app import native_outputs_routes

    client, repo, _ = env
    native_workspace_cache.save_persisted_workspace_cache(
        repo,
        "owner",
        "acc-1",
        keep_history=20,
        overview_payload={
            "workflows": {
                "active": [
                    {"path": "stream_wf.json", "workflow_uuid": CANVAS_UUID},
                    {"path": "strip_wf.json", "workflow_uuid": "99999999-8888-7777-6666-555555555555"},
                ],
                "archived": [],
                "warmup": [],
            }
        },
        workflow_files={},
    )

    png_stream = _make_png_with_pre_idat_text({"workflow": json.dumps(SAMPLE_CANVAS)})
    png_strip = _make_png_with_text(
        {"workflow": json.dumps({**SAMPLE_CANVAS, "id": "99999999-8888-7777-6666-555555555555"})}
    )

    # 1. Verify StreamingPngTextSniffer handles tiny incremental chunks for both pre- and post-IDAT
    for sample in (png_stream, png_strip):
        sniffer = native_output_attribution.StreamingPngTextSniffer()
        for i in range(0, len(sample), 13):
            sniffer.feed(sample[i : i + 13])
        assert sniffer.saw_signature is True
        assert sniffer.done is True
        assert sniffer.has_attribution_chunks is True
        assert "workflow" in sniffer.chunks

    # 2. Verify GET /content triggers streaming backfill AND strip_metadata=true triggers backfill
    fake_files = {
        "fid-stream-1": ({"id": "fid-stream-1", "filename": "s1.png", "mime": "image/png", "size": len(png_stream), "revision": "r1", "account_id": "acc-1"}, png_stream),
        "fid-strip-1": ({"id": "fid-strip-1", "filename": "s2.png", "mime": "image/png", "size": len(png_strip), "revision": "r2", "account_id": "acc-1"}, png_strip),
    }

    class _FakeGoogle:
        def access_token(self, scope: str) -> str:
            return "fake-token"

    class _FakeStorage:
        base_url = "https://drive.example.test/v3"
        google = _FakeGoogle()
        _owns_client = False

    monkeypatch.setattr(
        native_outputs,
        "resolve_output_item",
        lambda repo_arg, owner_id, fid, drive=None: (fake_files[fid][0], _FakeStorage(), False),
    )

    async def fake_drive_handler(req: httpx.Request) -> httpx.Response:
        for fid, (_, content) in fake_files.items():
            if f"/files/{fid}" in str(req.url):
                return httpx.Response(200, content=content, headers={"content-type": "image/png"})
        return httpx.Response(404)

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        native_outputs_routes.httpx,
        "AsyncClient",
        lambda **kw: orig_async_client(transport=httpx.MockTransport(fake_drive_handler), **kw),
    )

    r1 = client.get("/api/gpu/native/outputs/fid-stream-1/content", headers=ADMIN)
    assert r1.status_code == 200
    assert r1.content == png_stream

    r2 = client.get("/api/gpu/native/outputs/fid-strip-1/content?strip_metadata=true", headers=ADMIN)
    assert r2.status_code == 200
    assert "workflow" not in native_output_attribution.extract_png_text_chunks(r2.content)

    attr_map = native_output_attribution.load_attribution_map(repo.store, "owner")
    assert attr_map["fid-stream-1"]["workflow_key"] == "comfy:stream_wf.json"
    assert attr_map["fid-stream-1"]["origin"] == "canvas"
    assert attr_map["fid-strip-1"]["workflow_key"] == "comfy:strip_wf.json"

    prefs = native_workflow_prefs.load_prefs(repo, "owner", "acc-1")["items"]
    assert prefs["comfy:stream_wf.json"]["cover_asset_id"] == "native:fid-stream-1"
    assert prefs["comfy:strip_wf.json"]["cover_asset_id"] == "native:fid-strip-1"


def test_historical_range_backfill_endpoint_and_auto_cover(env, monkeypatch):
    client, repo, _ = env
    native_workspace_cache.save_persisted_workspace_cache(
        repo,
        "owner",
        "acc-1",
        keep_history=20,
        overview_payload={
            "workflows": {
                "active": [
                    {"path": "wf_alpha.json", "workflow_uuid": "11110000-0000-0000-0000-000000000001"},
                    {"path": "wf_beta.json", "workflow_uuid": "22220000-0000-0000-0000-000000000002"},
                ],
                "archived": [],
                "warmup": [],
            }
        },
        workflow_files={},
    )

    png_alpha_new = _make_png_with_pre_idat_text(
        {"workflow": json.dumps({**SAMPLE_CANVAS, "id": "11110000-0000-0000-0000-000000000001"})}
    )
    png_alpha_old = _make_png_with_pre_idat_text(
        {"workflow": json.dumps({**SAMPLE_CANVAS, "id": "11110000-0000-0000-0000-000000000001"})}
    )
    # External output for wf_beta should be attributed as external and NEVER auto-cover wf_beta!
    png_beta_ext = _make_png_with_pre_idat_text(
        {"studio_meta": json.dumps({"workflow_key": "comfy:wf_beta.json", "origin": "external", "api_key_name": "ST"})}
    )
    # Post-IDAT trailing chunk test (larger than 256 KB so tail fallback is exercised)
    buf = io.BytesIO()
    Image.new("RGB", (600, 600), color=(30, 80, 130)).save(buf, format="PNG")
    # Pad an opaque ancillary chunk before IEND so total > 262144 bytes and tEXt sits at the tail
    pad_data = b"X" * (270 * 1024)
    pad_chunk = struct.pack(">I", len(pad_data)) + b"fAkE" + pad_data + struct.pack(">I", zlib.crc32(b"fAkE" + pad_data) & 0xFFFFFFFF)
    tail_text_data = b"workflow\x00" + json.dumps({**SAMPLE_CANVAS, "id": "22220000-0000-0000-0000-000000000002"}).encode("utf-8")
    tail_text_chunk = struct.pack(">I", len(tail_text_data)) + b"tEXt" + tail_text_data + struct.pack(">I", zlib.crc32(b"tEXt" + tail_text_data) & 0xFFFFFFFF)
    raw_base = buf.getvalue()
    png_beta_tail = raw_base[:-12] + pad_chunk + tail_text_chunk + raw_base[-12:]
    assert len(png_beta_tail) > 262144

    blobs = {
        "fid-a-new": png_alpha_new,
        "fid-a-old": png_alpha_old,
        "fid-b-ext": png_beta_ext,
        "fid-b-tail": png_beta_tail,
    }
    raw_items = [
        {"id": "fid-a-new", "filename": "a_new.png", "subfolder": "", "mime": "image/png", "size": len(png_alpha_new)},
        {"id": "fid-a-old", "filename": "a_old.png", "subfolder": "", "mime": "image/png", "size": len(png_alpha_old)},
        {"id": "fid-b-ext", "filename": "b_ext.png", "subfolder": "", "mime": "image/png", "size": len(png_beta_ext)},
        {"id": "fid-b-tail", "filename": "b_tail.png", "subfolder": "", "mime": "image/png", "size": len(png_beta_tail)},
        {"id": "fid-vid", "filename": "clip.mp4", "subfolder": "", "mime": "video/mp4", "size": 1000},
    ]

    class _FakeRangeClient:
        def get(self, url: str, headers: dict | None = None, timeout: float = 15.0):
            hdrs = headers or {}
            rng = hdrs.get("Range", "")
            for fid, data in blobs.items():
                if f"/files/{fid}" in url:
                    if rng.startswith("bytes="):
                        start_s, end_s = rng[len("bytes=") :].split("-", 1)
                        start = int(start_s)
                        end = min(int(end_s), len(data) - 1)
                        return httpx.Response(206, content=data[start : end + 1])
                    return httpx.Response(200, content=data)
            return httpx.Response(404)

        def close(self):
            pass

    class _FakeGoogle:
        def access_token(self, scope: str) -> str:
            return "tok"

    class _FakeStorage:
        base_url = "https://drive.example.test/v3"
        client = _FakeRangeClient()
        google = _FakeGoogle()
        _owns_client = False

    monkeypatch.setattr(native_outputs, "_open_drive", lambda repo_arg, owner_id, drive=None: (_FakeStorage(), "acc-1", "alias", False))
    monkeypatch.setattr(native_outputs, "_scan_output_tree", lambda storage, owner_id, acc_id, acc_alias, force_refresh=False: (raw_items, "out-folder", time.time()))

    resp = client.post("/api/gpu/native/outputs/backfill-attribution", headers=ADMIN, json={"max_scan": 100})
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["scanned"] == 4
    assert data["matched"] == 4
    assert data["errors"] == 0
    assert data["covers_assigned"] == 2
    assert data["remaining_without_cover"] == 0
    assert data["has_more"] is False

    prefs = native_workflow_prefs.load_prefs(repo, "owner", "acc-1")["items"]
    # Newest alpha image won the cover (not fid-a-old)
    assert prefs["comfy:wf_alpha.json"]["cover_asset_id"] == "native:fid-a-new"
    # Beta canvas tail image won the cover (not fid-b-ext external image!)
    assert prefs["comfy:wf_beta.json"]["cover_asset_id"] == "native:fid-b-tail"

    # Second run skips already-scanned PNGs cleanly
    resp2 = client.post("/api/gpu/native/outputs/backfill-attribution", headers=ADMIN, json={"max_scan": 100})
    assert resp2.status_code == 200
    data2 = resp2.json()["data"]
    assert data2["scanned"] == 0
    assert data2["skipped_already_scanned"] == 4
    assert data2["covers_assigned"] == 0


def test_recent_native_workflow_tracks_create_canvas_relay_and_ignores_png_backfill(env):
    _, repo, _ = env
    from app.gpu import ccu

    # 1. Empty state returns None
    assert native_output_attribution.get_recent_native_workflow(repo, "owner") is None
    assert ccu.usage_summary(repo, "owner")["recent_native_workflow"] is None

    # 2. Historical PNG backfill in by_file_id alone MUST NOT show as a recent live run
    native_output_attribution.backfill_attribution_from_png_chunks(
        repo,
        "owner",
        "fid-old-scan",
        {"studio_meta": json.dumps({"workflow_key": "comfy:legacy_scan.json", "workflow_title": "旧扫描图", "origin": "create"})},
        drive_account_id="acc-1",
    )
    assert native_output_attribution.get_recent_native_workflow(repo, "owner") is None

    # 3. Quick-Create submission is picked up and reflects renamed display_name from prefs
    native_workflow_prefs.update_prefs(
        repo,
        "owner",
        {"items": [{"source": "comfy", "path": "anima.json", "display_name": "Anima 写实精修"}]},
        drive_account_id="acc-1",
    )
    native_output_attribution.record_prompt_attribution(
        repo.store,
        "owner",
        "pid-create-1",
        workflow_key="comfy:anima.json",
        workflow_title="anima",
        origin="create",
    )
    recent_create = ccu.usage_summary(repo, "owner")["recent_native_workflow"]
    assert recent_create is not None
    assert recent_create["workflow_key"] == "comfy:anima.json"
    assert recent_create["workflow_title"] == "Anima 写实精修"
    assert recent_create["origin"] == "create"
    assert isinstance(recent_create["recorded_at"], float)

    # 4. Newer Native ComfyUI canvas run (even unsaved/unmatched) supersedes Quick-Create
    time.sleep(0.01)
    native_output_attribution.record_prompt_attribution(
        repo.store,
        "owner",
        "pid-canvas-1",
        workflow_key=None,
        workflow_title=None,
        origin="canvas",
    )
    recent_canvas = native_output_attribution.get_recent_native_workflow(repo, "owner")
    assert recent_canvas is not None
    assert recent_canvas["origin"] == "canvas"
    assert recent_canvas["workflow_key"] is None
    assert recent_canvas["workflow_title"] is None

    # 5. Newer Relay / external API run supersedes canvas and preserves api_key_name
    time.sleep(0.01)
    native_output_attribution.record_prompt_attribution(
        repo.store,
        "owner",
        "pid-relay-1",
        workflow_key="warmup:st_portrait.json",
        workflow_title="酒馆人像",
        origin="external",
        api_key_name="SillyTavern",
    )
    recent_relay = ccu.usage_summary(repo, "owner")["recent_native_workflow"]
    assert recent_relay is not None
    assert recent_relay["origin"] == "external"
    assert recent_relay["workflow_key"] == "warmup:st_portrait.json"
    assert recent_relay["workflow_title"] == "酒馆人像"
    assert recent_relay["api_key_name"] == "SillyTavern"


def test_extract_output_workflow_and_bind_from_history_asset_with_cover(env, monkeypatch):
    client, repo, _ = env
    png_with_api = _make_png_with_pre_idat_text(
        {
            "prompt": json.dumps(SAMPLE_API),
            "workflow": json.dumps(SAMPLE_CANVAS),
        }
    )
    png_no_prompt = _make_png_with_pre_idat_text({"Comment": "plain image"})

    fake_files = {
        "fid-hist-api": (
            {
                "id": "fid-hist-api",
                "filename": "hist_api_01.png",
                "mime": "image/png",
                "size": len(png_with_api),
                "account_id": "acc-1",
                "workflow_key": "comfy:portrait.json",
                "workflow_title": "人像精修",
            },
            png_with_api,
        ),
        "fid-hist-empty": (
            {
                "id": "fid-hist-empty",
                "filename": "hist_plain.png",
                "mime": "image/png",
                "size": len(png_no_prompt),
                "account_id": "acc-1",
            },
            png_no_prompt,
        ),
        "fid-hist-jpg": (
            {
                "id": "fid-hist-jpg",
                "filename": "photo.jpg",
                "mime": "image/jpeg",
                "size": 1024,
                "account_id": "acc-1",
            },
            b"\xff\xd8\xff",
        ),
    }

    class _FakeGoogle:
        def access_token(self, scope: str) -> str:
            return "fake-token"

    def _range_transport(req: httpx.Request) -> httpx.Response:
        for fid, (_, content) in fake_files.items():
            if f"/files/{fid}" in str(req.url):
                rng = req.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start_s, end_s = rng[len("bytes=") :].split("-", 1)
                    start = int(start_s)
                    end = min(int(end_s), len(content) - 1)
                    return httpx.Response(206, content=content[start : end + 1])
                return httpx.Response(200, content=content)
        return httpx.Response(404)

    class _FakeStorage:
        base_url = "https://drive.example.test/v3"
        google = _FakeGoogle()
        _owns_client = False
        client = httpx.Client(transport=httpx.MockTransport(_range_transport))

    monkeypatch.setattr(
        native_outputs,
        "resolve_output_item",
        lambda repo_arg, owner_id, fid, drive=None: (fake_files[fid][0], _FakeStorage(), False),
    )

    # 1. GET /api/gpu/native/outputs/{file_id}/workflow extracts both API & UI graphs via Range read
    r1 = client.get("/api/gpu/native/outputs/fid-hist-api/workflow", headers=ADMIN)
    assert r1.status_code == 200, r1.text
    d1 = r1.json()["data"]
    assert d1["has_api_graph"] is True
    assert d1["api_node_count"] == len(SAMPLE_API)
    assert d1["api_graph"]["1"]["inputs"]["ckpt_name"] == "model.safetensors"
    assert d1["has_ui_graph"] is True

    # 2. Plain PNG without prompt returns has_api_graph=False cleanly
    r2 = client.get("/api/gpu/native/outputs/fid-hist-empty/workflow", headers=ADMIN)
    assert r2.status_code == 200
    assert r2.json()["data"]["has_api_graph"] is False

    # 3. Non-PNG returns 422
    r3 = client.get("/api/gpu/native/outputs/fid-hist-jpg/workflow", headers=ADMIN)
    assert r3.status_code == 422

    # 4. Bind API directly from source_asset_id with set_cover_if_empty=True -> assigns empty cover
    b1 = client.post(
        "/api/gpu/native/workflows/bind-api",
        headers=ADMIN,
        json={
            "canvas_path": "portrait.json",
            "source_asset_id": "fid-hist-api",
            "set_cover_if_empty": True,
        },
    )
    assert b1.status_code == 200, b1.text
    bd1 = b1.json()["data"]
    assert bd1["bound_api_path"] == "portrait.json"
    assert bd1["cover_assigned"] is True
    assert bd1["cover_asset_id"] == "native:fid-hist-api"
    cached = native_workflow_prefs.get_cached_api_doc(repo, "owner", "portrait.json", drive_account_id="acc-1")
    assert cached is not None
    assert cached["api_graph"]["1"]["inputs"]["ckpt_name"] == "model.safetensors"

    # 5. Re-binding with another cover_asset_id and set_cover_if_empty=True must NOT overwrite existing cover
    b2 = client.post(
        "/api/gpu/native/workflows/bind-api",
        headers=ADMIN,
        json={
            "canvas_path": "portrait.json",
            "api_workflow": SAMPLE_API,
            "cover_asset_id": "native:fid-another",
            "set_cover_if_empty": True,
        },
    )
    assert b2.status_code == 200, b2.text
    bd2 = b2.json()["data"]
    assert bd2["cover_assigned"] is False
    assert bd2["cover_asset_id"] == "native:fid-hist-api"

    # 6. Trying to bind from a PNG without API prompt returns 422
    b3 = client.post(
        "/api/gpu/native/workflows/bind-api",
        headers=ADMIN,
        json={
            "canvas_path": "portrait.json",
            "source_asset_id": "fid-hist-empty",
        },
    )
    assert b3.status_code == 422


def test_range_png_workflow_extract_does_not_short_circuit_on_studio_meta():
    """studio_meta before IDAT must not prevent require_workflow=True from reading trailing prompt chunks."""
    import struct
    import zlib

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    studio_meta_payload = b"studio_meta\x00" + json.dumps({"workflow_key": "comfy:a.json", "origin": "create"}).encode("utf-8")
    prompt_payload = b"prompt\x00" + json.dumps(SAMPLE_API).encode("utf-8")
    # Place studio_meta before IDAT, large 300 KB IDAT payload, then prompt after IDAT (tail).
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    large_idat = b"\x00" * (300 * 1024)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"tEXt", studio_meta_payload)
        + _chunk(b"IDAT", large_idat)
        + _chunk(b"tEXt", prompt_payload)
        + _chunk(b"IEND", b"")
    )

    class _FakeGoogle:
        def access_token(self, scope: str, failed_token: str | None = None) -> str:
            return "tok"

    def _transport(req: httpx.Request) -> httpx.Response:
        rng = req.headers.get("Range")
        if rng and rng.startswith("bytes="):
            s_str, e_str = rng[len("bytes=") :].split("-", 1)
            start, end = int(s_str), min(int(e_str), len(png_bytes) - 1)
            return httpx.Response(206, content=png_bytes[start : end + 1])
        return httpx.Response(200, content=png_bytes)

    class _FakeStorage:
        base_url = "https://drive.example.test/v3"
        google = _FakeGoogle()
        client = httpx.Client(transport=httpx.MockTransport(_transport))

    # Attribution-only mode may short-circuit on studio_meta
    attr_chunks = native_output_attribution.fetch_png_metadata_chunks_via_range(
        _FakeStorage(), "fid-tail", file_size=len(png_bytes)
    )
    assert "studio_meta" in attr_chunks

    # Workflow extraction mode MUST continue to tail and recover the prompt chunk
    wf_chunks = native_output_attribution.fetch_png_metadata_chunks_via_range(
        _FakeStorage(), "fid-tail", file_size=len(png_bytes), require_workflow=True
    )
    assert "prompt" in wf_chunks
    assert json.loads(wf_chunks["prompt"])["1"]["inputs"]["ckpt_name"] == "model.safetensors"
