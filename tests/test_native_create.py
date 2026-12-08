"""Tests for Phase 2 Native Quick-Create form extraction, submission, image upload, status polling, and view proxy."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from app import native_routes
from app.config import settings
from app.db import Store
from app.gpu import native, native_form, native_workflow_prefs, native_workspace
from app.gpu.repository import Repository
from app.main import app as studio_app
from app.studio_sessions import issue_studio_session
from starlette.testclient import TestClient


FULL_API_GRAPH: dict[str, dict[str, Any]] = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "flux-dev.safetensors"}},
    "2": {
        "class_type": "LoraLoader",
        "inputs": {
            "model": ["1", 0],
            "clip": ["1", 1],
            "lora_name": "styles/anime_v2.safetensors",
            "strength_model": 0.8,
            "strength_clip": 0.8,
        },
    },
    "3": {
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "Positive Prompt"},
        "inputs": {"text": "1girl, sunset", "clip": ["2", 1]},
    },
    "4": {
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "Negative Prompt"},
        "inputs": {"text": "lowres, blurry", "clip": ["2", 1]},
    },
    "5": {
        "class_type": "EmptySD3LatentImage",
        "inputs": {"width": 832, "height": 1216, "batch_size": 1},
    },
    "6": {
        "class_type": "LoadImage",
        "_meta": {"title": "Reference Pose"},
        "inputs": {"image": "pose.png"},
    },
    "7": {
        "class_type": "KSampler",
        "inputs": {
            "model": ["2", 0],
            "positive": ["3", 0],
            "negative": ["4", 0],
            "latent_image": ["5", 0],
            "seed": 12345,
            "steps": 24,
            "cfg": 5.5,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 0.85,
        },
    },
}

UI_ONLY_GRAPH: dict[str, Any] = {
    "last_node_id": 1,
    "nodes": [{"id": 1, "type": "SaveImage", "pos": [0, 0]}],
    "links": [],
}


def _setup(tmp_path: Path, monkeypatch) -> tuple[Repository, dict[str, str]]:
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    monkeypatch.setattr(settings, "studio_password", "test-native-create-pw")
    monkeypatch.setattr(settings, "session_secret", "test-native-create-secret-0123456789")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(studio_app.state, "store", store, raising=False)
    monkeypatch.setattr(studio_app.state, "repo", repo, raising=False)
    token, _ = issue_studio_session(store)
    return repo, {"Authorization": f"Bearer {token}"}


def test_form_extractor_and_apply_values():
    extracted = native_form.inspect_api_graph_form(
        FULL_API_GRAPH,
        custom_fields=[{"node_id": "2", "input_name": "strength_clip", "label": "CLIP LoRA 权重"}],
        object_info={
            "KSampler": {
                "input": {
                    "required": {
                        "sampler_name": [["euler", "dpmpp_2m"]],
                        "scheduler": [["simple", "karras"]],
                    }
                }
            }
        },
    )
    fields = {f["key"]: f for f in extracted["fields"]}
    assert fields["positive_prompt"]["default"] == "1girl, sunset"
    assert fields["negative_prompt"]["default"] == "lowres, blurry"
    assert fields["width"]["default"] == 832
    assert fields["height"]["default"] == 1216
    assert fields["steps"]["default"] == 24
    assert fields["cfg"]["default"] == 5.5
    assert fields["denoise"]["default"] == 0.85
    assert fields["sampler_name"]["options"] == ["euler", "dpmpp_2m"]
    assert fields["scheduler"]["options"] == ["simple", "karras"]
    assert fields["image_6"]["kind"] == "image"
    assert fields["lora_2_strength"]["default"] == 0.8
    assert fields["custom_2_strength_clip"]["label"] == "CLIP LoRA 权重"

    patched, resolved, used_seed = native_form.apply_form_values(
        FULL_API_GRAPH,
        extracted["fields"],
        {
            "positive_prompt": "masterpiece, ocean",
            "width": 1024,
            "height": 1024,
            "steps": 30,
            "seed": 99999,
            "image_6": "uploaded_pose.png",
            "custom_2_strength_clip": 0.5,
        },
        randomize_seed=False,
    )
    assert used_seed == 99999
    assert patched["3"]["inputs"]["text"] == "masterpiece, ocean"
    assert patched["5"]["inputs"]["width"] == 1024
    assert patched["7"]["inputs"]["steps"] == 30
    assert patched["7"]["inputs"]["seed"] == 99999
    assert patched["6"]["inputs"]["image"] == "uploaded_pose.png"
    assert patched["2"]["inputs"]["strength_clip"] == 0.5
    # Connected links untouched and source graph unmutated
    assert patched["7"]["inputs"]["positive"] == ["3", 0]
    assert FULL_API_GRAPH["3"]["inputs"]["text"] == "1girl, sunset"
    assert resolved["seed"] == 99999


def test_create_schema_submit_upload_status_view_and_interrupt(tmp_path: Path, monkeypatch):
    repo, headers = _setup(tmp_path, monkeypatch)

    # Save custom form field and notes in prefs
    native_workflow_prefs.update_prefs(
        repo,
        "owner",
        {
            "add_category": "Flux",
            "items": [
                {
                    "source": "warmup",
                    "path": "flux_api.json",
                    "display_name": "Flux API 快捷版",
                    "category": "Flux",
                    "llm_prompt_notes": "自然语言长句效果最佳",
                    "form_fields": [{"node_id": "2", "input_name": "strength_clip", "label": "CLIP 强度"}],
                }
            ],
        },
        drive_account_id="acc-1",
    )

    def fake_read(_repo, _owner, *, source, path, account_id=None):
        if path == "ui_only.json":
            return {"source": source, "path": path, "workflow": UI_ONLY_GRAPH, "drive_account_id": "acc-1", "source_origin": "drive"}
        return {"source": source, "path": path, "workflow": FULL_API_GRAPH, "drive_account_id": "acc-1", "source_origin": "drive"}

    monkeypatch.setattr(native_workspace, "read_workflow_content", fake_read)
    monkeypatch.setattr(native, "begin_write", lambda *_a, **_kw: None)
    monkeypatch.setattr(native, "update_write", lambda *_a, **_kw: None)

    submitted_prompts: list[dict[str, Any]] = []
    uploaded_files: list[bytes] = []
    interrupted = {"count": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/object_info":
            return httpx.Response(200, json={"KSampler": {"input": {"required": {"sampler_name": [["euler", "heun"]]}}}})
        if req.method == "POST" and req.url.path == "/upload/image":
            uploaded_files.append(req.content)
            return httpx.Response(200, json={"name": "ref_uploaded.png", "subfolder": "", "type": "input"})
        if req.method == "POST" and req.url.path == "/prompt":
            body = json.loads(req.content.decode("utf-8"))
            submitted_prompts.append(body)
            idx = len(submitted_prompts)
            return httpx.Response(200, json={"prompt_id": f"pid-{idx}", "number": idx})
        if req.method == "GET" and req.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [[1, "pid-1"]], "queue_pending": [[2, "pid-2"]]})
        if req.method == "GET" and req.url.path == "/history/pid-done":
            return httpx.Response(
                200,
                json={
                    "pid-done": {
                        "status": {"status_str": "success", "completed": True, "messages": []},
                        "outputs": {
                            "9": {"images": [{"filename": "ComfyUI_0001.png", "subfolder": "", "type": "output"}]}
                        },
                    }
                },
            )
        if req.method == "GET" and req.url.path == "/history/pid-err":
            return httpx.Response(
                200,
                json={
                    "pid-err": {
                        "status": {
                            "status_str": "error",
                            "completed": False,
                            "messages": [["execution_error", {"node_type": "KSampler", "exception_message": "OOM"}]],
                        },
                        "outputs": {},
                    }
                },
            )
        if req.method == "GET" and req.url.path == "/view":
            return httpx.Response(200, content=b"\x89PNG\r\n\x1a\nok", headers={"content-type": "image/png"})
        if req.method == "POST" and req.url.path == "/interrupt":
            interrupted["count"] += 1
            return httpx.Response(200, json={})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(native_routes, "_http_client", lambda _app: httpx.AsyncClient(transport=transport))

    async def fake_backend(_repo, _owner, _lease, _app):
        return "https://live-comfy.example.test", {"X-Test": "1"}

    monkeypatch.setattr(native, "backend_async", fake_backend)

    client = TestClient(studio_app)

    # 1. Offline: submit returns 409 NATIVE_NOT_RUNNING, schema still works!
    monkeypatch.setattr(native, "active_lease", lambda _repo, _owner: None)
    off_sub = client.post(
        "/api/gpu/native/create/submit",
        headers=headers,
        json={"source": "warmup", "path": "flux_api.json", "values": {}},
    )
    assert off_sub.status_code == 409
    assert off_sub.json()["error"]["code"] == "NATIVE_NOT_RUNNING"

    # UI-only workflow schema returns runnable=False cleanly
    ui_schema = client.get("/api/gpu/native/create/schema", headers=headers, params={"source": "comfy", "path": "ui_only.json"})
    assert ui_schema.status_code == 200
    assert ui_schema.json()["data"]["runnable"] is False

    # 2. Online & ready: schema includes live object_info + custom_fields + llm_prompt_notes
    monkeypatch.setattr(
        native,
        "active_lease",
        lambda _repo, _owner: {"id": "lease-1", "native_ready": True, "native_drive_account_id": "acc-1"},
    )
    s_resp = client.get("/api/gpu/native/create/schema", headers=headers, params={"source": "warmup", "path": "flux_api.json"})
    assert s_resp.status_code == 200, s_resp.text
    sdata = s_resp.json()["data"]
    assert sdata["runnable"] is True
    assert sdata["display_name"] == "Flux API 快捷版"
    assert sdata["llm_prompt_notes"] == "自然语言长句效果最佳"
    fmap = {f["key"]: f for f in sdata["fields"]}
    assert fmap["sampler_name"]["options"] == ["euler", "heun"]
    assert fmap["custom_2_strength_clip"]["label"] == "CLIP 强度"

    # 3. Upload image (multipart AND studio_asset_id)
    up_file = client.post(
        "/api/gpu/native/create/upload-image",
        headers=headers,
        files={"file": ("pose.png", b"\x89PNG\r\n\x1a\nimg", "image/png")},
    )
    assert up_file.status_code == 200, up_file.text
    assert up_file.json()["data"]["name"] == "ref_uploaded.png"

    storage_key = "owner/p1/ref.png"
    ref_path = tmp_path / "assets" / storage_key
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path.write_bytes(b"\x89PNG\r\n\x1a\nstudio")
    repo.store.create(
        "assets",
        "owner",
        {"filename": "ref.png", "mime": "image/png", "storage_key": storage_key, "size": 14},
        record_id="asset-ref-1",
    )
    up_asset = client.post(
        "/api/gpu/native/create/upload-image",
        headers=headers,
        json={"studio_asset_id": "asset-ref-1"},
    )
    assert up_asset.status_code == 200, up_asset.text
    assert len(uploaded_files) == 2

    # 4. Batch submit (2 images -> 2 distinct seeds)
    sub = client.post(
        "/api/gpu/native/create/submit",
        headers=headers,
        json={
            "source": "warmup",
            "path": "flux_api.json",
            "values": {"positive_prompt": "cat on roof", "seed": 42},
            "batch_count": 2,
            "randomize_seed": False,
        },
    )
    assert sub.status_code == 201, sub.text
    sub_items = sub.json()["data"]["items"]
    assert len(sub_items) == 2
    assert sub_items[0]["used_seed"] == 42
    assert sub_items[1]["used_seed"] != 42

    # 5. Status polling (running, queued, completed with view_url, failed with error)
    st = client.get(
        "/api/gpu/native/create/status",
        headers=headers,
        params={"prompt_ids": "pid-1,pid-2,pid-done,pid-err"},
    )
    assert st.status_code == 200, st.text
    sitems = st.json()["data"]["items"]
    assert sitems["pid-1"]["state"] == "running"
    assert sitems["pid-2"]["state"] == "queued"
    assert sitems["pid-2"]["queue_position"] == 1
    assert sitems["pid-done"]["state"] == "completed"
    assert sitems["pid-done"]["outputs"][0]["filename"] == "ComfyUI_0001.png"
    assert sitems["pid-err"]["state"] == "failed"
    assert "OOM" in sitems["pid-err"]["error"]

    # 6. View proxy + traversal guard
    v_ok = client.get(
        "/api/gpu/native/create/view",
        headers=headers,
        params={"filename": "ComfyUI_0001.png", "download": "true"},
    )
    assert v_ok.status_code == 200
    assert v_ok.content.startswith(b"\x89PNG")
    assert "attachment" in v_ok.headers.get("content-disposition", "")

    v_bad = client.get(
        "/api/gpu/native/create/view",
        headers=headers,
        params={"filename": "../secret.txt"},
    )
    assert v_bad.status_code == 422

    # 7. Interrupt
    intr = client.post("/api/gpu/native/create/interrupt", headers=headers)
    assert intr.status_code == 200
    assert interrupted["count"] == 1
