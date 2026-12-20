"""Tests for Phase 2 Native Quick-Create form extraction, submission, image upload, status polling, and view proxy."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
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
    object_info_paths: list[str] = []
    interrupted = {"count": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/object_info":
            object_info_paths.append(req.url.path)
            return httpx.Response(500, json={"error": "full /object_info must not be called by /create/schema"})
        if req.method == "GET" and req.url.path.startswith("/object_info/"):
            object_info_paths.append(req.url.path)
            cls_name = req.url.path.removeprefix("/object_info/")
            if cls_name == "KSampler":
                return httpx.Response(200, json={"KSampler": {"input": {"required": {"sampler_name": [["euler", "heun"]]}}}})
            return httpx.Response(200, json={})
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

    from contextlib import asynccontextmanager

    transport = httpx.MockTransport(handler)
    shared_gateway_client = httpx.AsyncClient(transport=transport)

    @asynccontextmanager
    async def fake_http_client(_app, *, timeout: float | None = None):
        yield shared_gateway_client

    from app import native_route_helpers

    monkeypatch.setattr(native_route_helpers, "_http_client", fake_http_client)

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

    # 2. Online & ready: schema fetches scoped /object_info/{class} (never full /object_info) and merges into cache
    native_workflow_prefs.save_cached_object_info(
        repo,
        "owner",
        {"ExistingUnrelatedNode": {"input": {"required": {"mode": [["fast", "hq"]]}}}},
        drive_account_id="acc-1",
    )
    monkeypatch.setattr(
        native,
        "active_lease",
        lambda _repo, _owner: {"id": "lease-1", "native_ready": True, "native_drive_account_id": "acc-1"},
    )
    s_resp = client.get("/api/gpu/native/create/schema", headers=headers, params={"source": "warmup", "path": "flux_api.json"})
    assert s_resp.status_code == 200, s_resp.text
    sdata = s_resp.json()["data"]
    assert sdata["runnable"] is True
    assert sdata["object_info_source"] == "live"
    assert "/object_info" not in object_info_paths
    assert "/object_info/KSampler" in object_info_paths
    merged_cache = native_workflow_prefs.load_cached_object_info(repo, "owner", drive_account_id="acc-1")
    assert merged_cache is not None
    assert "ExistingUnrelatedNode" in merged_cache
    assert "KSampler" in merged_cache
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

    # 6. View proxy + traversal guard (must keep shared gateway client open)
    v_ok = client.get(
        "/api/gpu/native/create/view",
        headers=headers,
        params={"filename": "ComfyUI_0001.png", "download": "true"},
    )
    assert v_ok.status_code == 200
    assert v_ok.content.startswith(b"\x89PNG")
    assert "attachment" in v_ok.headers.get("content-disposition", "")
    assert not shared_gateway_client.is_closed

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


def test_extended_extraction_cache_paired_api_fixed_prompts_and_presets(tmp_path: Path, monkeypatch):
    repo, headers = _setup(tmp_path, monkeypatch)

    multi_stage_graph: dict[str, dict[str, Any]] = {
        **FULL_API_GRAPH,
        "8": {
            "class_type": "KSampler",
            "_meta": {"title": "Refiner Pass"},
            "inputs": {
                "model": ["2", 0],
                "positive": ["3", 0],
                "negative": ["4", 0],
                "latent_image": ["7", 0],
                "seed": 555,
                "steps": 12,
                "cfg": 4.0,
                "sampler_name": "dpmpp_2m",
                "scheduler": "karras",
                "denoise": 0.35,
            },
        },
        "9": {
            "class_type": "EmptyHunyuanLatentVideo",
            "inputs": {"width": 832, "height": 480, "length": 81, "batch_size": 1},
        },
        "10": {
            "class_type": "VHS_VideoCombine",
            "inputs": {"frame_rate": 24.0},
        },
        "11": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["1", 0], "shift": 3.0},
        },
        "12": {
            "class_type": "CLIPSetLastLayer",
            "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -2},
        },
    }

    # Test V2 COMBO object_info + slim_object_info + multi-sampler + video + model candidate availability
    raw_info = {
        "KSampler": {
            "input": {
                "required": {
                    "sampler_name": ["COMBO", {"options": ["euler", "dpmpp_2m", "uni_pc"]}],
                    "scheduler": [["simple", "karras", "beta"]],
                    "steps": ["INT", {"min": 1, "max": 100, "step": 1, "tooltip": "采样步数说明"}],
                }
            }
        },
        "CheckpointLoaderSimple": {
            "input": {
                "required": {
                    "ckpt_name": [["flux-dev.safetensors", "anima-v2.safetensors"]],
                }
            }
        },
    }
    slim = native_form.slim_object_info(raw_info)
    extracted = native_form.inspect_api_graph_form(multi_stage_graph, object_info=slim)
    fmap = {f["key"]: f for f in extracted["fields"]}
    assert fmap["sampler_name"]["options"] == ["euler", "dpmpp_2m", "uni_pc"]
    assert fmap["steps"]["tooltip"] == "采样步数说明"
    assert fmap["sampler_8_steps"]["default"] == 12
    assert fmap["sampler_8_denoise"]["default"] == 0.35
    assert fmap["length"]["default"] == 81 and fmap["length"]["section"] == "options"
    assert fmap["frame_rate"]["default"] == 24.0 and fmap["frame_rate"]["section"] == "options"
    assert fmap["shift_11_shift"]["default"] == 3.0
    assert fmap["clip_skip_12"]["default"] == -2

    model_candidates = [a for a in extracted["available_inputs"] if a.get("category") == "model"]
    ckpt_cand = next(a for a in model_candidates if a["input_name"] == "ckpt_name")
    assert ckpt_cand["options"] == ["flux-dev.safetensors", "anima-v2.safetensors"]

    # Test offline object_info cache + paired_api_workflow + fixed_prompts + presets CRUD
    native_workflow_prefs.save_cached_object_info(repo, "owner", slim, drive_account_id="acc-1")

    def fake_read(_repo, _owner, *, source, path, account_id=None):
        if path == "anime.json" and source == "comfy":
            return {"source": source, "path": path, "workflow": UI_ONLY_GRAPH, "drive_account_id": "acc-1", "source_origin": "drive"}
        return {"source": source, "path": path, "workflow": FULL_API_GRAPH, "drive_account_id": "acc-1", "source_origin": "drive"}

    monkeypatch.setattr(native_workspace, "read_workflow_content", fake_read)
    monkeypatch.setattr(
        native_workspace,
        "get_workspace_overview",
        lambda _r, _o: {"workflows": {"warmup": [{"source": "warmup", "path": "anime.json"}]}},
    )
    monkeypatch.setattr(native_workflow_prefs, "resolve_drive_account_id", lambda *_a, **_kw: "acc-1")
    monkeypatch.setattr(native, "active_lease", lambda _repo, _owner: None)

    client = TestClient(studio_app)

    # UI JSON gets paired_api_workflow suggestion
    ui_res = client.get("/api/gpu/native/create/schema", headers=headers, params={"source": "comfy", "path": "anime.json"})
    assert ui_res.status_code == 200
    assert ui_res.json()["data"]["paired_api_workflow"] == {"source": "warmup", "path": "anime.json"}

    # Offline API JSON uses cached object_info!
    api_res = client.get("/api/gpu/native/create/schema", headers=headers, params={"source": "warmup", "path": "anime.json"})
    assert api_res.status_code == 200
    adata = api_res.json()["data"]
    assert adata["object_info_source"] == "cache"
    afmap = {f["key"]: f for f in adata["fields"]}
    assert afmap["sampler_name"]["options"] == ["euler", "dpmpp_2m", "uni_pc"]

    # Save fixed prompts
    fp_res = client.put(
        "/api/gpu/native/create/fixed-prompts",
        headers=headers,
        json={
            "source": "warmup",
            "path": "anime.json",
            "fixed_prompts": {
                "positive": {"enabled": True, "text": "masterpiece, best quality", "position": "prefix", "separator": "comma"},
                "negative": {"enabled": False, "text": "", "position": "prefix", "separator": "comma"},
            },
        },
    )
    assert fp_res.status_code == 200, fp_res.text
    assert fp_res.json()["data"]["fixed_prompts"]["positive"]["text"] == "masterpiece, best quality"

    # Presets CRUD + cover cleanup
    p_create = client.post(
        "/api/gpu/native/create/presets",
        headers=headers,
        json={
            "source": "warmup",
            "path": "anime.json",
            "name": "高清竖图",
            "values": {"width": 832, "height": 1216, "steps": 28},
            "cover_asset_id": "asset-cover-1",
            "starred": True,
        },
    )
    assert p_create.status_code == 201, p_create.text
    preset = p_create.json()["data"]
    pid = preset["id"]
    assert preset["starred"] is True
    assert preset["cover_asset_id"] == "asset-cover-1"

    p_patch = client.patch(
        f"/api/gpu/native/create/presets/{pid}",
        headers=headers,
        json={"source": "warmup", "path": "anime.json", "name": "高清竖图 v2", "starred": False},
    )
    assert p_patch.status_code == 200, p_patch.text
    assert p_patch.json()["data"]["name"] == "高清竖图 v2"
    assert p_patch.json()["data"]["starred"] is False

    # Schema reflects saved fixed_prompts & presets
    re_res = client.get("/api/gpu/native/create/schema", headers=headers, params={"source": "warmup", "path": "anime.json"})
    rdata = re_res.json()["data"]
    assert rdata["fixed_prompts"]["positive"]["text"] == "masterpiece, best quality"
    assert len(rdata["presets"]) == 1 and rdata["presets"][0]["name"] == "高清竖图 v2"

    # Deleting cover asset clears preset cover_asset_id too
    cleared = native_workflow_prefs.clear_cover_asset(repo, "owner", "asset-cover-1")
    assert cleared == 1

    p_del = client.delete(
        f"/api/gpu/native/create/presets/{pid}",
        headers=headers,
        params={"source": "warmup", "path": "anime.json"},
    )
    assert p_del.status_code == 200
    assert p_del.json()["data"]["deleted"] is True

    # Deleting a missing preset/workflow returns an explicit reason rather than silent false
    p_del_missing = client.delete(
        "/api/gpu/native/create/presets/nonexistent-id",
        headers=headers,
        params={"source": "warmup", "path": "nonexistent.json"},
    )
    assert p_del_missing.status_code == 200
    assert p_del_missing.json()["data"]["deleted"] is False
    assert p_del_missing.json()["data"]["reason"] == "workflow_not_found"


def test_tavern_and_native_template_include_nl_dual_channel():
    from app.gpu import native_form, native_template

    graph = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "old positive", "clip": ["9", 1]}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "old negative", "clip": ["9", 1]}, "_meta": {"title": "Negative Prompt"}},
        "3": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "4": {
            "class_type": "KSampler",
            "inputs": {"positive": ["1", 0], "negative": ["2", 0], "latent_image": ["3", 0], "seed": 12345, "steps": 20, "cfg": 7.0},
        },
    }

    # 1. native_form.build_tavern_template with include_nl=True & fixed_prompts
    built_nl = native_form.build_tavern_template(
        graph,
        fixed_prompts={"positive": {"enabled": True, "prefix": "masterpiece", "suffix": "best quality", "separator": "comma"}},
        include_fixed_prompts=True,
        include_nl=True,
    )
    assert built_nl["template"]["1"]["inputs"]["text"] == "masterpiece, %prompt%\n%nl%, best quality"
    assert "%prompt%\n%nl%" in built_nl["replaced"]

    # Custom prompt_placeholder overrides include_nl
    built_custom = native_form.build_tavern_template(
        graph, include_fixed_prompts=False, include_nl=True, prompt_placeholder="%prompt%, %nl%"
    )
    assert built_custom["template"]["1"]["inputs"]["text"] == "%prompt%, %nl%"

    # 2. native_template.build_native_st_template with include_nl=True
    st_nl = native_template.build_native_st_template(graph, include_nl=True)
    assert st_nl["template"]["1"]["inputs"]["text"] == "%prompt%\n%nl%"
    assert "%prompt%" in st_nl["bindings"] and "%nl%" in st_nl["bindings"]


def test_native_create_submit_batch_sequential_and_partial_failure(tmp_path: Path, monkeypatch):
    _repo, headers = _setup(tmp_path, monkeypatch)

    wf_graph = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "default pos", "clip": ["9", 1]}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "default neg", "clip": ["9", 1]}, "_meta": {"title": "Negative Prompt"}},
        "3": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "4": {
            "class_type": "KSampler",
            "inputs": {
                "positive": ["1", 0],
                "negative": ["2", 0],
                "latent_image": ["3", 0],
                "seed": 100,
                "steps": 24,
                "cfg": 3.5,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
    }
    monkeypatch.setattr(
        native_workspace,
        "read_workflow_content",
        lambda _repo, _owner, *, source, path, account_id=None: {
            "source": source,
            "path": path,
            "workflow": wf_graph,
            "drive_account_id": "acc-1",
            "source_origin": "drive",
        },
    )
    monkeypatch.setattr(native, "begin_write", lambda *_a, **_kw: None)
    monkeypatch.setattr(native, "update_write", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        native,
        "active_lease",
        lambda _repo, _owner: {"id": "lease-batch", "native_ready": True, "native_drive_account_id": "acc-1"},
    )

    async def fake_backend(_repo, _owner, _lease, _app):
        return "https://live-comfy.example.test", {"X-Test": "1"}

    monkeypatch.setattr(native, "backend_async", fake_backend)

    submitted_payloads: list[dict] = []
    fail_on_call: dict[str, int | None] = {"idx": None}

    class FakeResp:
        def __init__(self, status_code: int, body: dict):
            self.status_code = status_code
            self._body = body

        def json(self):
            return self._body

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None, timeout=None):
            call_num = len(submitted_payloads)
            if fail_on_call["idx"] is not None and call_num == fail_on_call["idx"]:
                return FakeResp(400, {"error": {"message": "bad prompt tensor"}})
            submitted_payloads.append(json)
            return FakeResp(200, {"prompt_id": f"batch-pid-{call_num + 1}", "number": call_num + 1})

    from app import native_route_helpers

    monkeypatch.setattr(native_route_helpers, "_http_client", lambda _app: FakeClient())
    client = TestClient(studio_app)

    # 1. Validation: empty items -> 422
    bad_empty = client.post(
        "/api/gpu/native/create/submit-batch",
        headers=headers,
        json={"source": "warmup", "path": "storyboard_api.json", "items": []},
    )
    assert bad_empty.status_code == 422

    # 2. Validation: total prompt count > 60 -> 422
    bad_limit = client.post(
        "/api/gpu/native/create/submit-batch",
        headers=headers,
        json={
            "source": "warmup",
            "path": "storyboard_api.json",
            "items": [{"values": {"positive_prompt": f"shot {i}"}, "batch_count": 20} for i in range(4)],
        },
    )
    assert bad_limit.status_code == 422

    # 3. Happy path: 2 distinct shots, shot 1 fixed seed=777 x2, shot 2 custom size + randomized seed
    resp = client.post(
        "/api/gpu/native/create/submit-batch",
        headers=headers,
        json={
            "source": "warmup",
            "path": "storyboard_api.json",
            "base_values": {"negative_prompt": "lowres, blurry"},
            "randomize_seed": True,
            "items": [
                {
                    "title": "分镜 1 · 林间庭院",
                    "values": {"positive_prompt": "courtyard sunset", "width": 896, "height": 1280, "seed": 777},
                    "batch_count": 2,
                    "randomize_seed": False,
                },
                {
                    "title": "分镜 2 · 逆光回眸",
                    "values": {"positive_prompt": "backlit portrait", "width": 832, "height": 1248, "steps": 32, "cfg": 3.2},
                    "batch_count": 1,
                },
            ],
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()["data"]
    assert data["partial"] is False
    assert data["failed_items"] == []
    assert len(data["items"]) == 3
    assert data["items"][0]["title"] == "分镜 1 · 林间庭院"
    assert data["items"][0]["used_seed"] == 777
    assert data["items"][1]["used_seed"] != 777
    assert data["items"][2]["title"] == "分镜 2 · 逆光回眸"
    assert data["items"][2]["item_index"] == 1
    assert submitted_payloads[0]["prompt"]["1"]["inputs"]["text"] == "courtyard sunset"
    assert submitted_payloads[0]["prompt"]["2"]["inputs"]["text"] == "lowres, blurry"
    assert submitted_payloads[0]["prompt"]["3"]["inputs"]["width"] == 896
    assert submitted_payloads[2]["prompt"]["1"]["inputs"]["text"] == "backlit portrait"
    assert submitted_payloads[2]["prompt"]["4"]["inputs"]["steps"] == 32
    assert submitted_payloads[2]["extra_data"]["extra_pnginfo"]["studio_meta"]["origin"] == "create_batch"
    assert submitted_payloads[2]["extra_data"]["extra_pnginfo"]["studio_meta"]["batch_title"] == "分镜 2 · 逆光回眸"

    # 4. Partial failure: shot 1 succeeds, shot 2 rejected -> returns 201 with partial=True & failed_items
    submitted_payloads.clear()
    fail_on_call["idx"] = 1
    part_resp = client.post(
        "/api/gpu/native/create/submit-batch",
        headers=headers,
        json={
            "source": "warmup",
            "path": "storyboard_api.json",
            "items": [
                {"title": "镜头 A", "values": {"positive_prompt": "shot a"}},
                {"title": "镜头 B", "values": {"positive_prompt": "shot b"}},
                {"title": "镜头 C", "values": {"positive_prompt": "shot c"}},
            ],
        },
    )
    assert part_resp.status_code == 201, part_resp.text
    pdata = part_resp.json()["data"]
    assert pdata["partial"] is True
    assert len(pdata["items"]) == 1
    assert pdata["items"][0]["title"] == "镜头 A"
    assert len(pdata["failed_items"]) == 1
    assert pdata["failed_items"][0]["item_index"] == 1
    assert pdata["failed_items"][0]["title"] == "镜头 B"
    assert "bad prompt tensor" in pdata["failed_items"][0]["error"]
