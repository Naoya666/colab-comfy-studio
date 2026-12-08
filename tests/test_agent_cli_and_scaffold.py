"""Offline tests for workflow scaffolding, draft updates, unified admin API access, native api-check, and ccs CLI."""

from __future__ import annotations

import copy
import json

from app.agent_client import StudioClient
from app.cli import main as cli_main
from app.config import settings
from app.db import Store
from app.gpu.registry import Registry
from app.gpu.repository import Repository
from app.main import app
from fastapi.testclient import TestClient

SAMPLE_SHA = "a" * 64
SAMPLE_DRIVE_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"


def _sample_comfy_graph_and_info():
    graph = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "my_model_fp8.safetensors"},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "Positive Prompt"},
            "inputs": {"text": "a quiet mountain lake", "clip": ["1", 1]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "Negative Prompt"},
            "inputs": {"text": "blurry, lowres", "clip": ["1", 1]},
        },
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 1024, "height": 1024, "batch_size": 1},
        },
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
                "seed": 12345,
                "steps": 25,
                "cfg": 5.5,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
            },
        },
        "6": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["5", 0], "vae": ["1", 2]},
        },
        "7": {
            "class_type": "SaveImage",
            "inputs": {"images": ["6", 0], "filename_prefix": "studio"},
        },
    }
    object_info = {
        "CheckpointLoaderSimple": {
            "input": {"required": {"ckpt_name": [["my_model_fp8.safetensors"]]}},
            "output": ["MODEL", "CLIP", "VAE"],
        },
        "CLIPTextEncode": {
            "input": {"required": {"text": ["STRING", {"multiline": True}], "clip": ["CLIP"]}},
            "output": ["CONDITIONING"],
        },
        "EmptyLatentImage": {
            "input": {
                "required": {
                    "width": ["INT", {"default": 512, "min": 16, "max": 4096, "step": 8}],
                    "height": ["INT", {"default": 512, "min": 16, "max": 4096, "step": 8}],
                    "batch_size": ["INT", {"default": 1, "min": 1, "max": 64}],
                }
            },
            "output": ["LATENT"],
        },
        "KSampler": {
            "input": {
                "required": {
                    "model": ["MODEL"],
                    "positive": ["CONDITIONING"],
                    "negative": ["CONDITIONING"],
                    "latent_image": ["LATENT"],
                    "seed": ["INT", {"default": 0, "min": 0, "max": 4294967295}],
                    "steps": ["INT", {"default": 20, "min": 1, "max": 10000}],
                    "cfg": ["FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1}],
                    "sampler_name": [["euler", "dpmpp_2m"]],
                    "scheduler": [["normal", "karras"]],
                    "denoise": ["FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}],
                }
            },
            "output": ["LATENT"],
        },
        "VAEDecode": {
            "input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}},
            "output": ["IMAGE"],
        },
        "SaveImage": {
            "input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}},
            "output": [],
        },
        "UnusedExtraNode": {
            "input": {"required": {"x": ["INT"]}},
            "output": ["INT"],
        },
    }
    return graph, object_info


def _setup_app(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "studio_api_token", "agent-admin-tok")
    monkeypatch.setattr(settings, "creation_comfy_url", "https://creation.test")
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    monkeypatch.setattr(app.state, "store", store, raising=False)
    repo = Repository(store)
    return store, repo, {"Authorization": "Bearer agent-admin-tok"}


def test_workflow_scaffold_classifies_nodes_fills_library_weights_and_validates(monkeypatch, tmp_path):
    store, repo, auth = _setup_app(monkeypatch, tmp_path)
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "my_model_fp8.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 4_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "civitai",
        },
    )
    graph, info = _sample_comfy_graph_and_info()
    # Add one reviewed custom node and one unsupported custom node.
    graph["8"] = {
        "class_type": "ConditioningKrea2Rebalance",
        "inputs": {"conditioning": ["2", 0]},
    }
    graph["9"] = {
        "class_type": "MyFancyCustomScaler",
        "inputs": {"image": ["6", 0], "scale": 2},
    }
    info["ConditioningKrea2Rebalance"] = {
        "input": {"required": {"conditioning": ["CONDITIONING"]}},
        "output": ["CONDITIONING"],
    }
    info["MyFancyCustomScaler"] = {
        "input": {"required": {"image": ["IMAGE"], "scale": ["INT", {"min": 1, "max": 4}]}},
        "output": ["IMAGE"],
    }

    with TestClient(app) as client:
        resp = client.post(
            "/api/gpu/workflows/scaffold",
            headers=auth,
            json={
                "api_graph": graph,
                "object_info": info,
                "workflow_key": "my-model-t2i",
                "model_id": "my-model",
                "version": "1.0.0",
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()["data"]
        draft, report = data["draft"], data["report"]

        # object_info must be trimmed to only used nodes.
        assert "UnusedExtraNode" not in draft["object_info"]
        assert set(draft["object_info"].keys()) == {n["class_type"] for n in graph.values()}

        # Node classification and automatic custom_nodes pin.
        assert report["node_summary"]["reviewed_custom"] == 1
        assert report["node_summary"]["unsupported_custom"] == 1
        assert report["unsupported_custom_nodes"][0]["class_type"] == "MyFancyCustomScaler"
        assert report["unsupported_custom_nodes"][0]["incoming_links"][0]["from_node"] == "6"
        pins = draft["manifest"]["dependencies"]["custom_nodes"]
        assert len(pins) == 1 and pins[0]["dir"] == "comfyui-krea2-conditioning"

        # Drive weight auto-filled from model_library (even for Civitai source).
        weights = draft["manifest"]["dependencies"]["weight_files"]
        assert len(weights) == 1
        assert weights[0]["source"] == "drive"
        assert weights[0]["drive_file_id"] == SAMPLE_DRIVE_ID
        assert weights[0]["sha256"] == SAMPLE_SHA
        assert weights[0]["target"] == "checkpoints/my_model_fp8.safetensors"
        assert report["missing_models"] == []

        # Heuristic parameters extracted and statically valid.
        params = draft["manifest"]["parameters"]
        assert {"prompt", "negative_prompt", "width", "height", "seed", "steps", "cfg"}.issubset(params.keys())
        assert params["prompt"]["binding"] == {"node": "2", "input": "text"}
        assert params["negative_prompt"]["binding"] == {"node": "3", "input": "text"}
        assert report["validation_ok"] is True
        assert report["ready_for_review"] is False  # blocked by unsupported_custom
        assert any("MyFancyCustomScaler" in b for b in report["blockers"])


def test_scaffold_from_native_fetches_live_object_info(monkeypatch, tmp_path):
    store, repo, auth = _setup_app(monkeypatch, tmp_path)
    graph, info = _sample_comfy_graph_and_info()

    async def fake_fetch(app_obj, repo_obj, owner_id, *, required=False):
        return info

    monkeypatch.setattr("app.native_routes.fetch_live_native_object_info", fake_fetch)
    with TestClient(app) as client:
        resp = client.post(
            "/api/gpu/workflows/scaffold",
            headers=auth,
            json={"api_graph": graph, "from_native": True, "workflow_key": "live-wf", "model_id": "live-m"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()["data"]
        assert data["report"]["object_info_source"] == "live_native"
        assert data["report"]["validation_ok"] is True


def test_inplace_draft_update_allows_non_image_drafts_and_blocks_published(monkeypatch, tmp_path):
    store, repo, auth = _setup_app(monkeypatch, tmp_path)
    graph, info = _sample_comfy_graph_and_info()
    with TestClient(app) as client:
        sc = client.post(
            "/api/gpu/workflows/scaffold",
            headers=auth,
            json={"api_graph": graph, "object_info": info, "workflow_key": "editable-wf", "model_id": "editable-m"},
        ).json()["data"]
        draft = sc["draft"]

        imported = client.post("/api/gpu/workflows/import", headers=auth, json=draft)
        assert imported.status_code == 201, imported.text
        wf_id = imported.json()["data"]["id"]

        val1 = client.post(f"/api/gpu/workflows/{wf_id}/validate", headers=auth)
        assert val1.status_code == 200
        assert val1.json()["data"]["state"] == "validated"

        # Update validated non-image draft in place.
        updated_manifest = copy.deepcopy(draft["manifest"])
        updated_manifest["title"] = "Updated Draft Title"
        upd = client.put(
            f"/api/gpu/workflows/{wf_id}/configuration",
            headers=auth,
            json={
                "workflow_key": "editable-wf",
                "model_id": "editable-m",
                "manifest": updated_manifest,
                "api_graph": draft["api_graph"],
                "object_info": draft["object_info"],
            },
        )
        assert upd.status_code == 200, upd.text
        assert upd.json()["data"]["state"] == "draft"
        assert upd.json()["data"]["manifest"]["title"] == "Updated Draft Title"

        # Published workflows must remain immutable.
        repo.update("workflows", wf_id, {"state": "published"}, "owner")
        blocked = client.put(
            f"/api/gpu/workflows/{wf_id}/configuration",
            headers=auth,
            json={
                "model_id": "editable-m",
                "manifest": updated_manifest,
                "api_graph": draft["api_graph"],
                "object_info": draft["object_info"],
            },
        )
        assert blocked.status_code == 409


def test_studio_api_token_works_on_creation_compat_and_native_api_check(monkeypatch, tmp_path):
    store, repo, auth = _setup_app(monkeypatch, tmp_path)
    manifest, tmpl_graph, tmpl_info = Registry._template()
    manifest["compute_spec"] = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
    repo.create("models", "owner", {"model_id": "creation-demo", "enabled": True})
    wf1 = repo.create(
        "workflows",
        "owner",
        {
            "workflow_key": "creation-demo",
            "workflow_version": 1,
            "model_id": "creation-demo",
            "state": "published",
            "review_approved": True,
            "smoke_test_kind": "real",
            "active": True,
            "sha256": "h1",
            "manifest": manifest,
            "api_graph": tmpl_graph,
            "object_info": tmpl_info,
        },
    )
    wf2 = repo.create(
        "workflows",
        "owner",
        {
            "workflow_key": "creation-demo",
            "workflow_version": 2,
            "model_id": "creation-demo",
            "state": "published",
            "review_approved": True,
            "smoke_test_kind": "real",
            "active": False,
            "sha256": "h2",
            "manifest": manifest,
            "api_graph": tmpl_graph,
            "object_info": tmpl_info,
        },
    )

    with TestClient(app) as client:
        # Admin token accesses /comfy/creation directly.
        st_resp = client.get("/comfy/creation/system_stats", headers=auth)
        assert st_resp.status_code == 200
        assert st_resp.json()["system"]["comfyui_version"] == "Studio"

        # Scoped to wf2 via X-Studio-Workflow-Id header.
        oi_resp = client.get(
            "/comfy/creation/object_info",
            headers={**auth, "X-Studio-Workflow-Id": wf2["id"]},
        )
        assert oi_resp.status_code == 200
        assert "KSampler" in oi_resp.json()

        # Native SillyTavern API template generation & check.
        graph, info = _sample_comfy_graph_and_info()
        async def fake_fetch(app_obj, repo_obj, owner_id, *, required=False):
            return info

        monkeypatch.setattr("app.native_routes.fetch_live_native_object_info", fake_fetch)
        chk = client.post(
            "/api/gpu/native/api-check",
            headers=auth,
            json={"workflow": graph, "generate_template": True, "check_live_nodes": True},
        )
        assert chk.status_code == 200, chk.text
        cdata = chk.json()["data"]
        assert cdata["ok"] is True
        assert set(cdata["known_markers"]) == {"%prompt%", "%negative_prompt%", "%seed%", "%width%", "%height%"}
        assert cdata["template"]["2"]["inputs"]["text"] == "%prompt%"
        assert cdata["template"]["3"]["inputs"]["text"] == "%negative_prompt%"
        assert cdata["template"]["5"]["inputs"]["seed"] == "%seed%"
        assert cdata["live_nodes"]["checked"] is True
        assert cdata["live_nodes"]["missing_classes"] == []

        # Approved key mismatch check.
        key_resp = client.post(
            "/api/gpu/native/api-keys",
            headers=auth,
            json={"name": "ST-Approved", "mode": "approved", "auto_start": False, "workflow": cdata["template"]},
        )
        assert key_resp.status_code == 201
        key_id = key_resp.json()["data"]["id"]
        ok_match = client.post(
            "/api/gpu/native/api-check",
            headers=auth,
            json={"workflow": cdata["template"], "key_id": key_id, "check_live_nodes": False},
        ).json()["data"]
        assert ok_match["approved_check"]["matched"] is True

        # Mutate a fixed field -> mismatch!
        mutated = copy.deepcopy(cdata["template"])
        mutated["7"]["inputs"]["filename_prefix"] = "tampered"
        bad_match = client.post(
            "/api/gpu/native/api-check",
            headers=auth,
            json={"workflow": mutated, "key_id": key_id, "check_live_nodes": False},
        ).json()["data"]
        assert bad_match["approved_check"]["matched"] is False
        assert bad_match["ok"] is False
        assert wf1["id"] != wf2["id"]


def test_cli_end_to_end_models_native_api_workflow_and_mock_gen(monkeypatch, tmp_path, capsys):
    store, repo, _ = _setup_app(monkeypatch, tmp_path)
    # Seed one exact model and one near-duplicate model in model_library.
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "my_model_fp8.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 4_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "huggingface",
        },
    )
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "anime_style_painterly_v2.safetensors",
            "model_type": "loras",
            "state": "ready",
            "sha256": "b" * 64,
            "size": 200_000_000,
            "drive_file_id": "1ZzYyXxWwVvUuTtSsRrQqPpOoNnMmLlKk",
            "source": "civitai",
        },
    )

    graph, info = _sample_comfy_graph_and_info()
    # Add a LoRA node referencing a near-duplicate name to test dedupe_report.
    graph["10"] = {
        "class_type": "LoraLoader",
        "inputs": {
            "model": ["1", 0],
            "clip": ["1", 1],
            "lora_name": "anime_style_painterly_v3.safetensors",
            "strength_model": 0.8,
            "strength_clip": 0.8,
        },
    }
    info["LoraLoader"] = {
        "input": {
            "required": {
                "model": ["MODEL"],
                "clip": ["CLIP"],
                "lora_name": [["anime_style_painterly_v3.safetensors"]],
                "strength_model": ["FLOAT", {"min": -2.0, "max": 2.0}],
                "strength_clip": ["FLOAT", {"min": -2.0, "max": 2.0}],
            }
        },
        "output": ["MODEL", "CLIP"],
    }

    wf_file = tmp_path / "wf.json"
    info_file = tmp_path / "info.json"
    wf_file.write_text(json.dumps(graph), encoding="utf-8")
    info_file.write_text(json.dumps(info), encoding="utf-8")

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "agent-admin-tok", client=http_client)

        def run_cli(*argv: str):
            code = cli_main(list(argv), client=studio)
            out = capsys.readouterr().out
            return code, json.loads(out)

        # 1. status
        code, st_out = run_cli("status")
        assert code == 0 and st_out["health"]["status"] == "ok"

        # 2. models inspect + dedupe_report
        code, mi_out = run_cli("models", "inspect", str(wf_file))
        assert code == 0
        dedupe = mi_out["dedupe_report"]
        assert len(dedupe["ready_exact"]) == 1
        assert len(dedupe["suspected_duplicates"]) == 1
        assert dedupe["suspected_duplicates"][0]["near_duplicates"][0]["filename"] == "anime_style_painterly_v2.safetensors"

        # 3. native-api template + check
        st_native_file = tmp_path / "st-native.json"
        code, nat_out = run_cli("native-api", "template", str(wf_file), "-o", str(st_native_file), "--no-live-check")
        assert code == 0 and st_native_file.is_file()
        assert "%prompt%" in nat_out["known_markers"]

        code, chk_out = run_cli("native-api", "check", str(st_native_file), "--no-live-check")
        assert code == 0 and chk_out["ok"] is True

        # 4. workflow scaffold -> upsert (import) -> edit -> upsert (in-place update)
        draft_file = tmp_path / "draft.json"
        code, sc_out = run_cli(
            "workflow", "scaffold", str(wf_file),
            "--object-info", str(info_file),
            "--key", "cli-test-wf",
            "--model-id", "cli-test-model",
            "-o", str(draft_file),
        )
        assert code == 0 and draft_file.is_file()
        assert sc_out["report"]["validation_ok"] is True

        code, up1 = run_cli("workflow", "upsert", str(draft_file))
        assert code == 0 and up1["action"] == "imported"
        assert up1["validation"]["state"] == "validated"
        wf_id = up1["workflow"]["id"]

        draft_data = json.loads(draft_file.read_text(encoding="utf-8"))
        draft_data["manifest"]["description"] = "second revision via cli"
        draft_file.write_text(json.dumps(draft_data), encoding="utf-8")

        code, up2 = run_cli("workflow", "upsert", str(draft_file))
        assert code == 0 and up2["action"] == "updated"
        assert up2["workflow"]["id"] == wf_id
        assert up2["validation"]["state"] == "validated"

        # 5. gen run (mock workflow, no real GPU)
        code, gen_out = run_cli("gen", "run", "demo-mock", "--provider", "mock", "--prompt", "cli mock test")
        assert code == 0 and gen_out["job"]["workflow_key"] == "demo-mock"


def test_cli_native_start_prep_restart_contracts_against_real_routes(monkeypatch, tmp_path, capsys):
    import app.native_model_api as native_model_api
    import app.native_routes as native_routes
    from app.gpu import native as native_mod
    from app.gpu import native_restart as native_restart_mod

    store, repo, _ = _setup_app(monkeypatch, tmp_path)
    captured: dict = {}

    # 1. Verify native start passes strict native_routes validation (spec + Idempotency-Key).
    def fake_admit(repo_obj, owner_id, body, idem_key):
        captured["start_body"] = body
        captured["start_idem"] = idem_key
        return {"id": "job-native-1", "state": "queued", "warnings": []}

    monkeypatch.setattr(native_mod, "admit", fake_admit)

    # 2. Verify native restart passes strict native_routes validation ({"instance_id": ...} + Idempotency-Key).
    def fake_restart_submit(repo_obj, owner_id, instance_id, idem_key):
        captured["restart_instance_id"] = instance_id
        captured["restart_idem"] = idem_key
        return "restart-123"

    monkeypatch.setattr(native_restart_mod, "submit", fake_restart_submit)

    # 3. Verify native prep against real /api/gpu/native/model-preparation & /{ident}.
    prep_calls: list[dict] = []
    prep_ident = "a" * 32
    prep_polls = [
        {
            "id": prep_ident,
            "state": "preparing",
            "partial_disk_limit": False,
            "models": [
                {"category": "vae", "name": "ae.safetensors", "state": "ready"},
                {
                    "category": "text_encoders",
                    "name": "qwen3.5_9b.safetensors",
                    "state": "downloading",
                    "bytes": int(14.2 * 1024**3),
                    "total": int(18.8 * 1024**3),
                },
            ],
        },
        {
            "id": prep_ident,
            "state": "partial_disk_limit",
            "partial_disk_limit": True,
            "models": [
                {"category": "vae", "name": "ae.safetensors", "state": "ready"},
                {
                    "category": "text_encoders",
                    "name": "qwen3.5_9b.safetensors",
                    "state": "skipped_disk_limit",
                    "disk_space_limit": True,
                },
            ],
        },
    ]

    fake_lease = {
        "id": "lease-native-1",
        "owner_id": "owner",
        "instance_id": "inst-native-1",
        "native_comfy": True,
        "native_ready": True,
        "native_model_storage": {"model_storage_mode": "local"},
    }
    monkeypatch.setattr(native_mod, "active_lease", lambda r, o: fake_lease)
    monkeypatch.setattr(native_mod, "lease_storage", lambda r, lease: {"model_storage_mode": "local"})
    monkeypatch.setattr(native_mod, "begin_write", lambda *a, **kw: None)
    monkeypatch.setattr(native_mod, "update_write", lambda *a, **kw: None)
    monkeypatch.setattr(native_mod, "model_channel_for", lambda *a, **kw: "chan-token")

    async def fake_backend_async(*a, **kw):
        return "http://native.local", {}

    from contextlib import asynccontextmanager

    import httpx

    def fake_probe_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            return httpx.Response(200, json={"system": {"comfyui_version": "0.3.0"}})
        if request.url.path == "/studio_native/state":
            return httpx.Response(200, json={"lease_id": "lease-native-1", "disk_free_bytes": 10**10})
        return httpx.Response(404, json={})

    @asynccontextmanager
    async def fake_http_client(app_obj, *, timeout=None):
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake_probe_handler)) as c:
            yield c

    monkeypatch.setattr(native_mod, "backend_async", fake_backend_async)
    monkeypatch.setattr(native_routes, "_http_client", fake_http_client)

    async def fake_model_start(client, base, headers, repo_obj, lease, workflow, deps, *, visual, workflow_ref=None):
        prep_calls.append({"workflow": workflow, "workflow_ref": workflow_ref, "visual": visual})
        return {"id": prep_ident, "state": "preparing"}

    async def fake_model_rpc(client, method, base, headers, suffix, *, body=None, timeout=20):
        if suffix == f"/prepare/{prep_ident}":
            return prep_polls.pop(0) if prep_polls else {"id": prep_ident, "state": "ready", "models": []}
        raise AssertionError(f"Unexpected RPC {method} {suffix}")

    monkeypatch.setattr(native_model_api, "start", fake_model_start)
    monkeypatch.setattr(native_model_api, "rpc", fake_model_rpc)
    monkeypatch.setattr("time.sleep", lambda _s: None)

    graph, _ = _sample_comfy_graph_and_info()
    api_file = tmp_path / "api.json"
    canvas_file = tmp_path / "canvas.json"
    wrapped_file = tmp_path / "wrapped.json"
    api_file.write_text(json.dumps(graph), encoding="utf-8")
    canvas_file.write_text(json.dumps({"nodes": [{"id": 1, "type": "SaveImage"}], "links": []}), encoding="utf-8")
    wrapped_file.write_text(json.dumps({"prompt": graph}), encoding="utf-8")

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "agent-admin-tok", client=http_client)

        def run_cli(*argv: str):
            code = cli_main(list(argv), client=studio)
            cap = capsys.readouterr()
            return code, json.loads(cap.out), cap.err

        # Start with --gpu L4 --storage local -> sends spec + Idempotency-Key.
        code, start_out, _ = run_cli("native", "start", "--gpu", "L4", "--storage", "local")
        assert code == 0, start_out
        assert start_out["job_id"] == "job-native-1"
        assert captured["start_body"]["spec"] == {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
        assert captured["start_body"]["model_storage_mode"] == "local"
        assert "compute_spec" not in captured["start_body"]
        assert captured["start_idem"].startswith("native-start-")

        # Prep API JSON, Canvas JSON, and wrapped {"prompt": ...} JSON -> all accepted without 422.
        for path in (api_file, canvas_file, wrapped_file):
            code, prep_out, _ = run_cli("native", "prep", str(path))
            assert code == 0, prep_out
            assert prep_out["id"] == prep_ident
        assert prep_calls[0]["workflow"] == {"prompt": graph}
        assert prep_calls[1]["workflow"] == {"workflow": {"nodes": [{"id": 1, "type": "SaveImage"}], "links": []}}
        assert prep_calls[2]["workflow"] == {"prompt": graph}

        # Prep via --ref comfy:demo.json --wait -> prints download progress and terminates on partial_disk_limit.
        code, ref_out, err = run_cli("native", "prep", "--ref", "comfy:demo.json", "--wait")
        assert code == 0, ref_out
        assert prep_calls[3]["workflow_ref"] == {"source": "comfy", "path": "demo.json"}
        assert ref_out["final"]["state"] == "partial_disk_limit"
        assert "ready=1/2" in err
        assert "qwen3.5_9b.safetensors" in err
        assert "14.2 GB/18.8 GB (75%)" in err

        # Restart auto-detects instance_id from native status + sends Idempotency-Key.
        code, res_out, _ = run_cli("native", "restart")
        assert code == 0, res_out
        assert res_out["restart_id"] == "restart-123"
        assert captured["restart_instance_id"] == "inst-native-1"
        assert captured["restart_idem"].startswith("native-restart-")

        # ccs status reports native.active as a real boolean with state/stage.
        code, st_out, _ = run_cli("status")
        assert code == 0, st_out
        assert st_out["native"]["active"] is True
        assert st_out["native"]["instance_id"] == "inst-native-1"

        # wait_native_ready fails fast when /api/gpu/native/status reports flat state="failed".
        monkeypatch.setattr(
            studio,
            "native_status",
            lambda: {"ready": False, "state": "failed", "stage": "allocate", "error_code": "ALLOC_FAIL", "error": "no gpu"},
        )
        code, fail_out, fail_err = run_cli("native", "start", "--gpu", "L4", "--wait")
        assert code == 1
        assert fail_out["code"] == "ALLOC_FAIL"
        assert "state=failed" in fail_err
        assert native_routes is not None


def test_cli_native_workflows_queue_wait_plugins_logs_and_run_prep(monkeypatch, tmp_path, capsys):
    import hashlib

    import httpx

    monkeypatch.setattr("time.sleep", lambda _s: None)

    state: dict = {
        "local_mode": True,
        "workflows": {},
        "queue_running": [],
        "queue_pending": [[1, "prompt-1"]],
        "history": {},
        "history_polls": 0,
        "prep_started": 0,
        "logs_raw_404": False,
        "requests": [],
    }
    png_bytes = b"\x89PNG\r\n\x1a\nfake-image-bytes"

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        raw_path = request.url.raw_path.decode("ascii")
        state["requests"].append((request.method, raw_path))

        # Native workflows control plane
        if path == "/api/gpu/native/workflows" and request.method == "GET":
            if not state["local_mode"]:
                return httpx.Response(
                    409,
                    json={"data": None, "error": {"code": "NATIVE_NOT_LOCAL", "message": "not local"}},
                )
            items = [{"source": "comfy", "path": k, "size": len(v)} for k, v in sorted(state["workflows"].items())]
            return httpx.Response(200, json={"data": {"workflows": items}, "error": None})

        if path == "/api/gpu/native/workflows" and request.method == "POST":
            if not state["local_mode"]:
                return httpx.Response(
                    409,
                    json={"data": None, "error": {"code": "NATIVE_NOT_LOCAL", "message": "not local"}},
                )
            body = json.loads(request.content)
            rel = body["name"]
            if rel in state["workflows"] and not body.get("overwrite"):
                return httpx.Response(
                    409,
                    json={"data": None, "error": {"code": "NATIVE_WORKFLOW_EXISTS", "message": "exists"}},
                )
            formatted = json.dumps(body["workflow"], ensure_ascii=False, indent=2).encode("utf-8")
            state["workflows"][rel] = formatted
            return httpx.Response(
                201,
                json={"data": {"workflow": {"source": "comfy", "path": rel, "size": len(formatted)}}, "error": None},
            )

        # ComfyUI userdata fallback & readback
        if path == "/comfy/native/v2/userdata" and request.method == "GET":
            return httpx.Response(
                200,
                json=[{"path": k, "type": "file", "size": len(v)} for k, v in sorted(state["workflows"].items())],
            )

        if raw_path.startswith("/comfy/native/userdata/"):
            encoded = raw_path.split("?", 1)[0].removeprefix("/comfy/native/userdata/")
            from urllib.parse import unquote

            decoded = unquote(encoded)
            assert decoded.startswith("workflows/"), decoded
            rel = decoded.removeprefix("workflows/")
            if request.method == "GET":
                if rel not in state["workflows"]:
                    return httpx.Response(404, json={"error": "not found"})
                return httpx.Response(200, content=state["workflows"][rel], headers={"Content-Type": "application/json"})
            if request.method == "POST":
                state["workflows"][rel] = request.content
                return httpx.Response(200, json={"path": decoded, "size": len(request.content)})

        # Native prep
        if path == "/api/gpu/native/model-preparation" and request.method == "POST":
            if not state["local_mode"]:
                return httpx.Response(
                    409,
                    json={"data": None, "error": {"code": "NATIVE_NOT_LOCAL", "message": "not local"}},
                )
            state["prep_started"] += 1
            return httpx.Response(202, json={"data": {"id": "b" * 32, "state": "preparing"}, "error": None})

        if path == f"/api/gpu/native/model-preparation/{'b' * 32}" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": "b" * 32,
                        "state": "ready",
                        "models": [{"category": "checkpoints", "name": "m.safetensors", "state": "ready"}],
                    },
                    "error": None,
                },
            )

        # Prompt / queue / interrupt / history / view
        if path == "/comfy/native/prompt" and request.method == "POST":
            return httpx.Response(200, json={"prompt_id": "prompt-1"})

        if path == "/comfy/native/queue" and request.method == "GET":
            return httpx.Response(
                200,
                json={"queue_running": state["queue_running"], "queue_pending": state["queue_pending"]},
            )

        if path == "/comfy/native/queue" and request.method == "POST":
            body = json.loads(request.content)
            if body.get("clear"):
                state["queue_pending"] = []
            for pid in body.get("delete") or []:
                state["queue_pending"] = [row for row in state["queue_pending"] if row[1] != pid]
            return httpx.Response(200, json={})

        if path == "/comfy/native/interrupt" and request.method == "POST":
            return httpx.Response(200, json={"interrupted": True})

        if path == "/comfy/native/history" and request.method == "GET":
            return httpx.Response(200, json=state["history"])

        if path == "/comfy/native/history/prompt-1" and request.method == "GET":
            state["history_polls"] += 1
            if state["history_polls"] == 1:
                return httpx.Response(200, json={})
            if state["history_polls"] == 2:
                state["queue_pending"] = []
                state["queue_running"] = [[1, "prompt-1"]]
                return httpx.Response(200, json={})
            entry = {
                "status": {"status_str": "success", "messages": []},
                "outputs": {"7": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}},
            }
            state["history"]["prompt-1"] = entry
            return httpx.Response(200, json={"prompt-1": entry})

        if path == "/comfy/native/view" and request.method == "GET":
            return httpx.Response(200, content=png_bytes, headers={"Content-Type": "image/png"})

        # Plugins
        if path == "/api/gpu/native/plugins" and request.method == "GET":
            return httpx.Response(
                200,
                json={"data": {"offline": False, "durable": True, "manifest": {"generation": "gen1", "plugins": []}}, "error": None},
            )
        if path == "/comfy/native/v2/customnode/installed" and request.method == "GET":
            return httpx.Response(200, json={"comfyui-manager": {"ver": "3.0.0", "enabled": True}})

        # Logs
        if path == "/comfy/native/internal/logs/raw" and request.method == "GET":
            if state["logs_raw_404"]:
                return httpx.Response(404, json={"error": "not found"})
            return httpx.Response(
                200,
                json={
                    "entries": [
                        {"t": "10:00:01", "m": "line 1\n"},
                        {"t": "10:00:02", "m": "lora key not loaded: foo\n"},
                        {"t": "10:00:03", "m": "done\n"},
                    ]
                },
            )
        if path == "/comfy/native/internal/logs" and request.method == "GET":
            return httpx.Response(200, text="plain1\nplain2\nplain3\n")

        return httpx.Response(404, json={"error": f"unhandled {request.method} {raw_path}"})

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(base_url="https://studio.test", transport=transport)
    studio = StudioClient("https://studio.test", "tok", client=http_client)

    def run_cli(*argv: str):
        code = cli_main(list(argv), client=studio)
        cap = capsys.readouterr()
        return code, json.loads(cap.out), cap.err

    canvas_doc = {"nodes": [{"id": 1, "type": "SaveImage"}], "links": []}
    canvas_file = tmp_path / "demo_canvas.json"
    canvas_file.write_text(json.dumps(canvas_doc), encoding="utf-8")

    # 1. workflows push (control plane + readback SHA-256 + refresh) & pull
    code, pushed, _ = run_cli("native", "workflows", "push", str(canvas_file), "--name", "sub/my_wf.json", "--overwrite")
    assert code == 0, pushed
    assert pushed["via"] == "control_plane"
    assert pushed["path"] == "sub/my_wf.json"
    assert pushed["readback"]["json_equal"] is True
    assert pushed["readback"]["sha256"] == hashlib.sha256(state["workflows"]["sub/my_wf.json"]).hexdigest()
    assert pushed["refreshed_workflow_count"] == 1
    assert ("GET", "/comfy/native/userdata/workflows%2Fsub%2Fmy_wf.json") in state["requests"]

    pulled_file = tmp_path / "pulled.json"
    code, pulled, _ = run_cli("native", "workflows", "pull", "sub/my_wf.json", "-o", str(pulled_file))
    assert code == 0, pulled
    assert pulled["sha256"] == pushed["readback"]["sha256"]
    assert json.loads(pulled_file.read_text(encoding="utf-8")) == canvas_doc

    # Reject path traversal
    code, bad_path, _ = run_cli("native", "workflows", "pull", "../secret.json")
    assert code == 1 and bad_path["code"] == "CLI_INPUT"

    # Fallback to userdata in drive_mount mode
    state["local_mode"] = False
    code, listed_dm, _ = run_cli("native", "workflows", "list")
    assert code == 0 and listed_dm["via"] == "userdata" and len(listed_dm["workflows"]) == 1

    code, pushed_dm, _ = run_cli("native", "workflows", "push", str(canvas_file), "--name", "dm.json", "--overwrite")
    assert code == 0 and pushed_dm["via"] == "userdata"
    assert pushed_dm["readback"]["exact_bytes_match"] is True

    # 2. queue / interrupt / wait (with queue progress on stderr) / history
    code, q_out, _ = run_cli("native", "queue")
    assert code == 0 and q_out["pending_prompt_ids"] == ["prompt-1"]

    wait_dir = tmp_path / "wait-out"
    code, wait_out, wait_err = run_cli("native", "wait", "prompt-1", "--out", str(wait_dir))
    assert code == 0, wait_out
    assert wait_out["status"] == "success"
    assert len(wait_out["saved_paths"]) == 1
    assert (wait_dir / "out.png").read_bytes() == png_bytes
    assert "state=queued pos=1" in wait_err
    assert "state=running" in wait_err

    code, hist_out, _ = run_cli("native", "history", "prompt-1")
    assert code == 0 and "prompt-1" in hist_out

    state["queue_pending"] = [[2, "p2"], [3, "p3"]]
    code, qdel, _ = run_cli("native", "queue", "--delete", "p2")
    assert code == 0 and qdel["queue"]["queue_pending"] == [[3, "p3"]]
    code, qclr, _ = run_cli("native", "queue", "--clear")
    assert code == 0 and qclr["queue"]["queue_pending"] == []

    code, intr, _ = run_cli("native", "interrupt")
    assert code == 0 and intr["interrupted"] is True

    # 3. native run --prep (drive_mount skips prep gracefully; local runs prep first)
    graph, _ = _sample_comfy_graph_and_info()
    api_file = tmp_path / "run_api.json"
    api_file.write_text(json.dumps(graph), encoding="utf-8")
    state["history_polls"] = 2  # finish immediately on next history check
    code, run_dm, run_dm_err = run_cli("native", "run", str(api_file), "--prep")
    assert code == 0, run_dm
    assert run_dm["prep"] == {"skipped": True, "reason": "drive_mount"}
    assert "skipped (drive_mount mode)" in run_dm_err

    state["local_mode"] = True
    state["history_polls"] = 2
    code, run_local, _ = run_cli("native", "run", str(api_file), "--prep")
    assert code == 0, run_local
    assert state["prep_started"] == 1
    assert run_local["prep"]["final"]["state"] == "ready"

    # 4. plugins (Studio + live Manager) & --no-live
    code, pl_out, _ = run_cli("native", "plugins")
    assert code == 0
    assert pl_out["studio"]["durable"] is True
    assert pl_out["live_installed"]["comfyui-manager"]["ver"] == "3.0.0"

    code, pl_nolive, _ = run_cli("native", "plugins", "--no-live")
    assert code == 0 and "live_installed" not in pl_nolive

    # 5. logs (/internal/logs/raw + fallback to /internal/logs)
    code, log_out, _ = run_cli("native", "logs", "--tail", "2", "--raw")
    assert code == 0
    assert log_out["source"] == "/internal/logs/raw"
    assert log_out["returned_lines"] == 2
    assert any("lora key not loaded" in line for line in log_out["lines"])
    assert len(log_out["entries"]) == 2

    state["logs_raw_404"] = True
    code, log_fb, _ = run_cli("native", "logs", "--tail", "2")
    assert code == 0
    assert log_fb["source"] == "/internal/logs"
    assert log_fb["lines"] == ["plain2", "plain3"]
    http_client.close()


def test_scaffold_53bit_seed_and_duplicate_physical_model_dedupe(monkeypatch, tmp_path):
    store, repo, auth = _setup_app(monkeypatch, tmp_path)
    # Two library entries pointing to the exact same physical Drive file + sha256.
    m1 = repo.create(
        "model_library",
        "owner",
        {
            "filename": "my_model_fp8.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 4_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "huggingface",
        },
    )
    m2 = repo.create(
        "model_library",
        "owner",
        {
            "filename": "my_model_fp8.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 4_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "https",
        },
    )
    graph, info = _sample_comfy_graph_and_info()
    # Real ComfyUI KSampler allows 64-bit seeds.
    info["KSampler"]["input"]["required"]["seed"] = ["INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}]

    with TestClient(app) as client:
        resp = client.post(
            "/api/gpu/workflows/scaffold",
            headers=auth,
            json={
                "api_graph": graph,
                "object_info": info,
                "workflow_key": "dedupe-53bit",
                "model_id": "dedupe-model",
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()["data"]
        draft, report = data["draft"], data["report"]
        assert report["missing_models"] == []
        assert report["ready_for_review"] is True
        assert len(report["filename_matched_models"]) == 1
        assert set(report["filename_matched_models"][0]["deduplicated_candidate_ids"]) == {m1["id"], m2["id"]}
        assert draft["manifest"]["parameters"]["seed"]["max"] == 9007199254740991
        assert "negative_prompt" in draft["manifest"]["parameters"]

        # Distinct physical files with the same filename must remain ambiguous (missing_models).
        repo.create(
            "model_library",
            "owner",
            {
                "filename": "my_model_fp8.safetensors",
                "model_type": "checkpoints",
                "state": "ready",
                "sha256": "b" * 64,
                "size": 4_100_000_000,
                "drive_file_id": "2ZyXwVuTsRqPoNmLkJiHgFeDcBa987654",
                "source": "https",
            },
        )
        resp2 = client.post(
            "/api/gpu/workflows/scaffold",
            headers=auth,
            json={
                "api_graph": graph,
                "object_info": info,
                "workflow_key": "ambiguous-dup",
                "model_id": "ambiguous-model",
            },
        )
        assert resp2.status_code == 200
        assert len(resp2.json()["data"]["report"]["missing_models"]) == 1


def test_creation_api_export_and_check_all_six_placeholders_with_53bit_seed(monkeypatch, tmp_path, capsys):
    store, repo, auth = _setup_app(monkeypatch, tmp_path)
    graph, info = _sample_comfy_graph_and_info()
    info["KSampler"]["input"]["required"]["seed"] = ["INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}]
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "my_model_fp8.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 4_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "huggingface",
        },
    )

    with TestClient(app) as client:
        sc = client.post(
            "/api/gpu/workflows/scaffold",
            headers=auth,
            json={"api_graph": graph, "object_info": info, "workflow_key": "st-all6", "model_id": "st-all6-m"},
        ).json()["data"]
        draft = sc["draft"]
        wf_row = client.post("/api/gpu/workflows/import", headers=auth, json=draft).json()["data"]
        # Mark model & workflow published with real smoke for Creation API eligibility.
        model_row = next(m for m in repo.list("models", "owner") if m.get("model_id") == "st-all6-m")
        repo.update("models", model_row["id"], {"enabled": True, "review_approved": True, "license_accepted": True}, "owner")
        repo.update(
            "workflows",
            wf_row["id"],
            {"state": "published", "active": True, "review_approved": True, "smoke_test_kind": "real"},
            "owner",
        )

        studio = StudioClient("http://testserver", "agent-admin-tok", client=client)

        def run_cli(*argv: str):
            code = cli_main(list(argv), client=studio)
            out = capsys.readouterr()
            return code, json.loads(out.out), out.err

        st_file = tmp_path / "st-creation.json"
        code, exp, _ = run_cli(
            "creation-api",
            "export",
            wf_row["id"],
            "--prompt-prefix",
            "masterpiece, trigger_style",
            "-o",
            str(st_file),
        )
        assert code == 0, exp
        assert exp["check"]["status"] == "matched", exp
        exported_tpl = json.loads(st_file.read_text(encoding="utf-8"))
        assert exported_tpl["2"]["inputs"]["text"] == "masterpiece, trigger_style%nl%%prompt%"
        assert exported_tpl["3"]["inputs"]["text"] == "%negative_prompt%"
        assert exported_tpl["4"]["inputs"]["width"] == "%width%"
        assert exported_tpl["4"]["inputs"]["height"] == "%height%"
        assert exported_tpl["5"]["inputs"]["seed"] == "%seed%"

        # Default creation-api check auto-substitutes all 6 placeholders including 53-bit seed.
        code, chk, _ = run_cli("creation-api", "check", str(st_file))
        assert code == 0, chk
        assert chk["status"] == "matched"
        assert chk["substituted"] is True
        assert chk["sample_values"]["seed"] == 7525368325651798
        matched_params = chk["matches"][0]["params"]
        assert matched_params["seed"] == 7525368325651798
        assert matched_params["width"] == 1024
        assert matched_params["height"] == 1024
        assert "masterpiece, trigger_style\n" in matched_params["prompt"]

        # --no-substitute skips placeholder replacement so check reports unmatched.
        code, chk_raw, _ = run_cli("creation-api", "check", str(st_file), "--no-substitute")
        assert code == 0, chk_raw
        assert chk_raw["status"] == "unmatched"
        assert chk_raw["substituted"] is False


def test_cli_p0_p1_p2_models_accounts_jobs_redaction_object_info_and_workflow_list(tmp_path, capsys):
    import httpx

    state: dict = {
        "prepare_calls": [],
        "model_polls": 0,
        "job_polls": 0,
        "cancelled_jobs": [],
        "requests": [],
        "submitted_job_bodies": [],
    }
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

    def handler(request: httpx.Request) -> httpx.Response:
        raw_path = request.url.raw_path.decode("ascii")
        path = request.url.path
        state["requests"].append((request.method, raw_path))

        # Model Library: list, resolve, add, prepare, detail, tasks, cancel
        if path == "/api/gpu/model-library" and request.method == "GET":
            return httpx.Response(200, json={"data": {"items": [], "query": dict(request.url.params)}, "error": None})
        if path == "/api/gpu/model-library/resolve" and request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "files": [
                            {
                                "filename": "demo.safetensors",
                                "download_url": "https://hf.co/demo.safetensors",
                                "source_url": "https://hf.co/demo",
                                "source": "huggingface",
                                "model_type": "checkpoints",
                            }
                        ]
                    },
                    "error": None,
                },
            )
        if path == "/api/gpu/model-library" and request.method == "POST":
            body = json.loads(request.content)
            initial_state = "ready" if body.get("filename") == "already_ready.safetensors" else "pending"
            return httpx.Response(
                201,
                json={"data": {"id": "mod-12345678", "state": initial_state, "filename": body["filename"]}, "error": None},
            )
        if path == "/api/gpu/model-library/mod-12345678/prepare" and request.method == "POST":
            state["prepare_calls"].append(json.loads(request.content))
            return httpx.Response(202, json={"data": {"id": "task-1", "model_id": "mod-12345678", "state": "pending"}, "error": None})
        if path == "/api/gpu/model-library/mod-12345678" and request.method == "GET":
            state["model_polls"] += 1
            st = "downloading" if state["model_polls"] == 1 else "ready"
            return httpx.Response(200, json={"data": {"id": "mod-12345678", "state": st, "filename": "demo.safetensors"}, "error": None})
        if path == "/api/gpu/model-library/tasks" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "task-1",
                            "model_id": "mod-12345678",
                            "state": "downloading",
                            "bytes": 512 * 1024 * 1024,
                            "total": 1024 * 1024 * 1024,
                            "speed": 64 * 1024 * 1024,
                            "attempt": 1,
                        }
                    ],
                    "error": None,
                },
            )
        if path == "/api/gpu/model-library/tasks/task-1/cancel" and request.method == "POST":
            return httpx.Response(200, json={"data": {"id": "task-1", "state": "cancelled"}, "error": None})

        # Workflows (compact list vs full & dynamic gen run param mapping)
        if path == "/api/gpu/workflows" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "wf-1",
                            "workflow_key": "wf-new",
                            "workflow_version": "1.0.0",
                            "model_id": "m1",
                            "state": "published",
                            "active": True,
                            "review_approved": True,
                            "smoke_test_kind": "real",
                            "manifest": {
                                "title": "New WF",
                                "modality": "image",
                                "compute_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                                "parameters": {"prompt": {"type": "string"}, "negative_prompt": {"type": "string"}, "seed": {"type": "integer"}},
                            },
                            "api_graph": {"1": {"class_type": "KSampler", "inputs": {}}},
                            "object_info": {"KSampler": {"big": "payload" * 50}},
                        },
                        {
                            "id": "wf-2",
                            "workflow_key": "wf-legacy",
                            "workflow_version": "1.0.0",
                            "model_id": "m2",
                            "state": "draft",
                            "active": False,
                            "manifest": {
                                "title": "Legacy WF",
                                "parameters": {"prompt": {"type": "string"}, "negative": {"type": "string"}},
                            },
                            "api_graph": {},
                            "object_info": {},
                        },
                    ],
                    "error": None,
                },
            )
        if path == "/api/gpu/projects" and request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "proj-1", "title": "Default"}], "error": None})
        if path == "/api/gpu/jobs" and request.method == "POST":
            body = json.loads(request.content)
            state["submitted_job_bodies"].append(body)
            return httpx.Response(202, json={"data": {"id": "job-gen-1", "state": "completed"}, "error": None})

        # Accounts
        if path == "/api/gpu/accounts" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "account_id": "acc-busy",
                            "alias": "A100 Account",
                            "status": "connected",
                            "enabled": True,
                            "archived": False,
                            "allow_allocation": True,
                            "colab_connected": True,
                            "drive_connected": True,
                            "active_instance_count": 1,
                            "instance_count": 2,
                            "authorization": {"colab": {"connected": True}},
                        },
                        {
                            "account_id": "acc-idle",
                            "alias": "Idle Account",
                            "status": "connected",
                            "enabled": True,
                            "archived": False,
                            "allow_allocation": True,
                            "colab_connected": True,
                            "drive_connected": True,
                            "active_instance_count": 0,
                            "instance_count": 0,
                        },
                        {
                            "account_id": "acc-arch",
                            "alias": "Archived",
                            "status": "archived",
                            "enabled": False,
                            "archived": True,
                            "active_instance_count": 0,
                        },
                    ],
                    "error": None,
                },
            )

        # Jobs & Smoke max-attempts
        if path == "/api/gpu/workflows/wf-1/real-smoke" and request.method == "POST":
            return httpx.Response(202, json={"data": {"id": "job-smoke-1", "state": "queued"}, "error": None})
        if path == "/api/gpu/jobs" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "job-smoke-1", "state": "waiting_for_capacity", "stage": "allocating", "workflow_key": "wf-new"},
                        {"id": "job-done-1", "state": "completed", "stage": "completed", "workflow_key": "wf-new"},
                    ],
                    "error": None,
                },
            )
        if path == "/api/gpu/jobs/job-smoke-1" and request.method == "GET":
            state["job_polls"] += 1
            retries = 1 if state["job_polls"] == 1 else 2
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": "job-smoke-1",
                        "state": "waiting_for_capacity",
                        "stage": "allocating",
                        "allocation_retry": {
                            "enabled": True,
                            "active": True,
                            "attempt": retries + 1,
                            "retries_used": retries,
                            "max_retries": 20,
                            "last_error_code": "gpu_capacity_unavailable",
                        },
                    },
                    "error": None,
                },
            )
        if path == "/api/gpu/jobs/job-smoke-1/cancel" and request.method == "POST":
            state["cancelled_jobs"].append("job-smoke-1")
            return httpx.Response(200, json={"data": {"id": "job-smoke-1", "state": "cancelled"}, "error": None})

        # Secret redaction: creation-api status & native-api settings
        if path == "/api/gpu/creation-api" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "path_code": "SECRET_CREATION_CODE_12345",
                        "urls": {
                            "url_path": "https://studio.test/comfy/c/SECRET_CREATION_CODE_12345",
                            "strict": "https://studio.test/comfy/creation",
                        },
                        "keys": [],
                    },
                    "error": None,
                },
            )
        if path == "/api/gpu/native/api-settings" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "path_code": "SECRET_NATIVE_CODE_98765",
                        "urls": {"url_path": "https://studio.test/comfy/n/SECRET_NATIVE_CODE_98765"},
                    },
                    "error": None,
                },
            )

        # Creation API test with width/height
        if path == "/comfy/creation/prompt" and request.method == "POST":
            body = json.loads(request.content)
            assert body["prompt"]["4"]["inputs"]["width"] == 832
            assert body["prompt"]["4"]["inputs"]["height"] == 1216
            return httpx.Response(200, json={"prompt_id": "cp-1"})
        if path == "/comfy/creation/history/cp-1" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "cp-1": {
                        "status": {"status_str": "success"},
                        "outputs": {"7": {"images": [{"filename": "c.png", "subfolder": "", "type": "output"}]}},
                    }
                },
            )
        if path == "/comfy/creation/view" and request.method == "GET":
            return httpx.Response(200, content=png_bytes, headers={"Content-Type": "image/png"})

        # Native object-info multi-node & URL encoding
        if raw_path == "/comfy/native/object_info/KSampler" and request.method == "GET":
            return httpx.Response(200, json={"KSampler": {"input": {"required": {"seed": ["INT"]}}}})
        if raw_path == "/comfy/native/object_info/Image%20Saver" and request.method == "GET":
            return httpx.Response(200, json={"Image Saver": {"input": {"required": {"filename": ["STRING"]}}}})

        # Native workflows push trailing newline diff
        if path == "/api/gpu/native/workflows" and request.method == "POST":
            return httpx.Response(201, json={"data": {"workflow": {"source": "comfy", "path": "nl.json"}}, "error": None})
        if raw_path == "/comfy/native/userdata/workflows%2Fnl.json" and request.method == "GET":
            # Simulate older worker without trailing newline.
            return httpx.Response(200, content=b'{\n  "nodes": []\n}', headers={"Content-Type": "application/json"})

        return httpx.Response(404, json={"error": f"unhandled {request.method} {raw_path}"})

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(base_url="https://studio.test", transport=transport)
    studio = StudioClient("https://studio.test", "tok", client=http_client)
    # Speed up polling in unit tests.
    orig_wait_model = studio.wait_library_model
    studio.wait_library_model = lambda mid, **kw: orig_wait_model(mid, **{**kw, "poll_interval": 0.0})
    orig_wait_job = studio.wait_job
    studio.wait_job = lambda jid, **kw: orig_wait_job(jid, **{**kw, "poll_interval": 0.0})

    def run_cli(*argv: str):
        code = cli_main(list(argv), client=studio)
        cap = capsys.readouterr()
        return code, json.loads(cap.out), cap.err

    # P0: models add auto-calls /prepare and logs real /tasks bytes/total/speed on --wait
    code, added, err = run_cli("models", "add", "--url", "https://hf.co/demo", "--type", "checkpoints", "--wait")
    assert code == 0, added
    assert len(state["prepare_calls"]) == 1
    assert added["prepare"]["id"] == "task-1"
    assert added["final"]["state"] == "ready"
    assert "512.0 MB/1.0 GB (50%) 64.0 MB/s" in err

    # models add --no-prepare skips /prepare
    code, added_np, _ = run_cli("models", "add", "--url", "https://hf.co/demo", "--type", "checkpoints", "--no-prepare")
    assert code == 0, added_np
    assert len(state["prepare_calls"]) == 1

    # models prepare & cancel-task
    code, prepped, _ = run_cli("models", "prepare", "mod-12345678")
    assert code == 0 and prepped["prepare"]["id"] == "task-1"
    assert len(state["prepare_calls"]) == 2
    code, ctask, _ = run_cli("models", "cancel-task", "task-1")
    assert code == 0 and ctask["state"] == "cancelled"

    # P1 #5: models list passes --q, --state, --architecture
    code, mlist, _ = run_cli("models", "list", "--type", "loras", "--q", "qwen", "--state", "ready", "--architecture", "flux")
    assert code == 0
    assert mlist["query"] == {"model_type": "loras", "q": "qwen", "state": "ready", "architecture": "flux"}

    # P1 #5: workflow list defaults to ultra-slim summary; --full and workflow get return full/parameter_keys
    code, wlist, _ = run_cli("workflow", "list", "--state", "published")
    assert code == 0 and len(wlist["workflows"]) == 1
    assert "object_info" not in wlist["workflows"][0]
    assert "api_graph" not in wlist["workflows"][0]
    assert "parameter_keys" not in wlist["workflows"][0]
    assert wlist["workflows"][0]["accelerator"] == "L4"
    code, wget_sum, _ = run_cli("workflow", "get", "wf-new", "--summary")
    assert code == 0 and wget_sum["parameter_keys"] == ["prompt", "negative_prompt", "seed"]
    code, wfull, _ = run_cli("workflow", "list", "--full")
    assert code == 0 and "object_info" in wfull["workflows"][0]
    code, wget, _ = run_cli("workflow", "get", "wf-new")
    assert code == 0 and "object_info" in wget

    # P1 #3 bonus: gen run --negative maps dynamically to negative_prompt vs negative
    code, g1, _ = run_cli("gen", "run", "wf-new", "--prompt", "hi", "--negative", "bad")
    assert code == 0, g1
    assert state["submitted_job_bodies"][-1]["params"] == {"prompt": "hi", "negative_prompt": "bad"}
    code, g2, _ = run_cli("gen", "run", "wf-legacy", "--prompt", "hi", "--negative", "bad")
    assert code == 0, g2
    assert state["submitted_job_bodies"][-1]["params"] == {"prompt": "hi", "negative": "bad"}

    # P1 #4: accounts list (--idle-only, archived hidden by default)
    code, accs, _ = run_cli("accounts", "list")
    assert code == 0 and [a["account_id"] for a in accs["accounts"]] == ["acc-busy", "acc-idle"]
    assert "authorization" not in accs["accounts"][0]
    code, idle_accs, _ = run_cli("accounts", "list", "--idle-only")
    assert code == 0 and [a["account_id"] for a in idle_accs["accounts"]] == ["acc-idle"]
    assert idle_accs["accounts"][0]["idle"] is True

    # P1 #4: jobs list --active, jobs cancel, and workflow smoke --max-attempts auto-cancel
    code, jlist, _ = run_cli("jobs", "list", "--active")
    assert code == 0 and [j["id"] for j in jlist["jobs"]] == ["job-smoke-1"]
    code, smk, smk_err = run_cli("workflow", "smoke", "wf-1", "--gpu", "L4", "--wait", "--max-attempts", "2")
    assert code == 1 and smk["code"] == "MAX_ATTEMPTS_EXCEEDED"
    assert state["cancelled_jobs"] == ["job-smoke-1"]
    assert "attempt=2 retries=1 last_err=gpu_capacity_unavailable" in smk_err

    # P1 #5: default secret redaction vs --show-secrets
    code, cstat, _ = run_cli("creation-api", "status")
    assert code == 0 and cstat["secrets_redacted"] is True
    assert "SECRET_CREATION_CODE_12345" not in json.dumps(cstat)
    code, cstat_raw, _ = run_cli("creation-api", "status", "--show-secrets")
    assert code == 0 and cstat_raw["path_code"] == "SECRET_CREATION_CODE_12345"

    code, nset, _ = run_cli("native-api", "settings")
    assert code == 0 and nset["secrets_redacted"] is True
    assert "SECRET_NATIVE_CODE_98765" not in json.dumps(nset)
    code, nset_raw, _ = run_cli("native-api", "settings", "--show-secrets")
    assert code == 0 and nset_raw["path_code"] == "SECRET_NATIVE_CODE_98765"

    # P1 #2: creation-api test passes --width and --height
    tpl_file = tmp_path / "tpl.json"
    tpl_file.write_text(json.dumps({"4": {"class_type": "EmptyLatentImage", "inputs": {"width": "%width%", "height": "%height%"}}}), encoding="utf-8")
    code, ctest, _ = run_cli("creation-api", "test", str(tpl_file), "--width", "832", "--height", "1216", "--out", str(tmp_path / "cout"))
    assert code == 0, ctest
    assert ctest["status"] == "success" and len(ctest["saved_paths"]) == 1

    # P2 #6: native object-info multi --node with URL-encoded spaces + --keys-only
    code, oi, _ = run_cli("native", "object-info", "--node", "KSampler", "--node", "Image Saver")
    assert code == 0 and set(oi.keys()) == {"KSampler", "Image Saver"}
    code, oi_keys, _ = run_cli("native", "object-info", "--node", "KSampler", "--node", "Image Saver", "--keys-only")
    assert code == 0 and oi_keys == {"node_count": 2, "nodes": ["Image Saver", "KSampler"]}

    # P2 #7: native workflows push trailing newline normalization
    nl_file = tmp_path / "nl.json"
    nl_file.write_text('{\n  "nodes": []\n}\n', encoding="utf-8")
    code, nl_push, _ = run_cli("native", "workflows", "push", str(nl_file), "--name", "nl.json", "--overwrite", "--no-refresh")
    assert code == 0, nl_push
    assert nl_push["readback"]["json_equal"] is True
    assert nl_push["readback"]["normalized_bytes_match"] is True
    assert nl_push["readback"]["trailing_newline_only_diff"] is True
    http_client.close()


def test_wait_job_max_attempts_reports_cancel_failure_instead_of_claiming_cancelled():
    import httpx
    import pytest
    from app.agent_client import StudioClient, StudioClientError

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/gpu/jobs/job-stuck-1" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": "job-stuck-1",
                        "state": "waiting_for_capacity",
                        "allocation_retry": {"active": True, "attempt": 3, "retries_used": 2},
                    },
                    "error": None,
                },
            )
        if request.url.path == "/api/gpu/jobs/job-stuck-1/cancel" and request.method == "POST":
            return httpx.Response(
                503,
                json={"data": None, "error": {"code": "SCHEDULER_BUSY", "message": "调度繁忙，暂时无法取消"}},
            )
        return httpx.Response(404)

    http_client = httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(handler))
    try:
        client = StudioClient("http://studio.local", token="tok", client=http_client)
        with pytest.raises(StudioClientError) as exc_info:
            client.wait_job("job-stuck-1", timeout=2.0, max_attempts=2, poll_interval=0.01)
        assert exc_info.value.code == "MAX_ATTEMPTS_CANCEL_FAILED"
        assert exc_info.value.status_code == 503
        assert "自动取消失败" in exc_info.value.message
        assert "已自动取消" not in exc_info.value.message
    finally:
        http_client.close()


def test_wait_job_returns_completion_that_races_with_max_attempts_cancel(monkeypatch):
    from app.agent_client import StudioClient

    with StudioClient("http://studio.local", token="tok") as client:
        monkeypatch.setattr(client, "get_job", lambda job_id: {
            "id": job_id, "state": "waiting_for_capacity",
            "allocation_retry": {"active": True, "attempt": 3, "retries_used": 2},
        })
        for state in ("completed", "failed"):
            terminal = {"id": "job-1", "state": state}
            monkeypatch.setattr(client, "cancel_job", lambda _: terminal)
            assert client.wait_job("job-1", timeout=1, max_attempts=2) == terminal


def test_model_inspect_exact_filename_ready_non_loader_whitelist_civitai_air_and_native_api_check(
    monkeypatch, tmp_path
):
    from app.gpu import model_dependencies as deps

    store, repo, auth = _setup_app(monkeypatch, tmp_path)
    ckpt_row = repo.create(
        "model_library",
        "owner",
        {
            "filename": "my_model_fp8.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 4_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "huggingface",
        },
    )
    lora_row = repo.create(
        "model_library",
        "owner",
        {
            "filename": "style_helper_v1.safetensors",
            "model_type": "loras",
            "state": "ready",
            "sha256": "c" * 64,
            "size": 150_000_000,
            "drive_file_id": "1CcCcCcCcCcCcCcCcCcCcCcCcCcCcCcCc",
            "source": "civitai",
        },
    )
    graph, info = _sample_comfy_graph_and_info()
    # Add LoraManager loader (stem match), non-loader metadata/trigger helper nodes, and LoadAudio.
    graph["10"] = {
        "class_type": "Lora Loader (LoraManager)",
        "inputs": {"text": "<lora:style_helper_v1:0.8:0.8>"},
    }
    graph["11"] = {
        "class_type": "LoraTagsToHashMetadata",
        "inputs": {"text": "style_helper_v1: urn:air:sdxl:lora:civitai:12345@67890"},
    }
    graph["12"] = {
        "class_type": "TriggerWord Toggle (LoraManager)",
        "inputs": {"trigger_words": "masterpiece"},
    }
    graph["13"] = {
        "class_type": "LoadAudio",
        "inputs": {"audio": "sample.wav"},
    }

    inspected = deps.inspect_workflow(graph, [ckpt_row, lora_row])
    assert inspected["models_ready"] is True
    assert inspected["models_ready_by_filename"] is True
    assert inspected["models_ready_strict"] is False
    assert inspected["summary"]["manual_review"] == 0
    assert inspected["summary"]["ready_by_filename"] == 2
    assert inspected["summary"]["ready_effective"] == 2
    assert all(d["status"] == "needs_confirmation" and d["match_kind"] == "exact_filename" for d in inspected["dependencies"])
    # Check ordering: summary / models_ready appear before dependencies.
    keys = list(inspected.keys())
    assert keys.index("models_ready") < keys.index("dependencies")
    assert keys.index("summary") < keys.index("dependencies")
    assert inspected["civitai_air_hints"][0]["url"] == "https://civitai.com/models/12345?modelVersionId=67890"

    # Real unknown model loader must still trigger manual_review.
    graph_with_unknown = {**graph, "14": {"class_type": "CustomMysteryModelLoader", "inputs": {"foo": "bar"}}}
    inspected_unknown = deps.inspect_workflow(graph_with_unknown, [ckpt_row, lora_row])
    assert inspected_unknown["summary"]["manual_review"] == 1
    assert inspected_unknown["models_ready"] is False

    # Missing LoRA with paired Civitai AIR hint in Image Saver / metadata populates source_hint.
    graph_air = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "missing_ckpt.safetensors"}},
        "2": {"class_type": "LoraLoader", "inputs": {"lora_name": "missing_lora_v2.safetensors", "strength_model": 0.7, "strength_clip": 0.7}},
        "64": {
            "class_type": "Image Saver",
            "inputs": {
                "additional_hashes": (
                    "missing_ckpt.safetensors: urn:air:sdxl:checkpoint:civitai:11111@22222\n"
                    "missing_lora_v2: urn:air:sdxl:lora:civitai:33333@44444"
                )
            },
        },
    }
    inspected_air = deps.inspect_workflow(graph_air, [])
    by_ref = {d["reference"]: d for d in inspected_air["dependencies"]}
    assert by_ref["missing_ckpt.safetensors"]["source_hint"] == "https://civitai.com/models/11111?modelVersionId=22222"
    assert by_ref["missing_ckpt.safetensors"]["source_hint_via"] == "civitai_air"
    assert by_ref["missing_lora_v2.safetensors"]["source_hint"] == "https://civitai.com/models/33333?modelVersionId=44444"
    assert inspected_air["summary"]["with_source_hint"] == 2

    # Ambiguous distinct physical copies must remain NOT ready.
    dup_ckpt = {
        "id": "dup-ckpt-2",
        "filename": "my_model_fp8.safetensors",
        "model_type": "checkpoints",
        "state": "ready",
        "sha256": "d" * 64,
        "size": 4_100_000_000,
        "drive_file_id": "2DdDdDdDdDdDdDdDdDdDdDdDdDdDdDdDd",
    }
    inspected_ambig = deps.inspect_workflow(graph, [ckpt_row, dup_ckpt, lora_row])
    assert inspected_ambig["models_ready"] is False
    ckpt_dep = next(d for d in inspected_ambig["dependencies"] if d["reference"] == "my_model_fp8.safetensors")
    assert ckpt_dep["match_kind"] == "ambiguous_filename"

    # native-api check should NOT emit false model-not-ready warning when all models uniquely match ready records.
    with TestClient(app) as client:
        st_graph = copy.deepcopy(graph)
        st_graph["2"]["inputs"]["text"] = "%prompt%"
        chk = client.post(
            "/api/gpu/native/api-check",
            headers=auth,
            json={"workflow": st_graph, "check_live_nodes": False},
        )
        assert chk.status_code == 200, chk.text
        data = chk.json()["data"]
        assert data["models_ready"] is True
        assert not any("模型库就绪" in w for w in data["warnings"])
        # Verify GET /api/gpu/model-library puts statistics first.
        ml_resp = client.get("/api/gpu/model-library", headers=auth)
        assert ml_resp.status_code == 200
        assert list(ml_resp.json()["data"].keys())[0] == "statistics"


def test_cli_ergonomics_summary_events_nl_output_meta_aliases_sync_local_and_batch_models(tmp_path, capsys):
    import hashlib
    import io

    import httpx
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(12, 34, 56)).save(buf, format="PNG")
    real_png = buf.getvalue()
    real_png_sha = hashlib.sha256(real_png).hexdigest()

    state: dict = {
        "submitted_native_prompts": [],
        "submitted_creation_prompts": [],
        "added_models": [],
        "prepared_ids": [],
        "model_polls": {},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        raw_path = request.url.raw_path.decode("ascii")

        if path == "/api/gpu/native/status" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "ready": True,
                        "state": "running",
                        "stage": "running",
                        "instance_id": "inst-1",
                        "timeouts": {"defaults": {"retain_idle_minutes": 30}},
                        "model_storage_defaults": {"model_storage_mode": "local"},
                        "native_ssh_account_eligibility": {"acc-1": {"eligible": True}},
                        "timing_details": {"boot": {"seconds": 12}},
                        "events": [
                            {"message": "newest event", "state": "running", "created_at": "2026-12-06T10:01:00Z"},
                            {"message": "older event", "state": "allocating", "created_at": "2026-12-06T10:00:00Z"},
                        ],
                    },
                    "error": None,
                },
            )

        if path == "/api/gpu/model-library" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "items": [
                            {
                                "id": "m-ready",
                                "filename": "m1.safetensors",
                                "model_type": "checkpoints",
                                "state": "ready",
                                "size": 1000,
                                "architecture": "SDXL",
                                "source": "huggingface",
                                "source_identity": {"repo_id": "org/repo"},
                            },
                            {
                                "id": "m-active",
                                "filename": "m2.safetensors",
                                "model_type": "loras",
                                "state": "downloading",
                                "size": 500,
                                "architecture": "SDXL",
                                "source": "civitai",
                            },
                        ],
                        "types": {"checkpoints": "checkpoints"},
                        "statistics": {"count": 2, "bytes": 1500},
                    },
                    "error": None,
                },
            )

        if path == "/api/gpu/model-library/inspect-workflow" and request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "models_ready": False,
                        "models_ready_strict": False,
                        "models_ready_by_filename": False,
                        "summary": {"total": 2, "ready": 0, "ready_by_filename": 1, "ready_effective": 1, "unresolved": 1},
                        "format": "api",
                        "node_count": 3,
                        "warnings": [],
                        "civitai_air_hints": [{"urn": "urn:air:sdxl:lora:civitai:99@100", "url": "https://civitai.com/models/99?modelVersionId=100"}],
                        "dependencies": [
                            {
                                "id": "d1",
                                "node_id": "1",
                                "node_type": "CheckpointLoaderSimple",
                                "field": "ckpt_name",
                                "reference": "m1.safetensors",
                                "model_type": "checkpoints",
                                "required": True,
                                "status": "needs_confirmation",
                                "match_kind": "exact_filename",
                                "candidates": ["m-ready"],
                            },
                            {
                                "id": "d2",
                                "node_id": "2",
                                "node_type": "LoraLoader",
                                "field": "lora_name",
                                "reference": "missing.safetensors",
                                "model_type": "loras",
                                "required": True,
                                "status": "unresolved",
                                "source_hint": "https://civitai.com/models/99?modelVersionId=100",
                                "air_urn": "urn:air:sdxl:lora:civitai:99@100",
                            },
                        ],
                    },
                    "error": None,
                },
            )

        if path == "/api/gpu/native/api-check" and request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "ok": True,
                        "valid_graph": True,
                        "node_count": 2,
                        "warnings": [],
                        "known_markers": ["%prompt%", "%nl%"],
                        "unknown_markers": [],
                        "approved_check": {"checked": False, "matched": None},
                        "live_nodes": {"checked": False, "missing_classes": [], "ready": False},
                        "models_ready": True,
                        "model_summary": {"total": 1, "ready_by_filename": 1, "ready_effective": 1},
                        "markers": [{"path": "1.inputs.text", "marker": "%prompt%"}],
                        "model_inspection": {
                            "models_ready": True,
                            "models_ready_strict": False,
                            "summary": {"total": 1, "ready_by_filename": 1, "ready_effective": 1},
                            "dependencies": [
                                {
                                    "node_id": "1",
                                    "reference": "m1.safetensors",
                                    "required": True,
                                    "status": "needs_confirmation",
                                    "match_kind": "exact_filename",
                                }
                            ],
                        },
                    },
                    "error": None,
                },
            )

        if path == "/api/gpu/model-library/resolve" and request.method == "POST":
            url = json.loads(request.content)["url"]
            fname = url.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={
                    "data": {
                        "files": [
                            {
                                "filename": fname,
                                "download_url": url,
                                "source_url": url,
                                "source": "huggingface",
                                "model_type": "loras",
                            }
                        ]
                    },
                    "error": None,
                },
            )

        if path == "/api/gpu/model-library" and request.method == "POST":
            body = json.loads(request.content)
            idx = len(state["added_models"]) + 1
            mid = f"batch-mod-{idx}"
            state["added_models"].append((mid, body))
            return httpx.Response(201, json={"data": {"id": mid, "state": "pending", "filename": body["filename"]}, "error": None})

        if path.startswith("/api/gpu/model-library/") and path.endswith("/prepare") and request.method == "POST":
            mid = path.split("/")[-2]
            state["prepared_ids"].append(mid)
            return httpx.Response(202, json={"data": {"id": f"task-{mid}", "model_id": mid, "state": "pending"}, "error": None})

        if path.startswith("/api/gpu/model-library/") and request.method == "GET":
            mid = path.rsplit("/", 1)[-1]
            if mid == "tasks":
                return httpx.Response(200, json={"data": [], "error": None})
            state["model_polls"][mid] = state["model_polls"].get(mid, 0) + 1
            st = "downloading" if state["model_polls"][mid] == 1 else "ready"
            return httpx.Response(200, json={"data": {"id": mid, "state": st, "filename": f"{mid}.safetensors"}, "error": None})

        if path == "/comfy/native/prompt" and request.method == "POST":
            state["submitted_native_prompts"].append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "np-nl-1"})
        if path == "/comfy/native/history/np-nl-1" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "np-nl-1": {
                        "status": {"status_str": "success", "messages": []},
                        "outputs": {"7": {"images": [{"filename": "img.png", "subfolder": "", "type": "output"}]}},
                    }
                },
            )
        if path == "/comfy/native/view" and request.method == "GET":
            return httpx.Response(200, content=real_png, headers={"Content-Type": "image/png"})

        if path == "/comfy/creation/prompt" and request.method == "POST":
            state["submitted_creation_prompts"].append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "cp-nl-1"})
        if path == "/comfy/creation/history/cp-nl-1" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "cp-nl-1": {
                        "status": {"status_str": "success"},
                        "outputs": {"7": {"images": [{"filename": "c.png", "subfolder": "", "type": "output"}]}},
                    }
                },
            )
        if path == "/comfy/creation/view" and request.method == "GET":
            return httpx.Response(200, content=real_png, headers={"Content-Type": "image/png"})

        if path == "/api/gpu/native/workflows" and request.method == "GET":
            return httpx.Response(200, json={"data": {"workflows": []}, "error": None})
        if path == "/api/gpu/native/workflows" and request.method == "POST":
            return httpx.Response(201, json={"data": {"workflow": {"source": "comfy", "path": "sync.json"}}, "error": None})
        if raw_path == "/comfy/native/userdata/workflows%2Fsync.json" and request.method == "GET":
            return httpx.Response(200, content=b'{\n  "nodes": []\n}\n', headers={"Content-Type": "application/json"})

        if path == "/api/gpu/workflows" and request.method == "GET":
            return httpx.Response(200, json={"data": [], "error": None})
        if path == "/api/gpu/accounts" and request.method == "GET":
            return httpx.Response(200, json={"data": [], "error": None})
        if path == "/api/gpu/jobs" and request.method == "GET":
            return httpx.Response(200, json={"data": [], "error": None})
        if path == "/api/gpu/instances" and request.method == "GET":
            return httpx.Response(200, json={"data": [], "error": None})

        return httpx.Response(404, json={"error": f"unhandled {request.method} {raw_path}"})

    http_client = httpx.Client(base_url="https://studio.test", transport=httpx.MockTransport(handler))
    studio = StudioClient("https://studio.test", "tok", client=http_client)
    orig_wait_models = studio.wait_library_models
    studio.wait_library_models = lambda ids, **kw: orig_wait_models(ids, **{**kw, "poll_interval": 0.0})

    def run_cli(*argv: str):
        code = cli_main(list(argv), client=studio)
        cap = capsys.readouterr()
        return code, json.loads(cap.out), cap.err

    # 1. native status compact default vs --events vs --full
    code, ns_default, _ = run_cli("native", "status")
    assert code == 0
    assert "events" not in ns_default
    assert "timeouts" not in ns_default
    assert ns_default["event_count"] == 2
    assert ns_default["last_event"]["message"] == "newest event"

    code, ns_events, _ = run_cli("native", "status", "--events")
    assert code == 0 and len(ns_events["events"]) == 2
    assert "timeouts" not in ns_events

    code, ns_full, _ = run_cli("native", "status", "--full")
    assert code == 0 and "timeouts" in ns_full and len(ns_full["events"]) == 2

    # 2. models list summary-first & --summary
    code, ml_default, _ = run_cli("models", "list")
    assert code == 0 and list(ml_default.keys())[0] == "statistics"

    code, ml_sum, _ = run_cli("models", "list", "--summary")
    assert code == 0
    assert list(ml_sum.keys())[0] == "statistics"
    assert ml_sum["matched_count"] == 2
    assert "types" not in ml_sum
    assert "source_identity" not in ml_sum["items"][0]

    # 3. models inspect --summary & native-api check --summary
    wf_file = tmp_path / "wf.json"
    wf_file.write_text(json.dumps({"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "%prompt%"}}}), encoding="utf-8")
    code, mi_sum, _ = run_cli("models", "inspect", str(wf_file), "--summary")
    assert code == 0
    assert "dependencies" not in mi_sum
    assert list(mi_sum.keys())[0] == "models_ready"
    assert len(mi_sum["dedupe_report"]["ready_exact"]) == 1
    assert len(mi_sum["dedupe_report"]["missing_with_hint"]) == 1

    code, nac_sum, _ = run_cli("native-api", "check", str(wf_file), "--summary")
    assert code == 0
    assert "markers" not in nac_sum
    assert nac_sum["models_ready"] is True
    assert nac_sum["non_ready_dependencies"] == []

    # 4. native-api test & creation-api test with --nl and output metadata (width/height/bytes/sha256/elapsed_seconds)
    dual_tpl = tmp_path / "dual_st.json"
    dual_tpl.write_text(
        json.dumps(
            {
                "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "%prompt%"}},
                "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "%nl%"}},
            }
        ),
        encoding="utf-8",
    )
    code, nat_res, _ = run_cli(
        "native-api", "test", str(dual_tpl),
        "--prompt", "1girl, solo",
        "--nl", "A cinematic portrait by the lake.",
        "--out", str(tmp_path / "nat-out"),
    )
    assert code == 0, nat_res
    assert state["submitted_native_prompts"][-1]["1"]["inputs"]["text"] == "1girl, solo"
    assert state["submitted_native_prompts"][-1]["2"]["inputs"]["text"] == "A cinematic portrait by the lake."
    assert isinstance(nat_res["elapsed_seconds"], float)
    out_meta = nat_res["outputs"][0]
    assert out_meta["width"] == 64 and out_meta["height"] == 48
    assert out_meta["bytes"] == len(real_png)
    assert out_meta["sha256"] == real_png_sha

    # Default (no --nl) preserves "\n" replacement.
    code, _, _ = run_cli("native-api", "test", str(dual_tpl), "--prompt", "tags")
    assert code == 0
    assert state["submitted_native_prompts"][-1]["2"]["inputs"]["text"] == "\n"

    code, cat_res, _ = run_cli(
        "creation-api", "test", str(dual_tpl),
        "--prompt", "tags",
        "--nl", "natural language",
        "--out", str(tmp_path / "cat-out"),
    )
    assert code == 0, cat_res
    assert state["submitted_creation_prompts"][-1]["2"]["inputs"]["text"] == "natural language"
    assert cat_res["outputs"][0]["width"] == 64 and cat_res["outputs"][0]["sha256"] == real_png_sha
    assert isinstance(cat_res["elapsed_seconds"], float)

    # 5. Singular/plural CLI aliases
    for argv in (
        ("model", "list", "--summary"),
        ("workflows", "list"),
        ("native", "workflow", "list"),
        ("account", "list"),
        ("job", "list"),
        ("instance", "list"),
    ):
        code, _, _ = run_cli(*argv)
        assert code == 0, argv

    # 6. native workflows push verified + --sync-local
    local_wf = tmp_path / "sync.json"
    local_wf.write_text('{"nodes":[]}', encoding="utf-8")
    code, pushed_sync, _ = run_cli(
        "native", "workflows", "push", str(local_wf), "--name", "sync.json", "--overwrite", "--no-refresh", "--sync-local"
    )
    assert code == 0, pushed_sync
    assert pushed_sync["verified"] is True
    assert pushed_sync["synced_local"] is True
    assert pushed_sync["readback"]["exact_bytes_match"] is True
    assert local_wf.read_bytes() == b'{\n  "nodes": []\n}\n'

    # 7. Batch models add (--from-json + repeatable --url) & models wait (--all-active)
    batch_file = tmp_path / "batch.json"
    batch_file.write_text(
        json.dumps(
            [
                {"url": "https://hf.co/a.safetensors", "type": "loras"},
                {"url": "https://hf.co/b.safetensors", "type": "loras"},
            ]
        ),
        encoding="utf-8",
    )
    code, b_res, b_err = run_cli("models", "add", "--from-json", str(batch_file), "--wait")
    assert code == 0, b_res
    assert b_res["summary"]["total"] == 2
    assert b_res["summary"]["submitted"] == 2
    assert b_res["summary"]["all_ready"] is True
    assert "[models-wait]" in b_err

    code, r_res, _ = run_cli(
        "models", "add", "--type", "loras", "--url", "https://hf.co/c.safetensors", "--url", "https://hf.co/d.safetensors"
    )
    assert code == 0 and r_res["summary"]["submitted"] == 2

    code, w_res, _ = run_cli("models", "wait", "--all-active")
    assert code == 0
    assert w_res["all_ready"] is True
    assert w_res["summary"]["ready"] == 1
    assert w_res["models"][0]["id"] == "m-active"

    http_client.close()


def test_model_inspect_different_subdirectory_same_filename_not_marked_ready():
    """P2-2: alpha/demo.safetensors must NOT be reported ready when library only has beta/demo.safetensors."""
    from app.gpu import model_dependencies as deps

    models = [
        {
            "id": "m-beta-ckpt",
            "filename": "demo.safetensors",
            "relative_path": "beta/demo.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 1024,
            "drive_file_id": SAMPLE_DRIVE_ID,
        },
        {
            "id": "m-sub-lora",
            "filename": "my_style.safetensors",
            "relative_path": "beta/my_style.safetensors",
            "model_type": "loras",
            "state": "ready",
            "sha256": "e" * 64,
            "size": 512,
            "drive_file_id": "1EeEeEeEeEeEeEeEeEeEeEeEeEeEeEeEe",
        },
    ]

    # Different subdirectory for regular checkpoint -> NOT ready (path_mismatch).
    wf_mismatch = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "alpha/demo.safetensors"}},
    }
    res_mismatch = deps.inspect_workflow(wf_mismatch, models)
    assert res_mismatch["models_ready"] is False
    assert res_mismatch["models_ready_by_filename"] is False
    assert res_mismatch["summary"]["ready_by_filename"] == 0
    dep0 = res_mismatch["dependencies"][0]
    assert dep0["status"] == "needs_confirmation"
    assert dep0["candidates"] == ["m-beta-ckpt"]
    assert dep0["match_kind"] == "path_mismatch"

    # Exact subdirectory match -> ready.
    wf_match = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "beta/demo.safetensors"}},
    }
    res_match = deps.inspect_workflow(wf_match, models)
    assert res_match["models_ready"] is True
    assert res_match["dependencies"][0]["match_kind"] == "exact_filename"

    # LoraManager bare stem 'my_style' matches 'beta/my_style.safetensors' (matches runtime plan()),
    # while explicit subdir 'alpha/my_style' does NOT match 'beta/my_style.safetensors'.
    wf_lora_bare = {
        "1": {"class_type": "Lora Loader (LoraManager)", "inputs": {"text": "<lora:my_style:0.8:0.8>"}},
    }
    res_lora_bare = deps.inspect_workflow(wf_lora_bare, models)
    assert res_lora_bare["models_ready"] is True
    assert res_lora_bare["dependencies"][0]["match_kind"] == "exact_filename"

    wf_lora_wrong_dir = {
        "1": {"class_type": "Lora Loader (LoraManager)", "inputs": {"text": "<lora:alpha/my_style:0.8:0.8>"}},
    }
    res_lora_wrong_dir = deps.inspect_workflow(wf_lora_wrong_dir, models)
    assert res_lora_wrong_dir["models_ready"] is False
    assert res_lora_wrong_dir["dependencies"][0]["match_kind"] == "path_mismatch"


def test_model_inspect_hash_or_size_conflict_not_marked_ready():
    """P2: same-path candidate whose SHA-256 or size conflicts with workflow declaration must NOT be ready."""
    from app.gpu import model_dependencies as deps

    expected_sha = "1" * 64
    conflicting_sha = "2" * 64
    bundle = {
        "api_graph": {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "demo.safetensors"}},
        },
        "manifest": {
            "dependencies": {
                "weight_files": [
                    {
                        "target": "checkpoints/demo.safetensors",
                        "sha256": expected_sha,
                        "size": 4096,
                    }
                ]
            }
        },
    }

    # Conflicting SHA-256 at the exact same path -> NOT ready (hash_mismatch).
    conflicting_model = {
        "id": "m-conflict",
        "filename": "demo.safetensors",
        "relative_path": "demo.safetensors",
        "model_type": "checkpoints",
        "state": "ready",
        "sha256": conflicting_sha,
        "size": 4096,
        "drive_file_id": SAMPLE_DRIVE_ID,
    }
    res_conflict = deps.inspect_workflow(bundle, [conflicting_model])
    assert res_conflict["models_ready"] is False
    assert res_conflict["models_ready_by_filename"] is False
    assert res_conflict["dependencies"][0]["match_kind"] == "hash_mismatch"

    # Candidate missing SHA-256 when workflow requires one -> NOT ready (identity_unverified).
    unhashed_model = {
        "id": "m-no-sha",
        "filename": "demo.safetensors",
        "relative_path": "demo.safetensors",
        "model_type": "checkpoints",
        "state": "ready",
        "size": 4096,
        "drive_file_id": SAMPLE_DRIVE_ID,
    }
    res_unhashed = deps.inspect_workflow(bundle, [unhashed_model])
    assert res_unhashed["models_ready"] is False
    assert res_unhashed["dependencies"][0]["match_kind"] == "identity_unverified"

    # Matching SHA-256 -> matched and ready.
    matching_model = {**conflicting_model, "id": "m-ok", "sha256": expected_sha}
    res_ok = deps.inspect_workflow(bundle, [matching_model])
    assert res_ok["models_ready"] is True
    assert res_ok["models_ready_strict"] is True
    assert res_ok["dependencies"][0]["status"] == "matched"


def test_model_inspect_drive_id_match_cannot_mask_sha256_conflict():
    """P2: matching drive_file_id must NOT override an explicit SHA-256 conflict."""
    from app.gpu import model_dependencies as deps

    expected_sha = "1" * 64
    conflicting_sha = "2" * 64
    bundle = {
        "api_graph": {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "demo.safetensors"}},
        },
        "manifest": {
            "dependencies": {
                "weight_files": [
                    {
                        "source": "drive",
                        "drive_file_id": SAMPLE_DRIVE_ID,
                        "target": "checkpoints/demo.safetensors",
                        "sha256": expected_sha,
                        "size": 4096,
                    }
                ]
            }
        },
    }
    conflicting_same_drive = {
        "id": "m-drive-conflict",
        "filename": "demo.safetensors",
        "relative_path": "demo.safetensors",
        "model_type": "checkpoints",
        "state": "ready",
        "sha256": conflicting_sha,
        "size": 4096,
        "drive_file_id": SAMPLE_DRIVE_ID,
    }
    inspected = deps.inspect_workflow(bundle, [conflicting_same_drive])
    assert inspected["models_ready"] is False
    assert inspected["models_ready_strict"] is False
    assert inspected["dependencies"][0]["status"] == "needs_confirmation"
    assert inspected["dependencies"][0]["match_kind"] == "hash_mismatch"


def test_scaffold_rejects_path_mismatch_weight_instead_of_binding_wrong_subdir(monkeypatch, tmp_path):
    """P2: scaffold must NOT bind beta/demo.safetensors into alpha/demo.safetensors target."""
    _store, repo, auth = _setup_app(monkeypatch, tmp_path)
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "demo.safetensors",
            "relative_path": "beta/demo.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 4_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "huggingface",
        },
    )
    graph, info = _sample_comfy_graph_and_info()
    graph["1"]["inputs"]["ckpt_name"] = "alpha/demo.safetensors"

    with TestClient(app) as client:
        resp = client.post(
            "/api/gpu/workflows/scaffold",
            headers=auth,
            json={
                "api_graph": graph,
                "object_info": info,
                "workflow_key": "subdir-mismatch",
                "model_id": "subdir-mismatch-m",
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()["data"]
        draft, report = data["draft"], data["report"]
        assert report["ready_for_review"] is False
        assert draft["manifest"]["dependencies"]["weight_files"] == []
        assert len(report["missing_models"]) == 1
        assert report["missing_models"][0]["reference"] == "alpha/demo.safetensors"
        assert report["missing_models"][0]["match_kind"] == "path_mismatch"


def test_cli_triple_same_name_downloads_never_overwrite_previous_files(tmp_path):
    """P2: downloading three same-named outputs into one directory must produce 3 distinct files."""
    from pathlib import Path

    import httpx

    blobs = [b"FIRST-PNG", b"SECOND-PNG", b"THIRD-PNG"]
    call_idx = {"native": 0, "creation": 0, "job": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.startswith("/comfy/native/history/"):
            pid = path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={
                    pid: {
                        "status": {"status_str": "success", "messages": []},
                        "outputs": {"7": {"images": [{"filename": "result.png", "subfolder": "", "type": "output"}]}},
                    }
                },
            )
        if path == "/comfy/native/view":
            i = call_idx["native"]
            call_idx["native"] += 1
            return httpx.Response(200, content=blobs[i], headers={"Content-Type": "image/png"})
        if path == "/comfy/creation/prompt":
            return httpx.Response(200, json={"prompt_id": f"cp-{call_idx['creation']}"})
        if path.startswith("/comfy/creation/history/"):
            pid = path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={
                    pid: {
                        "status": {"status_str": "success"},
                        "outputs": {"7": {"images": [{"filename": "result.png", "subfolder": "", "type": "output"}]}},
                    }
                },
            )
        if path == "/comfy/creation/view":
            i = call_idx["creation"]
            call_idx["creation"] += 1
            return httpx.Response(200, content=blobs[i], headers={"Content-Type": "image/png"})
        if path == "/api/gpu/jobs/job-dup/outputs":
            return httpx.Response(200, json={"data": [{"id": f"ast-{call_idx['job']}", "filename": "result.png"}], "error": None})
        if path.startswith("/api/assets/") and path.endswith("/download"):
            i = call_idx["job"]
            call_idx["job"] += 1
            return httpx.Response(200, content=blobs[i], headers={"Content-Type": "image/png"})
        return httpx.Response(404, json={"error": f"unhandled {path}"})

    http_client = httpx.Client(base_url="https://studio.test", transport=httpx.MockTransport(handler))
    studio = StudioClient("https://studio.test", "tok", client=http_client)
    try:
        # 1. Native downloads (3 consecutive calls)
        nat_dir = tmp_path / "nat"
        nat_paths = [
            studio.native_wait(f"np-{i}", out_dir=nat_dir, poll_interval=0.0)["saved_paths"][0]
            for i in range(3)
        ]
        assert len(set(nat_paths)) == 3
        assert [Path(p).read_bytes() for p in nat_paths] == blobs

        # 2. Creation downloads (3 consecutive calls)
        cre_dir = tmp_path / "cre"
        cre_paths = [
            studio.creation_api_test({"1": {}}, out_dir=cre_dir, poll_interval=0.0)["saved_paths"][0]
            for _ in range(3)
        ]
        assert len(set(cre_paths)) == 3
        assert [Path(p).read_bytes() for p in cre_paths] == blobs

        # 3. Job output downloads (3 consecutive calls)
        job_dir = tmp_path / "job"
        job_paths = [
            studio.download_job_outputs("job-dup", job_dir)[0]["local_path"]
            for _ in range(3)
        ]
        assert len(set(job_paths)) == 3
        assert [Path(p).read_bytes() for p in job_paths] == blobs
    finally:
        http_client.close()


def test_cli_batch_models_add_partial_failure_sets_all_ready_false_and_nonzero_exit(capsys):
    """P2-3: partial batch ingestion failure must set all_ready=False and return exit code 1."""
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/gpu/model-library/resolve" and request.method == "POST":
            url = json.loads(request.content)["url"]
            if "bad" in url:
                return httpx.Response(422, json={"data": None, "error": {"code": "RESOLVE_FAILED", "message": "无法解析 URL"}})
            return httpx.Response(
                200,
                json={
                    "data": {
                        "files": [
                            {
                                "filename": "good.safetensors",
                                "download_url": url,
                                "source_url": url,
                                "source": "huggingface",
                                "model_type": "loras",
                            }
                        ]
                    },
                    "error": None,
                },
            )
        if path == "/api/gpu/model-library" and request.method == "POST":
            return httpx.Response(201, json={"data": {"id": "mod-good", "state": "pending", "filename": "good.safetensors"}, "error": None})
        if path == "/api/gpu/model-library/mod-good/prepare" and request.method == "POST":
            return httpx.Response(202, json={"data": {"id": "task-good", "model_id": "mod-good", "state": "pending"}, "error": None})
        if path == "/api/gpu/model-library/tasks" and request.method == "GET":
            return httpx.Response(200, json={"data": [], "error": None})
        if path == "/api/gpu/model-library/mod-good" and request.method == "GET":
            return httpx.Response(200, json={"data": {"id": "mod-good", "state": "ready", "filename": "good.safetensors"}, "error": None})
        return httpx.Response(404, json={"error": f"unhandled {request.method} {path}"})

    http_client = httpx.Client(base_url="https://studio.test", transport=httpx.MockTransport(handler))
    studio = StudioClient("https://studio.test", "tok", client=http_client)
    orig_wait = studio.wait_library_models
    studio.wait_library_models = lambda ids, **kw: orig_wait(ids, **{**kw, "poll_interval": 0.0})

    try:
        # 1 bad + 1 good with --wait -> failed=1, all_ready=False, exit code=1
        code = cli_main(
            ["models", "add", "--type", "loras", "--url", "https://hf.co/bad.safetensors", "--url", "https://hf.co/good.safetensors", "--wait"],
            client=studio,
        )
        out = json.loads(capsys.readouterr().out)
        assert code == 1
        assert out["summary"]["total"] == 2
        assert out["summary"]["submitted"] == 1
        assert out["summary"]["failed"] == 1
        assert out["summary"]["all_ready"] is False

        # All failed with --wait -> failed=2, all_ready=False, exit code=1
        code_all_bad = cli_main(
            ["models", "add", "--type", "loras", "--url", "https://hf.co/bad1.safetensors", "--url", "https://hf.co/bad2.safetensors", "--wait"],
            client=studio,
        )
        out_all_bad = json.loads(capsys.readouterr().out)
        assert code_all_bad == 1
        assert out_all_bad["summary"]["failed"] == 2
        assert out_all_bad["summary"]["all_ready"] is False

        # Partial failure without --wait -> failed=1, exit code=1
        code_no_wait = cli_main(
            ["models", "add", "--type", "loras", "--url", "https://hf.co/bad.safetensors", "--url", "https://hf.co/good.safetensors"],
            client=studio,
        )
        out_no_wait = json.loads(capsys.readouterr().out)
        assert code_no_wait == 1
        assert out_no_wait["summary"]["failed"] == 1
        assert "all_ready" not in out_no_wait["summary"]
    finally:
        http_client.close()
