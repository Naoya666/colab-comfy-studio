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
        assert {"prompt", "negative", "width", "height", "seed", "steps", "cfg"}.issubset(params.keys())
        assert params["prompt"]["binding"] == {"node": "2", "input": "text"}
        assert params["negative"]["binding"] == {"node": "3", "input": "text"}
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
