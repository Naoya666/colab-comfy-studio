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
