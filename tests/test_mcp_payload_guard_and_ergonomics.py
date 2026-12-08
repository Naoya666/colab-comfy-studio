"""Tests for universal MCP payload guardrail, pagination, relaxed waits,
scaffold ergonomics, cross-pool fingerprints, model dedupe, and api_to_canvas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from app.agent_client import StudioClient
from app.cli import main as cli_main
from app.config import settings
from app.db import Store
from app.gpu import model_dependencies as deps
from app.gpu.repository import Repository
from app.gpu.workflow_lint import extract_workflow_fingerprint
from app.gpu.workflow_scaffold import build_workflow_scaffold
from app.main import app
from app.mcp_server import create_mcp_server
from colab_studio_client.canvas import api_graph_to_canvas
from colab_studio_client.payload_guard import enforce_response_budget, serialized_size_bytes
from colab_studio_client.service import (
    extract_workflow_fingerprint_local,
    summarize_job_detail,
)
from fastapi.testclient import TestClient
from mcp.types import CallToolResult, TextContent

SAMPLE_SHA = "a" * 64
SAMPLE_DRIVE_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz111222"


def _setup_app(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("STUDIO_OFFLINE_TEST", "1")
    monkeypatch.setattr(settings, "studio_api_token", "v045-admin-tok")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "creation_comfy_url", "https://creation.test")
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    monkeypatch.setattr(app.state, "store", store, raising=False)
    repo = Repository(store)
    return store, repo


def _parse_mcp(res: Any) -> tuple[dict[str, Any], str, bool]:
    assert isinstance(res, CallToolResult)
    assert res.content and isinstance(res.content[0], TextContent)
    raw_text = res.content[0].text
    data = res.structuredContent if isinstance(res.structuredContent, dict) else json.loads(raw_text)
    return data, raw_text, bool(res.isError)


def _anima_turbo_graph_and_info(*, steps: int = 8, cfg: float = 1.0) -> tuple[dict[str, Any], dict[str, Any]]:
    graph = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima-turbo-v1.2.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "4": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": "Anima_in_real_update_v2_epoch_20.safetensors", "strength_model": 0.75},
        },
        "5": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["4", 0], "shift": 3.0}},
        "6": {"class_type": "CLIPTextEncode", "_meta": {"title": "Positive Prompt"}, "inputs": {"text": "1girl, studio light", "clip": ["2", 0]}},
        "7": {"class_type": "CLIPTextEncode", "_meta": {"title": "Negative Prompt"}, "inputs": {"text": "blurry, lowres", "clip": ["2", 0]}},
        "8": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1280, "batch_size": 1}},
        "9": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["5", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["8", 0],
                "seed": 424242,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "anima_turbo"}},
    }
    info = {
        "UNETLoader": {"input": {"required": {"unet_name": [["anima-turbo-v1.2.safetensors"]], "weight_dtype": [["default", "fp8_e4m3fn"]]}}, "output": ["MODEL"]},
        "CLIPLoader": {"input": {"required": {"clip_name": [["qwen_3_06b_base.safetensors"]], "type": [["stable_diffusion"]], "device": [["default"]]}}, "output": ["CLIP"]},
        "VAELoader": {"input": {"required": {"vae_name": [["qwen_image_vae.safetensors"]]}}, "output": ["VAE"]},
        "LoraLoaderModelOnly": {
            "input": {"required": {"model": ["MODEL"], "lora_name": [["Anima_in_real_update_v2_epoch_20.safetensors"]], "strength_model": ["FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}]}},
            "output": ["MODEL"],
        },
        "ModelSamplingAuraFlow": {
            "input": {"required": {"model": ["MODEL"], "shift": ["FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.1}]}},
            "output": ["MODEL"],
        },
        "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {"multiline": True}], "clip": ["CLIP"]}}, "output": ["CONDITIONING"]},
        "EmptySD3LatentImage": {
            "input": {"required": {"width": ["INT", {"default": 1024, "min": 16, "max": 4096, "step": 16}], "height": ["INT", {"default": 1024, "min": 16, "max": 4096, "step": 16}], "batch_size": ["INT", {"default": 1, "min": 1, "max": 64}]}},
            "output": ["LATENT"],
        },
        "KSampler": {
            "input": {
                "required": {
                    "model": ["MODEL"],
                    "positive": ["CONDITIONING"],
                    "negative": ["CONDITIONING"],
                    "latent_image": ["LATENT"],
                    "seed": ["INT", {"default": 0, "min": 0, "max": 9007199254740991}],
                    "steps": ["INT", {"default": 20, "min": 1, "max": 10000}],
                    "cfg": ["FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step": 0.1}],
                    "sampler_name": [["euler", "res_multistep"]],
                    "scheduler": [["simple", "normal"]],
                    "denoise": ["FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}],
                }
            },
            "output": ["LATENT"],
        },
        "VAEDecode": {"input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}}, "output": ["IMAGE"]},
        "SaveImage": {"input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}}, "output": []},
    }
    return graph, info


# ── 1. Universal Payload Budget Guardrail & Compact JSON ────────────────────


def test_payload_guard_trims_huge_list_and_spills_full_json(tmp_path):
    big_payload = {
        "total": 120,
        "offset": 0,
        "workflows": [
            {
                "id": f"wf-{i:03d}",
                "workflow_key": f"workflow_key_long_name_{i:03d}",
                "title": f"Workflow Title Number {i:03d}",
                "models_summary": {"base_models": [f"model_v{i}.safetensors"], "active_loras": [f"style_{i}.safetensors"]},
            }
            for i in range(120)
        ],
    }
    assert serialized_size_bytes(big_payload) > 12_000

    guarded = enforce_response_budget(big_payload, max_bytes=4096, tool_name="workflow_list", spill_dir=tmp_path)
    assert serialized_size_bytes(guarded) <= 4096
    assert "_payload_guard" in guarded
    assert list(guarded.keys())[0] == "_payload_guard"
    meta = guarded["_payload_guard"]
    assert meta["truncated"] is True
    assert meta["original_bytes"] > 12_000
    assert meta["returned_bytes"] <= 4096
    assert guarded["total"] == 120
    assert 0 < guarded["returned"] < 120
    assert guarded["has_more"] is True
    assert guarded["next_offset"] == guarded["returned"]
    assert len(guarded["workflows"]) == guarded["returned"]

    spill_path = Path(meta["full_output_path"])
    assert spill_path.is_file()
    spilled = json.loads(spill_path.read_text(encoding="utf-8"))
    assert len(spilled["workflows"]) == 120


def test_payload_guard_handles_huge_adversarial_dict_and_preserves_priority_keys(tmp_path):
    raw_object_info = {
        "status": "ok",
        "timed_out": True,
        "resume_hint": "Call job_status(job_id='j-1', wait=True)",
        **{f"CustomNodeClass_{i:04d}": {"input": {"required": {"x": ["STRING", {"default": "A" * 200}]}}} for i in range(300)},
    }
    guarded = enforce_response_budget(raw_object_info, max_bytes=3072, tool_name="native_diagnose", spill_dir=tmp_path)
    assert serialized_size_bytes(guarded) <= 3072
    assert guarded["_payload_guard"]["truncated"] is True
    assert guarded["timed_out"] is True
    assert "job_status" in guarded["resume_hint"]
    assert Path(guarded["_payload_guard"]["full_output_path"]).is_file()


def test_payload_guard_noop_when_under_budget(tmp_path):
    small = {"ok": True, "workflows": [{"id": "wf-1"}]}
    out = enforce_response_budget(small, max_bytes=12_000, tool_name="workflow_list", spill_dir=tmp_path)
    assert out is small
    assert list(tmp_path.glob("*.json")) == []


# ── 2. Compact job_status / workflow_smoke & Ultra-slim Paginated workflow_list ─


def test_summarize_job_detail_compacts_allocation_retry_resolved_params_and_gpu_diagnostics():
    long_503 = "HTTP 503 Service Unavailable: " + ("Google Colab capacity temporarily exhausted. " * 25)
    raw_job = {
        "id": "job-retry-9",
        "job_id": "job-retry-9",
        "state": "waiting_for_capacity",
        "stage": "allocating",
        "execution_seconds": 12.4,
        "params": {"prompt": "masterpiece, " * 120, "seed": 42},
        "resolved_params": {"prompt": "masterpiece, " * 120, "negative_prompt": "lowres, " * 80, "seed": 42, "steps": 8},
        "prompt_composition": {"chunks": ["huge"] * 50},
        "gpu_diagnostics": {
            "gpu_name": "NVIDIA L4",
            "vram_total_mb": 23034,
            "raw_nvidia_smi_stdout": "X" * 4000,
            "probe_log": ["line"] * 200,
        },
        "allocation_retry": {
            "enabled": True,
            "active": True,
            "phase": "waiting_retry",
            "attempt": 9,
            "retries_used": 8,
            "max_retries": 19,
            "max_allocation_attempts": 20,
            "current_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "candidate_specs": [
                {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"},
            ],
            "current_account_alias": "acct-main",
            "last_error_code": "colab_upstream_unavailable",
            "last_error_message": long_503,
            "history": [
                {
                    "attempt": i,
                    "at": 1700000000 + i * 20,
                    "spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                    "account_alias": "acct-main",
                    "error_code": "colab_upstream_unavailable",
                    "http_status": 503,
                    "error_message": long_503,
                }
                for i in range(1, 10)
            ],
        },
    }

    raw_bytes = serialized_size_bytes(raw_job)
    assert raw_bytes > 12_000

    compact = summarize_job_detail(raw_job, full=False)
    compact_bytes = serialized_size_bytes(compact)
    assert compact_bytes < 2_000
    assert "prompt_composition" not in compact
    assert "params" not in compact  # deduplicated against resolved_params
    assert "... (+" in compact["resolved_params"]["prompt"]
    assert compact["resolved_params"]["seed"] == 42
    assert compact["gpu_diagnostics"] == {"gpu_name": "NVIDIA L4", "vram_total_mb": 23034}
    ar = compact["allocation_retry"]
    assert ar["attempt"] == 9
    assert ar["max_allocation_attempts"] == 20
    assert ar["current_spec"] == "L4"
    assert ar["candidate_specs"] == ["L4", "A100"]
    assert ar["history_count"] == 9
    assert len(ar["recent_history"]) == 2
    assert [h["attempt"] for h in ar["recent_history"]] == [8, 9]
    assert len(ar["recent_history"][-1]["error_message"]) <= 180
    assert "history" not in ar

    full = summarize_job_detail(raw_job, full=True)
    assert len(full["allocation_retry"]["history"]) == 9
    assert full["gpu_diagnostics"]["raw_nvidia_smi_stdout"] == "X" * 4000


@pytest.mark.asyncio
async def test_mcp_workflow_list_ultra_slim_paginated_searchable_and_compact_json(monkeypatch, tmp_path):
    studio = StudioClient("http://testserver", "tok")
    graph, _ = _anima_turbo_graph_and_info()
    fake_rows = [
        {
            "id": f"wf-{i:03d}",
            "workflow_key": f"style-wf-{i:03d}" if i != 17 else "anima-turbo-real-t2i",
            "workflow_version": "1.0.0",
            "model_id": f"model-{i:03d}",
            "state": "published",
            "active": True,
            "review_approved": True,
            "smoke_test_passed": True,
            "smoke_test_kind": "real",
            "smoke_job_id": f"smoke-{i:03d}",
            "sha256": f"{i:064x}",
            "updated_at": "2026-12-08T00:00:00Z",
            "manifest": {
                "title": f"Style Workflow {i:03d}",
                "modality": "image",
                "compute_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                "parameters": {f"p{k}": {"type": "string"} for k in range(12)},
            },
            "api_graph": graph if i == 17 else {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": f"base_{i:03d}.safetensors"}},
            },
            "object_info": {"Huge": {"blob": "Z" * 500}},
            "model_dependency_scan": [{"status": "matched"}],
        }
        for i in range(35)
    ]
    monkeypatch.setattr(studio, "list_workflows", lambda model_id=None: fake_rows)

    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all", spill_dir=tmp_path)

    # Page 1: default limit=20, compact JSON (no indent=2 newlines), ultra-slim fields, well under 12KB.
    p1, raw_text, is_err = _parse_mcp(await mcp.call_tool("workflow_list", {"state": "published"}))
    assert not is_err
    assert "\n" not in raw_text  # compact JSON by default
    assert len(raw_text.encode("utf-8")) < 8_000
    assert "_payload_guard" not in p1
    assert p1["total"] == 35
    assert p1["returned"] == 20
    assert p1["has_more"] is True
    assert p1["next_offset"] == 20
    row0 = p1["workflows"][0]
    assert row0["accelerator"] == "L4"
    assert row0["models_summary"] == {"base_models": ["base_000.safetensors"]}
    for omitted in ("parameter_keys", "sha256", "dependency_summary", "smoke_job_id", "api_graph", "object_info"):
        assert omitted not in row0

    # Page 2: offset=20 -> remaining 15 items
    p2, _, is_err = _parse_mcp(await mcp.call_tool("workflow_list", {"state": "published", "offset": 20, "limit": 20}))
    assert not is_err
    assert p2["returned"] == 15
    assert p2["has_more"] is False
    assert "next_offset" not in p2

    # Query searches inside models_summary (LoRA filename!)
    q_res, _, is_err = _parse_mcp(await mcp.call_tool("workflow_list", {"query": "Anima_in_real"}))
    assert not is_err
    assert q_res["total"] == 1
    assert q_res["workflows"][0]["workflow_key"] == "anima-turbo-real-t2i"
    assert q_res["workflows"][0]["models_summary"] == {
        "base_models": ["anima-turbo-v1.2.safetensors"],
        "active_loras": ["Anima_in_real_update_v2_epoch_20.safetensors"],
    }


# ── 3. Relaxed Wait Budgets (90s / 180s / 300s) ─────────────────────────────


@pytest.mark.asyncio
async def test_mcp_long_running_tools_default_to_180s_and_cap_at_300s(monkeypatch):
    studio = StudioClient("http://testserver", "tok")
    seen_timeouts: dict[str, float] = {}

    monkeypatch.setattr(
        studio,
        "wait_job",
        lambda jid, **kw: (seen_timeouts.__setitem__("job_status", kw["timeout"]) or {"id": jid, "state": "completed", "job_kind": "generation"}),
    )
    monkeypatch.setattr(studio, "job_outputs", lambda jid: [])
    monkeypatch.setattr(
        studio,
        "wait_library_models",
        lambda ids, **kw: (seen_timeouts.__setitem__("models_wait", kw["timeout"]) or {"all_ready": True, "summary": {"total": 1, "ready": 1, "failed": 0, "cancelled": 0}, "models": []}),
    )
    monkeypatch.setattr(
        studio,
        "creation_api_test",
        lambda graph, **kw: (seen_timeouts.__setitem__("creation_test", kw["timeout"]) or {"status": "success", "outputs": []}),
    )
    monkeypatch.setattr(
        studio,
        "native_prep_models",
        lambda payload: {"id": "prep-1", "state": "pending"},
    )
    monkeypatch.setattr(
        studio,
        "wait_native_prep",
        lambda pid, **kw: (seen_timeouts.__setitem__("native_run_prep", kw["timeout"]) or {"id": pid, "state": "ready"}),
    )
    monkeypatch.setattr(studio, "native_prompt", lambda graph: {"prompt_id": "np-1"})
    monkeypatch.setattr(
        studio,
        "native_wait",
        lambda pid, **kw: (seen_timeouts.__setitem__("native_run_wait", kw["timeout"]) or {"status": "success", "outputs": []}),
    )

    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
    graph, _ = _anima_turbo_graph_and_info()

    _, _, err1 = _parse_mcp(await mcp.call_tool("job_status", {"job_id": "j-1", "wait": True, "return_image": "none"}))
    _, _, err2 = _parse_mcp(await mcp.call_tool("models_wait", {"model_ids": ["m-1"]}))
    _, _, err3 = _parse_mcp(await mcp.call_tool("relay_api_manage", {"action": "creation_test", "workflow": graph, "return_image": "none"}))
    _, _, err4 = _parse_mcp(await mcp.call_tool("native_run", {"workflow": graph, "prep": True, "return_image": "none"}))
    assert not any((err1, err2, err3, err4))

    assert seen_timeouts["job_status"] == 180.0
    assert seen_timeouts["models_wait"] == 180.0
    assert seen_timeouts["creation_test"] == 180.0
    assert seen_timeouts["native_run_prep"] == 300.0  # prep_timeout=300.0 no longer crushed to 90s!
    assert seen_timeouts["native_run_wait"] == 90.0


# ── 4. workflow_scaffold Clean Metadata & Adaptive Bounds ───────────────────


@pytest.mark.asyncio
async def test_workflow_scaffold_friendly_display_name_default_description_and_adaptive_bounds(monkeypatch, tmp_path):
    _store, repo = _setup_app(monkeypatch, tmp_path)
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "anima-turbo-v1.2.safetensors",
            "display_name": "split_files/diffusion_models/anima-turbo-v1.2.safetensors",
            "model_type": "diffusion_models",
            "state": "ready",
            "sha256": "1" * 64,
            "size": 4_180_000_000,
            "drive_file_id": "1AnimaDriveId00000000000000000001",
            "source": "huggingface",
        },
    )
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "qwen_3_06b_base.safetensors",
            "model_type": "text_encoders",
            "state": "ready",
            "sha256": "2" * 64,
            "size": 1_200_000_000,
            "drive_file_id": "1ClipDriveId000000000000000000002",
            "source": "huggingface",
        },
    )
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "qwen_image_vae.safetensors",
            "model_type": "vae",
            "state": "ready",
            "sha256": "3" * 64,
            "size": 330_000_000,
            "drive_file_id": "1VaeDriveId0000000000000000000003",
            "source": "huggingface",
        },
    )
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "Anima_in_real_update_v2_epoch_20.safetensors",
            "model_type": "loras",
            "state": "ready",
            "sha256": "4" * 64,
            "size": 180_000_000,
            "drive_file_id": "1LoraDriveId000000000000000000004",
            "source": "civitai",
        },
    )

    turbo_graph, info = _anima_turbo_graph_and_info(steps=8, cfg=1.0)
    lib_models = repo.list("model_library", "owner")
    sc_turbo = build_workflow_scaffold(
        api_graph=turbo_graph,
        object_info=info,
        library_models=lib_models,
        workflow_key="anima-turbo-t2i",
        model_id="anima-turbo-v1-2",
    )
    assert sc_turbo["draft"]["model"]["display_name"] == "anima-turbo-v1.2"
    assert "anima-turbo-v1.2" in sc_turbo["draft"]["manifest"]["description"]
    assert "文生图" in sc_turbo["draft"]["manifest"]["description"]
    assert sc_turbo["draft"]["manifest"]["parameters"]["steps"]["max"] == 30
    assert sc_turbo["draft"]["manifest"]["parameters"]["cfg"]["max"] == 10.0

    # Standard 28-step / CFG 5.5 workflow gets 60 / 15.0 bounds.
    std_graph, _ = _anima_turbo_graph_and_info(steps=28, cfg=5.5)
    sc_std = build_workflow_scaffold(api_graph=std_graph, object_info=info, library_models=lib_models)
    assert sc_std["draft"]["manifest"]["parameters"]["steps"]["max"] == 60
    assert sc_std["draft"]["manifest"]["parameters"]["cfg"]["max"] == 15.0

    # Explicit overrides via MCP workflow_scaffold
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "v045-admin-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
        draft_path = tmp_path / "draft.json"
        res, _, is_err = _parse_mcp(
            await mcp.call_tool(
                "workflow_scaffold",
                {
                    "workflow": turbo_graph,
                    "object_info": info,
                    "workflow_key": "anima-turbo-t2i",
                    "model_id": "anima-turbo-v1-2",
                    "model_display_name": "Anima Turbo v1.2",
                    "description": "Anima Turbo 极速 8 步写实工作流",
                    "out_path": str(draft_path),
                },
            )
        )
        assert not is_err
        saved = json.loads(draft_path.read_text(encoding="utf-8"))
        assert saved["model"]["display_name"] == "Anima Turbo v1.2"
        assert saved["manifest"]["description"] == "Anima Turbo 极速 8 步写实工作流"


# ── 5. Cross-Pool Fingerprint Matching (Native + Creation Mode) ─────────────


@pytest.mark.asyncio
async def test_cross_pool_fingerprint_compare_covers_native_and_creation_workflows(monkeypatch, tmp_path):
    studio = StudioClient("http://testserver", "tok")
    target_graph, _ = _anima_turbo_graph_and_info()
    target_fp = extract_workflow_fingerprint(target_graph)

    similar_creation_graph = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima-turbo-v1.2.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "different_style.safetensors", "strength_model": 0.8}},
    }

    monkeypatch.setattr(
        studio,
        "native_workflows_list",
        lambda refresh=False: {
            "workflows": [
                {"source": "comfy", "path": "native_exact.json", "node_count": 11, "fingerprint": target_fp},
            ]
        },
    )
    monkeypatch.setattr(
        studio,
        "list_workflows",
        lambda model_id=None: [
            {
                "id": "cw-exact",
                "workflow_key": "anima-exact-published",
                "workflow_version": "1.0.0",
                "model_id": "anima-turbo",
                "state": "published",
                "active": True,
                "manifest": {"title": "Anima Exact"},
                "api_graph": target_graph,
            },
            {
                "id": "cw-similar",
                "workflow_key": "anima-other-lora",
                "workflow_version": "1.0.0",
                "model_id": "anima-turbo",
                "state": "published",
                "active": True,
                "manifest": {"title": "Anima Similar"},
                "api_graph": similar_creation_graph,
            },
            {
                "id": "cw-draft",
                "workflow_key": "anima-draft",
                "workflow_version": "0.1.0",
                "model_id": "anima-turbo",
                "state": "draft",
                "active": False,
                "manifest": {"title": "Anima Draft"},
                "api_graph": target_graph,
            },
        ],
    )

    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
    wf_file = tmp_path / "candidate.json"
    wf_file.write_text(json.dumps(target_graph), encoding="utf-8")

    # Default compares Native + Creation (published)
    res, _, is_err = _parse_mcp(
        await mcp.call_tool("native_workflows_read", {"action": "fingerprint", "compare_path": str(wf_file)})
    )
    assert not is_err
    assert res["count"] == 1
    assert res["creation_count"] == 2
    cmp = res["compare"]
    assert cmp["pools_checked"] == ["native", "creation"]
    exact_sources = {m["source"] for m in cmp["exact_matches"]}
    assert exact_sources == {"comfy", "creation"}
    creation_exact = next(m for m in cmp["exact_matches"] if m["source"] == "creation")
    assert creation_exact["workflow_key"] == "anima-exact-published"
    assert len(cmp["similar_matches"]) == 1
    assert cmp["similar_matches"][0]["source"] == "creation"
    assert cmp["similar_matches"][0]["shared_base_models"] == ["anima-turbo-v1.2.safetensors"]

    # include_creation=False compares Native only
    res_native_only, _, is_err = _parse_mcp(
        await mcp.call_tool(
            "native_workflows_read",
            {"action": "fingerprint", "compare_path": str(wf_file), "include_creation": False},
        )
    )
    assert not is_err
    assert res_native_only["compare"]["pools_checked"] == ["native"]
    assert len(res_native_only["compare"]["exact_matches"]) == 1
    assert res_native_only["compare"]["similar_matches"] == []


# ── 6. Clarified models_inspect & Physical-Duplicate Library Deduplication ──


@pytest.mark.asyncio
async def test_models_inspect_semantics_and_physical_duplicate_library_deduplicate(monkeypatch, tmp_path, capsys):
    _store, repo = _setup_app(monkeypatch, tmp_path)
    keeper = repo.create(
        "model_library",
        "owner",
        {
            "filename": "qwen_image_vae.safetensors",
            "relative_path": "qwen_image_vae.safetensors",
            "model_type": "vae",
            "state": "ready",
            "managed_file": True,
            "sha256": SAMPLE_SHA,
            "size": 335_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "huggingface",
            "source_verification": "verified",
            "tags": ["qwen"],
            "trigger_words": [],
        },
    )
    dup = repo.create(
        "model_library",
        "owner",
        {
            "filename": "qwen_image_vae.safetensors",
            "relative_path": "qwen_image_vae.safetensors",
            "model_type": "vae",
            "state": "ready",
            "managed_file": False,
            "sha256": SAMPLE_SHA,
            "size": 335_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "legacy_cache",
            "tags": ["vae-extra"],
            "trigger_words": ["trigger_from_dup"],
        },
    )
    # Create a model_dependencies record and a registered model pointing to the duplicate ID.
    dep_row = repo.create(
        "model_dependencies",
        "owner",
        {
            "workflow_id": "wf-ref-1",
            "dependencies": [{"id": "d1", "model_id": dup["id"], "candidates": [dup["id"], keeper["id"]]}],
        },
    )
    reg_model = repo.create(
        "models",
        "owner",
        {
            "model_id": "qwen-vae-model",
            "display_name": "Qwen VAE",
            "library_model_id": dup["id"],
        },
    )

    vae_only_graph = {"3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}}}

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "v045-admin-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")

        # 1. models_inspect clarifies ready_by_identity vs ready_by_filename and collapses duplicate records.
        insp, _, is_err = _parse_mcp(await mcp.call_tool("models_inspect", {"workflow": vae_only_graph, "summary": True}))
        assert not is_err
        assert insp["models_ready"] is True
        assert insp["summary"]["ready_by_identity"] == 0
        assert insp["summary"]["ready_by_filename"] == 1
        assert insp["summary"]["ready_effective"] == 1
        assert "readiness_note" in insp
        ready_item = insp["dedupe_report"]["ready_exact"][0]
        assert "status" not in ready_item  # no jarring status='needs_confirmation' on already-ready item
        assert ready_item["effective_status"] == "ready_by_filename"
        assert len(ready_item["matched_library_models"]) == 1
        assert len(ready_item["duplicate_library_ids"]) == 1
        assert insp["dedupe_report"]["duplicate_library_records_detected"] == 1

        # 2. Dry-run deduplicate previews without mutating DB.
        preview, _, is_err = _parse_mcp(
            await mcp.call_tool("models_ingest", {"action": "deduplicate", "dry_run": True})
        )
        assert not is_err
        assert preview["dry_run"] is True
        assert preview["duplicate_group_count"] == 1
        assert preview["total_redundant_records"] == 1
        assert preview["groups"][0]["keeper_id"] == keeper["id"]
        assert preview["groups"][0]["duplicate_ids"] == [dup["id"]]
        assert len(repo.list("model_library", "owner")) == 2

        # 3. Apply deduplicate via CLI (`ccs models dedupe --apply`): merges metadata, rebinds refs, drops dup only.
        rc = cli_main(["models", "dedupe", "--apply"], client=studio)
        assert rc == 0
        applied = json.loads(capsys.readouterr().out)
        assert applied["dry_run"] is False
        assert applied["removed_record_ids"] == [dup["id"]]
        assert applied["rebound_dependency_records"] == 1
        assert applied["rebound_registered_models"] == 1

        remaining = repo.list("model_library", "owner")
        assert [m["id"] for m in remaining] == [keeper["id"]]
        assert set(remaining[0]["tags"]) == {"qwen", "vae-extra"}
        assert remaining[0]["trigger_words"] == ["trigger_from_dup"]
        updated_dep = repo.get("model_dependencies", dep_row["id"], "owner")
        assert updated_dep["dependencies"][0]["model_id"] == keeper["id"]
        assert updated_dep["dependencies"][0]["candidates"] == [keeper["id"]]
        updated_reg = repo.get("models", reg_model["id"], "owner")
        assert updated_reg["library_model_id"] == keeper["id"]

        # 4. Idempotent second run reports 0 duplicates.
        second, _, is_err = _parse_mcp(
            await mcp.call_tool("models_ingest", {"action": "deduplicate", "dry_run": False})
        )
        assert not is_err
        assert second["duplicate_group_count"] == 0
        assert second["total_redundant_records"] == 0


# ── 7. Lightweight api_to_canvas LiteGraph Converter ────────────────────────


@pytest.mark.asyncio
async def test_api_to_canvas_layout_groups_seed_control_and_fingerprint_roundtrip(tmp_path, capsys):
    graph, info = _anima_turbo_graph_and_info(steps=8, cfg=1.0)

    # 1. Offline pure-core conversion (no object_info needed)
    res_offline = api_graph_to_canvas(graph, title="Anima Turbo v1.2 Pure Core", seed_control="fixed")
    canvas = res_offline["canvas"]
    summary = res_offline["summary"]
    assert canvas["version"] == 0.4
    assert summary["api_node_count"] == len(graph)
    assert summary["note_included"] is True
    assert summary["group_count"] == 4
    assert summary["unknown_classes"] == []
    assert canvas["last_link_id"] == len(canvas["links"]) > 0

    # Verify KSampler widgets_values includes seed_control='fixed' right after seed=424242.
    ks_node = next(n for n in canvas["nodes"] if n["type"] == "KSampler")
    assert ks_node["widgets_values"][:7] == [424242, "fixed", 8, 1.0, "euler", "simple", 1.0]

    # Verify Note card contains model + LoRA + resolution info.
    note_node = next(n for n in canvas["nodes"] if n["type"] == "Note")
    assert "anima-turbo-v1.2.safetensors" in note_node["widgets_values"][0]
    assert "Anima_in_real_update_v2_epoch_20.safetensors" in note_node["widgets_values"][0]
    assert "1024x1280" in note_node["widgets_values"][0]

    # Verify non-overlapping group bounding boxes left-to-right.
    xs = [g["bounding"][0] for g in canvas["groups"]]
    assert xs == sorted(xs)
    for g1, g2 in zip(canvas["groups"], canvas["groups"][1:]):
        assert g1["bounding"][0] + g1["bounding"][2] < g2["bounding"][0]

    # Round-trip parity: client fingerprint AND server model_dependencies.scan match the API graph!
    fp_api = extract_workflow_fingerprint_local(graph)
    fp_canvas = extract_workflow_fingerprint_local(canvas)
    assert fp_canvas["digest"] == fp_api["digest"]
    assert fp_canvas["diffusion_models"] == fp_api["diffusion_models"]
    assert fp_canvas["active_loras"] == fp_api["active_loras"]

    scanned_api = {(d["model_type"], d["reference"]) for d in deps.scan({"api_graph": graph})}
    scanned_canvas = {(d["model_type"], d["reference"]) for d in deps.scan({"editable_graph": canvas})}
    assert scanned_canvas == scanned_api

    # 2. With object_info via MCP native_api_to_canvas + out_path
    studio = StudioClient("http://testserver", "tok")
    mcp = create_mcp_server(client=studio, profile="readonly", toolsets="native")
    out_canvas = tmp_path / "anima_canvas.json"
    mcp_res, _, is_err = _parse_mcp(
        await mcp.call_tool(
            "native_api_to_canvas",
            {
                "workflow": graph,
                "object_info": info,
                "title": "Anima Canvas MCP",
                "out_path": str(out_canvas),
            },
        )
    )
    assert not is_err
    assert mcp_res["saved_to"] == str(out_canvas.resolve())
    assert len(mcp_res["summary"]["used_object_info_classes"]) == len(info)
    written = json.loads(out_canvas.read_text(encoding="utf-8"))
    assert written["version"] == 0.4

    # 3. CLI `ccs native api-to-canvas`
    api_file = tmp_path / "api.json"
    cli_out = tmp_path / "cli_canvas.json"
    api_file.write_text(json.dumps(graph), encoding="utf-8")
    rc = cli_main(["native", "api-to-canvas", str(api_file), "-o", str(cli_out), "--title", "CLI Canvas"], client=studio)
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["saved_to"] == str(cli_out.resolve())
    assert cli_out.is_file()
