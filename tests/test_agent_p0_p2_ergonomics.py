"""Regression tests for P0-P2 agent MCP/CLI ergonomics, matching, retry caps, and HF file search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from app.agent_client import StudioClient, StudioClientError
from app.agent_service import inspect_models_with_dedupe
from app.cli import main as cli_main
from app.config import settings
from app.db import Store
from app.gpu import allocation_retry
from app.gpu.model_dependencies import inspect_workflow
from app.gpu.model_sources import SourceHTTP, Sources, clear_hf_metadata_cache
from app.gpu.repository import Repository
from app.gpu.workflow_lint import extract_workflow_fingerprint
from app.gpu.workflow_scaffold import build_workflow_scaffold
from app.job_schemas import Policy
from app.main import app
from app.mcp_server import create_mcp_server
from colab_studio_client.service import _fuzzy_stem
from fastapi.testclient import TestClient
from mcp.types import CallToolResult, TextContent

SAMPLE_SHA = "e" * 64
SAMPLE_DRIVE_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz654321"
COMMIT_SHA = "1234567890abcdef1234567890abcdef12345678"


def _setup_app(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("STUDIO_OFFLINE_TEST", "1")
    monkeypatch.setattr(settings, "studio_api_token", "ergo-admin-tok")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "creation_comfy_url", "https://creation.test")
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    monkeypatch.setattr(app.state, "store", store, raising=False)
    repo = Repository(store)
    return store, repo, {"Authorization": "Bearer ergo-admin-tok"}


def _parse_mcp(res: Any) -> tuple[dict[str, Any], bool]:
    assert isinstance(res, CallToolResult)
    assert res.content and isinstance(res.content[0], TextContent)
    data = res.structuredContent if isinstance(res.structuredContent, dict) else json.loads(res.content[0].text)
    return data, bool(res.isError)


def _sample_t2i_graph_and_info(*, denoise: float = 1.0, include_load_image: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    graph: dict[str, Any] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ergo_base.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "_meta": {"title": "Positive"}, "inputs": {"text": "sunrise", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "_meta": {"title": "Negative"}, "inputs": {"text": "blurry", "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "5": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["1", 0], "shift": 3.0},
        },
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["5", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
                "seed": 42,
                "steps": 24,
                "cfg": 5.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": denoise,
            },
        },
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "ergo"}},
    }
    info: dict[str, Any] = {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["ergo_base.safetensors"]]}}, "output": ["MODEL", "CLIP", "VAE"]},
        "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {"multiline": True}], "clip": ["CLIP"]}}, "output": ["CONDITIONING"]},
        "EmptyLatentImage": {
            "input": {
                "required": {
                    "width": ["INT", {"default": 1024, "min": 16, "max": 4096, "step": 8}],
                    "height": ["INT", {"default": 1024, "min": 16, "max": 4096, "step": 8}],
                    "batch_size": ["INT", {"default": 1, "min": 1, "max": 64}],
                }
            },
            "output": ["LATENT"],
        },
        "ModelSamplingAuraFlow": {
            "input": {"required": {"model": ["MODEL"], "shift": ["FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.1}]}},
            "output": ["MODEL"],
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
                    "sampler_name": [["euler", "dpmpp_2m", "res_multistep"]],
                    "scheduler": [["normal", "simple", "karras"]],
                    "denoise": ["FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}],
                }
            },
            "output": ["LATENT"],
        },
        "VAEDecode": {"input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}}, "output": ["IMAGE"]},
        "SaveImage": {"input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}}, "output": []},
    }
    if include_load_image:
        graph["9"] = {"class_type": "LoadImage", "inputs": {"image": "sample.png"}}
        info["LoadImage"] = {"input": {"required": {"image": [["sample.png"]]}}, "output": ["IMAGE", "MASK"]}
    return graph, info


# ── P0 #1: Windows backslash subdir prefix matching ─────────────────────────


def test_p0_models_inspect_windows_subdir_prefix_matches_ready_basename(monkeypatch, tmp_path):
    """Windows subdir prefixes like 'moss画风\\sky02mossv1.safetensors' must resolve to path_mismatch + ready_needs_path_rewrite."""
    _store, repo, _auth = _setup_app(monkeypatch, tmp_path)

    # Seed the exact basenames plus 8 noisy 'moss*' LoRAs that previously crowded out Top-5 fuzzy matches.
    for idx in range(8):
        repo.create(
            "model_library",
            "owner",
            {
                "filename": f"moss_noise_{idx}.safetensors",
                "model_type": "loras",
                "state": "ready",
                "sha256": f"{idx:064x}",
                "size": 50_000_000,
                "drive_file_id": f"1NoiseDriveId{idx:020d}",
                "source": "civitai",
            },
        )
    sky_model = repo.create(
        "model_library",
        "owner",
        {
            "filename": "sky02mossv1.safetensors",
            "model_type": "loras",
            "state": "ready",
            "sha256": "1" * 64,
            "size": 120_000_000,
            "drive_file_id": "1SkyDriveId0000000000000000000001",
            "source": "civitai",
        },
    )
    dmd_model = repo.create(
        "model_library",
        "owner",
        {
            "filename": "lodestones-8-steps-dmd2-lora.safetensors",
            "model_type": "loras",
            "state": "ready",
            "sha256": "2" * 64,
            "size": 240_000_000,
            "drive_file_id": "1DmdDriveId0000000000000000000002",
            "source": "huggingface",
        },
    )

    graph = {
        "1": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"lora_name": r"moss画风\sky02mossv1.safetensors", "strength_model": 0.8},
        },
        "2": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"lora_name": r"moss画风\lodestones-8-steps-dmd2-lora.safetensors", "strength_model": 1.0},
        },
        "3": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"lora_name": r"moss画风\truly_missing_style.safetensors", "strength_model": 0.7},
        },
    }

    # 1. Server-side inspect_workflow keeps runtime safety (models_ready=False, match_kind='path_mismatch')
    #    and attaches suggested_reference for unique ready basename matches.
    server_models = repo.list("model_library", "owner")
    insp = inspect_workflow({"prompt": graph}, server_models)
    assert insp["models_ready"] is False
    assert insp["models_ready_by_filename"] is False
    deps_by_ref = {d["reference"]: d for d in insp["dependencies"]}
    assert deps_by_ref[r"moss画风\sky02mossv1.safetensors"]["status"] == "needs_confirmation"
    assert deps_by_ref[r"moss画风\sky02mossv1.safetensors"]["match_kind"] == "path_mismatch"
    assert deps_by_ref[r"moss画风\sky02mossv1.safetensors"]["suggested_reference"] == "sky02mossv1.safetensors"
    assert deps_by_ref[r"moss画风\sky02mossv1.safetensors"]["candidates"] == [sky_model["id"]]
    assert deps_by_ref[r"moss画风\lodestones-8-steps-dmd2-lora.safetensors"]["suggested_reference"] == "lodestones-8-steps-dmd2-lora.safetensors"
    assert deps_by_ref[r"moss画风\truly_missing_style.safetensors"]["status"] == "unresolved"

    # 2. _fuzzy_stem strips Windows directory prefix so folder token 'moss' never pollutes similarity.
    assert "moss" not in _fuzzy_stem(r"moss画风\lodestones-8-steps-dmd2-lora.safetensors")
    assert _fuzzy_stem(r"moss画风\lodestones-8-steps-dmd2-lora.safetensors") == _fuzzy_stem("lodestones-8-steps-dmd2-lora.safetensors")

    # 3. Client-side inspect_models_with_dedupe places both into ready_needs_path_rewrite and excludes from missing_no_source.
    wf_file = tmp_path / "win_prefix.json"
    wf_file.write_text(json.dumps(graph), encoding="utf-8")
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "ergo-admin-tok", client=http_client)
        out = inspect_models_with_dedupe(studio, str(wf_file), summary=True)
        dedupe = out["dedupe_report"]
        rewrites = {d["reference"]: d for d in dedupe["ready_needs_path_rewrite"]}
        assert set(rewrites) == {
            r"moss画风\sky02mossv1.safetensors",
            r"moss画风\lodestones-8-steps-dmd2-lora.safetensors",
        }
        assert rewrites[r"moss画风\sky02mossv1.safetensors"]["effective_status"] == "ready_by_basename_strip_prefix"
        assert rewrites[r"moss画风\sky02mossv1.safetensors"]["suggested_reference"] == "sky02mossv1.safetensors"
        assert rewrites[r"moss画风\sky02mossv1.safetensors"]["matched_library_models"][0]["id"] == sky_model["id"]
        assert rewrites[r"moss画风\lodestones-8-steps-dmd2-lora.safetensors"]["matched_library_models"][0]["id"] == dmd_model["id"]
        # Truly missing model stays in missing_no_source, while basename-matched models are NOT duplicated there.
        assert [d["reference"] for d in dedupe["missing_no_source"]] == [r"moss画风\truly_missing_style.safetensors"]

    # 4. Scaffold keeps path_mismatch in missing_models (runtime safe) and exposes suggested_reference.
    sc = build_workflow_scaffold(api_graph=graph, object_info={}, library_models=server_models)
    missing_by_ref = {m["reference"]: m for m in sc["report"]["missing_models"]}
    assert missing_by_ref[r"moss画风\sky02mossv1.safetensors"]["match_kind"] == "path_mismatch"
    assert missing_by_ref[r"moss画风\sky02mossv1.safetensors"]["suggested_reference"] == "sky02mossv1.safetensors"


def test_p0_client_basename_fallback_handles_older_server_unresolved(monkeypatch):
    """Even against an older server returning status='unresolved', client fallback catches basename match."""
    studio = StudioClient("http://testserver", "tok")
    monkeypatch.setattr(
        studio,
        "inspect_workflow_models",
        lambda payload: {
            "models_ready": False,
            "dependencies": [
                {
                    "node_id": "1",
                    "node_type": "LoraLoader",
                    "field": "lora_name",
                    "model_type": "loras",
                    "reference": r"sub\sky02mossv1.safetensors",
                    "required": True,
                    "status": "unresolved",
                }
            ],
        },
    )
    monkeypatch.setattr(
        studio,
        "list_model_library",
        lambda **kw: {
            "items": [
                {
                    "id": "m-sky",
                    "filename": "sky02mossv1.safetensors",
                    "model_type": "loras",
                    "state": "ready",
                    "size": 1000,
                }
            ]
        },
    )
    out = inspect_models_with_dedupe(studio, {"1": {"class_type": "LoraLoader", "inputs": {}}}, summary=True)
    assert len(out["dedupe_report"]["ready_needs_path_rewrite"]) == 1
    assert out["dedupe_report"]["ready_needs_path_rewrite"][0]["suggested_reference"] == "sky02mossv1.safetensors"
    assert out["dedupe_report"]["missing_no_source"] == []


# ── P0 #2: Server-side max_allocation_attempts ──────────────────────────────


def test_p0_policy_and_allocation_retry_enforce_server_side_max_allocation_attempts(monkeypatch, tmp_path):
    """Per-job max_allocation_attempts overrides global max_retries=60 and aborts on server after exact attempts."""
    store, repo, _auth = _setup_app(monkeypatch, tmp_path)

    # Policy validation bounds
    p = Policy(provider="colab", max_allocation_attempts=20)
    assert p.max_allocation_attempts == 20
    with pytest.raises(ValueError):
        Policy(provider="colab", max_allocation_attempts=0)
    with pytest.raises(ValueError):
        Policy(provider="colab", max_allocation_attempts=61)

    # Global retry setting is 60, but job sets max_allocation_attempts=2 (1 initial + 1 retry).
    allocation_retry.save_allocation_retry_settings(
        store,
        "owner",
        {
            "enabled": True,
            "max_retries": 60,
            "retry_interval_seconds": 10,
            "gpu_pool": [{"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}],
        },
    )
    acct = repo.create(
        "accounts",
        "owner",
        {
            "account_id": "acct-1",
            "alias": "A1",
            "provider": "colab",
            "connected": True,
            "enabled": True,
            "allow_allocation": True,
            "colab_auth_state": "healthy",
            "drive_auth_state": "healthy",
        },
        record_id="acct-1",
    )
    job, _ = repo.create_job(
        "owner",
        {"kind": "test"},
        "idem-retry-cap-1",
        admitted={
            "project_id": "p1",
            "provider": "colab",
            "instance_pool": "ephemeral",
            "workflow_smoke": True,
            "account_id": acct["id"],
            "requested_account_id": acct["id"],
            "requested_spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
            "initial_requested_spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
            "max_allocation_attempts": 2,
            "execution_policy": {"provider": "colab", "account_id": acct["id"], "max_allocation_attempts": 2},
        },
    )

    # Sync attempt 1 -> allocation_retry.max_retries is 1 (not 60) and exposes max_allocation_attempts=2.
    synced = allocation_retry.sync_attempt_state(repo, job, now=1000.0)
    assert synced["allocation_retry"]["max_retries"] == 1
    assert synced["allocation_retry"]["max_allocation_attempts"] == 2

    # Failure #1 -> schedules attempt 2 (retries_used=1).
    deferred = allocation_retry.maybe_defer_allocation_retry(
        repo,
        synced,
        None,
        1010.0,
        error_code="gpu_capacity_unavailable",
        error_message="no L4",
        jitter_fn=lambda: 0.0,
    )
    assert deferred is not None
    assert deferred["allocation_retry"]["attempt"] == 2
    assert deferred["allocation_retry"]["retries_used"] == 1
    assert deferred["allocation_retry"]["max_retries"] == 1
    assert deferred["allocation_retry"]["max_allocation_attempts"] == 2

    # Failure #2 -> exhausted on server even without any client polling.
    exhausted = allocation_retry.maybe_defer_allocation_retry(
        repo,
        deferred,
        None,
        1030.0,
        error_code="gpu_capacity_unavailable",
        error_message="no L4 again",
        jitter_fn=lambda: 0.0,
    )
    assert exhausted is None
    latest = repo.get("jobs", job["id"], "owner")
    assert latest["allocation_retry"]["phase"] == "exhausted"
    assert latest["allocation_retry"]["active"] is False
    assert latest["allocation_retry"]["max_allocation_attempts"] == 2

    # Also verify max_allocation_attempts=1 aborts on the very first failure (0 retries).
    job_one, _ = repo.create_job(
        "owner",
        {"kind": "test-one"},
        "idem-retry-cap-one",
        admitted={
            "project_id": "p1",
            "provider": "colab",
            "instance_pool": "ephemeral",
            "workflow_smoke": True,
            "account_id": acct["id"],
            "requested_account_id": acct["id"],
            "requested_spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
            "initial_requested_spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
            "max_allocation_attempts": 1,
            "execution_policy": {"provider": "colab", "account_id": acct["id"], "max_allocation_attempts": 1},
        },
    )
    synced_one = allocation_retry.sync_attempt_state(repo, job_one, now=2000.0)
    assert synced_one["allocation_retry"]["max_retries"] == 0
    assert synced_one["allocation_retry"]["max_allocation_attempts"] == 1
    assert (
        allocation_retry.maybe_defer_allocation_retry(
            repo,
            synced_one,
            None,
            2010.0,
            error_code="gpu_capacity_unavailable",
            error_message="no L4",
            jitter_fn=lambda: 0.0,
        )
        is None
    )
    latest_one = repo.get("jobs", job_one["id"], "owner")
    assert latest_one["allocation_retry"]["phase"] == "exhausted"
    assert latest_one["allocation_retry"]["retries_used"] == 0


@pytest.mark.asyncio
async def test_p0_mcp_workflow_smoke_and_generate_forward_max_attempts_and_resume_hint(monkeypatch, tmp_path):
    """MCP workflow_smoke & generate_run forward max_attempts to server and preserve it in resume_hint."""
    _setup_app(monkeypatch, tmp_path)
    studio = StudioClient("http://testserver", "ergo-admin-tok")
    captured_smoke: list[dict[str, Any]] = []
    captured_submit: list[dict[str, Any]] = []

    monkeypatch.setattr(
        studio,
        "list_workflows",
        lambda **kw: [{"id": "wf-1", "workflow_key": "demo-wf", "workflow_version": 1, "model_id": "m-1", "state": "published", "active": True, "manifest": {"parameters": {}}}],
    )
    monkeypatch.setattr(studio, "ensure_project", lambda pid=None: "proj-1")

    def fake_real_smoke(wf_id, **kwargs):
        captured_smoke.append(kwargs)
        return {"id": "smoke-job-1", "state": "allocating", "max_allocation_attempts": kwargs.get("max_allocation_attempts")}

    def fake_submit_job(payload, **kwargs):
        captured_submit.append(payload)
        return {"id": "gen-job-1", "state": "allocating", "max_allocation_attempts": payload["execution_policy"].get("max_allocation_attempts")}

    def fake_wait_job(job_id, **kwargs):
        raise StudioClientError("timeout", code="WAIT_TIMEOUT", detail={"id": job_id, "state": "allocating"}, retryable=True)

    monkeypatch.setattr(studio, "real_smoke", fake_real_smoke)
    monkeypatch.setattr(studio, "submit_job", fake_submit_job)
    monkeypatch.setattr(studio, "wait_job", fake_wait_job)

    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")

    smoke_out, is_err = _parse_mcp(
        await mcp.call_tool(
            "workflow_smoke",
            {"workflow_id": "wf-1", "gpu": "L4", "account_id": "acct-1", "max_attempts": 20, "wait_seconds": 1},
        )
    )
    assert not is_err
    assert captured_smoke[-1]["max_allocation_attempts"] == 20
    assert smoke_out["timed_out"] is True
    assert "max_attempts=20" in smoke_out["resume_hint"]

    gen_out, is_err = _parse_mcp(
        await mcp.call_tool(
            "generate_run",
            {"workflow": "demo-wf", "provider": "colab", "max_attempts": 15, "wait_seconds": 1},
        )
    )
    assert not is_err
    assert captured_submit[-1]["execution_policy"]["max_allocation_attempts"] == 15
    assert gen_out["timed_out"] is True
    assert "max_attempts=15" in gen_out["resume_hint"]


# ── P1 #3: Resume continuity (native_prep prep_id & creation_test job_id) ───


@pytest.mark.asyncio
async def test_p1_native_prep_resume_by_prep_id_and_creation_test_job_id(monkeypatch, tmp_path, capsys):
    studio = StudioClient("http://testserver", "ergo-admin-tok")

    # 1. native_run(prep=True) timeout returns prep_id + resume_hint referencing native_prep(prep_id=...).
    monkeypatch.setattr(studio, "native_prep_models", lambda payload: {"id": "prep-abc-123", "state": "preparing"})
    monkeypatch.setattr(
        studio,
        "wait_native_prep",
        lambda ident, **kw: (
            {"id": ident, "state": "ready"}
            if ident == "prep-done-999"
            else (_ for _ in ()).throw(StudioClientError("timeout", code="WAIT_TIMEOUT", detail={"id": ident, "state": "preparing"}, retryable=True))
        ),
    )
    monkeypatch.setattr(studio, "native_prep_status", lambda ident: {"id": ident, "state": "preparing", "progress": 0.5})

    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")

    run_out, is_err = _parse_mcp(
        await mcp.call_tool("native_run", {"workflow": {"1": {"class_type": "SaveImage", "inputs": {}}}, "prep": True, "prep_timeout": 1})
    )
    assert not is_err
    assert run_out["timed_out"] is True
    assert run_out["stage"] == "prep"
    assert run_out["prep_id"] == "prep-abc-123"
    assert "native_prep(prep_id='prep-abc-123', wait=True)" in run_out["resume_hint"]

    # 2. native_prep(prep_id=..., wait=False) inspects status; wait=True resumes without re-passing workflow.
    st_out, is_err = _parse_mcp(await mcp.call_tool("native_prep", {"prep_id": "prep-abc-123", "wait": False}))
    assert not is_err
    assert st_out["id"] == "prep-abc-123"

    done_out, is_err = _parse_mcp(await mcp.call_tool("native_prep", {"prep_id": "prep-done-999", "wait": True}))
    assert not is_err
    assert done_out["prep_id"] == "prep-done-999"
    assert done_out["final"]["state"] == "ready"

    # CLI ccs native prep --prep-id also works
    code = cli_main(["native", "prep", "--prep-id", "prep-done-999", "--wait"], client=studio)
    cli_prep_out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert cli_prep_out["prep_id"] == "prep-done-999"
    assert cli_prep_out["final"]["state"] == "ready"

    # 3. creation_test timeout returns job_id == prompt_id and direct job_status resume_hint (MCP + CLI).
    monkeypatch.setattr(
        studio,
        "creation_api_test",
        lambda *a, **kw: (_ for _ in ()).throw(
            StudioClientError("timeout", code="WAIT_TIMEOUT", detail={"prompt_id": "job-creation-777"}, retryable=True)
        ),
    )
    ct_out, is_err = _parse_mcp(
        await mcp.call_tool(
            "relay_api_manage",
            {"action": "creation_test", "workflow": {"1": {"class_type": "SaveImage", "inputs": {}}}, "wait_seconds": 1},
        )
    )
    assert not is_err
    assert ct_out["prompt_id"] == "job-creation-777"
    assert ct_out["job_id"] == "job-creation-777"
    assert "job_status(job_id='job-creation-777', wait=True)" in ct_out["resume_hint"]

    wf_file = tmp_path / "ct.json"
    wf_file.write_text(json.dumps({"1": {"class_type": "SaveImage", "inputs": {}}}), encoding="utf-8")
    code = cli_main(["creation-api", "test", str(wf_file)], client=studio)
    cli_ct = json.loads(capsys.readouterr().out)
    assert code == 1
    assert cli_ct["timed_out"] is True
    assert cli_ct["job_id"] == "job-creation-777"
    assert "ccs jobs status job-creation-777 --wait" in cli_ct["resume_command"]


# ── P1 #4: Compact default outputs & models_list batch lookup ───────────────


@pytest.mark.asyncio
async def test_p1_compact_outputs_for_fingerprint_ingest_wait_scaffold_and_models_list(monkeypatch, tmp_path):
    _store, repo, _auth = _setup_app(monkeypatch, tmp_path)
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "ergo_base.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 2_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "huggingface",
        },
    )
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "alpha_lora.safetensors",
            "model_type": "loras",
            "state": "ready",
            "sha256": "a" * 64,
            "size": 100_000_000,
            "drive_file_id": "1AlphaDrive0000000000000000000001",
            "source": "civitai",
        },
    )
    graph, info = _sample_t2i_graph_and_info()
    wf_file = tmp_path / "compact_wf.json"
    wf_file.write_text(json.dumps(graph), encoding="utf-8")

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "ergo-admin-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")

        # 4a. native_workflows_read(action='fingerprint', compare_path=...) omits full workflows list by default.
        fp = extract_workflow_fingerprint(graph)
        monkeypatch.setattr(
            studio,
            "native_workflows_list",
            lambda refresh=False: {
                "active": [
                    {"source": "comfy", "path": "saved1.json", "node_count": 8, "fingerprint": fp},
                    {"source": "comfy", "path": "saved2.json", "node_count": 8, "fingerprint": fp},
                ]
            },
        )
        fp_compact, is_err = _parse_mcp(
            await mcp.call_tool("native_workflows_read", {"action": "fingerprint", "compare_path": str(wf_file)})
        )
        assert not is_err
        assert fp_compact["count"] == 2
        assert "workflows" not in fp_compact
        assert len(fp_compact["compare"]["exact_matches"]) == 2

        fp_full, is_err = _parse_mcp(
            await mcp.call_tool("native_workflows_read", {"action": "fingerprint", "compare_path": str(wf_file), "full": True})
        )
        assert not is_err
        assert len(fp_full["workflows"]) == 2

        # 4b. models_ingest & models_wait compact by default, full when full=True.
        monkeypatch.setattr(
            studio,
            "resolve_model_url",
            lambda url, **kw: {
                "files": [
                    {
                        "filename": Path(url).name,
                        "download_url": url,
                        "source_url": url,
                        "source": "https",
                        "expected_size": 12345,
                    }
                ]
            },
        )
        monkeypatch.setattr(
            studio,
            "add_library_model",
            lambda payload: {
                "id": f"id-{payload['filename']}",
                "filename": payload["filename"],
                "model_type": payload["model_type"],
                "state": "pending",
                "size": 12345,
                "source_identity": {"huge": "x" * 500},
                "external_source": {"url": payload["source_url"]},
            },
        )
        monkeypatch.setattr(
            studio,
            "prepare_library_model",
            lambda mid, **kw: {"id": f"task-{mid}", "state": "pending", "logs": ["verbose"] * 20},
        )
        monkeypatch.setattr(
            studio,
            "get_library_model",
            lambda mid: {
                "id": mid,
                "filename": f"{mid}.safetensors",
                "model_type": "loras",
                "state": "ready",
                "size": 12345,
                "sha256": SAMPLE_SHA,
                "references": [{"workflow_id": "w1"}] * 10,
                "external_source": {"url": "https://example.com/a"},
            },
        )
        ing_compact, is_err = _parse_mcp(
            await mcp.call_tool(
                "models_ingest",
                {
                    "action": "add",
                    "items": [{"url": "https://example.com/a.safetensors", "model_type": "loras"}],
                    "wait": True,
                },
            )
        )
        assert not is_err
        assert "created" not in ing_compact["results"][0]
        assert "prepare" not in ing_compact["results"][0]
        assert ing_compact["results"][0]["task_id"] == "task-id-a.safetensors"
        assert "references" not in ing_compact["wait"]["models"][0]
        assert ing_compact["wait"]["models"][0]["integrity"] == "verified"

        wait_compact, is_err = _parse_mcp(await mcp.call_tool("models_wait", {"model_ids": ["id-a"]}))
        assert not is_err
        assert "references" not in wait_compact["models"][0]
        assert wait_compact["models"][0]["integrity"] == "verified"

        wait_full, is_err = _parse_mcp(await mcp.call_tool("models_wait", {"model_ids": ["id-a"], "full": True}))
        assert not is_err
        assert "references" in wait_full["models"][0]

        # 4c. workflow_scaffold omits core_nodes & model_inspection.dependencies by default.
        draft_path = tmp_path / "compact_draft.json"
        sc_compact, is_err = _parse_mcp(
            await mcp.call_tool(
                "workflow_scaffold",
                {"workflow_path": str(wf_file), "object_info": info, "out_path": str(draft_path)},
            )
        )
        assert not is_err
        assert "core_nodes" not in sc_compact["report"]
        assert "model_inspection" not in sc_compact["report"]
        assert sc_compact["report"]["model_inspection_summary"]["models_ready"] is True
        assert sc_compact["report"]["param_preset"] == "standard"

        sc_full, is_err = _parse_mcp(
            await mcp.call_tool(
                "workflow_scaffold",
                {"workflow_path": str(wf_file), "object_info": info, "out_path": str(draft_path), "full": True},
            )
        )
        assert not is_err
        assert "core_nodes" in sc_full["report"]
        assert "model_inspection" in sc_full["report"]

        # 4d. models_list supports batch filenames (with Windows prefix) and filenames_only=True.
        ml_batch, is_err = _parse_mcp(
            await mcp.call_tool(
                "models_list",
                {"filenames": [r"sub\alpha_lora.safetensors", "missing_one.safetensors"]},
            )
        )
        assert not is_err
        assert ml_batch["matched_count"] == 1
        assert ml_batch["items"][0]["filename"] == "alpha_lora.safetensors"
        assert ml_batch["missing_filenames"] == ["missing_one.safetensors"]

        ml_names, is_err = _parse_mcp(await mcp.call_tool("models_list", {"filenames_only": True}))
        assert not is_err
        assert "items" not in ml_names
        assert set(ml_names["filenames"]) == {"ergo_base.safetensors", "alpha_lora.safetensors"}


# ── P2 #5: resolve_batch, search_hf_files, and HF metadata short-TTL cache ──


@pytest.mark.asyncio
async def test_p2_hf_metadata_cache_search_hf_files_and_resolve_batch(monkeypatch, tmp_path):
    _store, _repo, _auth = _setup_app(monkeypatch, tmp_path)
    clear_hf_metadata_cache()

    fetch_count = {"calls": 0}
    fake_meta = {
        "sha": COMMIT_SHA,
        "siblings": [
            {"rfilename": "comfyui/moss_image_heal_bf16.safetensors", "size": 3_000_000_000, "lfs": {"sha256": SAMPLE_SHA, "size": 3_000_000_000}},
            {"rfilename": "loras/style_alpha_v1.safetensors", "size": 100_000_000, "lfs": {"sha256": "a" * 64, "size": 100_000_000}},
            {"rfilename": "loras/style_beta_v2.safetensors", "size": 120_000_000, "lfs": {"sha256": "b" * 64, "size": 120_000_000}},
            {"rfilename": "README.md", "size": 1024},
        ],
    }

    def fake_json(self, url: str):
        fetch_count["calls"] += 1
        if "huggingface.co/api/models/org/demo-archive" in url:
            return fake_meta
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(SourceHTTP, "json", fake_json)
    monkeypatch.setattr(SourceHTTP, "use_hf_metadata_cache", True, raising=False)

    # 1. Shared short-TTL cache deduplicates across Sources instances for same token, isolates different tokens.
    h1 = SourceHTTP(tokens={"huggingface": "tok-A"})
    h2 = SourceHTTP(tokens={"huggingface": "tok-A"})
    h3 = SourceHTTP(tokens={"huggingface": "tok-B"})
    try:
        Sources(h1).huggingface("org/demo-archive", "main", "comfyui/moss_image_heal_bf16.safetensors")
        Sources(h2).huggingface("org/demo-archive", "main", "loras/style_alpha_v1.safetensors")
        assert fetch_count["calls"] == 1
        Sources(h3).huggingface("org/demo-archive", "main", "loras/style_beta_v2.safetensors")
        assert fetch_count["calls"] == 2
    finally:
        h1.close()
        h2.close()
        h3.close()
        clear_hf_metadata_cache()

    # 2. MCP & HTTP search_hf_files + resolve_batch.
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "ergo-admin-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")

        hf_res, is_err = _parse_mcp(
            await mcp.call_tool(
                "models_search_resolve",
                {
                    "action": "search_hf_files",
                    "repo_id": "org/demo-archive",
                    "filenames": [r"moss画风\moss_image_heal_bf16.safetensors", "not_there.safetensors"],
                },
            )
        )
        assert not is_err
        assert hf_res["total_matched"] == 1
        assert hf_res["matches"][0]["path"] == "comfyui/moss_image_heal_bf16.safetensors"
        assert hf_res["matches"][0]["exact_match"] is True
        assert hf_res["missing_filenames"] == ["not_there.safetensors"]

        hf_q, is_err = _parse_mcp(
            await mcp.call_tool(
                "models_search_resolve",
                {"action": "search_hf_files", "repo_id": "org/demo-archive", "query": "style beta"},
            )
        )
        assert not is_err
        assert [m["filename"] for m in hf_q["matches"]] == ["style_beta_v2.safetensors"]

        batch_res, is_err = _parse_mcp(
            await mcp.call_tool(
                "models_search_resolve",
                {
                    "action": "resolve_batch",
                    "urls": [
                        "https://huggingface.co/org/demo-archive/resolve/main/loras/style_alpha_v1.safetensors",
                        "https://huggingface.co/org/demo-archive/resolve/main/loras/does_not_exist.safetensors",
                    ],
                },
            )
        )
        assert not is_err
        assert batch_res["summary"] == {"total": 2, "ok": 1, "failed": 1}
        assert batch_res["results"][0]["ok"] is True
        assert batch_res["results"][0]["files"][0]["filename"] == "style_alpha_v1.safetensors"
        assert batch_res["results"][1]["ok"] is False
    clear_hf_metadata_cache()


# ── P2 #6: workflow_scaffold param_preset ('standard' vs 'full') ────────────


def test_p2_workflow_scaffold_param_preset_standard_vs_full():
    # Pure T2I (denoise=1.0, shift=3.0, sampler_name, scheduler): standard hides advanced sampler knobs.
    t2i_graph, t2i_info = _sample_t2i_graph_and_info(denoise=1.0, include_load_image=False)
    sc_std = build_workflow_scaffold(api_graph=t2i_graph, object_info=t2i_info, library_models=[], param_preset="standard")
    std_params = sc_std["draft"]["manifest"]["parameters"]
    assert set(std_params.keys()) == {"prompt", "negative_prompt", "width", "height", "seed", "steps", "cfg"}
    assert all(isinstance(spec.get("description"), str) and spec["description"].strip() for spec in std_params.values())
    assert sc_std["report"]["param_preset"] == "standard"
    assert sc_std["report"]["validation_ok"] is True

    # Full preset exposes denoise, shift, sampler_name, scheduler as well.
    sc_full = build_workflow_scaffold(api_graph=t2i_graph, object_info=t2i_info, library_models=[], param_preset="full")
    full_params = sc_full["draft"]["manifest"]["parameters"]
    assert {"denoise", "shift", "sampler_name", "scheduler"}.issubset(full_params.keys())
    assert sc_full["report"]["param_preset"] == "full"
    assert sc_full["report"]["validation_ok"] is True

    # Img2Img / refine (LoadImage + denoise=0.65): standard keeps ref_1 AND denoise, still hides shift/sampler/scheduler.
    i2i_graph, i2i_info = _sample_t2i_graph_and_info(denoise=0.65, include_load_image=True)
    sc_i2i = build_workflow_scaffold(api_graph=i2i_graph, object_info=i2i_info, library_models=[], param_preset="standard")
    i2i_params = sc_i2i["draft"]["manifest"]["parameters"]
    assert {"prompt", "negative_prompt", "ref_1", "width", "height", "seed", "steps", "cfg", "denoise"} == set(i2i_params.keys())
    assert "shift" not in i2i_params
    assert "sampler_name" not in i2i_params
    assert "scheduler" not in i2i_params
    assert sc_i2i["report"]["validation_ok"] is True
