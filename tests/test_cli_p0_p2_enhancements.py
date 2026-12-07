"""Regression & feature tests for P0–P2 CLI, MCP, Model Inspection, Creation API Export,
Workflow Fingerprinting, and Community Compatibility Lint optimizations."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.agent_client import StudioClient, StudioClientError
from app.agent_service import extract_workflow_fingerprint_local
from app.cli import main as cli_main
from app.config import settings
from app.db import Store
from app.gpu import model_dependencies as deps
from app.gpu.repository import Repository
from app.gpu.workflow_lint import extract_workflow_fingerprint, lint_workflow_compatibility
from app.main import app
from app.mcp_server import create_mcp_server
from fastapi.testclient import TestClient
from mcp.types import CallToolResult, TextContent
from PIL import Image

SAMPLE_SHA = "a" * 64
SAMPLE_DRIVE_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz123456"


def _setup_app(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("STUDIO_OFFLINE_TEST", "1")
    monkeypatch.setattr(settings, "studio_api_token", "p0p2-admin-tok")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "creation_comfy_url", "https://creation.test")
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    monkeypatch.setattr(app.state, "store", store, raising=False)
    repo = Repository(store)
    auth = {"Authorization": "Bearer p0p2-admin-tok"}
    return store, repo, auth


def _sample_graph_and_info() -> tuple[dict[str, Any], dict[str, Any]]:
    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "demo_base_fp8.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "_meta": {"title": "Positive Prompt"}, "inputs": {"text": "sunset", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "_meta": {"title": "Negative Prompt"}, "inputs": {"text": "blurry, lowres", "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
                "seed": 42,
                "steps": 20,
                "cfg": 5.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
            },
        },
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "demo"}},
    }
    object_info = {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["demo_base_fp8.safetensors"]]}}, "output": ["MODEL", "CLIP", "VAE"]},
        "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {"multiline": True}], "clip": ["CLIP"]}}, "output": ["CONDITIONING"]},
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
                    "seed": ["INT", {"default": 0, "min": 0, "max": 9007199254740991}],
                    "steps": ["INT", {"default": 20, "min": 1, "max": 10000}],
                    "cfg": ["FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step": 0.1}],
                    "sampler_name": [["euler"]],
                    "scheduler": [["normal"]],
                    "denoise": ["FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}],
                }
            },
            "output": ["LATENT"],
        },
        "VAEDecode": {"input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}}, "output": ["IMAGE"]},
        "SaveImage": {"input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}}, "output": []},
    }
    return graph, object_info


def test_a1111_hash_prefix_does_not_capture_seed_and_maps_lora_hashes():
    """P0 #3a: A1111 metadata text with Seed + Lora hashes + Civitai AIR URNs must never grab Seed as hash_prefix."""
    a1111_text = (
        "1girl, solo, masterpiece\n"
        "Negative prompt: blurry\n"
        "Steps: 28, Sampler: Euler a, Schedule type: Automatic, CFG scale: 5, "
        "Seed: 473078016707939, Size: 832x1216, Model hash: ab12cd34ef, Model: demo_base_fp8, "
        'Lora hashes: "ye_jj: 1122aabbcc, detailer_v2: 9988ffeedd", '
        "Civitai resources: "
        "demo_base_fp8: urn:air:sdxl:checkpoint:civitai:1001@2001, "
        "ye_jj: urn:air:sdxl:lora:civitai:3001@4001, "
        "detailer_v2: urn:air:sdxl:lora:civitai:3002@4002, "
        "unhashed_style: urn:air:sdxl:lora:civitai:3003@4003"
    )
    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "demo_base_fp8.safetensors"}},
        "171": {"class_type": "ShowText|pysssss", "inputs": {"text": a1111_text}},
    }
    inspected = deps.inspect_workflow(graph, [])
    hints = {h["label"]: h for h in inspected["civitai_air_hints"]}

    assert all(h.get("hash_prefix") != "473078016707939" for h in inspected["civitai_air_hints"])
    assert hints["demo_base_fp8"]["hash_prefix"] == "ab12cd34ef"
    assert hints["ye_jj"]["hash_prefix"] == "1122aabbcc"
    assert hints["detailer_v2"]["hash_prefix"] == "9988ffeedd"
    assert "hash_prefix" not in hints["unhashed_style"]


def test_models_inspect_effective_status_and_optional_lora_collapse(monkeypatch, tmp_path, capsys):
    """P0 #1 & #3b: exact_filename sets effective_status='ready_by_filename'; optional LoRAs collapse by default."""
    _store, repo, _auth = _setup_app(monkeypatch, tmp_path)
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "demo_base_fp8.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 4_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "huggingface",
        },
    )
    # Create a ready LoRA that would fuzzy-match inactive LoRAs if not collapsed.
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "painterly_style_v2.safetensors",
            "model_type": "loras",
            "state": "ready",
            "sha256": "c" * 64,
            "size": 100_000_000,
            "drive_file_id": "1CcCcCcCcCcCcCcCcCcCcCcCcCcCcCcCc",
            "source": "civitai",
        },
    )

    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "demo_base_fp8.safetensors"}},
        "2": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "lora_1": {"on": True, "lora": "active_missing_lora.safetensors", "strength": 0.8},
                **{
                    f"lora_{i}": {"on": False, "lora": f"painterly_style_inactive_{i}.safetensors", "strength": 0.5}
                    for i in range(2, 12)
                },
            },
        },
    }
    wf_file = tmp_path / "power_lora_wf.json"
    wf_file.write_text(json.dumps(graph), encoding="utf-8")

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "p0p2-admin-tok", client=http_client)

        def run_cli(*argv: str):
            code = cli_main(list(argv), client=studio)
            cap = capsys.readouterr()
            return code, json.loads(cap.out), cap.err

        # Default compact mode collapses the 10 inactive LoRAs.
        code, compact_out, _ = run_cli("models", "inspect", str(wf_file))
        assert code == 0
        assert "dependencies" not in compact_out
        dedupe = compact_out["dedupe_report"]
        assert dedupe["optional_collapsed_count"] == 10
        assert len(dedupe["ready_exact"]) == 1
        assert dedupe["ready_exact"][0]["effective_status"] == "ready_by_filename"
        assert len(dedupe["missing_no_source"]) == 1
        assert dedupe["missing_no_source"][0]["reference"] == "active_missing_lora.safetensors"
        assert dedupe["suspected_duplicates"] == []

        # --include-optional expands all 10 inactive LoRAs.
        code, opt_out, _ = run_cli("models", "inspect", str(wf_file), "--include-optional")
        assert code == 0
        assert "optional_collapsed_count" not in opt_out["dedupe_report"]
        assert len(opt_out["dedupe_report"]["missing_no_source"]) == 11
        assert len(opt_out["dedupe_report"]["suspected_duplicates"]) == 10

        # --full returns full raw dependencies array.
        code, full_out, _ = run_cli("models", "inspect", str(wf_file), "--full")
        assert code == 0
        assert len(full_out["dependencies"]) == 12
        ckpt_dep = next(d for d in full_out["dependencies"] if d["reference"] == "demo_base_fp8.safetensors")
        assert ckpt_dep["status"] == "needs_confirmation"
        assert ckpt_dep["effective_status"] == "ready_by_filename"


def test_workflow_upsert_syncs_dependency_scan_and_compact_by_default(monkeypatch, tmp_path, capsys):
    """P0 #1 & #3b: workflow upsert/review/publish return compact summaries by default and sync matched statuses."""
    _store, repo, _auth = _setup_app(monkeypatch, tmp_path)
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "demo_base_fp8.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 4_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "huggingface",
        },
    )
    graph, info = _sample_graph_and_info()
    graph_file = tmp_path / "wf.json"
    info_file = tmp_path / "info.json"
    draft_file = tmp_path / "draft.json"
    graph_file.write_text(json.dumps(graph), encoding="utf-8")
    info_file.write_text(json.dumps(info), encoding="utf-8")

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "p0p2-admin-tok", client=http_client)

        def run_cli(*argv: str):
            code = cli_main(list(argv), client=studio)
            cap = capsys.readouterr()
            return code, json.loads(cap.out), cap.err

        code, sc_out, _ = run_cli(
            "workflow", "scaffold", str(graph_file),
            "--object-info", str(info_file),
            "--key", "compact-wf",
            "--model-id", "compact-model",
            "-o", str(draft_file),
        )
        assert code == 0 and sc_out["report"]["ready_for_review"] is True

        # Default upsert returns compact payload (no object_info / api_graph / editable_graph) and synced dependency_summary.
        code, up_compact, _ = run_cli("workflow", "upsert", str(draft_file))
        assert code == 0, up_compact
        assert up_compact["action"] == "imported"
        assert "object_info" not in up_compact["workflow"]
        assert "api_graph" not in up_compact["workflow"]
        assert "object_info" not in up_compact["validation"]
        assert up_compact["workflow"]["dependency_summary"]["matched"] == 1
        assert up_compact["workflow"]["dependency_summary"]["unresolved"] == 0

        # Full upsert / workflow get shows synced model_dependency_scan status == 'matched' (NOT stale 'unresolved').
        wf_id = up_compact["workflow"]["id"]
        code, wf_full, _ = run_cli("workflow", "get", wf_id)
        assert code == 0
        assert wf_full["model_dependency_scan"][0]["status"] == "matched"

        # workflow get --summary returns compact view.
        code, wf_sum, _ = run_cli("workflow", "get", wf_id, "--summary")
        assert code == 0 and "object_info" not in wf_sum

        # workflow upsert --full includes object_info and api_graph.
        code, up_full, _ = run_cli("workflow", "upsert", str(draft_file), "--full")
        assert code == 0 and "object_info" in up_full["workflow"] and "object_info" in up_full["validation"]
        assert up_full["workflow"]["model_dependency_scan"][0]["status"] == "matched"

        # workflow validate default compact vs --full.
        code, val_compact, _ = run_cli("workflow", "validate", wf_id)
        assert code == 0 and val_compact["state"] == "validated" and "object_info" not in val_compact
        code, val_full, _ = run_cli("workflow", "validate", wf_id, "--full")
        assert code == 0 and "object_info" in val_full

        # workflow review default compact vs --full.
        model_row = next(m for m in repo.list("models", "owner") if m.get("model_id") == "compact-model")
        repo.update(
            "models",
            model_row["id"],
            {"source": "https://huggingface.co/example/demo", "revision": "a" * 40, "license": "apache-2.0"},
            "owner",
        )
        code, rev_compact, _ = run_cli("workflow", "review", wf_id)
        assert code == 0, rev_compact
        assert rev_compact["workflow_review"]["review_approved"] is True
        assert "object_info" not in rev_compact["workflow_review"]
        assert "api_graph" not in rev_compact["workflow_review"]


def test_smoke_progress_hides_last_err_when_running_and_quiet_json_out_exit_codes(monkeypatch, tmp_path, capsys):
    """P0 #4 & P1: last_err hidden once running; --quiet suppresses stderr; --json-out writes pure JSON; failed --wait exits 1."""
    monkeypatch.setattr("time.sleep", lambda _s: None)
    job_polls = [
        {
            "id": "job-smoke-42",
            "state": "allocating",
            "stage": "gpu_alloc",
            "allocation_retry": {
                "active": True,
                "attempt": 13,
                "retries_used": 12,
                "last_error_code": "colab_upstream_unavailable",
            },
            "events": [{"msg": "e1"}],
            "logs": [{"msg": "e1"}],
            "timing_details": {"alloc": {"seconds": 12}},
            "timings": {"alloc": 12},
            "attempts": [{"id": "ex-1", "attempt": 1}],
        },
        {
            "id": "job-smoke-42",
            "state": "running",
            "stage": "restore_env",
            "allocation_retry": {
                "active": False,
                "attempt": 13,
                "retries_used": 12,
                "last_error_code": "colab_upstream_unavailable",
            },
            "events": [{"msg": "e1"}, {"msg": "e2"}],
            "logs": [{"msg": "e1"}, {"msg": "e2"}],
            "timing_details": {"alloc": {"seconds": 12}},
            "timings": {"alloc": 12},
            "attempts": [{"id": "ex-1", "attempt": 1}],
        },
        {
            "id": "job-smoke-42",
            "state": "completed",
            "stage": "done",
            "lease_id": "lease-1",
            "allocation_retry": {
                "active": False,
                "attempt": 13,
                "retries_used": 12,
                "last_error_code": "colab_upstream_unavailable",
            },
            "events": [{"msg": "e1"}, {"msg": "e2"}, {"msg": "e3"}],
            "logs": [{"msg": "e1"}, {"msg": "e2"}, {"msg": "e3"}],
            "timing_details": {"alloc": {"seconds": 12}, "sampling": {"seconds": 25}},
            "timings": {"alloc": 12, "sampling": 25},
            "attempts": [{"id": "ex-1", "attempt": 1}],
        },
    ]
    poll_idx = {"n": 0}
    fail_mode = {"on": False}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/gpu/workflows":
            return httpx.Response(200, json={"data": [{"id": "wf-1", "workflow_key": "wf-1", "state": "validated"}], "error": None})
        if path == "/api/gpu/projects":
            return httpx.Response(200, json={"data": [{"id": "proj-1", "title": "P"}], "error": None})
        if path == "/api/gpu/workflows/wf-1/real-smoke":
            return httpx.Response(200, json={"data": {"id": "job-smoke-42", "state": "queued"}, "error": None})
        if path == "/api/gpu/jobs/job-smoke-42":
            if fail_mode["on"]:
                return httpx.Response(
                    200,
                    json={"data": {"id": "job-smoke-42", "state": "failed", "error_code": "OOM", "events": [{"msg": "boom"}], "logs": [{"msg": "boom"}]}, "error": None},
                )
            idx = min(poll_idx["n"], len(job_polls) - 1)
            poll_idx["n"] += 1
            return httpx.Response(200, json={"data": job_polls[idx], "error": None})
        if path == "/api/gpu/leases":
            return httpx.Response(200, json={"data": [{"id": "lease-1", "state": "deleted"}], "error": None})
        return httpx.Response(404)

    http_client = httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(handler))
    try:
        studio = StudioClient("http://studio.local", "tok", client=http_client)
        orig_wait = studio.wait_job
        studio.wait_job = lambda jid, **kw: orig_wait(jid, **{**kw, "poll_interval": 0.0})

        json_out_file = tmp_path / "out" / "smoke.json"
        code = cli_main(["--json-out", str(json_out_file), "workflow", "smoke", "wf-1", "--wait"], client=studio)
        cap = capsys.readouterr()
        assert code == 0
        payload = json.loads(cap.out)
        assert json.loads(json_out_file.read_text(encoding="utf-8")) == payload

        # Compact job omits duplicated events/logs/timing_details and preserves timings + event_count.
        assert "events" not in payload["job"]
        assert "logs" not in payload["job"]
        assert "timing_details" not in payload["job"]
        assert payload["job"]["event_count"] == 3
        assert payload["job"]["attempt_count"] == 1
        assert payload["job"]["timings"] == {"alloc": 12, "sampling": 25}

        # Progress stderr: allocating line has last_err, running & completed lines DO NOT have last_err!
        err_lines = [line for line in cap.err.splitlines() if line.strip()]
        alloc_lines = [line for line in err_lines if "state=allocating" in line]
        running_lines = [line for line in err_lines if "state=running" in line]
        completed_lines = [line for line in err_lines if "state=completed" in line]
        assert alloc_lines and "last_err=colab_upstream_unavailable" in alloc_lines[0]
        assert running_lines and "last_err=" not in running_lines[0]
        assert completed_lines and "last_err=" not in completed_lines[0]

        # Global --quiet suppresses all stderr progress output.
        poll_idx["n"] = 0
        code = cli_main(["--quiet", "workflow", "smoke", "wf-1", "--wait"], client=studio)
        cap_q = capsys.readouterr()
        assert code == 0 and cap_q.err == ""

        # Failed --wait returns exit code 1.
        fail_mode["on"] = True
        code = cli_main(["jobs", "status", "job-smoke-42", "--wait"], client=studio)
        cap_fail = capsys.readouterr()
        assert code == 1
        fail_json = json.loads(cap_fail.out)
        assert fail_json["job"]["state"] == "failed"

        # WAIT_TIMEOUT returns friendly timed_out + resume_command JSON without raw events bloat.
        def raise_timeout(*a, **kw):
            raise StudioClientError(
                "等待任务 job-smoke-42 超时",
                code="WAIT_TIMEOUT",
                detail={"id": "job-smoke-42", "state": "running", "stage": "sampling", "events": [{"m": 1}], "logs": [{"m": 1}]},
                retryable=True,
            )

        monkeypatch.setattr(studio, "wait_job", raise_timeout)
        code = cli_main(["jobs", "status", "job-smoke-42", "--wait", "--out", "/tmp/o"], client=studio)
        cap_to = capsys.readouterr()
        assert code == 1
        to_json = json.loads(cap_to.out)
        assert to_json["timed_out"] is True
        assert to_json["still_running"] is True
        assert to_json["resume_command"] == "ccs jobs status job-smoke-42 --wait --out /tmp/o"
        assert "events" not in to_json["job"]
    finally:
        http_client.close()


def test_creation_api_export_negative_prefix_keep_base_nl_position_and_compact_check(monkeypatch, tmp_path, capsys):
    """P0 #1 & P1 #5: creation-api export template options + compact status/check collapsing differences."""
    _store, repo, auth = _setup_app(monkeypatch, tmp_path)
    graph, info = _sample_graph_and_info()
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "demo_base_fp8.safetensors",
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
            json={"api_graph": graph, "object_info": info, "workflow_key": "export-opts", "model_id": "export-opts-m"},
        ).json()["data"]
        wf_row = client.post("/api/gpu/workflows/import", headers=auth, json=sc["draft"]).json()["data"]
        model_row = next(m for m in repo.list("models", "owner") if m.get("model_id") == "export-opts-m")
        repo.update("models", model_row["id"], {"enabled": True, "review_approved": True, "license_accepted": True}, "owner")
        repo.update(
            "workflows",
            wf_row["id"],
            {"state": "published", "active": True, "review_approved": True, "smoke_test_kind": "real"},
            "owner",
        )

        # Create a second published workflow so creation-api check produces unmatched differences.
        graph2 = json.loads(json.dumps(graph))
        graph2["7"]["inputs"]["filename_prefix"] = "other_wf"
        sc2 = client.post(
            "/api/gpu/workflows/scaffold",
            headers=auth,
            json={"api_graph": graph2, "object_info": info, "workflow_key": "export-other", "model_id": "export-opts-m"},
        ).json()["data"]
        wf2 = client.post("/api/gpu/workflows/import", headers=auth, json=sc2["draft"]).json()["data"]
        repo.update(
            "workflows",
            wf2["id"],
            {"state": "published", "active": True, "review_approved": True, "smoke_test_kind": "real"},
            "owner",
        )

        studio = StudioClient("http://testserver", "p0p2-admin-tok", client=client)

        def run_cli(*argv: str):
            code = cli_main(list(argv), client=studio)
            cap = capsys.readouterr()
            return code, json.loads(cap.out), cap.err

        # 1. --prompt-nl-position after + --keep-negative-base
        tpl1 = tmp_path / "tpl1.json"
        code, exp1, _ = run_cli(
            "creation-api", "export", wf_row["id"],
            "--prompt-prefix", "@ye_jj,",
            "--prompt-nl-position", "after",
            "--keep-negative-base",
            "-o", str(tpl1),
        )
        assert code == 0, exp1
        t1 = json.loads(tpl1.read_text(encoding="utf-8"))
        assert t1["2"]["inputs"]["text"] == "@ye_jj, %prompt%\n%nl%"
        assert t1["3"]["inputs"]["text"] == "blurry, lowres, %negative_prompt%"
        # Built-in check collapses differences when matched!
        assert exp1["check"]["status"] == "matched"
        assert exp1["check"]["differences_collapsed"] is True
        assert exp1["check"]["unmatched_workflow_count"] >= 1
        assert "differences" not in exp1["check"]

        # 2. --negative-prefix + --prompt-nl-position none
        tpl2 = tmp_path / "tpl2.json"
        code, exp2, _ = run_cli(
            "creation-api", "export", wf_row["id"],
            "--prompt-prefix", "best quality",
            "--prompt-nl-position", "none",
            "--negative-prefix", "worst quality, watermark",
            "-o", str(tpl2),
        )
        assert code == 0, exp2
        t2 = json.loads(tpl2.read_text(encoding="utf-8"))
        assert t2["2"]["inputs"]["text"] == "best quality, %prompt%"
        assert t2["3"]["inputs"]["text"] == "worst quality, watermark, %negative_prompt%"

        # 3. creation-api check compact vs --full
        code, chk_compact, _ = run_cli("creation-api", "check", str(tpl1))
        assert code == 0 and chk_compact["status"] == "matched"
        assert chk_compact["differences_collapsed"] is True
        assert "differences" not in chk_compact

        code, chk_full, _ = run_cli("creation-api", "check", str(tpl1), "--full")
        assert code == 0 and isinstance(chk_full["differences"], list) and len(chk_full["differences"]) >= 1

        # 4. creation-api status compact counts
        code, cstat, _ = run_cli("creation-api", "status")
        assert code == 0
        assert cstat["workflow_count"] >= 2
        assert "warmup_total_count" in cstat
        assert "pool_instance_total_count" in cstat


def test_compatibility_lint_and_workflow_fingerprints_cli_and_mcp(monkeypatch, tmp_path, capsys):
    """P2 #6: compatibility_warnings lint across inspect/check/scaffold + workflow fingerprint dedupe."""
    community_graph = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoader", "inputs": {"lora_name": "style_a.safetensors", "strength_model": 0.7, "strength_clip": 0.7}},
        "3": {"class_type": "String Literal", "inputs": {"string": "hello"}},
        "4": {"class_type": "ResolutionMasterSimplify", "inputs": {}},
        "5": {"class_type": "PromptSelector", "inputs": {}},
        "6": {"class_type": "PathchSageAttentionKJ", "inputs": {}},
        "7": {"class_type": "GetRatingNode", "inputs": {}},
        "8": {"class_type": "Image Saver", "inputs": {"filename": "out"}},
        "9": {
            "class_type": "KSampler",
            "inputs": {"sampler_name": "res_multistep", "scheduler": "simple", "seed": 1, "steps": 8, "cfg": 1.0, "denoise": 1.0},
        },
    }

    # 1. Direct linter check
    lint_warns = lint_workflow_compatibility(community_graph)
    warn_classes = {w["class_type"] for w in lint_warns}
    assert warn_classes == {
        "String Literal",
        "ResolutionMasterSimplify",
        "PromptSelector",
        "PathchSageAttentionKJ",
        "GetRatingNode",
        "Image Saver",
    }
    img_saver_warn = next(w for w in lint_warns if w["class_type"] == "Image Saver")
    assert img_saver_warn["missing_input"] == "label"

    # 2. Backend vs client-side fingerprint parity
    fp_backend = extract_workflow_fingerprint(community_graph)
    fp_local = extract_workflow_fingerprint_local(community_graph)
    assert fp_backend == fp_local
    assert fp_backend["diffusion_models"] == ["z_image_turbo_bf16.safetensors"]
    assert fp_backend["active_loras"] == [{"name": "style_a.safetensors", "strength_model": 0.7, "strength_clip": 0.7}]
    assert fp_backend["samplers"] == ["res_multistep/simple"]
    assert len(fp_backend["digest"]) == 16

    # 3. inspect_workflow surfaces compatibility_warnings
    inspected = deps.inspect_workflow(community_graph, [])
    assert len(inspected["compatibility_warnings"]) == 6

    # 4. CLI native workflows fingerprint --compare (both server-provided & userdata fallback)
    local_wf_file = tmp_path / "candidate.json"
    local_wf_file.write_text(json.dumps(community_graph), encoding="utf-8")

    similar_graph = json.loads(json.dumps(community_graph))
    similar_graph["2"]["inputs"]["lora_name"] = "style_b.safetensors"

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/gpu/native/workflows" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "active": [
                            {"source": "comfy", "path": "exact_dup.json", "node_count": 9, "fingerprint": fp_backend},
                            {"source": "comfy", "path": "same_base.json", "node_count": 9, "fingerprint": extract_workflow_fingerprint(similar_graph)},
                        ],
                        "studio_db": [],
                    },
                    "error": None,
                },
            )
        if path == "/comfy/native/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": [[1, "p-1", community_graph]]})
        if path == "/comfy/native/history":
            return httpx.Response(200, json={"p-1": {"prompt": [1, "p-1", community_graph], "status": {"status_str": "success"}, "outputs": {}}})
        return httpx.Response(404)

    http_client = httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(handler))
    try:
        studio = StudioClient("http://studio.local", "tok", client=http_client)

        def run_cli(*argv: str):
            code = cli_main(list(argv), client=studio)
            cap = capsys.readouterr()
            return code, json.loads(cap.out), cap.err

        code, fp_out, _ = run_cli("native", "workflows", "fingerprint", "--compare", str(local_wf_file))
        assert code == 0
        assert fp_out["count"] == 2
        assert [m["path"] for m in fp_out["compare"]["exact_matches"]] == ["exact_dup.json"]
        assert [m["path"] for m in fp_out["compare"]["similar_matches"]] == ["same_base.json"]
        assert fp_out["compare"]["similar_matches"][0]["shared_base_models"] == ["z_image_turbo_bf16.safetensors"]

        # native queue & history omit raw prompt graphs by default, include with --full
        code, q_compact, _ = run_cli("native", "queue")
        assert code == 0 and "raw" not in q_compact and q_compact["pending_prompt_ids"] == ["p-1"]
        code, q_full, _ = run_cli("native", "queue", "--full")
        assert code == 0 and "raw" in q_full

        code, h_compact, _ = run_cli("native", "history")
        assert code == 0 and "prompt" not in h_compact["p-1"]
        code, h_full, _ = run_cli("native", "history", "--full")
        assert code == 0 and "prompt" in h_full["p-1"]
    finally:
        http_client.close()


def test_fingerprint_parity_zero_strength_loras_and_wrappers():
    """Client and server workflow fingerprints must agree on zero-strength LoRAs and wrapper formats."""
    graph_with_zero_loras = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base_sdxl.safetensors"}},
        "2": {
            "class_type": "LoraLoader",
            "inputs": {"lora_name": "disabled_zero.safetensors", "strength_model": 0, "strength_clip": 0.0},
        },
        "3": {
            "class_type": "LoraLoader",
            "inputs": {"lora_name": "active_one.safetensors", "strength_model": 0.8, "strength_clip": 0.0},
        },
        "4": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "lora_1": {"on": True, "lora": "power_zero.safetensors", "strength": 0, "strengthTwo": 0},
                "lora_2": {"on": True, "lora": "power_on.safetensors", "strength": 0.6},
            },
        },
        "5": {
            "class_type": "CR LoRA Stack",
            "inputs": {
                "switch_1": "On",
                "lora_name_1": "cr_zero.safetensors",
                "model_weight_1": 0,
                "clip_weight_1": 0,
                "switch_2": "On",
                "lora_name_2": "cr_active.safetensors",
                "model_weight_2": 0.5,
                "clip_weight_2": 0.5,
            },
        },
        "6": {
            "class_type": "Lora Loader (LoraManager)",
            "inputs": {
                "text": "<lora:ignored_when_structured:1.0>",
                "loras": [
                    {"name": "lm_zero.safetensors", "active": True, "strength": 0, "clipStrength": 0},
                    {"name": "lm_active.safetensors", "active": True, "strength": 0.7, "clipStrength": 0.7},
                ],
            },
        },
    }

    fp_server = extract_workflow_fingerprint(graph_with_zero_loras)
    fp_client = extract_workflow_fingerprint_local(graph_with_zero_loras)
    assert fp_client["digest"] == fp_server["digest"] and len(fp_client["digest"]) == 16
    assert [x["name"] for x in fp_client["active_loras"]] == [x["name"] for x in fp_server["active_loras"]]
    assert [x["name"] for x in fp_client["active_loras"]] == [
        "active_one.safetensors",
        "cr_active.safetensors",
        "lm_active.safetensors",
        "power_on.safetensors",
    ]
    assert fp_client["inactive_lora_count"] == fp_server["inactive_lora_count"] == 4

    # Wrapper formats: image_extraction (prompt / workflow) and editable_graph
    visual_graph = {
        "nodes": [
            {"id": 1, "type": "CheckpointLoaderSimple", "mode": 0, "widgets_values": ["base_sdxl.safetensors"]},
            {"id": 2, "type": "LoraLoader", "mode": 0, "widgets_values": ["zero_visual.safetensors", 0, 0]},
            {"id": 3, "type": "LoraLoader", "mode": 0, "widgets_values": ["real_visual.safetensors", 0.75, 0.5]},
        ]
    }
    for wrapped in (
        {"image_extraction": {"prompt": graph_with_zero_loras}},
        {"image_extraction": {"workflow": visual_graph}},
        {"editable_graph": visual_graph},
    ):
        s_fp = extract_workflow_fingerprint(wrapped)
        c_fp = extract_workflow_fingerprint_local(wrapped)
        assert c_fp["digest"] != ""
        assert c_fp["digest"] == s_fp["digest"]
        assert c_fp["checkpoints"] == s_fp["checkpoints"]
        assert [x["name"] for x in c_fp["active_loras"]] == [x["name"] for x in s_fp["active_loras"]]
        assert c_fp["inactive_lora_count"] == s_fp["inactive_lora_count"]


def test_fingerprint_parity_subgraphs_unused_and_bypassed():
    """Client fingerprint must expand only referenced visual subgraphs and inherit bypass mode."""
    visual_with_subgraphs = {
        "nodes": [
            {"id": 1, "type": "CheckpointLoaderSimple", "mode": 0, "widgets_values": ["base_main.safetensors"]},
            {"id": 2, "type": "sg-bypassed", "mode": 4},
            {"id": 3, "type": "sg-active", "mode": 0},
        ],
        "definitions": {
            "subgraphs": [
                {
                    "id": "sg-unused",
                    "nodes": [
                        {"id": 10, "type": "LoraLoader", "mode": 0, "widgets_values": ["unused_sg_lora.safetensors", 1.0, 1.0]},
                    ],
                },
                {
                    "id": "sg-bypassed",
                    "nodes": [
                        {"id": 20, "type": "CheckpointLoaderSimple", "mode": 0, "widgets_values": ["bypassed_ckpt.safetensors"]},
                        {"id": 21, "type": "LoraLoader", "mode": 0, "widgets_values": ["bypassed_sg_lora.safetensors", 0.8, 0.8]},
                    ],
                },
                {
                    "id": "sg-active",
                    "nodes": [
                        {"id": 30, "type": "LoraLoader", "mode": 0, "widgets_values": ["active_sg_lora.safetensors", 0.7, 0.7]},
                        {"id": 31, "type": "LoraLoader", "mode": 2, "widgets_values": ["muted_inner_lora.safetensors", 0.9, 0.9]},
                        {"id": 32, "type": "sg-nested", "mode": 0},
                    ],
                },
                {
                    "id": "sg-nested",
                    "nodes": [
                        {"id": 40, "type": "LoraLoader", "mode": 0, "widgets_values": ["nested_sg_lora.safetensors", 0.5, 0.5]},
                    ],
                },
            ]
        },
    }

    s_fp = extract_workflow_fingerprint(visual_with_subgraphs)
    c_fp = extract_workflow_fingerprint_local(visual_with_subgraphs)
    assert c_fp == s_fp
    assert c_fp["checkpoints"] == ["base_main.safetensors"]
    assert [x["name"] for x in c_fp["active_loras"]] == [
        "active_sg_lora.safetensors",
        "nested_sg_lora.safetensors",
    ]
    assert c_fp["inactive_lora_count"] == 2
    assert len(c_fp["digest"]) == 16


def test_cli_native_api_template_compact_gallery_and_reverse(monkeypatch, tmp_path, capsys):
    """P0/P1 bonus: native-api template -o omits template body, gen gallery compacts & limits, reverse CLI works."""
    _store, _repo, _auth = _setup_app(monkeypatch, tmp_path)
    img_buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 120, 200)).save(img_buf, format="PNG")
    img_file = tmp_path / "sample.png"
    img_file.write_bytes(img_buf.getvalue())

    graph, _ = _sample_graph_and_info()
    wf_file = tmp_path / "wf.json"
    wf_file.write_text(json.dumps(graph), encoding="utf-8")
    tpl_out = tmp_path / "native_tpl.json"

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "p0p2-admin-tok", client=http_client)

        def run_cli(*argv: str):
            code = cli_main(list(argv), client=studio)
            cap = capsys.readouterr()
            return code, json.loads(cap.out), cap.err

        # native-api template -o omits template body by default, includes with --full
        code, nt_compact, _ = run_cli("native-api", "template", str(wf_file), "-o", str(tpl_out), "--no-live-check")
        assert code == 0 and tpl_out.is_file()
        assert "template" not in nt_compact
        assert "model_inspection" not in nt_compact
        assert "saved_to" in nt_compact

        code, nt_full, _ = run_cli("native-api", "template", str(wf_file), "-o", str(tpl_out), "--no-live-check", "--full")
        assert code == 0 and "template" in nt_full and "model_inspection" in nt_full

        # gen gallery compact + limit
        code, gal, _ = run_cli("gen", "gallery", "--limit", "5")
        assert code == 0 and "total" in gal and "returned" in gal and isinstance(gal["items"], list)

        # reverse catalog + run (mock)
        code, rcat, _ = run_cli("reverse", "catalog", "--provider", "mock")
        assert code == 0 and any(m["model_key"] == "wd14-eva02-large-v3" for m in rcat["models"])

        code, rrun, _ = run_cli("reverse", "run", "--file", str(img_file), "--provider", "mock")
        assert code == 0
        assert rrun["job"]["job_kind"] == "image_reverse"
        assert "thumbnail" not in rrun["staged"]


@pytest.mark.asyncio
async def test_mcp_compact_upsert_review_and_fingerprint(monkeypatch, tmp_path):
    """MCP tools share compact summarizers and expose native_workflows_read(action='fingerprint')."""
    _store, repo, _auth = _setup_app(monkeypatch, tmp_path)
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "demo_base_fp8.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 4_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "huggingface",
        },
    )
    graph, info = _sample_graph_and_info()
    wf_file = tmp_path / "wf.json"
    wf_file.write_text(json.dumps(graph), encoding="utf-8")
    draft_file = tmp_path / "draft.json"

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "p0p2-admin-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")

        def _parse(res: Any) -> dict[str, Any]:
            assert isinstance(res, CallToolResult)
            assert not res.isError
            assert isinstance(res.content[0], TextContent)
            return res.structuredContent if isinstance(res.structuredContent, dict) else json.loads(res.content[0].text)

        studio.register_model(
            {
                "model_id": "mcp-compact-m",
                "display_name": "MCP Compact",
                "source": "https://huggingface.co/example/demo",
                "revision": "a" * 40,
                "license": "apache-2.0",
                "resource_profile": {"gpu": "L4", "min_vram_gb": 16},
            }
        )
        _parse(
            await mcp.call_tool(
                "workflow_scaffold",
                {
                    "workflow_path": str(wf_file),
                    "object_info": info,
                    "workflow_key": "mcp-compact-wf",
                    "model_id": "mcp-compact-m",
                    "out_path": str(draft_file),
                },
            )
        )
        up = _parse(await mcp.call_tool("workflow_draft_manage", {"action": "upsert", "draft_path": str(draft_file)}))
        assert "object_info" not in up["workflow"]
        assert "object_info" not in up["validation"]
        assert up["workflow"]["dependency_summary"]["matched"] == 1

        rev = _parse(await mcp.call_tool("workflow_review_publish", {"workflow_id": up["workflow"]["id"], "action": "review"}))
        assert "object_info" not in rev["workflow_review"]
        assert rev["workflow_review"]["review_approved"] is True

        # MCP native_workflows_read(action="fingerprint", compare_path=...)
        fp = extract_workflow_fingerprint(graph)
        monkeypatch.setattr(
            studio,
            "native_workflows_list",
            lambda refresh=False: {"active": [{"source": "comfy", "path": "saved.json", "node_count": 7, "fingerprint": fp}]},
        )
        fp_res = _parse(
            await mcp.call_tool(
                "native_workflows_read",
                {"action": "fingerprint", "compare_path": str(wf_file)},
            )
        )
        assert fp_res["compare"]["exact_matches"] == [{"source": "comfy", "path": "saved.json", "digest": fp["digest"]}]
