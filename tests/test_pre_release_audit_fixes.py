"""Regression tests for pre-release audit fixes (v0.4.2..HEAD)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from app import admission
from app.db import Store
from app.gpu import (
    allocation_retry,
    ccu,
    model_sources,
    native_admission,
    native_models,
    workflow_lint,
    workflow_scaffold,
)
from app.gpu import (
    model_dependencies as deps,
)
from app.gpu.repository import Repository
from colab_studio_client import StudioClient, StudioClientError
from colab_studio_client.cli import build_parser
from colab_studio_client.mcp_server import create_mcp_server
from colab_studio_client.service import (
    add_single_model_item,
    get_studio_status,
    resolve_workflow_row,
    summarize_gallery_items,
    summarize_native_api_template,
)

# ── 1. Native local storage cleanup, handoff, prompt_id protection, HF symlinks, alias dirs ──


def _ckpt_graph(name: str) -> dict:
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": name}},
        "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }


def _seed_file(model_dir: Path, rel: str, data: bytes, *, mtime: float = 100.0) -> Path:
    path = model_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (mtime, mtime))
    return path


def _catalog_row(name: str, data: bytes, *, category: str = "checkpoints", drive_id: str | None = "drv-1") -> dict:
    return {
        "model_type": category,
        "category": category,
        "filename": name,
        "relative_path": name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "md5": hashlib.md5(data).hexdigest(),
        "size": len(data),
        "drive_file_id": drive_id,
        "account": "acc-1" if drive_id else None,
        "source": {"kind": "huggingface", "download_url": f"https://huggingface.co/org/repo/resolve/main/{name}"},
    }


@pytest.mark.asyncio
async def test_native_handoff_released_on_prepare_failure_and_409_and_transferred_to_prompt_id(tmp_path, monkeypatch):
    """#3 & #5: failed/409 prepare releases handoff protection; enqueued prompt transfers protection to prompt_id."""
    class FakeNotFound(Exception):
        pass

    def fake_json_response(payload, status=200):
        return SimpleNamespace(status=status, content_type="application/json", body=json.dumps(payload).encode())

    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(web=SimpleNamespace(middleware=lambda fn: fn, json_response=fake_json_response, HTTPNotFound=FakeNotFound)),
    )

    model_dir = tmp_path / "models"
    data_a = b"A" * 64
    data_custom = b"C" * 64
    ckpt_a = _seed_file(model_dir, "checkpoints/a.safetensors", data_a, mtime=100.0)
    custom_file = _seed_file(model_dir, "checkpoints/custom_explicit.safetensors", data_custom, mtime=120.0)
    catalog = [
        _catalog_row("a.safetensors", data_a, drive_id="drv-a"),
        _catalog_row("custom_explicit.safetensors", data_custom, drive_id="drv-c"),
    ]
    (tmp_path / "local-model-config.json").write_text(
        json.dumps({"channel": "secret-chan", "catalog": catalog, "tokens": {}, "drive_auth": {}}),
        encoding="utf-8",
    )

    routes: dict = {}

    class FakeRoutes:
        def post(self, path):
            def dec(fn):
                routes[("POST", path)] = fn
                return fn
            return dec

        def get(self, path):
            def dec(fn):
                routes[("GET", path)] = fn
                return fn
            return dec

    queue_pending: list = []
    server = SimpleNamespace(
        routes=FakeRoutes(),
        app=SimpleNamespace(middlewares=[]),
        prompt_queue=SimpleNamespace(get_current_queue=lambda: ([], list(queue_pending)), set_flag=lambda *a, **k: None),
    )
    folder_paths = SimpleNamespace(
        models_dir=str(model_dir),
        folder_names_and_paths={"checkpoints": ([str(model_dir / "checkpoints")], {".safetensors"})},
        filename_list_cache={},
        add_model_folder_path=lambda *a, **k: None,
        get_output_directory=lambda: str(tmp_path / "output"),
        get_temp_directory=lambda: str(tmp_path / "temp"),
    )

    installed = native_models.install(server, tmp_path, folder_paths, node_types=None)
    middleware = server.app.middlewares[0]

    # Case A: Prepare fails (missing model not in catalog) -> handoff MUST be released immediately.
    bad_graph = {"prompt": {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "a.safetensors"}},
        "2": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "missing_nonexistent.safetensors"}},
    }}

    async def bad_prep_json():
        return {"workflow": bad_graph}

    bad_resp = await routes[("POST", "/studio_native/models/prepare")](
        SimpleNamespace(headers={"X-Studio-Model-Channel": "secret-chan"}, json=bad_prep_json)
    )
    bad_id = json.loads(bad_resp.body)["id"]
    await installed.jobs[bad_id][0]
    await asyncio.sleep(0)
    assert bad_id not in installed._handoff_paths

    # Case B: Prepare succeeds, then /prompt returns 409 (wrong workflow) -> handoff MUST be released.
    ok_graph = {"prompt": _ckpt_graph("a.safetensors")}

    async def ok_prep_json():
        return {"workflow": ok_graph}

    prep_resp = await routes[("POST", "/studio_native/models/prepare")](
        SimpleNamespace(headers={"X-Studio-Model-Channel": "secret-chan"}, json=ok_prep_json)
    )
    prep_id = json.loads(prep_resp.body)["id"]
    await installed.jobs[prep_id][0]
    await asyncio.sleep(0)
    assert prep_id in installed._handoff_paths

    async def wrong_prompt_json():
        return {"prompt": _ckpt_graph("other.safetensors")}

    resp_409 = await middleware(
        SimpleNamespace(
            method="POST",
            path="/prompt",
            headers={"X-Studio-Model-Channel": "secret-chan", "X-Studio-Model-Prepared": prep_id},
            json=wrong_prompt_json,
        ),
        lambda _req: fake_json_response({"prompt_id": "never"}, status=200),
    )
    assert resp_409.status == 409
    assert prep_id not in installed._handoff_paths

    # Case C: Custom unrecognized loader with explicit studio_model_dependencies enqueued via /prompt.
    # Protection MUST transfer to prompt_id while queued, then release once prompt leaves queue.
    custom_graph = {
        "prompt": {"1": {"class_type": "CustomUnrecognizedNode", "inputs": {"model_id": "opaque"}}},
        "studio_model_dependencies": [{"category": "checkpoints", "name": "custom_explicit.safetensors"}],
    }

    async def custom_prompt_json():
        return custom_graph

    async def enqueue_custom(_req):
        queue_pending.append([1, "prompt-custom-1", custom_graph["prompt"], {}, []])
        return fake_json_response({"prompt_id": "prompt-custom-1"}, status=200)

    resp_ok = await middleware(
        SimpleNamespace(
            method="POST",
            path="/prompt",
            headers={"X-Studio-Model-Channel": "secret-chan"},
            json=custom_prompt_json,
        ),
        enqueue_custom,
    )
    assert resp_ok.status == 200
    assert "prompt-custom-1" in installed._prompt_protected_paths

    # While prompt-custom-1 is queued, LRU cleanup must spare custom_explicit.safetensors (while deleting a.safetensors).
    res_while_queued = installed.cleanup_storage({"evict_recoverable_lru": {"all": True}})
    assert custom_file.exists(), "LRU evicted explicit dependency of queued prompt!"
    assert not ckpt_a.exists()
    assert res_while_queued["deleted_models_count"] == 1

    # Once prompt-custom-1 leaves the queue, protection is pruned and custom_explicit can be evicted.
    queue_pending.clear()
    res_after_done = installed.cleanup_storage({"evict_recoverable_lru": {"all": True}})
    assert not custom_file.exists()
    assert "prompt-custom-1" not in installed._prompt_protected_paths
    assert res_after_done["deleted_models_count"] == 1


def test_hf_cache_cleanup_removes_snapshot_symlinks_without_touching_external_targets(tmp_path):
    """#4: HF Hub snapshot symlinks and empty repo directories must be cleaned without affecting targets."""
    outside = tmp_path / "outside_secret.bin"
    outside.write_bytes(b"keep-me")

    hf_dir = tmp_path / "hf_cache"
    blob_dir = hf_dir / "hub" / "models--org--demo" / "blobs"
    snap_dir = hf_dir / "hub" / "models--org--demo" / "snapshots" / "rev123"
    blob_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)
    blob_file = blob_dir / "deadbeef"
    blob_file.write_bytes(b"H" * 128)
    os.symlink("../../blobs/deadbeef", snap_dir / "model.safetensors")
    os.symlink(str(outside), snap_dir / "outside_link.bin")

    local = native_models.LocalModels(
        tmp_path,
        tmp_path / "models",
        {"catalog": [], "tokens": {}, "drive_auth": {}},
        queue_provider=lambda: ([], []),
        hf_cache_dir=hf_dir,
    )
    res = local.cleanup_storage({"clean_hf_cache": True})
    assert res["hf_cache_files_deleted"] == 3
    assert not (hf_dir / "hub" / "models--org--demo").exists()
    assert outside.exists() and outside.read_bytes() == b"keep-me"


def test_alias_dir_collision_overview_and_targeted_cleanup_and_empty_lru_dict(tmp_path):
    """P1 alias exact-path handling + evict_recoverable_lru: {} default target."""
    model_dir = tmp_path / "models"
    verified_data = b"V" * 100
    wild_data = b"W" * 55
    p_canonical = _seed_file(model_dir, "diffusion_models/foo.safetensors", verified_data, mtime=100.0)
    p_alias = _seed_file(model_dir, "unet/foo.safetensors", wild_data, mtime=200.0)

    local = native_models.LocalModels(
        tmp_path,
        model_dir,
        {
            "catalog": [_catalog_row("foo.safetensors", verified_data, category="diffusion_models")],
            "tokens": {},
            "drive_auth": {},
            "local_min_free_gb": 20,
        },
        queue_provider=lambda: ([], []),
    )
    overview = local.storage_overview()
    assert overview["summary"]["recoverable_models_count"] == 1
    assert overview["summary"]["recoverable_models_bytes"] == 100
    assert overview["summary"]["wild_models_count"] == 1
    assert overview["summary"]["wild_models_bytes"] == 55
    assert overview["recoverable_models"][0]["rel_path"] == "diffusion_models/foo.safetensors"
    assert overview["wild_models"][0]["rel_path"] == "unet/foo.safetensors"

    # Deleting the wild alias entry via rel_path must delete unet/foo.safetensors and spare diffusion_models/foo.safetensors.
    res_wild = local.cleanup_storage({
        "models": [{"category": "diffusion_models", "name": "foo.safetensors", "rel_path": "unet/foo.safetensors", "wild": True}],
        "allow_wild": True,
    })
    assert res_wild["deleted_models_count"] == 1
    assert not p_alias.exists()
    assert p_canonical.exists()

    # Empty evict_recoverable_lru dict must be accepted and use default min_free_gb.
    res_empty_lru = local.cleanup_storage({"evict_recoverable_lru": {}})
    assert isinstance(res_empty_lru["deleted_models_count"], int)


# ── 2. GPU retry, admission, Native SSH, CCU anomaly clamping ────────────────


def test_allocation_retry_revalidates_disallowed_specs_and_classifies_spec_disabled(tmp_path):
    """#1: ACCOUNT_SPEC_ALLOCATION_DISABLED is spec_ineligible and revalidate_before_allocation rotates off newly disallowed spec."""
    assert allocation_retry.classify_allocation_error("ACCOUNT_SPEC_ALLOCATION_DISABLED") == "spec_ineligible"

    store = Store(f"sqlite:///{tmp_path / 'retry.db'}")
    repo = Repository(store)
    owner = "owner"
    t4 = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
    l4 = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
    try:
        repo.create(
            "accounts",
            owner,
            {"account_id": "acc-a", "alias": "A", "enabled": True, "allow_allocation": True, "provider": "colab", "disallowed_allocations": ["L4"]},
            record_id="acc-a",
        )
        allocation_retry.save_allocation_retry_settings(
            store, owner, {"enabled": True, "gpu_pool": [t4, l4], "retry_interval_seconds": 10, "max_retries": 5}
        )
        job = repo.create(
            "jobs",
            owner,
            {
                "id": "job-r1",
                "project_id": "proj-1",
                "provider": "colab",
                "state": "waiting_for_capacity",
                "auto_select_account": True,
                "requested_spec": {"key": l4},
                "retry_target_account_id": "acc-a",
                "snapshot": {"manifest": {"compute_spec": t4}},
                "allocation_retry": {
                    "active": True,
                    "phase": "waiting",
                    "attempt": 1,
                    "retries_used": 1,
                    "max_retries": 5,
                    "candidate_specs": [t4, l4],
                    "account_order": ["acc-a"],
                    "excluded_accounts": {},
                    "ineligible_pairs": [],
                    "next_account_id": "acc-a",
                    "next_spec": l4,
                },
            },
            record_id="job-r1",
        )
        updated, err_code, _ = allocation_retry.revalidate_before_allocation(
            repo, job, now=time.time()
        )
        assert err_code is None
        assert updated["requested_spec"]["key"] == t4
        assert updated["retry_target_account_id"] == "acc-a"
    finally:
        store.engine.dispose()


def test_admission_reusable_instance_respects_idle_vs_busy_and_allowed_accounts(tmp_path):
    """#2: normal auto reuse requires idle instance; Creation API allows busy; allowed_account_ids enforced."""
    store = Store(f"sqlite:///{tmp_path / 'adm.db'}")
    repo = Repository(store)
    owner = "owner"
    t4 = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
    try:
        repo.create(
            "instances",
            owner,
            {
                "id": "inst-busy",
                "instance_pool": "creation",
                "provider": "colab",
                "account_id": "acc-a",
                "state": "busy",
                "current_job_id": "j-running",
                "runtime_spec_reported": t4,
            },
            record_id="inst-busy",
        )
        assert admission._has_reusable_creation_instance(
            repo, owner, "colab", "acc-a", t4, None, allow_busy=False
        ) is False
        assert admission._has_reusable_creation_instance(
            repo, owner, "colab", "acc-a", t4, None, allow_busy=True
        ) is True
        assert admission._has_reusable_creation_instance(
            repo, owner, "colab", None, t4, None, allow_busy=True, allowed_account_ids={"acc-other"}
        ) is False
    finally:
        store.engine.dispose()


def test_ccu_anomaly_detection_clamps_idle_gap_to_session_start(tmp_path):
    """P1: idle polling gap followed by 1-minute session and grant expiry must isolate the anomalous drop."""
    store = Store(f"sqlite:///{tmp_path / 'ccu.db'}")
    repo = Repository(store)
    owner = "owner"
    try:
        repo.create(
            "accounts",
            owner,
            {"account_id": "acc-1", "alias": "主号", "enabled": True, "provider": "colab"},
            record_id="acc-1",
        )
        # Idle baseline 8 hours earlier at 100 CU.
        t0 = 100_000.0
        ccu.sample_and_record(
            repo,
            owner,
            "acc-1",
            "tick",
            sampler=lambda *_: {"balance": 100.0, "rate": 0.0, "assignments": 0, "at": t0},
            now=t0,
        )
        # Session opens 8 hours later; 1 minute later a 100 CU grant expires.
        t_open = t0 + 8 * 3600
        a100 = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
        ccu.open_instance_session(
            repo,
            {"id": "job-1", "owner_id": owner, "instance_pool": "creation", "requested_spec": {"key": a100}},
            {"id": "lease-1", "instance_id": "inst-1", "provider": "colab", "account_id": "acc-1", "runtime_spec_reported": a100},
            t_open,
        )
        t_sample = t_open + 60.0
        ccu.sample_and_record(
            repo,
            owner,
            "acc-1",
            "tick",
            sampler=lambda *_: {"balance": 0.0, "rate": 12.0, "assignments": 1, "at": t_sample},
            now=t_sample,
        )
        summary = ccu.usage_summary(repo, owner)
        # Expected normal spend for 1 minute at 12 CU/h is ~0.2 CU, NOT 100 CU!
        assert summary["today_actual_cu"] < 2.0
    finally:
        store.engine.dispose()


def test_native_admission_select_verified_account_reports_drive_or_spec_error_instead_of_cu_unverified(tmp_path):
    """P1: Drive-missing accounts must raise DRIVE_ACCOUNT_NOT_CONNECTED rather than NATIVE_SSH_CU_UNVERIFIED."""
    from app.common import APIError

    store = Store(f"sqlite:///{tmp_path / 'nat_adm.db'}")
    repo = Repository(store)
    owner = "owner"
    t4 = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
    try:
        repo.create(
            "accounts",
            owner,
            {
                "account_id": "acc-no-drive",
                "alias": "无盘号",
                "enabled": True,
                "allow_allocation": True,
                "provider": "colab",
                "colab_auth_state": "healthy",
            },
            record_id="acc-no-drive",
        )
        repo.create(
            "credentials",
            owner,
            {
                "account_id": "acc-no-drive",
                "service": "colab",
                "kind": "colab_cli",
                "status": "connected",
                "access_token": "tok",
                "refresh_token": "ref",
            },
            record_id="cred-colab",
        )
        with pytest.raises(APIError) as exc_info:
            native_admission.select_verified_account(
                repo, {"owner_id": owner, "requested_spec": t4, "project_id": None}
            )
        assert exc_info.value.code == "DRIVE_ACCOUNT_NOT_CONNECTED"
    finally:
        store.engine.dispose()


# ── 3. Model dependencies, AIR hints, source identity conflict, unknown scaffold, Early Access, lint ──


def test_download_and_load_nodes_enter_manual_review_while_download_utility_stays_ignored():
    """#12: DownloadAndLoad* nodes must enter manual_review and prevent false models_ready=True."""
    graph = {
        "1": {"class_type": "DownloadAndLoadFlorence2Model", "inputs": {"model": "microsoft/Florence-2-base"}},
        "2": {"class_type": "DownloadFile", "inputs": {"url": "https://example.com/a.txt"}},
    }
    res = deps.inspect_workflow({"prompt": graph}, [])
    by_node = {d["node_type"]: d for d in res["dependencies"]}
    assert "DownloadAndLoadFlorence2Model" in by_node
    assert by_node["DownloadAndLoadFlorence2Model"]["status"] == "manual_review"
    assert "DownloadFile" not in by_node
    assert res["models_ready"] is False


def test_civitai_air_hints_prevent_cross_slot_and_bypass_bleed_and_support_windows_and_csv():
    """#13: AIR hints must not bleed onto sibling slots or bypassed deps; Windows paths & CSV formats work."""
    # Multi-slot LoRA node where only lora_a has an AIR hint -> lora_b must NOT get lora_a's URL.
    multi_graph = {
        "10": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "lora_1": {"on": True, "lora": r"SDXL\alpha.safetensors", "strength": 0.8},
                "lora_2": {"on": True, "lora": "beta.safetensors", "strength": 0.6},
            },
        },
        "11": {
            "class_type": "Note",
            "inputs": {"note": "alpha, abcd1234, urn:air:sdxl:lora:civitai:111@222"},
        },
    }
    res = deps.inspect_workflow({"prompt": multi_graph}, [])
    by_ref = {d["reference"].replace("\\", "/"): d for d in res["dependencies"]}
    assert by_ref["SDXL/alpha.safetensors"].get("source_hint") == "https://civitai.com/models/111?modelVersionId=222"
    assert by_ref["beta.safetensors"].get("source_hint") is None

    # Bypassed checkpoint must NOT inherit active checkpoint's Tier 3 AIR hint.
    bypass_visual = {
        "nodes": [
            {"id": 1, "type": "CheckpointLoaderSimple", "mode": 0, "widgets_values": ["active.safetensors"]},
            {"id": 2, "type": "CheckpointLoaderSimple", "mode": 4, "widgets_values": ["bypassed.safetensors"]},
            {"id": 3, "type": "Note", "mode": 0, "widgets_values": ["urn:air:sdxl:checkpoint:civitai:333@444"]},
        ],
    }
    res_bp = deps.inspect_workflow({"workflow": bypass_visual}, [])
    by_ref_bp = {d["reference"]: d for d in res_bp["dependencies"]}
    assert by_ref_bp["active.safetensors"].get("source_hint") == "https://civitai.com/models/333?modelVersionId=444"
    assert by_ref_bp["bypassed.safetensors"].get("source_hint") is None


def test_filename_candidate_blocks_explicit_source_identity_conflict_and_unknown_scaffold_no_keyerror():
    """P1: explicit drive_file_id/civitai conflict blocks filename promotion; unknown model_type does not crash scaffold."""
    dep_conflict = {
        "id": "d1",
        "reference": "pony.safetensors",
        "model_type": "checkpoints",
        "status": "needs_confirmation",
        "candidates": ["m1"],
        "weight": {"source": "drive", "drive_file_id": "drv-expected-111"},
    }
    lib = {
        "m1": {
            "id": "m1",
            "state": "ready",
            "model_type": "checkpoints",
            "filename": "pony.safetensors",
            "drive_file_id": "drv-different-999",
            "sha256": "a" * 64,
            "size": 1024,
        }
    }
    model, kind = deps._unique_ready_filename_candidate(dep_conflict, lib)
    assert model is None
    assert kind == "source_identity_mismatch"

    # Heuristic unknown model_type matched to a ready checkpoint must not raise KeyError('unknown').
    graph = {
        "1": {"class_type": "CustomWeightLoader", "inputs": {"file": "hero.safetensors"}},
        "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }
    models = [
        {
            "id": "m-hero",
            "state": "ready",
            "model_type": "checkpoints",
            "filename": "hero.safetensors",
            "relative_path": "hero.safetensors",
            "drive_file_id": "1234567890abcdef",
            "sha256": "b" * 64,
            "size": 4096,
        }
    ]
    scaffold = workflow_scaffold.build_workflow_scaffold(
        api_graph=graph,
        object_info={},
        library_models=models,
        workflow_key="unknown-type-test",
        model_id="m-test",
    )
    wf_manifest = scaffold["draft"]["manifest"] if "draft" in scaffold else scaffold["manifest"]
    assert wf_manifest["dependencies"]["weight_files"][0]["target"] == "checkpoints/hero.safetensors"


def test_civitai_early_access_ignores_ended_public_versions_and_workflow_lint_merges_visual():
    """P1: ended Civitai Early Access is not flagged; workflow_lint merges visual properties & multi-LoRA strengths."""
    assert model_sources._is_early_access_active("Public", "2024-01-01T00:00:00.000Z") is False
    assert model_sources._is_early_access_active("EarlyAccess", "2024-01-01T00:00:00.000Z") is True
    assert model_sources._is_early_access_active(None, "2099-01-01T00:00:00.000Z") is True
    assert model_sources._is_early_access_active(None, "2020-01-01T00:00:00.000Z") is False

    # Multi-LoRA strengths extracted in workflow_lint fingerprint.
    fp = workflow_lint.extract_workflow_fingerprint(
        {
            "1": {
                "class_type": "Power Lora Loader (rgthree)",
                "inputs": {"lora_1": {"on": True, "lora": "style.safetensors", "strength": 0.75, "strengthTwo": 0.5}},
            }
        }
    )
    assert fp["active_loras"] == [{"name": "style.safetensors", "strength_model": 0.75, "strength_clip": 0.5}]


# ── 4. studio-client, CLI, MCP, and gallery query contracts ──────────────────


def test_client_and_service_contracts_strict_version_missing_filename_usage_guard_and_errors():
    """#6, #7, #9, #10 + P1 native string error codes + httpx transport error wrapping."""
    fake_client = SimpleNamespace(
        list_workflows=lambda: [
            {"id": "wf-1", "workflow_key": "demo", "workflow_version": "1.0.0", "state": "published", "active": True}
        ],
        resolve_model_url=lambda url, model_type=None: {
            "files": [
                {"filename": "a.safetensors", "download_url": "https://huggingface.co/o/r/resolve/main/a.safetensors"},
                {"filename": "b.safetensors", "download_url": "https://huggingface.co/o/r/resolve/main/b.safetensors"},
            ]
        },
        health=lambda: {"ok": True},
        settings=lambda: {"real_enabled": True, "storage": {}},
        usage=lambda: {
            "timezone": "Asia/Shanghai",
            "local_date": "2026-12-07",
            "today_actual_cu": 3.5,
            "daily_limit": 20.0,
            "active_runtimes": 1,
            "guard": {"daily_limit_cu": 20.0, "min_balance_cu": 5.0, "soft_tripped": True},
            "accounts": [{"account_id": "acc-1", "alias": "主号", "balance": 12.0, "below_floor": False}],
            "ccu": {"total_balance": 12.0, "snapshots": {"acc-1": {"huge": True}}},
        },
        list_instances=lambda: [],
        native_status=lambda: {"state": "stopped"},
    )

    # #10: missing explicit version must raise WORKFLOW_NOT_FOUND, not fall back to 1.0.0.
    with pytest.raises(StudioClientError) as wf_err:
        resolve_workflow_row(fake_client, "demo", version="2.0.0")
    assert wf_err.value.code == "WORKFLOW_NOT_FOUND"

    # #9: unmatched filename in multi-file resolve must raise CLI_INPUT instead of registering webpage URL.
    with pytest.raises(StudioClientError) as fn_err:
        add_single_model_item(
            fake_client,
            url="https://huggingface.co/o/r",
            model_type="loras",
            filename="typo.safetensors",
        )
    assert fn_err.value.code == "CLI_INPUT"

    # #7: get_studio_status surfaces real backend guard, daily_limit, accounts, and ccu summary.
    status = get_studio_status(fake_client)
    assert status["usage"]["guard"]["soft_tripped"] is True
    assert status["usage"]["daily_limit"] == 20.0
    assert status["usage"]["daily_cap_cu"] == 20.0
    assert status["usage"]["balance_floor_cu"] == 5.0
    assert status["usage"]["accounts"][0]["balance"] == 12.0
    assert "snapshots" not in status["usage"]["ccu"]

    # P1: summarize_native_api_template preserves template_bindings; summarize_gallery_items preserves mime & source_job_id.
    tpl = summarize_native_api_template({"ok": True, "template_bindings": [{"placeholder": "__PROMPT__"}]})
    assert tpl["template_bindings"] == [{"placeholder": "__PROMPT__"}]
    gal = summarize_gallery_items([{"id": "a1", "filename": "out.png", "mime": "image/png", "source_job_id": "j1"}])
    assert gal["items"][0]["mime"] == "image/png"
    assert gal["items"][0]["source_job_id"] == "j1"

    # P1: native proxy string error code & httpx transport error wrapping.
    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/comfy/native/prompt":
            return httpx.Response(503, json={"error": "NATIVE_NOT_READY", "message": "原生未就绪"})
        raise httpx.ConnectTimeout("timed out")

    c = StudioClient("http://testserver", "tok", client=httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(_handler)))
    with pytest.raises(StudioClientError) as native_err:
        c.request_json("POST", "/comfy/native/prompt")
    assert native_err.value.code == "NATIVE_NOT_READY"

    with pytest.raises(StudioClientError) as net_err:
        c.request_json("GET", "/api/health")
    assert net_err.value.code == "HTTP_TRANSPORT_ERROR"
    assert net_err.value.retryable is True

    # #6: wait_job(wait_lease_deleted=True) polls until runtime_deleted=True even without lease_id.
    job_polls = [
        {"id": "j-smoke", "state": "completed", "runtime_deleted": False, "instance_id": "inst-1", "instance_pool": "ephemeral", "instance_state": "releasing"},
        {"id": "j-smoke", "state": "completed", "runtime_deleted": True, "instance_id": "inst-1", "instance_pool": "ephemeral", "instance_state": "deleted"},
    ]
    poll_idx = {"n": 0}

    def _get_job(_jid):
        row = job_polls[min(poll_idx["n"], len(job_polls) - 1)]
        poll_idx["n"] += 1
        return row

    c.get_job = _get_job  # type: ignore[method-assign]
    c.list_leases = lambda: []  # type: ignore[method-assign]
    final_job = c.wait_job("j-smoke", poll_interval=0.01, timeout=2.0, wait_lease_deleted=True)
    assert final_job["runtime_deleted"] is True
    assert poll_idx["n"] >= 2

    # P1: CLI reverse run --lifecycle rejects unsupported "batch".
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["reverse", "run", "--file", "a.png", "--lifecycle", "batch"])


@pytest.mark.asyncio
async def test_mcp_creation_export_preserves_none_dimensions_and_explicit_seed_42(monkeypatch):
    """#11: MCP relay_api_manage(creation_export) must not force 1024x1024 or replace explicit seed=42."""
    captured: list[dict] = []

    import colab_studio_client.mcp_server as mcp_mod

    monkeypatch.setattr(
        mcp_mod,
        "export_creation_api_template",
        lambda _c, wf_id, **kw: (captured.append({"wf_id": wf_id, **kw}) or {"ok": True}),
    )
    fake_client = SimpleNamespace(close=lambda: None)
    mcp = create_mcp_server(client_factory=lambda: fake_client, profile="admin", toolsets="all")

    res = await mcp.call_tool("relay_api_manage", {"action": "creation_export", "workflow_id": "wf-video"})
    assert not res.isError
    assert captured[-1]["width"] is None
    assert captured[-1]["height"] is None
    assert captured[-1]["seed"] == mcp_mod.DEFAULT_LARGE_SEED

    res2 = await mcp.call_tool("relay_api_manage", {"action": "creation_export", "workflow_id": "wf-video", "seed": 42})
    assert not res2.isError
    assert captured[-1]["seed"] == 42


def test_gallery_endpoint_filters_by_query_q(tmp_path, monkeypatch):
    """#8: GET /api/gpu/gallery?q=... must filter gallery items by query string."""
    from app.config import settings as app_settings
    from app.main import app as fastapi_app
    from fastapi.testclient import TestClient

    monkeypatch.setenv("STUDIO_OFFLINE_TEST", "1")
    monkeypatch.setattr(app_settings, "studio_api_token", "gal-test-tok")
    monkeypatch.setattr(app_settings, "data_dir", tmp_path / "data")
    st = Store(f"sqlite:///{tmp_path / 'gal.db'}")
    monkeypatch.setattr(fastapi_app.state, "store", st, raising=False)
    headers = {"Authorization": "Bearer gal-test-tok"}
    try:
        with TestClient(fastapi_app) as client:
            st = fastapi_app.state.store
            repo = Repository(st)
            me = client.get("/api/me", headers=headers).json()
            uid = me["user"]["id"] if isinstance(me.get("user"), dict) else me["id"]
            proj = st.create("projects", uid, {"title": "P1"}, record_id="p1")
            repo.create(
                "jobs",
                uid,
                {"id": "j1", "project_id": proj["id"], "workflow_key": "flux_portrait", "params": {"prompt": "cyberpunk portrait"}, "state": "completed"},
                record_id="j1",
            )
            repo.create(
                "jobs",
                uid,
                {"id": "j2", "project_id": proj["id"], "workflow_key": "sdxl_landscape", "params": {"prompt": "quiet mountain"}, "state": "completed"},
                record_id="j2",
            )
            st.create(
                "assets",
                uid,
                {"filename": "portrait_01.png", "mime": "image/png", "size": 100, "source_job_id": "j1", "project_id": proj["id"]},
                project_id=proj["id"],
                record_id="a1",
            )
            st.create(
                "assets",
                uid,
                {"filename": "mountain_01.png", "mime": "image/png", "size": 100, "source_job_id": "j2", "project_id": proj["id"]},
                project_id=proj["id"],
                record_id="a2",
            )
            all_resp = client.get("/api/gpu/gallery", headers=headers)
            assert all_resp.status_code == 200
            assert len(all_resp.json()["data"]) == 2

            q_resp = client.get("/api/gpu/gallery", params={"q": "portrait"}, headers=headers)
            assert q_resp.status_code == 200
            items = q_resp.json()["data"]
            assert len(items) == 1
            assert items[0]["id"] == "a1"
    finally:
        st.engine.dispose()
