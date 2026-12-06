"""Offline unit tests for lossless original image staging, graph-scoped weights, and upscale/refine builtins."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import uuid

import pytest
from app.common import APIError
from app.db import Store
from app.gpu import builtin, mcp, runtime_worker
from app.gpu.inputs import MAX_ORIGINAL_BYTES, MAX_TOTAL_BYTES, resolve_input_images
from app.gpu.manifest import bind_parameters, resolve_parameters
from app.job_schemas import JobInput
from app.storage import save_asset
from PIL import Image


def _make_png(width: int, height: int, *, noisy: bool = False) -> bytes:
    if noisy:
        raw = os.urandom(width * height * 3)
        img = Image.frombytes("RGB", (width, height), raw)
    else:
        img = Image.new("RGB", (width, height), (64, 128, 192))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_resolve_input_images_preserves_small_original_inline_and_stages_large_original(tmp_path, monkeypatch):
    monkeypatch.setattr("app.storage.settings.data_dir", tmp_path)
    store = Store("sqlite:///:memory:")
    small_png = _make_png(128, 128, noisy=False)
    large_png = _make_png(768, 768, noisy=True)
    assert len(small_png) < MAX_TOTAL_BYTES
    assert len(large_png) > MAX_TOTAL_BYTES

    small_asset = save_asset(store, "owner", "proj-1", small_png, "small.png")
    large_asset = save_asset(store, "owner", "proj-1", large_png, "large.png")

    manifest_preserve = {"parameters": {"image": {"type": "image", "preserve_original": True}}}

    # Small original PNG stays inline with exact original bytes (no JPEG re-encode).
    resolved_small, files_small = resolve_input_images(
        lambda aid: store.get("assets", aid, "owner"),
        "proj-1",
        manifest_preserve,
        {"image": small_asset["id"]},
    )
    assert resolved_small["image"] == "input_image.png"
    assert len(files_small) == 1
    assert files_small[0]["original"] is True
    assert "transport" not in files_small[0]
    assert base64.b64decode(files_small[0]["content_b64"]) == small_png
    assert files_small[0]["sha256"] == hashlib.sha256(small_png).hexdigest()

    # Large original PNG switches to staged chunk transport with no inline base64 blob.
    resolved_large, files_large = resolve_input_images(
        lambda aid: store.get("assets", aid, "owner"),
        "proj-1",
        manifest_preserve,
        {"image": large_asset["id"]},
    )
    assert resolved_large["image"] == "input_image.png"
    assert len(files_large) == 1
    staged = files_large[0]
    assert staged["transport"] == "staged"
    assert staged["asset_id"] == large_asset["id"]
    assert staged["size"] == len(large_png)
    assert staged["sha256"] == hashlib.sha256(large_png).hexdigest()
    assert "content_b64" not in staged

    # Explicit override preserve_original=False compresses to JPEG even when manifest defaults True.
    resolved_comp, files_comp = resolve_input_images(
        lambda aid: store.get("assets", aid, "owner"),
        "proj-1",
        manifest_preserve,
        {"image": small_asset["id"]},
        preserve_original=False,
    )
    assert resolved_comp["image"] == "input_image.jpg"
    assert "transport" not in files_comp[0]
    assert len(base64.b64decode(files_comp[0]["content_b64"])) <= MAX_TOTAL_BYTES

    # Explicit override preserve_original=True enables lossless staging for generic i2i manifests.
    manifest_generic = {"parameters": {"ref_image": {"type": "image"}}}
    resolved_i2i, files_i2i = resolve_input_images(
        lambda aid: store.get("assets", aid, "owner"),
        "proj-1",
        manifest_generic,
        {"ref_image": large_asset["id"]},
        preserve_original=True,
    )
    assert resolved_i2i["ref_image"] == "input_ref_image.png"
    assert files_i2i[0]["transport"] == "staged"


def test_resolve_input_images_rejects_oversized_original(tmp_path, monkeypatch):
    monkeypatch.setattr("app.storage.settings.data_dir", tmp_path)
    monkeypatch.setattr("app.gpu.inputs.MAX_ORIGINAL_BYTES", 1024)
    store = Store("sqlite:///:memory:")
    big_png = _make_png(256, 256, noisy=True)
    asset = save_asset(store, "owner", "proj-1", big_png, "big.png")
    manifest = {"parameters": {"image": {"type": "image", "preserve_original": True}}}
    with pytest.raises(APIError, match="超过 20MB 上限"):
        resolve_input_images(
            lambda aid: store.get("assets", aid, "owner"),
            "proj-1",
            manifest,
            {"image": asset["id"]},
        )
    assert MAX_ORIGINAL_BYTES == 20 * 1024 * 1024


def test_mcp_stage_input_files_chunks_idempotency_and_worker_verification(tmp_path, monkeypatch):
    monkeypatch.setattr("app.storage.settings.data_dir", tmp_path)
    store = Store("sqlite:///:memory:")
    raw = _make_png(640, 640, noisy=True)
    assert len(raw) > 250_000
    asset = save_asset(store, "owner", "proj-1", raw, "photo.png")
    sha = hashlib.sha256(raw).hexdigest()

    execution_id = str(uuid.uuid4())
    remote_root = tmp_path / "remote-ai-studio"
    remote_root.mkdir()

    job = {
        "id": "job-stage-1",
        "owner_id": "owner",
        "snapshot": {
            "manifest": {"model_id": "upscale-fast"},
            "input_files": [
                {
                    "filename": "input_image.png",
                    "transport": "staged",
                    "asset_id": asset["id"],
                    "size": len(raw),
                    "sha256": sha,
                    "mime": "image/png",
                    "original": True,
                }
            ],
        },
    }

    # _payload strips internal VPS asset_id before sending to Colab.
    payload = mcp.MCPGPUExecutor._payload(job, execution_id, str(remote_root / execution_id))
    assert "asset_id" not in payload["snapshot"]["input_files"][0]
    assert payload["snapshot"]["input_files"][0]["transport"] == "staged"

    executed_calls: list[dict] = []

    def fake_exec(handle, session, exec_id, code):
        # Redirect /content/ai-studio to tmp_path/remote-ai-studio for local execution.
        patched = code.replace('"/content/ai-studio"', repr(str(remote_root)))
        proc = subprocess.run(
            [sys.executable, "-"],
            input=patched,
            check=True,
            capture_output=True,
            text=True,
        )
        out = json.loads(proc.stdout.strip())
        executed_calls.append(out)
        return out

    from app.gpu.repository import Repository

    adapter = mcp.MCPGPUExecutor(store=Repository(store), owner_id="owner")
    monkeypatch.setattr(adapter, "_exec_code_on_handle", fake_exec)

    adapter._stage_input_files({"owner_id": "owner"}, "sess-1", execution_id, job)
    assert len(executed_calls) >= 2
    assert executed_calls[-1]["done"] is True
    staged_file = remote_root / execution_id / "staged_inputs" / "input_image.png"
    assert staged_file.read_bytes() == raw

    # Repeating staging is idempotent and short-circuits on chunk 0.
    executed_calls.clear()
    adapter._stage_input_files({"owner_id": "owner"}, "sess-1", execution_id, job)
    assert executed_calls == [{"ok": True, "already_staged": True}]

    # Worker verifies staged input SHA-256 and copies into ComfyUI/input/.
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    runtime_worker._write_input_files(comfy, payload["snapshot"], root=remote_root / execution_id)
    assert (comfy / "input" / "input_image.png").read_bytes() == raw

    # Tampered staged file is rejected by worker.
    staged_file.write_bytes(b"corrupted" + raw[9:])
    with pytest.raises(runtime_worker.WorkerError, match="verification failed"):
        runtime_worker._write_input_files(comfy, payload["snapshot"], root=remote_root / execution_id)


def test_select_graph_weights_prunes_unused_variants_across_all_three_upscale_templates():
    by_key = {b["workflow_key"]: b for b in builtin._bundles()}

    # 1. upscale-fast: selects only the single chosen .safetensors model (including AnimeSharp).
    uf = by_key["upscale-fast"]
    uf_checked = runtime_worker._validate_weights(uf["manifest"])
    assert len(uf_checked) == 4
    for model_name in (
        "4x-UltraSharp.safetensors",
        "RealESRGAN_x4plus.safetensors",
        "4xNomos8kSC.safetensors",
        "4x-AnimeSharp.safetensors",
    ):
        for preset in ("1x", "2x", "4x", "max_4096"):
            params = resolve_parameters(
                uf["manifest"],
                {"image": "input_image.png", "upscale_model": model_name, "scale_preset": preset},
            )
            graph = bind_parameters(uf["manifest"], uf["api_graph"], params)
            selected = runtime_worker._select_graph_weights(uf_checked, graph)
            assert [w["target"] for w in selected] == [f"upscale_models/{model_name}"]

    # 2. moss-image-refine: skips upscaler weight when pre_upscale="none", keeps only chosen one otherwise.
    mr = by_key["moss-image-refine"]
    mr_checked = runtime_worker._validate_weights(mr["manifest"])
    assert len(mr_checked) == 6
    base_moss = {
        "diffusion_models/moss_image_sft_int8_convrot.safetensors",
        "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
        "vae/flux2-vae_small.safetensors",
    }
    for pre, extra in (
        ("none", set()),
        ("nomos", {"upscale_models/4xNomos8kSC.safetensors"}),
        ("ultrasharp", {"upscale_models/4x-UltraSharp.safetensors"}),
        ("anime", {"upscale_models/4x-AnimeSharp.safetensors"}),
    ):
        params = resolve_parameters(mr["manifest"], {"image": "input_image.png", "pre_upscale": pre, "seed": 7})
        graph = bind_parameters(mr["manifest"], mr["api_graph"], params)
        selected = runtime_worker._select_graph_weights(mr_checked, graph)
        assert {w["target"] for w in selected} == base_moss | extra

    # 3. seedvr2-upscale: selects only chosen 3B / 7B / 7B-Sharp DiT + SeedVR2 EMA VAE.
    sv = by_key["seedvr2-upscale"]
    sv_checked = runtime_worker._validate_weights(sv["manifest"])
    assert len(sv_checked) == 4
    for variant in (
        "seedvr2_3b_int8_convrot.safetensors",
        "seedvr2_7b_int8_convrot.safetensors",
        "seedvr2_7b_sharp_int8_convrot.safetensors",
    ):
        for preset in ("1x", "2x", "4x", "max_4096"):
            params = resolve_parameters(
                sv["manifest"],
                {"image": "input_image.png", "model_variant": variant, "scale_preset": preset, "seed": 7},
            )
            graph = bind_parameters(sv["manifest"], sv["api_graph"], params)
            selected = runtime_worker._select_graph_weights(sv_checked, graph)
            assert {w["target"] for w in selected} == {
                f"diffusion_models/{variant}",
                "vae/seedvr2_ema_vae_fp16.safetensors",
            }
            assert ("3" in graph) is preset.startswith("max_")
            assert ("2" in graph) is not preset.startswith("max_")

    # Fallback: if graph has no recognizable weight strings, returns full validated list safely.
    assert runtime_worker._select_graph_weights(uf_checked, {"1": {"class_type": "NoOp", "inputs": {}}}) == uf_checked


def test_job_input_accepts_preserve_original_images_and_omits_when_unset():
    base = {
        "project_id": "proj-1",
        "model_id": "upscale-fast",
        "workflow_key": "upscale-fast",
        "workflow_version": "1.0.0",
    }
    without = JobInput.model_validate(base).model_dump()
    assert "preserve_original_images" not in without

    with_true = JobInput.model_validate({**base, "preserve_original_images": True}).model_dump()
    assert with_true["preserve_original_images"] is True

    with_false = JobInput.model_validate({**base, "preserve_original_images": False}).model_dump()
    assert with_false["preserve_original_images"] is False


def test_mcp_stage_input_final_chunk_replay_succeeds_after_response_loss(tmp_path, monkeypatch):
    monkeypatch.setattr("app.storage.settings.data_dir", tmp_path)
    store = Store("sqlite:///:memory:")
    raw = _make_png(640, 640, noisy=True)
    assert len(raw) > 250_000
    save_asset(store, "owner", "proj-1", raw, "photo.png")
    sha = hashlib.sha256(raw).hexdigest()

    execution_id = str(uuid.uuid4())
    remote_root = tmp_path / "remote-ai-studio"
    remote_root.mkdir()

    def run_chunk_code(code: str) -> dict:
        patched = code.replace('"/content/ai-studio"', repr(str(remote_root)))
        proc = subprocess.run(
            [sys.executable, "-"],
            input=patched,
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout.strip())

    # Send chunk 0 and final chunk, then replay the exact final chunk (offset > 0) as on lost response.
    split = len(raw) // 2
    chunk0 = mcp.build_stage_input_chunk_code(
        execution_id, "input_image.png", 0, len(raw), sha, base64.b64encode(raw[:split]).decode("ascii"), is_final=False
    )
    chunk1 = mcp.build_stage_input_chunk_code(
        execution_id, "input_image.png", split, len(raw), sha, base64.b64encode(raw[split:]).decode("ascii"), is_final=True
    )
    assert run_chunk_code(chunk0)["ok"] is True
    assert run_chunk_code(chunk1)["done"] is True
    # Replaying chunk 1 after .partial was already renamed to final must succeed idempotently
    # and must NOT raise SystemExit (which Jupyter kernels report as an execution error).
    replay = run_chunk_code(chunk1)
    assert replay == {"ok": True, "already_staged": True}
    patched_replay = chunk1.replace('"/content/ai-studio"', repr(str(remote_root)))
    captured_out = io.StringIO()
    orig_stdout = sys.stdout
    try:
        sys.stdout = captured_out
        exec(compile(patched_replay, "jupyter-replay-chunk", "exec"), {})
    finally:
        sys.stdout = orig_stdout
    assert json.loads(captured_out.getvalue().strip()) == {"ok": True, "already_staged": True}
    assert (remote_root / execution_id / "staged_inputs" / "input_image.png").read_bytes() == raw


def test_select_graph_weights_preserves_nested_loras_embeddings_and_unanalyzable_graphs(monkeypatch):
    checked = [
        {"target": "checkpoints/base.safetensors", "sha256": "a" * 64},
        {"target": "loras/style_rgthree.safetensors", "sha256": "b" * 64},
        {"target": "loras/disabled_rgthree.safetensors", "sha256": "c" * 64},
        {"target": "loras/detail_mgr.safetensors", "sha256": "d" * 64},
        {"target": "embeddings/bad_hands.pt", "sha256": "e" * 64},
        {"target": "upscale_models/unused_upscaler.safetensors", "sha256": "f" * 64},
    ]
    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base.safetensors"}},
        "2": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "lora_1": {"on": True, "lora": "style_rgthree.safetensors", "strength": 0.8},
                "lora_2": {"on": False, "lora": "disabled_rgthree.safetensors", "strength": 0.7},
            },
        },
        "3": {
            "class_type": "Lora Loader (LoraManager)",
            "inputs": {
                "loras": {"__value__": [{"name": "detail_mgr", "active": True, "strength": 0.6}]},
            },
        },
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "masterpiece, embedding:bad_hands"}},
    }
    expected = {
        "checkpoints/base.safetensors",
        "loras/style_rgthree.safetensors",
        "loras/detail_mgr.safetensors",
        "embeddings/bad_hands.pt",
    }

    # With model_dependencies available.
    selected = runtime_worker._select_graph_weights(checked, graph)
    assert {w["target"] for w in selected} == expected

    # In standalone Colab Creation Mode (without model_dependencies bundled).
    monkeypatch.setattr(runtime_worker, "_load_model_dependencies_module", lambda: None)
    selected_standalone = runtime_worker._select_graph_weights(checked, graph)
    assert {w["target"] for w in selected_standalone} == expected

    # Unknown loader node or dynamically linked model slot must keep all manifest weights.
    unknown_loader_graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base.safetensors"}},
        "2": {"class_type": "CustomImplicitModelLoader", "inputs": {"preset": "default"}},
    }
    assert runtime_worker._select_graph_weights(checked, unknown_loader_graph) == checked

    linked_slot_graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ["9", 0]}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "base.safetensors"}},
    }
    assert runtime_worker._select_graph_weights(checked, linked_slot_graph) == checked

    # Wired prompt node (e.g. PrimitiveStringMultiline -> CLIPTextEncode) must still keep embeddings.
    wired_embedding_graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base.safetensors"}},
        "5": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "masterpiece, embedding:bad_hands"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ["5", 0], "clip": ["1", 1]}},
    }
    selected_wired = runtime_worker._select_graph_weights(checked, wired_embedding_graph)
    assert {w["target"] for w in selected_wired} == {
        "checkpoints/base.safetensors",
        "embeddings/bad_hands.pt",
    }


def test_real_smoke_idempotency_includes_preserve_original_images(tmp_path, monkeypatch):
    from app.common import current_user
    from app.gpu.accounts import AccountService
    from app.gpu.manifest import digest
    from app.gpu.registry import Registry
    from app.gpu.repository import Repository
    from app.main import app
    from fastapi.testclient import TestClient

    monkeypatch.setattr("app.storage.settings.data_dir", tmp_path)
    store = Store(f"sqlite:///{tmp_path / 'smoke_idem.sqlite'}")
    repo = Repository(store)
    owner = "smoke-owner"
    Registry(repo).bootstrap(owner)
    project = store.create("projects", owner, {"title": "Smoke Project"})
    acc = AccountService(repo, owner).create({"alias": "acc", "allow_allocation": True}, "acc-1")
    asset = save_asset(store, owner, project["id"], _make_png(128, 128), "src.png")

    wf = next(w for w in repo.list("workflows", owner) if w["workflow_key"] == "upscale-fast")
    model = next(m for m in repo.list("models", owner) if m["model_id"] == wf["model_id"])
    repo.update("models", model["id"], {"review_approved": True, "license_accepted": True, "enabled": True}, owner)
    repo.update("workflows", wf["id"], {"state": "validated", "review_approved": True}, owner)

    spec_key = wf["manifest"]["compute_spec"]
    base_body = {
        "confirmed": True,
        "project_id": project["id"],
        "account_id": acc["account_id"],
        "params": {"image": asset["id"], "upscale_model": "4x-UltraSharp.safetensors", "scale_preset": "2x"},
        "asset_ids": [asset["id"]],
        "spec": {"key": spec_key},
    }
    idem_key = "smoke-preserve-idem-1"
    raw_without_preserve = {
        "project_id": project["id"],
        "model_id": wf["model_id"],
        "workflow_key": wf["workflow_key"],
        "workflow_version": wf["workflow_version"],
        "params": base_body["params"],
        "asset_ids": [asset["id"]],
        "loras": [],
        "spec": base_body["spec"],
        "retain_after_smoke": False,
        "requested_instance_id": None,
        "execution_policy": {
            "provider": "colab",
            "account_id": acc["account_id"],
            "lifecycle": "save",
            "shutdown_after_job": True,
            "retain_idle_minutes": 0,
            "max_runtime_minutes": int(wf["manifest"].get("max_runtime_minutes", 5)),
            "idle_grace_minutes": 0,
        },
    }
    existing_job, _ = repo.create_job(
        owner,
        {"workflow_smoke": True, "project_id": project["id"]},
        idem_key,
        request_hash=digest(raw_without_preserve),
        admitted={"state": "queued", "estimated_units": 0.1},
    )

    monkeypatch.setattr(app.state, "store", store, raising=False)
    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": owner, "role": "admin"})
    with TestClient(app) as client:
        # Same payload (preserve_original_images omitted) returns the existing job idempotently.
        same = client.post(
            f"/api/gpu/workflows/{wf['id']}/real-smoke",
            json=base_body,
            headers={"Idempotency-Key": idem_key},
        )
        assert same.status_code == 202, same.text
        assert same.json()["data"]["job_id"] == existing_job["id"]

        # Switching preserve_original_images with the same Idempotency-Key must return 409 conflict.
        conflict_true = client.post(
            f"/api/gpu/workflows/{wf['id']}/real-smoke",
            json={**base_body, "preserve_original_images": True},
            headers={"Idempotency-Key": idem_key},
        )
        assert conflict_true.status_code == 409, conflict_true.text
        assert conflict_true.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

        conflict_false = client.post(
            f"/api/gpu/workflows/{wf['id']}/real-smoke",
            json={**base_body, "preserve_original_images": False},
            headers={"Idempotency-Key": idem_key},
        )
        assert conflict_false.status_code == 409, conflict_false.text
        assert conflict_false.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"


def test_real_smoke_reuse_requires_matching_inputs_and_model_variant(tmp_path, monkeypatch):
    from app import review_routes
    from app.common import current_user
    from app.gpu.accounts import AccountService
    from app.gpu.registry import Registry
    from app.gpu.repository import Repository
    from app.main import app
    from fastapi.testclient import TestClient

    monkeypatch.setattr("app.storage.settings.data_dir", tmp_path)
    store = Store(f"sqlite:///{tmp_path / 'smoke_reuse.sqlite'}")
    repo = Repository(store)
    owner = "smoke-reuse-owner"
    Registry(repo).bootstrap(owner)
    project = store.create("projects", owner, {"title": "Smoke Reuse Project"})
    acc = AccountService(repo, owner).create({"alias": "acc", "allow_allocation": True}, "acc-1")
    asset = save_asset(store, owner, project["id"], _make_png(128, 128), "src.png")

    wf = next(w for w in repo.list("workflows", owner) if w["workflow_key"] == "upscale-fast")
    model = next(m for m in repo.list("models", owner) if m["model_id"] == wf["model_id"])
    repo.update("models", model["id"], {"review_approved": True, "license_accepted": True, "enabled": True}, owner)
    repo.update("workflows", wf["id"], {"state": "validated", "review_approved": True}, owner)

    wf = repo.get("workflows", wf["id"], owner)
    model = repo.get("models", model["id"], owner)
    snap_parts = review_routes._reviewed_snapshot(wf)
    compat_sig = review_routes._smoke_compatibility_signature(
        wf["id"], wf, model.get("revision"), snapshot_parts=snap_parts
    )
    params = {"image": asset["id"], "upscale_model": "4x-UltraSharp.safetensors", "scale_preset": "2x"}
    _, original_files = resolve_input_images(
        lambda ident: store.get("assets", ident, owner), project["id"], wf["manifest"], params,
        preserve_original=True,
    )
    # Seed a completed (unaccepted) smoke job that ran with lossless original image transport.
    completed_orig_job, _ = repo.create_job(
        owner,
        {"workflow_smoke": True, "project_id": project["id"], "params": params},
        "orig-smoke-key",
        admitted={
            "state": "completed",
            "workflow_smoke": True,
            "target_workflow_id": wf["id"],
            "target_model_id": wf["model_id"],
            "model_id": wf["model_id"],
            "workflow_key": wf["workflow_key"],
            "workflow_version": wf["workflow_version"],
            "smoke_compatibility_signature": compat_sig,
            "snapshot": {
                **snap_parts,
                "workflow_smoke": True,
                "smoke_compatibility_signature": compat_sig,
                "preserve_original_images": True,
                "input_files": original_files,
            },
        },
    )

    spec_key = wf["manifest"]["compute_spec"]
    base_body = {
        "confirmed": True,
        "project_id": project["id"],
        "account_id": acc["account_id"],
        "params": params,
        "asset_ids": [asset["id"]],
        "spec": {"key": spec_key},
    }

    monkeypatch.setattr(app.state, "store", store, raising=False)
    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": owner, "role": "admin"})
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    monkeypatch.setattr(review_routes.GoogleService, "status", lambda self: {"colab": {"connected": True}})
    monkeypatch.setattr(
        review_routes.GoogleColabProvider,
        "list_specs",
        lambda self: [{"key": spec_key, "eligible": True, "hourly_rate": 1.0}],
    )
    with TestClient(app) as client:
        # 1. New Idempotency-Key with matching preserve_original_images=True resumes the existing smoke job.
        reused = client.post(
            f"/api/gpu/workflows/{wf['id']}/real-smoke",
            json={**base_body, "preserve_original_images": True},
            headers={"Idempotency-Key": "new-key-same-mode"},
        )
        assert reused.status_code == 202, reused.text
        assert reused.json()["data"]["job_id"] == completed_orig_job["id"]
        assert reused.json()["data"]["resumed"] is True

        other_model = client.post(
            f"/api/gpu/workflows/{wf['id']}/real-smoke",
            json={**base_body, "params": {**params, "upscale_model": "4x-AnimeSharp.safetensors"},
                  "preserve_original_images": True},
            headers={"Idempotency-Key": "new-key-other-upscaler"},
        )
        assert other_model.status_code == 202, other_model.text
        assert other_model.json()["data"]["resumed"] is False
        other_job = repo.get("jobs", other_model.json()["data"]["job_id"], owner)
        assert other_job["snapshot"]["resolved_params"]["upscale_model"] == "4x-AnimeSharp.safetensors"

        fresh = client.post(
            f"/api/gpu/workflows/{wf['id']}/real-smoke",
            json={**base_body, "preserve_original_images": False},
            headers={"Idempotency-Key": "new-key-compressed-mode"},
        )
        assert fresh.status_code == 202, fresh.text
        assert fresh.json()["data"]["job_id"] != completed_orig_job["id"]
        assert fresh.json()["data"]["resumed"] is False


def test_active_staged_input_blocks_asset_deletion_until_job_finishes(monkeypatch):
    from app.common import current_user
    from app.gpu.inputs import lock_staged_input_assets
    from app.gpu.repository import Repository
    from app.gpu.scheduler import Scheduler
    from app.main import app
    from app.storage import asset_path
    from fastapi.testclient import TestClient

    owner = "staged-input-owner"
    store = Store("sqlite:///:memory:")
    repo = Repository(store)
    asset = save_asset(store, owner, "p", _make_png(640, 640, noisy=True), "source.png")
    other_asset = save_asset(store, owner, "p", _make_png(64, 64), "unused.png")
    _, files = resolve_input_images(
        lambda ident: store.get("assets", ident, owner), "p", {"parameters": {"image": {"type": "image"}}},
        {"image": asset["id"]}, preserve_original=True,
    )
    assert files[0]["transport"] == "staged"
    snapshot = {"input_files": files}
    with lock_staged_input_assets(store, owner, [snapshot]):
        job, _ = repo.create_job(owner, {"project_id": "p"}, "staged-asset", admitted={"snapshot": snapshot})

    monkeypatch.setattr(app.state, "store", store, raising=False)
    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": owner, "role": "admin"})
    with TestClient(app) as client:
        refused = client.delete(f"/api/assets/{asset['id']}")
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "ASSET_IN_USE"
        batch = client.post("/api/assets/batch-delete", json={"asset_ids": [other_asset["id"], asset["id"]]})
        assert batch.status_code == 409
        assert asset_path(other_asset).is_file() and asset_path(asset).is_file()
        repo.update("jobs", job["id"], {"state": "completed"}, owner)
        assert client.delete(f"/api/assets/{asset['id']}").status_code == 200
        assert not asset_path(asset).exists()
    with pytest.raises(APIError) as exc_info:
        with lock_staged_input_assets(store, owner, [snapshot]):
            pytest.fail("a deleted staged source must be rejected before admission")
    assert exc_info.value.code == "IMAGE_INPUT_UNAVAILABLE"
    legacy, _ = repo.create_job(owner, {"project_id": "p"}, "legacy-staged-asset", admitted={
        "provider": "colab", "snapshot": snapshot,
    })
    invalid = Scheduler(repo)._validate(legacy)
    assert invalid["state"] == "failed" and invalid["error_code"] == "IMAGE_INPUT_UNAVAILABLE"


@pytest.mark.parametrize("stop_reason", ["cancelled", "timeout", "lost_claim"])
def test_scheduler_stops_upload_and_skips_bootstrap_when_staged_start_is_withdrawn(monkeypatch, stop_reason):
    from app.gpu.compute import MockColabProvider
    from app.gpu.repository import Repository
    from app.gpu.scheduler import Scheduler

    owner = "staged-cancel-owner"
    store = Store("sqlite:///:memory:")
    repo = Repository(store)
    asset = save_asset(store, owner, "p", _make_png(640, 640, noisy=True), "source.png")
    _, files = resolve_input_images(
        lambda ident: store.get("assets", ident, owner), "p", {"parameters": {"image": {"type": "image"}}},
        {"image": asset["id"]}, preserve_original=True,
    )
    job, _ = repo.create_job(owner, {"project_id": "p"}, "staged-cancel", admitted={
        "snapshot": {"manifest": {}, "input_files": files}, "claim_token": "test-claim", "claim_until": 200,
    })
    provider = MockColabProvider()
    handle = provider.create({}, "request", job["id"], "runtime")
    lease = repo.create("leases", owner, {"owner_job_id": job["id"], "state": "active", "handle": handle})
    job = repo.update("jobs", job["id"], {"state": "loading", "lease_id": lease["id"]}, owner)
    executor = mcp.MCPGPUExecutor(store=repo, owner_id=owner)
    monkeypatch.setattr(executor, "_session", lambda *_: "test-session")
    scheduler = Scheduler(repo, clock=lambda: 100, provider_factory=lambda _: provider, executor_factory=lambda _: executor)
    calls = []

    def rpc(_op, args):
        calls.append(args["arguments"]["code"])
        if stop_reason == "cancelled":
            scheduler.cancel(owner, job["id"])
        elif stop_reason == "timeout":
            repo.update("jobs", job["id"], {"task_deadline_epoch": 99}, owner)
        else:
            repo.update("jobs", job["id"], {"claim_token": "new-claim"}, owner)
        return {"stdout": '{"ok": true}'}

    monkeypatch.setattr(executor, "_rpc", rpc)
    result = scheduler._load(job)
    assert len(calls) == 1 and "fixed trusted input chunk writer" in calls[0]
    if stop_reason == "cancelled":
        assert result["requested_outcome"] == "cancelled"
    elif stop_reason == "timeout":
        assert result["error_code"] == "gpu_timeout"
    else:
        assert result["claim_token"] == "new-claim" and result["state"] == "loading"
