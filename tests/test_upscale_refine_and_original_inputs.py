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
