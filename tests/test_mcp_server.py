"""Offline tests for the Colab GPU Studio local stdio MCP server (`app.mcp_server`)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import pytest
from app.agent_client import StudioClient, StudioClientError
from app.agent_service import make_preview_thumbnail
from app.config import settings
from app.db import Store
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.main import app
from app.mcp_server import build_parser, create_mcp_server, parse_profile, parse_toolsets
from fastapi.testclient import TestClient
from mcp.types import CallToolResult, ImageContent, TextContent
from PIL import Image

SAMPLE_SHA = "b" * 64
SAMPLE_DRIVE_ID = "1ZxCvBnMaSdFgHjKlQwErTyUiOp098765"


def _sample_comfy_graph_and_info() -> tuple[dict[str, Any], dict[str, Any]]:
    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "mcp_model_fp8.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "_meta": {"title": "Positive Prompt"}, "inputs": {"text": "sunrise over alpine lake", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "_meta": {"title": "Negative Prompt"}, "inputs": {"text": "blurry", "clip": ["1", 1]}},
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
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "mcp_test"}},
    }
    object_info = {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["mcp_model_fp8.safetensors"]]}}, "output": ["MODEL", "CLIP", "VAE"]},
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


def _make_png_bytes(width: int = 1600, height: int = 900, color: tuple[int, int, int] = (30, 140, 210)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _setup_app(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("STUDIO_OFFLINE_TEST", "1")
    monkeypatch.setattr(settings, "studio_api_token", "mcp-test-tok")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "creation_comfy_url", "https://creation.test")
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    monkeypatch.setattr(app.state, "store", store, raising=False)
    repo = Repository(store)
    return store, repo


def _parse_result(res: Any) -> tuple[dict[str, Any], list[ImageContent], bool]:
    assert isinstance(res, CallToolResult)
    assert res.content and isinstance(res.content[0], TextContent)
    data = res.structuredContent if isinstance(res.structuredContent, dict) else json.loads(res.content[0].text)
    images = [item for item in res.content if isinstance(item, ImageContent)]
    return data, images, bool(res.isError)


def test_parse_profile_and_toolsets_validation():
    assert parse_profile(None) == "generate"
    assert parse_profile("READONLY") == "readonly"
    assert parse_profile("admin") == "admin"
    with pytest.raises(ValueError):
        parse_profile("superuser")

    assert parse_toolsets(None) == frozenset({"generate"})
    assert parse_toolsets("all") == frozenset({"generate", "native", "onboarding"})
    assert parse_toolsets("generate,native") == frozenset({"generate", "native"})
    with pytest.raises(ValueError):
        parse_toolsets("unknown")


def test_make_preview_thumbnail_downscales_and_preserves_metadata():
    raw = _make_png_bytes(1600, 900)
    thumb = make_preview_thumbnail(raw, max_dim=512)
    assert thumb is not None
    thumb_bytes, mime, meta = thumb
    assert mime in {"image/webp", "image/jpeg"}
    assert meta["width"] == 1600 and meta["height"] == 900
    assert meta["thumb_width"] == 512 and meta["thumb_height"] == 288
    assert meta["thumb_bytes"] == len(thumb_bytes)
    assert len(meta["sha256"]) == 64


@pytest.mark.asyncio
async def test_mcp_profile_toolset_gating_and_annotations():
    ro_gen = create_mcp_server(profile="readonly", toolsets="generate")
    ro_tools = {t.name: t for t in await ro_gen.list_tools()}
    assert "studio_status" in ro_tools
    assert "workflow_list" in ro_tools
    assert "generate_run" not in ro_tools
    assert "instance_manage" not in ro_tools
    assert all(t.annotations and t.annotations.readOnlyHint is True for t in ro_tools.values())

    gen_default = create_mcp_server(profile="generate", toolsets="generate")
    gen_tools = {t.name: t for t in await gen_default.list_tools()}
    assert {"studio_status", "generate_run", "job_cancel", "image_reverse_run"}.issubset(gen_tools)
    assert "models_ingest" not in gen_tools
    assert "native_start" not in gen_tools
    assert "instance_manage" not in gen_tools
    assert gen_tools["generate_run"].annotations.readOnlyHint is False
    assert gen_tools["job_cancel"].annotations.destructiveHint is True

    admin_all = create_mcp_server(profile="admin", toolsets="all")
    all_tools = {t.name: t for t in await admin_all.list_tools()}
    assert {
        "studio_status",
        "generate_run",
        "image_reverse_run",
        "instance_manage",
        "native_status",
        "native_start",
        "native_run",
        "native_diagnose",
        "native_workflows_read",
        "native_workflow_push",
        "native_control",
        "models_inspect",
        "models_ingest",
        "models_wait",
        "workflow_scaffold",
        "workflow_draft_manage",
        "workflow_review_publish",
        "workflow_smoke",
        "relay_api_check",
        "relay_api_manage",
    }.issubset(all_tools)


@pytest.mark.asyncio
async def test_mcp_generate_gallery_asset_and_reverse_end_to_end(monkeypatch, tmp_path):
    store, repo = _setup_app(monkeypatch, tmp_path)
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="generate", toolsets="generate", image_max_dim=512)

        # 1. Preflight status & accounts & workflows
        status_data, _, is_err = _parse_result(await mcp.call_tool("studio_status", {}))
        assert not is_err
        assert status_data["health"]["status"] == "ok"
        assert "usage" in status_data

        wf_data, _, is_err = _parse_result(await mcp.call_tool("workflow_list", {"state": "published"}))
        assert not is_err
        assert len(wf_data["workflows"]) >= 1
        target_wf = wf_data["workflows"][0]["workflow_key"]

        schema_data, _, is_err = _parse_result(await mcp.call_tool("workflow_schema", {"workflow": target_wf}))
        assert not is_err
        assert schema_data["workflow_key"] == target_wf

        # 2. Submit mock generation without waiting, run offline scheduler to produce real PNG output, then inspect with ImageContent
        gen_data, gen_imgs, is_err = _parse_result(
            await mcp.call_tool(
                "generate_run",
                {
                    "workflow": target_wf,
                    "prompt": "a peaceful studio lantern at dusk",
                    "seed": 123,
                    "provider": "mock",
                    "wait": False,
                },
            )
        )
        assert not is_err
        assert gen_imgs == []
        job_id = gen_data["job"]["id"]

        # Tick scheduler synchronously to finish mock job and materialize output asset
        sched = Scheduler(store)
        for _ in range(10):
            sched.tick()
            if repo.get("jobs", job_id, "owner")["state"] == "completed":
                break
        assert repo.get("jobs", job_id, "owner")["state"] == "completed"

        # 3. job_status returns outputs + inline ImageContent preview thumbnail
        out_dir = tmp_path / "mcp-out"
        st_data, st_imgs, is_err = _parse_result(
            await mcp.call_tool(
                "job_status",
                {"job_id": job_id, "out_dir": str(out_dir), "return_image": "thumbnail"},
            )
        )
        assert not is_err
        assert st_data["job"]["state"] == "completed"
        assert len(st_data["outputs"]) >= 1
        assert len(st_imgs) >= 1
        assert st_imgs[0].mimeType in {"image/webp", "image/jpeg"}
        decoded = base64.b64decode(st_imgs[0].data)
        with Image.open(io.BytesIO(decoded)) as im:
            assert im.width > 0 and im.height > 0

        # 4. gallery_search & asset_get
        gal_data, _, is_err = _parse_result(await mcp.call_tool("gallery_search", {"limit": 10}))
        assert not is_err
        assert gal_data["total"] >= 1
        asset_id = st_data["outputs"][0]["id"]

        asset_save = tmp_path / "single-asset.png"
        asset_data, asset_imgs, is_err = _parse_result(
            await mcp.call_tool("asset_get", {"asset_id": asset_id, "out_path": str(asset_save)})
        )
        assert not is_err
        assert asset_save.is_file()
        assert asset_data["asset_id"] == asset_id
        assert len(asset_imgs) == 1

        # 5. Image Reverse catalog + mock submission from local file
        cat_data, _, is_err = _parse_result(await mcp.call_tool("image_reverse_catalog", {"provider": "mock"}))
        assert not is_err
        assert any(m["model_key"] == "wd14-eva02-large-v3" for m in cat_data["models"])

        sample_img = tmp_path / "reverse-input.png"
        sample_img.write_bytes(_make_png_bytes(640, 480))
        rev_data, _, is_err = _parse_result(
            await mcp.call_tool(
                "image_reverse_run",
                {
                    "file_path": str(sample_img),
                    "provider": "mock",
                    "model_key": "wd14-eva02-large-v3",
                    "output_style": "danbooru_tags",
                    "wait": False,
                },
            )
        )
        assert not is_err
        assert rev_data["job"]["job_kind"] == "image_reverse"
        # Base64 data URL thumbnail must be stripped from staged metadata to save context tokens
        assert "thumbnail" not in rev_data["staged"]
        assert rev_data["staged"]["staged_image_id"]


@pytest.mark.asyncio
async def test_mcp_short_wait_timeout_returns_graceful_resume_hint(monkeypatch, tmp_path):
    _setup_app(monkeypatch, tmp_path)
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)

        def fake_wait_job(job_id: str, **kwargs):
            raise StudioClientError(
                "等待超时",
                code="WAIT_TIMEOUT",
                detail={"id": job_id, "state": "allocating", "stage": "gpu_alloc"},
                retryable=True,
            )

        monkeypatch.setattr(studio, "wait_job", fake_wait_job)
        mcp = create_mcp_server(client=studio, profile="generate", toolsets="generate")

        wf_data, _, _ = _parse_result(await mcp.call_tool("workflow_list", {"state": "published"}))
        target_wf = wf_data["workflows"][0]["workflow_key"]

        data, imgs, is_err = _parse_result(
            await mcp.call_tool(
                "generate_run",
                {"workflow": target_wf, "prompt": "timeout test", "provider": "mock", "wait": True, "wait_seconds": 2},
            )
        )
        assert not is_err
        assert imgs == []
        assert data["timed_out"] is True
        assert data["still_running"] is True
        assert "job_status" in data["resume_hint"]


@pytest.mark.asyncio
async def test_mcp_onboarding_m1_m4_m5_and_secret_redaction(monkeypatch, tmp_path):
    store, repo = _setup_app(monkeypatch, tmp_path)
    repo.create(
        "model_library",
        "owner",
        {
            "filename": "mcp_model_fp8.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": SAMPLE_SHA,
            "size": 4_000_000_000,
            "drive_file_id": SAMPLE_DRIVE_ID,
            "source": "civitai",
        },
    )
    graph, info = _sample_comfy_graph_and_info()
    graph_file = tmp_path / "wf-api.json"
    graph_file.write_text(json.dumps(graph), encoding="utf-8")

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")

        # M1: models_inspect detects ready exact match
        insp_data, _, is_err = _parse_result(
            await mcp.call_tool("models_inspect", {"source": str(graph_file), "summary": True})
        )
        assert not is_err
        assert len(insp_data["dedupe_report"]["ready_exact"]) == 1

        studio.register_model(
            {
                "model_id": "mcp-model",
                "display_name": "MCP Test Model",
                "source": "https://huggingface.co/example/mcp-model",
                "revision": "a" * 40,
                "license": "apache-2.0",
                "resource_profile": {"gpu": "L4", "min_vram_gb": 16},
            }
        )

        # M4: workflow_scaffold -> workflow_draft_manage(upsert) -> review
        draft_file = tmp_path / "draft.json"
        sc_data, _, is_err = _parse_result(
            await mcp.call_tool(
                "workflow_scaffold",
                {
                    "workflow_path": str(graph_file),
                    "object_info": info,
                    "workflow_key": "mcp-e2e-wf",
                    "model_id": "mcp-model",
                    "version": "1.0.0",
                    "out_path": str(draft_file),
                },
            )
        )
        assert not is_err
        assert draft_file.is_file()
        assert sc_data["report"]["validation_ok"] is True

        up_data, _, is_err = _parse_result(
            await mcp.call_tool("workflow_draft_manage", {"action": "upsert", "draft_path": str(draft_file)})
        )
        assert not is_err
        assert up_data["action"] == "imported"
        wf_id = up_data["workflow"]["id"]
        assert up_data["validation"]["state"] == "validated"

        rev_data, _, is_err = _parse_result(
            await mcp.call_tool("workflow_review_publish", {"workflow_id": wf_id, "action": "review"})
        )
        assert not is_err, rev_data
        assert rev_data["model_review"]["review_approved"] is True
        assert rev_data["workflow_review"]["review_approved"] is True

        # Relay API status MUST permanently redact path_code and tokenized URLs (never expose raw secret)
        monkeypatch.setattr(
            studio,
            "native_api_settings",
            lambda: {
                "path_code": "SECRET_NATIVE_PATH_CODE_98765",
                "urls": {"url_path": "https://studio.test/comfy/n/SECRET_NATIVE_PATH_CODE_98765"},
            },
        )
        monkeypatch.setattr(
            studio,
            "creation_api_status",
            lambda: {
                "path_code": "SECRET_CREATION_PATH_CODE_12345",
                "urls": {"url_path": "https://studio.test/comfy/c/SECRET_CREATION_PATH_CODE_12345"},
                "keys": [],
            },
        )
        for kind, raw_secret in (
            ("native", "SECRET_NATIVE_PATH_CODE_98765"),
            ("creation", "SECRET_CREATION_PATH_CODE_12345"),
        ):
            rel_data, _, is_err = _parse_result(
                await mcp.call_tool("relay_api_check", {"kind": kind, "action": "status"})
            )
            assert not is_err
            serialized = json.dumps(rel_data, ensure_ascii=False)
            assert raw_secret not in serialized
            assert rel_data.get("secrets_redacted") is True


@pytest.mark.asyncio
async def test_mcp_native_run_returns_inline_image_and_resources_prompts(monkeypatch, tmp_path):
    _setup_app(monkeypatch, tmp_path)
    png_bytes = _make_png_bytes(800, 600, (200, 80, 50))

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)
        monkeypatch.setattr(studio, "native_prompt", lambda graph, **kw: {"prompt_id": "native-p-1"})
        monkeypatch.setattr(
            studio,
            "native_history",
            lambda pid=None, **kw: {
                "native-p-1": {
                    "status": {"status_str": "success", "messages": []},
                    "outputs": {"7": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}},
                }
            },
        )
        monkeypatch.setattr(studio, "request_bytes", lambda method, path, **kw: (png_bytes, "image/png"))
        monkeypatch.setattr(studio, "native_view", lambda filename, **kw: (png_bytes, "image/png"))

        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all", image_max_dim=400)

        # Native run inline workflow dict -> inline thumbnail ImageContent
        run_data, run_imgs, is_err = _parse_result(
            await mcp.call_tool(
                "native_run",
                {"workflow": {"1": {"class_type": "SaveImage", "inputs": {}}}, "return_image": "thumbnail"},
            )
        )
        assert not is_err
        assert run_data["prompt_id"] == "native-p-1"
        assert run_data["status"] == "success"
        assert len(run_imgs) == 1
        assert run_data["outputs"][0]["thumb_width"] == 400

        # MCP Resources
        resources = await mcp.list_resources()
        uris = {str(r.uri) for r in resources}
        assert {
            "studio://status",
            "studio://workflows",
            "studio://models",
            "studio://accounts",
            "studio://instances",
            "studio://reverse/catalog",
        }.issubset(uris)

        st_res = await mcp.read_resource("studio://status")
        st_payload = json.loads(st_res[0].content)
        assert st_payload["health"]["status"] == "ok"

        wf_res = await mcp.read_resource("studio://workflows")
        wf_payload = json.loads(wf_res[0].content)
        first_key = wf_payload["workflows"][0]["workflow_key"]
        schema_res = await mcp.read_resource(f"studio://workflows/{first_key}/schema")
        schema_payload = json.loads(schema_res[0].content)
        assert "parameters" in schema_payload

        # MCP Prompts
        prompts = await mcp.list_prompts()
        prompt_names = {p.name for p in prompts}
        assert {
            "studio_generate_workflow",
            "studio_image_reverse_and_regen",
            "studio_onboard_m1_models",
            "studio_onboard_m3_native",
            "studio_onboard_m4_creation",
            "studio_onboard_m5_creation_api",
        }.issubset(prompt_names)
        rendered = await mcp.get_prompt("studio_onboard_m1_models", {"workflow_source": "demo.json"})
        assert rendered.messages
        assert "models_inspect" in rendered.messages[0].content.text


def test_mcp_cli_arg_parser():
    args = build_parser().parse_args(
        ["--base-url", "https://studio.example", "--profile", "admin", "--toolsets", "all", "--image-max-dim", "768"]
    )
    assert args.base_url == "https://studio.example"
    assert args.profile == "admin"
    assert args.toolsets == "all"
    assert args.image_max_dim == 768


@pytest.mark.asyncio
async def test_instance_transfer_sends_idempotency_key_and_supports_ephemeral(monkeypatch):
    from colab_studio_client.cli import build_parser as build_ccs_parser
    from colab_studio_client.client import StudioClientError

    captured: list[tuple[str, str, dict, dict]] = []

    studio = StudioClient("http://testserver", "mcp-test-tok")

    def _fake_request_json(method, path, *, params=None, json_body=None, headers=None, **kw):
        captured.append((method, path, dict(json_body or {}), dict(headers or {})))
        return {"ok": True, "path": path, "target_pool": (json_body or {}).get("target_pool")}

    monkeypatch.setattr(studio, "request_json", _fake_request_json)

    # 1. StudioClient.transfer_instance auto-generates Idempotency-Key when omitted.
    studio.transfer_instance("inst-1", {"target_pool": "native", "confirmed": True})
    assert captured[-1][0] == "POST"
    assert captured[-1][1] == "/api/gpu/instances/inst-1/transfer"
    assert captured[-1][3]["Idempotency-Key"].startswith("transfer-")

    # 2. StudioClient.transfer_instance respects payload["key"] and avoids header/body mismatch.
    studio.transfer_instance("inst-1", {"target_pool": "creation", "confirmed": True, "key": "fixed-key-1"})
    assert captured[-1][3]["Idempotency-Key"] == "fixed-key-1"

    # 3. Conflicting payload["key"] and idempotency_key raises CLI_INPUT before hitting server.
    with pytest.raises(StudioClientError) as exc_info:
        studio.transfer_instance(
            "inst-1",
            {"target_pool": "native", "confirmed": True, "key": "key-a"},
            idempotency_key="key-b",
        )
    assert exc_info.value.code == "CLI_INPUT"

    # 4. MCP instance_manage supports ephemeral target_pool and forwards idempotency_key.
    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
    data, _, is_err = _parse_result(
        await mcp.call_tool(
            "instance_manage",
            {
                "instance_id": "inst-1",
                "action": "transfer",
                "target_pool": "ephemeral",
                "idempotency_key": "mcp-fixed-key",
            },
        )
    )
    assert not is_err
    assert data["target_pool"] == "ephemeral"
    assert captured[-1][2] == {"target_pool": "ephemeral", "confirmed": True}
    assert captured[-1][3]["Idempotency-Key"] == "mcp-fixed-key"

    # 5. CLI parser accepts --target ephemeral and --idempotency-key.
    cli_args = build_ccs_parser().parse_args(
        ["instances", "transfer", "inst-1", "--target", "ephemeral", "--idempotency-key", "cli-key-1"]
    )
    assert cli_args.target == "ephemeral"
    assert cli_args.idempotency_key == "cli-key-1"
