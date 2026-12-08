"""Offline tests for the Colab GPU Studio local stdio MCP server (`app.mcp_server`)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from app.agent_client import StudioClient
from app.agent_service import make_preview_thumbnail
from app.config import settings
from app.db import Store
from app.gpu.repository import Repository
from app.main import app
from app.mcp_server import build_parser, create_mcp_server, parse_profile, parse_toolsets
from app.storage import save_asset
from fastapi.testclient import TestClient
from mcp.types import CallToolResult, ImageContent, TextContent
from PIL import Image


def _make_png_bytes(width: int = 1600, height: int = 900, color: tuple[int, int, int] = (30, 140, 210)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _setup_app(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("STUDIO_OFFLINE_TEST", "1")
    monkeypatch.setattr(settings, "studio_api_token", "mcp-test-tok")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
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
    assert "gallery_search" in ro_tools
    assert "image_reverse_catalog" in ro_tools
    assert "image_reverse_run" not in ro_tools
    assert "instance_manage" not in ro_tools
    assert all(t.annotations and t.annotations.readOnlyHint is True for t in ro_tools.values())

    gen_default = create_mcp_server(profile="generate", toolsets="generate")
    gen_tools = {t.name: t for t in await gen_default.list_tools()}
    assert {"studio_status", "gallery_search", "asset_get", "job_cancel", "image_reverse_run"}.issubset(gen_tools)
    assert "models_ingest" not in gen_tools
    assert "native_start" not in gen_tools
    assert "instance_manage" not in gen_tools
    assert gen_tools["image_reverse_run"].annotations.readOnlyHint is False
    assert gen_tools["job_cancel"].annotations.destructiveHint is True

    admin_all = create_mcp_server(profile="admin", toolsets="all")
    all_tools = {t.name: t for t in await admin_all.list_tools()}
    assert len(all_tools) == 28
    assert {
        "studio_status",
        "studio_accounts_list",
        "job_list",
        "job_status",
        "job_cancel",
        "gallery_search",
        "asset_get",
        "image_reverse_catalog",
        "image_reverse_run",
        "instance_list",
        "instance_manage",
        "native_status",
        "native_diagnose",
        "native_workflows_read",
        "native_api_to_canvas",
        "native_wait",
        "native_start",
        "native_prep",
        "native_run",
        "native_workflow_push",
        "native_control",
        "models_list",
        "models_inspect",
        "models_search_resolve",
        "models_wait",
        "models_ingest",
        "relay_api_check",
        "relay_api_manage",
    } == set(all_tools)
    # Retired Creation Mode tools must not exist
    for retired in (
        "workflow_list",
        "workflow_schema",
        "generate_run",
        "workflow_scaffold",
        "workflow_draft_manage",
        "workflow_review_publish",
        "workflow_smoke",
    ):
        assert retired not in all_tools


@pytest.mark.asyncio
async def test_mcp_status_gallery_asset_and_reverse_catalog(monkeypatch, tmp_path):
    store, _repo = _setup_app(monkeypatch, tmp_path)
    proj = store.create("projects", "owner", {"title": "MCP Native Project"})
    saved = save_asset(store, "owner", proj["id"], _make_png_bytes(800, 600), "demo.png", source_job_id="job-1")

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="generate", toolsets="generate", image_max_dim=400)

        st_data, _, st_err = _parse_result(await mcp.call_tool("studio_status", {}))
        assert not st_err
        assert st_data["health"]["status"] == "ok"

        g_data, _, g_err = _parse_result(await mcp.call_tool("gallery_search", {"limit": 10}))
        assert not g_err
        assert any(item["id"] == saved["id"] for item in g_data["items"])

        a_data, a_imgs, a_err = _parse_result(
            await mcp.call_tool("asset_get", {"asset_id": saved["id"], "return_image": "thumbnail"})
        )
        assert not a_err
        assert a_data["asset_id"] == saved["id"]
        assert len(a_imgs) == 1

        rev_data, _, rev_err = _parse_result(await mcp.call_tool("image_reverse_catalog", {}))
        assert not rev_err
        assert rev_data["models"]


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

        # MCP Resources (5 resources; retired workflow resources removed)
        resources = await mcp.list_resources()
        uris = {str(r.uri) for r in resources}
        assert uris == {
            "studio://status",
            "studio://models",
            "studio://accounts",
            "studio://instances",
            "studio://reverse/catalog",
        }

        st_res = await mcp.read_resource("studio://status")
        st_payload = json.loads(st_res[0].content)
        assert st_payload["health"]["status"] == "ok"

        # MCP Prompts (4 Native-first prompts; retired M4/M5 prompts removed)
        prompts = await mcp.list_prompts()
        prompt_names = {p.name for p in prompts}
        assert prompt_names == {
            "studio_generate_workflow",
            "studio_image_reverse_and_regen",
            "studio_onboard_m1_models",
            "studio_onboard_m3_native",
        }
        rendered = await mcp.get_prompt("studio_onboard_m1_models", {"workflow_source": "demo.json"})
        assert rendered.messages
        assert "models_inspect" in rendered.messages[0].content.text


@pytest.mark.asyncio
async def test_mcp_instance_manage_stop_and_cli_arg_parser(monkeypatch, tmp_path):
    _setup_app(monkeypatch, tmp_path)
    args = build_parser().parse_args(
        ["--base-url", "https://studio.example", "--profile", "admin", "--toolsets", "all", "--image-max-dim", "768"]
    )
    assert args.base_url == "https://studio.example"
    assert args.profile == "admin"
    assert args.toolsets == "all"
    assert args.image_max_dim == 768

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)
        called: list[str] = []
        monkeypatch.setattr(studio, "stop_instance", lambda iid, **kw: (called.append(iid), {"id": iid, "state": "releasing"})[1])
        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
        data, _, is_err = _parse_result(await mcp.call_tool("instance_manage", {"action": "stop", "instance_id": "inst-1"}))
        assert not is_err
        assert called == ["inst-1"]
        assert data["state"] == "releasing"
