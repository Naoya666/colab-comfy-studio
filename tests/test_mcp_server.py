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
    assert {
        "studio_status",
        "studio_accounts_list",
        "job_list",
        "job_status",
        "gallery_search",
        "asset_get",
        "image_reverse_catalog",
        "instance_list",
        "native_status",
        "native_workflows_read",
        "native_create_schema",
    } == set(ro_tools)
    assert "image_reverse_run" not in ro_tools
    assert "native_start" not in ro_tools
    assert "native_create_run" not in ro_tools
    assert "instance_manage" not in ro_tools
    assert all(t.annotations and t.annotations.readOnlyHint is True for t in ro_tools.values())

    gen_default = create_mcp_server(profile="generate", toolsets="generate")
    gen_tools = {t.name: t for t in await gen_default.list_tools()}
    assert len(gen_tools) == 16
    assert {
        "studio_status",
        "gallery_search",
        "asset_get",
        "gallery_manage",
        "job_cancel",
        "image_reverse_run",
        "native_status",
        "native_workflows_read",
        "native_create_schema",
        "native_start",
        "native_create_run",
    }.issubset(gen_tools)
    assert "models_ingest" not in gen_tools
    assert "native_run" not in gen_tools
    assert "native_workflow_manage" not in gen_tools
    assert "instance_manage" not in gen_tools
    assert gen_tools["image_reverse_run"].annotations.readOnlyHint is False
    assert gen_tools["native_start"].annotations.readOnlyHint is False
    assert gen_tools["native_create_run"].annotations.readOnlyHint is False
    assert gen_tools["job_cancel"].annotations.destructiveHint is True

    admin_all = create_mcp_server(profile="admin", toolsets="all")
    all_tools = {t.name: t for t in await admin_all.list_tools()}
    assert len(all_tools) == 33
    assert {
        "studio_status",
        "studio_accounts_list",
        "job_list",
        "job_status",
        "job_cancel",
        "gallery_search",
        "asset_get",
        "gallery_manage",
        "image_reverse_catalog",
        "image_reverse_run",
        "instance_list",
        "instance_manage",
        "native_status",
        "native_diagnose",
        "native_workflows_read",
        "native_create_schema",
        "native_api_to_canvas",
        "native_wait",
        "native_start",
        "native_create_run",
        "native_prep",
        "native_run",
        "native_workflow_push",
        "native_workflow_manage",
        "native_create_config",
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
async def test_readonly_relay_status_redacts_code_and_urls_in_both_response_formats(monkeypatch):
    code = "fixture-relay-path"
    settings = {"path_code": code, "links": [{"url": f"https://studio.invalid/{code}/api"}]}
    monkeypatch.setattr(StudioClient, "native_api_settings", lambda self: settings)
    server = create_mcp_server(
        profile="readonly", toolsets="onboarding", base_url="https://studio.invalid", token="fixture"
    )
    result = await server.call_tool("relay_api_check", {"action": "status"})
    data, _, error = _parse_result(result)
    assert not error
    assert data["secrets_redacted"] is True
    assert data["links"][0]["url"] == "https://studio.invalid/<redacted>/api"
    assert code not in result.model_dump_json()


@pytest.mark.asyncio
async def test_mcp_status_gallery_asset_and_reverse_catalog(monkeypatch, tmp_path):
    store, _repo = _setup_app(monkeypatch, tmp_path)
    saved = save_asset(store, "owner", None, _make_png_bytes(800, 600), "demo.png", source_job_id="job-1")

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

        # MCP Resources (7 resources including v2 native workflows & built-in presets)
        resources = await mcp.list_resources()
        uris = {str(r.uri) for r in resources}
        assert uris == {
            "studio://status",
            "studio://models",
            "studio://accounts",
            "studio://instances",
            "studio://reverse/catalog",
            "studio://native/workflows",
            "studio://native/presets",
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


@pytest.mark.asyncio
async def test_mcp_v2_quick_create_flow_and_inline_preview(monkeypatch, tmp_path):
    _setup_app(monkeypatch, tmp_path)
    png_bytes = _make_png_bytes(800, 600, (90, 180, 120))
    ref_file = tmp_path / "ref.png"
    ref_file.write_bytes(png_bytes)

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)
        captured: dict[str, Any] = {}

        monkeypatch.setattr(
            studio,
            "native_create_schema",
            lambda path, source="comfy", account_id=None: {
                "runnable": True,
                "format": "api",
                "source": source,
                "path": path,
                "node_count": 5,
                "fields": [{"key": "positive", "label": "Positive", "default": "a cat"}, {"key": "image", "kind": "image"}],
                "available_inputs": [{"node_id": "1", "input_name": "text"} for _ in range(50)],
                "presets": [{"id": "p1", "name": "Fast", "values": {"steps": 4}}],
                "fixed_prompts": {"positive_prefix": "masterpiece"},
            },
        )
        monkeypatch.setattr(
            studio,
            "native_create_upload_image",
            lambda **kw: (captured.setdefault("upload", kw), {"name": "uploaded_ref.png", "subfolder": "", "type": "input"})[1],
        )
        monkeypatch.setattr(
            studio,
            "native_create_prepare",
            lambda path, **kw: {"state": "ready", "models": [], "skipped": True},
        )
        monkeypatch.setattr(
            studio,
            "native_create_submit",
            lambda path, **kw: (
                captured.setdefault("submit", {"path": path, **kw}),
                {"client_id": "c-1", "source": kw.get("source", "comfy"), "path": path, "items": [{"prompt_id": "qc-p-1"}]},
            )[1],
        )
        monkeypatch.setattr(
            studio,
            "native_create_status",
            lambda pids: {
                "online": True,
                "items": {
                    "qc-p-1": {
                        "state": "completed",
                        "queue_position": None,
                        "error": None,
                        "outputs": [{"node_id": "9", "filename": "qc.png", "subfolder": "", "type": "output", "media_kind": "image"}],
                    }
                },
            },
        )
        monkeypatch.setattr(studio, "request_bytes", lambda method, path, **kw: (png_bytes, "image/png"))
        monkeypatch.setattr(studio, "native_create_view", lambda filename, **kw: (png_bytes, "image/png"))

        # Default generate profile + generate toolset MUST be able to inspect schema and run Quick-Create!
        mcp = create_mcp_server(client=studio, profile="generate", toolsets="generate", image_max_dim=400)

        sc_data, _, sc_err = _parse_result(await mcp.call_tool("native_create_schema", {"path": "demo.json"}))
        assert not sc_err
        assert sc_data["runnable"] is True
        assert sc_data["available_inputs_count"] == 50
        assert "available_inputs" not in sc_data

        run_data, run_imgs, run_err = _parse_result(
            await mcp.call_tool(
                "native_create_run",
                {
                    "path": "demo.json",
                    "values": {"positive": "sunset castle"},
                    "images": {"image": str(ref_file)},
                    "prep": True,
                    "out_dir": str(tmp_path / "out"),
                    "return_image": "thumbnail",
                },
            )
        )
        assert not run_err
        assert run_data["status"] == "success"
        assert run_data["prompt_ids"] == ["qc-p-1"]
        assert captured["submit"]["values"]["image"] == "uploaded_ref.png"
        assert captured["submit"]["values"]["positive"] == "sunset castle"
        assert len(run_imgs) == 1
        assert Path(run_data["saved_paths"][0]).is_file()


@pytest.mark.asyncio
async def test_mcp_v2_relay_api_keys_real_backend(monkeypatch, tmp_path):
    _setup_app(monkeypatch, tmp_path)
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="admin", toolsets="onboarding")

        c_data, _, c_err = _parse_result(
            await mcp.call_tool(
                "relay_api_manage",
                {"action": "key_create", "key_name": "st-client", "key_mode": "trusted", "auto_start": False},
            )
        )
        assert not c_err
        key_id = c_data["id"]
        assert c_data["token"].startswith("nca_")
        assert c_data["auto_start"] is False

        u_data, _, u_err = _parse_result(
            await mcp.call_tool("relay_api_manage", {"action": "key_update", "key_id": key_id, "auto_start": True})
        )
        assert not u_err
        assert u_data["auto_start"] is True

        r_data, _, r_err = _parse_result(
            await mcp.call_tool("relay_api_manage", {"action": "key_revoke", "key_id": key_id})
        )
        assert not r_err
        assert r_data.get("revoked_at")


@pytest.mark.asyncio
async def test_mcp_v2_gallery_pagination_filters_manage_and_workflow_extract(monkeypatch, tmp_path):
    _setup_app(monkeypatch, tmp_path)
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)
        seen_params: dict[str, Any] = {}

        def _fake_outputs(**kw):
            seen_params.update(kw)
            return {
                "total": 350,
                "has_more": True,
                "items": [{"id": f"drv-{i}", "filename": f"img_{i}.png", "origin": "create"} for i in range(kw["offset"], kw["offset"] + 2)],
            }

        monkeypatch.setattr(studio, "native_outputs_list", _fake_outputs)
        monkeypatch.setattr(
            studio,
            "native_output_workflow",
            lambda fid: {"file_id": fid.removeprefix("native:"), "format": "api", "api_graph": {"1": {"class_type": "SaveImage", "inputs": {}}}},
        )
        monkeypatch.setattr(studio, "native_output_favorite", lambda fid, favorite: {"id": fid, "favorite": favorite})
        monkeypatch.setattr(studio, "native_output_delete", lambda fid: {"id": fid, "trashed": True})

        mcp_gen = create_mcp_server(client=studio, profile="generate", toolsets="generate")
        g_data, _, g_err = _parse_result(
            await mcp_gen.call_tool(
                "gallery_search",
                {"limit": 2, "offset": 250, "start_date": "2026-12-01", "end_date": "2026-12-09", "origin": "create"},
            )
        )
        assert not g_err
        assert g_data["total"] == 350
        assert g_data["offset"] == 250
        assert g_data["has_more"] is True
        assert g_data["next_offset"] == 252
        assert g_data["items"][0]["id"] == "native:drv-250"
        assert seen_params["start_date"] == "2026-12-01"
        assert seen_params["origin"] == "create"

        # Extract workflow from native output PNG
        wf_data, _, wf_err = _parse_result(
            await mcp_gen.call_tool("asset_get", {"asset_id": "native:drv-250", "extract_workflow": True})
        )
        assert not wf_err
        assert wf_data["api_graph"]["1"]["class_type"] == "SaveImage"

        # gallery_manage favorite works in generate, delete requires admin
        fav_data, _, fav_err = _parse_result(
            await mcp_gen.call_tool("gallery_manage", {"action": "favorite", "asset_id": "native:drv-250", "favorite": True})
        )
        assert not fav_err
        assert fav_data["favorite"] is True

        del_data, _, del_err = _parse_result(
            await mcp_gen.call_tool("gallery_manage", {"action": "delete", "asset_id": "native:drv-250"})
        )
        assert del_err is True
        assert del_data["code"] == "PROFILE_FORBIDDEN"

        mcp_admin = create_mcp_server(client=studio, profile="admin", toolsets="generate")
        del_ok, _, del_ok_err = _parse_result(
            await mcp_admin.call_tool("gallery_manage", {"action": "delete", "asset_id": "native:drv-250"})
        )
        assert not del_ok_err
        assert del_ok["trashed"] is True


@pytest.mark.asyncio
async def test_mcp_v2_reverse_native_asset_and_llm_api_defaults_real_backend(monkeypatch, tmp_path):
    store, _repo = _setup_app(monkeypatch, tmp_path)
    png_bytes = _make_png_bytes(256, 256, (10, 120, 200))

    from app.gpu import native_outputs

    monkeypatch.setattr(
        native_outputs,
        "download_native_output_bytes",
        lambda repo, owner_id, file_id, max_bytes=None: ({"id": file_id, "filename": "from_drive.png", "mime": "image/png"}, png_bytes),
    )
    # Create an enabled vision LLM provider in store so /api/gpu/reverse/jobs validates llm_api end-to-end!
    prov = store.create(
        "llm_providers",
        "owner",
        {
            "name": "Test Vision",
            "state": "enabled",
            "supports_vision": True,
            "model": "gpt-4o-mini",
            "base_url": "https://api.example.com/v1",
            "canonical_target": "https://api.example.com/v1",
            "version": 1,
        },
    )
    from app import reverse_routes

    monkeypatch.setattr(reverse_routes, "launch_llm_reverse_job", lambda *a, **kw: None)

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="generate", toolsets="generate")

        # Calling image_reverse_run with provider='llm_api' WITHOUT model_key must auto-select llm-api-vision
        # and native:<file_id> must stage directly through real backend!
        res_data, _, is_err = _parse_result(
            await mcp.call_tool(
                "image_reverse_run",
                {
                    "asset_id": "native:drive-file-99",
                    "provider": "llm_api",
                    "llm_provider_id": prov["id"],
                    "wait": False,
                },
            )
        )
        assert not is_err, res_data
        assert res_data["job"]["provider"] == "llm_api"
        assert res_data["job"]["model_id"] == "llm-api-vision"
        assert res_data["job"]["reverse_request"]["llm_provider_id"] == prov["id"]


@pytest.mark.asyncio
async def test_mcp_v2_status_native_active_false_when_terminal_and_agent_storage(monkeypatch, tmp_path):
    _store, repo = _setup_app(monkeypatch, tmp_path)
    # Create a completed historical native job with no active lease
    repo.create(
        "jobs",
        "owner",
        {
            "state": "completed",
            "job_kind": "native_comfy",
            "snapshot": {"native_comfy": True},
        },
    )
    from app.gpu import native_outputs

    monkeypatch.setattr(
        native_outputs,
        "list_native_outputs",
        lambda repo, owner_id, limit=200: {"items": [{"id": "file-123", "filename": "out.png"}]},
    )

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="readonly", toolsets="generate")
        st_data, _, st_err = _parse_result(await mcp.call_tool("studio_status", {}))
        assert not st_err
        assert st_data["native"]["active"] is False

        # /agent/invoke storage.list_files returns native outputs prefixed with native:
        resp = http_client.post(
            "/api/gpu/agent/invoke",
            headers={"Authorization": "Bearer mcp-test-tok"},
            json={"tool": "storage.list_files", "arguments": {}},
        )
        assert resp.status_code == 200
        body = resp.json()["data"]
        assert body and body[0]["id"] == "native:file-123"


@pytest.mark.asyncio
async def test_mcp_v2_offline_workflows_and_presets(monkeypatch, tmp_path):
    _setup_app(monkeypatch, tmp_path)
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "mcp-test-tok", client=http_client)
        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")

        # Built-in presets list works offline directly against real backend!
        pr_data, _, pr_err = _parse_result(
            await mcp.call_tool("native_workflows_read", {"action": "presets"})
        )
        assert not pr_err
        assert pr_data["total"] >= 11
        assert any(p["id"] == "illustrious-sdxl-inpaint" for p in pr_data["presets"])

        # Resource studio://native/presets also works offline
        pr_res = await mcp.read_resource("studio://native/presets")
        pr_payload = json.loads(pr_res[0].content)
        assert pr_payload["total"] >= 11


@pytest.mark.asyncio
async def test_mcp_all_tool_schemas_flattened_no_nullable_anyof():
    """Every MCP tool parameter schema must expose explicit top-level type (zero anyOf/oneOf/$ref/$defs)."""
    mcp = create_mcp_server(base_url="http://testserver", token="tok", profile="admin", toolsets="all")
    listed = await mcp.list_tools()
    assert len(listed) >= 33

    def _walk(node, path):
        if isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
            return
        if not isinstance(node, dict):
            return
        for forbidden in ("anyOf", "oneOf", "$ref", "$defs"):
            assert forbidden not in node, f"Unexpected {forbidden} in {path}: {node}"
        for k, v in node.items():
            _walk(v, f"{path}.{k}")

    by_name = {t.name: t.inputSchema for t in listed}
    for name, schema in by_name.items():
        _walk(schema, name)
        props = schema.get("properties") or {}
        for pname, pspec in props.items():
            assert "type" in pspec, f"{name}.{pname} missing top-level type: {pspec}"

    # Verify previously failing object/array fields now carry explicit top-level type
    assert by_name["native_create_config"]["properties"]["fixed_prompts"]["type"] == "object"
    assert by_name["native_create_config"]["properties"]["preset"]["type"] == "object"
    assert by_name["native_workflow_manage"]["properties"]["prefs_patch"]["type"] == "object"
    assert by_name["native_workflow_manage"]["properties"]["items"]["type"] == "array"
    assert by_name["native_create_run"]["properties"]["values"]["type"] == "object"
    assert by_name["models_ingest"]["properties"]["items"]["type"] == "array"
    assert by_name["models_ingest"]["properties"]["update_fields"]["type"] == "object"
    assert by_name["native_api_to_canvas"]["properties"]["workflow"]["type"] == "object"
    # relay_api_manage.seed is also flat integer (accepts int or numeric string via Pydantic coercion)
    seed_schema = by_name["relay_api_manage"]["properties"]["seed"]
    assert seed_schema["type"] == "integer"
    assert "anyOf" not in seed_schema


@pytest.mark.asyncio
async def test_mcp_destructive_annotations_and_civitai_red_and_seed_coercion(monkeypatch):
    import httpx

    seen_search: list[dict] = []
    seen_test_seeds: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/gpu/model-library/search":
            seen_search.append(dict(request.url.params))
            return httpx.Response(200, json={"error": None, "data": {"items": [], "total": 0}})
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    with httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(handler)) as http:
        studio = StudioClient("http://studio.local", "tok", client=http)
        monkeypatch.setattr(
            studio,
            "native_api_test",
            lambda graph, **kw: (seen_test_seeds.append(kw["seed"]), {"status": "success", "seed": kw["seed"], "outputs": []})[1],
        )
        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
        listed = {t.name: t for t in await mcp.list_tools()}

        for tool_name in (
            "gallery_manage",
            "native_workflow_manage",
            "native_create_config",
            "models_ingest",
            "relay_api_manage",
        ):
            assert listed[tool_name].annotations is not None, f"{tool_name} missing annotations"
            assert listed[tool_name].annotations.destructiveHint is True, f"{tool_name} must declare destructiveHint=True"

        # Civitai.red + base_model search forwarding
        data, _, is_err = _parse_result(
            await mcp.call_tool(
                "models_search_resolve",
                {
                    "action": "search",
                    "query": "anime",
                    "source": "civitai_red",
                    "include_civitai_red": True,
                    "base_model": "Illustrious",
                },
            )
        )
        assert not is_err, data
        assert seen_search and seen_search[0]["source"] == "civitai_red"
        assert seen_search[0]["include_civitai_red"] == "true"
        assert seen_search[0]["base_model"] == "Illustrious"

        # relay_api_manage accepts both int and numeric string seeds losslessly
        wf = {"1": {"class_type": "SaveImage", "inputs": {}}}
        res_int, _, err_int = _parse_result(
            await mcp.call_tool("relay_api_manage", {"action": "native_test", "workflow": wf, "seed": 12345})
        )
        assert not err_int, res_int
        res_str, _, err_str = _parse_result(
            await mcp.call_tool(
                "relay_api_manage",
                {"action": "native_test", "workflow": wf, "seed": "9007199254740993"},
            )
        )
        assert not err_str, res_str
        assert seen_test_seeds == [12345, 9007199254740993]
