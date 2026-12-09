"""Regression tests for Client, CLI, MCP, Canvas, Payload Guard, and Verification Script P1 + P2 audit fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.agent_client import StudioClient
from app.config import settings
from app.db import Store
from app.main import app
from colab_studio_client import canvas, cli, payload_guard, service
from colab_studio_client.client import StudioClientError
from colab_studio_client.mcp_server import create_mcp_server
from fastapi.testclient import TestClient
from mcp.types import CallToolResult, TextContent


def _setup_app(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("STUDIO_OFFLINE_TEST", "1")
    monkeypatch.setattr(settings, "studio_api_token", "audit-test-tok")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    monkeypatch.setattr(app.state, "store", store, raising=False)
    return store


def _parse_mcp_result(res: Any) -> tuple[dict[str, Any], bool]:
    assert isinstance(res, CallToolResult)
    assert res.content and isinstance(res.content[0], TextContent)
    data = res.structuredContent if isinstance(res.structuredContent, dict) else json.loads(res.content[0].text)
    return data, bool(res.isError)


# ──────────────────────────────────────────────────────────────────────────────
# [P1-8] Offline Workspace Workflow Actions Contract Mismatch
# ──────────────────────────────────────────────────────────────────────────────


def test_p1_8_cli_workflow_actions_and_docs(monkeypatch, tmp_path, capsys):
    parser = cli.build_parser()
    for action in ("archive", "restore", "trash"):
        ns = parser.parse_args(["native", "workflows", "action", action, "--item", "demo.json"])
        assert ns.action == action

    with pytest.raises(SystemExit):
        parser.parse_args(["native", "workflows", "action", "delete", "--item", "demo.json"])

    _setup_app(monkeypatch, tmp_path)
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "audit-test-tok", client=http_client)
        calls: list[dict[str, Any]] = []
        monkeypatch.setattr(
            studio,
            "native_workspace_workflows_action",
            lambda action, items, overwrite=False, account_id=None: (
                calls.append({"action": action, "items": items, "overwrite": overwrite, "account_id": account_id}),
                {"ok": True, "action": action, "items": items},
            )[1],
        )

        rc = cli.main(["native", "workflows", "action", "restore", "--item", "demo.json"], client=studio)
        assert rc == 0
        capsys.readouterr()
        assert calls[-1] == {
            "action": "restore",
            "items": [{"source": "archived", "path": "demo.json"}],
            "overwrite": False,
            "account_id": None,
        }

        rc = cli.main(["native", "workflows", "action", "archive", "--item", "demo.json"], client=studio)
        assert rc == 0
        capsys.readouterr()
        assert calls[-1]["items"] == [{"source": "comfy", "path": "demo.json"}]

    doc_text = Path("docs/AGENT_CLI.md").read_text(encoding="utf-8")
    assert "action archive/restore/trash" in doc_text
    assert "action trash/restore/delete" not in doc_text


@pytest.mark.asyncio
async def test_p1_8_mcp_native_workflow_manage_actions_and_restore_default(monkeypatch, tmp_path):
    _setup_app(monkeypatch, tmp_path)
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "audit-test-tok", client=http_client)
        calls: list[dict[str, Any]] = []
        monkeypatch.setattr(
            studio,
            "native_workspace_workflows_action",
            lambda action, items, overwrite=False, account_id=None: (
                calls.append({"action": action, "items": items, "overwrite": overwrite, "account_id": account_id}),
                {"ok": True, "action": action, "items": items},
            )[1],
        )

        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
        tools = {t.name: t for t in await mcp.list_tools()}
        wf_schema = tools["native_workflow_manage"].inputSchema
        action_enum = wf_schema["properties"]["action"]["enum"]
        assert "archive" in action_enum
        assert "restore" in action_enum
        assert "trash" in action_enum
        assert "delete" not in action_enum

        # Omitting items & target on restore defaults source to 'archived'
        data, is_err = _parse_mcp_result(
            await mcp.call_tool("native_workflow_manage", {"action": "restore", "path": "demo.json"})
        )
        assert not is_err, data
        assert calls[-1]["action"] == "restore"
        assert calls[-1]["items"] == [{"source": "archived", "path": "demo.json"}]

        # Explicit target on restore is respected
        data, is_err = _parse_mcp_result(
            await mcp.call_tool(
                "native_workflow_manage", {"action": "restore", "path": "demo.json", "target": "comfy"}
            )
        )
        assert not is_err, data
        assert calls[-1]["items"] == [{"source": "comfy", "path": "demo.json"}]

        # Archive defaults to comfy
        data, is_err = _parse_mcp_result(
            await mcp.call_tool("native_workflow_manage", {"action": "archive", "path": "demo.json"})
        )
        assert not is_err, data
        assert calls[-1]["items"] == [{"source": "comfy", "path": "demo.json"}]

        # import / import_preset reject target='archived'
        err_imp, is_err_imp = _parse_mcp_result(
            await mcp.call_tool(
                "native_workflow_manage",
                {"action": "import", "path": "demo.json", "workflow": {"nodes": []}, "target": "archived"},
            )
        )
        assert is_err_imp is True
        assert err_imp["code"] == "CLI_INPUT"

        err_pre, is_err_pre = _parse_mcp_result(
            await mcp.call_tool(
                "native_workflow_manage",
                {"action": "import_preset", "preset_id": "demo-preset", "target": "archived"},
            )
        )
        assert is_err_pre is True
        assert err_pre["code"] == "CLI_INPUT"


# ──────────────────────────────────────────────────────────────────────────────
# [P1-9] canvas.py Omitted Optional Widget Inputs + input_order + Defaults
# ──────────────────────────────────────────────────────────────────────────────


def test_p1_9_canvas_input_order_and_omitted_optional_widget_padding():
    object_info = {
        "Producer": {
            "input": {"required": {"val": ("STRING", {"default": "x"})}},
            "output": ["STRING"],
            "output_name": ["STRING"],
        },
        "CustomSampler": {
            "input": {
                "required": {
                    "second_req": ("INT", {"default": 10}),
                    "first_req": ("STRING", {"default": "abc"}),
                    "unordered_req": ("BOOLEAN", {"default": False}),
                },
                "optional": {
                    "opt_combo": (["alpha", "beta"],),
                    "opt_seed": ("INT", {"default": 7, "control_after_generate": True}),
                    "opt_zero": ("INT", {"default": 0}),
                    "opt_late": ("FLOAT", {"default": 0.5}),
                    "opt_trailing": ("STRING", {"default": "ignored_tail"}),
                },
            },
            "input_order": {
                "required": ["first_req", "second_req"],
                "optional": ["opt_combo", "opt_seed", "opt_zero", "opt_late", "opt_trailing"],
            },
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
        },
    }

    # Omit opt_combo, opt_seed, opt_zero, and opt_trailing; provide opt_late!
    api_graph = {
        "1": {
            "class_type": "CustomSampler",
            "inputs": {
                "first_req": "hello",
                "second_req": 20,
                "unordered_req": True,
                "opt_late": 0.85,
            },
        }
    }
    res = canvas.api_graph_to_canvas(api_graph, object_info=object_info, include_note=False, seed_control="randomize")
    node = res["canvas"]["nodes"][0]
    # Expected positional alignment:
    # [0] first_req ("hello")
    # [1] second_req (20)
    # [2] unordered_req (True) -- preserved after input_order keys
    # [3] opt_combo ("alpha") -- default from COMBO list
    # [4] opt_seed (7) -- default from meta
    # [5] opt_seed control_after_generate ("randomize")
    # [6] opt_zero (0) -- falsy default preserved
    # [7] opt_late (0.85) -- exact positional index!
    # opt_trailing is omitted and has no later present widget -> not appended.
    assert node["widgets_values"] == ["hello", 20, True, "alpha", 7, "randomize", 0, 0.85]

    # Also verify alignment when the later widget is linked rather than a literal!
    api_graph_linked = {
        "1": {"class_type": "Producer", "inputs": {"val": "from_link"}},
        "2": {
            "class_type": "CustomSampler",
            "inputs": {
                "first_req": "hello",
                "second_req": 20,
                "unordered_req": False,
                "opt_late": ["1", 0],
            },
        },
    }
    res2 = canvas.api_graph_to_canvas(api_graph_linked, object_info=object_info, include_note=False)
    node2 = next(n for n in res2["canvas"]["nodes"] if n["type"] == "CustomSampler")
    assert node2["widgets_values"] == ["hello", 20, False, "alpha", 7, "fixed", 0, None]


# ──────────────────────────────────────────────────────────────────────────────
# [P1-10] canvas.py _topological_order Multi-Edge Deduplication
# ──────────────────────────────────────────────────────────────────────────────


def test_p1_10_topological_order_deduplicates_multi_edges():
    # Node 1 -> Node 2 has TWO edges (a, b); Node 4 -> Node 3 -> Node 2 is a separate dependency chain.
    # Without multi-edge deduplication, popping Node 1 decrements in_deg["2"] twice (2 -> 0)
    # and emits Node 2 before Nodes 4 and 3!
    graph = {
        "1": {"class_type": "A", "inputs": {}},
        "4": {"class_type": "D", "inputs": {}},
        "3": {"class_type": "C", "inputs": {"x": ["4", 0]}},
        "2": {"class_type": "B", "inputs": {"a": ["1", 0], "b": ["1", 1], "c": ["3", 0]}},
    }
    order = canvas._topological_order(graph)
    assert order.index("1") < order.index("2")
    assert order.index("4") < order.index("3") < order.index("2")


# ──────────────────────────────────────────────────────────────────────────────
# [P1-11] payload_guard.py Multi-List Trimming Pagination Corruption
# ──────────────────────────────────────────────────────────────────────────────


def test_p1_11_payload_guard_multi_list_preserves_primary_items_and_pagination(tmp_path):
    payload: dict[str, Any] = {
        "total": 50,
        "returned": 50,
        "offset": 0,
        "limit": 50,
        "items": [{"id": f"m-{i}", "name": f"model_{i}.safetensors", "desc": "a" * 80} for i in range(50)],
        "tasks": [{"id": f"t-{i}", "status": "completed", "msg": "b" * 80} for i in range(40)],
    }
    guarded = payload_guard.enforce_response_budget(
        payload,
        max_bytes=3000,
        tool_name="models_list",
        spill_dir=tmp_path / "spills",
    )
    assert payload_guard.serialized_size_bytes(guarded) <= 3000
    # Primary list `items` MUST NOT be zeroed out just because `tasks` was also large
    assert len(guarded["items"]) > 0
    assert guarded["total"] == 50
    assert guarded["returned"] == len(guarded["items"])
    assert guarded["has_more"] is True
    assert guarded["next_offset"] == len(guarded["items"])
    # Secondary list truncation recorded separately without clobbering pagination
    assert guarded["_tasks_truncated"] == {"total": 40, "returned": len(guarded["tasks"])}

    # When primary items already fit after trimming secondary tasks, items stays untouched!
    small_items_payload: dict[str, Any] = {
        "total": 5,
        "returned": 5,
        "offset": 0,
        "has_more": False,
        "items": [{"id": f"m-{i}"} for i in range(5)],
        "tasks": [{"id": f"t-{i}", "msg": "z" * 120} for i in range(40)],
    }
    guarded2 = payload_guard.enforce_response_budget(
        small_items_payload,
        max_bytes=3000,
        tool_name="models_list",
        spill_dir=tmp_path / "spills2",
    )
    assert payload_guard.serialized_size_bytes(guarded2) <= 3000
    assert len(guarded2["items"]) == 5
    assert guarded2["total"] == 5
    assert guarded2["returned"] == 5
    assert guarded2["has_more"] is False
    assert "next_offset" not in guarded2
    assert guarded2["_tasks_truncated"]["total"] == 40
    assert guarded2["_tasks_truncated"]["returned"] == len(guarded2["tasks"])


# ──────────────────────────────────────────────────────────────────────────────
# [P2-14] scripts/offline_browser_check.py Monitor Tab Merge
# ──────────────────────────────────────────────────────────────────────────────


def test_p2_14_offline_browser_check_uses_merged_monitor_tab():
    script = Path("scripts/offline_browser_check.py").read_text(encoding="utf-8")
    assert 'tabs = ["创作", "原生 ComfyUI", "资产", "作品", "监控", "设置"]' in script


# ──────────────────────────────────────────────────────────────────────────────
# [P2-15] client.py native_workflows_push target='warmup'
# ──────────────────────────────────────────────────────────────────────────────


def test_p2_15_native_workflows_push_respects_target_warmup(monkeypatch):
    seen_import: list[dict[str, Any]] = []
    seen_post: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_post.append(req.url.path)
        if req.url.path == "/api/gpu/native/workflows/import":
            body = json.loads(req.content.decode("utf-8"))
            seen_import.append(body)
            return httpx.Response(
                200,
                json={"data": {"mode": "offline", "source": body["target"], "path": body["path"]}, "error": None},
            )
        return httpx.Response(200, json={"data": {"workflow": {"source": "comfy", "path": "demo.json"}}, "error": None})

    http_client = httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://mockserver")
    studio = StudioClient("http://mockserver", "tok", client=http_client)
    res = studio.native_workflows_push(
        "demo.json",
        b'{"1": {"class_type": "SaveImage", "inputs": {}}}',
        target="warmup",
        refresh=False,
    )
    assert seen_post == ["/api/gpu/native/workflows/import"]
    assert seen_import and seen_import[0]["target"] == "warmup"
    assert res["source"] == "warmup"


# ──────────────────────────────────────────────────────────────────────────────
# [P2-16] Video Upload (/create/upload-video) & video_profile / image_role Summary
# ──────────────────────────────────────────────────────────────────────────────


def test_p2_16_summarize_create_schema_preserves_video_profile_and_field_flags():
    raw_schema = {
        "runnable": True,
        "format": "api",
        "source": "comfy",
        "path": "wan_i2v.json",
        "node_count": 12,
        "video_profile": {"h3_mode": "i2v", "has_load_video": True, "has_save_video": True},
        "fields": [
            {
                "key": "image_1",
                "kind": "image",
                "label": "Start Frame",
                "image_role": "image",
                "optional": False,
                "virtual": False,
            },
            {
                "key": "image_2",
                "kind": "image",
                "label": "Mask",
                "image_role": "mask",
                "optional": True,
                "virtual": False,
            },
            {
                "key": "video_3",
                "kind": "video",
                "label": "Source Clip",
                "optional": True,
                "virtual": True,
            },
        ],
        "available_inputs": [{"node_id": "1", "input_name": "x"}],
        "presets": [],
    }
    summary = service.summarize_create_schema(raw_schema)
    assert summary["video_profile"] == {"h3_mode": "i2v", "has_load_video": True, "has_save_video": True}
    assert summary["fields"][0]["image_role"] == "image"
    assert summary["fields"][0]["optional"] is False
    assert summary["fields"][0]["virtual"] is False
    assert summary["fields"][1]["image_role"] == "mask"
    assert summary["fields"][1]["optional"] is True
    assert summary["fields"][2]["optional"] is True
    assert summary["fields"][2]["virtual"] is True


def test_p2_16_client_cli_video_upload_and_create_run(monkeypatch, tmp_path, capsys):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

    requests_seen: list[tuple[str, str, bytes]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        requests_seen.append((req.method, req.url.path, req.content))
        if req.url.path == "/api/gpu/native/create/upload-video":
            return httpx.Response(
                200,
                json={"data": {"name": "clip_up.mp4", "subfolder": "vids", "type": "input"}, "error": None},
            )
        if req.url.path == "/api/gpu/native/create/submit":
            body = json.loads(req.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "data": {"source": body["source"], "path": body["path"], "items": [{"prompt_id": "vid-p-1"}]},
                    "error": None,
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    http_client = httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://mockserver")
    studio = StudioClient("http://mockserver", "tok", client=http_client)

    # Direct client file upload & asset-id upload
    up_file = studio.native_create_upload_video(file_path=clip)
    assert up_file["name"] == "clip_up.mp4"
    up_asset = studio.native_create_upload_video(studio_asset_id="native:vid-file-9")
    assert up_asset["name"] == "clip_up.mp4"
    assert json.loads(requests_seen[-1][2].decode("utf-8")) == {"studio_asset_id": "native:vid-file-9"}

    with pytest.raises(StudioClientError) as exc_info:
        studio.native_create_upload_video()
    assert exc_info.value.code == "CLI_INPUT"

    # CLI upload-video
    rc = cli.main(["create", "upload-video", "--file", str(clip)], client=studio)
    assert rc == 0
    out_up = json.loads(capsys.readouterr().out)
    assert out_up["name"] == "clip_up.mp4"

    # CLI create run --video
    rc = cli.main(
        ["create", "run", "wan.json", "--video", f"video_3={clip}", "--no-wait"],
        client=studio,
    )
    assert rc == 0
    out_run = json.loads(capsys.readouterr().out)
    assert out_run["prompt_ids"] == ["vid-p-1"]
    assert out_run["uploaded_videos"]["video_3"]["name"] == "clip_up.mp4"
    submit_body = json.loads(requests_seen[-1][2].decode("utf-8"))
    assert submit_body["values"]["video_3"] == "vids/clip_up.mp4"


@pytest.mark.asyncio
async def test_p2_16_mcp_native_create_run_supports_videos(monkeypatch, tmp_path):
    _setup_app(monkeypatch, tmp_path)
    clip = tmp_path / "src.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "audit-test-tok", client=http_client)
        captured: dict[str, Any] = {}
        monkeypatch.setattr(
            studio,
            "native_create_upload_video",
            lambda **kw: (captured.setdefault("upload_video", kw), {"name": "src_up.mp4", "subfolder": "", "type": "input"})[1],
        )
        monkeypatch.setattr(
            studio,
            "native_create_submit",
            lambda path, **kw: (
                captured.setdefault("submit", kw),
                {"path": path, "items": [{"prompt_id": "mcp-vid-1"}]},
            )[1],
        )

        mcp = create_mcp_server(client=studio, profile="generate", toolsets="generate")
        data, is_err = _parse_mcp_result(
            await mcp.call_tool(
                "native_create_run",
                {
                    "path": "wan.json",
                    "videos": {"video_3": str(clip)},
                    "wait": False,
                },
            )
        )
        assert not is_err, data
        assert captured["upload_video"]["file_path"] == str(clip)
        assert captured["submit"]["values"]["video_3"] == "src_up.mp4"
        assert data["uploaded_videos"]["video_3"]["name"] == "src_up.mp4"


# ──────────────────────────────────────────────────────────────────────────────
# [P2-17] Offline Workspace Plugin Actions CLI & MCP
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_p2_17_workspace_plugin_actions_cli_and_mcp():
    parser = cli.build_parser()
    for action in ("disable", "enable", "remove", "purge_disabled"):
        ns = parser.parse_args(["native", "workspace", "plugins", action, "ComfyUI-Foo"])
        assert ns.action == action
        assert ns.paths == ["ComfyUI-Foo"]

    for bad in ("trash", "delete", "restore"):
        with pytest.raises(SystemExit):
            parser.parse_args(["native", "workspace", "plugins", bad, "ComfyUI-Foo"])

    mcp = create_mcp_server(profile="admin", toolsets="all")
    tools = {t.name: t for t in await mcp.list_tools()}
    prop = tools["native_control"].inputSchema["properties"]["plugin_action"]
    # Nullable Literal emits anyOf containing an enum
    enums = [branch["enum"] for branch in prop.get("anyOf", []) if isinstance(branch, dict) and "enum" in branch]
    if "enum" in prop:
        enums.append(prop["enum"])
    assert enums and set(enums[0]) == {"disable", "enable", "remove", "purge_disabled"}


# ──────────────────────────────────────────────────────────────────────────────
# [P2-18] payload_guard.py Step 3 Budget Cap & MCP _err() Config Forwarding
# ──────────────────────────────────────────────────────────────────────────────


def test_p2_18_payload_guard_step3_respects_budget_with_long_keys(tmp_path):
    big_keys_payload = {f"node_{i:02d}_" + ("k" * 112): {"blob": "v" * 200} for i in range(40)}
    guarded = payload_guard.enforce_response_budget(
        big_keys_payload,
        max_bytes=2048,
        tool_name="native_diagnose",
        spill_dir=tmp_path / "spills",
    )
    assert payload_guard.serialized_size_bytes(guarded) <= 2048
    assert guarded["omitted_top_level_key_count"] == 40
    for sample_key in guarded.get("omitted_top_level_keys_sample", []):
        assert len(sample_key) <= 64


@pytest.mark.asyncio
async def test_p2_18_mcp_err_forwards_budget_and_spill_dir(monkeypatch, tmp_path):
    _setup_app(monkeypatch, tmp_path)
    custom_spill = tmp_path / "custom-err-spills"

    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "audit-test-tok", client=http_client)

        def _boom(*args, **kwargs):
            raise StudioClientError(
                "huge failure",
                code="HUGE_ERR",
                detail={"trace": "x" * 10_000, "extra": [{"k": "y" * 200} for _ in range(30)]},
            )

        monkeypatch.setattr(studio, "health", _boom)

        mcp = create_mcp_server(
            client=studio,
            profile="readonly",
            toolsets="generate",
            max_response_bytes=2048,
            spill_dir=custom_spill,
        )
        data, is_err = _parse_mcp_result(await mcp.call_tool("studio_status", {}))
        assert is_err is True
        assert data["ok"] is False
        assert data["code"] == "HUGE_ERR"
        assert "_payload_guard" in data
        assert payload_guard.serialized_size_bytes(data) <= 2048
        spill_path = Path(data["_payload_guard"]["full_output_path"])
        assert spill_path.is_file()
        assert spill_path.parent == custom_spill.resolve()


# ──────────────────────────────────────────────────────────────────────────────
# [P2-19] prefs_patch account_id Forwarding (CLI & MCP)
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_p2_19_prefs_patch_forwards_account_id_in_cli_and_mcp(monkeypatch, tmp_path, capsys):
    _setup_app(monkeypatch, tmp_path)
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "audit-test-tok", client=http_client)
        seen_patches: list[dict[str, Any]] = []
        monkeypatch.setattr(
            studio,
            "native_workflow_prefs_patch",
            lambda payload: (seen_patches.append(dict(payload)), {"ok": True, "received": payload})[1],
        )

        # CLI: merges --account-id when absent
        rc = cli.main(
            ["native", "workflows", "prefs", "patch", "--json", '{"items": {}}', "--account-id", "acc-9"],
            client=studio,
        )
        assert rc == 0
        capsys.readouterr()
        assert seen_patches[-1] == {"items": {}, "account_id": "acc-9"}

        # CLI: preserves explicit account_id inside JSON
        rc = cli.main(
            [
                "native",
                "workflows",
                "prefs",
                "patch",
                "--json",
                '{"items": {}, "account_id": "acc-explicit"}',
                "--account-id",
                "acc-9",
            ],
            client=studio,
        )
        assert rc == 0
        capsys.readouterr()
        assert seen_patches[-1] == {"items": {}, "account_id": "acc-explicit"}

        # MCP: merges account_id into shallow copy when absent
        mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
        caller_patch = {"items": {"comfy:demo.json": {"favorite": True}}}
        data, is_err = _parse_mcp_result(
            await mcp.call_tool(
                "native_workflow_manage",
                {"action": "prefs_patch", "prefs_patch": caller_patch, "account_id": "acc-mcp"},
            )
        )
        assert not is_err, data
        assert seen_patches[-1]["account_id"] == "acc-mcp"
        assert "account_id" not in caller_patch

        # MCP: preserves explicit account_id in prefs_patch
        data2, is_err2 = _parse_mcp_result(
            await mcp.call_tool(
                "native_workflow_manage",
                {
                    "action": "prefs_patch",
                    "prefs_patch": {"items": {}, "account_id": "acc-keep"},
                    "account_id": "acc-mcp",
                },
            )
        )
        assert not is_err2, data2
        assert seen_patches[-1]["account_id"] == "acc-keep"
