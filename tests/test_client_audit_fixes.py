"""Regression tests for Client, CLI, MCP, Canvas, Payload Guard, and Verification Script P1 + P2 audit fixes."""

from __future__ import annotations

import json
import re
import shlex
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


def test_p1_8_cli_workflow_actions(monkeypatch, tmp_path, capsys):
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


def test_cli_quick_reference_examples_parse():
    parser = cli.build_parser()
    doc = Path("docs/AGENT_CLI.md").read_text(encoding="utf-8")
    actions = set()
    table = doc.split("## 3. 常用命令速查", 1)[1].split("\n## ", 1)[0]
    for row in table.splitlines():
        if not row.startswith("|"):
            continue
        for example in re.findall(r"`([^`]+)`", row):
            args = parser.parse_args(shlex.split(example))
            if getattr(args, "native_workflows_cmd", None) == "action":
                actions.add(args.action)
    assert actions == {"archive", "restore", "trash"}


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


# ──────────────────────────────────────────────────────────────────────────────
# [Audit P0-1] native_restart(wait=True) Backend Keys ("restart" & "restart_id")
# ──────────────────────────────────────────────────────────────────────────────


def test_audit_p0_native_restart_polls_real_backend_keys_and_legacy_fallback():
    polls = {"n": 0}

    def _real_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/gpu/native/restart" and req.method == "POST":
            return httpx.Response(202, json={"error": None, "data": {"restart_id": "rst-real-42"}})
        if req.url.path == "/api/gpu/native/status":
            polls["n"] += 1
            if polls["n"] == 1:
                # Stale older restart entry must be ignored until restart_id matches
                return httpx.Response(
                    200,
                    json={"error": None, "data": {"instance_id": "inst-1", "restart": {"restart_id": "rst-old", "phase": "succeeded"}}},
                )
            phase = "restarting" if polls["n"] == 2 else "succeeded"
            return httpx.Response(
                200,
                json={"error": None, "data": {"instance_id": "inst-1", "restart": {"restart_id": "rst-real-42", "phase": phase}}},
            )
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_real_handler)) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        res = studio.native_restart(instance_id="inst-1", wait=True, timeout=5.0, poll_interval=0.01)
        assert polls["n"] == 3
        assert res["phase"] == "succeeded"
        assert res["final_restart"]["restart_id"] == "rst-real-42"

    # Legacy fallback ("native_restart" / "id") remains supported
    def _legacy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/gpu/native/restart":
            return httpx.Response(202, json={"error": None, "data": {"id": "rst-leg-1"}})
        if req.url.path == "/api/gpu/native/status":
            return httpx.Response(
                200,
                json={"error": None, "data": {"instance_id": "inst-1", "native_restart": {"id": "rst-leg-1", "phase": "succeeded"}}},
            )
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_legacy_handler)) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        res = studio.native_restart(instance_id="inst-1", wait=True, timeout=5.0, poll_interval=0.01)
        assert res["phase"] == "succeeded"
        assert res["final_restart"]["id"] == "rst-leg-1"


# ──────────────────────────────────────────────────────────────────────────────
# [Audit P0-2] on_progress Structured Dict with REAL CLI & MCP Callbacks
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_audit_p0_on_progress_structured_dict_with_real_cli_and_mcp_callbacks(capsys):
    import anyio
    from colab_studio_client import mcp_server

    def _make_handler():
        st = {"plug": 0, "post": 0, "status": 0, "mgr": 0}

        def _handler(req: httpx.Request) -> httpx.Response:
            p = req.url.path
            if p == "/api/gpu/native/plugins":
                st["plug"] += 1
                return httpx.Response(200, json={"error": None, "data": {"durable": st["plug"] >= 2, "offline": False}})
            if p == "/api/gpu/native/restart":
                st["post"] += 1
                if st["post"] == 1:
                    return httpx.Response(409, json={"error": {"code": "NATIVE_BUSY", "message": "syncing plugins"}})
                return httpx.Response(202, json={"error": None, "data": {"restart_id": "rst-prog-1"}})
            if p == "/api/gpu/native/status":
                st["status"] += 1
                phase = "restarting" if st["status"] == 1 else "succeeded"
                return httpx.Response(
                    200,
                    json={"error": None, "data": {"instance_id": "inst-9", "restart": {"restart_id": "rst-prog-1", "phase": phase}}},
                )
            if p == "/comfy/native/v2/manager/queue/task":
                return httpx.Response(200, json={"queued": True})
            if p == "/comfy/native/v2/manager/queue/start":
                return httpx.Response(200, json={"started": True})
            if p == "/comfy/native/v2/manager/queue/status":
                st["mgr"] += 1
                if st["mgr"] == 1:
                    return httpx.Response(200, json={"is_processing": True, "total_count": 2, "done_count": 1})
                return httpx.Response(200, json={"is_processing": False, "total_count": 2, "done_count": 2})
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

        return _handler

    # 1. Real CLI _make_native_run_logger
    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_make_handler())) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        res = studio.native_restart(
            instance_id="inst-9",
            wait=True,
            wait_for_plugins_durable=True,
            timeout=5.0,
            poll_interval=0.01,
            on_progress=cli._make_native_run_logger("native-restart"),
        )
        assert res["phase"] == "succeeded"
        mgr_res = studio.native_manager_plugin_task(
            "install",
            "comfyui-impact-pack",
            wait=True,
            timeout=5.0,
            poll_interval=0.01,
            on_progress=cli._make_native_run_logger("native-manager"),
        )
        assert mgr_res["queue_status"]["done_count"] == 2
        err_out = capsys.readouterr().err
        assert "plugins_durable" in err_out
        assert "restart_busy" in err_out
        assert "restart:succeeded" in err_out
        assert "manager:install" in err_out

    # 2. Real MCP _make_progress_callback with dummy async Context
    recorded: list[tuple[float, Any, str]] = []

    class _DummyCtx:
        async def report_progress(self, progress: float, total: float | None = None, message: str | None = None) -> None:
            recorded.append((progress, total, message or ""))

    dummy_ctx = _DummyCtx()
    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_make_handler())) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        restart_cb = mcp_server._make_progress_callback(dummy_ctx, "native:restart")
        mgr_cb = mcp_server._make_progress_callback(dummy_ctx, "native:plugin_install")
        res_mcp = await anyio.to_thread.run_sync(
            lambda: studio.native_restart(
                instance_id="inst-9",
                wait=True,
                wait_for_plugins_durable=True,
                timeout=5.0,
                poll_interval=0.01,
                on_progress=restart_cb,
            )
        )
        assert res_mcp["phase"] == "succeeded"
        mgr_mcp = await anyio.to_thread.run_sync(
            lambda: studio.native_manager_plugin_task(
                "install",
                "comfyui-impact-pack",
                wait=True,
                timeout=5.0,
                poll_interval=0.01,
                on_progress=mgr_cb,
            )
        )
        assert mgr_mcp["queue_status"]["done_count"] == 2

    messages = [m for _, _, m in recorded]
    assert any("plugins_durable" in m for m in messages), messages
    assert any("restart_busy" in m for m in messages), messages
    assert any("restart:succeeded" in m for m in messages), messages
    assert any("manager:install" in m and "done=1" in m for m in messages), messages
    assert any("manager:install" in m and "done=2" in m for m in messages), messages


# ──────────────────────────────────────────────────────────────────────────────
# [Audit P1-3] native_workflows_push Must NOT Swallow 409 Conflicts
# ──────────────────────────────────────────────────────────────────────────────


def test_audit_p1_native_workflows_push_conflict_and_offline_fallback():
    raw_wf = b'{"1": {"class_type": "SaveImage", "inputs": {}}}'

    # 1. 409 NATIVE_WORKFLOW_EXISTS on online POST must raise immediately without falling back to /import
    seen_exists: list[str] = []

    def _exists_handler(req: httpx.Request) -> httpx.Response:
        seen_exists.append(req.url.path)
        return httpx.Response(409, json={"error": {"code": "NATIVE_WORKFLOW_EXISTS", "message": "already exists"}})

    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_exists_handler)) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        with pytest.raises(StudioClientError) as exc_info:
            studio.native_workflows_push("demo.json", raw_wf, overwrite=False, refresh=False)
        assert exc_info.value.code == "NATIVE_WORKFLOW_EXISTS"
        assert exc_info.value.status_code == 409
        assert seen_exists == ["/api/gpu/native/workflows"]

    # 2. 409 WORKFLOW_CONFLICT on primary /import branch must raise once (no retry)
    seen_conflict: list[str] = []

    def _conflict_handler(req: httpx.Request) -> httpx.Response:
        seen_conflict.append(req.url.path)
        return httpx.Response(409, json={"error": {"code": "WORKFLOW_CONFLICT", "message": "conflict"}})

    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_conflict_handler)) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        with pytest.raises(StudioClientError) as exc_info:
            studio.native_workflows_push("demo.json", raw_wf, target="warmup", overwrite=False, refresh=False)
        assert exc_info.value.code == "WORKFLOW_CONFLICT"
        assert seen_conflict == ["/api/gpu/native/workflows/import"]

    # 3. NATIVE_NOT_LOCAL (409) and 503 MUST still fall back to /api/gpu/native/workflows/import
    for status_code, err_code in ((409, "NATIVE_NOT_LOCAL"), (503, "NATIVE_NOT_READY")):
        seen_fb: list[str] = []

        def _fb_handler(req: httpx.Request, sc=status_code, ec=err_code) -> httpx.Response:
            seen_fb.append(req.url.path)
            if req.url.path == "/api/gpu/native/workflows":
                return httpx.Response(sc, json={"error": {"code": ec, "message": "offline"}})
            if req.url.path == "/api/gpu/native/workflows/import":
                return httpx.Response(
                    200,
                    json={"error": None, "data": {"mode": "offline", "source": "comfy", "path": "demo.json"}},
                )
            if req.url.path.startswith("/comfy/native/userdata/"):
                return httpx.Response(200, content=raw_wf, headers={"Content-Type": "application/json"})
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

        with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_fb_handler)) as http:
            studio = StudioClient("http://mockserver", "tok", client=http)
            res = studio.native_workflows_push("demo.json", raw_wf, overwrite=False, refresh=False)
            assert res["via"] == "import:offline"
            assert seen_fb[:2] == ["/api/gpu/native/workflows", "/api/gpu/native/workflows/import"]


# ──────────────────────────────────────────────────────────────────────────────
# [Audit P1-4] Workspace Overview Summary & Offline Categories
# ──────────────────────────────────────────────────────────────────────────────


def test_audit_p1_workspace_overview_summary_and_offline_categories():
    real_overview = {
        "drive_connected": True,
        "drive_account_id": "acc-drive-1",
        "drive_account_alias": "Main Drive",
        "offline_writable": True,
        "lock_reason": None,
        "cached_at": 1733800000.5,
        "cache_source": "memory",
        "cache_stale": False,
        "cache_refreshing": False,
        "workflow_categories": ["Illustrious", "Video"],
        "plugin_state": {
            "head_generation": "gen-5",
            "pending_generation": None,
            "effective_generation": "gen-5",
            "has_pending_offline_changes": False,
        },
        "workflows": {
            "active": [{"source": "comfy", "path": "demo.json", "display_name": "Demo", "category": "Illustrious"}],
            "warmup": [{"source": "warmup", "path": "demo.api.json"}],
            "archived": [],
        },
        "plugins": {
            "active": [{"path": "ComfyUI-Impact-Pack", "archive_size_bytes": 1024}],
            "disabled": [{"path": "ComfyUI-Disabled"}],
            "history": [{"generation": "gen-5"}, {"generation": "gen-4"}],
            "total_active_archive_bytes": 1024,
            "total_active_import_seconds": 3.25,
        },
        "env_caches": {
            "oversized_threshold_bytes": 1_000_000_000,
            "current_schema": 3,
            "total_bytes": 524_288_000,
            "items": [
                {
                    "key": "native-env-v3-cu124",
                    "schema": 3,
                    "size_bytes": 524_288_000,
                    "created_at": 1733799000.0,
                    "complete": True,
                    "flags": [],
                    "gpu_tag": "L4",
                    "file_ids": ["f1", "f2"],
                }
            ],
        },
        "orphan_objects": {"orphan_count": 0, "orphan_bytes": 0},
    }

    summary = service.summarize_workspace_overview(real_overview, full=False)
    assert summary["drive_connected"] is True
    assert summary["offline_writable"] is True
    assert summary["cached_at"] == 1733800000.5
    assert summary["cache_source"] == "memory"
    assert summary["cache_stale"] is False
    assert summary["workflow_categories"] == ["Illustrious", "Video"]
    assert summary["plugin_state"]["effective_generation"] == "gen-5"
    assert summary["plugins"]["active"] == 1
    assert summary["plugins"]["disabled"] == 1
    assert summary["plugins"]["history"] == 2
    assert summary["plugins"]["total_active_archive_bytes"] == 1024
    assert summary["env_caches"]["total_bytes"] == 524_288_000
    assert summary["env_caches"]["count"] == 1
    assert summary["env_caches"]["items"][0]["key"] == "native-env-v3-cu124"
    assert summary["env_caches"]["items"][0]["size_bytes"] == 524_288_000
    assert "file_ids" not in summary["env_caches"]["items"][0]

    # Legacy list env_caches + legacy categories still work
    legacy_summary = service.summarize_workspace_overview(
        {"categories": ["Legacy"], "env_caches": [{"key": "k1", "size": 10, "updated_at": 1, "extra": "drop"}]},
        full=False,
    )
    assert legacy_summary["workflow_categories"] == ["Legacy"]
    assert legacy_summary["categories"] == ["Legacy"]
    assert legacy_summary["env_caches"] == [{"key": "k1", "size": 10, "updated_at": 1}]

    # StudioClient.native_workflows_list(offline=True) extracts workflow_categories
    def _ov_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/gpu/native/workspace/overview":
            return httpx.Response(200, json={"error": None, "data": real_overview})
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_ov_handler)) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        listed = studio.native_workflows_list(offline=True)
        assert listed["via"] == "workspace_offline"
        assert listed["categories"] == ["Illustrious", "Video"]
        assert listed["drive_account_id"] == "acc-drive-1"


# ──────────────────────────────────────────────────────────────────────────────
# [Audit P2-6] CLI BrokenPipeError Flush/FD-Close, Restart Exit Code & Civitai.red
# ──────────────────────────────────────────────────────────────────────────────


def test_audit_p2_cli_broken_pipe_restart_exit_code_and_civitai_red_search(monkeypatch, capsys):
    # 1. BrokenPipeError inside error handler + safe devnull close when fileno() raises OSError
    opened_fds: list[int] = []
    closed_fds: list[int] = []
    monkeypatch.setattr(cli.os, "open", lambda *_a, **_kw: (opened_fds.append(99), 99)[1])
    monkeypatch.setattr(cli.os, "close", lambda fd: closed_fds.append(fd))

    class _FakeStdout:
        def fileno(self) -> int:
            raise OSError("no fileno")

    monkeypatch.setattr(cli.sys, "stdout", _FakeStdout())
    monkeypatch.setattr(cli, "_emit", lambda *_a, **_kw: (_ for _ in ()).throw(BrokenPipeError("pipe closed")))
    rc = cli.main(["models", "search"])  # raises StudioClientError -> _emit in except -> BrokenPipeError
    assert rc == 0
    assert opened_fds == [99]
    assert closed_fds == [99]
    monkeypatch.undo()

    # 2. ccs native restart --wait returns exit code 1 on phase=="failed", 0 on "succeeded"
    # 3. ccs models search forwards source=civitai_red, include_civitai_red=true, base_model=...
    search_params: list[dict[str, str]] = []
    restart_phase = {"val": "failed"}

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/gpu/native/restart":
            return httpx.Response(202, json={"error": None, "data": {"restart_id": "rst-exit"}})
        if req.url.path == "/api/gpu/native/status":
            return httpx.Response(
                200,
                json={"error": None, "data": {"instance_id": "inst-1", "restart": {"restart_id": "rst-exit", "phase": restart_phase["val"]}}},
            )
        if req.url.path == "/api/gpu/model-library/search":
            search_params.append(dict(req.url.params))
            return httpx.Response(200, json={"error": None, "data": {"items": [], "total": 0}})
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_handler)) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        rc_fail = cli.main(["native", "restart", "--instance-id", "inst-1", "--wait", "--timeout", "5"], client=studio)
        assert rc_fail == 1
        assert json.loads(capsys.readouterr().out)["phase"] == "failed"

        restart_phase["val"] = "succeeded"
        rc_ok = cli.main(["native", "restart", "--instance-id", "inst-1", "--wait", "--timeout", "5"], client=studio)
        assert rc_ok == 0
        assert json.loads(capsys.readouterr().out)["phase"] == "succeeded"

        rc_search = cli.main(
            [
                "models",
                "search",
                "anime",
                "--source",
                "civitai_red",
                "--include-civitai-red",
                "--base-model",
                "Illustrious",
            ],
            client=studio,
        )
        assert rc_search == 0
        capsys.readouterr()
        assert search_params == [
            {
                "q": "anime",
                "include_nsfw": "true",
                "include_civitai_red": "true",
                "source": "civitai_red",
                "base_model": "Illustrious",
                "limit": "20",
            }
        ]


# ──────────────────────────────────────────────────────────────────────────────
# [Audit P2-7] canvas.py COMFY_AUTOGROW_V3 Widget Primitives & Dangling Link
# ──────────────────────────────────────────────────────────────────────────────


def test_audit_p2_canvas_autogrow_widget_primitives_and_dangling_widget_link():
    object_info = {
        "MultiPromptNode": {
            "input": {
                "required": {
                    "prefix": ["STRING", {"default": "p"}],
                    "texts": [
                        "COMFY_AUTOGROW_V3",
                        {
                            "template": {
                                "input": ["STRING", {"default": ""}],
                                "prefix": "text",
                                "min": 1,
                                "max": 8,
                            }
                        },
                    ],
                    "forced_texts": [
                        "COMFY_AUTOGROW_V3",
                        {
                            "template": {
                                "input": ["STRING", {"forceInput": True}],
                                "prefix": "link",
                                "min": 1,
                                "max": 4,
                            }
                        },
                    ],
                },
            },
            "input_order": {"required": ["prefix", "texts", "forced_texts"]},
            "output": ["STRING"],
            "output_name": ["STRING"],
        },
        "WidgetTarget": {
            "input": {
                "required": {
                    "first": ["INT", {"default": 10}],
                    "broken_widget": ["INT", {"default": 42}],
                    "after": ["STRING", {"default": "ok"}],
                }
            },
            "input_order": {"required": ["first", "broken_widget", "after"]},
            "output": ["STRING"],
            "output_name": ["STRING"],
        },
    }

    api_graph = {
        "1": {
            "class_type": "MultiPromptNode",
            "inputs": {
                "prefix": "style:",
                "texts.text0": "hello",
                "texts.text1": "world",
            },
        },
        "2": {
            "class_type": "WidgetTarget",
            "inputs": {
                "first": 7,
                "broken_widget": ["999", 0],  # dangling link to non-existent node 999
                "after": "kept",
            },
        },
    }

    res = canvas.api_graph_to_canvas(api_graph, object_info=object_info, include_note=False)
    by_type = {n["type"]: n for n in res["canvas"]["nodes"]}

    # 1. Primitive autogrow slots preserve scalar values in widgets_values; forceInput stays link-only
    mp = by_type["MultiPromptNode"]
    assert mp["widgets_values"] == ["style:", "hello", "world"]
    assert mp["inputs"] == [
        {"name": "forced_texts.link0", "label": "link0", "type": "STRING", "shape": 7, "link": None}
    ]

    # 2. Dangling widget link must NOT leak ["999", 0] into widgets_values
    wt = by_type["WidgetTarget"]
    assert wt["widgets_values"] == [7, 42, "kept"]
    assert ["999", 0] not in wt["widgets_values"]
    assert wt["inputs"] == [
        {"name": "broken_widget", "type": "INT", "link": None, "widget": {"name": "broken_widget"}}
    ]


# ──────────────────────────────────────────────────────────────────────────────
# [Audit P2-8] payload_guard.py No Overwrite, O(N) Performance & Pretty Budget
# ──────────────────────────────────────────────────────────────────────────────


def test_audit_p2_payload_guard_overwrite_perf_and_pretty_small_budget(tmp_path):
    import time

    # 1. Pre-existing "_payload_guard" key cannot overwrite real guard metadata
    data_with_fake = {
        "_payload_guard": {"truncated": False, "fake": True},
        "ok": True,
        "blob": "x" * 5000,
    }
    guarded_fake = payload_guard.enforce_response_budget(
        data_with_fake,
        max_bytes=2048,
        tool_name="test_tool",
        spill_dir=tmp_path / "spills1",
    )
    assert guarded_fake["_payload_guard"]["truncated"] is True
    assert "fake" not in guarded_fake["_payload_guard"]
    assert payload_guard.serialized_size_bytes(guarded_fake) <= 2048

    # 2. 500-key dict completes quickly (no O(N^2) serialization blowup)
    big_500 = {f"NodeClass_{i:04d}": {"input": {"required": {"x": ["INT", {"default": i}] * 1}}, "desc": "d" * 120} for i in range(500)}
    t0 = time.perf_counter()
    guarded_500 = payload_guard.enforce_response_budget(
        big_500,
        max_bytes=4096,
        tool_name="native_diagnose",
        spill_dir=tmp_path / "spills2",
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"500-key guard took too long: {elapsed:.3f}s"
    assert payload_guard.serialized_size_bytes(guarded_500) <= 4096
    assert guarded_500["_payload_guard"]["truncated"] is True

    # 3. pretty=True with budget=2048 and trimmed lists stays strictly <= 2048 bytes
    pretty_payload = {
        "ok": True,
        "total": 20,
        "items": [{"id": f"item-{i}", "name": f"workflow-{i}.json", "desc": "z" * 120} for i in range(20)],
        "tasks": [{"id": f"task-{i}", "log": "t" * 100} for i in range(15)],
    }
    guarded_pretty = payload_guard.enforce_response_budget(
        pretty_payload,
        max_bytes=2048,
        tool_name="models_list",
        pretty=True,
        spill_dir=tmp_path / "spills_with_a_longer_directory_name_for_budget_check",
    )
    actual_bytes = payload_guard.serialized_size_bytes(guarded_pretty, pretty=True)
    assert actual_bytes <= 2048, f"pretty payload overflowed budget: {actual_bytes} > 2048"
    assert guarded_pretty["_payload_guard"]["returned_bytes"] == actual_bytes


# ──────────────────────────────────────────────────────────────────────────────
# [Audit P2-9] native_manager_plugin_task Queue Start Fallback & Grace Period
# ──────────────────────────────────────────────────────────────────────────────


def test_audit_p2_native_manager_plugin_task_queue_start_and_grace():
    # 1. /v2/manager/queue/start 404 falls back to /manager/queue/start, and waits past initial empty polls
    calls: list[str] = []
    status_polls = {"n": 0}

    def _fallback_handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        if req.url.path == "/comfy/native/v2/manager/queue/task":
            return httpx.Response(200, json={"queued": True})
        if req.url.path == "/comfy/native/v2/manager/queue/start":
            return httpx.Response(404, json={"error": "not found"})
        if req.url.path == "/comfy/native/manager/queue/start":
            return httpx.Response(200, json={"started": True})
        if req.url.path == "/comfy/native/v2/manager/queue/status":
            status_polls["n"] += 1
            if status_polls["n"] <= 2:
                # Worker hasn't picked up the task yet -> must NOT exit prematurely on poll 1!
                return httpx.Response(200, json={"is_processing": False, "total_count": 0, "done_count": 0})
            if status_polls["n"] == 3:
                return httpx.Response(200, json={"is_processing": True, "total_count": 1, "done_count": 0})
            return httpx.Response(200, json={"is_processing": False, "total_count": 1, "done_count": 1})
        return httpx.Response(404, json={"error": "unexpected"})

    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_fallback_handler)) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        res = studio.native_manager_plugin_task("install", "ComfyUI-Foo", wait=True, timeout=5.0, poll_interval=0.01)
        assert "/comfy/native/v2/manager/queue/start" in calls
        assert "/comfy/native/manager/queue/start" in calls
        assert status_polls["n"] == 4
        assert res["queue_status"]["done_count"] == 1

    # 2. Both queue/start endpoints failing raises StudioClientError instead of silently swallowing
    def _both_fail_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/comfy/native/v2/manager/queue/task":
            return httpx.Response(200, json={"queued": True})
        return httpx.Response(404, json={"error": "missing"})

    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_both_fail_handler)) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        with pytest.raises(StudioClientError):
            studio.native_manager_plugin_task("install", "ComfyUI-Foo", wait=False)

    # 3. Non-404/405 failure on /v2/manager/queue/start raises immediately without fallback
    def _server_err_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/comfy/native/v2/manager/queue/task":
            return httpx.Response(200, json={"queued": True})
        if req.url.path == "/comfy/native/v2/manager/queue/start":
            return httpx.Response(503, json={"error": {"code": "NATIVE_NOT_READY", "message": "down"}})
        return httpx.Response(200, json={"started": True})

    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_server_err_handler)) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        with pytest.raises(StudioClientError) as exc_info:
            studio.native_manager_plugin_task("install", "ComfyUI-Foo", wait=False)
        assert exc_info.value.status_code == 503

    # 4. Permanently empty queue returns cleanly after grace polls (does not hang until timeout)
    grace_polls = {"n": 0}

    def _empty_grace_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/comfy/native/v2/manager/queue/task":
            return httpx.Response(200, json={"queued": True})
        if req.url.path == "/comfy/native/v2/manager/queue/start":
            return httpx.Response(200, json={"started": True})
        if req.url.path == "/comfy/native/v2/manager/queue/status":
            grace_polls["n"] += 1
            return httpx.Response(200, json={"is_processing": False, "total_count": 0, "done_count": 0})
        return httpx.Response(404, json={"error": "unexpected"})

    with httpx.Client(base_url="http://mockserver", transport=httpx.MockTransport(_empty_grace_handler)) as http:
        studio = StudioClient("http://mockserver", "tok", client=http)
        res_empty = studio.native_manager_plugin_task("install", "ComfyUI-Foo", wait=True, timeout=5.0, poll_interval=0.01)
        assert grace_polls["n"] == 3
        assert res_empty["queue_status"]["total_count"] == 0
