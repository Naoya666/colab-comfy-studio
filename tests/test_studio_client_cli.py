"""Comprehensive regression tests for `colab_studio_client` CLI (`ccs`), payload guard, and canvas converter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.agent_client import StudioClient
from app.config import settings
from app.db import Store
from app.main import app
from colab_studio_client import canvas, cli, payload_guard, service
from fastapi.testclient import TestClient


def _setup_app(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("STUDIO_OFFLINE_TEST", "1")
    monkeypatch.setattr(settings, "studio_api_token", "cli-test-tok")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    monkeypatch.setattr(app.state, "store", store, raising=False)
    return store


def test_cli_parser_covers_all_v2_subcommands():
    parser = cli.build_parser()

    ns_create = parser.parse_args([
        "create", "run", "demo.json",
        "--source", "comfy",
        "--set", "positive=hello world",
        "--set", "steps=20",
        "--set", "cfg=7.5",
        "--image", "image=native:file-1",
        "--batch", "2",
        "--randomize-seed",
        "--prep",
        "--no-wait",
    ])
    assert ns_create.command == "create"
    assert ns_create.create_cmd == "run"
    assert ns_create.batch == 2
    assert ns_create.randomize_seed is True
    assert ns_create.prep is True
    assert service.parse_key_value_overrides(ns_create.overrides) == {
        "positive": "hello world",
        "steps": 20,
        "cfg": 7.5,
    }

    ns_gal = parser.parse_args([
        "gallery", "--q", "castle", "--limit", "15", "--offset", "30",
        "--start-date", "2026-12-01", "--end-date", "2026-12-09",
        "--origin", "create,comfy", "--favorite", "only", "--media-type", "image", "--refresh",
    ])
    assert ns_gal.offset == 30
    assert ns_gal.start_date == "2026-12-01"
    assert ns_gal.origin == "create,comfy"
    assert ns_gal.favorite == "only"

    ns_gwf = parser.parse_args(["gen", "workflow", "native:abc123", "-o", "out.json"])
    assert ns_gwf.gen_cmd == "workflow"
    assert ns_gwf.asset_id == "native:abc123"

    ns_pre = parser.parse_args(["native", "presets", "import", "illustrious-sdxl-inpaint", "--overwrite"])
    assert ns_pre.native_cmd == "presets"
    assert ns_pre.native_presets_cmd == "import"
    assert ns_pre.preset_id == "illustrious-sdxl-inpaint"

    ns_bind = parser.parse_args([
        "native", "workflows", "bind-api", "demo.json", "--from-output", "native:file-9", "--set-cover-if-empty",
    ])
    assert ns_bind.native_workflows_cmd == "bind-api"
    assert ns_bind.from_output == "native:file-9"
    assert ns_bind.set_cover_if_empty is True

    ns_keys = parser.parse_args(["native-api", "keys", "create", "--name", "my-st", "--mode", "trusted", "--auto-start"])
    assert ns_keys.native_api_cmd == "keys"
    assert ns_keys.native_api_keys_cmd == "create"
    assert ns_keys.auto_start is True

    ns_stor = parser.parse_args(["native", "storage", "cleanup", "--clean-temp", "--clean-partials"])
    assert ns_stor.native_cmd == "storage"
    assert ns_stor.clean_temp is True

    ns_rev = parser.parse_args([
        "reverse", "run", "--asset-id", "native:file-1",
        "--provider", "llm_api", "--llm-provider-id", "p1", "--llm-preset-id", "builtin:reverse_default",
    ])
    assert ns_rev.model_key is None
    assert ns_rev.llm_provider_id == "p1"
    assert ns_rev.llm_preset_id == "builtin:reverse_default"


def test_cli_end_to_end_presets_and_api_keys_real_backend(monkeypatch, tmp_path, capsys):
    _setup_app(monkeypatch, tmp_path)
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "cli-test-tok", client=http_client)

        rc = cli.main(["native", "presets", "list"], client=studio)
        assert rc == 0
        presets_out = json.loads(capsys.readouterr().out)
        assert presets_out["total"] >= 11
        assert any(p["id"] == "illustrious-sdxl-inpaint" for p in presets_out["presets"])

        rc = cli.main(["native-api", "keys", "create", "--name", "cli-key", "--mode", "trusted"], client=studio)
        assert rc == 0
        created = json.loads(capsys.readouterr().out)
        assert created["token"].startswith("nca_")
        key_id = created["id"]

        rc = cli.main(["native-api", "keys", "update", key_id, "--auto-start"], client=studio)
        assert rc == 0
        updated = json.loads(capsys.readouterr().out)
        assert updated["auto_start"] is True

        rc = cli.main(["native-api", "keys", "revoke", key_id], client=studio)
        assert rc == 0
        revoked = json.loads(capsys.readouterr().out)
        assert revoked.get("revoked_at")


def test_cli_offline_workflow_list_and_pull_fallback(monkeypatch, tmp_path, capsys):
    _setup_app(monkeypatch, tmp_path)
    with TestClient(app) as http_client:
        studio = StudioClient("http://testserver", "cli-test-tok", client=http_client)

        monkeypatch.setattr(
            studio,
            "native_workspace_overview",
            lambda refresh=False, keep_history=None, account_id=None: {
                "drive_account_id": "acc-1",
                "categories": ["Anime"],
                "workflows": {
                    "active": [{"source": "comfy", "path": "demo.json", "display_name": "Demo", "bound_api_path": "demo.json"}],
                    "warmup": [{"source": "warmup", "path": "demo.json"}],
                },
            },
        )
        monkeypatch.setattr(
            studio,
            "native_workflow_content",
            lambda path, source="comfy", account_id=None: {
                "source": source,
                "path": path,
                "source_origin": "drive_cache",
                "workflow": {"nodes": [], "links": []},
            },
        )

        # Native ComfyUI is offline -> list & pull seamlessly fall back to Drive workspace/content!
        rc = cli.main(["native", "workflows", "list"], client=studio)
        assert rc == 0
        listed = json.loads(capsys.readouterr().out)
        assert listed["via"] == "workspace_offline"
        assert len(listed["workflows"]) == 2

        out_wf = tmp_path / "pulled.json"
        rc = cli.main(["native", "workflows", "pull", "demo.json", "-o", str(out_wf)], client=studio)
        assert rc == 0
        pulled = json.loads(capsys.readouterr().out)
        assert pulled["via"] == "drive_cache"
        assert json.loads(out_wf.read_text(encoding="utf-8")) == {"nodes": [], "links": []}


def test_payload_guard_spills_oversized_response_and_canvas_converts_api_graph(tmp_path):
    big_payload: dict[str, Any] = {
        "items": [{"id": f"item-{i}", "text": "x" * 200} for i in range(80)],
    }
    guarded = payload_guard.enforce_response_budget(
        big_payload,
        max_bytes=2000,
        tool_name="test_big",
        spill_dir=tmp_path / "spills",
    )
    assert "_payload_guard" in guarded
    spill_path = Path(guarded["_payload_guard"]["full_output_path"])
    assert spill_path.is_file()
    assert len(json.loads(spill_path.read_text(encoding="utf-8"))["items"]) == 80
    assert len(payload_guard.dumps_compact(guarded).encode("utf-8")) <= 2000

    api_graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "model.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a serene lake", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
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
                "cfg": 7.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
            },
        },
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "test"}},
    }
    converted = canvas.api_graph_to_canvas(api_graph, title="Demo Canvas")
    assert isinstance(converted["canvas"]["nodes"], list)
    assert len(converted["canvas"]["nodes"]) >= 7
    assert converted["summary"]["node_count"] >= 7


def test_cli_models_add_remote_only_skips_prepare_and_wait_treats_terminal(capsys):
    import httpx

    calls: list[tuple[str, str, Any]] = []
    sha = "a" * 64

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, request.url.path, body))
        if request.url.path == "/api/gpu/model-library/resolve":
            return httpx.Response(200, json={"error": None, "data": {"files": [{
                "source": "huggingface",
                "filename": "virt.safetensors",
                "model_type": "loras",
                "expected_sha256": sha,
                "expected_size": 2048,
                "source_url": "https://huggingface.co/org/repo/blob/main/virt.safetensors",
                "download_url": "https://huggingface.co/org/repo/resolve/main/virt.safetensors",
                "source_identity": {"repo_id": "org/repo", "revision": "main", "filename": "virt.safetensors"},
            }]}})
        if request.url.path == "/api/gpu/model-library" and request.method == "POST":
            assert body["remote_only"] is True
            return httpx.Response(201, json={"error": None, "data": {
                "id": "m-virt-1",
                "filename": "virt.safetensors",
                "model_type": "loras",
                "state": "remote_only",
                "expected_sha256": sha,
                "expected_size": 2048,
            }})
        if request.url.path == "/api/gpu/model-library/m-virt-1" and request.method == "GET":
            return httpx.Response(200, json={"error": None, "data": {
                "id": "m-virt-1",
                "filename": "virt.safetensors",
                "model_type": "loras",
                "state": "remote_only",
                "expected_sha256": sha,
                "expected_size": 2048,
            }})
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    with httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(handler)) as http:
        studio = StudioClient("http://studio.local", "tok", client=http)
        rc = cli.main([
            "models", "add",
            "--url", "https://huggingface.co/org/repo/blob/main/virt.safetensors",
            "--type", "loras",
            "--remote-only",
        ], client=studio)
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["state"] == "remote_only"
        assert not any(path.endswith("/prepare") for _, path, _ in calls)

        wait_res = studio.wait_library_models(["m-virt-1"], timeout=5.0, poll_interval=0.01)
        assert wait_res["all_ready"] is True
        assert wait_res["summary"]["ready"] == 1


def test_cli_long_inline_json_and_broken_pipe_and_create_presets_args(monkeypatch, capsys):
    # 1. Long inline JSON (>300 chars) must not trigger OSError (Errno 36: File name too long)
    long_text = "masterpiece, " + ("detailed_tag_" * 30)
    long_json = json.dumps({"positive": {"enabled": True, "text": long_text, "position": "prefix"}})
    assert len(long_json) > 300
    parsed = cli._load_json_arg(long_json)
    assert parsed["positive"]["text"] == long_text

    # 2. BrokenPipeError exits 0 cleanly without secondary traceback
    def _boom_emit(*_a, **_kw):
        raise BrokenPipeError("broken pipe")

    monkeypatch.setattr(cli, "_emit", _boom_emit)
    rc = cli.main(["config", "show"])
    assert rc == 0

    # 3. create presets update & delete accept <path> --preset-id, <path> <preset_id>, and legacy <preset_id> <path.json>
    import httpx
    monkeypatch.undo()
    recorded: list[tuple[str, str, str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        recorded.append((request.method, request.url.path, str(request.url.params), body))
        if request.method == "PATCH":
            return httpx.Response(200, json={"error": None, "data": {"id": "p1", "name": "ok"}})
        if request.method == "DELETE":
            return httpx.Response(200, json={"error": None, "data": {"deleted": True, "id": "p1"}})
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    with httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(handler)) as http:
        studio = StudioClient("http://studio.local", "tok", client=http)
        # Canonical: <path> --preset-id <id>
        assert cli.main(["create", "presets", "delete", "demo.json", "--preset-id", "p1"], client=studio) == 0
        # Canonical positional: <path> <preset_id>
        assert cli.main(["create", "presets", "update", "demo.json", "p1", "--json", '{"name":"ok"}'], client=studio) == 0
        # Legacy positional: <preset_id> <path.json>
        assert cli.main(["create", "presets", "delete", "p1", "demo.json"], client=studio) == 0

    capsys.readouterr()
    assert len(recorded) == 3
    for method, path, params, body in recorded:
        assert path == "/api/gpu/native/create/presets/p1"
        if method == "PATCH":
            assert body.get("path") == "demo.json"
        else:
            assert "path=demo.json" in params


def test_canvas_expands_comfy_autogrow_v3_slots():
    object_info = {
        "OptionProvider": {
            "input": {"required": {}},
            "output": ["OPTIONS"],
            "output_name": ["options"],
        },
        "ClownsharKSampler_Beta": {
            "input": {
                "required": {"steps": ["INT", {"default": 20}]},
                "optional": {
                    "options_group": [
                        "COMFY_AUTOGROW_V3",
                        {
                            "template": {
                                "input": ["OPTIONS", {"forceInput": True}],
                                "prefix": "options",
                                "min": 1,
                                "max": 8,
                            }
                        },
                    ],
                },
            },
            "input_order": {"required": ["steps"], "optional": ["options_group"]},
            "output": ["LATENT"],
            "output_name": ["LATENT"],
        },
    }

    # Case 1: Unconnected autogrow emits min=1 expanded slot with shape=7 & label
    api_unconnected = {
        "1": {"class_type": "ClownsharKSampler_Beta", "inputs": {"steps": 25}},
    }
    res1 = canvas.api_graph_to_canvas(api_unconnected, object_info=object_info, include_note=False)
    node1 = res1["canvas"]["nodes"][0]
    assert node1["inputs"] == [
        {"name": "options_group.options0", "label": "options0", "type": "OPTIONS", "shape": 7, "link": None}
    ]
    assert node1["widgets_values"] == [25]

    # Case 2: Connected options0 links properly and appends trailing free slot options1
    api_connected = {
        "1": {"class_type": "OptionProvider", "inputs": {}},
        "2": {
            "class_type": "ClownsharKSampler_Beta",
            "inputs": {"steps": 25, "options_group.options0": ["1", 0]},
        },
    }
    res2 = canvas.api_graph_to_canvas(api_connected, object_info=object_info, include_note=False)
    by_type = {n["type"]: n for n in res2["canvas"]["nodes"]}
    sampler = by_type["ClownsharKSampler_Beta"]
    assert len(sampler["inputs"]) == 2
    assert sampler["inputs"][0]["name"] == "options_group.options0"
    assert sampler["inputs"][0]["label"] == "options0"
    assert sampler["inputs"][0]["shape"] == 7
    assert sampler["inputs"][0]["link"] is not None
    assert sampler["inputs"][1] == {
        "name": "options_group.options1",
        "label": "options1",
        "type": "OPTIONS",
        "shape": 7,
        "link": None,
    }


def test_summarize_native_plugins_and_cli_pagination(capsys):
    import httpx

    big_plugins = {
        "offline": False,
        "studio": {
            "durable": True,
            "pending_generation": "gen-2",
            "manifest": {"generation": "gen-2", "plugins": [{"path": "foo"}], "snapshot": {"huge": "x" * 10000}},
            "history": [
                {"generation": f"gen-{i}", "backed_up_at": 1000 + i, "plugins": [{"path": "foo"}], "snapshot": {"k": "v" * 2000}}
                for i in range(10)
            ],
        },
        "live_installed": {"foo": {"ver": "1.0"}},
    }
    compact = service.summarize_native_plugins(big_plugins, full=False)
    assert "history" not in compact["studio"]
    assert compact["studio"]["history_count"] == 10
    assert len(compact["studio"]["recent_history"]) == 3
    assert "snapshot" not in compact["studio"]["manifest"]
    assert compact["studio"]["manifest"]["plugin_count"] == 1

    full_out = service.summarize_native_plugins(big_plugins, full=True)
    assert len(full_out["studio"]["history"]) == 10

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/gpu/instances":
            return httpx.Response(200, json={"error": None, "data": [
                {"id": f"inst-{i}", "state": "deleted", "runtime_deleted": True} for i in range(5)
            ]})
        if request.url.path == "/api/gpu/native/workflows":
            return httpx.Response(200, json={"error": None, "data": {
                "workflows": [
                    {"path": "anime_v1.json", "display_name": "Anime V1", "category": "Illustrious"},
                    {"path": "anime_v2.json", "display_name": "Anime V2", "category": "Illustrious"},
                    {"path": "video_h3.json", "display_name": "MiniMax Video", "category": "Video"},
                ]
            }})
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    with httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(handler)) as http:
        studio = StudioClient("http://studio.local", "tok", client=http)
        assert cli.main(["instances", "list", "--all", "--limit", "2", "--offset", "1"], client=studio) == 0
        inst_out = json.loads(capsys.readouterr().out)
        assert inst_out["total"] == 5
        assert [x["id"] for x in inst_out["instances"]] == ["inst-1", "inst-2"]

        assert cli.main(["native", "workflows", "list", "--q", "anime", "--limit", "1", "--offset", "1"], client=studio) == 0
        wf_out = json.loads(capsys.readouterr().out)
        assert wf_out["total"] == 2
        assert [w["path"] for w in wf_out["workflows"]] == ["anime_v2.json"]


def test_native_restart_wait_durable_and_manager_plugin_task():
    import httpx

    state = {"plug_calls": 0, "restart_posts": 0, "status_polls": 0, "mgr_polls": 0, "mgr_payloads": []}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/gpu/native/plugins":
            state["plug_calls"] += 1
            durable = state["plug_calls"] >= 2
            return httpx.Response(200, json={"error": None, "data": {"durable": durable, "offline": False}})
        if path == "/api/gpu/native/restart" and request.method == "POST":
            state["restart_posts"] += 1
            if state["restart_posts"] == 1:
                return httpx.Response(409, json={"error": {"code": "NATIVE_BUSY", "message": "Manager 插件归档尚未同步至 Drive"}})
            return httpx.Response(202, json={"error": None, "data": {"restart_id": "rst-1"}})
        if path == "/api/gpu/native/status":
            state["status_polls"] += 1
            phase = "syncing" if state["status_polls"] == 1 else "succeeded"
            return httpx.Response(200, json={"error": None, "data": {
                "instance_id": "inst-99",
                "restart": {"restart_id": "rst-1", "phase": phase},
            }})
        if path == "/comfy/native/v2/manager/queue/task" and request.method == "POST":
            state["mgr_payloads"].append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"queued": True})
        if path == "/comfy/native/v2/manager/queue/start":
            return httpx.Response(200, json={"started": True})
        if path == "/comfy/native/v2/manager/queue/status":
            state["mgr_polls"] += 1
            if state["mgr_polls"] == 1:
                return httpx.Response(200, json={"is_processing": True, "total_count": 1, "done_count": 0})
            return httpx.Response(200, json={"is_processing": False, "total_count": 1, "done_count": 1})
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    with httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(handler)) as http:
        studio = StudioClient("http://studio.local", "tok", client=http)
        res = studio.native_restart(
            instance_id="inst-99",
            wait=True,
            wait_for_plugins_durable=True,
            timeout=10.0,
            poll_interval=0.01,
        )
        assert state["plug_calls"] == 2
        assert state["restart_posts"] == 2
        assert res["phase"] == "succeeded"
        assert res["final_restart"]["restart_id"] == "rst-1"

        inst_res = studio.native_manager_plugin_task(
            "install",
            "comfyui-impact-pack",
            wait=True,
            timeout=10.0,
            poll_interval=0.01,
        )
        assert inst_res["action"] == "install"
        assert inst_res["queue_status"]["done_count"] == 1
        assert state["mgr_payloads"][0]["kind"] == "install"
        assert state["mgr_payloads"][0]["params"]["id"] == "comfyui-impact-pack"

        uninst_res = studio.native_manager_plugin_task("uninstall", "comfyui-impact-pack", wait=False)
        assert uninst_res["action"] == "uninstall"
        assert state["mgr_payloads"][1]["kind"] == "uninstall"
        assert state["mgr_payloads"][1]["params"]["node_name"] == "comfyui-impact-pack"


def test_cli_native_start_storage_defaults_to_local_and_maps_legacy_drive_mount(capsys):
    import httpx

    payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/gpu/native/start" and request.method == "POST":
            payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(202, json={"error": None, "data": {"job_id": "job-1", "state": "queued"}})
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    with httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(handler)) as http:
        studio = StudioClient("http://studio.local", "tok", client=http)

        assert cli.main(["native", "start", "--gpu", "L4"], client=studio) == 0
        capsys.readouterr()
        assert payloads[-1]["model_storage_mode"] == "local"

        assert cli.main(["native", "start", "--gpu", "L4", "--storage", "drive_mount"], client=studio) == 0
        captured = capsys.readouterr()
        assert payloads[-1]["model_storage_mode"] == "local"
        assert "deprecated" in captured.err.lower() and "local" in captured.err.lower()
