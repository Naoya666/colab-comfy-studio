"""Tests for MCP/CLI UX optimizations (P0 items, native_workflow_push pass-through, and CJK/UTF-8 Hex dedupe)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "api") not in sys.path:
    sys.path.insert(0, str(ROOT / "api"))
if str(ROOT / "packages" / "studio-client" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages" / "studio-client" / "src"))

from app.gpu import native_form  # noqa: E402
from colab_studio_client import cli, service  # noqa: E402
from colab_studio_client.client import StudioClient, StudioClientError  # noqa: E402
from colab_studio_client.mcp_server import create_mcp_server  # noqa: E402


def _parse_mcp(res: Any) -> tuple[dict[str, Any], bool]:
    if isinstance(res, tuple):
        content, structured = res
        if isinstance(structured, dict):
            return structured, bool(structured.get("ok") is False)
        return json.loads(content[0].text), False
    data = res.structuredContent if isinstance(res.structuredContent, dict) else json.loads(res.content[0].text)
    return data, bool(res.isError)


def _dummy_client() -> StudioClient:
    def _not_found(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    http = httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(_not_found))
    return StudioClient("http://studio.local", "tok", client=http)


# ──────────────────────────────────────────────────────────────────────────────
# 1. prefs_patch parameter flexibility & compact prefs_get / prefs_patch output
# ──────────────────────────────────────────────────────────────────────────────


def _make_bloated_prefs(count: int = 40) -> dict[str, Any]:
    items: dict[str, Any] = {}
    for i in range(count):
        items[f"comfy:wf_{i:02d}.json"] = {
            "category": "Illustrious" if i % 2 == 0 else None,
            "hidden": False,
            "favorite": i == 0,
            "last_prepared_at": None,
            "display_name": f"WF {i}" if i == 0 else None,
            "description": None,
            "cover_asset_id": "native:cov0" if i == 0 else None,
            "llm_prompt_notes": None,
            "preset_id": None,
            "form_fields": [],
            "fixed_prompts": None,
            "presets": [],
            "bound_api_path": f"wf_{i:02d}.json" if i == 0 else None,
            "bound_api_canvas_mtime": None,
            "bound_api_canvas_digest": None,
            "bound_api_updated_at": None,
        }
    return {
        "schema_version": 1,
        "drive_account_id": "acc-1",
        "categories": ["Illustrious", "SDXL"],
        "items": items,
    }


@pytest.mark.asyncio
async def test_prefs_patch_accepts_top_level_items_and_shortcut_and_returns_compact(monkeypatch, capsys):
    studio = _dummy_client()
    full_prefs = _make_bloated_prefs(45)
    seen_patches: list[dict[str, Any]] = []

    def _fake_patch(payload: dict[str, Any]) -> dict[str, Any]:
        seen_patches.append(dict(payload))
        # Reflect update into full_prefs like the real backend
        raw_items = payload.get("items") or []
        if isinstance(raw_items, list):
            for row in raw_items:
                key = f"{row['source']}:{row['path']}"
                cur = dict(full_prefs["items"].get(key) or full_prefs["items"]["comfy:wf_01.json"])
                for k, v in row.items():
                    if k not in {"source", "path"}:
                        cur[k] = v
                full_prefs["items"][key] = cur
        return full_prefs

    monkeypatch.setattr(studio, "native_workflow_prefs_get", lambda account_id=None: full_prefs)
    monkeypatch.setattr(studio, "native_workflow_prefs_patch", _fake_patch)

    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")

    # (a) prefs_get default strips null/false/[] and fits well below 12 KB
    got, is_err = _parse_mcp(await mcp.call_tool("native_workflow_manage", {"action": "prefs_get"}))
    assert not is_err, got
    assert "_payload_guard" not in got
    assert got["total_items"] == 45
    assert "hidden" not in got["items"]["comfy:wf_00.json"]
    assert "description" not in got["items"]["comfy:wf_00.json"]
    assert got["items"]["comfy:wf_00.json"]["favorite"] is True

    # (b) prefs_get with path filter returns just that item
    got_one, is_err = _parse_mcp(
        await mcp.call_tool("native_workflow_manage", {"action": "prefs_get", "path": "wf_00.json"})
    )
    assert not is_err
    assert list(got_one["items"].keys()) == ["comfy:wf_00.json"]

    # (c) prefs_patch accepts top-level items=[...] even when source omitted
    patched1, is_err = _parse_mcp(
        await mcp.call_tool(
            "native_workflow_manage",
            {
                "action": "prefs_patch",
                "items": [{"path": "demo.json", "category": "Illustrious", "cover_asset_id": "native:abc123"}],
            },
        )
    )
    assert not is_err, patched1
    assert "_payload_guard" not in patched1
    assert seen_patches[-1]["items"] == [
        {"source": "comfy", "path": "demo.json", "category": "Illustrious", "cover_asset_id": "native:abc123"}
    ]
    assert list(patched1["updated_items"].keys()) == ["comfy:demo.json"]
    assert patched1["updated_items"]["comfy:demo.json"]["cover_asset_id"] == "native:abc123"
    assert "items" not in patched1

    # (d) prefs_patch accepts single-item shortcut (path + category + cover_asset_id + metadata)
    patched2, is_err = _parse_mcp(
        await mcp.call_tool(
            "native_workflow_manage",
            {
                "action": "prefs_patch",
                "path": "short.json",
                "category": "SDXL",
                "cover_asset_id": "native:cov99",
                "metadata": {"display_name": "Short WF", "favorite": True},
            },
        )
    )
    assert not is_err, patched2
    assert seen_patches[-1]["items"][0]["path"] == "short.json"
    assert seen_patches[-1]["items"][0]["display_name"] == "Short WF"
    assert patched2["updated_items"]["comfy:short.json"]["category"] == "SDXL"
    assert patched2["updated_items"]["comfy:short.json"]["favorite"] is True

    # (e) CLI prefs patch shortcut & compact output
    rc = cli.main(
        [
            "native",
            "workflows",
            "prefs",
            "patch",
            "--path",
            "cli_wf.json",
            "--category",
            "Illustrious",
            "--cover-asset-id",
            "native:cli1",
        ],
        client=studio,
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert list(cli_out["updated_items"].keys()) == ["comfy:cli_wf.json"]
    assert cli_out["updated_items"]["comfy:cli_wf.json"]["cover_asset_id"] == "native:cli1"


# ──────────────────────────────────────────────────────────────────────────────
# 2. native_status(wait_until_ready=True) & CLI native status --wait
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_native_status_wait_until_ready_blocks_when_booting_and_exits_fast_when_idle(monkeypatch, capsys):
    studio = _dummy_client()

    # Case A: Booting -> Ready
    seq = iter(
        [
            {"ready": False, "state": "allocating"},
            {"ready": False, "state": "preparing"},
            {"ready": False, "state": "loading"},
            {"ready": False, "state": "running", "stage": "native_plugins_deps", "events": []},
            {"ready": False, "state": "running", "stage": "comfy_start", "events": []},
            {"ready": True, "state": "running", "stage": "ready", "gpu_reported": "L4", "events": []},
        ]
    )
    monkeypatch.setattr(studio, "native_status", lambda: next(seq))
    monkeypatch.setattr("colab_studio_client.client.time.sleep", lambda _: None)

    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
    data, is_err = _parse_mcp(
        await mcp.call_tool("native_status", {"wait_until_ready": True, "wait_seconds": 30})
    )
    assert not is_err, data
    assert data["ready"] is True
    assert data["gpu_reported"] == "L4"

    # A restart has its own phase even after the bootstrap job completed.
    from app.gpu.native_restart import RESTART_PHASES

    seq = iter([
        *({"ready": False, "state": "completed", "restart": {"phase": phase}} for phase in RESTART_PHASES),
        {"ready": True, "state": "completed", "restart": {"phase": "succeeded"}},
    ])
    assert cli.main(["native", "status", "--wait"], client=studio) == 0
    assert json.loads(capsys.readouterr().out)["ready"] is True
    seq = iter([{
        "ready": False, "state": "completed", "instance_id": "instance",
        "restart": {"phase": "failed", "instance_id": "instance", "error": "restart failed"},
    }])
    with pytest.raises(StudioClientError) as exc:
        studio.wait_native_ready(return_if_idle=True)
    assert exc.value.code == "NATIVE_RESTART_FAILED"

    # Case B: Idle -> returns immediately without waiting for timeout
    calls = {"n": 0}

    def _idle_status() -> dict[str, Any]:
        calls["n"] += 1
        return {"ready": False, "state": "idle", "stage": None, "events": []}

    monkeypatch.setattr(studio, "native_status", _idle_status)
    idle_data, is_err = _parse_mcp(
        await mcp.call_tool("native_status", {"wait_until_ready": True, "wait_seconds": 60})
    )
    assert not is_err, idle_data
    assert calls["n"] == 1
    assert idle_data["ready"] is False
    assert idle_data["waited"] is False
    assert "native_start" in idle_data["note"]

    # Case C: Timeout returns timed_out=True + stage + resume_hint
    def _raise_timeout(**kwargs: Any) -> dict[str, Any]:
        raise StudioClientError(
            "等待原生 ComfyUI 就绪超时",
            code="WAIT_TIMEOUT",
            detail={"ready": False, "state": "running", "stage": "comfy_start", "events": []},
        )

    monkeypatch.setattr(studio, "wait_native_ready", _raise_timeout)
    to_data, is_err = _parse_mcp(
        await mcp.call_tool("native_status", {"wait_until_ready": True, "wait_seconds": 5})
    )
    assert not is_err, to_data
    assert to_data["timed_out"] is True
    assert to_data["still_running"] is True
    assert to_data["stage"] == "comfy_start"
    assert "wait_until_ready=True" in to_data["resume_hint"]

    # Case D: CLI `ccs native status --wait` on idle returns fast
    monkeypatch.setattr(
        studio,
        "wait_native_ready",
        lambda **kw: {"ready": False, "state": "idle", "stage": None, "events": []},
    )
    rc = cli.main(["native", "status", "--wait", "--timeout", "10"], client=studio)
    assert rc == 0
    cli_idle = json.loads(capsys.readouterr().out)
    assert cli_idle["waited"] is False


# ──────────────────────────────────────────────────────────────────────────────
# 3. Compact summaries: models_inspect, search_hf_files, models_list, allocation_retry
# ──────────────────────────────────────────────────────────────────────────────


def test_models_inspect_deduplicates_near_duplicates_in_summary_and_matches_civitai_utf8_hex(monkeypatch):
    studio = _dummy_client()
    lib_items = [
        {"id": "m1", "filename": "Moss-nai5-其三.safetensors", "model_type": "loras", "state": "ready", "size": 100},
        {"id": "m2", "filename": "Moss-nai5-style-a.safetensors", "model_type": "loras", "state": "ready", "size": 100},
        {"id": "m3", "filename": "Moss-nai5-style-b.safetensors", "model_type": "loras", "state": "ready", "size": 100},
        {"id": "m4", "filename": "Moss-nai5-style-c.safetensors", "model_type": "loras", "state": "ready", "size": 100},
        {"id": "m5", "filename": "Moss-nai5-style-d.safetensors", "model_type": "loras", "state": "ready", "size": 100},
        {"id": "m6", "filename": "illustrious_xl_detailer.safetensors", "model_type": "loras", "state": "ready", "size": 50},
    ]
    deps = [
        {
            "node_id": "10",
            "node_type": "LoraLoader",
            "field": "lora_name",
            "model_type": "loras",
            "reference": "mossNai5E585B6E4B889.Ng66.safetensors",
            "required": True,
            "status": "missing",
        },
        {
            "node_id": "11",
            "node_type": "LoraLoader",
            "field": "lora_name",
            "model_type": "loras",
            "reference": "IllustriousXLDetailer.Ab12.safetensors",
            "required": True,
            "status": "missing",
        },
        {
            "node_id": "12",
            "node_type": "LoraLoader",
            "field": "lora_name",
            "model_type": "loras",
            "reference": "totally_unrelated_a1b2c3d4e585b6e4b889f01234567890.safetensors",
            "required": True,
            "status": "missing",
        },
    ]
    monkeypatch.setattr(studio, "inspect_workflow_models", lambda payload: {"models_ready": False, "summary": {}, "dependencies": deps})
    monkeypatch.setattr(studio, "list_model_library", lambda **kw: {"items": lib_items})

    res = service.inspect_models_with_dedupe(studio, {"1": {}}, summary=True)
    report = res["dedupe_report"]

    # Civitai camelCase + UTF-8 Hex + .Ng66 matches "Moss-nai5-其三.safetensors" at top similarity 1.0
    suspected = {d["reference"]: d for d in report["suspected_duplicates"]}
    assert "mossNai5E585B6E4B889.Ng66.safetensors" in suspected
    moss_near = suspected["mossNai5E585B6E4B889.Ng66.safetensors"]["near_duplicates"]
    assert len(moss_near) <= 3  # capped in summary mode
    assert moss_near[0]["filename"] == "Moss-nai5-其三.safetensors"
    assert moss_near[0]["similarity"] == 1.0

    # camelCase English LoRA with .Ab12 shortcode matches too
    assert "IllustriousXLDetailer.Ab12.safetensors" in suspected
    assert suspected["IllustriousXLDetailer.Ab12.safetensors"]["near_duplicates"][0]["filename"] == "illustrious_xl_detailer.safetensors"

    # Lowercase hex hash inside unrelated filename must NOT falsely decode/match
    assert "totally_unrelated_a1b2c3d4e585b6e4b889f01234567890.safetensors" not in suspected

    # missing_no_source does NOT repeat full near_duplicates arrays
    missing = {d["reference"]: d for d in report["missing_no_source"]}
    moss_missing = missing["mossNai5E585B6E4B889.Ng66.safetensors"]
    assert "near_duplicates" not in moss_missing
    assert moss_missing["in_suspected_duplicates"] is True
    assert moss_missing["top_near_duplicate"] == "Moss-nai5-其三.safetensors"


def test_fuzzy_stem_does_not_corrupt_uppercase_hash_middle():
    # Isolated 6-hex chunk surrounded by uppercase hex on both sides should stay intact
    tokens = service._fuzzy_stem("MODEL_ABCD12E585B6FF9900.safetensors")
    assert "其" not in tokens


@pytest.mark.asyncio
async def test_search_hf_files_compact_summary_and_models_list_triggers_source_and_fields(monkeypatch):
    studio = _dummy_client()
    raw_hf = {
        "repos": [
            {
                "repo_id": "owner/moss-loras",
                "revision": "a" * 40,
                "total_model_files": 28,
                "matched_count": 28,
            }
        ],
        "total_matched": 28,
        "returned": 28,
        "truncated": False,
        "warnings": [],
        "matches": [
            {
                "repo_id": "owner/moss-loras",
                "revision": "a" * 40,
                "path": f"loras/moss_{i:02d}.safetensors",
                "filename": f"moss_{i:02d}.safetensors",
                "model_type": "unknown",
                "expected_size": 12345678,
                "expected_sha256": None,
                "download_url": f"https://huggingface.co/owner/moss-loras/resolve/{'a' * 40}/loras/moss_{i:02d}.safetensors",
                "source_url": f"https://huggingface.co/owner/moss-loras/resolve/{'a' * 40}/loras/moss_{i:02d}.safetensors",
                "exact_match": i == 0,
            }
            for i in range(28)
        ],
    }
    monkeypatch.setattr(studio, "search_hf_files", lambda **kw: raw_hf)

    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
    compact_hf, is_err = _parse_mcp(
        await mcp.call_tool("models_search_resolve", {"action": "search_hf_files", "repo_id": "owner/moss-loras"})
    )
    assert not is_err, compact_hf
    assert "_payload_guard" not in compact_hf  # 28 items easily fit under 12 KB now
    assert compact_hf["repo_id"] == "owner/moss-loras"
    assert compact_hf["revision"] == "a" * 40
    first = compact_hf["matches"][0]
    assert "repo_id" not in first
    assert "revision" not in first
    assert "source_url" not in first
    assert "model_type" not in first
    assert "expected_sha256" not in first
    assert first["exact_match"] is True
    assert "exact_match" not in compact_hf["matches"][1]

    # models_list summary includes non-empty trigger_words & source_url, and supports fields projection
    lib_rows = [
        {
            "id": "m-1",
            "filename": "Moss-nai5-其三.safetensors",
            "model_type": "loras",
            "state": "ready",
            "size": 1234,
            "architecture": "Illustrious",
            "source": "huggingface",
            "trigger_words": ["moss_style", "soft_lighting"],
            "original_source_url": "https://huggingface.co/owner/moss/resolve/main/Moss-nai5.safetensors",
            "source_url": "https://mirror.example/file",
            "huge_blob": "x" * 20000,
        },
        {
            "id": "m-2",
            "filename": "plain.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "size": 5678,
            "architecture": "SDXL",
            "source": "civitai",
            "trigger_words": [],
            "source_url": None,
        },
    ]
    monkeypatch.setattr(studio, "list_model_library", lambda **kw: {"items": lib_rows, "statistics": {"total": 2}})
    listed, is_err = _parse_mcp(await mcp.call_tool("models_list", {"summary": True}))
    assert not is_err, listed
    assert listed["items"][0]["trigger_words"] == ["moss_style", "soft_lighting"]
    assert listed["items"][0]["source_url"] == "https://huggingface.co/owner/moss/resolve/main/Moss-nai5.safetensors"
    assert "huge_blob" not in listed["items"][0]
    assert "trigger_words" not in listed["items"][1]
    assert "source_url" not in listed["items"][1]

    projected, is_err = _parse_mcp(
        await mcp.call_tool("models_list", {"fields": ["filename", "trigger_words", "source_url"]})
    )
    assert not is_err, projected
    assert set(projected["items"][0].keys()) == {"filename", "trigger_words", "source_url"}
    assert projected["items"][1] == {"filename": "plain.safetensors"}


def test_summarize_native_status_collapses_succeeded_allocation_retry_history():
    raw = {
        "ready": True,
        "state": "running",
        "events": [{"message": "ready"}],
        "allocation_retry": {
            "enabled": True,
            "active": False,
            "phase": "succeeded",
            "attempt": 9,
            "retries_used": 8,
            "max_retries": 20,
            "current_spec": {"gpu": "L4", "variant": "standard"},
            "current_account_alias": "acct-a",
            "last_error_code": "COLAB_503",
            "last_error_message": "当前暂无可用 L4 GPU 资源，稍后将自动重试" * 5,
            "history": [{"attempt": i, "error_message": "503 无卡" * 10} for i in range(1, 9)],
        },
    }
    compact = service.summarize_native_status(raw, full=False)
    ar = compact["allocation_retry"]
    assert ar["phase"] == "succeeded"
    assert ar["attempt"] == 9
    assert ar["retries_used"] == 8
    assert ar["history_count"] == 8
    assert "history" not in ar
    assert "recent_history" not in ar
    assert "last_error_message" not in ar

    full_out = service.summarize_native_status(raw, full=True)
    assert len(full_out["allocation_retry"]["history"]) == 8


# ──────────────────────────────────────────────────────────────────────────────
# 4. 53-bit+ seed coercion (service, MCP relay_api_manage, native_form)
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_53bit_seed_coercion_across_service_mcp_and_native_form(monkeypatch):
    # service.coerce_int_seed handles int, exact decimal str, exact integral float, and sci-notation str
    assert service.coerce_int_seed(7525368325651798) == 7525368325651798
    assert service.coerce_int_seed("7525368325651798") == 7525368325651798
    assert service.coerce_int_seed(7.5253683256518e15) == 7525368325651800
    assert service.coerce_int_seed("7.5253683256518e+15") == 7525368325651800
    with pytest.raises(StudioClientError):
        service.coerce_int_seed(3.14)
    with pytest.raises(StudioClientError):
        service.coerce_int_seed(True)

    # MCP relay_api_manage supports lossless seed_str alongside integer seed
    studio = _dummy_client()
    seen_seeds: list[int] = []
    monkeypatch.setattr(
        studio,
        "native_api_test",
        lambda graph, **kw: (seen_seeds.append(kw["seed"]), {"status": "success", "seed": kw["seed"], "outputs": []})[1],
    )
    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
    wf = {"1": {"class_type": "SaveImage", "inputs": {}}}
    res, is_err = _parse_mcp(
        await mcp.call_tool(
            "relay_api_manage",
            {"action": "native_test", "workflow": wf, "seed_str": "7525368325651798"},
        )
    )
    assert not is_err, res
    assert seen_seeds == [7525368325651798]

    # Conflicting seed and seed_str rejected cleanly
    err_res, is_err = _parse_mcp(
        await mcp.call_tool(
            "relay_api_manage",
            {"action": "native_test", "workflow": wf, "seed": 42, "seed_str": "7525368325651798"},
        )
    )
    assert is_err and err_res["code"] == "CLI_INPUT"

    # Backend native_form.apply_form_values parses large decimal seed strings losslessly (up to _SAFE_SEED_MAX)
    graph = {"3": {"class_type": "KSampler", "inputs": {"seed": 1}}}
    fields = [{"key": "seed", "node_id": "3", "input_name": "seed", "kind": "seed", "default": 1}]
    exact_seed = native_form._SAFE_SEED_MAX - 2
    patched, resolved, used = native_form.apply_form_values(graph, fields, {"seed": str(exact_seed)})
    assert patched["3"]["inputs"]["seed"] == exact_seed
    assert resolved["seed"] == exact_seed
    assert used == exact_seed


# ──────────────────────────────────────────────────────────────────────────────
# 5. native_workflow_push pass-through (api_file_path, category, cover_asset_id)
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_native_workflow_push_one_step_bind_api_category_cover_and_compact_prefs(monkeypatch, tmp_path, capsys):
    studio = _dummy_client()
    canvas_path = tmp_path / "moss_canvas.json"
    api_path = tmp_path / "moss_api.json"
    canvas_doc = {"nodes": [], "links": []}
    api_doc = {"1": {"class_type": "SaveImage", "inputs": {"filename_prefix": "moss"}}}
    canvas_bytes = (json.dumps(canvas_doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    canvas_path.write_bytes(canvas_bytes)
    api_path.write_text(json.dumps(api_doc), encoding="utf-8")

    import_calls: list[dict[str, Any]] = []
    full_prefs = _make_bloated_prefs(40)
    full_prefs["items"]["comfy:moss_canvas.json"] = {
        **full_prefs["items"]["comfy:wf_01.json"],
        "category": "Illustrious",
        "cover_asset_id": "native:cov777",
        "display_name": "MOSS NAI5",
        "bound_api_path": "moss_canvas.json",
    }

    def _fake_import(path: str, workflow: dict[str, Any], **kw: Any) -> dict[str, Any]:
        import_calls.append({"path": path, "workflow": workflow, **kw})
        return {
            "mode": "online",
            "source": kw.get("target") or "comfy",
            "path": path,
            "bound_api_path": path,
            "prefs": full_prefs,
        }

    monkeypatch.setattr(studio, "native_workflow_import", _fake_import)
    monkeypatch.setattr(
        studio,
        "native_workflows_pull",
        lambda rel, **kw: (canvas_bytes, {"size": len(canvas_bytes), "sha256": __import__("hashlib").sha256(canvas_bytes).hexdigest()}),
    )
    monkeypatch.setattr(studio, "native_workflows_list", lambda **kw: {"workflows": [{"path": "moss_canvas.json"}]})

    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")
    data, is_err = _parse_mcp(
        await mcp.call_tool(
            "native_workflow_push",
            {
                "file_path": str(canvas_path),
                "api_file_path": str(api_path),
                "category": "Illustrious",
                "cover_asset_id": "native:cov777",
                "display_name": "MOSS NAI5",
                "overwrite": True,
            },
        )
    )
    assert not is_err, data
    assert "_payload_guard" not in data
    assert data["verified"] is True
    assert len(import_calls) == 1
    assert import_calls[0]["bind_api"] is True
    assert import_calls[0]["api_workflow"] == api_doc
    assert import_calls[0]["metadata"] == {
        "category": "Illustrious",
        "cover_asset_id": "native:cov777",
        "display_name": "MOSS NAI5",
    }
    # Returned prefs inside workflow metadata is compacted to updated_items only
    prefs_summary = data["workflow"]["prefs"]
    assert list(prefs_summary["updated_items"].keys()) == ["comfy:moss_canvas.json"]
    assert prefs_summary["updated_items"]["comfy:moss_canvas.json"]["cover_asset_id"] == "native:cov777"

    # CLI one-step push parity
    rc = cli.main(
        [
            "native",
            "workflows",
            "push",
            str(canvas_path),
            "--api-file",
            str(api_path),
            "--category",
            "Illustrious",
            "--cover-asset-id",
            "native:cov777",
            "--display-name",
            "MOSS NAI5",
            "--overwrite",
        ],
        client=studio,
    )
    assert rc == 0
    cli_data = json.loads(capsys.readouterr().out)
    assert cli_data["verified"] is True
    assert len(import_calls) == 2
    assert import_calls[1]["bind_api"] is True
    assert import_calls[1]["metadata"]["cover_asset_id"] == "native:cov777"
    assert list(cli_data["workflow"]["prefs"]["updated_items"].keys()) == ["comfy:moss_canvas.json"]
