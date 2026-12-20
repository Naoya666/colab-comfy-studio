"""Regression tests for v2 pre-release audit P0 + P1 fixes."""

from __future__ import annotations

import io
import sqlite3
import struct
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from app import api_access, llm_workflow_context, native_api, native_proxy
from app.db import Store
from app.gpu import (
    account_lifecycle,
    model_sources,
    native_form,
    native_output_attribution,
    native_outputs,
    native_presets,
    native_runtime,
    native_template,
    native_workflow_prefs,
)
from app.gpu.model_sources import ModelError
from app.gpu.repository import Repository
from colab_studio_client.client import StudioClient


def _make_pt_with_global(mod: str, attr: str) -> bytes:
    pkl = io.BytesIO()
    pkl.write(b"\x80\x02")
    pkl.write(f"c{mod}\n{attr}\n".encode("ascii"))
    pkl.write(b"ctorch._utils\n_rebuild_tensor_v2\n")
    pkl.write(b"ctorch\nFloatStorage\n")
    pkl.write(b"t.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("model/data.pkl", pkl.getvalue())
        zf.writestr("model/data/0", b"\x00" * 16)
    return buf.getvalue()


def test_p0_3_ultralytics_pickle_allowlist_blocks_dangerous_functions(tmp_path: Path):
    for mod, attr in (
        ("ultralytics.nn.tasks", "parse_model"),
        ("ultralytics.nn.tasks", "attempt_load_one_weight"),
        ("ultralytics.nn.tasks", "torch_safe_load"),
        ("torch.nn.modules.conv", "os"),
        ("models.yolo", "eval"),
    ):
        raw = _make_pt_with_global(mod, attr)
        p = tmp_path / f"evil_{attr}.pt"
        p.write_bytes(raw)
        with pytest.raises(ModelError):
            model_sources.validate_weight_file(p, p.name, len(raw), model_type="ultralytics_bbox")

    # Legitimate Ultralytics classes remain accepted
    ok_raw = _make_pt_with_global("ultralytics.nn.tasks", "DetectionModel")
    ok_p = tmp_path / "good.pt"
    ok_p.write_bytes(ok_raw)
    model_sources.validate_weight_file(ok_p, ok_p.name, len(ok_raw), model_type="ultralytics_bbox")


def test_p0_4_png_zlib_decompression_bomb_rejected_safely():
    # Compress 10 MiB of zeroes (> 4 MiB chunk cap) into ~10 KiB payload
    huge_compressed = zlib.compress(b"A" * (10 * 1024 * 1024), level=9)
    assert len(huge_compressed) < 64 * 1024

    ztxt_data = b"prompt\x00\x00" + huge_compressed
    assert native_output_attribution._decode_png_text_chunk(b"zTXt", ztxt_data) is None

    itxt_data = b"workflow\x00\x01\x00\x00\x00" + huge_compressed
    assert native_output_attribution._decode_png_text_chunk(b"iTXt", itxt_data) is None

    # Build minimal PNG stream containing the zTXt bomb
    chunk = struct.pack(">I", len(ztxt_data)) + b"zTXt" + ztxt_data + struct.pack(">I", zlib.crc32(b"zTXt" + ztxt_data) & 0xFFFFFFFF)
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF)
    png_bytes = b"\x89PNG\r\n\x1a\n" + chunk + iend
    sniffer = native_output_attribution.StreamingPngTextSniffer()
    sniffer.feed(png_bytes)
    assert "prompt" not in sniffer.chunks
    assert native_output_attribution.extract_trailing_png_text_chunks(chunk) == {}


def test_p1_1_native_proxy_normalizes_leading_double_slash():
    assert native_proxy._normalized_gateway_path({"path": "//studio_native/state", "raw_path": b"//studio_native/state"}) == "/studio_native/state"
    assert native_proxy._normalized_gateway_path({"path": "///_internal/native-ssh", "raw_path": b"///_internal/native-ssh"}) == "/_internal/native-ssh"
    assert native_proxy._normalized_gateway_path({"path": "//prompt", "raw_path": b"//prompt"}) == "/prompt"


def test_p0_8_and_p1_13_studio_client_instances_and_native_gallery():
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path == "/api/gpu/instances":
            return httpx.Response(200, json={"data": [{"id": "inst-1", "state": "deleted"}], "error": None})
        if request.url.path == "/api/gpu/native/outputs":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "items": [
                            {"id": "_drv-id-1", "filename": "out.png", "mime": "image/png", "media_kind": "image"}
                        ]
                    },
                    "error": None,
                },
            )
        if request.url.path == "/api/gpu/native/outputs/_drv-id-1/content":
            return httpx.Response(200, content=b"png-bytes", headers={"Content-Type": "image/png"})
        return httpx.Response(404)

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://studio.test")
    client = StudioClient(base_url="http://studio.test", token="tok", client=http)
    leases = client.list_leases()
    assert leases == [{"id": "inst-1", "state": "deleted"}]

    items = client.gallery(query="out")
    assert len(items) == 1
    assert items[0]["id"] == "native:_drv-id-1"
    assert items[0]["source"] == "native"

    blob, ctype = client.download_asset_bytes(items[0]["id"])
    assert blob == b"png-bytes" and ctype == "image/png"
    assert ("GET", "/api/gpu/leases") not in seen


def test_p1_3_thumbnail_url_allowlist():
    assert native_outputs._is_allowed_google_thumb_url("https://lh3.googleusercontent.com/d/abc=s480")
    assert native_outputs._is_allowed_google_thumb_url("https://drive.google.com/thumbnail?id=123")
    assert not native_outputs._is_allowed_google_thumb_url("https://evil.example.com/googleusercontent.com/x")
    assert not native_outputs._is_allowed_google_thumb_url("http://lh3.googleusercontent.com/d/abc")
    assert not native_outputs._is_allowed_google_thumb_url("https://user:pass@lh3.googleusercontent.com/d/abc")


def test_p1_6_alembic_0015_and_ghost_creation_api_ignored(tmp_path: Path):
    import os
    import subprocess
    import sys

    db = tmp_path / "upgrade.db"
    store = Store(f"sqlite:///{db}")
    repo = Repository(store)
    store.create("settings", "owner", {"policy": {"account_id": "acc-1", "listen_port": 9999}}, record_id="creation-api:owner")
    store.create("gpu_instances", "owner", {"state": "transferring", "instance_pool": "native"}, record_id="inst-t1")

    # Even before 0015 runs, port check & lifecycle ignore ghost creation-api
    assert api_access.validate_listen_port(9999, kind="native", store=store, owner="owner") == 9999
    assert "creation_api" not in account_lifecycle._COMPUTE_BINDINGS

    store.engine.dispose()

    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE IF NOT EXISTS alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)")
    conn.execute("DELETE FROM alembic_version")
    conn.execute("INSERT INTO alembic_version VALUES ('0014_remove_projects')")
    conn.commit()
    conn.close()

    env = {**os.environ, "DATABASE_URL": f"sqlite:///{db}", "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "api")}
    res = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    conn = sqlite3.connect(str(db))
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "gpu_model_dependencies" not in tables
    assert conn.execute("SELECT id FROM settings WHERE id='creation-api:owner'").fetchone() is None
    assert conn.execute("SELECT state FROM gpu_instances WHERE id='inst-t1'").fetchone()[0] == "unknown"
    conn.close()
    assert repo is not None


def test_p1_8_llm_workflow_context_loads_native_notes_and_negative_slot(tmp_path: Path):
    store = Store(f"sqlite:///{tmp_path / 'llm.db'}")
    repo = Repository(store)
    api_graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "wai_illustrious_sdxl_v17.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "1girl", "clip": ["1", 1]}, "_meta": {"title": "Positive"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad hands", "clip": ["1", 1]}, "_meta": {"title": "Negative"}},
        "4": {"class_type": "KSampler", "inputs": {"positive": ["2", 0], "negative": ["3", 0], "cfg": 7.0, "seed": 42}},
    }
    native_workflow_prefs.update_prefs(
        repo,
        "owner",
        {
            "items": [
                {
                    "source": "warmup",
                    "path": "anime.api.json",
                    "display_name": "Anime SDXL",
                    "llm_prompt_notes": "Always include lighting tag and keep under 40 tags.",
                }
            ]
        },
        drive_account_id="acct-1",
    )
    native_workflow_prefs.upsert_cached_api_doc(repo, "owner", "anime.api.json", api_graph, drive_account_id="acct-1")

    ctx = llm_workflow_context.build_workflow_context(
        store,
        "owner",
        workflow_id="warmup:anime.api.json",
        params_snapshot={"cfg": 7.0},
    )
    assert ctx["workflow_title"] == "Anime SDXL"
    assert ctx["workflow_notes"] == "Always include lighting tag and keep under 40 tags."
    assert ctx["dialect"] == "anima"
    assert ctx["effective_slots"]["negative_effective"] is True
    assert ctx["effective_slots"]["negative_key"] == "negative_prompt"
    store.engine.dispose()


def test_p1_9_approved_mode_accepts_tavern_fixed_prompt_template_and_minimax_template():
    graph = {
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "orig pos"}, "_meta": {"title": "Positive"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "orig neg"}, "_meta": {"title": "Negative"}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"positive": ["2", 0], "negative": ["3", 0], "seed": 1}},
    }
    exported = native_form.build_tavern_template(
        graph,
        fixed_prompts={
            "positive": {"enabled": True, "prefix": "masterpiece", "suffix": "best quality", "separator": "comma"},
            "negative": {"enabled": True, "prefix": "lowres", "suffix": "", "separator": "comma"},
        },
        include_fixed_prompts=True,
    )
    tpl = exported["template"]
    assert tpl["2"]["inputs"]["text"] == "masterpiece, %prompt%, best quality"

    key = {"mode": "approved", "workflow": tpl}
    ok_prompt = {
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "masterpiece, 1girl, solo, best quality"}, "_meta": {"title": "Positive"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "lowres, blurry"}, "_meta": {"title": "Negative"}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 3072, "height": 2048, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"positive": ["2", 0], "negative": ["3", 0], "seed": 99}},
    }
    assert native_api.submission(key, {"prompt": ok_prompt})["prompt"] == ok_prompt

    bad_prompt = {
        **ok_prompt,
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "tampered prefix, 1girl"}, "_meta": {"title": "Positive"}},
    }
    with pytest.raises(Exception) as exc_info:
        native_api.submission(key, {"prompt": bad_prompt})
    assert getattr(exc_info.value, "code", "") == "NATIVE_WORKFLOW_DENIED"

    # MiniMax H3 preset template unification
    minimax_preset = next(p for p in native_presets.list_presets() if "minimax" in p["id"])
    full_preset = native_presets.get_preset(minimax_preset["id"])
    st_built = native_template.build_native_st_template(full_preset["api_graph"])
    assert "%prompt%" in st_built["bindings"]
    assert "%width%" in st_built["bindings"]
    assert "%height%" in st_built["bindings"]
    assert "%seed%" in st_built["bindings"]


def test_p1_10_extension_maps_ultralytics_directories():
    assert '"ultralytics_bbox": "ultralytics/bbox"' in native_runtime.EXTENSION
    assert '"ultralytics_segm": "ultralytics/segm"' in native_runtime.EXTENSION
    assert native_runtime.CATEGORY_DIRECTORIES["ultralytics_bbox"] == "ultralytics/bbox"
    assert native_runtime.CATEGORY_DIRECTORIES["ultralytics_segm"] == "ultralytics/segm"


def test_p1_11_and_p1_12_prefs_drive_id_and_eviction_safety(tmp_path: Path):
    store = Store(f"sqlite:///{tmp_path / 'prefs.db'}")
    repo = Repository(store)
    # Drive ID starting with '_' and > 128 chars must succeed
    long_drive_id = "_" + "a" * 140
    assert native_workflow_prefs.set_cover_if_empty(
        repo, "owner", "comfy", "demo.json", f"native:{long_drive_id}", drive_account_id="acct-1"
    ) is True
    # Bad workflow ref must return False rather than raising 422
    assert native_workflow_prefs.set_cover_if_empty(
        repo, "owner", "comfy", "../escape.json", "native:abc123", drive_account_id="acct-1"
    ) is False
    # Attribution _clean_workflow_key rejects traversal
    assert native_output_attribution._clean_workflow_key("comfy:../escape.json") is None
    assert native_output_attribution._clean_workflow_key("comfy:good.json") == "comfy:good.json"

    # Eviction must preserve items with presets/fixed_prompts/bound_api_path
    item_with_preset = {**native_workflow_prefs._empty_item(), "presets": [{"id": "p1", "name": "x", "values": {}}]}
    assert not native_workflow_prefs._is_default_item({**item_with_preset, "last_prepared_at": None})
    store.engine.dispose()
    assert SimpleNamespace is not None


def test_p2_2_proxy_origin_rejects_cross_site_sec_fetch_site():
    from app import native_proxy
    from app.common import APIError

    with pytest.raises(APIError) as exc:
        native_proxy.check_origin({"sec-fetch-site": "cross-site"}, native_url="https://studio.example.com")
    assert exc.value.status == 403

    native_proxy.check_origin({"sec-fetch-site": "same-origin"}, native_url="https://studio.example.com")


def test_p2_3_native_form_finite_bool_and_shared_upscale_bypass():
    from app.gpu import native_form

    assert native_form._parse_bool("false") is False
    assert native_form._parse_bool("0") is False
    assert native_form._parse_bool("off") is False
    assert native_form._parse_bool("true") is True
    assert native_form._parse_bool(True) is True
    assert native_form._finite_float("inf", 1.5) == 1.5
    assert native_form._finite_float("nan", 2.5) == 2.5
    assert native_form._finite_int("inf", 7) == 7
    assert native_form._finite_int(True, 9) == 9

    # Shared upscale node referenced by another downstream node must NOT be popped
    graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "in.png"}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x.pth"}},
        "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
        "4": {"class_type": "VAEEncode", "inputs": {"image": ["3", 0]}},
        "5": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}},
    }
    fields = [
        {
            "key": "pre_upscale_enabled",
            "node_id": "4",
            "input_name": "pre_upscale_enabled",
            "kind": "bool",
            "default": True,
            "virtual": "pre_upscale_bypass",
            "upscale_node_id": "3",
            "loader_node_id": "2",
            "orig_image_ref": ["1", 0],
        }
    ]
    out, resolved, _ = native_form.apply_form_values(graph, fields, {"pre_upscale_enabled": "false"})
    assert resolved["pre_upscale_enabled"] is False
    assert out["4"]["inputs"]["image"] == ["1", 0]
    assert "3" in out  # still referenced by node 5
    assert "2" in out  # still referenced by node 3


def test_p2_4_drive_stream_error_status_maps_401_to_502():
    from app import native_outputs_routes

    assert native_outputs_routes._drive_stream_error_status(401) == 502
    assert native_outputs_routes._drive_stream_error_status(403) == 502
    assert native_outputs_routes._drive_stream_error_status(404) == 404
    assert native_outputs_routes._drive_stream_error_status(416) == 416


def test_p2_5_attribution_drive_account_isolation(tmp_path: Path):
    store = Store(f"sqlite:///{tmp_path / 'attr.db'}")
    repo = Repository(store)
    native_output_attribution.record_relpath_attribution(
        store,
        "owner",
        "ComfyUI_00001_.png",
        workflow_key="comfy:wf_a.json",
        workflow_title="WF A",
        origin="create",
        drive_account_id="acct-A",
    )
    items = [{"id": "fid-b", "subfolder": "", "filename": "ComfyUI_00001_.png", "mime": "image/png"}]
    # Account B must NOT inherit Account A's relpath attribution
    res_b = native_output_attribution.bind_and_resolve_attributions(
        repo, "owner", items, drive_account_id="acct-B"
    )
    assert "fid-b" not in res_b
    # Account A DOES match
    res_a = native_output_attribution.bind_and_resolve_attributions(
        repo, "owner", [{"id": "fid-a", "subfolder": "", "filename": "ComfyUI_00001_.png", "mime": "image/png"}], drive_account_id="acct-A"
    )
    assert res_a["fid-a"]["workflow_key"] == "comfy:wf_a.json"
    store.engine.dispose()


def test_p2_6_workspace_path_hardening_and_graph_depth_limit():
    from app.common import APIError
    from app.gpu import native_workspace_rules

    for bad in [".hidden.json", "sub/.secret.json", "bad:name.json", "ctrl\x01.json", "a" * 256 + ".json"]:
        with pytest.raises(APIError):
            native_workspace_rules.validate_workflow_relpath(bad)

    for bad_plugin in ["bad:dir", "ctrl\x07dir", "a" * 256]:
        with pytest.raises(APIError):
            native_workspace_rules.validate_plugin_path(bad_plugin)

    # Deeply nested subgraph (> 64 levels) must terminate cleanly without RecursionError
    nested: dict = {"nodes": [{"type": "KSampler", "widgets_values": []}]}
    for _ in range(90):
        nested = {"nodes": [], "definitions": {"subgraphs": [nested]}}
    deps = native_workspace_rules.extract_workflow_dependencies(
        nested, telemetry_node_map={}, plugin_lookup={}, known_plugins=set()
    )
    assert isinstance(deps, dict) and "node_count" in deps


def test_p2_7_cloudflared_checksum_validation(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(native_runtime.shutil, "which", lambda _name: None)
    monkeypatch.setenv("CLOUDFLARED_VERSION", "../bad/ver")
    with pytest.raises(RuntimeError, match="CLOUDFLARED_VERSION"):
        native_runtime.install_cloudflared(tmp_path, SimpleNamespace())

    monkeypatch.setenv("CLOUDFLARED_VERSION", "2025.2.1")
    monkeypatch.setenv("CLOUDFLARED_SHA256", "not-a-hex-sha")
    with pytest.raises(RuntimeError, match="CLOUDFLARED_SHA256"):
        native_runtime.install_cloudflared(tmp_path, SimpleNamespace())


def test_p2_9_cli_and_mcp_accept_llm_api_reverse_provider():
    from colab_studio_client import cli, service

    parser = cli.build_parser()
    ns_cat = parser.parse_args(["reverse", "catalog", "--provider", "llm_api"])
    assert ns_cat.provider == "llm_api"
    ns_run = parser.parse_args([
        "reverse", "run", "--url", "https://example.com/a.png", "--provider", "llm_api", "--target-mode", "llm_api"
    ])
    assert ns_run.provider == "llm_api"
    assert ns_run.target_mode == "llm_api"

    captured: dict = {}

    class _FakeClient:
        def reverse_stage_url(self, url: str):
            return {"staged_image_id": "stg-1", "url": url}

        def reverse_submit(self, payload: dict, idempotency_key: str | None = None):
            captured.update(payload)
            return {"id": "job-llm-1", "state": "queued"}

    res = service.submit_image_reverse_job(_FakeClient(), url="https://example.com/a.png", provider="llm_api")
    assert res["job"]["id"] == "job-llm-1"
    assert captured["provider"] == "llm_api"
    assert captured["target_mode"] == "llm_api"
    assert "compute_spec" not in captured
