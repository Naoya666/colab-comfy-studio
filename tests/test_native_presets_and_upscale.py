"""Tests for built-in Native ComfyUI presets (Core 8 + Advanced 3), flexible upscale forms, and auto model prep."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "api") not in sys.path:
    sys.path.insert(0, str(ROOT / "api"))


def _setup(tmp_path: Path, monkeypatch):
    from app.config import settings
    from app.db import Store
    from app.gpu.repository import Repository
    from app.main import app as studio_app
    from app.studio_sessions import issue_studio_session

    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    monkeypatch.setattr(settings, "studio_password", "test-native-presets-pw")
    monkeypatch.setattr(settings, "session_secret", "test-native-presets-secret-0123456789")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(studio_app.state, "store", store, raising=False)
    monkeypatch.setattr(studio_app.state, "repo", repo, raising=False)
    token, _ = issue_studio_session(store)
    return studio_app, repo, {"Authorization": f"Bearer {token}"}


def test_all_11_builtin_presets_have_verified_hf_urls_and_forms():
    from app.gpu import native_form, native_presets

    summary = native_presets.list_presets()
    assert len(summary) == 15
    assert sum(1 for item in summary if item["tier"] == "core") == 8
    assert sum(1 for item in summary if item["tier"] == "advanced") == 7

    for item in summary:
        preset = native_presets.get_preset(item["id"])
        assert preset is not None
        assert preset["api_graph"]
        assert preset["models"]
        for model in preset["models"]:
            assert isinstance(model.get("url"), str) and model["url"].startswith("https://huggingface.co/")
        explicit = native_presets.explicit_dependencies_for_graph(preset["api_graph"], preset_id=preset["id"])
        assert len(explicit) == len(preset["models"])
        form = native_form.inspect_api_graph_form(preset["api_graph"], preset_id=preset["id"])
        assert form["fields"], f"Preset {preset['id']} should expose at least one editable form field"


def test_upscale_fast_flexible_scale_and_max_dim_rewiring():
    from app.gpu import native_form, native_presets

    preset = native_presets.get_preset("upscale-fast")
    assert preset is not None
    form = native_form.inspect_api_graph_form(preset["api_graph"], preset_id="upscale-fast")
    fields = form["fields"]
    by_key = {f["key"]: f for f in fields}
    assert {"image_1", "upscale_mode", "upscale_factor", "upscale_max_dimension", "upscale_model"} <= set(by_key)
    assert by_key["upscale_factor"]["default"] == 2.0
    assert "4x-AnimeSharp.safetensors" in (by_key["upscale_model"].get("options") or [])

    # Scale mode: 2.5x final -> scale_by = 2.5 / 4 = 0.625, dead max_dim node pruned
    patched_scale, resolved_scale, _ = native_form.apply_form_values(
        preset["api_graph"],
        fields,
        {
            "image_1": "photo.png",
            "upscale_mode": "scale",
            "upscale_factor": 2.5,
            "upscale_model": "4x-AnimeSharp.safetensors",
        },
    )
    assert resolved_scale["upscale_mode"] == "scale"
    assert resolved_scale["upscale_factor"] == 2.5
    assert patched_scale["4"]["inputs"]["scale_by"] == 0.625
    assert patched_scale["2"]["inputs"]["model_name"] == "4x-AnimeSharp.safetensors"
    assert patched_scale["6"]["inputs"]["images"] == ["4", 0]
    assert "5" not in patched_scale

    # Dynamic HF explicit dependency lookup follows the user-selected AnimeSharp model!
    explicit = native_presets.explicit_dependencies_for_graph(patched_scale, preset_id="upscale-fast")
    assert len(explicit) == 1
    assert explicit[0]["name"] == "4x-AnimeSharp.safetensors"
    assert "Kim2091/AnimeSharp" in explicit[0]["url"]

    # Max-dimension mode: 6144 rewires SaveImage to node 5 and prunes node 4
    patched_max, resolved_max, _ = native_form.apply_form_values(
        preset["api_graph"],
        fields,
        {
            "image_1": "photo.png",
            "upscale_mode": "max_dim",
            "upscale_max_dimension": 6144,
        },
    )
    assert resolved_max["upscale_mode"] == "max_dim"
    assert patched_max["5"]["inputs"]["largest_size"] == 6144
    assert patched_max["6"]["inputs"]["images"] == ["5", 0]
    assert "4" not in patched_max


def test_seedvr2_and_moss_refine_and_minimax_optional_images():
    from app.gpu import native_form, native_presets

    # SeedVR2: max_dim rewires BOTH SeedVR2Preprocess and SeedVR2PostProcessing
    sv = native_presets.get_preset("seedvr2-upscale")
    sv_fields = native_form.inspect_api_graph_form(sv["api_graph"], preset_id="seedvr2-upscale")["fields"]
    g_sv, _, _ = native_form.apply_form_values(
        sv["api_graph"],
        sv_fields,
        {
            "image_1": "blurry.png",
            "upscale_mode": "max_dim",
            "upscale_max_dimension": 3072,
            "seedvr2_model": "seedvr2_7b_sharp_int8_convrot.safetensors",
            "color_correction_method": "wavelet",
        },
    )
    assert g_sv["3"]["inputs"]["largest_size"] == 3072
    assert g_sv["4"]["inputs"]["resized_images"] == ["3", 0]
    assert g_sv["11"]["inputs"]["original_resized_images"] == ["3", 0]
    assert g_sv["11"]["inputs"]["color_correction_method"] == "wavelet"
    assert "2" not in g_sv
    sv_deps = native_presets.explicit_dependencies_for_graph(g_sv, preset_id="seedvr2-upscale")
    assert any(d["name"] == "seedvr2_7b_sharp_int8_convrot.safetensors" for d in sv_deps)

    # MOSS Refine: disabling pre-upscale bypasses ESRGAN & drops it from explicit deps
    mr = native_presets.get_preset("moss-image-refine")
    mr_fields = native_form.inspect_api_graph_form(mr["api_graph"], preset_id="moss-image-refine")["fields"]
    g_mr, _, _ = native_form.apply_form_values(
        mr["api_graph"],
        mr_fields,
        {"image_1": "portrait.png", "pre_upscale_enabled": False, "target_megapixels": 4.5},
    )
    assert g_mr["4"]["inputs"]["image"] == ["1", 0]
    assert g_mr["4"]["inputs"]["megapixels"] == 4.5
    assert "2" not in g_mr and "3" not in g_mr
    mr_deps = native_presets.explicit_dependencies_for_graph(g_mr, preset_id="moss-image-refine")
    assert not any(d["category"] == "upscale_models" for d in mr_deps)

    # MiniMax H3 I2V: leaving optional last_frame empty prunes node 2 and unlinks last_frame
    h3 = native_presets.get_preset("minimax-h3-i2v")
    h3_fields = native_form.inspect_api_graph_form(h3["api_graph"], preset_id="minimax-h3-i2v")["fields"]
    g_h3, _, _ = native_form.apply_form_values(
        h3["api_graph"],
        h3_fields,
        {"image_1": "first.png", "image_2": ""},
    )
    assert g_h3["1"]["inputs"]["image"] == "first.png"
    assert "2" not in g_h3
    assert "last_frame" not in g_h3["20"]["inputs"]


def test_preset_routes_import_schema_and_auto_prepare(monkeypatch, tmp_path):
    from app import native_model_api
    from app.gpu import native, native_workflow_prefs, native_workspace

    app, _repo, headers = _setup(tmp_path, monkeypatch)
    saved_offline: list[dict] = []

    def fake_import_offline(repo, owner_id, *, path, workflow, target="comfy", overwrite=False, account_id=None):
        saved_offline.append({"path": path, "target": target, "workflow": workflow})
        return {
            "mode": "offline",
            "source": target,
            "path": path,
            "drive_account_id": "acc-default",
            "file_id": f"fid-{target}",
            "size_bytes": 1234,
        }

    async def fake_write_warmup(request, repo, owner_id, *, api_path, api_graph, overwrite=True, account_id=None):
        native_workflow_prefs.upsert_cached_api_doc(
            repo, owner_id, api_path, api_graph, modified_at=1700000000.0, drive_account_id="acc-default"
        )
        return {"mode": "offline", "source": "warmup", "path": api_path, "drive_account_id": "acc-default"}

    from app import native_workflow_routes

    monkeypatch.setattr(native, "active_lease", lambda repo, owner_id: None)
    monkeypatch.setattr(native_workflow_prefs, "resolve_drive_account_id", lambda *a, **kw: "acc-default")
    monkeypatch.setattr(native_workspace, "import_workflow_offline", fake_import_offline)
    monkeypatch.setattr(native_workflow_routes, "_write_warmup_api_doc", fake_write_warmup)

    with TestClient(app) as client:
        # 1. List presets before import
        r_list = client.get("/api/gpu/native/presets", headers=headers)
        assert r_list.status_code == 200
        presets = r_list.json()["data"]["presets"]
        assert len(presets) == 15
        upscale_row = next(p for p in presets if p["id"] == "upscale-fast")
        assert upscale_row["installed"] is False

        # 2. One-click import upscale-fast
        r_imp = client.post("/api/gpu/native/presets/upscale-fast/import", json={}, headers=headers)
        assert r_imp.status_code == 201
        imp_data = r_imp.json()["data"]
        assert imp_data["preset_id"] == "upscale-fast"
        assert imp_data["path"] == "presets/upscale-fast.json"
        assert imp_data["bound_api_path"] == "presets/upscale-fast.json"

        # 3. Preset list now shows installed=True
        r_list2 = client.get("/api/gpu/native/presets", headers=headers)
        upscale_row2 = next(p for p in r_list2.json()["data"]["presets"] if p["id"] == "upscale-fast")
        assert upscale_row2["installed"] is True

        # 4. Quick-Create schema loads from local cache and exposes upscale controls
        r_schema = client.get(
            "/api/gpu/native/create/schema",
            params={"source": "comfy", "path": "presets/upscale-fast.json"},
            headers=headers,
        )
        assert r_schema.status_code == 200
        schema_data = r_schema.json()["data"]
        assert schema_data["runnable"] is True
        assert schema_data["preset_id"] == "upscale-fast"
        field_keys = [f["key"] for f in schema_data["fields"]]
        assert "upscale_mode" in field_keys
        assert "upscale_factor" in field_keys
        assert "upscale_max_dimension" in field_keys
        assert "upscale_model" in field_keys

        # 5. Quick-Create auto model preparation forwards patched graph + verified HF URL
        captured_start: dict = {}
        fake_lease = {
            "id": "lease-1",
            "owner_id": "owner",
            "native_ready": True,
            "native_draining": False,
            "native_drive_account_id": "acc-default",
        }
        monkeypatch.setattr(native, "active_lease", lambda repo, owner_id: fake_lease)
        monkeypatch.setattr(native, "lease_storage", lambda repo, lease: {"model_storage_mode": "local"})
        monkeypatch.setattr(native, "begin_write", lambda *a, **kw: None)
        monkeypatch.setattr(native, "update_write", lambda *a, **kw: None)

        async def fake_backend_async(repo, owner_id, lease, app_obj):
            return "http://127.0.0.1:8188", {"Authorization": "Bearer test"}

        async def fake_start(client_obj, base, auth, repo, lease, workflow, dependencies, *, visual, workflow_ref=None):
            captured_start["workflow"] = workflow
            captured_start["dependencies"] = dependencies
            captured_start["visual"] = visual
            return {
                "id": "prep-job-1",
                "state": "preparing",
                "models": [
                    {
                        "category": "upscale_models",
                        "name": "4x-AnimeSharp.safetensors",
                        "state": "downloading",
                        "source": "external",
                    }
                ],
            }

        monkeypatch.setattr(native, "backend_async", fake_backend_async)
        monkeypatch.setattr(native_model_api, "headers", lambda *a, **kw: {"X-Studio-Model-Channel": "ch"})
        monkeypatch.setattr(native_model_api, "start", fake_start)

        r_prep = client.post(
            "/api/gpu/native/create/prepare",
            json={
                "source": "comfy",
                "path": "presets/upscale-fast.json",
                "values": {
                    "image_1": "sample.png",
                    "upscale_mode": "scale",
                    "upscale_factor": 3.0,
                    "upscale_model": "4x-AnimeSharp.safetensors",
                },
            },
            headers=headers,
        )
        assert r_prep.status_code == 202
        prep_data = r_prep.json()["data"]
        assert prep_data["id"] == "prep-job-1"
        assert prep_data["state"] == "preparing"
        assert captured_start["visual"] is False
        assert captured_start["workflow"]["prompt"]["4"]["inputs"]["scale_by"] == 0.75
        assert "5" not in captured_start["workflow"]["prompt"]
        assert len(captured_start["dependencies"]) == 1
        assert captured_start["dependencies"][0]["name"] == "4x-AnimeSharp.safetensors"
        assert captured_start["dependencies"][0]["url"].startswith("https://huggingface.co/Kim2091/AnimeSharp/")

        # Real Colab /studio_native/models/prepare only returns {"id": ident} without state/models.
        # Ensure /create/prepare normalizes it so the Create page polls /model-preparation/{id}.
        async def fake_start_id_only(client_obj, base, auth, repo, lease, workflow, dependencies, *, visual, workflow_ref=None):
            return {"id": "a" * 32}

        monkeypatch.setattr(native_model_api, "start", fake_start_id_only)
        r_prep2 = client.post(
            "/api/gpu/native/create/prepare",
            json={
                "source": "comfy",
                "path": "presets/upscale-fast.json",
                "values": {
                    "image_1": "sample.png",
                    "upscale_mode": "scale",
                    "upscale_factor": 3.0,
                    "upscale_model": "4x-AnimeSharp.safetensors",
                },
            },
            headers=headers,
        )
        assert r_prep2.status_code == 202
        prep_data2 = r_prep2.json()["data"]
        assert prep_data2["id"] == "a" * 32
        assert prep_data2["state"] == "preparing"
        assert prep_data2["models"] == []


def test_model_library_inspect_workflow_enriches_preset_hf_links(monkeypatch, tmp_path):
    from app.db import Store
    from app.gpu import native_presets
    from app.gpu.model_library import ModelLibrary
    from app.gpu.repository import Repository

    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    lib = ModelLibrary(repo, "owner")
    preset = native_presets.get_preset("anima-base-t2i")
    assert preset is not None
    res = lib.inspect_workflow({"prompt": preset["api_graph"]})
    deps = res.get("dependencies") or []
    assert len(deps) == 3
    for dep in deps:
        assert dep.get("source_hint", "").startswith("https://huggingface.co/")


def test_list_native_presets_ignores_orphaned_prefs_when_workspace_cache_authoritative(monkeypatch, tmp_path):
    from app.gpu import native, native_workflow_prefs, native_workspace_cache

    app, repo, headers = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(native, "active_lease", lambda r, o: None)
    monkeypatch.setattr(native_workflow_prefs, "resolve_drive_account_id", lambda *a, **kw: "acc-1")

    # Seed an orphaned pref pointing to a deleted comfy workflow + a valid installed preset
    native_workflow_prefs.update_prefs(
        repo,
        "owner",
        {
            "items": [
                {
                    "source": "comfy",
                    "path": "__accept_sdxl_t2i.json",
                    "display_name": "Illustrious / SDXL 文生图",
                    "preset_id": "illustrious-sdxl-t2i",
                    "category": "预设 · 文生图",
                },
                {
                    "source": "comfy",
                    "path": "presets/anima-base-t2i.json",
                    "display_name": "Anima Base 文生图",
                    "preset_id": "anima-base-t2i",
                    "category": "预设 · 文生图",
                },
            ]
        },
        drive_account_id="acc-1",
    )

    # Authoritative workspace cache: __accept_sdxl_t2i.json only exists in warmup (not active comfy),
    # presets/anima-base-t2i.json exists in active, and presets/upscale-fast.json exists only in warmup.
    native_workspace_cache.save_persisted_workspace_cache(
        repo,
        "owner",
        "acc-1",
        keep_history=5,
        overview_payload={
            "workflows": {
                "active": [{"path": "presets/anima-base-t2i.json", "node_count": 10}],
                "archived": [],
                "warmup": [
                    {"path": "__accept_sdxl_t2i.json", "node_count": 8},
                    {"path": "presets/upscale-fast.json", "node_count": 6},
                ],
            }
        },
        workflow_files={},
    )

    with TestClient(app) as client:
        resp = client.get("/api/gpu/native/presets", headers=headers)
        assert resp.status_code == 200
        by_id = {p["id"]: p for p in resp.json()["data"]["presets"]}

        # Orphaned comfy:__accept_sdxl_t2i.json must NOT mark illustrious-sdxl-t2i as installed
        assert by_id["illustrious-sdxl-t2i"]["installed"] is False
        assert by_id["illustrious-sdxl-t2i"]["installed_path"] is None

        # Actually present comfy preset IS installed
        assert by_id["anima-base-t2i"]["installed"] is True
        assert by_id["anima-base-t2i"]["installed_source"] == "comfy"
        assert by_id["anima-base-t2i"]["installed_path"] == "presets/anima-base-t2i.json"

        # Default-path fallback matched only in warmup reports installed_source="warmup"
        assert by_id["upscale-fast"]["installed"] is True
        assert by_id["upscale-fast"]["installed_source"] == "warmup"
        assert by_id["upscale-fast"]["installed_path"] == "presets/upscale-fast.json"


def test_h3_keyframes_continue_ref2v_seedvr2_video_and_save_video_crf():
    from app.gpu import native_form, native_presets

    save_video_crf_obj_info = {
        "SaveVideo": {
            "input": {
                "required": {
                    "format": [
                        "COMFY_DYNAMICCOMBO_V3",
                        {
                            "options": [
                                {
                                    "key": "mp4",
                                    "inputs": {
                                        "codec": [
                                            "COMFY_DYNAMICCOMBO_V3",
                                            {
                                                "options": [
                                                    {
                                                        "key": "h264",
                                                        "inputs": {
                                                            "encoding": [
                                                                "COMFY_DYNAMICCOMBO_V3",
                                                                {
                                                                    "options": [
                                                                        {
                                                                            "key": "re-encode",
                                                                            "inputs": {"crf": ["FLOAT", {"default": 19}]},
                                                                        }
                                                                    ]
                                                                },
                                                            ]
                                                        },
                                                    }
                                                ]
                                            },
                                        ]
                                    },
                                }
                            ]
                        },
                    ]
                }
            }
        }
    }

    # 1. Route A: multi-keyframe (4 images) + 32px/17k+5 alignment + SaveVideo CRF 12
    h3_i2v = native_presets.get_preset("minimax-h3-i2v")
    assert h3_i2v is not None
    i2v_schema = native_form.inspect_api_graph_form(h3_i2v["api_graph"], preset_id="minimax-h3-i2v")
    assert i2v_schema["video_profile"]["h3_mode"] == "keyframes"
    assert i2v_schema["video_profile"]["has_save_video"] is True

    g_kf, res_kf, _ = native_form.apply_form_values(
        h3_i2v["api_graph"],
        i2v_schema["fields"],
        {
            "width": 550,
            "height": 950,
            "length": 190,
            "video_crf": "12",
            "h3_keyframes": [
                {"image": "kf0.png"},
                {"image": "kf1.png"},
                {"image": "kf2.png"},
                {"image": "kf3.png"},
            ],
        },
        object_info=save_video_crf_obj_info,
    )
    assert g_kf["20"]["inputs"]["width"] == 544
    assert g_kf["20"]["inputs"]["height"] == 960
    assert g_kf["20"]["inputs"]["length"] == 192  # 5 + 17*11
    assert res_kf["length"] == 192
    # First & last frames wired to MiniMaxH3ImageToVideo, middle 2 via MiniMaxH3AddGuide
    assert "first_frame" in g_kf["20"]["inputs"]
    assert "last_frame" in g_kf["20"]["inputs"]
    guides = [n for n in g_kf.values() if n.get("class_type") == "MiniMaxH3AddGuide"]
    assert len(guides) == 2
    assert sorted(n["inputs"]["frame_idx"] for n in guides) == [64, 127]
    # BasicGuider (node 24) rewired to tail of guide chain
    assert g_kf["24"]["inputs"]["conditioning"][0].startswith("h3_guide_")
    # SaveVideo upgraded to mp4/h264/re-encode CRF 12
    assert g_kf["29"]["inputs"]["format"] == "mp4"
    assert g_kf["29"]["inputs"]["format.codec"] == "h264"
    assert g_kf["29"]["inputs"]["format.codec.encoding"] == "re-encode"
    assert g_kf["29"]["inputs"]["format.codec.encoding.crf"] == 12.0

    # 2. Route B: minimax-h3-continue (LoadVideo + 22 overlap frames + 2 target keyframes)
    h3_cont = native_presets.get_preset("minimax-h3-continue")
    assert h3_cont is not None
    cont_schema = native_form.inspect_api_graph_form(h3_cont["api_graph"], preset_id="minimax-h3-continue")
    assert cont_schema["video_profile"]["h3_mode"] == "continue"
    assert any(f["kind"] == "video" and f["section"] == "video" for f in cont_schema["fields"])

    g_cont, res_cont, _ = native_form.apply_form_values(
        h3_cont["api_graph"],
        cont_schema["fields"],
        {
            "video_1": "clip_part1.mp4",
            "length": 124,
            "h3_continue_frames": "22",
            "h3_keyframes": [{"image": "mid.png"}, {"image": "end.png"}],
        },
        object_info=save_video_crf_obj_info,
    )
    assert g_cont["1"]["inputs"]["file"] == "clip_part1.mp4"
    assert g_cont["3"]["inputs"]["batch_index"] == -22
    assert g_cont["3"]["inputs"]["length"] == 22
    assert g_cont["4"]["inputs"]["start_index"] == -0.9167
    assert g_cont["4"]["inputs"]["duration"] == 0.9167
    assert "first_frame" not in g_cont["20"]["inputs"]
    assert "last_frame" in g_cont["20"]["inputs"]
    # Existing guide node 30 remains, plus 1 new guide for mid.png chained after node 30
    extra_guides = [k for k, n in g_cont.items() if n.get("class_type") == "MiniMaxH3AddGuide" and k != "30"]
    assert len(extra_guides) == 1
    assert g_cont[extra_guides[0]]["inputs"]["positive"] == ["30", 0]
    assert g_cont["24"]["inputs"]["conditioning"] == [extra_guides[0], 0]
    assert res_cont["h3_continue_frames"] == "22"

    # 3. Ref2V: dynamic 5 reference images (ref_images.ref_image_0..4) + orphan cleanup
    h3_ref = native_presets.get_preset("minimax-h3-ref2v")
    assert h3_ref is not None
    ref_schema = native_form.inspect_api_graph_form(h3_ref["api_graph"], preset_id="minimax-h3-ref2v")
    assert ref_schema["video_profile"]["h3_mode"] == "ref"
    g_ref, _, _ = native_form.apply_form_values(
        h3_ref["api_graph"],
        ref_schema["fields"],
        {"h3_ref_images": ["r1.png", "r2.png", "r3.png", "r4.png", "r5.png"]},
    )
    ref_inputs = g_ref["20"]["inputs"]
    for i in range(5):
        link = ref_inputs[f"ref_images.ref_image_{i}"]
        assert g_ref[link[0]]["inputs"]["image"] == f"r{i + 1}.png"
    assert "1" not in g_ref and "2" not in g_ref and "3" not in g_ref

    # 4. SeedVR2 Video Upscale: LoadVideo + max_dim default + synced temporal/tile size + SaveVideo CRF
    sv_vid = native_presets.get_preset("seedvr2-video-upscale")
    assert sv_vid is not None
    sv_schema = native_form.inspect_api_graph_form(sv_vid["api_graph"], preset_id="seedvr2-video-upscale")
    assert sv_schema["video_profile"]["seedvr2_video"] is True
    g_sv, _, _ = native_form.apply_form_values(
        sv_vid["api_graph"],
        sv_schema["fields"],
        {
            "video_1": "raw_480p.mp4",
            "upscale_mode": "max_dim",
            "upscale_max_dimension": 1920,
            "seedvr2_temporal_size": 16,
            "seedvr2_tile_size": 384,
            "video_crf": "18",
        },
        object_info=save_video_crf_obj_info,
    )
    assert g_sv["1"]["inputs"]["file"] == "raw_480p.mp4"
    assert g_sv["3"]["inputs"]["largest_size"] == 1920
    assert "2" not in g_sv
    assert g_sv["7"]["inputs"]["temporal_size"] == 16
    assert g_sv["10"]["inputs"]["temporal_size"] == 16
    assert g_sv["7"]["inputs"]["tile_size"] == 384
    assert g_sv["10"]["inputs"]["tile_size"] == 384
    assert g_sv["15"]["inputs"]["format.codec.encoding.crf"] == 18.0


def test_upload_native_create_video_route(monkeypatch, tmp_path):
    from app.gpu import native

    app, _repo, headers = _setup(tmp_path, monkeypatch)
    uploaded_payloads: list[dict] = []

    class FakeResp:
        status_code = 200

        def json(self):
            return {"name": "clip.mp4", "subfolder": "", "type": "input"}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, data=None, files=None, timeout=None):
            uploaded_payloads.append({"url": url, "data": data, "files": files})
            return FakeResp()

    async def fake_backend_async(repo, owner_id, lease, app_obj):
        return "http://127.0.0.1:8188", {}

    from app import native_route_helpers

    monkeypatch.setattr(native_route_helpers, "_require_ready_native_lease", lambda repo, uid: {"id": "lease-1"})
    monkeypatch.setattr(native, "begin_write", lambda *a, **kw: None)
    monkeypatch.setattr(native, "update_write", lambda *a, **kw: None)
    monkeypatch.setattr(native, "backend_async", fake_backend_async)
    monkeypatch.setattr(native_route_helpers, "_http_client", lambda app_obj, **kw: FakeClient())

    mp4_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    with TestClient(app) as client:
        ok_resp = client.post(
            "/api/gpu/native/create/upload-video",
            headers=headers,
            files={"file": ("demo.mp4", mp4_bytes, "video/mp4")},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["data"]["name"] == "clip.mp4"
        assert uploaded_payloads[0]["url"].endswith("/upload/image")
        assert uploaded_payloads[0]["files"]["image"][2] == "video/mp4"

        bad_resp = client.post(
            "/api/gpu/native/create/upload-video",
            headers=headers,
            files={"file": ("not_video.txt", b"hello world text", "text/plain")},
        )
        assert bad_resp.status_code == 422
