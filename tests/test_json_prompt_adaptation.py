"""Tests for structured JSON prompt adaptation across manifest, fixed prompts, Creation API, and gallery."""

from __future__ import annotations

import copy
import json

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.creation_api import check
from app.db import Store
from app.gpu.fixed_prompts import normalize_fixed_prompts, save_fixed_prompts
from app.gpu.json_prompt import (
    apply_fixed_prompts_server,
    merge_json_prompt,
    parse_json_prompt,
    prune_empty_json,
    serialize_json_prompt,
)
from app.gpu.manifest import bind_parameters, resolve_parameters, validate_manifest
from app.gpu.repository import Repository
from app.main import app


def _moss_json_workflow_bundle():
    default_prompt = {
        "summary": {
            "meta": ["anime illustration"],
            "canvas": "single",
            "caption": "A girl standing in a sunlit courtyard.",
        },
        "shot": {
            "camera": "medium shot",
            "composition": "centered",
        },
        "items": [
            {"label": "character", "caption": "blonde hair, white dress"},
        ],
    }
    manifest = {
        "workflow_key": "moss-json-test",
        "model_id": "moss-json-model",
        "version": "1.0.0",
        "title": "MOSS 结构化 JSON 测试",
        "compute_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
        "parameters": {
            "prompt": {
                "type": "json",
                "label": "结构化提示词",
                "binding": {"node": "6", "input": "text"},
                "required": True,
                "json_serialize": "compact",
                "json_prune_empty": True,
                "json_schema": {
                    "type": "object",
                    "properties": {
                        "summary": {
                            "type": "object",
                            "label": "总览",
                            "properties": {
                                "meta": {"type": "array", "items": {"type": "string"}},
                                "canvas": {"type": "string", "enum": ["single", "grid"]},
                                "caption": {"type": "string", "multiline": True},
                            },
                        },
                        "shot": {
                            "type": "object",
                            "label": "镜头",
                            "properties": {
                                "camera": {"type": "string"},
                                "composition": {"type": "string"},
                            },
                        },
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": {"type": "string"},
                                    "caption": {"type": "string"},
                                },
                            },
                        },
                    },
                },
                "default": json.dumps(default_prompt, ensure_ascii=False, separators=(",", ":")),
            },
            "negative": {
                "type": "string",
                "label": "负面提示词",
                "binding": {"node": "7", "input": "text"},
                "default": "lowres, blurry",
            },
            "seed": {
                "type": "integer",
                "binding": {"node": "9", "input": "seed"},
                "default": 42,
                "min": 0,
                "max": 4294967295,
            },
        },
    }
    api_graph = {
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": manifest["parameters"]["prompt"]["default"]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "lowres, blurry"}},
        "9": {"class_type": "KSampler", "inputs": {"seed": 42}},
    }
    object_info = {
        "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {"multiline": True}]}}, "output": ["CONDITIONING"]},
        "KSampler": {"input": {"required": {"seed": ["INT", {"min": 0, "max": 4294967295}]}}, "output": ["LATENT"]},
    }
    return manifest, api_graph, object_info


def test_json_prompt_parse_prune_serialize_and_merge():
    # Fence stripping & object acceptance
    fenced = '```json\n{\n  "summary": {"caption": "hello", "empty": ""},\n  "count": 0,\n  "flag": false\n}\n```'
    parsed = parse_json_prompt(fenced)
    assert parsed["summary"]["caption"] == "hello"
    pruned = prune_empty_json(parsed)
    assert "empty" not in pruned["summary"]
    assert pruned["count"] == 0
    assert pruned["flag"] is False
    assert serialize_json_prompt(fenced) == '{"summary":{"caption":"hello"},"count":0,"flag":false}'

    # Rejects plain text, malformed JSON, and scalar JSON
    with pytest.raises(ValueError):
        parse_json_prompt("just plain english description")
    with pytest.raises(ValueError):
        parse_json_prompt('{"broken": ')
    with pytest.raises(ValueError):
        parse_json_prompt('"just a string"')

    # Merge semantics: main first, append fixed on shared strings, enum keeps main, arrays dedup
    schema = {
        "type": "object",
        "properties": {
            "summary": {
                "type": "object",
                "properties": {
                    "canvas": {"type": "string", "enum": ["single", "grid"]},
                    "meta": {"type": "array", "items": {"type": "string"}},
                    "caption": {"type": "string"},
                },
            },
            "shot": {"type": "object", "properties": {"camera": {"type": "string"}}},
        },
    }
    main_obj = {
        "summary": {
            "meta": ["anime illustration"],
            "canvas": "single",
            "caption": "a girl under cherry blossoms",
        },
        "shot": {"camera": ""},
        "items": [{"label": "character", "caption": "blue eyes"}],
    }
    fixed_obj = {
        "summary": {
            "meta": ["Anime Illustration", "soft cel shading"],
            "canvas": "grid",
            "caption": "cinematic rim light",
        },
        "shot": {"camera": "close-up portrait", "lighting": "warm sunset"},
        "items": [
            {"label": "character", "caption": "blue eyes"},
            {"label": "photo_background", "caption": "misty twilight"},
        ],
    }
    merged = merge_json_prompt(main_obj, fixed_obj, separator="comma", schema=schema)
    assert merged["summary"]["meta"] == ["anime illustration", "soft cel shading"]
    assert merged["summary"]["canvas"] == "single"  # enum: main wins
    assert merged["summary"]["caption"] == "a girl under cherry blossoms, cinematic rim light"  # main first, append fixed
    assert merged["shot"]["camera"] == "close-up portrait"  # empty main takes fixed
    assert merged["shot"]["lighting"] == "warm sunset"  # missing key added
    assert len(merged["items"]) == 2
    assert merged["items"][0]["label"] == "character"
    assert merged["items"][1]["label"] == "photo_background"

    # Arbitrary custom keys work identically without schema
    custom = merge_json_prompt(
        {"hero": {"name": "Rin", "mood": "calm"}, "tags": ["portrait"]},
        {"hero": {"mood": "dreamy", "style": "watercolor"}, "tags": ["watercolor"]},
    )
    assert custom["hero"]["mood"] == "calm, dreamy"
    assert custom["hero"]["style"] == "watercolor"
    assert custom["tags"] == ["portrait", "watercolor"]


def test_manifest_validates_and_binds_json_parameter():
    manifest, graph, info = _moss_json_workflow_bundle()
    validated = validate_manifest(manifest, graph, info)
    assert validated["parameters"]["prompt"]["type"] == "json"

    # Accepts dict or fenced pretty JSON string and binds compact JSON string to STRING node input
    resolved = resolve_parameters(
        validated,
        {
            "prompt": '```json\n{"summary": {"caption": "fox girl", "unused": ""}, "items": []}\n```',
            "seed": 7,
        },
    )
    assert resolved["prompt"] == '{"summary":{"caption":"fox girl"}}'
    bound = bind_parameters(validated, graph, resolved)
    assert isinstance(bound["6"]["inputs"]["text"], str)
    assert bound["6"]["inputs"]["text"] == '{"summary":{"caption":"fox girl"}}'

    # Rejects plain text for JSON parameter
    with pytest.raises(ValueError, match="JSON"):
        resolve_parameters(validated, {"prompt": "a fox girl in plain text"})


def test_fixed_prompts_json_mode_validation():
    ok_cfg = normalize_fixed_prompts({
        "positive": {
            "enabled": True,
            "text": '{"summary": {"meta": ["soft cel"]}}',
            "position": "suffix",
            "separator": "comma",
            "mode": "json",
        },
        "negative": {
            "enabled": True,
            "text": "lowres",
            "position": "prefix",
            "separator": "comma",
        },
    })
    assert ok_cfg["positive"]["mode"] == "json"
    assert "mode" not in ok_cfg["negative"]

    with pytest.raises(ValueError, match="JSON"):
        normalize_fixed_prompts({
            "positive": {
                "enabled": True,
                "text": "not valid json",
                "position": "suffix",
                "separator": "comma",
                "mode": "json",
            }
        })


def test_creation_api_strict_422_json_and_optional_fixed_merge(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "creation_comfy_url", "https://creation.test")
    monkeypatch.setattr(settings, "studio_api_token", "admin-test")
    dburl = f"sqlite:///{tmp_path / 'creation-json.db'}"
    store = Store(dburl)
    monkeypatch.setattr(app.state, "store", store, raising=False)
    repo = Repository(store)

    manifest, graph, info = _moss_json_workflow_bundle()
    validated = validate_manifest(manifest, graph, info)
    wf = repo.create(
        "workflows",
        "owner",
        {
            "workflow_key": "moss-json-test",
            "workflow_version": "1.0.0",
            "model_id": "moss-json-model",
            "state": "published",
            "review_approved": True,
            "smoke_test_kind": "real",
            "active": True,
            "sha256": "json-test-sha",
            "manifest": validated,
            "api_graph": graph,
            "object_info": info,
        },
    )
    repo.create("models", "owner", {"model_id": "moss-json-model", "enabled": True})

    # 1. check() accepts fenced JSON and raw dict, rejects plain English with INVALID_JSON_PROMPT
    fenced_graph = copy.deepcopy(graph)
    fenced_graph["6"]["inputs"]["text"] = '```json\n{"summary": {"caption": "moonlit shrine"}}\n```'
    matched = check(fenced_graph, [wf])
    assert matched["status"] == "matched"
    assert matched["matches"][0]["params"]["prompt"] == '{"summary":{"caption":"moonlit shrine"}}'
    assert matched["matches"][0]["json_params"] == ["prompt"]

    dict_graph = copy.deepcopy(graph)
    dict_graph["6"]["inputs"]["text"] = {"summary": {"caption": "direct object"}}
    matched_dict = check(dict_graph, [wf])
    assert matched_dict["status"] == "matched"
    assert matched_dict["matches"][0]["params"]["prompt"] == '{"summary":{"caption":"direct object"}}'

    bad_graph = copy.deepcopy(graph)
    bad_graph["6"]["inputs"]["text"] = "a fox girl in a garden, masterpiece"
    failed = check(bad_graph, [wf])
    assert failed["status"] == "unmatched"
    assert failed["differences"][0]["error_code"] == "INVALID_JSON_PROMPT"

    base = "/api/gpu/creation-api"
    admin_auth = {"Authorization": "Bearer admin-test"}

    with TestClient(app) as client:
        status = client.get(base, headers=admin_auth).json()["data"]
        assert status["workflows"][0]["has_json_prompt"] is True
        assert status["config"]["apply_fixed_prompts"] is False

        # Export template endpoint
        tpl_resp = client.get(f"{base}/workflows/{wf['id']}/template", headers=admin_auth)
        assert tpl_resp.status_code == 200
        tpl = tpl_resp.json()["data"]
        assert tpl["api_template"]["6"]["inputs"]["text"] == "%prompt%"
        assert tpl["api_template"]["7"]["inputs"]["text"] == "%negative_prompt%"
        assert tpl["json_params"][0]["key"] == "prompt"
        assert tpl["json_params"][0]["default_example"]["summary"]["canvas"] == "single"

        # Create API key
        key_row = client.post(
            base + "/keys",
            headers=admin_auth,
            json={"name": "LLM Client", "workflow_ids": [wf["id"]]},
        ).json()["data"]
        api_headers = {"Authorization": "Bearer " + key_row["token"], "Host": "creation.test"}

        # Strict 422 when LLM emits non-JSON plain text
        bad_resp = client.post("/prompt", headers=api_headers, json={"prompt": bad_graph})
        assert bad_resp.status_code == 422
        assert bad_resp.json()["error"]["type"] == "INVALID_JSON_PROMPT"

        # Enable apply_fixed_prompts and save a fixed JSON fragment in Creation API's project
        cfg = {**status["config"], "apply_fixed_prompts": True}
        assert client.put(base + "/config", headers=admin_auth, json=cfg).status_code == 200

        # Ensure Creation API default project exists & save fixed JSON fragment for it
        project_id = status["default_project_id"]
        save_fixed_prompts(
            store,
            "owner",
            project_id,
            wf["id"],
            {
                "positive": {
                    "enabled": True,
                    "text": '{"summary":{"meta":["soft cel"],"caption":"ethereal glow"},"shot":{"camera":"close-up"}}',
                    "position": "suffix",
                    "separator": "comma",
                    "mode": "json",
                },
                "negative": {
                    "enabled": True,
                    "text": "watermark",
                    "position": "suffix",
                    "separator": "comma",
                },
            },
        )

        # /check previews merged JSON when apply_fixed_prompts is enabled
        chk = client.post(
            base + "/check",
            headers=admin_auth,
            json={"workflow": fenced_graph, "key_id": key_row["id"]},
        ).json()["data"]
        assert chk["status"] == "matched"
        merged_preview = json.loads(chk["matches"][0]["merged_params"]["prompt"])
        assert merged_preview["summary"]["caption"] == "moonlit shrine, ethereal glow"
        assert merged_preview["summary"]["meta"] == ["soft cel"]
        assert merged_preview["shot"]["camera"] == "close-up"
        assert chk["matches"][0]["merged_params"]["negative"] == "lowres, blurry, watermark"

        # Direct server helper verification for Creation API submission path
        merged_params, comp = apply_fixed_prompts_server(
            validated["parameters"],
            matched["matches"][0]["params"],
            {
                "positive": {
                    "enabled": True,
                    "text": '{"summary":{"meta":["soft cel"],"caption":"ethereal glow"}}',
                    "position": "suffix",
                    "separator": "comma",
                    "mode": "json",
                },
                "negative": {
                    "enabled": True,
                    "text": "watermark",
                    "position": "suffix",
                    "separator": "comma",
                },
            },
        )
        assert json.loads(merged_params["prompt"])["summary"]["caption"] == "moonlit shrine, ethereal glow"
        assert comp["positive"]["mode"] == "json"
        assert comp["negative"]["mode"] == "text"


def test_gallery_search_preserves_long_json_prompt():
    from app.asset_routes import _extract_job_search_fields

    long_tail = "unique_starlight_lantern_token"
    payload = {
        "summary": {"caption": "x" * 2400},
        "items": [{"label": "photo_background", "caption": long_tail}],
    }
    job = {
        "model_id": "moss-json-model",
        "snapshot": {"resolved_params": {"prompt": json.dumps(payload, separators=(",", ":")), "seed": 99}},
    }
    fields = _extract_job_search_fields(job)
    assert long_tail in fields["prompt"]
    assert fields["resolved_seed"] == 99
