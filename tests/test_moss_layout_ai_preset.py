"""Tests for MOSS Layout AI preset (`builtin:creation_moss_layout`) and numbered-box context macro."""

from __future__ import annotations

import json
import socket
from typing import Any

import httpx
import pytest
from app.common import current_user
from app.db import Store
from app.integrations import openai_compat
from app.llm_presets import BUILTIN_PRESETS, parse_llm_output
from app.llm_runner import wait_generation
from app.llm_workflow_context import build_moss_layout_context
from app.main import app
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

OWNER = "moss-layout-owner"


def _make_sse_body(chunks: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


async def _public_resolver(host: str, port: int, type: int = socket.SOCK_STREAM):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


@pytest.fixture
def moss_llm_env(tmp_path, monkeypatch):
    from app.config import settings

    fkey = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "encryption_key", fkey)
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setenv("LLM_ALLOW_PRIVATE_ENDPOINTS", "0")
    monkeypatch.setenv("LLM_ALLOWED_PRIVATE_HOSTS", "")
    monkeypatch.setenv("LLM_HTTP_PROXY", "")
    monkeypatch.setenv("LLM_TRUST_ENV_PROXY", "0")

    store = Store(f"sqlite:///{tmp_path / 'moss_llm.sqlite'}")
    monkeypatch.setattr(app.state, "store", store, raising=False)
    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": OWNER, "role": "admin"})

    yield store

    monkeypatch.setattr(openai_compat, "_TEST_RESOLVER", None)
    monkeypatch.setattr(openai_compat, "_TEST_TRANSPORT", None)


def test_builtin_moss_layout_preset_registered():
    ids = {p["id"] for p in BUILTIN_PRESETS}
    assert "builtin:creation_moss_layout" in ids
    preset = next(p for p in BUILTIN_PRESETS if p["id"] == "builtin:creation_moss_layout")
    assert preset["scope"] == "creation"
    assert preset["output_mode"] == "workflow_json"
    assert any("{{moss_layout_context}}" in blk["content"] for blk in preset["messages"])


def test_build_moss_layout_context_from_locked_four_box_draft():
    draft = {
        "width": 832,
        "height": 1248,
        "canvas": "multi_panel",
        "lock_coordinates": True,
        "summary": {"meta": ["comic", "manga"], "caption": "Ink wash style"},
        "items": [
            {"index": 1, "label": "character", "bbox": [32, 48, 400, 600], "caption": "Box 1"},
            {"index": 2, "label": "text", "bbox": [432, 48, 800, 260], "text": "夜雨长安", "caption": "Title"},
            {"index": 3, "label": "object", "bbox": [32, 640, 400, 1200], "caption": "Lantern"},
            {"index": 4, "label": "character", "bbox": [432, 640, 800, 1200], "caption": "Close-up"},
        ],
    }
    ctx = build_moss_layout_context({"width": 832, "height": 1248, "moss_layout_draft": draft}, "")
    assert "Canvas size: 832 × 1248 px" in ctx
    assert "Canvas mode: multi_panel" in ctx
    assert "Coordinate mode: LOCKED (4 user-placed boxes)" in ctx
    assert "#1 [character] bbox=[32, 48, 400, 600]" in ctx
    assert "#2 [text] bbox=[432, 48, 800, 260]" in ctx
    assert 'current text="夜雨长安"' in ctx
    assert "#4 [character] bbox=[432, 640, 800, 1200]" in ctx


def test_build_moss_layout_context_from_compiled_centralized_prompt():
    compiled = json.dumps(
        {
            "summary": {"canvas": "single", "caption": "Dark fantasy poster"},
            "items": [
                {"label": "text", "caption": "Calligraphy", "text": "山海", "bbox": [-560, -366, -120, -66]},
                {"label": "character", "caption": "Swordswoman", "bbox": [-450, -280, 520, 340]},
            ],
            "bbox_coord_space": "abs_centralized",
            "bbox_format": "yxyx",
        },
        ensure_ascii=False,
    )
    ctx = build_moss_layout_context({"width": 832, "height": 1248}, compiled)
    assert "Existing canvas boxes (2 boxes" in ctx
    # x1 = -366 + 416 = 50, y1 = -560 + 624 = 64, x2 = -66 + 416 = 350, y2 = -120 + 624 = 504
    assert "#1 [text] bbox=[50, 64, 350, 504]" in ctx
    assert "#2 [character] bbox=[136, 174, 756, 1144]" in ctx


def test_parse_llm_output_workflow_json_extracts_prose_wrapped_json():
    raw = (
        "Here is your MOSS layout JSON:\n```json\n"
        '{"width":832,"height":1248,"bbox_coord_space":"abs","bbox_format":"xyxy",'
        '"summary":{"canvas":"single","caption":"Cyberpunk poster"},'
        '"items":[{"index":1,"label":"character","caption":"Hero","bbox":[40,40,800,1200]}]}\n```'
    )
    parsed, _ = parse_llm_output(raw, resolved_mode="workflow_json")
    assert parsed["fallback_used"] is False
    assert isinstance(parsed["json_output"], dict)
    assert parsed["json_output"]["summary"]["caption"] == "Cyberpunk poster"
    assert len(parsed["json_output"]["items"]) == 1


def test_moss_layout_dry_run_and_e2e_generation(moss_llm_env, monkeypatch):
    client = TestClient(app)

    # 1. Preset appears in creation list
    presets_resp = client.get("/api/llm/presets?scope=creation")
    assert presets_resp.status_code == 200
    preset_ids = [p["id"] for p in presets_resp.json()["data"]["presets"]]
    assert "builtin:creation_moss_layout" in preset_ids

    # 2. Dry-run injects 4-box layout context
    draft = {
        "width": 832,
        "height": 1248,
        "canvas": "multi_panel",
        "lock_coordinates": True,
        "summary": {"meta": ["comic"], "caption": ""},
        "items": [
            {"index": 1, "label": "character", "bbox": [32, 48, 400, 600], "caption": ""},
            {"index": 2, "label": "text", "bbox": [432, 48, 800, 220], "text": "", "caption": ""},
            {"index": 3, "label": "object", "bbox": [32, 640, 400, 1200], "caption": ""},
            {"index": 4, "label": "character", "bbox": [432, 640, 800, 1200], "caption": ""},
        ],
    }
    dry = client.post(
        "/api/llm/presets/dry-run",
        json={
            "preset_id": "builtin:creation_moss_layout",
            "params_snapshot": {"width": 832, "height": 1248, "moss_layout_draft": draft},
            "user_input": "#1：白发女剑客\n#2：标题「破晓」\n#3：古铜提灯\n#4：反派冷笑特写",
        },
    )
    assert dry.status_code == 200, dry.text
    dry_data = dry.json()["data"]
    assert dry_data["resolved_output_mode"] == "workflow_json"
    sys_content = dry_data["messages"][0]["content"]
    assert "Coordinate mode: LOCKED (4 user-placed boxes)" in sys_content
    assert "#1 [character] bbox=[32, 48, 400, 600]" in sys_content
    assert "#4 [character] bbox=[432, 640, 800, 1200]" in sys_content

    # 3. E2E generation with mocked LLM response
    prov = client.post(
        "/api/settings/llm/providers",
        json={
            "name": "Mock Layout LLM",
            "base_url": "https://api.moss-mock.example/v1",
            "url_mode": "auto_v1",
            "api_key": "sk-moss-test-123456",
            "model": "gpt-4.1",
            "supports_vision": False,
            "supports_prefill": True,
            "supports_stream_usage": True,
        },
    ).json()["data"]

    llm_json = {
        "width": 832,
        "height": 1248,
        "bbox_coord_space": "abs",
        "bbox_format": "xyxy",
        "summary": {
            "canvas": "multi_panel",
            "meta": ["comic", "dark fantasy"],
            "caption": "Dramatic ink-and-gouache four-panel graphic novel page in moonlit rain.",
        },
        "items": [
            {"index": 1, "label": "character", "caption": "Silver-haired swordswoman in flowing robe.", "bbox": [32, 48, 400, 600]},
            {"index": 2, "label": "text", "text": "破晓", "caption": "Bold vermilion calligraphy title.", "bbox": [432, 48, 800, 220]},
            {"index": 3, "label": "object", "caption": "Glowing antique bronze lantern in rain.", "bbox": [32, 640, 400, 1200]},
            {"index": 4, "label": "character", "caption": "Villain smirk extreme facial close-up.", "bbox": [432, 640, 800, 1200]},
        ],
    }
    sse_payload = _make_sse_body(
        [
            {"choices": [{"delta": {"content": json.dumps(llm_json, ensure_ascii=False)}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_payload)

    monkeypatch.setattr(openai_compat, "_TEST_RESOLVER", _public_resolver)
    monkeypatch.setattr(openai_compat, "_TEST_TRANSPORT", httpx.MockTransport(_handler))

    gen_resp = client.post(
        "/api/llm/generations",
        json={
            "preset_id": "builtin:creation_moss_layout",
            "params_snapshot": {"width": 832, "height": 1248, "moss_layout_draft": draft},
            "expected_provider_id": prov["id"],
            "expected_provider_version": prov["version"],
            "expected_target": prov["canonical_target"],
            "expected_model": prov["model"],
            "user_input": "#1 白发剑客 #2 破晓 #3 青铜灯 #4 反派特写",
        },
        headers={"Idempotency-Key": "moss-layout-e2e-1"},
    )
    assert gen_resp.status_code == 202, gen_resp.text
    gen_id = gen_resp.json()["data"]["generation_id"]
    assert wait_generation(gen_id, timeout=10.0)

    detail = client.get(f"/api/llm/generations/{gen_id}").json()["data"]
    assert detail["state"] == "completed"
    assert detail["parsed"]["fallback_used"] is False
    out_obj = detail["parsed"]["json_output"]
    assert len(out_obj["items"]) == 4
    assert out_obj["items"][1]["text"] == "破晓"
    assert out_obj["items"][0]["bbox"] == [32, 48, 400, 600]


def test_build_moss_layout_context_handles_non_finite_and_bool_values():
    """Malformed inf/nan/bool values in params_snapshot or current_prompt must not raise OverflowError."""
    from app.llm_workflow_context import build_moss_layout_context

    ctx = build_moss_layout_context(
        params_snapshot={
            "width": "1e309",
            "height": True,
            "moss_layout_draft": {
                "width": "inf",
                "height": "nan",
                "items": [
                    {"label": "character", "bbox": ["inf", 0, 100, 100], "caption": "bad"},
                    {"label": "object", "bbox": [True, 0, 100, 100], "caption": "bool"},
                    {"label": "text", "bbox": [10, 20, 300, 120], "text": "OK", "caption": "good"},
                ],
            },
        },
    )
    assert "Canvas size: 832 × 1248 px" in ctx
    assert "#3 [text] bbox=[10, 20, 300, 120]" in ctx
    assert "bad" not in ctx
    assert "bool" not in ctx
