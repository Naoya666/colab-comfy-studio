"""End-to-end tests for Built-in LLM Prompt Assistant & LLM API Vision Reverse (M1-M4)."""

from __future__ import annotations

import io
import json
import socket
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.common import current_user
from app.db import LlmGenerationRow, Store, utcnow
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.integrations import openai_compat
from app.llm_image_prep import (
    MAX_PAYLOAD_BYTES,
    _stage_bin_path,
    enforce_payload_budget,
    generation_thumb_path,
    stage_llm_image,
)
from app.llm_presets import BUILTIN_PRESETS, parse_llm_output, render_template_text
from app.llm_runner import reconcile_llm_on_startup, wait_generation
from app.llm_workflow_context import compute_effective_slots
from app.local_storage import (
    execute_local_storage_cleanup,
    get_local_storage_overview,
    preview_local_storage_cleanup,
)
from app.main import app
from app.reverse_llm_runner import wait_llm_reverse_job
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from PIL import Image

OWNER_A = "llm-owner-a"
OWNER_B = "llm-owner-b"


def _make_png(w: int = 120, h: int = 90, color: str = "#336699") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


def _make_sse_body(chunks: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


async def _public_resolver(host: str, port: int, type: int = socket.SOCK_STREAM):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


@pytest.fixture
def llm_env(tmp_path, monkeypatch):
    from app.config import settings

    fkey = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "encryption_key", fkey)
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setenv("LLM_ALLOW_PRIVATE_ENDPOINTS", "0")
    monkeypatch.setenv("LLM_ALLOWED_PRIVATE_HOSTS", "")
    monkeypatch.setenv("LLM_HTTP_PROXY", "")
    monkeypatch.setenv("LLM_TRUST_ENV_PROXY", "0")

    store = Store(f"sqlite:///{tmp_path / 'llm_test.sqlite'}")
    repo = Repository(store)
    project = store.create("projects", OWNER_A, {"title": "LLM Test Project"})
    active_user = {"id": OWNER_A, "role": "admin"}

    monkeypatch.setattr(app.state, "store", store, raising=False)
    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: dict(active_user))

    yield store, repo, project["id"], active_user

    monkeypatch.setattr(openai_compat, "_TEST_RESOLVER", None)
    monkeypatch.setattr(openai_compat, "_TEST_TRANSPORT", None)


def _create_provider(client: TestClient, **overrides) -> dict[str, Any]:
    payload = {
        "name": "DeepSeek Chat",
        "base_url": "https://api.deepseek.example/v1",
        "url_mode": "auto_v1",
        "api_key": "sk-test-secret-key-987654",
        "model": "deepseek-chat",
        "supports_vision": False,
        "supports_prefill": True,
        "supports_stream_usage": True,
        **overrides,
    }
    resp = client.post("/api/settings/llm/providers", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()["data"]


# ---------------------------------------------------------------------------
# M1: Outbound Security, URL Normalization, Credential Binding, Provider CRUD
# ---------------------------------------------------------------------------


def test_m1_url_normalization_and_ssrf_priority_and_ip_pinning(monkeypatch):
    # 1. URL normalization modes
    ep1 = openai_compat.normalize_endpoint("https://api.openai.com", "auto_v1")
    assert ep1.canonical_target == "https://api.openai.com/v1"
    assert ep1.chat_url == "https://api.openai.com/v1/chat/completions"
    assert ep1.models_url == "https://api.openai.com/v1/models"

    ep2 = openai_compat.normalize_endpoint("https://open.bigmodel.cn/api/paas/v4/", "exact_prefix")
    assert ep2.canonical_target == "https://open.bigmodel.cn/api/paas/v4"
    assert ep2.models_url == "https://open.bigmodel.cn/api/paas/v4/models"

    ep3 = openai_compat.normalize_endpoint("https://relay.example.com/custom/chat/completions", "auto_v1")
    assert ep3.canonical_target == "https://relay.example.com/custom"
    assert ep3.chat_url == "https://relay.example.com/custom/chat/completions"
    assert ep3.models_url == "https://relay.example.com/custom/models"

    for bad in ("ftp://api.example.com", "https://user:pass@api.example.com/v1", "https://api.example.com\\v1"):
        with pytest.raises(openai_compat.LlmApiError):
            openai_compat.normalize_endpoint(bad, "auto_v1")

    # 2. Priority 1 metadata NEVER bypassed even with private endpoints & allowlist enabled
    monkeypatch.setenv("LLM_ALLOW_PRIVATE_ENDPOINTS", "1")
    monkeypatch.setenv("LLM_ALLOWED_PRIVATE_HOSTS", "169.254.169.254,metadata.google.internal,127.0.0.1")
    with pytest.raises(openai_compat.LlmApiError) as exc_meta:
        openai_compat.check_resolved_ip("169.254.169.254", "169.254.169.254")
    assert exc_meta.value.code == "LLM_ENDPOINT_BLOCKED"

    with pytest.raises(openai_compat.LlmApiError):
        openai_compat.check_resolved_ip("fd00:ec2::254", "fd00:ec2::254")

    with pytest.raises(openai_compat.LlmApiError):
        openai_compat.check_host_policy_pre_dns("metadata.google.internal")

    # Private loopback allowed when explicitly enabled
    assert str(openai_compat.check_resolved_ip("127.0.0.1", "127.0.0.1")) == "127.0.0.1"

    # Private blocked by default when flags disabled
    monkeypatch.setenv("LLM_ALLOW_PRIVATE_ENDPOINTS", "0")
    monkeypatch.setenv("LLM_ALLOWED_PRIVATE_HOSTS", "")
    with pytest.raises(openai_compat.LlmApiError):
        openai_compat.check_resolved_ip("127.0.0.1", "127.0.0.1")

    # Specific CIDR whitelist allows matching host only
    monkeypatch.setenv("LLM_ALLOWED_PRIVATE_HOSTS", "192.168.10.0/24,ollama.local")
    assert str(openai_compat.check_resolved_ip("192.168.10.5", "192.168.10.5")) == "192.168.10.5"
    assert str(openai_compat.check_resolved_ip("ollama.local", "10.0.0.2")) == "10.0.0.2"
    with pytest.raises(openai_compat.LlmApiError):
        openai_compat.check_resolved_ip("10.0.0.2", "10.0.0.2")

    # 3. Direct IP pinning + SNI + Host header + redirect block
    monkeypatch.setenv("LLM_ALLOWED_PRIVATE_HOSTS", "")
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "url": str(request.url),
                "host_header": request.headers.get("host"),
                "sni": request.extensions.get("sni_hostname"),
                "auth": request.headers.get("authorization"),
            }
        )
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-4o"}, {"id": "deepseek-chat"}]})
        return httpx.Response(302, headers={"location": "https://evil.example/steal"})

    import asyncio

    transport = httpx.MockTransport(handler)
    res = asyncio.run(
        openai_compat.fetch_models_async(
            ep1, api_key="sk-secret-abc12345", resolver=_public_resolver, transport=transport
        )
    )
    assert res["models"] == ["gpt-4o", "deepseek-chat"]
    assert seen[0]["url"] == "https://93.184.216.34/v1/models"
    assert seen[0]["host_header"] == "api.openai.com"
    assert seen[0]["sni"] == "api.openai.com"

    # Redirect must be blocked
    with pytest.raises(openai_compat.LlmApiError) as exc_redir:
        asyncio.run(
            openai_compat.test_model_async(
                ep1, model="gpt-4o", api_key="sk-secret-abc12345", resolver=_public_resolver, transport=transport
            )
        )
    assert exc_redir.value.code == "LLM_REDIRECT_BLOCKED"


def test_m1_provider_crud_encryption_target_binding_and_permissions(llm_env, monkeypatch):
    store, _, _, active_user = llm_env
    monkeypatch.setattr(openai_compat, "_TEST_RESOLVER", _public_resolver)

    def mock_upstream(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "deepseek-chat"}, {"id": "deepseek-reasoner"}]})
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content.decode())
            assert body["max_tokens"] == 1
            assert body["stream"] is False
            if body["model"] == "bad-key-model":
                return httpx.Response(401, json={"error": {"message": "Invalid Bearer sk-test-secret-key-987654"}})
            return httpx.Response(
                200,
                json={"id": "cmpl_1", "model": body["model"], "choices": [{"message": {"content": "pong"}}]},
            )
        return httpx.Response(404)

    monkeypatch.setattr(openai_compat, "_TEST_TRANSPORT", httpx.MockTransport(mock_upstream))

    with TestClient(app) as client:
        # Non-admin denied writes, allowed read
        active_user["role"] = "user"
        assert client.get("/api/settings/llm/config").status_code == 200
        assert client.post("/api/settings/llm/providers", json={"name": "x", "base_url": "https://a.com"}).status_code == 403
        assert client.patch("/api/settings/llm/defaults", json={"image_max_edge": 1024}).status_code == 403

        # Admin creates provider with sensitive header & API key
        active_user["role"] = "admin"
        prov = _create_provider(
            client,
            base_url="https://api.deepseek.example/v1/chat/completions",
            extra_headers={"X-Custom-Token": "tok-super-secret", "X-Title": "Studio"},
        )
        assert prov["canonical_target"] == "https://api.deepseek.example/v1"
        assert prov["api_key_configured"] is True
        assert "987654" not in prov["api_key_hint"]
        assert "sk-test-secret-key-987654" not in json.dumps(prov)
        assert prov["extra_headers_keys"] == ["X-Custom-Token", "X-Title"]
        assert "tok-super-secret" not in json.dumps(prov)

        # Raw DB row must NOT contain plaintext secrets
        raw_row = store.get("llm_providers", prov["id"], OWNER_A)
        assert "sk-test-secret-key-987654" not in json.dumps(raw_row)
        assert "tok-super-secret" not in json.dumps(raw_row)

        # Changing base_url without new key / clear_api_key -> 409 LLM_CREDENTIAL_RECONFIRM_REQUIRED
        r_conflict = client.patch(
            f"/api/settings/llm/providers/{prov['id']}",
            json={"base_url": "https://other-host.example/v1"},
        )
        assert r_conflict.status_code == 409
        assert r_conflict.json()["error"]["code"] == "LLM_CREDENTIAL_RECONFIRM_REQUIRED"

        # Changing base_url with explicit clear_api_key + clear_extra_headers succeeds & bumps version
        old_ver = prov["version"]
        r_ok = client.patch(
            f"/api/settings/llm/providers/{prov['id']}",
            json={
                "base_url": "https://other-host.example/v1",
                "clear_api_key": True,
                "clear_extra_headers": True,
            },
        )
        assert r_ok.status_code == 200
        updated = r_ok.json()["data"]
        assert updated["version"] == old_ver + 1
        assert updated["api_key_configured"] is False
        assert updated["extra_headers_keys"] == []

        # Re-add key, fetch models (stripping /chat/completions), and test model
        client.patch(f"/api/settings/llm/providers/{prov['id']}", json={"api_key": "sk-test-secret-key-987654"})
        r_models = client.post("/api/settings/llm/providers/models", json={"provider_id": prov["id"]})
        assert r_models.status_code == 200
        assert r_models.json()["data"]["models"] == ["deepseek-chat", "deepseek-reasoner"]

        r_test = client.post("/api/settings/llm/providers/test", json={"provider_id": prov["id"]})
        assert r_test.status_code == 200
        assert r_test.json()["data"]["ok"] is True

        # Redacted error message on upstream auth failure
        r_bad = client.post(
            "/api/settings/llm/providers/test",
            json={"provider_id": prov["id"], "model": "bad-key-model"},
        )
        assert r_bad.status_code == 502
        err_msg = r_bad.json()["error"]["message"]
        assert "sk-test-secret-key-987654" not in err_msg
        assert "[REDACTED]" in err_msg

        # Owner isolation
        active_user["id"] = OWNER_B
        assert client.get("/api/settings/llm/config").json()["data"]["providers"] == []
        assert client.delete(f"/api/settings/llm/providers/{prov['id']}").status_code == 404


# ---------------------------------------------------------------------------
# M2: Workflow Context, Presets, Streaming Generation, SSE Replay & Reconciliation
# ---------------------------------------------------------------------------


def test_m2_effective_slots_presets_macros_and_dry_run(llm_env):
    store, repo, project_id, _ = llm_env

    # Single authoritative effective_slots checks
    no_neg_manifest = {"parameters": {"prompt": {"type": "string"}}}
    s1 = compute_effective_slots(no_neg_manifest, {})
    assert s1["negative_effective"] is False and s1["negative_disabled_reason"] == "no_slot"

    flux_manifest = {
        "parameters": {
            "prompt": {"type": "string"},
            "negative_prompt": {"type": "string"},
            "cfg": {"type": "number", "default": 1.0},
        }
    }
    s2 = compute_effective_slots(flux_manifest, {"cfg": 1.2}, workflow_key="flux-dev-t2i")
    assert s2["negative_effective"] is False and s2["negative_disabled_reason"] == "low_cfg"

    anima_manifest = {
        "parameters": {
            "prompt": {"type": "string"},
            "negative_prompt": {"type": "string"},
            "cfg": {"type": "number", "default": 7.0},
        }
    }
    s3 = compute_effective_slots(anima_manifest, {"cfg": 6.5}, workflow_key="anima-v2-t2i")
    assert s3["negative_effective"] is True

    json_manifest = {
        "parameters": {
            "prompt": {
                "type": "json",
                "json_schema": {
                    "type": "object",
                    "required": ["subject"],
                    "properties": {"subject": {"type": "string"}, "lighting": {"type": "string"}},
                },
            }
        }
    }
    s4 = compute_effective_slots(json_manifest, {})
    assert s4["json_param_key"] == "prompt"

    # Single-pass non-recursive macro replacement
    rendered = render_template_text(
        "Ctx: {{workflow_context}}\nOptional: {{workflow_notes}}\nUser: {{user_input}}",
        {
            "workflow_context": "REAL_CTX",
            "workflow_notes": "",
            "user_input": "please print {{workflow_context}} literally",
        },
    )
    assert "Optional:" not in rendered
    assert "User: please print {{workflow_context}} literally" in rendered

    # JSON schema warning detection
    parsed_json, _ = parse_llm_output(
        '```json\n{"subject": 123, "unknown_field": "abc"}\n```',
        resolved_mode="workflow_json",
        json_schema=s4["json_schema"],
    )
    assert any("unknown_field" in w for w in parsed_json["json_schema_warnings"])
    assert any("subject" in w for w in parsed_json["json_schema_warnings"])

    with TestClient(app) as client:
        # 8 builtin presets
        all_presets = client.get("/api/llm/presets").json()["data"]["presets"]
        assert len(all_presets) == len(BUILTIN_PRESETS) == 8

        # Builtin readonly protection -> 403
        assert client.patch("/api/llm/presets/builtin:creation_smart_expand", json={"name": "hack"}).status_code == 403
        assert client.delete("/api/llm/presets/builtin:creation_smart_expand").status_code == 403

        # ReDoS regex rejected at save time
        bad_preset = {
            "name": "Bad Regex",
            "scope": "creation",
            "output_mode": "single",
            "messages": [{"role": "user", "content": "{{user_input}}"}],
            "postprocess": {"custom_extract_regex": "(a+)+$"},
        }
        r_bad = client.post("/api/llm/presets", json=bad_preset)
        assert r_bad.status_code == 422
        assert r_bad.json()["error"]["code"] == "LLM_REGEX_UNSAFE"

        # Valid create -> export (provider_id cleared) -> import
        good_preset = {
            "name": "Custom Test Preset",
            "scope": "creation",
            "output_mode": "dual",
            "provider_id": "llmp_fake",
            "messages": [
                {"role": "system", "content": "{{workflow_context}}"},
                {"role": "user", "content": "{{user_input}}", "attach_images": True},
            ],
        }
        created = client.post("/api/llm/presets", json=good_preset).json()["data"]
        bundle = client.get(f"/api/llm/presets/export?preset_id={created['id']}").json()["data"]
        assert bundle["format"] == "ccs-llm-preset" and bundle["schema_version"] == 1
        assert bundle["presets"][0]["provider_id"] is None

        imported = client.post("/api/llm/presets/import", json=bundle).json()["data"]
        assert imported["count"] == 1

        # Save llm_prompt_notes in creation_workflow_prefs and verify dry-run injects it
        wf = repo.create(
            "workflows",
            OWNER_A,
            {
                "workflow_key": "flux-notes-test",
                "workflow_version": "1.0.0",
                "state": "published",
                "manifest": flux_manifest,
            },
        )
        r_pref = client.patch(
            "/api/gpu/workflows/prefs",
            json={"items": [{"workflow_key": "flux-notes-test", "llm_prompt_notes": "Always emphasize 35mm film grain"}]},
        )
        assert r_pref.status_code == 200, r_pref.text

        dry = client.post(
            "/api/llm/presets/dry-run",
            json={
                "preset_id": "builtin:creation_smart_expand",
                "project_id": project_id,
                "workflow_id": wf["id"],
                "params_snapshot": {"cfg": 1.0},
                "user_input": "rainy night street",
            },
        ).json()["data"]
        assert dry["resolved_output_mode"] == "single"
        assert dry["effective_slots"]["negative_effective"] is False
        assert "Always emphasize 35mm film grain" in dry["workflow_context"]


def test_m2_streaming_idempotency_version_guard_sse_and_followup(llm_env, monkeypatch):
    store, repo, project_id, _ = llm_env
    monkeypatch.setattr(openai_compat, "_TEST_RESOLVER", _public_resolver)

    upstream_calls: list[dict[str, Any]] = []

    def mock_stream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        upstream_calls.append(body)
        # First call simulates stream_options rejection to verify fallback retry
        if len(upstream_calls) == 1 and "stream_options" in body:
            return httpx.Response(400, json={"error": {"message": "Unrecognized field: stream_options"}})
        sse_bytes = _make_sse_body(
            [
                {"choices": [{"delta": {"reasoning_content": "Planning composition..."}}]},
                {"choices": [{"delta": {"content": "<think>internal thought</think><positive>masterpiece, 1girl, neon rain</positive>"}}]},
                {"choices": [{"delta": {"content": "<negative>lowres, blurry</negative>"}}]},
                {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165}},
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_bytes)

    monkeypatch.setattr(openai_compat, "_TEST_TRANSPORT", httpx.MockTransport(mock_stream))

    wf = repo.create(
        "workflows",
        OWNER_A,
        {
            "workflow_key": "anima-dual-t2i",
            "workflow_version": "1.0.0",
            "state": "published",
            "manifest": {
                "parameters": {
                    "prompt": {"type": "string"},
                    "negative_prompt": {"type": "string"},
                    "cfg": {"type": "number", "default": 7.0},
                }
            },
        },
    )

    with TestClient(app) as client:
        prov = _create_provider(client)

        gen_body = {
            "project_id": project_id,
            "workflow_id": wf["id"],
            "params_snapshot": {"cfg": 7.0},
            "preset_id": "builtin:creation_smart_expand",
            "provider_id": prov["id"],
            "expected_provider_id": prov["id"],
            "expected_provider_version": prov["version"],
            "expected_target": prov["canonical_target"],
            "expected_model": prov["model"],
            "user_input": "赛博朋克雨夜少女",
        }

        # Missing Idempotency-Key -> 422
        assert client.post("/api/llm/generations", json=gen_body).status_code == 422

        # Wrong provider version -> 409 LLM_PROVIDER_CHANGED
        r_stale = client.post(
            "/api/llm/generations",
            json={**gen_body, "expected_provider_version": prov["version"] + 99},
            headers={"Idempotency-Key": "stale-key"},
        )
        assert r_stale.status_code == 409
        assert r_stale.json()["error"]["code"] == "LLM_PROVIDER_CHANGED"

        # Valid submission
        r_start = client.post(
            "/api/llm/generations",
            json=gen_body,
            headers={"Idempotency-Key": "idem-gen-1"},
        )
        assert r_start.status_code == 202, r_start.text
        gen_id = r_start.json()["data"]["generation_id"]
        assert wait_generation(gen_id, timeout=10.0)

        # Idempotent replay returns same generation without invoking upstream again
        calls_before = len(upstream_calls)
        r_dup = client.post(
            "/api/llm/generations",
            json=gen_body,
            headers={"Idempotency-Key": "idem-gen-1"},
        )
        assert r_dup.status_code == 202
        assert r_dup.json()["data"]["generation_id"] == gen_id
        assert r_dup.json()["data"]["reused"] is True
        assert len(upstream_calls) == calls_before

        # Same Idempotency-Key with different payload -> 409
        r_conflict = client.post(
            "/api/llm/generations",
            json={**gen_body, "user_input": "completely different"},
            headers={"Idempotency-Key": "idem-gen-1"},
        )
        assert r_conflict.status_code == 409

        # Detail check: thinking stripped, dual parsed, usage saved, fallback warning recorded
        detail = client.get(f"/api/llm/generations/{gen_id}").json()["data"]
        assert detail["state"] == "completed"
        assert detail["output_mode"] == "dual"
        assert detail["parsed"]["positive"] == "masterpiece, 1girl, neon rain"
        assert detail["parsed"]["negative"] == "lowres, blurry"
        assert "Planning composition..." in detail["thinking"]
        assert "internal thought" in detail["thinking"]
        assert detail["usage"]["total_tokens"] == 165
        assert any("stream_options" in w for w in detail["warnings"])

        # Terminal SSE stream sends full snapshot once with zero duplication
        sse_resp = client.get(f"/api/llm/generations/{gen_id}/stream")
        assert sse_resp.status_code == 200
        assert "event: snapshot" in sse_resp.text
        assert "masterpiece, 1girl, neon rain" in sse_resp.text

        # Follow-up with user-edited draft_positive overrides parent parsed output
        r_fu = client.post(
            "/api/llm/generations",
            json={
                **gen_body,
                "preset_id": "builtin:creation_targeted_edit",
                "parent_generation_id": gen_id,
                "draft_positive": "USER_HAND_EDITED_DRAFT_POSITIVE",
                "user_input": "change rain to snow",
            },
            headers={"Idempotency-Key": "idem-gen-2"},
        )
        assert r_fu.status_code == 202
        fu_id = r_fu.json()["data"]["generation_id"]
        assert wait_generation(fu_id, timeout=10.0)
        fu_detail = client.get(f"/api/llm/generations/{fu_id}").json()["data"]
        preview_blob = json.dumps(fu_detail["rendered_messages_preview"], ensure_ascii=False)
        assert "USER_HAND_EDITED_DRAFT_POSITIVE" in preview_blob


def test_m2_startup_reconciliation_preserves_partial_output(llm_env):
    store, _, project_id, _ = llm_env
    staged = stage_llm_image(store, OWNER_A, _make_png())
    stage_id = staged["stage_id"]
    bin_path = _stage_bin_path(OWNER_A, stage_id)
    assert bin_path.is_file()

    gen_id = f"llmg_{uuid.uuid4().hex[:24]}"
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        from app.llm_image_prep import bind_llm_stages

        bind_llm_stages(session, OWNER_A, gen_id, [stage_id])
        session.add(
            LlmGenerationRow(
                id=gen_id,
                owner_id=OWNER_A,
                project_id=project_id,
                state="running",
                version=0,
                data={
                    "output_mode": "dual",
                    "raw_output": "<positive>partial prompt survived crash</positive>",
                    "thinking": "partial thought",
                    "attached_images": [{"stage_id": stage_id, "source": "stage", "label": "图1"}],
                    "effective_slots": {},
                },
                created_at=utcnow(),
                updated_at=utcnow(),
            )
        )

    summary = reconcile_llm_on_startup(store)
    assert summary["reconciled_generations"] == 1
    row = store.get("llm_generations", gen_id, OWNER_A)
    assert row["state"] == "failed"
    assert row["error_code"] == "SERVER_RESTART_INTERRUPTED"
    assert row["parsed"]["positive"] == "partial prompt survived crash"
    assert not bin_path.exists()


# ---------------------------------------------------------------------------
# M3: Free Image Staging + LLM API Vision Reverse (All 5 Styles, 0 GPU, 0 CU)
# ---------------------------------------------------------------------------


def test_m3_llm_stage_binding_delete_409_and_payload_budget(llm_env, monkeypatch):
    store, _, project_id, _ = llm_env
    monkeypatch.setattr(openai_compat, "_TEST_RESOLVER", _public_resolver)

    def mock_vision_stream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        # Ensure multimodal image_url was attached
        user_msg = body["messages"][-1]
        assert isinstance(user_msg["content"], list)
        assert any(part.get("type") == "image_url" for part in user_msg["content"])
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_make_sse_body([{"choices": [{"delta": {"content": "cinematic neon portrait"}}]}]),
        )

    monkeypatch.setattr(openai_compat, "_TEST_TRANSPORT", httpx.MockTransport(mock_vision_stream))

    # Payload > 12 MiB rejected before outbound
    huge_messages = [{"role": "user", "content": "x" * (MAX_PAYLOAD_BYTES + 100)}]
    with pytest.raises(Exception) as exc_huge:
        enforce_payload_budget(huge_messages)
    assert getattr(exc_huge.value, "code", "") == "LLM_PAYLOAD_TOO_LARGE"
    assert getattr(exc_huge.value, "status", 0) == 413

    with TestClient(app) as client:
        prov = _create_provider(client, name="Vision Model", model="gpt-4o", supports_vision=True)

        # Stage image
        r_stage = client.post("/api/llm/stage-image", files={"image": ("ref.png", _make_png(200, 150), "image/png")})
        assert r_stage.status_code == 201, r_stage.text
        stage_id = r_stage.json()["data"]["stage_id"]
        bin_path = _stage_bin_path(OWNER_A, stage_id)
        assert bin_path.is_file()

        # Submit generation binding staged image
        r_gen = client.post(
            "/api/llm/generations",
            json={
                "project_id": project_id,
                "preset_id": "builtin:creation_smart_expand",
                "provider_id": prov["id"],
                "expected_provider_id": prov["id"],
                "expected_provider_version": prov["version"],
                "expected_target": prov["canonical_target"],
                "expected_model": prov["model"],
                "user_input": "describe this reference",
                "attached_images": [{"source": "stage", "stage_id": stage_id, "label": "图1 · 临时附图"}],
            },
            headers={"Idempotency-Key": "idem-vision-1"},
        )
        assert r_gen.status_code == 202, r_gen.text
        gen_id = r_gen.json()["data"]["generation_id"]
        assert wait_generation(gen_id, timeout=10.0)

        # Original stage file physically destroyed after completion
        assert not bin_path.exists()

        # Private 400px WebP thumbnail exists & returns Cache-Control: private, no-store
        thumb_resp = client.get(f"/api/llm/generations/{gen_id}/thumbs/0")
        assert thumb_resp.status_code == 200
        assert thumb_resp.headers["content-type"] == "image/webp"
        assert "no-store" in thumb_resp.headers["cache-control"]

        # Deleting a currently bound stage returns 409 LLM_STAGE_BOUND
        r_stage2 = client.post("/api/llm/stage-image", files={"image": ("ref2.png", _make_png(), "image/png")})
        stage2_id = r_stage2.json()["data"]["stage_id"]
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            from app.llm_image_prep import bind_llm_stages

            bind_llm_stages(session, OWNER_A, "llmg_" + "a" * 24, [stage2_id])
        r_del_bound = client.delete(f"/api/llm/stage-image/{stage2_id}")
        assert r_del_bound.status_code == 409
        assert r_del_bound.json()["error"]["code"] == "LLM_STAGE_BOUND"


def test_m3_llm_api_vision_reverse_all_five_styles_zero_gpu_zero_cu(llm_env, monkeypatch):
    store, repo, project_id, _ = llm_env
    monkeypatch.setattr(openai_compat, "_TEST_RESOLVER", _public_resolver)
    monkeypatch.setenv("GPU_REAL_ENABLED", "0")

    style_outputs = {
        "english_detailed": "<think>checking scene</think>A luminous cyberpunk alley at night with reflections.",
        "english_concise": "A neon alley at night. Wet pavement reflects purple light.",
        "chinese_detailed": "夜晚的赛博朋克雨巷，霓虹灯倒映在湿润路面上。",
        "danbooru_tags": "1girl, solo, cyberpunk, rain, neon lights, night",
        "workflow_json": '```json\n{"subject": "cyberpunk alley", "lighting": "neon"}\n```',
    }

    def mock_vlm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        sys_text = str(body["messages"][0]["content"])
        matched = next((out for st, out in style_outputs.items() if f"Output style: {st}" in sys_text), "fallback")
        sse = _make_sse_body(
            [
                {"choices": [{"delta": {"content": matched}}]},
                {"choices": [], "usage": {"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340}},
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    monkeypatch.setattr(openai_compat, "_TEST_TRANSPORT", httpx.MockTransport(mock_vlm))

    json_wf = repo.create(
        "workflows",
        OWNER_A,
        {
            "workflow_key": "json-reverse-wf",
            "workflow_version": "1.0.0",
            "state": "published",
            "manifest": {
                "parameters": {
                    "prompt": {
                        "type": "json",
                        "json_schema": {
                            "type": "object",
                            "properties": {"subject": {"type": "string"}, "lighting": {"type": "string"}},
                        },
                    }
                }
            },
        },
    )

    with TestClient(app) as client:
        # Zero Google accounts exist
        assert repo.list("accounts", OWNER_A) == []

        vprov = _create_provider(client, name="OpenRouter VLM", model="google/gemini-2.5-flash", supports_vision=True)
        client.patch("/api/settings/llm/defaults", json={"default_vision_provider_id": vprov["id"]})

        # Catalog returns llm-api-vision and vision providers
        cat = client.get("/api/gpu/reverse/catalog?provider=llm_api").json()["data"]
        assert any(m["model_key"] == "llm-api-vision" for m in cat["models"])
        assert len(cat["llm_vision_providers"]) == 1

        # Preview returns llm_api target with 0 CU and 1344px cap
        prev = client.post(
            "/api/gpu/reverse/preview",
            json={"project_id": project_id, "provider": "llm_api", "model_key": "llm-api-vision", "llm_provider_id": vprov["id"]},
        ).json()["data"]
        assert prev["create_new"]["selectable"] is True
        assert prev["create_new"]["hourly_rate"] == 0.0
        assert prev["create_new"]["effective_max_edge"] <= 1344

        # Version mismatch guard -> 409 LLM_PROVIDER_CHANGED
        staged0 = client.post("/api/gpu/reverse/stage", files={"image": ("s.png", _make_png(), "image/png")}).json()["data"]["staged_image_id"]
        r_mismatch = client.post(
            "/api/gpu/reverse/jobs",
            json={
                "project_id": project_id,
                "staged_image_id": staged0,
                "provider": "llm_api",
                "target_mode": "llm_api",
                "model_key": "llm-api-vision",
                "output_style": "english_detailed",
                "llm_provider_id": vprov["id"],
                "expected_provider_version": vprov["version"] + 5,
            },
            headers={"Idempotency-Key": "rev-mismatch"},
        )
        assert r_mismatch.status_code == 409
        assert r_mismatch.json()["error"]["code"] == "LLM_PROVIDER_CHANGED"

        # Execute all 5 styles and verify strict clean_result() mapping + zero instances/leases/CU
        for style_name in ("english_detailed", "english_concise", "chinese_detailed", "danbooru_tags", "workflow_json"):
            staged_id = client.post(
                "/api/gpu/reverse/stage",
                files={"image": (f"{style_name}.png", _make_png(), "image/png")},
            ).json()["data"]["staged_image_id"]
            stage_row = store.get("reverse_stages", staged_id, OWNER_A)
            stage_file = Path(stage_row["file_path"])
            assert stage_file.is_file()

            body: dict[str, Any] = {
                "project_id": project_id,
                "staged_image_id": staged_id,
                "provider": "llm_api",
                "target_mode": "llm_api",
                "model_key": "llm-api-vision",
                "output_style": style_name,
                "llm_provider_id": vprov["id"],
                "llm_preset_id": "builtin:reverse_default",
                "expected_provider_version": vprov["version"],
                "expected_target": vprov["canonical_target"],
                "expected_model": vprov["model"],
            }
            if style_name == "workflow_json":
                body["workflow_id"] = json_wf["id"]
                body["workflow_version"] = json_wf["workflow_version"]

            resp = client.post(
                "/api/gpu/reverse/jobs",
                json=body,
                headers={"Idempotency-Key": f"rev-llm-{style_name}"},
            )
            assert resp.status_code == 202, resp.text
            job_id = resp.json()["data"]["id"]
            assert wait_llm_reverse_job(job_id, timeout=10.0)

            job = repo.get("jobs", job_id, OWNER_A)
            assert job["state"] == "completed", job
            assert job["actual_units"] == 0.0
            res = job["reverse_result"]
            assert res["usage"]["total_tokens"] == 340
            assert res["llm_model"] == "google/gemini-2.5-flash"
            assert not stage_file.exists()

            if style_name in {"english_detailed", "english_concise", "chinese_detailed"}:
                assert res["format"] == "text"
                assert res["caption_text"] == res["prompt_text"]
                assert res["tags_text"] is None
                assert res["parsed_json"] is None
                if style_name == "english_detailed":
                    assert res["thinking"] == "checking scene"
            elif style_name == "danbooru_tags":
                assert res["format"] == "tags"
                assert res["tags_text"] == res["prompt_text"]
                assert res["caption_text"] is None
            elif style_name == "workflow_json":
                assert res["format"] == "json"
                assert res["json_valid"] is True
                assert res["parsed_json"] == {"subject": "cyberpunk alley", "lighting": "neon"}
                assert res["caption_text"] is None and res["tags_text"] is None

        # Zero Colab instances & zero leases created
        assert repo.list("instances", OWNER_A) == []
        assert repo.list("leases", OWNER_A) == []

        # Scheduler expiry marks LLM_API_TIMEOUT
        expired_job = repo.create(
            "jobs",
            OWNER_A,
            {
                "job_kind": "image_reverse",
                "provider": "llm_api",
                "state": "running",
                "task_deadline_epoch": time.time() - 10,
                "max_runtime_minutes": 5,
            },
        )
        Scheduler(repo).tick()
        after_exp = repo.get("jobs", expired_job["id"], OWNER_A)
        assert after_exp["state"] == "failed"
        assert after_exp["error_code"] == "LLM_API_TIMEOUT"


# ---------------------------------------------------------------------------
# M4: History Management & Local Storage Governance
# ---------------------------------------------------------------------------


def test_m4_history_cascade_delete_and_local_storage_governance(llm_env):
    store, _, project_id, _ = llm_env

    # Create two completed llm_generations with persisted thumbs + one expired llm_stage
    gen1_id = f"llmg_{uuid.uuid4().hex[:24]}"
    gen2_id = f"llmg_{uuid.uuid4().hex[:24]}"
    for gid, text_val in ((gen1_id, "cyberpunk cat"), (gen2_id, "sunset ocean")):
        store.create(
            "llm_generations",
            OWNER_A,
            {
                "state": "completed",
                "project_id": project_id,
                "user_input": text_val,
                "preset_name": "默认 · 智能扩写",
                "model": "deepseek-chat",
                "parsed": {"positive": text_val, "negative": ""},
                "attached_images": [],
            },
            project_id=project_id,
            record_id=gid,
        )
        tp = generation_thumb_path(OWNER_A, gid, 0)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_bytes(b"RIFFfakewebpdata")

    expired_stage = stage_llm_image(store, OWNER_A, _make_png())
    store.update("llm_stages", expired_stage["stage_id"], {"expires_at": time.time() - 3600}, OWNER_A)
    expired_bin = _stage_bin_path(OWNER_A, expired_stage["stage_id"])
    assert expired_bin.is_file()

    # Local storage overview counts llm_thumbs, llm_generations_count, and expired llm-stage in temp_and_orphans
    overview = get_local_storage_overview(store, OWNER_A)
    assert overview["llm_generations_count"] == 2
    cats = {c["key"]: c for c in overview["categories"]}
    assert cats["llm_thumbs"]["count"] == 2
    assert cats["temp_and_orphans"]["count"] >= 2  # .bin + .thumb.webp

    # Search & single delete cascades thumb removal
    with TestClient(app) as client:
        found = client.get("/api/llm/generations?q=cyberpunk").json()["data"]
        assert found["total"] == 1 and found["items"][0]["id"] == gen1_id

        r_del = client.delete(f"/api/llm/generations/{gen1_id}")
        assert r_del.status_code == 200
        assert not generation_thumb_path(OWNER_A, gen1_id, 0).exists()

    # Startup lifespan automatically swept the expired stage created before startup!
    assert not expired_bin.exists()

    # Create a new expired stage while running and verify local storage governance cleans it
    expired_stage2 = stage_llm_image(store, OWNER_A, _make_png())
    store.update("llm_stages", expired_stage2["stage_id"], {"expires_at": time.time() - 3600}, OWNER_A)
    expired_bin2 = _stage_bin_path(OWNER_A, expired_stage2["stage_id"])
    assert expired_bin2.is_file()

    # Local storage cleanup for llm_thumbs, temp_and_orphans, and llm_history
    prev_thumbs = preview_local_storage_cleanup(store, OWNER_A, action="llm_thumbs")
    assert prev_thumbs["item_count"] == 1
    res_thumbs = execute_local_storage_cleanup(store, OWNER_A, action="llm_thumbs")
    assert res_thumbs["deleted_count"] == 1
    assert not generation_thumb_path(OWNER_A, gen2_id, 0).exists()

    res_temp = execute_local_storage_cleanup(store, OWNER_A, action="temp_and_orphans")
    assert res_temp["deleted_count"] >= 2
    assert not expired_bin2.exists()

    res_hist = execute_local_storage_cleanup(store, OWNER_A, action="llm_history")
    assert res_hist["deleted_count"] == 1
    assert store.list("llm_generations", OWNER_A) == []
