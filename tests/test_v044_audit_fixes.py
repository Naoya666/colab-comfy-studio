"""Regression tests for v0.4.4 pre-release audit fixes."""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from app.common import APIError, current_user, envelope
from app.config import settings
from app.db import Store
from app.gpu import native
from app.gpu.builtin import _bundles
from app.gpu.instances import POOL_CREATION, POOL_NATIVE, InstanceConflict, InstanceService
from app.gpu.model_dependencies import inspect_workflow
from app.gpu.model_sources import ModelError, Sources
from app.gpu.repository import Repository
from app.gpu.scheduler_reverse import clean_result
from app.gpu.workflow_scaffold import build_workflow_scaffold
from app.integrations import openai_compat
from app.llm_presets import create_preset, delete_preset, parse_llm_output, validate_custom_regex
from app.llm_routes import settings_router as llm_settings_router
from app.llm_runner import (
    _ACTIVE_FUTURES,
    _ACTIVE_STREAMS,
    _STATE_LOCK,
    _LiveStreamState,
    cancel_generation,
    stream_generation_sse,
)
from app.llm_workflow_context import build_workflow_context, detect_workflow_dialect
from app.local_storage import (
    _scan_llm_stage_files,
    execute_local_storage_cleanup,
    preview_local_storage_cleanup,
)
from colab_studio_client.client import StudioClient
from colab_studio_client.mcp_server import create_mcp_server
from colab_studio_client.service import inspect_models_with_dedupe
from cryptography.fernet import Fernet
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient


def _make_store_and_repo(tmp_path: Path):
    store = Store(f"sqlite:///{tmp_path / 'audit.db'}")
    return store, Repository(store)


# ---------------------------------------------------------------------------
# #2: MCP relay_api_manage(action="creation_test") omitted seed/width/height
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_creation_test_omitted_seed_width_height_defaults_and_substitutes():
    captured: dict = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/gpu/creation-api/keys":
            return httpx.Response(200, json={"data": {"keys": [{"id": "ck1", "name": "k", "state": "active"}]}})
        if request.url.path == "/api/gpu/creation-api/keys/ck1/reveal":
            return httpx.Response(200, json={"data": {"token": "ccs-key-123"}})
        if request.url.path == "/comfy/creation/prompt":
            captured["prompt_body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json={"prompt_id": "p-123"})
        if request.url.path == "/comfy/creation/history/p-123":
            return httpx.Response(
                200,
                json={
                    "p-123": {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {},
                    }
                },
            )
        raise AssertionError(f"unexpected path: {request.url.path}")

    client = httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://testserver")
    studio = StudioClient("http://testserver", "tok", client=client)
    mcp = create_mcp_server(client=studio, profile="admin", toolsets="all")

    wf = {
        "1": {
            "class_type": "KSampler",
            "inputs": {"seed": "%seed%", "positive": "%prompt%", "width": "%width%", "height": "%height%"},
        }
    }
    raw_result = await mcp.call_tool(
        "relay_api_manage",
        {"action": "creation_test", "workflow": wf, "prompt": "a cat"},
    )
    if hasattr(raw_result, "content"):
        assert not getattr(raw_result, "isError", False)
        res_blocks = raw_result.content
    else:
        res_blocks = raw_result[0] if isinstance(raw_result, tuple) else raw_result
    payload = json.loads(res_blocks[0].text)
    assert payload.get("prompt_id") == "p-123"
    sent_inputs = captured["prompt_body"]["prompt"]["1"]["inputs"]
    assert sent_inputs["seed"] == 42
    assert sent_inputs["width"] == 1024
    assert sent_inputs["height"] == 1024
    assert sent_inputs["positive"] == "a cat"


# ---------------------------------------------------------------------------
# #3: SSRF fence in proxy mode, trailing dot, and non-dotted IPv4 literals
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ssrf_blocks_trailing_dot_non_dotted_ipv4_and_proxy_bypass(monkeypatch):
    with pytest.raises(openai_compat.LlmApiError) as e1:
        openai_compat.check_host_policy_pre_dns("metadata.google.internal.")
    assert e1.value.code == "LLM_ENDPOINT_BLOCKED"

    for raw_host in ("2852039166", "0xa9fea9fe", "169.254.43518"):
        with pytest.raises(openai_compat.LlmApiError) as exc:
            openai_compat.check_host_policy_pre_dns(raw_host)
        assert exc.value.code == "LLM_ENDPOINT_BLOCKED"

    # Proxy mode still rejects loopback/private IP literals and localhost when private endpoints are disallowed
    monkeypatch.setenv("LLM_ALLOW_PRIVATE_ENDPOINTS", "0")
    monkeypatch.setenv("LLM_ALLOWED_PRIVATE_HOSTS", "")
    monkeypatch.setenv("LLM_HTTP_PROXY", "http://proxy.example:8080")
    monkeypatch.setenv("LLM_TRUST_ENV_PROXY", "0")
    for blocked_url in ("http://127.0.0.1:11434/v1/models", "http://localhost:11434/v1/models", "http://2130706433/v1/models"):
        with pytest.raises(openai_compat.LlmApiError) as exc:
            await openai_compat._prepare_connection(blocked_url)
        assert exc.value.code == "LLM_ENDPOINT_BLOCKED"

    # LLM_TRUST_ENV_PROXY=1 without a matching env proxy must NOT skip direct DNS + IP validation
    monkeypatch.setenv("LLM_HTTP_PROXY", "")
    monkeypatch.setenv("LLM_TRUST_ENV_PROXY", "1")
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)

    async def fake_resolve(_host, _port, **_kw):
        return [(0, 0, 0, "", ("127.0.0.1", 443))]

    with pytest.raises(openai_compat.LlmApiError) as exc:
        await openai_compat._prepare_connection("https://rebind.example/v1/models", resolver=fake_resolve)
    assert exc.value.code == "LLM_ENDPOINT_BLOCKED"


# ---------------------------------------------------------------------------
# #4 & #21: Workflow context reads api_graph + weight_files; dialect normalization
# ---------------------------------------------------------------------------


def test_workflow_context_reads_builtin_api_graph_and_normalizes_dialect(tmp_path):
    store, repo = _make_store_and_repo(tmp_path)
    bundles = _bundles()
    assert len(bundles) >= 1
    for idx, sample in enumerate(bundles):
        wf = repo.create(
            "workflows",
            "owner",
            {
                "workflow_key": sample["workflow_key"],
                "workflow_version": sample["manifest"]["version"],
                "model_id": sample["model_id"],
                "title": sample["manifest"].get("title") or sample["workflow_key"],
                "manifest": sample["manifest"],
                "api_graph": sample["api_graph"],
                "state": "active",
            },
            record_id=f"wf-builtin-{idx}",
        )
        ctx = build_workflow_context(store, "owner", workflow_id=wf["id"], params_snapshot={})
        assert ctx["workflow_raw_json"] != "", sample["workflow_key"]
        if not sample["workflow_key"].startswith("upscale"):
            assert ctx["workflow_models"] != "", sample["workflow_key"]

    for ident in ("flux_dev", "flux1_dev_fp8.safetensors", "wan2_1_i2v", "krea2_t2i", "minimax_h3_i2v"):
        assert detect_workflow_dialect(workflow_key=ident) == "natural", ident


# ---------------------------------------------------------------------------
# #5: Provider test does NOT bump version and does NOT overwrite on draft override
# ---------------------------------------------------------------------------


def test_provider_test_preserves_version_and_ignores_draft_override(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    store, _ = _make_store_and_repo(tmp_path)
    created = openai_compat.create_provider(
        store,
        "owner",
        {
            "name": "Test Provider",
            "base_url": "https://api.example.com/v1",
            "model": "gpt-4o",
            "api_key": "sk-secret-1234567890",
        },
    )
    orig_version = created["version"]

    async def fake_test_model(*_a, model, **_kw):
        if model == "draft-fail":
            raise openai_compat.LlmApiError("LLM_UPSTREAM_ERROR", "bad model", 502)
        return {
            "ok": True,
            "model": model,
            "latency_ms": 12,
            "reply_preview": "ok",
            "chat_url": "https://api.example.com/v1/chat/completions",
            "checked_at": "2026-12-08T00:00:00Z",
        }

    monkeypatch.setattr(openai_compat, "test_model_async", fake_test_model)

    app = FastAPI()

    @app.exception_handler(APIError)
    async def api_error(_request: Request, exc: APIError):
        return JSONResponse(envelope(error={"code": exc.code, "message": exc.message}), status_code=exc.status)

    app.state.store = store
    app.dependency_overrides[current_user] = lambda: {"id": "owner", "role": "admin"}
    app.include_router(llm_settings_router)

    with TestClient(app) as client:
        r1 = client.post("/api/settings/llm/providers/test", json={"provider_id": created["id"]})
        assert r1.status_code == 200
        row_after_ok = store.get("llm_providers", created["id"], "owner")
        assert row_after_ok["version"] == orig_version
        assert row_after_ok["last_test_status"] == "ok"

        # Testing a draft model override must NOT overwrite saved provider's last_test_status
        r2 = client.post(
            "/api/settings/llm/providers/test",
            json={"provider_id": created["id"], "model": "draft-fail"},
        )
        assert r2.status_code == 502
        row_after_draft = store.get("llm_providers", created["id"], "owner")
        assert row_after_draft["version"] == orig_version
        assert row_after_draft["last_test_status"] == "ok"


# ---------------------------------------------------------------------------
# #6 & #18: Cancel generation atomicity & SSE stream replay
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_generation_pushes_sse_and_cannot_be_overwritten(tmp_path):
    store, _ = _make_store_and_repo(tmp_path)
    gid = "llmg_0123456789abcdef"
    store.create(
        "llm_generations",
        "owner",
        {
            "state": "running",
            "output_mode": "single",
            "raw_output": "",
            "thinking": "",
            "attached_images": [],
            "effective_slots": {},
            "warnings": [],
            "last_seq": 0,
        },
        record_id=gid,
    )
    live = _LiveStreamState(gid, "owner")
    live.append_delta("raw_output", "content_delta", "hello ")
    seq, snap = live.snapshot_payload()
    assert seq == 1
    assert snap["raw_output"] == "hello "
    assert live.read_after(seq) == []  # No duplicate replay after atomic append_delta

    fut: Future[None] = Future()
    with _STATE_LOCK:
        _ACTIVE_STREAMS[gid] = live
        _ACTIVE_FUTURES[gid] = fut

    try:
        res = cancel_generation(store, "owner", gid)
        assert res["state"] == "cancelled"
        assert live.done_event.is_set()
        assert fut.cancelled()
        events = live.read_after(1)
        assert any(ev_type == "cancelled" for _, ev_type, _ in events)
        # Re-subscribing after active stream removed reads committed terminal DB row cleanly
        chunks = []
        async for chunk in stream_generation_sse(store, "owner", gid):
            chunks.append(chunk)
        assert any('"state":"cancelled"' in c for c in chunks)
    finally:
        with _STATE_LOCK:
            _ACTIVE_STREAMS.pop(gid, None)
            _ACTIVE_FUTURES.pop(gid, None)


# ---------------------------------------------------------------------------
# #7, #8, #9: Native protect_lease race & InstanceService.retention guards/sync
# ---------------------------------------------------------------------------


def test_protect_lease_rechecks_concurrent_renewal_under_admission_lock(tmp_path, monkeypatch):
    _, repo = _make_store_and_repo(tmp_path)
    now = [8300.0]
    lease = repo.create(
        "leases",
        "owner",
        {
            "state": "active",
            "provider": "mock",
            "native_comfy": True,
            "native_ready": True,
            "native_idle_minutes": 120,
            "native_last_busy": 1000.0,  # 1000 + 7200 = 8200 < 8300 (expired initially)
            "deadline_epoch": 12000.0,
            "instance_id": "inst-nat-race",
        },
        record_id="lease-nat-race",
    )
    repo.create(
        "instances",
        "owner",
        {
            "state": "retained_idle",
            "provider": "mock",
            "instance_pool": POOL_NATIVE,
            "native_comfy": True,
            "native_ready": True,
            "lease_id": lease["id"],
            "idle_deadline_at": 8200.0,
            "hard_deadline_at": 12000.0,
        },
        record_id="inst-nat-race",
    )

    # Simulate a concurrent renewal committing right as protect_lease enters admission_lock
    orig_adm = repo.store.admission_lock

    def renewing_adm(*args, **kwargs):
        repo.update("leases", lease["id"], {"native_idle_extended_until": 10000.0, "idle_deadline_at": 10000.0}, "owner")
        return orig_adm(*args, **kwargs)

    monkeypatch.setattr(repo.store, "admission_lock", renewing_adm)
    monkeypatch.setattr(native, "busy", lambda *a, **kw: False)
    monkeypatch.setattr(native, "keepalive_lease", lambda *a, **kw: None)

    kept = native.protect_lease(repo, lease, clock=lambda: now[0], check_remote=False)
    assert kept is True
    refreshed_lease = repo.get("leases", lease["id"], "owner")
    refreshed_inst = repo.get("instances", "inst-nat-race", "owner")
    assert not refreshed_lease.get("native_draining")
    assert not refreshed_inst.get("native_draining")


def test_retention_preserves_allocating_rejects_releasing_lease_and_syncs_deadline_epoch(tmp_path):
    _, repo = _make_store_and_repo(tmp_path)
    now = [1000.0]
    service = InstanceService(repo, clock=lambda: now[0])

    # 1. Allocating instance must not be overwritten to retained_idle
    inst_alloc = repo.create(
        "instances",
        "owner",
        {"state": "allocating", "provider": "mock", "instance_pool": POOL_CREATION, "retention_mode": "retain"},
        record_id="inst-alloc",
    )
    updated_alloc = service.retention("owner", inst_alloc["id"], "retain", 15, "k-alloc", extend_mode="extend")
    assert updated_alloc["state"] == "allocating"

    # 2. Instance with releasing lease or cleanup_claim_token must raise InstanceConflict
    lease_rel = repo.create("leases", "owner", {"state": "releasing", "instance_id": "inst-rel"}, record_id="lease-rel")
    repo.create(
        "instances",
        "owner",
        {"state": "retained_idle", "provider": "mock", "instance_pool": POOL_CREATION, "lease_id": lease_rel["id"]},
        record_id="inst-rel",
    )
    with pytest.raises(InstanceConflict):
        service.retention("owner", "inst-rel", "retain", 10, "k-rel", extend_mode="extend")

    # 3. Creation lease with generation_timeouts=True AND hard_deadline_at must still advance lease.deadline_epoch
    lease_cre = repo.create(
        "leases",
        "owner",
        {
            "state": "idle",
            "provider": "mock",
            "generation_timeouts": True,
            "idle_deadline_at": 2800.0,
            "deadline_epoch": 2800.0,
            "hard_deadline_at": 5000.0,
            "instance_id": "inst-cre-sync",
        },
        record_id="lease-cre-sync",
    )
    repo.create(
        "instances",
        "owner",
        {
            "state": "retained_idle",
            "provider": "mock",
            "instance_pool": POOL_CREATION,
            "lease_id": lease_cre["id"],
            "idle_deadline_at": 2800.0,
            "hard_deadline_at": 5000.0,
        },
        record_id="inst-cre-sync",
    )
    renewed = service.retention("owner", "inst-cre-sync", "retain", 10, "k-cre-sync", extend_mode="extend")
    assert renewed["idle_deadline_at"] == 3400.0
    saved_lease = repo.get("leases", lease_cre["id"], "owner")
    assert saved_lease["idle_deadline_at"] == 3400.0
    assert saved_lease["deadline_epoch"] == 3400.0


# ---------------------------------------------------------------------------
# #10: Native start validates max_allocation_attempts before DB mutations
# ---------------------------------------------------------------------------


def test_native_admit_rejects_invalid_max_attempts_before_creating_job(tmp_path, monkeypatch):
    fkey = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "encryption_key", fkey)
    monkeypatch.setenv("ENCRYPTION_KEY", fkey)
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    monkeypatch.setenv("NATIVE_COMFY_CONNECTION_MODE", "native_ssh")
    _, repo = _make_store_and_repo(tmp_path)
    repo.create(
        "accounts",
        "owner",
        {"state": "connected", "provider": "colab", "email": "a@example.com"},
        record_id="acc-1",
    )
    with pytest.raises(APIError) as exc:
        native.admit(
            repo,
            "owner",
            {"spec": "t4", "account_id": "acc-1", "max_allocation_attempts": 0},
            "bad-max-attempts-key",
        )
    assert exc.value.status == 422
    assert repo.list("jobs", "owner") == []


# ---------------------------------------------------------------------------
# #11 & #28: Local storage LLM stage fail-closed/grace & llm_thumbs cleanup
# ---------------------------------------------------------------------------


def test_local_storage_llm_stage_grace_fail_closed_and_thumb_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    store, _ = _make_store_and_repo(tmp_path)
    owner_hash = hashlib.sha256(b"owner").hexdigest()

    # Freshly written .bin not yet in DB must be protected by grace period
    stage_dir = tmp_path / "llm-stage" / owner_hash
    stage_dir.mkdir(parents=True)
    fresh_bin = stage_dir / "llms_0123456789abcdef.bin"
    fresh_bin.write_bytes(b"img-bytes")
    assert _scan_llm_stage_files(store, "owner", time.time()) == []

    # DB failure must fail closed even for old files
    old_now = time.time() + 7200
    assert len(_scan_llm_stage_files(store, "owner", old_now)) == 1
    with patch.object(store, "list", side_effect=RuntimeError("db locked")):
        assert _scan_llm_stage_files(store, "owner", old_now) == []

    # llm_thumbs cleanup skips running generation thumbs and clears thumb_relpath on completed ones
    thumb_dir = tmp_path / "llm-thumbs" / owner_hash
    thumb_dir.mkdir(parents=True)
    run_thumb = thumb_dir / "llmg_aaaaaaaaaaaaaaaa_0.webp"
    done_thumb = thumb_dir / "llmg_bbbbbbbbbbbbbbbb_0.webp"
    run_thumb.write_bytes(b"run-thumb")
    done_thumb.write_bytes(b"done-thumb")
    store.create(
        "llm_generations",
        "owner",
        {
            "state": "running",
            "attached_images": [{"index": 0, "thumb_relpath": f"llm-thumbs/{owner_hash}/{run_thumb.name}"}],
        },
        record_id="llmg_aaaaaaaaaaaaaaaa",
    )
    store.create(
        "llm_generations",
        "owner",
        {
            "state": "completed",
            "attached_images": [{"index": 0, "thumb_relpath": f"llm-thumbs/{owner_hash}/{done_thumb.name}"}],
        },
        record_id="llmg_bbbbbbbbbbbbbbbb",
    )

    prev_hist = preview_local_storage_cleanup(store, "owner", action="llm_history")
    assert prev_hist["reclaimable_bytes"] == len(b"done-thumb")

    res = execute_local_storage_cleanup(store, "owner", action="llm_thumbs")
    assert res["deleted_count"] == 1
    assert run_thumb.exists()
    assert not done_thumb.exists()
    done_row = store.get("llm_generations", "llmg_bbbbbbbbbbbbbbbb", "owner")
    assert done_row["attached_images"][0]["thumb_relpath"] == ""


# ---------------------------------------------------------------------------
# #12: Windows backslash model reference classified as path_mismatch, no scaffold crash
# ---------------------------------------------------------------------------


def test_windows_backslash_model_reference_does_not_crash_scaffold(tmp_path):
    _, repo = _make_store_and_repo(tmp_path)
    model = repo.create(
        "model_library",
        "owner",
        {
            "filename": "base.safetensors",
            "relative_path": "SDXL/base.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "sha256": "a" * 64,
            "size": 1024,
            "drive_file_id": "1DriveFileId00000000000000000001",
        },
    )
    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": r"SDXL\base.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "cat", "clip": ["1", 1]}},
        "3": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "out"}},
    }
    inspection = inspect_workflow(graph, [model])
    assert inspection["models_ready"] is False
    dep = inspection["dependencies"][0]
    assert dep["match_kind"] == "path_mismatch"
    assert dep["suggested_reference"] == "SDXL/base.safetensors"

    # build_workflow_scaffold must NOT raise ModelError
    sc = build_workflow_scaffold(api_graph=graph, object_info={}, library_models=[model])
    assert sc["report"]["missing_models"]
    assert sc["report"]["missing_models"][0]["match_kind"] == "path_mismatch"


# ---------------------------------------------------------------------------
# #19, #20, #22, #24, #29, #30: Regex safety, parse_llm_output, Chinese clean_result,
# default preset delete cleanup, client dedupe uniqueness, HF search validation
# ---------------------------------------------------------------------------


def test_regex_ast_parse_output_chinese_reverse_and_default_preset_cleanup(tmp_path):
    store, _ = _make_store_and_repo(tmp_path)

    # #19 Nested parentheses ReDoS rejected
    with pytest.raises(APIError) as exc:
        validate_custom_regex("((a+))+b")
    assert exc.value.code == "LLM_REGEX_UNSAFE"

    # #20 Optional unmatched capture group does not crash with AttributeError
    parsed, _ = parse_llm_output(
        "bar",
        resolved_mode="single",
        postprocess={"custom_extract_regex": "(foo)?(bar)"},
    )
    assert parsed["positive"] == "bar"

    # #22 128 KiB Chinese reverse output passes clean_result UTF-8 size check
    zh_text = "测" * 40000  # 120,000 UTF-8 bytes (> 240,000 bytes if ensure_ascii=True)
    job = {"reverse_request": {"model_key": "llm-api-vision", "output_style": "chinese_detailed"}}
    cleaned = clean_result(job, {"prompt_text": zh_text, "thinking": "思" * 10000})
    assert cleaned["prompt_text"] == zh_text

    # #24 Deleting default custom preset resets defaults back to builtin
    custom = create_preset(
        store,
        "owner",
        {
            "name": "Temp Default",
            "scope": "creation",
            "output_mode": "single",
            "messages": [{"id": "u1", "role": "user", "enabled": True, "content": "{{user_input}}"}],
        },
    )
    openai_compat.update_llm_defaults(store, "owner", {"default_creation_preset_id": custom["id"]})
    assert openai_compat.get_llm_defaults(store, "owner")["default_creation_preset_id"] == custom["id"]
    delete_preset(store, "owner", custom["id"])
    assert (
        openai_compat.get_llm_defaults(store, "owner")["default_creation_preset_id"]
        == openai_compat.DEFAULT_LLM_SETTINGS["default_creation_preset_id"]
    )


def test_client_dedupe_does_not_override_server_path_mismatch_rejection_and_hf_search_validation():
    # #29 Physically distinct models with same filename must NOT be promoted to ready_needs_path_rewrite
    class _StubClient:
        def inspect_workflow_models(self, _graph):
            return {
                "dependencies": [
                    {
                        "id": "d1",
                        "reference": "sub/dup.safetensors",
                        "model_type": "loras",
                        "status": "needs_confirmation",
                        "match_kind": "path_mismatch",
                        "suggested_reference": None,
                        "candidates": ["m1", "m2"],
                    }
                ]
            }

        def list_model_library(self, **_kw):
            return {
                "items": [
                    {
                        "id": "m1",
                        "filename": "dup.safetensors",
                        "relative_path": "dup.safetensors",
                        "model_type": "loras",
                        "state": "ready",
                        "drive_file_id": "d_a",
                        "sha256": "1" * 64,
                    },
                    {
                        "id": "m2",
                        "filename": "dup.safetensors",
                        "relative_path": "dup.safetensors",
                        "model_type": "loras",
                        "state": "ready",
                        "drive_file_id": "d_b",
                        "sha256": "2" * 64,
                    },
                ]
            }

    out = inspect_models_with_dedupe(_StubClient(), {"1": {"class_type": "LoraLoader", "inputs": {}}})
    assert out["dedupe_report"]["ready_needs_path_rewrite"] == []
    assert len(out["dedupe_report"]["suspected_duplicates"]) == 1

    # #30 search_hf_files validates types, handles datasets/spaces URLs, rejects non-dict meta
    seen_urls: list[str] = []

    class _FakeHTTP:
        def json(self, url: str):
            seen_urls.append(url)
            if "non-dict" in url:
                return ["not-a-dict"]
            return {
                "sha": "a" * 40,
                "siblings": [{"rfilename": "weights/model.safetensors", "size": 100}],
            }

    sources = Sources(_FakeHTTP())
    with pytest.raises(ModelError):
        sources.search_hf_files(123)  # type: ignore[arg-type]
    with pytest.raises(ModelError):
        sources.search_hf_files("org/repo", filenames=123)  # type: ignore[arg-type]

    res = sources.search_hf_files(
        ["https://huggingface.co/datasets/org/ds-repo", "https://huggingface.co/spaces/org/sp-repo"],
        filenames="model.safetensors",
    )
    assert any("/api/datasets/org/ds-repo" in u for u in seen_urls)
    assert any("/api/spaces/org/sp-repo" in u for u in seen_urls)
    assert len(res["matches"]) == 2
    assert "/datasets/org/ds-repo/resolve/" in res["matches"][0]["download_url"]
    assert res["missing_filenames"] == []

    bad = sources.search_hf_files("org/non-dict")
    assert bad["matches"] == []
    assert bad["warnings"]
