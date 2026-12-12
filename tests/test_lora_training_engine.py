"""Comprehensive offline tests for LoRA Training Studio Step 2.2 (Fizgig engine, SSH proxy, promotion & state machine)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from app import local_storage, main
from app.api_access import match_gateway_route
from app.common import APIError
from app.config import settings
from app.db import Store
from app.fizgig_proxy import FizgigGateway, compute_fizgig_session_cookie
from app.gpu import native_ssh
from app.gpu.compute import GpuConfig, MockColabProvider, MockGPUExecutor
from app.gpu.fizgig_session_service import FizgigSessionService
from app.gpu.instances import POOL_TRAINING
from app.gpu.model_library import ModelLibrary
from app.gpu.model_sources import ModelError
from app.gpu.native_connection import SSH, NativeSshSessionRef, resolve_lease_connection_mode
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.gpu.scheduler_train import reconcile_training_watchdog
from app.gpu.train_fizgig_backend import FizgigBackend
from app.gpu.train_recipes import estimate_training_cu, list_recipes_payload, resolve_base_models_for_owner
from app.gpu.train_repository import TrainRepository
from app.gpu.train_service import TrainRunService
from app.gpu.train_worker import (
    OutputSyncSidecar,
    build_sanitized_webui_env,
    check_ssd_headroom,
    is_allowed_google_upload_url,
    purge_drive_credentials,
    sanitize_log_line,
)
from app.security import encrypt_secret
from fastapi.testclient import TestClient


def _make_store(tmp_path: Path) -> Store:
    return Store(f"sqlite:///{tmp_path / 'train_engine.db'}")


def _seed_dataset(store: Store, owner: str = "owner", count: int = 8) -> dict:
    tr = TrainRepository(store)
    ds = tr.create_dataset(
        owner,
        {
            "name": "test_anima_ds",
            "target_arch": "anima",
            "concept_type": "style",
            "trigger_word": "my_style_trig",
            "keep_tokens": 1,
            "drive_account_id": "acct_drive",
            "drive_folder_id": "drv_ds_folder",
        },
    )
    for i in range(count):
        sha = hashlib.sha256(f"img-{i}".encode()).hexdigest()
        tr.create_item_atomic(
            owner,
            ds["id"],
            sha256=sha,
            data={
                "filename": f"{i + 1:04d}.png",
                "mime": "image/png",
                "width": 1024,
                "height": 1024,
                "size_bytes": 12345,
                "drive_file_id": f"drv_img_{i}",
                "included": True,
                "caption": f"my_style_trig, illustration {i}",
            },
            max_images=500,
        )
    return tr.get_dataset(owner, ds["id"])


def _seed_account(repo: Repository, owner: str = "owner", account_id: str = "acct_drive") -> dict:
    return repo.create(
        "accounts",
        owner,
        {"label": "test-account", "email": "test@example.com", "enabled": True, "archived": False},
        record_id=account_id,
    )


def _valid_safetensors_bytes(payload: bytes = b"tensorweightsdata") -> bytes:
    header = json.dumps({"w": {"dtype": "F16", "shape": [1], "data_offsets": [0, len(payload)]}}).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + payload


# ── 1. Recipes, Catalog & FizgigBackend ──────────────────────────────────────


def test_recipes_catalog_and_dynamic_precision_recalc(tmp_path: Path):
    store = _make_store(tmp_path)
    repo = Repository(store)
    backend = FizgigBackend()

    # T4 capability matrix disables bf16 and forces auto -> int8 (PoC-7)
    t4_caps = backend.capabilities_for("anima", "T4")
    assert t4_caps["supported"] is True
    assert "bf16" not in t4_caps["allowed_precisions"]
    assert t4_caps["resolved_auto_precision"] == "int8"
    assert t4_caps["default_resolution"] == 768

    with pytest.raises(APIError) as exc_info:
        backend.validate_config("anima", {"precision_mode": "bf16"}, "T4")
    assert exc_info.value.code == "CAPABILITY_CONFLICT"

    # Upgrading from T4 -> L4 recalculates auto precision from int8 to native bf16!
    cfg = backend.validate_config("anima", {"precision_mode": "auto", "resolution": 1024}, "T4")
    rp_t4 = backend.resolve_runtime_params("anima", cfg, {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"})
    rp_l4 = backend.resolve_runtime_params("anima", cfg, {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"})
    assert rp_t4["effective_precision"] == "int8"
    assert rp_t4["quantization"] == "int8"
    assert rp_l4["effective_precision"] == "bf16"
    assert rp_l4["quantization"] is None
    assert rp_l4["mixed_precision"] == "bf16"

    # Distilled base model forbidden in light mode without training adapter
    with pytest.raises(APIError) as exc_distilled:
        backend.validate_config(
            "krea2",
            {"precision_mode": "auto"},
            "L4",
            base_models={"dit": {"filename": "krea2_turbo_fp8.safetensors"}},
            allow_p3_arch=True,
        )
    assert exc_distilled.value.code == "DISTILLED_BASE_FORBIDDEN"

    # moss -> moss_image explicit CLI mapping
    assert backend.cli_family("moss") == "moss_image"

    # Shell=False argv rendering + prefs.json + dataset.toml
    model_paths = {
        "dit": "/content/ai-studio/fizgig/models/anima-base-v1.0.safetensors",
        "vae": "/content/ai-studio/fizgig/models/qwen_image_vae.safetensors",
        "text_encoder": "/content/ai-studio/fizgig/models/qwen_3_06b_base.safetensors",
    }
    cache_cmds = backend.render_cache_commands(
        venv_python="/content/ai-studio/fizgig/venv/bin/python",
        repo_dir="/content/ai-studio/fizgig/repo",
        arch="anima",
        dataset_toml_path="/content/ai-studio/fizgig/datasets/ds/dataset.toml",
        model_paths=model_paths,
        runtime_params=rp_l4,
    )
    assert [name for name, _ in cache_cmds] == ["cache_latents", "cache_text"]
    assert "--stage" in cache_cmds[0][1] and "latents" in cache_cmds[0][1]
    assert "--model" in cache_cmds[0][1] and model_paths["vae"] in cache_cmds[0][1]
    assert "--stage" in cache_cmds[1][1] and "text" in cache_cmds[1][1]
    assert "--model" in cache_cmds[1][1] and model_paths["text_encoder"] in cache_cmds[1][1]

    train_argv, _ = backend.render_train_command(
        venv_python="/content/ai-studio/fizgig/venv/bin/python",
        repo_dir="/content/ai-studio/fizgig/repo",
        arch="anima",
        run_name="my_lora; rm -rf /",
        dataset_toml_path="/content/ai-studio/fizgig/datasets/ds/dataset.toml",
        output_dir="/content/ai-studio/fizgig/output_loras/trn_1",
        model_paths=model_paths,
        config={**cfg, "network_type": "lokr", "enable_dop": True},
        actual_spec="L4",
        resume_state_dir="/content/ai-studio/fizgig/resume/state_ep4",
    )
    assert isinstance(train_argv, list)
    assert "--resume" in train_argv
    assert "--precision" in train_argv and "bf16" in train_argv
    assert "--mixed_precision" not in train_argv
    assert "--network_type" in train_argv and "lokr" in train_argv
    assert "--dop" in train_argv
    assert "--save_state_on_train_end" in train_argv
    assert "--training_maps" in train_argv

    prefs = backend.render_prefs_json(
        web_session_key="k" * 32,
        model_paths_by_arch={"anima": model_paths},
    )
    assert prefs["anima_dit"] == model_paths["dit"]
    assert prefs["anima_vae"] == model_paths["vae"]
    assert prefs["anima_text_encoder"] == model_paths["text_encoder"]
    assert prefs["web_port"] == "8081"
    assert prefs["update_check"] == "0"

    toml_str = backend.render_dataset_toml(
        image_directory="/content/ai-studio/fizgig/datasets/ds/dataset",
        cache_directory="/content/ai-studio/fizgig/cache/ds",
        resolution=1024,
        batch_size=1,
        num_repeats=2,
    )
    assert "[general]" in toml_str and "[[datasets]]" in toml_str

    # External-first catalog & CU estimate (including grace-window warning on T4 1024px)
    bm = resolve_base_models_for_owner(repo, "owner", "anima")
    assert bm["dit"]["source_mode"] == "external_first"
    assert bm["dit"]["download_url"].startswith("https://huggingface.co/")
    est = estimate_training_cu(
        store,
        "owner",
        arch="anima",
        gpu_spec="T4",
        image_count=20,
        num_repeats=2,
        max_train_epochs=10,
        resolution=1024,
    )
    assert est["epoch_exceeds_grace_warning"] is True
    assert est["estimated_cu"] > 0

    payload = list_recipes_payload(repo, "owner", gpu_spec="L4")
    assert len(payload["recipes"]) == 6
    assert payload["backend"] == "fizgig"


# ── 2. train_worker.py Security, SSD Headroom & OutputSyncSidecar ────────────


def test_train_worker_token_purge_ssd_check_and_sidecar(tmp_path: Path):
    # SSD headroom check rejects insufficient free space
    with pytest.raises(RuntimeError, match="train_disk_insufficient"):
        check_ssd_headroom(tmp_path, min_free_bytes=10**18)

    # Credential purge & sanitized WebUI env
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "drive_token.secret").write_text("ya29.secret_drive_token", encoding="utf-8")
    secrets_mem = {"drive_token": "ya29.secret", "hf_token": "hf_secret123", "fizgig_password": "fg_pw"}
    purge_drive_credentials(work_dir, secrets_mem)
    assert not (work_dir / "drive_token.secret").exists()
    assert "drive_token" not in secrets_mem
    assert "hf_token" not in secrets_mem

    webui_env = build_sanitized_webui_env(
        {"PATH": "/usr/bin", "DRIVE_TOKEN": "bad", "HF_TOKEN": "hf_bad", "GOOGLE_OAUTH_TOKEN": "bad"},
        fizgig_password="session_pw",
        user_data_dir=tmp_path / "ud",
        venv_dir=tmp_path / "venv",
    )
    assert "DRIVE_TOKEN" not in webui_env
    assert "HF_TOKEN" not in webui_env
    assert "GOOGLE_OAUTH_TOKEN" not in webui_env
    assert webui_env["FIZGIG_PASSWORD"] == "session_pw"

    # Log redaction
    assert "[REDACTED]" in sanitize_log_line("GET https://example.com/?access_token=abc123&foo=1 Bearer eyJaaa")
    assert is_allowed_google_upload_url("https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&id=1")
    assert not is_allowed_google_upload_url("https://evil.example.com/upload/drive/v3/files")

    # OutputSyncSidecar: 2-tick anti-half-read, 401 grant_expired recovery, local old state pruning
    out_dir = tmp_path / "output_loras"
    out_dir.mkdir()
    ckpt_file = out_dir / "demo-000001.safetensors"
    ckpt_file.write_bytes(_valid_safetensors_bytes())
    (out_dir / "inprogress.safetensors.partial").write_bytes(b"partial")

    st1 = out_dir / "demo-000001-state"
    st2 = out_dir / "demo-000002-state"
    st1.mkdir()
    st2.mkdir()
    (st1 / "training_state.json").write_text('{"epoch": 1}', encoding="utf-8")
    (st2 / "training_state.json").write_text('{"epoch": 2}', encoding="utf-8")

    put_calls: list[str] = []
    fail_first = {"flag": True}

    def fake_put(url, chunk, headers):
        put_calls.append(url)
        if fail_first["flag"]:
            fail_first["flag"] = False
            return 410, {}, b""
        return 200, {}, json.dumps({"id": f"drv_up_{len(put_calls)}"}).encode("utf-8")

    sidecar = OutputSyncSidecar(out_dir, work_dir, sync_state_enabled=True, http_put_fn=fake_put)
    sidecar.scan_once()
    # First scan must NOT emit upload_requests (anti-half-read requires 2 consecutive stable scans)
    assert sidecar.snapshot()["upload_requests"] == []
    sidecar.scan_once()
    reqs = sidecar.snapshot()["upload_requests"]
    assert len(reqs) == 3  # ckpt + state1 + state2 (.partial ignored!)

    # Provide grants -> first PUT gets 410 -> marked expired_grants; next grant succeeds
    grants = {
        r["file_key"]: {"upload_url": f"https://www.googleapis.com/upload/drive/v3/files?upload_id=u{i}"}
        for i, r in enumerate(reqs)
    }
    (work_dir / "upload_grants.json").write_text(json.dumps(grants), encoding="utf-8")
    sidecar.process_grants_once()
    snap1 = sidecar.snapshot()
    assert len(snap1["expired_grants"]) == 1
    assert len(snap1["completed_uploads"]) == 2

    # Re-issue fresh grant and retry
    sidecar.process_grants_once()
    snap2 = sidecar.snapshot()
    assert len(snap2["completed_uploads"]) == 3

    # Apply acks with verified_latest_state_epoch=2 -> prunes local demo-000001-state, keeps demo-000002-state!
    pruned = sidecar.apply_sync_acks([r["file_key"] for r in reqs], verified_latest_state_epoch=2)
    assert pruned == 1
    assert not st1.exists()
    assert st2.exists()


# ── 3. Generic Native SSH Tunnel Refactoring & Service-Kind Dispatch ─────────


def test_native_ssh_fizgig_ref_and_idle_refresh_never_calls_comfy_queue(tmp_path: Path, monkeypatch):
    store = _make_store(tmp_path)
    repo = Repository(store)
    tr = TrainRepository(store)

    inst = repo.create(
        "instances",
        "owner",
        {"state": "ready", "instance_pool": POOL_TRAINING, "active_mode": "native_webui", "training_active": False},
    )
    lease = repo.create(
        "leases",
        "owner",
        {
            "state": "active",
            "instance_id": inst["id"],
            "account_id": "acct_1",
            "fizgig_native": True,
            "fizgig_ready": True,
            "service_kind": "fizgig",
            "remote_port": 8081,
            "native_bootstrap_job_id": "job_fg_1",
            "domain_generation": 0,
        },
    )
    assert resolve_lease_connection_mode(lease) == SSH
    ref = NativeSshSessionRef.from_lease(lease)
    assert ref is not None
    assert ref.service_kind == "fizgig"
    assert ref.remote_port == 8081

    snap_lease, deadline = native_ssh.session_snapshot(repo, ref)
    assert snap_lease is not None and snap_lease["id"] == lease["id"]
    assert deadline is None

    # Create active fizgig session with training_active=True -> _refresh_idle must NOT rotate or call /queue
    sess, _ = tr.create_fizgig_session(
        "owner",
        {"training_active": True},
        instance_id=inst["id"],
        lease_id=lease["id"],
        state="training",
    )

    queue_called = {"count": 0}

    class _ForbidHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, *args, **kwargs):
            queue_called["count"] += 1
            raise AssertionError(f"Must never probe ComfyUI URL on fizgig lease: {url}")

    monkeypatch.setattr(native_ssh.httpx, "AsyncClient", _ForbidHttpClient)

    async def _run_check():
        mgr = native_ssh.ColabSshTunnelManager(repo)
        try:
            disposed = {"count": 0}

            async def fake_dispose(entry):
                disposed["count"] += 1

            mgr._dispose = fake_dispose  # type: ignore[method-assign]
            fake_entry = SimpleNamespace(
                healthy=True,
                token_expires_at=time.time() + 60,  # near expiry!
                active_streams=0,
                local_port=19999,
            )
            mgr.entries[ref] = fake_entry

            # While training_active=True: must NOT dispose, must NOT call /queue
            await mgr._refresh_idle(ref)
            assert queue_called["count"] == 0
            assert disposed["count"] == 0
            assert ref in mgr.entries

            # Switch training_active=False -> idle rotation rotates cleanly without calling /queue
            tr.update_fizgig_session("owner", sess["id"], {"training_active": False}, state="ready")
            await mgr._refresh_idle(ref)
            assert queue_called["count"] == 0
            assert disposed["count"] == 1
            assert ref not in mgr.entries
        finally:
            await mgr.shutdown()

    asyncio.run(_run_check())

    # Gateway route matching for kind="fizgig" preserves ?t= query token
    scope = {
        "type": "http",
        "path": "/api/schema",
        "raw_path": b"/api/schema",
        "query_string": b"t=fizgigtoken123",
        "headers": [(b"host", b"fizgig.example.com")],
    }
    matched = match_gateway_route(scope, kind="fizgig", dedicated_host_url="https://fizgig.example.com")
    assert matched is not None
    assert matched["entry"] == "host"
    assert matched["scope"]["query_string"] == b"t=fizgigtoken123"


# ── 4. Fizgig Proxy Auth, Handoff JTI Replay Defense & PoC-4 Cookie Injection ─


def test_fizgig_proxy_handoff_auth_cookie_injection_and_sse(tmp_path: Path, monkeypatch):
    store = _make_store(tmp_path)
    repo = Repository(store)
    tr = TrainRepository(store)
    _seed_account(repo, "owner", "acct_drive")

    fg_pwd = "supersecret_fizgig_pw"
    fg_key = "0123456789abcdef0123456789abcdef"
    expected_cookie = compute_fizgig_session_cookie(fg_key, fg_pwd)

    seen_headers: list[dict[str, str]] = []

    def _mock_fizgig_transport(request: httpx.Request) -> httpx.Response:
        hdrs = {k.lower(): v for k, v in request.headers.items()}
        seen_headers.append(hdrs)
        if request.url.path.startswith("/api/log"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream", "Set-Cookie": "fizgig_session=leaked_upstream"},
                content=b"data: hello-sse\n\n",
            )
        if hdrs.get("cookie") != f"fizgig_session={expected_cookie}":
            return httpx.Response(401, content=b"unauthorized")
        body = json.dumps({"logged_in": True, "host": hdrs.get("host"), "x_tok": hdrs.get("x-fizgig-token")}).encode()
        return httpx.Response(
            200,
            headers={"Content-Type": "application/json", "Set-Cookie": "fizgig_session=should_be_stripped"},
            content=body,
        )

    from cryptography.fernet import Fernet

    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-for-fizgig-proxy-32b")
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_native_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_public_url", "http://fizgig.local:8791")
    monkeypatch.setattr(settings, "site_url", "http://localhost:8788")

    sess, _ = tr.create_fizgig_session(
        "owner",
        {
            "encrypted_fizgig_password": encrypt_secret(fg_pwd),
            "encrypted_web_session_key": encrypt_secret(fg_key),
            "remote_port": 8081,
            "last_proxy_activity_at": "2020-01-01T00:00:00Z",
        },
        state="ready",
    )

    # Issue one-time handoff ticket
    fg_svc = FizgigSessionService(store, "owner")
    handoff = fg_svc.issue_handoff(sess["id"])
    ticket = handoff["ticket"]

    stub_studio = SimpleNamespace(
        state=SimpleNamespace(
            repo=repo,
            _fizgig_upstream_override="http://127.0.0.1:8081",
        )
    )
    gateway = FizgigGateway(stub_studio)
    gateway._http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(_mock_fizgig_transport),
        follow_redirects=False,
        trust_env=False,
    )

    async def asgi_entry(scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await gateway.close()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        await gateway.handle(scope, receive, send, entry="host")

    with TestClient(asgi_entry, base_url="http://fizgig.local:8791") as client:
        # 1. Unauthenticated request -> 401
        r_unauth = client.get("/api/schema")
        assert r_unauth.status_code == 401

        # 2. Handoff succeeds once & sets studio_fizgig cookie
        r_handoff = client.post(
            "/_studio/fizgig-session",
            data={"ticket": ticket},
            headers={"Origin": "http://localhost:8788"},
            follow_redirects=False,
        )
        assert r_handoff.status_code == 303
        assert "studio_fizgig" in r_handoff.cookies

        # 3. Handoff JTI replay MUST fail with 401!
        r_replay = client.post(
            "/_studio/fizgig-session",
            data={"ticket": ticket},
            headers={"Origin": "http://localhost:8788"},
            follow_redirects=False,
        )
        assert r_replay.status_code == 401

        # 4. Authenticated request injects Host: 127.0.0.1:8081 & fizgig_session cookie, strips Set-Cookie, preserves X-Fizgig-Token
        r_api = client.get(
            "/api/schema",
            headers={"X-Fizgig-Token": "csrf-tok-99", "Cookie": "studio_fizgig=" + r_handoff.cookies["studio_fizgig"] + "; evil=1"},
        )
        assert r_api.status_code == 200
        data = r_api.json()
        assert data["logged_in"] is True
        assert data["host"] == "127.0.0.1:8081"
        assert data["x_tok"] == "csrf-tok-99"
        assert "set-cookie" not in {k.lower() for k in r_api.headers}
        assert seen_headers[-1]["cookie"] == f"fizgig_session={expected_cookie}"

        # 5. SSE stream works without buffering/rewriting
        r_sse = client.get("/api/log")
        assert r_sse.status_code == 200
        assert "text/event-stream" in r_sse.headers.get("content-type", "")
        assert "data: hello-sse" in r_sse.text

        # Wait briefly for async activity update
        time.sleep(0.05)
        refreshed_sess = tr.get_fizgig_session("owner", sess["id"])
        assert refreshed_sess["last_proxy_activity_at"] != "2020-01-01T00:00:00Z"

        # 6. Disabling LORA_FIZGIG_NATIVE_ENABLED blocks proxy immediately with 403
        monkeypatch.setattr(settings, "lora_fizgig_native_enabled", False)
        r_disabled = client.get("/api/schema")
        assert r_disabled.status_code == 403


# ── 5. End-to-End Scheduler State Machine, Grant Expiry, Stop & Resume Lock ──


def test_scheduler_lora_train_e2e_grant_expiry_resume_pin_and_cleanup_409(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    store = _make_store(tmp_path)
    repo = Repository(store)
    tr = TrainRepository(store)
    _seed_account(repo, "owner", "acct_drive")
    ds = _seed_dataset(store, "owner", count=4)

    now = [1_750_000_000.0]
    provider = MockColabProvider()
    executor = MockGPUExecutor()
    executor.mock_train_profile = {"total_epochs": 2, "steps_per_epoch": 2}
    executor.mock_upload_fault = "grant_expired_once"  # Force 401/410 grant rebuild on first upload!

    sched = Scheduler(
        store,
        provider_factory=lambda *_: provider,
        executor_factory=lambda *_: executor,
        config=GpuConfig(enabled=True, real_enabled=False),
        clock=lambda: now[0],
    )

    svc = TrainRunService(store, "owner", clock=lambda: now[0])
    run = svc.submit_run(
        {
            "dataset_id": ds["id"],
            "recipe_id": "anima-character",
            "name": "e2e_anima",
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 2,
            "save_every_n_epochs": 1,
            "sample_every_n_epochs": 1,
            "sample_prompts": ["my_style_trig, portrait"],
            "post_completion_retention": {"mode": "save", "idle_minutes": 0},
        },
        idempotency_key="idem-e2e-1",
    )
    assert run["state"] == "queued"

    # Idempotent replay returns exact same run
    run_dup = svc.submit_run(
        {"dataset_id": ds["id"], "recipe_id": "anima-character"},
        idempotency_key="idem-e2e-1",
    )
    assert run_dup["id"] == run["id"]

    # Advance scheduler until completed
    for _ in range(30):
        sched.tick()
        now[0] += 5.0
        cur_job = repo.get("jobs", run["job_id"], "owner")
        if cur_job and cur_job.get("state") in {"completed", "failed", "cancelled"}:
            break

    final_job = repo.get("jobs", run["job_id"], "owner")
    assert final_job["state"] == "completed"
    detail = svc.get_run_detail(run["id"])
    assert detail["state"] == "completed"
    assert len(detail["checkpoints"]) == 2
    assert detail["latest_verified_state_epoch"] == 2
    assert detail["latest_verified_state_folder_id"] is not None
    assert len(detail["loss_history"]) >= 2
    # Sample WebP thumbnail was materialized on disk under train-sample-thumbs!
    thumb_bytes = svc.read_sample_thumb(run["id"], detail["checkpoints"][0]["id"], 0)
    assert thumb_bytes == b"RIFFmockwebp"

    # local_storage recognizes & cleans train_sample_thumbs
    overview = local_storage.get_local_storage_overview(store, "owner")
    cat_map = {c["key"]: c for c in overview["categories"]}
    assert "train_sample_thumbs" in cat_map
    assert cat_map["train_sample_thumbs"]["count"] >= 1
    clean_res = local_storage.execute_local_storage_cleanup(store, "owner", action="train_sample_thumbs")
    assert clean_res["deleted_count"] >= 1

    # Resume child run atomically pins parent's latest_verified_state_folder_id
    child_run = svc.resume_run(
        run["id"],
        {"max_train_epochs": 4, "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
        idempotency_key="idem-resume-1",
    )
    assert child_run["parent_run_id"] == run["id"]
    assert child_run["pinned_state_folder_id"] == detail["latest_verified_state_folder_id"]

    # Cleanup on parent MUST return 409 while child run is queued/active and pinning state!
    with pytest.raises(APIError) as exc_pin:
        svc.cleanup_artifacts(run["id"])
    assert exc_pin.value.status == 409
    assert exc_pin.value.code == "STATE_PINNED_BY_RESUME_CHILD"

    # Once child run is terminal, parent cleanup succeeds and preserves promoted models
    tr.update_train_run("owner", child_run["id"], {}, state="cancelled")
    tr.update_checkpoint("owner", detail["checkpoints"][0]["id"], {"promoted_model_id": "ml_kept"}, state="promoted")
    cleanup_out = svc.cleanup_artifacts(run["id"])
    assert detail["checkpoints"][1]["id"] in cleanup_out["cleaned_checkpoint_ids"]
    assert detail["checkpoints"][0]["id"] not in cleanup_out["cleaned_checkpoint_ids"]
    assert tr.get_checkpoint("owner", detail["checkpoints"][0]["id"])["state"] == "promoted"
    assert tr.get_checkpoint("owner", detail["checkpoints"][1]["id"])["state"] == "cleaned"


def test_graceful_upload_window_timeout_and_watchdog_reconcile(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "lora_train_graceful_upload_timeout_seconds", 30)
    store = _make_store(tmp_path)
    repo = Repository(store)
    tr = TrainRepository(store)
    _seed_account(repo, "owner", "acct_drive")
    ds = _seed_dataset(store, "owner", count=2)

    now = [1_750_000_000.0]
    provider = MockColabProvider()
    executor = MockGPUExecutor()
    executor.mock_train_profile = {"total_epochs": 6, "steps_per_epoch": 2}
    executor.mock_upload_fault = "always_fail"  # Simulate persistent Drive upload outage!
    executor.mock_pause_delay_polls = 100

    sched = Scheduler(
        store,
        provider_factory=lambda *_: provider,
        executor_factory=lambda *_: executor,
        config=GpuConfig(enabled=True, real_enabled=False),
        clock=lambda: now[0],
    )
    svc = TrainRunService(store, "owner", clock=lambda: now[0])
    run = svc.submit_run(
        {
            "dataset_id": ds["id"],
            "recipe_id": "anima-character",
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 6,
            "post_completion_retention": {"mode": "retain", "idle_minutes": 15},
        },
        idempotency_key="idem-timeout-1",
    )

    # Advance until running
    for _ in range(10):
        sched.tick()
        now[0] += 2.0
        if (repo.get("jobs", run["job_id"], "owner") or {}).get("state") == "running":
            break
    assert repo.get("jobs", run["job_id"], "owner")["state"] == "running"

    # Trigger graceful save_and_stop, then advance clock past 30s grace window
    svc.stop_run(run["id"], mode="save_and_stop")
    sched.tick()  # Redelivers stop_control
    now[0] += 60.0  # Exceed grace_deadline_epoch!
    for _ in range(10):
        sched.tick()
        now[0] += 2.0
        j = repo.get("jobs", run["job_id"], "owner")
        if j and j["state"] in {"completed", "failed", "cancelled"}:
            break

    final_run = tr.get_train_run("owner", run["id"])
    assert final_run["stop_reason"] == "graceful_upload_timeout"
    assert final_run.get("graceful_timeout") is True
    # Instance must NOT enter retained_idle on graceful timeout
    inst = repo.get("instances", final_run["instance_id"], "owner")
    assert inst["state"] in {"deleted", "releasing"}

    # Watchdog reconciles stale uploading checkpoints & orphaned fizgig sessions
    stale_ckpt = tr.create_checkpoint("owner", run["id"], {"filename": "orphan.safetensors"}, state="uploading")
    del_inst = repo.create("instances", "owner", {"state": "deleted", "instance_pool": POOL_TRAINING})
    orphan_sess, _ = tr.create_fizgig_session("owner", {}, instance_id=del_inst["id"], state="ready")
    recovered = reconcile_training_watchdog(store, now_epoch=now[0])
    assert recovered >= 2
    assert tr.get_checkpoint("owner", stale_ckpt["id"])["state"] == "upload_aborted"
    assert tr.get_fizgig_session("owner", orphan_sess["id"])["state"] == "closed"


# ── 6. Two-Phase Copy-Only Promotion (Idempotent Partial-Failure Recovery) ───


def test_two_phase_copy_only_lora_promotion_and_partial_failure_recovery(tmp_path: Path):
    store = _make_store(tmp_path)
    repo = Repository(store)
    _seed_account(repo, "owner", "acct_drive")

    valid_bytes = _valid_safetensors_bytes(b"real_lora_weights_v1")
    valid_sha = hashlib.sha256(valid_bytes).hexdigest()

    class _FakeDrive:
        base_url = "https://www.googleapis.com/drive/v3"
        account_id = "acct_drive"
        _owns_client = False

        def __init__(self):
            self.copy_calls = 0
            self.copied_files: dict[str, dict] = {}
            self.files = {
                "drv_ckpt_good": {
                    "id": "drv_ckpt_good",
                    "name": "style-000004.safetensors",
                    "size": str(len(valid_bytes)),
                    "sha256Checksum": valid_sha,
                    "md5Checksum": hashlib.md5(valid_bytes).hexdigest(),
                    "trashed": False,
                    "bytes": valid_bytes,
                },
                "drv_ckpt_bad": {
                    "id": "drv_ckpt_bad",
                    "name": "evil.safetensors",
                    "size": "16",
                    "sha256Checksum": hashlib.sha256(b"not_safetensors!").hexdigest(),
                    "trashed": False,
                    "bytes": b"not_safetensors!",
                },
            }

        def _q(self, v):
            return v

        def model_cache(self):
            return {"folder_id": "drv_models_root"}

        def _cached_folder(self, key, name, parent):
            return f"folder_{key}"

        def _request(self, method, url, params=None, headers=None, **kwargs):
            if url.endswith("/files") and params and "q" in params:
                return httpx.Response(200, json={"files": list(self.copied_files.values())})
            fid = url.rsplit("/", 1)[-1]
            entry = self.files.get(fid)
            if not entry:
                return httpx.Response(404, json={})
            if params and params.get("alt") == "media":
                return httpx.Response(206, content=entry["bytes"][:64])
            return httpx.Response(200, json={k: v for k, v in entry.items() if k != "bytes"})

        def _ensure_ok(self, response, action):
            assert 200 <= response.status_code < 300, f"{action} failed: {response.status_code}"
            return response.json()

        def copy_file_to_folder(self, source_file_id, target_folder_id, name, app_properties=None):
            self.copy_calls += 1
            src = self.files[source_file_id]
            copied = {
                "id": f"drv_copied_{self.copy_calls}",
                "name": name,
                "size": src["size"],
                "sha256Checksum": src["sha256Checksum"],
                "md5Checksum": src.get("md5Checksum"),
                "trashed": False,
            }
            self.copied_files[name] = copied
            return copied

        def close(self):
            pass

    fake_drive = _FakeDrive()
    lib = ModelLibrary(repo, "owner", drive=fake_drive)

    # 1. Invalid .safetensors magic header MUST be rejected before copy!
    with pytest.raises(ModelError):
        lib.copy_and_register_from_drive_file(
            source_file_id="drv_ckpt_bad",
            filename_value="evil.safetensors",
            expected_sha256=fake_drive.files["drv_ckpt_bad"]["sha256Checksum"],
            expected_size=16,
            idempotency_key="promote-bad",
        )
    assert fake_drive.copy_calls == 0

    # 2. Simulate Phase A copy succeeding, Phase B DB create failing once -> retry reuses copied file!
    orig_create = repo.create
    fail_once = {"flag": True}

    def flaky_create(collection, owner, data, record_id=None):
        if collection == "model_library" and fail_once["flag"]:
            fail_once["flag"] = False
            raise RuntimeError("simulated DB commit failure after Drive copy")
        return orig_create(collection, owner, data, record_id=record_id)

    repo.create = flaky_create  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated DB commit failure"):
        lib.copy_and_register_from_drive_file(
            source_file_id="drv_ckpt_good",
            filename_value="style-000004.safetensors",
            architecture="anima",
            trigger_words=["my_style_trig"],
            expected_sha256=valid_sha,
            expected_size=len(valid_bytes),
            training_run_id="trn_1",
            training_checkpoint_id="tck_1",
            idempotency_key="promote-retry-1",
        )
    assert fake_drive.copy_calls == 1  # Phase A completed!

    # Retry with same Idempotency-Key -> reuses existing copied Drive object (copy_calls stays 1!)
    model = lib.copy_and_register_from_drive_file(
        source_file_id="drv_ckpt_good",
        filename_value="style-000004.safetensors",
        architecture="anima",
        trigger_words=["my_style_trig"],
        expected_sha256=valid_sha,
        expected_size=len(valid_bytes),
        training_run_id="trn_1",
        training_checkpoint_id="tck_1",
        idempotency_key="promote-retry-1",
    )
    assert fake_drive.copy_calls == 1
    assert model["model_type"] == "loras"
    assert model["state"] == "ready"
    assert model["source_kind"] == "studio_training"
    assert model["trigger_words"] == ["my_style_trig"]
    assert model["drive_file_id"] == "drv_copied_1"
    # Source file untouched (copy-only, never moved!)
    assert "drv_ckpt_good" in fake_drive.files


# ── 7. Native Fizgig Scheduler Lifecycle, Dual-Signal Idle Reclaim & Routes ──


def test_fizgig_native_scheduler_lifecycle_idle_reclaim_and_cleanup_409(tmp_path: Path, monkeypatch):
    from cryptography.fernet import Fernet

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(settings, "session_secret", "test-secret-for-fizgig-lifecycle-32b")
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_native_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_public_url", "https://fizgig.example.com")

    store = _make_store(tmp_path)
    repo = Repository(store)
    tr = TrainRepository(store)
    _seed_account(repo, "owner", "acct_drive")
    ds = _seed_dataset(store, "owner", count=2)

    now = [1_750_000_000.0]
    provider = MockColabProvider()
    executor = MockGPUExecutor()
    sched = Scheduler(
        store,
        provider_factory=lambda *_: provider,
        executor_factory=lambda *_: executor,
        config=GpuConfig(enabled=True, real_enabled=False),
        clock=lambda: now[0],
    )

    fg_svc = FizgigSessionService(store, "owner", clock=lambda: now[0])
    sess = fg_svc.start_session(
        {
            "arch_list": ["anima"],
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "mounted_dataset_ids": [ds["id"]],
            "retain_idle_minutes": 10,
            "sync_state_enabled": False,
        },
        idempotency_key="idem-fg-1",
    )
    assert sess["state"] == "starting"
    assert "encrypted_fizgig_password" not in sess

    # Advance scheduler until Native Fizgig reaches ready state with SSH host keys pinned
    for _ in range(12):
        sched.tick()
        now[0] += 2.0
        cur = tr.get_fizgig_session("owner", sess["id"])
        if cur and cur["state"] == "ready":
            break

    ready_sess = tr.get_fizgig_session("owner", sess["id"])
    assert ready_sess["state"] == "ready"
    lease = repo.get("leases", ready_sess["lease_id"], "owner")
    assert lease.get("fizgig_ready") is True
    assert lease.get("ssh_host_pubkeys")

    # While fizgig_session is active, cleanup-artifacts on linked run MUST return 409!
    run_svc = TrainRunService(store, "owner", clock=lambda: now[0])
    tr.update_train_run("owner", ready_sess["run_id"], {}, state="completed")
    with pytest.raises(APIError) as exc_fg:
        run_svc.cleanup_artifacts(ready_sess["run_id"])
    assert exc_fg.value.status == 409
    assert exc_fg.value.code == "FIZGIG_SESSION_ACTIVE"

    # Dual-signal idle timeout: set last_proxy_activity_at 20 minutes ago while training_active=False -> auto save_and_stop -> closed
    tr.update_fizgig_session("owner", sess["id"], {"last_proxy_activity_at": "2020-01-01T00:00:00Z", "training_active": False})
    for _ in range(10):
        sched.tick()
        now[0] += 5.0
        cur = tr.get_fizgig_session("owner", sess["id"])
        if cur and cur["state"] == "closed":
            break
    closed_sess = tr.get_fizgig_session("owner", sess["id"])
    assert closed_sess["state"] == "closed"
    assert closed_sess["close_reason"] == "fizgig_idle_timeout"


def test_stage2_train_http_routes_and_disabled_flags(tmp_path: Path, monkeypatch):
    from app.common import current_user, get_store

    store = _make_store(tmp_path)
    repo = Repository(store)
    _seed_account(repo, "owner", "acct_drive")
    ds = _seed_dataset(store, "owner", count=3)

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_native_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_public_url", "https://fizgig.example.com")

    main.app.dependency_overrides[current_user] = lambda: {"id": "owner", "role": "owner"}
    main.app.dependency_overrides[get_store] = lambda: store
    try:
        with TestClient(main.app) as client:
            r_recipes = client.get("/api/gpu/train/recipes?gpu=T4")
            assert r_recipes.status_code == 200
            body = r_recipes.json()["data"]
            assert body["backend"] == "fizgig"
            assert body["capabilities"]["anima"]["T4"]["resolved_auto_precision"] == "int8"

            r_slot = client.get("/api/gpu/train/slot")
            assert r_slot.status_code == 200
            assert r_slot.json()["data"]["occupied"] is False

            r_prev = client.post(
                "/api/gpu/train/runs/preview",
                json={
                    "dataset_id": ds["id"],
                    "recipe_id": "anima-character",
                    "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
                },
            )
            assert r_prev.status_code == 200
            assert r_prev.json()["data"]["runtime_params"]["effective_precision"] == "int8"

            # LORA_FIZGIG_NATIVE_ENABLED=0 rejects fizgig session endpoints with 403
            monkeypatch.setattr(settings, "lora_fizgig_native_enabled", False)
            r_fg_off = client.post(
                "/api/gpu/train/fizgig/sessions/preview",
                json={"arch_list": ["anima"]},
            )
            assert r_fg_off.status_code == 403
    finally:
        main.app.dependency_overrides.clear()


def test_headless_preview_rejects_filename_collision(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    store = _make_store(tmp_path)
    repo = Repository(store)
    ds = _seed_dataset(store)
    picks = {
        role: repo.create("model_library", "owner", {
            "filename": "weights.safetensors", "model_type": category, "state": "ready", "drive_file_id": role,
        })["id"]
        for role, category in (("dit", "diffusion_models"), ("vae", "vae"))
    }
    with pytest.raises(APIError) as exc:
        TrainRunService(store, "owner").preview_run({
            "dataset_id": ds["id"], "recipe_id": "anima-character", "base_model_overrides": picks,
        })
    assert exc.value.code == "MODEL_FILENAME_CONFLICT"


def test_prefetch_revalidates_cached_weights_and_downloads(tmp_path, monkeypatch):
    from app.gpu import train_worker

    downloads = []

    def download(url, target, headers):
        downloads.append(url)
        return target.write_bytes(b"data")

    monkeypatch.setattr(train_worker, "_download_stream_to_file", download)
    target = tmp_path / "weights.safetensors"
    target.write_bytes(b"truncated")
    spec = {"role": "dit", "filename": target.name, "size": 4, "download_url": "https://example.test/1"}
    train_worker.prefetch_base_models(tmp_path, [spec])
    assert target.read_bytes() == b"data"
    train_worker.prefetch_base_models(tmp_path, [spec])
    assert downloads == [spec["download_url"]]
    spec["download_url"] = "https://example.test/2"
    train_worker.prefetch_base_models(tmp_path, [spec])
    assert len(downloads) == 2
    assert "example.test" not in next(tmp_path.glob(".*.cache.json")).read_text()
    with pytest.raises(RuntimeError, match="base_model_size_mismatch"):
        train_worker.prefetch_base_models(tmp_path, [{**spec, "size": 5}])
    assert not target.exists()
    with pytest.raises(RuntimeError, match="base_model_checksum_mismatch"):
        train_worker.prefetch_base_models(tmp_path, [{**spec, "sha256": "a" * 64}])
    assert not target.exists()
    target.write_bytes(b"stale")
    assert not train_worker.prefetch_base_models(tmp_path, [{**spec, "optional": True, "download_url": None}])
    assert not target.exists()


def test_short_model_range_cannot_persist_as_full_size_cache(tmp_path, monkeypatch):
    from io import BytesIO

    from app.gpu import train_worker

    response = BytesIO(b"abc")
    response.status = 206
    response.headers = {"Content-Range": "bytes 0-3/4"}
    monkeypatch.setattr(train_worker, "urlopen", lambda *args, **kwargs: response)
    target = tmp_path / "weights.safetensors"
    with pytest.raises(RuntimeError, match="incomplete model download range"):
        train_worker._download_range_parallel("https://example.test/1", target, 4)
    assert not target.exists()


def test_repair_drive_lora_signed_at_launch_and_required_by_worker(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from urllib.parse import parse_qs, urlsplit

    from app.gpu import train_worker
    from app.gpu.caption_service import resolve_signed_download_context
    from cryptography.fernet import Fernet

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(settings, "session_secret", "test-secret-for-fizgig-lifecycle-32b")
    monkeypatch.setattr(settings, "site_url", "https://studio.example.com")
    monkeypatch.setattr(settings, "lora_fizgig_public_url", "https://fizgig.example.com")
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_native_enabled", True)
    store = _make_store(tmp_path)
    repo = Repository(store)
    _seed_account(repo)
    ModelLibrary(repo, "owner").save_storage("acct_drive")
    lora = repo.create("model_library", "owner", {
        "filename": "repair.safetensors", "model_type": "loras", "state": "ready", "drive_file_id": "drv_repair", "size": 4,
    })
    now = [1750000000.0]
    provider = MockColabProvider()
    executor = MockGPUExecutor()
    start = Mock(wraps=executor.start_training)
    monkeypatch.setattr(executor, "start_training", start)
    scheduler = Scheduler(
        store, provider_factory=lambda *_: provider, executor_factory=lambda *_: executor,
        config=GpuConfig(enabled=True, real_enabled=False), clock=lambda: now[0],
    )
    FizgigSessionService(store, "owner", clock=lambda: now[0]).start_session(
        {"arch_list": [], "mounted_loras": [{"source_kind": "model_library", "id": lora["id"]}]},
        idempotency_key="repair-test",
    )
    for _ in range(12):
        scheduler.tick()
        if start.called:
            break
        now[0] += 2
    start.assert_called_once()
    _, job, _, payload = start.call_args.args
    assert "drive_token" not in start.call_args.kwargs["secrets"]
    assert job["train_allowed_file_ids"] == ["drv_repair"]
    imported, = payload["imported_loras"]
    url = imported["signed_drive_url"]
    query = parse_qs(urlsplit(url).query)
    assert resolve_signed_download_context(
        store, job["id"], "drv_repair", exp=int(query["exp"][0]), sig=query["sig"][0], now_epoch=now[0],
    ) == ("owner", "acct_drive")

    download = Mock(side_effect=lambda url, target: target.write_bytes(b"data"))
    monkeypatch.setattr(train_worker, "_download_stream_to_file", download)
    monkeypatch.setattr(train_worker, "signal", Mock())
    monkeypatch.setattr(train_worker, "ensure_fizgig_environment", Mock(return_value=(tmp_path, tmp_path / "venv")))
    monkeypatch.setattr(train_worker, "check_ssd_headroom", Mock())
    monkeypatch.setattr(train_worker.TrainWorkerRunner, "_emit_status", Mock())
    launch = Mock()
    monkeypatch.setattr(train_worker.TrainWorkerRunner, "_run_native_webui", launch)
    payload.update(fizgig_root=str(tmp_path), output_dir=str(tmp_path / "output"))
    runner = train_worker.TrainWorkerRunner(tmp_path, payload, {})
    assert runner.run() == 0
    dest = runner.output_dir / "imported" / "repair.safetensors"
    download.assert_called_once_with(url, dest)
    assert dest.read_bytes() == b"data"
    dest.unlink()
    imported.pop("signed_drive_url")
    assert train_worker.TrainWorkerRunner(tmp_path, payload, {}).run() == 1
    launch.assert_called_once()
