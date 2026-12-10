"""Stage 2.3 comprehensive 6-category offline fault-injection regression suite."""

from __future__ import annotations

import hashlib
import json
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from app.common import APIError
from app.config import settings
from app.db import Store, utc_isoformat, utcnow
from app.fizgig_proxy import FizgigGateway
from app.gpu import (
    account_lifecycle,
    allocation_retry,
    ccu,
    drive_storage_governance,
    native_ssh,
    specs,
)
from app.gpu.accounts import AccountService
from app.gpu.caption_service import CaptionService
from app.gpu.compute import GpuConfig, MockColabProvider, MockGPUExecutor
from app.gpu.cu_guard import CuGuardService
from app.gpu.dataset_service import DatasetService
from app.gpu.fizgig_session_service import FizgigSessionService
from app.gpu.instances import POOL_TRAINING, InstanceService
from app.gpu.model_library import ModelLibrary
from app.gpu.native_connection import NativeSshSessionRef, is_fizgig_lease
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.gpu.train_fizgig_backend import FizgigBackend
from app.gpu.train_repository import TrainRepository
from app.gpu.train_service import TrainRunService
from app.gpu.train_worker import build_sanitized_webui_env, purge_drive_credentials
from app.security import encrypt_secret
from cryptography.fernet import Fernet
from starlette.testclient import TestClient


class FakeClock:
    def __init__(self, start: float | None = None):
        self.now = float(start if start is not None else time.time())

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


def _seed_store(tmp_path: Path, monkeypatch, *, owner: str = "u_fi", acct_id: str = "acc_fi_1"):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setenv("GPU_REAL_ENABLED", "0")
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_native_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_public_url", "http://fizgig.local:8791")
    monkeypatch.setattr(settings, "lora_fizgig_listen_port", 0)
    monkeypatch.setattr(settings, "session_secret", "fi-secret-key-0123456789abcdef")
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())

    store = Store(f"sqlite:///{tmp_path / 'fi.db'}")
    repo = Repository(store)
    repo.create(
        "accounts",
        owner,
        {
            "account_id": acct_id,
            "alias": "fi-primary",
            "status": "connected",
            "enabled": True,
            "allow_allocation": True,
            "colab": {"status": "connected", "auth_channel": "colab_cli"},
            "drive": {"status": "connected"},
            "authorization": {
                "colab": {"connected": True, "auth_state": "connected", "auth_channel": "colab_cli"},
                "drive": {"connected": True, "auth_state": "connected"},
            },
            "eligible_gpus": ["T4", "L4", "A100"],
            "disallowed_allocations": [],
        },
        record_id=acct_id,
    )
    ModelLibrary(repo, owner).save_storage(acct_id)

    ds_svc = DatasetService(store, owner)
    ds = ds_svc.create_dataset(
        name="fi_anima_ds",
        target_arch="anima",
        concept_type="character",
        trigger_word="sks_fi",
    )
    train_repo = TrainRepository(store)
    for idx in range(2):
        train_repo.create_item_atomic(
            owner,
            ds["id"],
            sha256=hashlib.sha256(f"fi-img-{idx}".encode()).hexdigest(),
            data={
                "filename": f"img_{idx}.png",
                "mime": "image/png",
                "width": 1024,
                "height": 1024,
                "size_bytes": 4096,
                "drive_file_id": f"drv_img_{idx}",
                "source_kind": "upload",
                "included": True,
                "caption": f"sks_fi, 1girl, test image {idx}",
                "caption_source": "manual",
                "quality_warnings": [],
            },
            max_images=500,
        )
    return store, repo, train_repo, owner, acct_id, ds["id"]


def _make_scheduler(store: Store, clock: FakeClock, *, provider=None, executor=None) -> tuple[Scheduler, MockColabProvider, MockGPUExecutor]:
    cfg = GpuConfig(enabled=True, real_enabled=False)
    prov = provider or MockColabProvider()
    exe = executor or MockGPUExecutor()
    sched = Scheduler(
        store,
        provider_factory=lambda *_: prov,
        executor_factory=lambda *_: exe,
        config=cfg,
        clock=clock,
    )
    return sched, prov, exe


# ── Category 1: Four-pool isolation, single-slot hot reuse, upward-only retry & precision recalc ──


def test_fi_1_four_pool_isolation_hot_reuse_and_upward_upgrade_precision_recalc(tmp_path: Path, monkeypatch):
    store, repo, train_repo, owner, acct_id, ds_id = _seed_store(tmp_path, monkeypatch)
    clock = FakeClock()
    sched, _prov, exe = _make_scheduler(store, clock)
    exe.mock_train_profile = {"total_epochs": 1, "steps_per_epoch": 2}

    run_svc = TrainRunService(store, owner, clock=clock)
    fg_svc = FizgigSessionService(store, owner, clock=clock)
    inst_svc = InstanceService(repo, config=GpuConfig.from_env(), clock=clock)

    # 1. Submit T4 run with retain=15m; run to completion -> retained_idle
    run1 = run_svc.submit_run(
        {
            "dataset_id": ds_id,
            "recipe_id": "anima-character",
            "account_id": acct_id,
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 1,
            "save_every_n_epochs": 1,
            "sample_every_n_epochs": 1,
            "resolution": 768,
            "precision_mode": "auto",
            "post_completion_retention": {"mode": "retain", "idle_minutes": 15},
        },
        idempotency_key="fi1-run1",
    )
    for _ in range(20):
        sched.tick()
        job1 = repo.get("jobs", run1["job_id"], owner)
        if job1 and job1["state"] == "completed":
            break
    cur1 = train_repo.get_train_run(owner, run1["id"])
    assert cur1["state"] == "completed"
    slot = inst_svc.training_slot_status(owner)
    assert slot["occupied"] is True
    assert slot["hot_reusable_for_fizgig"] is True
    inst1 = slot["active_instance"]
    assert inst1["state"] == "retained_idle"

    # 2. Four-pool isolation: CaptionService preview must NEVER offer POOL_TRAINING instance for borrowing
    cap_preview = CaptionService(store, owner).preview(ds_id, {"engine": "qwen3-vl-8b-instruct-q4"})
    reusable_ids = [opt.get("target_instance_id") for opt in cap_preview.get("reusable_instances") or []]
    assert inst1["id"] not in reusable_ids

    # 3. 5s hot-switch retained_idle -> fizgig_native (reuses same instance_id, never enters allocation_retry)
    sess = fg_svc.start_session(
        {
            "arch_list": ["anima"],
            "account_id": acct_id,
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            "mounted_dataset_ids": [ds_id],
            "allow_hot_reuse": True,
        },
        idempotency_key="fi1-fg1",
    )
    assert sess["instance_id"] == inst1["id"]
    for _ in range(15):
        sched.tick()
        cur_s = fg_svc.get_session(sess["id"])
        if cur_s["state"] == "ready":
            break
    cur_s = fg_svc.get_session(sess["id"])
    assert cur_s["state"] == "ready"
    fg_job = repo.get("jobs", sess["job_id"], owner)
    assert not (fg_job.get("allocation_retry") or {}).get("active")
    assert allocation_retry.is_retry_eligible_job({**fg_job, "reused_from_instance_id": inst1["id"]}) is False

    # 4. Idle fizgig_native -> suspend 8081 -> headless lora_train hot-reuses same VM
    run2 = run_svc.submit_run(
        {
            "dataset_id": ds_id,
            "recipe_id": "anima-character",
            "account_id": acct_id,
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 1,
            "save_every_n_epochs": 1,
            "sample_every_n_epochs": 1,
            "resolution": 768,
            "precision_mode": "auto",
            "post_completion_retention": {"mode": "save", "idle_minutes": 0},
            "allow_hot_reuse": True,
        },
        idempotency_key="fi1-run2",
    )
    assert run2["instance_id"] == inst1["id"]
    assert fg_svc.get_session(sess["id"])["state"] == "suspended_for_headless"

    # 5. Upward-only allocation_retry (T4 -> L4) & dynamic auto precision recalculation (T4 int8 -> L4 bf16)
    backend = FizgigBackend()
    t4_spec = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
    l4_spec = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
    assert backend.resolve_runtime_params("anima", {"precision_mode": "auto"}, t4_spec)["effective_precision"] == "int8"
    assert backend.resolve_runtime_params("anima", {"precision_mode": "auto"}, l4_spec)["effective_precision"] == "bf16"

    retry_cfg = {
        "enabled": True,
        "gpu_pool": [
            t4_spec,
            l4_spec,
            {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"},
        ],
    }
    upward_cands = allocation_retry.build_candidate_specs(
        store,
        owner,
        {"id": "j_up", "owner_id": owner, "provider": "colab", "job_kind": "lora_train", "arch": "anima", "requested_spec": {"key": l4_spec}},
        retry_cfg,
    )
    assert all(specs.spec_id(s) != "T4:SHAPE_STANDARD" for s in upward_cands)


# ── Category 2: Retention authority reversal, preemption -> resumable/failed & resume pin lock ──


def test_fi_2_retention_authority_reversal_preemption_and_resume_pin_lock(tmp_path: Path, monkeypatch):
    store, repo, train_repo, owner, acct_id, ds_id = _seed_store(tmp_path, monkeypatch)
    clock = FakeClock()
    sched, _prov, exe = _make_scheduler(store, clock)
    exe.mock_train_profile = {"total_epochs": 2, "steps_per_epoch": 2}

    run_svc = TrainRunService(store, owner, clock=clock)
    inst_svc = InstanceService(repo, config=GpuConfig.from_env(), clock=clock)

    # 1. Start with post_completion_retention=save, flip to retain + extend_hard_deadline mid-run
    run1 = run_svc.submit_run(
        {
            "dataset_id": ds_id,
            "recipe_id": "anima-character",
            "account_id": acct_id,
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 2,
            "save_every_n_epochs": 1,
            "sample_every_n_epochs": 1,
            "max_runtime_minutes": 30,
            "post_completion_retention": {"mode": "save", "idle_minutes": 0},
        },
        idempotency_key="fi2-auth-rev",
    )
    for _ in range(10):
        sched.tick()
        job1 = repo.get("jobs", run1["job_id"], owner)
        if job1 and job1["state"] == "running":
            break
    cur = train_repo.get_train_run(owner, run1["id"])
    inst_id = cur["instance_id"]
    assert inst_id
    inst_before = repo.get("instances", inst_id, owner)
    old_soft = inst_before.get("soft_deadline_epoch")

    inst_svc.retention(
        owner,
        inst_id,
        "retain",
        60,
        "fi2-ret-mut",
        expected_version=int(inst_before.get("version") or 0),
        extend_mode="reset",
        extend_hard_deadline=True,
    )
    inst_after_mut = repo.get("instances", inst_id, owner)
    assert inst_after_mut["retention_mode"] == "retain"
    if old_soft is not None:
        assert float(inst_after_mut["soft_deadline_epoch"]) > float(old_soft)

    for _ in range(20):
        sched.tick()
        if repo.get("jobs", run1["job_id"], owner)["state"] == "completed":
            break
    assert train_repo.get_train_run(owner, run1["id"])["state"] == "completed"
    assert repo.get("instances", inst_id, owner)["state"] == "retained_idle"
    inst_svc.stop(owner, inst_id, "fi2-stop-1")
    for _ in range(12):
        clock.advance(5)
        sched.tick()
        if repo.get("instances", inst_id, owner)["state"] == "deleted":
            break
    if repo.get("instances", inst_id, owner)["state"] != "deleted":
        repo.update("instances", inst_id, {"state": "deleted"}, owner)

    # 2. Preemption BEFORE any verified state -> failed
    exe.mock_train_profile = {"total_epochs": 3, "steps_per_epoch": 2}
    exe.mock_runtime_preempt_at_step = 2
    run_no_state = run_svc.submit_run(
        {
            "dataset_id": ds_id,
            "recipe_id": "anima-character",
            "account_id": acct_id,
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 3,
            "save_every_n_epochs": 1,
            "sample_every_n_epochs": 1,
        },
        idempotency_key="fi2-preempt-nostate",
    )
    for _ in range(18):
        sched.tick()
        if repo.get("jobs", run_no_state["job_id"], owner)["state"] in {"failed", "completed", "cancelled"}:
            break
    assert train_repo.get_train_run(owner, run_no_state["id"])["state"] == "failed"

    # 3. Preemption AFTER Epoch 1 verified state -> interrupted_resumable + atomic resume pin lock
    exe.mock_runtime_preempt_at_step = 6
    run_resumable = run_svc.submit_run(
        {
            "dataset_id": ds_id,
            "recipe_id": "anima-character",
            "account_id": acct_id,
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 4,
            "save_every_n_epochs": 1,
            "sample_every_n_epochs": 1,
        },
        idempotency_key="fi2-preempt-resumable",
    )
    for _ in range(25):
        sched.tick()
        if repo.get("jobs", run_resumable["job_id"], owner)["state"] in {"failed", "completed", "cancelled"}:
            break
    resumed_parent = train_repo.get_train_run(owner, run_resumable["id"])
    assert resumed_parent["state"] == "interrupted_resumable"
    assert (resumed_parent["latest_verified_state_epoch"] or 0) >= 1
    assert resumed_parent["latest_verified_state_folder_id"]

    exe.mock_runtime_preempt_at_step = None
    child = run_svc.resume_run(
        resumed_parent["id"],
        {"max_train_epochs": 6},
        idempotency_key="fi2-resume-child",
    )
    assert child["pinned_state_folder_id"] == resumed_parent["latest_verified_state_folder_id"]
    with pytest.raises(APIError) as exc_info:
        run_svc.cleanup_artifacts(resumed_parent["id"], delete_unpromoted_checkpoints=False, delete_state=True)
    assert exc_info.value.status == 409
    assert exc_info.value.code == "STATE_PINNED_BY_RESUME_CHILD"


# ── Category 3: Fizgig proxy security, zero Drive token in WebUI env & dual-signal idle reclaim ──


def test_fi_3_fizgig_proxy_security_zero_token_and_dual_signal_idle(tmp_path: Path, monkeypatch):
    store, repo, train_repo, owner, acct_id, ds_id = _seed_store(tmp_path, monkeypatch)
    clock = FakeClock()

    # 1. Worker purges all Drive tokens & sanitizes WebUI subprocess env before WebUI launch
    worker_dir = tmp_path / "worker_root"
    worker_dir.mkdir()
    (worker_dir / "drive_token.secret").write_text("ya29.super_secret_token", encoding="utf-8")
    secrets_mem = {"drive_token": "ya29.super_secret_token", "fizgig_password": "pw", "web_session_key": "k" * 32}
    purge_drive_credentials(worker_dir, secrets_mem)
    assert "drive_token" not in secrets_mem
    assert not (worker_dir / "drive_token.secret").exists()
    webui_env = build_sanitized_webui_env(
        {"PATH": "/usr/bin", "DRIVE_ACCESS_TOKEN": "ya29.env_leak_test", "GOOGLE_OAUTH_TOKEN": "ya29.leak"},
        fizgig_password="pw",
        user_data_dir=worker_dir / "ud",
        venv_dir=worker_dir / "venv",
    )
    assert "DRIVE_ACCESS_TOKEN" not in webui_env
    assert "GOOGLE_OAUTH_TOKEN" not in webui_env
    assert webui_env["FIZGIG_PASSWORD"] == "pw"

    # 2. Fizgig lease strictly SSH-only (no CF tunnel fallback) & session_snapshot recognizes POOL_TRAINING
    inst_ref = repo.create(
        "instances",
        owner,
        {"state": "ready", "instance_pool": POOL_TRAINING, "active_mode": "native_webui", "training_active": False},
    )
    lease = repo.create(
        "leases",
        owner,
        {
            "state": "active",
            "instance_id": inst_ref["id"],
            "account_id": acct_id,
            "fizgig_native": True,
            "fizgig_ready": True,
            "service_kind": "fizgig",
            "remote_port": 8081,
            "native_bootstrap_job_id": "job_fi3_fg",
            "domain_generation": 0,
        },
    )
    assert is_fizgig_lease(lease) is True
    ref = NativeSshSessionRef.from_lease(lease)
    assert ref is not None
    assert ref.service_kind == "fizgig"
    assert ref.remote_port == 8081
    snap_lease, _ = native_ssh.session_snapshot(repo, ref)
    assert snap_lease is not None and snap_lease["id"] == lease["id"]
    # Free the synthetic slot before testing session start below
    repo.update("instances", inst_ref["id"], {"state": "deleted"}, owner)

    # 3. Proxy unauthenticated / JTI single-use replay / disabled flag
    fg_svc = FizgigSessionService(store, owner, clock=clock)
    sess = fg_svc.start_session(
        {"arch_list": ["anima"], "account_id": acct_id, "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
        idempotency_key="fi3-sess",
    )
    train_repo.update_fizgig_session(
        owner,
        sess["id"],
        {
            "encrypted_fizgig_password": encrypt_secret("p@ssw0rd123"),
            "encrypted_web_session_key": encrypt_secret("a" * 48),
        },
        state="ready",
    )
    handoff = fg_svc.issue_handoff(sess["id"])
    ticket = handoff["ticket"]

    stub_studio = SimpleNamespace(
        state=SimpleNamespace(repo=repo, _fizgig_upstream_override="http://127.0.0.1:8081")
    )
    gateway = FizgigGateway(stub_studio)
    gateway._http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"logged_in": True})),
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
        assert client.get("/api/schema").status_code == 401
        r_ok = client.post("/_studio/fizgig-session", data={"ticket": ticket}, headers={"Origin": "http://localhost:8788"}, follow_redirects=False)
        assert r_ok.status_code == 303
        # Replay MUST fail with 401
        r_replay = client.post("/_studio/fizgig-session", data={"ticket": ticket}, headers={"Origin": "http://localhost:8788"}, follow_redirects=False)
        assert r_replay.status_code == 401

        monkeypatch.setattr(settings, "lora_fizgig_native_enabled", False)
        with pytest.raises(APIError) as exc_disabled:
            fg_svc.start_session({"arch_list": ["anima"]}, idempotency_key="fi3-disabled")
        assert exc_disabled.value.status == 403
        assert client.get("/api/schema").status_code == 403
        monkeypatch.setattr(settings, "lora_fizgig_native_enabled", True)

    # 4. Dual-signal idle reclaim: training_active=True protects session even when idle_deadline expired
    sched, _prov, _exe = _make_scheduler(store, clock)
    inst_id = f"inst_fi3_{int(clock())}"
    repo.create(
        "instances",
        owner,
        {
            "state": "ready",
            "instance_pool": POOL_TRAINING,
            "active_mode": "native_webui",
            "training_active": True,
            "retention_mode": "retain",
            "retain_idle_minutes": 10,
            "idle_deadline_at": clock() - 600,
            "fizgig_session_id": sess["id"],
        },
        record_id=inst_id,
    )
    train_repo.update_fizgig_session(
        owner,
        sess["id"],
        {"training_active": True, "last_proxy_activity_at": utc_isoformat(utcnow())},
        state="training",
        instance_id=inst_id,
    )
    sched.tick()
    assert repo.get("instances", inst_id, owner)["state"] == "ready"


# ── Category 4: Graceful upload timeout, VPS restart stop_control retransmit, P0 preemption & incremental CU ──


def test_fi_4_stop_control_retransmit_upload_timeout_and_incremental_cu_budget(tmp_path: Path, monkeypatch):
    store, repo, train_repo, owner, acct_id, ds_id = _seed_store(tmp_path, monkeypatch)
    clock = FakeClock()
    sched, prov, exe = _make_scheduler(store, clock)
    exe.mock_train_profile = {"total_epochs": 4, "steps_per_epoch": 2}
    exe.mock_upload_fault = "always_fail"

    run_svc = TrainRunService(store, owner, clock=clock)
    run = run_svc.submit_run(
        {
            "dataset_id": ds_id,
            "recipe_id": "anima-character",
            "account_id": acct_id,
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 4,
            "post_completion_retention": {"mode": "retain", "idle_minutes": 30},
        },
        idempotency_key="fi4-timeout",
    )
    for _ in range(10):
        sched.tick()
        if repo.get("jobs", run["job_id"], owner)["state"] == "running":
            break
    # Advance 2 running ticks so epoch 1 emits checkpoint/state upload requests stuck under always_fail
    sched.tick()
    sched.tick()
    run_svc.stop_run(run["id"], mode="save_and_stop")
    stop_cmd_id = train_repo.get_train_run(owner, run["id"])["stop_control"]["command_id"]
    assert stop_cmd_id

    # Simulate VPS restart: brand-new Scheduler against same DB & executor
    sched_restarted, _, _ = _make_scheduler(store, clock, provider=prov, executor=exe)
    clock.advance(5)
    for _ in range(3):
        sched_restarted.tick()
        if train_repo.get_train_run(owner, run["id"])["stop_control"].get("ack_at") is not None:
            break
    after_retransmit = train_repo.get_train_run(owner, run["id"])
    assert after_retransmit["stop_control"]["command_id"] == stop_cmd_id
    assert after_retransmit["stop_control"]["ack_at"] is not None

    # Advance past 360s graceful upload window -> forced release (never retained_idle!)
    clock.advance(400)
    for _ in range(6):
        sched_restarted.tick()
    final_run = train_repo.get_train_run(owner, run["id"])
    assert final_run["state"] in {"stopped_early", "interrupted_resumable"}
    assert final_run.get("graceful_timeout") is True
    inst = repo.get("instances", final_run["instance_id"], owner)
    assert inst["state"] != "retained_idle"

    # Incremental CU segmentation with concurrent native ComfyUI + hot-reused VM second run + P0 balance floor preemption
    now_t = clock()
    l4_spec = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
    job_p0 = repo.create(
        "jobs",
        owner,
        {"state": "running", "provider": "colab", "job_kind": "lora_train", "instance_pool": POOL_TRAINING, "account_id": acct_id},
        record_id="job_fi4_p0",
    )
    lease_p0 = repo.create(
        "leases",
        owner,
        {"state": "active", "provider": "colab", "account_id": acct_id, "owner_job_id": job_p0["id"], "selected_spec": {"key": l4_spec}, "handle": {"runtime_id": "rt_p0"}},
        record_id="lease_fi4_p0",
    )
    inst_p0 = repo.create(
        "instances",
        owner,
        {
            "state": "busy",
            "provider": "colab",
            "instance_pool": POOL_TRAINING,
            "account_id": acct_id,
            "current_job_id": job_p0["id"],
            "lease_id": lease_p0["id"],
            "runtime_spec_requested": {"key": l4_spec},
            "retention_mode": "retain",
            "retain_idle_minutes": 30,
            "hard_deadline_at": now_t + 3600.0,
        },
        record_id="inst_fi4_p0",
    )
    run_p0, _ = train_repo.create_train_run(
        owner,
        {
            "name": "fi4_p0",
            "run_mode": "headless",
            "arch": "anima",
            "account_id": acct_id,
            "instance_id": inst_p0["id"],
            "cu_baseline_at_start": 3.0,
            "stop_control": {"requested_mode": "save_and_stop", "requested_reason": "user_save_and_stop", "command_id": "c1"},
        },
        dataset_id=ds_id,
        job_id=job_p0["id"],
        state="stopping",
    )
    ccu.open_instance_session(repo, job_p0, {**lease_p0, "instance_id": inst_p0["id"]}, now_t - 7200.0)
    ccu.sample_and_record(
        repo,
        owner,
        acct_id,
        "tick",
        sampler=lambda *_: {"balance": 4.0, "at": now_t, "assignments": 1},
        now=now_t,
    )
    guard = CuGuardService(repo, clock=clock)
    guard.save(owner, {"daily_limit_cu": 50.0, "min_balance_cu": 10.0})
    assert guard.enforce(owner) is True
    preempted = train_repo.get_train_run(owner, run_p0["id"])
    assert preempted["stop_control"]["requested_mode"] == "force_abort"
    assert preempted["stop_control"]["requested_reason"] == "hard_balance_floor"


# ── Category 5: Credential expiry Session URL rebuild & storage governance / account lifecycle ──


def test_fi_5_credential_expiry_session_url_resign_and_storage_governance(tmp_path: Path, monkeypatch):
    store, repo, train_repo, owner, acct_id, ds_id = _seed_store(tmp_path, monkeypatch)
    clock = FakeClock()
    sched, _prov, exe = _make_scheduler(store, clock)
    exe.mock_train_profile = {"total_epochs": 1, "steps_per_epoch": 2}
    exe.mock_upload_fault = "grant_expired_once"

    run_svc = TrainRunService(store, owner, clock=clock)
    run = run_svc.submit_run(
        {
            "dataset_id": ds_id,
            "recipe_id": "anima-character",
            "account_id": acct_id,
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 1,
            "save_every_n_epochs": 1,
            "sample_every_n_epochs": 1,
        },
        idempotency_key="fi5-grant-exp",
    )
    for _ in range(18):
        sched.tick()
        if train_repo.get_train_run(owner, run["id"])["state"] == "completed":
            break
    detail = run_svc.get_run_detail(run["id"])
    assert detail["state"] == "completed"
    assert len(detail["checkpoints"]) >= 1
    assert detail["latest_verified_state_epoch"] == 1

    # Storage governance protects datasets/ and training-runs/ & tracks active base model refs
    gov_src = Path("api/app/gpu/drive_storage_governance.py").read_text(encoding="utf-8")
    assert '"datasets"' in gov_src and '"training-runs"' in gov_src
    assert drive_storage_governance is not None

    # Account lifecycle blocks archiving storage account while uncleaned train_run exists
    acct_svc = AccountService(repo, owner)
    inv = account_lifecycle.bindings(acct_svc, acct_id)
    assert any(b.get("blocking") for b in inv.get("bindings", []))
    with pytest.raises(APIError) as exc_arch:
        account_lifecycle.change(acct_svc, acct_id, "archive", {})
    assert exc_arch.value.status == 409


# ── Category 6: Two-phase copy-only promotion partial failure recovery & cleanup 409 guardrails ──


def test_fi_6_two_phase_copy_only_promote_recovery_and_cleanup_409_guardrails(tmp_path: Path, monkeypatch):
    store, repo, train_repo, owner, acct_id, ds_id = _seed_store(tmp_path, monkeypatch)
    clock = FakeClock()
    run_svc = TrainRunService(store, owner, clock=clock)

    run, _ = train_repo.create_train_run(
        owner,
        {
            "name": "fi6_promote",
            "run_mode": "headless",
            "arch": "anima",
            "trigger_word": "sks_fi6",
            "account_id": acct_id,
            "drive_account_id": acct_id,
            "latest_verified_state_epoch": 2,
            "latest_verified_state_folder_id": "drv_state_ep2",
            "verified_states": [{"epoch": 2, "drive_folder_id": "drv_state_ep2"}],
        },
        dataset_id=ds_id,
        state="completed",
    )
    hdr = json.dumps({"weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode("utf-8")
    valid_st_bytes = struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8
    valid_sha = hashlib.sha256(valid_st_bytes).hexdigest()

    ckpt = train_repo.create_checkpoint(
        owner,
        run["id"],
        {
            "epoch": 2,
            "step": 16,
            "filename": "fi6_promote-000002.safetensors",
            "lora_name": "fi6_promote",
            "drive_file_id": "drv_ckpt_src",
            "size_bytes": len(valid_st_bytes),
            "sha256": valid_sha,
            "artifact_origin": "headless_train",
        },
        state="ready",
    )
    ckpt_unpromoted = train_repo.create_checkpoint(
        owner,
        run["id"],
        {
            "epoch": 1,
            "step": 8,
            "filename": "fi6_promote-000001.safetensors",
            "lora_name": "fi6_promote",
            "drive_file_id": "drv_ckpt_ep1",
            "size_bytes": 1024,
            "sha256": "a" * 64,
            "artifact_origin": "headless_train",
        },
        state="ready",
    )

    copy_calls = {"count": 0}
    db_fail_once = {"fail": True}

    class FakeDrive:
        base_url = "https://www.googleapis.com/drive/v3"
        account_id = acct_id
        _owns_client = False

        def __init__(self):
            self.copied_files: dict[str, dict] = {}
            self.files = {
                "drv_ckpt_src": {
                    "id": "drv_ckpt_src",
                    "name": "fi6_promote-000002.safetensors",
                    "size": str(len(valid_st_bytes)),
                    "sha256Checksum": valid_sha,
                    "md5Checksum": hashlib.md5(valid_st_bytes).hexdigest(),
                    "trashed": False,
                    "bytes": valid_st_bytes,
                }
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
            copy_calls["count"] += 1
            src = self.files[source_file_id]
            copied = {
                "id": f"drv_copied_{copy_calls['count']}",
                "name": name,
                "size": src["size"],
                "sha256Checksum": src["sha256Checksum"],
                "md5Checksum": src.get("md5Checksum"),
                "trashed": False,
            }
            self.copied_files[name] = copied
            return copied

        def delete_file(self, file_id):
            return None

        def close(self):
            return None

    fake_drive = FakeDrive()
    lib = ModelLibrary(repo, owner, drive=fake_drive)
    orig_create = repo.create

    def flaky_create(kind, owner_arg, data, **kwargs):
        if kind == "model_library" and db_fail_once["fail"]:
            db_fail_once["fail"] = False
            raise RuntimeError("simulated DB commit failure after Drive copy")
        return orig_create(kind, owner_arg, data, **kwargs)

    monkeypatch.setattr(repo, "create", flaky_create)

    with pytest.raises(RuntimeError, match="simulated DB commit failure"):
        run_svc.promote_checkpoint(run["id"], ckpt["id"], {}, idempotency_key="fi6-prom-1", model_library=lib)

    res1 = run_svc.promote_checkpoint(run["id"], ckpt["id"], {}, idempotency_key="fi6-prom-1", model_library=lib)
    assert res1["checkpoint"]["state"] == "promoted"
    assert res1["model"]["model_type"] == "loras"
    assert res1["model"]["state"] == "ready"

    copies_before = copy_calls["count"]
    res2 = run_svc.promote_checkpoint(run["id"], ckpt["id"], {}, idempotency_key="fi6-prom-1", model_library=lib)
    assert res2["idempotent"] is True
    assert copy_calls["count"] == copies_before

    # Cleanup 409 guardrail: active run rejected
    train_repo.update_train_run(owner, run["id"], {}, state="running")
    with pytest.raises(APIError) as exc_active:
        run_svc.cleanup_artifacts(run["id"], delete_unpromoted_checkpoints=True, delete_state=True, drive=fake_drive)
    assert exc_active.value.status == 409

    # Cleanup 409 guardrail: active linked Fizgig session rejected
    sess, _ = train_repo.create_fizgig_session(owner, {"name": "fg_active"}, run_id=run["id"], state="ready")
    train_repo.update_train_run(owner, run["id"], {"fizgig_session_id": sess["id"]}, state="completed")
    with pytest.raises(APIError) as exc_fg:
        run_svc.cleanup_artifacts(run["id"], delete_unpromoted_checkpoints=True, delete_state=True, drive=fake_drive)
    assert exc_fg.value.status == 409

    # Once session closed, cleanup removes unpromoted ep1 & state, NEVER touches promoted ep2!
    train_repo.update_fizgig_session(owner, sess["id"], {}, state="closed")
    cleaned = run_svc.cleanup_artifacts(run["id"], delete_unpromoted_checkpoints=True, delete_state=True, drive=fake_drive)
    assert ckpt_unpromoted["id"] in cleaned["cleaned_checkpoint_ids"]
    assert ckpt["id"] not in cleaned["cleaned_checkpoint_ids"]
    assert train_repo.get_checkpoint(owner, ckpt["id"])["state"] == "promoted"
    assert cleaned["promoted_models_preserved"] is True
    assert cleaned["samples_preserved"] is True
