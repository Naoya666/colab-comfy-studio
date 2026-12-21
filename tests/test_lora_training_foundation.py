"""Stage 2.1 (P2-A) foundation tests for LoRA Training Studio.

Covers:
1. Alembic 0018_lora_training_runs upgrade/downgrade, partial unique indexes & TrainRepository.
2. account_lifecycle, model_library storage lock, drive_storage_governance base-model refs,
   and dataset item soft-delete protection.
3. POOL_TRAINING single active slot (including allocation-retry queue), four-pool isolation,
   active_mode process mutex & Scheme C hot reuse, authoritative instance.data completion path,
   InstanceService.retention() + extend_hard_deadline sync, and runtime_missing convergence.
4. allocation_retry POOL_TRAINING Plan B: upward-only GPU upgrades + arch VRAM threshold,
   explicit vs auto account rotation, fizgig_native SSH-only account filtering, and
   actual_spec/account_id writeback.
5. ccu.py workload incremental CU segmentation (cu_baseline_at_start), cu_guard soft/hard fuses,
   L0 TFE keepalive (active & retained_idle), and Telegram P1 notifications.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config as AlembicConfig
from app import telegram_notify
from app.common import APIError
from app.config import settings as app_settings
from app.db import Store
from app.gpu import (
    account_lifecycle,
    allocation_retry,
    ccu,
    drive_storage_governance,
    native_connection,
    native_keepalive,
    specs,
)
from app.gpu.accounts import AccountService
from app.gpu.cu_guard import CuGuardService
from app.gpu.dataset_service import DatasetService
from app.gpu.instances import (
    POOL_NATIVE,
    POOL_REVERSE,
    POOL_TRAINING,
    InstanceConflict,
    InstanceService,
    job_pool,
)
from app.gpu.model_library import ModelError, ModelLibrary
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.gpu.train_repository import (
    TrainRepository,
    downsample_loss_history,
    sanitize_tail_log_lines,
)
from cryptography.fernet import Fernet
from sqlalchemy.exc import IntegrityError

T4_STD = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
T4_HM = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"}
L4_STD = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
A100_STD = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
H100_STD = {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"}


def _make_store_and_repos(tmp_path: Path, name: str = "train_21.db"):
    store = Store(f"sqlite:///{tmp_path / name}")
    repo = Repository(store)
    train_repo = TrainRepository(store)
    return store, repo, train_repo


def _seed_account(
    repo: Repository,
    owner: str,
    account_id: str,
    *,
    alias: str | None = None,
    provider: str = "colab",
    connected: bool = True,
    cli_tunnel: bool = True,
    drive_connected: bool = True,
    balance: float | None = 100.0,
    now: float = 10_000.0,
    extra_account: dict | None = None,
):
    data = {
        "account_id": account_id,
        "alias": alias or account_id,
        "provider": provider,
        "connected": connected,
        "enabled": True,
        "allow_allocation": True,
        "archived": False,
        "colab_auth_state": "healthy" if connected else "not_connected",
        "drive_auth_state": "healthy" if drive_connected else "not_connected",
        **(extra_account or {}),
    }
    repo.create("accounts", owner, data, record_id=account_id)
    if connected:
        cred_data = {
            "account_id": account_id,
            "purpose": "colab",
            "provider": "google",
            "auth_state": "healthy",
            "revoked": False,
            "encrypted_refresh_token": "enc-refresh",
            "encrypted_access_token": "enc-access",
            "expires_at": now + 3600.0,
        }
        if cli_tunnel:
            cred_data["client_id"] = "764086051850-test-cli.apps.googleusercontent.com"
        else:
            cred_data["client_id"] = "999999999-non-cli.apps.googleusercontent.com"
        repo.create("credentials", owner, cred_data, record_id=f"cred-colab-{account_id}")
    if drive_connected:
        repo.create(
            "credentials",
            owner,
            {
                "account_id": account_id,
                "purpose": "drive",
                "provider": "google",
                "auth_state": "healthy",
                "revoked": False,
                "encrypted_refresh_token": "enc-drive-refresh",
                "encrypted_access_token": "enc-drive-access",
                "expires_at": now + 3600.0,
            },
            record_id=f"cred-drive-{account_id}",
        )
    if balance is not None:
        with ccu.transaction(repo, owner) as session:
            ccu.setting(
                session,
                ccu._snapshot_key(owner, account_id),
                {"balance": balance, "sampled_at": now, "last_balance_changed_at": now, "error": None},
                owner,
            )


def _enable_telegram(store: Store, owner: str = "owner"):
    telegram_notify.save_config(
        store,
        owner,
        {
            "enabled": True,
            "bot_token": "123456789:AABBCCDDEEFFGGHHIIJJKKLLMMNNOOPP",
            "chat_id": "987654321",
            "events": {},
        },
    )


# ---------------------------------------------------------------------------
# 1. Alembic 0018 migration + TrainRepository Stage 2 schema & bounds
# ---------------------------------------------------------------------------


def test_alembic_0018_lora_training_runs_upgrade_and_downgrade(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "alembic_0018.db"
    db_url = f"sqlite:///{db_path}"
    monkeypatch.setattr(app_settings, "database_url", db_url)
    cfg = AlembicConfig(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "0018_lora_training_runs")
    engine = sa.create_engine(db_url)
    try:
        # Downgrade to 0017 first so we also prove 0017 -> 0018 upgrade creates all 3 tables from scratch
        command.downgrade(cfg, "0017_lora_datasets")
        tables_before = set(sa.inspect(engine).get_table_names())
        assert "train_datasets" in tables_before
        assert "train_runs" not in tables_before
        assert "train_checkpoints" not in tables_before
        assert "fizgig_sessions" not in tables_before

        command.upgrade(cfg, "0018_lora_training_runs")
        insp = sa.inspect(engine)
        tables_after = set(insp.get_table_names())
        assert {"train_runs", "train_checkpoints", "fizgig_sessions"} <= tables_after

        run_cols = {c["name"]: c for c in insp.get_columns("train_runs")}
        assert run_cols["dataset_id"]["nullable"] is True
        assert {"job_id", "parent_run_id", "idempotency_key"} <= set(run_cols)

        ckpt_cols = {c["name"]: c for c in insp.get_columns("train_checkpoints")}
        assert ckpt_cols["step"]["nullable"] is True

        sess_cols = {c["name"]: c for c in insp.get_columns("fizgig_sessions")}
        assert {"run_id", "job_id", "instance_id", "lease_id", "idempotency_key"} <= set(sess_cols)

        # Partial unique indexes allow multiple NULL idempotency_keys and reject non-null duplicates
        with engine.begin() as conn:
            conn.execute(sa.text("INSERT INTO train_runs (id, owner_id, state, version, idempotency_key) VALUES ('r1', 'u1', 'queued', 0, NULL)"))
            conn.execute(sa.text("INSERT INTO train_runs (id, owner_id, state, version, idempotency_key) VALUES ('r2', 'u1', 'queued', 0, NULL)"))
            conn.execute(sa.text("INSERT INTO train_runs (id, owner_id, state, version, idempotency_key) VALUES ('r3', 'u1', 'queued', 0, 'idem-1')"))
            with pytest.raises(IntegrityError):
                conn.execute(sa.text("INSERT INTO train_runs (id, owner_id, state, version, idempotency_key) VALUES ('r4', 'u1', 'queued', 0, 'idem-1')"))

        with engine.begin() as conn:
            conn.execute(sa.text("INSERT INTO fizgig_sessions (id, owner_id, state, version, idempotency_key) VALUES ('s1', 'u1', 'starting', 0, 'sess-key')"))
            with pytest.raises(IntegrityError):
                conn.execute(sa.text("INSERT INTO fizgig_sessions (id, owner_id, state, version, idempotency_key) VALUES ('s2', 'u1', 'starting', 0, 'sess-key')"))

        # Downgrade cleanly back to 0017 without touching 0017 tables
        command.downgrade(cfg, "0017_lora_datasets")
        tables_down = set(sa.inspect(engine).get_table_names())
        assert "train_datasets" in tables_down
        assert not ({"train_runs", "train_checkpoints", "fizgig_sessions"} & tables_down)
    finally:
        engine.dispose()


def test_train_repository_runs_checkpoints_sessions_and_bounds(tmp_path: Path):
    _, _, train_repo = _make_store_and_repos(tmp_path)

    # Loss downsampling (<=1000) & tail_log redaction + capping (<=200 lines)
    loss_pts = [{"step": i, "loss": round(1.0 / (i + 1), 4)} for i in range(1500)]
    raw_logs = [f"step {i} https://drive.test/upload?access_token=SECRET_{i} Bearer TOK_{i}" for i in range(260)]
    assert len(downsample_loss_history(loss_pts)) == 1000
    sanitized = sanitize_tail_log_lines(raw_logs)
    assert len(sanitized) == 200
    assert all("SECRET_" not in line and "TOK_" not in line for line in sanitized)

    run, created = train_repo.create_train_run(
        "owner",
        {
            "name": "anima-run-1",
            "arch": "anima",
            "drive_account_id": "acct-drive",
            "cu_baseline_at_start": 1.25,
            "pinned_state_folder_id": "drv-state-e4",
            "loss_history": loss_pts,
            "tail_log": raw_logs,
        },
        dataset_id="tds_1",
        job_id="job_1",
        idempotency_key="run-idem-1",
    )
    assert created is True
    assert run["drive_account_id"] == "acct-drive"
    assert run["cu_baseline_at_start"] == 1.25
    assert run["pinned_state_folder_id"] == "drv-state-e4"
    assert len(run["loss_history"]) == 1000
    assert len(run["tail_log"]) == 200

    # Idempotent retry returns same record
    run_dup, created_dup = train_repo.create_train_run(
        "owner",
        {"name": "other"},
        idempotency_key="run-idem-1",
    )
    assert created_dup is False
    assert run_dup["id"] == run["id"]

    # Pinned state folder lock
    assert train_repo.list_pinned_state_folder_ids("owner") == {"drv-state-e4"}

    # stop_control priority: save_and_stop -> force_abort allowed; force_abort -> save_and_stop ignored
    r_soft = train_repo.set_stop_control_atomic(
        "owner", run["id"], mode="save_and_stop", reason="user_save_and_stop", now=1000.0, grace_deadline_epoch=1360.0
    )
    assert r_soft["state"] == "stopping"
    assert r_soft["stop_control"]["requested_mode"] == "save_and_stop"
    assert r_soft["stop_control"]["grace_deadline_epoch"] == 1360.0

    r_hard = train_repo.set_stop_control_atomic(
        "owner", run["id"], mode="force_abort", reason="hard_balance_floor", now=1050.0
    )
    assert r_hard["stop_control"]["requested_mode"] == "force_abort"

    r_downgrade = train_repo.set_stop_control_atomic(
        "owner", run["id"], mode="save_and_stop", reason="soft_daily_limit", now=1060.0
    )
    assert r_downgrade["stop_control"]["requested_mode"] == "force_abort"

    # Nullable step checkpoint (Repair Studio export)
    ckpt = train_repo.create_checkpoint(
        "owner",
        run["id"],
        {"artifact_origin": "repair_studio", "filename": "repaired.safetensors"},
        step=None,
        state="ready",
    )
    assert ckpt["step"] is None
    assert ckpt["state"] == "ready"

    # Fizgig session idempotency
    sess, screated = train_repo.create_fizgig_session(
        "owner",
        {"drive_account_id": "acct-drive", "account_id": "acct-gpu", "cu_baseline_at_start": 0.5},
        run_id=run["id"],
        job_id="job_fzs_1",
        instance_id="inst_1",
        idempotency_key="fzs-idem-1",
    )
    assert screated is True
    sess_dup, screated_dup = train_repo.create_fizgig_session(
        "owner",
        {"drive_account_id": "acct-drive"},
        idempotency_key="fzs-idem-1",
    )
    assert screated_dup is False
    assert sess_dup["id"] == sess["id"]


# ---------------------------------------------------------------------------
# 2. account_lifecycle, model_library storage lock, drive_storage_governance & soft-delete
# ---------------------------------------------------------------------------


def test_account_lifecycle_and_model_library_protect_train_runs_and_fizgig_sessions(tmp_path: Path):
    store, repo, train_repo = _make_store_and_repos(tmp_path)
    _seed_account(repo, "owner", "acct-storage", alias="StorageDrive")
    _seed_account(repo, "owner", "acct-compute", alias="ComputeGPU")
    lib = ModelLibrary(repo, "owner")
    lib.save_storage("acct-storage")
    acct_svc = AccountService(repo, "owner")

    # 1) Uncleaned completed train_run on default storage blocks archive and storage switch
    run, _ = train_repo.create_train_run(
        "owner",
        {
            "name": "style-v1",
            "account_id": "acct-compute",
            "drive_account_id": "acct-storage",
            "drive_run_folder_id": "drv-run-1",
        },
        state="completed",
    )
    inv = account_lifecycle.bindings(acct_svc, "acct-storage")
    ml_bind = next(b for b in inv["bindings"] if b["kind"] == "model_library_storage")
    assert ml_bind["blocking"] is True
    assert ml_bind["train_run_count"] == 1
    with pytest.raises(APIError) as exc_info:
        account_lifecycle.change(acct_svc, "acct-storage", "archive", {})
    assert exc_info.value.code == "MODEL_LIBRARY_STORAGE_IN_USE"
    with pytest.raises(ModelError, match="未清理的炼丹记录"):
        lib.save_storage("acct-compute")

    # Mark artifacts cleaned -> unblocks storage
    train_repo.update_train_run("owner", run["id"], {"artifacts_cleaned": True})
    inv_clean = account_lifecycle.bindings(acct_svc, "acct-storage")
    ml_bind_clean = next(b for b in inv_clean["bindings"] if b["kind"] == "model_library_storage")
    assert ml_bind_clean["blocking"] is False
    assert ml_bind_clean["train_run_count"] == 0

    # 2) Active fizgig_session blocks BOTH its drive_account_id (storage) and account_id (compute)
    sess, _ = train_repo.create_fizgig_session(
        "owner",
        {"account_id": "acct-compute", "drive_account_id": "acct-storage"},
        state="ready",
    )
    with pytest.raises(APIError) as exc_storage:
        account_lifecycle.change(acct_svc, "acct-storage", "archive", {})
    assert exc_storage.value.code == "MODEL_LIBRARY_STORAGE_IN_USE"
    with pytest.raises(APIError) as exc_compute:
        account_lifecycle.change(acct_svc, "acct-compute", "archive", {})
    assert exc_compute.value.code == "ACCOUNT_HAS_ACTIVE_RESOURCES"
    with pytest.raises(ModelError, match="原生 Fizgig 会话"):
        lib.save_storage("acct-compute")

    # Close session -> both unblocked
    train_repo.update_fizgig_session("owner", sess["id"], {}, state="closed")
    assert account_lifecycle.bindings(acct_svc, "acct-storage")["bindings"][0]["blocking"] is False
    lib.save_storage("acct-compute")


def test_drive_storage_governance_and_dataset_soft_delete_protection(tmp_path: Path):
    store, repo, train_repo = _make_store_and_repos(tmp_path)
    models = [
        {"id": "ml_dit", "state": "ready", "model_type": "diffusion_models", "filename": "anima-base.safetensors", "relative_path": "diffusion_models/anima-base.safetensors", "sha256": "a" * 64},
        {"id": "ml_vae", "state": "ready", "model_type": "vae", "filename": "qwen_vae.safetensors", "relative_path": "vae/qwen_vae.safetensors", "sha256": "b" * 64},
        {"id": "ml_lora", "state": "ready", "model_type": "loras", "filename": "my_lora.safetensors", "relative_path": "loras/my_lora.safetensors", "sha256": "c" * 64},
        {"id": "ml_unused", "state": "ready", "model_type": "loras", "filename": "unused.safetensors", "relative_path": "loras/unused.safetensors", "sha256": "d" * 64},
    ]

    # Resumable train_run references ml_dit; active fizgig_session mounts ml_vae & ml_lora
    train_repo.create_train_run(
        "owner",
        {
            "name": "anima-resumable",
            "base_models": {"dit": {"model_id": "ml_dit", "filename": "anima-base.safetensors"}},
            "manifest": {"referenced_item_ids": ["tdi_keep"]},
            "latest_verified_state_folder_id": "drv-state-e4",
            "latest_verified_state_epoch": 4,
        },
        dataset_id="tds_ds1",
        state="interrupted_resumable",
    )
    train_repo.create_fizgig_session(
        "owner",
        {
            "mounted_base_models": {"anima": {"vae": "ml_vae"}},
            "mounted_loras": [{"source_kind": "model_library", "id": "ml_lora", "filename": "my_lora.safetensors"}],
        },
        state="ready",
    )
    # Completed (non-resumable) run referencing ml_unused should NOT protect ml_unused
    train_repo.create_train_run(
        "owner",
        {"name": "old-done", "base_models": {"dit": {"model_id": "ml_unused"}}},
        state="completed",
    )

    refs = drive_storage_governance.analyze_model_references(
        repo, "owner", models=models, workflow_docs=[]
    )
    assert refs["by_model"]["ml_dit"]["reference_state"] == "referenced"
    assert refs["by_model"]["ml_vae"]["reference_state"] == "referenced"
    assert refs["by_model"]["ml_lora"]["reference_state"] == "referenced"
    assert refs["by_model"]["ml_unused"]["reference_state"] == "unreferenced"

    # DatasetService._referenced_item_ids picks up active/resumable train_run manifests
    ds_svc = DatasetService(store, "owner")
    assert ds_svc._referenced_item_ids("tds_ds1") == {"tdi_keep"}


# ---------------------------------------------------------------------------
# 3. POOL_TRAINING single slot, mutex, hot reuse, completion & retention
# ---------------------------------------------------------------------------


def test_pool_training_single_slot_including_retry_queue_and_four_pool_isolation(tmp_path: Path):
    _, repo, _ = _make_store_and_repos(tmp_path)
    _seed_account(repo, "owner", "acct-1", provider="mock")
    now = [1000.0]
    svc = InstanceService(repo, clock=lambda: now[0])

    # 1) A POOL_TRAINING job parked in waiting_for_capacity (allocation retry) occupies the single slot!
    queued_job = repo.create(
        "jobs",
        "owner",
        {
            "state": "waiting_for_capacity",
            "provider": "mock",
            "job_kind": "lora_train",
            "workflow_key": "tool/lora-train",
            "requested_spec": {"key": T4_STD},
            "allocation_retry": {"active": True, "phase": "waiting"},
        },
        record_id="job-train-queued",
    )
    assert job_pool(queued_job) == POOL_TRAINING
    assert svc.training_slot_status("owner")["occupied"] is True

    second_job = repo.create(
        "jobs",
        "owner",
        {
            "state": "waiting_for_capacity",
            "provider": "mock",
            "job_kind": "lora_train",
            "workflow_key": "tool/lora-train",
            "requested_spec": {"key": T4_STD},
        },
        record_id="job-train-second",
    )
    with pytest.raises(APIError) as exc_slot:
        svc.allocate(second_job)
    assert exc_slot.value.code == "TRAINING_SLOT_OCCUPIED"

    # Cancelling the retry-queued job releases its occupancy; only second_job remains waiting -> can now allocate!
    repo.update("jobs", queued_job["id"], {"state": "cancelled"}, "owner")
    status_after_cancel = svc.training_slot_status("owner")
    assert [j["id"] for j in status_after_cancel["active_jobs"]] == [second_job["id"]]

    inst = svc.allocate(second_job)
    assert inst["instance_pool"] == POOL_TRAINING
    assert inst["active_mode"] == "headless"
    assert inst["training_active"] is True

    # 2) Four-pool isolation: reverse cannot claim a POOL_TRAINING instance
    svc.mark_ready(second_job)
    svc.job_busy(second_job)
    svc.retention("owner", inst["id"], "retain", 30, "ret-keep-1")
    idle_inst = svc.complete(second_job, success=True)
    assert idle_inst["state"] == "retained_idle"
    assert idle_inst["active_mode"] == "idle"

    rev_job = repo.create(
        "jobs",
        "owner",
        {
            "state": "waiting_for_capacity",
            "provider": "mock",
            "job_kind": "dataset_caption",
            "requested_instance_id": inst["id"],
            "requested_spec": {"key": T4_STD},
        },
        record_id="job-rev-1",
    )
    with pytest.raises(Exception, match="不属于反推域"):
        svc.allocate(rev_job)

    # 3) Different GPU spec on POOL_TRAINING cannot open a second VM while retained_idle exists
    l4_job = repo.create(
        "jobs",
        "owner",
        {
            "state": "waiting_for_capacity",
            "provider": "mock",
            "job_kind": "lora_train",
            "requested_spec": {"key": L4_STD},
        },
        record_id="job-train-l4",
    )
    with pytest.raises(APIError) as exc_diff:
        svc.allocate(l4_job)
    assert exc_diff.value.code == "TRAINING_SLOT_OCCUPIED"


def test_pool_training_hot_reuse_and_active_mode_process_mutex(tmp_path: Path):
    _, repo, train_repo = _make_store_and_repos(tmp_path)
    _seed_account(repo, "owner", "acct-1", provider="mock")
    now = [2000.0]
    svc = InstanceService(repo, clock=lambda: now[0])

    # Path A: lora_train -> retained_idle -> fizgig_native 5s hot switch on same VM
    j1 = repo.create(
        "jobs",
        "owner",
        {
            "state": "waiting_for_capacity",
            "provider": "mock",
            "job_kind": "lora_train",
            "requested_spec": {"key": L4_STD},
            "execution_policy": {"lifecycle": "retain", "retain_idle_minutes": 15},
        },
        record_id="job-headless-1",
    )
    inst = svc.allocate(j1)
    svc.mark_ready(j1)
    svc.job_busy(j1)

    # Process mutex: cannot switch to native_webui while headless is running
    with pytest.raises(InstanceConflict):
        svc.set_training_mode("owner", inst["id"], "native_webui")

    # Complete headless -> enters retained_idle (active_mode=idle)
    inst_idle = svc.complete(j1, success=True)
    assert inst_idle["state"] == "retained_idle"
    assert inst_idle["active_mode"] == "idle"
    repo.update("jobs", j1["id"], {"state": "completed"}, "owner")

    # Hot-switch into fizgig_native on the SAME instance
    fzs, _ = train_repo.create_fizgig_session(
        "owner",
        {"account_id": "acct-1", "drive_account_id": "acct-1"},
        instance_id=inst["id"],
        state="ready",
    )
    j_fiz = repo.create(
        "jobs",
        "owner",
        {
            "state": "waiting_for_capacity",
            "provider": "mock",
            "job_kind": "fizgig_native",
            "workflow_key": "tool/fizgig-native",
            "requested_instance_id": inst["id"],
            "requested_spec": {"key": L4_STD},
            "fizgig_session_id": fzs["id"],
        },
        record_id="job-fiz-1",
    )
    inst_fiz = svc.allocate(j_fiz)
    assert inst_fiz["id"] == inst["id"]
    assert inst_fiz["active_mode"] == "native_webui"
    assert inst_fiz["training_active"] is False
    svc.mark_ready(j_fiz)

    # While fizgig_native has training_active=True, hot-reuse by lora_train is rejected
    svc.set_training_mode("owner", inst["id"], "native_webui", training_active=True)
    j2 = repo.create(
        "jobs",
        "owner",
        {
            "state": "waiting_for_capacity",
            "provider": "mock",
            "job_kind": "lora_train",
            "requested_instance_id": inst["id"],
            "requested_spec": {"key": L4_STD},
        },
        record_id="job-headless-2",
    )
    with pytest.raises(InstanceConflict):
        svc.allocate(j2)

    # Once fizgig_native becomes idle (training_active=False), explicit lora_train hot-reuse suspends 8081!
    svc.set_training_mode("owner", inst["id"], "native_webui", training_active=False)
    inst_reused = svc.allocate(j2)
    assert inst_reused["id"] == inst["id"]
    assert inst_reused["active_mode"] == "headless"
    assert inst_reused["training_active"] is True
    assert inst_reused["suspended_fizgig_session_id"] == fzs["id"]
    fzs_after = train_repo.get_fizgig_session("owner", fzs["id"])
    assert fzs_after["state"] == "suspended_for_headless"


def test_pool_training_authoritative_instance_data_completion_and_hard_deadline_extension(tmp_path: Path):
    _, repo, train_repo = _make_store_and_repos(tmp_path)
    _seed_account(repo, "owner", "acct-1", provider="mock")
    now = [10_000.0]
    svc = InstanceService(repo, clock=lambda: now[0])

    # Submitted with old immutable job.policy = save (0m), max_runtime = 60m -> hard = 13600
    j1 = repo.create(
        "jobs",
        "owner",
        {
            "state": "waiting_for_capacity",
            "provider": "mock",
            "job_kind": "lora_train",
            "requested_spec": {"key": T4_STD},
            "max_runtime_minutes": 60,
            "hard_deadline_at": 13_600.0,
            "deadline_epoch": 13_600.0,
            "execution_policy": {"lifecycle": "save", "retain_idle_minutes": 0},
        },
        record_id="job-auth-1",
    )
    inst = svc.allocate(j1)
    run, _ = train_repo.create_train_run(
        "owner",
        {"name": "run-auth-1", "instance_id": inst["id"], "hard_deadline_at": 13_600.0},
        job_id=j1["id"],
        state="running",
    )
    svc.mark_ready(j1)
    svc.job_busy(j1)

    # Mid-run user switches policy to retain 30m AND extends hard deadline by +30m while busy!
    updated_ret = svc.retention("owner", inst["id"], "retain", 30, "mid-run-retain-1", extend_mode="reset")
    assert updated_ret["retention_mode"] == "retain"
    assert updated_ret["retain_idle_minutes"] == 30.0
    assert updated_ret["state"] == "busy"

    extended = svc.retention(
        "owner", inst["id"], "retain", 60, "mid-run-ext-hard", extend_mode="extend", extend_hard_deadline=True
    )
    assert extended["hard_deadline_at"] == 17_200.0  # 13600 + 3600
    expected_soft = 17_200.0 - float(app_settings.lora_train_graceful_stop_lead_minutes) * 60.0
    assert extended["soft_deadline_epoch"] == expected_soft
    assert repo.get("jobs", j1["id"], "owner")["hard_deadline_at"] == 17_200.0
    assert repo.get("jobs", j1["id"], "owner")["soft_deadline_epoch"] == expected_soft
    run_after_ext = train_repo.get_train_run("owner", run["id"])
    assert run_after_ext["hard_deadline_at"] == 17_200.0
    assert run_after_ext["soft_deadline_epoch"] == expected_soft

    # Complete job: MUST honor instance.data (retain 30m) and NOT be overwritten by old job.execution_policy (save)!
    done = svc.complete(j1, success=True)
    assert done["state"] == "retained_idle"
    assert done["retention_mode"] == "retain"
    assert done["retain_idle_minutes"] == 30.0

    # Idle extension stacks properly
    stacked = svc.retention("owner", inst["id"], "retain", 20, "idle-ext-1", extend_mode="extend")
    assert stacked["idle_deadline_at"] == done["idle_deadline_at"] + 1200.0

    # Grace-window timeout on completion MUST force releasing (never retained_idle!)
    repo.update("jobs", j1["id"], {"state": "completed"}, "owner")
    j2 = repo.create(
        "jobs",
        "owner",
        {
            "state": "waiting_for_capacity",
            "provider": "mock",
            "job_kind": "lora_train",
            "requested_instance_id": inst["id"],
            "requested_spec": {"key": T4_STD},
            "execution_policy": {"lifecycle": "retain", "retain_idle_minutes": 30},
        },
        record_id="job-grace-timeout",
    )
    svc.allocate(j2)
    svc.mark_ready(j2)
    svc.job_busy(j2)
    j2_timeout = {**j2, "grace_timeout_exceeded": True, "stop_reason": "grace_timeout"}
    forced_rel = svc.complete(j2_timeout, success=False)
    assert forced_rel["state"] == "releasing"
    assert forced_rel["retention_mode"] == "save"


def test_pool_training_runtime_missing_transitions_to_resumable_or_failed_with_p1_notify(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(app_settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(app_settings, "site_url", "https://studio.example.com")
    store, repo, train_repo = _make_store_and_repos(tmp_path)
    _seed_account(repo, "owner", "acct-1")
    _enable_telegram(store, "owner")
    now = 20_000.0
    svc = InstanceService(repo, clock=lambda: now)

    def _setup_reclaim(suffix: str, *, has_verified_state: bool):
        job = repo.create(
            "jobs",
            "owner",
            {
                "state": "running",
                "provider": "colab",
                "job_kind": "lora_train",
                "account_id": "acct-1",
                "requested_spec": {"key": L4_STD},
            },
            record_id=f"job-rec-{suffix}",
        )
        lease = repo.create(
            "leases",
            "owner",
            {
                "state": "active",
                "provider": "colab",
                "account_id": "acct-1",
                "owner_job_id": job["id"],
                "current_job_id": job["id"],
                "runtime_id": f"rt-{suffix}",
                "handle": {"runtime_id": f"rt-{suffix}"},
            },
            record_id=f"lease-rec-{suffix}",
        )
        inst = repo.create(
            "instances",
            "owner",
            {
                "state": "busy",
                "provider": "colab",
                "instance_pool": POOL_TRAINING,
                "account_id": "acct-1",
                "current_job_id": job["id"],
                "lease_id": lease["id"],
                "runtime_id": f"rt-{suffix}",
                "active_mode": "headless",
                "training_active": True,
            },
            record_id=f"inst-rec-{suffix}",
        )
        repo.update("leases", lease["id"], {"instance_id": inst["id"]}, "owner")
        repo.update("jobs", job["id"], {"instance_id": inst["id"], "lease_id": lease["id"]}, "owner")
        run_data = {
            "name": f"run-{suffix}",
            "arch": "anima",
            "instance_id": inst["id"],
            "actual_spec": L4_STD,
            "cu_spent": 1.4,
        }
        if has_verified_state:
            run_data["latest_verified_state_epoch"] = 8
            run_data["latest_verified_state_folder_id"] = "drv-state-e8"
        run, _ = train_repo.create_train_run("owner", run_data, job_id=job["id"], state="running")
        ckpt = train_repo.create_checkpoint("owner", run["id"], {"filename": "in_flight.safetensors"}, step=688, state="uploading")
        fresh_lease = repo.get("leases", lease["id"], "owner")
        fresh_inst = repo.get("instances", inst["id"], "owner")
        fresh_job = repo.get("jobs", job["id"], "owner")
        from app.gpu.hashing import digest
        from app.gpu.native_lease_rules import lease_identity

        ok = svc.apply_runtime_inspection(
            fresh_lease,
            int(fresh_inst.get("version") or 0),
            fresh_job,
            digest(lease_identity(fresh_lease)),
            "missing",
            now,
            None,
        )
        assert ok is True
        return run["id"], ckpt["id"]

    # Case A: verified state exists -> interrupted_resumable + uploading ckpt aborted + P1 notification
    run_a, ckpt_a = _setup_reclaim("a", has_verified_state=True)
    assert train_repo.get_train_run("owner", run_a)["state"] == "interrupted_resumable"
    assert train_repo.get_checkpoint("owner", ckpt_a)["state"] == "upload_aborted"

    # Case B: no verified state -> failed + P1 notification
    run_b, _ = _setup_reclaim("b", has_verified_state=False)
    assert train_repo.get_train_run("owner", run_b)["state"] == "failed"

    notifs = store.list("telegram_notifications", "owner")
    lora_notifs = [n for n in notifs if n.get("event_key") == "lora_training"]
    assert len(lora_notifs) == 2
    assert any("可一键续训" in n.get("text", "") and "Epoch 8" in n.get("text", "") for n in lora_notifs)
    assert any("炼丹失败" in n.get("text", "") for n in lora_notifs)


# ---------------------------------------------------------------------------
# 4. allocation_retry POOL_TRAINING Plan B (upward-only + VRAM + SSH + writeback)
# ---------------------------------------------------------------------------


def test_allocation_retry_pool_training_upward_only_vram_ssh_and_writeback(tmp_path: Path):
    store, repo, train_repo = _make_store_and_repos(tmp_path)
    now = 30_000.0
    _seed_account(repo, "owner", "acct-1", alias="Acct1", cli_tunnel=True, balance=80.0, now=now)
    _seed_account(repo, "owner", "acct-2", alias="Acct2", cli_tunnel=True, balance=80.0, now=now)
    _seed_account(repo, "owner", "acct-noshh", alias="NoSSH", cli_tunnel=False, balance=80.0, now=now)

    cfg = allocation_retry.save_allocation_retry_settings(
        store,
        "owner",
        {"enabled": True, "gpu_pool": [T4_STD, L4_STD, A100_STD], "retry_interval_seconds": 15, "max_retries": 5},
        now=now,
    )

    # 1) Eligibility: new GPU POOL_TRAINING job eligible; hot reuse & post-ready NOT eligible
    base_job = {
        "id": "job-t1",
        "owner_id": "owner",
        "provider": "colab",
        "job_kind": "lora_train",
        "arch": "anima",
        "requested_spec": {"key": T4_STD},
    }
    assert allocation_retry.is_retry_eligible_job(base_job) is True
    assert allocation_retry.is_retry_eligible_job({**base_job, "hot_reuse": True}) is False
    assert allocation_retry.is_retry_eligible_job({**base_job, "reused_from_instance_id": "inst-old"}) is False
    assert allocation_retry.is_retry_eligible_job({**base_job, "requested_instance_id": "inst-old"}) is False
    assert allocation_retry.is_retry_eligible_job({**base_job, "allocation_confirmed_ready": True}) is False
    assert allocation_retry.is_retry_eligible_job({**base_job, "recovery_plan_id": "rec-1"}) is False

    # 2) Upward-only candidate specs + architecture minimum VRAM threshold
    anima_cands = allocation_retry.build_candidate_specs(store, "owner", base_job, cfg)
    assert [specs.spec_id(s) for s in anima_cands] == ["T4:SHAPE_STANDARD", "L4:SHAPE_STANDARD", "A100:SHAPE_STANDARD"]

    # Starting at L4 never downgrades to T4
    l4_cands = allocation_retry.build_candidate_specs(
        store, "owner", {**base_job, "arch": "krea2", "requested_spec": {"key": L4_STD}}, cfg
    )
    assert [specs.spec_id(s) for s in l4_cands] == ["L4:SHAPE_STANDARD", "A100:SHAPE_STANDARD"]

    # krea2/moss with T4 in pool filters out T4 by 24 GiB VRAM floor
    moss_cands = allocation_retry.build_candidate_specs(
        store, "owner", {**base_job, "arch": "moss", "requested_spec": {"key": T4_STD}}, cfg
    )
    assert [specs.spec_id(s) for s in moss_cands] == ["L4:SHAPE_STANDARD", "A100:SHAPE_STANDARD"]

    # 3) Explicit account stays pinned; auto account rotates; fizgig_native forces native_ssh & filters non-CLI account
    assert native_connection.resolve_lease_connection_mode({"job_kind": "fizgig_native"}) == native_connection.SSH
    assert allocation_retry.classify_allocation_error("NATIVE_SSH_FORBIDDEN") == "account_fatal"
    assert allocation_retry.classify_allocation_error("NATIVE_SSH_UNSUPPORTED") == "account_fatal"
    assert allocation_retry.classify_allocation_error("TRAINING_SLOT_OCCUPIED") == "global_fatal"

    # Explicit account job: failure on acct-1 with T4 upgrades to L4 STILL on acct-1 (never switches account)
    pinned_job = repo.create(
        "jobs",
        "owner",
        {
            "state": "allocating",
            "provider": "colab",
            "job_kind": "lora_train",
            "arch": "anima",
            "auto_select_account": False,
            "requested_account_id": "acct-1",
            "account_id": "acct-1",
            "drive_account_id": "acct-drive-pinned",
            "requested_spec": {"key": T4_STD},
            "initial_requested_spec": {"key": T4_STD},
        },
        record_id="job-pinned-upgrade",
    )
    deferred_pinned = allocation_retry.maybe_defer_allocation_retry(
        repo,
        pinned_job,
        None,
        now,
        jitter_fn=lambda: 0.0,
        error_code="gpu_capacity_unavailable",
        error_message="no T4",
    )
    assert deferred_pinned is not None
    assert deferred_pinned["state"] == "waiting_for_capacity"
    assert deferred_pinned["retry_target_account_id"] == "acct-1"
    assert specs.spec_id(deferred_pinned["requested_spec"]["key"]) == "L4:SHAPE_STANDARD"
    # Decoupled drive_account_id must be preserved for POOL_TRAINING!
    assert deferred_pinned["drive_account_id"] == "acct-drive-pinned"

    # Auto-account fizgig_native job: filters out acct-noshh and rotates acct-1 -> acct-2 on same spec first
    fiz_job = repo.create(
        "jobs",
        "owner",
        {
            "state": "allocating",
            "provider": "colab",
            "job_kind": "fizgig_native",
            "workflow_key": "tool/fizgig-native",
            "arch_list": ["anima", "krea2"],
            "auto_select_account": True,
            "account_id": "acct-1",
            "requested_spec": {"key": L4_STD},
            "initial_requested_spec": {"key": L4_STD},
        },
        record_id="job-fiz-retry",
    )
    deferred_fiz = allocation_retry.maybe_defer_allocation_retry(
        repo,
        fiz_job,
        None,
        now,
        jitter_fn=lambda: 0.0,
        error_code="gpu_capacity_unavailable",
        error_message="L4 busy on acct-1",
    )
    assert deferred_fiz is not None
    assert deferred_fiz["retry_target_account_id"] == "acct-2"
    assert "acct-noshh" in deferred_fiz["allocation_retry"]["excluded_accounts"]
    assert [specs.spec_id(s) for s in deferred_fiz["allocation_retry"]["candidate_specs"]] == [
        "L4:SHAPE_STANDARD",
        "A100:SHAPE_STANDARD",
    ]

    # 4) Writeback of actual_spec & final account_id on mark_succeeded
    run, _ = train_repo.create_train_run(
        "owner",
        {"name": "upgrade-run", "account_id": "acct-1", "requested_spec": T4_STD, "actual_spec": None},
        job_id=pinned_job["id"],
        state="queued",
    )
    inst = repo.create(
        "instances",
        "owner",
        {"state": "ready", "provider": "colab", "instance_pool": POOL_TRAINING, "account_id": "acct-1"},
        record_id="inst-upgraded",
    )
    ready_job = repo.update(
        "jobs",
        pinned_job["id"],
        {"account_id": "acct-2", "instance_id": inst["id"], "unit_rate": 0.08, "allocation_confirmed_ready": True},
        "owner",
    )
    allocation_retry.mark_succeeded(repo, ready_job, now=now + 30.0, actual_spec={"key": L4_STD})
    assert repo.get("jobs", pinned_job["id"], "owner")["actual_spec"] == L4_STD
    assert repo.get("instances", inst["id"], "owner")["actual_spec"] == L4_STD
    run_after = train_repo.get_train_run("owner", run["id"])
    assert run_after["actual_spec"] == L4_STD
    assert run_after["account_id"] == "acct-2"
    assert run_after["instance_id"] == inst["id"]


# ---------------------------------------------------------------------------
# 5. ccu.py workload segmentation, cu_guard soft/hard fuses, L0 keepalive & P1 notify
# ---------------------------------------------------------------------------


def test_ccu_kind_and_incremental_cu_segmentation_with_concurrent_native_and_hot_reuse(tmp_path: Path):
    _, repo, _ = _make_store_and_repos(tmp_path)
    t0 = 40_000.0
    _seed_account(repo, "owner", "acct-shared", balance=100.0, now=t0)

    assert ccu._kind({"instance_pool": POOL_TRAINING}, {"job_kind": "lora_train"}) == "lora_train"
    assert ccu._kind({"instance_pool": POOL_TRAINING}, {"job_kind": "fizgig_native"}) == "fizgig_native"
    assert ccu._kind({"instance_pool": POOL_REVERSE}, {"job_kind": "dataset_caption"}) == "dataset_caption"

    # Open TWO concurrent VMs on the SAME Colab account: one native_comfy (L4) + one lora_train (L4)
    native_inst = repo.create(
        "instances",
        "owner",
        {
            "state": "ready",
            "provider": "colab",
            "instance_pool": POOL_NATIVE,
            "native_comfy": True,
            "account_id": "acct-shared",
            "runtime_spec_requested": {"key": L4_STD},
        },
        record_id="inst-native-co",
    )
    train_inst = repo.create(
        "instances",
        "owner",
        {
            "state": "busy",
            "provider": "colab",
            "instance_pool": POOL_TRAINING,
            "account_id": "acct-shared",
            "runtime_spec_requested": {"key": L4_STD},
        },
        record_id="inst-train-co",
    )
    ccu.open_instance_session(
        repo,
        {"id": "job-nat-co", "owner_id": "owner", "snapshot": {"native_comfy": True}},
        {"id": "l-nat", "owner_id": "owner", "account_id": "acct-shared", "instance_id": native_inst["id"], "provider": "colab", "handle": {"runtime_id": "r1"}},
        t0,
    )
    ccu.open_instance_session(
        repo,
        {"id": "job-trn-co", "owner_id": "owner", "job_kind": "lora_train"},
        {"id": "l-trn", "owner_id": "owner", "account_id": "acct-shared", "instance_id": train_inst["id"], "provider": "colab", "handle": {"runtime_id": "r2"}},
        t0,
    )

    # Account drops by 2.0 CU after 30 minutes -> prorated 1.0 CU each (equal L4 rates)
    t1 = t0 + 1800.0
    ccu.sample_and_record(
        repo,
        "owner",
        "acct-shared",
        "tick",
        sampler=lambda *_: {"balance": 98.0, "at": t1, "assignments": 2},
        now=t1,
    )
    round1_cu = ccu.workload_incremental_cu(
        repo, "owner", train_inst["id"], cu_baseline_at_start=0.0, max_cu_budget=1.5, now=t1
    )
    assert round1_cu["actual_cu"] == pytest.approx(1.0, abs=1e-4)
    assert round1_cu["incremental_cu"] == pytest.approx(1.0, abs=1e-4)
    assert round1_cu["budget_exceeded"] is False

    # Round 2 hot-reuses the SAME training VM, recording cu_baseline_at_start = 1.0
    baseline_r2 = round1_cu["total_instance_cu"]
    # 15 minutes later (t2), balance hasn't dropped yet -> unsettled interpolation adds ~15m * rate
    t2 = t1 + 900.0
    round2_mid = ccu.workload_incremental_cu(
        repo, "owner", train_inst["id"], cu_baseline_at_start=baseline_r2, max_cu_budget=5.0, now=t2
    )
    assert round2_mid["unsettled_estimated_cu"] > 0.0
    assert round2_mid["incremental_cu"] == pytest.approx(round2_mid["unsettled_estimated_cu"], abs=1e-5)
    assert round2_mid["budget_exceeded"] is False

    # Balance drops another 4.0 CU across the 2 VMs -> +2.0 CU allocated to training VM (total 3.0 CU)
    # Round 2 incremental CU = 3.0 - 1.0 = 2.0 >= 1.5 budget -> budget_exceeded!
    t3 = t1 + 3600.0
    ccu.sample_and_record(
        repo,
        "owner",
        "acct-shared",
        "tick",
        sampler=lambda *_: {"balance": 94.0, "at": t3, "assignments": 2},
        now=t3,
    )
    round2_end = ccu.workload_incremental_cu(
        repo, "owner", train_inst["id"], cu_baseline_at_start=baseline_r2, max_cu_budget=1.5, now=t3
    )
    assert round2_end["total_instance_cu"] == pytest.approx(3.0, abs=1e-4)
    assert round2_end["incremental_cu"] == pytest.approx(2.0, abs=1e-4)
    assert round2_end["budget_exceeded"] is True


def test_cu_guard_training_soft_save_and_stop_and_hard_p0_preemption(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(app_settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(app_settings, "site_url", "https://studio.example.com")
    store, repo, train_repo = _make_store_and_repos(tmp_path)
    now = [50_000.0]
    _seed_account(repo, "owner", "acct-1", alias="Ultra", balance=50.0, now=now[0] - 7200.0)
    _enable_telegram(store, "owner")

    job = repo.create(
        "jobs",
        "owner",
        {
            "state": "running",
            "provider": "colab",
            "job_kind": "lora_train",
            "account_id": "acct-1",
            "requested_spec": {"key": A100_STD},
        },
        record_id="job-fuse-trn",
    )
    lease = repo.create(
        "leases",
        "owner",
        {
            "state": "active",
            "provider": "colab",
            "account_id": "acct-1",
            "owner_job_id": job["id"],
            "selected_spec": {"key": A100_STD},
            "handle": {"runtime_id": "rt-f"},
        },
        record_id="lease-fuse-trn",
    )
    inst = repo.create(
        "instances",
        "owner",
        {
            "state": "busy",
            "provider": "colab",
            "instance_pool": POOL_TRAINING,
            "account_id": "acct-1",
            "current_job_id": job["id"],
            "lease_id": lease["id"],
            "runtime_spec_requested": {"key": A100_STD},
            "retention_mode": "retain",
            "retain_idle_minutes": 30,
            "hard_deadline_at": now[0] + 7200.0,
        },
        record_id="inst-fuse-trn",
    )
    run, _ = train_repo.create_train_run(
        "owner",
        {"name": "fuse-run", "instance_id": inst["id"]},
        job_id=job["id"],
        state="running",
    )

    # Seed today's spend = 10 CU over 2 hours (plausible A100 spend), set soft daily limit = 8 CU
    ccu.open_instance_session(repo, job, {**lease, "instance_id": inst["id"]}, now[0] - 7200.0)
    ccu.sample_and_record(
        repo,
        "owner",
        "acct-1",
        "tick",
        sampler=lambda *_: {"balance": 40.0, "at": now[0], "assignments": 1},
        now=now[0],
    )
    guard = CuGuardService(repo, clock=lambda: now[0])
    guard.save("owner", {"daily_limit_cu": 8.0, "min_balance_cu": 10.0})
    assert guard.enforce("owner") is True

    # Soft fuse MUST immediately trigger save_and_stop (not wait for natural finish!) and force retention_mode=save
    run_soft = train_repo.get_train_run("owner", run["id"])
    assert run_soft["state"] == "stopping"
    assert run_soft["stop_control"]["requested_mode"] == "save_and_stop"
    assert run_soft["stop_control"]["requested_reason"] == "soft_daily_limit"
    assert run_soft["stop_control"]["grace_deadline_epoch"] == now[0] + float(app_settings.lora_train_graceful_upload_timeout_seconds)
    inst_soft = repo.get("instances", inst["id"], "owner")
    assert inst_soft["retention_mode"] == "save"
    assert inst_soft["cu_fuse"] == "soft_daily_limit"

    # Now balance drops to floor (5.0 <= 10.0) DURING graceful stopping -> P0 hard fuse MUST preempt save_and_stop!
    now[0] += 30.0
    with ccu.transaction(repo, "owner") as session:
        ccu.setting(
            session,
            ccu._snapshot_key("owner", "acct-1"),
            {"balance": 5.0, "sampled_at": now[0], "last_balance_changed_at": now[0], "error": None},
            "owner",
        )
    assert guard.enforce("owner") is True

    run_hard = train_repo.get_train_run("owner", run["id"])
    assert run_hard["stop_control"]["requested_mode"] == "force_abort"
    assert run_hard["stop_control"]["requested_reason"] == "hard_balance_floor"
    inst_hard = repo.get("instances", inst["id"], "owner")
    assert inst_hard["state"] == "releasing"
    assert inst_hard["force_stop"] is True
    assert inst_hard["fuse_forced_stop"] is True
    assert repo.get("jobs", job["id"], "owner")["state"] == "cleaning_up"

    notifs = store.list("telegram_notifications", "owner")
    assert any("炼丹实例" in n.get("text", "") for n in notifs if n.get("event_key") == "cu_fuse")


def test_l0_tfe_keepalive_for_active_and_retained_idle_training_leases(tmp_path: Path):
    store, repo, _ = _make_store_and_repos(tmp_path)
    now = [60_000.0]

    calls: list[dict] = []

    class _FakeProvider:
        def keep_alive(self, lease, *, run_kernel_exec=False, tfe_only=False):
            calls.append({"lease_id": lease["id"], "run_kernel_exec": run_kernel_exec, "tfe_only": tfe_only})
            return {"ok": True, "tfe": "ok", "proxy": "skipped" if tfe_only else "ok", "kernel_exec": "skipped"}

    # 1) Active POOL_TRAINING lease gets L0 TFE-only keepalive
    active_lease = repo.create(
        "leases",
        "owner",
        {
            "state": "active",
            "provider": "colab",
            "account_id": "acct-1",
            "owner_job_id": "job-act-trn",
            "tunnel_endpoint": "ep-act-trn",
            "deadline_epoch": now[0] + 3600.0,
        },
        record_id="lease-trn-active",
    )
    res_active = native_keepalive.keepalive_active_lease(
        repo, active_lease, clock=lambda: now[0], provider_factory=lambda _job: _FakeProvider()
    )
    assert res_active and res_active["ok"] is True
    assert calls[-1] == {"lease_id": active_lease["id"], "run_kernel_exec": False, "tfe_only": True}

    # 2) retained_idle POOL_TRAINING lease gets L0 standby keepalive via SchedulerWatchdog
    idle_lease = repo.create(
        "leases",
        "owner",
        {
            "state": "idle",
            "provider": "colab",
            "account_id": "acct-1",
            "owner_job_id": "job-done-trn",
            "tunnel_endpoint": "ep-idle-trn",
            "idle_deadline_at": now[0] + 900.0,
            "deadline_epoch": now[0] + 3600.0,
        },
        record_id="lease-trn-idle",
    )
    idle_inst = repo.create(
        "instances",
        "owner",
        {
            "state": "retained_idle",
            "provider": "colab",
            "instance_pool": POOL_TRAINING,
            "account_id": "acct-1",
            "lease_id": idle_lease["id"],
            "retention_mode": "retain",
            "retain_idle_minutes": 15,
            "idle_deadline_at": now[0] + 900.0,
            "hard_deadline_at": now[0] + 3600.0,
        },
        record_id="inst-trn-idle",
    )
    repo.update("leases", idle_lease["id"], {"instance_id": idle_inst["id"]}, "owner")
    repo.create("jobs", "owner", {"state": "completed", "job_kind": "lora_train"}, record_id="job-done-trn")

    assert native_keepalive.smart_keepalive_allowed(repo, repo.get("leases", idle_lease["id"], "owner"), now[0]) is True

    scheduler = Scheduler(
        store,
        clock=lambda: now[0],
        provider_factory=lambda _job: _FakeProvider(),
    )
    scheduler._inspect_active_leases = lambda: {}  # type: ignore[method-assign]
    result = scheduler.watchdog()
    assert result["acquired"] is True
    assert any(c["lease_id"] == idle_lease["id"] for c in calls)
