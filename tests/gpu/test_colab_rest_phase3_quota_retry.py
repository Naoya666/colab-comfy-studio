"""Phase 3 regression tests for the official Colab REST API quota ledger,
dedicated REST auto-queue retry, cross-channel admission guards, CF/SSH parity,
L3 auto-recovery CLI fallback, and HTTP API contracts.

Covers NATIVE_COMFYUI_COLAB_REST_CHANNEL.md §4.4, §4.6, §5.1–§5.3, §6.1 & §7:
- Alembic migration 0022 upgrade/downgrade idempotency, PG VARCHAR(32) revision fit & UNIQUE(owner_id, request_id)
- P0-4 + 9-run empirical findings:
  * Idempotent reservation on same request_id replay & 401 refresh retry (counted once)
  * Pre-send failure transitions to failed_before_send and frees 1-minute slot immediately
  * Crash residue (reserved / sent) conservatively counted in 1m window and attempts; reconciliation marks failed_unknown
  * Shared google_sub across multiple local Studio accounts merges counts, spacing, and user-level 429 cooldowns
  * Default enforce_local_window_limits=False does NOT false-throttle >8 NO_RUNTIMES; upstream 429 triggers
    progressive user/project cooldowns (65s -> 300s -> 900s)
  * enforce_local_window_limits=True respects both succeeded_only and all_attempts modes
  * min_post_interval_seconds measured from POST start (not end), and multi-account different google_subs do not block each other
- P1-7 & §5.1/§5.3:
  * REST candidate specs strictly locked to [requested_spec] (no gpu_pool upgrade/downgrade)
  * Budget precedence (disabled=1, enabled=min(per_job, max_total_attempts))
  * Multi-account LRU rotation ordered by (4h_succeeded ASC, 4h_attempts ASC, last_post_at ASC, CU DESC)
  * Distinct error codes: COLAB_REST_ATTEMPT_BUDGET_EXHAUSTED vs COLAB_REST_QUOTA_EXHAUSTED vs
    COLAB_REST_RATE_LIMITED vs COLAB_REST_API_DISABLED
- P1-2, P1-4 & Decision C:
  * Active CLI session blocks explicit REST start with 409 NATIVE_ACTIVE (and vice versa)
  * Native API key without explicit allocation_channel may reuse existing active REST/CLI session;
    explicit mismatched channel returns 409 NATIVE_ACTIVE
  * Standby retry candidate with mismatched channel returns 409 NATIVE_ACTIVE
  * Cloudflare + colab_rest enforces unified live CLI + CU > 0 + colab_rest + quota admission just like SSH
  * Auto-recovery (_dispatch_native_locked) always falls back to allocation_channel="colab_cli"
- §6.1 HTTP routes:
  * GET/PUT /api/gpu/settings/allocation-retry-rest (independent of CLI settings)
  * GET /api/gpu/compute/rest-quota
  * GET /api/gpu/accounts includes rest_quota snapshot
  * POST /api/gpu/native/start & GET /api/gpu/native/status expose allocation_channel & rest_quota_summary
"""

from __future__ import annotations

import importlib.util
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
import sqlalchemy as sa
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from app import account_routes, compute_routes, native_routes
from app.config import settings
from app.db import Store
from app.errors import APIError
from app.gpu import (
    allocation_retry,
    ccu,
    colab_rest_quota,
    native,
    native_admission,
    native_config,
    recovery,
)
from app.gpu.colab import (
    _CLI_PUBLIC_CLIENT_ID,
    ALLOCATION_CHANNEL_REST,
    ColabError,
    GoogleColabProvider,
)
from app.gpu.compute import GpuConfig, MockGPUExecutor
from app.gpu.native_connection import CLOUDFLARE, SSH
from app.gpu.repository import ColabRestQuotaEventRow, Repository
from app.gpu.scheduler import Scheduler
from app.security import encrypt_secret
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = REPO_ROOT / "alembic.ini"
MIGRATION_0022_PATH = REPO_ROOT / "migrations" / "versions" / "0022_colab_rest_quota_events.py"

OWNER = "owner-p3"
SPEC_L4 = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
SPEC_A100 = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
SPEC_T4 = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}


class FakeClock:
    def __init__(self, start: float = 1_800_000_000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


def _make_store(tmp_path: Path | None = None) -> tuple[Store, Repository]:
    url = f"sqlite:///{tmp_path / 'phase3.db'}" if tmp_path is not None else "sqlite:///:memory:"
    store = Store(url)
    repo = Repository(store)
    return store, repo


def _seed_account(
    repo: Repository,
    account_id: str,
    alias: str,
    *,
    owner_id: str = OWNER,
    google_sub: str | None = None,
    gcp_client_id: str = "123456789012-rest.apps.googleusercontent.com",
    with_cli: bool = True,
    with_rest: bool = True,
    with_drive: bool = True,
    rest_sub: str | None = None,
    cu_balance: float | None = 50.0,
    cu_sampled_at: float | None = None,
    allow_allocation: bool = True,
) -> dict[str, Any]:
    acct = repo.create(
        "accounts",
        owner_id,
        {
            "account_id": account_id,
            "alias": alias,
            "enabled": True,
            "allow_allocation": allow_allocation,
            "provider": "colab",
            "status": "connected",
            "connected": True,
        },
        record_id=account_id,
    )
    sub = google_sub or f"sub-{account_id}"
    if with_cli:
        repo.create(
            "credentials",
            owner_id,
            {
                "provider": "google",
                "purpose": "colab",
                "account_id": account_id,
                "auth_channel": "colab_cli",
                "client_id": _CLI_PUBLIC_CLIENT_ID,
                "google_sub": sub,
                "encrypted_access_token": encrypt_secret(f"cli-access-{account_id}"),
                "encrypted_refresh_token": encrypt_secret(f"cli-refresh-{account_id}"),
                "expires_at": 9_999_999_999,
                "revoked": False,
                "scope": "openid email https://www.googleapis.com/auth/colaboratory",
            },
        )
    if with_rest:
        proj_num = gcp_client_id.split("-", 1)[0] if "-" in gcp_client_id else None
        repo.create(
            "credentials",
            owner_id,
            {
                "provider": "google",
                "purpose": "colab_rest",
                "account_id": account_id,
                "auth_channel": "web_oauth",
                "client_id": gcp_client_id,
                "gcp_project_number": proj_num,
                "google_sub": rest_sub or sub,
                "encrypted_access_token": encrypt_secret(f"rest-access-{account_id}"),
                "encrypted_refresh_token": encrypt_secret(f"rest-refresh-{account_id}"),
                "expires_at": 9_999_999_999,
                "revoked": False,
                "scope": "openid email https://www.googleapis.com/auth/colaboratory",
            },
        )
    if with_drive:
        repo.create(
            "credentials",
            owner_id,
            {
                "provider": "google",
                "purpose": "drive",
                "account_id": account_id,
                "client_id": gcp_client_id,
                "encrypted_access_token": encrypt_secret(f"drv-access-{account_id}"),
                "encrypted_refresh_token": encrypt_secret(f"drv-refresh-{account_id}"),
                "expires_at": 9_999_999_999,
                "revoked": False,
                "scope": "https://www.googleapis.com/auth/drive.file",
            },
        )
    if cu_balance is not None:
        sampled = time.time() if cu_sampled_at is None else float(cu_sampled_at)
        with ccu.transaction(repo, owner_id) as session:
            ccu.setting(
                session,
                ccu._snapshot_key(owner_id, account_id),
                {"balance": float(cu_balance), "sampled_at": sampled, "error": None},
                owner_id,
            )
    return acct


def _seed_rest_job(
    repo: Repository,
    *,
    owner_id: str = OWNER,
    spec: dict[str, str] = SPEC_L4,
    account_id: str | None = None,
    mode: str = SSH,
    max_allocation_attempts: int | None = None,
    allocation_channel: str = "colab_rest",
    state: str = "queued",
) -> dict[str, Any]:
    key = f"idem-{uuid.uuid4().hex[:12]}"
    job, _ = repo.create_job(owner_id, {"kind": "native-comfy", "spec": {"key": spec}}, key)
    policy: dict[str, Any] = {
        "provider": "colab",
        "lifecycle": "retain",
        "account_id": account_id,
        "native_connection_mode": mode,
        "allocation_channel": allocation_channel,
        "retain_idle_minutes": 15,
        "max_runtime_minutes": 60,
        "model_storage_mode": "local",
    }
    if max_allocation_attempts is not None:
        policy["max_allocation_attempts"] = max_allocation_attempts
    return repo.update(
        "jobs",
        job["id"],
        {
            "state": state,
            "instance_pool": "native",
            "provider": "colab",
            "allocation_channel": allocation_channel,
            "account_id": account_id,
            "requested_account_id": account_id,
            "auto_select_account": account_id is None,
            "requested_spec": {"key": dict(spec)},
            "initial_requested_spec": {"key": dict(spec)},
            "execution_policy": policy,
            "requires_drive": True,
            **({"max_allocation_attempts": max_allocation_attempts} if max_allocation_attempts is not None else {}),
            "snapshot": {
                "native_comfy": True,
                "native_connection_mode": mode,
                "bound_graph": {},
                "manifest": {
                    "reviewed": True,
                    "state": "published",
                    "comfy_commit": "0" * 40,
                    "compute_spec": dict(spec),
                },
            },
        },
        owner_id,
    )


def _setup_native_env(monkeypatch, *, mode: str = SSH) -> None:
    from types import SimpleNamespace

    from cryptography.fernet import Fernet

    monkeypatch.setenv("GPU_REAL_ENABLED", "true")
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    if mode == SSH:
        monkeypatch.setattr(
            native_config,
            "resolve",
            lambda *a, **kw: SimpleNamespace(
                connection_mode=SSH,
                native_comfy_url="https://native.example.test",
                native_comfy_backend_url="",
                native_comfy_commit="a" * 40,
                tunnel_token="",
                access_client_id="",
                access_client_secret="",
                tunnel_configured=True,
                web_ui_configured=True,
                any_configured=True,
                has_db_override=False,
            ),
        )
        monkeypatch.setattr("app.gpu.native_ssh.supported", lambda: True)
    else:
        monkeypatch.setattr(
            native_config,
            "resolve",
            lambda *a, **kw: SimpleNamespace(
                connection_mode=CLOUDFLARE,
                native_comfy_url="https://native.example.test",
                native_comfy_backend_url="https://cf-backend.example.test",
                native_comfy_commit="a" * 40,
                tunnel_token="cf-tok-secret",
                access_client_id="cf-id",
                access_client_secret="cf-secret",
                tunnel_configured=True,
                web_ui_configured=True,
                any_configured=True,
                has_db_override=False,
            ),
        )
        monkeypatch.setattr(native, "backend_for", lambda *a, **kw: ("https://cf-backend.example.test", {}))


# ---------------------------------------------------------------------------
# 1. Alembic 0022 Migration Tests
# ---------------------------------------------------------------------------


def test_alembic_0022_revision_fits_postgresql_version_column():
    spec = importlib.util.spec_from_file_location("mig_0022", MIGRATION_0022_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    assert mod.revision == "0022_colab_rest_quota_events"
    assert mod.down_revision == "0021_drive_account_migration"
    assert len(mod.revision) <= 32


def test_alembic_0022_upgrade_downgrade_idempotency_and_unique_constraint(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "alembic_0022.db"
    db_url = f"sqlite:///{db_path}"
    monkeypatch.setattr(settings, "database_url", db_url)
    cfg = AlembicConfig(str(ALEMBIC_INI))

    alembic_command.upgrade(cfg, "0022_colab_rest_quota_events")
    engine = sa.create_engine(db_url)
    try:
        insp = sa.inspect(engine)
        assert "colab_rest_quota_events" in insp.get_table_names()
        cols = {c["name"] for c in insp.get_columns("colab_rest_quota_events")}
        assert {
            "id",
            "owner_id",
            "request_id",
            "lease_id",
            "job_id",
            "account_id",
            "google_sub",
            "gcp_project_key",
            "spec_id",
            "state",
            "reserved_at_epoch",
            "sent_at_epoch",
            "finished_at_epoch",
            "cooldown_until_epoch",
        }.issubset(cols)
        uqs = insp.get_unique_constraints("colab_rest_quota_events")
        assert any(set(u["column_names"]) == {"owner_id", "request_id"} for u in uqs)

        alembic_command.downgrade(cfg, "0021_drive_account_migration")
        insp = sa.inspect(engine)
        assert "colab_rest_quota_events" not in insp.get_table_names()

        alembic_command.upgrade(cfg, "0022_colab_rest_quota_events")
        insp = sa.inspect(engine)
        assert "colab_rest_quota_events" in insp.get_table_names()
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. Idempotent Quota Ledger, 401 Single-Count, Crash Safety, Shared Sub, 429 & Modes
# ---------------------------------------------------------------------------


def test_ledger_idempotent_replay_pre_send_release_and_crash_conservative_count():
    store, _ = _make_store()
    now = 1_800_000_000.0
    cfg = colab_rest_quota.save_rest_allocation_retry_settings(
        store,
        OWNER,
        {"min_post_interval_seconds": 15, "quota_per_user_per_minute": 2},
        now=now,
    )

    req1 = str(uuid.uuid4())
    r1 = colab_rest_quota.reserve_rest_create_slot(
        store, OWNER, request_id=req1, lease_id="l1", job_id="j1",
        account_id="a1", google_sub="sub-1", gcp_project_key="proj-1",
        spec_id="L4:SHAPE_STANDARD", now=now, cfg=cfg,
    )
    assert r1["reserved"] is True and r1["replayed"] is False

    # Replaying the exact same request_id must be idempotent and never double-count.
    r1_dup = colab_rest_quota.reserve_rest_create_slot(
        store, OWNER, request_id=req1, lease_id="l1", job_id="j1",
        account_id="a1", google_sub="sub-1", gcp_project_key="proj-1",
        spec_id="L4:SHAPE_STANDARD", now=now + 1.0, cfg=cfg,
    )
    assert r1_dup["reserved"] is True and r1_dup["replayed"] is True

    with store.Session() as s:
        rows = s.scalars(select(ColabRestQuotaEventRow)).all()
        assert len(rows) == 1
        assert rows[0].state == "reserved"

    # Pre-send failure releases 1-minute slot and does not count as an attempt.
    assert colab_rest_quota.mark_rest_create_failed_before_send(store, OWNER, req1, now=now + 2.0) is True
    with store.Session() as s:
        q = colab_rest_quota.evaluate_subject_quota_in_tx(
            s, OWNER, google_sub="sub-1", gcp_project_key="proj-1", cfg=cfg, now=now + 3.0
        )
        assert q["window_1m_attempts"] == 0
        assert q["window_4h_attempts"] == 0
        assert q["can_send_now"] is True

    # Crash leaving a row in 'reserved' (or 'sent') MUST conservatively count in 1m window and 4h attempts.
    req2 = str(uuid.uuid4())
    r2 = colab_rest_quota.reserve_rest_create_slot(
        store, OWNER, request_id=req2, lease_id="l2", job_id="j2",
        account_id="a1", google_sub="sub-1", gcp_project_key="proj-1",
        spec_id="L4:SHAPE_STANDARD", now=now + 5.0, cfg=cfg,
    )
    assert r2["reserved"] is True
    with store.Session() as s:
        q2 = colab_rest_quota.evaluate_subject_quota_in_tx(
            s, OWNER, google_sub="sub-1", gcp_project_key="proj-1", cfg=cfg, now=now + 6.0
        )
        assert q2["window_1m_attempts"] == 1
        assert q2["window_4h_attempts"] == 1
        assert q2["can_send_now"] is False
        assert q2["block_reason"] == "min_post_interval"


def test_colab_provider_401_refresh_retry_counts_once_and_records_outcome():
    store, repo = _make_store()
    _seed_account(repo, "acc-1", "主号", google_sub="sub-401", gcp_client_id="555000111-app.apps.googleusercontent.com")
    req_id = str(uuid.uuid4())
    job_401 = _seed_rest_job(repo, account_id="acc-1")
    runtime_id = "studio-rest401"
    repo.create(
        "leases",
        OWNER,
        {
            "owner_job_id": job_401["id"],
            "provider": "colab",
            "allocation_channel": "colab_rest",
            "account_id": "acc-1",
            "request_id": req_id,
            "runtime_id": runtime_id,
            "state": "creating",
            "create_attempts": 1,
        },
    )
    calls = {"post": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1beta/runtimes":
            calls["post"] += 1
            if calls["post"] == 1:
                return httpx.Response(401, json={"error": {"code": 401, "message": "expired"}})
            return httpx.Response(
                200,
                json={
                    "name": "operations/rest-401-ok",
                    "done": True,
                    "response": {
                        "name": f"runtimes/{runtime_id}",
                        "connectionInfo": {
                            "url": "https://8080-gpu-l4-s-401.prod.r.colab.dev",
                            "token": "proxy-tok",
                            "expireTime": "2099-01-01T00:00:00.000000000Z",
                        },
                    },
                },
            )
        raise AssertionError(f"unexpected {request.method} {request.url}")

    class _RefreshGoogle:
        def _credential(self, purpose: str, account_id: str | None = None):
            return next(
                (r for r in repo.list("credentials", OWNER) if r.get("purpose") == purpose and r.get("account_id") == account_id),
                None,
            )

        def access_token(self, purpose: str, *, refresh_mode=None, failed_token=None):
            return "fresh-tok" if failed_token else "stale-tok"

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = GoogleColabProvider(
            repo,
            OWNER,
            account_id="acc-1",
            allocation_channel=ALLOCATION_CHANNEL_REST,
            client=client,
            google=_RefreshGoogle(),
        )
        handle = provider.create({"key": SPEC_L4, "eligible": True}, req_id, job_401["id"], runtime_id)
        assert handle["ready"] is True
        assert calls["post"] == 2

    with store.Session() as s:
        rows = s.scalars(select(ColabRestQuotaEventRow).where(ColabRestQuotaEventRow.owner_id == OWNER)).all()
        assert len(rows) == 1
        assert rows[0].request_id == req_id
        assert rows[0].state == "succeeded"
        assert rows[0].google_sub == "sub-401"
        assert rows[0].gcp_project_key == "555000111"
        assert rows[0].sent_at_epoch is not None
        assert rows[0].finished_at_epoch is not None


def test_empirical_no_false_throttle_over_8_no_runtimes_and_local_window_modes():
    """9-run empirical finding: default enforce_local_window_limits=False MUST NOT falsely block after
    >8 NO_RUNTIMES; enabling enforce_local_window_limits=True respects succeeded_only vs all_attempts.
    """
    store, _ = _make_store()
    base_ts = 1_800_000_000.0
    cfg_default = colab_rest_quota.rest_allocation_retry_settings(store, OWNER)
    assert cfg_default["enforce_local_window_limits"] is False
    assert cfg_default["local_window_count_mode"] == "succeeded_only"

    # Insert 9 NO_RUNTIMES attempts spaced 120s apart (within 4h).
    for i in range(9):
        t = base_ts + i * 120.0
        req = str(uuid.uuid4())
        res = colab_rest_quota.reserve_rest_create_slot(
            store, OWNER, request_id=req, lease_id=f"l{i}", job_id="j1",
            account_id="acc-1", google_sub="sub-emp", gcp_project_key="proj-1",
            spec_id="L4:SHAPE_STANDARD", now=t, cfg=cfg_default,
        )
        assert res["reserved"] is True
        colab_rest_quota.mark_rest_create_sent(store, OWNER, req, now=t)
        colab_rest_quota.mark_rest_create_outcome(store, OWNER, req, state="no_runtimes", now=t + 32.0)

    check_now = base_ts + 9 * 120.0
    with store.Session() as s:
        q_default = colab_rest_quota.evaluate_subject_quota_in_tx(
            s, OWNER, google_sub="sub-emp", gcp_project_key="proj-1", cfg=cfg_default, now=check_now
        )
        assert q_default["window_4h_attempts"] == 9
        assert q_default["window_4h_succeeded"] == 0
        assert q_default["can_send_now"] is True

        # Enable strict local limits with succeeded_only: 0 succeeded < 8 -> still allowed!
        cfg_strict_succ = {**cfg_default, "enforce_local_window_limits": True, "local_window_count_mode": "succeeded_only"}
        q_succ = colab_rest_quota.evaluate_subject_quota_in_tx(
            s, OWNER, google_sub="sub-emp", gcp_project_key="proj-1", cfg=cfg_strict_succ, now=check_now
        )
        assert q_succ["can_send_now"] is True

        # Switch to all_attempts: 9 attempts >= 8 -> hard blocked with COLAB_REST_QUOTA_EXHAUSTED!
        cfg_strict_all = {**cfg_default, "enforce_local_window_limits": True, "local_window_count_mode": "all_attempts"}
        q_all = colab_rest_quota.evaluate_subject_quota_in_tx(
            s, OWNER, google_sub="sub-emp", gcp_project_key="proj-1", cfg=cfg_strict_all, now=check_now
        )
        assert q_all["can_send_now"] is False
        assert q_all["is_long_block"] is True
        assert q_all["error_code"] == "COLAB_REST_QUOTA_EXHAUSTED"
        assert q_all["block_reason"] == "quota_4h_exhausted"


def test_min_post_interval_from_post_start_and_shared_google_sub_merging_and_429_scopes():
    store, _ = _make_store()
    cfg = colab_rest_quota.save_rest_allocation_retry_settings(
        store, OWNER, {"min_post_interval_seconds": 32, "retry_cooldown_seconds": 5}, now=1000.0
    )

    # Attempt 1 starts at t=1000, finishes at t=1032 (32s LRO).
    req1 = str(uuid.uuid4())
    colab_rest_quota.reserve_rest_create_slot(
        store, OWNER, request_id=req1, lease_id="l1", job_id="j1",
        account_id="slot-a1", google_sub="sub-shared", gcp_project_key="proj-1",
        spec_id="L4:SHAPE_STANDARD", now=1000.0, cfg=cfg,
    )
    colab_rest_quota.mark_rest_create_sent(store, OWNER, req1, now=1000.0)
    colab_rest_quota.mark_rest_create_outcome(store, OWNER, req1, state="no_runtimes", now=1032.0)

    # At t=1034 (2s after end, 34s after start): only retry_cooldown (until 1037) applies, NOT 1032+32=1064!
    with store.Session() as s:
        q_1034 = colab_rest_quota.evaluate_subject_quota_in_tx(
            s, OWNER, google_sub="sub-shared", gcp_project_key="proj-1", cfg=cfg, now=1034.0
        )
        assert q_1034["can_send_now"] is False
        assert q_1034["block_reason"] == "retry_cooldown"
        assert q_1034["next_ready_at"] == 1037.0

        # A second local account slot with DIFFERENT google_sub is NOT blocked by slot-a1's spacing!
        q_other = colab_rest_quota.evaluate_subject_quota_in_tx(
            s, OWNER, google_sub="sub-other", gcp_project_key="proj-1", cfg=cfg, now=1034.0
        )
        assert q_other["can_send_now"] is True

        # At t=1037.1: sub-shared is immediately ready!
        q_1037 = colab_rest_quota.evaluate_subject_quota_in_tx(
            s, OWNER, google_sub="sub-shared", gcp_project_key="proj-1", cfg=cfg, now=1037.1
        )
        assert q_1037["can_send_now"] is True

    # Progressive 429 cooldown: 1st=65s, 2nd=300s, 3rd=900s (long block!)
    t = 2000.0
    expected_cd = [65.0, 300.0, 900.0]
    for idx, exp_sec in enumerate(expected_cd):
        req = str(uuid.uuid4())
        r = colab_rest_quota.reserve_rest_create_slot(
            store, OWNER, request_id=req, lease_id=f"l429-{idx}", job_id="j1",
            account_id="slot-a1", google_sub="sub-shared", gcp_project_key="proj-1",
            spec_id="L4:SHAPE_STANDARD", now=t, cfg=cfg,
        )
        assert r["reserved"] is True
        cd = colab_rest_quota.mark_rest_create_rate_limited(store, OWNER, req, scope="user", now=t + 1.0)
        assert cd is not None
        assert cd["cooldown_seconds"] == exp_sec
        with store.Session() as s:
            # Shared google_sub (slot-a2) sees the exact same cooldown!
            q_shared = colab_rest_quota.evaluate_subject_quota_in_tx(
                s, OWNER, google_sub="sub-shared", gcp_project_key="proj-1", cfg=cfg, now=t + 2.0
            )
            assert q_shared["can_send_now"] is False
            assert q_shared["error_code"] == "COLAB_REST_RATE_LIMITED"
            assert q_shared["is_long_block"] is (exp_sec > 300.0)
            # Different google_sub on same project is unaffected by user-scoped 429!
            q_other = colab_rest_quota.evaluate_subject_quota_in_tx(
                s, OWNER, google_sub="sub-other", gcp_project_key="proj-1", cfg=cfg, now=t + 2.0
            )
            assert q_other["can_send_now"] is True
        t = cd["cooldown_until"] + 5.0

    # Project-scoped 429 cools down ALL users under the same gcp_project_key.
    req_proj = str(uuid.uuid4())
    colab_rest_quota.reserve_rest_create_slot(
        store, OWNER, request_id=req_proj, lease_id="lp", job_id="j1",
        account_id="slot-other", google_sub="sub-other", gcp_project_key="proj-1",
        spec_id="L4:SHAPE_STANDARD", now=t, cfg=cfg,
    )
    colab_rest_quota.mark_rest_create_rate_limited(store, OWNER, req_proj, scope="project", now=t + 1.0)
    with store.Session() as s:
        q_third = colab_rest_quota.evaluate_subject_quota_in_tx(
            s, OWNER, google_sub="sub-third", gcp_project_key="proj-1", cfg=cfg, now=t + 2.0
        )
        assert q_third["can_send_now"] is False
        assert q_third["block_reason"] == "rate_limited_project"
        assert q_third["active_cooldown_scope"] == "project"


def test_classify_rest_429_scope_distinguishes_project_vs_user():
    resp_proj = httpx.Response(
        429,
        json={
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "metadata": {"quota_limit": "CreateRuntimeRequestsPerMinutePerProject"},
                    }
                ],
            }
        },
    )
    resp_user_in_proj = httpx.Response(
        429,
        json={
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "metadata": {"quota_limit": "CreateRuntimeRequestsPerMinutePerProjectPerUser"},
                    }
                ],
            }
        },
    )
    resp_plain = httpx.Response(429, json={"error": {"code": 429, "message": "quota exceeded"}})
    assert colab_rest_quota.classify_rest_429_scope(resp_proj) == "project"
    assert colab_rest_quota.classify_rest_429_scope(resp_user_in_proj) == "user"
    assert colab_rest_quota.classify_rest_429_scope(resp_plain) == "user"


# ---------------------------------------------------------------------------
# 3. REST Retry Policy: Spec Lock, Budget Precedence, Multi-Account LRU, Error Codes
# ---------------------------------------------------------------------------


def test_rest_candidate_specs_strictly_locked_and_budget_precedence():
    store, repo = _make_store()
    # Configure CLI gpu_pool with multiple GPUs to prove REST ignores it.
    allocation_retry.save_allocation_retry_settings(
        store, OWNER, {"enabled": True, "gpu_pool": [SPEC_T4, SPEC_L4, SPEC_A100], "max_retries": 20}
    )
    rest_cfg = colab_rest_quota.save_rest_allocation_retry_settings(
        store, OWNER, {"enabled": True, "max_total_attempts": 8}
    )
    job = _seed_rest_job(repo, spec=SPEC_L4, max_allocation_attempts=15)
    assert allocation_retry.build_candidate_specs(store, OWNER, job, rest_cfg) == [SPEC_L4]
    # Per-job cap (15) cannot exceed global REST max_total_attempts (8).
    assert colab_rest_quota.effective_rest_max_attempts(job, rest_cfg) == 8

    job_smaller = _seed_rest_job(repo, spec=SPEC_L4, max_allocation_attempts=3)
    assert colab_rest_quota.effective_rest_max_attempts(job_smaller, rest_cfg) == 3

    rest_disabled = colab_rest_quota.save_rest_allocation_retry_settings(store, OWNER, {"enabled": False})
    assert colab_rest_quota.effective_rest_max_attempts(job_smaller, rest_disabled) == 1


def test_rest_retry_multi_account_lru_rotation_and_distinct_error_codes():
    store, repo = _make_store()
    clock = FakeClock(1_800_100_000.0)
    _seed_account(repo, "acc-a", "号A", google_sub="sub-a", cu_balance=60.0, cu_sampled_at=clock.now)
    _seed_account(repo, "acc-b", "号B", google_sub="sub-b", cu_balance=80.0, cu_sampled_at=clock.now)

    colab_rest_quota.save_rest_allocation_retry_settings(
        store,
        OWNER,
        {
            "enabled": True,
            "min_post_interval_seconds": 32,
            "retry_cooldown_seconds": 5,
            "max_total_attempts": 3,
            "max_attempts_per_account": 2,
            "enforce_local_window_limits": False,
        },
        now=clock.now,
    )

    job = _seed_rest_job(repo, spec=SPEC_L4, account_id=None, state="cleaning_up")
    job = repo.update("jobs", job["id"], {"account_id": "acc-a", "account_alias_snapshot": "号A"}, OWNER)

    # Record 1 NO_RUNTIMES on acc-a at t=now (so acc-a is cooling for 32s, while acc-b is fresh).
    req_a = str(uuid.uuid4())
    colab_rest_quota.reserve_rest_create_slot(
        store, OWNER, request_id=req_a, lease_id="la", job_id=job["id"],
        account_id="acc-a", google_sub="sub-a", gcp_project_key="123456789012",
        spec_id="L4:SHAPE_STANDARD", now=clock.now - 10.0,
    )
    colab_rest_quota.mark_rest_create_sent(store, OWNER, req_a, now=clock.now - 10.0)
    colab_rest_quota.mark_rest_create_outcome(store, OWNER, req_a, state="no_runtimes", now=clock.now - 1.0)

    # Attempt 1 fails with NO_RUNTIMES -> MUST immediately rotate to acc-b with 0s wait!
    deferred = allocation_retry.maybe_defer_allocation_retry(
        repo,
        job,
        None,
        clock.now,
        error_code="gpu_capacity_unavailable",
        error_message="NO_RUNTIMES",
    )
    assert deferred is not None
    assert deferred["state"] == "waiting_for_capacity"
    assert deferred["retry_target_account_id"] == "acc-b"
    assert deferred["retry_not_before_epoch"] == clock.now
    assert deferred["requested_spec"] == {"key": SPEC_L4}
    assert deferred["allocation_retry"]["total_attempts_used"] == 1

    # Record attempt 2 on acc-b -> fails with NO_RUNTIMES -> total=2 (<3), both cooling -> waits until earliest!
    req_b = str(uuid.uuid4())
    colab_rest_quota.reserve_rest_create_slot(
        store, OWNER, request_id=req_b, lease_id="lb", job_id=job["id"],
        account_id="acc-b", google_sub="sub-b", gcp_project_key="123456789012",
        spec_id="L4:SHAPE_STANDARD", now=clock.now,
    )
    colab_rest_quota.mark_rest_create_sent(store, OWNER, req_b, now=clock.now)
    colab_rest_quota.mark_rest_create_outcome(store, OWNER, req_b, state="no_runtimes", now=clock.now + 2.0)

    job2 = repo.update("jobs", job["id"], {"account_id": "acc-b", "account_alias_snapshot": "号B"}, OWNER)
    deferred2 = allocation_retry.maybe_defer_allocation_retry(
        repo,
        job2,
        None,
        clock.now + 2.0,
        error_code="gpu_capacity_unavailable",
        error_message="NO_RUNTIMES",
    )
    assert deferred2 is not None
    assert deferred2["retry_target_account_id"] == "acc-a"
    assert deferred2["retry_not_before_epoch"] == pytest.approx(clock.now - 10.0 + 32.0, abs=0.2)
    assert deferred2["allocation_retry"]["total_attempts_used"] == 2

    # Attempt 3 fails -> hits max_total_attempts=3 -> aborts with COLAB_REST_ATTEMPT_BUDGET_EXHAUSTED!
    req_c = str(uuid.uuid4())
    third = colab_rest_quota.reserve_rest_create_slot(
        store, OWNER, request_id=req_c, lease_id="lc", job_id=job["id"],
        account_id="acc-a", google_sub="sub-a", gcp_project_key="123456789012",
        spec_id="L4:SHAPE_STANDARD", now=clock.now + 29.0,
    )
    assert third["reserved"]
    colab_rest_quota.mark_rest_create_sent(store, OWNER, req_c, now=clock.now + 29.0)
    colab_rest_quota.mark_rest_create_outcome(store, OWNER, req_c, state="no_runtimes", now=clock.now + 30.0)
    job3 = repo.update("jobs", job["id"], {"account_id": "acc-a", "account_alias_snapshot": "号A"}, OWNER)
    aborted = allocation_retry.maybe_defer_allocation_retry(
        repo,
        job3,
        None,
        clock.now + 30.0,
        error_code="gpu_capacity_unavailable",
        error_message="NO_RUNTIMES",
    )
    assert aborted is None
    final_job = repo.get("jobs", job["id"], OWNER)
    assert final_job["error_code"] == "COLAB_REST_ATTEMPT_BUDGET_EXHAUSTED"
    assert final_job["allocation_retry"]["phase"] == "exhausted"


def test_rest_retry_long_429_vs_local_hard_quota_error_codes():
    store, repo = _make_store()
    now = 1_800_200_000.0
    _seed_account(repo, "acc-1", "单号", google_sub="sub-only", cu_balance=40.0, cu_sampled_at=now)
    colab_rest_quota.save_rest_allocation_retry_settings(
        store,
        OWNER,
        {"enabled": True, "max_total_attempts": 10, "max_attempts_per_account": 10},
        now=now,
    )

    # Trigger 3 consecutive user 429s -> 3rd gets 900s (>300s long cooldown) -> early stop with COLAB_REST_RATE_LIMITED.
    t = now - 600.0
    for idx in range(3):
        req = str(uuid.uuid4())
        colab_rest_quota.reserve_rest_create_slot(
            store, OWNER, request_id=req, lease_id=f"lr{idx}", job_id="j-rl",
            account_id="acc-1", google_sub="sub-only", gcp_project_key="123456789012",
            spec_id="L4:SHAPE_STANDARD", now=t,
        )
        cd = colab_rest_quota.mark_rest_create_rate_limited(store, OWNER, req, scope="user", now=t + 1.0)
        t = cd["cooldown_until"] + 2.0 if idx < 2 else t + 2.0

    job_rl = _seed_rest_job(repo, spec=SPEC_L4, account_id="acc-1", state="cleaning_up")
    res_rl = allocation_retry.maybe_defer_allocation_retry(
        repo,
        job_rl,
        None,
        t,
        error_code="COLAB_REST_RATE_LIMITED",
        error_message="429",
        error_details={"http_status": 429, "rate_limit_scope": "user"},
    )
    assert res_rl is None
    saved_rl = repo.get("jobs", job_rl["id"], OWNER)
    assert saved_rl["error_code"] == "COLAB_REST_RATE_LIMITED"
    assert saved_rl["allocation_retry"]["earliest_recovery_at"] is not None

    # Now test local hard 4h quota exhaustion with a fresh account.
    _seed_account(repo, "acc-2", "号2", google_sub="sub-q2", cu_balance=40.0, cu_sampled_at=now)
    colab_rest_quota.save_rest_allocation_retry_settings(
        store,
        OWNER,
        {
            "enabled": True,
            "max_total_attempts": 10,
            "max_attempts_per_account": 10,
            "enforce_local_window_limits": True,
            "local_window_count_mode": "succeeded_only",
            "quota_per_user_per_4hours": 1,
        },
        now=now,
    )
    req_s = str(uuid.uuid4())
    colab_rest_quota.reserve_rest_create_slot(
        store, OWNER, request_id=req_s, lease_id="ls1", job_id="j-prev",
        account_id="acc-2", google_sub="sub-q2", gcp_project_key="123456789012",
        spec_id="L4:SHAPE_STANDARD", now=now - 100.0,
    )
    colab_rest_quota.mark_rest_create_outcome(store, OWNER, req_s, state="succeeded", now=now - 60.0)

    job_q = _seed_rest_job(repo, spec=SPEC_L4, account_id="acc-2", state="cleaning_up")
    res_q = allocation_retry.maybe_defer_allocation_retry(
        repo,
        job_q,
        None,
        now,
        error_code="gpu_capacity_unavailable",
        error_message="NO_RUNTIMES",
    )
    assert res_q is None
    saved_q = repo.get("jobs", job_q["id"], OWNER)
    assert saved_q["error_code"] == "COLAB_REST_QUOTA_EXHAUSTED"


# ---------------------------------------------------------------------------
# 4. Cross-Channel 409 Guard, CF/SSH Parity, & Auto-Recovery CLI Fallback
# ---------------------------------------------------------------------------


def test_cross_channel_existing_session_conflict_and_api_key_reuse(monkeypatch):
    _setup_native_env(monkeypatch, mode=SSH)
    store, repo = _make_store()
    now = time.time()
    _seed_account(repo, "acc-1", "主号", cu_balance=50.0, cu_sampled_at=now)

    # Start a CLI native session.
    def _fresh_sample(r, o, a, src, **kw):
        data = {"balance": 50.0, "sampled_at": time.time(), "error": None}
        with ccu.transaction(r, o) as session:
            ccu.setting(session, ccu._snapshot_key(o, a), data, o)
        return data

    monkeypatch.setattr(ccu, "sample_and_record", _fresh_sample)
    cli_job = native.admit(
        repo, OWNER, {"account_id": "acc-1", "spec": {"key": SPEC_L4}}, "idem-cli-1"
    )
    assert cli_job["allocation_channel"] == "colab_cli"

    # Explicit REST start while CLI session is running MUST fail with 409 NATIVE_ACTIVE!
    with pytest.raises(APIError) as exc_info:
        native.admit(
            repo,
            OWNER,
            {"account_id": "acc-1", "allocation_channel": "colab_rest", "spec": {"key": SPEC_L4}},
            "idem-rest-conflict",
        )
    assert exc_info.value.code == "NATIVE_ACTIVE"
    assert exc_info.value.status == 409
    assert "Colab CLI" in exc_info.value.message

    # Native API Key without explicit allocation_channel MAY reuse the running session.
    reused = native.admit(
        repo,
        OWNER,
        {"account_id": "acc-1", "spec": {"key": SPEC_L4}},
        "idem-apikey-reuse",
        api_key_id="nk-1",
    )
    assert reused["id"] == cli_job["id"]

    # Native API Key WITH explicit mismatched allocation_channel MUST reject with 409 NATIVE_ACTIVE.
    with pytest.raises(APIError) as exc_api_mismatch:
        native.admit(
            repo,
            OWNER,
            {"account_id": "acc-1", "allocation_channel": "colab_rest", "spec": {"key": SPEC_L4}},
            "idem-apikey-mismatch",
            api_key_id="nk-1",
        )
    assert exc_api_mismatch.value.code == "NATIVE_ACTIVE"

    # Standby retry with mismatched channel MUST also reject with 409 NATIVE_ACTIVE.
    live_lease = {
        "id": "lease-sb",
        "state": "idle",
        "native_ready": False,
        "allocation_channel": "colab_rest",
        "idle_deadline_at": now + 600,
    }
    live_inst = {
        "id": "inst-sb",
        "state": "retained_idle",
        "account_id": "acc-1",
        "native_bootstrap_failed": True,
        "allocation_channel": "colab_rest",
        "runtime_spec_requested": {"key": SPEC_L4},
        "idle_deadline_at": now + 600,
    }
    with pytest.raises(APIError) as exc_sb:
        native_admission.evaluate_standby_retry_candidate(
            live_lease, live_inst, {"key": SPEC_L4}, account="acc-1", now=now, requested_channel="colab_cli"
        )
    assert exc_sb.value.code == "NATIVE_ACTIVE"
    assert "官方 REST API" in exc_sb.value.message


def test_cloudflare_mode_rest_enforces_live_cli_cu_and_rest_admission(monkeypatch):
    """P1-4: REST channel under Cloudflare mode MUST run unified live CLI + CU > 0 + colab_rest + quota checks."""
    _setup_native_env(monkeypatch, mode=CLOUDFLARE)
    store, repo = _make_store()
    now = time.time()
    # Account with 0 CU balance & valid REST cred -> MUST be rejected even in Cloudflare mode!
    _seed_account(repo, "acc-zero", "零CU号", cu_balance=0.0, cu_sampled_at=now)
    sampled_calls: list[str] = []

    def fake_sample(r, o, a, src, **kw):
        sampled_calls.append(f"{a}:{src}")
        bal = 0.0 if a == "acc-zero" else 42.0
        data = {"balance": bal, "sampled_at": time.time(), "error": None}
        with ccu.transaction(r, o) as session:
            ccu.setting(session, ccu._snapshot_key(o, a), data, o)
        return data

    monkeypatch.setattr(ccu, "sample_and_record", fake_sample)

    with pytest.raises(APIError) as exc_zero:
        native.admit(
            repo,
            OWNER,
            {"account_id": "acc-zero", "allocation_channel": "colab_rest", "spec": {"key": SPEC_L4}},
            "idem-cf-zero",
        )
    assert exc_zero.value.code == "NATIVE_SSH_CU_REQUIRED"
    assert any(c.startswith("acc-zero:native_rest_admission") for c in sampled_calls)

    # Account with positive CU but NO colab_rest credential -> MUST reject with ACCOUNT_COLAB_REST_NOT_CONNECTED.
    _seed_account(repo, "acc-no-rest", "无REST号", with_rest=False, cu_balance=42.0, cu_sampled_at=now)
    with pytest.raises(APIError) as exc_no_rest:
        native.admit(
            repo,
            OWNER,
            {"account_id": "acc-no-rest", "allocation_channel": "colab_rest", "spec": {"key": SPEC_L4}},
            "idem-cf-norest",
        )
    assert exc_no_rest.value.code == "ACCOUNT_COLAB_REST_NOT_CONNECTED"

    # Account with healthy CLI + positive CU + healthy colab_rest -> admitted and live-verified in scheduler!
    _seed_account(repo, "acc-ok", "正常REST号", cu_balance=42.0, cu_sampled_at=now)
    job = native.admit(
        repo,
        OWNER,
        {"account_id": "acc-ok", "allocation_channel": "colab_rest", "spec": {"key": SPEC_L4}},
        "idem-cf-ok",
    )
    assert job["allocation_channel"] == "colab_rest"
    assert job["execution_policy"]["native_connection_mode"] == CLOUDFLARE

    # Drive scheduler through waiting_for_capacity -> allocating and verify live admission ran & lease got allocation_channel.
    sampled_calls.clear()

    def _cf_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1beta/runtimespecs":
            return httpx.Response(200, json={"runtimeSpecs": [{"key": SPEC_L4, "eligible": True}]})
        raise AssertionError(f"unexpected {request.method} {request.url}")

    class _CfGoogle:
        def _credential(self, purpose: str, account_id: str | None = None):
            return next(
                (r for r in repo.list("credentials", OWNER) if r.get("purpose") == purpose and r.get("account_id") == account_id),
                None,
            )

        def access_token(self, purpose: str, *, refresh_mode=None, failed_token=None):
            return "cf-rest-tok"

    sched = Scheduler(
        repo,
        provider_factory=lambda j: GoogleColabProvider(
            repo,
            OWNER,
            account_id=j.get("account_id"),
            allocation_channel="colab_rest",
            client=httpx.Client(transport=httpx.MockTransport(_cf_handler)),
            google=_CfGoogle(),
        ),
        executor_factory=lambda j: MockGPUExecutor(),
        config=GpuConfig(enabled=True, real_enabled=True, create_retries=0),
    )
    for _ in range(3):
        sched.tick()
    progressed = repo.get("jobs", job["id"], OWNER)
    assert progressed["state"] == "allocating"
    assert progressed["native_ssh_verified_account"] == "acc-ok"
    assert any(c.startswith("acc-ok:native_rest_admission") for c in sampled_calls)


def test_auto_recovery_always_falls_back_to_colab_cli(monkeypatch):
    """Decision C: L3 auto-recovery successor jobs MUST explicitly write allocation_channel='colab_cli'."""
    _setup_native_env(monkeypatch, mode=SSH)
    store, repo = _make_store()
    now = time.time()
    _seed_account(repo, "acc-1", "主号", cu_balance=50.0, cu_sampled_at=now)

    plan = {
        "plan_id": "rec-test-1",
        "recovery_group_id": "rec-test-1",
        "owner_id": OWNER,
        "pool": "native",
        "account_id": "acc-1",
        "requested_spec": SPEC_L4,
        "retain_idle_minutes": 15,
        "hard_deadline_at": now + 3600,
        "rounds_used": 0,
        "backoff_attempt": 0,
        "dispatch_seq": 0,
        "source_instance_id": "inst-old-rest",
        "was_busy": False,
        "orig_idle_deadline_at": now + 1800,
        "native_snapshot": {
            "native_connection_mode": SSH,
            "model_storage": {"model_storage_mode": "local"},
        },
    }
    monkeypatch.setattr(native_admission, "recheck_live", lambda *a, **kw: {"balance": 50.0, "sampled_at": now})
    with repo.store.dispatch_lock():
        succ_job = recovery._dispatch_native_locked(
            repo, OWNER, plan, now, verified_accounts={"acc-1": now}
        )
    assert succ_job["allocation_channel"] == "colab_cli"
    assert succ_job["execution_policy"]["allocation_channel"] == "colab_cli"


# ---------------------------------------------------------------------------
# 5. HTTP API Contracts (§6.1)
# ---------------------------------------------------------------------------


def _build_test_client(store: Store, repo: Repository) -> TestClient:
    app = FastAPI()
    app.state.store = store
    app.state.repo = repo
    app.include_router(compute_routes.router)
    app.include_router(native_routes.router)
    app.include_router(account_routes.router)
    user = {"id": OWNER, "role": "admin"}
    app.dependency_overrides[compute_routes.current_user] = lambda: user
    app.dependency_overrides[compute_routes.get_store] = lambda: store
    app.dependency_overrides[native_routes.current_user] = lambda: user
    app.dependency_overrides[account_routes.get_current_user_for_tests] = lambda: user

    @app.exception_handler(APIError)
    async def _handle_api_error(request, exc: APIError):
        from app.common import envelope
        from fastapi.responses import JSONResponse

        return JSONResponse(
            envelope(error={"code": exc.code, "message": exc.message, "retryable": exc.retryable, **({"detail": exc.detail} if exc.detail else {})}),
            status_code=exc.status,
        )

    return TestClient(app)


def test_http_routes_rest_settings_quota_accounts_and_native_start_status(monkeypatch):
    _setup_native_env(monkeypatch, mode=SSH)
    store, repo = _make_store()
    now = time.time()
    _seed_account(repo, "acc-1", "号1", google_sub="sub-1", gcp_client_id="111222333-a.apps.googleusercontent.com", cu_balance=50.0, cu_sampled_at=now)
    _seed_account(repo, "acc-2", "号2", google_sub="sub-1", gcp_client_id="111222333-a.apps.googleusercontent.com", cu_balance=30.0, cu_sampled_at=now)
    _seed_account(repo, "acc-3", "纯CLI号", google_sub="sub-3", with_rest=False, cu_balance=20.0, cu_sampled_at=now)

    # Record 1 succeeded event on sub-1.
    req = str(uuid.uuid4())
    colab_rest_quota.reserve_rest_create_slot(
        store, OWNER, request_id=req, lease_id="l1", job_id="j1",
        account_id="acc-1", google_sub="sub-1", gcp_project_key="111222333",
        spec_id="L4:SHAPE_STANDARD", now=now - 100.0,
    )
    colab_rest_quota.mark_rest_create_outcome(store, OWNER, req, state="succeeded", now=now - 70.0)

    client = _build_test_client(store, repo)

    # 1. GET/PUT /api/gpu/settings/allocation-retry-rest (independent from CLI settings)
    r_get = client.get("/api/gpu/settings/allocation-retry-rest")
    assert r_get.status_code == 200
    d_get = r_get.json()["data"]
    assert d_get["enabled"] is False
    assert d_get["min_post_interval_seconds"] == 32
    assert d_get["enforce_local_window_limits"] is False

    r_put = client.put(
        "/api/gpu/settings/allocation-retry-rest",
        json={
            "enabled": True,
            "min_post_interval_seconds": 40,
            "retry_cooldown_seconds": 8,
            "max_total_attempts": 12,
            "max_attempts_per_account": 5,
            "enforce_local_window_limits": True,
            "local_window_count_mode": "all_attempts",
        },
    )
    assert r_put.status_code == 200
    d_put = r_put.json()["data"]
    assert d_put["enabled"] is True
    assert d_put["min_post_interval_seconds"] == 40
    assert d_put["max_total_attempts"] == 12
    assert d_put["local_window_count_mode"] == "all_attempts"
    # CLI settings remain untouched!
    assert allocation_retry.allocation_retry_settings(store, OWNER)["enabled"] is False

    # Invalid settings rejected with 422
    r_bad = client.put("/api/gpu/settings/allocation-retry-rest", json={"min_post_interval_seconds": 5})
    assert r_bad.status_code == 422

    # 2. GET /api/gpu/compute/rest-quota
    r_quota = client.get("/api/gpu/compute/rest-quota")
    assert r_quota.status_code == 200
    q_data = r_quota.json()["data"]
    assert q_data["summary"]["bound_accounts"] == 2
    assert q_data["summary"]["distinct_google_subs"] == 1
    assert q_data["summary"]["window_4h_succeeded"] == 1
    assert q_data["summary"]["window_4h_attempts"] == 1
    assert len(q_data["projects"]) == 1
    assert q_data["projects"][0]["gcp_project_key"] == "111222333"
    acct1_q = next(a for a in q_data["accounts"] if a["account_id"] == "acc-1")
    assert acct1_q["shared_account_ids"] == ["acc-1", "acc-2"]
    assert acct1_q["rest_quota"]["window_4h_succeeded"] == 1

    # 3. GET /api/gpu/accounts includes rest_quota snapshot
    r_accts = client.get("/api/gpu/accounts")
    assert r_accts.status_code == 200
    accts_by_id = {a["account_id"]: a for a in r_accts.json()["data"]}
    assert accts_by_id["acc-1"]["rest_quota"]["window_4h_succeeded"] == 1
    assert accts_by_id["acc-1"]["authorization"]["colab_rest"]["rest_quota"]["window_4h_succeeded"] == 1
    assert accts_by_id["acc-3"]["rest_quota"] is None

    # 4. POST /api/gpu/native/start with allocation_channel="colab_rest" & invalid value rejection
    r_inv = client.post(
        "/api/gpu/native/start",
        headers={"Idempotency-Key": "idem-bad-ch"},
        json={"account_id": "acc-1", "allocation_channel": "bogus", "spec": {"key": SPEC_L4}},
    )
    assert r_inv.status_code == 422

    def _fresh_sample_http(r, o, a, src, **kw):
        data = {"balance": 50.0, "sampled_at": time.time(), "error": None}
        with ccu.transaction(r, o) as session:
            ccu.setting(session, ccu._snapshot_key(o, a), data, o)
        return data

    monkeypatch.setattr(ccu, "sample_and_record", _fresh_sample_http)
    r_start = client.post(
        "/api/gpu/native/start",
        headers={"Idempotency-Key": "idem-rest-start-1"},
        json={"account_id": "acc-1", "allocation_channel": "colab_rest", "spec": {"key": SPEC_L4}},
    )
    assert r_start.status_code == 202
    assert r_start.json()["data"]["allocation_channel"] == "colab_rest"

    # 5. GET /api/gpu/native/status exposes allocation_channel & rest_quota_summary
    r_status = client.get("/api/gpu/native/status")
    assert r_status.status_code == 200
    st_data = r_status.json()["data"]
    assert st_data["allocation_channel"] == "colab_rest"
    assert st_data["rest_quota_summary"]["bound_accounts"] == 2
    assert st_data["rest_quota_summary"]["window_4h_succeeded"] == 1
    assert st_data["rest_quota_summary"]["retry_enabled"] is True


def test_rest_service_disabled_403_and_end_to_end_scheduler_rotation(monkeypatch):
    """Verify 403 SERVICE_DISABLED aborts with COLAB_REST_API_DISABLED + activation_url, and
    end-to-end REST scheduler rotates from acc-a (NO_RUNTIMES) immediately to acc-b (SUCCESS).
    """
    _setup_native_env(monkeypatch, mode=SSH)
    store, repo = _make_store()
    now = time.time()
    _seed_account(repo, "acc-a", "号A", google_sub="sub-a", cu_balance=60.0, cu_sampled_at=now)
    _seed_account(repo, "acc-b", "号B", google_sub="sub-b", cu_balance=55.0, cu_sampled_at=now)

    # 1. Test 403 SERVICE_DISABLED classification in GoogleColabProvider.create
    job_403 = _seed_rest_job(repo, account_id="acc-a")
    req_403 = str(uuid.uuid4())
    repo.create(
        "leases",
        OWNER,
        {
            "owner_job_id": job_403["id"],
            "provider": "colab",
            "allocation_channel": "colab_rest",
            "account_id": "acc-a",
            "request_id": req_403,
            "runtime_id": "studio-rest403",
            "state": "creating",
            "create_attempts": 1,
        },
    )

    def handler_403(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={
                "error": {
                    "code": 403,
                    "status": "PERMISSION_DENIED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                            "reason": "SERVICE_DISABLED",
                            "metadata": {
                                "service": "colaboratory.googleapis.com",
                                "activationUrl": "https://console.developers.google.com/apis/api/colaboratory.googleapis.com/overview?project=123456789012",
                            },
                        }
                    ],
                }
            },
        )

    class _StaticGoogle:
        def _credential(self, purpose: str, account_id: str | None = None):
            return next(
                (r for r in repo.list("credentials", OWNER) if r.get("purpose") == purpose and r.get("account_id") == account_id),
                None,
            )

        def access_token(self, purpose: str, *, refresh_mode=None, failed_token=None):
            return "rest-tok"

    with httpx.Client(transport=httpx.MockTransport(handler_403)) as client_403:
        provider_403 = GoogleColabProvider(
            repo, OWNER, account_id="acc-a", allocation_channel=ALLOCATION_CHANNEL_REST,
            client=client_403, google=_StaticGoogle(),
        )
        with pytest.raises(ColabError) as exc_403:
            provider_403.create({"key": SPEC_L4, "eligible": True}, req_403, job_403["id"], "studio-rest403")
        assert exc_403.value.error_code == "COLAB_REST_API_DISABLED"
        assert "colaboratory.googleapis.com" in (exc_403.value.to_diagnostics().get("activation_url") or "")

    # 2. End-to-end scheduler test: acc-a gets NO_RUNTIMES -> immediately rotates to acc-b -> succeeds!
    store2, repo2 = _make_store()
    now2 = time.time()
    _seed_account(repo2, "acc-a", "号A", google_sub="sub-a", cu_balance=80.0, cu_sampled_at=now2)
    _seed_account(repo2, "acc-b", "号B", google_sub="sub-b", cu_balance=50.0, cu_sampled_at=now2)
    colab_rest_quota.save_rest_allocation_retry_settings(
        store2,
        OWNER,
        {"enabled": True, "min_post_interval_seconds": 32, "retry_cooldown_seconds": 5, "max_total_attempts": 5},
        now=now2,
    )
    monkeypatch.setattr(
        ccu,
        "sample_and_record",
        lambda r, o, a, src, **kw: (
            ccu.setting(s, ccu._snapshot_key(o, a), {"balance": 80.0 if a == "acc-a" else 50.0, "sampled_at": time.time(), "error": None}, o)
            if False
            else {"balance": 80.0 if a == "acc-a" else 50.0, "sampled_at": time.time(), "error": None}
        ),
    )

    def _fresh_sample(r, o, a, src, **kw):
        data = {"balance": 80.0 if a == "acc-a" else 50.0, "sampled_at": time.time(), "error": None}
        with ccu.transaction(r, o) as session:
            ccu.setting(session, ccu._snapshot_key(o, a), data, o)
        return data

    monkeypatch.setattr(ccu, "sample_and_record", _fresh_sample)

    post_accounts: list[str] = []

    def make_provider(j):
        acct = j.get("account_id")

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and request.url.path == "/v1beta/runtimespecs":
                return httpx.Response(200, json={"runtimeSpecs": [{"key": SPEC_L4, "eligible": True}]})
            if request.method == "POST" and request.url.path == "/v1beta/runtimes":
                post_accounts.append(str(acct))
                rid = request.url.params["runtimeId"]
                if acct == "acc-a":
                    return httpx.Response(
                        200,
                        json={
                            "name": f"operations/fail-{rid}",
                            "done": True,
                            "error": {
                                "code": 8,
                                "details": [
                                    {
                                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                                        "reason": "NO_RUNTIMES",
                                    }
                                ],
                            },
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "name": f"operations/ok-{rid}",
                        "done": True,
                        "response": {
                            "name": f"runtimes/{rid}",
                            "runtimeSpec": SPEC_L4,
                            "connectionInfo": {
                                "url": "https://8080-gpu-l4-s-ok.prod.r.colab.dev",
                                "token": "tok-ok",
                                "expireTime": "2099-01-01T00:00:00Z",
                            },
                        },
                    },
                )
            if request.method == "GET" and request.url.path.startswith("/v1/operations/"):
                op_name = request.url.path.removeprefix("/v1/")
                if "fail-" in op_name:
                    return httpx.Response(200, json={"name": op_name, "done": True, "error": {"code": 8, "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "NO_RUNTIMES"}]}})
                return httpx.Response(200, json={"name": op_name, "done": True})
            if request.method == "GET" and request.url.path.startswith("/v1beta/runtimes/"):
                if acct == "acc-a":
                    return httpx.Response(404, json={})
                return httpx.Response(
                    200,
                    json={
                        "name": request.url.path.removeprefix("/v1beta/"),
                        "runtimeSpec": SPEC_L4,
                        "connectionInfo": {
                            "url": "https://8080-gpu-l4-s-ok.prod.r.colab.dev",
                            "token": "tok-ok",
                            "expireTime": "2099-01-01T00:00:00Z",
                        },
                    },
                )
            raise AssertionError(f"unexpected {request.method} {request.url}")

        class _G:
            def _credential(self, purpose: str, account_id: str | None = None):
                return next(
                    (r for r in repo2.list("credentials", OWNER) if r.get("purpose") == purpose and r.get("account_id") == account_id),
                    None,
                )

            def access_token(self, purpose: str, *, refresh_mode=None, failed_token=None):
                return f"tok-{acct}"

        return GoogleColabProvider(
            repo2,
            OWNER,
            account_id=acct,
            allocation_channel=ALLOCATION_CHANNEL_REST,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            google=_G(),
        )

    job = native.admit(
        repo2,
        OWNER,
        {"allocation_channel": "colab_rest", "spec": {"key": SPEC_L4}},
        "idem-e2e-rest-1",
    )
    sched = Scheduler(
        repo2,
        provider_factory=make_provider,
        executor_factory=lambda j: MockGPUExecutor(),
        config=GpuConfig(enabled=True, real_enabled=True, create_retries=0),
    )
    for _ in range(18):
        sched.tick()
        cur = repo2.get("jobs", job["id"], OWNER)
        if cur["state"] in {"loading", "running", "failed"}:
            break

    final = repo2.get("jobs", job["id"], OWNER)
    assert final["state"] in {"loading", "running"}
    assert final["account_id"] == "acc-b"
    assert post_accounts == ["acc-a", "acc-b"]
    with store2.Session() as s:
        events = sorted(
            s.scalars(select(ColabRestQuotaEventRow).where(ColabRestQuotaEventRow.owner_id == OWNER)).all(),
            key=lambda r: r.reserved_at_epoch,
        )
        assert [e.state for e in events] == ["no_runtimes", "succeeded"]
        assert [e.account_id for e in events] == ["acc-a", "acc-b"]

