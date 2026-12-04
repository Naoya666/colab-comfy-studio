from __future__ import annotations

from pathlib import Path

import pytest
from app.common import APIError
from app.db import Store
from app.gpu import allocation_retry, ccu, recovery
from app.gpu.account_selection import (
    RESERVED_ACCOUNT_ALIAS_LIST,
    STRATEGY_IDLE_FIRST,
    STRATEGY_MAX_BALANCE,
    STRATEGY_ROUND_ROBIN,
    STRATEGY_SMART,
)
from app.gpu.accounts import AccountService
from app.gpu.instances import POOL_CREATION, InstanceService
from app.gpu.model_transfer_colab import _select_colab_account
from app.gpu.repository import Repository
from app.job_schemas import Policy, normalize_policy

L4 = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
A100 = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}


@pytest.fixture
def env(tmp_path: Path):
    store = Store(f"sqlite:///{tmp_path / 'strategy.sqlite'}")
    repo = Repository(store)
    owner = "owner-strat"
    return store, repo, owner


def _add_account(repo: Repository, owner: str, aid: str, alias: str, balance: float | None = None):
    row = repo.create(
        "accounts",
        owner,
        {
            "account_id": aid,
            "alias": alias,
            "provider": "colab",
            "connected": True,
            "enabled": True,
            "allow_allocation": True,
            "colab_auth_state": "healthy",
            "drive_auth_state": "healthy",
        },
        record_id=aid,
    )
    if balance is not None:
        ccu.sample_and_record(repo, owner, aid, "tick", now=100.0, sampler=lambda *_: {"balance": balance})
    return row


def _add_active_instance(repo: Repository, owner: str, aid: str, inst_id: str, *, pool: str = POOL_CREATION, state: str = "busy"):
    return repo.create(
        "instances",
        owner,
        {
            "account_id": aid,
            "provider": "colab",
            "instance_pool": pool,
            "state": state,
            "current_job_id": f"job-for-{inst_id}" if state == "busy" else None,
            "runtime_deleted": False,
            "runtime_spec_requested": {"key": L4},
            "runtime_spec_reported": {"key": L4},
        },
        record_id=inst_id,
    )


def _job(owner: str, job_id: str, strategy: str, *, reuse_action: str = "new", pool: str = POOL_CREATION, **extra):
    return {
        "id": job_id,
        "owner_id": owner,
        "project_id": "proj-1",
        "provider": "colab",
        "instance_pool": pool,
        "auto_select_account": True,
        "account_selection_strategy": strategy,
        "requested_spec": {"key": L4},
        "initial_requested_spec": {"key": L4},
        "snapshot": {"manifest": {"compute_spec": L4}},
        "execution_policy": {
            "provider": "colab",
            "account_id": None,
            "account_selection_strategy": strategy,
            "reuse_action": reuse_action,
            "lifecycle": "smart",
            "retain_idle_minutes": 15,
        },
        **extra,
    }


def test_reserved_account_aliases_rejected_on_create_and_rename(env):
    _store, repo, owner = env
    svc = AccountService(repo, owner)
    for reserved in RESERVED_ACCOUNT_ALIAS_LIST:
        with pytest.raises(APIError) as exc:
            svc.create({"alias": reserved})
        assert exc.value.code == "VALIDATION_ERROR"
        assert exc.value.status == 422

    created = svc.create({"alias": "Pro主力号"})
    for reserved in RESERVED_ACCOUNT_ALIAS_LIST:
        with pytest.raises(APIError) as exc:
            svc.update(created["account_id"], {"alias": f"  {reserved}  "})
        assert exc.value.code == "VALIDATION_ERROR"
        assert exc.value.status == 422


def test_policy_schema_accepts_all_four_strategies_and_rejects_invalid():
    for strat in (STRATEGY_SMART, STRATEGY_ROUND_ROBIN, STRATEGY_MAX_BALANCE, STRATEGY_IDLE_FIRST):
        p = normalize_policy({"provider": "colab", "account_id": None, "account_selection_strategy": strat})
        assert p["account_selection_strategy"] == strat
    with pytest.raises(Exception):
        Policy.model_validate({"provider": "colab", "account_selection_strategy": "invalid_mode"})


def test_smart_strategy_prefers_idle_highest_balance_then_fewest_active_highest_balance(env):
    _store, repo, owner = env
    _add_account(repo, owner, "acc-a", "A号", balance=200.0)
    _add_account(repo, owner, "acc-b", "B号", balance=160.0)
    _add_account(repo, owner, "acc-c", "C号", balance=90.0)

    service = InstanceService(repo, clock=lambda: 200.0)

    # All idle -> picks highest balance (acc-a: 200)
    inst1 = service.allocate(_job(owner, "j1", STRATEGY_SMART))
    assert inst1["account_id"] == "acc-a"

    # Now acc-a has 1 active instance, acc-b (160) & acc-c (90) are idle -> picks acc-b
    inst2 = service.allocate(_job(owner, "j2", STRATEGY_SMART))
    assert inst2["account_id"] == "acc-b"

    # Now acc-a (1), acc-b (1), acc-c (0) -> picks idle acc-c
    inst3 = service.allocate(_job(owner, "j3", STRATEGY_SMART))
    assert inst3["account_id"] == "acc-c"

    # Now all have 1 active instance -> picks fewest active (1) with highest balance (acc-a: 200)
    inst4 = service.allocate(_job(owner, "j4", STRATEGY_SMART))
    assert inst4["account_id"] == "acc-a"


def test_max_balance_strictly_locks_single_highest_balance_account_even_when_busy(env):
    _store, repo, owner = env
    _add_account(repo, owner, "acc-high", "高余额号", balance=195.0)
    _add_account(repo, owner, "acc-low", "低余额号", balance=80.0)
    # Put an active busy instance on acc-high; acc-low is completely idle.
    _add_active_instance(repo, owner, "acc-high", "inst-high-1", state="busy")
    # Put a reusable idle instance on acc-low to prove max_balance refuses lower-balance reuse!
    lease_low = repo.create(
        "leases",
        owner,
        {"account_id": "acc-low", "instance_id": "inst-low-idle", "state": "idle", "handle": {"ready": True}, "deadline_epoch": 9999.0},
        record_id="lease-low-idle",
    )
    repo.create(
        "instances",
        owner,
        {
            "account_id": "acc-low",
            "provider": "colab",
            "instance_pool": POOL_CREATION,
            "state": "retained_idle",
            "lease_id": lease_low["id"],
            "current_job_id": None,
            "runtime_deleted": False,
            "runtime_spec_requested": {"key": L4},
            "runtime_spec_reported": {"key": L4},
            "idle_deadline_at": 9999.0,
        },
        record_id="inst-low-idle",
    )

    service = InstanceService(repo, clock=lambda: 200.0)

    # Preview with max_balance must NOT offer acc-low's idle instance (only acc-high participates).
    preview = service.preview_creation_reuse(
        owner,
        project_id="proj-1",
        provider="colab",
        manifest={"compute_spec": L4},
        creation_fingerprint=None,
        selected_spec=L4,
        account_id=None,
        account_selection_strategy=STRATEGY_MAX_BALANCE,
        instance_id=None,
        lifecycle="smart",
        retain_idle_minutes=15,
    )
    assert preview["target_instance"] is not None
    assert preview["target_instance"]["account_id"] == "acc-high"

    # Allocating with max_balance strictly picks acc-high even though acc-high is busy and acc-low is idle.
    allocated = service.allocate(_job(owner, "j-max-1", STRATEGY_MAX_BALANCE, reuse_action="auto"))
    assert allocated["account_id"] == "acc-high"
    assert allocated["selection_reason"] == STRATEGY_MAX_BALANCE


def test_idle_first_picks_idle_accounts_with_round_robin(env):
    _store, repo, owner = env
    _add_account(repo, owner, "acc-1", "一盘", balance=200.0)
    _add_account(repo, owner, "acc-2", "二盘", balance=50.0)
    _add_account(repo, owner, "acc-3", "三盘", balance=10.0)
    # Mark acc-1 busy so acc-2 and acc-3 are the idle pool.
    _add_active_instance(repo, owner, "acc-1", "inst-1-busy", state="busy")

    service = InstanceService(repo, clock=lambda: 200.0)

    # First pick among idle [acc-2, acc-3] -> acc-2; release it so both stay idle and verify round-robin hits acc-3!
    first = service.allocate(_job(owner, "j-idle-1", STRATEGY_IDLE_FIRST))
    assert first["account_id"] == "acc-2"
    repo.update("instances", first["id"], {"state": "deleted", "runtime_deleted": True}, owner)

    second = service.allocate(_job(owner, "j-idle-2", STRATEGY_IDLE_FIRST))
    assert second["account_id"] == "acc-3"
    repo.update("instances", second["id"], {"state": "deleted", "runtime_deleted": True}, owner)

    third = service.allocate(_job(owner, "j-idle-3", STRATEGY_IDLE_FIRST))
    assert third["account_id"] == "acc-2"


def test_round_robin_rotates_regardless_of_balance(env):
    _store, repo, owner = env
    _add_account(repo, owner, "acc-1", "一盘", balance=10.0)
    _add_account(repo, owner, "acc-2", "二盘", balance=200.0)
    service = InstanceService(repo, clock=lambda: 200.0)

    first = service.allocate(_job(owner, "j-rr-1", STRATEGY_ROUND_ROBIN))
    second = service.allocate(_job(owner, "j-rr-2", STRATEGY_ROUND_ROBIN))
    assert {first["account_id"], second["account_id"]} == {"acc-1", "acc-2"}
    assert first["account_id"] != second["account_id"]


def test_allocation_retry_max_balance_never_switches_account_and_aborts_on_account_fatal(env):
    store, repo, owner = env
    _add_account(repo, owner, "acc-high", "高余额号", balance=190.0)
    _add_account(repo, owner, "acc-low", "低余额号", balance=100.0)
    allocation_retry.save_allocation_retry_settings(
        store,
        owner,
        {"enabled": True, "gpu_pool": [L4, A100], "retry_interval_seconds": 10, "max_retries": 5},
    )

    # 1) Retryable capacity error on acc-high -> retries ONLY acc-high (never switches to acc-low)
    job_row = repo.create(
        "jobs",
        owner,
        {
            **_job(owner, "job-retry-max", STRATEGY_MAX_BALANCE, reuse_action="auto"),
            "state": "cleaning_up",
            "account_id": "acc-high",
            "account_alias_snapshot": "高余额号",
            "error_code": "gpu_capacity_unavailable",
            "error_message": "no_runtimes",
        },
        record_id="job-retry-max",
    )
    deferred = allocation_retry.maybe_defer_allocation_retry(repo, job_row, None, now=300.0, jitter_fn=lambda: 0.0)
    assert deferred is not None
    assert deferred["retry_target_account_id"] == "acc-high"
    assert deferred["allocation_retry"]["next_account_id"] == "acc-high"
    # Should move to next GPU (A100) on the SAME max-balance account!
    assert deferred["requested_spec"]["key"]["accelerator"] == "A100"

    # 2) account_fatal on acc-high -> aborts immediately without switching to acc-low!
    job_fatal = repo.create(
        "jobs",
        owner,
        {
            **_job(owner, "job-retry-max-fatal", STRATEGY_MAX_BALANCE, reuse_action="auto"),
            "state": "cleaning_up",
            "account_id": "acc-high",
            "account_alias_snapshot": "高余额号",
            "error_code": "colab_quota_exceeded",
            "error_message": "quota exceeded",
        },
        record_id="job-retry-max-fatal",
    )
    res_fatal = allocation_retry.maybe_defer_allocation_retry(repo, job_fatal, None, now=320.0, jitter_fn=lambda: 0.0)
    assert res_fatal is None
    saved = repo.get("jobs", "job-retry-max-fatal", owner)
    assert saved["allocation_retry"]["phase"] == "aborted"
    assert "余额最多" in saved["allocation_retry"]["stop_reason"]


def test_allocation_retry_smart_orders_candidates_by_idle_and_balance(env):
    store, repo, owner = env
    _add_account(repo, owner, "acc-a", "A低余额", balance=50.0)
    _add_account(repo, owner, "acc-b", "B中余额", balance=120.0)
    _add_account(repo, owner, "acc-c", "C高余额", balance=190.0)
    allocation_retry.save_allocation_retry_settings(
        store,
        owner,
        {"enabled": True, "gpu_pool": [L4], "retry_interval_seconds": 10, "max_retries": 5},
    )

    # First attempt ran on acc-c (highest balance) and failed -> next attempt must pick acc-b (120), NOT acc-a (50)!
    job_row = repo.create(
        "jobs",
        owner,
        {
            **_job(owner, "job-retry-smart", STRATEGY_SMART, reuse_action="auto"),
            "state": "cleaning_up",
            "account_id": "acc-c",
            "account_alias_snapshot": "C高余额",
            "error_code": "gpu_capacity_unavailable",
            "error_message": "no_runtimes",
        },
        record_id="job-retry-smart",
    )
    deferred = allocation_retry.maybe_defer_allocation_retry(repo, job_row, None, now=400.0, jitter_fn=lambda: 0.0)
    assert deferred is not None
    assert deferred["retry_target_account_id"] == "acc-b"


def test_recovery_account_selection_respects_strategy(env):
    store, repo, owner = env
    _add_account(repo, owner, "acc-dead", "失效号", balance=10.0)
    repo.update("accounts", "acc-dead", {"colab_auth_state": "reauth_required"}, owner)
    _add_account(repo, owner, "acc-a", "A低余额", balance=40.0)
    _add_account(repo, owner, "acc-b", "B高余额", balance=180.0)

    with store.db_lock(), store.Session() as session:
        # max_balance must never replace with another account
        assert recovery._select_recovery_account(
            repo, session, owner, "acc-dead", True, POOL_CREATION, 500.0, strategy=STRATEGY_MAX_BALANCE
        ) is None

        # smart picks highest-balance idle replacement (acc-b)
        picked = recovery._select_recovery_account(
            repo, session, owner, "acc-dead", True, POOL_CREATION, 500.0, strategy=STRATEGY_SMART
        )
        assert picked is not None
        assert picked["account_id"] == "acc-b"


def test_model_transfer_account_selection_supports_all_strategies(env):
    _store, repo, owner = env
    _add_account(repo, owner, "acc-1", "号1", balance=190.0)
    _add_account(repo, owner, "acc-2", "号2", balance=80.0)
    _add_active_instance(repo, owner, "acc-1", "inst-gpu-1", state="busy")

    # Default (idle_first) skips busy acc-1 and picks idle acc-2
    chosen_default = _select_colab_account(repo, owner, None, require_live_colab_creds=False)
    assert chosen_default["account_id"] == "acc-2"

    # max_balance strictly picks acc-1 (190 CU) even though acc-1 has a busy GPU instance
    chosen_max = _select_colab_account(
        repo, owner, None, account_selection_strategy=STRATEGY_MAX_BALANCE, require_live_colab_creds=False
    )
    assert chosen_max["account_id"] == "acc-1"

    # smart picks idle acc-2 over busy acc-1
    chosen_smart = _select_colab_account(
        repo, owner, None, account_selection_strategy=STRATEGY_SMART, require_live_colab_creds=False
    )
    assert chosen_smart["account_id"] == "acc-2"


def test_native_start_route_accepts_account_selection_strategy(env, monkeypatch):
    _store, repo, owner = env
    from app import native_routes
    from app.common import current_user
    from app.main import app
    from fastapi.testclient import TestClient

    captured: dict = {}

    def fake_admit(_repo, _owner, body, idem_key):
        captured["body"] = dict(body)
        return {"id": "job-native-strat", "state": "queued", "warnings": []}

    monkeypatch.setattr(native_routes.native, "admit", fake_admit)
    prev_repo = getattr(app.state, "repo", None)
    app.state.repo = repo
    app.dependency_overrides[current_user] = lambda: {"id": owner}
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/gpu/native/start",
            json={"account_id": None, "account_selection_strategy": "max_balance", "spec": L4},
            headers={"Idempotency-Key": "k-native-strat-1"},
        )
        assert resp.status_code == 202, resp.text
        assert captured["body"]["account_selection_strategy"] == "max_balance"
    finally:
        app.dependency_overrides.pop(current_user, None)
        if prev_repo is None:
            delattr(app.state, "repo")
        else:
            app.state.repo = prev_repo


def _attach_idle_lease(repo: Repository, owner: str, inst_id: str, aid: str, *, idle_deadline: float = 10_000.0):
    lease_id = f"lease-{inst_id}"
    repo.create(
        "leases",
        owner,
        {
            "instance_id": inst_id,
            "account_id": aid,
            "provider": "colab",
            "state": "idle",
            "handle": {"endpoint": f"m-{inst_id}"},
            "idle_deadline_at": idle_deadline,
            "deadline_epoch": idle_deadline,
        },
        record_id=lease_id,
    )
    repo.update(
        "instances",
        inst_id,
        {
            "lease_id": lease_id,
            "retain_idle_minutes": 60,
            "idle_deadline_at": idle_deadline,
            "lifecycle": "retain",
            "creation_fingerprint": "fp-1",
        },
        owner,
    )


def test_inspect_creation_api_admission_respects_max_balance(env):
    _store, repo, owner = env
    _add_account(repo, owner, "acc-high", "高余额", balance=200.0)
    _add_account(repo, owner, "acc-low", "低余额", balance=50.0)
    _add_active_instance(repo, owner, "acc-low", "inst-low", state="retained_idle")
    _attach_idle_lease(repo, owner, "inst-low", "acc-low")

    service = InstanceService(repo, clock=lambda: 1000.0)
    smart_job = {
        **_job(owner, "j-capi-smart", STRATEGY_SMART),
        "auto_select_account": True,
        "requested_account_id": None,
        "creation_fingerprint": "fp-1",
    }
    assert service.inspect_creation_api_admission(smart_job, [])["status"] == "compatible_instance"

    max_job = {
        **_job(owner, "j-capi-max", STRATEGY_MAX_BALANCE),
        "auto_select_account": True,
        "requested_account_id": None,
        "creation_fingerprint": "fp-1",
    }
    # Under max_balance, active instance on acc-low (50 CU) must NOT satisfy admission targeting acc-high (200 CU).
    res = service.inspect_creation_api_admission(max_job, [])
    assert res["status"] == "empty"


def test_explicit_instance_id_overrides_max_balance_narrowing_in_preview_and_allocate(env):
    _store, repo, owner = env
    _add_account(repo, owner, "acc-high", "高余额", balance=200.0)
    _add_account(repo, owner, "acc-low", "低余额", balance=50.0)
    _add_active_instance(repo, owner, "acc-low", "inst-low", state="retained_idle")
    _attach_idle_lease(repo, owner, "inst-low", "acc-low")

    service = InstanceService(repo, clock=lambda: 1000.0)
    preview = service.preview_creation_reuse(
        owner,
        project_id="proj-1",
        provider="colab",
        manifest={"requirements": {}},
        creation_fingerprint="fp-1",
        selected_spec=L4,
        account_id=None,
        account_selection_strategy=STRATEGY_MAX_BALANCE,
        instance_id="inst-low",
        lifecycle="save",
        retain_idle_minutes=0,
    )
    assert preview["decision"] == "confirm_shorten"
    assert preview["force_confirm"] is True
    assert preview["target_instance"]["instance_id"] == "inst-low"
    assert preview["shortens_lifetime"] is True

    # Allocation with explicit requested_instance_id must also bypass max_balance account narrowing.
    job = {
        **_job(owner, "j-explicit-inst", STRATEGY_MAX_BALANCE),
        "creation_fingerprint": "fp-1",
        "requested_instance_id": "inst-low",
        "execution_policy": {
            "provider": "colab",
            "account_id": None,
            "account_selection_strategy": STRATEGY_MAX_BALANCE,
            "instance_id": "inst-low",
            "lifecycle": "smart",
            "retain_idle_minutes": 15,
            "max_runtime_minutes": 30,
            "reuse_action": "auto",
        },
    }
    alloc = service.allocate(job)
    assert alloc["id"] == "inst-low"
    assert alloc["account_id"] == "acc-low"


def test_recovery_account_selection_enforces_project_scope(env):
    store, repo, owner = env
    _add_account(repo, owner, "acc-dead", "失效号", balance=10.0)
    repo.update("accounts", "acc-dead", {"colab_auth_state": "reauth_required"}, owner)
    _add_account(repo, owner, "acc-other-proj", "限制号", balance=250.0)
    repo.update("accounts", "acc-other-proj", {"projects": ["proj-other"]}, owner)
    _add_account(repo, owner, "acc-allowed", "允许号", balance=80.0)
    repo.update("accounts", "acc-allowed", {"projects": ["proj-target"]}, owner)

    with store.db_lock(), store.Session() as session:
        picked = recovery._select_recovery_account(
            repo,
            session,
            owner,
            "acc-dead",
            True,
            POOL_CREATION,
            500.0,
            strategy=STRATEGY_SMART,
            project_id="proj-target",
        )
        assert picked is not None
        assert picked["account_id"] == "acc-allowed"


def test_round_robin_includes_healthy_unsampled_account(env):
    _store, repo, owner = env
    _add_account(repo, owner, "acc-1", "已采样", balance=120.0)
    _add_account(repo, owner, "acc-2", "新账号未采样", balance=None)

    service = InstanceService(repo)
    first = service.allocate(_job(owner, "j-rr-unsampled-1", STRATEGY_ROUND_ROBIN))
    second = service.allocate(_job(owner, "j-rr-unsampled-2", STRATEGY_ROUND_ROBIN))
    assert {first["account_id"], second["account_id"]} == {"acc-1", "acc-2"}

