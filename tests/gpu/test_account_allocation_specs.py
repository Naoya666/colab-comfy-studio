from __future__ import annotations

from pathlib import Path

import pytest
from app.common import APIError
from app.db import Store
from app.gpu import allocation_retry, ccu, native, recovery
from app.gpu.account_health import (
    account_allows_allocation_spec,
    normalize_allocation_key,
    normalize_disallowed_allocations,
)
from app.gpu.account_lifecycle import change as lifecycle_change
from app.gpu.account_selection import STRATEGY_MAX_BALANCE, STRATEGY_SMART
from app.gpu.accounts import AccountService
from app.gpu.instances import POOL_CREATION, POOL_NATIVE, InstanceService
from app.gpu.model_sources import ModelError
from app.gpu.model_transfer_colab import _select_colab_account
from app.gpu.repository import Repository

CPU = {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"}
T4 = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
L4 = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
A100 = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
A100_HM = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}
H100 = {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"}


@pytest.fixture
def env(tmp_path: Path):
    store = Store(f"sqlite:///{tmp_path / 'alloc_specs.sqlite'}")
    repo = Repository(store)
    owner = "owner-alloc-spec"
    return store, repo, owner


def _add_account(
    repo: Repository,
    owner: str,
    aid: str,
    alias: str,
    *,
    balance: float | None = None,
    disallowed_allocations: list[str] | None = None,
    eligible_gpus: list[str] | None = None,
):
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
            "disallowed_allocations": list(disallowed_allocations or []),
            "colab_auth_state": "healthy",
            "drive_auth_state": "healthy",
        },
        record_id=aid,
    )
    if balance is not None or eligible_gpus is not None:
        sample_payload = {"balance": 100.0 if balance is None else balance}
        if eligible_gpus is not None:
            sample_payload["eligible_gpus"] = list(eligible_gpus)
        ccu.sample_and_record(repo, owner, aid, "tick", now=100.0, sampler=lambda *_: sample_payload)
    return row


def _add_idle_instance(repo: Repository, owner: str, aid: str, inst_id: str, spec: dict):
    lease = repo.create(
        "leases",
        owner,
        {
            "account_id": aid,
            "instance_id": inst_id,
            "state": "idle",
            "handle": {"ready": True},
            "deadline_epoch": 9999.0,
        },
        record_id=f"lease-{inst_id}",
    )
    return repo.create(
        "instances",
        owner,
        {
            "account_id": aid,
            "provider": "colab",
            "instance_pool": POOL_CREATION,
            "state": "retained_idle",
            "lease_id": lease["id"],
            "current_job_id": None,
            "runtime_deleted": False,
            "runtime_spec_requested": {"key": spec},
            "runtime_spec_reported": {"key": spec},
            "idle_deadline_at": 9999.0,
            "hard_deadline_at": 9999.0,
        },
        record_id=inst_id,
    )


def _job(
    owner: str,
    job_id: str,
    spec: dict,
    *,
    strategy: str = STRATEGY_SMART,
    reuse_action: str = "new",
    account_id: str | None = None,
    instance_id: str | None = None,
    pool: str = POOL_CREATION,
):
    return {
        "id": job_id,
        "owner_id": owner,
        "project_id": "proj-1",
        "provider": "colab",
        "instance_pool": pool,
        "account_id": account_id,
        "requested_account_id": account_id,
        "instance_id": instance_id,
        "requested_instance_id": instance_id,
        "auto_select_account": account_id is None and instance_id is None,
        "account_selection_strategy": strategy,
        "requested_spec": {"key": spec},
        "initial_requested_spec": {"key": spec},
        "snapshot": {"manifest": {"compute_spec": spec}},
        "execution_policy": {
            "provider": "colab",
            "account_id": account_id,
            "instance_id": instance_id,
            "account_selection_strategy": strategy,
            "reuse_action": reuse_action,
            "lifecycle": "smart",
            "retain_idle_minutes": 15,
        },
    }


def test_normalization_and_account_service_crud_and_replace_copy(env):
    _store, repo, owner = env
    assert normalize_allocation_key(CPU) == "CPU"
    assert normalize_allocation_key(A100_HM) == "A100"
    assert normalize_allocation_key("a100:SHAPE_HIGHMEM") == "A100"
    assert normalize_allocation_key("none") == "CPU"
    assert normalize_disallowed_allocations(["a100", " H100 ", "A100", "cpu"]) == ["A100", "H100", "CPU"]

    svc = AccountService(repo, owner)
    created = svc.create(
        {"alias": "Pro小号", "enabled": True, "allow_allocation": True, "disallowed_allocations": ["a100", "h100"]},
        "k-create-1",
    )
    assert created["disallowed_allocations"] == ["A100", "H100"]
    assert created["eligible_gpus"] == []

    updated = svc.update(created["account_id"], {"disallowed_allocations": ["g4", "A100"]}, "k-upd-1")
    assert updated["disallowed_allocations"] == ["G4", "A100"]

    with pytest.raises(APIError) as exc_info:
        svc.update(created["account_id"], {"disallowed_allocations": "A100"}, "k-upd-bad")
    assert exc_info.value.status == 422

    # CCU sampling persists eligible_gpus into account projection
    ccu.sample_and_record(
        repo,
        owner,
        created["account_id"],
        "tick",
        now=200.0,
        sampler=lambda *_: {"balance": 120.0, "eligible_gpus": ["t4", "L4", "A100"]},
    )
    listed = {item["account_id"]: item for item in svc.list()}
    assert listed[created["account_id"]]["eligible_gpus"] == ["T4", "L4", "A100"]
    assert account_allows_allocation_spec(listed[created["account_id"]], L4) is True
    assert account_allows_allocation_spec(listed[created["account_id"]], A100) is False
    assert account_allows_allocation_spec(listed[created["account_id"]], A100_HM) is False

    # Replace account copies disallowed_allocations along with allow_allocation
    target = svc.create({"alias": "新小号", "enabled": True, "allow_allocation": False}, "k-create-2")
    lifecycle_change(
        svc,
        created["account_id"],
        "replace",
        {
            "target_account_id": target["account_id"],
            "migrate_kinds": [],
            "copy_account_settings": {"allow_allocation": True},
            "archive_source": False,
        },
        "k-replace-1",
    )
    refreshed_target = svc.require(target["account_id"])
    assert refreshed_target["allow_allocation"] is True
    assert refreshed_target["disallowed_allocations"] == ["G4", "A100"]


def test_auto_selection_and_max_balance_respect_disallowed_allocations(env):
    _store, repo, owner = env
    # Pro has higher balance than Ultra, but disallows A100/H100
    _add_account(repo, owner, "acc-pro", "Pro号", balance=500.0, disallowed_allocations=["A100", "H100"])
    _add_account(repo, owner, "acc-ultra", "Ultra号", balance=200.0, disallowed_allocations=[])

    svc = InstanceService(repo, clock=lambda: 200.0)

    # Smart strategy for A100 must skip Pro and pick Ultra
    inst_a100 = svc.allocate(_job(owner, "j-smart-a100", A100, strategy=STRATEGY_SMART, reuse_action="new"))
    assert inst_a100["account_id"] == "acc-ultra"

    # Max-balance strategy for A100 must skip higher-balance Pro and lock onto Ultra
    inst_max_a100 = svc.allocate(_job(owner, "j-max-a100", A100, strategy=STRATEGY_MAX_BALANCE, reuse_action="new"))
    assert inst_max_a100["account_id"] == "acc-ultra"

    # Max-balance strategy for L4 picks higher-balance Pro (L4 is allowed)
    inst_max_l4 = svc.allocate(_job(owner, "j-max-l4", L4, strategy=STRATEGY_MAX_BALANCE, reuse_action="new"))
    assert inst_max_l4["account_id"] == "acc-pro"


def test_max_balance_reuses_idle_instance_when_new_allocation_disabled(env):
    _store, repo, owner = env
    # acc-pro has highest balance, disallows NEW A100 allocations, and already holds an idle A100.
    _add_account(repo, owner, "acc-pro", "Pro号", balance=500.0, disallowed_allocations=["A100"])
    _add_account(repo, owner, "acc-ultra", "Ultra号", balance=200.0, disallowed_allocations=[])
    _add_idle_instance(repo, owner, "acc-pro", "inst-pro-a100", A100)

    svc = InstanceService(repo, clock=lambda: 200.0)

    # Preview under max_balance must see and offer acc-pro's reusable A100 instead of create_new on acc-ultra.
    preview = svc.preview_creation_reuse(
        owner,
        project_id="proj-1",
        provider="colab",
        manifest={"compute_spec": A100},
        creation_fingerprint=None,
        selected_spec=A100,
        account_id=None,
        account_selection_strategy=STRATEGY_MAX_BALANCE,
        instance_id=None,
        lifecycle="smart",
        retain_idle_minutes=15,
    )
    assert preview["decision"] != "create_new"
    assert preview["target_instance"] is not None
    assert preview["target_instance"]["instance_id"] == "inst-pro-a100"
    assert preview["target_instance"]["account_id"] == "acc-pro"

    # Creation API admission check must also recognize acc-pro's compatible A100.
    capi_job = {
        **_job(owner, "j-capi-check", A100, strategy=STRATEGY_MAX_BALANCE, reuse_action="auto"),
        "creation_fingerprint": "fp-a100",
    }
    admission = svc.inspect_creation_api_admission(capi_job, [])
    assert admission["status"] == "compatible_instance"

    # Auto reuse under max_balance MUST claim acc-pro's idle A100 instead of creating a new GPU on acc-ultra.
    reused = svc.allocate(_job(owner, "j-max-reuse-auto", A100, strategy=STRATEGY_MAX_BALANCE, reuse_action="auto"))
    assert reused["id"] == "inst-pro-a100"
    assert reused["account_id"] == "acc-pro"
    assert reused["selection_reason"] == "reuse_idle"

    # Once acc-pro's A100 is busy (not reusable for frontend auto), if acc-ultra has an idle A100,
    # max_balance falls back to acc-ultra and reuses it rather than spawning a second GPU.
    _add_idle_instance(repo, owner, "acc-ultra", "inst-ultra-a100", A100)
    reused_fallback = svc.allocate(
        _job(owner, "j-max-fallback-reuse", A100, strategy=STRATEGY_MAX_BALANCE, reuse_action="auto")
    )
    assert reused_fallback["id"] == "inst-ultra-a100"
    assert reused_fallback["account_id"] == "acc-ultra"
    assert reused_fallback["selection_reason"] == "reuse_idle"


def test_manual_account_pinning_blocks_disallowed_spec_but_allows_warm_reuse(env):
    _store, repo, owner = env
    _add_account(repo, owner, "acc-pro", "十五", balance=180.0, disallowed_allocations=["A100"])
    svc = InstanceService(repo, clock=lambda: 200.0)

    # Explicit account + new A100 must fail with ACCOUNT_SPEC_ALLOCATION_DISABLED
    with pytest.raises(APIError) as exc_info:
        svc.allocate(_job(owner, "j-pin-new", A100, account_id="acc-pro", reuse_action="new"))
    assert exc_info.value.code == "ACCOUNT_SPEC_ALLOCATION_DISABLED"
    assert "十五" in exc_info.value.message
    assert "A100" in exc_info.value.message

    # Add an existing idle A100 warm instance on acc-pro
    _add_idle_instance(repo, owner, "acc-pro", "inst-pro-a100", A100)

    # Reusing that warm instance via explicit instance_id MUST succeed
    reused_explicit = svc.allocate(
        _job(owner, "j-reuse-explicit", A100, account_id="acc-pro", instance_id="inst-pro-a100", reuse_action="reuse")
    )
    assert reused_explicit["id"] == "inst-pro-a100"
    assert reused_explicit["account_id"] == "acc-pro"

    # Add a second idle A100 warm instance on acc-pro and verify auto reuse also claims it
    _add_idle_instance(repo, owner, "acc-pro", "inst-pro-a100-auto", A100)
    reused_auto = svc.allocate(_job(owner, "j-reuse-auto", A100, account_id="acc-pro", reuse_action="auto"))
    assert reused_auto["id"] == "inst-pro-a100-auto"


def test_allocation_retry_skips_disallowed_account_for_a100_and_includes_for_l4(env):
    store, repo, owner = env
    _add_account(repo, owner, "acc-pro", "Pro号", balance=150.0, disallowed_allocations=["A100"])
    _add_account(repo, owner, "acc-ultra", "Ultra号", balance=300.0, disallowed_allocations=[])

    allocation_retry.save_allocation_retry_settings(
        store,
        owner,
        {
            "enabled": True,
            "max_retries": 10,
            "retry_interval_seconds": 30,
            "gpu_pool": [A100, L4],
        },
    )

    job = repo.create(
        "jobs",
        owner,
        {
            "project_id": "proj-1",
            "provider": "colab",
            "instance_pool": POOL_CREATION,
            "state": "allocating",
            "account_id": "acc-ultra",
            "account_alias_snapshot": "Ultra号",
            "auto_select_account": True,
            "account_selection_strategy": STRATEGY_SMART,
            "requested_spec": {"key": A100},
            "initial_requested_spec": {"key": A100},
            "error_code": "gpu_capacity_unavailable",
            "error_message": "No A100 capacity",
            "snapshot": {"manifest": {"compute_spec": L4}},
            "execution_policy": {
                "provider": "colab",
                "account_id": None,
                "account_selection_strategy": STRATEGY_SMART,
            },
        },
        record_id="job-retry-spec",
    )

    # First retry after Ultra failed on A100: Pro disallows A100, so it must NOT pick (acc-pro, A100);
    # instead it advances to L4 where Pro or Ultra is allowed.
    deferred = allocation_retry.maybe_defer_allocation_retry(repo, job, None, now=500.0, jitter_fn=lambda: 0.0)
    assert deferred is not None
    next_spec = deferred["requested_spec"]["key"]
    next_acct = deferred["retry_target_account_id"]
    assert not (next_acct == "acc-pro" and next_spec["accelerator"] == "A100")


def test_native_start_and_model_transfer_cpu_and_recovery_respect_disallowed_allocations(env, monkeypatch, tmp_path):
    store, repo, owner = env
    _add_account(repo, owner, "acc-pro", "Pro号", balance=200.0, disallowed_allocations=["A100"])
    _add_account(repo, owner, "acc-ultra", "Ultra号", balance=500.0, disallowed_allocations=["CPU"])

    # 1) Model transfer CPU must skip acc-ultra (CPU disallowed) and pick acc-pro
    picked = _select_colab_account(repo, owner, None, require_live_colab_creds=False)
    assert picked["account_id"] == "acc-pro"

    # Explicit CPU transfer on acc-ultra must fail
    with pytest.raises(ModelError, match="未允许分配 CPU"):
        _select_colab_account(repo, owner, "acc-ultra", require_live_colab_creds=False)

    # 2) Native ComfyUI pinned to acc-pro for A100 must fail with ACCOUNT_SPEC_ALLOCATION_DISABLED
    import json

    access_file = tmp_path / "comfy-access.json"
    access_file.write_text(json.dumps({"client_id": "cid.access", "client_secret": "csec-secret"}), encoding="utf-8")
    token_file = tmp_path / "cf_token"
    token_file.write_text("dummy-tunnel-token", encoding="utf-8")
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    monkeypatch.setenv("NATIVE_COMFY_ENABLED", "1")
    monkeypatch.setattr(native.settings, "native_comfy_url", "https://native.example.test")
    monkeypatch.setattr(native.settings, "native_comfy_backend_url", "https://backend.example.test")
    monkeypatch.setenv("NATIVE_COMFY_ACCESS_FILE", str(access_file))
    monkeypatch.setenv("NATIVE_COMFY_TUNNEL_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("NATIVE_COMFY_COMMIT", "a" * 40)

    with pytest.raises(APIError) as exc_info:
        native.admit(
            repo,
            owner,
            {"account_id": "acc-pro", "spec": A100, "connection_mode": "cloudflare"},
            "native-key-1",
        )
    assert exc_info.value.code == "ACCOUNT_SPEC_ALLOCATION_DISABLED"

    # Native ComfyUI auto account for A100 succeeds (acc-ultra supports A100)
    started = native.admit(
        repo,
        owner,
        {"spec": A100, "connection_mode": "cloudflare"},
        "native-key-2",
    )
    assert started["instance_pool"] == POOL_NATIVE

    # 3) Recovery eligibility checks requested_spec
    with store.db_lock(), store.Session() as session:
        assert recovery._account_available_in_tx(session, owner, "acc-pro", requested_spec=L4) is True
        assert recovery._account_available_in_tx(session, owner, "acc-pro", requested_spec=A100) is False
        replacement = recovery._select_recovery_account(
            repo,
            session,
            owner,
            "acc-pro",
            True,
            POOL_CREATION,
            now=300.0,
            strategy=STRATEGY_SMART,
            project_id="proj-1",
            requested_spec=A100,
        )
        assert replacement is not None
        assert replacement["account_id"] == "acc-ultra"
