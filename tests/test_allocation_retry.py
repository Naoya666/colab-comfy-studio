"""Tests for Auto-Queue GPU Allocation Retry across Native ComfyUI, Creation, and API auto-start."""

from __future__ import annotations

import uuid

import pytest
from app import creation_api, native_api
from app.common import APIError
from app.compute_routes import router as compute_router
from app.config import settings
from app.db import Store
from app.gpu import allocation_retry, native
from app.gpu.colab import (
    TUNNEL_RECONCILE_503_GRACE_SECONDS,
    TUNNEL_RECONCILE_WINDOW_SECONDS,
    ColabAllocationError,
    ColabError,
)
from app.gpu.compute import GpuConfig, MockGPUExecutor
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.gpu.specs import save_gpu_spec_order
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.testclient import TestClient

T4_STD = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
T4_HM = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"}
L4_STD = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
A100_STD = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
ADMIN = {"Authorization": "Bearer studio-admin"}


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class ScriptedColabProvider:
    """Deterministic fake Colab provider keyed by account_id."""

    is_mock = False

    def __init__(
        self,
        account_id: str,
        *,
        eligible_by_account: dict[str, list[dict]],
        outcomes: list[dict],
        events: list[tuple[str, str]],
        deleted_handles: list[str],
        clock: FakeClock,
        repo: Repository | None = None,
    ):
        self.account_id = account_id
        self.eligible_by_account = eligible_by_account
        self.outcomes = outcomes
        self.events = events
        self.deleted_handles = deleted_handles
        self.clock = clock
        self.repo = repo
        self._live: dict[str, dict] = {}
        self._reconcile_until: dict[str, float] = {}
        self._late_runtime: set[str] = set()

    def list_specs(self) -> list[dict]:
        specs = self.eligible_by_account.get(self.account_id, [T4_STD, L4_STD])
        return [{"key": dict(s), "eligible": True} for s in specs]

    def create(self, spec: dict, request_id: str, job_id: str, runtime_id: str) -> dict:
        key = spec.get("key", spec)
        acc = key["accelerator"]
        self.events.append((self.account_id, f"{acc}:{key['shape']}"))
        action = self.outcomes.pop(0) if self.outcomes else {"ok": True}
        if action.get("elapsed"):
            self.clock.advance(float(action["elapsed"]))
        if action.get("error"):
            exc = action["error"]
            if getattr(exc, "remote_state_unknown", False):
                create_started = self.clock()
                if self.repo is not None:
                    lease = next((row for row in self.repo.list("leases", "owner") if row.get("runtime_id") == runtime_id), None)
                    if lease:
                        if lease.get("create_started") is not None:
                            create_started = float(lease["create_started"])
                        self.repo.update("leases", lease["id"], {"tunnel_nbh": f"nbh-{request_id}"}, "owner")
                if getattr(exc, "phase", None) == "assign_post" and getattr(exc, "http_status", None) == 503:
                    ready = min(
                        create_started + TUNNEL_RECONCILE_WINDOW_SECONDS,
                        self.clock() + TUNNEL_RECONCILE_503_GRACE_SECONDS,
                    )
                    self._reconcile_until[runtime_id] = ready + 0.5
                else:
                    self._reconcile_until[runtime_id] = create_started + TUNNEL_RECONCILE_WINDOW_SECONDS + 0.5
                if action.get("late_runtime"):
                    self._late_runtime.add(runtime_id)
            raise exc
        handle = {
            "runtime_name": f"runtimes/{runtime_id}",
            "operation_name": f"operations/op-{request_id}",
            "ready": True,
            "runtime_id": runtime_id,
            "request_id": request_id,
            "job_id": job_id,
            "owner_job_id": job_id,
            "owner_id": "owner",
            "spec": dict(key),
        }
        self._live[runtime_id] = handle
        return dict(handle)

    def inspect(self, handle: dict) -> dict:
        rid = handle["runtime_id"]
        if rid in self._reconcile_until:
            if self.clock() < self._reconcile_until[rid]:
                return {"ready": False, "deleted": False, "allocation_unknown": True}
            if rid in self._late_runtime:
                return {"ready": True, "deleted": False, "runtime_name": handle["runtime_name"]}
            return {"ready": False, "deleted": True}
        live = self._live.get(rid)
        if not live:
            return {"ready": False, "deleted": True}
        return {
            "ready": True,
            "deleted": False,
            "runtime_name": live["runtime_name"],
            "runtime_spec": live["spec"],
        }

    def delete(self, handle: dict) -> bool:
        rid = handle["runtime_id"]
        if rid in self._reconcile_until and self.clock() < self._reconcile_until[rid]:
            return False
        self._reconcile_until.pop(rid, None)
        if rid in self._late_runtime:
            self._late_runtime.discard(rid)
            self.deleted_handles.append(rid)
            return True
        if rid in self._live:
            self._live.pop(rid, None)
            self.deleted_handles.append(rid)
        return True


def _make_store():
    store = Store("sqlite:///:memory:")
    repo = Repository(store)
    return store, repo


def _add_account(repo: Repository, account_id: str, alias: str, *, drive_account_id: str | None = None):
    repo.create(
        "accounts",
        "owner",
        {
            "account_id": account_id,
            "alias": alias,
            "provider": "colab",
            "connected": True,
            "enabled": True,
            "allow_allocation": True,
            **({"drive_account_id": drive_account_id} if drive_account_id else {}),
        },
        record_id=account_id,
    )


def _make_native_job(repo: Repository, *, spec: dict, account_id: str | None, max_runtime_minutes: int = 60):
    job, _ = repo.create_job("owner", {"kind": "native-comfy", "spec": {"key": spec}}, f"nat-{uuid.uuid4().hex}")
    return repo.update(
        "jobs",
        job["id"],
        {
            "instance_pool": "native",
            "project_id": "native-comfy-owner",
            "provider": "colab",
            "account_id": account_id,
            "requested_account_id": account_id,
            "auto_select_account": account_id is None,
            "requested_spec": {"key": dict(spec)},
            "initial_requested_spec": {"key": dict(spec)},
            "lifecycle": "retain",
            "execution_policy": {
                "provider": "colab",
                "lifecycle": "retain",
                "account_id": account_id,
                "retain_idle_minutes": 120,
                "max_runtime_minutes": max_runtime_minutes,
                "model_storage_mode": "local",
            },
            "model_id": "native-comfy",
            "workflow_key": "system/native-comfy",
            "workflow_version": 1,
            "max_runtime_minutes": max_runtime_minutes,
            "native_session_deadline_epoch": 1_700_000_000.0 + max_runtime_minutes * 60,
            "snapshot": {
                "native_comfy": True,
                "bound_graph": {},
                "manifest": {
                    "reviewed": True,
                    "state": "published",
                    "comfy_commit": "a" * 40,
                    "compute_spec": dict(spec),
                },
            },
        },
        "owner",
    )


def _make_creation_job(
    repo: Repository,
    *,
    spec: dict,
    workflow_default: dict,
    account_id: str | None,
    batch_id: str | None = None,
    queue_order: int = 0,
    lifecycle: str = "save",
    reuse_action: str = "auto",
    requested_instance_id: str | None = None,
    system_smoke: bool = False,
):
    job, _ = repo.create_job("owner", {"workflow_key": "wf/img", "spec": spec}, f"cr-{uuid.uuid4().hex}")
    return repo.update(
        "jobs",
        job["id"],
        {
            "instance_pool": "ephemeral" if system_smoke else "creation",
            "project_id": "proj-1",
            "provider": "colab",
            "account_id": account_id,
            "requested_account_id": account_id,
            "requested_instance_id": requested_instance_id,
            "auto_select_account": account_id is None,
            "requested_spec": {"key": dict(spec)},
            "initial_requested_spec": {"key": dict(spec)},
            "lifecycle": lifecycle,
            "reuse_action": reuse_action,
            "generation_timeouts": True,
            "creation_fingerprint": None if system_smoke else "fp-wf-img-v1",
            "batch_id": batch_id,
            "queue_order": queue_order,
            "execution_policy": {
                "provider": "colab",
                "lifecycle": lifecycle,
                "account_id": account_id,
                "instance_id": requested_instance_id,
                "reuse_action": reuse_action,
                "compute_spec": dict(spec),
                "retain_idle_minutes": 15,
                "max_runtime_minutes": 30,
            },
            "model_id": "system-cuda-smoke" if system_smoke else "model-1",
            "workflow_key": "system/cuda-smoke" if system_smoke else "wf/img",
            "workflow_version": 1,
            "max_runtime_minutes": 30,
            "snapshot": {
                **({"system_smoke": True} if system_smoke else {}),
                "runtime_compute_spec": dict(spec),
                "bound_graph": {},
                "manifest": {
                    "reviewed": True,
                    "state": "published",
                    "compute_spec": dict(workflow_default),
                },
            },
        },
        "owner",
    )


def _drive_scheduler(
    scheduler: Scheduler,
    repo: Repository,
    job_id: str,
    clock: FakeClock,
    *,
    stop_states: set[str],
    max_ticks: int = 80,
) -> dict:
    for _ in range(max_ticks):
        job = repo.get("jobs", job_id, "owner")
        if job["state"] in stop_states:
            return job
        res = scheduler.tick()
        job = repo.get("jobs", job_id, "owner")
        if job["state"] in stop_states:
            return job
        if not res.get("advanced"):
            # Advance clock past any scheduled retry or cleanup window.
            next_wake = None
            if job["state"] == "waiting_for_capacity" and float(job.get("retry_not_before_epoch") or 0) > clock():
                next_wake = float(job["retry_not_before_epoch"]) + 0.1
            elif job["state"] == "cleanup_pending" and float(job.get("cleanup_next_epoch") or 0) > clock():
                next_wake = float(job["cleanup_next_epoch"]) + 0.1
            if next_wake is not None:
                clock.now = next_wake
            else:
                clock.advance(1.0)
    return repo.get("jobs", job_id, "owner")


def test_settings_api_defaults_and_validation(monkeypatch):
    monkeypatch.setattr(settings, "studio_api_token", "studio-admin")
    store, _ = _make_store()
    app = FastAPI()
    app.state.store = store
    app.include_router(compute_router)

    @app.exception_handler(APIError)
    async def api_error(request, exc):
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)

    try:
        with TestClient(app) as client:
            res = client.get("/api/gpu/settings/allocation-retry", headers=ADMIN)
            assert res.status_code == 200
            data = res.json()["data"]
            assert data["enabled"] is False
            assert data["gpu_pool"] == []
            assert data["retry_interval_seconds"] == 15
            assert data["max_retries"] == 20

            bad = client.put(
                "/api/gpu/settings/allocation-retry",
                headers=ADMIN,
                json={"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 9, "max_retries": 20},
            )
            assert bad.status_code == 422

            min_ok = client.put(
                "/api/gpu/settings/allocation-retry",
                headers=ADMIN,
                json={"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 20},
            )
            assert min_ok.status_code == 200
            assert min_ok.json()["data"]["retry_interval_seconds"] == 10

            bad_max = client.put(
                "/api/gpu/settings/allocation-retry",
                headers=ADMIN,
                json={"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 30, "max_retries": 99},
            )
            assert bad_max.status_code == 422

            saved = client.put(
                "/api/gpu/settings/allocation-retry",
                headers=ADMIN,
                json={"enabled": True, "gpu_pool": [L4_STD, T4_STD, L4_STD], "retry_interval_seconds": 35, "max_retries": 12},
            )
            assert saved.status_code == 200
            payload = saved.json()["data"]
            assert payload["enabled"] is True
            assert len(payload["gpu_pool"]) == 2
            assert payload["retry_interval_seconds"] == 35
            assert payload["max_retries"] == 12
    finally:
        store.engine.dispose()


def test_candidate_specs_order_and_creation_workflow_floor():
    store, repo = _make_store()
    try:
        # Custom GPU order: T4_STD < L4_STD < T4_HM < A100_STD
        save_gpu_spec_order(store, "owner", [T4_STD, L4_STD, T4_HM, A100_STD])
        cfg = allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [A100_STD, T4_HM, T4_STD, L4_STD], "retry_interval_seconds": 30, "max_retries": 10},
        )
        # Native: selected=T4_HM first, then remaining sorted low->high by GPU order table (T4_STD, L4_STD, A100_STD)
        native_job = _make_native_job(repo, spec=T4_HM, account_id="a1")
        nat_specs = allocation_retry.build_candidate_specs(store, "owner", native_job, cfg)
        assert [f"{s['accelerator']}:{s['shape']}" for s in nat_specs] == [
            "T4:SHAPE_HIGHMEM",
            "T4:SHAPE_STANDARD",
            "L4:SHAPE_STANDARD",
            "A100:SHAPE_STANDARD",
        ]

        # Creation: workflow default = L4_STD, user selected A100_STD -> T4_STD is below workflow default and MUST be filtered out!
        cr_job = _make_creation_job(repo, spec=A100_STD, workflow_default=L4_STD, account_id="a1")
        cr_specs = allocation_retry.build_candidate_specs(store, "owner", cr_job, cfg)
        assert [f"{s['accelerator']}:{s['shape']}" for s in cr_specs] == [
            "A100:SHAPE_STANDARD",
            "L4:SHAPE_STANDARD",
            "T4:SHAPE_HIGHMEM",
        ]

        # Empty gpu_pool: only retries selected spec
        empty_cfg = allocation_retry.save_allocation_retry_settings(
            store, "owner", {"enabled": True, "gpu_pool": [], "retry_interval_seconds": 30, "max_retries": 10}
        )
        only_selected = allocation_retry.build_candidate_specs(store, "owner", native_job, empty_cfg)
        assert only_selected == [T4_HM]
    finally:
        store.engine.dispose()


def test_account_first_then_gpu_rotation_and_deadline_refresh(monkeypatch):
    store, repo = _make_store()
    clock = FakeClock()
    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [T4_STD, L4_STD], "retry_interval_seconds": 30, "max_retries": 10},
        )
        events: list[tuple[str, str]] = []
        deleted: list[str] = []
        outcomes = [
            {"error": ColabAllocationError("TUNNEL_DENIED", "NO_RUNTIMES", remote_state_unknown=False)},  # acc-a L4
            {"error": ColabAllocationError("TUNNEL_DENIED", "NO_RUNTIMES", remote_state_unknown=False)},  # acc-b L4
            {"error": ColabAllocationError("TUNNEL_DENIED", "NO_RUNTIMES", remote_state_unknown=False)},  # acc-a T4
            {"ok": True},  # acc-b T4 succeeds!
        ]
        providers: dict[str, ScriptedColabProvider] = {}

        def provider_factory(job):
            aid = job.get("account_id") or "acc-a"
            if aid not in providers:
                providers[aid] = ScriptedColabProvider(
                    aid,
                    eligible_by_account={"acc-a": [T4_STD, L4_STD], "acc-b": [T4_STD, L4_STD]},
                    outcomes=outcomes,
                    events=events,
                    deleted_handles=deleted,
                    clock=clock,
                )
            return providers[aid]

        scheduler = Scheduler(
            repo,
            provider_factory=provider_factory,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        job = _make_native_job(repo, spec=L4_STD, account_id=None, max_runtime_minutes=60)
        initial_deadline = job["native_session_deadline_epoch"]

        result = _drive_scheduler(scheduler, repo, job["id"], clock, stop_states={"loading", "failed"})
        assert result["state"] == "loading"
        # Account-first, then GPU low->high!
        assert events == [
            ("acc-a", "L4:SHAPE_STANDARD"),
            ("acc-b", "L4:SHAPE_STANDARD"),
            ("acc-a", "T4:SHAPE_STANDARD"),
            ("acc-b", "T4:SHAPE_STANDARD"),
        ]
        assert result["account_id"] == "acc-b"
        assert result["drive_account_id"] == "acc-b"  # Not stale acc-a!
        assert result["requested_spec"]["key"] == T4_STD
        assert result["snapshot"]["manifest"]["compute_spec"] == T4_STD
        assert result["allocation_retry"]["phase"] == "succeeded"
        assert result["allocation_retry"]["retries_used"] == 3
        # Queue wait (~90s) must NOT eat the 60-minute session runtime!
        assert result["native_session_deadline_epoch"] > initial_deadline + 80
    finally:
        store.engine.dispose()


def test_rate_limit_429_immediately_aborts_globally():
    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [T4_STD, L4_STD], "retry_interval_seconds": 30, "max_retries": 10},
        )
        events: list[tuple[str, str]] = []
        outcomes = [
            {
                "error": ColabError(
                    "HTTP 429 rate limited",
                    error_code="colab_rate_limited",
                    category="quota",
                    phase="assign_post",
                    http_status=429,
                    remote_state_unknown=False,
                )
            }
        ]
        provider = ScriptedColabProvider(
            "acc-a",
            eligible_by_account={"acc-a": [L4_STD], "acc-b": [L4_STD]},
            outcomes=outcomes,
            events=events,
            deleted_handles=[],
            clock=clock,
        )
        scheduler = Scheduler(
            repo,
            provider_factory=lambda job: provider,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        job = _make_native_job(repo, spec=L4_STD, account_id=None)
        result = _drive_scheduler(scheduler, repo, job["id"], clock, stop_states={"failed", "loading"})
        assert result["state"] == "failed"
        assert len(events) == 1
        assert result["allocation_retry"]["phase"] == "aborted"
        assert "429" in (result["allocation_retry"].get("stop_reason") or "")
    finally:
        store.engine.dispose()


def test_account_auth_error_excludes_bad_account_and_continues_on_healthy_account():
    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "坏号A")
        _add_account(repo, "acc-b", "好号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 30, "max_retries": 5},
        )
        events: list[tuple[str, str]] = []
        outcomes = [
            {
                "error": ColabError(
                    "HTTP 401 unauthorized",
                    error_code="colab_auth_failed",
                    category="auth",
                    phase="assign_get",
                    http_status=401,
                    remote_state_unknown=False,
                )
            },
            {"ok": True},
        ]
        providers: dict[str, ScriptedColabProvider] = {}

        def provider_factory(job):
            aid = job.get("account_id") or "acc-a"
            if aid not in providers:
                providers[aid] = ScriptedColabProvider(
                    aid,
                    eligible_by_account={"acc-a": [L4_STD], "acc-b": [L4_STD]},
                    outcomes=outcomes,
                    events=events,
                    deleted_handles=[],
                    clock=clock,
                )
            return providers[aid]

        scheduler = Scheduler(
            repo,
            provider_factory=provider_factory,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        job = _make_native_job(repo, spec=L4_STD, account_id=None)
        result = _drive_scheduler(scheduler, repo, job["id"], clock, stop_states={"loading", "failed"})
        assert result["state"] == "loading"
        assert result["account_id"] == "acc-b"
        assert "acc-a" in result["allocation_retry"]["excluded_accounts"]
        assert events == [("acc-a", "L4:SHAPE_STANDARD"), ("acc-b", "L4:SHAPE_STANDARD")]
    finally:
        store.engine.dispose()


def test_unknown_503_waits_short_grace_reconciliation_and_deletes_late_runtime_before_retry(monkeypatch):
    store, repo = _make_store()
    clock = FakeClock()
    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    try:
        _add_account(repo, "acc-a", "主号A")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [T4_STD], "retry_interval_seconds": 25, "max_retries": 5},
        )
        events: list[tuple[str, str]] = []
        deleted: list[str] = []
        outcomes = [
            {
                "elapsed": 30.0,
                "error": ColabError(
                    "HTTP 503 upstream",
                    error_code="colab_upstream_unavailable",
                    category="upstream",
                    phase="assign_post",
                    http_status=503,
                    remote_state_unknown=True,
                ),
                "late_runtime": True,  # Simulate Colab secretly creating a late VM!
            },
            {"ok": True},
        ]
        provider = ScriptedColabProvider(
            "acc-a",
            eligible_by_account={"acc-a": [T4_STD, L4_STD]},
            outcomes=outcomes,
            events=events,
            deleted_handles=deleted,
            clock=clock,
            repo=repo,
        )
        scheduler = Scheduler(
            repo,
            provider_factory=lambda job: provider,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        job = _make_native_job(repo, spec=L4_STD, account_id="acc-a")
        t0 = clock()
        result = _drive_scheduler(scheduler, repo, job["id"], clock, stop_states={"loading", "failed"})
        assert result["state"] == "loading"
        # Late runtime from attempt 1 MUST have been deleted (never adopted) before attempt 2 started!
        assert len(deleted) == 1
        assert events == [("acc-a", "L4:SHAPE_STANDARD"), ("acc-a", "T4:SHAPE_STANDARD")]
        # 30s 503 + 5s short grace already exceeds 25s interval -> retries around ~35.5s (not 60s!).
        elapsed = clock() - t0
        assert 30.0 + TUNNEL_RECONCILE_503_GRACE_SECONDS <= elapsed < 30.0 + TUNNEL_RECONCILE_503_GRACE_SECONDS + 5.0
    finally:
        store.engine.dispose()


def test_unknown_read_timeout_still_waits_60s_reconciliation_before_retry(monkeypatch):
    store, repo = _make_store()
    clock = FakeClock()
    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    try:
        _add_account(repo, "acc-a", "主号A")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [T4_STD], "retry_interval_seconds": 15, "max_retries": 5},
        )
        events: list[tuple[str, str]] = []
        deleted: list[str] = []
        outcomes = [
            {
                "elapsed": 10.0,
                "error": ColabError(
                    "assign POST read timeout",
                    error_code="colab_assign_timeout",
                    category="timeout",
                    phase="assign_post",
                    timeout_kind="read",
                    remote_state_unknown=True,
                ),
                "late_runtime": True,
            },
            {"ok": True},
        ]
        provider = ScriptedColabProvider(
            "acc-a",
            eligible_by_account={"acc-a": [T4_STD, L4_STD]},
            outcomes=outcomes,
            events=events,
            deleted_handles=deleted,
            clock=clock,
            repo=repo,
        )
        scheduler = Scheduler(
            repo,
            provider_factory=lambda job: provider,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        job = _make_native_job(repo, spec=L4_STD, account_id="acc-a")
        t0 = clock()
        result = _drive_scheduler(scheduler, repo, job["id"], clock, stop_states={"loading", "failed"})
        assert result["state"] == "loading"
        assert len(deleted) == 1
        assert events == [("acc-a", "L4:SHAPE_STANDARD"), ("acc-a", "T4:SHAPE_STANDARD")]
        elapsed = clock() - t0
        assert TUNNEL_RECONCILE_WINDOW_SECONDS <= elapsed < TUNNEL_RECONCILE_WINDOW_SECONDS + 5.0
    finally:
        store.engine.dispose()


def test_fast_503_short_grace_still_enforces_minimum_retry_interval(monkeypatch):
    """A fast 503 (2s + 5s grace = ~7.5s) still respects retry_interval_seconds (e.g. 15s) to avoid 429."""
    store, repo = _make_store()
    clock = FakeClock()
    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    try:
        _add_account(repo, "acc-a", "主号A")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [T4_STD], "retry_interval_seconds": 15, "max_retries": 5},
        )
        events: list[tuple[str, str]] = []
        outcomes = [
            {
                "elapsed": 2.0,
                "error": ColabError(
                    "HTTP 503 upstream",
                    error_code="colab_upstream_unavailable",
                    category="upstream",
                    phase="assign_post",
                    http_status=503,
                    remote_state_unknown=True,
                ),
            },
            {"ok": True},
        ]
        provider = ScriptedColabProvider(
            "acc-a",
            eligible_by_account={"acc-a": [T4_STD, L4_STD]},
            outcomes=outcomes,
            events=events,
            deleted_handles=[],
            clock=clock,
            repo=repo,
        )
        scheduler = Scheduler(
            repo,
            provider_factory=lambda job: provider,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        job = _make_native_job(repo, spec=L4_STD, account_id="acc-a")
        t0 = clock()
        res = _drive_scheduler(scheduler, repo, job["id"], clock, stop_states={"loading", "failed"})
        assert res["state"] == "loading"
        elapsed = clock() - t0
        assert 15.0 <= elapsed < 19.0
    finally:
        store.engine.dispose()


def test_retry_interval_start_to_start_deduction_across_503_and_fast_denial(monkeypatch):
    """Verify start-to-start interval deduction:
    1) 503 (30s) + 5s short grace reconciliation with interval=90s only waits the remaining ~54.5s (total ~90s).
    2) Fast NO_RUNTIMES denial (~2s) with default interval=15s still waits the remaining ~13s (total ~15s) to prevent 429.
    3) Pre-create failure (no lease.create_started) falls back to attempt_started_at for deduction.
    """
    store, repo = _make_store()
    clock = FakeClock()
    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    try:
        _add_account(repo, "acc-a", "主号A")

        # Case 1: 503 (30s) + 5s short grace reconciliation with interval=90s -> total ~90s
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [T4_STD], "retry_interval_seconds": 90, "max_retries": 5},
        )
        events_1: list[tuple[str, str]] = []
        outcomes_1 = [
            {
                "elapsed": 30.0,
                "error": ColabError(
                    "HTTP 503 upstream",
                    error_code="colab_upstream_unavailable",
                    category="upstream",
                    phase="assign_post",
                    http_status=503,
                    remote_state_unknown=True,
                ),
            },
            {"ok": True},
        ]
        provider_1 = ScriptedColabProvider(
            "acc-a",
            eligible_by_account={"acc-a": [T4_STD, L4_STD]},
            outcomes=outcomes_1,
            events=events_1,
            deleted_handles=[],
            clock=clock,
            repo=repo,
        )
        scheduler_1 = Scheduler(
            repo,
            provider_factory=lambda job: provider_1,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        job1 = _make_native_job(repo, spec=L4_STD, account_id="acc-a")
        t1 = clock()
        res1 = _drive_scheduler(scheduler_1, repo, job1["id"], clock, stop_states={"loading", "failed"})
        assert res1["state"] == "loading"
        elapsed_1 = clock() - t1
        assert 90.0 <= elapsed_1 < 95.0

        # Case 2: Fast NO_RUNTIMES denial (2s) with default 15s interval -> waits remaining 13s (total ~15s)
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [T4_STD], "retry_interval_seconds": 15, "max_retries": 5},
        )
        events_2: list[tuple[str, str]] = []
        outcomes_2 = [
            {
                "elapsed": 2.0,
                "error": ColabAllocationError("TUNNEL_DENIED", "NO_RUNTIMES", remote_state_unknown=False),
            },
            {"ok": True},
        ]
        provider_2 = ScriptedColabProvider(
            "acc-a",
            eligible_by_account={"acc-a": [T4_STD, L4_STD]},
            outcomes=outcomes_2,
            events=events_2,
            deleted_handles=[],
            clock=clock,
            repo=repo,
        )
        scheduler_2 = Scheduler(
            repo,
            provider_factory=lambda job: provider_2,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        job2 = _make_native_job(repo, spec=L4_STD, account_id="acc-a")
        t2 = clock()
        res2 = _drive_scheduler(scheduler_2, repo, job2["id"], clock, stop_states={"loading", "failed"})
        assert res2["state"] == "loading"
        elapsed_2 = clock() - t2
        assert 15.0 <= elapsed_2 < 17.0

        # Case 3: Direct unit check when lease is None (pre-create failure) -> uses attempt_started_at
        job3 = _make_native_job(repo, spec=L4_STD, account_id="acc-a")
        t3 = clock()
        job3 = allocation_retry.sync_attempt_state(repo, job3, now=t3)
        job3 = repo.update(
            "jobs",
            job3["id"],
            {"error_code": "colab_network_error", "error_message": "list_specs timeout"},
            "owner",
        )
        deferred = allocation_retry.maybe_defer_allocation_retry(
            repo,
            job3,
            None,
            t3 + 6.0,
            jitter_fn=lambda: 0.0,
        )
        assert deferred is not None
        # Interval 15s minus 6s elapsed = 9s remaining
        assert deferred["retry_not_before_epoch"] == pytest.approx(t3 + 15.0)
        assert deferred["allocation_retry"]["attempt_started_at"] is None
    finally:
        store.engine.dispose()


def test_ineligible_spec_on_account_skipped_without_consuming_retry_budget():
    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "仅T4号")
        _add_account(repo, "acc-b", "有L4号")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [T4_STD, L4_STD], "retry_interval_seconds": 30, "max_retries": 1},
        )
        events: list[tuple[str, str]] = []
        outcomes = [{"ok": True}]
        providers: dict[str, ScriptedColabProvider] = {}

        def provider_factory(job):
            aid = job.get("account_id") or "acc-a"
            if aid not in providers:
                providers[aid] = ScriptedColabProvider(
                    aid,
                    eligible_by_account={"acc-a": [T4_STD], "acc-b": [T4_STD, L4_STD]},
                    outcomes=outcomes,
                    events=events,
                    deleted_handles=[],
                    clock=clock,
                )
            return providers[aid]

        scheduler = Scheduler(
            repo,
            provider_factory=provider_factory,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        job = _make_native_job(repo, spec=L4_STD, account_id=None)
        result = _drive_scheduler(scheduler, repo, job["id"], clock, stop_states={"loading", "failed"})
        assert result["state"] == "loading"
        assert result["account_id"] == "acc-b"
        assert result["requested_spec"]["key"] == L4_STD
        # Skipping acc-a|L4 did not waste retries_used!
        assert result["allocation_retry"]["retries_used"] == 0
    finally:
        store.engine.dispose()


def test_creation_batch_propagates_fallback_spec_and_instant_cancel_works(monkeypatch):
    store, repo = _make_store()
    clock = FakeClock()
    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    try:
        _add_account(repo, "acc-a", "主号A")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [T4_STD, L4_STD], "retry_interval_seconds": 30, "max_retries": 5},
        )
        events: list[tuple[str, str]] = []
        outcomes = [
            {"error": ColabAllocationError("TUNNEL_DENIED", "NO_RUNTIMES", remote_state_unknown=False)},
            {"ok": True},
        ]
        provider = ScriptedColabProvider(
            "acc-a",
            eligible_by_account={"acc-a": [T4_STD, L4_STD]},
            outcomes=outcomes,
            events=events,
            deleted_handles=[],
            clock=clock,
        )
        scheduler = Scheduler(
            repo,
            provider_factory=lambda job: provider,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        j1 = _make_creation_job(
            repo, spec=L4_STD, workflow_default=T4_STD, account_id="acc-a", batch_id="b1", queue_order=0, lifecycle="batch"
        )
        j2 = _make_creation_job(
            repo, spec=L4_STD, workflow_default=T4_STD, account_id="acc-a", batch_id="b1", queue_order=1, lifecycle="batch"
        )
        res1 = _drive_scheduler(scheduler, repo, j1["id"], clock, stop_states={"loading", "failed"})
        assert res1["state"] == "loading"
        assert res1["requested_spec"]["key"] == T4_STD
        assert res1["snapshot"]["runtime_compute_spec"] == T4_STD
        # Sibling batch job must have stayed parked (zero parallel GPU create) and aligned to T4_STD!
        j2_after = repo.get("jobs", j2["id"], "owner")
        assert j2_after["state"] in {"queued", "validating", "waiting_for_capacity"}
        assert j2_after["requested_spec"]["key"] == T4_STD
        assert j2_after["snapshot"]["runtime_compute_spec"] == T4_STD
        assert len(events) == 2

        # Instant cancel while waiting for next retry!
        outcomes.append({"error": ColabAllocationError("TUNNEL_DENIED", "NO_RUNTIMES", remote_state_unknown=False)})
        j3 = _make_creation_job(repo, spec=L4_STD, workflow_default=T4_STD, account_id="acc-a", reuse_action="new")
        res3 = _drive_scheduler(scheduler, repo, j3["id"], clock, stop_states={"waiting_for_capacity"}, max_ticks=12)
        # Ensure we hit the post-failure waiting_for_capacity (not initial validating -> waiting)
        while res3.get("retry_not_before_epoch") in (None, 0):
            scheduler.tick()
            res3 = repo.get("jobs", j3["id"], "owner")
        cancelled = scheduler.cancel("owner", j3["id"])
        assert cancelled["state"] == "cancelled"
        assert cancelled["allocation_retry"]["phase"] == "cancelled"
    finally:
        store.engine.dispose()


def test_excluded_jobs_never_retry_and_native_auto_account_apis(monkeypatch):
    store, repo = _make_store()
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    monkeypatch.setenv("NATIVE_COMFY_COMMIT", "a" * 40)
    monkeypatch.setattr(native, "backend", lambda: ("https://internal.example.test", {}))
    monkeypatch.setattr(native, "secret_file", lambda name: "tok")
    monkeypatch.setattr(settings, "native_comfy_url", "https://comfy.example.test")
    monkeypatch.setattr(settings, "native_comfy_backend_url", "https://internal.example.test")
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [T4_STD, L4_STD], "retry_interval_seconds": 30, "max_retries": 5},
        )
        # 1) Smoke job IS eligible (fixed spec), whereas CPU prep and smoke standby reuse are excluded
        smoke = _make_creation_job(repo, spec=L4_STD, workflow_default=T4_STD, account_id="acc-a", system_smoke=True)
        assert allocation_retry.is_retry_eligible_job(smoke) is True
        assert allocation_retry.build_candidate_specs(
            store, "owner", smoke, allocation_retry.allocation_retry_settings(store, "owner")
        ) == [L4_STD]
        smoke_standby = {**smoke, "requested_instance_id": "inst-standby-1"}
        assert allocation_retry.is_retry_eligible_job(smoke_standby) is False
        prep_job = {
            **smoke,
            "system_smoke": False,
            "model_id": "prep-model",
            "workflow_key": "system/prep",
            "prep": True,
            "snapshot": {"prep": True},
        }
        assert allocation_retry.is_retry_eligible_job(prep_job) is False

        # 2) Explicit reuse job is excluded
        reuse_job = _make_creation_job(
            repo, spec=L4_STD, workflow_default=T4_STD, account_id="acc-a", reuse_action="reuse", requested_instance_id="inst-1"
        )
        assert allocation_retry.is_retry_eligible_job(reuse_job) is False

        # 3) Native manual start accepts account_id=None (auto-select)
        admitted = native.admit(
            repo,
            "owner",
            {"account_id": None, "spec": {"key": L4_STD}},
            "idem-native-auto-1",
        )
        assert admitted["auto_select_account"] is True
        assert admitted["account_id"] is None

        # 4) Native API auto_start policy accepts account_id=None and emits auto-select native job
        saved_pol = native_api.save_policy(
            repo,
            "owner",
            {"auto_start": True, "account_id": None, "gpu": L4_STD},
        )
        assert saved_pol["auto_start"] is True
        assert saved_pol["account_id"] is None
        started = native_api.request_start(repo, "owner", None, api_key_label="weak-api")
        assert started["id"] == admitted["id"]  # Reuses active native job cleanly

        # 5) Creation API warm_status exposes allocation_retry
        cr_warm = _make_creation_job(repo, spec=L4_STD, workflow_default=T4_STD, account_id=None)
        cr_warm = repo.update(
            "jobs",
            cr_warm["id"],
            {
                "warmup": True,
                "allocation_retry": {"active": True, "phase": "waiting", "retries_used": 2, "max_retries": 20},
            },
            "owner",
        )
        ws = creation_api.warm_status(repo, cr_warm)
        assert ws["auto_select_account"] is True
        assert ws["allocation_retry"]["retries_used"] == 2
    finally:
        store.engine.dispose()


def test_cancel_during_reconciling_finishes_as_cancelled_without_stale_error(monkeypatch):
    store, repo = _make_store()
    clock = FakeClock()
    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    try:
        _add_account(repo, "acc-a", "主号A")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [T4_STD], "retry_interval_seconds": 25, "max_retries": 5},
        )
        events: list[tuple[str, str]] = []
        outcomes = [
            {
                "error": ColabError(
                    "HTTP 503 upstream",
                    error_code="colab_upstream_unavailable",
                    category="upstream",
                    phase="assign_post",
                    http_status=503,
                    remote_state_unknown=True,
                ),
            },
        ]
        provider = ScriptedColabProvider(
            "acc-a",
            eligible_by_account={"acc-a": [T4_STD, L4_STD]},
            outcomes=outcomes,
            events=events,
            deleted_handles=[],
            clock=clock,
            repo=repo,
        )
        scheduler = Scheduler(
            repo,
            provider_factory=lambda job: provider,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        job = _make_native_job(repo, spec=L4_STD, account_id="acc-a")
        reconciling = _drive_scheduler(
            scheduler, repo, job["id"], clock, stop_states={"cleanup_pending"}, max_ticks=20
        )
        assert reconciling["state"] == "cleanup_pending"
        assert reconciling["allocation_retry"]["phase"] == "reconciling"
        # User clicks "停止排队" while 503 reconciliation fence is still active!
        cancelled = scheduler.cancel("owner", job["id"])
        assert cancelled["allocation_retry"]["phase"] == "cancelled"
        assert cancelled["cleanup_final_state"] == "cancelled"
        # Advance past 60s reconciliation fence -> must finish as cancelled (not failed) with cleared error.
        final = _drive_scheduler(scheduler, repo, job["id"], clock, stop_states={"cancelled", "failed"})
        assert final["state"] == "cancelled"
        assert final["allocation_retry"]["phase"] == "cancelled"
        assert final["error_code"] is None
        assert final["error_message"] is None
        assert len(events) == 1
    finally:
        store.engine.dispose()


def test_excluded_account_never_reused_when_retry_target_disabled(monkeypatch):
    """When the scheduled retry target account becomes disabled during wait, excluded accounts must NEVER be selected."""
    from app.common import APIError
    from app.gpu.instances import InstanceService

    store, repo = _make_store()
    clock = FakeClock()
    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    try:
        _add_account(repo, "acc-a", "鉴权失败号A")
        _add_account(repo, "acc-b", "被禁用目标号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 30, "max_retries": 5},
        )
        events: list[tuple[str, str]] = []
        outcomes = [
            {
                "error": ColabError(
                    "HTTP 401 unauthorized",
                    error_code="colab_auth_failed",
                    category="auth",
                    phase="assign_get",
                    http_status=401,
                    remote_state_unknown=False,
                )
            },
            {"ok": True},
        ]
        providers: dict[str, ScriptedColabProvider] = {}

        def provider_factory(job):
            aid = job.get("account_id") or "acc-a"
            if aid not in providers:
                providers[aid] = ScriptedColabProvider(
                    aid,
                    eligible_by_account={"acc-a": [L4_STD], "acc-b": [L4_STD], "acc-c": [L4_STD]},
                    outcomes=outcomes,
                    events=events,
                    deleted_handles=[],
                    clock=clock,
                )
            return providers[aid]

        scheduler = Scheduler(
            repo,
            provider_factory=provider_factory,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        job = _make_native_job(repo, spec=L4_STD, account_id=None)

        # Drive until acc-a fails with 401 and job is deferred to waiting_for_capacity targeting acc-b.
        waiting = None
        for _ in range(30):
            scheduler.tick()
            cur = repo.get("jobs", job["id"], "owner")
            if cur["state"] == "waiting_for_capacity" and cur.get("retry_target_account_id") == "acc-b":
                waiting = cur
                break
        assert waiting is not None
        assert "acc-a" in waiting["allocation_retry"]["excluded_accounts"]

        # Disable acc-b while the job is waiting -> only excluded acc-a remains enabled in DB!
        repo.update("accounts", "acc-b", {"enabled": False}, "owner")

        # Defense-in-depth check: direct InstanceService.allocate() MUST refuse instead of falling back to acc-a.
        svc = InstanceService(repo, clock=clock)
        with pytest.raises(APIError) as exc_info:
            svc.allocate(waiting)
        assert exc_info.value.code == "ACCOUNT_UNAVAILABLE"

        # Advance past retry wait -> scheduler re-validates and aborts cleanly WITHOUT retrying acc-a!
        clock.now = float(waiting["retry_not_before_epoch"]) + 1.0
        final = _drive_scheduler(scheduler, repo, job["id"], clock, stop_states={"failed", "loading"})
        assert final["state"] == "failed"
        assert final["error_code"] == "ACCOUNT_UNAVAILABLE"
        assert final["allocation_retry"]["phase"] == "aborted"
        assert final["allocation_retry"]["active"] is False
        assert events == [("acc-a", "L4:SHAPE_STANDARD")]

        # Case 2: If a third healthy account acc-c exists, scheduler skips disabled acc-b AND excluded acc-a and succeeds on acc-c.
        _add_account(repo, "acc-c", "健康备用号C")
        repo.update("accounts", "acc-b", {"enabled": True}, "owner")
        events.clear()
        outcomes[:] = [
            {
                "error": ColabError(
                    "HTTP 401 unauthorized",
                    error_code="colab_auth_failed",
                    category="auth",
                    phase="assign_get",
                    http_status=401,
                    remote_state_unknown=False,
                )
            },
            {"ok": True},
        ]
        job2 = _make_native_job(repo, spec=L4_STD, account_id=None)
        waiting2 = None
        for _ in range(30):
            scheduler.tick()
            cur = repo.get("jobs", job2["id"], "owner")
            if cur["state"] == "waiting_for_capacity" and cur.get("retry_target_account_id"):
                waiting2 = cur
                break
        assert waiting2 is not None
        first_failed = events[0][0]
        planned_next = waiting2["retry_target_account_id"]
        assert first_failed in waiting2["allocation_retry"]["excluded_accounts"]
        assert planned_next != first_failed
        remaining_healthy = ({"acc-a", "acc-b", "acc-c"} - {first_failed, planned_next}).pop()
        repo.update("accounts", planned_next, {"enabled": False}, "owner")

        clock.now = float(waiting2["retry_not_before_epoch"]) + 1.0
        done2 = _drive_scheduler(scheduler, repo, job2["id"], clock, stop_states={"loading", "failed"})
        assert done2["state"] == "loading"
        assert done2["account_id"] == remaining_healthy
        assert events == [(first_failed, "L4:SHAPE_STANDARD"), (remaining_healthy, "L4:SHAPE_STANDARD")]
    finally:
        store.engine.dispose()


def test_smoke_allocation_retry_never_switches_gpu_pool(monkeypatch):
    store, repo = _make_store()
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    try:
        clock = FakeClock(4_000.0)
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {
                "enabled": True,
                "gpu_pool": [T4_STD, L4_STD, A100_STD],
                "retry_interval_seconds": 15,
                "max_retries": 3,
            },
        )

        # Workflow smoke job targeting L4 on pinned acc-a
        smoke_job, _ = repo.create_job(
            "owner",
            {"project_id": "proj-smoke", "model_id": "model-1", "workflow_key": "wf/smoke", "workflow_version": "1.0.0"},
            "idem-workflow-smoke-retry",
        )
        smoke_job = repo.update(
            "jobs",
            smoke_job["id"],
            {
                "project_id": "proj-smoke",
                "provider": "colab",
                "instance_pool": "ephemeral",
                "account_id": "acc-a",
                "requested_account_id": "acc-a",
                "execution_policy": {"provider": "colab", "account_id": "acc-a", "lifecycle": "save"},
                "model_id": "model-1",
                "workflow_key": "wf/smoke",
                "workflow_version": "1.0.0",
                "workflow_smoke": True,
                "system_smoke": False,
                "requested_spec": {"key": L4_STD},
                "initial_requested_spec": {"key": L4_STD},
                "max_runtime_minutes": 10,
                "snapshot": {
                    "workflow_smoke": True,
                    "system_smoke": False,
                    "manifest": {
                        "compute_spec": L4_STD,
                        "compute_requirements": {},
                        "parameters": {},
                        "state": "published",
                        "reviewed": True,
                    },
                    "bound_graph": {},
                    "resolved_params": {},
                    "api_graph": {},
                    "dependency_lock": {},
                },
            },
            "owner",
        )
        cfg = allocation_retry.allocation_retry_settings(store, "owner")
        assert allocation_retry.is_retry_eligible_job(smoke_job) is True
        assert allocation_retry.build_candidate_specs(store, "owner", smoke_job, cfg) == [L4_STD]

        events: list[tuple[str, str]] = []
        outcomes = [
            {
                "error": ColabError(
                    "HTTP 503 unavailable",
                    error_code="colab_upstream_unavailable",
                    category="upstream",
                    phase="assign_post",
                    http_status=503,
                    remote_state_unknown=False,
                )
            },
            {"ok": True},
        ]
        providers: dict[str, ScriptedColabProvider] = {}

        def provider_factory(job):
            aid = job.get("account_id") or "acc-a"
            if aid not in providers:
                providers[aid] = ScriptedColabProvider(
                    aid,
                    eligible_by_account={"acc-a": [T4_STD, L4_STD, A100_STD], "acc-b": [T4_STD, L4_STD, A100_STD]},
                    outcomes=outcomes,
                    events=events,
                    deleted_handles=[],
                    clock=clock,
                )
            return providers[aid]

        scheduler = Scheduler(
            repo,
            provider_factory=provider_factory,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        done = _drive_scheduler(scheduler, repo, smoke_job["id"], clock, stop_states={"loading", "failed"})
        assert done["state"] == "loading"
        # Must stay strictly on acc-a and L4 without ever switching to T4 or A100 or acc-b
        assert events == [("acc-a", "L4:SHAPE_STANDARD"), ("acc-a", "L4:SHAPE_STANDARD")]
        assert done["allocation_retry"]["phase"] == "succeeded"
        assert done["allocation_retry"]["retries_used"] == 1
        assert done["allocation_retry"]["candidate_specs"] == [L4_STD]
    finally:
        store.engine.dispose()


def test_reverse_allocation_retry_upward_pool_rotation_and_staged_image_preserved(tmp_path, monkeypatch):
    from app import reverse_stage

    store, repo = _make_store()
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    monkeypatch.setenv("STUDIO_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(reverse_stage.settings, "data_dir", tmp_path, raising=False)
    try:
        clock = FakeClock(5_000.0)
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {
                "enabled": True,
                "gpu_pool": [T4_STD, L4_STD, A100_STD],
                "retry_interval_seconds": 15,
                "max_retries": 5,
            },
        )
        cfg = allocation_retry.allocation_retry_settings(store, "owner")

        # 1) Candidate specs for reverse: strictly upward from selected GPU (T4 filtered out when L4 selected)
        rev_probe = {
            "provider": "colab",
            "job_kind": "image_reverse",
            "model_id": "qwen3-vl-8b-instruct-q4",
            "instance_pool": "creation",
            "requested_spec": L4_STD,
            "initial_requested_spec": L4_STD,
            "execution_policy": {"provider": "colab", "account_id": None, "reuse_action": "new"},
            "reverse_request": {
                "model_key": "qwen3-vl-8b-instruct-q4",
                "target_mode": "create_new",
                "borrowed_native": False,
                "effective_spec": L4_STD,
            },
        }
        assert allocation_retry.is_retry_eligible_job(rev_probe) is True
        assert allocation_retry.build_candidate_specs(store, "owner", rev_probe, cfg) == [L4_STD, A100_STD]

        # 2) CPU WD14 reverse job is excluded (must NEVER escalate free CPU to paid GPU pool)
        cpu_spec = {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"}
        rev_cpu = {
            **rev_probe,
            "model_id": "wd14-swinv2-v3",
            "requested_spec": cpu_spec,
            "initial_requested_spec": cpu_spec,
            "reverse_request": {**rev_probe["reverse_request"], "model_key": "wd14-swinv2-v3", "effective_spec": cpu_spec},
        }
        assert allocation_retry.is_retry_eligible_job(rev_cpu) is False

        # 3) Reverse reuse/borrowed-native jobs are excluded
        rev_reuse = {
            **rev_probe,
            "execution_policy": {"provider": "colab", "account_id": "acc-a", "reuse_action": "reuse", "instance_id": "inst-1"},
            "reverse_request": {**rev_probe["reverse_request"], "target_mode": "reuse_instance"},
        }
        assert allocation_retry.is_retry_eligible_job(rev_reuse) is False
        rev_borrowed = {
            **rev_probe,
            "instance_pool": "native",
            "reverse_request": {**rev_probe["reverse_request"], "borrowed_native": True},
        }
        assert allocation_retry.is_retry_eligible_job(rev_borrowed) is False

        # 4) End-to-end reverse retry: auto-account rotates acc-a -> acc-b on L4, then escalates UP to A100,
        #    while preserving the staged input image across failed allocation attempts!
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (120, 80, 200)).save(buf, format="PNG")
        staged = reverse_stage.stage_image(store, "owner", "upload", buf.getvalue())
        stage_id = staged["staged_image_id"]

        rev_job, _ = repo.create_job(
            "owner",
            {"kind": "image_reverse", "project_id": "proj-rev"},
            "idem-rev-retry-e2e",
            admitted={
                "provider": "colab",
                "project_id": "proj-rev",
                "job_kind": "image_reverse",
                "workflow_key": "tool/image-reverse",
                "workflow_version": "1.0.0",
                "model_id": "qwen3-vl-8b-instruct-q4",
                "execution_policy": {
                    "provider": "colab",
                    "account_id": None,
                    "lifecycle": "smart",
                    "retain_idle_minutes": 15,
                    "max_runtime_minutes": 15,
                    "reuse_action": "new",
                    "instance_id": None,
                },
                "account_id": None,
                "requested_account_id": None,
                "auto_select_account": True,
                "max_runtime_minutes": 15,
                "instance_pool": "creation",
                "requested_spec": L4_STD,
                "initial_requested_spec": L4_STD,
                "reverse_stage_id": stage_id,
                "reverse_request": {
                    "model_key": "qwen3-vl-8b-instruct-q4",
                    "output_style": "english_detailed",
                    "target_mode": "create_new",
                    "target_instance_id": None,
                    "requested_spec_intent": L4_STD,
                    "effective_spec": L4_STD,
                    "borrowed_native": False,
                },
                "reverse_queue_deadline": clock.now + 86400,
                "generation_timeouts": True,
                "unit_rate": 0.1,
                "estimated_units": 1.5,
                "cu_accounting_mode": "session_proportional",
                "snapshot": {"image_reverse": True, "schema_spec": None},
            },
            before_insert=lambda session, row: reverse_stage.bind_stage(session, row, stage_id),
        )

        events: list[tuple[str, str]] = []
        outcomes = [
            {
                "error": ColabError(
                    "HTTP 503 unavailable",
                    error_code="colab_upstream_unavailable",
                    category="upstream",
                    phase="assign_post",
                    http_status=503,
                    remote_state_unknown=False,
                )
            },
            {
                "error": ColabError(
                    "HTTP 503 unavailable",
                    error_code="colab_upstream_unavailable",
                    category="upstream",
                    phase="assign_post",
                    http_status=503,
                    remote_state_unknown=False,
                )
            },
            {"ok": True},
        ]
        providers: dict[str, ScriptedColabProvider] = {}

        def provider_factory(job):
            aid = job.get("account_id") or "acc-a"
            if aid not in providers:
                providers[aid] = ScriptedColabProvider(
                    aid,
                    eligible_by_account={"acc-a": [T4_STD, L4_STD, A100_STD], "acc-b": [T4_STD, L4_STD, A100_STD]},
                    outcomes=outcomes,
                    events=events,
                    deleted_handles=[],
                    clock=clock,
                )
            return providers[aid]

        scheduler = Scheduler(
            repo,
            provider_factory=provider_factory,
            executor_factory=lambda job: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        done = _drive_scheduler(scheduler, repo, rev_job["id"], clock, stop_states={"running", "failed"})
        assert done["state"] == "running"
        assert events == [
            ("acc-a", "L4:SHAPE_STANDARD"),
            ("acc-b", "L4:SHAPE_STANDARD"),
            ("acc-a", "A100:SHAPE_STANDARD"),
        ]
        assert done["reverse_request"]["effective_spec"] == A100_STD
        assert done["allocation_retry"]["phase"] == "succeeded"
        assert done["allocation_retry"]["retries_used"] == 2
        # Staged image MUST still exist on disk until terminal completion/failure!
        assert len(reverse_stage.read_job_image(store, done)) > 0

        # 5) When a reverse retry aborts on 429, staged image IS cleaned up on final failure!
        staged2 = reverse_stage.stage_image(store, "owner", "upload", buf.getvalue())
        stage_id2 = staged2["staged_image_id"]
        rev_job2, _ = repo.create_job(
            "owner",
            {"kind": "image_reverse", "project_id": "proj-rev"},
            "idem-rev-retry-429",
            admitted={
                "provider": "colab",
                "project_id": "proj-rev",
                "job_kind": "image_reverse",
                "workflow_key": "tool/image-reverse",
                "workflow_version": "1.0.0",
                "model_id": "qwen3-vl-8b-instruct-q4",
                "execution_policy": {"provider": "colab", "account_id": "acc-a", "reuse_action": "new"},
                "account_id": "acc-a",
                "requested_account_id": "acc-a",
                "auto_select_account": False,
                "max_runtime_minutes": 15,
                "instance_pool": "creation",
                "requested_spec": L4_STD,
                "initial_requested_spec": L4_STD,
                "reverse_stage_id": stage_id2,
                "reverse_request": {
                    "model_key": "qwen3-vl-8b-instruct-q4",
                    "output_style": "english_detailed",
                    "target_mode": "create_new",
                    "effective_spec": L4_STD,
                    "borrowed_native": False,
                },
                "reverse_queue_deadline": clock.now + 86400,
                "snapshot": {"image_reverse": True, "schema_spec": None},
            },
            before_insert=lambda session, row: reverse_stage.bind_stage(session, row, stage_id2),
        )
        events.clear()
        outcomes[:] = [
            {
                "error": ColabError(
                    "HTTP 429 rate limited",
                    error_code="colab_rate_limited",
                    category="rate_limit",
                    phase="assign_post",
                    http_status=429,
                    remote_state_unknown=False,
                )
            }
        ]
        failed2 = _drive_scheduler(scheduler, repo, rev_job2["id"], clock, stop_states={"failed", "running"})
        assert failed2["state"] == "failed"
        assert failed2["allocation_retry"]["phase"] == "aborted"
        with pytest.raises(APIError):
            reverse_stage.read_job_image(store, failed2)
    finally:
        store.engine.dispose()


def test_workflow_activation_exposes_retrying_smoke_and_reverse_specs_multi_account(monkeypatch):
    from types import SimpleNamespace

    from app import reverse_routes, review_routes
    from app.gpu.specs import spec_id

    store, repo = _make_store()
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")

        # 1) Multi-account auto-select reverse _specs merges specs from usable accounts instead of legacy slot
        queried_accounts: list[str | None] = []

        class FakeProvider:
            def __init__(self, _repo, _owner, *, account_id=None):
                self.account_id = account_id
                queried_accounts.append(account_id)

            def list_specs(self):
                if self.account_id == "acc-a":
                    return [{"key": T4_STD, "eligible": True, "name": "T4"}]
                if self.account_id == "acc-b":
                    return [{"key": L4_STD, "eligible": True, "name": "L4"}]
                raise RuntimeError("legacy slot has no credential")

            def close(self):
                pass

        monkeypatch.setattr(reverse_routes, "GoogleColabProvider", FakeProvider)
        monkeypatch.setattr(
            "app.admission._eligible_colab_accounts",
            lambda _repo, _owner, **kwargs: ([{"account_id": "acc-a"}, {"account_id": "acc-b"}], []),
        )
        specs = reverse_routes._specs(repo, "owner", "colab", None)
        assert set(queried_accounts) == {"acc-a", "acc-b"}
        assert {spec_id(item) for item in specs} == {"T4:SHAPE_STANDARD", "L4:SHAPE_STANDARD"}

        # 2) Workflow activation treats a smoke job in waiting_for_capacity as active/reusable and exposes allocation_retry
        model = repo.create(
            "models",
            "owner",
            {
                "model_id": "model-smoke-1",
                "source": "https://huggingface.co/example/model",
                "license": "apache-2.0",
                "review_approved": True,
                "license_accepted": True,
                "enabled": True,
                "revision": "rev-1",
            },
        )
        wf = repo.create(
            "workflows",
            "owner",
            {
                "model_id": model["model_id"],
                "workflow_key": "wf/test-smoke",
                "workflow_version": "1.0.0",
                "state": "validated",
                "active": False,
                "review_approved": True,
                "sha256": "wf-sha-1",
                "manifest": {
                    "compute_spec": L4_STD,
                    "parameters": {},
                    "max_runtime_minutes": 10,
                    "dependencies": {
                        "comfyui_commit": "a" * 40,
                        "weight_files": [],
                    },
                },
            },
        )
        smoke_job, _ = repo.create_job(
            "owner",
            {"project_id": "proj-1", "workflow_key": "wf/test-smoke"},
            "idem-act-smoke-retry",
        )
        sig = review_routes._smoke_compatibility_signature(wf["id"], wf, model["revision"])
        repo.update(
            "jobs",
            smoke_job["id"],
            {
                "project_id": "proj-1",
                "state": "waiting_for_capacity",
                "target_workflow_id": wf["id"],
                "target_model_id": model["model_id"],
                "workflow_key": "wf/test-smoke",
                "workflow_version": "1.0.0",
                "workflow_smoke": True,
                "smoke_compatibility_signature": sig,
                "max_runtime_minutes": 10,
                "snapshot": {
                    "workflow_smoke": True,
                    "target_workflow_id": wf["id"],
                    "target_model_id": model["model_id"],
                    "workflow_sha256": "wf-sha-1",
                    "model_revision": "rev-1",
                },
                "allocation_retry": {
                    "enabled": True,
                    "active": True,
                    "phase": "waiting",
                    "attempt": 2,
                    "retries_used": 1,
                    "max_retries": 20,
                    "next_retry_at": 9999.0,
                    "candidate_specs": [L4_STD],
                    "next_spec": L4_STD,
                    "next_account_id": "acc-a",
                    "next_account_alias": "主号A",
                },
            },
            "owner",
        )
        req = SimpleNamespace(state=SimpleNamespace(request_id="req-act-1"))
        res = review_routes.workflow_activation(wf["id"], req, {"id": "owner", "role": "admin"}, store)
        payload = res.body
        import json as _json

        body = _json.loads(payload)["data"]
        smoke_step = next(s for s in body["steps"] if s["key"] == "real_smoke")
        assert smoke_step["running"] is True
        assert smoke_step["failed"] is False
        assert body["smoke"]["state"] == "waiting_for_capacity"
        assert body["smoke"]["reusable"] is True
        assert body["smoke"]["acceptance_state"] == "pending"
        assert body["smoke"]["allocation_retry"]["active"] is True
        assert body["smoke"]["allocation_retry"]["candidate_specs"] == [L4_STD]
    finally:
        store.engine.dispose()


def test_reverse_sweep_stages_preserves_image_during_allocation_retry_cleanup(tmp_path, monkeypatch):
    import io

    from app import reverse_stage
    from PIL import Image

    monkeypatch.setattr(reverse_stage.settings, "data_dir", tmp_path)
    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 5},
            now=clock.now,
        )

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (10, 120, 220)).save(buf, format="PNG")
        staged = reverse_stage.stage_image(store, "owner", "upload", buf.getvalue())
        stage_id = staged["staged_image_id"]

        rev_job, _ = repo.create_job(
            "owner",
            {"kind": "image_reverse", "project_id": "proj-rev"},
            "idem-rev-sweep-preserve",
            admitted={
                "provider": "colab",
                "project_id": "proj-rev",
                "job_kind": "image_reverse",
                "workflow_key": "tool/image-reverse",
                "workflow_version": "1.0.0",
                "model_id": "qwen3-vl-8b-instruct-q4",
                "execution_policy": {"provider": "colab", "account_id": None, "reuse_action": "new"},
                "account_id": None,
                "requested_account_id": None,
                "auto_select_account": True,
                "max_runtime_minutes": 15,
                "instance_pool": "creation",
                "requested_spec": L4_STD,
                "initial_requested_spec": L4_STD,
                "reverse_stage_id": stage_id,
                "reverse_request": {
                    "model_key": "qwen3-vl-8b-instruct-q4",
                    "output_style": "english_detailed",
                    "target_mode": "create_new",
                    "effective_spec": L4_STD,
                    "borrowed_native": False,
                },
                "reverse_queue_deadline": clock.now + 86400,
                "generation_timeouts": True,
                "snapshot": {"image_reverse": True, "schema_spec": None},
            },
            before_insert=lambda session, row: reverse_stage.bind_stage(session, row, stage_id),
        )

        # Put job into cleaning_up and cleanup_pending with retry initially disabled:
        # toggling retry ON during cleanup must still preserve the staged image.
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": False, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 5},
            now=clock.now,
        )
        repo.update("jobs", rev_job["id"], {"state": "cleaning_up", "cleanup_final_state": "failed"}, "owner")
        reverse_stage.sweep_stages(store, clock.now)
        assert len(reverse_stage.read_job_image(store, rev_job)) > 0

        repo.update("jobs", rev_job["id"], {"state": "cleanup_pending", "cleanup_final_state": "failed"}, "owner")
        reverse_stage.sweep_stages(store, clock.now)
        assert len(reverse_stage.read_job_image(store, rev_job)) > 0

        # Enabling retry mid-cleanup and deferring back to waiting_for_capacity still finds the staged image
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 5},
            now=clock.now,
        )
        repo.update("jobs", rev_job["id"], {"error_code": "colab_upstream_unavailable"}, "owner")
        deferred = allocation_retry.maybe_defer_allocation_retry(
            repo, repo.get("jobs", rev_job["id"], "owner"), None, clock.now
        )
        assert deferred is not None and deferred["state"] == "waiting_for_capacity"
        assert len(reverse_stage.read_job_image(store, deferred)) > 0

        # Once job completes or reaches terminal failed, sweep_stages deletes the staged image
        repo.update("jobs", rev_job["id"], {"state": "failed"}, "owner")
        reverse_stage.sweep_stages(store, clock.now)
        with pytest.raises(APIError):
            reverse_stage.read_job_image(store, rev_job)
    finally:
        store.engine.dispose()


def test_pre_post_auth_revoked_closes_lease_cleanly_and_fails_over_to_healthy_account():
    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 5},
            now=clock.now,
        )

        # Create explicit Colab credentials for both accounts so credential_lifecycle sees acc-a revoked
        cred_a = repo.create(
            "credentials",
            "owner",
            {
                "provider": "google",
                "purpose": "colab",
                "account_id": "acc-a",
                "auth_channel": "colab_cli",
                "client_id": "764086051850-fixture",
                "encrypted_client_secret": "enc-secret",
                "encrypted_access_token": "enc-access-a",
                "encrypted_refresh_token": "enc-refresh-a",
                "expires_at": clock.now + 3600,
            },
        )
        repo.create(
            "credentials",
            "owner",
            {
                "provider": "google",
                "purpose": "colab",
                "account_id": "acc-b",
                "auth_channel": "colab_cli",
                "client_id": "764086051850-fixture",
                "encrypted_client_secret": "enc-secret",
                "encrypted_access_token": "enc-access-b",
                "encrypted_refresh_token": "enc-refresh-b",
                "expires_at": clock.now + 3600,
            },
        )

        job = _make_native_job(repo, spec=L4_STD, account_id=None)
        events: list[tuple[str, str]] = []

        class AuthRevokingProvider:
            def __init__(self, aid: str):
                self.aid = aid

            def list_specs(self):
                return [{"key": L4_STD, "eligible": True}]

            def create(self, spec, request_id, job_id, runtime_id):
                events.append((self.aid, f"{spec['key']['accelerator']}:{spec['key']['shape']}"))
                if self.aid == "acc-a":
                    # Simulate OAuth refresh discovering revocation strictly before POST
                    repo.update(
                        "credentials",
                        cred_a["id"],
                        {
                            "auth_state": "reauth_required",
                            "auth_subreason": "token_expired_or_revoked",
                            "connected": False,
                        },
                        "owner",
                    )
                    raise ColabError(
                        "Google 授权已过期或被撤销",
                        error_code="colab_auth_revoked",
                        category="auth",
                        phase="auth",
                        http_status=401,
                        remote_state_unknown=False,
                    )
                return {"runtime_name": f"runtimes/{runtime_id}", "ready": True, "runtime_spec": spec}

            def inspect(self, handle):
                return {"ready": True, "deleted": False, "runtime_spec": {"key": L4_STD}}

            def delete(self, handle):
                return True

        scheduler = Scheduler(
            repo,
            provider_factory=lambda j: AuthRevokingProvider(j.get("account_id") or "acc-a"),
            executor_factory=lambda j: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        done = _drive_scheduler(scheduler, repo, job["id"], clock, stop_states={"running", "failed"})
        assert done["state"] == "running"
        assert done["account_id"] == "acc-b"
        assert events == [("acc-a", "L4:SHAPE_STANDARD"), ("acc-b", "L4:SHAPE_STANDARD")]
        # Unallocated acc-a lease must be cleanly deleted, never quarantined
        leases_a = [row for row in repo.list("leases", "owner") if row.get("account_id") == "acc-a"]
        assert leases_a and all(row["state"] == "deleted" for row in leases_a)
        assert all(row.get("remote_delete_source") == "pre_post_unallocated" for row in leases_a)
    finally:
        store.engine.dispose()


def test_reverse_auto_account_selects_account_supporting_requested_gpu_without_retry(tmp_path, monkeypatch):
    import io
    import json as _json
    from types import SimpleNamespace

    from app import reverse_routes, reverse_stage
    from PIL import Image

    monkeypatch.setattr(reverse_stage.settings, "data_dir", tmp_path)
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    store, repo = _make_store()
    clock = FakeClock()
    try:
        # Allocation retry remains disabled (the default)
        assert allocation_retry.allocation_retry_settings(store, "owner")["enabled"] is False
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        proj = store.create("projects", "owner", {"name": "RevProj"})

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (200, 100, 50)).save(buf, format="PNG")
        staged = reverse_stage.stage_image(store, "owner", "upload", buf.getvalue())

        class RouteFakeProvider:
            def __init__(self, _repo, _owner, *, account_id=None):
                self.account_id = account_id

            def list_specs(self):
                if self.account_id == "acc-a":
                    return [{"key": T4_STD, "eligible": True, "name": "T4"}]
                if self.account_id == "acc-b":
                    return [{"key": L4_STD, "eligible": True, "name": "L4"}]
                return []

            def close(self):
                pass

        monkeypatch.setattr(reverse_routes, "GoogleColabProvider", RouteFakeProvider)
        monkeypatch.setattr(
            "app.admission._eligible_colab_accounts",
            lambda _repo, _owner, **kwargs: ([{"account_id": "acc-a"}, {"account_id": "acc-b"}], []),
        )
        monkeypatch.setattr(
            reverse_routes,
            "_validate_allocation",
            lambda _repo, _user, body: {"provider": body["provider"], "account_id": body.get("account_id")},
        )
        monkeypatch.setattr(reverse_routes, "_check_cost", lambda *args, **kwargs: None)

        req = SimpleNamespace(state=SimpleNamespace(request_id="req-rev-auto-spec"))
        resp = reverse_routes.submit(
            {
                "project_id": proj["id"],
                "staged_image_id": staged["staged_image_id"],
                "model_key": "qwen3-vl-8b-instruct-q4",
                "output_style": "english_detailed",
                "provider": "colab",
                "account_id": None,
                "target_mode": "create_new",
                "compute_spec": L4_STD,
            },
            req,
            idempotency_key="idem-rev-auto-l4",
            user={"id": "owner", "role": "admin"},
            store=store,
        )
        created_id = _json.loads(resp.body)["data"]["id"]
        saved_job = repo.get("jobs", created_id, "owner")
        assert saved_job["eligible_account_ids"] == ["acc-b"]

        events: list[tuple[str, str]] = []
        providers: dict[str, ScriptedColabProvider] = {}
        outcomes = [{"ok": True}]

        def provider_factory(j):
            aid = j.get("account_id") or "acc-a"
            if aid not in providers:
                providers[aid] = ScriptedColabProvider(
                    aid,
                    eligible_by_account={"acc-a": [T4_STD], "acc-b": [L4_STD]},
                    outcomes=outcomes,
                    events=events,
                    deleted_handles=[],
                    clock=clock,
                )
            return providers[aid]

        scheduler = Scheduler(
            repo,
            provider_factory=provider_factory,
            executor_factory=lambda j: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        done = _drive_scheduler(scheduler, repo, created_id, clock, stop_states={"running", "failed"})
        assert done["state"] == "running", (done.get("error_code"), done.get("error_message"))
        assert done["account_id"] == "acc-b"
        assert events == [("acc-b", "L4:SHAPE_STANDARD")]
    finally:
        store.engine.dispose()


def test_prior_unknown_create_followed_by_auth_revoked_quarantines_instead_of_deleting():
    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 5},
            now=clock.now,
        )
        cred_a = repo.create(
            "credentials",
            "owner",
            {
                "provider": "google",
                "purpose": "colab",
                "account_id": "acc-a",
                "auth_channel": "colab_cli",
                "client_id": "764086051850-fixture",
                "encrypted_client_secret": "enc-secret",
                "encrypted_access_token": "enc-access-a",
                "encrypted_refresh_token": "enc-refresh-a",
                "expires_at": clock.now + 3600,
            },
        )
        repo.create(
            "credentials",
            "owner",
            {
                "provider": "google",
                "purpose": "colab",
                "account_id": "acc-b",
                "auth_channel": "colab_cli",
                "client_id": "764086051850-fixture",
                "encrypted_client_secret": "enc-secret",
                "encrypted_access_token": "enc-access-b",
                "encrypted_refresh_token": "enc-refresh-b",
                "expires_at": clock.now + 3600,
            },
        )

        job = _make_native_job(repo, spec=L4_STD, account_id=None)
        create_calls: list[str] = []
        acc_a_attempts = {"n": 0}

        class UncertainThenRevokedProvider:
            def __init__(self, aid: str):
                self.aid = aid

            def list_specs(self):
                return [{"key": L4_STD, "eligible": True}]

            def create(self, spec, request_id, job_id, runtime_id):
                create_calls.append(self.aid)
                if self.aid == "acc-a":
                    acc_a_attempts["n"] += 1
                    if acc_a_attempts["n"] == 1:
                        # Attempt 1: POST response lost -> remote state is unknown
                        raise ColabError(
                            "assign POST timed out",
                            error_code="colab_assign_timeout",
                            category="timeout",
                            phase="assign_post",
                            remote_state_unknown=True,
                        )
                    # Attempt 2: OAuth revoked before sending a second POST
                    repo.update(
                        "credentials",
                        cred_a["id"],
                        {
                            "auth_state": "reauth_required",
                            "auth_subreason": "token_expired_or_revoked",
                            "connected": False,
                        },
                        "owner",
                    )
                    raise ColabError(
                        "Google 授权已过期或被撤销",
                        error_code="colab_auth_revoked",
                        category="auth",
                        phase="auth",
                        http_status=401,
                        remote_state_unknown=False,
                    )
                return {"runtime_name": f"runtimes/{runtime_id}", "ready": True, "runtime_spec": spec}

            def inspect(self, handle):
                if self.aid == "acc-a":
                    raise RuntimeError("transient inspect failure while checking attempt 1")
                return {"ready": True, "deleted": False, "runtime_spec": {"key": L4_STD}}

            def delete(self, handle):
                return True

        scheduler = Scheduler(
            repo,
            provider_factory=lambda j: UncertainThenRevokedProvider(j.get("account_id") or "acc-a"),
            executor_factory=lambda j: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True, create_retries=2),
            clock=clock,
        )
        done = _drive_scheduler(scheduler, repo, job["id"], clock, stop_states={"running", "failed"})
        assert done["state"] == "failed"
        assert done["error_code"] == "colab_auth_revoked"
        assert create_calls == ["acc-a", "acc-a"]
        leases_a = [row for row in repo.list("leases", "owner") if row.get("account_id") == "acc-a"]
        assert len(leases_a) == 1
        assert leases_a[0]["state"] == "quarantined"
        assert leases_a[0].get("quarantine_reason") == "credential_revoked"
        assert leases_a[0].get("prior_create_remote_unknown") is True
        assert leases_a[0].get("allocation_reconciliation") != "pre_post_unallocated"
        assert not [row for row in repo.list("leases", "owner") if row.get("account_id") == "acc-b"]
    finally:
        store.engine.dispose()


def test_reverse_specs_respect_project_scope_and_empty_eligible_intersection_fails_closed(tmp_path, monkeypatch):
    import io
    from types import SimpleNamespace

    from app import reverse_routes, reverse_stage
    from app.gpu.specs import spec_id
    from PIL import Image

    monkeypatch.setattr(reverse_stage.settings, "data_dir", tmp_path)
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    store, repo = _make_store()
    clock = FakeClock()
    try:
        proj_p1 = store.create("projects", "owner", {"name": "Project P1"})
        proj_other = store.create("projects", "owner", {"name": "Other Project"})
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        # Restrict acc-b so it is NOT allowed on proj_p1
        repo.update("accounts", "acc-b", {"allowed_project_ids": [proj_other["id"]]}, "owner")
        for aid in ("acc-a", "acc-b"):
            repo.create(
                "credentials",
                "owner",
                {
                    "provider": "google",
                    "purpose": "colab",
                    "account_id": aid,
                    "auth_channel": "colab_cli",
                    "client_id": "764086051850-fixture",
                    "encrypted_client_secret": "enc-secret",
                    "encrypted_access_token": f"enc-access-{aid}",
                    "encrypted_refresh_token": f"enc-refresh-{aid}",
                    "expires_at": clock.now + 3600,
                },
            )

        class ProjectScopedProvider:
            def __init__(self, _repo, _owner, *, account_id=None):
                self.account_id = account_id

            def list_specs(self):
                if self.account_id == "acc-a":
                    return [{"key": T4_STD, "eligible": True, "name": "T4"}]
                if self.account_id == "acc-b":
                    return [{"key": L4_STD, "eligible": True, "name": "L4"}]
                return []

            def close(self):
                pass

        monkeypatch.setattr(reverse_routes, "GoogleColabProvider", ProjectScopedProvider)
        monkeypatch.setattr(reverse_routes, "_check_cost", lambda *args, **kwargs: None)

        # 1) Specs query scoped to proj_p1 excludes acc-b's L4
        specs_p1 = reverse_routes._specs(repo, "owner", "colab", None, project_id=proj_p1["id"])
        assert {spec_id(item) for item in specs_p1} == {"T4:SHAPE_STANDARD"}

        # Submitting L4 on proj_p1 fails immediately at admission with REVERSE_COMPUTE_UNAVAILABLE
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (100, 150, 200)).save(buf, format="PNG")
        staged = reverse_stage.stage_image(store, "owner", "upload", buf.getvalue())
        req = SimpleNamespace(state=SimpleNamespace(request_id="req-proj-scope"))
        with pytest.raises(APIError) as exc_info:
            reverse_routes.submit(
                {
                    "project_id": proj_p1["id"],
                    "staged_image_id": staged["staged_image_id"],
                    "model_key": "qwen3-vl-8b-instruct-q4",
                    "output_style": "english_detailed",
                    "provider": "colab",
                    "account_id": None,
                    "target_mode": "create_new",
                    "compute_spec": L4_STD,
                },
                req,
                idempotency_key="idem-proj-scope-l4",
                user={"id": "owner", "role": "admin"},
                store=store,
            )
        assert exc_info.value.code == "REVERSE_COMPUTE_UNAVAILABLE"

        # 2) If a queued job's eligible_account_ids intersection with legal accounts becomes empty,
        #    allocation fails closed instead of falling back to incompatible acc-a.
        staged2 = reverse_stage.stage_image(store, "owner", "upload", buf.getvalue())
        job_empty, _ = repo.create_job(
            "owner",
            {"kind": "image_reverse", "project_id": proj_p1["id"]},
            "idem-empty-eligible-intersection",
            admitted={
                "provider": "colab",
                "project_id": proj_p1["id"],
                "job_kind": "image_reverse",
                "workflow_key": "tool/image-reverse",
                "workflow_version": "1.0.0",
                "model_id": "qwen3-vl-8b-instruct-q4",
                "execution_policy": {"provider": "colab", "account_id": None, "reuse_action": "new"},
                "account_id": None,
                "requested_account_id": None,
                "auto_select_account": True,
                "eligible_account_ids": ["acc-b"],
                "max_runtime_minutes": 15,
                "instance_pool": "creation",
                "requested_spec": L4_STD,
                "initial_requested_spec": L4_STD,
                "reverse_stage_id": staged2["staged_image_id"],
                "reverse_request": {
                    "model_key": "qwen3-vl-8b-instruct-q4",
                    "output_style": "english_detailed",
                    "target_mode": "create_new",
                    "effective_spec": L4_STD,
                    "borrowed_native": False,
                },
                "reverse_queue_deadline": clock.now + 86400,
                "generation_timeouts": True,
                "snapshot": {"image_reverse": True, "schema_spec": None},
            },
            before_insert=lambda session, row: reverse_stage.bind_stage(session, row, staged2["staged_image_id"]),
        )
        events: list[tuple[str, str]] = []
        scheduler = Scheduler(
            repo,
            provider_factory=lambda j: ScriptedColabProvider(
                j.get("account_id") or "acc-a",
                eligible_by_account={"acc-a": [T4_STD], "acc-b": [L4_STD]},
                outcomes=[{"ok": True}],
                events=events,
                deleted_handles=[],
                clock=clock,
            ),
            executor_factory=lambda j: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True),
            clock=clock,
        )
        done = _drive_scheduler(scheduler, repo, job_empty["id"], clock, stop_states={"running", "failed"})
        assert done["state"] == "failed"
        assert done["error_code"] == "REVERSE_COMPUTE_UNAVAILABLE"
        assert events == []
        assert repo.list("leases", "owner") == []
    finally:
        store.engine.dispose()


def test_process_exit_after_tunnel_post_reconciles_on_restart_and_never_deletes_on_oauth_revoked(monkeypatch):
    import httpx
    from app.gpu.colab import GoogleColabProvider
    from app.gpu.google import GoogleCredentialRevokedError, GoogleService

    store, repo = _make_store()
    clock = FakeClock()
    monkeypatch.setattr("app.gpu.colab.time.time", lambda: clock.now)
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 5},
            now=clock.now,
        )
        cred_a = repo.create(
            "credentials",
            "owner",
            {
                "provider": "google",
                "purpose": "colab",
                "account_id": "acc-a",
                "auth_channel": "colab_cli",
                "client_id": "764086051850-fixture",
                "encrypted_client_secret": "enc-secret",
                "encrypted_access_token": "enc-access-a",
                "encrypted_refresh_token": "enc-refresh-a",
                "expires_at": clock.now + 3600,
            },
        )
        repo.create(
            "credentials",
            "owner",
            {
                "provider": "google",
                "purpose": "colab",
                "account_id": "acc-b",
                "auth_channel": "colab_cli",
                "client_id": "764086051850-fixture",
                "encrypted_client_secret": "enc-secret",
                "encrypted_access_token": "enc-access-b",
                "encrypted_refresh_token": "enc-refresh-b",
                "expires_at": clock.now + 3600,
            },
        )

        job = _make_native_job(repo, spec=L4_STD, account_id=None)
        post_calls: list[str] = []
        auth_state = {"revoked": False}

        def fake_access_token(self, purpose="colab", *, refresh_mode=None, failed_token=None):
            if self.account_id == "acc-a" and auth_state["revoked"]:
                updated_cred = repo.update(
                    "credentials",
                    cred_a["id"],
                    {
                        "auth_state": "reauth_required",
                        "auth_subreason": "token_expired_or_revoked",
                        "auth_error_code": "invalid_grant",
                        "auth_error_message": "Google 授权已过期或被撤销",
                        "connected": False,
                    },
                    "owner",
                )
                raise GoogleCredentialRevokedError(updated_cred, purpose, self.account_id, http_status=400)
            return f"tok-{self.account_id}"

        monkeypatch.setattr(GoogleService, "access_token", fake_access_token)

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/tun/m/ccu-info":
                return httpx.Response(200, json={"eligibleGpus": ["L4"], "currentBalance": 100})
            if request.url.path == "/tun/m/assign" and request.method == "GET":
                return httpx.Response(200, json={"token": "xsrf-crash", "nbh": request.url.params["nbh"]})
            if request.url.path == "/tun/m/assign" and request.method == "POST":
                post_calls.append(request.url.params["nbh"])
                # Remote received POST; simulate scheduler process exiting before writeback.
                raise SystemExit("simulated process exit after POST")
            raise AssertionError(f"unexpected request {request.method} {request.url.path}")

        client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            def make_provider(j):
                return GoogleColabProvider(
                    repo,
                    "owner",
                    account_id=j.get("account_id") or "acc-a",
                    client=client,
                )

            sched1 = Scheduler(
                repo,
                provider_factory=make_provider,
                executor_factory=lambda j: MockGPUExecutor(),
                config=GpuConfig(enabled=True, real_enabled=True, create_retries=2),
                clock=clock,
            )
            with pytest.raises(SystemExit):
                for _ in range(10):
                    sched1.tick()

            assert len(post_calls) == 1
            leases_after_crash = [row for row in repo.list("leases", "owner") if row.get("account_id") == "acc-a"]
            assert len(leases_after_crash) == 1
            assert leases_after_crash[0].get("create_in_flight") is True
            assert leases_after_crash[0].get("tunnel_post_sent") is True
            assert leases_after_crash[0].get("prior_create_remote_unknown") is None

            # Restart scheduler; OAuth on acc-a is now revoked.
            auth_state["revoked"] = True
            clock.advance(5)
            sched2 = Scheduler(
                repo,
                provider_factory=make_provider,
                executor_factory=lambda j: MockGPUExecutor(),
                config=GpuConfig(enabled=True, real_enabled=True, create_retries=2),
                clock=clock,
            )
            done = _drive_scheduler(sched2, repo, job["id"], clock, stop_states={"running", "failed"})
            assert done["state"] == "failed"
            assert done["error_code"] == "colab_auth_revoked"
            assert len(post_calls) == 1
            leases_a = [row for row in repo.list("leases", "owner") if row.get("account_id") == "acc-a"]
            assert len(leases_a) == 1
            assert leases_a[0]["state"] == "quarantined"
            assert leases_a[0].get("quarantine_reason") == "credential_revoked"
            assert leases_a[0].get("prior_create_remote_unknown") is True
            assert leases_a[0].get("create_in_flight") is False
            assert leases_a[0].get("allocation_reconciliation") != "pre_post_unallocated"
            assert not [row for row in repo.list("leases", "owner") if row.get("account_id") == "acc-b"]
        finally:
            client.close()
    finally:
        store.engine.dispose()


def test_process_exit_after_generic_create_keeps_lease_in_cleanup_pending_when_reconcile_fails():
    from app.gpu.credential_lifecycle import confirmed_unallocated_lease

    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "小号B")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 5},
            now=clock.now,
        )
        job = _make_native_job(repo, spec=L4_STD, account_id=None)
        create_calls: list[str] = []
        inspect_calls: list[str] = []

        class CrashThenAuthFailProvider:
            def __init__(self, aid: str, *, crashed: bool):
                self.aid = aid
                self.crashed = crashed

            def list_specs(self):
                return [{"key": L4_STD, "eligible": True}]

            def create(self, spec, request_id, job_id, runtime_id):
                create_calls.append(self.aid)
                if not self.crashed:
                    raise SystemExit("simulated crash mid-v1beta-create")
                raise AssertionError("restart must reconcile old create before issuing another create")

            def inspect(self, handle):
                inspect_calls.append(self.aid)
                raise ColabError(
                    "HTTP 401 auth failed",
                    error_code="colab_auth_failed",
                    category="auth",
                    phase="auth",
                    http_status=401,
                    remote_state_unknown=False,
                )

            def delete(self, handle):
                return False

        sched1 = Scheduler(
            repo,
            provider_factory=lambda j: CrashThenAuthFailProvider(j.get("account_id") or "acc-a", crashed=False),
            executor_factory=lambda j: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True, create_retries=2),
            clock=clock,
        )
        with pytest.raises(SystemExit):
            for _ in range(10):
                sched1.tick()
        assert create_calls == ["acc-a"]

        # Restart with a fresh scheduler; inspect fails with non-revoked 401.
        clock.advance(5)
        sched2 = Scheduler(
            repo,
            provider_factory=lambda j: CrashThenAuthFailProvider(j.get("account_id") or "acc-a", crashed=True),
            executor_factory=lambda j: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True, create_retries=2),
            clock=clock,
        )
        state = _drive_scheduler(sched2, repo, job["id"], clock, stop_states={"cleanup_pending", "failed", "running"}, max_ticks=6)
        assert state["state"] == "cleanup_pending"
        assert create_calls == ["acc-a"]
        assert len(inspect_calls) >= 1
        leases_a = [row for row in repo.list("leases", "owner") if row.get("account_id") == "acc-a"]
        assert len(leases_a) == 1
        assert leases_a[0]["state"] == "cleanup_pending"
        assert leases_a[0].get("prior_create_remote_unknown") is True
        assert confirmed_unallocated_lease(leases_a[0]) is False
        assert not [row for row in repo.list("leases", "owner") if row.get("account_id") == "acc-b"]
    finally:
        store.engine.dispose()


def test_reverse_sweep_stages_evicts_fatal_429_and_expired_cleanup_pending_stages(tmp_path, monkeypatch):
    import io
    import time

    from app import reverse_stage
    from PIL import Image

    monkeypatch.setattr(reverse_stage.settings, "data_dir", tmp_path)
    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "主号A")
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": False, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 5},
            now=clock.now,
        )

        def make_rev_job(idem: str, *, auto_select: bool = True):
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (10, 120, 220)).save(buf, format="PNG")
            staged = reverse_stage.stage_image(store, "owner", "upload", buf.getvalue())
            stage_id = staged["staged_image_id"]
            job, _ = repo.create_job(
                "owner",
                {"kind": "image_reverse", "project_id": "proj-rev"},
                idem,
                admitted={
                    "provider": "colab",
                    "project_id": "proj-rev",
                    "job_kind": "image_reverse",
                    "workflow_key": "tool/image-reverse",
                    "workflow_version": "1.0.0",
                    "model_id": "qwen3-vl-8b-instruct-q4",
                    "execution_policy": {
                        "provider": "colab",
                        "account_id": None if auto_select else "acc-a",
                        "reuse_action": "new",
                    },
                    "account_id": None if auto_select else "acc-a",
                    "requested_account_id": None if auto_select else "acc-a",
                    "auto_select_account": auto_select,
                    "max_runtime_minutes": 15,
                    "instance_pool": "creation",
                    "requested_spec": L4_STD,
                    "initial_requested_spec": L4_STD,
                    "reverse_stage_id": stage_id,
                    "reverse_request": {
                        "model_key": "qwen3-vl-8b-instruct-q4",
                        "output_style": "english_detailed",
                        "target_mode": "create_new",
                        "effective_spec": L4_STD,
                        "borrowed_native": False,
                    },
                    "reverse_queue_deadline": time.time() + 172800,
                    "generation_timeouts": True,
                    "snapshot": {"image_reverse": True, "schema_spec": None},
                },
                before_insert=lambda session, row: reverse_stage.bind_stage(session, row, stage_id),
            )
            return job, stage_id

        # 1) Global-fatal 429 in cleanup_pending must be evicted immediately even before bound_expires_at.
        job_429, _ = make_rev_job("idem-rev-429-evict")
        repo.update(
            "jobs",
            job_429["id"],
            {
                "state": "cleanup_pending",
                "cleanup_final_state": "failed",
                "error_code": "colab_rate_limited",
                "error_details": {"http_status": 429, "error_code": "colab_rate_limited"},
            },
            "owner",
        )
        reverse_stage.sweep_stages(store, time.time())
        with pytest.raises(APIError):
            reverse_stage.read_job_image(store, job_429)

        # 2) Retryable error in cleanup_pending is kept before bound_expires_at, then evicted once expired.
        job_retryable, stage_retryable = make_rev_job("idem-rev-expire-evict")
        repo.update(
            "jobs",
            job_retryable["id"],
            {
                "state": "cleanup_pending",
                "cleanup_final_state": "failed",
                "error_code": "colab_assign_timeout",
            },
            "owner",
        )
        stage_row = store.get("reverse_stages", stage_retryable, "owner")
        bound_exp = float(stage_row["bound_expires_at"])
        reverse_stage.sweep_stages(store, bound_exp - 60)
        assert len(reverse_stage.read_job_image(store, job_retryable)) > 0
        reverse_stage.sweep_stages(store, bound_exp + 1)
        with pytest.raises(APIError):
            reverse_stage.read_job_image(store, job_retryable)

        # 3) Pinned single-account account_fatal in cleanup_pending cannot switch accounts -> evicted.
        job_pinned, _ = make_rev_job("idem-rev-pinned-fatal", auto_select=False)
        repo.update(
            "jobs",
            job_pinned["id"],
            {
                "state": "cleanup_pending",
                "cleanup_final_state": "failed",
                "error_code": "colab_quota_exceeded",
            },
            "owner",
        )
        reverse_stage.sweep_stages(store, time.time())
        with pytest.raises(APIError):
            reverse_stage.read_job_image(store, job_pinned)
    finally:
        store.engine.dispose()


def _make_native_ssh_job(repo: Repository, *, spec: dict, account_id: str | None, max_runtime_minutes: int = 60):
    from app.gpu.native_connection import SSH

    job = _make_native_job(repo, spec=spec, account_id=account_id, max_runtime_minutes=max_runtime_minutes)
    policy = {**(job.get("execution_policy") or {}), "native_connection_mode": SSH}
    snapshot = {**(job.get("snapshot") or {}), "native_connection_mode": SSH}
    return repo.update(
        "jobs",
        job["id"],
        {"execution_policy": policy, "snapshot": snapshot},
        "owner",
    )


def _add_cli_ssh_credentials(repo: Repository, account_id: str, monkeypatch):
    from app.gpu.colab import _CLI_PUBLIC_CLIENT_ID
    from app.security import encrypt_secret
    from cryptography.fernet import Fernet

    if not settings.encryption_key:
        monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    for purpose in ("colab", "drive"):
        repo.create(
            "credentials",
            "owner",
            {
                "provider": "google",
                "purpose": purpose,
                "account_id": account_id,
                "client_id": _CLI_PUBLIC_CLIENT_ID,
                "expires_at": 2**31,
                "encrypted_access_token": encrypt_secret("tok"),
                "encrypted_refresh_token": encrypt_secret("ref"),
                "auth_state": "healthy",
            },
        )


def test_native_ssh_cu_unverified_retries_without_consuming_quota_and_dedups_same_attempt(monkeypatch):
    """Transient balance query failures in Native SSH back off independently (10s->20s->30s),
    do not consume max_retries or exclude accounts, reset on recovery, and skip redundant
    second verify_live inside the same allocation attempt.
    """
    import time as _time

    from app.gpu import ccu

    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_cli_ssh_credentials(repo, "acc-a", monkeypatch)
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD, A100_STD], "retry_interval_seconds": 10, "max_retries": 2},
            now=clock.now,
        )
        job = _make_native_ssh_job(repo, spec=L4_STD, account_id="acc-a")

        # Scripted balance samples: attempt 1 ok -> 503 create fail; next 3 attempts fail balance query; then ok!
        sample_script = [120.0, None, None, None, 120.0]
        sample_calls: list[str] = []

        def fake_sample_and_record(r, owner, account, source, **_kw):
            sample_calls.append(f"{account}:{source}")
            val = sample_script.pop(0) if sample_script else 120.0
            with ccu.transaction(r, owner) as session:
                key = ccu._snapshot_key(owner, account)
                if val is None:
                    prev = ccu.setting(session, key)
                    ccu.setting(session, key, {**prev, "error": "sample_failed", "attempted_at": _time.time()}, owner)
                    return None
                data = {"balance": val, "sampled_at": _time.time(), "error": None}
                ccu.setting(session, key, data, owner)
                return data

        monkeypatch.setattr(ccu, "sample_and_record", fake_sample_and_record)

        events: list[tuple[str, str]] = []
        deleted: list[str] = []
        outcomes = [
            {
                "error": ColabError(
                    "HTTP 503",
                    error_code="colab_upstream_unavailable",
                    category="upstream",
                    phase="assign_post",
                    http_status=503,
                    remote_state_unknown=False,
                )
            },
            {"ok": True},
        ]
        providers: dict[str, ScriptedColabProvider] = {}

        def provider_factory(j):
            aid = j.get("account_id") or "acc-a"
            if aid not in providers:
                providers[aid] = ScriptedColabProvider(
                    aid,
                    eligible_by_account={"acc-a": [L4_STD, A100_STD]},
                    outcomes=outcomes,
                    events=events,
                    deleted_handles=deleted,
                    clock=clock,
                    repo=repo,
                )
            return providers[aid]

        sched = Scheduler(
            repo,
            provider_factory=provider_factory,
            executor_factory=lambda j: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True, create_retries=0),
            clock=clock,
        )

        # Drive attempt 1 through 503 failure & cleanup back to waiting_for_capacity (retries_used=1, next=A100_STD).
        for _ in range(20):
            sched.tick()
            cur = repo.get("jobs", job["id"], "owner")
            ar = cur.get("allocation_retry") or {}
            if cur["state"] == "waiting_for_capacity" and ar.get("retries_used") == 1:
                break
            clock.advance(2)
        cur = repo.get("jobs", job["id"], "owner")
        assert cur["state"] == "waiting_for_capacity"
        assert cur["allocation_retry"]["retries_used"] == 1
        assert cur["allocation_retry"]["next_spec"] == A100_STD
        # Attempt 1 verified live balance ONLY ONCE (not twice across waiting_for_capacity + allocating)!
        assert len([c for c in sample_calls if c.endswith(":native_ssh_admission")]) == 1

        # Trigger 3 consecutive CU_UNVERIFIED failures; verify 10s -> 20s -> 30s backoff and untouched retries_used!
        observed_delays: list[float] = []
        for expected_cu_retry, expected_delay in [(1, 10.0), (2, 20.0), (3, 30.0)]:
            cur = repo.get("jobs", job["id"], "owner")
            wait_until = float(cur.get("retry_not_before_epoch") or clock.now)
            if wait_until > clock.now:
                clock.now = wait_until + 0.1
            before = clock.now
            sched.tick()
            after = repo.get("jobs", job["id"], "owner")
            assert after["state"] == "waiting_for_capacity"
            ar = after["allocation_retry"]
            assert ar["active"] is True
            assert ar["phase"] == "waiting"
            assert ar["retries_used"] == 1
            assert ar["cu_unverified_retries"] == expected_cu_retry
            assert ar["last_error_code"] == allocation_retry.CU_UNVERIFIED_CODE
            assert ar["next_spec"] == A100_STD
            assert ar["excluded_accounts"] == {}
            observed_delays.append(round(float(ar["next_retry_at"]) - before, 1))
            assert observed_delays[-1] == expected_delay

        # 4th try recovers balance query and allocates A100_STD successfully with only 1 live sample for this attempt.
        cur = repo.get("jobs", job["id"], "owner")
        clock.now = float(cur["retry_not_before_epoch"]) + 0.1
        admission_before_recovery = len([c for c in sample_calls if c.endswith(":native_ssh_admission")])
        final = _drive_scheduler(sched, repo, job["id"], clock, stop_states={"running", "completed", "failed"}, max_ticks=30)
        assert final["state"] in {"running", "completed"}
        assert final["allocation_retry"]["phase"] == "succeeded"
        assert final["allocation_retry"]["retries_used"] == 1
        assert final["allocation_retry"]["cu_unverified_retries"] == 0
        assert events == [("acc-a", "L4:SHAPE_STANDARD"), ("acc-a", "A100:SHAPE_STANDARD")]
        assert len([c for c in sample_calls if c.endswith(":native_ssh_admission")]) == admission_before_recovery + 1
    finally:
        store.engine.dispose()


def test_native_ssh_cu_unverified_aborts_after_consecutive_and_duration_caps(monkeypatch):
    """Persistent balance query failure must eventually abort cleanly (and update allocation_retry)
    after hitting either CU_UNVERIFIED_MAX_CONSECUTIVE or CU_UNVERIFIED_MAX_DURATION_SECONDS.
    """
    import time as _time

    from app.gpu import ccu

    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    monkeypatch.setattr(allocation_retry, "CU_UNVERIFIED_MAX_CONSECUTIVE", 3)
    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_cli_ssh_credentials(repo, "acc-a", monkeypatch)
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 5},
            now=clock.now,
        )

        def always_fail_sample(r, owner, account, source, **_kw):
            with ccu.transaction(r, owner) as session:
                key = ccu._snapshot_key(owner, account)
                ccu.setting(session, key, {"error": "sample_failed", "attempted_at": _time.time()}, owner)
            return None

        monkeypatch.setattr(ccu, "sample_and_record", always_fail_sample)

        # 1) Consecutive cap (3 retries allowed -> 4th failure aborts cleanly).
        job1 = _make_native_ssh_job(repo, spec=L4_STD, account_id="acc-a")
        sched = Scheduler(
            repo,
            provider_factory=lambda j: ScriptedColabProvider(
                "acc-a", eligible_by_account={"acc-a": [L4_STD]}, outcomes=[], events=[], deleted_handles=[], clock=clock
            ),
            executor_factory=lambda j: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True, create_retries=0),
            clock=clock,
        )
        # Advance queued -> validating -> waiting_for_capacity
        for _ in range(2):
            sched.tick()
        for expected in (1, 2, 3):
            cur = repo.get("jobs", job1["id"], "owner")
            if cur.get("retry_not_before_epoch"):
                clock.now = float(cur["retry_not_before_epoch"]) + 0.1
            sched.tick()
            after = repo.get("jobs", job1["id"], "owner")
            assert after["state"] == "waiting_for_capacity"
            assert after["allocation_retry"]["cu_unverified_retries"] == expected
            assert after["allocation_retry"]["retries_used"] == 0

        # 4th consecutive failure exceeds cap -> clean abort + terminal failed.
        cur = repo.get("jobs", job1["id"], "owner")
        clock.now = float(cur["retry_not_before_epoch"]) + 0.1
        sched.tick()
        aborted1 = repo.get("jobs", job1["id"], "owner")
        assert aborted1["state"] == "failed"
        assert aborted1["error_code"] == allocation_retry.CU_UNVERIFIED_CODE
        assert aborted1["allocation_retry"]["active"] is False
        assert aborted1["allocation_retry"]["phase"] == "aborted"
        assert "上限" in (aborted1["allocation_retry"].get("stop_reason") or "")

        # 2) Duration cap (>= 600s since first failure aborts even if consecutive count < cap).
        monkeypatch.setattr(allocation_retry, "CU_UNVERIFIED_MAX_CONSECUTIVE", 10)
        job2 = _make_native_ssh_job(repo, spec=L4_STD, account_id="acc-a")
        for _ in range(2):
            sched.tick()
        sched.tick()  # 1st failure sets cu_unverified_since
        mid = repo.get("jobs", job2["id"], "owner")
        assert mid["state"] == "waiting_for_capacity"
        assert mid["allocation_retry"]["cu_unverified_retries"] == 1
        clock.advance(allocation_retry.CU_UNVERIFIED_MAX_DURATION_SECONDS + 5.0)
        sched.tick()
        aborted2 = repo.get("jobs", job2["id"], "owner")
        assert aborted2["state"] == "failed"
        assert aborted2["error_code"] == allocation_retry.CU_UNVERIFIED_CODE
        assert aborted2["allocation_retry"]["active"] is False
        assert aborted2["allocation_retry"]["phase"] == "aborted"
        assert "持续" in (aborted2["allocation_retry"].get("stop_reason") or "")
    finally:
        store.engine.dispose()


def test_native_ssh_cu_required_aborts_immediately_and_multi_account_unverified_recovers(monkeypatch):
    """Confirmed 0 CU aborts immediately without retrying, while multi-account pools where all
    accounts temporarily fail balance sampling wait and recover cleanly without excluding accounts.
    """
    import time as _time

    from app.gpu import ccu

    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_account(repo, "acc-b", "备号B")
        _add_cli_ssh_credentials(repo, "acc-a", monkeypatch)
        _add_cli_ssh_credentials(repo, "acc-b", monkeypatch)
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 5},
            now=clock.now,
        )

        # Part 1: Confirmed 0 CU on pinned account -> immediate abort, zero GPU create calls!
        create_events: list[tuple[str, str]] = []

        def zero_cu_sample(r, owner, account, source, **_kw):
            with ccu.transaction(r, owner) as session:
                data = {"balance": 0.0, "sampled_at": _time.time(), "error": None}
                ccu.setting(session, ccu._snapshot_key(owner, account), data, owner)
            return data

        monkeypatch.setattr(ccu, "sample_and_record", zero_cu_sample)
        job_zero = _make_native_ssh_job(repo, spec=L4_STD, account_id="acc-a")
        providers: dict[str, ScriptedColabProvider] = {}

        def _provider_factory(j):
            aid = j.get("account_id") or "acc-a"
            if aid not in providers:
                providers[aid] = ScriptedColabProvider(
                    aid,
                    eligible_by_account={"acc-a": [L4_STD], "acc-b": [L4_STD]},
                    outcomes=[{"ok": True}],
                    events=create_events,
                    deleted_handles=[],
                    clock=clock,
                    repo=repo,
                )
            return providers[aid]

        sched = Scheduler(
            repo,
            provider_factory=_provider_factory,
            executor_factory=lambda j: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True, create_retries=0),
            clock=clock,
        )
        failed_zero = _drive_scheduler(sched, repo, job_zero["id"], clock, stop_states={"failed", "running"}, max_ticks=10)
        assert failed_zero["state"] == "failed"
        assert failed_zero["error_code"] == "NATIVE_SSH_CU_REQUIRED"
        assert failed_zero["allocation_retry"]["active"] is False
        assert failed_zero["allocation_retry"]["phase"] == "aborted"
        assert create_events == []

        # Part 2: Multi-account auto-select where BOTH accounts fail balance query on round 1,
        # then acc-b recovers on round 2 -> succeeds on acc-b with retries_used == 0!
        with ccu.transaction(repo, "owner") as session:
            for aid in ("acc-a", "acc-b"):
                ccu.setting(session, ccu._snapshot_key("owner", aid), {"balance": 50.0, "sampled_at": _time.time(), "error": None}, "owner")
        round_state = {"calls": 0}

        def multi_flaky_sample(r, owner, account, source, **_kw):
            round_state["calls"] += 1
            with ccu.transaction(r, owner) as session:
                key = ccu._snapshot_key(owner, account)
                # First 2 calls (acc-a, acc-b in round 1) both fail; round 2 acc-a still fails, acc-b succeeds!
                if round_state["calls"] <= 2 or account == "acc-a":
                    ccu.setting(session, key, {"error": "sample_failed", "attempted_at": _time.time()}, owner)
                    return None
                data = {"balance": 50.0, "sampled_at": _time.time(), "error": None}
                ccu.setting(session, key, data, owner)
                return data

        monkeypatch.setattr(ccu, "sample_and_record", multi_flaky_sample)
        job_multi = _make_native_ssh_job(repo, spec=L4_STD, account_id=None)
        for _ in range(2):
            sched.tick()
        # Round 1: both accounts fail balance query -> defers cleanly in waiting_for_capacity
        sched.tick()
        waiting = repo.get("jobs", job_multi["id"], "owner")
        assert waiting["state"] == "waiting_for_capacity"
        assert waiting["allocation_retry"]["cu_unverified_retries"] == 1
        assert waiting["allocation_retry"]["retries_used"] == 0
        assert waiting["allocation_retry"]["excluded_accounts"] == {}

        # Round 2: after backoff, acc-a still fails, acc-b recovers and runs!
        clock.now = float(waiting["retry_not_before_epoch"]) + 0.1
        done = _drive_scheduler(sched, repo, job_multi["id"], clock, stop_states={"running", "completed", "failed"}, max_ticks=20)
        assert done["state"] in {"running", "completed"}
        assert done["account_id"] == "acc-b"
        assert done["allocation_retry"]["retries_used"] == 0
        assert done["allocation_retry"]["cu_unverified_retries"] == 0
    finally:
        store.engine.dispose()


def test_native_ssh_cu_unverified_in_allocating_stage_hits_cap_without_resetting(monkeypatch):
    """When waiting_for_capacity passes SSH CU verification but pre-create verification inside
    _allocation() repeatedly fails with NATIVE_SSH_CU_UNVERIFIED, sync_attempt_state() must NOT
    reset cu_unverified_retries or cu_unverified_since back to 0/None, so consecutive and
    duration caps still stop the retry loop.
    """
    import time as _time

    from app.gpu import ccu, native_admission

    monkeypatch.setattr(allocation_retry.random, "uniform", lambda a, b: 0.0)
    monkeypatch.setattr(allocation_retry, "CU_UNVERIFIED_MAX_CONSECUTIVE", 3)
    store, repo = _make_store()
    clock = FakeClock()
    try:
        _add_account(repo, "acc-a", "主号A")
        _add_cli_ssh_credentials(repo, "acc-a", monkeypatch)
        allocation_retry.save_allocation_retry_settings(
            store,
            "owner",
            {"enabled": True, "gpu_pool": [L4_STD], "retry_interval_seconds": 10, "max_retries": 5},
            now=clock.now,
        )

        # Seed a valid balance so waiting_for_capacity passes, then force pre-create recheck & verify_live to fail.
        def good_sample(r, owner, account, source, **_kw):
            with ccu.transaction(r, owner) as session:
                data = {"balance": 50.0, "sampled_at": _time.time(), "error": None}
                ccu.setting(session, ccu._snapshot_key(owner, account), data, owner)
            return data

        monkeypatch.setattr(ccu, "sample_and_record", good_sample)

        orig_recheck = native_admission.recheck_live
        orig_verify = native_admission.verify_live
        phase_state = {"in_allocating": False}

        def flaky_recheck(r, owner, account, sample_version):
            if phase_state["in_allocating"]:
                raise native_admission.error(native_admission.CU_UNVERIFIED)
            return orig_recheck(r, owner, account, sample_version)

        def flaky_verify(r, owner, account):
            if phase_state["in_allocating"]:
                raise native_admission.error(native_admission.CU_UNVERIFIED)
            return orig_verify(r, owner, account)

        monkeypatch.setattr(native_admission, "recheck_live", flaky_recheck)
        monkeypatch.setattr(native_admission, "verify_live", flaky_verify)

        create_events: list[tuple[str, str]] = []
        provider = ScriptedColabProvider(
            "acc-a",
            eligible_by_account={"acc-a": [L4_STD]},
            outcomes=[{"ok": True}],
            events=create_events,
            deleted_handles=[],
            clock=clock,
            repo=repo,
        )
        sched = Scheduler(
            repo,
            provider_factory=lambda j: provider,
            executor_factory=lambda j: MockGPUExecutor(),
            config=GpuConfig(enabled=True, real_enabled=True, create_retries=0),
            clock=clock,
        )

        job = _make_native_ssh_job(repo, spec=L4_STD, account_id="acc-a")
        # queued -> validating -> waiting_for_capacity
        for _ in range(2):
            sched.tick()

        observed_delays: list[float] = []
        for expected_retry, expected_delay in ((1, 10.0), (2, 20.0), (3, 30.0)):
            cur = repo.get("jobs", job["id"], "owner")
            if cur.get("retry_not_before_epoch"):
                clock.now = float(cur["retry_not_before_epoch"]) + 0.1
            # Pass waiting_for_capacity -> allocating
            phase_state["in_allocating"] = False
            sched.tick()
            alloc_job = repo.get("jobs", job["id"], "owner")
            assert alloc_job["state"] == "allocating"

            # Fail pre-create verification inside _allocation() -> cleanup -> defer back to waiting_for_capacity
            phase_state["in_allocating"] = True
            before_fail = clock.now
            for _ in range(6):
                sched.tick()
                cur = repo.get("jobs", job["id"], "owner")
                if cur["state"] == "waiting_for_capacity":
                    break
            assert cur["state"] == "waiting_for_capacity"
            ar = cur["allocation_retry"]
            assert ar["cu_unverified_retries"] == expected_retry
            assert ar["retries_used"] == 0
            assert ar["cu_unverified_since"] is not None
            observed_delays.append(round(float(ar["next_retry_at"]) - before_fail, 1))
            assert observed_delays[-1] == expected_delay

        # 4th failure in allocating stage must hit cap (3/3) and abort cleanly!
        cur = repo.get("jobs", job["id"], "owner")
        clock.now = float(cur["retry_not_before_epoch"]) + 0.1
        phase_state["in_allocating"] = False
        sched.tick()
        assert repo.get("jobs", job["id"], "owner")["state"] == "allocating"
        phase_state["in_allocating"] = True
        for _ in range(6):
            sched.tick()
            cur = repo.get("jobs", job["id"], "owner")
            if cur["state"] == "failed":
                break
        assert cur["state"] == "failed"
        assert cur["error_code"] == allocation_retry.CU_UNVERIFIED_CODE
        assert cur["allocation_retry"]["active"] is False
        assert cur["allocation_retry"]["phase"] == "aborted"
        assert "上限" in (cur["allocation_retry"].get("stop_reason") or "")
        assert create_events == []
    finally:
        store.engine.dispose()
