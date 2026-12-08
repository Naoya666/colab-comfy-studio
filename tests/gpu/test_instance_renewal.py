from __future__ import annotations

import pytest
from app.common import APIError, current_user, envelope
from app.db import Store
from app.gpu import native
from app.gpu.instances import POOL_CREATION, POOL_NATIVE, AllocationError, InstanceConflict, InstanceService
from app.gpu.repository import Repository
from app.instance_routes import RetentionInput, router
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import ValidationError


def _make_repo(tmp_path):
    return Repository(Store(f"sqlite:///{tmp_path / 'renewal.db'}"))


def test_retention_schema_supports_extend_mode_and_hard_deadline_opt_in():
    default_req = RetentionInput.model_validate({"retention_mode": "retain", "idle_minutes": 30})
    assert default_req.extend_mode == "reset"
    assert default_req.extend_hard_deadline is False

    extend_req = RetentionInput.model_validate({
        "retention_mode": "retain",
        "idle_minutes": 60,
        "extend_mode": "extend",
        "extend_hard_deadline": True,
    })
    assert extend_req.extend_mode == "extend"
    assert extend_req.extend_hard_deadline is True

    with pytest.raises(ValidationError):
        RetentionInput.model_validate({"retention_mode": "retain", "idle_minutes": 10, "extend_mode": "invalid"})


def test_retention_route_forwards_renewal_options(tmp_path):
    repo = _make_repo(tmp_path)
    now = [8000.0]
    service = InstanceService(repo, clock=lambda: now[0])
    boot_job = repo.create("jobs", "owner", {
        "state": "completed",
        "hard_deadline_at": 9000.0,
        "deadline_epoch": 9000.0,
        "native_session_deadline_epoch": 9000.0,
        "execution_policy": {"retain_idle_minutes": 120},
    }, record_id="job-native-1")
    lease = repo.create("leases", "owner", {
        "state": "active",
        "provider": "mock",
        "native_comfy": True,
        "native_ready": True,
        "native_idle_minutes": 120,
        "native_last_busy": 1000.0,
        "native_bootstrap_job_id": boot_job["id"],
        "owner_job_id": boot_job["id"],
        "hard_deadline_at": 9000.0,
        "deadline_epoch": 9000.0,
        "idle_deadline_at": 8200.0,
    }, record_id="lease-native-1")
    inst = repo.create("instances", "owner", {
        "state": "retained_idle",
        "provider": "mock",
        "instance_pool": POOL_NATIVE,
        "native_comfy": True,
        "native_ready": True,
        "retention_mode": "retain",
        "retain_idle_minutes": 120,
        "lease_id": lease["id"],
        "idle_deadline_at": 8200.0,
        "hard_deadline_at": 9000.0,
    }, record_id="inst-native-1")
    repo.update("leases", lease["id"], {"instance_id": inst["id"]}, "owner")

    app = FastAPI()

    @app.exception_handler(APIError)
    async def api_error(_request: Request, exc: APIError):
        return JSONResponse(envelope(error={"code": exc.code, "message": exc.message}), status_code=exc.status)

    app.state.instance_service = service
    app.state.repo = repo
    app.dependency_overrides[current_user] = lambda: {"id": "owner", "role": "user"}
    app.include_router(router)

    with TestClient(app) as client:
        res = client.patch(
            f"/api/gpu/instances/{inst['id']}/retention",
            json={
                "retention_mode": "retain",
                "idle_minutes": 30,
                "extend_mode": "extend",
                "extend_hard_deadline": True,
                "expected_version": 0,
                "key": "renew-route-1",
            },
        )
    assert res.status_code == 202, res.text
    payload = res.json()["data"]
    assert payload["idle_deadline_at"] == 10000.0
    assert payload["hard_deadline_at"] == 10000.0


def test_creation_pool_incremental_renewal_stacks_and_syncs_lease(tmp_path):
    repo = _make_repo(tmp_path)
    now = [1000.0]
    service = InstanceService(repo, clock=lambda: now[0])
    lease = repo.create("leases", "owner", {
        "state": "idle",
        "provider": "mock",
        "generation_timeouts": True,
        "idle_deadline_at": 2800.0,
        "deadline_epoch": 2800.0,
    }, record_id="lease-cre-1")
    inst = repo.create("instances", "owner", {
        "state": "retained_idle",
        "provider": "mock",
        "instance_pool": POOL_CREATION,
        "retention_mode": "smart",
        "retain_idle_minutes": 30,
        "lease_id": lease["id"],
        "idle_deadline_at": 2800.0,
    }, record_id="inst-cre-1")
    repo.update("leases", lease["id"], {"instance_id": inst["id"]}, "owner")

    first = service.retention("owner", inst["id"], "retain", 10, "cre-ext-1", extend_mode="extend")
    assert first["idle_deadline_at"] == 3400.0
    # Preserves existing retain_idle_minutes policy instead of shrinking to 10
    assert first["retain_idle_minutes"] == 30
    saved_lease = repo.get("leases", lease["id"], "owner")
    assert saved_lease["idle_deadline_at"] == 3400.0
    assert saved_lease["deadline_epoch"] == 3400.0

    # Stack another +30m
    second = service.retention("owner", inst["id"], "retain", 30, "cre-ext-2", extend_mode="extend")
    assert second["idle_deadline_at"] == 5200.0
    assert repo.get("leases", lease["id"], "owner")["idle_deadline_at"] == 5200.0

    with pytest.raises(AllocationError):
        service.retention("owner", inst["id"], "retain", 0, "cre-ext-zero", extend_mode="extend")
    with pytest.raises(AllocationError):
        service.retention("owner", inst["id"], "retain", 1500, "cre-ext-huge", extend_mode="extend")


def test_native_renewal_extends_idle_watchdog_and_optional_hard_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "busy", lambda *args, **kwargs: False)
    repo = _make_repo(tmp_path)
    now = [8000.0]
    service = InstanceService(repo, clock=lambda: now[0])
    boot_job = repo.create("jobs", "owner", {
        "state": "completed",
        "hard_deadline_at": 10000.0,
        "deadline_epoch": 10000.0,
        "native_session_deadline_epoch": 10000.0,
        "execution_policy": {"retain_idle_minutes": 120},
    }, record_id="job-nat-2")
    lease = repo.create("leases", "owner", {
        "state": "active",
        "provider": "mock",
        "native_comfy": True,
        "native_ready": True,
        "native_idle_minutes": 120,
        "native_last_busy": 1000.0,
        "native_bootstrap_job_id": boot_job["id"],
        "owner_job_id": boot_job["id"],
        "hard_deadline_at": 10000.0,
        "deadline_epoch": 10000.0,
        "idle_deadline_at": 8200.0,
    }, record_id="lease-nat-2")
    inst = repo.create("instances", "owner", {
        "state": "retained_idle",
        "provider": "mock",
        "instance_pool": POOL_NATIVE,
        "native_comfy": True,
        "native_ready": True,
        "retention_mode": "retain",
        "retain_idle_minutes": 120,
        "lease_id": lease["id"],
        "idle_deadline_at": 8200.0,
        "hard_deadline_at": 10000.0,
    }, record_id="inst-nat-2")
    repo.update("leases", lease["id"], {"instance_id": inst["id"]}, "owner")

    # 1. Renew +60m WITHOUT extending hard deadline -> raw target 11800 clamped to hard 10000
    clamped = service.retention(
        "owner", inst["id"], "retain", 60, "nat-ext-1",
        extend_mode="extend", extend_hard_deadline=False,
    )
    assert clamped["idle_deadline_at"] == 10000.0
    assert clamped["hard_deadline_at"] == 10000.0
    assert service.get("owner", inst["id"])["idle_deadline_at"] == 10000.0
    saved_lease = repo.get("leases", lease["id"], "owner")
    assert saved_lease["native_idle_minutes"] == 120
    assert saved_lease.get("native_last_write") is None
    assert saved_lease["native_idle_extended_until"] == 10000.0
    assert saved_lease["deadline_epoch"] == 10000.0

    # Watchdog protect_lease keeps it alive at now=9000 (past original 8200!)
    now[0] = 9000.0
    assert native.protect_lease(repo, repo.get("leases", lease["id"], "owner"), clock=lambda: now[0], check_remote=False) is True

    # 2. Renew +30m WITH extend_hard_deadline=True -> extends both idle & hard to 11800
    extended = service.retention(
        "owner", inst["id"], "retain", 30, "nat-ext-2",
        extend_mode="extend", extend_hard_deadline=True,
    )
    assert extended["idle_deadline_at"] == 11800.0
    assert extended["hard_deadline_at"] == 11800.0
    assert service.get("owner", inst["id"])["idle_deadline_at"] == 11800.0
    saved_lease = repo.get("leases", lease["id"], "owner")
    assert saved_lease["hard_deadline_at"] == 11800.0
    assert saved_lease["deadline_epoch"] == 11800.0
    assert saved_lease["native_idle_extended_until"] == 11800.0
    saved_job = repo.get("jobs", boot_job["id"], "owner")
    assert saved_job["hard_deadline_at"] == 11800.0
    assert saved_job["deadline_epoch"] == 11800.0
    assert saved_job["native_session_deadline_epoch"] == 11800.0

    # Still protected past original hard deadline (10000) at 11000
    now[0] = 11000.0
    assert native.protect_lease(repo, repo.get("leases", lease["id"], "owner"), clock=lambda: now[0], check_remote=False) is True

    # Drains once past extended deadline 11800
    now[0] = 11801.0
    assert native.protect_lease(repo, repo.get("leases", lease["id"], "owner"), clock=lambda: now[0], check_remote=False) is False
    # Draining instance rejects further renewal
    with pytest.raises(InstanceConflict):
        service.retention(
            "owner", inst["id"], "retain", 10, "nat-ext-after-drain",
            extend_mode="extend", extend_hard_deadline=True,
        )
