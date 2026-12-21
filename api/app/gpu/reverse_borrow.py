"""Native borrowing fence shared by admission, proxy writes and scheduling."""
from __future__ import annotations

import time
from contextlib import contextmanager

from sqlalchemy import select

from ..common import APIError
from ..db import utcnow
from . import native, native_lease_rules
from .instances import POOL_NATIVE, instance_pool_of
from .repository import GpuInstanceRow, GpuLeaseRow


def borrowed(lease, instance=None):
    return (lease or {}).get("reverse_borrow_job_id") or (instance or {}).get("reverse_borrow_job_id")


def guard(lease, instance=None):
    if borrowed(lease, instance):
        raise APIError("NATIVE_BORROWED_FOR_REVERSE", "原生实例正被图片反推临时借用，请等待反推完成后重试", 409)


@contextmanager
def fence(repo):
    deadline = time.monotonic() + 2
    while True:
        with repo.store.dispatch_lock() as acquired:
            if acquired:
                yield
                return
        if time.monotonic() >= deadline:
            raise APIError("SCHEDULER_BUSY", "算力状态繁忙，请稍后再试", 503)
        time.sleep(0.02)


def _locked(session, model, owner, identity):
    return session.scalar(select(model).where(model.id == identity, model.owner_id == owner).with_for_update())


def _mark(row, job_id, now):
    row.data = {**row.data, "reverse_borrow_job_id": job_id, "reverse_borrow_epoch": now if job_id else None,
                "reverse_borrow_execution_id": None}
    row.version += 1
    row.updated_at = utcnow()


def availability(lease, instance, now):
    guard(lease, instance)
    if (instance_pool_of(instance) != POOL_NATIVE or
            instance.get("state") not in {"ready", "retained_idle"} or instance.get("current_job_id") or
            instance.get("manual_stop_requested") or instance.get("cleanup_claim_token") or
            not lease.get("native_ready") or lease.get("native_draining") or native_lease_rules.restart_active(lease) or
            lease.get("force_stop") or instance.get("force_stop") or
            lease.get("state") not in {"idle", "active", "busy"} or lease.get("current_job_id") or
            lease.get("cleanup_claim_token") or float(lease.get("deadline_epoch") or float("inf")) <= now or
            not lease.get("handle") or lease.get("instance_id") != instance.get("id")):
        raise APIError("NATIVE_INSTANCE_BUSY", "原生实例当前不可借用", 409)
    if native_lease_rules.active_writes(lease, now):
        raise APIError("NATIVE_WRITE_IN_FLIGHT", "原生代理有进行中的写操作", 409)


def probe(repo, owner, lease):
    if lease.get("provider") == "mock":
        return lease.get("mock_native_queue_state", "idle")
    active = native.active_lease(repo, owner)
    if not active or active["id"] != lease["id"]:
        return "unknown"
    return native.busy_state_for(repo, owner, fresh=True)[0]


def reserve(repo, owner, instance_id, lease_id, job_id):
    with fence(repo), repo.store.db_lock(), repo.store.Session.begin() as session:
        repo.store.begin_immediate(session)
        instance_row = _locked(session, GpuInstanceRow, owner, instance_id)
        lease_row = _locked(session, GpuLeaseRow, owner, lease_id)
        if not instance_row or not lease_row:
            raise APIError("NATIVE_INSTANCE_BUSY", "原生实例已释放", 409)
        instance, lease = repo._row(instance_row), repo._row(lease_row)
        now = time.time()
        availability(lease, instance, now)
        _mark(instance_row, job_id, now)
        _mark(lease_row, job_id, now)


def release(repo, owner, instance_id, lease_id, job_id):
    with fence(repo), repo.store.db_lock(), repo.store.Session.begin() as session:
        repo.store.begin_immediate(session)
        for model, identity in ((GpuInstanceRow, instance_id), (GpuLeaseRow, lease_id)):
            row = _locked(session, model, owner, identity)
            if row and borrowed(row.data) == job_id:
                _mark(row, None, time.time())
