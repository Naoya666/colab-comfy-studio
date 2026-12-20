"""Fixed-clock contract tests for native idle deadline computation and synced writes (R1b)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from app.config import settings
from app.db import Store
from app.gpu import native, native_restart
from app.gpu.instances import InstanceService
from app.gpu.repository import Repository

T0 = 1_795_000_000.0


def _active_lease(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "lease-1",
        "owner_id": "owner-a",
        "instance_id": "inst-1",
        "state": "idle",
        "native_comfy": True,
        "native_ready": True,
        "native_last_busy": T0,
        "native_idle_minutes": 30,
        "deadline_epoch": T0 + 720 * 60.0,
    }
    base.update(overrides)
    return base


def _active_instance(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "inst-1",
        "owner_id": "owner-a",
        "lease_id": "lease-1",
        "state": "retained_idle",
        "instance_pool": "native",
        "provider": "colab",
        "account_id": "acc-1",
        "native_comfy": True,
        "native_ready": True,
        "retain_idle_minutes": 45,
        "idle_deadline_at": T0 + 10 * 60.0,
        "hard_deadline_at": T0 + 720 * 60.0,
        "manual_stop_requested": False,
        "native_draining": False,
        "native_bootstrap_failed": False,
    }
    base.update(overrides)
    return base


class _SpyRepo:
    """Thin wrapper recording repo.get and repo.update calls while delegating to a real Repository."""

    def __init__(self, inner: Repository):
        self._inner = inner
        self.store = inner.store
        self.get_calls: list[tuple[str, str, str]] = []
        self.update_calls: list[tuple[str, str, dict[str, Any], str]] = []

    def get(self, kind: str, record_id: str, owner_id: str):
        self.get_calls.append((kind, record_id, owner_id))
        return self._inner.get(kind, record_id, owner_id)

    def update(self, kind: str, record_id: str, patch: dict[str, Any], owner_id: str):
        self.update_calls.append((kind, record_id, dict(patch), owner_id))
        return self._inner.update(kind, record_id, patch, owner_id)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


@pytest.mark.parametrize(
    "lease_override,inst_override",
    [
        ({"native_comfy": False}, None),
        ({"native_ready": False}, None),
        ({"native_bootstrap_failed": True}, None),
        ({"state": "deleted"}, None),
        ({"state": "quarantined"}, None),
        ({"state": "releasing"}, None),
        ({"state": "deleting"}, None),
        ({}, {"native_bootstrap_failed": True}),
        ({}, {"runtime_deleted": True}),
        ({}, {"state": "deleted"}),
        ({}, {"state": "releasing"}),
        ({}, {"state": "cleanup_pending"}),
        ({}, {"state": "quarantined"}),
    ],
)
def test_ineligible_lease_or_instance_returns_none(lease_override, inst_override):
    lease = _active_lease(
        native_last_busy=T0,
        native_last_write=T0 + 60.0,
        native_idle_extended_until=T0 + 3600.0,
        **lease_override,
    )
    inst = _active_instance(**inst_override) if inst_override is not None else None
    assert native.effective_idle_deadline(lease, instance=inst) is None


def test_non_dict_lease_returns_none():
    assert native.effective_idle_deadline(None) is None
    assert native.effective_idle_deadline("not-a-dict") is None  # type: ignore[arg-type]


def test_idle_minutes_fallback_order_validation_and_owner_isolation(tmp_path, monkeypatch):
    store = Store(f"sqlite:///{tmp_path / 'idle-fallback.db'}")
    repo = Repository(store)
    monkeypatch.setattr(settings, "native_comfy_idle_minutes", 55)

    repo.create(
        "jobs",
        "owner-a",
        {"execution_policy": {"retain_idle_minutes": 40}},
        record_id="job-boot",
    )
    repo.create(
        "jobs",
        "owner-a",
        {"execution_policy": {"retain_idle_minutes": 50}},
        record_id="job-owner",
    )
    # Foreign owner jobs with tempting values must never leak across owner boundaries
    repo.create(
        "jobs",
        "owner-b",
        {"execution_policy": {"retain_idle_minutes": 999}},
        record_id="job-foreign-boot",
    )
    repo.create(
        "jobs",
        "owner-b",
        {"execution_policy": {"retain_idle_minutes": 888}},
        record_id="job-foreign-owner",
    )

    try:
        # 1. Lease idle minutes wins over instance, bootstrap job, owner job, and settings
        lease = _active_lease(
            native_idle_minutes=20,
            native_bootstrap_job_id="job-boot",
            owner_job_id="job-owner",
        )
        inst = _active_instance(retain_idle_minutes=30)
        assert native.effective_idle_deadline(lease, repo=repo, instance=inst) == pytest.approx(T0 + 20 * 60.0)

        # 2. Invalid lease values (bool, non-finite, non-positive, non-numeric) skip to instance
        for bad in (True, False, 0, -5, float("nan"), float("inf"), float("-inf"), "20", None):
            lease_bad = _active_lease(
                native_idle_minutes=bad,
                native_bootstrap_job_id="job-boot",
                owner_job_id="job-owner",
            )
            assert native.effective_idle_deadline(lease_bad, repo=repo, instance=inst) == pytest.approx(
                T0 + 30 * 60.0
            ), f"failed for bad lease idle_minutes={bad!r}"

        # 3. Invalid instance value skips to native_bootstrap_job_id
        for bad in (True, False, 0, -1, float("nan"), float("inf"), None):
            lease_no_min = _active_lease(
                native_idle_minutes=None,
                native_bootstrap_job_id="job-boot",
                owner_job_id="job-owner",
            )
            inst_bad = _active_instance(retain_idle_minutes=bad)
            assert native.effective_idle_deadline(lease_no_min, repo=repo, instance=inst_bad) == pytest.approx(
                T0 + 40 * 60.0
            ), f"failed for bad instance retain_idle_minutes={bad!r}"

        # 4. Invalid bootstrap job value skips to owner_job_id
        repo.update("jobs", "job-boot", {"execution_policy": {"retain_idle_minutes": True}}, "owner-a")
        lease_jobs = _active_lease(
            native_idle_minutes=None,
            native_bootstrap_job_id="job-boot",
            owner_job_id="job-owner",
        )
        assert native.effective_idle_deadline(
            lease_jobs, repo=repo, instance=_active_instance(retain_idle_minutes=0)
        ) == pytest.approx(T0 + 50 * 60.0)

        # 5. Foreign-owner jobs are isolated and fall back to system settings
        lease_foreign = _active_lease(
            owner_id="owner-a",
            native_idle_minutes=None,
            native_bootstrap_job_id="job-foreign-boot",
            owner_job_id="job-foreign-owner",
        )
        assert native.effective_idle_deadline(
            lease_foreign, repo=repo, instance=_active_instance(retain_idle_minutes=None)
        ) == pytest.approx(T0 + 55 * 60.0)

        # 6. Repo error degrades cleanly to settings fallback
        class _BrokenRepo:
            def get(self, *_args):
                raise RuntimeError("db unavailable")

        assert native.effective_idle_deadline(
            lease_jobs, repo=_BrokenRepo(), instance=_active_instance(retain_idle_minutes=None)
        ) == pytest.approx(T0 + 55 * 60.0)
    finally:
        store.engine.dispose()


def test_activity_extension_and_earliest_hard_deadline_combination():
    # Picks later of native_last_busy and native_last_write
    lease_write_newer = _active_lease(
        native_last_busy=T0 + 100.0,
        native_last_write=T0 + 250.0,
        native_idle_minutes=10,
        deadline_epoch=T0 + 10_000.0,
    )
    assert native.effective_idle_deadline(lease_write_newer) == pytest.approx(T0 + 250.0 + 600.0)

    lease_busy_newer = _active_lease(
        native_last_busy=T0 + 400.0,
        native_last_write=T0 + 250.0,
        native_idle_minutes=10,
        deadline_epoch=T0 + 10_000.0,
    )
    assert native.effective_idle_deadline(lease_busy_newer) == pytest.approx(T0 + 400.0 + 600.0)

    # Ignores bool/non-finite activity timestamps while keeping valid sibling
    lease_mixed_activity = _active_lease(
        native_last_busy=True,
        native_last_write=T0 + 120.0,
        native_idle_minutes=10,
        deadline_epoch=T0 + 10_000.0,
    )
    assert native.effective_idle_deadline(lease_mixed_activity) == pytest.approx(T0 + 120.0 + 600.0)

    # Manual extension wins when later than activity + idle_minutes, and loses when earlier
    lease_ext_later = _active_lease(
        native_last_busy=T0,
        native_last_write=T0 + 60.0,
        native_idle_minutes=10,
        native_idle_extended_until=T0 + 3600.0,
        deadline_epoch=T0 + 10_000.0,
    )
    assert native.effective_idle_deadline(lease_ext_later) == pytest.approx(T0 + 3600.0)

    lease_ext_earlier = _active_lease(
        native_last_busy=T0 + 500.0,
        native_idle_minutes=20,
        native_idle_extended_until=T0 + 1000.0,
        deadline_epoch=T0 + 10_000.0,
    )
    assert native.effective_idle_deadline(lease_ext_earlier) == pytest.approx(T0 + 500.0 + 1200.0)

    # Clamped by earliest positive finite hard deadline across lease.deadline_epoch,
    # lease.hard_deadline_at, and instance.hard_deadline_at; ignores invalid hard caps
    lease_hard = _active_lease(
        native_last_busy=T0,
        native_idle_minutes=60,
        native_idle_extended_until=T0 + 5000.0,
        deadline_epoch=T0 + 3000.0,
        hard_deadline_at=T0 + 2500.0,
    )
    inst_hard = _active_instance(hard_deadline_at=T0 + 2200.0)
    assert native.effective_idle_deadline(lease_hard, instance=inst_hard) == pytest.approx(T0 + 2200.0)

    lease_bad_hard = _active_lease(
        native_last_busy=T0,
        native_idle_minutes=60,
        deadline_epoch=True,
        hard_deadline_at=0,
    )
    inst_bad_hard = _active_instance(hard_deadline_at=float("nan"))
    assert native.effective_idle_deadline(lease_bad_hard, instance=inst_bad_hard) == pytest.approx(T0 + 3600.0)


def test_extension_without_valid_activity_and_all_missing(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'idle-ext-only.db'}")
    repo = _SpyRepo(Repository(store))
    try:
        # Valid extension alone works without activity timestamps and does not query repo jobs
        lease_ext_only = _active_lease(
            native_last_busy=None,
            native_last_write=float("nan"),
            native_idle_minutes=None,
            native_bootstrap_job_id="job-should-not-query",
            native_idle_extended_until=T0 + 1800.0,
            deadline_epoch=T0 + 7200.0,
        )
        assert native.effective_idle_deadline(lease_ext_only, repo=repo) == pytest.approx(T0 + 1800.0)
        assert repo.get_calls == []

        # Extension alone is still clamped by hard deadline
        lease_ext_clamped = _active_lease(
            native_last_busy=True,
            native_last_write=float("inf"),
            native_idle_extended_until=T0 + 5000.0,
            deadline_epoch=T0 + 2400.0,
        )
        assert native.effective_idle_deadline(lease_ext_clamped) == pytest.approx(T0 + 2400.0)

        # Missing both activity and extension -> None
        lease_empty = _active_lease(
            native_last_busy=None,
            native_last_write=False,
            native_idle_extended_until=math.nan,
        )
        assert native.effective_idle_deadline(lease_empty) is None
    finally:
        store.engine.dispose()


def test_sync_idle_deadline_write_guards_patch_and_write_counts(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'idle-sync-guards.db'}")
    raw_repo = Repository(store)
    spy = _SpyRepo(raw_repo)

    try:
        raw_repo.create("instances", "owner-a", _active_instance(idle_deadline_at=T0 + 100.0), record_id="inst-1")
        lease = raw_repo.create("leases", "owner-a", _active_lease(native_last_busy=T0, native_idle_minutes=30), record_id="lease-1")
        expected = T0 + 30 * 60.0

        # 1. Normal sync writes instance once and updates lease_patch
        patch: dict[str, Any] = {"native_last_busy": T0 + 120.0}
        res = native.sync_idle_deadline(spy, lease, lease_patch=patch)
        expected_1 = T0 + 120.0 + 30 * 60.0
        assert res == pytest.approx(expected_1)
        assert patch["idle_deadline_at"] == pytest.approx(expected_1)
        assert len(spy.update_calls) == 1
        assert spy.update_calls[0] == ("instances", "inst-1", {"idle_deadline_at": expected_1}, "owner-a")

        # 2. Sub-second delta (< 1.0s) skips instance write but still returns deadline & updates lease_patch
        spy.update_calls.clear()
        raw_repo.update("instances", "inst-1", {"idle_deadline_at": expected - 0.99}, "owner-a")
        patch_small: dict[str, Any] = {}
        res_small = native.sync_idle_deadline(spy, lease, lease_patch=patch_small)
        assert res_small == pytest.approx(expected)
        assert patch_small["idle_deadline_at"] == pytest.approx(expected)
        assert len(spy.update_calls) == 0

        # 3. Exactly 1.0s delta DOES trigger instance write
        raw_repo.update("instances", "inst-1", {"idle_deadline_at": expected - 1.0}, "owner-a")
        patch_edge: dict[str, Any] = {}
        res_edge = native.sync_idle_deadline(spy, lease, lease_patch=patch_edge)
        assert res_edge == pytest.approx(expected)
        assert patch_edge["idle_deadline_at"] == pytest.approx(expected)
        assert len(spy.update_calls) == 1

        # 4. Guarded instance states (transferring, manual_stop, draining, foreign lease_id) skip instance write
        #    while preserving return value and lease_patch
        for label, inst_changes in (
            ("transferring", {"state": "transferring", "idle_deadline_at": T0}),
            ("manual_stop", {"state": "retained_idle", "manual_stop_requested": True, "idle_deadline_at": T0}),
            ("draining", {"state": "retained_idle", "native_draining": True, "idle_deadline_at": T0}),
            ("reassigned_lease", {"state": "retained_idle", "lease_id": "lease-other", "idle_deadline_at": T0}),
            ("id_mismatch", {"id": "inst-other", "state": "retained_idle", "idle_deadline_at": T0}),
        ):
            spy.update_calls.clear()
            inst_case = _active_instance(**inst_changes)
            patch_guarded: dict[str, Any] = {}
            res_guarded = native.sync_idle_deadline(spy, lease, instance=inst_case, lease_patch=patch_guarded)
            assert res_guarded == pytest.approx(expected), label
            assert patch_guarded["idle_deadline_at"] == pytest.approx(expected), label
            assert len(spy.update_calls) == 0, f"{label} must not write instance"

        # 5. Terminal/failed instance returns None, leaves lease_patch untouched, and writes 0 times
        for label, inst_changes in (
            ("deleted", {"state": "deleted", "idle_deadline_at": T0}),
            ("releasing", {"state": "releasing", "idle_deadline_at": T0}),
            ("cleanup_pending", {"state": "cleanup_pending", "idle_deadline_at": T0}),
            ("quarantined", {"state": "quarantined", "idle_deadline_at": T0}),
            ("bootstrap_failed", {"native_bootstrap_failed": True, "idle_deadline_at": T0}),
        ):
            spy.update_calls.clear()
            inst_case = _active_instance(**inst_changes)
            patch_term: dict[str, Any] = {"existing": 1}
            res_term = native.sync_idle_deadline(spy, lease, instance=inst_case, lease_patch=patch_term)
            assert res_term is None, label
            assert patch_term == {"existing": 1}, label
            assert len(spy.update_calls) == 0, label

        # 6. Corrupted/non-finite stored instance idle_deadline_at is healed via 1 write
        for bad_stored in (None, True, float("nan"), float("inf")):
            spy.update_calls.clear()
            inst_bad = _active_instance(idle_deadline_at=bad_stored, lease_id=None)
            patch_heal: dict[str, Any] = {}
            res_heal = native.sync_idle_deadline(spy, lease, instance=inst_bad, lease_patch=patch_heal)
            assert res_heal == pytest.approx(expected)
            assert patch_heal["idle_deadline_at"] == pytest.approx(expected)
            assert len(spy.update_calls) == 1
    finally:
        store.engine.dispose()


def test_cross_caller_consistency_instances_repository_and_restart(tmp_path, monkeypatch):
    store = Store(f"sqlite:///{tmp_path / 'idle-callers.db'}")
    repo = Repository(store)
    now_val = [T0 + 400.0]
    svc = InstanceService(repo, clock=lambda: now_val[0])
    hard = T0 + 720 * 60.0
    stale_idle = T0 + 15 * 60.0

    try:
        repo.create(
            "jobs",
            "owner-a",
            {"state": "completed", "execution_policy": {"retain_idle_minutes": 45}},
            record_id="job-boot-45",
        )
        inst = repo.create(
            "instances",
            "owner-a",
            {
                "state": "retained_idle",
                "instance_pool": "native",
                "provider": "colab",
                "account_id": "acc-1",
                "lease_id": "lease-c",
                "native_comfy": True,
                "native_ready": True,
                "idle_deadline_at": stale_idle,
                "hard_deadline_at": hard,
            },
            record_id="inst-c",
        )
        lease = repo.create(
            "leases",
            "owner-a",
            {
                "state": "idle",
                "provider": "colab",
                "account_id": "acc-1",
                "instance_id": inst["id"],
                "native_bootstrap_job_id": "job-boot-45",
                "native_comfy": True,
                "native_ready": True,
                "native_last_busy": T0 + 120.0,
                "native_last_write": T0 + 300.0,
                "idle_deadline_at": stale_idle,
                "deadline_epoch": hard,
                "hard_deadline_at": hard,
            },
            record_id="lease-c",
        )

        # Expected deadline resolves 45m from bootstrap job + max(last_busy, last_write)
        expected_live = T0 + 300.0 + 45 * 60.0
        assert native.effective_idle_deadline(lease, repo=repo, instance=inst) == pytest.approx(expected_live)
        assert svc.get("owner-a", inst["id"])["idle_deadline_at"] == pytest.approx(expected_live)
        assert svc.list("owner-a")[0]["idle_deadline_at"] == pytest.approx(expected_live)
        overview = repo.get_overview_summary("owner-a")
        assert overview["recent_instances"][0]["idle_deadline_at"] == pytest.approx(expected_live)

        # Renewal extends from live effective idle deadline (not stale stored idle_deadline_at)
        renewed = svc.retention(
            "owner-a",
            inst["id"],
            "retain",
            30,
            "idem-renew-1",
            extend_mode="extend",
        )
        expected_renewed = expected_live + 30 * 60.0
        assert renewed["idle_deadline_at"] == pytest.approx(expected_renewed)
        assert svc.get("owner-a", inst["id"])["idle_deadline_at"] == pytest.approx(expected_renewed)
        assert repo.get_overview_summary("owner-a")["recent_instances"][0]["idle_deadline_at"] == pytest.approx(
            expected_renewed
        )

        # Restart completion later advances idle deadline via native.sync_idle_deadline
        now_restart = expected_renewed - 10 * 60.0
        monkeypatch.setattr(native_restart.time, "time", lambda: now_restart)
        op = {"id": "rst-c", "instance_id": inst["id"], "phase": "recovering", "created_at": now_restart - 15.0}
        repo.update("leases", lease["id"], {"native_restart": op}, "owner-a")
        native_restart._save(repo, repo.get("leases", lease["id"], "owner-a"), op, phase="succeeded")
        # Wait: note native_idle_extended_until is expected_renewed, while now_restart + 45m > expected_renewed!
        expected_after_restart = now_restart + 45 * 60.0
        assert repo.get("leases", lease["id"], "owner-a")["idle_deadline_at"] == pytest.approx(expected_after_restart)
        assert repo.get("instances", inst["id"], "owner-a")["idle_deadline_at"] == pytest.approx(expected_after_restart)
        assert svc.get("owner-a", inst["id"])["idle_deadline_at"] == pytest.approx(expected_after_restart)
    finally:
        store.engine.dispose()
