"""Batch 2c parity, hot-path zero-full-scan assertions, and EXPLAIN QUERY PLAN guards."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

from app import native_routes
from app.db import Store
from app.gpu import ccu, native, native_restart
from app.gpu.accounts import AccountService
from app.gpu.repository import (
    UI_TERMINAL_JOB_STATES,
    GpuInstanceRow,
    GpuJobRow,
    Repository,
)
from sqlalchemy import func, select, text


class _LegacyFallbackRepo:
    """Proxy hiding Batch 2 targeted pushdown methods so legacy full-scan implementations execute on the exact same DB."""

    _HIDDEN = frozenset(
        {
            "get_latest_native_job",
            "get_latest_native_restart_lease",
            "count_instances_by_account",
            "list_native_restart_candidate_refs",
            "list_ccu_reconciliation_leases",
            "list_ccu_active_jobs",
            "list_sync_session_candidates",
        }
    )

    def __init__(self, repo: Repository):
        self._repo = repo

    def __getattr__(self, name: str):
        if name in self._HIDDEN:
            raise AttributeError(name)
        return getattr(self._repo, name)


def _seed_1x_with_edge_cases(tmp_path: Path) -> tuple[Store, Repository, float]:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import memory_bench_seed as seed

    db_path = tmp_path / "studio-1x-parity.db"
    seed.generate_benchmark_db(db_path, scale=1, seed=20261213)
    store = Store(f"sqlite:///{db_path}")
    repo = Repository(store)
    now = seed.DEFAULT_BASE_EPOCH

    # Inject edge cases across all 5 Batch 2c domains on top of 1x synthetic DB:
    # 1. Colab historical lease with tunnel_endpoint & tunnel_nbh + active Colab lease + unleased Colab job + expired job
    repo.create(
        "leases",
        "owner",
        {
            "state": "deleted",
            "provider": "colab",
            "account_id": "acct-owner-01",
            "instance_id": "inst-hist-orphan-1",
            "owner_job_id": "job-hist-orphan-1",
            "tunnel_endpoint": "m-s-orphan-hist-001",
            "tunnel_nbh": "nbh-orphan-hist-001",
            "handle": {"runtime_name": "runtimes/rt-hist-001", "runtime_id": "rt-hist-001"},
            "runtime_id": "rt-hist-001",
        },
        record_id="lease-colab-hist-1",
    )
    repo.create(
        "leases",
        "owner",
        {
            "state": "active",
            "provider": "colab",
            "account_id": "acct-owner-01",
            "instance_id": "inst-active-colab-1",
            "owner_job_id": "job-active-colab-1",
            "tunnel_endpoint": "m-s-active-001",
            "tunnel_nbh": "nbh-active-001",
            "handle": {"runtime_name": "runtimes/rt-active-001", "runtime_id": "rt-active-001"},
            "runtime_id": "rt-active-001",
            "allocation_confirmed": True,
        },
        record_id="lease-colab-active-1",
    )
    repo.create(
        "jobs",
        "owner",
        {
            "state": "running",
            "provider": "colab",
            "account_id": "acct-owner-01",
            "instance_id": "inst-active-colab-1",
            "lease_id": "lease-colab-active-1",
        },
        record_id="job-active-colab-1",
    )
    # Unleased runtime Colab job (counts toward managed_count!)
    repo.create(
        "jobs",
        "owner",
        {
            "state": "allocating",
            "provider": "colab",
            "account_id": "acct-owner-02",
        },
        record_id="job-unleased-colab-2",
    )
    # Expired Colab job (must be excluded by CCU TERMINAL_JOB_STATES!)
    repo.create(
        "jobs",
        "owner",
        {
            "state": "expired",
            "provider": "colab",
            "account_id": "acct-owner-02",
        },
        record_id="job-expired-colab-2",
    )
    # 2. Restart candidates: one active recovering lease + one DELETED lease with retry_blocked=True
    repo.create(
        "leases",
        "owner",
        {
            "state": "idle",
            "provider": "colab",
            "account_id": "acct-owner-01",
            "instance_id": "inst-restart-1",
            "native_comfy": True,
            "native_ready": True,
            "native_restart": {
                "id": "op-rec-1",
                "instance_id": "inst-restart-1",
                "phase": "recovering",
                "boot_id": "b1",
                "runtime_id": "rt-r1",
                "lease_deadline": now + 3600,
                "created_at": now - 30,
                "recover_until": now + 1800,
            },
        },
        record_id="lease-restart-recovering",
    )
    repo.create(
        "leases",
        "owner",
        {
            "state": "deleted",
            "provider": "colab",
            "account_id": "acct-owner-01",
            "instance_id": "inst-restart-2",
            "native_comfy": True,
            "native_restart": {
                "id": "op-blocked-2",
                "instance_id": "inst-restart-2",
                "phase": "failed",
                "retry_blocked": True,
                "boot_id": "b2",
                "runtime_id": "rt-r2",
                "lease_deadline": now + 3600,
                "created_at": now - 10,
                "probe_after": now + 60,
            },
        },
        record_id="lease-restart-blocked-deleted",
    )
    # 3. Cross-midnight timezone rollover ledger entry (local_date=prev_day, sampled_at in today!)
    today = ccu.local_date(now)
    prev_day = ccu._shift_iso_date(today, -1)
    repo.create(
        "ccu_ledger",
        "owner",
        {
            "account_id": "acct-owner-01",
            "local_date": prev_day,
            "state": "spend",
            "delta_spent": 0.42,
            "sampled_at": now - 60.0,
        },
    )
    return store, repo, now


def test_batch2c_exact_parity_on_1x_synthetic_db_and_zero_full_list_calls(tmp_path, monkeypatch):
    store, repo, now = _seed_1x_with_edge_cases(tmp_path)
    legacy_repo = _LegacyFallbackRepo(repo)
    try:
        monkeypatch.setattr(ccu.time, "time", lambda: now)
        monkeypatch.setattr(native_routes.time, "time", lambda: now)

        # Spy on Repository.list for historical tables during all optimized calls
        scanned_history: list[tuple[str, str, str | None]] = []
        orig_list = Repository.list
        current_label = [""]

        def spy_list(self, kind, owner_id=None, project_id=None, *, include_deleted=False):
            if current_label[0] and kind in {"jobs", "instances", "leases", "events", "usage", "ccu_ledger"}:
                scanned_history.append((current_label[0], kind, owner_id))
            return orig_list(self, kind, owner_id, project_id, include_deleted=include_deleted)

        monkeypatch.setattr(Repository, "list", spy_list)

        # --- 1. native_routes._load_status_snapshot ---
        current_label[0] = ""
        legacy_snap = native_routes._load_status_snapshot(legacy_repo, "owner")
        current_label[0] = "native_status"
        new_snap = native_routes._load_status_snapshot(repo, "owner")
        assert new_snap == legacy_snap
        # Also test no active lease path (historical restart + finished native job)
        monkeypatch.setattr(native, "active_lease", lambda _r, _o: None)
        current_label[0] = ""
        legacy_snap_no_lease = native_routes._load_status_snapshot(legacy_repo, "owner")
        current_label[0] = "native_status_no_lease"
        new_snap_no_lease = native_routes._load_status_snapshot(repo, "owner")
        assert new_snap_no_lease == legacy_snap_no_lease
        assert new_snap_no_lease[1] is not None  # historical restart preserved
        assert new_snap_no_lease[2] is not None  # latest finished native job preserved

        # --- 2. AccountService.list ---
        current_label[0] = ""
        legacy_accounts = AccountService(legacy_repo, "owner").list()
        current_label[0] = "accounts_list"
        new_accounts = AccountService(repo, "owner").list()
        assert new_accounts == legacy_accounts
        assert sum(a["instance_count"] for a in new_accounts) >= 1465

        # --- 3. native_restart candidate discovery ---
        current_label[0] = ""
        legacy_restart_ids = [c["id"] for c in native_restart._iter_restart_candidates(legacy_repo)]
        current_label[0] = "native_restart_candidates"
        new_restart_ids = [c["id"] for c in native_restart._iter_restart_candidates(repo)]
        assert set(new_restart_ids) == set(legacy_restart_ids)
        assert {"lease-restart-recovering", "lease-restart-blocked-deleted"}.issubset(set(new_restart_ids))

        # --- 4. ccu.reconcile_anomalies (with live inspector & secondary verification) ---
        base_values = {
            "acct-owner-01": {"alias": "Main", "balance": 80.0, "rate_hourly": 2.0, "assignments": 2},
            "acct-owner-02": {"alias": "Backup", "balance": 50.0, "rate_hourly": 1.5, "assignments": 2},
        }
        remote_inventories = {
            "acct-owner-01": [
                {"endpoint": "m-s-active-001", "runtime_name": "runtimes/rt-active-001"},
                {"endpoint": "m-s-orphan-hist-001", "runtime_name": "runtimes/rt-hist-001"},
            ],
            "acct-owner-02": [
                {"endpoint": "m-s-external-unknown-999", "runtime_name": "runtimes/rt-ext-999"},
            ],
        }

        def fake_inspector(_r, _owner, acct_id):
            return remote_inventories.get(acct_id, [])

        legacy_vals = copy.deepcopy(base_values)
        current_label[0] = ""
        legacy_anomalies = ccu.reconcile_anomalies(
            legacy_repo,
            "owner",
            legacy_vals,
            source="manual",
            now=now,
            runtime_inspector=fake_inspector,
            notify=False,
        )
        new_vals = copy.deepcopy(base_values)
        current_label[0] = "ccu_reconcile"
        new_anomalies = ccu.reconcile_anomalies(
            repo,
            "owner",
            new_vals,
            source="manual",
            now=now,
            runtime_inspector=fake_inspector,
            notify=False,
        )
        assert new_vals == legacy_vals
        assert new_anomalies == legacy_anomalies
        # Verify historical orphan attribution and unleased job counting both survived pushdown!
        assert new_vals["acct-owner-01"]["reconciliation"]["historical_orphan_count"] == 1
        assert new_vals["acct-owner-02"]["managed_count"] == 1  # unleased active job counted, expired job excluded

        # --- 5. ccu.usage_summary & ccu.usage_overview ---
        current_label[0] = ""
        full_usage = ccu.usage_summary(repo, "owner")
        current_label[0] = "usage_overview"
        ov_usage = ccu.usage_overview(repo, "owner", now=now)
        assert ov_usage["timezone"] == full_usage["timezone"]
        assert ov_usage["local_date"] == full_usage["local_date"]
        assert ov_usage["today_actual_cu"] == full_usage["today_actual_cu"]
        assert ov_usage["active_runtimes"] == full_usage["active_runtimes"]
        assert ov_usage["guard"] == full_usage["guard"]
        assert ov_usage["ccu"] == full_usage["ccu"]
        for a_ov, a_full in zip(ov_usage["accounts"], full_usage["accounts"], strict=True):
            assert a_ov["account_id"] == a_full["account_id"]
            assert a_ov["today_actual_cu"] == a_full["today_actual_cu"]
            assert a_ov["balance"] == a_full["balance"]
            assert a_ov["sampled_at"] == a_full["sampled_at"]
            assert a_ov["below_floor"] == a_full["below_floor"]

        # Assert ZERO historical full Repository.list() calls across all 5 optimized paths!
        assert scanned_history == [], f"Unexpected full Repository.list() calls: {scanned_history}"
    finally:
        store.engine.dispose()


def test_explain_query_plan_avoids_temp_btree_on_hot_queries(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'eqp.db'}")
    repo = Repository(store)
    try:
        def plan(stmt) -> list[str]:
            compiled = stmt.compile(dialect=store.engine.dialect, compile_kwargs={"literal_binds": True})
            with store.engine.connect() as conn:
                return [str(r[-1]) for r in conn.execute(text("EXPLAIN QUERY PLAN " + str(compiled))).all()]

        # All ordered overview/history/native-latest queries must avoid TEMP B-TREE FOR ORDER BY
        ordered_stmts = {
            "overview_recent_jobs": select(*repo._job_summary_columns())
            .where(GpuJobRow.owner_id == "owner", repo._job_visible_predicate())
            .order_by(GpuJobRow.updated_at.desc(), GpuJobRow.id.desc())
            .limit(20),
            "overview_recent_instances": select(*repo._instance_summary_columns())
            .where(GpuInstanceRow.owner_id == "owner", repo._instance_visible_predicate())
            .order_by(GpuInstanceRow.updated_at.desc(), GpuInstanceRow.id.desc())
            .limit(20),
            "history_jobs": select(*repo._job_summary_columns())
            .where(GpuJobRow.owner_id == "owner", repo._job_visible_predicate())
            .order_by(GpuJobRow.created_at.desc(), GpuJobRow.id.desc())
            .limit(21),
            "history_instances": select(*repo._instance_summary_columns())
            .where(GpuInstanceRow.owner_id == "owner", repo._instance_visible_predicate())
            .order_by(GpuInstanceRow.created_at.desc(), GpuInstanceRow.id.desc())
            .limit(21),
            "latest_native_job": select(GpuJobRow)
            .where(GpuJobRow.owner_id == "owner", repo._json_is_true(GpuJobRow, "snapshot", "native_comfy"))
            .order_by(GpuJobRow.created_at.desc(), GpuJobRow.id.desc())
            .limit(1),
        }
        for name, stmt in ordered_stmts.items():
            details = plan(stmt)
            assert any("USING INDEX" in line for line in details), f"{name} did not use index: {details}"
            assert not any("TEMP B-TREE" in line for line in details), f"{name} used TEMP B-TREE: {details}"

        # Account instance count uses covering index without TEMP B-TREE FOR GROUP BY
        acct_plan = plan(
            select(GpuInstanceRow.account_id, func.count(GpuInstanceRow.id))
            .where(
                GpuInstanceRow.owner_id == "owner",
                GpuInstanceRow.account_id.is_not(None),
                GpuInstanceRow.account_id != "",
            )
            .group_by(GpuInstanceRow.account_id)
        )
        assert any("ix_gpu_instances_owner_account_state" in line for line in acct_plan), acct_plan
        assert not any("TEMP B-TREE" in line for line in acct_plan), acct_plan

        # Active job ID scan uses (owner_id, state, created_at) index
        term = tuple(UI_TERMINAL_JOB_STATES)
        active_plan = plan(
            select(GpuJobRow.id).where(
                GpuJobRow.owner_id == "owner",
                GpuJobRow.state.is_not(None),
                GpuJobRow.state.notin_(term),
                func.lower(GpuJobRow.state).notin_(term),
            )
        )
        assert any("ix_gpu_jobs_owner_state_created" in line for line in active_plan), active_plan
    finally:
        store.engine.dispose()
