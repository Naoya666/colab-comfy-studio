from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Barrier

import pytest
from app import db
from app.gpu import legacy_migration
from app.gpu.repository import Repository
from sqlalchemy import create_engine, event


def test_concurrent_repository_initialization_uses_one_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "create_engine", partial(create_engine, pool_size=1, max_overflow=0, pool_timeout=3))
    store = db.Store(f"sqlite:///{tmp_path / 'studio.db'}")
    upgrade = legacy_migration.upgrade_legacy_identity
    checkouts = []
    upgrades = []

    def count_checkout(connection, _record, _proxy):
        checkouts.append(connection)

    def tracked_upgrade(connection):
        upgrades.append(len(checkouts))
        upgrade(connection)

    event.listen(store.engine, "checkout", count_checkout)
    monkeypatch.setattr(legacy_migration, "upgrade_legacy_identity", tracked_upgrade)
    workers = 24
    barrier = Barrier(workers, timeout=10)

    def write_and_read(index):
        barrier.wait()
        repo = Repository(store)
        job = repo.create("jobs", "owner", {"state": "queued", "warmup": True, "index": index})
        return Repository(store).get("jobs", job["id"], "owner")["index"]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        assert list(executor.map(write_and_read, range(workers))) == list(range(workers))
    assert upgrades == [1]
    assert len(checkouts) == 1 + 2 * workers


def test_repository_retries_schema_initialization_after_failure(tmp_path, monkeypatch):
    store = db.Store(f"sqlite:///{tmp_path / 'studio.db'}")
    upgrade = legacy_migration.upgrade_legacy_identity

    def fail_upgrade(_connection):
        raise RuntimeError("migration failed")

    monkeypatch.setattr(legacy_migration, "upgrade_legacy_identity", fail_upgrade)
    with pytest.raises(RuntimeError, match="migration failed"):
        Repository(store)

    monkeypatch.setattr(legacy_migration, "upgrade_legacy_identity", upgrade)
    assert Repository(store).list("jobs", "owner") == []
    assert store._gpu_schema_ready


def test_cursor_codec_and_validation_edge_cases():
    from datetime import datetime, timezone

    from app.gpu.repository import (
        InvalidCursorError,
        cursor_filter_digest,
        decode_cursor,
        encode_cursor,
    )

    dt = datetime(2026, 12, 13, 2, 40, 1, 123456, tzinfo=timezone.utc)
    f_digest = cursor_filter_digest({"kind": "jobs", "state_mode": "all"})
    token = encode_cursor(dt, "job-tie-001", f_digest)
    parsed_dt, parsed_id = decode_cursor(token, f_digest)
    assert parsed_dt == dt
    assert parsed_id == "job-tie-001"

    # Filter mismatch rejected
    other_digest = cursor_filter_digest({"kind": "jobs", "state_mode": "active"})
    with pytest.raises(InvalidCursorError):
        decode_cursor(token, other_digest)

    # Malformed / empty / overlong / wrong version / naive timestamp rejected
    import base64
    import json

    for bad in [
        "",
        "not-valid-base64!!!",
        "a" * 600,
        base64.urlsafe_b64encode(b"[]").decode(),
        base64.urlsafe_b64encode(json.dumps({"v": 2, "c": dt.isoformat(), "id": "x", "f": f_digest}).encode()).decode(),
        base64.urlsafe_b64encode(
            json.dumps({"v": True, "c": dt.isoformat(), "id": "x", "f": f_digest}).encode()
        ).decode(),
        base64.urlsafe_b64encode(
            json.dumps({"v": 1, "c": "2026-12-13T02:40:01", "id": "x", "f": f_digest}).encode()
        ).decode(),
        base64.urlsafe_b64encode(json.dumps({"v": 1, "c": "bad-date", "id": "x", "f": f_digest}).encode()).decode(),
        base64.urlsafe_b64encode(json.dumps({"v": 1, "c": dt.isoformat(), "id": "", "f": f_digest}).encode()).decode(),
    ]:
        with pytest.raises(InvalidCursorError):
            decode_cursor(bad, f_digest)


def test_overview_summary_and_history_pagination_edge_cases(tmp_path):
    from datetime import datetime, timedelta, timezone

    from app.gpu.repository import (
        GpuInstanceRow,
        GpuJobRow,
        InvalidCursorError,
    )
    from sqlalchemy import update

    store = db.Store(f"sqlite:///{tmp_path / 'pag.db'}")
    repo = Repository(store)
    base_dt = datetime(2026, 12, 13, 3, 0, 0, 500000, tzinfo=timezone.utc)

    # Multi-tenant isolation: other-user data must never leak into owner's overview or pages
    repo.create("jobs", "other", {"state": "running", "workflow_key": "txt2img/a"}, record_id="other-j1")
    repo.create(
        "instances",
        "other",
        {"state": "ready", "instance_pool": "native", "account_id": "acc-other"},
        record_id="other-i1",
    )

    # Owner jobs: 5 jobs sharing identical created_at (tie-breaker test) + system jobs + NULL state + cleared job
    tie_ids = [f"job-tie-{i:02d}" for i in range(5)]
    for jid in tie_ids:
        repo.create(
            "jobs",
            "owner",
            {
                "state": "completed",
                "workflow_key": "txt2img/sdxl",
                "provider": "colab",
                "snapshot": {"graph": {"1": {"secret": "must-not-leak"}}, "resolved_params": {"prompt": "secret"}},
                "request_body": {"prompt": "secret"},
                "params": {"prompt": "secret"},
                "output_asset_ids": [f"asset-{jid}"],
            },
            record_id=jid,
        )
    with store.Session.begin() as s:
        s.execute(
            update(GpuJobRow).where(GpuJobRow.id.in_(tie_ids)).values(created_at=base_dt, updated_at=base_dt)
        )

    # Cleared terminal job (hidden by default, shown with include_cleared=True)
    repo.create(
        "jobs",
        "owner",
        {"state": "failed_final", "workflow_key": "txt2img/sdxl", "history_cleared_at": 1700000000.0},
        record_id="job-cleared",
    )
    # Active non-system job, active system job, and legacy NULL-state job
    repo.create(
        "jobs",
        "owner",
        {"state": "running", "workflow_key": "txt2img/sdxl", "progress": 0.5, "stage": "running"},
        record_id="job-active-user",
    )
    repo.create(
        "jobs",
        "owner",
        {"state": "running", "workflow_key": "system/native-comfy", "snapshot": {"native_comfy": True}},
        record_id="job-active-sys",
    )
    repo.create(
        "jobs",
        "owner",
        {"state": None, "workflow_key": "txt2img/legacy"},
        record_id="job-null-state",
    )

    # Owner instances: releasing, quarantined, cleanup_pending, unknown, deleted, cleared-deleted, CPU transfer
    repo.create(
        "instances",
        "owner",
        {"state": "releasing", "instance_pool": "native", "account_id": "a1", "handle": {"token": "secret"}},
        record_id="inst-releasing",
    )
    repo.create(
        "instances",
        "owner",
        {"state": "quarantined", "instance_pool": "native", "account_id": "a1"},
        record_id="inst-quarantined",
    )
    repo.create(
        "instances",
        "owner",
        {"state": "cleanup_pending", "instance_pool": "native", "account_id": "a1"},
        record_id="inst-cleanup",
    )
    repo.create(
        "instances",
        "owner",
        {"state": "unknown", "instance_pool": "native", "account_id": "a1"},
        record_id="inst-unknown",
    )
    repo.create(
        "instances",
        "owner",
        {"state": "ready", "runtime_spec_requested": {"variant": "VARIANT_CPU"}, "account_id": "a1"},
        record_id="inst-cpu",
    )
    repo.create(
        "instances",
        "owner",
        {"state": "deleted", "runtime_deleted": True, "account_id": "a1", "history_cleared_at": 1700000000.0},
        record_id="inst-cleared",
    )

    # Overview counts before any native ready GPU instance
    ov = repo.get_overview_summary("owner")
    assert ov["active_jobs_total"] == 3  # active-user + active-sys + null-state
    assert ov["active_jobs_count"] == 2  # excludes active-sys
    assert ov["has_active_jobs"] is True
    assert ov["active_instances_count"] == 5  # releasing + quarantined + cleanup_pending + unknown + cpu
    assert ov["has_active_instances"] is True
    assert ov["native_ready"] is False  # CPU instance is cpu_transfer, not native!
    assert all(j["id"] != "other-j1" and j["id"] != "job-cleared" for j in ov["recent_jobs"])
    assert all(i["id"] != "other-i1" and i["id"] != "inst-cleared" for i in ov["recent_instances"])
    # Ensure no full snapshot/request_body/params/handle leaked in summaries
    for j in ov["recent_jobs"]:
        for forbidden in ("snapshot", "request_body", "params", "resolved_params", "data"):
            assert forbidden not in j
    for inst in ov["recent_instances"]:
        for forbidden in ("handle", "connection_info", "data", "transfer_history"):
            assert forbidden not in inst

    # Add a legacy native GPU instance (no instance_pool key) in retained_idle -> native_ready becomes True
    repo.create(
        "instances",
        "owner",
        {"state": "retained_idle", "account_id": "a1"},
        record_id="inst-native-ready",
    )
    assert repo.get_overview_summary("owner")["native_ready"] is True

    # Paginate all visible jobs across tie-timestamp boundary with page size 2
    seen_ids: list[str] = []
    cursor = None
    while True:
        page = repo.list_history_jobs_page("owner", limit=2, cursor=cursor)
        seen_ids.extend(item["id"] for item in page["items"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert len(seen_ids) == len(set(seen_ids))  # zero duplicates
    assert set(seen_ids) == set(tie_ids) | {"job-active-user", "job-active-sys", "job-null-state"}
    # Tie group must appear in strict id DESC order
    tie_positions = [seen_ids.index(tid) for tid in sorted(tie_ids, reverse=True)]
    assert tie_positions == sorted(tie_positions)

    # Filter change with previous cursor raises InvalidCursorError
    p1 = repo.list_history_jobs_page("owner", limit=2, system="all")
    assert p1["next_cursor"] is not None
    with pytest.raises(InvalidCursorError):
        repo.list_history_jobs_page("owner", limit=2, cursor=p1["next_cursor"], system="exclude")
    with pytest.raises(InvalidCursorError):
        repo.list_history_jobs_page("owner", limit=2, cursor=p1["next_cursor"], state="completed")

    # System filters
    sys_only = repo.list_history_jobs_page("owner", limit=20, system="only")
    assert [j["id"] for j in sys_only["items"]] == ["job-active-sys"]
    sys_excl = repo.list_history_jobs_page("owner", limit=20, system="exclude")
    assert "job-active-sys" not in {j["id"] for j in sys_excl["items"]}

    # Empty page returns items=[] and next_cursor=None
    empty = repo.list_history_jobs_page("unknown-owner", limit=20)
    assert empty == {"items": [], "next_cursor": None}

    # Same-timestamp pagination for instances + insert/clear mid-pagination
    inst_ties = [f"inst-tie-{i:02d}" for i in range(4)]
    for iid in inst_ties:
        repo.create("instances", "owner", {"state": "deleted", "account_id": "a1"}, record_id=iid)
    with store.Session.begin() as s:
        s.execute(
            update(GpuInstanceRow)
            .where(GpuInstanceRow.id.in_(inst_ties))
            .values(created_at=base_dt - timedelta(hours=1), updated_at=base_dt - timedelta(hours=1))
        )
    ip1 = repo.list_history_instances_page("owner", limit=2, state="deleted")
    assert [i["id"] for i in ip1["items"]] == ["inst-tie-03", "inst-tie-02"]
    # Clear an unseen item and insert a newer item mid-pagination
    repo.update("instances", "inst-tie-01", {"history_cleared_at": 1700000001.0}, "owner")
    repo.create("instances", "owner", {"state": "deleted", "account_id": "a1"}, record_id="inst-newest")
    ip2 = repo.list_history_instances_page("owner", limit=2, state="deleted", cursor=ip1["next_cursor"])
    # inst-newest has newer created_at so does not duplicate into page 2; inst-tie-01 was cleared so skipped
    assert [i["id"] for i in ip2["items"]] == ["inst-tie-00"]
    assert ip2["next_cursor"] is None


def test_postgresql_dialect_compilation_for_all_new_queries(tmp_path):
    """Compile every new JSON/aggregation/cursor query against PostgreSQL dialect to guarantee dual-DB compatibility."""
    from datetime import datetime, timezone

    from app.gpu.repository import (
        UI_TERMINAL_JOB_STATES,
        GpuInstanceRow,
        GpuJobRow,
        GpuLeaseRow,
    )
    from sqlalchemy import Float, and_, cast, func, or_, select
    from sqlalchemy.dialects import postgresql

    store = db.Store(f"sqlite:///{tmp_path / 'pg-compile.db'}")
    repo = Repository(store)
    # Force PostgreSQL dialect branch on Repository helpers
    repo._is_sqlite = lambda: False  # type: ignore[method-assign]
    pg = postgresql.dialect()

    dt = datetime(2026, 12, 13, 3, 0, 0, 123456, tzinfo=timezone.utc)
    stmts = {
        "job_summary_cursor": select(*repo._job_summary_columns())
        .where(
            GpuJobRow.owner_id == "owner",
            repo._job_visible_predicate(),
            repo._non_system_job_predicate(),
            or_(GpuJobRow.created_at < dt, and_(GpuJobRow.created_at == dt, GpuJobRow.id < "id-1")),
        )
        .order_by(GpuJobRow.created_at.desc(), GpuJobRow.id.desc())
        .limit(21),
        "instance_summary_active": select(*repo._instance_summary_columns())
        .where(
            GpuInstanceRow.owner_id == "owner",
            repo._instance_visible_predicate(),
            repo._instance_active_predicate(),
            repo._instance_native_ready_predicate(),
        )
        .order_by(GpuInstanceRow.updated_at.desc(), GpuInstanceRow.id.desc())
        .limit(20),
        "latest_native_job": select(GpuJobRow)
        .where(
            GpuJobRow.owner_id == "owner",
            repo._json_is_true(GpuJobRow, "snapshot", "native_comfy", strict_bool=False),
        )
        .order_by(GpuJobRow.created_at.desc(), GpuJobRow.id.desc())
        .limit(1),
        "latest_restart_lease": select(GpuLeaseRow)
        .where(
            GpuLeaseRow.owner_id == "owner",
            repo._json_is_not_null(GpuLeaseRow, "native_restart"),
            repo._json_is_not_null(GpuLeaseRow, "native_restart", "created_at"),
        )
        .order_by(cast(repo._json_text(GpuLeaseRow, "native_restart", "created_at"), Float).desc())
        .limit(1),
        "restart_candidates": select(GpuLeaseRow.id, GpuLeaseRow.owner_id).where(
            or_(
                repo._json_text(GpuLeaseRow, "native_restart", "phase").in_(("checking", "syncing")),
                repo._json_is_true(GpuLeaseRow, "native_restart", "retry_blocked", strict_bool=False),
            )
        ),
        "ccu_recon_leases": select(
            GpuLeaseRow.id,
            repo._json_nonempty_object(GpuLeaseRow, "handle"),
            repo._json_nonempty_object(GpuLeaseRow, "tunnel_assign_params"),
        ).where(GpuLeaseRow.owner_id == "owner"),
        "active_job_ids": select(GpuJobRow.id).where(
            GpuJobRow.owner_id == "owner",
            GpuJobRow.state.is_not(None),
            GpuJobRow.state.notin_(tuple(UI_TERMINAL_JOB_STATES)),
            func.lower(GpuJobRow.state).notin_(tuple(UI_TERMINAL_JOB_STATES)),
        ),
    }
    for name, stmt in stmts.items():
        sql = str(stmt.compile(dialect=pg))
        assert "json_extract" not in sql, f"SQLite json_extract leaked into PG query {name}: {sql}"
        assert "json_type(" not in sql, f"SQLite json_type leaked into PG query {name}: {sql}"
        if name != "active_job_ids":
            assert "->>" in sql or "->" in sql, f"Expected PostgreSQL JSON operator in {name}: {sql}"
    assert "json_typeof" in str(stmts["ccu_recon_leases"].compile(dialect=pg))


def test_targeted_repository_queries_legacy_and_null_handling(tmp_path):
    from app.gpu.repository import GpuInstanceRow
    from sqlalchemy import update

    store = db.Store(f"sqlite:///{tmp_path / 'targeted.db'}")
    repo = Repository(store)

    # Legacy instance where typed account_id column is NULL but JSON has account_id
    repo.create("instances", "owner", {"state": "ready", "account_id": "acc-1"}, record_id="i-typed-1")
    repo.create("instances", "owner", {"state": "deleted", "account_id": "acc-1"}, record_id="i-typed-2")
    repo.create("instances", "owner", {"state": "busy", "account_id": "acc-2"}, record_id="i-legacy")
    with store.Session.begin() as s:
        s.execute(update(GpuInstanceRow).where(GpuInstanceRow.id == "i-legacy").values(account_id=None))

    counts = repo.count_instances_by_account("owner", {"ready", "busy"})
    assert counts == {"acc-1": (2, 1), "acc-2": (1, 1)}

    # Restart candidate refs must NOT filter out deleted leases if retry_blocked=True or phase active
    repo.create(
        "leases",
        "owner",
        {"state": "deleted", "native_restart": {"id": "r1", "phase": "failed", "retry_blocked": True, "created_at": 100.0}},
        record_id="l-blocked-deleted",
    )
    repo.create(
        "leases",
        "owner",
        {"state": "idle", "native_restart": {"id": "r2", "phase": "recovering", "created_at": 200.0}},
        record_id="l-recovering",
    )
    repo.create(
        "leases",
        "owner",
        {"state": "idle", "native_restart": {"id": "r3", "phase": "succeeded", "created_at": 300.0}},
        record_id="l-done",
    )
    refs = repo.list_native_restart_candidate_refs(("checking", "syncing", "rebooting", "recovering"), batch_size=1)
    assert {r["id"] for r in refs} == {"l-blocked-deleted", "l-recovering"}
    latest_restart = repo.get_latest_native_restart_lease("owner")
    assert latest_restart is not None and latest_restart["id"] == "l-done"

    # CCU active jobs treats expired as terminal and excludes mock
    repo.create("jobs", "owner", {"state": "expired", "provider": "colab", "account_id": "acc-1"}, record_id="j-exp")
    repo.create("jobs", "owner", {"state": "running", "provider": "mock", "account_id": "acc-1"}, record_id="j-mock")
    repo.create("jobs", "owner", {"state": "running", "provider": "colab", "account_id": "acc-1"}, record_id="j-live")
    active = repo.list_ccu_active_jobs(
        "owner", terminal_states={"completed", "failed", "cancelled", "expired"}, account_ids={"acc-1"}
    )
    assert [j["id"] for j in active] == ["j-live"]


def test_native_ready_matches_instance_pool_for_explicit_and_legacy_instances(tmp_path):
    from app.gpu.instances import POOL_NATIVE, VALID_POOLS, instance_pool_of

    repo = Repository(db.Store(f"sqlite:///{tmp_path / 'pools.db'}"))
    examples = [{"instance_pool": pool} for pool in sorted(VALID_POOLS | {"ephemeral"})]
    examples.extend([
        {},
        {"runtime_spec_requested": {"key": {"variant": "VARIANT_CPU"}}},
        {"instance_pool": "reverse", "native_comfy": True},
    ])
    for idx, payload in enumerate(examples):
        owner = f"owner-{idx}"
        repo.create("instances", owner, {"state": "busy", **payload})
        overview = repo.get_overview_summary(owner)
        assert overview["active_instances_count"] == 1
        assert overview["native_ready"] == (instance_pool_of(payload) == POOL_NATIVE), payload
