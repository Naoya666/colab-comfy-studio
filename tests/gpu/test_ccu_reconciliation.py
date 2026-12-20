"""CU reconciliation: balance sampling, attribution and idle-runtime detection."""

import pytest
from app.db import Store
from app.gpu import ccu
from app.gpu.repository import Repository

OWNER = "owner-1"


def make_repo(tmp_path, name="ccu.db"):
    return Repository(Store("sqlite:///" + str(tmp_path / name)))


def test_normalize_subscription_supports_tunnel_and_rest_shapes():
    tunnel = {
        "currentBalance": 2500.0,
        "consumptionRateHourly": 1.57,
        "assignmentsCount": 0,
        "eligibleGpus": ["T4", "L4"],
    }
    rest = {
        "subscription": {
            "paidComputeUnitsBalance": "12.5",
            "consumptionRateHourly": 0.5,
            "assignmentsCount": 2,
        }
    }
    assert ccu.normalize_subscription(tunnel) == {"balance": 2500.0, "rate": 1.57, "assignments": 0}
    assert ccu.normalize_subscription(rest) == {"balance": 12.5, "rate": 0.5, "assignments": 2}
    assert ccu.normalize_subscription({}) == {"balance": None, "rate": None, "assignments": None}


def sample(repo, balance, at, account="acc-1", source="tick", **fields):
    return ccu.sample_and_record(repo, OWNER, account, source,
                                 sampler=lambda *_: {"balance": balance, **fields}, now=at)


def open_session(repo, ident, kind, start, *, account="acc-1", accelerator="L4"):
    repo.create("instances", OWNER, {
        "provider": "colab", "account_id": account, "state": "busy", "lease_id": f"lease-{ident}",
    }, record_id=ident)
    policy = {"lifecycle": "smart" if kind == "smart_reuse" else "save"}
    snapshot = {"native_comfy": kind == "native_comfy", "system_smoke": kind == "smoke"}
    job = repo.create("jobs", OWNER, {
        "provider": "colab", "account_id": account, "instance_id": ident, "state": "running",
        "execution_policy": policy, "snapshot": snapshot, "prep": kind == "prep",
    }, record_id=f"job-{ident}")
    lease = repo.create("leases", OWNER, {
        "provider": "colab", "account_id": account, "instance_id": ident, "state": "active",
        "owner_job_id": job["id"], "handle": {"runtime_name": f"runtime-{ident}"},
        "selected_spec": {"accelerator": accelerator, "variant": "VARIANT_CPU" if accelerator == "NONE" else "VARIANT_GPU"},
    }, record_id=f"lease-{ident}")
    ccu.open_instance_session(repo, job, lease, start)
    return job


def test_owner_deltas_topup_midnight_and_failed_sample(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app.config import settings
    from app.gpu.cu_guard import CuGuardService

    repo = make_repo(tmp_path)
    monkeypatch.setattr(settings, "studio_timezone", "Asia/Shanghai")
    midnight = datetime(2026, 11, 21, tzinfo=ZoneInfo("Asia/Shanghai")).timestamp()
    repo.create("accounts", OWNER, {"enabled": True}, record_id="acc-1")
    guard = CuGuardService(repo, lambda: midnight - 1)
    guard.save(OWNER, {"daily_limit_cu": 2, "min_balance_cu": 10})
    sample(repo, 12, midnight - 60)
    sample(repo, 10, midnight - 1)
    assert guard.state(OWNER)["status"] == "hard_balance_floor"
    sample(repo, None, midnight - 0.5)
    assert guard.state(OWNER)["status"] == "soft_daily_limit"
    assert ccu.snapshots(repo, OWNER)["acc-1"]["error"] == "sample_failed"
    guard = CuGuardService(repo, lambda: midnight)
    assert guard.state(OWNER)["status"] == "ok"
    sample(repo, 40, midnight)
    sample(repo, 39, midnight + 1)
    sample(repo, 39, midnight + 2)
    rows = sorted(repo.list("ccu_ledger", OWNER), key=lambda row: row["sampled_at"])
    assert [r["state"] for r in rows] == ["baseline", "spend", "topup", "spend"]
    assert [r["delta_spent"] for r in rows] == [0, 2, 0, 1]
    assert [r["local_date"] for r in rows] == ["2026-11-20"] * 2 + ["2026-11-21"] * 2
    assert guard.state(OWNER)["today_actual_cu"] == 1
    assert ccu.usage_summary(repo, OWNER)["history_actual_cu"] == 3
    assert repo.list("ccu_ledger", "other-owner") == []


@pytest.mark.parametrize("kind", ["single_job", "native_comfy", "prep", "smoke"])
def test_session_attributes_live_and_delayed_charges_then_seals(tmp_path, monkeypatch, kind):
    repo = make_repo(tmp_path)
    repo.create("accounts", OWNER, {"enabled": True}, record_id="acc-1")
    job = open_session(repo, "first", kind, 1010)
    sample(repo, 20, 1000, source="alloc_before")
    sample(repo, 19.8, 1070, rate_hourly=1.5, assignments=1)
    assert repo.get("jobs", job["id"], OWNER)["actual_units"] == pytest.approx(0.2)
    row = repo.list("instance_usage_segments", OWNER)[0]
    assert row["estimated_cu"] == pytest.approx(0.025)
    monkeypatch.setattr(ccu, "sampling_enabled", lambda: True)
    monkeypatch.setattr(ccu, "sample_account_balance", lambda *_: {"balance": 19.6, "at": 1101})
    ccu.close_instance_session(repo, OWNER, "first", 1100, "confirmed_delete")
    row = repo.list("instance_usage_segments", OWNER)[0]
    assert row["state"] == "reconciling"
    assert row["session_kind"] == kind
    assert row["ccu_after"] == 19.6
    assert row["actual_cu"] == pytest.approx(0.4)
    sample(repo, 19.1, 1160)
    ccu.tick_ccu(repo, OWNER, now=1220, sampler=lambda *_: {"balance": 18.9})
    row = repo.list("instance_usage_segments", OWNER)[0]
    assert row["state"] == "closed" and row["actual_cu"] == pytest.approx(0.9)
    assert repo.get("jobs", job["id"], OWNER)["actual_units"] == pytest.approx(0.9)
    assert ccu.usage_summary(repo, OWNER)["history_actual_cu"] == pytest.approx(1.1)


@pytest.mark.parametrize("kind", ["image_reverse", "dataset_caption"])
def test_native_borrow_charges_only_the_host_session(tmp_path, kind):
    repo = make_repo(tmp_path)
    host = open_session(repo, "native", "native_comfy", 1000)
    borrower = repo.create("jobs", OWNER, {
        "instance_id": "native", "state": "completed", "execution_seconds": 30,
        "job_kind": kind, "cu_accounting_mode": "native_session_reference",
    })
    sample(repo, 20, 1000)
    sample(repo, 19, 1060)
    segment, = repo.list("instance_usage_segments", OWNER)
    assert segment["session_kind"] == "native_comfy"
    assert segment["actual_cu"] == 1
    assert [item["job_id"] for item in segment["jobs"]] == [host["id"]]
    assert repo.get("jobs", host["id"], OWNER)["actual_units"] == 1
    assert not repo.get("jobs", borrower["id"], OWNER).get("actual_units")


def test_reuse_job_and_idle_attribution_and_new_instance_seals_previous(tmp_path):
    repo = make_repo(tmp_path)
    job = open_session(repo, "first", "smart_reuse", 1000)
    repo.update("jobs", job["id"], {"state": "completed", "execution_seconds": 100}, OWNER)
    repo.create("jobs", OWNER, {"instance_id": "first", "state": "completed", "execution_seconds": 200}, record_id="second-job")
    sample(repo, 20, 1000)
    sample(repo, 16, 1400)
    ccu.close_instance_session(repo, OWNER, "first", 1400, "watchdog")
    sample(repo, 15, 1460, source="alloc_before")
    open_session(repo, "next", "single_job", 1461)
    sample(repo, 14, 1470)
    rows = {row["instance_id"]: row for row in repo.list("instance_usage_segments", OWNER)}
    first = rows["first"]
    assert first["state"] == "closed" and first["actual_cu"] == 5
    assert [row["actual_cu"] for row in first["jobs"]] == [1.25, 2.5]
    assert first["idle_cu"] == 1.25
    assert rows["next"]["actual_cu"] == 1
    assert ccu.sessions(repo, OWNER, date=ccu.local_date(1000), kind="smart_reuse", limit=1)[1] == 1


def test_multiple_online_instances_share_debit_by_spec_rate(tmp_path):
    repo = make_repo(tmp_path)
    open_session(repo, "gpu", "single_job", 1000)
    open_session(repo, "cpu", "prep", 1000, accelerator="NONE")
    sample(repo, 20, 1000)
    sample(repo, 18.29, 1060, assignments=2, rate_hourly=100)
    rows = {row["instance_id"]: row for row in repo.list("instance_usage_segments", OWNER)}
    assert rows["gpu"]["actual_cu"] == pytest.approx(1.64)
    assert rows["cpu"]["actual_cu"] == pytest.approx(0.07)
    assert all(row["attribution"] == "prorated" for row in rows.values())


def test_tick_ccu_flags_dedupes_and_resolves_idle_runtime(tmp_path, monkeypatch):
    repo = make_repo(tmp_path)
    repo.create(
        "accounts",
        OWNER,
        {"account_id": "acc-1", "alias": "算力号", "enabled": True, "provider": "colab"},
        record_id="acc-1",
    )
    samples = {"acc-1": {"balance": 50.0, "rate": 1.0, "assignments": 1, "at": 10.0}}
    sampler = lambda *args, **kwargs: samples["acc-1"]  # noqa: E731

    first = ccu.tick_ccu(repo, OWNER, sampler=sampler, now=1000.0)
    anomaly = first["anomalies"][0]
    assert anomaly["account_id"] == "acc-1"
    assert anomaly["assignments"] == 1
    assert anomaly["first_seen"] == 1000.0
    assert anomaly["resolved_at"] is None
    assert first["snapshots"]["acc-1"]["balance"] == 50.0
    assert first["snapshots"]["acc-1"]["active_jobs"] == 0

    second = ccu.tick_ccu(repo, OWNER, sampler=sampler, now=1060.0)
    assert second["anomalies"][0]["first_seen"] == 1000.0
    assert second["anomalies"][0]["last_seen"] == 1060.0

    samples["acc-1"] = {"balance": 50.0, "rate": 0.0, "assignments": 0, "at": 20.0}
    third = ccu.tick_ccu(repo, OWNER, sampler=sampler, now=1120.0)
    assert third["anomalies"][0]["resolved_at"] == 1120.0


def test_tick_ccu_does_not_flag_when_a_job_owns_the_assignment(tmp_path, monkeypatch):
    repo = make_repo(tmp_path)
    repo.create(
        "accounts",
        OWNER,
        {"account_id": "acc-1", "alias": "算力号", "enabled": True, "provider": "colab"},
        record_id="acc-1",
    )
    repo.create(
        "jobs",
        OWNER,
        {"id": "job-live", "account_id": "acc-1", "provider": "colab", "state": "running"},
        record_id="job-live",
    )
    state = ccu.tick_ccu(
        repo,
        OWNER,
        sampler=lambda *args, **kwargs: {"balance": 40.0, "rate": 1.0, "assignments": 1, "at": 30.0},
        now=2000.0,
    )
    assert state["anomalies"] == []
    assert state["snapshots"]["acc-1"]["active_jobs"] == 1


def test_usage_reports_measured_versus_estimated(tmp_path, monkeypatch):
    from app import main

    repo = make_repo(tmp_path)
    cutover = repo.store.get("settings", "cu-ledger-cutover")["epoch"]
    now = cutover - 1
    repo.create(
        "usage",
        OWNER,
        {
            "job_id": "job-measured",
            "provider": "colab",
            "units": 0.26,
            "units_estimate": 0.26,
            "units_actual": 0.175,
            "created_epoch": now,
        },
        record_id="usage-measured",
    )
    repo.create(
        "usage",
        OWNER,
        {
            "job_id": "job-unmeasured",
            "provider": "colab",
            "units": 0.1,
            "units_estimate": 0.1,
            "units_actual": None,
            "created_epoch": now,
        },
        record_id="usage-unmeasured",
    )

    repo.create("usage", OWNER, {"provider": "colab", "units_actual": 1.0, "created_epoch": cutover + 1})
    result = main.usage(repo.store, OWNER)
    reconciliation = result["reconciliation"]
    assert reconciliation["measured_jobs"] == 1
    assert reconciliation["unmeasured_jobs"] == 1
    assert reconciliation["measured_actual_units"] == pytest.approx(0.175)
    assert reconciliation["variance_units"] == pytest.approx(0.175 - 0.26)
    assert result["actual_units"] == pytest.approx(0.175)
    assert result["today_actual_cu"] == 0
    assert result["daily_history"][0]["legacy_actual_cu"] == pytest.approx(0.175)
    assert sum(day["actual_cu"] for day in result["daily_history"]) == result["history_actual_cu"]


def test_manual_balance_queries_owner_accounts_and_preserves_zero(tmp_path, monkeypatch):
    from app.common import current_user, get_store
    from app.main import app
    from fastapi.testclient import TestClient

    repo = make_repo(tmp_path)
    for account_id, owner_id, fields in [
        ("zero", OWNER, {"allow_allocation": False}),
        ("paid", OWNER, {}),
        ("unavailable", OWNER, {}),
        ("disabled", OWNER, {"enabled": False}),
        ("mock", OWNER, {"provider": "mock"}),
        ("other-owner", "other", {}),
    ]:
        repo.create("accounts", owner_id, {"account_id": account_id, **fields}, record_id=account_id)

    monkeypatch.setattr(ccu, "sampling_enabled", lambda: True)

    def sample(_repo, owner_id, account_id):
        assert owner_id == OWNER
        return {
            "zero": {"balance": 0, "at": 10},
            "paid": {"balance": 13.25, "at": 11},
            "unavailable": None,
        }[account_id]

    monkeypatch.setattr(ccu, "sample_account_balance", sample)
    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": OWNER})
    monkeypatch.setitem(app.dependency_overrides, get_store, lambda: repo.store)

    response = TestClient(app).get("/api/gpu/compute/cu-balance")
    assert response.status_code == 200
    balances = response.json()["data"]
    assert balances["total_balance"] == 13.25
    assert set(balances["snapshots"]) == {"zero", "paid", "unavailable"}
    assert balances["snapshots"]["zero"]["balance"] == 0
    assert balances["snapshots"]["unavailable"]["balance"] is None
    assert balances["snapshots"]["unavailable"]["error"] == "sample_failed"
    assert {row["source"] for row in repo.list("ccu_ledger", OWNER)} == {"manual"}


def test_cu_guard_http_validates_and_persists_owner_limits(tmp_path, monkeypatch):
    from app.common import current_user, get_store
    from app.main import app
    from fastapi.testclient import TestClient

    repo = make_repo(tmp_path)
    monkeypatch.setenv("GPU_DAILY_UNITS", "12.5")
    user = {"id": OWNER, "role": "admin"}
    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: user)
    monkeypatch.setitem(app.dependency_overrides, get_store, lambda: repo.store)
    client = TestClient(app)
    path = "/api/gpu/cu/guard"
    assert client.get(path).json()["data"]["daily_limit_cu"] == 12.5
    monkeypatch.setenv("GPU_DAILY_UNITS", "4")
    assert client.get(path).json()["data"]["daily_limit_cu"] == 12.5
    for value in [-1, "2", True, 10**500]:
        assert client.put(path, json={"daily_limit_cu": value}).status_code == 422
    assert client.put(path, json={"daily_limit_cu": 0, "min_balance_cu": 2}).json()["data"]["status"] == "soft_daily_limit"
    reopened = make_repo(tmp_path)
    monkeypatch.setitem(app.dependency_overrides, get_store, lambda: reopened.store)
    usage = client.get("/api/gpu/usage").json()["data"]
    assert usage["guard"]["daily_limit_cu"] == 0
    assert usage["guard"]["min_balance_cu"] == 2
    user["role"] = "user"
    assert client.put(path, json={"daily_limit_cu": None}).status_code == 403
    user["role"] = "admin"
    assert client.put(path, json={"daily_limit_cu": None, "min_balance_cu": None}).json()["data"]["status"] == "ok"


def test_cu_sessions_and_daily_pagination_and_date_range(tmp_path, monkeypatch):
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from app.common import current_user, get_store
    from app.config import settings
    from app.main import app
    from fastapi.testclient import TestClient

    repo = make_repo(tmp_path)
    monkeypatch.setattr(settings, "studio_timezone", "Asia/Shanghai")
    monkeypatch.setattr(ccu, "sampling_enabled", lambda: False)
    repo.create("accounts", OWNER, {"enabled": True}, record_id="acc-1")

    tz = ZoneInfo("Asia/Shanghai")
    base_day = datetime(2026, 11, 1, 10, 0, tzinfo=tz)
    balance = 100.0
    sample(repo, balance, (base_day - timedelta(days=1)).timestamp())

    # Create 12 distinct days, each with 1 closed session (alternating kind) and 1.0 CU debit.
    for idx in range(12):
        ts = (base_day + timedelta(days=idx)).timestamp()
        kind = "native_comfy" if idx % 2 == 0 else "single_job"
        open_session(repo, f"inst-{idx:02d}", kind, ts)
        balance = round(balance - 1.0, 6)
        sample(repo, balance, ts + 60)
        ccu.close_instance_session(repo, OWNER, f"inst-{idx:02d}", ts + 120, "confirmed_delete")

    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": OWNER})
    monkeypatch.setitem(app.dependency_overrides, get_store, lambda: repo.store)
    client = TestClient(app)

    # /api/gpu/usage defaults recent_sessions to 10 items while reporting full count & actual total.
    usage = client.get("/api/gpu/usage").json()["data"]
    assert len(usage["recent_sessions"]) == 10
    assert usage["recent_sessions_count"] == 12
    assert usage["recent_sessions_actual_cu"] == pytest.approx(12.0)

    # /api/gpu/cu/sessions defaults to limit=10 and supports offset pagination.
    p1 = client.get("/api/gpu/cu/sessions").json()["data"]
    assert p1["limit"] == 10 and p1["offset"] == 0
    assert len(p1["sessions"]) == 10 and p1["total"] == 12
    assert p1["total_actual_cu"] == pytest.approx(12.0)

    p2 = client.get("/api/gpu/cu/sessions", params={"offset": 10}).json()["data"]
    assert len(p2["sessions"]) == 2 and p2["total"] == 12
    assert {row["instance_id"] for row in p1["sessions"]}.isdisjoint({row["instance_id"] for row in p2["sessions"]})

    # Date range + kind filtering on sessions.
    filtered = client.get(
        "/api/gpu/cu/sessions",
        params={"start_date": "2026-11-03", "end_date": "2026-11-07", "kind": "native_comfy"},
    ).json()["data"]
    assert filtered["total"] == 3  # Nov 3 (idx 2), Nov 5 (idx 4), Nov 7 (idx 6)
    assert filtered["total_actual_cu"] == pytest.approx(3.0)
    assert [row["local_date"] for row in filtered["sessions"]] == ["2026-11-07", "2026-11-05", "2026-11-03"]

    # Invalid date range returns 422 on both endpoints.
    assert client.get(
        "/api/gpu/cu/sessions",
        params={"start_date": "2026-11-10", "end_date": "2026-11-05"},
    ).status_code == 422
    assert client.get(
        "/api/gpu/cu/daily",
        params={"start_date": "2026-11-10", "end_date": "2026-11-05"},
    ).status_code == 422

    # /api/gpu/cu/daily defaults to 10 days per page with full range totals.
    d1 = client.get("/api/gpu/cu/daily").json()["data"]
    assert d1["limit"] == 10 and d1["offset"] == 0
    assert len(d1["days"]) == 10 and d1["total"] == 12
    assert d1["total_actual_cu"] == pytest.approx(12.0)
    assert d1["total_sessions"] == 12
    assert d1["days"][0]["date"] == "2026-11-12"

    d2 = client.get("/api/gpu/cu/daily", params={"offset": 10}).json()["data"]
    assert [day["date"] for day in d2["days"]] == ["2026-11-02", "2026-11-01"]
    assert d2["total"] == 12

    # Date range filtering on daily summary.
    dr = client.get(
        "/api/gpu/cu/daily",
        params={"start_date": "2026-11-04", "end_date": "2026-11-06"},
    ).json()["data"]
    assert [day["date"] for day in dr["days"]] == ["2026-11-06", "2026-11-05", "2026-11-04"]
    assert dr["total"] == 3
    assert dr["total_actual_cu"] == pytest.approx(3.0)
    assert dr["total_sessions"] == 3


def test_real_balance_query_skips_unlinked_and_drive_only_accounts(tmp_path, monkeypatch):
    import time

    from app.gpu.colab import GoogleColabProvider
    from app.security import encrypt_secret

    repo = make_repo(tmp_path)
    monkeypatch.setenv("GPU_GOOGLE_CLIENT_ID", "client-id")
    monkeypatch.setenv("GPU_GOOGLE_CLIENT_SECRET", "client-secret")
    monkeypatch.setattr(ccu, "sampling_enabled", lambda: True)

    for aid, alias in (("colab-acc", "Colab号"), ("drive-only", "Drive号"), ("unlinked", "空白号")):
        repo.create("accounts", OWNER, {"account_id": aid, "alias": alias, "enabled": True}, record_id=aid)

    repo.create(
        "credentials",
        OWNER,
        {
            "provider": "google",
            "purpose": "colab",
            "account_id": "colab-acc",
            "encrypted_access_token": encrypt_secret("tok-c"),
            "encrypted_refresh_token": encrypt_secret("ref-c"),
            "expires_at": time.time() + 3600,
        },
        record_id="cred-colab",
    )
    repo.create(
        "credentials",
        OWNER,
        {
            "provider": "google",
            "purpose": "drive",
            "account_id": "drive-only",
            "encrypted_access_token": encrypt_secret("tok-d"),
            "encrypted_refresh_token": encrypt_secret("ref-d"),
            "expires_at": time.time() + 3600,
        },
        record_id="cred-drive",
    )
    # Seed a legacy stale sample_failed error on the unlinked account to confirm it is suppressed.
    repo.store.create("settings", OWNER, {"error": "sample_failed", "attempted_at": 100.0}, record_id=ccu._snapshot_key(OWNER, "unlinked"))

    queried = []

    def fake_subscription(self):
        queried.append(self.account_id)
        return {"currentBalance": 42.5, "consumptionRateHourly": 0.0, "assignmentsCount": 0}

    monkeypatch.setattr(GoogleColabProvider, "subscription", fake_subscription)

    snaps = ccu.balance_snapshots(repo, OWNER, source="manual")
    assert queried == ["colab-acc"]
    assert set(snaps) == {"colab-acc"}
    assert snaps["colab-acc"]["balance"] == pytest.approx(42.5)

    summary = ccu.usage_summary(repo, OWNER)
    by_id = {row["account_id"]: row for row in summary["accounts"]}
    assert by_id["colab-acc"]["colab_connected"] is True
    assert by_id["drive-only"]["colab_connected"] is False
    assert by_id["unlinked"]["colab_connected"] is False
    assert by_id["unlinked"]["error"] is None
    assert set(summary["ccu"]["snapshots"]) == {"colab-acc"}
    assert summary["ccu"]["total_balance"] == pytest.approx(42.5)


def test_unknown_allocation_never_opens_session_or_seals_previous_reconciling(tmp_path, monkeypatch):
    """Unallocated 503/timeout retry must not open a CU session or prematurely seal the prior session."""
    import uuid

    from app.gpu.colab import GoogleColabProvider, _uuid_to_web_safe_base64
    from app.gpu.scheduler import Scheduler

    repo = make_repo(tmp_path, "unallocated.db")
    clock = {"now": 1000.0}
    repo.create("accounts", OWNER, {"enabled": True, "provider": "colab"}, record_id="acc-1")

    # 1) Previous real GPU session closed and still inside its 120s reconciling window.
    open_session(repo, "real-prev", "native_comfy", 900.0)
    sample(repo, 50.0, 900.0, source="alloc_before")
    sample(repo, 49.0, 990.0)
    ccu.close_instance_session(repo, OWNER, "real-prev", 990.0, "confirmed_delete")
    prev_seg = next(r for r in repo.list("instance_usage_segments", OWNER) if r["instance_id"] == "real-prev")
    assert prev_seg["state"] == "reconciling"

    # 2) Next allocation hits Colab HTTP 503 (remote_state_unknown=True).
    req_id = "22222222-2222-4222-8222-222222222222"
    nbh = _uuid_to_web_safe_base64(uuid.UUID(req_id))
    inst = repo.create(
        "instances",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "state": "creating",
            "lease_id": "lease-failed",
            "native_comfy": True,
            "runtime_spec_requested": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"},
        },
        record_id="inst-failed",
    )
    job = repo.create(
        "jobs",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "instance_id": inst["id"],
            "lease_id": "lease-failed",
            "state": "allocating",
            "snapshot": {"native_comfy": True},
            "requested_spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}},
        },
        record_id="job-failed",
    )
    lease = repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "instance_id": inst["id"],
            "owner_job_id": job["id"],
            "request_id": req_id,
            "runtime_id": "studio-failed-a100",
            "state": "creating",
            "create_attempts": 1,
            "create_started": clock["now"],
            "last_create_failed_at": clock["now"] + 1.0,
            "last_create_diagnostics": {"phase": "assign_post", "http_status": 503},
            "tunnel_nbh": nbh,
            "tunnel_assign_params": {"nbh": nbh, "variant": "GPU", "accelerator": "A100"},
            "selected_spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}},
        },
        record_id="lease-failed",
    )

    provider = GoogleColabProvider(repo, OWNER, account_id="acc-1")
    monkeypatch.setattr(provider, "_is_cli_tunnel", lambda saved=None: True)
    monkeypatch.setattr(provider, "_tunnel_request", lambda method, path, **kw: {"token": "xsrf", "nbh": nbh})
    monkeypatch.setattr(provider, "_tunnel_json", lambda value: value)
    monkeypatch.setattr(provider, "_tunnel_assignments", lambda: [])
    monkeypatch.setattr("app.gpu.colab.time.time", lambda: clock["now"])

    scheduler = Scheduler(repo, provider_factory=lambda j: provider, clock=lambda: clock["now"])
    try:
        clock["now"] = 1002.0
        recovered = scheduler._recover_unknown_create(job, lease, provider)
        assert recovered is False
        lease_after = repo.get("leases", "lease-failed", OWNER)
        assert lease_after["state"] == "cleanup_pending"
        assert not lease_after.get("handle")

        # Previous real session is STILL reconciling, and no phantom segment was opened!
        segs = {r["instance_id"]: r for r in repo.list("instance_usage_segments", OWNER)}
        assert set(segs) == {"real-prev"}
        assert segs["real-prev"]["state"] == "reconciling"

        # Delayed balance debit still attributes cleanly to real-prev.
        sample(repo, 48.7, 1003.0)
        segs = {r["instance_id"]: r for r in repo.list("instance_usage_segments", OWNER)}
        assert segs["real-prev"]["actual_cu"] == pytest.approx(1.3)

        # Advance past the 5s 503 grace window: cleanup confirms exact_nbh_unassigned_and_absent.
        repo.update("jobs", job["id"], {"state": "cleaning_up", "cleanup_final_state": "failed"}, OWNER)
        clock["now"] = 1010.0
        scheduler.tick()
        lease_done = repo.get("leases", "lease-failed", OWNER)
        assert lease_done["state"] == "deleted"
        assert lease_done["allocation_reconciliation"] == "exact_nbh_unassigned_and_absent"
        assert not lease_done.get("handle")

        # Still only the 1 real CU session exists, and daily session count is 1.
        segs = {r["instance_id"]: r for r in repo.list("instance_usage_segments", OWNER)}
        assert set(segs) == {"real-prev"}
        daily = ccu.daily_history_page(repo, OWNER)
        assert daily["total_sessions"] == 1
    finally:
        provider.close()


def test_late_discovered_runtime_opens_cu_session_before_delete_and_attributes_spend(tmp_path, monkeypatch):
    """When cleanup or watchdog discovers a late-created runtime, it must open a CU session before deletion."""
    import uuid

    from app.gpu.colab import GoogleColabProvider, _uuid_to_web_safe_base64
    from app.gpu.scheduler import Scheduler

    for mode in ("job_cleanup", "watchdog"):
        repo = make_repo(tmp_path, f"late-{mode}.db")
        clock = {"now": 2000.0}
        repo.create("accounts", OWNER, {"enabled": True, "provider": "colab"}, record_id="acc-1")
        sample(repo, 30.0, 1995.0, source="alloc_before")

        req_id = "33333333-3333-4333-8333-333333333333"
        nbh = _uuid_to_web_safe_base64(uuid.UUID(req_id))
        inst = repo.create(
            "instances",
            OWNER,
            {
                "provider": "colab",
                "account_id": "acc-1",
                "state": "releasing",
                "lease_id": "lease-late",
                "native_comfy": True,
                "runtime_spec_requested": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            },
            record_id="inst-late",
        )
        job = repo.create(
            "jobs",
            OWNER,
            {
                "provider": "colab",
                "account_id": "acc-1",
                "instance_id": inst["id"],
                "lease_id": "lease-late",
                "state": "cleaning_up" if mode == "job_cleanup" else "failed",
                "cleanup_final_state": "failed",
                "snapshot": {"native_comfy": True},
                "requested_spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
            },
            record_id="job-late",
        )
        lease = repo.create(
            "leases",
            OWNER,
            {
                "provider": "colab",
                "account_id": "acc-1",
                "instance_id": inst["id"],
                "owner_job_id": job["id"],
                "request_id": req_id,
                "runtime_id": "studio-late-l4",
                "state": "cleanup_pending",
                "create_attempts": 1,
                "create_started": clock["now"],
                "tunnel_nbh": nbh,
                "tunnel_assign_params": {"nbh": nbh, "variant": "GPU", "accelerator": "L4"},
                "selected_spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
            },
            record_id="lease-late",
        )

        remote_assignments = [{"endpoint": "gpu-l4-late", "nbh": nbh, "variant": 1, "accelerator": "L4", "machineShape": 0}]
        session_existed_before_delete = []

        provider = GoogleColabProvider(repo, OWNER, account_id="acc-1")
        monkeypatch.setattr(provider, "_is_cli_tunnel", lambda saved=None: True)
        monkeypatch.setattr(
            provider,
            "_tunnel_request",
            lambda method, path, **kw: {"endpoint": "gpu-l4-late"} if path == "/tun/m/assign" else {"token": "xsrf"},
        )
        monkeypatch.setattr(provider, "_tunnel_json", lambda value: value)
        monkeypatch.setattr(provider, "_tunnel_assignments", lambda: list(remote_assignments))
        monkeypatch.setattr("app.gpu.colab.time.time", lambda: clock["now"])

        def fake_delete(handle):
            segs_now = [r for r in repo.list("instance_usage_segments", OWNER) if r["instance_id"] == "inst-late"]
            session_existed_before_delete.append(bool(segs_now and segs_now[0]["state"] == "open"))
            remote_assignments.clear()
            return True

        monkeypatch.setattr(provider, "delete", fake_delete)

        scheduler = Scheduler(repo, provider_factory=lambda j: provider, clock=lambda: clock["now"])
        try:
            clock["now"] = 2070.0
            if mode == "job_cleanup":
                scheduler.tick()
            else:
                assert scheduler._cleanup_orphan_lease(lease) is True

            assert session_existed_before_delete == [True]
            segs = [r for r in repo.list("instance_usage_segments", OWNER) if r["instance_id"] == "inst-late"]
            assert len(segs) == 1
            assert segs[0]["state"] == "reconciling"
            assert segs[0]["session_kind"] == "native_comfy"

            # Delayed debit after remote deletion must be attributed to this late runtime.
            sample(repo, 29.85, 2090.0)
            segs = [r for r in repo.list("instance_usage_segments", OWNER) if r["instance_id"] == "inst-late"]
            assert segs[0]["actual_cu"] == pytest.approx(0.15)
        finally:
            provider.close()


def test_sessions_hide_zero_closed_filter_and_historical_unallocated_archival(tmp_path, monkeypatch):
    from app.common import current_user, get_store
    from app.main import app
    from fastapi.testclient import TestClient

    repo = make_repo(tmp_path, "filter-archive.db")
    repo.create("accounts", OWNER, {"enabled": True, "provider": "colab"}, record_id="acc-1")
    monkeypatch.setattr(ccu, "sampling_enabled", lambda: False)

    # 1) Billed closed session
    open_session(repo, "billed-1", "native_comfy", 1000.0)
    sample(repo, 20.0, 1000.0)
    sample(repo, 19.5, 1060.0)
    ccu.close_instance_session(repo, OWNER, "billed-1", 1060.0, "confirmed_delete")
    ccu.tick_ccu(repo, OWNER, now=1300.0, sampler=lambda *_: {"balance": 19.5})

    # 2) Real confirmed closed 0-CU session (has tunnel_endpoint) -> must NOT be archived, hidden only when hide_zero_closed=true
    open_session(repo, "real-zero", "single_job", 1400.0)
    repo.update("leases", "lease-real-zero", {"tunnel_endpoint": "gpu-ep-1", "allocation_confirmed": True}, OWNER)
    ccu.close_instance_session(repo, OWNER, "real-zero", 1410.0, "confirmed_delete")
    ccu.tick_ccu(repo, OWNER, now=1600.0, sampler=lambda *_: {"balance": 19.5})

    # 3) Legacy v1beta-like closed 0-CU session (no endpoint, no marker, no tunnel_nbh) -> must NOT be archived
    open_session(repo, "legacy-v1beta-zero", "single_job", 1700.0)
    ccu.close_instance_session(repo, OWNER, "legacy-v1beta-zero", 1710.0, "confirmed_delete")
    ccu.tick_ccu(repo, OWNER, now=1900.0, sampler=lambda *_: {"balance": 19.5})

    # 4) Historical phantom closed 0-CU session with explicit unallocated reconciliation marker -> MUST be archived
    open_session(repo, "phantom-unalloc", "native_comfy", 2000.0)
    ccu.close_instance_session(repo, OWNER, "phantom-unalloc", 2036.0, "confirmed_delete")
    ccu.tick_ccu(repo, OWNER, now=2200.0, sampler=lambda *_: {"balance": 19.5})
    repo.update(
        "leases",
        "lease-phantom-unalloc",
        {"allocation_reconciliation": "exact_nbh_unassigned_and_absent", "tunnel_nbh": "nbh-1"},
        OWNER,
    )

    # 5) Reconciling 0-CU session -> MUST stay visible even with hide_zero_closed=true
    open_session(repo, "reconciling-zero", "native_comfy", 2300.0)
    ccu.close_instance_session(repo, OWNER, "reconciling-zero", 2320.0, "confirmed_delete")

    archived = ccu.archive_unallocated_sessions(repo, now=2400.0)
    assert archived == 1

    segs = {r["instance_id"]: r for r in repo.list("instance_usage_segments", OWNER)}
    assert segs["phantom-unalloc"]["state"] == "discarded"
    assert segs["phantom-unalloc"]["discard_reason"] == "exact_nbh_unassigned_and_absent"
    assert segs["billed-1"]["state"] == "closed"
    assert segs["real-zero"]["state"] == "closed"
    assert segs["legacy-v1beta-zero"]["state"] == "closed"
    assert segs["reconciling-zero"]["state"] == "reconciling"

    # Daily sessions count must exclude the archived/discarded phantom session (4 valid sessions left).
    daily = ccu.daily_history_page(repo, OWNER)
    assert daily["total_sessions"] == 4

    app.dependency_overrides[current_user] = lambda: {"id": OWNER, "role": "admin"}
    app.dependency_overrides[get_store] = lambda: repo.store
    try:
        client = TestClient(app)
        # Default API behavior keeps settled 0-CU real sessions (backward-compatible) while excluding discarded.
        default_page = client.get("/api/gpu/cu/sessions").json()["data"]
        assert default_page["total"] == 4
        assert {row["instance_id"] for row in default_page["sessions"]} == {
            "billed-1",
            "real-zero",
            "legacy-v1beta-zero",
            "reconciling-zero",
        }

        # hide_zero_closed=true hides closed 0-CU sessions, keeping billed closed + reconciling sessions.
        filtered_page = client.get("/api/gpu/cu/sessions", params={"hide_zero_closed": "true"}).json()["data"]
        assert filtered_page["total"] == 2
        assert filtered_page["total_actual_cu"] == pytest.approx(0.5)
        assert {row["instance_id"] for row in filtered_page["sessions"]} == {"billed-1", "reconciling-zero"}
    finally:
        app.dependency_overrides.clear()


def test_seal_skips_telegram_bill_for_never_ready_zero_cu_session(tmp_path):
    from app import telegram_notify

    repo = make_repo(tmp_path, "tg-zero-bill.db")
    telegram_notify.save_config(
        repo.store,
        OWNER,
        {
            "enabled": True,
            "bot_token": "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ12345",
            "chat_id": "123456",
            "events": {"instance_expiry_billing": True},
        },
    )
    open_session(repo, "never-ready-zero", "native_comfy", 1000.0)
    ccu.close_instance_session(repo, OWNER, "never-ready-zero", 1015.0, "confirmed_delete")
    ccu.tick_ccu(repo, OWNER, now=1300.0, sampler=lambda *_: {"balance": 10.0})

    deliveries = telegram_notify.list_recent_deliveries(repo.store, OWNER, limit=20)
    assert not [d for d in deliveries if d["event_key"] == "instance_expiry_billing"]

    # A billed session still enqueues the Telegram billing summary upon sealing.
    open_session(repo, "billed-notify", "native_comfy", 1400.0)
    sample(repo, 10.0, 1400.0)
    sample(repo, 9.5, 1460.0)
    ccu.close_instance_session(repo, OWNER, "billed-notify", 1460.0, "confirmed_delete")
    ccu.tick_ccu(repo, OWNER, now=1700.0, sampler=lambda *_: {"balance": 9.5})
    deliveries = telegram_notify.list_recent_deliveries(repo.store, OWNER, limit=20)
    assert any(d["event_key"] == "instance_expiry_billing" for d in deliveries)


def test_v1beta_pending_operation_failed_absent_never_opens_cu_session(tmp_path):
    from app.gpu.scheduler import Scheduler

    repo = make_repo(tmp_path, "v1beta-pending.db")
    clock = {"now": 3000.0}
    repo.create("accounts", OWNER, {"enabled": True, "provider": "colab"}, record_id="acc-1")
    inst = repo.create(
        "instances",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "state": "creating",
            "lease_id": "lease-v1b",
            "runtime_spec_requested": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"},
        },
        record_id="inst-v1b",
    )
    job = repo.create(
        "jobs",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "instance_id": inst["id"],
            "lease_id": "lease-v1b",
            "state": "preparing",
            "requested_spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}},
        },
        record_id="job-v1b",
    )
    lease = repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "instance_id": inst["id"],
            "owner_job_id": job["id"],
            "request_id": "44444444-4444-4444-8444-444444444444",
            "runtime_id": "studio-v1b",
            "state": "active",
            "operation_name": "operations/op-1",
            "operation_done": False,
            "handle": {
                "runtime_name": "runtimes/studio-v1b",
                "operation_name": "operations/op-1",
                "ready": False,
                "runtime_id": "studio-v1b",
                "request_id": "44444444-4444-4444-8444-444444444444",
                "owner_id": OWNER,
            },
        },
        record_id="lease-v1b",
    )
    # Pending v1beta Operation must not open a CU session yet.
    ccu.open_instance_session(repo, job, lease, clock["now"])
    assert repo.list("instance_usage_segments", OWNER) == []

    class FakeV1BetaProvider:
        def inspect(self, handle):
            return {
                "ready": False,
                "deleted": True,
                "allocation_failed": True,
                "allocation_error_code": 8,
                "allocation_failure_reason": "NO_RUNTIMES",
            }

        def delete(self, handle):
            return True

    scheduler = Scheduler(repo, provider_factory=lambda j: FakeV1BetaProvider(), clock=lambda: clock["now"])
    scheduler._prepare(job)
    updated_lease = repo.get("leases", "lease-v1b", OWNER)
    assert updated_lease["allocation_reconciliation"] == "explicit_provider_refusal"
    ccu.close_instance_session(repo, OWNER, inst["id"], clock["now"] + 5.0, "confirmed_delete")
    assert repo.list("instance_usage_segments", OWNER) == []


def test_cu_breakdown_account_gpu_and_session_drilldown_filters(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app.common import current_user, get_store
    from app.config import settings
    from app.gpu.repository import GpuCcuLedgerRow, GpuInstanceUsageSegmentRow
    from app.main import app
    from fastapi.testclient import TestClient

    repo = make_repo(tmp_path)
    monkeypatch.setattr(settings, "studio_timezone", "Asia/Shanghai")
    tz = ZoneInfo(settings.studio_timezone)

    repo.create("accounts", OWNER, {"account_id": "acc-a", "alias": "主号A", "enabled": True}, record_id="acc-a")
    repo.create(
        "accounts",
        OWNER,
        {"account_id": "acc-b", "alias": "旧号B", "enabled": False, "archived": True},
        record_id="acc-b",
    )

    def ts(day_str: str, hour: int, minute: int = 0) -> float:
        y, m, d = [int(part) for part in day_str.split("-")]
        return datetime(y, m, d, hour, minute, tzinfo=tz).timestamp()

    with repo.store.db_lock(), repo.store.Session.begin() as session:
        # Day 1 (2026-11-10): acc-a runs L4 across 10:30-11:30 (60m, 3.0 CU -> 1.5 in 10:00, 1.5 in 11:00)
        # and acc-b runs T4 at 14:00-14:30 (30m, 1.0 CU). Also 0.5 CU unattributed ledger spend on acc-a at 16:15.
        session.add_all(
            [
                GpuCcuLedgerRow(
                    id="led-1",
                    owner_id=OWNER,
                    account_id="acc-a",
                    local_date="2026-11-10",
                    state="spend",
                    data={"sampled_at": ts("2026-11-10", 10, 45), "delta_spent": 1.5},
                ),
                GpuCcuLedgerRow(
                    id="led-2",
                    owner_id=OWNER,
                    account_id="acc-a",
                    local_date="2026-11-10",
                    state="spend",
                    data={"sampled_at": ts("2026-11-10", 11, 20), "delta_spent": 1.5},
                ),
                GpuCcuLedgerRow(
                    id="led-3",
                    owner_id=OWNER,
                    account_id="acc-a",
                    local_date="2026-11-10",
                    state="spend",
                    data={"sampled_at": ts("2026-11-10", 16, 15), "delta_spent": 0.5},
                ),
                GpuCcuLedgerRow(
                    id="led-4",
                    owner_id=OWNER,
                    account_id="acc-b",
                    local_date="2026-11-10",
                    state="spend",
                    data={"sampled_at": ts("2026-11-10", 14, 25), "delta_spent": 1.0},
                ),
                GpuCcuLedgerRow(
                    id="led-5",
                    owner_id=OWNER,
                    account_id="acc-b",
                    local_date="2026-11-11",
                    state="spend",
                    data={"sampled_at": ts("2026-11-11", 9, 10), "delta_spent": 2.0},
                ),
                GpuInstanceUsageSegmentRow(
                    id="seg-l4",
                    owner_id=OWNER,
                    instance_id="inst-l4",
                    account_id="acc-a",
                    state="closed",
                    data={
                        "session_kind": "native_comfy",
                        "local_date": "2026-11-10",
                        "started_at": ts("2026-11-10", 10, 30),
                        "ended_at": ts("2026-11-10", 11, 30),
                        "duration_minutes": 60.0,
                        "gpu_label": "L4",
                        "actual_cu": 3.0,
                        "unit_rate": 0.05,
                        "jobs": [],
                        "idle_cu": 0.0,
                    },
                ),
                GpuInstanceUsageSegmentRow(
                    id="seg-t4-1",
                    owner_id=OWNER,
                    instance_id="inst-t4-1",
                    account_id="acc-b",
                    state="closed",
                    data={
                        "session_kind": "single_job",
                        "local_date": "2026-11-10",
                        "started_at": ts("2026-11-10", 14, 0),
                        "ended_at": ts("2026-11-10", 14, 30),
                        "duration_minutes": 30.0,
                        "gpu_label": "T4",
                        "actual_cu": 1.0,
                        "unit_rate": 0.03,
                        "jobs": [],
                        "idle_cu": 0.0,
                    },
                ),
                GpuInstanceUsageSegmentRow(
                    id="seg-t4-2",
                    owner_id=OWNER,
                    instance_id="inst-t4-2",
                    account_id="acc-b",
                    state="closed",
                    data={
                        "session_kind": "smart_reuse",
                        "local_date": "2026-11-11",
                        "started_at": ts("2026-11-11", 8, 30),
                        "ended_at": ts("2026-11-11", 9, 15),
                        "duration_minutes": 45.0,
                        "gpu_label": "T4",
                        "actual_cu": 2.0,
                        "unit_rate": 0.03,
                        "jobs": [],
                        "idle_cu": 0.0,
                    },
                ),
            ]
        )

    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": OWNER})
    monkeypatch.setitem(app.dependency_overrides, get_store, lambda: repo.store)
    client = TestClient(app)

    # Multi-day by account (ledger-first)
    acct_multi = client.get(
        "/api/gpu/cu/breakdown",
        params={"group_by": "account", "start_date": "2026-11-10", "end_date": "2026-11-11"},
    ).json()["data"]
    assert acct_multi["granularity"] == "day"
    assert acct_multi["buckets"] == ["2026-11-10", "2026-11-11"]
    assert acct_multi["total_actual_cu"] == pytest.approx(6.5)
    assert acct_multi["total_sessions"] == 3
    assert [s["key"] for s in acct_multi["series"]] == ["acc-a", "acc-b"]
    assert acct_multi["series"][0]["label"] == "主号A"
    assert acct_multi["series"][0]["values"] == [pytest.approx(3.5), pytest.approx(0.0)]
    assert acct_multi["series"][1]["label"] == "旧号B"
    assert acct_multi["series"][1]["archived"] is True
    assert acct_multi["series"][1]["values"] == [pytest.approx(1.0), pytest.approx(2.0)]

    # Single-day by account -> 24 hourly buckets
    acct_day = client.get(
        "/api/gpu/cu/breakdown",
        params={"group_by": "account", "start_date": "2026-11-10", "end_date": "2026-11-10"},
    ).json()["data"]
    assert acct_day["granularity"] == "hour"
    assert len(acct_day["buckets"]) == 24
    assert acct_day["buckets"][0] == "00:00" and acct_day["buckets"][23] == "23:00"
    acc_a_hourly = acct_day["series"][0]["values"]
    assert acc_a_hourly[10] == pytest.approx(1.5)
    assert acc_a_hourly[11] == pytest.approx(1.5)
    assert acc_a_hourly[16] == pytest.approx(0.5)

    # Single-day by GPU -> prorates cross-hour L4 session (10:30-11:30 -> 1.5 / 1.5) and reports unattributed_cu
    gpu_day = client.get(
        "/api/gpu/cu/breakdown",
        params={"group_by": "gpu", "start_date": "2026-11-10", "end_date": "2026-11-10"},
    ).json()["data"]
    assert gpu_day["granularity"] == "hour"
    assert gpu_day["total_actual_cu"] == pytest.approx(4.0)
    assert gpu_day["ledger_total_cu"] == pytest.approx(4.5)
    assert gpu_day["unattributed_cu"] == pytest.approx(0.5)
    assert [s["key"] for s in gpu_day["series"]] == ["L4", "T4"]
    assert gpu_day["series"][0]["values"][10] == pytest.approx(1.5)
    assert gpu_day["series"][0]["values"][11] == pytest.approx(1.5)
    assert gpu_day["series"][1]["values"][14] == pytest.approx(1.0)

    # Drill-down filters on /api/gpu/cu/sessions
    by_acct = client.get(
        "/api/gpu/cu/sessions",
        params={"start_date": "2026-11-10", "end_date": "2026-11-11", "account_id": "acc-b"},
    ).json()["data"]
    assert by_acct["total"] == 2
    assert {s["instance_id"] for s in by_acct["sessions"]} == {"inst-t4-1", "inst-t4-2"}

    by_gpu = client.get(
        "/api/gpu/cu/sessions",
        params={"start_date": "2026-11-10", "end_date": "2026-11-11", "gpu_label": "L4"},
    ).json()["data"]
    assert by_gpu["total"] == 1
    assert by_gpu["sessions"][0]["instance_id"] == "inst-l4"

    # Invalid date range returns 422
    assert client.get(
        "/api/gpu/cu/breakdown",
        params={"start_date": "2026-11-12", "end_date": "2026-11-10"},
    ).status_code == 422


def test_cu_daily_counts_generated_images_across_jobs_assets_and_native_api(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app.common import current_user, get_store
    from app.config import settings
    from app.db import AssetRow, NativeApiPromptRow
    from app.gpu.repository import GpuCcuLedgerRow, GpuJobRow
    from app.main import app
    from fastapi.testclient import TestClient

    repo = make_repo(tmp_path)
    monkeypatch.setattr(settings, "studio_timezone", "Asia/Shanghai")
    tz = ZoneInfo(settings.studio_timezone)

    def dt_at(day_str: str, hour: int) -> datetime:
        y, m, d = [int(p) for p in day_str.split("-")]
        return datetime(y, m, d, hour, 0, tzinfo=tz)

    with repo.store.db_lock(), repo.store.Session.begin() as session:
        # Day 1 (2026-11-15): 1 completed colab job with 2 PNG outputs (asset-1 kept in assets, asset-2 deleted from assets)
        # + 1 JSON diagnostic report (ignored) + 1 mock image (ignored) + 1 uploaded reference image without source_job_id (ignored)
        # + 2 native API output files (counted) + 1 native API prompt row with prompt_id (ignored).
        session.add_all(
            [
                GpuCcuLedgerRow(
                    id="led-img-1",
                    owner_id=OWNER,
                    account_id="acc-1",
                    local_date="2026-11-15",
                    state="spend",
                    data={"sampled_at": dt_at("2026-11-15", 10).timestamp(), "delta_spent": 2.0},
                ),
                GpuJobRow(
                    id="job-real",
                    owner_id=OWNER,
                    idempotency_key="idem-real",
                    body_hash="h-real",
                    state="completed",
                    created_at=dt_at("2026-11-15", 10),
                    data={
                        "provider": "colab",
                        "finished_epoch": dt_at("2026-11-15", 10).timestamp(),
                        "persisted_outputs": [
                            {"id": "asset-1", "mime": "image/png"},
                            {"id": "asset-2", "mime": "image/png"},
                            {"id": "diag-1", "mime": "application/json"},
                        ],
                    },
                ),
                GpuJobRow(
                    id="job-mock",
                    owner_id=OWNER,
                    idempotency_key="idem-mock",
                    body_hash="h-mock",
                    state="completed",
                    created_at=dt_at("2026-11-15", 11),
                    data={
                        "provider": "mock",
                        "finished_epoch": dt_at("2026-11-15", 11).timestamp(),
                        "persisted_outputs": [{"id": "asset-mock", "mime": "image/png"}],
                    },
                ),
                # asset-1 exists in assets too -> must be deduped against job-real
                AssetRow(
                    id="asset-1",
                    owner_id=OWNER,
                    created_at=dt_at("2026-11-15", 10),
                    data={"mime": "image/png", "mock": False, "source_job_id": "job-real"},
                ),
                # user-uploaded reference image -> no source_job_id -> must not be counted
                AssetRow(
                    id="asset-ref",
                    owner_id=OWNER,
                    created_at=dt_at("2026-11-15", 12),
                    data={"mime": "image/jpeg", "mock": False},
                ),
                # Day 2 (2026-11-16): asset whose job was cleared from history -> still counted from assets
                AssetRow(
                    id="asset-orphan",
                    owner_id=OWNER,
                    created_at=dt_at("2026-11-16", 9),
                    data={"mime": "image/webp", "mock": False, "source_job_id": "cleared-job"},
                ),
                # Native ComfyUI API: 1 prompt submission (ignored) + 2 generated output files (counted)
                NativeApiPromptRow(
                    id="napi-prompt-1",
                    owner_id=OWNER,
                    created_at=dt_at("2026-11-15", 14),
                    data={"prompt_id": "p-1", "lease_id": "l-1"},
                ),
                NativeApiPromptRow(
                    id="napi-file-1",
                    owner_id=OWNER,
                    created_at=dt_at("2026-11-15", 14),
                    data={"lease_id": "l-1"},
                ),
                NativeApiPromptRow(
                    id="napi-file-2",
                    owner_id=OWNER,
                    created_at=dt_at("2026-11-15", 15),
                    data={"lease_id": "l-1"},
                ),
            ]
        )

    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": OWNER})
    monkeypatch.setitem(app.dependency_overrides, get_store, lambda: repo.store)
    client = TestClient(app)

    res = client.get(
        "/api/gpu/cu/daily",
        params={"start_date": "2026-11-15", "end_date": "2026-11-16"},
    ).json()["data"]
    assert res["total_images"] == 5
    by_date = {row["date"]: row for row in res["days"]}
    assert by_date["2026-11-15"]["images"] == 4  # asset-1 + asset-2 + napi-file-1 + napi-file-2
    assert by_date["2026-11-15"]["actual_cu"] == pytest.approx(2.0)
    assert by_date["2026-11-16"]["images"] == 1  # asset-orphan even with 0 CU
    assert by_date["2026-11-16"]["actual_cu"] == pytest.approx(0.0)


def test_cu_daily_merges_drive_snapshot_and_url_path_gateway_images_without_double_counting(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app import native_api
    from app.common import current_user, get_store
    from app.config import settings
    from app.db import NativeApiPromptRow, SettingRow
    from app.gpu.native_outputs import drive_daily_images_setting_key
    from app.gpu.repository import GpuJobRow
    from app.main import app
    from fastapi.testclient import TestClient

    repo = make_repo(tmp_path)
    monkeypatch.setattr(settings, "studio_timezone", "Asia/Shanghai")
    tz = ZoneInfo(settings.studio_timezone)

    # Verify view query parser & idempotent recording for url_path/local_open SillyTavern requests.
    assert native_api.extract_view_output_image("filename=st_0001.png&subfolder=anima&type=output&rand=0.42") == (
        "st_0001.png",
        "anima",
        "output",
    )
    assert native_api.extract_view_output_image("filename=preview.png&subfolder=&type=temp") is None
    assert native_api.extract_view_output_image("filename=meta.json&subfolder=&type=output") is None

    lease = {"id": "lease-url-path"}
    assert native_api.record_native_output_files(
        repo.store, OWNER, lease, [("st_0001.png", "anima", "output"), ("st_0001.png", "anima", "output")]
    ) == 1
    assert native_api.record_native_output_files(
        repo.store, OWNER, lease, [("st_0001.png", "anima", "output")]
    ) == 0

    def dt_at(day_str: str, hour: int) -> datetime:
        y, m, d = [int(p) for p in day_str.split("-")]
        return datetime(y, m, d, hour, 0, tzinfo=tz)

    with repo.store.db_lock(), repo.store.Session.begin() as session:
        # 2026-11-29: 1 managed job output + Drive snapshot has 82 native images (no gateway rows) -> 83
        # 2026-11-28: 0 managed + legacy gateway has 2 rows + Drive snapshot has 94 -> max(94, 2) = 94 (no double count!)
        # 2026-11-30: 0 managed + gateway_new has 5 rows + Drive snapshot has 3 (e.g. 2 deleted in Drive) -> max(3, 5) = 5
        session.add_all(
            [
                GpuJobRow(
                    id="job-managed-29",
                    owner_id=OWNER,
                    idempotency_key="idem-m29",
                    body_hash="h-m29",
                    state="completed",
                    created_at=dt_at("2026-11-29", 10),
                    data={
                        "provider": "colab",
                        "finished_epoch": dt_at("2026-11-29", 10).timestamp(),
                        "persisted_outputs": [{"id": "asset-m29", "mime": "image/png"}],
                    },
                ),
                NativeApiPromptRow(
                    id="legacy-28-1",
                    owner_id=OWNER,
                    created_at=dt_at("2026-11-28", 12),
                    data={"lease_id": "l-28"},
                ),
                NativeApiPromptRow(
                    id="legacy-28-2",
                    owner_id=OWNER,
                    created_at=dt_at("2026-11-28", 13),
                    data={"lease_id": "l-28"},
                ),
                *[
                    NativeApiPromptRow(
                        id=f"new-30-{idx}",
                        owner_id=OWNER,
                        created_at=dt_at("2026-11-30", 10 + idx),
                        data={
                            "kind": "native_output_image",
                            "lease_id": "l-30",
                            "filename": f"img_{idx}.png",
                            "subfolder": "",
                        },
                    )
                    for idx in range(5)
                ],
                SettingRow(
                    id=drive_daily_images_setting_key(OWNER),
                    owner_id=OWNER,
                    data={
                        "kind": "native_drive_daily_images",
                        "updated_at": dt_at("2026-11-30", 20).timestamp(),
                        "by_day": {
                            "2026-11-28": 94,
                            "2026-11-29": 82,
                            "2026-11-30": 3,
                        },
                    },
                ),
            ]
        )

    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": OWNER})
    monkeypatch.setitem(app.dependency_overrides, get_store, lambda: repo.store)
    client = TestClient(app)

    res = client.get(
        "/api/gpu/cu/daily",
        params={"start_date": "2026-11-28", "end_date": "2026-11-30"},
    ).json()["data"]
    by_date = {row["date"]: row for row in res["days"]}
    assert by_date["2026-11-28"]["images"] == 94
    assert by_date["2026-11-29"]["images"] == 83
    assert by_date["2026-11-30"]["images"] == 5
    assert res["total_images"] == 182


def test_native_daily_images_unions_disjoint_drive_and_gateway_sources(tmp_path, monkeypatch):
    """2 Drive-only images + 1 Gateway-only image on the same day must count as 3, while overlaps dedupe."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app.config import settings
    from app.db import NativeApiPromptRow
    from app.gpu.ccu import _collect_daily_image_counts
    from app.gpu.native_outputs import _persist_drive_daily_images

    repo = make_repo(tmp_path)
    monkeypatch.setattr(settings, "studio_timezone", "Asia/Shanghai")
    tz = ZoneInfo(settings.studio_timezone)

    def dt_at(day_str: str, hour: int) -> datetime:
        y, m, d = [int(p) for p in day_str.split("-")]
        return datetime(y, m, d, hour, 0, tzinfo=tz)

    # Persist Drive snapshot with 2 Drive-only images + 1 shared image on 2026-12-01
    _persist_drive_daily_images(
        repo.store,
        OWNER,
        [
            {
                "filename": "drive_only_1.png",
                "subfolder": "anima",
                "path": "anima/drive_only_1.png",
                "mime": "image/png",
                "created_at": dt_at("2026-12-01", 9).isoformat(),
            },
            {
                "filename": "drive_only_2.png",
                "subfolder": "",
                "path": "drive_only_2.png",
                "mime": "image/png",
                "created_at": dt_at("2026-12-01", 10).isoformat(),
            },
            {
                "filename": "shared_img.png",
                "subfolder": "anima",
                "path": "anima/shared_img.png",
                "mime": "image/png",
                "created_at": dt_at("2026-12-01", 11).isoformat(),
            },
        ],
        scanned_at=dt_at("2026-12-01", 12).timestamp(),
    )

    with repo.store.db_lock(), repo.store.Session.begin() as session:
        session.add_all(
            [
                # Same image seen by gateway -> deduped against Drive
                NativeApiPromptRow(
                    id="gw-shared",
                    owner_id=OWNER,
                    created_at=dt_at("2026-12-01", 11),
                    data={
                        "kind": "native_output_image",
                        "lease_id": "lease-1",
                        "filename": "shared_img.png",
                        "subfolder": "anima",
                    },
                ),
                # Gateway-only image not yet in Drive -> must be counted!
                NativeApiPromptRow(
                    id="gw-only",
                    owner_id=OWNER,
                    created_at=dt_at("2026-12-01", 13),
                    data={
                        "kind": "native_output_image",
                        "lease_id": "lease-1",
                        "filename": "gateway_only.png",
                        "subfolder": "",
                    },
                ),
            ]
        )

    with repo.store.db_lock(), repo.store.Session() as session:
        counts = _collect_daily_image_counts(session, OWNER, start_date="2026-12-01", end_date="2026-12-01")

    # 2 Drive-only + 1 shared + 1 Gateway-only = 4 (old max(3, 2) would have returned 3!)
    assert counts["2026-12-01"] == 4


def test_native_daily_images_deduplicate_across_date_filters(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from app.config import settings
    from app.db import NativeApiPromptRow
    from app.gpu.native_outputs import _persist_drive_daily_images

    repo = make_repo(tmp_path)
    monkeypatch.setattr(settings, "studio_timezone", "UTC")
    _persist_drive_daily_images(repo.store, OWNER, [
        {"filename": "shared.png", "subfolder": "run", "mime": "image/png",
         "created_at": "2026-12-01T23:59:00Z"},
    ], scanned_at=0)
    with repo.store.Session.begin() as session:
        session.add_all([
            NativeApiPromptRow(
                id=filename, owner_id=OWNER, created_at=datetime(2026, 12, 2, 0, 1, tzinfo=timezone.utc),
                data={"kind": "native_output_image", "filename": filename, "subfolder": "run"},
            )
            for filename in ("shared.png", "local.png")
        ])
    with repo.store.Session() as session:
        assert ccu._collect_daily_image_counts(session, OWNER) == {"2026-12-01": 1, "2026-12-02": 1}
        assert ccu._collect_daily_image_counts(session, OWNER, start_date="2026-12-02") == {"2026-12-02": 1}


def test_native_output_access_records_do_not_count_videos_or_previews(tmp_path):
    from app import native_api

    repo = make_repo(tmp_path)
    lease = {"id": "native-session"}
    key = repo.store.create(native_api.KEYS, OWNER, {"name": "test"})
    files = [
        {"filename": "preview.png", "type": "temp"},
        {"filename": "clip.mp4", "type": "output"},
        {"filename": "still.png", "type": "output"},
    ]
    # Existing access rows can be reclassified when the corresponding output is observed again.
    legacy_id = native_api.view_id(key, lease, ["clip.mp4", "", "output"])
    repo.store.create(native_api.PROMPTS, OWNER, {"lease_id": lease["id"]}, project_id=key["id"], record_id=legacy_id)
    native_api.register_outputs(repo.store, key, lease, {"outputs": {"1": {"images": files}}})
    with repo.store.Session() as session:
        assert sum(ccu._collect_daily_image_counts(session, OWNER).values()) == 1
    assert repo.store.get(native_api.PROMPTS, legacy_id, OWNER)["kind"] == "native_output_access"


def test_balance_drop_anomaly_plan_b_backfill_and_daily_guard_protection(tmp_path, monkeypatch):
    """Sudden CU expiry during a steady 5-min billing cadence is isolated as adjustment with Plan B backfill."""
    from app.gpu.cu_guard import CuGuardService
    from app.gpu.rates import dynamic_rate_map

    repo = make_repo(tmp_path)
    repo.create("accounts", OWNER, {"enabled": True}, record_id="acc-1")
    t0 = 1_800_000_000.0
    guard = CuGuardService(repo, lambda: t0 + 700)
    guard.save(OWNER, {"daily_limit_cu": 20.0, "min_balance_cu": None})

    open_session(repo, "inst-a100", "native_comfy", t0, accelerator="A100")

    # Baseline + 4 flat 60s ticks + normal 5-min stepped drop (~0.80 CU at 9.59 CU/h)
    sample(repo, 1650.97, t0, rate_hourly=9.59, assignments=1)
    for step in (60, 120, 180, 240):
        sample(repo, 1650.97, t0 + step, rate_hourly=9.59, assignments=1)
    sample(repo, 1650.17, t0 + 300, rate_hourly=9.59, assignments=1)

    # Next 4 flat 60s ticks, then sudden expiry drop: 1650.17 -> 1580.72 (raw_drop = 69.45 CU in 5 min)
    for step in (360, 420, 480, 540):
        sample(repo, 1650.17, t0 + step, rate_hourly=9.59, assignments=1)
    sample(repo, 1580.72, t0 + 600, rate_hourly=9.59, assignments=1)

    # Check ledger recorded normal spend (~0.80) + adjustment (~0.799 backfill, ~68.65 anomalous_drop)
    ledger_rows = sorted(repo.list("ccu_ledger", OWNER), key=lambda r: r["sampled_at"])
    states = [r["state"] for r in ledger_rows]
    assert states == ["baseline", "spend", "adjustment"]
    adj = ledger_rows[-1]
    expected_backfill = round(9.59 * (300.0 / 3600.0), 6)
    assert adj["delta_spent"] == pytest.approx(expected_backfill, abs=1e-4)
    assert adj["raw_delta"] == pytest.approx(69.45, abs=1e-4)
    assert adj["anomalous_drop"] == pytest.approx(69.45 - expected_backfill, abs=1e-4)

    # Session actual_cu reflects real spend (~1.60 CU), NOT 70.25 CU, and is flagged as anomaly + tracks live_rate_avg
    seg = repo.list("instance_usage_segments", OWNER)[0]
    assert seg["actual_cu"] == pytest.approx(0.80 + expected_backfill, abs=1e-4)
    assert seg["has_balance_anomaly"] is True
    assert seg["anomaly_drop_cu"] == pytest.approx(69.45 - expected_backfill, abs=1e-4)
    assert seg["anomaly_backfill_cu"] == pytest.approx(expected_backfill, abs=1e-4)
    assert seg["live_rate_samples"] == 11
    assert seg["live_rate_hourly_avg"] == pytest.approx(9.59, abs=1e-4)

    # Daily CU guard & daily_spend see ~1.60 CU instead of 70.25 CU -> soft daily limit (20 CU) NOT falsely tripped!
    state = guard.state(OWNER)
    assert state["today_actual_cu"] == pytest.approx(0.80 + expected_backfill, abs=1e-4)
    assert state["soft_tripped"] is False

    # Close & seal after >= 20 min -> session must be excluded from dynamic_rate_map because has_balance_anomaly=True
    ccu.close_instance_session(repo, OWNER, "inst-a100", t0 + 1200, "confirmed_delete")
    sample(repo, 1580.72, t0 + 1400, rate_hourly=0.0, assignments=0)
    rates = dynamic_rate_map(repo, OWNER, now=t0 + 1500, force_refresh=True)
    assert "A100:SHAPE_STANDARD" not in rates


def test_balance_drop_edge_cases_idle_expiry_outage_and_external_assignment(tmp_path):
    """Covers idle expiry, idle-to-active instant expiry, 2h active outage (no false positive), and external runtime."""
    from app.gpu.rates import dynamic_rate_map

    repo = make_repo(tmp_path)
    repo.create("accounts", OWNER, {"enabled": True}, record_id="acc-idle")
    repo.create("accounts", OWNER, {"enabled": True}, record_id="acc-outage")
    repo.create("accounts", OWNER, {"enabled": True}, record_id="acc-ext")
    t0 = 1_800_000_000.0

    # 1. Completely idle account suffers 68.65 CU expiry -> adjustment with delta_spent=0.0
    sample(repo, 500.0, t0, account="acc-idle", rate_hourly=0.0, assignments=0)
    sample(repo, 431.35, t0 + 300, account="acc-idle", rate_hourly=0.0, assignments=0)
    idle_rows = sorted(
        [r for r in repo.list("ccu_ledger", OWNER) if r["account_id"] == "acc-idle"],
        key=lambda r: r["sampled_at"],
    )
    assert idle_rows[-1]["state"] == "adjustment"
    assert idle_rows[-1]["delta_spent"] == 0.0
    assert idle_rows[-1]["anomalous_drop"] == pytest.approx(68.65)

    # 2. Account idle for 3 hours, then opens an instance 30s before expiry -> must NOT backfill 3 hours!
    sample(repo, 431.35, t0 + 10800, account="acc-idle", rate_hourly=0.0, assignments=0)
    open_session(repo, "inst-fresh", "native_comfy", t0 + 10830, account="acc-idle", accelerator="A100")
    sample(repo, 381.35, t0 + 10860, account="acc-idle", rate_hourly=9.6, assignments=1)
    fresh_seg = next(r for r in repo.list("instance_usage_segments", OWNER) if r["instance_id"] == "inst-fresh")
    assert fresh_seg["has_balance_anomaly"] is True
    # Only 30s overlap at 9.6 CU/h = 0.08 CU backfilled
    assert fresh_seg["actual_cu"] == pytest.approx(9.6 * (30.0 / 3600.0), abs=1e-4)

    # 3. Legitimate 2-hour sampling outage while H100 runs (29.0 CU burned at 14.5 CU/h) -> normal spend, NOT anomaly!
    open_session(repo, "inst-h100", "native_comfy", t0, account="acc-outage", accelerator="H100")
    sample(repo, 200.0, t0, account="acc-outage", rate_hourly=14.5, assignments=1)
    sample(repo, 171.0, t0 + 7200, account="acc-outage", rate_hourly=14.5, assignments=1)
    outage_rows = sorted(
        [r for r in repo.list("ccu_ledger", OWNER) if r["account_id"] == "acc-outage"],
        key=lambda r: r["sampled_at"],
    )
    assert outage_rows[-1]["state"] == "spend"
    assert outage_rows[-1]["delta_spent"] == pytest.approx(29.0)
    h100_seg = next(r for r in repo.list("instance_usage_segments", OWNER) if r["instance_id"] == "inst-h100")
    assert not h100_seg.get("has_balance_anomaly")
    assert h100_seg["actual_cu"] == pytest.approx(29.0)

    # 4. Single Studio instance + external Colab runtime (assignments=2) -> flagged had_external_assignment, excluded from dynamic rates
    open_session(repo, "inst-ext", "native_comfy", t0, account="acc-ext", accelerator="G4")
    sample(repo, 100.0, t0, account="acc-ext", rate_hourly=17.6, assignments=2)
    sample(repo, 91.2, t0 + 1800, account="acc-ext", rate_hourly=17.6, assignments=2)
    ccu.close_instance_session(repo, OWNER, "inst-ext", t0 + 1800, "confirmed_delete")
    sample(repo, 91.2, t0 + 2000, account="acc-ext", rate_hourly=0.0, assignments=0)
    ext_seg = next(r for r in repo.list("instance_usage_segments", OWNER) if r["instance_id"] == "inst-ext")
    assert ext_seg["had_external_assignment"] is True
    rates = dynamic_rate_map(repo, OWNER, now=t0 + 2100, force_refresh=True)
    assert "G4:SHAPE_STANDARD" not in rates


def test_sample_account_balance_retries_transient_network_errors(tmp_path, monkeypatch):
    """Transient network/5xx errors in balance sampling retry briefly before failing."""
    from app.gpu.colab import ColabError, GoogleColabProvider

    repo = make_repo(tmp_path, "sample_retry.db")
    sleeps: list[float] = []
    calls = {"count": 0}
    monkeypatch.setattr(ccu, "_SAMPLE_RETRY_DELAYS", (0.2, 0.4))
    monkeypatch.setattr(ccu.time, "sleep", lambda s: sleeps.append(float(s)))

    def flaky_subscription(self):
        calls["count"] += 1
        if calls["count"] < 3:
            raise ColabError(
                "connect timeout",
                error_code="colab_network_error",
                category="network",
                phase="subscription",
                timeout_kind="connect",
                elapsed_seconds=8.0,
            )
        return {"paidComputeUnitsBalance": 88.5, "consumptionRateHourly": 0.0, "assignmentsCount": 0}

    monkeypatch.setattr(GoogleColabProvider, "subscription", flaky_subscription)
    result = ccu.sample_account_balance(repo, OWNER, "acc-flaky")
    assert result is not None
    assert result["status"] == "ok"
    assert result["balance"] == pytest.approx(88.5)
    assert calls["count"] == 3
    assert sleeps == [0.2, 0.4]


def test_sample_account_balance_does_not_retry_auth_or_rate_limit(tmp_path, monkeypatch):
    """Auth invalidation and HTTP 429 rate limits must fail fast without retrying."""
    from app.gpu.colab import ColabError, GoogleColabProvider

    repo = make_repo(tmp_path, "sample_no_retry.db")
    sleeps: list[float] = []
    monkeypatch.setattr(ccu, "_SAMPLE_RETRY_DELAYS", (0.2, 0.4))
    monkeypatch.setattr(ccu.time, "sleep", lambda s: sleeps.append(float(s)))

    auth_calls = {"count": 0}

    def auth_revoked_subscription(self):
        auth_calls["count"] += 1
        raise ColabError(
            "revoked",
            error_code="colab_auth_revoked",
            category="auth",
            phase="auth",
            http_status=401,
        )

    monkeypatch.setattr(GoogleColabProvider, "subscription", auth_revoked_subscription)
    auth_res = ccu.sample_account_balance(repo, OWNER, "acc-auth")
    assert auth_res is not None
    assert auth_res["status"] == "auth_invalid"
    assert auth_calls["count"] == 1
    assert sleeps == []

    rl_calls = {"count": 0}

    def rate_limited_subscription(self):
        rl_calls["count"] += 1
        raise ColabError(
            "rate limited",
            error_code="colab_rate_limited",
            category="rate_limit",
            phase="subscription",
            http_status=429,
        )

    monkeypatch.setattr(GoogleColabProvider, "subscription", rate_limited_subscription)
    rl_res = ccu.sample_account_balance(repo, OWNER, "acc-429")
    assert rl_res is not None
    assert rl_res["status"] == "transient_error"
    assert rl_res["error_code"] == "colab_rate_limited"
    assert rl_calls["count"] == 1
    assert sleeps == []


def _telegram_texts(repo) -> list[str]:
    from app.db import TelegramNotificationRow

    with repo.store.Session() as session:
        rows = session.query(TelegramNotificationRow).all()
        return [str((row.data or {}).get("text") or "") for row in rows]


def _enable_p0_telegram(repo):
    from app import telegram_notify

    telegram_notify.save_config(
        repo.store,
        OWNER,
        {
            "enabled": True,
            "bot_token": "123456789:ABCDEFghijkLMNOPqrstUVWXYZ123456789",
            "chat_id": "987654321",
        },
    )


def test_tick_ccu_detects_parallel_external_runtime_and_alerts_p0(tmp_path):
    from app import telegram_notify

    repo = make_repo(tmp_path, "parallel_external.db")
    _enable_p0_telegram(repo)
    repo.create(
        "accounts",
        OWNER,
        {"account_id": "acc-1", "alias": "主力号", "enabled": True, "provider": "colab"},
        record_id="acc-1",
    )
    repo.create(
        "jobs",
        OWNER,
        {"id": "job-1", "account_id": "acc-1", "provider": "colab", "state": "running", "lease_id": "lease-1"},
        record_id="job-1",
    )
    repo.create(
        "leases",
        OWNER,
        {
            "id": "lease-1",
            "account_id": "acc-1",
            "provider": "colab",
            "state": "active",
            "owner_job_id": "job-1",
            "instance_id": "inst-1",
            "tunnel_endpoint": "m-s-managed111",
            "tunnel_nbh": "nbh-managed111",
            "handle": {"runtime_name": "runtimes/rt-1", "ready": True},
        },
        record_id="lease-1",
    )

    sampler = lambda *args, **kwargs: {"balance": 80.0, "rate": 6.5, "assignments": 2, "at": 100.0}  # noqa: E731
    inspector = lambda *args, **kwargs: [  # noqa: E731
        {
            "endpoint": "m-s-managed111",
            "runtime_name": "runtimes/m-s-managed111",
            "nbh": "nbh-managed111",
            "runtime_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            "source": "colab_tunnel",
        },
        {
            "endpoint": "m-s-external999",
            "runtime_name": "runtimes/m-s-external999",
            "nbh": "nbh-ext999",
            "runtime_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "source": "colab_tunnel",
        },
    ]

    first = ccu.tick_ccu(repo, OWNER, sampler=sampler, runtime_inspector=inspector, now=1000.0)
    assert len(first["anomalies"]) == 1
    item = first["anomalies"][0]
    assert item["account_id"] == "acc-1"
    assert item["assignments"] == 2
    assert item["managed_count"] == 1
    assert item["untracked_count"] == 1
    assert item["external_count"] == 1
    assert item["historical_orphan_count"] == 0
    assert item["kind"] == "external_parallel"
    assert item["inventory_checked"] is True
    assert len(item["untracked_runtimes"]) == 1
    assert item["untracked_runtimes"][0]["endpoint"] == "m-s-external999"
    assert item["untracked_runtimes"][0]["spec_label"] == "L4"
    assert item["untracked_runtimes"][0]["origin"] == "external"
    # Not yet >= 120s debounce
    assert telegram_notify.list_recent_deliveries(repo.store, OWNER) == []

    # After 120s persistence, P0 Telegram notification is enqueued with rich breakdown
    ccu.tick_ccu(repo, OWNER, sampler=sampler, runtime_inspector=inspector, now=1120.0)
    deliveries = telegram_notify.list_recent_deliveries(repo.store, OWNER)
    assert len(deliveries) == 1
    note = deliveries[0]
    assert note["priority"] == "P0"
    assert note["event_key"] == "cleanup_failed"
    assert "项目外并行" in note["title"]
    texts = _telegram_texts(repo)
    assert len(texts) == 1
    assert "云端 2 台 · 本项目 1 台 · 未纳管 1 台" in texts[0]
    assert "L4（项目外 · …nal999）" in texts[0]


def test_tick_ccu_identifies_historical_orphan_vs_external_runtime(tmp_path):
    from app import telegram_notify

    repo = make_repo(tmp_path, "historical_orphan.db")
    _enable_p0_telegram(repo)
    repo.create(
        "accounts",
        OWNER,
        {"account_id": "acc-1", "alias": "主力号", "enabled": True, "provider": "colab"},
        record_id="acc-1",
    )
    repo.create(
        "leases",
        OWNER,
        {
            "id": "lease-live",
            "account_id": "acc-1",
            "provider": "colab",
            "state": "active",
            "instance_id": "inst-live",
            "tunnel_endpoint": "m-s-live001",
            "tunnel_nbh": "nbh-live001",
            "handle": {"runtime_name": "runtimes/rt-live", "ready": True},
        },
        record_id="lease-live",
    )
    repo.create(
        "leases",
        OWNER,
        {
            "id": "lease-old",
            "account_id": "acc-1",
            "provider": "colab",
            "state": "deleted",
            "instance_id": "inst-old",
            "tunnel_endpoint": "m-s-orphan777",
            "tunnel_nbh": "nbh-orphan777",
            "handle": {"runtime_name": "runtimes/rt-old", "ready": True},
        },
        record_id="lease-old",
    )

    sampler = lambda *args, **kwargs: {"balance": 50.0, "rate": 15.0, "assignments": 2, "at": 100.0}  # noqa: E731
    inspector = lambda *args, **kwargs: [  # noqa: E731
        {
            "endpoint": "m-s-live001",
            "runtime_name": "runtimes/m-s-live001",
            "nbh": "nbh-live001",
            "runtime_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            "source": "colab_tunnel",
        },
        {
            "endpoint": "m-s-orphan777",
            "runtime_name": "runtimes/m-s-orphan777",
            "nbh": "nbh-orphan777",
            "runtime_spec": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"},
            "source": "colab_tunnel",
        },
    ]

    ccu.tick_ccu(repo, OWNER, sampler=sampler, runtime_inspector=inspector, now=2000.0)
    res = ccu.tick_ccu(repo, OWNER, sampler=sampler, runtime_inspector=inspector, now=2130.0)
    anomaly = res["anomalies"][0]
    assert anomaly["kind"] == "historical_orphan"
    assert anomaly["historical_orphan_count"] == 1
    assert anomaly["external_count"] == 0
    rt = anomaly["untracked_runtimes"][0]
    assert rt["origin"] == "historical_orphan"
    assert rt["spec_label"] == "A100"
    assert rt["matched_lease_id"] == "lease-old"
    assert rt["matched_instance_id"] == "inst-old"

    deliveries = telegram_notify.list_recent_deliveries(repo.store, OWNER)
    assert len(deliveries) == 1
    assert deliveries[0]["priority"] == "P0"
    assert "历史残留" in deliveries[0]["title"]
    texts = _telegram_texts(repo)
    assert len(texts) == 1
    assert "A100（历史孤儿 · …han777）" in texts[0]


def test_tick_ccu_catches_one_to_one_doppelganger_and_respects_creating_nbh(tmp_path):
    repo = make_repo(tmp_path, "doppelganger.db")
    repo.create(
        "accounts",
        OWNER,
        {"account_id": "acc-1", "alias": "算力号", "enabled": True, "provider": "colab"},
        record_id="acc-1",
    )
    repo.create(
        "leases",
        OWNER,
        {
            "id": "lease-creating",
            "account_id": "acc-1",
            "provider": "colab",
            "state": "creating",
            "tunnel_nbh": "nbh-ours-123",
            "handle": {"runtime_name": "runtimes/rt-creating", "ready": False},
        },
        record_id="lease-creating",
    )

    sampler = lambda *args, **kwargs: {"balance": 60.0, "rate": 2.0, "assignments": 1, "at": 100.0}  # noqa: E731

    # Case 1: remote assignment has OUR nbh before local tunnel_endpoint is persisted -> NO false positive
    same_nbh = ccu.tick_ccu(
        repo,
        OWNER,
        sampler=sampler,
        runtime_inspector=lambda *a, **kw: [
            {
                "endpoint": "m-s-new001",
                "runtime_name": "runtimes/m-s-new001",
                "nbh": "nbh-ours-123",
                "runtime_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"},
                "source": "colab_tunnel",
            }
        ],
        now=3000.0,
    )
    assert same_nbh["anomalies"] == []

    # Case 2: remote assignment is a DIFFERENT runtime even though counts are 1 == 1 -> CAUGHT!
    doppel = ccu.tick_ccu(
        repo,
        OWNER,
        sampler=sampler,
        runtime_inspector=lambda *a, **kw: [
            {
                "endpoint": "m-s-stranger888",
                "runtime_name": "runtimes/m-s-stranger888",
                "nbh": "nbh-other-999",
                "runtime_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"},
                "source": "colab_tunnel",
            }
        ],
        now=3060.0,
    )
    assert len(doppel["anomalies"]) == 1
    assert doppel["anomalies"][0]["untracked_count"] == 1
    assert doppel["anomalies"][0]["untracked_runtimes"][0]["endpoint"] == "m-s-stranger888"
    assert doppel["anomalies"][0]["untracked_runtimes"][0]["spec_label"] == "T4 HighMem"


def test_tick_ccu_queued_jobs_do_not_mask_untracked_runtime_and_unlisted_fallback(tmp_path):
    repo = make_repo(tmp_path, "queued_and_unlisted.db")
    repo.create(
        "accounts",
        OWNER,
        {"account_id": "acc-1", "alias": "排队号", "enabled": True, "provider": "colab"},
        record_id="acc-1",
    )
    repo.create(
        "jobs",
        OWNER,
        {"id": "job-q", "account_id": "acc-1", "provider": "colab", "state": "waiting_for_capacity"},
        record_id="job-q",
    )
    repo.create(
        "jobs",
        OWNER,
        {"id": "job-q2", "account_id": "acc-1", "provider": "colab", "state": "queued"},
        record_id="job-q2",
    )

    # Cloud has 1 assignment (not even in tunnel list, e.g. web Colab notebook)
    res = ccu.tick_ccu(
        repo,
        OWNER,
        sampler=lambda *a, **kw: {"balance": 30.0, "rate": 1.2, "assignments": 1, "at": 10.0},
        runtime_inspector=lambda *a, **kw: [],
        now=4000.0,
    )
    assert len(res["anomalies"]) == 1
    anomaly = res["anomalies"][0]
    assert anomaly["managed_count"] == 0
    assert anomaly["untracked_count"] == 1
    assert anomaly["unlisted_count"] == 1
    assert anomaly["kind"] == "idle_untracked"


def test_tick_ccu_resolved_anomaly_resets_first_seen_and_respects_audit_interval(tmp_path):
    from app import telegram_notify

    repo = make_repo(tmp_path, "reset_and_audit.db")
    _enable_p0_telegram(repo)
    repo.create(
        "accounts",
        OWNER,
        {"account_id": "acc-1", "alias": "复发号", "enabled": True, "provider": "colab"},
        record_id="acc-1",
    )
    repo.create(
        "leases",
        OWNER,
        {
            "id": "lease-ok",
            "account_id": "acc-1",
            "provider": "colab",
            "state": "active",
            "tunnel_endpoint": "m-s-ok1",
            "tunnel_nbh": "nbh-ok1",
            "handle": {"runtime_name": "runtimes/rt-ok", "ready": True},
        },
        record_id="lease-ok",
    )

    probe_calls = {"count": 0}
    state_ref = {"assignments": 0, "remote": []}

    def sampler(*args, **kwargs):
        return {"balance": 40.0, "rate": 1.0 if state_ref["assignments"] else 0.0, "assignments": state_ref["assignments"], "at": 10.0}

    def inspector(*args, **kwargs):
        probe_calls["count"] += 1
        return list(state_ref["remote"])

    # Idle account (assignments=0) triggers ZERO remote inventory probes
    ccu.tick_ccu(repo, OWNER, sampler=sampler, runtime_inspector=inspector, now=1000.0)
    assert probe_calls["count"] == 0

    # Normal 1==1 confirmed lease: probes once on first audit, skips within 300s interval, probes again after 300s
    state_ref["assignments"] = 1
    state_ref["remote"] = [{"endpoint": "m-s-ok1", "nbh": "nbh-ok1", "source": "colab_tunnel"}]
    ccu.tick_ccu(repo, OWNER, sampler=sampler, runtime_inspector=inspector, now=1060.0)
    assert probe_calls["count"] == 1
    ccu.tick_ccu(repo, OWNER, sampler=sampler, runtime_inspector=inspector, now=1120.0)
    assert probe_calls["count"] == 1
    ccu.tick_ccu(repo, OWNER, sampler=sampler, runtime_inspector=inspector, now=1365.0)
    assert probe_calls["count"] == 2

    # First external anomaly at t=2000, resolved at t=2060
    state_ref["assignments"] = 2
    state_ref["remote"] = [
        {"endpoint": "m-s-ok1", "nbh": "nbh-ok1", "source": "colab_tunnel"},
        {"endpoint": "m-s-ext1", "nbh": "nbh-ext1", "source": "colab_tunnel"},
    ]
    r1 = ccu.tick_ccu(repo, OWNER, sampler=sampler, runtime_inspector=inspector, now=2000.0)
    assert r1["anomalies"][0]["first_seen"] == 2000.0

    state_ref["assignments"] = 1
    state_ref["remote"] = [{"endpoint": "m-s-ok1", "nbh": "nbh-ok1", "source": "colab_tunnel"}]
    r2 = ccu.tick_ccu(repo, OWNER, sampler=sampler, runtime_inspector=inspector, now=2060.0)
    assert r2["anomalies"][0]["resolved_at"] == 2060.0

    # New anomaly much later at t=5000 must start fresh first_seen=5000 (not 2000) and NOT bypass 120s debounce
    state_ref["assignments"] = 2
    state_ref["remote"] = [
        {"endpoint": "m-s-ok1", "nbh": "nbh-ok1", "source": "colab_tunnel"},
        {"endpoint": "m-s-ext2", "nbh": "nbh-ext2", "source": "colab_tunnel"},
    ]
    r3 = ccu.tick_ccu(repo, OWNER, sampler=sampler, runtime_inspector=inspector, now=5000.0)
    active_items = [a for a in r3["anomalies"] if a.get("resolved_at") is None]
    assert len(active_items) == 1
    assert active_items[0]["first_seen"] == 5000.0
    assert telegram_notify.list_recent_deliveries(repo.store, OWNER) == []


def test_colab_list_runtime_inventory_redacts_proxy_secrets(tmp_path, monkeypatch):
    from app.gpu.colab import GoogleColabProvider

    repo = make_repo(tmp_path, "inventory_redact.db")
    provider = GoogleColabProvider(repo, OWNER, account_id="acc-1")
    try:
        monkeypatch.setattr(provider, "_is_cli_tunnel", lambda lease=None: True)
        monkeypatch.setattr(
            provider,
            "_tunnel_assignments",
            lambda: [
                {
                    "endpoint": "m-s-secret-ep",
                    "nbh": "nbh-xyz",
                    "variant": 1,
                    "accelerator": "L4",
                    "machineShape": 0,
                    "runtimeProxyInfo": {
                        "url": "https://secret-proxy.example.com",
                        "token": "super-secret-proxy-token",
                    },
                }
            ],
        )
        inv = provider.list_runtime_inventory()
        assert len(inv) == 1
        assert inv[0]["endpoint"] == "m-s-secret-ep"
        assert inv[0]["nbh"] == "nbh-xyz"
        assert inv[0]["runtime_spec"] == {
            "variant": "VARIANT_GPU",
            "accelerator": "L4",
            "shape": "SHAPE_STANDARD",
        }
        assert "runtimeProxyInfo" not in inv[0]
        assert "super-secret-proxy-token" not in str(inv[0])
    finally:
        provider.close()
