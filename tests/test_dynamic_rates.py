"""Dynamic historical GPU rate calculation, reset/recalculate routes, and reference rate coverage."""

from __future__ import annotations

import time
import uuid

import pytest
from app.common import current_user, get_store
from app.db import Store
from app.gpu import ccu
from app.gpu.rates import (
    DYNAMIC_RATE_WINDOW_DAYS,
    dynamic_rate_map,
    dynamic_rates_overview,
    estimate,
    recalculate_dynamic_rates,
    reset_dynamic_rates,
    resolve_rate_info,
    static_reference_hourly,
)
from app.gpu.repository import GpuInstanceUsageSegmentRow, Repository
from app.main import app
from fastapi.testclient import TestClient

T4_STD = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
T4_HM = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"}
L4_STD = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
A100_STD = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
A100_HM = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}
G4_STD = {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"}
G4_HM = {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_HIGHMEM"}
H100_STD = {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"}
H100_HM = {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_HIGHMEM"}


def _insert_segment(
    store: Store,
    owner: str,
    spec: dict,
    *,
    hourly_rate: float,
    duration_minutes: float = 30.0,
    ended_at: float,
    state: str = "closed",
    attribution: str = "exclusive",
    had_prorated: bool = False,
    account_id: str = "acct-1",
    session_kind: str = "native_comfy",
    local_date: str | None = None,
    actual_cu: float | None = None,
    extra: dict | None = None,
) -> str:
    inst_id = f"inst-{uuid.uuid4().hex[:10]}"
    seg_id = f"seg-{uuid.uuid4().hex[:12]}"
    started_at = ended_at - duration_minutes * 60.0
    cu = round(hourly_rate * (duration_minutes / 60.0), 6) if actual_cu is None else actual_cu
    data = {
        "segment_key": f"instance-lifetime:{inst_id}",
        "session_kind": session_kind,
        "started_at": started_at,
        "ended_at": ended_at,
        "local_date": local_date or ccu.local_date(ended_at),
        "spec_key": spec,
        "gpu_label": ccu.gpu_label(spec),
        "duration_minutes": duration_minutes,
        "elapsed_minutes": duration_minutes,
        "actual_cu": cu,
        "attribution": attribution,
        **({"had_prorated": True} if had_prorated else {}),
        **(extra or {}),
    }
    with store.db_lock(), store.Session.begin() as session:
        session.add(
            GpuInstanceUsageSegmentRow(
                id=seg_id,
                owner_id=owner,
                project_id="proj-1",
                instance_id=inst_id,
                account_id=account_id,
                state=state,
                data=data,
            )
        )
    return inst_id


def test_static_reference_rates_include_g4_h100_and_a100_highmem():
    assert static_reference_hourly(T4_STD) == pytest.approx(1.15)
    assert static_reference_hourly(T4_HM) == pytest.approx(1.2)
    assert static_reference_hourly(L4_STD) == pytest.approx(1.64)
    assert static_reference_hourly(A100_STD) == pytest.approx(5.37)
    assert static_reference_hourly(A100_HM) == pytest.approx(6.8)
    assert static_reference_hourly(G4_STD) == pytest.approx(8.8)
    # G4 and H100 are single-shape in Colab CLI and normalize to SHAPE_STANDARD.
    assert static_reference_hourly(G4_HM) == pytest.approx(8.8)
    assert static_reference_hourly(H100_STD) == pytest.approx(14.5)
    assert static_reference_hourly(H100_HM) == pytest.approx(14.5)
    assert static_reference_hourly({"variant": "VARIANT_CPU", "accelerator": "NONE"}) == pytest.approx(0.07)
    assert static_reference_hourly({"variant": "VARIANT_GPU", "accelerator": "B200"}) is None


def test_dynamic_rates_median_filtering_window_and_fallback(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'dyn.sqlite'}")
    repo = Repository(store)
    owner = "owner-dyn"
    now = 1_800_000_000.0

    # L4: 7 valid exclusive sessions within 30d; oldest 2 are low (1.6, 1.7), newest 5 clean are [2.2, 2.6, 3.0, 3.4, 4.2]
    # Plus one isolated 9.0 CU/h spike which must be filtered out BEFORE slicing to N=5 -> newest 5 are [2.2, 2.6, 3.0, 3.4, 4.2], median = 3.0.
    for days_ago, rate in [(25, 1.6), (20, 1.7), (10, 2.2), (8, 2.6), (5, 3.0), (3, 3.4), (2, 4.2), (1, 9.0)]:
        _insert_segment(store, owner, L4_STD, hourly_rate=rate, duration_minutes=30.0, ended_at=now - days_ago * 86400)

    # Dirty L4 sessions that MUST be ignored:
    _insert_segment(store, owner, L4_STD, hourly_rate=50.0, duration_minutes=30.0, ended_at=now - 100, attribution="prorated")
    _insert_segment(store, owner, L4_STD, hourly_rate=60.0, duration_minutes=30.0, ended_at=now - 90, attribution="exclusive", had_prorated=True)
    _insert_segment(store, owner, L4_STD, hourly_rate=40.0, duration_minutes=3.0, ended_at=now - 80)  # < 5 min
    _insert_segment(store, owner, L4_STD, hourly_rate=0.0, duration_minutes=30.0, ended_at=now - 70, actual_cu=0.0)
    _insert_segment(store, owner, L4_STD, hourly_rate=45.0, duration_minutes=30.0, ended_at=now - 60, state="reconciling")
    _insert_segment(store, owner, L4_STD, hourly_rate=45.0, duration_minutes=30.0, ended_at=now - 50, state="open")
    _insert_segment(store, owner, L4_STD, hourly_rate=45.0, duration_minutes=30.0, ended_at=now - 40, state="discarded")

    # A100 HIGHMEM: only older sessions (> 30 days ago) -> falls back to older history with stale_window=True
    old_ts_1 = now - (DYNAMIC_RATE_WINDOW_DAYS + 15) * 86400
    old_ts_2 = now - (DYNAMIC_RATE_WINDOW_DAYS + 5) * 86400
    _insert_segment(store, owner, A100_HM, hourly_rate=8.0, duration_minutes=40.0, ended_at=old_ts_1, local_date="2026-09-10")
    _insert_segment(store, owner, A100_HM, hourly_rate=9.0, duration_minutes=40.0, ended_at=old_ts_2, local_date="2026-09-20")

    rates = dynamic_rate_map(repo, owner, now=now, force_refresh=True)
    assert rates["L4:SHAPE_STANDARD"]["rate_hourly"] == pytest.approx(3.0)
    assert rates["L4:SHAPE_STANDARD"]["sample_count"] == 5
    assert rates["L4:SHAPE_STANDARD"]["stale_window"] is False
    assert rates["L4:SHAPE_STANDARD"]["window_mode"] == "recent_30d"

    assert rates["A100:SHAPE_HIGHMEM"]["rate_hourly"] == pytest.approx(8.5)
    assert rates["A100:SHAPE_HIGHMEM"]["sample_count"] == 2
    assert rates["A100:SHAPE_HIGHMEM"]["stale_window"] is True
    assert rates["A100:SHAPE_HIGHMEM"]["window_mode"] == "historical_fallback"
    assert rates["A100:SHAPE_HIGHMEM"]["latest_local_date"] == "2026-09-20"

    # Priority: live > dynamic > reference
    l4_dyn = resolve_rate_info(L4_STD, dynamic_rates=rates)
    assert l4_dyn["rate_source"] == "dynamic"
    assert l4_dyn["hourly_rate"] == pytest.approx(3.0)
    assert l4_dyn["static_reference_rate_hourly"] == pytest.approx(1.64)

    l4_live = resolve_rate_info(L4_STD, live_rate_hourly=4.2, dynamic_rates=rates)
    assert l4_live["rate_source"] == "live"
    assert l4_live["hourly_rate"] == pytest.approx(4.2)

    # No history for G4 -> falls back to static reference rate 8.8
    g4_ref = resolve_rate_info(G4_STD, dynamic_rates=rates)
    assert g4_ref["rate_source"] == "reference"
    assert g4_ref["hourly_rate"] == pytest.approx(8.8)
    assert g4_ref["sample_count"] == 0

    # estimate() uses dynamic rate automatically
    units, mrate = estimate(
        repo, owner, "wf-1", {"compute_spec": L4_STD, "typical_minutes": 10}, L4_STD, 30, dynamic_rates=rates
    )
    assert mrate == pytest.approx(3.0 / 60)
    assert units == pytest.approx(0.5)


def test_dynamic_rate_reset_and_recalculate_lifecycle(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'reset.sqlite'}")
    owner = "owner-reset"
    now = 1_800_000_000.0

    _insert_segment(store, owner, L4_STD, hourly_rate=2.9, duration_minutes=20.0, ended_at=now - 3600)
    _insert_segment(store, owner, T4_STD, hourly_rate=1.8, duration_minutes=20.0, ended_at=now - 3600)

    overview = dynamic_rates_overview(store, owner, now=now, force_refresh=True)
    by_id = {item["spec_id"]: item for item in overview["specs"]}
    assert by_id["L4:SHAPE_STANDARD"]["rate_source"] == "dynamic"
    assert by_id["L4:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(2.9)
    assert by_id["T4:SHAPE_STANDARD"]["rate_source"] == "dynamic"
    assert by_id["T4:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(1.8)

    # Reset single spec (L4) -> L4 falls back to static reference; T4 stays dynamic
    after_l4_reset = reset_dynamic_rates(store, owner, spec_id="L4:SHAPE_STANDARD", now=now)
    by_id = {item["spec_id"]: item for item in after_l4_reset["specs"]}
    assert after_l4_reset["has_active_reset"] is True
    assert by_id["L4:SHAPE_STANDARD"]["rate_source"] == "reference"
    assert by_id["L4:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(1.64)
    assert by_id["L4:SHAPE_STANDARD"]["sample_count"] == 0
    assert by_id["T4:SHAPE_STANDARD"]["rate_source"] == "dynamic"
    assert by_id["T4:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(1.8)

    # A new L4 session ending AFTER reset should immediately form a fresh dynamic rate
    _insert_segment(store, owner, L4_STD, hourly_rate=3.6, duration_minutes=20.0, ended_at=now + 1800)
    after_new_run = dynamic_rates_overview(store, owner, now=now + 2000, force_refresh=True)
    by_id = {item["spec_id"]: item for item in after_new_run["specs"]}
    assert by_id["L4:SHAPE_STANDARD"]["rate_source"] == "dynamic"
    assert by_id["L4:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(3.6)
    assert by_id["L4:SHAPE_STANDARD"]["sample_count"] == 1

    # Reset all -> both L4 and T4 fall back to reference
    after_all_reset = reset_dynamic_rates(store, owner, now=now + 3000)
    by_id = {item["spec_id"]: item for item in after_all_reset["specs"]}
    assert by_id["L4:SHAPE_STANDARD"]["rate_source"] == "reference"
    assert by_id["T4:SHAPE_STANDARD"]["rate_source"] == "reference"

    # Recalculate single spec (T4) clears only T4 while L4 remains reset
    after_t4_restore = recalculate_dynamic_rates(store, owner, spec_id="T4:SHAPE_STANDARD", now=now + 3100)
    by_id = {item["spec_id"]: item for item in after_t4_restore["specs"]}
    assert by_id["T4:SHAPE_STANDARD"]["rate_source"] == "dynamic"
    assert by_id["L4:SHAPE_STANDARD"]["rate_source"] == "reference"

    # Recalculate all restores full history (L4 has 2.9 and 3.6 -> median 3.25)
    after_all_restore = recalculate_dynamic_rates(store, owner, now=now + 3200)
    by_id = {item["spec_id"]: item for item in after_all_restore["specs"]}
    assert after_all_restore["has_active_reset"] is False
    assert by_id["L4:SHAPE_STANDARD"]["rate_source"] == "dynamic"
    assert by_id["L4:SHAPE_STANDARD"]["sample_count"] == 2
    assert by_id["L4:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(3.25)


def test_ccu_seal_auto_refreshes_dynamic_rate_and_sticky_prorated(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'seal.sqlite'}")
    repo = Repository(store)
    owner = "owner-seal"
    account = "acct-seal"
    t0 = 1_800_000_000.0

    # Create instance + lease + open session on L4
    inst_id = "inst-seal-1"
    lease_id = "lease-seal-1"
    repo.create(
        "instances",
        owner,
        {"id": inst_id, "provider": "colab", "account_id": account, "lease_id": lease_id, "runtime_spec_reported": L4_STD},
        record_id=inst_id,
    )
    lease = {
        "id": lease_id,
        "owner_id": owner,
        "instance_id": inst_id,
        "account_id": account,
        "provider": "colab",
        "handle": {"runtime_name": "rt-1", "ready": True},
        "allocation_confirmed": True,
        "selected_spec": L4_STD,
    }
    ccu.open_instance_session(repo, {"id": "job-1"}, lease, t0)

    # Sample baseline balance=100, then balance=98.5 after 30 minutes -> 3.0 CU/h
    ccu.sample_and_record(repo, owner, account, "tick", sampler=lambda *_: {"balance": 100.0, "assignments": 1}, now=t0)
    ccu.sample_and_record(repo, owner, account, "tick", sampler=lambda *_: {"balance": 98.5, "assignments": 1}, now=t0 + 1800)
    ccu.close_instance_session(repo, owner, inst_id, t0 + 1800, "done")
    # Advance past 120s reconcile_until to trigger _seal()
    ccu.sample_and_record(repo, owner, account, "tick", sampler=lambda *_: {"balance": 98.5, "assignments": 0}, now=t0 + 2000)

    rates = dynamic_rate_map(repo, owner, now=t0 + 2001)
    assert rates["L4:SHAPE_STANDARD"]["rate_hourly"] == pytest.approx(3.0)
    assert rates["L4:SHAPE_STANDARD"]["sample_count"] == 1

    # Verify a newly opened L4 session immediately inherits the dynamic 3.0 CU/h rate
    inst_id_2 = "inst-seal-2"
    lease_id_2 = "lease-seal-2"
    repo.create(
        "instances",
        owner,
        {"id": inst_id_2, "provider": "colab", "account_id": account, "lease_id": lease_id_2, "runtime_spec_reported": L4_STD},
        record_id=inst_id_2,
    )
    lease_2 = {**lease, "id": lease_id_2, "instance_id": inst_id_2}
    ccu.open_instance_session(repo, {"id": "job-2"}, lease_2, t0 + 2100)
    inst_2 = repo.get("instances", inst_id_2, owner)
    assert inst_2["unit_rate"] == pytest.approx(3.0 / 60)


def test_dynamic_rates_http_routes_and_compute_specs(tmp_path, monkeypatch):
    store = Store(f"sqlite:///{tmp_path / 'routes.sqlite'}")
    repo = Repository(store)
    owner = "owner-http"
    aid = str(uuid.uuid4())
    repo.create(
        "accounts",
        owner,
        {"account_id": aid, "alias": "主算力号", "provider": "colab", "enabled": True, "auth_status": "connected", "allow_allocation": True},
        record_id=aid,
    )
    now = time.time()
    _insert_segment(store, owner, L4_STD, hourly_rate=2.8, duration_minutes=30.0, ended_at=now - 7200, account_id=aid)

    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)
    monkeypatch.setattr(app.state, "store", store, raising=False)
    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": owner, "role": "admin"})
    monkeypatch.setitem(app.dependency_overrides, get_store, lambda: store)
    monkeypatch.setattr(
        "app.gpu.colab.GoogleColabProvider.list_specs",
        lambda self: [
            {"eligible": True, "key": L4_STD},
            {"eligible": True, "key": G4_STD},
            {"eligible": True, "key": H100_STD},
        ],
    )

    with TestClient(app) as client:
        # 1. /api/gpu/cu/rates returns overview with dynamic L4 + reference G4/H100 + sample account_alias
        res = client.get("/api/gpu/cu/rates")
        assert res.status_code == 200
        overview = res.json()["data"]
        by_id = {item["spec_id"]: item for item in overview["specs"]}
        assert by_id["L4:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(2.8)
        assert by_id["L4:SHAPE_STANDARD"]["rate_source"] == "dynamic"
        assert by_id["L4:SHAPE_STANDARD"]["samples"][0]["account_alias"] == "主算力号"
        assert by_id["G4:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(8.8)
        assert by_id["G4:SHAPE_STANDARD"]["rate_source"] == "reference"
        assert by_id["H100:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(14.5)

        # 2. /api/gpu/compute/specs enriches with dynamic rate and metadata
        specs_res = client.get(f"/api/gpu/compute/specs?provider=colab&account_id={aid}")
        assert specs_res.status_code == 200
        specs = specs_res.json()["data"]
        l4_spec = next(s for s in specs if s["key"] == L4_STD)
        g4_spec = next(s for s in specs if s["key"] == G4_STD)
        assert l4_spec["reference_rate_hourly"] == pytest.approx(2.8)
        assert l4_spec["rate_source"] == "dynamic"
        assert l4_spec["static_reference_rate_hourly"] == pytest.approx(1.64)
        assert l4_spec["rate_sample_count"] == 1
        assert g4_spec["reference_rate_hourly"] == pytest.approx(8.8)
        assert g4_spec["rate_source"] == "reference"

        # 3. POST /api/gpu/cu/rates/reset reverts L4 to reference
        reset_res = client.post("/api/gpu/cu/rates/reset", json={"spec_id": "L4:SHAPE_STANDARD"})
        assert reset_res.status_code == 200
        reset_by_id = {item["spec_id"]: item for item in reset_res.json()["data"]["specs"]}
        assert reset_by_id["L4:SHAPE_STANDARD"]["rate_source"] == "reference"
        assert reset_by_id["L4:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(1.64)

        # 4. POST /api/gpu/cu/rates/recalculate restores L4 dynamic rate
        recalc_res = client.post("/api/gpu/cu/rates/recalculate", json={"spec_id": "L4:SHAPE_STANDARD"})
        assert recalc_res.status_code == 200
        recalc_by_id = {item["spec_id"]: item for item in recalc_res.json()["data"]["specs"]}
        assert recalc_by_id["L4:SHAPE_STANDARD"]["rate_source"] == "dynamic"
        assert recalc_by_id["L4:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(2.8)

        # 5. Non-admin gets 403 on reset/recalculate
        monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": owner, "role": "member"})
        assert client.post("/api/gpu/cu/rates/reset", json={}).status_code == 403
        assert client.post("/api/gpu/cu/rates/recalculate", json={}).status_code == 403


def test_dynamic_rates_concurrent_first_query_no_integrity_error(tmp_path):
    """Concurrent first-time queries on a file-backed DB must all succeed without IntegrityError."""
    from concurrent.futures import ThreadPoolExecutor

    from app.gpu import rates as rates_mod

    store = Store(f"sqlite:///{tmp_path / 'concurrent_rates.sqlite'}")
    owner = "owner-race"
    now = 1_800_000_000.0
    _insert_segment(store, owner, L4_STD, hourly_rate=2.4, duration_minutes=30.0, ended_at=now - 3600)

    # Run concurrent dynamic_rates_overview calls on file-backed SQLite
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(dynamic_rates_overview, store, owner, now=now) for _ in range(4)]
        results = [f.result() for f in futs]

    for overview in results:
        by_id = {item["spec_id"]: item for item in overview["specs"]}
        assert by_id["L4:SHAPE_STANDARD"]["effective_rate_hourly"] == pytest.approx(2.4)
        assert by_id["L4:SHAPE_STANDARD"]["rate_source"] == "dynamic"

    # Also test two simultaneous sessions inserting the same cache key via _write_setting_in_session (UPSERT)
    key = rates_mod._dynamic_rate_setting_key("owner-upsert-race")
    payload = rates_mod._compute_dynamic_rates_payload([], now=now)
    with store.Session.begin() as s1, store.Session.begin() as s2:
        assert rates_mod._read_setting_in_session(s1, key) == {}
        assert rates_mod._read_setting_in_session(s2, key) == {}
        rates_mod._write_setting_in_session(s1, key, "owner-upsert-race", payload)
        s1.commit()
        # s2 also saw no row earlier; UPSERT handles the already-committed row cleanly
        rates_mod._write_setting_in_session(s2, key, "owner-upsert-race", payload)
    store.engine.dispose()


def test_dynamic_rates_exclude_anomalies_and_prefer_long_sessions(tmp_path):
    """Reproduces the 2026-12-03 expiry spike + 7.5m short-session quantization scenario."""
    store = Store(f"sqlite:///{tmp_path / 'anomaly_rates.sqlite'}")
    repo = Repository(store)
    owner = "owner-anomaly"
    now = 1_800_000_000.0

    # 1. Exact reproduction of the real-world G4/A100 sample set:
    # - 28.9 min -> 7.09 CU/h
    # - 728.0 min -> 8.12 CU/h
    # - 7.5 min -> 6.13 CU/h (short session biased downward by 5-min billing quantization)
    # - 381.9 min -> 129.05 CU (20.28 CU/h), but estimated_cu=61.04 (unit_rate=9.59/60 -> non-static!)
    # - 226.8 min -> 36.11 CU (9.55 CU/h)
    _insert_segment(
        store, owner, A100_HM, hourly_rate=7.09, duration_minutes=28.9, ended_at=now - 7 * 86400,
        extra={"unit_rate": 7.1 / 60.0, "estimated_cu": round(28.9 * 7.1 / 60.0, 4)},
    )
    _insert_segment(
        store, owner, A100_HM, hourly_rate=8.12, duration_minutes=728.0, ended_at=now - 6 * 86400,
        extra={"unit_rate": 8.15 / 60.0, "estimated_cu": round(728.0 * 8.15 / 60.0, 4)},
    )
    _insert_segment(
        store, owner, A100_HM, hourly_rate=6.13, duration_minutes=7.5, ended_at=now - 4 * 86400,
    )
    _insert_segment(
        store, owner, A100_HM, hourly_rate=20.28, duration_minutes=381.9, ended_at=now - 3 * 86400,
        actual_cu=129.05,
        extra={"unit_rate": 9.59 / 60.0, "estimated_cu": 61.04},
    )
    _insert_segment(
        store, owner, A100_HM, hourly_rate=9.55, duration_minutes=226.8, ended_at=now - 3600,
        actual_cu=36.11,
        extra={"unit_rate": 9.59 / 60.0, "estimated_cu": 36.25, "live_rate_hourly_avg": 9.59, "live_rate_samples": 45},
    )
    # Also insert explicitly flagged sessions that MUST be ignored:
    _insert_segment(
        store, owner, A100_HM, hourly_rate=18.0, duration_minutes=60.0, ended_at=now - 1800,
        extra={"has_balance_anomaly": True},
    )
    _insert_segment(
        store, owner, A100_HM, hourly_rate=19.0, duration_minutes=60.0, ended_at=now - 1200,
        extra={"had_external_assignment": True},
    )
    _insert_segment(
        store, owner, A100_HM, hourly_rate=19.5, duration_minutes=60.0, ended_at=now - 600,
        extra={"live_rate_hourly_avg": 9.5, "live_rate_samples": 12},
    )

    rates = dynamic_rate_map(repo, owner, now=now, force_refresh=True)
    entry = rates["A100:SHAPE_HIGHMEM"]
    # Only the 3 clean >=15m sessions remain: [9.55, 8.12, 7.09] -> median = 8.12 (both 20.28 and 6.13 excluded!)
    assert entry["sample_count"] == 3
    assert entry["short_duration_fallback"] is False
    sample_rates = [round(s["rate_hourly"], 2) for s in entry["samples"]]
    assert sample_rates == [9.55, 8.12, 7.09]
    assert entry["rate_hourly"] == pytest.approx(8.12, abs=0.01)

    # 2. Spec with ONLY short (5..15 min) sessions falls back cleanly instead of returning no dynamic rate.
    _insert_segment(store, owner, T4_STD, hourly_rate=1.35, duration_minutes=8.0, ended_at=now - 3600)
    rates = dynamic_rate_map(repo, owner, now=now, force_refresh=True)
    assert rates["T4:SHAPE_STANDARD"]["sample_count"] == 1
    assert rates["T4:SHAPE_STANDARD"]["short_duration_fallback"] is True
    assert rates["T4:SHAPE_STANDARD"]["rate_hourly"] == pytest.approx(1.35)

    # 3. Genuine price regime shift (e.g. 5.0 -> 11.0):
    # - A single new session corroborated by live_rate_hourly_avg is accepted immediately.
    # - Two consecutive sessions at the new level are accepted even without live_rate_hourly_avg.
    for days_ago in (12, 10, 8):
        _insert_segment(store, owner, G4_STD, hourly_rate=5.0, duration_minutes=30.0, ended_at=now - days_ago * 86400)
    _insert_segment(store, owner, G4_STD, hourly_rate=11.0, duration_minutes=30.0, ended_at=now - 2 * 86400)
    _insert_segment(store, owner, G4_STD, hourly_rate=11.2, duration_minutes=30.0, ended_at=now - 1 * 86400)
    rates = dynamic_rate_map(repo, owner, now=now, force_refresh=True)
    g4_rates = [s["rate_hourly"] for s in rates["G4:SHAPE_STANDARD"]["samples"]]
    assert 11.2 in g4_rates and 11.0 in g4_rates

    # 4. Overview reports preferred_min_duration_minutes = 15.0 alongside min_duration_minutes = 5.0.
    overview = dynamic_rates_overview(store, owner, now=now, force_refresh=True)
    assert overview["min_duration_minutes"] == 5.0
    assert overview["preferred_min_duration_minutes"] == 15.0
    store.engine.dispose()
