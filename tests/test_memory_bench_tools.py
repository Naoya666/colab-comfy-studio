"""Offline unit tests for Batch 0 memory benchmark seed & aggregation scripts."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import memory_bench_run as bench_run  # noqa: E402
import memory_bench_seed as bench_seed  # noqa: E402


def test_seed_1x_matches_spec_scale_and_edge_cases(tmp_path: Path):
    db_a = tmp_path / "a-1x.db"
    db_b = tmp_path / "b-1x.db"

    stats_a = bench_seed.generate_benchmark_db(db_a, scale=1, seed=20261213, overwrite=True)
    stats_b = bench_seed.generate_benchmark_db(db_b, scale=1, seed=20261213, overwrite=True)

    # Deterministic across runs
    assert stats_a["primary_job_json_bytes"] == stats_b["primary_job_json_bytes"]
    assert stats_a["primary_snapshot_json_bytes"] == stats_b["primary_snapshot_json_bytes"]
    assert stats_a["non_first_page_drive_sync_instance_id"] == stats_b["non_first_page_drive_sync_instance_id"]

    # §2.1 counts and JSON byte budgets (±8%)
    owner = stats_a["owners"]["owner"]
    assert owner["finished_jobs"] == 437
    assert owner["active_jobs"] == 2
    assert owner["deleted_instances"] == 1465
    assert owner["active_instances"] == 2
    assert owner["deleted_leases"] == 1465
    assert owner["active_leases"] == 2
    assert owner["events"] == 15044
    assert owner["ccu_ledger"] == 7401
    assert 6.8 <= stats_a["primary_job_json_mib"] <= 7.9
    assert 3.8 <= stats_a["primary_snapshot_json_mib"] <= 4.5

    # Multi-user tenant isolation data exists
    other = stats_a["owners"]["other-user-1"]
    assert other["finished_jobs"] == 12
    assert other["active_jobs"] == 1
    assert other["active_instances"] == 1

    # Verify same-timestamp boundary groups and non-first-page pending Drive sync position in SQLite
    conn = sqlite3.connect(str(db_a))
    try:
        tie_jobs = conn.execute(
            "SELECT created_at, COUNT(*) AS c FROM gpu_jobs WHERE owner_id='owner' "
            "GROUP BY created_at HAVING c >= 6"
        ).fetchall()
        assert len(tie_jobs) >= 2

        tie_insts = conn.execute(
            "SELECT created_at, COUNT(*) AS c FROM gpu_instances WHERE owner_id='owner' "
            "GROUP BY created_at HAVING c >= 6"
        ).fetchall()
        assert len(tie_insts) >= 1

        ordered_insts = [
            row[0]
            for row in conn.execute(
                "SELECT id FROM gpu_instances WHERE owner_id='owner' ORDER BY created_at DESC, id DESC"
            ).fetchall()
        ]
        target_id = stats_a["non_first_page_drive_sync_instance_id"]
        assert target_id in ordered_insts
        assert ordered_insts.index(target_id) >= 20
    finally:
        conn.close()


def test_seed_scaling_keeps_active_counts_constant(tmp_path: Path):
    db_2x = tmp_path / "studio-2x.db"
    stats_2x = bench_seed.generate_benchmark_db(db_2x, scale=2, seed=20261213, overwrite=True)
    owner = stats_2x["owners"]["owner"]
    assert owner["finished_jobs"] == 437 * 2
    assert owner["deleted_instances"] == 1465 * 2
    assert owner["events"] == 15044 * 2
    assert owner["ccu_ledger"] == 7401 * 2
    # Active records stay fixed regardless of history scale
    assert owner["active_jobs"] == 2
    assert owner["active_instances"] == 2
    assert owner["active_leases"] == 2


def test_summarize_samples_sums_per_timestamp_before_median():
    # Construct 3 timestamps where per-service medians would differ from median-of-sums:
    # t1: api=100, worker=200 => total=300
    # t2: api=300, worker=100 => total=400
    # t3: api=100, worker=100 => total=200
    # Sum of service medians = 100 + 100 = 200, whereas median of per-timestamp totals = median(200, 300, 400) = 300!
    def _mk(ts: float, api_ws: float, worker_ws: float, api_pk: float, worker_pk: float) -> dict:
        return {
            "ts": ts,
            "phase": "daily",
            "subphase": "polling",
            "total_working_set_mib": api_ws + worker_ws,
            "total_anon_mib": api_ws + worker_ws,
            "services": {
                "api": {
                    "working_set_mib": api_ws,
                    "anon_mib": api_ws,
                    "file_mib": 1.0,
                    "kernel_mib": 2.0,
                    "peak_mib": api_pk,
                    "cpu_pct": 5.0,
                    "threads": 9,
                    "oom": 0,
                    "oom_kill": 0,
                },
                "worker": {
                    "working_set_mib": worker_ws,
                    "anon_mib": worker_ws,
                    "file_mib": 1.0,
                    "kernel_mib": 2.0,
                    "peak_mib": worker_pk,
                    "cpu_pct": 2.0,
                    "threads": 5,
                    "oom": 0,
                    "oom_kill": 0,
                },
            },
        }

    samples = [
        _mk(1.0, 100.0, 200.0, 350.0, 210.0),
        _mk(6.0, 300.0, 100.0, 360.0, 220.0),
        _mk(11.0, 100.0, 100.0, 360.0, 220.0),
    ]
    res = bench_run.summarize_samples(samples)
    assert res["total_working_set_median_mib"] == 300.0
    assert res["services"]["api"]["working_set_median_mib"] == 100.0
    assert res["services"]["worker"]["working_set_median_mib"] == 100.0
    assert res["services"]["api"]["memory_peak_mib"] == 360.0
    assert res["services"]["worker"]["memory_peak_mib"] == 220.0


def test_aggregate_and_markdown_report_are_redacted():
    fake_run = {
        "run_index": 1,
        "cold": {"total_working_set_median_mib": 410.0, "services": {}},
        "daily_steady": {
            "total_working_set_median_mib": 780.5,
            "services": {
                "api": {"working_set_median_mib": 340.0, "anon_median_mib": 335.0, "memory_peak_mib": 420.0, "oom_kill": 0},
                "worker": {"working_set_median_mib": 190.0, "anon_median_mib": 182.0, "memory_peak_mib": 215.0, "oom_kill": 0},
                "model-worker": {"working_set_median_mib": 115.0, "anon_median_mib": 112.0, "memory_peak_mib": 118.0, "oom_kill": 0},
                "watchdog": {"working_set_median_mib": 132.5, "anon_median_mib": 129.0, "memory_peak_mib": 136.0, "oom_kill": 0},
                "nginx": {"working_set_median_mib": 3.0, "anon_median_mib": 2.0, "memory_peak_mib": 6.0, "oom_kill": 0},
            },
        },
        "prompt_warmup": {"prompt_warmup_delta_anon_mib": 162.4},
        "routes": {
            "daily_steady": {
                "GET /api/gpu/jobs": {"p95_ms": 48.2, "avg_response_bytes": 180000.0, "avg_decoded_items": 390.0, "errors": 0},
            }
        },
        "container_health": {svc: {"restart_count": 0} for svc in bench_run.SERVICES},
        "background_ticks": {"scheduler_tick": {"median_ms": 12.4}},
    }
    agg = bench_run.aggregate_runs([fake_run], label="Batch 0 (baseline)")
    summary = {
        "generated_at": "2026-12-13T03:00:00+00:00",
        "image": "colab-gpu-studio:bench-48cbfa2",
        "seed_db": "/tmp/studio-1x.db",
        "phases": ["cold", "daily"],
        "durations": bench_run.PROFILES["quick"],
        "aggregate": agg,
        "runs": [fake_run],
    }
    md = bench_run.render_markdown_report(summary)
    assert "Batch 0 (baseline)" in md
    assert "**780.5**" in md
    assert "+162.4" in md
    assert "bench-local-only" not in md
    assert "1girl" not in md


def test_oom_killed_container_is_reported_explicitly():
    oom_run = {
        "run_index": 1,
        "cold": {"total_working_set_median_mib": 800.0, "services": {}},
        "daily_steady": {
            "total_working_set_median_mib": 2.2,
            "services": {
                "nginx": {"working_set_median_mib": 2.2, "anon_median_mib": 1.6, "memory_peak_mib": 7.0, "oom_kill": 0},
            },
        },
        "prompt_warmup": {"prompt_warmup_delta_anon_mib": 125.0},
        "routes": {"daily_steady": {}},
        "container_health": {
            "api": {"running": False, "restart_count": 0, "oom_killed": True, "exit_code": 137},
            "worker": {"running": False, "restart_count": 0, "oom_killed": True, "exit_code": 137},
            "model-worker": {"running": False, "restart_count": 0, "oom_killed": True, "exit_code": 137},
            "watchdog": {"running": False, "restart_count": 0, "oom_killed": True, "exit_code": 137},
            "nginx": {"running": True, "restart_count": 0, "oom_killed": False, "exit_code": 0},
        },
    }
    agg = bench_run.aggregate_runs([oom_run], label="Batch 0 (10x OOM)")
    assert agg["services"]["api"]["oom_kills_total"] == 1
    md = bench_run.render_markdown_report({
        "generated_at": "2026-12-13T03:00:00+00:00",
        "image": "colab-gpu-studio:bench-48cbfa2",
        "seed_db": "/tmp/studio-10x.db",
        "phases": ["cold", "daily"],
        "durations": bench_run.PROFILES["quick"],
        "aggregate": agg,
        "runs": [oom_run],
    })
    assert "**OOM**" in md
    assert "| OOM |" in md

