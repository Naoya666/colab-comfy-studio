"""Role-based lazy import and lifecycle tests for app.worker (Batch 4b / 4c)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from app.db import Store
from app.gpu.model_library import transfer_directory, transfer_tick
from app.gpu.repository import Repository

REPO_ROOT = Path(__file__).resolve().parents[1]
API_DIR = REPO_ROOT / "api"


def _run_worker_probe(tmp_path: Path, mode: str) -> dict:
    db_path = tmp_path / f"{mode}.db"
    data_dir = tmp_path / f"{mode}-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["DATABASE_URL"] = f"sqlite:///{db_path}"
    env["DATA_DIR"] = str(data_dir)
    env["PYTHONPATH"] = str(API_DIR)
    code = (
        "import json, sys\n"
        "from app import worker\n"
        f"worker.main([{mode!r}, '--once'])\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('app.gpu.'))\n"
        "heavy = {k: (k in sys.modules) for k in ("
        "'app.gpu.scheduler', 'app.gpu.scheduler_train', 'app.gpu.scheduler_reverse', "
        "'app.gpu.scheduler_caption', 'app.gpu.model_library', 'PIL', 'uvicorn', 'asyncssh', 'fastapi'"
        ")}\n"
        "print(json.dumps({'loaded': loaded, 'heavy': heavy}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    # The worker logs go to stderr; JSON payload is on stdout.
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_model_worker_empty_queue_does_not_import_scheduler(tmp_path):
    """Batch 4b exit criterion: model-worker skips importing and constructing Scheduler."""
    probe = _run_worker_probe(tmp_path, "model-worker")
    assert probe["heavy"]["app.gpu.scheduler"] is False
    assert probe["heavy"]["app.gpu.scheduler_train"] is False
    assert probe["heavy"]["app.gpu.scheduler_reverse"] is False
    assert probe["heavy"]["app.gpu.scheduler_caption"] is False
    assert probe["heavy"]["PIL"] is False
    assert probe["heavy"]["uvicorn"] is False
    assert probe["heavy"]["asyncssh"] is False
    assert probe["heavy"]["fastapi"] is False
    assert probe["heavy"]["app.gpu.model_library"] is True


def test_watchdog_idle_tick_avoids_heavy_scheduler_dependencies(tmp_path):
    """Batch 4c exit criterion: watchdog inspection avoids training/reverse/PIL/Uvicorn/FastAPI/AsyncSSH."""
    probe = _run_worker_probe(tmp_path, "watchdog")
    assert probe["heavy"]["app.gpu.scheduler"] is False
    assert probe["heavy"]["app.gpu.scheduler_train"] is False
    assert probe["heavy"]["app.gpu.scheduler_reverse"] is False
    assert probe["heavy"]["app.gpu.scheduler_caption"] is False
    assert probe["heavy"]["app.gpu.model_library"] is False
    assert probe["heavy"]["PIL"] is False
    assert probe["heavy"]["uvicorn"] is False
    assert probe["heavy"]["asyncssh"] is False
    assert probe["heavy"]["fastapi"] is False


def test_watchdog_independently_recovers_stuck_job_and_orphan_lease_when_main_worker_stalled(tmp_path):
    """When the main worker is stalled, WatchdogScheduler independently cleans up expired jobs & orphan leases."""
    from app.gpu.compute import GpuConfig
    from app.gpu.scheduler_watchdog import WatchdogScheduler

    store = Store(f"sqlite:///{tmp_path / 'watchdog-stalled.db'}")
    repo = Repository(store)
    now = 2000.0
    deleted_handles: list[dict] = []

    class FakeProvider:
        def inspect(self, handle):
            return {"deleted": False, "ready": True}

        def delete(self, handle):
            deleted_handles.append(dict(handle))
            return {"deleted": True}

    # Seed an active job in cleanup_pending whose main-worker claim expired (simulating stalled worker)
    repo.create(
        "jobs",
        "owner-1",
        {
            "state": "cleanup_pending",
            "provider": "mock",
            "requested_outcome": "failed",
            "claim_token": "stalled-worker-claim",
            "claim_until": now - 60.0,
            "deadline_epoch": now - 120.0,
            "lease_id": "lease-stalled",
        },
        record_id="job-stalled",
    )
    repo.create(
        "leases",
        "owner-1",
        {
            "state": "cleanup_pending",
            "provider": "mock",
            "owner_job_id": "job-stalled",
            "runtime_id": "rt-stalled",
            "request_id": "req-stalled",
            "handle": {
                "runtime_id": "rt-stalled",
                "request_id": "req-stalled",
                "job_id": "job-stalled",
                "owner_job_id": "job-stalled",
                "mock": True,
            },
            "deadline_epoch": now - 120.0,
            "create_attempts": 1,
        },
        record_id="lease-stalled",
    )

    watchdog = WatchdogScheduler(
        repo,
        provider_factory=lambda _job: FakeProvider(),
        clock=lambda: now,
        config=GpuConfig(),
    )
    result = watchdog.watchdog()
    assert result["acquired"] is True
    assert result["recovered"] >= 1
    assert repo.get("leases", "lease-stalled", "owner-1")["state"] == "deleted"
    assert repo.get("jobs", "job-stalled", "owner-1")["state"] == "failed"
    assert len(deleted_handles) == 1


def test_watchdog_lease_lookup_avoids_full_lease_scan(tmp_path, monkeypatch):
    """Unbound queued jobs must look up leases by owner_job_id in SQL rather than decoding all leases."""
    from app.gpu.compute import GpuConfig
    from app.gpu.scheduler_watchdog import WatchdogScheduler

    store = Store(f"sqlite:///{tmp_path / 'lease-lookup.db'}")
    repo = Repository(store)
    repo.create("jobs", "owner-1", {"state": "queued", "provider": "mock"}, record_id="job-queued-1")
    repo.create(
        "leases",
        "owner-1",
        {"state": "deleted", "owner_job_id": "job-old", "provider": "mock"},
        record_id="lease-old-1",
    )

    orig_list = repo.list

    def guarded_list(kind, *args, **kwargs):
        if kind == "leases":
            raise AssertionError("watchdog hot path must not call repo.list('leases')")
        return orig_list(kind, *args, **kwargs)

    monkeypatch.setattr(repo, "list", guarded_list)
    watchdog = WatchdogScheduler(repo, config=GpuConfig())
    result = watchdog.watchdog()
    assert result["acquired"] is True
    assert watchdog._lease({"id": "job-queued-1", "owner_id": "owner-1"}) is None
    # Matching lease is still found via SQL JSON filter
    repo.create(
        "leases",
        "owner-1",
        {"state": "active", "owner_job_id": "job-queued-1", "attempt_id": "att-1", "provider": "mock"},
        record_id="lease-match-1",
    )
    found = watchdog._lease({"id": "job-queued-1", "owner_id": "owner-1", "attempt_id": "att-1"})
    assert found is not None and found["id"] == "lease-match-1"
    store.engine.dispose()


def test_model_worker_preserves_scratch_cleanup_and_stop_flag(tmp_path, monkeypatch):
    """Ensure model-worker retains scratch dir cleanup and stopping hook without Scheduler."""
    scratch_root = tmp_path / "model-scratch"
    monkeypatch.setenv("MODEL_LIBRARY_SCRATCH", str(scratch_root))
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    store = Store(f"sqlite:///{tmp_path / 'model-worker.db'}")
    repo = Repository(store)
    task = repo.create(
        "model_downloads",
        "owner-1",
        {"state": "cancelled", "model_id": "m-1"},
        record_id="dl-cancelled-1",
    )
    stale_dir = transfer_directory(task["id"])
    stale_dir.mkdir(parents=True, exist_ok=True)
    (stale_dir / "part.bin").write_bytes(b"stale")
    assert stale_dir.is_dir()

    # Stopping flag short-circuits cleanly without touching scratch
    assert transfer_tick(repo, stopping=lambda: True) == {"advanced": False}
    assert stale_dir.is_dir()

    # Normal empty-queue tick cleans up cancelled scratch directory
    assert transfer_tick(repo, stopping=lambda: False) == {"advanced": False}
    assert not stale_dir.exists()
