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
        "'app.gpu.scheduler_caption', 'app.gpu.model_library', 'app.gpu.drive_encryption_migration', "
        "'PIL', 'uvicorn', 'asyncssh', 'fastapi'"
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
    assert probe["heavy"]["app.gpu.drive_encryption_migration"] is False


def test_watchdog_idle_tick_avoids_heavy_scheduler_dependencies(tmp_path):
    """Batch 4c exit criterion: watchdog inspection avoids training/reverse/PIL/Uvicorn/FastAPI/AsyncSSH."""
    probe = _run_worker_probe(tmp_path, "watchdog")
    assert probe["heavy"]["app.gpu.scheduler"] is False
    assert probe["heavy"]["app.gpu.scheduler_train"] is False
    assert probe["heavy"]["app.gpu.scheduler_reverse"] is False
    assert probe["heavy"]["app.gpu.scheduler_caption"] is False
    assert probe["heavy"]["app.gpu.model_library"] is False
    assert probe["heavy"]["app.gpu.drive_encryption_migration"] is False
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


def test_watchdog_reclaims_stale_drive_encryption_migration_without_heavy_imports(tmp_path):
    """Commit 4c: watchdog reclaims expired running migration jobs to paused without importing heavy modules."""
    from datetime import datetime, timezone

    from app.db import DriveEncryptionItemRow, DriveEncryptionJobRow

    db_path = tmp_path / "watchdog-mig.db"
    data_dir = tmp_path / "watchdog-mig-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    store = Store(f"sqlite:///{db_path}")

    now_epoch = 1_800_000_000.0
    expired_dt = datetime.fromtimestamp(now_epoch - 30.0, tz=timezone.utc)
    fresh_dt = datetime.fromtimestamp(now_epoch + 60.0, tz=timezone.utc)
    created_dt = datetime.fromtimestamp(now_epoch - 120.0, tz=timezone.utc)

    with store.Session.begin() as session:
        session.add(
            DriveEncryptionJobRow(
                id="mjob_stale_1",
                owner_id="owner-1",
                account_id="acc-1",
                subdir="native-comfy",
                direction="encrypt",
                preview_id="mprev_1",
                idempotency_key="idem-stale-1",
                policy_version=1,
                target_key_id="a" * 32,
                state="running",
                progress_json={"in_progress_items": 1, "pending_items": 0},
                lease_token="stale-lease-tok",
                lease_until=expired_dt,
                created_at=created_dt,
                updated_at=created_dt,
            )
        )
        session.add(
            DriveEncryptionItemRow(
                id="mitm_stale_1",
                job_id="mjob_stale_1",
                category="output",
                old_file_id="old-1",
                plain_size=1024,
                checkpoint="staged",
                state="in_progress",
                created_at=created_dt,
                updated_at=created_dt,
            )
        )
        session.add(
            DriveEncryptionJobRow(
                id="mjob_fresh_1",
                owner_id="owner-1",
                account_id="acc-2",
                subdir="native-comfy",
                direction="encrypt",
                preview_id="mprev_2",
                idempotency_key="idem-fresh-1",
                policy_version=1,
                target_key_id="b" * 32,
                state="running",
                lease_token="fresh-lease-tok",
                lease_until=fresh_dt,
                created_at=created_dt,
                updated_at=created_dt,
            )
        )
    store.engine.dispose()

    # Run WatchdogScheduler in a fresh subprocess to guarantee zero heavy imports even during reclaim!
    env = dict(os.environ)
    env["DATABASE_URL"] = f"sqlite:///{db_path}"
    env["DATA_DIR"] = str(data_dir)
    env["PYTHONPATH"] = str(API_DIR)
    code = (
        "import json, sys\n"
        "from app.db import Store\n"
        "from app.gpu.repository import Repository\n"
        "from app.gpu.scheduler_watchdog import WatchdogScheduler\n"
        f"store = Store({f'sqlite:///{db_path}'!r})\n"
        f"wd = WatchdogScheduler(Repository(store), clock=lambda: {now_epoch!r})\n"
        "res = wd.watchdog()\n"
        "heavy = {k: (k in sys.modules) for k in ("
        "'app.gpu.scheduler', 'app.gpu.model_library', 'app.gpu.drive_encryption_migration', "
        "'PIL', 'uvicorn', 'asyncssh', 'fastapi'"
        ")}\n"
        "store.engine.dispose()\n"
        "print(json.dumps({'res': res, 'heavy': heavy}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["res"]["acquired"] is True
    assert out["res"]["recovered"] >= 1
    assert not any(out["heavy"].values()), out["heavy"]

    # Verify DB state: stale job paused with reset item & cleared lease; fresh job untouched
    verify_store = Store(f"sqlite:///{db_path}")
    with verify_store.Session() as session:
        stale_j = session.get(DriveEncryptionJobRow, "mjob_stale_1")
        stale_i = session.get(DriveEncryptionItemRow, "mitm_stale_1")
        fresh_j = session.get(DriveEncryptionJobRow, "mjob_fresh_1")
        assert stale_j is not None and stale_j.state == "paused"
        assert stale_j.lease_token is None and stale_j.lease_until is None
        assert (stale_j.progress_json or {}).get("pause_reason") == "LEASE_EXPIRED_RECOVERED"
        assert stale_i is not None and stale_i.state == "pending"
        assert stale_j.progress_json["in_progress_items"] == 0
        assert stale_j.progress_json["pending_items"] == 1
        assert fresh_j is not None and fresh_j.state == "running"
        assert fresh_j.lease_token == "fresh-lease-tok"
    verify_store.engine.dispose()


def test_worker_drive_encryption_migration_dispatch_concurrency_and_stopping(tmp_path, monkeypatch):
    """Commit 4c: worker runs queued migration at concurrency 1 and honors stopping flag cleanly."""
    from app import worker
    from app.db import DriveEncryptionJobRow, utcnow
    from app.gpu import drive_encryption_migration as dem

    store = Store(f"sqlite:///{tmp_path / 'worker-mig.db'}")
    now = utcnow()
    with store.Session.begin() as session:
        session.add(
            DriveEncryptionJobRow(
                id="mjob_q1",
                owner_id="owner-1",
                account_id="acc-1",
                subdir="native-comfy",
                direction="encrypt",
                preview_id="mprev_q1",
                idempotency_key="idem-q1",
                policy_version=1,
                target_key_id="a" * 32,
                state="queued",
                created_at=now,
                updated_at=now,
            )
        )

    called: list[tuple[str, bool]] = []
    real_run = dem.run_migration_job

    def _fake_run(repo_arg, job_id, *, stopping=None):
        called.append((job_id, bool(stopping and stopping())))
        return {"id": job_id, "state": "completed", "progress": {"completed_items": 1, "total_items": 1}}

    monkeypatch.setattr(dem, "run_migration_job", _fake_run)
    monkeypatch.setattr(worker, "running", True)
    assert worker._run_drive_encryption_migration(store) is True
    assert called == [("mjob_q1", False)]

    # When a job is already running, concurrency-1 gate prevents picking another job
    with store.Session.begin() as session:
        j = session.get(DriveEncryptionJobRow, "mjob_q1")
        assert j is not None
        j.state = "running"
        session.add(
            DriveEncryptionJobRow(
                id="mjob_q2",
                owner_id="owner-1",
                account_id="acc-2",
                subdir="native-comfy",
                direction="encrypt",
                preview_id="mprev_q2",
                idempotency_key="idem-q2",
                policy_version=1,
                target_key_id="b" * 32,
                state="queued",
                created_at=now,
                updated_at=now,
            )
        )
    called.clear()
    assert worker._run_drive_encryption_migration(store) is False
    assert called == []

    # Real run_migration_job short-circuits cleanly without claiming when stopping() is True
    with store.Session.begin() as session:
        j1 = session.get(DriveEncryptionJobRow, "mjob_q1")
        assert j1 is not None
        j1.state = "completed"
    res_stop = real_run(Repository(store), "mjob_q2", stopping=lambda: True)
    assert res_stop["state"] == "queued"
    store.engine.dispose()
