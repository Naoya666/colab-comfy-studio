from __future__ import annotations

import threading

from app.db import Store
from app.gpu.repository import Repository


def test_admission_lock_does_not_wait_on_dispatch_snapshot(tmp_path):
    """A scheduler/watchdog snapshot must not starve HTTP admission."""
    store = Store(f"sqlite:///{tmp_path / 'lock.db'}")
    held = threading.Event()
    release = threading.Event()

    def hold_dispatch_lock():
        with store.dispatch_lock() as acquired:
            assert acquired
            held.set()
            release.wait(2)

    worker = threading.Thread(target=hold_dispatch_lock)
    worker.start()
    assert held.wait(2)
    try:
        with store.admission_lock(timeout=0) as acquired:
            assert acquired
            repo = Repository(store)
            job, created = repo.create_job(
                "owner",
                {
                    "project_id": "project",
                    "workflow_key": "workflow",
                    "workflow_version": 1,
                    "model_id": "model",
                    "execution_policy": {"provider": "mock"},
                },
                "admission-under-snapshot",
            )
            assert created
            assert repo.get("jobs", job["id"], "owner")["state"] == "queued"
    finally:
        release.set()
        worker.join(2)


def test_admission_lock_still_serializes_admissions(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'lock.db'}")
    held = threading.Event()
    release = threading.Event()

    def hold_admission_lock():
        with store.admission_lock() as acquired:
            assert acquired
            held.set()
            release.wait(2)

    worker = threading.Thread(target=hold_admission_lock)
    worker.start()
    assert held.wait(2)
    try:
        with store.admission_lock(timeout=0) as acquired:
            assert not acquired
    finally:
        release.set()
        worker.join(2)
