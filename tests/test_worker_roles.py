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
    assert probe["heavy"]["app.gpu.model_library"] is True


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
