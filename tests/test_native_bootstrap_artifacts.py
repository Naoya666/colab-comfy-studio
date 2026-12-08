import asyncio
import hashlib
import json
from pathlib import Path

from app.config import settings
from app.db import Store
from app.gpu.artifacts import LocalArtifactStore
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app import native_model_api


def test_scheduler_accepts_completed_artifact_manifest_for_native_bootstrap(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    owner_id = "owner"
    execution_id = "exec-native-001"

    art_store = LocalArtifactStore(tmp_path / "assets" / "artifacts")
    payload = json.dumps({"native_ready": True}).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    begun = art_store.begin(owner_id, execution_id, "native-ready.json", "application/json", len(payload), digest)
    art_store.append(begun["artifact_id"], owner_id, execution_id, 0, payload)
    verified = art_store.verify(begun["artifact_id"], owner_id, execution_id)

    inst = repo.create(
        "instances",
        owner_id,
        {
            "state": "busy",
            "provider": "colab",
            "instance_pool": "native",
        },
    )
    lease = repo.create(
        "leases",
        owner_id,
        {
            "state": "active",
            "provider": "colab",
            "deadline_epoch": 9999999999.0,
            "native_ready": True,
            "instance_id": inst["id"],
        },
    )
    job = repo.create(
        "jobs",
        owner_id,
        {
            "state": "running",
            "provider": "colab",
            "workflow_key": "system/native-comfy",
            "execution_id": execution_id,
            "lease_id": lease["id"],
            "instance_id": inst["id"],
            "snapshot": {"native_comfy": True},
        },
    )
    repo.update("leases", lease["id"], {"owner_job_id": job["id"]}, owner_id)

    class _FakeExecutor:
        def poll(self, handle, executor_job):
            return {
                "state": "completed",
                "execution_id": execution_id,
                "outputs": [],
                "artifacts": [verified],
                "timings": {"comfy_start": 12.3},
            }

    sched = Scheduler(repo, executor_factory=lambda _j: _FakeExecutor())
    monkeypatch.setattr("app.gpu.native.probe_ready", lambda *_a, **_kw: type("R", (), {"status": "ready", "error_code": None})())
    monkeypatch.setattr("app.telegram_notify.notify_native_lifecycle", lambda *_a, **_kw: None)

    updated = sched._run(job)
    assert updated["state"] == "uploading", (updated.get("error_code"), updated.get("error_message"))
    assert updated.get("error_code") is None
    assert len(updated["outputs"]) == 1
    assert updated["outputs"][0]["filename"] == "native-ready.json"

    uploaded = sched._upload(updated)
    assert uploaded["state"] in {"cleaning_up", "completed"}
    assert uploaded.get("error_code") is None


def test_native_model_api_start_uses_extended_timeout(monkeypatch):
    seen = {}

    async def _fake_rpc(client, method, base, auth, suffix, *, body=None, timeout=20):
        seen["method"] = method
        seen["suffix"] = suffix
        seen["timeout"] = timeout
        return {"id": "prep-1"}

    monkeypatch.setattr(native_model_api, "runtime_context", lambda repo, lease: {"catalog": []})
    monkeypatch.setattr(native_model_api, "rpc", _fake_rpc)

    res = asyncio.run(
        native_model_api.start(None, "http://127.0.0.1:8188", {}, None, {}, {"prompt": {}}, [], visual=False)
    )
    assert res == {"id": "prep-1"}
    assert seen["method"] == "POST"
    assert seen["suffix"] == "/prepare"
    assert seen["timeout"] == 45
