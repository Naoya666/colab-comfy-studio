from __future__ import annotations

import time
from datetime import datetime, timezone

from app.db import Store
from app.gpu import ccu
from app.gpu.repository import GpuInstanceUsageSegmentRow, Repository
from test_v020_instance_routes import FakeInstanceService, FakeRepo, _client


class _EventsInstanceService(FakeInstanceService):
    def __init__(self, instances, events_list=None):
        super().__init__(instances)
        self._events = events_list or []

    def events(self, owner, instance_id):
        return [ev for ev in self._events if ev.get("instance_id") == instance_id]


def test_inspector_returns_sanitized_snapshot_events_and_summary():
    row = {
        "id": "inst-1",
        "owner_id": "owner",
        "state": "retained_idle",
        "instance_pool": "creation",
        "gpu_reported": "NVIDIA A100-SXM4-40GB",
        "creation_runtime": {"workflow_key": "moss-t2i", "workflow_version": "1.0.0", "token": "leaked-secret"},
    }
    jobs = [
        {"id": "j1", "owner_id": "owner", "instance_id": "inst-1", "state": "completed", "output_asset_ids": ["a1", "a2"]},
        {"id": "j2", "owner_id": "owner", "instance_id": "inst-1", "state": "failed", "output_asset_ids": []},
    ]
    events = [
        {
            "id": "e1",
            "instance_id": "inst-1",
            "state": "ready",
            "message": "connected via https://runtime.example.com/path",
            "created_at": "2026-12-08T01:00:00Z",
            "connection_token": "should-be-stripped",
        },
        {
            "id": "e2",
            "instance_id": "inst-1",
            "state": "retained_idle",
            "message": "authorization=Bearer xyz",
            "created_at": "2026-12-08T02:00:00Z",
        },
    ]
    service = _EventsInstanceService({"inst-1": row}, events)
    repo = FakeRepo([row], jobs=jobs, events=events)
    with _client(service, repo) as client:
        resp = client.get("/api/gpu/instances/inst-1/inspector")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "no-store"
    data = resp.json()["data"]
    assert data["instance"]["id"] == "inst-1"
    assert "handle" not in data["instance"]
    assert "connection_token" not in data["instance"]
    assert data["runtime"]["pool"] == "creation"
    assert data["runtime"]["is_active"] is True
    assert data["runtime"]["creation_runtime"]["workflow_key"] == "moss-t2i"
    assert "token" not in data["runtime"]["creation_runtime"]
    assert data["billing"] == {"found": False}
    assert data["summary"] == {
        "total_jobs": 2,
        "completed_jobs": 1,
        "failed_jobs": 1,
        "running_jobs": 0,
        "total_artifacts": 2,
        "total_events": 2,
    }
    assert len(data["events"]) == 2
    # Sorted newest-first and sensitive messages redacted
    assert data["events"][0]["id"] == "e2"
    assert data["events"][0]["message"] == "[REDACTED]"
    assert data["events"][1]["id"] == "e1"
    assert "[REDACTED_URL]" in data["events"][1]["message"]
    assert "connection_token" not in data["events"][1]


def test_inspector_enforces_owner_isolation():
    other = {"id": "inst-other", "owner_id": "other-user", "state": "ready"}
    service = _EventsInstanceService({"inst-other": other})
    with _client(service, FakeRepo([other])) as client:
        resp = client.get("/api/gpu/instances/inst-other/inspector")
    assert resp.status_code == 404


def test_inspector_fetches_live_native_telemetry_and_degrades_gracefully(monkeypatch):
    row = {
        "id": "inst-native",
        "owner_id": "owner",
        "state": "ready",
        "instance_pool": "native",
        "gpu_reported": "NVIDIA A100-SXM4-40GB",
    }
    lease = {
        "id": "lease-1",
        "instance_id": "inst-native",
        "owner_id": "owner",
        "native_ready": True,
        "native_drive_sync": {
            "ok": True,
            "uploads_queued": 1,
            "uploads_in_progress": 0,
            "errored_files": 0,
            "completed_count": 7,
            "last_sync_at": 1700000123.0,
        },
    }
    monkeypatch.setattr("app.gpu.native.active_lease", lambda repo, owner: lease)
    monkeypatch.setattr("app.gpu.native_lease_rules.restart_active", lambda _lease: False)
    monkeypatch.setattr("app.gpu.native.lease_storage", lambda repo, _lease: {"model_storage_mode": "local", "cache_gb": 20})

    async def fake_fetch(repo, owner_id, target_lease, *, force_refresh=False, app=None):
        assert force_refresh is True
        return {
            "gpu_name": "NVIDIA A100-SXM4-40GB",
            "vram_total_bytes": 40 * 1024**3,
            "vram_used_bytes": 12 * 1024**3,
            "queue_running": 1,
            "queue_pending": 0,
            "busy": True,
            "connection_token": "never-expose",
        }

    monkeypatch.setattr("app.native_routes._fetch_native_telemetry", fake_fetch)
    service = _EventsInstanceService({"inst-native": row})
    with _client(service, FakeRepo([row])) as client:
        resp = client.get("/api/gpu/instances/inst-native/inspector?refresh_telemetry=true")
    assert resp.status_code == 200
    rt = resp.json()["data"]["runtime"]
    assert rt["is_native_live"] is True
    assert rt["native_ready"] is True
    assert rt["can_restart_native"] is True
    assert rt["native_storage_mode"] == "local"
    assert rt["native_drive_sync"]["completed_count"] == 7
    assert rt["native_drive_sync"]["uploads_queued"] == 1
    assert rt["telemetry"]["gpu_name"] == "NVIDIA A100-SXM4-40GB"
    assert rt["telemetry"]["queue_running"] == 1
    assert "connection_token" not in rt["telemetry"]

    # When telemetry fetch raises, endpoint still succeeds with telemetry=None
    async def failing_fetch(*args, **kwargs):
        raise RuntimeError("tunnel timeout")

    monkeypatch.setattr("app.native_routes._fetch_native_telemetry", failing_fetch)
    with _client(service, FakeRepo([row])) as client:
        resp2 = client.get("/api/gpu/instances/inst-native/inspector")
    assert resp2.status_code == 200
    assert resp2.json()["data"]["runtime"]["telemetry"] is None


def test_ccu_instance_session_summary_returns_billing_and_transfers(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'inspector.db'}")
    repo = Repository(store)
    owner = "owner"
    inst_id = "inst-bill-1"
    started = time.time() - 600.0
    now_dt = datetime.now(timezone.utc)
    seg_id = ccu._session_id(owner, inst_id)
    with store.db_lock(), store.Session() as session:
        session.add(
            GpuInstanceUsageSegmentRow(
                id=seg_id,
                owner_id=owner,
                project_id="proj-1",
                instance_id=inst_id,
                account_id="acc-1",
                state="open",
                version=1,
                created_at=now_dt,
                updated_at=now_dt,
                data={
                    "session_kind": "multi_domain",
                    "local_date": "2026-12-08",
                    "gpu_label": "A100",
                    "started_at": started,
                    "unit_rate": 0.2,
                    "actual_cu": 1.85,
                    "idle_cu": 0.45,
                    "attribution": "google_balance_ledger",
                    "domain_transfers": [
                        {"at": started + 300.0, "from_pool": "creation", "to_pool": "native"}
                    ],
                    "jobs": [
                        {"job_id": "job-1", "workflow_key": "moss-t2i", "state": "completed", "execution_seconds": 120.0, "actual_cu": 1.4}
                    ],
                },
            )
        )
        session.commit()

    summary = ccu.instance_session_summary(repo, owner, inst_id)
    assert summary["found"] is True
    assert summary["state"] == "open"
    assert summary["session_kind"] == "multi_domain"
    assert summary["actual_cu"] == 1.85
    assert summary["idle_cu"] == 0.45
    assert summary["rate_hourly"] == 12.0
    assert summary["elapsed_minutes"] is not None and summary["elapsed_minutes"] >= 9.9
    assert summary["estimated_cu"] is not None and summary["estimated_cu"] >= 1.9
    assert len(summary["domain_transfers"]) == 1
    assert summary["domain_transfers"][0]["to_pool"] == "native"
    assert summary["jobs"][0]["job_id"] == "job-1"
    assert summary["jobs"][0]["actual_cu"] == 1.4

    # Other owner cannot read this billing session
    assert ccu.instance_session_summary(repo, "other-owner", inst_id) == {"found": False}
