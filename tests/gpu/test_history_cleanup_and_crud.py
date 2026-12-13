import pytest
from app.common import current_user
from app.config import settings
from app.db import Store
from app.gpu.repository import Repository
from app.main import app
from app.storage import save_asset
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    app.state.store = Store("sqlite:///" + str(tmp_path / "ux.db"))
    app.dependency_overrides[current_user] = lambda: {"id": "owner", "role": "admin"}
    with TestClient(app) as session:
        yield session
    app.dependency_overrides.clear()


def test_job_history_clear_scopes_and_preserves_active_and_detail(client):
    repo = Repository(app.state.store)
    repo.create("jobs", "owner", {"state": "running", "provider": "colab"}, record_id="j-run")
    repo.create("jobs", "owner", {"state": "failed", "provider": "colab"}, record_id="j-fail")
    repo.create("jobs", "owner", {"state": "completed", "provider": "mock"}, record_id="j-mock")
    repo.create("jobs", "owner", {"state": "completed", "provider": "colab"}, record_id="j-done")

    # Clear only failed/cancelled
    res = client.post("/api/gpu/jobs/history/clear", json={"scope": "failed_cancelled"})
    assert res.status_code == 200
    assert res.json()["data"] == {"cleared": 1}
    ids = {j["id"] for j in client.get("/api/gpu/jobs").json()["data"]}
    assert ids == {"j-run", "j-mock", "j-done"}

    # Detail & include_cleared still return cleared jobs
    assert client.get("/api/gpu/jobs/j-fail").status_code == 200
    all_ids = {j["id"] for j in client.get("/api/gpu/jobs?include_cleared=true").json()["data"]}
    assert "j-fail" in all_ids

    # Clear mock
    res = client.post("/api/gpu/jobs/history/clear", json={"scope": "mock"})
    assert res.json()["data"] == {"cleared": 1}
    ids = {j["id"] for j in client.get("/api/gpu/jobs").json()["data"]}
    assert ids == {"j-run", "j-done"}

    # Clear all terminal leaves active running job intact
    res = client.post("/api/gpu/jobs/history/clear", json={"scope": "all_terminal"})
    assert res.json()["data"] == {"cleared": 1}
    ids = {j["id"] for j in client.get("/api/gpu/jobs").json()["data"]}
    assert ids == {"j-run"}


def test_projects_routes_are_removed(client):
    assert client.get("/api/gpu/projects").status_code == 404
    assert client.post("/api/gpu/projects", json={"title": "Demo"}).status_code in {404, 405}


def test_gallery_batch_enrichment_and_batch_delete_assets(client):
    repo = Repository(app.state.store)
    repo.create(
        "jobs",
        "owner",
        {"state": "completed", "batch_id": "batch-xyz", "workflow_key": "flux-dev", "provider": "colab"},
        record_id="job-1",
    )
    # 1x1 valid PNG
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(10, 20, 30)).save(buf, format="PNG")
    png = buf.getvalue()
    a1 = save_asset(app.state.store, "owner", None, png, "one.png", source_job_id="job-1")
    a2 = save_asset(app.state.store, "owner", None, png, "two.png", source_job_id="job-1")

    gallery = client.get("/api/gpu/gallery").json()["data"]
    assert len(gallery) == 2
    assert all(item["batch_id"] == "batch-xyz" for item in gallery)
    assert all(item["workflow_key"] == "flux-dev" for item in gallery)

    res = client.post("/api/assets/batch-delete", json={"asset_ids": [a1["id"], a2["id"]]})
    assert res.status_code == 200
    assert res.json()["data"]["deleted"] == 2
    assert client.get("/api/gpu/gallery").json()["data"] == []


def test_overview_and_history_routes_contract_isolation_and_no_full_list(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from app.gpu.repository import GpuJobRow
    from sqlalchemy import update

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    app.state.store = Store("sqlite:///" + str(tmp_path / "overview.db"))
    active_user = {"id": "owner", "role": "admin"}
    app.dependency_overrides[current_user] = lambda: active_user

    with TestClient(app) as client:
        repo = app.state.repo
        # Seed 25 active user jobs + 2 active system jobs + 5 same-timestamp completed jobs + 1 cleared job
        for i in range(25):
            repo.create(
                "jobs",
                "owner",
                {
                    "state": "running",
                    "workflow_key": "txt2img/sdxl",
                    "provider": "colab",
                    "progress": 0.4,
                    "snapshot": {"graph": {"1": {"secret": "hidden"}}},
                    "request_body": {"prompt": "hidden-prompt"},
                    "params": {"prompt": "hidden-prompt"},
                },
                record_id=f"j-act-{i:02d}",
            )
        for i in range(2):
            repo.create(
                "jobs",
                "owner",
                {"state": "running", "workflow_key": "system/native-comfy", "snapshot": {"native_comfy": True}},
                record_id=f"j-sys-{i:02d}",
            )
        tie_dt = datetime(2026, 12, 13, 1, 0, 0, 123456, tzinfo=timezone.utc)
        tie_ids = [f"j-tie-{i:02d}" for i in range(5)]
        for jid in tie_ids:
            repo.create("jobs", "owner", {"state": "completed", "workflow_key": "txt2img/sdxl"}, record_id=jid)
        with app.state.store.Session.begin() as s:
            s.execute(update(GpuJobRow).where(GpuJobRow.id.in_(tie_ids)).values(created_at=tie_dt, updated_at=tie_dt))
        repo.create(
            "jobs",
            "owner",
            {"state": "failed_final", "workflow_key": "txt2img/sdxl", "history_cleared_at": 1700000000.0},
            record_id="j-cleared",
        )
        # Seed 22 active instances (including releasing/quarantined/cleanup_pending/unknown) + 3 deleted + 1 cleared
        special_states = ["releasing", "quarantined", "cleanup_pending", "unknown"]
        for i in range(22):
            st_name = special_states[i] if i < len(special_states) else "ready"
            repo.create(
                "instances",
                "owner",
                {
                    "state": st_name,
                    "instance_pool": "native",
                    "account_id": "acc-1",
                    "handle": {"access_token": "top-secret"},
                    "transfer_history": [{"huge": "blob"}],
                },
                record_id=f"i-act-{i:02d}",
            )
        for i in range(3):
            repo.create("instances", "owner", {"state": "deleted", "account_id": "acc-1"}, record_id=f"i-del-{i:02d}")
        repo.create(
            "instances",
            "owner",
            {"state": "deleted", "account_id": "acc-1", "history_cleared_at": 1700000000.0},
            record_id="i-cleared",
        )
        # Secondary tenant data
        repo.create("jobs", "other-user", {"state": "running", "workflow_key": "txt2img/other"}, record_id="j-other")
        repo.create("instances", "other-user", {"state": "ready", "account_id": "acc-other"}, record_id="i-other")

        # Spy on Repository.list: hot routes MUST NEVER call full Repository.list
        list_calls: list[tuple[str, str | None]] = []
        orig_list = Repository.list

        def guarded_list(self, kind, owner_id=None, project_id=None, *, include_deleted=False):
            list_calls.append((kind, owner_id))
            return orig_list(self, kind, owner_id, project_id, include_deleted=include_deleted)

        monkeypatch.setattr(Repository, "list", guarded_list)

        # 1. GET /api/gpu/overview
        ov_res = client.get("/api/gpu/overview")
        assert ov_res.status_code == 200
        ov = ov_res.json()["data"]
        assert ov["active_jobs_total"] == 27
        assert ov["active_jobs_count"] == 25
        assert ov["has_active_jobs"] is True
        assert ov["active_instances_count"] == 22
        assert ov["has_active_instances"] is True
        assert ov["native_ready"] is True
        assert len(ov["recent_jobs"]) == 20
        assert len(ov["recent_instances"]) == 20
        assert list_calls == []
        for job_item in ov["recent_jobs"]:
            for forbidden in ("snapshot", "request_body", "params", "resolved_params", "data"):
                assert forbidden not in job_item
        for inst_item in ov["recent_instances"]:
            for forbidden in ("handle", "transfer_history", "access_token", "data"):
                assert forbidden not in inst_item

        # 2. GET /api/gpu/history/jobs — active_only pagination across >20 items + system filter + 400 errors
        active_ids: list[str] = []
        cursor = None
        while True:
            r = client.get("/api/gpu/history/jobs", params={"active_only": "true", "limit": 20, **({"cursor": cursor} if cursor else {})})
            assert r.status_code == 200
            body = r.json()["data"]
            active_ids.extend(item["id"] for item in body["items"])
            cursor = body["next_cursor"]
            if cursor is None:
                break
        assert len(active_ids) == 27 and len(set(active_ids)) == 27
        assert list_calls == []

        # Tie-timestamp page walk on completed jobs
        tie_walk: list[str] = []
        cursor = None
        while True:
            r = client.get("/api/gpu/history/jobs", params={"state": "completed", "limit": 2, **({"cursor": cursor} if cursor else {})})
            assert r.status_code == 200
            body = r.json()["data"]
            tie_walk.extend(item["id"] for item in body["items"])
            cursor = body["next_cursor"]
            if cursor is None:
                break
        assert tie_walk == sorted(tie_ids, reverse=True)

        # Invalid cursor / filter mismatch / out-of-range limit -> HTTP 400
        p1 = client.get("/api/gpu/history/jobs", params={"limit": 5}).json()["data"]
        assert client.get("/api/gpu/history/jobs", params={"cursor": "bad-cursor!!!"}).status_code == 400
        assert client.get("/api/gpu/history/jobs", params={"cursor": p1["next_cursor"], "system": "exclude"}).status_code == 400
        assert client.get("/api/gpu/history/jobs", params={"limit": 101}).status_code == 400
        assert client.get("/api/gpu/history/jobs", params={"limit": 0}).status_code == 400
        assert client.get("/api/gpu/history/jobs", params={"system": "invalid"}).status_code == 400
        assert client.get("/api/gpu/overview", params={"recent_limit": 21}).status_code == 400

        # 3. GET /api/gpu/history/instances
        ip1_res = client.get("/api/gpu/history/instances", params={"limit": 20})
        assert ip1_res.status_code == 200
        ip1 = ip1_res.json()["data"]
        assert len(ip1["items"]) == 20
        assert ip1["next_cursor"] is not None
        ip2_res = client.get("/api/gpu/history/instances", params={"limit": 20, "cursor": ip1["next_cursor"]})
        assert ip2_res.status_code == 200
        ip2 = ip2_res.json()["data"]
        assert len(ip2["items"]) == 5  # 25 total visible (22 active + 3 deleted, 1 cleared hidden)
        assert ip2["next_cursor"] is None
        assert set(x["id"] for x in ip1["items"]).isdisjoint(x["id"] for x in ip2["items"])
        assert "i-cleared" not in {x["id"] for x in ip1["items"] + ip2["items"]}
        assert client.get("/api/gpu/history/instances", params={"cursor": "bad!!!"}).status_code == 400
        assert client.get("/api/gpu/history/instances", params={"cursor": ip1["next_cursor"], "state": "deleted"}).status_code == 400
        assert list_calls == []

        # 4. Multi-user isolation: switch user to other-user
        active_user["id"] = "other-user"
        other_ov = client.get("/api/gpu/overview").json()["data"]
        assert other_ov["active_jobs_total"] == 1
        assert other_ov["active_instances_count"] == 1
        assert [j["id"] for j in other_ov["recent_jobs"]] == ["j-other"]
        assert [i["id"] for i in other_ov["recent_instances"]] == ["i-other"]
        # Passing owner's cursor as other-user never returns owner's rows
        cross_res = client.get("/api/gpu/history/jobs", params={"cursor": p1["next_cursor"], "limit": 5})
        assert cross_res.status_code == 200
        assert all(item["id"] == "j-other" for item in cross_res.json()["data"]["items"])
        assert list_calls == []

        # 5. Legacy routes remain backward-compatible
        active_user["id"] = "owner"
        assert client.get("/api/gpu/jobs").status_code == 200
        assert client.get("/api/jobs").status_code == 200
        assert client.get("/api/gpu/instances").status_code == 200
        assert client.get("/api/gpu/usage").status_code == 200

    app.dependency_overrides.clear()


def test_overview_usage_matches_full_usage_without_scanning_history(tmp_path, monkeypatch):
    from app.gpu import ccu

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    app.state.store = Store("sqlite:///" + str(tmp_path / "usage-overview.db"))
    app.dependency_overrides[current_user] = lambda: {"id": "owner", "role": "admin"}

    with TestClient(app) as client:
        repo = app.state.repo
        repo.create("accounts", "owner", {"account_id": "acc-1", "alias": "Main", "enabled": True}, record_id="acc-1")
        now = 1797129600.0
        today_str = ccu.local_date(now)
        # Seed ledger rows across today and prior days
        repo.create(
            "ccu_ledger",
            "owner",
            {"account_id": "acc-1", "local_date": today_str, "state": "spend", "delta_spent": 1.25, "sampled_at": now},
        )
        repo.create(
            "ccu_ledger",
            "owner",
            {"account_id": "acc-1", "local_date": "2026-12-01", "state": "spend", "delta_spent": 9.5, "sampled_at": now - 12 * 86400},
        )
        # Seed legacy gpu_usage row
        repo.create("usage", "owner", {"job_id": "j1", "units_actual": 3.0, "provider": "colab"})
        monkeypatch.setattr(ccu.time, "time", lambda: now)

        full_usage = client.get("/api/gpu/usage").json()["data"]

        # Verify /api/gpu/overview/usage does NOT call Repository.list on historical tables
        scanned_history: list[str] = []
        orig_list = Repository.list

        def spy_list(self, kind, owner_id=None, project_id=None, *, include_deleted=False):
            if kind in {"jobs", "instances", "leases", "usage", "events", "ccu_ledger"}:
                scanned_history.append(kind)
            return orig_list(self, kind, owner_id, project_id, include_deleted=include_deleted)

        monkeypatch.setattr(Repository, "list", spy_list)

        ov_res = client.get("/api/gpu/overview/usage")
        assert ov_res.status_code == 200
        ov = ov_res.json()["data"]
        assert scanned_history == []
        assert ov["timezone"] == full_usage["timezone"]
        assert ov["local_date"] == full_usage["local_date"]
        assert ov["today_actual_cu"] == full_usage["today_actual_cu"] == 1.25
        assert ov["active_runtimes"] == full_usage["active_runtimes"]
        assert ov["guard"] == full_usage["guard"]
        assert ov["ccu"] == full_usage["ccu"]
        assert len(ov["accounts"]) == len(full_usage["accounts"])
        for a_ov, a_full in zip(ov["accounts"], full_usage["accounts"], strict=True):
            assert a_ov["account_id"] == a_full["account_id"]
            assert a_ov["today_actual_cu"] == a_full["today_actual_cu"] == 1.25
            assert a_ov["balance"] == a_full["balance"]
            assert a_ov["sampled_at"] == a_full["sampled_at"]
            assert a_ov["below_floor"] == a_full["below_floor"]
        # Lightweight payload must omit heavy historical ledgers & sessions
        for omitted in ("ledger", "daily_history", "recent_sessions", "active_sessions"):
            assert omitted not in ov

    app.dependency_overrides.clear()
