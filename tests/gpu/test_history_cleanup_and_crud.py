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
