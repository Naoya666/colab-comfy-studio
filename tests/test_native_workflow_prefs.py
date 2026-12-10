"""Tests for VPS-side native workflow categories, warmup hiding, favorites, and prep timestamps."""
from __future__ import annotations

from pathlib import Path

import pytest
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu import native, native_workflow_prefs
from app.gpu.repository import Repository
from app.main import app as studio_app
from app.studio_sessions import issue_studio_session
from starlette.testclient import TestClient


def _make_repo(tmp_path: Path) -> Repository:
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    return Repository(store)


def _auth_headers(store: Store) -> dict[str, str]:
    token, _ = issue_studio_session(store)
    return {"Authorization": f"Bearer {token}"}


def test_category_crud_rename_delete_and_isolation(tmp_path: Path):
    repo = _make_repo(tmp_path)

    # Add categories with case-insensitive dedupe.
    res = native_workflow_prefs.update_prefs(repo, "owner", {"add_category": "Anima"}, drive_account_id="acc-1")
    assert res["categories"] == ["Anima"]
    res = native_workflow_prefs.update_prefs(repo, "owner", {"add_category": "anima"}, drive_account_id="acc-1")
    assert res["categories"] == ["Anima"]
    res = native_workflow_prefs.update_prefs(repo, "owner", {"add_category": "Krea2"}, drive_account_id="acc-1")
    assert res["categories"] == ["Anima", "Krea2"]

    # Assign items across comfy and warmup sources.
    res = native_workflow_prefs.update_prefs(
        repo,
        "owner",
        {
            "items": [
                {"source": "comfy", "path": "Anima-Base.json", "category": "Anima", "favorite": True},
                {"source": "comfy", "path": "Anima-原始备份.json", "category": "Anima", "hidden": True},
                {"source": "warmup", "path": "krea-api.json", "category": "Krea2"},
            ]
        },
        drive_account_id="acc-1",
    )
    assert res["items"]["comfy:Anima-Base.json"]["category"] == "Anima"
    assert res["items"]["comfy:Anima-Base.json"]["favorite"] is True
    assert res["items"]["comfy:Anima-原始备份.json"]["hidden"] is True

    # Isolated per Drive account.
    other = native_workflow_prefs.load_prefs(repo, "owner", "acc-2")
    assert other["categories"] == []
    assert other["items"] == {}

    # Case-only rename is allowed; colliding rename is rejected.
    res = native_workflow_prefs.update_prefs(
        repo,
        "owner",
        {"rename_category": {"from": "Anima", "to": "ANIMA"}},
        drive_account_id="acc-1",
    )
    assert res["categories"] == ["ANIMA", "Krea2"]
    assert res["items"]["comfy:Anima-Base.json"]["category"] == "ANIMA"

    with pytest.raises(APIError) as exc_info:
        native_workflow_prefs.update_prefs(
            repo,
            "owner",
            {"rename_category": {"from": "ANIMA", "to": "krea2"}},
            drive_account_id="acc-1",
        )
    assert exc_info.value.status == 409

    # Deleting a category moves its workflows to uncategorized without losing hidden/favorite flags.
    res = native_workflow_prefs.update_prefs(
        repo, "owner", {"delete_category": "ANIMA"}, drive_account_id="acc-1"
    )
    assert res["categories"] == ["Krea2"]
    assert res["items"]["comfy:Anima-Base.json"]["category"] is None
    assert res["items"]["comfy:Anima-Base.json"]["favorite"] is True
    assert res["items"]["comfy:Anima-原始备份.json"]["category"] is None
    assert res["items"]["comfy:Anima-原始备份.json"]["hidden"] is True

    # Resetting all fields to defaults prunes the item record cleanly.
    res = native_workflow_prefs.update_prefs(
        repo,
        "owner",
        {"items": [{"source": "comfy", "path": "Anima-Base.json", "favorite": False}]},
        drive_account_id="acc-1",
    )
    assert "comfy:Anima-Base.json" not in res["items"]


def test_record_workflow_prepared_preserves_metadata_and_validates_inputs(tmp_path: Path):
    repo = _make_repo(tmp_path)
    native_workflow_prefs.update_prefs(
        repo,
        "owner",
        {
            "add_category": "Krea2",
            "items": [{"source": "comfy", "path": "Krea2-Turbo.json", "category": "Krea2", "favorite": True}],
        },
        drive_account_id="acc-1",
    )
    ts = native_workflow_prefs.record_workflow_prepared(
        repo, "owner", "comfy", "Krea2-Turbo.json", drive_account_id="acc-1", prepared_at=1795900123.4
    )
    assert ts == 1795900123.4

    prefs = native_workflow_prefs.load_prefs(repo, "owner", "acc-1")
    row = prefs["items"]["comfy:Krea2-Turbo.json"]
    assert row["category"] == "Krea2"
    assert row["favorite"] is True
    assert row["hidden"] is False
    assert row["last_prepared_at"] == 1795900123.4

    for bad_payload in [
        {"unknown_field": 1},
        {"add_category": "   "},
        {"items": [{"source": "archived", "path": "a.json"}]},
        {"items": [{"source": "comfy", "path": "../evil.json"}]},
        {"items": [{"source": "comfy", "path": "a.json", "hidden": "yes"}]},
    ]:
        with pytest.raises(APIError) as err:
            native_workflow_prefs.update_prefs(repo, "owner", bad_payload, drive_account_id="acc-1")
        assert err.value.status == 422


def test_http_routes_merge_prefs_and_record_last_prepared_at(tmp_path: Path, monkeypatch):
    repo = _make_repo(tmp_path)
    monkeypatch.setattr(settings, "studio_password", "test-workflow-prefs-password")
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-0123456789abcdef")
    monkeypatch.setattr(studio_app.state, "store", repo.store, raising=False)
    monkeypatch.setattr(studio_app.state, "repo", repo, raising=False)

    fake_lease = {
        "id": "lease-1",
        "owner_id": "owner",
        "native_ready": True,
        "native_drive_account_id": "acc-drive-1",
    }

    monkeypatch.setattr(native, "active_lease", lambda _repo, _owner: fake_lease)
    monkeypatch.setattr(native, "lease_storage", lambda _repo, _lease: {"model_storage_mode": "local"})
    monkeypatch.setattr(native, "backend_for", lambda _repo, _owner: ("https://colab.example.test", {}))
    monkeypatch.setattr(native, "begin_write", lambda *_a, **_kw: None)
    monkeypatch.setattr(native, "update_write", lambda *_a, **_kw: None)

    from app import native_model_api

    monkeypatch.setattr(native_model_api, "headers", lambda *_a, **_kw: {})

    prep_statuses: dict[str, dict] = {}
    job_seq = {"n": 0}

    async def fake_rpc(_client, method, _base, _auth, suffix, **_kw):
        assert method == "GET"
        if suffix.startswith("/workflows"):
            return {
                "workflows": [
                    {"source": "comfy", "path": "Krea2-Turbo.json", "size": 2048, "modified_at": 1795900000.0},
                    {"source": "comfy", "path": "Anima-原始备份.json", "size": 1024, "modified_at": 1795900050.0},
                ]
            }
        assert suffix.startswith("/prepare/")
        ident = suffix.removeprefix("/prepare/")
        return prep_statuses[ident]

    async def fake_start(_client, _base, _auth, _repo, _lease, _wf, _deps, **_kw):
        job_seq["n"] += 1
        return {"id": f"{job_seq['n']:032x}"}

    monkeypatch.setattr(native_model_api, "rpc", fake_rpc)
    monkeypatch.setattr(native_model_api, "start", fake_start)

    with TestClient(studio_app, base_url=settings.site_url) as client:
        # Unauthenticated rejected.
        assert client.get("/api/gpu/native/workflow-prefs").status_code == 401
        headers = _auth_headers(repo.store)

        # Create categories and update items via PATCH /workflow-prefs (works online too).
        patch_resp = client.patch(
            "/api/gpu/native/workflow-prefs",
            json={
                "add_category": "Krea2",
                "items": [
                    {"source": "comfy", "path": "Krea2-Turbo.json", "category": "Krea2", "favorite": True},
                    {"source": "comfy", "path": "Anima-原始备份.json", "hidden": True},
                ],
            },
            headers=headers,
        )
        assert patch_resp.status_code == 200
        patch_data = patch_resp.json()["data"]
        assert patch_data["categories"] == ["Krea2"]

        # GET /workflows merges VPS metadata into Colab workflow list.
        list_resp = client.get("/api/gpu/native/workflows", headers=headers)
        assert list_resp.status_code == 200
        payload = list_resp.json()["data"]
        assert payload["categories"] == ["Krea2"]
        assert payload["drive_account_id"] == "acc-drive-1"
        by_path = {w["path"]: w for w in payload["workflows"]}
        assert by_path["Krea2-Turbo.json"]["category"] == "Krea2"
        assert by_path["Krea2-Turbo.json"]["favorite"] is True
        assert by_path["Krea2-Turbo.json"]["hidden"] is False
        assert by_path["Krea2-Turbo.json"]["last_prepared_at"] is None
        assert by_path["Anima-原始备份.json"]["hidden"] is True

        # POST /model-preparation (202) does NOT prematurely record last_prepared_at while preparing or if failed.
        failed_resp = client.post(
            "/api/gpu/native/model-preparation",
            json={"workflow_ref": {"source": "comfy", "path": "Krea2-Turbo.json"}, "dependencies": []},
            headers=headers,
        )
        assert failed_resp.status_code == 202
        failed_id = failed_resp.json()["data"]["id"]

        list_pending = client.get("/api/gpu/native/workflows", headers=headers).json()["data"]
        assert {w["path"]: w for w in list_pending["workflows"]}["Krea2-Turbo.json"]["last_prepared_at"] is None

        prep_statuses[failed_id] = {"id": failed_id, "state": "preparing", "models": []}
        assert client.get(f"/api/gpu/native/model-preparation/{failed_id}", headers=headers).status_code == 200
        list_still_pending = client.get("/api/gpu/native/workflows", headers=headers).json()["data"]
        assert {w["path"]: w for w in list_still_pending["workflows"]}["Krea2-Turbo.json"]["last_prepared_at"] is None

        prep_statuses[failed_id] = {"id": failed_id, "state": "failed", "models": [{"state": "failed"}]}
        assert client.get(f"/api/gpu/native/model-preparation/{failed_id}", headers=headers).status_code == 200
        list_after_fail = client.get("/api/gpu/native/workflows", headers=headers).json()["data"]
        assert {w["path"]: w for w in list_after_fail["workflows"]}["Krea2-Turbo.json"]["last_prepared_at"] is None

        # Disk-limit partial completion also does NOT mark workflow as prepared.
        disk_resp = client.post(
            "/api/gpu/native/model-preparation",
            json={"workflow_ref": {"source": "comfy", "path": "Krea2-Turbo.json"}, "dependencies": []},
            headers=headers,
        )
        assert disk_resp.status_code == 202
        disk_id = disk_resp.json()["data"]["id"]
        prep_statuses[disk_id] = {"id": disk_id, "state": "partial_disk_limit", "partial_disk_limit": True, "models": []}
        assert client.get(f"/api/gpu/native/model-preparation/{disk_id}", headers=headers).status_code == 200
        list_after_disk = client.get("/api/gpu/native/workflows", headers=headers).json()["data"]
        assert {w["path"]: w for w in list_after_disk["workflows"]}["Krea2-Turbo.json"]["last_prepared_at"] is None

        # Only when preparation reaches terminal state == "ready" is last_prepared_at recorded.
        ok_resp = client.post(
            "/api/gpu/native/model-preparation",
            json={"workflow_ref": {"source": "comfy", "path": "Krea2-Turbo.json"}, "dependencies": []},
            headers=headers,
        )
        assert ok_resp.status_code == 202
        ok_id = ok_resp.json()["data"]["id"]
        prep_statuses[ok_id] = {"id": ok_id, "state": "ready", "models": []}
        assert client.get(f"/api/gpu/native/model-preparation/{ok_id}", headers=headers).status_code == 200

        list_after = client.get("/api/gpu/native/workflows", headers=headers).json()["data"]
        by_path_after = {w["path"]: w for w in list_after["workflows"]}
        assert isinstance(by_path_after["Krea2-Turbo.json"]["last_prepared_at"], float)
        assert by_path_after["Krea2-Turbo.json"]["last_prepared_at"] > 0

        # Workspace overview enrichment mirrors the exact same preferences.
        overview = native_workflow_prefs.enrich_workspace_overview(
            {
                "drive_account_id": "acc-drive-1",
                "workflows": {
                    "active": [
                        {"source": "comfy", "path": "Krea2-Turbo.json"},
                        {"source": "comfy", "path": "Anima-原始备份.json"},
                    ],
                    "warmup": [],
                    "archived": [],
                    "studio_published": [],
                },
            },
            repo,
            "owner",
        )
        assert overview["workflow_categories"] == ["Krea2"]
        ws_by_path = {w["path"]: w for w in overview["workflows"]["active"]}
        assert ws_by_path["Krea2-Turbo.json"]["category"] == "Krea2"
        assert ws_by_path["Krea2-Turbo.json"]["favorite"] is True
        assert ws_by_path["Anima-原始备份.json"]["hidden"] is True

        # update_prefs also accepts the {"comfy:<path>": {...}} dict format returned by prefs_get
        patched_dict = native_workflow_prefs.update_prefs(
            repo,
            "owner",
            {"items": {"comfy:Krea2-Turbo.json": {"display_name": "Krea2 Dict Patch", "favorite": False}}},
            drive_account_id="acc-drive-1",
        )
        assert patched_dict["items"]["comfy:Krea2-Turbo.json"]["display_name"] == "Krea2 Dict Patch"
        assert patched_dict["items"]["comfy:Krea2-Turbo.json"]["favorite"] is False
