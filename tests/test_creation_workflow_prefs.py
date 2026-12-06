"""Tests for Creation Mode workflow organization prefs, auto-covers, and API endpoints."""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu import creation_workflow_prefs
from app.gpu.repository import Repository
from app.main import app as studio_app
from app.storage import save_asset
from app.studio_sessions import issue_studio_session
from PIL import Image
from starlette.testclient import TestClient


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(120, 180, 240)).save(buf, format="PNG")
    return buf.getvalue()


_PNG_1X1 = _make_png_bytes()


def _make_repo(tmp_path: Path) -> Repository:
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    return Repository(store)


def _auth_headers(store: Store) -> dict[str, str]:
    token, _ = issue_studio_session(store)
    return {"Authorization": f"Bearer {token}"}


def test_family_crud_rename_reorder_delete_and_item_pruning(tmp_path: Path):
    repo = _make_repo(tmp_path)

    initial = creation_workflow_prefs.load_prefs(repo, "owner")
    assert "Krea2" in initial["families"]
    assert "MOSS" in initial["families"]
    assert "超分修复" in initial["families"]

    # Add with case-insensitive dedupe
    res = creation_workflow_prefs.update_prefs(repo, "owner", {"add_family": "WanVideo"})
    assert "WanVideo" in res["families"]
    count_before = len(res["families"])
    res = creation_workflow_prefs.update_prefs(repo, "owner", {"add_family": "wanvideo"})
    assert len(res["families"]) == count_before

    # Assign item metadata
    res = creation_workflow_prefs.update_prefs(
        repo,
        "owner",
        {
            "items": [
                {
                    "workflow_key": "krea2-dasiwa-t2i",
                    "family": "Krea2",
                    "favorite": True,
                    "hidden": False,
                    "display_title": "日系光影插画",
                    "short_note": "柔和黄昏氛围",
                },
                {
                    "workflow_key": "st-api-only-wf",
                    "family": "WanVideo",
                    "hidden": True,
                },
            ]
        },
    )
    assert res["items"]["krea2-dasiwa-t2i"]["family"] == "Krea2"
    assert res["items"]["krea2-dasiwa-t2i"]["favorite"] is True
    assert res["items"]["krea2-dasiwa-t2i"]["display_title"] == "日系光影插画"
    assert res["items"]["krea2-dasiwa-t2i"]["short_note"] == "柔和黄昏氛围"
    assert res["items"]["st-api-only-wf"]["hidden"] is True

    # Rename propagates to items; colliding rename fails with 409
    res = creation_workflow_prefs.update_prefs(
        repo, "owner", {"rename_family": {"from": "WanVideo", "to": "Wan2.1"}}
    )
    assert "Wan2.1" in res["families"]
    assert "WanVideo" not in res["families"]
    assert res["items"]["st-api-only-wf"]["family"] == "Wan2.1"

    with pytest.raises(APIError) as exc_info:
        creation_workflow_prefs.update_prefs(
            repo, "owner", {"rename_family": {"from": "Wan2.1", "to": "krea2"}}
        )
    assert exc_info.value.status == 409

    # Reorder families
    res = creation_workflow_prefs.update_prefs(
        repo, "owner", {"reorder_families": ["MOSS", "Krea2"]}
    )
    assert res["families"][:2] == ["MOSS", "Krea2"]

    # Delete family preserves hidden flag on workflow
    res = creation_workflow_prefs.update_prefs(repo, "owner", {"delete_family": "Wan2.1"})
    assert "Wan2.1" not in res["families"]
    assert res["items"]["st-api-only-wf"]["family"] is None
    assert res["items"]["st-api-only-wf"]["hidden"] is True

    # Resetting all fields to defaults prunes the item cleanly
    res = creation_workflow_prefs.update_prefs(
        repo, "owner", {"items": [{"workflow_key": "st-api-only-wf", "hidden": False}]}
    )
    assert "st-api-only-wf" not in res["items"]


def test_auto_covers_prefer_favorited_output_and_cover_disable_semantics(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    repo = _make_repo(tmp_path)
    store = repo.store

    proj = store.create("projects", "owner", {"title": "Default"})
    j1, _ = repo.create_job(
        "owner",
        {
            "project_id": proj["id"],
            "model_id": "krea2",
            "workflow_key": "krea2-dasiwa-t2i",
            "workflow_version": "1.0.0",
            "execution_policy": {"provider": "colab"},
        },
        idempotency_key="job-1",
    )
    j2, _ = repo.create_job(
        "owner",
        {
            "project_id": proj["id"],
            "model_id": "krea2",
            "workflow_key": "krea2-dasiwa-t2i",
            "workflow_version": "1.0.0",
            "execution_policy": {"provider": "colab"},
        },
        idempotency_key="job-2",
    )
    j_mock, _ = repo.create_job(
        "owner",
        {
            "project_id": proj["id"],
            "model_id": "krea2",
            "workflow_key": "krea2-dasiwa-t2i",
            "workflow_version": "1.0.0",
            "execution_policy": {"provider": "mock"},
        },
        idempotency_key="job-mock",
    )

    a1 = save_asset(store, "owner", proj["id"], _PNG_1X1, "first.png", source_job_id=j1["id"])
    a2 = save_asset(store, "owner", proj["id"], _PNG_1X1, "second.png", source_job_id=j2["id"])
    # Mock output on a real workflow should be ignored even if newer
    save_asset(store, "owner", proj["id"], _PNG_1X1, "mock.png", source_job_id=j_mock["id"])

    # Without favorites, latest output wins (a2)
    enriched = creation_workflow_prefs.load_prefs_enriched(repo, "owner")
    assert enriched["auto_covers"]["krea2-dasiwa-t2i"] == a2["id"]

    # Favoriting older output a1 makes it win over newer a2
    store.update("assets", a1["id"], {"favorite": True}, "owner")
    enriched = creation_workflow_prefs.load_prefs_enriched(repo, "owner")
    assert enriched["auto_covers"]["krea2-dasiwa-t2i"] == a1["id"]

    # Manual cover pins a2
    res = creation_workflow_prefs.update_prefs(
        repo,
        "owner",
        {"items": [{"workflow_key": "krea2-dasiwa-t2i", "cover_asset_id": a2["id"]}]},
    )
    assert res["items"]["krea2-dasiwa-t2i"]["cover_asset_id"] == a2["id"]
    assert res["items"]["krea2-dasiwa-t2i"]["cover_disabled"] is False

    # Disabling cover clears manual cover_asset_id and sets cover_disabled=True
    res = creation_workflow_prefs.update_prefs(
        repo,
        "owner",
        {"items": [{"workflow_key": "krea2-dasiwa-t2i", "cover_disabled": True}]},
    )
    assert res["items"]["krea2-dasiwa-t2i"]["cover_asset_id"] is None
    assert res["items"]["krea2-dasiwa-t2i"]["cover_disabled"] is True

    # Restoring auto cover resets cover_disabled=False
    res = creation_workflow_prefs.update_prefs(
        repo,
        "owner",
        {"items": [{"workflow_key": "krea2-dasiwa-t2i", "cover_disabled": False}]},
    )
    assert "krea2-dasiwa-t2i" not in res["items"]
    assert res["auto_covers"]["krea2-dasiwa-t2i"] == a1["id"]


def test_http_workflow_prefs_and_asset_deletion_cleanup(tmp_path: Path, monkeypatch):
    repo = _make_repo(tmp_path)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "studio_password", "test-creation-workflow-prefs-pw")
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-0123456789abcdef")
    monkeypatch.setattr(studio_app.state, "store", repo.store, raising=False)
    monkeypatch.setattr(studio_app.state, "repo", repo, raising=False)

    with TestClient(studio_app, base_url=settings.site_url) as client:
        store = repo.store
        # Unauthenticated rejected
        assert client.get("/api/gpu/workflows/prefs").status_code == 401
        headers = _auth_headers(store)

        # GET initial prefs
        res = client.get("/api/gpu/workflows/prefs", headers=headers)
        assert res.status_code == 200
        body = res.json()["data"]
        assert "Krea2" in body["families"]
        assert isinstance(body["auto_covers"], dict)

        # Create a project + image asset
        proj = store.create("projects", "owner", {"title": "Cover Test"})
        img = save_asset(store, "owner", proj["id"], _PNG_1X1, "cover.png")

        # PATCH manual cover + hidden + favorite + custom title
        res = client.patch(
            "/api/gpu/workflows/prefs",
            headers=headers,
            json={
                "items": [
                    {
                        "workflow_key": "demo-mock",
                        "family": "Krea2",
                        "hidden": True,
                        "favorite": True,
                        "cover_asset_id": img["id"],
                        "display_title": "离线演示（自定义）",
                        "short_note": "只用来调试",
                        "touch_used": True,
                    }
                ]
            },
        )
        assert res.status_code == 200
        item = res.json()["data"]["items"]["demo-mock"]
        assert item["cover_asset_id"] == img["id"]
        assert item["hidden"] is True
        assert item["favorite"] is True
        assert item["display_title"] == "离线演示（自定义）"
        assert item["last_used_at"] is not None

        # Hiding in prefs must NEVER hide workflow from /api/gpu/workflows (API stays unaffected)
        wfs = client.get("/api/gpu/workflows", headers=headers)
        assert wfs.status_code == 200
        assert any(w["workflow_key"] == "demo-mock" for w in wfs.json()["data"])

        # Reject non-image cover asset
        vid = save_asset(store, "owner", proj["id"], b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00", "clip.mp4")
        bad = client.patch(
            "/api/gpu/workflows/prefs",
            headers=headers,
            json={"items": [{"workflow_key": "demo-mock", "cover_asset_id": vid["id"]}]},
        )
        assert bad.status_code == 422

        # Deleting the cover asset cleans up cover_asset_id automatically
        del_res = client.delete(f"/api/assets/{img['id']}", headers=headers)
        assert del_res.status_code == 200

        after = client.get("/api/gpu/workflows/prefs", headers=headers)
        assert after.status_code == 200
        assert after.json()["data"]["items"]["demo-mock"]["cover_asset_id"] is None
