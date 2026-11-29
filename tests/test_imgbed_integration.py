"""Tests for CloudFlare-ImgBed integration, local original offloading, pinned thumbnails, and pull-local."""

from __future__ import annotations

import io
import json
import time
from urllib.parse import unquote

import httpx
import pytest
from app import imgbed_routes
from app.config import settings
from app.db import Store
from app.gpu.repository import Repository
from app.integrations.imgbed import (
    CloudFlareImgBedClient,
    compose_upload_folder,
    sanitize_folder_path,
    sanitize_project_segment,
)
from app.main import app
from app.security import sign_session
from app.storage import asset_path, pinned_thumb_path, save_asset
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from PIL import Image

from tests.test_image_metadata_download import _make_png_with_workflow_and_color


class FakeImgBedServer:
    """In-memory mock of upstream MarSeventh/CloudFlare-ImgBed HTTP endpoints."""

    def __init__(self, expected_token: str = "cf-secret-token-9876", base_url: str = "https://img.example.com"):
        self.expected_token = expected_token
        self.base_url = base_url.rstrip("/")
        self.files: dict[str, tuple[bytes, str]] = {}
        self.requests: list[dict] = []
        self._seq = 0

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        auth = request.headers.get("authorization", "")
        self.requests.append({
            "method": request.method,
            "path": path,
            "query": dict(request.url.params),
            "auth": auth,
        })

        # Public file download
        if request.method == "GET" and path.startswith("/file/"):
            remote_id = unquote(path.removeprefix("/file/")).strip("/")
            if remote_id not in self.files:
                return httpx.Response(404, text="Not Found")
            data, mime = self.files[remote_id]
            return httpx.Response(200, content=data, headers={"content-type": mime})

        if auth != f"Bearer {self.expected_token}":
            return httpx.Response(401, text="You need to login")

        if request.method == "GET" and path == "/api/manage/list":
            return httpx.Response(
                200,
                json={"files": [{"name": k} for k in self.files], "directories": ["colab-studio"]},
            )

        if request.method == "POST" and path == "/upload":
            folder = str(request.url.params.get("uploadFolder") or "").strip("/")
            # Extract multipart file bytes cleanly
            body = request.read()
            # Find PNG or JPEG/WEBP payload inside multipart boundary
            filename = "upload.png"
            for line in body.split(b"\r\n"):
                if b'filename="' in line:
                    part = line.split(b'filename="', 1)[1]
                    filename = part.split(b'"', 1)[0].decode("utf-8", errors="ignore")
                    break
            header_end = body.find(b"\r\n\r\n")
            assert header_end != -1
            rest = body[header_end + 4 :]
            # Strip trailing multipart closing boundary
            boundary_idx = rest.rfind(b"\r\n--")
            file_bytes = rest[:boundary_idx] if boundary_idx != -1 else rest

            self._seq += 1
            file_key = f"{self._seq}_{filename}"
            remote_id = f"{folder}/{file_key}" if folder else file_key
            self.files[remote_id] = (file_bytes, "image/png")
            return_format = request.url.params.get("returnFormat")
            src = f"{self.base_url}/file/{remote_id}" if return_format == "full" else f"/file/{remote_id}"
            return httpx.Response(200, json=[{"src": src}])

        if request.method == "GET" and path.startswith("/api/manage/move/"):
            remote_id = unquote(path.removeprefix("/api/manage/move/")).strip("/")
            dist = str(request.url.params.get("dist") or "").strip("/")
            if remote_id not in self.files:
                return httpx.Response(400, json={"success": False, "error": "Not found"})
            file_key = remote_id.split("/")[-1]
            new_id = f"{dist}/{file_key}" if dist else file_key
            self.files[new_id] = self.files.pop(remote_id)
            return httpx.Response(200, json={"success": True, "fileId": remote_id, "newFileId": new_id})

        if request.method == "DELETE" and path.startswith("/api/manage/delete/"):
            remote_id = unquote(path.removeprefix("/api/manage/delete/")).strip("/")
            existed = remote_id in self.files
            self.files.pop(remote_id, None)
            return httpx.Response(200, json={"success": True, "fileId": remote_id, "existed": existed})

        return httpx.Response(404, text="Unknown route")


@pytest.fixture
def imgbed_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "studio_password", "test-pass")
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-imgbed")
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    db_file = tmp_path / "studio.db"
    store = Store(f"sqlite:///{db_file}")
    app.state.store = store
    app.state.repo = Repository(store)

    fake_server = FakeImgBedServer()

    def _factory(base_url: str, api_token: str) -> CloudFlareImgBedClient:
        return CloudFlareImgBedClient(base_url, api_token, transport=fake_server.transport())

    monkeypatch.setattr(imgbed_routes, "_client_factory", _factory)

    admin_token = sign_session({
        "uid": "owner",
        "role": "admin",
        "purpose": "studio-session",
        "iat": int(time.time()),
        "exp": int(time.time()) + 3600,
    })
    headers = {"Authorization": f"Bearer {admin_token}"}
    with TestClient(app) as client:
        yield client, store, tmp_path, headers, fake_server
    store.engine.dispose()


def _configure_imgbed(client: TestClient, headers: dict, root_folder: str = "colab-studio") -> None:
    res = client.put(
        "/api/settings/imgbed",
        headers=headers,
        json={
            "base_url": "https://img.example.com",
            "api_token": "cf-secret-token-9876",
            "default_root_folder": root_folder,
            "upload_channel": "cfr2",
            "server_compress": False,
        },
    )
    assert res.status_code == 200, res.text


def test_folder_sanitization_and_composition():
    assert sanitize_folder_path("/colab-studio//sub/") == "colab-studio/sub"
    assert sanitize_folder_path("  ") == ""
    assert sanitize_project_segment("角色 / 设定: v1, test") == "角色 - 设定- v1- test"
    assert compose_upload_folder("/colab-studio/", "项目A/精选") == ("colab-studio/项目A/精选", "colab-studio", "项目A/精选")
    assert compose_upload_folder("colab-studio", "") == ("colab-studio", "colab-studio", "")
    with pytest.raises(ValueError):
        sanitize_folder_path("../escape")
    with pytest.raises(ValueError):
        sanitize_folder_path("bad,comma")


def test_imgbed_settings_lifecycle_and_test_connection(imgbed_env):
    client, _store, _data_dir, headers, _fake = imgbed_env

    # Initially unconfigured
    r0 = client.get("/api/settings/imgbed", headers=headers)
    assert r0.status_code == 200
    assert r0.json()["data"]["configured"] is False
    assert r0.json()["data"]["default_root_folder"] == "colab-studio"

    # Bad token fails test
    r_bad = client.post(
        "/api/settings/imgbed/test",
        headers=headers,
        json={"base_url": "https://img.example.com", "api_token": "wrong-token"},
    )
    assert r_bad.status_code == 401

    # Valid test succeeds
    r_ok = client.post(
        "/api/settings/imgbed/test",
        headers=headers,
        json={"base_url": "https://img.example.com", "api_token": "cf-secret-token-9876"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["data"]["ok"] is True

    # Save settings, verify token is masked and preserved on subsequent partial update
    _configure_imgbed(client, headers, root_folder="/colab-studio/")
    r_get = client.get("/api/settings/imgbed", headers=headers)
    data = r_get.json()["data"]
    assert data["configured"] is True
    assert data["default_root_folder"] == "colab-studio"
    assert data["api_token_configured"] is True
    assert "9876" in (data["api_token_hint"] or "")
    assert "cf-secret-token-9876" not in json.dumps(data)

    r_upd = client.put(
        "/api/settings/imgbed",
        headers=headers,
        json={"base_url": "https://img.example.com", "default_root_folder": "studio-root"},
    )
    assert r_upd.status_code == 200
    assert r_upd.json()["data"]["default_root_folder"] == "studio-root"
    assert r_upd.json()["data"]["api_token_configured"] is True

    # Disconnect clears settings
    r_disc = client.put("/api/settings/imgbed", headers=headers, json={"disconnect": True})
    assert r_disc.status_code == 200
    assert r_disc.json()["data"]["configured"] is False


def test_single_asset_upload_move_offload_pull_and_delete(imgbed_env):
    client, store, _data_dir, headers, fake = imgbed_env
    _configure_imgbed(client, headers, root_folder="colab-studio")

    proj = store.create("projects", "owner", {"title": "角色设计"})
    png_raw = _make_png_with_workflow_and_color()
    fav_asset = save_asset(store, "owner", proj["id"], png_raw, "hero.png", source_job_id="job-1")
    store.update("assets", fav_asset["id"], {"favorite": True}, "owner")

    stripped_asset = save_asset(store, "owner", proj["id"], png_raw, "share.png", source_job_id="job-2")

    # 1. Path traversal rejected
    r_bad_path = client.post(
        f"/api/assets/{fav_asset['id']}/imgbed/upload",
        headers=headers,
        json={"mode": "original", "sub_folder": "../hack"},
    )
    assert r_bad_path.status_code == 422

    # 2. Upload original with locked root + project subfolder
    r_up1 = client.post(
        f"/api/assets/{fav_asset['id']}/imgbed/upload",
        headers=headers,
        json={"mode": "original", "sub_folder": "角色设计/精选"},
    )
    assert r_up1.status_code == 200, r_up1.text
    a1 = r_up1.json()["data"]["asset"]
    assert a1["imgbed"]["folder"] == "colab-studio/角色设计/精选"
    assert a1["imgbed"]["upload_mode"] == "original"
    assert a1["imgbed"]["url"].startswith("https://img.example.com/file/")
    # Verify original PNG retained workflow chunk in uploaded bytes
    uploaded_bytes1, _ = fake.files[a1["imgbed"]["remote_id"]]
    with Image.open(io.BytesIO(uploaded_bytes1)) as im1:
        assert "workflow" in im1.info or "prompt" in im1.info

    # 3. Upload stripped version
    r_up2 = client.post(
        f"/api/assets/{stripped_asset['id']}/imgbed/upload",
        headers=headers,
        json={"mode": "stripped", "sub_folder": "自定义"},
    )
    assert r_up2.status_code == 200, r_up2.text
    a2 = r_up2.json()["data"]["asset"]
    assert a2["imgbed"]["folder"] == "colab-studio/自定义"
    assert a2["imgbed"]["upload_mode"] == "stripped"
    uploaded_bytes2, _ = fake.files[a2["imgbed"]["remote_id"]]
    with Image.open(io.BytesIO(uploaded_bytes2)) as im2:
        assert "workflow" not in im2.info and "prompt" not in im2.info

    # 4. Move directory updates remote_id, folder, and URL
    old_url = a1["imgbed"]["url"]
    r_move = client.post(
        f"/api/assets/{fav_asset['id']}/imgbed/move",
        headers=headers,
        json={"sub_folder": "归档/2026"},
    )
    assert r_move.status_code == 200, r_move.text
    move_data = r_move.json()["data"]
    assert move_data["moved"] is True
    assert move_data["old_url"] == old_url
    assert move_data["new_url"] != old_url
    assert move_data["asset"]["imgbed"]["folder"] == "colab-studio/归档/2026"
    assert move_data["asset"]["imgbed"]["remote_id"] in fake.files

    # 5. Safe local storage cleanup: preview & execute uploaded_local_originals
    r_overview = client.get("/api/gpu/storage/local", headers=headers)
    assert r_overview.status_code == 200
    ov = r_overview.json()["data"]
    assert ov["uploaded_local_count"] == 2
    assert ov["uploaded_local_stripped_count"] == 1

    r_prev = client.post(
        "/api/gpu/storage/local/cleanup/preview",
        headers=headers,
        json={"action": "uploaded_local_originals"},
    )
    assert r_prev.status_code == 200, r_prev.text
    prev = r_prev.json()["data"]
    assert prev["item_count"] == 2
    assert prev["favorite_count"] == 1
    assert prev["stripped_only_count"] == 1
    assert any("去元数据版" in w for w in prev["warnings"])

    r_exec = client.post(
        "/api/gpu/storage/local/cleanup",
        headers=headers,
        json={"action": "uploaded_local_originals", "confirmed": True},
    )
    assert r_exec.status_code == 200, r_exec.text
    exec_data = r_exec.json()["data"]
    assert exec_data["deleted_count"] == 2
    assert exec_data["overview"]["uploaded_local_count"] == 0
    assert exec_data["overview"]["offloaded_asset_count"] == 2
    assert exec_data["overview"]["missing_disk_assets"] == 0

    # Local originals are gone, pinned thumbnails exist
    assert not asset_path(fav_asset).exists()
    assert not asset_path(stripped_asset).exists()
    assert pinned_thumb_path(fav_asset).is_file()
    assert pinned_thumb_path(stripped_asset).is_file()

    # Clearing volatile thumb_cache must NOT delete pinned thumbnails
    r_clear_thumb = client.post(
        "/api/gpu/storage/local/cleanup",
        headers=headers,
        json={"action": "thumb_cache", "confirmed": True},
    )
    assert r_clear_thumb.status_code == 200
    assert pinned_thumb_path(fav_asset).is_file()

    # Thumbnail endpoint still serves 200 WebP; local preview/download/batch-zip return 409
    r_thumb = client.get(f"/api/assets/{fav_asset['id']}/thumbnail", headers=headers)
    assert r_thumb.status_code == 200
    assert r_thumb.headers["content-type"] == "image/webp"

    r_dl = client.get(f"/api/assets/{fav_asset['id']}/download", headers=headers)
    assert r_dl.status_code == 409
    assert r_dl.json()["error"]["code"] == "ASSET_LOCAL_OFFLOADED"

    r_zip = client.post(
        "/api/assets/batch-download",
        headers=headers,
        json={"asset_ids": [fav_asset["id"]], "strip_metadata": False},
    )
    assert r_zip.status_code == 409

    # Deleting from ImgBed while offloaded requires confirm_data_loss=true
    r_del_block = client.delete(f"/api/assets/{fav_asset['id']}/imgbed", headers=headers)
    assert r_del_block.status_code == 409
    assert r_del_block.json()["error"]["code"] == "IMGBED_DATA_LOSS_CONFIRM_REQUIRED"

    # 6. Pull back from ImgBed to local restores file & clears offloaded state + pinned thumb
    r_pull = client.post(f"/api/assets/{fav_asset['id']}/imgbed/pull-local", headers=headers)
    assert r_pull.status_code == 200, r_pull.text
    pull_data = r_pull.json()["data"]
    assert pull_data["pulled"] is True
    assert pull_data["asset"]["local_offloaded"] is False
    assert asset_path(fav_asset).is_file()
    assert not pinned_thumb_path(fav_asset).exists()

    # Local download works again
    r_dl_ok = client.get(f"/api/assets/{fav_asset['id']}/download", headers=headers)
    assert r_dl_ok.status_code == 200

    # 7. Delete from ImgBed now succeeds without confirm_data_loss and keeps local file
    r_del_ok = client.delete(f"/api/assets/{fav_asset['id']}/imgbed", headers=headers)
    assert r_del_ok.status_code == 200
    assert r_del_ok.json()["data"]["asset"]["imgbed"] is None
    assert asset_path(fav_asset).is_file()

    # Deleting offloaded asset from ImgBed WITH confirm_data_loss=true succeeds
    r_del_off = client.delete(
        f"/api/assets/{stripped_asset['id']}/imgbed?confirm_data_loss=true",
        headers=headers,
    )
    assert r_del_off.status_code == 200
    assert r_del_off.json()["data"]["asset"]["imgbed"] is None


def test_batch_imgbed_upload_and_delete(imgbed_env):
    client, store, _data_dir, headers, _fake = imgbed_env
    _configure_imgbed(client, headers, root_folder="colab-studio")

    p1 = store.create("projects", "owner", {"title": "项目甲"})
    p2 = store.create("projects", "owner", {"title": "项目乙"})
    png_raw = _make_png_with_workflow_and_color()

    a1 = save_asset(store, "owner", p1["id"], png_raw, "one.png", source_job_id="j1")
    a2 = save_asset(store, "owner", p2["id"], png_raw, "two.png", source_job_id="j2")
    diag = save_asset(
        store,
        "owner",
        p1["id"],
        b'{"ok": true}',
        "diag.json",
        source_job_id="j3",
        metadata={"system_smoke": True},
    )

    # Batch upload by_project across two projects + one non-image
    r_bu = client.post(
        "/api/assets/batch-imgbed-upload",
        headers=headers,
        json={
            "asset_ids": [a1["id"], a2["id"], diag["id"]],
            "mode": "stripped",
            "folder_mode": "by_project",
        },
    )
    assert r_bu.status_code == 200, r_bu.text
    bu = r_bu.json()["data"]
    assert bu["uploaded_count"] == 2
    assert bu["skipped_count"] == 1
    assert bu["failed_count"] == 0
    by_id = {r["asset_id"]: r for r in bu["results"]}
    assert by_id[a1["id"]]["folder"] == "colab-studio/项目甲"
    assert by_id[a2["id"]]["folder"] == "colab-studio/项目乙"
    assert by_id[diag["id"]]["status"] == "skipped"

    # Re-running batch upload skips already-uploaded items
    r_bu2 = client.post(
        "/api/assets/batch-imgbed-upload",
        headers=headers,
        json={
            "asset_ids": [a1["id"], a2["id"]],
            "mode": "original",
            "folder_mode": "custom",
            "sub_folder": "ignored",
        },
    )
    assert r_bu2.status_code == 200
    assert r_bu2.json()["data"]["uploaded_count"] == 0
    assert r_bu2.json()["data"]["skipped_count"] == 2

    # Offload a1 locally, then verify batch delete requires confirm_data_loss
    r_off = client.post(
        "/api/gpu/storage/local/cleanup",
        headers=headers,
        json={"action": "uploaded_local_originals", "project_id": p1["id"], "confirmed": True},
    )
    assert r_off.status_code == 200
    assert r_off.json()["data"]["deleted_count"] == 1

    r_bd_block = client.post(
        "/api/assets/batch-imgbed-delete",
        headers=headers,
        json={"asset_ids": [a1["id"], a2["id"], diag["id"]], "confirm_data_loss": False},
    )
    assert r_bd_block.status_code == 409

    r_bd_ok = client.post(
        "/api/assets/batch-imgbed-delete",
        headers=headers,
        json={"asset_ids": [a1["id"], a2["id"], diag["id"]], "confirm_data_loss": True},
    )
    assert r_bd_ok.status_code == 200, r_bd_ok.text
    bd = r_bd_ok.json()["data"]
    assert bd["deleted_count"] == 2
    assert bd["skipped_count"] == 1
    assert bd["failed_count"] == 0
