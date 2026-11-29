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


def test_download_and_verify_do_not_leak_token_cross_origin():
    seen: list[tuple[str, str | None]] = []
    png_raw = _make_png_with_workflow_and_color()

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(200, content=png_raw, headers={"content-type": "image/png"})

    with CloudFlareImgBedClient(
        "https://imgbed-admin.example.com",
        "super-secret-mgmt-token",
        transport=httpx.MockTransport(handler),
    ) as client:
        # Cross-origin download must NOT carry Authorization header.
        data, _ctype = client.download_file("https://cdn.other-domain.example/file/a.png", max_bytes=10 * 1024 * 1024)
        assert data == png_raw
        # Cross-origin verification must NOT carry Authorization header.
        assert client.verify_file_exists("https://cdn.other-domain.example/file/a.png") is True
        # Same-origin download carries Authorization only when allow_auth=True.
        client.download_file("https://imgbed-admin.example.com/file/b.png", max_bytes=10 * 1024 * 1024)
        client.download_file(
            "https://imgbed-admin.example.com/file/c.png",
            max_bytes=10 * 1024 * 1024,
            allow_auth=False,
        )

    assert seen == [
        ("https://cdn.other-domain.example/file/a.png", None),
        ("https://cdn.other-domain.example/file/a.png", None),
        ("https://imgbed-admin.example.com/file/b.png", "Bearer super-secret-mgmt-token"),
        ("https://imgbed-admin.example.com/file/c.png", None),
    ]


def test_switching_imgbed_site_blocks_move_and_delete_on_new_site(imgbed_env, monkeypatch):
    client, store, _data_dir, headers, _default_fake = imgbed_env
    site_a = FakeImgBedServer(expected_token="token-site-a", base_url="https://site-a.example.com")
    site_b = FakeImgBedServer(expected_token="token-site-b", base_url="https://site-b.example.com")
    servers = {
        "site-a.example.com": site_a,
        "site-b.example.com": site_b,
    }

    def routed_handler(request: httpx.Request) -> httpx.Response:
        target = servers.get(request.url.host or "")
        assert target is not None, f"Unexpected host {request.url.host}"
        return target._handle(request)

    def _factory(base_url: str, api_token: str) -> CloudFlareImgBedClient:
        return CloudFlareImgBedClient(base_url, api_token, transport=httpx.MockTransport(routed_handler))

    monkeypatch.setattr(imgbed_routes, "_client_factory", _factory)

    # 1. Configure Site A and upload an asset.
    assert client.put(
        "/api/settings/imgbed",
        headers=headers,
        json={
            "base_url": "https://site-a.example.com",
            "api_token": "token-site-a",
            "default_root_folder": "colab-studio",
        },
    ).status_code == 200

    proj = store.create("projects", "owner", {"title": "切换测试"})
    png_raw = _make_png_with_workflow_and_color()
    asset = save_asset(store, "owner", proj["id"], png_raw, "hero.png", source_job_id="job-a")
    r_up = client.post(
        f"/api/assets/{asset['id']}/imgbed/upload",
        headers=headers,
        json={"mode": "original", "sub_folder": "sub"},
    )
    assert r_up.status_code == 200, r_up.text
    remote_id = r_up.json()["data"]["asset"]["imgbed"]["remote_id"]
    assert remote_id in site_a.files

    # Seed an unrelated file with the exact same remote_id on Site B.
    site_b.files[remote_id] = (b"unrelated-site-b-file", "image/png")

    # 2. Switch ImgBed config to Site B.
    assert client.put(
        "/api/settings/imgbed",
        headers=headers,
        json={
            "base_url": "https://site-b.example.com",
            "api_token": "token-site-b",
            "default_root_folder": "colab-studio",
        },
    ).status_code == 200

    # Move must be blocked so Site B's file is not touched.
    r_move = client.post(
        f"/api/assets/{asset['id']}/imgbed/move",
        headers=headers,
        json={"sub_folder": "other"},
    )
    assert r_move.status_code == 409
    assert r_move.json()["error"]["code"] == "IMGBED_SITE_MISMATCH"
    assert remote_id in site_b.files

    # Single delete must be blocked and leave both Site A and Site B intact.
    r_del = client.delete(f"/api/assets/{asset['id']}/imgbed", headers=headers)
    assert r_del.status_code == 409
    assert r_del.json()["error"]["code"] == "IMGBED_SITE_MISMATCH"
    assert remote_id in site_b.files
    assert remote_id in site_a.files

    # Batch delete must also fail the mismatched item without deleting Site B's file.
    r_bdel = client.post(
        "/api/assets/batch-imgbed-delete",
        headers=headers,
        json={"asset_ids": [asset["id"]], "confirm_data_loss": False},
    )
    assert r_bdel.status_code == 200, r_bdel.text
    bdel = r_bdel.json()["data"]
    assert bdel["deleted_count"] == 0
    assert bdel["failed_count"] == 1
    assert "不一致" in bdel["results"][0]["reason"]
    assert remote_id in site_b.files

    # Pulling the old Site A image while Site B is configured must NOT leak Site B's token to Site A.
    store.update("assets", asset["id"], {"local_offloaded": True}, "owner")
    asset_path(asset).unlink()
    site_a.requests.clear()
    r_pull = client.post(f"/api/assets/{asset['id']}/imgbed/pull-local", headers=headers)
    assert r_pull.status_code == 200, r_pull.text
    assert len(site_a.requests) == 1
    assert site_a.requests[0]["auth"] == ""

    # Force unlink cleans up local binding without requesting Site B.
    site_b.requests.clear()
    r_unlink = client.delete(f"/api/assets/{asset['id']}/imgbed?force_unlink=true", headers=headers)
    assert r_unlink.status_code == 200
    assert r_unlink.json()["data"]["asset"]["imgbed"] is None
    assert site_b.requests == []
    assert remote_id in site_b.files


def test_local_cleanup_skips_asset_when_remote_copy_missing(imgbed_env):
    client, store, _data_dir, headers, fake = imgbed_env
    _configure_imgbed(client, headers, root_folder="colab-studio")

    proj = store.create("projects", "owner", {"title": "远端校验"})
    png_raw = _make_png_with_workflow_and_color()
    alive_asset = save_asset(store, "owner", proj["id"], png_raw, "alive.png", source_job_id="j-alive")
    gone_asset = save_asset(store, "owner", proj["id"], png_raw, "gone.png", source_job_id="j-gone")

    r1 = client.post(f"/api/assets/{alive_asset['id']}/imgbed/upload", headers=headers, json={"mode": "original"})
    r2 = client.post(f"/api/assets/{gone_asset['id']}/imgbed/upload", headers=headers, json={"mode": "original"})
    assert r1.status_code == 200 and r2.status_code == 200
    gone_remote_id = r2.json()["data"]["asset"]["imgbed"]["remote_id"]

    # Simulate external deletion of the remote copy on CloudFlare-ImgBed.
    fake.files.pop(gone_remote_id)

    r_exec = client.post(
        "/api/gpu/storage/local/cleanup",
        headers=headers,
        json={"action": "uploaded_local_originals", "confirmed": True},
    )
    assert r_exec.status_code == 200, r_exec.text
    data = r_exec.json()["data"]
    assert data["deleted_count"] == 1
    assert data["skipped_count"] == 1
    assert any("远端图床校验未通过" in reason for reason in data["skipped_reasons"])

    # Alive asset was offloaded, whereas vanished asset kept its local original intact.
    assert not asset_path(alive_asset).exists()
    assert asset_path(gone_asset).is_file()
    fresh_gone = store.get("assets", gone_asset["id"], "owner")
    assert fresh_gone.get("local_offloaded") is not True


@pytest.mark.parametrize("first_actor", ["delete", "cleanup"])
def test_concurrent_imgbed_delete_and_local_cleanup_never_lose_both_copies(imgbed_env, monkeypatch, first_actor):
    import threading

    from app.local_storage import execute_local_storage_cleanup

    client, store, _data_dir, headers, fake = imgbed_env
    _configure_imgbed(client, headers, root_folder="colab-studio")

    proj = store.create("projects", "owner", {"title": "并发保护"})
    png_raw = _make_png_with_workflow_and_color()
    asset = save_asset(store, "owner", proj["id"], png_raw, "race.png", source_job_id="j-race")

    r_up = client.post(f"/api/assets/{asset['id']}/imgbed/upload", headers=headers, json={"mode": "original"})
    assert r_up.status_code == 200, r_up.text
    remote_id = r_up.json()["data"]["asset"]["imgbed"]["remote_id"]

    entered_first = threading.Event()
    release_first = threading.Event()
    orig_delete_file = CloudFlareImgBedClient.delete_file
    orig_verify = CloudFlareImgBedClient.verify_file_exists

    if first_actor == "delete":
        def slow_delete(self, rid: str):
            entered_first.set()
            release_first.wait(timeout=5)
            return orig_delete_file(self, rid)

        monkeypatch.setattr(CloudFlareImgBedClient, "delete_file", slow_delete)
    else:
        def slow_verify(self, url: str, *, allow_auth: bool = True):
            entered_first.set()
            release_first.wait(timeout=5)
            return orig_verify(self, url, allow_auth=allow_auth)

        monkeypatch.setattr(CloudFlareImgBedClient, "verify_file_exists", slow_verify)

    outcomes: dict[str, object] = {}

    def run_delete():
        outcomes["delete"] = client.delete(f"/api/assets/{asset['id']}/imgbed", headers=headers)

    def run_cleanup():
        outcomes["cleanup"] = execute_local_storage_cleanup(
            store,
            "owner",
            action="uploaded_local_originals",
        )

    t_first = threading.Thread(target=run_delete if first_actor == "delete" else run_cleanup)
    t_second = threading.Thread(target=run_cleanup if first_actor == "delete" else run_delete)

    t_first.start()
    assert entered_first.wait(timeout=5), "First actor did not enter critical section"
    t_second.start()
    time.sleep(0.05)  # Give second actor time to contend on asset_mutation_lock
    release_first.set()
    t_first.join(timeout=10)
    t_second.join(timeout=10)

    del_resp = outcomes["delete"]
    cleanup_res = outcomes["cleanup"]
    local_exists = asset_path(asset).is_file()
    remote_exists = remote_id in fake.files

    # Under no interleaving may both copies be deleted without confirm_data_loss=true.
    assert local_exists or remote_exists
    if first_actor == "delete":
        assert del_resp.status_code == 200
        assert cleanup_res["deleted_count"] == 0
        assert local_exists is True
        assert remote_exists is False
    else:
        assert cleanup_res["deleted_count"] == 1
        assert del_resp.status_code == 409
        assert del_resp.json()["error"]["code"] == "IMGBED_DATA_LOSS_CONFIRM_REQUIRED"
        assert local_exists is False
        assert remote_exists is True
