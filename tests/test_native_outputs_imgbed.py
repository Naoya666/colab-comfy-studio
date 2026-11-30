"""Tests for CloudFlare-ImgBed integration on Native ComfyUI Drive outputs."""

from __future__ import annotations

import io
import time
from urllib.parse import unquote

import pytest
from app import imgbed_routes
from app.config import settings
from app.db import Store
from app.gpu import native_outputs
from app.gpu.drive import FOLDER_MIME
from app.gpu.repository import Repository
from app.integrations.imgbed import CloudFlareImgBedClient
from app.main import app
from app.security import sign_session
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from PIL import Image

from tests.test_frontend_enhancements import _build_mock_drive
from tests.test_image_metadata_download import _make_png_with_workflow_and_color
from tests.test_imgbed_integration import FakeImgBedServer


@pytest.fixture
def native_imgbed_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "studio_password", "test-pass")
    monkeypatch.setattr(settings, "session_secret", "native-imgbed-secret-1234567890")
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode("ascii"))
    monkeypatch.setattr(settings, "max_upload_bytes", 10 * 1024 * 1024)

    native_outputs.invalidate_native_outputs_cache()

    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    app.state.store = store
    app.state.repo = repo

    fake_imgbed = FakeImgBedServer()
    monkeypatch.setattr(
        imgbed_routes,
        "_client_factory",
        lambda base_url, token: CloudFlareImgBedClient(base_url, token, transport=fake_imgbed.transport()),
    )

    png_meta_1 = _make_png_with_workflow_and_color()
    png_meta_2 = _make_png_with_workflow_and_color()
    mp4_data = b"\x00\x00\x00\x18ftypmp42" + b"0" * 64
    trashed: list[str] = []
    tree = {
        "root": [{"id": "f-root", "name": "AI-Studio", "mimeType": FOLDER_MIME}],
        "f-root": [{"id": "f-owner", "name": "owner", "mimeType": FOLDER_MIME}],
        "f-owner": [
            {"id": "f-native", "name": "native-comfy", "mimeType": FOLDER_MIME},
            {"id": "secret-outside", "name": "secret.png", "mimeType": "image/png", "size": str(len(png_meta_1))},
        ],
        "f-native": [{"id": "f-out", "name": "output", "mimeType": FOLDER_MIME}],
        "f-out": [
            {"id": "f-sub", "name": "2026-11-30", "mimeType": FOLDER_MIME},
            {
                "id": "img-root",
                "name": "tavern_root_0001.png",
                "mimeType": "image/png",
                "size": str(len(png_meta_1)),
                "md5Checksum": "md5root1",
                "modifiedTime": "2026-11-30T12:05:00Z",
                "imageMediaMetadata": {"width": 64, "height": 48},
            },
            {
                "id": "vid-1",
                "name": "clip.mp4",
                "mimeType": "video/mp4",
                "size": str(len(mp4_data)),
                "md5Checksum": "md5vid1",
                "modifiedTime": "2026-11-30T11:00:00Z",
                "videoMediaMetadata": {"width": 720, "height": 1280},
            },
        ],
        "f-sub": [
            {
                "id": "img-sub",
                "name": "tavern_sub_0002.png",
                "mimeType": "image/png",
                "size": str(len(png_meta_2)),
                "md5Checksum": "md5sub2",
                "modifiedTime": "2026-11-30T12:10:00Z",
                "imageMediaMetadata": {"width": 64, "height": 48},
            },
        ],
    }
    mock_drive, _drive_handler = _build_mock_drive(
        repo,
        tree,
        {
            "img-root": png_meta_1,
            "img-sub": png_meta_2,
            "vid-1": mp4_data,
            "secret-outside": png_meta_1,
        },
        trashed,
    )
    monkeypatch.setattr(
        native_outputs,
        "_open_drive",
        lambda r, owner, drive=None: (mock_drive, "acc-drive", "主盘", False),
    )

    token = sign_session({
        "uid": "owner",
        "role": "admin",
        "purpose": "studio-session",
        "iat": int(time.time()),
        "exp": int(time.time()) + 3600,
    })
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(app) as client:
        # Configure ImgBed settings
        cfg_resp = client.put(
            "/api/settings/imgbed",
            json={
                "base_url": "https://img.example.com",
                "api_token": fake_imgbed.expected_token,
                "default_root_folder": "colab-studio",
            },
            headers=headers,
        )
        assert cfg_resp.status_code == 200, cfg_resp.text

        yield {
            "client": client,
            "headers": headers,
            "fake_imgbed": fake_imgbed,
            "trashed": trashed,
            "store": store,
        }
    native_outputs.invalidate_native_outputs_cache()
    store.engine.dispose()


def test_native_single_upload_stripped_move_filter_and_delete(native_imgbed_env):
    client = native_imgbed_env["client"]
    headers = native_imgbed_env["headers"]
    fake = native_imgbed_env["fake_imgbed"]

    # Security boundary: file outside native-comfy/output/ is rejected
    r_out = client.post(
        "/api/gpu/native/outputs/secret-outside/imgbed/upload",
        json={"mode": "original", "sub_folder": "native"},
        headers=headers,
    )
    assert r_out.status_code == 404

    # Non-image file rejected
    r_vid = client.post(
        "/api/gpu/native/outputs/vid-1/imgbed/upload",
        json={"mode": "original", "sub_folder": "native"},
        headers=headers,
    )
    assert r_vid.status_code == 422
    assert r_vid.json()["error"]["code"] == "IMGBED_IMAGE_ONLY"

    # Upload with default sub_folder ("native") & stripped metadata
    r_up = client.post(
        "/api/gpu/native/outputs/img-sub/imgbed/upload",
        json={"mode": "stripped"},
        headers=headers,
    )
    assert r_up.status_code == 200, r_up.text
    asset = r_up.json()["data"]["asset"]
    assert asset["id"] == "img-sub"
    ib = asset["imgbed"]
    assert ib is not None
    assert ib["folder"] == "colab-studio/native"
    assert ib["root_folder"] == "colab-studio"
    assert ib["sub_folder"] == "native"
    assert ib["upload_mode"] == "stripped"
    assert ib["remote_id"].startswith("colab-studio/native/")

    # Verify uploaded bytes had workflow/prompt PNG text chunks stripped
    uploaded_bytes, _mime = fake.files[ib["remote_id"]]
    with Image.open(io.BytesIO(uploaded_bytes)) as im:
        assert "workflow" not in im.info
        assert "prompt" not in im.info

    # Duplicate upload rejected
    r_dup = client.post(
        "/api/gpu/native/outputs/img-sub/imgbed/upload",
        json={"mode": "original", "sub_folder": "native"},
        headers=headers,
    )
    assert r_dup.status_code == 409
    assert r_dup.json()["error"]["code"] == "IMGBED_ALREADY_UPLOADED"

    # List filter imgbed=only & imgbed=not_uploaded
    r_only = client.get("/api/gpu/native/outputs?imgbed=only", headers=headers)
    assert r_only.status_code == 200
    only_items = r_only.json()["data"]["items"]
    assert [i["id"] for i in only_items] == ["img-sub"]
    assert only_items[0]["imgbed"]["remote_id"] == ib["remote_id"]

    r_not = client.get("/api/gpu/native/outputs?imgbed=not_uploaded", headers=headers)
    assert r_not.status_code == 200
    assert {i["id"] for i in r_not.json()["data"]["items"]} == {"img-root", "vid-1"}

    # Favorite toggle preserves imgbed metadata
    r_fav = client.patch("/api/gpu/native/outputs/img-sub", json={"favorite": True}, headers=headers)
    assert r_fav.status_code == 200
    assert r_fav.json()["data"]["favorite"] is True
    assert r_fav.json()["data"]["imgbed"]["remote_id"] == ib["remote_id"]

    # Move folder in ImgBed
    r_mv = client.post(
        "/api/gpu/native/outputs/img-sub/imgbed/move",
        json={"sub_folder": "native/tavern-fav"},
        headers=headers,
    )
    assert r_mv.status_code == 200, r_mv.text
    mv_data = r_mv.json()["data"]
    assert mv_data["moved"] is True
    assert mv_data["asset"]["imgbed"]["folder"] == "colab-studio/native/tavern-fav"
    assert mv_data["asset"]["imgbed"]["sub_folder"] == "native/tavern-fav"
    assert mv_data["new_url"] != mv_data["old_url"]
    new_remote_id = mv_data["asset"]["imgbed"]["remote_id"]
    assert new_remote_id in fake.files

    # Delete from ImgBed does not touch Drive file
    r_del = client.delete("/api/gpu/native/outputs/img-sub/imgbed", headers=headers)
    assert r_del.status_code == 200, r_del.text
    assert r_del.json()["data"]["deleted"] is True
    assert r_del.json()["data"]["existed"] is True
    assert r_del.json()["data"]["asset"]["imgbed"] is None
    assert new_remote_id not in fake.files
    assert native_imgbed_env["trashed"] == []


def test_native_site_mismatch_blocks_remote_delete_and_allows_force_unlink(native_imgbed_env, monkeypatch):
    client = native_imgbed_env["client"]
    headers = native_imgbed_env["headers"]
    fake = native_imgbed_env["fake_imgbed"]

    r_up = client.post(
        "/api/gpu/native/outputs/img-root/imgbed/upload",
        json={"mode": "original", "sub_folder": "native"},
        headers=headers,
    )
    assert r_up.status_code == 200
    old_remote_id = r_up.json()["data"]["asset"]["imgbed"]["remote_id"]

    # Switch configured ImgBed site
    fake_b = FakeImgBedServer(expected_token="new-site-token-1234", base_url="https://img-b.example.com")
    monkeypatch.setattr(
        imgbed_routes,
        "_client_factory",
        lambda base_url, token: CloudFlareImgBedClient(base_url, token, transport=fake_b.transport()),
    )
    assert client.put(
        "/api/settings/imgbed",
        json={
            "base_url": "https://img-b.example.com",
            "api_token": fake_b.expected_token,
            "default_root_folder": "colab-studio",
        },
        headers=headers,
    ).status_code == 200

    # Remote move & delete blocked due to site mismatch
    r_mv = client.post(
        "/api/gpu/native/outputs/img-root/imgbed/move",
        json={"sub_folder": "native/other"},
        headers=headers,
    )
    assert r_mv.status_code == 409
    assert r_mv.json()["error"]["code"] == "IMGBED_SITE_MISMATCH"

    r_del = client.delete("/api/gpu/native/outputs/img-root/imgbed", headers=headers)
    assert r_del.status_code == 409
    assert r_del.json()["error"]["code"] == "IMGBED_SITE_MISMATCH"

    # force_unlink clears local record without touching remote
    r_unlink = client.delete("/api/gpu/native/outputs/img-root/imgbed?force_unlink=true", headers=headers)
    assert r_unlink.status_code == 200
    assert r_unlink.json()["data"]["asset"]["imgbed"] is None
    assert old_remote_id in fake.files


def test_native_batch_upload_by_subfolder_and_batch_delete(native_imgbed_env):
    client = native_imgbed_env["client"]
    headers = native_imgbed_env["headers"]
    fake = native_imgbed_env["fake_imgbed"]

    # Pre-upload img-root to custom empty sub_folder (root folder)
    r_pre = client.post(
        "/api/gpu/native/outputs/img-root/imgbed/upload",
        json={"mode": "original", "sub_folder": ""},
        headers=headers,
    )
    assert r_pre.status_code == 200
    assert r_pre.json()["data"]["asset"]["imgbed"]["folder"] == "colab-studio"
    # Verify original PNG retains workflow metadata
    pre_rid = r_pre.json()["data"]["asset"]["imgbed"]["remote_id"]
    with Image.open(io.BytesIO(fake.files[pre_rid][0])) as im:
        assert "workflow" in im.info

    # Batch upload with by_subfolder: img-root skipped (already uploaded), vid-1 skipped (non-image), img-sub uploaded
    r_batch = client.post(
        "/api/gpu/native/outputs/batch-imgbed-upload",
        json={
            "file_ids": ["img-root", "img-sub", "vid-1"],
            "mode": "original",
            "folder_mode": "by_subfolder",
        },
        headers=headers,
    )
    assert r_batch.status_code == 200, r_batch.text
    bdata = r_batch.json()["data"]
    assert bdata["uploaded_count"] == 1
    assert bdata["skipped_count"] == 2
    assert bdata["failed_count"] == 0
    by_id = {row["asset_id"]: row for row in bdata["results"]}
    assert by_id["img-root"]["status"] == "skipped"
    assert by_id["vid-1"]["status"] == "skipped"
    assert by_id["img-sub"]["status"] == "uploaded"
    assert by_id["img-sub"]["folder"] == "colab-studio/native/2026-11-30"
    assert len(bdata["assets"]) == 1
    assert bdata["assets"][0]["id"] == "img-sub"
    assert bdata["assets"][0]["imgbed"]["sub_folder"] == "native/2026-11-30"

    # Batch delete from ImgBed
    r_bdel = client.post(
        "/api/gpu/native/outputs/batch-imgbed-delete",
        json={"file_ids": ["img-root", "img-sub", "vid-1"], "force_unlink": False},
        headers=headers,
    )
    assert r_bdel.status_code == 200, r_bdel.text
    ddata = r_bdel.json()["data"]
    assert ddata["deleted_count"] == 2
    assert ddata["skipped_count"] == 1
    assert ddata["failed_count"] == 0
    assert fake.files == {}


def test_trash_native_output_clears_local_imgbed_mapping_only(native_imgbed_env):
    client = native_imgbed_env["client"]
    headers = native_imgbed_env["headers"]
    fake = native_imgbed_env["fake_imgbed"]
    store = native_imgbed_env["store"]

    r_up = client.post(
        "/api/gpu/native/outputs/img-sub/imgbed/upload",
        json={"mode": "original", "sub_folder": "native"},
        headers=headers,
    )
    assert r_up.status_code == 200
    rid = r_up.json()["data"]["asset"]["imgbed"]["remote_id"]
    assert unquote(rid) in fake.files

    r_trash = client.delete("/api/gpu/native/outputs/img-sub", headers=headers)
    assert r_trash.status_code == 200
    assert native_outputs.get_native_output_imgbed(store, "owner", "img-sub") is None
    # Remote ImgBed file remains intact
    assert rid in fake.files
