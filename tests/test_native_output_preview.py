"""Tests for 3-tier native gallery HD WebP preview (/preview), global LRU eviction, and LocalStorageGovernance."""

from __future__ import annotations

import hashlib
import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from app.config import settings
from app.db import Store
from app.gpu import drive_outputs_governance, native_outputs
from app.gpu.repository import Repository
from app.main import app
from app.studio_sessions import issue_studio_session
from fastapi.testclient import TestClient
from PIL import Image


def _make_png(width: int, height: int, *, rgba: bool = False) -> bytes:
    mode = "RGBA" if rgba else "RGB"
    color = (40, 120, 220, 128) if rgba else (40, 120, 220)
    img = Image.new(mode, (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_animated_webp() -> bytes:
    f1 = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
    f2 = Image.new("RGBA", (64, 64), (0, 255, 0, 255))
    buf = io.BytesIO()
    f1.save(buf, format="WEBP", save_all=True, append_images=[f2], duration=100, loop=0)
    return buf.getvalue()


class _FakeGoogle:
    def access_token(self, purpose: str = "drive", **_kwargs) -> str:
        return "fake-drive-token"


class _FakeDriveStorage:
    def __init__(self, payloads: dict[str, tuple[bytes, str]], *, download_delay: float = 0.0):
        self.payloads = payloads
        self.download_delay = download_delay
        self.google = _FakeGoogle()
        self.base_url = "https://www.googleapis.com/drive/v3"
        self.account_id = "acc-preview"
        self._owns_client = False
        self.download_calls: list[str] = []
        self._lock = threading.Lock()
        self.client = self

    def stream(self, method: str, url: str, headers=None, timeout=None, follow_redirects=False):
        fid = url.split("/files/", 1)[1].split("?", 1)[0]
        with self._lock:
            self.download_calls.append(fid)
        if self.download_delay > 0:
            time.sleep(self.download_delay)
        raw, mime = self.payloads[fid]

        class _Resp:
            status_code = 200
            headers = {"content-type": mime, "content-length": str(len(raw))}

            def iter_bytes(self, chunk_size: int = 65536):
                yield raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return _Resp()

    def close(self):
        pass


@pytest.fixture
def preview_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "studio_password", "test-pass")
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-preview")
    monkeypatch.setattr(settings, "encryption_key", "")
    monkeypatch.setattr(settings, "native_preview_cache_mb", 512)
    native_outputs.invalidate_native_outputs_cache()
    db_file = tmp_path / "studio.db"
    store = Store(f"sqlite:///{db_file}")
    repo = Repository(store)
    app.state.store = store
    app.state.repo = repo
    token, _ = issue_studio_session(store)
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(app) as client:
        yield client, store, repo, tmp_path, headers
    native_outputs.invalidate_native_outputs_cache()
    store.engine.dispose()


def _item(
    fid: str,
    filename: str,
    mime: str,
    size: int,
    *,
    width: int | None = None,
    height: int | None = None,
    rev: str = "rev-1",
) -> dict:
    return {
        "id": fid,
        "filename": filename,
        "subfolder": "",
        "path": filename,
        "mime": mime,
        "size": size,
        "width": width,
        "height": height,
        "md5": rev,
        "modified_at": "2026-12-01T00:00:00Z",
        "created_at": "2026-12-01T00:00:00Z",
        "thumbnail_link": None,
        "revision": rev,
        "thumbnail_url": f"/api/gpu/native/outputs/{fid}/thumbnail?v={rev}",
        "preview_url": native_outputs._preview_url_for(fid, mime, rev),
        "content_url": f"/api/gpu/native/outputs/{fid}/content",
        "account_id": "acc-preview",
        "account_alias": "主盘",
    }


def test_public_output_item_preview_url_for_images_gif_and_video():
    img_item = _item("f-img", "a.png", "image/png", 1024, rev="abc123")
    gif_item = _item("f-gif", "a.gif", "image/gif", 1024, rev="abc123")
    vid_item = _item("f-vid", "a.mp4", "video/mp4", 4096, rev="abc123")
    legacy_snapshot_item = {k: v for k, v in img_item.items() if k != "preview_url"}

    pub_img = native_outputs._public_output_item(img_item, set())
    pub_legacy = native_outputs._public_output_item(legacy_snapshot_item, set())
    pub_gif = native_outputs._public_output_item(gif_item, set())
    pub_vid = native_outputs._public_output_item(vid_item, set())

    assert pub_img["preview_url"] == "/api/gpu/native/outputs/f-img/preview?v=abc123"
    assert pub_legacy["preview_url"] == "/api/gpu/native/outputs/f-img/preview?v=abc123"
    assert pub_gif["preview_url"] is None
    assert pub_vid["preview_url"] is None


def test_preview_endpoint_encodes_1600px_alpha_webp_caches_and_supports_304(preview_env, monkeypatch):
    client, _store, _repo, tmp_path, headers = preview_env
    large_rgba_png = _make_png(2400, 1200, rgba=True)
    small_rgb_png = _make_png(640, 480, rgba=False)
    items = {
        "img-large": _item("img-large", "large.png", "image/png", len(large_rgba_png), width=2400, height=1200, rev="r1"),
        "img-small": _item("img-small", "small.png", "image/png", len(small_rgb_png), width=640, height=480, rev="r2"),
    }
    fake_drive = _FakeDriveStorage({
        "img-large": (large_rgba_png, "image/png"),
        "img-small": (small_rgb_png, "image/png"),
    })
    monkeypatch.setattr(
        native_outputs,
        "resolve_output_item",
        lambda repo, owner_id, file_id, drive=None: (items[file_id], fake_drive, False),
    )
    monkeypatch.setattr(native_outputs, "resolve_owner_drive_account", lambda repo, owner_id: ("acc-preview", "主盘"))

    # 1. Cold hit downloads from Drive once, scales 2400x1200 -> 1600x800 WebP preserving RGBA, caches preview + thumb.
    r1 = client.get("/api/gpu/native/outputs/img-large/preview?v=r1", headers=headers)
    assert r1.status_code == 200
    assert r1.headers["content-type"] == "image/webp"
    assert "max-age=86400" in r1.headers["cache-control"]
    etag = r1.headers["etag"]
    with Image.open(io.BytesIO(r1.content)) as out_img:
        assert out_img.format == "WEBP"
        assert out_img.size == (1600, 800)
        assert out_img.mode == "RGBA"
    assert fake_drive.download_calls == ["img-large"]
    # Opportunistic 480px thumbnail was also persisted alongside preview.
    assert native_outputs._thumb_path("owner", "img-large", "r1").is_file()
    assert native_outputs._preview_path("owner", "img-large", "r1").is_file()

    # 2. Second hit serves directly from disk cache with 0 extra Drive downloads.
    r2 = client.get("/api/gpu/native/outputs/img-large/preview?v=r1", headers=headers)
    assert r2.status_code == 200
    assert r2.content == r1.content
    assert fake_drive.download_calls == ["img-large"]

    # 3. Matching ETag returns 304 Not Modified.
    r3 = client.get("/api/gpu/native/outputs/img-large/preview?v=r1", headers={**headers, "If-None-Match": etag})
    assert r3.status_code == 304
    assert fake_drive.download_calls == ["img-large"]

    # 4. Small image (640x480) is NOT upscaled.
    r_small = client.get("/api/gpu/native/outputs/img-small/preview?v=r2", headers=headers)
    assert r_small.status_code == 200
    with Image.open(io.BytesIO(r_small.content)) as small_out:
        assert small_out.format == "WEBP"
        assert small_out.size == (640, 480)


def test_preview_single_flight_deduplicates_concurrent_downloads(preview_env, monkeypatch):
    _client, _store, repo, _tmp_path, _headers = preview_env
    raw_png = _make_png(2000, 1000, rgba=False)
    item = _item("img-sf", "sf.png", "image/png", len(raw_png), width=2000, height=1000, rev="sf1")
    fake_drive = _FakeDriveStorage({"img-sf": (raw_png, "image/png")}, download_delay=0.15)
    monkeypatch.setattr(
        native_outputs,
        "resolve_output_item",
        lambda _repo, _owner_id, _file_id, drive=None: (item, fake_drive, False),
    )
    monkeypatch.setattr(native_outputs, "resolve_owner_drive_account", lambda _repo, _owner_id: ("acc-preview", "主盘"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: native_outputs.get_native_output_preview(repo, "owner", "img-sf"), range(4)))

    assert len(fake_drive.download_calls) == 1
    assert all(r["kind"] == "bytes" and r["media_type"] == "image/webp" for r in results)


def test_preview_preserves_animated_webp_and_falls_back_for_video(preview_env, monkeypatch):
    client, _store, _repo, _tmp_path, headers = preview_env
    anim_bytes = _make_animated_webp()
    items = {
        "anim-1": _item("anim-1", "anim.webp", "image/webp", len(anim_bytes), rev="a1"),
        "vid-1": _item("vid-1", "clip.mp4", "video/mp4", 12, rev="v1"),
    }
    fake_drive = _FakeDriveStorage({"anim-1": (anim_bytes, "image/webp")})
    monkeypatch.setattr(
        native_outputs,
        "resolve_output_item",
        lambda repo, owner_id, file_id, drive=None: (items[file_id], fake_drive, False),
    )
    monkeypatch.setattr(native_outputs, "resolve_owner_drive_account", lambda repo, owner_id: ("acc-preview", "主盘"))

    # Animated WebP returns original animated bytes and does NOT overwrite preview cache with a static frame.
    r_anim = client.get("/api/gpu/native/outputs/anim-1/preview", headers=headers)
    assert r_anim.status_code == 200
    assert r_anim.content == anim_bytes
    assert not native_outputs._preview_path("owner", "anim-1", "a1").is_file()

    # Video falls back seamlessly to /content streaming.
    class _FakeStreamResp:
        status_code = 200
        headers = {"content-length": "12"}

        async def aiter_bytes(self, _chunk=65536):
            yield b"0123456789ab"

        async def aclose(self):
            pass

    class _FakeAsyncClient:
        def __init__(self, **_kw):
            pass

        def build_request(self, method, url, headers=None):
            return (method, url, headers)

        async def send(self, _req, stream=True):
            return _FakeStreamResp()

        async def aclose(self):
            pass

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    r_vid = client.get("/api/gpu/native/outputs/vid-1/preview", headers=headers)
    assert r_vid.status_code == 200
    assert r_vid.headers["content-type"].startswith("video/mp4")
    assert r_vid.content == b"0123456789ab"


def test_preview_offloaded_output_fetches_imgbed_and_caches(preview_env, monkeypatch):
    client, store, _repo, _tmp_path, headers = preview_env
    from app import imgbed_routes

    raw_png = _make_png(1920, 1080, rgba=False)
    offloaded_rec = {
        "id": "off-1",
        "filename": "off.png",
        "mime": "image/png",
        "size": len(raw_png),
        "md5": "offrev1",
        "imgbed": {"url": "https://imgbed.example/file/off.png", "base_url": "https://imgbed.example", "remote_id": "off.png"},
    }
    monkeypatch.setattr(
        drive_outputs_governance,
        "get_offloaded_output",
        lambda _st, _owner_id, fid: offloaded_rec if fid == "off-1" else None,
    )

    ib_calls = 0

    class _FakeImgBedClient:
        def download_file(self, url: str, *, max_bytes: int, allow_auth: bool):
            nonlocal ib_calls
            ib_calls += 1
            return raw_png, "image/png"

        def __enter__(self):
            return self, {"base_url": "https://imgbed.example"}

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(imgbed_routes, "_open_client", lambda _st, _owner: _FakeImgBedClient())

    r1 = client.get("/api/gpu/native/outputs/off-1/preview", headers=headers)
    assert r1.status_code == 200
    assert r1.headers["content-type"] == "image/webp"
    with Image.open(io.BytesIO(r1.content)) as im:
        assert im.size == (1600, 900)
    assert ib_calls == 1

    r2 = client.get("/api/gpu/native/outputs/off-1/preview", headers=headers)
    assert r2.status_code == 200
    assert ib_calls == 1


def test_global_lru_preview_cache_eviction_across_owners(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    p1 = native_outputs._preview_path("owner-a", "file-oldest", "r1")
    p2 = native_outputs._preview_path("owner-b", "file-mid", "r1")
    p3 = native_outputs._preview_path("owner-a", "file-newest", "r1")
    p1.write_bytes(b"a" * 400)
    p2.write_bytes(b"b" * 400)
    p3.write_bytes(b"c" * 400)

    now = time.time()
    os.utime(p1, (now - 300, now - 300))
    os.utime(p2, (now - 100, now - 100))
    os.utime(p3, (now - 10, now - 10))

    # Global budget 750 bytes -> evicts oldest (p1) and mid (p2) so total (400) <= 750, keeping p3.
    removed = native_outputs.trim_native_preview_cache(max_bytes=750, exclude_path=p3)
    assert removed == 2
    assert not p1.exists()
    assert not p2.exists()
    assert p3.exists()


def test_local_storage_governance_preview_cache_category_and_independent_cleanup(preview_env):
    client, _store, _repo, tmp_path, headers = preview_env

    # Seed thumbnails (must remain untouched when clearing preview_cache)
    owner_hash = hashlib.sha256(b"owner").hexdigest()[:20]
    thumb_file = tmp_path / "native-thumb-cache" / owner_hash / "f1-r1.webp"
    thumb_file.parent.mkdir(parents=True, exist_ok=True)
    thumb_file.write_bytes(b"T" * 256)

    # Seed global preview cache across two owners
    other_hash = hashlib.sha256(b"other-user").hexdigest()[:20]
    prev_1 = tmp_path / "native-preview-cache" / owner_hash / "f1-r1.webp"
    prev_2 = tmp_path / "native-preview-cache" / other_hash / "f2-r2.webp"
    prev_1.parent.mkdir(parents=True, exist_ok=True)
    prev_2.parent.mkdir(parents=True, exist_ok=True)
    prev_1.write_bytes(b"P" * 1024)
    prev_2.write_bytes(b"Q" * 2048)

    # Overview exposes independent preview_cache category with global sum and 512 MB limit.
    ov = client.get("/api/gpu/storage/local", headers=headers)
    assert ov.status_code == 200
    data = ov.json()["data"]
    assert data["preview_cache_limit_bytes"] == 512 * 1024 * 1024
    cats = {c["key"]: c for c in data["categories"]}
    assert "preview_cache" in cats
    assert cats["preview_cache"]["count"] == 2
    assert cats["preview_cache"]["bytes"] == 3072
    assert cats["preview_cache"]["cleanable"] is True
    assert cats["thumb_cache"]["bytes"] == 256

    # Cleanup preview reports accurate stats.
    prev_resp = client.post(
        "/api/gpu/storage/local/cleanup/preview",
        headers=headers,
        json={"action": "preview_cache"},
    )
    assert prev_resp.status_code == 200
    prev_data = prev_resp.json()["data"]
    assert prev_data["action"] == "preview_cache"
    assert prev_data["item_count"] == 2
    assert prev_data["reclaimable_bytes"] == 3072

    # Execute cleanup deletes preview_cache globally while keeping thumb_cache intact.
    exec_resp = client.post(
        "/api/gpu/storage/local/cleanup",
        headers=headers,
        json={"action": "preview_cache", "confirmed": True},
    )
    assert exec_resp.status_code == 200
    exec_data = exec_resp.json()["data"]
    assert exec_data["deleted_count"] == 2
    assert exec_data["freed_bytes"] == 3072
    assert not prev_1.exists()
    assert not prev_2.exists()
    assert thumb_file.exists()
    after_cats = {c["key"]: c for c in exec_data["overview"]["categories"]}
    assert after_cats["preview_cache"]["count"] == 0
    assert after_cats["preview_cache"]["bytes"] == 0
    assert after_cats["thumb_cache"]["count"] == 1
