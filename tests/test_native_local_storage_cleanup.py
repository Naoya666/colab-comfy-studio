"""Tests for native ComfyUI local-mode disk management (auto LRU eviction & manual cleanup)."""
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from app.config import settings
from app.gpu import model_sources, native, native_models
from app.native_routes import router as native_router
from fastapi import FastAPI
from starlette.testclient import TestClient


def _ckpt_graph(name: str):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": name}},
        "2": {"class_type": "PreviewImage", "inputs": {"images": ["1", 0]}},
    }


def _catalog_row(name: str, data: bytes, *, drive_id: str | None = "file-id", url: str | None = None):
    digest = hashlib.sha256(data).hexdigest()
    return {
        "model_type": "checkpoints",
        "filename": Path(name).name,
        "relative_path": name,
        "sha256": digest,
        "size": len(data),
        "drive_file_id": drive_id,
        "account": "drive-account",
        "source": {
            "download_url": url or f"https://huggingface.co/owner/repo/resolve/main/{name}",
            "status": "verified",
        },
    }


class _Stream(httpx.SyncByteStream):
    def __init__(self, body: bytes):
        self.body = body

    def __iter__(self):
        yield self.body


def _media(body: bytes):
    return httpx.Response(200, headers={"content-length": str(len(body)), "etag": '"etag-1"'}, stream=_Stream(body))


@pytest.fixture
def make_local(tmp_path, monkeypatch):
    monkeypatch.setattr(model_sources, "public_addresses", lambda host: ["8.8.8.8"])
    original = native_models.SourceHTTP
    monkeypatch.setattr(
        native_models,
        "SourceHTTP",
        lambda *args, **kw: original(*args, **kw, resolver=model_sources.public_addresses),
    )
    monkeypatch.setattr(native_models, "RESERVE", 10)
    monkeypatch.setattr(native_models.time, "sleep", lambda _: None)
    instances = []

    def create(handler, catalog=(), *, queue_provider=None, unload_fn=None, temp_dir=None, hf_cache_dir=None, **config):
        models = native_models.LocalModels(
            tmp_path,
            tmp_path / "models",
            {"catalog": list(catalog), "channel": "internal-channel", **config},
            http=httpx.Client(transport=httpx.MockTransport(handler)),
            queue_provider=queue_provider,
            unload_fn=unload_fn,
            temp_dir=temp_dir or (tmp_path / "temp"),
            hf_cache_dir=hf_cache_dir or (tmp_path / "hf_cache"),
        )
        instances.append(models)
        return models

    yield create
    for inst in instances:
        inst.executor.shutdown()
        inst.client.close()


def _seed_model(model_dir: Path, rel: str, data: bytes, *, mtime: float) -> Path:
    path = model_dir / "checkpoints" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (mtime, mtime))
    return path


@pytest.mark.asyncio
async def test_auto_lru_evicts_oldest_recoverable_and_partials_preserves_wild_and_recent(make_local, tmp_path, monkeypatch):
    old_data = b"a" * 40
    mid_data = b"b" * 40
    new_data = b"c" * 40
    wild_data = b"w" * 50
    dl_data = b"d" * 30

    catalog = [
        _catalog_row("old.safetensors", old_data, drive_id=None),
        _catalog_row("mid.safetensors", mid_data, drive_id=None),
        _catalog_row("recent.safetensors", new_data, drive_id=None),
        _catalog_row("incoming.safetensors", dl_data, drive_id=None),
    ]

    model_dir = tmp_path / "models"
    p_old = _seed_model(model_dir, "old.safetensors", old_data, mtime=100.0)
    p_mid = _seed_model(model_dir, "mid.safetensors", mid_data, mtime=200.0)
    p_recent = _seed_model(model_dir, "recent.safetensors", new_data, mtime=300.0)
    p_wild = _seed_model(model_dir, "wild.safetensors", wild_data, mtime=50.0)

    # Seed orphan partial file
    orphan = tmp_path / "model-transfers" / "orphan.partial"
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_bytes(b"p" * 15)

    # Dynamic simulated free space: base_free - sum(existing files in tmp_path)
    def calc_free(_path):
        used = sum(
            p.stat().st_size
            for p in (p_old, p_mid, p_recent, p_wild, orphan)
            if p.exists()
        )
        # Initially used = 40+40+40+50+15 = 185; base=210 -> free=25.
        # Reserve=10, min_free_bytes=50, needed=30 -> target_free=80 -> deficit=55.
        # Deleting orphan (15) + old (40) frees 55 -> free=80, reaching target!
        return SimpleNamespace(total=500, used=used, free=max(0, 210 - used))

    monkeypatch.setattr(shutil, "disk_usage", calc_free)

    local = make_local(
        lambda _req: _media(dl_data),
        catalog,
        local_auto_cleanup=True,
        local_min_free_bytes=50,
    )
    ident, task = local.submit({"prompt": _ckpt_graph("incoming.safetensors")})
    rows = await task
    assert rows[0]["state"] == "ready"
    assert (model_dir / "checkpoints" / "incoming.safetensors").read_bytes() == dl_data
    assert not orphan.exists()
    assert not p_old.exists()
    assert p_mid.exists()
    assert p_recent.exists()
    assert p_wild.exists()

    st = local.status(ident)
    assert st["state"] == "ready"
    assert len(st["evicted"]) == 1
    assert st["evicted"][0]["name"] == "old.safetensors"


@pytest.mark.asyncio
async def test_auto_lru_allows_download_on_small_disk_when_above_hard_reserve(make_local, tmp_path, monkeypatch):
    old_data = b"a" * 30
    dl_data = b"d" * 20
    catalog = [
        _catalog_row("old.safetensors", old_data, drive_id=None),
        _catalog_row("incoming.safetensors", dl_data, drive_id=None),
    ]
    model_dir = tmp_path / "models"
    p_old = _seed_model(model_dir, "old.safetensors", old_data, mtime=100.0)

    def calc_free(_path):
        used = p_old.stat().st_size if p_old.exists() else 0
        # Before evict: free = 45 - 30 = 15 (< RESERVE 10 + needed 20 = 30).
        # After evict old (30): free = 45 (>= hard 30, even though < min_free 200 + 20 = 220).
        return SimpleNamespace(total=100, used=used, free=45 - used)

    monkeypatch.setattr(shutil, "disk_usage", calc_free)
    local = make_local(
        lambda _req: _media(dl_data),
        catalog,
        local_auto_cleanup=True,
        local_min_free_bytes=200,
    )
    _, task = local.submit({"prompt": _ckpt_graph("incoming.safetensors")})
    rows = await task
    assert rows[0]["state"] == "ready"
    assert not p_old.exists()


@pytest.mark.asyncio
async def test_auto_cleanup_disabled_never_evicts_and_raises_disk_space_error(make_local, tmp_path, monkeypatch):
    old_data = b"a" * 40
    dl_data = b"d" * 25
    catalog = [
        _catalog_row("old.safetensors", old_data, drive_id=None),
        _catalog_row("incoming.safetensors", dl_data, drive_id=None),
    ]
    model_dir = tmp_path / "models"
    p_old = _seed_model(model_dir, "old.safetensors", old_data, mtime=100.0)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(total=200, used=180, free=20))

    local = make_local(
        lambda _req: pytest.fail("should abort before downloading"),
        catalog,
        local_auto_cleanup=False,
        local_min_free_bytes=50,
    )
    _, task = local.submit({"prompt": _ckpt_graph("incoming.safetensors")})
    rows = await task
    assert rows[0]["state"] == "failed"
    assert rows[0]["disk_space_limit"] is True
    assert p_old.exists()


@pytest.mark.asyncio
async def test_auto_lru_skips_models_referenced_by_comfy_queue(make_local, tmp_path, monkeypatch):
    old_data = b"a" * 40
    mid_data = b"b" * 40
    dl_data = b"d" * 20
    catalog = [
        _catalog_row("queued_old.safetensors", old_data, drive_id=None),
        _catalog_row("idle_mid.safetensors", mid_data, drive_id=None),
        _catalog_row("incoming.safetensors", dl_data, drive_id=None),
    ]
    model_dir = tmp_path / "models"
    p_old = _seed_model(model_dir, "queued_old.safetensors", old_data, mtime=100.0)
    p_mid = _seed_model(model_dir, "idle_mid.safetensors", mid_data, mtime=200.0)

    def calc_free(_path):
        used = sum(p.stat().st_size for p in (p_old, p_mid) if p.exists())
        # Initially free = 100 - 80 = 20; target_free = 40 + 20 = 60 -> deficit = 40
        return SimpleNamespace(total=200, used=used, free=100 - used)

    monkeypatch.setattr(shutil, "disk_usage", calc_free)
    running_entry = [1, "prompt-1", _ckpt_graph("queued_old.safetensors"), {}, ["2"]]
    local = make_local(
        lambda _req: _media(dl_data),
        catalog,
        queue_provider=lambda: ([running_entry], []),
        local_auto_cleanup=True,
        local_min_free_bytes=40,
    )
    _, task = local.submit({"prompt": _ckpt_graph("incoming.safetensors")})
    rows = await task
    assert rows[0]["state"] == "ready"
    assert p_old.exists(), "queued model must be protected from LRU eviction"
    assert not p_mid.exists(), "next-oldest idle model should be evicted instead"


@pytest.mark.asyncio
async def test_auto_lru_triggers_unload_when_mmap_holds_unlinked_space(make_local, tmp_path, monkeypatch):
    old_data = b"a" * 50
    keep_data = b"b" * 50
    dl_data = b"d" * 20
    catalog = [
        _catalog_row("old.safetensors", old_data, drive_id=None),
        _catalog_row("keep.safetensors", keep_data, drive_id=None),
        _catalog_row("incoming.safetensors", dl_data, drive_id=None),
    ]
    model_dir = tmp_path / "models"
    p_old = _seed_model(model_dir, "old.safetensors", old_data, mtime=100.0)
    p_keep = _seed_model(model_dir, "keep.safetensors", keep_data, mtime=200.0)

    unloaded = {"called": 0}

    def fake_unload():
        unloaded["called"] += 1

    def calc_free(_path):
        # Simulate Linux mmap: deleting p_old does not raise disk_usage().free until unload_fn() runs!
        if unloaded["called"] > 0 and not p_old.exists():
            return SimpleNamespace(total=200, used=130, free=70)
        return SimpleNamespace(total=200, used=180, free=20)

    monkeypatch.setattr(shutil, "disk_usage", calc_free)
    local = make_local(
        lambda _req: _media(dl_data),
        catalog,
        queue_provider=lambda: ([], []),
        unload_fn=fake_unload,
        local_auto_cleanup=True,
        local_min_free_bytes=40,  # target_free = 40 + 20 = 60, deficit = 40 <= old(50)
    )
    _, task = local.submit({"prompt": _ckpt_graph("incoming.safetensors")})
    rows = await task
    assert rows[0]["state"] == "ready"
    assert unloaded["called"] == 1
    assert not p_old.exists()
    # Logic byte stop prevented wiping p_keep even though disk_usage didn't grow before unload!
    assert p_keep.exists()


@pytest.mark.asyncio
async def test_restore_never_triggers_auto_eviction(make_local, tmp_path, monkeypatch):
    old_data = b"a" * 40
    dl_data = b"d" * 30
    catalog = [
        _catalog_row("old.safetensors", old_data, drive_id=None),
        _catalog_row("incoming.safetensors", dl_data, drive_id=None),
    ]
    model_dir = tmp_path / "models"
    p_old = _seed_model(model_dir, "old.safetensors", old_data, mtime=100.0)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(total=200, used=185, free=15))

    local = make_local(
        lambda _req: pytest.fail("restore should stop on disk limit without evicting"),
        catalog,
        local_auto_cleanup=True,
        local_min_free_bytes=50,
    )
    ident, task = local.submit_restore([{"category": "checkpoints", "name": "incoming.safetensors", "last_used_at": 500.0}])
    await task
    st = local.status(ident)
    assert st["state"] == "partial_disk_limit"
    assert p_old.exists()


def test_storage_overview_and_manual_cleanup_models_partials_temp_and_hf_cache(make_local, tmp_path):
    rec_data = b"r" * 64
    rec2_data = b"s" * 32
    wild_data = b"w" * 48
    catalog = [
        _catalog_row("rec_old.safetensors", rec_data, drive_id="drv-1"),
        _catalog_row("rec_new.safetensors", rec2_data, drive_id=None),
    ]
    model_dir = tmp_path / "models"
    p_rec_old = _seed_model(model_dir, "rec_old.safetensors", rec_data, mtime=100.0)
    p_rec_new = _seed_model(model_dir, "rec_new.safetensors", rec2_data, mtime=300.0)
    p_wild = _seed_model(model_dir, "wild.safetensors", wild_data, mtime=50.0)

    # Orphan partial
    p_partial = tmp_path / "model-transfers" / "stale.partial"
    p_partial.parent.mkdir(parents=True, exist_ok=True)
    p_partial.write_bytes(b"p" * 20)

    # ComfyUI temp
    temp_dir = tmp_path / "temp"
    temp_dir.mkdir()
    (temp_dir / "preview_01.png").write_bytes(b"t" * 25)

    # HF cache with hub data + token credential that MUST be preserved
    hf_dir = tmp_path / "hf_cache"
    (hf_dir / "hub" / "models--org--x" / "blobs").mkdir(parents=True)
    (hf_dir / "hub" / "models--org--x" / "blobs" / "abc").write_bytes(b"h" * 70)
    (hf_dir / "token").write_text("hf_secret_token")
    (hf_dir / "stored_tokens").write_text("hf_secret_stored")

    queue_state = {"running": []}
    unloaded = {"count": 0}
    local = make_local(
        lambda _req: _media(b""),
        catalog,
        queue_provider=lambda: (queue_state["running"], []),
        unload_fn=lambda: unloaded.__setitem__("count", unloaded["count"] + 1),
        temp_dir=temp_dir,
        hf_cache_dir=hf_dir,
        local_auto_cleanup=True,
        local_min_free_gb=25,
    )

    overview = local.storage_overview()
    assert overview["disk"]["auto_cleanup_enabled"] is True
    assert overview["disk"]["min_free_gb"] == 25
    assert overview["summary"]["recoverable_models_count"] == 2
    assert overview["summary"]["recoverable_models_bytes"] == 96
    assert overview["summary"]["wild_models_count"] == 1
    assert overview["summary"]["wild_models_bytes"] == 48
    assert overview["summary"]["partial_transfers_count"] == 1
    assert overview["summary"]["partial_transfers_bytes"] == 20
    assert overview["summary"]["comfy_temp_count"] == 1
    assert overview["summary"]["comfy_temp_bytes"] == 25
    assert overview["summary"]["hf_cache_count"] == 1
    assert overview["summary"]["hf_cache_bytes"] == 70

    # Deleting wild model without allow_wild must fail cleanly
    with pytest.raises(native_models.ModelError, match="野模型"):
        local.cleanup_storage({"models": [{"category": "checkpoints", "name": "wild.safetensors"}]})
    assert p_wild.exists()

    # Running queue blocks temp cleanup with warning, while partials & HF cache clean safely
    queue_state["running"] = [[1, "p1", _ckpt_graph("rec_new.safetensors"), {}, ["2"]]]
    res1 = local.cleanup_storage({
        "clean_partials": True,
        "clean_comfy_temp": True,
        "clean_hf_cache": True,
        "models": [{"category": "checkpoints", "name": "rec_new.safetensors"}],
    })
    assert res1["partials_deleted"] == 1
    assert res1["hf_cache_files_deleted"] == 1
    assert res1["temp_files_deleted"] == 0
    assert any("temp" in w for w in res1["warnings"])
    assert len(res1["skipped_active"]) == 1
    assert p_rec_new.exists()
    assert not p_partial.exists()
    assert (temp_dir / "preview_01.png").exists()
    # HF token files MUST survive HF cache cleanup
    assert (hf_dir / "token").read_text() == "hf_secret_token"
    assert (hf_dir / "stored_tokens").read_text() == "hf_secret_stored"
    assert not (hf_dir / "hub" / "models--org--x" / "blobs" / "abc").exists()

    # Queue idle -> temp cleanup + wild deletion (with allow_wild) + LRU clear all + unload_models_after
    queue_state["running"] = []
    res2 = local.cleanup_storage({
        "clean_comfy_temp": True,
        "models": [{"category": "checkpoints", "name": "wild.safetensors"}],
        "allow_wild": True,
        "evict_recoverable_lru": {"all": True},
        "unload_models_after": True,
    })
    assert res2["temp_files_deleted"] == 1
    assert temp_dir.is_dir() and not list(temp_dir.iterdir())
    assert res2["deleted_models_count"] == 3
    assert res2["unloaded_models"] is True
    assert unloaded["count"] == 1
    assert not p_wild.exists() and not p_rec_old.exists() and not p_rec_new.exists()
    assert res2["storage"]["summary"]["recoverable_models_count"] == 0
    assert res2["storage"]["summary"]["wild_models_count"] == 0


def test_native_routes_storage_and_cleanup_proxy_and_status_policy(monkeypatch):
    from app.common import APIError, current_user
    from fastapi.responses import JSONResponse

    app = FastAPI()

    @app.exception_handler(APIError)
    async def handle_api_error(_request, exc: APIError):
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)

    app.include_router(native_router)
    app.dependency_overrides[current_user] = lambda: {"id": "owner", "role": "admin", "api_client": True}

    lease = {
        "id": "lease-local-1",
        "owner_id": "owner",
        "native_ready": True,
        "native_model_storage": {"model_storage_mode": "local", "cache_gb": 20, "cache_max_age_minutes": 60},
    }
    app.state.repo = SimpleNamespace(store=SimpleNamespace(get=lambda *a, **k: None))

    monkeypatch.setattr(settings, "native_comfy_local_auto_cleanup", True)
    monkeypatch.setattr(settings, "native_comfy_local_min_free_gb", 35)
    monkeypatch.setattr(native, "active_lease", lambda repo, owner: lease)
    monkeypatch.setattr(native, "lease_storage", lambda repo, item: item["native_model_storage"])
    monkeypatch.setattr(native, "begin_write", lambda *a, **k: None)
    monkeypatch.setattr(native, "update_write", lambda *a, **k: None)

    async def fake_backend_async(repo, owner, item, _app):
        return "http://127.0.0.1:8188", {"Authorization": "Bearer x"}

    monkeypatch.setattr(native, "backend_async", fake_backend_async)
    monkeypatch.setattr(native, "model_channel_for", lambda *a, **k: "chan-token")

    recorded = []

    def handler(req: httpx.Request):
        recorded.append((req.method, req.url.path, req.headers.get("X-Studio-Model-Channel"), req.content.decode()))
        if req.url.path == "/studio_native/models/storage":
            return httpx.Response(200, json={"disk": {"free_bytes": 1234}, "summary": {}})
        if req.url.path == "/studio_native/models/cleanup":
            return httpx.Response(200, json={"deleted_models_count": 1, "storage": {"disk": {"free_bytes": 5678}}})
        return httpx.Response(404)

    from app import native_routes

    orig_http_client = native_routes._http_client

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def fake_http_client(_app, timeout=20):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            yield c

    monkeypatch.setattr(native_routes, "_http_client", fake_http_client)
    try:
        with TestClient(app) as client:
            r_get = client.get("/api/gpu/native/storage")
            assert r_get.status_code == 200
            assert r_get.json()["data"]["disk"]["free_bytes"] == 1234

            r_bad = client.post("/api/gpu/native/storage/cleanup", json={"bogus": True})
            assert r_bad.status_code == 422

            r_clean = client.post("/api/gpu/native/storage/cleanup", json={"clean_partials": True})
            assert r_clean.status_code == 200
            assert r_clean.json()["data"]["deleted_models_count"] == 1

            # Non-local mode returns 409
            lease["native_model_storage"]["model_storage_mode"] = "drive_mount"
            r_conflict = client.get("/api/gpu/native/storage")
            assert r_conflict.status_code == 409
    finally:
        monkeypatch.setattr(native_routes, "_http_client", orig_http_client)

    assert [item[1] for item in recorded] == ["/studio_native/models/storage", "/studio_native/models/cleanup"]
    assert all(item[2] == "chan-token" for item in recorded)


@pytest.mark.asyncio
async def test_install_exposes_signed_storage_and_cleanup_routes(tmp_path, monkeypatch):
    import sys

    class FakeNotFound(Exception):
        pass

    def fake_json_response(payload, status=200):
        return SimpleNamespace(status=status, content_type="application/json", body=json.dumps(payload).encode())

    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(web=SimpleNamespace(middleware=lambda fn: fn, json_response=fake_json_response, HTTPNotFound=FakeNotFound)),
    )
    monkeypatch.setattr(native_models, "RESERVE", 10)
    models_dir = tmp_path / "models"
    (models_dir / "checkpoints").mkdir(parents=True)
    temp_dir = tmp_path / "temp"
    temp_dir.mkdir()
    (temp_dir / "junk.png").write_bytes(b"x" * 16)

    data = b"m" * 32
    ckpt = models_dir / "checkpoints" / "a.safetensors"
    ckpt.write_bytes(data)

    (tmp_path / "local-model-config.json").write_text(json.dumps({
        "channel": "secret-chan",
        "catalog": [_catalog_row("a.safetensors", data, drive_id="drv-a")],
        "drive_auth": {},
        "tokens": {},
        "local_auto_cleanup": True,
        "local_min_free_gb": 22,
    }))

    routes = {}

    class FakeRoutes:
        def get(self, path):
            def dec(fn):
                routes[("GET", path)] = fn
                return fn
            return dec

        def post(self, path):
            def dec(fn):
                routes[("POST", path)] = fn
                return fn
            return dec

    unloaded_flags = []

    class FakeQueue:
        def get_current_queue(self):
            return ([], [])

        def set_flag(self, name, value):
            unloaded_flags.append((name, value))

    server = SimpleNamespace(
        routes=FakeRoutes(),
        app=SimpleNamespace(middlewares=[]),
        prompt_queue=FakeQueue(),
        port=8188,
    )
    folder_paths = SimpleNamespace(
        models_dir=str(models_dir),
        folder_names_and_paths={"checkpoints": ([str(models_dir / "checkpoints")], {".safetensors"})},
        filename_list_cache={"checkpoints": ["a.safetensors"]},
        add_model_folder_path=lambda *a, **k: None,
        get_output_directory=lambda: str(tmp_path / "output"),
        get_temp_directory=lambda: str(temp_dir),
    )

    installed = native_models.install(server, tmp_path, folder_paths, node_types=None)
    assert installed.auto_cleanup_enabled is True
    assert installed.min_free_gb == 22

    # Unsigned requests must 404
    with pytest.raises(FakeNotFound):
        await routes[("GET", "/studio_native/models/storage")](SimpleNamespace(headers={}))
    with pytest.raises(FakeNotFound):
        await routes[("POST", "/studio_native/models/cleanup")](SimpleNamespace(headers={}))

    # Signed GET /storage
    resp = await routes[("GET", "/studio_native/models/storage")](
        SimpleNamespace(headers={"X-Studio-Model-Channel": "secret-chan"})
    )
    body = json.loads(resp.body)
    assert body["disk"]["min_free_gb"] == 22
    assert body["summary"]["recoverable_models_count"] == 1
    assert body["summary"]["comfy_temp_count"] == 1

    # Signed POST /cleanup
    async def clean_json():
        return {
            "evict_recoverable_lru": {"all": True},
            "clean_comfy_temp": True,
            "unload_models_after": True,
        }

    resp2 = await routes[("POST", "/studio_native/models/cleanup")](
        SimpleNamespace(headers={"X-Studio-Model-Channel": "secret-chan"}, json=clean_json)
    )
    body2 = json.loads(resp2.body)
    assert body2["deleted_models_count"] == 1
    assert body2["temp_files_deleted"] == 1
    assert body2["unloaded_models"] is True
    assert unloaded_flags == [("unload_models", True)]
    assert folder_paths.filename_list_cache == {}
    assert not ckpt.exists()


@pytest.mark.asyncio
async def test_prepare_studio_records_usage_for_lru(make_local, tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    ckpt = model_dir / "checkpoints" / "studio_base.safetensors"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"s" * 24)

    local = make_local(lambda _req: _media(b""), [])

    monkeypatch.setattr(native_models.studio_worker, "_drive_cache", lambda _p: None)
    monkeypatch.setattr(native_models.studio_worker, "_lora_drive_cache", lambda _p: None)
    monkeypatch.setattr(
        native_models.studio_worker,
        "_restore_weights",
        lambda *a, **kw: [{"target": "checkpoints/studio_base.safetensors", "source": "local", "sha256": "a" * 64}],
    )
    monkeypatch.setattr(native_models.studio_worker, "_restore_user_loras", lambda *a, **kw: [])

    paths = {}
    weights = [{"target": "checkpoints/studio_base.safetensors", "size": 24, "sha256": "a" * 64, "drive_file_id": "drv-studio"}]
    rows = await local.prepare_studio(
        weights,
        [],
        {"use_drive_cache": True},
        lambda _rows, require_files: {"checkpoints/studio_base.safetensors": ckpt},
        paths,
        60,
    )
    assert rows[0]["state"] == "ready"
    assert "checkpoints/studio_base.safetensors" in local.usage_records
    rec = local.usage_records["checkpoints/studio_base.safetensors"]
    assert rec["drive_file_id"] == "drv-studio"
    assert rec["last_used_at"] > 0


@pytest.mark.asyncio
async def test_auto_lru_does_not_evict_same_path_same_size_mismatched_sha256(make_local, tmp_path, monkeypatch):
    """P1-1: local file with same path & size but different SHA-256 is unique (wild) and must never be evicted."""
    registered_data = b"A" * 64
    local_unique_data = b"B" * 64  # exact same size, different SHA-256
    evictable_data = b"C" * 64
    dl_data = b"D" * 30

    catalog = [
        _catalog_row("custom.safetensors", registered_data, drive_id="drv-1"),
        _catalog_row("evictable.safetensors", evictable_data, drive_id="drv-2"),
        _catalog_row("incoming.safetensors", dl_data, drive_id=None),
    ]
    model_dir = tmp_path / "models"
    p_unique = _seed_model(model_dir, "custom.safetensors", local_unique_data, mtime=50.0)
    p_evictable = _seed_model(model_dir, "evictable.safetensors", evictable_data, mtime=200.0)

    def calc_free(_path):
        used = sum(p.stat().st_size for p in (p_unique, p_evictable) if p.exists())
        # Initial used=128, base=150 -> free=22; target_free = 50 + 30 = 80 -> deficit=58.
        return SimpleNamespace(total=300, used=used, free=max(0, 150 - used))

    monkeypatch.setattr(shutil, "disk_usage", calc_free)

    local = make_local(
        lambda _req: _media(dl_data),
        catalog,
        local_auto_cleanup=True,
        local_min_free_bytes=50,
    )

    inv = local.scan_inventory()
    assert inv["wild_models"] == ["checkpoints/custom.safetensors"]
    assert [m["name"] for m in inv["recoverable_models"]] == ["evictable.safetensors"]

    _, task = local.submit({"prompt": _ckpt_graph("incoming.safetensors")})
    rows = await task
    assert rows[0]["state"] == "ready"
    assert p_unique.exists() and p_unique.read_bytes() == local_unique_data
    assert not p_evictable.exists()

    # Manual deletion without allow_wild must also reject the mismatched file.
    with pytest.raises(native_models.ModelError, match="野模型"):
        local.cleanup_storage({"models": [{"category": "checkpoints", "name": "custom.safetensors"}]})
    assert p_unique.exists()


@pytest.mark.asyncio
async def test_auto_lru_and_cleanup_protect_queued_stem_matched_lora_in_subdir(make_local, tmp_path, monkeypatch):
    """P1-2: queued LoraManager extensionless ref 'demo' must protect 'subdir/demo.safetensors'."""
    lora_data = b"L" * 50
    idle_data = b"I" * 50
    dl_data = b"D" * 20

    lora_row = {
        "model_type": "loras",
        "filename": "demo.safetensors",
        "relative_path": "subdir/demo.safetensors",
        "sha256": hashlib.sha256(lora_data).hexdigest(),
        "size": len(lora_data),
        "drive_file_id": "drv-lora",
        "account": "drive-account",
    }
    catalog = [
        lora_row,
        _catalog_row("idle.safetensors", idle_data, drive_id=None),
        _catalog_row("incoming.safetensors", dl_data, drive_id=None),
    ]
    model_dir = tmp_path / "models"
    p_lora = model_dir / "loras" / "subdir" / "demo.safetensors"
    p_lora.parent.mkdir(parents=True, exist_ok=True)
    p_lora.write_bytes(lora_data)
    os.utime(p_lora, (50.0, 50.0))  # oldest on disk
    p_idle = _seed_model(model_dir, "idle.safetensors", idle_data, mtime=200.0)

    queued_lora_graph = {
        "1": {
            "class_type": "Lora Loader (LoraManager)",
            "inputs": {"text": "<lora:demo:0.8:0.8>"},
        },
        "2": {"class_type": "PreviewImage", "inputs": {"images": ["1", 0]}},
    }
    pending_entry = [1, "prompt-queued", queued_lora_graph, {}, ["2"]]

    def calc_free(_path):
        used = sum(p.stat().st_size for p in (p_lora, p_idle) if p.exists())
        return SimpleNamespace(total=300, used=used, free=max(0, 120 - used))

    monkeypatch.setattr(shutil, "disk_usage", calc_free)

    local = make_local(
        lambda _req: _media(dl_data),
        catalog,
        queue_provider=lambda: ([], [pending_entry]),
        local_auto_cleanup=True,
        local_min_free_bytes=40,
    )

    overview = local.storage_overview()
    lora_overview = next(r for r in overview["recoverable_models"] if r["name"] == "subdir/demo.safetensors")
    assert lora_overview["active"] is True

    # Manual cleanup must skip the queued LoRA.
    res_manual = local.cleanup_storage({"models": [{"category": "loras", "name": "subdir/demo.safetensors"}]})
    assert len(res_manual["skipped_active"]) == 1
    assert p_lora.exists()

    # Auto LRU must keep queued subdir LoRA and evict idle checkpoint instead.
    _, task = local.submit({"prompt": _ckpt_graph("incoming.safetensors")})
    rows = await task
    assert rows[0]["state"] == "ready"
    assert p_lora.exists()
    assert not p_idle.exists()


def test_cleanup_storage_validates_all_params_before_deleting_any_files(make_local, tmp_path):
    """P2-1: invalid target_free_gb must reject before deleting partials, temp, hf cache, or models."""
    rec_data = b"r" * 40
    catalog = [_catalog_row("rec.safetensors", rec_data, drive_id="drv-1")]
    model_dir = tmp_path / "models"
    p_rec = _seed_model(model_dir, "rec.safetensors", rec_data, mtime=100.0)

    p_partial = tmp_path / "model-transfers" / "stale.partial"
    p_partial.parent.mkdir(parents=True, exist_ok=True)
    p_partial.write_bytes(b"p" * 20)

    temp_dir = tmp_path / "temp"
    temp_dir.mkdir()
    p_temp = temp_dir / "preview.png"
    p_temp.write_bytes(b"t" * 16)

    hf_dir = tmp_path / "hf_cache"
    p_hf = hf_dir / "hub" / "blob1"
    p_hf.parent.mkdir(parents=True, exist_ok=True)
    p_hf.write_bytes(b"h" * 16)

    local = make_local(
        lambda _req: _media(b""),
        catalog,
        queue_provider=lambda: ([], []),
        temp_dir=temp_dir,
        hf_cache_dir=hf_dir,
    )

    for bad_gb in (-1, 0, 1001, True, float("nan"), "not-a-number"):
        with pytest.raises(native_models.ModelError):
            local.cleanup_storage({
                "models": [{"category": "checkpoints", "name": "rec.safetensors"}],
                "clean_partials": True,
                "clean_comfy_temp": True,
                "clean_hf_cache": True,
                "evict_recoverable_lru": {"target_free_gb": bad_gb},
            })
        assert p_rec.exists()
        assert p_partial.exists()
        assert p_temp.exists()
        assert p_hf.exists()


def test_legacy_unhashed_drive_entry_treated_as_wild_in_overview_and_manual_cleanup(make_local, tmp_path):
    """P1: legacy Drive record lacking SHA-256/MD5 must be treated as wild in overview and manual delete."""
    local_unique_data = b"U" * 64
    catalog = [
        {
            "model_type": "checkpoints",
            "filename": "legacy.safetensors",
            "relative_path": "legacy.safetensors",
            "size": len(local_unique_data),
            "drive_file_id": "drv-legacy-no-hash",
            "account": "drive-account",
        }
    ]
    model_dir = tmp_path / "models"
    p_legacy = _seed_model(model_dir, "legacy.safetensors", local_unique_data, mtime=100.0)

    local = make_local(lambda _req: _media(b""), catalog, queue_provider=lambda: ([], []))

    overview = local.storage_overview()
    assert overview["summary"]["recoverable_models_count"] == 0
    assert overview["summary"]["wild_models_count"] == 1
    assert [m["name"] for m in overview["wild_models"]] == ["legacy.safetensors"]

    # Manual delete without allow_wild must reject.
    with pytest.raises(native_models.ModelError, match="野模型"):
        local.cleanup_storage({"models": [{"category": "checkpoints", "name": "legacy.safetensors"}]})
    assert p_legacy.exists()

    # Manual LRU evict all must not delete unverified legacy file.
    res_lru = local.cleanup_storage({"evict_recoverable_lru": {"all": True}})
    assert res_lru["deleted_models_count"] == 0
    assert p_legacy.exists()

    # Explicit allow_wild=True still permits user-confirmed deletion.
    res_allow = local.cleanup_storage({
        "models": [{"category": "checkpoints", "name": "legacy.safetensors"}],
        "allow_wild": True,
    })
    assert res_allow["deleted_models_count"] == 1
    assert not p_legacy.exists()


@pytest.mark.asyncio
async def test_prompt_handoff_protects_until_enqueue_completes_and_queue_errors_block_cleanup(tmp_path, monkeypatch):
    """P1: /prompt handoff must keep protection until handler finishes, and unknown queue state must block deletion."""
    import sys

    class FakeNotFound(Exception):
        pass

    def fake_json_response(payload, status=200):
        return SimpleNamespace(status=status, content_type="application/json", body=json.dumps(payload).encode())

    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(web=SimpleNamespace(middleware=lambda fn: fn, json_response=fake_json_response, HTTPNotFound=FakeNotFound)),
    )
    monkeypatch.setattr(native_models, "RESERVE", 10)

    models_dir = tmp_path / "models"
    (models_dir / "checkpoints").mkdir(parents=True)
    data = b"M" * 48
    ckpt = models_dir / "checkpoints" / "a.safetensors"
    ckpt.write_bytes(data)

    (tmp_path / "local-model-config.json").write_text(json.dumps({
        "channel": "secret-chan",
        "catalog": [_catalog_row("a.safetensors", data, drive_id="drv-a")],
        "drive_auth": {},
        "tokens": {},
        "local_auto_cleanup": True,
        "local_min_free_gb": 20,
    }))

    routes = {}

    class FakeRoutes:
        def get(self, path):
            def dec(fn):
                routes[("GET", path)] = fn
                return fn
            return dec

        def post(self, path):
            def dec(fn):
                routes[("POST", path)] = fn
                return fn
            return dec

    queue_broken = {"broken": False}

    class FakeQueue:
        def get_current_queue(self):
            if queue_broken["broken"]:
                raise RuntimeError("queue endpoint down")
            return ([], [])

        def set_flag(self, _name, _value):
            pass

    server = SimpleNamespace(
        routes=FakeRoutes(),
        app=SimpleNamespace(middlewares=[]),
        prompt_queue=FakeQueue(),
        port=8188,
    )
    folder_paths = SimpleNamespace(
        models_dir=str(models_dir),
        folder_names_and_paths={"checkpoints": ([str(models_dir / "checkpoints")], {".safetensors"})},
        filename_list_cache={"checkpoints": ["a.safetensors"]},
        add_model_folder_path=lambda *a, **k: None,
        get_output_directory=lambda: str(tmp_path / "output"),
        get_temp_directory=lambda: str(tmp_path / "temp"),
    )

    installed = native_models.install(server, tmp_path, folder_paths, node_types=None)
    middleware = server.app.middlewares[0]
    prompt_body = {"prompt": _ckpt_graph("a.safetensors")}

    async def prep_json():
        return {"workflow": prompt_body, "catalog": installed.catalog}

    prep_resp = await routes[("POST", "/studio_native/models/prepare")](
        SimpleNamespace(headers={"X-Studio-Model-Channel": "secret-chan"}, json=prep_json)
    )
    prep_id = json.loads(prep_resp.body)["id"]
    await installed.jobs[prep_id][0]

    observed_during_enqueue = {}

    async def enqueue_handler(_req):
        # Simulate concurrent cleanup hitting right before ComfyUI actually enqueues the prompt.
        res_clean = installed.cleanup_storage({
            "models": [{"category": "checkpoints", "name": "a.safetensors"}],
            "evict_recoverable_lru": {"all": True},
        })
        observed_during_enqueue["res"] = res_clean
        observed_during_enqueue["exists_in_handler"] = ckpt.exists()
        return fake_json_response({"prompt_id": "p-1"}, status=200)

    async def prompt_json():
        return prompt_body

    prompt_req = SimpleNamespace(
        method="POST",
        path="/prompt",
        headers={
            "X-Studio-Model-Channel": "secret-chan",
            "X-Studio-Model-Prepared": prep_id,
        },
        json=prompt_json,
    )
    resp = await middleware(prompt_req, enqueue_handler)
    assert resp.status == 200
    assert observed_during_enqueue["exists_in_handler"] is True
    assert observed_during_enqueue["res"]["deleted_models_count"] == 0
    assert len(observed_during_enqueue["res"]["skipped_active"]) == 1
    assert ckpt.exists()
    # After handler finishes, handoff entry is cleaned up (no leak).
    assert prep_id not in installed._handoff_paths

    # When queue query fails (queue_known=False), both auto LRU and manual cleanup must refuse to delete models.
    queue_broken["broken"] = True
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(total=200, used=190, free=10))
    with pytest.raises(native_models.DiskSpaceError):
        installed.evict_for_space(20, allow_evict=True)
    assert ckpt.exists()

    res_unknown_q = installed.cleanup_storage({
        "models": [{"category": "checkpoints", "name": "a.safetensors"}],
        "evict_recoverable_lru": {"all": True},
    })
    assert res_unknown_q["deleted_models_count"] == 0
    assert len(res_unknown_q["skipped_active"]) == 1
    assert any("队列状态未知" in w for w in res_unknown_q["warnings"])
    assert ckpt.exists()


@pytest.mark.asyncio
async def test_cleanup_started_before_prompt_enqueue_does_not_delete_newly_enqueued_model(tmp_path, monkeypatch):
    """P1: cleanup that starts when queue is empty must re-check before unlinking and spare newly enqueued prompts."""
    import asyncio
    import sys
    import threading

    class FakeNotFound(Exception):
        pass

    def fake_json_response(payload, status=200):
        return SimpleNamespace(status=status, content_type="application/json", body=json.dumps(payload).encode())

    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(web=SimpleNamespace(middleware=lambda fn: fn, json_response=fake_json_response, HTTPNotFound=FakeNotFound)),
    )
    monkeypatch.setattr(native_models, "RESERVE", 10)

    models_dir = tmp_path / "models"
    (models_dir / "checkpoints").mkdir(parents=True)
    data = b"R" * 64
    ckpt = models_dir / "checkpoints" / "raced.safetensors"
    ckpt.write_bytes(data)

    (tmp_path / "local-model-config.json").write_text(json.dumps({
        "channel": "secret-chan",
        "catalog": [_catalog_row("raced.safetensors", data, drive_id="drv-r")],
        "drive_auth": {},
        "tokens": {},
        "local_auto_cleanup": True,
        "local_min_free_gb": 20,
    }))

    routes = {}

    class FakeRoutes:
        def get(self, path):
            def dec(fn):
                routes[("GET", path)] = fn
                return fn
            return dec

        def post(self, path):
            def dec(fn):
                routes[("POST", path)] = fn
                return fn
            return dec

    queue_pending: list = []

    class FakeQueue:
        def get_current_queue(self):
            return ([], list(queue_pending))

        def set_flag(self, _name, _value):
            pass

    server = SimpleNamespace(
        routes=FakeRoutes(),
        app=SimpleNamespace(middlewares=[]),
        prompt_queue=FakeQueue(),
        port=8188,
    )
    folder_paths = SimpleNamespace(
        models_dir=str(models_dir),
        folder_names_and_paths={"checkpoints": ([str(models_dir / "checkpoints")], {".safetensors"})},
        filename_list_cache={"checkpoints": ["raced.safetensors"]},
        add_model_folder_path=lambda *a, **k: None,
        get_output_directory=lambda: str(tmp_path / "output"),
        get_temp_directory=lambda: str(tmp_path / "temp"),
    )

    installed = native_models.install(server, tmp_path, folder_paths, node_types=None)
    middleware = server.app.middlewares[0]
    prompt_body = {"prompt": _ckpt_graph("raced.safetensors")}

    # Pause cleanup right after its initial scan_inventory(), while /prompt runs and enqueues the prompt!
    scan_entered = threading.Event()
    allow_delete = threading.Event()
    orig_scan = installed.scan_inventory
    paused_once = {"done": False}

    def pausing_scan(*args, **kwargs):
        res = orig_scan(*args, **kwargs)
        if kwargs.get("require_verified") and not paused_once["done"]:
            paused_once["done"] = True
            scan_entered.set()
            assert allow_delete.wait(timeout=5), "timed out waiting for /prompt to enqueue"
        return res

    monkeypatch.setattr(installed, "scan_inventory", pausing_scan)

    cleanup_result: dict = {}

    def run_cleanup():
        cleanup_result["res"] = installed.cleanup_storage({
            "models": [{"category": "checkpoints", "name": "raced.safetensors"}],
            "evict_recoverable_lru": {"all": True},
        })

    t_clean = threading.Thread(target=run_cleanup)
    t_clean.start()
    assert await asyncio.to_thread(scan_entered.wait, 5)

    # While cleanup is mid-flight with a stale empty-queue snapshot, submit /prompt and enqueue into ComfyUI.
    async def prompt_json():
        return prompt_body

    async def enqueue_handler(_req):
        queue_pending.append([1, "prompt-raced", prompt_body["prompt"], {}, ["2"]])
        return fake_json_response({"prompt_id": "prompt-raced"}, status=200)

    prompt_req = SimpleNamespace(
        method="POST",
        path="/prompt",
        headers={"X-Studio-Model-Channel": "secret-chan"},
        json=prompt_json,
    )
    resp = await middleware(prompt_req, enqueue_handler)
    assert resp.status == 200

    # Now let cleanup proceed to its deletion phase.
    allow_delete.set()
    await asyncio.to_thread(t_clean.join, 5)

    assert ckpt.exists(), "cleanup deleted a model required by a prompt enqueued after cleanup began"
    assert cleanup_result["res"]["deleted_models_count"] == 0
    assert len(cleanup_result["res"]["skipped_active"]) == 1


def test_cleanup_storage_requires_allow_wild_for_hidden_and_unverified_files(make_local, tmp_path):
    """Hidden or otherwise inventory-skipped files must be treated as wild and require allow_wild=True."""
    model_dir = tmp_path / "models"
    hidden_file = _seed_model(model_dir, ".hidden_model.safetensors", b"H" * 64, mtime=100.0)
    local = make_local(lambda _req: _media(b""), [], queue_provider=lambda: ([], []))

    with pytest.raises(native_models.ModelError, match="野模型"):
        local.cleanup_storage({"models": [{"category": "checkpoints", "name": ".hidden_model.safetensors"}]})
    assert hidden_file.exists()

    res = local.cleanup_storage({
        "models": [{"category": "checkpoints", "name": ".hidden_model.safetensors"}],
        "allow_wild": True,
    })
    assert res["deleted_models_count"] == 1
    assert res["deleted_models"][0]["wild"] is True
    assert not hidden_file.exists()


def test_clean_orphan_partials_rechecks_inflight_and_reserved_before_unlink(make_local, tmp_path, monkeypatch):
    """_clean_orphan_partials must re-check active inflight/reserved downloads under lock before unlinking."""
    local = make_local(lambda _req: _media(b""), [], queue_provider=lambda: ([], []))
    target_resumed = (tmp_path / "models" / "checkpoints" / "resumed.safetensors").resolve()
    resumed_key = hashlib.sha256(str(target_resumed).encode()).hexdigest() + ".partial"
    resumed_partial = local.partials / resumed_key
    resumed_partial.write_bytes(b"R" * 40)

    reserved_partial = local.partials / "reserved_midflight.partial"
    reserved_partial.write_bytes(b"V" * 32)

    stale_partial = local.partials / "truly_stale.partial"
    stale_partial.write_bytes(b"S" * 24)

    orig_list = local._list_orphan_partials

    def list_then_register_downloads():
        items = orig_list()
        # Simulate resumed download + reservation landing after scan but before unlink.
        with local._state_lock:
            local.inflight[target_resumed] = ("id-1", None, {"state": "downloading"})
            local._reserved_bytes[reserved_partial] = 32
        return items

    monkeypatch.setattr(local, "_list_orphan_partials", list_then_register_downloads)

    deleted, freed = local._clean_orphan_partials()
    assert deleted == 1
    assert freed == 24
    assert resumed_partial.exists()
    assert reserved_partial.exists()
    assert not stale_partial.exists()
