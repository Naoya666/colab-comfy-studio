"""Tests for global model download priority across settings API, native local mode,
creation mode (runtime dual-source enrichment), and image reverse downloads."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from pathlib import Path

import pytest
from app import native_model_api
from app.common import APIError
from app.compute_routes import router as compute_router
from app.db import Store
from app.gpu import mcp, native, native_lease_rules, native_models, reverse_worker, runtime_worker
from app.gpu.model_download_priority import (
    DEFAULT_PRIORITY,
    DRIVE_FIRST,
    EXTERNAL_FIRST,
    get_model_download_priority,
    model_download_priority_settings,
    save_model_download_priority_settings,
)
from app.gpu.model_sources import ModelError
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.testclient import TestClient

ADMIN = {"Authorization": "Bearer studio-admin"}


def _make_store(tmp_path: Path) -> Store:
    return Store(f"sqlite:///{tmp_path / 'studio.db'}")


def _make_safetensors(payload_bytes: bytes = b"\x00" * 16) -> bytes:
    header = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, len(payload_bytes)]}}).encode()
    return len(header).to_bytes(8, "little") + header + payload_bytes


# ---------------------------------------------------------------------------
# 1. Global setting persistence + HTTP API + live hot-sync
# ---------------------------------------------------------------------------


def test_download_priority_settings_persistence(tmp_path: Path):
    store = _make_store(tmp_path)
    owner = "owner"
    initial = model_download_priority_settings(store, owner)
    assert initial["priority"] == DEFAULT_PRIORITY == DRIVE_FIRST
    assert initial["updated_at"] is None
    assert get_model_download_priority(store, owner) == DRIVE_FIRST

    saved = save_model_download_priority_settings(store, owner, EXTERNAL_FIRST)
    assert saved["priority"] == EXTERNAL_FIRST
    assert saved["updated_at"] is not None
    assert get_model_download_priority(store, owner) == EXTERNAL_FIRST

    saved2 = save_model_download_priority_settings(store, owner, "drive_first")
    assert saved2["priority"] == DRIVE_FIRST

    with pytest.raises(ValueError):
        save_model_download_priority_settings(store, owner, "invalid_mode")


def test_download_priority_api_and_live_hot_sync(tmp_path: Path, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "studio_api_token", "studio-admin")
    store = _make_store(tmp_path)
    app = FastAPI()
    app.state.store = store
    app.include_router(compute_router)

    @app.exception_handler(APIError)
    async def _api_error(request, exc):
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)

    pushed: list[tuple[str, str, dict]] = []

    def fake_active_lease(_repo, _owner):
        return {"id": "lease-1", "owner_id": "owner", "native_ready": True, "native_draining": False}

    monkeypatch.setattr(native, "active_lease", fake_active_lease)
    monkeypatch.setattr(native_lease_rules, "restart_active", lambda _lease: False)
    monkeypatch.setattr(native, "lease_storage", lambda _repo, _lease: {"model_storage_mode": "local"})
    monkeypatch.setattr(native, "backend_for", lambda _repo, _owner: ("https://backend.example.com", {"CF-Access-Client-Id": "id"}))
    monkeypatch.setattr(native_model_api, "headers", lambda base, auth, lease, repo=None: {**auth, "X-Studio-Model-Channel": "chan"})
    monkeypatch.setattr(
        native_model_api,
        "runtime_context",
        lambda repo, lease, credentials=True: {
            "catalog": [],
            "download_priority": get_model_download_priority(repo, lease["owner_id"]),
        },
    )

    def fake_rpc_sync(method, base, auth, suffix, *, body=None, timeout=20, client=None):
        pushed.append((method, suffix, body))
        return {}

    monkeypatch.setattr(native_model_api, "rpc_sync", fake_rpc_sync)

    try:
        with TestClient(app) as client:
            r_get = client.get("/api/gpu/settings/model-download-priority", headers=ADMIN)
            assert r_get.status_code == 200
            assert r_get.json()["data"]["priority"] == DRIVE_FIRST

            r_put = client.put("/api/gpu/settings/model-download-priority", json={"priority": EXTERNAL_FIRST}, headers=ADMIN)
            assert r_put.status_code == 200
            data = r_put.json()["data"]
            assert data["priority"] == EXTERNAL_FIRST
            assert data["live_synced"] is True
            assert pushed == [("POST", "/catalog", {"catalog": [], "download_priority": EXTERNAL_FIRST})]

            # Push failure must NOT fail saving the setting
            def failing_rpc_sync(*args, **kwargs):
                raise RuntimeError("tunnel busy")

            monkeypatch.setattr(native_model_api, "rpc_sync", failing_rpc_sync)
            r_put2 = client.put("/api/gpu/settings/model-download-priority", json={"priority": DRIVE_FIRST}, headers=ADMIN)
            assert r_put2.status_code == 200
            assert r_put2.json()["data"]["priority"] == DRIVE_FIRST
            assert r_put2.json()["data"]["live_synced"] is False

            # Invalid value returns 422
            r_bad = client.put("/api/gpu/settings/model-download-priority", json={"priority": "unknown"}, headers=ADMIN)
            assert r_bad.status_code == 422
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 2. Native ComfyUI local mode priority + fallback + hot-sync
# ---------------------------------------------------------------------------


def _make_local_models(tmp_path: Path, priority: str = DRIVE_FIRST) -> tuple[native_models.LocalModels, Path]:
    root = tmp_path / "native-root"
    model_dir = tmp_path / "models"
    root.mkdir()
    model_dir.mkdir()
    config = {
        "channel": "secret-chan",
        "drive_account": "acc-1",
        "models_folder": "folder-1234567890",
        "drive_auth": {"acc-1": {"client_id": "cid", "client_secret": "csec", "refresh_token": "rt"}},
        "tokens": {"huggingface": "hf_tok"},
        "catalog": [],
        "download_priority": priority,
    }
    return native_models.LocalModels(root, model_dir, config), model_dir


def test_native_local_models_external_first_and_lazy_drive(tmp_path: Path, monkeypatch):
    local, model_dir = _make_local_models(tmp_path, priority=EXTERNAL_FIRST)
    raw = _make_safetensors()
    sha = hashlib.sha256(raw).hexdigest()
    md5 = hashlib.md5(raw).hexdigest()
    target = model_dir / "checkpoints" / "demo.safetensors"
    plan = {
        "url": "https://huggingface.co/org/repo/resolve/main/demo.safetensors",
        "source_kind": "huggingface",
        "drive": {"drive_file_id": "drivefileid12345", "account": "acc-1", "sha256": sha, "md5": md5, "size": len(raw)},
        "sha256": sha,
        "size": len(raw),
        "md5": md5,
    }
    calls: list[str] = []

    def fake_drive_token(_account):
        calls.append("drive_token")
        return "tok"

    def fake_transfer(url, dst, pl, update, *, drive_token=None, persist_provenance=False, **_kwargs):
        calls.append("drive" if drive_token else "external")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)

    monkeypatch.setattr(local, "drive_token", fake_drive_token)
    monkeypatch.setattr(local, "transfer", fake_transfer)

    status = {"category": "checkpoints", "name": "demo.safetensors", "state": "pending"}
    local.prepare_one(target, plan, status)
    assert status["state"] == "ready"
    assert status["source"] == "external"
    # Drive OAuth token must NOT have been fetched when external succeeded
    assert calls == ["external"]


def test_native_local_models_external_first_falls_back_to_drive(tmp_path: Path, monkeypatch):
    local, model_dir = _make_local_models(tmp_path, priority=EXTERNAL_FIRST)
    raw = _make_safetensors()
    sha = hashlib.sha256(raw).hexdigest()
    md5 = hashlib.md5(raw).hexdigest()
    target = model_dir / "checkpoints" / "demo.safetensors"
    plan = {
        "url": "https://civitai.com/api/download/models/12345",
        "source_kind": "civitai",
        "drive": {"drive_file_id": "drivefileid12345", "account": "acc-1", "sha256": sha, "md5": md5, "size": len(raw)},
        "sha256": sha,
        "size": len(raw),
        "md5": md5,
    }
    calls: list[str] = []

    monkeypatch.setattr(local, "drive_token", lambda _a: "tok")

    def fake_transfer(url, dst, pl, update, *, drive_token=None, persist_provenance=False, **_kwargs):
        if not drive_token:
            calls.append("external_fail")
            raise ModelError("来源限流，请稍后重试（HTTP 429）")
        calls.append("drive_ok")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)

    monkeypatch.setattr(local, "transfer", fake_transfer)

    status = {"category": "checkpoints", "name": "demo.safetensors", "state": "pending"}
    local.prepare_one(target, plan, status)
    assert status["state"] == "ready"
    assert status["source"] == "drive"
    assert "429" in status.get("fallback", "")
    assert calls == ["external_fail", "drive_ok"]


def test_native_local_models_disk_space_error_does_not_fallback(tmp_path: Path, monkeypatch):
    local, model_dir = _make_local_models(tmp_path, priority=EXTERNAL_FIRST)
    raw = _make_safetensors()
    sha = hashlib.sha256(raw).hexdigest()
    target = model_dir / "checkpoints" / "demo.safetensors"
    plan = {
        "url": "https://huggingface.co/org/repo/resolve/main/demo.safetensors",
        "source_kind": "huggingface",
        "drive": {"drive_file_id": "drivefileid12345", "account": "acc-1", "sha256": sha, "size": len(raw)},
        "sha256": sha,
        "size": len(raw),
        "md5": None,
    }
    calls: list[str] = []
    monkeypatch.setattr(local, "drive_token", lambda _a: calls.append("drive_token") or "tok")

    def fake_transfer(url, dst, pl, update, *, drive_token=None, persist_provenance=False, **_kwargs):
        calls.append("drive" if drive_token else "external")
        raise native_models.DiskSpaceError()

    monkeypatch.setattr(local, "transfer", fake_transfer)
    status = {"category": "checkpoints", "name": "demo.safetensors", "state": "pending"}
    local.prepare_one(target, plan, status)
    assert status["state"] == "failed"
    assert status.get("disk_space_limit") is True
    assert calls == ["external"]


def test_native_local_models_hot_modify_in_flight_keeps_snapshot_pending_uses_new(tmp_path: Path, monkeypatch):
    local, model_dir = _make_local_models(tmp_path, priority=DRIVE_FIRST)
    raw1 = _make_safetensors(b"\x01" * 16)
    raw2 = _make_safetensors(b"\x02" * 16)
    sha1, sha2 = hashlib.sha256(raw1).hexdigest(), hashlib.sha256(raw2).hexdigest()
    t1 = model_dir / "checkpoints" / "first.safetensors"
    t2 = model_dir / "checkpoints" / "second.safetensors"
    plan1 = {
        "url": "https://huggingface.co/org/repo/resolve/main/first.safetensors",
        "source_kind": "huggingface",
        "drive": {"drive_file_id": "drivefileid11111", "account": "acc-1", "sha256": sha1, "size": len(raw1)},
        "sha256": sha1,
        "size": len(raw1),
        "md5": None,
    }
    plan2 = {
        "url": "https://huggingface.co/org/repo/resolve/main/second.safetensors",
        "source_kind": "huggingface",
        "drive": {"drive_file_id": "drivefileid22222", "account": "acc-1", "sha256": sha2, "size": len(raw2)},
        "sha256": sha2,
        "size": len(raw2),
        "md5": None,
    }
    monkeypatch.setattr(local, "drive_token", lambda _a: "tok")

    started_first = threading.Event()
    allow_finish_first = threading.Event()
    sources_used: dict[str, str] = {}

    def fake_transfer(url, dst, pl, update, *, drive_token=None, persist_provenance=False, **_kwargs):
        if dst == t1:
            started_first.set()
            allow_finish_first.wait(timeout=5)
            sources_used["first"] = "drive" if drive_token else "external"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw1)
        else:
            sources_used["second"] = "drive" if drive_token else "external"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw2)

    monkeypatch.setattr(local, "transfer", fake_transfer)

    st1 = {"category": "checkpoints", "name": "first.safetensors", "state": "pending"}
    st2 = {"category": "checkpoints", "name": "second.safetensors", "state": "pending"}

    th = threading.Thread(target=local.prepare_one, args=(t1, plan1, st1))
    th.start()
    assert started_first.wait(timeout=5)

    # Hot-switch priority while first file is actively transferring
    local.set_download_priority(EXTERNAL_FIRST)
    allow_finish_first.set()
    th.join(timeout=5)

    # Next/pending model picks up the new priority immediately
    local.prepare_one(t2, plan2, st2)

    assert st1["state"] == "ready"
    assert st2["state"] == "ready"
    assert sources_used["first"] == "drive"
    assert sources_used["second"] == "external"


# ---------------------------------------------------------------------------
# 3. Creation mode dual-source enrichment + runtime_worker priority & security
# ---------------------------------------------------------------------------


def test_scheduler_enriches_creation_weights_and_mcp_payload(tmp_path: Path, monkeypatch):
    from app.config import settings
    from cryptography.fernet import Fernet

    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    store = _make_store(tmp_path)
    repo = Repository(store)
    owner = "owner"
    sha_civitai = hashlib.sha256(b"civitai-weight").hexdigest()
    sha_mismatch = hashlib.sha256(b"other-weight").hexdigest()

    repo.create("model_library", owner, {
        "model_type": "checkpoints",
        "filename": "civitai_ckpt.safetensors",
        "state": "ready",
        "drive_file_id": "drive_file_civitai_1",
        "sha256": sha_civitai,
        "size": 14,
        "source": "civitai",
        "external_source": {
            "url": "https://civitai.com/models/100?modelVersionId=200",
            "download_url": "https://civitai.com/api/download/models/200",
            "status": "verified",
        },
    })
    repo.create("model_library", owner, {
        "model_type": "loras",
        "filename": "mismatch.safetensors",
        "state": "ready",
        "drive_file_id": "drive_file_mismatch",
        "sha256": sha_mismatch,
        "size": 12,
        "external_source": {
            "download_url": "https://huggingface.co/org/repo/resolve/main/mismatch.safetensors",
            "status": "verified",
        },
    })
    from app.gpu.model_library import ModelLibrary

    lib = ModelLibrary(repo, owner)
    lib.save_token("civitai", "civ_secret_key")
    lib.save_token("huggingface", "hf_secret_key")
    lib.close()

    scheduler = Scheduler(repo, object(), clock=time.time)
    job = {
        "id": "job-1",
        "owner_id": owner,
        "provider": "colab",
        "snapshot": {
            "manifest": {
                "weight_files": [
                    {
                        "source": "drive",
                        "drive_file_id": "drive_file_civitai_1",
                        "sha256": sha_civitai,
                        "size": 14,
                        "target": "checkpoints/civitai_ckpt.safetensors",
                    },
                    {
                        "source": "drive",
                        "drive_file_id": "drive_file_mismatch",
                        "sha256": hashlib.sha256(b"different").hexdigest(),
                        "size": 12,
                        "target": "loras/mismatch.safetensors",
                    },
                ]
            }
        },
    }

    ext_sources, tokens = scheduler._weight_external_context(job)
    assert ext_sources == {
        "checkpoints/civitai_ckpt.safetensors": {
            "url": "https://civitai.com/api/download/models/200",
            "kind": "civitai",
        }
    }
    # Only civitai token is needed here; hf token is not sent unnecessarily
    assert tokens == {"civitai": "civ_secret_key"}

    payload = mcp.MCPGPUExecutor._payload(
        {
            **job,
            "download_priority": EXTERNAL_FIRST,
            "weight_external_sources": ext_sources,
            "source_tokens": tokens,
        },
        "exec-1",
        "/tmp/exec-1",
    )
    assert payload["download_priority"] == EXTERNAL_FIRST
    assert payload["weight_external_sources"] == ext_sources
    assert payload["source_tokens"] == tokens


def test_runtime_worker_restore_weights_drive_with_external_priority_and_fallback(tmp_path: Path, monkeypatch):
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    content = b"verified-civitai-bytes"
    sha = hashlib.sha256(content).hexdigest()
    md5 = hashlib.md5(content).hexdigest()
    manifest = {
        "weight_files": [
            {
                "source": "drive",
                "drive_file_id": "drivefileid123456",
                "sha256": sha,
                "size": len(content),
                "target": "checkpoints/civitai.safetensors",
            }
        ]
    }
    ext_sources = {
        "checkpoints/civitai.safetensors": {
            "url": "https://civitai.com/api/download/models/999",
            "kind": "civitai",
        }
    }

    class FakeCache:
        def __init__(self, *, fail_drive: bool = False):
            self.fail_drive = fail_drive
            self.calls: list[str] = []

        def _json(self, method, url):
            self.calls.append("drive_meta")
            if self.fail_drive:
                raise runtime_worker.WorkerError("drive 429")
            return {
                "id": "drivefileid123456",
                "trashed": False,
                "mimeType": "application/octet-stream",
                "size": len(content),
                "md5Checksum": md5,
            }

        def fetch(self, entry, dest, expected_sha256=None, label=""):
            self.calls.append("drive_fetch")
            dest.write_bytes(content)
            return sha, md5

    # Case 1: external_first succeeds without touching Drive
    ext_calls: list[str] = []

    def fake_ext_ok(url, dest, *, expected_sha256, expected_size, tokens=None, timeout=60.0, label=""):
        ext_calls.append(url)
        dest.write_bytes(content)
        return sha, md5

    monkeypatch.setattr(runtime_worker, "_download_external_url", fake_ext_ok)
    cache1 = FakeCache()
    records = runtime_worker._restore_weights(
        comfy, manifest, 60.0, cache1, prep=False,
        download_priority=EXTERNAL_FIRST,
        external_sources=ext_sources,
        source_tokens={"civitai": "tok"},
    )
    assert records[0]["source"] == "external"
    assert cache1.calls == []
    assert ext_calls == ["https://civitai.com/api/download/models/999"]

    # Case 2: external_first fails -> falls back to Drive
    (comfy / "models" / "checkpoints" / "civitai.safetensors").unlink()

    def fake_ext_fail(*args, **kwargs):
        raise runtime_worker.WorkerError("外链触发限流（HTTP 429）")

    monkeypatch.setattr(runtime_worker, "_download_external_url", fake_ext_fail)
    cache2 = FakeCache()
    records2 = runtime_worker._restore_weights(
        comfy, manifest, 60.0, cache2, prep=False,
        download_priority=EXTERNAL_FIRST,
        external_sources=ext_sources,
    )
    assert records2[0]["source"] == "drive"
    assert "429" in records2[0].get("external_error", "")
    assert cache2.calls == ["drive_meta", "drive_fetch"]

    # Case 3: drive_first transient failure -> falls back to external
    (comfy / "models" / "checkpoints" / "civitai.safetensors").unlink()
    monkeypatch.setattr(runtime_worker, "_download_external_url", fake_ext_ok)
    cache3 = FakeCache(fail_drive=True)
    records3 = runtime_worker._restore_weights(
        comfy, manifest, 60.0, cache3, prep=False,
        download_priority=DRIVE_FIRST,
        external_sources=ext_sources,
    )
    assert records3[0]["source"] == "external"
    assert "drive 429" in records3[0].get("drive_error", "")

    # Case 4: drive_first integrity failure (truncation / checksum mismatch) must NOT fall back to external
    (comfy / "models" / "checkpoints" / "civitai.safetensors").unlink()
    ext_calls.clear()

    class CorruptDirectDriveCache(FakeCache):
        def __init__(self, mode: str):
            super().__init__()
            self.mode = mode

        def fetch(self, entry, dest, expected_sha256=None, label=""):
            self.calls.append("drive_fetch")
            if self.mode == "truncated":
                dest.write_bytes(content[:5])
                return hashlib.sha256(content[:5]).hexdigest(), hashlib.md5(content[:5]).hexdigest()
            raise runtime_worker._IntegrityError("drive cached file failed size/md5 check")

    for mode in ("truncated", "integrity_error"):
        cache_corrupt = CorruptDirectDriveCache(mode)
        with pytest.raises(runtime_worker.WorkerError):
            runtime_worker._restore_weights(
                comfy,
                manifest,
                60.0,
                cache_corrupt,
                prep=False,
                download_priority=DRIVE_FIRST,
                external_sources=ext_sources,
            )
        assert ext_calls == []
        assert not (comfy / "models" / "checkpoints" / "civitai.safetensors").exists()


def test_runtime_worker_restore_weights_hf_external_first_and_fallback(tmp_path: Path, monkeypatch):
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    content = b"pinned-hf-bytes"
    sha = hashlib.sha256(content).hexdigest()
    md5 = hashlib.md5(content).hexdigest()
    manifest = {
        "weight_files": [
            {
                "source": "huggingface",
                "repo_id": "org/model",
                "filename": "model.safetensors",
                "revision": "a" * 40,
                "sha256": sha,
                "size": len(content),
                "target": "checkpoints/model.safetensors",
            }
        ]
    }

    class FakeCache:
        def __init__(self):
            self.calls: list[str] = []

        def lookup(self, target, expected_sha, expected_size):
            self.calls.append("lookup")
            return {"id": "cached-id", "size": len(content), "md5Checksum": md5}

        def fetch(self, entry, dest, expected_sha256=None, label=""):
            self.calls.append("fetch")
            dest.write_bytes(content)
            return sha, md5

    import sys
    import types

    seen_tokens: list[str | None] = []
    fake_hf_mod = types.ModuleType("huggingface_hub")

    def fake_hf_download(repo_id, filename, *, revision, local_dir, token=None):
        seen_tokens.append(token)
        out = Path(local_dir) / filename
        out.write_bytes(content)
        return str(out)

    fake_hf_mod.hf_hub_download = fake_hf_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_mod)

    # external_first downloads from HF directly without touching Drive cache, passing token
    cache1 = FakeCache()
    records = runtime_worker._restore_weights(
        comfy, manifest, 60.0, cache1, prep=False,
        download_priority=EXTERNAL_FIRST,
        source_tokens={"huggingface": "hf_live_token"},
    )
    assert records[0]["source"] == "huggingface"
    assert cache1.calls == []
    assert seen_tokens == ["hf_live_token"]

    # If HF fails under external_first, falls back to Drive cache
    (comfy / "models" / "checkpoints" / "model.safetensors").unlink()
    fake_hf_mod.hf_hub_download = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("hf down"))
    cache2 = FakeCache()
    records2 = runtime_worker._restore_weights(
        comfy, manifest, 60.0, cache2, prep=False,
        download_priority=EXTERNAL_FIRST,
    )
    assert records2[0]["source"] == "drive"
    assert cache2.calls == ["lookup", "fetch"]


def test_runtime_worker_external_url_security_checks(tmp_path: Path, monkeypatch):
    dest = tmp_path / "out.bin"
    sha = hashlib.sha256(b"abc").hexdigest()

    with pytest.raises(runtime_worker.WorkerError, match="HTTPS"):
        runtime_worker._download_external_url("http://example.com/a.safetensors", dest, expected_sha256=sha, expected_size=3)

    monkeypatch.setattr(runtime_worker.socket, "getaddrinfo", lambda *a, **kw: [(2, 1, 6, "", ("127.0.0.1", 443))])
    with pytest.raises(runtime_worker.WorkerError, match="非公网"):
        runtime_worker._download_external_url("https://evil.example.com/a.safetensors", dest, expected_sha256=sha, expected_size=3)

    # Cross-host redirect must strip Authorization header
    sent_headers: list[tuple[str, dict]] = []
    monkeypatch.setattr(runtime_worker.socket, "getaddrinfo", lambda *a, **kw: [(2, 1, 6, "", ("93.184.216.34", 443))])

    class FakeResp:
        def __init__(self, status, headers, body=b""):
            self.status = status
            self._headers = {k.lower(): v for k, v in headers.items()}
            self._stream = io.BytesIO(body)

        def getheader(self, name, default=None):
            return self._headers.get(name.lower(), default)

        def read(self, n=-1):
            return self._stream.read(n)

        def close(self):
            pass

    class FakeConn:
        def __init__(self, host, address, *, timeout=60.0):
            self.host = host

        def request(self, method, path, headers=None):
            sent_headers.append((self.host, dict(headers or {})))

        def getresponse(self):
            if self.host == "civitai.com":
                return FakeResp(302, {"Location": "https://cdn.example.net/file.safetensors"})
            return FakeResp(200, {"Content-Length": "3", "Content-Type": "application/octet-stream"}, b"abc")

        def close(self):
            pass

    monkeypatch.setattr(runtime_worker, "_PinnedHTTPSConnection", FakeConn)
    got_sha, _ = runtime_worker._download_external_url(
        "https://civitai.com/api/download/models/1",
        dest,
        expected_sha256=sha,
        expected_size=3,
        tokens={"civitai": "civ_secret"},
    )
    assert got_sha == sha
    assert sent_headers[0][0] == "civitai.com"
    assert sent_headers[0][1].get("Authorization") == "Bearer civ_secret"
    assert sent_headers[1][0] == "cdn.example.net"
    assert "Authorization" not in sent_headers[1][1]


# ---------------------------------------------------------------------------
# 4. Image reverse model download priority + backfill dedupe
# ---------------------------------------------------------------------------


def test_reverse_worker_download_priority_and_backfill_dedupe(tmp_path: Path, monkeypatch):
    payload_bytes = b"reverse-model-content"
    sha = hashlib.sha256(payload_bytes).hexdigest()
    item = {
        "url": "https://huggingface.co/org/rev/resolve/main/model.onnx",
        "expected_bytes": len(payload_bytes),
        "sha256": sha,
    }

    class FakeReverseCache:
        def __init__(self, *, present: bool = True):
            self.present = present
            self.calls: list[str] = []

        def lookup(self, key, expected_sha, expected_size):
            self.calls.append("lookup")
            if self.present:
                return {"id": "rev-drive-id", "size": len(payload_bytes)}
            return None

        def fetch(self, entry, dest, expected_sha256=None, on_progress=None):
            self.calls.append("fetch")
            dest.write_bytes(payload_bytes)
            return sha, hashlib.md5(payload_bytes).hexdigest()

        def store(self, key, source, s, m, size):
            self.calls.append("store")

    class FakeHTTPResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    # external_first: downloads via HTTP without hitting Drive
    http_calls: list[str] = []

    def fake_urlopen(url, timeout=45):
        http_calls.append(url)
        return FakeHTTPResponse(payload_bytes)

    monkeypatch.setattr(reverse_worker.urllib.request, "urlopen", fake_urlopen)
    cache1 = FakeReverseCache(present=True)
    p1 = tmp_path / "m1.onnx"
    hit1 = reverse_worker._download(item, p1, cache=cache1, cache_key="k/m1.onnx", download_priority=EXTERNAL_FIRST)
    assert hit1 is False
    assert p1.read_bytes() == payload_bytes
    assert http_calls == [item["url"]]
    assert cache1.calls == []

    # external_first: if HTTP fails, falls back to Drive cache
    def failing_urlopen(url, timeout=45):
        raise OSError("network timeout")

    monkeypatch.setattr(reverse_worker.urllib.request, "urlopen", failing_urlopen)
    cache2 = FakeReverseCache(present=True)
    p2 = tmp_path / "m2.onnx"
    hit2 = reverse_worker._download(item, p2, cache=cache2, cache_key="k/m2.onnx", download_priority=EXTERNAL_FIRST)
    assert hit2 is True
    assert p2.read_bytes() == payload_bytes
    assert cache2.calls == ["lookup", "fetch"]

    # drive_first: hits Drive first without calling HTTP
    cache3 = FakeReverseCache(present=True)
    p3 = tmp_path / "m3.onnx"
    hit3 = reverse_worker._download(item, p3, cache=cache3, cache_key="k/m3.onnx", download_priority=DRIVE_FIRST)
    assert hit3 is True
    assert cache3.calls == ["lookup", "fetch"]

    # _backfill skips re-upload when already present in Drive cache, uploads when missing
    already_cached = FakeReverseCache(present=True)
    monkeypatch.setattr(reverse_worker, "DriveCache", lambda tok, fid: already_cached)
    reverse_worker._backfill({"access_token": "t", "folder_id": "f"}, [("k/m1.onnx", str(p1))])
    assert already_cached.calls == ["lookup"]

    not_cached = FakeReverseCache(present=False)
    monkeypatch.setattr(reverse_worker, "DriveCache", lambda tok, fid: not_cached)
    reverse_worker._backfill({"access_token": "t", "folder_id": "f"}, [("k/m1.onnx", str(p1))])
    assert not_cached.calls == ["lookup", "store"]


def test_reverse_launch_code_carries_download_priority():
    code = mcp.build_reverse_launch_code(
        "12345678-1234-4123-8123-123456789abc",
        {
            "model_key": "wd14-swinv2-v3",
            "output_style": "danbooru_tags",
            "download_priority": EXTERNAL_FIRST,
        },
        b"\x89PNG\r\n\x1a\n1234",
    )
    assert "reverse_launch" in code
    # Decode embedded base64 JSON payloads in the generated code to confirm download_priority is included
    import base64
    import re

    b64_matches = re.findall(r"base64\.b64decode\('([^']+)'\)", code)
    decoded_jsons = []
    for raw_b64 in b64_matches:
        try:
            obj = json.loads(base64.b64decode(raw_b64).decode("utf-8"))
            if isinstance(obj, dict):
                decoded_jsons.append(obj)
        except Exception:
            continue
    assert any(obj.get("download_priority") == EXTERNAL_FIRST for obj in decoded_jsons)


def test_bootstrap_pipes_source_tokens_and_worker_strips_legacy_payload_file(tmp_path: Path, monkeypatch):
    import base64
    import re

    eid = "12345678-1234-4123-8123-123456789abc"
    secret_tokens = {"huggingface": "hf_secret_123", "civitai": "civ_secret_456"}
    bootstrap_code = mcp.build_bootstrap_code(
        eid,
        {
            "execution_id": eid,
            "execution_dir": str(tmp_path / eid),
            "download_priority": EXTERNAL_FIRST,
            "source_tokens": secret_tokens,
            "drive_cache": {"folder_id": "fld", "access_token": "drv_tok"},
        },
        worker_source="print(1)",
    )
    assert "--secrets-stdin" in bootstrap_code
    assert "_subprocess.PIPE" in bootstrap_code
    payload_write_match = re.search(r"_payload\.write_bytes\(_base64\.b64decode\('([^']+)'\)\)", bootstrap_code)
    assert payload_write_match is not None
    disk_payload = json.loads(base64.b64decode(payload_write_match.group(1)).decode("utf-8"))
    assert "source_tokens" not in disk_payload
    assert "drive_cache" not in disk_payload
    assert disk_payload["download_priority"] == EXTERNAL_FIRST

    stdin_write_match = re.search(r"_proc\.stdin\.write\(_base64\.b64decode\('([^']+)'\)\)", bootstrap_code)
    assert stdin_write_match is not None
    piped_secrets = json.loads(base64.b64decode(stdin_write_match.group(1)).decode("utf-8"))
    assert piped_secrets["source_tokens"] == secret_tokens
    assert piped_secrets["drive_cache"] == {"folder_id": "fld", "access_token": "drv_tok"}

    # 1) --secrets-stdin delivers source_tokens via stdin without ever writing them to payload.json
    exec_dir1 = tmp_path / "exec1"
    exec_dir1.mkdir()
    payload_file1 = exec_dir1 / "payload.json"
    payload_file1.write_text(json.dumps({"execution_id": eid, "execution_dir": str(exec_dir1)}), encoding="utf-8")
    seen1: dict = {}

    def fake_run_job(payload, root, artifact_store=None):
        seen1.update(payload)

    monkeypatch.setattr(runtime_worker, "run_job", fake_run_job)
    monkeypatch.setattr(runtime_worker.sys, "stdin", io.StringIO(json.dumps({"source_tokens": secret_tokens})))
    assert runtime_worker.main(["--secrets-stdin", str(payload_file1)]) == 0
    assert seen1["source_tokens"] == secret_tokens
    assert "source_tokens" not in json.loads(payload_file1.read_text(encoding="utf-8"))

    # 2) Legacy payload.json containing source_tokens is scrubbed on disk before/after worker execution
    exec_dir2 = tmp_path / "exec2"
    exec_dir2.mkdir()
    payload_file2 = exec_dir2 / "payload.json"
    payload_file2.write_text(
        json.dumps({"execution_id": eid, "execution_dir": str(exec_dir2), "source_tokens": secret_tokens}),
        encoding="utf-8",
    )
    seen2: dict = {}
    monkeypatch.setattr(runtime_worker, "run_job", lambda payload, root, artifact_store=None: seen2.update(payload))
    assert runtime_worker.main([str(payload_file2)]) == 0
    assert seen2["source_tokens"] == secret_tokens
    remaining = json.loads(payload_file2.read_text(encoding="utf-8"))
    assert "source_tokens" not in remaining
    assert "hf_secret_123" not in payload_file2.read_text(encoding="utf-8")


def test_runtime_worker_restore_weights_drive_first_falls_back_to_hf_on_fetch_failure(tmp_path: Path, monkeypatch):
    import sys
    import types

    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    content = b"pinned-hf-weight-payload"
    sha = hashlib.sha256(content).hexdigest()
    md5 = hashlib.md5(content).hexdigest()
    manifest = {
        "weight_files": [
            {
                "repo_id": "org/model",
                "filename": "model.safetensors",
                "revision": "a" * 40,
                "sha256": sha,
                "size": len(content),
                "target": "checkpoints/model.safetensors",
            }
        ]
    }

    class FailingFetchCache:
        def __init__(self, exc: Exception):
            self.exc = exc
            self.calls: list[str] = []

        def lookup(self, target, expected_sha, expected_size):
            self.calls.append("lookup")
            return {"id": "cached-id", "size": len(content), "md5Checksum": md5}

        def fetch(self, entry, dest, expected_sha256=None, label=""):
            self.calls.append("fetch")
            dest.write_bytes(b"partial-corrupt")
            raise self.exc

    seen_tokens: list[str | None] = []
    fake_hf_mod = types.ModuleType("huggingface_hub")

    def fake_hf_download(repo_id, filename, *, revision, local_dir, token=None):
        seen_tokens.append(token)
        out = Path(local_dir) / filename
        out.write_bytes(content)
        return str(out)

    fake_hf_mod.hf_hub_download = fake_hf_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_mod)

    cache_net_err = FailingFetchCache(RuntimeError("drive download timed out"))
    records = runtime_worker._restore_weights(
        comfy,
        manifest,
        60.0,
        cache_net_err,
        prep=False,
        download_priority=DRIVE_FIRST,
        source_tokens={"huggingface": "hf_fallback_token"},
    )
    assert cache_net_err.calls == ["lookup", "fetch"]
    assert seen_tokens == ["hf_fallback_token"]
    assert records[0]["source"] == "huggingface"
    assert "drive_error" in records[0]
    assert (comfy / "models" / "checkpoints" / "model.safetensors").read_bytes() == content
    (comfy / "models" / "checkpoints" / "model.safetensors").unlink()

    # Integrity failures (truncation / checksum mismatch) must NOT fall back to Hugging Face
    seen_tokens.clear()
    for bad_exc in (
        runtime_worker._IntegrityError("Drive weight sha256 or size mismatch"),
        runtime_worker.WorkerError("drive cached file failed size/md5 check"),
    ):
        cache_corrupt = FailingFetchCache(bad_exc)
        with pytest.raises(runtime_worker.WorkerError):
            runtime_worker._restore_weights(
                comfy,
                manifest,
                60.0,
                cache_corrupt,
                prep=False,
                download_priority=DRIVE_FIRST,
                source_tokens={"huggingface": "hf_fallback_token"},
            )
        assert seen_tokens == []

    # Disk space errors must NOT trigger fallback to Hugging Face
    seen_tokens.clear()
    cache_enospc = FailingFetchCache(OSError(28, "No space left on device"))
    with pytest.raises(runtime_worker.WorkerError):
        runtime_worker._restore_weights(
            comfy,
            manifest,
            60.0,
            cache_enospc,
            prep=False,
            download_priority=DRIVE_FIRST,
            source_tokens={"huggingface": "hf_fallback_token"},
        )
    assert seen_tokens == []
