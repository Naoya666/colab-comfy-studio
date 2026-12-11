"""Tests for optional Colab CPU model library downloads, verification, routing, and lifecycle."""
from __future__ import annotations

import ast
import hashlib
import json
import struct
import uuid

import httpx
import pytest
from app.common import current_user
from app.config import settings
from app.db import Store
from app.gpu import model_transfer_worker as worker_mod
from app.gpu.accounts import AccountService
from app.gpu.colab import ColabError, GoogleColabProvider
from app.gpu.cu_guard import CuGuardService
from app.gpu.instances import POOL_NATIVE
from app.gpu.mcp import (
    MCPError,
    MCPGPUExecutor,
    build_model_transfer_bootstrap_code,
    build_model_transfer_cancel_code,
    build_model_transfer_cleanup_code,
    build_model_transfer_poll_code,
)
from app.gpu.model_library import ModelLibrary, ModelTransfer
from app.gpu.model_sources import SourceHTTP
from app.gpu.model_transfer_colab import (
    DEFAULT_SMALL_FILE_THRESHOLD_MB,
    MODEL_TRANSFER_IDLE_SECONDS_DEFAULT,
    _acquire_transfer_instance,
    _pseudo_job,
    get_active_transfer_instance,
    resolve_transfer_mode,
)
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.gpu.specs import CPU_TRANSFER_SPEC_KEY as PREP_SPEC_KEY
from app.main import app
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient


def _valid_safetensors(payload_bytes: bytes = b"\x00" * 16) -> bytes:
    header = json.dumps({"w": {"dtype": "F16", "shape": [8], "data_offsets": [0, len(payload_bytes)]}}).encode()
    return struct.pack("<Q", len(header)) + header + payload_bytes


class _FakeDrive:
    def __init__(self, *, account_id: str = "acc-drive"):
        self.account_id = account_id
        self.base_url = "https://www.googleapis.com/drive/v3"
        self.upload_url = "https://www.googleapis.com/upload/drive/v3"
        self._owns_client = False
        self.files: dict[str, dict] = {}
        self.contents: dict[str, bytes] = {}
        self.upload_sessions: dict[str, dict] = {}
        self.generated_seq = 0
        self.google = self

    def access_token(self, purpose: str) -> str:
        assert purpose == "drive"
        return "ya29.short-lived-drive-token"

    def model_cache(self) -> dict:
        return {"folder_id": "folder-models", "access_token": "ya29.short-lived-drive-token"}

    def _folder(self, name: str, parent: str) -> str:
        return f"folder-{parent}-{name}"

    def _cached_folder(self, key: str, name: str, parent: str) -> str:
        return f"folder-{key}"

    @staticmethod
    def _q(val: str) -> str:
        return val.replace("\\", "\\\\").replace("'", "\\'")

    def register_file(self, file_id: str, data: bytes, *, name: str | None = None, parent: str = "folder-by-sha256", include_sha256: bool = True) -> dict:
        sha = hashlib.sha256(data).hexdigest()
        md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
        entry = {
            "id": file_id,
            "name": name or sha,
            "size": str(len(data)),
            "mimeType": "application/octet-stream",
            "trashed": False,
            "md5Checksum": md5,
            "parents": [parent],
            "appProperties": {"sha256": sha, "size": str(len(data))},
        }
        if include_sha256:
            entry["sha256Checksum"] = sha
        self.files[file_id] = entry
        self.contents[file_id] = data
        return entry

    def _request(self, method: str, url: str, *, params=None, json_body=None, headers=None, content=None, retryable=True):
        params = params or {}
        if method == "GET" and url.endswith("/files/generateIds"):
            self.generated_seq += 1
            return httpx.Response(200, json={"ids": [f"drivefile_{self.generated_seq}"]})
        if method == "GET" and url.endswith("/files"):
            q = params.get("q", "")
            matched = []
            for entry in self.files.values():
                if f"name = '{entry['name']}'" in q and not entry.get("trashed"):
                    matched.append(entry)
            return httpx.Response(200, json={"files": matched})
        if method == "GET" and "/files/" in url:
            fid = url.rsplit("/files/", 1)[1]
            if fid not in self.files:
                return httpx.Response(404, json={"error": {"message": "not found"}})
            return httpx.Response(200, json=self.files[fid])
        if method == "POST" and url.startswith(self.upload_url + "/files"):
            fid = json_body["id"]
            location = f"https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=sess_{fid}"
            self.upload_sessions[location] = {"file_id": fid, "meta": json_body, "buf": bytearray()}
            return httpx.Response(200, headers={"location": location})
        if method == "PUT" and url in self.upload_sessions:
            sess = self.upload_sessions[url]
            sess["buf"].extend(content or b"")
            entry = self.register_file(sess["file_id"], bytes(sess["buf"]), name=sess["meta"]["name"])
            return httpx.Response(200, json=entry)
        raise AssertionError(f"Unexpected drive request: {method} {url}")

    def _ensure_ok(self, response, context: str):
        assert response.status_code < 300, f"{context}: HTTP {response.status_code}"
        return response.json()


class _FakeProvider:
    def __init__(self, *, fail_create: Exception | None = None, specs: list[dict] | None = None):
        self.created: list[dict] = []
        self.deleted: list[dict] = []
        self.fail_create = fail_create
        self.specs = (
            specs
            if specs is not None
            else [
                {"key": dict(PREP_SPEC_KEY), "eligible": True},
                {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}, "eligible": True},
            ]
        )

    def list_specs(self):
        return list(self.specs)

    def create(self, spec, request_id, job_id, runtime_id):
        if self.fail_create:
            raise self.fail_create
        assert GoogleColabProvider._spec(spec) == PREP_SPEC_KEY
        assert spec.get("eligible") is True
        assert runtime_id.startswith("studio-mt-")
        handle = {
            "runtime_name": f"runtimes/{runtime_id}",
            "runtime_id": runtime_id,
            "request_id": request_id,
            "owner_job_id": job_id,
            "ready": True,
        }
        self.created.append({"spec": spec, "request_id": request_id, "job_id": job_id, "runtime_id": runtime_id, "handle": handle})
        return handle

    def inspect(self, handle):
        return {"ready": True, "deleted": False}

    def delete(self, handle):
        self.deleted.append(handle)
        return True

    def close(self):
        pass


class _FakeExecutor:
    def __init__(self, drive: _FakeDrive, file_bytes_by_url: dict[str, bytes] | None = None):
        self.drive = drive
        self.file_bytes_by_url = file_bytes_by_url or {}
        self.starts: list[dict] = []
        self.cancels: list[str] = []
        self.cleanups: list[str] = []
        self._executions: dict[str, dict] = {}
        self.on_poll = None

    def start_model_transfer(self, handle, job, execution_id, payload):
        self.starts.append({"handle": handle, "job": job, "execution_id": execution_id, "payload": payload})
        action = payload["action"]
        if action == "download_and_verify":
            data = self.file_bytes_by_url[payload["download_url"]]
            sha = hashlib.sha256(data).hexdigest()
            md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
            self._executions[execution_id] = {
                "data": data,
                "polls": [
                    {"execution_id": execution_id, "state": "running", "phase": "downloading", "bytes": len(data) // 2, "total": len(data), "speed": 50 * 1024 * 1024},
                    {"execution_id": execution_id, "state": "downloaded", "phase": "verifying", "bytes": len(data), "total": len(data), "speed": 80 * 1024 * 1024, "sha256": sha, "md5": md5, "size": len(data)},
                ],
            }
        elif action == "upload":
            src = self._executions[payload["source_execution_id"]]["data"]
            sess = self.drive.upload_sessions[payload["upload_url"]]
            entry = self.drive.register_file(sess["file_id"], src, name=sess["meta"]["name"])
            self._executions[execution_id] = {
                "polls": [
                    {"execution_id": execution_id, "state": "running", "phase": "uploading", "bytes": len(src) // 2, "total": len(src), "speed": 70 * 1024 * 1024},
                    {"execution_id": execution_id, "state": "completed", "phase": "uploading", "bytes": len(src), "total": len(src), "speed": 90 * 1024 * 1024, "upload_result": entry},
                ],
            }
        elif action == "verify_drive":
            data = self.drive.contents[payload["drive_file_id"]]
            sha = hashlib.sha256(data).hexdigest()
            md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
            self._executions[execution_id] = {
                "polls": [
                    {"execution_id": execution_id, "state": "completed", "phase": "verifying", "bytes": len(data), "total": len(data), "speed": 60 * 1024 * 1024, "sha256": sha, "md5": md5, "size": len(data)},
                ],
            }
        return {"execution_id": execution_id, "started": True}

    def poll_model_transfer(self, handle, job, execution_id):
        if self.on_poll:
            self.on_poll(execution_id)
        queue = self._executions[execution_id]["polls"]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def cancel_model_transfer(self, handle, job, execution_id):
        self.cancels.append(execution_id)
        return True

    def cleanup_model_transfer(self, handle, job, execution_id):
        self.cleanups.append(execution_id)
        return True

    def close(self):
        pass


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setenv("MODEL_LIBRARY_SCRATCH", str(tmp_path / "scratch"))
    st = Store("sqlite:///:memory:")
    app.state.store = st
    owner = "colab-transfer-owner"
    app.dependency_overrides[current_user] = lambda: {"id": owner, "role": "admin"}
    repo = Repository(st)
    with TestClient(app) as client:
        yield client, repo, owner
    app.dependency_overrides.clear()


def _create_account(repo: Repository, owner: str, account_id: str, alias: str, *, colab_connected: bool = True) -> dict:
    acc = repo.create(
        "accounts",
        owner,
        {"account_id": account_id, "alias": alias, "provider": "colab", "enabled": True, "state": "active"},
        record_id=account_id,
    )
    if colab_connected:
        repo.create(
            "credentials",
            owner,
            {"account_id": account_id, "purpose": "colab", "revoked": False, "encrypted_refresh_token": "enc-tok"},
        )
    return acc


def test_resolve_transfer_mode_small_file_filter_and_unknown_size():
    assert resolve_transfer_mode({"mode": "local", "small_file_filter_enabled": True, "small_file_threshold_mb": 200}, 1024**3) == "local"
    assert resolve_transfer_mode({"mode": "colab_cpu", "small_file_filter_enabled": False, "small_file_threshold_mb": 200}, 1024) == "colab_cpu"
    # Filter enabled: <= threshold goes local, > threshold goes colab_cpu, unknown size goes colab_cpu.
    cfg = {"mode": "colab_cpu", "small_file_filter_enabled": True, "small_file_threshold_mb": 200}
    assert resolve_transfer_mode(cfg, 100 * 1024 * 1024) == "local"
    assert resolve_transfer_mode(cfg, 200 * 1024 * 1024) == "local"
    assert resolve_transfer_mode(cfg, 200 * 1024 * 1024 + 1) == "colab_cpu"
    assert resolve_transfer_mode(cfg, None) == "colab_cpu"
    assert resolve_transfer_mode(cfg, 0) == "colab_cpu"
    assert resolve_transfer_mode(cfg, -1) == "colab_cpu"


def test_http_transfer_settings_crud_validation_and_account_delete_cleanup(env):
    client, repo, owner = env
    acc = _create_account(repo, owner, "acc-1", "主账号")

    # Defaults
    r = client.get("/api/gpu/model-library/transfer-settings")
    assert r.status_code == 200
    assert r.json()["data"] == {
        "mode": "local",
        "small_file_filter_enabled": False,
        "small_file_threshold_mb": DEFAULT_SMALL_FILE_THRESHOLD_MB,
        "account_id": None,
        "account_selection_strategy": "idle_first",
    }

    # Save valid colab_cpu config
    r = client.put(
        "/api/gpu/model-library/transfer-settings",
        json={"mode": "colab_cpu", "small_file_filter_enabled": True, "small_file_threshold_mb": 150, "account_id": acc["id"]},
    )
    assert r.status_code == 200
    assert r.json()["data"] == {
        "mode": "colab_cpu",
        "small_file_filter_enabled": True,
        "small_file_threshold_mb": 150,
        "account_id": "acc-1",
        "account_selection_strategy": "idle_first",
    }

    # Save custom strategy & reject invalid strategy
    r_strat = client.put(
        "/api/gpu/model-library/transfer-settings",
        json={"mode": "colab_cpu", "account_id": None, "account_selection_strategy": "smart"},
    )
    assert r_strat.status_code == 200
    assert r_strat.json()["data"]["account_selection_strategy"] == "smart"
    assert client.put(
        "/api/gpu/model-library/transfer-settings",
        json={"mode": "colab_cpu", "account_selection_strategy": "unknown"},
    ).status_code == 422

    # Restore pinned account before delete-cleanup assertion below
    r_pin = client.put(
        "/api/gpu/model-library/transfer-settings",
        json={"mode": "colab_cpu", "small_file_filter_enabled": True, "small_file_threshold_mb": 150, "account_id": acc["id"]},
    )
    assert r_pin.status_code == 200

    # Invalid inputs rejected
    assert client.put("/api/gpu/model-library/transfer-settings", json={"mode": "gpu"}).status_code == 422
    assert client.put("/api/gpu/model-library/transfer-settings", json={"mode": "colab_cpu", "small_file_threshold_mb": 0}).status_code == 422
    assert client.put("/api/gpu/model-library/transfer-settings", json={"mode": "colab_cpu", "small_file_filter_enabled": "yes"}).status_code == 422
    assert client.put("/api/gpu/model-library/transfer-settings", json={"mode": "colab_cpu", "account_id": "missing-acc"}).status_code == 422

    # Deleting the pinned account clears transfer-settings.account_id back to None
    deleted = AccountService(repo, owner).delete("acc-1", revoke_remote=False)
    assert "模型库云端下载专用账号" in deleted["cleared_defaults"]
    assert client.get("/api/gpu/model-library/transfer-settings").json()["data"]["account_id"] is None


def test_colab_cpu_prepare_reuse_dedup_and_2min_idle_watchdog_reap(env):
    _client, repo, owner = env
    _create_account(repo, owner, "acc-busy", "繁忙账号")
    _create_account(repo, owner, "acc-idle", "空闲账号")
    # Put an active GPU instance on acc-busy so auto-select prefers acc-idle.
    repo.create(
        "instances",
        owner,
        {"state": "busy", "account_id": "acc-busy", "provider": "colab", "instance_pool": POOL_NATIVE, "runtime_deleted": False},
    )

    now = [10_000.0]

    def clock():
        return now[0]
    drive = _FakeDrive()
    raw1 = _valid_safetensors(b"A" * 64)
    raw2 = _valid_safetensors(b"B" * 64)
    url1 = "https://example.com/model1.safetensors"
    url2 = "https://example.com/model2.safetensors"
    provider = _FakeProvider()
    executor = _FakeExecutor(drive, {url1: raw1, url2: raw2})

    lib = ModelLibrary(repo, owner, drive=drive)
    lib.save_transfer_settings({"mode": "colab_cpu", "small_file_filter_enabled": False, "small_file_threshold_mb": 200, "account_id": None})
    lib.save_token("huggingface", "hf_secret_should_not_leak_to_https")

    m1 = lib.add({"source": "https", "download_url": url1, "filename": "model1.safetensors", "model_type": "checkpoints", "expected_size": len(raw1)})
    t1 = lib.enqueue(m1["id"])
    ModelTransfer(
        lib,
        t1,
        colab_provider_factory=lambda _job: provider,
        colab_executor_factory=lambda _job: executor,
        clock=clock,
        sleep=lambda _s: None,
        poll_interval=0.0,
    ).run()

    # Model 1 ready, used acc-idle, no HF token leaked to https download, no refresh_token sent.
    m1_done = lib.get(m1["id"])
    assert m1_done["state"] == "ready"
    assert m1_done["sha256"] == hashlib.sha256(raw1).hexdigest()
    assert repo.get("model_downloads", t1["id"], owner)["transfer_mode"] == "colab_cpu"
    assert len(provider.created) == 1
    assert executor.starts[0]["job"]["account_id"] == "acc-idle"
    assert executor.starts[0]["payload"]["tokens"] == {}
    assert "refresh_token" not in json.dumps(executor.starts)

    # Instance is retained_idle for exactly 2 minutes (120s).
    active_inst = get_active_transfer_instance(repo, owner, clock=clock)
    assert active_inst is not None
    assert active_inst["state"] == "retained_idle"
    assert active_inst["account_id"] == "acc-idle"
    assert active_inst["idle_deadline_at"] == pytest.approx(10_000.0 + MODEL_TRANSFER_IDLE_SECONDS_DEFAULT)

    # Watchdog BEFORE 2 minutes does NOT reap the idle CPU instance.
    scheduler = Scheduler(repo, provider_factory=lambda _job: provider, clock=clock)
    now[0] = 10_060.0
    scheduler.watchdog()
    assert len(provider.deleted) == 0
    assert get_active_transfer_instance(repo, owner, clock=clock) is not None

    # Pre-register raw2 in Drive to verify host-side SHA-256 dedup skips Stage 2 upload and reuses the same CPU instance!
    drive.register_file("existing-drive-2", raw2)
    m2 = lib.add({"source": "https", "download_url": url2, "filename": "model2.safetensors", "model_type": "loras", "expected_size": len(raw2)})
    t2 = lib.enqueue(m2["id"])
    ModelTransfer(
        lib,
        t2,
        colab_provider_factory=lambda _job: provider,
        colab_executor_factory=lambda _job: executor,
        clock=clock,
        sleep=lambda _s: None,
        poll_interval=0.0,
    ).run()

    assert lib.get(m2["id"])["state"] == "ready"
    assert lib.get(m2["id"])["drive_file_id"] == "existing-drive-2"
    assert len(provider.created) == 1  # Reused the exact same CPU instance!
    assert len(executor.cleanups) == 1  # Cleaned stage1 scratch after dedup hit!
    # Idle deadline refreshed to 10_060 + 120 = 10_180.
    active_inst = get_active_transfer_instance(repo, owner, clock=clock)
    assert active_inst["idle_deadline_at"] == pytest.approx(10_060.0 + MODEL_TRANSFER_IDLE_SECONDS_DEFAULT)

    # Watchdog AFTER 2-minute idle window automatically deletes the Colab CPU runtime!
    now[0] = 10_181.0
    scheduler.watchdog()
    assert len(provider.deleted) == 1
    assert get_active_transfer_instance(repo, owner, clock=clock) is None
    inst_row = repo.get("instances", active_inst["instance_id"], owner)
    assert inst_row["state"] == "deleted"


def test_small_file_filter_and_verify_mode_routing(env):
    _client, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    drive = _FakeDrive()
    small_bytes = _valid_safetensors(b"S" * 32)  # < 1 MB
    large_bytes = _valid_safetensors(b"L" * (2 * 1024 * 1024))  # > 1 MB
    drive.register_file("drive-small", small_bytes, include_sha256=False)
    drive.register_file("drive-large", large_bytes, include_sha256=False)

    provider = _FakeProvider()
    executor = _FakeExecutor(drive)

    def local_http_handler(request):
        return httpx.Response(200, content=small_bytes, headers={"content-length": str(len(small_bytes))})

    http = SourceHTTP({}, client=httpx.Client(transport=httpx.MockTransport(local_http_handler)), resolver=lambda _h: ["8.8.8.8"])
    lib = ModelLibrary(repo, owner, drive=drive, http=http)
    lib.save_transfer_settings({"mode": "colab_cpu", "small_file_filter_enabled": True, "small_file_threshold_mb": 1, "account_id": "acc-1"})

    # 1) Small external prepare (<= 1 MB) goes local -> NO Colab CPU created!
    m_small = lib.add({
        "source": "https",
        "download_url": "https://example.com/small.safetensors",
        "filename": "small.safetensors",
        "model_type": "loras",
        "expected_size": len(small_bytes),
    })
    t_small = lib.enqueue(m_small["id"])
    # Patch DriveStorage._file_resume_status / PUT via upload mock on FakeDrive:
    # For local upload path, patch ModelTransfer.upload cleanly to avoid needing real resumable PUT transport in FakeDrive.
    t_obj = ModelTransfer(
        lib,
        t_small,
        colab_provider_factory=lambda _job: provider,
        colab_executor_factory=lambda _job: executor,
        sleep=lambda _s: None,
        poll_interval=0.0,
    )
    t_obj.upload = lambda _p, sha, md5, size: drive.register_file("uploaded-small", small_bytes)
    t_obj.run()
    assert lib.get(m_small["id"])["state"] == "ready"
    assert repo.get("model_downloads", t_small["id"], owner)["transfer_mode"] == "local"
    assert len(provider.created) == 0

    # 2) Large Drive verify (> 1 MB, lacking native sha256Checksum) routes to Colab CPU!
    m_vlarge = lib.add({"source": "drive", "drive_file_id": "drive-large", "filename": "large.safetensors", "model_type": "checkpoints"})
    t_vlarge = lib.enqueue(m_vlarge["id"], "verify")
    ModelTransfer(
        lib,
        t_vlarge,
        colab_provider_factory=lambda _job: provider,
        colab_executor_factory=lambda _job: executor,
        sleep=lambda _s: None,
        poll_interval=0.0,
    ).run()
    assert lib.get(m_vlarge["id"])["state"] == "ready"
    assert lib.get(m_vlarge["id"])["sha256"] == hashlib.sha256(large_bytes).hexdigest()
    assert repo.get("model_downloads", t_vlarge["id"], owner)["transfer_mode"] == "colab_cpu"
    assert len(provider.created) == 1
    assert executor.starts[-1]["payload"]["action"] == "verify_drive"


def test_cu_guard_blocks_without_silent_local_fallback_and_manual_stop(env):
    client, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    drive = _FakeDrive()
    raw = _valid_safetensors(b"X" * 32)
    provider = _FakeProvider()
    executor = _FakeExecutor(drive, {"https://example.com/big.safetensors": raw})

    lib = ModelLibrary(repo, owner, drive=drive)
    lib.save_transfer_settings({"mode": "colab_cpu", "small_file_filter_enabled": False, "small_file_threshold_mb": 200, "account_id": "acc-1"})

    # Trip daily CU guard limit (limit=0 -> soft_tripped=True).
    CuGuardService(repo).save(owner, {"daily_limit_cu": 0.0})
    m = lib.add({"source": "https", "download_url": "https://example.com/big.safetensors", "filename": "big.safetensors", "model_type": "checkpoints"})
    t = lib.enqueue(m["id"])
    ModelTransfer(
        lib,
        t,
        colab_provider_factory=lambda _job: provider,
        colab_executor_factory=lambda _job: executor,
        sleep=lambda _s: None,
        poll_interval=0.0,
    ).run()
    assert lib.get(m["id"])["state"] == "failed"
    assert "CU" in (lib.get(m["id"]).get("error") or "")
    assert len(provider.created) == 0  # Neither opened Colab nor silently fell back to local!

    # Lift CU guard, run task, then test HTTP GET /transfer-instance and POST /transfer-instance/stop.
    CuGuardService(repo).save(owner, {"daily_limit_cu": None})
    t2 = lib.enqueue(m["id"])
    ModelTransfer(
        lib,
        t2,
        colab_provider_factory=lambda _job: provider,
        colab_executor_factory=lambda _job: executor,
        sleep=lambda _s: None,
        poll_interval=0.0,
    ).run()
    assert lib.get(m["id"])["state"] == "ready"
    info_resp = client.get("/api/gpu/model-library/transfer-instance")
    assert info_resp.status_code == 200
    assert info_resp.json()["data"]["instance"]["state"] == "retained_idle"

    stop_resp = client.post("/api/gpu/model-library/transfer-instance/stop", json={})
    assert stop_resp.status_code == 200
    assert stop_resp.json()["data"]["stopped"] is True
    # Watchdog immediately deletes the manually stopped instance.
    Scheduler(repo, provider_factory=lambda _job: provider).watchdog()
    assert len(provider.deleted) == 1
    assert client.get("/api/gpu/model-library/transfer-instance").json()["data"]["instance"] is None


def test_colab_cpu_cancel_mid_download(env):
    _client, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    drive = _FakeDrive()
    raw = _valid_safetensors(b"C" * 64)
    url = "https://example.com/cancel.safetensors"
    provider = _FakeProvider()
    executor = _FakeExecutor(drive, {url: raw})
    lib = ModelLibrary(repo, owner, drive=drive)
    lib.save_transfer_settings({"mode": "colab_cpu", "account_id": "acc-1"})

    m = lib.add({"source": "https", "download_url": url, "filename": "cancel.safetensors", "model_type": "checkpoints"})
    t = lib.enqueue(m["id"])
    # Request cancellation on the first poll tick.
    executor.on_poll = lambda _eid: repo.update("model_downloads", t["id"], {"cancel_requested": True}, owner)
    ModelTransfer(
        lib,
        t,
        colab_provider_factory=lambda _job: provider,
        colab_executor_factory=lambda _job: executor,
        sleep=lambda _s: None,
        poll_interval=0.0,
    ).run()
    assert repo.get("model_downloads", t["id"], owner)["state"] == "cancelled"
    assert len(executor.cancels) == 1


def test_mcp_model_transfer_code_builders_and_standalone_worker(tmp_path, monkeypatch):
    eid = str(uuid.uuid4())
    for code in (
        build_model_transfer_bootstrap_code(eid, {"action": "download_and_verify"}),
        build_model_transfer_poll_code(eid),
        build_model_transfer_cancel_code(eid),
        build_model_transfer_cleanup_code(eid),
    ):
        ast.parse(code)
    with pytest.raises(MCPError):
        build_model_transfer_poll_code("not-a-uuid")

    # Exercise model_transfer_worker.run() end-to-end on local temp dir for download_and_verify -> upload.
    monkeypatch.setattr(worker_mod, "ROOT_DIR", tmp_path)
    raw = _valid_safetensors(b"W" * 128)
    sha = hashlib.sha256(raw).hexdigest()
    md5 = hashlib.md5(raw, usedforsecurity=False).hexdigest()

    def handler(request):
        return httpx.Response(200, content=raw, headers={"content-length": str(len(raw))})

    monkeypatch.setattr(
        worker_mod,
        "SourceHTTP",
        lambda tokens=None: SourceHTTP(tokens, client=httpx.Client(transport=httpx.MockTransport(handler)), resolver=lambda _h: ["8.8.8.8"]),
    )

    stage1_id = str(uuid.uuid4())
    stage1_dir = tmp_path / stage1_id
    stage1_dir.mkdir(parents=True)
    p1 = stage1_dir / "payload.json"
    p1.write_text(json.dumps({
        "execution_id": stage1_id,
        "action": "download_and_verify",
        "download_url": "https://example.com/w.safetensors",
        "filename": "w.safetensors",
        "model_type": "checkpoints",
        "expected_sha256": sha,
        "expected_size": len(raw),
    }), encoding="utf-8")
    assert worker_mod.run(p1) == 0
    assert not p1.exists()  # payload.json scrubbed immediately
    assert (stage1_dir / "weight.partial").is_file()
    st1 = json.loads((stage1_dir / "status.json").read_text(encoding="utf-8"))
    assert st1["state"] == "downloaded" and st1["sha256"] == sha and st1["md5"] == md5

    # Stage 2 upload
    uploaded_chunks: list[bytes] = []

    class _FakeResp:
        status = 200
        headers = {}

        def read(self, _n=-1):
            return json.dumps({"id": "drive-up-1", "size": str(len(raw)), "md5Checksum": md5}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=60):
        uploaded_chunks.append(req.data)
        return _FakeResp()

    monkeypatch.setattr(worker_mod.urllib.request, "urlopen", fake_urlopen)
    stage2_id = str(uuid.uuid4())
    stage2_dir = tmp_path / stage2_id
    stage2_dir.mkdir(parents=True)
    p2 = stage2_dir / "payload.json"
    p2.write_text(json.dumps({
        "execution_id": stage2_id,
        "action": "upload",
        "source_execution_id": stage1_id,
        "upload_url": "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=abc",
        "size": len(raw),
        "sha256": sha,
        "md5": md5,
    }), encoding="utf-8")
    assert worker_mod.run(p2) == 0
    assert b"".join(uploaded_chunks) == raw
    assert not stage1_dir.exists()  # Stage 1 temp dir cleaned up immediately after upload!
    assert not p2.exists()
    st2 = json.loads((stage2_dir / "status.json").read_text(encoding="utf-8"))
    assert st2["state"] == "completed" and st2["upload_result"]["id"] == "drive-up-1"


def test_real_mcp_executor_accepts_model_transfer_job_id_and_runs_session(env, monkeypatch):
    _, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    provider = _FakeProvider()
    lib = ModelLibrary(repo, owner, drive=_FakeDrive())
    m = lib.add({
        "source": "https",
        "download_url": "https://example.com/real-mcp.safetensors",
        "filename": "real-mcp.safetensors",
        "model_type": "checkpoints",
    })
    t = lib.enqueue(m["id"])

    inst, lease = _acquire_transfer_instance(
        repo,
        owner,
        t,
        m,
        {"mode": "colab_cpu", "account_id": "acc-1"},
        provider_factory=lambda _job: provider,
        sleep=lambda _s: None,
    )
    pjob = _pseudo_job(owner, inst["id"], str(inst["account_id"]), owner_job_id=lease.get("owner_job_id"))
    assert ":" not in pjob["id"]

    executor = MCPGPUExecutor(
        repo,
        owner,
        account_id="acc-1",
    )
    created_sessions: list[str] = []

    def fake_tool(name: str, arguments: dict):
        assert name == "create_session"
        session_name = f"{arguments['parent']}/sessions/{arguments['sessionId']}"
        created_sessions.append(session_name)
        return {"name": session_name}

    eid = str(uuid.uuid4())
    handle = {**lease["handle"], "owner_id": owner}

    def fake_exec(exec_handle: dict, session: str, execution_id: str, code: str):
        assert exec_handle is handle
        assert session in created_sessions
        return {"execution_id": eid, "state": "running", "cancelled": True, "cleaned": True}

    monkeypatch.setattr(executor, "_tool", fake_tool)
    monkeypatch.setattr(executor, "_exec_code_on_handle", fake_exec)

    started = executor.start_model_transfer(handle, pjob, eid, {"action": "download_and_verify"})
    assert started["execution_id"] == eid
    assert started["session"].startswith(handle["runtime_name"] + "/sessions/studio-")
    polled = executor.poll_model_transfer(handle, pjob, eid)
    assert polled["state"] == "running"
    assert executor.cancel_model_transfer(handle, pjob, eid) is True
    assert executor.cleanup_model_transfer(handle, pjob, eid) is True
    executor.close()


@pytest.mark.parametrize("exc_factory,expect_deleted", [
    (
        lambda: ColabError(
            "POST /tun/m/assign read timeout",
            phase="assign_post",
            remote_state_unknown=True,
        ),
        False,
    ),
    (lambda: RuntimeError("unexpected transport crash after request"), False),
    (
        lambda: ColabError(
            "explicit quota denial",
            phase="assign_post",
            remote_state_unknown=False,
        ),
        True,
    ),
])
def test_allocation_unknown_state_enters_releasing_for_watchdog_cleanup(env, exc_factory, expect_deleted):
    _, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    lib = ModelLibrary(repo, owner, drive=_FakeDrive())
    m = lib.add({
        "source": "https",
        "download_url": "https://example.com/timeout.safetensors",
        "filename": "timeout.safetensors",
        "model_type": "checkpoints",
    })
    t = lib.enqueue(m["id"])

    class _FailingProvider:
        def __init__(self):
            self.deleted_handles: list[dict] = []

        def create(self, spec, request_id, job_id, runtime_id):
            raise exc_factory()

        def inspect(self, handle):
            return {"ready": True, "runtime_name": handle.get("runtime_name"), "deleted": False}

        def delete(self, handle):
            self.deleted_handles.append(handle)
            return {"deleted": True}

    provider = _FailingProvider()
    with pytest.raises(Exception):
        _acquire_transfer_instance(
            repo,
            owner,
            t,
            m,
            {"mode": "colab_cpu", "account_id": "acc-1"},
            provider_factory=lambda _job: provider,
            clock=lambda: 1000.0,
            sleep=lambda _s: None,
        )

    instances = repo.list("instances", owner)
    leases = repo.list("leases", owner)
    assert len(instances) == 1 and len(leases) == 1
    if expect_deleted:
        assert instances[0]["state"] == "deleted"
        assert leases[0]["state"] == "deleted"
    else:
        assert instances[0]["state"] == "releasing"
        assert leases[0]["state"] != "deleted"
        assert leases[0]["force_stop"] is True

        scheduler = Scheduler(
            repo,
            provider_factory=lambda _job: provider,
            clock=lambda: 1005.0,
        )
        res = scheduler.watchdog()
        assert res["recovered"] >= 1
        assert len(provider.deleted_handles) == 1
        assert repo.get("leases", leases[0]["id"], owner)["state"] == "deleted"
        assert repo.get("instances", instances[0]["id"], owner)["state"] == "deleted"


def test_colab_cpu_verify_drive_rejects_mismatched_expected_size(env):
    _, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    drive = _FakeDrive()
    raw = _valid_safetensors(b"S" * 64)
    # Drive lacks native sha256Checksum so verification must take the Colab CPU verify_drive branch.
    drive.register_file("drive-size-mismatch", raw, name="mismatch.safetensors", include_sha256=False)
    provider = _FakeProvider()
    executor = _FakeExecutor(drive, {})
    lib = ModelLibrary(repo, owner, drive=drive)
    lib.save_transfer_settings({"mode": "colab_cpu", "account_id": "acc-1", "small_file_filter_enabled": False})

    m = lib.add({
        "source": "drive",
        "drive_file_id": "drive-size-mismatch",
        "filename": "mismatch.safetensors",
        "model_type": "checkpoints",
        "expected_size": len(raw) + 1,
    })
    t = lib.enqueue(m["id"], action="verify")
    ModelTransfer(
        lib,
        t,
        colab_provider_factory=lambda _job: provider,
        colab_executor_factory=lambda _job: executor,
        sleep=lambda _s: None,
        poll_interval=0.0,
    ).run()

    model_row = lib.get(m["id"])
    task_row = repo.get("model_downloads", t["id"], owner)
    assert model_row["state"] == "failed"
    assert task_row["state"] == "failed"
    assert "大小不匹配" in (task_row.get("error") or "")
    assert len(provider.created) == 0


def test_colab_cpu_acquire_passes_real_colab_spec_contract(env):
    _, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    alias_specs = [
        {"key": {"variant": "CPU", "accelerator": "NONE", "shape": "STANDARD"}, "eligible": False},
        {"key": {"variant": "CPU", "accelerator": "NONE", "shape": "STANDARD"}, "eligible": True},
    ]
    provider = _FakeProvider(specs=alias_specs)

    inst, lease = _acquire_transfer_instance(
        repo,
        owner,
        {"id": "task-spec-ok"},
        {"filename": "weights.safetensors"},
        {"mode": "colab_cpu", "account_id": "acc-1"},
        provider_factory=lambda _job: provider,
        clock=lambda: 2000.0,
        sleep=lambda _s: None,
    )
    assert len(provider.created) == 1
    assert provider.created[0]["spec"]["eligible"] is True
    assert GoogleColabProvider._spec(provider.created[0]["spec"]) == PREP_SPEC_KEY
    assert lease["handle"]["owner_id"] == owner
    assert lease["handle"]["owner_job_id"] == lease["owner_job_id"]
    assert inst["state"] == "busy"


def test_colab_cpu_acquire_fails_cleanly_when_cpu_spec_ineligible(env):
    _, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    provider = _FakeProvider(
        specs=[
            {"key": dict(PREP_SPEC_KEY), "eligible": False},
            {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}, "eligible": True},
        ]
    )

    with pytest.raises(Exception, match="标准 CPU 运行时规格"):
        _acquire_transfer_instance(
            repo,
            owner,
            {"id": "task-spec-bad"},
            {"filename": "weights.safetensors"},
            {"mode": "colab_cpu", "account_id": "acc-1"},
            provider_factory=lambda _job: provider,
            clock=lambda: 2000.0,
            sleep=lambda _s: None,
        )
    assert len(provider.created) == 0
    assert all(i["state"] == "deleted" for i in repo.list("instances", owner))
    assert all(lease["state"] == "deleted" for lease in repo.list("leases", owner))


def test_colab_cpu_cu_guard_fail_closed_on_sample_error_for_select_and_reuse(env):
    _, repo, owner = env
    _create_account(repo, owner, "acc-low", "低余额账号")
    CuGuardService(repo).save(owner, {"min_balance_cu": 10.0})

    from app.gpu import ccu
    from app.gpu.model_sources import ModelError
    from app.gpu.model_transfer_colab import _select_colab_account

    with ccu.transaction(repo, owner) as session:
        ccu.setting(
            session,
            ccu._snapshot_key(owner, "acc-low"),
            {"balance": 5.0, "error": "sample_failed", "fetched_at": 1000.0},
            owner,
        )

    # New selection (both auto and pinned) must fail closed just like CuGuardService.check().
    with pytest.raises(ModelError, match="余额底线"):
        _select_colab_account(repo, owner, None, clock=lambda: 1010.0, require_live_colab_creds=True)
    with pytest.raises(ModelError, match="余额底线"):
        _select_colab_account(repo, owner, "acc-low", clock=lambda: 1010.0, require_live_colab_creds=True)

    # Reuse path must also fail closed, retire the idle instance, and refuse allocation.
    lease = repo.create(
        "leases",
        owner,
        {
            "state": "idle",
            "provider": "colab",
            "account_id": "acc-low",
            "model_transfer": True,
            "handle": {"runtime_name": "runtimes/studio-mt-low", "ready": True},
            "idle_deadline_at": 2000.0,
            "deadline_epoch": 2000.0,
        },
    )
    inst = repo.create(
        "instances",
        owner,
        {
            "state": "retained_idle",
            "provider": "colab",
            "account_id": "acc-low",
            "model_transfer": True,
            "lease_id": lease["id"],
            "idle_deadline_at": 2000.0,
            "runtime_deleted": False,
        },
    )
    provider = _FakeProvider()
    with pytest.raises(ModelError, match="余额底线"):
        _acquire_transfer_instance(
            repo,
            owner,
            {"id": "task-low"},
            {"filename": "weights.safetensors"},
            {"mode": "colab_cpu", "account_id": "acc-low"},
            provider_factory=lambda _job: provider,
            clock=lambda: 1010.0,
            sleep=lambda _s: None,
        )
    assert len(provider.created) == 0
    assert repo.get("instances", inst["id"], owner)["state"] == "releasing"
    assert repo.get("leases", lease["id"], owner)["force_stop"] is True


def test_colab_cpu_reuse_blocked_when_real_colab_disabled(env, monkeypatch):
    _, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    monkeypatch.setenv("GPU_REAL_ENABLED", "0")
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)

    from app.gpu.model_sources import ModelError

    lease = repo.create(
        "leases",
        owner,
        {
            "state": "idle",
            "provider": "colab",
            "account_id": "acc-1",
            "model_transfer": True,
            "handle": {"runtime_name": "runtimes/studio-mt-idle", "ready": True},
            "idle_deadline_at": 2000.0,
            "deadline_epoch": 2000.0,
        },
    )
    inst = repo.create(
        "instances",
        owner,
        {
            "state": "retained_idle",
            "provider": "colab",
            "account_id": "acc-1",
            "model_transfer": True,
            "lease_id": lease["id"],
            "idle_deadline_at": 2000.0,
            "runtime_deleted": False,
        },
    )

    with pytest.raises(ModelError, match="未启用真实 Colab"):
        _acquire_transfer_instance(
            repo,
            owner,
            {"id": "task-disabled"},
            {"filename": "weights.safetensors"},
            {"mode": "colab_cpu", "account_id": "acc-1"},
            provider_factory=None,
            clock=lambda: 1010.0,
            sleep=lambda _s: None,
        )
    # Existing idle instance must remain untouched (not reclaimed into busy).
    assert repo.get("instances", inst["id"], owner)["state"] == "retained_idle"
    assert repo.get("leases", lease["id"], owner)["state"] == "idle"


def test_colab_cpu_max_balance_retires_lower_balance_idle_and_selects_higher_account(env):
    _, repo, owner = env
    _create_account(repo, owner, "acc-low", "低余额账号")
    _create_account(repo, owner, "acc-high", "高余额账号")

    from app.gpu import ccu

    with ccu.transaction(repo, owner) as session:
        ccu.setting(session, ccu._snapshot_key(owner, "acc-low"), {"balance": 10.0, "fetched_at": 1000.0}, owner)
        ccu.setting(session, ccu._snapshot_key(owner, "acc-high"), {"balance": 80.0, "fetched_at": 1000.0}, owner)

    idle_lease = repo.create(
        "leases",
        owner,
        {
            "state": "idle",
            "provider": "colab",
            "account_id": "acc-low",
            "model_transfer": True,
            "handle": {"runtime_name": "runtimes/studio-mt-low", "ready": True},
            "idle_deadline_at": 2000.0,
            "deadline_epoch": 2000.0,
        },
    )
    idle_inst = repo.create(
        "instances",
        owner,
        {
            "state": "retained_idle",
            "provider": "colab",
            "account_id": "acc-low",
            "model_transfer": True,
            "lease_id": idle_lease["id"],
            "idle_deadline_at": 2000.0,
            "runtime_deleted": False,
        },
    )

    provider = _FakeProvider()
    new_inst, _new_lease = _acquire_transfer_instance(
        repo,
        owner,
        {"id": "task-max-bal"},
        {"filename": "weights.safetensors"},
        {"mode": "colab_cpu", "account_id": None, "account_selection_strategy": "max_balance"},
        provider_factory=lambda _job: provider,
        clock=lambda: 1010.0,
        sleep=lambda _s: None,
    )
    assert new_inst["account_id"] == "acc-high"
    assert repo.get("instances", idle_inst["id"], owner)["state"] == "releasing"
    assert repo.get("leases", idle_lease["id"], owner)["force_stop"] is True


@pytest.mark.parametrize("settings_patch", [{"enabled": False}, {"allow_allocation": False}])
@pytest.mark.parametrize("strategy", ["max_balance", "idle_first"])
def test_colab_cpu_does_not_reuse_an_ineligible_account(env, strategy, settings_patch):
    from app.gpu.model_sources import ModelError

    _, repo, owner = env
    account_id = "acc-disabled"
    _create_account(repo, owner, account_id, "已停用账号")
    lease = repo.create("leases", owner, {
        "state": "idle", "provider": "colab", "account_id": account_id, "model_transfer": True,
        "handle": {"runtime_name": "runtimes/studio-mt-disabled"}, "idle_deadline_at": 2000.0,
    })
    instance = repo.create("instances", owner, {
        "state": "retained_idle", "provider": "colab", "account_id": account_id, "model_transfer": True,
        "lease_id": lease["id"], "idle_deadline_at": 2000.0,
    })
    repo.update("accounts", account_id, settings_patch, owner)
    provider = _FakeProvider()

    with pytest.raises(ModelError, match="没有已启用"):
        _acquire_transfer_instance(
            repo, owner, {"id": "task-disabled"}, {"filename": "weights.safetensors"},
            {"mode": "colab_cpu", "account_selection_strategy": strategy},
            provider_factory=lambda _job: provider, clock=lambda: 1010.0,
        )
    assert not provider.created
    assert repo.get("instances", instance["id"], owner)["state"] == "releasing"
    assert repo.get("leases", lease["id"], owner)["force_stop"] is True


def test_small_file_filter_uses_civitai_reported_size_without_spinning_colab(env):
    from app.gpu.model_sources import ModelError

    _client, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    drive = _FakeDrive()
    small_bytes = _valid_safetensors(b"C" * 64)
    large_bytes = _valid_safetensors(b"G" * 128)
    probe_calls: list[str] = []

    def local_http_handler(request):
        if request.headers.get("range") == "bytes=0-0":
            probe_calls.append(str(request.url))
        return httpx.Response(200, content=small_bytes, headers={"content-length": str(len(small_bytes))})

    http = SourceHTTP({}, client=httpx.Client(transport=httpx.MockTransport(local_http_handler)), resolver=lambda _h: ["8.8.8.8"])
    provider = _FakeProvider()
    executor = _FakeExecutor(drive, {"https://civitai.com/api/download/models/999": large_bytes})

    lib = ModelLibrary(repo, owner, drive=drive, http=http)
    lib.save_transfer_settings({"mode": "colab_cpu", "small_file_filter_enabled": True, "small_file_threshold_mb": 1, "account_id": "acc-1"})

    # Validation: 0 normalizes to None; negative/bool/string rejected.
    m_zero = lib.add({
        "source": "civitai",
        "download_url": "https://civitai.com/api/download/models/100",
        "filename": "zero.safetensors",
        "model_type": "loras",
        "expected_size": None,
        "reported_size": 0,
    })
    assert m_zero["reported_size"] is None
    for bad_size in (-1, True, "123"):
        with pytest.raises(ModelError, match="报告大小"):
            lib.add({
                "source": "civitai",
                "download_url": "https://civitai.com/api/download/models/101",
                "filename": "bad.safetensors",
                "model_type": "loras",
                "reported_size": bad_size,
            })

    # 1) Small Civitai LoRA: expected_size=None, rounded reported_size <= 1 MB -> routes local without Colab CPU
    #    and rounded reported_size must NOT cause strict byte-length mismatch failure.
    m_small = lib.add({
        "source": "civitai",
        "display_name": "LP Flat AI Style",
        "download_url": "https://civitai.com/api/download/models/777",
        "filename": "LP Flat-moss-v2.safetensors",
        "model_type": "loras",
        "architecture": "MOSS Image",
        "expected_size": None,
        "reported_size": len(small_bytes) + 512,  # simulates Civitai rounded sizeKB
    })
    assert m_small["expected_size"] is None
    assert m_small["reported_size"] == len(small_bytes) + 512

    t_small = lib.enqueue(m_small["id"])
    ModelTransfer(
        lib,
        t_small,
        colab_provider_factory=lambda _job: provider,
        colab_executor_factory=lambda _job: executor,
        sleep=lambda _s: None,
        poll_interval=0.0,
    ).run()
    saved_small = lib.get(m_small["id"])
    assert saved_small["state"] == "ready"
    assert saved_small["size"] == len(small_bytes)
    assert repo.get("model_downloads", t_small["id"], owner)["transfer_mode"] == "local"
    assert len(provider.created) == 0
    assert probe_calls == []

    # 2) Large Civitai model: expected_size=None, reported_size > 1 MB -> routes to Colab CPU without probing.
    m_large = lib.add({
        "source": "civitai",
        "download_url": "https://civitai.com/api/download/models/999",
        "filename": "large-lora.safetensors",
        "model_type": "loras",
        "expected_size": None,
        "reported_size": 2 * 1024 * 1024,
    })
    t_large = lib.enqueue(m_large["id"])
    ModelTransfer(
        lib,
        t_large,
        colab_provider_factory=lambda _job: provider,
        colab_executor_factory=lambda _job: executor,
        sleep=lambda _s: None,
        poll_interval=0.0,
    ).run()
    assert lib.get(m_large["id"])["state"] == "ready"
    assert repo.get("model_downloads", t_large["id"], owner)["transfer_mode"] == "colab_cpu"
    assert len(provider.created) == 1
    assert probe_calls == []


def test_small_file_filter_probes_remote_size_when_unknown(env):
    _client, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    drive = _FakeDrive()
    small_bytes = _valid_safetensors(b"P" * 48)
    cloud_bytes = _valid_safetensors(b"Q" * 64)
    probed_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        is_probe = request.headers.get("range") == "bytes=0-0"
        if is_probe:
            probed_paths.append(path)
        if path == "/range-small.safetensors":
            if is_probe:
                return httpx.Response(
                    206,
                    content=small_bytes[:1],
                    headers={
                        "content-range": f"bytes 0-0/{len(small_bytes)}",
                        "content-length": "1",
                        "content-type": "application/octet-stream",
                    },
                )
            return httpx.Response(200, content=small_bytes, headers={"content-length": str(len(small_bytes))})
        if path == "/get200-small.safetensors":
            return httpx.Response(
                200,
                content=small_bytes,
                headers={"content-length": str(len(small_bytes)), "content-type": "application/octet-stream"},
            )
        if path == "/range-large.safetensors":
            return httpx.Response(
                206,
                content=b"X",
                headers={
                    "content-range": f"bytes 0-0/{3 * 1024 * 1024}",
                    "content-length": "1",
                    "content-type": "application/octet-stream",
                },
            )
        if path == "/html-login.safetensors":
            return httpx.Response(
                200,
                content=b"<html>login</html>",
                headers={"content-length": "18", "content-type": "text/html; charset=utf-8"},
            )
        if path == "/bad-206.safetensors":
            # 206 without Content-Range must NEVER fall back to Content-Length: 1!
            return httpx.Response(
                206,
                content=b"X",
                headers={"content-length": "1", "content-type": "application/octet-stream"},
            )
        if path == "/probe-error.safetensors":
            raise httpx.ConnectError("simulated network failure")
        return httpx.Response(404)

    http = SourceHTTP({}, client=httpx.Client(transport=httpx.MockTransport(handler)), resolver=lambda _h: ["8.8.8.8"])
    provider = _FakeProvider()
    executor = _FakeExecutor(
        drive,
        {
            "https://example.com/range-large.safetensors": cloud_bytes,
            "https://example.com/html-login.safetensors": cloud_bytes,
            "https://example.com/bad-206.safetensors": cloud_bytes,
            "https://example.com/probe-error.safetensors": cloud_bytes,
            "https://example.com/filter-disabled.safetensors": cloud_bytes,
        },
    )

    lib = ModelLibrary(repo, owner, drive=drive, http=http)
    lib.save_transfer_settings({"mode": "colab_cpu", "small_file_filter_enabled": True, "small_file_threshold_mb": 1, "account_id": "acc-1"})

    def _run_model(url: str, filename: str):
        m = lib.add({"source": "https", "download_url": url, "filename": filename, "model_type": "loras"})
        t = lib.enqueue(m["id"])
        ModelTransfer(
            lib,
            t,
            colab_provider_factory=lambda _job: provider,
            colab_executor_factory=lambda _job: executor,
            sleep=lambda _s: None,
            poll_interval=0.0,
        ).run()
        return m, repo.get("model_downloads", t["id"], owner)

    # 1) 206 Content-Range <= 1 MB -> local
    m1, t1 = _run_model("https://example.com/range-small.safetensors", "range-small.safetensors")
    assert lib.get(m1["id"])["state"] == "ready"
    assert t1["transfer_mode"] == "local"
    assert len(provider.created) == 0

    # 2) 200 Content-Length <= 1 MB -> local
    m2, t2 = _run_model("https://example.com/get200-small.safetensors", "get200-small.safetensors")
    assert lib.get(m2["id"])["state"] == "ready"
    assert t2["transfer_mode"] == "local"
    assert len(provider.created) == 0

    # 3) 206 Content-Range > 1 MB -> colab_cpu
    m3, t3 = _run_model("https://example.com/range-large.safetensors", "range-large.safetensors")
    assert lib.get(m3["id"])["state"] == "ready"
    assert t3["transfer_mode"] == "colab_cpu"
    assert len(provider.created) == 1

    # 4) HTML response, malformed 206 (Content-Length: 1 without Content-Range), and probe error all fall back safely to colab_cpu
    for path, fname in (
        ("/html-login.safetensors", "html-login.safetensors"),
        ("/bad-206.safetensors", "bad-206.safetensors"),
        ("/probe-error.safetensors", "probe-error.safetensors"),
    ):
        m_fb, t_fb = _run_model(f"https://example.com{path}", fname)
        assert lib.get(m_fb["id"])["state"] == "ready"
        assert t_fb["transfer_mode"] == "colab_cpu"

    assert probed_paths == [
        "/range-small.safetensors",
        "/get200-small.safetensors",
        "/range-large.safetensors",
        "/html-login.safetensors",
        "/bad-206.safetensors",
        "/probe-error.safetensors",
    ]

    # 5) Filter disabled -> does NOT probe at all
    lib.save_transfer_settings({"mode": "colab_cpu", "small_file_filter_enabled": False, "small_file_threshold_mb": 1, "account_id": "acc-1"})
    m5, t5 = _run_model("https://example.com/filter-disabled.safetensors", "filter-disabled.safetensors")
    assert lib.get(m5["id"])["state"] == "ready"
    assert t5["transfer_mode"] == "colab_cpu"
    assert "/filter-disabled.safetensors" not in probed_paths


def test_http_add_civitai_persists_reported_size(env, monkeypatch):
    from app import model_library_routes as routes_mod

    client, repo, owner = env
    _create_account(repo, owner, "acc-1", "账号1")
    civitai_version_payload = {
        "id": 8888,
        "modelId": 7777,
        "name": "v2",
        "baseModel": "MOSS Image",
        "model": {"id": 7777, "name": "LP Flat AI Style", "type": "LORA"},
        "files": [{
            "id": 9999,
            "name": "LP Flat-moss-v2.safetensors",
            "sizeKB": 72704.0,
            "downloadUrl": "https://civitai.com/api/download/models/8888",
            "hashes": {"SHA256": "a" * 64},
        }],
    }

    def civitai_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/model-versions/8888":
            return httpx.Response(200, json=civitai_version_payload)
        return httpx.Response(404)

    from contextlib import nullcontext

    http = SourceHTTP({}, client=httpx.Client(transport=httpx.MockTransport(civitai_handler)), resolver=lambda _h: ["8.8.8.8"])
    monkeypatch.setattr(
        routes_mod,
        "library",
        lambda st, user: nullcontext(ModelLibrary(Repository(st), user["id"], drive=_FakeDrive(), http=http)),
    )

    r = client.post(
        "/api/gpu/model-library",
        json={
            "source": "civitai",
            "source_url": "https://civitai.com/models/7777?modelVersionId=8888",
            "source_identity": {"model_id": 7777, "version_id": 8888, "file_id": 9999},
            "model_type": "loras",
            "remote_only": True,
        },
    )
    assert r.status_code == 201
    created = r.json()["data"]
    assert created["expected_size"] is None
    assert created["reported_size"] == round(72704.0 * 1024)
    assert resolve_transfer_mode(
        {"mode": "colab_cpu", "small_file_filter_enabled": True, "small_file_threshold_mb": 100},
        created["reported_size"],
    ) == "local"
