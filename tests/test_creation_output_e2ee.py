"""Tests for Creation-mode optional E2EE output transfer (X25519 + AES-256-GCM)."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import uuid
from pathlib import Path

import pytest
from app.common import APIError
from app.compute_routes import router as compute_router
from app.config import settings
from app.db import Store
from app.gpu import runtime_worker as worker
from app.gpu.artifacts import LocalArtifactStore
from app.gpu.compute import MockGPUExecutor
from app.gpu.mcp import MCPError, MCPGPUExecutor, MCPTransient
from app.gpu.output_transport import (
    BINARY,
    DEFAULT_MODE,
    E2EE,
    E2EE_SCHEME,
    creation_output_transport_settings,
    ensure_execution_e2ee_keypair,
    get_creation_output_transport,
    save_creation_output_transport_settings,
    should_encrypt_creation_outputs,
)
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.storage import asset_path
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.testclient import TestClient

ADMIN = {"Authorization": "Bearer studio-admin"}


def _make_store(tmp_path: Path) -> Store:
    return Store(f"sqlite:///{tmp_path / 'studio.db'}")


@pytest.fixture
def enc_key(monkeypatch):
    key = Fernet.generate_key().decode("ascii")
    monkeypatch.setattr(settings, "encryption_key", key)
    return key


# ---------------------------------------------------------------------------
# 1. Settings persistence & HTTP API
# ---------------------------------------------------------------------------


def test_creation_output_transport_settings_and_api(tmp_path: Path, monkeypatch, enc_key):
    monkeypatch.setattr(settings, "studio_api_token", "studio-admin")
    store = _make_store(tmp_path)

    initial = creation_output_transport_settings(store, "owner")
    assert initial["mode"] == DEFAULT_MODE == BINARY
    assert initial["e2ee_available"] is True
    assert initial["drive_storage_enabled"] is False
    assert initial["updated_at"] is None
    assert get_creation_output_transport(store, "owner") == BINARY

    app = FastAPI()
    app.state.store = store
    app.include_router(compute_router)

    @app.exception_handler(APIError)
    async def _api_error(request, exc):
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)

    client = TestClient(app)

    r_get = client.get("/api/gpu/settings/creation-output-transport", headers=ADMIN)
    assert r_get.status_code == 200
    assert r_get.json()["data"]["mode"] == BINARY

    r_put = client.put(
        "/api/gpu/settings/creation-output-transport",
        json={"mode": E2EE},
        headers=ADMIN,
    )
    assert r_put.status_code == 200
    assert r_put.json()["data"]["mode"] == E2EE
    assert r_put.json()["data"]["updated_at"] is not None

    r_bad = client.put(
        "/api/gpu/settings/creation-output-transport",
        json={"mode": "invalid"},
        headers=ADMIN,
    )
    assert r_bad.status_code == 422

    # Missing ENCRYPTION_KEY blocks switching to e2ee
    monkeypatch.setattr(settings, "encryption_key", "")
    r_unavail = client.put(
        "/api/gpu/settings/creation-output-transport",
        json={"mode": E2EE},
        headers=ADMIN,
    )
    assert r_unavail.status_code == 422
    r_back = client.put(
        "/api/gpu/settings/creation-output-transport",
        json={"mode": BINARY},
        headers=ADMIN,
    )
    assert r_back.status_code == 200
    assert r_back.json()["data"]["mode"] == BINARY
    assert r_back.json()["data"]["e2ee_available"] is False


def test_should_encrypt_creation_outputs_scope():
    assert should_encrypt_creation_outputs({"snapshot": {}}, E2EE) is True
    assert should_encrypt_creation_outputs({"snapshot": {"creation_api": True}}, E2EE) is True
    assert should_encrypt_creation_outputs({"snapshot": {"workflow_smoke": True}}, E2EE) is True
    assert should_encrypt_creation_outputs({"snapshot": {}}, BINARY) is False
    assert should_encrypt_creation_outputs({"snapshot": {"native_comfy": True}}, E2EE) is False
    assert should_encrypt_creation_outputs({"snapshot": {"system_smoke": True}}, E2EE) is False
    assert should_encrypt_creation_outputs({"snapshot": {"prep": True}}, E2EE) is False
    assert should_encrypt_creation_outputs({"prep": True, "snapshot": {}}, E2EE) is False
    assert should_encrypt_creation_outputs({"job_kind": "image_reverse", "snapshot": {}}, E2EE) is False


# ---------------------------------------------------------------------------
# 2. End-to-end encrypted transfer (small inline & multi-chunk) + key scrub
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("settings_available", [True, False])
def test_e2ee_inline_creation_flow_end_to_end(tmp_path: Path, monkeypatch, enc_key, settings_available):
    """Small PNG is encrypted on Colab, plaintext deleted, wire payload contains no plaintext, VPS decrypts & scrubs key."""
    store = _make_store(tmp_path)
    repo = Repository(store)
    save_creation_output_transport_settings(store, "owner", E2EE)

    png_bytes = MockGPUExecutor().output
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    lease = repo.create(
        "leases",
        "owner",
        {"state": "active", "account_id": "acc-1", "instance_id": "inst-1", "handle": {}},
    )
    job = repo.create(
        "jobs",
        "owner",
        {
            "state": "loading",
            "provider": "colab",
            "lease_id": lease["id"],
            "account_id": "acc-1",
            "instance_id": "inst-1",
            "snapshot": {"manifest": {"workflow_id": "wf-1", "version": "1.0.0"}, "bound_graph": {}},
        },
    )
    repo.update("leases", lease["id"], {"owner_job_id": job["id"]}, "owner")

    captured_start: dict = {}

    class StartRecorder:
        def start(self, handle, executor_job, execution_id):
            captured_start["payload"] = MCPGPUExecutor._payload(executor_job, execution_id, "/content/ai-studio/" + execution_id)
            return {"execution_id": execution_id}

    scheduler = Scheduler(repo, executor_factory=lambda _: StartRecorder())
    if not settings_available:
        read = store.get

        def fail_transport_read(kind, ident, owner=None):
            if kind == "settings" and ident.startswith("creation-output-transport:"):
                raise OSError("transport settings unavailable")
            return read(kind, ident, owner)

        monkeypatch.setattr(store, "get", fail_transport_read)
    started_job = scheduler._load(job)
    if not settings_available:
        assert not captured_start
        assert started_job["state"] == "cleaning_up"
        assert started_job["error_code"] == "gpu_start_failed"
        return
    assert started_job["state"] == "running"
    execution_id = started_job["execution_id"]

    # Public key only in worker payload; private key encrypted in DB executions row.
    payload = captured_start["payload"]
    assert payload["output_e2ee"]["scheme"] == E2EE_SCHEME
    assert len(base64.b64decode(payload["output_e2ee"]["recipient_pubkey"])) == 32
    assert "priv" not in json.dumps(payload).lower()

    exec_row = repo.get("executions", execution_id, "owner")
    assert exec_row["output_transport_mode"] == E2EE
    assert isinstance(exec_row["e2ee_privkey_enc"], str) and exec_row["e2ee_privkey_enc"]

    # Idempotent retry of keypair returns the exact same public key.
    same_cfg = ensure_execution_e2ee_keypair(repo, "owner", execution_id)
    assert same_cfg["recipient_pubkey"] == payload["output_e2ee"]["recipient_pubkey"]

    # Run Colab worker locally against payload with output_e2ee.
    remote = tmp_path / "remote"
    root = remote / execution_id
    root.mkdir(parents=True)
    payload_file = root / "payload.json"
    payload_file.write_text(
        json.dumps(
            {
                "execution_dir": str(root),
                "execution_id": execution_id,
                "owner_id": "owner",
                "output_transport": "mcp-chunks-v1",
                "output_e2ee": payload["output_e2ee"],
            }
        )
    )
    monkeypatch.setattr(worker, "_snapshot", lambda _: ({}, {}, {}))

    def fake_comfy(*args):
        out_dir = root / "outputs"
        out_dir.mkdir(exist_ok=True)
        (out_dir / "result.png").write_bytes(png_bytes)
        return [{"path": "outputs/result.png", "mime": "image/png"}]

    monkeypatch.setattr(worker, "_run_comfy", fake_comfy)
    assert worker.main([str(payload_file)]) == 0

    # Plaintext file must be unlinked on Colab; only encrypted .enc remains.
    assert not (root / "outputs" / "result.png").exists()
    enc_file = root / "outputs" / "result.png.enc"
    assert enc_file.is_file()
    assert png_bytes not in enc_file.read_bytes()
    assert not enc_file.read_bytes().startswith(b"\x89PNG")

    meta = json.loads((root / "meta.json").read_text())
    assert meta["artifacts"][0]["path"] == "outputs/result.png.enc"
    assert meta["artifacts"][0]["e2ee"]["scheme"] == E2EE_SCHEME

    # VPS polls over MCP: capture every wire reply and prove no plaintext PNG bytes cross the wire.
    wire_replies: list[str] = []
    executor = object.__new__(MCPGPUExecutor)
    executor.owner_id = "owner"
    executor.store = repo
    executor.artifact_store = LocalArtifactStore(settings.data_dir / "assets" / "artifacts")
    executor._session = lambda *args: "offline-session"

    def fake_tool(name, args):
        buf = io.StringIO()
        code = args["code"].replace("/content/ai-studio", str(remote))
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "trusted-generated-code", "exec"), {})
        raw_out = buf.getvalue()
        wire_replies.append(raw_out)
        return json.loads(raw_out)

    executor._tool = fake_tool
    poll_result = executor.poll({}, started_job)
    assert poll_result["state"] == "completed"
    assert len(wire_replies) == 1  # Small encrypted PNG fits in inline_artifacts
    assert base64.b64encode(png_bytes).decode("ascii") not in wire_replies[0]
    assert base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii") not in wire_replies[0]

    # Private key must be scrubbed right after decryption succeeds.
    exec_after = repo.get("executions", execution_id, "owner")
    assert exec_after["e2ee_privkey_enc"] is None

    # Staging ciphertext files must be cleaned up.
    assert not list((settings.data_dir / "assets" / "artifacts").glob("*.e2ee.*"))

    # Commit decrypted artifact to private gallery and verify exact plaintext PNG bytes.
    class DoneExecutor:
        def poll(self, *args):
            return poll_result

    scheduler2 = Scheduler(repo, executor_factory=lambda _: DoneExecutor())
    uploaded = scheduler2._upload(scheduler2._run(started_job))
    assert uploaded["state"] == "cleaning_up"
    asset = repo.store.get("assets", uploaded["output_asset_ids"][0], "owner")
    assert asset["upload_state"] == "verified"
    assert asset_path(asset).read_bytes() == png_bytes


def test_e2ee_multichunk_transfer_resumes_after_interruption(tmp_path: Path, monkeypatch, enc_key):
    """Multi-MiB encrypted artifact survives transient interruption mid-transfer and resumes ciphertext offset."""
    store = _make_store(tmp_path)
    repo = Repository(store)
    execution_id = str(uuid.uuid4())
    content = (b"SECRET_MEDIA_BLOCK_1234567890" * 60000)  # ~1.74 MiB (> 1 MiB chunk)

    job = repo.create("jobs", "owner", {"state": "running", "execution_id": execution_id})
    repo.create("leases", "owner", {"owner_job_id": job["id"], "state": "active", "handle": {}})
    repo.create("executions", "owner", {"job_id": job["id"], "state": "starting"}, record_id=execution_id)
    e2ee_cfg = ensure_execution_e2ee_keypair(repo, "owner", execution_id)

    remote = tmp_path / "remote"
    root = remote / execution_id
    root.mkdir(parents=True)
    payload_file = root / "payload.json"
    payload_file.write_text(
        json.dumps(
            {
                "execution_dir": str(root),
                "execution_id": execution_id,
                "owner_id": "owner",
                "output_transport": "mcp-chunks-v1",
                "output_e2ee": {**e2ee_cfg, "chunk_size": 512 * 1024},
            }
        )
    )
    monkeypatch.setattr(worker, "_snapshot", lambda _: ({}, {}, {}))

    def fake_comfy(*args):
        out_dir = root / "outputs"
        out_dir.mkdir(exist_ok=True)
        (out_dir / "clip.mp4").write_bytes(content)
        return [{"path": "outputs/clip.mp4", "mime": "video/mp4"}]

    monkeypatch.setattr(worker, "_run_comfy", fake_comfy)
    assert worker.main([str(payload_file)]) == 0
    assert not (root / "outputs" / "clip.mp4").exists()

    objects = LocalArtifactStore(settings.data_dir / "assets" / "artifacts")

    def make_executor(fail_on_second_chunk: bool):
        ex = object.__new__(MCPGPUExecutor)
        ex.owner_id = "owner"
        ex.store = repo
        ex.artifact_store = objects
        ex._session = lambda *args: "session"
        calls: list[str] = []

        def tool(name, args):
            calls.append(args["code"])
            if fail_on_second_chunk and len(calls) == 3:
                raise MCPTransient("simulated mid-ciphertext disconnect")
            buf = io.StringIO()
            code = args["code"].replace("/content/ai-studio", str(remote))
            with contextlib.redirect_stdout(buf):
                exec(compile(code, "trusted-generated-code", "exec"), {})
            raw_out = buf.getvalue()
            assert b"SECRET_MEDIA_BLOCK_1234567890" not in raw_out.encode()
            return json.loads(raw_out)

        ex._tool = tool
        return ex, calls

    clock = [100.0]
    first_ex, first_calls = make_executor(fail_on_second_chunk=True)
    interrupted = Scheduler(repo, executor_factory=lambda _: first_ex, clock=lambda: clock[0])._run(job)
    assert interrupted["state"] == "running"
    assert interrupted["poll_retry_count"] == 1
    assert len(first_calls) == 3  # poll + chunk 0 + interrupted chunk 1

    # Private key must STILL be present since transfer was not completed.
    assert repo.get("executions", execution_id, "owner")["e2ee_privkey_enc"] is not None

    # Rebuild scheduler & executor after backoff; resumes from chunk 1 offset without re-reading chunk 0!
    clock[0] = interrupted["poll_retry_at"] + 1
    second_ex, second_calls = make_executor(fail_on_second_chunk=False)
    recovered = Scheduler(repo, executor_factory=lambda _: second_ex, clock=lambda: clock[0])._run(interrupted)
    assert recovered["state"] == "uploading"
    assert recovered["poll_retry_count"] == 0
    assert len(second_calls) == 2  # poll + remaining chunk 1 only!

    verified, path = objects.verify_manifest(recovered["outputs"][0], "owner", execution_id)
    assert verified["upload_state"] == "verified"
    assert path.read_bytes() == content
    assert repo.get("executions", execution_id, "owner")["e2ee_privkey_enc"] is None


# ---------------------------------------------------------------------------
# 3. Security negative tests: tamper detection, downgrade rejection, failure scrub
# ---------------------------------------------------------------------------


def test_e2ee_rejects_ciphertext_tampering(tmp_path: Path, monkeypatch, enc_key):
    store = _make_store(tmp_path)
    repo = Repository(store)
    execution_id = str(uuid.uuid4())
    repo.create("executions", "owner", {"job_id": "job-t", "state": "starting"}, record_id=execution_id)
    e2ee_cfg = ensure_execution_e2ee_keypair(repo, "owner", execution_id)

    remote = tmp_path / "remote"
    root = remote / execution_id
    root.mkdir(parents=True)
    payload_file = root / "payload.json"
    payload_file.write_text(
        json.dumps(
            {
                "execution_dir": str(root),
                "execution_id": execution_id,
                "owner_id": "owner",
                "output_transport": "mcp-chunks-v1",
                "output_e2ee": e2ee_cfg,
            }
        )
    )
    monkeypatch.setattr(worker, "_snapshot", lambda _: ({}, {}, {}))

    def fake_comfy(*args):
        out_dir = root / "outputs"
        out_dir.mkdir(exist_ok=True)
        (out_dir / "img.png").write_bytes(MockGPUExecutor().output)
        return [{"path": "outputs/img.png", "mime": "image/png"}]

    monkeypatch.setattr(worker, "_run_comfy", fake_comfy)
    assert worker.main([str(payload_file)]) == 0

    # Tamper with ciphertext AND even recompute ciphertext_sha256 in meta.json to test GCM auth tag!
    enc_path = root / "outputs" / "img.png.enc"
    raw = bytearray(enc_path.read_bytes())
    raw[0] ^= 0xFF
    enc_path.write_bytes(bytes(raw))
    meta_path = root / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["artifacts"][0]["e2ee"]["ciphertext_sha256"] = hashlib.sha256(bytes(raw)).hexdigest()
    meta_path.write_text(json.dumps(meta))

    ex = object.__new__(MCPGPUExecutor)
    ex.owner_id = "owner"
    ex.store = repo
    ex.artifact_store = LocalArtifactStore(settings.data_dir / "assets" / "artifacts")
    ex._session = lambda *args: "session"

    def tool(name, args):
        buf = io.StringIO()
        code = args["code"].replace("/content/ai-studio", str(remote))
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "trusted-generated-code", "exec"), {})
        return json.loads(buf.getvalue())

    ex._tool = tool
    job = repo.create("jobs", "owner", {"state": "running", "execution_id": execution_id})
    with pytest.raises(MCPError, match="authentication failed"):
        ex.poll({}, job)


def test_e2ee_rejects_plaintext_downgrade_and_unexpected_e2ee(tmp_path: Path, enc_key):
    store = _make_store(tmp_path)
    repo = Repository(store)

    # Case A: Execution expects E2EE, remote responds with plaintext artifact -> rejected!
    exec_e2ee = str(uuid.uuid4())
    repo.create("executions", "owner", {"job_id": "job-d", "state": "starting"}, record_id=exec_e2ee)
    ensure_execution_e2ee_keypair(repo, "owner", exec_e2ee)
    plain = b"not-encrypted"
    plain_item = {
        "filename": "a.png",
        "path": "outputs/a.png",
        "mime": "image/png",
        "size_bytes": len(plain),
        "sha256": hashlib.sha256(plain).hexdigest(),
    }

    ex = object.__new__(MCPGPUExecutor)
    ex.owner_id = "owner"
    ex.store = repo
    ex.artifact_store = LocalArtifactStore(settings.data_dir / "assets" / "artifacts")
    ex._session = lambda *args: "session"
    ex._tool = lambda name, args: {"state": "completed", "execution_id": exec_e2ee, "artifacts": [plain_item]}

    job_e2ee = repo.create("jobs", "owner", {"state": "running", "execution_id": exec_e2ee})
    with pytest.raises(MCPError, match="downgrade rejected"):
        ex.poll({}, job_e2ee)

    # Case B: Execution expects binary, remote unexpectedly sends e2ee field -> rejected!
    exec_bin = str(uuid.uuid4())
    repo.create("executions", "owner", {"job_id": "job-b", "state": "starting"}, record_id=exec_bin)
    ex._tool = lambda name, args: {
        "state": "completed",
        "execution_id": exec_bin,
        "artifacts": [{**plain_item, "e2ee": {"scheme": E2EE_SCHEME}}],
    }
    job_bin = repo.create("jobs", "owner", {"state": "running", "execution_id": exec_bin})
    with pytest.raises(MCPError, match="unexpected E2EE"):
        ex.poll({}, job_bin)

    # Case C: Execution expects E2EE, remote responds with legacy plaintext `outputs` -> rejected!
    ex._tool = lambda name, args: {
        "state": "completed",
        "execution_id": exec_e2ee,
        "outputs": [
            {
                "filename": "a.png",
                "mime": "image/png",
                "content": base64.b64encode(plain).decode("ascii"),
            }
        ],
    }
    with pytest.raises(MCPError, match="legacy plaintext outputs rejected"):
        ex.poll({}, job_e2ee)

    # Case D: Execution expects E2EE, remote responds with pre-staged `storage` artifact -> rejected!
    ex._tool = lambda name, args: {
        "state": "completed",
        "execution_id": exec_e2ee,
        "artifacts": [{**plain_item, "storage": "drive", "file_id": "fake-id"}],
    }
    with pytest.raises(MCPError, match="plaintext downgrade rejected"):
        ex.poll({}, job_e2ee)


def test_finish_cleanup_scrubs_e2ee_private_key_and_staging_on_failure(tmp_path: Path, monkeypatch, enc_key):
    from app.gpu.output_transport import CipherStagingStore

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    store = _make_store(tmp_path)
    repo = Repository(store)
    execution_id = str(uuid.uuid4())
    job = repo.create("jobs", "owner", {"state": "cleaning_up", "execution_id": execution_id})
    repo.create("executions", "owner", {"job_id": job["id"], "state": "starting"}, record_id=execution_id)
    ensure_execution_e2ee_keypair(repo, "owner", execution_id)
    assert repo.get("executions", execution_id, "owner")["e2ee_privkey_enc"] is not None

    staging = CipherStagingStore(tmp_path / "assets" / "artifacts")
    key = "a" * 32
    cipher_chunk = b"encrypted-bytes-partial"
    staging.begin(key, "owner", execution_id, len(cipher_chunk) + 16, hashlib.sha256(cipher_chunk).hexdigest())
    staging.append(key, "owner", execution_id, 0, cipher_chunk)
    assert (tmp_path / "assets" / "artifacts" / f"{key}.e2ee.bin").is_file()
    assert (tmp_path / "assets" / "artifacts" / f"{key}.e2ee.json").is_file()

    Scheduler(repo)._finish_cleanup(job, "failed", "worker failed")
    assert repo.get("executions", execution_id, "owner")["e2ee_privkey_enc"] is None
    assert not (tmp_path / "assets" / "artifacts" / f"{key}.e2ee.bin").exists()
    assert not (tmp_path / "assets" / "artifacts" / f"{key}.e2ee.json").exists()
