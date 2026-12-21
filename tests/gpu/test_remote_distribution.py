"""Exercise the actual MCP payloads without the checkout or editable-install .pth files."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import sysconfig
import uuid
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pytest
from app.gpu import mcp, reverse_models
from app.gpu.colab import build_stdin_secret_challenge

_BASE = {"runtime_worker.py", "reverse_vm.py"}
_DRIVE = {"node_persistence.py", "native_drive_client.py", "native_drive_sync.py", "drive_crypto.py"}
_MODELS = {"native_models.py", "model_dependencies.py", "model_sources.py"}
_REVERSE = {"reverse_worker.py", "reverse_models.py", "runtime_worker.py"}


def _env(root: Path, *, packages=False):
    # -S skips site initialization. Only the model/crypto probes need installed third-party packages.
    env = {"HOME": str(root)}
    if packages:
        env["PYTHONPATH"] = sysconfig.get_path("purelib")
    return env


def _probe(root: Path, script: str, *, packages=False):
    subprocess.run(
        [sys.executable, "-S", "-"], input=script, text=True, cwd=root,
        env=_env(root, packages=packages), check=True, timeout=15,
    )


def _execute(code: str, root: Path):
    output = io.StringIO()
    with redirect_stdout(output):
        exec(code.replace("/content/ai-studio", str(root)), {})
    return json.loads(output.getvalue())


def _launch(code: str, root: Path, job: Path, files: set[str], *, expected_exit=0):
    children = []
    popen = subprocess.Popen

    def isolated(argv, **kwargs):
        assert argv[0] == sys.executable
        assert Path(argv[1]).parent == job
        env = _env(job, packages="model_transfer_worker.py" in files)
        child = popen([argv[0], "-S", *argv[1:]], env=env, **kwargs)
        children.append(child)
        return child

    with patch.object(subprocess, "Popen", isolated):
        try:
            assert _execute(code, root)["started"] is True
            assert {p.name for p in job.glob("*.py")} == files
            marker = (job / "marker.json").read_bytes()
            assert _execute(code, root)["existing"] is True
            assert len(children) == 1
            assert (job / "marker.json").read_bytes() == marker
            exit_code = children[0].wait(timeout=15)
            assert exit_code == expected_exit
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                    child.wait()
    return json.loads((job / "status.json").read_text())


@pytest.mark.parametrize("fast", [True, False])
def test_creation_bootstrap_and_lost_reply(tmp_path, monkeypatch, fast):
    monkeypatch.setenv("CREATION_FAST_CONTROL_PLANE", "1" if fast else "0")
    execution = str(uuid.uuid4())
    job = tmp_path / execution
    payload = {"execution_dir": str(job), "snapshot": {"manifest": {"reviewed": False}}}
    code = mcp.build_bootstrap_code(execution, payload)
    expected = _BASE if fast else _BASE | _DRIVE | {"native_runtime.py"}
    status = _launch(code, tmp_path, job, expected)
    # Reaching manifest validation requires the worker's deferred reverse_vm import.
    assert status["state"] == "failed"
    assert "not reviewed and published" in status["error_message"]


@pytest.mark.parametrize("kind", ["reverse", "caption", "transfer"])
def test_specialized_launch_and_cleanup(tmp_path, kind):
    execution = str(uuid.uuid4())
    job = tmp_path / execution
    if kind == "reverse":
        payload = {"model_key": next(iter(reverse_models.MODELS)), "output_style": "invalid"}
        code = mcp.build_reverse_launch_code(execution, payload, b"fixture")
        status = _launch(code, tmp_path, job, _REVERSE)
        assert status["error_code"] == "reverse_style_invalid"
        assert not (job / "input.bin").exists()
    elif kind == "caption":
        code = mcp.build_caption_launch_code(execution, {})
        status = _launch(code, tmp_path, job, _REVERSE | {"caption_batch_worker.py"})
        assert status["error_code"] == "caption_engine_invalid"
        assert not (job / "tmp_images").exists()
    else:
        job = tmp_path / "model-transfer" / execution
        code = mcp.build_model_transfer_bootstrap_code(execution, {"action": "invalid"})
        status = _launch(code, tmp_path, job, {"model_transfer_worker.py", "model_sources.py"}, expected_exit=1)
        assert "invalid" in status["error_message"]
        assert not (job / "payload.json").exists()
        cleanup = mcp.build_model_transfer_cleanup_code(execution)
        assert _execute(cleanup, tmp_path)["cleaned"] is True
        assert not job.exists()
        assert _execute(cleanup, tmp_path)["cleaned"] is False
    assert status["state"] == "failed"


def test_native_distribution_and_sync_restart(tmp_path):
    execution = str(uuid.uuid4())
    job = tmp_path / execution
    payload = {
        "execution_dir": str(job),
        "snapshot": {"native_comfy": True},
        "native_secrets": {},  # The remote runtime defaults to local storage.
    }
    code = mcp.build_bootstrap_code(execution, payload)
    status = _launch(code, tmp_path, job, _BASE | _DRIVE | _MODELS | {"native_runtime.py"})
    assert status["error_message"] == "missing workflow manifest"
    assert "native_secrets" not in json.loads((job / "payload.json").read_text())

    # Run the delivered bootstrap up to venv creation, after both copy stages, without Colab.
    native = tmp_path / "native"
    _probe(job, """
import importlib.util
from pathlib import Path
from unittest.mock import Mock
assert importlib.util.find_spec("app") is None
import native_runtime as boot
import runtime_worker as worker

boot.ROOT = Path.cwd().parent / "native"
comfy = boot.ROOT / "ComfyUI"
comfy.mkdir(parents=True)
(comfy / "manager_requirements.txt").touch()
boot._install_system_apt = Mock()
boot._ensure_comfy_checkout = Mock()
worker.ensure_domain_venv = Mock(side_effect=StopIteration)
payload = {
    "native_flags": {"NATIVE_PARALLEL_BOOTSTRAP": "0"},
    "snapshot": {"manifest": {"comfy_commit": "a" * 40}},
    "native_secrets": {
        "connection_mode": "native_ssh", "catalog": [], "model_channel": "fixture",
        "drive_auth": {}, "drive_account": "test", "models_folder_id": "test-folder",
        "directories": {}, "rules": [],
    },
}
try:
    boot.run(Path.cwd(), payload, Mock())
except StopIteration:
    pass
worker.ensure_domain_venv.assert_called_once()
""")
    assert {p.name for p in native.glob("*.py")} == _DRIVE | _MODELS | {"runtime_worker.py"}
    _probe(native, """
import importlib.util
assert importlib.util.find_spec("app") is None
import native_models, drive_crypto
""", packages=True)

    # Restart with only the persistent directory available. No network credentials or Drive calls.
    _probe(native, """
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import native_drive_sync as sync

root = Path.cwd()
client = SimpleNamespace(native_drive_subdir="native-comfy", lease_id="fixture", owner_folder_id="fixture")
args = [str(root / "native_drive_sync.py"), "serve", "--root", str(root), "--port", "0"]
for _ in range(2):
    daemon = sync.NativeDriveSyncDaemon(root, client, port=0)
    try:
        addr = daemon.start(run_recovery=True, start_worker=False, args=args)
        state = json.loads((root / "sync-state.json").read_text())
        assert state["sync_addr"] == addr
        assert state["sync_args"] == [sys.executable, *args]
        assert sync.request_sync_control(root, "GET", "/status")[0] == 200
    finally:
        daemon.stop()
""")

    # A cold hydrate and a watchdog restart must both refuse to fall back to plaintext.
    policy = {"protocol_version": 1, "requires_key_delivery": True}
    (native / "drive-encryption-policy.json").write_text(json.dumps(policy))
    restart = json.loads((native / "sync-state.json").read_text())["sync_args"]
    for command in ("hydrate", "serve"):
        argv = restart if command == "serve" else [*restart[:2], "hydrate", "--root", str(native)]
        proc = subprocess.run(
            [argv[0], "-S", *argv[1:]], cwd=native, env=_env(native),
            capture_output=True, text=True, timeout=15,
        )
        assert proc.returncode != 0
        assert "refusing plaintext fallback" in proc.stderr


def test_native_distribution_without_optional_drive_modules(tmp_path, monkeypatch):
    from app.gpu import native_runtime

    # Simulate an older installation with just the two mandatory Drive files.
    for name in ("node_persistence.py", "native_drive_client.py"):
        (tmp_path / name).write_bytes(Path(native_runtime.__file__).with_name(name).read_bytes())
    monkeypatch.setattr(native_runtime, "__file__", str(tmp_path / "native_runtime.py"))
    execution = str(uuid.uuid4())
    job = tmp_path / execution
    payload = {"execution_dir": str(job), "snapshot": {"native_comfy": True}}
    code = mcp.build_bootstrap_code(execution, payload)
    files = _BASE | _MODELS | {"native_runtime.py", "node_persistence.py", "native_drive_client.py"}
    status = _launch(code, tmp_path, job, files)
    assert status["error_message"] == "missing workflow manifest"

    prompt = build_stdin_secret_challenge(lease_id="fixture", execution_id=execution)
    policy = {"protocol_version": 1, "requires_key_delivery": True}
    with pytest.raises(mcp.MCPError, match=r"drive_crypto\.py"):
        mcp.build_bootstrap_code(execution, {**payload, "drive_encryption": policy}, key_delivery_prompt=prompt)


def test_encrypted_native_launch_rejects_invalid_pipe_bundle(tmp_path):
    execution = str(uuid.uuid4())
    job = tmp_path / execution
    payload = {
        "execution_dir": str(job),
        "snapshot": {"native_comfy": True},
        "native_secrets": {"model_storage_mode": "local"},
        "drive_encryption": {"protocol_version": 1, "requires_key_delivery": True},
    }
    prompt = build_stdin_secret_challenge(lease_id="fixture", execution_id=execution)
    code = mcp.build_bootstrap_code(execution, payload, key_delivery_prompt=prompt)
    with patch("getpass.getpass", return_value="{}") as getpass:
        status = _launch(code, tmp_path, job, _BASE | _DRIVE | _MODELS | {"native_runtime.py"}, expected_exit=1)
    getpass.assert_called_once_with(prompt)
    assert status["error_code"] == "gpu_worker_bootstrap_failed"
    assert "unsupported drive encryption key bundle format" in status["error_message"]
