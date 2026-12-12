"""Tests for Phase 2.5 mountless minimal native ComfyUI bootstrap (no fuse3 / no rclone)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from app.gpu import native, native_runtime, node_persistence


def test_disable_rclone_mount_flag_default_and_override(monkeypatch):
    assert "NATIVE_DISABLE_RCLONE_MOUNT" in node_persistence.NATIVE_FLAG_NAMES
    monkeypatch.delenv("NATIVE_DISABLE_RCLONE_MOUNT", raising=False)
    assert native.native_optimization_flags()["NATIVE_DISABLE_RCLONE_MOUNT"] == "0"
    monkeypatch.setenv("NATIVE_DISABLE_RCLONE_MOUNT", "1")
    assert native.native_optimization_flags()["NATIVE_DISABLE_RCLONE_MOUNT"] == "1"


def test_install_system_apt_excludes_fuse3_when_mountless():
    cmds: list[list[str]] = []
    worker = SimpleNamespace(_run=lambda cmd, **kw: cmds.append(list(cmd)))

    native_runtime._install_system_apt(worker, include_fuse=False)
    assert len(cmds) == 2
    assert cmds[0][:2] == ["apt-get", "update"]
    assert "mesa-vulkan-drivers" in cmds[1]
    assert "fuse3" not in cmds[1]

    cmds.clear()
    native_runtime._install_system_apt(worker)
    assert "fuse3" in cmds[1]
    assert "mesa-vulkan-drivers" in cmds[1]


@pytest.mark.parametrize("parallel_flag", ["1", "0"])
def test_mountless_run_skips_fuse_and_rclone_and_uses_canary_workspace(tmp_path, monkeypatch, parallel_flag):
    root = tmp_path / "native"
    comfy = root / "ComfyUI"
    comfy.mkdir(parents=True)
    (comfy / "requirements.txt").write_text("", encoding="utf-8")
    (comfy / "manager_requirements.txt").write_text("", encoding="utf-8")
    (comfy / "input").mkdir()
    (comfy / "input" / "example.png").write_bytes(b"png")

    monkeypatch.setattr(native_runtime, "ROOT", root)
    monkeypatch.setattr(native_runtime, "_ensure_comfy_checkout", lambda *a, **kw: None)
    monkeypatch.setattr(native_runtime, "_install_base_python", lambda *a, **kw: None)
    monkeypatch.setattr(native_runtime, "wait_for_comfy", lambda *a, **kw: None)
    monkeypatch.setattr(native_runtime, "verify_manager", lambda *a, **kw: None)
    monkeypatch.setattr(native_runtime, "wait_for_tunnel", lambda *a, **kw: None)

    def _forbidden(*_a, **_kw):
        raise AssertionError("rclone / mount_drive must never be invoked in mountless mode")

    monkeypatch.setattr(native_runtime, "install_rclone", _forbidden)
    monkeypatch.setattr(native_runtime, "_write_rclone_config", _forbidden)
    monkeypatch.setattr(native_runtime, "mount_drive", _forbidden)

    apt_calls: list[list[str]] = []
    popen_calls: list[list[str]] = []

    def _fake_popen(args, **kw):
        popen_calls.append(list(args))
        return SimpleNamespace(pid=4242, poll=lambda: None, terminate=lambda: None, wait=lambda **k: 0)

    monkeypatch.setattr(native_runtime.subprocess, "Popen", _fake_popen)

    persistence_inits: list[dict] = []

    def _fake_persistence(p_root, p_comfy, p_user, **kw):
        persistence_inits.append({"root": p_root, "comfy": p_comfy, "user": p_user})
        return SimpleNamespace(
            user=p_user,
            remote=SimpleNamespace(available=lambda: True),
            restore=lambda *_a, **_kw: {},
            dependencies=lambda *_a, **_kw: None,
            stamp_cached_dependencies=lambda *_a, **_kw: None,
        )

    monkeypatch.setattr(node_persistence, "Persistence", _fake_persistence)
    monkeypatch.setattr(node_persistence, "protect_environment", lambda *_a, **_kw: {"torch": "2.6"})
    monkeypatch.setitem(sys.modules, "node_persistence", node_persistence)

    from app.gpu import runtime_worker as worker

    monkeypatch.setitem(sys.modules, "runtime_worker", worker)
    monkeypatch.setattr(worker, "_run", lambda cmd, **kw: apt_calls.append(list(cmd)))
    monkeypatch.setattr(worker, "_process_metadata", lambda pid: {"start_id": f"sid-{pid}"})
    monkeypatch.setattr(worker, "ensure_domain_venv", lambda venv_dir: venv_dir / "bin" / "python")
    monkeypatch.setattr(worker, "domain_python_env", lambda venv_dir, extra=None: {})
    monkeypatch.setattr(worker, "ensure_vm_baseline", lambda studio_root=None: {"digest": "abc"})
    monkeypatch.setattr(worker, "venv_site_dir", lambda venv_dir: tmp_path / "nosite")

    stages_seen: list[str] = []
    stages = SimpleNamespace(
        start=lambda name: stages_seen.append(name),
        end=lambda: None,
        timings={},
    )
    job_root = tmp_path / "job"
    job_root.mkdir()
    payload = {
        "native_flags": {
            "NATIVE_DISABLE_RCLONE_MOUNT": "1",
            "NATIVE_PARALLEL_BOOTSTRAP": parallel_flag,
        },
        "snapshot": {"manifest": {"comfy_commit": "deadbeef"}},
        "native_secrets": {
            "connection_mode": "native_ssh",
            "model_storage_mode": "local",
            "native_drive_subdir": "native-comfy-canary",
            "lease_id": "lease-canary-1",
            "owner_folder_id": "owner-folder-123",
            "models_folder_id": "models-folder-456",
            "client_id": "cid",
            "client_secret": "csec",
            "refresh_token": "rtok",
            "access_token": "atok",
            "max_upload_mb": 200,
            "catalog": [],
            "model_channel": "ch-1",
            "drive_auth": {},
            "drive_account": "acc-1",
            "directories": {},
            "rules": [],
        },
    }

    monkeypatch.setenv("NATIVE_DISABLE_RCLONE_MOUNT", "0")
    monkeypatch.setenv("NATIVE_PARALLEL_BOOTSTRAP", "1")
    artifacts = native_runtime.run(job_root, payload, stages)

    assert len(artifacts) == 1
    assert apt_calls and all("fuse3" not in cmd for cmd in apt_calls)
    assert any("mesa-vulkan-drivers" in cmd for cmd in apt_calls)
    assert not (root / "rclone").exists()
    assert not (root / "rclone.conf").exists()
    assert not (root / "drive").exists()

    ws = root / "workspace" / "native-comfy-canary"
    for sub in ("user", "input", "output", "warmup"):
        assert (ws / sub).is_dir()
    assert (comfy / "input").is_symlink()
    assert (comfy / "input").resolve() == (ws / "input").resolve()
    assert (comfy / "input.checkout" / "example.png").is_file()

    auth_doc = json.loads((root / "drive-auth.json").read_text(encoding="utf-8"))
    assert auth_doc["native_drive_subdir"] == "native-comfy-canary"
    assert auth_doc["lease_id"] == "lease-canary-1"

    local_cfg = json.loads((root / "local-model-config.json").read_text(encoding="utf-8"))
    assert local_cfg["native_drive_subdir"] == "native-comfy-canary"

    assert persistence_inits[0]["user"] == ws / "user"

    comfy_cmd = next(cmd for cmd in popen_calls if "main.py" in cmd)
    assert comfy_cmd[comfy_cmd.index("--user-directory") + 1] == str(ws / "user")
    assert comfy_cmd[comfy_cmd.index("--input-directory") + 1] == str(ws / "input")
    assert comfy_cmd[comfy_cmd.index("--output-directory") + 1] == str(ws / "output")

    state_doc = json.loads((root / "state.json").read_text(encoding="utf-8"))
    assert state_doc["mountless_mode"] is True
    assert state_doc["native_drive_subdir"] == "native-comfy-canary"
    assert state_doc["workspace_dir"] == str(ws)
    assert "rclone_pid" not in state_doc
    assert "rclone_args" not in state_doc

    evidence = json.loads((job_root / "outputs" / "native-ready.json").read_text(encoding="utf-8"))
    assert evidence["mountless_mode"] is True
    assert evidence["native_drive_subdir"] == "native-comfy-canary"


def test_mountless_rejects_drive_mount_storage_mode(tmp_path, monkeypatch):
    root = tmp_path / "native"
    monkeypatch.setattr(native_runtime, "ROOT", root)
    from app.gpu import runtime_worker as worker

    monkeypatch.setitem(sys.modules, "runtime_worker", worker)
    stages = SimpleNamespace(start=lambda *a: None, end=lambda: None, timings={})
    payload = {
        "native_flags": {"NATIVE_DISABLE_RCLONE_MOUNT": "1"},
        "snapshot": {"manifest": {"comfy_commit": "deadbeef"}},
        "native_secrets": {
            "connection_mode": "native_ssh",
            "model_storage_mode": "drive_mount",
            "native_drive_subdir": "native-comfy-canary",
        },
    }
    monkeypatch.setenv("NATIVE_DISABLE_RCLONE_MOUNT", "0")
    with pytest.raises(RuntimeError, match="local model storage mode"):
        native_runtime.run(tmp_path, payload, stages)


def test_probe_in_mountless_mode_skips_rclone_rc(tmp_path, monkeypatch):
    probe_src = native_runtime.EXTENSION[
        native_runtime.EXTENSION.index("def open_writes():") : native_runtime.EXTENSION.index("def index_status(")
    ]
    patched_src = probe_src.replace('Path("/content/ai-studio/native")', f"Path({str(tmp_path)!r})")
    (tmp_path / "mountless-mode.json").write_text(json.dumps({"enabled": True}), encoding="utf-8")

    def _fake_urlopen(req, timeout=5):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "5572" in url:
            raise AssertionError("probe() must not query rclone RC port 5572 in mountless mode")
        assert "/manager/queue/status" in url

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b'{"is_processing": false, "in_progress_count": 0, "pending_count": 0, "total_count": 0, "done_count": 0}'

        return _Resp()

    ns: dict = {
        "os": __import__("os"),
        "json": json,
        "Path": Path,
        "Request": native_runtime.urlopen,
        "urlopen": _fake_urlopen,
    }
    exec(compile(patched_src, "probe_test", "exec"), ns)
    result = ns["probe"](check_plugins=False)
    assert result["mountless_mode"] is True
    assert result["busy"] is False
    assert result["busy_reason"] is None
