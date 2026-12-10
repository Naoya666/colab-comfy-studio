"""Remote VM lifecycle helpers and Jupyter bootstrap builders for `train_worker.py`."""

from __future__ import annotations

import base64
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    from .reverse_vm import _lock, _private_write, _process_stat, _write_private_atomic
except ImportError:  # Executed standalone on remote Colab VM via `sys.path.insert(0, str(root))`
    from reverse_vm import _lock, _private_write, _process_stat, _write_private_atomic


def _process_alive(pid: int, start_id: Any = None) -> bool:
    if not isinstance(pid, int) or pid <= 1:
        return False
    stat = _process_stat(Path(f"/proc/{pid}/stat"))
    if stat is None or stat[0] == "Z":
        return False
    if start_id is not None and stat[2] != start_id:
        return False
    return True

TRAIN_WORK_ROOT = Path("/content/ai-studio/train-executions")
TRUSTED_TRAIN_FILES = ("train_worker.py",)


def _kill_pid_group(pid: int, *, start_id: Any = None, grace_seconds: float = 4.0) -> bool:
    if not isinstance(pid, int) or pid <= 1:
        return True
    if not _process_alive(pid, start_id):
        return True
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if not _process_alive(pid, start_id):
            return True
        time.sleep(0.15)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return not _process_alive(pid, start_id)


def _terminate_marker_process(root: Path) -> bool:
    child_pid_file = root / "active_child.pid"
    if child_pid_file.is_file():
        try:
            child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            _kill_pid_group(child_pid, grace_seconds=3.0)
        except (OSError, ValueError):
            pass
        try:
            child_pid_file.unlink(missing_ok=True)
        except OSError:
            pass
    marker = root / "marker.json"
    if not marker.is_file():
        return True
    try:
        meta = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return _kill_pid_group(meta.get("pid"), start_id=meta.get("start_id"), grace_seconds=4.0)


def _terminate_prior_executions(root: Path) -> None:
    """Terminate any lingering prior worker/WebUI process groups on the same VM during hot-reuse."""
    parent = root.parent
    if not parent.is_dir():
        return
    for other in sorted(parent.iterdir()):
        if other == root or not other.is_dir():
            continue
        if (other / "marker.json").is_file() or (other / "active_child.pid").is_file():
            _terminate_marker_process(other)


def train_launch(root: Path, files: dict[str, bytes], payload: dict[str, Any], secrets: dict[str, Any]) -> dict[str, Any]:
    with _lock(root):
        marker = root / "marker.json"
        if (root / ".train-cancelled").exists() or marker.exists():
            return {"execution_id": root.name, "existing": True}
        _terminate_prior_executions(root)
        _private_write(
            marker,
            json.dumps({"execution_id": root.name, "state": "reserved", "kind": payload.get("mode") or "headless"}).encode(),
        )
        for name, content in files.items():
            (root / name).write_bytes(content)
        _private_write(root / "payload.json", json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        with (root / "worker.log").open("ab") as log_f:
            worker = subprocess.Popen(
                [sys.executable, str(root / "train_worker.py"), str(root)],
                cwd=root,
                stdin=subprocess.PIPE,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        stat = _process_stat(Path(f"/proc/{worker.pid}/stat"))
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({
                "execution_id": root.name,
                "state": "launched",
                "kind": payload.get("mode") or "headless",
                "pid": worker.pid,
                "start_id": stat[2] if stat else None,
            }),
            encoding="utf-8",
        )
        os.replace(tmp, marker)
        if worker.stdin is not None:
            with worker.stdin:
                worker.stdin.write(json.dumps(secrets or {}, ensure_ascii=False).encode("utf-8"))
        return {"execution_id": root.name, "started": True}


def train_probe(
    root: Path,
    *,
    control: dict[str, Any] | None = None,
    upload_grants: dict[str, Any] | None = None,
    synced_file_keys: list[str] | None = None,
    verified_latest_state_epoch: int | None = None,
    refreshed_drive_token: str | None = None,
) -> dict[str, Any]:
    marker = root / "marker.json"
    if not marker.is_file():
        return {"execution_id": root.name, "state": "running", "marker": False}
    with _lock(root):
        ctrl_doc = dict(control or {})
        ctrl_doc["polled_at"] = time.time()
        _write_private_atomic(root / "control.json", json.dumps(ctrl_doc, ensure_ascii=False).encode("utf-8"))
        if isinstance(upload_grants, dict) and upload_grants:
            existing: dict[str, Any] = {}
            gp = root / "upload_grants.json"
            if gp.is_file():
                try:
                    loaded = json.loads(gp.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing = loaded
                except (OSError, ValueError):
                    pass
            existing.update(upload_grants)
            _write_private_atomic(gp, json.dumps(existing, ensure_ascii=False).encode("utf-8"))
        if synced_file_keys or verified_latest_state_epoch is not None:
            ack_doc = {
                "synced_file_keys": list(synced_file_keys or []),
                "verified_latest_state_epoch": verified_latest_state_epoch,
                "acked_at": time.time(),
            }
            _write_private_atomic(root / "sync_acks.json", json.dumps(ack_doc, ensure_ascii=False).encode("utf-8"))
        if isinstance(refreshed_drive_token, str) and refreshed_drive_token.strip():
            _write_private_atomic(root / "drive_token.secret", refreshed_drive_token.strip().encode("utf-8"))

        status_path = root / "status.json"
        status: dict[str, Any] = {"execution_id": root.name, "state": "running"}
        if status_path.is_file():
            try:
                loaded = json.loads(status_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    status = loaded
            except (OSError, ValueError):
                pass
        meta = {}
        try:
            meta = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        pid = meta.get("pid")
        alive = isinstance(pid, int) and _process_alive(pid, meta.get("start_id"))
        status["process_alive"] = alive
        status.setdefault("execution_id", root.name)
        if not alive and status.get("state") in {"running", "ready", "training"}:
            status["state"] = "failed"
            status.setdefault("error_code", "train_worker_exited")
            status.setdefault("error_message", "远端训练守护进程意外退出")
            wlog = root / "worker.log"
            if wlog.is_file():
                try:
                    tail = wlog.read_text(encoding="utf-8", errors="ignore").splitlines()[-30:]
                    if tail and not status.get("tail_log"):
                        status["tail_log"] = tail
                except OSError:
                    pass
        return status


def train_cancel(root: Path) -> dict[str, Any]:
    with _lock(root):
        (root / ".train-cancelled").write_text("cancelled\n", encoding="utf-8")
        exited = _terminate_marker_process(root)
        (root / "drive_token.secret").unlink(missing_ok=True)
        return {"execution_id": root.name, "process_exited": exited}


def _trusted_train_sources() -> dict[str, str]:
    base = Path(__file__).resolve().parent
    out: dict[str, str] = {}
    for name in (*TRUSTED_TRAIN_FILES, "train_vm.py", "reverse_vm.py"):
        out[name] = base64.b64encode((base / name).read_bytes()).decode("ascii")
    return out


def build_train_launch_code(execution_id: str, payload: dict[str, Any], *, secrets: dict[str, Any] | None = None) -> str:
    sources = _trusted_train_sources()
    blob = base64.b64encode(json.dumps(payload, ensure_ascii=False).encode("utf-8")).decode("ascii")
    sec_blob = base64.b64encode(json.dumps(secrets or {}, ensure_ascii=False).encode("utf-8")).decode("ascii")
    return (
        "import base64, json, sys\n"
        "from pathlib import Path\n"
        f"root = Path({str(TRAIN_WORK_ROOT / execution_id)!r})\n"
        "root.mkdir(mode=0o700, parents=True, exist_ok=True)\n"
        f"sources = {json.dumps(sources)}\n"
        "files = {name: base64.b64decode(raw) for name, raw in sources.items()}\n"
        "for name, data in files.items():\n"
        "    (root / name).write_bytes(data)\n"
        "sys.path.insert(0, str(root))\n"
        "import train_vm\n"
        f"payload = json.loads(base64.b64decode({blob!r}).decode('utf-8'))\n"
        f"secrets = json.loads(base64.b64decode({sec_blob!r}).decode('utf-8'))\n"
        "print(json.dumps(train_vm.train_launch(root, files, payload, secrets), ensure_ascii=False))\n"
    )


def build_train_probe_code(
    execution_id: str,
    *,
    control: dict[str, Any] | None = None,
    upload_grants: dict[str, Any] | None = None,
    synced_file_keys: list[str] | None = None,
    verified_latest_state_epoch: int | None = None,
    refreshed_drive_token: str | None = None,
) -> str:
    args_blob = base64.b64encode(
        json.dumps(
            {
                "control": control,
                "upload_grants": upload_grants,
                "synced_file_keys": synced_file_keys,
                "verified_latest_state_epoch": verified_latest_state_epoch,
                "refreshed_drive_token": refreshed_drive_token,
            },
            ensure_ascii=False,
        ).encode("utf-8")
    ).decode("ascii")
    return (
        "import base64, json, sys\n"
        "from pathlib import Path\n"
        f"root = Path({str(TRAIN_WORK_ROOT / execution_id)!r})\n"
        "sys.path.insert(0, str(root))\n"
        "import train_vm\n"
        f"args = json.loads(base64.b64decode({args_blob!r}).decode('utf-8'))\n"
        "print(json.dumps(train_vm.train_probe(root, **args), ensure_ascii=False))\n"
    )


def build_train_cancel_code(execution_id: str) -> str:
    return (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"root = Path({str(TRAIN_WORK_ROOT / execution_id)!r})\n"
        "sys.path.insert(0, str(root))\n"
        "import train_vm\n"
        "print(json.dumps(train_vm.train_cancel(root), ensure_ascii=False))\n"
    )
