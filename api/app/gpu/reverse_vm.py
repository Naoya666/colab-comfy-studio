"""Trusted per-execution process group management on a Colab VM."""
from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def _process_stat(path):
    try:
        cols = path.read_text().rsplit(")", 1)[1].split()
        return cols[0], int(cols[2]), cols[19]
    except (OSError, ValueError, IndexError):
        return None


def _leader(root):
    marker = root / "marker.json"
    if not marker.exists():
        return None
    data = json.loads(marker.read_text())
    pid = data.get("pid")
    if isinstance(pid, int) and pid > 1:
        stat = _process_stat(Path(f"/proc/{pid}/stat"))
        if stat is None or stat[2] == data.get("start_id"):
            return pid
        if stat[0] == "Z" and stat[1] == pid:
            return pid
        return None
    # A kernel can die between Popen and persisting its PID. The execution root
    # is unique and private, so recover only a session leader with that exact argv.
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if len(args) >= 3 and args[1:3] == [
            os.fsencode(root / "reverse_worker.py"), os.fsencode(root),
        ]:
            pid = int(path.parent.name)
            stat = _process_stat(path.parent / "stat")
            if stat and stat[1] == pid:
                return pid
    return None


def _alive(pgid):
    if pgid is None:
        return False
    for path in Path("/proc").glob("[0-9]*/stat"):
        stat = _process_stat(path)
        if stat and stat[0] != "Z" and stat[1] == pgid:
            return True
    return False


def _remove_input(root):
    (root / "input.bin").unlink(missing_ok=True)
    (Path("/dev/shm") / f"rev_{root.name}.jpg").unlink(missing_ok=True)


def _private_write(path, data):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(data)


def _lock(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (root / ".reverse.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    return lock


def reverse_launch(root, files, payload, image, cache):
    with _lock(root):
        marker = root / "marker.json"
        if (root / ".reverse-cancelled").exists() or marker.exists():
            return {"execution_id": root.name, "existing": True}
        _remove_input(root)
        # A marker precedes the first input write, so recovery can always
        # recognize an interrupted launch, even before the subprocess exists.
        _private_write(marker, json.dumps({"execution_id": root.name, "state": "reserved"}).encode())
        try:
            for name, content in files.items():
                (root / name).write_bytes(content)
            _private_write(root / "payload.json", json.dumps(payload).encode())
            _private_write(root / "input.bin", image)
            with (root / "worker.log").open("ab") as log:
                worker = subprocess.Popen(
                    [sys.executable, str(root / "reverse_worker.py"), str(root)], cwd=root,
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            stat = _process_stat(Path(f"/proc/{worker.pid}/stat"))
            temporary = marker.with_suffix(".tmp")
            temporary.write_text(json.dumps({"execution_id": root.name, "state": "launched",
                                             "pid": worker.pid, "start_id": stat[2] if stat else None}))
            temporary.replace(marker)
            with worker.stdin:
                worker.stdin.write(json.dumps(cache).encode())
        except BaseException:
            _remove_input(root)
            raise
        return {"execution_id": root.name, "started": True}


def reverse_probe(root):
    status_path = root / "status.json"
    pos = root / "marker.json"
    if not pos.exists():
        return {"execution_id": root.name, "state": "running", "marker": False}
    with _lock(root):
        active = _alive(_leader(root))
        status = json.loads(status_path.read_text()) if status_path.is_file() else {"state": "running"}
        if not active:
            _remove_input(root)
            if status.get("state") not in {"completed", "failed"}:
                status = {"state": "failed", "error_code": "reverse_worker_exited",
                          "error_message": "反推进程提前退出"}
        elif status.get("state") in {"completed", "failed"}:
            status = {"state": "running", "stage": status.get("stage"), "timings": status.get("timings")}
        return {**status, "execution_id": root.name, "marker": True, "process_exited": not active}


def reverse_cancel(root):
    with _lock(root):
        (root / ".reverse-cancelled").touch()
        _remove_input(root)
        leader = _leader(root)
        for sig, seconds in ((signal.SIGTERM, 5), (signal.SIGKILL, 2)):
            if not _alive(leader):
                break
            try:
                os.killpg(leader, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + seconds
            while _alive(leader) and time.monotonic() < deadline:
                time.sleep(0.1)
        _remove_input(root)
        return {"execution_id": root.name, "process_exited": not _alive(leader), "input_cleaned": True}


def sweep_reverse_inputs(studio, *, require_idle=False):
    for lock in studio.glob("*/.reverse.lock"):
        root = lock.parent
        with lock.open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if require_idle:
                    raise RuntimeError("reverse worker launch or cleanup is in progress")
                continue
            if not _alive(_leader(root)):
                _remove_input(root)
            elif require_idle:
                raise RuntimeError("reverse worker process is still running")
