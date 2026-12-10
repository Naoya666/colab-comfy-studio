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


def _leader(root, script_name="reverse_worker.py"):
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
            os.fsencode(root / script_name), os.fsencode(root),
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


def _remove_caption_inputs(root):
    import shutil

    (root / "drive_token.secret").unlink(missing_ok=True)
    tmp_dir = root / "tmp_images"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _caption_inputs_cleaned(root):
    if (root / "drive_token.secret").exists():
        return False
    tmp_dir = root / "tmp_images"
    if tmp_dir.exists():
        try:
            if any(tmp_dir.iterdir()):
                return False
        except OSError:
            return False
    return True


def _write_private_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as stream:
        stream.write(data)
    os.replace(tmp, path)


def caption_launch(root, files, payload, secrets):
    with _lock(root):
        marker = root / "marker.json"
        if (root / ".caption-cancelled").exists() or marker.exists():
            return {"execution_id": root.name, "existing": True}
        _remove_caption_inputs(root)
        _private_write(marker, json.dumps({"execution_id": root.name, "state": "reserved", "kind": "dataset_caption"}).encode())
        try:
            for name, content in files.items():
                (root / name).write_bytes(content)
            _private_write(root / "payload.json", json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            with (root / "worker.log").open("ab") as log:
                worker = subprocess.Popen(
                    [sys.executable, str(root / "caption_batch_worker.py"), str(root)], cwd=root,
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            stat = _process_stat(Path(f"/proc/{worker.pid}/stat"))
            temporary = marker.with_suffix(".tmp")
            temporary.write_text(json.dumps({
                "execution_id": root.name, "state": "launched", "kind": "dataset_caption",
                "pid": worker.pid, "start_id": stat[2] if stat else None,
            }))
            temporary.replace(marker)
            with worker.stdin:
                worker.stdin.write(json.dumps(secrets or {}, ensure_ascii=False).encode("utf-8"))
        except BaseException:
            _remove_caption_inputs(root)
            raise
        return {"execution_id": root.name, "started": True}


def caption_probe(root, *, after_seq=0, acked_seq=None, finish=False, refreshed_drive_token=None):
    status_path = root / "status.json"
    pos = root / "marker.json"
    if not pos.exists():
        return {"execution_id": root.name, "state": "running", "marker": False, "pending_results": [], "has_more_results": False}
    with _lock(root):
        ack_path = root / "ack.json"
        prev_ack = 0
        if ack_path.is_file():
            try:
                prev_ack = max(0, int(json.loads(ack_path.read_text(encoding="utf-8")).get("acked_seq") or 0))
            except (OSError, ValueError, TypeError):
                prev_ack = 0
        if acked_seq is not None:
            new_ack = max(prev_ack, int(acked_seq))
            _write_private_atomic(ack_path, json.dumps({"acked_seq": new_ack}).encode("utf-8"))
            # Only prune seq <= acked_seq AFTER control plane explicitly acknowledges them
            pending_path = root / "pending_results.jsonl"
            if new_ack > 0 and pending_path.is_file():
                kept = []
                for raw_line in pending_path.read_text(encoding="utf-8").splitlines():
                    if not raw_line.strip():
                        continue
                    try:
                        obj = json.loads(raw_line)
                        if int(obj.get("seq") or 0) > new_ack:
                            kept.append(raw_line)
                    except (ValueError, TypeError):
                        continue
                tmp_p = pending_path.with_name("pending_results.jsonl.tmp")
                tmp_p.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
                os.replace(tmp_p, pending_path)
        if isinstance(refreshed_drive_token, str) and refreshed_drive_token.strip():
            _write_private_atomic(root / "drive_token.secret", refreshed_drive_token.strip().encode("utf-8"))
        if finish:
            (root / "finish.flag").touch()

        batch = []
        has_more = False
        batch_bytes = 0
        pending_path = root / "pending_results.jsonl"
        if pending_path.is_file():
            for raw_line in pending_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                try:
                    obj = json.loads(raw_line)
                    seq = int(obj.get("seq") or 0)
                except (ValueError, TypeError):
                    continue
                if seq <= int(after_seq or 0):
                    continue
                line_bytes = len(raw_line.encode("utf-8"))
                if batch and (len(batch) >= 40 or batch_bytes + line_bytes > 160000):
                    has_more = True
                    break
                batch.append(obj)
                batch_bytes += line_bytes

        active = _alive(_leader(root, "caption_batch_worker.py"))
        if not active:
            _remove_caption_inputs(root)
        input_cleaned = _caption_inputs_cleaned(root)
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {"state": "running"}
        if not active:
            if status.get("state") not in {"completed", "failed", "cancelled", "draining"}:
                status = {
                    **status,
                    "state": "failed",
                    "error_code": "caption_worker_exited",
                    "error_message": "批量打标进程提前退出",
                }
        return {
            **status,
            "execution_id": root.name,
            "marker": True,
            "process_exited": not active,
            "input_cleaned": input_cleaned,
            "pending_results": batch,
            "has_more_results": has_more,
        }


def caption_cancel(root):
    with _lock(root):
        (root / ".caption-cancelled").touch()
        (root / "finish.flag").touch()
        leader = _leader(root, "caption_batch_worker.py")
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
        _remove_caption_inputs(root)
        return {
            "execution_id": root.name,
            "process_exited": not _alive(leader),
            "input_cleaned": _caption_inputs_cleaned(root),
        }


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
            running = _alive(_leader(root, "reverse_worker.py")) or _alive(_leader(root, "caption_batch_worker.py"))
            if not running:
                _remove_input(root)
                _remove_caption_inputs(root)
            elif require_idle:
                raise RuntimeError("reverse worker process is still running")
