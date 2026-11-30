"""Standalone Colab CPU worker for model library downloads, verification, and Drive uploads.

Shipped as a trusted module alongside ``model_sources.py`` and ``model_dependencies.py``.
Never receives Drive refresh tokens; uploads only to a host-created resumable session URL,
and always deletes temporary weight files and payload files after completion, cancellation, or error.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import quote, urlsplit

try:
    from .model_sources import ModelError, SourceHTTP, validate_weight_file
except ImportError:
    from model_sources import ModelError, SourceHTTP, validate_weight_file

ROOT_DIR = Path("/content/ai-studio/model-transfer")
BUFFER = 1024 * 1024
UPLOAD_CHUNK = 64 * 1024 * 1024
DISK_RESERVE_BYTES = 512 * 1024 * 1024
ALLOWED_UPLOAD_HOSTS = {"www.googleapis.com", "content.googleapis.com"}
RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
FILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,200}$")


class CancelledError(RuntimeError):
    """Raised when the host requests cancellation via cancel.flag."""


def _uuid4(value: str) -> str:
    parsed = uuid.UUID(str(value))
    if parsed.version != 4:
        raise ValueError("execution_id must be UUID4")
    return str(parsed)


def _atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def _controlled_upload_url(url: str) -> bool:
    parsed = urlsplit(str(url or ""))
    return (
        parsed.scheme == "https"
        and parsed.hostname in ALLOWED_UPLOAD_HOSTS
        and parsed.port is None
        and not parsed.username
        and not parsed.password
        and parsed.path.startswith("/upload/drive/v3/files")
    )


def _is_cancelled(work_dir: Path) -> bool:
    return (work_dir / "cancel.flag").exists()


def _check_disk_space(work_dir: Path, required_bytes: int, max_file_bytes: int) -> None:
    if required_bytes > max_file_bytes:
        raise ModelError("模型文件超过管理员设置的单文件大小限制")
    free = shutil.disk_usage(work_dir).free
    if free < required_bytes + DISK_RESERVE_BYTES:
        free_gb = free / (1024**3)
        need_gb = (required_bytes + DISK_RESERVE_BYTES) / (1024**3)
        raise ModelError(f"Colab CPU 实例临时磁盘空间不足（剩余 {free_gb:.1f} GiB，需要约 {need_gb:.1f} GiB）")


class _StatusWriter:
    def __init__(self, work_dir: Path, execution_id: str):
        self.work_dir = work_dir
        self.execution_id = execution_id
        self.status_path = work_dir / "status.json"
        self.phase: str | None = None
        self.phase_started = time.monotonic()
        self.phase_offset = 0
        self.last_emit = 0.0

    def emit(
        self,
        state: str,
        *,
        phase: str | None = None,
        written: int = 0,
        total: int | None = None,
        force: bool = False,
        extra: dict | None = None,
    ) -> None:
        now = time.monotonic()
        if phase is not None and phase != self.phase:
            self.phase = phase
            self.phase_started = now
            self.phase_offset = written
            force = True
        if not force and now - self.last_emit < 1.0:
            return
        speed = round(max(0, written - self.phase_offset) / max(now - self.phase_started, 0.01)) if phase else None
        doc: dict = {
            "execution_id": self.execution_id,
            "state": state,
            "phase": self.phase,
            "bytes": written,
            "total": total,
            "speed": speed,
            "updated_at": time.time(),
        }
        if extra:
            doc.update(extra)
        _atomic_json(self.status_path, doc)
        self.last_emit = now


def _run_download_and_verify(work_dir: Path, payload: dict, writer: _StatusWriter) -> None:
    download_url = str(payload.get("download_url") or "")
    filename = str(payload.get("filename") or "")
    model_type = payload.get("model_type")
    expected_sha = str(payload.get("expected_sha256") or "").lower() or None
    expected_size = payload.get("expected_size")
    max_file_bytes = int(payload.get("max_file_bytes") or (150 * 1024**3))
    tokens = payload.get("tokens") if isinstance(payload.get("tokens"), dict) else {}

    if expected_size is not None:
        _check_disk_space(work_dir, int(expected_size), max_file_bytes)

    weight_path = work_dir / "weight.partial"
    writer.emit("running", phase="downloading", written=0, total=expected_size, force=True)

    http = SourceHTTP(tokens)
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    written = 0
    total = expected_size
    try:
        with http.stream(download_url) as response:
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise ModelError("下载来源返回了压缩传输，无法验证文件字节范围")
            length_hdr = response.headers.get("content-length")
            if length_hdr and length_hdr.isdecimal():
                declared = int(length_hdr)
                if expected_size is not None and declared != int(expected_size):
                    raise ModelError("来源声明的文件大小与预期不匹配")
                total = declared
            if total is not None:
                _check_disk_space(work_dir, int(total), max_file_bytes)
            else:
                _check_disk_space(work_dir, BUFFER, max_file_bytes)
            writer.emit("running", phase="downloading", written=0, total=total, force=True)

            with weight_path.open("wb", buffering=0) as out:
                last_space_check = 0
                for block in response.iter_bytes(BUFFER):
                    if _is_cancelled(work_dir):
                        raise CancelledError("模型准备已取消，可重试")
                    written += len(block)
                    if written > max_file_bytes or (total is not None and written > int(total)):
                        raise ModelError("下载文件大小超过预期或限制")
                    out.write(block)
                    sha.update(block)
                    md5.update(block)
                    if written - last_space_check >= 256 * BUFFER:
                        _check_disk_space(work_dir, 0, max_file_bytes)
                        last_space_check = written
                    writer.emit("running", phase="downloading", written=written, total=total)
                out.flush()
    finally:
        http.close()

    if not written or (total is not None and written != int(total)):
        raise ModelError("下载中断或文件不完整，请重试")

    writer.emit("running", phase="verifying", written=written, total=written, force=True)
    sha_hex = sha.hexdigest()
    md5_hex = md5.hexdigest()
    if (expected_sha and sha_hex != expected_sha) or (expected_size is not None and written != int(expected_size)):
        raise ModelError("模型 SHA-256 或文件大小不匹配，未提交 ready；请核对来源和预期值")

    validate_weight_file(weight_path, filename, written, model_type=model_type)
    writer.emit(
        "downloaded",
        phase="verifying",
        written=written,
        total=written,
        force=True,
        extra={"sha256": sha_hex, "md5": md5_hex, "size": written},
    )


def _drive_resume_offset(upload_url: str, size: int) -> tuple[int, dict | None]:
    req = urllib.request.Request(
        upload_url,
        data=b"",
        method="PUT",
        headers={
            "Content-Type": "application/octet-stream",
            "Content-Length": "0",
            "Content-Range": f"bytes */{size}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read(1024 * 1024)
            return size, json.loads(raw.decode("utf-8")) if raw else None
    except urllib.error.HTTPError as exc:
        if exc.code == 308:
            rng = exc.headers.get("Range") or exc.headers.get("range") or ""
            match = re.fullmatch(r"bytes=0-(\d+)", rng.strip())
            if not match:
                return 0, None
            return int(match.group(1)) + 1, None
        if exc.code in {404, 410}:
            raise ModelError("Drive 模型上传会话已过期，请重试") from None
        raise ModelError(f"Drive 上传断点查询失败（HTTP {exc.code}）") from None


def _run_upload(work_dir: Path, payload: dict, writer: _StatusWriter) -> None:
    source_execution_id = _uuid4(str(payload.get("source_execution_id") or ""))
    upload_url = str(payload.get("upload_url") or "")
    size = int(payload.get("size") or 0)
    if not _controlled_upload_url(upload_url):
        raise ModelError("Drive 模型上传会话地址无效")
    source_dir = (ROOT_DIR / source_execution_id).resolve()
    if ROOT_DIR.resolve() not in source_dir.parents:
        raise ModelError("暂存目录路径无效")
    weight_path = source_dir / "weight.partial"
    if not weight_path.is_file() or weight_path.stat().st_size != size or size <= 0:
        raise ModelError("Colab CPU 暂存模型文件缺失或大小变化，请重试")

    writer.emit("running", phase="uploading", written=0, total=size, force=True)
    offset = 0
    result: dict | None = None
    stalled = 0
    try:
        with weight_path.open("rb", buffering=0) as stream:
            while offset < size:
                if _is_cancelled(work_dir):
                    raise CancelledError("模型准备已取消，可重试")
                stream.seek(offset)
                previous = offset
                length = min(UPLOAD_CHUNK, size - offset)
                chunk = stream.read(length)
                if len(chunk) != length:
                    raise ModelError("模型暂存文件在上传时发生变化")
                end = offset + length - 1
                req = urllib.request.Request(
                    upload_url,
                    data=chunk,
                    method="PUT",
                    headers={
                        "Content-Type": "application/octet-stream",
                        "Content-Length": str(length),
                        "Content-Range": f"bytes {offset}-{end}/{size}",
                    },
                )
                status_code = 0
                raw_body = b""
                resp_headers = {}
                try:
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        status_code = resp.status
                        raw_body = resp.read(1024 * 1024)
                        resp_headers = dict(resp.headers.items())
                except urllib.error.HTTPError as exc:
                    status_code = exc.code
                    resp_headers = dict(exc.headers.items()) if exc.headers else {}
                    try:
                        raw_body = exc.read(65536)
                    except OSError:
                        raw_body = b""
                except (urllib.error.URLError, OSError, TimeoutError):
                    status_code = 0

                if status_code in {200, 201}:
                    result = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                    offset = size
                    break
                if status_code == 308:
                    rng = resp_headers.get("Range") or resp_headers.get("range") or ""
                    match = re.fullmatch(r"bytes=0-(\d+)", rng.strip())
                    offset = int(match.group(1)) + 1 if match else end + 1
                    if not previous <= offset <= end + 1:
                        raise ModelError("Drive 返回的模型上传偏移无效")
                elif status_code in {404, 410}:
                    raise ModelError("Drive 模型上传会话已过期，请重试")
                elif status_code == 0 or status_code in RETRYABLE_HTTP:
                    time.sleep(2)
                    offset, result = _drive_resume_offset(upload_url, size)
                    if result is not None:
                        offset = size
                        break
                else:
                    raise ModelError(f"Drive 分块上传失败（HTTP {status_code}）")

                stalled = stalled + 1 if offset <= previous else 0
                if stalled >= 3:
                    raise ModelError("Drive 模型上传未继续推进，请重试")
                writer.emit("running", phase="uploading", written=offset, total=size)

        if result is None:
            _, result = _drive_resume_offset(upload_url, size)
        if not isinstance(result, dict) or not result.get("id"):
            raise ModelError("Drive 尚未确认模型已完整上传，请重试")
        writer.emit(
            "completed",
            phase="uploading",
            written=size,
            total=size,
            force=True,
            extra={"upload_result": result},
        )
    finally:
        # Always reclaim Colab CPU VM local disk immediately after upload or failure.
        shutil.rmtree(source_dir, ignore_errors=True)


def _run_verify_drive(work_dir: Path, payload: dict, writer: _StatusWriter) -> None:
    file_id = str(payload.get("drive_file_id") or "")
    access_token = str(payload.get("access_token") or "")
    filename = str(payload.get("filename") or "")
    model_type = payload.get("model_type")
    expected_size = int(payload.get("expected_size") or 0)
    expected_sha = str(payload.get("expected_sha256") or "").lower() or None
    expected_md5 = str(payload.get("expected_md5") or "").lower() or None
    max_file_bytes = int(payload.get("max_file_bytes") or (150 * 1024**3))

    if not FILE_ID_RE.fullmatch(file_id) or not access_token or expected_size <= 0:
        raise ModelError("Drive 校验任务参数无效")
    _check_disk_space(work_dir, expected_size, max_file_bytes)

    weight_path = work_dir / "weight.partial"
    writer.emit("running", phase="verifying", written=0, total=expected_size, force=True)

    url = f"https://www.googleapis.com/drive/v3/files/{quote(file_id, safe='')}?alt=media"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {access_token}"})
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    written = 0
    try:
        try:
            with urllib.request.urlopen(req, timeout=300) as resp, weight_path.open("wb", buffering=0) as out:
                for block in iter(lambda: resp.read(BUFFER), b""):
                    if _is_cancelled(work_dir):
                        raise CancelledError("模型准备已取消，可重试")
                    written += len(block)
                    if written > expected_size:
                        raise ModelError("Drive 文件大小变化，请重试")
                    out.write(block)
                    sha.update(block)
                    md5.update(block)
                    writer.emit("running", phase="verifying", written=written, total=expected_size)
                out.flush()
        except urllib.error.HTTPError as exc:
            raise ModelError(f"Drive 文件读取失败（HTTP {exc.code}）") from None
        except (urllib.error.URLError, OSError, TimeoutError):
            raise ModelError("Drive 文件读取中断，请重试") from None

        if written != expected_size:
            raise ModelError("Drive 文件读取不完整，请重试")
        sha_hex = sha.hexdigest()
        md5_hex = md5.hexdigest()
        if expected_sha and sha_hex != expected_sha:
            raise ModelError("模型 SHA-256 或文件大小不匹配，未提交 ready；请核对来源和预期值")
        if expected_md5 and md5_hex != expected_md5:
            raise ModelError("Drive 文件传输校验失败，请重试")
        validate_weight_file(weight_path, filename, written, model_type=model_type)
        writer.emit(
            "completed",
            phase="verifying",
            written=written,
            total=written,
            force=True,
            extra={"sha256": sha_hex, "md5": md5_hex, "size": written},
        )
    finally:
        weight_path.unlink(missing_ok=True)


def run(payload_path: Path) -> int:
    work_dir = payload_path.parent.resolve()
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    execution_id = _uuid4(str(payload.get("execution_id") or work_dir.name))
    action = str(payload.get("action") or "")
    writer = _StatusWriter(work_dir, execution_id)
    keep_weight = False
    try:
        if action == "download_and_verify":
            _run_download_and_verify(work_dir, payload, writer)
            keep_weight = True
        elif action == "upload":
            _run_upload(work_dir, payload, writer)
        elif action == "verify_drive":
            _run_verify_drive(work_dir, payload, writer)
        else:
            raise ModelError(f"未知的云端传输操作：{action}")
        return 0
    except CancelledError as exc:
        writer.emit("cancelled", force=True, extra={"error_message": str(exc)})
        return 0
    except ModelError as exc:
        writer.emit("failed", force=True, extra={"error_message": str(exc)})
        return 1
    except Exception as exc:  # noqa: BLE001 - never leak upstream credentials/URLs
        writer.emit("failed", force=True, extra={"error_message": f"Colab CPU 传输失败（{type(exc).__name__}）"})
        return 1
    finally:
        # Always remove payload.json (may contain short-lived tokens or signed upload URL).
        payload_path.unlink(missing_ok=True)
        if not keep_weight:
            (work_dir / "weight.partial").unlink(missing_ok=True)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        return 2
    return run(Path(argv[1]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
