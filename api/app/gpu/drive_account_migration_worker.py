"""Standalone Colab CPU worker for cross-account Google Drive migration relay (Phase 3).

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§3.3, §6.2, §6.3, T05, T10, T11).

Security & resource invariants:
- Zero FastAPI / SQLAlchemy / httpx dependencies; shipped alongside ``drive_crypto.py``.
- Receives all sensitive material (Source A short-lived access token, Target B single-file resumable
  upload URI, and minimal per-file master keys) strictly via an anonymous pipe FD (``--secrets-fd``)
  populated from a single-use Jupyter WSS ``stdin`` challenge (``password=True``).
- NEVER receives any Refresh Token or Target B Access Token; rejects unexpected keys or tokens.
- NEVER writes tokens, upload URIs, or master keys to ``payload.json``, ``status.json``, ``marker.json``,
  ``os.environ``, command-line arguments, or exception messages.
- Enforces 0700 work directories, 0600 temporary files, ``O_NOFOLLOW`` symlink rejection, bounded
  streaming chunks, immediate deletion of intermediate snapshots (``source.snap``, ``plain.snap``),
  and automatic cleanup of staged bytes on completion, error, or cancellation.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import posixpath
import re
import select
import shutil
import stat
import sys
import tarfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

try:
    from . import drive_crypto
except ImportError:
    import drive_crypto  # type: ignore[no-redef]

MIGRATION_RELAY_PROTOCOL_VERSION = 1
MIGRATION_RELAY_SECRET_FORMAT = "CGS-MIGRATION-RELAY-SECRETS-V1"
MIGRATION_RELAY_TOKEN_REFRESH_FORMAT = "CGS-MIGRATION-RELAY-TOKEN-V1"

ROOT_DIR = Path("/content/ai-studio/account-migration")
STREAM_BUFFER_BYTES = 64 * 1024
RESUMABLE_CHUNK_GRANULARITY = 256 * 1024
DEFAULT_UPLOAD_CHUNK_BYTES = 16 * RESUMABLE_CHUNK_GRANULARITY  # 4 MiB (multiple of 256 KiB)
DISK_RESERVE_BYTES = 256 * 1024 * 1024
TOKEN_REFRESH_WAIT_SECONDS = 45.0
ALLOWED_UPLOAD_HOSTS = frozenset({"www.googleapis.com", "content.googleapis.com"})
RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
FILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,200}$")
SAFE_TOKEN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class RelayCancelledError(RuntimeError):
    """Raised when the host requests worker cancellation via cancel.flag."""


class RelayWorkerError(RuntimeError):
    """Sanitized worker error carrying a stable machine-readable error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _uuid4(value: str) -> str:
    parsed = uuid.UUID(str(value))
    if parsed.version != 4:
        raise ValueError("execution_id must be UUID4")
    return str(parsed)


def _reject_symlink(path: Path, label: str) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RelayWorkerError("STAGING_IO_ERROR", f"无法检查暂存路径 {label}：{exc.strerror or 'io_error'}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise RelayWorkerError("STAGING_SYMLINK_REJECTED", f"拒绝符号链接路径：{label}")


def _ensure_private_dir(path: Path, label: str) -> Path:
    _reject_symlink(path, label)
    if not path.exists():
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    _reject_symlink(path, label)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode):
        raise RelayWorkerError("STAGING_SECURITY_ERROR", f"暂存路径并非目录：{label}")
    if os.name != "nt":
        os.chmod(path, 0o700)
    return path


def _open_private_write(path: Path, label: str):
    _reject_symlink(path, label)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    fh = os.fdopen(fd, "wb", buffering=0)
    if os.name != "nt":
        os.fchmod(fh.fileno(), 0o600)
    return fh


def _atomic_status_json(path: Path, data: dict[str, Any]) -> None:
    _reject_symlink(path, "status.json")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    _reject_symlink(tmp, "status.json.tmp")
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with _open_private_write(tmp, "status.json.tmp") as fh:
        fh.write(encoded)
        fh.flush()
    os.replace(tmp, path)


def _is_cancelled(work_dir: Path) -> bool:
    return (work_dir / "cancel.flag").exists()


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


def _check_vm_disk_space(work_dir: Path, required_bytes: int, max_file_bytes: int) -> None:
    if max_file_bytes > 0 and required_bytes > max_file_bytes:
        raise RelayWorkerError("MAX_UPLOAD_SIZE_EXCEEDED", "单文件体积超出允许上限")
    free_bytes = int(shutil.disk_usage(work_dir).free)
    needed = max(0, int(required_bytes)) + DISK_RESERVE_BYTES
    if free_bytes < needed:
        raise RelayWorkerError(
            "INSUFFICIENT_COLAB_DISK",
            f"Colab CPU 实例临时磁盘空间不足（可用 {free_bytes} B，需要 {needed} B）",
        )


def _hash_regular_file(path: Path) -> tuple[int, str, str]:
    _reject_symlink(path, path.name)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise RelayWorkerError("STAGING_SECURITY_ERROR", "暂存对象不是普通文件")
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    total = 0
    with os.fdopen(fd, "rb") as fh:
        while True:
            chunk = fh.read(STREAM_BUFFER_BYTES)
            if not chunk:
                break
            sha.update(chunk)
            md5.update(chunk)
            total += len(chunk)
    return total, sha.hexdigest(), md5.hexdigest()


def _verify_plugin_archive_on_vm(archive_path: Path, expected_sha256: str | None) -> None:
    _sz, actual_sha, _md5 = _hash_regular_file(archive_path)
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        raise RelayWorkerError("CORRUPT_PLUGIN_ARCHIVE", "插件归档 SHA-256 与清单摘要不一致")
    try:
        with tarfile.open(archive_path, mode="r:gz") as tf:
            members = tf.getmembers()
            if not members:
                raise RelayWorkerError("CORRUPT_PLUGIN_ARCHIVE", "插件归档为空，校验未通过")
            for member in members:
                norm = posixpath.normpath(member.name)
                if (
                    not member.name
                    or member.name.startswith("/")
                    or norm == ".."
                    or norm.startswith("../")
                    or "/../" in f"/{member.name}/"
                ):
                    raise RelayWorkerError("CORRUPT_PLUGIN_ARCHIVE", "插件归档包含越界路径")
                if member.ischr() or member.isblk() or member.isfifo() or member.isdev():
                    raise RelayWorkerError("CORRUPT_PLUGIN_ARCHIVE", "插件归档包含非法特殊设备节点")
                if member.issym() or member.islnk():
                    link_target = member.linkname or ""
                    if link_target.startswith("/"):
                        raise RelayWorkerError("CORRUPT_PLUGIN_ARCHIVE", "插件归档包含绝对符号链接")
                    joined = posixpath.normpath(posixpath.join(posixpath.dirname(norm), link_target))
                    if joined == ".." or joined.startswith("../"):
                        raise RelayWorkerError("CORRUPT_PLUGIN_ARCHIVE", "插件归档包含越界符号链接")
                if member.isfile():
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        raise RelayWorkerError("CORRUPT_PLUGIN_ARCHIVE", "插件归档成员无法读取")
                    while fobj.read(STREAM_BUFFER_BYTES):
                        pass
    except RelayWorkerError:
        raise
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise RelayWorkerError("CORRUPT_PLUGIN_ARCHIVE", f"插件归档损坏（{type(exc).__name__}）") from exc


class _StatusWriter:
    def __init__(self, work_dir: Path, execution_id: str) -> None:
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
        extra: dict[str, Any] | None = None,
    ) -> None:
        now = time.monotonic()
        if phase is not None and phase != self.phase:
            self.phase = phase
            self.phase_started = now
            self.phase_offset = written
            force = True
        if not force and now - self.last_emit < 0.5:
            return
        speed = (
            round(max(0, written - self.phase_offset) / max(now - self.phase_started, 0.01))
            if phase
            else None
        )
        doc: dict[str, Any] = {
            "execution_id": self.execution_id,
            "state": state,
            "phase": self.phase,
            "bytes": int(written),
            "total": int(total) if total is not None else None,
            "speed": speed,
            "updated_at": time.time(),
        }
        if extra:
            doc.update(extra)
        _atomic_status_json(self.status_path, doc)
        self.last_emit = now


def _read_secrets_from_pipe_fd(fd: int, payload: dict[str, Any], execution_id: str) -> dict[str, Any]:
    raw = b""
    pipe_fh = None
    try:
        with os.fdopen(fd, "rb", closefd=True) as fh:
            pipe_fh = fh
            raw = fh.read(128 * 1024)
    except OSError as exc:
        raise RelayWorkerError("SECRET_PIPE_READ_FAILED", f"无法读取保密管道：{exc.errno}") from exc

    if pipe_fh is None or not pipe_fh.closed:
        raise RelayWorkerError("SECRET_PIPE_NOT_CLOSED", "保密管道描述符未安全关闭")

    if not raw:
        raise RelayWorkerError("SECRET_BUNDLE_EMPTY", "保密通道未返回有效凭据载荷")

    try:
        bundle = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RelayWorkerError("SECRET_BUNDLE_INVALID", "保密载荷格式无效") from exc

    if not isinstance(bundle, dict):
        raise RelayWorkerError("SECRET_BUNDLE_INVALID", "保密载荷必须为 JSON 对象")
    if bundle.get("format") != MIGRATION_RELAY_SECRET_FORMAT:
        raise RelayWorkerError("SECRET_BUNDLE_FORMAT_MISMATCH", "保密载荷格式版本不匹配")
    if bundle.get("protocol_version") != MIGRATION_RELAY_PROTOCOL_VERSION:
        raise RelayWorkerError("SECRET_PROTOCOL_MISMATCH", "保密通道协议版本不匹配")

    # Enforce strict §3.3 non-delivery invariants on worker side as defense-in-depth
    forbidden = {"refresh_token", "source_refresh_token", "target_refresh_token", "target_access_token"}
    if forbidden.intersection(bundle.keys()):
        raise RelayWorkerError("FORBIDDEN_CREDENTIAL_DELIVERED", "检测到禁止下发的刷新令牌或目标访问令牌")

    for field in ("lease_id", "job_id", "item_id"):
        exp = str(payload.get(field) or "")
        act = str(bundle.get(field) or "")
        if not exp or not hmac.compare_digest(act, exp):
            raise RelayWorkerError("SECRET_BINDING_MISMATCH", f"保密载荷绑定字段 {field} 不匹配")
    if not hmac.compare_digest(str(bundle.get("execution_id") or ""), execution_id):
        raise RelayWorkerError("SECRET_BINDING_MISMATCH", "保密载荷 execution_id 不匹配")
    if int(bundle.get("attempt") or -1) != int(payload.get("attempt") or -2):
        raise RelayWorkerError("SECRET_BINDING_MISMATCH", "保密载荷 attempt 代次不匹配")

    return bundle


def _decode_and_validate_minimal_keys(
    bundle: dict[str, Any],
    *,
    crypto_op: str,
    source_key_id: str | None,
    target_key_id: str | None,
) -> dict[str, bytes]:
    raw_keys = bundle.get("keys")
    if raw_keys is None:
        raw_keys = {}
    if not isinstance(raw_keys, dict):
        raise RelayWorkerError("SECRET_KEYS_INVALID", "密钥字典格式无效")

    if crypto_op in {"plain_copy", "cipher_passthrough"}:
        if raw_keys:
            raise RelayWorkerError("UNEXPECTED_MASTER_KEYS", "明文复制或密文透传模式严禁向云端实例下发任何主密钥")
        return {}

    if crypto_op == "seal_plaintext":
        if not target_key_id or not HEX32_RE.fullmatch(target_key_id):
            raise RelayWorkerError("MISSING_KEY", "加密明文缺少合法的目标活动密钥指纹")
        if set(raw_keys.keys()) != {target_key_id}:
            raise RelayWorkerError("UNEXPECTED_MASTER_KEYS", "加密明文仅允许下发目标活动密钥")
    elif crypto_op == "reencrypt_ciphertext":
        if not source_key_id or not HEX32_RE.fullmatch(source_key_id):
            raise RelayWorkerError("MISSING_KEY", "重加密缺少合法的源读钥指纹")
        if not target_key_id or not HEX32_RE.fullmatch(target_key_id):
            raise RelayWorkerError("MISSING_KEY", "重加密缺少合法的目标活动密钥指纹")
        expected_set = {source_key_id, target_key_id}
        if set(raw_keys.keys()) != expected_set:
            raise RelayWorkerError("UNEXPECTED_MASTER_KEYS", "重加密仅允许下发当前文件所需的源读钥与目标活动密钥")
    else:
        raise RelayWorkerError("UNSUPPORTED_CRYPTO_OP", f"不支持的加密传输操作：{crypto_op}")

    decoded: dict[str, bytes] = {}
    for kid, b64_val in raw_keys.items():
        if not isinstance(kid, str) or not HEX32_RE.fullmatch(kid) or not isinstance(b64_val, str):
            raise RelayWorkerError("SECRET_KEYS_INVALID", "密钥条目格式无效")
        try:
            mk = drive_crypto.decode_key_b64url(b64_val)
        except drive_crypto.DriveCryptoError as exc:
            raise RelayWorkerError("SECRET_KEYS_INVALID", "主密钥编码校验失败") from exc
        actual_kid = drive_crypto.compute_key_id(mk).hex()
        if not hmac.compare_digest(actual_kid, kid):
            raise RelayWorkerError("SECRET_KEYS_INVALID", "主密钥指纹与声明不一致")
        decoded[kid] = mk
    return decoded


def _await_refreshed_source_token(
    work_dir: Path,
    writer: _StatusWriter,
    *,
    lease_id: str,
    execution_id: str,
    written: int,
    total: int | None,
    timeout_seconds: float = TOKEN_REFRESH_WAIT_SECONDS,
) -> str:
    """Wait on a private 0600 FIFO for host-delivered refreshed Source A access token (§3.3, T10)."""
    fifo_path = work_dir / ".token.fifo"
    with contextlib.suppress(OSError):
        fifo_path.unlink(missing_ok=True)
    os.mkfifo(fifo_path, 0o600)
    if os.name != "nt":
        os.chmod(fifo_path, 0o600)

    rd_fd = -1
    try:
        rd_fd = os.open(fifo_path, os.O_RDONLY | os.O_NONBLOCK)
        writer.emit(
            "awaiting_token_refresh",
            phase="downloading",
            written=written,
            total=total,
            force=True,
        )
        deadline = time.monotonic() + max(1.0, float(timeout_seconds))
        chunks: list[bytes] = []
        while time.monotonic() < deadline:
            if _is_cancelled(work_dir):
                raise RelayCancelledError("迁移任务已取消")
            rem = max(0.05, min(0.5, deadline - time.monotonic()))
            ready, _, _ = select.select([rd_fd], [], [], rem)
            if not ready:
                continue
            try:
                piece = os.read(rd_fd, 16384)
            except BlockingIOError:
                continue
            if piece:
                chunks.append(piece)
                # Once writer closes FIFO, next read returns b""
                continue
            if chunks:
                break
            time.sleep(0.05)

        raw = b"".join(chunks)
        if not raw:
            raise RelayWorkerError("SOURCE_TOKEN_EXPIRED", "源账号访问令牌已过期且未在有效租约窗口内完成补发")
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise RelayWorkerError("SOURCE_TOKEN_REFRESH_INVALID", "补发令牌载荷无效") from exc
        if (
            not isinstance(doc, dict)
            or doc.get("format") != MIGRATION_RELAY_TOKEN_REFRESH_FORMAT
            or not hmac.compare_digest(str(doc.get("lease_id") or ""), lease_id)
            or not hmac.compare_digest(str(doc.get("execution_id") or ""), execution_id)
        ):
            raise RelayWorkerError("SOURCE_TOKEN_REFRESH_REJECTED", "补发令牌租约绑定校验未通过")
        if doc.get("abort") is True:
            raise RelayWorkerError("LEASE_LOST", "实例租约已失效，控制面已停止补发令牌")
        new_tok = str(doc.get("source_access_token") or "").strip()
        if not new_tok:
            raise RelayWorkerError("SOURCE_TOKEN_EXPIRED", "控制面返回空令牌，已中止读取")
        return new_tok
    finally:
        if rd_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(rd_fd)
        with contextlib.suppress(OSError):
            fifo_path.unlink(missing_ok=True)


def _download_source_file(
    work_dir: Path,
    *,
    file_id: str,
    access_token: str,
    dst_path: Path,
    expected_size: int | None,
    lease_id: str,
    execution_id: str,
    max_file_bytes: int,
    token_refresh_wait_seconds: float,
    writer: _StatusWriter,
) -> tuple[int, str, str, int]:
    """Download ``file_id`` from Source A into ``dst_path`` (0600), supporting controlled 401 token refresh."""
    if not FILE_ID_RE.fullmatch(file_id) or not access_token:
        raise RelayWorkerError("INVALID_DOWNLOAD_ARGS", "源文件读取参数无效")

    url = f"https://www.googleapis.com/drive/v3/files/{quote(file_id, safe='')}?alt=media"
    current_token = access_token
    refreshed_count = 0
    retry_count = 0

    for attempt_idx in range(4):
        if _is_cancelled(work_dir):
            raise RelayCancelledError("迁移任务已取消")
        if attempt_idx > 0:
            retry_count += 1
        req = urllib.request.Request(
            url,
            method="GET",
            headers={
                "Authorization": f"Bearer {current_token}",
                "Accept-Encoding": "identity",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                enc_hdr = str(resp.headers.get("Content-Encoding") or "identity").strip().lower()
                if enc_hdr != "identity":
                    raise RelayWorkerError("DOWNLOAD_ENCODING_INVALID", "源端返回了非预期的压缩传输编码")
                len_hdr = resp.headers.get("Content-Length")
                total = expected_size
                if len_hdr and str(len_hdr).strip().isdigit():
                    declared = int(str(len_hdr).strip())
                    if expected_size is not None and declared != int(expected_size):
                        raise RelayWorkerError("SOURCE_DRIFTED", "源文件响应大小与预期快照不符")
                    total = declared
                _check_vm_disk_space(work_dir, int(total or STREAM_BUFFER_BYTES), max_file_bytes)
                writer.emit("running", phase="downloading", written=0, total=total, force=True)

                sha = hashlib.sha256()
                md5 = hashlib.md5(usedforsecurity=False)
                written = 0
                last_disk_check = 0
                with _open_private_write(dst_path, "source.snap") as out_fh:
                    while True:
                        if _is_cancelled(work_dir):
                            raise RelayCancelledError("迁移任务已取消")
                        chunk = resp.read(STREAM_BUFFER_BYTES)
                        if not chunk:
                            break
                        written += len(chunk)
                        if max_file_bytes > 0 and written > max_file_bytes:
                            raise RelayWorkerError("MAX_UPLOAD_SIZE_EXCEEDED", "读取字节超过单文件大小限制")
                        if total is not None and written > int(total):
                            raise RelayWorkerError("SOURCE_DRIFTED", "源文件实际字节超出预期大小")
                        out_fh.write(chunk)
                        sha.update(chunk)
                        md5.update(chunk)
                        if written - last_disk_check >= 64 * 1024 * 1024:
                            _check_vm_disk_space(work_dir, 0, max_file_bytes)
                            last_disk_check = written
                        writer.emit("running", phase="downloading", written=written, total=total)
                    out_fh.flush()

                if expected_size is not None and written != int(expected_size):
                    raise RelayWorkerError("DOWNLOAD_INCOMPLETE", "源文件读取字节不完整")
                return written, sha.hexdigest(), md5.hexdigest(), retry_count

        except urllib.error.HTTPError as exc:
            with contextlib.suppress(OSError):
                dst_path.unlink(missing_ok=True)
            if exc.code == 401 and refreshed_count < 2:
                refreshed_count += 1
                current_token = _await_refreshed_source_token(
                    work_dir,
                    writer,
                    lease_id=lease_id,
                    execution_id=execution_id,
                    written=0,
                    total=expected_size,
                    timeout_seconds=token_refresh_wait_seconds,
                )
                continue
            if exc.code in {401, 403}:
                raise RelayWorkerError("DRIVE_ACCOUNT_REAUTH_REQUIRED", f"源盘读取被拒绝（HTTP {exc.code}）") from None
            if exc.code == 404:
                raise RelayWorkerError("SOURCE_MISSING", "源文件不存在或无权读取（HTTP 404）") from None
            if exc.code in RETRYABLE_HTTP_CODES and attempt_idx < 3:
                time.sleep(min(2**attempt_idx, 4))
                continue
            raise RelayWorkerError(f"DOWNLOAD_HTTP_{exc.code}", f"源文件读取失败（HTTP {exc.code}）") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            with contextlib.suppress(OSError):
                dst_path.unlink(missing_ok=True)
            if isinstance(exc, RelayWorkerError):
                raise
            if attempt_idx < 3:
                time.sleep(min(2**attempt_idx, 4))
                continue
            raise RelayWorkerError("DOWNLOAD_TRANSPORT_ERROR", "源文件读取网络连接中断") from None

    raise RelayWorkerError("DOWNLOAD_FAILED", "源文件多次重试读取失败")


def _run_stage_item(
    work_dir: Path,
    payload: dict[str, Any],
    bundle: dict[str, Any],
    execution_id: str,
    writer: _StatusWriter,
) -> dict[str, Any]:
    """Stage 1: Download from Source A, authenticate/seal/re-encrypt locally on VM, leave ``target.staged``."""
    if "target_upload_url" in bundle and bundle.get("target_upload_url"):
        raise RelayWorkerError("UNEXPECTED_UPLOAD_URL", "暂存封装阶段不应提前接收上传会话地址")

    crypto_op = str(payload.get("crypto_op") or "")
    old_file_id = str(payload.get("old_file_id") or "")
    lease_id = str(payload.get("lease_id") or "")
    category = payload.get("category")
    logical_relpath = str(payload.get("logical_relpath") or "")
    mime_type = str(payload.get("mime_type") or "application/octet-stream")
    source_key_id = str(payload.get("source_key_id") or "").strip().lower() or None
    target_key_id = str(payload.get("target_key_id") or "").strip().lower() or None
    expected_src_size = payload.get("expected_source_size")
    expected_src_size_int = int(expected_src_size) if expected_src_size is not None else None
    expected_src_md5 = str(payload.get("expected_source_md5") or "").strip().lower() or None
    expected_src_sha256 = str(payload.get("expected_source_sha256") or "").strip().lower() or None
    max_file_bytes = int(payload.get("max_file_bytes") or (150 * 1024**3))
    token_wait = float(payload.get("token_refresh_wait_seconds") or TOKEN_REFRESH_WAIT_SECONDS)

    keys = _decode_and_validate_minimal_keys(
        bundle,
        crypto_op=crypto_op,
        source_key_id=source_key_id,
        target_key_id=target_key_id,
    )
    source_token = str(bundle.get("source_access_token") or "").strip()
    if not source_token:
        raise RelayWorkerError("MISSING_SOURCE_TOKEN", "缺少源账号读取令牌")

    est_src = max(0, expected_src_size_int or 0)
    est_tgt = (
        drive_crypto.HEADER_SIZE + est_src + max(65536, est_src // 50)
        if crypto_op in {"seal_plaintext", "reencrypt_ciphertext"}
        else est_src
    )
    peak_vm_bytes = (
        est_src + est_src + est_tgt
        if crypto_op == "reencrypt_ciphertext"
        else (est_src + est_tgt if crypto_op == "seal_plaintext" else est_src)
    )
    _check_vm_disk_space(work_dir, peak_vm_bytes, max_file_bytes)

    src_snap = work_dir / "source.snap"
    plain_snap = work_dir / "plain.snap"
    target_staged = work_dir / "target.staged"
    peak_observed_bytes = 0

    def _sample_vm_staging() -> None:
        nonlocal peak_observed_bytes
        cur = 0
        for p in (src_snap, plain_snap, target_staged):
            with contextlib.suppress(OSError):
                if p.exists() and not p.is_symlink():
                    cur += int(p.stat().st_size)
        if cur > peak_observed_bytes:
            peak_observed_bytes = cur

    try:
        dl_size, dl_sha256, dl_md5, dl_retries = _download_source_file(
            work_dir,
            file_id=old_file_id,
            access_token=source_token,
            dst_path=src_snap,
            expected_size=expected_src_size_int,
            lease_id=lease_id,
            execution_id=execution_id,
            max_file_bytes=max_file_bytes,
            token_refresh_wait_seconds=token_wait,
            writer=writer,
        )
        # Drop source token immediately after download finishes
        source_token = ""
        bundle.pop("source_access_token", None)
        _sample_vm_staging()

        if expected_src_md5 and dl_md5.lower() != expected_src_md5:
            raise RelayWorkerError("SOURCE_DRIFTED", "源文件下载 MD5 与冻结快照不一致")
        if expected_src_sha256 and dl_sha256.lower() != expected_src_sha256:
            raise RelayWorkerError("SOURCE_DRIFTED", "源文件下载 SHA-256 与冻结快照不一致")

        writer.emit("running", phase="sealing", written=dl_size, total=dl_size, force=True)

        if crypto_op == "plain_copy":
            if payload.get("plugin_archive"):
                _verify_plugin_archive_on_vm(
                    src_snap,
                    str(payload.get("expected_archive_sha256") or "").strip() or None,
                )
            exp_model_sha = str(payload.get("expected_model_sha256") or "").strip().lower()
            if exp_model_sha and dl_sha256.lower() != exp_model_sha:
                raise RelayWorkerError("SOURCE_DRIFTED", "模型权重流式 SHA-256 与索引不一致")
            exp_ds_sha = str(payload.get("expected_dataset_sha256") or "").strip().lower()
            if exp_ds_sha and dl_sha256.lower() != exp_ds_sha:
                raise RelayWorkerError("SOURCE_DRIFTED", "数据集图片流式 SHA-256 与记录不一致")

            os.replace(src_snap, target_staged)
            if os.name != "nt":
                os.chmod(target_staged, 0o600)
            plain_size: int | None = dl_size
            plain_sha256: str | None = dl_sha256
            target_size = dl_size
            target_sha256 = dl_sha256
            target_md5 = dl_md5
            final_target_kid: str | None = None
            final_relpath = logical_relpath

        elif crypto_op == "cipher_passthrough":
            # Verify fixed .cgsenc v1 header structure without requiring any master key (§3.3, T10)
            with src_snap.open("rb") as fh:
                hdr_prefix = fh.read(drive_crypto.HEADER_SIZE)
            try:
                parsed_hdr = drive_crypto.parse_header(hdr_prefix)
            except drive_crypto.DriveCryptoError as exc:
                raise RelayWorkerError("CORRUPT_CIPHERTEXT", "透传密文固定头部格式校验失败") from exc
            if source_key_id and parsed_hdr.key_id_hex != source_key_id:
                raise RelayWorkerError("SOURCE_DRIFTED", "透传密文头部密钥指纹发生变化")

            os.replace(src_snap, target_staged)
            if os.name != "nt":
                os.chmod(target_staged, 0o600)
            plain_size = int(payload["expected_plain_size"]) if payload.get("expected_plain_size") is not None else None
            plain_sha256 = str(payload.get("expected_plain_sha256") or "") or None
            target_size = dl_size
            target_sha256 = dl_sha256
            target_md5 = dl_md5
            final_target_kid = parsed_hdr.key_id_hex
            final_relpath = logical_relpath

        elif crypto_op == "seal_plaintext":
            assert target_key_id is not None
            dst_mk = keys[target_key_id]
            cat = str(category or "user")
            thumb_webp: bytes | None = None
            if cat != "workflow" and mime_type.startswith("image/"):
                thumb_webp = drive_crypto.generate_webp_thumbnail(src_snap)
            extra_meta = payload.get("extra_meta") if isinstance(payload.get("extra_meta"), dict) else None
            drive_crypto.encrypt_file(
                src_snap,
                target_staged,
                mk=dst_mk,
                cat=cat,
                relpath=logical_relpath,
                mime=mime_type,
                thumb_webp=thumb_webp,
                extra_meta=extra_meta or None,
            )
            _sample_vm_staging()
            with contextlib.suppress(OSError):
                src_snap.unlink(missing_ok=True)

            verified_sealed = drive_crypto.decrypt_file(
                target_staged,
                {target_key_id: dst_mk},
                verify_only=True,
            )
            if (
                verified_sealed.metadata.plain_sha256 != dl_sha256
                or verified_sealed.metadata.plain_size != dl_size
                or verified_sealed.metadata.cat != cat
                or verified_sealed.metadata.relpath != logical_relpath
            ):
                raise RelayWorkerError("SEAL_SELF_VERIFY_FAILED", "云端目标密文自检不一致")
            if os.name != "nt":
                os.chmod(target_staged, 0o600)
            target_size, target_sha256, target_md5 = _hash_regular_file(target_staged)
            plain_size = dl_size
            plain_sha256 = dl_sha256
            final_target_kid = target_key_id
            final_relpath = logical_relpath

        elif crypto_op == "reencrypt_ciphertext":
            assert source_key_id is not None and target_key_id is not None
            src_mk = keys[source_key_id]
            dst_mk = keys[target_key_id]
            try:
                src_opened = drive_crypto.decrypt_file(
                    src_snap,
                    {source_key_id: src_mk},
                    dst_path=plain_snap,
                    allow_overwrite=True,
                )
            except drive_crypto.MissingKeyError as exc:
                raise RelayWorkerError("MISSING_KEY", f"源密文读钥不匹配（{exc.key_id_hex}）") from exc
            except drive_crypto.DriveCryptoError as exc:
                raise RelayWorkerError("CORRUPT_CIPHERTEXT", "源密文逐块验解失败") from exc

            if os.name != "nt" and plain_snap.exists():
                os.chmod(plain_snap, 0o600)
            _sample_vm_staging()
            with contextlib.suppress(OSError):
                src_snap.unlink(missing_ok=True)

            if category and src_opened.metadata.cat != str(category):
                raise RelayWorkerError("CATEGORY_CONFLICT", "源密文认证类别与预期不符")

            re_extra: dict[str, Any] = {}
            for k_opt in ("created_at", "modified_at", "width", "height", "duration_ms", "attribution"):
                if k_opt in src_opened.metadata.raw:
                    re_extra[k_opt] = src_opened.metadata.raw[k_opt]

            drive_crypto.encrypt_file(
                plain_snap,
                target_staged,
                mk=dst_mk,
                cat=src_opened.metadata.cat,
                relpath=src_opened.metadata.relpath,
                mime=src_opened.metadata.mime,
                thumb_webp=src_opened.thumb_webp,
                extra_meta=re_extra or None,
            )
            _sample_vm_staging()
            with contextlib.suppress(OSError):
                plain_snap.unlink(missing_ok=True)

            verified_reenc = drive_crypto.decrypt_file(
                target_staged,
                {target_key_id: dst_mk},
                verify_only=True,
            )
            if (
                verified_reenc.metadata.plain_sha256 != src_opened.metadata.plain_sha256
                or verified_reenc.metadata.plain_size != src_opened.metadata.plain_size
                or verified_reenc.metadata.cat != src_opened.metadata.cat
                or verified_reenc.metadata.relpath != src_opened.metadata.relpath
            ):
                raise RelayWorkerError("REENCRYPT_SELF_VERIFY_FAILED", "云端重加密逐块自检不一致")
            if os.name != "nt":
                os.chmod(target_staged, 0o600)
            target_size, target_sha256, target_md5 = _hash_regular_file(target_staged)
            plain_size = int(src_opened.metadata.plain_size)
            plain_sha256 = str(src_opened.metadata.plain_sha256)
            final_target_kid = target_key_id
            final_relpath = src_opened.metadata.relpath
        else:
            raise RelayWorkerError("UNSUPPORTED_CRYPTO_OP", f"未知传输操作：{crypto_op}")

        _sample_vm_staging()
        return {
            "source_bytes_downloaded": dl_size,
            "source_sha256": dl_sha256,
            "source_md5": dl_md5,
            "plain_size": plain_size,
            "plain_sha256": plain_sha256,
            "target_size": target_size,
            "target_sha256": target_sha256,
            "target_md5": target_md5,
            "target_key_id": final_target_kid,
            "logical_relpath": final_relpath,
            "peak_colab_staging_bytes": peak_observed_bytes,
            "retry_count": dl_retries,
        }
    finally:
        keys.clear()
        bundle.clear()
        with contextlib.suppress(OSError):
            src_snap.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            plain_snap.unlink(missing_ok=True)


def _probe_drive_upload_offset(upload_url: str, total_size: int) -> tuple[int, dict[str, Any] | None]:
    req = urllib.request.Request(
        upload_url,
        data=b"",
        method="PUT",
        headers={
            "Content-Type": "application/octet-stream",
            "Content-Length": "0",
            "Content-Range": f"bytes */{total_size}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read(1024 * 1024)
            doc = json.loads(raw.decode("utf-8")) if raw else {}
            safe_doc = (
                {k: doc.get(k) for k in ("id", "name", "size", "version", "md5Checksum", "sha256Checksum") if k in doc}
                if isinstance(doc, dict)
                else {}
            )
            return total_size, safe_doc
    except urllib.error.HTTPError as exc:
        if exc.code == 308:
            rng = exc.headers.get("Range") or exc.headers.get("range") or ""
            match = re.fullmatch(r"bytes=0-(\d+)", rng.strip())
            if not match:
                return 0, None
            end_byte = int(match.group(1))
            if end_byte + 1 > total_size:
                raise RelayWorkerError("UPLOAD_INVALID_RANGE", "远端返回的上传断点偏移超出目标长度") from None
            return end_byte + 1, None
        if exc.code in {404, 410}:
            raise RelayWorkerError("UPLOAD_SESSION_EXPIRED", "目标端上传会话已失效或过期") from None
        raise RelayWorkerError(f"UPLOAD_PROBE_HTTP_{exc.code}", f"查询上传会话偏移失败（HTTP {exc.code}）") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise RelayWorkerError("UPLOAD_PROBE_TRANSPORT_ERROR", "查询上传会话偏移时连接中断") from None


def _run_upload_staged(
    work_dir: Path,
    payload: dict[str, Any],
    bundle: dict[str, Any],
    writer: _StatusWriter,
) -> dict[str, Any]:
    """Stage 2: Upload pre-verified ``target.staged`` to Target B resumable ``upload_url`` with 308 recovery."""
    if bundle.get("keys"):
        raise RelayWorkerError("UNEXPECTED_MASTER_KEYS", "上传阶段严禁接收主密钥")
    if bundle.get("source_access_token"):
        raise RelayWorkerError("UNEXPECTED_SOURCE_TOKEN", "上传阶段严禁接收源盘令牌")

    upload_url = str(bundle.get("target_upload_url") or "").strip()
    bundle.clear()
    if not _controlled_upload_url(upload_url):
        raise RelayWorkerError("INVALID_UPLOAD_SESSION_URI", "目标上传会话 URI 未通过安全域校验")

    stage_exec_id = _uuid4(str(payload.get("stage_execution_id") or ""))
    expected_size = int(payload.get("expected_target_size") or 0)
    expected_sha256 = str(payload.get("expected_target_sha256") or "").strip().lower()
    resume_session = bool(payload.get("resume_existing_session", False))
    raw_chunk = int(payload.get("upload_chunk_bytes") or DEFAULT_UPLOAD_CHUNK_BYTES)
    chunk_step = max(
        RESUMABLE_CHUNK_GRANULARITY,
        (raw_chunk // RESUMABLE_CHUNK_GRANULARITY) * RESUMABLE_CHUNK_GRANULARITY,
    )

    root_resolved = ROOT_DIR.resolve()
    stage_dir = (ROOT_DIR / stage_exec_id).resolve()
    if root_resolved not in stage_dir.parents:
        raise RelayWorkerError("STAGING_PATH_ESCAPE", "暂存源目录路径越界")
    staged_file = stage_dir / "target.staged"
    if not staged_file.exists() or staged_file.is_symlink() or not staged_file.is_file():
        raise RelayWorkerError("STAGED_FILE_MISSING", "云端暂存目标文件缺失，禁止沿用旧偏移")

    actual_size, actual_sha, _ = _hash_regular_file(staged_file)
    if actual_size != expected_size or (expected_sha256 and actual_sha.lower() != expected_sha256):
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise RelayWorkerError("STAGED_DIGEST_MISMATCH", "云端暂存文件字节或摘要变化，禁止拼接上传")

    offset = 0
    finalized_doc: dict[str, Any] | None = None
    retry_count = 0
    bytes_sent = 0

    if resume_session:
        offset, finalized_doc = _probe_drive_upload_offset(upload_url, expected_size)
        if finalized_doc is not None:
            shutil.rmtree(stage_dir, ignore_errors=True)
            return {
                "confirmed_offset": expected_size,
                "upload_bytes_sent": 0,
                "retry_count": 0,
                "upload_result": finalized_doc,
            }

    writer.emit(
        "running",
        phase="uploading",
        written=offset,
        total=expected_size,
        force=True,
        extra={"confirmed_offset": offset},
    )

    if expected_size == 0:
        req0 = urllib.request.Request(
            upload_url,
            data=b"",
            method="PUT",
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": "0",
                "Content-Range": "bytes */0",
            },
        )
        try:
            with urllib.request.urlopen(req0, timeout=60) as resp0:
                raw0 = resp0.read(1024 * 1024)
                doc0 = json.loads(raw0.decode("utf-8")) if raw0 else {}
                finalized_doc = (
                    {k: doc0.get(k) for k in ("id", "name", "size", "version", "md5Checksum", "sha256Checksum") if k in doc0}
                    if isinstance(doc0, dict)
                    else {}
                )
        except urllib.error.HTTPError as exc:
            if exc.code in {404, 410}:
                raise RelayWorkerError("UPLOAD_SESSION_EXPIRED", "目标端上传会话已过期") from None
            raise RelayWorkerError(f"UPLOAD_PUT_HTTP_{exc.code}", f"空文件上传失败（HTTP {exc.code}）") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise RelayWorkerError("UPLOAD_TRANSPORT_ERROR", "空文件上传连接中断") from None
        shutil.rmtree(stage_dir, ignore_errors=True)
        return {
            "confirmed_offset": 0,
            "upload_bytes_sent": 0,
            "retry_count": 0,
            "upload_result": finalized_doc,
        }

    stalled = 0
    with staged_file.open("rb", buffering=0) as fh:
        while offset < expected_size:
            if _is_cancelled(work_dir):
                shutil.rmtree(stage_dir, ignore_errors=True)
                raise RelayCancelledError("迁移任务已取消")

            fh.seek(offset)
            prev_offset = offset
            rem = expected_size - offset
            send_len = rem if rem <= chunk_step else chunk_step
            chunk = fh.read(send_len)
            if len(chunk) != send_len:
                shutil.rmtree(stage_dir, ignore_errors=True)
                raise RelayWorkerError("STAGED_DIGEST_MISMATCH", "上传期间云端暂存文件长度发生变化")
            end_byte = offset + send_len - 1
            req = urllib.request.Request(
                upload_url,
                data=chunk,
                method="PUT",
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(send_len),
                    "Content-Range": f"bytes {offset}-{end_byte}/{expected_size}",
                },
            )
            status_code = 0
            raw_body = b""
            resp_headers: dict[str, str] = {}
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    status_code = resp.status
                    raw_body = resp.read(1024 * 1024)
                    resp_headers = dict(resp.headers.items())
            except urllib.error.HTTPError as exc:
                status_code = exc.code
                resp_headers = dict(exc.headers.items()) if exc.headers else {}
                with contextlib.suppress(OSError):
                    raw_body = exc.read(65536)
            except (urllib.error.URLError, TimeoutError, OSError):
                status_code = 0

            bytes_sent += send_len

            if status_code in {200, 201}:
                doc = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                finalized_doc = (
                    {k: doc.get(k) for k in ("id", "name", "size", "version", "md5Checksum", "sha256Checksum") if k in doc}
                    if isinstance(doc, dict)
                    else {}
                )
                offset = expected_size
                break

            if status_code == 308:
                rng = resp_headers.get("Range") or resp_headers.get("range") or ""
                match = re.fullmatch(r"bytes=0-(\d+)", rng.strip())
                next_off = int(match.group(1)) + 1 if match else (end_byte + 1)
                if not (prev_offset <= next_off <= end_byte + 1):
                    raise RelayWorkerError("UPLOAD_INVALID_RANGE", "远端返回的上传确认偏移异常")
                offset = next_off
            elif status_code in {404, 410}:
                # Keep stage_dir intact so host can reconcile by ID or issue a fresh upload session URI on the same VM!
                raise RelayWorkerError("UPLOAD_SESSION_EXPIRED", "目标端上传会话已失效或过期")
            elif status_code == 0 or status_code in RETRYABLE_HTTP_CODES or status_code == 409:
                retry_count += 1
                time.sleep(min(2 * retry_count, 4))
                offset, finalized_doc = _probe_drive_upload_offset(upload_url, expected_size)
                if finalized_doc is not None:
                    offset = expected_size
                    break
            elif status_code in {401, 403}:
                raise RelayWorkerError("TARGET_UPLOAD_FORBIDDEN", f"目标端拒绝分块上传（HTTP {status_code}）")
            else:
                raise RelayWorkerError(f"UPLOAD_PUT_HTTP_{status_code}", f"目标端分块上传失败（HTTP {status_code}）")

            stalled = stalled + 1 if offset <= prev_offset else 0
            if stalled >= 3:
                raise RelayWorkerError("UPLOAD_STALLED", "目标端分块上传偏移连续未推进")

            writer.emit(
                "running",
                phase="uploading",
                written=offset,
                total=expected_size,
                extra={"confirmed_offset": offset, "retry_count": retry_count},
            )

    if finalized_doc is None:
        _, finalized_doc = _probe_drive_upload_offset(upload_url, expected_size)

    shutil.rmtree(stage_dir, ignore_errors=True)
    return {
        "confirmed_offset": expected_size,
        "upload_bytes_sent": bytes_sent,
        "retry_count": retry_count,
        "upload_result": finalized_doc or {},
    }


def run_from_args(secrets_fd: int, payload_path: Path) -> int:
    work_dir = payload_path.parent.resolve()
    _ensure_private_dir(ROOT_DIR, "account-migration-root")
    _ensure_private_dir(work_dir, "execution-work-dir")
    writer: _StatusWriter | None = None
    keep_staged = False
    fd_to_close = secrets_fd
    try:
        raw_payload = json.loads(payload_path.read_text(encoding="utf-8"))
        if not isinstance(raw_payload, dict):
            raise RelayWorkerError("INVALID_PAYLOAD", "任务载荷格式无效")
        execution_id = _uuid4(str(raw_payload.get("execution_id") or work_dir.name))
        writer = _StatusWriter(work_dir, execution_id)
        action = str(raw_payload.get("action") or "")

        # _read_secrets_from_pipe_fd takes ownership of secrets_fd via os.fdopen(..., closefd=True)
        fd_to_close = -1
        bundle = _read_secrets_from_pipe_fd(secrets_fd, raw_payload, execution_id)
        if action == "stage_item":
            stage_res = _run_stage_item(work_dir, raw_payload, bundle, execution_id, writer)
            keep_staged = True
            writer.emit(
                "staged",
                phase="staged",
                written=int(stage_res["target_size"]),
                total=int(stage_res["target_size"]),
                force=True,
                extra=stage_res,
            )
            return 0
        if action == "upload_staged":
            upload_res = _run_upload_staged(work_dir, raw_payload, bundle, writer)
            tgt_sz = int(raw_payload.get("expected_target_size") or 0)
            writer.emit(
                "completed",
                phase="uploading",
                written=tgt_sz,
                total=tgt_sz,
                force=True,
                extra=upload_res,
            )
            return 0
        raise RelayWorkerError("UNKNOWN_ACTION", f"未知的迁移中转动作：{action}")
    except RelayCancelledError as exc:
        if writer is not None:
            writer.emit("cancelled", force=True, extra={"error_code": "CANCELLED", "error_message": str(exc)})
        return 0
    except RelayWorkerError as exc:
        if writer is not None:
            writer.emit(
                "failed",
                force=True,
                extra={"error_code": exc.code, "error_message": exc.message},
            )
        return 1
    except Exception as exc:  # noqa: BLE001 - sanitize unexpected exceptions to prevent secret/URL leaks
        if writer is not None:
            writer.emit(
                "failed",
                force=True,
                extra={
                    "error_code": "COLAB_WORKER_EXCEPTION",
                    "error_message": f"Colab CPU 迁移工作进程异常（{type(exc).__name__}）",
                },
            )
        return 1
    finally:
        if fd_to_close >= 0:
            with contextlib.suppress(OSError):
                os.close(fd_to_close)
        with contextlib.suppress(OSError):
            payload_path.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            (work_dir / ".token.fifo").unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            (work_dir / "source.snap").unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            (work_dir / "plain.snap").unlink(missing_ok=True)
        if not keep_staged:
            with contextlib.suppress(OSError):
                (work_dir / "target.staged").unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3 or args[0] != "--secrets-fd":
        return 2
    try:
        fd = int(args[1])
    except ValueError:
        return 2
    return run_from_args(fd, Path(args[2]))


if __name__ == "__main__":
    raise SystemExit(main())
