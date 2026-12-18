"""Shared bounded-memory batch ZIP packaging and short-lived download tickets."""

from __future__ import annotations

import contextlib
import re
import secrets
import shutil
import struct
import tempfile
import threading
import time
import zipfile
from collections.abc import Iterable
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any
from zoneinfo import ZoneInfo

from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from .common import APIError
from .config import settings
from .image_metadata import (
    ImageMetadataStripError,
    clean_download_filename,
    content_disposition_header,
    is_strippable_image_mime,
    strip_image_metadata,
)

STUDIO_BATCH_ZIP_MAX_ITEMS = 200
STUDIO_BATCH_ZIP_MAX_BYTES = 1024 * 1024 * 1024  # 1 GiB
NATIVE_BATCH_ZIP_MAX_ITEMS = 50
NATIVE_BATCH_ZIP_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB
DOWNLOAD_TICKET_TTL_SECONDS = 180
ZIP_SPOOL_MEMORY_LIMIT = 16 * 1024 * 1024  # 16 MiB before spilling to temp disk
STREAM_CHUNK_BYTES = 64 * 1024

# Hard bounds for the strip-metadata branch in ZIP/download (1 GiB VPS safety, §1.2 / §7).
ZIP_STRIP_MAX_FILE_BYTES = 32 * 1024 * 1024  # 32 MiB per stripped image
ZIP_STRIP_MAX_PIXELS = 40_000_000  # 40M pixels hard limit
ZIP_STRIP_MAX_CONCURRENCY = 1
ZIP_SPOOL_MIN_FREE_MARGIN_BYTES = 64 * 1024 * 1024  # 64 MiB safety headroom on temp disk
_ZIP_STRIP_SEMAPHORE = threading.BoundedSemaphore(ZIP_STRIP_MAX_CONCURRENCY)

TICKET_KEY_PREFIX = "download-ticket:"
_TICKET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,96}$")
_UNSAFE_SEGMENT_RE = re.compile(r"[\x00-\x1f\x7f<>:\"/\\|?*]+")


def _tz() -> ZoneInfo:
    try:
        return ZoneInfo(settings.studio_timezone)
    except Exception:
        return ZoneInfo("UTC")


def build_zip_archive_filename(
    prefix: str,
    *,
    strip_metadata: bool = False,
    now: float | None = None,
) -> str:
    safe_prefix = re.sub(r"[^A-Za-z0-9_-]+", "-", prefix).strip("-") or "gallery"
    stamp = datetime.fromtimestamp(time.time() if now is None else now, tz=_tz()).strftime("%Y%m%d-%H%M%S")
    suffix = "_clean" if strip_metadata else ""
    return f"{safe_prefix}-{stamp}{suffix}.zip"


def sanitize_zip_segment(value: str | None, fallback: str = "file") -> str:
    raw = str(value or "").replace("\\", "/")
    base = PurePosixPath(raw).name if raw else ""
    cleaned = _UNSAFE_SEGMENT_RE.sub("_", base).strip(" .")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    if len(cleaned) > 120:
        dot = cleaned.rfind(".")
        if 0 < dot < len(cleaned) - 1 and len(cleaned) - dot <= 16:
            ext = cleaned[dot:]
            cleaned = cleaned[: 120 - len(ext)].rstrip(" .") + ext
        else:
            cleaned = cleaned[:120].rstrip(" .")
    return cleaned or fallback


def sanitize_zip_subfolder(subfolder: str | None) -> str:
    if not subfolder:
        return ""
    parts: list[str] = []
    for raw_part in str(subfolder).replace("\\", "/").split("/"):
        seg = raw_part.strip()
        if not seg or seg in {".", ".."}:
            continue
        cleaned = _UNSAFE_SEGMENT_RE.sub("_", seg).strip(" .")
        if cleaned and cleaned not in {".", ".."}:
            parts.append(cleaned[:80])
        if len(parts) >= 6:
            break
    return "/".join(parts)


def unique_zip_entry_name(
    raw_name: str | None,
    used_lower: set[str],
    *,
    strip_metadata: bool = False,
    strippable: bool = False,
    subfolder: str = "",
    fallback: str = "file",
) -> str:
    base_input = clean_download_filename(raw_name) if (strip_metadata and strippable) else (raw_name or fallback)
    filename = sanitize_zip_segment(base_input, fallback=fallback)
    folder = sanitize_zip_subfolder(subfolder)

    dot = filename.rfind(".")
    if 0 < dot < len(filename) - 1:
        stem, ext = filename[:dot], filename[dot:]
    else:
        stem, ext = filename, ""

    index = 1
    while True:
        candidate_file = filename if index == 1 else f"{stem} ({index}){ext}"
        candidate = f"{folder}/{candidate_file}" if folder else candidate_file
        lowered = candidate.lower()
        if lowered not in used_lower:
            used_lower.add(lowered)
            return candidate
        index += 1


def _ticket_record_id(ticket_id: str) -> str:
    return f"{TICKET_KEY_PREFIX}{ticket_id}"


def prune_expired_tickets(store, owner_id: str, *, now: float | None = None) -> int:
    current = time.time() if now is None else now
    pruned = 0
    try:
        rows = store.list("settings", owner_id)
    except Exception:
        return 0
    for row in rows:
        rid = str(row.get("id") or "")
        if not rid.startswith(TICKET_KEY_PREFIX):
            continue
        exp = row.get("expires_at")
        if not isinstance(exp, (int, float)) or exp <= current:
            try:
                store.delete("settings", rid, owner_id)
                pruned += 1
            except Exception:
                pass
    return pruned


def create_download_ticket(
    store,
    owner_id: str,
    kind: str,
    payload: dict[str, Any],
    *,
    ttl_seconds: int = DOWNLOAD_TICKET_TTL_SECONDS,
    now: float | None = None,
) -> dict[str, Any]:
    current = time.time() if now is None else now
    prune_expired_tickets(store, owner_id, now=current)
    ticket_id = secrets.token_urlsafe(24)
    record = {
        "kind": "download_ticket",
        "ticket_kind": kind,
        "ticket_id": ticket_id,
        "payload": payload,
        "created_at_epoch": current,
        "expires_at": current + max(30, int(ttl_seconds)),
    }
    store.create("settings", owner_id, record, record_id=_ticket_record_id(ticket_id))
    return {
        "ticket_id": ticket_id,
        "expires_at": record["expires_at"],
    }


def load_download_ticket(
    store,
    owner_id: str,
    ticket_id: str,
    expected_kind: str,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    if not isinstance(ticket_id, str) or not _TICKET_ID_RE.fullmatch(ticket_id):
        raise APIError("DOWNLOAD_TICKET_INVALID", "下载票据无效", 404)
    record = store.get("settings", _ticket_record_id(ticket_id), owner_id)
    if not record or record.get("kind") != "download_ticket" or record.get("ticket_kind") != expected_kind:
        raise APIError("DOWNLOAD_TICKET_EXPIRED", "下载链接已失效或不存在，请重新点击打包下载", 404)
    current = time.time() if now is None else now
    exp = record.get("expires_at")
    if not isinstance(exp, (int, float)) or exp <= current:
        try:
            store.delete("settings", _ticket_record_id(ticket_id), owner_id)
        except Exception:
            pass
        raise APIError("DOWNLOAD_TICKET_EXPIRED", "下载链接已过期，请重新点击打包下载", 410)
    payload = record.get("payload")
    if not isinstance(payload, dict):
        raise APIError("DOWNLOAD_TICKET_INVALID", "下载票据数据损坏", 404)
    return payload


def effective_zip_strip_max_bytes() -> int:
    """Single-file hard byte cap for metadata stripping (bounded by both 32 MiB and max_upload_bytes)."""
    return min(ZIP_STRIP_MAX_FILE_BYTES, max(1, int(settings.max_upload_bytes)))


def parse_image_dimensions(raw_bytes: bytes, mime: str) -> tuple[int, int] | None:
    """Parse ``(width, height)`` from PNG/JPEG/WebP/GIF binary headers without decoding pixels."""
    if not raw_bytes:
        return None
    norm = (mime or "").strip().lower()
    if norm == "image/png" or raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(raw_bytes) >= 24 and raw_bytes[12:16] == b"IHDR":
            w, h = struct.unpack_from(">II", raw_bytes, 16)
            return (w, h) if w > 0 and h > 0 else None
        return None
    if norm == "image/gif" or raw_bytes[:6] in (b"GIF87a", b"GIF89a"):
        if len(raw_bytes) >= 10:
            w, h = struct.unpack_from("<HH", raw_bytes, 6)
            return (w, h) if w > 0 and h > 0 else None
        return None
    if norm == "image/webp" or (len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"):
        if len(raw_bytes) < 20:
            return None
        chunk_type = raw_bytes[12:16]
        if chunk_type == b"VP8X" and len(raw_bytes) >= 30:
            w = 1 + int.from_bytes(raw_bytes[24:27], "little")
            h = 1 + int.from_bytes(raw_bytes[27:30], "little")
            return (w, h)
        if chunk_type == b"VP8 " and len(raw_bytes) >= 30 and raw_bytes[23:26] == b"\x9d\x01\x2a":
            w = struct.unpack_from("<H", raw_bytes, 26)[0] & 0x3FFF
            h = struct.unpack_from("<H", raw_bytes, 28)[0] & 0x3FFF
            return (w, h) if w > 0 and h > 0 else None
        if chunk_type == b"VP8L" and len(raw_bytes) >= 25 and raw_bytes[20] == 0x2F:
            bits = struct.unpack_from("<I", raw_bytes, 21)[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return (w, h)
        return None
    if norm == "image/jpeg" or raw_bytes[:2] == b"\xff\xd8":
        pos = 2
        total = len(raw_bytes)
        sof_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
        while pos + 4 <= total:
            if raw_bytes[pos] != 0xFF:
                break
            while pos < total and raw_bytes[pos] == 0xFF:
                pos += 1
            if pos >= total:
                break
            marker = raw_bytes[pos]
            pos += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if pos + 2 > total:
                break
            seg_len = struct.unpack_from(">H", raw_bytes, pos)[0]
            if seg_len < 2 or pos + seg_len > total:
                break
            if marker in sof_markers and seg_len >= 7:
                h, w = struct.unpack_from(">HH", raw_bytes, pos + 3)
                return (w, h) if w > 0 and h > 0 else None
            pos += seg_len
        return None
    return None


def validate_strip_image_limits(
    raw_bytes: bytes,
    mime: str,
    *,
    max_bytes: int | None = None,
    max_pixels: int = ZIP_STRIP_MAX_PIXELS,
) -> None:
    """Enforce hard byte and pixel limits before stripping metadata; NEVER silently skip."""
    if not is_strippable_image_mime(mime):
        raise APIError("STRIP_METADATA_UNSUPPORTED", f"当前图片格式（{mime}）不支持去除元数据", 422)
    byte_limit = effective_zip_strip_max_bytes() if max_bytes is None else max(1, int(max_bytes))
    if len(raw_bytes) > byte_limit:
        raise APIError(
            "PAYLOAD_TOO_LARGE",
            f"图片大小超过去元数据上限（{byte_limit // (1024 * 1024)} MB），已中止以防止元数据泄露",
            413,
        )
    dims = parse_image_dimensions(raw_bytes, mime)
    if dims is None:
        raise APIError("IMAGE_METADATA_STRIP_FAILED", "无法解析图片尺寸头，已中止去元数据操作", 422)
    w, h = dims
    if w <= 0 or h <= 0 or (w * h) > max_pixels:
        raise APIError(
            "IMAGE_TOO_MANY_PIXELS",
            f"图片像素尺寸（{w}x{h}）超过去元数据安全上限（{max_pixels:,} 像素），已中止以防止元数据泄露",
            413,
        )


def strip_image_metadata_bounded(
    raw_bytes: bytes,
    mime: str,
    *,
    max_bytes: int | None = None,
    max_pixels: int = ZIP_STRIP_MAX_PIXELS,
    semaphore: threading.BoundedSemaphore | None = None,
) -> bytes:
    """Strip image metadata under strict byte, pixel, and concurrency=1 caps; never silently bypasses."""
    validate_strip_image_limits(raw_bytes, mime, max_bytes=max_bytes, max_pixels=max_pixels)
    sem = semaphore or _ZIP_STRIP_SEMAPHORE
    with sem:
        try:
            return strip_image_metadata(raw_bytes, mime)
        except ImageMetadataStripError as exc:
            raise APIError("IMAGE_METADATA_STRIP_FAILED", f"去除图片元数据失败：{exc}", 422) from exc


def open_zip_spool(
    *,
    max_memory_bytes: int = ZIP_SPOOL_MEMORY_LIMIT,
    required_disk_bytes: int = 0,
    min_free_margin_bytes: int = ZIP_SPOOL_MIN_FREE_MARGIN_BYTES,
) -> tempfile.SpooledTemporaryFile[bytes]:
    if required_disk_bytes > 0:
        try:
            usage = shutil.disk_usage(tempfile.gettempdir())
            if usage.free < required_disk_bytes + min_free_margin_bytes:
                raise APIError(
                    "INSUFFICIENT_TEMP_SPACE",
                    "服务器临时磁盘空间不足，无法打包所选文件，请缩小批量范围或稍后重试",
                    507,
                )
        except APIError:
            raise
        except OSError:
            pass
    return tempfile.SpooledTemporaryFile(max_size=max(0, int(max_memory_bytes)), mode="w+b")


def write_zip_stream_entry(
    zf: zipfile.ZipFile,
    arcname: str,
    chunks: Iterable[bytes],
    *,
    max_total_bytes: int,
    running_bytes: int = 0,
) -> int:
    """Stream verified chunks directly into a ZIP_STORED entry enforcing total byte budget."""
    info = zipfile.ZipInfo(filename=arcname)
    info.compress_type = zipfile.ZIP_STORED
    total = running_bytes
    with zf.open(info, "w") as dst:
        for chunk in chunks:
            if not chunk:
                continue
            total += len(chunk)
            if total > max_total_bytes:
                raise APIError("PAYLOAD_TOO_LARGE", "所选原生作品总大小超过单次打包上限，请分批下载", 413)
            dst.write(chunk)
    return total


def write_zip_file_entry(
    zf: zipfile.ZipFile,
    arcname: str,
    file_path,
) -> None:
    """Write a local file into the ZIP archive in bounded chunks using ZIP_STORED."""
    info = zipfile.ZipInfo(filename=arcname)
    info.compress_type = zipfile.ZIP_STORED
    try:
        st = file_path.stat()
        dt = datetime.fromtimestamp(st.st_mtime)
        if dt.year >= 1980:
            info.date_time = (dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
    except OSError:
        pass
    with zf.open(info, "w") as dst, open(file_path, "rb") as src:
        while True:
            chunk = src.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            dst.write(chunk)


def write_zip_bytes_entry(
    zf: zipfile.ZipFile,
    arcname: str,
    data: bytes,
) -> None:
    info = zipfile.ZipInfo(filename=arcname)
    info.compress_type = zipfile.ZIP_STORED
    zf.writestr(info, data)


def spooled_file_streaming_response(
    spool: tempfile.SpooledTemporaryFile[bytes],
    *,
    filename: str,
    media_type: str,
    on_close=None,
) -> StreamingResponse:
    spool.seek(0, 2)
    size = spool.tell()
    spool.seek(0)

    closed = False
    close_lock = threading.Lock()

    def close_spool() -> None:
        nonlocal closed
        with close_lock:
            if closed:
                return
            closed = True
        with contextlib.suppress(Exception):
            spool.close()
        if on_close is not None:
            with contextlib.suppress(Exception):
                on_close()

    def body_stream():
        try:
            while True:
                chunk = spool.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
        finally:
            close_spool()

    headers = {
        "Content-Disposition": content_disposition_header(filename, disposition="attachment"),
        "Content-Length": str(size),
        "Cache-Control": "private, no-store",
        "Vary": "Cookie, Authorization",
    }
    return StreamingResponse(
        body_stream(),
        media_type=media_type,
        headers=headers,
        background=BackgroundTask(close_spool),
    )
