"""Chunked resumable ZIP import, anti-Zip-Bomb guardrails, worker/watchdog lifecycle, and standard ZIP export."""

from __future__ import annotations

import contextlib
import hashlib
import io
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable

from app.batch_zip import (
    build_zip_archive_filename,
    open_zip_spool,
    spooled_file_streaming_response,
    write_zip_bytes_entry,
)
from app.common import APIError
from app.config import settings
from app.db import utc_isoformat, utcnow
from app.filelocks import file_lock

from .drive import DriveError, DriveStorage
from .drive_usage import invalidate_drive_usage_cache
from .train_repository import TrainRepository

log = logging.getLogger(__name__)

# Anti-Zip-Bomb & upload guardrails (Spec §4.1.3 & §4.2)
ZIP_IMPORT_EXPIRES_SECONDS = 7200  # 2 hours for chunk upload session
ZIP_IMPORT_MAX_PER_USER = 1
ZIP_IMPORT_MAX_GLOBAL = 2
ZIP_IMPORT_MAX_CHUNKS = 4096
ZIP_IMPORT_LEASE_SECONDS = 120.0
ZIP_DISK_RESERVE_MIN_HEADROOM = 1024 * 1024 * 1024  # 1 GiB
ZIP_DISK_RESERVE_MULTIPLIER = 1.5

ZIP_MAX_ENTRIES = 2000
ZIP_MAX_UNCOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
ZIP_MAX_COMPRESSION_RATIO = 100.0
ZIP_RATIO_CHECK_MIN_BYTES = 1 * 1024 * 1024  # 1 MiB per entry floor
ZIP_ARCHIVE_RATIO_MIN_BYTES = 10 * 1024 * 1024  # 10 MiB archive floor
ZIP_MAX_CAPTION_BYTES = 16 * 1024  # 16 KiB per paired .txt
ZIP_MAX_RECORDED_ERRORS = 50

ALLOWED_ZIP_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_IMPORT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,80}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


# ── Temp Directory & Cross-Process Locking ────────────────────────────────────


def train_import_tmp_root() -> Path:
    return (settings.data_dir / "train-import-tmp").resolve()


def _validate_import_id(import_id: str) -> str:
    if not isinstance(import_id, str) or not _IMPORT_ID_RE.fullmatch(import_id):
        raise APIError("VALIDATION_ERROR", "导入作业 ID 无效", 400)
    return import_id


def zip_import_dir(import_id: str) -> Path:
    safe_id = _validate_import_id(import_id)
    root = train_import_tmp_root()
    target = (root / safe_id).resolve()
    if not target.is_relative_to(root):
        raise APIError("VALIDATION_ERROR", "导入临时路径无效", 400)
    return target


def zip_import_chunks_dir(import_id: str) -> Path:
    return zip_import_dir(import_id) / "chunks"


def zip_import_part_path(import_id: str, chunk_idx: int) -> Path:
    if not isinstance(chunk_idx, int) or chunk_idx < 0:
        raise APIError("VALIDATION_ERROR", "分片序号无效", 422)
    chunks_dir = zip_import_chunks_dir(import_id)
    target = (chunks_dir / f"{chunk_idx}.part").resolve()
    if not target.is_relative_to(chunks_dir.resolve()):
        raise APIError("VALIDATION_ERROR", "分片路径无效", 400)
    return target


def _zip_import_lock_path(import_id: str) -> Path:
    safe_id = _validate_import_id(import_id)
    locks_dir = train_import_tmp_root() / ".locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    return locks_dir / f"{safe_id}.lock"


@contextlib.contextmanager
def zip_import_file_lock(import_id: str):
    """Cross-process exclusive lock serializing chunk commits and `complete` transitions."""
    lock_path = _zip_import_lock_path(import_id)
    with open(lock_path, "a+b") as handle:
        with file_lock(handle, blocking=True):
            yield


def cleanup_zip_import_dir(import_id: str) -> None:
    """Physically delete a single import job's temp directory and lock file safely."""
    try:
        target = zip_import_dir(import_id)
        if target.exists() and not target.is_symlink():
            shutil.rmtree(target, ignore_errors=True)
    except (APIError, OSError):
        pass
    try:
        safe_id = _validate_import_id(import_id)
        lock_file = train_import_tmp_root() / ".locks" / f"{safe_id}.lock"
        if lock_file.exists() and not lock_file.is_symlink():
            lock_file.unlink(missing_ok=True)
    except (APIError, OSError):
        pass


def compute_reserved_disk_bytes(total_bytes: int) -> int:
    return int(max(0, total_bytes) * ZIP_DISK_RESERVE_MULTIPLIER) + ZIP_DISK_RESERVE_MIN_HEADROOM


def get_free_disk_bytes(path: Path) -> int:
    target = path
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    return int(usage.free)


def check_disk_budget(
    path: Path,
    required_bytes: int,
    *,
    existing_reserved_bytes: int = 0,
    free_bytes_override: int | None = None,
) -> None:
    free_bytes = get_free_disk_bytes(path) if free_bytes_override is None else int(free_bytes_override)
    available = free_bytes - max(0, int(existing_reserved_bytes))
    if available < required_bytes:
        raise APIError(
            "INSUFFICIENT_DISK_SPACE",
            "宿主机临时磁盘可用空间不足（需预留体积 1.5× + 1 GiB 缓冲），请清理本地存储后重试",
            507,
            detail={
                "required_bytes": required_bytes,
                "available_bytes": max(0, available),
            },
        )


# ── Zero-Copy Seekable Multi-Part ZIP Reader ──────────────────────────────────


class ChunkedPartsReader(io.RawIOBase):
    """Read-only seekable binary stream concatenating ``chunks/<idx>.part`` with zero extra disk copy."""

    def __init__(self, parts: list[tuple[Path, int]]):
        self._parts = list(parts)
        self._offsets: list[tuple[int, int, Path]] = []
        cursor = 0
        for path, size in self._parts:
            self._offsets.append((cursor, cursor + size, path))
            cursor += size
        self._total_size = cursor
        self._pos = 0
        self._current_idx: int | None = None
        self._current_fh = None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._total_size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        if new_pos < 0:
            raise ValueError("Negative seek position")
        self._pos = new_pos
        return self._pos

    def _ensure_part_open(self, idx: int):
        if self._current_idx == idx and self._current_fh is not None:
            return self._current_fh
        if self._current_fh is not None:
            try:
                self._current_fh.close()
            except OSError:
                pass
            self._current_fh = None
            self._current_idx = None
        _, _, path = self._offsets[idx]
        self._current_fh = open(path, "rb")
        self._current_idx = idx
        return self._current_fh

    def _find_part_index(self, pos: int) -> int | None:
        lo, hi = 0, len(self._offsets) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            start, end, _ = self._offsets[mid]
            if pos < start:
                hi = mid - 1
            elif pos >= end:
                lo = mid + 1
            else:
                return mid
        return None

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        if self._pos >= self._total_size or size == 0:
            return b""
        remaining = (self._total_size - self._pos) if size is None or size < 0 else min(size, self._total_size - self._pos)
        out = bytearray()
        while remaining > 0 and self._pos < self._total_size:
            idx = self._find_part_index(self._pos)
            if idx is None:
                break
            start, end, _ = self._offsets[idx]
            fh = self._ensure_part_open(idx)
            fh.seek(self._pos - start)
            to_read = min(remaining, end - self._pos)
            chunk = fh.read(to_read)
            if not chunk:
                break
            out.extend(chunk)
            self._pos += len(chunk)
            remaining -= len(chunk)
        return bytes(out)

    def readinto(self, b) -> int:  # type: ignore[override]
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        if self._current_fh is not None:
            try:
                self._current_fh.close()
            except OSError:
                pass
            self._current_fh = None
            self._current_idx = None
        super().close()


# ── Anti-Zip-Bomb Inspection & Bounded Member Streaming ───────────────────────


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return mode == stat.S_IFLNK


def _validate_zip_member_path(raw_name: str) -> list[str]:
    """Validate an archive member path against traversal, absolute paths, and control chars."""
    if not raw_name or "\x00" in raw_name:
        raise APIError("ZIP_PATH_TRAVERSAL", "压缩包内包含非法空字符路径，已拒绝导入", 422)
    if raw_name.startswith("/") or raw_name.startswith("\\") or _WIN_DRIVE_RE.match(raw_name):
        raise APIError("ZIP_PATH_TRAVERSAL", f"压缩包内包含绝对路径（{raw_name[:80]}），已拒绝导入", 422)
    normalized = raw_name.replace("\\", "/")
    parts = [seg for seg in normalized.split("/") if seg != ""]
    for seg in parts:
        if seg == ".." or seg == ".":
            raise APIError("ZIP_PATH_TRAVERSAL", f"压缩包内包含路径穿越条目（{raw_name[:80]}），已拒绝导入", 422)
    return parts


def _is_ignored_zip_path(parts: list[str]) -> bool:
    for seg in parts:
        if seg == "__MACOSX" or seg.startswith("."):
            return True
    return False


def inspect_zip_archive_entries(
    zf: zipfile.ZipFile,
    *,
    max_entries: int = ZIP_MAX_ENTRIES,
    max_uncompressed_bytes: int = ZIP_MAX_UNCOMPRESSED_BYTES,
    max_compression_ratio: float = ZIP_MAX_COMPRESSION_RATIO,
) -> dict[str, Any]:
    """Inspect all ZIP entries for Zip Bomb / path traversal / symlinks and pair images with `.txt`."""
    infos = zf.infolist()
    if len(infos) > max_entries:
        raise APIError(
            "ZIP_BOMB_DETECTED",
            f"压缩包条目数 ({len(infos)}) 超过安全上限 ({max_entries})，已拒绝解包",
            422,
        )

    total_uncompressed = 0
    total_compressed = 0
    images: list[tuple[zipfile.ZipInfo, str, str, str]] = []  # (info, parent_dir, stem, ext)
    captions_exact: dict[tuple[str, str], zipfile.ZipInfo] = {}
    captions_lower: dict[tuple[str, str], zipfile.ZipInfo] = {}
    skipped_count = 0

    for info in infos:
        # Enforce symlink & path traversal checks across EVERY entry before ignoring anything.
        if _is_zip_symlink(info):
            raise APIError(
                "ZIP_SYMLINK_REJECTED",
                f"压缩包内包含符号链接条目（{info.filename[:80]}），已拒绝导入",
                422,
            )
        parts = _validate_zip_member_path(info.filename)

        file_size = max(0, int(info.file_size or 0))
        comp_size = max(0, int(info.compress_size or 0))
        total_uncompressed += file_size
        total_compressed += comp_size

        if total_uncompressed > max_uncompressed_bytes:
            raise APIError(
                "ZIP_BOMB_DETECTED",
                f"压缩包声明解压总大小超过 {max_uncompressed_bytes // (1024 * 1024 * 1024)} GiB 安全上限，已拒绝解包",
                422,
            )
        if file_size > ZIP_RATIO_CHECK_MIN_BYTES:
            ratio = file_size / max(1, comp_size)
            if comp_size == 0 or ratio > max_compression_ratio:
                raise APIError(
                    "ZIP_BOMB_DETECTED",
                    f"检测到异常高压缩比条目（{info.filename[:80]}，压缩比 {ratio:.1f}x），疑似 Zip Bomb，已拒绝解包",
                    422,
                )

        if info.is_dir() or not parts:
            continue
        if _is_ignored_zip_path(parts):
            skipped_count += 1
            continue

        filename = parts[-1]
        parent_dir = "/".join(parts[:-1])
        stem, ext = os.path.splitext(filename)
        ext_lower = ext.lower()

        if ext_lower in ALLOWED_ZIP_IMAGE_EXTS:
            images.append((info, parent_dir, stem, ext_lower))
        elif ext_lower == ".txt":
            captions_exact.setdefault((parent_dir, stem), info)
            captions_lower.setdefault((parent_dir, stem.lower()), info)
        else:
            skipped_count += 1

    if total_uncompressed > ZIP_ARCHIVE_RATIO_MIN_BYTES:
        archive_ratio = total_uncompressed / max(1, total_compressed)
        if total_compressed == 0 or archive_ratio > max_compression_ratio:
            raise APIError(
                "ZIP_BOMB_DETECTED",
                f"压缩包整体压缩比异常（{archive_ratio:.1f}x），疑似 Zip Bomb，已拒绝解包",
                422,
            )

    paired: list[dict[str, Any]] = []
    for info, parent_dir, stem, ext_lower in images:
        cap_info = captions_exact.get((parent_dir, stem)) or captions_lower.get((parent_dir, stem.lower()))
        paired.append({
            "image_info": info,
            "caption_info": cap_info,
            "filename": Path(info.filename.replace("\\", "/")).name,
            "ext": ext_lower,
        })

    return {
        "total_entries": len(infos),
        "paired_images": paired,
        "skipped_count": skipped_count,
    }


def stream_read_zip_member(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_entry_bytes: int,
    budget_state: dict[str, int],
    max_archive_bytes: int = ZIP_MAX_UNCOMPRESSED_BYTES,
    max_compression_ratio: float = ZIP_MAX_COMPRESSION_RATIO,
) -> bytes:
    """Stream-read a ZIP member with real-time byte, ratio, and archive-wide budget enforcement."""
    buf = bytearray()
    comp_size = max(0, int(info.compress_size or 0))
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(64 * 1024)
            if not chunk:
                break
            buf.extend(chunk)
            budget_state["extracted_bytes"] = budget_state.get("extracted_bytes", 0) + len(chunk)
            if budget_state["extracted_bytes"] > max_archive_bytes:
                raise APIError("ZIP_BOMB_DETECTED", "压缩包实际解压总大小超过安全上限，已中止解包", 422)
            if len(buf) > max_entry_bytes:
                raise APIError(
                    "ZIP_ENTRY_TOO_LARGE",
                    f"压缩包内文件 {info.filename[:80]} 实际体积超过 {max_entry_bytes} 字节上限",
                    422,
                )
            if len(buf) > ZIP_RATIO_CHECK_MIN_BYTES:
                ratio = len(buf) / max(1, comp_size)
                if comp_size == 0 or ratio > max_compression_ratio:
                    raise APIError(
                        "ZIP_BOMB_DETECTED",
                        f"压缩包内文件 {info.filename[:80]} 实际压缩比异常（{ratio:.1f}x），已中止解包",
                        422,
                    )
    return bytes(buf)


def verify_and_collect_zip_parts(
    import_id: str,
    received_chunks: dict[str, Any],
    expected_chunk_count: int,
    *,
    verify_sha256: bool = False,
) -> list[tuple[Path, int]]:
    """Verify all expected `.part` files exist with exact byte size (and optional SHA-256)."""
    parts: list[tuple[Path, int]] = []
    for idx in range(expected_chunk_count):
        meta = received_chunks.get(str(idx))
        if not isinstance(meta, dict):
            raise APIError("INCOMPLETE_CHUNKS", f"缺少分片 #{idx}", 422, detail={"missing_chunks": [idx]})
        expected_size = int(meta.get("size") or 0)
        expected_sha = str(meta.get("sha256") or "").lower()
        part_path = zip_import_part_path(import_id, idx)
        if not part_path.is_file() or part_path.is_symlink():
            raise APIError("INCOMPLETE_CHUNKS", f"分片文件 #{idx} 不存在，请重新上传", 422, detail={"missing_chunks": [idx]})
        actual_size = part_path.stat().st_size
        if actual_size != expected_size:
            raise APIError(
                "CHUNK_CORRUPTED",
                f"分片 #{idx} 磁盘大小不匹配（期望 {expected_size}，实际 {actual_size}）",
                422,
            )
        if verify_sha256:
            h = hashlib.sha256()
            with open(part_path, "rb") as fh:
                while True:
                    block = fh.read(256 * 1024)
                    if not block:
                        break
                    h.update(block)
            if h.hexdigest() != expected_sha:
                raise APIError("CHUNK_CORRUPTED", f"分片 #{idx} SHA-256 校验失败，文件可能已损坏", 422)
        parts.append((part_path, expected_size))
    return parts


# ── Worker Processing & Watchdog Reclaim ──────────────────────────────────────


def process_next_zip_import(
    store,
    *,
    lease_seconds: float = ZIP_IMPORT_LEASE_SECONDS,
    now_epoch: float | None = None,
    drive_factory: Callable[[str, str | None], DriveStorage | None] | None = None,
    stopping: Callable[[], bool] | None = None,
) -> dict[str, Any] | None:
    """Claim and process one queued chunked ZIP import job. Returns final job dict or None if idle."""
    from .dataset_service import (
        MAX_IMAGE_BYTES,
        DatasetService,
        _sanitize_filename,
        _write_thumb_atomic,
        dataset_thumb_path,
        extract_png_positive_prompt,
        inspect_and_prepare_image,
    )

    train_repo = TrainRepository(store)
    job = train_repo.claim_next_queued_zip_import(lease_seconds=lease_seconds, now_epoch=now_epoch)
    if job is None:
        return None

    import_id = str(job["id"])
    owner_id = str(job["owner_id"])
    dataset_id = str(job["dataset_id"])
    claim_token = str(job.get("claim_token") or "")
    expected_chunk_count = int(job.get("expected_chunk_count") or 0)
    received_chunks = job.get("received_chunks") if isinstance(job.get("received_chunks"), dict) else {}
    inherit_prompt = bool(job.get("inherit_prompt", False))

    svc = DatasetService(store, owner_id)
    processed_count = 0
    imported_count = 0
    deduped_count = 0
    skipped_count = 0
    error_count = 0
    errors: list[dict[str, Any]] = []
    total_entries = 0

    def _record_error(filename: str, code: str, message: str) -> None:
        nonlocal error_count
        error_count += 1
        if len(errors) < ZIP_MAX_RECORDED_ERRORS:
            errors.append({"filename": filename, "code": code, "message": message})

    def _summary_patch(error_message: str | None = None) -> dict[str, Any]:
        return {
            "total_entries": total_entries,
            "processed_count": processed_count,
            "imported_count": imported_count,
            "deduped_count": deduped_count,
            "skipped_count": skipped_count,
            "error_count": error_count,
            "errors": errors,
            "error_message": error_message,
        }

    storage: DriveStorage | None = None
    owns_storage = False
    reader: ChunkedPartsReader | None = None
    should_cleanup_tmp = True

    try:
        ds = train_repo.get_dataset(owner_id, dataset_id)
        if ds is None:
            return train_repo.finish_zip_import(
                import_id,
                claim_token,
                final_state="failed",
                summary_patch=_summary_patch("目标数据集不存在或已删除"),
            )

        parts = verify_and_collect_zip_parts(
            import_id,
            received_chunks,
            expected_chunk_count,
            verify_sha256=True,
        )

        reader = ChunkedPartsReader(parts)
        try:
            zf = zipfile.ZipFile(reader, "r")
        except zipfile.BadZipFile as exc:
            return train_repo.finish_zip_import(
                import_id,
                claim_token,
                final_state="failed",
                summary_patch=_summary_patch(f"无效或损坏的 ZIP 压缩包: {exc}"),
            )

        with zf:
            inspection = inspect_zip_archive_entries(zf)
            paired_images = inspection["paired_images"]
            skipped_count = int(inspection["skipped_count"] or 0)
            total_entries = len(paired_images)

            if not train_repo.renew_zip_import_lease(
                import_id,
                claim_token,
                lease_seconds=lease_seconds,
                progress_patch=_summary_patch(),
            ):
                return train_repo.get_import(owner_id, import_id)

            rgba_bg = str(ds.get("rgba_bg_color") or "#FFFFFF")
            drive_account_id = ds.get("drive_account_id")
            injected = drive_factory(owner_id, drive_account_id) if drive_factory is not None else None
            storage, owns_storage = svc._open_drive(drive_account_id, injected)
            images_folder_id = ds.get("drive_images_folder_id")

            if storage is not None and not images_folder_id:
                folder_id, images_folder_id = storage.ensure_dataset_images_folder(dataset_id)
                train_repo.update_dataset(
                    owner_id,
                    dataset_id,
                    {"drive_folder_id": folder_id, "drive_images_folder_id": images_folder_id},
                )

            budget_state: dict[str, int] = {"extracted_bytes": 0}
            last_lease_renew = time.monotonic()

            for entry in paired_images:
                if stopping is not None and stopping():
                    # Process shutting down gracefully: leave processing state for watchdog lease reclaim
                    # rather than destroying in-flight parts prematurely.
                    should_cleanup_tmp = False
                    return train_repo.get_import(owner_id, import_id)

                now_mono = time.monotonic()
                if processed_count % 5 == 0 or (now_mono - last_lease_renew) >= 15.0:
                    still_valid = train_repo.renew_zip_import_lease(
                        import_id,
                        claim_token,
                        lease_seconds=lease_seconds,
                        progress_patch=_summary_patch(),
                    )
                    last_lease_renew = now_mono
                    if not still_valid:
                        return train_repo.get_import(owner_id, import_id)

                img_info: zipfile.ZipInfo = entry["image_info"]
                cap_info: zipfile.ZipInfo | None = entry["caption_info"]
                filename = str(entry["filename"])

                try:
                    raw_bytes = stream_read_zip_member(
                        zf,
                        img_info,
                        max_entry_bytes=MAX_IMAGE_BYTES,
                        budget_state=budget_state,
                    )
                except APIError as exc:
                    if exc.code == "ZIP_BOMB_DETECTED":
                        raise
                    _record_error(filename, exc.code, exc.message)
                    processed_count += 1
                    continue

                try:
                    meta = inspect_and_prepare_image(raw_bytes, rgba_bg_color=rgba_bg)
                except APIError as exc:
                    _record_error(filename, exc.code, exc.message)
                    processed_count += 1
                    continue

                # Pre-check duplicate before uploading to Drive
                if train_repo.find_item_by_sha256(owner_id, dataset_id, meta["sha256"]) is not None:
                    deduped_count += 1
                    processed_count += 1
                    continue

                if train_repo.count_ready_items(owner_id, dataset_id) >= settings.lora_dataset_max_images:
                    _record_error(
                        filename,
                        "DATASET_MAX_IMAGES_EXCEEDED",
                        f"单个数据集最多包含 {settings.lora_dataset_max_images} 张图片",
                    )
                    processed_count += 1
                    continue

                # Pair optional same-directory same-stem .txt caption (<= 16 KiB)
                initial_caption = ""
                caption_source = "empty"
                if cap_info is not None:
                    try:
                        cap_raw = stream_read_zip_member(
                            zf,
                            cap_info,
                            max_entry_bytes=ZIP_MAX_CAPTION_BYTES,
                            budget_state=budget_state,
                        )
                        decoded = cap_raw.decode("utf-8-sig", errors="replace").strip()
                        if decoded:
                            initial_caption = decoded
                            caption_source = "zip_txt"
                    except APIError as exc:
                        if exc.code == "ZIP_BOMB_DETECTED":
                            raise
                        _record_error(
                            cap_info.filename,
                            exc.code,
                            f"配对标注文件超过 16 KiB 上限，已跳过该文本: {exc.message}",
                        )
                if not initial_caption and inherit_prompt:
                    extracted = extract_png_positive_prompt(raw_bytes)
                    if extracted:
                        initial_caption = extracted
                        caption_source = "png_metadata"

                item_id = f"tdi_{uuid.uuid4().hex[:24]}"
                safe_name = _sanitize_filename(filename, meta["ext"])
                remote_name = f"{item_id}{meta['ext']}"
                drive_file_id = f"mock_drive_{dataset_id}_{item_id}"

                if storage is not None and images_folder_id:
                    try:
                        uploaded = storage.upload_bytes_to_folder(
                            images_folder_id,
                            remote_name,
                            raw_bytes,
                            meta["mime"],
                            app_properties={
                                "studio_dataset_id": dataset_id,
                                "studio_item_id": item_id,
                                "studio_sha256": meta["sha256"],
                            },
                        )
                        drive_file_id = str(uploaded["id"])
                    except DriveError as exc:
                        _record_error(filename, "DRIVE_ERROR", str(exc))
                        processed_count += 1
                        continue

                now_iso = utc_isoformat(utcnow())
                item_data = {
                    "filename": safe_name,
                    "mime": meta["mime"],
                    "width": meta["width"],
                    "height": meta["height"],
                    "size_bytes": meta["size_bytes"],
                    "drive_file_id": drive_file_id,
                    "source_kind": "zip_import",
                    "source_account_id": None,
                    "source_asset_id": import_id,
                    "has_alpha": meta["has_alpha"],
                    "included": True,
                    "caption": initial_caption,
                    "caption_source": caption_source,
                    "caption_updated_at": now_iso if initial_caption else None,
                    "wd14_tags": [],
                    "vlm_caption": "",
                    "quality_warnings": meta["quality_warnings"],
                }

                try:
                    _created, status = train_repo.create_item_atomic(
                        owner_id,
                        dataset_id,
                        item_id=item_id,
                        sha256=meta["sha256"],
                        data=item_data,
                        max_images=settings.lora_dataset_max_images,
                    )
                except APIError as exc:
                    if storage is not None and not drive_file_id.startswith("mock_"):
                        try:
                            storage.delete_file(drive_file_id)
                        except DriveError:
                            pass
                    _record_error(filename, exc.code, exc.message)
                    processed_count += 1
                    continue

                if status == "duplicate":
                    if storage is not None and not drive_file_id.startswith("mock_"):
                        try:
                            storage.delete_file(drive_file_id)
                        except DriveError:
                            pass
                    deduped_count += 1
                    processed_count += 1
                    continue

                _write_thumb_atomic(dataset_thumb_path(owner_id, dataset_id, item_id), meta["thumb_bytes"])
                imported_count += 1
                processed_count += 1

            if imported_count > 0 and storage is not None:
                invalidate_drive_usage_cache(owner_id, drive_account_id, store=store)

        return train_repo.finish_zip_import(
            import_id,
            claim_token,
            final_state="completed",
            summary_patch=_summary_patch(),
        )
    except APIError as exc:
        log.warning("ZIP import %s rejected (%s): %s", import_id, exc.code, exc.message)
        return train_repo.finish_zip_import(
            import_id,
            claim_token,
            final_state="failed",
            summary_patch=_summary_patch(f"[{exc.code}] {exc.message}"),
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("ZIP import %s failed unexpectedly: %s", import_id, type(exc).__name__, exc_info=True)
        return train_repo.finish_zip_import(
            import_id,
            claim_token,
            final_state="failed",
            summary_patch=_summary_patch(f"异步解包失败: {type(exc).__name__}"),
        )
    finally:
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass
        if owns_storage and storage is not None:
            storage.close()
        if should_cleanup_tmp:
            cleanup_zip_import_dir(import_id)


def reclaim_stale_zip_imports(store, *, now_epoch: float | None = None) -> int:
    """Watchdog entry point: expire stale uploads and reclaim crashed processing leases."""
    train_repo = TrainRepository(store)
    reclaimed = train_repo.reclaim_stale_zip_imports(now_epoch=now_epoch)
    for row in reclaimed:
        rid = row.get("id")
        if isinstance(rid, str) and rid:
            cleanup_zip_import_dir(rid)
    return len(reclaimed)


# ── Standard Fizgig/Kohya ZIP Export + Concurrency & Spool Guard ──────────────


class _ExportSlotTracker:
    """Process-local concurrency and temp-disk reservation tracker for standard dataset ZIP exports."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_by_owner: dict[str, int] = {}
        self._active_total = 0
        self._reserved_bytes = 0

    def acquire(
        self,
        owner_id: str,
        *,
        required_disk_bytes: int,
        max_per_user: int = 1,
        max_global: int | None = None,
        free_bytes_override: int | None = None,
    ) -> Callable[[], None]:
        global_limit = max(1, int(max_global if max_global is not None else settings.lora_dataset_export_max_concurrency))
        spool_dir = Path(tempfile.gettempdir())
        with self._lock:
            owner_count = self._active_by_owner.get(owner_id, 0)
            if owner_count >= max_per_user:
                raise APIError(
                    "EXPORT_CONCURRENCY_LIMIT",
                    f"单用户同时最多允许 {max_per_user} 个数据集 ZIP 导出任务，请等待当前下载完成",
                    409,
                )
            if self._active_total >= global_limit:
                raise APIError(
                    "EXPORT_GLOBAL_CONCURRENCY_LIMIT",
                    f"系统当前并发 ZIP 导出任务已达上限（{global_limit}），请稍后重试",
                    409,
                )
            check_disk_budget(
                spool_dir,
                required_disk_bytes,
                existing_reserved_bytes=self._reserved_bytes,
                free_bytes_override=free_bytes_override,
            )
            self._active_by_owner[owner_id] = owner_count + 1
            self._active_total += 1
            self._reserved_bytes += required_disk_bytes

        released = False

        def release() -> None:
            nonlocal released
            with self._lock:
                if released:
                    return
                released = True
                curr = self._active_by_owner.get(owner_id, 0)
                if curr <= 1:
                    self._active_by_owner.pop(owner_id, None)
                else:
                    self._active_by_owner[owner_id] = curr - 1
                self._active_total = max(0, self._active_total - 1)
                self._reserved_bytes = max(0, self._reserved_bytes - required_disk_bytes)

        return release

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_total": self._active_total,
                "active_by_owner": dict(self._active_by_owner),
                "reserved_bytes": self._reserved_bytes,
            }


export_slot_tracker = _ExportSlotTracker()


def dataset_slug(name: str, dataset_id: str) -> str:
    raw = _SLUG_RE.sub("-", str(name or "").strip()).strip("-_")
    if raw:
        return raw[:48]
    return dataset_id[:32] or "dataset"


def render_fizgig_dataset_toml(
    dataset: dict[str, Any],
    *,
    image_directory: str = "./dataset",
    cache_directory: str = "./cache",
    resolution: tuple[int, int] = (1024, 1024),
) -> str:
    """Render a Fizgig & Kohya/musubi-tuner compatible ``dataset.toml``.

    Strictly emits only schema-validated keys under ``[general]`` and ``[[datasets]]``
    so Fizgig's voluptuous ``ConfigSanitizer`` validates it cleanly out of the box.
    """
    name = str(dataset.get("name") or dataset.get("id") or "dataset").replace("\n", " ").replace("\r", " ")
    ds_id = str(dataset.get("id") or "")
    arch = str(dataset.get("target_arch") or "anima")
    trigger = str(dataset.get("trigger_word") or "").replace("\n", " ").replace("\r", " ")
    keep_tokens = int(dataset.get("keep_tokens") or 0)
    esc_img_dir = image_directory.replace("\\", "/").replace('"', '\\"')
    esc_cache_dir = cache_directory.replace("\\", "/").replace('"', '\\"')
    w, h = int(resolution[0]), int(resolution[1])

    lines = [
        "# Exported by Colab GPU Studio (LoRA Training Studio)",
        f"# Dataset: {name} ({ds_id}) | target_arch: {arch} | trigger_word: {trigger or '(none)'} | keep_tokens: {keep_tokens}",
        "",
        "[general]",
        f"resolution = [{w}, {h}]",
        'caption_extension = ".txt"',
        "batch_size = 1",
        "num_repeats = 1",
        "enable_bucket = true",
        "bucket_no_upscale = true",
        "",
        "[[datasets]]",
        f'image_directory = "{esc_img_dir}"',
        f'cache_directory = "{esc_cache_dir}"',
        "",
    ]
    return "\n".join(lines)


def build_standard_dataset_zip_response(
    *,
    dataset: dict[str, Any],
    items: list[dict[str, Any]],
    owner_id: str,
    read_item_bytes: Callable[[dict[str, Any]], tuple[bytes, str]],
    free_bytes_override: int | None = None,
):
    """Build a concurrency- and disk-budget-guarded StreamingResponse with standard Fizgig/Kohya ZIP layout."""
    if not items:
        raise APIError("DATASET_EMPTY", "数据集内暂无可导出的图片", 422)

    estimated_bytes = 0
    for item in items:
        try:
            estimated_bytes += max(0, int(item.get("size_bytes") or 0))
        except (TypeError, ValueError):
            pass
        estimated_bytes += len(str(item.get("caption") or "").encode("utf-8")) + 256
    estimated_bytes += 4096

    max_export_bytes = int(settings.lora_dataset_max_export_mb) * 1024 * 1024
    if estimated_bytes > max_export_bytes:
        raise APIError(
            "EXPORT_TOO_LARGE",
            f"数据集预计导出体积超过 {settings.lora_dataset_max_export_mb} MiB 上限",
            413,
            detail={"estimated_bytes": estimated_bytes, "max_export_bytes": max_export_bytes},
        )

    required_disk_bytes = compute_reserved_disk_bytes(estimated_bytes)
    release_slot = export_slot_tracker.acquire(
        owner_id,
        required_disk_bytes=required_disk_bytes,
        free_bytes_override=free_bytes_override,
    )

    spool = open_zip_spool()
    released = False

    def cleanup_all() -> None:
        nonlocal released
        if not released:
            released = True
            try:
                spool.close()
            except Exception:
                pass
            release_slot()

    try:
        slug = dataset_slug(str(dataset.get("name") or ""), str(dataset.get("id") or "dataset"))
        toml_text = render_fizgig_dataset_toml(dataset)
        pad_width = max(4, len(str(len(items))))

        with zipfile.ZipFile(spool, "w", compression=zipfile.ZIP_STORED) as zf:
            write_zip_bytes_entry(zf, f"{slug}/dataset.toml", toml_text.encode("utf-8"))
            for idx, item in enumerate(items, start=1):
                raw_bytes, ext = read_item_bytes(item)
                norm_ext = ext if ext.startswith(".") else f".{ext}"
                if norm_ext.lower() not in ALLOWED_ZIP_IMAGE_EXTS:
                    norm_ext = ".png"
                stem = f"{idx:0{pad_width}d}"
                write_zip_bytes_entry(zf, f"{slug}/dataset/{stem}{norm_ext.lower()}", raw_bytes)
                caption_text = str(item.get("caption") or "").strip()
                write_zip_bytes_entry(zf, f"{slug}/dataset/{stem}.txt", caption_text.encode("utf-8"))

        archive_filename = build_zip_archive_filename(slug)
        return spooled_file_streaming_response(
            spool,
            filename=archive_filename,
            media_type="application/zip",
            on_close=cleanup_all,
        )
    except Exception:
        cleanup_all()
        raise
