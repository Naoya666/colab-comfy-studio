"""Private durable asset files; no executable uploads or user paths."""

import hashlib
import io
import mimetypes
import re
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from .config import settings
from .filelocks import file_lock

ALLOWED = {
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "video/mp4",
    "video/webm",
    "audio/wav",
    "audio/mpeg",
}


def asset_path(asset):
    root = (settings.data_dir / "assets").resolve()
    key = asset.get("storage_key", "")
    path = (root / key).resolve()
    if not key or not path.is_relative_to(root) or path == root:
        raise ValueError("非法素材路径")
    return path


def save_asset(store, owner_id, project_id, content, filename, source_job_id=None, metadata=None):
    if not content or len(content) > settings.max_upload_bytes:
        raise ValueError("文件为空或超过大小限制")
    name = re.sub(r"[^\w.()\-\u4e00-\u9fff ]+", "_", Path(filename).name).strip(" .")[:140] or "file.bin"
    mime = mimetypes.guess_type(name)[0]
    if mime not in ALLOWED:
        if mime != "application/json" or not (metadata or {}).get("system_smoke"):
            raise ValueError("不支持的素材类型")
        __import__("json").loads(content)  # Diagnostic JSON only from the trusted CUDA executor.
    width = height = None
    if mime.startswith("image/"):
        with Image.open(io.BytesIO(content)) as im:
            im.verify()
        with Image.open(io.BytesIO(content)) as im:
            width, height = im.size
            if Image.MIME.get(im.format) != mime:
                raise ValueError("图片扩展名与内容不符")
    elif mime == "video/mp4" and content[4:8] != b"ftyp":
        raise ValueError("MP4内容无效")
    elif mime == "video/webm" and not content.startswith(b"\x1a\x45\xdf\xa3"):
        raise ValueError("WebM内容无效")
    elif mime == "audio/wav" and not (content[:4] == b"RIFF" and content[8:12] == b"WAVE"):
        raise ValueError("WAV内容无效")
    elif mime == "audio/mpeg" and not (
        content.startswith(b"ID3") or content[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")
    ):
        raise ValueError("MP3内容无效")
    folder_seg = str(project_id).strip() if project_id else "default"
    key = f"{owner_id}/{folder_seg}/{uuid.uuid4().hex}-{name}"
    row = {
        "filename": name,
        "mime": mime,
        "storage_key": key,
        "size": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "width": width,
        "height": height,
        "favorite": False,
        "source_job_id": source_job_id,
    }
    for k, v in (metadata or {}).items():
        if k not in row and k not in {"id", "owner_id", "project_id"}:
            row[k] = v
    target = asset_path(row)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".partial")
    try:
        tmp.write_bytes(content)
        with tmp.open("rb") as verify_fh:
            actual_sha = hashlib.file_digest(verify_fh, "sha256").hexdigest()
        if actual_sha != row["sha256"]:
            raise OSError("素材落盘校验失败")
        created = store.create("assets", owner_id, row, project_id=project_id)
        try:
            tmp.replace(target)
        except BaseException:
            try:
                store.delete("assets", created["id"], owner_id)
            except Exception:
                pass
            raise
        return created
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_asset(asset):
    return asset_path(asset).read_bytes()


def delete_asset_file(asset):
    asset_path(asset).unlink(missing_ok=True)


_SAFE_ASSET_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")
_ASSET_LOCKS_GUARD = threading.Lock()
_ASSET_LOCKS: dict[tuple[str, str], tuple[threading.Lock, int]] = {}


@contextmanager
def asset_mutation_lock(owner_id: str, asset_id: str):
    """Serialize mutations to an asset's local file, offload flag, and remote ImgBed binding."""
    key = (str(owner_id or ""), str(asset_id or ""))
    with _ASSET_LOCKS_GUARD:
        entry = _ASSET_LOCKS.get(key)
        if entry is None:
            lock = threading.Lock()
            _ASSET_LOCKS[key] = (lock, 1)
        else:
            lock, refcount = entry
            _ASSET_LOCKS[key] = (lock, refcount + 1)
    try:
        with lock:
            locks_dir = (settings.data_dir / ".locks" / "assets").resolve()
            locks_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(f"{key[0]}:{key[1]}".encode("utf-8")).hexdigest()[:40]
            lock_path = locks_dir / f"{digest}.lock"
            with lock_path.open("a+") as handle:
                with file_lock(handle):
                    yield
    finally:
        with _ASSET_LOCKS_GUARD:
            entry = _ASSET_LOCKS.get(key)
            if entry is not None:
                cur_lock, refcount = entry
                if refcount <= 1:
                    _ASSET_LOCKS.pop(key, None)
                else:
                    _ASSET_LOCKS[key] = (cur_lock, refcount - 1)


def pinned_thumb_dir() -> Path:
    """Durable directory for thumbnails of locally-offloaded assets (protected from thumb_cache cleanup)."""
    root = (settings.data_dir / "asset-thumbs-pinned").resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def pinned_thumb_path(asset: dict) -> Path:
    safe_id = _SAFE_ASSET_TOKEN_RE.sub("", str(asset.get("id") or ""))[:64]
    if not safe_id:
        raise ValueError("非法素材编号")
    root = pinned_thumb_dir()
    target = (root / f"{safe_id}.webp").resolve()
    if not target.is_relative_to(root):
        raise ValueError("非法缩略图路径")
    return target


def create_pinned_thumb_from_path(asset: dict, source_path: Path) -> Path:
    """Generate and atomically persist a WebP thumbnail before removing the local original."""
    target = pinned_thumb_path(asset)
    with Image.open(source_path) as image:
        image.thumbnail((480, 480))
        buf = io.BytesIO()
        mode = "RGBA" if image.mode in {"RGBA", "LA"} else "RGB"
        image.convert(mode).save(buf, "WEBP", quality=82)
        webp = buf.getvalue()
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(webp)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def delete_pinned_thumb(asset: dict) -> None:
    try:
        target = pinned_thumb_path(asset)
    except ValueError:
        return
    target.unlink(missing_ok=True)


def native_pinned_thumb_root() -> Path:
    """Durable root for thumbnails of drive_offloaded native outputs (protected from thumb_cache cleanup)."""
    root = (settings.data_dir / "native-thumbs-pinned").resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def native_pinned_thumb_path(owner_id: str, file_id: str) -> Path:
    owner_hash = hashlib.sha256(str(owner_id or "").encode("utf-8")).hexdigest()[:20]
    file_hash = hashlib.sha256(str(file_id or "").encode("utf-8")).hexdigest()[:32]
    root = native_pinned_thumb_root()
    target = (root / owner_hash / f"{file_hash}.webp").resolve()
    if not target.is_relative_to(root):
        raise ValueError("非法原生作品缩略图路径")
    return target


def write_native_pinned_thumb_from_bytes(owner_id: str, file_id: str, image_bytes: bytes) -> Path:
    """Generate and atomically persist a 480px WebP thumbnail (quality 82) for a drive_offloaded output."""
    target = native_pinned_thumb_path(owner_id, file_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(image_bytes)) as image:
        image.thumbnail((480, 480))
        buf = io.BytesIO()
        mode = "RGBA" if image.mode in {"RGBA", "LA"} else "RGB"
        image.convert(mode).save(buf, "WEBP", quality=82)
        webp = buf.getvalue()
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(webp)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def delete_native_pinned_thumb(owner_id: str, file_id: str) -> None:
    try:
        target = native_pinned_thumb_path(owner_id, file_id)
    except ValueError:
        return
    target.unlink(missing_ok=True)


def restore_asset_image_bytes(asset: dict, content: bytes) -> dict:
    """Validate downloaded image bytes and atomically restore them to the asset's local storage_key."""
    if not content or len(content) > settings.max_upload_bytes:
        raise ValueError("图片为空或超过本地大小限制")
    try:
        with Image.open(io.BytesIO(content)) as im:
            im.verify()
        with Image.open(io.BytesIO(content)) as im:
            width, height = im.size
            detected_mime = Image.MIME.get(im.format)
    except Exception as exc:
        raise ValueError(f"拉回的文件不是有效图片：{exc}") from exc
    if not detected_mime or detected_mime not in ALLOWED or not detected_mime.startswith("image/"):
        raise ValueError(f"不支持的图片格式：{detected_mime or 'unknown'}")

    target = asset_path(asset)
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(content).hexdigest()
    tmp = target.with_suffix(target.suffix + f".{uuid.uuid4().hex}.partial")
    try:
        tmp.write_bytes(content)
        with tmp.open("rb") as verify_fh:
            actual_sha = hashlib.file_digest(verify_fh, "sha256").hexdigest()
        if actual_sha != digest:
            raise OSError("拉回图片落盘校验失败")
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    return {
        "mime": detected_mime,
        "size": len(content),
        "sha256": digest,
        "width": width,
        "height": height,
        "local_offloaded": False,
        "local_offloaded_at": None,
    }
