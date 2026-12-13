"""Private, owner-scoped temporary inputs for image reversal."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import struct
import threading
import time
import uuid
import warnings
import zlib

from sqlalchemy import select

from .config import settings
from .db import AssetRow, ReverseStageRow
from .errors import APIError
from .gpu.repository import GpuJobRow
from .image_metadata import _PNG_KEEP_CHUNKS, _PNG_SIGNATURE
from .reverse_url_fetch import MAX_IMAGE_BYTES, too_large

_TERMINAL = {"completed", "failed", "failed_final", "cancelled"}
_DECODE_SLOTS = threading.BoundedSemaphore(4)
MAX_REVERSE_IMAGE_PIXELS = 64_000_000
_TEXT_LIMIT = 512 * 1024
_IMAGE_FORMATS = ["PNG", "JPEG", "WEBP", "GIF", "BMP"]


def _png_text(kind, payload):
    keyword, separator, value = payload.partition(b"\0")
    if not separator:
        return "", ""
    if kind == b"iTXt":
        compressed, method = value[:1], value[1:2]
        fields = value[2:].split(b"\0", 2)
        if len(fields) != 3 or compressed not in {b"\0", b"\1"} or method != b"\0":
            raise ValueError("invalid PNG text")
        value = fields[2]
    else:
        compressed = b"\1" if kind == b"zTXt" else b"\0"
        if kind == b"zTXt":
            if value[:1] != b"\0":
                raise ValueError("invalid PNG compression")
            value = value[1:]
    if compressed == b"\1":
        decoder = zlib.decompressobj()
        value = decoder.decompress(value, _TEXT_LIMIT + 1)
        if not decoder.eof:
            raise ValueError("PNG text exceeds limit")
    if len(value) > _TEXT_LIMIT:
        raise ValueError("PNG text exceeds limit")
    encoding = "utf-8" if kind == b"iTXt" else "latin-1"
    return keyword.decode("latin-1"), value.decode(encoding)


def _clean_png(raw):
    """Drop text/profile chunks before Pillow sees them, even when extraction fails."""
    clean = bytearray(_PNG_SIGNATURE)
    metadata = {}
    budget = 2 * 1024 * 1024
    chunk_count = 0
    extract = True
    offset = len(_PNG_SIGNATURE)
    while offset + 12 <= len(raw):
        length, kind = struct.unpack_from(">I4s", raw, offset)
        end = offset + length + 12
        if end > len(raw):
            break
        chunk_count += 1
        if chunk_count > 2000:
            extract = False
            metadata.clear()
        if kind in _PNG_KEEP_CHUNKS and kind != b"iCCP":
            clean.extend(raw[offset:end])
        elif extract and kind in {b"tEXt", b"zTXt", b"iTXt"}:
            try:
                field, value = _png_text(kind, raw[offset + 8:end - 4])
                budget -= len(value.encode())
                if budget < 0:
                    raise ValueError("PNG metadata exceeds limit")
                if field in {"parameters", "prompt", "workflow"}:
                    metadata[field] = value
            except (ValueError, zlib.error):
                extract = False
                metadata.clear()
        offset = end
        if kind == b"IEND":
            return bytes(clean), metadata
    raise ValueError("incomplete PNG")


def _embedded_prompt(metadata):
    if metadata.get("parameters"):
        prompt = re.split(r"\n(?:Negative prompt:|Steps:)", metadata["parameters"], maxsplit=1)[0].strip()
        if prompt:
            return {"detected": True, "format": "a1111", "prompt_text": prompt[:65536]}
    for key in ("prompt", "workflow"):
        try:
            graph = json.loads(metadata.get(key, "null"))
        except (ValueError, RecursionError):
            continue
        if not isinstance(graph, dict):
            continue
        candidates = []
        for node in graph.values():
            if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
                continue
            meta = node.get("_meta")
            title = str(meta.get("title", "")) if isinstance(meta, dict) else ""
            negative = "negative" in title.lower()
            for field in ("positive", "positive_prompt", "prompt", "text", "text_g", "text_l"):
                value = node["inputs"].get(field)
                if isinstance(value, str) and value.strip() and not negative:
                    rank = 0 if field.startswith("positive") or "positive" in title.lower() else 1
                    candidates.append((rank, value.strip()))
        for node in graph.get("nodes", []) if isinstance(graph.get("nodes"), list) else []:
            if not isinstance(node, dict):
                continue
            title = str(node.get("title") or "").lower()
            widgets = node.get("widgets_values")
            if ("negative" not in title and (str(node.get("type", "")).startswith("CLIPTextEncode") or
                    "positive" in title) and isinstance(widgets, list) and widgets and isinstance(widgets[0], str)):
                candidates.append((0 if "positive" in title else 1, widgets[0].strip()))
        if candidates:
            value = min(candidates, key=lambda item: item[0])[1]
            if value:
                return {"detected": True, "format": "comfyui", "prompt_text": value[:65536]}
    return {"detected": False}


def prepare_image(data):
    if len(data) > MAX_IMAGE_BYTES:
        raise too_large()
    if not _DECODE_SLOTS.acquire(timeout=5):
        raise APIError("REVERSE_STAGE_BUSY", "图片解码繁忙，请稍后再试", 429)
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        metadata = {}
        if data.startswith(_PNG_SIGNATURE):
            data, metadata = _clean_png(data)
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=_IMAGE_FORMATS) as image:
                width, height = image.size
                if max(width, height) > 16384 or width * height > MAX_REVERSE_IMAGE_PIXELS:
                    raise APIError("REVERSE_IMAGE_TOO_MANY_PIXELS", "图片超过 6400 万像素或单边 16384 像素", 400)
                if image.getexif().get(274) in {5, 6, 7, 8}:
                    width, height = height, width
                image.thumbnail((1344, 1344), Image.Resampling.LANCZOS)
                image = ImageOps.exif_transpose(image)
                image = image.convert("RGBA")
                flattened = Image.new("RGB", image.size, "white")
                flattened.paste(image, mask=image.getchannel("A"))
                out = io.BytesIO()
                flattened.save(out, "JPEG", quality=90)
                flattened.thumbnail((400, 400), Image.Resampling.LANCZOS)
                thumbnail = io.BytesIO()
                flattened.save(thumbnail, "WEBP", quality=80)
        return out.getvalue(), thumbnail.getvalue(), width, height, _embedded_prompt(metadata)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise APIError("REVERSE_IMAGE_TOO_MANY_PIXELS", "图片超过像素上限", 400) from exc
    except (ValueError, OSError, SyntaxError, EOFError, UnidentifiedImageError) as exc:
        raise APIError("REVERSE_IMAGE_INVALID", "请选择可读取的 PNG、JPEG、WebP、GIF 或 BMP 图片", 400) from exc
    finally:
        _DECODE_SLOTS.release()


def _root():
    return settings.data_dir.resolve() / "tmp" / "reverse_stage"


def _path(owner, stage_id):
    return _root() / hashlib.sha256(owner.encode()).hexdigest() / f"{uuid.UUID(stage_id)}.jpg"


def _thumb_stage_path(owner, stage_id):
    return _root() / hashlib.sha256(owner.encode()).hexdigest() / f"{uuid.UUID(stage_id)}.thumb.webp"


def _thumb_root():
    return settings.data_dir.resolve() / "reverse-thumbs"


def job_thumbnail_path(owner, job_id):
    root = _thumb_root()
    target = (root / hashlib.sha256(owner.encode()).hexdigest() / f"{uuid.UUID(job_id)}.webp").resolve()
    if not target.is_relative_to(root):
        raise ValueError("invalid reverse thumbnail path")
    return target


def _write_private_atomic(target, data):
    target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    tmp = target.with_name(f"{target.stem}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(data)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def persist_job_thumbnail(owner, job_id, stage_id):
    stage_thumb = _thumb_stage_path(owner, stage_id)
    if stage_thumb.is_file() and not stage_thumb.is_symlink():
        thumb_bytes = stage_thumb.read_bytes()
    else:
        from PIL import Image

        raw_jpg = _path(owner, stage_id).read_bytes()
        with Image.open(io.BytesIO(raw_jpg)) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((400, 400), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, "WEBP", quality=80)
            thumb_bytes = buf.getvalue()
    target = job_thumbnail_path(owner, job_id)
    _write_private_atomic(target, thumb_bytes)
    return target


def delete_job_thumbnail(owner, job_id) -> bool:
    try:
        target = job_thumbnail_path(owner, job_id)
    except ValueError:
        return False
    try:
        target.unlink()
        return True
    except FileNotFoundError:
        return False


def read_job_thumbnail(owner, job_id) -> bytes | None:
    try:
        target = job_thumbnail_path(owner, job_id)
    except ValueError:
        return None
    try:
        if target.is_symlink() or not target.is_file():
            return None
        return target.read_bytes()
    except FileNotFoundError:
        return None


def stage_image(store, owner, source_kind, data, *, host=None, asset_id=None):
    image, thumbnail, width, height, embedded = prepare_image(data)
    stage_id = str(uuid.uuid4())
    path = _path(owner, stage_id)
    thumb_path = _thumb_stage_path(owner, stage_id)
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    now = time.time()
    expires = now + 1800
    try:
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(image)
        with os.fdopen(os.open(thumb_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(thumbnail)
        store.create("reverse_stages", owner, {
            "source_kind": source_kind, "source_host": host, "source_asset_id": asset_id,
            "orig_width": width, "orig_height": height, "file_path": str(path),
            "state": "staged", "bound_job_id": None, "created_epoch": now, "expires_at": expires,
        }, record_id=stage_id)
    except BaseException:
        path.unlink(missing_ok=True)
        thumb_path.unlink(missing_ok=True)
        raise
    return {
        "staged_image_id": stage_id, "orig_width": width, "orig_height": height,
        "expires_at": expires, "embedded_prompt": embedded,
        "thumbnail": "data:image/webp;base64," + base64.b64encode(thumbnail).decode(),
    }


def _row(session, owner, stage_id):
    return session.scalar(select(ReverseStageRow).where(
        ReverseStageRow.id == stage_id, ReverseStageRow.owner_id == owner,
    ).with_for_update())


def _require_staged(row, owner, stage_id):
    if (row is None or row.state != "staged" or row.data.get("bound_job_id") or
            float(row.data["expires_at"]) <= time.time() or not _path(owner, stage_id).is_file()):
        raise APIError("REVERSE_STAGE_EXPIRED", "图片已过期或已提交，请重新选择图片", 410)


def bind_stage(session, job, stage_id):
    row = _row(session, job.owner_id, stage_id)
    _require_staged(row, job.owner_id, stage_id)
    if (asset_id := row.data.get("source_asset_id")) and not str(asset_id).startswith("native:"):
        asset = session.get(AssetRow, asset_id, with_for_update=True)
        try:
            from .storage import asset_path

            readable = asset is not None and asset.owner_id == job.owner_id and asset_path(asset.data).is_file()
        except (ValueError, OSError):
            readable = False
        if not readable:
            raise APIError("REVERSE_ASSET_UNAVAILABLE", "所选原图已无法读取，请重新选择图片", 410)
    row.state = "bound"
    row.data = {**row.data, "state": "bound", "bound_job_id": job.id, "bound_expires_at": time.time() + 86400}
    job.data = {**job.data, "reverse_request": {
        **job.data["reverse_request"],
        "source_summary": {key: row.data.get(key) for key in ("source_kind", "source_host", "orig_width", "orig_height")}
        | {"retained": False, "has_thumbnail": False},
    }}


def unbind_stage(session, owner, stage_id, job_id):
    """Restore a bound stage back to staged state when job startup fails before execution."""
    row = _row(session, owner, stage_id)
    if row is None or row.state != "bound" or row.data.get("bound_job_id") != job_id:
        return
    cleaned = {k: v for k, v in row.data.items() if k not in {"bound_job_id", "bound_expires_at"}}
    cleaned["state"] = "staged"
    row.state = "staged"
    row.data = cleaned


def delete_stage(store, owner, stage_id, *, job_id=None):
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        row = _row(session, owner, stage_id)
        if row is None or row.state == "deleted":
            return
        if row.data.get("bound_job_id") != job_id:
            raise APIError("REVERSE_STAGE_BOUND", "图片已绑定任务", 409)
        _delete_row(row)


def _delete_row(row):
    _path(row.owner_id, row.id).unlink(missing_ok=True)
    _thumb_stage_path(row.owner_id, row.id).unlink(missing_ok=True)
    row.state = "deleted"
    row.data = {**row.data, "state": "deleted", "file_path": None}


def read_job_image(store, job):
    stage_id = job["reverse_stage_id"]
    row = store.get("reverse_stages", stage_id, job["owner_id"])
    if not row or row.get("state") != "bound" or row.get("bound_job_id") != job["id"]:
        raise APIError("REVERSE_STAGE_EXPIRED", "反推图片已失效", 410)
    bound_expires_at = row.get("bound_expires_at")
    if bound_expires_at is not None and float(bound_expires_at) <= time.time():
        raise APIError("REVERSE_STAGE_EXPIRED", "反推图片已失效", 410)
    try:
        return _path(job["owner_id"], stage_id).read_bytes()
    except FileNotFoundError as exc:
        raise APIError("REVERSE_STAGE_EXPIRED", "反推图片已失效", 410) from exc


def _keep_stage_for_allocation_retry(job, now: float) -> bool:
    if job is None or job.state not in {"cleaning_up", "cleanup_pending"}:
        return False
    data = job.data if isinstance(job.data, dict) else {}
    queue_deadline = data.get("reverse_queue_deadline")
    if queue_deadline is not None and float(queue_deadline) <= now:
        return False
    final_state = data.get("cleanup_final_state") or data.get("requested_outcome") or "failed"
    if final_state != "failed" or data.get("recovery_plan_id"):
        return False
    if bool((data.get("reverse_request") or {}).get("borrowed_native")):
        return False
    from .gpu import allocation_retry

    job_view = {**data, "id": job.id, "owner_id": job.owner_id, "state": job.state}
    if not allocation_retry.is_retry_eligible_job(job_view):
        return False
    err_code = data.get("error_code")
    err_msg = data.get("error_message")
    err_details = data.get("error_details")
    if err_code is not None or err_msg is not None or err_details is not None:
        err_kind = allocation_retry.classify_allocation_error(err_code, err_msg, err_details)
        if err_kind == "global_fatal":
            return False
        if err_kind == "account_fatal" and not allocation_retry.is_auto_account_job(job_view):
            return False
    return True


def sweep_stages(store, now=None):
    now = time.time() if now is None else now
    with store.db_lock(), store.Session() as session:
        items = session.execute(select(ReverseStageRow.owner_id, ReverseStageRow.id).where(
            ReverseStageRow.state.in_({"staged", "bound"}),
        )).all()
    for owner, stage_id in items:
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            row = _row(session, owner, stage_id)
            if row is None or row.state == "deleted":
                continue
            if row.state == "staged":
                if row.data["expires_at"] <= now:
                    _delete_row(row)
                continue
            bound_expires_at = row.data.get("bound_expires_at")
            if bound_expires_at is not None and float(bound_expires_at) <= now:
                _delete_row(row)
                continue
            job = session.get(GpuJobRow, row.data.get("bound_job_id"), with_for_update=True)
            if not job or job.state in _TERMINAL:
                _delete_row(row)
            elif job.state in {"cleaning_up", "cleanup_pending"} and not _keep_stage_for_allocation_retry(job, now):
                _delete_row(row)
            # Scheduler owns the transition and releases a native fence for timed-out jobs.
    for path in _root().glob("*/*"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            mtime = path.stat().st_mtime
            name = path.name
            if name.endswith(".tmp"):
                if mtime < now - 600:
                    path.unlink(missing_ok=True)
                continue
            if name.endswith(".thumb.webp"):
                stage_id = name[:-len(".thumb.webp")]
            elif name.endswith(".jpg"):
                stage_id = path.stem
            else:
                continue
            if mtime >= now - 1800:
                continue
            with store.db_lock(), store.Session() as session:
                if session.get(ReverseStageRow, stage_id) is None:
                    path.unlink(missing_ok=True)
        except (FileNotFoundError, OSError):
            continue
    for path in _thumb_root().glob("*/*"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            mtime = path.stat().st_mtime
            name = path.name
            if name.endswith(".tmp"):
                if mtime < now - 600:
                    path.unlink(missing_ok=True)
                continue
            if not name.endswith(".webp"):
                continue
            if mtime >= now - 600:
                continue
            with store.db_lock(), store.Session() as session:
                job = session.get(GpuJobRow, path.stem)
                if job is None or (isinstance(job.data, dict) and job.data.get("history_cleared_at") is not None):
                    path.unlink(missing_ok=True)
        except (FileNotFoundError, OSError):
            continue
