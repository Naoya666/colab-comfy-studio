"""Owner-scoped LLM image preprocessing, staging, EXIF stripping, thumbnails, and payload budgeting."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import threading
import time
import uuid
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from .config import settings
from .db import LlmGenerationRow, LlmStageRow
from .errors import APIError

if TYPE_CHECKING:
    from PIL import Image

MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MiB raw upload limit
MAX_IMAGE_PIXELS = 64_000_000  # 64 MP hard ceiling
MAX_IMAGE_EDGE = 16384
MAX_PAYLOAD_BYTES = 12 * 1024 * 1024  # 12 MiB full serialized messages budget
STAGE_UNBOUND_TTL_SECONDS = 1800  # 30 minutes
STAGE_BOUND_TTL_SECONDS = 3600  # 1 hour safety fallback
REVERSE_MAX_EDGE = 1344

_DECODE_SLOTS = threading.BoundedSemaphore(4)
_IMAGE_FORMATS = ["PNG", "JPEG", "WEBP", "GIF", "BMP"]
_STAGE_ID_RE = re.compile(r"^llms_[a-f0-9]{16,32}$")
_GEN_ID_RE = re.compile(r"^llmg_[a-f0-9]{16,32}$")
_TERMINAL_GEN_STATES = frozenset({"completed", "cancelled", "failed"})


def _owner_hash(owner_id: str) -> str:
    return hashlib.sha256(owner_id.encode("utf-8")).hexdigest()


def llm_stage_root() -> Path:
    return settings.data_dir.resolve() / "llm-stage"


def llm_thumbs_root() -> Path:
    return settings.data_dir.resolve() / "llm-thumbs"


def _validate_stage_id(stage_id: str) -> str:
    sid = str(stage_id or "").strip()
    if not _STAGE_ID_RE.fullmatch(sid):
        raise APIError("LLM_STAGE_INVALID", "暂存图片 ID 无效", 400)
    return sid


def _stage_bin_path(owner_id: str, stage_id: str) -> Path:
    sid = _validate_stage_id(stage_id)
    root = llm_stage_root()
    target = (root / _owner_hash(owner_id) / f"{sid}.bin").resolve()
    if not target.is_relative_to(root):
        raise ValueError("invalid llm stage path")
    return target


def _stage_thumb_path(owner_id: str, stage_id: str) -> Path:
    sid = _validate_stage_id(stage_id)
    root = llm_stage_root()
    target = (root / _owner_hash(owner_id) / f"{sid}.thumb.webp").resolve()
    if not target.is_relative_to(root):
        raise ValueError("invalid llm stage thumb path")
    return target


def generation_thumb_path(owner_id: str, generation_id: str, index: int) -> Path:
    gid = str(generation_id or "").strip()
    if not _GEN_ID_RE.fullmatch(gid) or not isinstance(index, int) or index < 0 or index > 16:
        raise ValueError("invalid generation thumbnail identifier")
    root = llm_thumbs_root()
    target = (root / _owner_hash(owner_id) / f"{gid}_{index}.webp").resolve()
    if not target.is_relative_to(root):
        raise ValueError("invalid generation thumbnail path")
    return target


def _write_private_atomic(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    tmp = target.with_name(f"{target.stem}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
            handle.write(data)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _decode_clean_rgb(raw_bytes: bytes, *, max_edge: int | None = None) -> tuple[Image.Image, int, int]:
    """Decode an image with 64MP/16384px hard caps, strip EXIF, flatten alpha to white RGB."""
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise APIError("LLM_IMAGE_TOO_LARGE", "单张图片不能超过 20 MiB", 413)
    if not _DECODE_SLOTS.acquire(timeout=5):
        raise APIError("LLM_IMAGE_DECODE_BUSY", "图片解码繁忙，请稍后再试", 429)
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes), formats=_IMAGE_FORMATS) as img:
                orig_w, orig_h = img.size
                if max(orig_w, orig_h) > MAX_IMAGE_EDGE or orig_w * orig_h > MAX_IMAGE_PIXELS:
                    raise APIError(
                        "LLM_IMAGE_TOO_MANY_PIXELS",
                        "图片超过 6400 万像素或单边 16384 像素上限",
                        400,
                    )
                if img.getexif().get(274) in {5, 6, 7, 8}:
                    orig_w, orig_h = orig_h, orig_w
                img = ImageOps.exif_transpose(img)
                if max_edge and max_edge > 0 and max(img.size) > max_edge:
                    img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                rgba = img.convert("RGBA")
                flattened = Image.new("RGB", rgba.size, "white")
                flattened.paste(rgba, mask=rgba.getchannel("A"))
                return flattened, orig_w, orig_h
    except APIError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise APIError("LLM_IMAGE_TOO_MANY_PIXELS", "图片超过安全像素上限", 400) from exc
    except (ValueError, OSError, SyntaxError, EOFError, UnidentifiedImageError) as exc:
        raise APIError("LLM_IMAGE_INVALID", "请提供有效的 PNG、JPEG、WebP、GIF 或 BMP 图片", 400) from exc
    finally:
        _DECODE_SLOTS.release()


def prepare_staged_image_bytes(raw_bytes: bytes, *, stage_max_edge: int = 2048) -> dict[str, Any]:
    """Sanitize uploaded image for llm-stage/ (EXIF-free JPEG + 400px WebP thumb)."""
    cap = stage_max_edge if stage_max_edge and stage_max_edge > 0 else None
    rgb, orig_w, orig_h = _decode_clean_rgb(raw_bytes, max_edge=cap)
    bin_buf = io.BytesIO()
    rgb.save(bin_buf, "JPEG", quality=92)
    staged_w, staged_h = rgb.size

    from PIL import Image

    thumb_img = rgb.copy()
    thumb_img.thumbnail((400, 400), Image.Resampling.LANCZOS)
    thumb_buf = io.BytesIO()
    thumb_img.save(thumb_buf, "WEBP", quality=80)

    return {
        "image_bytes": bin_buf.getvalue(),
        "thumb_bytes": thumb_buf.getvalue(),
        "orig_width": orig_w,
        "orig_height": orig_h,
        "width": staged_w,
        "height": staged_h,
        "mime": "image/jpeg",
    }


def make_thumb_bytes(raw_bytes: bytes) -> bytes:
    rgb, _, _ = _decode_clean_rgb(raw_bytes, max_edge=400)
    buf = io.BytesIO()
    rgb.save(buf, "WEBP", quality=80)
    return buf.getvalue()


def encode_image_for_llm(
    raw_bytes: bytes,
    *,
    max_edge: int = 1536,
    jpeg_quality: int = 85,
    cap_edge: int | None = None,
) -> tuple[str, int, int]:
    """Encode an image into an EXIF-free JPEG data URL respecting max_edge and quality."""
    effective_edge: int | None
    if cap_edge is not None and cap_edge > 0:
        effective_edge = min(max_edge, cap_edge) if (max_edge and max_edge > 0) else cap_edge
    else:
        effective_edge = max_edge if (max_edge and max_edge > 0) else None
    quality = max(60, min(95, int(jpeg_quality)))
    rgb, _, _ = _decode_clean_rgb(raw_bytes, max_edge=effective_edge)
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    w, h = rgb.size
    return f"data:image/jpeg;base64,{encoded}", w, h


def enforce_payload_budget(messages: list[dict[str, Any]]) -> int:
    """Verify total serialized messages JSON does not exceed 12 MiB."""
    size = len(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if size > MAX_PAYLOAD_BYTES:
        raise APIError(
            "LLM_PAYLOAD_TOO_LARGE",
            f"附带图片与提示词总请求体积（{size / (1024 * 1024):.1f} MiB）超过 12 MiB 上限，请减少附图张数或调低图片长边上限",
            413,
        )
    return size


# ---------------------------------------------------------------------------
# llm-stage/ lifecycle (transaction-safe binding + deletion)
# ---------------------------------------------------------------------------


def stage_llm_image(
    store,
    owner_id: str,
    raw_bytes: bytes,
    *,
    stage_max_edge: int = 2048,
) -> dict[str, Any]:
    prepared = prepare_staged_image_bytes(raw_bytes, stage_max_edge=stage_max_edge)
    stage_id = f"llms_{uuid.uuid4().hex[:24]}"
    bin_path = _stage_bin_path(owner_id, stage_id)
    thumb_path = _stage_thumb_path(owner_id, stage_id)
    now = time.time()
    expires_at = now + STAGE_UNBOUND_TTL_SECONDS
    try:
        _write_private_atomic(bin_path, prepared["image_bytes"])
        _write_private_atomic(thumb_path, prepared["thumb_bytes"])
        store.create(
            "llm_stages",
            owner_id,
            {
                "state": "staged",
                "bound_generation_id": None,
                "bound_expires_at": None,
                "expires_at": expires_at,
                "orig_width": prepared["orig_width"],
                "orig_height": prepared["orig_height"],
                "width": prepared["width"],
                "height": prepared["height"],
                "mime": prepared["mime"],
                "size_bytes": len(prepared["image_bytes"]),
            },
            record_id=stage_id,
        )
    except BaseException:
        bin_path.unlink(missing_ok=True)
        thumb_path.unlink(missing_ok=True)
        raise

    return {
        "stage_id": stage_id,
        "width": prepared["width"],
        "height": prepared["height"],
        "orig_width": prepared["orig_width"],
        "orig_height": prepared["orig_height"],
        "size_bytes": len(prepared["image_bytes"]),
        "expires_at": expires_at,
        "thumbnail": "data:image/webp;base64," + base64.b64encode(prepared["thumb_bytes"]).decode("ascii"),
    }


def _locked_stage_row(session, owner_id: str, stage_id: str) -> LlmStageRow | None:
    return session.scalar(
        select(LlmStageRow)
        .where(LlmStageRow.id == stage_id, LlmStageRow.owner_id == owner_id)
        .with_for_update()
    )


def bind_llm_stages(
    session,
    owner_id: str,
    generation_id: str,
    stage_ids: list[str],
    *,
    now: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Atomically verify and bind all stage_ids to generation_id inside the caller's DB transaction."""
    current = time.time() if now is None else now
    bound_meta: dict[str, dict[str, Any]] = {}
    unique_ids = list(dict.fromkeys(stage_ids))
    for stage_id in unique_ids:
        _validate_stage_id(stage_id)
        row = _locked_stage_row(session, owner_id, stage_id)
        if (
            row is None
            or row.state != "staged"
            or row.data.get("bound_generation_id")
            or float(row.data.get("expires_at") or 0) <= current
            or not _stage_bin_path(owner_id, stage_id).is_file()
        ):
            raise APIError("LLM_STAGE_EXPIRED", "临时附图已过期、已使用或不存在，请重新添加图片", 410)
        row.state = "bound"
        row.data = {
            **(row.data or {}),
            "state": "bound",
            "bound_generation_id": generation_id,
            "bound_expires_at": current + STAGE_BOUND_TTL_SECONDS,
        }
        bound_meta[stage_id] = dict(row.data)
    return bound_meta


def unbind_llm_stages(session, owner_id: str, generation_id: str, stage_ids: list[str]) -> None:
    """Restore bound stages to staged if background launch fails before execution."""
    for stage_id in dict.fromkeys(stage_ids):
        if not _STAGE_ID_RE.fullmatch(str(stage_id or "")):
            continue
        row = _locked_stage_row(session, owner_id, stage_id)
        if row is None or row.state != "bound" or row.data.get("bound_generation_id") != generation_id:
            continue
        cleaned = dict(row.data or {})
        cleaned["state"] = "staged"
        cleaned["bound_generation_id"] = None
        cleaned["bound_expires_at"] = None
        row.state = "staged"
        row.data = cleaned


def _delete_stage_row(row: LlmStageRow) -> None:
    try:
        _stage_bin_path(row.owner_id, row.id).unlink(missing_ok=True)
        _stage_thumb_path(row.owner_id, row.id).unlink(missing_ok=True)
    except Exception:
        pass
    row.state = "deleted"
    row.data = {**(row.data or {}), "state": "deleted"}


def delete_llm_stage(store, owner_id: str, stage_id: str, *, generation_id: str | None = None) -> None:
    sid = _validate_stage_id(stage_id)
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        row = _locked_stage_row(session, owner_id, sid)
        if row is None or row.state == "deleted":
            return
        bound_to = (row.data or {}).get("bound_generation_id")
        if bound_to != generation_id:
            raise APIError("LLM_STAGE_BOUND", "临时附图已绑定到生成任务，无法直接删除", 409)
        _delete_stage_row(row)


def read_bound_stage_bytes(store, owner_id: str, stage_id: str, generation_id: str) -> tuple[bytes, bytes | None]:
    sid = _validate_stage_id(stage_id)
    row = store.get("llm_stages", sid, owner_id)
    if not row or row.get("state") != "bound" or row.get("bound_generation_id") != generation_id:
        raise APIError("LLM_STAGE_EXPIRED", "临时附图已失效或已清理", 410)
    bound_exp = row.get("bound_expires_at")
    if bound_exp is not None and float(bound_exp) <= time.time():
        raise APIError("LLM_STAGE_EXPIRED", "临时附图已过期", 410)
    bin_path = _stage_bin_path(owner_id, sid)
    thumb_path = _stage_thumb_path(owner_id, sid)
    try:
        img_bytes = bin_path.read_bytes()
    except FileNotFoundError as exc:
        raise APIError("LLM_STAGE_EXPIRED", "临时附图文件不存在", 410) from exc
    thumb_bytes = thumb_path.read_bytes() if thumb_path.is_file() and not thumb_path.is_symlink() else None
    return img_bytes, thumb_bytes


def persist_generation_thumb(owner_id: str, generation_id: str, index: int, thumb_bytes: bytes) -> str:
    target = generation_thumb_path(owner_id, generation_id, index)
    _write_private_atomic(target, thumb_bytes)
    return f"llm-thumbs/{_owner_hash(owner_id)}/{generation_id}_{index}.webp"


def read_generation_thumb(owner_id: str, generation_id: str, index: int) -> bytes | None:
    try:
        target = generation_thumb_path(owner_id, generation_id, index)
    except ValueError:
        return None
    try:
        if target.is_symlink() or not target.is_file():
            return None
        return target.read_bytes()
    except OSError:
        return None


def delete_generation_thumbs(owner_id: str, generation_id: str) -> int:
    gid = str(generation_id or "").strip()
    if not _GEN_ID_RE.fullmatch(gid):
        return 0
    owner_dir = llm_thumbs_root() / _owner_hash(owner_id)
    if not owner_dir.is_dir() or owner_dir.is_symlink():
        return 0
    removed = 0
    for fp in owner_dir.glob(f"{gid}_*.webp"):
        try:
            if not fp.is_symlink():
                fp.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    return removed


def sweep_llm_stages(store, now: float | None = None) -> int:
    """Clean expired unbound/bound llm_stages and orphaned llm-stage/ files."""
    current = time.time() if now is None else now
    cleaned = 0
    with store.db_lock(), store.Session() as session:
        rows = session.execute(
            select(LlmStageRow.owner_id, LlmStageRow.id).where(LlmStageRow.state.in_({"staged", "bound"}))
        ).all()

    for owner_id, stage_id in rows:
        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            row = _locked_stage_row(session, owner_id, stage_id)
            if row is None or row.state == "deleted":
                continue
            if row.state == "staged":
                if float((row.data or {}).get("expires_at") or 0) <= current:
                    _delete_stage_row(row)
                    cleaned += 1
                continue
            bound_exp = (row.data or {}).get("bound_expires_at")
            if bound_exp is not None and float(bound_exp) <= current:
                _delete_stage_row(row)
                cleaned += 1
                continue
            gen_id = (row.data or {}).get("bound_generation_id")
            gen = session.get(LlmGenerationRow, gen_id) if gen_id else None
            if gen is None or gen.state in _TERMINAL_GEN_STATES:
                _delete_stage_row(row)
                cleaned += 1

    root = llm_stage_root()
    if root.is_dir() and not root.is_symlink():
        for path in root.glob("*/*"):
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                mtime = path.stat().st_mtime
                name = path.name
                if name.endswith(".tmp"):
                    if mtime < current - 600:
                        path.unlink(missing_ok=True)
                        cleaned += 1
                    continue
                if name.endswith(".thumb.webp"):
                    sid = name[: -len(".thumb.webp")]
                elif name.endswith(".bin"):
                    sid = path.stem
                else:
                    continue
                if mtime >= current - STAGE_UNBOUND_TTL_SECONDS:
                    continue
                with store.db_lock(), store.Session() as session:
                    stage_row = session.get(LlmStageRow, sid)
                    if stage_row is None or stage_row.state == "deleted":
                        path.unlink(missing_ok=True)
                        cleaned += 1
            except OSError:
                continue
    return cleaned
