"""LoRA Training Studio dataset management, image standardization, and gallery import service."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

from PIL import Image, ImageOps

from app.common import APIError
from app.config import settings
from app.db import utc_isoformat, utcnow

from .accounts import AccountService
from .compute import GpuConfig
from .drive import DriveError, DriveStorage
from .drive_usage import invalidate_drive_usage_cache
from .model_library import ModelLibrary
from .native_outputs import (
    download_native_output_item_bytes,
    resolve_output_items,
)
from .repository import Repository
from .train_repository import (
    TrainRepository,
    compute_tag_frequencies,
    split_caption_tags,
)

log = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 32 * 1024 * 1024  # 32 MiB
MAX_IMAGE_PIXELS = 64_000_000  # 64 MP
THUMB_MAX_DIM = 400
THUMB_WEBP_QUALITY = 82
CROSS_ACCOUNT_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB
MAX_GALLERY_BATCH_SIZE = 100

ALLOWED_TARGET_ARCHES = frozenset({"anima", "krea2", "moss", "other"})
ALLOWED_CONCEPT_TYPES = frozenset({"style", "character", "concept", "general"})
ALLOWED_BG_COLORS = frozenset({"#FFFFFF", "#000000"})
STATIC_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/webp"})
FORMAT_TO_MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
FORMAT_TO_EXT = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}

_GALLERY_LOCKS_GUARD = threading.Lock()
_GALLERY_LOCKS: dict[str, threading.Lock] = {}

_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+")


def _gallery_import_lock(owner_id: str) -> threading.Lock:
    with _GALLERY_LOCKS_GUARD:
        lock = _GALLERY_LOCKS.get(owner_id)
        if lock is None:
            lock = threading.Lock()
            _GALLERY_LOCKS[owner_id] = lock
        return lock


def _owner_thumb_hash(owner_id: str) -> str:
    return hashlib.sha256(owner_id.encode("utf-8")).hexdigest()[:24]


def dataset_thumb_dir(owner_id: str, dataset_id: str) -> Path:
    root = (settings.data_dir / "dataset-thumbs").resolve()
    target = (root / _owner_thumb_hash(owner_id) / dataset_id).resolve()
    if not target.is_relative_to(root):
        raise APIError("VALIDATION_ERROR", "缩略图路径无效", 400)
    return target


def dataset_thumb_path(owner_id: str, dataset_id: str, item_id: str) -> Path:
    base = dataset_thumb_dir(owner_id, dataset_id)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", item_id or ""):
        raise APIError("VALIDATION_ERROR", "条目 ID 无效", 400)
    target = (base / f"{item_id}.webp").resolve()
    if not target.is_relative_to(base):
        raise APIError("VALIDATION_ERROR", "缩略图路径无效", 400)
    return target


def _write_thumb_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _delete_thumb_file(owner_id: str, dataset_id: str, item_id: str) -> None:
    try:
        path = dataset_thumb_path(owner_id, dataset_id, item_id)
        if path.exists() and not path.is_symlink():
            path.unlink()
    except OSError:
        pass


def _delete_dataset_thumb_dir(owner_id: str, dataset_id: str) -> None:
    try:
        folder = dataset_thumb_dir(owner_id, dataset_id)
        if folder.exists() and folder.is_dir() and not folder.is_symlink():
            shutil.rmtree(folder, ignore_errors=True)
    except OSError:
        pass


def _sanitize_filename(name: str | None, fallback_ext: str) -> str:
    raw = Path(str(name or "").replace("\\", "/")).name.strip()
    if not raw or raw in {".", ".."}:
        raw = f"image{fallback_ext}"
    cleaned = _FILENAME_SAFE_RE.sub("_", raw).strip("._")
    if not cleaned:
        cleaned = f"image{fallback_ext}"
    stem, ext = os.path.splitext(cleaned)
    ext_lower = ext.lower()
    if ext_lower not in {".png", ".jpg", ".jpeg", ".webp"}:
        ext_lower = fallback_ext
    return f"{stem[:96]}{ext_lower}"


def _parse_hex_rgb(color: str) -> tuple[int, int, int]:
    norm = (color or "#FFFFFF").strip().upper()
    if norm == "#000000":
        return (0, 0, 0)
    return (255, 255, 255)


def extract_png_positive_prompt(raw: bytes) -> str:
    """Best-effort extraction of positive prompt text from PNG metadata (ComfyUI or A1111)."""
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ""
    try:
        with Image.open(io.BytesIO(raw)) as img:
            info = dict(img.info or {})
    except Exception:
        return ""

    # 1. A1111 parameters text
    params_text = info.get("parameters")
    if isinstance(params_text, str) and params_text.strip():
        head = params_text.split("Negative prompt:", 1)[0]
        head = re.split(r"\nSteps:\s*\d+", head, maxsplit=1)[0]
        cleaned = head.strip()
        if cleaned:
            return cleaned[:4000]

    # 2. ComfyUI prompt API JSON
    prompt_raw = info.get("prompt")
    if isinstance(prompt_raw, str) and prompt_raw.strip():
        try:
            graph = json.loads(prompt_raw)
        except (ValueError, TypeError):
            graph = None
        if isinstance(graph, dict):
            # Track node IDs connected as `negative` input of samplers
            negative_ids: set[str] = set()
            positive_ids: set[str] = set()
            for node in graph.values():
                if not isinstance(node, dict):
                    continue
                inputs = node.get("inputs")
                if not isinstance(inputs, dict):
                    continue
                pos = inputs.get("positive")
                if isinstance(pos, list) and pos:
                    positive_ids.add(str(pos[0]))
                neg = inputs.get("negative")
                if isinstance(neg, list) and neg:
                    negative_ids.add(str(neg[0]))

            def _node_text(node: dict[str, Any]) -> str:
                inputs = node.get("inputs")
                if not isinstance(inputs, dict):
                    return ""
                for key in ("text", "prompt", "clip_l", "t5xxl", "string"):
                    val = inputs.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
                return ""

            # Prefer explicitly wired positive nodes first
            for nid in positive_ids:
                node = graph.get(nid)
                if isinstance(node, dict):
                    txt = _node_text(node)
                    if txt:
                        return txt[:4000]

            # Fallback: first non-negative CLIPTextEncode-like node with non-empty text
            for nid, node in graph.items():
                if str(nid) in negative_ids or not isinstance(node, dict):
                    continue
                cls = str(node.get("class_type") or "").lower()
                title = str((node.get("_meta") or {}).get("title") or "").lower()
                if "negative" in title or "neg" in title:
                    continue
                if "text" in cls or "prompt" in cls or "clip" in cls:
                    txt = _node_text(node)
                    if txt:
                        return txt[:4000]
    return ""


def inspect_and_prepare_image(
    raw: bytes,
    *,
    rgba_bg_color: str = "#FFFFFF",
) -> dict[str, Any]:
    """Validate static image bytes, apply EXIF orientation, detect alpha, and render a 400px EXIF-free WebP thumb."""
    if not raw:
        raise APIError("INVALID_IMAGE", "图片内容为空", 422)
    if len(raw) > MAX_IMAGE_BYTES:
        raise APIError(
            "IMAGE_TOO_LARGE",
            f"单张图片超过 {MAX_IMAGE_BYTES // (1024 * 1024)} MiB 上限",
            413,
        )

    sha256 = hashlib.sha256(raw).hexdigest()
    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        try:
            img = Image.open(io.BytesIO(raw))
        except Exception as exc:
            raise APIError("INVALID_IMAGE", "无法解析图片内容，仅支持静态 PNG / JPEG / WebP", 422) from exc

        with img:
            fmt = str(img.format or "").upper()
            if fmt == "GIF":
                raise APIError("ANIMATED_IMAGE_NOT_ALLOWED", "炼丹数据集不支持 GIF / 动图，仅支持静态 PNG / JPEG / WebP", 422)
            if fmt not in FORMAT_TO_MIME:
                raise APIError("UNSUPPORTED_IMAGE_FORMAT", f"不支持的图片格式（{fmt or '未知'}），仅支持 PNG / JPEG / WebP", 422)

            if getattr(img, "is_animated", False) or int(getattr(img, "n_frames", 1) or 1) > 1:
                raise APIError("ANIMATED_IMAGE_NOT_ALLOWED", "炼丹数据集不支持动图（APNG / 动图 WebP / GIF）", 422)

            raw_w, raw_h = img.size
            if raw_w <= 0 or raw_h <= 0:
                raise APIError("INVALID_IMAGE", "图片尺寸无效", 422)
            if raw_w * raw_h > MAX_IMAGE_PIXELS:
                raise APIError(
                    "IMAGE_PIXELS_EXCEEDED",
                    f"图片像素总量 ({raw_w}×{raw_h}) 超过 64 MP 安全上限",
                    422,
                )

            has_alpha = (
                img.mode in {"RGBA", "LA", "PA"}
                or "A" in img.getbands()
                or (img.mode == "P" and "transparency" in img.info)
            )

            # Force decode and apply EXIF orientation before reading final width/height
            transposed = ImageOps.exif_transpose(img)
            width, height = transposed.size

            # Prepare RGB image for EXIF-free 400px WebP thumbnail
            if has_alpha:
                rgba = transposed.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (*_parse_hex_rgb(rgba_bg_color), 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb = transposed.convert("RGB")

            thumb_img = rgb.copy()
            thumb_img.thumbnail((THUMB_MAX_DIM, THUMB_MAX_DIM), Image.Resampling.LANCZOS)
            thumb_buf = io.BytesIO()
            thumb_img.save(thumb_buf, format="WEBP", quality=THUMB_WEBP_QUALITY, method=4)
            thumb_bytes = thumb_buf.getvalue()
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max

    warnings: list[str] = []
    min_side = min(width, height)
    max_side = max(width, height)
    if min_side < 512:
        warnings.append("low_resolution")
    if min_side > 0 and (max_side / min_side) > 3.0:
        warnings.append("extreme_aspect_ratio")
    if has_alpha:
        warnings.append("has_alpha")

    return {
        "mime": FORMAT_TO_MIME[fmt],
        "ext": FORMAT_TO_EXT[fmt],
        "width": int(width),
        "height": int(height),
        "size_bytes": len(raw),
        "sha256": sha256,
        "has_alpha": bool(has_alpha),
        "quality_warnings": warnings,
        "thumb_bytes": thumb_bytes,
    }


def _accounts_match(
    owner_id: str,
    account_a: str | None,
    account_b: str | None,
) -> bool:
    default_id = AccountService.default_account_id(owner_id)
    norm_a = account_a or default_id
    norm_b = account_b or default_id
    return norm_a == norm_b


class DatasetService:
    """Business logic for Stage 1 LoRA dataset management & gallery import."""

    def __init__(self, store, owner_id: str):
        self.store = store
        self.owner_id = owner_id
        self.repo = Repository(store)
        self.train_repo = TrainRepository(store)

    def _resolve_drive_account_id(self) -> str:
        lib = ModelLibrary(self.repo, self.owner_id)
        acct = lib.storage_account()
        return acct or AccountService.default_account_id(self.owner_id)

    def _use_real_drive(self, drive_account_id: str | None, injected_drive: DriveStorage | None) -> bool:
        if injected_drive is not None:
            return True
        if not GpuConfig.from_env().real_enabled:
            return False
        acct = drive_account_id or self._resolve_drive_account_id()
        try:
            row = self.repo.get("accounts", acct, self.owner_id)
            creds = self.repo.list("credentials", self.owner_id)
            from .account_health import account_credential, is_drive_account_usable

            if row:
                cred = account_credential(row, "drive", creds)
                usable, _ = is_drive_account_usable(row, drive_credential=cred)
                return bool(usable)
            # Legacy single-account credentials check
            return any(
                c.get("purpose") == "drive" and not c.get("revoked") and c.get("encrypted_refresh_token")
                for c in creds
            )
        except Exception:
            return False

    def _open_drive(
        self,
        drive_account_id: str | None,
        injected_drive: DriveStorage | None = None,
    ) -> tuple[DriveStorage | None, bool]:
        if injected_drive is not None:
            return injected_drive, False
        if not self._use_real_drive(drive_account_id, None):
            return None, False
        storage = DriveStorage.open_for_recorded_account(
            {"id": f"train-dataset:{self.owner_id}", "owner_id": self.owner_id},
            self.repo,
            self.owner_id,
            drive_account_id,
        )
        return storage, True

    # ── Dataset CRUD ──────────────────────────────────────────────────────────

    def list_datasets(self) -> list[dict[str, Any]]:
        rows = self.train_repo.list_datasets(self.owner_id)
        for row in rows:
            row["cover_thumb_urls"] = [
                f"/api/gpu/train/datasets/{row['id']}/items/{cid}/thumb"
                for cid in (row.get("cover_item_ids") or [])[:4]
            ]
        return rows

    def create_dataset(
        self,
        *,
        name: str,
        description: str = "",
        target_arch: str = "anima",
        concept_type: str = "style",
        trigger_word: str = "",
        keep_tokens: int = 1,
        default_caption_prompt: str = "",
        rgba_bg_color: str = "#FFFFFF",
        drive: DriveStorage | None = None,
    ) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name or len(clean_name) > 120:
            raise APIError("VALIDATION_ERROR", "数据集名称不能为空且不能超过 120 字符", 422)
        arch = (target_arch or "anima").strip().lower()
        if arch not in ALLOWED_TARGET_ARCHES:
            raise APIError("VALIDATION_ERROR", f"不支持的目标架构: {arch}", 422)
        concept = (concept_type or "style").strip().lower()
        if concept not in ALLOWED_CONCEPT_TYPES:
            raise APIError("VALIDATION_ERROR", f"不支持的概念类型: {concept}", 422)
        bg = (rgba_bg_color or "#FFFFFF").strip().upper()
        if bg not in ALLOWED_BG_COLORS:
            raise APIError("VALIDATION_ERROR", "透明通道合成底色仅支持 #FFFFFF 或 #000000", 422)
        try:
            kt = int(keep_tokens)
        except (TypeError, ValueError) as exc:
            raise APIError("VALIDATION_ERROR", "keep_tokens 必须为非负整数", 422) from exc
        if kt < 0 or kt > 20:
            raise APIError("VALIDATION_ERROR", "keep_tokens 范围为 0..20", 422)

        drive_account_id = self._resolve_drive_account_id()
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            self.store, self.owner_id, account_id=drive_account_id, operation="business_write"
        )
        dataset_id = f"tds_{uuid.uuid4().hex[:24]}"
        drive_folder_id: str | None = None
        drive_images_folder_id: str | None = None

        storage, owns = self._open_drive(drive_account_id, drive)
        try:
            if storage is not None:
                drive_folder_id, drive_images_folder_id = storage.ensure_dataset_images_folder(dataset_id)
        except DriveError as exc:
            raise APIError("DRIVE_ERROR", f"创建 Google Drive 数据集目录失败: {exc}", 502) from exc
        finally:
            if owns and storage is not None:
                storage.close()

        row = self.train_repo.create_dataset(
            self.owner_id,
            {
                "name": clean_name,
                "description": (description or "").strip()[:1000],
                "target_arch": arch,
                "concept_type": concept,
                "trigger_word": (trigger_word or "").strip()[:120],
                "keep_tokens": kt,
                "rgba_bg_color": bg,
                "drive_account_id": drive_account_id,
                "drive_folder_id": drive_folder_id,
                "drive_images_folder_id": drive_images_folder_id,
                "default_caption_prompt": (default_caption_prompt or "").strip()[:2000],
            },
            dataset_id=dataset_id,
        )
        row["cover_thumb_urls"] = []
        return row

    def get_dataset_detail(
        self,
        dataset_id: str,
        *,
        page: int = 1,
        page_size: int = 48,
        q: str = "",
        tag: str = "",
        included: bool | None = None,
        captioned: bool | None = None,
        warning: str = "",
    ) -> dict[str, Any]:
        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds is None:
            raise APIError("NOT_FOUND", "数据集不存在", 404)
        from .drive_account_migration import assert_target_not_publish_guarded

        assert_target_not_publish_guarded(
            self.store, self.owner_id, ds.get("drive_account_id"), for_read=True
        )

        all_items = self.train_repo.list_ready_items(self.owner_id, dataset_id)
        tag_frequencies = compute_tag_frequencies(all_items, top_n=60)

        low_res_count = 0
        extreme_ar_count = 0
        alpha_count = 0
        uncaptioned_count = 0
        excluded_count = 0
        for item in all_items:
            warns = set(item.get("quality_warnings") or [])
            if "low_resolution" in warns:
                low_res_count += 1
            if "extreme_aspect_ratio" in warns:
                extreme_ar_count += 1
            if "has_alpha" in warns or item.get("has_alpha"):
                alpha_count += 1
            if not str(item.get("caption") or "").strip():
                uncaptioned_count += 1
            if not item.get("included", True):
                excluded_count += 1

        q_lower = (q or "").strip().lower()
        tag_lower = re.sub(r"\s+", " ", (tag or "").strip()).lower()
        warn_filter = (warning or "").strip()

        filtered: list[dict[str, Any]] = []
        for item in all_items:
            if included is not None and bool(item.get("included", True)) != bool(included):
                continue
            has_cap = bool(str(item.get("caption") or "").strip())
            if captioned is not None and has_cap != bool(captioned):
                continue
            if warn_filter and warn_filter not in (item.get("quality_warnings") or []):
                continue
            if tag_lower:
                item_tags = {re.sub(r"\s+", " ", t).lower() for t in split_caption_tags(item.get("caption"))}
                if tag_lower not in item_tags:
                    continue
            if q_lower:
                haystack = f"{item.get('filename', '')} {item.get('caption', '')}".lower()
                if q_lower not in haystack:
                    continue
            filtered.append(item)

        safe_page_size = max(1, min(int(page_size or 48), 200))
        safe_page = max(1, int(page or 1))
        total_filtered = len(filtered)
        start = (safe_page - 1) * safe_page_size
        page_items = filtered[start : start + safe_page_size]
        for item in page_items:
            item["thumb_url"] = f"/api/gpu/train/datasets/{dataset_id}/items/{item['id']}/thumb"

        ds["cover_thumb_urls"] = [
            f"/api/gpu/train/datasets/{dataset_id}/items/{cid}/thumb"
            for cid in (ds.get("cover_item_ids") or [])[:4]
        ]

        return {
            "dataset": ds,
            "items": page_items,
            "pagination": {
                "page": safe_page,
                "page_size": safe_page_size,
                "total": total_filtered,
                "total_pages": max(1, (total_filtered + safe_page_size - 1) // safe_page_size),
            },
            "tag_frequencies": tag_frequencies,
            "health_summary": {
                "total_images": len(all_items),
                "included_count": len(all_items) - excluded_count,
                "excluded_count": excluded_count,
                "captioned_count": len(all_items) - uncaptioned_count,
                "uncaptioned_count": uncaptioned_count,
                "low_resolution_count": low_res_count,
                "extreme_aspect_ratio_count": extreme_ar_count,
                "has_alpha_count": alpha_count,
            },
        }

    def update_dataset(self, dataset_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        ds_existing = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds_existing is not None:
            from .drive_account_migration import assert_no_active_account_migration

            assert_no_active_account_migration(
                self.store, self.owner_id, account_id=ds_existing.get("drive_account_id"), operation="business_write"
            )
        clean: dict[str, Any] = {}
        if "name" in patch and patch["name"] is not None:
            name = str(patch["name"]).strip()
            if not name or len(name) > 120:
                raise APIError("VALIDATION_ERROR", "数据集名称不能为空且不能超过 120 字符", 422)
            clean["name"] = name
        if "description" in patch and patch["description"] is not None:
            clean["description"] = str(patch["description"]).strip()[:1000]
        if "target_arch" in patch and patch["target_arch"] is not None:
            arch = str(patch["target_arch"]).strip().lower()
            if arch not in ALLOWED_TARGET_ARCHES:
                raise APIError("VALIDATION_ERROR", f"不支持的目标架构: {arch}", 422)
            clean["target_arch"] = arch
        if "concept_type" in patch and patch["concept_type"] is not None:
            concept = str(patch["concept_type"]).strip().lower()
            if concept not in ALLOWED_CONCEPT_TYPES:
                raise APIError("VALIDATION_ERROR", f"不支持的概念类型: {concept}", 422)
            clean["concept_type"] = concept
        if "trigger_word" in patch and patch["trigger_word"] is not None:
            clean["trigger_word"] = str(patch["trigger_word"]).strip()[:120]
        if "keep_tokens" in patch and patch["keep_tokens"] is not None:
            try:
                kt = int(patch["keep_tokens"])
            except (TypeError, ValueError) as exc:
                raise APIError("VALIDATION_ERROR", "keep_tokens 必须为整数", 422) from exc
            if kt < 0 or kt > 20:
                raise APIError("VALIDATION_ERROR", "keep_tokens 范围为 0..20", 422)
            clean["keep_tokens"] = kt
        if "default_caption_prompt" in patch and patch["default_caption_prompt"] is not None:
            clean["default_caption_prompt"] = str(patch["default_caption_prompt"]).strip()[:2000]
        if "rgba_bg_color" in patch and patch["rgba_bg_color"] is not None:
            bg = str(patch["rgba_bg_color"]).strip().upper()
            if bg not in ALLOWED_BG_COLORS:
                raise APIError("VALIDATION_ERROR", "透明通道合成底色仅支持 #FFFFFF 或 #000000", 422)
            clean["rgba_bg_color"] = bg

        updated = self.train_repo.update_dataset(self.owner_id, dataset_id, clean)
        if updated is None:
            raise APIError("NOT_FOUND", "数据集不存在", 404)
        updated["cover_thumb_urls"] = [
            f"/api/gpu/train/datasets/{dataset_id}/items/{cid}/thumb"
            for cid in (updated.get("cover_item_ids") or [])[:4]
        ]
        return updated

    def _referenced_item_ids(self, dataset_id: str) -> set[str]:
        """Return item IDs referenced by active or resumable train_run manifests."""
        return self.train_repo.list_referenced_dataset_item_ids(self.owner_id, dataset_id)

    def delete_dataset(
        self,
        dataset_id: str,
        *,
        drive: DriveStorage | None = None,
    ) -> dict[str, Any]:
        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds is None:
            raise APIError("NOT_FOUND", "数据集不存在", 404)
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            self.store, self.owner_id, account_id=ds.get("drive_account_id"), operation="business_write"
        )

        referenced = self._referenced_item_ids(dataset_id)
        result = self.train_repo.delete_dataset_record(
            self.owner_id,
            dataset_id,
            referenced_item_ids=referenced,
        )
        if result is None:
            raise APIError("NOT_FOUND", "数据集不存在", 404)

        drive_account_id = ds.get("drive_account_id")
        storage, owns = self._open_drive(drive_account_id, drive)
        drive_deleted = 0
        try:
            if storage is not None:
                for item in result["deleted_items"]:
                    fid = item.get("drive_file_id")
                    if isinstance(fid, str) and fid and not fid.startswith("mock_"):
                        try:
                            storage.delete_file(fid)
                            drive_deleted += 1
                        except DriveError:
                            log.warning("Failed deleting Drive file %s for dataset %s", fid, dataset_id, exc_info=True)
                invalidate_drive_usage_cache(self.owner_id, drive_account_id, store=self.store)
        finally:
            if owns and storage is not None:
                storage.close()

        _delete_dataset_thumb_dir(self.owner_id, dataset_id)
        return {
            "deleted": True,
            "dataset_id": dataset_id,
            "deleted_items_count": len(result["deleted_items"]),
            "soft_deleted_items_count": len(result["soft_deleted_items"]),
            "drive_deleted_count": drive_deleted,
        }

    # ── Local Multi-Image Upload ──────────────────────────────────────────────

    def import_local_files(
        self,
        dataset_id: str,
        files: list[tuple[str, bytes]],
        *,
        inherit_prompt: bool = False,
        drive: DriveStorage | None = None,
    ) -> dict[str, Any]:
        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds is None:
            raise APIError("NOT_FOUND", "数据集不存在", 404)
        if not files:
            raise APIError("VALIDATION_ERROR", "请至少选择一张图片上传", 422)

        rgba_bg = str(ds.get("rgba_bg_color") or "#FFFFFF")
        drive_account_id = ds.get("drive_account_id")
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            self.store, self.owner_id, account_id=drive_account_id, operation="business_write"
        )
        storage, owns = self._open_drive(drive_account_id, drive)
        images_folder_id = ds.get("drive_images_folder_id")

        imported: list[dict[str, Any]] = []
        deduped_count = 0
        errors: list[dict[str, Any]] = []

        try:
            if storage is not None and not images_folder_id:
                folder_id, images_folder_id = storage.ensure_dataset_images_folder(dataset_id)
                self.train_repo.update_dataset(
                    self.owner_id,
                    dataset_id,
                    {"drive_folder_id": folder_id, "drive_images_folder_id": images_folder_id},
                )

            for raw_filename, raw_bytes in files:
                try:
                    meta = inspect_and_prepare_image(raw_bytes, rgba_bg_color=rgba_bg)
                except APIError as exc:
                    errors.append({
                        "filename": raw_filename,
                        "code": exc.code,
                        "message": exc.message,
                    })
                    continue

                # Pre-check duplicate before uploading to Drive to save bandwidth
                existing = self.train_repo.find_item_by_sha256(self.owner_id, dataset_id, meta["sha256"])
                if existing is not None:
                    deduped_count += 1
                    continue

                if self.train_repo.count_ready_items(self.owner_id, dataset_id) >= settings.lora_dataset_max_images:
                    errors.append({
                        "filename": raw_filename,
                        "code": "DATASET_MAX_IMAGES_EXCEEDED",
                        "message": f"单个数据集最多包含 {settings.lora_dataset_max_images} 张图片",
                    })
                    continue

                item_id = f"tdi_{uuid.uuid4().hex[:24]}"
                safe_name = _sanitize_filename(raw_filename, meta["ext"])
                remote_name = f"{item_id}{meta['ext']}"
                drive_file_id = f"mock_drive_{dataset_id}_{item_id}"
                if storage is not None and images_folder_id:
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

                initial_caption = extract_png_positive_prompt(raw_bytes) if inherit_prompt else ""
                now_iso = utc_isoformat(utcnow())
                item_data = {
                    "filename": safe_name,
                    "mime": meta["mime"],
                    "width": meta["width"],
                    "height": meta["height"],
                    "size_bytes": meta["size_bytes"],
                    "drive_file_id": drive_file_id,
                    "source_kind": "local_upload",
                    "source_account_id": None,
                    "source_asset_id": None,
                    "has_alpha": meta["has_alpha"],
                    "included": True,
                    "caption": initial_caption,
                    "caption_source": "png_metadata" if initial_caption else "empty",
                    "caption_updated_at": now_iso if initial_caption else None,
                    "wd14_tags": [],
                    "vlm_caption": "",
                    "quality_warnings": meta["quality_warnings"],
                }

                try:
                    created, status = self.train_repo.create_item_atomic(
                        self.owner_id,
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
                    errors.append({"filename": raw_filename, "code": exc.code, "message": exc.message})
                    continue

                if status == "duplicate":
                    if storage is not None and not drive_file_id.startswith("mock_"):
                        try:
                            storage.delete_file(drive_file_id)
                        except DriveError:
                            pass
                    deduped_count += 1
                    continue

                _write_thumb_atomic(dataset_thumb_path(self.owner_id, dataset_id, item_id), meta["thumb_bytes"])
                if created is not None:
                    created["thumb_url"] = f"/api/gpu/train/datasets/{dataset_id}/items/{item_id}/thumb"
                    imported.append(created)

            if imported and storage is not None:
                invalidate_drive_usage_cache(self.owner_id, drive_account_id, store=self.store)
        finally:
            if owns and storage is not None:
                storage.close()

        refreshed_ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        return {
            "dataset": refreshed_ds,
            "imported_count": len(imported),
            "deduped_count": deduped_count,
            "error_count": len(errors),
            "items": imported,
            "errors": errors,
        }

    # ── Native Gallery Import (Preflight + Execute) ───────────────────────────

    def preview_gallery_import(
        self,
        dataset_id: str,
        file_ids: list[str],
        *,
        source_drive: DriveStorage | None = None,
    ) -> dict[str, Any]:
        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds is None:
            raise APIError("NOT_FOUND", "数据集不存在", 404)
        unique_ids = list(dict.fromkeys(str(fid or "").strip() for fid in file_ids if str(fid or "").strip()))
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            self.store,
            self.owner_id,
            account_id=ds.get("drive_account_id") or self._resolve_drive_account_id(),
            operation="business_write",
        )
        if not unique_ids:
            raise APIError("VALIDATION_ERROR", "请至少选择一张原生作品", 422)
        if len(unique_ids) > MAX_GALLERY_BATCH_SIZE:
            raise APIError(
                "GALLERY_BATCH_LIMIT_EXCEEDED",
                f"单次最多从作品库导入 {MAX_GALLERY_BATCH_SIZE} 张图片",
                422,
            )

        items, resolved_storage, owns = resolve_output_items(
            self.repo,
            self.owner_id,
            unique_ids,
            drive=source_drive,
        )
        try:
            dataset_drive_account = ds.get("drive_account_id") or self._resolve_drive_account_id()
            allow_cross = bool(settings.lora_dataset_allow_cross_account_import)

            preview_items: list[dict[str, Any]] = []
            same_account_count = 0
            cross_account_count = 0
            cross_account_bytes = 0
            blocked_cross_account_count = 0
            unsupported_count = 0
            eligible_count = 0

            for item in items:
                mime = str(item.get("mime") or item.get("mimeType") or "").lower()
                size = int(item.get("size") or 0)
                src_acct = item.get("account_id") or resolved_storage.account_id
                filename = str(item.get("filename") or item.get("name") or item["id"])

                if mime not in STATIC_IMAGE_MIMES:
                    unsupported_count += 1
                    preview_items.append({
                        "file_id": item["id"],
                        "filename": filename,
                        "mime": mime,
                        "size": size,
                        "source_account_id": src_acct,
                        "transfer_mode": "unsupported",
                        "reason": "仅支持静态 PNG / JPEG / WebP 图片（不支持视频或 GIF）",
                    })
                    continue

                if size > MAX_IMAGE_BYTES:
                    unsupported_count += 1
                    preview_items.append({
                        "file_id": item["id"],
                        "filename": filename,
                        "mime": mime,
                        "size": size,
                        "source_account_id": src_acct,
                        "transfer_mode": "unsupported",
                        "reason": f"单图超过 {MAX_IMAGE_BYTES // (1024 * 1024)} MiB 限制",
                    })
                    continue

                if _accounts_match(self.owner_id, src_acct, dataset_drive_account):
                    same_account_count += 1
                    eligible_count += 1
                    preview_items.append({
                        "file_id": item["id"],
                        "filename": filename,
                        "mime": mime,
                        "size": size,
                        "source_account_id": src_acct,
                        "transfer_mode": "drive_copy",
                        "reason": None,
                    })
                else:
                    cross_account_count += 1
                    cross_account_bytes += size
                    if allow_cross:
                        eligible_count += 1
                        preview_items.append({
                            "file_id": item["id"],
                            "filename": filename,
                            "mime": mime,
                            "size": size,
                            "source_account_id": src_acct,
                            "transfer_mode": "stream_forward",
                            "reason": "源作品与数据集位于不同 Drive 账号，将由控制面按 16 MiB 流式转发（零落盘）",
                        })
                    else:
                        blocked_cross_account_count += 1
                        preview_items.append({
                            "file_id": item["id"],
                            "filename": filename,
                            "mime": mime,
                            "size": size,
                            "source_account_id": src_acct,
                            "transfer_mode": "blocked_cross_account",
                            "reason": "当前配置禁止跨 Drive 账号导入作品（LORA_DATASET_ALLOW_CROSS_ACCOUNT_IMPORT=0）",
                        })

            return {
                "dataset_id": dataset_id,
                "dataset_drive_account_id": dataset_drive_account,
                "allow_cross_account_import": allow_cross,
                "total_requested": len(unique_ids),
                "eligible_count": eligible_count,
                "same_account_count": same_account_count,
                "cross_account_count": cross_account_count,
                "cross_account_bytes": cross_account_bytes,
                "blocked_cross_account_count": blocked_cross_account_count,
                "unsupported_count": unsupported_count,
                "can_import": eligible_count > 0 and blocked_cross_account_count == 0,
                "items": preview_items,
            }
        finally:
            if owns and resolved_storage._owns_client:
                resolved_storage.client.close()

    def _stream_cross_account_to_drive(
        self,
        *,
        item: dict[str, Any],
        source_storage: DriveStorage,
        target_storage: DriveStorage,
        target_folder_id: str,
        target_name: str,
        mime: str,
    ) -> tuple[dict[str, Any], bytes]:
        """Stream source Drive file in 16 MiB chunks directly to target Drive resumable upload (zero VPS disk)."""
        file_id = str(item["id"])
        declared_size = int(item.get("size") or 0)
        if declared_size > MAX_IMAGE_BYTES:
            raise APIError("IMAGE_TOO_LARGE", "跨账号导入单图超过 32 MiB 上限", 413)

        url = f"{source_storage.base_url}/files/{quote(file_id, safe='')}?alt=media"
        token = source_storage.google.access_token("drive")
        captured = bytearray()

        def _read_and_upload(resp) -> dict[str, Any]:
            content_len = resp.headers.get("Content-Length")
            total_size = int(content_len) if (content_len and content_len.isdigit()) else declared_size
            if total_size <= 0 or total_size > MAX_IMAGE_BYTES:
                # Buffer stream into memory (strictly capped at 32 MiB) when length header is missing
                for part in resp.iter_bytes(65536):
                    captured.extend(part)
                    if len(captured) > MAX_IMAGE_BYTES:
                        raise APIError("IMAGE_TOO_LARGE", "跨账号导入单图超过 32 MiB 上限", 413)
                raw = bytes(captured)
                return target_storage.upload_bytes_to_folder(
                    target_folder_id,
                    target_name,
                    raw,
                    mime,
                )

            def _chunk_iter():
                buf = bytearray()
                for part in resp.iter_bytes(256 * 1024):
                    if not part:
                        continue
                    captured.extend(part)
                    if len(captured) > MAX_IMAGE_BYTES:
                        raise APIError("IMAGE_TOO_LARGE", "跨账号导入单图超过 32 MiB 上限", 413)
                    buf.extend(part)
                    while len(buf) >= CROSS_ACCOUNT_CHUNK_BYTES:
                        yield bytes(buf[:CROSS_ACCOUNT_CHUNK_BYTES])
                        del buf[:CROSS_ACCOUNT_CHUNK_BYTES]
                if buf:
                    yield bytes(buf)

            return target_storage.stream_upload_chunks(
                target_folder_id,
                target_name,
                mime,
                total_size,
                _chunk_iter(),
            )

        with source_storage.client.stream(
            "GET",
            url,
            headers={"Authorization": "Bearer " + token},
            timeout=120.0,
        ) as resp:
            if resp.status_code < 200 or resp.status_code >= 300:
                raise APIError("DRIVE_DOWNLOAD_FAILED", f"读取源账号作品失败（HTTP {resp.status_code}）", 502)
            uploaded = _read_and_upload(resp)

        return uploaded, bytes(captured)

    def import_from_gallery(
        self,
        dataset_id: str,
        file_ids: list[str],
        *,
        inherit_prompt: bool = False,
        source_drive: DriveStorage | None = None,
        target_drive: DriveStorage | None = None,
    ) -> dict[str, Any]:
        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds is None:
            raise APIError("NOT_FOUND", "数据集不存在", 404)
        unique_ids = list(dict.fromkeys(str(fid or "").strip() for fid in file_ids if str(fid or "").strip()))
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            self.store,
            self.owner_id,
            account_id=ds.get("drive_account_id") or self._resolve_drive_account_id(),
            operation="business_write",
        )
        if not unique_ids:
            raise APIError("VALIDATION_ERROR", "请至少选择一张原生作品", 422)
        if len(unique_ids) > MAX_GALLERY_BATCH_SIZE:
            raise APIError(
                "GALLERY_BATCH_LIMIT_EXCEEDED",
                f"单次最多从作品库导入 {MAX_GALLERY_BATCH_SIZE} 张图片",
                422,
            )

        lock = _gallery_import_lock(self.owner_id)
        if not lock.acquire(blocking=False):
            raise APIError("IMPORT_IN_PROGRESS", "当前已有作品库导入任务正在执行，请稍候重试", 409)

        try:
            items, src_storage, owns_src = resolve_output_items(
                self.repo,
                self.owner_id,
                unique_ids,
                drive=source_drive,
            )
            dataset_drive_account = ds.get("drive_account_id") or self._resolve_drive_account_id()
            allow_cross = bool(settings.lora_dataset_allow_cross_account_import)

            # Fail fast before any transfer if cross-account items exist while disabled
            for item in items:
                src_acct = item.get("account_id") or src_storage.account_id
                if not _accounts_match(self.owner_id, src_acct, dataset_drive_account) and not allow_cross:
                    if owns_src and src_storage._owns_client:
                        src_storage.client.close()
                    raise APIError(
                        "CROSS_ACCOUNT_IMPORT_DISABLED",
                        "检测到跨 Google Drive 账号作品，但当前已关闭跨账号流式导入（LORA_DATASET_ALLOW_CROSS_ACCOUNT_IMPORT=0）",
                        403,
                    )

            owns_tgt = False
            tgt_storage: DriveStorage | None = target_drive
            if tgt_storage is None:
                if _accounts_match(self.owner_id, src_storage.account_id, dataset_drive_account):
                    tgt_storage = src_storage
                else:
                    tgt_storage, owns_tgt = self._open_drive(dataset_drive_account, None)
                    if tgt_storage is None:
                        raise APIError("DRIVE_NOT_CONNECTED", "目标数据集所属 Google Drive 未连接，无法执行跨账号导入", 422)

            rgba_bg = str(ds.get("rgba_bg_color") or "#FFFFFF")
            images_folder_id = ds.get("drive_images_folder_id")
            imported: list[dict[str, Any]] = []
            deduped_count = 0
            skipped_count = 0
            same_account_copied = 0
            cross_account_streamed = 0
            errors: list[dict[str, Any]] = []

            try:
                if not images_folder_id:
                    folder_id, images_folder_id = tgt_storage.ensure_dataset_images_folder(dataset_id)
                    self.train_repo.update_dataset(
                        self.owner_id,
                        dataset_id,
                        {"drive_folder_id": folder_id, "drive_images_folder_id": images_folder_id},
                    )

                for item in items:
                    filename = str(item.get("filename") or item.get("name") or item["id"])
                    mime = str(item.get("mime") or item.get("mimeType") or "").lower()
                    src_acct = item.get("account_id") or src_storage.account_id
                    if mime not in STATIC_IMAGE_MIMES:
                        skipped_count += 1
                        errors.append({
                            "file_id": item["id"],
                            "filename": filename,
                            "code": "UNSUPPORTED_IMAGE_FORMAT",
                            "message": "跳过非静态图片作品",
                        })
                        continue

                    if self.train_repo.count_ready_items(self.owner_id, dataset_id) >= settings.lora_dataset_max_images:
                        errors.append({
                            "file_id": item["id"],
                            "filename": filename,
                            "code": "DATASET_MAX_IMAGES_EXCEEDED",
                            "message": f"单个数据集最多包含 {settings.lora_dataset_max_images} 张图片",
                        })
                        continue

                    item_id = f"tdi_{uuid.uuid4().hex[:24]}"
                    ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[mime]
                    remote_name = f"{item_id}{ext}"
                    is_same = _accounts_match(self.owner_id, src_acct, dataset_drive_account)

                    drive_file_id: str | None = None
                    try:
                        if is_same:
                            raw_bytes = download_native_output_item_bytes(
                                item,
                                src_storage,
                                max_bytes=MAX_IMAGE_BYTES,
                            )
                            meta = inspect_and_prepare_image(raw_bytes, rgba_bg_color=rgba_bg)
                            existing = self.train_repo.find_item_by_sha256(
                                self.owner_id, dataset_id, meta["sha256"]
                            )
                            if existing is not None:
                                deduped_count += 1
                                continue
                            copied = tgt_storage.copy_file_to_folder(
                                str(item["id"]),
                                images_folder_id,
                                remote_name,
                                app_properties={
                                    "studio_dataset_id": dataset_id,
                                    "studio_item_id": item_id,
                                    "studio_sha256": meta["sha256"],
                                },
                            )
                            drive_file_id = str(copied["id"])
                            same_account_copied += 1
                        else:
                            uploaded, raw_bytes = self._stream_cross_account_to_drive(
                                item=item,
                                source_storage=src_storage,
                                target_storage=tgt_storage,
                                target_folder_id=images_folder_id,
                                target_name=remote_name,
                                mime=mime,
                            )
                            drive_file_id = str(uploaded["id"])
                            meta = inspect_and_prepare_image(raw_bytes, rgba_bg_color=rgba_bg)
                            existing = self.train_repo.find_item_by_sha256(
                                self.owner_id, dataset_id, meta["sha256"]
                            )
                            if existing is not None:
                                try:
                                    tgt_storage.delete_file(drive_file_id)
                                except DriveError:
                                    pass
                                deduped_count += 1
                                continue
                            cross_account_streamed += 1

                        initial_caption = extract_png_positive_prompt(raw_bytes) if inherit_prompt else ""
                        now_iso = utc_isoformat(utcnow())
                        item_data = {
                            "filename": _sanitize_filename(filename, meta["ext"]),
                            "mime": meta["mime"],
                            "width": meta["width"],
                            "height": meta["height"],
                            "size_bytes": meta["size_bytes"],
                            "drive_file_id": drive_file_id,
                            "source_kind": "gallery_copy" if is_same else "gallery_cross_account_stream",
                            "source_account_id": src_acct,
                            "source_asset_id": str(item["id"]),
                            "has_alpha": meta["has_alpha"],
                            "included": True,
                            "caption": initial_caption,
                            "caption_source": "gallery_prompt" if initial_caption else "empty",
                            "caption_updated_at": now_iso if initial_caption else None,
                            "wd14_tags": [],
                            "vlm_caption": "",
                            "quality_warnings": meta["quality_warnings"],
                        }

                        created, status = self.train_repo.create_item_atomic(
                            self.owner_id,
                            dataset_id,
                            item_id=item_id,
                            sha256=meta["sha256"],
                            data=item_data,
                            max_images=settings.lora_dataset_max_images,
                        )
                        if status == "duplicate":
                            if drive_file_id and not drive_file_id.startswith("mock_"):
                                try:
                                    tgt_storage.delete_file(drive_file_id)
                                except DriveError:
                                    pass
                            deduped_count += 1
                            continue

                        _write_thumb_atomic(
                            dataset_thumb_path(self.owner_id, dataset_id, item_id),
                            meta["thumb_bytes"],
                        )
                        if created is not None:
                            created["thumb_url"] = f"/api/gpu/train/datasets/{dataset_id}/items/{item_id}/thumb"
                            imported.append(created)
                    except (APIError, DriveError) as exc:
                        if drive_file_id and not drive_file_id.startswith("mock_"):
                            try:
                                tgt_storage.delete_file(drive_file_id)
                            except DriveError:
                                pass
                        errors.append({
                            "file_id": item["id"],
                            "filename": filename,
                            "code": exc.code if isinstance(exc, APIError) else "DRIVE_ERROR",
                            "message": exc.message if isinstance(exc, APIError) else str(exc),
                        })

                if imported:
                    invalidate_drive_usage_cache(self.owner_id, dataset_drive_account, store=self.store)
            finally:
                if owns_tgt and tgt_storage is not None and tgt_storage is not src_storage:
                    tgt_storage.close()
                if owns_src and src_storage._owns_client:
                    src_storage.client.close()

            refreshed_ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
            return {
                "dataset": refreshed_ds,
                "imported_count": len(imported),
                "deduped_count": deduped_count,
                "skipped_count": skipped_count,
                "same_account_copied": same_account_copied,
                "cross_account_streamed": cross_account_streamed,
                "error_count": len(errors),
                "items": imported,
                "errors": errors,
            }
        finally:
            lock.release()

    # ── Item Edit / Batch Edit / Delete / Thumb ───────────────────────────────

    def update_item(
        self,
        dataset_id: str,
        item_id: str,
        *,
        expected_version: int,
        caption: str | None = None,
        included: bool | None = None,
    ) -> dict[str, Any]:
        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds is not None:
            from .drive_account_migration import assert_no_active_account_migration

            assert_no_active_account_migration(
                self.store, self.owner_id, account_id=ds.get("drive_account_id"), operation="business_write"
            )
        updated = self.train_repo.update_item_with_version(
            self.owner_id,
            dataset_id,
            item_id,
            expected_version=expected_version,
            caption=caption,
            included=included,
        )
        updated["thumb_url"] = f"/api/gpu/train/datasets/{dataset_id}/items/{item_id}/thumb"
        return updated

    def delete_item(
        self,
        dataset_id: str,
        item_id: str,
        *,
        drive: DriveStorage | None = None,
    ) -> dict[str, Any]:
        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds is None:
            raise APIError("NOT_FOUND", "数据集不存在", 404)
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            self.store, self.owner_id, account_id=ds.get("drive_account_id"), operation="business_write"
        )
        referenced = item_id in self._referenced_item_ids(dataset_id)
        result = self.train_repo.delete_item_atomic(
            self.owner_id,
            dataset_id,
            item_id,
            referenced=referenced,
        )
        item = result["item"]
        if not referenced and item:
            fid = item.get("drive_file_id")
            drive_account_id = ds.get("drive_account_id")
            if isinstance(fid, str) and fid and not fid.startswith("mock_"):
                storage, owns = self._open_drive(drive_account_id, drive)
                try:
                    if storage is not None:
                        try:
                            storage.delete_file(fid)
                        except DriveError:
                            log.warning("Failed deleting Drive file %s", fid, exc_info=True)
                        invalidate_drive_usage_cache(self.owner_id, drive_account_id, store=self.store)
                finally:
                    if owns and storage is not None:
                        storage.close()
            _delete_thumb_file(self.owner_id, dataset_id, item_id)
        return {
            "deleted": True,
            "soft_deleted": referenced,
            "item_id": item_id,
            "dataset": result["dataset"],
        }

    def batch_edit_captions(self, dataset_id: str, body: dict[str, Any]) -> dict[str, Any]:
        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds is not None:
            from .drive_account_migration import assert_no_active_account_migration

            assert_no_active_account_migration(
                self.store, self.owner_id, account_id=ds.get("drive_account_id"), operation="business_write"
            )
        action = str(body.get("action") or "").strip()
        if not action:
            raise APIError("VALIDATION_ERROR", "请指定批量编辑动作 action", 422)
        item_ids = body.get("item_ids")
        if item_ids is not None and not isinstance(item_ids, list):
            raise APIError("VALIDATION_ERROR", "item_ids 必须为数组", 422)
        tags = body.get("tags")
        if tags is not None and not isinstance(tags, list):
            raise APIError("VALIDATION_ERROR", "tags 必须为数组", 422)
        return self.train_repo.batch_edit_captions_atomic(
            self.owner_id,
            dataset_id,
            action=action,
            item_ids=[str(i) for i in item_ids] if item_ids else None,
            trigger_word=body.get("trigger_word"),
            tags=[str(t) for t in tags] if tags else None,
            find=body.get("find"),
            replace=body.get("replace"),
            text_value=body.get("text"),
            included=body.get("included") if isinstance(body.get("included"), bool) else None,
            case_sensitive=bool(body.get("case_sensitive", False)),
        )

    def read_item_thumb(self, dataset_id: str, item_id: str) -> bytes:
        item = self.train_repo.get_item(self.owner_id, dataset_id, item_id)
        if item is None:
            raise APIError("NOT_FOUND", "数据集条目不存在", 404)
        path = dataset_thumb_path(self.owner_id, dataset_id, item_id)
        if not path.is_file() or path.is_symlink():
            raise APIError("NOT_FOUND", "条目缩略图不存在", 404)
        return path.read_bytes()

    # ── Chunked Resumable ZIP Import ──────────────────────────────────────────

    def init_zip_import(
        self,
        dataset_id: str,
        *,
        filename: str,
        total_bytes: int,
        chunk_size_bytes: int | None = None,
        inherit_prompt: bool = False,
        idempotency_key: str,
        now_epoch: float | None = None,
        free_bytes_override: int | None = None,
    ) -> dict[str, Any]:
        from .dataset_zip import (
            ZIP_IMPORT_EXPIRES_SECONDS,
            ZIP_IMPORT_MAX_CHUNKS,
            ZIP_IMPORT_MAX_GLOBAL,
            ZIP_IMPORT_MAX_PER_USER,
            check_disk_budget,
            compute_reserved_disk_bytes,
            train_import_tmp_root,
            zip_import_chunks_dir,
        )

        clean_name = Path(str(filename or "").replace("\\", "/")).name.strip()
        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds is not None:
            from .drive_account_migration import assert_no_active_account_migration

            assert_no_active_account_migration(
                self.store, self.owner_id, account_id=ds.get("drive_account_id"), operation="business_write"
            )
        if not clean_name or len(clean_name) > 255:
            raise APIError("VALIDATION_ERROR", "ZIP 文件名不能为空且不能超过 255 字符", 422)
        if total_bytes <= 0:
            raise APIError("VALIDATION_ERROR", "ZIP 文件大小必须大于 0 字节", 422)

        max_zip_bytes = int(settings.lora_dataset_max_zip_mb) * 1024 * 1024
        if total_bytes > max_zip_bytes:
            raise APIError(
                "ZIP_TOO_LARGE",
                f"ZIP 文件大小超过 {settings.lora_dataset_max_zip_mb} MiB 上限",
                413,
                detail={"total_bytes": total_bytes, "max_zip_bytes": max_zip_bytes},
            )

        max_chunk_bytes = int(settings.lora_dataset_upload_chunk_mb) * 1024 * 1024
        effective_chunk = int(chunk_size_bytes) if chunk_size_bytes is not None else max_chunk_bytes
        if effective_chunk <= 0 or effective_chunk > max_chunk_bytes:
            raise APIError(
                "CHUNK_SIZE_TOO_LARGE",
                f"单个分片大小必须位于 1..{max_chunk_bytes} 字节之间（上限 {settings.lora_dataset_upload_chunk_mb} MiB）",
                422,
            )

        expected_chunk_count = (total_bytes + effective_chunk - 1) // effective_chunk
        if expected_chunk_count > ZIP_IMPORT_MAX_CHUNKS:
            raise APIError(
                "TOO_MANY_CHUNKS",
                f"分片总数 ({expected_chunk_count}) 超过上限 ({ZIP_IMPORT_MAX_CHUNKS})，请增大单片大小",
                422,
            )

        current = time.time() if now_epoch is None else float(now_epoch)
        reserved_disk_bytes = compute_reserved_disk_bytes(total_bytes)
        tmp_root = train_import_tmp_root()
        tmp_root.mkdir(parents=True, exist_ok=True)

        payload = {
            "source_kind": "zip_chunked",
            "filename": clean_name,
            "total_bytes": int(total_bytes),
            "chunk_size_bytes": int(effective_chunk),
            "expected_chunk_count": int(expected_chunk_count),
            "inherit_prompt": bool(inherit_prompt),
            "received_chunks": {},
            "received_bytes": 0,
            "claim_token": None,
            "lease_until": None,
            "expires_at": current + ZIP_IMPORT_EXPIRES_SECONDS,
            "reserved_disk_bytes": reserved_disk_bytes,
            "total_entries": 0,
            "processed_count": 0,
            "imported_count": 0,
            "deduped_count": 0,
            "skipped_count": 0,
            "error_count": 0,
            "errors": [],
            "error_message": None,
        }

        def _check_budget(existing_reserved: int) -> None:
            check_disk_budget(
                tmp_root,
                reserved_disk_bytes,
                existing_reserved_bytes=existing_reserved,
                free_bytes_override=free_bytes_override,
            )

        record, _created = self.train_repo.init_zip_import_atomic(
            self.owner_id,
            dataset_id,
            idempotency_key=idempotency_key,
            data=payload,
            max_per_user=ZIP_IMPORT_MAX_PER_USER,
            max_global=ZIP_IMPORT_MAX_GLOBAL,
            before_insert=_check_budget,
        )
        zip_import_chunks_dir(str(record["id"])).mkdir(parents=True, exist_ok=True)
        return record

    def validate_zip_chunk_precheck(
        self,
        dataset_id: str,
        import_id: str,
        *,
        chunk_idx: int,
        offset: int,
        size: int,
        chunk_sha256: str,
        now_epoch: float | None = None,
    ) -> Path:
        """Fast pre-flight validation before streaming chunk bytes to temp disk."""
        from .dataset_zip import _SHA256_RE, zip_import_chunks_dir

        if not _SHA256_RE.fullmatch(str(chunk_sha256 or "").strip()):
            raise APIError("VALIDATION_ERROR", "chunk_sha256 必须为 64 位十六进制 SHA-256 摘要", 422)
        max_chunk_bytes = int(settings.lora_dataset_upload_chunk_mb) * 1024 * 1024
        if size <= 0 or size > max_chunk_bytes:
            raise APIError(
                "CHUNK_SIZE_TOO_LARGE",
                f"分片长度必须位于 1..{max_chunk_bytes} 字节之间",
                413 if size > max_chunk_bytes else 422,
            )

        job = self.train_repo.get_import(self.owner_id, import_id, dataset_id=dataset_id)
        if job is None:
            raise APIError("NOT_FOUND", "导入作业不存在", 404)
        if job.get("state") != "uploading_chunks":
            raise APIError(
                "IMPORT_NOT_ACCEPTING_CHUNKS",
                f"导入作业当前状态为 {job.get('state')}，不再接收新分片",
                409,
            )
        current = time.time() if now_epoch is None else float(now_epoch)
        expires_at = float(job.get("expires_at") or 0)
        if expires_at > 0 and current > expires_at:
            raise APIError("IMPORT_EXPIRED", "分片上传会话已过期，请重新初始化导入", 409)

        expected_count = int(job.get("expected_chunk_count") or 0)
        chunk_size_bytes = int(job.get("chunk_size_bytes") or 0)
        total_bytes = int(job.get("total_bytes") or 0)
        if chunk_idx < 0 or chunk_idx >= expected_count:
            raise APIError("INVALID_CHUNK_INDEX", f"分片序号 {chunk_idx} 越界", 422)
        expected_offset = chunk_idx * chunk_size_bytes
        if offset != expected_offset:
            raise APIError("CHUNK_OFFSET_MISMATCH", f"分片偏移不匹配：期望 {expected_offset}，实际 {offset}", 422)
        expected_size = min(chunk_size_bytes, total_bytes - expected_offset)
        if size != expected_size:
            raise APIError("CHUNK_SIZE_MISMATCH", f"分片长度不匹配：期望 {expected_size}，实际 {size}", 422)

        chunks_dir = zip_import_chunks_dir(import_id)
        chunks_dir.mkdir(parents=True, exist_ok=True)
        return chunks_dir

    def commit_zip_chunk_temp_file(
        self,
        dataset_id: str,
        import_id: str,
        *,
        chunk_idx: int,
        offset: int,
        size: int,
        chunk_sha256: str,
        tmp_path: Path,
        actual_size: int,
        actual_sha256: str,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        """Verify written chunk temp file digest & atomically commit it under exclusive import lock."""
        from .dataset_zip import zip_import_file_lock, zip_import_part_path

        try:
            if actual_size != size:
                raise APIError(
                    "CHUNK_SIZE_MISMATCH",
                    f"实际接收分片长度 ({actual_size}) 与声明长度 ({size}) 不一致",
                    400,
                )
            norm_expected = str(chunk_sha256 or "").strip().lower()
            if actual_sha256.lower() != norm_expected:
                raise APIError(
                    "CHUNK_SHA256_MISMATCH",
                    "分片 SHA-256 校验失败，请重试上传该分片",
                    400,
                )

            current = time.time() if now_epoch is None else float(now_epoch)
            part_path = zip_import_part_path(import_id, chunk_idx)

            def _atomic_replace() -> None:
                part_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp_path, part_path)

            with zip_import_file_lock(import_id):
                return self.train_repo.record_zip_chunk_atomic(
                    self.owner_id,
                    dataset_id,
                    import_id,
                    chunk_idx=chunk_idx,
                    offset=offset,
                    size=size,
                    sha256=norm_expected,
                    now_epoch=current,
                    commit_file_fn=_atomic_replace,
                )
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def upload_zip_chunk_bytes(
        self,
        dataset_id: str,
        import_id: str,
        *,
        chunk_idx: int,
        offset: int,
        chunk_bytes: bytes,
        chunk_sha256: str,
        size: int | None = None,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        """Synchronous helper to upload a chunk from in-memory bytes (used by tests/CLI)."""
        declared_size = len(chunk_bytes) if size is None else int(size)
        chunks_dir = self.validate_zip_chunk_precheck(
            dataset_id,
            import_id,
            chunk_idx=chunk_idx,
            offset=offset,
            size=declared_size,
            chunk_sha256=chunk_sha256,
            now_epoch=now_epoch,
        )
        tmp_path = chunks_dir / f".chunk_{chunk_idx}_{uuid.uuid4().hex[:10]}.tmp"
        tmp_path.write_bytes(chunk_bytes)
        return self.commit_zip_chunk_temp_file(
            dataset_id,
            import_id,
            chunk_idx=chunk_idx,
            offset=offset,
            size=declared_size,
            chunk_sha256=chunk_sha256,
            tmp_path=tmp_path,
            actual_size=len(chunk_bytes),
            actual_sha256=hashlib.sha256(chunk_bytes).hexdigest(),
            now_epoch=now_epoch,
        )

    def complete_zip_import(
        self,
        dataset_id: str,
        import_id: str,
        *,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        from .dataset_zip import verify_and_collect_zip_parts, zip_import_file_lock

        current = time.time() if now_epoch is None else float(now_epoch)
        with zip_import_file_lock(import_id):
            return self.train_repo.complete_zip_import_atomic(
                self.owner_id,
                dataset_id,
                import_id,
                now_epoch=current,
                verify_parts_fn=lambda received, count: verify_and_collect_zip_parts(
                    import_id,
                    received,
                    count,
                    verify_sha256=False,
                ),
            )

    def list_zip_imports(self, dataset_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds is None:
            raise APIError("NOT_FOUND", "数据集不存在", 404)
        return self.train_repo.list_imports(self.owner_id, dataset_id, limit=limit)

    def get_zip_import(self, dataset_id: str, import_id: str) -> dict[str, Any]:
        job = self.train_repo.get_import(self.owner_id, import_id, dataset_id=dataset_id)
        if job is None:
            raise APIError("NOT_FOUND", "导入作业不存在", 404)
        return job

    def cancel_zip_import(self, dataset_id: str, import_id: str) -> dict[str, Any]:
        from .dataset_zip import cleanup_zip_import_dir, zip_import_file_lock

        with zip_import_file_lock(import_id):
            record, _changed, was_processing = self.train_repo.cancel_import_atomic(
                self.owner_id,
                dataset_id,
                import_id,
            )
        if not was_processing:
            cleanup_zip_import_dir(import_id)
        return record

    # ── Standard Fizgig/Kohya ZIP Export ──────────────────────────────────────

    def export_dataset_zip(
        self,
        dataset_id: str,
        *,
        include_excluded: bool = False,
        drive: DriveStorage | None = None,
        free_bytes_override: int | None = None,
    ):
        from .dataset_zip import build_standard_dataset_zip_response

        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if ds is None:
            raise APIError("NOT_FOUND", "数据集不存在", 404)

        all_items = self.train_repo.list_ready_items(self.owner_id, dataset_id)
        # Preserve chronological/stable order (0001, 0002, ...)
        all_items.reverse()
        selected = [
            item for item in all_items
            if include_excluded or bool(item.get("included", True))
        ]
        if not selected:
            raise APIError("DATASET_EMPTY", "数据集内暂无可导出的启用图片", 422)

        drive_account_id = ds.get("drive_account_id")
        storage, owns = self._open_drive(drive_account_id, drive)
        try:
            def _read_item_bytes(item: dict[str, Any]) -> tuple[bytes, str]:
                mime = str(item.get("mime") or "").lower()
                ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}.get(mime, ".png")
                fid = str(item.get("drive_file_id") or "")
                if storage is not None and fid and not fid.startswith("mock_"):
                    try:
                        raw = storage.download_file_bytes(fid, max_bytes=MAX_IMAGE_BYTES)
                        return raw, ext
                    except DriveError as exc:
                        raise APIError("DRIVE_DOWNLOAD_FAILED", f"导出读取原图失败: {exc}", 502) from exc
                # Offline/mock mode fallback: use stored local WebP thumbnail so ZIP export remains valid
                thumb_path = dataset_thumb_path(self.owner_id, dataset_id, str(item["id"]))
                if thumb_path.is_file() and not thumb_path.is_symlink():
                    return thumb_path.read_bytes(), ".webp"
                raise APIError("DRIVE_NOT_CONNECTED", "无法读取数据集原图（Google Drive 未连接）", 422)

            return build_standard_dataset_zip_response(
                dataset=ds,
                items=selected,
                owner_id=self.owner_id,
                read_item_bytes=_read_item_bytes,
                free_bytes_override=free_bytes_override,
            )
        finally:
            if owns and storage is not None:
                storage.close()


def process_next_zip_import(store, **kwargs) -> dict[str, Any] | None:
    from .dataset_zip import process_next_zip_import as _impl

    return _impl(store, **kwargs)


def reclaim_stale_zip_imports(store, **kwargs) -> int:
    from .dataset_zip import reclaim_stale_zip_imports as _impl

    return _impl(store, **kwargs)
