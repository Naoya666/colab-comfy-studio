"""LoRA Training Studio ORM models and transactional repository (Stage 1: datasets)."""

from __future__ import annotations

import copy
import re
import uuid
from collections import Counter
from typing import Any

from sqlalchemy import Index, String, func, select, text
from sqlalchemy.orm import Mapped, mapped_column

from app import db as db_module
from app.common import APIError
from app.db import Base, CommonMixin, Store, utc_isoformat, utcnow


class TrainDatasetRow(CommonMixin, Base):
    __tablename__ = "train_datasets"
    __table_args__ = (
        Index("ix_train_datasets_owner_created", "owner_id", "created_at"),
    )


class TrainDatasetItemRow(CommonMixin, Base):
    __tablename__ = "train_dataset_items"
    dataset_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    __table_args__ = (
        Index("ix_train_dataset_items_owner_dataset_sha256", "owner_id", "dataset_id", "sha256"),
        Index("ix_train_dataset_items_dataset_state", "dataset_id", "state"),
    )


class TrainDatasetImportRow(CommonMixin, Base):
    __tablename__ = "train_dataset_imports"
    dataset_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(String(200), nullable=True)
    __table_args__ = (
        Index(
            "uq_train_dataset_imports_owner_idempotency",
            "owner_id",
            "idempotency_key",
            unique=True,
            sqlite_where=text("idempotency_key IS NOT NULL"),
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
    )


class TrainCaptionRunRow(CommonMixin, Base):
    __tablename__ = "train_caption_runs"
    dataset_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    job_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(200), nullable=True)
    __table_args__ = (
        Index(
            "uq_train_caption_runs_owner_idempotency",
            "owner_id",
            "idempotency_key",
            unique=True,
            sqlite_where=text("idempotency_key IS NOT NULL"),
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
    )


TRAIN_MODELS = {
    "train_datasets": TrainDatasetRow,
    "train_dataset_items": TrainDatasetItemRow,
    "train_dataset_imports": TrainDatasetImportRow,
    "train_caption_runs": TrainCaptionRunRow,
}
TRAIN_TABLES = [model.__table__ for model in TRAIN_MODELS.values()]

for _name, _model in TRAIN_MODELS.items():
    db_module.MODELS.setdefault(_name, _model)


_RESERVED = frozenset({"id", "owner_id", "project_id", "state", "version", "created_at", "updated_at"})


def _serialize_row(row) -> dict[str, Any] | None:
    if row is None:
        return None
    out: dict[str, Any] = {
        "id": row.id,
        "owner_id": row.owner_id,
        "state": row.state,
        "version": int(row.version or 0),
        "created_at": utc_isoformat(row.created_at),
        "updated_at": utc_isoformat(row.updated_at),
    }
    data = row.data if isinstance(row.data, dict) else {}
    for k, v in data.items():
        if k not in _RESERVED:
            out[k] = copy.deepcopy(v)
    for col in ("dataset_id", "sha256", "job_id", "idempotency_key"):
        if hasattr(row, col):
            out[col] = getattr(row, col)
    return out


def split_caption_tags(caption: str | None) -> list[str]:
    if not caption:
        return []
    parts = [seg.strip() for seg in re.split(r"[,，\n]+", caption)]
    return [p for p in parts if p]


def _normalize_tag_key(tag: str) -> str:
    return re.sub(r"\s+", " ", tag.strip()).lower()


def _recompute_dataset_summary_in_session(session, owner_id: str, dataset_row: TrainDatasetRow) -> None:
    """Recompute dataset summary counters atomically inside the active transaction."""
    items = session.scalars(
        select(TrainDatasetItemRow)
        .where(
            TrainDatasetItemRow.owner_id == owner_id,
            TrainDatasetItemRow.dataset_id == dataset_row.id,
            TrainDatasetItemRow.state == "ready",
        )
        .order_by(TrainDatasetItemRow.created_at.asc(), TrainDatasetItemRow.id.asc())
    ).all()

    image_count = len(items)
    included_count = 0
    captioned_count = 0
    total_bytes = 0
    cover_ids: list[str] = []
    for item in items:
        idata = item.data if isinstance(item.data, dict) else {}
        if idata.get("included", True):
            included_count += 1
        if str(idata.get("caption") or "").strip():
            captioned_count += 1
        try:
            total_bytes += max(0, int(idata.get("size_bytes") or 0))
        except (TypeError, ValueError):
            pass
        if len(cover_ids) < 4:
            cover_ids.append(item.id)

    data = dict(dataset_row.data or {})
    data["image_count"] = image_count
    data["included_count"] = included_count
    data["captioned_count"] = captioned_count
    data["total_bytes"] = total_bytes
    current_cover = data.get("cover_item_id")
    if current_cover not in {item.id for item in items}:
        data["cover_item_id"] = cover_ids[0] if cover_ids else None
    data["cover_item_ids"] = cover_ids
    dataset_row.data = data
    dataset_row.updated_at = utcnow()


class TrainRepository:
    """Owner-scoped transactional repository for LoRA datasets and items."""

    def __init__(self, store: Store):
        self.store = store
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        with self.store.schema_lock():
            Base.metadata.create_all(self.store.engine, tables=TRAIN_TABLES, checkfirst=True)

    # ── Datasets ──────────────────────────────────────────────────────────────

    def create_dataset(
        self,
        owner_id: str,
        data: dict[str, Any],
        *,
        state: str = "ready",
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        rid = dataset_id or f"tds_{uuid.uuid4().hex[:24]}"
        payload = copy.deepcopy(data)
        payload.setdefault("image_count", 0)
        payload.setdefault("included_count", 0)
        payload.setdefault("captioned_count", 0)
        payload.setdefault("total_bytes", 0)
        payload.setdefault("cover_item_id", None)
        payload.setdefault("cover_item_ids", [])
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = TrainDatasetRow(
                id=rid,
                owner_id=owner_id,
                state=state,
                version=0,
                data=payload,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            session.commit()
            return _serialize_row(row)  # type: ignore[return-value]

    def list_datasets(self, owner_id: str, *, include_deleted: bool = False) -> list[dict[str, Any]]:
        with self.store.db_lock(), self.store.Session() as session:
            stmt = select(TrainDatasetRow).where(TrainDatasetRow.owner_id == owner_id)
            if not include_deleted:
                stmt = stmt.where(TrainDatasetRow.state != "deleted")
            stmt = stmt.order_by(TrainDatasetRow.created_at.desc(), TrainDatasetRow.id.desc())
            rows = session.scalars(stmt).all()
            return [_serialize_row(r) for r in rows if r is not None]

    def count_active_datasets(self, owner_id: str, *, drive_account_id: str | None = None) -> int:
        with self.store.db_lock(), self.store.Session() as session:
            rows = session.scalars(
                select(TrainDatasetRow).where(
                    TrainDatasetRow.owner_id == owner_id,
                    TrainDatasetRow.state != "deleted",
                )
            ).all()
            if drive_account_id is None:
                return len(rows)
            return sum(
                1
                for row in rows
                if isinstance(row.data, dict) and row.data.get("drive_account_id") == drive_account_id
            )

    def get_dataset(
        self,
        owner_id: str,
        dataset_id: str,
        *,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            row = session.get(TrainDatasetRow, dataset_id)
            if row is None or row.owner_id != owner_id:
                return None
            if not include_deleted and row.state == "deleted":
                return None
            return _serialize_row(row)

    def update_dataset(
        self,
        owner_id: str,
        dataset_id: str,
        patch: dict[str, Any],
        *,
        state: str | None = None,
    ) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.get(TrainDatasetRow, dataset_id)
            if row is None or row.owner_id != owner_id or row.state == "deleted":
                return None
            data = dict(row.data or {})
            for k, v in patch.items():
                if k not in _RESERVED:
                    data[k] = copy.deepcopy(v)
            row.data = data
            if state is not None:
                row.state = state
            row.version = int(row.version or 0) + 1
            row.updated_at = utcnow()
            session.commit()
            return _serialize_row(row)

    def delete_dataset_record(
        self,
        owner_id: str,
        dataset_id: str,
        *,
        referenced_item_ids: set[str] | None = None,
    ) -> dict[str, Any] | None:
        """Delete dataset and unreferenced items; soft-delete items referenced by active/resumable runs."""
        referenced = referenced_item_ids or set()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            ds = session.get(TrainDatasetRow, dataset_id)
            if ds is None or ds.owner_id != owner_id or ds.state == "deleted":
                return None
            items = session.scalars(
                select(TrainDatasetItemRow).where(
                    TrainDatasetItemRow.owner_id == owner_id,
                    TrainDatasetItemRow.dataset_id == dataset_id,
                    TrainDatasetItemRow.state != "deleted",
                )
            ).all()
            deleted_items: list[dict[str, Any]] = []
            soft_deleted_items: list[dict[str, Any]] = []
            now = utcnow()
            for item in items:
                serialized = _serialize_row(item)
                if item.id in referenced:
                    item.state = "soft_deleted"
                    item.version = int(item.version or 0) + 1
                    item.updated_at = now
                    if serialized:
                        soft_deleted_items.append(serialized)
                else:
                    item.state = "deleted"
                    item.version = int(item.version or 0) + 1
                    item.updated_at = now
                    if serialized:
                        deleted_items.append(serialized)

            ds.state = "deleted"
            ds.version = int(ds.version or 0) + 1
            ds.updated_at = now
            ds_out = _serialize_row(ds)
            session.commit()
            return {
                "dataset": ds_out,
                "deleted_items": deleted_items,
                "soft_deleted_items": soft_deleted_items,
            }

    # ── Dataset Items ─────────────────────────────────────────────────────────

    def count_ready_items(self, owner_id: str, dataset_id: str) -> int:
        with self.store.db_lock(), self.store.Session() as session:
            count = session.scalar(
                select(func.count())
                .select_from(TrainDatasetItemRow)
                .where(
                    TrainDatasetItemRow.owner_id == owner_id,
                    TrainDatasetItemRow.dataset_id == dataset_id,
                    TrainDatasetItemRow.state == "ready",
                )
            )
            return int(count or 0)

    def find_item_by_sha256(self, owner_id: str, dataset_id: str, sha256: str) -> dict[str, Any] | None:
        if not sha256:
            return None
        with self.store.db_lock(), self.store.Session() as session:
            row = session.scalars(
                select(TrainDatasetItemRow).where(
                    TrainDatasetItemRow.owner_id == owner_id,
                    TrainDatasetItemRow.dataset_id == dataset_id,
                    TrainDatasetItemRow.sha256 == sha256.lower(),
                    TrainDatasetItemRow.state == "ready",
                )
            ).first()
            return _serialize_row(row)

    def get_item(self, owner_id: str, dataset_id: str, item_id: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            row = session.get(TrainDatasetItemRow, item_id)
            if (
                row is None
                or row.owner_id != owner_id
                or row.dataset_id != dataset_id
                or row.state != "ready"
            ):
                return None
            return _serialize_row(row)

    def list_ready_items(self, owner_id: str, dataset_id: str) -> list[dict[str, Any]]:
        with self.store.db_lock(), self.store.Session() as session:
            rows = session.scalars(
                select(TrainDatasetItemRow)
                .where(
                    TrainDatasetItemRow.owner_id == owner_id,
                    TrainDatasetItemRow.dataset_id == dataset_id,
                    TrainDatasetItemRow.state == "ready",
                )
                .order_by(TrainDatasetItemRow.created_at.desc(), TrainDatasetItemRow.id.desc())
            ).all()
            return [_serialize_row(r) for r in rows if r is not None]

    def create_item_atomic(
        self,
        owner_id: str,
        dataset_id: str,
        *,
        item_id: str | None = None,
        sha256: str,
        data: dict[str, Any],
        max_images: int,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Atomically insert an item (checking sha256 dedup & max_images) and update dataset counters.

        Returns ``(item_dict, None)`` on insert, ``(existing_item, "duplicate")`` on sha256 dedup,
        or raises ``APIError`` on missing dataset / quota exceeded.
        """
        rid = item_id or f"tdi_{uuid.uuid4().hex[:24]}"
        norm_sha = sha256.lower()
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            ds = session.get(TrainDatasetRow, dataset_id)
            if ds is None or ds.owner_id != owner_id or ds.state == "deleted":
                raise APIError("NOT_FOUND", "数据集不存在或已删除", 404)

            existing = session.scalars(
                select(TrainDatasetItemRow).where(
                    TrainDatasetItemRow.owner_id == owner_id,
                    TrainDatasetItemRow.dataset_id == dataset_id,
                    TrainDatasetItemRow.sha256 == norm_sha,
                    TrainDatasetItemRow.state == "ready",
                )
            ).first()
            if existing is not None:
                return _serialize_row(existing), "duplicate"

            current_count = int(
                session.scalar(
                    select(func.count())
                    .select_from(TrainDatasetItemRow)
                    .where(
                        TrainDatasetItemRow.owner_id == owner_id,
                        TrainDatasetItemRow.dataset_id == dataset_id,
                        TrainDatasetItemRow.state == "ready",
                    )
                )
                or 0
            )
            if current_count >= max_images:
                raise APIError(
                    "DATASET_MAX_IMAGES_EXCEEDED",
                    f"单个数据集最多包含 {max_images} 张图片，当前已达上限",
                    409,
                )

            payload = copy.deepcopy(data)
            payload.setdefault("included", True)
            payload.setdefault("caption", "")
            payload.setdefault("caption_source", "empty")
            payload.setdefault("quality_warnings", [])
            row = TrainDatasetItemRow(
                id=rid,
                owner_id=owner_id,
                dataset_id=dataset_id,
                sha256=norm_sha,
                state="ready",
                version=1,
                data=payload,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            session.flush()
            _recompute_dataset_summary_in_session(session, owner_id, ds)
            session.commit()
            return _serialize_row(row), None

    def update_item_with_version(
        self,
        owner_id: str,
        dataset_id: str,
        item_id: str,
        *,
        expected_version: int,
        caption: str | None = None,
        included: bool | None = None,
        caption_source: str | None = None,
    ) -> dict[str, Any]:
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            ds = session.get(TrainDatasetRow, dataset_id)
            if ds is None or ds.owner_id != owner_id or ds.state == "deleted":
                raise APIError("NOT_FOUND", "数据集不存在或已删除", 404)
            row = session.get(TrainDatasetItemRow, item_id)
            if (
                row is None
                or row.owner_id != owner_id
                or row.dataset_id != dataset_id
                or row.state != "ready"
            ):
                raise APIError("NOT_FOUND", "数据集条目不存在", 404)
            current_ver = int(row.version or 0)
            if current_ver != expected_version:
                raise APIError(
                    "VERSION_CONFLICT",
                    f"条目已被其他操作更新（当前版本 v{current_ver}，提交版本 v{expected_version}），请刷新后重试",
                    409,
                    detail={"current_version": current_ver, "item": _serialize_row(row)},
                )
            data = dict(row.data or {})
            changed = False
            if caption is not None:
                norm_cap = caption.strip()
                if data.get("caption", "") != norm_cap:
                    data["caption"] = norm_cap
                    data["caption_source"] = caption_source or ("manual" if norm_cap else "empty")
                    data["caption_updated_at"] = utc_isoformat(now)
                    changed = True
            if included is not None and bool(data.get("included", True)) != bool(included):
                data["included"] = bool(included)
                changed = True
            if changed:
                row.data = data
                row.version = current_ver + 1
                row.updated_at = now
                session.flush()
                _recompute_dataset_summary_in_session(session, owner_id, ds)
            session.commit()
            return _serialize_row(row)  # type: ignore[return-value]

    def delete_item_atomic(
        self,
        owner_id: str,
        dataset_id: str,
        item_id: str,
        *,
        referenced: bool = False,
    ) -> dict[str, Any]:
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            ds = session.get(TrainDatasetRow, dataset_id)
            if ds is None or ds.owner_id != owner_id or ds.state == "deleted":
                raise APIError("NOT_FOUND", "数据集不存在或已删除", 404)
            row = session.get(TrainDatasetItemRow, item_id)
            if (
                row is None
                or row.owner_id != owner_id
                or row.dataset_id != dataset_id
                or row.state != "ready"
            ):
                raise APIError("NOT_FOUND", "数据集条目不存在", 404)
            snapshot = _serialize_row(row)
            row.state = "soft_deleted" if referenced else "deleted"
            row.version = int(row.version or 0) + 1
            row.updated_at = now
            session.flush()
            _recompute_dataset_summary_in_session(session, owner_id, ds)
            session.commit()
            return {
                "item": snapshot,
                "soft_deleted": referenced,
                "dataset": _serialize_row(ds),
            }

    def batch_edit_captions_atomic(
        self,
        owner_id: str,
        dataset_id: str,
        *,
        action: str,
        item_ids: list[str] | None = None,
        trigger_word: str | None = None,
        tags: list[str] | None = None,
        find: str | None = None,
        replace: str | None = None,
        text_value: str | None = None,
        included: bool | None = None,
        case_sensitive: bool = False,
    ) -> dict[str, Any]:
        """Batch-edit captions or inclusion flags, atomically incrementing `version` on EVERY modified row."""
        now = utcnow()
        now_iso = utc_isoformat(now)
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            ds = session.get(TrainDatasetRow, dataset_id)
            if ds is None or ds.owner_id != owner_id or ds.state == "deleted":
                raise APIError("NOT_FOUND", "数据集不存在或已删除", 404)

            stmt = select(TrainDatasetItemRow).where(
                TrainDatasetItemRow.owner_id == owner_id,
                TrainDatasetItemRow.dataset_id == dataset_id,
                TrainDatasetItemRow.state == "ready",
            )
            if item_ids:
                stmt = stmt.where(TrainDatasetItemRow.id.in_(list(item_ids)))
            rows = session.scalars(stmt).all()

            ds_trigger = str((ds.data or {}).get("trigger_word") or "").strip()
            effective_trigger = (trigger_word if trigger_word is not None else ds_trigger).strip()
            remove_keys = {_normalize_tag_key(t) for t in (tags or []) if str(t or "").strip()}

            updated_ids: list[str] = []
            skipped_count = 0

            for row in rows:
                data = dict(row.data or {})
                old_caption = str(data.get("caption") or "")
                old_included = bool(data.get("included", True))
                new_caption = old_caption
                new_included = old_included

                if action == "prepend_trigger":
                    if not effective_trigger:
                        raise APIError("VALIDATION_ERROR", "请先设置触发词后再执行触发词前置", 422)
                    parts = split_caption_tags(old_caption)
                    trig_key = _normalize_tag_key(effective_trigger)
                    # Idempotent: if already first token (case-insensitive), leave unchanged;
                    # if present later, move to front; otherwise prepend.
                    if parts and _normalize_tag_key(parts[0]) == trig_key:
                        new_caption = old_caption
                    else:
                        filtered = [p for p in parts if _normalize_tag_key(p) != trig_key]
                        new_caption = ", ".join([effective_trigger, *filtered]) if filtered else effective_trigger
                elif action == "remove_tags":
                    if not remove_keys:
                        raise APIError("VALIDATION_ERROR", "请提供至少一个要移除的标签", 422)
                    parts = split_caption_tags(old_caption)
                    kept = [p for p in parts if _normalize_tag_key(p) not in remove_keys]
                    if len(kept) != len(parts):
                        new_caption = ", ".join(kept)
                elif action == "find_replace":
                    needle = str(find or "")
                    if not needle:
                        raise APIError("VALIDATION_ERROR", "查找内容不能为空", 422)
                    repl = str(replace or "")
                    if case_sensitive:
                        new_caption = old_caption.replace(needle, repl).strip()
                    else:
                        new_caption = re.sub(re.escape(needle), lambda _: repl, old_caption, flags=re.IGNORECASE).strip()
                elif action == "append_prefix":
                    prefix = str(text_value or "").strip()
                    if not prefix:
                        raise APIError("VALIDATION_ERROR", "前缀内容不能为空", 422)
                    if not old_caption.strip():
                        new_caption = prefix
                    elif not old_caption.strip().lower().startswith(prefix.lower()):
                        new_caption = f"{prefix}, {old_caption.strip()}"
                elif action == "append_suffix":
                    suffix = str(text_value or "").strip()
                    if not suffix:
                        raise APIError("VALIDATION_ERROR", "后缀内容不能为空", 422)
                    if not old_caption.strip():
                        new_caption = suffix
                    elif not old_caption.strip().lower().endswith(suffix.lower()):
                        new_caption = f"{old_caption.strip()}, {suffix}"
                elif action == "set_included":
                    if included is None:
                        raise APIError("VALIDATION_ERROR", "请指定 included 布尔值", 422)
                    new_included = bool(included)
                else:
                    raise APIError("VALIDATION_ERROR", f"不支持的批量编辑动作: {action}", 422)

                changed = (new_caption != old_caption) or (new_included != old_included)
                if changed:
                    if new_caption != old_caption:
                        data["caption"] = new_caption
                        data["caption_source"] = "manual" if new_caption else "empty"
                        data["caption_updated_at"] = now_iso
                    if new_included != old_included:
                        data["included"] = new_included
                    row.data = data
                    row.version = int(row.version or 0) + 1
                    row.updated_at = now
                    updated_ids.append(row.id)
                else:
                    skipped_count += 1

            if updated_ids:
                session.flush()
                _recompute_dataset_summary_in_session(session, owner_id, ds)
            session.commit()
            return {
                "updated_count": len(updated_ids),
                "skipped_count": skipped_count,
                "updated_item_ids": updated_ids,
                "dataset": _serialize_row(ds),
            }

    def reconcile_dataset_counters(self, owner_id: str, dataset_id: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            ds = session.get(TrainDatasetRow, dataset_id)
            if ds is None or ds.owner_id != owner_id or ds.state == "deleted":
                return None
            _recompute_dataset_summary_in_session(session, owner_id, ds)
            session.commit()
            return _serialize_row(ds)


def compute_tag_frequencies(items: list[dict[str, Any]], *, top_n: int = 60) -> list[dict[str, Any]]:
    """Compute top comma-separated tag frequencies across ready items."""
    counts: Counter[str] = Counter()
    display: dict[str, str] = {}
    for item in items:
        seen_in_item: set[str] = set()
        for raw_tag in split_caption_tags(item.get("caption")):
            key = _normalize_tag_key(raw_tag)
            if not key or key in seen_in_item:
                continue
            seen_in_item.add(key)
            counts[key] += 1
            display.setdefault(key, raw_tag)
    total = max(1, len(items))
    return [
        {
            "tag": display[key],
            "count": count,
            "ratio": round(count / total, 4),
        }
        for key, count in counts.most_common(top_n)
    ]
