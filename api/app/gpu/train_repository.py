"""LoRA Training Studio ORM models and transactional repository (Stages 1 & 2)."""

from __future__ import annotations

import copy
import re
import time
import uuid
from collections import Counter
from typing import Any, Callable, Mapping

from sqlalchemy import Index, Integer, String, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from app import db as db_module
from app.db import Base, CommonMixin, Store, utc_isoformat, utcnow
from app.errors import APIError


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


class TrainRunRow(CommonMixin, Base):
    __tablename__ = "train_runs"
    dataset_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    job_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    parent_run_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(200), nullable=True)
    __table_args__ = (
        Index("ix_train_runs_owner_created", "owner_id", "created_at"),
        Index("ix_train_runs_owner_state", "owner_id", "state"),
        Index(
            "uq_train_runs_owner_idempotency",
            "owner_id",
            "idempotency_key",
            unique=True,
            sqlite_where=text("idempotency_key IS NOT NULL"),
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
    )


class TrainCheckpointRow(CommonMixin, Base):
    __tablename__ = "train_checkpoints"
    run_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    step: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    __table_args__ = (
        Index("ix_train_checkpoints_run_state", "run_id", "state"),
        Index("ix_train_checkpoints_run_step", "run_id", "step"),
    )


class FizgigSessionRow(CommonMixin, Base):
    __tablename__ = "fizgig_sessions"
    run_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    job_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    instance_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    lease_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(200), nullable=True)
    __table_args__ = (
        Index("ix_fizgig_sessions_owner_state", "owner_id", "state"),
        Index(
            "uq_fizgig_sessions_owner_idempotency",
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
    "train_runs": TrainRunRow,
    "train_checkpoints": TrainCheckpointRow,
    "fizgig_sessions": FizgigSessionRow,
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
    for col in (
        "dataset_id",
        "sha256",
        "job_id",
        "parent_run_id",
        "run_id",
        "step",
        "instance_id",
        "lease_id",
        "idempotency_key",
    ):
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


ACTIVE_IMPORT_STATES = frozenset({"uploading_chunks", "queued", "processing"})
TERMINAL_IMPORT_STATES = frozenset({"completed", "failed", "cancelled", "expired"})

ACTIVE_TRAIN_RUN_STATES = frozenset({"queued", "running", "stopping"})
RESUMABLE_TRAIN_RUN_STATES = frozenset({"interrupted_resumable", "stopped_early"})
TERMINAL_TRAIN_RUN_STATES = frozenset({"completed", "stopped_early", "interrupted_resumable", "failed", "cancelled"})

ACTIVE_FIZGIG_SESSION_STATES = frozenset({
    "starting",
    "preparing",
    "ready",
    "training",
    "suspended_for_headless",
    "draining",
})
TERMINAL_FIZGIG_SESSION_STATES = frozenset({"closed", "failed"})

MAX_LOSS_HISTORY_POINTS = 1000
MAX_TAIL_LOG_LINES = 200
MAX_TAIL_LOG_LINE_BYTES = 512

# Minimum GPU VRAM (GiB) per target training architecture (Spec §5.3 & PoC-7)
TRAINING_ARCH_MIN_VRAM_GB: dict[str, int] = {
    "anima": 15,
    "krea2": 24,
    "moss": 24,
    "moss_image": 24,
    "minimax_h3": 24,
}

GPU_VRAM_GB: dict[str, int] = {
    "T4": 15,
    "V100": 16,
    "P100": 16,
    "L4": 24,
    "G4": 96,
    "A100": 40,
    "H100": 80,
}

_SENSITIVE_LOG_RE = re.compile(
    r"(?:(?:[?&](?:access_token|token|key|sig|signature|upload_id|X-Goog-Signature|auth)=[^&\s]+)|(?:Bearer\s+[A-Za-z0-9._\-+/=]+))",
    re.IGNORECASE,
)


def downsample_loss_history(points: list[dict[str, Any]], *, max_points: int = MAX_LOSS_HISTORY_POINTS) -> list[dict[str, Any]]:
    """Keep loss_history bounded to at most max_points via uniform-stride averaging."""
    if len(points) <= max_points:
        return list(points)
    if max_points <= 1:
        return list(points[-1:])
    stride = len(points) / float(max_points)
    merged: list[dict[str, Any]] = []
    for idx in range(max_points):
        start = int(idx * stride)
        end = max(start + 1, int((idx + 1) * stride))
        bucket = points[start:end]
        if not bucket:
            continue
        last = bucket[-1]
        losses = [float(p["loss"]) for p in bucket if isinstance(p.get("loss"), (int, float))]
        entry = dict(last)
        if losses:
            entry["loss"] = round(sum(losses) / len(losses), 6)
        merged.append(entry)
    return merged


def sanitize_tail_log_lines(lines: list[Any], *, max_lines: int = MAX_TAIL_LOG_LINES) -> list[str]:
    """Redact query tokens/credentials and cap line length & count."""
    cleaned: list[str] = []
    for raw in lines[-max_lines:]:
        line = _SENSITIVE_LOG_RE.sub("[REDACTED]", str(raw or "")).replace("\r", "").strip()
        if not line:
            continue
        encoded = line.encode("utf-8", errors="ignore")
        if len(encoded) > MAX_TAIL_LOG_LINE_BYTES:
            line = encoded[:MAX_TAIL_LOG_LINE_BYTES].decode("utf-8", errors="ignore")
        cleaned.append(line)
    return cleaned[-max_lines:]


def training_min_vram_gb(job_or_config: Mapping[str, Any] | None) -> int:
    """Resolve minimum VRAM requirement (GiB) for a training job or session."""
    if not isinstance(job_or_config, Mapping):
        return 15
    snapshot = job_or_config.get("snapshot") if isinstance(job_or_config.get("snapshot"), Mapping) else {}
    policy = job_or_config.get("execution_policy") if isinstance(job_or_config.get("execution_policy"), Mapping) else {}
    for candidate in (
        job_or_config.get("min_vram_gb"),
        snapshot.get("min_vram_gb"),
        policy.get("min_vram_gb"),
    ):
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and candidate > 0:
            return int(candidate)
    arches: list[str] = []
    for raw in (
        job_or_config.get("arch"),
        snapshot.get("arch"),
        policy.get("arch"),
    ):
        if isinstance(raw, str) and raw.strip():
            arches.append(raw.strip().lower())
    for raw_list in (
        job_or_config.get("arch_list"),
        snapshot.get("arch_list"),
        policy.get("arch_list"),
    ):
        if isinstance(raw_list, (list, tuple)):
            for item in raw_list:
                if isinstance(item, str) and item.strip():
                    arches.append(item.strip().lower())
    if not arches:
        return 15
    return max(TRAINING_ARCH_MIN_VRAM_GB.get(arch, 15) for arch in arches)


def spec_meets_training_vram(spec: Mapping[str, Any] | None, min_vram_gb: int) -> bool:
    """Return True if a GPU spec satisfies the architecture minimum VRAM threshold."""
    if not isinstance(spec, Mapping):
        return False
    inner = spec.get("key") if isinstance(spec.get("key"), Mapping) else spec
    if not isinstance(inner, Mapping):
        return False
    if str(inner.get("variant") or "").upper() != "VARIANT_GPU":
        return False
    accel = str(inner.get("accelerator") or "").upper()
    vram = GPU_VRAM_GB.get(accel)
    if vram is None:
        return True
    return vram >= int(min_vram_gb)


def is_uncleaned_train_run_row(row: TrainRunRow) -> bool:
    """Return True if a train_run still holds active work, resumable state, or uncleaned Drive artifacts."""
    if row.state == "deleted":
        return False
    data = row.data if isinstance(row.data, dict) else {}
    if row.state in ACTIVE_TRAIN_RUN_STATES:
        return True
    if row.state == "interrupted_resumable":
        return True
    if row.state == "stopped_early" and data.get("latest_verified_state_folder_id") and not data.get("artifacts_cleaned"):
        return True
    if data.get("artifacts_cleaned") is True:
        return False
    return bool(data.get("drive_run_folder_id")) or row.state in {"completed", "stopped_early"}


def is_resumable_or_active_train_run_row(row: TrainRunRow) -> bool:
    """Return True if a train_run is active or can still be resumed from a verified state."""
    if row.state in ACTIVE_TRAIN_RUN_STATES:
        return True
    data = row.data if isinstance(row.data, dict) else {}
    if row.state == "interrupted_resumable":
        return True
    if row.state == "stopped_early" and data.get("latest_verified_state_folder_id") and not data.get("artifacts_cleaned"):
        return True
    return False


def _default_stop_control() -> dict[str, Any]:
    return {
        "requested_mode": None,
        "requested_reason": None,
        "requested_at": None,
        "grace_deadline_epoch": None,
        "ack_at": None,
        "command_id": None,
    }


def apply_training_stop_control_in_tx(
    session,
    owner_id: str,
    *,
    mode: str,
    reason: str,
    now: float,
    grace_deadline_epoch: float | None = None,
    run_id: str | None = None,
    job_id: str | None = None,
    instance_id: str | None = None,
) -> dict[str, list[str]]:
    """Atomically persist stop_control onto matching active train_runs & fizgig_sessions.

    Enforces stop priority: ``force_abort`` always preempts ``save_and_stop`` and
    is never downgraded back to ``save_and_stop``.
    """
    if mode not in {"save_and_stop", "force_abort"}:
        raise ValueError(f"unsupported stop mode: {mode}")
    updated_runs: list[str] = []
    updated_sessions: list[str] = []
    ts_now = utcnow()

    run_stmt = select(TrainRunRow).where(
        TrainRunRow.owner_id == owner_id,
        TrainRunRow.state.in_(tuple(ACTIVE_TRAIN_RUN_STATES)),
    )
    for row in session.scalars(run_stmt).all():
        rdata = copy.deepcopy(row.data if isinstance(row.data, dict) else {})
        matched = (
            (run_id is not None and row.id == run_id)
            or (job_id is not None and row.job_id == job_id)
            or (instance_id is not None and rdata.get("instance_id") == instance_id)
        )
        if not matched:
            continue
        sc = dict(rdata.get("stop_control") or _default_stop_control())
        existing_mode = sc.get("requested_mode")
        if existing_mode == "force_abort" and mode != "force_abort":
            continue
        if existing_mode == mode and sc.get("requested_reason") == reason:
            if grace_deadline_epoch is not None and (
                sc.get("grace_deadline_epoch") is None
                or float(grace_deadline_epoch) < float(sc["grace_deadline_epoch"])
            ):
                sc["grace_deadline_epoch"] = float(grace_deadline_epoch)
                rdata["stop_control"] = sc
                row.data = rdata
                row.version = int(row.version or 0) + 1
                row.updated_at = ts_now
                updated_runs.append(row.id)
            continue
        sc.update(
            requested_mode=mode,
            requested_reason=reason,
            requested_at=float(now),
            grace_deadline_epoch=(
                float(now) if mode == "force_abort" else (float(grace_deadline_epoch) if grace_deadline_epoch is not None else sc.get("grace_deadline_epoch"))
            ),
            ack_at=None,
            command_id=f"cmd-{uuid.uuid4().hex[:12]}",
        )
        rdata["stop_control"] = sc
        rdata["stop_reason"] = reason
        row.state = "stopping"
        row.data = rdata
        row.version = int(row.version or 0) + 1
        row.updated_at = ts_now
        updated_runs.append(row.id)

    sess_stmt = select(FizgigSessionRow).where(
        FizgigSessionRow.owner_id == owner_id,
        FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)),
    )
    for srow in session.scalars(sess_stmt).all():
        sdata = copy.deepcopy(srow.data if isinstance(srow.data, dict) else {})
        matched = (
            (run_id is not None and srow.run_id == run_id)
            or (job_id is not None and srow.job_id == job_id)
            or (instance_id is not None and srow.instance_id == instance_id)
        )
        if not matched:
            continue
        sc = dict(sdata.get("stop_control") or _default_stop_control())
        if sc.get("requested_mode") == "force_abort" and mode != "force_abort":
            continue
        sc.update(
            requested_mode=mode,
            requested_reason=reason,
            requested_at=float(now),
            grace_deadline_epoch=(
                float(now) if mode == "force_abort" else (float(grace_deadline_epoch) if grace_deadline_epoch is not None else sc.get("grace_deadline_epoch"))
            ),
            ack_at=None,
            command_id=f"cmd-{uuid.uuid4().hex[:12]}",
        )
        sdata["stop_control"] = sc
        sdata["close_reason"] = reason
        if mode == "force_abort":
            sdata["force_stop"] = True
        srow.state = "draining"
        srow.data = sdata
        srow.version = int(srow.version or 0) + 1
        srow.updated_at = ts_now
        updated_sessions.append(srow.id)

    return {"runs": updated_runs, "sessions": updated_sessions}


def sync_training_allocation_in_tx(
    session,
    owner_id: str,
    job_id: str,
    *,
    actual_spec: Mapping[str, Any] | None = None,
    account_id: str | None = None,
    instance_id: str | None = None,
    lease_id: str | None = None,
    unit_rate: float | None = None,
) -> dict[str, list[str]]:
    """Write back resolved actual_spec and final account_id after allocation/upgrade."""
    updated_runs: list[str] = []
    updated_sessions: list[str] = []
    ts_now = utcnow()
    spec_copy = copy.deepcopy(dict(actual_spec)) if isinstance(actual_spec, Mapping) else None

    for row in session.scalars(
        select(TrainRunRow).where(TrainRunRow.owner_id == owner_id, TrainRunRow.job_id == job_id)
    ).all():
        rdata = copy.deepcopy(row.data if isinstance(row.data, dict) else {})
        changed = False
        if spec_copy is not None and rdata.get("actual_spec") != spec_copy:
            rdata["actual_spec"] = copy.deepcopy(spec_copy)
            changed = True
        if account_id and rdata.get("account_id") != account_id:
            rdata["account_id"] = account_id
            changed = True
        if instance_id and rdata.get("instance_id") != instance_id:
            rdata["instance_id"] = instance_id
            changed = True
        if unit_rate is not None and rdata.get("unit_rate") != unit_rate:
            rdata["unit_rate"] = unit_rate
            changed = True
        if changed:
            row.data = rdata
            row.version = int(row.version or 0) + 1
            row.updated_at = ts_now
            updated_runs.append(row.id)

    for srow in session.scalars(
        select(FizgigSessionRow).where(FizgigSessionRow.owner_id == owner_id, FizgigSessionRow.job_id == job_id)
    ).all():
        sdata = copy.deepcopy(srow.data if isinstance(srow.data, dict) else {})
        changed = False
        if spec_copy is not None and sdata.get("actual_spec") != spec_copy:
            sdata["actual_spec"] = copy.deepcopy(spec_copy)
            changed = True
        if account_id and sdata.get("account_id") != account_id:
            sdata["account_id"] = account_id
            changed = True
        if instance_id and srow.instance_id != instance_id:
            srow.instance_id = instance_id
            sdata["instance_id"] = instance_id
            changed = True
        if lease_id and srow.lease_id != lease_id:
            srow.lease_id = lease_id
            sdata["lease_id"] = lease_id
            changed = True
        if changed:
            srow.data = sdata
            srow.version = int(srow.version or 0) + 1
            srow.updated_at = ts_now
            updated_sessions.append(srow.id)

    return {"runs": updated_runs, "sessions": updated_sessions}


def sync_training_deadlines_in_tx(
    session,
    owner_id: str,
    *,
    hard_deadline_at: float,
    soft_deadline_epoch: float,
    instance_id: str | None = None,
    job_ids: set[str] | None = None,
) -> dict[str, list[str]]:
    """Synchronize extended hard/soft deadlines onto linked active train_runs and fizgig_sessions."""
    updated_runs: list[str] = []
    updated_sessions: list[str] = []
    jids = set(job_ids or ())
    ts_now = utcnow()

    for row in session.scalars(
        select(TrainRunRow).where(
            TrainRunRow.owner_id == owner_id,
            TrainRunRow.state.in_(tuple(ACTIVE_TRAIN_RUN_STATES)),
        )
    ).all():
        rdata = copy.deepcopy(row.data if isinstance(row.data, dict) else {})
        if (row.job_id and row.job_id in jids) or (instance_id and rdata.get("instance_id") == instance_id):
            rdata["hard_deadline_at"] = float(hard_deadline_at)
            rdata["soft_deadline_epoch"] = float(soft_deadline_epoch)
            row.data = rdata
            row.version = int(row.version or 0) + 1
            row.updated_at = ts_now
            updated_runs.append(row.id)

    for srow in session.scalars(
        select(FizgigSessionRow).where(
            FizgigSessionRow.owner_id == owner_id,
            FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)),
        )
    ).all():
        if (srow.job_id and srow.job_id in jids) or (instance_id and srow.instance_id == instance_id):
            sdata = copy.deepcopy(srow.data if isinstance(srow.data, dict) else {})
            sdata["hard_deadline_at"] = float(hard_deadline_at)
            sdata["soft_deadline_epoch"] = float(soft_deadline_epoch)
            srow.data = sdata
            srow.version = int(srow.version or 0) + 1
            srow.updated_at = ts_now
            updated_sessions.append(srow.id)

    return {"runs": updated_runs, "sessions": updated_sessions}


def handle_training_runtime_missing_in_tx(
    session,
    owner_id: str,
    *,
    instance_id: str,
    job_id: str | None,
    checked_at: float,
    error_code: str = "colab_runtime_missing",
    error_message: str = "Colab 运行时已被上游回收或断开",
) -> dict[str, Any]:
    """Converge active POOL_TRAINING runs/sessions when Colab reclaims the VM (no L3)."""
    from app import telegram_notify

    ts_now = utcnow()
    resumable_runs: list[str] = []
    failed_runs: list[str] = []
    closed_sessions: list[str] = []
    aborted_checkpoints: list[str] = []

    for row in session.scalars(
        select(TrainRunRow).where(
            TrainRunRow.owner_id == owner_id,
            TrainRunRow.state.in_(tuple(ACTIVE_TRAIN_RUN_STATES)),
        )
    ).all():
        rdata = copy.deepcopy(row.data if isinstance(row.data, dict) else {})
        if not ((job_id and row.job_id == job_id) or rdata.get("instance_id") == instance_id):
            continue
        has_verified_state = bool(
            rdata.get("latest_verified_state_folder_id")
            and rdata.get("latest_verified_state_epoch") is not None
        )
        next_state = "interrupted_resumable" if has_verified_state else "failed"
        rdata["stop_reason"] = "runtime_missing"
        rdata["interrupted_at"] = float(checked_at)
        if not has_verified_state:
            rdata["error_code"] = error_code
            rdata["error_message"] = error_message
        row.state = next_state
        row.data = rdata
        row.version = int(row.version or 0) + 1
        row.updated_at = ts_now
        if has_verified_state:
            resumable_runs.append(row.id)
        else:
            failed_runs.append(row.id)

        for ckpt in session.scalars(
            select(TrainCheckpointRow).where(
                TrainCheckpointRow.owner_id == owner_id,
                TrainCheckpointRow.run_id == row.id,
                TrainCheckpointRow.state == "uploading",
            )
        ).all():
            ckdata = copy.deepcopy(ckpt.data if isinstance(ckpt.data, dict) else {})
            ckdata["abort_reason"] = "runtime_missing"
            ckpt.state = "upload_aborted"
            ckpt.data = ckdata
            ckpt.version = int(ckpt.version or 0) + 1
            ckpt.updated_at = ts_now
            aborted_checkpoints.append(ckpt.id)

        telegram_notify.notify_training_event_in_tx(
            session,
            owner_id,
            status=next_state,
            run_id=row.id,
            name=str(rdata.get("name") or row.id),
            arch=rdata.get("arch"),
            spec=rdata.get("actual_spec") or rdata.get("requested_spec"),
            verified_epoch=rdata.get("latest_verified_state_epoch"),
            cu_spent=rdata.get("cu_spent"),
            reason=error_message,
            now=checked_at,
        )

    for srow in session.scalars(
        select(FizgigSessionRow).where(
            FizgigSessionRow.owner_id == owner_id,
            FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)),
        )
    ).all():
        if not (srow.instance_id == instance_id or (job_id and srow.job_id == job_id)):
            continue
        sdata = copy.deepcopy(srow.data if isinstance(srow.data, dict) else {})
        sdata["close_reason"] = "runtime_missing"
        sdata["closed_at"] = float(checked_at)
        sdata["training_active"] = False
        srow.state = "closed"
        srow.data = sdata
        srow.version = int(srow.version or 0) + 1
        srow.updated_at = ts_now
        closed_sessions.append(srow.id)

    return {
        "resumable_runs": resumable_runs,
        "failed_runs": failed_runs,
        "closed_sessions": closed_sessions,
        "aborted_checkpoints": aborted_checkpoints,
    }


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

    # ── Chunked ZIP Dataset Imports ───────────────────────────────────────────

    def init_zip_import_atomic(
        self,
        owner_id: str,
        dataset_id: str,
        *,
        idempotency_key: str,
        data: dict[str, Any],
        max_per_user: int = 1,
        max_global: int = 2,
        before_insert: Callable[[int], None] | None = None,
        import_id: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically initialize a chunked ZIP import job with idempotency and concurrency checks."""
        idem = str(idempotency_key or "").strip()
        if not idem or len(idem) > 200:
            raise APIError("IDEMPOTENCY_KEY_REQUIRED", "写操作必须提供有效的 Idempotency-Key 请求头", 422)

        rid = import_id or f"tdimp_{uuid.uuid4().hex[:24]}"
        payload = copy.deepcopy(data)
        now = utcnow()

        def _validate_replay(existing_row: TrainDatasetImportRow) -> dict[str, Any]:
            edata = existing_row.data if isinstance(existing_row.data, dict) else {}
            if (
                existing_row.dataset_id != dataset_id
                or int(edata.get("total_bytes") or 0) != int(payload.get("total_bytes") or 0)
                or int(edata.get("chunk_size_bytes") or 0) != int(payload.get("chunk_size_bytes") or 0)
            ):
                raise APIError(
                    "IDEMPOTENCY_CONFLICT",
                    "Idempotency-Key 已绑定其他数据集或不同大小的导入作业",
                    409,
                )
            return _serialize_row(existing_row)  # type: ignore[return-value]

        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            ds = session.get(TrainDatasetRow, dataset_id)
            if ds is None or ds.owner_id != owner_id or ds.state == "deleted":
                raise APIError("NOT_FOUND", "数据集不存在或已删除", 404)

            existing = session.scalars(
                select(TrainDatasetImportRow).where(
                    TrainDatasetImportRow.owner_id == owner_id,
                    TrainDatasetImportRow.idempotency_key == idem,
                )
            ).first()
            if existing is not None:
                return _validate_replay(existing), False

            active_rows = session.scalars(
                select(TrainDatasetImportRow).where(
                    TrainDatasetImportRow.state.in_(tuple(ACTIVE_IMPORT_STATES))
                )
            ).all()

            owner_active = sum(1 for r in active_rows if r.owner_id == owner_id)
            if owner_active >= max_per_user:
                raise APIError(
                    "IMPORT_CONCURRENCY_LIMIT",
                    f"单用户同时最多允许 {max_per_user} 个在途大 ZIP 导入作业，请等待完成或取消后重试",
                    409,
                )
            if len(active_rows) >= max_global:
                raise APIError(
                    "IMPORT_GLOBAL_CONCURRENCY_LIMIT",
                    f"系统当前并发大 ZIP 导入已达上限（{max_global}），请稍后重试",
                    409,
                )

            existing_reserved = 0
            for r in active_rows:
                rdata = r.data if isinstance(r.data, dict) else {}
                try:
                    existing_reserved += max(0, int(rdata.get("reserved_disk_bytes") or 0))
                except (TypeError, ValueError):
                    pass

            if before_insert is not None:
                before_insert(existing_reserved)

            row = TrainDatasetImportRow(
                id=rid,
                owner_id=owner_id,
                dataset_id=dataset_id,
                idempotency_key=idem,
                state="uploading_chunks",
                version=1,
                data=payload,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                replay = session.scalars(
                    select(TrainDatasetImportRow).where(
                        TrainDatasetImportRow.owner_id == owner_id,
                        TrainDatasetImportRow.idempotency_key == idem,
                    )
                ).first()
                if replay is not None:
                    return _validate_replay(replay), False
                raise
            return _serialize_row(row), True  # type: ignore[return-value]

    def get_import(
        self,
        owner_id: str,
        import_id: str,
        *,
        dataset_id: str | None = None,
    ) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            row = session.get(TrainDatasetImportRow, import_id)
            if row is None or row.owner_id != owner_id:
                return None
            if dataset_id is not None and row.dataset_id != dataset_id:
                return None
            return _serialize_row(row)

    def list_imports(
        self,
        owner_id: str,
        dataset_id: str,
        *,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        with self.store.db_lock(), self.store.Session() as session:
            rows = session.scalars(
                select(TrainDatasetImportRow)
                .where(
                    TrainDatasetImportRow.owner_id == owner_id,
                    TrainDatasetImportRow.dataset_id == dataset_id,
                )
                .order_by(TrainDatasetImportRow.created_at.desc(), TrainDatasetImportRow.id.desc())
                .limit(max(1, min(int(limit or 20), 100)))
            ).all()
            return [_serialize_row(r) for r in rows if r is not None]

    def list_active_import_ids(self) -> set[str]:
        with self.store.db_lock(), self.store.Session() as session:
            rows = session.scalars(
                select(TrainDatasetImportRow.id).where(
                    TrainDatasetImportRow.state.in_(tuple(ACTIVE_IMPORT_STATES))
                )
            ).all()
            return {str(rid) for rid in rows if rid}

    def record_zip_chunk_atomic(
        self,
        owner_id: str,
        dataset_id: str,
        import_id: str,
        *,
        chunk_idx: int,
        offset: int,
        size: int,
        sha256: str,
        now_epoch: float,
        commit_file_fn: Callable[[], None],
    ) -> dict[str, Any]:
        """Atomically verify state & chunk bounds, commit part file via os.replace, and record chunk metadata."""
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.get(TrainDatasetImportRow, import_id)
            if row is None or row.owner_id != owner_id or row.dataset_id != dataset_id:
                raise APIError("NOT_FOUND", "导入作业不存在", 404)
            if row.state != "uploading_chunks":
                raise APIError(
                    "IMPORT_NOT_ACCEPTING_CHUNKS",
                    f"导入作业当前状态为 {row.state}，不再接收新分片",
                    409,
                )
            data = dict(row.data or {})
            expires_at = float(data.get("expires_at") or 0)
            if expires_at > 0 and now_epoch > expires_at:
                raise APIError("IMPORT_EXPIRED", "分片上传会话已过期，请重新初始化导入", 409)

            expected_count = int(data.get("expected_chunk_count") or 0)
            chunk_size_bytes = int(data.get("chunk_size_bytes") or 0)
            total_bytes = int(data.get("total_bytes") or 0)
            if chunk_idx < 0 or chunk_idx >= expected_count:
                raise APIError(
                    "INVALID_CHUNK_INDEX",
                    f"分片序号 {chunk_idx} 越界（有效范围 0..{max(0, expected_count - 1)}）",
                    422,
                )
            expected_offset = chunk_idx * chunk_size_bytes
            if offset != expected_offset:
                raise APIError(
                    "CHUNK_OFFSET_MISMATCH",
                    f"分片偏移不匹配：期望 {expected_offset}，实际 {offset}",
                    422,
                )
            expected_size = min(chunk_size_bytes, total_bytes - expected_offset)
            if size != expected_size:
                raise APIError(
                    "CHUNK_SIZE_MISMATCH",
                    f"分片长度不匹配：期望 {expected_size} 字节，实际 {size} 字节",
                    422,
                )

            # Atomic rename `.tmp` -> `chunks/<idx>.part` happens inside the exclusive DB transaction
            # so `complete` cannot race with an in-flight chunk commit.
            commit_file_fn()

            received = dict(data.get("received_chunks") or {})
            received[str(chunk_idx)] = {
                "offset": offset,
                "size": size,
                "sha256": sha256.lower(),
                "received_at": utc_isoformat(now),
            }
            data["received_chunks"] = received
            data["received_bytes"] = sum(
                int(meta.get("size") or 0) for meta in received.values() if isinstance(meta, dict)
            )
            row.data = data
            row.version = int(row.version or 0) + 1
            row.updated_at = now
            session.commit()
            return _serialize_row(row)  # type: ignore[return-value]

    def complete_zip_import_atomic(
        self,
        owner_id: str,
        dataset_id: str,
        import_id: str,
        *,
        now_epoch: float,
        verify_parts_fn: Callable[[dict[str, Any], int], None],
    ) -> dict[str, Any]:
        """Atomically verify all chunks are contiguous and present on disk, then transition to `queued`."""
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.get(TrainDatasetImportRow, import_id)
            if row is None or row.owner_id != owner_id or row.dataset_id != dataset_id:
                raise APIError("NOT_FOUND", "导入作业不存在", 404)
            if row.state in {"queued", "processing", "completed"}:
                return _serialize_row(row)  # type: ignore[return-value]
            if row.state != "uploading_chunks":
                raise APIError(
                    "IMPORT_INVALID_STATE",
                    f"导入作业当前状态为 {row.state}，无法提交解包",
                    409,
                )
            data = dict(row.data or {})
            expires_at = float(data.get("expires_at") or 0)
            if expires_at > 0 and now_epoch > expires_at:
                raise APIError("IMPORT_EXPIRED", "分片上传会话已过期，无法提交解包", 409)

            expected_count = int(data.get("expected_chunk_count") or 0)
            chunk_size_bytes = int(data.get("chunk_size_bytes") or 0)
            total_bytes = int(data.get("total_bytes") or 0)
            received = data.get("received_chunks") if isinstance(data.get("received_chunks"), dict) else {}

            missing: list[int] = []
            running_offset = 0
            for idx in range(expected_count):
                meta = received.get(str(idx))
                if not isinstance(meta, dict):
                    missing.append(idx)
                    continue
                if int(meta.get("offset", -1)) != running_offset:
                    raise APIError(
                        "INCOMPLETE_CHUNKS",
                        f"分片 #{idx} 偏移不连续（期望 {running_offset}）",
                        422,
                        detail={"missing_chunks": [idx]},
                    )
                expected_sz = min(chunk_size_bytes, total_bytes - running_offset)
                if int(meta.get("size", -1)) != expected_sz:
                    raise APIError(
                        "INCOMPLETE_CHUNKS",
                        f"分片 #{idx} 字节长度不匹配（期望 {expected_sz}）",
                        422,
                        detail={"missing_chunks": [idx]},
                    )
                running_offset += expected_sz

            if missing:
                raise APIError(
                    "INCOMPLETE_CHUNKS",
                    f"仍有 {len(missing)} 个分片未上传完成",
                    422,
                    detail={"missing_chunks": missing[:100]},
                )
            if running_offset != total_bytes:
                raise APIError(
                    "INCOMPLETE_CHUNKS",
                    f"分片总字节数 ({running_offset}) 与声明总大小 ({total_bytes}) 不一致",
                    422,
                )

            verify_parts_fn(received, expected_count)

            data["received_bytes"] = total_bytes
            data["queued_at"] = utc_isoformat(now)
            row.data = data
            row.state = "queued"
            row.version = int(row.version or 0) + 1
            row.updated_at = now
            session.commit()
            return _serialize_row(row)  # type: ignore[return-value]

    def cancel_import_atomic(
        self,
        owner_id: str,
        dataset_id: str,
        import_id: str,
    ) -> tuple[dict[str, Any], bool, bool]:
        """Cancel an active import job. Returns ``(record, changed, was_processing)``."""
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.get(TrainDatasetImportRow, import_id)
            if row is None or row.owner_id != owner_id or row.dataset_id != dataset_id:
                raise APIError("NOT_FOUND", "导入作业不存在", 404)
            if row.state == "completed":
                raise APIError("IMPORT_ALREADY_COMPLETED", "该导入作业已完成，无法取消", 409)
            if row.state in {"cancelled", "expired", "failed"}:
                return _serialize_row(row), False, False  # type: ignore[return-value]

            was_processing = row.state == "processing"
            data = dict(row.data or {})
            data["claim_token"] = None
            data["lease_until"] = None
            data["cancelled_at"] = utc_isoformat(now)
            row.data = data
            row.state = "cancelled"
            row.version = int(row.version or 0) + 1
            row.updated_at = now
            session.commit()
            return _serialize_row(row), True, was_processing  # type: ignore[return-value]

    def claim_next_queued_zip_import(
        self,
        *,
        lease_seconds: float = 120.0,
        now_epoch: float | None = None,
    ) -> dict[str, Any] | None:
        """Atomically claim the oldest queued ZIP import job with a worker lease."""
        current = time.time() if now_epoch is None else float(now_epoch)
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.scalars(
                select(TrainDatasetImportRow)
                .where(TrainDatasetImportRow.state == "queued")
                .order_by(TrainDatasetImportRow.created_at.asc(), TrainDatasetImportRow.id.asc())
            ).first()
            if row is None:
                return None
            token = uuid.uuid4().hex
            data = dict(row.data or {})
            data["claim_token"] = token
            data["lease_until"] = current + max(10.0, float(lease_seconds))
            data["started_at"] = utc_isoformat(now)
            row.data = data
            row.state = "processing"
            row.version = int(row.version or 0) + 1
            row.updated_at = now
            session.commit()
            return _serialize_row(row)

    def renew_zip_import_lease(
        self,
        import_id: str,
        claim_token: str,
        *,
        lease_seconds: float = 120.0,
        progress_patch: dict[str, Any] | None = None,
        now_epoch: float | None = None,
    ) -> bool:
        """Renew worker lease and persist incremental progress; returns False if cancelled or lost lease."""
        current = time.time() if now_epoch is None else float(now_epoch)
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.get(TrainDatasetImportRow, import_id)
            if row is None or row.state != "processing":
                return False
            data = dict(row.data or {})
            if data.get("claim_token") != claim_token:
                return False
            if progress_patch:
                for k, v in progress_patch.items():
                    if k not in _RESERVED:
                        data[k] = copy.deepcopy(v)
            data["lease_until"] = current + max(10.0, float(lease_seconds))
            row.data = data
            row.updated_at = now
            session.commit()
            return True

    def finish_zip_import(
        self,
        import_id: str,
        claim_token: str,
        *,
        final_state: str,
        summary_patch: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Finalize a claimed ZIP import job if it still holds the active claim_token."""
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.get(TrainDatasetImportRow, import_id)
            if row is None or row.state != "processing":
                return _serialize_row(row)
            data = dict(row.data or {})
            if data.get("claim_token") != claim_token:
                return _serialize_row(row)
            for k, v in summary_patch.items():
                if k not in _RESERVED:
                    data[k] = copy.deepcopy(v)
            data["claim_token"] = None
            data["lease_until"] = None
            data["completed_at"] = utc_isoformat(now)
            row.data = data
            row.state = final_state
            row.version = int(row.version or 0) + 1
            row.updated_at = now
            session.commit()
            return _serialize_row(row)

    def reclaim_stale_zip_imports(self, *, now_epoch: float | None = None) -> list[dict[str, Any]]:
        """Watchdog lease-based cleanup for expired uploads and crashed processing workers."""
        current = time.time() if now_epoch is None else float(now_epoch)
        now = utcnow()
        reclaimed: list[dict[str, Any]] = []
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            rows = session.scalars(
                select(TrainDatasetImportRow).where(
                    TrainDatasetImportRow.state.in_(("uploading_chunks", "processing"))
                )
            ).all()
            for row in rows:
                data = dict(row.data or {})
                if row.state == "uploading_chunks":
                    expires_at = float(data.get("expires_at") or 0)
                    if expires_at > 0 and current > expires_at:
                        data["claim_token"] = None
                        data["lease_until"] = None
                        data["error_message"] = "分片上传超时未完成，已由 Watchdog 自动过期回收"
                        data["expired_at"] = utc_isoformat(now)
                        row.data = data
                        row.state = "expired"
                        row.version = int(row.version or 0) + 1
                        row.updated_at = now
                        reclaimed.append(_serialize_row(row))  # type: ignore[arg-type]
                elif row.state == "processing":
                    lease_until = float(data.get("lease_until") or 0)
                    if lease_until > 0 and current > lease_until:
                        data["claim_token"] = None
                        data["lease_until"] = None
                        data["error_message"] = "异步解包 Worker 租约超时失联，已由 Watchdog 回收"
                        data["failed_at"] = utc_isoformat(now)
                        row.data = data
                        row.state = "failed"
                        row.version = int(row.version or 0) + 1
                        row.updated_at = now
                        reclaimed.append(_serialize_row(row))  # type: ignore[arg-type]
            if reclaimed:
                session.commit()
        return reclaimed

    # ── Batch Caption Runs (`train_caption_runs`) ─────────────────────────────

    def create_caption_run_atomic(
        self,
        owner_id: str,
        dataset_id: str,
        *,
        run_id: str | None = None,
        job_id: str | None = None,
        idempotency_key: str | None = None,
        request_hash: str | None = None,
        data: dict[str, Any],
        state: str = "queued",
    ) -> tuple[dict[str, Any], bool]:
        """Atomically create a batch caption run with DB-level Idempotency-Key deduplication."""
        rid = run_id or f"tcap_{uuid.uuid4().hex[:24]}"
        norm_idem = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None
        now = utcnow()
        payload = copy.deepcopy(data)
        payload.setdefault("acked_seq", 0)
        payload.setdefault("final_seq", None)
        payload.setdefault("completed_item_ids", [])
        payload.setdefault("conflict_items", [])
        payload.setdefault("failed_items", [])
        payload.setdefault("tail_log", [])
        if request_hash is not None:
            payload["request_hash"] = request_hash

        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            ds = session.get(TrainDatasetRow, dataset_id)
            if ds is None or ds.owner_id != owner_id or ds.state == "deleted":
                raise APIError("NOT_FOUND", "数据集不存在或已删除", 404)

            if norm_idem is not None:
                existing = session.scalars(
                    select(TrainCaptionRunRow).where(
                        TrainCaptionRunRow.owner_id == owner_id,
                        TrainCaptionRunRow.idempotency_key == norm_idem,
                    )
                ).first()
                if existing is not None:
                    existing_hash = (existing.data or {}).get("request_hash")
                    if request_hash and existing_hash and existing_hash != request_hash:
                        raise APIError("IDEMPOTENCY_CONFLICT", "相同幂等键不能用于不同批量打标参数", 409)
                    if existing.dataset_id != dataset_id:
                        raise APIError("IDEMPOTENCY_CONFLICT", "相同幂等键不能用于不同数据集", 409)
                    return _serialize_row(existing), False  # type: ignore[return-value]

            row = TrainCaptionRunRow(
                id=rid,
                owner_id=owner_id,
                dataset_id=dataset_id,
                job_id=job_id,
                idempotency_key=norm_idem,
                state=state,
                version=0,
                data=payload,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                if norm_idem is not None:
                    existing = session.scalars(
                        select(TrainCaptionRunRow).where(
                            TrainCaptionRunRow.owner_id == owner_id,
                            TrainCaptionRunRow.idempotency_key == norm_idem,
                        )
                    ).first()
                    if existing is not None:
                        existing_hash = (existing.data or {}).get("request_hash")
                        if request_hash and existing_hash and existing_hash != request_hash:
                            raise APIError("IDEMPOTENCY_CONFLICT", "相同幂等键不能用于不同批量打标参数", 409) from exc
                        return _serialize_row(existing), False  # type: ignore[return-value]
                raise APIError("IDEMPOTENCY_CONFLICT", "批量打标任务创建冲突，请重试", 409) from exc
            return _serialize_row(row), True  # type: ignore[return-value]

    def get_caption_run(self, owner_id: str, run_id: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            row = session.get(TrainCaptionRunRow, run_id)
            if row is None or row.owner_id != owner_id:
                return None
            return _serialize_row(row)

    def get_caption_run_by_job(self, owner_id: str, job_id: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            row = session.scalars(
                select(TrainCaptionRunRow).where(
                    TrainCaptionRunRow.owner_id == owner_id,
                    TrainCaptionRunRow.job_id == job_id,
                )
            ).first()
            return _serialize_row(row)

    def list_caption_runs(
        self,
        owner_id: str,
        dataset_id: str,
        *,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        with self.store.db_lock(), self.store.Session() as session:
            rows = session.scalars(
                select(TrainCaptionRunRow)
                .where(
                    TrainCaptionRunRow.owner_id == owner_id,
                    TrainCaptionRunRow.dataset_id == dataset_id,
                )
                .order_by(TrainCaptionRunRow.created_at.desc(), TrainCaptionRunRow.id.desc())
                .limit(max(1, min(int(limit), 100)))
            ).all()
            return [_serialize_row(r) for r in rows if r is not None]

    def update_caption_run(
        self,
        owner_id: str,
        run_id: str,
        patch: dict[str, Any],
        *,
        state: str | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.get(TrainCaptionRunRow, run_id)
            if row is None or row.owner_id != owner_id:
                return None
            data = dict(row.data or {})
            for k, v in patch.items():
                if k not in _RESERVED and k not in {"dataset_id", "job_id", "idempotency_key"}:
                    data[k] = copy.deepcopy(v)
            row.data = data
            if state is not None:
                row.state = state
            if job_id is not None:
                row.job_id = job_id
            row.version = int(row.version or 0) + 1
            row.updated_at = utcnow()
            session.commit()
            return _serialize_row(row)

    def apply_caption_results_batch_atomic(
        self,
        owner_id: str,
        run_id: str,
        results: list[dict[str, Any]],
        *,
        tail_log: list[str] | None = None,
        stage: str | None = None,
        stage_progress: float | None = None,
        stage_detail: str | None = None,
        final_seq: int | None = None,
        caption_source: str | None = None,
        execution_id: str | None = None,
        state: str | None = None,
    ) -> dict[str, Any]:
        """Atomically apply batch caption results with optimistic-lock conflict protection and acked_seq advance.

        Skips any ``seq <= acked_seq`` so repeated polls or control-plane restarts are 100% idempotent.
        """
        now = utcnow()
        now_iso = utc_isoformat(now)
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            run_row = session.get(TrainCaptionRunRow, run_id)
            if run_row is None or run_row.owner_id != owner_id:
                raise APIError("NOT_FOUND", "批量打标记录不存在", 404)
            ds_row = session.get(TrainDatasetRow, run_row.dataset_id)

            data = dict(run_row.data or {})
            acked_seq = int(data.get("acked_seq") or 0)
            target_items = list(data.get("target_items") or [])
            expected_by_id: dict[str, dict[str, Any]] = {
                str(t.get("item_id")): t for t in target_items if isinstance(t, dict) and t.get("item_id")
            }
            completed_ids: list[str] = list(data.get("completed_item_ids") or [])
            completed_set = set(completed_ids)
            conflict_items: list[dict[str, Any]] = [
                dict(c) for c in (data.get("conflict_items") or []) if isinstance(c, dict)
            ]
            conflict_idx = {str(c.get("item_id")): idx for idx, c in enumerate(conflict_items) if c.get("item_id")}
            failed_items: list[dict[str, Any]] = [
                dict(f) for f in (data.get("failed_items") or []) if isinstance(f, dict)
            ]
            failed_idx = {str(f.get("item_id")): idx for idx, f in enumerate(failed_items) if f.get("item_id")}

            engine_source = caption_source or f"caption:{data.get('engine') or 'auto'}"
            sorted_results = sorted(
                (r for r in results if isinstance(r, dict) and isinstance(r.get("seq"), int)),
                key=lambda r: int(r["seq"]),
            )

            applied_count = 0
            conflict_count = 0
            failed_count = 0
            items_modified = False

            for rec in sorted_results:
                seq = int(rec["seq"])
                if seq <= acked_seq:
                    continue
                item_id = str(rec.get("item_id") or "")
                target_meta = expected_by_id.get(item_id)
                filename = str((target_meta or {}).get("filename") or item_id)
                err = rec.get("error")

                if err:
                    entry = {
                        "item_id": item_id,
                        "filename": filename,
                        "seq": seq,
                        "error": str(err)[:300],
                    }
                    if item_id in failed_idx:
                        failed_items[failed_idx[item_id]] = entry
                    else:
                        failed_idx[item_id] = len(failed_items)
                        failed_items.append(entry)
                    failed_count += 1
                    acked_seq = seq
                    continue

                item_row = session.get(TrainDatasetItemRow, item_id) if item_id else None
                if (
                    item_row is None
                    or item_row.owner_id != owner_id
                    or item_row.dataset_id != run_row.dataset_id
                    or item_row.state != "ready"
                ):
                    entry = {
                        "item_id": item_id,
                        "filename": filename,
                        "seq": seq,
                        "error": "条目不存在或已删除",
                    }
                    if item_id in failed_idx:
                        failed_items[failed_idx[item_id]] = entry
                    else:
                        failed_idx[item_id] = len(failed_items)
                        failed_items.append(entry)
                    failed_count += 1
                    acked_seq = seq
                    continue

                proposed_caption = str(rec.get("caption") or "").strip()
                proposed_wd14 = rec.get("wd14_tags")
                proposed_vlm = rec.get("vlm_caption")
                expected_ver = int((target_meta or {}).get("expected_version", item_row.version or 0))
                current_ver = int(item_row.version or 0)
                item_data = dict(item_row.data or {})

                if current_ver != expected_ver:
                    # Optimistic lock conflict: NEVER silently overwrite manual or batch edits
                    conflict_entry = {
                        "item_id": item_id,
                        "filename": str(item_data.get("filename") or filename),
                        "seq": seq,
                        "expected_version": expected_ver,
                        "conflict_version": current_ver,
                        "current_caption": str(item_data.get("caption") or ""),
                        "proposed_caption": proposed_caption,
                        "proposed_wd14_tags": proposed_wd14,
                        "proposed_vlm_caption": proposed_vlm,
                        "proposed_caption_source": engine_source,
                        "resolved": False,
                        "resolution": None,
                        "resolved_at": None,
                    }
                    if item_id in conflict_idx:
                        conflict_items[conflict_idx[item_id]] = conflict_entry
                    else:
                        conflict_idx[item_id] = len(conflict_items)
                        conflict_items.append(conflict_entry)
                    conflict_count += 1
                    acked_seq = seq
                    continue

                item_data["caption"] = proposed_caption
                item_data["caption_source"] = engine_source if proposed_caption else "empty"
                item_data["caption_updated_at"] = now_iso
                if proposed_wd14 is not None:
                    if isinstance(proposed_wd14, list):
                        item_data["wd14_tags"] = [str(t).strip() for t in proposed_wd14 if str(t).strip()]
                    else:
                        item_data["wd14_tags"] = [t.strip() for t in str(proposed_wd14).split(",") if t.strip()]
                if proposed_vlm is not None:
                    item_data["vlm_caption"] = str(proposed_vlm).strip()
                item_row.data = item_data
                item_row.version = current_ver + 1
                item_row.updated_at = now
                items_modified = True
                applied_count += 1
                if item_id not in completed_set:
                    completed_set.add(item_id)
                    completed_ids.append(item_id)
                if item_id in failed_idx:
                    failed_items = [f for f in failed_items if str(f.get("item_id")) != item_id]
                    failed_idx = {str(f.get("item_id")): idx for idx, f in enumerate(failed_items)}
                acked_seq = seq

            if items_modified and ds_row is not None and ds_row.state != "deleted":
                session.flush()
                _recompute_dataset_summary_in_session(session, owner_id, ds_row)

            data["acked_seq"] = acked_seq
            data["completed_item_ids"] = completed_ids
            data["conflict_items"] = conflict_items
            data["failed_items"] = failed_items
            if final_seq is not None:
                data["final_seq"] = int(final_seq)
            if execution_id is not None:
                data["execution_id"] = execution_id
            if tail_log is not None:
                data["tail_log"] = [str(line)[:400] for line in tail_log[-100:]]
            if stage is not None:
                data["stage"] = stage
            if stage_progress is not None:
                data["stage_progress"] = round(float(stage_progress), 1)
            if stage_detail is not None:
                data["stage_detail"] = str(stage_detail)[:200]

            run_row.data = data
            if state is not None:
                run_row.state = state
            run_row.version = int(run_row.version or 0) + 1
            run_row.updated_at = now
            session.commit()
            return {
                "run": _serialize_row(run_row),
                "acked_seq": acked_seq,
                "applied_count": applied_count,
                "conflict_count": conflict_count,
                "failed_count": failed_count,
            }

    def resolve_caption_conflicts_atomic(
        self,
        owner_id: str,
        run_id: str,
        resolutions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Resolve batch caption conflicts with a secondary optimistic lock on accept_new."""
        if not resolutions:
            raise APIError("VALIDATION_ERROR", "请至少选择一条冲突解决项", 422)
        now = utcnow()
        now_iso = utc_isoformat(now)
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            run_row = session.get(TrainCaptionRunRow, run_id)
            if run_row is None or run_row.owner_id != owner_id:
                raise APIError("NOT_FOUND", "批量打标记录不存在", 404)
            ds_row = session.get(TrainDatasetRow, run_row.dataset_id)
            if ds_row is None or ds_row.owner_id != owner_id or ds_row.state == "deleted":
                raise APIError("NOT_FOUND", "数据集不存在或已删除", 404)

            data = dict(run_row.data or {})
            conflict_items: list[dict[str, Any]] = [
                dict(c) for c in (data.get("conflict_items") or []) if isinstance(c, dict)
            ]
            conflict_map = {str(c.get("item_id")): idx for idx, c in enumerate(conflict_items) if c.get("item_id")}
            completed_ids: list[str] = list(data.get("completed_item_ids") or [])
            completed_set = set(completed_ids)

            accepted_count = 0
            kept_count = 0
            items_modified = False

            for res in resolutions:
                item_id = str(res.get("item_id") or "").strip()
                decision = str(res.get("decision") or "").strip()
                if decision not in {"accept_new", "keep_manual"}:
                    raise APIError("VALIDATION_ERROR", f"不支持的冲突解决策略：{decision}", 422)
                if item_id not in conflict_map:
                    raise APIError("NOT_FOUND", f"冲突条目 {item_id} 不存在", 404)
                cidx = conflict_map[item_id]
                conflict = dict(conflict_items[cidx])
                if conflict.get("resolved"):
                    if conflict.get("resolution") == decision:
                        continue
                    raise APIError("CONFLICT_ALREADY_RESOLVED", f"冲突条目 {item_id} 已被处理", 409)

                if decision == "accept_new":
                    raw_exp = res.get("expected_version")
                    if raw_exp is None or isinstance(raw_exp, bool):
                        raise APIError(
                            "VALIDATION_ERROR",
                            f"采用新标必须提供条目 {item_id} 的 expected_version 以执行二次乐观锁校验",
                            422,
                        )
                    expected_ver = int(raw_exp)
                    item_row = session.get(TrainDatasetItemRow, item_id)
                    if (
                        item_row is None
                        or item_row.owner_id != owner_id
                        or item_row.dataset_id != run_row.dataset_id
                        or item_row.state != "ready"
                    ):
                        raise APIError("NOT_FOUND", f"数据集条目 {item_id} 不存在或已删除", 404)
                    current_ver = int(item_row.version or 0)
                    if current_ver != expected_ver:
                        raise APIError(
                            "VERSION_CONFLICT",
                            f"条目 {conflict.get('filename') or item_id} 在冲突产生后已被再次手工修改（当前版本 v{current_ver}，提交版本 v{expected_ver}），请刷新后重试",
                            409,
                            detail={
                                "item_id": item_id,
                                "current_version": current_ver,
                                "expected_version": expected_ver,
                                "current_caption": str((item_row.data or {}).get("caption") or ""),
                            },
                        )
                    item_data = dict(item_row.data or {})
                    proposed_caption = str(conflict.get("proposed_caption") or "").strip()
                    item_data["caption"] = proposed_caption
                    item_data["caption_source"] = (
                        str(conflict.get("proposed_caption_source") or "caption:auto")
                        if proposed_caption
                        else "empty"
                    )
                    item_data["caption_updated_at"] = now_iso
                    if conflict.get("proposed_wd14_tags") is not None:
                        raw_w = conflict["proposed_wd14_tags"]
                        if isinstance(raw_w, list):
                            item_data["wd14_tags"] = [str(t).strip() for t in raw_w if str(t).strip()]
                        else:
                            item_data["wd14_tags"] = [t.strip() for t in str(raw_w).split(",") if t.strip()]
                    if conflict.get("proposed_vlm_caption") is not None:
                        item_data["vlm_caption"] = str(conflict["proposed_vlm_caption"]).strip()
                    item_row.data = item_data
                    item_row.version = current_ver + 1
                    item_row.updated_at = now
                    items_modified = True
                    accepted_count += 1
                    if item_id not in completed_set:
                        completed_set.add(item_id)
                        completed_ids.append(item_id)
                else:
                    kept_count += 1

                conflict["resolved"] = True
                conflict["resolution"] = decision
                conflict["resolved_at"] = now_iso
                conflict_items[cidx] = conflict

            if items_modified:
                session.flush()
                _recompute_dataset_summary_in_session(session, owner_id, ds_row)

            data["conflict_items"] = conflict_items
            data["completed_item_ids"] = completed_ids
            run_row.data = data
            run_row.version = int(run_row.version or 0) + 1
            run_row.updated_at = now
            session.commit()
            return {
                "run": _serialize_row(run_row),
                "dataset": _serialize_row(ds_row),
                "accepted_count": accepted_count,
                "kept_count": kept_count,
            }

    # ── Stage 2: Training Runs, Checkpoints & Fizgig Sessions ─────────────────

    @staticmethod
    def train_run_by_key_in_tx(session, owner_id: str, key: str, *, lock: bool = False) -> TrainRunRow | None:
        stmt = select(TrainRunRow).where(TrainRunRow.owner_id == owner_id, TrainRunRow.idempotency_key == key)
        return session.scalar(stmt.with_for_update() if lock else stmt)

    def create_train_run(
        self,
        owner_id: str,
        data: dict[str, Any],
        *,
        dataset_id: str | None = None,
        job_id: str | None = None,
        parent_run_id: str | None = None,
        idempotency_key: str | None = None,
        state: str = "queued",
        run_id: str | None = None,
        before_insert: Callable | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Idempotently create a train_runs record. Returns ``(record, created)``."""
        key = str(idempotency_key).strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None
        rid = run_id or f"trn_{uuid.uuid4().hex[:24]}"
        payload = copy.deepcopy(data)
        payload.setdefault("drive_account_id", None)
        payload.setdefault("actual_spec", None)
        payload.setdefault("cu_baseline_at_start", 0.0)
        payload.setdefault("pinned_state_folder_id", None)
        payload.setdefault("stop_control", _default_stop_control())
        payload.setdefault("verified_states", [])
        payload.setdefault("latest_verified_state_epoch", None)
        payload.setdefault("latest_verified_state_folder_id", None)
        payload.setdefault("loss_history", [])
        payload.setdefault("tail_log", [])
        payload.setdefault("stop_reason", None)
        payload.setdefault("cu_spent", 0.0)
        if isinstance(payload.get("loss_history"), list):
            payload["loss_history"] = downsample_loss_history(payload["loss_history"])
        if isinstance(payload.get("tail_log"), list):
            payload["tail_log"] = sanitize_tail_log_lines(payload["tail_log"])
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            if key is not None:
                existing = self.train_run_by_key_in_tx(session, owner_id, key)
                if existing is not None:
                    return _serialize_row(existing), False  # type: ignore[return-value]
            row = TrainRunRow(
                id=rid,
                owner_id=owner_id,
                dataset_id=dataset_id,
                job_id=job_id,
                parent_run_id=parent_run_id,
                idempotency_key=key,
                state=state,
                version=0,
                data=payload,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            try:
                if before_insert is not None:
                    before_insert(session)
                session.commit()
            except IntegrityError:
                session.rollback()
                if key is not None:
                    existing = self.train_run_by_key_in_tx(session, owner_id, key)
                    if existing is not None:
                        return _serialize_row(existing), False  # type: ignore[return-value]
                raise
            return _serialize_row(row), True  # type: ignore[return-value]

    def get_train_run(self, owner_id: str, run_id: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            row = session.get(TrainRunRow, run_id)
            if row is None or row.owner_id != owner_id:
                return None
            return _serialize_row(row)

    def get_train_run_by_job(self, owner_id: str, job_id: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            row = session.scalar(
                select(TrainRunRow).where(
                    TrainRunRow.owner_id == owner_id,
                    TrainRunRow.job_id == job_id,
                )
            )
            return _serialize_row(row)

    def list_train_runs(self, owner_id: str, *, dataset_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self.store.db_lock(), self.store.Session() as session:
            stmt = select(TrainRunRow).where(TrainRunRow.owner_id == owner_id, TrainRunRow.state != "deleted")
            if dataset_id is not None:
                stmt = stmt.where(TrainRunRow.dataset_id == dataset_id)
            stmt = stmt.order_by(TrainRunRow.created_at.desc(), TrainRunRow.id.desc()).limit(max(1, int(limit)))
            return [_serialize_row(r) for r in session.scalars(stmt).all() if r is not None]

    def update_train_run(
        self,
        owner_id: str,
        run_id: str,
        patch: dict[str, Any],
        *,
        state: str | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.get(TrainRunRow, run_id)
            if row is None or row.owner_id != owner_id:
                return None
            data = copy.deepcopy(row.data if isinstance(row.data, dict) else {})
            for k, v in patch.items():
                if k not in _RESERVED:
                    data[k] = copy.deepcopy(v)
            if isinstance(data.get("loss_history"), list):
                data["loss_history"] = downsample_loss_history(data["loss_history"])
            if isinstance(data.get("tail_log"), list):
                data["tail_log"] = sanitize_tail_log_lines(data["tail_log"])
            row.data = data
            if state is not None:
                row.state = state
            if job_id is not None:
                row.job_id = job_id
            row.version = int(row.version or 0) + 1
            row.updated_at = utcnow()
            session.commit()
            return _serialize_row(row)

    def set_stop_control_atomic(
        self,
        owner_id: str,
        run_id: str,
        *,
        mode: str,
        reason: str,
        now: float | None = None,
        grace_deadline_epoch: float | None = None,
    ) -> dict[str, Any] | None:
        ts = float(time.time() if now is None else now)
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.get(TrainRunRow, run_id)
            if row is None or row.owner_id != owner_id:
                return None
            apply_training_stop_control_in_tx(
                session,
                owner_id,
                mode=mode,
                reason=reason,
                now=ts,
                grace_deadline_epoch=grace_deadline_epoch,
                run_id=run_id,
            )
            session.commit()
            session.refresh(row)
            return _serialize_row(row)

    def create_checkpoint(
        self,
        owner_id: str,
        run_id: str,
        data: dict[str, Any],
        *,
        step: int | None = None,
        state: str = "uploading",
        checkpoint_id: str | None = None,
    ) -> dict[str, Any]:
        cid = checkpoint_id or f"tck_{uuid.uuid4().hex[:24]}"
        payload = copy.deepcopy(data)
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = TrainCheckpointRow(
                id=cid,
                owner_id=owner_id,
                run_id=run_id,
                step=step,
                state=state,
                version=0,
                data=payload,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            session.commit()
            return _serialize_row(row)  # type: ignore[return-value]

    def get_checkpoint(self, owner_id: str, checkpoint_id: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            row = session.get(TrainCheckpointRow, checkpoint_id)
            if row is None or row.owner_id != owner_id:
                return None
            return _serialize_row(row)

    def list_checkpoints(self, owner_id: str, run_id: str) -> list[dict[str, Any]]:
        with self.store.db_lock(), self.store.Session() as session:
            rows = session.scalars(
                select(TrainCheckpointRow)
                .where(
                    TrainCheckpointRow.owner_id == owner_id,
                    TrainCheckpointRow.run_id == run_id,
                )
                .order_by(TrainCheckpointRow.step.asc(), TrainCheckpointRow.created_at.asc(), TrainCheckpointRow.id.asc())
            ).all()
            return [_serialize_row(r) for r in rows if r is not None]

    def update_checkpoint(
        self,
        owner_id: str,
        checkpoint_id: str,
        patch: dict[str, Any],
        *,
        state: str | None = None,
    ) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.get(TrainCheckpointRow, checkpoint_id)
            if row is None or row.owner_id != owner_id:
                return None
            data = copy.deepcopy(row.data if isinstance(row.data, dict) else {})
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

    def create_fizgig_session(
        self,
        owner_id: str,
        data: dict[str, Any],
        *,
        run_id: str | None = None,
        job_id: str | None = None,
        instance_id: str | None = None,
        lease_id: str | None = None,
        idempotency_key: str | None = None,
        state: str = "starting",
        session_id: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Idempotently create a fizgig_sessions record. Returns ``(record, created)``."""
        key = str(idempotency_key).strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None
        sid = session_id or f"fzs_{uuid.uuid4().hex[:24]}"
        payload = copy.deepcopy(data)
        payload.setdefault("drive_account_id", None)
        payload.setdefault("actual_spec", None)
        payload.setdefault("cu_baseline_at_start", 0.0)
        payload.setdefault("reused_from_instance_id", None)
        payload.setdefault("sync_state_enabled", False)
        payload.setdefault("remote_port", 8081)
        payload.setdefault("webui_auth_mode", "gateway_session")
        payload.setdefault("training_active", False)
        payload.setdefault("pending_sync_files", 0)
        payload.setdefault("synced_checkpoint_count", 0)
        payload.setdefault("close_reason", None)
        now = utcnow()
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            if key is not None:
                existing = session.scalar(
                    select(FizgigSessionRow).where(
                        FizgigSessionRow.owner_id == owner_id,
                        FizgigSessionRow.idempotency_key == key,
                    )
                )
                if existing is not None:
                    return _serialize_row(existing), False  # type: ignore[return-value]
            row = FizgigSessionRow(
                id=sid,
                owner_id=owner_id,
                run_id=run_id,
                job_id=job_id,
                instance_id=instance_id,
                lease_id=lease_id,
                idempotency_key=key,
                state=state,
                version=0,
                data=payload,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                if key is not None:
                    existing = session.scalar(
                        select(FizgigSessionRow).where(
                            FizgigSessionRow.owner_id == owner_id,
                            FizgigSessionRow.idempotency_key == key,
                        )
                    )
                    if existing is not None:
                        return _serialize_row(existing), False  # type: ignore[return-value]
                raise
            return _serialize_row(row), True  # type: ignore[return-value]

    def get_fizgig_session(self, owner_id: str, session_id: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            row = session.get(FizgigSessionRow, session_id)
            if row is None or row.owner_id != owner_id:
                return None
            return _serialize_row(row)

    def get_active_fizgig_session(self, owner_id: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            row = session.scalar(
                select(FizgigSessionRow)
                .where(
                    FizgigSessionRow.owner_id == owner_id,
                    FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)),
                )
                .order_by(FizgigSessionRow.created_at.desc(), FizgigSessionRow.id.desc())
            )
            return _serialize_row(row)

    def get_fizgig_session_by_job(self, owner_id: str, job_id: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            row = session.scalar(
                select(FizgigSessionRow).where(
                    FizgigSessionRow.owner_id == owner_id,
                    FizgigSessionRow.job_id == job_id,
                )
            )
            return _serialize_row(row)

    def get_fizgig_session_by_instance(
        self, owner_id: str, instance_id: str, *, active_only: bool = True
    ) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            stmt = select(FizgigSessionRow).where(
                FizgigSessionRow.owner_id == owner_id,
                FizgigSessionRow.instance_id == instance_id,
            )
            if active_only:
                stmt = stmt.where(FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)))
            stmt = stmt.order_by(FizgigSessionRow.created_at.desc(), FizgigSessionRow.id.desc())
            return _serialize_row(session.scalar(stmt))

    def list_fizgig_sessions(self, owner_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        with self.store.db_lock(), self.store.Session() as session:
            rows = session.scalars(
                select(FizgigSessionRow)
                .where(FizgigSessionRow.owner_id == owner_id)
                .order_by(FizgigSessionRow.created_at.desc(), FizgigSessionRow.id.desc())
                .limit(max(1, int(limit)))
            ).all()
            return [_serialize_row(r) for r in rows if r is not None]

    def update_fizgig_session(
        self,
        owner_id: str,
        session_id: str,
        patch: dict[str, Any],
        *,
        state: str | None = None,
        instance_id: str | None = None,
        lease_id: str | None = None,
    ) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            self.store.begin_immediate(session)
            row = session.get(FizgigSessionRow, session_id)
            if row is None or row.owner_id != owner_id:
                return None
            data = copy.deepcopy(row.data if isinstance(row.data, dict) else {})
            for k, v in patch.items():
                if k not in _RESERVED:
                    data[k] = copy.deepcopy(v)
            row.data = data
            if state is not None:
                row.state = state
            if instance_id is not None:
                row.instance_id = instance_id
            if lease_id is not None:
                row.lease_id = lease_id
            row.version = int(row.version or 0) + 1
            row.updated_at = utcnow()
            session.commit()
            return _serialize_row(row)

    def count_uncleaned_train_runs(self, owner_id: str, *, drive_account_id: str | None = None) -> int:
        with self.store.db_lock(), self.store.Session() as session:
            rows = session.scalars(
                select(TrainRunRow).where(
                    TrainRunRow.owner_id == owner_id,
                    TrainRunRow.state != "deleted",
                )
            ).all()
            matched = [r for r in rows if is_uncleaned_train_run_row(r)]
            if drive_account_id is None:
                return len(matched)
            return sum(
                1
                for r in matched
                if isinstance(r.data, dict) and r.data.get("drive_account_id") == drive_account_id
            )

    def count_active_fizgig_sessions(self, owner_id: str, *, drive_account_id: str | None = None) -> int:
        with self.store.db_lock(), self.store.Session() as session:
            rows = session.scalars(
                select(FizgigSessionRow).where(
                    FizgigSessionRow.owner_id == owner_id,
                    FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)),
                )
            ).all()
            if drive_account_id is None:
                return len(rows)
            return sum(
                1
                for r in rows
                if isinstance(r.data, dict) and r.data.get("drive_account_id") == drive_account_id
            )

    @staticmethod
    def pinned_state_folder_ids_in_tx(session, owner_id: str) -> set[str]:
        """Return Drive state folder IDs pinned by active/queued child resume train_runs."""
        rows = session.scalars(
            select(TrainRunRow).where(
                TrainRunRow.owner_id == owner_id,
                TrainRunRow.state.in_(tuple(ACTIVE_TRAIN_RUN_STATES)),
            )
        ).all()
        return {
            fid.strip()
            for row in rows
            if isinstance(fid := (row.data or {}).get("pinned_state_folder_id"), str) and fid.strip()
        }

    def list_pinned_state_folder_ids(self, owner_id: str) -> set[str]:
        with self.store.db_lock(), self.store.Session() as session:
            return self.pinned_state_folder_ids_in_tx(session, owner_id)

    def list_referenced_dataset_item_ids(self, owner_id: str, dataset_id: str | None = None) -> set[str]:
        """Return item IDs referenced by active or resumable train_run manifests (soft-delete guard)."""
        with self.store.db_lock(), self.store.Session() as session:
            stmt = select(TrainRunRow).where(
                TrainRunRow.owner_id == owner_id,
                TrainRunRow.state.in_(tuple(ACTIVE_TRAIN_RUN_STATES | RESUMABLE_TRAIN_RUN_STATES)),
            )
            if dataset_id is not None:
                stmt = stmt.where(TrainRunRow.dataset_id == dataset_id)
            rows = session.scalars(stmt).all()
            refs: set[str] = set()
            for row in rows:
                if not is_resumable_or_active_train_run_row(row):
                    continue
                data = row.data if isinstance(row.data, dict) else {}
                manifest = data.get("manifest") if isinstance(data.get("manifest"), dict) else {}
                for iid in manifest.get("referenced_item_ids") or ():
                    if isinstance(iid, str) and iid.strip():
                        refs.add(iid.strip())
            return refs

    def list_referenced_base_model_refs(self, owner_id: str) -> list[tuple[str, dict[str, Any]]]:
        """Return ``(model_id, ref_entry)`` pairs referenced by active/resumable train_runs & active fizgig_sessions."""
        refs: list[tuple[str, dict[str, Any]]] = []
        with self.store.db_lock(), self.store.Session() as session:
            run_rows = session.scalars(
                select(TrainRunRow).where(
                    TrainRunRow.owner_id == owner_id,
                    TrainRunRow.state.in_(tuple(ACTIVE_TRAIN_RUN_STATES | RESUMABLE_TRAIN_RUN_STATES)),
                )
            ).all()
            for row in run_rows:
                if not is_resumable_or_active_train_run_row(row):
                    continue
                data = row.data if isinstance(row.data, dict) else {}
                base_models = data.get("base_models") if isinstance(data.get("base_models"), dict) else {}
                run_name = str(data.get("name") or row.id)
                ref_entry = {
                    "workflow_id": row.id,
                    "source": "lora_train",
                    "path": f"train-run:{run_name}",
                }
                seen_in_run: set[str] = set()
                for val in base_models.values():
                    mid = val.get("model_id") if isinstance(val, dict) else (val if isinstance(val, str) else None)
                    if isinstance(mid, str) and mid.strip() and mid.strip() not in seen_in_run:
                        seen_in_run.add(mid.strip())
                        refs.append((mid.strip(), ref_entry))

            sess_rows = session.scalars(
                select(FizgigSessionRow).where(
                    FizgigSessionRow.owner_id == owner_id,
                    FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)),
                )
            ).all()
            for srow in sess_rows:
                sdata = srow.data if isinstance(srow.data, dict) else {}
                ref_entry = {
                    "workflow_id": srow.id,
                    "source": "fizgig_native",
                    "path": f"fizgig-session:{srow.id}",
                }
                seen_in_sess: set[str] = set()
                mounted_base = sdata.get("mounted_base_models") if isinstance(sdata.get("mounted_base_models"), dict) else {}
                for arch_val in mounted_base.values():
                    if isinstance(arch_val, dict):
                        for val in arch_val.values():
                            mid = val.get("model_id") if isinstance(val, dict) else (val if isinstance(val, str) else None)
                            if isinstance(mid, str) and mid.strip() and mid.strip() not in seen_in_sess:
                                seen_in_sess.add(mid.strip())
                                refs.append((mid.strip(), ref_entry))
                    elif isinstance(arch_val, str) and arch_val.strip() and arch_val.strip() not in seen_in_sess:
                        seen_in_sess.add(arch_val.strip())
                        refs.append((arch_val.strip(), ref_entry))
                for lora in sdata.get("mounted_loras") or ():
                    if not isinstance(lora, dict):
                        continue
                    if lora.get("source_kind") == "model_library":
                        mid = lora.get("model_id") or lora.get("id")
                        if isinstance(mid, str) and mid.strip() and mid.strip() not in seen_in_sess:
                            seen_in_sess.add(mid.strip())
                            refs.append((mid.strip(), ref_entry))
                for extra in sdata.get("extra_models") or ():
                    if isinstance(extra, dict):
                        mid = extra.get("model_id") or extra.get("model_library_id") or extra.get("id")
                    elif isinstance(extra, str):
                        mid = extra
                    else:
                        mid = None
                    if isinstance(mid, str) and mid.strip() and mid.strip() not in seen_in_sess:
                        seen_in_sess.add(mid.strip())
                        refs.append((mid.strip(), ref_entry))
        return refs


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


_ZIP_IMPORT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,80}$")


def reclaim_stale_zip_imports_watchdog(store: Store, *, now_epoch: float | None = None) -> int:
    """Lightweight watchdog entry point to expire stale ZIP imports without loading PIL/dataset_service."""
    import shutil

    from app.config import settings

    reclaimed = TrainRepository(store).reclaim_stale_zip_imports(now_epoch=now_epoch)
    if not reclaimed:
        return 0
    root = (settings.data_dir / "train-import-tmp").resolve()
    for row in reclaimed:
        rid = row.get("id")
        if not isinstance(rid, str) or not _ZIP_IMPORT_ID_RE.fullmatch(rid):
            continue
        try:
            target = (root / rid).resolve()
            if target.is_relative_to(root) and target.exists() and not target.is_symlink():
                shutil.rmtree(target, ignore_errors=True)
        except OSError:
            pass
        try:
            lock_file = root / ".locks" / f"{rid}.lock"
            if lock_file.exists() and not lock_file.is_symlink():
                lock_file.unlink(missing_ok=True)
        except OSError:
            pass
    return len(reclaimed)


def reconcile_training_watchdog(store: Store, *, now_epoch: float | None = None) -> int:
    """Multi-process-safe watchdog reconciliation for uploading checkpoints & orphaned fizgig sessions."""
    now = float(time.time() if now_epoch is None else now_epoch)
    del now
    recovered = 0
    with store.db_lock(), store.Session() as session:
        store.begin_immediate(session)
        # 1. Converge checkpoints stuck in 'uploading' whose parent train_run is already terminal
        uploading_ckpts = session.scalars(
            select(TrainCheckpointRow).where(TrainCheckpointRow.state == "uploading")
        ).all()
        for ckpt in uploading_ckpts:
            run_row = session.get(TrainRunRow, ckpt.run_id)
            if run_row is None or run_row.state in TERMINAL_TRAIN_RUN_STATES:
                cdata = dict(ckpt.data or {})
                cdata["abort_reason"] = "run_terminal_reconcile"
                ckpt.state = "upload_aborted"
                ckpt.data = cdata
                ckpt.version = int(ckpt.version or 0) + 1
                ckpt.updated_at = utcnow()
                recovered += 1

        # 2. Converge active fizgig_sessions whose linked instance is already deleted
        instance_model = db_module.MODELS.get("gpu_instances")
        active_sessions = session.scalars(
            select(FizgigSessionRow).where(FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)))
        ).all()
        for srow in active_sessions:
            if not srow.instance_id or instance_model is None:
                continue
            inst = session.get(instance_model, srow.instance_id)
            if inst is None or inst.owner_id != srow.owner_id or inst.state == "deleted":
                sdata = dict(srow.data or {})
                sdata["close_reason"] = sdata.get("close_reason") or "instance_deleted_reconcile"
                sdata["training_active"] = False
                srow.state = "closed"
                srow.data = sdata
                srow.version = int(srow.version or 0) + 1
                srow.updated_at = utcnow()
                recovered += 1

        if recovered > 0:
            session.commit()
    return recovered
