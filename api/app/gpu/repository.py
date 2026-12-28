"""Independent GPU repository backed by app.db; no Atelier imports."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import time
import uuid
from collections.abc import Collection, Mapping
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Double,
    Float,
    Index,
    String,
    Text,
    UniqueConstraint,
    and_,
    case,
    cast,
    func,
    inspect,
    literal_column,
    not_,
    or_,
    select,
    text,
)
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Mapped, mapped_column

from app import db as db_module
from app.db import Base, CommonMixin, Store, utc_isoformat, utcnow

from .hashing import digest
from .train_repository import TRAIN_TABLES


class GpuJobRow(CommonMixin, Base):
    __tablename__ = "gpu_jobs"
    account_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    instance_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    idempotency_key: Mapped[str] = mapped_column(String(255), nullable=False)
    body_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (UniqueConstraint("owner_id", "idempotency_key", name="uq_gpu_jobs_owner_idempotency"),)


class GpuExecutionRow(CommonMixin, Base):
    __tablename__ = "gpu_executions"
    account_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    instance_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)


class GpuLeaseRow(CommonMixin, Base):
    __tablename__ = "gpu_leases"
    account_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    instance_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    adopted_endpoint_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    __table_args__ = (
        Index(
            "uq_gpu_leases_adopted_endpoint_key",
            "adopted_endpoint_key",
            unique=True,
            sqlite_where=text("adopted_endpoint_key IS NOT NULL"),
            postgresql_where=text("adopted_endpoint_key IS NOT NULL"),
        ),
    )


class GpuEventRow(CommonMixin, Base):
    __tablename__ = "gpu_events"


class GpuUsageRow(CommonMixin, Base):
    __tablename__ = "gpu_usage"


class GpuCcuLedgerRow(CommonMixin, Base):
    __tablename__ = "gpu_ccu_ledger"
    account_id: Mapped[str] = mapped_column(String(64), index=True)
    local_date: Mapped[str] = mapped_column(String(10), index=True)
    __table_args__ = (Index("ix_gpu_ccu_ledger_owner_date", "owner_id", "local_date"),)


class GpuFileRow(CommonMixin, Base):
    __tablename__ = "gpu_files"


class ModelLibraryRow(CommonMixin, Base):
    __tablename__ = "gpu_model_library"


class ModelDownloadRow(CommonMixin, Base):
    __tablename__ = "gpu_model_downloads"


class GpuCredentialRow(CommonMixin, Base):
    __tablename__ = "gpu_credentials"
    account_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)


class GpuAccountRow(CommonMixin, Base):
    __tablename__ = "gpu_accounts"


class GpuInstanceRow(CommonMixin, Base):
    __tablename__ = "gpu_instances"
    account_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    current_job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    __table_args__ = (
        UniqueConstraint("owner_id", "current_job_id", name="uq_gpu_instances_owner_current_job"),
    )


class GpuInstanceUsageSegmentRow(CommonMixin, Base):
    __tablename__ = "gpu_instance_usage_segments"
    account_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    instance_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)


class GpuAllocationCursorRow(CommonMixin, Base):
    __tablename__ = "gpu_allocation_cursors"
    account_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)


class GpuOperationRow(CommonMixin, Base):
    __tablename__ = "gpu_operations"
    account_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    instance_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)


class ColabRestQuotaEventRow(Base):
    """Idempotent quota observation & rate-limit ledger for official Colab REST runtime creations."""

    __tablename__ = "colab_rest_quota_events"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    lease_id: Mapped[str] = mapped_column(String(64), nullable=False)
    job_id: Mapped[str] = mapped_column(String(64), nullable=False)
    account_id: Mapped[str] = mapped_column(String(64), nullable=False)
    google_sub: Mapped[str] = mapped_column(String(128), nullable=False)
    gcp_project_key: Mapped[str] = mapped_column(String(64), nullable=False)
    spec_id: Mapped[str] = mapped_column(String(64), nullable=False)
    state: Mapped[str] = mapped_column(String(32), nullable=False)
    reserved_at_epoch: Mapped[float] = mapped_column(Double, nullable=False)
    sent_at_epoch: Mapped[float | None] = mapped_column(Double, nullable=True)
    finished_at_epoch: Mapped[float | None] = mapped_column(Double, nullable=True)
    cooldown_until_epoch: Mapped[float | None] = mapped_column(Double, nullable=True)
    __table_args__ = (
        UniqueConstraint("owner_id", "request_id", name="uq_colab_rest_quota_events_owner_request"),
        Index("ix_colab_rest_quota_events_lease_id", "lease_id"),
        Index("ix_colab_rest_quota_events_job_id", "job_id"),
        Index("ix_colab_rest_quota_events_account_id", "account_id"),
        Index("ix_colab_rest_quota_events_google_sub_reserved", "owner_id", "google_sub", "reserved_at_epoch"),
        Index("ix_colab_rest_quota_events_project_reserved", "owner_id", "gcp_project_key", "reserved_at_epoch"),
        Index("ix_colab_rest_quota_events_state", "state"),
        Index("ix_colab_rest_quota_events_reserved_at", "reserved_at_epoch"),
        Index("ix_colab_rest_quota_events_cooldown", "owner_id", "cooldown_until_epoch"),
    )


_GPU_MODELS = {
    "executions": GpuExecutionRow,
    "model_library": ModelLibraryRow,
    "model_downloads": ModelDownloadRow,
    "jobs": GpuJobRow,
    "leases": GpuLeaseRow,
    "events": GpuEventRow,
    "usage": GpuUsageRow,
    "ccu_ledger": GpuCcuLedgerRow,
    "files": GpuFileRow,
    "credentials": GpuCredentialRow,
    "accounts": GpuAccountRow,
    "instances": GpuInstanceRow,
    "instance_usage_segments": GpuInstanceUsageSegmentRow,
    "allocation_cursors": GpuAllocationCursorRow,
    "operations": GpuOperationRow,
}
_GPU_TABLES = [*[model.__table__ for model in _GPU_MODELS.values()], ColabRestQuotaEventRow.__table__, *TRAIN_TABLES]
for _kind, _model in _GPU_MODELS.items():
    db_module.MODELS.setdefault("gpu_" + _kind, _model)


def ensure_schema(store: Store) -> None:
    """Initialize the GPU schema once per Store after a successful migration."""
    if store._gpu_schema_ready:
        return
    with store.schema_lock():
        if store._gpu_schema_ready:
            return
        _initialize_schema(store)
        store._gpu_schema_ready = True


def ensure_cu_cutover(connection):
    """Record the first accounting cutover for Alembic and automatic SQLite upgrades."""
    table = db_module.SettingRow.__table__
    key = "cu-ledger-cutover"
    if connection.scalar(select(table.c.id).where(table.c.id == key)) is not None:
        return
    if connection.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    connection.execute(insert(table).values(
        id=key, data={"epoch": time.time()}, version=0, created_at=utcnow(), updated_at=utcnow(),
    ).on_conflict_do_nothing(index_elements=[table.c.id]))


def ensure_unallocated_sessions_archived(connection):
    """One-time idempotent archival of closed zero-CU sessions with positive unallocated lease evidence."""
    from .ccu import ARCHIVE_UNALLOCATED_SETTING_KEY, archive_unallocated_sessions_in_conn

    table = db_module.SettingRow.__table__
    key = ARCHIVE_UNALLOCATED_SETTING_KEY
    if connection.scalar(select(table.c.id).where(table.c.id == key)) is not None:
        return 0
    now = time.time()
    archived = archive_unallocated_sessions_in_conn(connection, now=now)
    if connection.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    connection.execute(insert(table).values(
        id=key,
        data={"archived": archived, "at": now},
        version=0,
        created_at=utcnow(),
        updated_at=utcnow(),
    ).on_conflict_do_nothing(index_elements=[table.c.id]))
    return archived


_SCHEMA_INIT_PG_LOCK_KEY = int.from_bytes(
    hashlib.sha256(b"colab-gpu-studio:gpu-schema-init").digest()[:8], "big", signed=True
)


def _initialize_schema(store: Store) -> None:
    for attempt in range(6):
        try:
            with store.engine.begin() as connection:
                if store.engine.dialect.name == "postgresql":
                    connection.execute(
                        text("SELECT pg_advisory_xact_lock(:key)"),
                        {"key": _SCHEMA_INIT_PG_LOCK_KEY},
                    )
                Base.metadata.create_all(connection, tables=_GPU_TABLES, checkfirst=True)
                ensure_cu_cutover(connection)
                ensure_unallocated_sessions_archived(connection)
                # Older databases need explicit migrations. Inspect this connection
                # so reflection cannot request a second checkout from the pool.
                inspector = inspect(connection)
                for table, column_specs in {
                    "gpu_jobs": {"account_id": "VARCHAR(64)", "instance_id": "VARCHAR(64)"},
                    "gpu_executions": {"account_id": "VARCHAR(64)", "instance_id": "VARCHAR(64)"},
                    "gpu_leases": {"account_id": "VARCHAR(64)", "instance_id": "VARCHAR(64)"},
                    "gpu_credentials": {"account_id": "VARCHAR(64)"},
                }.items():
                    existing = {column["name"] for column in inspector.get_columns(table)}
                    for column, column_type in column_specs.items():
                        if column not in existing:
                            connection.execute(
                                text(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")
                            )
                    for column in column_specs:
                        connection.execute(
                            text(
                                f"CREATE INDEX IF NOT EXISTS ix_{table}_{column}_v020 "
                                f"ON {table} ({column})"
                            )
                        )
                connection.execute(
                    text(
                        "CREATE UNIQUE INDEX IF NOT EXISTS uq_gpu_instances_owner_current_job "
                        "ON gpu_instances (owner_id, current_job_id)"
                    )
                )
                lease_cols = {column["name"] for column in inspector.get_columns("gpu_leases")}
                if "adopted_endpoint_key" not in lease_cols:
                    connection.execute(
                        text("ALTER TABLE gpu_leases ADD COLUMN adopted_endpoint_key VARCHAR(128)")
                    )
                connection.execute(
                    text(
                        "CREATE UNIQUE INDEX IF NOT EXISTS uq_gpu_leases_adopted_endpoint_key "
                        "ON gpu_leases (adopted_endpoint_key) WHERE adopted_endpoint_key IS NOT NULL"
                    )
                )
                for index_ddl in (
                    "CREATE INDEX IF NOT EXISTS ix_assets_owner_created ON assets (owner_id, created_at)",
                    "CREATE INDEX IF NOT EXISTS ix_gpu_jobs_owner_state_created ON gpu_jobs (owner_id, state, created_at)",
                    "CREATE INDEX IF NOT EXISTS ix_gpu_jobs_owner_created_id ON gpu_jobs (owner_id, created_at DESC, id DESC)",
                    "CREATE INDEX IF NOT EXISTS ix_gpu_jobs_owner_updated_id ON gpu_jobs (owner_id, updated_at DESC, id DESC)",
                    "CREATE INDEX IF NOT EXISTS ix_gpu_jobs_state_created ON gpu_jobs (state, created_at)",
                    "CREATE INDEX IF NOT EXISTS ix_gpu_jobs_owner_instance ON gpu_jobs (owner_id, instance_id)",
                    "CREATE INDEX IF NOT EXISTS ix_gpu_leases_owner_state ON gpu_leases (owner_id, state)",
                    "CREATE INDEX IF NOT EXISTS ix_gpu_instances_owner_state ON gpu_instances (owner_id, state)",
                    "CREATE INDEX IF NOT EXISTS ix_gpu_instances_owner_created_id ON gpu_instances (owner_id, created_at DESC, id DESC)",
                    "CREATE INDEX IF NOT EXISTS ix_gpu_instances_owner_updated_id ON gpu_instances (owner_id, updated_at DESC, id DESC)",
                    "CREATE INDEX IF NOT EXISTS ix_gpu_instances_owner_account_state ON gpu_instances (owner_id, account_id, state)",
                    "CREATE INDEX IF NOT EXISTS ix_gpu_events_owner_created ON gpu_events (owner_id, created_at)",
                ):
                    connection.execute(text(index_ddl))
                if store.engine.dialect.name == "sqlite":
                    for expr_ddl in (
                        "CREATE INDEX IF NOT EXISTS ix_gpu_events_owner_job_id ON gpu_events (owner_id, json_extract(data, '$.job_id'))",
                        "CREATE INDEX IF NOT EXISTS ix_gpu_events_owner_instance_id ON gpu_events (owner_id, json_extract(data, '$.instance_id'))",
                        "CREATE INDEX IF NOT EXISTS ix_gpu_executions_owner_job_id ON gpu_executions (owner_id, json_extract(data, '$.job_id'))",
                    ):
                        try:
                            connection.execute(text(expr_ddl))
                        except OperationalError:
                            pass
                elif store.engine.dialect.name == "postgresql":
                    for expr_ddl in (
                        "CREATE INDEX IF NOT EXISTS ix_gpu_events_owner_job_id ON gpu_events (owner_id, (data->>'job_id'))",
                        "CREATE INDEX IF NOT EXISTS ix_gpu_events_owner_instance_id ON gpu_events (owner_id, (data->>'instance_id'))",
                        "CREATE INDEX IF NOT EXISTS ix_gpu_executions_owner_job_id ON gpu_executions (owner_id, (data->>'job_id'))",
                    ):
                        try:
                            connection.execute(text(expr_ddl))
                        except OperationalError:
                            pass
                # DDL alone cannot reconstruct the v0.2 identity graph.
                # Keep startup safe and local: this helper only repairs
                # owner/account/instance identity metadata and never calls
                # OAuth, Colab, or Drive.
                from .legacy_migration import upgrade_legacy_identity

                upgrade_legacy_identity(connection)
            return
        except OperationalError:
            if attempt == 5:
                raise
            time.sleep(0.03 * (attempt + 1))


def retarget_handle(handle, job_id):
    """Return the runtime handle re-owned by job_id (providers check handle ownership against the lease owner)."""
    return {**handle, 'job_id': job_id, 'owner_job_id': job_id}


CURSOR_VERSION = 1
DEFAULT_HISTORY_LIMIT = 20
MAX_HISTORY_LIMIT = 100
MAX_OVERVIEW_RECENT_LIMIT = 20

UI_TERMINAL_JOB_STATES = frozenset(
    {
        "completed",
        "succeeded",
        "failed",
        "failed_final",
        "cancelled",
        "cancelled_local",
        "blocked",
    }
)
OVERVIEW_ACTIVE_INSTANCE_STATES = frozenset(
    {
        "requested",
        "allocating",
        "preparing",
        "ready",
        "busy",
        "retained_idle",
        "transferring",
        "releasing",
        "quarantined",
        "cleanup_pending",
        "unknown",
    }
)
NATIVE_READY_INSTANCE_STATES = frozenset({"ready", "busy", "retained_idle"})


class InvalidCursorError(ValueError):
    """Raised when a history pagination cursor is malformed, unsupported, or filter-mismatched."""


def cursor_filter_digest(filters: Mapping[str, Any]) -> str:
    canonical = json.dumps(filters, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def encode_cursor(created_at: datetime, record_id: str, filter_digest: str) -> str:
    payload = {
        "v": CURSOR_VERSION,
        "c": _utc_datetime(created_at).isoformat(),
        "id": str(record_id),
        "f": str(filter_digest),
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(cursor: str, expected_filter_digest: str) -> tuple[datetime, str]:
    if not isinstance(cursor, str) or not cursor or len(cursor) > 512 or any(ch.isspace() for ch in cursor):
        raise InvalidCursorError("无效的分页游标")
    padded = cursor + "=" * (-len(cursor) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
        payload = json.loads(decoded.decode("utf-8"))
    except Exception as exc:
        raise InvalidCursorError("无效的分页游标格式") from exc
    if not isinstance(payload, dict):
        raise InvalidCursorError("无效的分页游标结构")
    version = payload.get("v")
    if type(version) is not int or version != CURSOR_VERSION:
        raise InvalidCursorError("不支持的分页游标版本")
    if payload.get("f") != expected_filter_digest:
        raise InvalidCursorError("分页游标与当前筛选条件不匹配")
    record_id = payload.get("id")
    if not isinstance(record_id, str) or not record_id or len(record_id) > 128:
        raise InvalidCursorError("无效的分页游标标识")
    raw_ts = payload.get("c")
    if not isinstance(raw_ts, str) or not raw_ts or len(raw_ts) > 64:
        raise InvalidCursorError("无效的分页游标时间")
    try:
        parsed_dt = datetime.fromisoformat(raw_ts)
    except ValueError as exc:
        raise InvalidCursorError("无效的分页游标时间格式") from exc
    if parsed_dt.tzinfo is None:
        raise InvalidCursorError("分页游标时间缺少时区信息")
    return parsed_dt.astimezone(timezone.utc), record_id


def _decode_bool_scalar(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in {"true", "1"}:
            return True
        if lower in {"false", "0"}:
            return False
    return None


def _decode_json_container(value: Any) -> dict[str, Any] | list[Any] | None:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
        except ValueError:
            return None
        if isinstance(parsed, (dict, list)):
            return parsed
    return None


def _decode_number(value: Any) -> int | float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return None
    return None


def _normalize_state_filter(state: str | None) -> tuple[str, tuple[str, ...]]:
    """Parse state filter query parameter into (mode, canonical_states).

    Modes:
      - "all": no state filter
      - "active": business-domain active predicate
      - "terminal": business-domain terminal predicate
      - "exact": lowercase exact state match list
    """
    if state is None:
        return "all", ()
    cleaned = str(state).strip().lower()
    if not cleaned or cleaned == "all":
        return "all", ()
    if cleaned == "active":
        return "active", ()
    if cleaned == "terminal":
        return "terminal", ()
    parts = sorted({part.strip().lower() for part in cleaned.split(",") if part.strip()})
    if not parts:
        return "all", ()
    return "exact", tuple(parts)


class Repository:
    _CLEANUP_CLAIM_TTL_SECONDS = 300.0
    _CLEANUP_RETRY_BASE_SECONDS = 2.0
    _CLEANUP_RETRY_MAX_SECONDS = 300.0

    def __init__(self, store: Store):
        self.store = store
        ensure_schema(store)

    def dispatch_lock(self):
        """Expose the Store's cross-process tick lock to scheduler callers."""
        return self.store.dispatch_lock()

    @staticmethod
    def _model(kind):
        try:
            return _GPU_MODELS[kind]
        except KeyError as exc:
            raise ValueError(f"未知GPU实体类型: {kind}") from exc

    @staticmethod
    def _row(row):
        if row is None:
            return None
        reserved = {"id", "owner_id", "project_id", "state", "version", "created_at", "updated_at"}
        result = {
            "id": row.id,
            "owner_id": row.owner_id,
            "project_id": row.project_id,
            "created_at": utc_isoformat(row.created_at),
            "updated_at": utc_isoformat(row.updated_at),
        }
        data = row.data
        if data:
            for k, v in data.items():
                if k not in reserved:
                    result[k] = v
        # v0.2 stores identity in typed columns as well as JSON.  Old rows may
        # have only the typed value after Alembic 0003; expose and reconcile it
        # at the repository boundary instead of silently dropping ownership.
        for field in ("account_id", "instance_id", "current_job_id", "local_date", "adopted_endpoint_key"):
            if hasattr(row, field):
                value = getattr(row, field)
                if value is not None:
                    result[field] = value
        if row.state is not None:
            result["state"] = row.state
        if row.version:
            result["version"] = row.version
        if isinstance(row, GpuJobRow):
            result["idempotency_key"] = row.idempotency_key
            result["body_hash"] = row.body_hash
        return result

    def row_for_create(self, kind, owner_id, data, project_id=None, record_id=None):
        """Build a row that can be added to a caller's transaction."""
        model = self._model(kind)
        payload = copy.deepcopy(dict(data))
        rid = record_id or str(uuid.uuid4())
        effective_project = project_id if project_id is not None else payload.get("project_id")
        if kind == "files" and effective_project is None:
            storage_key = payload.get("storage_key")
            parts = storage_key.split("/") if isinstance(storage_key, str) else []
            if len(parts) >= 2 and parts[0] == "gpu":
                source_job = self.get("jobs", parts[1], owner_id)
                effective_project = source_job.get("project_id") if source_job else None
        kwargs = {
            "id": rid,
            "owner_id": owner_id,
            "project_id": effective_project,
            "state": payload.get("state"),
            "data": payload,
            "version": 0,
            "created_at": utcnow(),
            "updated_at": utcnow(),
        }
        for field in ("account_id", "instance_id", "current_job_id", "local_date", "adopted_endpoint_key"):
            if hasattr(model, field) and field in payload:
                kwargs[field] = payload[field]
        if model is GpuJobRow:
            key = payload.get("idempotency_key") or f"__direct__:{rid}"
            kwargs.update(
                idempotency_key=key,
                body_hash=payload.get("body_hash") or digest(payload.get("request_body", payload)),
            )
        return model(**kwargs)

    def create(self, kind, owner_id, data, project_id=None, record_id=None):
        row = self.row_for_create(kind, owner_id, data, project_id, record_id)
        try:
            with self.store.db_lock(), self.store.Session.begin() as session:
                if kind == "leases":
                    from .ccu import begin_owner_transaction

                    begin_owner_transaction(session, owner_id)
                else:
                    self.store.begin_immediate(session)
                session.add(row)
                session.flush()
                return self._row(row)
        except IntegrityError as exc:
            raise ValueError("GPU记录已存在或违反唯一约束") from exc

    def get(self, kind, id, owner_id=None):
        model = self._model(kind)
        with self.store.db_lock(), self.store.Session() as session:
            stmt = select(model).where(model.id == id)
            if owner_id is not None:
                stmt = stmt.where(model.owner_id == owner_id)
            return self._row(session.scalar(stmt))

    def list(self, kind, owner_id=None, project_id=None, *, include_deleted=False):
        model = self._model(kind)
        with self.store.db_lock(), self.store.Session() as session:
            stmt = select(model).order_by(model.created_at.desc())
            if owner_id is not None:
                stmt = stmt.where(model.owner_id == owner_id)
            if project_id is not None:
                stmt = stmt.where(model.project_id == project_id)
            return [self._row(row) for row in session.scalars(stmt).all()]

    def list_by_states(
        self, kind, states, owner_id=None, *, exclude: bool = False, order_asc: bool = False, project_id=None
    ):
        model = self._model(kind)
        state_list = tuple(states)
        if not state_list and not exclude:
            return []
        with self.store.db_lock(), self.store.Session() as session:
            order_col = model.created_at.asc() if order_asc else model.created_at.desc()
            stmt = select(model).order_by(order_col)
            if owner_id is not None:
                stmt = stmt.where(model.owner_id == owner_id)
            if project_id is not None:
                stmt = stmt.where(model.project_id == project_id)
            if state_list:
                if exclude:
                    stmt = stmt.where(or_(model.state.is_(None), model.state.notin_(state_list)))
                else:
                    stmt = stmt.where(model.state.in_(state_list))
            return [self._row(row) for row in session.scalars(stmt).all()]

    def list_jobs_for_instance(self, owner_id: str, instance_id: str) -> list[dict]:
        with self.store.db_lock(), self.store.Session() as session:
            stmt = (
                select(GpuJobRow)
                .where(GpuJobRow.owner_id == owner_id, GpuJobRow.instance_id == instance_id)
                .order_by(GpuJobRow.created_at.desc())
            )
            return [self._row(row) for row in session.scalars(stmt).all()]

    def list_jobs_by_ids(self, owner_id: str | None, job_ids) -> dict[str, dict]:
        unique_ids = list(dict.fromkeys(str(j) for j in job_ids if isinstance(j, str) and j))
        if not unique_ids:
            return {}
        with self.store.db_lock(), self.store.Session() as session:
            stmt = select(GpuJobRow).where(GpuJobRow.id.in_(unique_ids))
            if owner_id is not None:
                stmt = stmt.where(GpuJobRow.owner_id == owner_id)
            return {row.id: self._row(row) for row in session.scalars(stmt).all()}

    def list_borrowing_leases(self, owner_id: str | None = None) -> list[dict]:
        """Return only leases with a non-empty reverse_borrow_job_id (avoids full lease scans)."""
        borrow_expr = self._json_text(GpuLeaseRow, "reverse_borrow_job_id")
        with self.store.db_lock(), self.store.Session() as session:
            stmt = select(GpuLeaseRow).where(borrow_expr.is_not(None), borrow_expr != "")
            if owner_id is not None:
                stmt = stmt.where(GpuLeaseRow.owner_id == owner_id)
            return [self._row(row) for row in session.scalars(stmt).all()]

    def find_lease_for_job(
        self,
        owner_id: str | None,
        job_id: str,
        *,
        exclude_deleted: bool = False,
        attempt_id: str | None = None,
    ) -> dict | None:
        """Look up the newest lease owned by ``job_id`` via SQL JSON filter without decoding all leases."""
        owner_job_expr = self._json_text(GpuLeaseRow, "owner_job_id")
        with self.store.db_lock(), self.store.Session() as session:
            stmt = (
                select(GpuLeaseRow)
                .where(owner_job_expr == job_id)
                .order_by(GpuLeaseRow.created_at.desc())
            )
            if owner_id is not None:
                stmt = stmt.where(GpuLeaseRow.owner_id == owner_id)
            if exclude_deleted:
                stmt = stmt.where(or_(GpuLeaseRow.state.is_(None), GpuLeaseRow.state != "deleted"))
            if attempt_id:
                attempt_expr = self._json_text(GpuLeaseRow, "attempt_id")
                stmt = stmt.where(attempt_expr == attempt_id)
            row = session.scalars(stmt.limit(1)).first()
            return self._row(row) if row is not None else None

    def get_by_idempotency_key(self, kind: str, owner_id: str, key: str) -> dict | None:
        model = self._model(kind)
        with self.store.db_lock(), self.store.Session() as session:
            stmt = select(model).where(model.owner_id == owner_id, model.idempotency_key == key)
            return self._row(session.scalar(stmt))

    def _json_field_expr(self, model, field: str):
        if self.store.engine.dialect.name == "sqlite":
            return literal_column(f"json_extract(data, '$.{field}')")
        return model.data[field].as_string()

    def list_events_for_job(self, owner_id: str, job_id: str, *, asc: bool = True) -> list[dict]:
        with self.store.db_lock(), self.store.Session() as session:
            expr = self._json_field_expr(GpuEventRow, "job_id")
            order_col = GpuEventRow.created_at.asc() if asc else GpuEventRow.created_at.desc()
            stmt = (
                select(GpuEventRow)
                .where(GpuEventRow.owner_id == owner_id, expr == job_id)
                .order_by(order_col, GpuEventRow.id.asc() if asc else GpuEventRow.id.desc())
            )
            return [self._row(row) for row in session.scalars(stmt).all()]

    def list_events_for_jobs(self, owner_id: str, job_ids, *, asc: bool = True) -> list[dict]:
        unique_ids = list(dict.fromkeys(str(j) for j in job_ids if isinstance(j, str) and j))
        if not unique_ids:
            return []
        with self.store.db_lock(), self.store.Session() as session:
            expr = self._json_field_expr(GpuEventRow, "job_id")
            order_col = GpuEventRow.created_at.asc() if asc else GpuEventRow.created_at.desc()
            stmt = (
                select(GpuEventRow)
                .where(GpuEventRow.owner_id == owner_id, expr.in_(unique_ids))
                .order_by(order_col, GpuEventRow.id.asc() if asc else GpuEventRow.id.desc())
            )
            return [self._row(row) for row in session.scalars(stmt).all()]

    def list_events_for_instance(self, owner_id: str, instance_id: str, *, asc: bool = False) -> list[dict]:
        with self.store.db_lock(), self.store.Session() as session:
            expr = self._json_field_expr(GpuEventRow, "instance_id")
            order_col = GpuEventRow.created_at.asc() if asc else GpuEventRow.created_at.desc()
            stmt = (
                select(GpuEventRow)
                .where(GpuEventRow.owner_id == owner_id, expr == instance_id)
                .order_by(order_col)
            )
            return [self._row(row) for row in session.scalars(stmt).all()]

    def list_events_for_instances(self, owner_id: str, instance_ids, *, asc: bool = False) -> list[dict]:
        unique_ids = list(dict.fromkeys(str(i) for i in instance_ids if isinstance(i, str) and i))
        if not unique_ids:
            return []
        with self.store.db_lock(), self.store.Session() as session:
            expr = self._json_field_expr(GpuEventRow, "instance_id")
            order_col = GpuEventRow.created_at.asc() if asc else GpuEventRow.created_at.desc()
            stmt = (
                select(GpuEventRow)
                .where(GpuEventRow.owner_id == owner_id, expr.in_(unique_ids))
                .order_by(order_col)
            )
            return [self._row(row) for row in session.scalars(stmt).all()]

    def list_executions_for_job(self, owner_id: str, job_id: str) -> list[dict]:
        with self.store.db_lock(), self.store.Session() as session:
            expr = self._json_field_expr(GpuExecutionRow, "job_id")
            stmt = (
                select(GpuExecutionRow)
                .where(GpuExecutionRow.owner_id == owner_id, expr == job_id)
                .order_by(GpuExecutionRow.created_at.asc())
            )
            return [self._row(row) for row in session.scalars(stmt).all()]

    def count_active(
        self,
        kind: str,
        owner_id: str,
        account_id: str,
        *,
        states=None,
        exclude_states=None,
        exclude_id: str | None = None,
    ) -> int:
        model = self._model(kind)
        with self.store.db_lock(), self.store.Session() as session:
            stmt = select(func.count(model.id)).where(
                model.owner_id == owner_id,
                model.account_id == account_id,
            )
            if states is not None:
                stmt = stmt.where(model.state.in_(tuple(states)))
            if exclude_states is not None:
                stmt = stmt.where(or_(model.state.is_(None), model.state.notin_(tuple(exclude_states))))
            if exclude_id is not None:
                stmt = stmt.where(model.id != exclude_id)
            return int(session.scalar(stmt) or 0)

    def has_unscoped_legacy_rows(self, owner_id: str) -> bool:
        """Fast SQL existence check replacing full-table scans in AccountService._ensure_default."""
        from .accounts import AccountService

        with self.store.db_lock(), self.store.Session() as session:
            for model in (GpuLeaseRow, GpuInstanceRow):
                stmt = (
                    select(model.id)
                    .where(model.owner_id == owner_id, or_(model.account_id.is_(None), model.account_id == ""))
                    .limit(1)
                )
                if session.scalar(stmt) is not None:
                    return True
            job_stmt = select(GpuJobRow).where(
                GpuJobRow.owner_id == owner_id,
                or_(GpuJobRow.account_id.is_(None), GpuJobRow.account_id == ""),
            )
            for row in session.scalars(job_stmt).all():
                if AccountService._is_unscoped_legacy_job(self._row(row)):
                    return True
            cred_stmt = (
                select(GpuCredentialRow)
                .where(
                    GpuCredentialRow.owner_id == owner_id,
                    or_(GpuCredentialRow.account_id.is_(None), GpuCredentialRow.account_id == ""),
                )
            )
            for row in session.scalars(cred_stmt).all():
                if (row.data or {}).get("purpose") in {"colab", "drive"}:
                    return True
            return False

    def distinct_owners(self, kind: str) -> set[str]:
        model = self._model(kind)
        with self.store.db_lock(), self.store.Session() as session:
            rows = session.scalars(select(model.owner_id).where(model.owner_id.is_not(None)).distinct()).all()
            return {str(owner) for owner in rows if owner}

    def record_gpu_diagnostics(self, job, diagnostics):
        """Save worker-measured devices on the running job, its lease and instance."""
        from .diagnostics import gpu_diagnostics

        clean = gpu_diagnostics(diagnostics)
        if clean is None:
            return None
        patch = {"gpu_diagnostics": clean, "gpu_reported": ", ".join(d["name"] for d in clean["devices"])}
        owner_id = job["owner_id"]
        with self.store.db_lock(), self.store.Session.begin() as session:
            self.store.begin_immediate(session)
            row = session.get(GpuJobRow, job["id"])
            if row is None or row.owner_id != owner_id or row.state != "running":
                return None
            rows = [row]
            for model, key in ((GpuLeaseRow, "lease_id"), (GpuInstanceRow, "instance_id")):
                related = session.get(model, job.get(key)) if job.get(key) else None
                if related is not None and related.owner_id == owner_id and related.state != "deleted":
                    rows.append(related)
            for item in rows:
                item.data = {**(item.data or {}), **copy.deepcopy(patch)}
                item.version += 1
                item.updated_at = utcnow()
            event = GpuEventRow(id=str(uuid.uuid4()), owner_id=owner_id, project_id=job.get("project_id"),
                                state="running", data={"job_id": job["id"], "state": "running",
                                "message": "实测 GPU：" + ", ".join(f"{d['name']} ({d['memory_mib']} MiB)" for d in clean["devices"])},
                                created_at=utcnow(), updated_at=utcnow())
            session.add(event)
            session.flush()
            return self._row(row)

    def commit_credential_refresh_result(self, owner, account_id, purpose, credential, patch, now, *, transient=False, revoke_sibling_ids=None):
        from .credential_lifecycle import commit_refresh

        return commit_refresh(self, owner, account_id, purpose, credential, patch, now, transient=transient,
                              revoke_sibling_ids=revoke_sibling_ids)

    def update(self, kind, id, patch, owner_id=None):
        model = self._model(kind)
        with self.store.db_lock(), self.store.Session.begin() as session:
            # SQLite ignores FOR UPDATE; acquire write lock upfront before read.
            self.store.begin_immediate(session)
            stmt = select(model).where(model.id == id)
            if owner_id is not None:
                stmt = stmt.where(model.owner_id == owner_id)
            row = session.scalar(stmt.with_for_update())
            if row is None:
                raise KeyError(id)
            changes = copy.deepcopy(dict(patch))
            row.data = {**(row.data or {}), **changes}
            for field in ("account_id", "instance_id", "current_job_id", "local_date", "adopted_endpoint_key"):
                if hasattr(model, field) and field in changes:
                    setattr(row, field, changes[field])
            if "state" in changes:
                row.state = changes["state"]
            if "project_id" in changes:
                row.project_id = changes["project_id"]
            row.version += 1
            row.updated_at = utcnow()
            session.flush()
            return self._row(row)

    def delete(self, kind, id, owner_id=None):
        model = self._model(kind)
        with self.store.db_lock(), self.store.Session.begin() as session:
            self.store.begin_immediate(session)
            stmt = select(model).where(model.id == id)
            if owner_id is not None:
                stmt = stmt.where(model.owner_id == owner_id)
            row = session.scalar(stmt)
            if row is None:
                raise KeyError(id)
            session.delete(row)
        return True

    def delete_asset(self, owner_id: str, asset_id: str) -> None:
        with self.store.db_lock(), self.store.Session.begin() as session:
            self.store.begin_immediate(session)
            asset_model = db_module.AssetRow
            asset = session.scalar(select(asset_model).where(
                asset_model.id == asset_id, asset_model.owner_id == owner_id,
            ).with_for_update())
            if asset is None:
                raise KeyError(asset_id)
            session.delete(asset)

    def create_job(self, owner_id, body, idempotency_key, *, admitted=None, record_id=None, before_insert=None, request_hash=None):
        raw = copy.deepcopy(dict(body))
        body_hash = request_hash or digest(raw)
        for attempt in range(8):
            try:
                with self.store.db_lock(), self.store.Session.begin() as session:
                    self.store.begin_immediate(session)
                    existing = session.scalar(
                        select(GpuJobRow).where(
                            GpuJobRow.owner_id == owner_id, GpuJobRow.idempotency_key == idempotency_key
                        )
                    )
                    if existing:
                        if existing.body_hash != body_hash:
                            raise ValueError("同一owner的idempotency_key已用于不同body")
                        return self._row(existing), False
                    policy = raw.get("execution_policy") or {}
                    payload = {
                        **raw,
                        "request_body": raw,
                        "idempotency_key": idempotency_key,
                        "body_hash": body_hash,
                        "state": "queued",
                        "provider": policy.get("provider", "mock"),
                        "workflow_key": raw.get("workflow_key"),
                        "workflow_version": raw.get("workflow_version"),
                        "model_id": raw.get("model_id"),
                        "params": copy.deepcopy(raw.get("params", {})),
                        "resolved_seed": None,
                        "snapshot": None,
                        "max_runtime_minutes": policy.get("max_runtime_minutes"),
                        "estimated_units": None,
                        "unit_rate": None,
                        "requested_outcome": None,
                        "cancel_requested": False,
                        "output_asset_ids": [],
                    }
                    if admitted is not None:
                        payload.update(copy.deepcopy(admitted))
                    row = GpuJobRow(
                        id=record_id or str(uuid.uuid4()),
                        owner_id=owner_id,
                        project_id=payload.get("project_id"),
                        account_id=payload.get("account_id"),
                        instance_id=payload.get("instance_id"),
                        state="queued",
                        data=payload,
                        version=0,
                        idempotency_key=idempotency_key,
                        body_hash=body_hash,
                        created_at=utcnow(),
                        updated_at=utcnow(),
                    )
                    if before_insert is not None:
                        before_insert(session, row)
                    session.add(row)
                    session.flush()
                    return self._row(row), True
            except IntegrityError:
                if attempt == 7:
                    raise ValueError("GPU job创建竞争失败，请重试")
                time.sleep(0.01 * (attempt + 1))
            except OperationalError as exc:
                if "locked" not in str(exc).lower() or attempt == 7:
                    raise
                time.sleep(0.02 * (attempt + 1))
        raise RuntimeError("GPU job创建未完成")

    def attach_idle_lease(self, owner_id, job_id, lease_id, now):
        with self.store.db_lock(), self.store.Session.begin() as session:
            self.store.begin_immediate(session)
            job=session.get(GpuJobRow,job_id)
            lease=session.get(GpuLeaseRow,lease_id,with_for_update=True)
            if not job or not lease or job.owner_id!=owner_id or lease.owner_id!=owner_id:
                return False
            if (lease.state!='idle' or job.state!='waiting_for_capacity' or job.data.get('cancel_requested')
                    or not job.data.get('compatibility_signature')
                    or job.data['compatibility_signature']!=lease.data.get('compatibility_signature')
                    or now>=min(float(lease.data.get('idle_deadline_at') or 0),float(lease.data.get('deadline_epoch') or 0))):
                return False
            lease.state='active'
            lease.data={**lease.data,'state':'active','owner_job_id':job_id,'current_job_id':job_id,
                        'last_active_at':now,'idle_deadline_at':None,
                        **({'handle':retarget_handle(lease.data['handle'],job_id)} if isinstance(lease.data.get('handle'),dict) else {})}
            job.data={**job.data,'lease_id':lease_id,'deadline_epoch':lease.data['deadline_epoch']}
            for row in (lease,job):
                row.version+=1
                row.updated_at=utcnow()
            return True

    def handoff_lease(self, owner_id, job_id, next_job_id, lease_id, now):
        """Transfer a lease under the same admission fence as allocation/bind."""
        with self.store.admission_lock(timeout=1.0) as acquired:
            if not acquired:
                return False
            return self._handoff_lease_locked(owner_id, job_id, next_job_id, lease_id, now)

    def _handoff_lease_locked(self, owner_id, job_id, next_job_id, lease_id, now):
        """Finish old job and transfer exclusive lease ownership in one DB transaction."""
        with self.store.db_lock(), self.store.Session.begin() as session:
            self.store.begin_immediate(session)
            job=session.get(GpuJobRow,job_id)
            following=session.get(GpuJobRow,next_job_id)
            lease=session.get(GpuLeaseRow,lease_id)
            def association(row, key):
                data_value = (row.data or {}).get(key)
                typed_value = getattr(row, key, None)
                if data_value not in (None, '') and typed_value not in (None, '') and data_value != typed_value:
                    return False, None
                return True, data_value if data_value not in (None, '') else typed_value

            valid = True
            associations = {}
            for name, row in (("job", job), ("following", following), ("lease", lease)):
                for key in ("account_id", "instance_id"):
                    ok, value = association(row, key) if row is not None else (False, None)
                    valid = valid and ok
                    associations[f"{name}_{key}"] = value
            instance_id = associations.get('job_instance_id') or associations.get('lease_instance_id')
            instance = session.get(GpuInstanceRow, instance_id) if instance_id else None
            if instance is not None:
                for key in ("account_id", "current_job_id"):
                    ok, value = association(instance, key)
                    valid = valid and ok
                    associations[f"instance_{key}"] = value
            if not valid or not all(row is not None and row.owner_id==owner_id for row in (job,following,lease)):
                raise ValueError('lease handoff association conflict')
            if instance_id and (instance is None or instance.owner_id != owner_id):
                raise ValueError('lease handoff instance ownership mismatch')
            if associations.get('job_instance_id') not in {None, instance_id} or associations.get('lease_instance_id') not in {None, instance_id}:
                raise ValueError('lease handoff instance mismatch')
            lease_account = associations.get('lease_account_id')
            if associations.get('job_account_id') not in {None, lease_account} or associations.get('following_account_id') not in {None, lease_account}:
                return False
            if instance is not None and (not associations.get('instance_account_id') or lease_account not in {None, associations['instance_account_id']}):
                return False
            if instance is not None and associations.get('instance_current_job_id') not in {None, job_id}:
                return False
            if job.state!='cleaning_up' or following.state not in {'queued','validating','waiting_for_capacity'}:
                return False
            if following.data.get('lease_id') not in {None,lease_id}:
                return False
            others=session.scalars(select(GpuLeaseRow).where(GpuLeaseRow.owner_id==owner_id)).all()
            if any(row.id!=lease_id and row.data.get('owner_job_id')==next_job_id and row.state!='deleted' for row in others):
                return False
            if following.data.get('cancel_requested') or lease.data.get('owner_job_id')!=job_id:
                return False
            lease_account = (lease.data or {}).get('account_id') or lease.account_id
            job_account = (job.data or {}).get('account_id') or job.account_id
            following_account = (following.data or {}).get('account_id') or following.account_id
            if any(value is not None and value != lease_account for value in (job_account, following_account)):
                return False
            instance_data = copy.deepcopy(instance.data or {}) if instance is not None else {}
            account_id = instance_data.get('account_id') or (instance.account_id if instance is not None else None)
            if instance is not None:
                lease_account = (lease.data or {}).get('account_id') or lease.account_id
                job_account = (job.data or {}).get('account_id') or job.account_id
                following_account = (following.data or {}).get('account_id') or following.account_id
                if not account_id or any(value not in {None, account_id} for value in (lease_account, job_account, following_account)):
                    return False
                if instance.current_job_id not in {None, job_id}:
                    return False
                if instance.state in {'deleted', 'unknown', 'releasing', 'cleanup_pending', 'quarantined'}:
                    return False
            if (job.data.get('compatibility_signature')!=following.data.get('compatibility_signature')
                    or not job.data.get('compatibility_signature')
                    or lease.state not in {'active','busy'}
                    or now>=float(lease.data.get('deadline_epoch') or 0)):
                return False
            execution_id = job.data.get('execution_id')
            execution=session.get(GpuExecutionRow, execution_id) if execution_id else None
            next_execution_id = following.data.get('execution_id')
            next_execution = session.get(GpuExecutionRow, next_execution_id) if next_execution_id else None
            def execution_matches(execution, expected_job_id):
                if execution is None or execution.owner_id != owner_id:
                    return False
                data = execution.data or {}
                for key, expected in (("job_id", expected_job_id), ("lease_id", lease_id),
                                      ("instance_id", instance_id), ("account_id", associations.get('instance_account_id') or lease_account)):
                    json_value = data.get(key)
                    typed_value = getattr(execution, key, None)
                    if json_value not in (None, '') and typed_value not in (None, '') and json_value != typed_value:
                        return False
                    value = json_value if json_value not in (None, '') else typed_value
                    if value not in (None, '') and value != expected:
                        return False
                return True

            if execution is not None and not execution_matches(execution, job_id):
                return False
            if next_execution is not None and not execution_matches(next_execution, next_job_id):
                return False
            from .ccu import execution_finished
            job.data={**job.data,'state':'completed','runtime_deleted':False,'stopped_at':now,
                      **execution_finished(job.data, now),
                      **({'instance_id':instance.id,'account_id':account_id} if instance is not None else {})}
            job.state='completed'
            if instance is not None:
                job.instance_id = instance.id
                job.account_id = account_id
            handed_spec = instance_data.get('runtime_spec_reported') or (job.data or {}).get('runtime_spec_reported')
            following.data={**following.data,'lease_id':lease_id,
                            'deadline_epoch':lease.data['deadline_epoch'],
                            'selection_reason':(job.data or {}).get('selection_reason') or 'reuse_idle',
                            **({'runtime_spec_reported':handed_spec} if handed_spec else {}),
                            **({'instance_id':instance.id,'account_id':account_id} if instance is not None else {})}
            if instance is not None:
                following.instance_id = instance.id
                following.account_id = account_id
            handle=lease.data.get('handle')
            # Handle ownership must follow the lease owner for every provider (real ones verify it).
            lease.data={**lease.data,'owner_job_id':next_job_id,'current_job_id':next_job_id,
                        'last_active_at':now,'state':'active',
                        **({'instance_id':instance.id,'account_id':account_id} if instance is not None else {}),
                        **({'handle':retarget_handle(handle,next_job_id)} if isinstance(handle,dict) else {})}
            lease.state='active'
            if instance is not None:
                lease.instance_id = instance.id
                lease.account_id = account_id
                instance_data.update(current_job_id=next_job_id, instance_id=instance.id, account_id=account_id,
                                     lease_id=lease_id, last_seen_at=now, runtime_deleted=False, state='allocating')
                instance.data = instance_data
                instance.current_job_id = next_job_id
                instance.account_id = account_id
                instance.state = 'allocating'
            execution_id = job.data.get('execution_id')
            execution=session.get(GpuExecutionRow, execution_id) if execution_id else None
            if execution is not None:
                execution.state='completed'
                execution.data={**execution.data,'state':'completed','job_id':job_id,'lease_id':lease_id,
                                'finished_at':now,
                                **({'instance_id':instance.id,'account_id':account_id} if instance is not None else {})}
                if instance is not None:
                    execution.instance_id=instance.id
                    execution.account_id=account_id
                execution.updated_at=utcnow()
                execution.version += 1
            next_execution_id = following.data.get('execution_id')
            next_execution = session.get(GpuExecutionRow, next_execution_id) if next_execution_id else None
            if next_execution is not None:
                next_execution.data={**next_execution.data,'job_id':next_job_id,'lease_id':lease_id,
                                     **({'instance_id':instance.id,'account_id':account_id} if instance is not None else {})}
                if instance is not None:
                    next_execution.instance_id=instance.id
                    next_execution.account_id=account_id
                next_execution.updated_at=utcnow()
                next_execution.version += 1
            for row in (job,following,lease):
                row.version+=1
                row.updated_at=utcnow()
            if instance is not None:
                instance.version += 1
                instance.updated_at=utcnow()
            return True

    @staticmethod
    def _cleanup_blocking(state):
        return state in {'creating', 'active', 'busy', 'idle', 'cleanup_pending', 'quarantined', 'releasing', 'deleting'}

    @classmethod
    def _claim_is_live(cls, data, now):
        claimed_at = data.get('cleanup_claimed_at')
        try:
            return claimed_at is not None and float(now) - float(claimed_at) < cls._CLEANUP_CLAIM_TTL_SECONDS
        except (TypeError, ValueError):
            return True

    def claim_orphan_lease(self, owner_id, lease_id, instance_id, token, now, *, idle_cleanup=False):
        """Fence a lease and its instance before orphan or idle cleanup.

        Admission is intentionally used here instead of dispatch: allocation and
        lease binding take the same short admission lock, while the provider call
        happens after this transaction commits.
        """
        with self.store.admission_lock(timeout=1.0) as acquired:
            if not acquired:
                return None
            with self.store.db_lock(), self.store.Session.begin() as session:
                self.store.begin_immediate(session)
                lease = session.scalar(select(GpuLeaseRow).where(GpuLeaseRow.id == lease_id, GpuLeaseRow.owner_id == owner_id))
                lease_instance_json = (lease.data or {}).get('instance_id') if lease is not None else None
                lease_instance_typed = lease.instance_id if lease is not None else None
                if (lease_instance_json not in (None, '') and lease_instance_typed not in (None, '')
                        and lease_instance_json != lease_instance_typed):
                    return None
                lease_instance_id = lease_instance_json or lease_instance_typed
                if lease is None or lease.state == 'deleted' or lease_instance_id != instance_id:
                    return None
                lease_data = lease.data or {}
                if lease_data.get("reverse_borrow_job_id") and not lease_data.get("force_stop"):
                    return None
                if lease.state == 'quarantined' and not lease_data.get('force_stop'):
                    return None
                if lease_data.get('cleanup_claim_token') not in {None, token} and self._claim_is_live(lease_data, now):
                    return None
                others = session.scalars(select(GpuLeaseRow).where(GpuLeaseRow.owner_id == owner_id)).all()
                if any(
                    row.id != lease_id
                    and ((row.data or {}).get('instance_id') or row.instance_id) == instance_id
                    and self._cleanup_blocking(row.state)
                    for row in others
                ):
                    return None
                instance = session.scalar(select(GpuInstanceRow).where(
                    GpuInstanceRow.id == instance_id, GpuInstanceRow.owner_id == owner_id
                ))
                if instance is None:
                    return None
                instance_data = copy.deepcopy(instance.data or {})
                instance_account_json = instance_data.get('account_id')
                instance_account_typed = instance.account_id
                lease_account_json = lease_data.get('account_id')
                lease_account_typed = lease.account_id
                if (instance_account_json in (None, '') or instance_account_typed in (None, '')
                        or lease_account_json in (None, '') or lease_account_typed in (None, '')
                        or instance_account_json != instance_account_typed
                        or lease_account_json != lease_account_typed
                        or lease_account_json != instance_account_json):
                    return None
                current_job = instance_data.get('current_job_id') or instance.current_job_id
                if current_job or instance.state in {'allocating', 'ready', 'busy', 'deleted', 'unknown', 'transferring', 'quarantined'}:
                    return None
                if idle_cleanup:
                    if (
                        lease.state != 'idle'
                        or instance.state not in {'retained_idle', 'releasing', 'cleanup_pending'}
                        or instance_data.get('lease_id') != lease_id
                        or lease_data.get('current_job_id')
                        or (
                            instance.state == 'retained_idle'
                            and not instance_data.get('manual_stop_requested')
                            and not (lease_data.get('native_comfy') and lease_data.get('native_draining'))
                            and now < min(float(lease_data.get('idle_deadline_at') or 0),
                                          float(lease_data.get('deadline_epoch') or 0))
                        )
                    ):
                        return None
                elif instance.state == 'retained_idle' or lease.state == 'idle':
                    return None
                if instance_data.get('cleanup_claim_token') not in {None, token} and self._claim_is_live(instance_data, now):
                    return None
                instance_data.update(
                    cleanup_claim_token=token,
                    cleanup_claimed_at=now,
                    runtime_deleted=False,
                )
                instance.state = 'cleanup_pending'
                instance.version += 1
                instance.updated_at = utcnow()
                instance.data = instance_data
                lease_data = copy.deepcopy(lease.data or {})
                lease_data.update(cleanup_claim_token=token, cleanup_claimed_at=now, state='deleting')
                lease.data = lease_data
                lease.state = 'deleting'
                lease.version += 1
                lease.updated_at = utcnow()
                session.flush()
                return self._row(lease), self._row(instance)

    def finish_orphan_lease(self, owner_id, lease_id, instance_id, token, now, *, confirmed, error=None, attempts=0):
        """Commit or release a previously fenced orphan cleanup claim."""
        with self.store.admission_lock(timeout=1.0) as acquired:
            if not acquired:
                return False
            with self.store.db_lock(), self.store.Session.begin() as session:
                self.store.begin_immediate(session)
                lease = session.scalar(select(GpuLeaseRow).where(GpuLeaseRow.id == lease_id, GpuLeaseRow.owner_id == owner_id))
                lease_instance_id = (lease.data or {}).get('instance_id') if lease is not None else None
                lease_instance_id = lease_instance_id or (lease.instance_id if lease is not None else None)
                if lease is None or lease_instance_id != instance_id:
                    return False
                data = copy.deepcopy(lease.data or {})
                if data.get('cleanup_claim_token') != token or lease.state != 'deleting':
                    return False
                if confirmed:
                    others = session.scalars(select(GpuLeaseRow).where(GpuLeaseRow.owner_id == owner_id)).all()
                    if any(
                        row.id != lease_id
                        and ((row.data or {}).get('instance_id') or row.instance_id) == instance_id
                        and self._cleanup_blocking(row.state)
                        for row in others
                    ):
                        return False
                    data.update(
                        state='deleted', last_seen=now, cleanup_claim_token=None,
                        remote_deleted=True, remote_deleted_at=now,
                        remote_delete_source='orphan_cleanup_provider_confirmation',
                        adopted_endpoint_key=None,
                    )
                    lease.state = 'deleted'
                    lease.adopted_endpoint_key = None
                else:
                    if isinstance(error, dict):
                        try:
                            delay = max(0.0, float(error.get("retry_after")))
                        except (TypeError, ValueError):
                            delay = min(
                                self._CLEANUP_RETRY_MAX_SECONDS,
                                self._CLEANUP_RETRY_BASE_SECONDS * (2 ** max(0, attempts - 1)),
                            )
                        last_error = error.get("message") or error.get("error") or str(error)
                    else:
                        delay = min(
                            self._CLEANUP_RETRY_MAX_SECONDS,
                            self._CLEANUP_RETRY_BASE_SECONDS * (2 ** max(0, attempts - 1)),
                        )
                        last_error = error or "delete not confirmed"
                    data.update(
                        state="cleanup_pending", delete_attempts=attempts,
                        cleanup_next_epoch=now + delay, last_error=last_error,
                        last_seen=now, cleanup_claim_token=None,
                    )
                    lease.state = "cleanup_pending"
                    instance = session.scalar(select(GpuInstanceRow).where(
                        GpuInstanceRow.id == instance_id, GpuInstanceRow.owner_id == owner_id
                    ))
                    if instance is not None:
                        instance_data = copy.deepcopy(instance.data or {})
                        if instance_data.get("cleanup_claim_token") == token:
                            instance_data.update(cleanup_claim_token=None, cleanup_claimed_at=None)
                            instance.data = instance_data
                            instance.version += 1
                            instance.updated_at = utcnow()
                lease.data = data
                lease.version += 1
                lease.updated_at = utcnow()
                session.flush()
                return True

    def claim_orphan_instance(self, owner_id, instance_id, lease_id, token, now):
        """Fence a historical instance before checking a deleted lease remotely.

        Old handoff rows may have a deleted lease without the provenance marker
        written by newer cleanup code.  The short admission transaction only
        claims a fully owned, terminal, unambiguous instance; provider I/O is
        deliberately performed after it commits.
        """
        with self.store.admission_lock(timeout=1.0) as acquired:
            if not acquired:
                return None
            with self.store.db_lock(), self.store.Session.begin() as session:
                self.store.begin_immediate(session)
                instance = session.scalar(select(GpuInstanceRow).where(
                    GpuInstanceRow.id == instance_id, GpuInstanceRow.owner_id == owner_id
                ))
                lease = session.scalar(select(GpuLeaseRow).where(
                    GpuLeaseRow.id == lease_id, GpuLeaseRow.owner_id == owner_id
                ))
                if instance is None or lease is None or instance.state not in {"releasing", "cleanup_pending"}:
                    return None
                if lease.state != "deleted":
                    return None
                instance_data = copy.deepcopy(instance.data or {})
                lease_data = copy.deepcopy(lease.data or {})

                def identity(row, data, key):
                    json_value = data.get(key)
                    typed_value = getattr(row, key, None)
                    if json_value not in (None, "") and typed_value not in (None, "") and json_value != typed_value:
                        return None, False
                    return (json_value if json_value not in (None, "") else typed_value), True

                instance_identity = {}
                lease_identity = {}
                for key in ("account_id", "instance_id", "current_job_id", "local_date"):
                    value, valid = identity(instance, instance_data, key)
                    if not valid:
                        return None
                    instance_identity[key] = value
                for key in ("account_id", "instance_id"):
                    value, valid = identity(lease, lease_data, key)
                    if not valid:
                        return None
                    lease_identity[key] = value
                if (
                    not instance_identity["account_id"]
                    or instance_identity["account_id"] != lease_identity["account_id"]
                    or instance_identity["instance_id"] not in (None, instance_id)
                    or lease_data.get("provider") not in {"mock", "colab"}
                    or instance_data.get("provider") not in {None, lease_data.get("provider")}
                    or not lease_data.get("runtime_id")
                    or not lease_data.get("request_id")
                ):
                    return None
                if lease_data.get("remote_delete_source") not in (None, ""):
                    return None
                for row_data in (instance_data, lease_data):
                    retry_at = row_data.get("cleanup_next_epoch")
                    if retry_at is not None:
                        try:
                            if float(now) < float(retry_at):
                                return None
                        except (TypeError, ValueError):
                            return None
                current_job_id = instance_identity["current_job_id"]
                owner_job_id = lease_data.get("owner_job_id")
                if not owner_job_id:
                    return None
                jobs = session.scalars(select(GpuJobRow).where(GpuJobRow.owner_id == owner_id)).all()
                by_id = {row.id: row for row in jobs}
                related = [row for row in jobs if row.id in {current_job_id, owner_job_id}
                           or ((row.data or {}).get("instance_id") or row.instance_id) == instance_id]
                if any(row.state not in {"completed", "failed", "cancelled"} for row in related):
                    return None
                provider = lease_data.get("provider")
                owner_job = by_id.get(owner_job_id)
                if owner_job is None or owner_job.state not in {"completed", "failed", "cancelled"}:
                    return None
                lease_instance_id = lease_identity["instance_id"]
                owner_job_data = owner_job.data or {}
                owner_job_instance = owner_job_data.get("instance_id") or owner_job.instance_id
                if lease_instance_id not in (None, instance_id):
                    # A completed handoff may have rebound this lease to the
                    # successor instance.  Accept it only when the lease and
                    # its current owner job agree exactly on that successor.
                    if owner_job_instance != lease_instance_id or lease_instance_id == instance_id:
                        return None
                for row in related:
                    row_data = row.data or {}
                    row_account = row_data.get("account_id") or row.account_id
                    row_instance = row_data.get("instance_id") or row.instance_id
                    row_provider = row_data.get("provider") or (row_data.get("execution_policy") or {}).get("provider")
                    allowed_instances = {None, instance_id}
                    if row.id == owner_job_id and lease_instance_id not in (None, instance_id):
                        allowed_instances.add(lease_instance_id)
                    if (
                        row_account not in (None, instance_identity["account_id"])
                        or row_instance not in allowed_instances
                        or row_provider not in (None, provider)
                    ):
                        return None
                if current_job_id and current_job_id not in by_id:
                    return None
                leases = session.scalars(select(GpuLeaseRow).where(GpuLeaseRow.owner_id == owner_id)).all()
                runtime_id = lease_data.get("runtime_id")
                if any(
                    row.id != lease_id
                    and row.state != "deleted"
                    and (
                        ((row.data or {}).get("instance_id") or row.instance_id) == instance_id
                        or (row.data or {}).get("runtime_id") == runtime_id
                    )
                    for row in leases
                ):
                    return None
                claimed = instance_data.get("cleanup_claim_token")
                if claimed not in (None, token) and self._claim_is_live(instance_data, now):
                    return None
                instance_data.update(
                    cleanup_claim_token=token,
                    cleanup_claimed_at=now,
                    cleanup_claim_lease_id=lease_id,
                    cleanup_claim_instance_id=instance_id,
                    cleanup_claim_current_job_id=current_job_id,
                    runtime_deleted=False,
                )
                instance.state = "cleanup_pending"
                instance.data = instance_data
                instance.version += 1
                instance.updated_at = utcnow()
                lease_data.update(
                    cleanup_claim_token=token,
                    cleanup_claimed_at=now,
                    cleanup_claim_lease_id=lease_id,
                    cleanup_claim_instance_id=lease_identity["instance_id"],
                    cleanup_claim_owner_job_id=owner_job_id,
                    cleanup_claim_runtime_id=runtime_id,
                )
                lease.data = lease_data
                lease.version += 1
                lease.updated_at = utcnow()
                session.flush()
                return self._row(instance), self._row(lease)

    def finish_orphan_instance(
        self, owner_id, instance_id, lease_id, token, now, *, confirmed, error=None, expected_version=None,
        expected_lease_version=None
    ):
        """Persist or release a fenced historical-instance reconciliation."""
        from . import ccu

        account = None
        with self.store.admission_lock(timeout=1.0) as acquired:
            if not acquired:
                return False
            with ccu.transaction(self, owner_id) as session:
                instance = session.scalar(select(GpuInstanceRow).where(
                    GpuInstanceRow.id == instance_id, GpuInstanceRow.owner_id == owner_id
                ))
                lease = session.scalar(select(GpuLeaseRow).where(
                    GpuLeaseRow.id == lease_id, GpuLeaseRow.owner_id == owner_id
                ))
                if instance is None or lease is None or lease.state != "deleted":
                    return False
                if expected_lease_version is None or lease.version != expected_lease_version:
                    return False
                if expected_version is None or instance.version != expected_version or instance.state != "cleanup_pending":
                    return False
                data = copy.deepcopy(instance.data or {})
                if (
                    data.get("cleanup_claim_token") != token
                    or data.get("cleanup_claim_lease_id") != lease_id
                    or data.get("cleanup_claim_instance_id") != instance_id
                ):
                    return False
                lease_data = copy.deepcopy(lease.data or {})
                if (
                    lease_data.get("cleanup_claim_token") != token
                    or lease_data.get("cleanup_claim_lease_id") != lease_id
                    or lease_data.get("cleanup_claim_owner_job_id") != lease_data.get("owner_job_id")
                    or lease_data.get("cleanup_claim_runtime_id") != lease_data.get("runtime_id")
                ):
                    return False
                lease_instance_json = lease_data.get("instance_id")
                lease_instance_typed = lease.instance_id
                if (
                    lease_instance_json not in (None, "")
                    and lease_instance_typed not in (None, "")
                    and lease_instance_json != lease_instance_typed
                ):
                    return False
                if (lease_instance_json or lease_instance_typed) != lease_data.get("cleanup_claim_instance_id"):
                    return False
                owner_job_id = lease_data.get("owner_job_id")
                owner_job = session.scalar(select(GpuJobRow).where(
                    GpuJobRow.id == owner_job_id, GpuJobRow.owner_id == owner_id
                ))
                if owner_job is None or owner_job.state not in {"completed", "failed", "cancelled"}:
                    return False
                claimed_current_job = data.get("cleanup_claim_current_job_id")
                current_job_id = data.get("current_job_id")
                if current_job_id != claimed_current_job:
                    return False
                if current_job_id:
                    current_job = session.scalar(select(GpuJobRow).where(
                        GpuJobRow.id == current_job_id, GpuJobRow.owner_id == owner_id
                    ))
                    if current_job is None or current_job.state not in {"completed", "failed", "cancelled"}:
                        return False
                if confirmed:
                    leases = session.scalars(select(GpuLeaseRow).where(GpuLeaseRow.owner_id == owner_id)).all()
                    runtime_id = lease_data.get("runtime_id")
                    if any(
                        row.id != lease_id
                        and row.state != "deleted"
                        and (
                            ((row.data or {}).get("instance_id") or row.instance_id) == instance_id
                            or (row.data or {}).get("runtime_id") == runtime_id
                        )
                        for row in leases
                    ):
                        return False
                    data.update(
                        current_job_id=None,
                        runtime_deleted=True,
                        remote_deleted=True,
                        remote_deleted_at=now,
                        remote_delete_source="orphan_reconciliation_provider_confirmation",
                        retention_reserved=0.0,
                        deleted_at=now,
                        deletion_confirmed_at=now,
                        last_seen_at=now,
                        cleanup_claim_token=None,
                        cleanup_claimed_at=None,
                        cleanup_claim_lease_id=None,
                        cleanup_claim_instance_id=None,
                        cleanup_claim_current_job_id=None,
                    )
                    instance.state = "deleted"
                    instance.current_job_id = None
                else:
                    data.update(
                        cleanup_claim_token=None,
                        cleanup_claimed_at=None,
                        cleanup_next_epoch=now + self._CLEANUP_RETRY_BASE_SECONDS,
                        last_error=error or "remote deletion not confirmed",
                        last_seen_at=now,
                        cleanup_claim_lease_id=None,
                        cleanup_claim_instance_id=None,
                        cleanup_claim_current_job_id=None,
                    )
                    instance.state = "cleanup_pending"
                instance.data = data
                instance.version += 1
                instance.updated_at = utcnow()
                lease_data.pop("cleanup_claim_token", None)
                lease_data.pop("cleanup_claimed_at", None)
                lease_data.pop("cleanup_claim_lease_id", None)
                lease_data.pop("cleanup_claim_instance_id", None)
                lease_data.pop("cleanup_claim_owner_job_id", None)
                lease_data.pop("cleanup_claim_runtime_id", None)
                if confirmed:
                    lease_data.update(
                        remote_deleted=True,
                        remote_deleted_at=now,
                        remote_delete_source="orphan_reconciliation_provider_confirmation",
                    )
                lease.data = lease_data
                lease.version += 1
                lease.updated_at = utcnow()
                if confirmed:
                    account = ccu.close_instance_session(
                        self, owner_id, instance_id, now, "orphan_reconciliation", session=session,
                    )
        if account:
            ccu.sample_and_record(self, owner_id, account, "delete_after")
        return True

    def record_usage_once(self, owner_id, payload):
        # Deterministic primary key provides DB-enforced dedupe across processes.
        identity=digest([owner_id,payload['job_id'],payload.get('execution_id')])
        try:
            return self.create('usage',owner_id,payload,record_id=identity)
        except (IntegrityError, ValueError):
            existing=self.get('usage',identity,owner_id)
            if existing is None:
                raise
            return existing

    def retry_attempt(self, job_id, owner_id, key):
        """Requeue a cleaned failed Mock job; immutable snapshot and executions survive."""
        if not key or len(key)>200:
            raise ValueError('idempotency key required')
        with self.store.db_lock(), self.store.Session.begin() as session:
            self.store.begin_immediate(session)
            job=session.scalar(select(GpuJobRow).where(GpuJobRow.id==job_id,GpuJobRow.owner_id==owner_id).with_for_update())
            if not job:
                raise KeyError(job_id)
            data=copy.deepcopy(job.data)
            keys=data.get('attempt_retry_keys') or []
            if key in keys:
                return self._row(job)
            if job.state not in {'failed','cancelled'}:
                raise ValueError('job must be failed or cancelled')
            if data.get('provider',(data.get('execution_policy') or {}).get('provider','mock'))!='mock':
                raise ValueError('same-job retry is currently Mock only')
            snapshot=data.get('snapshot') or {}
            if data.get('prep') or any(snapshot.get(k) or data.get(k) for k in ('system_smoke','workflow_smoke','prep','creation_warmup')) or (data.get('request_body') or {}).get('kind'):
                raise ValueError('special job requires its confirmation entry')
            leases=session.scalars(select(GpuLeaseRow).where(GpuLeaseRow.owner_id==owner_id)).all()
            if any(row.data.get('owner_job_id')==job_id and row.state!='deleted' for row in leases):
                raise ValueError('lease cleanup must be confirmed before retry')
            history=data.get('attempt_history') or []
            history.append({k:copy.deepcopy(v) for k,v in data.items() if k not in {'snapshot','request_body','attempt_history','attempt_retry_keys'}})
            transient={
                'execution_id','lease_id','outputs','output_asset_ids','persisted_outputs','error_code','error_message','error_details',
                'cancel_requested','requested_outcome','cleanup_final_state','cleanup_attempts','cleanup_next_epoch',
                'upload_attempts','started_epoch','stopped_at','deadline_epoch','task_deadline_epoch','validated_epoch','budget_reserved',
                'execution_started_at','execution_ended_at','execution_seconds','ccu_before','ccu_after','ccu_after_at',
                'runtime_deleted','actual_units','prep_report','progress','awaiting_prep',
                'instance_completion_recorded','instance_id','instance_state','instance_bound','account_id',
                'requested_instance_id',
                'account_alias_snapshot','selection_reason','allocation_key','attempt_id','runtime_id','request_id',
                'stage','stage_started','worker_timings','native_proxy_wait_started','native_proxy_wait_logged',
                'output_bytes','started_at','finished_at','poll_retry_count','poll_retry_at',
                'start_retry_count','start_retry_at',
                'gpu_reported','gpu_diagnostics',
            }
            for k in transient:
                data.pop(k,None)
            policy=data.get('execution_policy')
            if isinstance(policy, Mapping) and ('instance_id' in policy or 'requested_instance_id' in policy):
                data['execution_policy']={**policy,'instance_id':None,'requested_instance_id':None}
            data.update(state='queued',attempt_history=history,attempt_retry_keys=[*keys,key],attempt_id=key)
            job.data=data
            job.state='queued'
            job.instance_id = None
            job.account_id = None
            job.version+=1
            job.updated_at=utcnow()
            session.add(GpuEventRow(id=str(uuid.uuid4()),owner_id=owner_id,project_id=job.project_id,state='queued',
                version=0,created_at=utcnow(),updated_at=utcnow(),data={'job_id':job_id,'state':'queued','message':'Mock retry attempt queued; previous evidence retained'}))
            session.flush()
            return self._row(job)

    def prepare_execution(self, job_id, owner_id, lease_id, now):
        """Persist execution identity before start, atomically with its attempt record."""
        with self.store.db_lock(), self.store.Session.begin() as session:
            self.store.begin_immediate(session)
            job=session.scalar(select(GpuJobRow).where(GpuJobRow.id==job_id,GpuJobRow.owner_id==owner_id).with_for_update())
            lease=session.get(GpuLeaseRow,lease_id)
            if not job or not lease or lease.owner_id!=owner_id:
                raise KeyError(job_id)
            if job.state!='loading':
                raise ValueError('job is not ready to start')
            lease_data = lease.data or {}
            if lease_data.get("runtime_origin") == "external_adopted" and (
                job.data.get("cancel_requested") or lease_data.get("native_draining")
            ):
                raise ValueError("adopted runtime is stopping")
            lease_owner_job = lease_data.get('owner_job_id')
            borrowed = (
                job.data.get("cu_accounting_mode") == "native_session_reference"
                and lease_data.get("reverse_borrow_job_id") == job_id
                and lease_data.get("native_ready") is True
            )
            if job.data.get("cu_accounting_mode") == "native_session_reference" and not borrowed:
                raise ValueError("native lease borrow is no longer active")
            if not borrowed and lease_owner_job is not None and lease_owner_job != job_id:
                raise ValueError('lease does not belong to job')
            if job.data.get('lease_id') not in {None, lease_id}:
                raise ValueError('job lease identity mismatch')
            if lease.state not in {'creating', 'active', 'busy'} and not (borrowed and lease.state == 'idle'):
                raise ValueError('lease is not active')
            job_account = job.data.get('account_id') or job.account_id
            lease_account = lease_data.get('account_id') or lease.account_id
            if job_account is not None and lease_account is not None and job_account != lease_account:
                raise ValueError('lease account mismatch')
            job_instance = job.data.get('instance_id') or job.instance_id
            lease_instance = lease_data.get('instance_id') or lease.instance_id
            if job_instance is not None and lease_instance is not None and job_instance != lease_instance:
                raise ValueError('lease instance mismatch')
            existing_execution_id = job.data.get('execution_id')
            if existing_execution_id:
                execution = session.get(GpuExecutionRow, existing_execution_id)
                if execution is None or execution.owner_id != owner_id:
                    raise ValueError('execution association mismatch')
                expected = {'job_id': job_id, 'lease_id': lease_id,
                            'instance_id': job_instance or lease_instance,
                            'account_id': job_account or lease_account}
                for key, expected_value in expected.items():
                    json_value = (execution.data or {}).get(key)
                    typed_value = getattr(execution, key, None)
                    if json_value not in (None, '') and typed_value not in (None, '') and json_value != typed_value:
                        raise ValueError('execution association conflict')
                    value = json_value if json_value not in (None, '') else typed_value
                    if expected_value not in (None, '') and value != expected_value:
                        raise ValueError('execution association mismatch')
                return self._row(job)
            execution_id=str(uuid.uuid4())
            if borrowed:
                lease.data = {**lease.data, "reverse_borrow_execution_id": execution_id}
                lease.version += 1
                lease.updated_at = utcnow()
            attempt=int(job.data.get('attempt_number') or 0)+1
            job.data={**job.data,'execution_id':execution_id,'attempt_number':attempt,'execution_started_at':now}
            job.version+=1
            job.updated_at=utcnow()
            lease_data = lease.data or {}
            instance_id = job.data.get('instance_id') or lease_data.get('instance_id') or lease.instance_id
            account_id = job.data.get('account_id') or lease_data.get('account_id') or lease.account_id
            session.add(GpuExecutionRow(id=execution_id,owner_id=owner_id,project_id=job.project_id,
                account_id=account_id,instance_id=instance_id,
                state='starting',version=0,created_at=utcnow(),updated_at=utcnow(),
                data={'job_id':job_id,'lease_id':lease_id,'attempt':attempt,
                      'worker_session_id':lease_id,'started_at':now,'state':'starting',
                      'instance_id':instance_id,'account_id':account_id}))
            session.flush()
            return self._row(job)

    def transition_job(
        self, job_id, owner_id, state, message, patch, now, expected_state=None, expected_execution_id=...,
        *, retry_execution_error=None,
    ):
        """Commit job, execution, batch aggregate and audit event together."""
        terminal={'completed','failed','cancelled'}
        progress=patch.get('progress')
        if progress is not None and (isinstance(progress,bool) or not isinstance(progress,(int,float)) or not 0<=progress<=1):
            raise ValueError('progress必须在0到1之间')
        with self.store.db_lock(), self.store.Session.begin() as session:
            self.store.begin_immediate(session)
            job=session.scalar(select(GpuJobRow).where(GpuJobRow.id==job_id,GpuJobRow.owner_id==owner_id).with_for_update())
            if not job:
                raise KeyError(job_id)
            if expected_state is not None and job.state!=expected_state:
                return self._row(job)
            if expected_execution_id is not ... and job.data.get('execution_id')!=expected_execution_id:
                return self._row(job)
            if job.state in terminal:
                return self._row(job)
            if (job.data.get("cancel_requested") and job.data.get("error_code") == "CU_BALANCE_FLOOR_REACHED"
                    and state not in {"cleaning_up", "cleanup_pending", "cancelled"}):
                return self._row(job)
            if state in terminal | {'cleaning_up', 'cleanup_pending'}:
                from .ccu import execution_finished
                patch = {**patch, **execution_finished(job.data, now)}
            execution_id = job.data.get('execution_id') if retry_execution_error else patch.get(
                'execution_id', job.data.get('execution_id')
            )
            execution_state = 'failed' if retry_execution_error else state
            job.state=state
            job.data={**job.data,**copy.deepcopy(patch),'state':state}
            job.version+=1
            job.updated_at=utcnow()
            if execution_id and execution_state in terminal|{'running','uploading'}:
                execution=session.get(GpuExecutionRow,execution_id)
                if execution and execution.owner_id!=owner_id:
                    raise ValueError('execution owner mismatch')
                if execution and execution.data.get('job_id') not in {None,job_id}:
                    raise ValueError('execution job identity mismatch')
                if execution and (not retry_execution_error or execution.state not in terminal):
                    changes={'state':execution_state}
                    if execution_state in terminal:
                        changes.update(finished_at=now,error_code=retry_execution_error or job.data.get('error_code'))
                    execution.state=execution_state
                    execution.data={**execution.data,**changes}
                    execution.version+=1
                    execution.updated_at=utcnow()
            data={'job_id':job_id,'state':state,'message':message}
            if progress is not None:
                data['progress']=progress
            session.add(GpuEventRow(id=str(uuid.uuid4()),owner_id=owner_id,
                project_id=job.project_id,state=state,data=data,version=0,
                created_at=utcnow(),updated_at=utcnow()))
            session.flush()
            return self._row(job)

    def event(self, job_id, owner_id, state, message, progress=None):
        job = self.get("jobs", job_id, owner_id)
        if job is None:
            raise KeyError(job_id)
        if progress is not None and (
            isinstance(progress, bool) or not isinstance(progress, (int, float)) or not 0 <= progress <= 1
        ):
            raise ValueError("progress必须在0到1之间")
        data = {"job_id": job_id, "message": message, "state": state}
        if progress is not None:
            data["progress"] = progress
        return self.create("events", owner_id, data, project_id=job.get("project_id"))

    # ---- Dialect-safe JSON query helpers -------------------------------------------
    def _is_sqlite(self) -> bool:
        return self.store.engine.dialect.name == "sqlite"

    def _json_path(self, model, *keys: str):
        if self._is_sqlite():
            return func.json_extract(model.data, "$." + ".".join(keys))
        expr = model.data
        for key in keys:
            expr = expr[key]
        return expr

    def _json_text(self, model, *keys: str):
        if self._is_sqlite():
            return func.json_extract(model.data, "$." + ".".join(keys))
        expr = model.data
        for key in keys:
            expr = expr[key]
        return expr.as_string()

    def _json_is_true(self, model, *keys: str, strict_bool: bool = False):
        if self._is_sqlite():
            path = "$." + ".".join(keys)
            if strict_bool:
                return func.json_type(model.data, path) == "true"
            return func.json_extract(model.data, path) == 1
        expr = model.data
        for key in keys:
            expr = expr[key]
        if strict_bool:
            return cast(expr, Text) == "true"
        return expr.as_string().in_(("true", "1"))

    def _json_is_not_true(self, model, *keys: str, strict_bool: bool = False):
        if self._is_sqlite():
            path = "$." + ".".join(keys)
            if strict_bool:
                jtype = func.json_type(model.data, path)
                return or_(jtype.is_(None), jtype != "true")
            jval = func.json_extract(model.data, path)
            return or_(jval.is_(None), jval != 1)
        expr = model.data
        for key in keys:
            expr = expr[key]
        if strict_bool:
            return or_(expr.as_string().is_(None), cast(expr, Text) != "true")
        as_str = expr.as_string()
        return or_(as_str.is_(None), as_str.notin_(("true", "1")))

    def _json_is_null(self, model, *keys: str):
        return self._json_text(model, *keys).is_(None)

    def _json_is_not_null(self, model, *keys: str):
        return self._json_text(model, *keys).is_not(None)

    def _json_nonempty_object(self, model, *keys: str):
        if self._is_sqlite():
            path = "$." + ".".join(keys)
            return and_(
                func.json_type(model.data, path) == "object",
                func.json_extract(model.data, path) != "{}",
            )
        expr = model.data
        for key in keys:
            expr = expr[key]
        return and_(
            func.json_typeof(expr) == "object",
            func.length(func.trim(cast(expr, Text))) > 2,
        )

    def _system_job_predicate(self):
        wf_key = self._json_text(GpuJobRow, "workflow_key")
        return or_(
            self._json_is_true(GpuJobRow, "snapshot", "native_comfy", strict_bool=True),
            self._json_is_true(GpuJobRow, "snapshot", "system_smoke", strict_bool=True),
            wf_key.like("system/%"),
        )

    def _non_system_job_predicate(self):
        wf_key = self._json_text(GpuJobRow, "workflow_key")
        return and_(
            self._json_is_not_true(GpuJobRow, "snapshot", "native_comfy", strict_bool=True),
            self._json_is_not_true(GpuJobRow, "snapshot", "system_smoke", strict_bool=True),
            or_(wf_key.is_(None), not_(wf_key.like("system/%"))),
        )

    def _job_active_predicate(self):
        terminal = tuple(UI_TERMINAL_JOB_STATES)
        return or_(
            GpuJobRow.state.is_(None),
            and_(
                GpuJobRow.state.notin_(terminal),
                func.lower(GpuJobRow.state).notin_(terminal),
            ),
        )

    def _job_visible_predicate(self):
        return or_(
            self._json_is_null(GpuJobRow, "history_cleared_at"),
            self._job_active_predicate(),
        )

    def _instance_visible_predicate(self):
        return or_(
            GpuInstanceRow.state.is_(None),
            GpuInstanceRow.state != "deleted",
            self._json_is_null(GpuInstanceRow, "history_cleared_at"),
        )

    def _instance_active_predicate(self):
        return and_(
            GpuInstanceRow.state.is_not(None),
            func.lower(GpuInstanceRow.state).in_(tuple(OVERVIEW_ACTIVE_INSTANCE_STATES)),
            self._json_is_not_true(GpuInstanceRow, "runtime_deleted", strict_bool=False),
        )

    def _instance_native_pool_predicate(self):
        from .instances import POOL_NATIVE, VALID_POOLS

        pool_expr = self._json_text(GpuInstanceRow, "instance_pool")
        var_direct = self._json_text(GpuInstanceRow, "runtime_spec_requested", "variant")
        var_nested = self._json_text(GpuInstanceRow, "runtime_spec_requested", "key", "variant")
        not_cpu = and_(
            or_(var_direct.is_(None), var_direct.notin_(("CPU", "VARIANT_CPU"))),
            or_(var_nested.is_(None), var_nested.notin_(("CPU", "VARIANT_CPU"))),
        )
        return or_(
            self._json_is_true(GpuInstanceRow, "native_comfy", strict_bool=True),
            pool_expr == POOL_NATIVE,
            and_(
                or_(pool_expr.is_(None), pool_expr.notin_(tuple(VALID_POOLS | {"ephemeral"}))),
                not_cpu,
            ),
        )

    def _instance_native_ready_predicate(self):
        return and_(
            GpuInstanceRow.state.is_not(None),
            func.lower(GpuInstanceRow.state).in_(tuple(NATIVE_READY_INSTANCE_STATES)),
            self._json_is_not_true(GpuInstanceRow, "runtime_deleted", strict_bool=False),
            self._instance_native_pool_predicate(),
        )

    # ---- Whitelisted summary projections -------------------------------------------
    def _job_summary_columns(self):
        return (
            GpuJobRow.id.label("id"),
            GpuJobRow.project_id.label("project_id"),
            GpuJobRow.account_id.label("account_id"),
            GpuJobRow.instance_id.label("instance_id"),
            GpuJobRow.state.label("state"),
            GpuJobRow.created_at.label("created_at"),
            GpuJobRow.updated_at.label("updated_at"),
            self._json_text(GpuJobRow, "account_id").label("data_account_id"),
            self._json_text(GpuJobRow, "instance_id").label("data_instance_id"),
            self._json_text(GpuJobRow, "workflow_key").label("workflow_key"),
            self._json_text(GpuJobRow, "workflow_version").label("workflow_version"),
            self._json_text(GpuJobRow, "model_id").label("model_id"),
            self._json_text(GpuJobRow, "job_kind").label("job_kind"),
            self._json_text(GpuJobRow, "provider").label("provider"),
            self._json_text(GpuJobRow, "progress").label("progress"),
            self._json_text(GpuJobRow, "stage").label("stage"),
            self._json_text(GpuJobRow, "stage_progress").label("stage_progress"),
            self._json_text(GpuJobRow, "stage_detail").label("stage_detail"),
            self._json_text(GpuJobRow, "batch_id").label("batch_id"),
            self._json_text(GpuJobRow, "queue_order").label("queue_order"),
            self._json_text(GpuJobRow, "prep").label("prep"),
            self._json_text(GpuJobRow, "lora_train").label("lora_train"),
            self._json_text(GpuJobRow, "fizgig_native").label("fizgig_native"),
            self._json_text(GpuJobRow, "train_run_id").label("train_run_id"),
            self._json_text(GpuJobRow, "fizgig_session_id").label("fizgig_session_id"),
            self._json_text(GpuJobRow, "cancel_requested").label("cancel_requested"),
            self._json_text(GpuJobRow, "started_at").label("started_at"),
            self._json_text(GpuJobRow, "completed_at").label("completed_at"),
            self._json_text(GpuJobRow, "execution_seconds").label("execution_seconds"),
            self._json_text(GpuJobRow, "error_code").label("error_code"),
            self._json_text(GpuJobRow, "error_message").label("error_message"),
            self._json_text(GpuJobRow, "account_alias_snapshot").label("account_alias_snapshot"),
            self._json_text(GpuJobRow, "instance_label").label("instance_label"),
            self._json_text(GpuJobRow, "instance_state").label("instance_state"),
            self._json_text(GpuJobRow, "instance_deleted_reason").label("instance_deleted_reason"),
            self._json_text(GpuJobRow, "instance_pool").label("instance_pool"),
            self._json_text(GpuJobRow, "gpu_reported").label("gpu_reported"),
            self._json_text(GpuJobRow, "retained_until").label("retained_until"),
            self._json_path(GpuJobRow, "output_asset_ids").label("output_asset_ids"),
            self._json_text(GpuJobRow, "workflow_smoke").label("workflow_smoke"),
            self._json_text(GpuJobRow, "snapshot", "workflow_smoke").label("snap_workflow_smoke"),
            self._json_text(GpuJobRow, "snapshot", "native_comfy").label("snap_native_comfy"),
            self._json_text(GpuJobRow, "snapshot", "system_smoke").label("snap_system_smoke"),
            self._json_text(GpuJobRow, "snapshot", "lora_train").label("snap_lora_train"),
            self._json_text(GpuJobRow, "snapshot", "fizgig_native").label("snap_fizgig_native"),
            self._json_text(GpuJobRow, "snapshot", "train_run_id").label("snap_train_run_id"),
            self._json_text(GpuJobRow, "snapshot", "fizgig_session_id").label("snap_fizgig_session_id"),
            self._json_text(GpuJobRow, "snapshot", "run_name").label("snap_run_name"),
            self._json_text(GpuJobRow, "snapshot", "arch").label("snap_arch"),
            self._json_path(GpuJobRow, "snapshot", "arch_list").label("snap_arch_list"),
            self._json_text(GpuJobRow, "snapshot", "dataset_id").label("snap_dataset_id"),
            self._json_text(GpuJobRow, "snapshot", "resume_from_epoch").label("snap_resume_from_epoch"),
            self._json_path(GpuJobRow, "requested_spec").label("requested_spec"),
            self._json_path(GpuJobRow, "execution_policy", "requested_spec").label("policy_requested_spec"),
            self._json_path(GpuJobRow, "snapshot", "manifest", "compute_spec").label("snap_compute_spec"),
            func.coalesce(
                self._json_text(GpuJobRow, "allocation_channel"),
                self._json_text(GpuJobRow, "execution_policy", "allocation_channel"),
            ).label("allocation_channel"),
            self._json_path(GpuJobRow, "allocation_retry").label("allocation_retry"),
            self._json_text(GpuJobRow, "reverse_request", "model_key").label("rev_model_key"),
            self._json_text(GpuJobRow, "reverse_request", "model_label").label("rev_model_label"),
            self._json_text(GpuJobRow, "reverse_request", "tag_model_label").label("rev_tag_model_label"),
            self._json_text(GpuJobRow, "reverse_request", "output_style").label("rev_output_style"),
            self._json_text(GpuJobRow, "reverse_request", "target_mode").label("rev_target_mode"),
            self._json_path(GpuJobRow, "reverse_request", "effective_spec").label("rev_effective_spec"),
            self._json_text(GpuJobRow, "reverse_request", "borrowed_native").label("rev_borrowed_native"),
            self._json_text(GpuJobRow, "reverse_request", "hf_space_custom").label("rev_hf_space_custom"),
            self._json_text(GpuJobRow, "reverse_request", "source_summary", "has_thumbnail").label("rev_has_thumbnail"),
            self._json_text(GpuJobRow, "caption_request", "dataset_name").label("cap_dataset_name"),
            self._json_text(GpuJobRow, "caption_request", "engine").label("cap_engine"),
            self._json_text(GpuJobRow, "caption_request", "engine_label").label("cap_engine_label"),
            self._json_path(GpuJobRow, "caption_request", "effective_spec").label("cap_effective_spec"),
            self._json_text(GpuJobRow, "caption_request", "borrowed_native").label("cap_borrowed_native"),
            self._json_text(GpuJobRow, "caption_summary", "total_count").label("cap_total_count"),
            self._json_text(GpuJobRow, "caption_summary", "acked_seq").label("cap_acked_seq"),
        )

    @staticmethod
    def _job_summary_row(row_map: Mapping[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": row_map["id"],
            "project_id": row_map["project_id"],
            "account_id": row_map["account_id"] if row_map["account_id"] is not None else row_map["data_account_id"],
            "instance_id": row_map["instance_id"] if row_map["instance_id"] is not None else row_map["data_instance_id"],
            "state": row_map["state"],
            "created_at": utc_isoformat(row_map["created_at"]),
            "updated_at": utc_isoformat(row_map["updated_at"]),
        }
        for key in (
            "workflow_key",
            "workflow_version",
            "model_id",
            "job_kind",
            "provider",
            "stage",
            "stage_detail",
            "batch_id",
            "train_run_id",
            "fizgig_session_id",
            "started_at",
            "completed_at",
            "error_code",
            "error_message",
            "account_alias_snapshot",
            "instance_label",
            "instance_state",
            "instance_deleted_reason",
            "instance_pool",
            "allocation_channel",
            "gpu_reported",
            "retained_until",
        ):
            val = row_map[key]
            if val is not None:
                result[key] = val
        for num_key in ("progress", "stage_progress", "queue_order", "execution_seconds"):
            num = _decode_number(row_map[num_key])
            if num is not None:
                result[num_key] = num
        for bool_key in ("prep", "lora_train", "fizgig_native", "cancel_requested"):
            bval = _decode_bool_scalar(row_map[bool_key])
            if bval is not None:
                result[bool_key] = bval
        out_assets = _decode_json_container(row_map["output_asset_ids"])
        result["output_asset_ids"] = list(out_assets) if isinstance(out_assets, list) else []

        wf_key = str(row_map["workflow_key"] or "")
        snap_native = _decode_bool_scalar(row_map["snap_native_comfy"]) is True
        snap_smoke = _decode_bool_scalar(row_map["snap_system_smoke"]) is True
        result["system"] = bool(snap_native or snap_smoke or wf_key.startswith("system/"))
        result["workflow_smoke"] = bool(
            _decode_bool_scalar(row_map["workflow_smoke"]) is True
            or _decode_bool_scalar(row_map["snap_workflow_smoke"]) is True
        )

        # Requested compute spec (only variant/accelerator/shape)
        requested = (
            _decode_json_container(row_map["requested_spec"])
            or _decode_json_container(row_map["policy_requested_spec"])
            or _decode_json_container(row_map["snap_compute_spec"])
        )
        if isinstance(requested, dict):
            spec_inner = requested.get("key", requested)
            if isinstance(spec_inner, dict):
                spec_clean = {k: spec_inner[k] for k in ("variant", "accelerator", "shape") if k in spec_inner}
                if spec_clean:
                    result["runtime_spec_requested"] = spec_clean

        retry_raw = _decode_json_container(row_map["allocation_retry"])
        if isinstance(retry_raw, dict):
            result["allocation_retry"] = retry_raw

        if (
            row_map["job_kind"] in {"lora_train", "fizgig_native"}
            or _decode_bool_scalar(row_map["snap_lora_train"])
            or _decode_bool_scalar(row_map["snap_fizgig_native"])
        ):
            arch_list = _decode_json_container(row_map["snap_arch_list"])
            result["train_summary"] = {
                "train_run_id": row_map["train_run_id"] or row_map["snap_train_run_id"],
                "fizgig_session_id": row_map["fizgig_session_id"] or row_map["snap_fizgig_session_id"],
                "run_name": row_map["snap_run_name"],
                "arch": row_map["snap_arch"],
                "arch_list": arch_list if isinstance(arch_list, list) else None,
                "dataset_id": row_map["snap_dataset_id"],
                "resume_from_epoch": _decode_number(row_map["snap_resume_from_epoch"]),
            }

        if any(
            row_map[k] is not None
            for k in (
                "rev_model_key",
                "rev_model_label",
                "rev_output_style",
                "rev_target_mode",
            )
        ):
            rev_summary: dict[str, Any] = {}
            for src, dst in (
                ("rev_model_key", "model_key"),
                ("rev_model_label", "model_label"),
                ("rev_tag_model_label", "tag_model_label"),
                ("rev_output_style", "output_style"),
                ("rev_target_mode", "target_mode"),
            ):
                if row_map[src] is not None:
                    rev_summary[dst] = row_map[src]
            eff_spec = _decode_json_container(row_map["rev_effective_spec"])
            if isinstance(eff_spec, dict):
                rev_summary["effective_spec"] = {
                    k: eff_spec[k] for k in ("variant", "accelerator", "shape") if k in eff_spec
                }
            elif isinstance(row_map["rev_effective_spec"], str):
                rev_summary["effective_spec"] = row_map["rev_effective_spec"]
            for src, dst in (
                ("rev_borrowed_native", "borrowed_native"),
                ("rev_hf_space_custom", "hf_space_custom"),
            ):
                bval = _decode_bool_scalar(row_map[src])
                if bval is not None:
                    rev_summary[dst] = bval
            has_thumb = _decode_bool_scalar(row_map["rev_has_thumbnail"])
            if has_thumb is not None:
                rev_summary["source_summary"] = {"has_thumbnail": has_thumb}
            result["reverse_request"] = rev_summary

        if any(row_map[k] is not None for k in ("cap_dataset_name", "cap_engine", "cap_engine_label")):
            cap_req: dict[str, Any] = {}
            for src, dst in (
                ("cap_dataset_name", "dataset_name"),
                ("cap_engine", "engine"),
                ("cap_engine_label", "engine_label"),
            ):
                if row_map[src] is not None:
                    cap_req[dst] = row_map[src]
            eff_spec = _decode_json_container(row_map["cap_effective_spec"])
            if isinstance(eff_spec, dict):
                cap_req["effective_spec"] = {
                    k: eff_spec[k] for k in ("variant", "accelerator", "shape") if k in eff_spec
                }
            elif isinstance(row_map["cap_effective_spec"], str):
                cap_req["effective_spec"] = row_map["cap_effective_spec"]
            borrowed = _decode_bool_scalar(row_map["cap_borrowed_native"])
            if borrowed is not None:
                cap_req["borrowed_native"] = borrowed
            result["caption_request"] = cap_req

        cap_total = _decode_number(row_map["cap_total_count"])
        cap_acked = _decode_number(row_map["cap_acked_seq"])
        if cap_total is not None or cap_acked is not None:
            result["caption_summary"] = {
                **({"total_count": int(cap_total)} if cap_total is not None else {}),
                **({"acked_seq": int(cap_acked)} if cap_acked is not None else {}),
            }

        return result

    def _instance_summary_columns(self):
        return (
            GpuInstanceRow.id.label("id"),
            GpuInstanceRow.project_id.label("project_id"),
            GpuInstanceRow.account_id.label("account_id"),
            GpuInstanceRow.current_job_id.label("current_job_id"),
            GpuInstanceRow.state.label("state"),
            GpuInstanceRow.version.label("version"),
            GpuInstanceRow.created_at.label("created_at"),
            GpuInstanceRow.updated_at.label("updated_at"),
            self._json_text(GpuInstanceRow, "account_id").label("data_account_id"),
            self._json_text(GpuInstanceRow, "current_job_id").label("data_current_job_id"),
            self._json_text(GpuInstanceRow, "account_alias_snapshot").label("account_alias_snapshot"),
            self._json_text(GpuInstanceRow, "provider").label("provider"),
            self._json_text(GpuInstanceRow, "instance_pool").label("instance_pool"),
            self._json_text(GpuInstanceRow, "native_comfy").label("native_comfy"),
            self._json_text(GpuInstanceRow, "instance_label").label("instance_label"),
            self._json_path(GpuInstanceRow, "runtime_spec_requested").label("runtime_spec_requested"),
            self._json_path(GpuInstanceRow, "runtime_spec_reported").label("runtime_spec_reported"),
            self._json_text(GpuInstanceRow, "gpu_reported").label("gpu_reported"),
            self._json_text(GpuInstanceRow, "lease_id").label("lease_id"),
            self._json_text(GpuInstanceRow, "hard_deadline_at").label("hard_deadline_at"),
            self._json_text(GpuInstanceRow, "idle_deadline_at").label("idle_deadline_at"),
            self._json_text(GpuInstanceRow, "retention_mode").label("retention_mode"),
            self._json_text(GpuInstanceRow, "retain_idle_minutes").label("retain_idle_minutes"),
            self._json_text(GpuInstanceRow, "manual_stop_requested").label("manual_stop_requested"),
            self._json_text(GpuInstanceRow, "last_seen_at").label("last_seen_at"),
            self._json_text(GpuInstanceRow, "runtime_deleted").label("runtime_deleted"),
            self._json_text(GpuInstanceRow, "allocation_requested_at").label("allocation_requested_at"),
            self._json_text(GpuInstanceRow, "deletion_confirmed_at").label("deletion_confirmed_at"),
            self._json_text(GpuInstanceRow, "remote_delete_source").label("remote_delete_source"),
            self._json_text(GpuInstanceRow, "vm_allocated_at").label("vm_allocated_at"),
            self._json_text(GpuInstanceRow, "domain_generation").label("domain_generation"),
            self._json_path(GpuInstanceRow, "transfer_state").label("transfer_state"),
            self._json_text(GpuInstanceRow, "native_bootstrap_failed").label("native_bootstrap_failed"),
            self._json_text(GpuInstanceRow, "native_bootstrap_error").label("native_bootstrap_error"),
            self._json_text(GpuInstanceRow, "quarantine_reason").label("quarantine_reason"),
            self._json_text(GpuInstanceRow, "model_transfer").label("model_transfer"),
            self._json_text(GpuInstanceRow, "current_model_task_id").label("current_model_task_id"),
            self._json_text(GpuInstanceRow, "current_model_filename").label("current_model_filename"),
            self._json_text(GpuInstanceRow, "recovery_group_id").label("recovery_group_id"),
            self._json_text(GpuInstanceRow, "recovery_generation").label("recovery_generation"),
            self._json_text(GpuInstanceRow, "recovery_plan_id").label("recovery_plan_id"),
            self._json_text(GpuInstanceRow, "recovery_source").label("recovery_source"),
            self._json_text(GpuInstanceRow, "parent_instance_id").label("parent_instance_id"),
            self._json_text(GpuInstanceRow, "replaced_by_instance_id").label("replaced_by_instance_id"),
            self._json_text(GpuInstanceRow, "auth_lost_at").label("auth_lost_at"),
            self._json_text(GpuInstanceRow, "remote_delete_unconfirmed").label("remote_delete_unconfirmed"),
            self._json_text(GpuInstanceRow, "auth_loss_acknowledged_at").label("auth_loss_acknowledged_at"),
            self._json_text(GpuInstanceRow, "active_mode").label("active_mode"),
            self._json_text(GpuInstanceRow, "training_active").label("training_active"),
            self._json_path(GpuInstanceRow, "actual_spec").label("actual_spec"),
            self._json_text(GpuInstanceRow, "soft_deadline_epoch").label("soft_deadline_epoch"),
            self._json_text(GpuInstanceRow, "fizgig_session_id").label("fizgig_session_id"),
            self._json_text(GpuInstanceRow, "train_run_id").label("train_run_id"),
            self._json_text(GpuInstanceRow, "venv_isolated").label("venv_isolated"),
            self._json_text(GpuInstanceRow, "history_cleared_at").label("history_cleared_at"),
        )

    @staticmethod
    def _instance_summary_row(row_map: Mapping[str, Any], owner_id: str) -> dict[str, Any]:
        from .instances import instance_pool_of

        result: dict[str, Any] = {
            "id": row_map["id"],
            "owner_id": owner_id,
            "project_id": row_map["project_id"],
            "account_id": row_map["account_id"] if row_map["account_id"] is not None else row_map["data_account_id"],
            "current_job_id": (
                row_map["current_job_id"]
                if row_map["current_job_id"] is not None
                else row_map["data_current_job_id"]
            ),
            "state": row_map["state"],
            "version": row_map["version"],
            "created_at": utc_isoformat(row_map["created_at"]),
            "updated_at": utc_isoformat(row_map["updated_at"]),
        }
        for key in (
            "account_alias_snapshot",
            "provider",
            "instance_pool",
            "instance_label",
            "gpu_reported",
            "lease_id",
            "retention_mode",
            "remote_delete_source",
            "native_bootstrap_error",
            "quarantine_reason",
            "current_model_task_id",
            "current_model_filename",
            "recovery_group_id",
            "recovery_plan_id",
            "recovery_source",
            "parent_instance_id",
            "replaced_by_instance_id",
            "active_mode",
            "fizgig_session_id",
            "train_run_id",
        ):
            val = row_map[key]
            if val is not None:
                result[key] = val
        for num_key in (
            "hard_deadline_at",
            "idle_deadline_at",
            "retain_idle_minutes",
            "last_seen_at",
            "allocation_requested_at",
            "deletion_confirmed_at",
            "vm_allocated_at",
            "domain_generation",
            "recovery_generation",
            "auth_lost_at",
            "auth_loss_acknowledged_at",
            "soft_deadline_epoch",
            "history_cleared_at",
        ):
            num = _decode_number(row_map[num_key])
            if num is not None:
                result[num_key] = num
        for bool_key in (
            "manual_stop_requested",
            "runtime_deleted",
            "native_bootstrap_failed",
            "model_transfer",
            "remote_delete_unconfirmed",
            "training_active",
            "venv_isolated",
        ):
            bval = _decode_bool_scalar(row_map[bool_key])
            if bval is not None:
                result[bool_key] = bval
        for obj_key in ("runtime_spec_requested", "runtime_spec_reported", "transfer_state", "actual_spec"):
            obj = _decode_json_container(row_map[obj_key])
            if isinstance(obj, dict):
                result[obj_key] = obj

        native_comfy_flag = _decode_bool_scalar(row_map["native_comfy"])
        pool_probe = dict(result)
        if native_comfy_flag is True:
            pool_probe["native_comfy"] = True
        result["instance_pool"] = instance_pool_of(pool_probe)
        result["venv_isolated"] = bool(result.get("venv_isolated") is True)
        result.setdefault("domain_generation", int(result.get("domain_generation") or 0))
        result["native_bootstrap_failed"] = bool(result.get("native_bootstrap_failed"))
        return result

    def _refresh_live_native_idle_in_session(self, session, owner_id: str, item: dict[str, Any]) -> dict[str, Any]:
        if (
            item.get("instance_pool") != "native"
            or item.get("native_bootstrap_failed")
            or item.get("runtime_deleted")
            or item.get("state") in {"deleted", "releasing", "cleanup_pending", "quarantined"}
        ):
            return item
        lease_id = item.get("lease_id")
        if not lease_id:
            return item
        lease_row = session.scalar(
            select(GpuLeaseRow).where(GpuLeaseRow.id == lease_id, GpuLeaseRow.owner_id == owner_id)
        )
        if lease_row is None:
            return item
        from . import native

        lease_dict = self._row(lease_row)
        if lease_dict.get("native_idle_minutes") is None and item.get("retain_idle_minutes") is None:
            for job_field in ("native_bootstrap_job_id", "owner_job_id"):
                job_id = lease_dict.get(job_field)
                if not job_id:
                    continue
                policy_idle = session.scalar(
                    select(self._json_text(GpuJobRow, "execution_policy", "retain_idle_minutes")).where(
                        GpuJobRow.id == job_id, GpuJobRow.owner_id == owner_id
                    )
                )
                parsed_idle = _decode_number(policy_idle)
                if parsed_idle is not None:
                    lease_dict["native_idle_minutes"] = parsed_idle
                    break
        live_idle = native.effective_idle_deadline(lease_dict, instance=item)
        if live_idle is not None:
            item["idle_deadline_at"] = live_idle
        return item

    # ---- Overview & cursor-paginated history queries -------------------------------
    def get_overview_summary(self, owner_id: str, *, recent_limit: int = MAX_OVERVIEW_RECENT_LIMIT) -> dict[str, Any]:
        capped = max(1, min(int(recent_limit), MAX_OVERVIEW_RECENT_LIMIT))
        with self.store.db_lock(), self.store.Session() as session:
            # Split NULL-state and non-NULL-state so SQLite uses the covering
            # (owner_id, state, created_at) index to skip terminal rows without
            # loading their large JSON data blobs.
            terminal_tuple = tuple(UI_TERMINAL_JOB_STATES)
            active_id_subq = (
                select(GpuJobRow.id)
                .where(GpuJobRow.owner_id == owner_id, GpuJobRow.state.is_(None))
                .union_all(
                    select(GpuJobRow.id).where(
                        GpuJobRow.owner_id == owner_id,
                        GpuJobRow.state.is_not(None),
                        GpuJobRow.state.notin_(terminal_tuple),
                        func.lower(GpuJobRow.state).notin_(terminal_tuple),
                    )
                )
            )
            active_job_ids = [row_id for row_id in session.scalars(active_id_subq).all()]
            active_jobs_total = len(active_job_ids)
            if active_job_ids:
                active_jobs_count = int(
                    session.scalar(
                        select(func.count(GpuJobRow.id)).where(
                            GpuJobRow.owner_id == owner_id,
                            GpuJobRow.id.in_(active_job_ids),
                            self._non_system_job_predicate(),
                        )
                    )
                    or 0
                )
            else:
                active_jobs_count = 0

            inst_agg = session.execute(
                select(
                    func.count(GpuInstanceRow.id).label("active_instances"),
                    func.coalesce(
                        func.sum(case((self._instance_native_ready_predicate(), 1), else_=0)),
                        0,
                    ).label("native_ready_count"),
                ).where(
                    GpuInstanceRow.owner_id == owner_id,
                    GpuInstanceRow.state != "deleted",
                    self._instance_active_predicate(),
                )
            ).mappings().one()
            active_instances_count = int(inst_agg["active_instances"] or 0)
            native_ready = int(inst_agg["native_ready_count"] or 0) > 0

            job_rows = session.execute(
                select(*self._job_summary_columns())
                .where(
                    GpuJobRow.owner_id == owner_id,
                    self._job_visible_predicate(),
                )
                .order_by(GpuJobRow.updated_at.desc(), GpuJobRow.id.desc())
                .limit(capped)
            ).mappings().all()
            recent_jobs = [self._job_summary_row(row) for row in job_rows]

            inst_rows = session.execute(
                select(*self._instance_summary_columns())
                .where(
                    GpuInstanceRow.owner_id == owner_id,
                    self._instance_visible_predicate(),
                )
                .order_by(GpuInstanceRow.updated_at.desc(), GpuInstanceRow.id.desc())
                .limit(capped)
            ).mappings().all()
            recent_instances = [
                self._refresh_live_native_idle_in_session(session, owner_id, self._instance_summary_row(row, owner_id))
                for row in inst_rows
            ]

            timestamps = [
                dt
                for dt in (
                    *(row["updated_at"] for row in job_rows if row["updated_at"] is not None),
                    *(row["updated_at"] for row in inst_rows if row["updated_at"] is not None),
                )
            ]
            latest_updated_at = utc_isoformat(max(timestamps)) if timestamps else utc_isoformat(utcnow())

        return {
            "active_jobs_total": active_jobs_total,
            "active_jobs_count": active_jobs_count,
            "has_active_jobs": active_jobs_total > 0,
            "active_instances_count": active_instances_count,
            "has_active_instances": active_instances_count > 0,
            "native_ready": native_ready,
            "recent_jobs": recent_jobs,
            "recent_instances": recent_instances,
            "recent_limit": capped,
            "updated_at": latest_updated_at,
        }

    def list_history_jobs_page(
        self,
        owner_id: str,
        *,
        limit: int = DEFAULT_HISTORY_LIMIT,
        cursor: str | None = None,
        state: str | None = None,
        active_only: bool = False,
        system: str = "all",
        include_cleared: bool = False,
    ) -> dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > MAX_HISTORY_LIMIT:
            raise InvalidCursorError(f"limit 必须在 1 到 {MAX_HISTORY_LIMIT} 之间")
        system_mode = str(system or "all").strip().lower()
        if system_mode not in {"all", "exclude", "only"}:
            raise InvalidCursorError("无效的 system 筛选参数")
        state_mode, state_values = _normalize_state_filter(state)
        if active_only:
            state_mode = "active"
            state_values = ()

        filter_payload = {
            "kind": "jobs",
            "state_mode": state_mode,
            "states": list(state_values),
            "system": system_mode,
            "include_cleared": bool(include_cleared),
        }
        f_digest = cursor_filter_digest(filter_payload)
        cursor_bound = decode_cursor(cursor, f_digest) if cursor is not None and cursor != "" else None

        conditions = [GpuJobRow.owner_id == owner_id]
        if not include_cleared:
            conditions.append(self._job_visible_predicate())
        if state_mode == "active":
            conditions.append(self._job_active_predicate())
        elif state_mode == "terminal":
            conditions.append(
                and_(
                    GpuJobRow.state.is_not(None),
                    func.lower(GpuJobRow.state).in_(tuple(UI_TERMINAL_JOB_STATES)),
                )
            )
        elif state_mode == "exact":
            conditions.append(
                and_(
                    GpuJobRow.state.is_not(None),
                    func.lower(GpuJobRow.state).in_(state_values),
                )
            )
        if system_mode == "exclude":
            conditions.append(self._non_system_job_predicate())
        elif system_mode == "only":
            conditions.append(self._system_job_predicate())
        if cursor_bound is not None:
            cursor_dt, cursor_id = cursor_bound
            conditions.append(
                or_(
                    GpuJobRow.created_at < cursor_dt,
                    and_(GpuJobRow.created_at == cursor_dt, GpuJobRow.id < cursor_id),
                )
            )

        with self.store.db_lock(), self.store.Session() as session:
            rows = session.execute(
                select(*self._job_summary_columns())
                .where(*conditions)
                .order_by(GpuJobRow.created_at.desc(), GpuJobRow.id.desc())
                .limit(limit + 1)
            ).mappings().all()

        has_more = len(rows) > limit
        page_rows = rows[:limit]
        next_cursor = (
            encode_cursor(page_rows[-1]["created_at"], page_rows[-1]["id"], f_digest)
            if has_more and page_rows
            else None
        )
        return {
            "items": [self._job_summary_row(row) for row in page_rows],
            "next_cursor": next_cursor,
        }

    def list_history_instances_page(
        self,
        owner_id: str,
        *,
        limit: int = DEFAULT_HISTORY_LIMIT,
        cursor: str | None = None,
        state: str | None = None,
        active_only: bool = False,
        include_cleared: bool = False,
    ) -> dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > MAX_HISTORY_LIMIT:
            raise InvalidCursorError(f"limit 必须在 1 到 {MAX_HISTORY_LIMIT} 之间")
        state_mode, state_values = _normalize_state_filter(state)
        if active_only:
            state_mode = "active"
            state_values = ()

        filter_payload = {
            "kind": "instances",
            "state_mode": state_mode,
            "states": list(state_values),
            "include_cleared": bool(include_cleared),
        }
        f_digest = cursor_filter_digest(filter_payload)
        cursor_bound = decode_cursor(cursor, f_digest) if cursor is not None and cursor != "" else None

        conditions = [GpuInstanceRow.owner_id == owner_id]
        if not include_cleared:
            conditions.append(self._instance_visible_predicate())
        if state_mode == "active":
            conditions.append(self._instance_active_predicate())
        elif state_mode == "terminal":
            conditions.append(
                or_(
                    GpuInstanceRow.state.is_(None),
                    func.lower(GpuInstanceRow.state).notin_(tuple(OVERVIEW_ACTIVE_INSTANCE_STATES)),
                    self._json_is_true(GpuInstanceRow, "runtime_deleted", strict_bool=False),
                )
            )
        elif state_mode == "exact":
            conditions.append(
                and_(
                    GpuInstanceRow.state.is_not(None),
                    func.lower(GpuInstanceRow.state).in_(state_values),
                )
            )
        if cursor_bound is not None:
            cursor_dt, cursor_id = cursor_bound
            conditions.append(
                or_(
                    GpuInstanceRow.created_at < cursor_dt,
                    and_(GpuInstanceRow.created_at == cursor_dt, GpuInstanceRow.id < cursor_id),
                )
            )

        with self.store.db_lock(), self.store.Session() as session:
            rows = session.execute(
                select(*self._instance_summary_columns())
                .where(*conditions)
                .order_by(GpuInstanceRow.created_at.desc(), GpuInstanceRow.id.desc())
                .limit(limit + 1)
            ).mappings().all()
            has_more = len(rows) > limit
            page_rows = rows[:limit]
            items = [
                self._refresh_live_native_idle_in_session(session, owner_id, self._instance_summary_row(row, owner_id))
                for row in page_rows
            ]

        next_cursor = (
            encode_cursor(page_rows[-1]["created_at"], page_rows[-1]["id"], f_digest)
            if has_more and page_rows
            else None
        )
        return {
            "items": items,
            "next_cursor": next_cursor,
        }

    # ---- Targeted high-frequency read pushdowns (Batch 2c) -------------------------
    def get_latest_native_job(self, owner_id: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session() as session:
            stmt = (
                select(GpuJobRow)
                .where(
                    GpuJobRow.owner_id == owner_id,
                    self._json_is_true(GpuJobRow, "snapshot", "native_comfy", strict_bool=False),
                )
                .order_by(GpuJobRow.created_at.desc(), GpuJobRow.id.desc())
                .limit(1)
            )
            return self._row(session.scalar(stmt))

    def get_latest_native_restart_lease(self, owner_id: str) -> dict[str, Any] | None:
        restart_created = cast(self._json_text(GpuLeaseRow, "native_restart", "created_at"), Float)
        with self.store.db_lock(), self.store.Session() as session:
            stmt = (
                select(GpuLeaseRow)
                .where(
                    GpuLeaseRow.owner_id == owner_id,
                    self._json_is_not_null(GpuLeaseRow, "native_restart"),
                    self._json_is_not_null(GpuLeaseRow, "native_restart", "created_at"),
                )
                .order_by(restart_created.desc(), GpuLeaseRow.created_at.desc(), GpuLeaseRow.id.desc())
                .limit(1)
            )
            return self._row(session.scalar(stmt))

    def count_instances_by_account(
        self, owner_id: str, active_states: Collection[str]
    ) -> dict[str, tuple[int, int]]:
        active_tuple = tuple(active_states)
        active_case = (
            case((GpuInstanceRow.state.in_(active_tuple), 1), else_=0)
            if active_tuple
            else literal_column("0")
        )
        with self.store.db_lock(), self.store.Session() as session:
            has_null_account = (
                session.scalar(
                    select(GpuInstanceRow.id)
                    .where(
                        GpuInstanceRow.owner_id == owner_id,
                        GpuInstanceRow.account_id.is_(None),
                    )
                    .limit(1)
                )
                is not None
            )
            if not has_null_account:
                rows = session.execute(
                    select(
                        GpuInstanceRow.account_id.label("account_id"),
                        func.count(GpuInstanceRow.id).label("total_count"),
                        func.coalesce(func.sum(active_case), 0).label("active_count"),
                    )
                    .where(
                        GpuInstanceRow.owner_id == owner_id,
                        GpuInstanceRow.account_id.is_not(None),
                        GpuInstanceRow.account_id != "",
                    )
                    .group_by(GpuInstanceRow.account_id)
                ).all()
            else:
                acct_expr = func.coalesce(GpuInstanceRow.account_id, self._json_text(GpuInstanceRow, "account_id"))
                rows = session.execute(
                    select(
                        acct_expr.label("account_id"),
                        func.count(GpuInstanceRow.id).label("total_count"),
                        func.coalesce(func.sum(active_case), 0).label("active_count"),
                    )
                    .where(
                        GpuInstanceRow.owner_id == owner_id,
                        acct_expr.is_not(None),
                        acct_expr != "",
                    )
                    .group_by(acct_expr)
                ).all()
        return {str(acct): (int(total or 0), int(active or 0)) for acct, total, active in rows if acct}

    def list_native_restart_candidate_refs(
        self, phases: Collection[str], *, batch_size: int = 100
    ) -> list[dict[str, str | None]]:
        phase_tuple = tuple(phases)
        predicates = [self._json_is_true(GpuLeaseRow, "native_restart", "retry_blocked", strict_bool=False)]
        if phase_tuple:
            predicates.append(self._json_text(GpuLeaseRow, "native_restart", "phase").in_(phase_tuple))
        results: list[dict[str, str | None]] = []
        step = max(1, int(batch_size))
        offset = 0
        with self.store.db_lock(), self.store.Session() as session:
            while True:
                batch = session.execute(
                    select(GpuLeaseRow.id, GpuLeaseRow.owner_id)
                    .where(or_(*predicates))
                    .order_by(GpuLeaseRow.created_at.desc(), GpuLeaseRow.id.desc())
                    .limit(step)
                    .offset(offset)
                ).all()
                if not batch:
                    break
                results.extend({"id": str(rid), "owner_id": owner} for rid, owner in batch)
                if len(batch) < step:
                    break
                offset += step
        return results

    def list_ccu_reconciliation_leases(
        self,
        owner_id: str,
        *,
        active_states: Collection[str],
        account_ids: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        acct_expr = func.coalesce(GpuLeaseRow.account_id, self._json_text(GpuLeaseRow, "account_id"))
        inst_expr = func.coalesce(GpuLeaseRow.instance_id, self._json_text(GpuLeaseRow, "instance_id"))
        provider_expr = self._json_text(GpuLeaseRow, "provider")
        conditions = [
            GpuLeaseRow.owner_id == owner_id,
            or_(provider_expr.is_(None), provider_expr != "mock"),
        ]
        if account_ids is not None:
            acct_tuple = tuple(str(a) for a in account_ids if a)
            if not acct_tuple:
                return []
            conditions.append(acct_expr.in_(acct_tuple))
        active_tuple = tuple(active_states)
        has_any_identifier = or_(
            self._json_is_not_null(GpuLeaseRow, "tunnel_endpoint"),
            self._json_is_not_null(GpuLeaseRow, "tunnel_nbh"),
            self._json_is_not_null(GpuLeaseRow, "tunnel_assign_params", "nbh"),
            self._json_is_not_null(GpuLeaseRow, "handle", "runtime_name"),
            self._json_is_not_null(GpuLeaseRow, "handle", "runtime_id"),
            self._json_is_not_null(GpuLeaseRow, "runtime_id"),
        )
        if active_tuple:
            conditions.append(or_(GpuLeaseRow.state.in_(active_tuple), has_any_identifier))
        else:
            conditions.append(has_any_identifier)

        with self.store.db_lock(), self.store.Session() as session:
            rows = session.execute(
                select(
                    GpuLeaseRow.id.label("id"),
                    GpuLeaseRow.state.label("state"),
                    acct_expr.label("account_id"),
                    inst_expr.label("instance_id"),
                    provider_expr.label("provider"),
                    self._json_text(GpuLeaseRow, "owner_job_id").label("owner_job_id"),
                    self._json_text(GpuLeaseRow, "tunnel_endpoint").label("tunnel_endpoint"),
                    self._json_text(GpuLeaseRow, "tunnel_nbh").label("tunnel_nbh"),
                    self._json_text(GpuLeaseRow, "tunnel_assign_params", "nbh").label("assign_nbh"),
                    self._json_nonempty_object(GpuLeaseRow, "tunnel_assign_params").label("has_assign_params"),
                    self._json_text(GpuLeaseRow, "handle", "runtime_name").label("handle_runtime_name"),
                    self._json_text(GpuLeaseRow, "handle", "runtime_id").label("handle_runtime_id"),
                    self._json_text(GpuLeaseRow, "handle", "ready").label("handle_ready"),
                    self._json_nonempty_object(GpuLeaseRow, "handle").label("has_handle"),
                    self._json_text(GpuLeaseRow, "runtime_id").label("runtime_id"),
                    self._json_text(GpuLeaseRow, "allocation_reconciliation").label("allocation_reconciliation"),
                    self._json_text(GpuLeaseRow, "allocation_confirmed").label("allocation_confirmed"),
                    self._json_text(GpuLeaseRow, "operation_done").label("operation_done"),
                )
                .where(*conditions)
                .order_by(GpuLeaseRow.created_at.desc())
            ).mappings().all()

        projected: list[dict[str, Any]] = []
        for row in rows:
            item: dict[str, Any] = {
                "id": row["id"],
                "state": row["state"],
                "account_id": row["account_id"],
                "instance_id": row["instance_id"],
                "provider": row["provider"],
                "owner_job_id": row["owner_job_id"],
                "tunnel_endpoint": row["tunnel_endpoint"],
                "tunnel_nbh": row["tunnel_nbh"],
                "runtime_id": row["runtime_id"],
                "allocation_reconciliation": row["allocation_reconciliation"],
                "allocation_confirmed": _decode_bool_scalar(row["allocation_confirmed"]),
                "operation_done": _decode_bool_scalar(row["operation_done"]),
            }
            if row["assign_nbh"] or _decode_bool_scalar(row["has_assign_params"]):
                item["tunnel_assign_params"] = {"nbh": row["assign_nbh"]} if row["assign_nbh"] else {"_present": True}
            if _decode_bool_scalar(row["has_handle"]):
                handle_proj: dict[str, Any] = {"_present": True}
                if row["handle_runtime_name"] is not None:
                    handle_proj["runtime_name"] = row["handle_runtime_name"]
                if row["handle_runtime_id"] is not None:
                    handle_proj["runtime_id"] = row["handle_runtime_id"]
                h_ready = _decode_bool_scalar(row["handle_ready"])
                if h_ready is not None:
                    handle_proj["ready"] = h_ready
                item["handle"] = handle_proj
            projected.append(item)
        return projected

    def list_ccu_active_jobs(
        self,
        owner_id: str,
        *,
        terminal_states: Collection[str],
        account_ids: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        acct_expr = func.coalesce(GpuJobRow.account_id, self._json_text(GpuJobRow, "account_id"))
        inst_expr = func.coalesce(GpuJobRow.instance_id, self._json_text(GpuJobRow, "instance_id"))
        provider_expr = self._json_text(GpuJobRow, "provider")
        term_tuple = tuple(terminal_states)
        acct_tuple: tuple[str, ...] | None = None
        if account_ids is not None:
            acct_tuple = tuple(str(a) for a in account_ids if a)
            if not acct_tuple:
                return []

        with self.store.db_lock(), self.store.Session() as session:
            if term_tuple:
                candidate_ids = list(
                    session.scalars(
                        select(GpuJobRow.id)
                        .where(GpuJobRow.owner_id == owner_id, GpuJobRow.state.is_(None))
                        .union_all(
                            select(GpuJobRow.id).where(
                                GpuJobRow.owner_id == owner_id,
                                GpuJobRow.state.is_not(None),
                                GpuJobRow.state.notin_(term_tuple),
                            )
                        )
                    ).all()
                )
                if not candidate_ids:
                    return []
                conditions = [
                    GpuJobRow.owner_id == owner_id,
                    GpuJobRow.id.in_(candidate_ids),
                    or_(provider_expr.is_(None), provider_expr != "mock"),
                ]
            else:
                conditions = [
                    GpuJobRow.owner_id == owner_id,
                    or_(provider_expr.is_(None), provider_expr != "mock"),
                ]
            if acct_tuple is not None:
                conditions.append(acct_expr.in_(acct_tuple))

            rows = session.execute(
                select(
                    GpuJobRow.id.label("id"),
                    GpuJobRow.state.label("state"),
                    acct_expr.label("account_id"),
                    inst_expr.label("instance_id"),
                    provider_expr.label("provider"),
                    self._json_text(GpuJobRow, "lease_id").label("lease_id"),
                )
                .where(*conditions)
                .order_by(GpuJobRow.created_at.desc())
            ).mappings().all()

        return [
            {
                "id": row["id"],
                "state": row["state"],
                "account_id": row["account_id"],
                "instance_id": row["instance_id"],
                "provider": row["provider"],
                "lease_id": row["lease_id"],
            }
            for row in rows
        ]

    def list_sync_session_candidates(
        self, owner_id: str, open_instance_ids: Collection[str]
    ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        """Targeted load for ccu.sync_sessions: active or open-segment Colab instances and their leases."""
        open_tuple = tuple(str(i) for i in open_instance_ids if i)
        inst_provider = self._json_text(GpuInstanceRow, "provider")
        inst_scope = (
            or_(GpuInstanceRow.state.is_(None), GpuInstanceRow.state != "deleted", GpuInstanceRow.id.in_(open_tuple))
            if open_tuple
            else or_(GpuInstanceRow.state.is_(None), GpuInstanceRow.state != "deleted")
        )
        with self.store.db_lock(), self.store.Session() as session:
            inst_rows = session.scalars(
                select(GpuInstanceRow)
                .where(
                    GpuInstanceRow.owner_id == owner_id,
                    inst_provider == "colab",
                    inst_scope,
                )
                .order_by(GpuInstanceRow.created_at.desc())
            ).all()
            instances = {row.id: self._row(row) for row in inst_rows}
            if not instances:
                return {}, []
            lease_ids = tuple(
                {str(item["lease_id"]) for item in instances.values() if isinstance(item.get("lease_id"), str) and item["lease_id"]}
            )
            if not lease_ids:
                return instances, []
            lease_rows = session.scalars(
                select(GpuLeaseRow)
                .where(
                    GpuLeaseRow.owner_id == owner_id,
                    GpuLeaseRow.id.in_(lease_ids),
                )
                .order_by(GpuLeaseRow.created_at.desc())
            ).all()
            return instances, [self._row(row) for row in lease_rows]
