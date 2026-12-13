"""Idempotent, batched local repair for pre-account GPU databases.

The repair is deliberately transport-free.  It separates:
1. Ongoing identity consistency checks (typed/JSON drift & cross-owner
   validation) executed via SQL-filtered, keyset-batched scans so clean modern
   databases decode zero rows in Python on startup; and
2. One-time historical backfill (pre-0003 legacy accounts/instances/bindings
   and pre-pool ``instance_pool`` backfill), executed in bounded keyset batches
   and recorded in ``settings`` inside the same transaction only after all
   one-time steps succeed so interrupted migrations safely retry.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator, Sequence
from typing import Any

from sqlalchemy import bindparam, inspect, text
from sqlalchemy.exc import OperationalError

from .instances import POOL_TRAINING, VALID_POOLS, VALID_TRAINING_MODES

_LEGACY_NAMESPACE = uuid.NAMESPACE_URL
_LEGACY_ACCOUNT_PREFIX = "colab-gpu-studio:v0.2.0:legacy-account:"
_LEGACY_INSTANCE_PREFIX = "colab-gpu-studio:v0.2.0:legacy-instance:"
_GOOGLE_PURPOSES = {"colab", "drive"}
_IDENTITY_FIELDS = {
    "gpu_credentials": ("account_id",),
    "gpu_jobs": ("account_id", "instance_id"),
    "gpu_executions": ("account_id", "instance_id"),
    "gpu_leases": ("account_id", "instance_id"),
    "gpu_instances": ("account_id", "current_job_id"),
}
_VALID_POOL_SET = VALID_POOLS | {"legacy_creation"}
_UNSET = object()

LEGACY_BACKFILL_SETTING_KEY = "gpu-legacy-identity-backfill-v1"
LEGACY_BACKFILL_VERSION = 2
DEFAULT_MIGRATION_BATCH_SIZE = 250


class _SchemaCache:
    """Inspect table/column metadata at most once per migration call."""

    def __init__(self, bind) -> None:
        self._bind = bind
        self._inspector = inspect(bind)
        self.tables: set[str] = set(self._inspector.get_table_names())
        self._columns: dict[str, set[str]] = {}

    def columns(self, table: str) -> set[str]:
        if table not in self.tables:
            return set()
        cols = self._columns.get(table)
        if cols is None:
            cols = {column["name"] for column in self._inspector.get_columns(table)}
            self._columns[table] = cols
        return cols


def legacy_account_id(owner_id: str) -> str:
    return str(uuid.uuid5(_LEGACY_NAMESPACE, _LEGACY_ACCOUNT_PREFIX + owner_id))


def legacy_instance_id(owner_id: str, lease_id: str) -> str:
    return str(uuid.uuid5(_LEGACY_NAMESPACE, f"{_LEGACY_INSTANCE_PREFIX}{owner_id}:{lease_id}"))


def _json(value: Any) -> dict:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _dialect_name(bind) -> str:
    dialect = getattr(bind, "dialect", None)
    return getattr(dialect, "name", "") or ""


def _json_text_expr(bind, field: str, alias: str = "") -> str:
    col = f"{alias}.data" if alias else "data"
    if _dialect_name(bind) == "postgresql":
        return f"({col}->>'{field}')"
    return f"CAST(json_extract({col}, '$.{field}') AS TEXT)"


def _iter_rows_batched(
    bind,
    schema: _SchemaCache,
    table: str,
    wanted_columns: Sequence[str],
    *,
    where_sql: str = "",
    params: dict[str, Any] | None = None,
    batch_size: int = DEFAULT_MIGRATION_BATCH_SIZE,
) -> Iterator[list[dict[str, Any]]]:
    """Yield keyset-paginated row batches ordered by primary key ``id``."""
    available = schema.columns(table)
    if not available or "id" not in available:
        return
    selected = [col for col in wanted_columns if col in available]
    if "id" not in selected:
        selected.insert(0, "id")
    select_list = ", ".join(selected)
    base_params = dict(params or {})
    step = max(1, int(batch_size))
    last_id: str | None = None
    while True:
        clauses: list[str] = []
        query_params = dict(base_params)
        query_params["__limit"] = step
        if last_id is not None:
            clauses.append("id > :__last_id")
            query_params["__last_id"] = last_id
        if where_sql:
            clauses.append(f"({where_sql})")
        where_clause = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT {select_list} FROM {table}{where_clause} ORDER BY id ASC LIMIT :__limit"
        rows = [dict(row) for row in bind.execute(text(sql), query_params).mappings().all()]
        if not rows:
            break
        yield rows
        if len(rows) < step:
            break
        last_id = str(rows[-1]["id"])


def _identity_from_row(row: dict, field: str) -> str | None:
    typed = row.get(field, _UNSET)
    if typed not in (_UNSET, None, ""):
        return str(typed)
    value = _json(row.get("data")).get(field)
    return str(value) if value not in (None, "") else None


def _owner_account(bind, schema: _SchemaCache, account_id: str | None, owner_id: str | None) -> str | None:
    if not account_id or not owner_id or "gpu_accounts" not in schema.tables:
        return None
    row = bind.execute(
        text("SELECT id, owner_id FROM gpu_accounts WHERE id=:id"), {"id": account_id}
    ).mappings().first()
    if row is None:
        return None
    if row["owner_id"] != owner_id:
        raise ValueError("legacy account owner mismatch")
    return str(row["id"])


def _owner_instance(bind, schema: _SchemaCache, instance_id: str | None, owner_id: str | None) -> str | None:
    if not instance_id or not owner_id or "gpu_instances" not in schema.tables:
        return None
    row = bind.execute(
        text("SELECT id, owner_id FROM gpu_instances WHERE id=:id"), {"id": instance_id}
    ).mappings().first()
    if row is None:
        return None
    if row["owner_id"] != owner_id:
        raise ValueError("legacy instance owner mismatch")
    return str(row["id"])


def _owner_job(bind, schema: _SchemaCache, job_id: str | None, owner_id: str | None) -> str | None:
    if not job_id or not owner_id or "gpu_jobs" not in schema.tables:
        return None
    row = bind.execute(
        text("SELECT id, owner_id FROM gpu_jobs WHERE id=:id"), {"id": job_id}
    ).mappings().first()
    if row is None:
        return None
    if row["owner_id"] != owner_id:
        raise ValueError("legacy job owner mismatch")
    return str(row["id"])


def _validate_identity_owner(bind, schema: _SchemaCache, field: str, value: object, owner_id: str | None) -> None:
    if value in (None, "") or owner_id in (None, ""):
        return
    validators = {
        "account_id": _owner_account,
        "instance_id": _owner_instance,
        "current_job_id": _owner_job,
    }
    validators[field](bind, schema, str(value), owner_id)


def _same_owner_job(bind, schema: _SchemaCache, owner_id: str, job_id: str | None) -> bool:
    if not job_id or "gpu_jobs" not in schema.tables:
        return False
    return (
        bind.execute(
            text("SELECT id FROM gpu_jobs WHERE id=:id AND owner_id=:owner"),
            {"id": job_id, "owner": owner_id},
        ).first()
        is not None
    )


def _instance_for_job(bind, owner_id: str, job_id: str) -> str | None:
    row = bind.execute(
        text(
            "SELECT id, owner_id FROM gpu_instances "
            "WHERE owner_id=:owner AND current_job_id=:job LIMIT 1"
        ),
        {"owner": owner_id, "job": job_id},
    ).mappings().first()
    if row is None:
        return None
    if row["owner_id"] != owner_id:
        raise ValueError("legacy instance owner mismatch")
    return str(row["id"])


def _sync_row(bind, schema: _SchemaCache, table: str, row: dict, **values: object) -> dict:
    """Synchronize only changed identity fields; never rewrite modern rows."""
    columns = schema.columns(table)
    original_payload = _json(row.get("data"))
    payload = dict(original_payload)
    updates: dict[str, object] = {}
    for field, value in values.items():
        if field not in columns or value is _UNSET:
            continue
        _validate_identity_owner(bind, schema, field, value, row.get("owner_id"))
        if value is None:
            if row.get(field, _UNSET) not in (_UNSET, None):
                updates[field] = None
            if field in payload:
                payload.pop(field)
        else:
            text_value = str(value)
            if row.get(field, _UNSET) != text_value:
                updates[field] = text_value
            if payload.get(field) != text_value:
                payload[field] = text_value
    if "data" in columns and payload != original_payload:
        updates["data"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if not updates:
        return row
    assignments = ", ".join(f"{field}=:{field}" for field in updates)
    bind.execute(
        text(f"UPDATE {table} SET {assignments} WHERE id=:__id"),
        {**updates, "__id": row["id"]},
    )
    row.update(updates)
    row["data"] = updates.get("data", row.get("data"))
    return row


def _legacy_lease(row: dict) -> bool:
    """Recognize the old lease shape, not a freshly-created modern lease."""
    payload = _json(row.get("data"))
    return bool(
        (payload.get("owner_job_id") or payload.get("current_job_id"))
        and not payload.get("request_id")
        and payload.get("created_epoch") is None
    )


def _check_cross_owner_typed_columns(bind, schema: _SchemaCache) -> None:
    """Fast SQL join checks catching cross-owner typed references without decoding JSON."""
    ref_specs = (
        ("account_id", "gpu_accounts", "legacy account owner mismatch"),
        ("instance_id", "gpu_instances", "legacy instance owner mismatch"),
        ("current_job_id", "gpu_jobs", "legacy job owner mismatch"),
    )
    for table, fields in _IDENTITY_FIELDS.items():
        cols = schema.columns(table)
        if not cols or "owner_id" not in cols:
            continue
        for field, target_table, error_msg in ref_specs:
            if field not in fields or field not in cols or target_table not in schema.tables:
                continue
            bad = bind.execute(
                text(
                    f"SELECT t.id FROM {table} t "
                    f"JOIN {target_table} ref ON ref.id = t.{field} "
                    f"WHERE t.owner_id IS NOT NULL AND t.owner_id != '' "
                    f"AND t.{field} IS NOT NULL AND t.{field} != '' "
                    f"AND ref.owner_id != t.owner_id "
                    f"LIMIT 1"
                )
            ).first()
            if bad is not None:
                raise ValueError(error_msg)


def _repair_typed_json_drift_for_table(
    bind,
    schema: _SchemaCache,
    table: str,
    *,
    batch_size: int = DEFAULT_MIGRATION_BATCH_SIZE,
) -> int:
    """Repair typed/JSON drift for one table using SQL pre-filtering and keyset batching."""
    cols = schema.columns(table)
    if not cols or "data" not in cols:
        return 0
    present_fields = [f for f in _IDENTITY_FIELDS[table] if f in cols]
    if not present_fields:
        return 0

    wanted = ("id", "owner_id", "data", *present_fields)
    drift_clauses = [
        f"COALESCE({field}, '') != COALESCE({_json_text_expr(bind, field)}, '')"
        for field in present_fields
    ]
    where_sql = " OR ".join(drift_clauses)

    def _process_batches(filter_sql: str) -> int:
        repaired = 0
        for batch in _iter_rows_batched(bind, schema, table, wanted, where_sql=filter_sql, batch_size=batch_size):
            for row in batch:
                values: dict[str, object] = {}
                payload = _json(row.get("data"))
                owner_id = row.get("owner_id")
                for field in present_fields:
                    typed = row.get(field)
                    json_value = payload.get(field)
                    _validate_identity_owner(bind, schema, field, typed, owner_id)
                    _validate_identity_owner(bind, schema, field, json_value, owner_id)
                    if typed not in (None, ""):
                        if str(json_value) != str(typed):
                            values[field] = typed
                    elif json_value not in (None, ""):
                        # A NULL current_job_id is an explicit unbind.  For the other
                        # identity columns the old JSON value is the only binding.
                        values[field] = None if field == "current_job_id" else json_value
                if values:
                    _sync_row(bind, schema, table, row, **values)
                    repaired += 1
        return repaired

    try:
        return _process_batches(where_sql)
    except OperationalError:
        # Fallback if a legacy row contains malformed non-JSON text in SQLite.
        return _process_batches("")


def verify_and_repair_identity_consistency(
    bind,
    *,
    batch_size: int = DEFAULT_MIGRATION_BATCH_SIZE,
    schema: _SchemaCache | None = None,
) -> int:
    """Ongoing startup identity consistency check (cross-owner & typed/JSON drift)."""
    sc = schema or _SchemaCache(bind)
    if "gpu_accounts" not in sc.tables:
        return 0
    _check_cross_owner_typed_columns(bind, sc)
    repaired = 0
    for table in ("gpu_credentials", "gpu_jobs", "gpu_executions", "gpu_leases", "gpu_instances"):
        repaired += _repair_typed_json_drift_for_table(bind, sc, table, batch_size=batch_size)
    return repaired


def _backfill_version(bind, schema: _SchemaCache) -> int:
    if "settings" not in schema.tables:
        return 0
    row = bind.execute(
        text("SELECT data FROM settings WHERE id=:id"),
        {"id": LEGACY_BACKFILL_SETTING_KEY},
    ).mappings().first()
    version = _json(row["data"]).get("version") if row else None
    return version if type(version) is int else 0


def _record_one_time_backfill_completed(bind, schema: _SchemaCache) -> None:
    if "settings" not in schema.tables:
        return
    payload = json.dumps(
        {"version": LEGACY_BACKFILL_VERSION, "completed_at": round(time.time(), 3)},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    bind.execute(
        text(
            "INSERT INTO settings "
            "(id, owner_id, project_id, state, version, data, created_at, updated_at) "
            "VALUES (:id, NULL, NULL, 'completed', 0, :data, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP) "
            "ON CONFLICT (id) DO UPDATE SET data=:data, state='completed', updated_at=CURRENT_TIMESTAMP"
        ),
        {"id": LEGACY_BACKFILL_SETTING_KEY, "data": payload},
    )


def _legacy_owner_needs_default(
    bind,
    schema: _SchemaCache,
    *,
    batch_size: int = DEFAULT_MIGRATION_BATCH_SIZE,
) -> dict[str, bool]:
    needs: dict[str, bool] = defaultdict(bool)
    cred_cols = schema.columns("gpu_credentials")
    cred_where = (
        "owner_id IS NOT NULL AND owner_id != '' AND (account_id IS NULL OR account_id = '')"
        if "account_id" in cred_cols
        else "owner_id IS NOT NULL AND owner_id != ''"
    )
    for batch in _iter_rows_batched(
        bind, schema, "gpu_credentials", ("id", "owner_id", "data", "account_id"),
        where_sql=cred_where, batch_size=batch_size,
    ):
        for row in batch:
            payload = _json(row.get("data"))
            if (
                row.get("owner_id") not in (None, "")
                and payload.get("provider", "google") == "google"
                and payload.get("purpose") in _GOOGLE_PURPOSES
                and _identity_from_row(row, "account_id") is None
            ):
                needs[row["owner_id"]] = True

    lease_cols = schema.columns("gpu_leases")
    if "account_id" in lease_cols and "instance_id" in lease_cols:
        lease_where = (
            "owner_id IS NOT NULL AND owner_id != '' "
            "AND (account_id IS NULL OR account_id = '') "
            "AND (instance_id IS NULL OR instance_id = '')"
        )
    else:
        lease_where = "owner_id IS NOT NULL AND owner_id != ''"
    for batch in _iter_rows_batched(
        bind, schema, "gpu_leases", ("id", "owner_id", "data", "account_id", "instance_id"),
        where_sql=lease_where, batch_size=batch_size,
    ):
        for row in batch:
            if (
                row.get("owner_id") not in (None, "")
                and _legacy_lease(row)
                and _identity_from_row(row, "account_id") is None
                and _identity_from_row(row, "instance_id") is None
            ):
                needs[row["owner_id"]] = True
    return needs


def _default_accounts(bind, schema: _SchemaCache, legacy_rows: dict[str, bool]) -> dict[str, str]:
    if "gpu_accounts" not in schema.tables:
        return {}
    accounts: dict[str, str] = {}
    for owner_id, needed in sorted(legacy_rows.items()):
        if not needed or owner_id in (None, ""):
            continue
        account_id = legacy_account_id(owner_id)
        payload = json.dumps(
            {
                "account_id": account_id,
                "alias": "Google账号",
                "enabled": True,
                "allow_allocation": False,
                "projects": [],
                "workflows": [],
                "budget": {},
                "strategy": "manual",
                "legacy_default": True,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        # Valid on both SQLite and PostgreSQL without aborting an outer PG transaction.
        bind.execute(
            text(
                "INSERT INTO gpu_accounts "
                "(id, owner_id, project_id, state, version, data, created_at, updated_at) "
                "VALUES (:id, :owner_id, NULL, 'connected', 0, :data, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP) "
                "ON CONFLICT (id) DO NOTHING"
            ),
            {"id": account_id, "owner_id": owner_id, "data": payload},
        )
        actual = bind.execute(
            text("SELECT id, owner_id FROM gpu_accounts WHERE id=:id"), {"id": account_id}
        ).mappings().one()
        if actual["owner_id"] != owner_id:
            raise ValueError("legacy default account owner mismatch")
        accounts[owner_id] = account_id
    return accounts


def _lookup_lease_binding(
    bind,
    schema: _SchemaCache,
    owner: str,
    lease_id: str,
    lease_to_instance: dict[tuple[str, str], str],
    lease_account: dict[tuple[str, str], str | None],
) -> tuple[str | None, str | None]:
    key = (owner, lease_id)
    if key in lease_to_instance or key in lease_account:
        return lease_to_instance.get(key), lease_account.get(key)
    if "gpu_leases" not in schema.tables:
        return None, None
    cols = schema.columns("gpu_leases")
    select_cols = [c for c in ("id", "owner_id", "account_id", "instance_id", "data") if c in cols]
    row = bind.execute(
        text(f"SELECT {', '.join(select_cols)} FROM gpu_leases WHERE id=:id"),
        {"id": lease_id},
    ).mappings().first()
    if row is None or row.get("owner_id") != owner:
        return None, None
    row_dict = dict(row)
    inst_id = _identity_from_row(row_dict, "instance_id")
    acct_id = _identity_from_row(row_dict, "account_id")
    if inst_id:
        lease_to_instance[key] = inst_id
    if acct_id:
        lease_account[key] = acct_id
    return inst_id, acct_id


def _is_native_job(job: dict | None) -> bool:
    if not job:
        return False
    jp = _json(job.get("data"))
    snap = jp.get("snapshot") if isinstance(jp.get("snapshot"), dict) else {}
    return bool(
        jp.get("native_comfy") is True
        or snap.get("native_comfy") is True
        or jp.get("model_id") == "native-comfy"
        or jp.get("workflow_key") == "system/native-comfy"
    )


def _is_native_lease(lease: dict | None) -> bool:
    if not lease:
        return False
    return _json(lease.get("data")).get("native_comfy") is True


def _is_ephemeral_job(job: dict | None) -> bool:
    if not job:
        return False
    jp = _json(job.get("data"))
    snap = jp.get("snapshot") if isinstance(jp.get("snapshot"), dict) else {}
    return bool(
        jp.get("system_smoke")
        or jp.get("workflow_smoke")
        or jp.get("prep")
        or snap.get("system_smoke")
        or snap.get("workflow_smoke")
        or snap.get("prep")
        or jp.get("model_id") == "system-cuda-smoke"
        or jp.get("workflow_key") == "system/cuda-smoke"
    )


def _fetch_by_ids(bind, table: str, columns: Sequence[str], ids: Sequence[str], *, chunk_size: int = 200) -> list[dict]:
    unique_ids = list(dict.fromkeys(str(i) for i in ids if isinstance(i, str) and i))
    if not unique_ids:
        return []
    select_list = ", ".join(columns)
    stmt = text(f"SELECT {select_list} FROM {table} WHERE id IN :ids").bindparams(bindparam("ids", expanding=True))
    out: list[dict] = []
    for start in range(0, len(unique_ids), chunk_size):
        chunk = unique_ids[start : start + chunk_size]
        out.extend(dict(r) for r in bind.execute(stmt, {"ids": chunk}).mappings().all())
    return out


def _fetch_by_instance_ids(
    bind,
    table: str,
    columns: Sequence[str],
    instance_ids: Sequence[str],
    *,
    chunk_size: int = 200,
) -> list[dict]:
    unique_ids = list(dict.fromkeys(str(i) for i in instance_ids if isinstance(i, str) and i))
    if not unique_ids:
        return []
    select_list = ", ".join(columns)
    stmt = text(f"SELECT {select_list} FROM {table} WHERE instance_id IN :ids").bindparams(
        bindparam("ids", expanding=True)
    )
    out: list[dict] = []
    for start in range(0, len(unique_ids), chunk_size):
        chunk = unique_ids[start : start + chunk_size]
        out.extend(dict(r) for r in bind.execute(stmt, {"ids": chunk}).mappings().all())
    return out


def _backfill_instance_pool(
    bind,
    *,
    schema: _SchemaCache | None = None,
    batch_size: int = DEFAULT_MIGRATION_BATCH_SIZE,
    training_only: bool = False,
) -> None:
    """Backfill instance_pool on legacy gpu_instances rows in keyset batches."""
    sc = schema or _SchemaCache(bind)
    if "gpu_instances" not in sc.tables:
        return
    columns = sc.columns("gpu_instances")
    if "data" not in columns:
        return

    pool_expr = _json_text_expr(bind, "instance_pool")
    state_expr = _json_text_expr(bind, "state")
    valid_sql = ", ".join(f"'{p}'" for p in sorted(_VALID_POOL_SET))
    # Older releases classified training instances as native. Only training
    # allocations persist both active_mode and training_active, even when idle.
    training_sql = (
        f"{pool_expr} IN ('native', 'cpu_transfer') "
        f"AND {_json_text_expr(bind, 'active_mode')} IS NOT NULL "
        f"AND {_json_text_expr(bind, 'training_active')} IS NOT NULL"
    )
    where_sql = training_sql if training_only else (
        f"state = 'transferring' "
        f"OR {state_expr} = 'transferring' "
        f"OR {pool_expr} IS NULL "
        f"OR {pool_expr} NOT IN ({valid_sql}) OR ({training_sql})"
    )
    wanted = ("id", "state", "data", "current_job_id")
    job_cols = sc.columns("gpu_jobs")
    lease_cols = sc.columns("gpu_leases")

    def _process_batches(filter_sql: str) -> None:
        for batch in _iter_rows_batched(
            bind, sc, "gpu_instances", wanted, where_sql=filter_sql, batch_size=batch_size
        ):
            need_pool_rows: list[tuple[dict, dict, bool]] = []
            for row in batch:
                payload = _json(row.get("data"))
                repair_training = (
                    payload.get("instance_pool") in ("native", "cpu_transfer")
                    and payload.get("native_comfy") is not True
                    and isinstance(payload.get("training_active"), bool)
                    and (payload.get("active_mode") in VALID_TRAINING_MODES or payload.get("active_mode") == "lora_train")
                )
                if repair_training:
                    payload["instance_pool"] = POOL_TRAINING
                elif training_only:
                    continue
                state_needs_fix = row.get("state") == "transferring" or payload.get("state") == "transferring"
                if state_needs_fix:
                    payload["state"] = "unknown"
                if payload.get("instance_pool") in _VALID_POOL_SET:
                    if state_needs_fix or repair_training:
                        bind.execute(
                            text("UPDATE gpu_instances SET state=:state, data=:data WHERE id=:id"),
                            {"data": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                             "state": "unknown" if state_needs_fix else row.get("state"), "id": row["id"]},
                        )
                    continue
                need_pool_rows.append((row, payload, state_needs_fix))

            if not need_pool_rows:
                continue

            batch_inst_ids = [row["id"] for row, _payload, _fix in need_pool_rows]
            extra_job_ids: list[str] = []
            extra_lease_ids: list[str] = []
            for row, payload, _fix in need_pool_rows:
                current_job_id = _identity_from_row(row, "current_job_id")
                if current_job_id:
                    extra_job_ids.append(current_job_id)
                legacy_owner_job_id = payload.get("legacy_owner_job_id")
                if isinstance(legacy_owner_job_id, str) and legacy_owner_job_id:
                    extra_job_ids.append(legacy_owner_job_id)
                alloc_key = payload.get("allocation_key")
                if isinstance(alloc_key, str) and ":" in alloc_key:
                    first_job_id = alloc_key.split(":", 1)[0]
                    if first_job_id:
                        extra_job_ids.append(first_job_id)
                for lkey in ("lease_id", "legacy_lease_id"):
                    lid = payload.get(lkey)
                    if isinstance(lid, str) and lid:
                        extra_lease_ids.append(lid)

            jobs_by_id: dict[str, dict] = {}
            jobs_by_instance: dict[str, list[dict]] = defaultdict(list)
            if "gpu_jobs" in sc.tables and "data" in job_cols:
                sel_job = [c for c in ("id", "instance_id", "data") if c in job_cols]
                fetched_jobs: list[dict] = []
                if "instance_id" in job_cols:
                    fetched_jobs.extend(_fetch_by_instance_ids(bind, "gpu_jobs", sel_job, batch_inst_ids))
                fetched_jobs.extend(_fetch_by_ids(bind, "gpu_jobs", sel_job, extra_job_ids))
                for job in fetched_jobs:
                    if job["id"] in jobs_by_id:
                        continue
                    jobs_by_id[job["id"]] = job
                    inst_id = _identity_from_row(job, "instance_id")
                    if inst_id:
                        jobs_by_instance[inst_id].append(job)

            leases_by_id: dict[str, dict] = {}
            leases_by_instance: dict[str, list[dict]] = defaultdict(list)
            if "gpu_leases" in sc.tables and "data" in lease_cols:
                sel_lease = [c for c in ("id", "instance_id", "data") if c in lease_cols]
                fetched_leases: list[dict] = []
                if "instance_id" in lease_cols:
                    fetched_leases.extend(_fetch_by_instance_ids(bind, "gpu_leases", sel_lease, batch_inst_ids))
                fetched_leases.extend(_fetch_by_ids(bind, "gpu_leases", sel_lease, extra_lease_ids))
                for lease in fetched_leases:
                    if lease["id"] in leases_by_id:
                        continue
                    leases_by_id[lease["id"]] = lease
                    inst_id = _identity_from_row(lease, "instance_id")
                    if inst_id:
                        leases_by_instance[inst_id].append(lease)

            for row, payload, state_needs_fix in need_pool_rows:
                related = list(jobs_by_instance.get(row["id"], []))
                current_job_id = _identity_from_row(row, "current_job_id")
                if current_job_id and current_job_id in jobs_by_id:
                    related.append(jobs_by_id[current_job_id])
                legacy_owner_job_id = payload.get("legacy_owner_job_id")
                if isinstance(legacy_owner_job_id, str) and legacy_owner_job_id in jobs_by_id:
                    related.append(jobs_by_id[legacy_owner_job_id])
                alloc_key = payload.get("allocation_key")
                if isinstance(alloc_key, str) and ":" in alloc_key:
                    first_job_id = alloc_key.split(":", 1)[0]
                    if first_job_id in jobs_by_id:
                        related.append(jobs_by_id[first_job_id])
                related_leases = list(leases_by_instance.get(row["id"], []))
                for lkey in ("lease_id", "legacy_lease_id"):
                    lid = payload.get(lkey)
                    if isinstance(lid, str) and lid in leases_by_id:
                        related_leases.append(leases_by_id[lid])
                if (
                    payload.get("native_comfy") is True
                    or any(_is_native_lease(ls) for ls in related_leases)
                    or any(_is_native_job(j) for j in related)
                ):
                    pool = "native"
                else:
                    req_spec = payload.get("runtime_spec_requested")
                    req_key = req_spec.get("key", req_spec) if isinstance(req_spec, dict) else {}
                    is_cpu = isinstance(req_key, dict) and req_key.get("variant") in {"CPU", "VARIANT_CPU"}
                    if is_cpu or any(_is_ephemeral_job(j) for j in related):
                        pool = "cpu_transfer"
                    else:
                        pool = "native"
                payload["instance_pool"] = pool
                serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                if state_needs_fix:
                    bind.execute(
                        text("UPDATE gpu_instances SET state='unknown', data=:data WHERE id=:id"),
                        {"data": serialized, "id": row["id"]},
                    )
                else:
                    bind.execute(
                        text("UPDATE gpu_instances SET data=:data WHERE id=:id"),
                        {"data": serialized, "id": row["id"]},
                    )

    try:
        _process_batches(where_sql)
    except OperationalError:
        _process_batches("")


def _run_one_time_legacy_backfill(
    bind,
    schema: _SchemaCache,
    *,
    batch_size: int = DEFAULT_MIGRATION_BATCH_SIZE,
) -> None:
    """One-time batched backfill of legacy accounts, bindings, and instance_pool."""
    accounts = _default_accounts(bind, schema, _legacy_owner_needs_default(bind, schema, batch_size=batch_size))

    # 1. Legacy credentials missing account_id
    cred_cols = schema.columns("gpu_credentials")
    cred_where = (
        "owner_id IS NOT NULL AND owner_id != '' AND (account_id IS NULL OR account_id = '')"
        if "account_id" in cred_cols
        else "owner_id IS NOT NULL AND owner_id != ''"
    )
    for batch in _iter_rows_batched(
        bind, schema, "gpu_credentials", ("id", "owner_id", "data", "account_id"),
        where_sql=cred_where, batch_size=batch_size,
    ):
        for row in batch:
            payload = _json(row.get("data"))
            if payload.get("provider", "google") != "google" or payload.get("purpose") not in _GOOGLE_PURPOSES:
                continue
            owner = row.get("owner_id")
            raw_account = _identity_from_row(row, "account_id")
            account_id = _owner_account(bind, schema, raw_account, owner) or accounts.get(owner)
            if account_id:
                _sync_row(bind, schema, "gpu_credentials", row, account_id=account_id)

    lease_to_instance: dict[tuple[str, str], str] = {}
    lease_account: dict[tuple[str, str], str | None] = {}
    job_to_instance: dict[tuple[str, str], str] = {}

    # 2. Legacy leases missing bindings or linked to instances missing account_id
    lease_cols = schema.columns("gpu_leases")
    if "account_id" in lease_cols and "instance_id" in lease_cols:
        lease_where = (
            "owner_id IS NOT NULL AND owner_id != '' AND ("
            "account_id IS NULL OR account_id = '' "
            "OR instance_id IS NULL OR instance_id = '' "
            "OR EXISTS (SELECT 1 FROM gpu_instances i "
            "WHERE i.id = gpu_leases.instance_id AND (i.account_id IS NULL OR i.account_id = ''))"
            ")"
        )
    else:
        lease_where = "owner_id IS NOT NULL AND owner_id != ''"
    for batch in _iter_rows_batched(
        bind, schema, "gpu_leases", ("id", "owner_id", "state", "data", "account_id", "instance_id"),
        where_sql=lease_where, batch_size=batch_size,
    ):
        for row in batch:
            owner = row.get("owner_id")
            lease_id = row["id"]
            if owner in (None, ""):
                continue
            payload = _json(row.get("data"))
            legacy = _legacy_lease(row)
            raw_account = _identity_from_row(row, "account_id")
            raw_instance = _identity_from_row(row, "instance_id")
            account_id = _owner_account(bind, schema, raw_account, owner) if raw_account else accounts.get(owner)
            legacy_job_id = payload.get("owner_job_id") or payload.get("current_job_id")

            # A new lease is intentionally left alone until InstanceService binds it.
            if not legacy and raw_account is None and raw_instance is None:
                continue
            if account_id is None and not legacy:
                continue

            instance_id = _owner_instance(bind, schema, raw_instance, owner) if raw_instance else None
            if instance_id is None and legacy:
                if legacy_job_id and _same_owner_job(bind, schema, owner, legacy_job_id):
                    instance_id = job_to_instance.get((owner, legacy_job_id)) or _instance_for_job(
                        bind, owner, legacy_job_id
                    )
                if instance_id is None:
                    instance_id = legacy_instance_id(owner, lease_id)

            existing = None
            if instance_id:
                existing = bind.execute(
                    text(
                        "SELECT id, owner_id, state, data, account_id, current_job_id "
                        "FROM gpu_instances WHERE id=:id"
                    ),
                    {"id": instance_id},
                ).mappings().first()
                if existing is not None and existing["owner_id"] != owner:
                    raise ValueError("legacy instance owner mismatch")

            current_job_id = None
            if existing is not None:
                # The typed NULL is authoritative for an already-upgraded instance:
                # an explicit unbind must never be reconstructed from stale lease JSON.
                current_job_id = existing["current_job_id"]
                existing_account = _identity_from_row(dict(existing), "account_id")
                if existing_account:
                    account_id = _owner_account(bind, schema, existing_account, owner) or account_id
                instance_values: dict[str, object] = {}
                if account_id:
                    instance_values["account_id"] = account_id
                if current_job_id is not None:
                    instance_values["current_job_id"] = current_job_id
                if instance_values:
                    _sync_row(bind, schema, "gpu_instances", dict(existing), **instance_values)
            elif instance_id is not None and legacy:
                if legacy_job_id and _same_owner_job(bind, schema, owner, legacy_job_id):
                    current_job_id = None if row.get("state") == "deleted" else legacy_job_id
                if current_job_id:
                    occupied = _instance_for_job(bind, owner, current_job_id)
                    if occupied and occupied != instance_id:
                        instance_id = occupied
                        existing = bind.execute(
                            text(
                                "SELECT id, owner_id, state, data, account_id, current_job_id "
                                "FROM gpu_instances WHERE id=:id"
                            ),
                            {"id": instance_id},
                        ).mappings().one()
                    else:
                        existing = None
                if existing is None:
                    safe_data = {
                        "legacy_lease_id": lease_id,
                        "legacy_owner_job_id": legacy_job_id,
                    }
                    if account_id:
                        safe_data["account_id"] = account_id
                    if current_job_id:
                        safe_data["current_job_id"] = current_job_id
                    bind.execute(
                        text(
                            "INSERT INTO gpu_instances "
                            "(id, owner_id, project_id, state, version, data, created_at, updated_at, account_id, current_job_id) "
                            "VALUES (:id, :owner_id, NULL, :state, 0, :data, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, :account_id, :current_job_id)"
                        ),
                        {
                            "id": instance_id,
                            "owner_id": owner,
                            "state": "deleted" if row.get("state") == "deleted" else "unknown",
                            "data": json.dumps(safe_data, ensure_ascii=False, separators=(",", ":")),
                            "account_id": account_id,
                            "current_job_id": current_job_id,
                        },
                    )

            if account_id and instance_id:
                _sync_row(bind, schema, "gpu_leases", row, account_id=account_id, instance_id=instance_id)
                lease_to_instance[(owner, lease_id)] = instance_id
                lease_account[(owner, lease_id)] = account_id
                if legacy_job_id and _same_owner_job(bind, schema, owner, legacy_job_id):
                    job_to_instance.setdefault((owner, legacy_job_id), instance_id)

    # 3. Legacy jobs missing account_id or instance_id
    job_cols = schema.columns("gpu_jobs")
    job_where = (
        "owner_id IS NOT NULL AND owner_id != '' AND ("
        "account_id IS NULL OR account_id = '' OR instance_id IS NULL OR instance_id = ''"
        ")"
        if ("account_id" in job_cols and "instance_id" in job_cols)
        else "owner_id IS NOT NULL AND owner_id != ''"
    )
    for batch in _iter_rows_batched(
        bind, schema, "gpu_jobs", ("id", "owner_id", "data", "account_id", "instance_id"),
        where_sql=job_where, batch_size=batch_size,
    ):
        for row in batch:
            owner = row.get("owner_id")
            if owner in (None, ""):
                continue
            payload = _json(row.get("data"))
            lease_id = payload.get("lease_id") if isinstance(payload.get("lease_id"), str) else None
            raw_instance = _identity_from_row(row, "instance_id")
            instance_id = _owner_instance(bind, schema, raw_instance, owner) if raw_instance else None
            lease_inst = None
            lease_acct = None
            if lease_id and (instance_id is None or _identity_from_row(row, "account_id") is None):
                lease_inst, lease_acct = _lookup_lease_binding(
                    bind, schema, owner, lease_id, lease_to_instance, lease_account
                )
            if instance_id is None and lease_inst:
                instance_id = _owner_instance(bind, schema, lease_inst, owner)
            if instance_id is None and not (
                payload.get("attempt_id")
                or payload.get("attempt_retry_keys")
                or payload.get("recovery_plan_id")
            ):
                instance_id = job_to_instance.get((owner, row["id"]))
            raw_account = _identity_from_row(row, "account_id")
            account_id = _owner_account(bind, schema, raw_account, owner) if raw_account else None
            if account_id is None and lease_acct:
                account_id = _owner_account(bind, schema, lease_acct, owner)
            if account_id is None:
                account_id = accounts.get(owner)
            values = {}
            if account_id:
                values["account_id"] = account_id
            if instance_id:
                values["instance_id"] = instance_id
            if values:
                _sync_row(bind, schema, "gpu_jobs", row, **values)

    # 4. Legacy executions missing account_id or instance_id
    exec_cols = schema.columns("gpu_executions")
    exec_where = (
        "owner_id IS NOT NULL AND owner_id != '' AND ("
        "account_id IS NULL OR account_id = '' OR instance_id IS NULL OR instance_id = ''"
        ")"
        if ("account_id" in exec_cols and "instance_id" in exec_cols)
        else "owner_id IS NOT NULL AND owner_id != ''"
    )
    for batch in _iter_rows_batched(
        bind, schema, "gpu_executions", ("id", "owner_id", "data", "account_id", "instance_id"),
        where_sql=exec_where, batch_size=batch_size,
    ):
        for row in batch:
            owner = row.get("owner_id")
            if owner in (None, ""):
                continue
            payload = _json(row.get("data"))
            lease_id = payload.get("lease_id") if isinstance(payload.get("lease_id"), str) else None
            raw_instance = _identity_from_row(row, "instance_id")
            instance_id = _owner_instance(bind, schema, raw_instance, owner) if raw_instance else None
            lease_inst = None
            lease_acct = None
            if lease_id and (instance_id is None or _identity_from_row(row, "account_id") is None):
                lease_inst, lease_acct = _lookup_lease_binding(
                    bind, schema, owner, lease_id, lease_to_instance, lease_account
                )
            if instance_id is None and lease_inst:
                instance_id = _owner_instance(bind, schema, lease_inst, owner)
            if instance_id is None and payload.get("job_id"):
                instance_id = job_to_instance.get((owner, payload["job_id"]))
            raw_account = _identity_from_row(row, "account_id")
            account_id = _owner_account(bind, schema, raw_account, owner) if raw_account else None
            if account_id is None and lease_acct:
                account_id = _owner_account(bind, schema, lease_acct, owner)
            if account_id is None:
                account_id = accounts.get(owner)
            values = {}
            if account_id:
                values["account_id"] = account_id
            if instance_id:
                values["instance_id"] = instance_id
            if values:
                _sync_row(bind, schema, "gpu_executions", row, **values)

    # 5. One-time instance_pool backfill (and legacy v1 transferring state cleanup)
    _backfill_instance_pool(bind, schema=schema, batch_size=batch_size)


def repair_legacy_identity(
    bind,
    *,
    batch_size: int = DEFAULT_MIGRATION_BATCH_SIZE,
    force_one_time: bool = False,
) -> None:
    """Run ongoing identity consistency checks and (once) batched historical backfill."""
    schema = _SchemaCache(bind)
    if "gpu_accounts" not in schema.tables:
        return

    # Always run ongoing identity consistency validation & typed/JSON drift repair
    # BEFORE any historical pass can overwrite JSON with a typed column.
    verify_and_repair_identity_consistency(bind, batch_size=batch_size, schema=schema)

    # One-time historical backfill is guarded by a versioned marker in settings
    # written inside the same transaction only after every step completes.
    version = 0 if force_one_time else _backfill_version(bind, schema)
    if version >= LEGACY_BACKFILL_VERSION:
        return
    if version == 1:
        _backfill_instance_pool(bind, schema=schema, batch_size=batch_size, training_only=True)
    else:
        _run_one_time_legacy_backfill(bind, schema, batch_size=batch_size)
    _record_one_time_backfill_completed(bind, schema)


def upgrade_legacy_identity(bind, *, batch_size: int = DEFAULT_MIGRATION_BATCH_SIZE) -> None:
    repair_legacy_identity(bind, batch_size=batch_size)
