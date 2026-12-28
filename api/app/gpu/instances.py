"""Persistent instance allocation and lifecycle domain service.

The service is deliberately repository-facing rather than provider-facing.  It
makes the short, durable admission decision for the account and instance,
then leaves provider I/O to the scheduler.  Every state change increments the
row version and uses a conditional SQL UPDATE, so a process restart or a
second scheduler cannot silently steal an instance.
"""

from __future__ import annotations

import copy
import math
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Mapping

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from app.config import settings
from app.db import utc_isoformat
from app.errors import APIError

from .hashing import digest

POOL_NATIVE = "native"
POOL_REVERSE = "reverse"
POOL_CPU_TRANSFER = "cpu_transfer"
POOL_TRAINING = "training"
VALID_POOLS = frozenset({POOL_NATIVE, POOL_REVERSE, POOL_CPU_TRANSFER, POOL_TRAINING})
VALID_TRAINING_MODES = frozenset({"idle", "headless", "native_webui"})
_ACTIVE_TRAINING_JOB_STATES = frozenset({
    "queued",
    "validating",
    "waiting_for_capacity",
    "allocating",
    "preparing",
    "loading",
    "running",
    "uploading",
    "cleaning_up",
    "cleanup_pending",
})
_TRAINING_NO_RETAIN_STOP_REASONS = frozenset({
    "cu_budget_reached",
    "cu_budget_exceeded",
    "soft_daily_limit",
    "hard_balance_floor",
    "grace_timeout",
    "grace_window_timeout",
    "hard_deadline_reached",
    "force_abort",
    "runtime_missing",
})
_TRAINING_VOLUNTARY_EARLY_STOP_REASONS = frozenset({
    "user_save_and_stop",
    "stopped_early",
})
_COLAB_PHYSICAL_MAX_SECONDS = 24.0 * 3600.0


def _is_fizgig_native_job(job: Mapping | None) -> bool:
    if not isinstance(job, Mapping):
        return False
    snapshot = job.get("snapshot") if isinstance(job.get("snapshot"), Mapping) else {}
    return bool(
        job.get("job_kind") == "fizgig_native"
        or job.get("workflow_key") == "tool/fizgig-native"
        or snapshot.get("fizgig_native") is True
    )


def job_pool(job: Mapping | None) -> str:
    if not isinstance(job, Mapping):
        return POOL_NATIVE
    explicit = job.get("instance_pool")
    if explicit in VALID_POOLS:
        return str(explicit)
    snapshot = job.get("snapshot") if isinstance(job.get("snapshot"), Mapping) else {}
    if (
        snapshot.get("native_comfy") is True
        or job.get("native_comfy") is True
        or job.get("model_id") == "native-comfy"
        or job.get("workflow_key") == "system/native-comfy"
    ):
        return POOL_NATIVE
    if (
        snapshot.get("model_transfer") is True
        or job.get("job_kind") == "model_transfer"
        or job.get("model_id") == "system-model-transfer"
        or job.get("migration_relay") is True
    ):
        return POOL_CPU_TRANSFER
    if (
        job.get("job_kind") in {"lora_train", "fizgig_native"}
        or job.get("workflow_key") in {"tool/lora-train", "tool/fizgig-native"}
        or snapshot.get("lora_train") is True
        or snapshot.get("fizgig_native") is True
    ):
        return POOL_TRAINING
    if job.get("job_kind") in {"image_reverse", "dataset_caption"}:
        return POOL_REVERSE
    return POOL_NATIVE


def instance_pool_of(instance: Mapping | None) -> str:
    if not isinstance(instance, Mapping):
        return POOL_NATIVE
    if instance.get("native_comfy") is True:
        return POOL_NATIVE
    explicit = instance.get("instance_pool")
    if explicit == "ephemeral":
        return POOL_CPU_TRANSFER
    if explicit in VALID_POOLS:
        return str(explicit)
    req = instance.get("runtime_spec_requested")
    key = req.get("key", req) if isinstance(req, Mapping) else None
    if isinstance(key, Mapping) and key.get("variant") in {"CPU", "VARIANT_CPU"}:
        return POOL_CPU_TRANSFER
    return POOL_NATIVE


UNCONFIRMED_ALLOCATION_ERROR_CODES = frozenset({
    "gpu_allocation_aborted",
    "gpu_allocation_failed",
    "gpu_capacity_unavailable",
    "gpu_create_failed",
    "gpu_provider_unavailable",
    "gpu_spec_invalid",
    "colab_auth_failed",
    "colab_network_error",
    "colab_assign_timeout",
    "colab_upstream_unavailable",
    "colab_rate_limited",
    "colab_quota_exceeded",
    "colab_request_rejected",
    "colab_invalid_response",
})


def lease_allocation_unconfirmed(
    lease_state: str | None, lease_data: Mapping | None, job: Mapping | None = None,
    *, instance_state: str | None = None,
) -> bool:
    """Return True when a lease never reached a confirmed, reusable remote allocation."""
    data = lease_data if isinstance(lease_data, Mapping) else {}
    state = str(lease_state or data.get("state") or "").lower()
    if state in {"creating", "cleanup_pending", "releasing", "deleting", "quarantined", "deleted"}:
        return True
    has_tunnel = bool(data.get("tunnel_endpoint") and data.get("proxy_url"))
    if data.get("tunnel_nbh") and not has_tunnel:
        return True
    handle = data.get("handle")
    if (
        has_tunnel or data.get("allocation_confirmed") is True
        or (handle and (instance_state in {"ready", "busy", "retained_idle"} or state == "idle"))
    ):
        return False
    if data.get("operation_name") and not data.get("operation_done"):
        return True
    if data.get("last_create_error") and not data.get("operation_done"):
        return True
    if (
        isinstance(handle, Mapping)
        and handle.get("intent") == "gpu-studio"
        and not has_tunnel
        and not data.get("operation_name")
        and not data.get("operation_done")
    ):
        return True
    if isinstance(job, Mapping) and job.get("error_code") in UNCONFIRMED_ALLOCATION_ERROR_CODES:
        if not has_tunnel and not data.get("operation_done"):
            return True
    return False


def evaluate_lifetime_shortening(
    instance_data: Mapping,
    *,
    is_busy: bool,
    new_lifecycle: str,
    new_retain_minutes: float | int,
    now: float,
    lease_idle_deadline: float | None = None,
) -> tuple[bool, list[str]]:
    """Dual-criteria lifetime shortening check (Spec §5.2): policy config + actual expiry."""
    reasons: list[str] = []
    inst_mode = str(instance_data.get("retention_mode") or "save")
    raw_inst_retain = instance_data.get("retain_idle_minutes")
    inst_retain_min = float(raw_inst_retain) if raw_inst_retain is not None else None
    new_retain_val = float(new_retain_minutes) if new_retain_minutes is not None else 0.0

    # Standard A: policy configuration shortening
    if inst_mode in {"smart", "retain"} and new_lifecycle in {"save", "batch"}:
        reasons.append("当前实例处于保留策略，本次任务选择节省/批次模式，任务结束后将立即释放该实例")
    elif (
        inst_mode in {"smart", "retain"}
        and new_lifecycle in {"smart", "retain"}
        and inst_retain_min is not None
        and new_retain_val < inst_retain_min
    ):
        reasons.append(f"空闲保留时长将从 {int(round(inst_retain_min))} 分钟缩短为 {int(round(new_retain_val))} 分钟")

    # Standard B: actual expiry timestamp shortening
    if is_busy:
        current_expiry = (
            now + inst_retain_min * 60.0
            if inst_mode in {"smart", "retain"} and inst_retain_min is not None
            else None
        )
    else:
        candidates = [
            float(val)
            for val in (instance_data.get("idle_deadline_at"), lease_idle_deadline)
            if val is not None
        ]
        current_expiry = min(candidates) if candidates else None

    new_expiry = now if new_lifecycle in {"save", "batch"} else now + new_retain_val * 60.0
    if current_expiry is not None and current_expiry > now and new_expiry < current_expiry:
        remaining_min = max(1, int(math.ceil((current_expiry - now) / 60.0)))
        if new_lifecycle in {"save", "batch"}:
            msg = f"该实例当前还有约 {remaining_min} 分钟保留余量，本次任务结束后将提前释放"
        else:
            msg = f"本次任务预计到期时间早于该实例当前剩余保留时间（剩余约 {remaining_min} 分钟）"
        if msg not in reasons:
            reasons.append(msg)

    return bool(reasons), reasons


def _epoch_from_value(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(value, str) and value:
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    return None


def job_fifo_key(job: Mapping | None) -> tuple[float, int, str]:
    """Deterministic FIFO ordering key shared by Scheduler and InstanceService."""
    if not isinstance(job, Mapping):
        return (0.0, 0, "")
    ts = _epoch_from_value(job.get("created_epoch"))
    if ts is None:
        ts = _epoch_from_value(job.get("created_at"))
    if ts is None:
        ts = 0.0
    raw_order = job.get("queue_order")
    order = int(raw_order) if isinstance(raw_order, int) and not isinstance(raw_order, bool) else 0
    return (ts, order, str(job.get("id") or ""))


class InstanceServiceError(RuntimeError):
    """Base class for safe, domain-level allocation errors."""


class AllocationError(InstanceServiceError):
    """The requested account/instance cannot legally be allocated."""


class InstanceConflict(InstanceServiceError):
    """The resource changed state or is owned by another active operation."""


class CreationInstancePending(InstanceConflict):
    """An eligible Studio VM is still starting or finishing an earlier job."""

    def __init__(self, message: str = "", *, fifo_blocked: bool = False, blocker_job_id: str | None = None):
        super().__init__(message)
        self.fifo_blocked = fifo_blocked
        self.blocker_job_id = blocker_job_id


class InstanceService:
    """Persistent instance state machine used by both API and Scheduler.

    ``repo`` is the GPU ``Repository``.  The implementation only relies on
    its public store/session shape plus the model registry, which lets a
    migration register the v0.2 tables without changing this domain service.
    """

    _INSTANCE_STATES = {"requested", "allocating", "ready", "busy", "retained_idle", "transferring", "releasing", "deleted", "unknown", "cleanup_pending", "quarantined"}
    _IDLE_STATES = {"ready", "retained_idle"}
    _ACTIVE_CREATION_STATES = {"retained_idle", "ready", "allocating", "busy"}
    _RUNTIME_CHECK_INTERVAL = 45
    _RUNTIME_CHECK_MAX_BACKOFF = 300
    _SENSITIVE = {"token", "access_token", "refresh_token", "connectioninfo", "connection_info", "handle", "secret", "password", "authorization", "signed_url"}
    _PUBLIC = {
        "id", "owner_id", "project_id", "state", "version", "account_id", "account_alias_snapshot", "provider",
        "instance_pool", "instance_label", "runtime_spec_requested", "runtime_spec_reported", "gpu_reported", "gpu_diagnostics", "current_job_id",
        "lease_id", "hard_deadline_at", "idle_deadline_at", "retention_mode", "retain_idle_minutes", "manual_stop_requested",
        "creation_runtime", "created_at", "updated_at", "last_seen_at", "generation", "selection_reason", "runtime_deleted",
        "allocation_key", "budget_reserved", "retention_reserved", "allocation_requested_at", "deletion_confirmed_at",
        "remote_delete_source", "history_cleared_at",
        "recovery_group_id", "recovery_generation", "parent_instance_id", "replaced_by_instance_id", "recovery_plan_id", "recovery_source",
        "venv_isolated", "vm_allocated_at", "domain_generation", "transfer_state", "transfer_history",
        "native_bootstrap_failed", "native_bootstrap_error", "ephemeral_standby", "quarantine_reason",
        "model_transfer", "current_model_task_id", "current_model_filename",
        "migration_relay", "migration_job_id", "migration_lease_epoch",
        "auth_lost_at", "remote_delete_unconfirmed", "auth_loss_acknowledged_at",
        "active_mode", "training_active", "actual_spec", "soft_deadline_epoch",
        "fizgig_session_id", "train_run_id", "suspended_fizgig_session_id",
        "runtime_origin", "adopted_at", "adopted_endpoint_hint",
    }

    def __init__(self, repo, clock=time.time, config=None):
        self.repo = repo
        self.store = repo.store
        self.clock = clock
        self.config = config

    # ---- repository/model plumbing -------------------------------------------------
    def _model(self, kind):
        return self.repo._model(kind)

    @contextmanager
    def _tx(self):
        with self.store.db_lock(), self.store.Session.begin() as session:
            self.store.begin_immediate(session)
            yield session

    @contextmanager
    def _admission(self):
        with self.store.admission_lock(timeout=float(self._cfg("admission_timeout_seconds", 1.0))) as acquired:
            if not acquired:
                raise InstanceConflict("资源分配正在进行，请稍后重试")
            yield

    @staticmethod
    def _data(row) -> dict:
        return copy.deepcopy(getattr(row, "data", None) or {})

    def _dict(self, row) -> dict:
        data = self._data(row)
        result = {"id": row.id, "owner_id": row.owner_id, "project_id": row.project_id}
        result.update(data)
        result.update(
            state=row.state,
            version=row.version,
            created_at=utc_isoformat(row.created_at),
            updated_at=utc_isoformat(row.updated_at),
        )
        return result

    def _cfg(self, name, default=None):
        cfg = self.config
        if cfg is None:
            return default
        if isinstance(cfg, Mapping):
            return cfg.get(name, default)
        return getattr(cfg, name, default)

    def _utcnow(self):
        return datetime.now(timezone.utc)

    def _set(self, row, payload: dict, *, state: str | None = None, expected_version: int | None = None, session=None):
        """CAS a row and update its JSON/state/version in one SQL statement."""
        expected = row.version if expected_version is None else expected_version
        values = {"data": copy.deepcopy(payload), "version": expected + 1, "updated_at": self._utcnow()}
        if state is not None:
            values["state"] = state
        for field in ("account_id", "instance_id", "current_job_id", "adopted_endpoint_key"):
            if hasattr(type(row), field) and field in payload:
                values[field] = payload[field]
        stmt = update(type(row)).where(type(row).id == row.id, type(row).version == expected).values(**values)
        result = session.execute(stmt)
        if result.rowcount != 1:
            raise InstanceConflict("实例状态已被其他调度器更新")
        row.data = copy.deepcopy(payload)
        row.version = expected + 1
        row.updated_at = values["updated_at"]
        if state is not None:
            row.state = state
        return row

    def _find(self, session, kind, record_id, owner_id=None):
        model = self._model(kind)
        stmt = select(model).where(model.id == record_id)
        if owner_id is not None:
            stmt = stmt.where(model.owner_id == owner_id)
        return session.scalar(stmt)

    def _rows(self, session, kind, owner_id=None):
        model = self._model(kind)
        stmt = select(model)
        if owner_id is not None:
            stmt = stmt.where(model.owner_id == owner_id)
        return list(session.scalars(stmt).all())

    @staticmethod
    def _value(data, *names, default=None):
        for name in names:
            if name in data:
                return data[name]
        return default

    def _job_policy(self, job):
        return job.get("execution_policy") if isinstance(job.get("execution_policy"), Mapping) else {}

    def _provider(self, job):
        return str(job.get("provider") or self._job_policy(job).get("provider") or "mock")

    def _requested(self, job, name):
        policy = self._job_policy(job)
        return job.get(f"requested_{name}") or job.get(name) or policy.get(f"requested_{name}") or policy.get(name)

    def _attempt_key(self, job):
        job_id = job.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise AllocationError("job id is required for persistent allocation")
        attempt = job.get("attempt_id") or job.get("attempt_number") or job.get("attempt") or 1
        return f"{job_id}:{attempt}", str(uuid.uuid5(uuid.NAMESPACE_URL, f"colab-gpu-instance:{job_id}:{attempt}"))

    # ---- account, budget and selection --------------------------------------------
    def _account_id(self, row):
        return self._value(self._data(row), "account_id", default=row.id)

    def _account_legal(self, row, owner_id, project_id, provider, credentials=()):
        if row.owner_id != owner_id:
            return False
        data = self._data(row)
        if provider == "mock":
            return not data.get("archived") and data.get("enabled", True) and data.get("allow_allocation", True)
        if data.get("provider", "colab") not in {None, provider, "colab", "google"} or data.get("is_mock"):
            return False
        from .account_health import colab_account_eligibility

        account = {**data, "id": getattr(row, "id", None), "owner_id": owner_id}
        return colab_account_eligibility(account, credentials, project_id=project_id, allow_test_stub=True)[0]

    def _make_mock_account(self, session, owner_id):
        model = self._model("accounts")
        account_id = f"mock-{uuid.uuid5(uuid.NAMESPACE_URL, f'colab-gpu-mock-account:{owner_id}').hex}"
        existing = session.scalar(select(model).where(model.id == account_id))
        if existing:
            return existing
        now = self._utcnow()
        payload = {
            "account_id": account_id,
            "alias": "Mock account",
            "provider": "mock",
            "connected": True,
            "auth_status": "connected",
            "enabled": True,
            "allow_allocation": True,
            "is_mock": True,
        }
        row = model(id=account_id, owner_id=owner_id, project_id=None, state="connected", data=payload, version=0, created_at=now, updated_at=now)
        session.add(row)
        session.flush()
        return row

    def _legal_accounts(self, session, owner_id, project_id, provider, requested):
        rows = self._rows(session, "accounts", owner_id)
        credentials = [self.repo._row(row) for row in self._rows(session, "credentials", owner_id)] if provider == "colab" else ()
        if requested:
            row = next((r for r in rows if self._account_id(r) == requested or r.id == requested), None)
            if row is None:
                raise AllocationError("指定账号不存在")
            if not self._account_legal(row, owner_id, project_id, provider, credentials):
                if provider == "colab":
                    from .account_health import account_error, colab_account_eligibility

                    _, code = colab_account_eligibility(self.repo._row(row), credentials, project_id=project_id, allow_test_stub=True)
                    if code in {"ACCOUNT_COLAB_REAUTH_REQUIRED", "OAUTH_CLIENT_MISCONFIGURED", "ACCOUNT_ARCHIVED"}:
                        raise account_error(code)
                raise AllocationError("指定账号未连接或已禁用")
            return [row]
        legal = [r for r in rows if self._account_legal(r, owner_id, project_id, provider, credentials)]
        if not legal and provider == "mock":
            legal = [self._make_mock_account(session, owner_id)]
        if not legal:
            raise AllocationError("没有可分配的授权账号")
        return sorted(legal, key=lambda row: self._account_id(row))

    def _cursor_id(self, owner_id, project_id):
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"colab-gpu-allocation-cursor:{owner_id}:{project_id or ''}"))

    def _choose_account(
        self,
        session,
        accounts,
        owner_id,
        project_id,
        *,
        strategy: str = "smart",
        provider: str = "colab",
    ):
        from .account_selection import order_accounts_in_tx

        ordered = order_accounts_in_tx(
            session,
            accounts,
            owner_id,
            project_id,
            strategy=strategy,
            provider=provider,
            id_of=self._account_id,
            cursor_model=self._model("allocation_cursors"),
            advance_cursor=True,
            utcnow_fn=self._utcnow,
            set_row_fn=self._set,
        )
        return ordered[0]

    def _filter_eligible_accounts(self, accounts, job):
        raw = job.get("eligible_account_ids")
        if not isinstance(raw, list) or not raw:
            return accounts
        allowed = {str(aid) for aid in raw if isinstance(aid, str) and aid}
        if not allowed:
            return accounts
        matched = [a for a in accounts if self._account_id(a) in allowed]
        if not matched:
            raise APIError("REVERSE_COMPUTE_UNAVAILABLE", "当前项目没有支持所选算力规格的可用授权账号", 409)
        return matched

    def _filter_accounts_for_create_spec(
        self,
        accounts,
        job,
        provider: str,
        *,
        requested_account=None,
        raise_on_empty: bool = True,
    ):
        if provider != "colab" or job is None:
            return accounts
        target_spec = self._job_requested_spec(job) or self._job_workflow_default_spec(job)
        if not target_spec:
            return accounts
        from .account_health import (
            account_allows_allocation_spec,
            account_error,
            normalize_allocation_key,
        )

        matched = [a for a in accounts if account_allows_allocation_spec(self._data(a), target_spec)]
        if matched or not raise_on_empty:
            return matched
        if requested_account and accounts:
            alias = self._data(accounts[0]).get("alias")
            raise account_error("ACCOUNT_SPEC_ALLOCATION_DISABLED", account_alias=alias, spec=target_spec)
        spec_label = normalize_allocation_key(target_spec) or "所选算力"
        raise APIError(
            "ACCOUNT_SPEC_ALLOCATION_DISABLED",
            f"当前没有允许分配 {spec_label} 的可用 Google 账号，请在账号设置中开启",
            409,
        )

    def _lock_max_balance_account_in_tx(
        self,
        session,
        accounts,
        create_accounts,
        owner_id: str,
        *,
        reusable_account_ids: set[str] | None = None,
    ) -> list[Any]:
        """Select the single highest-balance account under STRATEGY_MAX_BALANCE.

        Keeps single-account semantics while still allowing a higher-balance account
        with new-allocation disabled for the requested spec to reuse its own already-running
        compatible instance instead of spawning a new GPU on a lower-balance account.
        """
        if not accounts:
            return []
        from .account_selection import account_balances_in_tx

        items = sorted(list(accounts), key=self._account_id)
        bal_map = account_balances_in_tx(session, owner_id, [self._account_id(a) for a in items])
        ranked = sorted(
            items,
            key=lambda item: (
                0 if bal_map.get(self._account_id(item)) is not None else 1,
                -(bal_map[self._account_id(item)] if bal_map.get(self._account_id(item)) is not None else 0.0),
                self._account_id(item),
            ),
        )
        create_ids = {self._account_id(a) for a in (create_accounts or ())}
        reuse_ids = reusable_account_ids or set()
        for acct in ranked:
            aid = self._account_id(acct)
            if aid in reuse_ids or aid in create_ids:
                return [acct]
        return [ranked[0]]

    def _select_create_account(
        self,
        session,
        accounts,
        owner_id,
        project_id,
        requested_account,
        retry_target_account,
        job=None,
        *,
        strategy: str = "smart",
        provider: str = "colab",
    ):
        accounts = self._filter_accounts_for_create_spec(
            accounts,
            job,
            provider,
            requested_account=requested_account,
            raise_on_empty=True,
        )
        if requested_account:
            return accounts[0]
        if retry_target_account:
            matched = next((a for a in accounts if self._account_id(a) == retry_target_account), None)
            if matched is not None:
                return matched
        if job is not None:
            accounts = self._filter_eligible_accounts(accounts, job)
        return self._choose_account(
            session,
            accounts,
            owner_id,
            project_id,
            strategy=strategy,
            provider=provider,
        )

    def _instance_pool(self, session, instance) -> str:
        data = self._data(instance)
        if data.get("native_comfy") is True:
            return POOL_NATIVE
        explicit = data.get("instance_pool")
        if explicit in VALID_POOLS:
            return str(explicit)
        req = data.get("runtime_spec_requested")
        key = req.get("key", req) if isinstance(req, Mapping) else None
        if isinstance(key, Mapping) and key.get("variant") in {"CPU", "VARIANT_CPU"}:
            return POOL_CPU_TRANSFER
        owner_id = getattr(instance, "owner_id", None)
        if session is not None and owner_id:
            candidate_job_ids = []
            cur_job_id = data.get("current_job_id")
            if isinstance(cur_job_id, str) and cur_job_id:
                candidate_job_ids.append(cur_job_id)
            alloc_key = data.get("allocation_key")
            if isinstance(alloc_key, str) and ":" in alloc_key:
                first_id = alloc_key.split(":", 1)[0]
                if first_id and first_id not in candidate_job_ids:
                    candidate_job_ids.append(first_id)
            for jid in candidate_job_ids:
                try:
                    jrow = self._find(session, "jobs", jid, owner_id)
                except ValueError:
                    jrow = None
                if jrow is not None:
                    return job_pool(self._data(jrow))
        return POOL_NATIVE

    def _order_table(self, owner_id: str | None) -> list[dict[str, str]]:
        from .specs import DEFAULT_GPU_SPEC_ORDER, gpu_spec_order_settings

        if not owner_id or self.store is None:
            return copy.deepcopy(DEFAULT_GPU_SPEC_ORDER)
        try:
            return gpu_spec_order_settings(self.store, owner_id)["ordered_specs"]
        except Exception:
            return copy.deepcopy(DEFAULT_GPU_SPEC_ORDER)

    @staticmethod
    def _instance_spec(data: Mapping) -> dict | None:
        return data.get("runtime_spec_reported") or data.get("runtime_spec_requested")

    @staticmethod
    def _job_workflow_default_spec(job: Mapping) -> dict | None:
        manifest = (job.get("snapshot") or {}).get("manifest") if isinstance(job.get("snapshot"), Mapping) else None
        if isinstance(manifest, Mapping) and isinstance(manifest.get("compute_spec"), Mapping):
            return dict(manifest["compute_spec"])
        return None

    def _job_requested_spec(self, job: Mapping) -> dict | None:
        policy = self._job_policy(job)
        raw = job.get("requested_spec") or policy.get("requested_spec") or policy.get("compute_spec")
        if isinstance(raw, Mapping):
            return dict(raw)
        return None

    def _lease_is_reusable_idle(self, session, instance, data: Mapping, now: float) -> tuple[bool, dict | None]:
        lease_id = data.get("lease_id")
        if lease_id:
            owner_id = getattr(instance, "owner_id", None)
            lease = self._find(session, "leases", lease_id, owner_id)
            if lease is None or lease.state != "idle":
                return False, None
            lease_data = self._data(lease)
            if lease_data.get("current_job_id") is not None or lease_data.get("cleanup_claim_token"):
                return False, None
            if any(
                lease_data.get(k) is not None and now >= float(lease_data[k])
                for k in ("deadline_epoch", "idle_deadline_at")
            ):
                return False, None
            return True, lease_data
        # Real Colab instances MUST have an active idle lease to be reused;
        # isolated mock unit tests may create mock instances without a lease row.
        if data.get("provider") == "colab":
            return False, None
        return True, None

    def _compatible(
        self,
        session,
        instance,
        job,
        account_id,
        *,
        order_table=None,
        target_baseline=...,
        allow_busy: bool = False,
    ):
        data = self._data(instance)
        jpool = job_pool(job)
        if jpool == POOL_CPU_TRANSFER:
            return False
        ipool = self._instance_pool(session, instance)
        if ipool != jpool:
            return False
        if self._value(data, "account_id") != account_id:
            return False
        provider = self._provider(job)
        if data.get("provider", provider) != provider:
            return False
        if (
            data.get("native_draining")
            or data.get("manual_stop_requested")
            or data.get("runtime_deleted")
            or data.get("cleanup_claim_token")
        ):
            return False
        is_idle = instance.state in self._IDLE_STATES and data.get("current_job_id") is None
        is_training_idle_webui = (
            allow_busy
            and ipool == POOL_TRAINING
            and instance.state in {"ready", "busy", "retained_idle"}
            and data.get("active_mode") == "native_webui"
            and data.get("training_active") is not True
            and not _is_fizgig_native_job(job)
        )
        if not is_idle and not is_training_idle_webui:
            return False

        now = self.clock()
        if instance.state == "retained_idle":
            deadlines = [data[key] for key in ("idle_deadline_at", "hard_deadline_at") if data.get(key) is not None]
            if deadlines and now >= min(map(float, deadlines)):
                return False
        if ipool == POOL_NATIVE:
            if data.get("hard_deadline_at") is not None and now >= float(data["hard_deadline_at"]):
                return False
            ok_lease, _ = self._lease_is_reusable_idle(session, instance, data, now)
            return ok_lease

        if ipool == POOL_TRAINING:
            if data.get("hard_deadline_at") is not None and now >= float(data["hard_deadline_at"]):
                return False
            mode = data.get("active_mode") or "idle"
            if mode == "headless":
                return False
            if mode == "native_webui":
                if data.get("training_active") is True or _is_fizgig_native_job(job):
                    return False
            else:
                ok_lease, _ = self._lease_is_reusable_idle(session, instance, data, now)
                if not ok_lease or (data.get("lease_id") is None and provider == "colab"):
                    return False
            actual = self._instance_spec(data)
            req_spec = self._job_requested_spec(job)
            if actual and req_spec:
                from .specs import spec_key

                if spec_key(actual) != spec_key(req_spec):
                    return False
            return True

        # Reverse pool compatibility
        ok_lease, _ = self._lease_is_reusable_idle(session, instance, data, now)
        if not ok_lease or (data.get("lease_id") is None and provider == "colab"):
            return False
        actual = self._instance_spec(data)
        if job.get("job_kind") in {"image_reverse", "dataset_caption"}:
            from .reverse_models import (
                MODELS,
                check_reverse_models_compute_eligibility,
                reverse_job_model_keys,
            )
            from .scheduler_caption import caption_job_model_keys

            model_keys = (
                caption_job_model_keys(job)
                if job.get("job_kind") == "dataset_caption"
                else reverse_job_model_keys(job)
            )
            job_models = [MODELS[key] for key in model_keys]
            if not actual or not check_reverse_models_compute_eligibility(job_models, actual)[0]:
                return False
            from .specs import spec_key

            return spec_key(actual) == spec_key(self._job_requested_spec(job))
        return True

    def _claim_existing(self, session, instance, job, account, key, stable_id, reason):
        data = self._data(instance)
        pool = self._instance_pool(session, instance)
        is_training_webui_hot_reuse = bool(
            pool == POOL_TRAINING
            and data.get("active_mode") == "native_webui"
            and data.get("training_active") is not True
            and not _is_fizgig_native_job(job)
        )
        if not is_training_webui_hot_reuse and data.get("current_job_id") not in {None, job.get("id")}:
            raise InstanceConflict("实例已被其他任务占用")
        now = self.clock()
        policy = self._job_policy(job)
        if pool == POOL_TRAINING:
            cur_mode = data.get("active_mode") or "idle"
            if cur_mode == "headless" and data.get("current_job_id") not in {None, job.get("id")}:
                raise InstanceConflict("当前炼丹实例正在运行 Headless 训练，进程互斥禁止并发复用")
            if cur_mode == "native_webui":
                if data.get("training_active") is True:
                    raise InstanceConflict("当前原生 Fizgig 正在执行训练任务，进程互斥禁止并发复用")
                if _is_fizgig_native_job(job):
                    raise InstanceConflict("当前已有活跃的原生 Fizgig 会话")
        is_native_standby_retry = bool(
            pool == POOL_NATIVE and (data.get("native_bootstrap_failed") or job.get("native_standby_retry"))
        )
        lease_id = data.get("lease_id")
        claimed_deadline = None
        claimed_task_deadline = None
        if lease_id:
            lease = self._find(session, "leases", lease_id, instance.owner_id)
            expected_lease_states = ("idle", "active") if is_training_webui_hot_reuse else ("idle",)
            if lease is None or lease.state not in expected_lease_states:
                raise InstanceConflict("实例租约已不可复用")
            lease_data = self._data(lease)
            if (
                not is_training_webui_hot_reuse
                and lease_data.get("current_job_id") not in {None, job.get("id")}
            ) or lease_data.get("cleanup_claim_token"):
                raise InstanceConflict("实例租约已被占用或正在清理")
            if (
                not lease_data.get("native_ready")
                and not is_training_webui_hot_reuse
                and lease_data.get("idle_deadline_at") is not None
                and now >= float(lease_data["idle_deadline_at"])
            ):
                raise InstanceConflict("实例租约空闲保留已到期")
            if lease_data.get("deadline_epoch") is not None and now >= float(lease_data["deadline_epoch"]):
                raise InstanceConflict("实例租约已到期")
            handle = lease_data.get("handle")
            lease_data.update(
                state="active",
                owner_job_id=job["id"],
                current_job_id=job["id"],
                idle_deadline_at=None,
                last_active_at=now,
                instance_id=instance.id,
                account_id=self._account_id(account),
            )
            if is_native_standby_retry:
                from . import native as _native

                if lease_data.get("runtime_origin") == "external_adopted":
                    pinned = lease_data.get("native_drive_account_id")
                    if (
                        not pinned or pinned != job.get("native_drive_account_id")
                        or pinned != job.get("drive_account_id")
                        or pinned != (self._data(account).get("drive_account_id") or account.id)
                        or job.get("runtime_origin") != "external_adopted"
                        or not lease_data.get("tunnel_endpoint") or not handle
                    ):
                        raise InstanceConflict("接管实例的归属或 Drive 绑定已变更，禁止重试")

                new_hard = (
                    float(job["hard_deadline_at"])
                    if job.get("hard_deadline_at") is not None
                    else now + float(job.get("max_runtime_minutes") or policy.get("max_runtime_minutes") or 720) * 60.0
                )
                lease_data.update(
                    native_comfy=True,
                    native_ready=False,
                    native_draining=False,
                    native_bootstrap_failed=False,
                    native_bootstrap_job_id=job["id"],
                    native_connection_mode=_native.resolve_lease_connection_mode(job),
                    domain_generation=int(lease_data.get("domain_generation") or data.get("domain_generation") or 0),
                    ssh_host_pubkeys=None,
                    native_model_storage=_native.model_storage(policy),
                    native_idle_minutes=policy.get("retain_idle_minutes"),
                    generation_timeouts=False,
                    hard_deadline_at=new_hard,
                    deadline_epoch=new_hard,
                )
                if job.get("drive_account_id"):
                    lease_data["drive_account_id"] = job["drive_account_id"]
                    lease_data["native_drive_account_id"] = job["drive_account_id"]
            elif lease_data.get("generation_timeouts") and lease_data.get("hard_deadline_at") is None:
                max_rt = job.get("max_runtime_minutes") or policy.get("max_runtime_minutes") or self._cfg("max_runtime_minutes", 30)
                task_deadline = now + max(1.0, float(max_rt)) * 60.0
                lease_data["generation_timeouts"] = True
                lease_data["hard_deadline_at"] = None
                lease_data["deadline_epoch"] = task_deadline
                claimed_task_deadline = task_deadline
            if isinstance(handle, dict):
                lease_data["allocation_confirmed"] = True
                lease_data["handle"] = {
                    **handle,
                    "job_id": job["id"],
                    "owner_job_id": job["id"],
                }
            expected_lease_ver = lease.version
            lease_values = {
                "data": copy.deepcopy(lease_data),
                "state": "active",
                "version": expected_lease_ver + 1,
                "updated_at": self._utcnow(),
                "account_id": self._account_id(account),
                "instance_id": instance.id,
            }
            res = session.execute(
                update(type(lease))
                .where(
                    type(lease).id == lease.id,
                    type(lease).version == expected_lease_ver,
                    type(lease).state.in_(expected_lease_states),
                )
                .values(**lease_values)
            )
            if res.rowcount != 1:
                raise InstanceConflict("实例租约状态已被其他调度器更新")
            lease.data = copy.deepcopy(lease_data)
            lease.state = "active"
            lease.version = expected_lease_ver + 1
            lease.updated_at = lease_values["updated_at"]
            claimed_deadline = lease_data.get("deadline_epoch")
        elif self._provider(job) == "colab":
            raise InstanceConflict("Colab 实例缺少可复用租约")

        data.update(
            current_job_id=job["id"],
            account_id=self._account_id(account),
            allocation_key=key,
            selection_reason=reason,
            allocation_requested_at=data.get("allocation_requested_at") or now,
            last_seen_at=now,
            manual_stop_requested=False,
            runtime_deleted=False,
            idle_deadline_at=None,
        )
        if pool == POOL_TRAINING:
            is_fizgig = _is_fizgig_native_job(job)
            if is_training_webui_hot_reuse:
                sess_id = data.get("fizgig_session_id")
                data["suspended_fizgig_session_id"] = sess_id
                if sess_id:
                    from .train_repository import FizgigSessionRow

                    srow = session.get(FizgigSessionRow, sess_id)
                    if srow is not None and srow.owner_id == instance.owner_id:
                        sdata = copy.deepcopy(srow.data if isinstance(srow.data, dict) else {})
                        sdata["training_active"] = False
                        sdata["suspended_by_job_id"] = job["id"]
                        srow.state = "suspended_for_headless"
                        srow.data = sdata
                        srow.version = int(srow.version or 0) + 1
                        srow.updated_at = self._utcnow()
            data["active_mode"] = "native_webui" if is_fizgig else "headless"
            data["training_active"] = not is_fizgig
            if job.get("train_run_id"):
                data["train_run_id"] = job["train_run_id"]
            if job.get("fizgig_session_id"):
                data["fizgig_session_id"] = job["fizgig_session_id"]
            new_mode = "retain" if is_fizgig else (policy.get("lifecycle") or job.get("lifecycle") or "save")
            data["retention_mode"] = new_mode
            if new_mode in {"retain", "smart"}:
                default_idle = float(settings.lora_fizgig_idle_retention_minutes) if is_fizgig else 15.0
                req_idle = policy.get("retain_idle_minutes")
                if req_idle is None:
                    req_idle = job.get("retain_idle_minutes")
                if req_idle is None:
                    req_idle = data.get("retain_idle_minutes") or default_idle
                data["retain_idle_minutes"] = max(1.0, float(req_idle))
            elif new_mode == "save":
                data["retain_idle_minutes"] = 0.0
        if is_native_standby_retry:
            new_hard = (
                float(job["hard_deadline_at"])
                if job.get("hard_deadline_at") is not None
                else (float(claimed_deadline) if claimed_deadline is not None else None)
            )
            data.update(
                native_comfy=True,
                native_ready=False,
                native_draining=False,
                native_bootstrap_failed=False,
                native_bootstrap_error=None,
                retention_mode="retain",
                retain_idle_minutes=policy.get("retain_idle_minutes") or data.get("retain_idle_minutes"),
                hard_deadline_at=new_hard,
            )
        self._set(instance, data, state="allocating", expected_version=instance.version, session=session)
        job_for_bind = dict(job)
        if lease_id:
            job_for_bind["lease_id"] = lease_id
        if claimed_deadline is not None:
            job_for_bind["deadline_epoch"] = claimed_deadline
        if claimed_task_deadline is not None:
            job_for_bind["task_deadline_epoch"] = claimed_task_deadline
        self._bind_job_rows(session, job_for_bind, instance, account)
        self._emit(session, job["owner_id"], instance.project_id, instance.id, job["id"], "allocating", "instance allocated")
        return self._dict(instance)

    def _create_instance(self, session, job, account, key, stable_id, reason):
        model = self._model("instances")
        now = self._utcnow()
        clock_now = float(self.clock())
        policy = self._job_policy(job)
        pool = job_pool(job)
        is_fizgig = pool == POOL_TRAINING and _is_fizgig_native_job(job)
        retention_mode = (
            "save"
            if pool == POOL_CPU_TRANSFER
            else "retain"
            if (pool == POOL_NATIVE or is_fizgig)
            else (policy.get("lifecycle") or job.get("lifecycle") or "save")
        )
        payload = {
            "account_id": self._account_id(account),
            "provider": self._provider(job),
            "instance_pool": pool,
            "current_job_id": job["id"],
            "allocation_key": key,
            "compatibility_signature": job.get("compatibility_signature"),
            "unit_rate": job.get("unit_rate"),
            "runtime_spec_requested": job.get("requested_spec") or policy.get("requested_spec"),
            "retention_mode": retention_mode,
            "selection_reason": reason,
            "allocation_requested_at": clock_now,
            "generation": 0,
            "manual_stop_requested": False,
            "runtime_deleted": False,
            "last_seen_at": clock_now,
        }
        job_channel = job.get("allocation_channel") or policy.get("allocation_channel")
        if job_channel in {"colab_cli", "colab_rest"}:
            payload["allocation_channel"] = job_channel
        if retention_mode in {"smart", "retain"}:
            req_idle = policy.get("retain_idle_minutes")
            if req_idle is None:
                req_idle = job.get("retain_idle_minutes")
            if req_idle is None and is_fizgig:
                req_idle = settings.lora_fizgig_idle_retention_minutes
            if req_idle is not None:
                payload["retain_idle_minutes"] = float(req_idle)
        if pool == POOL_TRAINING:
            payload["active_mode"] = "native_webui" if is_fizgig else "headless"
            payload["training_active"] = not is_fizgig
            if job.get("train_run_id"):
                payload["train_run_id"] = job["train_run_id"]
            if job.get("fizgig_session_id"):
                payload["fizgig_session_id"] = job["fizgig_session_id"]
            hard_at = (
                float(job["hard_deadline_at"])
                if job.get("hard_deadline_at") is not None
                else clock_now
                + float(
                    job.get("max_runtime_minutes")
                    or policy.get("max_runtime_minutes")
                    or settings.lora_train_max_runtime_minutes
                )
                * 60.0
            )
            payload["hard_deadline_at"] = hard_at
            lead_sec = float(settings.lora_train_graceful_stop_lead_minutes) * 60.0
            payload["soft_deadline_epoch"] = max(clock_now, hard_at - lead_sec)
        elif job.get("hard_deadline_at") is not None:
            payload["hard_deadline_at"] = float(job["hard_deadline_at"])
        for rec_key in (
            "recovery_group_id",
            "recovery_generation",
            "parent_instance_id",
            "recovery_plan_id",
            "recovery_source",
        ):
            if job.get(rec_key) is not None:
                payload[rec_key] = job[rec_key]
        row = model(
            id=stable_id,
            owner_id=job["owner_id"],
            project_id=job.get("project_id"),
            account_id=payload["account_id"],
            current_job_id=payload["current_job_id"],
            state="allocating",
            data=payload,
            version=0,
            created_at=now,
            updated_at=now,
        )
        session.add(row)
        try:
            session.flush()
        except IntegrityError as exc:
            raise InstanceConflict("实例分配发生竞争，请重试") from exc
        self._bind_job_rows(session, job, row, account)
        self._emit(session, job["owner_id"], row.project_id, row.id, job["id"], "allocating", "instance allocated")
        return self._dict(row)

    def _bind_job_rows(self, session, job, instance, account):
        account_id = self._account_id(account) if account is not None else self._value(self._data(instance), "account_id")
        account_data = self._data(account) if account is not None else {}
        account_alias = self._value(account_data, "alias", "label", default=None) if account is not None else None
        drive_account_id = self._value(account_data, "drive_account_id", default=None) or account_id
        if job.get("runtime_origin") == "external_adopted":
            drive_account_id = job.get("native_drive_account_id")
        try:
            job_row = self._find(session, "jobs", job["id"], job["owner_id"])
        except ValueError:
            job_row = None
        if job_row is not None:
            data = self._data(job_row)
            existing = data.get("instance_id")
            if existing not in {None, instance.id}:
                raise InstanceConflict("job already belongs to another instance")
            data.update(
                account_id=account_id,
                instance_id=instance.id,
                account_alias_snapshot=account_alias,
                selection_reason=self._data(instance).get("selection_reason"),
            )
            if job.get("creation_fingerprint") and self._provider(job) == "colab":
                data.update(unit_rate=job.get("unit_rate"), estimated_units=job.get("estimated_units"))
            if drive_account_id and (job_pool(job) == POOL_NATIVE or not data.get("drive_account_id")):
                data["drive_account_id"] = drive_account_id
            if job.get("lease_id") is not None:
                data["lease_id"] = job["lease_id"]
            if job.get("deadline_epoch") is not None:
                data["deadline_epoch"] = job["deadline_epoch"]
            if job.get("task_deadline_epoch") is not None:
                data["task_deadline_epoch"] = job["task_deadline_epoch"]
            self._set(job_row, data, state=job_row.state, session=session)
        execution_id = job.get("execution_id")
        if execution_id:
            try:
                execution = self._find(session, "executions", execution_id, job["owner_id"])
            except ValueError:
                execution = None
            if execution is not None:
                data = self._data(execution)
                data.update(instance_id=instance.id, account_id=self._account_id(account))
                self._set(execution, data, state=execution.state, session=session)

    def _apply_gentle_stop_in_tx(self, session, instance) -> dict:
        if instance.state == "deleted":
            return self._dict(instance)
        if instance.state == "unknown":
            raise InstanceConflict("unknown instance requires reconciliation before stop")
        data = self._data(instance)
        is_busy = data.get("current_job_id") is not None or instance.state in {"allocating", "busy"}
        next_state = instance.state if is_busy else (
            instance.state if instance.state == "cleanup_pending" else "releasing"
        )
        data.update(
            manual_stop_requested=True,
            retention_mode="save",
            idle_deadline_at=None,
            retention_reserved=0.0,
            last_seen_at=self.clock(),
        )
        self._set(instance, data, state=next_state, session=session)
        from . import recovery

        recovery.cancel_plans_for_instance_in_tx(session, instance.owner_id, instance.id, self.clock())
        self._emit(
            session,
            instance.owner_id,
            instance.project_id,
            instance.id,
            data.get("current_job_id"),
            next_state,
            "gentle stop requested",
        )
        return self._dict(instance)

    def request_gentle_stop(self, owner: str, instance_id: str, key: str) -> dict:
        if not isinstance(key, str) or not key:
            raise AllocationError("idempotency key is required")
        body = {"action": "gentle_stop"}
        with self._admission(), self._tx() as session:
            operation, prior, done = self._operation(session, owner, instance_id, "gentle_stop", key, body)
            if done:
                return prior
            instance = self._find(session, "instances", instance_id, owner)
            if instance is None:
                raise KeyError(instance_id)
            result = self._apply_gentle_stop_in_tx(session, instance)
            self._finish_operation(operation, self.public(result), session)
            return result

    @contextmanager
    def _allocation_tx(self, owner, provider, replacement_id=None):
        with self._admission(), self._tx() as session:
            yield session

    def allocate(self, job) -> dict:
        if not isinstance(job, Mapping):
            raise AllocationError("job must be an object")
        owner_id = job.get("owner_id")
        project_id = job.get("project_id")
        if not owner_id:
            raise AllocationError("job owner is required")
        key, stable_id = self._attempt_key(job)
        policy = self._job_policy(job)
        requested_instance = self._requested(job, "instance_id")
        requested_account = (job.get("native_ssh_verified_account")
                             or (None if job.get("auto_select_account") is True else self._requested(job, "account_id")))
        reuse_action = str(policy.get("reuse_action") or job.get("reuse_action") or "auto")
        provider = self._provider(job)
        pool = job_pool(job)

        with self._allocation_tx(owner_id, provider) as session:
            model = self._model("instances")
            existing = session.scalar(select(model).where(model.owner_id == owner_id, model.id == stable_id))
            if existing is not None and self._data(existing).get("allocation_key") == key:
                return self._dict(existing)
            accounts = self._legal_accounts(session, owner_id, project_id, provider, requested_account)
            retry_target_account = job.get("retry_target_account_id") if not requested_account else None
            if job.get("requires_drive"):
                from .account_health import account_credential, account_error, is_drive_account_usable

                credentials = [self.repo._row(row) for row in self._rows(session, "credentials", owner_id)]
                ready = []
                reject_code = "DRIVE_ACCOUNT_NOT_CONNECTED"
                for account in accounts:
                    drive_id = self._data(account).get("drive_account_id") or account.id
                    drive = self._find(session, "accounts", drive_id, owner_id)
                    if drive:
                        row = self.repo._row(drive)
                        usable, code = is_drive_account_usable(row, drive_credential=account_credential(row, "drive", credentials))
                        if usable:
                            ready.append(account)
                        else:
                            reject_code = code
                if not ready:
                    raise account_error(reject_code)
                accounts = ready
            retry_state = job.get("allocation_retry") if isinstance(job.get("allocation_retry"), Mapping) else None
            retry_excluded_raw = retry_state.get("excluded_accounts") if isinstance(retry_state, Mapping) else None
            excluded_account_ids = (
                {str(aid) for aid in retry_excluded_raw.keys() if aid}
                if isinstance(retry_excluded_raw, Mapping)
                else set()
            )
            if excluded_account_ids:
                accounts = [account for account in accounts if self._account_id(account) not in excluded_account_ids]
                if not accounts:
                    raise APIError(
                        "ACCOUNT_UNAVAILABLE",
                        "当前所有可用 Google 账号均已被本次自动排队抢卡排除或不可用",
                        409,
                    )
            if provider == "colab":
                from .cu_guard import CuGuardService

                guard = CuGuardService(self.repo, self.clock)
                keys = [self._account_id(account) for account in accounts]
                if requested_instance and not requested_account:
                    selected = self._find(session, "instances", requested_instance, owner_id)
                    selected_account = selected.account_id if selected else None
                    if selected_account in keys:
                        keys = [selected_account]
                eligible = guard.filter_accounts(
                    guard.state_in(session, owner_id, fail_closed_on_sample_error=True), keys
                )
                accounts = [account for account in accounts if self._account_id(account) in eligible]
            retry_ineligible_pairs = (
                {str(pair) for pair in (retry_state.get("ineligible_pairs") or ()) if pair}
                if isinstance(retry_state, Mapping)
                else set()
            )
            if retry_ineligible_pairs and not requested_instance:
                cur_spec_raw = self._job_requested_spec(job) or self._job_workflow_default_spec(job)
                cur_spec_id = None
                if isinstance(cur_spec_raw, Mapping):
                    from .specs import spec_id as _spec_id
                    from .specs import spec_key as _spec_key

                    try:
                        cur_spec_id = _spec_id(_spec_key(dict(cur_spec_raw)))
                    except ValueError:
                        cur_spec_id = None
                if cur_spec_id:
                    accounts = [
                        account
                        for account in accounts
                        if f"{self._account_id(account)}|{cur_spec_id}" not in retry_ineligible_pairs
                    ]
                    if not accounts:
                        raise APIError(
                            "gpu_spec_ineligible",
                            f"当前可用账号均不支持所选 GPU 规格（{cur_spec_id}）",
                            409,
                        )
            account_id = self._account_id(accounts[0]) if requested_account else None
            from .account_selection import (
                STRATEGY_MAX_BALANCE,
                extract_job_strategy,
            )

            account_strategy = extract_job_strategy(job)
            create_accounts = self._filter_accounts_for_create_spec(
                accounts,
                job,
                provider,
                requested_account=requested_account,
                raise_on_empty=False,
            )
            if not requested_account and not requested_instance and account_strategy == STRATEGY_MAX_BALANCE:
                if retry_target_account:
                    locked = [a for a in create_accounts if self._account_id(a) == retry_target_account]
                    if not locked:
                        healthy_target = next((a for a in accounts if self._account_id(a) == retry_target_account), None)
                        if healthy_target is not None:
                            from .account_health import account_error

                            raise account_error(
                                "ACCOUNT_SPEC_ALLOCATION_DISABLED",
                                account_alias=healthy_target.get("alias"),
                                spec=self._job_requested_spec(job),
                            )
                        raise APIError(
                            "ACCOUNT_UNAVAILABLE",
                            "余额最多账号当前不可用，按「余额最多」策略不切换其他账号",
                            409,
                        )
                    accounts = locked
                    create_accounts = locked
                else:
                    reusable_ids: set[str] | None = None
                    if pool == POOL_REVERSE and reuse_action != "new":
                        all_account_ids = {self._account_id(a) for a in accounts}
                        reusable_ids = {
                            str(self._data(inst).get("account_id"))
                            for inst in self._rows(session, "instances", owner_id)
                            if inst.id != stable_id
                            and inst.state in self._IDLE_STATES
                            and self._data(inst).get("account_id") in all_account_ids
                            and self._compatible(
                                session,
                                inst,
                                job,
                                self._data(inst).get("account_id"),
                                allow_busy=False,
                            )
                        }
                    locked = self._lock_max_balance_account_in_tx(
                        session,
                        accounts,
                        create_accounts,
                        owner_id,
                        reusable_account_ids=reusable_ids,
                    )
                    accounts = locked
                    locked_ids = {self._account_id(a) for a in locked}
                    create_accounts = [a for a in create_accounts if self._account_id(a) in locked_ids]

            # 1) CPU transfer pool (Colab CPU cloud model download): always allocate a fresh CPU instance.
            if pool == POOL_CPU_TRANSFER:
                if requested_instance:
                    raise AllocationError("CPU 模型传输任务不支持复用实例")
                account = self._select_create_account(
                    session,
                    create_accounts or accounts,
                    owner_id,
                    project_id,
                    requested_account,
                    retry_target_account,
                    job=job,
                    strategy=account_strategy,
                    provider=provider,
                )
                reason = "requested_account" if requested_account else ("allocation_retry" if retry_target_account else account_strategy)
                return self._create_instance(session, job, account, key, stable_id, reason)

            # 2) Native pool: primary persistent ComfyUI GPU domain.
            if pool == POOL_NATIVE:
                if requested_instance:
                    instance = session.scalar(select(model).where(model.id == requested_instance, model.owner_id == owner_id))
                    if instance is None or self._instance_pool(session, instance) != POOL_NATIVE:
                        raise AllocationError("指定原生实例不存在或不属于原生域")
                    data = self._data(instance)
                    if instance.state in {"unknown", "cleanup_pending", "deleted", "releasing", "quarantined"}:
                        raise AllocationError("指定实例当前不可用")
                    if requested_account and data.get("account_id") != account_id:
                        raise AllocationError("指定实例与账号冲突")
                    account = next((a for a in accounts if self._account_id(a) == data.get("account_id")), None)
                    if account is None or not self._compatible(session, instance, job, self._account_id(account)):
                        raise InstanceConflict("指定原生实例不兼容或已被占用")
                    return self._claim_existing(session, instance, job, account, key, stable_id, "requested_instance")
                account = self._select_create_account(
                    session,
                    create_accounts or accounts,
                    owner_id,
                    project_id,
                    requested_account,
                    retry_target_account,
                    job=job,
                    strategy=account_strategy,
                    provider=provider,
                )
                reason = "requested_account" if requested_account else ("allocation_retry" if retry_target_account else account_strategy)
                return self._create_instance(session, job, account, key, stable_id, reason)

            # 2.5) Training pool: single active slot per owner (including allocation-retry queue) + process-mutex hot reuse.
            if pool == POOL_TRAINING:
                training_instances = [
                    r
                    for r in self._rows(session, "instances", owner_id)
                    if r.id != stable_id
                    and r.state != "deleted"
                    and self._instance_pool(session, r) == POOL_TRAINING
                ]
                active_training_jobs = [
                    j
                    for j in self._rows(session, "jobs", owner_id)
                    if j.id != job.get("id")
                    and j.state in _ACTIVE_TRAINING_JOB_STATES
                    and job_pool(self._data(j)) == POOL_TRAINING
                ]
                if requested_instance:
                    instance = session.scalar(select(model).where(model.id == requested_instance, model.owner_id == owner_id))
                    if instance is None or self._instance_pool(session, instance) != POOL_TRAINING:
                        raise AllocationError("指定炼丹实例不存在或不属于训练池")
                    data = self._data(instance)
                    if instance.state in {"unknown", "cleanup_pending", "deleted", "releasing", "quarantined", "transferring"}:
                        raise AllocationError("指定炼丹实例当前不可用")
                    if requested_account and data.get("account_id") != account_id:
                        raise AllocationError("指定炼丹实例与计算账号冲突")
                    if data.get("active_mode") == "native_webui" and data.get("training_active") is True:
                        raise InstanceConflict("当前原生 Fizgig 正在训练中，进程互斥禁止并发热复用该实例")
                    allow_suspended_job_id = (
                        data.get("current_job_id")
                        if (
                            data.get("active_mode") == "native_webui"
                            and data.get("training_active") is not True
                            and not _is_fizgig_native_job(job)
                        )
                        else None
                    )
                    blocking_jobs = [j for j in active_training_jobs if j.id != allow_suspended_job_id]
                    if blocking_jobs:
                        raise APIError(
                            "TRAINING_SLOT_OCCUPIED",
                            "当前已有其他排队或运行中的炼丹任务，同用户仅允许 1 个活跃炼丹槽位",
                            409,
                        )
                    account = next((a for a in accounts if self._account_id(a) == data.get("account_id")), None)
                    if account is None:
                        raise InstanceConflict("指定炼丹实例所属计算账号当前不可用")
                    if not self._compatible(session, instance, job, self._account_id(account), allow_busy=bool(allow_suspended_job_id)):
                        raise InstanceConflict("指定炼丹实例规格不兼容、正在训练或进程互斥不可复用")
                    return self._claim_existing(session, instance, job, account, key, stable_id, "requested_instance")

                if active_training_jobs:
                    raise APIError(
                        "TRAINING_SLOT_OCCUPIED",
                        "当前已有排队或运行中的炼丹/原生 Fizgig 任务（含抢卡排队期），同用户仅允许 1 个活跃炼丹槽位",
                        409,
                    )
                if training_instances:
                    if reuse_action != "new" and len(training_instances) == 1:
                        cand = training_instances[0]
                        cdata = self._data(cand)
                        if (
                            cand.state in self._IDLE_STATES
                            and (cdata.get("active_mode") or "idle") == "idle"
                            and (not requested_account or cdata.get("account_id") == account_id)
                        ):
                            account = next((a for a in accounts if self._account_id(a) == cdata.get("account_id")), None)
                            if account is not None and self._compatible(session, cand, job, self._account_id(account), allow_busy=False):
                                return self._claim_existing(session, cand, job, account, key, stable_id, "reuse_idle")
                    raise APIError(
                        "TRAINING_SLOT_OCCUPIED",
                        "当前已存在炼丹实例槽位（规格或账号不同，或实例忙/正在释放），请先显式释放当前炼丹实例后再新建",
                        409,
                    )
                account = self._select_create_account(
                    session,
                    create_accounts or accounts,
                    owner_id,
                    project_id,
                    requested_account,
                    retry_target_account,
                    job=job,
                    strategy=account_strategy,
                    provider=provider,
                )
                reason = "requested_account" if requested_account else ("allocation_retry" if retry_target_account else account_strategy)
                return self._create_instance(session, job, account, key, stable_id, reason)

            # 3) Reverse pool: dedicated Colab image-reverse runtime (explicit reuse or idle reuse, else create).
            if reuse_action == "new":
                account = self._select_create_account(
                    session,
                    create_accounts or accounts,
                    owner_id,
                    project_id,
                    requested_account,
                    retry_target_account,
                    job=job,
                    strategy=account_strategy,
                    provider=provider,
                )
                reason = "requested_account" if requested_account else ("allocation_retry" if retry_target_account else "requested_new")
                return self._create_instance(session, job, account, key, stable_id, reason)

            if requested_instance:
                instance = session.scalar(select(model).where(model.id == requested_instance, model.owner_id == owner_id))
                if instance is None:
                    raise AllocationError("指定实例不存在")
                if self._instance_pool(session, instance) != POOL_REVERSE:
                    raise AllocationError("指定实例不属于反推域，不能跨域复用")
                data = self._data(instance)
                if instance.state in {"unknown", "cleanup_pending", "deleted", "releasing", "quarantined"}:
                    raise AllocationError("指定实例当前不可用")
                if requested_account and data.get("account_id") != account_id:
                    raise AllocationError("指定实例与账号冲突")
                account = next((a for a in accounts if self._account_id(a) == data.get("account_id")), None)
                if account is None:
                    raise InstanceConflict("指定实例所属账号当前不可用")
                if not self._compatible(session, instance, job, self._account_id(account), allow_busy=False):
                    raise InstanceConflict("指定实例不兼容或已被占用")
                if job.get("job_kind") in {"image_reverse", "dataset_caption"}:
                    lease = self._find(session, "leases", data.get("lease_id"), instance.owner_id)
                    shortened, _ = evaluate_lifetime_shortening(
                        data, is_busy=False, new_lifecycle=policy["lifecycle"],
                        new_retain_minutes=policy["retain_idle_minutes"], now=self.clock(),
                        lease_idle_deadline=self._data(lease).get("idle_deadline_at") if lease else None,
                    )
                    if shortened and not policy.get("confirm_lifetime_shortening"):
                        raise APIError("REVERSE_LIFETIME_CONFIRMATION_REQUIRED", "实例保留时间已变化，请重新确认", 409)
                return self._claim_existing(session, instance, job, account, key, stable_id, "requested_instance")

            all_rows = [r for r in self._rows(session, "instances", owner_id) if r.id != stable_id]
            account_ids = {self._account_id(a) for a in accounts}
            candidates = [
                r
                for r in all_rows
                if r.state in self._IDLE_STATES
                and self._data(r).get("account_id") in account_ids
                and self._compatible(session, r, job, self._data(r).get("account_id"), allow_busy=False)
            ]
            if candidates:
                best = candidates[0]
                account = next(a for a in accounts if self._account_id(a) == self._data(best).get("account_id"))
                return self._claim_existing(session, best, job, account, key, stable_id, "reuse_idle")

            account = self._select_create_account(
                session,
                create_accounts or accounts,
                owner_id,
                project_id,
                requested_account,
                retry_target_account,
                job=job,
                strategy=account_strategy,
                provider=provider,
            )
            reason = "requested_account" if requested_account else ("allocation_retry" if retry_target_account else account_strategy)
            return self._create_instance(session, job, account, key, stable_id, reason)

    # ---- scheduler lifecycle -------------------------------------------------------
    def _instance_for_job(self, session, job, owner_id=None):
        owner_id = owner_id or job.get("owner_id")
        instance_id = job.get("instance_id")
        if instance_id:
            return self._find(session, "instances", instance_id, owner_id)
        rows = self._rows(session, "instances", owner_id)
        return next((row for row in rows if self._data(row).get("current_job_id") == job.get("id") or self._data(row).get("allocation_key", "").startswith(f"{job.get('id')}:")), None)

    def _transition(self, job, state, message):
        with self._admission(), self._tx() as session:
            instance = self._instance_for_job(session, job)
            if instance is None:
                raise AllocationError("job has no instance")
            if instance.state in {"unknown", "deleted", "releasing", "cleanup_pending", "quarantined", "transferring"}:
                raise InstanceConflict("stopping, transferring, quarantined, unknown or deleted instance cannot be advanced")
            data = self._data(instance)
            if data.get("force_stop") or data.get("fuse_forced_stop") or data.get("cleanup_claim_token"):
                raise InstanceConflict("stopping instance cannot be advanced")
            if data.get("current_job_id") not in {None, job.get("id")}:
                raise InstanceConflict("instance is owned by another job")
            data["current_job_id"] = job.get("id")
            data["last_seen_at"] = self.clock()
            self._set(instance, data, state=state, session=session)
            self._emit(session, instance.owner_id, instance.project_id, instance.id, job.get("id"), state, message)
            return self._dict(instance)

    def mark_ready(self, job):
        return self._transition(job, "ready", "instance ready")

    def job_busy(self, job):
        return self._transition(job, "busy", "job started")

    def training_slot_status(self, owner: str) -> dict[str, Any]:
        """Inspect the single POOL_TRAINING slot for an owner (active instances & retry-queued jobs)."""
        with self.store.db_lock(), self.store.Session() as session:
            active_instances = [
                self.public(self._dict_fast(r))
                for r in self._rows(session, "instances", owner)
                if r.state != "deleted" and self._instance_pool(session, r) == POOL_TRAINING
            ]
            active_jobs = [
                {
                    "id": j.id,
                    "state": j.state,
                    "job_kind": (j.data or {}).get("job_kind"),
                    "instance_id": (j.data or {}).get("instance_id"),
                    "allocation_retry_active": bool(
                        isinstance((j.data or {}).get("allocation_retry"), Mapping)
                        and (j.data or {})["allocation_retry"].get("active")
                    ),
                }
                for j in self._rows(session, "jobs", owner)
                if j.state in _ACTIVE_TRAINING_JOB_STATES and job_pool(self._data(j)) == POOL_TRAINING
            ]
            inst = active_instances[0] if active_instances else None
            occupied = bool(active_instances or active_jobs)
            hot_reusable_for_fizgig = bool(
                inst
                and not active_jobs
                and inst.get("state") in self._IDLE_STATES
                and (inst.get("active_mode") or "idle") == "idle"
            )
            hot_reusable_for_headless = bool(
                inst
                and (
                    (not active_jobs and inst.get("state") in self._IDLE_STATES and (inst.get("active_mode") or "idle") == "idle")
                    or (
                        inst.get("active_mode") == "native_webui"
                        and inst.get("training_active") is not True
                        and inst.get("state") in {"ready", "busy", "retained_idle"}
                    )
                )
            )
            return {
                "occupied": occupied,
                "active_instance": inst,
                "active_instance_count": len(active_instances),
                "active_jobs": active_jobs,
                "hot_reusable_for_fizgig": hot_reusable_for_fizgig,
                "hot_reusable_for_headless": hot_reusable_for_headless,
            }

    def set_training_mode(
        self,
        owner: str,
        instance_id: str,
        new_mode: str,
        *,
        training_active: bool | None = None,
        job_id: str | None = None,
        fizgig_session_id: str | None = None,
        train_run_id: str | None = None,
        allow_suspend_idle_webui: bool = False,
    ) -> dict[str, Any]:
        """Atomically transition POOL_TRAINING ``active_mode`` with process-level mutex enforcement."""
        if new_mode not in VALID_TRAINING_MODES:
            raise AllocationError(f"无效的训练运行模式: {new_mode}")
        with self._admission(), self._tx() as session:
            instance = self._find(session, "instances", instance_id, owner)
            if instance is None:
                raise KeyError(instance_id)
            if self._instance_pool(session, instance) != POOL_TRAINING:
                raise AllocationError("仅 POOL_TRAINING 实例支持 active_mode 进程互斥切换")
            if instance.state in {"deleted", "releasing", "cleanup_pending", "quarantined", "unknown"}:
                raise InstanceConflict("实例已进入释放或不可用状态，无法切换运行模式")
            data = self._data(instance)
            cur_mode = data.get("active_mode") or "idle"
            cur_training_active = bool(data.get("training_active"))

            if new_mode == "headless":
                if cur_mode == "headless" and job_id is not None and data.get("current_job_id") not in {None, job_id}:
                    raise InstanceConflict("已有活跃 Headless 训练进程占用该实例")
                if cur_mode == "native_webui":
                    if cur_training_active:
                        raise InstanceConflict("原生 Fizgig 正在训练中，禁止并发启动 Headless 训练")
                    if not allow_suspend_idle_webui:
                        raise InstanceConflict("需先挂起空闲原生 Fizgig WebUI 后才能启动 Headless 训练")
                    data["suspended_fizgig_session_id"] = data.get("fizgig_session_id")
            elif new_mode == "native_webui":
                if cur_mode == "headless" and (cur_training_active or data.get("current_job_id") not in {None, job_id}):
                    raise InstanceConflict("当前正在运行 Headless 训练，进程互斥禁止同时拉起原生 Fizgig WebUI")

            data["active_mode"] = new_mode
            if new_mode == "idle":
                data["training_active"] = False
            elif training_active is not None:
                data["training_active"] = bool(training_active)
            elif new_mode == "headless":
                data["training_active"] = True
            if fizgig_session_id is not None:
                data["fizgig_session_id"] = fizgig_session_id
            if train_run_id is not None:
                data["train_run_id"] = train_run_id
            data["last_seen_at"] = self.clock()
            self._set(instance, data, state=instance.state, session=session)
            self._emit(
                session,
                owner,
                instance.project_id,
                instance.id,
                job_id or data.get("current_job_id"),
                instance.state,
                f"training mode switched: {cur_mode} -> {new_mode}",
            )
            return self.public(self._dict(instance))

    def quarantine_incomplete_adoption(self, lease):
        """An adopted VM is billable even when its local handle has been lost."""
        with self._admission(), self._tx() as session:
            row = self._find(session, "leases", lease["id"], lease["owner_id"])
            if not row or row.state == "deleted":
                return False
            data = self._data(row)
            if (
                data.get("runtime_origin") != "external_adopted"
                or data.get("owner_job_id") != lease.get("owner_job_id")
                or (data.get("handle") and data.get("tunnel_endpoint"))
            ):
                return False
            patch = {
                "state": "quarantined", "quarantine_reason": "adopted_binding_incomplete",
                "remote_delete_unconfirmed": True, "cleanup_claim_token": None,
                "last_error": "接管实例缺少归属信息，无法确认释放，请在 Colab 核对实例",
            }
            self._set(row, {**data, **patch}, state="quarantined", session=session)
            instance = self._find(session, "instances", row.instance_id, row.owner_id)
            if instance and instance.state != "deleted" and instance.data.get("lease_id") == row.id:
                self._set(instance, {**instance.data, **patch}, state="quarantined", session=session)
            return True

    def complete(self, job, success=True):
        from .colab import RUNTIME_MISSING

        with self._admission(), self._tx() as session:
            instance = self._instance_for_job(session, job)
            if instance is None:
                raise AllocationError("job has no instance")
            if instance.state == "deleted":
                return self._dict(instance)
            data = self._data(instance)
            if data.get("current_job_id") not in {None, job.get("id")}:
                raise InstanceConflict("instance is owned by another job")
            pool = self._instance_pool(session, instance)
            if pool == POOL_NATIVE and job_pool(job) != POOL_NATIVE:
                pool = job_pool(job)
            policy = self._job_policy(job)
            if pool == POOL_TRAINING:
                # Authoritative source inversion (Spec §6.3): instance.data is the sole source of truth for POOL_TRAINING.
                mode = data.get("retention_mode") or policy.get("lifecycle") or job.get("lifecycle") or "save"
            else:
                mode = policy.get("lifecycle") or job.get("lifecycle") or data.get("retention_mode") or "save"

            lease_id = data.get("lease_id") or job.get("lease_id")
            lease = self._find(session, "leases", lease_id, instance.owner_id) if lease_id else None
            lease_data = self._data(lease) if lease is not None else {}

            # 1) Highest-priority hard termination conditions (Spec §5.1.1)
            remote_missing = (
                data.get("remote_delete_source") == RUNTIME_MISSING
                or data.get("runtime_deleted") is True
                or lease_data.get("remote_delete_source") == RUNTIME_MISSING
                or job.get("error_code") == RUNTIME_MISSING
            )
            unstarted_vm = False
            unconfirmed_allocation = False
            if lease is not None:
                unstarted_vm = not lease_data.get("handle") and int(lease_data.get("create_attempts") or 0) == 0
                unconfirmed_allocation = lease_allocation_unconfirmed(
                    lease.state, lease_data, job, instance_state=instance.state,
                )
            elif data.get("provider") == "colab" or (not success and instance.state == "allocating"):
                unstarted_vm = True
            force_stopped = bool(data.get("force_stop") or lease_data.get("force_stop"))
            soft_tripped = False
            if data.get("provider") == "colab":
                from .cu_guard import CuGuardService

                soft_tripped = bool(CuGuardService(self.repo, self.clock).state_in(session, instance.owner_id)["soft_tripped"])
            manual_stop = bool(data.get("manual_stop_requested"))
            hard = data.get("hard_deadline_at")
            past_hard = hard is not None and self.clock() >= float(hard)

            hard_terminate = (
                remote_missing
                or unstarted_vm
                or unconfirmed_allocation
                or force_stopped
                or soft_tripped
                or manual_stop
                or past_hard
            )

            training_stop_reason = str(job.get("stop_reason") or data.get("stop_reason") or "").strip()
            training_no_retain = bool(
                pool == POOL_TRAINING
                and (
                    hard_terminate
                    or data.get("cu_fuse") is not None
                    or job.get("grace_timeout_exceeded") is True
                    or data.get("grace_timeout_exceeded") is True
                    or training_stop_reason in _TRAINING_NO_RETAIN_STOP_REASONS
                )
            )
            training_voluntary_stop = bool(
                pool == POOL_TRAINING
                and not training_no_retain
                and training_stop_reason in _TRAINING_VOLUNTARY_EARLY_STOP_REASONS
            )

            if pool == POOL_CPU_TRANSFER:
                mode = "save"
            elif pool == POOL_NATIVE or data.get("native_comfy"):
                mode = "save" if (manual_stop or force_stopped or remote_missing or unstarted_vm or unconfirmed_allocation) else "retain"
            elif pool == POOL_TRAINING:
                if training_no_retain or (not success and not training_voluntary_stop):
                    mode = "save"
            elif hard_terminate:
                mode = "save"

            if pool == POOL_CPU_TRANSFER:
                retain = False
            elif pool == POOL_NATIVE or data.get("native_comfy"):
                retain = (
                    (success or bool(data.get("native_comfy")))
                    and not (manual_stop or force_stopped or remote_missing or unstarted_vm or unconfirmed_allocation or past_hard)
                )
            elif pool == POOL_TRAINING:
                raw_train_mins = data.get("retain_idle_minutes")
                if raw_train_mins is None:
                    raw_train_mins = policy.get("retain_idle_minutes")
                try:
                    train_mins_val = float(raw_train_mins) if raw_train_mins is not None else 0.0
                except (TypeError, ValueError):
                    train_mins_val = 0.0
                retain = (
                    (success or training_voluntary_stop)
                    and not training_no_retain
                    and mode in {"retain", "smart"}
                    and train_mins_val > 0.0
                )
            else:
                retain = (not hard_terminate) and (mode in {"retain", "smart"})

            if pool == POOL_NATIVE and lease_data.get("runtime_origin") == "external_adopted" and not success:
                # Only a failed bootstrap may enter standby. Cancellation, drain or a CU
                # fuse must still release the VM even though no allocation was attempted.
                retain = bool(
                    retain and not hard_terminate and not lease_data.get("native_ready")
                    and not lease_data.get("native_draining") and not job.get("cancel_requested")
                    and job.get("requested_outcome") != "cancelled" and not lease_data.get("cu_fuse")
                    and lease_data.get("handle") and lease_data.get("tunnel_endpoint")
                )
                if retain:
                    data.update(native_bootstrap_failed=True, native_bootstrap_error=job.get("error_message"))
                    self._set(lease, {**lease_data, "native_bootstrap_failed": True}, session=session)
                else:
                    mode = "save"

            prior_idle_deadline = data.get("idle_deadline_at")
            busy_renewed_this_job = (
                data.pop("busy_renewal_job_id", None) == job.get("id") and job.get("id") is not None
            )
            data.update(current_job_id=None, last_seen_at=self.clock(), retention_mode=mode, instance_pool=pool)
            if pool == POOL_TRAINING:
                data.update(active_mode="idle", training_active=False)
            if not (pool == POOL_NATIVE or data.get("native_comfy")):
                data.update(idle_deadline_at=None, retention_reserved=0.0)
            if retain:
                if pool == POOL_TRAINING:
                    raw_inst_mins = data.get("retain_idle_minutes")
                    minutes = (
                        float(raw_inst_mins)
                        if isinstance(raw_inst_mins, (int, float)) and not isinstance(raw_inst_mins, bool) and float(raw_inst_mins) > 0
                        else float(
                            policy.get("retain_idle_minutes")
                            or settings.lora_fizgig_idle_retention_minutes
                        )
                    )
                    minutes = max(1.0, minutes)
                else:
                    minutes = (
                        policy.get("retain_idle_minutes")
                        or data.get("retain_idle_minutes")
                        or self._cfg("default_idle_minutes", self._cfg("max_idle_minutes", 15))
                    )
                    minutes = max(1.0, float(minutes))
                    if not (pool == POOL_NATIVE or data.get("native_comfy")) and not job.get("generation_timeouts"):
                        minutes = min(30.0, minutes)
                now = self.clock()
                if (
                    job.get("recovery_source") == "auto_recovery"
                    and job.get("recovery_was_busy") is False
                    and job.get("recovery_orig_idle_deadline_at") is not None
                ):
                    orig_idle = float(job["recovery_orig_idle_deadline_at"])
                    deadline = min(orig_idle, float(hard)) if hard is not None else orig_idle
                else:
                    deadline = min(now + minutes * 60, float(hard)) if hard is not None else now + minutes * 60
                    if (
                        busy_renewed_this_job
                        and isinstance(prior_idle_deadline, (int, float))
                        and not isinstance(prior_idle_deadline, bool)
                        and math.isfinite(float(prior_idle_deadline))
                        and float(prior_idle_deadline) > deadline
                    ):
                        cand = float(prior_idle_deadline)
                        deadline = min(cand, float(hard)) if hard is not None else cand
                data.update(retain_idle_minutes=minutes, idle_deadline_at=deadline)
            state = "retained_idle" if retain else "releasing"
            self._set(instance, data, state=state, session=session)
            message = "job completed" if success else "job failed"
            self._emit(session, instance.owner_id, instance.project_id, instance.id, job.get("id"), state, message)
            return self._dict(instance)

    def bind_lease(self, job, lease):
        lease_data = lease if isinstance(lease, Mapping) else {}
        lease_id = lease_data.get("id") or lease_data.get("lease_id")
        instance_id = job.get("instance_id") or lease_data.get("instance_id")
        if not lease_id:
            raise AllocationError("lease id is required")
        with self._admission(), self._tx() as session:
            instance = self._find(session, "instances", instance_id, job.get("owner_id")) if instance_id else self._instance_for_job(session, job)
            if instance is None:
                raise AllocationError("job has no instance")
            data = self._data(instance)
            if instance.state in {"deleted", "unknown", "releasing", "cleanup_pending", "quarantined", "transferring"}:
                raise InstanceConflict("实例正在清理或域转移，不能接管租约")
            if data.get("cleanup_claim_token"):
                raise InstanceConflict("实例已被清理流程围栏")
            if data.get("current_job_id") not in {None, job.get("id")}:
                raise InstanceConflict("instance is owned by another job")
            deadline = lease_data.get("hard_deadline_at")
            if deadline is None and not lease_data.get("generation_timeouts"):
                deadline = lease_data.get("deadline_epoch")
            current = data.get("hard_deadline_at")
            if deadline is not None:
                deadline = float(deadline)
                data["hard_deadline_at"] = min(float(current), deadline) if current is not None else deadline
            data.update(lease_id=lease_id, current_job_id=job.get("id"), last_seen_at=self.clock())
            self._set(instance, data, state=instance.state, session=session)
            account = self._account_row(session, data.get("account_id"), instance.owner_id)
            self._bind_job_rows(session, {**dict(job), "lease_id": lease_id}, instance, account)
            try:
                lease_row = self._find(session, "leases", lease_id, instance.owner_id)
            except ValueError:
                lease_row = None
            if lease_row is not None:
                lease_payload = self._data(lease_row)
                lease_payload.update(instance_id=instance.id, account_id=data.get("account_id"))
                self._set(lease_row, lease_payload, state=lease_row.state, session=session)
                if hasattr(lease_row, "instance_id"):
                    lease_row.instance_id = instance.id
                if hasattr(lease_row, "account_id"):
                    lease_row.account_id = data.get("account_id")
            return self._dict(instance)

    def _account_row(self, session, account_id, owner_id):
        rows = self._rows(session, "accounts", owner_id)
        return next((r for r in rows if self._account_id(r) == account_id or r.id == account_id), None)

    # ---- retention, stop and deletion ---------------------------------------------
    def _operation(self, session, owner_id, instance_id, kind, key, body):
        model = self._model("operations")
        op_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"colab-gpu-operation:{owner_id}:{instance_id}:{kind}:{key}"))
        body_hash = digest(body)
        row = session.scalar(select(model).where(model.id == op_id))
        if row is not None:
            data = self._data(row)
            if data.get("body_hash") != body_hash:
                raise InstanceConflict("idempotency key was used with a different body")
            return row, data.get("result"), True
        now = self._utcnow()
        row = model(id=op_id, owner_id=owner_id, project_id=None, state="started", version=0, data={"kind": kind, "idempotency_key": key, "body_hash": body_hash}, created_at=now, updated_at=now)
        session.add(row)
        session.flush()
        return row, None, False

    def _finish_operation(self, row, result, session):
        data = self._data(row)
        data.update(result=copy.deepcopy(result), state="completed")
        self._set(row, data, state="completed", session=session)

    def retention(
        self,
        owner,
        id,
        mode,
        idle_minutes,
        key,
        expected_version=None,
        *,
        extend_mode="reset",
        extend_hard_deadline=False,
    ):
        if mode not in {"save", "smart", "retain"}:
            raise AllocationError("invalid retention mode")
        if extend_mode not in {"reset", "extend"}:
            raise AllocationError("invalid extend_mode")
        if not isinstance(key, str) or not key:
            raise AllocationError("idempotency key is required")
        try:
            minutes = float(idle_minutes)
        except (TypeError, ValueError) as exc:
            raise AllocationError("idle_minutes is invalid") from exc
        if not math.isfinite(minutes) or minutes < 0:
            raise AllocationError("idle_minutes is invalid")
        if extend_mode == "extend" and mode in {"retain", "smart"} and minutes <= 0:
            raise AllocationError("续期时长必须大于 0 分钟")
        if minutes > 1440:
            raise AllocationError("单次续期时长不能超过 1440 分钟（24 小时）")
        extend_hard = bool(extend_hard_deadline)
        body = {"mode": mode, "idle_minutes": minutes, "expected_version": expected_version}
        if extend_mode != "reset":
            body["extend_mode"] = extend_mode
        if extend_hard:
            body["extend_hard_deadline"] = True
        with self._admission(), self._tx() as session:
            operation, prior, done = self._operation(session, owner, id, "retention", key, body)
            if done:
                return prior
            instance = self._find(session, "instances", id, owner)
            if instance is None:
                raise KeyError(id)
            if expected_version is not None and int(instance.version) != int(expected_version):
                raise InstanceConflict("instance version conflict")
            if instance.state in {"releasing", "deleted", "unknown", "cleanup_pending", "quarantined"}:
                raise InstanceConflict("instance can no longer be retained")
            pool = self._instance_pool(session, instance)
            if pool == POOL_CPU_TRANSFER:
                raise AllocationError("CPU 模型传输实例不支持修改保留策略")
            data = self._data(instance)
            lease = self._find(session, "leases", data["lease_id"], owner) if data.get("lease_id") else None
            lease_data = self._data(lease) if lease is not None else {}
            is_native = pool == POOL_NATIVE or bool(data.get("native_comfy"))
            is_training = pool == POOL_TRAINING
            if mode in {"retain", "smart"} and (
                data.get("manual_stop_requested")
                or data.get("native_draining")
                or lease_data.get("native_draining")
                or data.get("cleanup_claim_token")
                or lease_data.get("cleanup_claim_token")
                or data.get("force_stop")
                or lease_data.get("force_stop")
                or data.get("fuse_forced_stop")
                or data.get("runtime_deleted")
                or (lease is not None and lease.state in {"deleted", "releasing", "deleting", "quarantined"})
            ):
                raise InstanceConflict("实例正在释放，暂不可续期")
            if is_training:
                max_post_idle = max(
                    float(settings.lora_train_max_post_idle_minutes),
                    float(self._cfg("max_idle_minutes", 30)),
                )
                if extend_mode == "reset" and mode in {"retain", "smart"} and minutes > max_post_idle:
                    raise AllocationError(f"炼丹完成后保留时长不能超过 {int(max_post_idle)} 分钟")
            elif not lease_data.get("generation_timeouts") and not is_native and minutes > float(self._cfg("max_idle_minutes", 30)):
                raise AllocationError("idle retention exceeds configured limit")

            def _valid_epoch(val) -> float | None:
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) > 0:
                    return float(val)
                return None

            hard_sources = [data.get("hard_deadline_at"), lease_data.get("hard_deadline_at")]
            if is_native or is_training or not lease_data.get("generation_timeouts"):
                hard_sources.append(lease_data.get("deadline_epoch"))
            hard_candidates = [v for v in (_valid_epoch(raw) for raw in hard_sources) if v is not None]
            hard = min(hard_candidates) if hard_candidates else None
            hard_extended = False
            event_msg = "retention updated"
            now = float(self.clock())
            training_physical_cap: float | None = None
            if is_training:
                anchor = (
                    _valid_epoch(data.get("vm_allocated_at"))
                    or _valid_epoch(data.get("allocation_requested_at"))
                    or now
                )
                training_physical_cap = anchor + _COLAB_PHYSICAL_MAX_SECONDS

            if mode in {"retain", "smart"}:
                if data.get("provider") == "colab":
                    from .cu_guard import CuGuardService
                    guard = CuGuardService(self.repo, self.clock)
                    guard.filter_accounts(guard.state_in(session, owner), [data.get("account_id")])
                current_idle: float | None = None
                if extend_mode == "extend":
                    if is_native and lease is not None:
                        from . import native
                        lease_for_calc = {**lease_data, "state": lease.state, "owner_id": lease.owner_id}
                        if lease_for_calc.get("native_idle_minutes") is None and data.get("retain_idle_minutes") is None:
                            for job_field in ("native_bootstrap_job_id", "owner_job_id"):
                                jid = lease_for_calc.get(job_field)
                                if not jid:
                                    continue
                                jrow = self._find(session, "jobs", jid, owner)
                                if jrow is None:
                                    continue
                                policy_idle = ((jrow.data or {}).get("execution_policy") or {}).get("retain_idle_minutes")
                                if policy_idle is not None:
                                    lease_for_calc["native_idle_minutes"] = policy_idle
                                    break
                        current_idle = native.effective_idle_deadline(lease_for_calc, instance=data)
                    if current_idle is None:
                        idle_candidates = [
                            v for v in (
                                _valid_epoch(data.get("idle_deadline_at")),
                                _valid_epoch(lease_data.get("idle_deadline_at")),
                            )
                            if v is not None
                        ]
                        current_idle = min(idle_candidates) if idle_candidates else None
                    base = max(now, current_idle) if current_idle is not None else now
                    raw_deadline = base + minutes * 60.0
                else:
                    raw_deadline = now + minutes * 60.0

                if hard is not None:
                    if extend_hard and is_training and instance.state == "busy" and extend_mode == "extend":
                        cand_hard = max(hard, now) + minutes * 60.0
                        if training_physical_cap is not None:
                            cand_hard = min(cand_hard, training_physical_cap)
                        if cand_hard > hard:
                            hard = cand_hard
                            hard_extended = True
                        deadline = min(raw_deadline, hard)
                    elif extend_hard and raw_deadline > hard:
                        cand_hard = (
                            min(raw_deadline, training_physical_cap)
                            if training_physical_cap is not None
                            else raw_deadline
                        )
                        if cand_hard > hard:
                            hard = cand_hard
                            hard_extended = True
                        deadline = min(raw_deadline, hard)
                    else:
                        deadline = min(raw_deadline, hard)
                else:
                    deadline = raw_deadline

                if extend_mode == "reset":
                    data["retain_idle_minutes"] = minutes
                elif not data.get("retain_idle_minutes"):
                    data["retain_idle_minutes"] = minutes
                data["idle_deadline_at"] = deadline
                data["retention_mode"] = mode
                if instance.state == "busy" and data.get("current_job_id"):
                    data["busy_renewal_job_id"] = data.get("current_job_id")
                soft_deadline: float | None = None
                if hard_extended:
                    data["hard_deadline_at"] = hard
                    if is_training:
                        lead_sec = float(settings.lora_train_graceful_stop_lead_minutes) * 60.0
                        soft_deadline = max(now, hard - lead_sec)
                        data["soft_deadline_epoch"] = soft_deadline
                state = (
                    instance.state
                    if (
                        instance.state == "busy"
                        or (extend_mode == "extend" and instance.state in {"requested", "allocating", "ready"})
                    )
                    else "retained_idle"
                )

                if is_native and lease is not None and lease.state not in {"deleted", "releasing", "deleting"}:
                    if lease_data.get("instance_id") not in (None, id):
                        raise InstanceConflict("GPU 租约已发生变更")
                    lease_data["idle_deadline_at"] = deadline
                    lease_data["native_idle_extended_until"] = deadline
                    if extend_mode == "reset":
                        lease_data["native_idle_minutes"] = minutes
                    if hard_extended:
                        lease_data["hard_deadline_at"] = hard
                        lease_data["deadline_epoch"] = max(float(lease_data.get("deadline_epoch") or 0), hard)
                    self._set(lease, lease_data, session=session)
                elif not is_native and lease is not None:
                    if not data.get("current_job_id") and lease.state == "idle":
                        if lease_data.get("instance_id") != id or lease_data.get("current_job_id"):
                            raise InstanceConflict("GPU 租约已发生变更")
                        lease_data["idle_deadline_at"] = deadline
                        if lease_data.get("generation_timeouts"):
                            lease_data["deadline_epoch"] = max(float(lease_data.get("deadline_epoch") or 0), deadline)
                        if hard_extended:
                            lease_data["hard_deadline_at"] = hard
                            lease_data["deadline_epoch"] = max(float(lease_data.get("deadline_epoch") or 0), hard)
                            if soft_deadline is not None:
                                lease_data["soft_deadline_epoch"] = soft_deadline
                        self._set(lease, lease_data, session=session)
                    elif hard_extended and lease.state not in {"deleted", "releasing", "deleting"}:
                        lease_data["hard_deadline_at"] = hard
                        lease_data["deadline_epoch"] = max(float(lease_data.get("deadline_epoch") or 0), hard)
                        if soft_deadline is not None:
                            lease_data["soft_deadline_epoch"] = soft_deadline
                        self._set(lease, lease_data, session=session)

                if hard_extended:
                    linked_job_ids = {
                        jid
                        for jid in (
                            lease_data.get("native_bootstrap_job_id"),
                            lease_data.get("owner_job_id"),
                            data.get("current_job_id"),
                        )
                        if isinstance(jid, str) and jid
                    }
                    for jid in linked_job_ids:
                        jrow = self._find(session, "jobs", jid, owner)
                        if jrow is None:
                            continue
                        jdata = self._data(jrow)
                        changed = False
                        for field in ("hard_deadline_at", "deadline_epoch", "native_session_deadline_epoch"):
                            prev = _valid_epoch(jdata.get(field))
                            if prev is not None and hard > prev:
                                jdata[field] = hard
                                changed = True
                        if soft_deadline is not None:
                            jdata["soft_deadline_epoch"] = soft_deadline
                            changed = True
                        if changed:
                            self._set(jrow, jdata, session=session)
                    if is_training and soft_deadline is not None:
                        from .train_repository import sync_training_deadlines_in_tx

                        sync_training_deadlines_in_tx(
                            session,
                            owner,
                            hard_deadline_at=hard,
                            soft_deadline_epoch=soft_deadline,
                            instance_id=id,
                            job_ids=linked_job_ids,
                        )

                if extend_mode == "extend":
                    mins_label = int(minutes) if float(minutes).is_integer() else round(minutes, 1)
                    event_msg = (
                        f"已续期 {mins_label} 分钟（并顺延会话上限）"
                        if hard_extended
                        else f"已续期 {mins_label} 分钟"
                    )
            else:
                data.update(retention_mode="save", idle_deadline_at=None, retention_reserved=0.0)
                if is_training:
                    data["retain_idle_minutes"] = 0.0
                    if extend_hard and instance.state == "busy" and hard is not None and minutes > 0:
                        cand_hard = max(hard, now) + minutes * 60.0
                        if training_physical_cap is not None:
                            cand_hard = min(cand_hard, training_physical_cap)
                        if cand_hard > hard:
                            hard = cand_hard
                            hard_extended = True
                            lead_sec = float(settings.lora_train_graceful_stop_lead_minutes) * 60.0
                            soft_deadline = max(now, hard - lead_sec)
                            data["hard_deadline_at"] = hard
                            data["soft_deadline_epoch"] = soft_deadline
                            if lease is not None and lease.state not in {"deleted", "releasing", "deleting"}:
                                lease_data["hard_deadline_at"] = hard
                                lease_data["deadline_epoch"] = max(float(lease_data.get("deadline_epoch") or 0), hard)
                                lease_data["soft_deadline_epoch"] = soft_deadline
                                self._set(lease, lease_data, session=session)
                            linked_job_ids = {
                                jid
                                for jid in (lease_data.get("owner_job_id"), data.get("current_job_id"))
                                if isinstance(jid, str) and jid
                            }
                            for jid in linked_job_ids:
                                jrow = self._find(session, "jobs", jid, owner)
                                if jrow is not None:
                                    jdata = self._data(jrow)
                                    jdata["hard_deadline_at"] = hard
                                    jdata["deadline_epoch"] = max(float(jdata.get("deadline_epoch") or 0), hard)
                                    jdata["soft_deadline_epoch"] = soft_deadline
                                    self._set(jrow, jdata, session=session)
                            from .train_repository import sync_training_deadlines_in_tx

                            sync_training_deadlines_in_tx(
                                session,
                                owner,
                                hard_deadline_at=hard,
                                soft_deadline_epoch=soft_deadline,
                                instance_id=id,
                                job_ids=linked_job_ids,
                            )
                            event_msg = "已顺延安全硬时限上限"
                if pool == POOL_NATIVE and data.get("current_job_id") is None:
                    data.update(manual_stop_requested=True, native_draining=True)
                    if lease is not None and lease.state != "deleted":
                        lease_data["native_draining"] = True
                        self._set(lease, lease_data, session=session)
                state = "releasing" if data.get("current_job_id") is None else instance.state
            self._set(instance, data, state=state, session=session)
            result = self.public(self._dict(instance))
            self._finish_operation(operation, result, session)
            self._emit(session, owner, instance.project_id, id, data.get("current_job_id"), state, event_msg)
            return result

    def stop(self, owner, id, key):
        if not isinstance(key, str) or not key:
            raise AllocationError("idempotency key is required")
        body = {"action": "stop"}
        with self._admission(), self._tx() as session:
            operation, prior, done = self._operation(session, owner, id, "stop", key, body)
            if done:
                return prior
            instance = self._find(session, "instances", id, owner)
            if instance is None:
                raise KeyError(id)
            if instance.state == "deleted":
                result = self._dict(instance)
            elif instance.state == "unknown":
                raise InstanceConflict("unknown instance requires reconciliation before stop")
            elif instance.state == "quarantined":
                data = self._data(instance)
                if data.get("quarantine_reason") == "credential_revoked":
                    raise APIError("INSTANCE_AUTH_LOST", "请重新授权以恢复清理，或确认本地核销", 409)
                data.update(
                    manual_stop_requested=True,
                    force_stop=True,
                    quarantine_reason=None,
                    retention_mode="save",
                    idle_deadline_at=None,
                    retention_reserved=0.0,
                    last_seen_at=self.clock(),
                )
                self._set(instance, data, state="releasing", session=session)
                lease_id = data.get("lease_id")
                if lease_id:
                    lease_row = self._find(session, "leases", lease_id, owner)
                    if lease_row is not None and lease_row.state != "deleted":
                        ldata = self._data(lease_row)
                        ldata.update(force_stop=True, quarantine_reason=None, state="releasing", last_seen=self.clock())
                        self._set(lease_row, ldata, state="releasing", session=session)
                from . import recovery

                recovery.cancel_plans_for_instance_in_tx(session, owner, id, self.clock())
                result = self._dict(instance)
                self._emit(session, owner, instance.project_id, id, data.get("current_job_id"), "releasing", "quarantined instance manually force-stopped")
            else:
                data = self._data(instance)
                lease_id = data.get("lease_id")
                is_native_inst = bool(data.get("instance_pool") == "native" or data.get("native_comfy"))
                data.update(
                    manual_stop_requested=True, retention_mode="save", idle_deadline_at=None,
                    retention_reserved=0.0, last_seen_at=self.clock(),
                    **({"native_draining": True} if is_native_inst else {}),
                )
                self._set(instance, data, state="releasing", session=session)
                if lease_id and is_native_inst:
                    lease_row = self._find(session, "leases", lease_id, owner)
                    if lease_row is not None and lease_row.state != "deleted":
                        ldata = self._data(lease_row)
                        if ldata.get("native_comfy") and not ldata.get("native_draining"):
                            if ldata.get("runtime_origin") == "external_adopted" and not ldata.get("native_ready"):
                                boot = self._find(session, "jobs", ldata.get("native_bootstrap_job_id"), owner)
                                if boot and boot.state in {"preparing", "loading", "running", "uploading"} and (
                                    boot.data.get("lease_id") == lease_id and boot.id == ldata.get("owner_job_id")
                                ):
                                    self._set(boot, {**boot.data, "cancel_requested": True}, session=session)
                            ldata.update(native_draining=True, last_seen=self.clock())
                            if ldata.get("native_drain_started_at") is None:
                                ldata["native_drain_started_at"] = self.clock()
                            self._set(lease_row, ldata, state=lease_row.state, session=session)
                from . import recovery

                recovery.cancel_plans_for_instance_in_tx(session, owner, id, self.clock())
                result = self._dict(instance)
                self._emit(session, owner, instance.project_id, id, data.get("current_job_id"), "releasing", "manual stop requested")
            self._finish_operation(operation, self.public(result), session)
            return result

    def mark_deleted(self, owner, id, expected_version=None, confirmed=False, remote_deleted=False):
        from . import ccu

        with self._admission(), ccu.transaction(self.repo, owner) as session:
            instance = self._find(session, "instances", id, owner)
            if instance is None:
                raise KeyError(id)
            if instance.state == "deleted":
                return self._dict(instance)
            if expected_version is not None and instance.version != expected_version:
                raise InstanceConflict("instance version conflict")
            if confirmed is not True and remote_deleted is not True:
                raise InstanceConflict("remote deletion must be confirmed before marking deleted")
            data = self._data(instance)
            confirmed_at = self.clock()
            data.update(
                current_job_id=None, runtime_deleted=True, remote_deleted=True,
                retention_reserved=0.0, deleted_at=confirmed_at, deletion_confirmed_at=confirmed_at,
                last_seen_at=confirmed_at,
            )
            self._set(instance, data, state="deleted", session=session)
            account = ccu.close_instance_session(self.repo, owner, id, confirmed_at, "confirmed_delete", session=session)
            self._emit(session, owner, instance.project_id, id, None, "deleted", "remote deletion confirmed")
            result = self._dict(instance)
        if account:
            ccu.sample_and_record(self.repo, owner, account, "delete_after")
        return result

    def apply_runtime_inspection(
        self,
        lease_snapshot,
        instance_version,
        job_snapshot,
        identity,
        status,
        checked_at,
        claim_token,
        *,
        process_started_at: float | None = None,
    ):
        """Commit a Colab observation only while the inspected binding still owns the runtime."""
        from . import ccu
        from .native_lease_rules import lease_identity

        owner = lease_snapshot["owner_id"]
        lease_id = lease_snapshot["id"]
        job_id = lease_snapshot["owner_job_id"]
        try:
            with self.store.dispatch_lock() as acquired:
                if not acquired:
                    return False
                write = ccu.transaction(self.repo, owner) if status == "missing" else self._tx()
                with self._admission(), write as session:
                    lease = self._find(session, "leases", lease_id, owner)
                    instance = self._find(session, "instances", lease_snapshot["instance_id"], owner)
                    if lease is None or instance is None:
                        return False
                    current = self.repo._row(lease)
                    data = self.repo._row(instance)
                    if (
                        lease.version != lease_snapshot.get("version", 0)
                        or instance.version != instance_version
                        or lease.state == "deleted" or instance.state == "deleted"
                        or digest(lease_identity(current)) != identity
                        or data.get("lease_id") != lease_id
                        or data.get("provider") != "colab"
                        or data.get("account_id") != current["account_id"]
                        or data.get("current_job_id") not in {None, job_id}
                        or self._data(instance).get("current_job_id") not in {None, job_id}
                        or current.get("current_job_id") not in {None, job_id}
                        or data.get("runtime_id") not in {None, current["runtime_id"]}
                        or data.get("cleanup_claim_token") or current.get("cleanup_claim_token")
                    ):
                        return False
                    if status == "missing_pending":
                        previous = current.get("provider_runtime_check") or {}
                        same_id = previous.get("identity") in (None, identity)
                        first_seen = (
                            previous.get("missing_first_seen_at")
                            if previous.get("identity") == identity and previous.get("missing_first_seen_at") is not None
                            else checked_at
                        )
                        check = {
                            "identity": identity,
                            "instance_version": instance.version,
                            "status": "missing_pending",
                            "checked_at": checked_at,
                            "failures": int(previous.get("failures") or 0) if same_id else 0,
                            "missing_first_seen_at": first_seen,
                            "next_check_at": checked_at + 5.0,
                        }
                        if same_id and previous.get("last_present_at") is not None:
                            check["last_present_at"] = previous["last_present_at"]
                        elif same_id and previous.get("status") == "present" and previous.get("checked_at") is not None:
                            check["last_present_at"] = previous["checked_at"]
                        self._set(lease, {**self._data(lease), "provider_runtime_check": check}, session=session)
                        return True
                    if status != "missing":
                        previous = current.get("provider_runtime_check") or {}
                        same_id = previous.get("identity") == identity
                        failures = int(status == "unknown")
                        if failures and same_id:
                            failures += int(previous.get("failures") or 0)
                        check = {
                            "identity": identity, "instance_version": instance.version,
                            "status": status, "checked_at": checked_at, "failures": failures,
                            "next_check_at": checked_at + min(
                                self._RUNTIME_CHECK_MAX_BACKOFF, self._RUNTIME_CHECK_INTERVAL * 2 ** min(failures, 3),
                            ),
                        }
                        if status == "present":
                            check["last_present_at"] = checked_at
                        elif same_id:
                            if previous.get("last_present_at") is not None:
                                check["last_present_at"] = previous["last_present_at"]
                            elif previous.get("status") == "present" and previous.get("checked_at") is not None:
                                check["last_present_at"] = previous["checked_at"]
                        self._set(lease, {**self._data(lease), "provider_runtime_check": check}, session=session)
                        return True
                    job = self._find(session, "jobs", job_id)
                    if job is not None and job.owner_id != owner:
                        return False
                    job_data = self.repo._row(job) or {}
                    if (
                        job_data.get("lease_id") not in {None, lease_id}
                        or job_data.get("instance_id") not in {None, instance.id}
                        or any(job_data.get(key) != job_snapshot.get(key) for key in (
                            "id", "execution_id", "lease_id", "instance_id", "account_id",
                        ))
                        or (job_data.get("claim_token") not in {None, claim_token}
                            and float(job_data.get("claim_until") or 0) > self.clock())
                    ):
                        return False
                    for other in self._rows(session, "leases", owner):
                        if other.id == lease_id or other.state == "deleted":
                            continue
                        binding = self.repo._row(other)
                        if binding.get("instance_id") == instance.id or (
                            binding.get("account_id") == current["account_id"]
                            and binding.get("runtime_id") == current["runtime_id"]
                        ):
                            return False
                    account = self._close_reclaimed_runtime(
                        session, instance, lease, current, job_data, identity, checked_at,
                        process_started_at=process_started_at,
                    )
            if account:
                ccu.sample_and_record(self.repo, owner, account, "delete_after")
            return True
        except InstanceConflict:
            return False

    def _close_reclaimed_runtime(
        self,
        session,
        instance,
        lease,
        binding,
        job,
        identity,
        checked_at,
        *,
        process_started_at: float | None = None,
    ):
        from . import ccu, native, native_lease_rules, recovery
        from .colab import RUNTIME_MISSING, RUNTIME_MISSING_MESSAGE

        owner = instance.owner_id
        job_id = binding["owner_job_id"]
        inst_data_before = self._data(instance)
        lease_data_before = self._data(lease)
        pool = self._instance_pool(session, instance)

        # A failed create followed by a 404 confirms absence, not a reclaimed
        # runtime. Keep the original Operation error for allocation retry.
        refused_create = (
            lease_data_before.get("allocation_channel") == "colab_rest"
            and lease_data_before.get("allocation_reconciliation") == "explicit_provider_refusal"
            and not lease_data_before.get("allocation_confirmed")
        )

        # Freeze reclaim snapshot BEFORE mutating old lease/instance (§5.3(2))
        prev_check = lease_data_before.get("provider_runtime_check") or {}
        probe_candidates = []
        if prev_check.get("last_present_at") is not None:
            probe_candidates.append(prev_check["last_present_at"])
        elif prev_check.get("status") == "present" and prev_check.get("checked_at") is not None:
            probe_candidates.append(prev_check["checked_at"])
        if lease_data_before.get("native_last_keepalive_at") and (lease_data_before.get("native_keepalive_status") or {}).get("ok") is not False:
            probe_candidates.append(lease_data_before["native_last_keepalive_at"])
        if lease_data_before.get("active_last_keepalive_at") and (lease_data_before.get("active_keepalive_status") or {}).get("ok") is not False:
            probe_candidates.append(lease_data_before["active_last_keepalive_at"])
        if lease_data_before.get("native_http_heartbeat") is not None:
            probe_candidates.append(lease_data_before["native_http_heartbeat"])
        if not probe_candidates:
            for ts_val in (
                lease_data_before.get("last_seen"),
                inst_data_before.get("last_seen_at"),
                lease_data_before.get("created_epoch"),
            ):
                if ts_val is not None:
                    probe_candidates.append(ts_val)
        last_successful_probe_at = max(
            (float(v) for v in probe_candidates if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0),
            default=None,
        )

        boot_job_id = lease_data_before.get("native_bootstrap_job_id") or job_id
        boot_job_row = self._find(session, "jobs", boot_job_id, owner) if boot_job_id else None
        boot_job = self.repo._row(boot_job_row) if boot_job_row is not None else (job or {})

        if pool == POOL_NATIVE:
            was_busy = (
                bool(inst_data_before.get("current_job_id"))
                or bool(native_lease_rules.active_writes(lease_data_before, checked_at))
                or (lease_data_before.get("native_last_upstream_busy") is True)
            )
            retain_idle_minutes = (
                lease_data_before.get("native_idle_minutes")
                or inst_data_before.get("retain_idle_minutes")
                or ((boot_job or {}).get("execution_policy") or {}).get("retain_idle_minutes")
            )
            last_act = max(
                float(lease_data_before.get("native_last_busy") or 0),
                float(lease_data_before.get("native_last_write") or 0),
            )
            if last_act > 0 and retain_idle_minutes:
                orig_idle_deadline_at = last_act + float(retain_idle_minutes) * 60.0
            else:
                idle_candidates = [
                    float(v)
                    for v in (inst_data_before.get("idle_deadline_at"), lease_data_before.get("idle_deadline_at"))
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                ]
                orig_idle_deadline_at = min(idle_candidates) if idle_candidates else None
            ext_idle = lease_data_before.get("native_idle_extended_until")
            if isinstance(ext_idle, (int, float)) and not isinstance(ext_idle, bool) and math.isfinite(float(ext_idle)):
                orig_idle_deadline_at = (
                    max(orig_idle_deadline_at, float(ext_idle))
                    if orig_idle_deadline_at is not None
                    else float(ext_idle)
                )
        else:
            was_busy = bool(inst_data_before.get("current_job_id")) or instance.state in {"allocating", "ready", "busy"}
            retain_idle_minutes = (
                inst_data_before.get("retain_idle_minutes")
                or ((job or {}).get("execution_policy") or {}).get("retain_idle_minutes")
            )
            idle_candidates = [
                float(v)
                for v in (inst_data_before.get("idle_deadline_at"), lease_data_before.get("idle_deadline_at"))
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            orig_idle_deadline_at = min(idle_candidates) if idle_candidates else None

        hard_sources = [
            inst_data_before.get("hard_deadline_at"),
            lease_data_before.get("hard_deadline_at"),
            lease_data_before.get("deadline_epoch"),
        ]
        if pool == POOL_NATIVE or was_busy:
            hard_sources.extend([
                (job or {}).get("hard_deadline_at"),
                (job or {}).get("deadline_epoch"),
            ])
        hard_candidates = [
            float(v)
            for v in hard_sources
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        hard_deadline_at = min(hard_candidates) if hard_candidates else None

        lease_only_remote_deleted_drain = bool(
            lease_data_before.get("native_remote_deleted_verified_at")
            and not inst_data_before.get("native_draining")
        )
        effective_native_draining = bool(
            inst_data_before.get("native_draining")
            or (lease_data_before.get("native_draining") and not lease_only_remote_deleted_drain)
        )

        native_storage = (
            lease_data_before.get("native_model_storage")
            or native.model_storage((boot_job or {}).get("execution_policy"))
            if pool == POOL_NATIVE
            else None
        )
        reclaim_snapshot = {
            "owner_id": owner,
            "project_id": instance.project_id,
            "instance_id": instance.id,
            "lease_id": lease.id,
            "owner_job_id": job_id,
            "current_job_id": inst_data_before.get("current_job_id"),
            "pool": pool,
            "account_id": binding["account_id"],
            "account_alias_snapshot": inst_data_before.get("account_alias_snapshot") or (job or {}).get("account_alias_snapshot"),
            "drive_account_id": inst_data_before.get("drive_account_id") or (job or {}).get("drive_account_id"),
            "requested_spec": (
                inst_data_before.get("runtime_spec_reported")
                or inst_data_before.get("runtime_spec_requested")
                or lease_data_before.get("requested_spec")
                or (job or {}).get("requested_spec")
            ),
            "retention_mode": inst_data_before.get("retention_mode"),
            "retain_idle_minutes": retain_idle_minutes,
            "hard_deadline_at": hard_deadline_at,
            "orig_idle_deadline_at": orig_idle_deadline_at,
            "was_busy": was_busy,
            "manual_stop_requested": bool(inst_data_before.get("manual_stop_requested")),
            "force_stop": bool(inst_data_before.get("force_stop") or lease_data_before.get("force_stop")),
            "fuse_forced_stop": bool(inst_data_before.get("fuse_forced_stop")),
            "native_draining": effective_native_draining,
            "was_transferring": instance.state == "transferring" or inst_data_before.get("state") == "transferring",
            "native_bootstrap_failed": bool(inst_data_before.get("native_bootstrap_failed")),
            "last_successful_probe_at": last_successful_probe_at,
            "recovery_group_id": inst_data_before.get("recovery_group_id"),
            "recovery_generation": inst_data_before.get("recovery_generation"),
            "creation_runtime": copy.deepcopy(inst_data_before.get("creation_runtime")),
            "workflow_version_id": (job or {}).get("workflow_version_id") or (job or {}).get("creation_workflow_id"),
            "workflow_key": (job or {}).get("workflow_key"),
            "workflow_version": (job or {}).get("workflow_version"),
            "model_storage": native_storage,
            "comfy_commit": (((boot_job or {}).get("snapshot") or {}).get("manifest") or {}).get("comfy_commit"),
            "plugin_generation": ((boot_job or {}).get("snapshot") or {}).get("native_plugin_generation"),
            "runtime_origin": inst_data_before.get("runtime_origin") or lease_data_before.get("runtime_origin"),
        }

        evidence = {
            "schema_version": 1, "owner_id": owner, "account_id": binding["account_id"], "instance_id": instance.id,
            "lease_id": lease.id, "owner_job_id": job_id, "runtime_id": binding["runtime_id"],
            "identity": identity, "checked_at": checked_at, "source": "colab_inspect",
            "lease_version": lease.version, "instance_version": instance.version,
            "instance_generation": inst_data_before.get("generation"),
        }
        remote = {
            "remote_deleted": True, "remote_deleted_at": checked_at, "remote_delete_source": RUNTIME_MISSING,
            "native_ready": False, "native_draining": True, "current_job_id": None, "idle_deadline_at": None,
        }
        self._set(lease, {
            **lease_data_before, **remote, "state": "deleted", "provider_runtime_delete_evidence": evidence,
            "native_remote_deleted_verified_at": checked_at if binding.get("native_comfy") else None,
            "cleanup_next_epoch": 0, "last_seen": checked_at, "adopted_endpoint_key": None,
        }, state="deleted", session=session)
        archived_inst_payload = {
            **inst_data_before, **remote, "state": "deleted", "runtime_deleted": True, "budget_reserved": 0.0,
            "retention_reserved": 0.0, "deleted_at": checked_at, "deletion_confirmed_at": checked_at,
            "last_seen_at": checked_at, "retained_until": None,
        }
        self._set(instance, archived_inst_payload, state="deleted", session=session)

        # Evaluate and persist L3 recovery plan inside the exact same DB transaction (§5.3(2))
        if pool == POOL_NATIVE:
            from .native_connection import resolve_lease_connection_mode

            reclaim_snapshot["native_connection_mode"] = resolve_lease_connection_mode(lease_data_before)
        takeover = None if refused_create else recovery.on_runtime_reclaimed_in_tx(
            self.repo,
            session,
            reclaim_snapshot,
            checked_at,
            process_started_at=process_started_at,
        )
        if takeover and takeover.get("recovery_group_id") and not archived_inst_payload.get("recovery_group_id"):
            archived_inst_payload["recovery_group_id"] = takeover["recovery_group_id"]
            self._set(instance, archived_inst_payload, state="deleted", session=session)

        takeover_job_id = takeover.get("takeover_job_id") if isinstance(takeover, dict) else None
        plan = takeover.get("plan") if isinstance(takeover, dict) else None

        for related in self._rows(session, "jobs", owner):
            if related.id != job_id and self.repo._row(related).get("instance_id") != instance.id:
                continue
            payload = self._data(related)
            state = related.state
            # Case 1: Uploading job whose outputs are already persisted locally on VPS -> preserve upload continuation!
            if state == "uploading" and recovery._local_outputs_persisted(payload):
                payload.update(
                    instance_state="deleted",
                    runtime_deleted=True,
                    retained_until=None,
                    idle_deadline_at=None,
                    instance_deleted_reason=RUNTIME_MISSING,
                )
                self._set(related, payload, state="uploading", session=session)
                continue
            # Case 2: Creation Path B atomic takeover -> advance in-place with new attempt_id, NEVER hit terminal failed!
            if takeover_job_id and related.id == takeover_job_id and plan is not None and state not in {"completed", "failed", "cancelled"}:
                old_execution_id = payload.get("execution_id")
                if old_execution_id:
                    try:
                        execution = self._find(session, "executions", old_execution_id, owner)
                    except ValueError:
                        execution = None
                    if execution is not None and execution.state not in {"completed", "failed", "cancelled"}:
                        edata = self._data(execution)
                        edata.update(state="failed", finished_at=checked_at, error_code=RUNTIME_MISSING)
                        self._set(execution, edata, state="failed", session=session)
                history = list(payload.get("attempt_history") or [])
                history.append({
                    "attempt_id": payload.get("attempt_id"),
                    "attempt_number": payload.get("attempt_number"),
                    "execution_id": old_execution_id,
                    "instance_id": instance.id,
                    "lease_id": lease.id,
                    "ended_at": checked_at,
                    "reason": RUNTIME_MISSING,
                    "stage": payload.get("stage"),
                })
                retry_keys = list(payload.get("attempt_retry_keys") or [])
                if lease.id not in retry_keys:
                    retry_keys.append(lease.id)
                new_attempt_id = f"att-{uuid.uuid4().hex[:12]}"
                new_retry_count = int(payload.get("auto_retry_count") or 0) + 1
                for cleared_key in (
                    "lease_id", "execution_id", "error_code", "error_message", "error_details",
                    "cleanup_final_state", "requested_outcome", "cleanup_attempts", "cleanup_next_epoch",
                    "instance_completion_recorded", "stage", "stage_started", "selection_reason",
                    "instance_state", "runtime_id", "request_id", "poll_retry_count", "poll_retry_at",
                    "start_retry_count", "start_retry_at",
                    "claim_token", "claim_until", "retained_until", "idle_deadline_at",
                ):
                    payload.pop(cleared_key, None)
                policy = payload.get("execution_policy")
                if isinstance(policy, Mapping):
                    payload["execution_policy"] = {
                        **policy,
                        "account_id": plan["account_id"],
                        "instance_id": None,
                        "requested_instance_id": None,
                        "reuse_action": "new",
                        "replace_instance_id": None,
                    }
                payload.update(
                    state="waiting_for_capacity",
                    instance_id=None,
                    requested_instance_id=None,
                    reuse_action="new",
                    wait_for_deleted_instance_id=None,
                    runtime_deleted=False,
                    attempt_id=new_attempt_id,
                    attempt_retry_keys=retry_keys,
                    attempt_history=history,
                    auto_retry_count=new_retry_count,
                    requested_account_id=plan["account_id"],
                    account_id=plan["account_id"],
                    requested_spec={"key": plan["requested_spec"]} if isinstance(plan.get("requested_spec"), Mapping) else payload.get("requested_spec"),
                    hard_deadline_at=plan.get("hard_deadline_at"),
                    deadline_epoch=plan.get("hard_deadline_at"),
                    recovery_group_id=plan["recovery_group_id"],
                    recovery_plan_id=plan["plan_id"],
                    recovery_generation=int(plan.get("rounds_used") or 0) + 1,
                    parent_instance_id=instance.id,
                    recovery_source="auto_recovery",
                    recovery_was_busy=True,
                    recovery_orig_idle_deadline_at=plan.get("orig_idle_deadline_at"),
                    recovery_hold=True,
                    retry_not_before_epoch=plan.get("next_retry_at") or checked_at,
                )
                self._set(related, payload, state="waiting_for_capacity", session=session)
                max_job_retries = recovery.RecoveryConfig.from_env().max_job_retries
                self._emit(
                    session,
                    owner,
                    related.project_id,
                    instance.id,
                    related.id,
                    "waiting_for_capacity",
                    f"检测到 Colab 运行时被上游回收，正在自动拉起新实例并重跑任务（第 {new_retry_count}/{max_job_retries} 次任务重试，第 {int(plan.get('rounds_used') or 0) + 1}/{plan.get('max_rounds', 3)} 轮实例恢复）",
                    recovery_group_id=plan["recovery_group_id"],
                )
                continue

            # Case 3: Existing terminal failure convergence
            payload.update(instance_state="deleted", runtime_deleted=True, retained_until=None,
                           idle_deadline_at=None, instance_deleted_reason=RUNTIME_MISSING)
            if related.id == job_id and state not in {"completed", "failed", "cancelled"}:
                outcome = payload.get("cleanup_final_state") if state in {"cleaning_up", "cleanup_pending"} else None
                state = "cleaning_up"
                if outcome not in {"completed", "cancelled"} and not (
                    refused_create and outcome == "failed" and payload.get("error_code")
                ):
                    payload.update(requested_outcome="failed", cleanup_final_state="failed",
                                   error_code=RUNTIME_MISSING, error_message=RUNTIME_MISSING_MESSAGE)
                payload.update(state=state, **ccu.execution_finished(payload, checked_at))
            self._set(related, payload, state=state, session=session)
        self._emit(session, owner, instance.project_id, instance.id, job_id, "deleted",
                   RUNTIME_MISSING_MESSAGE, reason=RUNTIME_MISSING, source="colab_inspect",
                   checked_at=checked_at, lease_id=lease.id)
        if pool == POOL_TRAINING:
            from .train_repository import handle_training_runtime_missing_in_tx

            handle_training_runtime_missing_in_tx(
                session,
                owner,
                instance_id=instance.id,
                job_id=job_id,
                checked_at=checked_at,
                error_code=RUNTIME_MISSING,
                error_message=RUNTIME_MISSING_MESSAGE,
            )
        return ccu.close_instance_session(self.repo, owner, instance.id, checked_at, RUNTIME_MISSING, session=session)

    # ---- accounting, events and safe reads ----------------------------------------
    def record_usage(self, owner, payload):
        with self._tx() as session:
            return self._record_usage(session, owner, payload)

    def _record_usage(self, session, owner, payload):
        if not isinstance(payload, Mapping):
            raise ValueError("usage payload must be an object")
        instance_id = payload.get("instance_id")
        if not instance_id:
            raise ValueError("instance_id is required")
        segment_key = payload.get("segment_key") or payload.get("idempotency_key")
        if not segment_key:
            segment_key = digest({k: payload.get(k) for k in ("job_id", "started_at", "ended_at", "kind")})
        segment_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"colab-gpu-usage:{owner}:{instance_id}:{segment_key}"))
        instance = self._find(session, "instances", instance_id, owner)
        if instance is None:
            raise KeyError(instance_id)
        model = self._model("instance_usage_segments")
        existing = session.scalar(select(model).where(model.id == segment_id))
        if existing is not None:
            return self._public_usage(self._dict(existing))
        instance_data = self._data(instance)
        data = {k: copy.deepcopy(v) for k, v in dict(payload).items() if k not in self._SENSITIVE}
        data.update(instance_id=instance_id, account_id=instance_data.get("account_id"), segment_key=str(segment_key))
        requested_at = next(
            (payload.get(name) for name in ("allocation_requested_at", "request_started_at", "requested_at") if payload.get(name) is not None),
            instance_data.get("allocation_requested_at"),
        )
        confirmed_at = next(
            (payload.get(name) for name in ("deletion_confirmed_at", "confirmed_deleted_at", "remote_deleted_at") if payload.get(name) is not None),
            instance_data.get("deletion_confirmed_at") or instance_data.get("deleted_at"),
        )

        def timestamp(value):
            if value is None:
                return None
            if isinstance(value, datetime):
                return value.timestamp()
            try:
                return float(value)
            except (TypeError, ValueError):
                try:
                    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
                except (TypeError, ValueError):
                    return None

        requested_epoch = timestamp(requested_at)
        confirmed_epoch = timestamp(confirmed_at)
        if requested_epoch is not None:
            data["allocation_requested_at"] = requested_at
        if confirmed_epoch is not None:
            data["deletion_confirmed_at"] = confirmed_at
        if requested_epoch is not None and confirmed_epoch is not None:
            total_seconds = max(0.0, confirmed_epoch - requested_epoch)
            data["total_duration_seconds"] = total_seconds
            data["total_duration_minutes"] = total_seconds / 60.0
        # None means not supplied by the platform; it is intentionally not
        # coerced to zero, which would present an actual bill as known.
        data.setdefault("actual_units", None)
        now = self._utcnow()
        row = model(id=segment_id, owner_id=owner, project_id=instance.project_id, state="closed" if data.get("ended_at") is not None else "open", data=data, version=0, created_at=now, updated_at=now)
        session.add(row)
        session.flush()
        return self._public_usage(self._dict(row))

    record_usage_segment = record_usage
    record_usage_once = record_usage

    def _emit(self, session, owner, project_id, instance_id, job_id, state, message, **details):
        try:
            model = self._model("events")
        except ValueError:
            return
        data = {"instance_id": instance_id, "job_id": job_id, "state": state, "message": str(message)[:500], **details}
        now = self._utcnow()
        session.add(model(id=str(uuid.uuid4()), owner_id=owner, project_id=project_id, state=state, version=0, data=data, created_at=now, updated_at=now))

    @classmethod
    def _redact(cls, value):
        if isinstance(value, Mapping):
            return {k: cls._redact(v) for k, v in value.items() if str(k).lower() not in cls._SENSITIVE}
        if isinstance(value, list):
            return [cls._redact(v) for v in value]
        return value

    def _public_usage(self, row):
        allowed = {
            "id", "owner_id", "project_id", "instance_id", "account_id", "job_id", "segment_key",
            "started_at", "ended_at", "allocation_requested_at", "deletion_confirmed_at",
            "total_duration_seconds", "total_duration_minutes", "estimated_units", "actual_units",
            "state", "version", "created_at", "updated_at",
        }
        return {k: self._redact(v) for k, v in row.items() if k in allowed}

    def public(self, instance):
        source = instance if isinstance(instance, Mapping) else self._dict(instance)
        result = {k: self._redact(source[k]) for k in self._PUBLIC if k in source}
        if "instance_pool" not in result:
            result["instance_pool"] = instance_pool_of(source)
        result["venv_isolated"] = bool(source.get("venv_isolated") is True)
        result.setdefault("domain_generation", int(source.get("domain_generation") or 0))
        result.setdefault("transfer_history", list(source.get("transfer_history") or []))
        result.setdefault("native_bootstrap_failed", bool(source.get("native_bootstrap_failed")))
        return result

    def _dict_fast(self, row) -> dict:
        data = row.data or {}
        result = {"id": row.id, "owner_id": row.owner_id, "project_id": row.project_id}
        result.update(data)
        result.update(
            state=row.state,
            version=row.version,
            created_at=utc_isoformat(row.created_at),
            updated_at=utc_isoformat(row.updated_at),
        )
        return result

    def _with_live_native_idle(self, session, item: dict) -> dict:
        if (
            instance_pool_of(item) != POOL_NATIVE
            or item.get("native_bootstrap_failed")
            or item.get("runtime_deleted")
            or item.get("state") in {"deleted", "releasing", "cleanup_pending", "quarantined"}
        ):
            return item
        lease_id = item.get("lease_id")
        if not lease_id:
            return item
        lease_row = self._find(session, "leases", lease_id, item.get("owner_id"))
        if lease_row is None:
            return item
        from . import native

        lease_dict = self._dict_fast(lease_row)
        if lease_dict.get("native_idle_minutes") is None and item.get("retain_idle_minutes") is None:
            owner_id = item.get("owner_id")
            for job_field in ("native_bootstrap_job_id", "owner_job_id"):
                job_id = lease_dict.get(job_field)
                if not job_id:
                    continue
                job_row = self._find(session, "jobs", job_id, owner_id)
                if job_row is None:
                    continue
                policy_idle = ((job_row.data or {}).get("execution_policy") or {}).get("retain_idle_minutes")
                if policy_idle is not None:
                    lease_dict["native_idle_minutes"] = policy_idle
                    break
        live_idle = native.effective_idle_deadline(lease_dict, instance=item)
        if live_idle is not None:
            item["idle_deadline_at"] = live_idle
        return item

    def get(self, owner, id):
        with self.store.db_lock(), self.store.Session() as session:
            row = self._find(session, "instances", id, owner)
            return None if row is None else self.public(self._with_live_native_idle(session, self._dict_fast(row)))

    def list(self, owner, state=None):
        model = self._model("instances")
        with self.store.db_lock(), self.store.Session() as session:
            stmt = select(model).where(model.owner_id == owner)
            if state is not None:
                stmt = stmt.where(model.state == state)
            stmt = stmt.order_by(model.created_at.desc(), model.id.desc())
            rows = session.scalars(stmt).all()
            return [self.public(self._with_live_native_idle(session, self._dict_fast(row))) for row in rows]

    def clear_history(self, owner):
        with self._admission(), self._tx() as session:
            model = self._model("instances")
            deleted = session.scalars(select(model).where(model.owner_id == owner, model.state == "deleted")).all()
            cleared = 0
            now = self.clock()
            for row in deleted:
                data = self._data(row)
                if data.get("history_cleared_at") is None:
                    self._set(row, {**data, "history_cleared_at": now}, session=session)
                    cleared += 1
            return cleared

    def events(self, owner, id):
        if hasattr(self.repo, "list_events_for_instance"):
            return [self._redact(row) for row in self.repo.list_events_for_instance(owner, id)]
        with self.store.db_lock(), self.store.Session() as session:
            rows = self._rows(session, "events", owner)
            return [self._redact(self._dict_fast(row)) for row in rows if (row.data or {}).get("instance_id") == id]

    def events_by_instance(self, owner, instance_ids) -> dict[str, list[dict]]:
        ids = [str(i) for i in instance_ids if isinstance(i, str) and i]
        if not ids:
            return {}
        grouped: dict[str, list[dict]] = {iid: [] for iid in ids}
        if hasattr(self.repo, "list_events_for_instances"):
            rows = self.repo.list_events_for_instances(owner, ids)
            for row in rows:
                iid = row.get("instance_id")
                if iid in grouped:
                    grouped[iid].append(self._redact(row))
            return grouped
        wanted = set(ids)
        with self.store.db_lock(), self.store.Session() as session:
            for row in self._rows(session, "events", owner):
                iid = (row.data or {}).get("instance_id")
                if iid in wanted:
                    grouped[iid].append(self._redact(self._dict_fast(row)))
        return grouped

    def usage(self, owner, id=None):
        with self._tx() as session:
            rows = self._rows(session, "instance_usage_segments", owner)
            return [self._public_usage(self._dict(row)) for row in rows if id is None or self._data(row).get("instance_id") == id]

    # Friendly aliases used by API adapters.
    instance = get
    instances = list
    usage_segments = usage
