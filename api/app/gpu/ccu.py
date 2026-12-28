"""Colab balances and instance CU accounting."""

from __future__ import annotations

import logging
import math
import os
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import func, or_, select, text, update

from app.config import settings
from app.db import AssetRow, NativeApiPromptRow, SettingRow

from .account_health import COLAB_AUTH_ERRORS, UNHEALTHY, account_credential, credential_state
from .rates import dynamic_rate_map, minute_rate, refresh_dynamic_rates_in_tx
from .repository import (
    GpuAccountRow,
    GpuCcuLedgerRow,
    GpuInstanceRow,
    GpuInstanceUsageSegmentRow,
    GpuJobRow,
    GpuLeaseRow,
)
from .specs import spec_key

log = logging.getLogger(__name__)

ACTIVE_LEASE_STATES = frozenset(
    {"creating", "active", "busy", "idle", "cleanup_pending", "quarantined", "releasing"}
)
TRANSITIONAL_LEASE_STATES = frozenset({"creating", "releasing", "cleanup_pending"})
TERMINAL_JOB_STATES = frozenset({"completed", "failed", "cancelled", "expired"})
PRE_ALLOCATION_JOB_STATES = frozenset({"queued", "validating", "waiting_for_capacity"})
UNALLOCATED_RECONCILIATION_MARKERS = frozenset(
    {"pre_post_unallocated", "explicit_provider_refusal", "exact_nbh_unassigned_and_absent"}
)
ARCHIVE_UNALLOCATED_SETTING_KEY = "cu-unallocated-sessions-archived-v1"
BALANCE_DROP_MIN_WINDOW_SECONDS = 900.0
BALANCE_DROP_RATE_MULTIPLIER = 2.5
BALANCE_DROP_ABS_BUFFER_CU = 5.0
INVENTORY_AUDIT_INTERVAL_SECONDS = 300.0
MAX_UNTRACKED_RUNTIME_DETAILS = 10


def lease_has_confirmed_runtime(lease: dict | None) -> bool:
    """Return True only when the lease carries provider evidence of a real runtime."""
    if not isinstance(lease, dict):
        return False
    handle = lease.get("handle")
    if not isinstance(handle, dict) or not handle:
        return False
    if lease.get("allocation_reconciliation") in UNALLOCATED_RECONCILIATION_MARKERS:
        return False
    # CLI tunnel intents only confirm a remote runtime once an endpoint is assigned.
    if (lease.get("tunnel_nbh") or lease.get("tunnel_assign_params")) and not lease.get("tunnel_endpoint"):
        return False
    # v1beta async Operations return ready=False before runtime creation is confirmed.
    if (
        handle.get("ready") is False
        and lease.get("allocation_confirmed") is not True
        and not lease.get("tunnel_endpoint")
        and lease.get("operation_done") is not True
    ):
        return False
    return True


def _lease_is_archivable_unallocated(lease_data: dict | None, inst_data: dict | None) -> str | None:
    """Return a discard reason only when positive evidence proves no remote runtime was allocated."""
    if not isinstance(lease_data, dict):
        return None
    if lease_data.get("tunnel_endpoint") or lease_data.get("allocation_confirmed") is True:
        return None
    marker = lease_data.get("allocation_reconciliation")
    if marker in UNALLOCATED_RECONCILIATION_MARKERS:
        return str(marker)
    if (
        lease_data.get("tunnel_nbh")
        and lease_data.get("operation_done") is True
        and lease_data.get("vm_allocated_at") is None
        and (not isinstance(inst_data, dict) or inst_data.get("vm_allocated_at") is None)
    ):
        return "tunnel_unallocated_no_endpoint"
    return None


def archive_unallocated_sessions_in_conn(connection, *, now: float | None = None) -> int:
    """Archive closed zero-CU usage segments that have positive unallocated lease evidence."""
    seg_t = GpuInstanceUsageSegmentRow.__table__
    inst_t = GpuInstanceRow.__table__
    lease_t = GpuLeaseRow.__table__
    ts = time.time() if now is None else float(now)

    seg_rows = connection.execute(
        select(seg_t.c.id, seg_t.c.owner_id, seg_t.c.instance_id, seg_t.c.data).where(
            seg_t.c.state == "closed",
        )
    ).all()
    archived = 0
    for seg_id, owner_id, instance_id, raw_data in seg_rows:
        if not owner_id or not instance_id or not isinstance(raw_data, dict):
            continue
        if not raw_data.get("session_kind"):
            continue
        try:
            actual_cu = float(raw_data.get("actual_cu") or 0.0)
        except (TypeError, ValueError):
            continue
        if actual_cu > 0.0:
            continue
        inst_row = connection.execute(
            select(inst_t.c.id, inst_t.c.owner_id, inst_t.c.data).where(
                inst_t.c.id == instance_id,
                inst_t.c.owner_id == owner_id,
            )
        ).first()
        if inst_row is None or not isinstance(inst_row.data, dict):
            continue
        lease_id = inst_row.data.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id:
            continue
        lease_row = connection.execute(
            select(lease_t.c.id, lease_t.c.owner_id, lease_t.c.instance_id, lease_t.c.data).where(
                lease_t.c.id == lease_id,
                lease_t.c.owner_id == owner_id,
                lease_t.c.instance_id == instance_id,
            )
        ).first()
        if lease_row is None or not isinstance(lease_row.data, dict):
            continue
        reason = _lease_is_archivable_unallocated(lease_row.data, inst_row.data)
        if not reason:
            continue
        updated_data = {**raw_data, "discard_reason": reason, "discarded_at": ts}
        connection.execute(
            update(seg_t).where(seg_t.c.id == seg_id).values(state="discarded", data=updated_data)
        )
        archived += 1
    return archived


def archive_unallocated_sessions(repo, *, now: float | None = None) -> int:
    """Archive historical phantom unallocated CU sessions inside a transaction."""
    with repo.store.db_lock(), repo.store.engine.begin() as connection:
        return archive_unallocated_sessions_in_conn(connection, now=now)

_BALANCE_KEYS = (
    "paidComputeUnitsBalance",
    "paid_compute_units_balance",
    "currentBalance",
    "current_balance",
    "computeUnitsBalance",
    "balance",
)
_RATE_KEYS = ("consumptionRateHourly", "consumption_rate_hourly", "rateHourly", "usageRateHourly")
_ASSIGNMENT_KEYS = ("assignmentsCount", "assignments_count", "activeAssignments", "active_assignments")


def _number(payload: Any, keys: tuple[str, ...], depth: int = 0) -> float | None:
    """Find the first numeric value for any key, peeking one level into dicts."""
    if not isinstance(payload, dict) or depth > 2:
        return None
    for key in keys:
        value = payload.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            if math.isfinite(value):
                return float(value)
        if isinstance(value, str):
            try:
                number = float(value)
            except ValueError:
                continue
            if math.isfinite(number):
                return number
    for value in payload.values():
        if isinstance(value, dict):
            found = _number(value, keys, depth + 1)
            if found is not None:
                return found
    return None


def extract_eligible_gpus(payload: Any) -> list[str] | None:
    """Extract normalized uppercase eligible GPU names when present on a subscription payload."""
    if not isinstance(payload, dict):
        return None
    raw_gpus = payload.get("eligibleGpus")
    if raw_gpus is None:
        raw_gpus = payload.get("eligible_gpus")
    if not isinstance(raw_gpus, list):
        return None
    result: list[str] = []
    for item in raw_gpus:
        if isinstance(item, str) and item.strip():
            code = item.strip().upper()
            if code not in result:
                result.append(code)
    return result


def normalize_subscription(payload: Any) -> dict[str, Any]:
    """Normalize tunnel and REST subscription payloads to one shape."""
    balance = _number(payload, _BALANCE_KEYS)
    rate = _number(payload, _RATE_KEYS)
    assignments = _number(payload, _ASSIGNMENT_KEYS)
    return {
        "balance": balance,
        "rate": rate,
        "assignments": int(assignments) if assignments is not None else None,
    }


def sampling_enabled() -> bool:
    if os.getenv("GPU_CCU_SAMPLING", "1") != "1":
        return False
    # Tests must never reach Google: the sampler is monkeypatched when exercised.
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    if os.getenv("STUDIO_OFFLINE_TEST") == "1":
        return False
    return True


_SAMPLE_RETRY_DELAYS = (0.5, 1.5)


def _is_retryable_sample_error(exc: Exception) -> bool:
    code = getattr(exc, "error_code", None)
    category = getattr(exc, "category", None)
    status = getattr(exc, "http_status", None)
    if code == "colab_rate_limited" or status == 429:
        return False
    if status is not None:
        return status in {500, 502, 503, 504}
    if category in {"network", "timeout", "upstream"}:
        return True
    return code in {
        "colab_network_error",
        "colab_upstream_unavailable",
        "colab_assign_timeout",
        "colab_invalid_response",
    }


def sample_account_balance(repo, owner_id: str, account_id: str | None, *, timeout: float = 8.0) -> dict | None:
    """Read one account’s live balance with short transient retries and classify failed attempts."""
    if not account_id or not owner_id:
        return None
    from .colab import GoogleColabProvider
    from .google import GoogleAuthStateError

    retry_delays = tuple(_SAMPLE_RETRY_DELAYS)
    total_attempts = 1 + len(retry_delays)
    last_code = None
    for attempt in range(total_attempts):
        provider = None
        try:
            provider = GoogleColabProvider(repo, owner_id, account_id=account_id, timeout=timeout)
            payload = provider.subscription()
            sample = normalize_subscription(payload)
            eligible_gpus = extract_eligible_gpus(payload)
            if sample["balance"] is None:
                return {"status": "transient_error", "error_code": "missing_balance", "at": time.time()}
            return {
                **sample,
                **({"eligible_gpus": eligible_gpus} if eligible_gpus is not None else {}),
                "status": "ok",
                "at": time.time(),
            }
        except Exception as exc:  # noqa: BLE001 - sampling is best-effort by contract
            code = getattr(exc, "error_code", None)
            category = getattr(exc, "category", None)
            status = getattr(exc, "http_status", None)
            timeout_kind = getattr(exc, "timeout_kind", None)
            phase = getattr(exc, "phase", None)
            elapsed_s = getattr(exc, "elapsed_seconds", None)
            cause = type(exc.__cause__).__name__ if exc.__cause__ is not None else None
            last_code = code
            log.warning(
                "ccu sample failed for account %s (attempt %d/%d): exc=%s cause=%s code=%s category=%s http_status=%s timeout_kind=%s phase=%s elapsed_s=%s",
                account_id[:8],
                attempt + 1,
                total_attempts,
                type(exc).__name__,
                cause,
                code,
                category,
                status,
                timeout_kind,
                phase,
                round(elapsed_s, 2) if isinstance(elapsed_s, (int, float)) else None,
            )
            auth_state = exc.auth_state if isinstance(exc, GoogleAuthStateError) else COLAB_AUTH_ERRORS.get(code)
            if auth_state:
                return {"status": "auth_invalid", "auth_state": auth_state, "error_code": code, "at": time.time()}
            if attempt < len(retry_delays) and _is_retryable_sample_error(exc):
                delay = float(retry_delays[attempt])
                if delay > 0:
                    time.sleep(delay)
                continue
            return {"status": "transient_error", "error_code": code, "at": time.time()}
        finally:
            if provider is not None:
                try:
                    provider.close()
                except Exception:  # noqa: BLE001
                    pass
    return {"status": "transient_error", "error_code": last_code, "at": time.time()}


_DEFAULT_SAMPLE_ACCOUNT_BALANCE = sample_account_balance


def _format_runtime_spec_label(spec: dict | None) -> str:
    if not isinstance(spec, dict) or not spec:
        return "未知规格"
    variant = str(spec.get("variant") or "").strip().upper()
    accel = str(spec.get("accelerator") or "NONE").strip().upper()
    shape = str(spec.get("shape") or "SHAPE_STANDARD").strip().upper()
    highmem = shape in {"SHAPE_HIGHMEM", "HIGH_RAM", "HIGHMEM"}
    if variant == "VARIANT_CPU" or (accel in {"", "NONE"} and variant != "VARIANT_TPU"):
        return "CPU HighMem" if highmem else "CPU"
    if variant == "VARIANT_TPU":
        return f"TPU {accel}" if accel and accel != "NONE" else "TPU"
    base = accel if accel and accel != "NONE" else "GPU"
    return f"{base} HighMem" if highmem else base


def inspect_account_runtimes(repo, owner_id: str, account_id: str | None, *, timeout: float = 8.0) -> list[dict] | None:
    """Best-effort read of live Colab runtime inventory (CLI + optional healthy REST) for orphan reconciliation."""
    if not account_id or not owner_id:
        return None
    from .account_health import account_credential, credential_state
    from .colab import ALLOCATION_CHANNEL_REST, GoogleColabProvider

    provider = None
    rest_provider = None
    primary_rows: list[dict] | None = None
    rest_rows: list[dict] | None = None
    try:
        provider = GoogleColabProvider(repo, owner_id, account_id=account_id, timeout=timeout)
        rows = provider.list_runtime_inventory()
        primary_rows = rows if isinstance(rows, list) else None
    except Exception as exc:  # noqa: BLE001 - best-effort secondary inventory probe
        log.warning(
            "ccu runtime inventory probe failed for account %s: exc=%s code=%s",
            str(account_id)[:8],
            type(exc).__name__,
            getattr(exc, "error_code", None),
        )
    finally:
        if provider is not None:
            try:
                provider.close()
            except Exception:  # noqa: BLE001
                pass

    has_healthy_rest = False
    try:
        if hasattr(repo, "list"):
            creds = repo.list("credentials", owner_id)
            rest_cred = account_credential({"id": account_id, "owner_id": owner_id}, "colab_rest", creds)
            has_healthy_rest = credential_state("colab_rest", rest_cred)[0] == "healthy"
    except Exception:  # noqa: BLE001
        has_healthy_rest = False

    if has_healthy_rest:
        try:
            rest_provider = GoogleColabProvider(
                repo,
                owner_id,
                account_id=account_id,
                allocation_channel=ALLOCATION_CHANNEL_REST,
                timeout=timeout,
            )
            r_rows = rest_provider.list_runtime_inventory()
            rest_rows = r_rows if isinstance(r_rows, list) else None
        except Exception as exc:  # noqa: BLE001 - best-effort read-only REST probe
            log.warning(
                "ccu rest runtime inventory probe failed for account %s: exc=%s code=%s",
                str(account_id)[:8],
                type(exc).__name__,
                getattr(exc, "error_code", None),
            )
        finally:
            if rest_provider is not None:
                try:
                    rest_provider.close()
                except Exception:  # noqa: BLE001
                    pass

    if primary_rows is None and rest_rows is None:
        return None
    merged: list[dict] = []
    if rest_rows:
        merged.extend(rest_rows)
    if primary_rows:
        merged.extend(primary_rows)
    return merged


_DEFAULT_INSPECT_ACCOUNT_RUNTIMES = inspect_account_runtimes


def active_lease_count(repo, owner_id: str, account_id: str | None, *, exclude_lease_id: str | None = None) -> int:
    if not account_id:
        return 0
    if hasattr(repo, "count_active"):
        return repo.count_active(
            "leases", owner_id, account_id, states=ACTIVE_LEASE_STATES, exclude_id=exclude_lease_id
        )
    total = 0
    for lease in repo.list("leases", owner_id):
        if lease.get("account_id") != account_id:
            continue
        if lease.get("state") not in ACTIVE_LEASE_STATES:
            continue
        if exclude_lease_id and lease.get("id") == exclude_lease_id:
            continue
        total += 1
    return total


def active_job_count(repo, owner_id: str, account_id: str | None) -> int:
    if not account_id:
        return 0
    if hasattr(repo, "count_active"):
        return repo.count_active("jobs", owner_id, account_id, exclude_states=TERMINAL_JOB_STATES)
    total = 0
    for job in repo.list("jobs", owner_id):
        if job.get("account_id") != account_id:
            continue
        if job.get("state") in TERMINAL_JOB_STATES:
            continue
        total += 1
    return total


def local_date(moment=None):
    return datetime.fromtimestamp(time.time() if moment is None else moment, ZoneInfo(settings.studio_timezone)).date().isoformat()


def begin_owner_transaction(session, owner):
    """Serialize lease creation, credential changes and quota reservations for one owner."""
    if session.get_bind().dialect.name == "sqlite":
        session.execute(text("BEGIN IMMEDIATE"))
    else:
        session.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"), {"key": f"studio-cu:{owner}"})


@contextmanager
def transaction(repo, owner):
    with repo.store.db_lock(), repo.store.Session.begin() as session:
        begin_owner_transaction(session, owner)
        yield session


def setting(session, key, values=None, owner=None):
    row = session.get(SettingRow, key)
    if values is not None:
        if row is None:
            row = SettingRow(id=key, owner_id=owner)
            session.add(row)
        row.data = values
    return dict(row.data or {}) if row else {}


def enabled_account(data):
    return (data.get("provider", "colab") in {"colab", "google"} and not data.get("is_mock")
            and data.get("enabled") is not False and not data.get("disabled") and not data.get("archived"))


def has_colab_credential(repo, owner, account_id, *, credentials: list[dict] | None = None) -> bool:
    if not account_id or not owner:
        return False
    account = repo.get("accounts", account_id, owner)
    if account and account.get("archived"):
        return False
    account = account or {"id": account_id, "owner_id": owner}
    rows = credentials if credentials is not None else repo.list("credentials", owner)
    return credential_state("colab", account_credential(account, "colab", rows))[0] == "healthy"


def accounts(repo, owner):
    return {
        row.get("account_id") or row["id"]: row
        for row in repo.list("accounts", owner)
        if enabled_account(row)
    }


def monitored_accounts(repo, owner):
    """Return enabled Colab accounts plus any disabled Colab account still holding active/reconciling GPU resources."""
    result = accounts(repo, owner)
    all_rows = {
        row.get("account_id") or row["id"]: row
        for row in repo.list("accounts", owner)
        if row.get("provider", "colab") in {"colab", "google"} and not row.get("is_mock")
    }
    missing = set(all_rows) - set(result)
    if not missing:
        return result
    active_ids: set[str] = set()
    with repo.store.db_lock(), repo.store.Session() as session:
        for inst in session.scalars(
            select(GpuInstanceRow).where(GpuInstanceRow.owner_id == owner, GpuInstanceRow.state != "deleted")
        ):
            aid = inst.account_id or (inst.data or {}).get("account_id")
            if aid in missing:
                active_ids.add(aid)
        for ls in session.scalars(
            select(GpuLeaseRow).where(GpuLeaseRow.owner_id == owner, GpuLeaseRow.state != "deleted")
        ):
            aid = ls.account_id or (ls.data or {}).get("account_id")
            if aid in missing:
                active_ids.add(aid)
        for seg in session.scalars(
            select(GpuInstanceUsageSegmentRow).where(
                GpuInstanceUsageSegmentRow.owner_id == owner,
                GpuInstanceUsageSegmentRow.state.in_(("open", "reconciling")),
            )
        ):
            if seg.account_id in missing:
                active_ids.add(seg.account_id)
    for aid in active_ids:
        result[aid] = all_rows[aid]
    return result


def _snapshot_key(owner, account):
    return "ccu:" + uuid.uuid5(uuid.NAMESPACE_URL, f"{owner}:{account}").hex


def instance_live_rate(session, owner, account, instance_id):
    if account and instance_id:
        snapshot = setting(session, _snapshot_key(owner, account))
        if (not snapshot.get("error") and snapshot.get("active_instance_ids") == [instance_id]
                and (snapshot.get("assignments") or 0) <= 1):
            return snapshot.get("rate_hourly")
    return None


def snapshots(repo, owner):
    directory = monitored_accounts(repo, owner)
    creds = repo.list("credentials", owner) if directory else []
    for row in repo.list("accounts", owner):
        if not row.get("archived") and row.get("colab_auth_state") in UNHEALTHY:
            directory.setdefault(row.get("account_id") or row["id"], row)
    real_mode = sample_account_balance is _DEFAULT_SAMPLE_ACCOUNT_BALANCE
    with repo.store.db_lock(), repo.store.Session() as session:
        result = {}
        for key, row in directory.items():
            saved = setting(session, _snapshot_key(owner, key))
            if row.get("archived"):
                continue
            state, reason = credential_state("colab", account_credential(row, "colab", creds))
            colab_connected = state == "healthy"
            merged = {
                "alias": row.get("alias"),
                "balance": None,
                "rate_hourly": None,
                "error": None,
                **saved,
                "colab_connected": colab_connected,
                "colab_auth_state": state,
                "colab_auth_subreason": reason,
                "balance_stale": state in UNHEALTHY and saved.get("balance") is not None,
                "account_enabled": enabled_account(row),
            }
            # Suppress legacy stale sample_failed errors on accounts that never had Colab authorized.
            if real_mode and state == "not_connected" and merged.get("sampled_at") is None:
                merged["error"] = None
            if not real_mode:
                merged["sample_injected"] = True
            result[key] = merged
        return result


def execution_finished(job, now):
    start = job.get("execution_started_at")
    if start is None or job.get("execution_ended_at") is not None:
        return {}
    return {"execution_ended_at": now, "execution_seconds": max(0, now - start)}


def _segments(session, owner, account=None, states=None):
    model = GpuInstanceUsageSegmentRow
    query = select(model).where(model.owner_id == owner, model.state.in_(states or ("open", "reconciling", "closed")))
    if account is not None:
        query = query.where(model.account_id == account)
    return [row for row in session.scalars(query) if (row.data or {}).get("session_kind")]


def _session_id(owner, instance_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"colab-gpu-usage:{owner}:{instance_id}:instance-lifetime:{instance_id}"))


def _kind(instance, job):
    snapshot = job.get("snapshot") or {}
    if instance.get("native_comfy") or snapshot.get("native_comfy"):
        return "native_comfy"
    job_kind = job.get("job_kind")
    if job_kind == "lora_train" or snapshot.get("lora_train") is True or job.get("workflow_key") == "tool/lora-train":
        return "lora_train"
    if job_kind == "fizgig_native" or snapshot.get("fizgig_native") is True or job.get("workflow_key") == "tool/fizgig-native":
        return "fizgig_native"
    if instance.get("instance_pool") == "training" or job.get("instance_pool") == "training":
        return "fizgig_native" if instance.get("active_mode") == "native_webui" else "lora_train"
    if job_kind == "dataset_caption":
        return "dataset_caption"
    if instance.get("model_transfer") or job.get("model_transfer"):
        return "model_transfer"
    if job.get("prep"):
        return "prep"
    if snapshot.get("system_smoke") or snapshot.get("workflow_smoke") or job.get("workflow_smoke") or job.get("smoke") or job.get("smoke_test_kind") or "smoke" in str(job.get("workflow_key", "")):
        return "smoke"
    policy = job.get("execution_policy") or {}
    if job.get("creation_fingerprint") or (policy.get("lifecycle") or policy.get("mode") or instance.get("retention_mode")) in {"smart", "retain", "batch"}:
        return "smart_reuse"
    return "single_job"


def _refresh(session, row, now, **patch):
    data = {**row.data, **patch}
    end = data.get("ended_at")
    elapsed = max(0.0, (now if end is None else end) - data["started_at"])
    rate = data.get("unit_rate")
    actual = data["actual_cu"]
    jobs = {j["job_id"]: j for j in data.get("jobs", [])}
    current = {}
    for job in session.scalars(select(GpuJobRow).where(
        GpuJobRow.owner_id == row.owner_id, GpuJobRow.instance_id == row.instance_id,
    ).order_by(GpuJobRow.created_at, GpuJobRow.id).with_for_update()):
        details = job.data or {}
        if details.get("cu_accounting_mode") == "native_session_reference":
            jobs.pop(job.id, None)
            continue
        if details.get("domain_transfer") or (details.get("snapshot") or {}).get("domain_transfer"):
            continue
        start = details.get("execution_started_at")
        seconds = details.get("execution_seconds")
        if seconds is None and start is not None:
            seconds = max(0, (now if end is None else end) - start)
        jobs[job.id] = {"job_id": job.id, "workflow_key": details.get("workflow_key"),
                        "state": job.state, "execution_seconds": seconds or 0}
        current[job.id] = job
    if data["session_kind"] == "single_job" and len(jobs) > 1:
        data["session_kind"] = "smart_reuse"
    total = max(elapsed, sum(job["execution_seconds"] for job in jobs.values()))
    remainder = round(actual * 1_000_000)
    for item in jobs.values():
        proportional = data["session_kind"] in {"smart_reuse", "multi_domain"}
        units = round(actual * item["execution_seconds"] / total * 1_000_000) if proportional and total else (
            remainder if not proportional and item["job_id"] == data.get("job_id") else 0
        )
        units = min(units, remainder)
        remainder -= units
        item["actual_cu"] = units / 1_000_000
        job = current.get(item["job_id"])
        if job is not None:
            job_details = {**job.data, "actual_units": item["actual_cu"], "ccu_source": "google_balance_ledger",
                           "ccu_attribution": data.get("attribution")}
            if data.get("ccu_after") is not None:
                job_details.update(ccu_after=data["ccu_after"], ccu_after_at=data["ccu_after_at"])
            if job_details != job.data:
                job.data = job_details
                job.version += 1
    data.update(elapsed_minutes=elapsed / 60, duration_minutes=elapsed / 60,
                estimated_cu=round(elapsed / 60 * rate, 6) if rate is not None else None,
                actual_units=actual, idle_cu=remainder / 1_000_000, jobs=list(jobs.values()))
    data["estimated_units"] = data["estimated_cu"]
    row.data = data


def _should_notify_instance_bill(session, row, data: dict) -> bool:
    try:
        actual_cu = float(data.get("actual_cu") or 0.0)
    except (TypeError, ValueError):
        actual_cu = 0.0
    if actual_cu > 0.0:
        return True
    jobs = data.get("jobs") or []
    if any(float(item.get("execution_seconds") or 0.0) > 0.0 for item in jobs if isinstance(item, dict)):
        return True
    job_id = data.get("job_id")
    if isinstance(job_id, str) and job_id:
        job = session.get(GpuJobRow, job_id)
        if job is not None and job.owner_id == row.owner_id:
            jdata = job.data or {}
            if jdata.get("allocation_confirmed_ready") is not True and jdata.get("execution_started_at") is None:
                inst = session.get(GpuInstanceRow, row.instance_id) if row.instance_id else None
                if inst is None or not (inst.data or {}).get("native_ready"):
                    return False
    return True


def _seal(session, rows, now, *, all_pending=False):
    from app import telegram_notify

    sealed_owners: set[str] = set()
    for row in rows:
        if row.state == "reconciling" and (all_pending or row.data["reconcile_until"] <= now):
            row.state = "closed"
            _refresh(session, row, now)
            if row.owner_id:
                sealed_owners.add(row.owner_id)
            data = row.data or {}
            if not _should_notify_instance_bill(session, row, data):
                continue
            snap = setting(session, _snapshot_key(row.owner_id, row.account_id)) if row.owner_id and row.account_id else {}
            remaining_bal = data.get("ccu_after") if data.get("ccu_after") is not None else snap.get("balance")
            telegram_notify.notify_instance_bill_in_tx(
                session,
                row.owner_id,
                instance_id=str(row.instance_id or ""),
                account_id=row.account_id,
                gpu_label=data.get("gpu_label"),
                session_kind=data.get("session_kind"),
                duration_minutes=data.get("duration_minutes"),
                actual_cu=data.get("actual_cu"),
                estimated_cu=data.get("estimated_cu"),
                remaining_balance=remaining_bal,
                now=now,
            )
    if sealed_owners:
        session.flush()
        for sealed_owner in sealed_owners:
            refresh_dynamic_rates_in_tx(session, sealed_owner, now=now)


def _open_session(session, instance, job, lease, started_at):
    data = instance.data or {}
    account = instance.account_id
    if (
        data.get("provider") != "colab"
        or not account
        or not lease_has_confirmed_runtime(lease)
        or lease.get("account_id") != account
    ):
        return None
    key = _session_id(instance.owner_id, instance.id)
    row = session.get(GpuInstanceUsageSegmentRow, key)
    if row is not None and row.data.get("session_kind"):
        return row
    raw_spec = data.get("runtime_spec_reported") or lease.get("selected_spec") or data.get("runtime_spec_requested")
    try:
        spec = spec_key(raw_spec)
    except ValueError:
        spec = (raw_spec.get("key") or raw_spec) if isinstance(raw_spec, dict) else {}
    dyn_rates = dynamic_rate_map(None, instance.owner_id, session=session, now=started_at)
    rate = minute_rate(spec, dynamic_rates=dyn_rates)
    if instance.state != "deleted":
        instance.data = {**data, "unit_rate": rate}
        instance.version += 1
    if row is None:
        row = GpuInstanceUsageSegmentRow(id=key, owner_id=instance.owner_id, project_id=instance.project_id,
                                         instance_id=instance.id, account_id=account)
        session.add(row)
    row.state = "open"
    row.data = {
        "segment_key": f"instance-lifetime:{instance.id}", "session_kind": _kind(data, job),
        "job_id": job.get("id") or lease.get("owner_job_id"), "started_at": started_at, "local_date": local_date(started_at),
        "spec_key": spec, "gpu_label": gpu_label(spec), "unit_rate": rate, "ccu_before": job.get("ccu_before"),
        "actual_cu": 0.0, "estimated_cu": 0.0 if rate is not None else None, "jobs": [], "idle_cu": 0.0,
    }
    return row


def open_instance_session(repo, job, lease, now):
    instance_id = lease.get("instance_id") or job.get("instance_id")
    if (
        lease.get("provider") != "colab"
        or not instance_id
        or not lease.get("account_id")
        or not lease_has_confirmed_runtime(lease)
    ):
        return
    owner, account = lease["owner_id"], lease["account_id"]
    with transaction(repo, owner) as session:
        instance = session.get(GpuInstanceRow, instance_id, with_for_update=True)
        if not instance or instance.owner_id != owner or instance.state == "deleted":
            return
        row = _open_session(session, instance, job, lease, now)
        if row is not None and row in session.new:
            _seal(session, _segments(session, owner, account, ("reconciling",)), now, all_pending=True)


def record_domain_transfer_in_tx(
    session,
    owner_id: str,
    instance_id: str,
    *,
    from_pool: str,
    to_pool: str,
    at: float,
) -> bool:
    """Mark an open instance-lifetime CU segment as multi_domain and append transfer timeline."""
    if not owner_id or not instance_id:
        return False
    row = session.get(GpuInstanceUsageSegmentRow, _session_id(owner_id, instance_id))
    if row is None or row.owner_id != owner_id or row.state != "open" or not (row.data or {}).get("session_kind"):
        return False
    transfers = list((row.data or {}).get("domain_transfers") or [])
    transfers.append({"at": float(at), "from_pool": from_pool, "to_pool": to_pool})
    _refresh(session, row, float(at), session_kind="multi_domain", domain_transfers=transfers)
    return True


def gpu_label(spec):
    accel = str(spec.get("accelerator") or "").upper()
    if accel == "T4" and "HIGHMEM" in str(spec.get("shape") or "").upper():
        return "T4 HIGHMEM"
    if accel in {"NONE", "CPU"} or spec.get("variant") in {"CPU", "VARIANT_CPU"}:
        return "CPU"
    return accel or "未知规格"


def instance_allocated_cu_in_tx(
    session,
    owner: str,
    instance_id: str | None,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Return this instance's prorated actual CU plus unsettled-duration dynamic-rate interpolation.

    Only considers this instance's own ``instance-lifetime:{instance_id}`` segment, so
    concurrent workloads on other VMs of the same Colab account (e.g. Native ComfyUI)
    never contaminate the training workload's CU reading.
    """
    moment = float(time.time() if now is None else now)
    if not owner or not instance_id:
        return {
            "total_cu": 0.0,
            "actual_cu": 0.0,
            "unsettled_estimated_cu": 0.0,
            "unit_rate": None,
            "segment_exists": False,
        }
    row = session.get(GpuInstanceUsageSegmentRow, _session_id(owner, instance_id))
    if row is None or row.owner_id != owner or not (row.data or {}).get("session_kind"):
        return {
            "total_cu": 0.0,
            "actual_cu": 0.0,
            "unsettled_estimated_cu": 0.0,
            "unit_rate": None,
            "segment_exists": False,
        }
    data = row.data or {}
    actual_cu = max(0.0, float(data.get("actual_cu") or 0.0))
    unit_rate = data.get("unit_rate")
    if unit_rate is None and data.get("spec_key"):
        dyn_rates = dynamic_rate_map(None, owner, session=session, now=moment)
        unit_rate = minute_rate(data.get("spec_key"), dynamic_rates=dyn_rates)
    rate_val = float(unit_rate) if isinstance(unit_rate, (int, float)) and not isinstance(unit_rate, bool) and float(unit_rate) > 0 else None

    unsettled_estimated_cu = 0.0
    if row.state == "open" and rate_val is not None:
        started_at = float(data.get("started_at") or moment)
        snap = setting(session, _snapshot_key(owner, row.account_id)) if row.account_id else {}
        settled_anchor = started_at
        if actual_cu > 0.0:
            raw_changed = snap.get("last_balance_changed_at") or snap.get("sampled_at")
            if isinstance(raw_changed, (int, float)) and not isinstance(raw_changed, bool):
                settled_anchor = max(started_at, float(raw_changed))
        unsettled_seconds = max(0.0, moment - settled_anchor)
        unsettled_estimated_cu = round((unsettled_seconds / 60.0) * rate_val, 6)

    total_cu = round(actual_cu + unsettled_estimated_cu, 6)
    return {
        "total_cu": total_cu,
        "actual_cu": round(actual_cu, 6),
        "unsettled_estimated_cu": unsettled_estimated_cu,
        "unit_rate": rate_val,
        "segment_exists": True,
    }


def instance_allocated_cu(
    repo,
    owner: str,
    instance_id: str | None,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    with repo.store.db_lock(), repo.store.Session() as session:
        return instance_allocated_cu_in_tx(session, owner, instance_id, now=now)


def workload_incremental_cu_in_tx(
    session,
    owner: str,
    instance_id: str | None,
    *,
    cu_baseline_at_start: float = 0.0,
    max_cu_budget: float | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Compute incremental CU spent by a single workload on a (possibly hot-reused) VM.

    ``incremental_cu = max(0.0, current_instance_allocated_cu - cu_baseline_at_start)``
    """
    snap = instance_allocated_cu_in_tx(session, owner, instance_id, now=now)
    try:
        baseline = max(0.0, float(cu_baseline_at_start or 0.0))
    except (TypeError, ValueError):
        baseline = 0.0
    incremental_cu = round(max(0.0, float(snap["total_cu"]) - baseline), 6)
    budget = float(max_cu_budget) if isinstance(max_cu_budget, (int, float)) and not isinstance(max_cu_budget, bool) else None
    budget_exceeded = bool(budget is not None and budget >= 0.0 and incremental_cu >= budget)
    return {
        "total_instance_cu": snap["total_cu"],
        "cu_baseline_at_start": round(baseline, 6),
        "incremental_cu": incremental_cu,
        "actual_cu": snap["actual_cu"],
        "unsettled_estimated_cu": snap["unsettled_estimated_cu"],
        "unit_rate": snap["unit_rate"],
        "max_cu_budget": budget,
        "budget_exceeded": budget_exceeded,
    }


def workload_incremental_cu(
    repo,
    owner: str,
    instance_id: str | None,
    *,
    cu_baseline_at_start: float = 0.0,
    max_cu_budget: float | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    with repo.store.db_lock(), repo.store.Session() as session:
        return workload_incremental_cu_in_tx(
            session,
            owner,
            instance_id,
            cu_baseline_at_start=cu_baseline_at_start,
            max_cu_budget=max_cu_budget,
            now=now,
        )


def close_instance_session(repo, owner, instance_id, ended_at, reason, *, session=None):
    """Start reconciliation in the deletion transaction when one is available."""
    if not instance_id:
        return None
    if session is None:
        with transaction(repo, owner) as current:
            account = close_instance_session(repo, owner, instance_id, ended_at, reason, session=current)
        if account:
            sample_and_record(repo, owner, account, "delete_after")
        return None

    row = session.get(GpuInstanceUsageSegmentRow, _session_id(owner, instance_id))
    if row is None or not row.data.get("session_kind"):
        # Create missing sessions for confirmed runtimes that predate the ledger.
        instance = session.get(GpuInstanceRow, instance_id)
        if not instance or instance.owner_id != owner:
            return None
        lease_id = instance.data.get("lease_id")
        lease = session.get(GpuLeaseRow, lease_id) if lease_id else None
        if not lease or lease.owner_id != owner or lease.instance_id != instance.id:
            return None
        job_id = lease.data.get("owner_job_id")
        job = session.get(GpuJobRow, job_id) if job_id else None
        details = {**job.data, "id": job.id} if job and job.owner_id == owner else {}
        start = details.get("started_epoch") or lease.data.get("create_started") or instance.data.get("allocation_requested_at")
        if start is not None:
            row = _open_session(session, instance, details, lease.data, start)
    if row is None or row.state != "open":
        return None
    row.state = "reconciling"
    _refresh(session, row, ended_at, ended_at=ended_at, reconcile_until=ended_at + 120, close_reason=reason)
    return row.account_id


@contextmanager
def _sample_lock(repo, owner, account, source):
    identity = f"studio-ccu:{owner}:{account}"
    deadline = time.monotonic() + (0 if source == "tick" else 28)
    while True:
        with repo.store.upload_lock(identity) as acquired:
            if acquired:
                yield True
                return
        if time.monotonic() >= deadline:
            yield False
            return
        time.sleep(0.05)


def sample_and_record(repo, owner, account, source, *, sampler=None, now=None):
    if not account or (sampler is None and not sampling_enabled()):
        return None
    real_sampler = sampler is None and sample_account_balance is _DEFAULT_SAMPLE_ACCOUNT_BALANCE
    if real_sampler:
        # Never query Colab CU balance for Drive-only or unlinked accounts (manual or tick).
        if not has_colab_credential(repo, owner, account):
            return None
        if (
            source == "tick"
            and os.getenv("NATIVE_FAST_CONTROL_PLANE", "1").strip().lower() not in {"0", "false", "off", "no"}
        ):
            check_now = time.time() if now is None else float(now)
            with repo.store.db_lock(), repo.store.Session() as session:
                prev = setting(session, _snapshot_key(owner, account))
                guard_limits = setting(session, f"cu-guard:{owner}")
            floor_cu = guard_limits.get("min_balance_cu")
            prev_bal = prev.get("balance")
            at_or_below_floor = floor_cu is not None and prev_bal is not None and float(prev_bal) <= float(floor_cu)
            if (
                prev.get("error") == "sample_failed"
                and not at_or_below_floor
                and check_now - float(prev.get("attempted_at") or 0) < 300
                and active_job_count(repo, owner, account) == 0
                and active_lease_count(repo, owner, account) == 0
            ):
                return None
    with _sample_lock(repo, owner, account, source) as acquired:
        if not acquired:
            return None
        try:
            sample = (sampler or sample_account_balance)(repo, owner, account) or {}
        except Exception:
            sample = {}
        if sample.get("status") == "auth_invalid":
            return None
        moment = now if now is not None else sample.get("at", time.time())
        balance = _number(sample, ("balance",))
        with transaction(repo, owner) as session:
            key = _snapshot_key(owner, account)
            previous = setting(session, key)
            if previous.get("error") in UNHEALTHY:
                return None
            if balance is None:
                failures = int(previous.get("consecutive_failures") or 0) + 1
                setting(
                    session,
                    key,
                    {**previous, "error": "sample_failed", "attempted_at": moment, "consecutive_failures": failures},
                    owner,
                )
                if failures >= 3:
                    from app import telegram_notify

                    acct_row = session.get(GpuAccountRow, account)
                    acct_alias = (acct_row.data or {}).get("alias") if acct_row and acct_row.owner_id == owner else None
                    telegram_notify.notify_cu_sample_failed_in_tx(
                        session,
                        owner,
                        account_id=account,
                        account_label=acct_alias or account,
                        consecutive_failures=failures,
                        now=moment,
                    )
                return None
            if moment < (previous.get("sampled_at") or 0):
                return previous
            rows = _segments(session, owner, account, ("open", "reconciling"))
            _seal(session, rows, moment)
            opened = [row for row in rows if row.state == "open"]
            pending = [row for row in rows if row.state == "reconciling"]
            candidates = opened or pending
            before = previous.get("balance")
            raw_drop = round(max(0.0, before - balance), 6) if before is not None else 0.0
            curr_rate_hourly = _number(sample, ("rate_hourly", "rate"))
            curr_assignments = _number(sample, ("assignments",))
            prev_rate_hourly = _number(previous, ("rate_hourly", "rate"))
            prev_changed_at = previous.get("last_balance_changed_at")
            if prev_changed_at is None:
                prev_changed_at = previous.get("sampled_at")
            is_idle = (
                not opened
                and not pending
                and (curr_assignments or 0) <= 0
                and (curr_rate_hourly or 0.0) <= 0.0
            )
            last_balance_changed_at = (
                moment if (before is None or balance != before or is_idle) else prev_changed_at
            )
            sole_live_rate = (
                curr_rate_hourly
                if len(opened) == 1 and (curr_assignments or 0) <= 1
                else None
            )
            has_external_assignment = bool(opened) and (curr_assignments or 0) > len(opened)
            dyn_rates = dynamic_rate_map(None, owner, session=session, now=moment) if candidates else {}
            rates = [
                minute_rate(row.data.get("spec_key"), live_rate_hourly=sole_live_rate, dynamic_rates=dyn_rates)
                if row.state == "open"
                else row.data.get("unit_rate")
                for row in candidates
            ]
            delta = raw_drop
            anomalous_drop = 0.0
            anomaly_detected = False
            if before is not None and raw_drop > 0.0:
                dt_raw = max(0.0, float(moment) - float(prev_changed_at)) if prev_changed_at is not None else 0.0
                prev_was_idle = (prev_rate_hourly or 0.0) <= 0.0 and (_number(previous, ("assignments",)) or 0) <= 0
                if prev_was_idle and prev_changed_at is not None:
                    if opened:
                        earliest_open_bound = min(
                            (float(r.data.get("started_at")) for r in opened if r.data.get("started_at") is not None),
                            default=None,
                        )
                        if earliest_open_bound is not None:
                            dt_raw = max(0.0, float(moment) - max(float(prev_changed_at), earliest_open_bound))
                    elif pending:
                        earliest_pending_bound = min(
                            (float(r.data.get("started_at")) for r in pending if r.data.get("started_at") is not None),
                            default=None,
                        )
                        if earliest_pending_bound is not None:
                            dt_raw = max(0.0, float(moment) - max(float(prev_changed_at), earliest_pending_bound))
                dt_bound = max(dt_raw, BALANCE_DROP_MIN_WINDOW_SECONDS)
                candidate_hourly = sum((r or 0.0) * 60.0 for r in rates)
                live_hourly_candidates = [
                    r for r in (prev_rate_hourly, curr_rate_hourly) if r is not None and r > 0.0
                ]
                ref_hourly = max([candidate_hourly, *live_hourly_candidates], default=0.0)
                max_plausible = (
                    ref_hourly * (dt_bound / 3600.0) * BALANCE_DROP_RATE_MULTIPLIER
                    + BALANCE_DROP_ABS_BUFFER_CU
                )
                if raw_drop > max_plausible:
                    anomaly_detected = True
                    # Plan B: backfill expected normal spend for this interval and isolate the anomalous drop.
                    window_start = float(prev_changed_at) if prev_changed_at is not None else float(moment)
                    if opened:
                        backfill_hourly = (
                            curr_rate_hourly
                            if curr_rate_hourly is not None and curr_rate_hourly > 0.0
                            else (
                                prev_rate_hourly
                                if prev_rate_hourly is not None and prev_rate_hourly > 0.0
                                else candidate_hourly
                            )
                        )
                        earliest_open = min(
                            (float(r.data.get("started_at")) for r in opened if r.data.get("started_at") is not None),
                            default=window_start,
                        )
                        eff_dt = max(0.0, float(moment) - max(window_start, earliest_open))
                        est_spend = backfill_hourly * (eff_dt / 3600.0) if backfill_hourly > 0.0 and eff_dt > 0.0 else 0.0
                    elif pending:
                        est_spend = 0.0
                        for idx, prow in enumerate(pending):
                            prate = rates[idx] or 0.0
                            if prate <= 0.0:
                                continue
                            seg_start = float(prow.data.get("started_at") or window_start)
                            seg_end = float(prow.data.get("ended_at") or moment)
                            overlap_sec = max(0.0, min(seg_end, float(moment)) - max(seg_start, window_start))
                            est_spend += prate * (overlap_sec / 60.0)
                    else:
                        est_spend = 0.0
                    delta = round(min(raw_drop, max(0.0, est_spend)), 6)
                    anomalous_drop = round(max(0.0, raw_drop - delta), 6)
                    log.warning(
                        "ccu balance drop anomaly for account %s: raw_drop=%.4f max_plausible=%.4f "
                        "backfill=%.4f anomalous_drop=%.4f dt=%.1fs",
                        str(account)[:8],
                        raw_drop,
                        max_plausible,
                        delta,
                        anomalous_drop,
                        dt_raw,
                    )
            event = (
                "baseline"
                if before is None
                else "adjustment"
                if anomaly_detected
                else "spend"
                if balance < before
                else "topup"
                if balance > before
                else "snapshot"
            )
            sampled_gpus = sample.get("eligible_gpus")
            if isinstance(sampled_gpus, list):
                normalized_gpus: list[str] | None = []
                for item in sampled_gpus:
                    if isinstance(item, str) and item.strip():
                        code = item.strip().upper()
                        if code not in normalized_gpus:
                            normalized_gpus.append(code)
            else:
                prev_gpus = previous.get("eligible_gpus")
                normalized_gpus = list(prev_gpus) if isinstance(prev_gpus, list) else None
            snapshot = {
                "sampled_at": moment,
                "last_balance_changed_at": last_balance_changed_at,
                "balance": balance,
                "rate_hourly": curr_rate_hourly,
                "assignments": curr_assignments,
                "error": None,
                "consecutive_failures": 0,
                "active_instance_ids": sorted(row.instance_id for row in opened),
                "reconciling_instance_ids": sorted(row.instance_id for row in pending),
                **({"eligible_gpus": normalized_gpus} if normalized_gpus is not None else {}),
            }
            if isinstance(sampled_gpus, list) and normalized_gpus is not None:
                acct_row = session.get(GpuAccountRow, account)
                if acct_row is not None and acct_row.owner_id == owner:
                    acct_data = dict(acct_row.data or {})
                    if (
                        acct_data.get("eligible_gpus") != normalized_gpus
                        or acct_data.get("eligible_gpus_checked_at") is None
                    ):
                        from app.db import utcnow

                        acct_data["eligible_gpus"] = normalized_gpus
                        acct_data["eligible_gpus_checked_at"] = moment
                        acct_row.data = acct_data
                        acct_row.version = (acct_row.version or 0) + 1
                        acct_row.updated_at = utcnow()
            last_written = previous.get("last_written")
            changed = any(snapshot[k] != previous.get(k) for k in ("active_instance_ids", "reconciling_instance_ids", "assignments"))
            if event != "snapshot" or changed or last_written is None or moment - last_written >= 600:
                ledger_data = {**snapshot, "prev_balance": before, "delta_spent": delta, "source": source}
                if anomaly_detected:
                    ledger_data.update(
                        raw_delta=raw_drop,
                        anomalous_drop=anomalous_drop,
                        anomaly_reason="balance_drop_exceeds_plausible_spend",
                    )
                session.add(GpuCcuLedgerRow(
                    id=uuid.uuid4().hex, owner_id=owner, account_id=account, local_date=local_date(moment), state=event,
                    data=ledger_data,
                ))
                last_written = moment
            setting(session, key, {**snapshot, "last_written": last_written}, owner)
            if opened:
                for row in pending:
                    _refresh(session, row, moment, ccu_after=balance, ccu_after_at=moment)
            weights = [rate or 0 for rate in rates]
            total = sum(weights)
            remaining = round(delta * 1_000_000)
            for index, row in enumerate(candidates):
                part = remaining if index == len(candidates) - 1 else min(remaining, round(
                    delta * 1_000_000 * (weights[index] / total if total else 1 / len(candidates)),
                ))
                remaining -= part
                patch: dict[str, Any] = {"unit_rate": rates[index]}
                if row.state == "reconciling":
                    patch.update(ccu_after=balance, ccu_after_at=moment)
                if row.state == "open" and sole_live_rate is not None and sole_live_rate > 0.0:
                    prev_live_samples = int(row.data.get("live_rate_samples") or 0)
                    prev_live_sum = float(row.data.get("live_rate_hourly_sum") or 0.0)
                    new_live_samples = prev_live_samples + 1
                    new_live_sum = round(prev_live_sum + float(sole_live_rate), 6)
                    patch.update(
                        live_rate_samples=new_live_samples,
                        live_rate_hourly_sum=new_live_sum,
                        live_rate_hourly_avg=round(new_live_sum / new_live_samples, 6),
                    )
                if has_external_assignment and row.state == "open":
                    patch["had_external_assignment"] = True
                if anomaly_detected:
                    patch.update(
                        has_balance_anomaly=True,
                        anomaly_drop_cu=round(float(row.data.get("anomaly_drop_cu") or 0.0) + anomalous_drop, 6),
                        anomaly_backfill_cu=round(float(row.data.get("anomaly_backfill_cu") or 0.0) + part / 1_000_000, 6),
                        anomaly_events=int(row.data.get("anomaly_events") or 0) + 1,
                    )
                if part:
                    was_prorated = bool(row.data.get("had_prorated")) or row.data.get("attribution") == "prorated"
                    is_prorated = len(candidates) > 1 or was_prorated
                    patch.update(
                        actual_cu=round(row.data["actual_cu"] + part / 1_000_000, 6),
                        attribution="prorated" if is_prorated else "exclusive",
                    )
                    if is_prorated:
                        patch["had_prorated"] = True
                _refresh(session, row, moment, **patch)
            return snapshot


def _extract_lease_identifiers(lease: dict) -> dict[str, Any]:
    from .colab import proxy_host_hash as _proxy_host_hash

    tunnel_endpoint = lease.get("tunnel_endpoint")
    if not isinstance(tunnel_endpoint, str) or not tunnel_endpoint:
        tunnel_endpoint = None
    tunnel_nbh = lease.get("tunnel_nbh")
    if not isinstance(tunnel_nbh, str) or not tunnel_nbh:
        assign_params = lease.get("tunnel_assign_params")
        tunnel_nbh = assign_params.get("nbh") if isinstance(assign_params, dict) and isinstance(assign_params.get("nbh"), str) and assign_params.get("nbh") else None
    handle = lease.get("handle") if isinstance(lease.get("handle"), dict) else {}
    runtime_name = handle.get("runtime_name") if isinstance(handle.get("runtime_name"), str) and handle.get("runtime_name") else None
    runtime_id = lease.get("runtime_id") if isinstance(lease.get("runtime_id"), str) and lease.get("runtime_id") else None
    if not runtime_id and isinstance(handle.get("runtime_id"), str) and handle.get("runtime_id"):
        runtime_id = handle.get("runtime_id")
    is_tunnel = bool(tunnel_endpoint or tunnel_nbh or lease.get("tunnel_assign_params"))
    if lease.get("allocation_channel") == "colab_rest":
        is_tunnel = False
    raw_ph = lease.get("proxy_host_hash")
    ph = raw_ph.strip().lower() if isinstance(raw_ph, str) and raw_ph.strip() else _proxy_host_hash(lease.get("proxy_url"))
    return {
        "tunnel_endpoint": tunnel_endpoint,
        "tunnel_nbh": tunnel_nbh,
        "rest_runtime_name": None if is_tunnel else runtime_name,
        "rest_runtime_id": None if is_tunnel else runtime_id,
        "proxy_host_hash": ph,
        "meta": {
            "lease_id": lease.get("id"),
            "instance_id": lease.get("instance_id"),
            "job_id": lease.get("owner_job_id"),
        },
    }


def _build_local_inventory(all_leases: list[dict], all_jobs: list[dict], account_id: str) -> dict[str, Any]:
    active_leases: list[dict] = []
    historical_leases: list[dict] = []
    for lease in all_leases:
        if lease.get("account_id") != account_id or lease.get("provider") == "mock":
            continue
        if lease.get("state") in ACTIVE_LEASE_STATES:
            active_leases.append(lease)
        else:
            historical_leases.append(lease)

    active_tunnel_endpoints: set[str] = set()
    active_tunnel_nbhs: set[str] = set()
    active_rest_names: set[str] = set()
    active_rest_ids: set[str] = set()
    active_proxy_host_hashes: set[str] = set()
    lease_job_ids: set[str] = set()
    lease_ids: set[str] = set()
    lease_instance_ids: set[str] = set()
    has_transitional_lease = False

    for lease in active_leases:
        if lease.get("id"):
            lease_ids.add(str(lease["id"]))
        if lease.get("owner_job_id"):
            lease_job_ids.add(str(lease["owner_job_id"]))
        if lease.get("instance_id"):
            lease_instance_ids.add(str(lease["instance_id"]))
        if lease.get("state") in TRANSITIONAL_LEASE_STATES or not lease_has_confirmed_runtime(lease):
            has_transitional_lease = True
        ids = _extract_lease_identifiers(lease)
        if ids["tunnel_endpoint"]:
            active_tunnel_endpoints.add(ids["tunnel_endpoint"])
        if ids["tunnel_nbh"]:
            active_tunnel_nbhs.add(ids["tunnel_nbh"])
        if ids["rest_runtime_name"]:
            active_rest_names.add(ids["rest_runtime_name"])
        if ids["rest_runtime_id"]:
            active_rest_ids.add(ids["rest_runtime_id"])
        if ids["proxy_host_hash"]:
            active_proxy_host_hashes.add(ids["proxy_host_hash"])

    hist_tunnel_endpoints: dict[str, dict] = {}
    hist_tunnel_nbhs: dict[str, dict] = {}
    hist_rest_names: dict[str, dict] = {}
    hist_rest_ids: dict[str, dict] = {}
    hist_proxy_host_hashes: dict[str, dict] = {}
    for lease in historical_leases:
        ids = _extract_lease_identifiers(lease)
        meta = ids["meta"]
        if ids["tunnel_endpoint"]:
            hist_tunnel_endpoints[ids["tunnel_endpoint"]] = meta
        if ids["tunnel_nbh"]:
            hist_tunnel_nbhs[ids["tunnel_nbh"]] = meta
        if ids["rest_runtime_name"]:
            hist_rest_names[ids["rest_runtime_name"]] = meta
        if ids["rest_runtime_id"]:
            hist_rest_ids[ids["rest_runtime_id"]] = meta
        if ids["proxy_host_hash"]:
            hist_proxy_host_hashes[ids["proxy_host_hash"]] = meta

    active_jobs_all = 0
    unleased_runtime_jobs = 0
    for job in all_jobs:
        if job.get("account_id") != account_id or job.get("provider") == "mock":
            continue
        state = job.get("state")
        if state in TERMINAL_JOB_STATES:
            continue
        active_jobs_all += 1
        if state in PRE_ALLOCATION_JOB_STATES:
            continue
        jid = str(job.get("id") or "")
        jlid = str(job.get("lease_id") or "")
        jiid = str(job.get("instance_id") or "")
        if (jid and jid in lease_job_ids) or (jlid and jlid in lease_ids) or (jiid and jiid in lease_instance_ids):
            continue
        unleased_runtime_jobs += 1

    return {
        "active_leases_count": len(active_leases),
        "active_jobs_count": active_jobs_all,
        "unleased_runtime_jobs": unleased_runtime_jobs,
        "managed_count": len(active_leases) + unleased_runtime_jobs,
        "has_transitional_lease": has_transitional_lease or unleased_runtime_jobs > 0,
        "active_tunnel_endpoints": active_tunnel_endpoints,
        "active_tunnel_nbhs": active_tunnel_nbhs,
        "active_rest_names": active_rest_names,
        "active_rest_ids": active_rest_ids,
        "active_proxy_host_hashes": active_proxy_host_hashes,
        "hist_tunnel_endpoints": hist_tunnel_endpoints,
        "hist_tunnel_nbhs": hist_tunnel_nbhs,
        "hist_rest_names": hist_rest_names,
        "hist_rest_ids": hist_rest_ids,
        "hist_proxy_host_hashes": hist_proxy_host_hashes,
    }


def _reconcile_account_runtimes(
    snapshot: dict[str, Any],
    local_inv: dict[str, Any],
    remote_items: list[dict] | None,
) -> dict[str, Any]:
    raw_assignments = int(snapshot.get("assignments") or 0)
    managed_count = int(local_inv["managed_count"])

    if remote_items is None:
        untracked_count = max(0, raw_assignments - managed_count)
        kind = None
        if untracked_count > 0:
            kind = "idle_untracked" if managed_count == 0 else "external_parallel"
        return {
            "effective_assignments": raw_assignments,
            "managed_count": managed_count,
            "untracked_count": untracked_count,
            "unlisted_count": untracked_count,
            "historical_orphan_count": 0,
            "external_count": untracked_count,
            "kind": kind,
            "inventory_checked": False,
            "untracked_runtimes": [],
        }

    # Prefer colab_rest entries ahead of colab_tunnel so cross-channel duplicates
    # sharing the same proxy_host_hash keep the authoritative REST runtime identity.
    ordered_items = sorted(
        (r for r in remote_items if isinstance(r, dict)),
        key=lambda r: 0 if str(r.get("source") or "").strip().lower() == "colab_rest" else 1,
    )
    active_proxy_host_hashes = local_inv.get("active_proxy_host_hashes") or ()
    hist_proxy_host_hashes = local_inv.get("hist_proxy_host_hashes") or {}

    seen_keys: set[str] = set()
    seen_proxy_host_hashes: set[str] = set()
    matched_active_count = 0
    untracked_runtimes: list[dict[str, Any]] = []

    for row in ordered_items:
        endpoint = row.get("endpoint")
        runtime_name = row.get("runtime_name") or row.get("name")
        if (not isinstance(endpoint, str) or not endpoint) and isinstance(runtime_name, str) and runtime_name:
            endpoint = runtime_name.split("/", 1)[1] if runtime_name.startswith("runtimes/") else runtime_name
        if not isinstance(endpoint, str) or not endpoint:
            continue
        if not isinstance(runtime_name, str) or not runtime_name:
            runtime_name = f"runtimes/{endpoint}"
        raw_ph = row.get("proxy_host_hash")
        row_ph = raw_ph.strip().lower() if isinstance(raw_ph, str) and raw_ph.strip() else None
        if row_ph and row_ph in seen_proxy_host_hashes:
            continue
        dedupe_id = f"{runtime_name}:{endpoint}"
        if dedupe_id in seen_keys:
            continue
        seen_keys.add(dedupe_id)
        if row_ph:
            seen_proxy_host_hashes.add(row_ph)

        nbh = row.get("nbh") if isinstance(row.get("nbh"), str) and row.get("nbh") else None
        source = str(row.get("source") or "").strip().lower()
        spec = row.get("runtime_spec") if isinstance(row.get("runtime_spec"), dict) else (
            row.get("runtimeSpec") if isinstance(row.get("runtimeSpec"), dict) else None
        )

        if source == "colab_tunnel":
            is_active = (
                endpoint in local_inv["active_tunnel_endpoints"]
                or (nbh is not None and nbh in local_inv["active_tunnel_nbhs"])
                or (row_ph is not None and row_ph in active_proxy_host_hashes)
            )
            hist_match = (
                local_inv["hist_tunnel_endpoints"].get(endpoint)
                or (local_inv["hist_tunnel_nbhs"].get(nbh) if nbh else None)
                or (hist_proxy_host_hashes.get(row_ph) if row_ph else None)
            )
        elif source == "colab_rest":
            is_active = (
                runtime_name in local_inv["active_rest_names"]
                or endpoint in local_inv["active_rest_ids"]
                or (row_ph is not None and row_ph in active_proxy_host_hashes)
            )
            hist_match = (
                local_inv["hist_rest_names"].get(runtime_name)
                or local_inv["hist_rest_ids"].get(endpoint)
                or (hist_proxy_host_hashes.get(row_ph) if row_ph else None)
            )
        else:
            is_active = (
                endpoint in local_inv["active_tunnel_endpoints"]
                or endpoint in local_inv["active_rest_ids"]
                or runtime_name in local_inv["active_rest_names"]
                or (nbh is not None and nbh in local_inv["active_tunnel_nbhs"])
                or (row_ph is not None and row_ph in active_proxy_host_hashes)
            )
            hist_match = (
                local_inv["hist_tunnel_endpoints"].get(endpoint)
                or local_inv["hist_rest_ids"].get(endpoint)
                or local_inv["hist_rest_names"].get(runtime_name)
                or (local_inv["hist_tunnel_nbhs"].get(nbh) if nbh else None)
                or (hist_proxy_host_hashes.get(row_ph) if row_ph else None)
            )

        if is_active:
            matched_active_count += 1
            continue

        origin = "historical_orphan" if hist_match else "external"
        spec_label = row.get("spec_label") if isinstance(row.get("spec_label"), str) and row.get("spec_label") else _format_runtime_spec_label(spec)
        detail: dict[str, Any] = {
            "endpoint": endpoint,
            "spec_label": spec_label,
            "origin": origin,
        }
        if isinstance(spec, dict):
            if spec.get("variant"):
                detail["variant"] = spec.get("variant")
            if spec.get("accelerator"):
                detail["accelerator"] = spec.get("accelerator")
            if spec.get("shape"):
                detail["shape"] = spec.get("shape")
        if hist_match:
            if hist_match.get("lease_id"):
                detail["matched_lease_id"] = hist_match["lease_id"]
            if hist_match.get("instance_id"):
                detail["matched_instance_id"] = hist_match["instance_id"]
        untracked_runtimes.append(detail)

    untracked_runtimes.sort(
        key=lambda item: (
            0 if item.get("origin") == "historical_orphan" else 1,
            1 if item.get("variant") == "VARIANT_CPU" or item.get("spec_label", "").startswith("CPU") else 0,
            str(item.get("endpoint") or ""),
        )
    )
    unmatched_managed = max(0, managed_count - matched_active_count)
    unlisted_remote = max(0, raw_assignments - len(seen_keys))
    unlisted_count = max(0, unlisted_remote - unmatched_managed)
    historical_orphan_count = sum(1 for item in untracked_runtimes if item.get("origin") == "historical_orphan")
    external_count = sum(1 for item in untracked_runtimes if item.get("origin") != "historical_orphan") + unlisted_count
    untracked_count = len(untracked_runtimes) + unlisted_count
    effective_assignments = max(raw_assignments, len(seen_keys))

    kind = None
    if untracked_count > 0:
        if historical_orphan_count > 0:
            kind = "historical_orphan"
        elif managed_count == 0:
            kind = "idle_untracked"
        else:
            kind = "external_parallel"

    return {
        "effective_assignments": effective_assignments,
        "managed_count": managed_count,
        "untracked_count": untracked_count,
        "unlisted_count": unlisted_count,
        "historical_orphan_count": historical_orphan_count,
        "external_count": external_count,
        "kind": kind,
        "inventory_checked": True,
        "untracked_runtimes": untracked_runtimes[:MAX_UNTRACKED_RUNTIME_DETAILS],
    }


def _detect(snapshots: dict[str, dict], previous: list[dict], now: float) -> list[dict]:
    """Detect untracked Colab runtimes (idle leaks, historical orphans, and parallel external runtimes)."""
    active_known: dict[str, dict] = {}
    resolved_history: list[dict] = []
    for item in previous:
        if not isinstance(item, dict) or not item.get("account_id"):
            continue
        if item.get("resolved_at") is None:
            active_known[str(item["account_id"])] = item
        else:
            resolved_history.append(item)

    anomalies: list[dict] = []
    for account_id, snapshot in snapshots.items():
        recon = snapshot.get("reconciliation") if isinstance(snapshot.get("reconciliation"), dict) else None
        if recon is not None:
            assignments = int(recon.get("effective_assignments") or 0)
            managed_count = int(recon.get("managed_count") or 0)
            untracked_count = int(recon.get("untracked_count") or 0)
            unlisted_count = int(recon.get("unlisted_count") or 0)
            historical_orphan_count = int(recon.get("historical_orphan_count") or 0)
            external_count = int(recon.get("external_count") or 0)
            kind = recon.get("kind")
            inventory_checked = bool(recon.get("inventory_checked"))
            untracked_runtimes = list(recon.get("untracked_runtimes") or [])
        else:
            assignments = int(snapshot.get("assignments") or 0)
            active_leases = int(snapshot.get("active_leases") or 0)
            active_jobs = int(snapshot.get("active_jobs") or 0)
            managed_count = active_leases if active_leases > 0 else active_jobs
            untracked_count = max(0, assignments - managed_count)
            unlisted_count = untracked_count
            historical_orphan_count = 0
            external_count = untracked_count
            kind = ("idle_untracked" if managed_count == 0 else "external_parallel") if untracked_count > 0 else None
            inventory_checked = False
            untracked_runtimes = []

        if untracked_count <= 0:
            continue
        previous_item = active_known.get(account_id) or {}
        anomalies.append(
            {
                "account_id": account_id,
                "alias": snapshot.get("alias"),
                "assignments": assignments,
                "managed_count": managed_count,
                "untracked_count": untracked_count,
                "unlisted_count": unlisted_count,
                "historical_orphan_count": historical_orphan_count,
                "external_count": external_count,
                "kind": kind or ("idle_untracked" if managed_count == 0 else "external_parallel"),
                "inventory_checked": inventory_checked,
                "untracked_runtimes": untracked_runtimes,
                "balance": snapshot.get("balance"),
                "rate": snapshot.get("rate_hourly"),
                "first_seen": previous_item.get("first_seen") or now,
                "last_seen": now,
                "resolved_at": None,
            }
        )
    active_accounts = {item["account_id"] for item in anomalies}
    for account_id, previous_item in active_known.items():
        if account_id in active_accounts:
            continue
        resolved_history.append({**previous_item, "resolved_at": now})
    combined = anomalies + resolved_history
    combined.sort(key=lambda item: item.get("last_seen") or 0, reverse=True)
    return combined[:20]


def _load_reconciliation_inventory_sources(
    repo,
    owner_id: str,
    account_ids: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    if hasattr(repo, "list_ccu_reconciliation_leases") and hasattr(repo, "list_ccu_active_jobs"):
        leases = repo.list_ccu_reconciliation_leases(
            owner_id,
            active_states=ACTIVE_LEASE_STATES,
            account_ids=account_ids,
        )
        jobs = repo.list_ccu_active_jobs(
            owner_id,
            terminal_states=TERMINAL_JOB_STATES,
            account_ids=account_ids,
        )
        return leases, jobs
    return repo.list("leases", owner_id), repo.list("jobs", owner_id)


def reconcile_anomalies(
    repo,
    owner_id: str,
    values: dict[str, dict],
    *,
    source: str = "tick",
    now: float | None = None,
    sampler=None,
    runtime_inspector=None,
    notify: bool = True,
) -> list[dict]:
    """Run two-stage untracked runtime reconciliation outside DB lock, persist anomalies, and optionally alert."""
    moment = time.time() if now is None else float(now)
    monitored_ids = set(values.keys())
    all_leases, all_jobs = _load_reconciliation_inventory_sources(repo, owner_id, monitored_ids)

    with repo.store.db_lock(), repo.store.Session() as session:
        stored = setting(session, f"cu-anomalies:{owner_id}")
    prev_items = stored.get("items", []) if isinstance(stored.get("items"), list) else []
    prev_active_accounts = {
        str(item["account_id"])
        for item in prev_items
        if isinstance(item, dict) and item.get("account_id") and item.get("resolved_at") is None
    }
    raw_checked = stored.get("inventory_checked_at")
    checked_at: dict[str, float] = (
        {str(k): float(v) for k, v in raw_checked.items() if isinstance(v, (int, float))}
        if isinstance(raw_checked, dict)
        else {}
    )

    custom_inspector = runtime_inspector is not None or inspect_account_runtimes is not _DEFAULT_INSPECT_ACCOUNT_RUNTIMES
    inspector_fn = runtime_inspector or inspect_account_runtimes
    allow_live_inspect = custom_inspector or (sampler is None and sampling_enabled())

    for account_id, snapshot in values.items():
        local_inv = _build_local_inventory(all_leases, all_jobs, account_id)
        snapshot["active_jobs"] = local_inv["active_jobs_count"]
        snapshot["active_leases"] = local_inv["active_leases_count"]
        snapshot["managed_count"] = local_inv["managed_count"]

        raw_assignments = int(snapshot.get("assignments") or 0)
        last_checked = float(checked_at.get(account_id) or 0.0)
        should_inspect = False
        if allow_live_inspect and raw_assignments > 0:
            if custom_inspector or has_colab_credential(repo, owner_id, account_id):
                if (
                    raw_assignments > local_inv["managed_count"]
                    or account_id in prev_active_accounts
                    or source == "manual"
                    or local_inv["has_transitional_lease"]
                    or (moment - last_checked) >= INVENTORY_AUDIT_INTERVAL_SECONDS
                ):
                    should_inspect = True

        remote_items = None
        if should_inspect:
            try:
                remote_items = inspector_fn(repo, owner_id, account_id)
            except Exception:  # noqa: BLE001
                remote_items = None
            if isinstance(remote_items, list):
                checked_at[account_id] = moment
                # Re-read local leases/jobs after live HTTP inspection to avoid false-positive
                # untracked runtime alerts when a lease was created/updated during the probe window.
                fresh_leases, fresh_jobs = _load_reconciliation_inventory_sources(repo, owner_id, {account_id})
                local_inv = _build_local_inventory(fresh_leases, fresh_jobs, account_id)
                snapshot["active_jobs"] = local_inv["active_jobs_count"]
                snapshot["active_leases"] = local_inv["active_leases_count"]
                snapshot["managed_count"] = local_inv["managed_count"]
            else:
                remote_items = None

        recon = _reconcile_account_runtimes(snapshot, local_inv, remote_items)
        snapshot["untracked_count"] = recon["untracked_count"]
        snapshot["reconciliation"] = recon

    with transaction(repo, owner_id) as session:
        key = f"cu-anomalies:{owner_id}"
        fresh_stored = setting(session, key)
        fresh_prev = fresh_stored.get("items", []) if isinstance(fresh_stored.get("items"), list) else []
        anomalies = _detect(values, fresh_prev, moment)
        # Merge persisted inventory_checked_at so concurrent reconciliations don't drop timestamps.
        fresh_checked = fresh_stored.get("inventory_checked_at")
        merged_checked: dict[str, float] = (
            {str(k): float(v) for k, v in fresh_checked.items() if isinstance(v, (int, float))}
            if isinstance(fresh_checked, dict)
            else {}
        )
        for k, v in checked_at.items():
            if v > merged_checked.get(k, 0.0):
                merged_checked[k] = v
        # Keep inventory_checked_at bounded to currently monitored/active accounts.
        active_checked = {
            k: v for k, v in merged_checked.items() if k in values
        }
        setting(session, key, {"items": anomalies, "inventory_checked_at": active_checked}, owner_id)
        if notify:
            from app import telegram_notify

            for item in anomalies:
                if item.get("resolved_at") is None and float(item.get("last_seen") or 0) - float(item.get("first_seen") or 0) >= 120.0:
                    telegram_notify.notify_leaked_runtime_in_tx(
                        session,
                        owner_id,
                        account_id=str(item.get("account_id") or ""),
                        account_label=item.get("alias"),
                        assignments=int(item.get("assignments") or 1),
                        managed_count=int(item.get("managed_count") or 0),
                        untracked_count=int(item.get("untracked_count") or item.get("assignments") or 1),
                        unlisted_count=int(item.get("unlisted_count") or 0),
                        kind=item.get("kind"),
                        untracked_runtimes=item.get("untracked_runtimes") or (),
                        balance=item.get("balance"),
                        rate_hourly=item.get("rate"),
                        now=moment,
                    )
        if source == "tick":
            rows = _segments(session, owner_id, states=("open", "reconciling"))
            _seal(session, rows, moment)
            for row in rows:
                if row.state == "open" and (row.data.get("elapsed_minutes") is None or row.account_id not in values or values[row.account_id].get("error")):
                    _refresh(session, row, moment)
    return anomalies


def balance_snapshots(repo, owner_id, *, sampler=None, source="manual", now=None):
    real_sampler = sampler is None and sample_account_balance is _DEFAULT_SAMPLE_ACCOUNT_BALANCE
    for account in monitored_accounts(repo, owner_id):
        if real_sampler and not has_colab_credential(repo, owner_id, account):
            continue
        sample_and_record(repo, owner_id, account, source, sampler=sampler, now=now)
    current = snapshots(repo, owner_id)
    if real_sampler:
        return {key: value for key, value in current.items()
                if value.get("colab_connected") or value.get("colab_auth_state") in UNHEALTHY}
    return current


def sync_sessions(repo, owner, now):
    """Recover live sessions and confirmed closures across restarts and upgrades."""
    with repo.store.db_lock(), repo.store.Session() as session:
        rows = {row.instance_id: row.state for row in _segments(session, owner)}
    open_instance_ids = {iid for iid, st in rows.items() if st == "open" and iid}
    if hasattr(repo, "list_sync_session_candidates"):
        instances, candidate_leases = repo.list_sync_session_candidates(owner, open_instance_ids)
    else:
        instances = {row["id"]: row for row in repo.list("instances", owner) if row.get("provider") == "colab"}
        candidate_leases = repo.list("leases", owner) if instances else []
    if not instances:
        return
    for lease in candidate_leases:
        instance_id = lease.get("instance_id")
        instance = instances.get(instance_id)
        if not instance or instance.get("lease_id") != lease["id"]:
            continue
        if rows.get(instance_id) == "open" and (instance.get("runtime_deleted") or lease.get("remote_deleted")):
            close_instance_session(repo, owner, instance_id, instance.get("deletion_confirmed_at") or lease.get("remote_deleted_at") or now,
                                   lease.get("remote_delete_source") or "confirmed_delete")
        elif (
            instance_id not in rows
            and instance["state"] != "deleted"
            and lease.get("state") != "deleted"
            and lease_has_confirmed_runtime(lease)
        ):
            job = repo.get("jobs", lease.get("owner_job_id"), owner) or {}
            open_instance_session(repo, job, lease, job.get("started_epoch") or instance.get("allocation_requested_at") or now)


def tick_ccu(repo, owner_id, *, sampler=None, runtime_inspector=None, now=None):
    moment = time.time() if now is None else now
    sync_sessions(repo, owner_id, moment)
    values = balance_snapshots(repo, owner_id, sampler=sampler, source="tick", now=now)
    anomalies = reconcile_anomalies(
        repo,
        owner_id,
        values,
        source="tick",
        now=moment,
        sampler=sampler,
        runtime_inspector=runtime_inspector,
        notify=True,
    )
    if sampling_enabled() and sampler is None:
        try:
            from .native_outputs import sync_native_drive_daily_images

            sync_native_drive_daily_images(repo, owner_id, min_interval_seconds=300.0)
        except Exception:  # noqa: BLE001 - best-effort Drive image stats sync
            pass
    return {"snapshots": values, "updated_at": moment, "anomalies": anomalies}


def summarize(values):
    usable = [s["balance"] for s in values.values() if s.get("balance") is not None
              and s.get("account_enabled", True) and (s.get("colab_connected", True) or s.get("sample_injected"))]
    stale = [s["balance"] for s in values.values() if s.get("balance_stale")]
    usable_total = round(sum(usable), 6) if usable else None
    return {
        "accounts": len(values),
        "total_balance": usable_total,
        "usable_balance": usable_total,
        "stale_balance": round(sum(stale), 6) if stale else None,
        "assignments": sum(int(s.get("assignments") or 0) for s in values.values()),
        "sampled_at": max((s.get("sampled_at") or 0 for s in values.values()), default=0) or None,
    }


def _shift_iso_date(day_str: str, delta_days: int) -> str | None:
    try:
        return (date.fromisoformat(day_str) + timedelta(days=delta_days)).isoformat()
    except (TypeError, ValueError):
        return None


def _ledger_json_scalar(session, field: str):
    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "sqlite":
        return func.json_extract(GpuCcuLedgerRow.data, f"$.{field}")
    return GpuCcuLedgerRow.data[field].as_string()


def _parse_ledger_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            return float(raw)
        except ValueError:
            return None
    return None


def _ledger_effective_day(row: GpuCcuLedgerRow) -> str:
    sampled = (row.data or {}).get("sampled_at")
    if isinstance(sampled, (int, float)) and not isinstance(sampled, bool):
        return local_date(float(sampled))
    return row.local_date


def _ledger_effective_day_values(row_local_date: str, sampled_raw: Any) -> str:
    sampled = _parse_ledger_float(sampled_raw)
    if sampled is not None:
        return local_date(sampled)
    return row_local_date


def daily_spend_breakdown(session, owner, target_date) -> tuple[float, dict[str, float]]:
    """Compute today's total and per-account ledger debits using projected scalars over a +/-1 day window."""
    ledger = GpuCcuLedgerRow
    prev_day = _shift_iso_date(target_date, -1)
    next_day = _shift_iso_date(target_date, 1)
    day_window = tuple(d for d in (prev_day, target_date, next_day) if d)
    rows = session.execute(
        select(
            ledger.account_id,
            ledger.local_date,
            _ledger_json_scalar(session, "sampled_at"),
            _ledger_json_scalar(session, "delta_spent"),
        ).where(
            ledger.owner_id == owner,
            ledger.local_date.in_(day_window) if day_window else ledger.local_date == target_date,
            ledger.state.in_(("spend", "adjustment")),
        )
    ).all()
    spent = 0.0
    by_account: dict[str, float] = {}
    for account_id, row_local_date, sampled_raw, delta_raw in rows:
        if _ledger_effective_day_values(row_local_date, sampled_raw) == target_date:
            units = _parse_ledger_float(delta_raw) or 0.0
            spent += units
            if account_id:
                by_account[account_id] = by_account.get(account_id, 0.0) + units
    return round(spent, 6), {acct: round(total, 6) for acct, total in by_account.items()}


def daily_spend(session, owner, target_date):
    spent, _ = daily_spend_breakdown(session, owner, target_date)
    return spent


def sessions_page(
    repo,
    owner,
    *,
    date=None,
    start_date=None,
    end_date=None,
    kind="all",
    account_id=None,
    gpu_label=None,
    hide_zero_closed=False,
    limit=10,
    offset=0,
    active=False,
):
    now = time.time()
    model = GpuInstanceUsageSegmentRow
    kind_col = model.data["session_kind"].as_string()
    day_col = model.data["local_date"].as_string()
    gpu_col = model.data["gpu_label"].as_string()
    conditions = [
        model.owner_id == owner, kind_col.is_not(None),
        model.state.in_(("open",) if active else ("closed", "reconciling")),
    ]
    if date:
        conditions.append(day_col == date)
    if start_date:
        conditions.append(day_col >= start_date)
    if end_date:
        conditions.append(day_col <= end_date)
    if kind != "all":
        conditions.append(kind_col == kind)
    if account_id:
        conditions.append(model.account_id == account_id)
    if gpu_label:
        conditions.append(gpu_col == gpu_label)
    if hide_zero_closed and not active:
        conditions.append(
            or_(
                model.state == "reconciling",
                func.coalesce(model.data["actual_cu"].as_float(), 0.0) > 0.0,
            )
        )
    with repo.store.db_lock(), repo.store.Session() as session:
        total, total_actual = session.execute(
            select(func.count(), func.coalesce(func.sum(model.data["actual_cu"].as_float()), 0.0))
            .select_from(model).where(*conditions)
        ).one()
        query = select(model).where(*conditions).order_by(
            model.data["started_at"].as_float().desc(), model.instance_id.desc(),
        ).limit(limit).offset(offset)
        values = []
        for row in session.scalars(query):
            data = row.data
            instance = session.get(GpuInstanceRow, row.instance_id) if active else None
            elapsed = max(0, now - data["started_at"]) / 60 if active else data["duration_minutes"]
            values.append({**data, "instance_id": row.instance_id, "account_id": row.account_id, "state": row.state,
                           "elapsed_minutes": elapsed, "draining": bool(instance and instance.data.get("native_draining")),
                           "estimated_cu": round(elapsed * data["unit_rate"], 6) if data.get("unit_rate") is not None else None})
    return {
        "sessions": values,
        "total": int(total or 0),
        "total_actual_cu": round(float(total_actual or 0.0), 6),
        "limit": limit,
        "offset": offset,
    }


def sessions(repo, owner, *, date=None, start_date=None, end_date=None, kind="all", limit=10, offset=0, active=False):
    page = sessions_page(
        repo, owner, date=date, start_date=start_date, end_date=end_date,
        kind=kind, limit=limit, offset=offset, active=active,
    )
    return page["sessions"], page["total"]


def _moment_to_local_date(value: Any, tz: ZoneInfo) -> str | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return datetime.fromtimestamp(float(value), tz).date().isoformat()
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(tz).date().isoformat()
    if isinstance(value, str) and value:
        try:
            dt = datetime.fromisoformat(value)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(tz).date().isoformat()
    return None


def _normalize_native_image_path(subfolder: Any, filename: Any) -> str:
    fname = str(filename or "").strip().replace("\\", "/").lstrip("/")
    if not fname:
        return ""
    sub = str(subfolder or "").strip().replace("\\", "/").strip("/")
    return f"{sub}/{fname}" if sub else fname


def _collect_daily_image_counts(session, owner, *, start_date=None, end_date=None) -> dict[str, int]:
    """Count daily generated images across managed jobs/assets and Native ComfyUI (Drive + gateway), deduped."""
    tz = ZoneInfo(settings.studio_timezone)
    managed: dict[str, int] = {}
    gateway_paths: list[tuple[str, str]] = []
    gateway_legacy: dict[str, int] = {}
    drive_native: dict[str, int] = {}
    seen_asset_ids: set[str] = set()

    def in_range(day: str | None) -> bool:
        if not day:
            return False
        if start_date and day < start_date:
            return False
        if end_date and day > end_date:
            return False
        return True

    def add_count(target: dict[str, int], day: str | None, delta: int = 1) -> None:
        if delta <= 0 or not in_range(day):
            return
        assert day is not None
        target[day] = target.get(day, 0) + delta

    # 1) Completed non-mock GPU jobs (preserves counts even if gallery assets were deleted later).
    job_rows = session.scalars(
        select(GpuJobRow).where(GpuJobRow.owner_id == owner, GpuJobRow.state == "completed")
    )
    for row in job_rows:
        data = row.data or {}
        if data.get("provider") == "mock" or data.get("mock") or data.get("simulated"):
            continue
        persisted = data.get("persisted_outputs") or []
        imgs = [
            item
            for item in persisted
            if isinstance(item, dict) and str(item.get("mime") or "").startswith("image/")
        ]
        if not imgs:
            continue
        day = (
            _moment_to_local_date(data.get("finished_epoch"), tz)
            or _moment_to_local_date(data.get("completed_at"), tz)
            or _moment_to_local_date(data.get("started_epoch"), tz)
            or _moment_to_local_date(row.created_at, tz)
        )
        added = 0
        for item in imgs:
            aid = item.get("id")
            if isinstance(aid, str) and aid:
                if aid in seen_asset_ids:
                    continue
                seen_asset_ids.add(aid)
            added += 1
        add_count(managed, day, added)

    # 2) Non-mock generated gallery assets (preserves counts even if job history was cleared).
    for row in session.scalars(select(AssetRow).where(AssetRow.owner_id == owner)):
        if row.id in seen_asset_ids:
            continue
        data = row.data or {}
        if data.get("mock") or not data.get("source_job_id"):
            continue
        if not str(data.get("mime") or "").startswith("image/"):
            continue
        seen_asset_ids.add(row.id)
        day = _moment_to_local_date(data.get("verified_at"), tz) or _moment_to_local_date(row.created_at, tz)
        add_count(managed, day, 1)

    # 3) Native ComfyUI gateway records:
    #    - `kind == "native_output_image"`: all auth modes (url_path, local_open, Bearer key, browser)
    #    - legacy view_id rows (no `prompt_id` and no `kind`): historical Bearer key outputs
    for row in session.scalars(select(NativeApiPromptRow).where(NativeApiPromptRow.owner_id == owner)):
        data = row.data or {}
        if data.get("prompt_id"):
            continue
        day = _moment_to_local_date(row.created_at, tz)
        if not day:
            continue
        if data.get("kind") == "native_output_image":
            rel = _normalize_native_image_path(data.get("subfolder"), data.get("filename"))
            gateway_paths.append((day, rel))
        elif data.get("kind") is None:
            add_count(gateway_legacy, day, 1)

    # 4) Persisted Google Drive `native-comfy/output/` daily snapshot (covers full Native ComfyUI history).
    drive_snap = setting(session, f"native-drive-daily-images:{owner}")
    by_day = drive_snap.get("by_day") if isinstance(drive_snap, dict) else None
    if isinstance(by_day, dict):
        for day, raw_count in by_day.items():
            if not isinstance(day, str) or not in_range(day):
                continue
            try:
                cnt = int(raw_count)
            except (TypeError, ValueError):
                continue
            if cnt > 0:
                drive_native[day] = cnt
    # Match paths across the full snapshot before filtering dates. The gateway records
    # when an image was seen, which can fall on a different day than its Drive creation.
    drive_paths: Counter[tuple[str, str]] = Counter()
    drive_path_counts: dict[str, int] = {}
    raw_paths_by_day = drive_snap.get("paths_by_day") if isinstance(drive_snap, dict) else None
    if isinstance(raw_paths_by_day, dict):
        for day, raw_paths in raw_paths_by_day.items():
            if not isinstance(day, str) or not isinstance(raw_paths, list):
                continue
            for raw_path in raw_paths:
                path = raw_path.strip().replace("\\", "/").strip("/") if isinstance(raw_path, str) else ""
                if path:
                    drive_paths[day, path] += 1
                    add_count(drive_path_counts, day, 1)

    unmatched = []
    for day, path in gateway_paths:
        if drive_paths[day, path]:
            drive_paths[day, path] -= 1
        else:
            unmatched.append((day, path))

    remaining_drive: Counter[str] = Counter()
    for (_, path), count in drive_paths.items():
        remaining_drive[path] += count
    gateway_only: dict[str, int] = {}
    for day, path in sorted(unmatched):
        if remaining_drive[path]:
            remaining_drive[path] -= 1
        else:
            add_count(gateway_only, day, 1)

    all_days = set(managed) | set(gateway_only) | set(gateway_legacy) | set(drive_native) | set(drive_path_counts)
    result: dict[str, int] = {}
    for day in all_days:
        drive_count = drive_native.get(day, 0)
        gw_count = gateway_only.get(day, 0)
        legacy_count = gateway_legacy.get(day, 0)
        if day in drive_path_counts:
            native_count = max(max(drive_count, drive_path_counts[day]) + gw_count, legacy_count)
        else:
            native_count = max(drive_count, gw_count, legacy_count)
        result[day] = managed.get(day, 0) + native_count
    return result


def _collect_daily_entries(session, rows, owner, *, today=None, start_date=None, end_date=None):
    daily = {}
    by_account = {}

    def bucket_for(day):
        return daily.setdefault(day, {"date": day, "actual_cu": 0.0, "sessions": 0, "images": 0})

    def add(day, account, units):
        bucket = bucket_for(day)
        bucket["actual_cu"] += units
        if account:
            totals = by_account.setdefault(account, {"today_actual_cu": 0.0, "history_actual_cu": 0.0})
            totals["history_actual_cu"] += units
            if today and day == today:
                totals["today_actual_cu"] += units

    cutover = setting(session, "cu-ledger-cutover").get("epoch")
    ledger = GpuCcuLedgerRow
    ledger_conds = [ledger.owner_id == owner, ledger.state.in_(("spend", "adjustment"))]
    if start_date:
        padded_start = _shift_iso_date(start_date, -1) or start_date
        ledger_conds.append(ledger.local_date >= padded_start)
    if end_date:
        padded_end = _shift_iso_date(end_date, 1) or end_date
        ledger_conds.append(ledger.local_date <= padded_end)
    for account_id, row_local_date, sampled_raw, delta_raw in session.execute(
        select(
            ledger.account_id,
            ledger.local_date,
            _ledger_json_scalar(session, "sampled_at"),
            _ledger_json_scalar(session, "delta_spent"),
        ).where(*ledger_conds)
    ):
        day = _ledger_effective_day_values(row_local_date, sampled_raw)
        if start_date and day < start_date:
            continue
        if end_date and day > end_date:
            continue
        units = _parse_ledger_float(delta_raw) or 0.0
        add(day, account_id, units)

    segments = GpuInstanceUsageSegmentRow
    day_col = segments.data["local_date"].as_string()
    seg_conds = [
        segments.owner_id == owner,
        segments.state.in_(("open", "reconciling", "closed")),
        segments.data["session_kind"].as_string().is_not(None),
    ]
    if start_date:
        seg_conds.append(day_col >= start_date)
    if end_date:
        seg_conds.append(day_col <= end_date)
    counts = select(day_col, func.count()).where(*seg_conds).group_by(day_col)
    for day, count in session.execute(counts):
        if day:
            bucket_for(day)["sessions"] = int(count or 0)

    legacy_measured = []
    for row in rows:
        if row.get("mock") or row.get("simulated") or row.get("provider") == "mock" or row.get("units_actual") is None:
            continue
        row_moment = row.get("created_epoch") or row.get("stopped_at")
        if row_moment is None:
            parsed_dt = datetime.fromisoformat(row["created_at"])
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
            row_moment = parsed_dt.timestamp()
        if cutover is None or row_moment < cutover:
            # Legacy usage contributes to history. The daily fuse uses only account ledger debits.
            day = local_date(row_moment)
            if start_date and day < start_date:
                continue
            if end_date and day > end_date:
                continue
            bucket = bucket_for(day)
            bucket["legacy_actual_cu"] = round(bucket.get("legacy_actual_cu", 0.0) + row["units_actual"], 6)
            legacy_measured.append(row)

    for day, img_count in _collect_daily_image_counts(
        session, owner, start_date=start_date, end_date=end_date,
    ).items():
        bucket_for(day)["images"] = img_count

    entries = [
        {**entry, "actual_cu": round(entry["actual_cu"] + entry.get("legacy_actual_cu", 0), 6)}
        for _, entry in sorted(daily.items(), reverse=True)
    ]
    today_ledger_cu = round(daily.get(today, {}).get("actual_cu", 0), 6) if today else 0.0
    return entries, by_account, legacy_measured, today_ledger_cu


def daily_history_page(repo, owner, *, start_date=None, end_date=None, limit=10, offset=0):
    rows = repo.list("usage", owner)
    with repo.store.db_lock(), repo.store.Session() as session:
        entries, _, _, _ = _collect_daily_entries(
            session, rows, owner, start_date=start_date, end_date=end_date,
        )
    total = len(entries)
    return {
        "days": entries[offset : offset + limit],
        "total": total,
        "total_actual_cu": round(sum(entry["actual_cu"] for entry in entries), 6),
        "total_sessions": sum(int(entry.get("sessions") or 0) for entry in entries),
        "total_images": sum(int(entry.get("images") or 0) for entry in entries),
        "limit": limit,
        "offset": offset,
    }


def _prorate_session_to_hours(
    target_day: str,
    started_at: float,
    ended_at: float,
    actual_cu: float,
    tz: ZoneInfo,
) -> dict[str, float]:
    """Prorate one session's CU across the 24 hourly buckets of `target_day` by overlap seconds."""
    if actual_cu <= 0.0:
        return {}
    day_obj = date.fromisoformat(target_day)
    day_start = datetime(day_obj.year, day_obj.month, day_obj.day, tzinfo=tz).timestamp()
    overlaps: list[tuple[int, float]] = []
    seg_start = float(started_at)
    seg_end = max(seg_start, float(ended_at))
    if seg_end > seg_start:
        for hour in range(24):
            h_start = day_start + hour * 3600.0
            h_end = h_start + 3600.0
            ov = min(seg_end, h_end) - max(seg_start, h_start)
            if ov > 0.0:
                overlaps.append((hour, ov))
    if not overlaps:
        dt = datetime.fromtimestamp(seg_start, tz)
        return {f"{dt.hour:02d}:00": actual_cu}
    total_ov = sum(ov for _, ov in overlaps)
    if total_ov <= 0.0:
        return {f"{overlaps[0][0]:02d}:00": actual_cu}
    return {f"{hour:02d}:00": actual_cu * (ov / total_ov) for hour, ov in overlaps}


def breakdown_summary(
    repo,
    owner,
    *,
    group_by: str = "account",
    start_date: str | None = None,
    end_date: str | None = None,
    max_days: int = 45,
    now: float | None = None,
):
    """Aggregate CU spend over time by account (ledger-first) or GPU (managed sessions)."""
    if group_by not in {"account", "gpu"}:
        group_by = "account"
    tz = ZoneInfo(settings.studio_timezone)
    moment = time.time() if now is None else float(now)
    today = local_date(moment)
    is_single_day = bool(start_date and end_date and start_date == end_date)
    granularity = "hour" if is_single_day else "day"

    rows = repo.list("usage", owner)
    totals: dict[str, dict[str, Any]] = {}
    bucket_values: dict[str, dict[str, float]] = {}
    observed_days: set[str] = set()
    ledger_total_cu = 0.0
    account_meta: dict[str, dict[str, Any]] = {}

    def ensure_item(key: str) -> dict[str, Any]:
        return totals.setdefault(key, {"actual_cu": 0.0, "sessions": 0, "duration_minutes": 0.0})

    def add_bucket(key: str, bucket: str, units: float) -> None:
        if units <= 0.0:
            return
        series_map = bucket_values.setdefault(key, {})
        series_map[bucket] = series_map.get(bucket, 0.0) + units

    with repo.store.db_lock(), repo.store.Session() as session:
        for acct in session.scalars(select(GpuAccountRow).where(GpuAccountRow.owner_id == owner)):
            adata = acct.data or {}
            label = (
                (adata.get("alias") or "").strip()
                or (adata.get("email") or "").strip()
                or acct.id[:8]
            )
            archived = bool(adata.get("archived") or adata.get("disabled") or adata.get("enabled") is False)
            account_meta[acct.id] = {"label": label, "archived": archived}

        cutover = setting(session, "cu-ledger-cutover").get("epoch")
        ledger = GpuCcuLedgerRow
        ledger_conds = [ledger.owner_id == owner, ledger.state.in_(("spend", "adjustment"))]
        if start_date:
            padded_start = _shift_iso_date(start_date, -1) or start_date
            ledger_conds.append(ledger.local_date >= padded_start)
        if end_date:
            padded_end = _shift_iso_date(end_date, 1) or end_date
            ledger_conds.append(ledger.local_date <= padded_end)

        for row in session.scalars(select(ledger).where(*ledger_conds)):
            day = _ledger_effective_day(row)
            if start_date and day < start_date:
                continue
            if end_date and day > end_date:
                continue
            units = max(0.0, float((row.data or {}).get("delta_spent") or 0.0))
            if units <= 0.0:
                continue
            observed_days.add(day)
            ledger_total_cu += units
            if group_by == "account":
                key = row.account_id or "__unknown__"
                ensure_item(key)["actual_cu"] += units
                if granularity == "hour":
                    sampled = (row.data or {}).get("sampled_at")
                    if isinstance(sampled, (int, float)) and not isinstance(sampled, bool):
                        hour_key = f"{datetime.fromtimestamp(float(sampled), tz).hour:02d}:00"
                    else:
                        hour_key = "00:00"
                    add_bucket(key, hour_key, units)
                else:
                    add_bucket(key, day, units)

        for row in rows:
            if row.get("mock") or row.get("simulated") or row.get("provider") == "mock" or row.get("units_actual") is None:
                continue
            row_moment = row.get("created_epoch") or row.get("stopped_at")
            if row_moment is None:
                parsed_dt = datetime.fromisoformat(row["created_at"])
                if parsed_dt.tzinfo is None:
                    parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
                row_moment = parsed_dt.timestamp()
            if cutover is None or row_moment < cutover:
                day = local_date(row_moment)
                if start_date and day < start_date:
                    continue
                if end_date and day > end_date:
                    continue
                units = max(0.0, float(row["units_actual"]))
                if units <= 0.0:
                    continue
                observed_days.add(day)
                ledger_total_cu += units
                if group_by == "account":
                    key = row.get("account_id") or "__legacy__"
                    ensure_item(key)["actual_cu"] += units
                    if granularity == "hour":
                        hour_key = f"{datetime.fromtimestamp(float(row_moment), tz).hour:02d}:00"
                        add_bucket(key, hour_key, units)
                    else:
                        add_bucket(key, day, units)

        segments = GpuInstanceUsageSegmentRow
        day_col = segments.data["local_date"].as_string()
        seg_conds = [
            segments.owner_id == owner,
            segments.state.in_(("open", "reconciling", "closed")),
            segments.data["session_kind"].as_string().is_not(None),
        ]
        if start_date:
            seg_conds.append(day_col >= start_date)
        if end_date:
            seg_conds.append(day_col <= end_date)

        for seg in session.scalars(select(segments).where(*seg_conds)):
            data = seg.data or {}
            seg_day = data.get("local_date")
            if not seg_day:
                continue
            observed_days.add(seg_day)
            started_at = float(data.get("started_at") or moment)
            if seg.state == "open":
                duration_min = max(0.0, moment - started_at) / 60.0
                ended_at = moment
            else:
                duration_min = max(0.0, float(data.get("duration_minutes") or data.get("elapsed_minutes") or 0.0))
                ended_at = float(data.get("ended_at") or (started_at + duration_min * 60.0))
            seg_cu = max(0.0, float(data.get("actual_cu") or 0.0))

            if group_by == "account":
                key = seg.account_id or "__unknown__"
                item = ensure_item(key)
                item["sessions"] += 1
                item["duration_minutes"] += duration_min
            else:
                key = str(data.get("gpu_label") or "未知规格")
                item = ensure_item(key)
                item["actual_cu"] += seg_cu
                item["sessions"] += 1
                item["duration_minutes"] += duration_min
                if granularity == "hour" and start_date:
                    for h_bucket, h_cu in _prorate_session_to_hours(start_date, started_at, ended_at, seg_cu, tz).items():
                        add_bucket(key, h_bucket, h_cu)
                else:
                    add_bucket(key, seg_day, seg_cu)

    # Build ordered buckets for the chart axis.
    if granularity == "hour" and start_date and end_date:
        range_start = start_date
        range_end = end_date
        clipped = False
        buckets = [f"{h:02d}:00" for h in range(24)]
    else:
        sorted_days = sorted(observed_days)
        range_end = end_date or (
            max(sorted_days[-1], today) if sorted_days else today
        )
        range_start = start_date or (
            sorted_days[0] if sorted_days else (_shift_iso_date(range_end, -6) or range_end)
        )
        if not start_date and not end_date:
            span_all = (date.fromisoformat(range_end) - date.fromisoformat(range_start)).days + 1
            if span_all < 7:
                range_start = _shift_iso_date(range_end, -6) or range_start
        span_days = (date.fromisoformat(range_end) - date.fromisoformat(range_start)).days + 1
        if span_days > max_days:
            chart_start = _shift_iso_date(range_end, -(max_days - 1)) or range_start
            clipped = True
        else:
            chart_start = range_start
            clipped = False
        chart_span = (date.fromisoformat(range_end) - date.fromisoformat(chart_start)).days + 1
        buckets = [
            _shift_iso_date(chart_start, idx)
            for idx in range(max(1, chart_span))
        ]
        buckets = [b for b in buckets if b]

    def resolve_label(key: str) -> tuple[str, bool, bool]:
        if group_by == "gpu":
            return key, True, False
        if key == "__legacy__":
            return "迁移前历史", False, False
        if key == "__unknown__":
            return "未关联账号", False, False
        meta = account_meta.get(key)
        if meta:
            return meta["label"], True, meta["archived"]
        return key[:8], True, True

    total_actual_cu = round(sum(item["actual_cu"] for item in totals.values()), 6)
    total_sessions = sum(int(item["sessions"]) for item in totals.values())
    total_duration_minutes = round(sum(item["duration_minutes"] for item in totals.values()), 2)

    series = []
    for key, item in totals.items():
        if item["actual_cu"] <= 0.0 and item["sessions"] <= 0:
            continue
        label, drillable, archived = resolve_label(key)
        values = [round(bucket_values.get(key, {}).get(b, 0.0), 6) for b in buckets]
        cu_val = round(item["actual_cu"], 6)
        series.append({
            "key": key,
            "label": label,
            "actual_cu": cu_val,
            "sessions": int(item["sessions"]),
            "duration_minutes": round(item["duration_minutes"], 2),
            "share": round(cu_val / total_actual_cu, 6) if total_actual_cu > 0 else 0.0,
            "values": values,
            "drillable": drillable,
            "archived": archived,
        })

    series.sort(key=lambda s: (-s["actual_cu"], -s["sessions"], s["label"]))
    ledger_total_rounded = round(ledger_total_cu, 6)
    unattributed_cu = 0.0
    if group_by == "gpu":
        diff = round(ledger_total_rounded - total_actual_cu, 6)
        if diff > 0.01:
            unattributed_cu = diff

    return {
        "group_by": group_by,
        "granularity": granularity,
        "range_start": range_start,
        "range_end": range_end,
        "clipped": clipped,
        "buckets": buckets,
        "series": series,
        "total_actual_cu": total_actual_cu,
        "total_sessions": total_sessions,
        "total_duration_minutes": total_duration_minutes,
        "ledger_total_cu": ledger_total_rounded,
        "unattributed_cu": unattributed_cu,
    }


def instance_session_summary(repo, owner: str, instance_id: str) -> dict[str, Any]:
    """Return a safe, owner-scoped CU billing summary for a single GPU instance."""
    if not owner or not instance_id or not hasattr(repo, "store") or not hasattr(repo.store, "Session"):
        return {"found": False}
    now = time.time()
    model = GpuInstanceUsageSegmentRow
    with repo.store.db_lock(), repo.store.Session() as session:
        row = session.get(model, _session_id(owner, instance_id))
        if row is not None and row.owner_id != owner:
            row = None
        if row is None:
            row = session.scalar(
                select(model)
                .where(
                    model.owner_id == owner,
                    model.instance_id == instance_id,
                    model.data["session_kind"].as_string().is_not(None),
                )
                .order_by(model.updated_at.desc())
                .limit(1)
            )
        if row is None:
            return {"found": False}
        data = dict(row.data or {})
        state = row.state
    started_at = data.get("started_at")
    ended_at = data.get("ended_at")
    unit_rate = data.get("unit_rate")
    if state == "open" and isinstance(started_at, (int, float)):
        elapsed_min: float | None = max(0.0, now - float(started_at)) / 60.0
    elif isinstance(data.get("duration_minutes"), (int, float)):
        elapsed_min = float(data["duration_minutes"])
    elif isinstance(data.get("elapsed_minutes"), (int, float)):
        elapsed_min = float(data["elapsed_minutes"])
    else:
        elapsed_min = None
    if elapsed_min is not None and isinstance(unit_rate, (int, float)):
        estimated_cu: float | None = round(elapsed_min * float(unit_rate), 6)
    elif isinstance(data.get("estimated_cu"), (int, float)):
        estimated_cu = round(float(data["estimated_cu"]), 6)
    else:
        estimated_cu = None
    rate_hourly = round(float(unit_rate) * 60.0, 4) if isinstance(unit_rate, (int, float)) else None
    jobs_cu = [
        {
            "job_id": item.get("job_id"),
            "workflow_key": item.get("workflow_key"),
            "state": item.get("state"),
            "execution_seconds": item.get("execution_seconds"),
            "actual_cu": item.get("actual_cu"),
        }
        for item in (data.get("jobs") or [])
        if isinstance(item, dict)
    ]
    return {
        "found": True,
        "state": state,
        "session_kind": data.get("session_kind"),
        "local_date": data.get("local_date"),
        "gpu_label": data.get("gpu_label"),
        "started_at": started_at,
        "ended_at": ended_at,
        "elapsed_minutes": round(elapsed_min, 4) if elapsed_min is not None else None,
        "unit_rate": unit_rate,
        "rate_hourly": rate_hourly,
        "actual_cu": data.get("actual_cu"),
        "estimated_cu": estimated_cu,
        "idle_cu": data.get("idle_cu"),
        "attribution": data.get("attribution"),
        "close_reason": data.get("close_reason") or data.get("reason"),
        "domain_transfers": [
            dict(item) for item in (data.get("domain_transfers") or []) if isinstance(item, dict)
        ],
        "jobs": jobs_cu,
    }


def usage_summary(repo, owner):
    from .cu_guard import CuGuardService

    moment = time.time()
    date = local_date(moment)
    rows = repo.list("usage", owner)
    values = snapshots(repo, owner)
    guard_service = CuGuardService(repo, lambda: moment)
    with repo.store.db_lock(), repo.store.Session() as session:
        anomalies = setting(session, f"cu-anomalies:{owner}").get("items", [])
        daily_history, by_account, legacy_measured, today_ledger_cu = _collect_daily_entries(
            session, rows, owner, today=date,
        )
        guard = guard_service.state_in(session, owner, today=today_ledger_cu)
        active_count = session.scalar(select(func.count()).select_from(GpuLeaseRow).where(
            GpuLeaseRow.owner_id == owner, GpuLeaseRow.state != "deleted",
        ))
    active, _ = sessions(repo, owner, active=True, limit=100)
    recent_page = sessions_page(repo, owner)
    recent = recent_page["sessions"]
    recent_count = recent_page["total"]
    below = {row["account_id"] for row in guard["hard_tripped_accounts"]}
    history = round(sum(entry["actual_cu"] for entry in daily_history), 6)
    ccu_values = {
        key: value for key, value in values.items()
        if value.get("colab_connected") or value.get("colab_auth_state") in UNHEALTHY
        or value.get("sampled_at") is not None
    }
    recent_native_workflow = None
    try:
        from . import native_output_attribution

        recent_native_workflow = native_output_attribution.get_recent_native_workflow(repo, owner)
    except Exception:
        recent_native_workflow = None
    return {
        "timezone": settings.studio_timezone, "local_date": date,
        "today_actual_cu": guard["today_actual_cu"], "history_actual_cu": history,
        "daily_history": daily_history,
        "active_sessions": active, "recent_sessions": recent, "recent_sessions_count": recent_count,
        "recent_sessions_actual_cu": recent_page["total_actual_cu"], "active_runtimes": active_count,
        "recent_native_workflow": recent_native_workflow,
        "guard": guard,
        "accounts": [{
            "account_id": key, "alias": value.get("alias"), "balance": value.get("balance"),
            "rate_hourly": value.get("rate_hourly"), "assignments": value.get("assignments"),
            "sampled_at": value.get("sampled_at"), "error": value.get("error"), "below_floor": key in below,
            "colab_connected": bool(value.get("colab_connected")),
            "colab_auth_state": value.get("colab_auth_state"), "colab_auth_subreason": value.get("colab_auth_subreason"),
            "balance_stale": value.get("balance_stale"),
            **{k: round(by_account.get(key, {}).get(k, 0), 6) for k in ("today_actual_cu", "history_actual_cu")},
        } for key, value in values.items()],
        "actual_units": history, "daily_limit": guard["daily_limit_cu"], "ledger": rows,
        "estimated_units": round(sum(row["estimated_cu"] or 0 for row in active + recent), 6),
        "reconciliation": {
            "measured_jobs": len(legacy_measured),
            "unmeasured_jobs": sum(1 for row in rows if row.get("units_actual") is None and not row.get("mock")),
            "measured_actual_units": round(sum(row["units_actual"] for row in legacy_measured), 6) if legacy_measured else None,
            "variance_units": round(sum(
                row["units_actual"] - (row.get("units_estimate", row.get("units")) or 0) for row in legacy_measured
            ), 6) if legacy_measured else None,
        },
        "ccu": {**summarize(ccu_values), "snapshots": ccu_values, "anomalies": anomalies},
    }


def usage_overview(repo, owner, *, now: float | None = None):
    """Lightweight usage overview for periodic polling (/api/gpu/overview/usage).

    Returns per-account balances & sampling timestamps, today's CU debits,
    guard/fuse status, active runtime count, and anomalies without loading
    full historical ledger, daily history, or session lists.
    """
    from .cu_guard import CuGuardService

    moment = time.time() if now is None else float(now)
    date_str = local_date(moment)
    values = snapshots(repo, owner)
    guard_service = CuGuardService(repo, lambda: moment)
    with repo.store.db_lock(), repo.store.Session() as session:
        anomalies = setting(session, f"cu-anomalies:{owner}").get("items", [])
        today_ledger_cu, today_by_account = daily_spend_breakdown(session, owner, date_str)
        guard = guard_service.state_in(session, owner, today=today_ledger_cu)
        active_count = int(
            session.scalar(
                select(func.count())
                .select_from(GpuLeaseRow)
                .where(GpuLeaseRow.owner_id == owner, GpuLeaseRow.state != "deleted")
            )
            or 0
        )
    below = {row["account_id"] for row in guard["hard_tripped_accounts"]}
    ccu_values = {
        key: value
        for key, value in values.items()
        if value.get("colab_connected")
        or value.get("colab_auth_state") in UNHEALTHY
        or value.get("sampled_at") is not None
    }
    recent_native_workflow = None
    try:
        from . import native_output_attribution

        recent_native_workflow = native_output_attribution.get_recent_native_workflow(repo, owner)
    except Exception:
        recent_native_workflow = None
    return {
        "timezone": settings.studio_timezone,
        "local_date": date_str,
        "today_actual_cu": guard["today_actual_cu"],
        "active_runtimes": active_count,
        "daily_limit": guard["daily_limit_cu"],
        "recent_native_workflow": recent_native_workflow,
        "guard": guard,
        "accounts": [
            {
                "account_id": key,
                "alias": value.get("alias"),
                "balance": value.get("balance"),
                "rate_hourly": value.get("rate_hourly"),
                "assignments": value.get("assignments"),
                "sampled_at": value.get("sampled_at"),
                "error": value.get("error"),
                "below_floor": key in below,
                "colab_connected": bool(value.get("colab_connected")),
                "colab_auth_state": value.get("colab_auth_state"),
                "colab_auth_subreason": value.get("colab_auth_subreason"),
                "balance_stale": value.get("balance_stale"),
                "today_actual_cu": round(today_by_account.get(key, 0.0), 6),
            }
            for key, value in values.items()
        ],
        "ccu": {**summarize(ccu_values), "snapshots": ccu_values, "anomalies": anomalies},
    }
