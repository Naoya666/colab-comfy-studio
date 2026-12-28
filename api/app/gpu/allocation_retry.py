"""Auto-queue GPU allocation retry policy, candidate matrix, and atomic retry deferral.

Covers initial allocation failures (before a runtime becomes ready) across
Native ComfyUI, Creation pools (including Creation API / Native API auto-start),
Image Reverse (new GPU instances, upward GPU pool switching), and Real Smoke
(workflow/system smoke, fixed GPU spec without pool switching).
"""

from __future__ import annotations

import copy
import logging
import random
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from sqlalchemy import select

from app.db import utcnow

from .colab import _HIGH_MEM_ONLY_ACCELERATORS
from .compute import GpuConfig
from .cu_guard import CuGuardService
from .instances import POOL_NATIVE, POOL_REVERSE, POOL_TRAINING, job_pool
from .rates import dynamic_rate_map, length_factor, minute_rate, mode_param
from .rates import estimate as estimate_units
from .repository import GpuAccountRow, GpuCredentialRow, GpuEventRow, GpuExecutionRow, GpuJobRow, GpuLeaseRow
from .specs import (
    compare_specs,
    gpu_spec_order_settings,
    spec_id,
    spec_key,
    spec_rank,
)

log = logging.getLogger("studio.allocation_retry")

SETTINGS_PREFIX = "allocation-retry:"
MIN_INTERVAL_SECONDS = 10
MAX_INTERVAL_SECONDS = 120
DEFAULT_INTERVAL_SECONDS = 15
JITTER_MAX_SECONDS = 5.0
MIN_MAX_RETRIES = 1
MAX_MAX_RETRIES = 60
DEFAULT_MAX_RETRIES = 20
MAX_HISTORY_ENTRIES = 20
CU_UNVERIFIED_CODE = "NATIVE_SSH_CU_UNVERIFIED"
CU_UNVERIFIED_MAX_CONSECUTIVE = 10
CU_UNVERIFIED_MAX_DURATION_SECONDS = 600.0
CU_UNVERIFIED_BACKOFF_SECONDS = (10.0, 20.0, 30.0)

GLOBAL_FATAL_CODES = frozenset({
    "colab_rate_limited",
    "COLAB_REST_API_DISABLED",
    "CU_DAILY_LIMIT_REACHED",
    "gpu_disabled",
    "REAL_GPU_DISABLED",
    "NATIVE_CONFIG",
    "NATIVE_DISABLED",
    "WORKFLOW_UNPUBLISHED",
    "MODEL_UNAVAILABLE",
    "MODEL_DEPENDENCIES_NOT_READY",
    "REVIEW_REQUIRED",
    "NATIVE_INPUT",
    "GPU_SPEC_BELOW_WORKFLOW_DEFAULT",
    "gpu_spec_mismatch",
    "CREATION_INSTANCE_SPEC_TOO_LOW",
    "gpu_cleanup_refused",
    "gpu_lease_missing",
    "gpu_execution_prepare_failed",
    "creation_lease_unavailable",
    "reverse_stage_queue_timeout",
    "TRAINING_SLOT_OCCUPIED",
})

CREDENTIAL_FATAL_CODES = frozenset({
    "colab_auth_revoked", "colab_reauth_required", "colab_client_misconfigured",
    "ACCOUNT_COLAB_REAUTH_REQUIRED", "ACCOUNT_COLAB_REST_REAUTH_REQUIRED",
    "ACCOUNT_ARCHIVED", "OAUTH_CLIENT_MISCONFIGURED",
})
ACCOUNT_FATAL_CODES = CREDENTIAL_FATAL_CODES | frozenset({
    "colab_auth_failed",
    "colab_quota_exceeded",
    "CU_BALANCE_FLOOR_REACHED",
    "NATIVE_SSH_CU_REQUIRED",
    "NATIVE_SSH_CLI_REQUIRED",
    "NATIVE_SSH_FORBIDDEN",
    "NATIVE_SSH_UNSUPPORTED",
    "ACCOUNT_COLAB_REST_NOT_CONNECTED",
    "GOOGLE_IDENTITY_UNAVAILABLE",
    "ACCOUNT_UNAVAILABLE",
    "ACCOUNT_NOT_FOUND",
    "ACCOUNT_DISABLED",
    "ACCOUNT_UNAUTHORIZED",
    "GOOGLE_NOT_CONNECTED",
})

ACCOUNT_FATAL_OUTCOMES = frozenset({
    "DENYLISTED",
    "BANNED",
    "RESTRICTED",
    "QUOTA_EXCEEDED_USAGE_TIME",
    "TOO_MANY",
})

RETRYABLE_ALLOCATION_CODES = frozenset({
    "gpu_capacity_unavailable",
    "colab_upstream_unavailable",
    "colab_assign_timeout",
    "colab_network_error",
    "colab_invalid_response",
    "gpu_allocation_failed",
    "gpu_create_failed",
    "gpu_allocation_aborted",
    "gpu_provider_unavailable",
    "gpu_runtime_inspect_failed",
    "gpu_runtime_missing",
    CU_UNVERIFIED_CODE,
})


def _base_store(store):
    return store.store if hasattr(store, "store") else store


def job_allocation_channel(job: Mapping[str, Any] | None) -> str:
    """Return 'colab_rest' or 'colab_cli' for a job."""
    if not isinstance(job, Mapping):
        return "colab_cli"
    raw = job.get("allocation_channel")
    if raw is None and isinstance(job.get("execution_policy"), Mapping):
        raw = job["execution_policy"].get("allocation_channel")
    return "colab_rest" if raw == "colab_rest" else "colab_cli"


def rest_allocation_retry_settings(store, owner_id: str) -> dict[str, Any]:
    from .colab_rest_quota import rest_allocation_retry_settings as _rest_settings

    return _rest_settings(store, owner_id)


def save_rest_allocation_retry_settings(
    store, owner_id: str, body: Mapping[str, Any], *, now: float | None = None
) -> dict[str, Any]:
    from .colab_rest_quota import save_rest_allocation_retry_settings as _save_rest_settings

    return _save_rest_settings(store, owner_id, body, now=now)


def _settings_record_id(owner_id: str) -> str:
    return f"{SETTINGS_PREFIX}{owner_id}"


def _normalize_gpu_pool(items: Any) -> list[dict[str, str]]:
    if items is None:
        return []
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise ValueError("gpu_pool 必须是 GPU 规格数组")
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError("gpu_pool 中的每一项都必须是有效的 GPU 规格对象")
        key = spec_key(dict(item))
        if key["variant"] != "VARIANT_GPU":
            raise ValueError("自动抢卡显卡池仅支持 GPU 规格")
        sid = spec_id(key)
        if sid not in seen:
            seen.add(sid)
            result.append(key)
    return result


def allocation_retry_settings(store, owner_id: str) -> dict[str, Any]:
    base = _base_store(store)
    saved = base.get("settings", _settings_record_id(owner_id), owner_id) if base is not None else None
    enabled = bool(saved.get("enabled", False)) if isinstance(saved, Mapping) else False
    try:
        gpu_pool = _normalize_gpu_pool(saved.get("gpu_pool")) if isinstance(saved, Mapping) else []
    except ValueError:
        gpu_pool = []
    raw_interval = saved.get("retry_interval_seconds") if isinstance(saved, Mapping) else None
    interval = (
        int(raw_interval)
        if isinstance(raw_interval, int) and not isinstance(raw_interval, bool)
        and MIN_INTERVAL_SECONDS <= raw_interval <= MAX_INTERVAL_SECONDS
        else DEFAULT_INTERVAL_SECONDS
    )
    raw_max = saved.get("max_retries") if isinstance(saved, Mapping) else None
    max_retries = (
        int(raw_max)
        if isinstance(raw_max, int) and not isinstance(raw_max, bool)
        and MIN_MAX_RETRIES <= raw_max <= MAX_MAX_RETRIES
        else DEFAULT_MAX_RETRIES
    )
    return {
        "enabled": enabled,
        "gpu_pool": gpu_pool,
        "retry_interval_seconds": interval,
        "max_retries": max_retries,
        "updated_at": saved.get("updated_at") if isinstance(saved, Mapping) else None,
    }


def save_allocation_retry_settings(
    store, owner_id: str, body: Mapping[str, Any], *, now: float | None = None
) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise ValueError("配置参数必须是对象")
    unknown = set(body.keys()) - {"enabled", "gpu_pool", "retry_interval_seconds", "max_retries"}
    if unknown:
        raise ValueError("包含不支持的配置字段")
    current = allocation_retry_settings(store, owner_id)
    enabled = body.get("enabled", current["enabled"])
    if type(enabled) is not bool:
        raise ValueError("enabled 必须为布尔值")
    gpu_pool = _normalize_gpu_pool(body.get("gpu_pool", current["gpu_pool"]))
    interval = body.get("retry_interval_seconds", current["retry_interval_seconds"])
    if type(interval) is not int or not (MIN_INTERVAL_SECONDS <= interval <= MAX_INTERVAL_SECONDS):
        raise ValueError(f"重试间隔必须为 {MIN_INTERVAL_SECONDS} ~ {MAX_INTERVAL_SECONDS} 之间的整数秒")
    max_retries = body.get("max_retries", current["max_retries"])
    if type(max_retries) is not int or not (MIN_MAX_RETRIES <= max_retries <= MAX_MAX_RETRIES):
        raise ValueError(f"最大重试次数必须为 {MIN_MAX_RETRIES} ~ {MAX_MAX_RETRIES} 之间的整数")

    base = _base_store(store)
    ident = _settings_record_id(owner_id)
    ts = int(time.time() if now is None else now)
    payload = {
        "enabled": enabled,
        "gpu_pool": gpu_pool,
        "retry_interval_seconds": interval,
        "max_retries": max_retries,
        "updated_at": ts,
    }
    with base.admission_lock() as acquired:
        if not acquired:
            raise RuntimeError("自动排队抢卡策略正在保存，请稍后重试")
        existing = base.get("settings", ident, owner_id)
        if existing:
            base.update("settings", ident, payload, owner_id)
        else:
            base.create("settings", owner_id, payload, record_id=ident)
    return copy.deepcopy(payload)


def format_spec_label(raw: Mapping[str, Any] | None) -> str:
    if not isinstance(raw, Mapping):
        return "GPU"
    inner = raw.get("key") if isinstance(raw.get("key"), Mapping) else raw
    if not isinstance(inner, Mapping):
        return "GPU"
    acc = str(inner.get("accelerator") or "GPU").upper()
    if acc in _HIGH_MEM_ONLY_ACCELERATORS:
        return f"{acc} · 标准配置"
    shape = str(inner.get("shape") or "").upper()
    shape_label = "高系统内存" if "HIGHMEM" in shape else "标准系统内存"
    return f"{acc} · {shape_label}"


def _normalize_spec_dict(raw: Any) -> dict[str, str] | None:
    if not isinstance(raw, Mapping):
        return None
    inner = raw.get("key") if isinstance(raw.get("key"), Mapping) else raw
    if not isinstance(inner, Mapping):
        return None
    try:
        key = spec_key(dict(inner))
    except ValueError:
        return None
    return key if key.get("variant") == "VARIANT_GPU" else None


def is_auto_account_job(job: Mapping[str, Any]) -> bool:
    if isinstance(job.get("auto_select_account"), bool):
        return bool(job["auto_select_account"])
    policy = job.get("execution_policy") if isinstance(job.get("execution_policy"), Mapping) else {}
    requested = job.get("requested_account_id") or policy.get("account_id")
    return not bool(requested)


def is_reverse_job(job: Mapping[str, Any]) -> bool:
    return isinstance(job, Mapping) and job.get("job_kind") == "image_reverse"


def is_training_job(job: Mapping[str, Any]) -> bool:
    return isinstance(job, Mapping) and job_pool(job) == POOL_TRAINING


def is_fizgig_native_job(job: Mapping[str, Any]) -> bool:
    if not isinstance(job, Mapping):
        return False
    snapshot = job.get("snapshot") if isinstance(job.get("snapshot"), Mapping) else {}
    return bool(
        job.get("job_kind") == "fizgig_native"
        or job.get("workflow_key") == "tool/fizgig-native"
        or snapshot.get("fizgig_native") is True
    )


def is_smoke_job(job: Mapping[str, Any]) -> bool:
    if not isinstance(job, Mapping):
        return False
    snapshot = job.get("snapshot") if isinstance(job.get("snapshot"), Mapping) else {}
    return bool(
        job.get("workflow_smoke") is True
        or snapshot.get("workflow_smoke") is True
        or job.get("system_smoke") is True
        or snapshot.get("system_smoke") is True
        or job.get("model_id") == "system-cuda-smoke"
        or job.get("workflow_key") == "system/cuda-smoke"
    )


def _notification_pool(job: Mapping[str, Any]) -> str:
    if is_fizgig_native_job(job):
        return "fizgig_native"
    if is_training_job(job):
        return "lora_train"
    if is_reverse_job(job):
        return "image_reverse"
    return job_pool(job)


def _is_gpu_requested_spec(job: Mapping[str, Any]) -> bool:
    policy = job.get("execution_policy") if isinstance(job.get("execution_policy"), Mapping) else {}
    snapshot = job.get("snapshot") if isinstance(job.get("snapshot"), Mapping) else {}
    manifest = snapshot.get("manifest") if isinstance(snapshot.get("manifest"), Mapping) else {}
    raw = (
        job.get("initial_requested_spec")
        or job.get("requested_spec")
        or policy.get("compute_spec")
        or manifest.get("compute_spec")
    )
    if raw is None:
        return True
    return _normalize_spec_dict(raw) is not None


def is_retry_eligible_job(job: Mapping[str, Any]) -> bool:
    if not isinstance(job, Mapping):
        return False
    policy = job.get("execution_policy") if isinstance(job.get("execution_policy"), Mapping) else {}
    provider = job.get("provider") or policy.get("provider") or "mock"
    if provider != "colab":
        return False
    if job.get("recovery_plan_id"):
        return False
    if job.get("allow_allocation_retry") is False:
        return False
    if (
        job.get("runtime_origin") == "external_adopted"
        or policy.get("runtime_origin") == "external_adopted"
        or (job.get("snapshot") or {}).get("runtime_origin") == "external_adopted"
    ):
        return False
    if job.get("cancel_requested"):
        return False
    if job.get("allocation_confirmed_ready") is True:
        return False
    pool = job_pool(job)
    if pool not in {POOL_NATIVE, POOL_REVERSE, POOL_TRAINING}:
        return False
    if pool == POOL_TRAINING:
        if (
            job.get("hot_reuse") is True
            or policy.get("hot_reuse") is True
            or job.get("reused_from_instance_id")
            or policy.get("reused_from_instance_id")
        ):
            return False
        if not _is_gpu_requested_spec(job):
            return False
    elif is_reverse_job(job):
        req = job.get("reverse_request") if isinstance(job.get("reverse_request"), Mapping) else {}
        if req.get("borrowed_native") is True or req.get("target_mode") == "reuse_instance":
            return False
        if not _is_gpu_requested_spec(job):
            return False
    elif not _is_gpu_requested_spec(job):
        return False
    reuse_action = str(policy.get("reuse_action") or job.get("reuse_action") or "auto")
    if reuse_action == "reuse":
        return False
    if job.get("requested_instance_id") or policy.get("instance_id"):
        return False
    if job.get("selection_reason") in {"reuse_idle", "requested_instance", "requested_ephemeral_standby"}:
        return False
    return True


def classify_allocation_error(
    error_code: str | None,
    error_message: str | None = None,
    error_details: Mapping[str, Any] | None = None,
) -> str:
    """Classify an allocation failure for auto-queue retry.

    Returns one of: ``"global_fatal"``, ``"account_fatal"``, ``"spec_ineligible"``, ``"retryable"``.
    """
    code = str(error_code or "").strip()
    msg = str(error_message or "").lower()
    details = error_details if isinstance(error_details, Mapping) else {}
    http_status = details.get("http_status")
    outcome = str(details.get("outcome") or "").strip().upper()
    category = str(details.get("category") or "").strip().lower()

    if code == "colab_rate_limited" or http_status == 429:
        return "global_fatal"
    if code in {"gpu_spec_ineligible", "ACCOUNT_SPEC_ALLOCATION_DISABLED"} or (
        code == "gpu_spec_invalid" and category == "spec_ineligible"
    ):
        return "spec_ineligible"
    if code in GLOBAL_FATAL_CODES:
        return "global_fatal"
    if code in ACCOUNT_FATAL_CODES:
        return "account_fatal"
    if http_status in {401, 403, 412}:
        return "account_fatal"
    if outcome and (
        outcome in ACCOUNT_FATAL_OUTCOMES
        or any(k in outcome for k in ("DENYLIST", "BANNED", "RESTRICTED", "QUOTA_EXCEEDED", "TOO_MANY"))
    ):
        return "account_fatal"
    if code in RETRYABLE_ALLOCATION_CODES or http_status in {500, 502, 503, 504}:
        return "retryable"
    if category in {"capacity", "timeout", "network", "upstream"}:
        return "retryable"
    if "no_runtimes" in msg or "quota_denied_requested_variants" in msg:
        return "retryable"
    return "global_fatal"


def build_candidate_specs(
    store,
    owner_id: str,
    job: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Build ordered candidate GPU list: [selected_spec, *(gpu_pool sorted low->high by GPU order table)].

    - Smoke jobs (workflow_smoke / system_smoke): NEVER switch GPU pool; only retry the selected spec.
    - Image reverse jobs: upward-only GPU pool switching (strictly higher than selected spec in GPU order table)
      filtered by reverse model hardware eligibility.
    - Creation pool: any pool spec below workflow default or failing compute_requirements is filtered out.
    """
    order_table = gpu_spec_order_settings(store, owner_id)["ordered_specs"]
    policy = job.get("execution_policy") if isinstance(job.get("execution_policy"), Mapping) else {}
    manifest = (job.get("snapshot") or {}).get("manifest") if isinstance(job.get("snapshot"), Mapping) else {}
    manifest = manifest if isinstance(manifest, Mapping) else {}

    initial_raw = (
        job.get("initial_requested_spec")
        or job.get("requested_spec")
        or policy.get("compute_spec")
        or manifest.get("compute_spec")
    )
    initial = _normalize_spec_dict(initial_raw)
    if job_allocation_channel(job) == "colab_rest":
        # REST channel strictly locks the requested GPU spec: never upgrade or downgrade.
        return [initial] if initial else []
    if is_smoke_job(job):
        return [initial] if initial else []

    initial_sid = spec_id(initial) if initial else None

    pool_raw = cfg.get("gpu_pool") or []
    rest_entries: list[tuple[int, int, dict[str, str]]] = []
    seen: set[str] = {initial_sid} if initial_sid else set()
    for idx, item in enumerate(pool_raw):
        norm = _normalize_spec_dict(item)
        if norm is None:
            continue
        sid = spec_id(norm)
        if sid in seen:
            continue
        seen.add(sid)
        rank = spec_rank(norm, order_table)
        rest_entries.append((rank if rank is not None else 10**6, idx, norm))

    rest_entries.sort(key=lambda entry: (entry[0], entry[1]))
    ordered_rest = [entry[2] for entry in rest_entries]

    reverse = is_reverse_job(job)
    training = is_training_job(job)
    reverse_models: list[dict[str, Any]] = []
    if reverse:
        from .reverse_models import MODELS, check_reverse_models_compute_eligibility, reverse_job_model_keys

        reverse_models = [MODELS[k] for k in reverse_job_model_keys(job) if k in MODELS]

    min_training_vram = 0
    if training:
        from .train_repository import spec_meets_training_vram, training_min_vram_gb

        min_training_vram = training_min_vram_gb(job)

    candidates: list[dict[str, str]] = []
    if initial is not None:
        if not training or spec_meets_training_vram(initial, min_training_vram):
            candidates.append(initial)
    for candidate in ordered_rest:
        if reverse:
            if initial is not None and compare_specs(candidate, initial, order_table) != "higher":
                continue
            if reverse_models and not check_reverse_models_compute_eligibility(reverse_models, {"key": candidate})[0]:
                continue
        elif training:
            if initial is not None and compare_specs(candidate, initial, order_table) != "higher":
                continue
            if not spec_meets_training_vram(candidate, min_training_vram):
                continue
        candidates.append(candidate)
    return candidates


def _account_row_usable(row: GpuAccountRow, owner_id: str, project_id: str | None) -> bool:
    if row.owner_id != owner_id:
        return False
    data = row.data or {}
    from .account_health import is_colab_account_schedulable

    if data.get("archived"):
        return False
    if data.get("colab_auth_state") is not None:
        return is_colab_account_schedulable(data, project_id=project_id)[0]
    status = data.get("auth_status", data.get("status", data.get("connection_status", "connected")))
    connected = data.get("connected", status == "connected")
    if connected is not True or data.get("enabled", True) is not True or data.get("disabled", False) is True:
        return False
    if data.get("allow_allocation", True) is not True:
        return False
    acct_provider = data.get("provider")
    if acct_provider not in {None, "colab", "google"}:
        return False
    return True


def _colab_connected_account_ids_in_tx(session, owner_id: str) -> set[str] | None:
    """Return set of account_ids with live Colab credentials, or None if no Colab creds exist in DB (test stub mode)."""
    rows = session.scalars(select(GpuCredentialRow).where(GpuCredentialRow.owner_id == owner_id)).all()
    from .account_health import credential_state
    from .accounts import AccountService

    if not rows:
        import os

        if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("STUDIO_OFFLINE_TEST") == "1":
            return None
    return {
        row.account_id or (row.data or {}).get("account_id") or AccountService.default_account_id(owner_id)
        for row in rows
        if (row.data or {}).get("purpose") == "colab" and credential_state("colab", row.data)[0] == "healthy"
    }


def _resolve_candidate_accounts_in_tx(
    repo,
    session,
    owner_id: str,
    job: Mapping[str, Any],
    *,
    now: float,
    excluded_ids: set[str],
    preferred_order: Sequence[str] = (),
    candidate_specs: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[str], dict[str, str], str | None, dict[str, dict[str, str]]]:
    """Return (ordered_account_ids, alias_map, global_stop_reason, cu_excluded_reasons)."""
    auto_select = is_auto_account_job(job)
    project_id = job.get("project_id")
    from .account_selection import (
        STRATEGY_MAX_BALANCE,
        extract_job_strategy,
        order_accounts_in_tx,
    )
    from .native_connection import SSH, resolve_lease_connection_mode
    from .repository import GpuAllocationCursorRow

    native_ssh = resolve_lease_connection_mode(job) == SSH or is_fizgig_native_job(job)
    strategy = extract_job_strategy(job)
    acct_rows = session.scalars(select(GpuAccountRow).where(GpuAccountRow.owner_id == owner_id)).all()
    alias_map: dict[str, str] = {}
    by_id: dict[str, GpuAccountRow] = {}
    for row in acct_rows:
        data = row.data or {}
        aid = str(data.get("account_id") or row.id)
        by_id[aid] = row
        alias_map[aid] = str(data.get("alias") or data.get("label") or aid)

    colab_connected = _colab_connected_account_ids_in_tx(session, owner_id)

    if auto_select and strategy == STRATEGY_MAX_BALANCE and not native_ssh:
        locked_max = (
            job.get("account_id")
            or job.get("retry_target_account_id")
            or (preferred_order[0] if preferred_order else None)
        )
        if isinstance(locked_max, str) and locked_max:
            if locked_max in excluded_ids:
                raw_ids = []
            else:
                row = by_id.get(locked_max)
                if row is not None and _account_row_usable(row, owner_id, project_id) and (
                    colab_connected is None or locked_max in colab_connected
                ):
                    raw_ids = [locked_max]
                else:
                    raw_ids = []
        else:
            raw_ids = sorted(
                aid
                for aid, row in by_id.items()
                if aid not in excluded_ids
                and _account_row_usable(row, owner_id, project_id)
                and (colab_connected is None or aid in colab_connected)
            )
    elif auto_select:
        raw_ids = sorted(
            aid
            for aid, row in by_id.items()
            if aid not in excluded_ids
            and _account_row_usable(row, owner_id, project_id)
            and (colab_connected is None or aid in colab_connected)
        )
    else:
        policy = job.get("execution_policy") if isinstance(job.get("execution_policy"), Mapping) else {}
        pinned = job.get("requested_account_id") or job.get("account_id") or policy.get("account_id")
        if not isinstance(pinned, str) or not pinned or pinned in excluded_ids:
            raw_ids = []
        else:
            row = by_id.get(pinned)
            if row is not None and _account_row_usable(row, owner_id, project_id) and (
                colab_connected is None or pinned in colab_connected
            ):
                raw_ids = [pinned]
            else:
                raw_ids = []

    guard = CuGuardService(repo, lambda: now)
    guard_state = guard.state_in(session, owner_id)
    if guard_state.get("soft_tripped"):
        return (
            [],
            alias_map,
            str(guard_state.get("daily_message") or "已触发今日 CU 上限熔断，停止自动排队抢卡"),
            {},
        )
    hard_map = {
        str(item["account_id"]): str(guard_state.get("message") or "账号余额已触及底线熔断")
        for item in (guard_state.get("hard_tripped_accounts") or [])
        if isinstance(item, Mapping) and item.get("account_id")
    }
    cu_excluded: dict[str, dict[str, str]] = {}
    filtered: list[str] = []
    if native_ssh:
        from . import ccu, native_admission
        from .account_health import account_credential, is_drive_account_usable
        from .colab import is_cli_tunnel_credential

        credentials = [repo._row(row) for row in session.scalars(
            select(GpuCredentialRow).where(GpuCredentialRow.owner_id == owner_id)
        )]
        for aid in raw_ids:
            acct_row_dict = repo._row(by_id[aid])
            if not is_cli_tunnel_credential(account_credential(acct_row_dict, "colab", credentials)):
                reason = native_admission.CLI_REQUIRED
            else:
                reason = native_admission.balance_reason(ccu.setting(session, ccu._snapshot_key(owner_id, aid)))
            if reason in {native_admission.CLI_REQUIRED, native_admission.CU_REQUIRED}:
                cu_excluded[aid] = {"alias": alias_map.get(aid, aid), "code": reason,
                                    "reason": native_admission.MESSAGES[reason]}
                continue
            if credentials:
                drive_aid = acct_row_dict.get("drive_account_id") or aid
                drive_row_obj = by_id.get(drive_aid)
                drive_row = repo._row(drive_row_obj) if drive_row_obj is not None else {"id": drive_aid, "owner_id": owner_id}
                drive_cred = account_credential(drive_row, "drive", credentials)
                drive_ok, drive_code = is_drive_account_usable(drive_row, drive_credential=drive_cred)
                if not drive_ok:
                    cu_excluded[aid] = {
                        "alias": alias_map.get(aid, aid),
                        "code": drive_code or "DRIVE_ACCOUNT_NOT_CONNECTED",
                        "reason": "账号未连接有效的 Google Drive 授权",
                    }
    for aid in raw_ids:
        if aid in cu_excluded:
            continue
        if aid in hard_map:
            cu_excluded[aid] = {
                "alias": alias_map.get(aid, aid),
                "code": "CU_BALANCE_FLOOR_REACHED",
                "reason": hard_map[aid],
            }
            continue
        if candidate_specs:
            from .account_health import account_allows_allocation_spec

            row_data = by_id[aid].data or {}
            if not any(account_allows_allocation_spec(row_data, spec) for spec in candidate_specs):
                continue
        filtered.append(aid)

    if auto_select and filtered:
        strategy_ordered = order_accounts_in_tx(
            session,
            filtered,
            owner_id,
            project_id,
            strategy=strategy,
            provider="colab",
            id_of=lambda aid: aid,
            cursor_model=GpuAllocationCursorRow,
            advance_cursor=False,
        )
    else:
        strategy_ordered = filtered

    if auto_select and strategy == STRATEGY_MAX_BALANCE:
        return strategy_ordered[:1], alias_map, None, cu_excluded

    # Preserve stable rotation order starting from preferred_order, followed by strategy order.
    ordered: list[str] = []
    seen: set[str] = set()
    for aid in preferred_order:
        if aid in strategy_ordered and aid not in seen:
            seen.add(aid)
            ordered.append(aid)
    for aid in strategy_ordered:
        if aid not in seen:
            seen.add(aid)
            ordered.append(aid)
    return ordered, alias_map, None, cu_excluded


def job_max_allocation_attempts(job: Mapping[str, Any] | None) -> int | None:
    """Return explicit per-job total allocation attempt limit (1..MAX_MAX_RETRIES) if configured."""
    if not isinstance(job, Mapping):
        return None
    raw = job.get("max_allocation_attempts")
    if raw is None and isinstance(job.get("execution_policy"), Mapping):
        raw = job["execution_policy"].get("max_allocation_attempts")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return min(raw, MAX_MAX_RETRIES)
    return None


def effective_max_retries(job: Mapping[str, Any] | None, cfg: Mapping[str, Any]) -> int:
    """Return effective retry budget (excluding initial attempt), respecting per-job max_allocation_attempts."""
    global_max = int(cfg["max_retries"])
    per_job_attempts = job_max_allocation_attempts(job)
    if per_job_attempts is not None:
        return max(0, min(per_job_attempts - 1, MAX_MAX_RETRIES))
    return global_max


def public_allocation_retry(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    keys = (
        "enabled",
        "active",
        "phase",
        "allocation_channel",
        "attempt",
        "retries_used",
        "max_retries",
        "max_allocation_attempts",
        "total_attempts_used",
        "max_total_attempts",
        "max_attempts_per_account",
        "attempts_by_account",
        "cooldown_until",
        "cooldown_scope",
        "earliest_recovery_at",
        "cu_unverified_retries",
        "cu_unverified_max_retries",
        "interval_seconds",
        "next_retry_at",
        "candidate_specs",
        "current_spec",
        "current_account_id",
        "current_account_alias",
        "next_spec",
        "next_account_id",
        "next_account_alias",
        "excluded_accounts",
        "last_error_code",
        "last_error_message",
        "last_failed_spec",
        "last_failed_account_id",
        "last_failed_account_alias",
        "stop_reason",
        "updated_at",
    )
    out = {k: copy.deepcopy(raw[k]) for k in keys if k in raw}
    if "history" in raw and isinstance(raw["history"], list):
        out["history"] = copy.deepcopy(raw["history"][-10:])
    return out or None


def sync_attempt_state(
    repo,
    job: dict[str, Any],
    *,
    now: float,
    spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Ensure allocation_retry metadata reflects the currently executing allocation attempt."""
    if not is_retry_eligible_job(job):
        return job
    owner_id = job.get("owner_id")
    if not owner_id:
        return job
    base = _base_store(repo)
    channel = job_allocation_channel(job)
    is_rest = channel == "colab_rest"
    if is_rest:
        from .colab_rest_quota import effective_rest_max_attempts

        cfg = rest_allocation_retry_settings(base, owner_id)
    else:
        cfg = allocation_retry_settings(base, owner_id)
    existing = job.get("allocation_retry") if isinstance(job.get("allocation_retry"), Mapping) else None
    if not cfg["enabled"] and not existing:
        return job

    candidates = build_candidate_specs(base, owner_id, job, cfg)
    cur_spec = _normalize_spec_dict(spec or job.get("requested_spec")) or (candidates[0] if candidates else None)
    cur_acct = job.get("account_id") or job.get("retry_target_account_id") or job.get("requested_account_id")
    cur_alias = job.get("account_alias_snapshot")
    if not cur_alias and cur_acct:
        acct_row = repo.get("accounts", cur_acct, owner_id) if hasattr(repo, "get") else None
        if isinstance(acct_row, Mapping):
            cur_alias = acct_row.get("alias") or acct_row.get("label") or cur_acct

    per_job_attempts = job_max_allocation_attempts(job)
    if is_rest:
        eff_max_total = effective_rest_max_attempts(job, cfg)
        eff_max_retries = max(0, eff_max_total - 1)
        interval_sec = int(cfg["min_post_interval_seconds"])
    else:
        eff_max_total = None
        eff_max_retries = effective_max_retries(job, cfg)
        interval_sec = int(cfg["retry_interval_seconds"])
    if existing is None:
        account_order = [cur_acct] if isinstance(cur_acct, str) and cur_acct else []
        state = {
            "enabled": bool(cfg["enabled"]),
            "active": True,
            "phase": "allocating",
            "allocation_channel": channel,
            "attempt": 1,
            "retries_used": 0,
            "max_retries": eff_max_retries,
            **({"max_allocation_attempts": per_job_attempts} if per_job_attempts is not None else {}),
            **(
                {
                    "total_attempts_used": 0,
                    "max_total_attempts": eff_max_total,
                    "max_attempts_per_account": int(cfg["max_attempts_per_account"]),
                    "attempts_by_account": {},
                    "cooldown_until": None,
                    "cooldown_scope": None,
                    "earliest_recovery_at": None,
                }
                if is_rest
                else {}
            ),
            "cu_unverified_retries": 0,
            "cu_unverified_max_retries": CU_UNVERIFIED_MAX_CONSECUTIVE,
            "cu_unverified_since": None,
            "interval_seconds": interval_sec,
            "attempt_started_at": float(now),
            "next_retry_at": None,
            "candidate_specs": candidates,
            "account_order": account_order,
            "current_spec": cur_spec,
            "current_account_id": cur_acct,
            "current_account_alias": cur_alias,
            "next_spec": None,
            "next_account_id": None,
            "next_account_alias": None,
            "excluded_accounts": {},
            "ineligible_pairs": [],
            "last_error_code": None,
            "last_error_message": None,
            "last_failed_spec": None,
            "last_failed_account_id": None,
            "last_failed_account_alias": None,
            "stop_reason": None,
            "history": [],
            "updated_at": now,
        }
    else:
        state = copy.deepcopy(dict(existing))
        prev_started = state.get("attempt_started_at")
        attempt_started_at = (
            float(prev_started)
            if existing.get("phase") == "allocating" and prev_started is not None
            else float(now)
        )
        state.update(
            enabled=bool(cfg["enabled"]),
            active=True,
            phase="allocating",
            allocation_channel=channel,
            max_retries=eff_max_retries,
            **({"max_allocation_attempts": per_job_attempts} if per_job_attempts is not None else {}),
            **(
                {
                    "total_attempts_used": int(state.get("total_attempts_used") or 0),
                    "max_total_attempts": eff_max_total,
                    "max_attempts_per_account": int(cfg["max_attempts_per_account"]),
                    "attempts_by_account": dict(state.get("attempts_by_account") or {}),
                }
                if is_rest
                else {}
            ),
            cu_unverified_retries=int(state.get("cu_unverified_retries") or 0),
            cu_unverified_max_retries=CU_UNVERIFIED_MAX_CONSECUTIVE,
            cu_unverified_since=state.get("cu_unverified_since"),
            interval_seconds=interval_sec,
            attempt_started_at=attempt_started_at,
            next_retry_at=None,
            candidate_specs=candidates or state.get("candidate_specs") or [],
            current_spec=cur_spec,
            current_account_id=cur_acct,
            current_account_alias=cur_alias,
            next_spec=None,
            next_account_id=None,
            next_account_alias=None,
            updated_at=now,
        )
        if isinstance(cur_acct, str) and cur_acct and cur_acct not in (state.get("account_order") or []):
            state["account_order"] = [*(state.get("account_order") or []), cur_acct]

    patch: dict[str, Any] = {"allocation_retry": state}
    if not job.get("initial_requested_spec") and cur_spec is not None:
        patch["initial_requested_spec"] = {"key": cur_spec}
    return repo.update("jobs", job["id"], patch, owner_id)


def mark_reconciling(
    repo,
    job: dict[str, Any],
    *,
    now: float,
    error_code: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    existing = job.get("allocation_retry")
    if not isinstance(existing, Mapping) or not existing.get("active"):
        return job
    state = copy.deepcopy(dict(existing))
    state["phase"] = "reconciling"
    state["next_retry_at"] = None
    if error_code:
        state["last_error_code"] = error_code
    if error_message:
        state["last_error_message"] = error_message
    state["updated_at"] = now
    return repo.update("jobs", job["id"], {"allocation_retry": state}, job.get("owner_id"))


def sync_training_allocation_result(
    repo,
    job: Mapping[str, Any],
    *,
    actual_spec: Mapping[str, Any] | None = None,
) -> None:
    """Persist resolved actual_spec and final account_id back to instance, train_runs & fizgig_sessions."""
    if not is_training_job(job):
        return
    owner_id = job.get("owner_id")
    job_id = job.get("id")
    if not owner_id or not job_id:
        return
    norm = _normalize_spec_dict(actual_spec or job.get("actual_spec") or job.get("requested_spec"))
    account_id = job.get("account_id")
    instance_id = job.get("instance_id")
    lease_id = job.get("lease_id")
    unit_rate = job.get("unit_rate")
    store = _base_store(repo)
    if norm is not None and job.get("actual_spec") != norm and hasattr(repo, "update"):
        repo.update("jobs", job_id, {"actual_spec": copy.deepcopy(norm)}, owner_id)
    if instance_id and norm is not None and hasattr(repo, "get") and hasattr(repo, "update"):
        inst = repo.get("instances", instance_id, owner_id)
        if inst is not None and inst.get("actual_spec") != norm:
            repo.update("instances", instance_id, {"actual_spec": copy.deepcopy(norm)}, owner_id)
    if hasattr(store, "db_lock") and hasattr(store, "Session"):
        from .train_repository import sync_training_allocation_in_tx

        with store.db_lock(), store.Session.begin() as session:
            store.begin_immediate(session)
            sync_training_allocation_in_tx(
                session,
                owner_id,
                job_id,
                actual_spec=norm,
                account_id=account_id if isinstance(account_id, str) and account_id else None,
                instance_id=instance_id if isinstance(instance_id, str) and instance_id else None,
                lease_id=lease_id if isinstance(lease_id, str) and lease_id else None,
                unit_rate=float(unit_rate) if isinstance(unit_rate, (int, float)) and not isinstance(unit_rate, bool) else None,
            )


def mark_succeeded(
    repo,
    job: dict[str, Any],
    *,
    now: float,
    actual_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    existing = job.get("allocation_retry")
    if not isinstance(existing, Mapping):
        return job
    state = copy.deepcopy(dict(existing))
    state["active"] = False
    state["phase"] = "succeeded"
    if state.get("allocation_channel") == "colab_rest" or job.get("allocation_channel") == "colab_rest":
        from .colab_rest_quota import job_attempts_in_tx

        store = _base_store(repo)
        with store.db_lock(), store.Session() as session:
            attempts = job_attempts_in_tx(session, job["owner_id"], job["id"])
        state.update(total_attempts_used=sum(attempts.values()), attempts_by_account=attempts)
    state["next_retry_at"] = None
    state["next_spec"] = None
    state["next_account_id"] = None
    state["next_account_alias"] = None
    state["cu_unverified_retries"] = 0
    state["cu_unverified_since"] = None
    norm_actual: dict[str, str] | None = None
    if actual_spec:
        norm = _normalize_spec_dict(actual_spec)
        if norm:
            state["current_spec"] = norm
            norm_actual = norm
    if norm_actual is None and isinstance(state.get("current_spec"), Mapping):
        norm_actual = _normalize_spec_dict(state.get("current_spec"))
    if job.get("account_id"):
        state["current_account_id"] = job["account_id"]
    if job.get("account_alias_snapshot"):
        state["current_account_alias"] = job["account_alias_snapshot"]
    state["updated_at"] = now
    job_patch: dict[str, Any] = {"allocation_retry": state}
    if norm_actual is not None:
        job_patch["actual_spec"] = copy.deepcopy(norm_actual)
    updated = repo.update("jobs", job["id"], job_patch, job.get("owner_id"))
    if is_training_job(updated) and updated.get("owner_id"):
        sync_training_allocation_result(
            repo,
            updated,
            actual_spec=norm_actual or _normalize_spec_dict(updated.get("requested_spec")),
        )
    if (int(state.get("retries_used") or 0) > 0 or int(state.get("attempt") or 1) > 1) and job.get("owner_id"):
        from app import telegram_notify

        telegram_notify.notify_allocation_retry(
            repo,
            job["owner_id"],
            succeeded=True,
            job_id=job["id"],
            pool=_notification_pool(job),
            spec=state.get("current_spec") or actual_spec,
            account_label=state.get("current_account_alias") or state.get("current_account_id"),
            retries_used=max(int(state.get("retries_used") or 0), int(state.get("attempt") or 1) - 1),
            max_retries=state.get("max_retries"),
            project_id=job.get("project_id"),
            now=now,
        )
    return updated


def mark_cancelled(
    repo,
    job: dict[str, Any],
    *,
    now: float,
    reason: str = "用户手动停止排队抢卡",
) -> dict[str, Any]:
    existing = job.get("allocation_retry")
    if not isinstance(existing, Mapping):
        return job
    state = copy.deepcopy(dict(existing))
    state["active"] = False
    state["phase"] = "cancelled"
    state["next_retry_at"] = None
    state["stop_reason"] = reason
    state["updated_at"] = now
    return repo.update("jobs", job["id"], {"allocation_retry": state}, job.get("owner_id"))


def _pick_next_pair(
    accounts: Sequence[str],
    specs: Sequence[dict[str, str]],
    *,
    last_account_id: str | None,
    last_spec_id: str | None,
    ineligible_pairs: set[str],
) -> tuple[str, dict[str, str]] | None:
    """Account-first, then GPU low->high traversal over (account, spec) matrix."""
    matrix: list[tuple[str, dict[str, str], str]] = []
    for spec in specs:
        sid = spec_id(spec)
        for aid in accounts:
            matrix.append((aid, spec, f"{aid}|{sid}"))
    if not matrix:
        return None

    # Find the exact position of the just-failed (account, spec) pair, or match by spec if account was excluded.
    start_idx = 0
    found_exact = False
    if last_account_id and last_spec_id:
        target = f"{last_account_id}|{last_spec_id}"
        for idx, (_, _, pair_key) in enumerate(matrix):
            if pair_key == target:
                start_idx = (idx + 1) % len(matrix)
                found_exact = True
                break
    if not found_exact and last_spec_id:
        # Failed account was excluded: continue trying remaining accounts for the SAME spec first!
        for idx, (_, spec, _) in enumerate(matrix):
            if spec_id(spec) == last_spec_id:
                start_idx = idx
                break

    for offset in range(len(matrix)):
        aid, spec, pair_key = matrix[(start_idx + offset) % len(matrix)]
        if pair_key not in ineligible_pairs:
            return aid, spec
    return None


def _recalculate_cost_fields(repo, session, owner_id: str, jdata: Mapping[str, Any], next_spec: dict[str, str]) -> dict[str, Any]:
    cfg = GpuConfig.from_env()
    dyn_rates = dynamic_rate_map(None, owner_id, session=session)
    pool = job_pool(jdata)
    if pool == POOL_NATIVE:
        rate = minute_rate({"key": next_spec}, fallback_rate=cfg.unit_rate, dynamic_rates=dyn_rates)
        return {"unit_rate": rate}
    if pool == POOL_TRAINING:
        from app.config import settings

        rate = minute_rate({"key": next_spec}, fallback_rate=cfg.unit_rate, dynamic_rates=dyn_rates)
        cap = int(jdata.get("max_runtime_minutes") or settings.lora_train_max_runtime_minutes)
        units = round(rate * cap, 4) if rate is not None else None
        return {"unit_rate": rate, "estimated_units": units}
    if is_reverse_job(jdata) or jdata.get("system_smoke") is True or (
        isinstance(jdata.get("snapshot"), Mapping) and jdata["snapshot"].get("system_smoke") is True
    ):
        rate = minute_rate({"key": next_spec}, fallback_rate=cfg.unit_rate, dynamic_rates=dyn_rates)
        cap = int(jdata.get("max_runtime_minutes") or cfg.max_runtime_minutes)
        units = round(rate * cap, 4) if rate is not None else None
        return {"unit_rate": rate, "estimated_units": units}
    manifest = (jdata.get("snapshot") or {}).get("manifest") if isinstance(jdata.get("snapshot"), Mapping) else {}
    manifest = manifest if isinstance(manifest, Mapping) else {}
    params = (jdata.get("snapshot") or {}).get("resolved_params") or jdata.get("params") or {}
    picked = mode_param(manifest) if manifest else None
    mode = params.get(picked[0]) if picked else None
    cap = int(jdata.get("max_runtime_minutes") or cfg.max_runtime_minutes)
    units, rate = estimate_units(
        repo,
        owner_id,
        str(jdata.get("workflow_key") or ""),
        manifest,
        next_spec,
        cap,
        mode=mode,
        fallback_rate=cfg.unit_rate,
        dynamic_rates=dyn_rates,
        session=session,
    )
    if units is not None and rate is not None:
        units = round(min(units * length_factor(manifest, params), cap * rate), 3)
    return {"unit_rate": rate, "estimated_units": units}


def _emit_event_in_tx(
    session,
    owner_id: str,
    project_id: str | None,
    job_id: str,
    state: str,
    message: str,
) -> None:
    session.add(
        GpuEventRow(
            id=str(uuid.uuid4()),
            owner_id=owner_id,
            project_id=project_id,
            state=state,
            version=0,
            data={"job_id": job_id, "state": state, "message": str(message)[:500]},
            created_at=utcnow(),
            updated_at=utcnow(),
        )
    )


def _resolve_attempt_started_at(
    session,
    owner_id: str,
    jdata: Mapping[str, Any],
    lease: Mapping[str, Any] | None,
    state: Mapping[str, Any],
) -> float | None:
    """Return the epoch timestamp when the just-failed allocation attempt started."""
    raw = lease.get("create_started") if isinstance(lease, Mapping) else None
    if raw is None:
        lid = jdata.get("lease_id")
        if isinstance(lid, str) and lid:
            lrow = session.get(GpuLeaseRow, lid)
            if lrow is not None and lrow.owner_id == owner_id:
                raw = (lrow.data or {}).get("create_started")
    if raw is None:
        raw = state.get("attempt_started_at")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def maybe_defer_allocation_retry(
    repo,
    job: dict[str, Any],
    lease: dict[str, Any] | None,
    now: float,
    *,
    jitter_fn: Callable[[], float] | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    error_details: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """After an allocation failure's lease is confirmed deleted, defer the job back to
    ``waiting_for_capacity`` for its next retry attempt, or return ``None`` to finalize failure.
    """
    if not is_retry_eligible_job(job):
        return None
    if isinstance(lease, Mapping) and lease.get("runtime_origin") == "external_adopted":
        return None
    owner_id = job.get("owner_id")
    if not owner_id:
        return None
    store = _base_store(repo)
    if not (hasattr(store, "db_lock") and hasattr(store, "Session")):
        return None

    if job_allocation_channel(job) == "colab_rest":
        return _maybe_defer_rest_allocation_retry(
            repo,
            job,
            lease,
            now,
            jitter_fn=jitter_fn,
            error_code=error_code,
            error_message=error_message,
            error_details=error_details,
        )

    cfg = allocation_retry_settings(store, owner_id)
    if not cfg["enabled"]:
        return None

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job_row = session.get(GpuJobRow, job["id"])
        if job_row is None or job_row.owner_id != owner_id:
            return None
        jdata = copy.deepcopy(job_row.data or {})
        if jdata.get("cancel_requested") or jdata.get("recovery_plan_id") or jdata.get("allocation_confirmed_ready"):
            return None

        # Anti-double-GPU fence: EVERY lease belonging to this job must be confirmed deleted.
        for lrow in session.scalars(select(GpuLeaseRow).where(GpuLeaseRow.owner_id == owner_id)).all():
            if (lrow.data or {}).get("owner_job_id") == job["id"] and lrow.state != "deleted":
                return None

        err_code = error_code if error_code is not None else (jdata.get("error_code") or job.get("error_code"))
        err_msg = error_message if error_message is not None else (jdata.get("error_message") or job.get("error_message"))
        err_details = error_details if error_details is not None else (jdata.get("error_details") or job.get("error_details"))
        err_kind = classify_allocation_error(err_code, err_msg, err_details)
        is_cu_unverified = err_code == CU_UNVERIFIED_CODE

        existing = jdata.get("allocation_retry") if isinstance(jdata.get("allocation_retry"), Mapping) else {}
        state = copy.deepcopy(dict(existing))
        candidates = build_candidate_specs(store, owner_id, jdata, cfg)
        failed_spec = _normalize_spec_dict(jdata.get("requested_spec")) or (candidates[0] if candidates else None)
        failed_spec_id = spec_id(failed_spec) if failed_spec else None
        failed_acct = jdata.get("account_id") or jdata.get("retry_target_account_id") or jdata.get("requested_account_id")
        failed_alias = jdata.get("account_alias_snapshot") or failed_acct

        retries_used = int(state.get("retries_used") or 0)
        attempt = int(state.get("attempt") or 1)
        cu_unverified_retries = int(state.get("cu_unverified_retries") or 0)
        cu_unverified_since = state.get("cu_unverified_since")
        per_job_attempts = job_max_allocation_attempts(jdata)
        max_retries = effective_max_retries(jdata, cfg)
        interval_seconds = int(cfg["retry_interval_seconds"])
        excluded_accounts: dict[str, dict[str, str]] = copy.deepcopy(state.get("excluded_accounts") or {})
        raw_ineligible = state.get("ineligible_pairs") or []
        ineligible_pairs: set[str] = set()
        for pair in raw_ineligible:
            if not isinstance(pair, str) or "|" not in pair:
                continue
            aid_part, _, spec_part = pair.partition("|")
            accel_part, _, shape_part = spec_part.partition(":")
            if aid_part and accel_part:
                norm_key = _normalize_spec_dict(
                    {"variant": "VARIANT_GPU", "accelerator": accel_part, "shape": shape_part or "SHAPE_STANDARD"}
                )
                ineligible_pairs.add(f"{aid_part}|{spec_id(norm_key)}" if norm_key else pair)
        account_order: list[str] = list(state.get("account_order") or [])
        if isinstance(failed_acct, str) and failed_acct and failed_acct not in account_order:
            account_order.append(failed_acct)

        history = list(state.get("history") or [])
        history.append({
            "attempt": attempt,
            "account_id": failed_acct,
            "account_alias": failed_alias,
            "spec": failed_spec,
            "error_code": err_code,
            "error_message": str(err_msg or "")[:240],
            "kind": err_kind,
            "at": round(float(now), 1),
        })
        history = history[-MAX_HISTORY_ENTRIES:]

        def _abort(phase: str, stop_reason: str) -> None:
            state.update(
                enabled=True,
                active=False,
                phase=phase,
                attempt=attempt,
                retries_used=retries_used,
                max_retries=max_retries,
                **({"max_allocation_attempts": per_job_attempts} if per_job_attempts is not None else {}),
                cu_unverified_retries=cu_unverified_retries,
                cu_unverified_max_retries=CU_UNVERIFIED_MAX_CONSECUTIVE,
                cu_unverified_since=cu_unverified_since,
                interval_seconds=interval_seconds,
                next_retry_at=None,
                candidate_specs=candidates,
                account_order=account_order,
                excluded_accounts=excluded_accounts,
                ineligible_pairs=sorted(ineligible_pairs),
                last_error_code=err_code,
                last_error_message=err_msg,
                last_failed_spec=failed_spec,
                last_failed_account_id=failed_acct,
                last_failed_account_alias=failed_alias,
                stop_reason=stop_reason,
                history=history,
                updated_at=now,
            )
            jdata["allocation_retry"] = state
            job_row.data = jdata
            job_row.version = int(job_row.version or 0) + 1
            job_row.updated_at = utcnow()
            _emit_event_in_tx(session, owner_id, job_row.project_id, job_row.id, job_row.state, stop_reason)
            from app import telegram_notify

            telegram_notify.notify_allocation_retry(
                repo,
                owner_id,
                succeeded=False,
                job_id=job_row.id,
                pool=_notification_pool(jdata),
                retries_used=retries_used,
                max_retries=max_retries,
                reason=stop_reason,
                project_id=job_row.project_id,
                session=session,
                now=now,
            )

        if err_kind == "global_fatal":
            reason = (
                "触发 Colab 429 限流，已立即停止自动排队抢卡以保护账号"
                if (err_code == "colab_rate_limited" or (isinstance(err_details, Mapping) and err_details.get("http_status") == 429))
                else f"遇到不可重试错误（{err_code or 'fatal'}），已停止自动排队抢卡"
            )
            _abort("aborted", reason)
            return None

        if err_kind == "account_fatal":
            if isinstance(failed_acct, str) and failed_acct:
                excluded_accounts[failed_acct] = {
                    "alias": str(failed_alias or failed_acct),
                    "code": str(err_code or "account_fatal"),
                    "reason": str(err_msg or "账号异常"),
                }
                if err_code not in CREDENTIAL_FATAL_CODES | {
                    "CU_BALANCE_FLOOR_REACHED",
                    "NATIVE_SSH_CU_REQUIRED",
                    "NATIVE_SSH_CLI_REQUIRED",
                }:
                    from app import telegram_notify

                    telegram_notify.notify_account_fatal(
                        repo,
                        owner_id,
                        account_id=failed_acct,
                        account_label=str(failed_alias or failed_acct),
                        error_code=str(err_code or "account_fatal"),
                        message=str(err_msg or "账号异常"),
                        context="已移出本次自动抢卡候选账号池",
                        session=session,
                        now=now,
                    )
            if not is_auto_account_job(jdata):
                _abort("aborted", f"所选账号不可用或鉴权/配额受限（{err_code or 'account_fatal'}），已停止自动排队抢卡")
                return None
            from .account_selection import extract_job_strategy, is_single_account_strategy

            if is_single_account_strategy(extract_job_strategy(jdata)):
                _abort(
                    "aborted",
                    f"余额最多账号不可用或鉴权/配额受限（{err_code or 'account_fatal'}），按「余额最多」策略不切换其他账号，已停止自动排队抢卡",
                )
                return None

        if err_kind == "spec_ineligible":
            if isinstance(failed_acct, str) and failed_acct and failed_spec_id:
                ineligible_pairs.add(f"{failed_acct}|{failed_spec_id}")

        if is_cu_unverified:
            elapsed_unverified = (
                max(0.0, float(now) - float(cu_unverified_since))
                if isinstance(cu_unverified_since, (int, float))
                else 0.0
            )
            if cu_unverified_retries >= CU_UNVERIFIED_MAX_CONSECUTIVE:
                _abort(
                    "aborted",
                    f"连续无法确认账号 CU 余额已达上限（{cu_unverified_retries}/{CU_UNVERIFIED_MAX_CONSECUTIVE}），已停止自动排队抢卡，请检查网络或刷新余额后重试",
                )
                return None
            if cu_unverified_since is not None and elapsed_unverified >= CU_UNVERIFIED_MAX_DURATION_SECONDS:
                minutes = max(1, int(round(elapsed_unverified / 60.0)))
                _abort(
                    "aborted",
                    f"连续无法确认账号 CU 余额已持续 {minutes} 分钟，已停止自动排队抢卡，请检查网络或刷新余额后重试",
                )
                return None
        elif per_job_attempts is not None and attempt >= per_job_attempts:
            _abort("exhausted", f"已达到任务最大抢卡尝试次数（{attempt}/{per_job_attempts}），停止排队抢卡")
            return None
        elif err_kind == "retryable" and retries_used >= max_retries:
            _abort("exhausted", f"已达到最大自动重试次数（{max_retries}/{max_retries}），停止排队抢卡")
            return None

        if not candidates:
            _abort("aborted", "没有符合要求的候选 GPU 规格，已停止自动排队抢卡")
            return None

        accounts, alias_map, global_cu_stop, cu_excluded = _resolve_candidate_accounts_in_tx(
            repo,
            session,
            owner_id,
            jdata,
            now=now,
            excluded_ids=set(excluded_accounts.keys()),
            preferred_order=account_order,
            candidate_specs=candidates,
        )
        if cu_excluded:
            excluded_accounts.update(cu_excluded)
        if global_cu_stop:
            _abort("aborted", global_cu_stop)
            return None
        if not accounts:
            _abort("aborted", "当前所有可用 Google 账号均已受限、触及余额底线或未允许分配候选显卡，已停止自动排队抢卡")
            return None

        from .account_health import account_allows_allocation_spec

        effective_ineligible = set(ineligible_pairs)
        acct_rows_by_id = {
            str((r.data or {}).get("account_id") or r.id): (r.data or {})
            for r in session.scalars(select(GpuAccountRow).where(GpuAccountRow.owner_id == owner_id)).all()
        }
        for aid in accounts:
            adata = acct_rows_by_id.get(aid) or {}
            for cand_spec in candidates:
                if not account_allows_allocation_spec(adata, cand_spec):
                    effective_ineligible.add(f"{aid}|{spec_id(cand_spec)}")

        if is_cu_unverified:
            preferred_acct = failed_acct if isinstance(failed_acct, str) and failed_acct in accounts else accounts[0]
            preferred_spec = (
                failed_spec
                if failed_spec is not None and any(spec_id(s) == failed_spec_id for s in candidates)
                else candidates[0]
            )
            preferred_pair_key = f"{preferred_acct}|{spec_id(preferred_spec)}"
            if preferred_pair_key not in effective_ineligible:
                next_pair = (preferred_acct, preferred_spec)
            else:
                next_pair = _pick_next_pair(
                    accounts,
                    candidates,
                    last_account_id=None,
                    last_spec_id=failed_spec_id,
                    ineligible_pairs=effective_ineligible,
                )
        else:
            next_pair = _pick_next_pair(
                accounts,
                candidates,
                last_account_id=failed_acct if isinstance(failed_acct, str) else None,
                last_spec_id=failed_spec_id,
                ineligible_pairs=effective_ineligible,
            )
        if next_pair is None:
            _abort("aborted", "所有候选账号均不支持重试显卡池中的任何规格，已停止自动排队抢卡")
            return None

        next_acct, next_spec = next_pair
        next_alias = alias_map.get(next_acct, next_acct)
        if isinstance(failed_acct, str) and (not failed_alias or failed_alias == failed_acct):
            failed_alias = alias_map.get(failed_acct, failed_acct)
            if history:
                history[-1]["account_alias"] = failed_alias

        if is_cu_unverified:
            cu_unverified_retries += 1
            if cu_unverified_since is None:
                cu_unverified_since = float(now)
            next_attempt = attempt
            backoff_idx = min(cu_unverified_retries - 1, len(CU_UNVERIFIED_BACKOFF_SECONDS) - 1)
            base_delay = CU_UNVERIFIED_BACKOFF_SECONDS[backoff_idx]
            jitter = float(jitter_fn()) if jitter_fn is not None else random.uniform(0.0, JITTER_MAX_SECONDS)
            delay = base_delay + max(0.0, min(JITTER_MAX_SECONDS, jitter))
        else:
            cu_unverified_retries = 0
            cu_unverified_since = None
            if err_kind == "retryable":
                retries_used += 1
            next_attempt = attempt + 1

            if err_kind == "spec_ineligible":
                delay = 0.0
            elif err_kind == "account_fatal":
                delay = 2.0
            else:
                attempt_started_at = _resolve_attempt_started_at(session, owner_id, jdata, lease, state)
                elapsed = max(0.0, float(now) - attempt_started_at) if attempt_started_at is not None else 0.0
                remaining = max(0.0, float(interval_seconds) - elapsed)
                jitter = float(jitter_fn()) if jitter_fn is not None else random.uniform(0.0, JITTER_MAX_SECONDS)
                delay = remaining + max(0.0, min(JITTER_MAX_SECONDS, jitter))
        next_retry_at = float(now) + delay

        # Close any stale non-terminal execution row.
        old_exec_id = jdata.get("execution_id")
        if old_exec_id:
            exec_row = session.get(GpuExecutionRow, old_exec_id)
            if exec_row is not None and exec_row.owner_id == owner_id and exec_row.state not in {"completed", "failed", "cancelled"}:
                exec_row.state = "failed"
                exec_row.data = {
                    **(exec_row.data or {}),
                    "state": "failed",
                    "finished_at": now,
                    "error_code": err_code or "allocation_retry",
                }
                exec_row.version = int(exec_row.version or 0) + 1
                exec_row.updated_at = utcnow()

        old_lease_id = jdata.get("lease_id") or (lease or {}).get("id")
        retry_keys = list(jdata.get("attempt_retry_keys") or [])
        if old_lease_id and old_lease_id not in retry_keys:
            retry_keys.append(old_lease_id)

        if not jdata.get("initial_requested_spec") and failed_spec is not None:
            jdata["initial_requested_spec"] = {"key": failed_spec}

        # Reset transient attempt fields cleanly for the new attempt.
        for field in (
            "instance_id",
            "lease_id",
            "execution_id",
            "error_code",
            "error_message",
            "error_details",
            "cleanup_final_state",
            "requested_outcome",
            "cleanup_attempts",
            "cleanup_next_epoch",
            "instance_completion_recorded",
            "stage",
            "stage_started",
            "selection_reason",
            "instance_state",
            "runtime_id",
            "request_id",
            "poll_retry_count",
            "poll_retry_at",
            "start_retry_count",
            "start_retry_at",
            "claim_token",
            "claim_until",
            "ccu_before",
            "ccu_before_at",
            "ccu_before_source",
            "started_epoch",
            "started_at",
            "deadline_epoch",
            "task_deadline_epoch",
            "runtime_spec_reported",
            "gpu_reported",
            "gpu_diagnostics",
            "account_id",
            "account_alias_snapshot",
            "native_ssh_verified_account",
            "native_ssh_verified_at",
            "reverse_execution_exited",
            "execution_ended_at",
            "execution_seconds",
        ):
            jdata.pop(field, None)

        # Native ComfyUI mounts Drive from the allocated compute account (or its delegated Drive);
        # never keep a stale Drive pin from a failed account attempt.
        if job_pool(jdata) == POOL_NATIVE:
            jdata.pop("drive_account_id", None)
            jdata.pop("native_drive_account_id", None)

        # Keep snapshot compute spec aligned so runtime_worker._check_compute_hardware verifies the actual next_spec.
        snapshot = copy.deepcopy(jdata.get("snapshot") or {})
        if job_pool(jdata) == POOL_NATIVE:
            manifest = copy.deepcopy(snapshot.get("manifest") or {})
            manifest["compute_spec"] = copy.deepcopy(next_spec)
            snapshot["manifest"] = manifest
        else:
            snapshot["runtime_compute_spec"] = copy.deepcopy(next_spec)

        if is_reverse_job(jdata) and isinstance(jdata.get("reverse_request"), Mapping):
            rev_req = copy.deepcopy(dict(jdata["reverse_request"]))
            rev_req["effective_spec"] = copy.deepcopy(next_spec)
            jdata["reverse_request"] = rev_req

        cost_patch = _recalculate_cost_fields(repo, session, owner_id, jdata, next_spec)
        state.update(
            enabled=True,
            active=True,
            phase="waiting",
            attempt=next_attempt,
            retries_used=retries_used,
            max_retries=max_retries,
            **({"max_allocation_attempts": per_job_attempts} if per_job_attempts is not None else {}),
            cu_unverified_retries=cu_unverified_retries,
            cu_unverified_max_retries=CU_UNVERIFIED_MAX_CONSECUTIVE,
            cu_unverified_since=cu_unverified_since,
            interval_seconds=interval_seconds,
            attempt_started_at=None,
            next_retry_at=next_retry_at,
            candidate_specs=candidates,
            account_order=accounts,
            current_spec=failed_spec,
            current_account_id=failed_acct,
            current_account_alias=failed_alias,
            next_spec=next_spec,
            next_account_id=next_acct,
            next_account_alias=next_alias,
            excluded_accounts=excluded_accounts,
            ineligible_pairs=sorted(ineligible_pairs),
            last_error_code=err_code,
            last_error_message=err_msg,
            last_failed_spec=failed_spec,
            last_failed_account_id=failed_acct,
            last_failed_account_alias=failed_alias,
            stop_reason=None,
            history=history,
            updated_at=now,
        )

        new_attempt_id = f"att-{uuid.uuid4().hex[:12]}"
        jdata.update(
            state="waiting_for_capacity",
            attempt_id=new_attempt_id,
            attempt_retry_keys=retry_keys,
            runtime_deleted=False,
            retry_not_before_epoch=next_retry_at,
            retry_target_account_id=next_acct,
            requested_spec={"key": copy.deepcopy(next_spec)},
            snapshot=snapshot,
            allocation_retry=state,
            **cost_patch,
        )
        job_row.state = "waiting_for_capacity"
        job_row.instance_id = None
        job_row.account_id = None
        job_row.data = jdata
        job_row.version = int(job_row.version or 0) + 1
        job_row.updated_at = utcnow()

        next_spec_label = format_spec_label(next_spec)
        if is_cu_unverified:
            timing = "即将重新核验" if delay < 0.5 else f"将在 {max(1, int(round(delay)))} 秒后重新核验"
            msg = (
                f"账号 CU 余额查询暂时失败（第 {cu_unverified_retries}/{CU_UNVERIFIED_MAX_CONSECUTIVE} 次等待，"
                f"不消耗抢卡次数），{timing} {next_alias} 余额并继续抢卡 · {next_spec_label}"
            )
        elif err_kind == "spec_ineligible":
            msg = f"账号「{failed_alias}」无 {format_spec_label(failed_spec)} 申请资格，立即切换尝试 {next_alias} · {next_spec_label}"
        elif err_kind == "account_fatal":
            msg = f"账号「{failed_alias}」异常（{err_code}）已移出本次轮换，即将切换至 {next_alias} · {next_spec_label}"
        else:
            timing = "即将尝试" if delay < 0.5 else f"将在 {max(1, int(round(delay)))} 秒后尝试"
            msg = (
                f"自动排队抢卡：第 {retries_used}/{max_retries} 次重试，"
                f"{timing} {next_alias} · {next_spec_label}"
                f"（上次 {format_spec_label(failed_spec)}：{err_code or '无可用卡'}）"
            )
        _emit_event_in_tx(session, owner_id, job_row.project_id, job_row.id, "waiting_for_capacity", msg)
        return repo._row(job_row)


def revalidate_before_allocation(
    repo,
    job: dict[str, Any],
    *,
    now: float,
) -> tuple[dict[str, Any], str | None, str | None]:
    """Re-verify excluded accounts, live account usability, and (account, spec) eligibility
    right before allocating a retry-queued job.

    Returns ``(updated_job, abort_error_code, abort_reason)``.
    """
    existing = job.get("allocation_retry")
    if not isinstance(existing, Mapping) or not existing.get("active"):
        return job, None, None
    owner_id = job.get("owner_id")
    if not owner_id:
        return job, None, None
    store = _base_store(repo)
    if not (hasattr(store, "db_lock") and hasattr(store, "Session")):
        return job, None, None

    if job_allocation_channel(job) == "colab_rest":
        return _revalidate_rest_before_allocation(repo, job, now=now)

    cfg = allocation_retry_settings(store, owner_id)
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job_row = session.get(GpuJobRow, job["id"])
        if job_row is None or job_row.owner_id != owner_id:
            return job, None, None
        jdata = copy.deepcopy(job_row.data or {})
        state = jdata.get("allocation_retry")
        if not isinstance(state, Mapping) or not state.get("active"):
            return repo._row(job_row), None, None
        if jdata.get("instance_id"):
            return repo._row(job_row), None, None
        state = copy.deepcopy(dict(state))

        excluded_accounts: dict[str, dict[str, str]] = copy.deepcopy(state.get("excluded_accounts") or {})
        raw_ineligible = state.get("ineligible_pairs") or []
        ineligible_pairs: set[str] = set()
        for pair in raw_ineligible:
            if not isinstance(pair, str) or "|" not in pair:
                continue
            aid_part, _, spec_part = pair.partition("|")
            accel_part, _, shape_part = spec_part.partition(":")
            if aid_part and accel_part:
                norm_key = _normalize_spec_dict(
                    {"variant": "VARIANT_GPU", "accelerator": accel_part, "shape": shape_part or "SHAPE_STANDARD"}
                )
                ineligible_pairs.add(f"{aid_part}|{spec_id(norm_key)}" if norm_key else pair)
        account_order: list[str] = list(state.get("account_order") or [])
        candidates = build_candidate_specs(store, owner_id, jdata, cfg) or list(state.get("candidate_specs") or [])

        accounts, alias_map, global_cu_stop, cu_excluded = _resolve_candidate_accounts_in_tx(
            repo,
            session,
            owner_id,
            jdata,
            now=now,
            excluded_ids=set(excluded_accounts.keys()),
            preferred_order=account_order,
            candidate_specs=candidates or None,
        )
        if cu_excluded:
            excluded_accounts.update(cu_excluded)

        def _abort(error_code: str, stop_reason: str) -> tuple[dict[str, Any], str, str]:
            state.update(
                active=False,
                phase="aborted",
                next_retry_at=None,
                next_account_id=None,
                next_account_alias=None,
                next_spec=None,
                account_order=accounts,
                excluded_accounts=excluded_accounts,
                ineligible_pairs=sorted(ineligible_pairs),
                stop_reason=stop_reason,
                updated_at=now,
            )
            jdata["allocation_retry"] = state
            jdata.pop("retry_target_account_id", None)
            job_row.data = jdata
            job_row.version = int(job_row.version or 0) + 1
            job_row.updated_at = utcnow()
            _emit_event_in_tx(session, owner_id, job_row.project_id, job_row.id, job_row.state, stop_reason)
            from app import telegram_notify

            telegram_notify.notify_allocation_retry(
                repo,
                owner_id,
                succeeded=False,
                job_id=job_row.id,
                pool=_notification_pool(jdata),
                retries_used=int(state.get("retries_used") or 0),
                max_retries=state.get("max_retries"),
                reason=stop_reason,
                project_id=job_row.project_id,
                session=session,
                now=now,
            )
            return repo._row(job_row), error_code, stop_reason

        if global_cu_stop:
            return _abort("CU_DAILY_LIMIT_REACHED", global_cu_stop)
        if not accounts:
            from .native_connection import SSH, resolve_lease_connection_mode

            if resolve_lease_connection_mode(jdata) == SSH and excluded_accounts:
                from . import native_admission

                reasons = {item.get("code") for item in excluded_accounts.values()} & native_admission.MESSAGES.keys()
                if reasons:
                    rejected = native_admission.candidate_error(reasons)
                    return _abort(rejected.code, rejected.message)
            return _abort(
                "ACCOUNT_UNAVAILABLE",
                "当前所有可用 Google 账号均已受限、禁用或触及余额底线，已停止自动排队抢卡",
            )

        from .account_health import account_allows_allocation_spec

        acct_rows_by_id = {
            str((r.data or {}).get("account_id") or r.id): (r.data or {})
            for r in session.scalars(select(GpuAccountRow).where(GpuAccountRow.owner_id == owner_id)).all()
        }
        effective_ineligible = set(ineligible_pairs)
        for aid in accounts:
            adata = acct_rows_by_id.get(aid) or {}
            for cand_spec in candidates:
                if not account_allows_allocation_spec(adata, cand_spec):
                    effective_ineligible.add(f"{aid}|{spec_id(cand_spec)}")

        planned_acct = jdata.get("retry_target_account_id") or jdata.get("requested_account_id")
        planned_spec = _normalize_spec_dict(jdata.get("requested_spec"))
        planned_sid = spec_id(planned_spec) if planned_spec else None

        planned_valid = (
            isinstance(planned_acct, str)
            and planned_acct in accounts
            and (
                planned_spec is None
                or account_allows_allocation_spec(acct_rows_by_id.get(planned_acct) or {}, planned_spec)
            )
            and (planned_sid is None or f"{planned_acct}|{planned_sid}" not in effective_ineligible)
        )
        if planned_valid:
            if cu_excluded:
                state["excluded_accounts"] = excluded_accounts
                state["account_order"] = accounts
                state["updated_at"] = now
                jdata["allocation_retry"] = state
                job_row.data = jdata
                job_row.version = int(job_row.version or 0) + 1
                job_row.updated_at = utcnow()
            return repo._row(job_row), None, None

        if not candidates:
            return _abort("gpu_spec_ineligible", "没有符合要求的候选 GPU 规格，已停止自动排队抢卡")

        next_pair = _pick_next_pair(
            accounts,
            candidates,
            last_account_id=None,
            last_spec_id=planned_sid,
            ineligible_pairs=effective_ineligible,
        )
        if next_pair is None:
            return _abort(
                "gpu_spec_ineligible",
                "所有候选账号均不支持重试显卡池中的任何规格，已停止自动排队抢卡",
            )

        next_acct, next_spec = next_pair
        next_alias = alias_map.get(next_acct, next_acct)

        snapshot = copy.deepcopy(jdata.get("snapshot") or {})
        if job_pool(jdata) == POOL_NATIVE:
            manifest = copy.deepcopy(snapshot.get("manifest") or {})
            manifest["compute_spec"] = copy.deepcopy(next_spec)
            snapshot["manifest"] = manifest
        else:
            snapshot["runtime_compute_spec"] = copy.deepcopy(next_spec)

        if is_reverse_job(jdata) and isinstance(jdata.get("reverse_request"), Mapping):
            rev_req = copy.deepcopy(dict(jdata["reverse_request"]))
            rev_req["effective_spec"] = copy.deepcopy(next_spec)
            jdata["reverse_request"] = rev_req

        cost_patch = _recalculate_cost_fields(repo, session, owner_id, jdata, next_spec)
        state.update(
            account_order=accounts,
            candidate_specs=candidates,
            excluded_accounts=excluded_accounts,
            ineligible_pairs=sorted(ineligible_pairs),
            next_account_id=next_acct,
            next_account_alias=next_alias,
            next_spec=next_spec,
            updated_at=now,
        )
        jdata.update(
            retry_target_account_id=next_acct,
            requested_spec={"key": copy.deepcopy(next_spec)},
            snapshot=snapshot,
            allocation_retry=state,
            **cost_patch,
        )
        job_row.data = jdata
        job_row.version = int(job_row.version or 0) + 1
        job_row.updated_at = utcnow()
        _emit_event_in_tx(
            session,
            owner_id,
            job_row.project_id,
            job_row.id,
            job_row.state,
            f"原计划重试账号已不可用，自动切换尝试 {next_alias} · {format_spec_label(next_spec)}",
        )
        return repo._row(job_row), None, None


# ---------------------------------------------------------------------------
# Official Colab REST API Dedicated Retry & Multi-Account Rotation (§5.1-§5.3)
# ---------------------------------------------------------------------------


def _classify_rest_allocation_error(
    error_code: str | None,
    error_message: str | None = None,
    error_details: Mapping[str, Any] | None = None,
) -> str:
    """Classify an allocation failure for the official Colab REST API channel."""
    from . import colab_rest_quota

    code = str(error_code or "").strip()
    details = error_details if isinstance(error_details, Mapping) else {}
    http_status = details.get("http_status")

    if code == colab_rest_quota.ERR_API_DISABLED:
        return "global_fatal"
    if code == CU_UNVERIFIED_CODE:
        return "cu_unverified"
    if code == colab_rest_quota.ERR_THROTTLED:
        return "throttled"
    if code == colab_rest_quota.ERR_RATE_LIMITED or http_status == 429:
        return "rate_limited"
    if code == colab_rest_quota.ERR_QUOTA_EXHAUSTED:
        return "quota_blocked"
    return classify_allocation_error(error_code, error_message, error_details)


def _resolve_rest_candidates_in_tx(
    repo,
    session,
    owner_id: str,
    jdata: Mapping[str, Any],
    *,
    now: float,
    rest_cfg: Mapping[str, Any],
    excluded_ids: set[str],
    ineligible_pairs: set[str],
    attempts_by_account: Mapping[str, int],
    target_spec: dict[str, str],
) -> dict[str, Any]:
    """Filter, deduplicate by google_sub, and partition REST candidates into ready_now / short_wait / long_blocked."""
    from . import ccu, colab_rest_quota, native_admission
    from .account_health import account_allows_allocation_spec, account_credential, is_drive_account_usable
    from .account_selection import account_balances_in_tx

    auto_select = is_auto_account_job(jdata)
    project_id = jdata.get("project_id")
    target_sid = spec_id(target_spec)
    max_per_account = int(rest_cfg["max_attempts_per_account"])

    acct_rows = session.scalars(select(GpuAccountRow).where(GpuAccountRow.owner_id == owner_id)).all()
    alias_map: dict[str, str] = {}
    by_id: dict[str, GpuAccountRow] = {}
    for row in acct_rows:
        data = row.data or {}
        aid = str(data.get("account_id") or row.id)
        by_id[aid] = row
        alias_map[aid] = str(data.get("alias") or data.get("label") or aid)

    if auto_select:
        raw_ids = sorted(
            aid
            for aid, row in by_id.items()
            if aid not in excluded_ids and _account_row_usable(row, owner_id, project_id)
        )
    else:
        policy = jdata.get("execution_policy") if isinstance(jdata.get("execution_policy"), Mapping) else {}
        pinned = jdata.get("requested_account_id") or jdata.get("account_id") or policy.get("account_id")
        if isinstance(pinned, str) and pinned and pinned not in excluded_ids and pinned in by_id and _account_row_usable(
            by_id[pinned], owner_id, project_id
        ):
            raw_ids = [pinned]
        else:
            raw_ids = []

    guard = CuGuardService(repo, lambda: now)
    guard_state = guard.state_in(session, owner_id)
    if guard_state.get("soft_tripped"):
        return {
            "ready_now": [],
            "short_wait": [],
            "long_blocked": [],
            "budget_exhausted_accounts": [],
            "spec_ineligible_accounts": [],
            "alias_map": alias_map,
            "global_cu_stop": str(guard_state.get("daily_message") or "已触发今日 CU 上限熔断，停止自动排队抢卡"),
            "cu_excluded": {},
        }
    hard_map = {
        str(item["account_id"]): str(guard_state.get("message") or "账号余额已触及底线熔断")
        for item in (guard_state.get("hard_tripped_accounts") or [])
        if isinstance(item, Mapping) and item.get("account_id")
    }

    credentials = [
        repo._row(row)
        for row in session.scalars(select(GpuCredentialRow).where(GpuCredentialRow.owner_id == owner_id)).all()
    ]

    cu_excluded: dict[str, dict[str, str]] = {}
    budget_exhausted: list[str] = []
    spec_ineligible: list[str] = []
    eligible_meta: list[dict[str, Any]] = []

    for aid in raw_ids:
        acct_dict = repo._row(by_id[aid])
        if aid in hard_map:
            cu_excluded[aid] = {
                "alias": alias_map.get(aid, aid),
                "code": "CU_BALANCE_FLOOR_REACHED",
                "reason": hard_map[aid],
            }
            continue
        ok_id, id_err, google_sub, gcp_project_key = colab_rest_quota.rest_credential_identity(acct_dict, credentials)
        if not ok_id or not google_sub or not gcp_project_key:
            cu_excluded[aid] = {
                "alias": alias_map.get(aid, aid),
                "code": id_err or "ACCOUNT_COLAB_REST_NOT_CONNECTED",
                "reason": native_admission.MESSAGES.get(id_err or "", "账号未满足官方 REST API 与 CLI 底座双授权要求"),
            }
            continue
        bal_reason = native_admission.balance_reason(ccu.setting(session, ccu._snapshot_key(owner_id, aid)))
        if bal_reason in {native_admission.CLI_REQUIRED, native_admission.CU_REQUIRED}:
            cu_excluded[aid] = {
                "alias": alias_map.get(aid, aid),
                "code": bal_reason,
                "reason": native_admission.MESSAGES[bal_reason],
            }
            continue
        if credentials:
            drive_aid = acct_dict.get("drive_account_id") or aid
            drive_row_obj = by_id.get(drive_aid)
            drive_row = repo._row(drive_row_obj) if drive_row_obj is not None else {"id": drive_aid, "owner_id": owner_id}
            drive_cred = account_credential(drive_row, "drive", credentials)
            drive_ok, drive_code = is_drive_account_usable(drive_row, drive_credential=drive_cred)
            if not drive_ok:
                cu_excluded[aid] = {
                    "alias": alias_map.get(aid, aid),
                    "code": drive_code or "DRIVE_ACCOUNT_NOT_CONNECTED",
                    "reason": "账号未连接有效的 Google Drive 授权",
                }
                continue
        if not account_allows_allocation_spec(acct_dict, target_spec) or f"{aid}|{target_sid}" in ineligible_pairs:
            spec_ineligible.append(aid)
            continue
        if int(attempts_by_account.get(aid) or 0) >= max_per_account:
            budget_exhausted.append(aid)
            continue
        eligible_meta.append({
            "account_id": aid,
            "alias": alias_map.get(aid, aid),
            "google_sub": google_sub,
            "gcp_project_key": gcp_project_key,
            "job_attempts": int(attempts_by_account.get(aid) or 0),
        })

    if not eligible_meta:
        return {
            "ready_now": [],
            "short_wait": [],
            "long_blocked": [],
            "budget_exhausted_accounts": budget_exhausted,
            "spec_ineligible_accounts": spec_ineligible,
            "alias_map": alias_map,
            "global_cu_stop": None,
            "cu_excluded": cu_excluded,
        }

    balances = account_balances_in_tx(session, owner_id, [item["account_id"] for item in eligible_meta])
    for item in eligible_meta:
        bal = balances.get(item["account_id"])
        item["cu_balance"] = float(bal) if bal is not None else 0.0

    # Deduplicate same google_sub within a single round (pick fewest attempts in job, highest CU balance).
    by_sub: dict[str, dict[str, Any]] = {}
    for item in sorted(
        eligible_meta,
        key=lambda x: (x["job_attempts"], -x["cu_balance"], x["account_id"]),
    ):
        sub = item["google_sub"]
        if sub not in by_sub:
            by_sub[sub] = item
    deduped = list(by_sub.values())

    ledger_rows = colab_rest_quota.load_owner_window_rows_in_tx(
        session,
        owner_id,
        now=now,
        google_subs=[item["google_sub"] for item in deduped],
        gcp_project_keys=[item["gcp_project_key"] for item in deduped],
    )

    ready_now: list[dict[str, Any]] = []
    short_wait: list[dict[str, Any]] = []
    long_blocked: list[dict[str, Any]] = []

    for item in deduped:
        quota = colab_rest_quota.evaluate_subject_quota_from_rows(
            ledger_rows,
            google_sub=item["google_sub"],
            gcp_project_key=item["gcp_project_key"],
            cfg=rest_cfg,
            now=now,
        )
        entry = {**item, "quota": quota}
        if quota["can_send_now"]:
            ready_now.append(entry)
        elif quota["is_long_block"]:
            long_blocked.append(entry)
        else:
            short_wait.append(entry)

    # §5.3 priority: (4h_succeeded ASC, 4h_attempts ASC, last_post_at ASC [LRU], CU balance DESC)
    ready_now.sort(
        key=lambda x: (
            int(x["quota"]["window_4h_succeeded"]),
            int(x["quota"]["window_4h_attempts"]),
            float(x["quota"]["last_post_at"] or 0.0),
            -float(x["cu_balance"]),
            x["account_id"],
        )
    )
    short_wait.sort(
        key=lambda x: (
            float(x["quota"]["next_ready_at"] or now),
            int(x["quota"]["window_4h_succeeded"]),
            int(x["quota"]["window_4h_attempts"]),
            float(x["quota"]["last_post_at"] or 0.0),
            -float(x["cu_balance"]),
            x["account_id"],
        )
    )
    long_blocked.sort(
        key=lambda x: (
            float(x["quota"]["next_ready_at"] or float("inf")),
            x["account_id"],
        )
    )

    return {
        "ready_now": ready_now,
        "short_wait": short_wait,
        "long_blocked": long_blocked,
        "budget_exhausted_accounts": budget_exhausted,
        "spec_ineligible_accounts": spec_ineligible,
        "alias_map": alias_map,
        "global_cu_stop": None,
        "cu_excluded": cu_excluded,
    }


def _long_block_error_code(
    long_blocked: Sequence[Mapping[str, Any]],
    *,
    triggering_err_kind: str | None = None,
) -> tuple[str, float | None, str | None]:
    """Choose COLAB_REST_RATE_LIMITED vs COLAB_REST_QUOTA_EXHAUSTED and earliest recovery epoch."""
    from . import colab_rest_quota

    earliest_vals = [
        float(item["quota"]["next_ready_at"])
        for item in long_blocked
        if item.get("quota") and item["quota"].get("next_ready_at") is not None
    ]
    earliest = round(min(earliest_vals), 1) if earliest_vals else None
    reasons = {str((item.get("quota") or {}).get("block_reason") or "") for item in long_blocked}
    has_rate_limit = bool(reasons & {"rate_limited_user", "rate_limited_project"})
    has_local_quota = bool(reasons & {"quota_4h_exhausted", "quota_24h_exhausted"})
    scope = None
    for item in long_blocked:
        sc = (item.get("quota") or {}).get("active_cooldown_scope")
        if sc == "project":
            scope = "project"
            break
        if sc == "user":
            scope = "user"

    if has_local_quota and not has_rate_limit:
        return colab_rest_quota.ERR_QUOTA_EXHAUSTED, earliest, scope
    if has_rate_limit and not has_local_quota:
        return colab_rest_quota.ERR_RATE_LIMITED, earliest, scope
    if triggering_err_kind == "rate_limited":
        return colab_rest_quota.ERR_RATE_LIMITED, earliest, scope
    return colab_rest_quota.ERR_QUOTA_EXHAUSTED, earliest, scope


def _maybe_defer_rest_allocation_retry(
    repo,
    job: dict[str, Any],
    lease: dict[str, Any] | None,
    now: float,
    *,
    jitter_fn: Callable[[], float] | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    error_details: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    from . import colab_rest_quota

    owner_id = job.get("owner_id")
    store = _base_store(repo)
    rest_cfg = rest_allocation_retry_settings(store, owner_id)
    if not rest_cfg["enabled"]:
        return None

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job_row = session.get(GpuJobRow, job["id"])
        if job_row is None or job_row.owner_id != owner_id:
            return None
        jdata = copy.deepcopy(job_row.data or {})
        if jdata.get("cancel_requested") or jdata.get("recovery_plan_id") or jdata.get("allocation_confirmed_ready"):
            return None

        # Anti-double-GPU fence: EVERY lease belonging to this job must be confirmed deleted.
        for lrow in session.scalars(select(GpuLeaseRow).where(GpuLeaseRow.owner_id == owner_id)).all():
            if (lrow.data or {}).get("owner_job_id") == job["id"] and lrow.state != "deleted":
                return None

        err_code = error_code if error_code is not None else (jdata.get("error_code") or job.get("error_code"))
        err_msg = error_message if error_message is not None else (jdata.get("error_message") or job.get("error_message"))
        err_details = error_details if error_details is not None else (jdata.get("error_details") or job.get("error_details"))
        err_kind = _classify_rest_allocation_error(err_code, err_msg, err_details)
        is_cu_unverified = err_kind == "cu_unverified"
        err_phase = str((err_details or {}).get("phase") or "") if isinstance(err_details, Mapping) else ""
        is_pre_send_guard = err_kind in {"throttled", "cu_unverified"} or err_phase == "rest_quota_guard"

        existing = jdata.get("allocation_retry") if isinstance(jdata.get("allocation_retry"), Mapping) else {}
        state = copy.deepcopy(dict(existing))
        candidates = build_candidate_specs(store, owner_id, jdata, rest_cfg)
        target_spec = candidates[0] if candidates else _normalize_spec_dict(jdata.get("requested_spec"))
        target_sid = spec_id(target_spec) if target_spec else None
        failed_acct = jdata.get("account_id") or jdata.get("retry_target_account_id") or jdata.get("requested_account_id")
        failed_alias = jdata.get("account_alias_snapshot") or failed_acct

        eff_max_attempts = colab_rest_quota.effective_rest_max_attempts(jdata, rest_cfg)
        max_per_account = int(rest_cfg["max_attempts_per_account"])
        max_retries = max(0, eff_max_attempts - 1)
        per_job_attempts = job_max_allocation_attempts(jdata)

        attempt = int(state.get("attempt") or 1)
        retries_used = int(state.get("retries_used") or 0)
        attempts_by_account = colab_rest_quota.job_attempts_in_tx(session, owner_id, job["id"])
        total_attempts_used = sum(attempts_by_account.values())
        cu_unverified_retries = int(state.get("cu_unverified_retries") or 0)
        cu_unverified_since = state.get("cu_unverified_since")
        excluded_accounts: dict[str, dict[str, str]] = copy.deepcopy(state.get("excluded_accounts") or {})
        ineligible_pairs: set[str] = {str(p) for p in (state.get("ineligible_pairs") or []) if isinstance(p, str)}
        account_order: list[str] = list(state.get("account_order") or [])
        if isinstance(failed_acct, str) and failed_acct and failed_acct not in account_order:
            account_order.append(failed_acct)

        # Error classes describe retry policy, not whether a create request was sent.
        sent_attempt = total_attempts_used > int(state.get("total_attempts_used") or 0)
        read_failure = not sent_attempt and not is_pre_send_guard and err_kind in {"retryable", "rate_limited"}
        read_failures = int(state.get("pre_send_failures") or 0) + 1 if read_failure else 0
        state["pre_send_failures"] = read_failures

        history = list(state.get("history") or [])
        history.append({
            "attempt": attempt,
            "account_id": failed_acct,
            "account_alias": failed_alias,
            "spec": target_spec,
            "error_code": err_code,
            "error_message": str(err_msg or "")[:240],
            "kind": err_kind,
            "at": round(float(now), 1),
        })
        history = history[-MAX_HISTORY_ENTRIES:]

        def _abort(
            phase: str,
            stop_reason: str,
            *,
            abort_error_code: str | None = None,
            earliest_recovery_at: float | None = None,
            cooldown_scope: str | None = None,
        ) -> None:
            state.update(
                enabled=True,
                active=False,
                phase=phase,
                allocation_channel="colab_rest",
                attempt=attempt,
                retries_used=retries_used,
                max_retries=max_retries,
                total_attempts_used=total_attempts_used,
                max_total_attempts=eff_max_attempts,
                max_attempts_per_account=max_per_account,
                attempts_by_account=attempts_by_account,
                **({"max_allocation_attempts": per_job_attempts} if per_job_attempts is not None else {}),
                cu_unverified_retries=cu_unverified_retries,
                cu_unverified_max_retries=CU_UNVERIFIED_MAX_CONSECUTIVE,
                cu_unverified_since=cu_unverified_since,
                interval_seconds=int(rest_cfg["min_post_interval_seconds"]),
                next_retry_at=None,
                earliest_recovery_at=earliest_recovery_at,
                cooldown_until=earliest_recovery_at if abort_error_code == colab_rest_quota.ERR_RATE_LIMITED else None,
                cooldown_scope=cooldown_scope,
                candidate_specs=candidates,
                account_order=account_order,
                excluded_accounts=excluded_accounts,
                ineligible_pairs=sorted(ineligible_pairs),
                last_error_code=abort_error_code or err_code,
                last_error_message=err_msg,
                last_failed_spec=target_spec,
                last_failed_account_id=failed_acct,
                last_failed_account_alias=failed_alias,
                stop_reason=stop_reason,
                history=history,
                updated_at=now,
            )
            jdata["allocation_retry"] = state
            if abort_error_code:
                jdata["error_code"] = abort_error_code
                jdata["error_message"] = stop_reason
                prev_det = dict(jdata.get("error_details") or {}) if isinstance(jdata.get("error_details"), Mapping) else {}
                prev_det["error_code"] = abort_error_code
                if earliest_recovery_at is not None:
                    prev_det["earliest_recovery_at"] = earliest_recovery_at
                if cooldown_scope is not None:
                    prev_det["rate_limit_scope"] = cooldown_scope
                jdata["error_details"] = prev_det
            job_row.data = jdata
            job_row.version = int(job_row.version or 0) + 1
            job_row.updated_at = utcnow()
            _emit_event_in_tx(session, owner_id, job_row.project_id, job_row.id, job_row.state, stop_reason)
            from app import telegram_notify

            telegram_notify.notify_allocation_retry(
                repo,
                owner_id,
                succeeded=False,
                job_id=job_row.id,
                pool=_notification_pool(jdata),
                retries_used=retries_used,
                max_retries=max_retries,
                reason=stop_reason,
                project_id=job_row.project_id,
                session=session,
                now=now,
            )

        if read_failures >= 3:
            _abort("aborted", "连续三次无法完成 REST 创建前检查，已停止自动排队抢卡", abort_error_code=err_code)
            return None

        if err_kind == "global_fatal":
            if err_code == colab_rest_quota.ERR_API_DISABLED:
                _abort(
                    "aborted",
                    "当前 GCP 项目尚未启用 Colaboratory API，已停止 REST 抢卡",
                    abort_error_code=colab_rest_quota.ERR_API_DISABLED,
                )
            else:
                _abort("aborted", f"遇到不可重试错误（{err_code or 'fatal'}），已停止 REST 自动排队抢卡")
            return None

        if err_kind == "account_fatal":
            if isinstance(failed_acct, str) and failed_acct:
                excluded_accounts[failed_acct] = {
                    "alias": str(failed_alias or failed_acct),
                    "code": str(err_code or "account_fatal"),
                    "reason": str(err_msg or "账号异常"),
                }
            if not is_auto_account_job(jdata):
                _abort("aborted", f"所选账号不可用或 REST 授权受限（{err_code or 'account_fatal'}），已停止自动排队抢卡")
                return None

        if err_kind == "spec_ineligible":
            if isinstance(failed_acct, str) and failed_acct and target_sid:
                ineligible_pairs.add(f"{failed_acct}|{target_sid}")

        if target_spec is None:
            _abort("aborted", "缺少目标 GPU 规格，已停止 REST 自动排队抢卡")
            return None

        if is_cu_unverified:
            elapsed_unverified = (
                max(0.0, float(now) - float(cu_unverified_since))
                if isinstance(cu_unverified_since, (int, float))
                else 0.0
            )
            if cu_unverified_retries >= CU_UNVERIFIED_MAX_CONSECUTIVE:
                _abort(
                    "aborted",
                    f"连续无法确认账号 CU 余额已达上限（{cu_unverified_retries}/{CU_UNVERIFIED_MAX_CONSECUTIVE}），已停止 REST 自动排队抢卡",
                )
                return None
            if cu_unverified_since is not None and elapsed_unverified >= CU_UNVERIFIED_MAX_DURATION_SECONDS:
                minutes = max(1, int(round(elapsed_unverified / 60.0)))
                _abort(
                    "aborted",
                    f"连续无法确认账号 CU 余额已持续 {minutes} 分钟，已停止 REST 自动排队抢卡",
                )
                return None
        elif total_attempts_used >= eff_max_attempts:
            _abort(
                "exhausted",
                f"已达到本次任务 REST 抢卡尝试预算上限（{total_attempts_used}/{eff_max_attempts}），停止排队抢卡",
                abort_error_code=colab_rest_quota.ERR_ATTEMPT_BUDGET_EXHAUSTED,
            )
            return None

        resolved = _resolve_rest_candidates_in_tx(
            repo,
            session,
            owner_id,
            jdata,
            now=now,
            rest_cfg=rest_cfg,
            excluded_ids=set(excluded_accounts.keys()),
            ineligible_pairs=ineligible_pairs,
            attempts_by_account=attempts_by_account,
            target_spec=target_spec,
        )
        alias_map = resolved["alias_map"]
        if resolved["cu_excluded"]:
            excluded_accounts.update(resolved["cu_excluded"])
        if resolved["global_cu_stop"]:
            _abort("aborted", resolved["global_cu_stop"], abort_error_code="CU_DAILY_LIMIT_REACHED")
            return None

        ready_now = resolved["ready_now"]
        short_wait = resolved["short_wait"]
        long_blocked = resolved["long_blocked"]
        budget_exhausted = resolved["budget_exhausted_accounts"]
        spec_ineligible = resolved["spec_ineligible_accounts"]

        next_entry: dict[str, Any] | None = None
        next_retry_at: float
        cooldown_until: float | None = None
        cooldown_scope: str | None = None

        if is_cu_unverified:
            pool_entries = ready_now or short_wait
            if not pool_entries:
                if long_blocked:
                    code, earliest, scope = _long_block_error_code(long_blocked, triggering_err_kind=err_kind)
                    _abort(
                        "aborted",
                        "所有候选 REST 账号均处于长冷却或本地硬配额耗尽状态，已停止自动排队抢卡",
                        abort_error_code=code,
                        earliest_recovery_at=earliest,
                        cooldown_scope=scope,
                    )
                    return None
                _abort("aborted", "没有可用 REST 候选账号，已停止自动排队抢卡")
                return None
            next_entry = next((e for e in pool_entries if e["account_id"] == failed_acct), pool_entries[0])
            cu_unverified_retries += 1
            if cu_unverified_since is None:
                cu_unverified_since = float(now)
            backoff_idx = min(cu_unverified_retries - 1, len(CU_UNVERIFIED_BACKOFF_SECONDS) - 1)
            jitter = float(jitter_fn()) if jitter_fn is not None else random.uniform(0.0, JITTER_MAX_SECONDS)
            delay = CU_UNVERIFIED_BACKOFF_SECONDS[backoff_idx] + max(0.0, min(JITTER_MAX_SECONDS, jitter))
            next_retry_at = max(float(now) + delay, float(next_entry["quota"].get("next_ready_at") or 0.0))
            next_attempt = attempt
        else:
            cu_unverified_retries = 0
            cu_unverified_since = None
            if ready_now:
                next_entry = ready_now[0]
                next_retry_at = float(now)
            elif short_wait:
                next_entry = short_wait[0]
                next_retry_at = max(float(now), float(next_entry["quota"].get("next_ready_at") or now))
                cooldown_until = next_entry["quota"].get("active_cooldown_until")
                cooldown_scope = next_entry["quota"].get("active_cooldown_scope")
            elif long_blocked:
                code, earliest, scope = _long_block_error_code(long_blocked, triggering_err_kind=err_kind)
                if code == colab_rest_quota.ERR_RATE_LIMITED:
                    stop_msg = "所有候选 REST 账号均触发上游 429 长冷却（> 5 分钟），已早停保护账号"
                else:
                    stop_msg = "所有候选 REST 账号已耗尽本地 4h/24h 硬配额上限，已早停排队抢卡"
                _abort(
                    "exhausted",
                    stop_msg,
                    abort_error_code=code,
                    earliest_recovery_at=earliest,
                    cooldown_scope=scope,
                )
                return None
            elif budget_exhausted:
                _abort(
                    "exhausted",
                    f"所有候选账号均已达到单账号最大 REST 尝试次数（{max_per_account} 次），停止排队抢卡",
                    abort_error_code=colab_rest_quota.ERR_ATTEMPT_BUDGET_EXHAUSTED,
                )
                return None
            elif spec_ineligible:
                _abort(
                    "aborted",
                    f"所有候选 REST 账号均不支持或未允许分配目标规格（{format_spec_label(target_spec)}），已停止抢卡",
                    abort_error_code="gpu_spec_ineligible",
                )
                return None
            else:
                _abort(
                    "aborted",
                    "当前所有可用 Google 账号均未满足 REST 通道条件或已受限，已停止自动排队抢卡",
                    abort_error_code="ACCOUNT_UNAVAILABLE",
                )
                return None

            if sent_attempt:
                retries_used += 1
                next_attempt = attempt + 1
            else:
                next_attempt = attempt

        if read_failure:
            backoff = 65 if err_kind == "rate_limited" else rest_cfg["retry_cooldown_seconds"] * read_failures
            next_retry_at = max(next_retry_at, float(now) + backoff)
        next_acct = next_entry["account_id"]
        next_alias = next_entry["alias"]
        if isinstance(failed_acct, str) and (not failed_alias or failed_alias == failed_acct):
            failed_alias = alias_map.get(failed_acct, failed_acct)
            if history:
                history[-1]["account_alias"] = failed_alias

        # Close stale non-terminal execution row.
        old_exec_id = jdata.get("execution_id")
        if old_exec_id:
            exec_row = session.get(GpuExecutionRow, old_exec_id)
            if exec_row is not None and exec_row.owner_id == owner_id and exec_row.state not in {"completed", "failed", "cancelled"}:
                exec_row.state = "failed"
                exec_row.data = {
                    **(exec_row.data or {}),
                    "state": "failed",
                    "finished_at": now,
                    "error_code": err_code or "allocation_retry",
                }
                exec_row.version = int(exec_row.version or 0) + 1
                exec_row.updated_at = utcnow()

        old_lease_id = jdata.get("lease_id") or (lease or {}).get("id")
        retry_keys = list(jdata.get("attempt_retry_keys") or [])
        if old_lease_id and old_lease_id not in retry_keys:
            retry_keys.append(old_lease_id)

        if not jdata.get("initial_requested_spec"):
            jdata["initial_requested_spec"] = {"key": copy.deepcopy(target_spec)}

        for field in (
            "instance_id",
            "lease_id",
            "execution_id",
            "error_code",
            "error_message",
            "error_details",
            "cleanup_final_state",
            "requested_outcome",
            "cleanup_attempts",
            "cleanup_next_epoch",
            "instance_completion_recorded",
            "stage",
            "stage_started",
            "selection_reason",
            "instance_state",
            "runtime_id",
            "request_id",
            "poll_retry_count",
            "poll_retry_at",
            "start_retry_count",
            "start_retry_at",
            "claim_token",
            "claim_until",
            "ccu_before",
            "ccu_before_at",
            "ccu_before_source",
            "started_epoch",
            "started_at",
            "deadline_epoch",
            "task_deadline_epoch",
            "runtime_spec_reported",
            "gpu_reported",
            "gpu_diagnostics",
            "account_id",
            "account_alias_snapshot",
            "native_ssh_verified_account",
            "native_ssh_verified_at",
            "drive_account_id",
            "native_drive_account_id",
        ):
            jdata.pop(field, None)

        all_candidate_ids = [item["account_id"] for item in [*ready_now, *short_wait]]
        cost_patch = _recalculate_cost_fields(repo, session, owner_id, jdata, target_spec)
        state.update(
            enabled=True,
            active=True,
            phase="waiting",
            allocation_channel="colab_rest",
            attempt=next_attempt,
            retries_used=retries_used,
            max_retries=max_retries,
            total_attempts_used=total_attempts_used,
            max_total_attempts=eff_max_attempts,
            max_attempts_per_account=max_per_account,
            attempts_by_account=attempts_by_account,
            **({"max_allocation_attempts": per_job_attempts} if per_job_attempts is not None else {}),
            cu_unverified_retries=cu_unverified_retries,
            cu_unverified_max_retries=CU_UNVERIFIED_MAX_CONSECUTIVE,
            cu_unverified_since=cu_unverified_since,
            interval_seconds=int(rest_cfg["min_post_interval_seconds"]),
            attempt_started_at=None,
            next_retry_at=next_retry_at,
            cooldown_until=cooldown_until,
            cooldown_scope=cooldown_scope,
            earliest_recovery_at=next_retry_at if short_wait and not ready_now else None,
            candidate_specs=[target_spec],
            account_order=all_candidate_ids,
            current_spec=target_spec,
            current_account_id=failed_acct,
            current_account_alias=failed_alias,
            next_spec=target_spec,
            next_account_id=next_acct,
            next_account_alias=next_alias,
            excluded_accounts=excluded_accounts,
            ineligible_pairs=sorted(ineligible_pairs),
            last_error_code=err_code,
            last_error_message=err_msg,
            last_failed_spec=target_spec,
            last_failed_account_id=failed_acct,
            last_failed_account_alias=failed_alias,
            stop_reason=None,
            history=history,
            updated_at=now,
        )

        new_attempt_id = f"att-{uuid.uuid4().hex[:12]}"
        jdata.update(
            state="waiting_for_capacity",
            attempt_id=new_attempt_id,
            attempt_retry_keys=retry_keys,
            runtime_deleted=False,
            retry_not_before_epoch=next_retry_at,
            retry_target_account_id=next_acct,
            requested_spec={"key": copy.deepcopy(target_spec)},
            allocation_retry=state,
            **cost_patch,
        )
        job_row.state = "waiting_for_capacity"
        job_row.instance_id = None
        job_row.account_id = None
        job_row.data = jdata
        job_row.version = int(job_row.version or 0) + 1
        job_row.updated_at = utcnow()

        wait_sec = max(0.0, next_retry_at - float(now))
        spec_label = format_spec_label(target_spec)
        timing = "即将尝试" if wait_sec < 0.5 else f"将在 {max(1, int(round(wait_sec)))} 秒后尝试"
        if is_cu_unverified:
            msg = (
                f"REST 抢卡：账号 CU 余额查询暂时失败（第 {cu_unverified_retries}/{CU_UNVERIFIED_MAX_CONSECUTIVE} 次等待，"
                f"不消耗抢卡预算），{timing} {next_alias} · {spec_label}"
            )
        elif err_kind == "rate_limited":
            msg = (
                f"REST 抢卡：触发上游 429 动态冷却，{timing} {next_alias} · {spec_label}"
                f"（已用尝试 {total_attempts_used}/{eff_max_attempts}）"
            )
        else:
            msg = (
                f"REST 自动排队抢卡：已尝试 {total_attempts_used}/{eff_max_attempts} 次，"
                f"{timing} {next_alias} · {spec_label}（锁定规格，不做升降配）"
            )
        _emit_event_in_tx(session, owner_id, job_row.project_id, job_row.id, "waiting_for_capacity", msg)
        return repo._row(job_row)


def _revalidate_rest_before_allocation(
    repo,
    job: dict[str, Any],
    *,
    now: float,
) -> tuple[dict[str, Any], str | None, str | None]:
    from . import colab_rest_quota

    owner_id = job.get("owner_id")
    store = _base_store(repo)
    rest_cfg = rest_allocation_retry_settings(store, owner_id)

    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        job_row = session.get(GpuJobRow, job["id"])
        if job_row is None or job_row.owner_id != owner_id:
            return job, None, None
        jdata = copy.deepcopy(job_row.data or {})
        state = jdata.get("allocation_retry")
        if not isinstance(state, Mapping) or not state.get("active") or jdata.get("instance_id"):
            return repo._row(job_row), None, None
        state = copy.deepcopy(dict(state))

        excluded_accounts: dict[str, dict[str, str]] = copy.deepcopy(state.get("excluded_accounts") or {})
        ineligible_pairs: set[str] = {str(p) for p in (state.get("ineligible_pairs") or []) if isinstance(p, str)}
        attempts_by_account = colab_rest_quota.job_attempts_in_tx(session, owner_id, job["id"])
        total_attempts_used = sum(attempts_by_account.values())
        state.update(total_attempts_used=total_attempts_used, attempts_by_account=attempts_by_account)
        candidates = build_candidate_specs(store, owner_id, jdata, rest_cfg)
        target_spec = candidates[0] if candidates else _normalize_spec_dict(jdata.get("requested_spec"))
        if target_spec is None:
            return repo._row(job_row), "gpu_spec_ineligible", "没有符合要求的候选 GPU 规格，已停止 REST 抢卡"

        eff_max_attempts = colab_rest_quota.effective_rest_max_attempts(jdata, rest_cfg)

        def _abort(error_code: str, stop_reason: str, *, earliest_recovery_at: float | None = None) -> tuple[dict[str, Any], str, str]:
            state.update(
                active=False,
                phase="exhausted" if error_code in {
                    colab_rest_quota.ERR_ATTEMPT_BUDGET_EXHAUSTED,
                    colab_rest_quota.ERR_QUOTA_EXHAUSTED,
                    colab_rest_quota.ERR_RATE_LIMITED,
                } else "aborted",
                next_retry_at=None,
                next_account_id=None,
                next_account_alias=None,
                next_spec=None,
                earliest_recovery_at=earliest_recovery_at,
                excluded_accounts=excluded_accounts,
                ineligible_pairs=sorted(ineligible_pairs),
                stop_reason=stop_reason,
                updated_at=now,
            )
            jdata["allocation_retry"] = state
            jdata.pop("retry_target_account_id", None)
            job_row.data = jdata
            job_row.version = int(job_row.version or 0) + 1
            job_row.updated_at = utcnow()
            _emit_event_in_tx(session, owner_id, job_row.project_id, job_row.id, job_row.state, stop_reason)
            return repo._row(job_row), error_code, stop_reason

        if total_attempts_used >= eff_max_attempts:
            return _abort(
                colab_rest_quota.ERR_ATTEMPT_BUDGET_EXHAUSTED,
                f"已达到本次任务 REST 抢卡尝试预算上限（{total_attempts_used}/{eff_max_attempts}），停止排队抢卡",
            )

        resolved = _resolve_rest_candidates_in_tx(
            repo,
            session,
            owner_id,
            jdata,
            now=now,
            rest_cfg=rest_cfg,
            excluded_ids=set(excluded_accounts.keys()),
            ineligible_pairs=ineligible_pairs,
            attempts_by_account=attempts_by_account,
            target_spec=target_spec,
        )
        if resolved["cu_excluded"]:
            excluded_accounts.update(resolved["cu_excluded"])
        if resolved["global_cu_stop"]:
            return _abort("CU_DAILY_LIMIT_REACHED", resolved["global_cu_stop"])

        ready_now = resolved["ready_now"]
        short_wait = resolved["short_wait"]
        long_blocked = resolved["long_blocked"]
        budget_exhausted = resolved["budget_exhausted_accounts"]
        spec_ineligible = resolved["spec_ineligible_accounts"]

        planned_acct = jdata.get("retry_target_account_id") or jdata.get("requested_account_id")
        if ready_now:
            chosen = next((item for item in ready_now if item["account_id"] == planned_acct), ready_now[0])
            if chosen["account_id"] != planned_acct or resolved["cu_excluded"]:
                state.update(
                    excluded_accounts=excluded_accounts,
                    account_order=[item["account_id"] for item in [*ready_now, *short_wait]],
                    next_account_id=chosen["account_id"],
                    next_account_alias=chosen["alias"],
                    next_spec=target_spec,
                    updated_at=now,
                )
                jdata["retry_target_account_id"] = chosen["account_id"]
                jdata["allocation_retry"] = state
                job_row.data = jdata
                job_row.version = int(job_row.version or 0) + 1
                job_row.updated_at = utcnow()
            return repo._row(job_row), None, None

        if short_wait:
            chosen = short_wait[0]
            next_ready_at = max(float(now) + 1.0, float(chosen["quota"].get("next_ready_at") or now + 1.0))
            state.update(
                phase="waiting",
                next_retry_at=next_ready_at,
                cooldown_until=chosen["quota"].get("active_cooldown_until"),
                cooldown_scope=chosen["quota"].get("active_cooldown_scope"),
                earliest_recovery_at=next_ready_at,
                excluded_accounts=excluded_accounts,
                account_order=[item["account_id"] for item in short_wait],
                next_account_id=chosen["account_id"],
                next_account_alias=chosen["alias"],
                next_spec=target_spec,
                updated_at=now,
            )
            jdata["retry_not_before_epoch"] = next_ready_at
            jdata["retry_target_account_id"] = chosen["account_id"]
            jdata["allocation_retry"] = state
            job_row.data = jdata
            job_row.version = int(job_row.version or 0) + 1
            job_row.updated_at = utcnow()
            return repo._row(job_row), None, None

        if long_blocked:
            code, earliest, _ = _long_block_error_code(long_blocked)
            msg = (
                "所有候选 REST 账号均处于上游 429 长冷却保护中，已停止自动排队抢卡"
                if code == colab_rest_quota.ERR_RATE_LIMITED
                else "所有候选 REST 账号已耗尽本地 4h/24h 硬配额上限，已停止自动排队抢卡"
            )
            return _abort(code, msg, earliest_recovery_at=earliest)

        if budget_exhausted:
            return _abort(
                colab_rest_quota.ERR_ATTEMPT_BUDGET_EXHAUSTED,
                "所有候选账号均已达到单账号最大 REST 尝试次数，已停止自动排队抢卡",
            )
        if spec_ineligible:
            return _abort("gpu_spec_ineligible", "所有候选 REST 账号均不支持目标 GPU 规格，已停止自动排队抢卡")
        return _abort("ACCOUNT_UNAVAILABLE", "当前没有可用 REST 候选账号，已停止自动排队抢卡")
