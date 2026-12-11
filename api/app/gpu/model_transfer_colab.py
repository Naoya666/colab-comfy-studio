"""Colab CPU runtime orchestration for model library downloads and verification.

Manages a dedicated ephemeral CPU instance (VARIANT_CPU / NONE / SHAPE_STANDARD) under
the standard InstanceService + Lease + Watchdog + CCU + CuGuard lifecycle:
- Reuses a live healthy model-transfer CPU instance across sequential model tasks.
- Retains a short 2-minute idle window after the queue drains before watchdog auto-reaps.
- Never sends Drive refresh tokens to Colab; uses host-side dedup and host-created
  resumable upload session URLs, then independently verifies Drive metadata before ready.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import time
import uuid
from typing import Callable

from app.common import APIError

from . import ccu
from .account_selection import STRATEGY_MAX_BALANCE
from .colab import ColabError, runtime_status
from .compute import GpuConfig, default_provider_factory
from .cu_guard import CuGuardService
from .drive import DriveError, DriveStorage
from .instances import POOL_CPU_TRANSFER, InstanceService
from .mcp import MCPError, MCPGPUExecutor
from .model_sources import ModelError
from .specs import CPU_TRANSFER_SPEC_KEY as PREP_SPEC_KEY

log = logging.getLogger("studio.model_transfer_colab")

DEFAULT_SMALL_FILE_THRESHOLD_MB = 200
MAX_SMALL_FILE_THRESHOLD_MB = 102400  # 100 GiB
MODEL_TRANSFER_IDLE_SECONDS_DEFAULT = 120  # 2-minute idle window after queue drains
MODEL_TRANSFER_ACTIVE_LEASE_SECONDS = 90 * 60
MODEL_TRANSFER_POLL_INTERVAL = 1.0
MODEL_TRANSFER_STAGE_TIMEOUT_SECONDS = 3 * 3600
MODEL_TRANSFER_FIELDS = "id,name,size,mimeType,trashed,md5Checksum,sha256Checksum,appProperties"
_LIVE_INSTANCE_STATES = {"requested", "allocating", "ready", "busy", "retained_idle", "releasing"}


def transfer_idle_seconds() -> int:
    raw = os.getenv("MODEL_LIBRARY_COLAB_IDLE_SECONDS")
    try:
        val = int(raw) if raw is not None else MODEL_TRANSFER_IDLE_SECONDS_DEFAULT
    except ValueError:
        val = MODEL_TRANSFER_IDLE_SECONDS_DEFAULT
    return max(0, min(val, 3600))


def transfer_settings_id(owner: str) -> str:
    return hashlib.sha256(f"model-transfer-settings:{owner}".encode()).hexdigest()


def normalize_transfer_settings(raw: dict | None) -> dict:
    from .account_selection import DEFAULT_TRANSFER_STRATEGY, normalize_strategy

    src = raw if isinstance(raw, dict) else {}
    mode = src.get("mode")
    if mode not in {"local", "colab_cpu"}:
        mode = "local"
    small_enabled = bool(src.get("small_file_filter_enabled", False))
    threshold_raw = src.get("small_file_threshold_mb", DEFAULT_SMALL_FILE_THRESHOLD_MB)
    if isinstance(threshold_raw, bool) or not isinstance(threshold_raw, int) or not (1 <= threshold_raw <= MAX_SMALL_FILE_THRESHOLD_MB):
        threshold = DEFAULT_SMALL_FILE_THRESHOLD_MB
    else:
        threshold = threshold_raw
    account_id = src.get("account_id")
    if not isinstance(account_id, str) or not account_id.strip():
        account_id = None
    else:
        account_id = account_id.strip()
    try:
        strategy = normalize_strategy(src.get("account_selection_strategy"), default=DEFAULT_TRANSFER_STRATEGY)
    except ValueError:
        strategy = DEFAULT_TRANSFER_STRATEGY
    return {
        "mode": mode,
        "small_file_filter_enabled": small_enabled,
        "small_file_threshold_mb": threshold,
        "account_id": account_id,
        "account_selection_strategy": strategy,
    }


def validate_transfer_settings(repo, owner: str, body: dict | None) -> dict:
    from .account_selection import DEFAULT_TRANSFER_STRATEGY, normalize_strategy

    if not isinstance(body, dict):
        raise ModelError("模型下载设置格式无效")
    mode = body.get("mode", "local")
    if mode not in {"local", "colab_cpu"}:
        raise ModelError("模型下载方式仅支持本机下载（local）或 Colab CPU 云端下载（colab_cpu）")
    small_enabled = body.get("small_file_filter_enabled", False)
    if not isinstance(small_enabled, bool):
        raise ModelError("小文件过滤开关必须为布尔值")
    threshold = body.get("small_file_threshold_mb", DEFAULT_SMALL_FILE_THRESHOLD_MB)
    if isinstance(threshold, bool) or not isinstance(threshold, int) or not (1 <= threshold <= MAX_SMALL_FILE_THRESHOLD_MB):
        raise ModelError(f"小文件过滤阈值必须为 1 至 {MAX_SMALL_FILE_THRESHOLD_MB} 之间的整数（MB）")
    account_id = body.get("account_id")
    if account_id is None or account_id == "":
        account_id = None
    else:
        if not isinstance(account_id, str) or not repo.get("accounts", account_id, owner):
            raise ModelError("指定的下载专用账号不存在或不属于当前用户")
    try:
        strategy = normalize_strategy(body.get("account_selection_strategy"), default=DEFAULT_TRANSFER_STRATEGY)
    except ValueError as exc:
        raise ModelError(str(exc)) from exc
    return {
        "mode": mode,
        "small_file_filter_enabled": small_enabled,
        "small_file_threshold_mb": threshold,
        "account_id": account_id,
        "account_selection_strategy": strategy,
    }


def resolve_transfer_mode(settings: dict | None, known_size: int | None) -> str:
    """Resolve effective execution mode ('local' | 'colab_cpu') for a model download or verify task.

    When global mode is 'colab_cpu' and small_file_filter_enabled is True, any file with
    known_size <= small_file_threshold_mb (MiB) is routed locally; unknown sizes follow
    the global setting ('colab_cpu') to avoid unexpectedly consuming host bandwidth.
    """
    cfg = normalize_transfer_settings(settings)
    if cfg["mode"] != "colab_cpu":
        return "local"
    if cfg["small_file_filter_enabled"] and known_size is not None and not isinstance(known_size, bool):
        threshold_bytes = int(cfg["small_file_threshold_mb"]) * 1024 * 1024
        if 0 < int(known_size) <= threshold_bytes:
            return "local"
    return "colab_cpu"


def _account_key(account: dict) -> str:
    return str(account.get("account_id") or account.get("id") or "")


def _colab_connected_account_ids(repo, owner: str) -> set[str]:
    from .account_health import colab_account_eligibility

    credentials = repo.list("credentials", owner)
    return {_account_key(row) for row in repo.list("accounts", owner)
            if colab_account_eligibility(row, credentials)[0]}


def _filter_cu_eligible(guard: CuGuardService, guard_state: dict, account_ids: list[str]) -> list[str]:
    try:
        return guard.filter_accounts(guard_state, account_ids)
    except APIError as exc:
        raise ModelError(exc.message) from exc


def _select_colab_account(
    repo,
    owner: str,
    requested_account_id: str | None,
    *,
    account_selection_strategy: str | None = None,
    clock: Callable[[], float] = time.time,
    require_live_colab_creds: bool = True,
) -> dict:
    all_accounts = [
        a
        for a in repo.list("accounts", owner)
        if ccu.enabled_account(a)
        and a.get("allow_allocation") is not False
        and a.get("colab_auth_state") not in {"reauth_required", "client_misconfigured"}
    ]
    if not all_accounts:
        raise ModelError("当前没有已启用的 Google 账号，无法拉起 Colab CPU 实例")

    connected_ids = _colab_connected_account_ids(repo, owner)
    guard = CuGuardService(repo, clock)
    guard_state = guard.state(owner, fail_closed_on_sample_error=True)

    from .account_health import account_allows_allocation_spec

    if requested_account_id:
        target = next((a for a in all_accounts if _account_key(a) == requested_account_id), None)
        if target is None:
            raise ModelError("指定的下载专用账号不可用或已停用，请在模型库设置中检查")
        if not account_allows_allocation_spec(target, "CPU"):
            alias = target.get("alias") or requested_account_id
            raise ModelError(f"指定的下载专用账号「{alias}」未允许分配 CPU，请在账号设置中开启")
        if require_live_colab_creds and connected_ids and requested_account_id not in connected_ids:
            raise ModelError("指定的下载专用账号尚未完成 Colab 授权，请先在设置页授权 Colab")
        if require_live_colab_creds and not connected_ids:
            raise ModelError("尚未配置 Colab 授权凭据，请先在设置页授权 Colab")
        eligible = _filter_cu_eligible(guard, guard_state, [requested_account_id])
        if requested_account_id not in eligible:
            raise ModelError(guard_state.get("message") or "指定的下载专用账号已触发 CU 护栏限制，已阻止拉起 Colab CPU 实例")
        return target

    candidates = [a for a in all_accounts if _account_key(a) in connected_ids] if connected_ids else []
    if require_live_colab_creds and not candidates:
        raise ModelError("没有已完成 Colab 授权的可用账号，请先在设置页授权 Colab")
    if not candidates:
        candidates = all_accounts

    candidates = [a for a in candidates if account_allows_allocation_spec(a, "CPU")]
    if not candidates:
        raise ModelError("当前没有允许分配 CPU 的可用 Google 账号，无法拉起 Colab CPU 实例")

    keys = [_account_key(a) for a in candidates]
    eligible = set(_filter_cu_eligible(guard, guard_state, keys))
    candidates = [a for a in candidates if _account_key(a) in eligible]
    if not candidates:
        raise ModelError(guard_state.get("message") or "当前所有可用 Colab 账号均已触发 CU 护栏限制，已阻止拉起实例")

    from .account_selection import (
        DEFAULT_TRANSFER_STRATEGY,
        active_instance_counts_from_rows,
        normalize_strategy,
        order_accounts_in_tx,
    )
    from .repository import GpuAllocationCursorRow

    strategy = normalize_strategy(account_selection_strategy, default=DEFAULT_TRANSFER_STRATEGY)
    store = getattr(repo, "store", None)
    if store is not None and hasattr(store, "db_lock") and hasattr(store, "Session"):
        with store.db_lock(), store.Session.begin() as session:
            if hasattr(store, "begin_immediate"):
                store.begin_immediate(session)
            ordered = order_accounts_in_tx(
                session,
                candidates,
                owner,
                "model-transfer",
                strategy=strategy,
                provider=None,
                id_of=_account_key,
                cursor_model=GpuAllocationCursorRow,
                advance_cursor=True,
                active_counts=None,
            )
            return ordered[0]
    busy_counts = active_instance_counts_from_rows(repo.list("instances", owner), provider=None)
    ordered = order_accounts_in_tx(
        None,
        candidates,
        owner,
        "model-transfer",
        strategy=strategy,
        provider=None,
        id_of=_account_key,
        active_counts=busy_counts,
    )
    return ordered[0]


def _public_transfer_instance(repo, owner: str, instance: dict, lease: dict | None) -> dict:
    account_id = instance.get("account_id")
    alias = instance.get("account_alias_snapshot")
    if not alias and account_id:
        acc = repo.get("accounts", account_id, owner)
        alias = (acc or {}).get("alias") or account_id
    idle_deadline = instance.get("idle_deadline_at")
    if idle_deadline is None and lease:
        idle_deadline = lease.get("idle_deadline_at")
    return {
        "instance_id": instance["id"],
        "account_id": account_id,
        "account_alias": alias or account_id or "",
        "state": instance.get("state"),
        "idle_deadline_at": idle_deadline,
        "vm_allocated_at": instance.get("vm_allocated_at"),
        "current_model_task_id": instance.get("current_model_task_id"),
        "current_model_filename": instance.get("current_model_filename"),
        "manual_stop_requested": bool(instance.get("manual_stop_requested")),
    }


def _find_live_transfer_instances(repo, owner: str) -> list[tuple[dict, dict | None]]:
    results: list[tuple[dict, dict | None]] = []
    for inst in repo.list("instances", owner):
        if inst.get("model_transfer") is not True:
            continue
        if inst.get("state") not in _LIVE_INSTANCE_STATES or inst.get("runtime_deleted"):
            continue
        lease_id = inst.get("lease_id")
        lease = repo.get("leases", lease_id, owner) if lease_id else None
        if lease and lease.get("state") == "deleted":
            continue
        results.append((inst, lease))
    results.sort(key=lambda pair: str(pair[0].get("updated_at") or ""), reverse=True)
    return results


def get_active_transfer_instance(repo, owner: str, *, clock: Callable[[], float] = time.time) -> dict | None:
    now = clock()
    for inst, lease in _find_live_transfer_instances(repo, owner):
        if inst.get("state") == "retained_idle":
            idle_deadline = inst.get("idle_deadline_at") or (lease.get("idle_deadline_at") if lease else None)
            if idle_deadline is not None and now >= float(idle_deadline):
                continue
        return _public_transfer_instance(repo, owner, inst, lease)
    return None


def stop_transfer_instance(repo, owner: str, *, clock: Callable[[], float] = time.time) -> dict:
    live = _find_live_transfer_instances(repo, owner)
    if not live:
        return {"stopped": False, "instance": None}
    service = InstanceService(repo, clock)
    stopped_any = None
    for inst, lease in live:
        try:
            stopped = service.stop(owner, inst["id"], f"model-transfer-stop:{uuid.uuid4().hex}")
            stopped_any = stopped
        except Exception as exc:  # noqa: BLE001
            log.warning("stop model transfer instance=%s failed: %s", inst["id"], type(exc).__name__)
        if lease and lease.get("state") != "deleted":
            repo.update("leases", lease["id"], {"force_stop": True, "last_seen": clock()}, owner)
    return {"stopped": stopped_any is not None, "instance": _public_transfer_instance(repo, owner, stopped_any, None) if stopped_any else None}


def _select_cpu_spec(provider) -> dict:
    """Resolve an eligible standard CPU runtime spec from the provider before create()."""
    if hasattr(provider, "list_specs"):
        from .specs import spec_key

        specs = provider.list_specs()
        for spec in specs or []:
            if not isinstance(spec, dict) or spec.get("eligible") is not True:
                continue
            try:
                if spec_key(spec) == PREP_SPEC_KEY:
                    return spec
            except ValueError:
                continue
        raise ModelError("当前 Colab 账号未返回可用的标准 CPU 运行时规格，无法发起云端下载")
    return {"key": dict(PREP_SPEC_KEY), "eligible": True}


def _pseudo_job(owner: str, instance_id: str, account_id: str, owner_job_id: str | None = None) -> dict:
    return {
        "id": owner_job_id or f"model-transfer-{instance_id}",
        "owner_id": owner,
        "provider": "colab",
        "account_id": account_id,
        "requested_account_id": account_id,
        "instance_id": instance_id,
        "instance_pool": POOL_CPU_TRANSFER,
        "model_transfer": True,
        "requested_spec": {"key": dict(PREP_SPEC_KEY)},
    }


def _ensure_real_colab_enabled(*, provider_factory: Callable | None = None) -> None:
    if provider_factory is not None:
        return
    config = GpuConfig.from_env()
    if os.getenv("STUDIO_OFFLINE_TEST") == "1" or not config.real_enabled:
        raise ModelError("当前未启用真实 Colab 运行时，无法使用 Colab CPU 云端下载")


def _default_provider_for(repo, job: dict):
    _ensure_real_colab_enabled()
    config = GpuConfig.from_env()
    return default_provider_factory(job, config, store=repo, owner_id=job["owner_id"])


def _default_executor_for(repo, job: dict):
    return MCPGPUExecutor.from_environment(
        store=repo,
        owner_id=job["owner_id"],
        account_id=job.get("account_id"),
    )


def _mark_releasing(repo, owner: str, instance_id: str | None, lease_id: str | None, clock: Callable[[], float]) -> None:
    now = clock()
    if instance_id:
        inst = repo.get("instances", instance_id, owner)
        if inst and inst.get("state") != "deleted":
            repo.update(
                "instances",
                instance_id,
                {
                    "state": "releasing",
                    "manual_stop_requested": True,
                    "force_stop": True,
                    "idle_deadline_at": None,
                    "current_model_task_id": None,
                    "current_model_filename": None,
                    "last_seen_at": now,
                },
                owner,
            )
    if lease_id:
        lease = repo.get("leases", lease_id, owner)
        if lease and lease.get("state") != "deleted":
            repo.update(
                "leases",
                lease_id,
                {"force_stop": True, "idle_deadline_at": None, "deadline_epoch": now, "last_seen": now},
                owner,
            )


def _release_to_idle(
    repo,
    owner: str,
    instance_id: str,
    lease_id: str,
    *,
    clock: Callable[[], float] = time.time,
    force_stop: bool = False,
) -> None:
    now = clock()
    inst = repo.get("instances", instance_id, owner)
    lease = repo.get("leases", lease_id, owner)
    if not inst or inst.get("state") == "deleted":
        return
    stopping = (
        force_stop
        or bool(inst.get("manual_stop_requested"))
        or bool(inst.get("force_stop"))
        or bool(inst.get("cu_fuse"))
        or inst.get("state") in {"releasing", "cleanup_pending", "quarantined"}
        or bool(lease and (lease.get("force_stop") or lease.get("cu_fuse")))
    )
    idle_secs = transfer_idle_seconds()
    if stopping or idle_secs <= 0:
        _mark_releasing(repo, owner, instance_id, lease_id, clock)
        return
    deadline = now + idle_secs
    repo.update(
        "instances",
        instance_id,
        {
            "state": "retained_idle",
            "retention_mode": "save",
            "idle_deadline_at": deadline,
            "current_model_task_id": None,
            "current_model_filename": None,
            "last_seen_at": now,
        },
        owner,
    )
    if lease and lease.get("state") != "deleted":
        repo.update(
            "leases",
            lease_id,
            {
                "state": "idle",
                "idle_deadline_at": deadline,
                "deadline_epoch": deadline,
                "last_seen": now,
            },
            owner,
        )


def _acquire_transfer_instance(
    repo,
    owner: str,
    task: dict,
    model: dict,
    transfer_settings: dict,
    *,
    provider_factory: Callable | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict, dict]:
    """Reuse an existing healthy model-transfer CPU instance or allocate a fresh one."""
    _ensure_real_colab_enabled(provider_factory=provider_factory)
    cfg = normalize_transfer_settings(transfer_settings)
    requested_account_id = cfg["account_id"]
    transfer_strategy = cfg["account_selection_strategy"]
    require_live_creds = provider_factory is None
    account = None
    selection_error = None
    if requested_account_id or transfer_strategy == STRATEGY_MAX_BALANCE:
        try:
            account = _select_colab_account(
                repo,
                owner,
                requested_account_id,
                account_selection_strategy=transfer_strategy,
                clock=clock,
                require_live_colab_creds=require_live_creds,
            )
        except ModelError as exc:
            selection_error = exc
    required_account_id = _account_key(account) if account else requested_account_id
    now = clock()

    # 1) Try reusing a live model-transfer CPU instance.
    for inst, lease in _find_live_transfer_instances(repo, owner):
        if (
            inst.get("manual_stop_requested")
            or inst.get("force_stop")
            or inst.get("cu_fuse")
            or inst.get("state") in {"releasing", "cleanup_pending", "allocating", "requested"}
            or not lease
            or not lease.get("handle")
            or lease.get("force_stop")
            or lease.get("cu_fuse")
            or lease.get("state") not in {"idle", "active"}
        ):
            continue
        inst_account_id = str(inst.get("account_id") or "")
        if selection_error or (required_account_id and inst_account_id != required_account_id):
            if inst.get("state") == "retained_idle":
                _mark_releasing(repo, owner, inst["id"], lease["id"], clock)
            continue
        if account is None:
            try:
                if not inst_account_id:
                    raise ModelError("模型传输实例缺少账号")
                _select_colab_account(
                    repo, owner, inst_account_id, clock=clock, require_live_colab_creds=require_live_creds,
                )
            except ModelError:
                if inst.get("state") == "retained_idle":
                    _mark_releasing(repo, owner, inst["id"], lease["id"], clock)
                continue
        idle_deadline = inst.get("idle_deadline_at") or lease.get("idle_deadline_at")
        if inst.get("state") == "retained_idle" and idle_deadline is not None and now >= float(idle_deadline):
            continue

        # Reclaim this instance into active/busy state.
        active_deadline = now + MODEL_TRANSFER_ACTIVE_LEASE_SECONDS
        updated_lease = repo.update(
            "leases",
            lease["id"],
            {
                "state": "active",
                "idle_deadline_at": None,
                "deadline_epoch": active_deadline,
                "last_seen": now,
            },
            owner,
        )
        updated_inst = repo.update(
            "instances",
            inst["id"],
            {
                "state": "busy",
                "idle_deadline_at": None,
                "current_model_task_id": task["id"],
                "current_model_filename": model.get("filename") or model.get("display_name"),
                "last_seen_at": now,
            },
            owner,
        )
        return updated_inst, updated_lease

    # 2) Allocate a fresh Colab CPU instance under the standard durable Instance + Lease + CCU lifecycle.
    if selection_error is not None:
        raise selection_error
    if account is None:
        account = _select_colab_account(
            repo, owner, None, account_selection_strategy=transfer_strategy,
            clock=clock, require_live_colab_creds=require_live_creds,
        )
    account_id = _account_key(account)
    account_alias = account.get("alias") or account_id
    instance_id = uuid.uuid4().hex
    lease_id = uuid.uuid4().hex
    request_id = str(uuid.uuid4())
    runtime_id = f"studio-mt-{uuid.uuid4().hex[:24]}"
    owner_job_id = f"model-transfer-{instance_id}"
    active_deadline = now + MODEL_TRANSFER_ACTIVE_LEASE_SECONDS

    inst = repo.create(
        "instances",
        owner,
        {
            "state": "allocating",
            "provider": "colab",
            "account_id": account_id,
            "account_alias_snapshot": account_alias,
            "instance_pool": POOL_CPU_TRANSFER,
            "instance_label": "模型库下载 (CPU)",
            "model_transfer": True,
            "runtime_spec_requested": {"key": dict(PREP_SPEC_KEY)},
            "gpu_reported": "CPU",
            "retention_mode": "save",
            "lease_id": lease_id,
            "current_model_task_id": task["id"],
            "current_model_filename": model.get("filename") or model.get("display_name"),
            "allocation_requested_at": now,
            "last_seen_at": now,
            "runtime_deleted": False,
        },
        record_id=instance_id,
    )
    lease = repo.create(
        "leases",
        owner,
        {
            "state": "creating",
            "provider": "colab",
            "owner_job_id": owner_job_id,
            "instance_id": instance_id,
            "account_id": account_id,
            "model_transfer": True,
            "request_id": request_id,
            "runtime_id": runtime_id,
            "requested_spec": {"key": dict(PREP_SPEC_KEY)},
            "deadline_epoch": active_deadline,
            "create_attempts": 1,
            "last_seen": now,
        },
        record_id=lease_id,
    )

    pjob = _pseudo_job(owner, instance_id, account_id, owner_job_id=owner_job_id)
    provider = None
    handle = None
    create_called = False
    try:
        provider = provider_factory(pjob) if provider_factory else _default_provider_for(repo, pjob)
        cpu_spec = _select_cpu_spec(provider)
        create_called = True
        handle = provider.create(cpu_spec, request_id, owner_job_id, runtime_id)
        if isinstance(handle, dict):
            handle = {
                **handle,
                "runtime_id": handle.get("runtime_id") or runtime_id,
                "request_id": handle.get("request_id") or request_id,
                "job_id": handle.get("job_id") or owner_job_id,
                "owner_job_id": handle.get("owner_job_id") or owner_job_id,
                "owner_id": handle.get("owner_id") or owner,
            }
        if isinstance(handle, dict) and handle.get("ready") is False and hasattr(provider, "inspect"):
            repo.update("leases", lease_id, {"handle": handle, "last_seen": clock()}, owner)
            wait_deadline = clock() + 180.0
            while clock() < wait_deadline:
                info = provider.inspect(handle)
                st = runtime_status(info)
                if isinstance(info, dict) and (info.get("ready") is True or (st == "present" and not info.get("operation_pending"))):
                    handle = {**handle, "ready": True}
                    break
                if st == "missing" or (isinstance(info, dict) and info.get("deleted") is True):
                    raise ModelError("Colab CPU 运行时未能就绪，请重试")
                sleep(2.0)
            else:
                raise ModelError("等待 Colab CPU 运行时就绪超时，请重试")
    except (ColabError, APIError, ModelError, RuntimeError, Exception) as exc:
        # Only delete local records directly when we know no remote runtime could exist.
        # Any uncertain post-request failure must enter releasing so watchdog reconciles it.
        fresh_lease = repo.get("leases", lease_id, owner) or lease
        explicit_no_remote = (
            not create_called
            or (
                isinstance(exc, ColabError)
                and exc.remote_state_unknown is False
                and not handle
                and not fresh_lease.get("handle")
                and not fresh_lease.get("tunnel_endpoint")
                and not fresh_lease.get("operation_name")
            )
        )
        if explicit_no_remote:
            repo.update("leases", lease_id, {"state": "deleted", "last_seen": clock()}, owner)
            repo.update("instances", instance_id, {"state": "deleted", "runtime_deleted": True, "last_seen_at": clock()}, owner)
        else:
            if handle and not fresh_lease.get("handle"):
                repo.update("leases", lease_id, {"handle": handle, "last_seen": clock()}, owner)
            _mark_releasing(repo, owner, instance_id, lease_id, clock)
        msg = str(exc) if isinstance(exc, (ModelError, ColabError, APIError)) else f"拉起 Colab CPU 实例失败（{type(exc).__name__}）"
        raise ModelError(msg) from exc
    finally:
        if provider is not None and hasattr(provider, "close"):
            try:
                provider.close()
            except Exception:
                pass

    alloc_now = clock()
    lease = repo.update(
        "leases",
        lease_id,
        {
            "state": "active",
            "handle": handle,
            "allocation_confirmed": True,
            "vm_allocated_at": alloc_now,
            "last_seen": alloc_now,
        },
        owner,
    )
    inst = repo.update(
        "instances",
        instance_id,
        {
            "state": "busy",
            "vm_allocated_at": alloc_now,
            "runtime_spec_reported": {"key": dict(PREP_SPEC_KEY)},
            "gpu_reported": "CPU",
            "last_seen_at": alloc_now,
        },
        owner,
    )
    try:
        ccu.open_instance_session(repo, pjob, lease, alloc_now)
    except Exception as exc:  # noqa: BLE001 - accounting must never block transfer
        log.warning("open_instance_session failed for model transfer instance=%s: %s", instance_id, type(exc).__name__)
    return inst, lease


def _is_instance_stopping(repo, owner: str, instance_id: str, lease_id: str) -> bool:
    inst = repo.get("instances", instance_id, owner)
    lease = repo.get("leases", lease_id, owner)
    if not inst or inst.get("state") in {"releasing", "cleanup_pending", "deleted", "quarantined"}:
        return True
    if inst.get("manual_stop_requested") or inst.get("force_stop") or inst.get("cu_fuse") == "hard_balance_floor":
        return True
    if not lease or lease.get("state") == "deleted" or lease.get("force_stop"):
        return True
    return False


def _create_drive_upload_session(transfer, sha: str, md5: str, size: int) -> tuple[dict | None, str | None, str | None]:
    """Host-side Drive dedup + resumable upload session creation.

    Returns ``(existing_meta, file_id, upload_url)``. If ``existing_meta`` is not None,
    the file already exists in Drive and no upload is needed.
    """
    drive = transfer.lib.drive
    root = drive.model_cache()["folder_id"]
    by_sha = drive._cached_folder("by-sha256", "by-sha256", root) if hasattr(drive, "_cached_folder") else drive._folder("by-sha256", root)
    parent = drive._cached_folder(f"by-sha256/{sha[:2]}", sha[:2], by_sha) if hasattr(drive, "_cached_folder") else drive._folder(sha[:2], by_sha)

    existing = transfer.find_uploaded(drive, parent, sha, md5, size)
    if existing:
        return existing, existing["id"], None

    response = drive._request("GET", drive.base_url + "/files/generateIds", params={"count": 1})
    ids = drive._ensure_ok(response, "模型上传文件 ID 分配").get("ids") or []
    if len(ids) != 1 or not re.fullmatch(r"[A-Za-z0-9_-]+", ids[0]):
        raise ModelError("Drive 未返回有效的上传文件 ID")
    file_id = ids[0]

    mime = "application/octet-stream"
    response = drive._request(
        "POST",
        drive.upload_url + "/files",
        params={"uploadType": "resumable", "fields": MODEL_TRANSFER_FIELDS},
        json_body={
            "id": file_id,
            "name": sha,
            "parents": [parent],
            "appProperties": {"sha256": sha, "size": str(size)},
        },
        headers={"X-Upload-Content-Length": str(size), "X-Upload-Content-Type": mime},
    )
    if response.status_code == 409:
        existing = transfer.uploaded_by_id(drive, file_id, sha, md5, size)
        if existing:
            return existing, existing["id"], None
    location = response.headers.get("location") or ""
    if response.status_code not in {200, 201} or not DriveStorage._controlled_upload_location(location):
        raise ModelError(f"Drive 模型上传会话创建失败（HTTP {response.status_code}）")
    return None, file_id, location


def _poll_remote_stage(
    transfer,
    executor,
    handle: dict,
    pjob: dict,
    execution_id: str,
    *,
    terminal_states: set[str],
    instance_id: str,
    lease_id: str,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    poll_interval: float = MODEL_TRANSFER_POLL_INTERVAL,
) -> dict:
    from .model_library import TransferPaused

    repo = transfer.lib.repo
    owner = transfer.lib.owner
    deadline = clock() + MODEL_TRANSFER_STAGE_TIMEOUT_SECONDS
    last_phase = None

    while True:
        if transfer.stopping():
            raise TransferPaused

        current_task = repo.get("model_downloads", transfer.task["id"], owner)
        if current_task and current_task.get("cancel_requested"):
            try:
                executor.cancel_model_transfer(handle, pjob, execution_id)
            except Exception:
                pass
            raise ModelError("模型准备已取消，可重试")

        if _is_instance_stopping(repo, owner, instance_id, lease_id):
            try:
                executor.cancel_model_transfer(handle, pjob, execution_id)
            except Exception:
                pass
            raise ModelError("Colab CPU 传输实例已停止或触发 CU 护栏，任务已中止")

        if clock() > deadline:
            try:
                executor.cancel_model_transfer(handle, pjob, execution_id)
            except Exception:
                pass
            raise ModelError("Colab CPU 模型传输超时，请重试")

        status = executor.poll_model_transfer(handle, pjob, execution_id)
        state = str(status.get("state") or "running")
        phase = status.get("phase")
        written = int(status.get("bytes") or 0)
        total = status.get("total")
        speed = status.get("speed")

        if phase in {"downloading", "verifying", "uploading"}:
            phase_changed = phase != last_phase
            repo.update(
                "model_downloads",
                transfer.task["id"],
                {
                    "state": phase,
                    "bytes": written,
                    "total": total,
                    "speed": speed,
                    "heartbeat": clock(),
                },
                owner,
            )
            if phase_changed:
                transfer.lib.update(transfer.model["id"], state=phase)
                last_phase = phase

        # Keep instance/lease heartbeat fresh during long transfers.
        now = clock()
        repo.update("instances", instance_id, {"last_seen_at": now}, owner)
        repo.update("leases", lease_id, {"last_seen": now, "deadline_epoch": now + MODEL_TRANSFER_ACTIVE_LEASE_SECONDS}, owner)

        if state in terminal_states:
            return status
        if state == "cancelled":
            raise ModelError(str(status.get("error_message") or "模型准备已取消，可重试"))
        if state == "failed":
            raise ModelError(str(status.get("error_message") or "Colab CPU 模型传输失败，请重试"))
        if poll_interval > 0:
            sleep(poll_interval)


def run_colab_cpu_transfer(
    transfer,
    *,
    imported: bool,
    remote_meta: dict | None,
    transfer_settings: dict,
    provider_factory: Callable | None = None,
    executor_factory: Callable | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    poll_interval: float = MODEL_TRANSFER_POLL_INTERVAL,
) -> None:
    """Execute one model library prepare or verify task on a Colab CPU runtime."""
    from .model_library import max_file_bytes

    repo = transfer.lib.repo
    owner = transfer.lib.owner
    model = transfer.model
    if provider_factory is None:
        from .account_health import require_drive_account

        require_drive_account(repo, owner, transfer.lib.storage_account(), resolve=False)
    expected = model.get("expected_sha256") or model.get("sha256")
    expected_size = model.get("expected_size")
    imported_meta: dict | None = None
    if imported:
        imported_meta = remote_meta or transfer.lib.metadata(model["drive_file_id"])
        imported_size = int(imported_meta["size"])
        if not imported_size or (expected_size and imported_size != int(expected_size)):
            raise ModelError("模型 SHA-256 或文件大小不匹配，未提交 ready；请核对来源和预期值")

    inst, lease = _acquire_transfer_instance(
        repo,
        owner,
        transfer.task,
        model,
        transfer_settings,
        provider_factory=provider_factory,
        clock=clock,
        sleep=sleep,
    )
    instance_id = inst["id"]
    lease_id = lease["id"]
    account_id = str(inst["account_id"])
    handle = lease["handle"]
    pjob = _pseudo_job(owner, instance_id, account_id, owner_job_id=lease.get("owner_job_id"))
    transfer.task_update(transfer_instance_id=instance_id, transfer_account_id=account_id)

    executor = executor_factory(pjob) if executor_factory else _default_executor_for(repo, pjob)
    force_stop_instance = False
    stage1_execution_id: str | None = None
    try:
        if imported:
            meta = imported_meta or transfer.lib.metadata(model["drive_file_id"])
            size = int(meta["size"])
            token = transfer.lib.drive.google.access_token("drive")
            exec_id = str(uuid.uuid4())
            payload = {
                "action": "verify_drive",
                "drive_file_id": meta["id"],
                "access_token": token,
                "filename": model["filename"],
                "model_type": model.get("model_type"),
                "expected_size": size,
                "expected_sha256": expected,
                "expected_md5": meta.get("md5Checksum"),
                "max_file_bytes": max_file_bytes(),
            }
            executor.start_model_transfer(handle, pjob, exec_id, payload)
            result = _poll_remote_stage(
                transfer,
                executor,
                handle,
                pjob,
                exec_id,
                terminal_states={"completed"},
                instance_id=instance_id,
                lease_id=lease_id,
                clock=clock,
                sleep=sleep,
                poll_interval=poll_interval,
            )
            sha = str(result.get("sha256") or "").lower()
            md5 = str(result.get("md5") or "").lower()
            reported_size = int(result.get("size") or 0)
            if (
                not reported_size
                or reported_size != size
                or (expected_size and reported_size != int(expected_size))
                or (expected and sha != expected)
            ):
                raise ModelError("模型 SHA-256 或文件大小不匹配，未提交 ready；请核对来源和预期值")
            if meta.get("md5Checksum") and md5 != meta["md5Checksum"]:
                raise ModelError("Drive 文件传输校验失败，请重试")
            remote = transfer.lib.metadata(meta["id"])
            if not transfer.matches(remote, sha, md5, size):
                raise ModelError("Drive 最终完整性检查失败，未提交 ready")
            transfer.finish(meta["id"], sha, size, md5, model.get("managed_file", False), source_verified=False)
            return

        # Stage 1: Download & hash/validate on Colab CPU VM.
        source_name = model.get("source")
        all_tokens = transfer.lib.tokens()
        scoped_tokens = {source_name: all_tokens[source_name]} if source_name in all_tokens else {}
        stage1_execution_id = str(uuid.uuid4())
        stage1_payload = {
            "action": "download_and_verify",
            "download_url": model["download_url"],
            "filename": model["filename"],
            "model_type": model.get("model_type"),
            "expected_sha256": expected,
            "expected_size": model.get("expected_size"),
            "source": source_name,
            "max_file_bytes": max_file_bytes(),
            "tokens": scoped_tokens,
        }
        executor.start_model_transfer(handle, pjob, stage1_execution_id, stage1_payload)
        stage1_result = _poll_remote_stage(
            transfer,
            executor,
            handle,
            pjob,
            stage1_execution_id,
            terminal_states={"downloaded"},
            instance_id=instance_id,
            lease_id=lease_id,
            clock=clock,
            sleep=sleep,
            poll_interval=poll_interval,
        )
        sha = str(stage1_result.get("sha256") or "").lower()
        md5 = str(stage1_result.get("md5") or "").lower()
        size = int(stage1_result.get("size") or 0)
        if not size or not sha or not md5 or (expected and sha != expected) or (model.get("expected_size") and size != model["expected_size"]):
            raise ModelError("模型 SHA-256 或文件大小不匹配，未提交 ready；请核对来源和预期值")

        # Host-side Drive dedup & resumable upload session creation (no refresh_token sent to Colab).
        transfer.progress("verifying", size, size, force=True)
        existing, file_id, upload_url = _create_drive_upload_session(transfer, sha, md5, size)
        if existing is not None:
            try:
                executor.cleanup_model_transfer(handle, pjob, stage1_execution_id)
            except Exception:
                pass
            stage1_execution_id = None
            target_file_id = existing["id"]
        else:
            stage2_execution_id = str(uuid.uuid4())
            stage2_payload = {
                "action": "upload",
                "source_execution_id": stage1_execution_id,
                "upload_url": upload_url,
                "size": size,
                "sha256": sha,
                "md5": md5,
            }
            executor.start_model_transfer(handle, pjob, stage2_execution_id, stage2_payload)
            _poll_remote_stage(
                transfer,
                executor,
                handle,
                pjob,
                stage2_execution_id,
                terminal_states={"completed"},
                instance_id=instance_id,
                lease_id=lease_id,
                clock=clock,
                sleep=sleep,
                poll_interval=poll_interval,
            )
            stage1_execution_id = None  # Stage 2 worker deletes stage1 directory in its finally block.
            target_file_id = file_id

        # Host independently confirms remote Drive metadata before committing ready.
        transfer.progress("verifying", size, size, force=True)
        remote = transfer.lib.metadata(target_file_id)
        if not transfer.matches(remote, sha, md5, size):
            raise ModelError("Drive 最终完整性检查失败，未提交 ready")
        transfer.finish(target_file_id, sha, size, md5, True, source_verified=True)
    except (MCPError, ColabError) as exc:
        force_stop_instance = True
        raise ModelError(f"Colab CPU 实例通信异常：{exc}") from exc
    except DriveError:
        raise
    finally:
        if stage1_execution_id is not None and not force_stop_instance:
            try:
                executor.cleanup_model_transfer(handle, pjob, stage1_execution_id)
            except Exception:
                pass
        if hasattr(executor, "close"):
            try:
                executor.close()
            except Exception:
                pass
        _release_to_idle(repo, owner, instance_id, lease_id, clock=clock, force_stop=force_stop_instance)
