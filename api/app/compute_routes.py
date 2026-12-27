"""Colab CU accounting endpoints and a CUDA feasibility job."""

import logging
import os
import time
from datetime import date as LocalDate
from typing import Literal

from fastapi import APIRouter, Depends, Query, Request

from .common import APIError, admin, current_user, get_store, ok
from .gpu import ccu
from .gpu.allocation_retry import (
    allocation_retry_settings,
    rest_allocation_retry_settings,
    save_allocation_retry_settings,
    save_rest_allocation_retry_settings,
)
from .gpu.colab import GoogleColabProvider
from .gpu.colab_rest_quota import rest_quota_overview
from .gpu.compute import GpuConfig
from .gpu.cu_guard import CuGuardService
from .gpu.google import GoogleService
from .gpu.model_download_priority import (
    model_download_priority_settings,
    save_model_download_priority_settings,
)
from .gpu.rates import (
    dynamic_rates_overview,
    recalculate_dynamic_rates,
    reset_dynamic_rates,
)
from .gpu.repository import Repository
from .gpu.specs import (
    gpu_spec_order_settings,
    record_discovered_gpu_specs,
    reset_gpu_spec_order,
    save_gpu_spec_order,
)

router = APIRouter(prefix="/api/gpu")


@router.get("/compute/cu-balance")
def cu_balance(request: Request, user=Depends(current_user), st=Depends(get_store)):
    if not ccu.sampling_enabled():
        raise APIError("CCU_SAMPLING_DISABLED", "当前环境未启用 Colab CU 余额查询", 409)
    repo = Repository(st)
    owner = user["id"]
    now = time.time()
    ccu.sync_sessions(repo, owner, now)
    snapshots = ccu.balance_snapshots(repo, owner, now=now)
    anomalies = ccu.reconcile_anomalies(repo, owner, snapshots, source="manual", now=now, notify=False)
    guard = CuGuardService(repo)
    guard.enforce(owner)
    return ok(
        {**ccu.summarize(snapshots), "snapshots": snapshots, "anomalies": anomalies, "guard": guard.state(owner)},
        request,
    )


@router.get("/cu/guard")
def get_cu_guard(request: Request, user=Depends(current_user), st=Depends(get_store)):
    return ok(CuGuardService(Repository(st)).state(user["id"]), request)


@router.put("/cu/guard")
def put_cu_guard(body: dict, request: Request, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    guard = CuGuardService(Repository(st))
    state = guard.save(user["id"], body)
    guard.enforce(user["id"])
    return ok(state, request)


def _validate_date_range(start_date: LocalDate | None, end_date: LocalDate | None) -> tuple[str | None, str | None]:
    if start_date and end_date and start_date > end_date:
        raise APIError("INVALID_DATE_RANGE", "起始日期不能晚于终止日期", 422)
    return (
        start_date.isoformat() if start_date else None,
        end_date.isoformat() if end_date else None,
    )


@router.get("/cu/sessions")
def get_cu_sessions(
    request: Request,
    date: LocalDate | None = None,
    start_date: LocalDate | None = None,
    end_date: LocalDate | None = None,
    kind: Literal[
        "all",
        "single_job",
        "smart_reuse",
        "multi_domain",
        "native_comfy",
        "prep",
        "model_transfer",
        "smoke",
    ] = "all",
    account_id: str | None = None,
    gpu_label: str | None = None,
    hide_zero_closed: bool = False,
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user=Depends(current_user),
    st=Depends(get_store),
):
    start, end = _validate_date_range(start_date, end_date)
    page = ccu.sessions_page(
        Repository(st),
        user["id"],
        date=date.isoformat() if date else None,
        start_date=start,
        end_date=end,
        kind=kind,
        account_id=account_id or None,
        gpu_label=gpu_label or None,
        hide_zero_closed=hide_zero_closed,
        limit=limit,
        offset=offset,
    )
    return ok(page, request)


@router.get("/cu/daily")
def get_cu_daily(
    request: Request,
    start_date: LocalDate | None = None,
    end_date: LocalDate | None = None,
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user=Depends(current_user),
    st=Depends(get_store),
):
    start, end = _validate_date_range(start_date, end_date)
    page = ccu.daily_history_page(
        Repository(st),
        user["id"],
        start_date=start,
        end_date=end,
        limit=limit,
        offset=offset,
    )
    return ok(page, request)


@router.get("/cu/breakdown")
def get_cu_breakdown(
    request: Request,
    group_by: Literal["account", "gpu"] = "account",
    start_date: LocalDate | None = None,
    end_date: LocalDate | None = None,
    user=Depends(current_user),
    st=Depends(get_store),
):
    start, end = _validate_date_range(start_date, end_date)
    summary = ccu.breakdown_summary(
        Repository(st),
        user["id"],
        group_by=group_by,
        start_date=start,
        end_date=end,
    )
    return ok(summary, request)


@router.get("/cu/rates")
def get_cu_rates(
    request: Request,
    refresh: bool = False,
    user=Depends(current_user),
    st=Depends(get_store),
):
    overview = dynamic_rates_overview(st, user["id"], force_refresh=refresh)
    return ok(overview, request)


@router.post("/cu/rates/reset")
def post_cu_rates_reset(
    request: Request,
    body: dict | None = None,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    raw_spec_id = body.get("spec_id") if isinstance(body, dict) else None
    if raw_spec_id is not None and not isinstance(raw_spec_id, str):
        raise APIError("INVALID_SPEC_ID", "spec_id 必须为字符串或空", 422)
    try:
        overview = reset_dynamic_rates(st, user["id"], spec_id=raw_spec_id)
    except ValueError as exc:
        raise APIError("INVALID_SPEC_ID", str(exc), 422) from exc
    return ok(overview, request)


@router.post("/cu/rates/recalculate")
def post_cu_rates_recalculate(
    request: Request,
    body: dict | None = None,
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    raw_spec_id = body.get("spec_id") if isinstance(body, dict) else None
    clear_reset = True if not isinstance(body, dict) else bool(body.get("clear_reset", True))
    if raw_spec_id is not None and not isinstance(raw_spec_id, str):
        raise APIError("INVALID_SPEC_ID", "spec_id 必须为字符串或空", 422)
    try:
        overview = recalculate_dynamic_rates(st, user["id"], spec_id=raw_spec_id, clear_reset=clear_reset)
    except ValueError as exc:
        raise APIError("INVALID_SPEC_ID", str(exc), 422) from exc
    return ok(overview, request)


def _require_account(repo, owner_id: str, account_id: str | None, *, require_allocation: bool = True) -> dict | None:
    """Resolve an explicit account without allowing owner or state fallback."""
    if account_id in (None, ""):
        return None
    if not isinstance(account_id, str):
        raise APIError("ACCOUNT_INVALID", "account_id必须为字符串", 422)
    account = repo.get("accounts", account_id, owner_id)
    if not account:
        raise APIError("ACCOUNT_NOT_FOUND", "指定的Google账号不存在或不属于当前用户", 404)
    from .gpu.account_health import account_error, colab_account_eligibility

    usable, code = colab_account_eligibility(
        account, repo.list("credentials", owner_id), require_allow_allocation=require_allocation, allow_test_stub=True,
    )
    if not usable and code in {"ACCOUNT_ARCHIVED", "ACCOUNT_COLAB_REAUTH_REQUIRED", "OAUTH_CLIENT_MISCONFIGURED"}:
        raise account_error(code)
    if account.get("enabled", True) is False or account.get("disabled", False) is True:
        raise APIError("ACCOUNT_DISABLED", "指定的Google账号已停用", 409)
    if require_allocation and account.get("allow_allocation", True) is False:
        raise APIError("ACCOUNT_UNAVAILABLE", "指定账号不允许分配GPU", 409)
    if account.get("authorized", account.get("connected", True)) is False:
        raise APIError("ACCOUNT_UNAUTHORIZED", "指定账号尚未完成授权", 409)
    return account


@router.get("/settings/gpu-order")
def get_gpu_order(request: Request, user=Depends(current_user), st=Depends(get_store)):
    return ok(gpu_spec_order_settings(st, user["id"]), request)


@router.get("/settings/allocation-retry")
def get_allocation_retry(request: Request, user=Depends(current_user), st=Depends(get_store)):
    return ok(allocation_retry_settings(st, user["id"]), request)


@router.get("/settings/allocation-retry-rest")
def get_allocation_retry_rest(request: Request, user=Depends(current_user), st=Depends(get_store)):
    return ok(rest_allocation_retry_settings(st, user["id"]), request)


@router.get("/compute/rest-quota")
def get_compute_rest_quota(request: Request, user=Depends(current_user), st=Depends(get_store)):
    return ok(rest_quota_overview(Repository(st), user["id"]), request)


def _sync_live_native_download_priority(store, owner_id: str) -> bool | None:
    """Best-effort hot-push of the updated download priority to an active local-mode native instance.

    Returns True if synced, False if an active local-mode native instance was unreachable,
    or None if no ready local-mode native instance is currently running.
    """
    from . import native_model_api
    from .gpu import native, native_lease_rules

    repo = Repository(store)
    lease = native.active_lease(repo, owner_id)
    if not lease or not lease.get("native_ready") or lease.get("native_draining") or native_lease_rules.restart_active(lease):
        return None
    storage = native.lease_storage(repo, lease)
    if storage.get("model_storage_mode") != "local":
        return None
    try:
        target = native.backend_target(repo, owner_id, lease)
        base, auth = target.base_url, target.headers
        channel = native_model_api.headers(base, auth, lease, repo=repo)
        context = native_model_api.runtime_context(repo, lease, credentials=False)
        with target.client(timeout=5) as client:
            native_model_api.rpc_sync("POST", base, channel, "/catalog", body=context, timeout=5, client=client)
        return True
    except Exception as exc:
        logging.getLogger(__name__).warning("live native download priority sync skipped (%s)", type(exc).__name__)
        return False


@router.get("/settings/model-download-priority")
def get_model_download_priority_route(request: Request, user=Depends(current_user), st=Depends(get_store)):
    return ok(model_download_priority_settings(st, user["id"]), request)


@router.put("/settings/model-download-priority")
def put_model_download_priority_route(body: dict, request: Request, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    if not isinstance(body, dict) or "priority" not in body:
        raise APIError("MODEL_DOWNLOAD_PRIORITY_INVALID", "请提供有效的 priority 字段", 422)
    try:
        saved = save_model_download_priority_settings(st, user["id"], body.get("priority"))
    except ValueError as exc:
        raise APIError("MODEL_DOWNLOAD_PRIORITY_INVALID", str(exc), 422) from exc
    except RuntimeError as exc:
        raise APIError("SCHEDULER_BUSY", str(exc), 503, True) from exc
    live_synced = _sync_live_native_download_priority(st, user["id"])
    return ok({**saved, "live_synced": live_synced}, request)


@router.put("/settings/allocation-retry")
def put_allocation_retry(body: dict, request: Request, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    if not isinstance(body, dict):
        raise APIError("ALLOCATION_RETRY_INVALID", "请提供有效的自动排队抢卡策略对象", 422)
    try:
        saved = save_allocation_retry_settings(st, user["id"], body)
    except ValueError as exc:
        raise APIError("ALLOCATION_RETRY_INVALID", str(exc), 422) from exc
    except RuntimeError as exc:
        raise APIError("SCHEDULER_BUSY", str(exc), 503, True) from exc
    return ok(saved, request)


@router.put("/settings/allocation-retry-rest")
def put_allocation_retry_rest(body: dict, request: Request, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    if not isinstance(body, dict):
        raise APIError("ALLOCATION_RETRY_REST_INVALID", "请提供有效的 REST 自动排队抢卡策略对象", 422)
    try:
        saved = save_rest_allocation_retry_settings(st, user["id"], body)
    except ValueError as exc:
        raise APIError("ALLOCATION_RETRY_REST_INVALID", str(exc), 422) from exc
    except RuntimeError as exc:
        raise APIError("SCHEDULER_BUSY", str(exc), 503, True) from exc
    return ok(saved, request)


@router.put("/settings/gpu-order")
def put_gpu_order(body: dict, request: Request, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    if not isinstance(body, dict) or not isinstance(body.get("ordered_specs"), list):
        raise APIError("GPU_ORDER_INVALID", "请提供 ordered_specs 数组", 422)
    try:
        saved = save_gpu_spec_order(st, user["id"], body["ordered_specs"])
    except ValueError as exc:
        raise APIError("GPU_ORDER_INVALID", str(exc), 422) from exc
    except RuntimeError as exc:
        raise APIError("SCHEDULER_BUSY", str(exc), 503, True) from exc
    return ok(saved, request)


@router.post("/settings/gpu-order/reset")
def reset_gpu_order(request: Request, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    try:
        saved = reset_gpu_spec_order(st, user["id"])
    except RuntimeError as exc:
        raise APIError("SCHEDULER_BUSY", str(exc), 503, True) from exc
    return ok(saved, request)


@router.post("/settings/gpu-order/discover")
def discover_gpu_order(request: Request, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    if os.getenv("STUDIO_OFFLINE_TEST") == "1":
        raise APIError("OFFLINE_MODE", "站点处于离线测试模式，不能连接 Colab 探测上游 GPU", 409)
    if not GpuConfig.from_env().real_enabled:
        raise APIError("REAL_GPU_DISABLED", "真实 GPU 未启用，不能连接 Colab 探测上游 GPU", 409)
    repo = Repository(st)
    owner = user["id"]
    accounts = [
        row
        for row in repo.list("accounts", owner)
        if row.get("enabled", True) is not False and row.get("disabled", False) is not True
    ]
    account_ids = [row.get("account_id") or row["id"] for row in accounts]
    connected_ids: list[str | None] = []
    for aid in account_ids:
        try:
            if GoogleService(repo, owner, account_id=aid).status().get("colab", {}).get("connected"):
                connected_ids.append(aid)
        except Exception:
            continue
    if not connected_ids and not account_ids:
        try:
            if GoogleService(repo, owner).status().get("colab", {}).get("connected"):
                connected_ids.append(None)
        except Exception:
            pass
    collected: list[dict] = []
    errors: list[dict] = []
    checked = 0
    for aid in connected_ids:
        checked += 1
        provider = GoogleColabProvider(repo, owner, account_id=aid)
        try:
            collected.extend(provider.list_specs() or [])
        except Exception as exc:
            errors.append({"account_id": aid, "error": str(exc)[:160]})
        finally:
            if hasattr(provider, "close"):
                provider.close()
    settings_data, newly = record_discovered_gpu_specs(st, owner, collected)
    return ok(
        {
            **settings_data,
            "newly_discovered": newly,
            "checked_accounts": checked,
            "errors": errors,
        },
        request,
    )
