"""Colab CU accounting endpoints and a CUDA feasibility job."""

import logging
import os
import time
from datetime import date as LocalDate
from typing import Literal

from fastapi import APIRouter, Depends, Query, Request

from .common import APIError, admin, current_user, get_store, ok
from .gpu import ccu
from .gpu.allocation_retry import allocation_retry_settings, save_allocation_retry_settings
from .gpu.colab import GoogleColabProvider
from .gpu.compute import GpuConfig
from .gpu.cu_guard import CuGuardService
from .gpu.google import GoogleService
from .gpu.manifest import digest
from .gpu.model_download_priority import (
    model_download_priority_settings,
    save_model_download_priority_settings,
)
from .gpu.output_transport import (
    creation_output_transport_settings,
    save_creation_output_transport_settings,
)
from .gpu.rates import (
    dynamic_rate_map,
    dynamic_rates_overview,
    minute_rate,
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
    ccu.sync_sessions(repo, owner, time.time())
    snapshots = ccu.balance_snapshots(repo, owner)
    guard = CuGuardService(repo)
    guard.enforce(owner)
    return ok({**ccu.summarize(snapshots), "snapshots": snapshots, "guard": guard.state(owner)}, request)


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



@router.post("/admin/compute/smoke")
def cuda_smoke(body: dict, request: Request, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    cfg = GpuConfig.from_env()
    if body.get("confirmed") is not True:
        raise APIError("CONFIRMATION_REQUIRED", "此测试会真实消费点数，必须明确确认", 403)
    if not cfg.real_enabled:
        raise APIError("REAL_GPU_DISABLED", "真实 GPU 开关尚未启用")
    account_id = body.get("account_id")
    if not isinstance(account_id, str) or not account_id.strip():
        raise APIError("ACCOUNT_REQUIRED", "真实冒烟必须明确选择Google账号", 422)
    key = request.headers.get("Idempotency-Key")
    if not key or len(key) > 200:
        raise APIError("IDEMPOTENCY_REQUIRED", "必须提供固定幂等键，重试沿用原值")
    repo = Repository(st)
    smoke_account = _require_account(repo, user["id"], account_id)
    previous = next((j for j in repo.list("jobs", user["id"]) if j.get("idempotency_key") == key), None)
    raw = {
        "kind": "system-cuda-smoke",
        "requested_spec": body.get("spec"),
        "max_runtime_minutes": 5,
        "execution_policy": {
            "provider": "colab",
            "account_id": account_id,
            "max_runtime_minutes": 5,
            "shutdown_after_job": True,
        },
    }
    if previous:
        if previous.get("body_hash") != digest(raw):
            raise APIError("IDEMPOTENCY_CONFLICT", "幂等键已用于其他参数", 409)
        return ok({"id": previous["id"], "job_id": previous["id"], "state": previous["state"]}, request, 202)
    if body.get("spec") and smoke_account:
        from .gpu.account_health import account_allows_allocation_spec, account_error

        if not account_allows_allocation_spec(smoke_account, body.get("spec")):
            raise account_error(
                "ACCOUNT_SPEC_ALLOCATION_DISABLED",
                account_alias=smoke_account.get("alias"),
                spec=body.get("spec"),
            )
    CuGuardService(repo).check(user["id"], "colab", account_id)
    google = GoogleService(repo, user["id"], account_id=account_id)
    if not google.status()["colab"]["connected"]:
        raise APIError("GOOGLE_NOT_CONNECTED", "请先完成个人 Colab OAuth 授权")
    specs = GoogleColabProvider(repo, user["id"], account_id=account_id).list_specs()
    eligible = [
        s
        for s in specs
        if s.get("eligible") is True and (s.get("key") or {}).get("variant") in {"GPU", "VARIANT_GPU"}
    ]
    requested = body.get("spec")
    if requested:
        eligible = [s for s in eligible if s.get("key") == requested.get("key", requested)]
    if not eligible:
        raise APIError("GPU_UNAVAILABLE", "当前账号没有符合请求的可用 GPU 规格")
    if smoke_account:
        from .gpu.account_health import account_allows_allocation_spec, account_error

        allowed_eligible = [s for s in eligible if account_allows_allocation_spec(smoke_account, s)]
        if not allowed_eligible:
            raise account_error(
                "ACCOUNT_SPEC_ALLOCATION_DISABLED",
                account_alias=smoke_account.get("alias"),
                spec=requested or eligible[0],
            )
        eligible = allowed_eligible
    project_id = "system-smoke-" + user["id"][:40]
    with st.dispatch_lock() as acquired:
        if not acquired:
            raise APIError("SCHEDULER_BUSY", "调度正在同步，请稍后用相同幂等键重试", 503, True)
        from .gpu.native import guard_generation

        guard_generation(repo, user["id"], raw["execution_policy"])
        if not st.get("projects", project_id, user["id"]):
            st.create(
                "projects", user["id"], {"title": "GPU 可行性检查", "system": True}, record_id=project_id
            )
        job, created = repo.create_job(user["id"], raw, key)
        if created:
            rate = minute_rate(
                eligible[0],
                fallback_rate=cfg.unit_rate,
                dynamic_rates=dynamic_rate_map(repo, user["id"]),
            )
            snapshot = {
                "system_smoke": True,
                "manifest": {
                    "executor": "cuda-smoke",
                    "parameters": {},
                    "state": "published",
                    "reviewed": True,
                },
                "resolved_params": {},
                "api_graph": {},
                "bound_graph": {},
                "model_revision": None,
                "workflow_sha256": digest({"system": "cuda-smoke", "version": 1}),
                "dependency_lock": {},
            }
            job = repo.update(
                "jobs",
                job["id"],
                {
                    "project_id": project_id,
                    "provider": "colab",
                    "instance_pool": "ephemeral",
                    "account_id": account_id,
                    "requested_account_id": account_id,
                    "execution_policy": raw["execution_policy"],
                    "model_id": "system-cuda-smoke",
                    "workflow_key": "system/cuda-smoke",
                    "workflow_version": 1,
                    "snapshot": snapshot,
                    "requested_spec": eligible[0],
                    "initial_requested_spec": eligible[0],
                    "max_runtime_minutes": raw["max_runtime_minutes"],
                    "estimated_units": raw["max_runtime_minutes"] * rate if rate is not None else None,
                    "unit_rate": rate,
                },
                user["id"],
            )
            repo.event(
                job["id"],
                user["id"],
                "queued",
                f"已确认真实 CUDA 冒烟：仅测试 GPU，最长{raw['max_runtime_minutes']}分钟，结束即释放运行时",
            )
    return ok(
        {
            "id": job["id"],
            "job_id": job["id"],
            "state": job["state"],
            "estimated_units": job["estimated_units"],
        },
        request,
        202,
    )


@router.get("/settings/gpu-order")
def get_gpu_order(request: Request, user=Depends(current_user), st=Depends(get_store)):
    return ok(gpu_spec_order_settings(st, user["id"]), request)


@router.get("/settings/allocation-retry")
def get_allocation_retry(request: Request, user=Depends(current_user), st=Depends(get_store)):
    return ok(allocation_retry_settings(st, user["id"]), request)


def _sync_live_native_download_priority(store, owner_id: str) -> bool | None:
    """Best-effort hot-push of the updated download priority to an active local-mode native instance.

    Returns True if synced, False if an active local-mode native instance was unreachable,
    or None if no ready local-mode native instance is currently running.
    """
    from . import native_model_api
    from .gpu import native

    repo = Repository(store)
    lease = native.active_lease(repo, owner_id)
    if not lease or not lease.get("native_ready") or lease.get("native_draining") or native.restart_active(lease):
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


@router.get("/settings/creation-output-transport")
def get_creation_output_transport_route(request: Request, user=Depends(current_user), st=Depends(get_store)):
    return ok(creation_output_transport_settings(st, user["id"]), request)


@router.put("/settings/creation-output-transport")
def put_creation_output_transport_route(body: dict, request: Request, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    if not isinstance(body, dict) or "mode" not in body:
        raise APIError("CREATION_OUTPUT_TRANSPORT_INVALID", "请提供有效的 mode 字段", 422)
    try:
        saved = save_creation_output_transport_settings(st, user["id"], body.get("mode"))
    except ValueError as exc:
        raise APIError("CREATION_OUTPUT_TRANSPORT_INVALID", str(exc), 422) from exc
    except RuntimeError as exc:
        raise APIError("SCHEDULER_BUSY", str(exc), 503, True) from exc
    return ok(saved, request)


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
