"""HTTP boundary for owner-scoped GPU instances and the controlled workbench."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import APIError, current_user, ok
from .gpu.instances import AllocationError, InstanceConflict, InstanceServiceError
from .gpu.workbench import WorkbenchError
from .job_history import safe_log
from .presenters import public_job

router = APIRouter(prefix="/api/gpu")


class RetentionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # ``retention_mode`` is the v0.2 client spelling; ``mode`` remains a
    # compatibility alias used by the first offline API clients.
    mode: Literal["save", "smart", "retain"] | None = None
    retention_mode: Literal["save", "smart", "retain"] | None = None
    idle_minutes: int = Field(default=0, ge=0)
    extend_mode: Literal["reset", "extend"] = "reset"
    extend_hard_deadline: bool = False
    key: str | None = Field(default=None, min_length=1, max_length=200)
    expected_version: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def has_mode(self):
        if not self.mode and not self.retention_mode:
            raise ValueError("retention_mode不能为空")
        if self.mode and self.retention_mode and self.mode != self.retention_mode:
            raise ValueError("mode与retention_mode不能冲突")
        return self


class StopInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str | None = Field(default=None, min_length=1, max_length=200)
    confirmed: bool


class TransferInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_pool: Literal["creation", "native", "ephemeral"]
    confirmed: bool
    expected_version: int | None = Field(default=None, ge=0)
    key: str | None = Field(default=None, min_length=1, max_length=200)
    creation_options: dict[str, Any] | None = None
    native_options: dict[str, Any] | None = None


class WorkbenchActionInput(BaseModel):
    model_config = ConfigDict(extra="allow")
    action: str = Field(min_length=1, max_length=64)
    key: str | None = Field(default=None, max_length=200)


_PUBLIC_SECRET_NAMES = {
    "handle",
    "runtime_handle",
    "connectioninfo",
    "connection_info",
    "connection_token",
    "access_token",
    "refresh_token",
    "token",
    "secret",
    "password",
    "cookie",
    "authorization",
    "signed_url",
    "runtime_name",
}


def _safe_public(value: Any):
    """Remove credential-bearing fields even if a service.public implementation errs."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            normalized = str(key).lower()
            if normalized in _PUBLIC_SECRET_NAMES or any(
                marker in normalized for marker in ("token", "secret", "password", "authorization", "cookie")
            ):
                continue
            result[key] = _safe_public(item)
        return result
    if isinstance(value, list):
        return [_safe_public(item) for item in value]
    return value


def _service(request: Request):
    return request.app.state.instance_service


def _repo(request: Request):
    return request.app.state.repo


def _domain_error(exc):
    if isinstance(exc, InstanceConflict):
        return APIError("INSTANCE_CONFLICT", str(exc), 409, True)
    if isinstance(exc, AllocationError):
        return APIError("INSTANCE_OPERATION_REJECTED", str(exc), 422)
    if isinstance(exc, KeyError):
        return APIError("NOT_FOUND", "实例不存在或不属于当前用户", 404)
    if isinstance(exc, InstanceServiceError):
        return APIError("INSTANCE_OPERATION_FAILED", str(exc), 503, True)
    return None


def _instance(service, instance_id: str, owner: str):
    try:
        row = service.get(owner, instance_id)
    except (InstanceServiceError, KeyError) as exc:
        raise _domain_error(exc) from exc
    if not row:
        raise APIError("NOT_FOUND", "实例不存在或不属于当前用户", 404)
    return row


def _public(service, row):
    return _safe_public(service.public(row))


def _jobs_for_instance(request: Request, instance_id: str, owner: str) -> list[dict]:
    repo = _repo(request)
    if hasattr(repo, "list_jobs_for_instance"):
        return repo.list_jobs_for_instance(owner, instance_id)
    return [row for row in repo.list("jobs", owner) if row.get("instance_id") == instance_id]


def _events_for_instance(request: Request, instance_id: str, owner: str) -> list[dict]:
    try:
        return _service(request).events(owner, instance_id)
    except (InstanceServiceError, KeyError) as exc:
        raise _domain_error(exc) from exc


def _related(request: Request, instance_id: str, owner: str):
    return _jobs_for_instance(request, instance_id, owner), _events_for_instance(request, instance_id, owner)


def _public_job_item(job: dict):
    return _safe_public(public_job(job))


@router.get("/instances")
def instances(
    request: Request,
    state: str | None = None,
    detail: bool = False,
    include_cleared: bool = False,
    user=Depends(current_user),
):
    service = _service(request)
    owner = user["id"]
    rows = [
        row
        for row in service.list(owner, state=state)
        if include_cleared or not (row.get("state") == "deleted" and row.get("history_cleared_at") is not None)
    ]
    jobs_by_instance: dict[str, list[dict]] | None = None
    events_by_instance: dict[str, list[dict]] | None = None
    if detail and rows:
        instance_ids = [row["id"] for row in rows]
        wanted_ids = set(instance_ids)
        jobs_by_instance = {iid: [] for iid in instance_ids}
        for job in _repo(request).list("jobs", owner):
            iid = job.get("instance_id")
            if iid in wanted_ids:
                jobs_by_instance[iid].append(job)
        if hasattr(service, "events_by_instance"):
            try:
                events_by_instance = service.events_by_instance(owner, instance_ids)
            except (InstanceServiceError, KeyError) as exc:
                raise _domain_error(exc) from exc
    result = []
    for row in rows:
        item = _public(service, row)
        if detail:
            if jobs_by_instance is not None and events_by_instance is not None:
                jobs = jobs_by_instance.get(row["id"], [])
                events = events_by_instance.get(row["id"], [])
            else:
                jobs, events = _related(request, row["id"], owner)
            item["jobs"] = [_public_job_item(job) for job in jobs]
            item["events"] = [_safe_public(event) for event in events]
        result.append(item)
    return ok(result, request)


@router.post("/instances/history/clear")
def clear_instance_history(request: Request, user=Depends(current_user)):
    try:
        cleared = _service(request).clear_history(user["id"])
    except InstanceServiceError as exc:
        raise _domain_error(exc) from exc
    return ok({"cleared": cleared}, request)


@router.get("/instances/{instance_id}")
def instance_detail(instance_id: str, request: Request, user=Depends(current_user)):
    service = _service(request)
    row = _instance(service, instance_id, user["id"])
    jobs, events = _related(request, instance_id, user["id"])
    item = _public(service, row)
    item["jobs"] = [_public_job_item(job) for job in jobs]
    item["events"] = [_safe_public(event) for event in events]
    return ok(item, request)


@router.get("/instances/{instance_id}/jobs")
def instance_jobs(instance_id: str, request: Request, user=Depends(current_user)):
    service = _service(request)
    _instance(service, instance_id, user["id"])
    jobs = _jobs_for_instance(request, instance_id, user["id"])
    return ok([_public_job_item(job) for job in jobs], request)


@router.get("/instances/{instance_id}/events")
def instance_events(instance_id: str, request: Request, user=Depends(current_user)):
    service = _service(request)
    _instance(service, instance_id, user["id"])
    events = _events_for_instance(request, instance_id, user["id"])
    return ok([_safe_public(event) for event in events], request)


def _public_inspector_event(event: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("id", "instance_id", "job_id", "state", "event_type", "source", "reason", "created_at"):
        if event.get(key) is not None:
            out[key] = _safe_public(event[key])
    if event.get("message") is not None:
        out["message"] = safe_log(event["message"])
    return out


_ACTIVE_INSTANCE_STATES = frozenset(
    {"requested", "allocating", "ready", "busy", "retained_idle", "transferring", "releasing"}
)
_RUNNING_JOB_STATES = frozenset(
    {
        "queued",
        "validating",
        "waiting_for_capacity",
        "submitted",
        "allocating",
        "preparing",
        "loading",
        "running",
        "uploading",
        "cleaning_up",
        "cleanup_pending",
    }
)


def _load_inspector_snapshot(
    request: Request,
    instance_id: str,
    owner: str,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    from .gpu import ccu, native, recovery

    service = _service(request)
    repo = _repo(request)
    row = _instance(service, instance_id, owner)
    pub_instance = _public(service, row)
    jobs, events = _related(request, instance_id, owner)
    billing = ccu.instance_session_summary(repo, owner, instance_id)

    pool = str(pub_instance.get("instance_pool") or "creation")
    state = str(pub_instance.get("state") or "")
    is_active = state in _ACTIVE_INSTANCE_STATES and not bool(pub_instance.get("runtime_deleted"))

    native_lease = None
    is_native_live = False
    native_ready = False
    native_restarting = False
    native_draining = False
    native_storage: dict[str, Any] = {}
    can_restart_native = False
    if pool == "native" and is_active:
        import time

        try:
            active_lease = native.active_lease(repo, owner)
        except Exception:
            active_lease = None
        if isinstance(active_lease, dict) and active_lease.get("instance_id") == instance_id:
            native_lease = active_lease
            is_native_live = True
            native_ready = bool(active_lease.get("native_ready"))
            native_restarting = bool(native.restart_active(active_lease))
            native_draining = bool(
                row.get("native_draining")
                or active_lease.get("native_draining")
                or row.get("manual_stop_requested")
                or state == "releasing"
            )
            retry_blocked = bool((active_lease.get("native_restart") or {}).get("retry_blocked"))
            borrowed = bool(active_lease.get("reverse_borrow_job_id") or row.get("reverse_borrow_job_id"))
            raw_deadline = active_lease.get("deadline_epoch")
            lease_expired = (
                isinstance(raw_deadline, (int, float))
                and not isinstance(raw_deadline, bool)
                and time.time() >= float(raw_deadline)
            )
            busy_job = bool(active_lease.get("current_job_id") or row.get("current_job_id"))
            can_restart_native = bool(
                native_ready
                and not native_restarting
                and not native_draining
                and not retry_blocked
                and not borrowed
                and not lease_expired
                and not busy_job
            )
            try:
                native_storage = dict(native.lease_storage(repo, active_lease) or {})
            except Exception:
                native_storage = {}

    runtime: dict[str, Any] = {
        "pool": pool,
        "is_active": is_active,
        "is_native_live": is_native_live,
        "native_ready": native_ready,
        "native_restarting": native_restarting,
        "native_draining": native_draining,
        "can_restart_native": can_restart_native,
        "native_storage_mode": native_storage.get("model_storage_mode"),
        "native_cache_gb": native_storage.get("cache_gb"),
        "native_cache_max_age_minutes": native_storage.get("cache_max_age_minutes"),
        "creation_runtime": _safe_public(pub_instance.get("creation_runtime"))
        if isinstance(pub_instance.get("creation_runtime"), dict)
        else None,
        "telemetry": None,
    }

    recovery_plan = None
    try:
        rec_summary = recovery.status_summary(repo, owner)
        for plan in (rec_summary.get("active_plans") or []):
            if isinstance(plan, dict) and (
                plan.get("id") == pub_instance.get("recovery_plan_id")
                or plan.get("source_instance_id") == instance_id
                or plan.get("target_instance_id") == instance_id
            ):
                recovery_plan = _safe_public(plan)
                break
    except Exception:
        recovery_plan = None

    sanitized_events = [_public_inspector_event(ev) for ev in events if isinstance(ev, dict)]
    sanitized_events.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)

    artifact_ids: set[str] = set()
    completed_jobs = 0
    failed_jobs = 0
    running_jobs = 0
    for job in jobs:
        if not isinstance(job, dict):
            continue
        jstate = str(job.get("state") or "").lower()
        if jstate == "completed":
            completed_jobs += 1
        elif jstate in {"failed", "cancelled", "timed_out"}:
            failed_jobs += 1
        elif jstate in _RUNNING_JOB_STATES:
            running_jobs += 1
        for aid in job.get("output_asset_ids") or []:
            if isinstance(aid, str) and aid:
                artifact_ids.add(aid)

    summary = {
        "total_jobs": len(jobs),
        "completed_jobs": completed_jobs,
        "failed_jobs": failed_jobs,
        "running_jobs": running_jobs,
        "total_artifacts": len(artifact_ids),
        "total_events": len(sanitized_events),
    }
    return pub_instance, billing, sanitized_events, runtime, recovery_plan, {"summary": summary, "native_lease": native_lease}


@router.get("/instances/{instance_id}/inspector")
async def instance_inspector(
    instance_id: str,
    request: Request,
    refresh_telemetry: bool = False,
    user=Depends(current_user),
):
    owner = user["id"]
    pub_instance, billing, sanitized_events, runtime, recovery_plan, extra = await asyncio.to_thread(
        _load_inspector_snapshot, request, instance_id, owner
    )
    native_lease = extra.get("native_lease")
    if (
        runtime.get("is_native_live")
        and runtime.get("native_ready")
        and not runtime.get("native_restarting")
        and not runtime.get("native_draining")
        and native_lease
    ):
        try:
            from .native_routes import _fetch_native_telemetry

            telemetry = await _fetch_native_telemetry(
                _repo(request),
                owner,
                native_lease,
                force_refresh=refresh_telemetry,
                app=request.app,
            )
            runtime["telemetry"] = _safe_public(telemetry) if isinstance(telemetry, dict) else None
        except Exception:
            runtime["telemetry"] = None

    response = ok(
        _safe_public(
            {
                "instance": pub_instance,
                "billing": billing,
                "runtime": runtime,
                "events": sanitized_events,
                "recovery": recovery_plan,
                "summary": extra.get("summary") or {},
            }
        ),
        request,
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@router.patch("/instances/{instance_id}/retention", status_code=202)
def retention(instance_id: str, body: RetentionInput, request: Request, user=Depends(current_user)):
    service = _service(request)
    row = _instance(service, instance_id, user["id"])
    if row.get("state") in {"deleted", "unknown", "cleanup_pending", "quarantined"}:
        raise APIError("INSTANCE_READ_ONLY", "实例已失效，不能修改保留策略", 409)
    mode = body.mode or body.retention_mode
    key = body.key or request.headers.get("Idempotency-Key")
    if not key:
        raise APIError("IDEMPOTENCY_REQUIRED", "保留策略更新必须提供固定幂等键")

    try:
        kwargs: dict[str, Any] = {"expected_version": body.expected_version}
        if body.extend_mode != "reset":
            kwargs["extend_mode"] = body.extend_mode
        if body.extend_hard_deadline:
            kwargs["extend_hard_deadline"] = True
        value = service.retention(
            user["id"], instance_id, mode, body.idle_minutes, key, **kwargs
        )
    except (InstanceServiceError, KeyError) as exc:
        raise _domain_error(exc) from exc
    return ok(_public(service, value), request, 202)


@router.post("/instances/{instance_id}/stop", status_code=202)
def stop_instance(instance_id: str, body: StopInput, request: Request, user=Depends(current_user)):
    service = _service(request)
    row = _instance(service, instance_id, user["id"])
    if body.confirmed is not True:
        raise APIError("CONFIRMATION_REQUIRED", "停止实例必须明确 confirmed=true", 422)
    key = body.key or request.headers.get("Idempotency-Key")
    if not key:
        raise APIError("IDEMPOTENCY_REQUIRED", "停止实例必须提供固定幂等键")
    if row.get("state") == "deleted":
        return ok({"id": instance_id, "state": "deleted", "operation": "already_deleted"}, request, 202)
    try:
        value = service.stop(user["id"], instance_id, key)
    except (InstanceServiceError, KeyError) as exc:
        raise _domain_error(exc) from exc
    if row.get("lease_id"):
        from .gpu.native import close_ssh_session

        lease = service.repo.get("leases", row["lease_id"], user["id"])
        if lease:
            close_ssh_session(lease)
    return ok(_public(service, value), request, 202)


@router.post("/instances/{instance_id}/acknowledge-auth-lost")
def acknowledge_auth_lost(instance_id: str, request: Request, user=Depends(current_user)):
    import time

    from .gpu.credential_lifecycle import acknowledge_auth_lost as acknowledge

    service = _service(request)
    _instance(service, instance_id, user["id"])
    return ok(_public(service, acknowledge(service.repo, user["id"], instance_id, time.time())), request)


@router.get("/instances/{instance_id}/transfer-preview")
def transfer_preview(instance_id: str, request: Request, user=Depends(current_user)):
    from .gpu import transfer

    _instance(_service(request), instance_id, user["id"])
    preview = transfer.preview_transfer(
        _repo(request),
        user["id"],
        instance_id,
        is_admin=(user.get("role") == "admin"),
    )
    return ok(_safe_public(preview), request)


@router.post("/instances/{instance_id}/transfer", status_code=202)
def transfer_instance(instance_id: str, body: TransferInput, request: Request, user=Depends(current_user)):
    from .gpu import transfer

    is_admin = user.get("role") == "admin"
    if body.target_pool == "ephemeral" and not is_admin:
        raise APIError("FORBIDDEN", "仅管理员可将实例转移至冒烟域", 403)
    header_key = request.headers.get("Idempotency-Key")
    if body.key and header_key and body.key != header_key:
        raise APIError("IDEMPOTENCY_CONFLICT", "请求头与正文幂等键不一致", 409)
    key = body.key or header_key
    if not key:
        raise APIError("IDEMPOTENCY_REQUIRED", "域转移必须提供固定幂等键", 422)
    try:
        result = transfer.start_transfer(
            _repo(request),
            _service(request),
            user["id"],
            instance_id,
            body.model_dump(),
            key,
            is_admin=is_admin,
        )
    except (InstanceServiceError, KeyError) as exc:
        raise _domain_error(exc) from exc
    return ok(_safe_public(result), request, 202)


def _workbench(request: Request):
    return request.app.state.workbench_service


@router.get("/instances/{instance_id}/workbench")
def workbench_info(instance_id: str, request: Request, user=Depends(current_user)):
    service = _service(request)
    row = _instance(service, instance_id, user["id"])
    return ok(_workbench(request).describe(user["id"], row), request)


@router.post("/instances/{instance_id}/workbench/actions")
def workbench_action(instance_id: str, body: WorkbenchActionInput, request: Request, user=Depends(current_user)):
    service = _service(request)
    row = _instance(service, instance_id, user["id"])
    payload = body.model_dump(exclude={"action", "key"})
    key = request.headers.get("Idempotency-Key") or body.key
    if body.key and request.headers.get("Idempotency-Key") and body.key != request.headers["Idempotency-Key"]:
        raise APIError("IDEMPOTENCY_CONFLICT", "请求头与正文幂等键不一致", 409)
    try:
        result = _workbench(request).execute(user["id"], row, body.action, payload, key)
    except WorkbenchError as exc:
        raise APIError(exc.code, str(exc), exc.status, exc.retryable) from exc
    return ok(_safe_public(result), request, 202 if body.action in {"set_reviewed_params", "queue_reviewed_workflow", "stop_current_job"} else 200)


@router.get("/workflows/{workflow_key}/preview")
def workflow_graph_preview(
    workflow_key: str,
    request: Request,
    version: str,
    draft: bool = False,
    user=Depends(current_user),
):
    """Owner-scoped offline graph preview; drafts are read-only and never executable."""
    wb = _workbench(request)
    try:
        result = wb.get_reviewed_graph(
            user["id"], {"workflow_key": workflow_key, "workflow_version": version, "allow_draft": draft}
        )
    except WorkbenchError as exc:
        raise APIError(exc.code, str(exc), exc.status, exc.retryable) from exc
    return ok(_safe_public(result), request)


__all__ = ["router", "RetentionInput", "StopInput", "WorkbenchActionInput"]
