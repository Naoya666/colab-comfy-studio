"""Batch and lease HTTP boundary; admission stays injected by application assembly."""
import inspect
import os

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from .common import APIError, current_user, get_store, ok, own
from .gpu.manifest import digest
from .gpu.repository import Repository
from .gpu.scheduler import Scheduler
from .job_schemas import normalize_policy
from .prompt_library import commit_wildcard_seq_advances, load_wildcard_seq_state


def build_batch_router(JobInput, admit_job, public_job):
    router=APIRouter()
    admit_params = inspect.signature(admit_job).parameters
    supports_deferred_seq = (
        ("_seq_state" in admit_params and "_seq_advances" in admit_params)
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in admit_params.values())
    )
    class BatchInput(BaseModel):
        model_config = ConfigDict(extra="forbid")
        jobs: list[JobInput] = Field(min_length=1, max_length=100)
        mode: str = "save"
        idle_seconds: int = Field(default=120, ge=0, le=300)


    @router.post("/batches", status_code=202)
    def create_batch(body: BatchInput, request: Request, user=Depends(current_user), st=Depends(get_store)):
        key = request.headers.get("Idempotency-Key", "")
        if not key or len(key) > 200:
            raise APIError("IDEMPOTENCY_REQUIRED", "批次必须提供 Idempotency-Key")
        if body.mode not in {"save", "smart", "batch", "retain"}:
            raise APIError("POLICY_INVALID", "未知运行策略")
        normalized = [normalize_policy(job.execution_policy) for job in body.jobs]
        explicit_lifecycles = {
            policy["lifecycle"]
            for policy, job in zip(normalized, body.jobs)
            if "lifecycle" in job.execution_policy.model_fields_set
        }
        if len(explicit_lifecycles) > 1:
            raise APIError("POLICY_INVALID", "同一批次的生命周期策略必须一致")
        if "mode" in body.model_fields_set:
            lifecycle = body.mode
            if explicit_lifecycles and explicit_lifecycles != {lifecycle}:
                raise APIError("POLICY_INVALID", "批次策略与子任务生命周期冲突")
        elif explicit_lifecycles:
            lifecycle = next(iter(explicit_lifecycles))
        else:
            lifecycle = body.mode
        if any(policy["lifecycle"] != lifecycle for policy in normalized if "lifecycle" in policy):
            # The comparison is intentionally only meaningful for explicitly
            # supplied child policies; omitted lifecycle fields inherit mode.
            explicit_values = {
                policy["lifecycle"]
                for policy, job in zip(normalized, body.jobs)
                if "lifecycle" in job.execution_policy.model_fields_set
            }
            if explicit_values and explicit_values != {lifecycle}:
                raise APIError("POLICY_INVALID", "同一批次的生命周期策略必须一致")
        account_ids = {policy.get("account_id") for policy in normalized}
        account_strategies = {
            (policy.get("account_selection_strategy") or "smart")
            for policy in normalized
            if not policy.get("account_id")
        }
        instance_ids = {policy.get("instance_id") for policy in normalized}
        reuse_actions = {policy.get("reuse_action", "auto") for policy in normalized}
        replace_ids = {policy.get("replace_instance_id") for policy in normalized}
        if (
            len(account_ids) > 1
            or len(account_strategies) > 1
            or len(instance_ids) > 1
            or len(reuse_actions) > 1
            or len(replace_ids) > 1
        ):
            raise APIError("POLICY_INVALID", "同一批次必须使用一致的账号、实例与复用策略")
        if lifecycle in {"smart", "retain"}:
            retain_minutes = {policy["retain_idle_minutes"] for policy in normalized}
            if len(retain_minutes) > 1:
                raise APIError("POLICY_INVALID", "同一批次必须使用一致的保留时长")
        providers = {job.execution_policy.provider for job in body.jobs}
        if not providers <= {'mock', 'colab'}:
            raise APIError("PROVIDER_INVALID", "不支持该 Provider")
        if 'colab' in providers:
            from .gpu.compute import GpuConfig
            if os.getenv("STUDIO_OFFLINE_TEST") == "1" or not GpuConfig.from_env().real_enabled:
                raise APIError("REAL_GPU_DISABLED", "真实 GPU 未启用，不能提交真实批次", 403)
            if len(providers) > 1:
                raise APIError("POLICY_INVALID", "同批次不能混用 Mock 与真实 Provider", 422)
        repo = Repository(st)
        raw_request=body.model_dump()
        prior=next((batch for batch in repo.list('batches',user['id']) if batch.get('request_key')==key),None)
        if prior:
            if prior.get('request_hash')!=digest(raw_request):
                raise APIError('IDEMPOTENCY_CONFLICT','相同幂等键不能用于不同批次参数',409)
            return ok(prior,request,202)
        normalized_jobs = []
        for job, policy in zip(body.jobs, normalized):
            effective = {k: v for k, v in policy.items() if k not in {"shutdown_after_job", "idle_grace_minutes"}}
            effective["lifecycle"] = lifecycle
            raw_job = job.model_dump()
            raw_job["execution_policy"] = effective
            normalized_jobs.append(raw_job)
        seq_state = load_wildcard_seq_state(user["id"]) if supports_deferred_seq else None
        seq_advances: dict[str, int] = {}
        validated = [
            admit_job(
                st,
                user,
                j,
                f"validate:{key}:{i}",
                validate_only=True,
                **({"_seq_state": seq_state, "_seq_advances": seq_advances} if supports_deferred_seq else {}),
            )
            for i, j in enumerate(normalized_jobs)
        ]
        replace_target = (
            next(iter(replace_ids))
            if next(iter(reuse_actions)) == "replace" and next(iter(replace_ids))
            else None
        )
        with st.admission_lock() as acquired:
            if not acquired:
                raise APIError("SCHEDULER_BUSY", "请沿用幂等键重试", 503, True)
            from .gpu.native import guard_generation

            for job in validated:
                if (workflow_id := job.get("workflow_version_id")) and repo.get("workflows", workflow_id, user["id"]) is None:
                    raise APIError("WORKFLOW_UNPUBLISHED", "工作流版本已删除", 409)
                guard_generation(repo, user["id"], job["execution_policy"])
            try:
                storage_mode = "batch" if lifecycle == "retain" else lifecycle
                batch_policy = {'mode': storage_mode, 'lifecycle': lifecycle}
                if "idle_seconds" in body.model_fields_set:
                    batch_policy["idle_seconds"] = body.idle_seconds
                batch, created = repo.create_batch(user['id'],validated,key,
                                                   batch_policy,request_body=raw_request)
                if created and seq_advances:
                    commit_wildcard_seq_advances(user["id"], seq_advances)
            except ValueError as exc:
                raise APIError("IDEMPOTENCY_CONFLICT", str(exc), 409) from exc
        if replace_target:
            from .gpu.instances import InstanceService

            InstanceService(repo).request_gentle_stop(user["id"], replace_target, f"replace-batch:{batch['id']}")
        return ok(batch, request, 202)


    @router.get("/batches/{batch_id}")
    def batch_status(batch_id: str, request: Request, user=Depends(current_user), st=Depends(get_store)):
        repo=Repository(st)
        batch=own(repo,'batches',batch_id,user)
        jobs=[j for j in repo.list('jobs',user['id']) if j.get('batch_id')==batch_id]
        counts={state:sum(j['state']==state for j in jobs) for state in ('completed','failed','cancelled')}
        finished=sum(counts.values())
        if jobs and finished==len(jobs):
            state='completed' if counts['completed']==len(jobs) else 'cancelled' if counts['cancelled']==len(jobs) else 'failed' if counts['failed']==len(jobs) else 'partial'
        else:
            state='running' if any(j['state']!='queued' for j in jobs) else 'queued'
        return ok({**batch,'state':state,'counts':counts,'finished_jobs':finished,
                   'jobs':[public_job(j) for j in sorted(jobs,key=lambda j:j.get('queue_order',0))]}, request)


    @router.post("/batches/{batch_id}/cancel")
    def batch_cancel(batch_id: str, request: Request, user=Depends(current_user), st=Depends(get_store)):
        repo=Repository(st)
        own(repo,'batches',batch_id,user)
        scheduler=Scheduler(st)
        for job in repo.list('jobs',user['id']):
            if job.get('batch_id')==batch_id:
                scheduler.cancel(user['id'],job['id'])
        return batch_status(batch_id,request,user,st)


    @router.get("/leases")
    def list_leases(request: Request, user=Depends(current_user), st=Depends(get_store)):
        allowed={'id','state','provider','current_job_id','batch_id','last_active_at','deadline_epoch','delete_attempts'}
        return ok([{k:v for k,v in row.items() if k in allowed}
                   for row in Repository(st).list('leases',user['id'])],request)


    return router
