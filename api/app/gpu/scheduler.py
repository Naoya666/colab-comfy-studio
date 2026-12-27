"""Persistent short-tick scheduler for independent Colab GPU Studio API."""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable

from app.common import APIError

from .compute import (
    GpuConfig,
    ProviderUnavailable,
    default_executor_factory,
    default_provider_factory,
)
from .cu_guard import CuGuardService
from .inputs import lock_staged_input_assets, staged_input_files
from .instances import job_fifo_key
from .scheduler_allocation import SchedulerAllocationMixin, SpecIneligibleError
from .scheduler_caption import SchedulerCaptionMixin
from .scheduler_cleanup import SchedulerCleanupMixin
from .scheduler_core import (
    SchedulerCoreMixin,
    borrowed_native,
    borrowed_native_caption,
    is_caption,
    is_reverse,
    is_training_job,
)
from .scheduler_execution import (
    _STAGE_TEXT,
    _START_BUDGET_SECONDS,
    _START_RETRY_DELAYS,
    MAX_OUTPUT_BYTES,
    SchedulerExecutionMixin,
)
from .scheduler_instances import SchedulerError, SchedulerInstancesMixin
from .scheduler_reverse import SchedulerReverseMixin
from .scheduler_train import SchedulerTrainMixin
from .scheduler_watchdog import ACTIVE_STATES, TERMINAL_STATES, SchedulerWatchdogMixin

_MAX_STALLED_JOB_DEFERRALS = 8


_PREP_TEXT = {
    "GPU job validating": "正在校验缓存准备任务",
    "GPU job validated": "缓存准备任务已校验",
    "GPU capacity available": "CPU 运行时可用",
    "GPU runtime allocated": "CPU 运行时已分配",
    "GPU runtime is ready": "CPU 运行时已就绪",
    "GPU execution started": "开始构建缓存",
    "GPU execution completed": "缓存构建完成",
    "GPU outputs persisted": "缓存已保存到 Drive",
    "GPU cleanup completed": "CPU 运行时已关闭（缓存保留在 Drive）",
    "GPU cleanup is pending": "正在关闭 CPU 运行时",
}


class Scheduler(
    SchedulerCoreMixin,
    SchedulerInstancesMixin,
    SchedulerWatchdogMixin,
    SchedulerReverseMixin,
    SchedulerCaptionMixin,
    SchedulerTrainMixin,
    SchedulerAllocationMixin,
    SchedulerExecutionMixin,
    SchedulerCleanupMixin,
):
    """Advance one persisted phase per tick; never hold the lock over adapter I/O."""

    def __init__(
        self,
        store,
        provider_factory: Callable | None = None,
        executor_factory: Callable | None = None,
        storage_factory: Callable | None = None,
        config: GpuConfig | None = None,
        clock: Callable[[], float] | None = None,
        instance_service: Any | None = None,
        instance_service_factory: Callable | None = None,
    ):
        # Accept either the base Store or the GPU Repository wrapped around it.
        from .instances import InstanceService
        from .repository import Repository

        self.store = store if isinstance(store, Repository) else Repository(store)
        self.db_store = self.store.store
        self.config = config or GpuConfig.from_env()
        self.clock = clock or time.time
        self._started_at = float(self.clock())
        if instance_service is not None:
            self.instance_service = instance_service
        elif instance_service_factory is not None:
            self.instance_service = self._factory(instance_service_factory, {})
        else:
            self.instance_service = InstanceService(self.store, self.clock, self.config)
        self.instances = self.instance_service
        self.provider_factory = provider_factory or (
            lambda job: default_provider_factory(
                job, self.config, store=self.store, owner_id=job.get("owner_id")
            )
        )
        self.executor_factory = executor_factory or (
            lambda job: default_executor_factory(
                job, self.config, store=self.store, owner_id=job.get("owner_id")
            )
        )
        self.storage_factory = storage_factory

    def _executor(self, job: dict):
        return self._factory(self.executor_factory, job)

    def _set_state(self, job: dict, state: str, message: str, *, retry_execution_error=None, **patch) -> dict:
        if state in TERMINAL_STATES:
            # Worker and watchdog can both finish the same cleanup; only the first one records it.
            current = self.store.get("jobs", job["id"], job.get("owner_id")) or job
            if current.get("state") == state:
                return current
        if job.get("prep"):
            message = _PREP_TEXT.get(message, message.replace("GPU", "CPU"))
        if state in TERMINAL_STATES:
            self._reverse_delete_input(job)
        if state in {"failed", "cancelled"} and is_training_job(job):
            err_code = str(patch.get("error_code") or job.get("error_code") or state)
            err_msg = str(patch.get("error_message") or job.get("error_message") or message or "")
            self._sync_training_terminal_failure(job, state, err_code, err_msg)
        return self.store.transition_job(
            job["id"], job.get("owner_id"), state, message, patch, self.clock(),
            expected_state=job.get("state"), expected_execution_id=job.get("execution_id"),
            retry_execution_error=retry_execution_error,
        )

    def _effective_runtime(self, job: dict) -> int:
        requested = job.get("max_runtime_minutes")
        if requested is None:
            requested = (job.get("execution_policy") or {}).get("max_runtime_minutes")
        requested = self.config.max_runtime_minutes if requested is None else requested
        if type(requested) is not int or requested <= 0:
            raise SchedulerError("max runtime must be positive")
        return requested

    def _validate(self, job: dict) -> dict:
        if not self.config.enabled:
            if is_reverse(job) or is_caption(job):
                return self._begin_failure(job, "gpu_disabled", "算力调度已关闭")
            return self._set_state(
                job,
                "failed",
                "GPU scheduler is disabled",
                error_code="gpu_disabled",
                error_message="GPU is disabled",
            )
        try:
            runtime = self._effective_runtime(job)
            if self._provider_name(job) == "colab" and any(staged_input_files(job.get("snapshot"))):
                with lock_staged_input_assets(self.db_store, job["owner_id"], [job["snapshot"]]):
                    pass
            self._check_cu(job)
            provider = self._provider(job)
            from .allocation_retry import allocation_retry_settings, is_retry_eligible_job

            retry_enabled = bool(
                job.get("owner_id")
                and is_retry_eligible_job(job)
                and allocation_retry_settings(self.db_store, job["owner_id"]).get("enabled")
            )
            if (
                self._provider_name(job) != "mock"
                and job.get("requested_spec")
                and not (is_reverse(job) and job["reverse_request"]["target_mode"] == "reuse_instance")
                and not (is_caption(job) and (job.get("caption_request") or {}).get("target_mode") == "reuse_instance")
                and not job.get("creation_fingerprint")
                and job.get("runtime_origin") != "external_adopted"
                and not (job.get("auto_select_account") is True and not job.get("account_id"))
                and not retry_enabled
            ):
                try:
                    self._select_spec(job, provider)
                except ProviderUnavailable as exc:
                    return self._begin_failure(job, "gpu_provider_unavailable", self._safe_error(exc))
                except Exception as exc:
                    return self._begin_failure(job, "gpu_spec_invalid", self._safe_error(exc))
        except APIError as exc:
            return self._begin_failure(job, exc.code, exc.message)
        except Exception as exc:
            if is_reverse(job) or is_caption(job):
                return self._begin_failure(job, "gpu_provider_unavailable", self._safe_error(exc))
            return self._set_state(
                job,
                "failed",
                "GPU provider unavailable",
                error_code="gpu_provider_unavailable",
                error_message=self._safe_error(exc),
            )
        return self._set_state(job, "waiting_for_capacity", "GPU job validated",
                               max_runtime_minutes=runtime, validated_epoch=self.clock())

    def _check_cu(self, job):
        if self._provider_name(job) != "colab":
            return
        policy = job.get("execution_policy") or {}
        CuGuardService(self.store, self.clock).check(
            job["owner_id"], self._provider_name(job),
            job.get("account_id") or policy.get("account_id"), job.get("instance_id") or policy.get("instance_id"),
        )

    def _has_capacity_blocker(self, job: dict) -> bool:
        from .account_health import auth_lost_quarantine

        account = job.get("account_id") or (job.get("execution_policy") or {}).get("account_id")
        return any(
            self._lease_blocks(lease) and lease.get("owner_job_id") != job["id"]
            and not (auth_lost_quarantine(lease) and lease.get("account_id") != account)
            for lease in self._leases_for(active_only=True)
        )

    def _advance(self, job: dict) -> dict:
        state = job.get("state")
        if state in TERMINAL_STATES:
            return job
        if is_reverse(job) and self._provider_name(job) == "hf_space":
            from ..reverse_hf_runner import cancel_hf_space_job

            if job.get("cancel_requested"):
                cancel_hf_space_job(job["id"])
                self._reverse_delete_input(job)
                return self._set_state(
                    job,
                    "cancelled",
                    "云端反推已取消",
                    requested_outcome="cancelled",
                    stage_progress=None,
                    stage_detail=None,
                )
            if self._expired(job):
                cancel_hf_space_job(job["id"])
                self._reverse_delete_input(job)
                return self._set_state(
                    job,
                    "failed",
                    "云端反推超时或中断",
                    error_code="HF_SPACE_TIMEOUT",
                    error_message="云端反推超时或服务重启中断，请重试或改用 Colab",
                    stage_progress=None,
                    stage_detail=None,
                )
            return job
        if is_reverse(job) and self._provider_name(job) == "llm_api":
            from ..reverse_llm_runner import cancel_llm_reverse_job

            if job.get("cancel_requested"):
                cancel_llm_reverse_job(job["id"])
                self._reverse_delete_input(job)
                return self._set_state(
                    job,
                    "cancelled",
                    "LLM 视觉反推已取消",
                    requested_outcome="cancelled",
                    stage_progress=None,
                    stage_detail=None,
                )
            if self._expired(job):
                cancel_llm_reverse_job(job["id"])
                self._reverse_delete_input(job)
                return self._set_state(
                    job,
                    "failed",
                    "LLM 视觉反推超时",
                    error_code="LLM_API_TIMEOUT",
                    error_message="LLM 视觉反推超时，请重试",
                    stage_progress=None,
                    stage_detail=None,
                )
            return job
        if is_caption(job) and self._provider_name(job) in {"hf_space", "llm_api"}:
            from .caption_service import cancel_free_caption_job, is_free_caption_job_active

            if job.get("cancel_requested"):
                cancel_free_caption_job(job["id"])
                if not is_free_caption_job_active(job["id"]):
                    return self._set_state(
                        job,
                        "cancelled",
                        "免 GPU 批量打标已取消",
                        requested_outcome="cancelled",
                        stage_progress=None,
                        stage_detail=None,
                    )
            return job
        if self._provider_name(job) == "colab" and state in {"preparing", "loading", "running", "uploading"}:
            from .credential_lifecycle import handle_lease_auth_failure

            lease = self._lease(job)
            if lease and handle_lease_auth_failure(self.store, lease, self.clock(), claim_token=job.get("claim_token")) == "quarantined":
                return self._get("jobs", job["id"], job["owner_id"]) or job
        if (is_reverse(job) and state in {"queued", "validating", "waiting_for_capacity"}
                and self.clock() >= float(job.get("reverse_queue_deadline") or float("inf"))):
            self._reverse_delete_input(job)
            return self._begin_failure(job, "reverse_stage_queue_timeout", "反推排队超过 24 小时")
        if job.get("cancel_requested") and state not in {"cleaning_up", "cleanup_pending"}:
            if self._lease(job) or job.get("instance_id"):
                job = self._set_state(
                    job,
                    "cleaning_up",
                    "GPU cancellation requested",
                    requested_outcome="cancelled",
                    cleanup_final_state="cancelled",
                )
            else:
                return self._set_state(job, "cancelled", "GPU job cancelled", requested_outcome="cancelled")
        if job.get("state") == "cleanup_pending":
            return self._cleanup(job)
        if job.get("state") == "running" and job.get("native_proxy_wait_started") is not None:
            from .native_connection import SSH, resolve_lease_connection_mode, startup_deadline
            from .native_ssh import TIMEOUT

            if resolve_lease_connection_mode(job) == SSH:
                lease = self._lease(job)
                if lease and self.clock() >= startup_deadline(job, lease):
                    return self._fail_native_ssh(job, lease, TIMEOUT.error_code, TIMEOUT.error_message)
        if self._expired(job) and job.get("state") not in {
            "queued",
            "validating",
            "waiting_for_capacity",
            "cleaning_up",
            "cleanup_pending",
        }:
            if (job.get("snapshot") or {}).get("native_comfy") and job.get("stage") == "native_tunnel":
                from .native_connection import SSH, resolve_lease_connection_mode
                from .native_ssh import TIMEOUT

                if resolve_lease_connection_mode(job) == SSH:
                    return self._fail_native_ssh(job, self._lease(job), TIMEOUT.error_code, TIMEOUT.error_message)
                return self._begin_failure(job, "native_proxy_unready", "原生代理健康检查超时：请检查 named tunnel、Access Service Auth 策略、service token 以及内部服务路由")
            return self._begin_failure(job, "gpu_timeout", "GPU job exceeded its runtime limit")
        state = job.get("state")
        if state == "queued":
            return self._set_state(job, "validating", "GPU job validating")
        if state == "validating":
            return self._validate(job)
        if state == "waiting_for_capacity":
            if job.get("recovery_hold") is True or float(job.get("retry_not_before_epoch") or 0) > self.clock():
                return job
            if borrowed_native(job) or borrowed_native_caption(job):
                lease = self._lease(job) or {}
                if lease.get("state") == "deleted" or lease.get("reverse_borrow_job_id") != job["id"]:
                    return self._begin_failure(job, "reverse_lease_missing", "原生借用已经失效")
                return self._set_state(
                    job, "loading", "使用已确认的原生实例",
                    task_deadline_epoch=self.clock() + self._effective_runtime(job) * 60,
                )
            try:
                self._check_cu(job)
            except APIError as exc:
                return self._begin_failure(job, exc.code, exc.message)
            if self._is_v020_job(job):
                if isinstance(job.get("allocation_retry"), dict) and job["allocation_retry"].get("active"):
                    from . import allocation_retry

                    job, retry_abort_code, retry_abort_msg = allocation_retry.revalidate_before_allocation(
                        self.store, job, now=self.clock()
                    )
                    if retry_abort_code is not None:
                        return self._begin_failure(
                            job,
                            retry_abort_code,
                            retry_abort_msg or "没有可用候选账号，已停止自动排队抢卡",
                        )
                    if float(job.get("retry_not_before_epoch") or 0) > self.clock():
                        return job
                allocated = self._allocate_instance(job)
                if allocated.get("state") in TERMINAL_STATES | {"cleaning_up", "cleanup_pending"}:
                    return allocated
                job = allocated
                if not job.get("lease_id") and job.get("instance_id"):
                    inst = self._service_instance_for_job(job)
                    if inst and inst.get("lease_id"):
                        job = self._reuse_instance_lease(job, inst)
                if not job.get("instance_id"):
                    return job
                if job.get("selection_reason") in {"reuse_idle", "requested_instance", "requested_ephemeral_standby"}:
                    if not self._lease(job):
                        return self._begin_failure(job, "creation_lease_unavailable", "实例租约已不可复用，请重试")
            elif job.get('compatibility_signature'):
                with self.db_store.dispatch_lock() as acquired:
                    if not acquired:
                        return job
                    for idle in self._leases_for(job['owner_id']):
                        if self.store.attach_idle_lease(job['owner_id'],job['id'],idle['id'],self.clock()):
                            job=self._get('jobs',job['id'],job['owner_id'])
                            break
            if not self._is_v020_job(job) and self._has_capacity_blocker(job):
                return job
            use_gen_timeouts = bool(
                job.get("generation_timeouts")
                or job.get("selection_reason") == "requested_ephemeral_standby"
            )
            task_deadline = ({"task_deadline_epoch": self.clock() + self._effective_runtime(job) * 60}
                             if use_gen_timeouts or job.get("creation_fingerprint") else {})
            if job.get("hard_deadline_at") is not None:
                hard_cap = float(job["hard_deadline_at"])
                if "task_deadline_epoch" in task_deadline:
                    task_deadline["task_deadline_epoch"] = min(float(task_deadline["task_deadline_epoch"]), hard_cap)
                task_deadline["deadline_epoch"] = hard_cap
            if use_gen_timeouts:
                lease = self._lease(job)
                if lease and lease.get("generation_timeouts") and lease.get("hard_deadline_at") is None:
                    deadline = task_deadline["task_deadline_epoch"]
                    self._update("leases", lease["id"], {"deadline_epoch": deadline}, job["owner_id"])
                    task_deadline["deadline_epoch"] = deadline
            return self._set_state(job, "allocating", "GPU capacity available", awaiting_prep=False, **task_deadline)
        if state == "allocating":
            return self._allocation(job)
        if state == "preparing":
            return self._prepare(job)
        if state == "loading":
            return self._load(job)
        if state == "running":
            return self._run(job)
        if state == "uploading":
            return self._upload(job)
        if state == "cleaning_up":
            return self._cleanup(job)
        return self._begin_failure(job, "gpu_invalid_state", f"unknown GPU state: {state}")

    def _rr_state(self) -> dict[str, Any]:
        rr = getattr(self.db_store, "_scheduler_rr", None)
        if rr is None:
            rr = {"seq": 0, "fresh_seq": 0, "capacity_epoch": 0, "stalled": {}}
            self.db_store._scheduler_rr = rr
        else:
            rr.setdefault("fresh_seq", 0)
            rr.setdefault("capacity_epoch", 0)
        return rr

    def _claim_next_job(self) -> tuple[dict | None, str | None]:
        now = self.clock()
        rr = self._rr_state()
        stalled: dict[str, tuple[int, int, int] | tuple[int, int] | int] = rr["stalled"]
        jobs = self._list_by_states("jobs", ACTIVE_STATES, order_asc=True)
        active_ids = {job["id"] for job in jobs}
        for stale_id in [jid for jid in stalled if jid not in active_ids]:
            stalled.pop(stale_id, None)
        if not jobs:
            return None, None

        cap_epoch = int(rr.get("capacity_epoch", 0))

        def _is_prep_parked(job: dict) -> bool:
            if not job.get("awaiting_prep"):
                return False
            prep_id = job.get("prep_job_id")
            if prep_id:
                return prep_id in active_ids
            return True

        def _stalled_meta(job: dict) -> tuple[int, int] | None:
            entry = stalled.get(job["id"])
            if entry is None:
                return None
            if isinstance(entry, tuple):
                if len(entry) >= 3:
                    last_seq, last_fresh, entry_cap = int(entry[0]), int(entry[1]), int(entry[2])
                else:
                    last_seq, last_fresh, entry_cap = int(entry[0]), int(entry[1]), cap_epoch
            else:
                last_seq, last_fresh, entry_cap = int(entry), 0, cap_epoch
            if job.get("state") == "waiting_for_capacity" and entry_cap < cap_epoch:
                return None
            return last_seq, last_fresh

        def priority(job):
            state = job.get("state")
            fifo = job_fifo_key(job)
            if state in {"cleanup_pending", "cleaning_up"}:
                return 0, 0, fifo
            if _is_prep_parked(job):
                # A job parked on an active cache prep stays last so it can never starve its prep job.
                entry = stalled.get(job["id"])
                seq = int(entry[0]) if isinstance(entry, tuple) else int(entry or 0)
                return 3, seq, fifo
            meta = _stalled_meta(job)
            if job.get("cancel_requested"):
                return 1, meta[0] if meta is not None else 0, fifo
            if meta is not None:
                last_seq, last_fresh = meta
                if rr["fresh_seq"] - last_fresh >= _MAX_STALLED_JOB_DEFERRALS:
                    # A stream of new/advancing jobs must not indefinitely delay a due poll or retry.
                    return 1, last_seq, fifo
                return 2, last_seq, fifo
            return 2, 0, fifo

        jobs.sort(key=priority)
        for job in jobs:
            state = job.get("state")
            if state not in ACTIVE_STATES:
                continue
            # Backoff must leave the worker available for other jobs and never delay cancellation.
            if (
                state in {"loading", "running"}
                and float(job.get("start_retry_at" if state == "loading" else "poll_retry_at") or 0) > now
                and not job.get("cancel_requested")
                and not self._expired(job)
            ):
                continue
            if (
                state == "waiting_for_capacity"
                and (job.get("recovery_hold") is True or float(job.get("retry_not_before_epoch") or 0) > now)
                and not job.get("cancel_requested")
            ):
                continue
            until = float(job.get("claim_until") or 0)
            if job.get("claim_token") and until > now:
                continue
            token = uuid.uuid4().hex
            claimed = self._update(
                "jobs",
                job["id"],
                {"claim_token": token, "claim_until": now + self.config.claim_ttl_seconds},
                job.get("owner_id"),
            )
            was_stalled = _stalled_meta(job) is not None
            rr["seq"] += 1
            if (
                not was_stalled
                and state not in {"cleanup_pending", "cleaning_up"}
                and not _is_prep_parked(job)
            ):
                rr["fresh_seq"] += 1
            return claimed, token
        return None, None

    def _next_job(self) -> dict | None:
        return next(
            (x for x in self._list_by_states("jobs", ACTIVE_STATES, order_asc=True) if not x.get("claim_token")),
            None,
        )

    def tick(self) -> dict:
        if not self.config.enabled:
            return {"acquired": True, "advanced": False, "reason": "disabled"}
        with self.db_store.dispatch_lock() as acquired:
            if not acquired:
                return {"acquired": False, "advanced": False, "reason": "busy"}
            job, claim = self._claim_next_job()
        if job is None:
            return {"acquired": True, "advanced": False}
        before = job.get("state")
        after = job
        self._last_fifo_blocked = False
        self._last_fifo_blocker_id = None
        try:
            after = self._advance(job)
        finally:
            self._release_claim(job["id"], claim, job.get("owner_id"))
        advanced = before != after.get("state")
        rr = self._rr_state()
        if after.get("state") in TERMINAL_STATES:
            rr["stalled"].pop(job["id"], None)
            # Releasing a runtime/instance or finishing prep wakes waiting_for_capacity jobs in FIFO order.
            rr["capacity_epoch"] = int(rr.get("capacity_epoch", 0)) + 1
        elif advanced:
            rr["stalled"].pop(job["id"], None)
        else:
            if self._last_fifo_blocked and self._last_fifo_blocker_id:
                rr["stalled"].pop(self._last_fifo_blocker_id, None)
            rr["stalled"][job["id"]] = (rr["seq"], rr["fresh_seq"], int(rr.get("capacity_epoch", 0)))
        return {
            "acquired": True,
            "advanced": advanced,
            "job_id": job["id"],
            "state": after.get("state"),
        }

    def cancel(self, owner_id: str, job_id: str) -> dict:
        job = self._get("jobs", job_id, owner_id)
        if not job:
            raise KeyError(job_id)
        if job.get("state") in TERMINAL_STATES:
            return job
        if job.get("recovery_plan_id"):
            from . import recovery

            recovery.cancel_plans_for_job(self.store, owner_id, job_id, self.clock())
        was_retry_active = bool((job.get("allocation_retry") or {}).get("active"))
        if job.get("allocation_retry"):
            from . import allocation_retry

            job = allocation_retry.mark_cancelled(self.store, job, now=self.clock())
        if is_reverse(job) and self._provider_name(job) == "hf_space":
            from ..reverse_hf_runner import cancel_hf_space_job

            cancel_hf_space_job(job_id)
            return self._set_state(
                job,
                "cancelled",
                "云端反推已取消",
                cancel_requested=True,
                requested_outcome="cancelled",
                stage_progress=None,
                stage_detail=None,
            )
        if is_reverse(job) and self._provider_name(job) == "llm_api":
            from ..reverse_llm_runner import cancel_llm_reverse_job

            cancel_llm_reverse_job(job_id)
            self._reverse_delete_input(job)
            return self._set_state(
                job,
                "cancelled",
                "LLM 视觉反推已取消",
                cancel_requested=True,
                requested_outcome="cancelled",
                stage_progress=None,
                stage_detail=None,
            )
        if is_caption(job) and self._provider_name(job) in {"hf_space", "llm_api"}:
            from .caption_service import cancel_free_caption_job

            cancel_free_caption_job(job_id)
            return self._set_state(
                job,
                "cancelled",
                "免 GPU 批量打标已取消",
                cancel_requested=True,
                requested_outcome="cancelled",
                stage_progress=None,
                stage_detail=None,
            )
        if (
            job.get("state") == "queued"
            or (
                job.get("state") == "waiting_for_capacity"
                and (job.get("recovery_hold") is True or float(job.get("retry_not_before_epoch") or 0) > 0)
                and not job.get("instance_id")
            )
        ) and not self._lease(job):
            return self._set_state(
                job,
                "cancelled",
                "GPU job cancelled",
                cancel_requested=True,
                requested_outcome="cancelled",
                recovery_hold=False,
                retry_not_before_epoch=0,
            )
        cancel_patch: dict[str, Any] = {"cancel_requested": True, "requested_outcome": "cancelled"}
        if (
            was_retry_active
            and job.get("state") in {"cleaning_up", "cleanup_pending"}
            and job.get("cleanup_final_state") == "failed"
        ):
            cancel_patch["cleanup_final_state"] = "cancelled"
        cancelled = self._update("jobs", job_id, cancel_patch, owner_id)
        if (cancelled.get("snapshot") or {}).get("native_comfy"):
            from .native import close_ssh_session

            lease = self._lease(cancelled)
            if lease and not lease.get("native_ready"):
                close_ssh_session(lease)
        return cancelled

    def stop(self, owner_id: str) -> dict:
        count = 0
        for job in self._list_by_states("jobs", TERMINAL_STATES, owner_id, exclude=True):
            if job.get("state") not in TERMINAL_STATES:
                self.cancel(owner_id, job["id"])
                count += 1
        return {"owner_id": owner_id, "cancelled": count}


__all__ = [
    "MAX_OUTPUT_BYTES",
    "Scheduler",
    "SchedulerError",
    "SpecIneligibleError",
    "TERMINAL_STATES",
    "ACTIVE_STATES",
    "_STAGE_TEXT",
    "_START_BUDGET_SECONDS",
    "_START_RETRY_DELAYS",
]
