"""Persistent short-tick scheduler for independent Colab GPU Studio API."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Callable

from app.common import APIError

from .colab import (
    RUNTIME_MISSING,
    runtime_status,
)
from .compute import (
    GpuConfig,
    ProviderUnavailable,
    default_executor_factory,
    default_provider_factory,
)
from .cu_guard import CuGuardService
from .inputs import lock_staged_input_assets, staged_input_files
from .instances import job_fifo_key
from .newgpu.executor_plugins import TrustedExecutorAdapter
from .scheduler_allocation import SchedulerAllocationMixin, SpecIneligibleError
from .scheduler_caption import (
    SchedulerCaptionMixin,
    borrowed_native_caption,
    is_caption,
)
from .scheduler_core import SchedulerCoreMixin
from .scheduler_execution import (
    _STAGE_TEXT,
    _START_BUDGET_SECONDS,
    _START_RETRY_DELAYS,
    MAX_OUTPUT_BYTES,
    SchedulerExecutionMixin,
)
from .scheduler_instances import SchedulerError, SchedulerInstancesMixin
from .scheduler_reverse import SchedulerReverseMixin, borrowed_native, is_reverse
from .scheduler_train import SchedulerTrainMixin, is_training_job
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

    def _trusted_plugin_cleanup(self, job: dict, lease: dict | None) -> dict:
        """Run trusted-plugin lifecycle hooks without taking ownership from the provider.

        The provider remains authoritative for runtime deletion.  Plugin hook
        failures are therefore recorded as bounded internal status and never
        change the cleanup path or expose plugin exception text to the caller.
        """
        if not lease or not lease.get("handle") or not job.get("execution_id"):
            return job
        try:
            executor = self._executor(job)
        except Exception as exc:  # noqa: BLE001 - plugin discovery must not block provider cleanup
            logging.getLogger(__name__).warning(
                "trusted plugin executor unavailable during cleanup: %s", type(exc).__name__
            )
            return job
        if not isinstance(executor, TrustedExecutorAdapter):
            return job

        handle = self._lease_handle(lease)
        cancel_requested = bool(job.get("cancel_requested")) or job.get("requested_outcome") == "cancelled"
        if cancel_requested and job.get("trusted_plugin_cancel_succeeded") is not True:
            try:
                executor.cancel(handle, job)
                patch = {"trusted_plugin_cancel_succeeded": True, "trusted_plugin_cancel_error": None}
            except Exception as exc:  # noqa: BLE001 - provider cleanup remains authoritative
                logging.getLogger(__name__).warning("trusted plugin cancel failed: %s", type(exc).__name__)
                patch = {"trusted_plugin_cancel_error": "trusted_plugin_cancel_failed"}
            job = self._update("jobs", job["id"], patch, job.get("owner_id"))

        if job.get("trusted_plugin_cleanup_succeeded") is True:
            return job
        try:
            executor.cleanup(handle, job)
            patch = {"trusted_plugin_cleanup_succeeded": True, "trusted_plugin_cleanup_error": None}
        except Exception as exc:  # noqa: BLE001 - provider cleanup remains authoritative
            logging.getLogger(__name__).warning("trusted plugin cleanup failed: %s", type(exc).__name__)
            patch = {"trusted_plugin_cleanup_error": "trusted_plugin_cleanup_failed"}
        return self._update("jobs", job["id"], patch, job.get("owner_id"))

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

    def _begin_failure(
        self,
        job: dict,
        code: str,
        message: str,
        *,
        error_details: dict | None = None,
    ) -> dict:
        current = self.store.get("jobs", job["id"], job.get("owner_id"))
        if current and current.get("state") in TERMINAL_STATES | {"cleaning_up", "cleanup_pending"}:
            return current
        lease = self._lease(job)
        if lease and code == "colab_auth_revoked":
            from .credential_lifecycle import handle_lease_auth_failure

            if handle_lease_auth_failure(self.store, lease, self.clock(), claim_token=job.get("claim_token")) == "quarantined":
                return self._get("jobs", job["id"], job["owner_id"]) or job
        # External VMs are already allocated even though create_attempts is zero.
        if lease and lease.get("state") != "deleted" and lease.get("runtime_origin") == "external_adopted" and not (
            lease.get("handle") and lease.get("tunnel_endpoint")
        ):
            if self._instance_call("quarantine_incomplete_adoption", lease):
                return self._set_state(job, "failed", message, error_code=code, error_message=message,
                                       runtime_deleted=False, remote_delete_unconfirmed=True)
            return self._get("jobs", job["id"], job.get("owner_id")) or job
        if lease and not lease.get("handle") and not int(lease.get("create_attempts") or 0):
            self._update(
                "leases", lease["id"], {"state": "deleted", "last_seen": self.clock()}, job.get("owner_id")
            )
        extra = {"error_details": error_details} if error_details is not None else {}
        retry_cancelled = (
            bool((current or job).get("cancel_requested"))
            and ((current or job).get("allocation_retry") or {}).get("phase") == "cancelled"
        )
        outcome = "cancelled" if retry_cancelled else "failed"
        if lease or job.get("instance_id"):
            return self._set_state(
                job,
                "cleaning_up",
                message,
                requested_outcome=outcome,
                error_code=code,
                error_message=message,
                cleanup_final_state=outcome,
                **extra,
            )
        current_job = current or job
        ar = current_job.get("allocation_retry") if isinstance(current_job.get("allocation_retry"), dict) else None
        already_aborted = bool(ar and ar.get("phase") in {"aborted", "exhausted", "cancelled"})
        if (
            outcome == "failed"
            and not current_job.get("recovery_plan_id")
            and current_job.get("state") == "waiting_for_capacity"
            and not already_aborted
        ):
            from . import allocation_retry

            deferred_alloc = allocation_retry.maybe_defer_allocation_retry(
                self.store,
                current_job,
                None,
                self.clock(),
                error_code=code,
                error_message=message,
                error_details=error_details,
            )
            if deferred_alloc is not None:
                return deferred_alloc
        return self._set_state(
            job,
            outcome,
            "GPU job cancelled" if retry_cancelled else message,
            requested_outcome=outcome,
            error_code=None if retry_cancelled else code,
            error_message=None if retry_cancelled else message,
            **extra,
        )

    def _record_usage(self, job: dict, lease: dict, stopped_at: float) -> None:
        if self._provider_name(job) == "mock":
            started = float(job.get("started_epoch") or lease.get("created_epoch") or stopped_at)
            self.store.record_usage_once(job["owner_id"], {
                "job_id": job["id"], "execution_id": job.get("execution_id"), "provider": "mock",
                "mock": True, "simulated": True, "units": 0.0, "units_estimate": 0.0, "units_actual": 0.0,
                "elapsed_minutes": max(0, stopped_at - started) / 60, "created_epoch": stopped_at,
                "started_at": started, "stopped_at": stopped_at, "source": "simulated",
            })
        else:
            self._close_cu_session(job["owner_id"], job.get("instance_id") or lease.get("instance_id"), stopped_at, "confirmed_delete")
        self._update("jobs", job["id"], {
            "stopped_at": stopped_at, "runtime_deleted": True,
            **({"actual_units": 0.0} if self._provider_name(job) == "mock" else {}),
        }, job["owner_id"])

    def _finish_cleanup(self, job: dict, state: str, message: str, **patch) -> dict:
        if state in {"completed", "cancelled"} and (
            job.get("error_code") in {"gpu_cleanup_pending", "gpu_instance_completion_pending"}
            or (state == "cancelled" and (job.get("allocation_retry") or {}).get("phase") == "cancelled")
        ):
            patch.update(error_code=None, error_message=None)
        final_job = self._set_state(job, state, message, cleanup_next_epoch=0, **patch)
        self._notify_terminal_job(final_job, state)
        return final_job

    def _notify_terminal_job(self, job: dict, state: str) -> None:
        owner_id = job.get("owner_id")
        if not owner_id or state not in {"completed", "failed"}:
            return
        from app import telegram_notify

        from .allocation_retry import ACCOUNT_FATAL_CODES, ACCOUNT_FATAL_OUTCOMES, CREDENTIAL_FATAL_CODES

        now = self.clock()
        snapshot = job.get("snapshot") if isinstance(job.get("snapshot"), dict) else {}
        if state == "failed":
            err_code = str(job.get("error_code") or "").strip()
            details = job.get("error_details") if isinstance(job.get("error_details"), dict) else {}
            outcome = str(details.get("outcome") or "").strip().upper()
            if (
                err_code in ACCOUNT_FATAL_CODES
                or (outcome and (outcome in ACCOUNT_FATAL_OUTCOMES or any(k in outcome for k in ("DENYLIST", "BANNED", "RESTRICTED", "QUOTA_EXCEEDED", "TOO_MANY"))))
            ) and err_code not in CREDENTIAL_FATAL_CODES | {
                "CU_BALANCE_FLOOR_REACHED",
                "NATIVE_SSH_CU_REQUIRED",
                "NATIVE_SSH_CLI_REQUIRED",
            }:
                telegram_notify.notify_account_fatal(
                    self.store,
                    owner_id,
                    account_id=job.get("account_id"),
                    account_label=job.get("account_alias_snapshot") or job.get("account_id"),
                    error_code=err_code or outcome,
                    message=job.get("error_message"),
                    context=f"任务 {str(job.get('id') or '')[:12]} 执行失败",
                    now=now,
                )
            if snapshot.get("native_comfy"):
                telegram_notify.notify_native_lifecycle(
                    self.store,
                    owner_id,
                    ready=False,
                    job=job,
                    now=now,
                )
                return
        telegram_notify.notify_single_job_result(
            self.store,
            owner_id,
            job=job,
            state=state,
            now=now,
        )

    def _cleanup(self, job: dict) -> dict:
        lease = self._lease(job)
        from .credential_lifecycle import handle_lease_auth_failure

        if lease and lease.get("state") != "deleted" and lease.get("runtime_origin") == "external_adopted" and not (
            lease.get("handle") and lease.get("tunnel_endpoint")
        ):
            if self._instance_call("quarantine_incomplete_adoption", lease):
                return self._set_state(job, "failed", "接管实例归属信息不完整，释放待确认",
                                       error_code="external_adopted_lease_missing", runtime_deleted=False,
                                       remote_delete_unconfirmed=True)
            return job
        if lease and handle_lease_auth_failure(self.store, lease, self.clock(), claim_token=job.get("claim_token"), cleanup=True):
            return self._get("jobs", job["id"], job["owner_id"]) or job
        if is_reverse(job):
            if float(job.get("cleanup_next_epoch") or 0) > self.clock() and borrowed_native(job):
                return job
            job, handled = self._reverse_cleanup(job, lease)
            if handled:
                return job
            lease = self._lease(job)
        if is_caption(job):
            if float(job.get("cleanup_next_epoch") or 0) > self.clock() and borrowed_native_caption(job):
                return job
            job, handled = self._caption_cleanup(job, lease)
            if handled:
                return job
            lease = self._lease(job)
        observation = None
        if lease:
            if not lease.get("force_stop"):
                observation = self._inspect_runtime(lease, job.get("claim_token"))
            if observation in {"stale", "missing_pending"}:
                return self._get("jobs", job["id"], job["owner_id"]) or job
            if observation == "missing" or lease.get("remote_delete_source") == RUNTIME_MISSING:
                current = self._get("jobs", job["id"], job["owner_id"]) or job
                if current.get("state") == "waiting_for_capacity":
                    return current
                final_state = current.get("cleanup_final_state") or "failed"
                fresh_lease = self._get("leases", lease["id"], job["owner_id"]) or lease
                self._record_usage(current, fresh_lease, self.clock())
                if final_state == "failed" and not current.get("recovery_plan_id"):
                    from . import allocation_retry

                    deferred_alloc = allocation_retry.maybe_defer_allocation_retry(
                        self.store, current, fresh_lease, self.clock()
                    )
                    if deferred_alloc is not None:
                        return deferred_alloc
                return self._finish_cleanup(current, final_state, "GPU cleanup completed")
        if not (lease or {}).get("force_stop"):
            job = self._trusted_plugin_cleanup(job, lease)
        instance = self._service_instance_for_job(job)
        from .instances import lease_allocation_unconfirmed

        can_retain_lease = not (lease and lease_allocation_unconfirmed(
            lease.get("state"), lease, job, instance_state=(instance or {}).get("state"),
        ))
        final_state = job.get("cleanup_final_state") or job.get("requested_outcome") or "failed"
        if isinstance(instance, dict) and instance.get("current_job_id") not in {None, job["id"]}:
            # Successor job has already taken over this warm instance & shared lease
            # (e.g., headless lora_train hot-reusing an idle fizgig_native VM).
            # Settle the superseded job without mutating the instance or deleting the shared lease.
            if job.get("execution_id"):
                self._update(
                    "executions",
                    job["execution_id"],
                    {"state": final_state, "finished_at": self.clock()},
                    job.get("owner_id"),
                )
            return self._finish_cleanup(
                job,
                final_state,
                "GPU cleanup completed; instance handed off to successor job",
                runtime_deleted=False,
            )
        owns_instance = bool(
            instance is None
            or instance.get("current_job_id") in {None, job["id"]}
            or job.get("lease_id") is not None
        )
        if self._is_v020_job(job) and job.get("instance_id") and owns_instance:
            try:
                job, instance = self._complete_instance(job, final_state == "completed")
            except SchedulerError as exc:
                return self._set_state(
                    job,
                    "cleanup_pending",
                    "GPU instance completion is pending",
                    error_code=job.get("error_code") or "gpu_instance_completion_pending",
                    error_message=job.get("error_message") or str(exc),
                )
            if can_retain_lease and isinstance(instance, dict) and instance.get("state") == "retained_idle":
                with self.db_store.admission_lock() as acquired:
                    if not acquired:
                        return job
                    instance = self._service_instance_for_job(job)
                    if lease and instance and instance.get("state") == "retained_idle":
                        lease_patch = {"state": "idle", "current_job_id": None, "last_seen": self.clock()}
                        if instance.get("idle_deadline_at") is not None:
                            lease_patch["idle_deadline_at"] = instance["idle_deadline_at"]
                        if instance.get("hard_deadline_at") is not None:
                            lease_patch["deadline_epoch"] = instance["hard_deadline_at"]
                        elif lease.get("generation_timeouts") and instance.get("idle_deadline_at") is not None:
                            lease_patch["deadline_epoch"] = instance["idle_deadline_at"]
                        self._update("leases", lease["id"], lease_patch, job.get("owner_id"))
            if can_retain_lease and isinstance(instance, dict) and instance.get("state") == "retained_idle":
                if job.get("execution_id"):
                    self._update(
                        "executions",
                        job["execution_id"],
                        {"state": final_state, "finished_at": self.clock()},
                        job.get("owner_id"),
                    )
                return self._finish_cleanup(
                    job,
                    final_state,
                    "GPU cleanup completed; instance retained",
                    runtime_deleted=False,
                )
        policy=job.get('execution_policy') or {}
        if (lease and job.get('batch_id') and final_state=='completed'
                and policy.get('mode')=='smart' and self._provider_name(job)=='mock'
                and not self._is_v020_job(job)
                and self.clock()<float(lease.get('deadline_epoch') or 0)):
            with self.db_store.dispatch_lock() as acquired:
                if not acquired:
                    return job
                self._update('leases',lease['id'],{'state':'idle','current_job_id':None,
                    'compatibility_signature':job.get('compatibility_signature'),
                    'idle_deadline_at':min(self.clock()+int(policy.get('idle_seconds',120)),lease['deadline_epoch']),
                    'last_active_at':self.clock()},job['owner_id'])
                if job.get('execution_id'):
                    self._update('executions',job['execution_id'],{'state':'completed','finished_at':self.clock()},job['owner_id'])
                return self._set_state(job,'completed','Mock outputs verified; idle lease retained')
        if not lease:
            job = self._close_unstarted_instance(job, None)
            if final_state == "failed" and job.get("recovery_plan_id"):
                from . import recovery

                deferred = recovery.maybe_defer_retry_job_after_cleanup(self.store, job, None, self.clock())
                if deferred is not None:
                    return deferred
            if final_state == "failed" and not job.get("recovery_plan_id"):
                from . import allocation_retry

                deferred_alloc = allocation_retry.maybe_defer_allocation_retry(self.store, job, None, self.clock())
                if deferred_alloc is not None:
                    return deferred_alloc
            return self._finish_cleanup(job, final_state, "GPU cleanup completed")
        if (
            lease.get("state") == "creating" and not lease.get("handle") and not lease.get("create_attempts")
            and lease.get("runtime_origin") != "external_adopted"
        ):
            lease = self._update("leases", lease["id"], {"state": "deleted", "last_seen": self.clock()}, job["owner_id"])
        if lease.get("state") == "deleted":
            job = self._close_unstarted_instance(job, lease)
            self._record_usage(job, lease, self.clock())
            if final_state == "failed" and job.get("recovery_plan_id"):
                from . import recovery

                deferred = recovery.maybe_defer_retry_job_after_cleanup(self.store, job, lease, self.clock())
                if deferred is not None:
                    return deferred
            if final_state == "failed" and not job.get("recovery_plan_id"):
                from . import allocation_retry

                deferred_alloc = allocation_retry.maybe_defer_allocation_retry(self.store, job, lease, self.clock())
                if deferred_alloc is not None:
                    return deferred_alloc
            return self._finish_cleanup(job, final_state, "GPU cleanup completed")
        next_epoch = float(lease.get("cleanup_next_epoch") or 0)
        if self.clock() < next_epoch or (observation == "unknown" and not lease.get("force_stop")):
            return job
        if (
            lease.get("native_comfy")
            and (lease.get("native_ready") or lease.get("native_draining"))
            and not lease.get("force_stop")
        ):
            from .native import protect_lease
            if protect_lease(self.store, lease, self.clock, check_remote=observation is None):
                return job
            lease = self._get("leases", lease["id"], job["owner_id"]) or lease
        from .credential_lifecycle import confirmed_unallocated_lease

        explicit_no_remote = confirmed_unallocated_lease(lease)
        if explicit_no_remote:
            confirmed, error = True, None
            attempts = int(lease.get("delete_attempts") or 0)
            delete_source = str(lease["allocation_reconciliation"])
        else:
            provider = self._provider(job)
            handle = self._lease_handle(lease) or self._intent_handle(job, lease)
            if handle is None:
                self._update(
                    "leases",
                    lease["id"],
                    {
                        "state": "quarantined",
                        "last_error": "lease intent is incomplete",
                        "last_seen": self.clock(),
                    },
                    job.get("owner_id"),
                )
                from app import telegram_notify

                telegram_notify.enqueue(
                    self.store,
                    job.get("owner_id"),
                    "instance_quarantined",
                    "GPU 租约已进入保护隔离（清理被拒）",
                    [
                        ("实例 / 租约", f"{str(job.get('instance_id') or '—')[:12]} / {lease['id'][:12]}"),
                        ("原因", "lease intent is incomplete（缺少远端清理句柄）"),
                        ("建议", "请人工核查 Colab 运行时与实例中心状态"),
                    ],
                    dedupe_key=f"quarantined:lease:{lease['id']}",
                    cooldown_seconds=1800,
                    project_id=job.get("project_id"),
                    now=self.clock(),
                )
                return self._set_state(job, "failed", "GPU cleanup was refused", error_code="gpu_cleanup_refused")
            try:
                confirmed = False
                if not lease.get("force_stop"):
                    status = provider.inspect(handle)
                    observation = runtime_status(status) if lease.get("provider") == "colab" else None
                    confirmed = observation == "missing" if observation else status.get("deleted") is True
                    if not confirmed and observation == "present":
                        lease = self._record_confirmed_runtime_before_delete(job, lease, handle, status)
                if not confirmed and (observation != "unknown" or lease.get("force_stop")):
                    lease = self._get("leases", lease["id"], job["owner_id"]) or lease
                    if lease.get("state") == "quarantined" and not lease.get("force_stop"):
                        return self._set_state(
                            job,
                            "failed",
                            "Native Drive sync drain failed; instance quarantined",
                            error_code="native_drain_quarantined",
                        )
                    if lease.get("native_comfy"):
                        from .native import close_ssh_session, ensure_native_drained

                        drain_status = ensure_native_drained(
                            self.store,
                            lease,
                            clock=self.clock,
                            check_remote=False,
                            remote_deleted=False,
                            provider_factory=self._provider,
                        )
                        if drain_status == "quarantined":
                            return self._set_state(
                                job,
                                "failed",
                                "Native Drive sync drain failed; instance quarantined",
                                error_code="native_drain_quarantined",
                            )
                        if drain_status != "allow":
                            return job
                        close_ssh_session(lease)
                    response = provider.delete(handle)
                    # A truthy response is not enough: providers may return an
                    # accepted/pending response before the remote runtime is gone.
                    confirmed = response is True or (
                        isinstance(response, dict) and response.get("deleted") is True
                    )
                    if lease.get("provider") == "colab":
                        post_lease = self._get("leases", lease["id"], job.get("owner_id")) or lease
                        if post_lease.get("tunnel_endpoint") and not post_lease.get("handle"):
                            lease = self._record_confirmed_runtime_before_delete(job, post_lease, handle, None)
                error = None
            except Exception as exc:
                if handle_lease_auth_failure(self.store, lease, self.clock(), claim_token=job.get("claim_token"), cleanup=True):
                    return self._get("jobs", job["id"], job["owner_id"]) or job
                confirmed, error = False, self._safe_error(exc)
            attempts = int(lease.get("delete_attempts") or 0) + 1
            delete_source = "cleanup_provider_confirmation"
        if confirmed:
            try:
                job = self._mark_instance_deleted(job)
            except SchedulerError as exc:
                confirmed = False
                error = str(exc)
        if not confirmed:
            fresh_lease = self._get("leases", lease["id"], job.get("owner_id")) or lease
            next_retry, waiting_window = self._cleanup_retry_next_epoch(fresh_lease, attempts)
            self._update(
                "leases",
                lease["id"],
                {
                    "state": "cleanup_pending",
                    "delete_attempts": attempts,
                    "cleanup_next_epoch": next_retry,
                    "last_error": error or "delete not confirmed",
                    "last_seen": self.clock(),
                },
                job.get("owner_id"),
            )
            pending_msg = (
                f"等待 Colab 远端释放确认（约 {max(1, int(round(next_retry - self.clock())))} 秒后自动核验）"
                if waiting_window
                else "GPU cleanup is pending"
            )
            if attempts >= 3 and not waiting_window and job.get("owner_id"):
                from app import telegram_notify

                telegram_notify.notify_cleanup_failed(
                    self.store,
                    job["owner_id"],
                    lease_id=lease["id"],
                    instance_id=job.get("instance_id") or lease.get("instance_id"),
                    account_id=job.get("account_alias_snapshot") or job.get("account_id") or lease.get("account_id"),
                    attempts=attempts,
                    error=error,
                    now=self.clock(),
                )
            if job.get("allocation_retry"):
                from . import allocation_retry

                job = allocation_retry.mark_reconciling(
                    self.store,
                    job,
                    now=self.clock(),
                    error_code=job.get("error_code"),
                    error_message=job.get("error_message"),
                )
            return self._set_state(
                job,
                "cleanup_pending",
                pending_msg,
                cleanup_attempts=attempts,
                cleanup_next_epoch=next_retry,
                error_code=job.get("error_code") or "gpu_cleanup_pending",
            )
        fresh_lease = self._get("leases", lease["id"], job.get("owner_id")) or lease
        self._update(
            "leases",
            lease["id"],
            {"state": "deleted", "delete_attempts": attempts, "last_seen": self.clock(),
             "remote_deleted": True, "remote_deleted_at": self.clock(),
             "remote_delete_source": delete_source,
             "adopted_endpoint_key": None},
            job.get("owner_id"),
        )
        self._record_usage(job, lease, self.clock())
        if final_state == "failed" and job.get("recovery_plan_id"):
            from . import recovery

            deferred = recovery.maybe_defer_retry_job_after_cleanup(self.store, job, fresh_lease, self.clock())
            if deferred is not None:
                return deferred
        if final_state == "failed" and not job.get("recovery_plan_id"):
            from . import allocation_retry

            deferred_alloc = allocation_retry.maybe_defer_allocation_retry(self.store, job, fresh_lease, self.clock())
            if deferred_alloc is not None:
                return deferred_alloc
        finish_patch: dict[str, Any] = {}
        finish_msg = "GPU cleanup completed"
        if isinstance(job.get("error_details"), dict):
            was_reconciling = bool(job["error_details"].get("reconciling"))
            recon_marker = fresh_lease.get("allocation_reconciliation")
            if recon_marker == "exact_nbh_unassigned_and_absent":
                recon_result = "confirmed_unassigned"
                if was_reconciling:
                    finish_msg = "已确认 Colab 远端未分配实例，租约已释放，可以重试"
            elif fresh_lease.get("tunnel_endpoint") and was_reconciling:
                recon_result = "late_runtime_deleted"
                finish_msg = "发现 Colab 远端延迟创建了实例，已自动释放，可以重试"
            elif recon_marker in {"pre_post_unallocated", "explicit_provider_refusal"}:
                recon_result = str(recon_marker)
            else:
                recon_result = "confirmed_deleted"
            finish_patch["error_details"] = {
                **job["error_details"],
                "reconciling": False,
                "reconciliation_result": recon_result,
            }
        return self._finish_cleanup(job, final_state, finish_msg, **finish_patch)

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
