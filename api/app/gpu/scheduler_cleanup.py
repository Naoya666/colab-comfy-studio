"""Failure settlement, usage ledger recording, terminal notifications, and idempotent cleanup
mixin extracted from ``scheduler.py``.

Preserves exact lock boundaries and R3c final-release invariants: re-reads lease by owner
before final deletion, keeps ``quarantined`` isolated, and only releases when
``ensure_native_drained`` explicitly returns ``"allow"``.
"""
from __future__ import annotations

import logging
from typing import Any

from .colab import RUNTIME_MISSING, runtime_status
from .newgpu.executor_plugins import TrustedExecutorAdapter
from .scheduler_core import borrowed_native, borrowed_native_caption, is_caption, is_reverse
from .scheduler_instances import SchedulerError
from .scheduler_watchdog import TERMINAL_STATES


def classify_cleanup_reconciliation(job: dict, fresh_lease: dict) -> tuple[str, dict[str, Any] | None]:
    """Compute final cleanup message and ``error_details`` reconciliation patch after deletion."""
    finish_msg = "GPU cleanup completed"
    if not isinstance(job.get("error_details"), dict):
        return finish_msg, None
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
    return finish_msg, {
        **job["error_details"],
        "reconciling": False,
        "reconciliation_result": recon_result,
    }


class SchedulerCleanupMixin:
    """Failure transition, trusted plugin cleanup, usage settlement, and provider teardown."""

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

            if (
                handle_lease_auth_failure(self.store, lease, self.clock(), claim_token=job.get("claim_token"))
                == "quarantined"
            ):
                return self._get("jobs", job["id"], job["owner_id"]) or job
        # External VMs are already allocated even though create_attempts is zero.
        if (
            lease
            and lease.get("state") != "deleted"
            and lease.get("runtime_origin") == "external_adopted"
            and not (lease.get("handle") and lease.get("tunnel_endpoint"))
        ):
            if self._instance_call("quarantine_incomplete_adoption", lease):
                return self._set_state(
                    job,
                    "failed",
                    message,
                    error_code=code,
                    error_message=message,
                    runtime_deleted=False,
                    remote_delete_unconfirmed=True,
                )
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
            refreshed = self._get("jobs", job["id"], job["owner_id"])
            if isinstance(refreshed, dict) and refreshed.get("error_code"):
                code = refreshed["error_code"]
                message = refreshed.get("error_message") or message
                if isinstance(refreshed.get("error_details"), dict):
                    extra = {"error_details": refreshed["error_details"]}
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
            self.store.record_usage_once(
                job["owner_id"],
                {
                    "job_id": job["id"],
                    "execution_id": job.get("execution_id"),
                    "provider": "mock",
                    "mock": True,
                    "simulated": True,
                    "units": 0.0,
                    "units_estimate": 0.0,
                    "units_actual": 0.0,
                    "elapsed_minutes": max(0, stopped_at - started) / 60,
                    "created_epoch": stopped_at,
                    "started_at": started,
                    "stopped_at": stopped_at,
                    "source": "simulated",
                },
            )
        else:
            self._close_cu_session(
                job["owner_id"], job.get("instance_id") or lease.get("instance_id"), stopped_at, "confirmed_delete"
            )
        self._update(
            "jobs",
            job["id"],
            {
                "stopped_at": stopped_at,
                "runtime_deleted": True,
                **({"actual_units": 0.0} if self._provider_name(job) == "mock" else {}),
            },
            job["owner_id"],
        )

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
                or (
                    outcome
                    and (
                        outcome in ACCOUNT_FATAL_OUTCOMES
                        or any(k in outcome for k in ("DENYLIST", "BANNED", "RESTRICTED", "QUOTA_EXCEEDED", "TOO_MANY"))
                    )
                )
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

        if (
            lease
            and lease.get("state") != "deleted"
            and lease.get("runtime_origin") == "external_adopted"
            and not (lease.get("handle") and lease.get("tunnel_endpoint"))
        ):
            if self._instance_call("quarantine_incomplete_adoption", lease):
                return self._set_state(
                    job,
                    "failed",
                    "接管实例归属信息不完整，释放待确认",
                    error_code="external_adopted_lease_missing",
                    runtime_deleted=False,
                    remote_delete_unconfirmed=True,
                )
            return job
        if lease and handle_lease_auth_failure(
            self.store, lease, self.clock(), claim_token=job.get("claim_token"), cleanup=True
        ):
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
                    current = self._get("jobs", job["id"], job["owner_id"]) or current
                return self._finish_cleanup(current, final_state, "GPU cleanup completed")
        if not (lease or {}).get("force_stop"):
            job = self._trusted_plugin_cleanup(job, lease)
        instance = self._service_instance_for_job(job)
        from .instances import lease_allocation_unconfirmed

        can_retain_lease = not (
            lease
            and lease_allocation_unconfirmed(
                lease.get("state"),
                lease,
                job,
                instance_state=(instance or {}).get("state"),
            )
        )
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
        policy = job.get("execution_policy") or {}
        if (
            lease
            and job.get("batch_id")
            and final_state == "completed"
            and policy.get("mode") == "smart"
            and self._provider_name(job) == "mock"
            and not self._is_v020_job(job)
            and self.clock() < float(lease.get("deadline_epoch") or 0)
        ):
            with self.db_store.dispatch_lock() as acquired:
                if not acquired:
                    return job
                self._update(
                    "leases",
                    lease["id"],
                    {
                        "state": "idle",
                        "current_job_id": None,
                        "compatibility_signature": job.get("compatibility_signature"),
                        "idle_deadline_at": min(self.clock() + int(policy.get("idle_seconds", 120)), lease["deadline_epoch"]),
                        "last_active_at": self.clock(),
                    },
                    job["owner_id"],
                )
                if job.get("execution_id"):
                    self._update(
                        "executions",
                        job["execution_id"],
                        {"state": "completed", "finished_at": self.clock()},
                        job["owner_id"],
                    )
                return self._set_state(job, "completed", "Mock outputs verified; idle lease retained")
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
                job = self._get("jobs", job["id"], job["owner_id"]) or job
            return self._finish_cleanup(job, final_state, "GPU cleanup completed")
        if (
            lease.get("state") == "creating"
            and not lease.get("handle")
            and not lease.get("create_attempts")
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
                job = self._get("jobs", job["id"], job["owner_id"]) or job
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
                if handle_lease_auth_failure(
                    self.store, lease, self.clock(), claim_token=job.get("claim_token"), cleanup=True
                ):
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
            {
                "state": "deleted",
                "delete_attempts": attempts,
                "last_seen": self.clock(),
                "remote_deleted": True,
                "remote_deleted_at": self.clock(),
                "remote_delete_source": delete_source,
                "adopted_endpoint_key": None,
            },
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
            job = self._get("jobs", job["id"], job["owner_id"]) or job
        finish_msg, details_patch = classify_cleanup_reconciliation(job, fresh_lease)
        finish_patch: dict[str, Any] = {"error_details": details_patch} if details_patch is not None else {}
        return self._finish_cleanup(job, final_state, finish_msg, **finish_patch)
