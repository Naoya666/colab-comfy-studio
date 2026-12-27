"""Spec selection, allocation retry classification, unknown-create reconciliation,
and runtime preparation mixin extracted from ``scheduler.py``.

Preserves exact lock boundaries: ``dispatch_lock`` is held only around local lease creation
and the SSH ``recheck_live`` fence; all provider I/O remains strictly outside locks.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

from app.errors import APIError

from . import ccu
from .colab import ColabAllocationError, ColabError, runtime_status
from .compute import ComputeError, DisabledProvider, ProviderUnavailable
from .scheduler_core import is_caption, is_reverse
from .scheduler_instances import SchedulerError

_LEASE_CLEANUP_OR_TERMINAL_STATES = {"cleanup_pending", "releasing", "deleting", "quarantined", "deleted"}


class SpecIneligibleError(ComputeError):
    """Requested GPU spec is not in the current account's eligible runtime specs."""


def spec_key_string(spec: dict) -> str | None:
    """Colab runtimespecs are identified by their ``key`` (variant/accelerator/shape)."""
    value = spec.get("key")
    if isinstance(value, dict):
        from .specs import spec_key

        value = spec_key({"key": value})
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return value or None


def spec_has_gpu(spec: dict) -> bool:
    key = spec.get("key")
    return isinstance(key, dict) and key.get("variant") in {"GPU", "VARIANT_GPU"}


def choose_matching_spec(job: dict, specs: list[dict]) -> dict:
    """Pure spec selection against an account's listed runtime specs.

    Never silently substitutes a different GPU accelerator when the requested spec is ineligible.
    """
    requested = job.get("requested_spec") or (job.get("execution_policy") or {}).get("requested_spec")
    if is_reverse(job) or is_caption(job):
        from .reverse_models import (
            MODELS,
            check_reverse_models_compute_eligibility,
            reverse_job_model_keys,
        )
        from .specs import spec_key

        requested_key = spec_key(requested)
        if is_caption(job):
            from .scheduler_caption import caption_job_model_keys

            model_keys = caption_job_model_keys(job)
        else:
            model_keys = reverse_job_model_keys(job)
        job_models = [MODELS[key] for key in model_keys]
        for spec in specs:
            if spec.get("eligible") is True and spec_key(spec) == requested_key:
                if check_reverse_models_compute_eligibility(job_models, spec)[0]:
                    return spec
        raise SpecIneligibleError("当前无法分配所选反推/打标算力规格")
    requested_key = requested if isinstance(requested, str) else spec_key_string(requested or {})
    snapshot = job.get("snapshot") or {}
    is_cpu = snapshot.get("model_transfer") is True
    reviewed_key = spec_key_string({"key": (snapshot.get("manifest") or {}).get("compute_spec")})
    if is_cpu:
        from .specs import CPU_TRANSFER_SPEC_KEY

        requested_key = reviewed_key = spec_key_string({"key": CPU_TRANSFER_SPEC_KEY})
    if requested_key is None:
        requested_key = reviewed_key
    if requested_key is None:
        raise ComputeError("没有符合工作流runtime的GPU规格")
    for spec in specs:
        if spec.get("eligible") is not True or spec_has_gpu(spec) == is_cpu:
            continue
        if spec_key_string(spec) == requested_key:
            return spec
    raise SpecIneligibleError("请求的 GPU 规格无申请资格或当前不可用；未切换其他 GPU：" + str(requested_key))


def build_error_diagnostics(
    exc: Exception,
    *,
    fallback_code: str,
    fallback_phase: str,
    elapsed: float | None = None,
    attempt: int | None = None,
) -> dict[str, Any]:
    raw = exc.to_diagnostics() if isinstance(exc, ColabError) else {}
    diag: dict[str, Any] = {}
    for key in (
        "error_code",
        "category",
        "phase",
        "http_status",
        "timeout_kind",
        "elapsed_seconds",
        "outcome",
        "rate_limit_scope",
        "cooldown_until",
        "cooldown_seconds",
        "consecutive_429",
        "retry_after_epoch",
        "block_reason",
        "is_long_block",
        "activation_url",
    ):
        if raw.get(key) is not None:
            diag[key] = raw[key]
    diag.setdefault("error_code", fallback_code)
    diag.setdefault("phase", fallback_phase)
    if "category" not in diag:
        diag["category"] = "internal"
    if diag.get("elapsed_seconds") is None and elapsed is not None:
        diag["elapsed_seconds"] = round(max(0.0, float(elapsed)), 1)
    if attempt is not None:
        diag["retry_attempt"] = int(attempt)
    return diag


def classify_colab_create_error(
    exc: ColabError,
    *,
    attempts: int,
    create_retries: int,
    prior_unknown: bool,
    tunnel_post_sent: bool,
) -> tuple[str, str | None]:
    """Pure decision for handling a non-allocation ``ColabError`` raised by ``provider.create``.

    Returns ``(action, reconciliation_tag)`` where ``action`` is one of:
      - ``"retry_pre_post"``: safe single pre-POST retry (Option A).
      - ``"fail_unallocated"``: definitively unallocated; fail without remote delete.
      - ``"fail_reconciling_prior_unknown"``: previous attempt left remote uncertain; keep reconciling.
      - ``"recover_unknown"``: remote outcome unknown; must run ``_recover_unknown_create``.
    """
    if not exc.remote_state_unknown and not prior_unknown:
        pre_post_limit = min(int(create_retries), 1)
        if exc.retryable_before_post and attempts <= pre_post_limit:
            return "retry_pre_post", None
        recon_tag = (
            "pre_post_unallocated"
            if (exc.phase in {"auth", "assign_get", "rest_quota_guard"} and not tunnel_post_sent)
            else "explicit_provider_refusal"
        )
        return "fail_unallocated", recon_tag
    if not exc.remote_state_unknown and prior_unknown:
        return "fail_reconciling_prior_unknown", None
    return "recover_unknown", None


def classify_recovery_outcome(
    recovered: str | bool,
    lease_state: str | None,
    *,
    attempts: int,
    create_retries: int,
    require_false_for_retry_limit: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Pure decision after ``_recover_unknown_create``: return ``("fail" | "retry", diag_patch)``."""
    if recovered == "cleaned":
        return "fail", {"reconciling": False, "reconciliation_result": "cleaned"}
    if recovered is False and lease_state in _LEASE_CLEANUP_OR_TERMINAL_STATES:
        return "fail", {"reconciling": lease_state != "deleted"}
    if (not require_false_for_retry_limit or recovered is False) and attempts > create_retries:
        return "fail", {"reconciling": False}
    return "retry", {}


class SchedulerAllocationMixin:
    """Lease intent creation, spec selection, allocation retry/recovery, and runtime preparation."""

    def _ensure_lease(self, job: dict) -> dict:
        current = self._lease(job)
        if current:
            return current
        request_id, runtime_id = str(uuid.uuid4()), f"studio-{uuid.uuid4().hex}"
        now = self.clock()
        deadline = job.get("deadline_epoch")
        if deadline is None:
            deadline = now + self._effective_runtime(job) * 60
            if job.get("generation_timeouts"):
                deadline = job.get("task_deadline_epoch") or deadline
            elif job.get("creation_fingerprint"):
                deadline = now + self.config.max_runtime_minutes * 60
        from .instances import job_pool

        payload = {
            "owner_job_id": job["id"],
            "provider": self._provider_name(job),
            "instance_pool": job_pool(job),
            "state": "creating",
            "request_id": request_id,
            "runtime_id": runtime_id,
            "created_epoch": now,
            "last_seen": now,
            "delete_attempts": 0,
            "create_attempts": 0,
            "deadline_epoch": deadline,
        }
        if (job.get("snapshot") or {}).get("native_comfy"):
            from .native_connection import resolve_lease_connection_mode

            payload.update(
                native_comfy=True,
                native_connection_mode=resolve_lease_connection_mode(job),
                native_bootstrap_job_id=job["id"],
                domain_generation=0,
            )
        if job.get("generation_timeouts"):
            payload["generation_timeouts"] = True
        job_channel = job.get("allocation_channel") or (job.get("execution_policy") or {}).get("allocation_channel")
        if job_channel in {"colab_cli", "colab_rest"}:
            payload["allocation_channel"] = job_channel
        for key in ("instance_id", "account_id", "drive_account_id", "attempt_id", "hard_deadline_at"):
            if job.get(key) is not None:
                payload[key] = job[key]
        return self._create("leases", job["owner_id"], payload)

    @staticmethod
    def _spec_key(spec: dict) -> str | None:
        return spec_key_string(spec)

    @staticmethod
    def _has_gpu(spec: dict) -> bool:
        return spec_has_gpu(spec)

    def _select_spec(self, job: dict, provider: Any) -> dict:
        try:
            specs = provider.list_specs()
        except ColabError:
            raise
        except Exception as exc:
            raise ComputeError(self._safe_error(exc)) from exc
        return choose_matching_spec(job, specs)

    def _recover_unknown_create(self, job: dict, lease: dict, provider: Any, *, restarting: bool = False) -> str | bool:
        """Reconcile a create that may have succeeded before its response was lost."""
        handle = self._intent_handle(job, lease)
        if handle is None:
            return False
        try:
            if hasattr(provider, "recover_handle"):
                handle = provider.recover_handle(handle)
            status = provider.inspect(handle)
        except Exception as exc:
            patch = {"last_error": self._safe_error(exc), "last_seen": self.clock()}
            if not restarting:
                patch["create_in_flight"] = False
            self._update(
                "leases",
                lease["id"],
                patch,
                job.get("owner_id"),
            )
            return False
        observation = runtime_status(status) if self._provider_name(job) == "colab" else None
        if observation == "missing" or (observation is None and status.get("deleted") is True):
            if lease.get("allocation_channel") == "colab_rest" and lease.get("request_id"):
                from . import colab_rest_quota

                colab_rest_quota.mark_rest_create_outcome(
                    self.store,
                    job.get("owner_id"),
                    lease["request_id"],
                    state=colab_rest_quota.STATE_FAILED_UNKNOWN,
                    now=self.clock(),
                    only_if_inflight=True,
                )
            self._update(
                "leases",
                lease["id"],
                {
                    "create_in_flight": False,
                    "prior_create_remote_unknown": False,
                    "operation_done": True,
                    "operation_name": None,
                    "allocation_confirmed": False,
                    "tunnel_post_sent": False,
                    "tunnel_endpoint": None,
                    "proxy_url": None,
                    "encrypted_proxy_token": None,
                    "proxy_token_expires_at": None,
                    "last_seen": self.clock(),
                },
                job.get("owner_id"),
            )
            return "absent"
        if (
            observation == "unknown"
            or status.get("allocation_unknown")
            or status.get("operation_pending")
        ):
            self._update(
                "leases",
                lease["id"],
                {"state": "cleanup_pending", "create_in_flight": False, "last_seen": self.clock()},
                job.get("owner_id"),
            )
            return False
        self._update(
            "leases",
            lease["id"],
            {"handle": handle, "state": "cleanup_pending", "create_in_flight": False, "last_seen": self.clock()},
            job.get("owner_id"),
        )
        recovered_lease = self._get("leases", lease["id"], job["owner_id"])
        if recovered_lease:
            self._record_confirmed_runtime_before_delete(job, recovered_lease, handle, status)
        try:
            result = provider.delete(handle)
            confirmed = result is True or (isinstance(result, dict) and result.get("deleted") is True)
        except Exception as exc:
            confirmed = False
            error = self._safe_error(exc)
        else:
            error = None
        if confirmed:
            if lease.get("allocation_channel") == "colab_rest" and lease.get("request_id"):
                from . import colab_rest_quota

                colab_rest_quota.mark_rest_create_outcome(
                    self.store,
                    job.get("owner_id"),
                    lease["request_id"],
                    state=colab_rest_quota.STATE_FAILED_UNKNOWN,
                    now=self.clock(),
                    only_if_inflight=True,
                )
            self._update(
                "leases", lease["id"], {"state": "deleted", "last_seen": self.clock()}, job.get("owner_id")
            )
            return "cleaned"
        self._update(
            "leases",
            lease["id"],
            {"last_error": error or "delete not confirmed", "last_seen": self.clock()},
            job.get("owner_id"),
        )
        return False

    def _sample_allocation_baseline(self, job: dict, lease: dict) -> dict:
        # Take the baseline before the first billable provider call.
        if (
            self._provider_name(job) != "colab"
            or job.get("ccu_before") is not None
            or int(lease.get("create_attempts") or 0) > 0
        ):
            return job
        baseline = ccu.sample_and_record(self.store, job["owner_id"], job.get("account_id"), "alloc_before")
        if not baseline:
            return job
        return self._update(
            "jobs",
            job["id"],
            {
                "ccu_before": baseline["balance"],
                "ccu_before_at": baseline["sampled_at"],
                "ccu_before_source": "google_balance",
            },
            job["owner_id"],
        )

    @staticmethod
    def _error_diagnostics(
        exc: Exception,
        *,
        fallback_code: str,
        fallback_phase: str,
        elapsed: float | None = None,
        attempt: int | None = None,
    ) -> dict:
        return build_error_diagnostics(
            exc,
            fallback_code=fallback_code,
            fallback_phase=fallback_phase,
            elapsed=elapsed,
            attempt=attempt,
        )

    def _allocation(self, job: dict) -> dict:
        if job.get("selection_reason") in {"reuse_idle", "requested_instance", "requested_ephemeral_standby"}:
            existing_lease = self._lease(job)
            if not existing_lease or not existing_lease.get("handle"):
                return self._begin_failure(
                    job, "creation_lease_unavailable", "复用实例租约已不可用，已中止执行（未新开机器）"
                )
        # Persist intent under the short lock, then release it before provider I/O.
        with self.db_store.dispatch_lock() as acquired:
            if not acquired:
                return job
            lease = self._ensure_lease(job)
        if job.get("lease_id") != lease["id"]:
            job = self._update("jobs", job["id"], {"lease_id": lease["id"]}, job.get("owner_id"))
        if lease.get("state") in _LEASE_CLEANUP_OR_TERMINAL_STATES:
            saved_diag = lease.get("last_create_diagnostics")
            saved_err = lease.get("last_create_error")
            if isinstance(saved_diag, dict) or saved_err:
                details = {
                    **(saved_diag if isinstance(saved_diag, dict) else {}),
                    "reconciling": lease.get("state") in {"cleanup_pending", "releasing", "deleting"},
                }
                details.setdefault("phase", "fencing")
                code = str(details.get("error_code") or "gpu_allocation_aborted")
                details["error_code"] = code
                message = str(saved_err or "GPU allocation entered cleanup before execution; retry after release")
                return self._begin_failure(job, code, message, error_details=details)
            return self._begin_failure(
                job, "gpu_allocation_aborted", "GPU allocation entered cleanup before execution; retry after release"
            )
        try:
            job, lease = self._bind_instance_lease(job, lease)
        except SchedulerError as exc:
            return self._begin_failure(job, "gpu_instance_conflict", str(exc))
        from . import allocation_retry

        job = allocation_retry.sync_attempt_state(self.store, job, now=self.clock())
        if job.get("recovery_plan_id"):
            from . import recovery

            recovery.bind_active_lease_for_plan(
                self.store, job["owner_id"], job["recovery_plan_id"], lease["id"], self.clock()
            )
        try:
            self._check_cu(job)
        except APIError as exc:
            return self._begin_failure(job, exc.code, exc.message)
        try:
            provider = self._provider(job)
        except Exception as exc:
            return self._begin_failure(job, "gpu_provider_unavailable", self._safe_error(exc))
        if lease.get("handle"):
            ccu.open_instance_session(
                self.store, job, lease, job.get("started_epoch") or lease.get("create_started") or self.clock()
            )
            return self._set_state(job, "preparing", "GPU runtime allocation recovered")
        from .native_external_adoption import is_external_adopted

        if is_external_adopted(job) or is_external_adopted(lease):
            return self._begin_failure(
                job,
                "external_adopted_allocation_forbidden",
                "外部接管任务缺失有效租约，已停止并禁止重新申请 GPU",
            )
        if lease.get("create_in_flight") or (
            lease.get("tunnel_post_sent")
            and not lease.get("allocation_reconciliation")
            and not lease.get("prior_create_remote_unknown")
        ):
            # Keep reconciliation durable until absence is verified or cleanup takes ownership.
            lease = self._update(
                "leases",
                lease["id"],
                {
                    "create_in_flight": True,
                    "prior_create_remote_unknown": True,
                    "last_seen": self.clock(),
                },
                job.get("owner_id"),
            )
            recovered = self._recover_unknown_create(job, lease, provider, restarting=True)
            fresh_lease = self._get("leases", lease["id"], job.get("owner_id")) or lease
            if recovered == "cleaned":
                return self._begin_failure(
                    job,
                    "gpu_allocation_aborted",
                    "上次创建请求中断，已确认清理远端运行时，请重试",
                    error_details={
                        "error_code": "gpu_allocation_aborted",
                        "category": "internal",
                        "phase": "reconcile",
                        "reconciling": False,
                        "reconciliation_result": "cleaned",
                    },
                )
            if recovered == "absent":
                lease = fresh_lease
            else:
                from .credential_lifecycle import handle_lease_auth_failure

                if handle_lease_auth_failure(
                    self.store, fresh_lease, self.clock(), claim_token=job.get("claim_token")
                ) in {"quarantined", "paused"}:
                    return self._get("jobs", job["id"], job["owner_id"]) or job
                if fresh_lease.get("state") == "creating":
                    self._update(
                        "leases",
                        lease["id"],
                        {"state": "cleanup_pending", "create_in_flight": False, "last_seen": self.clock()},
                        job.get("owner_id"),
                    )
                return self._begin_failure(
                    job,
                    "gpu_allocation_aborted",
                    "上次创建请求结果未明，正在核验并安全释放原租约",
                    error_details={
                        "error_code": "gpu_allocation_aborted",
                        "category": "internal",
                        "phase": "reconcile",
                        "reconciling": True,
                    },
                )
        try:
            if isinstance(provider, DisabledProvider):
                raise ProviderUnavailable(provider.reason)
            spec = (
                (job["requested_spec"] if (is_reverse(job) or is_caption(job)) else {"provider": "mock"})
                if self._provider_name(job) == "mock"
                else self._select_spec(job, provider)
            )
        except ProviderUnavailable as exc:
            return self._begin_failure(job, "gpu_provider_unavailable", self._safe_error(exc))
        except ColabError as exc:
            diag = self._error_diagnostics(
                exc,
                fallback_code="gpu_provider_unavailable",
                fallback_phase=exc.phase or "list_specs",
            )
            return self._begin_failure(job, diag["error_code"], self._safe_error(exc), error_details=diag)
        except SpecIneligibleError as exc:
            return self._begin_failure(
                job,
                "gpu_spec_invalid",
                self._safe_error(exc),
                error_details={
                    "error_code": "gpu_spec_invalid",
                    "category": "spec_ineligible",
                    "phase": "select_spec",
                },
            )
        except Exception as exc:
            return self._begin_failure(job, "gpu_spec_invalid", self._safe_error(exc))
        attempts = int(lease.get("create_attempts") or 0)
        if attempts > self.config.create_retries:
            saved_diag = lease.get("last_create_diagnostics")
            saved_err = lease.get("last_create_error") or "GPU runtime allocation failed"
            code = (
                str((saved_diag or {}).get("error_code") or "gpu_create_failed")
                if isinstance(saved_diag, dict)
                else "gpu_create_failed"
            )
            details = {**saved_diag, "reconciling": False} if isinstance(saved_diag, dict) else None
            return self._begin_failure(job, code, saved_err, error_details=details)
        from .native_connection import SSH, resolve_lease_connection_mode

        job_channel = job.get("allocation_channel") or (job.get("execution_policy") or {}).get("allocation_channel") or "colab_cli"
        expected_mode = resolve_lease_connection_mode(job)
        needs_live_gate = self._provider_name(job) == "colab" and (
            expected_mode == SSH or job_channel == "colab_rest"
        )
        ssh_version = None
        if needs_live_gate:
            from . import native_admission

            verified_acct = job.get("native_ssh_verified_account")
            verified_at = job.get("native_ssh_verified_at")
            if (
                verified_acct
                and verified_acct == job.get("account_id")
                and isinstance(verified_at, (int, float))
                and 0 <= (time.time() - float(verified_at)) <= 30.0
            ):
                try:
                    if job_channel == "colab_rest":
                        native_admission.recheck_live(
                            self.store,
                            job["owner_id"],
                            job["account_id"],
                            float(verified_at),
                            allocation_channel=job_channel,
                        )
                    else:
                        native_admission.recheck_live(
                            self.store,
                            job["owner_id"],
                            job["account_id"],
                            float(verified_at),
                        )
                    ssh_version = float(verified_at)
                except APIError:
                    ssh_version = None
            if ssh_version is None:
                try:
                    if job_channel == "colab_rest":
                        ssh_version = native_admission.verify_live(
                            self.store,
                            job["owner_id"],
                            job.get("account_id"),
                            allocation_channel=job_channel,
                        )
                    else:
                        ssh_version = native_admission.verify_live(
                            self.store,
                            job["owner_id"],
                            job.get("account_id"),
                        )
                except APIError as exc:
                    return self._begin_failure(job, exc.code, exc.message)
        else:
            job = self._sample_allocation_baseline(job, lease)
        try:
            self._check_cu(job)
        except APIError as exc:
            return self._begin_failure(job, exc.code, exc.message)
        prior_unknown_before_call = bool(
            lease.get("prior_create_remote_unknown")
            or lease.get("tunnel_post_sent")
            or lease.get("handle")
            or lease.get("tunnel_endpoint")
            or lease.get("operation_name")
        )
        attempts += 1
        attempt_patch = {
            "create_attempts": attempts,
            "create_in_flight": True,
            "create_started": self.clock(),
            "selected_spec": spec,
            "last_seen": self.clock(),
        }
        if not prior_unknown_before_call:
            # A completed operation or absence proof only applies to the preceding POST.
            attempt_patch.update(
                operation_done=False,
                allocation_reconciliation=None,
                last_create_diagnostics=None,
                last_create_failed_at=None,
                last_create_error=None,
            )
        if ssh_version is not None:
            with self.db_store.dispatch_lock() as acquired:
                if not acquired:
                    return job
                current = self._get("jobs", job["id"], job["owner_id"])
                live = self._get("leases", lease["id"], job["owner_id"])
                if (
                    not current
                    or current.get("cancel_requested")
                    or current.get("state") != "allocating"
                    or current.get("account_id") != job.get("account_id")
                    or resolve_lease_connection_mode(current) != expected_mode
                    or not live
                    or resolve_lease_connection_mode(live) != expected_mode
                    or live.get("state") != "creating"
                    or live.get("force_stop")
                ):
                    return current or job
                try:
                    if job_channel == "colab_rest":
                        sample = native_admission.recheck_live(
                            self.store,
                            job["owner_id"],
                            job["account_id"],
                            ssh_version,
                            allocation_channel=job_channel,
                        )
                    else:
                        sample = native_admission.recheck_live(
                            self.store,
                            job["owner_id"],
                            job["account_id"],
                            ssh_version,
                        )
                except APIError as exc:
                    return self._begin_failure(job, exc.code, exc.message)
                if job.get("ccu_before") is None and attempts == 1:
                    job = self._update(
                        "jobs",
                        job["id"],
                        {
                            "ccu_before": sample["balance"],
                            "ccu_before_at": sample["sampled_at"],
                            "ccu_before_source": "google_balance",
                        },
                        job["owner_id"],
                    )
                lease = self._update("leases", lease["id"], attempt_patch, job["owner_id"])
        else:
            lease = self._update("leases", lease["id"], attempt_patch, job.get("owner_id"))
        t_create = time.monotonic()
        try:
            handle = provider.create(spec, lease["request_id"], job["id"], lease["runtime_id"])
            if not isinstance(handle, dict) or not handle.get("runtime_name"):
                raise ComputeError("provider returned an unknown runtime handle")
            if hasattr(provider, "bind_owner"):
                handle = provider.bind_owner(handle, job.get("owner_id"))
            handle = {
                **handle,
                "runtime_id": lease["runtime_id"],
                "request_id": lease["request_id"],
                "job_id": job["id"],
                "owner_job_id": job["id"],
                "owner_id": job.get("owner_id"),
            }
        except ProviderUnavailable as exc:
            self._update(
                "leases",
                lease["id"],
                {"create_in_flight": False, "last_seen": self.clock()},
                job.get("owner_id"),
            )
            return self._begin_failure(
                job,
                "gpu_provider_unavailable",
                self._safe_error(exc),
                error_details={
                    "error_code": "gpu_provider_unavailable",
                    "category": "internal",
                    "phase": "create",
                    "elapsed_seconds": round(time.monotonic() - t_create, 1),
                    "reconciling": False,
                },
            )
        except ColabAllocationError as exc:
            elapsed = exc.elapsed_seconds if exc.elapsed_seconds is not None else round(time.monotonic() - t_create, 1)
            diag = self._error_diagnostics(
                exc,
                fallback_code="gpu_capacity_unavailable" if exc.reason == "NO_RUNTIMES" else "gpu_allocation_failed",
                fallback_phase=exc.phase or "create",
                elapsed=elapsed,
                attempt=attempts,
            )
            safe_msg = self._safe_error(exc)
            fresh_lease = self._get("leases", lease["id"], job.get("owner_id")) or lease
            prior_unknown = bool(
                prior_unknown_before_call
                or fresh_lease.get("prior_create_remote_unknown")
                or fresh_lease.get("handle")
                or fresh_lease.get("tunnel_endpoint")
                or fresh_lease.get("operation_name")
            )
            lease_patch: dict[str, Any] = {
                "create_in_flight": False,
                "last_create_error": safe_msg,
                "last_create_diagnostics": diag,
                "last_seen": self.clock(),
            }
            if exc.remote_state_unknown is False and not prior_unknown:
                lease_patch.update(
                    state="cleanup_pending",
                    operation_done=True,
                    allocation_reconciliation="explicit_provider_refusal",
                )
            else:
                lease_patch.update(state="cleanup_pending", prior_create_remote_unknown=True)
            self._update("leases", lease["id"], lease_patch, job.get("owner_id"))
            return self._allocation_failed(job, exc, prior_unknown=prior_unknown)
        except ColabError as exc:
            elapsed = exc.elapsed_seconds if exc.elapsed_seconds is not None else round(time.monotonic() - t_create, 1)
            diag = self._error_diagnostics(
                exc,
                fallback_code="gpu_create_failed",
                fallback_phase=exc.phase or "create",
                elapsed=elapsed,
                attempt=attempts,
            )
            safe_msg = self._safe_error(exc)
            now_fail = self.clock()
            fresh_lease = self._get("leases", lease["id"], job.get("owner_id")) or lease
            prior_unknown = bool(
                prior_unknown_before_call
                or fresh_lease.get("prior_create_remote_unknown")
                or fresh_lease.get("handle")
                or fresh_lease.get("tunnel_endpoint")
                or fresh_lease.get("operation_name")
            )
            fail_lease_patch: dict[str, Any] = {
                "create_in_flight": bool(exc.remote_state_unknown),
                "last_create_error": safe_msg,
                "last_create_diagnostics": diag,
                "last_create_failed_at": now_fail,
                "last_seen": now_fail,
            }
            if exc.remote_state_unknown or prior_unknown:
                fail_lease_patch["prior_create_remote_unknown"] = True
            self._update(
                "leases",
                lease["id"],
                fail_lease_patch,
                job.get("owner_id"),
            )
            action, recon_tag = classify_colab_create_error(
                exc,
                attempts=attempts,
                create_retries=self.config.create_retries,
                prior_unknown=prior_unknown,
                tunnel_post_sent=bool(fresh_lease.get("tunnel_post_sent")),
            )
            if action == "retry_pre_post":
                self._event(
                    job,
                    "allocating",
                    f"分配握手遇到临时异常，将自动重试（第 {attempts} 次）：{safe_msg}",
                    None,
                )
                return job
            if action == "fail_unallocated":
                self._update(
                    "leases",
                    lease["id"],
                    {
                        "state": "cleanup_pending",
                        "operation_done": True,
                        "allocation_reconciliation": recon_tag,
                        "last_seen": self.clock(),
                    },
                    job.get("owner_id"),
                )
                diag["reconciling"] = False
                diag["reconciliation_result"] = recon_tag
                return self._begin_failure(job, diag["error_code"], safe_msg, error_details=diag)
            if action == "fail_reconciling_prior_unknown":
                # A previous attempt left remote state uncertain; never downgrade the lease
                # to unallocated just because this retry failed before sending a new POST.
                self._update(
                    "leases",
                    lease["id"],
                    {"state": "cleanup_pending", "last_seen": self.clock()},
                    job.get("owner_id"),
                )
                diag["reconciling"] = True
                return self._begin_failure(job, diag["error_code"], safe_msg, error_details=diag)
            recovered = self._recover_unknown_create(job, lease, provider)
            fresh_lease = self._get("leases", lease["id"], job.get("owner_id")) or lease
            outcome_action, diag_patch = classify_recovery_outcome(
                recovered,
                fresh_lease.get("state"),
                attempts=attempts,
                create_retries=self.config.create_retries,
                require_false_for_retry_limit=False,
            )
            if outcome_action == "fail":
                diag.update(diag_patch)
                return self._begin_failure(job, diag["error_code"], safe_msg, error_details=diag)
            return job
        except Exception as exc:
            elapsed = round(time.monotonic() - t_create, 1)
            diag = self._error_diagnostics(
                exc,
                fallback_code="gpu_create_failed",
                fallback_phase="create",
                elapsed=elapsed,
                attempt=attempts,
            )
            safe_msg = self._safe_error(exc)
            now_fail = self.clock()
            self._update(
                "leases",
                lease["id"],
                {
                    "last_create_error": safe_msg,
                    "last_create_diagnostics": diag,
                    "last_create_failed_at": now_fail,
                    "last_seen": now_fail,
                    "prior_create_remote_unknown": True,
                },
                job.get("owner_id"),
            )
            recovered = self._recover_unknown_create(job, lease, provider)
            fresh_lease = self._get("leases", lease["id"], job.get("owner_id")) or lease
            outcome_action, diag_patch = classify_recovery_outcome(
                recovered,
                fresh_lease.get("state"),
                attempts=attempts,
                create_retries=self.config.create_retries,
                require_false_for_retry_limit=True,
            )
            if outcome_action == "fail":
                diag.update(diag_patch)
                return self._begin_failure(job, diag["error_code"], safe_msg, error_details=diag)
            return job
        now_alloc = self.clock()
        runtime_ready_now = handle.get("ready") is not False
        lease_ready_patch: dict[str, Any] = {
            "state": "active",
            "handle": handle,
            "create_in_flight": False,
            "last_create_error": None,
            "last_create_diagnostics": None,
            "last_create_failed_at": None,
            "last_seen": now_alloc,
        }
        if runtime_ready_now and lease.get("vm_allocated_at") is None:
            lease_ready_patch["vm_allocated_at"] = now_alloc
        if runtime_ready_now and job.get("instance_id"):
            inst_row = self._get("instances", job["instance_id"], job.get("owner_id"))
            if inst_row is not None and inst_row.get("vm_allocated_at") is None:
                self._update("instances", job["instance_id"], {"vm_allocated_at": now_alloc}, job.get("owner_id"))
        job_deadline_patch: dict[str, Any] = {}
        if job.get("recovery_source") != "auto_recovery":
            if (job.get("snapshot") or {}).get("native_comfy"):
                fresh_deadline = now_alloc + self._effective_runtime(job) * 60
                lease_ready_patch["deadline_epoch"] = fresh_deadline
                lease_ready_patch["hard_deadline_at"] = fresh_deadline
                job_deadline_patch["native_session_deadline_epoch"] = fresh_deadline
                job_deadline_patch["hard_deadline_at"] = fresh_deadline
                if job.get("instance_id"):
                    self._update("instances", job["instance_id"], {"hard_deadline_at": fresh_deadline}, job.get("owner_id"))
            elif job.get("generation_timeouts") or job.get("creation_fingerprint"):
                fresh_task_deadline = now_alloc + self._effective_runtime(job) * 60
                hard_cap = job.get("hard_deadline_at")
                if hard_cap is not None:
                    fresh_task_deadline = min(fresh_task_deadline, float(hard_cap))
                job_deadline_patch["task_deadline_epoch"] = fresh_task_deadline
                if lease.get("generation_timeouts") and lease.get("hard_deadline_at") is None:
                    lease_ready_patch["deadline_epoch"] = fresh_task_deadline
        lease = self._update(
            "leases",
            lease["id"],
            lease_ready_patch,
            job.get("owner_id"),
        )
        if runtime_ready_now:
            ccu.open_instance_session(self.store, job, lease, now_alloc)
        return self._set_state(
            job,
            "preparing",
            "GPU runtime allocated",
            request_id=lease["request_id"],
            runtime_id=lease["runtime_id"],
            deadline_epoch=lease["deadline_epoch"],
            started_epoch=now_alloc,
            started_at=now_alloc,
            **job_deadline_patch,
        )

    def _allocation_failed(self, job: dict, exc: ColabAllocationError, *, prior_unknown: bool = False) -> dict:
        code = exc.error_code or ("gpu_capacity_unavailable" if exc.reason == "NO_RUNTIMES" else "gpu_allocation_failed")
        diag = exc.to_diagnostics() if hasattr(exc, "to_diagnostics") else None
        if diag and hasattr(self, "store") and job.get("id"):
            if exc.remote_state_unknown is False and diag.get("phase") == "assign_post" and not prior_unknown:
                diag = {**diag, "reconciling": False, "reconciliation_result": "explicit_provider_refusal"}
            elif prior_unknown:
                diag = {**diag, "reconciling": True}
            job = self._update("jobs", job["id"], {"error_details": diag}, job.get("owner_id"))
        return self._begin_failure(job, code, str(exc))

    def _prepare(self, job: dict) -> dict:
        from .native_external_adoption import is_external_adopted

        lease = self._lease(job)
        if is_external_adopted(job) and (
            not lease
            or not lease.get("handle")
            or not lease.get("tunnel_endpoint")
            or lease.get("state") == "deleted"
        ):
            return self._begin_failure(
                job,
                "external_adopted_lease_missing",
                "外部接管任务缺失有效租约，已停止并禁止重新开卡",
            )
        if not lease or not lease.get("handle"):
            return self._begin_failure(job, "gpu_lease_missing", "GPU lease is missing")
        try:
            status = self._provider(job).inspect(self._lease_handle(lease))
        except Exception as exc:
            return self._begin_failure(job, "gpu_runtime_inspect_failed", self._safe_error(exc))
        if status.get("allocation_failed"):
            if hasattr(self, "store") and lease.get("id"):
                if status.get("deleted") is True:
                    self._update(
                        "leases",
                        lease["id"],
                        {"allocation_reconciliation": "explicit_provider_refusal", "last_seen": self.clock()},
                        job.get("owner_id"),
                    )
                elif (
                    status.get("deleted") is False
                    and not status.get("operation_pending")
                    and not status.get("allocation_unknown")
                ):
                    self._record_confirmed_runtime_before_delete(job, lease, self._lease_handle(lease), status)
            return self._allocation_failed(
                job,
                ColabAllocationError(status.get("allocation_error_code"), status.get("allocation_failure_reason")),
            )
        if status.get("deleted"):
            return self._begin_failure(job, "gpu_runtime_missing", "GPU runtime disappeared")
        if (
            hasattr(self, "store")
            and lease.get("id")
            and self._provider_name(job) == "colab"
            and status.get("deleted") is False
            and not status.get("operation_pending")
            and not status.get("allocation_unknown")
        ):
            self._record_confirmed_runtime_before_delete(job, lease, self._lease_handle(lease), status)
        if status.get("ready"):
            reported = status.get("runtime_spec")
            if reported and job.get("requested_spec"):
                if is_reverse(job) or is_caption(job):
                    from .reverse_models import (
                        MODELS,
                        check_reverse_models_compute_eligibility,
                        reverse_job_model_keys,
                    )
                    from .specs import spec_key

                    if is_caption(job):
                        from .scheduler_caption import caption_job_model_keys

                        model_keys = caption_job_model_keys(job)
                    else:
                        model_keys = reverse_job_model_keys(job)
                    job_models = [MODELS[key] for key in model_keys]
                    if (
                        spec_key(reported) != spec_key(job["requested_spec"])
                        or not check_reverse_models_compute_eligibility(job_models, reported)[0]
                    ):
                        return self._begin_failure(job, "gpu_spec_mismatch", "实例实际规格无法执行所选反推/打标任务")
                elif self._spec_key({"key": reported.get("key", reported)}) != self._spec_key(job["requested_spec"]):
                    return self._begin_failure(job, "gpu_spec_mismatch", "实际分配规格与请求不匹配，已停止执行并释放实例")
                job = self._update("jobs", job["id"], {"runtime_spec_reported": reported}, job.get("owner_id"))
                if job.get("instance_id"):
                    self._update("instances", job["instance_id"], {"runtime_spec_reported": reported}, job["owner_id"])
                self._event(job, "preparing", "实际分配规格：" + str(reported), None)
            if self._provider_name(job) == "colab":
                lease_patch = {}
                if lease.get("allocation_confirmed") is not True:
                    lease_patch["allocation_confirmed"] = True
                if not lease.get("operation_done"):
                    lease_patch["operation_done"] = True
                if lease.get("last_create_error"):
                    lease_patch["last_create_error"] = None
                if lease.get("vm_allocated_at") is None:
                    lease_patch["vm_allocated_at"] = lease.get("create_started") or self.clock()
                if lease_patch:
                    self._update("leases", lease["id"], lease_patch, job["owner_id"])
            if job.get("instance_id"):
                inst_alloc = self._get("instances", job["instance_id"], job.get("owner_id"))
                if inst_alloc is not None and inst_alloc.get("vm_allocated_at") is None:
                    self._update(
                        "instances",
                        job["instance_id"],
                        {"vm_allocated_at": lease.get("vm_allocated_at") or lease.get("create_started") or self.clock()},
                        job.get("owner_id"),
                    )
            latest_job = self._get("jobs", job["id"], job.get("owner_id")) or job
            if (
                latest_job.get("cancel_requested")
                or latest_job.get("error_code") == "CU_BALANCE_FLOOR_REACHED"
                or latest_job.get("state") in {"cleaning_up", "cleanup_pending", "cancelled", "failed", "completed"}
            ):
                if latest_job.get("state") in {"cleaning_up", "cleanup_pending", "cancelled", "failed", "completed"}:
                    return latest_job
                return self._set_state(
                    latest_job,
                    "cleaning_up",
                    "任务已取消或触发熔断，停止推进至就绪",
                    cleanup_final_state="cancelled",
                    requested_outcome="cancelled",
                )
            job = self._mark_instance("mark_ready", job)
            job = self._update("jobs", job["id"], {"allocation_confirmed_ready": True}, job.get("owner_id"))
            if job.get("allocation_retry"):
                from . import allocation_retry

                job = allocation_retry.mark_succeeded(
                    self.store, job, now=self.clock(), actual_spec=reported or job.get("requested_spec")
                )
                # If a batch leader fell back to a different GPU spec, align waiting sibling jobs
                # in the same batch so they seamlessly reuse the leader's warm VM.
                if (
                    job.get("batch_id")
                    and job.get("requested_spec")
                    and job.get("requested_spec") != job.get("initial_requested_spec")
                ):
                    resolved_spec = job["requested_spec"]
                    resolved_key = resolved_spec.get("key", resolved_spec) if isinstance(resolved_spec, dict) else None
                    if isinstance(resolved_key, dict):
                        from .specs import (
                            check_requirements,
                            gpu_spec_order_settings,
                            is_below_workflow_default,
                        )

                        order = gpu_spec_order_settings(self.db_store, job["owner_id"])["ordered_specs"]
                        for sibling in self._list("jobs", job["owner_id"]):
                            if (
                                sibling["id"] == job["id"]
                                or sibling.get("batch_id") != job["batch_id"]
                                or sibling.get("state") not in {"queued", "validating", "waiting_for_capacity"}
                                or sibling.get("instance_id")
                            ):
                                continue
                            sib_snap = dict(sibling.get("snapshot") or {})
                            sib_manifest = sib_snap.get("manifest") or {}
                            try:
                                if sib_manifest:
                                    check_requirements(dict(sib_manifest), {"key": resolved_key})
                                    if is_below_workflow_default(sib_manifest, resolved_key, order):
                                        continue
                            except ValueError:
                                continue
                            sib_snap["runtime_compute_spec"] = dict(resolved_key)
                            self._update(
                                "jobs",
                                sibling["id"],
                                {
                                    "requested_spec": {"key": dict(resolved_key)},
                                    "snapshot": sib_snap,
                                    "unit_rate": job.get("unit_rate"),
                                },
                                job["owner_id"],
                            )
            else:
                from .instances import POOL_TRAINING, job_pool

                if job_pool(job) == POOL_TRAINING:
                    from . import allocation_retry

                    allocation_retry.sync_training_allocation_result(
                        self.store, job, actual_spec=reported or job.get("requested_spec")
                    )
            if job.get("recovery_plan_id") and job.get("instance_id"):
                from . import recovery

                recovery.on_successor_allocation_confirmed(
                    self.store, job["owner_id"], job["recovery_plan_id"], job["instance_id"], lease["id"], self.clock()
                )
            return self._set_state(job, "loading", "GPU runtime is ready")
        return job
