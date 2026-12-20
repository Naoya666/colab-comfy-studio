"""Shared low-dependency core mixin for Scheduler and WatchdogScheduler.

Extracting these store, lease, handle, and runtime-inspection helpers allows
the independent watchdog process to run orphan cleanup, Drive drain protection,
CU guard enforcement, and L3 recovery without eagerly importing training,
captioning, image-reversal, Pillow, FastAPI, Uvicorn, or AsyncSSH stacks.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Callable

from . import ccu
from .colab import GoogleColabProvider, runtime_status, tunnel_reconcile_ready_at
from .compute import ComputeError
from .google import GoogleError
from .hashing import digest

CAPTION_STAGE_TEXT = {
    "caption_prepare_runtime": "准备批量打标运行环境",
    "caption_download_model": "下载和校验打标模型",
    "caption_model_reuse": "复用打标模型缓存",
    "caption_free_memory": "释放显存并校验算力",
    "caption_load_model": "常驻加载打标模型",
    "caption_infer": "执行批量打标推理",
    "caption_draining": "确认末批打标结果落库",
}

TRAIN_STAGE_TEXT = {
    "allocate_gpu": "分配炼丹 GPU 实例",
    "prepare_env": "锁定安装 Fizgig 独立环境",
    "fetch_models": "预热单文件训练底模",
    "fetch_dataset": "同步冻结数据集并生成配置",
    "cache_features": "执行 Latent 与文本特征预缓存",
    "train_loop": "执行 LoRA 训练循环",
    "graceful_stopping": "写入早停信号并等待安全存盘同步",
    "finalize": "核验产物并收尾",
    "native_ready": "原生 Fizgig 工作台已就绪",
    "training": "原生 Fizgig 正在执行训练",
    "draining": "正在同步产物并优雅关闭原生 Fizgig",
}


def is_reverse(job: dict[str, Any] | None) -> bool:
    return bool(isinstance(job, dict) and job.get("job_kind") == "image_reverse")


def borrowed_native(job: dict[str, Any] | None) -> bool:
    return is_reverse(job) and job.get("cu_accounting_mode") == "native_session_reference"


def is_caption(job: dict[str, Any] | None) -> bool:
    return bool(isinstance(job, dict) and job.get("job_kind") == "dataset_caption")


def borrowed_native_caption(job: dict[str, Any] | None) -> bool:
    return is_caption(job) and job.get("cu_accounting_mode") == "native_session_reference"


def is_lora_train(job: dict[str, Any] | None) -> bool:
    if not isinstance(job, dict):
        return False
    snap = job.get("snapshot") if isinstance(job.get("snapshot"), dict) else {}
    return bool(
        job.get("job_kind") == "lora_train"
        or job.get("workflow_key") == "tool/lora-train"
        or job.get("lora_train") is True
        or snap.get("lora_train") is True
    )


def is_fizgig_native(job: dict[str, Any] | None) -> bool:
    if not isinstance(job, dict):
        return False
    snap = job.get("snapshot") if isinstance(job.get("snapshot"), dict) else {}
    return bool(
        job.get("job_kind") == "fizgig_native"
        or job.get("workflow_key") == "tool/fizgig-native"
        or job.get("fizgig_native") is True
        or snap.get("fizgig_native") is True
    )


def is_training_job(job: dict[str, Any] | None) -> bool:
    return is_lora_train(job) or is_fizgig_native(job)


def lease_identity(lease: dict) -> tuple:
    """Stable identity tuple for a bound runtime lease (mirrors native._lease_identity)."""
    return tuple(
        lease.get(k)
        for k in (
            "id",
            "provider",
            "owner_id",
            "owner_job_id",
            "current_job_id",
            "instance_id",
            "account_id",
            "runtime_id",
            "request_id",
            "handle",
            "tunnel_endpoint",
            "tunnel_nbh",
            "native_connection_mode",
            "domain_generation",
            "native_bootstrap_job_id",
        )
    )


def _is_reverse_job(job: dict | None) -> bool:
    return bool(isinstance(job, dict) and job.get("job_kind") == "image_reverse")


def _is_caption_job(job: dict | None) -> bool:
    return bool(isinstance(job, dict) and job.get("job_kind") == "dataset_caption")


def _is_borrowed_native_job(job: dict | None) -> bool:
    return (_is_reverse_job(job) or _is_caption_job(job)) and (job or {}).get(
        "cu_accounting_mode"
    ) == "native_session_reference"


class SchedulerCoreMixin:
    """Core store/lease/provider/runtime-inspection methods shared by Scheduler and WatchdogScheduler."""

    def _factory(self, factory: Callable, job: dict):
        """Injected adapters take ``job`` and optionally the base Store."""
        import inspect

        parameters = inspect.signature(factory).parameters.values()
        positional = [p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        if any(p.kind == p.VAR_POSITIONAL for p in parameters) or len(positional) >= 2:
            return factory(job, self.db_store)
        return factory(job)

    def _provider(self, job: dict):
        return self._factory(self.provider_factory, job)

    def _list(self, kind: str, owner_id: str | None = None) -> list[dict]:
        return list(self.store.list(kind, owner_id=owner_id))

    def _list_by_states(
        self, kind: str, states, owner_id: str | None = None, *, exclude: bool = False, order_asc: bool = False
    ) -> list[dict]:
        if hasattr(self.store, "list_by_states"):
            return list(
                self.store.list_by_states(kind, states, owner_id=owner_id, exclude=exclude, order_asc=order_asc)
            )
        rows = self._list(kind, owner_id)
        if order_asc:
            rows = list(reversed(rows))
        wanted = set(states)
        if exclude:
            return [row for row in rows if row.get("state") not in wanted]
        return [row for row in rows if row.get("state") in wanted]

    def _get(self, kind: str, record_id: str, owner_id: str | None = None) -> dict | None:
        return self.store.get(kind, record_id, owner_id=owner_id)

    def _create(self, kind: str, owner_id: str, data: dict, record_id: str | None = None) -> dict:
        return self.store.create(kind, owner_id, data, record_id=record_id)

    def _update(self, kind: str, record_id: str, patch: dict, owner_id: str | None = None) -> dict:
        return self.store.update(kind, record_id, patch, owner_id=owner_id)

    def _event(self, job: dict, state: str, message: str, progress: float | None = None) -> None:
        self.store.event(job["id"], job.get("owner_id"), state, message, progress)

    def _provider_name(self, job: dict) -> str:
        return job.get("provider") or (job.get("execution_policy") or {}).get("provider", "mock")

    def _leases_for(self, owner_id: str | None = None, *, active_only: bool = False) -> list[dict]:
        if active_only:
            return self._list_by_states("leases", ("deleted",), owner_id, exclude=True)
        return self._list("leases", owner_id)

    @staticmethod
    def _lease_blocks(lease: dict) -> bool:
        return lease.get("state") in {
            "creating",
            "active",
            "busy",
            "idle",
            "cleanup_pending",
            "quarantined",
            "releasing",
            "deleting",
        }

    def _lease(self, job: dict) -> dict | None:
        if job.get("lease_id"):
            lease = self._get("leases", job["lease_id"], job.get("owner_id"))
            if _is_borrowed_native_job(job):
                return lease
            return lease if lease and lease.get("owner_job_id") == job["id"] else None
        attempt_id = job.get("attempt_id")
        exclude_deleted = bool(job.get("attempt_retry_keys") or attempt_id)
        if hasattr(self.store, "find_lease_for_job"):
            return self.store.find_lease_for_job(
                job.get("owner_id"),
                job["id"],
                exclude_deleted=exclude_deleted,
                attempt_id=attempt_id,
            )
        return next(
            (
                x
                for x in self._leases_for(job.get("owner_id"))
                if x.get("owner_job_id") == job["id"]
                and not (exclude_deleted and x.get("state") == "deleted")
                and (not attempt_id or x.get("attempt_id") == attempt_id)
            ),
            None,
        )

    @staticmethod
    def _safe_error(exc: Exception) -> str:
        """Expose only messages from deliberately safe adapter exception classes."""
        safe_types: tuple[type[BaseException], ...] = (ComputeError, GoogleError)
        mcp_mod = sys.modules.get("app.gpu.mcp")
        mcp_err = getattr(mcp_mod, "MCPError", None) if mcp_mod is not None else None
        if isinstance(mcp_err, type) and issubclass(mcp_err, BaseException):
            safe_types = (*safe_types, mcp_err)
        if not isinstance(exc, safe_types):
            logging.getLogger(__name__).warning("unexpected GPU error: %s: %s", type(exc).__name__, str(exc)[:300])
            return f"GPU operation failed ({type(exc).__name__})"
        message = str(exc).replace("token", "[redacted]").replace("secret", "[redacted]")
        return message[:1400] or "GPU operation failed"

    @staticmethod
    def _runtime_id(provider: str, runtime_id: str) -> str:
        if provider == "colab":
            return f"runtimes/{runtime_id}"
        return f"mock-runtime-{runtime_id}"

    def _lease_handle(self, lease: dict) -> dict | None:
        """The lease's runtime handle, always owned by the lease's current owner job.

        Lease reuse (handoff / idle attach) moves owner_job_id; providers verify the handle against it,
        so a handle that still names an earlier job is re-owned (and persisted) before any provider call.
        """
        handle = lease.get("handle")
        owner = lease.get("owner_job_id")
        if not isinstance(handle, dict) or not isinstance(owner, str):
            return handle
        if handle.get("job_id") == owner and handle.get("owner_job_id") == owner:
            return handle
        fixed = {**handle, "job_id": owner, "owner_job_id": owner}
        self._update("leases", lease["id"], {"handle": fixed}, lease.get("owner_id"))
        return fixed

    def _intent_handle(self, job: dict, lease: dict) -> dict | None:
        """Build only a lease-owned handle; never infer a platform runtime name."""
        runtime_id = lease.get("runtime_id")
        if not (
            isinstance(runtime_id, str)
            and lease.get("owner_job_id") == job.get("id")
            and isinstance(lease.get("request_id"), str)
            and lease.get("request_id")
        ):
            return None
        handle = {
            "runtime_name": self._runtime_id(self._provider_name(job), runtime_id),
            "runtime_id": runtime_id,
            "request_id": lease["request_id"],
            "job_id": job["id"],
            "owner_job_id": job["id"],
            "owner_id": job.get("owner_id"),
            "intent": "gpu-studio",
        }
        if lease.get("operation_name"):
            handle["operation_name"] = lease["operation_name"]
        if self._provider_name(job) == "mock":
            handle["mock"] = True
        return handle

    def _record_confirmed_runtime_before_delete(
        self,
        job: dict,
        lease: dict,
        handle: dict,
        status: dict | None = None,
    ) -> dict:
        """Persist provider evidence and open a CU session once cleanup confirms a remote runtime exists."""
        owner_id = lease.get("owner_id") or job.get("owner_id")
        fresh_lease = self._get("leases", lease["id"], owner_id) or lease
        if fresh_lease.get("provider") != "colab":
            return fresh_lease
        if fresh_lease.get("allocation_reconciliation") in ccu.UNALLOCATED_RECONCILIATION_MARKERS:
            return fresh_lease
        if isinstance(status, dict) and (
            status.get("deleted") is True
            or status.get("allocation_unknown")
            or status.get("operation_pending")
        ):
            return fresh_lease
        confirmed_handle = dict(fresh_lease.get("handle") or handle)
        if (isinstance(status, dict) and status.get("ready") is True) or fresh_lease.get("tunnel_endpoint"):
            confirmed_handle["ready"] = True
        patch: dict[str, Any] = {"last_seen": self.clock()}
        if not fresh_lease.get("handle") or confirmed_handle != fresh_lease.get("handle"):
            patch["handle"] = confirmed_handle
        if (isinstance(status, dict) and status.get("ready") is True) or fresh_lease.get("tunnel_endpoint"):
            if fresh_lease.get("allocation_confirmed") is not True:
                patch["allocation_confirmed"] = True
            if not fresh_lease.get("operation_done"):
                patch["operation_done"] = True
        elif isinstance(status, dict) and status.get("deleted") is False:
            if not fresh_lease.get("operation_done"):
                patch["operation_done"] = True
        updated_lease = self._update("leases", lease["id"], patch, owner_id)
        real_job = self._get("jobs", updated_lease.get("owner_job_id") or job.get("id"), owner_id) or job
        ccu.open_instance_session(
            self.store,
            real_job,
            updated_lease,
            updated_lease.get("create_started") or real_job.get("started_epoch") or self.clock(),
        )
        return updated_lease

    @staticmethod
    def _tunnel_reconcile_ready_at(lease: dict | None) -> float | None:
        ready_at = tunnel_reconcile_ready_at(lease, require_nbh=True)
        return (ready_at + 0.5) if ready_at is not None else None

    def _cleanup_retry_next_epoch(self, lease: dict | None, attempts: int) -> tuple[float, bool]:
        now = self.clock()
        ready_at = self._tunnel_reconcile_ready_at(lease)
        if ready_at is not None and now < ready_at:
            return ready_at, True
        delay = min(
            self.config.cleanup_retry_max_seconds,
            self.config.cleanup_retry_base_seconds * (2 ** max(0, attempts - 1)),
        )
        return now + delay, False

    def _expired(self, job: dict) -> bool:
        if (
            (_is_reverse_job(job) or _is_caption_job(job))
            and job.get("state") in {"queued", "validating", "waiting_for_capacity"}
            and self.clock() >= float(job.get("reverse_queue_deadline") or float("inf"))
        ):
            return True
        lease = self._lease(job)
        deadline = (
            None
            if _is_borrowed_native_job(job)
            else job.get("deadline_epoch") or (lease or {}).get("deadline_epoch")
        )
        return any(
            value is not None and self.clock() > float(value)
            for value in (deadline, job.get("task_deadline_epoch"))
        )

    def _close_cu_session(self, owner, instance_id, ended_at, reason):
        ccu.close_instance_session(self.store, owner, instance_id, ended_at, reason)

    def _inspect_runtime(self, lease: dict, claim_token: str | None = None) -> str | None:
        """Check a bound runtime independently of Comfy, retention and idle deadlines."""
        from .credential_lifecycle import handle_lease_auth_failure

        if handle_lease_auth_failure(self.store, lease, self.clock(), claim_token=claim_token):
            return "stale"

        if (
            lease.get("provider") != "colab"
            or lease.get("state") not in {"active", "idle", "releasing", "cleanup_pending"}
            or not all(
                lease.get(key)
                for key in ("account_id", "instance_id", "owner_job_id", "runtime_id", "request_id")
            )
            or not isinstance(lease.get("handle"), dict)
            or lease.get("cleanup_claim_token")
        ):
            return None
        # A CLI intent without an endpoint must go through cleanup's exact
        # notebook lookup before it can use bound-runtime inspection.
        if lease.get("tunnel_nbh") and not lease.get("tunnel_endpoint"):
            return None
        owner = lease["owner_id"]
        instance = self._get("instances", lease["instance_id"], owner)
        if (
            not instance
            or instance.get("state") == "deleted"
            or instance.get("lease_id") != lease["id"]
            or instance.get("account_id") != lease["account_id"]
            or instance.get("current_job_id") not in {None, lease["owner_job_id"]}
            or instance.get("cleanup_claim_token")
        ):
            return None
        identity = digest(lease_identity(lease))
        instance_version = instance.get("version", 0)
        check = lease.get("provider_runtime_check") or {}
        now = float(self.clock())
        hint_at = float(lease.get("provider_runtime_check_hint_at") or 0.0)
        checked_at_prev = float(check.get("checked_at") or 0.0)
        hint_due = hint_at > checked_at_prev and (now - checked_at_prev) >= 10.0
        if (
            check.get("identity") == identity
            and check.get("instance_version") == instance_version
            and now < float(check.get("next_check_at") or 0)
            and not hint_due
        ):
            return check["status"]
        job_id = lease["owner_job_id"]
        job_snapshot = self._get("jobs", job_id, owner) or {}
        if (
            job_snapshot.get("claim_token") not in {None, claim_token}
            and float(job_snapshot.get("claim_until") or 0) > now
        ):
            return "stale"
        handle = {
            **lease["handle"],
            "job_id": job_id,
            "owner_job_id": job_id,
            "inspection_lease_id": lease["id"],
        }
        try:
            provider = self._provider({
                "id": job_id,
                "owner_id": owner,
                "provider": "colab",
                "account_id": lease["account_id"],
            })
            try:
                status = runtime_status(provider.inspect(handle))
            finally:
                if isinstance(provider, GoogleColabProvider):
                    provider.close()
        except Exception:
            if handle_lease_auth_failure(self.store, lease, self.clock(), claim_token=claim_token):
                return "stale"
            # Transport, authentication and provider errors carry no deletion evidence.
            status = "unknown"
        if status == "missing":
            from . import recovery
            from .instances import POOL_NATIVE, instance_pool_of

            cfg = recovery.RecoveryConfig.from_env()
            pool = instance_pool_of(instance)
            voluntary_drain = bool(
                instance.get("native_draining")
                or (lease.get("native_draining") and not lease.get("native_remote_deleted_verified_at"))
            )
            is_l3_candidate = (
                cfg.enabled
                and instance.get("runtime_origin") != "external_adopted"
                and lease.get("runtime_origin") != "external_adopted"
                and not instance.get("auth_lost_at")
                and not instance.get("native_bootstrap_failed")
                and pool == POOL_NATIVE
                and not instance.get("manual_stop_requested")
                and not instance.get("force_stop")
                and not lease.get("force_stop")
                and not instance.get("fuse_forced_stop")
                and not voluntary_drain
            )
            if is_l3_candidate:
                first_seen = check.get("missing_first_seen_at") if check.get("identity") == identity else None
                if first_seen is None or (now - float(first_seen)) < 5.0:
                    status = "missing_pending"
                elif pool == POOL_NATIVE and lease.get("native_ready"):
                    from .native import native_proxy_healthy

                    if native_proxy_healthy(self.store, owner):
                        status = "unknown"
        import inspect as _inspect

        apply_fn = getattr(self.instance_service, "apply_runtime_inspection", None)
        kwargs: dict[str, Any] = {}
        if apply_fn is not None and "process_started_at" in _inspect.signature(apply_fn).parameters:
            kwargs["process_started_at"] = getattr(self, "_started_at", None)
        if not self._instance_call(
            "apply_runtime_inspection",
            lease,
            instance_version,
            job_snapshot,
            identity,
            status,
            self.clock(),
            claim_token,
            **kwargs,
        ):
            return "stale"
        if status == "missing":
            if _is_reverse_job(job_snapshot):
                from . import allocation_retry

                now_check = self.clock()
                final_state = (
                    job_snapshot.get("cleanup_final_state")
                    or job_snapshot.get("requested_outcome")
                    or "failed"
                )
                queue_deadline = job_snapshot.get("reverse_queue_deadline")
                not_expired = queue_deadline is None or float(queue_deadline) > now_check
                err_code = job_snapshot.get("error_code")
                err_msg = job_snapshot.get("error_message")
                err_details = job_snapshot.get("error_details")
                retryable_err = True
                if err_code is not None or err_msg is not None or err_details is not None:
                    err_kind = allocation_retry.classify_allocation_error(err_code, err_msg, err_details)
                    if err_kind == "global_fatal" or (
                        err_kind == "account_fatal" and not allocation_retry.is_auto_account_job(job_snapshot)
                    ):
                        retryable_err = False
                keep_for_retry = bool(
                    final_state == "failed"
                    and not_expired
                    and retryable_err
                    and not _is_borrowed_native_job(job_snapshot)
                    and not job_snapshot.get("recovery_plan_id")
                    and allocation_retry.is_retry_eligible_job(job_snapshot)
                )
                if not keep_for_retry:
                    self._reverse_delete_input(job_snapshot)
            borrowed_job_id = lease.get("reverse_borrow_job_id")
            if borrowed_job_id:
                reverse_job = self._get("jobs", borrowed_job_id, owner)
                if reverse_job:
                    self._reverse_delete_input(reverse_job)
        return status

    def _release_claim(self, job_id: str, token: str | None, owner_id: str | None = None) -> None:
        if not token:
            return
        current = self._get("jobs", job_id, owner_id)
        if current and current.get("claim_token") == token:
            self._update("jobs", job_id, {"claim_token": None, "claim_until": None}, owner_id)
