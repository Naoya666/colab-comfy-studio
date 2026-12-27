"""Compute contracts and deterministic local doubles for GPU Studio."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Protocol


class ComputeError(RuntimeError):
    """Safe, user-facing compute failure."""


class ProviderUnavailable(ComputeError):
    """The provider is disabled or not configured."""


class ComputeProvider(Protocol):
    def list_specs(self) -> list[dict]: ...
    def create(self, spec: dict, request_id: str, job_id: str, runtime_id: str) -> dict: ...
    def inspect(self, handle: dict) -> dict: ...
    def delete(self, handle: dict) -> bool: ...


class GPUExecutor(Protocol):
    def start(self, handle: dict, job: dict, execution_id: str) -> dict: ...
    def poll(self, handle: dict, job: dict) -> dict: ...


@dataclass(frozen=True)
class GpuConfig:
    enabled: bool = True
    real_enabled: bool = False
    max_runtime_minutes: int = 30
    unit_rate: float | None = None
    # Legacy constructor arguments. CU enforcement reads the owner's persisted settings.
    daily_units: float = 10.0
    monthly_units: float = 100.0
    max_job_units: float = 5.0
    create_retries: int = 2
    create_timeout_seconds: float = 60.0
    cleanup_retry_base_seconds: float = 2.0
    cleanup_retry_max_seconds: float = 300.0
    claim_ttl_seconds: float = 120.0
    # Trusted executor plugins are administrator-only and fail closed unless
    # explicitly enabled with an exact module:entrypoint@version allowlist.
    trusted_executor_enabled: bool = False
    trusted_executor_type: str = "trusted"
    trusted_executor_module: str = ""
    trusted_executor_entrypoint: str = ""
    trusted_executor_version: str = ""
    trusted_executor_allowlist: tuple[str, ...] = ()
    trusted_executor_cache_namespace: str = "trusted"

    @staticmethod
    def _bool(name: str, default: bool) -> bool:
        value = os.getenv(name)
        return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _number(name: str, default: float) -> float:
        value = os.getenv(name)
        if value is None or not value.strip():
            return default
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f"{name} must be numeric") from exc

    @classmethod
    def from_env(cls) -> "GpuConfig":
        retries = int(cls._number("GPU_CREATE_RETRIES", 2))
        if retries < 0:
            raise ValueError("GPU create retries must be non-negative")
        try:
            rate = float(os.getenv("GPU_UNIT_RATE") or 0)
        except ValueError:
            rate = 0
        unit_rate = rate if math.isfinite(rate) and rate > 0 else None
        trusted_allowlist = tuple(
            item.strip()
            for item in os.getenv("GPU_TRUSTED_EXECUTOR_ALLOWLIST", "").split(",")
            if item.strip()
        )
        return cls(
            enabled=cls._bool("GPU_ENABLED", True),
            real_enabled=False if os.getenv("STUDIO_OFFLINE_TEST") == "1" else cls._bool("GPU_REAL_ENABLED", False),
            unit_rate=unit_rate,
            create_retries=retries,
            create_timeout_seconds=max(15.0, cls._number("GPU_CREATE_TIMEOUT_SECONDS", 60.0)),
            cleanup_retry_base_seconds=max(0.0, cls._number("GPU_CLEANUP_RETRY_BASE_SECONDS", 2)),
            cleanup_retry_max_seconds=max(0.0, cls._number("GPU_CLEANUP_RETRY_MAX_SECONDS", 300)),
            claim_ttl_seconds=max(1.0, cls._number("GPU_CLAIM_TTL_SECONDS", 120)),
            trusted_executor_enabled=cls._bool("GPU_TRUSTED_EXECUTOR_ENABLED", False),
            trusted_executor_type=os.getenv("GPU_TRUSTED_EXECUTOR_TYPE", "trusted").strip(),
            trusted_executor_module=os.getenv("GPU_TRUSTED_EXECUTOR_MODULE", "").strip(),
            trusted_executor_entrypoint=os.getenv("GPU_TRUSTED_EXECUTOR_ENTRYPOINT", "").strip(),
            trusted_executor_version=os.getenv("GPU_TRUSTED_EXECUTOR_VERSION", "").strip(),
            trusted_executor_allowlist=trusted_allowlist,
            trusted_executor_cache_namespace=os.getenv("GPU_TRUSTED_EXECUTOR_CACHE_NAMESPACE", "trusted").strip(),
        )


class MockColabProvider:
    """Explicit fake provider. It never makes network calls."""

    is_mock = True
    _runtimes: dict[str, dict] = {}
    _deleted: set[str] = set()
    _tombstones: dict[str,dict] = {}

    def __init__(
        self,
        *,
        fail_create_times: int = 0,
        fail_delete_times: int = 0,
        create_error: Exception | None = None,
        faults: dict | None = None,
    ):
        faults = faults or {}
        self.fail_create_times = int(faults.get("create", fail_create_times))
        self.fail_delete_times = int(faults.get("delete", fail_delete_times))
        self.create_error = create_error or ComputeError("mock provider create failure")
        self.create_calls = self.inspect_calls = self.delete_calls = 0
        # These registries intentionally live at module/class scope: the
        # default factory may construct a fresh adapter on every short tick.
        # A handle, not an adapter instance, is the source of truth for mock
        # recovery just as a provider API would be after process restart.
        self.deleted = []
        self.handles = self._runtimes

    def list_specs(self) -> list[dict]:
        return [{"name": "mock-colab", "provider": "mock", "simulated": True}]

    def create(self, spec: dict, request_id: str, job_id: str, runtime_id: str) -> dict:
        self.create_calls += 1
        if self.create_calls <= self.fail_create_times:
            raise self.create_error
        name = f"mock-runtime-{runtime_id}"
        handle = {
            "runtime_name": name,
            "operation_name": f"mock-op-{request_id}",
            "ready": True,
            "deleted": False,
            "mock": True,
            "runtime_id": runtime_id,
            "request_id": request_id,
            "job_id": job_id,
        }
        self._runtimes[name] = handle
        self._deleted.discard(name)
        return dict(handle)

    def _verify_handle(self, handle):
        name=handle.get('runtime_name','')
        record=self._runtimes.get(name) or self._tombstones.get(name)
        if not record or not handle.get('mock') or any(handle.get(key)!=record.get(key) for key in ('runtime_id','request_id','owner_id')):
            raise ComputeError('mock runtime handle identity mismatch')
        return record

    def recover_handle(self, handle):
        record=self._runtimes.get(handle.get('runtime_name')) or self._tombstones.get(handle.get('runtime_name'))
        if record is None and handle.get('mock') is True and handle.get('owner_id') and handle.get('request_id') and handle.get('runtime_id') and handle.get('runtime_name') == f"mock-runtime-{handle['runtime_id']}":
            # The lease is persisted; the simulated provider registry is not.
            record = dict(handle)
            self._runtimes[handle['runtime_name']] = record
        if not record or any(record.get(key)!=handle.get(key) for key in ('runtime_id','request_id')):
            raise ComputeError('mock recovery identity mismatch')
        if record.get('owner_id') not in {None,handle.get('owner_id')}:
            raise ComputeError('mock recovery owner identity mismatch')
        record['owner_id']=handle.get('owner_id')
        recovered=dict(record)
        for key in ('job_id','owner_job_id'):  # job ownership comes from the lease-owned handle, not the create-time record
            if key in handle:
                recovered[key]=handle[key]
        return recovered

    def bind_owner(self, handle, owner_id):
        record=self._verify_handle(handle)
        if record.get('owner_id') not in {None,owner_id}:
            raise ComputeError('mock runtime owner identity mismatch')
        record['owner_id']=owner_id
        return dict(record)

    def inspect(self, handle: dict) -> dict:
        self.inspect_calls += 1
        self._verify_handle(handle)
        name = handle.get("runtime_name")
        if name in self._deleted or name not in self._runtimes:
            return {"ready": False, "deleted": True, "runtime_name": name, "mock": True}
        return {**self._runtimes[name], "ready": True, "deleted": False}

    def delete(self, handle: dict) -> bool:
        self._verify_handle(handle)
        self.delete_calls += 1
        if self.delete_calls <= self.fail_delete_times:
            return False
        name = handle.get("runtime_name", "")
        if not handle.get("mock") or not name.startswith("mock-runtime-"):
            raise ComputeError("refusing to delete an unverified runtime")
        if name not in self._deleted:
            self._deleted.add(name)
            self.deleted.append(name)
        record=self._runtimes.pop(name, None)
        if record:
            self._tombstones[name]=record
        from .mock_sessions import MockWorkerSessions
        MockWorkerSessions.close(name)
        return True


class MockGPUExecutor:
    """Deterministic executor; execution IDs make start idempotent across restart."""

    is_mock = True
    _executions: dict[str, dict] = {}

    def __init__(
        self,
        *,
        polls_before_complete: int = 0,
        fail_on_start: bool = False,
        fail_on_poll: bool = False,
        output: bytes | None = None,
        faults: dict | None = None,
    ):
        faults = faults or {}
        self.polls_before_complete = int(faults.get("polls_before_complete", polls_before_complete))
        self.fail_on_start = bool(faults.get("start", fail_on_start))
        self.fail_on_poll = bool(faults.get("poll", fail_on_poll))
        # Valid 1x1 PNG so the independent asset validator accepts the mock
        # artifact; the metadata and filename also visibly identify MOCK.
        self.output = output or __import__("base64").b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        self.started: list[str] = []
        self.start_calls = self.poll_calls = 0
        self.outputs: list[dict] = []
        self.max_concurrent = 0
        self._active = 0

    def start(self, handle: dict, job: dict, execution_id: str) -> dict:
        self.start_calls += 1
        if execution_id in self._executions:
            previous=self._executions[execution_id]
            if previous.get('owner_id')!=job.get('owner_id') or previous.get('runtime')!=handle.get('runtime_name'):
                raise ComputeError('mock execution owner or runtime mismatch')
            if previous.get('signature')!=job.get('compatibility_signature'):
                raise ComputeError('mock execution compatibility signature mismatch')
            return {"execution_id": execution_id, "idempotent": True}
        if self.fail_on_start:
            raise ComputeError("mock executor start failure")
        from .mock_sessions import MockWorkerSessions
        session = MockWorkerSessions.start(handle.get('runtime_name'), job.get('owner_id'),
                                           job.get('compatibility_signature'), execution_id)
        self._executions[execution_id] = {
            "signature": job.get('compatibility_signature'),
            "worker_session_id": session['id'],
            "restore_skipped": bool(session['restore_skipped'].get(execution_id)),
            "runtime": handle.get('runtime_name'),
            "owner_id": job.get('owner_id'),
            "remaining": self.polls_before_complete,
            "failed": False,
            "output": self.output,
        }
        self.started.append(execution_id)
        self._active += 1
        self.max_concurrent = max(self.max_concurrent, self._active)
        return {"execution_id": execution_id, "mock": True}

    def start_reverse(self, handle, job, execution_id, image_bytes, drive_cache=None):
        if not image_bytes:
            raise ComputeError("mock reverse image is empty")
        return self.start(handle, job, execution_id)

    def cancel_reverse_execution(self, handle, job, execution_id):
        from .mock_sessions import MockWorkerSessions

        state = self._executions.get(execution_id)
        if state is not None and state["owner_id"] == job["owner_id"] and state["runtime"] == handle.get("runtime_name"):
            MockWorkerSessions.finish(state["runtime"], state["owner_id"], execution_id)
            self._active = max(0, self._active - 1)
        return {"execution_id": execution_id, "process_exited": True, "input_cleaned": True}

    def start_caption(self, handle, job, execution_id, payload, *, secrets=None):
        res = self.start(handle, job, execution_id)
        state = self._executions[execution_id]
        items = list(payload.get("items") or [])
        engine = str(payload.get("engine") or "wd14-swinv2-v3")
        trigger = str(payload.get("trigger_word") or "").strip()
        prepend = bool(payload.get("prepend_trigger", False))
        from .caption_batch_worker import format_anima_dual_caption, format_single_caption

        results = []
        for idx, item in enumerate(items, start=1):
            iid = str(item.get("item_id") or "")
            fname = str(item.get("filename") or iid)
            if engine == "anima-dual":
                wd14 = f"1girl, solo, {fname.rsplit('.', 1)[0]}"
                vlm = f"A detailed illustration featuring {fname.rsplit('.', 1)[0]} in soft lighting."
                cap = format_anima_dual_caption(trigger, wd14, vlm)
                results.append({"seq": idx, "item_id": iid, "caption": cap, "wd14_tags": wd14, "vlm_caption": vlm, "error": None})
            elif engine.startswith("wd14"):
                wd14 = f"1girl, solo, tag_{idx}"
                cap = format_single_caption(trigger, wd14, prepend_trigger=prepend)
                results.append({"seq": idx, "item_id": iid, "caption": cap, "wd14_tags": wd14, "vlm_caption": None, "error": None})
            else:
                vlm = f"Mock VLM caption #{idx} for {fname}."
                cap = format_single_caption(trigger, vlm, prepend_trigger=prepend)
                results.append({"seq": idx, "item_id": iid, "caption": cap, "wd14_tags": None, "vlm_caption": vlm, "error": None})

        state["caption"] = {
            "payload": payload,
            "secrets": secrets or {},
            "all_results": results,
            "produced": 0,
            "acked_seq": 0,
            "finish_received": False,
            "exit_delay_polls": int(getattr(self, "caption_exit_delay_polls", 0)),
            "batch_step": max(1, int(getattr(self, "caption_batch_step", 2))),
            "fail_after_seq": getattr(self, "caption_fail_after_seq", None),
            "refreshed_tokens": [],
            "tail_log": [f"[mock] started {engine} for {len(items)} items"],
        }
        return res

    def poll_caption(
        self,
        handle,
        job,
        *,
        after_seq: int = 0,
        acked_seq: int | None = None,
        finish: bool = False,
        refreshed_drive_token: str | None = None,
    ):
        self.poll_calls += 1
        execution_id = job.get("execution_id")
        state = self._executions.get(execution_id)
        if state is None:
            raise ComputeError("mock execution is not recoverable")
        if state.get("owner_id") != job.get("owner_id") or state.get("runtime") != handle.get("runtime_name"):
            raise ComputeError("mock execution owner or runtime mismatch")
        from .mock_sessions import MockWorkerSessions

        MockWorkerSessions.validate_poll(state["runtime"], state["owner_id"], execution_id)
        cap = state["caption"]
        if acked_seq is not None:
            cap["acked_seq"] = max(cap["acked_seq"], int(acked_seq))
        if refreshed_drive_token:
            cap["refreshed_tokens"].append(refreshed_drive_token)
        if finish:
            cap["finish_received"] = True

        all_res = cap["all_results"]
        total = len(all_res)
        fail_after = cap["fail_after_seq"]
        if cap["produced"] < total and not state["failed"]:
            cap["produced"] = min(total, cap["produced"] + cap["batch_step"])
            cap["tail_log"].append(f"[mock] produced {cap['produced']}/{total}")
            if fail_after is not None and cap["produced"] >= int(fail_after):
                cap["produced"] = int(fail_after)
                state["failed"] = True

        available = [r for r in all_res[: cap["produced"]] if r["seq"] > int(after_seq or 0)]
        page_limit = int(getattr(self, "caption_page_limit", 50))
        batch = available[:page_limit]
        has_more = len(available) > len(batch)

        if state["failed"] or self.fail_on_poll:
            MockWorkerSessions.finish(state["runtime"], state["owner_id"], execution_id)
            self._active = max(0, self._active - 1)
            return {
                "execution_id": execution_id,
                "state": "failed",
                "error_code": "caption_worker_failed",
                "error_message": "mock caption worker crashed",
                "stage": "caption_infer",
                "final_seq": cap["produced"],
                "pending_results": batch,
                "has_more_results": has_more,
                "tail_log": list(cap["tail_log"][-100:]),
                "process_exited": True,
                "input_cleaned": True,
            }

        done_producing = cap["produced"] >= total
        final_seq = total if done_producing else None
        process_exited = False
        input_cleaned = False
        remote_state = "running"
        if done_producing:
            remote_state = "draining"
            if cap["finish_received"] and cap["acked_seq"] >= total:
                if cap["exit_delay_polls"] > 0:
                    cap["exit_delay_polls"] -= 1
                else:
                    process_exited = True
                    input_cleaned = True
                    remote_state = "completed"
                    MockWorkerSessions.finish(state["runtime"], state["owner_id"], execution_id)
                    self._active = max(0, self._active - 1)
        return {
            "execution_id": execution_id,
            "state": remote_state,
            "stage": "caption_draining" if done_producing else "caption_infer",
            "stage_progress": round(cap["produced"] / max(1, total) * 100.0, 1),
            "stage_detail": f"模拟打标进度：{cap['produced']}/{total}",
            "final_seq": final_seq,
            "pending_results": batch,
            "has_more_results": has_more,
            "tail_log": list(cap["tail_log"][-100:]),
            "process_exited": process_exited,
            "input_cleaned": input_cleaned,
            "cached_reverse_models": list((job.get("caption_request") or {}).get("model_keys") or []),
        }

    def cancel_caption_execution(self, handle, job, execution_id):
        from .mock_sessions import MockWorkerSessions

        if getattr(self, "caption_cancel_block_once", False):
            self.caption_cancel_block_once = False
            return {"execution_id": execution_id, "process_exited": False, "input_cleaned": False}
        state = self._executions.get(execution_id)
        if state is not None and state["owner_id"] == job["owner_id"] and state["runtime"] == handle.get("runtime_name"):
            MockWorkerSessions.finish(state["runtime"], state["owner_id"], execution_id)
            self._active = max(0, self._active - 1)
        return {"execution_id": execution_id, "process_exited": True, "input_cleaned": True}

    def start_training(self, handle, job, execution_id, payload, *, secrets=None):
        import hashlib

        from .mock_sessions import MockWorkerSessions

        runtime_name = handle.get("runtime_name")
        if runtime_name:
            for prev_eid, prev_st in list(self._executions.items()):
                if (
                    prev_eid != execution_id
                    and prev_st.get("runtime") == runtime_name
                    and prev_st.get("owner_id") == job.get("owner_id")
                    and (prev_st.get("training") or {}).get("mode") == "native_webui"
                ):
                    MockWorkerSessions.finish(runtime_name, prev_st["owner_id"], prev_eid)
                    self._active = max(0, self._active - 1)

        res = self.start(handle, job, execution_id)
        state = self._executions[execution_id]
        mode = str(payload.get("mode") or "headless")
        profile = dict(getattr(self, "mock_train_profile", None) or {})
        total_epochs = int(profile.get("total_epochs") or (payload.get("config") or {}).get("max_train_epochs") or 4)
        steps_per_epoch = int(profile.get("steps_per_epoch") or 4)
        run_name = str(payload.get("run_name") or "mock_lora")
        ckpt_sha = hashlib.sha256(f"mock-ckpt-{execution_id}".encode()).hexdigest()
        state_sha = hashlib.sha256(f"mock-state-{execution_id}".encode()).hexdigest()

        default_pubkeys = profile.get("ssh_host_pubkeys")
        if not default_pubkeys:
            try:
                import asyncssh

                default_pubkeys = [asyncssh.generate_private_key("ssh-ed25519").export_public_key("openssh").decode("ascii").strip()]
            except Exception:
                default_pubkeys = []

        state["training"] = {
            "mode": mode,
            "payload": payload,
            "secrets": dict(secrets or {}),
            "run_name": run_name,
            "tick": 0,
            "total_epochs": total_epochs,
            "steps_per_epoch": steps_per_epoch,
            "current_epoch": 0,
            "current_step": 0,
            "metrics_seq": 0,
            "loss_points": [],
            "tail_log": [f"[mock-train] started mode={mode} commit={payload.get('pinned_commit', '')[:12]}"],
            "ack_command_id": None,
            "pause_requested_at": None,
            "pause_requested_ts": None,
            "upload_requests": {},
            "completed_uploads": {},
            "expired_grants": set(),
            "acked_file_keys": set(),
            "ckpt_sha": ckpt_sha,
            "state_sha": state_sha,
            "refreshed_tokens": [],
            "training_active": mode == "headless",
            "ssh_host_pubkeys": list(default_pubkeys),
            "grant_expired_once": bool(getattr(self, "mock_upload_fault", None) == "grant_expired_once"),
            "upload_always_fail": bool(getattr(self, "mock_upload_fault", None) == "always_fail"),
            "pause_delay_polls": int(getattr(self, "mock_pause_delay_polls", 0)),
            "pause_delay_seconds": float(getattr(self, "mock_pause_delay_seconds", 0.0) or 0.0),
            "preempt_at_step": getattr(self, "mock_runtime_preempt_at_step", None),
        }
        return res

    def poll_training(
        self,
        handle,
        job,
        *,
        control=None,
        upload_grants=None,
        synced_file_keys=None,
        verified_latest_state_epoch=None,
        refreshed_drive_token=None,
    ):
        import base64

        self.poll_calls += 1
        execution_id = job.get("execution_id")
        state = self._executions.get(execution_id)
        if state is None:
            raise ComputeError("mock execution is not recoverable")
        if state.get("owner_id") != job.get("owner_id") or state.get("runtime") != handle.get("runtime_name"):
            raise ComputeError("mock execution owner or runtime mismatch")
        from .mock_sessions import MockWorkerSessions

        MockWorkerSessions.validate_poll(state["runtime"], state["owner_id"], execution_id)
        tr = state["training"]
        tr["tick"] += 1
        if refreshed_drive_token:
            tr["refreshed_tokens"].append(refreshed_drive_token)

        # Apply sync acks
        for fk in list(synced_file_keys or []):
            tr["acked_file_keys"].add(str(fk))
            tr["completed_uploads"].pop(str(fk), None)
            tr["upload_requests"].pop(str(fk), None)
            tr["expired_grants"].discard(str(fk))

        # Apply control command
        ctrl = control if isinstance(control, dict) else {}
        req_mode = ctrl.get("requested_mode")
        cmd_id = ctrl.get("command_id")
        if req_mode and cmd_id:
            tr["ack_command_id"] = cmd_id
            if req_mode == "force_abort":
                MockWorkerSessions.finish(state["runtime"], state["owner_id"], execution_id)
                self._active = max(0, self._active - 1)
                return {
                    "execution_id": execution_id,
                    "mode": tr["mode"],
                    "state": "stopped" if tr["mode"] == "headless" else "closed",
                    "stage": "stopped",
                    "ack_command_id": tr["ack_command_id"],
                    "training_active": False,
                    "tail_log": list(tr["tail_log"][-200:]),
                    "upload_requests": [],
                    "completed_uploads": [],
                    "expired_grants": [],
                    "pending_sync_files": 0,
                    "ssh_host_pubkeys": tr["ssh_host_pubkeys"],
                }
            if req_mode == "suspend_webui":
                tr["training_active"] = False
                return {
                    "execution_id": execution_id,
                    "mode": tr["mode"],
                    "state": "suspended",
                    "stage": "suspended",
                    "ack_command_id": tr["ack_command_id"],
                    "training_active": False,
                    "tail_log": list(tr["tail_log"][-200:]),
                    "upload_requests": [],
                    "completed_uploads": [],
                    "expired_grants": [],
                    "pending_sync_files": 0,
                    "ssh_host_pubkeys": tr["ssh_host_pubkeys"],
                }
            if req_mode == "save_and_stop" and tr["pause_requested_at"] is None:
                tr["pause_requested_at"] = tr["tick"]
                tr["pause_requested_ts"] = time.time()
                tr["tail_log"].append("[mock-train] received save_and_stop -> wrote .pause_requested")

        # Process grants for pending upload requests
        if isinstance(upload_grants, dict):
            for fk, grant in upload_grants.items():
                if fk not in tr["upload_requests"] or fk in tr["completed_uploads"] or fk in tr["acked_file_keys"]:
                    continue
                if tr["upload_always_fail"]:
                    continue
                if tr["grant_expired_once"]:
                    tr["grant_expired_once"] = False
                    tr["expired_grants"].add(fk)
                    continue
                req = tr["upload_requests"][fk]
                tr["expired_grants"].discard(fk)
                tr["completed_uploads"][fk] = {
                    "file_key": fk,
                    "rel_path": req["rel_path"],
                    "filename": req["filename"],
                    "kind": req["kind"],
                    "size_bytes": req["size_bytes"],
                    "sha256": req["sha256"],
                    "drive_file_id": f"mock_drv_{req['sha256'][:12]}",
                    "artifact_origin": req.get("artifact_origin"),
                    **({"epoch": req["epoch"]} if "epoch" in req else {}),
                    **({"step": req["step"]} if "step" in req else {}),
                    **({"prompt_index": req["prompt_index"]} if "prompt_index" in req else {}),
                    **({"state_epoch": req["state_epoch"], "state_dir_name": req["state_dir_name"]} if "state_epoch" in req else {}),
                    **({"thumb_b64": req["thumb_b64"]} if "thumb_b64" in req else {}),
                }

        # Native WebUI mode
        if tr["mode"] == "native_webui":
            if tr["pause_requested_at"] is not None:
                if not tr["upload_requests"] and not tr["completed_uploads"]:
                    MockWorkerSessions.finish(state["runtime"], state["owner_id"], execution_id)
                    self._active = max(0, self._active - 1)
                    return {
                        "execution_id": execution_id,
                        "mode": "native_webui",
                        "state": "closed",
                        "stage": "closed",
                        "ack_command_id": tr["ack_command_id"],
                        "training_active": False,
                        "tail_log": list(tr["tail_log"][-200:]),
                        "upload_requests": [],
                        "completed_uploads": [],
                        "expired_grants": [],
                        "pending_sync_files": 0,
                        "ssh_host_pubkeys": tr["ssh_host_pubkeys"],
                    }
            return {
                "execution_id": execution_id,
                "mode": "native_webui",
                "state": "training" if tr["training_active"] else "ready",
                "stage": "training" if tr["training_active"] else "native_ready",
                "ack_command_id": tr["ack_command_id"],
                "training_active": bool(tr["training_active"]),
                "tail_log": list(tr["tail_log"][-200:]),
                "upload_requests": list(tr["upload_requests"].values()),
                "completed_uploads": list(tr["completed_uploads"].values()),
                "expired_grants": sorted(tr["expired_grants"]),
                "pending_sync_files": len(tr["upload_requests"]),
                "ssh_host_pubkeys": tr["ssh_host_pubkeys"],
            }

        # Headless mode progression
        if tr["tick"] == 1:
            stage = "cache_features"
        else:
            stage = "train_loop"
            if tr["current_epoch"] < tr["total_epochs"] and tr["pause_requested_at"] is None:
                tr["current_epoch"] += 1
                tr["current_step"] = tr["current_epoch"] * tr["steps_per_epoch"]
                if tr["preempt_at_step"] is not None and tr["current_step"] >= int(tr["preempt_at_step"]):
                    MockWorkerSessions.finish(state["runtime"], state["owner_id"], execution_id)
                    self._active = max(0, self._active - 1)
                    return {
                        "execution_id": execution_id,
                        "mode": "headless",
                        "state": "runtime_missing",
                        "stage": "train_loop",
                        "error_code": "gpu_runtime_missing",
                        "error_message": f"mock Colab runtime preempted at step {tr['current_step']}",
                        "training_active": False,
                        "tail_log": list(tr["tail_log"][-200:]),
                        "upload_requests": [],
                        "completed_uploads": [],
                        "expired_grants": [],
                        "pending_sync_files": 0,
                        "ssh_host_pubkeys": tr["ssh_host_pubkeys"],
                    }
                loss = round(max(0.02, 0.45 / (tr["current_epoch"] + 1)), 5)
                tr["metrics_seq"] += 1
                tr["loss_points"].append({"seq": tr["metrics_seq"], "step": tr["current_step"], "loss": loss})
                tr["tail_log"].append(
                    f"[epoch {tr['current_epoch']}/{tr['total_epochs']}] step={tr['current_step']} loss={loss}"
                )
                # Emit checkpoint + state + sample upload requests at epoch boundary
                ep = tr["current_epoch"]
                ckpt_rel = f"{tr['run_name']}-{ep:06d}.safetensors"
                ckpt_sha = tr["ckpt_sha"][:-2] + f"{ep:02x}"
                ckpt_fk = f"{ckpt_rel}:{ckpt_sha}"
                if ckpt_fk not in tr["acked_file_keys"] and ckpt_fk not in tr["completed_uploads"]:
                    tr["upload_requests"][ckpt_fk] = {
                        "file_key": ckpt_fk,
                        "rel_path": ckpt_rel,
                        "filename": ckpt_rel,
                        "kind": "checkpoint",
                        "mime": "application/octet-stream",
                        "size_bytes": 1024,
                        "sha256": ckpt_sha,
                        "epoch": ep,
                        "step": tr["current_step"],
                        "artifact_origin": "headless_train",
                    }
                state_rel = f"{tr['run_name']}-{ep:06d}-state/training_state.json"
                state_sha = tr["state_sha"][:-2] + f"{ep:02x}"
                state_fk = f"{state_rel}:{state_sha}"
                if state_fk not in tr["acked_file_keys"] and state_fk not in tr["completed_uploads"]:
                    tr["upload_requests"][state_fk] = {
                        "file_key": state_fk,
                        "rel_path": state_rel,
                        "filename": "training_state.json",
                        "kind": "state_file",
                        "mime": "application/json",
                        "size_bytes": 256,
                        "sha256": state_sha,
                        "state_epoch": ep,
                        "state_dir_name": f"{tr['run_name']}-{ep:06d}-state",
                        "artifact_origin": "headless_train",
                    }
                sample_rel = f"samples/epoch{ep:04d}_p0.png"
                sample_sha = ckpt_sha[::-1]
                sample_fk = f"{sample_rel}:{sample_sha}"
                if sample_fk not in tr["acked_file_keys"] and sample_fk not in tr["completed_uploads"]:
                    tr["upload_requests"][sample_fk] = {
                        "file_key": sample_fk,
                        "rel_path": sample_rel,
                        "filename": f"epoch{ep:04d}_p0.png",
                        "kind": "sample",
                        "mime": "image/png",
                        "size_bytes": 128,
                        "sha256": sample_sha,
                        "epoch": ep,
                        "prompt_index": 0,
                        "thumb_b64": base64.b64encode(b"RIFFmockwebp").decode("ascii"),
                        "artifact_origin": "headless_train",
                    }

        pending_cnt = len(tr["upload_requests"]) + len(tr["completed_uploads"])
        remote_state = "running"
        if tr["pause_requested_at"] is not None:
            stage = "graceful_stopping"
            polls_ready = (tr["tick"] - tr["pause_requested_at"]) >= tr["pause_delay_polls"]
            secs_ready = (
                tr["pause_delay_seconds"] <= 0
                or (tr["pause_requested_ts"] is not None and (time.time() - tr["pause_requested_ts"]) >= tr["pause_delay_seconds"])
            )
            if polls_ready and secs_ready and pending_cnt == 0:
                remote_state = "stopped_early"
                stage = "finalize"
                MockWorkerSessions.finish(state["runtime"], state["owner_id"], execution_id)
                self._active = max(0, self._active - 1)
        elif tr["current_epoch"] >= tr["total_epochs"] and pending_cnt == 0:
            remote_state = "completed"
            stage = "finalize"
            MockWorkerSessions.finish(state["runtime"], state["owner_id"], execution_id)
            self._active = max(0, self._active - 1)

        return {
            "execution_id": execution_id,
            "mode": "headless",
            "state": remote_state,
            "stage": stage,
            "progress": {
                "stage": stage,
                "current_epoch": tr["current_epoch"],
                "total_epochs": tr["total_epochs"],
                "current_step": tr["current_step"],
                "total_steps": tr["total_epochs"] * tr["steps_per_epoch"],
                "loss_ema": tr["loss_points"][-1]["loss"] if tr["loss_points"] else None,
            },
            "telemetry": {
                "vram_used_bytes": int(5.4 * (1024**3)),
                "vram_total_bytes": int(24.0 * (1024**3)),
                "ram_used_bytes": int(6.2 * (1024**3)),
                "ram_total_bytes": int(53.0 * (1024**3)),
                "disk_free_bytes": int(68.0 * (1024**3)),
                "disk_total_bytes": int(112.0 * (1024**3)),
                "sampled_at": time.time(),
            },
            "metrics_seq": tr["metrics_seq"],
            "loss_points": list(tr["loss_points"]),
            "tail_log": list(tr["tail_log"][-200:]),
            "ack_command_id": tr["ack_command_id"],
            "training_active": remote_state == "running",
            "upload_requests": list(tr["upload_requests"].values()),
            "completed_uploads": list(tr["completed_uploads"].values()),
            "expired_grants": sorted(tr["expired_grants"]),
            "pending_sync_files": len(tr["upload_requests"]),
            "ssh_host_pubkeys": tr["ssh_host_pubkeys"],
        }

    def cancel_training_execution(self, handle, job, execution_id):
        from .mock_sessions import MockWorkerSessions

        state = self._executions.get(execution_id)
        if state is not None and state["owner_id"] == job["owner_id"] and state["runtime"] == handle.get("runtime_name"):
            MockWorkerSessions.finish(state["runtime"], state["owner_id"], execution_id)
            self._active = max(0, self._active - 1)
        return {"execution_id": execution_id, "process_exited": True}

    def poll(self, handle: dict, job: dict) -> dict:
        self.poll_calls += 1
        state = self._executions.get(job.get("execution_id"))
        if state is None:
            raise ComputeError("mock execution is not recoverable")
        if state.get('owner_id') != job.get('owner_id') or state.get('runtime') != handle.get('runtime_name'):
            raise ComputeError('mock execution owner or runtime mismatch')
        from .mock_sessions import MockWorkerSessions
        MockWorkerSessions.validate_poll(state['runtime'],state['owner_id'],job['execution_id'])
        if self.fail_on_poll:
            state["failed"] = True
        if job.get("job_kind") == "image_reverse":
            import json
            import time as _time

            execution = job["execution_id"]
            result = {"execution_id": execution}
            if state["remaining"] > 0 and not state["failed"]:
                state["remaining"] -= 1
                started_at = state.setdefault("stage_started", _time.time())
                return {
                    **result,
                    "state": "running",
                    "stage": "reverse_infer",
                    "stage_started": started_at,
                    "stage_progress": 50.0,
                    "stage_detail": "正在执行模拟反推推理…",
                    "timings": {"reverse_prepare_runtime": 0.1, "reverse_model_reuse": 0.1},
                }
            MockWorkerSessions.finish(state["runtime"], state["owner_id"], execution)
            self._active = max(0, self._active - 1)
            result["process_exited"] = True
            mock_timings = {"reverse_prepare_runtime": 0.1, "reverse_model_reuse": 0.1, "reverse_infer": 0.2}
            if state["failed"]:
                return {**result, "state": "failed", "error_code": "reverse_mock_failed", "timings": mock_timings}
            from .reverse_models import MODELS, combine_prompt_parts, reverse_model_keys, select_wd14_tags

            request = job["reverse_request"]
            style = request["output_style"]
            tag_model_key = request.get("tag_model_key")
            model_engine = MODELS.get(job["model_id"], {}).get("engine")
            tag_engine = MODELS.get(tag_model_key, {}).get("engine") if tag_model_key else None
            uses_wd14 = model_engine == "onnx_wd14" or tag_engine == "onnx_wd14"
            texts = {
                "danbooru_tags": "landscape, mountains, sunrise",
                "english_detailed": "A sunrise bathes layered mountains in warm light, with mist filling the valley.",
                "english_concise": "Sunrise over a mountain valley.",
                "chinese_detailed": "晨光照亮层叠的山峰，薄雾沿山谷铺开。",
            }
            example = ((job.get("snapshot") or {}).get("schema_spec") or {}).get("default")
            if isinstance(example, str):
                from .json_prompt import parse_json_prompt

                try:
                    example = parse_json_prompt(example)
                except ValueError:
                    example = None
            structured = example if isinstance(example, (dict, list)) else {"prompt": texts["english_detailed"]}
            wd14_extras = {}
            if uses_wd14:
                mock_labels = [
                    {"name": "general", "category": "9"},
                    {"name": "sensitive", "category": "9"},
                    {"name": "questionable", "category": "9"},
                    {"name": "explicit", "category": "9"},
                    {"name": "landscape", "category": "0"},
                    {"name": "mountains", "category": "0"},
                    {"name": "sunrise", "category": "0"},
                    {"name": "seia_(blue_archive)", "category": "4"},
                    {"name": "watermark", "category": "0"},
                    {"name": "clouds", "category": "0"},
                    {"name": "blue_sky", "category": "0"},
                ]
                mock_probs = [0.9612, 0.0321, 0.0045, 0.0022, 0.9624, 0.9142, 0.8735, 0.7218, 0.5812, 0.2841, 0.2195]
                wd14_extras = select_wd14_tags(mock_labels, mock_probs, {
                    "general": request.get("wd14_general_threshold", 0.35),
                    "character": request.get("wd14_character_threshold", 0.85),
                    "general_mcut": bool(request.get("wd14_general_mcut", False)),
                    "character_mcut": bool(request.get("wd14_character_mcut", False)),
                    "keep_rating": bool(request.get("wd14_keep_rating", False)),
                    "replace_underscores": bool(request.get("wd14_replace_underscores", True)),
                })
                selected_text = wd14_extras.pop("tags_text", "")
                if request.get("wd14_general_mcut") or request.get("wd14_character_mcut"):
                    texts["danbooru_tags"] = selected_text
            if tag_model_key:
                caption = texts.get(style) or texts["english_detailed"]
                tags_text = texts["danbooru_tags"]
                reverse_result = {
                    "prompt_text": combine_prompt_parts(caption, tags_text),
                    "caption_text": caption,
                    "tags_text": tags_text,
                    "tag_model_key": tag_model_key,
                    "inference_seconds": 0.2,
                    **wd14_extras,
                }
            else:
                reverse_result = {
                    "prompt_text": texts.get(style) or json.dumps(structured, ensure_ascii=False),
                    "inference_seconds": 0.1,
                    **wd14_extras,
                }
            return {
                **result, "state": "completed", "stage": "reverse_infer",
                "timings": mock_timings,
                "reverse_result": reverse_result,
                "cached_reverse_models": reverse_model_keys(job["model_id"], tag_model_key),
            }
        if state["failed"]:
            from .mock_sessions import MockWorkerSessions
            MockWorkerSessions.finish(state['runtime'],state['owner_id'],job['execution_id'])
            self._active = max(0, self._active - 1)
            return {
                "state": "failed",
                "outputs": [],
                "error_code": "gpu_execution_failed",
                "message": "mock executor failure",
            }
        if state["remaining"] > 0:
            state["remaining"] -= 1
            return {"state": "running", "outputs": []}
        from .mock_sessions import MockWorkerSessions
        MockWorkerSessions.finish(state['runtime'],state['owner_id'],job['execution_id'])
        self._active = max(0, self._active - 1)
        output = {
            "filename": "mock-output.png",
            "content": state["output"],
            "mime": "image/png",
            "metadata": {"mock": True, "label": "MOCK"},
        }
        self.outputs.append(output)
        timings = {"warm_reuse": 0.0} if state.get("restore_skipped") else {"restore_weights": 0.0}
        return {"state": "completed", "outputs": [output], "timings": timings}


class DisabledProvider:
    is_mock = False

    def __init__(self, reason: str = "real GPU provider is disabled"):
        self.reason = reason

    def list_specs(self) -> list[dict]:
        return []

    def create(self, spec: dict, request_id: str, job_id: str, runtime_id: str) -> dict:
        raise ProviderUnavailable(self.reason)

    def inspect(self, handle: dict) -> dict:
        raise ProviderUnavailable(self.reason)

    def delete(self, handle: dict) -> bool:
        raise ProviderUnavailable(self.reason)


class DisabledExecutor:
    def start(self, handle: dict, job: dict, execution_id: str) -> dict:
        raise ProviderUnavailable("real GPU executor is disabled")

    def poll(self, handle: dict, job: dict) -> dict:
        raise ProviderUnavailable("real GPU executor is disabled")


def _job_account_id(job: dict) -> str | None:
    return (
        job.get("account_id")
        or job.get("requested_account_id")
        or (job.get("execution_policy") or {}).get("account_id")
    )


def _job_allocation_channel(job: dict) -> str | None:
    raw = job.get("allocation_channel") or (job.get("execution_policy") or {}).get("allocation_channel")
    if raw in {"colab_cli", "colab_rest"}:
        return raw
    return None


def default_provider_factory(
    job: dict, config: GpuConfig | None = None, *, store=None, owner_id: str | None = None
):
    config = config or GpuConfig.from_env()
    name = job.get("provider") or (job.get("execution_policy") or {}).get("provider", "mock")
    if name == "mock":
        return MockColabProvider()
    if name == "colab" and (os.getenv("STUDIO_OFFLINE_TEST") == "1" or not config.real_enabled):
        return DisabledProvider("real GPU provider is disabled or unconfigured")
    if name == "colab":
        import inspect

        from .colab import GoogleColabProvider

        kwargs = {"account_id": _job_account_id(job)}
        try:
            params = inspect.signature(GoogleColabProvider.__init__).parameters
        except (TypeError, ValueError):
            params = {}
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "create_timeout" in params or has_var_kw:
            kwargs["create_timeout"] = config.create_timeout_seconds
        channel = _job_allocation_channel(job)
        if channel is not None and ("allocation_channel" in params or has_var_kw):
            kwargs["allocation_channel"] = channel
        return GoogleColabProvider(store, owner_id or job.get("owner_id"), **kwargs)
    return DisabledProvider(f"unknown GPU provider: {name}")


def _is_builtin_mcp_job(job: dict) -> bool:
    """Keep system, native and reversal jobs on the built-in execution protocol."""
    record = job if isinstance(job, dict) else {}
    snapshot = record.get("snapshot")
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    manifest = snapshot.get("manifest") if isinstance(snapshot.get("manifest"), dict) else {}
    values = {
        record.get("kind"),
        record.get("job_kind"),
        record.get("model_id"),
        snapshot.get("kind"),
        snapshot.get("model_id"),
        manifest.get("kind"),
        manifest.get("executor"),
    }
    if any(
        isinstance(value, str)
        and value in {"system", "prep", "system-prep", "cuda-prep", "system-cuda-smoke", "system-cuda-prep", "image_reverse", "dataset_caption"}
        for value in values
    ):
        return True
    return any(snapshot.get(flag) is True or record.get(flag) is True for flag in ("system_smoke", "prep", "native_comfy"))


def _mcp_executor(job: dict, *, store=None, owner_id: str | None = None):
    from .mcp import MCPGPUExecutor

    return MCPGPUExecutor.from_environment(
        store=store,
        owner_id=owner_id or job.get("owner_id"),
        account_id=_job_account_id(job),
    )


def default_executor_factory(
    job: dict, config: GpuConfig | None = None, *, store=None, owner_id: str | None = None
):
    config = config or GpuConfig.from_env()
    name = job.get("provider") or (job.get("execution_policy") or {}).get("provider", "mock")
    if name == "mock":
        return MockGPUExecutor()
    if name == "colab" and config.real_enabled and os.getenv("STUDIO_OFFLINE_TEST") != "1":
        # Built-in diagnostics/prep retain the legacy MCP path forever.  They
        # intentionally have no model revision and therefore cannot satisfy
        # the trusted-plugin cache contract.
        if _is_builtin_mcp_job(job):
            return _mcp_executor(job, store=store, owner_id=owner_id)

        from .newgpu.executor_plugins import load_trusted_executor, select_registered_executor_type

        # Existing Comfy jobs preserve MCP; plugins require explicit selection.
        executor_type = select_registered_executor_type(config, job)
        if executor_type is None:
            return _mcp_executor(job, store=store, owner_id=owner_id)
        if not config.trusted_executor_enabled:
            return DisabledExecutor()
        return load_trusted_executor(config)
    return DisabledExecutor()


__all__ = [
    "ComputeError",
    "ProviderUnavailable",
    "ComputeProvider",
    "GPUExecutor",
    "GpuConfig",
    "MockColabProvider",
    "MockGPUExecutor",
    "default_provider_factory",
    "default_executor_factory",
]
