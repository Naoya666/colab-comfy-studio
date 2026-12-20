"""Execution lifecycle stages (``_load``, ``_run``, ``_upload``), output validation,
native SSH readiness handoff, and model/weight cache context extracted from ``scheduler.py``.

Preserves exact lock boundaries: ``dispatch_lock`` / ``admission_lock`` are held only for
short local state fences (claim renewal, SSH host-key pinning, and SSH ``native_ready`` commit);
all executor and storage I/O remains strictly outside locks.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .compute import ComputeError
from .mcp import MCPGPUExecutor, MCPStartAborted, MCPTransient
from .scheduler_caption import CAPTION_STAGE_TEXT, is_caption
from .scheduler_reverse import is_reverse
from .scheduler_train import TRAIN_STAGE_TEXT, is_training_job

MAX_OUTPUT_BYTES = 100 * 1024 * 1024
_START_RETRY_DELAYS = (2, 4, 8, 16)
_START_BUDGET_SECONDS = 120

# Stage markers written by runtime_worker.py into status.json while a job is running.
_STAGE_TEXT = {
    "reverse_prepare_runtime": "准备反推运行环境",
    "reverse_download_model": "正在下载和校验反推模型",
    "reverse_model_reuse": "复用本机反推模型缓存",
    "reverse_free_memory": "正在释放 ComfyUI 显存和内存",
    "reverse_infer": "正在执行图片反推",
    **CAPTION_STAGE_TEXT,
    **TRAIN_STAGE_TEXT,
    "native_environment": "初始化原生 ComfyUI 和节点依赖",
    "native_system": "安装系统依赖与传输组件",
    "native_drive": "挂载 Google Drive 持久化目录",
    "native_models": "准备 ComfyUI 源码及模型目录",
    "native_plugins_restore": "并发恢复自定义节点归档",
    "native_env_cache": "恢复 Drive Python 环境缓存",
    "native_python": "安装 ComfyUI 与 Manager 基础依赖",
    "native_plugins_deps": "安装与校验自定义节点依赖",
    "native_tunnel": "建立原生 ComfyUI 代理连接",
    "restore_env": "正在恢复运行环境",
    "creation_python": "安装基础 Python 依赖",
    "restore_weights": "正在恢复模型文件",
    "restore_loras": "正在恢复用户 LoRA",
    "creation_warming": "加载模型并运行内部预热",
    "warm_reuse": "同一台机器已有模型，直接复用",
    "comfy_start": "正在启动 ComfyUI",
    "sampling": "采样中",
    "prep_env": "正在构建环境缓存",
    "prep_weights": "正在补齐模型缓存",
    "transfer_cleaning": "正在清理旧域进程与环境",
    "transfer_verifying": "正在校验物理卡环境纯净度",
}


def encode_inline_outputs(raw_outputs: list, *, max_bytes: int = MAX_OUTPUT_BYTES) -> tuple[list[dict], int]:
    """Validate inline provider outputs and encode payloads as base64 within the byte cap."""
    outputs: list[dict] = []
    total = 0
    for output in raw_outputs:
        if not isinstance(output, dict):
            raise ComputeError("GPU output format invalid")
        item = dict(output)
        content = item.get("content", b"")
        if item.get("content_encoding") == "base64":
            content = base64.b64decode(content, validate=True)
        elif isinstance(content, str):
            content = content.encode()
        if not isinstance(content, (bytes, bytearray)) or not content:
            raise ComputeError("GPU output is empty")
        total += len(content)
        if total > max_bytes:
            raise ComputeError("GPU output exceeds 100MB limit")
        item["content"] = base64.b64encode(bytes(content)).decode("ascii")
        item["content_encoding"] = "base64"
        outputs.append(item)
    return outputs, total


def build_result_metadata(job: dict) -> dict[str, Any]:
    """Build deterministic result metadata snapshot for persisted outputs."""
    snapshot = job.get("snapshot") if isinstance(job.get("snapshot"), dict) else {}
    raw = json.dumps(
        snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode()
    return {
        "job_id": job["id"],
        "snapshot_sha256": snapshot.get("workflow_sha256") or hashlib.sha256(raw).hexdigest(),
        "workflow_key": job.get("workflow_key"),
        "workflow_version": job.get("workflow_version"),
        "model_id": job.get("model_id"),
        "model_revision": snapshot.get("model_revision"),
        "resolved_params": snapshot.get("resolved_params", {}),
        "system_smoke": snapshot.get("system_smoke") is True,
        "gpu_reported": job.get("gpu_reported"),
        "gpu_diagnostics": job.get("gpu_diagnostics"),
    }


class SchedulerExecutionMixin:
    """Execution start (``_load``), polling (``_run``), and output persistence (``_upload``)."""

    def _record_native_ssh_probe(self, job, lease, result):
        from .native_connection import NativeProbe, NativeSshSessionRef
        from .native_ssh import MISMATCH, MISSING, STALE, normalize_host_keys

        keys = result.get("ssh_host_pubkeys")
        if not keys:
            return job, lease, MISSING
        try:
            keys = normalize_host_keys(keys)
        except ValueError:
            return job, lease, MISMATCH
        ref = NativeSshSessionRef.from_lease(lease)
        if result.get("execution_id") != job.get("execution_id") or not ref or ref.native_bootstrap_job_id != job["id"]:
            return job, lease, STALE
        owner = job["owner_id"]
        with self.db_store.dispatch_lock() as acquired:
            if not acquired:
                return job, lease, NativeProbe("pending")
            current = self._get("leases", ref.lease_id, owner)
            fresh_job = self._get("jobs", job["id"], owner)
            if (
                not current
                or NativeSshSessionRef.from_lease(current) != ref
                or current.get("force_stop")
                or not fresh_job
                or fresh_job.get("state") != "running"
                or fresh_job.get("cancel_requested")
                or fresh_job.get("execution_id") != result.get("execution_id")
            ):
                return job, lease, STALE
            pinned = current.get("ssh_host_pubkeys")
            if pinned and pinned != keys:
                return job, lease, MISMATCH
            if not pinned:
                current = self._update("leases", ref.lease_id, {"ssh_host_pubkeys": keys}, owner)
            job_patch: dict[str, Any] = {}
            if fresh_job.get("native_proxy_wait_started") is None:
                job_patch.update(
                    {
                        "stage": "native_tunnel",
                        "native_proxy_wait_started": self.clock(),
                        "worker_timings": result.get("timings") or fresh_job.get("worker_timings"),
                    }
                )
            if (
                "artifacts" in result
                and isinstance(result["artifacts"], list)
                and fresh_job.get("native_completed_artifacts") is None
            ):
                job_patch["native_completed_artifacts"] = result["artifacts"]
            elif (
                "outputs" in result
                and isinstance(result["outputs"], list)
                and fresh_job.get("native_completed_outputs") is None
            ):
                cached_outputs = []
                for output in result["outputs"]:
                    if not isinstance(output, dict):
                        continue
                    item = dict(output)
                    content = item.get("content")
                    if isinstance(content, (bytes, bytearray)):
                        item["content"] = base64.b64encode(bytes(content)).decode("ascii")
                        item["content_encoding"] = "base64"
                    cached_outputs.append(item)
                job_patch["native_completed_outputs"] = cached_outputs
            if job_patch:
                fresh_job = self._update("jobs", job["id"], job_patch, owner)
        return fresh_job, current, None

    def _fail_native_ssh(self, job, lease, code, message, *, last_error=None):
        from .native import close_ssh_session

        last_error = last_error or job.get("native_ssh_last_error")
        details = {"last_error_code": last_error} if last_error else None
        failed = self._begin_failure(job, code, message, error_details=details)
        if lease:
            close_ssh_session(lease)
        return failed

    def _load(self, job: dict) -> dict:
        if is_reverse(job):
            return self._reverse_start(job)
        if is_caption(job):
            return self._caption_start(job)
        if is_training_job(job):
            return self._training_start(job)
        if float(job.get("start_retry_at") or 0) > self.clock():
            return job
        lease = self._lease(job)
        if not lease:
            return self._begin_failure(job, "gpu_lease_missing", "GPU lease is missing")
        execution_id = job.get("execution_id")
        if execution_id:
            execution = self._get("executions", execution_id, job.get("owner_id"))
            if not execution or execution.get("state") != "starting":
                return self._set_state(job, "running", "GPU execution recovered")
        try:
            job = self.store.prepare_execution(job["id"], job["owner_id"], lease["id"], self.clock())
        except (KeyError, ValueError) as exc:
            # prepare_execution raises these only with its own fixed identity-check messages.
            # The lease is owned by this job (see _lease), so cleaning it up here is safe.
            return self._begin_failure(job, "gpu_execution_prepare_failed", f"Execution registration refused: {exc}")
        execution_id = job["execution_id"]

        # prepare_execution persists this timestamp and reuses the same identity after a restart.
        colab = self._provider_name(job) == "colab"
        start_until = float(job.get("execution_started_at", self.clock())) + _START_BUDGET_SECONDS
        if colab and self.clock() >= start_until:
            return self._begin_failure(job, "gpu_start_failed", "Colab 启动连接重试时间已耗尽")

        def current_loading_job():
            current = self._get("jobs", job["id"], job["owner_id"])
            if current and (
                current.get("state") == "loading"
                and current.get("execution_id") == execution_id
                and current.get("claim_token") == job.get("claim_token")
            ):
                return current
            return None

        def check_start_allowed():
            current = current_loading_job()
            if not current or current.get("cancel_requested") or self._expired(current):
                raise MCPStartAborted("GPU 执行启动已停止")
            now = self.clock()
            claim_until = float(current.get("claim_until") or 0)
            if current.get("claim_token") and claim_until - now < self.config.claim_ttl_seconds / 2:
                with self.db_store.dispatch_lock() as acquired:
                    if acquired:
                        fresh = current_loading_job()
                        if not fresh or fresh.get("cancel_requested") or self._expired(fresh):
                            raise MCPStartAborted("GPU 执行启动已停止")
                        self._update(
                            "jobs", job["id"], {"claim_until": now + self.config.claim_ttl_seconds}, job["owner_id"]
                        )
                    elif claim_until <= now:
                        raise MCPStartAborted("GPU 启动的调度占用已失效")

        if self._provider_name(job) == "colab" and job.get("creation_fingerprint") and job.get("instance_id"):
            self._update("instances", job["instance_id"], {"creation_runtime": None}, job["owner_id"])
        if (job.get("snapshot") or {}).get("native_comfy"):
            from .native_connection import resolve_lease_connection_mode

            patch = {
                "native_comfy": True,
                "native_connection_mode": resolve_lease_connection_mode(job),
                "native_bootstrap_job_id": job["id"],
                "domain_generation": lease.get("domain_generation") or 0,
            }
            if lease.get("native_bootstrap_job_id") != job["id"]:
                patch.update(ssh_host_pubkeys=None, native_ready=False)
            lease = self._update("leases", lease["id"], patch, job["owner_id"])
        try:
            from .model_download_priority import get_model_download_priority

            # The Drive token is attached to an in-memory copy only; it is never persisted.
            cache = self._model_cache(job)
            download_priority = get_model_download_priority(self.store, job["owner_id"])
            executor_job = {
                **job,
                "drive_cache": cache,
                "use_drive_cache": os.getenv("GPU_MODEL_CACHE", "drive").strip().lower() == "drive",
                "download_priority": download_priority,
                "deadline_epoch": job.get("deadline_epoch")
                if job.get("deadline_epoch") is not None
                else lease.get("deadline_epoch"),
            }
            executor = self._executor(job)
            options = {}
            if colab and isinstance(executor, MCPGPUExecutor):
                deadlines = (start_until, executor_job.get("deadline_epoch"), job.get("task_deadline_epoch"))
                remaining = min(float(d) for d in deadlines if d is not None) - self.clock()
                options = {"check_allowed": check_start_allowed, "bootstrap_deadline": time.monotonic() + remaining}
            result = executor.start(self._lease_handle(lease), executor_job, execution_id, **options)
        except Exception as exc:
            current = current_loading_job()
            if current is None:
                return self._get("jobs", job["id"], job["owner_id"]) or job
            if current.get("cancel_requested") or self._expired(current):
                return self._advance(current)
            if isinstance(exc, MCPStartAborted):
                return current
            retries = int(current.get("start_retry_count") or 0)
            if colab and isinstance(exc, MCPTransient) and retries < len(_START_RETRY_DELAYS):
                retry_at = self.clock() + _START_RETRY_DELAYS[retries]
                if retry_at < start_until:
                    logging.getLogger(__name__).warning(
                        "Colab start retry job=%s execution=%s attempt=%d delay_s=%d",
                        job["id"],
                        execution_id,
                        retries + 1,
                        _START_RETRY_DELAYS[retries],
                    )
                    return self._set_state(
                        current,
                        "loading",
                        f"Colab 启动连接中断，等待重试（{retries + 1}/{len(_START_RETRY_DELAYS)}）：{self._safe_error(exc)}",
                        start_retry_count=retries + 1,
                        start_retry_at=retry_at,
                    )
            return self._begin_failure(current, "gpu_start_failed", self._safe_error(exc))
        current = current_loading_job()
        if current is None:
            return self._get("jobs", job["id"], job["owner_id"]) or job
        if current.get("cancel_requested") or self._expired(current):
            return self._advance(current)
        if isinstance(result, dict) and result.get("execution_id") not in {None, execution_id}:
            return self._begin_failure(job, "gpu_execution_id_mismatch", "executor changed execution ID")
        job = self._mark_instance("job_busy", job)
        reset = {"start_retry_count": 0, "start_retry_at": 0} if job.get("start_retry_count") else {}
        return self._set_state(job, "running", "GPU execution started", **reset)

    def _note_restored(self, job: dict, lease: dict, timings: dict) -> dict:
        """Remember on the lease which environment the runtime now has, and whether this job reused it."""
        signature = job.get("compatibility_signature")
        skipped = "warm_reuse" in timings
        if signature and lease.get("restored_signature") != signature:
            self._update("leases", lease["id"], {"restored_signature": signature}, job.get("owner_id"))
        return self._update("jobs", job["id"], {"restore_skipped": skipped}, job.get("owner_id"))

    def _weight_external_context(self, job: dict) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
        """Resolve verified external download URLs & source tokens for reviewed creation weights.

        Attached only to the in-memory executor_job payload so persisted job snapshots,
        review digests, and Drive cache keys remain untouched.
        """
        if self._provider_name(job) != "colab":
            return {}, {}
        snapshot = job.get("snapshot") or {}
        if snapshot.get("prep"):
            return {}, {}
        manifest = snapshot.get("manifest") or {}
        weights = manifest.get("weight_files", manifest.get("weights")) or []
        if not isinstance(weights, list) or not weights:
            return {}, {}
        owner = job.get("owner_id")
        if not owner:
            return {}, {}
        try:
            from urllib.parse import urlsplit

            from .model_library import ModelLibrary, external_source
            from .model_sources import CIVITAI_HOSTS, https_url, is_civitai_host

            lib = ModelLibrary(self.store, owner)
            try:
                rows = lib.repo.list("model_library", owner)
                tokens = lib.tokens()
            finally:
                lib.close()
        except Exception:
            return {}, {}

        by_drive_id: dict[str, dict] = {}
        by_sha256: dict[str, dict] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            binding = external_source(row)
            if not isinstance(binding, dict) or not binding.get("download_url"):
                continue
            try:
                clean_url = https_url(binding["download_url"])
            except Exception:
                continue
            host = (urlsplit(clean_url).hostname or "").lower()
            kind = binding.get("kind") if isinstance(binding.get("kind"), str) else None
            if host in CIVITAI_HOSTS and (
                row.get("source") == "civitai"
                or ("external_source" in row and is_civitai_host(urlsplit(binding.get("url") or "").hostname))
            ):
                kind = "civitai"
            elif host == "huggingface.co":
                kind = "huggingface"
            entry = {
                "url": clean_url,
                "kind": kind or "https",
                "sha256": (row.get("sha256") or row.get("expected_sha256") or "").lower() or None,
                "verified": binding.get("status") == "verified",
            }
            fid = row.get("drive_file_id")
            if isinstance(fid, str) and fid:
                prev = by_drive_id.get(fid)
                if prev is None or (entry["verified"] and not prev["verified"]):
                    by_drive_id[fid] = entry
            sha = entry["sha256"]
            if sha:
                prev = by_sha256.get(sha)
                if prev is None or (entry["verified"] and not prev["verified"]):
                    by_sha256[sha] = entry

        external_sources: dict[str, dict[str, str]] = {}
        need_hf_token = False
        need_civitai_token = False
        for item in weights:
            if not isinstance(item, dict):
                continue
            source = item.get("source", "huggingface")
            if source == "huggingface":
                need_hf_token = True
                continue
            if source != "drive":
                continue
            target = item.get("target")
            if not isinstance(target, str) or not target:
                continue
            weight_sha = (item.get("sha256") or "").lower()
            matched = None
            fid = item.get("drive_file_id")
            if isinstance(fid, str) and fid and fid in by_drive_id:
                cand = by_drive_id[fid]
                if not cand["sha256"] or not weight_sha or cand["sha256"] == weight_sha:
                    matched = cand
            if matched is None and weight_sha and weight_sha in by_sha256:
                matched = by_sha256[weight_sha]
            if matched is not None:
                external_sources[target] = {"url": matched["url"], "kind": matched["kind"]}
                host = (urlsplit(matched["url"]).hostname or "").lower()
                if host == "huggingface.co":
                    need_hf_token = True
                elif host in CIVITAI_HOSTS:
                    need_civitai_token = True

        filtered_tokens: dict[str, str] = {}
        if need_hf_token and isinstance(tokens.get("huggingface"), str) and tokens["huggingface"]:
            filtered_tokens["huggingface"] = tokens["huggingface"]
        if need_civitai_token and isinstance(tokens.get("civitai"), str) and tokens["civitai"]:
            filtered_tokens["civitai"] = tokens["civitai"]
        return external_sources, filtered_tokens

    def _model_cache(self, job: dict) -> dict | None:
        """Drive cache for reviewed model weights; None means download from Hugging Face."""
        if self._provider_name(job) != "colab":
            return None
        snapshot = job.get("snapshot") or {}
        manifest = snapshot.get("manifest") or {}
        weights = manifest.get("weight_files", manifest.get("weights")) or []
        if not weights:
            return None
        if os.getenv("GPU_MODEL_CACHE", "drive").strip().lower() != "drive" and (
            snapshot.get("prep") or not any(item.get("source") == "drive" for item in weights)
        ):
            return None
        try:
            from .drive import DriveStorage

            return DriveStorage(job, self.store).model_cache()
        except Exception as exc:  # noqa: BLE001 - the cache is an optimisation, not a requirement
            logging.getLogger(__name__).warning("model cache unavailable: %s", self._safe_error(exc))
            return None

    def _lora_cache(self, job: dict, model_cache: dict | None) -> dict | None:
        """Use the same owner-scoped Drive identity used to admit uploaded LoRAs."""
        from .accounts import AccountService
        from .drive import DriveStorage

        owner = job["owner_id"]
        accounts = AccountService(self.store, owner)
        model_account = accounts.resolve_drive_account_id(job.get("drive_account_id") or job.get("account_id"))
        if model_cache is not None and model_account in {None, accounts.default_account_id(owner)}:
            return model_cache
        storage = DriveStorage({"owner_id": owner}, self.store)
        try:
            return {"folder_id": storage.lora_folder(), "access_token": storage.google.access_token("drive")}
        except Exception as exc:
            logging.getLogger(__name__).warning("LoRA Drive authorization unavailable: %s", self._safe_error(exc))
            return None
        finally:
            storage.close()

    def _run(self, job: dict) -> dict:
        if is_reverse(job):
            return self._reverse_poll(job, _STAGE_TEXT)
        if is_caption(job):
            return self._caption_poll(job, _STAGE_TEXT)
        if is_training_job(job):
            return self._training_poll(job, _STAGE_TEXT)
        if float(job.get("poll_retry_at") or 0) > self.clock():
            return job
        lease = self._lease(job)
        if not lease:
            return self._begin_failure(job, "gpu_lease_missing", "GPU lease is missing")
        t_poll0 = time.monotonic()
        from .native_connection import SSH, resolve_lease_connection_mode

        if (
            resolve_lease_connection_mode(lease) == SSH
            and lease.get("ssh_host_pubkeys")
            and job.get("native_proxy_wait_started") is not None
            and lease.get("native_bootstrap_job_id") == job["id"]
            and (
                job.get("native_completed_artifacts") is not None
                or job.get("native_completed_outputs") is not None
            )
        ):
            # The completed control-plane result was already attested for this bootstrap.
            result = {
                "state": "completed",
                "execution_id": job["execution_id"],
                "timings": job.get("worker_timings"),
                "ssh_host_pubkeys": lease["ssh_host_pubkeys"],
            }
            if job.get("native_completed_artifacts") is not None:
                result["artifacts"] = job["native_completed_artifacts"]
            if job.get("native_completed_outputs") is not None:
                result["outputs"] = job["native_completed_outputs"]
        else:
            try:
                executor_job = {
                    **job,
                    "deadline_epoch": job.get("deadline_epoch")
                    if job.get("deadline_epoch") is not None
                    else lease.get("deadline_epoch"),
                }
                result = self._executor(job).poll(self._lease_handle(lease), executor_job)
            except Exception as exc:
                if self._provider_name(job) == "colab":
                    from .native_keepalive import record_runtime_check_hint

                    record_runtime_check_hint(self.store, lease["id"], job["owner_id"], now=self.clock())
                retries = int(job.get("poll_retry_count") or 0) + 1
                if isinstance(exc, MCPTransient) and retries <= 5:
                    return self._set_state(
                        job,
                        "running",
                        "GPU connection interrupted; retry pending",
                        poll_retry_count=retries,
                        poll_retry_at=self.clock() + min(2**retries, 30),
                    )
                return self._begin_failure(job, "gpu_poll_failed", self._safe_error(exc))
        poll_s = time.monotonic() - t_poll0
        current = self._get("jobs", job["id"], job["owner_id"])
        if current and current.get("cancel_requested") and current.get("error_code") == "CU_BALANCE_FLOOR_REACHED":
            return current
        if job.get("poll_retry_count") or job.get("poll_retry_at"):
            job = self._set_state(job, "running", "GPU connection recovered", poll_retry_count=0, poll_retry_at=0)
        if result.get("execution_id") not in {None, job.get("execution_id")}:
            return self._begin_failure(job, "gpu_execution_id_mismatch", "poll execution identity mismatch")
        if result.get("gpu_diagnostics") and (not job.get("gpu_reported") or not job.get("gpu_diagnostics")):
            job = self.store.record_gpu_diagnostics(job, result["gpu_diagnostics"]) or job
        # Persist immutable VM venv isolation & baseline digest onto lease and instance (Spec §3.3).
        if result.get("venv_isolated") is True or result.get("vm_baseline_digest"):
            baseline_digest = result.get("vm_baseline_digest")
            lease_iso_patch: dict[str, Any] = {}
            if result.get("venv_isolated") is True and lease.get("venv_isolated") is not True:
                lease_iso_patch["venv_isolated"] = True
            if isinstance(baseline_digest, str) and baseline_digest and not lease.get("vm_baseline_digest"):
                lease_iso_patch["vm_baseline_digest"] = baseline_digest
            if lease_iso_patch:
                lease = self._update("leases", lease["id"], lease_iso_patch, job.get("owner_id"))
            if job.get("instance_id"):
                inst_iso = self._get("instances", job["instance_id"], job.get("owner_id"))
                if inst_iso is not None:
                    inst_iso_patch: dict[str, Any] = {}
                    if result.get("venv_isolated") is True and inst_iso.get("venv_isolated") is not True:
                        inst_iso_patch["venv_isolated"] = True
                    if isinstance(baseline_digest, str) and baseline_digest and not inst_iso.get("vm_baseline_digest"):
                        inst_iso_patch["vm_baseline_digest"] = baseline_digest
                    if inst_iso_patch:
                        self._update("instances", job["instance_id"], inst_iso_patch, job.get("owner_id"))
        if result.get("clean_after_smoke") is not None and job.get("clean_after_smoke") != bool(
            result["clean_after_smoke"]
        ):
            job = self._update(
                "jobs", job["id"], {"clean_after_smoke": bool(result["clean_after_smoke"])}, job.get("owner_id")
            )
        state = result.get("state")
        timings = result.get("timings") if isinstance(result.get("timings"), dict) else None
        status_updated_at = result.get("status_updated_at")
        worker_age_s = (
            round(self.clock() - float(status_updated_at), 3)
            if isinstance(status_updated_at, (int, float))
            else None
        )
        if state == "completed":
            is_creation_api = bool((job.get("snapshot") or {}).get("creation_api"))
            raw_runtime = result.get("creation_runtime")
            if is_creation_api or (raw_runtime and job.get("creation_fingerprint") and job.get("instance_id")):
                runtime = raw_runtime if isinstance(raw_runtime, dict) else {}
                valid_runtime = (
                    runtime.get("instance_id") == job.get("instance_id")
                    and bool(runtime.get("process"))
                    and bool(runtime.get("environment"))
                    and runtime.get("workflow_sha256") == (job.get("snapshot") or {}).get("workflow_sha256")
                )
                if not valid_runtime:
                    if is_creation_api:
                        return self._begin_failure(job, "creation_runtime_missing", "ComfyUI 未返回有效的进程与环境记录")
                else:
                    runtime = {
                        **runtime,
                        "lease_id": lease["id"],
                        "fingerprint": job.get("creation_fingerprint"),
                        "workflow_key": job.get("workflow_key"),
                        "workflow_version": job.get("workflow_version"),
                        "devices": (job.get("gpu_diagnostics") or {}).get("devices", []),
                        "health_checked_at": self.clock(),
                    }
                    self._update("instances", job["instance_id"], {"creation_runtime": runtime}, job["owner_id"])
                    job = self._update("jobs", job["id"], {"creation_runtime": runtime}, job["owner_id"])
                    if job.get("warmup"):
                        if runtime.get("warmup_completed") is not True:
                            return self._begin_failure(job, "creation_warmup_incomplete", "预热图未完成")
                        return self._set_state(
                            job,
                            "cleaning_up",
                            "模型预热图已完成",
                            worker_timings=timings or {},
                            cleanup_final_state="completed",
                        )
            if (job.get("snapshot") or {}).get("native_comfy"):
                from app.config import settings

                from .native import model_storage, probe_ready

                t_ready0 = time.monotonic()
                if resolve_lease_connection_mode(lease) == SSH:
                    job, lease, failure = self._record_native_ssh_probe(job, lease, result)
                    if failure:
                        if failure.status == "pending":
                            return job
                        return self._fail_native_ssh(job, lease, failure.error_code, failure.error_message)
                readiness = probe_ready(self.store, job["owner_id"], lease)
                is_ready = readiness.status == "ready"
                if readiness.status == "terminal_error":
                    return self._fail_native_ssh(
                        job,
                        lease,
                        readiness.error_code,
                        readiness.error_message,
                        last_error=readiness.last_error_code,
                    )
                if readiness.error_code and not is_ready:
                    job = self._update("jobs", job["id"], {"native_ssh_last_error": readiness.error_code}, job["owner_id"])
                ready_s = time.monotonic() - t_ready0
                if not is_ready:
                    logging.getLogger(__name__).info(
                        "native_run_wait job=%s stage=%s poll_s=%.3f ready_s=%.3f worker_completed_age_s=%s",
                        job["id"],
                        job.get("stage"),
                        poll_s,
                        ready_s,
                        worker_age_s,
                    )
                    wait_started = job.get("native_proxy_wait_started") or self.clock()
                    wait_patch: dict[str, Any] = {
                        "stage": "native_tunnel",
                        "native_proxy_wait_started": wait_started,
                    }
                    if timings:
                        wait_patch["worker_timings"] = timings
                    if not job.get("native_proxy_wait_logged"):
                        self._event(job, "running", "等待代理健康检查及内部隧道鉴权验证", None)
                        wait_patch["native_proxy_wait_logged"] = True
                        return self._update("jobs", job["id"], wait_patch, job["owner_id"])
                    if job.get("native_proxy_wait_started") is None or (
                        timings and timings != job.get("worker_timings")
                    ):
                        return self._update("jobs", job["id"], wait_patch, job["owner_id"])
                    return job
                if job.get("native_proxy_wait_started") is not None:
                    extra_tunnel = max(0.0, self.clock() - float(job["native_proxy_wait_started"]))
                    timings = dict(timings or job.get("worker_timings") or {})
                    base_tunnel = float(timings.get("native_tunnel") or 0.0)
                    timings["native_tunnel"] = round(base_tunnel + extra_tunnel, 1)
                t_mark0 = time.monotonic()
                deadline = min(
                    float(lease["deadline_epoch"]),
                    float(job.get("native_session_deadline_epoch") or lease["deadline_epoch"]),
                )
                idle_minutes = (job.get("execution_policy") or {}).get(
                    "retain_idle_minutes", settings.native_comfy_idle_minutes
                )
                now_ready = self.clock()
                native_last_busy = now_ready
                inherited_idle: float | None = None
                if (
                    job.get("recovery_source") == "auto_recovery"
                    and job.get("recovery_was_busy") is False
                    and job.get("recovery_orig_idle_deadline_at") is not None
                ):
                    inherited_idle = min(float(job["recovery_orig_idle_deadline_at"]), deadline)
                    native_last_busy = inherited_idle - float(idle_minutes) * 60.0
                lease_ready_patch = {
                    "native_ready": True,
                    "native_last_busy": native_last_busy,
                    "native_bootstrap_job_id": job["id"],
                    "native_bootstrap_failed": False,
                    "native_model_storage": model_storage(job.get("execution_policy")),
                    "deadline_epoch": deadline,
                    "native_idle_minutes": idle_minutes,
                }
                pinned_drive = lease.get("native_drive_account_id") or job.get("native_drive_account_id")
                if not (isinstance(pinned_drive, str) and pinned_drive.strip()):
                    raw_drive = job.get("drive_account_id") or job.get("account_id")
                    if isinstance(raw_drive, str) and raw_drive.strip():
                        from .accounts import AccountService

                        pinned_drive = AccountService(self.store, job["owner_id"]).resolve_drive_account_id(
                            raw_drive.strip()
                        )
                if isinstance(pinned_drive, str) and pinned_drive.strip():
                    lease_ready_patch["native_drive_account_id"] = pinned_drive.strip()
                    lease_ready_patch["drive_account_id"] = pinned_drive.strip()
                if inherited_idle is not None:
                    lease_ready_patch["idle_deadline_at"] = inherited_idle
                with ExitStack() as stack:
                    if resolve_lease_connection_mode(lease) == SSH:
                        from .native_connection import NativeSshSessionRef
                        from .native_ssh import session_snapshot

                        if not stack.enter_context(self.db_store.dispatch_lock()):
                            return job
                        if not stack.enter_context(self.db_store.admission_lock(timeout=0.5)):
                            return job
                        current, deadline_now = session_snapshot(self.store, NativeSshSessionRef.from_lease(lease))
                        if not current or (deadline_now is not None and self.clock() >= deadline_now):
                            return job
                    lease = self._update("leases", lease["id"], lease_ready_patch, job["owner_id"])
                    inst_ready_patch: dict[str, Any] = {
                        "native_comfy": True,
                        "native_ready": True,
                        "native_bootstrap_failed": False,
                        "native_bootstrap_error": None,
                        "hard_deadline_at": deadline,
                    }
                    if inherited_idle is not None:
                        inst_ready_patch["idle_deadline_at"] = inherited_idle
                    inst_cur = None
                    was_transfer_native = False
                    if job.get("instance_id"):
                        inst_cur = self._get("instances", job["instance_id"], job["owner_id"])
                        if inst_cur and isinstance(inst_cur.get("transfer_state"), dict):
                            if inst_cur["transfer_state"].get("phase") == "native_bootstrapping":
                                was_transfer_native = True
                                inst_ready_patch["transfer_state"] = {
                                    **inst_cur["transfer_state"],
                                    "phase": "succeeded",
                                    "completed_at": now_ready,
                                    "error_code": None,
                                    "error_message": None,
                                }
                    updated_inst = self._update("instances", job["instance_id"], inst_ready_patch, job["owner_id"])
                    job = self._update(
                        "jobs",
                        job["id"],
                        {
                            "deadline_epoch": deadline,
                            "hard_deadline_at": deadline,
                            "native_proxy_wait_started": None,
                            "native_completed_artifacts": None,
                            "native_completed_outputs": None,
                        },
                        job["owner_id"],
                    )
                logging.getLogger(__name__).info(
                    "native_run_ready job=%s poll_s=%.3f ready_s=%.3f mark_ready_s=%.3f worker_completed_age_s=%s",
                    job["id"],
                    poll_s,
                    ready_s,
                    time.monotonic() - t_mark0,
                    worker_age_s,
                )
                from app import telegram_notify

                from . import native_config

                try:
                    ncfg = native_config.resolve(self.store, job["owner_id"], use_cache=True)
                    native_url = ncfg.native_comfy_url or None
                except Exception:
                    native_url = None
                telegram_notify.notify_native_lifecycle(
                    self.store,
                    job["owner_id"],
                    ready=True,
                    job=job,
                    instance=updated_inst or inst_cur,
                    native_url=native_url,
                    deadline_epoch=deadline,
                    idle_minutes=idle_minutes,
                    now=now_ready,
                )
                if was_transfer_native and isinstance(inst_cur, dict):
                    ts_info = inst_cur.get("transfer_state") or {}
                    telegram_notify.notify_transfer_result(
                        self.store,
                        job["owner_id"],
                        succeeded=True,
                        transfer_id=str(ts_info.get("transfer_id") or job.get("transfer_id") or job["id"]),
                        instance_id=job.get("instance_id"),
                        from_pool=ts_info.get("from_pool"),
                        to_pool="native",
                        now=now_ready,
                    )
            job = self._note_restored(job, lease, timings or {})
        elif poll_s >= 3.0:
            logging.getLogger(__name__).info(
                "gpu_poll_slow job=%s state=%s stage=%s poll_s=%.3f",
                job["id"],
                state,
                result.get("stage"),
                poll_s,
            )
        if state == "running":
            stage = result.get("stage")
            now_epoch = self.clock()
            raw_stage_started = result.get("stage_started")
            valid_stage_started = (
                float(raw_stage_started)
                if isinstance(raw_stage_started, (int, float))
                and not isinstance(raw_stage_started, bool)
                and raw_stage_started > 0
                and abs(now_epoch - float(raw_stage_started)) <= 3600
                else None
            )
            resolved_stage_started = (
                min(valid_stage_started, now_epoch) if valid_stage_started is not None else now_epoch
            )
            if stage in _STAGE_TEXT and stage != job.get("stage"):
                updated = self._update(
                    "jobs",
                    job["id"],
                    {"stage": stage, "stage_started": resolved_stage_started, "worker_timings": timings or {}},
                    job.get("owner_id"),
                )
                self._event(updated, "running", _STAGE_TEXT[stage], None)
                return updated
            patch: dict[str, Any] = {}
            if stage in _STAGE_TEXT and job.get("stage_started") is None:
                patch["stage_started"] = resolved_stage_started
            if timings and timings != job.get("worker_timings"):
                patch["worker_timings"] = timings
            if patch:
                return self._update("jobs", job["id"], patch, job.get("owner_id"))
            return job
        if state == "failed":
            detail = str(result.get("message") or "")[:1400]
            err_code = result.get("error_code", "gpu_execution_failed")
            if timings:
                job = self._update("jobs", job["id"], {"worker_timings": timings}, job.get("owner_id"))
            return self._begin_failure(
                job,
                err_code,
                "GPU execution failed" + (": " + detail if detail else ""),
            )
        if state != "completed":
            return self._begin_failure(job, "gpu_invalid_poll", "invalid GPU poll state")
        if "artifacts" in result:
            from app.config import settings as app_settings

            from .artifacts import LocalArtifactStore

            try:
                manifest = result["artifacts"]
                if not isinstance(manifest, list) or not 1 <= len(manifest) <= 100:
                    raise ComputeError("invalid artifact manifest count")
                if result.get("execution_id") != job.get("execution_id"):
                    raise ComputeError("artifact execution mismatch")
                art_store = LocalArtifactStore(app_settings.data_dir / "assets" / "artifacts")
                verified = []
                for item in manifest:
                    if not isinstance(item, dict) or (item.get("storage") or {}).get("provider") not in {"local", "mock"}:
                        raise ComputeError("unsupported output manifest storage")
                    verified_item, _ = art_store.verify_manifest(item, job["owner_id"], job["execution_id"])
                    verified.append(verified_item)
                return self._set_state(
                    job,
                    "uploading",
                    "GPU execution completed",
                    outputs=verified,
                    output_bytes=sum(int(item.get("size_bytes") or 0) for item in verified),
                    worker_timings=timings or {},
                )
            except Exception as exc:
                return self._begin_failure(job, "gpu_output_invalid", self._safe_error(exc))
        raw_outputs = result.get("outputs")
        if not isinstance(raw_outputs, list) or not raw_outputs:
            return self._begin_failure(job, "gpu_empty_outputs", "GPU execution produced no outputs")
        # Job snapshots are JSON columns. Keep binary provider outputs durable
        # without ever putting raw bytes or more than 100MB into the database.
        try:
            outputs, total = encode_inline_outputs(raw_outputs, max_bytes=MAX_OUTPUT_BYTES)
        except (ValueError, TypeError, ComputeError) as exc:
            return self._begin_failure(job, "gpu_output_invalid", self._safe_error(exc))
        return self._set_state(
            job,
            "uploading",
            "GPU execution completed",
            outputs=outputs,
            output_bytes=total,
            worker_timings=timings or {},
        )

    def _result_metadata(self, job: dict) -> dict:
        return build_result_metadata(job)

    def _write_local_metadata(self, job: dict, metadata: dict) -> dict:
        from app.config import settings

        root = Path(settings.data_dir) / "gpu-results" / job["owner_id"] / job["id"]
        root.mkdir(parents=True, exist_ok=True)
        target = root / "metadata.json"
        content = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        tmp = target.with_suffix(".partial")
        tmp.write_bytes(content)
        tmp.replace(target)
        return {
            "filename": "metadata.json",
            "storage_key": str(target),
            "sha256": hashlib.sha256(content).hexdigest(),
            "mime": "application/json",
            "metadata": metadata,
        }

    def _upload(self, job: dict) -> dict:
        from .node_persistence import env_flag

        outputs, assets = job.get("outputs") or [], []
        report = None
        native_boot = bool((job.get("snapshot") or {}).get("native_comfy"))
        skip_native_drive = native_boot and env_flag("NATIVE_FAST_CONTROL_PLANE", True)
        owns_storage = False
        if self.storage_factory:
            storage = self._factory(self.storage_factory, job)
        elif not skip_native_drive and os.getenv("GPU_STORAGE", "local").strip().lower() == "drive":
            from .drive import DriveStorage

            storage = DriveStorage(job, self.store)
            owns_storage = True
        else:
            storage = None
        result_metadata = self._result_metadata(job)
        metadata_record = None
        try:
            for index, output in enumerate(outputs):
                if "storage" in output:
                    from app.config import settings as app_settings

                    from .artifacts import LocalArtifactStore

                    art_store = LocalArtifactStore(app_settings.data_dir / "assets" / "artifacts")
                    verified, data_path = art_store.verify_manifest(output, job["owner_id"], job.get("execution_id") or "")
                    content = data_path.read_bytes()
                    mime = verified.get("mime") or output.get("mime") or "application/octet-stream"
                    if mime == "application/json":
                        # Native readiness / diagnostic report JSON: persist as asset metadata row directly.
                        aid = verified["artifact_id"]
                        existing = self.db_store.get("assets", aid, job["owner_id"])
                        if existing:
                            assets.append(existing)
                        else:
                            assets.append(
                                self.db_store.create(
                                    "assets",
                                    job["owner_id"],
                                    {
                                        "id": aid,
                                        "filename": verified["filename"],
                                        "mime": mime,
                                        "size_bytes": verified["size_bytes"],
                                        "sha256": verified["sha256"],
                                        "execution_id": job.get("execution_id"),
                                        "gpu_job_id": job["id"],
                                        "source_job_id": job["id"],
                                        "storage": verified.get("storage"),
                                        "metadata": result_metadata,
                                    },
                                    project_id=job.get("project_id"),
                                    record_id=aid,
                                )
                            )
                        continue
                    output = {
                        **output,
                        "filename": verified.get("filename") or output.get("filename") or "output.bin",
                        "mime": mime,
                        "content": content,
                    }
                content = output.get("content", b"")
                if output.get("content_encoding") == "base64":
                    content = base64.b64decode(content, validate=True)
                elif isinstance(content, str):
                    content = content.encode()
                if (
                    not isinstance(content, (bytes, bytearray))
                    or not content
                    or len(content) > MAX_OUTPUT_BYTES
                ):
                    raise ComputeError("GPU output exceeds 100MB or is empty")
                metadata = {**result_metadata, **dict(output.get("metadata") or {})}
                if self._provider_name(job) == "mock":
                    metadata["mock"] = True
                else:
                    metadata.pop("mock", None)
                if storage is not None:
                    key = f"outputs/{job['id']}/{index}-{output.get('filename', 'output')}"
                    cloud_record = storage.put(
                        key, bytes(content), output.get("mime", "application/octet-stream")
                    )
                    if not (isinstance(cloud_record, dict) and cloud_record.get("verified") is True):
                        if not storage.verify(cloud_record, bytes(content)):
                            raise ComputeError("stored GPU output failed verification")
                    metadata = {**metadata, "cloud_record": cloud_record}
                from app.storage import save_asset

                assets.append(
                    save_asset(
                        self.db_store,
                        job["owner_id"],
                        job.get("project_id"),
                        bytes(content),
                        output.get("filename", "output"),
                        job["id"],
                        metadata,
                    )
                )
            metadata_content = json.dumps(
                result_metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
            if storage is not None:
                metadata_record = storage.put(
                    f"outputs/{job['id']}/metadata.json", metadata_content, "application/json"
                )
                if not (isinstance(metadata_record, dict) and metadata_record.get("verified") is True):
                    if not storage.verify(metadata_record, metadata_content):
                        raise ComputeError("stored GPU metadata failed verification")
            else:
                metadata_record = self._write_local_metadata(job, result_metadata)
        except Exception as exc:
            attempts = int(job.get("upload_attempts") or 0) + 1
            if attempts >= 3:
                return self._begin_failure(job, "gpu_upload_failed", self._safe_error(exc))
            return self._update("jobs", job["id"], {"upload_attempts": attempts}, job.get("owner_id"))
        finally:
            if owns_storage and hasattr(storage, "close"):
                storage.close()
        # Drive metadata file IDs are not authenticated application asset IDs.
        output_asset_ids = [a.get("id") for a in assets if a.get("id")]
        if metadata_record:
            assets.append(metadata_record)
        return self._set_state(
            job,
            "cleaning_up",
            "GPU outputs persisted",
            outputs=[],
            output_asset_ids=output_asset_ids,
            persisted_outputs=assets,
            **({"prep_report": report} if report is not None else {}),
            cleanup_final_state="completed",
        )
