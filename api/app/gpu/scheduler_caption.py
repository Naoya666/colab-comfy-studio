"""Batch dataset captioning execution, replayable drain, and cleanup mixin for the shared scheduler."""

from __future__ import annotations

import logging
import math
from typing import Any

from ..common import APIError
from ..db import utc_isoformat, utcnow
from . import reverse_borrow
from .caption_service import (
    compute_caption_run_four_states,
    is_public_site_url,
    sign_caption_download_url,
)
from .colab import RUNTIME_MISSING
from .drive import DriveStorage
from .mcp import MCPTransient
from .reverse_models import MODELS
from .train_repository import TrainRepository

log = logging.getLogger(__name__)

_DRIVE_TOKEN_REFRESH_INTERVAL_SECONDS = 45 * 60  # 45 minutes per Spec 4.3.3

_CAPTION_WORKER_ERRORS = {
    "reverse_artifact_checksum_mismatch": "打标模型或运行时文件的校验未通过",
    "reverse_disk_insufficient": "实例剩余磁盘空间不足，无法下载打标模型",
    "reverse_vram_insufficient": "实例可用显存不足，无法运行所选打标模型",
    "reverse_comfy_queue_busy": "创作实例的 ComfyUI 队列已开始运行",
    "native_queue_became_busy": "原生 ComfyUI 队列已开始运行，借用已中止",
    "reverse_comfy_unreachable": "无法确认实例上的 ComfyUI 队列状态",
    "caption_worker_exited": "批量打标进程提前退出",
    "llama_server_binary_missing": "远端未找到 llama-server 可执行文件",
    "llama_server_start_timeout": "远端 llama-server 启动超时",
    "caption_engine_invalid": "批量打标引擎配置无效",
}

CAPTION_STAGE_TEXT = {
    "caption_prepare_runtime": "准备批量打标运行环境",
    "caption_download_model": "下载和校验打标模型",
    "caption_model_reuse": "复用打标模型缓存",
    "caption_free_memory": "释放显存并校验算力",
    "caption_load_model": "常驻加载打标模型",
    "caption_infer": "执行批量打标推理",
    "caption_draining": "确认末批打标结果落库",
}


def is_caption(job: dict[str, Any] | None) -> bool:
    return bool(isinstance(job, dict) and job.get("job_kind") == "dataset_caption")


def borrowed_native_caption(job: dict[str, Any] | None) -> bool:
    return is_caption(job) and job.get("cu_accounting_mode") == "native_session_reference"


def caption_job_model_keys(job: dict[str, Any]) -> list[str]:
    req = job.get("caption_request") or {}
    keys = [str(k) for k in (req.get("model_keys") or []) if k in MODELS]
    if keys:
        return keys
    out = []
    for key_field in ("wd14_model_key", "vlm_model_key"):
        val = req.get(key_field)
        if val and val in MODELS and val not in out:
            out.append(val)
    return out


class SchedulerCaptionMixin:
    """Scheduler lifecycle hooks for `dataset_caption` jobs."""

    def _caption_train_repo(self) -> TrainRepository:
        return TrainRepository(self.db_store)

    def _caption_drive_access_token(self, job: dict[str, Any]) -> str | None:
        if self._provider_name(job) != "colab":
            return None
        try:
            storage = DriveStorage.open_for_recorded_account(
                job,
                self.store,
                job["owner_id"],
                job.get("drive_account_id"),
            )
            try:
                return storage._access_token()
            finally:
                storage.close()
        except Exception as exc:
            log.warning("caption Drive access token unavailable for job %s (%s)", job.get("id"), type(exc).__name__)
            return None

    def _caption_start(self, job: dict[str, Any]) -> dict[str, Any]:
        lease = self._lease(job)
        if not lease or not lease.get("handle") or lease.get("state") == "deleted":
            return self._begin_failure(job, "caption_lease_missing", "批量打标实例租约已失效")
        try:
            job = self.store.prepare_execution(job["id"], job["owner_id"], lease["id"], self.clock())
        except (KeyError, ValueError) as exc:
            return self._begin_failure(job, "caption_execution_prepare_failed", str(exc))

        execution_id = job["execution_id"]
        execution = self._get("executions", execution_id, job["owner_id"])
        train_repo = self._caption_train_repo()
        run_id = job.get("caption_run_id")
        run = train_repo.get_caption_run(job["owner_id"], run_id) if run_id else None
        if not run:
            return self._begin_failure(job, "caption_run_missing", "批量打标进度记录不存在")

        if execution and execution.get("state") == "starting":
            try:
                current = self._get("jobs", job["id"], job["owner_id"]) or job
                if current.get("cancel_requested"):
                    return current
                from .model_download_priority import get_model_download_priority

                download_priority = get_model_download_priority(self.store, job["owner_id"])
                use_signed_url = is_public_site_url()
                req = dict(job.get("caption_request") or {})
                ttl = max(3600, int(job.get("max_runtime_minutes") or 60) * 60 + 1800)
                items_payload: list[dict[str, Any]] = []
                for tgt in run.get("target_items") or []:
                    entry = {
                        "item_id": tgt.get("item_id"),
                        "drive_file_id": tgt.get("drive_file_id"),
                        "filename": tgt.get("filename"),
                        "mime": tgt.get("mime"),
                    }
                    if use_signed_url and tgt.get("drive_file_id"):
                        entry["download_url"] = sign_caption_download_url(
                            job["id"],
                            str(tgt["drive_file_id"]),
                            ttl_seconds=ttl,
                            now_epoch=self.clock(),
                        )
                    items_payload.append(entry)

                secrets: dict[str, Any] = {}
                token_issued_at = None
                if not use_signed_url:
                    tok = self._caption_drive_access_token(job)
                    if tok:
                        secrets["drive_token"] = tok
                        token_issued_at = self.clock()
                drive_cache = self._reverse_cache(job)
                if drive_cache:
                    secrets["drive_cache"] = drive_cache

                worker_payload = {
                    "engine": req.get("engine"),
                    "wd14_model_key": req.get("wd14_model_key"),
                    "vlm_model_key": req.get("vlm_model_key"),
                    "trigger_word": req.get("trigger_word") or "",
                    "prepend_trigger": bool(req.get("prepend_trigger", False)),
                    "rgba_bg_color": req.get("rgba_bg_color") or "#FFFFFF",
                    "system_prompt": req.get("system_prompt") or "",
                    "user_prompt": req.get("user_prompt") or "",
                    "wd14_params": req.get("wd14_params") or {},
                    "flush_size": int(req.get("flush_size") or 5),
                    "effective_spec": req.get("effective_spec"),
                    "borrowed_native": bool(req.get("borrowed_native")),
                    "download_priority": download_priority,
                    "download_channel": "signed_public_url" if use_signed_url else "short_lived_drive_token",
                    "items": items_payload,
                }
                self._executor(job).start_caption(
                    self._lease_handle(lease),
                    job,
                    execution_id,
                    worker_payload,
                    secrets=secrets,
                )
                if token_issued_at is not None:
                    job = self._update(
                        "jobs",
                        job["id"],
                        {
                            "caption_drive_token_issued_at": token_issued_at,
                            "caption_download_channel": "short_lived_drive_token",
                        },
                        job["owner_id"],
                    )
                else:
                    job = self._update(
                        "jobs",
                        job["id"],
                        {"caption_download_channel": "signed_public_url" if use_signed_url else "mock"},
                        job["owner_id"],
                    )
            except APIError as exc:
                return self._begin_failure(job, exc.code, exc.message)
            except Exception as exc:
                log.warning("caption start failed for job %s: %s", job.get("id"), exc)
                return self._begin_failure(job, "caption_start_failed", "批量打标启动失败，正在确认远端进程状态")
            self._update("executions", execution_id, {"state": "running"}, job["owner_id"])

        train_repo.update_caption_run(
            job["owner_id"],
            run["id"],
            {
                "execution_id": execution_id,
                "stage": "caption_prepare_runtime",
                "stage_detail": "批量打标已启动，正在准备环境…",
            },
            state="running",
        )
        if not borrowed_native_caption(job):
            job = self._mark_instance("job_busy", job)
        return self._set_state(
            job,
            "running",
            "批量打标已启动",
            stage="caption_prepare_runtime",
            stage_started=self.clock(),
            stage_progress=0.0,
            stage_detail="正在准备批量打标运行环境…",
        )

    def _caption_poll(self, job: dict[str, Any], stage_text: dict[str, str]) -> dict[str, Any]:
        if float(job.get("poll_retry_at") or 0) > self.clock():
            return job
        lease = self._lease(job)
        if not lease or not lease.get("handle") or lease.get("state") == "deleted":
            return self._begin_failure(job, "caption_lease_missing", "批量打标实例租约已失效")

        train_repo = self._caption_train_repo()
        run_id = job.get("caption_run_id")
        run = train_repo.get_caption_run(job["owner_id"], run_id) if run_id else None
        if not run:
            return self._begin_failure(job, "caption_run_missing", "批量打标进度记录不存在")

        current_acked = int(run.get("acked_seq") or 0)
        known_final_seq = run.get("final_seq")
        draining_finish = bool(known_final_seq is not None and current_acked >= int(known_final_seq))

        # Intranet channel: refresh short-lived drive.file access token if > 45 minutes elapsed
        refreshed_token = None
        if (
            not draining_finish
            and job.get("caption_download_channel") == "short_lived_drive_token"
            and self._provider_name(job) == "colab"
        ):
            issued_at = float(job.get("caption_drive_token_issued_at") or 0)
            if issued_at > 0 and (self.clock() - issued_at) >= _DRIVE_TOKEN_REFRESH_INTERVAL_SECONDS:
                refreshed_token = self._caption_drive_access_token(job)
                if refreshed_token:
                    job = self._update(
                        "jobs",
                        job["id"],
                        {"caption_drive_token_issued_at": self.clock()},
                        job["owner_id"],
                    )

        try:
            result = self._executor(job).poll_caption(
                self._lease_handle(lease),
                job,
                after_seq=current_acked,
                acked_seq=current_acked,
                finish=draining_finish,
                refreshed_drive_token=refreshed_token,
            )
        except Exception as exc:
            tries = int(job.get("poll_retry_count") or 0) + 1
            if isinstance(exc, MCPTransient) and tries <= 5:
                return self._set_state(
                    job,
                    "running",
                    "批量打标连接中断，正在重试",
                    poll_retry_count=tries,
                    poll_retry_at=self.clock() + min(2**tries, 30),
                )
            return self._begin_failure(job, "caption_poll_failed", "无法读取远端批量打标状态")

        if result.get("execution_id") != job["execution_id"]:
            return self._begin_failure(job, "caption_execution_id_mismatch", "批量打标执行标识不匹配")

        # 1. Atomically drain & commit any pending_results FIRST (even if worker failed/exited/cancelled!)
        pending = result.get("pending_results")
        pending_list = pending if isinstance(pending, list) else []
        has_more = bool(result.get("has_more_results"))
        raw_final_seq = result.get("final_seq")
        final_seq = int(raw_final_seq) if isinstance(raw_final_seq, int) and not isinstance(raw_final_seq, bool) else None
        raw_tail_log = result.get("tail_log")
        tail_log = raw_tail_log if isinstance(raw_tail_log, list) else None

        raw_progress = result.get("stage_progress")
        stage_progress = (
            round(float(raw_progress), 1)
            if isinstance(raw_progress, (int, float))
            and not isinstance(raw_progress, bool)
            and math.isfinite(float(raw_progress))
            and 0.0 <= float(raw_progress) <= 100.0
            else None
        )
        raw_detail = result.get("stage_detail")
        stage_detail = raw_detail.strip()[:200] if isinstance(raw_detail, str) and raw_detail.strip() else None
        stage = result.get("stage")
        engine_name = (job.get("caption_request") or {}).get("engine") or "auto"

        applied = train_repo.apply_caption_results_batch_atomic(
            job["owner_id"],
            run["id"],
            pending_list,
            tail_log=tail_log,
            stage=stage if isinstance(stage, str) else None,
            stage_progress=stage_progress,
            stage_detail=stage_detail,
            final_seq=final_seq,
            caption_source=f"caption:{engine_name}",
            execution_id=job["execution_id"],
        )
        run = applied["run"]
        new_acked = int(applied["acked_seq"])
        four = compute_caption_run_four_states(run)

        patch: dict[str, Any] = {
            "poll_retry_count": 0,
            "poll_retry_at": 0,
            "caption_summary": {
                **(job.get("caption_summary") or {}),
                "acked_seq": new_acked,
                "final_seq": run.get("final_seq"),
                "completed_count": four["completed_count"],
                "conflict_count": four["conflict_count"],
                "failed_count": four["failed_count"],
                "unacked_count": four["unacked_count"],
            },
        }
        timings = result.get("timings")
        if isinstance(timings, dict) and timings != job.get("worker_timings"):
            patch["worker_timings"] = timings
        merged_stages = {**stage_text, **CAPTION_STAGE_TEXT}
        if stage in merged_stages and stage != job.get("stage"):
            patch.update(stage=stage, stage_started=self.clock())
            self._event(job, "running", merged_stages[stage])
        if stage_progress is not None:
            patch["stage_progress"] = stage_progress
        if stage_detail is not None:
            patch["stage_detail"] = stage_detail

        current = self._get("jobs", job["id"], job["owner_id"]) or job
        if current.get("cancel_requested"):
            self._update("jobs", job["id"], patch, job["owner_id"])
            return current

        remote_state = str(result.get("state") or "running")
        process_exited = result.get("process_exited") is True
        input_cleaned = result.get("input_cleaned") is True
        effective_final_seq = run.get("final_seq")

        # Strict Drain Order Step ①: if more results remain OR acked_seq < final_seq, keep draining!
        if has_more or (effective_final_seq is not None and new_acked < int(effective_final_seq)):
            # If the worker crashed before delivering up to final_seq and no more lines exist in jsonl
            if process_exited and not has_more and not pending_list:
                # Worker exited with incomplete results; transition to failure/partial_interrupted
                pass
            else:
                patch["stage"] = "caption_draining" if effective_final_seq is not None else patch.get("stage", job.get("stage"))
                patch["stage_detail"] = f"正在确认落库结果（{new_acked}/{effective_final_seq or four['total_count']}）…"
                return self._update("jobs", job["id"], patch, job["owner_id"])

        # Failure path (after draining all available results above!)
        if remote_state == "failed":
            now = self.clock()
            seconds = max(0, now - float(job.get("execution_started_at") or now))
            patch.update(
                execution_ended_at=now,
                execution_seconds=seconds,
                stage_progress=None,
                stage_detail=None,
            )
            if process_exited and input_cleaned:
                patch["caption_execution_exited"] = True
            if borrowed_native_caption(job):
                rate = job.get("unit_rate")
                patch["estimated_reference_cu"] = round(seconds / 60 * rate, 4) if rate is not None else None
            job = self._update("jobs", job["id"], patch, job["owner_id"])
            train_repo.update_caption_run(
                job["owner_id"],
                run["id"],
                {"failed_at": utc_isoformat(utcnow())},
                state="partial_interrupted" if new_acked > 0 else "failed",
            )
            code = result.get("error_code") or "caption_worker_failed"
            return self._begin_failure(
                job,
                code,
                _CAPTION_WORKER_ERRORS.get(code, result.get("error_message") or "批量打标执行失败"),
            )

        # Normal completion path: STRICT DRAIN ORDER (Spec 4.3.3)
        # ① acked_seq == final_seq (and not has_more)
        # ② Explicitly tell remote finish=True with latest acked_seq AND confirm process_exited && input_cleaned
        # ③ Only then transition to cleaning_up to release VM / return borrowed native fence!
        all_drained = bool(
            effective_final_seq is not None
            and new_acked >= int(effective_final_seq)
            and not has_more
        )
        if not all_drained:
            if process_exited:
                # Worker died prematurely before writing final_seq
                train_repo.update_caption_run(
                    job["owner_id"],
                    run["id"],
                    {"failed_at": utc_isoformat(utcnow())},
                    state="partial_interrupted" if new_acked > 0 else "failed",
                )
                return self._begin_failure(job, "caption_worker_exited", "批量打标进程提前退出，已完成部分已安全落库，可一键续跑")
            return self._update("jobs", job["id"], patch, job["owner_id"])

        # Step ②: confirm acked_seq == final_seq delivered AND process_exited && input_cleaned!
        if not (process_exited and input_cleaned):
            # Immediately send final ack + finish signal so worker prunes & exits without waiting an extra long poll
            try:
                ack_res = self._executor(job).poll_caption(
                    self._lease_handle(lease),
                    job,
                    after_seq=new_acked,
                    acked_seq=new_acked,
                    finish=True,
                )
                process_exited = ack_res.get("process_exited") is True
                input_cleaned = ack_res.get("input_cleaned") is True
            except Exception:
                process_exited = False
                input_cleaned = False

        if not (process_exited and input_cleaned):
            # Stay running until remote process (incl. llama-server) exits and temp dir is cleaned!
            patch["stage"] = "caption_draining"
            patch["stage_detail"] = "全部结果已落库，等待远端打标进程与临时文件彻底清理…"
            return self._update("jobs", job["id"], patch, job["owner_id"])

        # Step ③: Both ① (acked_seq == final_seq) and ② (process_exited && input_cleaned) confirmed!
        now = self.clock()
        seconds = max(0, now - float(job.get("execution_started_at") or now))
        patch.update(
            caption_execution_exited=True,
            reverse_execution_exited=True,
            execution_ended_at=now,
            execution_seconds=seconds,
            stage_progress=None,
            stage_detail=None,
            cleanup_final_state="completed",
            requested_outcome="completed",
        )
        if borrowed_native_caption(job):
            rate = job.get("unit_rate")
            patch["estimated_reference_cu"] = round(seconds / 60 * rate, 4) if rate is not None else None
        cached = result.get("cached_reverse_models")
        if isinstance(cached, list) and job.get("instance_id"):
            self._update(
                "instances",
                job["instance_id"],
                {"cached_reverse_models": [key for key in MODELS if key in cached]},
                job["owner_id"],
            )
        train_repo.update_caption_run(
            job["owner_id"],
            run["id"],
            {
                "stage": "caption_infer",
                "stage_progress": 100.0,
                "stage_detail": f"批量打标完成（成功 {four['completed_count']}，冲突 {four['conflict_count']}，失败 {four['failed_count']}）",
                "completed_at": utc_isoformat(utcnow()),
            },
            state="completed",
        )
        job = self._set_state(job, "cleaning_up", "批量打标结果已全部落库，正在释放算力", **patch)
        return self._cleanup(job)

    def _caption_cleanup(self, job: dict[str, Any], lease: dict[str, Any] | None) -> tuple[dict[str, Any], bool]:
        """Enforce strict process_exited && input_cleaned verification before releasing VM or native borrow fence."""
        owner = job["owner_id"]
        native = borrowed_native_caption(job)
        execution = job.get("execution_id")
        train_repo = self._caption_train_repo()
        run_id = job.get("caption_run_id")
        run = train_repo.get_caption_run(owner, run_id) if run_id else None

        # Best-effort final drain on cancel/failure before killing remote process
        if (
            execution
            and run
            and not job.get("caption_execution_exited")
            and lease
            and lease.get("handle")
            and lease.get("state") != "deleted"
        ):
            try:
                cur_acked = int(run.get("acked_seq") or 0)
                drain_res = self._executor(job).poll_caption(
                    self._lease_handle(lease),
                    job,
                    after_seq=cur_acked,
                    acked_seq=cur_acked,
                    finish=True,
                )
                pending = drain_res.get("pending_results")
                if isinstance(pending, list) and pending:
                    engine_name = (job.get("caption_request") or {}).get("engine") or "auto"
                    applied = train_repo.apply_caption_results_batch_atomic(
                        owner,
                        run["id"],
                        pending,
                        tail_log=drain_res.get("tail_log") if isinstance(drain_res.get("tail_log"), list) else None,
                        caption_source=f"caption:{engine_name}",
                    )
                    run = applied["run"]
            except Exception:
                pass

        confirmed = not execution or job.get("caption_execution_exited") is True
        if not confirmed and lease and lease.get("handle") and lease.get("state") != "deleted":
            try:
                res = self._executor(job).cancel_caption_execution(self._lease_handle(lease), job, execution)
                confirmed = res.get("process_exited") is True and res.get("input_cleaned") is True
            except Exception:
                confirmed = False

        gone = (lease or {}).get("state") == "deleted" or (lease or {}).get("remote_delete_source") == RUNTIME_MISSING
        if native and not confirmed and not gone:
            return self._set_state(
                job,
                "cleanup_pending",
                "正在确认原生实例上的批量打标进程（含 llama-server）完全退出与清理",
                cleanup_next_epoch=self.clock() + 10,
                error_message="原生写入暂时保留互斥，等待远端打标进程退出与临时文件清空",
            ), True

        if not native and not confirmed and lease and not gone:
            self._update("leases", lease["id"], {"force_stop": True}, owner)

        if confirmed and not job.get("caption_execution_exited"):
            ended = self.clock()
            seconds = max(0, ended - float(job.get("execution_started_at") or ended))
            patch: dict[str, Any] = {
                "caption_execution_exited": True,
                "reverse_execution_exited": True,
                "execution_ended_at": ended,
                "execution_seconds": seconds,
            }
            if native and job.get("unit_rate") is not None:
                patch["estimated_reference_cu"] = round(seconds / 60 * job["unit_rate"], 4)
            job = self._update("jobs", job["id"], patch, owner)

        outcome = job.get("cleanup_final_state") or job.get("requested_outcome") or "failed"
        if run and run.get("state") not in {"completed", "cancelled", "failed", "partial_interrupted"}:
            acked = int(run.get("acked_seq") or 0)
            if outcome == "completed":
                run_state = "completed"
            elif outcome == "cancelled":
                run_state = "cancelled"
            else:
                run_state = "partial_interrupted" if acked > 0 else "failed"
            train_repo.update_caption_run(owner, run["id"], {}, state=run_state)

        if not native:
            return job, False

        if execution:
            self._update("executions", execution, {"state": outcome, "finished_at": self.clock()}, owner)
        try:
            reverse_borrow.release(self.store, owner, job["instance_id"], job["lease_id"], job["id"])
        except APIError:
            return job, True
        return self._finish_cleanup(
            job,
            outcome,
            "批量打标结束，原生实例已归还",
            runtime_deleted=gone,
            **({"error_code": None, "error_message": None} if outcome in {"completed", "cancelled"} else {}),
        ), True
