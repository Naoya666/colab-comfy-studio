"""Image reversal execution and cleanup for the shared scheduler."""
from __future__ import annotations

import json
import logging
import math

from ..common import APIError
from ..reverse_stage import delete_stage, read_job_image, sweep_stages
from . import reverse_borrow
from .colab import RUNTIME_MISSING
from .json_prompt import parse_json_prompt
from .mcp import MCPTransient
from .reverse_models import MODELS, combine_prompt_parts

_WORKER_ERRORS = {
    "reverse_artifact_checksum_mismatch": "反推模型或运行时文件的校验未通过",
    "reverse_disk_insufficient": "实例剩余磁盘空间不足，无法下载反推文件",
    "reverse_vram_insufficient": "实例可用显存不足，无法运行所选反推模型",
    "reverse_comfy_queue_busy": "创作实例的 ComfyUI 队列已开始运行",
    "native_queue_became_busy": "原生 ComfyUI 队列已开始运行，借用已中止",
    "reverse_comfy_unreachable": "无法确认实例上的 ComfyUI 队列状态",
    "reverse_worker_exited": "反推进程提前退出",
    "reverse_empty_result": "反推模型未返回提示词，请尝试另一种输出风格或模型",
}


def is_reverse(job):
    return job.get("job_kind") == "image_reverse"


def borrowed_native(job):
    return is_reverse(job) and job.get("cu_accounting_mode") == "native_session_reference"


def clean_result(job, result):
    if not isinstance(result, dict) or len(json.dumps(result).encode()) > 262144:
        raise ValueError("反推结果超过大小限制或格式无效")
    text = result.get("prompt_text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("反推模型未返回提示词")
    request = job["reverse_request"]
    style = request["output_style"]
    tag_model_key = request.get("tag_model_key")
    caption_text = tags_text = None
    prompt_text = text.strip()
    if tag_model_key:
        raw_caption = result.get("caption_text")
        raw_tags = result.get("tags_text")
        if not isinstance(raw_caption, str) or not raw_caption.strip():
            raise ValueError("反推模型未返回自然语言描述")
        if not isinstance(raw_tags, str) or not raw_tags.strip():
            raise ValueError("反推模型未返回 Danbooru 标签")
        caption_text = raw_caption.strip()
        tags_text = raw_tags.strip()
        prompt_text = combine_prompt_parts(caption_text, tags_text)
    parsed = valid = None
    if style == "workflow_json":
        try:
            parsed = parse_json_prompt(text)
            valid = True
        except (ValueError, RecursionError):
            valid = False
    seconds = result.get("inference_seconds")
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        seconds = None
    tags = result.get("tags")
    fmt = "dual" if tag_model_key else "json" if style == "workflow_json" else "tags" if style == "danbooru_tags" else "text"
    return {
        "prompt_text": prompt_text, "caption_text": caption_text, "tags_text": tags_text,
        "format": fmt, "parsed_json": parsed, "json_valid": valid,
        "tags": tags if isinstance(tags, list) else None, "inference_seconds": seconds,
        "engine": MODELS[request["model_key"]]["engine"], "model_key": request["model_key"],
        "tag_model_key": tag_model_key,
        "tag_model_label": MODELS[tag_model_key]["label"] if tag_model_key in MODELS else request.get("tag_model_label"),
        "tag_engine": MODELS[tag_model_key]["engine"] if tag_model_key in MODELS else None,
        "output_style": style,
    }


class SchedulerReverseMixin:
    def _reverse_delete_input(self, job):
        if is_reverse(job) and job.get("reverse_stage_id"):
            delete_stage(self.db_store, job["owner_id"], job["reverse_stage_id"], job_id=job["id"])

    def _reverse_watchdog(self):
        now = self.clock()
        if now - getattr(self, "_last_reverse_sweep", -float("inf")) < 300:
            return
        sweep_stages(self.db_store, now)
        for lease in self._list("leases"):
            job_id = lease.get("reverse_borrow_job_id")
            if not job_id or now - float(lease.get("reverse_borrow_epoch") or 0) < 90:
                continue
            job = self._get("jobs", job_id, lease["owner_id"])
            if job and job.get("state") not in {"completed", "failed", "failed_final", "cancelled"}:
                continue
            execution = lease.get("reverse_borrow_execution_id")
            if execution and not (job or {}).get("reverse_execution_exited") and lease.get("state") != "deleted":
                if not lease.get("handle"):
                    continue
                try:
                    adapter_job = job or {"id": job_id, "owner_id": lease["owner_id"],
                                          "account_id": lease.get("account_id"), "provider": lease.get("provider")}
                    result = self._executor(adapter_job).cancel_reverse_execution(
                        self._lease_handle(lease), adapter_job, execution,
                    )
                    if result.get("process_exited") is not True or result.get("input_cleaned") is not True:
                        continue
                except Exception:
                    continue
            try:
                reverse_borrow.release(self.store, lease["owner_id"], lease.get("instance_id"), lease["id"], job_id)
            except APIError:
                continue
        self._last_reverse_sweep = now

    def _reverse_cache(self, job):
        if self._provider_name(job) != "colab":
            return None
        try:
            from .drive import DriveStorage

            return DriveStorage(job, self.store).reverse_cache()
        except Exception as exc:
            logging.getLogger(__name__).warning("reverse Drive cache unavailable (%s)", type(exc).__name__)
            return None

    def _reverse_start(self, job):
        lease = self._lease(job)
        if not lease or not lease.get("handle") or lease.get("state") == "deleted":
            return self._begin_failure(job, "reverse_lease_missing", "反推实例租约已失效")
        try:
            job = self.store.prepare_execution(job["id"], job["owner_id"], lease["id"], self.clock())
        except (KeyError, ValueError) as exc:
            return self._begin_failure(job, "reverse_execution_prepare_failed", str(exc))
        execution_id = job["execution_id"]
        execution = self._get("executions", execution_id, job["owner_id"])
        if execution and execution.get("state") == "starting":
            try:
                image = read_job_image(self.db_store, job)
                current = self._get("jobs", job["id"], job["owner_id"]) or job
                if current.get("cancel_requested"):
                    return current
                self._executor(job).start_reverse(self._lease_handle(lease), job, execution_id, image,
                                                  drive_cache=self._reverse_cache(job))
            except APIError as exc:
                return self._begin_failure(job, exc.code, exc.message)
            except Exception:
                return self._begin_failure(job, "reverse_start_failed", "反推启动失败，正在确认远端进程状态")
            self._update("executions", execution_id, {"state": "running"}, job["owner_id"])
        if not borrowed_native(job):
            job = self._mark_instance("job_busy", job)
        return self._set_state(job, "running", "图片反推已启动", stage="reverse_prepare_runtime")

    def _reverse_poll(self, job, stage_text):
        if float(job.get("poll_retry_at") or 0) > self.clock():
            return job
        lease = self._lease(job)
        if not lease or not lease.get("handle") or lease.get("state") == "deleted":
            return self._begin_failure(job, "reverse_lease_missing", "反推实例租约已失效")
        try:
            result = self._executor(job).poll(self._lease_handle(lease), job)
        except Exception as exc:
            tries = int(job.get("poll_retry_count") or 0) + 1
            if isinstance(exc, MCPTransient) and tries <= 5:
                return self._set_state(job, "running", "反推连接中断，正在重试", poll_retry_count=tries,
                                       poll_retry_at=self.clock() + min(2**tries, 30))
            return self._begin_failure(job, "reverse_poll_failed", "无法读取远端反推状态")
        if result.get("execution_id") != job["execution_id"]:
            return self._begin_failure(job, "reverse_execution_id_mismatch", "反推执行标识不匹配")
        current = self._get("jobs", job["id"], job["owner_id"]) or job
        if current.get("cancel_requested"):
            return current
        patch = {"poll_retry_count": 0, "poll_retry_at": 0, "worker_timings": result.get("timings") or {}}
        stage = result.get("stage")
        if stage in stage_text and stage != job.get("stage"):
            patch.update(stage=stage, stage_started=self.clock())
            self._event(job, "running", stage_text[stage])
        state = result.get("state")
        if state == "running":
            return self._update("jobs", job["id"], patch, job["owner_id"])
        if result.get("process_exited") is not True:
            return self._begin_failure(job, "reverse_worker_exit_unconfirmed", "远端反推进程退出尚未确认")
        now = self.clock()
        seconds = max(0, now - float(job.get("execution_started_at") or now))
        patch.update(reverse_execution_exited=True, execution_ended_at=now, execution_seconds=seconds)
        if borrowed_native(job):
            rate = job.get("unit_rate")
            patch["estimated_reference_cu"] = round(seconds / 60 * rate, 4) if rate is not None else None
        if state == "failed":
            job = self._update("jobs", job["id"], patch, job["owner_id"])
            code = result.get("error_code") or "reverse_worker_failed"
            return self._begin_failure(job, code, _WORKER_ERRORS.get(code, "图片反推失败"))
        try:
            clean = clean_result(job, result.get("reverse_result"))
        except (ValueError, TypeError, RecursionError) as exc:
            job = self._update("jobs", job["id"], patch, job["owner_id"])
            return self._begin_failure(job, "reverse_result_invalid", str(exc))
        cached = result.get("cached_reverse_models")
        if isinstance(cached, list) and job.get("instance_id"):
            self._update("instances", job["instance_id"],
                         {"cached_reverse_models": [key for key in MODELS if key in cached]}, job["owner_id"])
        patch.update(reverse_result=clean, cleanup_final_state="completed", requested_outcome="completed")
        job = self._set_state(job, "cleaning_up", "图片反推完成", **patch)
        return self._cleanup(job)

    def _reverse_cleanup(self, job, lease):
        """Return (updated job, handled). Creation jobs keep their normal CU cleanup."""
        self._reverse_delete_input(job)
        owner = job["owner_id"]
        native = borrowed_native(job)
        execution = job.get("execution_id")
        confirmed = not execution or job.get("reverse_execution_exited") is True
        if not confirmed and lease and lease.get("handle") and lease.get("state") != "deleted":
            try:
                result = self._executor(job).cancel_reverse_execution(self._lease_handle(lease), job, execution)
                confirmed = result.get("process_exited") is True and result.get("input_cleaned") is True
            except Exception:
                confirmed = False
        gone = (lease or {}).get("state") == "deleted" or (lease or {}).get("remote_delete_source") == RUNTIME_MISSING
        if native and not confirmed and not gone:
            return self._set_state(
                job, "cleanup_pending", "正在确认原生实例上的反推进程退出",
                cleanup_next_epoch=self.clock() + 10,
                error_message="原生写入暂时保留互斥，等待远端进程退出或实例下线",
            ), True
        if not native and not confirmed and lease and not gone:
            self._update("leases", lease["id"], {"force_stop": True}, owner)
        if confirmed and not job.get("reverse_execution_exited"):
            ended = self.clock()
            seconds = max(0, ended - float(job.get("execution_started_at") or ended))
            patch = {"reverse_execution_exited": True, "execution_ended_at": ended, "execution_seconds": seconds}
            if native and job.get("unit_rate") is not None:
                patch["estimated_reference_cu"] = round(seconds / 60 * job["unit_rate"], 4)
            job = self._update("jobs", job["id"], patch, owner)
        if not native:
            return job, False
        outcome = job.get("cleanup_final_state") or job.get("requested_outcome") or "failed"
        if execution:
            self._update("executions", execution, {"state": outcome, "finished_at": self.clock()}, owner)
        try:
            reverse_borrow.release(self.store, owner, job["instance_id"], job["lease_id"], job["id"])
        except APIError:
            return job, True
        return self._finish_cleanup(
            job, outcome, "反推结束，原生实例已归还", runtime_deleted=gone,
            **({"error_code": None, "error_message": None} if outcome in {"completed", "cancelled"} else {}),
        ), True
