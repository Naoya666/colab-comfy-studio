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
from .reverse_models import MODELS, WD14_MAX_TOTAL_CANDIDATES, combine_prompt_parts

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


def _clean_score(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val):
        return None
    return round(min(1.0, max(0.0, val)), 5)


def _clean_floor(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        return None
    return round(val, 5)


def _clean_ratings(raw):
    if not isinstance(raw, list):
        return None
    cleaned = []
    for item in raw[:8]:
        if not isinstance(item, dict):
            continue
        tag = item.get("tag")
        raw_tag = item.get("raw_tag") if isinstance(item.get("raw_tag"), str) and item.get("raw_tag").strip() else tag
        score = _clean_score(item.get("score"))
        if not isinstance(tag, str) or not tag.strip() or len(tag) > 128 or not isinstance(raw_tag, str) or len(raw_tag) > 128 or score is None:
            continue
        cleaned.append({"raw_tag": raw_tag.strip(), "tag": tag.strip(), "score": score})
    return cleaned if cleaned else None


def _clean_tags(raw):
    if not isinstance(raw, list):
        return None
    cleaned = []
    for item in raw[:WD14_MAX_TOTAL_CANDIDATES]:
        if not isinstance(item, dict):
            continue
        tag = item.get("tag")
        raw_tag = item.get("raw_tag") if isinstance(item.get("raw_tag"), str) and item.get("raw_tag").strip() else tag
        category = item.get("category")
        if category not in {"general", "character", "rating"}:
            category = "general"
        score = _clean_score(item.get("score"))
        if not isinstance(tag, str) or not tag.strip() or len(tag) > 128 or not isinstance(raw_tag, str) or len(raw_tag) > 128 or score is None:
            continue
        cleaned.append({"raw_tag": raw_tag.strip(), "tag": tag.strip(), "category": category, "score": score})
    return cleaned


def clean_result(job, result):
    if not isinstance(result, dict) or len(json.dumps(result, ensure_ascii=False).encode("utf-8")) > 262144:
        raise ValueError("反推结果超过大小限制或格式无效")
    request = job["reverse_request"]
    style = request["output_style"]
    tag_model_key = request.get("tag_model_key")
    model_engine = MODELS[request["model_key"]]["engine"]
    tag_engine = MODELS[tag_model_key]["engine"] if tag_model_key in MODELS else None

    cleaned_ratings = _clean_ratings(result.get("ratings"))
    cleaned_tags = _clean_tags(result.get("tags"))
    candidate_floor = _clean_floor(result.get("candidate_floor"))
    general_candidate_floor = _clean_floor(result.get("general_candidate_floor"))
    character_candidate_floor = _clean_floor(result.get("character_candidate_floor"))
    effective_general_threshold = _clean_floor(result.get("effective_general_threshold"))
    effective_character_threshold = _clean_floor(result.get("effective_character_threshold"))
    general_mcut_applied = bool(result.get("general_mcut_applied")) if result.get("general_mcut_applied") is not None else None
    character_mcut_applied = bool(result.get("character_mcut_applied")) if result.get("character_mcut_applied") is not None else None
    candidates_truncated = bool(result.get("candidates_truncated")) if result.get("candidates_truncated") is not None else False
    empty_at_threshold = bool(result.get("empty_at_threshold")) if result.get("empty_at_threshold") is not None else False

    caption_text = tags_text = None
    if tag_model_key:
        raw_caption = result.get("caption_text")
        raw_tags = result.get("tags_text")
        if not isinstance(raw_caption, str) or not raw_caption.strip():
            raise ValueError("反推模型未返回自然语言描述")
        caption_text = raw_caption.strip()
        if tag_engine == "onnx_wd14":
            tags_text = raw_tags.strip() if isinstance(raw_tags, str) else ""
            if not tags_text:
                empty_at_threshold = True
            prompt_text = combine_prompt_parts(caption_text, tags_text) if tags_text else caption_text
        else:
            if not isinstance(raw_tags, str) or not raw_tags.strip():
                raise ValueError("反推模型未返回 Danbooru 标签")
            tags_text = raw_tags.strip()
            prompt_text = combine_prompt_parts(caption_text, tags_text)
    else:
        text = result.get("prompt_text")
        if not isinstance(text, str):
            raise ValueError("反推模型未返回提示词")
        prompt_text = text.strip()
        if not prompt_text:
            if not (style == "danbooru_tags" and model_engine == "onnx_wd14" and empty_at_threshold and cleaned_tags):
                raise ValueError("反推模型未返回提示词")
        if model_engine == "onnx_wd14":
            tags_text = prompt_text
        elif model_engine == "openai_compat_vlm":
            if style in {"english_detailed", "english_concise", "chinese_detailed"}:
                caption_text = prompt_text
            elif style == "danbooru_tags":
                tags_text = prompt_text
    parsed = valid = None
    if style == "workflow_json":
        try:
            parsed = parse_json_prompt(prompt_text)
            valid = True
        except (ValueError, RecursionError):
            valid = False
    seconds = result.get("inference_seconds")
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        seconds = None
    fmt = "dual" if tag_model_key else "json" if style == "workflow_json" else "tags" if style == "danbooru_tags" else "text"
    cleaned = {
        "prompt_text": prompt_text, "caption_text": caption_text, "tags_text": tags_text,
        "format": fmt, "parsed_json": parsed, "json_valid": valid,
        "tags": cleaned_tags, "ratings": cleaned_ratings, "inference_seconds": seconds,
        "engine": model_engine, "model_key": request["model_key"],
        "tag_model_key": tag_model_key,
        "tag_model_label": MODELS[tag_model_key]["label"] if tag_model_key in MODELS else request.get("tag_model_label"),
        "tag_engine": tag_engine,
        "output_style": style,
    }
    if candidate_floor is not None:
        cleaned["candidate_floor"] = candidate_floor
    if general_candidate_floor is not None:
        cleaned["general_candidate_floor"] = general_candidate_floor
    if character_candidate_floor is not None:
        cleaned["character_candidate_floor"] = character_candidate_floor
    if effective_general_threshold is not None:
        cleaned["effective_general_threshold"] = effective_general_threshold
    if effective_character_threshold is not None:
        cleaned["effective_character_threshold"] = effective_character_threshold
    if general_mcut_applied is not None:
        cleaned["general_mcut_applied"] = general_mcut_applied
    if character_mcut_applied is not None:
        cleaned["character_mcut_applied"] = character_mcut_applied
    if candidates_truncated or model_engine == "onnx_wd14" or tag_engine == "onnx_wd14":
        cleaned["candidates_truncated"] = candidates_truncated
        cleaned["empty_at_threshold"] = empty_at_threshold
    if model_engine == "openai_compat_vlm":
        if isinstance(result.get("thinking"), str) and result["thinking"].strip():
            cleaned["thinking"] = result["thinking"].strip()
        if isinstance(result.get("usage"), dict):
            cleaned["usage"] = result["usage"]
        for extra_key in ("llm_provider_name", "llm_model", "llm_preset_id", "llm_preset_name"):
            val = result.get(extra_key)
            if isinstance(val, str) and val.strip():
                cleaned[extra_key] = val.strip()
        if result.get("truncated") is not None:
            cleaned["truncated"] = bool(result.get("truncated"))
    return cleaned


class SchedulerReverseMixin:
    def _reverse_delete_input(self, job):
        if is_reverse(job) and job.get("reverse_stage_id"):
            delete_stage(self.db_store, job["owner_id"], job["reverse_stage_id"], job_id=job["id"])

    def _reverse_watchdog(self):
        now = self.clock()
        if now - getattr(self, "_last_reverse_sweep", -float("inf")) < 300:
            return
        sweep_stages(self.db_store, now)
        try:
            from ..llm_image_prep import sweep_llm_stages

            sweep_llm_stages(self.db_store, now)
        except Exception:
            pass
        leases = (
            self.store.list_borrowing_leases()
            if hasattr(self.store, "list_borrowing_leases")
            else self._list("leases")
        )
        for lease in leases:
            job_id = lease.get("reverse_borrow_job_id")
            if not job_id or now - float(lease.get("reverse_borrow_epoch") or 0) < 90:
                continue
            job = self._get("jobs", job_id, lease["owner_id"])
            if job and job.get("state") not in {"completed", "failed", "failed_final", "cancelled"}:
                continue
            execution = lease.get("reverse_borrow_execution_id")
            exited_flag = (job or {}).get("reverse_execution_exited") or (job or {}).get("caption_execution_exited")
            if execution and not exited_flag and lease.get("state") != "deleted":
                if not lease.get("handle"):
                    continue
                try:
                    adapter_job = job or {"id": job_id, "owner_id": lease["owner_id"],
                                          "account_id": lease.get("account_id"), "provider": lease.get("provider")}
                    if adapter_job.get("job_kind") == "dataset_caption":
                        result = self._executor(adapter_job).cancel_caption_execution(
                            self._lease_handle(lease), adapter_job, execution,
                        )
                    else:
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
                from .model_download_priority import get_model_download_priority

                download_priority = get_model_download_priority(self.store, job["owner_id"])
                job_for_start = {**job, "download_priority": download_priority}
                self._executor(job).start_reverse(self._lease_handle(lease), job_for_start, execution_id, image,
                                                  drive_cache=self._reverse_cache(job))
            except APIError as exc:
                return self._begin_failure(job, exc.code, exc.message)
            except Exception:
                return self._begin_failure(job, "reverse_start_failed", "反推启动失败，正在确认远端进程状态")
            self._update("executions", execution_id, {"state": "running"}, job["owner_id"])
        if not borrowed_native(job):
            job = self._mark_instance("job_busy", job)
        return self._set_state(
            job, "running", "图片反推已启动",
            stage="reverse_prepare_runtime", stage_started=self.clock(),
            stage_progress=None, stage_detail=None,
        )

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

        patch = {"poll_retry_count": 0, "poll_retry_at": 0}
        timings = result.get("timings")
        if isinstance(timings, dict) and timings != job.get("worker_timings"):
            patch["worker_timings"] = timings
        elif "worker_timings" not in job:
            patch["worker_timings"] = timings if isinstance(timings, dict) else {}
        stage = result.get("stage")
        if stage in stage_text and stage != job.get("stage"):
            patch.update(stage=stage, stage_started=resolved_stage_started)
            self._event(job, "running", stage_text[stage])
        elif stage in stage_text and job.get("stage_started") is None:
            patch["stage_started"] = resolved_stage_started
        state = result.get("state")
        if state == "running":
            patch["stage_progress"] = stage_progress
            patch["stage_detail"] = stage_detail
            return self._update("jobs", job["id"], patch, job["owner_id"])
        patch["stage_progress"] = None
        patch["stage_detail"] = None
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
        owner = job["owner_id"]
        native = borrowed_native(job)
        final_state = job.get("cleanup_final_state") or job.get("requested_outcome") or "failed"
        retry_pending = False
        if not native and final_state == "failed" and not job.get("recovery_plan_id"):
            from . import allocation_retry

            retry_pending = bool(allocation_retry.is_retry_eligible_job(job))
        if not retry_pending:
            self._reverse_delete_input(job)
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
        if confirmed and not retry_pending and not job.get("reverse_execution_exited"):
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
