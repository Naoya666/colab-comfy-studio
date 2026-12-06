"""Bounded background execution and cancellation for HF Space WD14 reverse jobs."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

from .gpu.repository import Repository
from .gpu.reverse_models import MODELS
from .gpu.scheduler_reverse import clean_result
from .integrations.hf_wd_tagger import (
    DEFAULT_HF_SPACE_URL,
    HfSpaceCancelled,
    HfSpaceReverseError,
    HfSpaceWdTaggerClient,
    get_runtime_config,
    get_token_for_target,
    normalize_hf_space_url,
    redact_hf_text,
)
from .reverse_stage import delete_stage, read_job_image

log = logging.getLogger("studio.reverse.hf_space")

DEFAULT_TASK_TIMEOUT_SECONDS = 300.0
MAX_WORKERS = 4
MAX_INFLIGHT_JOBS = 16

_EXECUTOR = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="hf-reverse")
_LOCK = threading.Lock()
_ACTIVE_CANCELS: dict[str, threading.Event] = {}
_ACTIVE_FUTURES: dict[str, Future[None]] = {}


class HfSpaceQueueFullError(HfSpaceReverseError):
    """Raised when the bounded HF Space reverse execution queue is full."""

    def __init__(self) -> None:
        super().__init__(
            "HF_SPACE_QUEUE_FULL",
            "当前云端反推排队任务过多，请稍后重试或改用 Colab",
            429,
        )


def is_hf_space_queue_full() -> bool:
    with _LOCK:
        return len(_ACTIVE_CANCELS) >= MAX_INFLIGHT_JOBS


def reserve_hf_space_slot(job_id: str, *, store: Any) -> threading.Event:
    """Atomically reserve an in-flight execution slot before creating the DB job."""
    with _LOCK:
        pending = (
            [ident for ident, future in _ACTIVE_FUTURES.items() if not future.running()]
            if len(_ACTIVE_CANCELS) >= MAX_INFLIGHT_JOBS else []
        )
    if pending:
        # A cancellation request may have been handled by a different API process.
        pending_jobs = Repository(store).list_jobs_by_ids(None, pending)
        for ident, job in pending_jobs.items():
            if job.get("cancel_requested") or job.get("state") in {"cancelled", "failed", "completed"}:
                cancel_hf_space_job(ident)

    with _LOCK:
        existing = _ACTIVE_CANCELS.get(job_id)
        if existing is not None:
            return existing
        if len(_ACTIVE_CANCELS) >= MAX_INFLIGHT_JOBS:
            raise HfSpaceQueueFullError()
        cancel_event = threading.Event()
        _ACTIVE_CANCELS[job_id] = cancel_event
        return cancel_event


def release_hf_space_slot(job_id: str) -> None:
    """Release an unlaunched slot reservation on pre-launch failure or idempotent reuse."""
    with _LOCK:
        if job_id not in _ACTIVE_FUTURES:
            _ACTIVE_CANCELS.pop(job_id, None)

# Tests may override this factory to inject a mock httpx transport.
_CLIENT_FACTORY: Callable[[str, str | None], HfSpaceWdTaggerClient] | None = None


def cancel_hf_space_job(job_id: str) -> bool:
    with _LOCK:
        event = _ACTIVE_CANCELS.get(job_id)
        if event is None:
            return False
        event.set()
        future = _ACTIVE_FUTURES.get(job_id)
        if future is not None and future.cancel():
            _ACTIVE_FUTURES.pop(job_id, None)
            _ACTIVE_CANCELS.pop(job_id, None)
        return True


def is_hf_space_job_active(job_id: str) -> bool:
    with _LOCK:
        return job_id in _ACTIVE_CANCELS


def wait_hf_space_job(job_id: str, timeout: float = 10.0) -> bool:
    with _LOCK:
        future = _ACTIVE_FUTURES.get(job_id)
    if future is None:
        return True
    try:
        future.result(timeout=timeout)
        return True
    except TimeoutError:
        return False
    except Exception:
        return True


def _make_client(space_url: str, hf_token: str | None) -> HfSpaceWdTaggerClient:
    if _CLIENT_FACTORY is not None:
        return _CLIENT_FACTORY(space_url, hf_token)
    return HfSpaceWdTaggerClient(space_url, hf_token=hf_token)


def _execute_hf_space_job(store: Any, owner_id: str, job_id: str, cancel_event: threading.Event) -> None:
    repo = Repository(store)
    started = time.time()
    stage_id: str | None = None
    hf_token: str | None = None
    try:
        job = repo.get("jobs", job_id, owner_id)
        if not job or job.get("state") in {"completed", "failed", "cancelled"}:
            return
        stage_id = job.get("reverse_stage_id")
        if job.get("cancel_requested") or cancel_event.is_set():
            repo.transition_job(
                job_id, owner_id, "cancelled", "云端反推已取消",
                {"stage_progress": None, "stage_detail": None}, time.time(),
                expected_state="running",
            )
            return

        image = read_job_image(store, job)
        request = job.get("reverse_request") or {}
        model_key = request.get("model_key") or job.get("model_id")
        model = MODELS.get(model_key)
        if not model or model.get("family") != "wd14" or not model.get("hf_repo_id"):
            raise HfSpaceReverseError("REVERSE_MODEL_INVALID", "所选模型不支持 Hugging Face Space 云端反推", 422)

        submitted_url = str(request.get("hf_space_url") or "").strip()
        if submitted_url:
            effective_url = normalize_hf_space_url(submitted_url) or DEFAULT_HF_SPACE_URL
            hf_token = get_token_for_target(store, owner_id, effective_url)
        else:
            effective_url, hf_token, _ = get_runtime_config(store, owner_id)
        raw_deadline = job.get("task_deadline_epoch")
        deadline_epoch = float(raw_deadline) if raw_deadline is not None else (started + DEFAULT_TASK_TIMEOUT_SECONDS)
        remaining_seconds = deadline_epoch - time.time()
        if remaining_seconds <= 0:
            raise HfSpaceReverseError(
                "HF_SPACE_TIMEOUT",
                "云端反推等待执行超过总时长限制，请重试或改用 Colab",
                504,
            )
        deadline_monotonic = time.monotonic() + remaining_seconds

        def should_cancel() -> bool:
            if cancel_event.is_set():
                return True
            current = repo.get("jobs", job_id, owner_id)
            if not current or current.get("state") != "running" or current.get("cancel_requested"):
                cancel_event.set()
                return True
            return False

        def on_progress(progress: float, detail: str) -> None:
            if should_cancel():
                return
            repo.update(
                "jobs",
                job_id,
                {"stage_progress": round(progress, 1), "stage_detail": detail[:200]},
                owner_id,
            )

        with _make_client(effective_url, hf_token) as client:
            raw_result = client.predict(
                image,
                model_repo=model["hf_repo_id"],
                general_threshold=float(request.get("wd14_general_threshold", 0.35)),
                character_threshold=float(request.get("wd14_character_threshold", 0.85)),
                general_mcut=bool(request.get("wd14_general_mcut", False)),
                character_mcut=bool(request.get("wd14_character_mcut", False)),
                keep_rating=bool(request.get("wd14_keep_rating", False)),
                replace_underscores=bool(request.get("wd14_replace_underscores", True)),
                on_progress=on_progress,
                cancel_event=cancel_event,
                deadline_monotonic=deadline_monotonic,
                should_cancel=should_cancel,
            )

        fresh = repo.get("jobs", job_id, owner_id)
        if not fresh or fresh.get("state") != "running" or fresh.get("cancel_requested") or cancel_event.is_set():
            if fresh and fresh.get("state") == "running":
                repo.transition_job(
                    job_id, owner_id, "cancelled", "云端反推已取消",
                    {"stage_progress": None, "stage_detail": None}, time.time(),
                    expected_state="running",
                )
            return

        cleaned = clean_result(fresh, raw_result)
        now = time.time()
        elapsed = round(max(0.01, now - started), 3)
        repo.transition_job(
            job_id,
            owner_id,
            "completed",
            "云端图片反推完成",
            {
                "reverse_result": cleaned,
                "stage_progress": None,
                "stage_detail": None,
                "execution_ended_at": now,
                "execution_seconds": elapsed,
                "worker_timings": {"reverse_infer": elapsed},
                "actual_units": 0.0,
            },
            now,
            expected_state="running",
        )
    except HfSpaceCancelled:
        now = time.time()
        repo.transition_job(
            job_id,
            owner_id,
            "cancelled",
            "云端反推已取消",
            {
                "stage_progress": None,
                "stage_detail": None,
                "execution_ended_at": now,
                "execution_seconds": round(max(0.0, now - started), 3),
                "actual_units": 0.0,
            },
            now,
            expected_state="running",
        )
    except HfSpaceReverseError as exc:
        now = time.time()
        elapsed = round(max(0.0, now - started), 3)
        repo.transition_job(
            job_id,
            owner_id,
            "failed",
            "云端图片反推失败",
            {
                "error_code": exc.code,
                "error_message": redact_hf_text(exc.message, token=hf_token),
                "stage_progress": None,
                "stage_detail": None,
                "execution_ended_at": now,
                "execution_seconds": elapsed,
                "worker_timings": {"reverse_infer": elapsed},
                "actual_units": 0.0,
            },
            now,
            expected_state="running",
        )
    except Exception as exc:
        now = time.time()
        elapsed = round(max(0.0, now - started), 3)
        log.warning("hf_space reverse job %s failed (%s)", job_id, type(exc).__name__)
        repo.transition_job(
            job_id,
            owner_id,
            "failed",
            "云端图片反推失败",
            {
                "error_code": "HF_SPACE_INTERNAL_ERROR",
                "error_message": redact_hf_text(str(exc) or "云端图片反推失败，请重试或改用 Colab", token=hf_token),
                "stage_progress": None,
                "stage_detail": None,
                "execution_ended_at": now,
                "execution_seconds": elapsed,
                "worker_timings": {"reverse_infer": elapsed},
                "actual_units": 0.0,
            },
            now,
            expected_state="running",
        )
    finally:
        if stage_id:
            try:
                delete_stage(store, owner_id, stage_id, job_id=job_id)
            except Exception:
                log.warning("failed to delete reverse stage %s for hf_space job %s", stage_id, job_id)
        with _LOCK:
            _ACTIVE_CANCELS.pop(job_id, None)
            _ACTIVE_FUTURES.pop(job_id, None)


def launch_hf_space_job(
    store: Any,
    owner_id: str,
    job_id: str,
    *,
    cancel_event: threading.Event | None = None,
) -> Future[None]:
    with _LOCK:
        if cancel_event is None:
            existing = _ACTIVE_CANCELS.get(job_id)
            if existing is not None:
                cancel_event = existing
            else:
                if len(_ACTIVE_CANCELS) >= MAX_INFLIGHT_JOBS:
                    raise HfSpaceQueueFullError()
                cancel_event = threading.Event()
                _ACTIVE_CANCELS[job_id] = cancel_event
        else:
            _ACTIVE_CANCELS.setdefault(job_id, cancel_event)
        try:
            future = _EXECUTOR.submit(_execute_hf_space_job, store, owner_id, job_id, cancel_event)
        except Exception:
            _ACTIVE_CANCELS.pop(job_id, None)
            raise
        _ACTIVE_FUTURES[job_id] = future
    return future
