"""Batch dataset captioning service (Stage 1.3: preview, admission, dual-channel download, conflicts, cancel)."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import ipaddress
import logging
import os
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from app.common import APIError
from app.config import settings
from app.db import utc_isoformat, utcnow
from app.integrations import hf_wd_tagger, openai_compat
from app.llm_image_prep import REVERSE_MAX_EDGE, encode_image_for_llm, enforce_payload_budget

from . import ccu, reverse_borrow
from .account_admission import _google_status, _validate_allocation
from .caption_batch_worker import format_anima_dual_caption, format_single_caption
from .compute import GpuConfig
from .cu_guard import CuGuardService
from .drive import DriveStorage
from .hashing import digest
from .instances import (
    POOL_NATIVE,
    POOL_REVERSE,
    InstanceService,
    evaluate_lifetime_shortening,
    instance_pool_of,
)
from .rates import dynamic_rate_map, resolve_rate_info
from .repository import GpuJobRow, Repository
from .reverse_models import (
    MODELS as REVERSE_MODELS,
)
from .reverse_models import (
    WD14_DEFAULTS,
    check_reverse_models_compute_eligibility,
)
from .specs import spec_key
from .train_repository import TrainRepository

log = logging.getLogger(__name__)

# ── Engine Catalog & De-biasing Prompt Templates ──────────────────────────────

CAPTION_ENGINES: dict[str, dict[str, Any]] = {
    "wd14-swinv2-v3": {
        "engine": "wd14-swinv2-v3",
        "label": "WD14 SwinV2 v3",
        "kind": "wd14",
        "min_compute": "cpu",
        "min_vram_gb": 0,
        "recommended_spec": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
        "wd14_model_key": "wd14-swinv2-v3",
        "vlm_model_key": None,
        "target_arches": ["anima"],
        "est_seconds_per_image": 1.2,
        "description": "Colab CPU 低价常驻 ONNX 批量打标，Anima 角色/画风标签主力",
    },
    "wd14-eva02-large-v3": {
        "engine": "wd14-eva02-large-v3",
        "label": "WD14 EVA02-Large v3",
        "kind": "wd14",
        "min_compute": "cpu",
        "min_vram_gb": 0,
        "recommended_spec": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
        "wd14_model_key": "wd14-eva02-large-v3",
        "vlm_model_key": None,
        "target_arches": ["anima"],
        "est_seconds_per_image": 2.4,
        "description": "Colab CPU 高精度 WD14 标签器，适合精细角色细节",
    },
    "qwen3-vl-8b-instruct-q4": {
        "engine": "qwen3-vl-8b-instruct-q4",
        "label": "Qwen3-VL-8B Instruct (Q4)",
        "kind": "vlm",
        "min_compute": "gpu",
        "min_vram_gb": 15,
        "recommended_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
        "wd14_model_key": None,
        "vlm_model_key": "qwen3-vl-8b-instruct-q4",
        "target_arches": ["krea2", "moss", "anima"],
        "est_seconds_per_image": 6.0,
        "description": "Colab T4 常驻 llama-server，细节与中英双语自然语言描述最强",
    },
    "qwen25-vl-7b-captioner-relaxed-q4": {
        "engine": "qwen25-vl-7b-captioner-relaxed-q4",
        "label": "Qwen2.5-VL-7B Captioner Relaxed (Q4)",
        "kind": "vlm",
        "min_compute": "gpu",
        "min_vram_gb": 15,
        "recommended_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
        "wd14_model_key": None,
        "vlm_model_key": "qwen25-vl-7b-captioner-relaxed-q4",
        "target_arches": ["krea2", "moss"],
        "est_seconds_per_image": 5.5,
        "description": "Colab T4 生图专精、无审查、叙事自然",
    },
    "joycaption-beta-one-q4": {
        "engine": "joycaption-beta-one-q4",
        "label": "JoyCaption Beta One (Q4)",
        "kind": "vlm",
        "min_compute": "gpu",
        "min_vram_gb": 15,
        "recommended_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
        "wd14_model_key": None,
        "vlm_model_key": "joycaption-beta-one-q4",
        "target_arches": ["krea2", "anima"],
        "est_seconds_per_image": 6.0,
        "description": "Colab T4 欧美/二次元风格化描述强",
    },
    "anima-dual": {
        "engine": "anima-dual",
        "label": "Anima 双模态串联 (WD14 + Qwen3-VL)",
        "kind": "dual",
        "min_compute": "gpu",
        "min_vram_gb": 15,
        "recommended_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
        "wd14_model_key": "wd14-swinv2-v3",
        "vlm_model_key": "qwen3-vl-8b-instruct-q4",
        "target_arches": ["anima"],
        "est_seconds_per_image": 7.5,
        "description": "同机一次开机输出 <触发词>, <WD14标签>. <VLM自然语言> 组合标注",
    },
    "hf_space_wd14": {
        "engine": "hf_space_wd14",
        "label": "Hugging Face Space WD14（免 GPU）",
        "kind": "free_cloud",
        "min_compute": "cloud",
        "min_vram_gb": 0,
        "recommended_spec": {"variant": "VARIANT_CLOUD", "accelerator": "HF_SPACE", "shape": "SHAPE_STANDARD"},
        "wd14_model_key": "wd14-swinv2-v3",
        "vlm_model_key": None,
        "target_arches": ["anima"],
        "est_seconds_per_image": 2.5,
        "description": "零 CU 外部免费 WD14 通道，适合少量补标（图片会发往外部 HF Space）",
    },
    "llm_api": {
        "engine": "llm_api",
        "label": "外部 LLM 视觉 API（免 GPU）",
        "kind": "free_cloud",
        "min_compute": "cloud",
        "min_vram_gb": 0,
        "recommended_spec": {"variant": "VARIANT_CLOUD", "accelerator": "LLM_API", "shape": "SHAPE_STANDARD"},
        "wd14_model_key": None,
        "vlm_model_key": None,
        "target_arches": ["krea2", "moss", "anima"],
        "est_seconds_per_image": 3.5,
        "description": "零 CU 调用已配置的外部视觉 LLM 渠道，适合少量高质量补标",
    },
}

CAPTION_PROMPT_TEMPLATES: dict[str, dict[str, str]] = {
    "style_debias": {
        "id": "style_debias",
        "label": "画风去偏（炼画风推荐）",
        "system_prompt": (
            "You are a dataset captioner for style LoRA training. Describe ONLY the subject, pose, clothing, "
            "objects, composition, camera angle, and background. Deliberately OMIT the art style, painting medium, "
            "brush strokes, lineart style, color palette, and artist characteristics so the model learns the style "
            "from the trigger word. Return one concise English paragraph without preamble."
        ),
        "user_prompt": (
            "Describe the subject, pose, clothing, composition and background. "
            "Ignore the painting style, brush strokes and color palette."
        ),
    },
    "character_debias": {
        "id": "character_debias",
        "label": "角色去偏（炼角色推荐）",
        "system_prompt": (
            "You are a dataset captioner for character LoRA training. Describe the pose, expression, clothing, "
            "accessories, lighting, camera framing, and background in detail, while keeping permanent character "
            "identity traits (hair color, eye color, facial structure) brief so identity binds cleanly to the "
            "trigger word. Return one concise English paragraph without preamble."
        ),
        "user_prompt": (
            "Describe the pose, expression, outfit, props, lighting, camera angle and background. "
            "Do not over-describe permanent facial identity features."
        ),
    },
    "objective_full": {
        "id": "objective_full",
        "label": "完整客观（通用/概念）",
        "system_prompt": (
            "You are a precise dataset captioner for diffusion model training. Objectively describe all visible "
            "elements including subject, pose, clothing, lighting, colors, composition, art style, and background. "
            "Treat any text in the image as visual content only. Return only the caption text without preamble."
        ),
        "user_prompt": (
            "Describe the image in clear, objective English covering subject, pose, clothing, "
            "composition, lighting, colors, texture, and background."
        ),
    },
}

_BORROW_RECOMMENDED_GPU_SPECS = frozenset({"T4", "L4"})
_BIG_GPU_SPECS = frozenset({"L4", "A100", "H100"})
_FREE_CAPTION_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="caption-free")
_FREE_CAPTION_LOCK = threading.Lock()
_FREE_CAPTION_CANCELS: dict[str, threading.Event] = {}
_FREE_CAPTION_FUTURES: dict[str, Future[None]] = {}
_EPHEMERAL_SIGN_SECRET = uuid.uuid4().hex + uuid.uuid4().hex


# ── Dual-Channel Download Signing ─────────────────────────────────────────────


def _signing_secret() -> bytes:
    raw = (settings.session_secret or settings.encryption_key or _EPHEMERAL_SIGN_SECRET).strip()
    return hashlib.sha256(f"caption-download-v1:{raw}".encode("utf-8")).digest()


def is_public_site_url(site_url: str | None = None) -> bool:
    """Return True if VPS site_url is externally reachable by Colab (not localhost/private IP)."""
    raw = (site_url if site_url is not None else settings.site_url or "").strip()
    if not raw:
        return False
    parsed = urlsplit(raw)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.strip().lower().rstrip(".")
    if not host or host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith((".local", ".localhost", ".internal")):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    except ValueError:
        if "." not in host:
            return False
    return True


def sign_caption_download_url(
    job_id: str,
    file_id: str,
    *,
    ttl_seconds: int = 7200,
    now_epoch: float | None = None,
    site_url: str | None = None,
) -> str:
    """Sign a job_id+file_id-bound read-only streaming download URL for Colab."""
    base = (site_url if site_url is not None else settings.site_url or "").rstrip("/")
    exp = int((time.time() if now_epoch is None else float(now_epoch)) + max(60, int(ttl_seconds)))
    msg = f"caption-dl:{job_id}:{file_id}:{exp}".encode("utf-8")
    sig = hmac.new(_signing_secret(), msg, hashlib.sha256).hexdigest()
    return (
        f"{base}/api/gpu/train/caption/internal-download/"
        f"{quote(job_id, safe='')}/{quote(file_id, safe='')}?exp={exp}&sig={sig}"
    )


def verify_caption_download_sig(
    job_id: str,
    file_id: str,
    exp: int,
    sig: str,
    *,
    now_epoch: float | None = None,
) -> bool:
    now = time.time() if now_epoch is None else float(now_epoch)
    if not sig or int(exp) <= int(now):
        return False
    msg = f"caption-dl:{job_id}:{file_id}:{int(exp)}".encode("utf-8")
    expected = hmac.new(_signing_secret(), msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, str(sig).strip())


def resolve_signed_download_context(
    store,
    job_id: str,
    file_id: str,
    *,
    exp: int,
    sig: str,
    now_epoch: float | None = None,
) -> tuple[str, str]:
    """Verify signed download token and active job binding; return ``(owner_id, drive_account_id)``."""
    if not verify_caption_download_sig(job_id, file_id, exp, sig, now_epoch=now_epoch):
        raise APIError("CAPTION_DOWNLOAD_FORBIDDEN", "下载签名无效或已过期", 403)
    with store.db_lock(), store.Session() as session:
        row = session.get(GpuJobRow, job_id)
        if row is None:
            raise APIError("CAPTION_DOWNLOAD_REVOKED", "批量打标任务不存在或已结束", 403)
        data = dict(row.data or {})
        owner_id = row.owner_id
        state = str(row.state or "")
    job_kind = data.get("job_kind")
    if job_kind not in {"dataset_caption", "lora_train", "fizgig_native"}:
        raise APIError("CAPTION_DOWNLOAD_FORBIDDEN", "任务类型不匹配", 403)
    if state not in {"loading", "running"} or data.get("cancel_requested"):
        raise APIError("CAPTION_DOWNLOAD_REVOKED", "任务已结束，下载链接已吊销", 403)
    allowed_ids = (
        data.get("caption_allowed_file_ids")
        if job_kind == "dataset_caption"
        else data.get("train_allowed_file_ids")
    ) or []
    if file_id not in allowed_ids:
        raise APIError("CAPTION_DOWNLOAD_FORBIDDEN", "文件不在当前任务允许清单内", 403)
    drive_account_id = str(data.get("drive_account_id") or "")
    return owner_id, drive_account_id


def open_drive_readonly_stream(
    store,
    owner_id: str,
    drive_account_id: str,
    file_id: str,
    *,
    range_header: str | None = None,
) -> tuple[int, dict[str, str], Any]:
    """Open a zero-disk streaming GET/Range download directly from Google Drive API."""
    repo = Repository(store)
    storage = DriveStorage.open_for_recorded_account(
        {"id": f"caption-stream-{file_id[:16]}", "owner_id": owner_id, "drive_account_id": drive_account_id},
        repo,
        owner_id,
        drive_account_id or None,
    )
    token = storage._access_token()
    url = f"{storage.base_url}/files/{quote(file_id, safe='')}"
    headers = {"Authorization": f"Bearer {token}"}
    if range_header and range_header.strip().lower().startswith("bytes="):
        headers["Range"] = range_header.strip()

    from ..net_proxy import httpx_proxy_kwargs

    client = httpx.Client(
        timeout=httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0),
        follow_redirects=False,
        **httpx_proxy_kwargs("google", target_url=url, trust_env=False),
    )
    try:
        req = client.build_request("GET", url, params={"alt": "media"}, headers=headers)
        resp = client.send(req, stream=True)
        if resp.status_code == 401:
            resp.close()
            refreshed = storage._access_token(failed_token=token)
            headers["Authorization"] = f"Bearer {refreshed}"
            req = client.build_request("GET", url, params={"alt": "media"}, headers=headers)
            resp = client.send(req, stream=True)
        if resp.status_code not in {200, 206}:
            code = resp.status_code
            resp.close()
            client.close()
            raise APIError("DRIVE_DOWNLOAD_FAILED", f"从 Google Drive 读取原图失败（HTTP {code}）", 502)
    except Exception:
        client.close()
        storage.close()
        raise

    out_headers: dict[str, str] = {
        "Cache-Control": "private, no-store",
        "Accept-Ranges": "bytes",
    }
    for key in ("Content-Type", "Content-Length", "Content-Range"):
        val = resp.headers.get(key)
        if val:
            out_headers[key] = val

    def _iter_chunks():
        try:
            for chunk in resp.iter_bytes(chunk_size=128 * 1024):
                if chunk:
                    yield chunk
        finally:
            with contextlib.suppress(Exception):
                resp.close()
            with contextlib.suppress(Exception):
                client.close()
            with contextlib.suppress(Exception):
                storage.close()

    return resp.status_code, out_headers, _iter_chunks()


# ── Helper Utilities ──────────────────────────────────────────────────────────


def _real_enabled() -> bool:
    return GpuConfig.from_env().real_enabled and os.getenv("STUDIO_OFFLINE_TEST") != "1"


def caption_engine_spec(engine: str) -> dict[str, Any]:
    spec = CAPTION_ENGINES.get(engine)
    if not spec:
        raise APIError("CAPTION_ENGINE_INVALID", f"不支持的批量打标引擎：{engine}", 422)
    return spec


def caption_required_models(engine: str, *, wd14_model_key: str | None = None, vlm_model_key: str | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    spec = caption_engine_spec(engine)
    if spec["min_compute"] == "cloud":
        return [], []
    keys: list[str] = []
    if spec["kind"] == "wd14":
        k = wd14_model_key or spec["wd14_model_key"]
        if k not in REVERSE_MODELS or REVERSE_MODELS[k]["engine"] != "onnx_wd14":
            raise APIError("CAPTION_MODEL_INVALID", "无效的 WD14 模型", 422)
        keys.append(k)
    elif spec["kind"] == "vlm":
        k = vlm_model_key or spec["vlm_model_key"]
        if k not in REVERSE_MODELS or REVERSE_MODELS[k]["engine"] != "llama_cpp_vlm":
            raise APIError("CAPTION_MODEL_INVALID", "无效的 VLM 模型", 422)
        keys.append(k)
    elif spec["kind"] == "dual":
        wk = wd14_model_key or spec["wd14_model_key"]
        vk = vlm_model_key or spec["vlm_model_key"]
        if wk not in REVERSE_MODELS or REVERSE_MODELS[wk]["engine"] != "onnx_wd14":
            raise APIError("CAPTION_MODEL_INVALID", "无效的 WD14 子模型", 422)
        if vk not in REVERSE_MODELS or REVERSE_MODELS[vk]["engine"] != "llama_cpp_vlm":
            raise APIError("CAPTION_MODEL_INVALID", "无效的 VLM 子模型", 422)
        keys.extend([wk, vk])
    return keys, [REVERSE_MODELS[k] for k in keys]


def compute_caption_run_four_states(run: dict[str, Any]) -> dict[str, Any]:
    """Compute exact 4-state partition: completed / conflict / failed / unacked."""
    target_items = [t for t in (run.get("target_items") or []) if isinstance(t, dict) and t.get("item_id")]
    target_ids = [str(t["item_id"]) for t in target_items]
    completed_set = {str(i) for i in (run.get("completed_item_ids") or [])}
    conflicts = [c for c in (run.get("conflict_items") or []) if isinstance(c, dict)]
    unresolved_conflict_set = {str(c.get("item_id")) for c in conflicts if not c.get("resolved")}
    resolved_keep_manual_set = {
        str(c.get("item_id"))
        for c in conflicts
        if c.get("resolved") and c.get("resolution") == "keep_manual"
    }
    failed_list = [f for f in (run.get("failed_items") or []) if isinstance(f, dict)]
    failed_set = {str(f.get("item_id")) for f in failed_list if str(f.get("item_id")) not in completed_set}

    handled = completed_set | unresolved_conflict_set | resolved_keep_manual_set | failed_set
    unacked_ids = [iid for iid in target_ids if iid not in handled]
    return {
        "total_count": len(target_ids),
        "completed_count": len(completed_set),
        "resolved_keep_manual_count": len(resolved_keep_manual_set),
        "conflict_count": len(unresolved_conflict_set),
        "total_conflict_records": len(conflicts),
        "failed_count": len(failed_set),
        "unacked_count": len(unacked_ids),
        "unacked_item_ids": unacked_ids,
        "failed_item_ids": [iid for iid in target_ids if iid in failed_set],
        "conflict_item_ids": [iid for iid in target_ids if iid in unresolved_conflict_set],
    }


def _rate_info(repo: Repository, owner_id: str, provider: str, spec: dict[str, Any], instance: dict[str, Any] | None = None, *, dynamic_rates=None) -> dict[str, Any]:
    if provider in {"mock", "hf_space", "llm_api"}:
        return {"minute_rate": 0.0, "hourly_rate": 0.0, "rate_source": None, "sample_count": 0, "stale_window": False, "latest_local_date": None}
    live = None
    if instance:
        with repo.store.db_lock(), repo.store.Session() as session:
            live = ccu.instance_live_rate(session, owner_id, instance.get("account_id"), instance["id"])
    dyn = dynamic_rates if dynamic_rates is not None else (dynamic_rate_map(repo, owner_id) if not live else None)
    return resolve_rate_info(spec, live_rate_hourly=live, dynamic_rates=dyn, fallback_rate=GpuConfig.from_env().unit_rate)


def _select_target_items(
    train_repo: TrainRepository,
    owner_id: str,
    dataset_id: str,
    *,
    overwrite_mode: str = "uncaptioned_only",
    item_ids: list[str] | None = None,
    resume_from_run_id: str | None = None,
    retry_failed: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ready_items = train_repo.list_ready_items(owner_id, dataset_id)
    ready_by_id = {str(it["id"]): it for it in ready_items}

    if resume_from_run_id:
        prev = train_repo.get_caption_run(owner_id, resume_from_run_id)
        if not prev or prev.get("dataset_id") != dataset_id:
            raise APIError("NOT_FOUND", "要续跑的批量打标记录不存在", 404)
        states = compute_caption_run_four_states(prev)
        resume_ids: list[str] = list(states["unacked_item_ids"])
        if retry_failed:
            for fid in states["failed_item_ids"]:
                if fid not in resume_ids:
                    resume_ids.append(fid)
        selected = [ready_by_id[iid] for iid in resume_ids if iid in ready_by_id]
        summary = {
            "mode": "resume",
            "resume_from_run_id": resume_from_run_id,
            "retry_failed": retry_failed,
            "target_count": len(selected),
            "skipped_completed_count": states["completed_count"],
            "held_conflict_count": states["conflict_count"],
            "skipped_failed_count": 0 if retry_failed else states["failed_count"],
            "requeued_failed_count": states["failed_count"] if retry_failed else 0,
            "unacked_count": states["unacked_count"],
        }
        return selected, summary

    pool = [it for it in ready_items if it.get("included", True)]
    if item_ids:
        wanted = set(item_ids)
        pool = [it for it in ready_items if it["id"] in wanted]

    if overwrite_mode == "uncaptioned_only":
        selected = [it for it in pool if not str(it.get("caption") or "").strip()]
    elif overwrite_mode == "overwrite_all":
        selected = list(pool)
    else:
        raise APIError("VALIDATION_ERROR", f"不支持的覆盖模式：{overwrite_mode}", 422)

    summary = {
        "mode": overwrite_mode,
        "resume_from_run_id": None,
        "retry_failed": False,
        "target_count": len(selected),
        "total_included_count": sum(1 for it in ready_items if it.get("included", True)),
        "already_captioned_count": sum(1 for it in pool if str(it.get("caption") or "").strip()),
    }
    return selected, summary


def _resolve_prompts(
    dataset: dict[str, Any],
    *,
    prompt_template: str | None = None,
    custom_system_prompt: str | None = None,
    custom_user_prompt: str | None = None,
) -> tuple[str, str, str]:
    tpl_key = (prompt_template or "").strip() or "style_debias"
    if tpl_key not in CAPTION_PROMPT_TEMPLATES and tpl_key != "custom":
        raise APIError("VALIDATION_ERROR", f"不支持的提示词模板：{tpl_key}", 422)
    tpl = CAPTION_PROMPT_TEMPLATES.get(tpl_key) or CAPTION_PROMPT_TEMPLATES["objective_full"]
    sys_prompt = (custom_system_prompt or "").strip() or tpl["system_prompt"]
    ds_default = str(dataset.get("default_caption_prompt") or "").strip()
    if tpl_key == "custom":
        usr_prompt = (custom_user_prompt or "").strip() or ds_default or tpl["user_prompt"]
    else:
        usr_prompt = (custom_user_prompt or "").strip() or tpl["user_prompt"]
    return tpl_key, sys_prompt, usr_prompt


def _check_instance_for_caption(
    repo: Repository,
    owner_id: str,
    instance: dict[str, Any],
    provider: str,
    models: list[dict[str, Any]],
    *,
    lifecycle: str,
    retain_idle_minutes: int,
    probe_native: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], str | None, bool, list[str]]:
    raw_pool = str(instance.get("instance_pool") or "").strip().lower()
    if raw_pool == "training":
        raise APIError("CAPTION_INSTANCE_POOL_FORBIDDEN", "严禁选择或复用炼丹专用实例（training 池）执行批量打标", 409)
    pool = instance_pool_of(instance)
    if pool not in {POOL_REVERSE, POOL_NATIVE}:
        raise APIError("CAPTION_INSTANCE_POOL_FORBIDDEN", "该实例不在批量打标可复用算力池范围内", 409)
    actual = InstanceService._instance_spec(instance)
    if not actual or instance.get("provider", "mock") != provider:
        raise APIError("CAPTION_INSTANCE_INELIGIBLE", "该实例算力通道与当前选择不匹配", 409)
    eligible, warning = check_reverse_models_compute_eligibility(models, actual)
    if not eligible:
        raise APIError("CAPTION_INSTANCE_INELIGIBLE", warning or "实例算力规格不满足所选引擎需求", 409)
    lease = repo.get("leases", instance.get("lease_id"), owner_id)
    if not lease or not lease.get("handle") or lease.get("runtime_deleted") or instance.get("runtime_deleted"):
        raise APIError("CAPTION_INSTANCE_UNAVAILABLE", "实例租约尚未确认或已经释放", 409)
    now = time.time()
    shortened, reasons = False, []
    if pool == POOL_NATIVE:
        reverse_borrow.availability(lease, instance, now)
        if probe_native and reverse_borrow.probe(repo, owner_id, lease) != "idle":
            raise APIError("NATIVE_INSTANCE_BUSY", "原生 ComfyUI 队列忙碌或当前无法确认空闲", 409)
    else:
        if (
            instance.get("state") not in {"ready", "retained_idle"}
            or instance.get("current_job_id")
            or instance.get("manual_stop_requested")
            or instance.get("cleanup_claim_token")
            or lease.get("state") != "idle"
            or lease.get("current_job_id")
            or lease.get("cleanup_claim_token")
            or any(
                float(value) <= now
                for value in (
                    lease.get("idle_deadline_at"),
                    lease.get("deadline_epoch"),
                    instance.get("hard_deadline_at"),
                )
                if value is not None
            )
        ):
            raise APIError("CAPTION_INSTANCE_UNAVAILABLE", "该实例已被占用或即将过期", 409)
        shortened, reasons = evaluate_lifetime_shortening(
            instance,
            is_busy=False,
            new_lifecycle=lifecycle,
            new_retain_minutes=retain_idle_minutes,
            now=now,
            lease_idle_deadline=lease.get("idle_deadline_at"),
        )
    if provider == "colab":
        CuGuardService(repo).check(owner_id, provider, instance.get("account_id"), instance["id"])
    return lease, actual, warning, shortened, reasons


# ── Main Caption Service ──────────────────────────────────────────────────────


class CaptionService:
    """Owner-scoped batch captioning orchestrator."""

    def __init__(self, store, owner_id: str) -> None:
        self.store = store
        self.owner_id = owner_id
        self.repo = Repository(store)
        self.train_repo = TrainRepository(store)

    def _require_dataset(self, dataset_id: str) -> dict[str, Any]:
        ds = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if not ds:
            raise APIError("NOT_FOUND", "数据集不存在或已删除", 404)
        return ds

    def preview(self, dataset_id: str, params: dict[str, Any]) -> dict[str, Any]:
        ds = self._require_dataset(dataset_id)
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            self.store, self.owner_id, account_id=ds.get("drive_account_id"), operation="business_write"
        )
        engine = str(params.get("engine") or "wd14-swinv2-v3").strip()
        spec_def = caption_engine_spec(engine)
        wd14_override = params.get("wd14_model_key")
        vlm_override = params.get("vlm_model_key")
        model_keys, models = caption_required_models(engine, wd14_model_key=wd14_override, vlm_model_key=vlm_override)

        overwrite_mode = str(params.get("overwrite_mode") or "uncaptioned_only")
        item_ids = params.get("item_ids")
        resume_from_run_id = params.get("resume_from_run_id")
        retry_failed = bool(params.get("retry_failed", False))
        targets, target_summary = _select_target_items(
            self.train_repo,
            self.owner_id,
            dataset_id,
            overwrite_mode=overwrite_mode,
            item_ids=item_ids,
            resume_from_run_id=resume_from_run_id,
            retry_failed=retry_failed,
        )

        target_count = len(targets)
        est_minutes = round(max(1.0, (target_count * float(spec_def["est_seconds_per_image"]) + 45.0) / 60.0), 1)
        default_provider = "colab" if _real_enabled() else "mock"
        requested_provider = str(params.get("provider") or "").strip()
        if spec_def["min_compute"] == "cloud":
            provider = "hf_space" if engine == "hf_space_wd14" else "llm_api"
        else:
            provider = requested_provider or default_provider
            if provider not in {"colab", "mock"}:
                provider = default_provider

        account_id = params.get("account_id") or None
        lifecycle = str(params.get("lifecycle") or "save")
        if lifecycle not in {"save", "retain"}:
            lifecycle = "save"
        retain_idle_minutes = int(params.get("retain_idle_minutes") or 0)
        if lifecycle == "save":
            retain_idle_minutes = 0
        else:
            retain_idle_minutes = max(5, min(15, retain_idle_minutes or 10))

        # Handle free cloud engines
        if provider == "hf_space":
            hf_cfg = hf_wd_tagger.get_public_config(self.store, self.owner_id)
            create_opt = {
                "target_mode": "hf_space",
                "selectable": target_count > 0,
                "instance_pool": "hf_space",
                "effective_spec": spec_def["recommended_spec"],
                "hourly_rate": 0.0,
                "estimated_minutes": est_minutes,
                "space_url": hf_cfg["effective_space_url"],
                "warning": "图片将发送至外部 Hugging Face Space 批量打标，零 CU 消耗，请勿上传敏感图片",
                **({"reason": "没有符合条件的待打标图片"} if target_count == 0 else {}),
            }
            return {
                "dataset_id": dataset_id,
                "engine": engine,
                "provider": provider,
                "target_summary": target_summary,
                "estimated_minutes": est_minutes,
                "max_borrow_images": settings.lora_caption_max_borrow_images,
                "download_channel": "direct_server",
                "recommendation": {
                    "target_mode": "hf_space",
                    "target_instance_id": None,
                    "reason": "使用免 GPU Hugging Face Space 批量补标",
                },
                "create_new": create_opt,
                "reusable_instances": [],
                "engines": list(CAPTION_ENGINES.values()),
                "prompt_templates": list(CAPTION_PROMPT_TEMPLATES.values()),
                "dataset_default_prompt": ds.get("default_caption_prompt") or "",
            }

        if provider == "llm_api":
            llm_defaults = openai_compat.get_llm_defaults(self.store, self.owner_id)
            target_pid = params.get("llm_provider_id") or llm_defaults.get("default_vision_provider_id")
            prov = self.store.get("llm_providers", target_pid, self.owner_id) if target_pid else None
            prov_ok = bool(
                prov
                and prov.get("state") == "enabled"
                and prov.get("supports_vision")
                and str(prov.get("model") or "").strip()
            )
            create_opt = {
                "target_mode": "llm_api",
                "selectable": bool(prov_ok and target_count > 0),
                "instance_pool": "llm_api",
                "effective_spec": spec_def["recommended_spec"],
                "hourly_rate": 0.0,
                "estimated_minutes": est_minutes,
                "llm_provider_id": prov["id"] if prov_ok else None,
                "llm_provider_name": str(prov.get("name") or "") if prov_ok else None,
                "llm_model": str(prov.get("model") or "") if prov_ok else None,
                "warning": "图片将发送至外部视觉 LLM API 批量打标（免 GPU / 零 CU）",
            }
            if not prov_ok:
                create_opt.update(
                    reason="尚未配置或启用支持视觉能力的 LLM 渠道，请先在「设置 → 通知与外部服务」添加视觉渠道",
                    reason_code="LLM_VISION_PROVIDER_REQUIRED",
                )
            elif target_count == 0:
                create_opt.update(reason="没有符合条件的待打标图片", reason_code="CAPTION_EMPTY_TARGETS")
            return {
                "dataset_id": dataset_id,
                "engine": engine,
                "provider": provider,
                "target_summary": target_summary,
                "estimated_minutes": est_minutes,
                "max_borrow_images": settings.lora_caption_max_borrow_images,
                "download_channel": "direct_server",
                "recommendation": {
                    "target_mode": "llm_api",
                    "target_instance_id": None,
                    "reason": "使用免 GPU 视觉 LLM API 批量补标",
                },
                "create_new": create_opt,
                "reusable_instances": [],
                "engines": list(CAPTION_ENGINES.values()),
                "prompt_templates": list(CAPTION_PROMPT_TEMPLATES.values()),
                "dataset_default_prompt": ds.get("default_caption_prompt") or "",
                "llm_vision_providers": openai_compat.list_enabled_vision_providers(self.store, self.owner_id),
            }

        # Colab / Mock compute preview
        compute_spec = params.get("compute_spec") or spec_def["recommended_spec"]
        try:
            wanted_key = spec_key(compute_spec)
        except Exception as exc:
            raise APIError("CAPTION_COMPUTE_INVALID", "算力规格格式无效", 422) from exc

        dyn_rates = dynamic_rate_map(self.repo, self.owner_id) if provider != "mock" else {}
        create_new: dict[str, Any] = {
            "target_mode": "create_new",
            "selectable": False,
            "instance_pool": POOL_REVERSE,
            "effective_spec": wanted_key,
            "lifecycle": lifecycle,
            "retain_idle_minutes": retain_idle_minutes,
            "estimated_minutes": est_minutes,
        }
        try:
            if provider == "colab" and not _real_enabled():
                raise APIError("REAL_GPU_DISABLED", "真实 Colab 算力未启用", 409)
            eligible, warning = check_reverse_models_compute_eligibility(models, wanted_key)
            if not eligible:
                raise APIError("CAPTION_COMPUTE_INELIGIBLE", warning or "所选算力规格不满足引擎最低要求", 422)
            if provider == "colab":
                policy = _validate_allocation(self.repo, {"id": self.owner_id}, {"provider": "colab", "account_id": account_id})
                eff_acc = policy.get("account_id")
                if eff_acc and not _google_status(self.repo, self.owner_id, eff_acc)["colab"]["connected"]:
                    raise APIError("GOOGLE_NOT_CONNECTED", "请先授权对应 Google Colab 账户", 409)
                CuGuardService(self.repo).check(self.owner_id, "colab", eff_acc, None)
            info = _rate_info(self.repo, self.owner_id, provider, wanted_key, dynamic_rates=dyn_rates)
            create_new.update(
                hourly_rate=info["hourly_rate"],
                rate_source=info["rate_source"],
                warning=warning,
                selectable=target_count > 0,
            )
            if target_count == 0:
                create_new.update(reason="没有符合条件的待打标图片", reason_code="CAPTION_EMPTY_TARGETS")
        except APIError as exc:
            create_new.update(reason=exc.message, reason_code=exc.code)

        # Reusable instances: ONLY POOL_REVERSE and POOL_NATIVE, strictly NEVER POOL_TRAINING
        reusable: list[dict[str, Any]] = []
        for instance in self.repo.list("instances", self.owner_id):
            raw_pool = str(instance.get("instance_pool") or "").strip().lower()
            if raw_pool == "training":
                continue
            pool = instance_pool_of(instance)
            if pool not in {POOL_REVERSE, POOL_NATIVE} or instance.get("provider", "mock") != provider:
                continue
            if instance.get("state") not in {"ready", "retained_idle", "busy"}:
                continue
            actual = InstanceService._instance_spec(instance)
            if not actual or not check_reverse_models_compute_eligibility(models, actual)[0]:
                continue
            actual_key = spec_key(actual)
            accel = str(actual_key.get("accelerator") or "").upper()
            info = _rate_info(self.repo, self.owner_id, provider, actual_key, instance, dynamic_rates=dyn_rates)
            cached = instance.get("cached_reverse_models") or []
            overkill_hint = None
            if spec_def["kind"] == "wd14" and pool == POOL_NATIVE and accel in _BIG_GPU_SPECS:
                overkill_hint = "无需占用大卡：WD14 仅需廉价 CPU，也可选择 0 等待临时借用"
            option: dict[str, Any] = {
                "target_mode": "reuse_instance",
                "target_instance_id": instance["id"],
                "instance_pool": pool,
                "borrowed_native": pool == POOL_NATIVE,
                "effective_spec": actual_key,
                "accelerator": accel,
                "account_id": instance.get("account_id"),
                "instance_label": instance.get("instance_label"),
                "selectable": False,
                "cached_model_hit": all(k in cached for k in model_keys),
                "hourly_rate": info["hourly_rate"],
                "estimated_minutes": est_minutes,
                "overkill_hint": overkill_hint,
                "idle_deadline_at": instance.get("idle_deadline_at"),
            }
            try:
                lease, _, warn, shortened, reasons = _check_instance_for_caption(
                    self.repo,
                    self.owner_id,
                    instance,
                    provider,
                    models,
                    lifecycle=lifecycle,
                    retain_idle_minutes=retain_idle_minutes,
                    probe_native=True,
                )
                option.update(
                    selectable=target_count > 0,
                    warning=warn or (f"将通过互斥围栏借用该空闲原生实例约 {est_minutes} 分钟（不释放模型、不缩减保留时长）" if pool == POOL_NATIVE else None),
                    will_shorten_lifetime=shortened,
                    shortening_reasons=reasons,
                    idle_deadline_at=option["idle_deadline_at"] or lease.get("idle_deadline_at"),
                )
                if target_count == 0:
                    option.update(reason="没有符合条件的待打标图片", reason_code="CAPTION_EMPTY_TARGETS")
            except APIError as exc:
                if pool == POOL_REVERSE and exc.code == "CAPTION_INSTANCE_UNAVAILABLE":
                    continue
                option.update(reason=exc.message, reason_code=exc.code)
            reusable.append(option)

        # Smart recommendation per Spec 4.3.2
        recommendation = self._recommend_compute(
            spec_def,
            target_count=target_count,
            est_minutes=est_minutes,
            create_new=create_new,
            reusable=reusable,
        )

        return {
            "dataset_id": dataset_id,
            "engine": engine,
            "provider": provider,
            "target_summary": target_summary,
            "estimated_minutes": est_minutes,
            "max_borrow_images": settings.lora_caption_max_borrow_images,
            "download_channel": "signed_public_url" if is_public_site_url() else "short_lived_drive_token",
            "recommendation": recommendation,
            "create_new": create_new,
            "reusable_instances": reusable,
            "engines": list(CAPTION_ENGINES.values()),
            "prompt_templates": list(CAPTION_PROMPT_TEMPLATES.values()),
            "dataset_default_prompt": ds.get("default_caption_prompt") or "",
        }

    def _recommend_compute(
        self,
        spec_def: dict[str, Any],
        *,
        target_count: int,
        est_minutes: float,
        create_new: dict[str, Any],
        reusable: list[dict[str, Any]],
    ) -> dict[str, Any]:
        # Rule 1: WD14 v3 -> default recommend creating independent Colab CPU instance (save/run-and-destroy)
        if spec_def["kind"] == "wd14":
            # If an idle reverse CPU instance already exists, suggest reusing it or creating CPU
            idle_rev_cpu = next(
                (r for r in reusable if r["selectable"] and r["instance_pool"] == POOL_REVERSE and r["effective_spec"].get("variant") == "VARIANT_CPU"),
                None,
            )
            if idle_rev_cpu:
                return {
                    "target_mode": "reuse_instance",
                    "target_instance_id": idle_rev_cpu["target_instance_id"],
                    "reason": "复用当前空闲 CPU 打标实例，0 等待且成本最低",
                }
            return {
                "target_mode": "create_new",
                "target_instance_id": None,
                "reason": "WD14 推荐使用独立 Colab CPU 实例（约 0.07 CU/h，跑完即毁，无需占用大卡）",
            }

        # Rule 2: VLM or anima-dual
        max_borrow = int(settings.lora_caption_max_borrow_images)
        if target_count <= max_borrow:
            borrowable_native = next(
                (
                    r
                    for r in reusable
                    if r["selectable"]
                    and r["instance_pool"] == POOL_NATIVE
                    and r.get("accelerator") in _BORROW_RECOMMENDED_GPU_SPECS
                ),
                None,
            )
            if borrowable_native:
                return {
                    "target_mode": "reuse_instance",
                    "target_instance_id": borrowable_native["target_instance_id"],
                    "reason": f"检测到空闲 {borrowable_native['accelerator']} 原生实例且待打标 {target_count} 张 ≤ {max_borrow} 张，推荐借用（预计占用约 {est_minutes} 分钟，0 额外开机 CU）",
                }
        idle_rev_gpu = next(
            (r for r in reusable if r["selectable"] and r["instance_pool"] == POOL_REVERSE),
            None,
        )
        if idle_rev_gpu:
            return {
                "target_mode": "reuse_instance",
                "target_instance_id": idle_rev_gpu["target_instance_id"],
                "reason": f"复用当前空闲 {idle_rev_gpu['accelerator']} 打标实例，免重新开机与模型下载",
            }
        reason = (
            f"待打标 {target_count} 张超过借用建议阈值（{max_borrow} 张），推荐新建独立 T4 实例（跑完即毁）"
            if target_count > max_borrow
            else "当前无适合借用的 T4/L4 空闲原生实例，推荐新建独立 T4 实例（跑完即毁）"
        )
        return {
            "target_mode": "create_new",
            "target_instance_id": None,
            "reason": reason,
        }

    def submit(self, dataset_id: str, params: dict[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        if not idempotency_key or not idempotency_key.strip() or len(idempotency_key.strip()) > 200:
            raise APIError("IDEMPOTENCY_REQUIRED", "必须提供 Idempotency-Key，重试沿用原值", 422)
        idem_key = idempotency_key.strip()

        ds = self._require_dataset(dataset_id)
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            self.store, self.owner_id, account_id=ds.get("drive_account_id"), operation="business_write"
        )
        engine = str(params.get("engine") or "wd14-swinv2-v3").strip()
        spec_def = caption_engine_spec(engine)
        wd14_override = params.get("wd14_model_key")
        vlm_override = params.get("vlm_model_key")
        model_keys, models = caption_required_models(engine, wd14_model_key=wd14_override, vlm_model_key=vlm_override)

        overwrite_mode = str(params.get("overwrite_mode") or "uncaptioned_only")
        item_ids = params.get("item_ids")
        resume_from_run_id = params.get("resume_from_run_id") or None
        retry_failed = bool(params.get("retry_failed", False))
        prepend_trigger = bool(params.get("prepend_trigger", False))
        save_prompt_to_dataset = bool(params.get("save_prompt_to_dataset", False))
        prompt_tpl_key, system_prompt, user_prompt = _resolve_prompts(
            ds,
            prompt_template=params.get("prompt_template"),
            custom_system_prompt=params.get("custom_system_prompt"),
            custom_user_prompt=params.get("custom_user_prompt"),
        )
        wd14_params = {
            "general": float(params.get("wd14_general_threshold", WD14_DEFAULTS["general"])),
            "character": float(params.get("wd14_character_threshold", WD14_DEFAULTS["character"])),
            "general_mcut": bool(params.get("wd14_general_mcut", WD14_DEFAULTS["general_mcut"])),
            "character_mcut": bool(params.get("wd14_character_mcut", WD14_DEFAULTS["character_mcut"])),
            "keep_rating": bool(params.get("wd14_keep_rating", WD14_DEFAULTS["keep_rating"])),
            "replace_underscores": bool(params.get("wd14_replace_underscores", WD14_DEFAULTS["replace_underscores"])),
        }

        req_fingerprint = digest(
            {
                "kind": "dataset_caption",
                "dataset_id": dataset_id,
                "engine": engine,
                "wd14_model_key": wd14_override,
                "vlm_model_key": vlm_override,
                "overwrite_mode": overwrite_mode,
                "item_ids": sorted(item_ids) if item_ids else None,
                "resume_from_run_id": resume_from_run_id,
                "retry_failed": retry_failed,
                "target_mode": params.get("target_mode"),
                "target_instance_id": params.get("target_instance_id"),
                "provider": params.get("provider"),
                "account_id": params.get("account_id"),
            }
        )

        # Check idempotency BEFORE selecting targets (so retries return original run cleanly!)
        existing_job = self.repo.get_by_idempotency_key("jobs", self.owner_id, idem_key)
        if existing_job is not None:
            if existing_job.get("body_hash") != req_fingerprint:
                raise APIError("IDEMPOTENCY_CONFLICT", "相同幂等键不能用于不同批量打标参数", 409)
            existing_run = self.train_repo.get_caption_run_by_job(self.owner_id, existing_job["id"])
            if existing_run:
                return self._format_run_response(existing_run, existing_job)

        targets, target_summary = _select_target_items(
            self.train_repo,
            self.owner_id,
            dataset_id,
            overwrite_mode=overwrite_mode,
            item_ids=item_ids,
            resume_from_run_id=resume_from_run_id,
            retry_failed=retry_failed,
        )
        if not targets:
            raise APIError("CAPTION_EMPTY_TARGETS", "当前没有符合条件的待打标图片", 422)

        if save_prompt_to_dataset and user_prompt:
            self.train_repo.update_dataset(self.owner_id, dataset_id, {"default_caption_prompt": user_prompt})

        target_snapshots = [
            {
                "item_id": it["id"],
                "expected_version": int(it.get("version") or 0),
                "drive_file_id": it.get("drive_file_id"),
                "filename": it.get("filename"),
                "mime": it.get("mime"),
            }
            for it in targets
        ]
        allowed_file_ids = [str(it["drive_file_id"]) for it in targets if it.get("drive_file_id")]

        # Dispatch free cloud channels vs Colab/Mock compute
        if spec_def["min_compute"] == "cloud":
            return self._submit_free_cloud(
                ds=ds,
                engine=engine,
                spec_def=spec_def,
                params=params,
                idempotency_key=idem_key,
                req_fingerprint=req_fingerprint,
                overwrite_mode=overwrite_mode,
                resume_from_run_id=resume_from_run_id,
                target_snapshots=target_snapshots,
                allowed_file_ids=allowed_file_ids,
                prompt_tpl_key=prompt_tpl_key,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                prepend_trigger=prepend_trigger,
                wd14_params=wd14_params,
            )

        provider = str(params.get("provider") or ("colab" if _real_enabled() else "mock")).strip()
        if provider == "colab" and not _real_enabled():
            raise APIError("REAL_GPU_DISABLED", "真实 Colab 算力未启用", 409)
        if provider not in {"colab", "mock"}:
            raise APIError("CAPTION_PROVIDER_INVALID", f"不支持的算力通道：{provider}", 422)

        target_mode = str(params.get("target_mode") or "create_new").strip()
        target_instance_id = params.get("target_instance_id") or None
        if target_mode not in {"create_new", "reuse_instance"}:
            raise APIError("CAPTION_TARGET_INVALID", "必须明确选择新建实例或复用已有空闲实例", 422)
        reuse = target_mode == "reuse_instance"
        if reuse != bool(target_instance_id):
            raise APIError("CAPTION_TARGET_INVALID", "复用实例时必须指定 target_instance_id", 422)

        lifecycle = str(params.get("lifecycle") or "save")
        if lifecycle not in {"save", "retain"}:
            lifecycle = "save"
        retain_idle_minutes = 0 if lifecycle == "save" else max(5, min(15, int(params.get("retain_idle_minutes") or 10)))
        default_runtime_min = max(15, min(180, int(len(targets) * float(spec_def["est_seconds_per_image"]) / 60.0) + 20))
        max_runtime_minutes = max(10, min(240, int(params.get("max_runtime_minutes") or default_runtime_min)))

        instance = lease = None
        borrowed = False
        account_id = params.get("account_id") or None
        if reuse:
            instance = self.repo.get("instances", target_instance_id, self.owner_id)
            if not instance:
                raise APIError("NOT_FOUND", "指定的算力实例不存在", 404)
            borrowed = instance_pool_of(instance) == POOL_NATIVE
            lease, effective, _, shortened, _ = _check_instance_for_caption(
                self.repo,
                self.owner_id,
                instance,
                provider,
                models,
                lifecycle=lifecycle,
                retain_idle_minutes=retain_idle_minutes,
                probe_native=False,
            )
            if shortened and not params.get("confirm_lifetime_shortening"):
                raise APIError("CAPTION_LIFETIME_CONFIRMATION_REQUIRED", "请确认缩短实例保留时间", 409)
            account_id = instance.get("account_id")
        else:
            raw_spec = params.get("compute_spec") or spec_def["recommended_spec"]
            try:
                effective = spec_key(raw_spec)
            except Exception as exc:
                raise APIError("CAPTION_COMPUTE_INVALID", "算力规格格式无效", 422) from exc
            eligible, warning = check_reverse_models_compute_eligibility(models, effective)
            if not eligible:
                raise APIError("CAPTION_COMPUTE_INELIGIBLE", warning or "算力规格不满足引擎需求", 422)
            if provider == "colab":
                account_id = _validate_allocation(
                    self.repo, {"id": self.owner_id}, {"provider": "colab", "account_id": account_id}
                ).get("account_id")
                if account_id and not _google_status(self.repo, self.owner_id, account_id)["colab"]["connected"]:
                    raise APIError("GOOGLE_NOT_CONNECTED", "请先授权对应 Google Colab 账户", 409)
                CuGuardService(self.repo).check(self.owner_id, "colab", account_id, None)

        effective_key = spec_key(effective)
        rate = _rate_info(self.repo, self.owner_id, provider, effective_key, instance)["minute_rate"]
        job_id = str(uuid.uuid4())
        run_id = f"tcap_{uuid.uuid4().hex[:24]}"

        wd14_key = (wd14_override or spec_def.get("wd14_model_key")) if spec_def["kind"] in {"wd14", "dual"} else None
        vlm_key = (vlm_override or spec_def.get("vlm_model_key")) if spec_def["kind"] in {"vlm", "dual"} else None

        caption_request = {
            "caption_run_id": run_id,
            "dataset_id": dataset_id,
            "dataset_name": ds.get("name") or dataset_id,
            "engine": engine,
            "engine_label": spec_def["label"],
            "wd14_model_key": wd14_key,
            "vlm_model_key": vlm_key,
            "model_keys": model_keys,
            "overwrite_mode": overwrite_mode,
            "resume_from_run_id": resume_from_run_id,
            "trigger_word": ds.get("trigger_word") or "",
            "prepend_trigger": prepend_trigger,
            "rgba_bg_color": ds.get("rgba_bg_color") or "#FFFFFF",
            "prompt_template": prompt_tpl_key,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "wd14_params": wd14_params,
            "flush_size": int(settings.lora_caption_batch_flush_size),
            "target_mode": target_mode,
            "target_instance_id": target_instance_id,
            "effective_spec": effective_key,
            "borrowed_native": borrowed,
            "total_count": len(target_snapshots),
        }
        user_auto_account = not reuse and not bool(params.get("account_id"))
        policy = {
            "provider": provider,
            "account_id": account_id,
            "lifecycle": lifecycle,
            "retain_idle_minutes": retain_idle_minutes,
            "max_runtime_minutes": max_runtime_minutes,
            "reuse_action": "reuse" if reuse else "new",
            "instance_id": target_instance_id,
            "confirm_lifetime_shortening": bool(params.get("confirm_lifetime_shortening", False)),
        }
        admitted: dict[str, Any] = {
            "provider": provider,
            "project_id": None,
            "job_kind": "dataset_caption",
            "workflow_key": "tool/dataset-caption",
            "workflow_version": "1.0.0",
            "model_id": model_keys[0] if model_keys else engine,
            "caption_run_id": run_id,
            "caption_request": caption_request,
            "caption_allowed_file_ids": allowed_file_ids,
            "caption_summary": {
                "dataset_id": dataset_id,
                "dataset_name": ds.get("name") or dataset_id,
                "engine": engine,
                "engine_label": spec_def["label"],
                "total_count": len(target_snapshots),
                "acked_seq": 0,
                "completed_count": 0,
                "conflict_count": 0,
                "failed_count": 0,
            },
            "execution_policy": policy,
            "account_id": account_id,
            "drive_account_id": ds.get("drive_account_id"),
            "requested_account_id": None if user_auto_account else account_id,
            "auto_select_account": user_auto_account,
            "max_runtime_minutes": max_runtime_minutes,
            "instance_pool": POOL_NATIVE if borrowed else POOL_REVERSE,
            "requested_spec": effective_key,
            "initial_requested_spec": effective_key,
            "reverse_queue_deadline": time.time() + 86400,
            "generation_timeouts": not borrowed,
            "unit_rate": rate,
            "estimated_units": round(rate * max_runtime_minutes, 4) if rate is not None else None,
            "cu_accounting_mode": "native_session_reference" if borrowed else "session_proportional",
            "snapshot": {"dataset_caption": True, "caption_run_id": run_id, "dataset_id": dataset_id},
        }
        if borrowed and instance and lease:
            admitted.update(
                instance_id=instance["id"],
                lease_id=lease["id"],
                borrowed_native_session_id=ccu._session_id(self.owner_id, instance["id"]),
            )

        reserved = created = False
        job = None
        try:
            if borrowed and instance and lease:
                reverse_borrow.reserve(self.repo, self.owner_id, instance["id"], lease["id"], job_id)
                reserved = True
                if reverse_borrow.probe(self.repo, self.owner_id, lease) != "idle":
                    raise APIError("NATIVE_INSTANCE_BUSY", "原生 ComfyUI 队列忙碌或当前无法确认空闲", 409)

            def before_insert(session, _row):
                if borrowed and lease:
                    fresh = reverse_borrow._locked(session, reverse_borrow.GpuLeaseRow, self.owner_id, lease["id"])
                    if not fresh or reverse_borrow.borrowed(fresh.data) != job_id:
                        raise APIError("NATIVE_INSTANCE_BUSY", "原生借用已失效，请重新确认", 409)

            job, created = self.repo.create_job(
                self.owner_id,
                {"kind": "dataset_caption", "dataset_id": dataset_id},
                idem_key,
                admitted=admitted,
                record_id=job_id,
                before_insert=before_insert,
                request_hash=req_fingerprint,
            )
        except ValueError as exc:
            raise APIError("IDEMPOTENCY_CONFLICT", "相同幂等键不能用于不同批量打标参数", 409) from exc
        finally:
            if reserved and not created and instance and lease:
                reverse_borrow.release(self.repo, self.owner_id, instance["id"], lease["id"], job_id)

        run_data = {
            "execution_id": None,
            "engine": engine,
            "engine_label": spec_def["label"],
            "provider": provider,
            "overwrite_mode": overwrite_mode,
            "resume_from_run_id": resume_from_run_id,
            "prompt_template": prompt_tpl_key,
            "trigger_word": ds.get("trigger_word") or "",
            "target_mode": target_mode,
            "borrowed_native": borrowed,
            "target_items": target_snapshots,
            "acked_seq": 0,
            "final_seq": None,
            "completed_item_ids": [],
            "conflict_items": [],
            "failed_items": [],
            "tail_log": [],
            "stage": "queued",
            "stage_progress": 0.0,
            "stage_detail": "任务已入队，等待分配算力…",
        }
        run, _ = self.train_repo.create_caption_run_atomic(
            self.owner_id,
            dataset_id,
            run_id=run_id,
            job_id=job["id"],
            idempotency_key=idem_key,
            request_hash=req_fingerprint,
            data=run_data,
            state="queued",
        )
        return self._format_run_response(run, job)

    def _submit_free_cloud(
        self,
        *,
        ds: dict[str, Any],
        engine: str,
        spec_def: dict[str, Any],
        params: dict[str, Any],
        idempotency_key: str,
        req_fingerprint: str,
        overwrite_mode: str,
        resume_from_run_id: str | None,
        target_snapshots: list[dict[str, Any]],
        allowed_file_ids: list[str],
        prompt_tpl_key: str,
        system_prompt: str,
        user_prompt: str,
        prepend_trigger: bool,
        wd14_params: dict[str, Any],
    ) -> dict[str, Any]:
        provider = "hf_space" if engine == "hf_space_wd14" else "llm_api"
        llm_provider_id = None
        if provider == "llm_api":
            llm_defaults = openai_compat.get_llm_defaults(self.store, self.owner_id)
            llm_provider_id = params.get("llm_provider_id") or llm_defaults.get("default_vision_provider_id")
            prov = self.store.get("llm_providers", llm_provider_id, self.owner_id) if llm_provider_id else None
            if not prov or prov.get("state") != "enabled" or not prov.get("supports_vision"):
                raise APIError("LLM_VISION_PROVIDER_REQUIRED", "请先启用并选择支持视觉能力的 LLM 渠道", 409)

        job_id = str(uuid.uuid4())
        run_id = f"tcap_{uuid.uuid4().hex[:24]}"
        admitted = {
            "provider": provider,
            "project_id": None,
            "job_kind": "dataset_caption",
            "workflow_key": "tool/dataset-caption",
            "workflow_version": "1.0.0",
            "model_id": engine,
            "caption_run_id": run_id,
            "caption_request": {
                "caption_run_id": run_id,
                "dataset_id": ds["id"],
                "dataset_name": ds.get("name") or ds["id"],
                "engine": engine,
                "engine_label": spec_def["label"],
                "target_mode": provider,
                "borrowed_native": False,
                "total_count": len(target_snapshots),
                "trigger_word": ds.get("trigger_word") or "",
                "prepend_trigger": prepend_trigger,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "wd14_params": wd14_params,
                "llm_provider_id": llm_provider_id,
            },
            "caption_allowed_file_ids": allowed_file_ids,
            "caption_summary": {
                "dataset_id": ds["id"],
                "dataset_name": ds.get("name") or ds["id"],
                "engine": engine,
                "engine_label": spec_def["label"],
                "total_count": len(target_snapshots),
                "acked_seq": 0,
                "completed_count": 0,
                "conflict_count": 0,
                "failed_count": 0,
            },
            "execution_policy": {"provider": provider, "reuse_action": provider},
            "account_id": None,
            "drive_account_id": ds.get("drive_account_id"),
            "max_runtime_minutes": 60,
            "instance_pool": provider,
            "requested_spec": spec_def["recommended_spec"],
            "initial_requested_spec": spec_def["recommended_spec"],
            "unit_rate": 0.0,
            "estimated_units": 0.0,
            "actual_units": 0.0,
            "cu_accounting_mode": "external_free",
            "snapshot": {"dataset_caption": True, "caption_run_id": run_id, "dataset_id": ds["id"], provider: True},
        }
        job, created = self.repo.create_job(
            self.owner_id,
            {"kind": "dataset_caption", "dataset_id": ds["id"]},
            idempotency_key,
            admitted=admitted,
            record_id=job_id,
            request_hash=req_fingerprint,
        )
        run, _ = self.train_repo.create_caption_run_atomic(
            self.owner_id,
            ds["id"],
            run_id=run_id,
            job_id=job["id"],
            idempotency_key=idempotency_key,
            request_hash=req_fingerprint,
            data={
                "execution_id": f"free-{run_id}",
                "engine": engine,
                "engine_label": spec_def["label"],
                "provider": provider,
                "overwrite_mode": overwrite_mode,
                "resume_from_run_id": resume_from_run_id,
                "prompt_template": prompt_tpl_key,
                "trigger_word": ds.get("trigger_word") or "",
                "target_mode": provider,
                "borrowed_native": False,
                "target_items": target_snapshots,
                "acked_seq": 0,
                "final_seq": None,
                "completed_item_ids": [],
                "conflict_items": [],
                "failed_items": [],
                "tail_log": [],
                "stage": "caption_infer",
                "stage_progress": 0.0,
                "stage_detail": f"正在启动免 GPU 批量打标（{spec_def['label']}）…",
            },
            state="running",
        )
        if created:
            now = time.time()
            job = self.repo.transition_job(
                job["id"],
                self.owner_id,
                "running",
                "免 GPU 批量打标已启动",
                {"stage": "caption_infer", "stage_started": now, "execution_started_at": now, "stage_progress": 0.0},
                now,
                expected_state="queued",
            )
            cancel_ev = threading.Event()
            with _FREE_CAPTION_LOCK:
                _FREE_CAPTION_CANCELS[job["id"]] = cancel_ev
                _FREE_CAPTION_FUTURES[job["id"]] = _FREE_CAPTION_EXECUTOR.submit(
                    _run_free_cloud_caption_job,
                    self.store,
                    self.owner_id,
                    job["id"],
                    run["id"],
                    cancel_ev,
                )
        return self._format_run_response(run, job)

    def get_run(self, run_id: str) -> dict[str, Any]:
        run = self.train_repo.get_caption_run(self.owner_id, run_id)
        if not run:
            raise APIError("NOT_FOUND", "批量打标记录不存在", 404)
        job = self.repo.get("jobs", run["job_id"], self.owner_id) if run.get("job_id") else None
        return self._format_run_response(run, job, enrich_conflicts=True)

    def list_runs(self, dataset_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        self._require_dataset(dataset_id)
        runs = self.train_repo.list_caption_runs(self.owner_id, dataset_id, limit=limit)
        out: list[dict[str, Any]] = []
        for run in runs:
            job = self.repo.get("jobs", run["job_id"], self.owner_id) if run.get("job_id") else None
            out.append(self._format_run_response(run, job, enrich_conflicts=False))
        return out

    def resolve_conflicts(self, run_id: str, resolutions: list[dict[str, Any]]) -> dict[str, Any]:
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(self.store, self.owner_id, operation="business_write")
        result = self.train_repo.resolve_caption_conflicts_atomic(self.owner_id, run_id, resolutions)
        run = result["run"]
        job = self.repo.get("jobs", run["job_id"], self.owner_id) if run and run.get("job_id") else None
        formatted = self._format_run_response(run, job, enrich_conflicts=True)
        formatted["accepted_count"] = result["accepted_count"]
        formatted["kept_count"] = result["kept_count"]
        formatted["dataset"] = result["dataset"]
        return formatted

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        job = self.repo.get("jobs", job_id, self.owner_id)
        if not job or job.get("job_kind") != "dataset_caption":
            raise APIError("NOT_FOUND", "批量打标作业不存在", 404)
        run = self.train_repo.get_caption_run_by_job(self.owner_id, job_id)
        if job.get("provider") in {"hf_space", "llm_api"}:
            cancel_free_caption_job(job_id)
            if job.get("state") not in {"completed", "failed", "cancelled"}:
                job = self.repo.update("jobs", job_id, {"cancel_requested": True}, self.owner_id)
                if not is_free_caption_job_active(job_id):
                    job = self.repo.transition_job(
                        job_id,
                        self.owner_id,
                        "cancelled",
                        "免 GPU 批量打标已取消",
                        {"requested_outcome": "cancelled", "stage_progress": None, "stage_detail": None},
                        time.time(),
                    )
                    if run and run.get("state") not in {"completed", "cancelled", "failed", "partial_interrupted"}:
                        run = self.train_repo.update_caption_run(self.owner_id, run["id"], {}, state="cancelled")
            return self._format_run_response(run, job, enrich_conflicts=True) if run else {"job_id": job_id, "state": job.get("state")}

        if job.get("state") not in {"completed", "failed", "cancelled"}:
            job = self.repo.update("jobs", job_id, {"cancel_requested": True}, self.owner_id)
            if job.get("state") in {"queued", "validating", "waiting_for_capacity"} and not job.get("lease_id") and not job.get("instance_id"):
                job = self.repo.transition_job(
                    job_id,
                    self.owner_id,
                    "cancelled",
                    "批量打标任务已取消",
                    {"requested_outcome": "cancelled"},
                    time.time(),
                )
                if run:
                    run = self.train_repo.update_caption_run(self.owner_id, run["id"], {}, state="cancelled")
        return self._format_run_response(run, job, enrich_conflicts=True) if run else {"job_id": job_id, "state": job.get("state")}

    def _format_run_response(
        self,
        run: dict[str, Any],
        job: dict[str, Any] | None,
        *,
        enrich_conflicts: bool = False,
    ) -> dict[str, Any]:
        four = compute_caption_run_four_states(run)
        conflicts = [dict(c) for c in (run.get("conflict_items") or []) if isinstance(c, dict)]
        if enrich_conflicts and conflicts:
            for c in conflicts:
                iid = str(c.get("item_id") or "")
                live_item = self.train_repo.get_item(self.owner_id, run["dataset_id"], iid) if iid else None
                if live_item is not None:
                    c["live_version"] = int(live_item.get("version") or 0)
                    c["live_caption"] = str(live_item.get("caption") or "")
                    c["stale_since_conflict"] = int(live_item.get("version") or 0) != int(c.get("conflict_version") or 0)
                    c["thumb_url"] = f"/api/gpu/train/datasets/{quote(run['dataset_id'], safe='')}/items/{quote(iid, safe='')}/thumb"
                else:
                    c["live_version"] = c.get("conflict_version")
                    c["live_caption"] = c.get("current_caption")
                    c["stale_since_conflict"] = False
        return {
            **run,
            "conflict_items": conflicts,
            "four_states": four,
            "total_count": four["total_count"],
            "completed_count": four["completed_count"],
            "conflict_count": four["conflict_count"],
            "failed_count": four["failed_count"],
            "unacked_count": four["unacked_count"],
            "job_state": (job or {}).get("state"),
            "job_stage": (job or {}).get("stage") or run.get("stage"),
            "job_stage_progress": (job or {}).get("stage_progress") if (job or {}).get("stage_progress") is not None else run.get("stage_progress"),
            "job_stage_detail": (job or {}).get("stage_detail") or run.get("stage_detail"),
            "job_error_code": (job or {}).get("error_code"),
            "job_error_message": (job or {}).get("error_message"),
            "cancel_requested": bool((job or {}).get("cancel_requested")),
            "can_resume": run.get("state") in {"partial_interrupted", "cancelled", "failed"} and (
                four["unacked_count"] > 0 or four["failed_count"] > 0
            ),
        }


# ── Free Cloud Batch Runner (HF Space WD14 / LLM Vision API) ──────────────────


def cancel_free_caption_job(job_id: str) -> bool:
    with _FREE_CAPTION_LOCK:
        ev = _FREE_CAPTION_CANCELS.get(job_id)
        if ev is None:
            return False
        ev.set()
        return True


def is_free_caption_job_active(job_id: str) -> bool:
    with _FREE_CAPTION_LOCK:
        return job_id in _FREE_CAPTION_CANCELS


def _run_free_cloud_caption_job(
    store,
    owner_id: str,
    job_id: str,
    run_id: str,
    cancel_event: threading.Event,
) -> None:
    repo = Repository(store)
    train_repo = TrainRepository(store)
    tail_log: list[str] = []
    try:
        job = repo.get("jobs", job_id, owner_id)
        run = train_repo.get_caption_run(owner_id, run_id)
        if not job or not run:
            return
        req = dict(job.get("caption_request") or {})
        engine = str(req.get("engine") or "")
        trigger_word = str(req.get("trigger_word") or "")
        prepend_trigger = bool(req.get("prepend_trigger", False))
        targets = list(run.get("target_items") or [])
        total = len(targets)
        drive_account_id = job.get("drive_account_id")
        storage = DriveStorage.open_for_recorded_account(
            {"id": job_id, "owner_id": owner_id, "drive_account_id": drive_account_id},
            repo,
            owner_id,
            drive_account_id,
        )
        try:
            for seq, item in enumerate(targets, start=1):
                fresh_job = repo.get("jobs", job_id, owner_id) or job
                if cancel_event.is_set() or fresh_job.get("cancel_requested"):
                    tail_log.append(f"收到取消信号，已停止（已处理 {seq - 1}/{total}）")
                    train_repo.update_caption_run(owner_id, run_id, {"tail_log": tail_log[-100:]}, state="cancelled")
                    repo.transition_job(
                        job_id,
                        owner_id,
                        "cancelled",
                        "免 GPU 批量打标已取消",
                        {"requested_outcome": "cancelled", "stage_progress": None, "stage_detail": None},
                        time.time(),
                    )
                    return
                item_id = str(item.get("item_id") or "")
                filename = str(item.get("filename") or item_id)
                file_id = str(item.get("drive_file_id") or "")
                try:
                    img_bytes = storage.download_file_bytes(file_id, max_bytes=32 * 1024 * 1024)
                    wd14_tags = None
                    vlm_caption = None
                    if engine == "hf_space_wd14":
                        space_url, hf_token, _ = hf_wd_tagger.get_runtime_config(store, owner_id)
                        client = hf_wd_tagger.HfSpaceWdTaggerClient(space_url, token=hf_token)
                        wd_res = client.tag_image(
                            img_bytes,
                            model_key="wd14-swinv2-v3",
                            params=dict(req.get("wd14_params") or WD14_DEFAULTS),
                            cancel_event=cancel_event,
                        )
                        wd14_tags = str(wd_res.get("tags_text") or "").strip()
                        caption = format_single_caption(trigger_word, wd14_tags, prepend_trigger=prepend_trigger)
                    else:
                        prov_id = str(req.get("llm_provider_id") or "")
                        rt = openai_compat.resolve_provider_runtime(store, owner_id, prov_id)
                        encoded = encode_image_for_llm(img_bytes, max_edge=REVERSE_MAX_EDGE)
                        enforce_payload_budget([encoded])
                        messages = [
                            {"role": "system", "content": str(req.get("system_prompt") or "")},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": encoded["data_url"]}},
                                    {"type": "text", "text": str(req.get("user_prompt") or "")},
                                ],
                            },
                        ]
                        res_text, _thinking, _usage, _trunc = openai_compat.stream_chat_completion_sync(
                            rt,
                            messages,
                            cancel_event=cancel_event,
                        )
                        vlm_caption = str(res_text or "").strip()
                        caption = format_single_caption(trigger_word, vlm_caption, prepend_trigger=prepend_trigger)
                    tail_log.append(f"[{seq}/{total}] 已完成 {filename}")
                    batch_rec = {
                        "seq": seq,
                        "item_id": item_id,
                        "caption": caption,
                        "wd14_tags": wd14_tags,
                        "vlm_caption": vlm_caption,
                        "error": None,
                    }
                except Exception as exc:
                    tail_log.append(f"[{seq}/{total}] 跳过失败项 {filename} ({type(exc).__name__})")
                    batch_rec = {
                        "seq": seq,
                        "item_id": item_id,
                        "caption": None,
                        "wd14_tags": None,
                        "vlm_caption": None,
                        "error": f"{type(exc).__name__}: {exc}"[:240],
                    }

                pct = round(seq / max(1, total) * 100.0, 1)
                applied = train_repo.apply_caption_results_batch_atomic(
                    owner_id,
                    run_id,
                    [batch_rec],
                    tail_log=tail_log[-100:],
                    stage="caption_infer",
                    stage_progress=pct,
                    stage_detail=f"免 GPU 批量打标进度：{seq}/{total}",
                    caption_source=f"caption:{engine}",
                )
                run_now = applied["run"]
                four = compute_caption_run_four_states(run_now)
                repo.update(
                    "jobs",
                    job_id,
                    {
                        "stage": "caption_infer",
                        "stage_progress": pct,
                        "stage_detail": f"免 GPU 批量打标进度：{seq}/{total}",
                        "caption_summary": {
                            **(job.get("caption_summary") or {}),
                            "acked_seq": applied["acked_seq"],
                            "completed_count": four["completed_count"],
                            "conflict_count": four["conflict_count"],
                            "failed_count": four["failed_count"],
                        },
                    },
                    owner_id,
                )
        finally:
            storage.close()

        train_repo.update_caption_run(
            owner_id,
            run_id,
            {"final_seq": total, "stage": "caption_infer", "stage_progress": 100.0, "completed_at": utc_isoformat(utcnow())},
            state="completed",
        )
        repo.transition_job(
            job_id,
            owner_id,
            "completed",
            "免 GPU 批量打标已完成",
            {"stage_progress": None, "stage_detail": None, "execution_ended_at": time.time(), "actual_units": 0.0},
            time.time(),
        )
    except Exception as exc:
        log.warning("free cloud caption job %s failed: %s", job_id, exc)
        with contextlib.suppress(Exception):
            fresh_run = train_repo.get_caption_run(owner_id, run_id)
            acked = int((fresh_run or {}).get("acked_seq") or 0)
            train_repo.update_caption_run(
                owner_id,
                run_id,
                {"tail_log": [*tail_log[-99:], f"任务异常终止：{type(exc).__name__}"]},
                state="partial_interrupted" if acked > 0 else "failed",
            )
            repo.transition_job(
                job_id,
                owner_id,
                "failed",
                "免 GPU 批量打标失败",
                {
                    "error_code": "CAPTION_FREE_RUNNER_FAILED",
                    "error_message": str(exc)[:240],
                    "execution_ended_at": time.time(),
                    "actual_units": 0.0,
                },
                time.time(),
            )
    finally:
        with _FREE_CAPTION_LOCK:
            _FREE_CAPTION_CANCELS.pop(job_id, None)
            _FREE_CAPTION_FUTURES.pop(job_id, None)


__all__ = [
    "CAPTION_ENGINES",
    "CAPTION_PROMPT_TEMPLATES",
    "CaptionService",
    "cancel_free_caption_job",
    "caption_engine_spec",
    "caption_required_models",
    "compute_caption_run_four_states",
    "format_anima_dual_caption",
    "format_single_caption",
    "is_free_caption_job_active",
    "is_public_site_url",
    "open_drive_readonly_stream",
    "resolve_signed_download_context",
    "sign_caption_download_url",
    "verify_caption_download_sig",
]
