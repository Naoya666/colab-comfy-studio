"""Training base model catalog (external_first), scene recipes, and dynamic-rate CU estimation."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

from . import native_presets, rates
from .train_repository import GPU_VRAM_GB, TRAINING_ARCH_MIN_VRAM_GB


def _known_preset_model(name: str) -> dict[str, Any] | None:
    for item in native_presets.KNOWN_MODEL_LIST:
        if item.get("name") == name:
            return copy.deepcopy(item)
    return None


def _base_model_entry(
    role: str,
    *,
    category: str,
    filename: str,
    label: str,
    repo_id: str,
    repo_path: str,
    revision: str = "main",
    approx_gb: float = 0.0,
    sha256: str | None = None,
    size: int | None = None,
    optional: bool = False,
    prefs_key: str | None = None,
    note: str = "",
) -> dict[str, Any]:
    preset = _known_preset_model(filename)
    entry: dict[str, Any] = {
        "role": role,
        "category": category,
        "filename": filename,
        "label": label,
        "repo_id": (preset or {}).get("repo_id") or repo_id,
        "repo_path": (preset or {}).get("repo_path") or repo_path,
        "revision": (preset or {}).get("revision") or revision,
        "download_url": (preset or {}).get("url")
        or native_presets._hf_url(repo_id, repo_path, revision),
        "approx_gb": float((preset or {}).get("approx_gb") or approx_gb),
        "optional": bool(optional),
        "source_mode": "external_first",
    }
    resolved_sha = (sha256 or (preset or {}).get("sha256") or "").strip().lower() or None
    resolved_size = size if size is not None else (preset or {}).get("size")
    if resolved_sha:
        entry["sha256"] = resolved_sha
    if resolved_size:
        entry["size"] = int(resolved_size)
    if prefs_key:
        entry["prefs_key"] = prefs_key
    if note:
        entry["note"] = note
    return entry


# Distilled inference-only base models forbidden for bare light-mode LoRA training (Spec §5.3)
FORBIDDEN_DISTILLED_BASE_MODELS: dict[str, str] = {
    "krea2_turbo_fp8.safetensors": "krea2_turbo_fp8 为蒸馏推理底模，轻炼丹禁止裸训，请选用非蒸馏 Krea-2 RAW",
    "moss_image_sft_int8_convrot.safetensors": "MOSS-Image SFT INT8 仅作预览/推理权重，训练请使用非蒸馏 MOSS-Image Base",
}


# Training base model catalog aligned with native_presets.py & PoC-5 prefs.json keys
TRAIN_BASE_MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "anima": {
        "arch": "anima",
        "cli_family": "anima",
        "label": "Anima",
        "stage": "p2",
        "available_headless": True,
        "available_native": True,
        "min_vram_gb": TRAINING_ARCH_MIN_VRAM_GB["anima"],
        "min_gpu": "T4",
        "recommended_gpus": ["L4", "T4"],
        "description": "二次元/插画与现代 DiT 轻炼丹主力架构，T4（INT8）与 L4（原生 BF16）均已真机验证。",
        "components": {
            "dit": _base_model_entry(
                "dit",
                category="diffusion_models",
                filename="anima-base-v1.0.safetensors",
                label="Anima Base v1.0 DiT",
                repo_id="circlestone-labs/Anima",
                repo_path="split_files/diffusion_models/anima-base-v1.0.safetensors",
                approx_gb=4.1,
                prefs_key="anima_dit",
            ),
            "text_encoder": _base_model_entry(
                "text_encoder",
                category="text_encoders",
                filename="qwen_3_06b_base.safetensors",
                label="Qwen3 0.6B Text Encoder",
                repo_id="circlestone-labs/Anima",
                repo_path="split_files/text_encoders/qwen_3_06b_base.safetensors",
                approx_gb=1.2,
                prefs_key="anima_text_encoder",
            ),
            "vae": _base_model_entry(
                "vae",
                category="vae",
                filename="qwen_image_vae.safetensors",
                label="Qwen Image VAE",
                repo_id="Comfy-Org/Krea-2",
                repo_path="vae/qwen_image_vae.safetensors",
                approx_gb=0.24,
                prefs_key="anima_vae",
            ),
        },
    },
    "krea2": {
        "arch": "krea2",
        "cli_family": "krea2",
        "label": "Krea-2 RAW",
        "stage": "p3",
        "available_headless": False,
        "available_native": True,
        "min_vram_gb": TRAINING_ARCH_MIN_VRAM_GB["krea2"],
        "min_gpu": "L4",
        "recommended_gpus": ["L4", "A100"],
        "description": "12B 非蒸馏写实/艺术 DiT（阶段 3 开放轻炼丹配方；原生 Fizgig 工作台可提前挂载使用）。",
        "components": {
            "dit": _base_model_entry(
                "dit",
                category="diffusion_models",
                filename="krea2_raw.safetensors",
                label="Krea-2 RAW 12B DiT（非蒸馏）",
                repo_id="krea/krea-realtime-video",
                repo_path="krea2_raw.safetensors",
                approx_gb=24.0,
                prefs_key="krea2_raw_dit",
                note="需绑定非蒸馏 Krea-2 RAW 单文件（禁止用 krea2_turbo_fp8 裸训）",
            ),
            "text_encoder": _base_model_entry(
                "text_encoder",
                category="text_encoders",
                filename="qwen3vl_4b_fp8_scaled.safetensors",
                label="Qwen3-VL 4B Text Encoder",
                repo_id="Comfy-Org/Krea-2",
                repo_path="text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
                approx_gb=4.88,
                prefs_key="krea2_text_encoder",
            ),
            "vae": _base_model_entry(
                "vae",
                category="vae",
                filename="qwen_image_vae.safetensors",
                label="Qwen Image VAE",
                repo_id="Comfy-Org/Krea-2",
                repo_path="vae/qwen_image_vae.safetensors",
                approx_gb=0.24,
                prefs_key="krea2_vae",
            ),
        },
    },
    "moss": {
        "arch": "moss",
        "cli_family": "moss_image",
        "label": "MOSS-Image Base",
        "stage": "p3",
        "available_headless": False,
        "available_native": True,
        "min_vram_gb": TRAINING_ARCH_MIN_VRAM_GB["moss"],
        "min_gpu": "L4",
        "recommended_gpus": ["L4", "A100"],
        "description": "5B 非蒸馏 MOSS-Image Base（CLI 映射为 moss_image；阶段 3 开放轻炼丹配方）。",
        "components": {
            "dit": _base_model_entry(
                "dit",
                category="diffusion_models",
                filename="moss_image_base.safetensors",
                label="MOSS-Image Base 5B DiT（非蒸馏）",
                repo_id="Comfy-Org/MOSS-Image",
                repo_path="diffusion_models/moss_image_base.safetensors",
                approx_gb=10.0,
                prefs_key="moss_image_dit",
                note="训练须使用非蒸馏 MOSS-Image Base",
            ),
            "text_encoder": _base_model_entry(
                "text_encoder",
                category="text_encoders",
                filename="qwen3.5_9b_w4a8_gptq.safetensors",
                label="Qwen3.5-9B Text Encoder",
                repo_id="Comfy-Org/MOSS-Image",
                repo_path="text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
                approx_gb=6.84,
                prefs_key="moss_image_text_encoder",
            ),
            "vae": _base_model_entry(
                "vae",
                category="vae",
                filename="flux2-vae.safetensors",
                label="FLUX.2 VAE",
                repo_id="Comfy-Org/MOSS-Image",
                repo_path="vae/flux2-vae.safetensors",
                approx_gb=0.31,
                prefs_key="moss_image_vae",
            ),
        },
    },
}


# Six scene recipes per Spec §5.4 (Anima P2 live; Krea-2 & MOSS-Image reserved for P3)
TRAIN_RECIPES: list[dict[str, Any]] = [
    {
        "id": "anima-character",
        "name": "Anima 角色 LoRA",
        "arch": "anima",
        "cli_family": "anima",
        "concept_type": "character",
        "stage": "p2",
        "available": True,
        "summary": "面向角色一致性与服设细节，默认开启 DOP 防底模遗忘。",
        "defaults": {
            "network_type": "lora",
            "network_dim": 16,
            "network_alpha": 16,
            "learning_rate": 5e-5,
            "optimizer": "adamw8bit",
            "lr_scheduler": "cosine",
            "max_train_epochs": 16,
            "num_repeats": 2,
            "batch_size": 1,
            "save_every_n_epochs": 4,
            "sample_every_n_epochs": 4,
            "resolution": 1024,
            "precision_mode": "auto",
            "enable_dop": True,
            "block_swap": "auto",
            "save_state": True,
            "keep_tokens": 1,
        },
        "recommended_steps_range": [1000, 1400],
    },
    {
        "id": "anima-style",
        "name": "Anima 画风 LoRA",
        "arch": "anima",
        "cli_family": "anima",
        "concept_type": "style",
        "stage": "p2",
        "available": True,
        "summary": "面向笔触、构图与色调迁移，采用较高秩（dim=32/alpha=16），可折叠切换 LoKR。",
        "defaults": {
            "network_type": "lora",
            "network_dim": 32,
            "network_alpha": 16,
            "learning_rate": 8e-5,
            "optimizer": "adamw8bit",
            "lr_scheduler": "cosine",
            "max_train_epochs": 20,
            "num_repeats": 2,
            "batch_size": 1,
            "save_every_n_epochs": 5,
            "sample_every_n_epochs": 5,
            "resolution": 1024,
            "precision_mode": "auto",
            "enable_dop": False,
            "block_swap": "auto",
            "save_state": True,
            "keep_tokens": 1,
        },
        "recommended_steps_range": [1400, 1800],
    },
    {
        "id": "krea2-character",
        "name": "Krea-2 角色 LoRA",
        "arch": "krea2",
        "cli_family": "krea2",
        "concept_type": "character",
        "stage": "p3",
        "available": False,
        "summary": "阶段 3 开放：强制两步预缓存 + L4 auto 量化与自动 block-swap，开启 DOP。",
        "defaults": {
            "network_type": "lora",
            "network_dim": 16,
            "network_alpha": 16,
            "learning_rate": 1e-4,
            "optimizer": "adamw8bit",
            "lr_scheduler": "cosine",
            "max_train_epochs": 16,
            "num_repeats": 2,
            "batch_size": 1,
            "save_every_n_epochs": 4,
            "sample_every_n_epochs": 4,
            "resolution": 1024,
            "precision_mode": "auto",
            "enable_dop": True,
            "block_swap": "auto",
            "save_state": True,
            "keep_tokens": 1,
        },
        "recommended_steps_range": [1000, 1400],
    },
    {
        "id": "krea2-style",
        "name": "Krea-2 画风 LoRA",
        "arch": "krea2",
        "cli_family": "krea2",
        "concept_type": "style",
        "stage": "p3",
        "available": False,
        "summary": "阶段 3 开放：较高秩捕捉光影与写实构图风格，强制预缓存。",
        "defaults": {
            "network_type": "lora",
            "network_dim": 32,
            "network_alpha": 16,
            "learning_rate": 1e-4,
            "optimizer": "adamw8bit",
            "lr_scheduler": "cosine",
            "max_train_epochs": 20,
            "num_repeats": 2,
            "batch_size": 1,
            "save_every_n_epochs": 4,
            "sample_every_n_epochs": 4,
            "resolution": 1024,
            "precision_mode": "auto",
            "enable_dop": False,
            "block_swap": "auto",
            "save_state": True,
            "keep_tokens": 1,
        },
        "recommended_steps_range": [1400, 1600],
    },
    {
        "id": "moss-character",
        "name": "MOSS-Image 角色 LoRA",
        "arch": "moss",
        "cli_family": "moss_image",
        "concept_type": "character",
        "stage": "p3",
        "available": False,
        "summary": "阶段 3 开放：强制预缓存 9B TE，启用 MOSS 推荐调度与高频留点。",
        "defaults": {
            "network_type": "lora",
            "network_dim": 16,
            "network_alpha": 16,
            "learning_rate": 8e-5,
            "optimizer": "adamw8bit",
            "lr_scheduler": "cosine",
            "max_train_epochs": 12,
            "num_repeats": 2,
            "batch_size": 1,
            "save_every_n_epochs": 3,
            "sample_every_n_epochs": 3,
            "resolution": 1024,
            "precision_mode": "auto",
            "enable_dop": True,
            "block_swap": "auto",
            "save_state": True,
            "keep_tokens": 1,
        },
        "recommended_steps_range": [700, 1000],
    },
    {
        "id": "moss-style",
        "name": "MOSS-Image 画风 LoRA",
        "arch": "moss",
        "cli_family": "moss_image",
        "concept_type": "style",
        "stage": "p3",
        "available": False,
        "summary": "阶段 3 开放：MOSS-Image 风格迁移配方，收紧默认 epoch 上限防早熟过拟合。",
        "defaults": {
            "network_type": "lora",
            "network_dim": 24,
            "network_alpha": 16,
            "learning_rate": 1e-4,
            "optimizer": "adamw8bit",
            "lr_scheduler": "cosine",
            "max_train_epochs": 14,
            "num_repeats": 2,
            "batch_size": 1,
            "save_every_n_epochs": 3,
            "sample_every_n_epochs": 3,
            "resolution": 1024,
            "precision_mode": "auto",
            "enable_dop": False,
            "block_swap": "auto",
            "save_state": True,
            "keep_tokens": 1,
        },
        "recommended_steps_range": [900, 1200],
    },
]

TRAIN_RECIPE_BY_ID: dict[str, dict[str, Any]] = {r["id"]: r for r in TRAIN_RECIPES}


# Empirically measured seconds/step from PoC-7 (T4 & L4) + conservative scaling for A100/H100
_STEP_SECONDS_TABLE: dict[tuple[str, str, int], float] = {
    ("anima", "T4", 768): 8.5,
    ("anima", "T4", 1024): 18.0,
    ("anima", "L4", 768): 1.35,
    ("anima", "L4", 1024): 2.05,
    ("anima", "A100", 768): 0.75,
    ("anima", "A100", 1024): 1.15,
    ("anima", "H100", 768): 0.45,
    ("anima", "H100", 1024): 0.68,
    ("krea2", "L4", 1024): 6.5,
    ("krea2", "A100", 1024): 2.8,
    ("krea2", "H100", 1024): 1.5,
    ("moss", "L4", 1024): 4.5,
    ("moss", "A100", 1024): 2.0,
    ("moss", "H100", 1024): 1.1,
}

# PoC-3 recommended max steps per epoch so single epoch stays <= 240s within 360s graceful stop window
_RECOMMENDED_MAX_STEPS_PER_EPOCH: dict[tuple[str, str, int], int] = {
    ("anima", "T4", 768): 24,
    ("anima", "T4", 1024): 12,
    ("anima", "L4", 768): 140,
    ("anima", "L4", 1024): 100,
    ("anima", "A100", 1024): 180,
    ("anima", "H100", 1024): 240,
    ("krea2", "L4", 1024): 36,
    ("krea2", "A100", 1024): 80,
    ("moss", "L4", 1024): 48,
    ("moss", "A100", 1024): 100,
}

_COLD_OVERHEAD_MINUTES: dict[str, float] = {
    "T4": 4.5,
    "L4": 2.8,
    "A100": 2.5,
    "H100": 2.5,
}


def normalize_arch(arch: str | None) -> str:
    raw = str(arch or "anima").strip().lower()
    if raw == "moss_image":
        return "moss"
    return raw


def get_recipe(recipe_id: str | None) -> dict[str, Any] | None:
    if not recipe_id:
        return None
    item = TRAIN_RECIPE_BY_ID.get(str(recipe_id).strip())
    return copy.deepcopy(item) if item else None


def get_arch_catalog(arch: str) -> dict[str, Any] | None:
    entry = TRAIN_BASE_MODEL_CATALOG.get(normalize_arch(arch))
    return copy.deepcopy(entry) if entry else None


def _spec_accelerator(spec: Mapping[str, Any] | str | None) -> str:
    _, canonical = rates.normalize_rate_spec(spec)
    if canonical and canonical.get("accelerator"):
        return str(canonical["accelerator"]).upper()
    if isinstance(spec, str) and spec.strip():
        return spec.strip().upper()
    return "L4"


def estimate_step_seconds(arch: str, gpu_spec: Mapping[str, Any] | str | None, resolution: int = 1024) -> float:
    norm_arch = normalize_arch(arch)
    accel = _spec_accelerator(gpu_spec)
    res_bucket = 768 if int(resolution or 1024) <= 768 else 1024
    if (norm_arch, accel, res_bucket) in _STEP_SECONDS_TABLE:
        return _STEP_SECONDS_TABLE[(norm_arch, accel, res_bucket)]
    if (norm_arch, accel, 1024) in _STEP_SECONDS_TABLE:
        base = _STEP_SECONDS_TABLE[(norm_arch, accel, 1024)]
        return round(base * (0.65 if res_bucket <= 768 else 1.0), 2)
    return 3.0


def recommended_max_steps_per_epoch(
    arch: str,
    gpu_spec: Mapping[str, Any] | str | None,
    resolution: int = 1024,
) -> int:
    norm_arch = normalize_arch(arch)
    accel = _spec_accelerator(gpu_spec)
    res_bucket = 768 if int(resolution or 1024) <= 768 else 1024
    if (norm_arch, accel, res_bucket) in _RECOMMENDED_MAX_STEPS_PER_EPOCH:
        return _RECOMMENDED_MAX_STEPS_PER_EPOCH[(norm_arch, accel, res_bucket)]
    sec = max(0.2, estimate_step_seconds(norm_arch, accel, resolution))
    return max(8, int(240.0 // sec))


def estimate_training_cu(
    repo_or_store,
    owner_id: str,
    *,
    arch: str,
    gpu_spec: Mapping[str, Any] | str,
    image_count: int,
    num_repeats: int = 1,
    batch_size: int = 1,
    max_train_epochs: int = 16,
    resolution: int = 1024,
    sample_every_n_epochs: int = 4,
    sample_prompt_count: int = 1,
    warm_reuse: bool = False,
    post_idle_minutes: int = 0,
) -> dict[str, Any]:
    """Compute step counts, single-epoch timing, graceful-stop risk, and dynamic-rate CU estimate."""
    norm_arch = normalize_arch(arch)
    accel = _spec_accelerator(gpu_spec)
    _, canonical_spec = rates.normalize_rate_spec(gpu_spec)
    rate_info = rates.resolve_rate_info_for_owner(repo_or_store, owner_id, canonical_spec or gpu_spec)
    hourly_rate = float(rate_info.get("hourly_rate") or rates.HOURLY.get(accel, 1.64))

    imgs = max(1, int(image_count or 1))
    repeats = max(1, int(num_repeats or 1))
    bs = max(1, int(batch_size or 1))
    epochs = max(1, int(max_train_epochs or 1))
    steps_per_epoch = max(1, math.ceil((imgs * repeats) / float(bs)))
    total_steps = steps_per_epoch * epochs

    sec_per_step = estimate_step_seconds(norm_arch, accel, resolution)
    est_sec_per_epoch = round(steps_per_epoch * sec_per_step, 1)
    max_rec_steps = recommended_max_steps_per_epoch(norm_arch, accel, resolution)

    sample_rounds = (epochs // max(1, int(sample_every_n_epochs))) if sample_every_n_epochs and sample_every_n_epochs > 0 else 0
    sec_per_sample = 22.0 if accel == "T4" else 6.0
    sample_seconds = sample_rounds * max(0, int(sample_prompt_count)) * sec_per_sample
    cache_seconds = imgs * (1.2 if accel == "T4" else 0.45) + (25.0 if accel == "T4" else 12.0)
    overhead_minutes = 0.4 if warm_reuse else _COLD_OVERHEAD_MINUTES.get(accel, 3.0)

    train_minutes = (total_steps * sec_per_step + sample_seconds + cache_seconds) / 60.0
    total_minutes = round(overhead_minutes + train_minutes + max(0, int(post_idle_minutes or 0)), 1)
    est_cu = round(hourly_rate * (total_minutes / 60.0), 3)
    est_cu_low = round(est_cu * 0.85, 3)
    est_cu_high = round(est_cu * 1.25, 3)

    epoch_exceeds_grace_warning = est_sec_per_epoch > 240.0
    warning_msg = None
    if epoch_exceeds_grace_warning:
        warning_msg = (
            f"当前单 Epoch 约 {steps_per_epoch} 步（预计 {int(est_sec_per_epoch)}s > 240s），"
            f"触发早停或熔断时可能超出 360s 优雅存盘窗口；建议将单 Epoch 步数控制在 {max_rec_steps} 步以内"
            f"（降低 num_repeats 或调小分辨率）。"
        )

    return {
        "arch": norm_arch,
        "accelerator": accel,
        "spec": canonical_spec,
        "vram_gb": GPU_VRAM_GB.get(accel),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "sec_per_step": sec_per_step,
        "estimated_seconds_per_epoch": est_sec_per_epoch,
        "recommended_max_steps_per_epoch": max_rec_steps,
        "epoch_exceeds_grace_warning": epoch_exceeds_grace_warning,
        "epoch_warning_message": warning_msg,
        "estimated_train_minutes": round(train_minutes, 1),
        "estimated_total_minutes": total_minutes,
        "hourly_cu_rate": round(hourly_rate, 4),
        "rate_source": rate_info.get("rate_source") or "reference",
        "estimated_cu": est_cu,
        "estimated_cu_range": [est_cu_low, est_cu_high],
    }


def resolve_base_models_for_owner(
    repo,
    owner_id: str,
    arch: str,
    *,
    overrides: Mapping[str, Any] | None = None,
    download_priority: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve training base model components for an architecture against owner's ModelLibrary.

    Default download policy is ``external_first`` (direct HF download with owner's HF token,
    falling back to Drive when available), matching native ComfyUI behavior.
    """
    catalog = get_arch_catalog(arch)
    if not catalog:
        return {}
    priority = (download_priority or "external_first").strip().lower()
    if priority not in {"external_first", "drive_first"}:
        priority = "external_first"

    try:
        owner_models = repo.list("model_library", owner_id) if repo is not None else []
    except Exception:
        owner_models = []
    by_id = {str(m.get("id")): m for m in owner_models if isinstance(m, dict) and m.get("id")}
    by_filename: dict[str, dict[str, Any]] = {}
    for m in owner_models:
        if not isinstance(m, dict):
            continue
        fname = str(m.get("filename") or "").strip().lower()
        if not fname:
            continue
        # Prefer ready Drive-backed entry over remote_only if duplicate filenames exist
        prev = by_filename.get(fname)
        if prev is None or (prev.get("state") != "ready" and m.get("state") == "ready"):
            by_filename[fname] = m

    overrides_map = overrides if isinstance(overrides, Mapping) else {}
    resolved: dict[str, dict[str, Any]] = {}
    for role, default_entry in catalog["components"].items():
        override = overrides_map.get(role)
        matched_row: dict[str, Any] | None = None
        custom_url: str | None = None
        custom_source_mode: str | None = None
        if isinstance(override, str) and override.strip():
            matched_row = by_id.get(override.strip()) or by_filename.get(override.strip().lower())
        elif isinstance(override, Mapping):
            oid = str(override.get("model_id") or "").strip()
            ofname = str(override.get("filename") or "").strip().lower()
            if oid and oid in by_id:
                matched_row = by_id[oid]
            elif ofname and ofname in by_filename:
                matched_row = by_filename[ofname]
            if isinstance(override.get("download_url"), str) and override["download_url"].strip():
                custom_url = override["download_url"].strip()
            if isinstance(override.get("source_mode"), str) and override["source_mode"].strip() in {
                "external_first",
                "drive_first",
            }:
                custom_source_mode = override["source_mode"].strip()

        if matched_row is None:
            matched_row = by_filename.get(default_entry["filename"].lower())

        in_drive = bool(matched_row and matched_row.get("state") == "ready" and matched_row.get("drive_file_id"))
        ext_url = (
            custom_url
            or (matched_row.get("download_url") if matched_row else None)
            or default_entry.get("download_url")
        )
        fname = (matched_row.get("filename") if matched_row else None) or default_entry["filename"]
        sha = (
            (matched_row.get("sha256") or matched_row.get("expected_sha256"))
            if matched_row
            else default_entry.get("sha256")
        )
        size = (
            (matched_row.get("size") or matched_row.get("expected_size"))
            if matched_row
            else default_entry.get("size")
        )
        source_mode = custom_source_mode or priority
        resolved[role] = {
            "role": role,
            "category": (matched_row.get("model_type") if matched_row else None) or default_entry["category"],
            "model_id": matched_row.get("id") if matched_row else None,
            "filename": fname,
            "label": (matched_row.get("display_name") if matched_row else None) or default_entry["label"],
            "sha256": str(sha).lower() if sha else None,
            "size": int(size) if isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0 else None,
            "approx_gb": default_entry.get("approx_gb", 0.0),
            "drive_file_id": matched_row.get("drive_file_id") if in_drive else None,
            "drive_account_id": matched_row.get("drive_account_id") if in_drive else None,
            "download_url": ext_url,
            "in_drive": in_drive,
            "source_mode": source_mode,
            "prefs_key": default_entry.get("prefs_key"),
            "ready": bool(in_drive or ext_url),
        }
    return resolved


def list_recipes_payload(
    repo,
    owner_id: str,
    *,
    gpu_spec: Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Build the GET /api/gpu/train/recipes response payload."""
    from .train_fizgig_backend import FizgigBackend

    backend = FizgigBackend()
    catalog_out: dict[str, Any] = {}
    capabilities_matrix: dict[str, dict[str, Any]] = {}
    gpu_list = ["T4", "L4", "A100", "H100"]
    for arch, entry in TRAIN_BASE_MODEL_CATALOG.items():
        resolved_components = resolve_base_models_for_owner(repo, owner_id, arch)
        catalog_out[arch] = {
            **entry,
            "components": resolved_components,
        }
        capabilities_matrix[arch] = {
            gpu: backend.capabilities_for(arch, gpu)
            for gpu in gpu_list
        }

    recipes_out = []
    for recipe in TRAIN_RECIPES:
        item = copy.deepcopy(recipe)
        if gpu_spec is not None:
            item["selected_gpu_capabilities"] = backend.capabilities_for(recipe["arch"], gpu_spec)
        recipes_out.append(item)

    return {
        "backend": backend.name,
        "backend_commit": backend.pinned_commit,
        "recipes": recipes_out,
        "base_model_catalog": catalog_out,
        "capabilities": capabilities_matrix,
        "forbidden_distilled_models": dict(FORBIDDEN_DISTILLED_BASE_MODELS),
    }
