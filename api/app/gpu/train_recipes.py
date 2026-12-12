"""Training base model catalog (external_first), scene recipes, and dynamic-rate CU estimation."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath
from typing import Any

from app.common import APIError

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
    default_enabled_headless: bool | None = None,
    default_enabled_native: bool | None = None,
    alt_filenames: tuple[str, ...] = (),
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
        "default_enabled_headless": (not optional) if default_enabled_headless is None else bool(default_enabled_headless),
        "default_enabled_native": (not optional) if default_enabled_native is None else bool(default_enabled_native),
        "alt_filenames": list(alt_filenames),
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


# Distilled / SFT inference-only base models forbidden for bare light-mode LoRA training (Spec §5.3)
FORBIDDEN_DISTILLED_BASE_MODELS: dict[str, str] = {
    "krea2_turbo_fp8.safetensors": "krea2_turbo_fp8 为蒸馏推理底模，轻炼丹禁止裸训，请选用非蒸馏 Krea-2 RAW",
    "krea2_turbo_fp8_scaled.safetensors": "krea2_turbo_fp8_scaled 为蒸馏推理底模，轻炼丹禁止裸训，请选用非蒸馏 Krea-2 RAW",
    "moss_image_sft_int8_convrot.safetensors": "MOSS-Image SFT INT8 仅作预览/推理权重，训练请使用非蒸馏 MOSS-Image Base",
    "moss_image_sft_bf16.safetensors": "MOSS-Image SFT BF16 仅作预览/推理权重，训练请使用非蒸馏 MOSS-Image Base",
    "kromoss_bf16.safetensors": "Kromoss 蒸馏权重易在 750 步左右过拟合，训练请使用非蒸馏 MOSS-Image Base",
    "kromoss_int8_convrot.safetensors": "Kromoss 蒸馏权重易在 750 步左右过拟合，训练请使用非蒸馏 MOSS-Image Base",
}

# Text encoder builds known to be incompatible with pinned Fizgig v9.9.5 loaders
INCOMPATIBLE_TEXT_ENCODERS: dict[tuple[str, str], str] = {
    ("moss", "qwen3.5_9b_w4a8_gptq.safetensors"): (
        "Fizgig MOSS-Image 文本编码器不支持 asym_w4a8_int8（GPTQ）权重，"
        "请改用 qwen3.5_9b_int8_convrot.safetensors 或 qwen3.5_9b_bf16.safetensors"
    ),
    ("krea2", "qwen3vl_4b_int8_convrot.safetensors"): (
        "Fizgig Krea-2 文本编码器不支持 int8_convrot 权重，"
        "请改用 qwen3vl_4b_fp8_scaled.safetensors 或 qwen3vl_4b_bf16.safetensors"
    ),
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
        "available_headless": True,
        "available_native": True,
        "min_vram_gb": TRAINING_ARCH_MIN_VRAM_GB["krea2"],
        "min_gpu": "L4",
        "recommended_gpus": ["L4", "A100"],
        "description": "12B 非蒸馏写实/艺术 DiT，强制分步预缓存；L4 自动启用 INT8 + block-swap 并挂载 Turbo Speed LoRA 加速 8–10 步预览采样。",
        "components": {
            "dit": _base_model_entry(
                "dit",
                category="diffusion_models",
                filename="krea2_raw_bf16.safetensors",
                label="Krea-2 RAW 12B DiT（非蒸馏）",
                repo_id="Comfy-Org/Krea-2",
                repo_path="diffusion_models/krea2_raw_bf16.safetensors",
                approx_gb=25.9,
                alt_filenames=("krea2_raw.safetensors",),
                prefs_key="krea2_raw_dit",
                note="非蒸馏 Krea-2 RAW 训练底模（禁止使用 krea2_turbo_fp8 裸训）",
            ),
            "text_encoder": _base_model_entry(
                "text_encoder",
                category="text_encoders",
                filename="qwen3vl_4b_fp8_scaled.safetensors",
                label="Qwen3-VL 4B Text Encoder (FP8)",
                repo_id="Comfy-Org/Krea-2",
                repo_path="text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
                approx_gb=5.2,
                alt_filenames=("qwen3vl_4b_bf16.safetensors",),
                prefs_key="krea2_text_encoder",
                note="预缓存后自动卸载释放显存，较 BF16 节省 ~3.4 GB 显存",
            ),
            "vae": _base_model_entry(
                "vae",
                category="vae",
                filename="qwen_image_vae.safetensors",
                label="Qwen Image VAE",
                repo_id="Comfy-Org/Krea-2",
                repo_path="vae/qwen_image_vae.safetensors",
                approx_gb=0.25,
                prefs_key="krea2_vae",
            ),
            "speed_lora": _base_model_entry(
                "speed_lora",
                category="loras",
                filename="krea2_turbo_lora_rank_64_bf16.safetensors",
                label="Krea-2 Turbo Speed LoRA（预览加速）",
                repo_id="Comfy-Org/Krea-2",
                repo_path="loras/krea2_turbo_lora_rank_64_bf16.safetensors",
                approx_gb=0.47,
                optional=True,
                default_enabled_headless=True,
                default_enabled_native=True,
                prefs_key="krea2_turbo_lora",
                note="仅用于训练期与工作台 8–10 步快速预览采样，不参与训练更新",
            ),
            "preview_dit": _base_model_entry(
                "preview_dit",
                category="diffusion_models",
                filename="krea2_turbo_fp8_scaled.safetensors",
                label="Krea-2 Turbo DiT（可选工作台预览）",
                repo_id="Comfy-Org/Krea-2",
                repo_path="diffusion_models/krea2_turbo_fp8_scaled.safetensors",
                approx_gb=13.1,
                optional=True,
                default_enabled_headless=False,
                default_enabled_native=False,
                prefs_key="krea2_turbo_dit",
                note="可选原生 Repair Studio 快速预览底模；未挂载时自动复用 RAW + Turbo Speed LoRA",
            ),
        },
    },
    "moss": {
        "arch": "moss",
        "cli_family": "moss_image",
        "label": "MOSS-Image Base",
        "stage": "p3",
        "available_headless": True,
        "available_native": True,
        "min_vram_gb": TRAINING_ARCH_MIN_VRAM_GB["moss"],
        "min_gpu": "L4",
        "recommended_gpus": ["L4", "A100"],
        "description": "5B 非蒸馏 MOSS-Image Base（CLI 显式映射 moss_image），强制分步预缓存 9B Qwen3.5 TE 并启用 Fizgig 推荐 Clean-end share 时间步调度。",
        "components": {
            "dit": _base_model_entry(
                "dit",
                category="diffusion_models",
                filename="moss_image_base_bf16.safetensors",
                label="MOSS-Image Base 5B DiT（非蒸馏）",
                repo_id="Comfy-Org/MOSS-Image",
                repo_path="diffusion_models/moss_image_base_bf16.safetensors",
                approx_gb=10.16,
                alt_filenames=("moss_image_base.safetensors",),
                prefs_key="moss_image_dit",
                note="非蒸馏 MOSS-Image Base 训练底模（禁止使用 SFT/Kromoss 裸训）",
            ),
            "text_encoder": _base_model_entry(
                "text_encoder",
                category="text_encoders",
                filename="qwen3.5_9b_int8_convrot.safetensors",
                label="Qwen3.5-9B Text Encoder (INT8 ConvRot)",
                repo_id="Comfy-Org/MOSS-Image",
                repo_path="text_encoders/qwen3.5_9b_int8_convrot.safetensors",
                approx_gb=9.75,
                sha256="32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a",
                alt_filenames=("qwen3.5_9b_bf16.safetensors",),
                prefs_key="moss_image_text_encoder",
                note="Fizgig 实测兼容且余弦相似度 0.99953（预缓存后卸载释放显存；不支持 w4a8 GPTQ 版）",
            ),
            "vae": _base_model_entry(
                "vae",
                category="vae",
                filename="flux2-vae_small.safetensors",
                label="FLUX.2 VAE (Small Decoder)",
                repo_id="Comfy-Org/MOSS-Image",
                repo_path="vae/flux2-vae_small.safetensors",
                approx_gb=0.25,
                alt_filenames=("flux2-vae.safetensors", "ae.safetensors"),
                prefs_key="moss_image_vae",
                note="MOSS-Image 原生小解码器版本，可兼容已有 flux2-vae.safetensors",
            ),
            "speed_lora": _base_model_entry(
                "speed_lora",
                category="loras",
                filename="8-steps-dmd-lora.safetensors",
                label="MOSS-Image Turbo LoRA（可选预览加速）",
                repo_id="lodestones/Kromoss",
                repo_path="8-steps-dmd-lora.safetensors",
                approx_gb=1.19,
                optional=True,
                default_enabled_headless=False,
                default_enabled_native=False,
                prefs_key="moss_image_turbo_lora",
                note="可选 8 步预览加速 LoRA（角色相似度评判建议关闭，以完整质量采样为准）",
            ),
            "preview_dit": _base_model_entry(
                "preview_dit",
                category="diffusion_models",
                filename="moss_image_sft_int8_convrot.safetensors",
                label="MOSS-Image SFT DiT（可选预览）",
                repo_id="Comfy-Org/MOSS-Image",
                repo_path="diffusion_models/moss_image_sft_int8_convrot.safetensors",
                approx_gb=5.41,
                optional=True,
                default_enabled_headless=False,
                default_enabled_native=False,
                prefs_key="moss_image_sft_dit",
                note="可选原生 Fizgig 预览底模（仅预览/Repair Studio 使用，绝不参与训练）",
            ),
        },
    },
}


# Six scene recipes per Spec §5.4 (Anima P2 + Krea-2 & MOSS-Image P3 all live)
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
        "available": True,
        "summary": "强制两步预缓存 + L4 auto 量化与自动 block-swap，默认挂载 Turbo Speed LoRA 加速预览，开启 DOP。",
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
            "use_speed_lora_preview": True,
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
        "available": True,
        "summary": "较高秩（dim=32/α=16）捕捉光影与写实构图风格，强制预缓存并启用 Turbo Speed LoRA 预览。",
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
            "use_speed_lora_preview": True,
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
        "available": True,
        "summary": "强制分步预缓存 9B TE，启用 MOSS 推荐 Clean-end share（11:7:40:8:3）调度与每 3 Epoch 高频留点。",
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
            "use_speed_lora_preview": False,
            "moss_lownoise_schedule": "11:7:40:8:3",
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
        "available": True,
        "summary": "MOSS-Image 风格迁移配方，强制预缓存 9B TE，启用推荐时间步调度并收紧默认 Epoch 上限防早熟过拟合。",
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
            "use_speed_lora_preview": False,
            "moss_lownoise_schedule": "11:7:40:8:3",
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
    ("anima", "G4", 768): 0.65,
    ("anima", "G4", 1024): 0.95,
    ("anima", "H100", 768): 0.45,
    ("anima", "H100", 1024): 0.68,
    ("krea2", "L4", 1024): 8.0,
    ("krea2", "A100", 1024): 2.8,
    ("krea2", "G4", 1024): 2.2,
    ("krea2", "H100", 1024): 1.5,
    ("moss", "L4", 1024): 4.5,
    ("moss", "A100", 1024): 2.0,
    ("moss", "G4", 1024): 1.6,
    ("moss", "H100", 1024): 1.1,
}

# PoC-3 recommended max steps per epoch so single epoch stays <= 240s within 360s graceful stop window
_RECOMMENDED_MAX_STEPS_PER_EPOCH: dict[tuple[str, str, int], int] = {
    ("anima", "T4", 768): 24,
    ("anima", "T4", 1024): 12,
    ("anima", "L4", 768): 140,
    ("anima", "L4", 1024): 100,
    ("anima", "A100", 1024): 180,
    ("anima", "G4", 1024): 200,
    ("anima", "H100", 1024): 240,
    ("krea2", "L4", 1024): 28,
    ("krea2", "A100", 1024): 80,
    ("krea2", "G4", 1024): 96,
    ("moss", "L4", 1024): 48,
    ("moss", "A100", 1024): 100,
    ("moss", "G4", 1024): 120,
}

_COLD_OVERHEAD_MINUTES: dict[str, float] = {
    "T4": 4.5,
    "L4": 2.8,
    "A100": 2.5,
    "G4": 2.5,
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
        "seconds_per_step": sec_per_step,
        "estimated_seconds_per_epoch": est_sec_per_epoch,
        "single_epoch_seconds": est_sec_per_epoch,
        "recommended_max_steps_per_epoch": max_rec_steps,
        "epoch_exceeds_grace_warning": epoch_exceeds_grace_warning,
        "exceeds_graceful_window": epoch_exceeds_grace_warning,
        "epoch_warning_message": warning_msg,
        "graceful_window_warning": warning_msg,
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
        selector = ""
        if isinstance(override, str):
            selector = override.strip()
            if selector:
                matched_row = by_id.get(selector) or by_filename.get(selector.lower())
        elif isinstance(override, Mapping):
            oid = str(override.get("model_id") or "").strip()
            ofname = str(override.get("filename") or "").strip().lower()
            selector = oid or ofname
            # An explicit library ID must not fall back to a different row with the same name.
            matched_row = by_id.get(oid) if oid else by_filename.get(ofname)
            if isinstance(override.get("download_url"), str) and override["download_url"].strip():
                custom_url = override["download_url"].strip()
            if isinstance(override.get("source_mode"), str) and override["source_mode"].strip() in {
                "external_first",
                "drive_first",
            }:
                custom_source_mode = override["source_mode"].strip()

        is_override = bool(selector or custom_url)
        if selector and (not matched_row or matched_row.get("state") not in {"ready", "remote_only"}):
            raise APIError("MODEL_NOT_FOUND", f"槽位 {role} 的模型 {selector} 不存在或尚未就绪，请重新选择", 404)
        if not is_override:
            matched_row = by_filename.get(default_entry["filename"].lower())
        if not is_override and matched_row is None:
            for alt_name in default_entry.get("alt_filenames") or ():
                cand = by_filename.get(str(alt_name).strip().lower())
                if cand is not None:
                    matched_row = cand
                    break

        in_drive = bool(matched_row and matched_row.get("state") == "ready" and matched_row.get("drive_file_id"))
        ext_url = (
            custom_url
            or (matched_row.get("download_url") if matched_row else None)
            or (None if is_override and matched_row is not None else default_entry.get("download_url"))
        )
        if is_override and not in_drive and not ext_url:
            raise APIError("MODEL_UNAVAILABLE", f"槽位 {role} 的自定义模型没有可用的下载来源", 422)
        fname = (matched_row.get("filename") if matched_row else None) or default_entry["filename"]
        sha = (
            (matched_row.get("sha256") or matched_row.get("expected_sha256"))
            if matched_row
            else (None if custom_url else default_entry.get("sha256"))
        )
        size = (
            (matched_row.get("size") or matched_row.get("expected_size"))
            if matched_row
            else (None if custom_url else default_entry.get("size"))
        )
        computed_approx_gb = default_entry.get("approx_gb", 0.0)
        if isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0:
            computed_approx_gb = round(float(size) / (1024 ** 3), 2)
        elif is_override:
            computed_approx_gb = 0.0
        source_mode = custom_source_mode or priority
        resolved_source = "drive_library" if (in_drive and (source_mode == "drive_first" or not ext_url)) else "external_url"
        resolved[role] = {
            "role": role,
            "category": (matched_row.get("model_type") if matched_row else None) or default_entry["category"],
            "model_id": matched_row.get("id") if matched_row else None,
            "model_library_id": matched_row.get("id") if matched_row else None,
            "filename": fname,
            "label": (matched_row.get("display_name") if matched_row else None) or default_entry["label"],
            "default_filename": default_entry["filename"],
            "default_label": default_entry["label"],
            "is_override": bool(is_override),
            "repo_id": None if is_override else default_entry.get("repo_id"),
            "repo_path": None if is_override else default_entry.get("repo_path"),
            "revision": None if is_override else default_entry.get("revision"),
            "sha256": str(sha).lower() if sha else None,
            "size": int(size) if isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0 else None,
            "approx_gb": computed_approx_gb,
            "optional": bool(default_entry.get("optional", False)),
            "default_enabled_headless": bool(default_entry.get("default_enabled_headless", not default_entry.get("optional", False))),
            "default_enabled_native": bool(default_entry.get("default_enabled_native", not default_entry.get("optional", False))),
            "drive_file_id": matched_row.get("drive_file_id") if in_drive else None,
            "drive_account_id": matched_row.get("drive_account_id") if in_drive else None,
            "download_url": ext_url,
            "in_drive": in_drive,
            "drive_ready": in_drive,
            "source_mode": source_mode,
            "resolved_source": resolved_source,
            "prefs_key": default_entry.get("prefs_key"),
            "note": default_entry.get("note") or "",
            "ready": bool(in_drive or ext_url),
        }
    return resolved


def unique_model_mounts(entries: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The worker flattens each mount directory. Only share a path for the same weights."""
    by_name: dict[str, dict[str, Any]] = {}
    for entry in entries:
        name = PurePosixPath(str(entry["filename"])).name
        key = name.casefold()
        prev = by_name.get(key)
        if prev is None:
            by_name[key] = {**entry, "filename": name}
            continue
        if prev.get("sha256") and entry.get("sha256"):
            same = prev["sha256"].lower() == entry["sha256"].lower()
        else:
            # A shared fallback URL alone cannot identify two different Drive files.
            sources = ("model_id", "drive_file_id", "download_url")
            same = any(prev.get(k) for k in sources) and all(prev.get(k) == entry.get(k) for k in sources)
        incompatible_size = any(
            prev.get(k) and entry.get(k) and prev[k] != entry[k] for k in ("size", "size_bytes")
        )
        if not same or incompatible_size or prev["filename"] != name:
            raise APIError(
                "MODEL_FILENAME_CONFLICT",
                f"挂载文件名冲突：{name}。请移除其中一个模型或在模型库中改名后重试。",
                422,
            )
        for field in ("sha256", "size", "size_bytes"):
            if not prev.get(field) and entry.get(field):
                prev[field] = entry[field]
        if prev.get("optional") and not entry.get("optional"):
            prev["optional"] = False
    return list(by_name.values())


def native_model_mounts(
    by_arch: Mapping[str, Any], extra_models: list[dict], optional_roles: list[str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Use identical optional-role selection and filename checks at preview and launch."""
    entries = []
    paths: dict[str, dict[str, str]] = {}
    for arch, components in by_arch.items():
        if not isinstance(components, Mapping):
            continue
        paths[arch] = {}
        for role, entry in components.items():
            if not isinstance(entry, Mapping) or not entry.get("filename"):
                continue
            if (entry.get("optional") and not entry.get("default_enabled_native")
                    and role not in optional_roles and f"{arch}:{role}" not in optional_roles):
                continue
            entries.append(entry)
            paths[arch][role] = PurePosixPath(entry["filename"]).name
    return unique_model_mounts([*entries, *extra_models]), paths


def headless_model_mounts(
    components: Mapping[str, Any], config: Mapping[str, Any], runtime_params: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    want_speed = (
        runtime_params.get("use_speed_lora_preview")
        and int(config.get("sample_every_n_epochs") or 0) > 0
        and any(str(p).strip() for p in config.get("sample_prompts") or [])
    )
    selected = {
        role: entry for role, entry in components.items()
        if isinstance(entry, Mapping) and entry.get("filename")
        and (not entry.get("optional") or (role == "speed_lora" and want_speed))
    }
    paths = {role: PurePosixPath(entry["filename"]).name for role, entry in selected.items()}
    return unique_model_mounts(selected.values()), paths


_ROLE_EXPECTED_CATEGORIES: dict[str, set[str]] = {
    "dit": {"diffusion_models", "checkpoints", "unet"},
    "preview_dit": {"diffusion_models", "checkpoints", "unet"},
    "text_encoder": {"text_encoders", "clip"},
    "vae": {"vae"},
    "speed_lora": {"loras"},
}


def detect_base_model_warnings(arch: str, components: Mapping[str, Any] | None) -> list[str]:
    """Return non-fatal compatibility warnings for selected base models (used in Native Fizgig preview)."""
    if not isinstance(components, Mapping):
        return []
    norm_arch = normalize_arch(arch)
    warnings: list[str] = []
    dit_entry = components.get("dit")
    dit_fname = str((dit_entry or {}).get("filename") or "").strip().lower() if isinstance(dit_entry, Mapping) else ""
    if dit_fname in FORBIDDEN_DISTILLED_BASE_MODELS:
        warnings.append(f"[{norm_arch.upper()}] {FORBIDDEN_DISTILLED_BASE_MODELS[dit_fname]}（原生工作台允许挂载用于预览/实验）")
    te_entry = components.get("text_encoder")
    te_fname = str((te_entry or {}).get("filename") or "").strip().lower() if isinstance(te_entry, Mapping) else ""
    if (norm_arch, te_fname) in INCOMPATIBLE_TEXT_ENCODERS:
        warnings.append(f"[{norm_arch.upper()}] {INCOMPATIBLE_TEXT_ENCODERS[(norm_arch, te_fname)]}")
    for role, comp in components.items():
        if not isinstance(comp, Mapping) or not comp.get("is_override"):
            continue
        expected = _ROLE_EXPECTED_CATEGORIES.get(role)
        actual_cat = str(comp.get("category") or "").strip().lower()
        if expected and actual_cat and actual_cat not in expected:
            warnings.append(
                f"[{norm_arch.upper()}] 槽位 {role} 当前自定义模型类型为 {actual_cat}（建议 {', '.join(sorted(expected))}），请确认是否匹配"
            )
    return warnings


def resolve_custom_models_for_owner(
    repo,
    owner_id: str,
    model_ids: list[str] | tuple[str, ...] | None,
    *,
    download_priority: str | None = None,
    max_items: int = 12,
) -> list[dict[str, Any]]:
    """Resolve user-picked extra ModelLibrary entries for free-form Native Fizgig mounting."""

    if not model_ids:
        return []
    priority = (download_priority or "external_first").strip().lower()
    if priority not in {"external_first", "drive_first"}:
        priority = "external_first"

    cleaned_ids: list[str] = []
    seen_ids: set[str] = set()
    for raw in model_ids:
        ident = str(raw or "").strip()
        if not ident or ident in seen_ids:
            continue
        seen_ids.add(ident)
        cleaned_ids.append(ident)
    if len(cleaned_ids) > max_items:
        raise APIError("VALIDATION_ERROR", f"单次最多自由挂载 {max_items} 个额外模型库文件", 422)

    out: list[dict[str, Any]] = []
    for ident in cleaned_ids:
        row = repo.get("model_library", ident, owner_id) if repo is not None else None
        if not row or row.get("state") not in {"ready", "remote_only"}:
            raise APIError("MODEL_NOT_FOUND", f"模型库模型 {ident} 不存在或尚未就绪", 404)
        in_drive = bool(row.get("state") == "ready" and row.get("drive_file_id"))
        ext_url = str(row.get("download_url") or "").strip() or None
        if not in_drive and not ext_url:
            raise APIError("MODEL_UNAVAILABLE", f"模型「{row.get('display_name') or row.get('filename') or ident}」既无 Drive 缓存也无可用外链", 422)
        size = row.get("size") or row.get("expected_size")
        size_int = int(size) if isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0 else None
        approx_gb = round(float(size_int) / (1024 ** 3), 2) if size_int else 0.0
        sha = row.get("sha256") or row.get("expected_sha256")
        resolved_source = "drive_library" if (in_drive and (priority == "drive_first" or not ext_url)) else "external_url"
        out.append({
            "role": f"custom:{row['id']}",
            "category": str(row.get("model_type") or "diffusion_models"),
            "model_id": row["id"],
            "model_library_id": row["id"],
            "filename": str(row.get("filename") or f"{row['id']}.safetensors"),
            "label": str(row.get("display_name") or row.get("filename") or row["id"]),
            "architecture": row.get("architecture"),
            "sha256": str(sha).lower() if sha else None,
            "size": size_int,
            "approx_gb": approx_gb,
            "optional": False,
            "drive_file_id": row.get("drive_file_id") if in_drive else None,
            "drive_account_id": row.get("drive_account_id") if in_drive else None,
            "download_url": ext_url,
            "in_drive": in_drive,
            "drive_ready": in_drive,
            "source_mode": priority,
            "resolved_source": resolved_source,
            "ready": True,
        })
    return out


def bind_base_model_preset_to_library(
    repo,
    owner_id: str,
    arch: str,
    *,
    mode: str = "remote_only",
    include_optional: bool = False,
    roles: list[str] | None = None,
) -> dict[str, Any]:
    """Register an architecture's training base model preset into ModelLibrary.

    - ``remote_only``: binds external HuggingFace URLs as zero-quota virtual entries.
    - ``import_drive``: registers entries and enqueues background Drive caching for non-ready items.
    """

    from .model_library import ModelLibrary

    norm_arch = normalize_arch(arch)
    catalog = get_arch_catalog(norm_arch)
    if not catalog:
        raise APIError("UNSUPPORTED_ARCH", f"不支持的训练架构：{arch}", 422)
    norm_mode = str(mode or "remote_only").strip().lower()
    if norm_mode not in {"remote_only", "import_drive"}:
        raise APIError("VALIDATION_ERROR", "mode 仅支持 remote_only 或 import_drive", 422)

    lib = ModelLibrary(repo, owner_id)
    if norm_mode == "import_drive" and not lib.storage_account():
        raise APIError("DRIVE_ACCOUNT_REQUIRED", "缓存底模至 Google Drive 前请先绑定模型库存储账号", 422)

    role_filter = {str(r).strip() for r in roles if str(r).strip()} if roles else None
    results: list[dict[str, Any]] = []
    bound_count = 0
    queued_count = 0
    already_ready_count = 0

    for role, entry in catalog["components"].items():
        if role_filter is not None:
            if role not in role_filter:
                continue
        else:
            is_opt = bool(entry.get("optional", False))
            if is_opt and not include_optional and not entry.get("default_enabled_native"):
                continue

        download_url = str(entry.get("download_url") or "").strip()
        if not download_url:
            continue
        repo_id = str(entry.get("repo_id") or "").strip()
        repo_path = str(entry.get("repo_path") or "").strip()
        revision = str(entry.get("revision") or "main").strip()
        source = "huggingface" if repo_id and repo_path else "https"
        payload: dict[str, Any] = {
            "model_type": entry["category"],
            "filename": entry["filename"],
            "display_name": entry["label"],
            "architecture": norm_arch,
            "source": source,
            "source_url": f"https://huggingface.co/{repo_id}/blob/{revision}/{repo_path}" if source == "huggingface" else download_url,
            "download_url": download_url,
            "remote_only": norm_mode == "remote_only",
        }
        if source == "huggingface":
            payload["source_identity"] = {
                "repo_id": repo_id,
                "revision": revision,
                "filename": repo_path,
            }
        if entry.get("sha256"):
            payload["expected_sha256"] = str(entry["sha256"]).lower()
        if entry.get("size"):
            payload["expected_size"] = int(entry["size"])

        row = lib.add(payload)
        bound_count += 1
        queued_task_id = None
        if row.get("state") == "ready":
            already_ready_count += 1
        elif norm_mode == "import_drive":
            task = lib.enqueue(row["id"], action="prepare")
            queued_task_id = task.get("id") if isinstance(task, dict) else None
            queued_count += 1

        results.append({
            "role": role,
            "filename": entry["filename"],
            "model_id": row.get("id"),
            "state": row.get("state"),
            "task_id": queued_task_id,
        })

    return {
        "arch": norm_arch,
        "mode": norm_mode,
        "bound_count": bound_count,
        "queued_count": queued_count,
        "already_ready_count": already_ready_count,
        "items": results,
        "components": resolve_base_models_for_owner(repo, owner_id, norm_arch),
    }


def list_recipes_payload(
    repo,
    owner_id: str,
    *,
    gpu_spec: Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Build the GET /api/gpu/train/recipes response payload."""
    from app.config import settings

    from .train_fizgig_backend import FizgigBackend

    backend = FizgigBackend()
    _, canonical_spec = rates.normalize_rate_spec(gpu_spec or "L4")
    selected_accel = _spec_accelerator(canonical_spec or gpu_spec or "L4")
    catalog_out: dict[str, Any] = {}
    capabilities_matrix: dict[str, dict[str, Any]] = {}
    selected_capabilities: dict[str, Any] = {}
    gpu_list = ["T4", "L4", "A100", "G4", "H100"]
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
        selected_capabilities[arch] = backend.capabilities_for(arch, selected_accel)

    recipes_out = []
    for recipe in TRAIN_RECIPES:
        item = copy.deepcopy(recipe)
        if gpu_spec is not None:
            item["selected_gpu_capabilities"] = backend.capabilities_for(recipe["arch"], gpu_spec)
        recipes_out.append(item)

    return {
        "backend": backend.name,
        "backend_commit": backend.pinned_commit,
        "pinned_commit": backend.pinned_commit,
        "fizgig_native_enabled": bool(settings.lora_fizgig_native_enabled),
        "gpu_spec": canonical_spec or {"variant": "VARIANT_GPU", "accelerator": selected_accel, "shape": "SHAPE_STANDARD"},
        "recipes": recipes_out,
        "base_model_catalog": catalog_out,
        "catalog": catalog_out,
        "capabilities": capabilities_matrix,
        "selected_capabilities": selected_capabilities,
        "forbidden_distilled_models": dict(FORBIDDEN_DISTILLED_BASE_MODELS),
    }
