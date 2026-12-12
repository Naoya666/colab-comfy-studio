"""TrainerBackend abstraction & FizgigBackend (Headless CLI + Native WebUI prefs/TOML synthesis)."""

from __future__ import annotations

import copy
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from app.common import APIError
from app.config import settings

from . import rates
from .train_recipes import (
    FORBIDDEN_DISTILLED_BASE_MODELS,
    INCOMPATIBLE_TEXT_ENCODERS,
    TRAIN_BASE_MODEL_CATALOG,
    get_arch_catalog,
    normalize_arch,
    recommended_max_steps_per_epoch,
)
from .train_repository import GPU_VRAM_GB, TRAINING_ARCH_MIN_VRAM_GB

FIZGIG_REPO_URL = "https://github.com/shootthesound/Fizgig.git"
FIZGIG_WEB_PORT = 8081
FIZGIG_REMOTE_ROOT = "/content/ai-studio/fizgig"

# Explicit CLI --family mapping per Spec §5.1 & §5.3 (moss -> moss_image)
FAMILY_CLI_MAP: dict[str, str] = {
    "anima": "anima",
    "krea2": "krea2",
    "moss": "moss_image",
    "moss_image": "moss_image",
}

# Frozen PoC-5 + Phase 3 prefs.json key mapping for single-file base models
PREFS_MODEL_KEYS: dict[str, dict[str, str]] = {
    "anima": {
        "dit": "anima_dit",
        "vae": "anima_vae",
        "text_encoder": "anima_text_encoder",
        "turbo_dit": "anima_turbo_dit",
        "turbo_lora": "anima_turbo_lora",
        "speed_lora": "anima_turbo_lora",
        "preview_dit": "anima_turbo_dit",
    },
    "krea2": {
        "dit": "krea2_raw_dit",
        "vae": "krea2_vae",
        "text_encoder": "krea2_text_encoder",
        "speed_lora": "krea2_turbo_lora",
        "turbo_lora": "krea2_turbo_lora",
        "preview_dit": "krea2_turbo_dit",
        "turbo_dit": "krea2_turbo_dit",
    },
    "moss": {
        "dit": "moss_image_dit",
        "vae": "moss_image_vae",
        "text_encoder": "moss_image_text_encoder",
        "speed_lora": "moss_image_turbo_lora",
        "turbo_lora": "moss_image_turbo_lora",
        "preview_dit": "moss_image_sft_dit",
        "sft_dit": "moss_image_sft_dit",
        "look_lora": "moss_image_sft_look_lora",
    },
}

DEFAULT_MOSS_LOWNOISE_SCHEDULE = "11:7:40:8:3"
_MOSS_LOWNOISE_RE = re.compile(r"^\d{1,2}(?::\d{1,3}){0,4}$")

VALID_NETWORK_TYPES = frozenset({"lora", "lokr"})
VALID_OPTIMIZERS = frozenset({"adamw8bit", "adamw", "prodigy", "adafactor"})
VALID_LR_SCHEDULERS = frozenset({"cosine", "constant", "constant_with_warmup", "linear", "polynomial"})
VALID_PRECISIONS = frozenset({"auto", "bf16", "fp16", "int8", "nf4"})
VALID_RESOLUTIONS = frozenset({512, 768, 1024})

_SAFE_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def _accel_from_spec(gpu_spec: Mapping[str, Any] | str | None) -> str:
    _, canonical = rates.normalize_rate_spec(gpu_spec)
    if canonical and canonical.get("accelerator"):
        return str(canonical["accelerator"]).upper()
    if isinstance(gpu_spec, str) and gpu_spec.strip():
        return gpu_spec.strip().upper()
    return "L4"


def _sanitize_run_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "").strip()).strip("._-")
    if not cleaned:
        cleaned = "lora_run"
    return cleaned[:80]


class TrainerBackend(ABC):
    """Unified trainer backend contract (primary implementation: FizgigBackend)."""

    name: str = "abstract"

    @property
    @abstractmethod
    def pinned_commit(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def cli_family(self, arch: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def capabilities_for(self, arch: str, gpu_spec: Mapping[str, Any] | str | None) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def resolve_runtime_params(
        self,
        arch: str,
        config: Mapping[str, Any],
        actual_spec: Mapping[str, Any] | str | None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def validate_config(
        self,
        arch: str,
        config: Mapping[str, Any],
        gpu_spec: Mapping[str, Any] | str | None,
        *,
        base_models: Mapping[str, Any] | None = None,
        allow_p3_arch: bool = False,
    ) -> dict[str, Any]:
        raise NotImplementedError


class FizgigBackend(TrainerBackend):
    """Controlled Fizgig backend (Apache-2.0, pinned 40-char SHA, Headless CLI + Native WebUI)."""

    name = "fizgig"
    repo_url = FIZGIG_REPO_URL

    def __init__(self, *, commit: str | None = None):
        raw = (commit or settings.lora_fizgig_commit or "").strip()
        if not _SHA40_RE.fullmatch(raw):
            raise APIError("CONFIG_ERROR", "LORA_FIZGIG_COMMIT 必须为 40 位十六进制 Git Commit SHA", 500)
        self._commit = raw.lower()

    @property
    def pinned_commit(self) -> str:
        return self._commit

    def cli_family(self, arch: str) -> str:
        norm = normalize_arch(arch)
        if norm not in FAMILY_CLI_MAP:
            raise APIError("UNSUPPORTED_ARCH", f"不支持的训练架构：{arch}", 422)
        return FAMILY_CLI_MAP[norm]

    def capabilities_for(self, arch: str, gpu_spec: Mapping[str, Any] | str | None) -> dict[str, Any]:
        """Return server-authoritative ``arch × gpu`` capability matrix (incorporating PoC-7)."""
        norm_arch = normalize_arch(arch)
        catalog = get_arch_catalog(norm_arch)
        if not catalog:
            return {
                "arch": norm_arch,
                "supported": False,
                "reason": f"未知训练架构 {arch}",
            }

        accel = _accel_from_spec(gpu_spec)
        vram_gb = GPU_VRAM_GB.get(accel, 16)
        min_vram = int(TRAINING_ARCH_MIN_VRAM_GB.get(norm_arch, 15))
        supported_vram = vram_gb >= min_vram
        is_t4 = accel == "T4"
        is_24g_class = vram_gb <= 24

        disabled_reasons: dict[str, str] = {}
        warnings: list[str] = []

        if norm_arch == "anima":
            if is_t4:
                # PoC-7 frozen ruling: T4 has no hardware bf16; auto must resolve to int8!
                allowed_precisions = ["auto", "int8", "nf4", "fp16"]
                resolved_auto_precision = "int8"
                default_resolution = 768
                resolved_auto_block_swap = 0
                disabled_reasons["bf16"] = "T4（Turing sm_75）无原生硬件 BF16，软件模拟极慢（27.5 s/step），已禁用；自动模式固定使用硬件 INT8"
                warnings.append("T4 自动精度将强制使用 INT8（实测快 1.53× 且省 1.9 GiB 显存），默认推荐 768×768 分辨率")
                auto_precision_note = "T4 自动精度固定使用 INT8（避开无硬件 BF16 慢路径），推荐 768px"
            else:
                allowed_precisions = ["auto", "bf16", "int8", "nf4", "fp16"]
                resolved_auto_precision = "bf16"
                default_resolution = 1024
                resolved_auto_block_swap = 0
                auto_precision_note = f"{accel} 自动精度使用原生 BF16（无 block-swap 开销）"
            force_precache = False
            default_precache = True
            supports_dop = True
            supports_speed_lora_preview = False
            default_use_speed_lora_preview = False
            default_moss_lownoise_schedule = ""
            block_swap_max = 28
            allowed_network_types = ["lora", "lokr"]
        elif norm_arch == "krea2":
            # Krea-2 12B requires >= L4 (24 GiB); on 24 GiB cards forbid raw bf16 OOM (Fizgig measured 28.9 GB)
            if is_24g_class:
                allowed_precisions = ["auto", "int8", "nf4"]
                resolved_auto_precision = "int8"
                resolved_auto_block_swap = 8
                disabled_reasons["bf16"] = f"{accel}（{vram_gb} GiB）全载 Krea-2 12B 原生 BF16 峰值 ~28.9 GiB 容易 OOM，已限制使用 auto（INT8 + 8 块 block-swap）或 NF4"
                warnings.append(f"{accel} 将强制分步预缓存 Qwen3-VL 4B TE，并使用 INT8 + 8 块 block-swap（实测峰值 ~14.9 GiB）与 Turbo Speed LoRA 加速 8–10 步预览采样")
                auto_precision_note = f"{accel} 自动精度解析为 INT8 + 8 块 block-swap（实测峰值 ~14.9 GiB、~7.5 s/step），预览自动启用 Turbo Speed LoRA"
            else:
                allowed_precisions = ["auto", "bf16", "int8", "nf4"]
                resolved_auto_precision = "bf16"
                resolved_auto_block_swap = 0
                auto_precision_note = f"{accel} 自动精度使用原生 BF16（0 block-swap），预览可选 Turbo Speed LoRA"
            default_resolution = 1024
            force_precache = True
            default_precache = True
            supports_dop = True
            supports_speed_lora_preview = True
            default_use_speed_lora_preview = True
            default_moss_lownoise_schedule = ""
            block_swap_max = 28
            allowed_network_types = ["lora", "lokr"]
        else:  # moss
            if is_24g_class:
                allowed_precisions = ["auto", "int8", "nf4", "bf16"]
                resolved_auto_precision = "int8"
                resolved_auto_block_swap = 8
                warnings.append("MOSS-Image 将强制分步预缓存 9B Qwen3.5 TE（预缓存后自动卸载），并启用推荐 Clean-end share 时间步调度（11:7:40:8:3）")
                auto_precision_note = f"{accel} 自动精度解析为 INT8 + 8 块 block-swap，并启用 MOSS 推荐时间步调度"
            else:
                allowed_precisions = ["auto", "bf16", "int8", "nf4"]
                resolved_auto_precision = "bf16"
                resolved_auto_block_swap = 0
                auto_precision_note = f"{accel} 自动精度使用原生 BF16，并启用 MOSS 推荐时间步调度"
            default_resolution = 1024
            force_precache = True
            default_precache = True
            supports_dop = True
            supports_speed_lora_preview = True
            default_use_speed_lora_preview = False
            default_moss_lownoise_schedule = DEFAULT_MOSS_LOWNOISE_SCHEDULE
            block_swap_max = 42
            allowed_network_types = ["lora", "lokr"]

        supported = bool(supported_vram and catalog.get("available_headless"))
        reason = None
        if not supported_vram:
            reason = f"{catalog['label']} 最低需要 {min_vram} GiB 显存（当前 {accel} 仅 {vram_gb} GiB）"
        elif not catalog.get("available_headless"):
            reason = f"{catalog['label']} 轻炼丹配方尚未开放（当前可在原生 Fizgig 工作台挂载尝鲜）"

        all_precisions = ["auto", "bf16", "int8", "nf4", "fp16"]
        precision_modes = [
            {
                "value": p,
                "enabled": p in allowed_precisions,
                "reason": disabled_reasons.get(p) if p not in allowed_precisions else None,
            }
            for p in all_precisions
            if p in allowed_precisions or p in disabled_reasons
        ]
        network_types_opts = [{"value": nt, "enabled": True, "reason": None} for nt in allowed_network_types]
        optimizer_opts = [{"value": opt, "enabled": True, "reason": None} for opt in sorted(VALID_OPTIMIZERS)]
        scheduler_opts = [{"value": sch, "enabled": True, "reason": None} for sch in sorted(VALID_LR_SCHEDULERS)]
        resolution_opts = [{"value": res, "enabled": True, "reason": None} for res in sorted(VALID_RESOLUTIONS)]

        return {
            "arch": norm_arch,
            "cli_family": self.cli_family(norm_arch),
            "accelerator": accel,
            "gpu_accelerator": accel,
            "gpu_vram_gb": vram_gb,
            "min_vram_gb": min_vram,
            "supported": supported,
            "gpu_supported": supported,
            "gpu_unsupported_reason": reason,
            "supported_vram": supported_vram,
            "available_headless": bool(catalog.get("available_headless")),
            "available_native": bool(catalog.get("available_native")),
            "reason": reason,
            "allowed_precisions": allowed_precisions,
            "precision_modes": precision_modes,
            "default_precision": "auto",
            "resolved_auto_precision": resolved_auto_precision,
            "effective_auto_precision": resolved_auto_precision,
            "effective_auto_precision_note": auto_precision_note,
            "allowed_network_types": allowed_network_types,
            "network_types": network_types_opts,
            "allowed_optimizers": sorted(VALID_OPTIMIZERS),
            "optimizers": optimizer_opts,
            "allowed_lr_schedulers": sorted(VALID_LR_SCHEDULERS),
            "lr_schedulers": scheduler_opts,
            "allowed_resolutions": sorted(VALID_RESOLUTIONS),
            "resolutions": resolution_opts,
            "default_resolution": default_resolution,
            "recommended_resolution": default_resolution,
            "force_precache": force_precache,
            "default_precache": default_precache,
            "supports_dop": supports_dop,
            "dop_supported": supports_dop,
            "supports_speed_lora_preview": supports_speed_lora_preview,
            "default_use_speed_lora_preview": default_use_speed_lora_preview,
            "default_moss_lownoise_schedule": default_moss_lownoise_schedule,
            "default_block_swap": "auto",
            "resolved_auto_block_swap": resolved_auto_block_swap,
            "block_swap_min": 0,
            "block_swap_max": block_swap_max,
            "recommended_max_steps_per_epoch": {
                "768": recommended_max_steps_per_epoch(norm_arch, accel, 768),
                "1024": recommended_max_steps_per_epoch(norm_arch, accel, 1024),
            },
            "disabled_reasons": disabled_reasons,
            "warnings": warnings,
        }

    def resolve_runtime_params(
        self,
        arch: str,
        config: Mapping[str, Any],
        actual_spec: Mapping[str, Any] | str | None,
    ) -> dict[str, Any]:
        """Dynamically recompute adaptive training parameters for the actual allocated GPU spec.

        When a training job upgrades from T4 -> L4/A100 via global ``allocation_retry``:
        - ``precision_mode="auto"`` switches from T4 ``int8`` to L4/A100 native ``bf16``
        - ``block_swap="auto"`` recomputes from the actual GPU capability matrix
        - Frozen dataset/hyperparameters remain untouched.
        """
        norm_arch = normalize_arch(arch)
        caps = self.capabilities_for(norm_arch, actual_spec)
        accel = caps["accelerator"]

        req_precision = str(config.get("precision_mode") or "auto").strip().lower()
        if req_precision == "auto":
            effective_precision = caps["resolved_auto_precision"]
        elif req_precision in caps["allowed_precisions"]:
            effective_precision = req_precision
        else:
            # Safe fallback if e.g. bf16 was somehow present on T4
            effective_precision = caps["resolved_auto_precision"]

        raw_bswap = config.get("block_swap", "auto")
        if raw_bswap in {None, "", "auto"}:
            effective_block_swap = int(caps["resolved_auto_block_swap"])
        else:
            try:
                effective_block_swap = max(0, int(raw_bswap))
            except (TypeError, ValueError):
                effective_block_swap = int(caps["resolved_auto_block_swap"])

        # Fizgig train.py forbids combining --blocks_to_swap with NF4 quantization
        if effective_precision == "nf4":
            effective_block_swap = 0
        else:
            effective_block_swap = min(int(caps.get("block_swap_max", 64)), effective_block_swap)

        # Dynamic caption augmentation disables static TE caching (Spec §5.3)
        dynamic_caption_aug = bool(
            config.get("caption_dropout_rate")
            or config.get("shuffle_caption")
            or config.get("dynamic_caption_aug")
        )
        cache_latents = True if caps["force_precache"] else bool(config.get("cache_latents", True))
        if caps["force_precache"]:
            cache_text = True
        elif dynamic_caption_aug:
            cache_text = False
        else:
            cache_text = bool(config.get("cache_text", True))

        # Mixed precision & quantization flags mapped cleanly for Fizgig CLI
        mixed_precision = "bf16" if effective_precision == "bf16" else "fp16"
        quantization = effective_precision if effective_precision in {"int8", "nf4"} else None
        cli_precision = effective_precision if effective_precision in {"bf16", "int8", "nf4", "hqq"} else "int8"

        use_speed_lora_preview = (
            bool(config.get("use_speed_lora_preview", caps.get("default_use_speed_lora_preview", False)))
            if caps.get("supports_speed_lora_preview")
            else False
        )
        family_options: dict[str, str] = {}
        moss_lownoise_schedule = ""
        if norm_arch == "moss":
            raw_sched = config.get("moss_lownoise_schedule")
            if raw_sched is None:
                moss_lownoise_schedule = str(caps.get("default_moss_lownoise_schedule") or DEFAULT_MOSS_LOWNOISE_SCHEDULE)
            else:
                moss_lownoise_schedule = str(raw_sched).strip()
            if moss_lownoise_schedule:
                family_options["lownoise_pct"] = moss_lownoise_schedule

        return {
            "arch": norm_arch,
            "cli_family": self.cli_family(norm_arch),
            "accelerator": accel,
            "effective_precision": effective_precision,
            "cli_precision": cli_precision,
            "mixed_precision": mixed_precision,
            "quantization": quantization,
            "effective_block_swap": effective_block_swap,
            "cache_latents": cache_latents,
            "cache_text": cache_text,
            "dynamic_caption_aug": dynamic_caption_aug,
            "use_speed_lora_preview": use_speed_lora_preview,
            "moss_lownoise_schedule": moss_lownoise_schedule,
            "family_options": family_options,
            "recalculated_from_spec": accel,
        }

    def validate_config(
        self,
        arch: str,
        config: Mapping[str, Any],
        gpu_spec: Mapping[str, Any] | str | None,
        *,
        base_models: Mapping[str, Any] | None = None,
        allow_p3_arch: bool = False,
    ) -> dict[str, Any]:
        """Authoritative server-side secondary validation against capability matrix & safety bounds."""
        norm_arch = normalize_arch(arch)
        if norm_arch not in TRAIN_BASE_MODEL_CATALOG:
            raise APIError("UNSUPPORTED_ARCH", f"不支持的训练架构：{arch}", 422)
        caps = self.capabilities_for(norm_arch, gpu_spec)
        if not caps.get("supported_vram"):
            raise APIError("GPU_VRAM_INSUFFICIENT", caps.get("reason") or "所选 GPU 显存低于架构最低门槛", 422)
        if not allow_p3_arch and not caps.get("available_headless"):
            raise APIError("ARCH_NOT_YET_ENABLED", caps.get("reason") or "该架构轻炼丹尚未开放", 422)

        # Reject distilled inference-only base models & incompatible text encoder builds (Spec §5.3)
        if isinstance(base_models, Mapping):
            dit_entry = base_models.get("dit")
            dit_filename = str((dit_entry or {}).get("filename") or "").strip().lower() if isinstance(dit_entry, Mapping) else ""
            if dit_filename in FORBIDDEN_DISTILLED_BASE_MODELS and not config.get("training_adapter"):
                raise APIError("DISTILLED_BASE_FORBIDDEN", FORBIDDEN_DISTILLED_BASE_MODELS[dit_filename], 422)
            te_entry = base_models.get("text_encoder")
            te_filename = str((te_entry or {}).get("filename") or "").strip().lower() if isinstance(te_entry, Mapping) else ""
            if (norm_arch, te_filename) in INCOMPATIBLE_TEXT_ENCODERS:
                raise APIError("INCOMPATIBLE_TEXT_ENCODER", INCOMPATIBLE_TEXT_ENCODERS[(norm_arch, te_filename)], 422)

        cfg = copy.deepcopy(dict(config))
        network_type = str(cfg.get("network_type") or "lora").strip().lower()
        if network_type not in VALID_NETWORK_TYPES or network_type not in caps["allowed_network_types"]:
            raise APIError("VALIDATION_ERROR", f"不支持的网络类型：{network_type}", 422)

        def _int_range(key: str, default: int, lo: int, hi: int) -> int:
            raw = cfg.get(key, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or int(raw) != raw:
                raise APIError("VALIDATION_ERROR", f"参数 {key} 必须为整数", 422)
            val = int(raw)
            if val < lo or val > hi:
                raise APIError("VALIDATION_ERROR", f"参数 {key} 超出允许范围 [{lo}, {hi}]", 422)
            return val

        def _float_range(key: str, default: float, lo: float, hi: float) -> float:
            raw = cfg.get(key, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise APIError("VALIDATION_ERROR", f"参数 {key} 必须为数值", 422)
            val = float(raw)
            if val < lo or val > hi:
                raise APIError("VALIDATION_ERROR", f"参数 {key} 超出允许范围 [{lo}, {hi}]", 422)
            return val

        network_dim = _int_range("network_dim", 16, 4, 128)
        network_alpha = _int_range("network_alpha", 16, 1, 128)
        max_train_epochs = _int_range("max_train_epochs", 16, 1, 200)
        num_repeats = _int_range("num_repeats", 2, 1, 50)
        batch_size = _int_range("batch_size", 1, 1, 8)
        save_every = _int_range("save_every_n_epochs", 4, 1, max_train_epochs)
        sample_every = _int_range("sample_every_n_epochs", 4, 0, max_train_epochs)
        keep_tokens = _int_range("keep_tokens", 1, 0, 20)
        resolution = _int_range("resolution", caps["default_resolution"], 512, 1024)
        if resolution not in VALID_RESOLUTIONS:
            raise APIError("VALIDATION_ERROR", f"resolution 仅支持 {sorted(VALID_RESOLUTIONS)}", 422)

        learning_rate = _float_range("learning_rate", 5e-5, 1e-6, 5e-3)
        optimizer = str(cfg.get("optimizer") or "adamw8bit").strip().lower()
        if optimizer not in VALID_OPTIMIZERS:
            raise APIError("VALIDATION_ERROR", f"不支持的优化器：{optimizer}", 422)
        lr_scheduler = str(cfg.get("lr_scheduler") or "cosine").strip().lower()
        if lr_scheduler not in VALID_LR_SCHEDULERS:
            raise APIError("VALIDATION_ERROR", f"不支持的学习率调度器：{lr_scheduler}", 422)

        precision_mode = str(cfg.get("precision_mode") or "auto").strip().lower()
        if precision_mode not in VALID_PRECISIONS:
            raise APIError("VALIDATION_ERROR", f"不支持的精度模式：{precision_mode}", 422)
        if precision_mode not in caps["allowed_precisions"]:
            reason = caps["disabled_reasons"].get(precision_mode) or f"当前 GPU ({caps['accelerator']}) 不支持精度 {precision_mode}"
            raise APIError("CAPABILITY_CONFLICT", reason, 422)

        block_swap = cfg.get("block_swap", "auto")
        if block_swap not in {None, "", "auto"}:
            if isinstance(block_swap, bool) or not isinstance(block_swap, int) or not (0 <= block_swap <= 64):
                raise APIError("VALIDATION_ERROR", "block_swap 必须为 'auto' 或 0..64 之间的整数", 422)
        else:
            block_swap = "auto"

        raw_prompts = cfg.get("sample_prompts") or []
        if not isinstance(raw_prompts, list) or len(raw_prompts) > 4:
            raise APIError("VALIDATION_ERROR", "验证采样提示词最多允许 4 条", 422)
        sample_prompts: list[str] = []
        for idx, p in enumerate(raw_prompts):
            if not isinstance(p, str):
                raise APIError("VALIDATION_ERROR", f"第 {idx + 1} 条采样提示词必须为字符串", 422)
            cleaned = p.replace("\r", " ").replace("\n", " ").strip()
            if cleaned:
                if len(cleaned) > 1000:
                    raise APIError("VALIDATION_ERROR", f"第 {idx + 1} 条采样提示词超过 1000 字符上限", 422)
                sample_prompts.append(cleaned)

        sample_seed = _int_range("sample_seed", 42, 0, 2**31 - 1)
        max_runtime_minutes = _int_range(
            "max_runtime_minutes",
            int(settings.lora_train_max_runtime_minutes),
            30,
            720,
        )

        raw_budget = cfg.get("max_cu_budget")
        max_cu_budget: float | None = None
        if raw_budget is not None and raw_budget != "":
            if isinstance(raw_budget, bool) or not isinstance(raw_budget, (int, float)) or float(raw_budget) <= 0:
                raise APIError("VALIDATION_ERROR", "max_cu_budget 必须为正数", 422)
            max_cu_budget = round(float(raw_budget), 3)

        raw_ret = cfg.get("post_completion_retention") or {}
        if not isinstance(raw_ret, Mapping):
            raise APIError("VALIDATION_ERROR", "post_completion_retention 格式无效", 422)
        ret_mode = str(raw_ret.get("mode") or "save").strip().lower()
        if ret_mode not in {"save", "retain"}:
            raise APIError("VALIDATION_ERROR", "post_completion_retention.mode 仅支持 save 或 retain", 422)
        ret_idle = int(raw_ret.get("idle_minutes") or 0)
        if ret_mode == "save":
            ret_idle = 0
        else:
            max_post_idle = int(settings.lora_train_max_post_idle_minutes)
            if ret_idle < 1 or ret_idle > max_post_idle:
                raise APIError(
                    "VALIDATION_ERROR",
                    f"完成后保留时长必须在 1..{max_post_idle} 分钟之间",
                    422,
                )

        use_speed_lora_preview = (
            bool(cfg.get("use_speed_lora_preview", caps.get("default_use_speed_lora_preview", False)))
            if caps.get("supports_speed_lora_preview")
            else False
        )
        moss_lownoise_schedule = ""
        if norm_arch == "moss":
            raw_sched = cfg.get("moss_lownoise_schedule")
            if raw_sched is None:
                moss_lownoise_schedule = DEFAULT_MOSS_LOWNOISE_SCHEDULE
            else:
                moss_lownoise_schedule = str(raw_sched).strip()
            if moss_lownoise_schedule and not _MOSS_LOWNOISE_RE.fullmatch(moss_lownoise_schedule):
                raise APIError(
                    "VALIDATION_ERROR",
                    "moss_lownoise_schedule 格式无效（示例：11:7:40:8:3 或 40，留空则使用模型默认时间步分布）",
                    422,
                )

        normalized = {
            "network_type": network_type,
            "network_dim": network_dim,
            "network_alpha": network_alpha,
            "learning_rate": learning_rate,
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler,
            "max_train_epochs": max_train_epochs,
            "num_repeats": num_repeats,
            "batch_size": batch_size,
            "save_every_n_epochs": save_every,
            "sample_every_n_epochs": sample_every,
            "sample_prompts": sample_prompts,
            "sample_seed": sample_seed,
            "resolution": resolution,
            "precision_mode": precision_mode,
            "enable_dop": bool(cfg.get("enable_dop", False)) if caps["supports_dop"] else False,
            "block_swap": block_swap,
            "save_state": bool(cfg.get("save_state", True)),
            "keep_tokens": keep_tokens,
            "cache_latents": True if caps["force_precache"] else bool(cfg.get("cache_latents", True)),
            "cache_text": True if caps["force_precache"] else bool(cfg.get("cache_text", True)),
            "dynamic_caption_aug": bool(cfg.get("dynamic_caption_aug", False)),
            "use_speed_lora_preview": use_speed_lora_preview,
            "moss_lownoise_schedule": moss_lownoise_schedule,
            "post_completion_retention": {"mode": ret_mode, "idle_minutes": ret_idle},
            "max_cu_budget": max_cu_budget,
            "max_runtime_minutes": max_runtime_minutes,
        }
        return normalized

    @staticmethod
    def render_dataset_toml(
        *,
        image_directory: str,
        cache_directory: str,
        resolution: int = 1024,
        batch_size: int = 1,
        num_repeats: int = 1,
        enable_bucket: bool = True,
        bucket_no_upscale: bool = True,
        keep_tokens: int = 0,
        dataset_label: str = "dataset",
    ) -> str:
        """Render a Fizgig ConfigSanitizer-validated ``dataset.toml``."""
        esc_img = str(image_directory).replace("\\", "/").replace('"', '\\"')
        esc_cache = str(cache_directory).replace("\\", "/").replace('"', '\\"')
        res = int(resolution)
        lines = [
            f"# Generated by Colab GPU Studio FizgigBackend ({dataset_label})",
            "",
            "[general]",
            f"resolution = [{res}, {res}]",
            'caption_extension = ".txt"',
            f"batch_size = {max(1, int(batch_size))}",
            f"num_repeats = {max(1, int(num_repeats))}",
            f"enable_bucket = {'true' if enable_bucket else 'false'}",
            f"bucket_no_upscale = {'true' if bucket_no_upscale else 'false'}",
            "",
            "[[datasets]]",
            f'image_directory = "{esc_img}"',
            f'cache_directory = "{esc_cache}"',
        ]
        if int(keep_tokens or 0) > 0:
            lines.append(f"# keep_tokens = {int(keep_tokens)}")
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def render_prefs_json(
        *,
        web_session_key: str,
        model_paths_by_arch: Mapping[str, Mapping[str, str]],
        lora_output_dir: str = f"{FIZGIG_REMOTE_ROOT}/output_loras",
        cache_dir: str = f"{FIZGIG_REMOTE_ROOT}/cache",
        dataset_dir: str | None = None,
        web_port: int = FIZGIG_WEB_PORT,
    ) -> dict[str, Any]:
        """Synthesize Fizgig ``user_data/prefs.json`` matching PoC-4 & PoC-5 frozen keys."""
        prefs: dict[str, Any] = {
            "lora_output_dir": str(lora_output_dir),
            "cache_dir": str(cache_dir),
            "web_port": str(int(web_port)),
            "web_session_key": str(web_session_key),
            "update_check": "0",
        }
        if dataset_dir:
            prefs["last_dataset_dir"] = str(dataset_dir)
        for raw_arch, role_paths in (model_paths_by_arch or {}).items():
            norm_arch = normalize_arch(raw_arch)
            key_map = PREFS_MODEL_KEYS.get(norm_arch, {})
            if not isinstance(role_paths, Mapping):
                continue
            for role, local_path in role_paths.items():
                pref_key = key_map.get(str(role))
                if pref_key and local_path:
                    prefs[pref_key] = str(local_path)
        return prefs

    def render_cache_commands(
        self,
        *,
        venv_python: str,
        repo_dir: str,
        arch: str,
        dataset_toml_path: str,
        model_paths: Mapping[str, str],
        runtime_params: Mapping[str, Any],
    ) -> list[tuple[str, list[str]]]:
        """Render two-step ``shell=False`` argv arrays for ``cache_latents`` & ``cache_text``.

        Per PoC-1: Caller MUST execute with non-repo ``cwd`` to avoid ``fizgig.py`` shadowing
        the ``fizgig`` package.
        """
        cli_fam = self.cli_family(arch)
        cache_script = str(Path(repo_dir) / "src" / "fizgig" / "families" / "cache.py")
        commands: list[tuple[str, list[str]]] = []

        if runtime_params.get("cache_latents", True):
            vae_path = model_paths.get("vae")
            if not vae_path:
                raise APIError("BASE_MODEL_MISSING", "缺少 VAE 单文件路径，无法执行 cache_latents", 422)
            latents_cmd = [
                str(venv_python),
                cache_script,
                "--family",
                cli_fam,
                "--stage",
                "latents",
                "--dataset_config",
                str(dataset_toml_path),
                "--model",
                str(vae_path),
                "--skip_existing",
            ]
            commands.append(("cache_latents", latents_cmd))

        if runtime_params.get("cache_text", True):
            te_path = model_paths.get("text_encoder")
            if not te_path:
                raise APIError("BASE_MODEL_MISSING", "缺少 Text Encoder 单文件路径，无法执行 cache_text", 422)
            text_cmd = [
                str(venv_python),
                cache_script,
                "--family",
                cli_fam,
                "--stage",
                "text",
                "--dataset_config",
                str(dataset_toml_path),
                "--model",
                str(te_path),
                "--skip_existing",
            ]
            commands.append(("cache_text", text_cmd))

        return commands

    def render_train_command(
        self,
        *,
        venv_python: str,
        repo_dir: str,
        arch: str,
        run_name: str,
        dataset_toml_path: str,
        output_dir: str,
        model_paths: Mapping[str, str],
        config: Mapping[str, Any],
        actual_spec: Mapping[str, Any] | str | None,
        sample_prompts_file: str | None = None,
        resume_state_dir: str | None = None,
        trigger_word: str | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        """Render ``shell=False`` argv array for ``src/fizgig/families/train.py``."""
        runtime_params = self.resolve_runtime_params(arch, config, actual_spec)
        cli_fam = runtime_params["cli_family"]
        train_script = str(Path(repo_dir) / "src" / "fizgig" / "families" / "train.py")

        dit_path = model_paths.get("dit")
        vae_path = model_paths.get("vae")
        te_path = model_paths.get("text_encoder")
        if not dit_path or not vae_path or not te_path:
            raise APIError("BASE_MODEL_MISSING", "缺少必需的单文件底模路径（dit/vae/text_encoder）", 422)

        safe_name = _sanitize_run_name(run_name)
        cli_precision = str(runtime_params.get("cli_precision") or runtime_params.get("effective_precision") or "bf16")
        if cli_precision not in {"auto", "bf16", "int8", "nf4", "hqq"}:
            cli_precision = "int8"
        network_type = str(config.get("network_type") or "lora").strip().lower()
        if network_type not in {"lora", "lokr"}:
            network_type = "lora"
        sample_seed = int(config.get("sample_seed") or 42)
        resolution = int(config.get("resolution") or 768)

        argv: list[str] = [
            str(venv_python),
            train_script,
            "--family",
            cli_fam,
            "--dataset_config",
            str(dataset_toml_path),
            "--dit",
            str(dit_path),
            "--vae",
            str(vae_path),
            "--text_encoder",
            str(te_path),
            "--output_dir",
            str(output_dir),
            "--output_name",
            safe_name,
            "--network_type",
            network_type,
            "--network_dim",
            str(int(config.get("network_dim") or 16)),
            "--network_alpha",
            str(int(config.get("network_alpha") or 16)),
            "--learning_rate",
            f"{float(config.get('learning_rate') or 5e-5):.8g}",
            "--optimizer_type",
            str(config.get("optimizer") or "adamw8bit"),
            "--lr_scheduler",
            str(config.get("lr_scheduler") or "cosine"),
            "--max_train_epochs",
            str(int(config.get("max_train_epochs") or 16)),
            "--save_every_n_epochs",
            str(int(config.get("save_every_n_epochs") or 4)),
            "--precision",
            cli_precision,
            "--seed",
            str(sample_seed),
        ]

        clean_trigger = str(trigger_word or config.get("trigger_word") or "").strip()
        if clean_trigger:
            argv.extend(["--trigger_word", clean_trigger])

        if int(runtime_params.get("effective_block_swap") or 0) > 0 and cli_precision != "nf4":
            argv.extend(["--blocks_to_swap", str(int(runtime_params["effective_block_swap"]))])

        if config.get("enable_dop"):
            argv.append("--dop")

        if config.get("save_state", True):
            argv.extend(["--save_state", "--save_state_on_train_end"])

        if config.get("training_maps", True):
            argv.append("--training_maps")

        for opt_k, opt_v in (runtime_params.get("family_options") or {}).items():
            if opt_k and opt_v:
                argv.extend(["--family_option", f"{opt_k}={opt_v}"])

        sample_every = int(config.get("sample_every_n_epochs") or 0)
        if sample_every > 0 and sample_prompts_file:
            argv.extend([
                "--sample_every_n_epochs",
                str(sample_every),
                "--sample_prompts",
                str(sample_prompts_file),
                "--sample_seed",
                str(sample_seed),
                "--sample_width",
                str(resolution),
                "--sample_height",
                str(resolution),
            ])
            speed_lora_path = model_paths.get("speed_lora")
            if runtime_params.get("use_speed_lora_preview") and speed_lora_path:
                argv.extend(["--speed_lora", str(speed_lora_path)])

        if resume_state_dir:
            argv.extend(["--resume", str(resume_state_dir)])

        return argv, runtime_params

    @staticmethod
    def render_webui_command(
        *,
        venv_python: str,
        repo_dir: str,
        port: int = FIZGIG_WEB_PORT,
    ) -> list[str]:
        """Render ``shell=False`` argv array for Native Fizgig WebUI bound strictly to loopback."""
        return [
            str(venv_python),
            str(Path(repo_dir) / "fizgig.py"),
            "--web",
            "--host",
            "127.0.0.1",
            "--port",
            str(int(port)),
        ]
