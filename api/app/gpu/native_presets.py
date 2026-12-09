"""Built-in Native ComfyUI preset workflows (Core 8 + Advanced 7) and verified HF model sources.

Every preset uses 100% ComfyUI v0.46+ core nodes (zero custom nodes required) and public
HuggingFace weights without token requirements.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

from . import model_dependencies as deps


def _hf_url(repo_id: str, repo_path: str, revision: str = "main") -> str:
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{repo_path.lstrip('/')}"


def _model_entry(
    category: str,
    name: str,
    repo_id: str,
    repo_path: str,
    *,
    revision: str = "main",
    sha256: str | None = None,
    size: int | None = None,
    approx_gb: float | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    gb = approx_gb if approx_gb is not None else (round(size / (1024**3), 2) if size else 0.0)
    entry: dict[str, Any] = {
        "category": category,
        "name": name,
        "repo_id": repo_id,
        "repo_path": repo_path,
        "revision": revision,
        "url": _hf_url(repo_id, repo_path, revision),
        "approx_gb": gb,
    }
    if label:
        entry["label"] = label
    if sha256:
        entry["sha256"] = sha256.lower()
    if size:
        entry["size"] = int(size)
    return entry


# Verified public HuggingFace model catalog used by built-in Native ComfyUI presets.
KNOWN_MODEL_LIST: list[dict[str, Any]] = [
    # --- Anima ---
    _model_entry(
        "diffusion_models",
        "anima-base-v1.0.safetensors",
        "circlestone-labs/Anima",
        "split_files/diffusion_models/anima-base-v1.0.safetensors",
        approx_gb=4.1,
        label="Anima Base v1.0",
    ),
    _model_entry(
        "text_encoders",
        "qwen_3_06b_base.safetensors",
        "circlestone-labs/Anima",
        "split_files/text_encoders/qwen_3_06b_base.safetensors",
        approx_gb=1.2,
        label="Qwen3 0.6B Text Encoder",
    ),
    # --- Illustrious / SDXL ---
    _model_entry(
        "checkpoints",
        "wai_illustrious_sdxl_v17.safetensors",
        "LyliaEngine/waiIllustriousSDXL_v170",
        "waiIllustriousSDXL_v170.safetensors",
        approx_gb=6.46,
        label="WAI Illustrious SDXL v17",
    ),
    # --- Krea-2 ---
    _model_entry(
        "diffusion_models",
        "krea2_turbo_fp8.safetensors",
        "Comfy-Org/Krea-2",
        "diffusion_models/krea2_turbo_fp8.safetensors",
        revision="588feaf955b08b9ac4723eeb751752ab045dba71",
        sha256="2d3523507c59df965e5d4ec9a1b9b4591297a50c058915c36fb29d124d30f64e",
        size=12900096996,
        label="Krea-2 Turbo FP8",
    ),
    _model_entry(
        "text_encoders",
        "qwen3vl_4b_fp8_scaled.safetensors",
        "Comfy-Org/Krea-2",
        "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
        revision="588feaf955b08b9ac4723eeb751752ab045dba71",
        sha256="54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094",
        size=5242467968,
        label="Qwen3-VL 4B FP8",
    ),
    _model_entry(
        "vae",
        "qwen_image_vae.safetensors",
        "Comfy-Org/Krea-2",
        "vae/qwen_image_vae.safetensors",
        revision="588feaf955b08b9ac4723eeb751752ab045dba71",
        sha256="a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
        size=253806246,
        label="Qwen Image VAE",
    ),
    # --- MOSS-Image ---
    _model_entry(
        "diffusion_models",
        "moss_image_sft_int8_convrot.safetensors",
        "Comfy-Org/MOSS-Image",
        "diffusion_models/moss_image_sft_int8_convrot.safetensors",
        revision="530a4c94f92c35ef6818b1b035a983fe9dcf5f54",
        sha256="b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f",
        size=5413698958,
        label="MOSS-Image SFT INT8",
    ),
    _model_entry(
        "text_encoders",
        "qwen3.5_9b_w4a8_gptq.safetensors",
        "Comfy-Org/MOSS-Image",
        "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
        revision="530a4c94f92c35ef6818b1b035a983fe9dcf5f54",
        sha256="4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c",
        size=7343591088,
        label="Qwen3.5-9B W4A8",
    ),
    _model_entry(
        "vae",
        "flux2-vae.safetensors",
        "Comfy-Org/MOSS-Image",
        "vae/flux2-vae.safetensors",
        revision="530a4c94f92c35ef6818b1b035a983fe9dcf5f54",
        sha256="868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
        size=336211292,
        label="FLUX.2 VAE",
    ),
    _model_entry(
        "vae",
        "flux2-vae_small.safetensors",
        "Comfy-Org/MOSS-Image",
        "vae/flux2-vae_small.safetensors",
        revision="530a4c94f92c35ef6818b1b035a983fe9dcf5f54",
        sha256="d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b",
        size=249521340,
        label="FLUX.2 VAE Small",
    ),
    # --- MiniMax H3 ---
    _model_entry(
        "diffusion_models",
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "Comfy-Org/MiniMax-H3",
        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        revision="54472221d27c695fca9621b0c3ed52f06c4af707",
        sha256="e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a",
        size=20970379616,
        label="MiniMax H3 FL2VA INT8",
    ),
    _model_entry(
        "diffusion_models",
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "Comfy-Org/MiniMax-H3",
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        revision="54472221d27c695fca9621b0c3ed52f06c4af707",
        sha256="9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
        size=20970379616,
        label="MiniMax H3 Ref2VA INT8",
    ),
    _model_entry(
        "text_encoders",
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "Comfy-Org/MiniMax-H3",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        revision="54472221d27c695fca9621b0c3ed52f06c4af707",
        sha256="35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
        size=15687142551,
        label="Qwen3-VL 32B NVFP4",
    ),
    _model_entry(
        "vae",
        "minimax_h3_video_vae_int8_convrot.safetensors",
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        revision="54472221d27c695fca9621b0c3ed52f06c4af707",
        sha256="52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e",
        size=2811065184,
        label="MiniMax H3 Video VAE INT8",
    ),
    _model_entry(
        "vae",
        "minimax_h3_video_vae_fp16.safetensors",
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        revision="54472221d27c695fca9621b0c3ed52f06c4af707",
        approx_gb=2.5,
        label="MiniMax H3 Video VAE FP16",
    ),
    _model_entry(
        "vae",
        "minimax_h3_audio_vae_fp32.safetensors",
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        revision="54472221d27c695fca9621b0c3ed52f06c4af707",
        sha256="8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
        size=605254808,
        label="MiniMax H3 Audio VAE",
    ),
    _model_entry(
        "loras",
        "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
        approx_gb=0.7,
        label="MiniMax H3 FL2V 8-Step Turbo v1.2 (768p)",
    ),
    _model_entry(
        "loras",
        "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "Comfy-Org/MiniMax-H3",
        "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        revision="54472221d27c695fca9621b0c3ed52f06c4af707",
        sha256="2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e",
        size=1956193000,
        label="MiniMax H3 FL2V 8-Step Turbo v1.0",
    ),
    _model_entry(
        "loras",
        "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        approx_gb=0.7,
        label="MiniMax H3 Ref2V 8-Step Turbo v1.1",
    ),
    _model_entry(
        "loras",
        "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
        "Comfy-Org/MiniMax-H3",
        "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
        revision="54472221d27c695fca9621b0c3ed52f06c4af707",
        sha256="5b9ab5ade15d0775676d01a907268a69a1468dc6033b3b0d3ded5502f3ebb84c",
        size=1956193000,
        label="MiniMax H3 Ref2V 4-Step Turbo",
    ),
    # --- Upscale Models (ESRGAN / Nomos / AnimeSharp) ---
    _model_entry(
        "upscale_models",
        "4x-UltraSharp.safetensors",
        "Kim2091/UltraSharp",
        "4x-UltraSharp.safetensors",
        revision="920fe218c211f831b43cb30327f203e2b59f5dab",
        sha256="36a340b5509b699d2c06cb445ddc1d3d39199ac734d889ed6d7915f60e05bcbc",
        size=66864028,
        label="4x-UltraSharp（写实锐利）",
    ),
    _model_entry(
        "upscale_models",
        "RealESRGAN_x4plus.safetensors",
        "Comfy-Org/Real-ESRGAN",
        "RealESRGAN_x4plus.safetensors",
        revision="5fd49b7b278836f48af63ecd314d0f98ab336105",
        sha256="37f9a931c215f040aa6d50f711f2cb115f713c46df1d0d6469a8bd7bfe9a60bb",
        size=66857836,
        label="RealESRGAN_x4plus（写实平滑）",
    ),
    _model_entry(
        "upscale_models",
        "4xNomos8kSC.safetensors",
        "Phips/4xNomos8kSC",
        "4xNomos8kSC.safetensors",
        revision="623bdf3d1ec5bccb02548a79eec1b62d32ff86fd",
        sha256="9e158a603ceb1a21de7159cbdf32c402d1d68d03397f3d6d473d0152fc12122c",
        size=33467822,
        label="4xNomos8kSC（高细节写真）",
    ),
    _model_entry(
        "upscale_models",
        "4x-AnimeSharp.safetensors",
        "Kim2091/AnimeSharp",
        "4x-AnimeSharp.safetensors",
        revision="7696d95ced82b0c1f2a41f6ac73336133f0a90e1",
        sha256="7fc60054d291579acac4fb537efd91c80611cbd281ef8b90f434048cc1313b39",
        size=33467822,
        label="4x-AnimeSharp（二次元专用）",
    ),
    # --- SeedVR2 (ComfyUI Core Nodes) ---
    _model_entry(
        "diffusion_models",
        "seedvr2_3b_int8_convrot.safetensors",
        "Comfy-Org/SeedVR2",
        "diffusion_models/seedvr2_3b_int8_convrot.safetensors",
        revision="a31b4bb015e3c4c5e0f518cfbe071c808e3929ce",
        sha256="c3dec8bcc5916843a8a858572970597462e1f2dc598d6dfd818f6cd40f53a157",
        size=3458259704,
        label="SeedVR2 3B INT8（轻量快速）",
    ),
    _model_entry(
        "diffusion_models",
        "seedvr2_7b_int8_convrot.safetensors",
        "Comfy-Org/SeedVR2",
        "diffusion_models/seedvr2_7b_int8_convrot.safetensors",
        revision="a31b4bb015e3c4c5e0f518cfbe071c808e3929ce",
        sha256="5aa0d25fc9d35e449b659d0c9a5dcb22e2a4fa04032101b95a39da42b32c1be6",
        size=8334897976,
        label="SeedVR2 7B INT8（高画质）",
    ),
    _model_entry(
        "diffusion_models",
        "seedvr2_7b_sharp_int8_convrot.safetensors",
        "Comfy-Org/SeedVR2",
        "diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors",
        revision="a31b4bb015e3c4c5e0f518cfbe071c808e3929ce",
        sha256="db48be2f1cc7e36b01a2aa529810f5d9c6a971edd29be225cf1b0eb18d51c366",
        size=8334897976,
        label="SeedVR2 7B Sharp INT8（极致锐度）",
    ),
    _model_entry(
        "vae",
        "seedvr2_ema_vae_fp16.safetensors",
        "Comfy-Org/SeedVR2",
        "vae/seedvr2_ema_vae_fp16.safetensors",
        revision="a31b4bb015e3c4c5e0f518cfbe071c808e3929ce",
        sha256="20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1",
        size=501324814,
        label="SeedVR2 EMA VAE FP16",
    ),
]

UPSCALE_MODEL_OPTIONS: list[str] = [
    "4x-UltraSharp.safetensors",
    "RealESRGAN_x4plus.safetensors",
    "4xNomos8kSC.safetensors",
    "4x-AnimeSharp.safetensors",
]

SEEDVR2_MODEL_OPTIONS: list[str] = [
    "seedvr2_3b_int8_convrot.safetensors",
    "seedvr2_7b_int8_convrot.safetensors",
    "seedvr2_7b_sharp_int8_convrot.safetensors",
]

_KNOWN_BY_CAT_NAME: dict[tuple[str, str], dict[str, Any]] = {}
_KNOWN_BY_BASENAME: dict[str, list[dict[str, Any]]] = {}

for _item in KNOWN_MODEL_LIST:
    _cat = _item["category"].lower()
    _name = _item["name"].lower()
    _KNOWN_BY_CAT_NAME[(_cat, _name)] = _item
    _KNOWN_BY_BASENAME.setdefault(PurePosixPath(_name).name, []).append(_item)


def _normalize_category(category: str | None) -> str | None:
    if not isinstance(category, str) or not category.strip():
        return None
    low = category.strip().lower()
    aliases = {
        "unet": "diffusion_models",
        "clip": "text_encoders",
    }
    return aliases.get(low, low)


def lookup_known_model_source(category: str | None, name: str | None) -> dict[str, Any] | None:
    """Look up a verified public HF model source by (category, filename) or unique basename."""
    if not isinstance(name, str) or not name.strip():
        return None
    norm_name = name.strip().replace("\\", "/").lstrip("/").lower()
    base_name = PurePosixPath(norm_name).name
    norm_cat = _normalize_category(category)
    if norm_cat:
        exact = _KNOWN_BY_CAT_NAME.get((norm_cat, norm_name)) or _KNOWN_BY_CAT_NAME.get((norm_cat, base_name))
        if exact:
            return copy.deepcopy(exact)
    candidates = _KNOWN_BY_BASENAME.get(base_name) or []
    if len(candidates) == 1:
        return copy.deepcopy(candidates[0])
    return None


# ---------------------------------------------------------------------------
# 11 Built-in Native ComfyUI Presets (Core 8 + Advanced 3)
# ---------------------------------------------------------------------------

_PRESET_SPECS: list[dict[str, Any]] = [
    # ==================== CORE 8 ====================
    {
        "id": "anima-base-t2i",
        "tier": "core",
        "category": "image",
        "category_label": "文生图",
        "title": "Anima Base 文生图",
        "subtitle": "轻量新一代二次元 / 通用底模，T4 飞快出图",
        "description": "基于 Anima Base v1.0 + Qwen3-0.6B 编码器，仅 9 个 ComfyUI 原生节点，整套模型约 5.5GB，T4 显卡即可高速流畅生成高质量插画与二次元画面。",
        "recommended_gpu": "T4",
        "tags": ["文生图", "二次元", "轻量", "T4友好"],
        "default_path": "presets/anima-base-t2i.json",
        "default_category": "预设 · 文生图",
        "llm_prompt_notes": "Anima 模型支持英文 Danbooru 标签与自然语言混合提示词，推荐先写主体、动作、构图、光影与画风质量词。",
        "api_graph": {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "anima-base-v1.0.safetensors",
                    "weight_dtype": "default",
                },
                "_meta": {"title": "Anima Base v1.0 底模"},
            },
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen_3_06b_base.safetensors",
                    "type": "qwen_image",
                    "device": "default",
                },
                "_meta": {"title": "Qwen3 0.6B 文本编码器"},
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "qwen_image_vae.safetensors"},
                "_meta": {"title": "Qwen Image VAE"},
            },
            "4": {
                "class_type": "ModelSamplingAuraFlow",
                "inputs": {"model": ["1", 0], "shift": 3.0},
                "_meta": {"title": "Anima 采样偏移"},
            },
            "5": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "1girl, delicate anime illustration, silver hair, expressive eyes, soft sunlight in a quiet garden, detailed clothing, serene atmosphere, masterpiece, best quality",
                    "clip": ["2", 0],
                },
                "_meta": {"title": "正向提示词"},
            },
            "6": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "worst quality, low quality, blurry, bad anatomy, bad hands, extra fingers, extra limbs, deformed face, text, watermark, logo",
                    "clip": ["2", 0],
                },
                "_meta": {"title": "负向提示词"},
            },
            "7": {
                "class_type": "EmptySD3LatentImage",
                "inputs": {"width": 832, "height": 1216, "batch_size": 1},
                "_meta": {"title": "画布尺寸"},
            },
            "8": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["4", 0],
                    "seed": 42,
                    "steps": 28,
                    "cfg": 4.0,
                    "sampler_name": "er_sde",
                    "scheduler": "simple",
                    "positive": ["5", 0],
                    "negative": ["6", 0],
                    "latent_image": ["7", 0],
                    "denoise": 1.0,
                },
                "_meta": {"title": "主采样器"},
            },
            "9": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["8", 0], "vae": ["3", 0]},
                "_meta": {"title": "VAE 解码"},
            },
            "10": {
                "class_type": "SaveImage",
                "inputs": {"images": ["9", 0], "filename_prefix": "Anima_Base"},
                "_meta": {"title": "保存图像"},
            },
        },
    },
    {
        "id": "illustrious-sdxl-t2i",
        "tier": "core",
        "category": "image",
        "category_label": "文生图",
        "title": "Illustrious / SDXL 文生图",
        "subtitle": "经典单文件二次元底模，完美适配 Danbooru 标签与酒馆联动",
        "description": "使用公开的 WAI Illustrious SDXL v17 单文件大模型（无需单独配置 TE 与 VAE），最契合 Danbooru 标签词典、图像反推与 SillyTavern Native Relay 角色生图。",
        "recommended_gpu": "T4",
        "tags": ["文生图", "SDXL", "二次元", "Danbooru", "酒馆推荐"],
        "default_path": "presets/illustrious-sdxl-t2i.json",
        "default_category": "预设 · 文生图",
        "llm_prompt_notes": "SDXL / Illustrious 底模最适合标准英文 Danbooru 逗号分隔标签（如 1girl, solo, masterpiece, best quality），并配合反向质量词。",
        "api_graph": {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "wai_illustrious_sdxl_v17.safetensors"},
                "_meta": {"title": "Illustrious SDXL 主模型"},
            },
            "2": {
                "class_type": "CLIPSetLastLayer",
                "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -2},
                "_meta": {"title": "CLIP 跳过层"},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "masterpiece, best quality, newest, 1girl, solo, long hair, looking at viewer, gentle smile, soft sunlight, sunlit window, detailed eyes, clean anime illustration",
                    "clip": ["2", 0],
                },
                "_meta": {"title": "正向提示词"},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "worst quality, low quality, lowres, bad anatomy, bad hands, extra digits, fewer digits, blurry, watermark, signature, text, jpeg artifacts",
                    "clip": ["2", 0],
                },
                "_meta": {"title": "负向提示词"},
            },
            "5": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": 832, "height": 1216, "batch_size": 1},
                "_meta": {"title": "画布尺寸"},
            },
            "6": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "seed": 42,
                    "steps": 28,
                    "cfg": 5.5,
                    "sampler_name": "euler_ancestral",
                    "scheduler": "normal",
                    "positive": ["3", 0],
                    "negative": ["4", 0],
                    "latent_image": ["5", 0],
                    "denoise": 1.0,
                },
                "_meta": {"title": "主采样器"},
            },
            "7": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["6", 0], "vae": ["1", 2]},
                "_meta": {"title": "VAE 解码"},
            },
            "8": {
                "class_type": "SaveImage",
                "inputs": {"images": ["7", 0], "filename_prefix": "Illustrious_SDXL"},
                "_meta": {"title": "保存图像"},
            },
        },
    },
    {
        "id": "moss-image-sft-t2i",
        "tier": "core",
        "category": "image",
        "category_label": "文生图",
        "title": "MOSS-Image SFT 文生图 (INT8)",
        "subtitle": "强自然语言理解与中英双语提示词，T4 / L4 通用主力",
        "description": "采用 OpenMOSS SFT INT8 量化底模 + Qwen3.5-9B W4A8 文本编码器，擅长自然语言精细控图、写实摄影与复杂光影材质表现。",
        "recommended_gpu": "T4 / L4",
        "tags": ["文生图", "写实", "自然语言", "MOSS"],
        "default_path": "presets/moss-image-sft-t2i.json",
        "default_category": "预设 · 文生图",
        "llm_prompt_notes": "MOSS-Image 使用 Qwen3.5-9B 文本编码器，最适合用完整、连贯的自然语言句子描述主体、材质、构图、镜头与光影。",
        "api_graph": {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "moss_image_sft_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
                "_meta": {"title": "MOSS-Image SFT INT8 底模"},
            },
            "2": {
                "class_type": "ModelSamplingAuraFlow",
                "inputs": {"model": ["1", 0], "shift": 5.0},
                "_meta": {"title": "MOSS 采样偏移"},
            },
            "3": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3.5_9b_w4a8_gptq.safetensors",
                    "type": "moss_image",
                    "device": "default",
                },
                "_meta": {"title": "Qwen3.5-9B W4A8 文本编码器"},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "A candid film photograph of a quiet botanical courtyard in soft morning daylight, warm sunbeams across weathered stone steps and lush green leaves, shallow depth of field, natural skin and fabric textures.",
                    "clip": ["3", 0],
                },
                "_meta": {"title": "正向提示词"},
            },
            "5": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "", "clip": ["3", 0]},
                "_meta": {"title": "负向提示词"},
            },
            "6": {
                "class_type": "EmptyFlux2LatentImage",
                "inputs": {"width": 832, "height": 1248, "batch_size": 1},
                "_meta": {"title": "画布尺寸"},
            },
            "7": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "flux2-vae.safetensors"},
                "_meta": {"title": "FLUX.2 VAE"},
            },
            "8": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["2", 0],
                    "seed": 42,
                    "steps": 32,
                    "cfg": 2.5,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "positive": ["4", 0],
                    "negative": ["5", 0],
                    "latent_image": ["6", 0],
                    "denoise": 1.0,
                },
                "_meta": {"title": "主采样器"},
            },
            "9": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["8", 0], "vae": ["7", 0]},
                "_meta": {"title": "VAE 解码"},
            },
            "10": {
                "class_type": "SaveImage",
                "inputs": {"images": ["9", 0], "filename_prefix": "MOSS_SFT"},
                "_meta": {"title": "保存图像"},
            },
        },
    },
    {
        "id": "krea2-moss-dual-t2i",
        "tier": "core",
        "category": "image",
        "category_label": "文生图",
        "title": "Krea-2 + MOSS 双采文生图",
        "subtitle": "一阶 Krea-2 8步铺大构图，二阶 MOSS 精修高频写实质感",
        "description": "先由 Krea-2 Turbo FP8 以 8 步快速铺出自然构图与电影氛围，再自动转入 MOSS-Image SFT INT8 做 0.36 重绘精修，兼顾构图张力与皮肤/织物细节。",
        "recommended_gpu": "T4 HighRAM / L4",
        "tags": ["文生图", "双采样", "电影写实", "高质感"],
        "default_path": "presets/krea2-moss-dual-t2i.json",
        "default_category": "预设 · 文生图",
        "llm_prompt_notes": "Krea-2 与 MOSS 均采用自然语言编码器，推荐电影摄影风格的自然语言描述，突出景别、光线方向与质感细节。",
        "api_graph": {
            "1": {
                "class_type": "PrimitiveStringMultiline",
                "inputs": {
                    "value": "A cinematic 35mm film portrait in a quiet garden at golden hour, soft backlighting through translucent leaves, natural textures, authentic candid expression, rich dynamic range."
                },
                "_meta": {"title": "正向提示词（双阶共享）"},
            },
            "10": {
                "class_type": "UNETLoader",
                "inputs": {"unet_name": "krea2_turbo_fp8.safetensors", "weight_dtype": "default"},
                "_meta": {"title": "一阶 · Krea-2 Turbo FP8"},
            },
            "11": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3vl_4b_fp8_scaled.safetensors",
                    "type": "krea2",
                    "device": "default",
                },
                "_meta": {"title": "一阶 · Qwen3-VL 4B 编码器"},
            },
            "12": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": ["1", 0], "clip": ["11", 0]},
                "_meta": {"title": "一阶正向条件"},
            },
            "13": {
                "class_type": "ConditioningZeroOut",
                "inputs": {"conditioning": ["12", 0]},
                "_meta": {"title": "一阶零负向条件"},
            },
            "14": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": 832, "height": 1248, "batch_size": 1},
                "_meta": {"title": "画布尺寸"},
            },
            "15": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["10", 0],
                    "seed": 42,
                    "steps": 8,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "positive": ["12", 0],
                    "negative": ["13", 0],
                    "latent_image": ["14", 0],
                    "denoise": 1.0,
                },
                "_meta": {"title": "一阶采样器（Krea-2 构图）"},
            },
            "16": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "qwen_image_vae.safetensors"},
                "_meta": {"title": "一阶 VAE"},
            },
            "17": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["15", 0], "vae": ["16", 0]},
                "_meta": {"title": "一阶解码"},
            },
            "20": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "flux2-vae.safetensors"},
                "_meta": {"title": "二阶 FLUX.2 VAE"},
            },
            "21": {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["17", 0], "vae": ["20", 0]},
                "_meta": {"title": "二阶重编码"},
            },
            "30": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "moss_image_sft_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
                "_meta": {"title": "二阶 · MOSS SFT INT8"},
            },
            "31": {
                "class_type": "ModelSamplingAuraFlow",
                "inputs": {"model": ["30", 0], "shift": 5.0},
                "_meta": {"title": "二阶 MOSS 采样偏移"},
            },
            "32": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3.5_9b_w4a8_gptq.safetensors",
                    "type": "moss_image",
                    "device": "default",
                },
                "_meta": {"title": "二阶 · Qwen3.5-9B 编码器"},
            },
            "33": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": ["1", 0], "clip": ["32", 0]},
                "_meta": {"title": "二阶正向条件"},
            },
            "34": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "", "clip": ["32", 0]},
                "_meta": {"title": "二阶负向提示词"},
            },
            "35": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["31", 0],
                    "seed": 42,
                    "steps": 25,
                    "cfg": 2.5,
                    "sampler_name": "er_sde",
                    "scheduler": "simple",
                    "positive": ["33", 0],
                    "negative": ["34", 0],
                    "latent_image": ["21", 0],
                    "denoise": 0.36,
                },
                "_meta": {"title": "二阶采样器（MOSS 精修）"},
            },
            "36": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["35", 0], "vae": ["20", 0]},
                "_meta": {"title": "二阶解码"},
            },
            "37": {
                "class_type": "SaveImage",
                "inputs": {"images": ["36", 0], "filename_prefix": "Krea2_MOSS_Dual"},
                "_meta": {"title": "保存图像"},
            },
        },
    },
    {
        "id": "minimax-h3-i2v",
        "tier": "core",
        "category": "video",
        "category_label": "视频生成",
        "title": "MiniMax H3 多关键帧 / 首尾帧视频 (INT8 · 8步)",
        "subtitle": "支持单首帧、首尾帧及 3~9 张多关键帧时间轴衔接，直出带原生音频视频",
        "description": "路线 A（多关键帧时间轴衔接）：使用 MiniMax H3 FL2VA INT8 量化底模 + 8 步 Turbo v1.2 (768p) LoRA + SigmaShift，0 自定义节点直出带声音的 24fps 视频；上传 1 张为纯首帧 I2V，2 张为首尾帧平滑过渡，3~9 张自动沿时间轴动态插入 MiniMaxH3AddGuide 锚定，减少镜头快切。",
        "recommended_gpu": "L4",
        "tags": ["图生视频", "多关键帧", "首尾帧", "带音频", "8步加速"],
        "default_path": "presets/minimax-h3-i2v.json",
        "default_category": "预设 · 视频生成",
        "llm_prompt_notes": "MiniMax H3 视频提示词适合清晰描述主体动作节奏、一镜到底运镜方式，并在末尾用 Audio: 描述环境音或对话。",
        "api_graph": {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": "input_first_frame.jpg"},
                "_meta": {"title": "首帧图片（必填）"},
            },
            "2": {
                "class_type": "LoadImage",
                "inputs": {"image": ""},
                "_meta": {"title": "尾帧图片（可选）"},
            },
            "10": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
                "_meta": {"title": "MiniMax H3 FL2VA INT8"},
            },
            "11": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["10", 0],
                    "lora_name": "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
                    "strength_model": 1.0,
                },
                "_meta": {"title": "FL2V 8步加速 LoRA v1.2"},
            },
            "15": {
                "class_type": "MiniMaxH3SigmaShift",
                "inputs": {"model": ["11", 0], "shift_video": 8.0, "shift_audio": 3.0},
                "_meta": {"title": "H3 Sigma 偏移"},
            },
            "12": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                    "type": "minimax",
                    "device": "default",
                },
                "_meta": {"title": "Qwen3-VL 32B 编码器"},
            },
            "13": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"},
                "_meta": {"title": "H3 视频 VAE"},
            },
            "14": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"},
                "_meta": {"title": "H3 音频 VAE"},
            },
            "20": {
                "class_type": "MiniMaxH3ImageToVideo",
                "inputs": {
                    "clip": ["12", 0],
                    "vae": ["13", 0],
                    "prompt": "One continuous unbroken single-take shot, no cuts, no scene transitions. Gentle natural motion, hair and fabric swaying softly in a light breeze, smooth slow camera push.\nAudio: calm natural ambient breeze, no dialogue.",
                    "width": 544,
                    "height": 960,
                    "length": 124,
                    "first_frame": ["1", 0],
                    "last_frame": ["2", 0],
                },
                "_meta": {"title": "MiniMax H3 首尾帧条件"},
            },
            "21": {
                "class_type": "KSamplerSelect",
                "inputs": {"sampler_name": "euler"},
                "_meta": {"title": "采样器选择"},
            },
            "22": {
                "class_type": "BasicScheduler",
                "inputs": {"model": ["15", 0], "scheduler": "simple", "steps": 8, "denoise": 1.0},
                "_meta": {"title": "步数调度"},
            },
            "23": {
                "class_type": "RandomNoise",
                "inputs": {"noise_seed": 1},
                "_meta": {"title": "随机种子"},
            },
            "24": {
                "class_type": "BasicGuider",
                "inputs": {"model": ["15", 0], "conditioning": ["20", 0]},
                "_meta": {"title": "引导器"},
            },
            "25": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["23", 0],
                    "guider": ["24", 0],
                    "sampler": ["21", 0],
                    "sigmas": ["22", 0],
                    "latent_image": ["20", 1],
                },
                "_meta": {"title": "H3 音视频联合采样"},
            },
            "26": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["25", 0], "vae": ["13", 0]},
                "_meta": {"title": "视频帧解码"},
            },
            "27": {
                "class_type": "VAEDecodeAudio",
                "inputs": {"samples": ["25", 0], "vae": ["14", 0]},
                "_meta": {"title": "音频解码"},
            },
            "28": {
                "class_type": "CreateVideo",
                "inputs": {"images": ["26", 0], "fps": 24.0, "audio": ["27", 0]},
                "_meta": {"title": "合成视频"},
            },
            "29": {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["28", 0],
                    "filename_prefix": "video/MiniMax_H3_I2V",
                    "format": "auto",
                    "format.codec": "auto",
                },
                "_meta": {"title": "保存视频"},
            },
        },
    },
    {
        "id": "minimax-h3-ref2v",
        "tier": "core",
        "category": "video",
        "category_label": "视频生成",
        "title": "MiniMax H3 多参考图视频 (INT8 · 8步)",
        "subtitle": "零插件多参考图锁角色/画风，8 步极速生成有声视频",
        "description": "使用 MiniMax H3 Ref2VA INT8 底模 + 8 步 Turbo v1.1 LoRA，支持动态上传 1~9 张参考图（通过 <Picture 1>~<Picture 9> 引用角色或场景），0 自定义节点即可稳定出片。",
        "recommended_gpu": "L4",
        "tags": ["参考图视频", "锁角色", "带音频", "8步加速"],
        "default_path": "presets/minimax-h3-ref2v.json",
        "default_category": "预设 · 视频生成",
        "llm_prompt_notes": "MiniMax H3 Ref2V 可在提示词中使用 <Picture 1>~<Picture 9> 引用对应参考图的主体或场景，并在末尾附 Audio: 音效说明。",
        "api_graph": {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": "input_ref_1.jpg"},
                "_meta": {"title": "参考图 1（必填，<Picture 1>）"},
            },
            "2": {
                "class_type": "LoadImage",
                "inputs": {"image": ""},
                "_meta": {"title": "参考图 2（可选，<Picture 2>）"},
            },
            "3": {
                "class_type": "LoadImage",
                "inputs": {"image": ""},
                "_meta": {"title": "参考图 3（可选，<Picture 3>）"},
            },
            "10": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
                "_meta": {"title": "MiniMax H3 Ref2VA INT8"},
            },
            "11": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["10", 0],
                    "lora_name": "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
                    "strength_model": 1.0,
                },
                "_meta": {"title": "Ref2V 8步加速 LoRA"},
            },
            "15": {
                "class_type": "MiniMaxH3SigmaShift",
                "inputs": {"model": ["11", 0], "shift_video": 6.0, "shift_audio": 3.0},
                "_meta": {"title": "H3 Sigma 偏移"},
            },
            "12": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                    "type": "minimax",
                    "device": "default",
                },
                "_meta": {"title": "Qwen3-VL 32B 编码器"},
            },
            "13": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"},
                "_meta": {"title": "H3 视频 VAE"},
            },
            "14": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"},
                "_meta": {"title": "H3 音频 VAE"},
            },
            "20": {
                "class_type": "MiniMaxH3ReferenceToVideo",
                "inputs": {
                    "clip": ["12", 0],
                    "vae": ["13", 0],
                    "audio_vae": ["14", 0],
                    "prompt": "<Picture 1> smiles softly and turns toward the camera, hair moving gently in a light breeze, steady slow camera push.\nAudio: soft natural ambient breeze, no dialogue.",
                    "width": 544,
                    "height": 960,
                    "length": 124,
                    "ref_image_size": "match",
                    "ref_images.ref_image_0": ["1", 0],
                    "ref_images.ref_image_1": ["2", 0],
                    "ref_images.ref_image_2": ["3", 0],
                },
                "_meta": {"title": "MiniMax H3 多参考图条件"},
            },
            "21": {
                "class_type": "KSamplerSelect",
                "inputs": {"sampler_name": "res_multistep"},
                "_meta": {"title": "采样器选择"},
            },
            "22": {
                "class_type": "BasicScheduler",
                "inputs": {"model": ["15", 0], "scheduler": "simple", "steps": 8, "denoise": 1.0},
                "_meta": {"title": "步数调度"},
            },
            "23": {
                "class_type": "RandomNoise",
                "inputs": {"noise_seed": 1},
                "_meta": {"title": "随机种子"},
            },
            "24": {
                "class_type": "BasicGuider",
                "inputs": {"model": ["15", 0], "conditioning": ["20", 0]},
                "_meta": {"title": "引导器"},
            },
            "25": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["23", 0],
                    "guider": ["24", 0],
                    "sampler": ["21", 0],
                    "sigmas": ["22", 0],
                    "latent_image": ["20", 1],
                },
                "_meta": {"title": "H3 音视频联合采样"},
            },
            "26": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["25", 0], "vae": ["13", 0]},
                "_meta": {"title": "视频帧解码"},
            },
            "27": {
                "class_type": "VAEDecodeAudio",
                "inputs": {"samples": ["25", 0], "vae": ["14", 0]},
                "_meta": {"title": "音频解码"},
            },
            "28": {
                "class_type": "CreateVideo",
                "inputs": {"images": ["26", 0], "fps": 24.0, "audio": ["27", 0]},
                "_meta": {"title": "合成视频"},
            },
            "29": {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["28", 0],
                    "filename_prefix": "video/MiniMax_H3_Ref2V",
                    "format": "auto",
                    "format.codec": "auto",
                },
                "_meta": {"title": "保存视频"},
            },
        },
    },
    {
        "id": "upscale-fast",
        "tier": "core",
        "category": "upscale",
        "category_label": "超分精修",
        "title": "极速像素超分（写实 / 二次元）",
        "subtitle": "秒出 2K–6K，100% 忠实原图不改脸，自由切倍率或锁定最长边",
        "description": "内置 4 款公开超分模型（4x-UltraSharp / RealESRGAN_x4plus / 4xNomos8kSC / 二次元专用 4x-AnimeSharp），快捷创作页支持任意倍率（1×–4×）或锁定最长边（2K–6K）灵活切换。",
        "recommended_gpu": "T4",
        "tags": ["超分", "不改脸", "写实/二次元", "极速"],
        "default_path": "presets/upscale-fast.json",
        "default_category": "预设 · 超分精修",
        "model_variant_options": {
            "2.model_name": UPSCALE_MODEL_OPTIONS,
        },
        "api_graph": {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": "input_image.png"},
                "_meta": {"title": "待放大原图"},
            },
            "2": {
                "class_type": "UpscaleModelLoader",
                "inputs": {"model_name": "4x-UltraSharp.safetensors"},
                "_meta": {"title": "超分模型"},
            },
            "3": {
                "class_type": "ImageUpscaleWithModel",
                "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]},
                "_meta": {"title": "4× 模型超分"},
            },
            "4": {
                "class_type": "ImageScaleBy",
                "inputs": {"image": ["3", 0], "upscale_method": "lanczos", "scale_by": 0.5},
                "_meta": {"title": "按倍率缩放"},
            },
            "5": {
                "class_type": "ImageScaleToMaxDimension",
                "inputs": {"image": ["3", 0], "upscale_method": "lanczos", "largest_size": 4096},
                "_meta": {"title": "按最长边锁定"},
            },
            "6": {
                "class_type": "SaveImage",
                "inputs": {"images": ["4", 0], "filename_prefix": "Upscale_Fast"},
                "_meta": {"title": "保存图像"},
            },
        },
    },
    {
        "id": "seedvr2-upscale",
        "tier": "core",
        "category": "upscale",
        "category_label": "超分精修",
        "title": "SeedVR2 扩散超分修复（免提示词）",
        "subtitle": "ComfyUI 原生核心节点单步扩散重建，专治模糊与压缩伪影",
        "description": "基于 ComfyUI v0.46 原生 SeedVR2 核心节点（0 自定义插件），支持 3B / 7B / 7B Sharp INT8 按需切换、自由倍率或锁定最长边、以及 LAB / Wavelet 锁色。",
        "recommended_gpu": "T4 (3B) / L4 (7B)",
        "tags": ["超分", "扩散修复", "免提示词", "0插件"],
        "default_path": "presets/seedvr2-upscale.json",
        "default_category": "预设 · 超分精修",
        "model_variant_options": {
            "5.unet_name": SEEDVR2_MODEL_OPTIONS,
        },
        "api_graph": {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": "input_image.png"},
                "_meta": {"title": "待修复原图"},
            },
            "2": {
                "class_type": "ImageScaleBy",
                "inputs": {"image": ["1", 0], "upscale_method": "lanczos", "scale_by": 2.0},
                "_meta": {"title": "按倍率缩放"},
            },
            "3": {
                "class_type": "ImageScaleToMaxDimension",
                "inputs": {"image": ["1", 0], "upscale_method": "lanczos", "largest_size": 2048},
                "_meta": {"title": "按最长边锁定"},
            },
            "4": {
                "class_type": "SeedVR2Preprocess",
                "inputs": {"resized_images": ["2", 0]},
                "_meta": {"title": "SeedVR2 预处理"},
            },
            "5": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "seedvr2_3b_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
                "_meta": {"title": "SeedVR2 扩散模型"},
            },
            "6": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "seedvr2_ema_vae_fp16.safetensors"},
                "_meta": {"title": "SeedVR2 VAE"},
            },
            "7": {
                "class_type": "VAEEncodeTiled",
                "inputs": {
                    "pixels": ["4", 0],
                    "vae": ["6", 0],
                    "tile_size": 512,
                    "overlap": 128,
                    "temporal_size": 64,
                    "temporal_overlap": 8,
                },
                "_meta": {"title": "分块 VAE 编码"},
            },
            "8": {
                "class_type": "SeedVR2Conditioning",
                "inputs": {"model": ["5", 0], "vae_conditioning": ["7", 0]},
                "_meta": {"title": "SeedVR2 条件"},
            },
            "9": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["5", 0],
                    "seed": 42,
                    "steps": 1,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "positive": ["8", 0],
                    "negative": ["8", 1],
                    "latent_image": ["7", 0],
                    "denoise": 1.0,
                },
                "_meta": {"title": "SeedVR2 单步修复"},
            },
            "10": {
                "class_type": "VAEDecodeTiled",
                "inputs": {
                    "samples": ["9", 0],
                    "vae": ["6", 0],
                    "tile_size": 512,
                    "overlap": 128,
                    "temporal_size": 64,
                    "temporal_overlap": 8,
                },
                "_meta": {"title": "分块 VAE 解码"},
            },
            "11": {
                "class_type": "SeedVR2PostProcessing",
                "inputs": {
                    "images": ["10", 0],
                    "original_resized_images": ["2", 0],
                    "color_correction_method": "lab",
                },
                "_meta": {"title": "SeedVR2 锁色后处理"},
            },
            "12": {
                "class_type": "SaveImage",
                "inputs": {"images": ["11", 0], "filename_prefix": "SeedVR2_Upscale"},
                "_meta": {"title": "保存图像"},
            },
        },
    },
    # ==================== ADVANCED 3 ====================
    {
        "id": "moss-image-refine",
        "tier": "advanced",
        "category": "upscale",
        "category_label": "超分精修",
        "title": "MOSS-Image AI 超分精修",
        "subtitle": "可选像素前置超分 + MOSS 分块精修 + LAB 锁色，精准补高频细节",
        "description": "复用 MOSS-Image SFT INT8 权重，支持自定义目标总像素（0.5–16 MP）、自由开关前置像素超分、调节重绘幅度与 LAB 锁色强度，适合人像皮肤与材质精修。",
        "recommended_gpu": "L4",
        "tags": ["精修", "AI超分", "LAB锁色", "进阶"],
        "default_path": "presets/moss-image-refine.json",
        "default_category": "预设 · 超分精修",
        "model_variant_options": {
            "2.model_name": UPSCALE_MODEL_OPTIONS,
        },
        "api_graph": {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": "input_image.png"},
                "_meta": {"title": "待精修原图"},
            },
            "2": {
                "class_type": "UpscaleModelLoader",
                "inputs": {"model_name": "4xNomos8kSC.safetensors"},
                "_meta": {"title": "前置超分模型"},
            },
            "3": {
                "class_type": "ImageUpscaleWithModel",
                "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]},
                "_meta": {"title": "前置像素超分"},
            },
            "4": {
                "class_type": "ImageScaleToTotalPixels",
                "inputs": {
                    "image": ["3", 0],
                    "upscale_method": "lanczos",
                    "megapixels": 3.0,
                    "resolution_steps": 16,
                },
                "_meta": {"title": "目标总像素（MP）"},
            },
            "5": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "moss_image_sft_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
                "_meta": {"title": "MOSS-Image SFT INT8 底模"},
            },
            "6": {
                "class_type": "ModelSamplingAuraFlow",
                "inputs": {"model": ["5", 0], "shift": 5.0},
                "_meta": {"title": "MOSS 采样偏移"},
            },
            "7": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3.5_9b_w4a8_gptq.safetensors",
                    "type": "moss_image",
                    "device": "default",
                },
                "_meta": {"title": "Qwen3.5-9B W4A8 编码器"},
            },
            "8": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "masterpiece, ultra high resolution, crisp focus, fine natural texture, intricate realistic details, clean edges, faithful to original composition and lighting",
                    "clip": ["7", 0],
                },
                "_meta": {"title": "正向提示词"},
            },
            "9": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "", "clip": ["7", 0]},
                "_meta": {"title": "负向提示词"},
            },
            "10": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "flux2-vae.safetensors"},
                "_meta": {"title": "FLUX.2 VAE"},
            },
            "11": {
                "class_type": "VAEEncodeTiled",
                "inputs": {
                    "pixels": ["4", 0],
                    "vae": ["10", 0],
                    "tile_size": 512,
                    "overlap": 64,
                    "temporal_size": 64,
                    "temporal_overlap": 8,
                },
                "_meta": {"title": "分块 VAE 编码"},
            },
            "12": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["6", 0],
                    "seed": 42,
                    "steps": 24,
                    "cfg": 2.5,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "positive": ["8", 0],
                    "negative": ["9", 0],
                    "latent_image": ["11", 0],
                    "denoise": 0.32,
                },
                "_meta": {"title": "精修采样器"},
            },
            "13": {
                "class_type": "VAEDecodeTiled",
                "inputs": {
                    "samples": ["12", 0],
                    "vae": ["10", 0],
                    "tile_size": 512,
                    "overlap": 64,
                    "temporal_size": 64,
                    "temporal_overlap": 8,
                },
                "_meta": {"title": "分块 VAE 解码"},
            },
            "14": {
                "class_type": "ColorTransfer",
                "inputs": {
                    "image_target": ["13", 0],
                    "image_ref": ["4", 0],
                    "method": "reinhard_lab",
                    "source_stats": "per_frame",
                    "strength": 0.75,
                },
                "_meta": {"title": "LAB 锁色"},
            },
            "15": {
                "class_type": "SaveImage",
                "inputs": {"images": ["14", 0], "filename_prefix": "MOSS_Refine"},
                "_meta": {"title": "保存图像"},
            },
        },
    },
    {
        "id": "illustrious-sdxl-img2img",
        "tier": "advanced",
        "category": "image",
        "category_label": "图生图",
        "title": "Illustrious / SDXL 图生图与重绘",
        "subtitle": "复用 Illustrious 底模，支持调节重绘幅度与放大倍数微调画面",
        "description": "上传参考图并配合 ImageScaleBy 缩放 + 可调重绘幅度（Denoise），适合二次元线稿上色、换装改细节或轻度高清重绘，与文生图版完全共享底模。",
        "recommended_gpu": "T4",
        "tags": ["图生图", "重绘", "SDXL", "进阶"],
        "default_path": "presets/illustrious-sdxl-img2img.json",
        "default_category": "预设 · 文生图",
        "llm_prompt_notes": "图生图建议描述希望保留的主体特征与想要改动的新元素，Denoise 0.35~0.55 适合精修细节，0.65~0.8 适合大幅换装或重绘。",
        "api_graph": {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "wai_illustrious_sdxl_v17.safetensors"},
                "_meta": {"title": "Illustrious SDXL 主模型"},
            },
            "2": {
                "class_type": "CLIPSetLastLayer",
                "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -2},
                "_meta": {"title": "CLIP 跳过层"},
            },
            "3": {
                "class_type": "LoadImage",
                "inputs": {"image": "input_image.png"},
                "_meta": {"title": "输入参考图"},
            },
            "4": {
                "class_type": "ImageScaleBy",
                "inputs": {"image": ["3", 0], "upscale_method": "lanczos", "scale_by": 1.0},
                "_meta": {"title": "输出倍率缩放"},
            },
            "5": {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["4", 0], "vae": ["1", 2]},
                "_meta": {"title": "VAE 编码"},
            },
            "6": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "masterpiece, best quality, newest, crisp lineart, refined shading, detailed eyes, clean anime illustration",
                    "clip": ["2", 0],
                },
                "_meta": {"title": "正向提示词"},
            },
            "7": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "worst quality, low quality, lowres, bad anatomy, bad hands, blurry, watermark, text, jpeg artifacts",
                    "clip": ["2", 0],
                },
                "_meta": {"title": "负向提示词"},
            },
            "8": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "seed": 42,
                    "steps": 28,
                    "cfg": 5.5,
                    "sampler_name": "euler_ancestral",
                    "scheduler": "normal",
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                    "denoise": 0.45,
                },
                "_meta": {"title": "重绘采样器"},
            },
            "9": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["8", 0], "vae": ["1", 2]},
                "_meta": {"title": "VAE 解码"},
            },
            "10": {
                "class_type": "SaveImage",
                "inputs": {"images": ["9", 0], "filename_prefix": "Illustrious_Img2Img"},
                "_meta": {"title": "保存图像"},
            },
        },
    },
    {
        "id": "minimax-h3-ref2v-hq20",
        "tier": "advanced",
        "category": "video",
        "category_label": "视频生成",
        "title": "MiniMax H3 多参考图高画质 (INT8 · 20步)",
        "subtitle": "无 Turbo 蒸馏损失，20 步高动态质感与自然光影",
        "description": "与快速版完全共享 MiniMax H3 Ref2VA INT8 底模和编码器，去除加速 LoRA 直接 20 步原生采样，支持动态上传 1~9 张参考图（<Picture 1>~<Picture 9>），人物一致性、运动物理感与画面细腻度更高。",
        "recommended_gpu": "L4",
        "tags": ["参考图视频", "高画质", "20步", "进阶"],
        "default_path": "presets/minimax-h3-ref2v-hq20.json",
        "default_category": "预设 · 视频生成",
        "llm_prompt_notes": "20 步高画质版对镜头语言、肢体连续动作和环境细节的响应更细腻，推荐用 <Picture 1>~<Picture 9> 引用主体并描述清晰的时间轴动作。",
        "api_graph": {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": "input_ref_1.jpg"},
                "_meta": {"title": "参考图 1（必填，<Picture 1>）"},
            },
            "2": {
                "class_type": "LoadImage",
                "inputs": {"image": ""},
                "_meta": {"title": "参考图 2（可选，<Picture 2>）"},
            },
            "3": {
                "class_type": "LoadImage",
                "inputs": {"image": ""},
                "_meta": {"title": "参考图 3（可选，<Picture 3>）"},
            },
            "10": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
                "_meta": {"title": "MiniMax H3 Ref2VA INT8"},
            },
            "12": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                    "type": "minimax",
                    "device": "default",
                },
                "_meta": {"title": "Qwen3-VL 32B 编码器"},
            },
            "13": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"},
                "_meta": {"title": "H3 视频 VAE"},
            },
            "14": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"},
                "_meta": {"title": "H3 音频 VAE"},
            },
            "20": {
                "class_type": "MiniMaxH3ReferenceToVideo",
                "inputs": {
                    "clip": ["12", 0],
                    "vae": ["13", 0],
                    "audio_vae": ["14", 0],
                    "prompt": "<Picture 1> smiles softly and turns toward the camera, hair moving gently in a light breeze, steady slow cinematic dolly shot.\nAudio: soft natural ambient breeze, no dialogue.",
                    "width": 544,
                    "height": 960,
                    "length": 124,
                    "ref_image_size": "match",
                    "ref_images.ref_image_0": ["1", 0],
                    "ref_images.ref_image_1": ["2", 0],
                    "ref_images.ref_image_2": ["3", 0],
                },
                "_meta": {"title": "MiniMax H3 多参考图条件"},
            },
            "21": {
                "class_type": "KSamplerSelect",
                "inputs": {"sampler_name": "res_multistep"},
                "_meta": {"title": "采样器选择"},
            },
            "22": {
                "class_type": "BasicScheduler",
                "inputs": {"model": ["10", 0], "scheduler": "simple", "steps": 20, "denoise": 1.0},
                "_meta": {"title": "步数调度（20步）"},
            },
            "23": {
                "class_type": "RandomNoise",
                "inputs": {"noise_seed": 1},
                "_meta": {"title": "随机种子"},
            },
            "24": {
                "class_type": "BasicGuider",
                "inputs": {"model": ["10", 0], "conditioning": ["20", 0]},
                "_meta": {"title": "引导器"},
            },
            "25": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["23", 0],
                    "guider": ["24", 0],
                    "sampler": ["21", 0],
                    "sigmas": ["22", 0],
                    "latent_image": ["20", 1],
                },
                "_meta": {"title": "H3 音视频联合采样"},
            },
            "26": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["25", 0], "vae": ["13", 0]},
                "_meta": {"title": "视频帧解码"},
            },
            "27": {
                "class_type": "VAEDecodeAudio",
                "inputs": {"samples": ["25", 0], "vae": ["14", 0]},
                "_meta": {"title": "音频解码"},
            },
            "28": {
                "class_type": "CreateVideo",
                "inputs": {"images": ["26", 0], "fps": 24.0, "audio": ["27", 0]},
                "_meta": {"title": "合成视频"},
            },
            "29": {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["28", 0],
                    "filename_prefix": "video/MiniMax_H3_Ref2V_HQ20",
                    "format": "auto",
                    "format.codec": "auto",
                },
                "_meta": {"title": "保存视频"},
            },
        },
    },
    {
        "id": "illustrious-sdxl-inpaint",
        "tier": "advanced",
        "category": "image",
        "category_label": "局部重绘",
        "title": "Illustrious / SDXL 局部涂鸦重绘",
        "subtitle": "画笔涂抹蒙版精准局部重绘，未涂抹区域像素级无损保留",
        "description": "复用 Illustrious SDXL 底模，上传待重绘原图后点击「画笔涂抹蒙版」直接在线涂抹需要修改的区域；工作流通过 VAEEncodeForInpaint + ImageCompositeMasked 实现无缝局部重绘，未涂抹区域 100% 保持原图不变。",
        "recommended_gpu": "T4",
        "tags": ["局部重绘", "蒙版", "Inpaint", "SDXL", "进阶"],
        "default_path": "presets/illustrious-sdxl-inpaint.json",
        "default_category": "预设 · 局部重绘",
        "llm_prompt_notes": "局部重绘建议重点描述涂抹区域内想要生成的新元素、材质与光影，同时简述周围环境色调以保证衔接自然。",
        "api_graph": {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "wai_illustrious_sdxl_v17.safetensors"},
                "_meta": {"title": "Illustrious SDXL 主模型"},
            },
            "2": {
                "class_type": "CLIPSetLastLayer",
                "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -2},
                "_meta": {"title": "CLIP 跳过层"},
            },
            "3": {
                "class_type": "LoadImage",
                "inputs": {"image": "input_image.png"},
                "_meta": {"title": "待重绘原图"},
            },
            "4": {
                "class_type": "LoadImage",
                "inputs": {"image": "input_mask.png"},
                "_meta": {"title": "重绘蒙版（涂抹生成）"},
            },
            "5": {
                "class_type": "ImageToMask",
                "inputs": {"image": ["4", 0], "channel": "red"},
                "_meta": {"title": "黑白图转蒙版"},
            },
            "6": {
                "class_type": "VAEEncodeForInpaint",
                "inputs": {
                    "pixels": ["3", 0],
                    "vae": ["1", 2],
                    "mask": ["5", 0],
                    "grow_mask_by": 8,
                },
                "_meta": {"title": "局部重绘编码"},
            },
            "7": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "masterpiece, best quality, newest, crisp anime illustration, seamless detail, refined lighting",
                    "clip": ["2", 0],
                },
                "_meta": {"title": "正向提示词"},
            },
            "8": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "worst quality, low quality, lowres, bad anatomy, bad hands, blurry, seam, artifacts, watermark",
                    "clip": ["2", 0],
                },
                "_meta": {"title": "负向提示词"},
            },
            "9": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "seed": 42,
                    "steps": 28,
                    "cfg": 5.5,
                    "sampler_name": "euler_ancestral",
                    "scheduler": "normal",
                    "positive": ["7", 0],
                    "negative": ["8", 0],
                    "latent_image": ["6", 0],
                    "denoise": 0.82,
                },
                "_meta": {"title": "局部重绘采样器"},
            },
            "10": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["9", 0], "vae": ["1", 2]},
                "_meta": {"title": "VAE 解码"},
            },
            "11": {
                "class_type": "ImageCompositeMasked",
                "inputs": {
                    "destination": ["3", 0],
                    "source": ["10", 0],
                    "x": 0,
                    "y": 0,
                    "resize_source": False,
                    "mask": ["5", 0],
                },
                "_meta": {"title": "无损原图蒙版合成"},
            },
            "12": {
                "class_type": "SaveImage",
                "inputs": {"images": ["11", 0], "filename_prefix": "Illustrious_Inpaint"},
                "_meta": {"title": "保存图像"},
            },
        },
    },
    {
        "id": "moss-image-inpaint",
        "tier": "advanced",
        "category": "image",
        "category_label": "局部重绘",
        "title": "MOSS-Image SFT 局部涂鸦重绘 (INT8)",
        "subtitle": "自然语言精准改图改字，FLUX.2 VAE + 蒙版无损合成",
        "description": "复用 MOSS-Image SFT INT8 底模与 Qwen3.5-9B 编码器，支持用自然语言或中英文精准替换涂抹区域的服饰、物件、光影甚至海报文字；通过 GrowMask + SetLatentNoiseMask + ImageCompositeMasked 实现边界自然融合与未涂抹区无损保留。",
        "recommended_gpu": "L4",
        "tags": ["局部重绘", "蒙版", "Inpaint", "MOSS", "自然语言", "进阶"],
        "default_path": "presets/moss-image-inpaint.json",
        "default_category": "预设 · 局部重绘",
        "llm_prompt_notes": "MOSS 局部重绘推荐用流畅的自然语言描述涂抹区域的新内容与周围光影衔接；若需替换文字，直接写出要渲染的准确中英文文本并避免负向词包含 text。",
        "api_graph": {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "moss_image_sft_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
                "_meta": {"title": "MOSS-Image SFT INT8 底模"},
            },
            "2": {
                "class_type": "ModelSamplingAuraFlow",
                "inputs": {"model": ["1", 0], "shift": 3.5},
                "_meta": {"title": "MOSS 采样偏移"},
            },
            "3": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3.5_9b_w4a8_gptq.safetensors",
                    "type": "moss_image",
                    "device": "default",
                },
                "_meta": {"title": "Qwen3.5-9B W4A8 编码器"},
            },
            "4": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "flux2-vae.safetensors"},
                "_meta": {"title": "FLUX.2 VAE"},
            },
            "5": {
                "class_type": "LoadImage",
                "inputs": {"image": "input_image.png"},
                "_meta": {"title": "待重绘原图"},
            },
            "6": {
                "class_type": "LoadImage",
                "inputs": {"image": "input_mask.png"},
                "_meta": {"title": "重绘蒙版（涂抹生成）"},
            },
            "7": {
                "class_type": "ImageToMask",
                "inputs": {"image": ["6", 0], "channel": "red"},
                "_meta": {"title": "黑白图转蒙版"},
            },
            "8": {
                "class_type": "GrowMask",
                "inputs": {"mask": ["7", 0], "expand": 8, "tapered_corners": True},
                "_meta": {"title": "蒙版边缘扩展"},
            },
            "9": {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["5", 0], "vae": ["4", 0]},
                "_meta": {"title": "VAE 编码"},
            },
            "10": {
                "class_type": "SetLatentNoiseMask",
                "inputs": {"samples": ["9", 0], "mask": ["8", 0]},
                "_meta": {"title": "注入潜在蒙版"},
            },
            "11": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "Seamless high-resolution inpainted detail matching surrounding lighting, texture, and color palette naturally.",
                    "clip": ["3", 0],
                },
                "_meta": {"title": "正向提示词"},
            },
            "12": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "blurry, distorted seam, low quality, artifacts", "clip": ["3", 0]},
                "_meta": {"title": "负向提示词"},
            },
            "13": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["2", 0],
                    "seed": 42,
                    "steps": 24,
                    "cfg": 4.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "positive": ["11", 0],
                    "negative": ["12", 0],
                    "latent_image": ["10", 0],
                    "denoise": 0.85,
                },
                "_meta": {"title": "MOSS 局部重绘采样器"},
            },
            "14": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["13", 0], "vae": ["4", 0]},
                "_meta": {"title": "VAE 解码"},
            },
            "15": {
                "class_type": "ImageCompositeMasked",
                "inputs": {
                    "destination": ["5", 0],
                    "source": ["14", 0],
                    "x": 0,
                    "y": 0,
                    "resize_source": True,
                    "mask": ["8", 0],
                },
                "_meta": {"title": "无损原图蒙版合成"},
            },
            "16": {
                "class_type": "SaveImage",
                "inputs": {"images": ["15", 0], "filename_prefix": "MOSS_Inpaint"},
                "_meta": {"title": "保存图像"},
            },
        },
    },
    {
        "id": "minimax-h3-continue",
        "tier": "advanced",
        "category": "video",
        "category_label": "视频生成",
        "title": "MiniMax H3 视频尾段惯性续写 (INT8 · 8步)",
        "subtitle": "读取上一段视频尾段 5/22 帧与音频惯性续写，支持叠加目标关键帧",
        "description": "路线 B（视频尾段惯性续写）：与首尾帧版完全共享 MiniMax H3 FL2VA INT8 底模和编码器，使用 ComfyUI 官方 LoadVideo + GetVideoComponents + MiniMaxH3AddGuide 锚定上一段视频最后 5 帧（或 22 帧强惯性）与音频尾段到新片段开头，自然延续动作速度、运镜轨迹与环境音，并可选附加 1~8 张目标关键帧引导后半段走向。",
        "recommended_gpu": "L4",
        "tags": ["视频续写", "尾段惯性", "带音频", "8步加速", "进阶"],
        "default_path": "presets/minimax-h3-continue.json",
        "default_category": "预设 · 视频生成",
        "llm_prompt_notes": "MiniMax H3 尾段续写建议强调 One continuous unbroken single-take continuation，延续前一段的人物动作、光影与镜头速度，并在末尾用 Audio: 衔接声音。",
        "api_graph": {
            "1": {
                "class_type": "LoadVideo",
                "inputs": {"file": "source_clip.mp4"},
                "_meta": {"title": "上一段源视频（必填）"},
            },
            "2": {
                "class_type": "GetVideoComponents",
                "inputs": {"video": ["1", 0]},
                "_meta": {"title": "拆分源视频帧与音频"},
            },
            "3": {
                "class_type": "ImageFromBatch",
                "inputs": {"image": ["2", 0], "batch_index": -5, "length": 5},
                "_meta": {"title": "截取尾段参考帧"},
            },
            "4": {
                "class_type": "TrimAudioDuration",
                "inputs": {"audio": ["2", 1], "start_index": -0.2083, "duration": 0.2083},
                "_meta": {"title": "截取尾段参考音频"},
            },
            "10": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
                "_meta": {"title": "MiniMax H3 FL2VA INT8"},
            },
            "11": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["10", 0],
                    "lora_name": "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
                    "strength_model": 1.0,
                },
                "_meta": {"title": "FL2V 8步加速 LoRA v1.2"},
            },
            "15": {
                "class_type": "MiniMaxH3SigmaShift",
                "inputs": {"model": ["11", 0], "shift_video": 8.0, "shift_audio": 3.0},
                "_meta": {"title": "H3 Sigma 偏移"},
            },
            "12": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                    "type": "minimax",
                    "device": "default",
                },
                "_meta": {"title": "Qwen3-VL 32B 编码器"},
            },
            "13": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"},
                "_meta": {"title": "H3 视频 VAE"},
            },
            "14": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"},
                "_meta": {"title": "H3 音频 VAE"},
            },
            "20": {
                "class_type": "MiniMaxH3ImageToVideo",
                "inputs": {
                    "clip": ["12", 0],
                    "vae": ["13", 0],
                    "prompt": "One continuous unbroken single-take continuation with no cuts. Maintain the exact character, lighting, momentum, and camera trajectory from the opening frames while smoothly continuing the action.\nAudio: seamless continuation of ambient sound, no abrupt change.",
                    "width": 544,
                    "height": 960,
                    "length": 124,
                },
                "_meta": {"title": "MiniMax H3 续写条件"},
            },
            "30": {
                "class_type": "MiniMaxH3AddGuide",
                "inputs": {
                    "positive": ["20", 0],
                    "vae": ["13", 0],
                    "latent": ["20", 1],
                    "image": ["3", 0],
                    "frame_idx": 0,
                    "audio": ["4", 0],
                    "audio_vae": ["14", 0],
                },
                "_meta": {"title": "锚定尾段惯性帧与音频"},
            },
            "21": {
                "class_type": "KSamplerSelect",
                "inputs": {"sampler_name": "euler"},
                "_meta": {"title": "采样器选择"},
            },
            "22": {
                "class_type": "BasicScheduler",
                "inputs": {"model": ["15", 0], "scheduler": "simple", "steps": 8, "denoise": 1.0},
                "_meta": {"title": "步数调度"},
            },
            "23": {
                "class_type": "RandomNoise",
                "inputs": {"noise_seed": 1},
                "_meta": {"title": "随机种子"},
            },
            "24": {
                "class_type": "BasicGuider",
                "inputs": {"model": ["15", 0], "conditioning": ["30", 0]},
                "_meta": {"title": "引导器"},
            },
            "25": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["23", 0],
                    "guider": ["24", 0],
                    "sampler": ["21", 0],
                    "sigmas": ["22", 0],
                    "latent_image": ["20", 1],
                },
                "_meta": {"title": "H3 音视频联合采样"},
            },
            "26": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["25", 0], "vae": ["13", 0]},
                "_meta": {"title": "视频帧解码"},
            },
            "27": {
                "class_type": "VAEDecodeAudio",
                "inputs": {"samples": ["25", 0], "vae": ["14", 0]},
                "_meta": {"title": "音频解码"},
            },
            "28": {
                "class_type": "CreateVideo",
                "inputs": {"images": ["26", 0], "fps": 24.0, "audio": ["27", 0]},
                "_meta": {"title": "合成视频"},
            },
            "29": {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["28", 0],
                    "filename_prefix": "video/MiniMax_H3_Continue",
                    "format": "auto",
                    "format.codec": "auto",
                },
                "_meta": {"title": "保存视频"},
            },
        },
    },
    {
        "id": "seedvr2-video-upscale",
        "tier": "advanced",
        "category": "upscale",
        "category_label": "超分精修",
        "title": "SeedVR2 视频扩散超分修复（免提示词）",
        "subtitle": "零插件原生 SeedVR2 视频时序高清重建，保留原音轨与帧率",
        "description": "复用 SeedVR2 3B / 7B / 7B Sharp INT8 权重，基于 ComfyUI v0.46 官方核心节点（LoadVideo + GetVideoComponents + SeedVR2 + CreateVideo），零第三方插件将 480p/544p 视频放大修复至 720p/1080p/2K 并完整保留原视频音轨与帧率，内置低显存 / 均衡 / 高画质推荐配置。",
        "recommended_gpu": "L4 (3B) / A100 (7B)",
        "tags": ["视频超分", "扩散修复", "保留音频", "0插件", "进阶"],
        "default_path": "presets/seedvr2-video-upscale.json",
        "default_category": "预设 · 超分精修",
        "model_variant_options": {
            "5.unet_name": SEEDVR2_MODEL_OPTIONS,
        },
        "api_graph": {
            "1": {
                "class_type": "LoadVideo",
                "inputs": {"file": "source_clip.mp4"},
                "_meta": {"title": "待超分视频（必填）"},
            },
            "13": {
                "class_type": "GetVideoComponents",
                "inputs": {"video": ["1", 0]},
                "_meta": {"title": "拆分视频帧、音频与帧率"},
            },
            "2": {
                "class_type": "ImageScaleBy",
                "inputs": {"image": ["13", 0], "upscale_method": "lanczos", "scale_by": 2.0},
                "_meta": {"title": "按倍率缩放"},
            },
            "3": {
                "class_type": "ImageScaleToMaxDimension",
                "inputs": {"image": ["13", 0], "upscale_method": "lanczos", "largest_size": 1920},
                "_meta": {"title": "按最长边锁定"},
            },
            "4": {
                "class_type": "SeedVR2Preprocess",
                "inputs": {"resized_images": ["3", 0]},
                "_meta": {"title": "SeedVR2 预处理"},
            },
            "5": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "seedvr2_3b_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
                "_meta": {"title": "SeedVR2 扩散模型"},
            },
            "6": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "seedvr2_ema_vae_fp16.safetensors"},
                "_meta": {"title": "SeedVR2 VAE"},
            },
            "7": {
                "class_type": "VAEEncodeTiled",
                "inputs": {
                    "pixels": ["4", 0],
                    "vae": ["6", 0],
                    "tile_size": 512,
                    "overlap": 128,
                    "temporal_size": 32,
                    "temporal_overlap": 8,
                },
                "_meta": {"title": "分块时序 VAE 编码"},
            },
            "8": {
                "class_type": "SeedVR2Conditioning",
                "inputs": {"model": ["5", 0], "vae_conditioning": ["7", 0]},
                "_meta": {"title": "SeedVR2 条件"},
            },
            "9": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["5", 0],
                    "seed": 42,
                    "steps": 1,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "positive": ["8", 0],
                    "negative": ["8", 1],
                    "latent_image": ["7", 0],
                    "denoise": 1.0,
                },
                "_meta": {"title": "SeedVR2 单步扩散修复"},
            },
            "10": {
                "class_type": "VAEDecodeTiled",
                "inputs": {
                    "samples": ["9", 0],
                    "vae": ["6", 0],
                    "tile_size": 512,
                    "overlap": 128,
                    "temporal_size": 32,
                    "temporal_overlap": 8,
                },
                "_meta": {"title": "分块时序 VAE 解码"},
            },
            "11": {
                "class_type": "SeedVR2PostProcessing",
                "inputs": {
                    "images": ["10", 0],
                    "original_resized_images": ["3", 0],
                    "color_correction_method": "lab",
                },
                "_meta": {"title": "SeedVR2 锁色后处理"},
            },
            "14": {
                "class_type": "CreateVideo",
                "inputs": {"images": ["11", 0], "fps": ["13", 2], "audio": ["13", 1]},
                "_meta": {"title": "合成高清视频（保留原音轨）"},
            },
            "15": {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["14", 0],
                    "filename_prefix": "video/SeedVR2_Video_Upscale",
                    "format": "auto",
                    "format.codec": "auto",
                },
                "_meta": {"title": "保存视频"},
            },
        },
    },
]

_PRESETS_BY_ID: dict[str, dict[str, Any]] = {spec["id"]: spec for spec in _PRESET_SPECS}


def _collect_graph_models(graph: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Scan an API prompt graph and return resolved known model entries in deterministic order."""
    seen: set[tuple[str, str]] = set()
    models: list[dict[str, Any]] = []
    for dep in deps.scan({"api_graph": dict(graph), "editable_graph": {}}):
        if dep.get("bypassed") or dep.get("status") == "manual_review":
            continue
        raw_cat = dep.get("model_type")
        ref = dep.get("reference")
        if not isinstance(ref, str) or not ref.strip():
            continue
        cat = _normalize_category(raw_cat) or str(raw_cat or "")
        key = (cat, ref.strip().lower())
        if key in seen:
            continue
        seen.add(key)
        known = lookup_known_model_source(cat, ref)
        if known:
            models.append(known)
        else:
            models.append({"category": cat, "name": ref.strip(), "url": None, "approx_gb": 0.0})
    return models


def get_preset(preset_id: str) -> dict[str, Any] | None:
    """Return a deep copy of a single built-in preset with its resolved model list."""
    if not isinstance(preset_id, str):
        return None
    spec = _PRESETS_BY_ID.get(preset_id.strip())
    if not spec:
        return None
    out = copy.deepcopy(spec)
    models = _collect_graph_models(out["api_graph"])
    out["models"] = models
    out["model_count"] = len(models)
    out["total_approx_gb"] = round(sum(float(m.get("approx_gb") or 0.0) for m in models), 2)
    out["node_count"] = len(out["api_graph"])
    return out


def list_presets(
    *,
    installed_by_preset_id: Mapping[str, dict[str, str]] | None = None,
    installed_paths: set[str] | None = None,
    installed_path_sources: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return UI-ready summaries of all built-in presets without embedding raw API graphs."""
    installed_map = installed_by_preset_id or {}
    path_set = {p.strip().lower() for p in (installed_paths or set()) if isinstance(p, str)}
    path_sources = {
        k.strip().lower(): v
        for k, v in (installed_path_sources or {}).items()
        if isinstance(k, str) and v in {"comfy", "warmup"}
    }
    items: list[dict[str, Any]] = []
    for spec in _PRESET_SPECS:
        models = _collect_graph_models(spec["api_graph"])
        installed_ref = installed_map.get(spec["id"])
        default_path_lower = spec["default_path"].lower()
        path_matched = default_path_lower in path_set or default_path_lower in path_sources
        is_installed = bool(installed_ref) or path_matched
        fallback_source = path_sources.get(default_path_lower) or ("comfy" if default_path_lower in path_set else None)
        items.append({
            "id": spec["id"],
            "tier": spec["tier"],
            "category": spec["category"],
            "category_label": spec["category_label"],
            "title": spec["title"],
            "subtitle": spec["subtitle"],
            "description": spec["description"],
            "recommended_gpu": spec["recommended_gpu"],
            "tags": list(spec.get("tags") or []),
            "default_path": spec["default_path"],
            "default_category": spec["default_category"],
            "node_count": len(spec["api_graph"]),
            "model_count": len(models),
            "total_approx_gb": round(sum(float(m.get("approx_gb") or 0.0) for m in models), 2),
            "models": [
                {
                    "category": m["category"],
                    "name": m["name"],
                    "label": m.get("label") or m["name"],
                    "approx_gb": m.get("approx_gb") or 0.0,
                    "url": m.get("url"),
                }
                for m in models
            ],
            "installed": is_installed,
            "installed_source": installed_ref.get("source") if installed_ref else fallback_source,
            "installed_path": installed_ref.get("path") if installed_ref else (spec["default_path"] if path_matched else None),
        })
    return items


def explicit_dependencies_for_graph(
    graph: Mapping[str, Any] | None,
    *,
    preset_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build verified explicit model dependencies for native_model_api.start() from a prompt graph.

    Matches every model file referenced by `graph` against the verified HF catalog so that
    first-time runs automatically download missing models straight from HuggingFace to Colab
    local storage even when the user's Google Drive model library is empty.
    """
    if not isinstance(graph, Mapping) or not graph:
        return []
    valid_dirs = deps.directories()
    seen: set[tuple[str, str]] = set()
    explicit: list[dict[str, Any]] = []
    for dep in deps.scan({"api_graph": dict(graph), "editable_graph": {}}):
        if dep.get("bypassed") or dep.get("status") == "manual_review":
            continue
        raw_cat = dep.get("model_type")
        ref = dep.get("reference")
        if not isinstance(ref, str) or not ref.strip():
            continue
        cat = _normalize_category(raw_cat)
        if not cat or cat not in valid_dirs:
            continue
        known = lookup_known_model_source(cat, ref)
        if not known or not known.get("url"):
            continue
        key = (cat, ref.strip().lower())
        if key in seen:
            continue
        seen.add(key)
        entry: dict[str, Any] = {
            "category": cat,
            "name": ref.strip(),
            "url": known["url"],
        }
        if known.get("sha256"):
            entry["sha256"] = known["sha256"]
        if known.get("size"):
            entry["size"] = int(known["size"])
        explicit.append(entry)
    return explicit


def enrich_dependency_sources(dependencies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fill missing source_hint/sha256/size on scanned workflow dependencies from verified preset catalog."""
    for dep in dependencies:
        if not isinstance(dep, dict):
            continue
        if dep.get("source_hint"):
            continue
        known = lookup_known_model_source(dep.get("model_type"), dep.get("reference"))
        if not known or not known.get("url"):
            continue
        dep["source_hint"] = known["url"]
        dep.setdefault("source_hint_via", "builtin_preset_catalog")
        if known.get("sha256") and not dep.get("expected_sha256"):
            dep["expected_sha256"] = known["sha256"]
        if known.get("size") and not dep.get("expected_size"):
            dep["expected_size"] = int(known["size"])
    return dependencies


def model_variant_options_for_graph(
    graph: Mapping[str, Any] | None,
    *,
    preset_id: str | None = None,
) -> dict[tuple[str, str], list[str]]:
    """Return curated dropdown choices keyed by (node_id, input_name) for known model loaders."""
    options: dict[tuple[str, str], list[str]] = {}
    if isinstance(preset_id, str) and preset_id.strip() in _PRESETS_BY_ID:
        raw_opts = _PRESETS_BY_ID[preset_id.strip()].get("model_variant_options") or {}
        for dotted, choices in raw_opts.items():
            if "." in dotted and isinstance(choices, list):
                nid, inp = dotted.split(".", 1)
                options[(nid, inp)] = list(choices)
    if isinstance(graph, Mapping):
        for nid, node in graph.items():
            if not isinstance(node, Mapping):
                continue
            cls = str(node.get("class_type") or "")
            inputs = node.get("inputs") or {}
            if cls == "UpscaleModelLoader" and isinstance(inputs.get("model_name"), str):
                options.setdefault((str(nid), "model_name"), list(UPSCALE_MODEL_OPTIONS))
            elif cls == "UNETLoader" and isinstance(inputs.get("unet_name"), str):
                if "seedvr2" in inputs["unet_name"].lower():
                    options.setdefault((str(nid), "unet_name"), list(SEEDVR2_MODEL_OPTIONS))
    return options
