"""Lightweight ComfyUI API prompt graph -> Native LiteGraph Canvas JSON converter.

Generates a clean, immediately loadable ComfyUI visual canvas JSON with:
- Accurate node inputs, outputs, typed links, and ordered `widgets_values`
  (including `control_after_generate` slots after `seed` / `noise_seed` widgets).
- Optional live `/object_info` precision, with built-in fallback schemas for
  common official ComfyUI core nodes so pure-core conversion works fully offline.
- Non-overlapping left-to-right column layout grouped into semantic pipeline stages
  (Models & LoRAs -> Prompts & Conditioning -> Sampling -> Decode & Output).
- Optional auto-generated `Note` info card summarizing base model, active LoRAs,
  resolution, and sampler settings.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_WIDGET_PRIMITIVES = frozenset({"COMBO", "INT", "FLOAT", "STRING", "BOOLEAN"})

# Built-in fallback schemas for common official ComfyUI core nodes:
# class_type -> {"inputs": [(name, type_str, is_widget, is_seed_control), ...], "outputs": [(name, type_str), ...]}
_BUILTIN_CORE_SCHEMAS: dict[str, dict[str, Any]] = {
    "CheckpointLoaderSimple": {
        "inputs": [("ckpt_name", "COMBO", True, False)],
        "outputs": [("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")],
    },
    "CheckpointLoader": {
        "inputs": [("config_name", "COMBO", True, False), ("ckpt_name", "COMBO", True, False)],
        "outputs": [("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")],
    },
    "UNETLoader": {
        "inputs": [("unet_name", "COMBO", True, False), ("weight_dtype", "COMBO", True, False)],
        "outputs": [("MODEL", "MODEL")],
    },
    "DiffusionModelLoader": {
        "inputs": [("unet_name", "COMBO", True, False), ("weight_dtype", "COMBO", True, False)],
        "outputs": [("MODEL", "MODEL")],
    },
    "CLIPLoader": {
        "inputs": [
            ("clip_name", "COMBO", True, False),
            ("type", "COMBO", True, False),
            ("device", "COMBO", True, False),
        ],
        "outputs": [("CLIP", "CLIP")],
    },
    "DualCLIPLoader": {
        "inputs": [
            ("clip_name1", "COMBO", True, False),
            ("clip_name2", "COMBO", True, False),
            ("type", "COMBO", True, False),
            ("device", "COMBO", True, False),
        ],
        "outputs": [("CLIP", "CLIP")],
    },
    "TripleCLIPLoader": {
        "inputs": [
            ("clip_name1", "COMBO", True, False),
            ("clip_name2", "COMBO", True, False),
            ("clip_name3", "COMBO", True, False),
        ],
        "outputs": [("CLIP", "CLIP")],
    },
    "QuadrupleCLIPLoader": {
        "inputs": [
            ("clip_name1", "COMBO", True, False),
            ("clip_name2", "COMBO", True, False),
            ("clip_name3", "COMBO", True, False),
            ("clip_name4", "COMBO", True, False),
        ],
        "outputs": [("CLIP", "CLIP")],
    },
    "VAELoader": {
        "inputs": [("vae_name", "COMBO", True, False)],
        "outputs": [("VAE", "VAE")],
    },
    "LoraLoader": {
        "inputs": [
            ("model", "MODEL", False, False),
            ("clip", "CLIP", False, False),
            ("lora_name", "COMBO", True, False),
            ("strength_model", "FLOAT", True, False),
            ("strength_clip", "FLOAT", True, False),
        ],
        "outputs": [("MODEL", "MODEL"), ("CLIP", "CLIP")],
    },
    "LoraLoaderModelOnly": {
        "inputs": [
            ("model", "MODEL", False, False),
            ("lora_name", "COMBO", True, False),
            ("strength_model", "FLOAT", True, False),
        ],
        "outputs": [("MODEL", "MODEL")],
    },
    "CLIPSetLastLayer": {
        "inputs": [("clip", "CLIP", False, False), ("stop_at_clip_layer", "INT", True, False)],
        "outputs": [("CLIP", "CLIP")],
    },
    "ModelSamplingDiscrete": {
        "inputs": [
            ("model", "MODEL", False, False),
            ("sampling", "COMBO", True, False),
            ("zsnr", "BOOLEAN", True, False),
        ],
        "outputs": [("MODEL", "MODEL")],
    },
    "ModelSamplingSD3": {
        "inputs": [("model", "MODEL", False, False), ("shift", "FLOAT", True, False)],
        "outputs": [("MODEL", "MODEL")],
    },
    "ModelSamplingAuraFlow": {
        "inputs": [("model", "MODEL", False, False), ("shift", "FLOAT", True, False)],
        "outputs": [("MODEL", "MODEL")],
    },
    "ModelSamplingFlux": {
        "inputs": [
            ("model", "MODEL", False, False),
            ("max_shift", "FLOAT", True, False),
            ("base_shift", "FLOAT", True, False),
            ("width", "INT", True, False),
            ("height", "INT", True, False),
        ],
        "outputs": [("MODEL", "MODEL")],
    },
    "CFGNorm": {
        "inputs": [("model", "MODEL", False, False), ("strength", "FLOAT", True, False)],
        "outputs": [("MODEL", "MODEL")],
    },
    "CLIPTextEncode": {
        "inputs": [("clip", "CLIP", False, False), ("text", "STRING", True, False)],
        "outputs": [("CONDITIONING", "CONDITIONING")],
    },
    "CLIPTextEncodeFlux": {
        "inputs": [
            ("clip", "CLIP", False, False),
            ("clip_l", "STRING", True, False),
            ("t5xxl", "STRING", True, False),
            ("guidance", "FLOAT", True, False),
        ],
        "outputs": [("CONDITIONING", "CONDITIONING")],
    },
    "CLIPTextEncodeSDXL": {
        "inputs": [
            ("clip", "CLIP", False, False),
            ("width", "INT", True, False),
            ("height", "INT", True, False),
            ("crop_w", "INT", True, False),
            ("crop_h", "INT", True, False),
            ("target_width", "INT", True, False),
            ("target_height", "INT", True, False),
            ("text_g", "STRING", True, False),
            ("text_l", "STRING", True, False),
        ],
        "outputs": [("CONDITIONING", "CONDITIONING")],
    },
    "FluxGuidance": {
        "inputs": [("conditioning", "CONDITIONING", False, False), ("guidance", "FLOAT", True, False)],
        "outputs": [("CONDITIONING", "CONDITIONING")],
    },
    "ConditioningZeroOut": {
        "inputs": [("conditioning", "CONDITIONING", False, False)],
        "outputs": [("CONDITIONING", "CONDITIONING")],
    },
    "ConditioningCombine": {
        "inputs": [
            ("conditioning_1", "CONDITIONING", False, False),
            ("conditioning_2", "CONDITIONING", False, False),
        ],
        "outputs": [("CONDITIONING", "CONDITIONING")],
    },
    "ConditioningConcat": {
        "inputs": [
            ("conditioning_to", "CONDITIONING", False, False),
            ("conditioning_from", "CONDITIONING", False, False),
        ],
        "outputs": [("CONDITIONING", "CONDITIONING")],
    },
    "ConditioningAverage": {
        "inputs": [
            ("conditioning_to", "CONDITIONING", False, False),
            ("conditioning_from", "CONDITIONING", False, False),
            ("conditioning_to_strength", "FLOAT", True, False),
        ],
        "outputs": [("CONDITIONING", "CONDITIONING")],
    },
    "EmptyLatentImage": {
        "inputs": [
            ("width", "INT", True, False),
            ("height", "INT", True, False),
            ("batch_size", "INT", True, False),
        ],
        "outputs": [("LATENT", "LATENT")],
    },
    "EmptySD3LatentImage": {
        "inputs": [
            ("width", "INT", True, False),
            ("height", "INT", True, False),
            ("batch_size", "INT", True, False),
        ],
        "outputs": [("LATENT", "LATENT")],
    },
    "EmptyFlux2LatentImage": {
        "inputs": [
            ("width", "INT", True, False),
            ("height", "INT", True, False),
            ("batch_size", "INT", True, False),
        ],
        "outputs": [("LATENT", "LATENT")],
    },
    "EmptyHunyuanLatentVideo": {
        "inputs": [
            ("width", "INT", True, False),
            ("height", "INT", True, False),
            ("length", "INT", True, False),
            ("batch_size", "INT", True, False),
        ],
        "outputs": [("LATENT", "LATENT")],
    },
    "LoadImage": {
        "inputs": [("image", "COMBO", True, False)],
        "outputs": [("IMAGE", "IMAGE"), ("MASK", "MASK")],
    },
    "VAEEncode": {
        "inputs": [("pixels", "IMAGE", False, False), ("vae", "VAE", False, False)],
        "outputs": [("LATENT", "LATENT")],
    },
    "VAEDecode": {
        "inputs": [("samples", "LATENT", False, False), ("vae", "VAE", False, False)],
        "outputs": [("IMAGE", "IMAGE")],
    },
    "KSampler": {
        "inputs": [
            ("model", "MODEL", False, False),
            ("positive", "CONDITIONING", False, False),
            ("negative", "CONDITIONING", False, False),
            ("latent_image", "LATENT", False, False),
            ("seed", "INT", True, True),
            ("steps", "INT", True, False),
            ("cfg", "FLOAT", True, False),
            ("sampler_name", "COMBO", True, False),
            ("scheduler", "COMBO", True, False),
            ("denoise", "FLOAT", True, False),
        ],
        "outputs": [("LATENT", "LATENT")],
    },
    "KSamplerAdvanced": {
        "inputs": [
            ("model", "MODEL", False, False),
            ("positive", "CONDITIONING", False, False),
            ("negative", "CONDITIONING", False, False),
            ("latent_image", "LATENT", False, False),
            ("add_noise", "COMBO", True, False),
            ("noise_seed", "INT", True, True),
            ("steps", "INT", True, False),
            ("cfg", "FLOAT", True, False),
            ("sampler_name", "COMBO", True, False),
            ("scheduler", "COMBO", True, False),
            ("start_at_step", "INT", True, False),
            ("end_at_step", "INT", True, False),
            ("return_with_leftover_noise", "COMBO", True, False),
        ],
        "outputs": [("LATENT", "LATENT")],
    },
    "RandomNoise": {
        "inputs": [("noise_seed", "INT", True, True)],
        "outputs": [("NOISE", "NOISE")],
    },
    "KSamplerSelect": {
        "inputs": [("sampler_name", "COMBO", True, False)],
        "outputs": [("SAMPLER", "SAMPLER")],
    },
    "BasicScheduler": {
        "inputs": [
            ("model", "MODEL", False, False),
            ("scheduler", "COMBO", True, False),
            ("steps", "INT", True, False),
            ("denoise", "FLOAT", True, False),
        ],
        "outputs": [("SIGMAS", "SIGMAS")],
    },
    "BasicGuider": {
        "inputs": [("model", "MODEL", False, False), ("conditioning", "CONDITIONING", False, False)],
        "outputs": [("GUIDER", "GUIDER")],
    },
    "CFGGuider": {
        "inputs": [
            ("model", "MODEL", False, False),
            ("positive", "CONDITIONING", False, False),
            ("negative", "CONDITIONING", False, False),
            ("cfg", "FLOAT", True, False),
        ],
        "outputs": [("GUIDER", "GUIDER")],
    },
    "SamplerCustom": {
        "inputs": [
            ("model", "MODEL", False, False),
            ("positive", "CONDITIONING", False, False),
            ("negative", "CONDITIONING", False, False),
            ("sampler", "SAMPLER", False, False),
            ("sigmas", "SIGMAS", False, False),
            ("latent_image", "LATENT", False, False),
            ("add_noise", "BOOLEAN", True, False),
            ("noise_seed", "INT", True, True),
            ("cfg", "FLOAT", True, False),
        ],
        "outputs": [("output", "LATENT"), ("denoised_output", "LATENT")],
    },
    "SamplerCustomAdvanced": {
        "inputs": [
            ("noise", "NOISE", False, False),
            ("guider", "GUIDER", False, False),
            ("sampler", "SAMPLER", False, False),
            ("sigmas", "SIGMAS", False, False),
            ("latent_image", "LATENT", False, False),
        ],
        "outputs": [("output", "LATENT"), ("denoised_output", "LATENT")],
    },
    "SaveImage": {
        "inputs": [("images", "IMAGE", False, False), ("filename_prefix", "STRING", True, False)],
        "outputs": [],
    },
    "PreviewImage": {
        "inputs": [("images", "IMAGE", False, False)],
        "outputs": [],
    },
    "UpscaleModelLoader": {
        "inputs": [("model_name", "COMBO", True, False)],
        "outputs": [("UPSCALE_MODEL", "UPSCALE_MODEL")],
    },
    "ImageUpscaleWithModel": {
        "inputs": [("upscale_model", "UPSCALE_MODEL", False, False), ("image", "IMAGE", False, False)],
        "outputs": [("IMAGE", "IMAGE")],
    },
    "ImageScale": {
        "inputs": [
            ("image", "IMAGE", False, False),
            ("upscale_method", "COMBO", True, False),
            ("width", "INT", True, False),
            ("height", "INT", True, False),
            ("crop", "COMBO", True, False),
        ],
        "outputs": [("IMAGE", "IMAGE")],
    },
    "ImageScaleBy": {
        "inputs": [
            ("image", "IMAGE", False, False),
            ("upscale_method", "COMBO", True, False),
            ("scale_by", "FLOAT", True, False),
        ],
        "outputs": [("IMAGE", "IMAGE")],
    },
    "ControlNetLoader": {
        "inputs": [("control_net_name", "COMBO", True, False)],
        "outputs": [("CONTROL_NET", "CONTROL_NET")],
    },
    "ControlNetApplyAdvanced": {
        "inputs": [
            ("positive", "CONDITIONING", False, False),
            ("negative", "CONDITIONING", False, False),
            ("control_net", "CONTROL_NET", False, False),
            ("image", "IMAGE", False, False),
            ("vae", "VAE", False, False),
            ("strength", "FLOAT", True, False),
            ("start_percent", "FLOAT", True, False),
            ("end_percent", "FLOAT", True, False),
        ],
        "outputs": [("positive", "CONDITIONING"), ("negative", "CONDITIONING")],
    },
    "PrimitiveString": {
        "inputs": [("value", "STRING", True, False)],
        "outputs": [("STRING", "STRING")],
    },
    "PrimitiveStringMultiline": {
        "inputs": [("value", "STRING", True, False)],
        "outputs": [("STRING", "STRING")],
    },
    "PrimitiveInt": {
        "inputs": [("value", "INT", True, False)],
        "outputs": [("INT", "INT")],
    },
    "PrimitiveFloat": {
        "inputs": [("value", "FLOAT", True, False)],
        "outputs": [("FLOAT", "FLOAT")],
    },
    "StringConcatenate": {
        "inputs": [
            ("string_a", "STRING", True, False),
            ("string_b", "STRING", True, False),
            ("delimiter", "STRING", True, False),
        ],
        "outputs": [("STRING", "STRING")],
    },
    "Note": {
        "inputs": [("text", "STRING", True, False)],
        "outputs": [],
    },
}

_STAGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("models", "1. 模型与 LoRA 加载", "#3f789e"),
    ("conditioning", "2. 提示词与条件", "#2a7a4b"),
    ("sampling", "3. 画布与采样", "#8a6d3b"),
    ("output", "4. 解码与输出", "#6b4c8a"),
)


def _is_link(val: Any) -> bool:
    return (
        isinstance(val, list)
        and len(val) == 2
        and isinstance(val[0], (str, int))
        and isinstance(val[1], int)
        and not isinstance(val[1], bool)
    )


def _unwrap_api_graph(raw: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, Mapping):
        raise ValueError("API 工作流必须是 JSON 对象")
    cand = raw.get("api_graph") if isinstance(raw.get("api_graph"), Mapping) else (
        raw.get("prompt") if isinstance(raw.get("prompt"), Mapping) else raw
    )
    if not isinstance(cand, Mapping) or not cand:
        raise ValueError("API 工作流不能为空")
    out: dict[str, dict[str, Any]] = {}
    for nid, node in cand.items():
        if not isinstance(node, Mapping) or not isinstance(node.get("class_type"), str):
            raise ValueError(f"节点 {nid!r} 不是有效的 ComfyUI API 格式（缺少 class_type）")
        inputs = node.get("inputs")
        if inputs is not None and not isinstance(inputs, Mapping):
            raise ValueError(f"节点 {nid!r} 的 inputs 必须是对象")
        out[str(nid)] = copy.deepcopy(dict(node))
    return out


def _schema_from_object_info(cls: str, object_info: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(object_info, Mapping) or cls not in object_info:
        return None
    spec = object_info.get(cls)
    if not isinstance(spec, Mapping):
        return None
    inp_root = spec.get("input") if isinstance(spec.get("input"), Mapping) else {}
    inp_order_root = spec.get("input_order") if isinstance(spec.get("input_order"), Mapping) else {}
    inputs: list[tuple[str, str, bool, bool, Any]] = []
    autogrow_specs: dict[str, dict[str, Any]] = {}
    for section in ("required", "optional"):
        entries = inp_root.get(section)
        if not isinstance(entries, Mapping):
            continue
        raw_order = inp_order_root.get(section)
        if isinstance(raw_order, (list, tuple)):
            ordered_names: list[str] = []
            seen_names: set[str] = set()
            for item in raw_order:
                if isinstance(item, str) and item in entries and item not in seen_names:
                    ordered_names.append(item)
                    seen_names.add(item)
            for k in entries.keys():
                ks = str(k)
                if ks not in seen_names:
                    ordered_names.append(ks)
                    seen_names.add(ks)
        else:
            ordered_names = [str(k) for k in entries.keys()]
        for name in ordered_names:
            raw_def = entries.get(name)
            if not isinstance(raw_def, (list, tuple)) or not raw_def:
                continue
            kind = raw_def[0]
            meta = raw_def[1] if len(raw_def) > 1 and isinstance(raw_def[1], Mapping) else {}
            if kind == "COMFY_AUTOGROW_V3" and isinstance(meta.get("template"), Mapping):
                tmpl = meta["template"]
                tmpl_input = tmpl.get("input")
                tmpl_meta: Mapping[str, Any] = {}
                tmpl_is_widget = False
                tmpl_is_seed_control = False
                tmpl_default: Any = None
                if isinstance(tmpl_input, (list, tuple)) and tmpl_input:
                    t_kind = tmpl_input[0]
                    tmpl_meta = tmpl_input[1] if len(tmpl_input) > 1 and isinstance(tmpl_input[1], Mapping) else {}
                    t_force_input = bool(tmpl_meta.get("forceInput"))
                    if isinstance(t_kind, (list, tuple)):
                        slot_type = "COMBO"
                        tmpl_is_widget = not t_force_input
                    elif isinstance(t_kind, str):
                        slot_type = t_kind
                        tmpl_is_widget = (not t_force_input) and (t_kind in _WIDGET_PRIMITIVES)
                    else:
                        slot_type = "*"
                        tmpl_is_widget = False
                    if "default" in tmpl_meta:
                        tmpl_default = copy.deepcopy(tmpl_meta["default"])
                    elif isinstance(t_kind, (list, tuple)) and len(t_kind) > 0:
                        tmpl_default = copy.deepcopy(t_kind[0])
                    elif t_kind == "COMBO" and isinstance(tmpl_meta.get("options"), (list, tuple)) and len(tmpl_meta["options"]) > 0:
                        tmpl_default = copy.deepcopy(tmpl_meta["options"][0])
                    tmpl_is_seed_control = bool(
                        tmpl_is_widget and slot_type == "INT" and tmpl_meta.get("control_after_generate")
                    )
                elif isinstance(tmpl_input, str) and tmpl_input.strip():
                    slot_type = tmpl_input.strip()
                    tmpl_is_widget = slot_type in _WIDGET_PRIMITIVES
                else:
                    slot_type = "*"
                prefix = str(tmpl.get("prefix") or name)
                raw_names = tmpl.get("names")
                fixed_names = [str(n) for n in raw_names if isinstance(n, str) and n.strip()] if isinstance(raw_names, list) else None
                min_slots = int(tmpl.get("min") if isinstance(tmpl.get("min"), int) and not isinstance(tmpl.get("min"), bool) else 1)
                max_slots = int(tmpl.get("max") if isinstance(tmpl.get("max"), int) and not isinstance(tmpl.get("max"), bool) else 64)
                autogrow_specs[str(name)] = {
                    "group": str(name),
                    "prefix": prefix,
                    "names": fixed_names,
                    "min": max(0, min_slots),
                    "max": max(1, max_slots),
                    "slot_type": slot_type,
                    "is_widget": tmpl_is_widget,
                    "is_seed_control": tmpl_is_seed_control,
                    "default": tmpl_default,
                }
                inputs.append((str(name), "COMFY_AUTOGROW_V3", False, False, None))
                continue
            force_input = bool(meta.get("forceInput"))
            if isinstance(kind, (list, tuple)):
                type_str = "COMBO"
                is_widget = not force_input
            elif isinstance(kind, str):
                type_str = kind
                is_widget = (not force_input) and (kind in _WIDGET_PRIMITIVES)
            else:
                type_str = "*"
                is_widget = False
            is_seed_control = bool(
                is_widget
                and type_str == "INT"
                and (meta.get("control_after_generate") or name in {"seed", "noise_seed"})
            )
            if "default" in meta:
                default_val = copy.deepcopy(meta["default"])
            elif isinstance(kind, (list, tuple)) and len(kind) > 0:
                default_val = copy.deepcopy(kind[0])
            elif kind == "COMBO" and isinstance(meta.get("options"), (list, tuple)) and len(meta["options"]) > 0:
                default_val = copy.deepcopy(meta["options"][0])
            else:
                default_val = None
            inputs.append((str(name), type_str, is_widget, is_seed_control, default_val))

    raw_outputs = spec.get("output") if isinstance(spec.get("output"), list) else []
    raw_out_names = spec.get("output_name") if isinstance(spec.get("output_name"), list) else []
    outputs: list[tuple[str, str]] = []
    for idx, out_type in enumerate(raw_outputs):
        type_str = str(out_type) if isinstance(out_type, str) else "*"
        out_name = (
            str(raw_out_names[idx])
            if idx < len(raw_out_names) and isinstance(raw_out_names[idx], str) and raw_out_names[idx].strip()
            else type_str
        )
        outputs.append((out_name, type_str))
    return {"inputs": inputs, "outputs": outputs, "autogrow": autogrow_specs}


def _classify_stage(cls: str) -> str:
    low = cls.lower()
    if any(
        tok in low
        for tok in (
            "checkpoint",
            "unet",
            "diffusionmodel",
            "cliploader",
            "dualclip",
            "tripleclip",
            "quadrupleclip",
            "vaeloader",
            "lora",
            "controlnetloader",
            "upscalemodelloader",
            "modelsampling",
            "clipsetlastlayer",
            "cfgnorm",
            "auraflow",
            "patch",
        )
    ):
        return "models"
    if any(
        tok in low
        for tok in (
            "cliptextencode",
            "textencode",
            "conditioning",
            "fluxguidance",
            "primitivestring",
            "stringconcatenate",
            "loadimage",
            "vaeencode",
            "controlnetapply",
            "prompt",
        )
    ):
        return "conditioning"
    if any(
        tok in low
        for tok in (
            "vaedecode",
            "saveimage",
            "previewimage",
            "savevideo",
            "saveanimated",
            "imageupscale",
            "imagescale",
            "imagesaver",
            "image saver",
            "vhs_videocombine",
        )
    ):
        return "output"
    return "sampling"


def _estimate_node_size(cls: str, input_count: int, output_count: int, widget_values: list[Any]) -> list[int]:
    low = cls.lower()
    if "cliptextencode" in low or "primitivestringmultiline" in low:
        return [380, 180]
    if "saveimage" in low or "previewimage" in low:
        return [320, 270]
    if "loadimage" in low:
        return [315, 290]
    if "ksampler" in low or "samplercustom" in low:
        return [315, max(240, 70 + 26 * len(widget_values))]
    width = 315 if any(isinstance(v, str) and len(v) > 26 for v in widget_values) else 280
    rows = max(input_count, output_count) + len(widget_values)
    height = max(86, min(320, 54 + rows * 26))
    return [width, height]


def _topological_order(graph: Mapping[str, Mapping[str, Any]]) -> list[str]:
    deps_map: dict[str, set[str]] = {nid: set() for nid in graph}
    children: dict[str, set[str]] = {nid: set() for nid in graph}
    for nid, node in graph.items():
        for val in (node.get("inputs") or {}).values():
            if _is_link(val):
                src = str(val[0])
                if src in graph and src != nid:
                    deps_map[nid].add(src)
                    children[src].add(nid)

    def _sort_key(nid: str) -> tuple[int, str]:
        return (int(nid), nid) if nid.isdigit() else (10**9, nid)

    in_deg = {nid: len(srcs) for nid, srcs in deps_map.items()}
    ready = sorted((nid for nid, deg in in_deg.items() if deg == 0), key=_sort_key)
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in sorted(children[cur], key=_sort_key):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=_sort_key)
    if len(order) < len(graph):
        for nid in sorted(graph.keys(), key=_sort_key):
            if nid not in order:
                order.append(nid)
    return order


def _build_default_note_text(graph: Mapping[str, Mapping[str, Any]], *, title: str | None = None) -> str:
    models: list[str] = []
    loras: list[str] = []
    sampler_bits: list[str] = []
    dims: list[str] = []
    for node in graph.values():
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") or {}
        for field in ("ckpt_name", "unet_name", "vae_name", "clip_name", "clip_name1", "clip_name2"):
            val = inputs.get(field)
            if isinstance(val, str) and val.strip():
                models.append(f"{field}: {Path(val.replace(chr(92), '/')).name}")
        if "lora" in cls.lower():
            lname = inputs.get("lora_name")
            if isinstance(lname, str) and lname.strip():
                sm = inputs.get("strength_model")
                strength_part = f" (w={sm})" if isinstance(sm, (int, float)) and not isinstance(sm, bool) else ""
                loras.append(f"{Path(lname.replace(chr(92), '/')).name}{strength_part}")
        if "emptylatent" in cls.lower() or "emptysd3" in cls.lower() or "emptyflux" in cls.lower():
            w, h = inputs.get("width"), inputs.get("height")
            if isinstance(w, int) and isinstance(h, int):
                dims.append(f"{w}x{h}")
        if "ksampler" in cls.lower():
            bits = []
            if inputs.get("steps") is not None:
                bits.append(f"steps={inputs['steps']}")
            if inputs.get("cfg") is not None:
                bits.append(f"cfg={inputs['cfg']}")
            if isinstance(inputs.get("sampler_name"), str):
                bits.append(inputs["sampler_name"])
            if isinstance(inputs.get("scheduler"), str):
                bits.append(inputs["scheduler"])
            if bits:
                sampler_bits.append(" / ".join(bits))
    lines: list[str] = [title.strip() if title and title.strip() else "ComfyUI Native Workflow"]
    lines.append(f"Nodes: {len(graph)}")
    if dims:
        lines.append("Resolution: " + ", ".join(dict.fromkeys(dims)))
    if sampler_bits:
        lines.append("Sampler: " + " | ".join(dict.fromkeys(sampler_bits)))
    if models:
        lines.append("Models:\n  - " + "\n  - ".join(dict.fromkeys(models)))
    if loras:
        lines.append("LoRAs:\n  - " + "\n  - ".join(dict.fromkeys(loras)))
    return "\n".join(lines)


def api_graph_to_canvas(
    api_graph: Mapping[str, Any],
    *,
    object_info: Mapping[str, Any] | None = None,
    title: str | None = None,
    note_text: str | None = None,
    include_note: bool = True,
    include_groups: bool = True,
    seed_control: str = "fixed",
) -> dict[str, Any]:
    """Convert a ComfyUI API prompt graph into a grouped Native ComfyUI LiteGraph canvas JSON.

    Returns ``{"canvas": <LiteGraph dict>, "summary": <conversion stats>}``.
    """
    graph = _unwrap_api_graph(api_graph)
    if seed_control not in {"fixed", "randomize", "increment", "decrement"}:
        seed_control = "fixed"

    # 1. Assign deterministic positive integer LiteGraph node IDs.
    id_map: dict[str, int] = {}
    used_ids: set[int] = set()
    for raw_id in graph:
        if raw_id.isdigit() and int(raw_id) > 0 and int(raw_id) not in used_ids:
            nid_int = int(raw_id)
            id_map[raw_id] = nid_int
            used_ids.add(nid_int)
    next_id = max(used_ids, default=0) + 1
    for raw_id in sorted(graph.keys()):
        if raw_id not in id_map:
            id_map[raw_id] = next_id
            used_ids.add(next_id)
            next_id += 1

    # 2. Resolve schema per node class (object_info > builtin > inferred).
    used_obj_info: set[str] = set()
    used_builtin: set[str] = set()
    unknown_classes: set[str] = set()

    # Collect maximum referenced output slot index per node for unknown-node fallback.
    max_out_slot: dict[str, int] = {}
    for node in graph.values():
        for val in (node.get("inputs") or {}).values():
            if _is_link(val):
                src = str(val[0])
                slot = int(val[1])
                max_out_slot[src] = max(max_out_slot.get(src, -1), slot)

    node_schemas: dict[str, dict[str, Any]] = {}
    for raw_id, node in graph.items():
        cls = str(node["class_type"])
        schema = _schema_from_object_info(cls, object_info)
        if schema is not None:
            used_obj_info.add(cls)
        elif cls in _BUILTIN_CORE_SCHEMAS:
            schema = _BUILTIN_CORE_SCHEMAS[cls]
            used_builtin.add(cls)
        else:
            unknown_classes.add(cls)
            raw_inputs = node.get("inputs") or {}
            inferred_inputs: list[tuple[str, str, bool, bool]] = []
            for k, v in raw_inputs.items():
                if _is_link(v):
                    inferred_inputs.append((str(k), "*", False, False))
                else:
                    is_seed = isinstance(v, int) and not isinstance(v, bool) and str(k) in {"seed", "noise_seed"}
                    inferred_inputs.append((str(k), "*", True, is_seed))
            out_cnt = max_out_slot.get(raw_id, -1) + 1
            inferred_outputs = [(f"out_{i}", "*") for i in range(out_cnt)]
            schema = {"inputs": inferred_inputs, "outputs": inferred_outputs}
        node_schemas[raw_id] = schema

    # 3. Build LiteGraph links and node input/output slots.
    topo_order = _topological_order(graph)
    order_index = {raw_id: idx for idx, raw_id in enumerate(topo_order)}

    links: list[list[Any]] = []
    next_link_id = 1
    out_slot_links: dict[tuple[str, int], list[int]] = {}
    node_inputs_built: dict[str, list[dict[str, Any]]] = {}
    node_widgets_built: dict[str, list[Any]] = {}

    for raw_id in topo_order:
        node = graph[raw_id]
        raw_inputs = node.get("inputs") or {}
        schema = node_schemas[raw_id]
        autogrow_map: dict[str, dict[str, Any]] = schema.get("autogrow") or {}
        schema_input_names = {entry[0] for entry in schema["inputs"]}

        built_inputs: list[dict[str, Any]] = []
        widgets_values: list[Any] = []

        # Process inputs in schema order first, expanding COMFY_AUTOGROW_V3 slots cleanly.
        ordered_specs: list[tuple[str, str, bool, bool, Any, dict[str, Any] | None]] = []
        for entry in schema["inputs"]:
            ename = str(entry[0])
            etype = str(entry[1])
            if etype == "COMFY_AUTOGROW_V3" and ename in autogrow_map:
                ag = autogrow_map[ename]
                slot_type = str(ag.get("slot_type") or "*")
                slot_is_widget = bool(ag.get("is_widget"))
                slot_is_seed = bool(ag.get("is_seed_control"))
                slot_default = ag.get("default")
                fixed_names = ag.get("names")
                if isinstance(fixed_names, list) and fixed_names:
                    labels = list(fixed_names)
                else:
                    prefix = str(ag.get("prefix") or ename)
                    min_cnt = max(1, int(ag.get("min") or 0))
                    max_cnt = max(min_cnt, int(ag.get("max") or 64))
                    highest_idx = -1
                    key_prefix = f"{ename}.{prefix}"
                    for rk in raw_inputs:
                        if isinstance(rk, str) and rk.startswith(key_prefix):
                            suffix = rk[len(key_prefix):]
                            if suffix.isdigit():
                                highest_idx = max(highest_idx, int(suffix))
                    slot_count = min(max_cnt, max(min_cnt, highest_idx + 2 if highest_idx >= 0 else min_cnt))
                    labels = [f"{prefix}{i}" for i in range(slot_count)]
                for lbl in labels:
                    full_name = f"{ename}.{lbl}"
                    schema_input_names.add(full_name)
                    ordered_specs.append(
                        (
                            full_name,
                            slot_type,
                            slot_is_widget,
                            slot_is_seed,
                            copy.deepcopy(slot_default),
                            {"label": lbl, "shape": 7},
                        )
                    )
                continue
            ordered_specs.append(
                (
                    ename,
                    etype,
                    bool(entry[2]),
                    bool(entry[3]),
                    entry[4] if len(entry) >= 5 else None,
                    None,
                )
            )
        for extra_k, extra_v in raw_inputs.items():
            if extra_k not in schema_input_names:
                ordered_specs.append((str(extra_k), "*", not _is_link(extra_v), False, None, None))

        last_present_widget_idx = -1
        for idx, (spec_name, _spec_type, spec_is_widget, _spec_is_seed, _spec_default, _spec_extra) in enumerate(ordered_specs):
            if spec_is_widget and spec_name in raw_inputs:
                last_present_widget_idx = idx

        for idx, (name, type_str, is_widget, is_seed_control, default_val, slot_extra) in enumerate(ordered_specs):
            has_val = name in raw_inputs
            val = raw_inputs.get(name)
            if has_val and _is_link(val):
                src_raw = str(val[0])
                src_slot = int(val[1])
                if src_raw in id_map:
                    src_outputs = node_schemas[src_raw]["outputs"]
                    src_type = src_outputs[src_slot][1] if 0 <= src_slot < len(src_outputs) else type_str
                    link_type = src_type if src_type != "*" else type_str
                    link_id = next_link_id
                    next_link_id += 1
                    target_slot_idx = len(built_inputs)
                    links.append([link_id, id_map[src_raw], src_slot, id_map[raw_id], target_slot_idx, link_type])
                    out_slot_links.setdefault((src_raw, src_slot), []).append(link_id)
                    slot_obj: dict[str, Any] = {"name": name, "type": link_type, "link": link_id}
                    if slot_extra:
                        slot_obj.update(slot_extra)
                    if is_widget:
                        slot_obj["widget"] = {"name": name}
                        # Keep placeholder widget value slot aligned for converted widgets.
                        widgets_values.append(None)
                        if is_seed_control:
                            widgets_values.append(seed_control)
                    built_inputs.append(slot_obj)
                    continue
                # Dangling link (source node missing from graph): never push raw [src_id, slot] into widgets_values.
                slot_obj = {"name": name, "type": type_str, "link": None}
                if slot_extra:
                    slot_obj.update(slot_extra)
                if is_widget:
                    slot_obj["widget"] = {"name": name}
                    widgets_values.append(copy.deepcopy(default_val))
                    if is_seed_control:
                        widgets_values.append(seed_control)
                built_inputs.append(slot_obj)
                continue
            if is_widget:
                if has_val:
                    widgets_values.append(copy.deepcopy(val))
                    if is_seed_control:
                        widgets_values.append(seed_control)
                elif idx < last_present_widget_idx:
                    # Pad omitted optional widget with its default so later widgets keep exact positional indices.
                    widgets_values.append(copy.deepcopy(default_val))
                    if is_seed_control:
                        widgets_values.append(seed_control)
            else:
                # Unconnected link slot (e.g. optional link input or COMFY_AUTOGROW_V3 slot)
                slot_obj = {"name": name, "type": type_str, "link": None}
                if slot_extra:
                    slot_obj.update(slot_extra)
                built_inputs.append(slot_obj)

        node_inputs_built[raw_id] = built_inputs
        node_widgets_built[raw_id] = widgets_values

    # 4. Layout nodes cleanly by semantic stage column (left -> right).
    stage_buckets: dict[str, list[str]] = {stage_key: [] for stage_key, _, _ in _STAGE_SPECS}
    for raw_id in topo_order:
        cls = str(graph[raw_id]["class_type"])
        stage_buckets[_classify_stage(cls)].append(raw_id)

    # Estimate sizes first so layout has exact non-overlapping bounding boxes.
    node_sizes: dict[str, list[int]] = {}
    for raw_id in topo_order:
        cls = str(graph[raw_id]["class_type"])
        out_cnt = max(len(node_schemas[raw_id]["outputs"]), max_out_slot.get(raw_id, -1) + 1)
        node_sizes[raw_id] = _estimate_node_size(
            cls,
            len(node_inputs_built[raw_id]),
            out_cnt,
            node_widgets_built[raw_id],
        )

    col_gap = 120
    row_gap = 56
    start_x = 80
    start_y = 120

    note_node: dict[str, Any] | None = None
    if include_note:
        note_id = max(used_ids, default=0) + 1
        used_ids.add(note_id)
        text = note_text.strip() if isinstance(note_text, str) and note_text.strip() else _build_default_note_text(graph, title=title)
        note_lines = max(4, min(18, text.count("\n") + 2))
        note_w, note_h = 340, max(160, 48 + note_lines * 22)
        note_node = {
            "id": note_id,
            "type": "Note",
            "pos": [start_x, start_y],
            "size": [note_w, note_h],
            "flags": {},
            "order": 0,
            "mode": 0,
            "inputs": [],
            "outputs": [],
            "title": (title.strip() if isinstance(title, str) and title.strip() else "工作流说明"),
            "properties": {"text": ""},
            "widgets_values": [text],
            "color": "#232",
            "bgcolor": "#353",
        }
        start_x += note_w + col_gap

    node_positions: dict[str, list[int]] = {}
    groups: list[dict[str, Any]] = []
    cur_x = start_x
    group_id = 1

    for stage_key, group_title, group_color in _STAGE_SPECS:
        bucket = stage_buckets[stage_key]
        if not bucket:
            continue
        cur_y = start_y
        min_x = cur_x
        min_y = cur_y
        max_x = cur_x
        max_y = cur_y
        for nid in bucket:
            w, h = node_sizes[nid]
            node_positions[nid] = [cur_x, cur_y]
            max_x = max(max_x, cur_x + w)
            max_y = max(max_y, cur_y + h)
            cur_y += h + row_gap
        if include_groups:
            groups.append(
                {
                    "id": group_id,
                    "title": group_title,
                    "bounding": [min_x - 30, min_y - 60, (max_x - min_x) + 60, (max_y - min_y) + 90],
                    "color": group_color,
                    "font_size": 24,
                    "flags": {},
                }
            )
            group_id += 1
        cur_x = max_x + col_gap

    # 5. Assemble final LiteGraph node objects.
    canvas_nodes: list[dict[str, Any]] = []
    order_offset = 1 if note_node is not None else 0
    if note_node is not None:
        canvas_nodes.append(note_node)

    for raw_id in topo_order:
        node = graph[raw_id]
        cls = str(node["class_type"])
        meta = node.get("_meta") if isinstance(node.get("_meta"), Mapping) else {}
        node_title = meta.get("title") if isinstance(meta.get("title"), str) and meta.get("title").strip() else None

        raw_outputs = list(node_schemas[raw_id]["outputs"])
        needed_out = max_out_slot.get(raw_id, -1) + 1
        while len(raw_outputs) < needed_out:
            raw_outputs.append((f"out_{len(raw_outputs)}", "*"))

        built_outputs: list[dict[str, Any]] = []
        for slot_idx, (out_name, out_type) in enumerate(raw_outputs):
            slot_links = out_slot_links.get((raw_id, slot_idx))
            built_outputs.append(
                {
                    "name": out_name,
                    "type": out_type,
                    "links": slot_links if slot_links else None,
                    "slot_index": slot_idx,
                }
            )

        node_obj: dict[str, Any] = {
            "id": id_map[raw_id],
            "type": cls,
            "pos": node_positions[raw_id],
            "size": node_sizes[raw_id],
            "flags": {},
            "order": order_index[raw_id] + order_offset,
            "mode": 0,
            "inputs": node_inputs_built[raw_id],
            "outputs": built_outputs,
            "properties": {"Node name for S&R": cls},
            "widgets_values": node_widgets_built[raw_id],
        }
        if node_title:
            node_obj["title"] = node_title
        canvas_nodes.append(node_obj)

    canvas: dict[str, Any] = {
        "last_node_id": max(used_ids, default=0),
        "last_link_id": next_link_id - 1,
        "nodes": canvas_nodes,
        "links": links,
        "groups": groups,
        "config": {},
        "extra": {
            "ds": {"scale": 0.85, "offset": [40, 40]},
        },
        "version": 0.4,
    }
    summary = {
        "node_count": len(canvas_nodes),
        "api_node_count": len(graph),
        "link_count": len(links),
        "group_count": len(groups),
        "note_included": note_node is not None,
        "used_object_info_classes": sorted(used_obj_info),
        "fallback_core_classes": sorted(used_builtin),
        "unknown_classes": sorted(unknown_classes),
    }
    return {"canvas": canvas, "summary": summary}
