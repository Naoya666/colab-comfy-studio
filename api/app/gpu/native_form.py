"""Form-schema extraction, object_info enrichment, and parameter binding for Native ComfyUI API workflows."""

from __future__ import annotations

import copy
import json
import math
import random
import re
from collections.abc import Mapping
from typing import Any

from .native_template import (
    _LATENT_NODE_HINTS,
    _NEGATIVE_TITLE_RE,
    _PROMPT_NODE_HINTS,
    _SAMPLER_NODE_HINTS,
    _connected,
    _find_prompt_roles,
)

_IMAGE_LOAD_HINTS = ("loadimage", "loadimagemask")
_MASK_TITLE_RE = re.compile(r"(?:\bmask\b|蒙版|遮罩)", re.IGNORECASE)
_MASK_CONSUMER_CLASSES = frozenset({
    "ImageToMask",
    "VAEEncodeForInpaint",
    "SetLatentNoiseMask",
    "GrowMask",
    "InvertMask",
    "FeatherMask",
    "ImageCompositeMasked",
    "InpaintModelConditioning",
})
_LORA_NODE_HINTS = ("loraloader", "lora_loader", "power lora")
_GUIDANCE_NODE_HINTS = ("fluxguidance", "cfgguider", "basicguider")
_CLIP_SKIP_NODE_HINTS = ("clipsetlastlayer",)
_SAMPLING_SHIFT_HINTS = ("modelsampling", "minimaxh3sigmashift")
_INLINE_PROMPT_NODE_HINTS = ("minimaxh3",)

_SEEDVR2_COLOR_METHODS = ["lab", "wavelet", "adain", "none"]

_MODEL_INPUT_KEYS = frozenset({
    "ckpt_name",
    "unet_name",
    "vae_name",
    "clip_name",
    "clip_name1",
    "clip_name2",
    "clip_name3",
    "lora_name",
    "control_net_name",
    "model_name",
    "upscale_model",
})

_SKIP_CANDIDATE_KEYS = frozenset({
    "filename_prefix",
})

_VIDEO_OPTION_SPECS: dict[str, tuple[str, str, int | float, int | float, int | float]] = {
    "length": ("视频帧数（Length）", "int", 1, 513, 4),
    "frames": ("视频帧数", "int", 1, 513, 1),
    "frame_count": ("视频帧数", "int", 1, 513, 1),
    "num_frames": ("视频帧数", "int", 1, 513, 1),
    "fps": ("帧率（FPS）", "float", 1, 120, 1),
    "frame_rate": ("帧率（FPS）", "float", 1, 120, 1),
    "duration": ("视频时长（秒）", "float", 0.5, 60, 0.5),
    "seconds": ("视频时长（秒）", "float", 0.5, 60, 0.5),
    "motion_bucket_id": ("运动幅度", "int", 1, 255, 1),
}

_SAFE_SEED_MAX = 2**50 - 1
_MAX_CACHED_OPTIONS = 250


def _node_title(node: Mapping[str, Any], node_id: str) -> str:
    meta = node.get("_meta")
    if isinstance(meta, Mapping) and isinstance(meta.get("title"), str) and meta["title"].strip():
        return meta["title"].strip()
    return f"{node.get('class_type', 'Node')} #{node_id}"


def _ordered_nodes(graph: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, Mapping[str, Any]]]:
    return sorted(
        ((str(k), v) for k, v in graph.items() if isinstance(v, Mapping)),
        key=lambda kv: (int(kv[0]) if kv[0].isdigit() else 10**9, kv[0]),
    )


def _infer_scalar_kind(input_name: str, value: Any) -> str:
    low = input_name.lower()
    if type(value) is bool:
        return "bool"
    if isinstance(value, int) and not isinstance(value, bool):
        if "seed" in low:
            return "seed"
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        if low in {"text", "prompt", "positive", "negative", "string"} or "\n" in value or len(value) > 60:
            return "textarea"
        return "text"
    return "text"


def _looks_like_json_prompt(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    try:
        parsed = json.loads(stripped)
        return isinstance(parsed, dict) and bool(parsed)
    except Exception:
        return False


def _parse_input_spec(spec: Any) -> dict[str, Any]:
    """Extract options / min / max / step / tooltip from a ComfyUI object_info input spec."""
    out: dict[str, Any] = {}
    if not isinstance(spec, list) or not spec:
        return out
    head = spec[0]
    meta = spec[1] if len(spec) > 1 and isinstance(spec[1], Mapping) else {}

    # Legacy combo: [["euler", "heun"], {...}]
    if isinstance(head, list):
        opts = [str(x) for x in head if isinstance(x, (str, int, float))][:_MAX_CACHED_OPTIONS]
        if opts:
            out["options"] = opts
    # V2 combo: ["COMBO", {"options": [...]}]
    elif isinstance(head, str) and head.upper() == "COMBO" and isinstance(meta.get("options"), list):
        opts = [str(x) for x in meta["options"] if isinstance(x, (str, int, float))][:_MAX_CACHED_OPTIONS]
        if opts:
            out["options"] = opts

    for k in ("min", "max", "step"):
        v = meta.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = v
    tooltip = meta.get("tooltip")
    if isinstance(tooltip, str) and tooltip.strip():
        out["tooltip"] = tooltip.strip()[:240]
    return out


def slim_object_info(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only compact input specs needed for offline form rendering (options/min/max/step/tooltip)."""
    if not isinstance(raw, Mapping):
        return {}
    slim: dict[str, Any] = {}
    for cls_name, info in raw.items():
        if not isinstance(cls_name, str) or not isinstance(info, Mapping):
            continue
        inp = info.get("input")
        if not isinstance(inp, Mapping):
            continue
        slim_inp: dict[str, dict[str, Any]] = {}
        for bucket in ("required", "optional"):
            bucket_map = inp.get(bucket)
            if not isinstance(bucket_map, Mapping):
                continue
            cleaned_bucket: dict[str, Any] = {}
            for iname, spec in bucket_map.items():
                if not isinstance(iname, str):
                    continue
                parsed = _parse_input_spec(spec)
                if not parsed:
                    continue
                if "options" in parsed:
                    meta = {k: v for k, v in parsed.items() if k != "options"}
                    cleaned_bucket[iname] = [parsed["options"], meta] if meta else [parsed["options"]]
                else:
                    head_type = spec[0] if isinstance(spec, list) and spec and isinstance(spec[0], str) else "ANY"
                    cleaned_bucket[iname] = [head_type, parsed]
            if cleaned_bucket:
                slim_inp[bucket] = cleaned_bucket
        if slim_inp:
            slim[cls_name] = {"input": slim_inp}
    return slim


def inspect_api_graph_form(
    graph: Mapping[str, Mapping[str, Any]],
    *,
    custom_fields: list[dict[str, Any]] | None = None,
    object_info: Mapping[str, Any] | None = None,
    preset_id: str | None = None,
) -> dict[str, Any]:
    """Extract editable form fields and all scalar candidate inputs from a ComfyUI API graph."""
    from . import native_presets

    ordered = _ordered_nodes(graph)
    prompt_roles = _find_prompt_roles(graph)
    variant_options = native_presets.model_variant_options_for_graph(graph, preset_id=preset_id)

    fields: list[dict[str, Any]] = []
    seen_targets: set[tuple[str, str]] = set()
    claimed_roles: set[str] = set()

    def _merge_options(primary: list[str] | None, extra: list[str] | None, current: Any = None) -> list[str] | None:
        merged: list[str] = []
        seen_opt: set[str] = set()
        for src in (primary or [], extra or []):
            for item in src:
                s = str(item)
                if s and s not in seen_opt:
                    seen_opt.add(s)
                    merged.append(s)
        if isinstance(current, str) and current.strip() and current.strip() not in seen_opt and merged:
            merged.insert(0, current.strip())
        return merged or None

    def _lookup_spec(class_type: str, input_name: str) -> dict[str, Any]:
        if not isinstance(object_info, Mapping):
            return {}
        info = object_info.get(class_type)
        if not isinstance(info, Mapping):
            return {}
        inp = info.get("input")
        if not isinstance(inp, Mapping):
            return {}
        for bucket in ("required", "optional"):
            bucket_map = inp.get(bucket)
            if isinstance(bucket_map, Mapping) and input_name in bucket_map:
                return _parse_input_spec(bucket_map[input_name])
        return {}

    def _add_field(
        *,
        key: str,
        node_id: str,
        class_type: str,
        node_title: str,
        input_name: str,
        label: str,
        kind: str,
        default: Any,
        section: str = "params",
        min_val: int | float | None = None,
        max_val: int | float | None = None,
        step: int | float | None = None,
        options: list[str] | None = None,
        option_labels: dict[str, str] | None = None,
        quick_values: list[int | float] | None = None,
        visible_when: dict[str, Any] | None = None,
        optional: bool = False,
        virtual: str | None = None,
        extra_meta: dict[str, Any] | None = None,
        tooltip: str | None = None,
        pinned: bool = False,
        is_json: bool = False,
        allow_duplicate_target: bool = False,
    ) -> None:
        target = (node_id, input_name)
        if not allow_duplicate_target and target in seen_targets:
            return
        if not allow_duplicate_target:
            seen_targets.add(target)
        spec = _lookup_spec(class_type, input_name)
        eff_options = _merge_options(options, spec.get("options"), default if options else None)
        eff_min = spec["min"] if min_val is None and "min" in spec else min_val
        eff_max = spec["max"] if max_val is None and "max" in spec else max_val
        eff_step = spec["step"] if step is None and "step" in spec else step
        eff_tip = tooltip or spec.get("tooltip")

        entry: dict[str, Any] = {
            "key": key,
            "node_id": node_id,
            "class_type": class_type,
            "node_title": node_title,
            "input_name": input_name,
            "label": label,
            "kind": kind,
            "default": default,
            "section": section,
            "pinned": pinned,
        }
        if eff_min is not None:
            entry["min"] = eff_min
        if eff_max is not None:
            entry["max"] = eff_max
        if eff_step is not None:
            entry["step"] = eff_step
        if eff_options:
            entry["options"] = eff_options
        if option_labels:
            entry["option_labels"] = dict(option_labels)
        if quick_values:
            entry["quick_values"] = list(quick_values)
        if visible_when:
            entry["visible_when"] = dict(visible_when)
        if optional:
            entry["optional"] = True
        if virtual:
            entry["virtual"] = virtual
        if extra_meta:
            entry.update(extra_meta)
        if eff_tip:
            entry["tooltip"] = eff_tip
        if is_json:
            entry["is_json"] = True
        fields.append(entry)

    # Pass 1: Prompt nodes (positive & negative, including inline video prompt nodes like MiniMaxH3)
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        is_prompt_node = any(h in cls_l for h in _PROMPT_NODE_HINTS) or any(h in cls_l for h in _INLINE_PROMPT_NODE_HINTS)
        if is_prompt_node:
            text_field = next(
                (
                    f
                    for f in ("text", "prompt", "positive", "string", "value")
                    if f in inputs and isinstance(inputs[f], str) and not _connected(inputs[f])
                ),
                None,
            )
            if text_field is not None:
                title = _node_title(node, nid)
                role = prompt_roles.get(nid) or ("negative" if _NEGATIVE_TITLE_RE.search(title) else "positive")
                default_text = inputs[text_field]
                if role == "positive" and "positive_prompt" not in claimed_roles:
                    claimed_roles.add("positive_prompt")
                    _add_field(
                        key="positive_prompt",
                        node_id=nid,
                        class_type=cls,
                        node_title=title,
                        input_name=text_field,
                        label="正向提示词",
                        kind="prompt_positive",
                        default=default_text,
                        section="prompt",
                        is_json=_looks_like_json_prompt(default_text),
                    )
                elif role == "negative" and "negative_prompt" not in claimed_roles:
                    claimed_roles.add("negative_prompt")
                    _add_field(
                        key="negative_prompt",
                        node_id=nid,
                        class_type=cls,
                        node_title=title,
                        input_name=text_field,
                        label="负向提示词",
                        kind="prompt_negative",
                        default=default_text,
                        section="prompt",
                    )

    # Pass 2: LoadImage / LoadImageMask with mask topology detection (dual-node BW mask & single-node alpha mask)
    alpha_mask_nids: set[str] = set()
    bw_mask_nids: set[str] = set()
    for _dnid, dnode in ordered:
        dcls = str(dnode.get("class_type") or "")
        dinputs = dnode.get("inputs") or {}
        if not isinstance(dinputs, Mapping):
            continue
        for diname, dval in dinputs.items():
            if not _connected(dval):
                continue
            src_nid = str(dval[0])
            src_slot = int(dval[1]) if len(dval) > 1 and isinstance(dval[1], int) else 0
            if src_slot == 1:
                alpha_mask_nids.add(src_nid)
            elif src_slot == 0:
                if dcls == "ImageToMask" and diname == "image":
                    bw_mask_nids.add(src_nid)
                elif diname == "mask" or (dcls in _MASK_CONSUMER_CLASSES and "mask" in str(diname).lower()):
                    bw_mask_nids.add(src_nid)

    image_candidates: list[dict[str, Any]] = []
    img_idx = 0
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        if any(h in cls_l for h in _IMAGE_LOAD_HINTS) and "image" in inputs and not _connected(inputs["image"]):
            img_idx += 1
            meta_title = (node.get("_meta") or {}).get("title") if isinstance(node.get("_meta"), Mapping) else None
            has_custom_title = isinstance(meta_title, str) and bool(meta_title.strip()) and meta_title.strip().lower() != cls_l
            title = _node_title(node, nid)
            default_img = str(inputs["image"] or "")
            is_optional = (default_img == "") or ("可选" in title) or ("optional" in title.lower())
            is_bw_mask = (
                "loadimagemask" in cls_l
                or nid in bw_mask_nids
                or (has_custom_title and bool(_MASK_TITLE_RE.search(title)))
            )
            image_candidates.append(
                {
                    "key": f"image_{nid}",
                    "nid": nid,
                    "cls": cls,
                    "title": title,
                    "has_custom_title": has_custom_title,
                    "idx": img_idx,
                    "default_img": default_img,
                    "is_optional": is_optional,
                    "is_bw_mask": is_bw_mask,
                    "is_alpha_mask": (not is_bw_mask) and (nid in alpha_mask_nids),
                }
            )

    primary_base_image_key = next((c["key"] for c in image_candidates if not c["is_bw_mask"]), None)
    for cand in image_candidates:
        extra_img_meta: dict[str, Any]
        if cand["is_bw_mask"]:
            extra_img_meta = {
                "image_role": "mask",
                "mask_mode": "bw_image",
                **({"base_image_key": primary_base_image_key} if primary_base_image_key else {}),
            }
            default_label = "重绘蒙版"
        elif cand["is_alpha_mask"]:
            extra_img_meta = {
                "image_role": "image",
                "mask_mode": "alpha",
            }
            default_label = "待重绘原图"
        else:
            extra_img_meta = {"image_role": "image"}
            default_label = "参考图"

        _add_field(
            key=cand["key"],
            node_id=cand["nid"],
            class_type=cand["cls"],
            node_title=cand["title"],
            input_name="image",
            label=cand["title"] if (cand["has_custom_title"] or cand["idx"] > 1) else default_label,
            kind="image",
            default=cand["default_img"],
            section="image",
            optional=cand["is_optional"],
            extra_meta=extra_img_meta,
        )

    # Pass 3: Dimensions (width, height) & video/motion options
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        title = _node_title(node, nid)
        is_latent = any(h in cls_l for h in _LATENT_NODE_HINTS) or (
            "width" in inputs
            and "height" in inputs
            and isinstance(inputs.get("width"), int)
            and not isinstance(inputs.get("width"), bool)
            and isinstance(inputs.get("height"), int)
            and not isinstance(inputs.get("height"), bool)
        )
        if is_latent:
            if (
                "width" not in claimed_roles
                and isinstance(inputs.get("width"), int)
                and not isinstance(inputs.get("width"), bool)
                and not _connected(inputs["width"])
            ):
                claimed_roles.add("width")
                _add_field(
                    key="width",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="width",
                    label="宽度",
                    kind="int",
                    default=inputs["width"],
                    section="size",
                    min_val=64,
                    max_val=4096,
                    step=8,
                )
            if (
                "height" not in claimed_roles
                and isinstance(inputs.get("height"), int)
                and not isinstance(inputs.get("height"), bool)
                and not _connected(inputs["height"])
            ):
                claimed_roles.add("height")
                _add_field(
                    key="height",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="height",
                    label="高度",
                    kind="int",
                    default=inputs["height"],
                    section="size",
                    min_val=64,
                    max_val=4096,
                    step=8,
                )

        # Video / motion options (length, frames, fps, duration, motion_bucket_id)
        for vkey, (vlabel, vkind, vmin, vmax, vstep) in _VIDEO_OPTION_SPECS.items():
            if vkey in claimed_roles:
                continue
            val = inputs.get(vkey)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and not _connected(val):
                # Avoid false-positive "length" on unrelated non-latent/non-video nodes
                if vkey == "length" and not (is_latent or "video" in cls_l or "wan" in cls_l or "hunyuan" in cls_l or "ltx" in cls_l or "cogvideo" in cls_l):
                    continue
                claimed_roles.add(vkey)
                _add_field(
                    key=vkey,
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name=vkey,
                    label=vlabel,
                    kind=vkind,
                    default=int(val) if vkind == "int" else float(val),
                    section="options",
                    min_val=vmin,
                    max_val=vmax,
                    step=vstep,
                )

    # Pass 3.5: Upscale / Refine controls (dual-branch scaling, megapixels, upscale model, SeedVR2, ColorTransfer)
    def _consumers_of(target_nid: str) -> list[tuple[str, str]]:
        hits: list[tuple[str, str]] = []
        for cnid, cnode in ordered:
            cinputs = cnode.get("inputs") or {}
            if not isinstance(cinputs, Mapping):
                continue
            for ck, cv in cinputs.items():
                if _connected(cv) and str(cv[0]) == target_nid:
                    hits.append((cnid, str(ck)))
        return hits

    scale_by_nodes = [
        (nid, node)
        for nid, node in ordered
        if str(node.get("class_type") or "") == "ImageScaleBy"
        and isinstance((node.get("inputs") or {}).get("scale_by"), (int, float))
        and not isinstance((node.get("inputs") or {}).get("scale_by"), bool)
        and not _connected((node.get("inputs") or {}).get("scale_by"))
    ]
    max_dim_nodes = [
        (nid, node)
        for nid, node in ordered
        if str(node.get("class_type") or "") == "ImageScaleToMaxDimension"
        and isinstance((node.get("inputs") or {}).get("largest_size"), (int, float))
        and not isinstance((node.get("inputs") or {}).get("largest_size"), bool)
        and not _connected((node.get("inputs") or {}).get("largest_size"))
    ]
    handled_scale_nids: set[str] = set()
    handled_max_dim_nids: set[str] = set()

    # Detect paired ImageScaleBy + ImageScaleToMaxDimension sharing the same upstream image source
    for s_nid, s_node in scale_by_nodes:
        s_img = (s_node.get("inputs") or {}).get("image")
        if not _connected(s_img):
            continue
        s_src = (str(s_img[0]), int(s_img[1]))
        matched_max: tuple[str, Mapping[str, Any]] | None = None
        for m_nid, m_node in max_dim_nodes:
            if m_nid in handled_max_dim_nids:
                continue
            m_img = (m_node.get("inputs") or {}).get("image")
            if _connected(m_img) and (str(m_img[0]), int(m_img[1])) == s_src:
                matched_max = (m_nid, m_node)
                break
        if matched_max is None:
            continue
        m_nid, m_node = matched_max
        handled_scale_nids.add(s_nid)
        handled_max_dim_nids.add(m_nid)

        src_node = graph.get(s_src[0]) if isinstance(graph.get(s_src[0]), Mapping) else {}
        is_post_4x_model = str(src_node.get("class_type") or "") == "ImageUpscaleWithModel"
        base_model_scale = 4.0 if is_post_4x_model else 1.0
        raw_scale_by = float((s_node.get("inputs") or {}).get("scale_by", 1.0))
        default_factor = round(raw_scale_by * base_model_scale, 2)
        default_largest = int(round(float((m_node.get("inputs") or {}).get("largest_size", 4096))))
        default_mode = "max_dim" if (_consumers_of(m_nid) and not _consumers_of(s_nid)) else "scale"

        _add_field(
            key="upscale_mode",
            node_id=s_nid,
            class_type="ImageScaleBy",
            node_title="缩放方式",
            input_name="upscale_mode",
            label="放大方式",
            kind="select",
            default=default_mode,
            section="options",
            options=["scale", "max_dim"],
            option_labels={
                "scale": "按倍率放大（自由倍数）",
                "max_dim": "锁定最长边（如 2K / 4K）",
            },
            virtual="upscale_branch",
            extra_meta={
                "scale_node_id": s_nid,
                "max_dim_node_id": m_nid,
                "base_model_scale": base_model_scale,
            },
            tooltip="可在「按倍率放大」与「锁定输出最长边像素」之间自由切换。",
            allow_duplicate_target=True,
        )
        _add_field(
            key="upscale_factor",
            node_id=s_nid,
            class_type="ImageScaleBy",
            node_title=_node_title(s_node, s_nid),
            input_name="scale_by",
            label="最终放大倍率",
            kind="float",
            default=default_factor,
            section="options",
            min_val=0.5,
            max_val=4.0,
            step=0.25,
            quick_values=[1, 1.5, 2, 3, 4],
            visible_when={"key": "upscale_mode", "equals": "scale"},
            virtual="upscale_factor",
            extra_meta={"base_model_scale": base_model_scale},
            tooltip=(
                "相对原图的最终输出倍率（已自动换算 4× 超分模型后的二次缩放比例）。"
                if is_post_4x_model
                else "相对原图的最终输出倍率，支持 0.5×~4× 任意数值。"
            ),
        )
        _add_field(
            key="upscale_max_dimension",
            node_id=m_nid,
            class_type="ImageScaleToMaxDimension",
            node_title=_node_title(m_node, m_nid),
            input_name="largest_size",
            label="目标最长边（像素）",
            kind="int",
            default=default_largest,
            section="options",
            min_val=512,
            max_val=8192,
            step=256,
            quick_values=[2048, 2560, 3072, 4096, 6144] if is_post_4x_model else [1536, 2048, 2560, 3072, 4096],
            visible_when={"key": "upscale_mode", "equals": "max_dim"},
            tooltip="按比例缩放并锁定输出图像的最长边像素值。",
        )

    # Standalone ImageScaleBy (e.g. img2img scale factor)
    for s_nid, s_node in scale_by_nodes:
        if s_nid in handled_scale_nids:
            continue
        raw_scale_by = float((s_node.get("inputs") or {}).get("scale_by", 1.0))
        _add_field(
            key="scale_by" if "scale_by" not in claimed_roles else f"scale_{s_nid}_by",
            node_id=s_nid,
            class_type="ImageScaleBy",
            node_title=_node_title(s_node, s_nid),
            input_name="scale_by",
            label="输出放大倍率",
            kind="float",
            default=raw_scale_by,
            section="options",
            min_val=0.25,
            max_val=4.0,
            step=0.25,
            quick_values=[1, 1.25, 1.5, 2],
        )
        claimed_roles.add("scale_by")

    # Standalone ImageScaleToMaxDimension
    for m_nid, m_node in max_dim_nodes:
        if m_nid in handled_max_dim_nids:
            continue
        default_largest = int(round(float((m_node.get("inputs") or {}).get("largest_size", 2048))))
        _add_field(
            key="largest_size" if "largest_size" not in claimed_roles else f"maxdim_{m_nid}",
            node_id=m_nid,
            class_type="ImageScaleToMaxDimension",
            node_title=_node_title(m_node, m_nid),
            input_name="largest_size",
            label="目标最长边（像素）",
            kind="int",
            default=default_largest,
            section="options",
            min_val=512,
            max_val=8192,
            step=256,
            quick_values=[1536, 2048, 3072, 4096],
        )
        claimed_roles.add("largest_size")

    # ImageScaleToTotalPixels (e.g. moss-image-refine) + optional pre-upscale bypass
    has_pre_upscale_toggle = False
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") or {}
        if cls != "ImageScaleToTotalPixels" or not isinstance(inputs, Mapping):
            continue
        mp_val = inputs.get("megapixels")
        if isinstance(mp_val, (int, float)) and not isinstance(mp_val, bool) and not _connected(mp_val):
            _add_field(
                key="target_megapixels" if "target_megapixels" not in claimed_roles else f"mp_{nid}",
                node_id=nid,
                class_type=cls,
                node_title=_node_title(node, nid),
                input_name="megapixels",
                label="目标总像素（MP）",
                kind="float",
                default=float(mp_val),
                section="options",
                min_val=0.5,
                max_val=16.0,
                step=0.5,
                quick_values=[1.5, 2, 3, 4, 6, 8],
                tooltip="按总像素数（百万像素）保持原图长宽比缩放，L4 推荐 2~6 MP。",
            )
            claimed_roles.add("target_megapixels")
        img_ref = inputs.get("image")
        if _connected(img_ref):
            up_nid = str(img_ref[0])
            up_node = graph.get(up_nid) if isinstance(graph.get(up_nid), Mapping) else {}
            if str(up_node.get("class_type") or "") == "ImageUpscaleWithModel":
                up_inputs = up_node.get("inputs") or {}
                orig_ref = up_inputs.get("image")
                loader_ref = up_inputs.get("upscale_model")
                if _connected(orig_ref):
                    has_pre_upscale_toggle = True
                    _add_field(
                        key="pre_upscale_enabled",
                        node_id=nid,
                        class_type=cls,
                        node_title="前置超分开关",
                        input_name="pre_upscale_enabled",
                        label="启用前置像素超分",
                        kind="bool",
                        default=True,
                        section="options",
                        virtual="pre_upscale_bypass",
                        extra_meta={
                            "upscale_node_id": up_nid,
                            "loader_node_id": str(loader_ref[0]) if _connected(loader_ref) else None,
                            "orig_image_ref": [str(orig_ref[0]), int(orig_ref[1])],
                        },
                        tooltip="开启后先经像素超分模型放大再精修；关闭则直接对原图缩放精修（不下载超分模型）。",
                        allow_duplicate_target=True,
                    )

    # UpscaleModelLoader, SeedVR2 UNETLoader, SeedVR2PostProcessing, ColorTransfer
    has_seedvr2_nodes = any(str(n.get("class_type") or "").startswith("SeedVR2") for _, n in ordered)
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        title = _node_title(node, nid)
        if cls == "UpscaleModelLoader" and isinstance(inputs.get("model_name"), str) and not _connected(inputs["model_name"]):
            preset_opts = variant_options.get((nid, "model_name"))
            _add_field(
                key="upscale_model" if "upscale_model" not in claimed_roles else f"upscale_model_{nid}",
                node_id=nid,
                class_type=cls,
                node_title=title,
                input_name="model_name",
                label="超分模型",
                kind="select" if (preset_opts or _lookup_spec(cls, "model_name").get("options")) else "text",
                default=inputs["model_name"],
                section="options",
                options=preset_opts,
                visible_when={"key": "pre_upscale_enabled", "equals": True} if has_pre_upscale_toggle else None,
                tooltip="写实推荐 4x-UltraSharp / 4xNomos8kSC，二次元推荐 4x-AnimeSharp。",
            )
            claimed_roles.add("upscale_model")
        elif (
            has_seedvr2_nodes
            and cls == "UNETLoader"
            and isinstance(inputs.get("unet_name"), str)
            and "seedvr2" in inputs["unet_name"].lower()
            and not _connected(inputs["unet_name"])
        ):
            preset_opts = variant_options.get((nid, "unet_name"))
            _add_field(
                key="seedvr2_model",
                node_id=nid,
                class_type=cls,
                node_title=title,
                input_name="unet_name",
                label="SeedVR2 模型档位",
                kind="select" if (preset_opts or _lookup_spec(cls, "unet_name").get("options")) else "text",
                default=inputs["unet_name"],
                section="options",
                options=preset_opts,
                tooltip="3B 轻量快速（T4 可跑）；7B / 7B Sharp 锐度与细节更强（推荐 L4）。",
            )
        elif cls == "SeedVR2PostProcessing" and isinstance(inputs.get("color_correction_method"), str) and not _connected(inputs["color_correction_method"]):
            _add_field(
                key="color_correction_method",
                node_id=nid,
                class_type=cls,
                node_title=title,
                input_name="color_correction_method",
                label="锁色方式",
                kind="select",
                default=inputs["color_correction_method"],
                section="options",
                options=list(_SEEDVR2_COLOR_METHODS),
                tooltip="lab / wavelet 可有效保持原图色调，避免扩散偏色。",
            )
        elif cls == "ColorTransfer" and isinstance(inputs.get("strength"), (int, float)) and not isinstance(inputs.get("strength"), bool) and not _connected(inputs["strength"]):
            _add_field(
                key="color_match_strength",
                node_id=nid,
                class_type=cls,
                node_title=title,
                input_name="strength",
                label="LAB 锁色强度",
                kind="float",
                default=float(inputs["strength"]),
                section="options",
                min_val=0.0,
                max_val=1.0,
                step=0.05,
                tooltip="控制精修后向原图对齐色彩的强度，0 为不锁色，0.75 为推荐值。",
            )
        elif cls == "VAEEncodeForInpaint" and isinstance(inputs.get("grow_mask_by"), int) and not isinstance(inputs.get("grow_mask_by"), bool) and not _connected(inputs["grow_mask_by"]):
            _add_field(
                key="grow_mask_by" if "grow_mask_by" not in claimed_roles else f"grow_mask_{nid}",
                node_id=nid,
                class_type=cls,
                node_title=title,
                input_name="grow_mask_by",
                label="蒙版羽化扩展（px）",
                kind="int",
                default=int(inputs["grow_mask_by"]),
                section="options",
                min_val=0,
                max_val=64,
                step=2,
                quick_values=[0, 6, 12, 24],
                tooltip="向外扩展涂抹蒙版边缘的像素数，可消除重绘接缝，推荐 6~12 px。",
            )
            claimed_roles.add("grow_mask_by")
        elif cls == "GrowMask" and isinstance(inputs.get("expand"), int) and not isinstance(inputs.get("expand"), bool) and not _connected(inputs["expand"]):
            _add_field(
                key="grow_mask_expand" if "grow_mask_expand" not in claimed_roles else f"grow_mask_expand_{nid}",
                node_id=nid,
                class_type=cls,
                node_title=title,
                input_name="expand",
                label="蒙版扩展像素（px）",
                kind="int",
                default=int(inputs["expand"]),
                section="options",
                min_val=-64,
                max_val=64,
                step=2,
                quick_values=[0, 8, 16, 24],
                tooltip="正值向外扩张蒙版、负值收缩蒙版，推荐 8~16 px 以获得自然过渡。",
            )
            claimed_roles.add("grow_mask_expand")

    # Pass 4: Sampler, Guidance, Shift & CLIP Skip controls (supports multi-stage samplers)
    sampler_idx = 0
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        title = _node_title(node, nid)
        is_sampler = any(h in cls_l for h in _SAMPLER_NODE_HINTS)
        is_guidance = any(h in cls_l for h in _GUIDANCE_NODE_HINTS)
        is_clip_skip = any(h in cls_l for h in _CLIP_SKIP_NODE_HINTS)
        is_shift = any(h in cls_l for h in _SAMPLING_SHIFT_HINTS)

        if is_sampler:
            sampler_idx += 1
            stage_prefix = "" if sampler_idx == 1 else f"{title} · "

            for seed_key in ("seed", "noise_seed"):
                val = inputs.get(seed_key)
                if isinstance(val, int) and not isinstance(val, bool) and not _connected(val):
                    is_primary = "seed" not in claimed_roles
                    if is_primary:
                        claimed_roles.add("seed")
                    _add_field(
                        key="seed" if is_primary else f"sampler_{nid}_{seed_key}",
                        node_id=nid,
                        class_type=cls,
                        node_title=title,
                        input_name=seed_key,
                        label="随机种子（Seed）" if is_primary else f"{stage_prefix}随机种子",
                        kind="seed",
                        default=val,
                        section="sampler",
                        min_val=-1,
                        max_val=_SAFE_SEED_MAX,
                        step=1,
                    )
                    break

            if isinstance(inputs.get("steps"), int) and not isinstance(inputs.get("steps"), bool) and not _connected(inputs["steps"]):
                is_primary = "steps" not in claimed_roles
                if is_primary:
                    claimed_roles.add("steps")
                _add_field(
                    key="steps" if is_primary else f"sampler_{nid}_steps",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="steps",
                    label="采样步数（Steps）" if is_primary else f"{stage_prefix}采样步数",
                    kind="int",
                    default=inputs["steps"],
                    section="sampler",
                    min_val=1,
                    max_val=150,
                    step=1,
                )

            if isinstance(inputs.get("cfg"), (int, float)) and not isinstance(inputs.get("cfg"), bool) and not _connected(inputs["cfg"]):
                is_primary = "cfg" not in claimed_roles
                if is_primary:
                    claimed_roles.add("cfg")
                _add_field(
                    key="cfg" if is_primary else f"sampler_{nid}_cfg",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="cfg",
                    label="引导系数（CFG）" if is_primary else f"{stage_prefix}引导系数（CFG）",
                    kind="float",
                    default=float(inputs["cfg"]),
                    section="sampler",
                    min_val=0.0,
                    max_val=30.0,
                    step=0.5,
                )

            if isinstance(inputs.get("denoise"), (int, float)) and not isinstance(inputs.get("denoise"), bool) and not _connected(inputs["denoise"]):
                is_primary = "denoise" not in claimed_roles
                if is_primary:
                    claimed_roles.add("denoise")
                _add_field(
                    key="denoise" if is_primary else f"sampler_{nid}_denoise",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="denoise",
                    label="重绘幅度（Denoise）" if is_primary else f"{stage_prefix}重绘幅度",
                    kind="float",
                    default=float(inputs["denoise"]),
                    section="sampler",
                    min_val=0.0,
                    max_val=1.0,
                    step=0.05,
                )

            if isinstance(inputs.get("sampler_name"), str) and not _connected(inputs["sampler_name"]):
                is_primary = "sampler_name" not in claimed_roles
                if is_primary:
                    claimed_roles.add("sampler_name")
                spec = _lookup_spec(cls, "sampler_name")
                opts = spec.get("options")
                _add_field(
                    key="sampler_name" if is_primary else f"sampler_{nid}_sampler_name",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="sampler_name",
                    label="采样器" if is_primary else f"{stage_prefix}采样器",
                    kind="select" if opts else "text",
                    default=inputs["sampler_name"],
                    section="sampler",
                    options=opts,
                )

            if isinstance(inputs.get("scheduler"), str) and not _connected(inputs["scheduler"]):
                is_primary = "scheduler" not in claimed_roles
                if is_primary:
                    claimed_roles.add("scheduler")
                spec = _lookup_spec(cls, "scheduler")
                opts = spec.get("options")
                _add_field(
                    key="scheduler" if is_primary else f"sampler_{nid}_scheduler",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="scheduler",
                    label="调度器" if is_primary else f"{stage_prefix}调度器",
                    kind="select" if opts else "text",
                    default=inputs["scheduler"],
                    section="sampler",
                    options=opts,
                )

        if is_guidance:
            for gkey in ("guidance", "cfg"):
                val = inputs.get(gkey)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and not _connected(val):
                    is_primary = "guidance" not in claimed_roles
                    if is_primary:
                        claimed_roles.add("guidance")
                    _add_field(
                        key="guidance" if is_primary else f"guidance_{nid}_{gkey}",
                        node_id=nid,
                        class_type=cls,
                        node_title=title,
                        input_name=gkey,
                        label="引导强度（Guidance）" if gkey == "guidance" else "引导系数（CFG）",
                        kind="float",
                        default=float(val),
                        section="sampler",
                        min_val=0.0,
                        max_val=30.0,
                        step=0.5,
                    )
                    break

        if is_shift:
            for skey, slabel in (
                ("shift", "采样偏移（Shift）"),
                ("shift_video", "视频采样偏移"),
                ("max_shift", "最大偏移"),
                ("base_shift", "基础偏移"),
            ):
                val = inputs.get(skey)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and not _connected(val):
                    _add_field(
                        key=f"shift_{nid}_{skey}",
                        node_id=nid,
                        class_type=cls,
                        node_title=title,
                        input_name=skey,
                        label=slabel,
                        kind="float",
                        default=float(val),
                        section="sampler",
                        min_val=0.0,
                        max_val=20.0,
                        step=0.1,
                    )

        if is_clip_skip:
            val = inputs.get("stop_at_clip_layer")
            if isinstance(val, int) and not isinstance(val, bool) and not _connected(val):
                _add_field(
                    key=f"clip_skip_{nid}",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="stop_at_clip_layer",
                    label="CLIP 跳过层数",
                    kind="int",
                    default=val,
                    section="sampler",
                    min_val=-24,
                    max_val=-1,
                    step=1,
                )

    # Pass 5: LoRA strengths
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        if any(h in cls_l for h in _LORA_NODE_HINTS):
            lora_name = str(inputs.get("lora_name") or _node_title(node, nid)).split("/")[-1].split("\\")[-1]
            short_lora = re.sub(r"\.safetensors$", "", lora_name, flags=re.IGNORECASE)[:36]
            val = inputs.get("strength_model")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and not _connected(val):
                _add_field(
                    key=f"lora_{nid}_strength",
                    node_id=nid,
                    class_type=cls,
                    node_title=_node_title(node, nid),
                    input_name="strength_model",
                    label=f"LoRA 权重 · {short_lora}",
                    kind="float",
                    default=float(val),
                    section="lora",
                    min_val=-2.0,
                    max_val=3.0,
                    step=0.05,
                )

    # Pass 6: User-pinned custom fields from native_workflow_prefs
    if custom_fields:
        for spec_item in custom_fields:
            if not isinstance(spec_item, Mapping):
                continue
            nid = str(spec_item.get("node_id") or "").strip()
            iname = str(spec_item.get("input_name") or "").strip()
            if not nid or not iname or nid not in graph:
                continue
            node = graph[nid]
            inputs = node.get("inputs") if isinstance(node, Mapping) else None
            if not isinstance(inputs, Mapping) or iname not in inputs or _connected(inputs[iname]):
                continue
            val = inputs[iname]
            if not isinstance(val, (str, int, float, bool)):
                continue
            cls = str(node.get("class_type") or "")
            title = _node_title(node, nid)
            info_spec = _lookup_spec(cls, iname)
            opts = info_spec.get("options")
            raw_kind = str(spec_item.get("kind") or "").strip()
            kind = "select" if opts and raw_kind in {"", "text", "select"} else (raw_kind or _infer_scalar_kind(iname, val))
            label = str(spec_item.get("label") or "").strip() or f"{title} · {iname}"
            _add_field(
                key=f"custom_{nid}_{iname}",
                node_id=nid,
                class_type=cls,
                node_title=title,
                input_name=iname,
                label=label,
                kind=kind,
                default=val,
                section="custom",
                options=opts,
                pinned=True,
            )

    # Build full list of scalar candidate inputs so users can pin any node field (including model/LoRA selectors!)
    available_inputs: list[dict[str, Any]] = []
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        title = _node_title(node, nid)
        for iname, val in inputs.items():
            if _connected(val) or not isinstance(val, (str, int, float, bool)):
                continue
            iname_s = str(iname)
            if iname_s in _SKIP_CANDIDATE_KEYS:
                continue
            info_spec = _lookup_spec(cls, iname_s)
            opts = info_spec.get("options")
            inferred_kind = "select" if opts else _infer_scalar_kind(iname_s, val)
            available_inputs.append({
                "node_id": nid,
                "class_type": cls,
                "node_title": title,
                "input_name": iname_s,
                "kind": inferred_kind,
                "default": val,
                "already_exposed": (nid, iname_s) in seen_targets,
                "category": "model" if iname_s in _MODEL_INPUT_KEYS else "param",
                **({"options": opts} if opts else {}),
            })

    return {
        "fields": fields,
        "available_inputs": available_inputs,
        "node_count": len(ordered),
    }


def _rewire_node_output(patched: dict[str, dict[str, Any]], old_nid: str, new_ref: list[Any]) -> None:
    """Replace all references to [old_nid, 0] across the graph with new_ref."""
    for node in patched.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for k, v in list(inputs.items()):
            if _connected(v) and str(v[0]) == old_nid and int(v[1]) == 0:
                inputs[k] = list(new_ref)


def _prune_node_and_links(patched: dict[str, dict[str, Any]], dead_nid: str) -> None:
    """Delete dead_nid from patched graph and remove any downstream inputs referencing it."""
    patched.pop(dead_nid, None)
    for node in patched.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for k, v in list(inputs.items()):
            if _connected(v) and str(v[0]) == dead_nid:
                inputs.pop(k, None)


def _parse_bool(raw: Any, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    if isinstance(raw, (int, float)):
        return bool(raw)
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in {"false", "0", "no", "off", ""}:
            return False
        if norm in {"true", "1", "yes", "on"}:
            return True
    return bool(raw)


def _is_node_referenced(graph: Mapping[str, Any], target_nid: str, *, ignore_nids: set[str] | None = None) -> bool:
    skip = ignore_nids or set()
    for nid, node in graph.items():
        if str(nid) in skip or not isinstance(node, Mapping):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            continue
        for val in inputs.values():
            if _connected(val) and str(val[0]) == target_nid:
                return True
    return False


def _finite_float(raw: Any, fallback: float) -> float:
    try:
        if isinstance(raw, bool):
            return fallback
        val = float(raw)
        return val if math.isfinite(val) else fallback
    except (TypeError, ValueError, OverflowError):
        return fallback


def _finite_int(raw: Any, fallback: int) -> int:
    try:
        if isinstance(raw, bool):
            return fallback
        fval = float(raw)
        if not math.isfinite(fval):
            return fallback
        return int(round(fval))
    except (TypeError, ValueError, OverflowError):
        return fallback


def apply_form_values(
    graph: Mapping[str, Mapping[str, Any]],
    fields: list[Mapping[str, Any]],
    values: Mapping[str, Any],
    *,
    randomize_seed: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], int | None]:
    """Return (patched_graph, resolved_values, used_seed) without mutating the source graph."""
    patched = copy.deepcopy(dict(graph))
    resolved: dict[str, Any] = {}
    used_seed: int | None = None
    deferred_rewires: list[tuple[Mapping[str, Any], Any]] = []
    optional_empty_image_nids: list[str] = []

    for field in fields:
        key = str(field["key"])
        nid = str(field["node_id"])
        iname = str(field["input_name"])
        kind = str(field.get("kind") or "text")
        virtual = field.get("virtual")
        raw = values.get(key, field.get("default"))

        if virtual in {"upscale_branch", "pre_upscale_bypass"}:
            deferred_rewires.append((field, raw))
            continue

        if nid not in patched or not isinstance(patched[nid], Mapping):
            continue
        inputs = patched[nid].get("inputs")
        if not isinstance(inputs, dict) or iname not in inputs or _connected(inputs[iname]):
            continue

        if virtual == "upscale_factor":
            base_scale = _finite_float(field.get("base_model_scale"), 1.0) or 1.0
            factor = _finite_float(raw, _finite_float(field.get("default"), 1.0))
            if field.get("min") is not None:
                factor = max(float(field["min"]), factor)
            if field.get("max") is not None:
                factor = min(float(field["max"]), factor)
            factor = round(factor, 4)
            inputs[iname] = round(factor / base_scale, 4)
            resolved[key] = factor
            continue

        if kind == "seed":
            parsed_seed: int | None = None
            if raw is not None and raw != "":
                try:
                    if isinstance(raw, bool):
                        parsed_seed = -1
                    else:
                        f_seed = float(raw)
                        parsed_seed = int(f_seed) if math.isfinite(f_seed) else -1
                except (TypeError, ValueError, OverflowError):
                    parsed_seed = -1
            if randomize_seed or parsed_seed is None or parsed_seed < 0:
                parsed_seed = random.randint(0, _SAFE_SEED_MAX)
            else:
                parsed_seed = min(parsed_seed, _SAFE_SEED_MAX)
            inputs[iname] = parsed_seed
            resolved[key] = parsed_seed
            if used_seed is None:
                used_seed = parsed_seed
        elif kind == "int":
            ival = _finite_int(raw, _finite_int(field.get("default"), 0))
            if field.get("min") is not None:
                ival = max(int(field["min"]), ival)
            if field.get("max") is not None:
                ival = min(int(field["max"]), ival)
            inputs[iname] = ival
            resolved[key] = ival
        elif kind == "float":
            fval = _finite_float(raw, _finite_float(field.get("default"), 0.0))
            if field.get("min") is not None:
                fval = max(float(field["min"]), fval)
            if field.get("max") is not None:
                fval = min(float(field["max"]), fval)
            inputs[iname] = round(fval, 4)
            resolved[key] = inputs[iname]
        elif kind == "bool":
            bval = _parse_bool(raw, default=_parse_bool(field.get("default"), False))
            inputs[iname] = bval
            resolved[key] = bval
        else:
            sval = "" if raw is None else str(raw)
            inputs[iname] = sval
            resolved[key] = sval
            if kind == "image" and field.get("optional") and not sval.strip():
                optional_empty_image_nids.append(nid)

    # Apply structural rewires after scalar values are patched
    for field, raw in deferred_rewires:
        key = str(field["key"])
        virtual = field.get("virtual")
        if virtual == "upscale_branch":
            mode = str(raw or field.get("default") or "scale").strip()
            if mode not in {"scale", "max_dim"}:
                mode = "scale"
            resolved[key] = mode
            s_nid = str(field.get("scale_node_id") or "")
            m_nid = str(field.get("max_dim_node_id") or "")
            if mode == "max_dim" and s_nid and m_nid and m_nid in patched:
                _rewire_node_output(patched, s_nid, [m_nid, 0])
                patched.pop(s_nid, None)
            elif mode == "scale" and s_nid and m_nid and s_nid in patched:
                _rewire_node_output(patched, m_nid, [s_nid, 0])
                patched.pop(m_nid, None)
        elif virtual == "pre_upscale_bypass":
            enabled = _parse_bool(raw, default=_parse_bool(field.get("default"), True))
            resolved[key] = enabled
            if not enabled:
                nid = str(field.get("node_id") or "")
                up_nid = str(field.get("upscale_node_id") or "")
                loader_nid = str(field.get("loader_node_id") or "")
                orig_ref = field.get("orig_image_ref")
                if nid in patched and isinstance(orig_ref, list) and len(orig_ref) == 2:
                    node_inputs = patched[nid].get("inputs")
                    if isinstance(node_inputs, dict):
                        node_inputs["image"] = list(orig_ref)
                if up_nid and not _is_node_referenced(patched, up_nid, ignore_nids={up_nid}):
                    patched.pop(up_nid, None)
                if loader_nid and not _is_node_referenced(patched, loader_nid, ignore_nids={loader_nid}):
                    patched.pop(loader_nid, None)

    for dead_img_nid in optional_empty_image_nids:
        _prune_node_and_links(patched, dead_img_nid)

    return patched, resolved, used_seed


def _apply_fixed_slot_around_marker(marker: str, slot: Any) -> str:
    if not isinstance(slot, Mapping) or not slot.get("enabled"):
        return marker
    sep_map = {"comma": ", ", "newline": "\n", "space": " "}
    sep = sep_map.get(str(slot.get("separator") or "comma"), ", ")
    prefix = str(slot.get("prefix") or "").strip()
    suffix = str(slot.get("suffix") or "").strip()
    legacy_text = str(slot.get("text") or "").strip()
    if not prefix and not suffix and legacy_text:
        if str(slot.get("position") or "prefix") == "suffix":
            suffix = legacy_text
        else:
            prefix = legacy_text
    parts = [p for p in (prefix, marker, suffix) if p]
    return sep.join(parts) if parts else marker


def build_tavern_template(
    graph: Mapping[str, Any],
    *,
    custom_fields: list[dict[str, Any]] | None = None,
    fixed_prompts: Mapping[str, Any] | None = None,
    include_fixed_prompts: bool = True,
) -> dict[str, Any]:
    """Convert an executable ComfyUI API graph into a SillyTavern placeholder template JSON.

    Replaces auto-detected positive/negative prompts, width, height, and seed inputs with
    SillyTavern standard markers (`%prompt%`, `%negative_prompt%`, `%width%`, `%height%`, `%seed%`).
    """
    extracted = inspect_api_graph_form(graph, custom_fields=custom_fields)
    fields = extracted["fields"]
    patched = copy.deepcopy(dict(graph))

    marker_by_key = {
        "positive_prompt": "%prompt%",
        "negative_prompt": "%negative_prompt%",
        "width": "%width%",
        "height": "%height%",
        "seed": "%seed%",
    }
    replaced: list[str] = []
    replaced_keys: set[str] = set()

    for field in fields:
        key = str(field.get("key") or "")
        marker = marker_by_key.get(key)
        if not marker or key in replaced_keys:
            continue
        nid = str(field["node_id"])
        iname = str(field["input_name"])
        if nid not in patched or not isinstance(patched[nid], Mapping):
            continue
        inputs = patched[nid].get("inputs")
        if not isinstance(inputs, dict) or iname not in inputs or _connected(inputs[iname]):
            continue

        if key == "positive_prompt" and include_fixed_prompts and isinstance(fixed_prompts, Mapping):
            inputs[iname] = _apply_fixed_slot_around_marker(marker, fixed_prompts.get("positive"))
        elif key == "negative_prompt" and include_fixed_prompts and isinstance(fixed_prompts, Mapping):
            inputs[iname] = _apply_fixed_slot_around_marker(marker, fixed_prompts.get("negative"))
        else:
            inputs[iname] = marker

        replaced_keys.add(key)
        replaced.append(marker)

    missing = [m for k, m in marker_by_key.items() if k not in replaced_keys]
    return {
        "template": patched,
        "replaced": replaced,
        "missing": missing,
    }
