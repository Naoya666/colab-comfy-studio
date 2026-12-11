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
_VIDEO_LOAD_HINTS = ("loadvideo", "vhs_loadvideo", "vhs_loadvideoupload")
_H3_VIDEO_NODES = ("MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo")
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
_H3_MAX_FRAMES = 3609  # 5 + 17 * 212
_H3_MAX_KEYFRAMES = 9
_H3_MAX_REF_IMAGES = 9

_VIDEO_CRF_OPTIONS = ["12", "15", "18", "22"]
_VIDEO_CRF_LABELS = {
    "12": "CRF 12 · 近无损母版（文件较大）",
    "15": "CRF 15 · 极高画质（推荐）",
    "18": "CRF 18 · 高画质均衡",
    "22": "CRF 22 · 轻量压缩",
}


def align_h3_length(frames: int) -> int:
    """Align requested H3 video frames upward to ComfyUI MiniMaxH3's 17k+5 constraint."""
    raw = max(5, int(round(frames)))
    aligned = 5 + 17 * max(0, math.ceil((raw - 5) / 17.0 - 1e-9))
    return min(_H3_MAX_FRAMES, max(5, aligned))


def align_multiple_of(value: int, step: int, *, lo: int = 64, hi: int = 4096) -> int:
    """Round an integer to the nearest multiple of `step`, clamped within [lo, hi]."""
    step = max(1, int(step))
    rounded = int(round(value / step)) * step
    if rounded < lo:
        rounded = math.ceil(lo / step) * step
    if rounded > hi:
        rounded = (hi // step) * step
    return max(lo, min(hi, rounded))


def parse_h3_continue_frames(value: Any, length: int) -> int:
    """Normalize H3 continuation overlap frames to 17k+5 (e.g. 5 or 22) strictly smaller than `length`."""
    if value in (None, ""):
        return 5 if length > 5 else 5
    try:
        if isinstance(value, bool):
            return 5
        frames = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        return 5
    if frames < 5:
        frames = 5
    if (frames - 5) % 17 != 0:
        frames = align_h3_length(frames)
    while frames >= length and frames > 5:
        frames -= 17
    return max(5, frames)


def compute_h3_keyframe_indices(
    count: int,
    length: int,
    *,
    continue_mode: bool = False,
    continue_frames: int = 5,
    custom_frames: list[Any] | None = None,
) -> list[int]:
    """Compute anchor frame indices (0 .. length-1) for 1..9 H3 keyframes."""
    if count <= 0:
        return []
    length = max(2, int(length))
    if continue_mode:
        if count == 1:
            auto = [length - 1]
        else:
            auto = [round((i + 1) * (length - 1) / count) for i in range(count)]
            min_idx = min(length - 1, max(1, int(continue_frames)))
            for i in range(count):
                floor = min_idx if i == 0 else min(length - 1, auto[i - 1] + 1)
                if auto[i] < floor:
                    auto[i] = floor
            auto[-1] = length - 1
    else:
        if count == 1:
            auto = [0]
        else:
            auto = [round(i * (length - 1) / (count - 1)) for i in range(count)]

    if not isinstance(custom_frames, list) or len(custom_frames) != count:
        return auto
    min_allowed = min(length - 1, max(1, int(continue_frames))) if continue_mode else 0
    resolved: list[int] = []
    for i, raw in enumerate(custom_frames):
        if raw in (None, ""):
            idx = auto[i]
        else:
            try:
                if isinstance(raw, bool):
                    idx = auto[i]
                else:
                    idx = int(round(float(raw)))
            except (TypeError, ValueError, OverflowError):
                idx = auto[i]
            if idx < 0:
                idx = length + idx
        idx = max(min_allowed, min(length - 1, idx))
        resolved.append(idx)
    return resolved


def parse_video_crf(value: Any, default: int = 15) -> int:
    """Clamp video export CRF into [0, 30] (lower = higher visual quality)."""
    if value in (None, "") or isinstance(value, bool):
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(numeric):
        return default
    return max(0, min(30, int(round(numeric))))


def _find_input_spec(schema: Any, key: str) -> Any:
    if not isinstance(schema, Mapping):
        return None
    for group in ("required", "optional"):
        group_dict = schema.get(group)
        if isinstance(group_dict, Mapping) and key in group_dict:
            return group_dict[key]
    return schema.get(key)


def _dynamic_option_inputs(spec: Any, option_key: str) -> Mapping[str, Any] | None:
    if not (isinstance(spec, (list, tuple)) and len(spec) >= 2):
        return None
    if spec[0] != "COMFY_DYNAMICCOMBO_V3" or not isinstance(spec[1], Mapping):
        return None
    for option in spec[1].get("options") or []:
        if isinstance(option, Mapping) and option.get("key") == option_key:
            inps = option.get("inputs")
            return inps if isinstance(inps, Mapping) else {}
    return None


def save_video_supports_h264_crf(object_info: Mapping[str, Any] | None) -> bool:
    """Return True when ComfyUI's SaveVideo exposes DynamicCombo mp4 -> h264 -> re-encode -> crf."""
    if not isinstance(object_info, Mapping):
        return False
    sv_info = object_info.get("SaveVideo")
    if not isinstance(sv_info, Mapping):
        return False
    if sv_info.get("__supports_h264_crf") is True:
        return True
    schema = sv_info.get("input")
    fmt_spec = _find_input_spec(schema, "format")
    mp4_inputs = _dynamic_option_inputs(fmt_spec, "mp4")
    codec_spec = _find_input_spec(mp4_inputs, "codec")
    h264_inputs = _dynamic_option_inputs(codec_spec, "h264")
    encoding_spec = _find_input_spec(h264_inputs, "encoding")
    reencode_inputs = _dynamic_option_inputs(encoding_spec, "re-encode")
    return _find_input_spec(reencode_inputs, "crf") is not None


def adapt_save_video_graph(
    prompt: dict[str, dict[str, Any]],
    object_info: Mapping[str, Any] | None,
    *,
    crf: Any = 15,
) -> dict[str, dict[str, Any]]:
    """Upgrade SaveVideo nodes from format=auto to H.264 re-encode with CRF when supported."""
    if not save_video_supports_h264_crf(object_info):
        return prompt
    target_crf = float(parse_video_crf(crf, default=15))
    for node in prompt.values():
        if not isinstance(node, dict) or node.get("class_type") != "SaveVideo":
            continue
        inputs = node.setdefault("inputs", {})
        if not isinstance(inputs, dict):
            continue
        fmt_val = inputs.get("format", "auto")
        codec_val = inputs.get("format.codec", inputs.get("codec", "auto"))
        if fmt_val in ("auto", "mp4") and codec_val in ("auto", "h264"):
            inputs["format"] = "mp4"
            inputs["format.codec"] = "h264"
            inputs.pop("codec", None)
            inputs["format.codec.encoding"] = "re-encode"
            inputs["format.codec.encoding.crf"] = target_crf
    return prompt


def detect_video_profile(graph: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Inspect a ComfyUI API graph for MiniMax H3, SeedVR2 Video, and SaveVideo capabilities."""
    h3_i2v = False
    h3_ref = False
    has_load_video = False
    has_save_video = False
    has_seedvr2 = False
    for node in graph.values():
        if not isinstance(node, Mapping):
            continue
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        if cls == "MiniMaxH3ImageToVideo":
            h3_i2v = True
        elif cls == "MiniMaxH3ReferenceToVideo":
            h3_ref = True
        elif cls == "SaveVideo":
            has_save_video = True
        if cls.startswith("SeedVR2"):
            has_seedvr2 = True
        if any(h in cls_l for h in _VIDEO_LOAD_HINTS):
            has_load_video = True
    h3_mode: str | None = None
    if h3_i2v:
        h3_mode = "continue" if has_load_video else "keyframes"
    elif h3_ref:
        h3_mode = "ref"
    return {
        "h3_mode": h3_mode,
        "has_load_video": has_load_video,
        "has_save_video": has_save_video,
        "seedvr2_video": bool(has_seedvr2 and has_load_video),
        "default_fps": 24.0 if h3_mode else None,
        "max_keyframes": (_H3_MAX_KEYFRAMES - 1) if h3_mode == "continue" else (_H3_MAX_KEYFRAMES if h3_mode == "keyframes" else 0),
        "max_ref_images": _H3_MAX_REF_IMAGES if h3_mode == "ref" else 0,
    }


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
            entry: dict[str, Any] = {"input": slim_inp}
            if cls_name == "SaveVideo" and save_video_supports_h264_crf({cls_name: info}):
                entry["__supports_h264_crf"] = True
            slim[cls_name] = entry
        elif cls_name == "SaveVideo" and save_video_supports_h264_crf({cls_name: info}):
            slim[cls_name] = {"input": {}, "__supports_h264_crf": True}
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
    video_profile = detect_video_profile(graph)
    h3_mode = video_profile["h3_mode"]
    has_load_video = video_profile["has_load_video"]
    has_save_video = video_profile["has_save_video"]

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

    # Pass 2b: Video inputs (LoadVideo / VHS_LoadVideo)
    vid_idx = 0
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        if not any(h in cls_l for h in _VIDEO_LOAD_HINTS):
            continue
        v_input_key = "file" if "file" in inputs else ("video" if "video" in inputs else None)
        if not v_input_key or _connected(inputs[v_input_key]):
            continue
        vid_idx += 1
        meta_title = (node.get("_meta") or {}).get("title") if isinstance(node.get("_meta"), Mapping) else None
        has_custom_title = isinstance(meta_title, str) and bool(meta_title.strip()) and meta_title.strip().lower() != cls_l
        title = _node_title(node, nid)
        default_vid = str(inputs[v_input_key] or "")
        is_optional = (default_vid == "") or ("可选" in title) or ("optional" in title.lower())
        _add_field(
            key=f"video_{nid}",
            node_id=nid,
            class_type=cls,
            node_title=title,
            input_name=v_input_key,
            label=title if (has_custom_title or vid_idx > 1) else "源视频",
            kind="video",
            default=default_vid,
            section="video",
            optional=is_optional,
        )

    # Pass 3: Dimensions (width, height) & video/motion options
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        title = _node_title(node, nid)
        is_h3_node = cls in _H3_VIDEO_NODES
        is_latent = any(h in cls_l for h in _LATENT_NODE_HINTS) or (
            "width" in inputs
            and "height" in inputs
            and isinstance(inputs.get("width"), int)
            and not isinstance(inputs.get("width"), bool)
            and isinstance(inputs.get("height"), int)
            and not isinstance(inputs.get("height"), bool)
        )
        if is_latent:
            dim_min = 256 if is_h3_node else 64
            dim_max = 1920 if is_h3_node else 4096
            dim_step = 32 if is_h3_node else 8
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
                    min_val=dim_min,
                    max_val=dim_max,
                    step=dim_step,
                    tooltip="MiniMax H3 要求宽高必须为 32 的正整数倍（提交时自动对齐）。" if is_h3_node else None,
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
                    min_val=dim_min,
                    max_val=dim_max,
                    step=dim_step,
                    tooltip="MiniMax H3 要求宽高必须为 32 的正整数倍（提交时自动对齐）。" if is_h3_node else None,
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
                # Avoid false-positive "duration" on audio-trim/utility nodes (e.g. TrimAudioDuration in minimax-h3-continue)
                if vkey == "duration" and ("audio" in cls_l or "trim" in cls_l):
                    continue
                claimed_roles.add(vkey)
                if vkey == "length" and is_h3_node:
                    _add_field(
                        key=vkey,
                        node_id=nid,
                        class_type=cls,
                        node_title=title,
                        input_name=vkey,
                        label="视频帧数（17k+5 · 24fps）",
                        kind="int",
                        default=align_h3_length(int(val)),
                        section="options",
                        min_val=5,
                        max_val=_H3_MAX_FRAMES,
                        step=17,
                        quick_values=[124, 192, 243, 294, 362],
                        tooltip="MiniMax H3 基准帧率为 24fps，帧数自动向上对齐为 17k+5（124≈5.2s / 192=8s / 243≈10.1s / 294≈12.3s / 362≈15.1s）。",
                    )
                else:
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
            quick_values=(
                [1280, 1920, 2560, 3840]
                if has_load_video
                else ([2048, 2560, 3072, 4096, 6144] if is_post_4x_model else [1536, 2048, 2560, 3072, 4096])
            ),
            visible_when={"key": "upscale_mode", "equals": "max_dim"},
            tooltip="按比例缩放并锁定输出画面的最长边像素值。",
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

    # Pass 3.6: H3 continuation overlap, SeedVR2 video tiled sync, and SaveVideo CRF quality
    if h3_mode == "continue":
        first_i2v_nid = next((nid for nid, n in ordered if str(n.get("class_type") or "") == "MiniMaxH3ImageToVideo"), "")
        if first_i2v_nid:
            _add_field(
                key="h3_continue_frames",
                node_id=first_i2v_nid,
                class_type="MiniMaxH3ImageToVideo",
                node_title="尾段惯性续写重叠帧",
                input_name="h3_continue_frames",
                label="尾段重叠惯性帧数",
                kind="select",
                default="5",
                section="options",
                options=["5", "22"],
                option_labels={
                    "5": "5 帧（约 0.21s · 推荐）",
                    "22": "22 帧（约 0.92s · 强惯性）",
                },
                virtual="h3_continue_frames",
                tooltip="提取上一段视频末尾的 5 帧或 22 帧（及对应音频尾段）锚定到新片段开头，延续动作速度与镜头惯性。",
                allow_duplicate_target=True,
            )

    if has_seedvr2_nodes and has_load_video:
        tiled_nids = [
            nid
            for nid, n in ordered
            if str(n.get("class_type") or "") in {"VAEEncodeTiled", "VAEDecodeTiled"}
            and isinstance((n.get("inputs") or {}).get("temporal_size"), int)
        ]
        if tiled_nids:
            ref_inputs = graph[tiled_nids[0]].get("inputs") or {}
            _add_field(
                key="seedvr2_temporal_size",
                node_id=tiled_nids[0],
                class_type="VAEEncodeTiled",
                node_title="时序分块大小",
                input_name="temporal_size",
                label="时序分块帧数（Temporal Size）",
                kind="int",
                default=int(ref_inputs.get("temporal_size", 32)),
                section="options",
                min_val=8,
                max_val=128,
                step=8,
                quick_values=[16, 32, 64],
                virtual="seedvr2_tiled_sync",
                extra_meta={"sync_node_ids": tiled_nids, "sync_input_name": "temporal_size"},
                tooltip="同步控制编解码 VAE 的时序分块大小：16 省显存（T4/L4）、32 均衡（L4 推荐）、64 更高时序一致性（A100/H100）。",
                allow_duplicate_target=True,
            )
            if isinstance(ref_inputs.get("tile_size"), int):
                _add_field(
                    key="seedvr2_tile_size",
                    node_id=tiled_nids[0],
                    class_type="VAEEncodeTiled",
                    node_title="空间分块大小",
                    input_name="tile_size",
                    label="空间分块尺寸（Tile Size）",
                    kind="int",
                    default=int(ref_inputs.get("tile_size", 512)),
                    section="options",
                    min_val=256,
                    max_val=1536,
                    step=64,
                    quick_values=[384, 512, 768, 1024],
                    virtual="seedvr2_tiled_sync",
                    extra_meta={"sync_node_ids": tiled_nids, "sync_input_name": "tile_size"},
                    tooltip="同步控制编解码 VAE 的空间分块尺寸：越小越省显存，越大接缝越少。",
                    allow_duplicate_target=True,
                )

    if has_save_video:
        first_sv_nid = next((nid for nid, n in ordered if str(n.get("class_type") or "") == "SaveVideo"), "")
        if first_sv_nid:
            _add_field(
                key="video_crf",
                node_id=first_sv_nid,
                class_type="SaveVideo",
                node_title="视频导出画质（CRF）",
                input_name="video_crf",
                label="视频导出画质（H.264 CRF）",
                kind="select",
                default="15",
                section="options",
                options=list(_VIDEO_CRF_OPTIONS),
                option_labels=dict(_VIDEO_CRF_LABELS),
                virtual="save_video_crf",
                tooltip="数值越低画质越锐利（体积更大）；ComfyUI 支持动态 H.264 重编码时自动生效，推荐 CRF 15。",
                allow_duplicate_target=True,
            )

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
        "video_profile": video_profile,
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


def _next_unique_node_id(graph: Mapping[str, Any], prefix: str) -> str:
    ident = prefix
    while ident in graph:
        ident += "_"
    return ident


def _apply_h3_dynamic_graph_rules(
    patched: dict[str, dict[str, Any]],
    values: Mapping[str, Any],
    resolved: dict[str, Any],
    *,
    video_profile: Mapping[str, Any],
) -> None:
    """Enforce H3 32px/17k+5 constraints, continuation overlap frames, multi-keyframe AddGuide, and 1..9 Ref2V."""
    h3_mode = video_profile.get("h3_mode")
    if not h3_mode:
        return

    h3_i2v_nids = [nid for nid, n in patched.items() if isinstance(n, dict) and n.get("class_type") == "MiniMaxH3ImageToVideo"]
    h3_ref_nids = [nid for nid, n in patched.items() if isinstance(n, dict) and n.get("class_type") == "MiniMaxH3ReferenceToVideo"]
    h3_all_nids = h3_i2v_nids + h3_ref_nids

    effective_length = 124
    for nid in h3_all_nids:
        inputs = patched[nid].get("inputs")
        if not isinstance(inputs, dict):
            continue
        if isinstance(inputs.get("width"), int) and not isinstance(inputs["width"], bool):
            aligned_w = align_multiple_of(inputs["width"], 32, lo=256, hi=1920)
            inputs["width"] = aligned_w
            if "width" in resolved:
                resolved["width"] = aligned_w
        if isinstance(inputs.get("height"), int) and not isinstance(inputs["height"], bool):
            aligned_h = align_multiple_of(inputs["height"], 32, lo=256, hi=1920)
            inputs["height"] = aligned_h
            if "height" in resolved:
                resolved["height"] = aligned_h
        if isinstance(inputs.get("length"), int) and not isinstance(inputs["length"], bool):
            aligned_len = align_h3_length(inputs["length"])
            inputs["length"] = aligned_len
            effective_length = aligned_len
            if "length" in resolved:
                resolved["length"] = aligned_len

    # Route B: continuation overlap frames (5 / 22 -> ImageFromBatch + TrimAudioDuration)
    continue_frames = 5
    if h3_mode == "continue":
        continue_frames = parse_h3_continue_frames(values.get("h3_continue_frames", resolved.get("h3_continue_frames", 5)), effective_length)
        resolved["h3_continue_frames"] = str(continue_frames)
        cf_sec = round(continue_frames / 24.0, 4)
        for node in patched.values():
            if not isinstance(node, dict):
                continue
            cls = node.get("class_type")
            inputs = node.get("inputs")
            if not isinstance(inputs, dict):
                continue
            if cls == "ImageFromBatch":
                img_link = inputs.get("image")
                if _connected(img_link) and (patched.get(str(img_link[0])) or {}).get("class_type") == "GetVideoComponents":
                    inputs["batch_index"] = -continue_frames
                    inputs["length"] = continue_frames
            elif cls == "TrimAudioDuration":
                aud_link = inputs.get("audio")
                if _connected(aud_link) and (patched.get(str(aud_link[0])) or {}).get("class_type") == "GetVideoComponents":
                    inputs["start_index"] = -cf_sec
                    inputs["duration"] = cf_sec

    # Dynamic 1..9 reference images for MiniMaxH3ReferenceToVideo
    raw_refs = values.get("h3_ref_images")
    if h3_mode == "ref" and isinstance(raw_refs, list):
        clean_refs = [str(item).strip() for item in raw_refs if isinstance(item, str) and item.strip()][:_H3_MAX_REF_IMAGES]
        if clean_refs:
            resolved["h3_ref_images"] = clean_refs
            old_loads: set[str] = set()
            for nid in h3_ref_nids:
                inputs = patched[nid].get("inputs")
                if not isinstance(inputs, dict):
                    continue
                for key in list(inputs):
                    if key == "ref_images" or key.startswith("ref_images.ref_image_"):
                        link = inputs[key]
                        if _connected(link):
                            old_loads.add(str(link[0]))
                        del inputs[key]
                for index, img_name in enumerate(clean_refs):
                    load_id = _next_unique_node_id(patched, f"h3_ref_{nid}_{index}")
                    patched[load_id] = {
                        "class_type": "LoadImage",
                        "inputs": {"image": img_name},
                        "_meta": {"title": f"参考图 {index + 1} (<Picture {index + 1}>)"},
                    }
                    inputs[f"ref_images.ref_image_{index}"] = [load_id, 0]
            for old_nid in old_loads:
                if (patched.get(old_nid) or {}).get("class_type") == "LoadImage" and not _is_node_referenced(patched, old_nid, ignore_nids={old_nid}):
                    patched.pop(old_nid, None)

    # Dynamic 1..9 keyframes (Route A) or 0..8 target keyframes (Route B) via MiniMaxH3AddGuide
    raw_kfs = values.get("h3_keyframes")
    if h3_mode in {"keyframes", "continue"} and isinstance(raw_kfs, list):
        max_kfs = (_H3_MAX_KEYFRAMES - 1) if h3_mode == "continue" else _H3_MAX_KEYFRAMES
        kf_images: list[str] = []
        raw_custom_frames: list[Any] = []
        has_custom_frame_specs = False
        for item in raw_kfs:
            if len(kf_images) >= max_kfs:
                break
            if isinstance(item, Mapping):
                img_s = str(item.get("image") or "").strip()
                if not img_s:
                    continue
                kf_images.append(img_s)
                fidx = item.get("frame_idx")
                raw_custom_frames.append(fidx)
                if fidx not in (None, ""):
                    has_custom_frame_specs = True
            elif isinstance(item, str) and item.strip():
                kf_images.append(item.strip())
                raw_custom_frames.append(None)

        explicit_frames = values.get("h3_keyframe_frames")
        custom_frames: list[Any] | None = None
        if isinstance(explicit_frames, list) and len(explicit_frames) == len(kf_images):
            custom_frames = explicit_frames
        elif has_custom_frame_specs and len(raw_custom_frames) == len(kf_images):
            custom_frames = raw_custom_frames

        should_apply_kfs = bool(kf_images) or h3_mode == "continue"
        if should_apply_kfs:
            indices = compute_h3_keyframe_indices(
                len(kf_images),
                effective_length,
                continue_mode=(h3_mode == "continue"),
                continue_frames=continue_frames,
                custom_frames=custom_frames,
            )
            resolved["h3_keyframes"] = [
                {"image": img_name, "frame_idx": fidx}
                for img_name, fidx in zip(kf_images, indices)
            ]
            old_loads = set()
            for nid in h3_i2v_nids:
                inputs = patched[nid].get("inputs")
                if not isinstance(inputs, dict):
                    continue
                clear_keys = ("last_frame",) if h3_mode == "continue" else ("first_frame", "last_frame")
                for key in clear_keys:
                    link = inputs.pop(key, None)
                    if _connected(link):
                        old_loads.add(str(link[0]))
                if not kf_images:
                    continue
                # Find tail of any existing MiniMaxH3AddGuide chain attached to this I2V node.
                cond_ref: list[Any] = [nid, 0]
                visited = {nid}
                while True:
                    nxt = next(
                        (
                            k
                            for k, n in patched.items()
                            if k not in visited
                            and isinstance(n, dict)
                            and n.get("class_type") == "MiniMaxH3AddGuide"
                            and (n.get("inputs") or {}).get("positive") == cond_ref
                        ),
                        None,
                    )
                    if not nxt:
                        break
                    visited.add(nxt)
                    cond_ref = [nxt, 0]
                consumers: list[tuple[str, str]] = []
                for cid, cnode in patched.items():
                    cinputs = cnode.get("inputs") if isinstance(cnode, dict) else None
                    if not isinstance(cinputs, dict):
                        continue
                    for cfield, cval in cinputs.items():
                        if cval == cond_ref:
                            consumers.append((cid, cfield))
                vae_ref = copy.deepcopy(inputs.get("vae"))
                used_first = False
                used_last = False
                current_cond = cond_ref
                for idx, (img_name, frame_idx) in enumerate(zip(kf_images, indices)):
                    load_id = _next_unique_node_id(patched, f"h3_kf_{nid}_{idx}")
                    patched[load_id] = {
                        "class_type": "LoadImage",
                        "inputs": {"image": img_name},
                        "_meta": {"title": f"关键帧 #{idx + 1} (第 {frame_idx} 帧)"},
                    }
                    if h3_mode != "continue" and frame_idx == 0 and not used_first:
                        inputs["first_frame"] = [load_id, 0]
                        used_first = True
                    elif frame_idx == effective_length - 1 and not used_last:
                        inputs["last_frame"] = [load_id, 0]
                        used_last = True
                    else:
                        guide_id = _next_unique_node_id(patched, f"h3_guide_{nid}_{idx}")
                        guide_inputs: dict[str, Any] = {
                            "positive": list(current_cond),
                            "latent": [nid, 1],
                            "image": [load_id, 0],
                            "frame_idx": int(frame_idx),
                        }
                        if vae_ref is not None:
                            guide_inputs["vae"] = copy.deepcopy(vae_ref)
                        patched[guide_id] = {
                            "class_type": "MiniMaxH3AddGuide",
                            "inputs": guide_inputs,
                            "_meta": {"title": f"时间轴锚定帧 #{frame_idx}"},
                        }
                        current_cond = [guide_id, 0]
                if current_cond != cond_ref:
                    for cid, cfield in consumers:
                        patched[cid]["inputs"][cfield] = list(current_cond)
            for old_nid in old_loads:
                if (patched.get(old_nid) or {}).get("class_type") == "LoadImage" and not _is_node_referenced(patched, old_nid, ignore_nids={old_nid}):
                    patched.pop(old_nid, None)


def apply_form_values(
    graph: Mapping[str, Mapping[str, Any]],
    fields: list[Mapping[str, Any]],
    values: Mapping[str, Any],
    *,
    randomize_seed: bool = False,
    object_info: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], int | None]:
    """Return (patched_graph, resolved_values, used_seed) without mutating the source graph."""
    patched = copy.deepcopy(dict(graph))
    resolved: dict[str, Any] = {}
    used_seed: int | None = None
    deferred_rewires: list[tuple[Mapping[str, Any], Any]] = []
    optional_empty_media_nids: list[str] = []
    video_profile = detect_video_profile(patched)
    requested_video_crf: Any = None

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

        if virtual == "h3_continue_frames":
            resolved[key] = str(raw if raw not in (None, "") else field.get("default", "5"))
            continue

        if virtual == "save_video_crf":
            crf_int = parse_video_crf(raw, default=parse_video_crf(field.get("default"), default=15))
            resolved[key] = str(crf_int)
            requested_video_crf = crf_int
            continue

        if virtual == "seedvr2_tiled_sync":
            ival = _finite_int(raw, _finite_int(field.get("default"), 32))
            if field.get("min") is not None:
                ival = max(int(field["min"]), ival)
            if field.get("max") is not None:
                ival = min(int(field["max"]), ival)
            sync_name = str(field.get("sync_input_name") or iname)
            for snid in field.get("sync_node_ids") or [nid]:
                snode = patched.get(str(snid))
                if isinstance(snode, dict) and isinstance(snode.get("inputs"), dict) and sync_name in snode["inputs"]:
                    snode["inputs"][sync_name] = ival
            resolved[key] = ival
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
                    elif isinstance(raw, int):
                        parsed_seed = raw
                    elif isinstance(raw, str) and re.fullmatch(r"[+-]?\d+", raw.strip()):
                        parsed_seed = int(raw.strip())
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
            if kind in {"image", "video"} and field.get("optional") and not sval.strip():
                optional_empty_media_nids.append(nid)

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

    for dead_nid in optional_empty_media_nids:
        _prune_node_and_links(patched, dead_nid)

    _apply_h3_dynamic_graph_rules(patched, values, resolved, video_profile=video_profile)

    if video_profile["has_save_video"] and object_info is not None:
        crf_val = requested_video_crf if requested_video_crf is not None else values.get("video_crf", 15)
        adapt_save_video_graph(patched, object_info, crf=crf_val)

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
    include_nl: bool = False,
    prompt_placeholder: str | None = None,
) -> dict[str, Any]:
    """Convert an executable ComfyUI API graph into a SillyTavern placeholder template JSON.

    Replaces auto-detected positive/negative prompts, width, height, and seed inputs with
    SillyTavern standard markers (`%prompt%`, `%negative_prompt%`, `%width%`, `%height%`, `%seed%`).
    When ``include_nl=True``, injects ``%prompt%\\n%nl%`` for dual-channel Tavern plugins unless
    an explicit ``prompt_placeholder`` is provided.
    """
    extracted = inspect_api_graph_form(graph, custom_fields=custom_fields)
    fields = extracted["fields"]
    patched = copy.deepcopy(dict(graph))

    pos_marker = (
        prompt_placeholder.strip()
        if isinstance(prompt_placeholder, str) and prompt_placeholder.strip()
        else ("%prompt%\n%nl%" if include_nl else "%prompt%")
    )
    marker_by_key = {
        "positive_prompt": pos_marker,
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
