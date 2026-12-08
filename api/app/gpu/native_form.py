"""Form-schema extraction, object_info enrichment, and parameter binding for Native ComfyUI API workflows."""

from __future__ import annotations

import copy
import json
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
_LORA_NODE_HINTS = ("loraloader", "lora_loader", "power lora")
_GUIDANCE_NODE_HINTS = ("fluxguidance", "cfgguider", "basicguider")
_CLIP_SKIP_NODE_HINTS = ("clipsetlastlayer",)
_SAMPLING_SHIFT_HINTS = ("modelsampling",)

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
) -> dict[str, Any]:
    """Extract editable form fields and all scalar candidate inputs from a ComfyUI API graph."""
    ordered = _ordered_nodes(graph)
    prompt_roles = _find_prompt_roles(graph)

    fields: list[dict[str, Any]] = []
    seen_targets: set[tuple[str, str]] = set()
    claimed_roles: set[str] = set()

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
        tooltip: str | None = None,
        pinned: bool = False,
        is_json: bool = False,
    ) -> None:
        target = (node_id, input_name)
        if target in seen_targets:
            return
        seen_targets.add(target)
        spec = _lookup_spec(class_type, input_name)
        eff_options = options if options else spec.get("options")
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
        if eff_tip:
            entry["tooltip"] = eff_tip
        if is_json:
            entry["is_json"] = True
        fields.append(entry)

    # Pass 1: Prompt nodes (positive & negative)
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        if any(h in cls_l for h in _PROMPT_NODE_HINTS):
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

    # Pass 2: LoadImage / reference images
    img_idx = 0
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        if any(h in cls_l for h in _IMAGE_LOAD_HINTS) and "image" in inputs and not _connected(inputs["image"]):
            img_idx += 1
            title = _node_title(node, nid)
            _add_field(
                key=f"image_{nid}",
                node_id=nid,
                class_type=cls,
                node_title=title,
                input_name="image",
                label=title if img_idx > 1 else "参考图",
                kind="image",
                default=str(inputs["image"] or ""),
                section="image",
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
            and isinstance(inputs.get("height"), int)
        )
        if is_latent:
            if "width" not in claimed_roles and isinstance(inputs.get("width"), int) and not _connected(inputs["width"]):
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
            if "height" not in claimed_roles and isinstance(inputs.get("height"), int) and not _connected(inputs["height"]):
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
            for skey, slabel in (("shift", "采样偏移（Shift）"), ("max_shift", "最大偏移"), ("base_shift", "基础偏移")):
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

    for field in fields:
        key = str(field["key"])
        nid = str(field["node_id"])
        iname = str(field["input_name"])
        kind = str(field.get("kind") or "text")
        if nid not in patched or not isinstance(patched[nid], Mapping):
            continue
        inputs = patched[nid].get("inputs")
        if not isinstance(inputs, dict) or iname not in inputs or _connected(inputs[iname]):
            continue

        raw = values.get(key, field.get("default"))

        if kind == "seed":
            parsed_seed: int | None = None
            if raw is not None and raw != "":
                try:
                    parsed_seed = int(raw)
                except (TypeError, ValueError):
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
            try:
                ival = int(round(float(raw)))
            except (TypeError, ValueError):
                ival = int(field.get("default") or 0)
            if field.get("min") is not None:
                ival = max(int(field["min"]), ival)
            if field.get("max") is not None:
                ival = min(int(field["max"]), ival)
            inputs[iname] = ival
            resolved[key] = ival
        elif kind == "float":
            try:
                fval = float(raw)
            except (TypeError, ValueError):
                fval = float(field.get("default") or 0.0)
            if field.get("min") is not None:
                fval = max(float(field["min"]), fval)
            if field.get("max") is not None:
                fval = min(float(field["max"]), fval)
            inputs[iname] = round(fval, 4)
            resolved[key] = inputs[iname]
        elif kind == "bool":
            bval = bool(raw)
            inputs[iname] = bval
            resolved[key] = bval
        else:
            sval = "" if raw is None else str(raw)
            inputs[iname] = sval
            resolved[key] = sval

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
