"""Lightweight form-schema extraction and parameter binding for Native ComfyUI API workflows."""

from __future__ import annotations

import copy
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

_SKIP_CANDIDATE_KEYS = frozenset({
    "ckpt_name",
    "unet_name",
    "vae_name",
    "clip_name",
    "clip_name1",
    "clip_name2",
    "lora_name",
    "control_net_name",
    "model_name",
    "filename_prefix",
})

_SAFE_SEED_MAX = 2**50 - 1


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
        pinned: bool = False,
    ) -> None:
        target = (node_id, input_name)
        if target in seen_targets:
            return
        seen_targets.add(target)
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
        if min_val is not None:
            entry["min"] = min_val
        if max_val is not None:
            entry["max"] = max_val
        if step is not None:
            entry["step"] = step
        if options:
            entry["options"] = options
        fields.append(entry)

    def _lookup_options(class_type: str, input_name: str) -> list[str] | None:
        if not isinstance(object_info, Mapping):
            return None
        info = object_info.get(class_type)
        if not isinstance(info, Mapping):
            return None
        inp = info.get("input")
        if not isinstance(inp, Mapping):
            return None
        for bucket in ("required", "optional"):
            spec = (inp.get(bucket) or {}).get(input_name) if isinstance(inp.get(bucket), Mapping) else None
            if isinstance(spec, list) and spec and isinstance(spec[0], list):
                opts = [str(x) for x in spec[0] if isinstance(x, (str, int, float))]
                if opts:
                    return opts
        return None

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
                        default=inputs[text_field],
                        section="prompt",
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
                        default=inputs[text_field],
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

    # Pass 3: Dimensions (width, height, batch_size)
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        title = _node_title(node, nid)
        is_latent = any(h in cls_l for h in _LATENT_NODE_HINTS) or (
            "width" in inputs and "height" in inputs and isinstance(inputs.get("width"), int) and isinstance(inputs.get("height"), int)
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

    # Pass 4: Sampler & Guidance controls
    for nid, node in ordered:
        cls = str(node.get("class_type") or "")
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            continue
        title = _node_title(node, nid)
        is_sampler = any(h in cls_l for h in _SAMPLER_NODE_HINTS)
        is_guidance = any(h in cls_l for h in _GUIDANCE_NODE_HINTS)

        if is_sampler:
            if "seed" not in claimed_roles:
                for seed_key in ("seed", "noise_seed"):
                    val = inputs.get(seed_key)
                    if isinstance(val, int) and not isinstance(val, bool) and not _connected(val):
                        claimed_roles.add("seed")
                        _add_field(
                            key="seed",
                            node_id=nid,
                            class_type=cls,
                            node_title=title,
                            input_name=seed_key,
                            label="随机种子（Seed）",
                            kind="seed",
                            default=val,
                            section="sampler",
                            min_val=-1,
                            max_val=_SAFE_SEED_MAX,
                            step=1,
                        )
                        break

            if "steps" not in claimed_roles and isinstance(inputs.get("steps"), int) and not _connected(inputs["steps"]):
                claimed_roles.add("steps")
                _add_field(
                    key="steps",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="steps",
                    label="采样步数（Steps）",
                    kind="int",
                    default=inputs["steps"],
                    section="sampler",
                    min_val=1,
                    max_val=150,
                    step=1,
                )

            if "cfg" not in claimed_roles and isinstance(inputs.get("cfg"), (int, float)) and not isinstance(inputs.get("cfg"), bool) and not _connected(inputs["cfg"]):
                claimed_roles.add("cfg")
                _add_field(
                    key="cfg",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="cfg",
                    label="引导系数（CFG）",
                    kind="float",
                    default=float(inputs["cfg"]),
                    section="sampler",
                    min_val=0.0,
                    max_val=30.0,
                    step=0.5,
                )

            if "denoise" not in claimed_roles and isinstance(inputs.get("denoise"), (int, float)) and not isinstance(inputs.get("denoise"), bool) and not _connected(inputs["denoise"]):
                claimed_roles.add("denoise")
                _add_field(
                    key="denoise",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="denoise",
                    label="重绘幅度（Denoise）",
                    kind="float",
                    default=float(inputs["denoise"]),
                    section="sampler",
                    min_val=0.0,
                    max_val=1.0,
                    step=0.05,
                )

            if "sampler_name" not in claimed_roles and isinstance(inputs.get("sampler_name"), str) and not _connected(inputs["sampler_name"]):
                claimed_roles.add("sampler_name")
                opts = _lookup_options(cls, "sampler_name")
                _add_field(
                    key="sampler_name",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="sampler_name",
                    label="采样器",
                    kind="select" if opts else "text",
                    default=inputs["sampler_name"],
                    section="sampler",
                    options=opts,
                )

            if "scheduler" not in claimed_roles and isinstance(inputs.get("scheduler"), str) and not _connected(inputs["scheduler"]):
                claimed_roles.add("scheduler")
                opts = _lookup_options(cls, "scheduler")
                _add_field(
                    key="scheduler",
                    node_id=nid,
                    class_type=cls,
                    node_title=title,
                    input_name="scheduler",
                    label="调度器",
                    kind="select" if opts else "text",
                    default=inputs["scheduler"],
                    section="sampler",
                    options=opts,
                )

        if is_guidance and "guidance" not in claimed_roles:
            for gkey in ("guidance", "cfg"):
                val = inputs.get(gkey)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and not _connected(val):
                    claimed_roles.add("guidance")
                    _add_field(
                        key="guidance",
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
        for spec in custom_fields:
            if not isinstance(spec, Mapping):
                continue
            nid = str(spec.get("node_id") or "").strip()
            iname = str(spec.get("input_name") or "").strip()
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
            opts = _lookup_options(cls, iname)
            kind = str(spec.get("kind") or "").strip() or ("select" if opts else _infer_scalar_kind(iname, val))
            label = str(spec.get("label") or "").strip() or f"{title} · {iname}"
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

    # Build full list of scalar candidate inputs so users can pin any node field to the form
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
            if iname in _SKIP_CANDIDATE_KEYS:
                continue
            available_inputs.append({
                "node_id": nid,
                "class_type": cls,
                "node_title": title,
                "input_name": str(iname),
                "kind": _infer_scalar_kind(str(iname), val),
                "default": val,
                "already_exposed": (nid, str(iname)) in seen_targets,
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
