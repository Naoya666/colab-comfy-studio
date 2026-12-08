"""Creation-mode workflow scaffold generator and native SillyTavern template helper."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

from . import model_dependencies as deps
from .comfy_core_nodes import COMFYUI_CORE_NODE_ALLOWLIST
from .manifest import _connected, _object_input, validate_manifest
from .model_sources import ModelError
from .native_config import RECOMMENDED_COMFY_COMMIT
from .runtime_worker import DRIVE_ID, REVIEWED_CUSTOM_NODES, SHA256

_DANGEROUS = {
    "python",
    "exec",
    "eval",
    "shell",
    "subprocess",
    "command",
    "bash",
    "powershell",
    "httprequest",
    "download",
    "websocket",
}

_CUSTOM_NODE_CLASS_PINS: dict[str, tuple[str, str]] = {
    "ConditioningKrea2Rebalance": (
        "https://github.com/huwhitememes/comfyui-krea2-conditioning",
        "729cda4fade982988a375b01928f515458407a5c",
    ),
    "MinimaxH3LatentUpscaler3DRefineHandoff": (
        "https://github.com/xmarre/Comfyui_Minimax_h3_latent_Upscaler-Plus",
        "1ddcc33e9b674aaabbccc3808fe36e1a47bdd36d",
    ),
}

_LEGACY_CORE_ALIASES = frozenset({"UpscaleModel"})

_DEFAULT_COMPUTE_SPEC = {
    "variant": "VARIANT_GPU",
    "accelerator": "L4",
    "shape": "SHAPE_STANDARD",
}

_SLUG_RE = re.compile(r"[^a-z0-9-]+")
_NEGATIVE_TITLE_RE = re.compile(r"neg|negative|反向|负面|不想要", re.IGNORECASE)
_PROMPT_NODE_HINTS = (
    "cliptextencode",
    "textencode",
    "prompt",
    "stringmultiline",
    "primitive",
)
_SAMPLER_NODE_HINTS = ("ksampler", "samplercustom", "randomnoise", "basicscheduler", "modelsampling")
_LATENT_NODE_HINTS = ("emptylatent", "emptysd3latent", "emptyflux", "emptyhunyuan", "emptyimage")
_VIDEO_NODE_HINTS = ("savevideo", "vhs_videocombine", "createvideo", "videolinear")


_WEIGHT_EXTS = (".safetensors", ".ckpt", ".gguf", ".pt", ".pth", ".bin", ".onnx")


def _friendly_model_display_name(raw_name: str | None, fallback: str) -> str:
    """Turn HF repo subpaths or filenames into clean human-friendly display names."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        return fallback
    cleaned = raw_name.strip()
    low = cleaned.lower()
    looks_like_path = ("\\" in cleaned) or ("/" in cleaned and " / " not in cleaned)
    has_weight_ext = low.endswith(_WEIGHT_EXTS)
    if looks_like_path or has_weight_ext:
        cleaned = PurePosixPath(cleaned.replace("\\", "/")).name
    low = cleaned.lower()
    for ext in _WEIGHT_EXTS:
        if low.endswith(ext):
            cleaned = cleaned[: -len(ext)]
            break
    cleaned = cleaned.strip()
    return cleaned or fallback


def _default_manifest_description(
    graph: Mapping[str, Mapping[str, Any]],
    *,
    modality: str,
    model_display_name: str,
    title: str,
) -> str:
    has_load_image = any(str(n.get("class_type") or "") == "LoadImage" for n in graph.values())
    if modality == "video":
        task = "图生视频" if has_load_image else "文生视频"
    else:
        task = "图生图" if has_load_image else "文生图"
    anchor = (model_display_name or title).strip()
    return f"基于 {anchor} 的{task}工作流" if anchor else f"{task}工作流"


def _slugify(value: str, fallback: str) -> str:
    cleaned = _SLUG_RE.sub("-", value.strip().lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return cleaned[:64] if cleaned else fallback


def extract_api_graph(payload: Any) -> dict[str, dict[str, Any]]:
    """Accept either a bare ComfyUI API prompt graph or a {\"prompt\": {...}} wrapper."""
    if not isinstance(payload, Mapping):
        raise ValueError("工作流必须是 JSON 对象")
    candidate = payload.get("prompt") if isinstance(payload.get("prompt"), Mapping) else payload
    if not isinstance(candidate, Mapping) or not candidate:
        raise ValueError("api_graph 不能为空")
    graph: dict[str, dict[str, Any]] = {}
    for raw_id, node in candidate.items():
        if not isinstance(node, Mapping) or not isinstance(node.get("class_type"), str) or not isinstance(node.get("inputs"), Mapping):
            raise ValueError(f"节点 {raw_id!r} 不是有效的 ComfyUI API 格式（请使用 Save (API Format) 导出）")
        graph[str(raw_id)] = copy.deepcopy(dict(node))
    return graph


def _graph_edges(graph: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    incoming: dict[str, list[dict]] = {nid: [] for nid in graph}
    outgoing: dict[str, list[dict]] = {nid: [] for nid in graph}
    for nid, node in graph.items():
        for field, value in (node.get("inputs") or {}).items():
            if _connected(value):
                src = str(value[0])
                slot = int(value[1])
                edge = {"from_node": src, "from_slot": slot, "to_node": nid, "to_input": field}
                incoming[nid].append(edge)
                if src in outgoing:
                    outgoing[src].append(edge)
    return incoming, outgoing


def classify_graph_nodes(graph: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Classify nodes into core / reviewed_custom / dangerous / unsupported_custom."""
    incoming, outgoing = _graph_edges(graph)
    core_nodes: list[dict[str, Any]] = []
    reviewed_custom_nodes: list[dict[str, Any]] = []
    dangerous_nodes: list[dict[str, Any]] = []
    unsupported_custom_nodes: list[dict[str, Any]] = []
    required_pins: list[dict[str, str]] = []
    seen_pins: set[tuple[str, str]] = set()

    for nid, node in sorted(graph.items(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else 10**9, kv[0])):
        cls = str(node["class_type"])
        compact = cls.lower().replace("_", "")
        meta = node.get("_meta") if isinstance(node.get("_meta"), Mapping) else {}
        entry = {
            "node_id": nid,
            "class_type": cls,
            "title": meta.get("title") if isinstance(meta.get("title"), str) else None,
        }
        if any(token in compact for token in _DANGEROUS):
            dangerous_nodes.append(entry)
        elif cls in COMFYUI_CORE_NODE_ALLOWLIST or cls in _LEGACY_CORE_ALIASES:
            core_nodes.append(entry)
        elif cls in _CUSTOM_NODE_CLASS_PINS:
            pin = _CUSTOM_NODE_CLASS_PINS[cls]
            reviewed_dir = REVIEWED_CUSTOM_NODES.get(pin)
            reviewed_custom_nodes.append({**entry, "repo": pin[0], "commit": pin[1], "dir": reviewed_dir})
            if reviewed_dir and pin not in seen_pins:
                seen_pins.add(pin)
                required_pins.append({"repo": pin[0], "commit": pin[1], "dir": reviewed_dir})
        else:
            scalar_inputs = {
                k: v for k, v in (node.get("inputs") or {}).items() if not _connected(v)
            }
            unsupported_custom_nodes.append(
                {
                    **entry,
                    "scalar_inputs": scalar_inputs,
                    "incoming_links": incoming.get(nid, []),
                    "outgoing_links": outgoing.get(nid, []),
                }
            )

    return {
        "core_nodes": core_nodes,
        "reviewed_custom_nodes": reviewed_custom_nodes,
        "dangerous_nodes": dangerous_nodes,
        "unsupported_custom_nodes": unsupported_custom_nodes,
        "custom_nodes_pins": required_pins,
        "node_summary": {
            "total": len(graph),
            "core": len(core_nodes),
            "reviewed_custom": len(reviewed_custom_nodes),
            "dangerous": len(dangerous_nodes),
            "unsupported_custom": len(unsupported_custom_nodes),
        },
    }


def _find_prompt_roles(graph: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Trace positive/negative conditioning links back from samplers/guiders to source text nodes."""
    roles: dict[str, str] = {}

    def walk(node_id: str, role: str, depth: int = 0) -> None:
        if depth > 6 or node_id not in graph:
            return
        node = graph[node_id]
        cls = str(node.get("class_type") or "").lower()
        inputs = node.get("inputs") or {}
        if any(hint in cls for hint in _PROMPT_NODE_HINTS) and any(
            isinstance(inputs.get(k), str) and not _connected(inputs.get(k))
            for k in ("text", "prompt", "string", "value")
        ):
            roles.setdefault(node_id, role)
            return
        for val in inputs.values():
            if _connected(val):
                walk(str(val[0]), role, depth + 1)

    for node in graph.values():
        inputs = node.get("inputs") or {}
        for field, role in (("positive", "positive"), ("negative", "negative")):
            val = inputs.get(field)
            if _connected(val):
                walk(str(val[0]), role)
    return roles


def _spec_from_object_info(
    object_info: Mapping[str, Any],
    class_type: str,
    input_name: str,
    raw_value: Any,
    *,
    kind: str,
    label: str,
    description: str = "",
    advanced: bool = False,
    required: bool = False,
    default_override: Any = None,
    min_override: int | float | None = None,
    max_override: int | float | None = None,
    step_override: int | float | None = None,
) -> dict[str, Any] | None:
    actual = None
    options: dict[str, Any] = {}
    if class_type in object_info:
        try:
            actual, options = _object_input(object_info, class_type, input_name)
        except ValueError:
            return None

    compatible = {
        "string": {"STRING", "STR"},
        "integer": {"INT", "INTEGER"},
        "number": {"FLOAT", "NUMBER", "INT"},
        "boolean": {"BOOL", "BOOLEAN"},
        "image": {"IMAGE", "ENUM"},
        "enum": {"STRING", "ENUM", "COMBO"},
    }
    if actual and actual not in compatible.get(kind, set()):
        if kind == "string" and actual in {"ENUM", "COMBO"}:
            kind = "enum"
        elif kind == "integer" and actual in {"FLOAT", "NUMBER"}:
            kind = "number"
        else:
            return None

    spec: dict[str, Any] = {
        "type": kind,
        "label": label,
        "description": description,
        "required": required,
        "advanced": advanced,
    }
    default_val = raw_value if default_override is None else default_override
    if kind == "integer" and isinstance(default_val, float) and default_val.is_integer():
        default_val = int(default_val)
    if default_val is not None:
        spec["default"] = default_val

    obj_opts = options.get("options") if isinstance(options.get("options"), Mapping) else options
    if kind == "enum" and isinstance(options.get("values"), list) and options["values"]:
        spec["choices"] = list(options["values"])
        if spec.get("default") not in spec["choices"]:
            spec["default"] = spec["choices"][0]

    if kind in {"integer", "number"}:
        obj_min = obj_opts.get("min") if isinstance(obj_opts, Mapping) else None
        obj_max = obj_opts.get("max") if isinstance(obj_opts, Mapping) else None
        lo = min_override if min_override is not None else obj_min
        hi = max_override if max_override is not None else obj_max
        if obj_min is not None and lo is not None and lo < obj_min:
            lo = obj_min
        if obj_max is not None and hi is not None and hi > obj_max:
            hi = obj_max
        if lo is not None:
            spec["min"] = int(lo) if kind == "integer" else float(lo)
        if hi is not None:
            spec["max"] = int(hi) if kind == "integer" else float(hi)
        step = step_override if step_override is not None else (obj_opts.get("step") if isinstance(obj_opts, Mapping) else None)
        if isinstance(step, (int, float)) and not isinstance(step, bool) and step > 0:
            spec["step"] = int(step) if kind == "integer" and float(step).is_integer() else step
        # Clamp default into [min, max] unless seed=-1.
        d = spec.get("default")
        if isinstance(d, (int, float)) and not isinstance(d, bool):
            if spec.get("min") is not None and d < spec["min"] and not (default_override == -1):
                spec["min"] = d if obj_min is None or d >= obj_min else spec["min"]
            if spec.get("max") is not None and d > spec["max"]:
                spec["max"] = d if obj_max is None or d <= obj_max else spec["max"]
    return spec


def infer_parameters(
    graph: Mapping[str, Mapping[str, Any]],
    object_info: Mapping[str, Any],
    *,
    param_preset: str = "standard",
) -> dict[str, dict[str, Any]]:
    """Heuristically extract clean, creation-mode-valid parameters from a ComfyUI API graph.

    param_preset:
      - 'standard' (default): expose core user-facing parameters (prompt, negative_prompt, ref_*,
        width, height, length, seed, steps, cfg, plus denoise only when 0 < default < 1.0).
      - 'full': also expose advanced sampler/schedule knobs (denoise==1.0, shift, sampler_name, scheduler).
    """
    preset = (param_preset or "standard").strip().lower()
    if preset not in {"standard", "full"}:
        raise ValueError(f"不支持的 param_preset：{param_preset!r}（仅支持 standard 或 full）")
    include_full_sampler_params = preset == "full"
    params: dict[str, dict[str, Any]] = {}
    prompt_roles = _find_prompt_roles(graph)
    ordered_nodes = sorted(graph.items(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else 10**9, kv[0]))

    def add_param(
        name: str,
        node_id: str,
        class_type: str,
        input_name: str,
        raw_value: Any,
        **kwargs: Any,
    ) -> bool:
        if name in params or _connected(raw_value):
            return False
        spec = _spec_from_object_info(object_info, class_type, input_name, raw_value, **kwargs)
        if spec is None:
            return False
        spec["binding"] = {"node": node_id, "input": input_name}
        params[name] = spec
        return True

    # 1. Prompts (positive first, then negative)
    prompt_candidates: list[tuple[str, str, str, str, str]] = []
    for nid, node in ordered_nodes:
        cls = str(node["class_type"])
        cls_l = cls.lower()
        if not any(hint in cls_l for hint in _PROMPT_NODE_HINTS):
            continue
        inputs = node.get("inputs") or {}
        text_field = next(
            (f for f in ("text", "prompt", "positive", "string", "value") if f in inputs and isinstance(inputs[f], str)),
            None,
        )
        if not text_field:
            continue
        meta = node.get("_meta") if isinstance(node.get("_meta"), Mapping) else {}
        title = str(meta.get("title") or "")
        role = prompt_roles.get(nid)
        if not role:
            role = "negative" if _NEGATIVE_TITLE_RE.search(title) else "positive"
        prompt_candidates.append((role, nid, cls, text_field, inputs[text_field]))

    for role, nid, cls, field, val in prompt_candidates:
        if role == "positive" and "prompt" not in params:
            add_param(
                "prompt", nid, cls, field, val,
                kind="string", label="提示词", description="正向提示词，描述希望生成的画面内容",
                required=True, advanced=False,
            )
        elif role == "negative" and "negative_prompt" not in params:
            add_param(
                "negative_prompt", nid, cls, field, val,
                kind="string", label="负面提示词", description="负面提示词，描述希望避免出现的元素",
                required=False, advanced=True,
            )

    # 2. Reference images (LoadImage)
    ref_idx = 0
    for nid, node in ordered_nodes:
        cls = str(node["class_type"])
        if cls == "LoadImage":
            inputs = node.get("inputs") or {}
            if "image" in inputs and not _connected(inputs["image"]):
                ref_idx += 1
                add_param(
                    f"ref_{ref_idx}",
                    nid,
                    cls,
                    "image",
                    None,
                    kind="image",
                    label=f"参考图 {ref_idx}",
                    description=f"参考图输入 {ref_idx}",
                    required=True,
                    advanced=False,
                    default_override=None,
                )

    # 3. Dimensions (EmptyLatent* / EmptyImage)
    for nid, node in ordered_nodes:
        cls = str(node["class_type"])
        if any(hint in cls.lower() for hint in _LATENT_NODE_HINTS):
            inputs = node.get("inputs") or {}
            if "width" in inputs and isinstance(inputs["width"], int) and not isinstance(inputs["width"], bool):
                add_param(
                    "width", nid, cls, "width", inputs["width"],
                    kind="integer", label="宽", description="输出图像宽度（像素）",
                    advanced=False, min_override=256, max_override=2048, step_override=16,
                )
            if "height" in inputs and isinstance(inputs["height"], int) and not isinstance(inputs["height"], bool):
                add_param(
                    "height", nid, cls, "height", inputs["height"],
                    kind="integer", label="高", description="输出图像高度（像素）",
                    advanced=False, min_override=256, max_override=2048, step_override=16,
                )
            if "length" in inputs and isinstance(inputs["length"], int) and not isinstance(inputs["length"], bool):
                add_param(
                    "length", nid, cls, "length", inputs["length"],
                    kind="integer", label="帧数", description="视频生成帧数",
                    advanced=True, min_override=1, max_override=257,
                )

    # 4. Sampler / noise / schedule params
    for nid, node in ordered_nodes:
        cls = str(node["class_type"])
        if not any(hint in cls.lower() for hint in _SAMPLER_NODE_HINTS):
            continue
        inputs = node.get("inputs") or {}
        for seed_field in ("seed", "noise_seed"):
            if seed_field in inputs and isinstance(inputs[seed_field], int) and not isinstance(inputs[seed_field], bool):
                add_param(
                    "seed", nid, cls, seed_field, inputs[seed_field],
                    kind="integer", label="随机种子", description="随机种子，-1 表示每次随机生成",
                    advanced=True, default_override=-1, min_override=0, max_override=9007199254740991,
                )
        if "steps" in inputs and isinstance(inputs["steps"], int) and not isinstance(inputs["steps"], bool):
            steps_val = inputs["steps"]
            if steps_val <= 12:
                steps_max = 30
            elif steps_val <= 50:
                steps_max = 60
            else:
                steps_max = max(100, steps_val)
            add_param(
                "steps", nid, cls, "steps", steps_val,
                kind="integer", label="步数", description="采样迭代步数",
                advanced=True, min_override=1, max_override=steps_max,
            )
        if "cfg" in inputs and isinstance(inputs["cfg"], (int, float)) and not isinstance(inputs["cfg"], bool):
            cfg_val = float(inputs["cfg"])
            if cfg_val <= 2.5:
                cfg_max = 10.0
            elif cfg_val <= 10.0:
                cfg_max = 15.0
            else:
                cfg_max = max(20.0, round(cfg_val + 5.0, 1))
            add_param(
                "cfg", nid, cls, "cfg", cfg_val,
                kind="number", label="CFG 引导强度", description="提示词引导强度（CFG）",
                advanced=True, min_override=0.0, max_override=cfg_max, step_override=0.1,
            )
        if "denoise" in inputs and isinstance(inputs["denoise"], (int, float)) and not isinstance(inputs["denoise"], bool):
            denoise_val = float(inputs["denoise"])
            if include_full_sampler_params or (0.0 < denoise_val < 1.0):
                add_param(
                    "denoise", nid, cls, "denoise", denoise_val,
                    kind="number", label="重绘幅度", description="重绘幅度（0–1，越低越保留原图）",
                    advanced=True, min_override=0.0, max_override=1.0, step_override=0.05,
                )
        if include_full_sampler_params:
            if "shift" in inputs and isinstance(inputs["shift"], (int, float)) and not isinstance(inputs["shift"], bool):
                add_param(
                    "shift", nid, cls, "shift", float(inputs["shift"]),
                    kind="number", label="采样偏移 shift", description="模型采样偏移参数 shift",
                    advanced=True, min_override=0.1, max_override=15.0, step_override=0.1,
                )
            if "sampler_name" in inputs and isinstance(inputs["sampler_name"], str):
                add_param(
                    "sampler_name", nid, cls, "sampler_name", inputs["sampler_name"],
                    kind="enum", label="采样器", description="采样器算法", advanced=True,
                )
            if "scheduler" in inputs and isinstance(inputs["scheduler"], str):
                add_param(
                    "scheduler", nid, cls, "scheduler", inputs["scheduler"],
                    kind="enum", label="调度器", description="噪声调度器", advanced=True,
                )

    # Fallback: guarantee at least one valid parameter so manifest.parameters is non-empty.
    if not params:
        for nid, node in ordered_nodes:
            cls = str(node["class_type"])
            for field, val in (node.get("inputs") or {}).items():
                if _connected(val):
                    continue
                if isinstance(val, str):
                    if add_param("prompt", nid, cls, field, val, kind="string", label=field, required=False):
                        break
                elif isinstance(val, int) and not isinstance(val, bool):
                    if add_param(field, nid, cls, field, val, kind="integer", label=field, required=False):
                        break
            if params:
                break

    return params


def build_native_st_template(
    graph: Mapping[str, Mapping[str, Any]],
    *,
    placeholders: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Turn a working ComfyUI API graph into a SillyTavern / Native Relay placeholder template."""
    enabled = {
        "prompt": True,
        "negative_prompt": True,
        "seed": True,
        "width": True,
        "height": True,
        **(dict(placeholders) if isinstance(placeholders, Mapping) else {}),
    }
    template = copy.deepcopy(dict(graph))
    prompt_roles = _find_prompt_roles(template)
    ordered_nodes = sorted(template.items(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else 10**9, kv[0]))
    bindings: dict[str, dict[str, Any]] = {}

    for nid, node in ordered_nodes:
        cls = str(node["class_type"])
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}

        if any(hint in cls_l for hint in _PROMPT_NODE_HINTS):
            text_field = next(
                (f for f in ("text", "prompt", "positive", "string", "value") if f in inputs and isinstance(inputs[f], str)),
                None,
            )
            if text_field:
                meta = node.get("_meta") if isinstance(node.get("_meta"), Mapping) else {}
                title = str(meta.get("title") or "")
                role = prompt_roles.get(nid) or ("negative" if _NEGATIVE_TITLE_RE.search(title) else "positive")
                if role == "positive" and enabled.get("prompt") and "%prompt%" not in bindings:
                    bindings["%prompt%"] = {"node": nid, "class_type": cls, "input": text_field, "original": inputs[text_field]}
                    inputs[text_field] = "%prompt%"
                elif role == "negative" and enabled.get("negative_prompt") and "%negative_prompt%" not in bindings:
                    bindings["%negative_prompt%"] = {"node": nid, "class_type": cls, "input": text_field, "original": inputs[text_field]}
                    inputs[text_field] = "%negative_prompt%"

        if any(hint in cls_l for hint in _LATENT_NODE_HINTS):
            for dim, marker in (("width", "%width%"), ("height", "%height%")):
                if enabled.get(dim) and marker not in bindings and dim in inputs and not _connected(inputs[dim]):
                    bindings[marker] = {"node": nid, "class_type": cls, "input": dim, "original": inputs[dim]}
                    inputs[dim] = marker

        if any(hint in cls_l for hint in _SAMPLER_NODE_HINTS):
            if enabled.get("seed") and "%seed%" not in bindings:
                for seed_field in ("seed", "noise_seed"):
                    if seed_field in inputs and not _connected(inputs[seed_field]):
                        bindings["%seed%"] = {"node": nid, "class_type": cls, "input": seed_field, "original": inputs[seed_field]}
                        inputs[seed_field] = "%seed%"
                        break

    return {"template": template, "bindings": bindings}


def _infer_modality(graph: Mapping[str, Mapping[str, Any]]) -> str:
    for node in graph.values():
        cls = str(node.get("class_type") or "").lower()
        if any(hint in cls for hint in _VIDEO_NODE_HINTS):
            return "video"
    return "image"


def _build_weight_entries(
    inspection: Mapping[str, Any],
    library_models: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    by_id = {m["id"]: m for m in library_models if isinstance(m, Mapping) and m.get("id")}
    weights: list[dict[str, Any]] = []
    seen_targets: set[str] = set()
    missing_models: list[dict[str, Any]] = []
    filename_matched: list[dict[str, Any]] = []
    primary_model: dict[str, Any] | None = None
    primary_priority = ("checkpoints", "diffusion_models", "unet")

    for dep in inspection.get("dependencies") or []:
        if dep.get("required") is False or dep.get("disabled"):
            continue
        model = by_id.get(dep.get("model_id")) if dep.get("model_id") else None
        matched_by_filename = False
        deduped_candidate_ids: list[str] = []
        if model is None and dep.get("status") == "needs_confirmation":
            unique_ready, match_kind = deps._unique_ready_filename_candidate(dep, by_id)
            if unique_ready is not None and match_kind == "exact_filename":
                model = unique_ready
                matched_by_filename = True
                path_ready, _ = deps._filter_ready_filename_candidates(dep, by_id)
                if len(path_ready) > 1:
                    deduped_candidate_ids = [str(c.get("id")) for c in path_ready if c.get("id")]
        dir_map = deps.directories()
        effective_model_type = dep.get("model_type") if dep.get("model_type") in dir_map else (
            model.get("model_type") if isinstance(model, dict) and model.get("model_type") in dir_map else None
        )
        if (
            model is not None
            and effective_model_type is not None
            and (dep.get("status") == "matched" or matched_by_filename)
            and model.get("state") == "ready"
            and isinstance(model.get("drive_file_id"), str)
            and DRIVE_ID.fullmatch(model["drive_file_id"])
            and isinstance(model.get("sha256"), str)
            and SHA256.fullmatch(model["sha256"])
            and isinstance(model.get("size"), int)
            and not isinstance(model.get("size"), bool)
            and model["size"] > 0
        ):
            try:
                target = deps.target_for(dep, model)
            except ModelError:
                suggested = str(model.get("relative_path") or model.get("filename") or "").strip()
                missing_models.append(
                    {
                        "dependency_id": dep.get("id"),
                        "node_id": dep.get("node_id"),
                        "node_type": dep.get("node_type"),
                        "model_type": dep.get("model_type"),
                        "reference": dep.get("reference"),
                        "status": "needs_confirmation",
                        "match_kind": "path_mismatch",
                        **({"suggested_reference": suggested} if suggested else {}),
                        "source_hint": dep.get("source_hint"),
                        "candidates": dep.get("candidates") or [model.get("id")],
                    }
                )
                continue
            if target not in seen_targets:
                seen_targets.add(target)
                weights.append(
                    {
                        "source": "drive",
                        "drive_file_id": model["drive_file_id"],
                        "sha256": model["sha256"].lower(),
                        "size": int(model["size"]),
                        "target": target,
                    }
                )
            if matched_by_filename:
                filename_matched.append(
                    {
                        "dependency_id": dep.get("id"),
                        "reference": dep.get("reference"),
                        "model_id": model.get("id"),
                        "filename": model.get("filename"),
                        "target": target,
                        **(
                            {"deduplicated_candidate_ids": deduped_candidate_ids}
                            if deduped_candidate_ids
                            else {}
                        ),
                    }
                )
            if primary_model is None or (
                dep.get("model_type") in primary_priority
                and primary_model.get("model_type") not in primary_priority
            ):
                primary_model = model
        else:
            missing_models.append(
                {
                    "dependency_id": dep.get("id"),
                    "node_id": dep.get("node_id"),
                    "node_type": dep.get("node_type"),
                    "model_type": dep.get("model_type"),
                    "reference": dep.get("reference"),
                    "status": dep.get("status"),
                    **({"match_kind": dep.get("match_kind")} if dep.get("match_kind") else {}),
                    **({"suggested_reference": dep.get("suggested_reference")} if dep.get("suggested_reference") else {}),
                    "source_hint": dep.get("source_hint"),
                    "candidates": dep.get("candidates") or [],
                }
            )
    return weights, missing_models, filename_matched, primary_model


def _build_model_draft(
    model_id: str,
    modality: str,
    primary_model: dict[str, Any] | None,
    weights: list[dict[str, Any]],
    *,
    model_display_name: str | None = None,
) -> dict[str, Any]:
    total_bytes = sum(int(w.get("size") or 0) for w in weights)
    weights_gb = round(max(1.0, total_bytes / (1024**3)), 1) if total_bytes > 0 else 8.0
    disk_gb = round(weights_gb * 1.25 + 2.0, 1)
    min_vram_gb = 16 if weights_gb <= 12 else 24

    if isinstance(model_display_name, str) and model_display_name.strip():
        resolved_display_name = model_display_name.strip()
    elif primary_model:
        raw_disp = primary_model.get("display_name") or primary_model.get("filename")
        resolved_display_name = _friendly_model_display_name(raw_disp, model_id)
    else:
        resolved_display_name = model_id

    draft: dict[str, Any] = {
        "model_id": model_id,
        "display_name": resolved_display_name,
        "license": "other",
        "modality": modality,
        "resource_profile": {
            "disk_gb": disk_gb,
            "weights_gb": weights_gb,
            "min_vram_gb": min_vram_gb,
        },
    }
    if primary_model:
        if isinstance(primary_model.get("sha256"), str) and SHA256.fullmatch(primary_model["sha256"]):
            draft["model_sha256"] = primary_model["sha256"].lower()
        source_url = primary_model.get("source_url") or primary_model.get("download_url")
        if isinstance(source_url, str) and source_url.startswith("https://"):
            draft["source"] = source_url
        ident = primary_model.get("source_identity")
        if isinstance(ident, Mapping):
            if isinstance(ident.get("revision"), str):
                draft["revision"] = ident["revision"]
            draft["source_identity"] = copy.deepcopy(dict(ident))
        if primary_model.get("source") in {"huggingface", "civitai", "https"}:
            draft["source_kind"] = primary_model["source"]
    return draft


def build_workflow_scaffold(
    *,
    api_graph: Any,
    object_info: Mapping[str, Any] | None,
    library_models: list[dict[str, Any]],
    workflow_key: str | None = None,
    model_id: str | None = None,
    model_display_name: str | None = None,
    version: str = "1.0.0",
    title: str | None = None,
    description: str = "",
    modality: str | None = None,
    compute_spec: dict[str, Any] | None = None,
    comfyui_commit: str | None = None,
    max_runtime_minutes: int = 40,
    object_info_source: str = "provided",
    param_preset: str = "standard",
) -> dict[str, Any]:
    """Build a creation-mode workflow draft + detailed compliance & model dependency report."""
    graph = extract_api_graph(api_graph)
    used_classes = sorted({str(node["class_type"]) for node in graph.values()})
    raw_info = dict(object_info) if isinstance(object_info, Mapping) else {}
    trimmed_info = {cls: copy.deepcopy(raw_info[cls]) for cls in used_classes if cls in raw_info}
    missing_info = [cls for cls in used_classes if cls not in trimmed_info]

    node_report = classify_graph_nodes(graph)
    inspection = deps.inspect_workflow({"prompt": graph}, library_models)
    weights, missing_models, filename_matched, primary_model = _build_weight_entries(inspection, library_models)

    inferred_modality = modality if modality in {"image", "video"} else _infer_modality(graph)
    base_name = (
        (primary_model.get("filename") or "").rsplit(".", 1)[0]
        if primary_model and isinstance(primary_model.get("filename"), str)
        else "custom-workflow"
    )
    resolved_model_id = _slugify(model_id or base_name, "custom-model")
    resolved_key = _slugify(workflow_key or f"{resolved_model_id}-t2i", "custom-workflow")
    resolved_title = (title or resolved_key).strip()
    resolved_commit = (comfyui_commit or RECOMMENDED_COMFY_COMMIT).strip().lower()
    resolved_compute = copy.deepcopy(compute_spec) if isinstance(compute_spec, dict) else copy.deepcopy(_DEFAULT_COMPUTE_SPEC)

    model_draft = _build_model_draft(
        resolved_model_id,
        inferred_modality,
        primary_model,
        weights,
        model_display_name=model_display_name,
    )
    resolved_description = (
        description.strip()
        if isinstance(description, str) and description.strip()
        else _default_manifest_description(
            graph,
            modality=inferred_modality,
            model_display_name=str(model_draft.get("display_name") or resolved_model_id),
            title=resolved_title,
        )
    )

    resolved_preset = (param_preset or "standard").strip().lower()
    parameters = infer_parameters(graph, trimmed_info, param_preset=resolved_preset)
    manifest: dict[str, Any] = {
        "workflow_key": resolved_key,
        "model_id": resolved_model_id,
        "version": version,
        "title": resolved_title,
        "description": resolved_description,
        "modality": inferred_modality,
        "executor": "comfyui",
        "compute_spec": resolved_compute,
        "max_runtime_minutes": max(5, int(max_runtime_minutes)),
        "parameters": parameters,
        "dependencies": {
            "comfyui_commit": resolved_commit,
            "custom_nodes": node_report["custom_nodes_pins"],
            "weight_files": weights,
        },
    }

    validation_ok = False
    validation_error: str | None = None
    if missing_info:
        validation_error = f"缺少节点 object_info 定义：{', '.join(missing_info)}"
    else:
        try:
            validate_manifest(manifest, graph, trimmed_info)
            validation_ok = True
        except ValueError as exc:
            validation_error = str(exc)

    blockers: list[str] = []
    if missing_info:
        blockers.append(f"缺少 {len(missing_info)} 个节点的 object_info（可在原生 ComfyUI 运行时传 from_native=true 自动拉取）")
    if node_report["dangerous_nodes"]:
        blockers.append(f"包含 {len(node_report['dangerous_nodes'])} 个危险节点，必须移除")
    if node_report["unsupported_custom_nodes"]:
        names = ", ".join(sorted({n["class_type"] for n in node_report["unsupported_custom_nodes"]}))
        blockers.append(f"包含非白名单自定义节点：{names}（优先尝试官方核心节点等价替换，不能再考虑降级）")
    if missing_models:
        refs = ", ".join(str(m.get("reference") or "") for m in missing_models[:6])
        blockers.append(f"尚有 {len(missing_models)} 个必需模型未在模型库就绪：{refs}")
    if not weights:
        blockers.append("dependencies.weight_files 为空，真实审核前必须至少绑定一个已就绪模型权重")
    if not validation_ok and validation_error and not missing_info:
        blockers.append(f"manifest 静态校验未通过：{validation_error}")

    draft = {
        "workflow_key": resolved_key,
        "model_id": resolved_model_id,
        "model": model_draft,
        "manifest": manifest,
        "api_graph": graph,
        "object_info": trimmed_info,
    }
    report = {
        **node_report,
        "param_preset": resolved_preset,
        "object_info_source": object_info_source,
        "missing_object_info_classes": missing_info,
        "compatibility_warnings": inspection.get("compatibility_warnings") or [],
        "model_inspection": inspection,
        "resolved_weight_count": len(weights),
        "filename_matched_models": filename_matched,
        "missing_models": missing_models,
        "validation_ok": validation_ok,
        "validation_error": validation_error,
        "ready_for_review": len(blockers) == 0,
        "blockers": blockers,
    }
    return {"draft": draft, "report": report}
