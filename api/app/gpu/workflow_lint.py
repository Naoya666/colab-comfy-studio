"""Community ComfyUI workflow compatibility linter and lightweight recipe fingerprinting."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

# Known recurring community ComfyUI node compatibility quirks.
_COMPATIBILITY_RULES: dict[str, dict[str, Any]] = {
    "String Literal": {
        "code": "LITERAL_NODE_IMAGE_SAVER_VARIANT",
        "severity": "warning",
        "applies_to": "both",
        "message": "社区工作流中的 `String Literal` 常因未安装对应旧包缺失；Studio 预装环境提供 `(Image Saver)` 变体，创作模式需替换为官方核心原语。",
        "suggestion": "原生模式可改用 `String Literal (Image Saver)`；创作模式请改用官方核心节点 `PrimitiveString` / `PrimitiveStringMultiline`。",
    },
    "Int Literal": {
        "code": "LITERAL_NODE_IMAGE_SAVER_VARIANT",
        "severity": "warning",
        "applies_to": "both",
        "message": "社区工作流中的 `Int Literal` 常与 `(Image Saver)` 节点名不一致；创作模式需替换为官方核心原语。",
        "suggestion": "原生模式可改用 `Int Literal (Image Saver)`；创作模式请改用官方核心节点 `PrimitiveInt`。",
    },
    "Cfg Literal": {
        "code": "LITERAL_NODE_IMAGE_SAVER_VARIANT",
        "severity": "warning",
        "applies_to": "both",
        "message": "社区工作流中的 `Cfg Literal` 常与 `(Image Saver)` 节点名不一致；创作模式需替换为官方核心原语。",
        "suggestion": "原生模式可改用 `Cfg Literal (Image Saver)`；创作模式请改用官方核心节点 `PrimitiveFloat` 或直接写入采样器 `cfg`。",
    },
    "Float Literal": {
        "code": "LITERAL_NODE_IMAGE_SAVER_VARIANT",
        "severity": "warning",
        "applies_to": "both",
        "message": "社区工作流中的 `Float Literal` 常因插件差异缺失；创作模式需替换为官方核心原语。",
        "suggestion": "原生模式可改用 `Float Literal (Image Saver)`；创作模式请改用官方核心节点 `PrimitiveFloat`。",
    },
    "ResolutionMasterSimplify": {
        "code": "RESOLUTION_MASTER_SIMPLIFY",
        "severity": "warning",
        "applies_to": "both",
        "message": "`ResolutionMasterSimplify` 在精简环境或创作模式白名单中常不可用。",
        "suggestion": "原生模式建议改用 `ResolutionPreset`；创作模式请改用官方核心节点 `EmptyLatentImage` / `EmptySD3LatentImage`。",
    },
    "PromptSelector": {
        "code": "DANBOORU_PROMPT_SELECTOR_CONFLICT",
        "severity": "warning",
        "applies_to": "both",
        "message": "`PromptSelector`（常见于 `Danbooru-Gallery`）易与其他插件产生节点名或前端冲突，且不属于创作模式核心白名单。",
        "suggestion": "建议直接将选中的提示词展开为标准 `CLIPTextEncode` 或 `PrimitiveStringMultiline`。",
    },
    "PathchSageAttentionKJ": {
        "code": "SAGE_ATTENTION_EXTRA_DEPENDENCY",
        "severity": "warning",
        "applies_to": "both",
        "message": "`PathchSageAttentionKJ` 依赖运行时额外安装 `sageattention` Python 包，且受特定 GPU 架构限制。",
        "suggestion": "如原生实例未装 `sageattention` 或需适配创作模式，请旁路/移除该节点，直接将模型输出连往采样器。",
    },
    "PatchSageAttentionKJ": {
        "code": "SAGE_ATTENTION_EXTRA_DEPENDENCY",
        "severity": "warning",
        "applies_to": "both",
        "message": "`PatchSageAttentionKJ` 依赖运行时额外安装 `sageattention` Python 包，且受特定 GPU 架构限制。",
        "suggestion": "如原生实例未装 `sageattention` 或需适配创作模式，请旁路/移除该节点，直接将模型输出连往采样器。",
    },
    "GetRatingNode": {
        "code": "GET_RATING_NODE_DEPENDENCY",
        "severity": "warning",
        "applies_to": "both",
        "message": "`GetRatingNode` 依赖 `dghs-imgutils` Python 包，缺失时会导致节点导入或执行报错。",
        "suggestion": "如非必需，建议在原生/创作工作流中移除该节点；若原生模式必须使用，请确认已安装 `dghs-imgutils`。",
    },
    "Image Saver": {
        "code": "IMAGE_SAVER_V128_LABEL_SCHEMA",
        "severity": "info",
        "applies_to": "both",
        "message": "`Image Saver` v1.28.0+ 调整了 `label` 等字段签名；老工作流直接执行可能出现 widget 错位，且创作模式需替换为官方 `SaveImage`。",
        "suggestion": "原生模式如遇校验/错位请检查 `label` 输入或用实时 `/object_info` 核对；创作模式请替换为 `SaveImage`。",
    },
    "Image Saver Simple": {
        "code": "IMAGE_SAVER_V128_LABEL_SCHEMA",
        "severity": "info",
        "applies_to": "both",
        "message": "`Image Saver Simple` v1.28.0+ 调整了部分字段签名；创作模式需替换为官方 `SaveImage`。",
        "suggestion": "原生模式请用实时 `/object_info` 核对输入字段；创作模式请替换为 `SaveImage`。",
    },
}

_SAMPLER_CLASSES = frozenset(
    {
        "KSampler",
        "KSamplerAdvanced",
        "SamplerCustom",
        "SamplerCustomAdvanced",
        "KSamplerSelect",
        "BasicScheduler",
    }
)


def _iter_workflow_nodes(doc: Any) -> list[dict[str, Any]]:
    """Extract normalized node descriptors from API prompt graph, visual canvas, or studio bundle."""
    if not isinstance(doc, Mapping):
        return []
    nodes: list[dict[str, Any]] = []
    seen_index: dict[tuple[str, str], int] = {}

    def _add(node_id: Any, class_type: Any, *, inputs: Any = None, properties: Any = None, mode: Any = None) -> None:
        if not isinstance(class_type, str) or not class_type.strip():
            return
        nid = str(node_id)
        cls = class_type.strip()
        key = (nid, cls)
        if key in seen_index:
            existing = nodes[seen_index[key]]
            if isinstance(properties, Mapping) and properties and not existing.get("properties"):
                existing["properties"] = properties
            if isinstance(inputs, Mapping) and inputs and not existing.get("inputs"):
                existing["inputs"] = inputs
            if mode in (2, 4):
                existing["disabled"] = True
            return
        seen_index[key] = len(nodes)
        nodes.append(
            {
                "node_id": nid,
                "class_type": cls,
                "inputs": inputs if isinstance(inputs, Mapping) else {},
                "properties": properties if isinstance(properties, Mapping) else {},
                "disabled": mode in (2, 4),
            }
        )

    def _walk_api(graph: Any) -> None:
        if not isinstance(graph, Mapping):
            return
        for nid, node in graph.items():
            if isinstance(node, Mapping) and isinstance(node.get("class_type"), str):
                _add(nid, node["class_type"], inputs=node.get("inputs"))

    def _walk_visual(visual: Any) -> None:
        if not isinstance(visual, Mapping):
            return
        raw_nodes = visual.get("nodes")
        active_node_types: set[str] = set()
        if isinstance(raw_nodes, list):
            for node in raw_nodes:
                if isinstance(node, Mapping) and "id" in node and isinstance(node.get("type"), str):
                    if node.get("mode") not in (2, 4):
                        active_node_types.add(node["type"])
                    _add(
                        node["id"],
                        node["type"],
                        properties=node.get("properties"),
                        mode=node.get("mode"),
                    )
        defs = visual.get("definitions")
        if isinstance(defs, Mapping) and isinstance(defs.get("subgraphs"), list):
            sg_by_id: dict[str, Mapping[str, Any]] = {}
            for sg in defs["subgraphs"]:
                if isinstance(sg, Mapping) and isinstance(sg.get("id"), str):
                    sg_by_id[sg["id"]] = sg
            # Traverse only subgraphs reachable from active outer nodes.
            visited_sgs: set[str] = set()
            queue = [sg_id for sg_id in active_node_types if sg_id in sg_by_id]
            while queue:
                sg_id = queue.pop(0)
                if sg_id in visited_sgs:
                    continue
                visited_sgs.add(sg_id)
                sg = sg_by_id[sg_id]
                if not isinstance(sg.get("nodes"), list):
                    continue
                sg_prefix = str(sg.get("id") or "sg")[:8]
                for node in sg["nodes"]:
                    if isinstance(node, Mapping) and "id" in node and isinstance(node.get("type"), str):
                        if node.get("mode") not in (2, 4) and node["type"] in sg_by_id:
                            queue.append(node["type"])
                        _add(
                            f"{sg_prefix}:{node['id']}",
                            node["type"],
                            properties=node.get("properties"),
                            mode=node.get("mode"),
                        )

    if any(k in doc for k in ("api_graph", "editable_graph", "image_extraction")):
        extraction = doc.get("image_extraction") if isinstance(doc.get("image_extraction"), Mapping) else {}
        _walk_api(doc.get("api_graph") or extraction.get("prompt"))
        _walk_visual(extraction.get("workflow") or doc.get("editable_graph"))
    elif "prompt" in doc or "workflow" in doc:
        _walk_api(doc.get("prompt"))
        _walk_visual(doc.get("workflow"))
    elif isinstance(doc.get("nodes"), list):
        _walk_visual(doc)
    else:
        _walk_api(doc)

    return nodes


def lint_workflow_compatibility(doc: Any, *, target: str = "both") -> list[dict[str, Any]]:
    """Return structured compatibility warnings for known community ComfyUI node pitfalls."""
    nodes = _iter_workflow_nodes(doc)
    warnings: list[dict[str, Any]] = []
    for node in nodes:
        if node.get("disabled"):
            continue
        cls = node["class_type"]
        rule = _COMPATIBILITY_RULES.get(cls)
        if rule is None:
            continue
        if target != "both" and rule["applies_to"] not in {"both", target}:
            continue
        extra: dict[str, Any] = {}
        props = node.get("properties") or {}
        cnr_id = props.get("cnr_id") or props.get("aux_id")
        if isinstance(cnr_id, str) and cnr_id.strip():
            extra["plugin_hint"] = cnr_id.strip()
        if cls == "Image Saver":
            inputs = node.get("inputs") or {}
            if isinstance(inputs, Mapping) and inputs and "label" not in inputs:
                extra["missing_input"] = "label"
        warnings.append(
            {
                "node_id": node["node_id"],
                "class_type": cls,
                "code": rule["code"],
                "severity": rule["severity"],
                "applies_to": rule["applies_to"],
                "message": rule["message"],
                "suggestion": rule["suggestion"],
                **extra,
            }
        )
    return warnings


def extract_workflow_fingerprint(doc: Any) -> dict[str, Any]:
    """Extract a lightweight recipe fingerprint (base models + active LoRAs + samplers) for dedupe."""
    from . import model_dependencies as deps

    empty = {
        "checkpoints": [],
        "diffusion_models": [],
        "text_encoders": [],
        "vae": [],
        "active_loras": [],
        "inactive_lora_count": 0,
        "samplers": [],
        "digest": "",
    }
    if not isinstance(doc, Mapping) or not doc:
        return empty
    try:
        normalized, _, _, _ = deps._normalize_inspect_payload(dict(doc))
        scanned = deps.scan(normalized, include_hints=False)
    except Exception:
        scanned = []
        normalized = doc

    checkpoints: set[str] = set()
    diffusion_models: set[str] = set()
    text_encoders: set[str] = set()
    vae: set[str] = set()
    active_loras_map: dict[str, dict[str, Any]] = {}
    inactive_lora_count = 0

    for dep in scanned:
        if not isinstance(dep, Mapping):
            continue
        if dep.get("status") == "manual_review":
            continue
        ref = str(dep.get("reference") or "").strip()
        if not ref:
            continue
        basename = PurePosixPath(ref.replace("\\", "/")).name
        mtype = str(dep.get("model_type") or "")
        is_active = bool(dep.get("required", True)) and not bool(dep.get("disabled"))
        if mtype == "loras":
            if not is_active:
                inactive_lora_count += 1
                continue
            key = basename.lower()
            entry: dict[str, Any] = {"name": basename}
            strengths = dep.get("strengths")
            if isinstance(strengths, Mapping):
                sm = strengths.get("strength_model")
                if sm is None:
                    sm = strengths.get("model")
                if sm is None:
                    sm = strengths.get("strength")
                sc = strengths.get("strength_clip")
                if sc is None:
                    sc = strengths.get("clip")
                if sm is None or sc is None:
                    for sk, sv in strengths.items():
                        if not isinstance(sv, (int, float)) or isinstance(sv, bool):
                            continue
                        sk_l = str(sk).lower()
                        if sc is None and (
                            sk_l.endswith(".strengthtwo")
                            or sk_l.endswith(".clipstrength")
                            or sk_l.startswith("clip_weight_")
                            or "clip" in sk_l
                        ):
                            sc = sv
                        elif sm is None and (
                            sk_l.endswith(".strength")
                            or sk_l.startswith("strength_")
                            or sk_l.startswith("model_weight_")
                        ):
                            sm = sv
                if isinstance(sm, (int, float)) and not isinstance(sm, bool):
                    entry["strength_model"] = round(float(sm), 3)
                if isinstance(sc, (int, float)) and not isinstance(sc, bool):
                    entry["strength_clip"] = round(float(sc), 3)
            active_loras_map.setdefault(key, entry)
        elif is_active:
            if mtype == "checkpoints":
                checkpoints.add(basename)
            elif mtype == "diffusion_models":
                diffusion_models.add(basename)
            elif mtype == "text_encoders":
                text_encoders.add(basename)
            elif mtype == "vae":
                vae.add(basename)

    samplers: set[str] = set()
    for node in _iter_workflow_nodes(normalized):
        if node.get("disabled"):
            continue
        if node["class_type"] not in _SAMPLER_CLASSES:
            continue
        inputs = node.get("inputs") or {}
        sname = inputs.get("sampler_name")
        sched = inputs.get("scheduler")
        if isinstance(sname, str) and sname.strip():
            combo = f"{sname.strip()}/{sched.strip()}" if isinstance(sched, str) and sched.strip() else sname.strip()
            samplers.add(combo)

    sorted_ckpts = sorted(checkpoints, key=str.lower)
    sorted_unets = sorted(diffusion_models, key=str.lower)
    sorted_clips = sorted(text_encoders, key=str.lower)
    sorted_vaes = sorted(vae, key=str.lower)
    sorted_loras = [active_loras_map[k] for k in sorted(active_loras_map.keys())]
    canonical = {
        "checkpoints": [x.lower() for x in sorted_ckpts],
        "diffusion_models": [x.lower() for x in sorted_unets],
        "text_encoders": [x.lower() for x in sorted_clips],
        "vae": [x.lower() for x in sorted_vaes],
        "active_loras": [x["name"].lower() for x in sorted_loras],
    }
    has_any = any(canonical.values())
    digest = (
        hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
        if has_any
        else ""
    )
    return {
        "checkpoints": sorted_ckpts,
        "diffusion_models": sorted_unets,
        "text_encoders": sorted_clips,
        "vae": sorted_vaes,
        "active_loras": sorted_loras,
        "inactive_lora_count": inactive_lora_count,
        "samplers": sorted(samplers),
        "digest": digest,
    }
