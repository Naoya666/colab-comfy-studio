"""Native ComfyUI API graph extraction and SillyTavern placeholder template builder."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from typing import Any

_NEGATIVE_TITLE_RE = re.compile(r"neg|negative|反向|负面|不想要", re.IGNORECASE)
_PROMPT_NODE_HINTS = (
    "cliptextencode",
    "textencode",
    "prompt",
    "stringmultiline",
    "primitive",
)
_INLINE_PROMPT_NODE_HINTS = ("minimaxh3",)
_SAMPLER_NODE_HINTS = ("ksampler", "samplercustom", "randomnoise", "basicscheduler")
_LATENT_NODE_HINTS = ("emptylatent", "emptysd3latent", "emptyflux", "emptyhunyuan", "emptyimage")


def _connected(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and isinstance(value[0], (str, int))
        and isinstance(value[1], int)
        and not isinstance(value[1], bool)
    )


def extract_api_graph(payload: Any) -> dict[str, dict[str, Any]]:
    """Accept either a bare ComfyUI API prompt graph or a {"prompt": {...}} wrapper."""
    if not isinstance(payload, Mapping):
        raise ValueError("工作流必须是 JSON 对象")
    candidate = payload.get("prompt") if isinstance(payload.get("prompt"), Mapping) else payload
    if not isinstance(candidate, Mapping) or not candidate:
        raise ValueError("api_graph 不能为空")
    graph: dict[str, dict[str, Any]] = {}
    for raw_id, node in candidate.items():
        if (
            not isinstance(node, Mapping)
            or not isinstance(node.get("class_type"), str)
            or not isinstance(node.get("inputs"), Mapping)
        ):
            raise ValueError(f"节点 {raw_id!r} 不是有效的 ComfyUI API 格式（请使用 Save (API Format) 导出）")
        graph[str(raw_id)] = copy.deepcopy(dict(node))
    return graph


def _find_prompt_roles(graph: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Trace positive/negative conditioning links back from samplers/guiders to source text nodes."""
    roles: dict[str, str] = {}

    def walk(node_id: str, role: str, depth: int = 0) -> None:
        if depth > 6 or node_id not in graph:
            return
        node = graph[node_id]
        cls = str(node.get("class_type") or "").lower()
        inputs = node.get("inputs") or {}
        if any(hint in cls for hint in (*_PROMPT_NODE_HINTS, *_INLINE_PROMPT_NODE_HINTS)) and any(
            isinstance(inputs.get(k), str) and not _connected(inputs.get(k))
            for k in ("text", "prompt", "positive", "string", "value")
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


def build_native_st_template(
    graph: Mapping[str, Mapping[str, Any]],
    *,
    placeholders: Mapping[str, bool] | None = None,
    include_nl: bool = False,
    prompt_placeholder: str | None = None,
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
    pos_marker = (
        prompt_placeholder.strip()
        if isinstance(prompt_placeholder, str) and prompt_placeholder.strip()
        else ("%prompt%\n%nl%" if (include_nl or enabled.get("nl")) else "%prompt%")
    )
    template = copy.deepcopy(dict(graph))
    prompt_roles = _find_prompt_roles(template)
    ordered_nodes = sorted(template.items(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else 10**9, kv[0]))
    bindings: dict[str, dict[str, Any]] = {}

    for nid, node in ordered_nodes:
        cls = str(node["class_type"])
        cls_l = cls.lower()
        inputs = node.get("inputs") or {}

        if any(hint in cls_l for hint in (*_PROMPT_NODE_HINTS, *_INLINE_PROMPT_NODE_HINTS)):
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
                    if "%nl%" in pos_marker:
                        bindings["%nl%"] = {"node": nid, "class_type": cls, "input": text_field, "original": inputs[text_field]}
                    inputs[text_field] = pos_marker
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

    # Fallback: bind width/height on non-EmptyLatent generator nodes (e.g. MiniMax H3 / video generators)
    if (enabled.get("width") and "%width%" not in bindings) or (enabled.get("height") and "%height%" not in bindings):
        for nid, node in ordered_nodes:
            cls = str(node["class_type"])
            inputs = node.get("inputs") or {}
            if (
                "width" in inputs
                and "height" in inputs
                and not _connected(inputs["width"])
                and not _connected(inputs["height"])
                and type(inputs["width"]) is int
                and type(inputs["height"]) is int
            ):
                for dim, marker in (("width", "%width%"), ("height", "%height%")):
                    if enabled.get(dim) and marker not in bindings:
                        bindings[marker] = {"node": nid, "class_type": cls, "input": dim, "original": inputs[dim]}
                        inputs[dim] = marker
                break

    return {"template": template, "bindings": bindings}
