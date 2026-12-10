"""Conservative, extensible ComfyUI model references; original graphs are immutable."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from pathlib import PurePosixPath

try:
    from .model_sources import (
        SHA,
        ModelError,
        hf_download_url,
        https_url,
        normalize_hf_repo_type,
        relative_path,
    )
except ImportError:  # Standalone Colab bootstrap.
    from model_sources import (
        SHA,
        ModelError,
        hf_download_url,
        https_url,
        normalize_hf_repo_type,
        relative_path,
    )

# field -> model category; widget positions are explicit, never guessed from a suffix.
RULES = {
    "CheckpointLoaderSimple": {"ckpt_name": "checkpoints"},
    "CheckpointLoader": {"ckpt_name": "checkpoints"},
    "Checkpoint Loader with Name (Image Saver)": {"ckpt_name": "checkpoints"},
    "LoraLoader": {"lora_name": "loras"}, "LoraLoaderModelOnly": {"lora_name": "loras"},
    "Lora Loader Stack (rgthree)": {f"lora_{i:02d}": "loras" for i in range(1, 5)},
    "CR LoRA Stack": {f"lora_name_{i}": "loras" for i in range(1, 4)},
    "VAELoader": {"vae_name": "vae"}, "UNETLoader": {"unet_name": "diffusion_models"},
    "UNet loader with Name (Image Saver)": {"unet_name": "diffusion_models"},
    "DiffusionModelLoader": {"unet_name": "diffusion_models"},
    "UnetLoaderGGUF": {"unet_name": "diffusion_models"},
    "CLIPLoader": {"clip_name": "text_encoders"},
    "DualCLIPLoader": {"clip_name1": "text_encoders", "clip_name2": "text_encoders"},
    "TripleCLIPLoader": {"clip_name1": "text_encoders", "clip_name2": "text_encoders", "clip_name3": "text_encoders"},
    "QuadrupleCLIPLoader": {f"clip_name{i}": "text_encoders" for i in range(1, 5)},
    "CLIPVisionLoader": {"clip_name": "clip_vision"},
    "ControlNetLoader": {"control_net_name": "controlnet"},
    "DiffControlNetLoader": {"control_net_name": "controlnet"},
    "UpscaleModelLoader": {"model_name": "upscale_models"},
    "CR Upscale Image": {"upscale_model": "upscale_models"},
    "UltralyticsDetectorProvider": {"model_name": "ultralytics_bbox"},
    "SeedVR2LoadDiTModel": {"model": "SEEDVR2"},
    "SeedVR2LoadVAEModel": {"model": "SEEDVR2"},
}
# Only schemas with known stable widget order are decoded without object_info.
WIDGETS = {
    "CheckpointLoaderSimple": ["ckpt_name"],
    "CheckpointLoader": ["config_name", "ckpt_name"],
    "Checkpoint Loader with Name (Image Saver)": ["ckpt_name"],
    "LoraLoader": ["lora_name", "strength_model", "strength_clip"],
    "LoraLoaderModelOnly": ["lora_name", "strength_model"],
    "Lora Loader Stack (rgthree)": [
        "lora_01", "strength_01", "lora_02", "strength_02",
        "lora_03", "strength_03", "lora_04", "strength_04",
    ],
    "CR LoRA Stack": [
        "switch_1", "lora_name_1", "model_weight_1", "clip_weight_1",
        "switch_2", "lora_name_2", "model_weight_2", "clip_weight_2",
        "switch_3", "lora_name_3", "model_weight_3", "clip_weight_3",
    ],
    "VAELoader": ["vae_name"],
    "UNETLoader": ["unet_name", "weight_dtype"],
    "UNet loader with Name (Image Saver)": ["unet_name", "weight_dtype"],
    "DiffusionModelLoader": ["unet_name", "weight_dtype"],
    "UnetLoaderGGUF": ["unet_name"],
    "CLIPLoader": ["clip_name", "type", "device"],
    "DualCLIPLoader": ["clip_name1", "clip_name2", "type", "device"],
    "TripleCLIPLoader": ["clip_name1", "clip_name2", "clip_name3"],
    "QuadrupleCLIPLoader": ["clip_name1", "clip_name2", "clip_name3", "clip_name4"],
    "CLIPVisionLoader": ["clip_name"],
    "ControlNetLoader": ["control_net_name"],
    "DiffControlNetLoader": ["control_net_name"],
    "UpscaleModelLoader": ["model_name"],
    "CR Upscale Image": [
        "upscale_model", "mode", "rescale_factor", "resize_width",
        "resampling_method", "supersample", "rounding_modulus",
    ],
    "UltralyticsDetectorProvider": ["model_name"],
    "SeedVR2LoadDiTModel": ["model"],
    "SeedVR2LoadVAEModel": ["model"],
    "CLIPTextEncode": ["text"],
    "CLIPTextEncodeSDXL": ["width", "height", "crop_w", "crop_h", "target_width", "target_height", "text_g", "text_l"],
}
_WIDGET_PRIMITIVES = {"COMBO", "INT", "FLOAT", "STRING", "BOOLEAN"}
_POWER_LORA_LOADERS = {"Power Lora Loader (rgthree)", "Power Lora Loader"}
_LORA_MANAGER_LOADERS = {"Lora Loader (LoraManager)", "Lora Stacker (LoraManager)"}
_LORA_TAG_RE = re.compile(r"<lora:([^:<>]+):([^<>]+)>")
_STEM_WEIGHT_EXTS = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx")
_WEIGHT_FILE_RE = re.compile(r"\.(?:safetensors|gguf|onnx|pt|pth|ckpt|bin)$", re.I)
_HINT_LOADER_RE = re.compile(
    r"(?:load|lora|checkpoint|ckpt|unet|diffusion|vae|clip|controlnet|upscale|gguf|model|adapter|pulid|instantid|embedding|facerestore|reactor|animatediff|ultralytics|detector|seedvr2?)",
    re.I,
)
_NON_MODEL_NODE_TYPES = {
    "LoadImage", "LoadVideo", "LoadAudio", "LoadImageMask", "LoadImageOutput",
    "LoadLatent", "LoadText", "LoadTextFile",
    "SaveImage", "PreviewImage", "SaveAnimatedWEBP", "SaveAnimatedPNG", "SaveVideo",
    "CLIPTextEncode", "CLIPTextEncodeSDXL", "CLIPTextEncodeFlux",
    "PrimitiveNode", "Note", "MarkdownNote", "Reroute",
    "VHS_LoadVideo", "VHS_LoadVideoPath", "VHS_LoadAudio", "VHS_LoadAudioUpload", "VHS_VideoCombine",
    "LoraTagsToHashMetadata", "TriggerWord Toggle (LoraManager)",
    "LoraInfo (LoraManager)", "Lora Text (LoraManager)",
}
_NON_LOADER_UTILITY_RE = re.compile(r"(?:trigger\s*word|metadata)", re.I)
_NON_LOADER_LOAD_SUBSTR_RE = re.compile(r"(?:download|payload|upload|reload)", re.I)
_CIVITAI_AIR_RE = re.compile(r"urn:air:([a-z0-9._-]+):([a-z0-9._-]+):civitai:(\d+)@(\d+)", re.I)
_AIR_MODEL_TYPE_MAP = {
    "checkpoint": "checkpoints",
    "lora": "loras",
    "locon": "loras",
    "lycoris": "loras",
    "dora": "loras",
    "vae": "vae",
    "embedding": "embeddings",
    "textualinversion": "embeddings",
    "controlnet": "controlnet",
    "upscaler": "upscale_models",
    "unet": "diffusion_models",
    "diffusion": "diffusion_models",
    "clip": "text_encoders",
    "clip_vision": "clip_vision",
}
_HEX_HASH_PREFIX_RE = re.compile(r"\b([0-9a-f]{8,64})\b", re.I)
_EXPLICIT_HASH_RE = re.compile(
    r"(?:sha256|autov2|auto_v2|model\s*hash|hash)\s*[:=]\s*['\"]?([0-9a-f]{8,64})['\"]?\b",
    re.I,
)
_A1111_LORA_HASHES_RE = re.compile(r'Lora\s+hashes\s*:\s*"([^"]+)"', re.I)
_A1111_MODEL_HASH_RE = re.compile(r"\bModel\s+hash\s*:\s*([0-9a-f]{8,64})\b", re.I)
_NON_HASH_KV_RE = re.compile(
    r"\b(?:seed|size|steps|cfg\s*scale|clip\s*skip|denoising\s*strength|version|width|height)\s*:\s*[^,\n]+",
    re.I,
)
_IGNORED_REFS = {"none", "none.safetensors", "disabled", ""}


def _is_api_prompt_graph(value):
    return (
        isinstance(value, dict)
        and bool(value)
        and all(
            isinstance(node, dict) and isinstance(node.get("class_type"), str) and isinstance(node.get("inputs"), dict)
            for node in value.values()
        )
    )


def _is_visual_node(node):
    return (
        isinstance(node, dict)
        and isinstance(node.get("id"), (int, str))
        and isinstance(node.get("type"), str)
        and (node.get("mode") is None or isinstance(node["mode"], int))
        and (node.get("properties") is None or isinstance(node["properties"], dict))
        and (node.get("inputs") is None or (
            isinstance(node["inputs"], list)
            and all(
                isinstance(slot, dict)
                and (slot.get("link") is None or isinstance(slot["link"], (int, str)))
                and (slot.get("name") is None or isinstance(slot["name"], str))
                for slot in node["inputs"]
            )
        ))
    )


def _is_visual_subgraph(value):
    return (
        isinstance(value, dict)
        and isinstance(value.get("id"), str)
        and isinstance(value.get("nodes"), list)
        and all(_is_visual_node(node) for node in value["nodes"])
        and isinstance(value.get("inputs") or [], list)
        and all(
            isinstance(slot, dict)
            and isinstance(slot.get("name"), str)
            and isinstance(slot.get("linkIds") or [], list)
            and all(isinstance(link, (int, str)) for link in slot.get("linkIds") or [])
            for slot in value.get("inputs") or []
        )
    )


def _is_visual_workflow(value):
    if not isinstance(value, dict):
        return False
    definitions = value.get("definitions")
    if definitions is not None and not isinstance(definitions, dict):
        return False
    subgraphs = (definitions or {}).get("subgraphs") or []
    return (
        isinstance(value.get("nodes"), list)
        and all(_is_visual_node(node) for node in value["nodes"])
        and (value.get("links") is None or isinstance(value.get("links"), list))
        and isinstance(subgraphs, list)
        and all(_is_visual_subgraph(subgraph) for subgraph in subgraphs)
    )


def _guess_model_type_from_node(node_type, field="", ref=""):
    haystack = f"{node_type or ''} {field or ''}".lower()
    ref_lower = (ref or "").replace("\\", "/").lower()
    if "seedvr2" in haystack or "seedvr2" in ref_lower or "seedvr" in haystack:
        return "SEEDVR2"
    if "ultralytics" in haystack or ref_lower.startswith(("bbox/", "segm/")):
        if "segm" in haystack or ref_lower.startswith("segm/") or "-seg" in ref_lower or "_seg" in ref_lower:
            return "ultralytics_segm"
        return "ultralytics_bbox"
    if "lora" in haystack:
        return "loras"
    if "upscal" in haystack:
        return "upscale_models"
    if "controlnet" in haystack or "control_net" in haystack:
        return "controlnet"
    if "clip_vision" in haystack or "clipvision" in haystack:
        return "clip_vision"
    if "text_encoder" in haystack or "clip" in haystack or "t5" in haystack or "umt5" in haystack:
        return "text_encoders"
    if "vae" in haystack:
        return "vae"
    if "unet" in haystack or "diffusion" in haystack or "gguf" in haystack:
        return "diffusion_models"
    if "checkpoint" in haystack or "ckpt" in haystack:
        return "checkpoints"
    if "embedding" in haystack:
        return "embeddings"
    if ref_lower.endswith(".gguf"):
        return "diffusion_models"
    return "unknown"


def _extract_weight_strings(value, *, prefix="", depth=0):
    if depth > 6:
        return
    if isinstance(value, str):
        cleaned = value.strip()
        if (
            cleaned
            and len(cleaned) <= 300
            and "\n" not in cleaned
            and "\r" not in cleaned
            and not cleaned.lower().startswith(("http://", "https://"))
            and cleaned.lower() not in _IGNORED_REFS
            and _WEIGHT_FILE_RE.search(cleaned)
        ):
            yield prefix or "widget", cleaned
    elif isinstance(value, list):
        for idx, item in enumerate(value[:64]):
            yield from _extract_weight_strings(item, prefix=f"{prefix}[{idx}]" if prefix else f"widget[{idx}]", depth=depth + 1)
    elif isinstance(value, dict):
        for key, item in list(value.items())[:64]:
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield from _extract_weight_strings(item, prefix=next_prefix, depth=depth + 1)


def source_url_of(dep):
    hint = dep.get("source_hint")
    if isinstance(hint, str) and hint:
        return hint
    weight = dep.get("weight")
    if isinstance(weight, dict):
        if weight.get("repo_id") and weight.get("revision") and weight.get("filename"):
            try:
                return hf_download_url(
                    weight["repo_id"],
                    weight["revision"],
                    weight["filename"],
                    normalize_hf_repo_type(weight.get("repo_type")),
                )
            except ModelError:
                return None
        for key in ("source_url", "download_url", "url"):
            val = weight.get(key)
            if isinstance(val, str) and val:
                try:
                    return https_url(val)
                except ModelError:
                    return None
        if weight.get("source") == "civitai" and isinstance(weight.get("source_identity"), dict):
            ident = weight["source_identity"]
            model_id = ident.get("model_id")
            version_id = ident.get("version_id")
            if model_id is not None and str(model_id).isdigit():
                base = f"https://civitai.com/models/{model_id}"
                if version_id is not None and str(version_id).isdigit():
                    return f"{base}?modelVersionId={version_id}"
                return base
    return None


def _widget_fields(node_type, node_types, *, allowed_types=None):
    if node_type in WIDGETS:
        return WIDGETS[node_type]
    if allowed_types is not None and node_type not in allowed_types:
        return []
    cls = (node_types or {}).get(node_type)
    input_types_fn = getattr(cls, "INPUT_TYPES", None)
    if not callable(input_types_fn):
        return []
    try:
        spec_map = input_types_fn()
        if not isinstance(spec_map, dict):
            return []
        fields = []
        for section in ("required", "optional"):
            entries = spec_map.get(section)
            if not isinstance(entries, dict):
                continue
            for name, spec in entries.items():
                if not isinstance(spec, (list, tuple)) or not spec:
                    continue
                kind = spec[0]
                meta = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                if meta.get("forceInput"):
                    continue
                if isinstance(kind, (list, tuple)) or (isinstance(kind, str) and kind in _WIDGET_PRIMITIVES):
                    fields.append(name)
                    if kind == "INT" and (meta.get("control_after_generate") or name in {"seed", "noise_seed"}):
                        fields.append(f"__control_after_generate_{name}")
        return fields
    except Exception:
        return []


def _visual_node_inputs(node, node_types, *, allowed_types=None, link_values=None, passthrough_links=frozenset()):
    node_type = node.get("type")
    values = node.get("widgets_values")
    if isinstance(values, dict):
        inputs = dict(values)
    elif node_type in _POWER_LORA_LOADERS and isinstance(values, list):
        lora_rows = [item for item in values if isinstance(item, dict) and "lora" in item]
        inputs = {f"lora_{idx}": item for idx, item in enumerate(lora_rows, 1)}
    elif node_type in _LORA_MANAGER_LOADERS and isinstance(values, list):
        lora_rows = next(
            (item for item in values if isinstance(item, list) and all(isinstance(row, dict) for row in item)),
            [],
        )
        text_val = next((item for item in values if isinstance(item, str)), "")
        inputs = {"text": text_val, "loras": lora_rows}
    elif isinstance(values, list):
        fields = _widget_fields(node_type, node_types, allowed_types=allowed_types)
        if not fields and isinstance(node.get("inputs"), list):
            fields = [
                slot["name"]
                for slot in node["inputs"]
                if isinstance(slot, dict) and isinstance(slot.get("widget"), dict) and isinstance(slot.get("name"), str)
            ]
        inputs = dict(zip(fields, values))
    else:
        inputs = {}
    for slot in node.get("inputs") or ():
        if not isinstance(slot, dict) or slot.get("link") is None:
            continue
        lid = slot["link"]
        sname = slot.get("name")
        if link_values and lid in link_values and isinstance(sname, str):
            inputs[sname] = link_values[lid]
        elif lid in passthrough_links:
            # Unlinked subgraph parameter without an outer widget slot retains the inner node's default.
            continue
        elif sname in inputs:
            inputs.pop(sname, None)
    return inputs


def _subgraph_link_values(outer_node, subgraph, parent_link_values, parent_passthrough_links=frozenset()):
    values = outer_node.get("widgets_values")
    slots = [s for s in (outer_node.get("inputs") or ()) if isinstance(s, dict)]
    slots_by_name = {s["name"]: s for s in slots if isinstance(s.get("name"), str)}
    explicit_widget_slots = [s for s in slots if isinstance(s.get("widget"), dict)]
    slot_values = {}
    externally_linked = set()

    if explicit_widget_slots or isinstance(values, dict):
        widget_idx = 0
        for slot in slots:
            name = slot.get("name")
            is_widget = isinstance(slot.get("widget"), dict)
            widget_val = None
            has_widget_val = False
            if is_widget and isinstance(values, list):
                if widget_idx < len(values):
                    widget_val = values[widget_idx]
                    has_widget_val = True
                widget_idx += 1
            elif isinstance(values, dict) and isinstance(name, str) and name in values:
                widget_val = values[name]
                has_widget_val = True
            link_id = slot.get("link")
            if link_id is not None:
                if parent_link_values and link_id in parent_link_values and isinstance(name, str):
                    slot_values[name] = parent_link_values[link_id]
                elif link_id not in parent_passthrough_links and isinstance(name, str):
                    externally_linked.add(name)
            elif has_widget_val and isinstance(name, str):
                slot_values[name] = widget_val
    else:
        for slot in slots:
            name = slot.get("name")
            link_id = slot.get("link")
            if link_id is not None and isinstance(name, str):
                if parent_link_values and link_id in parent_link_values:
                    slot_values[name] = parent_link_values[link_id]
                elif link_id not in parent_passthrough_links:
                    externally_linked.add(name)
        if isinstance(values, list):
            widget_idx = 0
            for sg_in in subgraph.get("inputs") or ():
                if not isinstance(sg_in, dict):
                    continue
                in_name = sg_in.get("name")
                if not isinstance(in_name, str) or in_name in slots_by_name:
                    continue
                kind = sg_in.get("type")
                if isinstance(kind, str) and kind in _WIDGET_PRIMITIVES and widget_idx < len(values):
                    slot_values[in_name] = values[widget_idx]
                    widget_idx += 1

    inner_links = {}
    passthrough_links = set()
    for sg_in in subgraph.get("inputs") or ():
        if not isinstance(sg_in, dict):
            continue
        in_name = sg_in.get("name")
        lids = sg_in.get("linkIds") or ()
        if in_name in slot_values:
            for lid in lids:
                inner_links[lid] = slot_values[in_name]
        elif in_name not in externally_linked:
            passthrough_links.update(lids)
    return inner_links, frozenset(passthrough_links)


def _expand_visual_nodes(
    container,
    subgraphs,
    node_types,
    *,
    allowed_types=None,
    prefix="",
    parent_bypassed=False,
    link_values=None,
    passthrough_links=frozenset(),
    stack=frozenset(),
):
    for n in container.get("nodes") or ():
        if not isinstance(n, dict) or "id" not in n:
            continue
        node_id = f"{prefix}{n['id']}"
        bypassed = parent_bypassed or (n.get("mode") in {2, 4})
        node_type = n.get("type")
        if isinstance(node_type, str) and node_type in subgraphs and node_type not in stack and len(stack) < 8:
            sg = subgraphs[node_type]
            inner_links, inner_passthrough = _subgraph_link_values(n, sg, link_values, passthrough_links)
            yield from _expand_visual_nodes(
                sg,
                subgraphs,
                node_types,
                allowed_types=allowed_types,
                prefix=f"{node_id}:",
                parent_bypassed=bypassed,
                link_values=inner_links,
                passthrough_links=inner_passthrough,
                stack=stack | {node_type},
            )
        else:
            inputs = _visual_node_inputs(
                n, node_types, allowed_types=allowed_types, link_values=link_values, passthrough_links=passthrough_links,
            )
            yield node_id, node_type, inputs, bypassed, n


DIRECTORIES = {x: x for x in ("checkpoints", "loras", "vae", "diffusion_models", "text_encoders",
                              "clip_vision", "controlnet", "upscale_models", "embeddings",
                              "latent_upscale_models", "SEEDVR2")}
DIRECTORIES.update(
    unet="diffusion_models",
    clip="text_encoders",
    ultralytics_bbox="ultralytics/bbox",
    ultralytics_segm="ultralytics/segm",
)
_DIRECTORY_ALIASES = {"unet": "diffusion_models", "clip": "text_encoders"}


def directories():
    result = {**DIRECTORIES, **json.loads(os.getenv("MODEL_LIBRARY_DIRECTORIES", "{}"))}
    return {k: relative_path(v) for k, v in result.items()}


def parse_ultralytics_reference(value: str) -> tuple[str, str] | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().replace("\\", "/")
    if not cleaned or cleaned.lower() in _IGNORED_REFS:
        return None
    if cleaned.startswith("bbox/"):
        ref = cleaned[len("bbox/"):]
        return ("ultralytics_bbox", ref) if ref and ref.lower() not in _IGNORED_REFS else None
    if cleaned.startswith("segm/"):
        ref = cleaned[len("segm/"):]
        return ("ultralytics_segm", ref) if ref and ref.lower() not in _IGNORED_REFS else None
    lower = cleaned.lower()
    category = "ultralytics_segm" if ("-seg" in lower or "_seg" in lower) else "ultralytics_bbox"
    return category, cleaned


def split_target_path(target: str, directory_map: dict[str, str] | None = None) -> tuple[str, str] | None:
    """Split a model target like 'ultralytics/bbox/hand_yolov8s.pt' into (category, relative_name)."""
    if not isinstance(target, str) or not target:
        return None
    normalized = target.strip().replace("\\", "/").removeprefix("models/").strip("/")
    if not normalized or "/" not in normalized:
        return None
    dmap = directory_map if directory_map is not None else directories()
    canonical_for = {key: _DIRECTORY_ALIASES.get(key, key) for key in dmap}
    prefixes: dict[str, str] = {}
    for key, rel_dir in dmap.items():
        canon = canonical_for[key]
        prefixes.setdefault(rel_dir, canon)
        prefixes.setdefault(key, canon)
    for prefix in sorted(prefixes, key=len, reverse=True):
        head = prefix + "/"
        if normalized.startswith(head):
            rest = normalized[len(head):]
            if rest:
                return prefixes[prefix], rest
    return None


def rules():
    return {**RULES, **json.loads(os.getenv("MODEL_DEPENDENCY_RULES", "{}"))}


def weights_of(workflow):
    manifest = workflow.get("manifest") or {}
    return manifest.get("weight_files") or (manifest.get("dependencies") or {}).get("weight_files") or []


def _resolve_hint_category(raw_dir, directory_map, *, node_type="", field="", ref=""):
    if isinstance(raw_dir, str) and raw_dir.strip():
        cleaned = raw_dir.strip().replace("\\", "/").removeprefix("models/").strip("/")
        if cleaned in directory_map:
            return _DIRECTORY_ALIASES.get(cleaned, cleaned)
        for cat, rel_dir in directory_map.items():
            if rel_dir == cleaned:
                return _DIRECTORY_ALIASES.get(cat, cat)
        if cleaned.lower() == "seedvr2" and "SEEDVR2" in directory_map:
            return "SEEDVR2"
    return _guess_model_type_from_node(node_type, field, ref)


def _apply_hint_metadata(dep, candidates):
    urls, digests, short_hashes, sizes = set(), set(), set(), set()
    for hint in candidates:
        if isinstance(hint.get("url"), str) and hint["url"].strip():
            try:
                urls.add(https_url(hint["url"].strip()))
            except ModelError:
                dep["source_error"] = "节点来源链接无效，需手动补充"
        digest = hint.get("sha256")
        if not digest and str(hint.get("hash_type", "")).lower().replace("-", "") == "sha256":
            digest = hint.get("hash")
        if isinstance(digest, str) and SHA.fullmatch(digest):
            digests.add(digest.lower())
        else:
            raw_short = hint.get("hash") or hint.get("autov2") or hint.get("auto_v2")
            if isinstance(raw_short, str):
                cleaned_short = raw_short.strip()
                if _HEX_HASH_PREFIX_RE.fullmatch(cleaned_short) and len(cleaned_short) < 64:
                    short_hashes.add(cleaned_short.lower())
        if type(hint.get("size")) is int and hint["size"] > 0:
            sizes.add(hint["size"])
        if isinstance(hint.get("architecture"), str) and hint["architecture"].strip():
            dep["architecture"] = hint["architecture"].strip()
    if len(urls) > 1 or len(digests) > 1 or len(sizes) > 1:
        dep["source_conflict"] = True
    if len(urls) == 1:
        dep["source_hint"] = next(iter(urls))
    if len(digests) == 1:
        dep["expected_sha256"] = next(iter(digests))
    elif len(short_hashes) == 1 and not dep.get("expected_sha256"):
        dep["hash_prefix"] = next(iter(short_hashes))
    if len(sizes) == 1:
        dep["expected_size"] = next(iter(sizes))


def _strip_weight_ext(name: str) -> str:
    lower = name.lower()
    for ext in _STEM_WEIGHT_EXTS:
        if lower.endswith(ext):
            return name[: -len(ext)]
    return name


def _lora_manager_items(inputs: dict) -> list[dict]:
    raw = inputs.get("loras")
    if isinstance(raw, dict) and isinstance(raw.get("__value__"), list):
        items = raw["__value__"]
    elif isinstance(raw, list):
        items = raw
    else:
        items = []
    structured = [item for item in items if isinstance(item, dict) and isinstance(item.get("name"), str)]
    if structured:
        return structured
    text = inputs.get("text")
    if not isinstance(text, str) or "<lora:" not in text:
        return []
    parsed = []
    for match in _LORA_TAG_RE.finditer(text):
        name = match.group(1).strip()
        if not name:
            continue
        parts = [p.strip() for p in match.group(2).split(":")]
        entry = {"name": name, "active": True}
        try:
            if parts and parts[0]:
                entry["strength"] = float(parts[0])
            if len(parts) > 1 and parts[1]:
                entry["clipStrength"] = float(parts[1])
        except ValueError:
            pass
        parsed.append(entry)
    return parsed


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def scan(workflow, *, node_types=None, include_hints=False):
    graph = workflow.get("api_graph") or (workflow.get("image_extraction") or {}).get("prompt")
    visual = (workflow.get("image_extraction") or {}).get("workflow") or workflow.get("editable_graph") or {}
    nodes = [(str(i), n.get("class_type"), n.get("inputs") or {}, False)
             for i, n in (graph or {}).items() if isinstance(n, dict)]
    mapping = rules()
    visual_nodes = {}
    visual_meta = {}
    if isinstance(visual, dict) and isinstance(visual.get("nodes"), list):
        defs = visual.get("definitions")
        raw_subgraphs = (defs.get("subgraphs") or ()) if isinstance(defs, dict) else ()
        subgraphs = {
            sg["id"]: sg
            for sg in raw_subgraphs
            if isinstance(sg, dict) and isinstance(sg.get("id"), str) and isinstance(sg.get("nodes"), list)
        }
        expanded = list(_expand_visual_nodes(visual, subgraphs, node_types, allowed_types=mapping))
        if not graph:
            for node_id, node_type, inputs, bypassed, raw_node in expanded:
                nodes.append((node_id, node_type, inputs, bypassed))
                visual_nodes[node_id] = raw_node
                visual_meta[node_id] = (node_type, bypassed)
        else:
            for node_id, node_type, _inputs, bypassed, raw_node in expanded:
                visual_nodes[node_id] = raw_node
                visual_meta[node_id] = (node_type, bypassed)
            for n in visual.get("nodes", []):
                if isinstance(n, dict) and "id" in n:
                    visual_nodes.setdefault(str(n["id"]), n)
                    visual_meta.setdefault(str(n["id"]), (n.get("type"), n.get("mode") in {2, 4}))
    dependencies = []

    def append(node_id, node_type, field, reference, category, required, **extra):
        if not isinstance(reference, str) or reference.lower() in _IGNORED_REFS:
            return
        ident = hashlib.sha256(f"{node_id}:{field}:{reference}".encode()).hexdigest()[:24]
        dependencies.append({"id": ident, "node_id": node_id, "node_type": node_type, "field": field,
                             "reference": reference, "model_type": category, "architecture": "unknown",
                             "required": required, "status": "unresolved", "model_id": None, **extra})

    for node_id, node_type, inputs, bypassed in nodes:
        if node_type in _POWER_LORA_LOADERS:
            for field, value in inputs.items():
                if re.fullmatch(r"lora_\d+", field) and isinstance(value, dict):
                    strengths = {f"{field}.{key}": value[key] for key in ("strength", "strengthTwo")
                                 if _is_finite_number(value.get(key))}
                    active = value.get("on") is not False and any(v != 0 for v in strengths.values())
                    append(node_id, node_type, f"{field}.lora", value.get("lora"), "loras", not bypassed and active,
                           bypassed=bypassed, enabled_field=f"{field}.on", strengths=strengths)
            continue
        if node_type in _LORA_MANAGER_LOADERS:
            for idx, item in enumerate(_lora_manager_items(inputs), 1):
                name = item["name"].strip()
                strengths = {
                    f"loras.{idx}.{key}": item[key]
                    for key in ("strength", "clipStrength")
                    if _is_finite_number(item.get(key))
                }
                active = item.get("active", True) is not False and (
                    not strengths or any(v != 0 for v in strengths.values())
                )
                append(
                    node_id,
                    node_type,
                    f"loras.{idx}.name",
                    name,
                    "loras",
                    not bypassed and active,
                    bypassed=bypassed,
                    enabled_field=f"loras.{idx}.active",
                    match_stem=True,
                    strengths=strengths,
                )
            continue
        rule = mapping.get(node_type, {})
        for field, category in rule.items():
            if node_type == "UltralyticsDetectorProvider" and field == "model_name":
                raw_val = inputs.get(field)
                parsed = parse_ultralytics_reference(raw_val)
                if parsed:
                    ultra_cat, ultra_ref = parsed
                    extra = {"raw_reference": raw_val.strip().replace("\\", "/")} if raw_val.strip().replace("\\", "/") != ultra_ref else {}
                    append(node_id, node_type, field, ultra_ref, ultra_cat, not bypassed,
                           bypassed=bypassed, strengths={}, **extra)
                continue
            required = not bypassed
            disabled_by_switch = False
            lora_strengths = {}
            if category == "loras":
                strength_keys = ("strength_model", "strength_clip")
                if node_type == "Lora Loader Stack (rgthree)" and re.fullmatch(r"lora_\d+", field):
                    strength_keys = (f"strength_{field.split('_', 1)[1]}",)
                elif node_type == "CR LoRA Stack" and re.fullmatch(r"lora_name_\d+", field):
                    slot = field.rsplit("_", 1)[1]
                    strength_keys = (f"model_weight_{slot}", f"clip_weight_{slot}")
                    if str(inputs.get(f"switch_{slot}", "")).strip().lower() == "off":
                        required = False
                        disabled_by_switch = True
                raw_strengths = [inputs[k] for k in strength_keys if k in inputs]
                if raw_strengths and all(_is_finite_number(v) and v == 0 for v in raw_strengths):
                    required = False
                lora_strengths = {k: inputs[k] for k in strength_keys if _is_finite_number(inputs.get(k))}
            extra = {"disabled_by_switch": True} if disabled_by_switch else {}
            append(node_id, node_type, field, inputs.get(field), category, required,
                   bypassed=bypassed, strengths=lora_strengths, **extra)
        if node_type in {"CLIPTextEncode", "CLIPTextEncodeSDXL"}:
            for field in ("text", "text_g", "text_l"):
                if isinstance(inputs.get(field), str):
                    for name in re.findall(r"\bembedding:([^\s,():]+)", inputs[field]):
                        append(node_id, node_type, field, name, "embeddings", not bypassed, embedding=True)
        # Unknown loaders remain visible without treating arbitrary strings as filenames.
        stripped_node_type = _NON_LOADER_LOAD_SUBSTR_RE.sub("", node_type) if node_type else ""
        if (
            not rule
            and node_type
            and re.search(r"(load|lora)", stripped_node_type, re.I)
            and node_type not in _NON_MODEL_NODE_TYPES
            and not ("loader" not in node_type.lower() and _NON_LOADER_UTILITY_RE.search(node_type))
        ):
            append(node_id, node_type, "?", "需补充节点识别规则", "unknown", not bypassed, status="manual_review")
    # ComfyUI publishes top-level model metadata and node templates can provide it per node.
    global_hints = visual.get("models", []) if isinstance(visual, dict) else []
    directory_map = directories()
    for dep in dependencies:
        node = visual_nodes.get(dep["node_id"], {})
        local_hints = (node.get("properties") or {}).get("models") or []
        hints = [
            (hint, scoped)
            for candidates, scoped in ((local_hints, True), (global_hints, False)) if isinstance(candidates, list)
            for hint in candidates
        ]
        candidates = []
        ref_names = {dep["reference"]}
        if dep.get("raw_reference"):
            ref_names.add(dep["raw_reference"])
        expected_dir = directory_map.get(dep["model_type"])
        for hint, scoped in hints:
            if not isinstance(hint, dict) or hint.get("name") not in ref_names:
                continue
            directory = hint.get("directory")
            if not (directory is None and scoped):
                if not isinstance(directory, str):
                    continue
                cleaned_dir = directory.strip().replace("\\", "/").removeprefix("models/").strip("/")
                hint_dir = directory_map.get(cleaned_dir, cleaned_dir)
                if hint_dir != expected_dir and not (
                    cleaned_dir == "ultralytics" and dep.get("raw_reference") and hint.get("name") == dep.get("raw_reference")
                ) and not (
                    expected_dir == "SEEDVR2" and cleaned_dir.lower() == "seedvr2"
                ):
                    continue
            candidates.append(hint)
        _apply_hint_metadata(dep, candidates)

    if include_hints:
        known_node_refs = set()
        known_global_refs = set()
        widget_node_dirs: set[tuple[str, str]] = set()
        for d in dependencies:
            if d["status"] == "manual_review":
                continue
            norm_dir = directory_map.get(d["model_type"], d["model_type"])
            known_node_refs.add((d["node_id"], d["reference"]))
            known_global_refs.add((d["reference"], norm_dir))
            widget_node_dirs.add((d["node_id"], norm_dir))
            if d.get("raw_reference"):
                known_node_refs.add((d["node_id"], d["raw_reference"]))
                known_global_refs.add((d["raw_reference"], "ultralytics"))
                known_global_refs.add((d["raw_reference"], norm_dir))
        resolved_unknown_nodes = set()

        # Fallback 1: explicit node properties.models & top-level workflow.models metadata.
        for node_id, raw_node in visual_nodes.items():
            local_hints = (raw_node.get("properties") or {}).get("models") or []
            if not isinstance(local_hints, list):
                continue
            node_type, bypassed = visual_meta.get(node_id, (raw_node.get("type") or "UnknownNode", raw_node.get("mode") in {2, 4}))
            grouped = {}
            for hint in local_hints:
                if not isinstance(hint, dict):
                    continue
                name = hint.get("name")
                if not isinstance(name, str) or name.strip().lower() in _IGNORED_REFS:
                    continue
                name = name.strip()
                if (node_id, name) in known_node_refs:
                    continue
                grouped.setdefault(name, []).append(hint)
            for name, hint_items in grouped.items():
                first_dir = next((h.get("directory") for h in hint_items if isinstance(h.get("directory"), str)), None)
                category = _resolve_hint_category(first_dir, directory_map, node_type=node_type, field="properties.models", ref=name)
                cat_dir = directory_map.get(category, category)
                is_stale = (node_id, cat_dir) in widget_node_dirs
                append(
                    node_id,
                    node_type,
                    "properties.models",
                    name,
                    category,
                    False if is_stale else (not bypassed),
                    bypassed=bypassed,
                    detected_via="metadata",
                )
                dep = dependencies[-1]
                if is_stale:
                    dep["stale_metadata"] = True
                _apply_hint_metadata(dep, hint_items)
                known_node_refs.add((node_id, name))
                known_global_refs.add((name, cat_dir))
                resolved_unknown_nodes.add(node_id)

        if isinstance(global_hints, list):
            grouped_global = {}
            for hint in global_hints:
                if not isinstance(hint, dict):
                    continue
                name = hint.get("name")
                if not isinstance(name, str) or name.strip().lower() in _IGNORED_REFS:
                    continue
                name = name.strip()
                category = _resolve_hint_category(hint.get("directory"), directory_map, field="workflow.models", ref=name)
                key = (name, directory_map.get(category, category))
                if key in known_global_refs:
                    continue
                grouped_global.setdefault((name, category), []).append(hint)
            for (name, category), hint_items in grouped_global.items():
                append(
                    "workflow",
                    "工作流元数据",
                    "models",
                    name,
                    category,
                    True,
                    detected_via="metadata",
                )
                dep = dependencies[-1]
                _apply_hint_metadata(dep, hint_items)
                known_global_refs.add((name, directory_map.get(category, category)))

        # Fallback 2: weight filename clues inside unrecognized loader nodes.
        for node_id, node_type, inputs, bypassed in nodes:
            if (
                not node_type
                or node_type in mapping
                or node_type in _POWER_LORA_LOADERS
                or node_type in _LORA_MANAGER_LOADERS
                or node_type in _NON_MODEL_NODE_TYPES
            ):
                continue
            if not _HINT_LOADER_RE.search(node_type):
                continue
            raw_node = visual_nodes.get(node_id) or {}
            extracted = list(_extract_weight_strings(inputs))
            if not extracted and raw_node.get("widgets_values") is not None:
                extracted = list(_extract_weight_strings(raw_node.get("widgets_values"), prefix="widgets"))
            seen_refs = set()
            for field, ref in extracted:
                if ref in seen_refs or (node_id, ref) in known_node_refs:
                    continue
                seen_refs.add(ref)
                category = _guess_model_type_from_node(node_type, field, ref)
                append(
                    node_id,
                    node_type,
                    field,
                    ref,
                    category,
                    not bypassed,
                    bypassed=bypassed,
                    detected_via="heuristic",
                )
                known_node_refs.add((node_id, ref))
                resolved_unknown_nodes.add(node_id)

        if resolved_unknown_nodes:
            dependencies = [
                d for d in dependencies
                if not (d["status"] == "manual_review" and d["node_id"] in resolved_unknown_nodes)
            ]

    # Reviewed legacy manifests supply exact source identity; no filename-only source inference.
    for dep in dependencies:
        if dep["status"] == "manual_review":
            continue
        matches = [w for w in weights_of(workflow)
                   if w.get("target") == f"{directory_map.get(dep['model_type'], dep['model_type'])}/{dep['reference']}"]
        if len(matches) == 1:
            weight = matches[0]
            dep["weight"] = copy.deepcopy(weight)
            dep["expected_sha256"] = weight.get("sha256") or dep.get("expected_sha256")
            if type(weight.get("size")) is int and weight["size"] > 0 and not dep.get("expected_size"):
                dep["expected_size"] = weight["size"]
            if isinstance(weight.get("display_name"), str) and weight["display_name"].strip():
                dep["display_name"] = weight["display_name"].strip()
            dep["architecture"] = weight.get("architecture") or dep["architecture"]
            if not dep.get("source_hint"):
                derived = source_url_of(dep)
                if derived:
                    dep["source_hint"] = derived
    return dependencies


def identity_matches(dep, model):
    sha = str(dep.get("expected_sha256") or "").strip().lower()
    model_sha = str(model.get("sha256") or model.get("expected_sha256") or "").strip().lower()
    if sha and model_sha and model_sha != sha:
        return False
    exp_size = dep.get("expected_size")
    model_size = model.get("size") or model.get("expected_size")
    if (
        isinstance(exp_size, int)
        and not isinstance(exp_size, bool)
        and exp_size > 0
        and isinstance(model_size, int)
        and not isinstance(model_size, bool)
        and model_size > 0
        and model_size != exp_size
    ):
        return False
    if sha and model_sha == sha:
        return True
    weight = dep.get("weight") or {}
    identity = model.get("source_identity") or {}
    if weight.get("source") == "drive":
        return bool(weight.get("drive_file_id")) and weight.get("drive_file_id") == model.get("drive_file_id")
    if weight.get("source") == "civitai" and model.get("source") == "civitai":
        w_ident = weight.get("source_identity") or {}
        if w_ident.get("version_id") is not None and w_ident.get("file_id") is not None:
            return (
                identity.get("version_id") == w_ident.get("version_id")
                and identity.get("file_id") == w_ident.get("file_id")
            )
    return bool(weight.get("repo_id") and all(weight.get(k) == identity.get(k) for k in ("repo_id", "revision", "filename")))


def _type_compatible(dep_type, model_type):
    return dep_type == "unknown" or model_type == dep_type


def _is_available_model(model):
    """True when a library record is ready in Drive or explicitly bound as a remote-only link."""
    if not isinstance(model, dict):
        return False
    state = model.get("state")
    if state == "ready":
        return True
    if state == "remote_only":
        ext = model.get("external_source")
        return bool(model.get("download_url") or (isinstance(ext, dict) and ext.get("download_url")))
    return False


def _model_match_rank(model):
    if not isinstance(model, dict):
        return 3
    if model.get("state") == "ready":
        return 0
    if _is_available_model(model):
        return 1
    return 2


def match(dependencies, models, previous=()):
    previous = {d["id"]: d for d in previous}
    for dep in dependencies:
        old = previous.get(dep["id"], {})
        bound = next((m for m in models if m["id"] == old.get("model_id")), None)
        if bound:
            dep.update({k: old[k] for k in ("model_id", "confirmed", "strengths", "disabled", "replacement", "required") if k in old})
            dep["status"] = "matched" if _is_available_model(bound) else bound.get("state", "pending")
            if bound.get("state") == "remote_only" and _is_available_model(bound):
                dep["remote_only"] = True
            else:
                dep.pop("remote_only", None)
            continue
        if dep["status"] == "manual_review":
            continue
        dep["model_id"] = None
        dep.pop("remote_only", None)
        exact = [m for m in models if _type_compatible(dep["model_type"], m.get("model_type")) and identity_matches(dep, m)]
        if exact:
            model = sorted(exact, key=_model_match_rank)[0]
            avail = _is_available_model(model)
            dep.update(model_id=model["id"], status="matched" if avail else model.get("state", "pending"))
            if avail and model.get("state") == "remote_only":
                dep["remote_only"] = True
        else:
            ref_name = PurePosixPath(str(dep["reference"]).replace("\\", "/")).name
            ref_stem = _strip_weight_ext(ref_name) if dep.get("match_stem") else None
            dep["candidates"] = [
                m["id"]
                for m in models
                if _type_compatible(dep["model_type"], m.get("model_type"))
                and (
                    ref_name == m.get("filename")
                    or (ref_stem is not None and _strip_weight_ext(m.get("filename") or "") == ref_stem)
                )
            ]
            dep["status"] = "needs_confirmation" if dep["candidates"] else "unresolved"
    return dependencies


def _normalize_inspect_payload(payload):
    if not isinstance(payload, dict) or not payload:
        raise ModelError("请提供有效的工作流 JSON 对象")
    warnings = []
    def select_graph(candidates, validate):
        for key, graph in candidates:
            if graph is None or graph == {}:
                continue
            if validate(graph):
                return graph
            warnings.append(f"{key} 字段不是有效的节点图，已跳过")
        return None

    # Studio bundle or image extraction wrapper
    if any(k in payload for k in ("api_graph", "editable_graph", "image_extraction", "manifest")):
        normalized = {}
        manifest = payload.get("manifest")
        if manifest is not None:
            if not isinstance(manifest, dict) or not isinstance(manifest.get("dependencies") or {}, dict):
                raise ModelError("工作流包的 manifest 格式无效")
            normalized["manifest"] = manifest
            weights = weights_of(normalized)
            if not isinstance(weights, list) or not all(isinstance(weight, dict) for weight in weights):
                raise ModelError("工作流包的 weight_files 必须为对象数组")
        extraction = payload.get("image_extraction")
        if extraction is not None and not isinstance(extraction, dict):
            warnings.append("image_extraction 字段不是有效的对象，已跳过")
            extraction = None
        extraction = extraction or {}
        api_graph = select_graph(
            (("api_graph", payload.get("api_graph")), ("image_extraction.prompt", extraction.get("prompt"))),
            _is_api_prompt_graph,
        )
        visual = select_graph(
            (("image_extraction.workflow", extraction.get("workflow")), ("editable_graph", payload.get("editable_graph"))),
            _is_visual_workflow,
        )
        if not api_graph and not visual:
            raise ModelError("工作流包中未找到可识别的节点图（缺少 api_graph / editable_graph / workflow）")
        normalized.update(api_graph=api_graph, editable_graph=visual)
        node_count = len(api_graph) if api_graph else len(visual["nodes"])
        fmt = "bundle" if "manifest" in normalized else ("both" if api_graph and visual else ("api" if api_graph else "visual"))
    elif "workflow" in payload or "prompt" in payload:
        visual = payload.get("workflow")
        prompt = payload.get("prompt")
        if visual is not None and not _is_visual_workflow(visual):
            warnings.append("workflow 字段不是有效的可视化工作流结构，已跳过")
            visual = None
        if prompt is not None and not _is_api_prompt_graph(prompt):
            warnings.append("prompt 字段不是有效的 API 工作流结构，已跳过")
            prompt = None
        if not visual and not prompt:
            raise ModelError("未检测到有效的 ComfyUI workflow 或 API prompt")
        normalized = {"image_extraction": {"workflow": visual, "prompt": prompt}}
        node_count = len(prompt) if isinstance(prompt, dict) else len(visual["nodes"])
        fmt = "both" if visual and prompt else ("api" if prompt else "visual")
    elif _is_visual_workflow(payload):
        normalized = {"editable_graph": payload}
        node_count = len(payload["nodes"])
        fmt = "visual"
    elif _is_api_prompt_graph(payload):
        normalized = {"api_graph": payload}
        node_count = len(payload)
        fmt = "api"
    else:
        raise ModelError("无法识别的工作流 JSON 格式，请导入 ComfyUI 工作流 JSON、API prompt JSON 或 PNG 原图")

    if node_count > 10000:
        raise ModelError("工作流节点数量超过 10000 上限")
    return normalized, fmt, node_count, warnings


def _model_registered_paths(model):
    paths = set()
    rel = str(model.get("relative_path") or model.get("filename") or "").strip().replace("\\", "/").lstrip("/")
    if rel:
        paths.add(rel)
    legacy = model.get("legacy_target")
    if legacy and not model.get("relative_path"):
        split = split_target_path(str(legacy))
        model_type = _DIRECTORY_ALIASES.get(model.get("model_type"), model.get("model_type"))
        if split and split[0] == model_type and split[1]:
            paths.add(split[1])
    if model.get("drive_file_id") and model.get("filename"):
        paths.add(f"{model['drive_file_id']}-{model['filename']}")
    return paths


def _model_matches_runtime_reference(dep, model):
    raw_ref = str(dep.get("reference") or "").strip()
    if not raw_ref or "\\" in raw_ref or raw_ref.startswith("/"):
        return False
    ref = raw_ref
    paths = _model_registered_paths(model)
    if ref in paths:
        return True
    if not (dep.get("embedding") or dep.get("match_stem")):
        return False
    ref_stem = _strip_weight_ext(ref)
    if any(_strip_weight_ext(p) == ref_stem for p in paths):
        return True
    if dep.get("match_stem") and "/" not in ref_stem:
        if any(_strip_weight_ext(PurePosixPath(p).name) == ref_stem for p in paths):
            return True
    return False


def _weight_source_identity_conflicts(dep, model):
    """Return True when dep['weight'] declares an explicit source identity that conflicts with model."""
    weight = dep.get("weight")
    if not isinstance(weight, dict) or not weight:
        return False
    m_ident = model.get("source_identity") if isinstance(model.get("source_identity"), dict) else {}
    w_source = str(weight.get("source") or "").strip().lower()
    m_source = str(model.get("source") or "").strip().lower()

    w_drive = str(weight.get("drive_file_id") or "").strip()
    if w_drive:
        m_drive = str(model.get("drive_file_id") or "").strip()
        if m_drive != w_drive:
            return True

    w_ident = weight.get("source_identity") if isinstance(weight.get("source_identity"), dict) else {}
    if w_source == "civitai" or any(w_ident.get(k) is not None for k in ("version_id", "file_id")):
        w_ver = w_ident.get("version_id") if w_ident.get("version_id") is not None else weight.get("version_id")
        w_file = w_ident.get("file_id") if w_ident.get("file_id") is not None else weight.get("file_id")
        if w_ver is not None or w_file is not None:
            if m_source and m_source != "civitai":
                return True
            if w_ver is not None and m_ident.get("version_id") is not None and str(m_ident["version_id"]) != str(w_ver):
                return True
            if w_file is not None and m_ident.get("file_id") is not None and str(m_ident["file_id"]) != str(w_file):
                return True
            if m_source == "civitai" and (
                (w_ver is not None and m_ident.get("version_id") is None)
                or (w_file is not None and m_ident.get("file_id") is None)
            ):
                return True

    if w_source == "huggingface" or weight.get("repo_id") or w_ident.get("repo_id"):
        w_repo = w_ident.get("repo_id") or weight.get("repo_id")
        w_rev = w_ident.get("revision") or weight.get("revision")
        w_fname = w_ident.get("filename") or weight.get("filename")
        if w_repo or w_rev or w_fname:
            if m_source and m_source != "huggingface":
                return True
            if w_repo and m_ident.get("repo_id") and str(m_ident["repo_id"]) != str(w_repo):
                return True
            if w_rev and m_ident.get("revision") and str(m_ident["revision"]) != str(w_rev):
                return True
            if w_fname and m_ident.get("filename") and str(m_ident["filename"]) != str(w_fname):
                return True

    return False


def _filter_ready_filename_candidates(dep, by_id):
    """Return ``(filtered_candidates, failure_reason_or_none)`` for filename/stem matching."""
    if dep.get("status") != "needs_confirmation":
        return [], None
    ready_cands = [
        by_id[cid]
        for cid in (dep.get("candidates") or ())
        if cid in by_id and _is_available_model(by_id[cid])
    ]
    if not ready_cands:
        return [], None
    path_ready = [c for c in ready_cands if _model_matches_runtime_reference(dep, c)]
    if not path_ready:
        return [], "path_mismatch"
    exp_sha = str(dep.get("expected_sha256") or "").strip().lower()
    if exp_sha:
        sha_ok = [
            c
            for c in path_ready
            if str(c.get("sha256") or c.get("expected_sha256") or "").strip().lower() == exp_sha
        ]
        if not sha_ok:
            has_conflicting_sha = any(
                str(c.get("sha256") or c.get("expected_sha256") or "").strip() for c in path_ready
            )
            return [], "hash_mismatch" if has_conflicting_sha else "identity_unverified"
        path_ready = sha_ok
    exp_size = dep.get("expected_size")
    if isinstance(exp_size, int) and not isinstance(exp_size, bool) and exp_size > 0:
        size_ok = [
            c
            for c in path_ready
            if not (
                isinstance(c.get("size") or c.get("expected_size"), int)
                and not isinstance(c.get("size") or c.get("expected_size"), bool)
                and (c.get("size") or c.get("expected_size")) > 0
                and (c.get("size") or c.get("expected_size")) != exp_size
            )
        ]
        if not size_ok:
            return [], "size_mismatch"
        path_ready = size_ok
    source_ok = [c for c in path_ready if not _weight_source_identity_conflicts(dep, c)]
    if not source_ok:
        return [], "source_identity_mismatch"
    return source_ok, None


def _unique_ready_basename_candidate(dep, by_id):
    """Return a unique ready basename candidate when only the subdirectory prefix differs."""
    if dep.get("status") != "needs_confirmation":
        return None
    ready_cands = [
        by_id[cid]
        for cid in (dep.get("candidates") or ())
        if cid in by_id and _is_available_model(by_id[cid])
    ]
    if not ready_cands:
        return None
    exp_sha = str(dep.get("expected_sha256") or "").strip().lower()
    if exp_sha:
        ready_cands = [
            c
            for c in ready_cands
            if str(c.get("sha256") or c.get("expected_sha256") or "").strip().lower() == exp_sha
        ]
        if not ready_cands:
            return None
    exp_size = dep.get("expected_size")
    if isinstance(exp_size, int) and not isinstance(exp_size, bool) and exp_size > 0:
        ready_cands = [
            c
            for c in ready_cands
            if not (
                isinstance(c.get("size") or c.get("expected_size"), int)
                and not isinstance(c.get("size") or c.get("expected_size"), bool)
                and (c.get("size") or c.get("expected_size")) > 0
                and (c.get("size") or c.get("expected_size")) != exp_size
            )
        ]
        if not ready_cands:
            return None
    ready_cands = [c for c in ready_cands if not _weight_source_identity_conflicts(dep, c)]
    if not ready_cands:
        return None
    if len(ready_cands) == 1:
        return ready_cands[0]
    physical_keys = {
        (
            str(c.get("drive_file_id") or "").strip(),
            str(c.get("sha256") or "").strip().lower(),
        )
        for c in ready_cands
    }
    if len(physical_keys) == 1:
        drive_id_val, sha_val = next(iter(physical_keys))
        if drive_id_val and sha_val:
            ready_cands.sort(key=lambda c: str(c.get("id") or ""))
            return ready_cands[0]
    return None


def _unique_ready_filename_candidate(dep, by_id):
    """Return ``(model_or_none, match_kind_or_none)`` for a runtime-compatible filename/stem match."""
    path_ready, failure = _filter_ready_filename_candidates(dep, by_id)
    if not path_ready:
        return None, failure
    if len(path_ready) == 1:
        return path_ready[0], "exact_filename"
    physical_keys = {
        (
            str(c.get("drive_file_id") or "").strip(),
            str(c.get("sha256") or "").strip().lower(),
        )
        for c in path_ready
    }
    if len(physical_keys) == 1:
        drive_id_val, sha_val = next(iter(physical_keys))
        if drive_id_val and sha_val:
            ref_norm = str(dep.get("reference") or "").replace("\\", "/")
            path_ready.sort(
                key=lambda c: (
                    0 if (c.get("relative_path") or c.get("filename")) == ref_norm else 1,
                    str(c.get("id") or ""),
                )
            )
            return path_ready[0], "exact_filename"
    return None, "ambiguous_filename"


def _extract_civitai_air_hints(normalized):
    """Conservatively scan workflow node inputs/widgets for embedded Civitai AIR URNs."""
    graph = normalized.get("api_graph") or (normalized.get("image_extraction") or {}).get("prompt") or {}
    visual = (normalized.get("image_extraction") or {}).get("workflow") or normalized.get("editable_graph") or {}
    hints = []
    seen = set()

    def _add_match(node_id, node_type, m, *, label=None, hash_prefix=None):
        ecosystem = m.group(1).lower()
        air_type = m.group(2).lower()
        model_id = m.group(3)
        version_id = m.group(4)
        urn = m.group(0)
        url = f"https://civitai.com/models/{model_id}?modelVersionId={version_id}"
        model_type = _AIR_MODEL_TYPE_MAP.get(air_type, "unknown")
        clean_label = label.strip().strip("\"'` ") if isinstance(label, str) and label.strip() else None
        key = (node_id, urn.lower(), (clean_label or "").lower())
        if key in seen or len(hints) >= 128:
            return
        seen.add(key)
        entry = {
            "urn": urn,
            "ecosystem": ecosystem,
            "air_type": air_type,
            "model_type": model_type,
            "model_id": int(model_id),
            "version_id": int(version_id),
            "url": url,
            "node_id": str(node_id),
            "node_type": str(node_type or ""),
        }
        if clean_label:
            entry["label"] = clean_label
        if hash_prefix:
            entry["hash_prefix"] = hash_prefix.lower()
        hints.append(entry)

    def _parse_a1111_hashes(text):
        lora_map = {}
        for lm in _A1111_LORA_HASHES_RE.finditer(text):
            for part in lm.group(1).split(","):
                if ":" not in part:
                    continue
                k, v = part.split(":", 1)
                h = v.strip().strip("\"'")
                name = k.strip().strip("\"'")
                if name and _HEX_HASH_PREFIX_RE.fullmatch(h):
                    norm = PurePosixPath(name.replace("\\", "/")).name.lower()
                    lora_map[norm] = h.lower()
                    stem = _strip_weight_ext(norm).lower()
                    if stem:
                        lora_map[stem] = h.lower()
        model_hash_match = _A1111_MODEL_HASH_RE.search(text)
        model_hash = model_hash_match.group(1).lower() if model_hash_match else None
        return lora_map, model_hash

    def _lookup_a1111_hash(label, air_type, lora_map, model_hash):
        if air_type == "checkpoint" and model_hash:
            return model_hash
        if label and lora_map:
            norm = PurePosixPath(label.replace("\\", "/")).name.lower()
            if norm in lora_map:
                return lora_map[norm]
            stem = _strip_weight_ext(norm).lower()
            if stem and stem in lora_map:
                return lora_map[stem]
        return None

    def _scan_text(node_id, node_type, text, *, key_label=None):
        if not isinstance(text, str) or "urn:air:" not in text.lower():
            return
        stripped = text.strip()
        if stripped.startswith(("{", "[")) and len(stripped) <= 200_000:
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
            if isinstance(parsed, (dict, list)):
                _walk(node_id, node_type, parsed, depth=1)
                return
        lora_hash_map, a1111_model_hash = _parse_a1111_hashes(text)
        for line in text.splitlines():
            if "urn:air:" not in line.lower():
                continue
            for m in _CIVITAI_AIR_RE.finditer(line):
                before = line[: m.start()].strip()
                label = key_label
                hash_prefix = None
                segment = ""
                if before:
                    # Handle formats like `"name: urn:air:..."`, `"name (hash): urn:air:..."`, `"name, hash, urn:air:..."`
                    trimmed_before = before.rstrip(", ")
                    comma_parts = [p.strip() for p in trimmed_before.split(",") if p.strip()]
                    segment = comma_parts[-1] if comma_parts else ""
                    if (
                        len(comma_parts) >= 2
                        and _HEX_HASH_PREFIX_RE.fullmatch(segment)
                        and not segment.isdigit()
                    ):
                        hash_prefix = segment
                        segment = comma_parts[-2]
                    if ":" in segment:
                        cand_label = segment.rstrip(": ").rsplit(":", 1)[-1].strip().strip("\"'")
                        cand_label = re.sub(r"\s*\([0-9a-fA-F]{8,64}\)\s*$", "", cand_label).strip()
                        if cand_label and cand_label.lower() not in {"air", "urn", "civitai", "model", "lora"}:
                            label = cand_label
                    elif not label and len(segment) <= 160 and not segment.lower().startswith(("http://", "https://")):
                        cand_label = segment.rstrip(":=- ").strip("\"'")
                        cand_label = re.sub(r"\s*\([0-9a-fA-F]{8,64}\)\s*$", "", cand_label).strip()
                        if cand_label and cand_label.lower() not in {"air", "urn", "civitai"}:
                            label = cand_label
                air_type = m.group(2).lower()
                hash_prefix = _lookup_a1111_hash(label, air_type, lora_hash_map, a1111_model_hash)
                if not hash_prefix and segment:
                    cleaned_seg = _NON_HASH_KV_RE.sub("", segment)
                    explicit = _EXPLICIT_HASH_RE.search(cleaned_seg)
                    if explicit:
                        hash_prefix = explicit.group(1)
                    else:
                        # Only accept unlabeled inline hex tokens from the immediate segment that look like hex hashes
                        # (not pure decimal numbers like Seed/width/timestamps).
                        for hmatch in _HEX_HASH_PREFIX_RE.finditer(cleaned_seg):
                            tok = hmatch.group(1)
                            if not tok.isdigit():
                                hash_prefix = tok
                                break
                _add_match(node_id, node_type, m, label=label, hash_prefix=hash_prefix)

    def _walk(node_id, node_type, value, *, key_label=None, depth=0):
        if depth > 6 or len(hints) >= 128:
            return
        if isinstance(value, str):
            _scan_text(node_id, node_type, value, key_label=key_label)
        elif isinstance(value, list):
            for item in value[:128]:
                _walk(node_id, node_type, item, key_label=key_label, depth=depth + 1)
        elif isinstance(value, dict):
            dict_label = None
            for lk in ("name", "filename", "lora", "model", "model_name", "ckpt_name"):
                if isinstance(value.get(lk), str) and value[lk].strip():
                    dict_label = value[lk].strip()
                    break
            dict_hash = None
            for hk in ("sha256", "hash", "autov2", "auto_v2"):
                if isinstance(value.get(hk), str) and _HEX_HASH_PREFIX_RE.fullmatch(value[hk].strip()):
                    dict_hash = value[hk].strip()
                    break
            for k, v in list(value.items())[:128]:
                k_str = str(k)
                inferred_label = dict_label or (
                    k_str
                    if k_str.lower()
                    not in {
                        "air", "urn", "text", "value", "metadata", "extra",
                        "additional_hashes", "hashes", "string", "note", "prompt",
                        "positive", "negative",
                    }
                    else key_label
                )
                if isinstance(v, str):
                    exact_air = _CIVITAI_AIR_RE.fullmatch(v.strip())
                    if exact_air:
                        _add_match(node_id, node_type, exact_air, label=inferred_label, hash_prefix=dict_hash)
                        continue
                _walk(node_id, node_type, v, key_label=inferred_label, depth=depth + 1)

    if isinstance(graph, dict):
        for node_id, node in graph.items():
            if isinstance(node, dict):
                _walk(str(node_id), node.get("class_type"), node.get("inputs") or {})
    if isinstance(visual, dict) and isinstance(visual.get("nodes"), list):
        for node in visual.get("nodes") or ():
            if isinstance(node, dict) and "id" in node:
                _walk(str(node["id"]), node.get("type"), node.get("widgets_values"))
                _walk(str(node["id"]), node.get("type"), node.get("properties"))
    return hints


def _attach_civitai_air_hints(dependencies, air_hints):
    """Attach unambiguous Civitai AIR URLs as source_hint on dependencies lacking one."""
    if not air_hints:
        return
    single_slot_types = {"checkpoints", "vae", "diffusion_models"}

    def _hint_label_conflicts(hint, ref_name, ref_stem):
        lbl = (hint.get("label") or "").strip().lower()
        if not lbl:
            return False
        lbl_name = PurePosixPath(lbl.replace("\\", "/")).name
        lbl_stem = _strip_weight_ext(lbl_name).lower()
        if lbl_name == ref_name or (ref_stem and lbl_stem == ref_stem):
            return False
        return True

    for dep in dependencies:
        if dep.get("status") == "manual_review" or dep.get("source_hint"):
            continue
        ref_name = PurePosixPath(str(dep.get("reference") or "").replace("\\", "/")).name.lower()
        ref_stem = _strip_weight_ext(ref_name).lower()
        dep_type = dep.get("model_type")

        # Tier 1: paired label matches dependency filename or stem with compatible model_type.
        label_matches = []
        for h in air_hints:
            if not _type_compatible(dep_type, h["model_type"]) and h["model_type"] != "unknown":
                continue
            lbl = (h.get("label") or "").strip().lower()
            if not lbl:
                continue
            lbl_name = PurePosixPath(lbl.replace("\\", "/")).name
            lbl_stem = _strip_weight_ext(lbl_name).lower()
            if lbl_name == ref_name or (ref_stem and lbl_stem == ref_stem):
                label_matches.append(h)
        urls = {h["url"] for h in label_matches}
        if len(urls) == 1:
            chosen = label_matches[0]
            dep["source_hint"] = chosen["url"]
            dep["air_urn"] = chosen["urn"]
            dep["source_hint_via"] = "civitai_air"
            if chosen.get("hash_prefix") and not dep.get("expected_sha256") and not dep.get("hash_prefix"):
                dep["hash_prefix"] = chosen["hash_prefix"]
            continue

        # Tier 2: AIR present on the exact same node with matching model_type, only when the node has
        # a single dependency of that compatible type and the AIR label does not contradict this dependency.
        same_node_deps = [
            d for d in dependencies
            if d.get("status") != "manual_review"
            and str(d.get("node_id")) == str(dep.get("node_id"))
            and _type_compatible(d.get("model_type"), dep_type)
        ]
        if len(same_node_deps) == 1:
            same_node = [
                h for h in air_hints
                if h["node_id"] == str(dep.get("node_id"))
                and _type_compatible(dep_type, h["model_type"])
                and not _hint_label_conflicts(h, ref_name, ref_stem)
            ]
            if len({h["url"] for h in same_node}) == 1:
                chosen = same_node[0]
                dep["source_hint"] = chosen["url"]
                dep["air_urn"] = chosen["urn"]
                dep["source_hint_via"] = "civitai_air"
                if chosen.get("hash_prefix") and not dep.get("expected_sha256") and not dep.get("hash_prefix"):
                    dep["hash_prefix"] = chosen["hash_prefix"]
                continue

        # Tier 3: single-slot model type (checkpoint/vae/diffusion_models) with exactly 1 active dep
        # (and current dep itself is required) and 1 unique non-conflicting AIR URL.
        if dep_type in single_slot_types and dep.get("required", True):
            same_type_deps = [
                d for d in dependencies
                if d.get("status") != "manual_review" and d.get("required", True) and d.get("model_type") == dep_type
            ]
            same_type_hints = [
                h for h in air_hints
                if h["model_type"] == dep_type and not _hint_label_conflicts(h, ref_name, ref_stem)
            ]
            if len(same_type_deps) == 1 and len({h["url"] for h in same_type_hints}) == 1:
                chosen = same_type_hints[0]
                dep["source_hint"] = chosen["url"]
                dep["air_urn"] = chosen["urn"]
                dep["source_hint_via"] = "civitai_air"
                if chosen.get("hash_prefix") and not dep.get("expected_sha256") and not dep.get("hash_prefix"):
                    dep["hash_prefix"] = chosen["hash_prefix"]


def inspect_workflow(payload, models, *, node_types=None):
    """Stateless dependency inspection for the Model Library without creating any workflow draft."""
    normalized, fmt, node_count, warnings = _normalize_inspect_payload(payload)
    scanned = scan(normalized, node_types=node_types, include_hints=True)
    matched = match(scanned, models)
    air_hints = _extract_civitai_air_hints(normalized)
    by_id = {m["id"]: m for m in models if isinstance(m, dict) and m.get("id")}
    for dep in matched:
        dep.setdefault("detected_via", "rule")
        if not dep.get("source_hint"):
            derived = source_url_of(dep)
            if derived:
                dep["source_hint"] = derived
        if dep["status"] == "matched":
            dep["match_kind"] = "identity"
            dep["effective_status"] = "ready"
        elif dep["status"] == "needs_confirmation":
            unique_ready, match_kind = _unique_ready_filename_candidate(dep, by_id)
            if unique_ready is not None:
                dep["match_kind"] = match_kind or "exact_filename"
                dep["effective_status"] = "ready_by_filename"
                dep["resolved_candidate"] = {
                    "id": unique_ready.get("id"),
                    "filename": unique_ready.get("filename"),
                    "relative_path": unique_ready.get("relative_path") or unique_ready.get("filename"),
                    "model_type": unique_ready.get("model_type"),
                    "size": unique_ready.get("size") or unique_ready.get("expected_size"),
                    "state": unique_ready.get("state"),
                }
                if unique_ready.get("state") == "remote_only":
                    dep["remote_only"] = True
            elif match_kind:
                dep["match_kind"] = match_kind
                dep["effective_status"] = "needs_confirmation"
                if match_kind == "path_mismatch":
                    basename_cand = _unique_ready_basename_candidate(dep, by_id)
                    if basename_cand is not None:
                        suggested_ref = basename_cand.get("relative_path") or basename_cand.get("filename")
                        if suggested_ref:
                            dep["suggested_reference"] = suggested_ref
                        dep["resolved_candidate"] = {
                            "id": basename_cand.get("id"),
                            "filename": basename_cand.get("filename"),
                            "relative_path": suggested_ref,
                            "model_type": basename_cand.get("model_type"),
                            "size": basename_cand.get("size") or basename_cand.get("expected_size"),
                            "state": basename_cand.get("state"),
                        }
            else:
                dep["effective_status"] = "needs_confirmation"
        else:
            dep["effective_status"] = dep["status"]
    _attach_civitai_air_hints(matched, air_hints)
    try:
        from .workflow_lint import lint_workflow_compatibility
        compat_warnings = lint_workflow_compatibility(normalized)
    except Exception:
        compat_warnings = []
    in_progress_states = {"pending", "resolving", "downloading", "verifying", "uploading"}
    ready_count = sum(1 for d in matched if d["status"] == "matched")
    ready_by_filename_count = sum(
        1 for d in matched if d["status"] == "needs_confirmation" and d.get("match_kind") == "exact_filename"
    )
    in_progress_count = sum(1 for d in matched if d["status"] in in_progress_states)
    needs_confirm_count = sum(1 for d in matched if d.get("effective_status") == "needs_confirmation")
    unresolved_count = sum(1 for d in matched if d["status"] == "unresolved")
    manual_review_count = sum(1 for d in matched if d["status"] == "manual_review")
    action_required_count = needs_confirm_count + unresolved_count + manual_review_count
    with_source_count = sum(1 for d in matched if bool(d.get("source_hint")))
    optional_count = sum(1 for d in matched if not d.get("required", True) or d.get("disabled"))
    complete_strict = all(not d.get("required", True) or d.get("disabled") or d["status"] == "matched" for d in matched)
    complete_by_filename = all(
        not d.get("required", True)
        or d.get("disabled")
        or d["status"] == "matched"
        or (d["status"] == "needs_confirmation" and d.get("match_kind") == "exact_filename")
        for d in matched
    )
    result = {
        "models_ready": complete_by_filename,
        "models_ready_strict": complete_strict,
        "models_ready_by_filename": complete_by_filename,
        "summary": {
            "total": len(matched),
            "ready": ready_count,
            "ready_by_identity": ready_count,
            "ready_by_filename": ready_by_filename_count,
            "ready_effective": ready_count + ready_by_filename_count,
            "remote_only": sum(1 for d in matched if d.get("remote_only")),
            "in_progress": in_progress_count,
            "needs_confirmation": needs_confirm_count,
            "unresolved": unresolved_count,
            "manual_review": manual_review_count,
            "action_required": action_required_count,
            "with_source_hint": with_source_count,
            "optional": optional_count,
        },
        "format": fmt,
        "node_count": node_count,
        "warnings": warnings,
        "compatibility_warnings": compat_warnings,
        "dependencies": matched,
    }
    if air_hints:
        result["civitai_air_hints"] = air_hints
    return result


def bind(dep, model, *, confirm_unknown=False, strengths=None, disabled=False):
    if model.get("model_type") != dep["model_type"]:
        raise ModelError("模型类型不兼容")
    expected = str(dep.get("architecture") or "unknown").lower()
    actual = str(model.get("architecture") or "unknown").lower()
    if expected != "unknown" and actual != "unknown" and expected != actual:
        raise ModelError("模型架构不兼容，禁止替换")
    if (expected == "unknown" or actual == "unknown") and not confirm_unknown:
        raise ModelError("架构未知，请明确确认兼容性")
    if strengths is not None:
        allowed = set(dep.get("strengths") or {})
        if not set(strengths).issubset(allowed) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not -3 <= v <= 3 for v in strengths.values()):
            raise ModelError("节点不支持该 LoRA 权重字段或权重不在 -3 到 3 范围")
    if disabled and not dep.get("strengths"):
        raise ModelError("当前节点不支持通过强度关闭 LoRA")
    merged_strengths = {**(dep.get("strengths") or {}), **(strengths or {})}
    required = dep.get("required", True)
    if dep["model_type"] == "loras" and merged_strengths:
        required = not dep.get("bypassed", False) and not disabled and any(v != 0 for v in merged_strengths.values())
    return {**dep, "model_id": model["id"], "confirmed": True, "required": required,
            "replacement": not identity_matches(dep, model), "disabled": disabled,
            "strengths": {**(dep.get("strengths") or {}), **(strengths or {})}}


def set_input(inputs, path, value):
    parts = path.split(".")
    for part in parts[:-1]:
        if not isinstance(inputs.get(part), dict):
            raise ModelError("节点输入结构已变化，请重新扫描依赖")
        inputs = inputs[part]
    inputs[parts[-1]] = value


def target_for(dep, model=None):
    reference = relative_path(dep["reference"])
    if (dep.get("embedding") or dep.get("match_stem")) and not reference.lower().endswith(_STEM_WEIGHT_EXTS) and model:
        reference += PurePosixPath(model["filename"]).suffix
    dmap = directories()
    mtype = dep.get("model_type")
    if mtype not in dmap and isinstance(model, dict) and model.get("model_type") in dmap:
        mtype = model["model_type"]
    return f"{dmap[mtype]}/{reference}"


def runtime_copy(snapshot, dependencies, models, approved=None):
    """Use Drive copies only for approved identities. Replacements require a fresh review.

    A saved binding changes neither the reviewed artifact nor its trust stamp.
    """
    result = copy.deepcopy(snapshot)
    by_id = {m["id"]: m for m in models}
    weights = result["manifest"].get("weight_files") or (result["manifest"].get("dependencies") or {}).get("weight_files") or []
    required_targets = {target_for(d, by_id.get(d.get("model_id"))) for d in dependencies
                        if d.get("required", True) and not d.get("disabled") and d.get("model_type") in directories()}
    optional_targets = {target_for(d, by_id.get(d.get("model_id"))) for d in dependencies
                        if (not d.get("required", True) or d.get("disabled")) and d.get("model_type") in directories()}
    weights = [w for w in weights if w.get("target") not in optional_targets - required_targets]
    for dep in dependencies:
        model = by_id.get(dep.get("model_id"))
        if dep.get("enabled_field") and dep.get("confirmed"):
            set_input(result["bound_graph"][dep["node_id"]]["inputs"], dep["enabled_field"], not dep.get("disabled", False))
        if dep.get("disabled"):
            for field in dep.get("strengths") or {}:
                set_input(result["bound_graph"][dep["node_id"]]["inputs"], field, 0)
            continue
        if not model or not dep.get("required", True):
            continue
        if model.get("state") != "ready":
            raise ModelError(f"模型 {dep['reference']} 尚未在 Drive 完成准备")
        if not identity_matches(dep, model) and model.get("sha256") not in (approved or {}).get((dep["node_id"], dep["field"]), set()):
            raise ModelError("模型替换改变已审核身份，请先将绑定导出为新草稿并完成审核和运行验证")
        target = target_for(dep, model)
        replaced = False
        for index, weight in enumerate(weights):
            if weight.get("target") == target:
                replaced = True
                weights[index] = {"source": "drive", "drive_file_id": model["drive_file_id"], "sha256": model["sha256"],
                                  "size": model["size"], "target": target}
        if not replaced:
            raise ModelError("模型槽位未在已审核权重清单中声明，请生成绑定草稿并审核")
        if dep.get("strengths"):
            for field, value in dep["strengths"].items():
                set_input(result["bound_graph"][dep["node_id"]]["inputs"], field, value)
    result["manifest"]["weight_files"] = weights
    return result
