"""Authoritative workflow slot analysis and compact LLM context builder."""

from __future__ import annotations

import json
import re
from typing import Any

from .gpu import creation_workflow_prefs
from .gpu import loras as lora_registry
from .gpu.fixed_prompts import get_fixed_prompts
from .gpu.json_prompt import is_json_param, prompt_keys_of
from .gpu.repository import Repository

MAX_RAW_JSON_BYTES = 16 * 1024

_ANIMA_RE = re.compile(r"\b(?:anima|illustrious|noobai|noob|pony|sdxl|sd15|nai|anime\s+tag)\b", re.IGNORECASE)
_NATURAL_RE = re.compile(
    r"\b(?:krea\d*|moss|flux\d*|qwen\d*|minimax|wan\d*|hunyuan|sd3\d*|z\s+image|i2v|t2v|ref2v|video)\b",
    re.IGNORECASE,
)
_WORD_SEP_RE = re.compile(r"[_./\\-]+")
_NO_NEG_ARCH_RE = re.compile(
    r"(?:flux|schnell|krea[-_ ]?2|z[-_ ]?image|qwen[-_ ]?image|turbo|lightning|distill|lcm)",
    re.IGNORECASE,
)
_VIDEO_RE = re.compile(r"(?:minimax|h3|wan|hunyuan|i2v|t2v|ref2v|video|flf2v|first_frame|last_frame)", re.IGNORECASE)

_CHECKPOINT_CLASSES = frozenset({"CheckpointLoaderSimple", "CheckpointLoader"})
_DIFFUSION_PREFIXES = ("UNETLoader", "DiffusionModelLoader")
_CLIP_CLASSES = frozenset({"CLIPLoader", "DualCLIPLoader", "TripleCLIPLoader", "QuadrupleCLIPLoader"})


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip())
        except ValueError:
            return None
    return None


def _resolve_workflow_graph(workflow: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(workflow, dict):
        return {}
    if isinstance(workflow.get("api_graph"), dict) and workflow["api_graph"]:
        return workflow["api_graph"]
    manifest = workflow.get("manifest") if isinstance(workflow.get("manifest"), dict) else {}
    if isinstance(manifest.get("template"), dict) and manifest["template"]:
        return manifest["template"]
    if isinstance(workflow.get("template"), dict) and workflow["template"]:
        return workflow["template"]
    return {}


def _extract_models_from_workflow(workflow: dict[str, Any] | None) -> dict[str, list[str]]:
    checkpoints: list[str] = []
    encoders: list[str] = []
    loras: list[str] = []
    if not isinstance(workflow, dict):
        return {"checkpoints": checkpoints, "encoders": encoders, "loras": loras}

    manifest = workflow.get("manifest") if isinstance(workflow.get("manifest"), dict) else {}
    template = _resolve_workflow_graph(workflow)

    def _add_unique(bucket: list[str], item: str) -> None:
        clean = item.strip()
        if clean and clean not in bucket:
            bucket.append(clean)

    # 1. Inspect manifest.models and manifest.dependencies.weight_files declarations
    raw_models = manifest.get("models")
    if isinstance(raw_models, list):
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("filename") or entry.get("name") or entry.get("id") or "").strip()
            kind = str(entry.get("kind") or entry.get("type") or entry.get("target_dir") or "").lower()
            if not name:
                continue
            if "lora" in kind:
                _add_unique(loras, name)
            elif any(k in kind for k in ("clip", "text_encoder", "t5", "umt5", "qwen")):
                _add_unique(encoders, f"{name} ({kind})" if kind else name)
            elif any(k in kind for k in ("checkpoint", "unet", "diffusion", "model")):
                _add_unique(checkpoints, name)

    deps = manifest.get("dependencies") if isinstance(manifest.get("dependencies"), dict) else {}
    weight_files = deps.get("weight_files")
    if isinstance(weight_files, list):
        for entry in weight_files:
            if not isinstance(entry, dict):
                continue
            target = str(entry.get("target") or "").strip().replace("\\", "/")
            name = str(entry.get("filename") or target.rsplit("/", 1)[-1] or entry.get("name") or "").strip()
            kind = target.lower()
            if not name:
                continue
            if "loras/" in kind or kind.startswith("loras/"):
                _add_unique(loras, name)
            elif any(k in kind for k in ("text_encoders/", "clip/", "clip_vision/", "t5", "umt5")):
                _add_unique(encoders, name)
            elif any(k in kind for k in ("diffusion_models/", "checkpoints/", "unet/")):
                _add_unique(checkpoints, name)

    # 2. Scan ComfyUI API graph nodes
    for node in template.values():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
        if cls in _CHECKPOINT_CLASSES:
            ckpt = inputs.get("ckpt_name")
            if isinstance(ckpt, str):
                _add_unique(checkpoints, ckpt)
        elif cls.startswith(_DIFFUSION_PREFIXES):
            unet = inputs.get("unet_name") or inputs.get("model_name")
            if isinstance(unet, str):
                _add_unique(checkpoints, unet)
        elif cls in _CLIP_CLASSES or "CLIPLoader" in cls:
            clip_type = inputs.get("type")
            for k in ("clip_name", "clip_name1", "clip_name2", "clip_name3"):
                val = inputs.get(k)
                if isinstance(val, str) and val.strip():
                    label = f"{val.strip()} [type={clip_type}]" if isinstance(clip_type, str) and clip_type else val.strip()
                    _add_unique(encoders, label)
        elif cls.startswith("LoraLoader"):
            lname = inputs.get("lora_name")
            strength = _as_float(inputs.get("strength_model"))
            if isinstance(lname, str) and lname.strip():
                label = f"{lname.strip()} (w={strength:g})" if strength is not None else lname.strip()
                _add_unique(loras, label)

    return {"checkpoints": checkpoints, "encoders": encoders, "loras": loras}


def _normalize_dialect_haystack(text: str) -> str:
    return _WORD_SEP_RE.sub(" ", text)


def detect_workflow_dialect(
    workflow_key: str | None = None,
    model_id: str | None = None,
    title: str | None = None,
    extra_model_names: list[str] | None = None,
) -> str:
    parts = [workflow_key or "", model_id or "", title or "", *(extra_model_names or [])]
    haystack = _normalize_dialect_haystack(" ".join(str(p) for p in parts if p))
    if _ANIMA_RE.search(haystack):
        return "anima"
    if _NATURAL_RE.search(haystack):
        return "natural"
    return "anima"


def dialect_guide_text(dialect: str) -> str:
    if dialect == "natural":
        return (
            "Natural language English prompt style: write vivid, coherent sentences describing subject, "
            "action, composition, camera lens, lighting, color palette, and materials. Avoid Danbooru "
            "underscore_tags, @artist prefixes, and quality-tag spam."
        )
    return (
        "Anima / Danbooru tag style: concise comma-separated English Booru tags ordered by priority "
        "(quality/aesthetic -> subject/character -> outfit/appearance -> pose/expression -> background/lighting -> style/@artist). "
        "Escape literal parentheses as \\( \\) and use (tag:1.2) sparingly for emphasis."
    )


def _base_model_archetype_guidance(haystack: str) -> str:
    low = _normalize_dialect_haystack(haystack.lower())
    if _VIDEO_RE.search(low):
        return (
            "Video generation architecture (MiniMax H3 / Wan / HunyuanVideo): focus on temporal progression, "
            "subject movement trajectory, camera movement (dolly, pan, orbit, handheld), pacing, and physical "
            "continuity between frames."
        )
    if _ANIMA_RE.search(low):
        return (
            "Anime / Booru architecture (Anima / Illustrious / NoobAI / Pony / SDXL / SD1.5): use structured "
            "comma-separated Booru tags, clear subject & clothing descriptors, optional @artist tags, and "
            "parentheses emphasis (tag:1.15) without verbose prose."
        )
    if _NATURAL_RE.search(low):
        return (
            "Modern natural-language architecture (Krea2 / MOSS / Flux / Qwen-Image / Z-Image / SD3): "
            "prefer fluent descriptive sentences with concrete lighting, lens focal length, surface textures, "
            "and spatial layout; avoid underscore tags."
        )
    return (
        "Follow the detected prompt dialect cleanly and keep descriptions concrete, visual, and unambiguous."
    )


def compute_effective_slots(
    manifest: dict[str, Any] | None,
    params_snapshot: dict[str, Any] | None = None,
    *,
    workflow_key: str = "",
    title: str = "",
    model_names: list[str] | None = None,
) -> dict[str, Any]:
    """Single authoritative calculation of prompt, negative, JSON, and reference slots."""
    params = (manifest or {}).get("parameters")
    definitions = params if isinstance(params, dict) else {}
    snap = params_snapshot if isinstance(params_snapshot, dict) else {}

    positive_key, negative_key = prompt_keys_of(definitions)
    json_param_key: str | None = None
    json_schema: dict[str, Any] | None = None

    if positive_key and is_json_param(definitions.get(positive_key)):
        json_param_key = positive_key
        spec = definitions.get(positive_key) or {}
        if isinstance(spec.get("json_schema"), dict):
            json_schema = spec["json_schema"]
        elif isinstance(spec.get("default"), dict):
            json_schema = {
                "type": "object",
                "properties": {
                    str(k): {"type": type(v).__name__} for k, v in spec["default"].items()
                },
            }

    # Determine whether negative prompt is actually effective
    negative_effective = False
    negative_disabled_reason = ""
    if not negative_key:
        negative_effective = False
        negative_disabled_reason = "no_slot"
    else:
        cfg_val = _as_float(snap.get("cfg"))
        if cfg_val is None and isinstance(definitions.get("cfg"), dict):
            cfg_val = _as_float(definitions["cfg"].get("default"))
        haystack = " ".join([workflow_key, title, *(model_names or [])])
        is_no_neg_arch = bool(_NO_NEG_ARCH_RE.search(haystack))
        if cfg_val is not None and ((is_no_neg_arch and cfg_val <= 1.2) or cfg_val <= 1.0):
            negative_effective = False
            negative_disabled_reason = "low_cfg"
        else:
            negative_effective = True
            negative_disabled_reason = ""

    # Reference image slots
    reference_slots: list[dict[str, Any]] = []
    for key, spec in definitions.items():
        if not isinstance(spec, dict):
            continue
        ptype = str(spec.get("type") or "").lower()
        widget = str(spec.get("widget") or "").lower()
        if ptype in {"image", "asset"} or widget == "image" or spec.get("asset_kind") == "image":
            val = snap.get(key)
            has_img = bool(val and str(val).strip())
            reference_slots.append(
                {
                    "key": key,
                    "label": str(spec.get("label") or key),
                    "has_image": has_img,
                }
            )

    return {
        "positive_key": positive_key,
        "negative_key": negative_key,
        "negative_effective": negative_effective,
        "negative_disabled_reason": negative_disabled_reason,
        "json_param_key": json_param_key,
        "json_schema": json_schema,
        "reference_slots": reference_slots,
    }


def _infer_modality(workflow_key: str, title: str, reference_slots: list[dict[str, Any]]) -> str:
    low = f"{workflow_key} {title}".lower()
    is_video = bool(_VIDEO_RE.search(low))
    slot_keys = {s["key"].lower() for s in reference_slots}
    if is_video:
        if any("last" in k for k in slot_keys) and any("first" in k for k in slot_keys):
            return "首尾帧视频 (FLF2V)"
        if len(reference_slots) > 1 or "ref2v" in low:
            return "多参考图视频 (Ref2V)"
        if reference_slots or "i2v" in low:
            return "图生视频 (I2V)"
        return "文生视频 (T2V)"
    if reference_slots:
        return "图生图 / 参考生图 (I2I)"
    return "文生图 (T2I)"


def _collect_active_lora_info(
    params_snapshot: dict[str, Any],
    graph_loras: list[str],
) -> tuple[list[str], list[str]]:
    """Return (active_lora_summaries, trigger_notes)."""
    summaries = list(graph_loras)
    triggers: list[str] = []
    curated_map = {item["id"]: item for item in lora_registry.CURATED}

    raw_loras = params_snapshot.get("loras")
    if isinstance(raw_loras, list):
        for entry in raw_loras:
            if isinstance(entry, str) and entry.strip():
                cid = entry.strip()
                if cid in curated_map:
                    c = curated_map[cid]
                    summaries.append(f"{c['label']} (w={c.get('strength', 1.0)})")
                    if c.get("note"):
                        triggers.append(f"{c['id']}: {c['note']}")
                else:
                    summaries.append(cid)
            elif isinstance(entry, dict):
                if entry.get("enabled") is False:
                    continue
                lid = str(entry.get("id") or entry.get("name") or entry.get("filename") or "").strip()
                strength = _as_float(entry.get("strength") or entry.get("weight"))
                if lid in curated_map:
                    c = curated_map[lid]
                    w = strength if strength is not None else c.get("strength", 1.0)
                    summaries.append(f"{c['label']} (w={w:g})")
                    if c.get("note"):
                        triggers.append(f"{c['id']}: {c['note']}")
                elif lid:
                    summaries.append(f"{lid} (w={strength:g})" if strength is not None else lid)
                trig = entry.get("trigger_words") or entry.get("triggers")
                if isinstance(trig, str) and trig.strip():
                    triggers.append(f"{lid}: {trig.strip()}")
                elif isinstance(trig, list):
                    joined = ", ".join(str(t).strip() for t in trig if str(t).strip())
                    if joined:
                        triggers.append(f"{lid}: {joined}")

    # Deduplicate preserving order
    summaries = list(dict.fromkeys(s for s in summaries if s))
    triggers = list(dict.fromkeys(t for t in triggers if t))
    return summaries, triggers


def _compact_raw_json(template: dict[str, Any] | None) -> str:
    if not isinstance(template, dict) or not template:
        return ""

    def _trim(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _trim(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_trim(v) for v in obj[:32]]
        if isinstance(obj, str) and len(obj) > 240:
            return obj[:237] + "..."
        return obj

    trimmed = _trim(template)
    raw = json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))
    encoded = raw.encode("utf-8")
    if len(encoded) <= MAX_RAW_JSON_BYTES:
        return raw
    return encoded[: MAX_RAW_JSON_BYTES - 3].decode("utf-8", errors="ignore") + "..."


def build_workflow_context(
    store,
    owner_id: str,
    *,
    project_id: str | None = None,
    workflow_id: str | None = None,
    params_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build complete workflow profile, effective_slots, and all workflow macros."""
    repo = Repository(store)
    snap = dict(params_snapshot) if isinstance(params_snapshot, dict) else {}
    workflow = repo.get("workflows", workflow_id, owner_id) if workflow_id else None

    if not workflow:
        effective_slots = compute_effective_slots(None, snap)
        return {
            "workflow_id": workflow_id,
            "workflow_key": "",
            "workflow_version": "",
            "workflow_title": "",
            "dialect": "natural",
            "dialect_guide": dialect_guide_text("natural"),
            "effective_slots": effective_slots,
            "workflow_context": "No specific ComfyUI workflow bound; generate clear, high-quality prompts.",
            "workflow_models": "",
            "workflow_slots": "Positive prompt slot only.",
            "workflow_notes": "",
            "workflow_raw_json": "",
            "lora_triggers": "",
            "fixed_prompts": "",
            "json_schema": "",
        }

    manifest = workflow.get("manifest") if isinstance(workflow.get("manifest"), dict) else {}
    wf_key = str(workflow.get("workflow_key") or "")
    wf_ver = str(workflow.get("workflow_version") or "")
    wf_title = str(manifest.get("title") or workflow.get("title") or wf_key)
    model_id = str(manifest.get("model_id") or workflow.get("model_id") or "")

    models_info = _extract_models_from_workflow(workflow)
    all_model_names = models_info["checkpoints"] + models_info["encoders"]
    dialect = detect_workflow_dialect(wf_key, model_id, wf_title, all_model_names)
    d_guide = dialect_guide_text(dialect)

    effective_slots = compute_effective_slots(
        manifest,
        snap,
        workflow_key=wf_key,
        title=wf_title,
        model_names=all_model_names,
    )

    # Read per-workflow custom llm_prompt_notes
    wf_notes = ""
    try:
        prefs = creation_workflow_prefs.load_prefs(repo, owner_id)
        pref_item = (prefs.get("items") or {}).get(wf_key)
        if isinstance(pref_item, dict):
            if pref_item.get("display_title"):
                wf_title = str(pref_item["display_title"])
            if pref_item.get("llm_prompt_notes"):
                wf_notes = str(pref_item["llm_prompt_notes"]).strip()
    except Exception:
        pass

    # Read active fixed prompts
    fixed_lines: list[str] = []
    if project_id and workflow_id:
        try:
            fp = get_fixed_prompts(store, owner_id, project_id, workflow_id)
            pos_slot = fp.get("positive") or {}
            neg_slot = fp.get("negative") or {}
            if pos_slot.get("enabled") and str(pos_slot.get("text") or "").strip():
                fixed_lines.append(f"Positive ({pos_slot.get('position', 'prefix')}): {str(pos_slot['text']).strip()[:400]}")
            if effective_slots["negative_effective"] and neg_slot.get("enabled") and str(neg_slot.get("text") or "").strip():
                fixed_lines.append(f"Negative ({neg_slot.get('position', 'prefix')}): {str(neg_slot['text']).strip()[:400]}")
        except Exception:
            pass
    fixed_prompts_text = "\n".join(fixed_lines)

    # LoRAs & triggers
    lora_summaries, trigger_notes = _collect_active_lora_info(snap, models_info["loras"])
    lora_triggers_text = "; ".join(trigger_notes)

    # Dimensions & CFG
    defs = manifest.get("parameters") if isinstance(manifest.get("parameters"), dict) else {}
    width = snap.get("width") if snap.get("width") is not None else (defs.get("width") or {}).get("default")
    height = snap.get("height") if snap.get("height") is not None else (defs.get("height") or {}).get("default")
    cfg = snap.get("cfg") if snap.get("cfg") is not None else (defs.get("cfg") or {}).get("default")
    aspect_str = f"{width}x{height}" if width and height else ""
    modality = _infer_modality(wf_key, wf_title, effective_slots["reference_slots"])

    # Build workflow_models summary
    model_lines: list[str] = []
    if models_info["checkpoints"]:
        model_lines.append("Base model: " + ", ".join(models_info["checkpoints"][:4]))
    if models_info["encoders"]:
        model_lines.append("Text encoder/CLIP: " + ", ".join(models_info["encoders"][:4]))
    if lora_summaries:
        model_lines.append("Active LoRAs: " + ", ".join(lora_summaries[:6]))
    workflow_models_text = "\n".join(model_lines)

    # Build workflow_slots summary
    slot_parts: list[str] = []
    if effective_slots["json_param_key"]:
        slot_parts.append(f"Structured JSON prompt slot ({effective_slots['json_param_key']})")
    else:
        slot_parts.append(f"Positive prompt slot ({effective_slots['positive_key'] or 'prompt'})")
        if effective_slots["negative_effective"]:
            slot_parts.append(f"Negative prompt slot ({effective_slots['negative_key']}) is ACTIVE")
        else:
            reason = "low CFG (negative disabled)" if effective_slots["negative_disabled_reason"] == "low_cfg" else "no negative slot"
            slot_parts.append(f"Negative prompt is DISABLED ({reason}; do NOT rely on negative prompting)")
    if aspect_str:
        slot_parts.append(f"Resolution: {aspect_str}")
    if cfg is not None:
        slot_parts.append(f"CFG: {cfg}")
    if effective_slots["reference_slots"]:
        ref_desc = ", ".join(
            f"{s['label']}({'loaded' if s['has_image'] else 'empty'})" for s in effective_slots["reference_slots"]
        )
        slot_parts.append(f"Reference slots: {ref_desc}")
    workflow_slots_text = "; ".join(slot_parts)

    json_schema_text = ""
    if effective_slots["json_schema"] is not None:
        json_schema_text = json.dumps(effective_slots["json_schema"], ensure_ascii=False, indent=2)

    # Compact {{workflow_context}} (~150-350 tokens)
    ctx_lines = [
        f"Workflow: {wf_title} ({wf_key}) | Modality: {modality} | Dialect: {dialect}",
        f"Slots: {workflow_slots_text}",
    ]
    if workflow_models_text:
        ctx_lines.append(workflow_models_text)
    if lora_triggers_text:
        ctx_lines.append(f"LoRA triggers/notes: {lora_triggers_text}")
    if fixed_prompts_text:
        ctx_lines.append(f"Active fixed prompts (already auto-applied, avoid repeating):\n{fixed_prompts_text}")
    archetype = _base_model_archetype_guidance(" ".join([wf_key, model_id, wf_title, *all_model_names]))
    ctx_lines.append(f"Model guidance: {archetype}")
    if json_schema_text:
        ctx_lines.append(f"Required JSON schema:\n{json_schema_text}")
    if wf_notes:
        ctx_lines.append(f"Workflow custom notes: {wf_notes}")

    template = _resolve_workflow_graph(workflow)
    raw_json_text = _compact_raw_json(template if template else None)

    return {
        "workflow_id": workflow["id"],
        "workflow_key": wf_key,
        "workflow_version": wf_ver,
        "workflow_title": wf_title,
        "dialect": dialect,
        "dialect_guide": d_guide,
        "effective_slots": effective_slots,
        "workflow_context": "\n".join(ctx_lines),
        "workflow_models": workflow_models_text,
        "workflow_slots": workflow_slots_text,
        "workflow_notes": wf_notes,
        "workflow_raw_json": raw_json_text,
        "lora_triggers": lora_triggers_text,
        "fixed_prompts": fixed_prompts_text,
        "json_schema": json_schema_text,
    }
