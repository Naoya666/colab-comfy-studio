"""Authoritative workflow slot analysis and compact LLM context builder."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .gpu.json_prompt import is_json_param, prompt_keys_of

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
    if manifest is None:
        positive_key = positive_key or "prompt"
        negative_key = negative_key or "negative_prompt"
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


def _snap16(val: Any, fallback: int) -> int:
    if isinstance(val, bool):
        return fallback
    try:
        num = float(val)
        if not math.isfinite(num) or not (num > 0):
            return fallback
        return max(256, int(round(num / 16.0)) * 16)
    except (TypeError, ValueError, OverflowError):
        return fallback


def _parse_finite_bbox4(raw_bbox: Any) -> list[int] | None:
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        return None
    nums: list[int] = []
    for v in raw_bbox:
        if isinstance(v, bool):
            return None
        try:
            f = float(v)
            if not math.isfinite(f):
                return None
            nums.append(int(round(f)))
        except (TypeError, ValueError, OverflowError):
            return None
    return nums


def _describe_box_region(bbox: list[int], width: int, height: int) -> str:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0 / max(1, width)
    cy = (y1 + y2) / 2.0 / max(1, height)
    bw_pct = max(1, round(((x2 - x1) / max(1, width)) * 100))
    bh_pct = max(1, round(((y2 - y1) / max(1, height)) * 100))
    horiz = "left" if cx < 0.36 else ("right" if cx > 0.64 else "center")
    vert = "top" if cy < 0.36 else ("bottom" if cy > 0.64 else "middle")
    pos = "center" if (horiz == "center" and vert == "middle") else f"{vert}-{horiz}"
    return f"{pos}, {bw_pct}%W×{bh_pct}%H"


def build_moss_layout_context(
    params_snapshot: dict[str, Any] | None = None,
    current_prompt: str = "",
) -> str:
    """Build structured canvas & numbered box context for MOSS Layout LLM presets."""
    snap = params_snapshot if isinstance(params_snapshot, dict) else {}
    raw_draft = snap.get("moss_layout_draft")

    width = _snap16(snap.get("width"), 832)
    height = _snap16(snap.get("height"), 1248)
    canvas = "single"
    lock_coords = False
    summary_caption = ""
    summary_meta: list[str] = []
    items_xyxy: list[dict[str, Any]] = []

    if isinstance(raw_draft, dict):
        width = _snap16(raw_draft.get("width"), width)
        height = _snap16(raw_draft.get("height"), height)
        raw_canvas = str(raw_draft.get("canvas") or (raw_draft.get("summary") or {}).get("canvas") or "single")
        if raw_canvas in {"single", "multi_panel", "collage"}:
            canvas = raw_canvas
        lock_coords = bool(raw_draft.get("lock_coordinates", False))
        raw_summary = raw_draft.get("summary") if isinstance(raw_draft.get("summary"), dict) else {}
        summary_caption = str(raw_summary.get("caption") or "").strip()
        if isinstance(raw_summary.get("meta"), list):
            summary_meta = [str(m).strip() for m in raw_summary["meta"] if str(m).strip()]
        raw_items = raw_draft.get("items")
        if isinstance(raw_items, list):
            for idx, item in enumerate(raw_items[:24], start=1):
                if not isinstance(item, dict):
                    continue
                parsed_bbox = _parse_finite_bbox4(item.get("bbox"))
                if parsed_bbox is None:
                    continue
                x1, y1, x2, y2 = parsed_bbox
                items_xyxy.append(
                    {
                        "index": idx,
                        "label": str(item.get("label") or "object"),
                        "bbox": [x1, y1, x2, y2],
                        "caption": str(item.get("caption") or "").strip(),
                        "text": str(item.get("text") or ""),
                    }
                )
    elif current_prompt and current_prompt.strip().startswith("{"):
        try:
            parsed = json.loads(current_prompt.strip())
        except Exception:
            parsed = None
        if (
            isinstance(parsed, dict)
            and isinstance(parsed.get("summary"), dict)
            and isinstance(parsed.get("items"), list)
            and parsed.get("bbox_coord_space") in {"abs", "abs_centralized"}
        ):
            coord_space = parsed.get("bbox_coord_space")
            bbox_fmt = parsed.get("bbox_format")
            width = _snap16(parsed.get("width"), width)
            height = _snap16(parsed.get("height"), height)
            raw_canvas = str(parsed["summary"].get("canvas") or "single")
            if raw_canvas in {"single", "multi_panel", "collage"}:
                canvas = raw_canvas
            summary_caption = str(parsed["summary"].get("caption") or "").strip()
            if isinstance(parsed["summary"].get("meta"), list):
                summary_meta = [str(m).strip() for m in parsed["summary"]["meta"] if str(m).strip()]
            half_w = width // 2
            half_h = height // 2
            for idx, item in enumerate(parsed["items"][:24], start=1):
                if not isinstance(item, dict):
                    continue
                nums = _parse_finite_bbox4(item.get("bbox"))
                if nums is None:
                    continue
                if coord_space == "abs_centralized" and bbox_fmt == "yxyx":
                    cy1, cx1, cy2, cx2 = nums
                    box = [cx1 + half_w, cy1 + half_h, cx2 + half_w, cy2 + half_h]
                elif coord_space == "abs" and bbox_fmt == "xyxy":
                    box = nums
                else:
                    continue
                items_xyxy.append(
                    {
                        "index": idx,
                        "label": str(item.get("label") or "object"),
                        "bbox": box,
                        "caption": str(item.get("caption") or "").strip(),
                        "text": str(item.get("text") or ""),
                    }
                )

    lines = [
        f"Canvas size: {width} × {height} px (coordinate space: abs, format: xyxy, valid bounds: 0<=x1<x2<={width}, 0<=y1<y2<={height})",
        f"Canvas mode: {canvas}",
    ]
    if summary_meta:
        lines.append(f"Current style meta: {', '.join(summary_meta)}")
    if summary_caption:
        lines.append(f"Current global summary.caption: {summary_caption[:320]}")

    if items_xyxy:
        if lock_coords:
            lines.append(
                f"Coordinate mode: LOCKED ({len(items_xyxy)} user-placed boxes). "
                f"You MUST output EXACTLY {len(items_xyxy)} items in order (#1..#{len(items_xyxy)}) "
                "and preserve each item's exact bbox [x1, y1, x2, y2] verbatim."
            )
        else:
            lines.append(
                f"Existing canvas boxes ({len(items_xyxy)} boxes; keep numbered mapping #1..#{len(items_xyxy)} "
                "unless the user explicitly asks to add, remove, or rearrange boxes):"
            )
        for it in items_xyxy:
            region = _describe_box_region(it["bbox"], width, height)
            desc = f"  #{it['index']} [{it['label']}] bbox={it['bbox']} ({region})"
            if it["label"] == "text" and it["text"]:
                desc += f" | current text={json.dumps(it['text'], ensure_ascii=False)}"
            if it["caption"]:
                desc += f" | current caption={it['caption'][:140]}"
            lines.append(desc)
    else:
        lines.append(
            "Existing canvas boxes: none yet. Design 3 to 6 well-composed boxes matching the user's request "
            f"within 0..{width} × 0..{height}."
        )

    return "\n".join(lines)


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

    raw_loras = params_snapshot.get("loras")
    if isinstance(raw_loras, list):
        for entry in raw_loras:
            if isinstance(entry, str) and entry.strip():
                summaries.append(entry.strip())
            elif isinstance(entry, dict):
                if entry.get("enabled") is False:
                    continue
                lid = str(entry.get("id") or entry.get("name") or entry.get("filename") or "").strip()
                strength = _as_float(entry.get("strength") or entry.get("weight"))
                if lid:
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


def _format_fixed_prompts_summary(fixed: Any) -> str:
    if not isinstance(fixed, dict):
        return ""
    lines: list[str] = []
    for role, label in (("positive", "Positive fixed"), ("negative", "Negative fixed")):
        slot = fixed.get(role)
        if not isinstance(slot, dict) or not slot.get("enabled"):
            continue
        prefix = str(slot.get("prefix") or "").strip()
        suffix = str(slot.get("suffix") or "").strip()
        legacy = str(slot.get("text") or "").strip()
        if not prefix and not suffix and legacy:
            if str(slot.get("position") or "prefix") == "suffix":
                suffix = legacy
            else:
                prefix = legacy
        parts = []
        if prefix:
            parts.append(f"prefix={prefix}")
        if suffix:
            parts.append(f"suffix={suffix}")
        if parts:
            lines.append(f"{label}: {'; '.join(parts)}")
    return "\n".join(lines)


def build_workflow_context(
    store,
    owner_id: str,
    *,
    project_id: str | None = None,
    workflow_id: str | None = None,
    params_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build workflow profile, effective_slots, and workflow macros for the LLM prompt assistant."""
    from types import SimpleNamespace

    from .gpu import native_form, native_workflow_prefs

    snap = dict(params_snapshot) if isinstance(params_snapshot, dict) else {}
    wkey_raw = str(workflow_id or "").strip()

    pref_item: dict[str, Any] = {}
    api_graph: dict[str, Any] | None = None
    workflow_key = ""
    workflow_title = ""
    workflow_desc = ""
    workflow_notes = ""
    fixed_prompts_text = ""

    if wkey_raw and ":" in wkey_raw:
        src_part, path_part = wkey_raw.split(":", 1)
        if src_part in {"comfy", "warmup"} and path_part.strip():
            try:
                norm_src, norm_path = native_workflow_prefs.validate_workflow_ref(src_part, path_part)
                workflow_key = native_workflow_prefs.workflow_key(norm_src, norm_path)
                repo_like = SimpleNamespace(store=store)
                drive_acct = native_workflow_prefs._resolve_read_only_drive_account_id(repo_like, owner_id)
                prefs_doc = native_workflow_prefs.load_prefs(repo_like, owner_id, drive_acct)
                pref_item = dict((prefs_doc.get("items") or {}).get(workflow_key) or {})
                workflow_title = str(
                    pref_item.get("display_name") or native_workflow_prefs.default_workflow_title(norm_path)
                ).strip()
                workflow_desc = str(pref_item.get("description") or "").strip()
                workflow_notes = str(pref_item.get("llm_prompt_notes") or "").strip()
                fixed_prompts_text = _format_fixed_prompts_summary(pref_item.get("fixed_prompts"))

                if norm_src == "warmup":
                    cached = native_workflow_prefs.get_cached_api_doc(
                        repo_like, owner_id, norm_path, drive_account_id=drive_acct
                    )
                    if isinstance(cached, dict) and isinstance(cached.get("api_graph"), dict):
                        api_graph = cached["api_graph"]
                else:
                    bound_api = pref_item.get("bound_api_path")
                    if isinstance(bound_api, str) and bound_api.strip():
                        cached_bound = native_workflow_prefs.get_cached_api_doc(
                            repo_like, owner_id, bound_api.strip(), drive_account_id=drive_acct
                        )
                        if isinstance(cached_bound, dict) and isinstance(cached_bound.get("api_graph"), dict):
                            api_graph = cached_bound["api_graph"]
                    if api_graph is None:
                        captured = native_workflow_prefs.get_captured_canvas_api(
                            repo_like, owner_id, norm_path, drive_account_id=drive_acct
                        )
                        if isinstance(captured, dict) and isinstance(captured.get("api_graph"), dict):
                            api_graph = captured["api_graph"]
            except Exception:
                pass

    if not workflow_key and not api_graph:
        effective_slots = compute_effective_slots(None, snap)
        has_neg_snap = "negative_prompt" in snap or "negative" in snap
        if has_neg_snap and not effective_slots.get("negative_effective"):
            effective_slots = {
                **effective_slots,
                "negative_key": "negative_prompt" if "negative_prompt" in snap else "negative",
                "negative_effective": True,
                "negative_disabled_reason": None,
            }
        slot_desc = (
            "Positive + Negative prompt slots."
            if effective_slots.get("negative_effective")
            else "Positive prompt slot only."
        )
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
            "workflow_slots": slot_desc,
            "workflow_notes": "",
            "workflow_raw_json": "",
            "lora_triggers": "",
            "fixed_prompts": "",
            "json_schema": "",
        }

    models_info = _extract_models_from_workflow({"api_graph": api_graph} if api_graph else None)
    extra_model_names = [
        *models_info["checkpoints"],
        *models_info["encoders"],
        *models_info["loras"],
    ]
    dialect = detect_workflow_dialect(
        workflow_key=workflow_key,
        title=workflow_title,
        extra_model_names=extra_model_names,
    )

    fields: list[dict[str, Any]] = []
    if isinstance(api_graph, dict) and api_graph:
        try:
            inspected = native_form.inspect_api_graph_form(
                api_graph,
                custom_fields=pref_item.get("form_fields") if isinstance(pref_item.get("form_fields"), list) else None,
            )
            fields = list(inspected.get("fields") or [])
        except Exception:
            fields = []

    positive_key: str | None = None
    negative_key: str | None = None
    reference_slots: list[dict[str, Any]] = []
    cfg_val: float | None = _as_float(snap.get("cfg"))

    for field in fields:
        fkey = str(field.get("key") or "")
        fkind = str(field.get("kind") or "")
        if fkey == "positive_prompt" and positive_key is None:
            positive_key = fkey
        elif fkey == "negative_prompt" and negative_key is None:
            negative_key = fkey
        elif fkey == "cfg" and cfg_val is None:
            cfg_val = _as_float(field.get("default"))
        elif fkind == "image":
            val = snap.get(fkey)
            reference_slots.append({
                "key": fkey,
                "label": str(field.get("label") or fkey),
                "has_image": bool(val and str(val).strip()),
            })

    if positive_key is None:
        positive_key = "positive_prompt" if "positive_prompt" in snap else "prompt"
    if negative_key is None and ("negative_prompt" in snap or "negative" in snap):
        negative_key = "negative_prompt" if "negative_prompt" in snap else "negative"

    negative_effective = False
    negative_disabled_reason: str | None = None
    if negative_key:
        if cfg_val is not None and cfg_val <= 1.0:
            negative_effective = False
            negative_disabled_reason = f"CFG={cfg_val:g} <= 1.0，负向提示词不生效"
        else:
            negative_effective = True

    effective_slots = {
        "positive_key": positive_key,
        "negative_key": negative_key,
        "negative_effective": negative_effective,
        "negative_disabled_reason": negative_disabled_reason,
        "json_param_key": None,
        "json_schema": None,
        "reference_slots": reference_slots,
    }

    active_loras, lora_triggers_list = _collect_active_lora_info(snap, models_info["loras"])
    model_lines: list[str] = []
    if models_info["checkpoints"]:
        model_lines.append("Checkpoints / UNet: " + ", ".join(models_info["checkpoints"]))
    if models_info["encoders"]:
        model_lines.append("Text Encoders / CLIP: " + ", ".join(models_info["encoders"]))
    if active_loras:
        model_lines.append("LoRAs: " + ", ".join(active_loras))
    workflow_models_text = "\n".join(model_lines)

    modality = _infer_modality(workflow_key, workflow_title, reference_slots)
    slot_parts = [f"Positive slot: {positive_key}"]
    if negative_effective and negative_key:
        slot_parts.append(f"Negative slot: {negative_key} (active)")
    elif negative_disabled_reason:
        slot_parts.append(f"Negative slot disabled ({negative_disabled_reason})")
    else:
        slot_parts.append("Negative slot: none")
    if reference_slots:
        ref_desc = ", ".join(f"{s['label']}({'loaded' if s['has_image'] else 'empty'})" for s in reference_slots)
        slot_parts.append(f"Reference images: {ref_desc}")
    workflow_slots_text = "; ".join(slot_parts) + "."

    haystack = " ".join(p for p in (workflow_key, workflow_title, *extra_model_names) if p)
    context_lines = [
        f"Workflow: {workflow_title or workflow_key} ({modality})",
        f"Style guidance: {_base_model_archetype_guidance(haystack)}",
    ]
    if workflow_desc:
        context_lines.append(f"Description: {workflow_desc}")
    if workflow_models_text:
        context_lines.append(workflow_models_text)
    context_lines.append(f"Slots: {workflow_slots_text}")
    if workflow_notes:
        context_lines.append(f"Workflow prompt notes: {workflow_notes}")
    if fixed_prompts_text:
        context_lines.append(f"Fixed prompts already injected by Studio:\n{fixed_prompts_text}")

    return {
        "workflow_id": workflow_id,
        "workflow_key": workflow_key,
        "workflow_version": "",
        "workflow_title": workflow_title,
        "dialect": dialect,
        "dialect_guide": dialect_guide_text(dialect),
        "effective_slots": effective_slots,
        "workflow_context": "\n".join(context_lines),
        "workflow_models": workflow_models_text,
        "workflow_slots": workflow_slots_text,
        "workflow_notes": workflow_notes,
        "workflow_raw_json": _compact_raw_json(api_graph),
        "lora_triggers": "\n".join(lora_triggers_list),
        "fixed_prompts": fixed_prompts_text,
        "json_schema": "",
    }
