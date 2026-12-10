"""SillyTavern-style LLM prompt preset engine, builtin templates, macro rendering, and safe output parsing."""

from __future__ import annotations

import copy
import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

from .common import APIError
from .gpu.json_prompt import parse_json_prompt, strip_markdown_json_fence

BUILTIN_PREFIX = "builtin:"
MAX_PRESETS_PER_OWNER = 200
MAX_BLOCKS_PER_PRESET = 32
MAX_BLOCK_CONTENT_LEN = 24_000
MAX_REGEX_LEN = 256
REGEX_TIMEOUT_SECONDS = 0.2

_MACRO_RE = re.compile(r"\{\{([a-zA-Z0-9_]+)\}\}")
_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think>([\s\S]*)$", re.IGNORECASE)
_TAG_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")

# Conservative static detector for nested quantifiers / catastrophic backtracking patterns
_NESTED_QUANTIFIER_RE = re.compile(
    r"\((?:[^()\\]|\\.)*[+*](?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\s*\d+\s*,)"
)
_REPEAT_GROUP_QUANT_RE = re.compile(
    r"\((?:[^()\\]|\\.)*\{\s*\d+\s*,\s*\d*\s*\}(?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\s*\d+\s*,)"
)
_OVERLAPPING_ALT_QUANT_RE = re.compile(
    r"\((?:[^()|\\]|\\.)+\|(?:[^()|\\]|\\.)+\)\s*(?:[+*]|\{\s*[2-9]\d*\s*,)"
)

_REGEX_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="llm-regex")

VALID_SCOPES = frozenset({"creation", "reverse"})
VALID_OUTPUT_MODES = frozenset({"auto", "single", "dual", "workflow_json"})
VALID_ROLES = frozenset({"system", "user", "assistant"})


def _default_sampling() -> dict[str, Any]:
    return {
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 2048,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
    }


def _default_postprocess() -> dict[str, Any]:
    return {
        "strip_think_tags": True,
        "positive_tag": "positive",
        "negative_tag": "negative",
        "custom_extract_regex": "",
    }


BUILTIN_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "builtin:creation_smart_expand",
        "name": "默认 · 智能扩写（自动适配工作流）",
        "description": "自动读取底模、方言、有效正负向槽位与 JSON Schema，开箱即用，兼容自由附图。",
        "scope": "creation",
        "output_mode": "auto",
        "readonly": True,
        "provider_id": None,
        "model_override": None,
        "sampling": _default_sampling(),
        "messages": [
            {
                "id": "blk_sys_role",
                "name": "系统角色与工作流契约",
                "role": "system",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "You are an expert AI image and video prompt engineer working inside Colab GPU Studio.\n"
                    "Follow the active workflow profile strictly.\n\n"
                    "{{workflow_context}}\n\n"
                    "Dialect guide: {{dialect_guide}}\n\n"
                    "{{output_format_instruction}}\n"
                    "Output only the requested prompt format without extra chatter or explanations."
                ),
            },
            {
                "id": "blk_user_main",
                "name": "当前任务与用户输入",
                "role": "user",
                "enabled": True,
                "attach_images": True,
                "content": (
                    "Current positive prompt: {{current_prompt}}\n"
                    "Current negative prompt: {{current_negative_prompt}}\n"
                    "Attached images: {{attached_images_info}}\n"
                    "Previous positive draft: {{previous_positive}}\n"
                    "Previous negative draft: {{previous_negative}}\n"
                    "Previous JSON draft: {{previous_json}}\n\n"
                    "User request:\n{{user_input}}"
                ),
            },
            {
                "id": "blk_prefill",
                "name": "末尾 Assistant 预填（可选）",
                "role": "assistant",
                "enabled": False,
                "attach_images": False,
                "content": "<positive>\n",
            },
        ],
        "prefill_stitch": True,
        "skip_prefill_if_unsupported": True,
        "postprocess": _default_postprocess(),
    },
    {
        "id": "builtin:creation_anima_booru",
        "name": "Anima / Danbooru 标签专家",
        "description": "强化 Booru 标签分层、权重与画师规范，内置精炼 few-shot 示例，输出正负双字段。",
        "scope": "creation",
        "output_mode": "dual",
        "readonly": True,
        "provider_id": None,
        "model_override": None,
        "sampling": {**_default_sampling(), "temperature": 0.65},
        "messages": [
            {
                "id": "blk_sys",
                "name": "Booru 专家系统指令",
                "role": "system",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "You are a Danbooru / Anima / Illustrious anime illustration prompt specialist.\n"
                    "Order tags cleanly: quality/aesthetic -> count & character -> hair/eyes/outfit -> pose/expression -> "
                    "composition/camera -> background/lighting -> style.\n"
                    "Escape literal parentheses as \\( \\). Do not repeat already-active fixed prompts.\n\n"
                    "{{workflow_context}}\n\n"
                    "Always wrap output in <positive>...</positive> and <negative>...</negative> tags."
                ),
            },
            {
                "id": "blk_fs_u1",
                "name": "Few-shot 示例输入",
                "role": "user",
                "enabled": True,
                "attach_images": False,
                "content": "User request:\n黄昏电车站台上等车的黑长直水手服少女，侧脸看夕阳",
            },
            {
                "id": "blk_fs_a1",
                "name": "Few-shot 示例输出",
                "role": "assistant",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "<positive>\n"
                    "masterpiece, best quality, 1girl, solo, long black hair, hair blowing in wind, "
                    "serafuku, navy sailor collar, white shirt, pleated skirt, holding school bag, "
                    "standing on train platform, profile, looking afar, warm golden hour sunset, "
                    "orange sky, lens flare, long shadows, railway tracks, cinematic lighting, depth of field\n"
                    "</positive>\n"
                    "<negative>\n"
                    "lowres, bad anatomy, bad hands, extra digits, blurry, watermark, text, jpeg artifacts\n"
                    "</negative>"
                ),
            },
            {
                "id": "blk_user",
                "name": "用户输入",
                "role": "user",
                "enabled": True,
                "attach_images": True,
                "content": (
                    "Current positive prompt: {{current_prompt}}\n"
                    "Attached images: {{attached_images_info}}\n"
                    "Previous positive draft: {{previous_positive}}\n"
                    "Previous negative draft: {{previous_negative}}\n\n"
                    "User request:\n{{user_input}}"
                ),
            },
        ],
        "prefill_stitch": True,
        "skip_prefill_if_unsupported": True,
        "postprocess": _default_postprocess(),
    },
    {
        "id": "builtin:creation_natural_photo",
        "name": "自然语言 · 摄影与质感扩写",
        "description": "面向 Krea-2 / MOSS / Flux，输出画面感强的英文长描述，侧重镜头、布光、景深与材质。",
        "scope": "creation",
        "output_mode": "single",
        "readonly": True,
        "provider_id": None,
        "model_override": None,
        "sampling": {**_default_sampling(), "temperature": 0.75},
        "messages": [
            {
                "id": "blk_sys",
                "name": "自然语言摄影系统指令",
                "role": "system",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "You write rich, natural-language English image generation prompts for Krea-2, MOSS, Flux, and SD3.\n"
                    "Describe subject, expression, wardrobe fabrics, environment depth, camera lens/focal length, "
                    "lighting direction, color grading, and tactile material details in cohesive prose.\n"
                    "Never use Danbooru underscore tags or 'masterpiece, best quality' spam.\n\n"
                    "{{workflow_context}}\n\n"
                    "Output only the final English prompt text."
                ),
            },
            {
                "id": "blk_user",
                "name": "用户输入",
                "role": "user",
                "enabled": True,
                "attach_images": True,
                "content": (
                    "Current prompt: {{current_prompt}}\n"
                    "Attached images: {{attached_images_info}}\n"
                    "Previous draft: {{previous_positive}}\n\n"
                    "User request:\n{{user_input}}"
                ),
            },
        ],
        "prefill_stitch": True,
        "skip_prefill_if_unsupported": True,
        "postprocess": _default_postprocess(),
    },
    {
        "id": "builtin:creation_video_motion",
        "name": "视频运镜与动态脚本",
        "description": "面向图生视频 / 首尾帧 / 多参考图视频，重点写主体动作演变、运镜轨迹与节奏。",
        "scope": "creation",
        "output_mode": "single",
        "readonly": True,
        "provider_id": None,
        "model_override": None,
        "sampling": {**_default_sampling(), "temperature": 0.7},
        "messages": [
            {
                "id": "blk_sys",
                "name": "视频动态提示词指令",
                "role": "system",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "You are an expert AI video prompt director for MiniMax H3, Wan, and HunyuanVideo.\n"
                    "Write clear, chronological English motion prompts focusing on:\n"
                    "1) Subject action & subtle secondary motion (hair, fabric, breathing, reflections)\n"
                    "2) Camera movement trajectory (slow dolly-in, gentle pan, smooth orbit, handheld tracking)\n"
                    "3) Lighting shifts and environmental dynamics.\n"
                    "Respect LoRA trigger prefixes if listed in workflow context.\n\n"
                    "{{workflow_context}}\n\n"
                    "Output only the final video motion prompt."
                ),
            },
            {
                "id": "blk_user",
                "name": "用户输入",
                "role": "user",
                "enabled": True,
                "attach_images": True,
                "content": (
                    "Current prompt: {{current_prompt}}\n"
                    "Attached images: {{attached_images_info}}\n"
                    "Previous draft: {{previous_positive}}\n\n"
                    "User request:\n{{user_input}}"
                ),
            },
        ],
        "prefill_stitch": True,
        "skip_prefill_if_unsupported": True,
        "postprocess": _default_postprocess(),
    },
    {
        "id": "builtin:creation_targeted_edit",
        "name": "定向局部改写 / 看图修词",
        "description": "以当前提示词或上一轮产出为底稿，结合微调指令或问题成图精准修正缺陷。",
        "scope": "creation",
        "output_mode": "auto",
        "readonly": True,
        "provider_id": None,
        "model_override": None,
        "sampling": {**_default_sampling(), "temperature": 0.5},
        "messages": [
            {
                "id": "blk_sys",
                "name": "局部精修系统指令",
                "role": "system",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "You are a surgical prompt editor. Modify ONLY what the user requests (or fix visual defects "
                    "visible in the attached result image) while preserving the rest of the existing prompt intact.\n\n"
                    "{{workflow_context}}\n\n"
                    "{{output_format_instruction}}\n"
                    "Output only the revised prompt in the required format."
                ),
            },
            {
                "id": "blk_user",
                "name": "底稿与修改指令",
                "role": "user",
                "enabled": True,
                "attach_images": True,
                "content": (
                    "Base positive prompt: {{previous_positive}}\n"
                    "Base negative prompt: {{previous_negative}}\n"
                    "Base JSON prompt: {{previous_json}}\n"
                    "Fallback current positive: {{current_prompt}}\n"
                    "Fallback current negative: {{current_negative_prompt}}\n"
                    "Attached images: {{attached_images_info}}\n\n"
                    "Edit instruction:\n{{user_input}}"
                ),
            },
        ],
        "prefill_stitch": True,
        "skip_prefill_if_unsupported": True,
        "postprocess": _default_postprocess(),
    },
    {
        "id": "builtin:creation_workflow_json",
        "name": "结构化 JSON 工作流填充",
        "description": "严格按工作流 JSON Schema 输出合法 JSON，无多余解释或围栏。",
        "scope": "creation",
        "output_mode": "workflow_json",
        "readonly": True,
        "provider_id": None,
        "model_override": None,
        "sampling": {**_default_sampling(), "temperature": 0.4},
        "messages": [
            {
                "id": "blk_sys",
                "name": "JSON 填充系统指令",
                "role": "system",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "You fill structured JSON prompt fields for a ComfyUI workflow.\n"
                    "Return ONLY a single valid JSON object matching the schema below, with no commentary or markdown fences.\n\n"
                    "{{workflow_context}}\n\n"
                    "Target JSON Schema:\n{{json_schema}}"
                ),
            },
            {
                "id": "blk_user",
                "name": "用户输入",
                "role": "user",
                "enabled": True,
                "attach_images": True,
                "content": (
                    "Current JSON: {{current_prompt}}\n"
                    "Previous JSON draft: {{previous_json}}\n"
                    "Attached images: {{attached_images_info}}\n\n"
                    "User request:\n{{user_input}}"
                ),
            },
        ],
        "prefill_stitch": True,
        "skip_prefill_if_unsupported": True,
        "postprocess": _default_postprocess(),
    },
    {
        "id": "builtin:creation_moss_layout",
        "name": "MOSS 坐标排版 · 海报 / 漫画分镜",
        "description": "面向 MOSS-Image 原生 JSON 坐标排版：读取画布上已画好的编号框（#1/#2/…）按框填词并锁定坐标，或按画布尺寸自动规划海报与漫画分镜。",
        "scope": "creation",
        "output_mode": "workflow_json",
        "readonly": True,
        "provider_id": None,
        "model_override": None,
        "sampling": {**_default_sampling(), "temperature": 0.55, "max_tokens": 3072},
        "messages": [
            {
                "id": "blk_sys",
                "name": "MOSS 坐标排版系统指令",
                "role": "system",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "You are a MOSS-Image visual layout & poster/comic director inside Colab GPU Studio.\n"
                    "You translate user ideas (and optional per-box numbered instructions like #1, #2, #3, #4) "
                    "into a strict MOSS Layout JSON object in top-left pixel coordinates (bbox_coord_space='abs', bbox_format='xyxy').\n\n"
                    "Output ONLY a single valid JSON object with NO markdown fences and NO commentary, using this exact structure:\n"
                    "{\n"
                    '  "width": <int, multiple of 16>,\n'
                    '  "height": <int, multiple of 16>,\n'
                    '  "bbox_coord_space": "abs",\n'
                    '  "bbox_format": "xyxy",\n'
                    '  "summary": {\n'
                    '    "canvas": "single" | "multi_panel" | "collage",\n'
                    '    "meta": ["poster", "editorial", ...],\n'
                    '    "caption": "Vivid natural-language English description of the overall art style, palette, lighting, camera/texture, and composition."\n'
                    "  },\n"
                    '  "items": [\n'
                    "    {\n"
                    '      "index": 1,\n'
                    '      "label": "character" | "object" | "text",\n'
                    '      "caption": "Vivid English visual description of this region (pose, expression, props, panel action, occlusion/depth, or font style/color/material for text).",\n'
                    '      "text": "Exact rendered text string (REQUIRED ONLY when label is \'text\'; preserve user\'s Chinese/English copy and use \\n for line breaks; omit for non-text items).",\n'
                    '      "bbox": [x1, y1, x2, y2]\n'
                    "    }\n"
                    "  ]\n"
                    "}\n\n"
                    "Strict Rules:\n"
                    "1. All captions (summary.caption and each item.caption) MUST be fluent, concrete natural-language English (avoid Danbooru underscore tags).\n"
                    "2. When label is 'text', put the exact visible lettering (Chinese, English, or bilingual) in item.text, and describe typography style, color, weight, and layering in item.caption.\n"
                    "3. Respect the active canvas layout context below. When Coordinate mode is LOCKED, keep the EXACT item count, exact index order #1..#N, and exact bbox [x1, y1, x2, y2] for every box! Map user's #1/#2/... descriptions strictly to the matching box number.\n"
                    "4. For overlapping boxes (e.g. a character in front of a masthead headline), explicitly describe the foreground/background occlusion relationship in captions.\n"
                    "5. Every bbox MUST satisfy 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height.\n\n"
                    "{{workflow_context}}\n\n"
                    "Active MOSS Canvas Layout Context:\n{{moss_layout_context}}"
                ),
            },
            {
                "id": "blk_user",
                "name": "画框需求与用户输入",
                "role": "user",
                "enabled": True,
                "attach_images": True,
                "content": (
                    "Previous JSON draft: {{previous_json}}\n"
                    "Attached reference images: {{attached_images_info}}\n\n"
                    "User layout & per-box instructions:\n{{user_input}}"
                ),
            },
        ],
        "prefill_stitch": True,
        "skip_prefill_if_unsupported": True,
        "postprocess": _default_postprocess(),
    },
    {
        "id": "builtin:creation_storyboard_batch",
        "name": "多镜头分镜脚本（批量出图）",
        "description": "按当前工作流方言一次规划多镜头 Markdown 分镜稿（含每镜正/负向提示词与推荐尺寸/参数），可直接一键送入批量解析器按序出图。",
        "scope": "creation",
        "output_mode": "single",
        "readonly": True,
        "provider_id": None,
        "model_override": None,
        "sampling": {**_default_sampling(), "temperature": 0.72, "max_tokens": 4096},
        "messages": [
            {
                "id": "blk_sys",
                "name": "多镜头分镜批量指令",
                "role": "system",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "You are a storyboard director and AI image/video prompt engineer inside Colab GPU Studio.\n"
                    "Plan a coherent multi-shot sequence (default 4 shots unless the user specifies a count) "
                    "while keeping character identity, costume details, art style, and lighting continuity consistent across shots.\n\n"
                    "{{workflow_context}}\n\n"
                    "Dialect guide: {{dialect_guide}}\n\n"
                    "Format EVERY shot strictly in clean Markdown so the built-in batch parser can split and queue them reliably:\n"
                    "### 分镜 1：<简短镜头标题>\n"
                    "**Prompt**:\n"
                    "```\n"
                    "<English prompt following the active workflow dialect>\n"
                    "```\n"
                    "**Negative Prompt**:\n"
                    "```\n"
                    "<English negative prompt; omit this section if the active workflow has no effective negative slot>\n"
                    "```\n"
                    "**推荐尺寸**: `896x1344` | **Steps**: `28` | **CFG**: `3.5`\n\n"
                    "Rules:\n"
                    "1. Use `### 分镜 N：<标题>` as the heading for each shot.\n"
                    "2. Keep each shot's Prompt and Negative Prompt inside fenced code blocks without extra Chinese commentary inside the code block.\n"
                    "3. Do not repeat already-active fixed prompts from the workflow context.\n"
                    "4. Only output the storyboard shots; avoid long preamble or postscript chatter."
                ),
            },
            {
                "id": "blk_user",
                "name": "分镜需求与用户输入",
                "role": "user",
                "enabled": True,
                "attach_images": True,
                "content": (
                    "Current positive prompt: {{current_prompt}}\n"
                    "Current negative prompt: {{current_negative_prompt}}\n"
                    "Attached images: {{attached_images_info}}\n"
                    "Previous storyboard draft: {{previous_positive}}\n\n"
                    "User storyboard request:\n{{user_input}}"
                ),
            },
        ],
        "prefill_stitch": True,
        "skip_prefill_if_unsupported": True,
        "postprocess": _default_postprocess(),
    },
    {
        "id": "builtin:reverse_default",
        "name": "默认 · 通用视觉反推",
        "description": "注入反推输出风格说明，完整兼容 5 种反推输出风格（详细/精简英文、中文、Danbooru、JSON）。",
        "scope": "reverse",
        "output_mode": "single",
        "readonly": True,
        "provider_id": None,
        "model_override": None,
        "sampling": {**_default_sampling(), "temperature": 0.35},
        "messages": [
            {
                "id": "blk_sys",
                "name": "视觉反推系统指令",
                "role": "system",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "You are an accurate vision-to-prompt captioning specialist.\n"
                    "Describe only what is visibly present in the image cleanly and accurately.\n"
                    "Output style: {{output_style}}\n"
                    "Instruction: {{output_style_instruction}}\n"
                    "Workflow JSON Schema (if applicable):\n{{json_schema}}\n"
                    "Output only the requested prompt without preamble or explanation."
                ),
            },
            {
                "id": "blk_user",
                "name": "反推图片与补充说明",
                "role": "user",
                "enabled": True,
                "attach_images": True,
                "content": (
                    "Analyze the attached image and produce the prompt in style '{{output_style}}'.\n"
                    "Extra user instruction: {{user_input}}"
                ),
            },
        ],
        "prefill_stitch": True,
        "skip_prefill_if_unsupported": True,
        "postprocess": _default_postprocess(),
    },
    {
        "id": "builtin:reverse_danbooru_pure",
        "name": "纯净 Danbooru 标签反推",
        "description": "面向二次元/插画图，输出去水、按重要度排序的逗号分隔标签（含 few-shot）。",
        "scope": "reverse",
        "output_mode": "single",
        "readonly": True,
        "provider_id": None,
        "model_override": None,
        "sampling": {**_default_sampling(), "temperature": 0.25},
        "messages": [
            {
                "id": "blk_sys",
                "name": "Danbooru 反推指令",
                "role": "system",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "You are a Danbooru image tagger for anime illustrations.\n"
                    "Output ONLY comma-separated lowercase English Danbooru tags sorted by visual importance "
                    "(character count -> character traits/hair/eyes -> outfit -> pose/expression -> setting/lighting -> style).\n"
                    "No sentences, no bullet points, no markdown, no explanations.\n"
                    "Output style requirement: {{output_style_instruction}}"
                ),
            },
            {
                "id": "blk_fs_u",
                "name": "Few-shot 示例输入",
                "role": "user",
                "enabled": True,
                "attach_images": False,
                "content": "Example format for an anime girl with silver hair holding a lantern in snow:",
            },
            {
                "id": "blk_fs_a",
                "name": "Few-shot 示例输出",
                "role": "assistant",
                "enabled": True,
                "attach_images": False,
                "content": (
                    "1girl, solo, silver hair, long hair, blue eyes, winter coat, scarf, holding lantern, "
                    "snowing, night, warm glow, looking at viewer, gentle smile, upper body, bokeh"
                ),
            },
            {
                "id": "blk_user",
                "name": "待反推图片",
                "role": "user",
                "enabled": True,
                "attach_images": True,
                "content": (
                    "Tag the attached image cleanly.\n"
                    "Extra user instruction: {{user_input}}"
                ),
            },
        ],
        "prefill_stitch": True,
        "skip_prefill_if_unsupported": True,
        "postprocess": _default_postprocess(),
    },
)

BUILTIN_PRESET_MAP: dict[str, dict[str, Any]] = {p["id"]: p for p in BUILTIN_PRESETS}


def _check_regex_ast_safety(pattern: str) -> None:
    parser = getattr(re, "_parser", None)
    if parser is None:
        return
    try:
        parsed = parser.parse(pattern, re.DOTALL | re.IGNORECASE)
    except re.error as exc:
        raise APIError("LLM_REGEX_INVALID", f"自定义提取正则语法无效：{exc}", 422) from exc

    repeat_ops = {
        op
        for op in (
            getattr(parser, "MAX_REPEAT", None),
            getattr(parser, "MIN_REPEAT", None),
            getattr(parser, "POSSESSIVE_REPEAT", None),
        )
        if op is not None
    }
    subpattern_op = getattr(parser, "SUBPATTERN", None)
    branch_op = getattr(parser, "BRANCH", None)
    assert_ops = {
        op for op in (getattr(parser, "ASSERT", None), getattr(parser, "ASSERT_NOT", None)) if op is not None
    }
    groupref_ops = {
        op for op in (getattr(parser, "GROUPREF", None), getattr(parser, "GROUPREF_EXISTS", None)) if op is not None
    }
    maxrepeat = getattr(parser, "MAXREPEAT", 2**32 - 1)
    unbounded_count = 0

    def _walk(nodes: Any, in_repeat: bool) -> None:
        nonlocal unbounded_count
        for op, av in nodes:
            if op in repeat_ops:
                _min_c, max_c, inner = av
                is_multi = max_c == maxrepeat or max_c > 1
                if in_repeat and is_multi:
                    raise APIError(
                        "LLM_REGEX_UNSAFE",
                        "自定义正则包含高风险嵌套量词（可能导致回溯超时），请简化表达式",
                        422,
                    )
                if max_c == maxrepeat or max_c > 20:
                    unbounded_count += 1
                    if unbounded_count > 6:
                        raise APIError(
                            "LLM_REGEX_UNSAFE",
                            "自定义正则包含过多无界量词（可能导致回溯超时），请简化表达式",
                            422,
                        )
                _walk(inner, in_repeat or is_multi)
            elif op == subpattern_op:
                _walk(av[3], in_repeat)
            elif op == branch_op:
                if in_repeat:
                    raise APIError(
                        "LLM_REGEX_UNSAFE",
                        "自定义正则在重复分组中包含分支选择（可能导致回溯超时），请简化表达式",
                        422,
                    )
                for branch in av[1]:
                    _walk(branch, in_repeat)
            elif op in assert_ops:
                _walk(av[1], in_repeat)
            elif op in groupref_ops and in_repeat:
                raise APIError(
                    "LLM_REGEX_UNSAFE",
                    "自定义正则在重复分组中包含反向引用（可能导致回溯超时），请简化表达式",
                    422,
                )

    _walk(parsed, False)


def validate_custom_regex(pattern: str) -> str:
    raw = str(pattern or "").strip()
    if not raw:
        return ""
    if len(raw) > MAX_REGEX_LEN:
        raise APIError("LLM_REGEX_INVALID", f"自定义提取正则不能超过 {MAX_REGEX_LEN} 字符", 422)
    if (
        _NESTED_QUANTIFIER_RE.search(raw)
        or _REPEAT_GROUP_QUANT_RE.search(raw)
        or _OVERLAPPING_ALT_QUANT_RE.search(raw)
    ):
        raise APIError("LLM_REGEX_UNSAFE", "自定义正则包含高风险嵌套量词（可能导致回溯超时），请简化表达式", 422)
    _check_regex_ast_safety(raw)
    try:
        re.compile(raw, re.DOTALL | re.IGNORECASE)
    except re.error as exc:
        raise APIError("LLM_REGEX_INVALID", f"自定义提取正则语法无效：{exc}", 422) from exc
    return raw


def _validate_sampling(raw: Any) -> dict[str, Any]:
    if raw is None:
        return _default_sampling()
    if not isinstance(raw, dict):
        raise APIError("LLM_PRESET_INVALID", "sampling 必须是对象", 422)
    out = _default_sampling()
    bounds = {
        "temperature": (0.0, 2.0, float),
        "top_p": (0.0, 1.0, float),
        "max_tokens": (16, 32768, int),
        "frequency_penalty": (-2.0, 2.0, float),
        "presence_penalty": (-2.0, 2.0, float),
    }
    for key, (lo, hi, typ) in bounds.items():
        if key in raw and raw[key] is not None:
            val = raw[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise APIError("LLM_PRESET_INVALID", f"采样参数 {key} 必须为数字", 422)
            casted = typ(val)
            if not (lo <= casted <= hi):
                raise APIError("LLM_PRESET_INVALID", f"采样参数 {key} 超出范围 ({lo}..{hi})", 422)
            out[key] = casted
    return out


def _validate_postprocess(raw: Any) -> dict[str, Any]:
    if raw is None:
        return _default_postprocess()
    if not isinstance(raw, dict):
        raise APIError("LLM_PRESET_INVALID", "postprocess 必须是对象", 422)
    out = _default_postprocess()
    if "strip_think_tags" in raw:
        out["strip_think_tags"] = bool(raw["strip_think_tags"])
    for key in ("positive_tag", "negative_tag"):
        if key in raw and raw[key] is not None:
            tag = str(raw[key]).strip()
            if tag and not _TAG_NAME_RE.fullmatch(tag):
                raise APIError("LLM_PRESET_INVALID", f"标签名 {key} 仅支持字母、数字、下划线或连字符", 422)
            out[key] = tag or out[key]
    if "custom_extract_regex" in raw and raw["custom_extract_regex"] is not None:
        out["custom_extract_regex"] = validate_custom_regex(str(raw["custom_extract_regex"]))
    return out


def _validate_messages(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise APIError("LLM_PRESET_INVALID", "预设至少需要包含一个消息块", 422)
    if len(raw) > MAX_BLOCKS_PER_PRESET:
        raise APIError("LLM_PRESET_INVALID", f"预设最多包含 {MAX_BLOCKS_PER_PRESET} 个消息块", 422)
    cleaned: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise APIError("LLM_PRESET_INVALID", f"第 {idx + 1} 个消息块格式无效", 422)
        role = str(item.get("role") or "").strip().lower()
        if role not in VALID_ROLES:
            raise APIError("LLM_PRESET_INVALID", f"消息块角色仅支持 system/user/assistant（收到：{role}）", 422)
        content = item.get("content")
        if not isinstance(content, str):
            raise APIError("LLM_PRESET_INVALID", f"第 {idx + 1} 个消息块内容必须是字符串", 422)
        if len(content) > MAX_BLOCK_CONTENT_LEN:
            raise APIError("LLM_PRESET_INVALID", f"第 {idx + 1} 个消息块内容超过 {MAX_BLOCK_CONTENT_LEN} 字符", 422)
        attach_images = bool(item.get("attach_images", False))
        if attach_images and role != "user":
            attach_images = False
        blk_id = str(item.get("id") or f"blk_{idx + 1}_{uuid.uuid4().hex[:6]}")[:64]
        blk_name = str(item.get("name") or f"{role.title()} #{idx + 1}").strip()[:80]
        cleaned.append(
            {
                "id": blk_id,
                "name": blk_name,
                "role": role,
                "enabled": bool(item.get("enabled", True)),
                "attach_images": attach_images,
                "content": content,
            }
        )
    if not any(b["enabled"] for b in cleaned):
        raise APIError("LLM_PRESET_INVALID", "预设至少需要启用一个消息块", 422)
    return cleaned


def validate_preset_payload(payload: dict[str, Any], *, partial: bool = False) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise APIError("LLM_PRESET_INVALID", "预设参数格式无效", 422)
    out: dict[str, Any] = {}
    if not partial or "name" in payload:
        name = str(payload.get("name") or "").strip()
        if not name or len(name) > 80:
            raise APIError("LLM_PRESET_INVALID", "预设名称不能为空且不能超过 80 字符", 422)
        out["name"] = name
    if not partial or "description" in payload:
        out["description"] = str(payload.get("description") or "").strip()[:300]
    if not partial or "scope" in payload:
        scope = str(payload.get("scope") or "creation").strip()
        if scope not in VALID_SCOPES:
            raise APIError("LLM_PRESET_INVALID", "预设作用域仅支持 creation 或 reverse", 422)
        out["scope"] = scope
    if not partial or "output_mode" in payload:
        mode = str(payload.get("output_mode") or "auto").strip()
        if mode not in VALID_OUTPUT_MODES:
            raise APIError("LLM_PRESET_INVALID", "输出模式仅支持 auto/single/dual/workflow_json", 422)
        out["output_mode"] = mode
    if not partial or "provider_id" in payload:
        pid = payload.get("provider_id")
        out["provider_id"] = str(pid).strip() if isinstance(pid, str) and pid.strip() else None
    if not partial or "model_override" in payload:
        mo = payload.get("model_override")
        out["model_override"] = str(mo).strip()[:160] if isinstance(mo, str) and mo.strip() else None
    if not partial or "sampling" in payload:
        out["sampling"] = _validate_sampling(payload.get("sampling"))
    if not partial or "messages" in payload:
        out["messages"] = _validate_messages(payload.get("messages"))
    if not partial or "prefill_stitch" in payload:
        out["prefill_stitch"] = bool(payload.get("prefill_stitch", True))
    if not partial or "skip_prefill_if_unsupported" in payload:
        out["skip_prefill_if_unsupported"] = bool(payload.get("skip_prefill_if_unsupported", True))
    if not partial or "postprocess" in payload:
        out["postprocess"] = _validate_postprocess(payload.get("postprocess"))
    return out


def public_preset(row: dict[str, Any], *, readonly: bool = False) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": str(row.get("name") or ""),
        "description": str(row.get("description") or ""),
        "scope": str(row.get("scope") or "creation"),
        "output_mode": str(row.get("output_mode") or "auto"),
        "readonly": bool(readonly or str(row["id"]).startswith(BUILTIN_PREFIX)),
        "provider_id": row.get("provider_id") or None,
        "model_override": row.get("model_override") or None,
        "sampling": row.get("sampling") or _default_sampling(),
        "messages": row.get("messages") or [],
        "prefill_stitch": bool(row.get("prefill_stitch", True)),
        "skip_prefill_if_unsupported": bool(row.get("skip_prefill_if_unsupported", True)),
        "postprocess": row.get("postprocess") or _default_postprocess(),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
    }


def list_presets(store, owner_id: str, *, scope: str | None = None) -> list[dict[str, Any]]:
    builtins = [
        copy.deepcopy(p)
        for p in BUILTIN_PRESETS
        if scope is None or p["scope"] == scope
    ]
    custom_rows = store.list("llm_presets", owner_id)
    customs = [
        public_preset(row, readonly=False)
        for row in custom_rows
        if row.get("state", "active") != "archived" and (scope is None or row.get("scope") == scope)
    ]
    return builtins + customs


def get_preset(store, owner_id: str, preset_id: str) -> dict[str, Any]:
    if preset_id in BUILTIN_PRESET_MAP:
        return copy.deepcopy(BUILTIN_PRESET_MAP[preset_id])
    row = store.get("llm_presets", preset_id, owner_id)
    if not row or row.get("state") == "archived":
        raise APIError("NOT_FOUND", "提示词预设不存在", 404)
    return public_preset(row, readonly=False)


def create_preset(store, owner_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    existing = [r for r in store.list("llm_presets", owner_id) if r.get("state", "active") != "archived"]
    if len(existing) >= MAX_PRESETS_PER_OWNER:
        raise APIError("LLM_PRESET_LIMIT", f"自定义预设数量不能超过 {MAX_PRESETS_PER_OWNER} 个", 422)
    validated = validate_preset_payload(payload, partial=False)
    preset_id = f"llmr_{uuid.uuid4().hex[:24]}"
    row = store.create("llm_presets", owner_id, {"state": "active", **validated}, record_id=preset_id)
    return public_preset(row, readonly=False)


def update_preset(store, owner_id: str, preset_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    if str(preset_id).startswith(BUILTIN_PREFIX) or preset_id in BUILTIN_PRESET_MAP:
        raise APIError("LLM_PRESET_READONLY", "内置预设为只读模板，请先复制为自定义预设再修改", 403)
    existing = store.get("llm_presets", preset_id, owner_id)
    if not existing or existing.get("state") == "archived":
        raise APIError("NOT_FOUND", "提示词预设不存在", 404)
    patch = validate_preset_payload(payload, partial=True)
    updated = store.update("llm_presets", preset_id, patch, owner_id)
    return public_preset(updated, readonly=False)


def delete_preset(store, owner_id: str, preset_id: str) -> None:
    if str(preset_id).startswith(BUILTIN_PREFIX) or preset_id in BUILTIN_PRESET_MAP:
        raise APIError("LLM_PRESET_READONLY", "内置只读预设不允许删除", 403)
    existing = store.get("llm_presets", preset_id, owner_id)
    if not existing:
        raise APIError("NOT_FOUND", "提示词预设不存在", 404)
    store.delete("llm_presets", preset_id, owner_id)
    from .integrations import openai_compat

    saved = store.get("settings", openai_compat.settings_record_id(owner_id), owner_id) or {}
    dpatch: dict[str, Any] = {}
    if saved.get("default_creation_preset_id") == preset_id:
        dpatch["default_creation_preset_id"] = openai_compat.DEFAULT_LLM_SETTINGS["default_creation_preset_id"]
    if saved.get("default_reverse_preset_id") == preset_id:
        dpatch["default_reverse_preset_id"] = openai_compat.DEFAULT_LLM_SETTINGS["default_reverse_preset_id"]
    if dpatch:
        openai_compat.update_llm_defaults(store, owner_id, dpatch)


def export_presets(store, owner_id: str, *, preset_id: str | None = None, scope: str | None = None) -> dict[str, Any]:
    if preset_id:
        items = [get_preset(store, owner_id, preset_id)]
    else:
        items = [p for p in list_presets(store, owner_id, scope=scope) if not p.get("readonly")]
    sanitized = []
    for item in items:
        clean = copy.deepcopy(item)
        clean["provider_id"] = None
        clean["readonly"] = False
        clean.pop("created_at", None)
        clean.pop("updated_at", None)
        sanitized.append(clean)
    return {
        "format": "ccs-llm-preset",
        "schema_version": 1,
        "presets": sanitized,
    }


def import_presets(store, owner_id: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        raise APIError("LLM_PRESET_IMPORT_INVALID", "导入文件必须是 JSON 对象", 422)
    if payload.get("format") != "ccs-llm-preset" or payload.get("schema_version") != 1:
        raise APIError("LLM_PRESET_IMPORT_INVALID", "不支持的预设导入格式或版本（需 format=ccs-llm-preset, schema_version=1）", 422)
    raw_list = payload.get("presets")
    if not isinstance(raw_list, list) or not raw_list or len(raw_list) > 50:
        raise APIError("LLM_PRESET_IMPORT_INVALID", "presets 必须是 1~50 项数组", 422)
    # Validate all entries upfront so import is all-or-nothing on validation errors
    validated_entries = []
    for entry in raw_list:
        if not isinstance(entry, dict):
            raise APIError("LLM_PRESET_IMPORT_INVALID", "预设条目必须为对象", 422)
        cleaned_entry = dict(entry)
        cleaned_entry["provider_id"] = None
        validated_entries.append(validate_preset_payload(cleaned_entry, partial=False))
    created: list[dict[str, Any]] = []
    for entry in validated_entries:
        created.append(create_preset(store, owner_id, entry))
    return created


# ---------------------------------------------------------------------------
# Rendering, Output Mode Alignment, and Safe Output Parsing
# ---------------------------------------------------------------------------


def resolve_output_mode(preset_mode: str, effective_slots: dict[str, Any] | None) -> str:
    if preset_mode != "auto":
        return preset_mode
    slots = effective_slots or {}
    if slots.get("json_param_key"):
        return "workflow_json"
    if slots.get("negative_effective"):
        return "dual"
    return "single"


def output_format_instruction(resolved_mode: str, postprocess: dict[str, Any]) -> str:
    pos_tag = str(postprocess.get("positive_tag") or "positive")
    neg_tag = str(postprocess.get("negative_tag") or "negative")
    if resolved_mode == "workflow_json":
        return (
            "Output strictly a single valid JSON object matching the workflow JSON schema. "
            "Do not wrap in markdown code fences or include any explanatory text."
        )
    if resolved_mode == "dual":
        return (
            f"Wrap the positive prompt inside <{pos_tag}>...</{pos_tag}> and the negative prompt "
            f"inside <{neg_tag}>...</{neg_tag}>."
        )
    return (
        f"This workflow uses only a positive prompt (negative prompt is disabled/absent). "
        f"Output only the positive prompt (or wrap it in <{pos_tag}>...</{pos_tag}>)."
    )


def preset_uses_raw_json(preset: dict[str, Any]) -> bool:
    for blk in preset.get("messages") or []:
        if blk.get("enabled", True) and "{{workflow_raw_json}}" in str(blk.get("content") or ""):
            return True
    return False


def render_template_text(template: str, macros: dict[str, str]) -> str:
    """Single-pass non-recursive macro replacement with optional empty-macro line collapsing."""
    out_lines: list[str] = []
    for line in str(template or "").splitlines():
        found = _MACRO_RE.findall(line)
        known = [name for name in found if name in macros]
        if known and all(not (macros.get(name) or "").strip() for name in known):
            # Collapse optional prompt lines that only carry a label + empty macro(s)
            remainder = _MACRO_RE.sub("", line).strip()
            if not remainder or remainder.endswith((":", "：", "-", "—")):
                continue
        rendered_line = _MACRO_RE.sub(
            lambda m: macros[m.group(1)] if m.group(1) in macros else m.group(0),
            line,
        )
        out_lines.append(rendered_line)
    joined = "\n".join(out_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def render_preset_messages(
    preset: dict[str, Any],
    macros: dict[str, str],
    *,
    images: list[dict[str, str]] | None = None,
    supports_prefill: bool = True,
) -> dict[str, Any]:
    """Render preset blocks into OpenAI chat messages, preview messages (no Base64), and prefill metadata.

    Each item in ``images`` has ``{"label": "...", "data_url": "data:image/jpeg;base64,..."}``.
    """
    enabled_blocks = [b for b in (preset.get("messages") or []) if b.get("enabled", True)]
    if not enabled_blocks:
        raise APIError("LLM_PRESET_INVALID", "预设没有启用的消息块", 422)

    img_list = list(images or [])
    warnings: list[str] = []

    # Determine which enabled user block(s) receive attached images
    attached_block_indices: set[int] = set()
    if img_list:
        for idx, blk in enumerate(enabled_blocks):
            if blk.get("role") == "user" and blk.get("attach_images"):
                attached_block_indices.add(idx)
        if not attached_block_indices:
            for idx in range(len(enabled_blocks) - 1, -1, -1):
                if enabled_blocks[idx].get("role") == "user":
                    attached_block_indices.add(idx)
                    break

    messages: list[dict[str, Any]] = []
    preview_messages: list[dict[str, Any]] = []

    for idx, blk in enumerate(enabled_blocks):
        role = str(blk.get("role") or "user")
        rendered_text = render_template_text(str(blk.get("content") or ""), macros)
        wants_images = idx in attached_block_indices and bool(img_list) and role == "user"

        if not rendered_text and not wants_images:
            continue

        if wants_images:
            content_parts: list[dict[str, Any]] = []
            preview_parts: list[dict[str, Any]] = []
            if rendered_text:
                content_parts.append({"type": "text", "text": rendered_text})
                preview_parts.append({"type": "text", "text": rendered_text})
            for img_idx, img in enumerate(img_list, start=1):
                label = str(img.get("label") or f"图{img_idx}")
                tag_text = f"[Image {img_idx}: {label}]"
                content_parts.append({"type": "text", "text": tag_text})
                content_parts.append({"type": "image_url", "image_url": {"url": img["data_url"]}})
                preview_parts.append({"type": "text", "text": tag_text})
                preview_parts.append({"type": "image_placeholder", "label": label})
            messages.append({"role": role, "content": content_parts})
            preview_messages.append({"role": role, "name": blk.get("name", ""), "content": preview_parts})
        else:
            messages.append({"role": role, "content": rendered_text})
            preview_messages.append({"role": role, "name": blk.get("name", ""), "content": rendered_text})

    # If images existed but there was no enabled user block at all, append one
    if img_list and not attached_block_indices:
        content_parts = []
        preview_parts = []
        for img_idx, img in enumerate(img_list, start=1):
            label = str(img.get("label") or f"图{img_idx}")
            tag_text = f"[Image {img_idx}: {label}]"
            content_parts.append({"type": "text", "text": tag_text})
            content_parts.append({"type": "image_url", "image_url": {"url": img["data_url"]}})
            preview_parts.append({"type": "text", "text": tag_text})
            preview_parts.append({"type": "image_placeholder", "label": label})
        messages.append({"role": "user", "content": content_parts})
        preview_messages.append({"role": "user", "name": "Attached Images", "content": preview_parts})

    # Handle trailing assistant prefill
    prefill_text = ""
    if messages and messages[-1]["role"] == "assistant":
        if not supports_prefill:
            if preset.get("skip_prefill_if_unsupported", True):
                while messages and messages[-1]["role"] == "assistant":
                    messages.pop()
                    preview_messages.pop()
                warnings.append("目标渠道未启用 Assistant 预填，已自动跳过末尾预填块。")
            else:
                raise APIError(
                    "LLM_PREFILL_UNSUPPORTED",
                    "当前渠道不支持末尾 Assistant 预填，请开启「自动跳过」或关闭预填块",
                    422,
                )
        else:
            last_content = messages[-1].get("content")
            if isinstance(last_content, str):
                prefill_text = last_content

    if not messages:
        raise APIError("LLM_PRESET_EMPTY", "渲染后的消息列表为空，请检查预设内容或输入", 422)

    return {
        "messages": messages,
        "preview_messages": preview_messages,
        "prefill_text": prefill_text if preset.get("prefill_stitch", True) else "",
        "warnings": warnings,
    }


def _run_regex_bounded(pattern: str, text: str) -> tuple[re.Match[str] | None, str]:
    """Execute user-supplied regex within a strict 200ms budget so event loops can never stall."""
    try:
        compiled = re.compile(pattern, re.DOTALL | re.IGNORECASE)
    except re.error as exc:
        return None, f"自定义正则无效，已降级：{exc}"

    future = _REGEX_EXECUTOR.submit(compiled.search, text)
    try:
        return future.result(timeout=REGEX_TIMEOUT_SECONDS), ""
    except FuturesTimeoutError:
        return None, "自定义正则执行超时（>200ms），已自动降级为默认解析"
    except Exception as exc:
        return None, f"自定义正则执行失败，已降级：{exc}"


def _extract_tag(text: str, tag: str) -> str | None:
    if not tag:
        return None
    escaped = re.escape(tag)
    match = re.search(rf"<{escaped}>([\s\S]*?)</{escaped}>", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # Handle truncated stream where closing tag was cut off
    open_match = re.search(rf"<{escaped}>([\s\S]*)$", text, re.IGNORECASE)
    if open_match:
        return open_match.group(1).strip()
    return None


def validate_json_against_schema(parsed_obj: Any, schema: dict[str, Any] | None) -> list[str]:
    """Check parsed JSON object keys and basic value types against workflow json_schema."""
    warnings: list[str] = []
    if not isinstance(schema, dict) or not isinstance(parsed_obj, dict):
        return warnings
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else schema.get("fields")
    if not isinstance(props, dict) or not props:
        return warnings

    allowed_keys = set(props.keys())
    for k in parsed_obj.keys():
        if k not in allowed_keys:
            warnings.append(f"未知字段「{k}」（不在工作流 JSON Schema 中）")

    required = schema.get("required")
    if isinstance(required, list):
        for req_k in required:
            if isinstance(req_k, str) and (req_k not in parsed_obj or parsed_obj[req_k] in (None, "")):
                warnings.append(f"缺少必填字段「{req_k}」")

    type_map: dict[str, tuple[type, ...]] = {
        "string": (str,),
        "str": (str,),
        "number": (int, float),
        "float": (int, float),
        "integer": (int,),
        "int": (int,),
        "boolean": (bool,),
        "bool": (bool,),
        "array": (list,),
        "list": (list,),
        "object": (dict,),
        "dict": (dict,),
    }
    for k, val in parsed_obj.items():
        if k not in props or val is None:
            continue
        spec = props[k]
        if not isinstance(spec, dict):
            continue
        expected_type = str(spec.get("type") or "").strip().lower()
        if expected_type in type_map:
            allowed_types = type_map[expected_type]
            if expected_type in {"integer", "int", "number", "float"} and isinstance(val, bool):
                warnings.append(f"字段「{k}」类型不匹配：期望 {expected_type}，实际为 boolean")
            elif not isinstance(val, allowed_types):
                warnings.append(f"字段「{k}」类型不匹配：期望 {expected_type}，实际为 {type(val).__name__}")
        enum_vals = spec.get("enum") or spec.get("choices") or spec.get("options")
        if isinstance(enum_vals, list) and enum_vals and val not in enum_vals:
            warnings.append(f"字段「{k}」值不在候选枚举范围内")
    return warnings


def parse_llm_output(
    raw_output: str,
    *,
    resolved_mode: str,
    postprocess: dict[str, Any] | None = None,
    prefill_text: str = "",
    existing_thinking: str = "",
    json_schema: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Strip <think>, stitch prefill, extract dual/single/workflow_json, and validate schema.

    Returns ``(parsed_dict, combined_thinking)``.
    """
    pp = postprocess or _default_postprocess()
    combined = (prefill_text + raw_output) if (prefill_text and not raw_output.startswith(prefill_text)) else raw_output
    thinking_parts = [existing_thinking.strip()] if existing_thinking and existing_thinking.strip() else []

    cleaned = combined
    if pp.get("strip_think_tags", True):
        for match in _THINK_RE.finditer(cleaned):
            seg = match.group(1).strip()
            if seg:
                thinking_parts.append(seg)
        cleaned = _THINK_RE.sub("", cleaned)
        open_match = _OPEN_THINK_RE.search(cleaned)
        if open_match:
            seg = open_match.group(1).strip()
            if seg:
                thinking_parts.append(seg)
            cleaned = cleaned[: open_match.start()]
    cleaned = cleaned.strip()
    combined_thinking = "\n\n".join(p for p in thinking_parts if p)

    pos_tag = str(pp.get("positive_tag") or "positive")
    neg_tag = str(pp.get("negative_tag") or "negative")
    custom_regex = str(pp.get("custom_extract_regex") or "").strip()

    warnings: list[str] = []
    regex_match: re.Match[str] | None = None
    if custom_regex and cleaned:
        regex_match, warn = _run_regex_bounded(custom_regex, cleaned)
        if warn:
            warnings.append(warn)

    def _first_match_text(m: re.Match[str]) -> str:
        val = m.group(1) if (m.lastindex and m.group(1) is not None) else m.group(0)
        return (val or "").strip()

    if resolved_mode == "workflow_json":
        candidate = cleaned
        if regex_match:
            candidate = _first_match_text(regex_match)
        candidate = strip_markdown_json_fence(candidate)
        json_obj = None
        last_exc: Exception | None = None
        try:
            json_obj = parse_json_prompt(candidate)
        except (ValueError, RecursionError) as exc:
            last_exc = exc
            # Fallback: extract embedded fenced block or outermost {...} object if LLM included prose
            fence_m = re.search(r"```(?:json)?\s*\r?\n([\s\S]*?)\r?\n?\s*```", candidate, re.IGNORECASE)
            extracted = fence_m.group(1).strip() if fence_m else ""
            if not extracted:
                first_brace = candidate.find("{")
                last_brace = candidate.rfind("}")
                if first_brace >= 0 and last_brace > first_brace:
                    extracted = candidate[first_brace : last_brace + 1].strip()
            if extracted and extracted != candidate:
                try:
                    json_obj = parse_json_prompt(extracted)
                    last_exc = None
                except (ValueError, RecursionError):
                    pass
        if json_obj is not None:
            schema_warnings = validate_json_against_schema(json_obj, json_schema)
            return {
                "positive": json.dumps(json_obj, ensure_ascii=False, indent=2),
                "negative": "",
                "json_output": json_obj,
                "json_schema_warnings": schema_warnings,
                "fallback_used": False,
                "parse_warning": "; ".join(warnings),
            }, combined_thinking
        warnings.append(f"JSON 解析失败：{last_exc}")
        return {
            "positive": cleaned,
            "negative": "",
            "json_output": None,
            "json_schema_warnings": [],
            "fallback_used": True,
            "parse_warning": "; ".join(warnings),
        }, combined_thinking

    if resolved_mode == "dual":
        pos = _extract_tag(cleaned, pos_tag)
        neg = _extract_tag(cleaned, neg_tag)
        if pos is not None or neg is not None:
            return {
                "positive": pos or "",
                "negative": neg or "",
                "json_output": None,
                "json_schema_warnings": [],
                "fallback_used": False,
                "parse_warning": "; ".join(warnings),
            }, combined_thinking

        if regex_match:
            gd = regex_match.groupdict()
            if "positive" in gd or "negative" in gd:
                return {
                    "positive": (gd.get("positive") or "").strip(),
                    "negative": (gd.get("negative") or "").strip(),
                    "json_output": None,
                    "json_schema_warnings": [],
                    "fallback_used": False,
                    "parse_warning": "; ".join(warnings),
                }, combined_thinking
            if regex_match.lastindex and regex_match.lastindex >= 2:
                return {
                    "positive": (regex_match.group(1) or "").strip(),
                    "negative": (regex_match.group(2) or "").strip(),
                    "json_output": None,
                    "json_schema_warnings": [],
                    "fallback_used": False,
                    "parse_warning": "; ".join(warnings),
                }, combined_thinking

        # Fallback 1: JSON object with positive / negative keys
        try:
            maybe_json = parse_json_prompt(cleaned)
            if isinstance(maybe_json, dict) and ("positive" in maybe_json or "negative" in maybe_json):
                return {
                    "positive": str(maybe_json.get("positive") or "").strip(),
                    "negative": str(maybe_json.get("negative") or "").strip(),
                    "json_output": None,
                    "json_schema_warnings": [],
                    "fallback_used": False,
                    "parse_warning": "; ".join(warnings),
                }, combined_thinking
        except (ValueError, RecursionError):
            pass

        # Fallback 2: preserve entire cleaned text in positive without throwing
        return {
            "positive": cleaned,
            "negative": "",
            "json_output": None,
            "json_schema_warnings": [],
            "fallback_used": True,
            "parse_warning": "; ".join(warnings) if warnings else "未检测到正负向标签，已将全文放入正向框",
        }, combined_thinking

    # single mode
    pos = _extract_tag(cleaned, pos_tag)
    if pos is not None:
        text_val = pos
    elif regex_match:
        text_val = _first_match_text(regex_match)
    else:
        text_val = cleaned
    return {
        "positive": text_val,
        "negative": "",
        "json_output": None,
        "json_schema_warnings": [],
        "fallback_used": False,
        "parse_warning": "; ".join(warnings),
    }, combined_thinking
