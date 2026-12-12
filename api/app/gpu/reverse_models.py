"""Pinned image reversal artifacts and the shared compute contract.

This module is also loaded on the isolated Colab VM. Keep it stdlib-only.
"""
from __future__ import annotations

from urllib.parse import quote

VRAM_GB = {"T4": 15, "L4": 22, "A100": 40, "G4": 96, "H100": 80}
WD14_DEFAULTS = {
    "general": 0.35,
    "character": 0.85,
    "general_mcut": False,
    "character_mcut": False,
    "keep_rating": False,
    "replace_underscores": True,
}
WD14_CANDIDATE_FLOOR = 0.15
WD14_MAX_CHARACTER_CANDIDATES = 50
WD14_MAX_GENERAL_CANDIDATES = 200
WD14_MAX_TOTAL_CANDIDATES = 300
NATURAL_LANGUAGE_STYLES = ("english_detailed", "english_concise", "chinese_detailed")
PROMPTS = {
    "english_detailed": "Describe the image in detailed English for image generation. Cover subject, pose, clothing, composition, light, colors, background and texture.",
    "english_concise": "Write a short English caption in two to four complete sentences. Describe only the essential visible details. End each sentence with a period.",
    "danbooru_tags": "Return only comma-separated English Danbooru tags, most important first.",
    "chinese_detailed": "用中文详细描述图片中的主体、动作、服饰、构图、光线、色调、背景和质感。",
    "workflow_json": "Describe the visible image as a JSON value matching the workflow fields below. Return the value itself, without wrapper keys or Markdown. Write image-specific values in every field you use.",
}

LLAMA_TAG = "b12760"
LLAMA_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
LLAMA_ARTIFACTS = [
    ("llama-b12760-bin-ubuntu-cuda-12.8-x64.tar.gz", 220342210,
     "64edfd61caf1cc093afeb9278362cee2f12e5eeae652155fc9c483b0a234f742"),
    ("cudart-llama-b12760-bin-ubuntu-cuda-12.8-x64.tar.gz", 594376849,
     "5eca2d165ed7a0233c7a09085bfd23b21d3cf305c7e80b6bcf0a06e7dab77ca3"),
]


def artifact(repo_id, revision, filename, expected_bytes, sha256):
    return {
        "repo_id": repo_id, "revision": revision, "filename": filename,
        "expected_bytes": expected_bytes, "sha256": sha256,
        "url": f"https://huggingface.co/{repo_id}/resolve/{revision}/{quote(filename)}",
    }


def wd14(label, repo, revision, size, checksum):
    return {
        "label": label, "family": "wd14", "engine": "onnx_wd14", "min_compute": "cpu", "min_vram_gb": 0,
        "hf_repo_id": repo,
        "output_styles": ["danbooru_tags"],
        "artifacts": [
            artifact(repo, revision, "model.onnx", size, checksum),
            artifact(repo, revision, "selected_tags.csv", 308468,
                     "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217"),
        ],
    }


def vlm(label, family, weights, projector):
    return {
        "label": label, "family": family, "engine": "llama_cpp_vlm", "min_compute": "gpu", "min_vram_gb": 15,
        "output_styles": [style for style in PROMPTS if style != "chinese_detailed" or family == "qwen_vl"],
        "required_llama_cpp_tag": LLAMA_TAG, "artifacts": [artifact(*weights), artifact(*projector)],
    }


JOY_REPO = "cinnabrad/llama-joycaption-beta-one-hf-llava-mmproj-gguf"
JOY_REV = "ac4397064c13d6695566ed8e01ffaefe09b0d29e"
QWEN25_REPO = "mradermacher/Qwen2.5-VL-7B-Captioner-Relaxed-GGUF"
QWEN25_REV = "194c88358e2e34d3e81da9d1dd4840e3033d1d8f"
QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct-GGUF"
QWEN3_REV = "f982a07559d4a2f6c8744d840bf6fccab30eea96"
MODELS = {
    "wd14-swinv2-v3": wd14(
        "WD14 SwinV2 v3", "SmilingWolf/wd-swinv2-tagger-v3", "627aef95638667ddcaa3ac8ae625e88ea5b02f51",
        467460978, "e6774bff34d43bd49f75a47db4ef217dce701c9847b546523eb85ff6dbba1db1",
    ),
    "wd14-eva02-large-v3": wd14(
        "WD14 EVA02-Large v3", "SmilingWolf/wd-eva02-large-tagger-v3", "b25b82a03f7282e41aa2f257a52c7583b710bd1c",
        1260435999, "9e768793060c7939b277ccb382783e8670e8a042d29d77aa736be0c8cc898bfc",
    ),
    "joycaption-beta-one-q4": vlm(
        "JoyCaption Beta One（Q4_K_M）", "joycaption",
        (JOY_REPO, JOY_REV, "Llama-Joycaption-Beta-One-Hf-Llava-Q4_K_M.gguf", 4920735936,
         "e8ae55dd07e61d541ab741d6ed63e7810192cea65d7ef8cda69b2a99fb06dc15"),
        (JOY_REPO, JOY_REV, "llama-joycaption-beta-one-llava-mmproj-model-f16.gguf", 877771808,
         "94002cb5c354c7c9e538e64f37d593db9eceeca2e94573bae6cd3b2bd8bb1952"),
    ),
    "qwen25-vl-7b-captioner-relaxed-q4": vlm(
        "Qwen2.5-VL-7B Captioner Relaxed", "qwen_vl",
        (QWEN25_REPO, QWEN25_REV, "Qwen2.5-VL-7B-Captioner-Relaxed.Q4_K_M.gguf", 4683074368,
         "3f70009e0e59945c287db685af0cde41682342f767c218c76f04749bb11d8177"),
        (QWEN25_REPO, QWEN25_REV, "Qwen2.5-VL-7B-Captioner-Relaxed.mmproj-f16.gguf", 1354163360,
         "af7e4199b5025d5ee1ea7285871fc5cdbed2a6718f2ca796bdd83f7e9ded4007"),
    ),
    "qwen3-vl-8b-instruct-q4": vlm(
        "Qwen3-VL-8B Instruct", "qwen_vl",
        (QWEN3_REPO, QWEN3_REV, "Qwen3VL-8B-Instruct-Q4_K_M.gguf", 5027784800,
         "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2"),
        (QWEN3_REPO, QWEN3_REV, "mmproj-Qwen3VL-8B-Instruct-F16.gguf", 1159029824,
         "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38"),
    ),
    "llm-api-vision": {
        "label": "LLM 视觉 API（免 GPU）",
        "family": "llm_api",
        "engine": "openai_compat_vlm",
        "min_compute": "cloud",
        "min_vram_gb": 0,
        "output_styles": list(PROMPTS.keys()),
        "artifacts": [],
    },
}


def check_reverse_compute_eligibility(model, runtime_spec, *, measured=False):
    """Return (eligible, warning/error). Measured VRAM is expressed in GiB."""
    if model.get("min_compute") == "cloud":
        return False, "云端 LLM 视觉 API 无需 GPU 实例"
    spec = runtime_spec.get("key", runtime_spec)
    variant = str(spec.get("variant") or "").removeprefix("VARIANT_")
    accelerator = str(spec.get("accelerator") or "").upper()
    if variant == "CPU" and accelerator in {"", "NONE"} and model["min_compute"] == "cpu":
        return True, None
    if variant != "GPU" or accelerator in {"", "NONE"}:
        return False, "所选模型需要符合显存要求的 GPU"
    if not model["min_vram_gb"]:
        return True, None
    vram = runtime_spec.get("vram_gb", spec.get("vram_gb", VRAM_GB.get(accelerator)))
    if vram is None and not measured:
        return True, "显存由远端启动前核验"
    if isinstance(vram, (float, int)) and vram >= model["min_vram_gb"] - (0.5 if measured else 0):
        return True, None
    return False, "GPU 显存不足"


def reverse_model_keys(model_key, tag_model_key=None):
    keys = [model_key]
    if tag_model_key and tag_model_key != model_key:
        keys.append(tag_model_key)
    return keys


def reverse_job_model_keys(job):
    request = job.get("reverse_request") or {}
    return reverse_model_keys(job["model_id"], request.get("tag_model_key"))


def check_reverse_models_compute_eligibility(models, runtime_spec, *, measured=False):
    warning = None
    for model in models:
        eligible, message = check_reverse_compute_eligibility(model, runtime_spec, measured=measured)
        if not eligible:
            return False, message
        if message and not warning:
            warning = message
    return True, warning


def combine_prompt_parts(first, second):
    a = (first or "").strip()
    b = (second or "").strip()
    if not a:
        return b
    if not b:
        return a
    if a.endswith("\n") or b.startswith("\n"):
        return a.rstrip(" \t") + "\n" + b.lstrip(" \t")
    if a[-1] in ",;:":
        clean_b = b.lstrip(",，、;； \t\r\n")
        return f"{a} {clean_b}" if clean_b else a
    if a[-1] in "，、；：":
        clean_b = b.lstrip(",，、;； \t\r\n")
        return f"{a}{clean_b}" if clean_b else a
    if b[0] in ",，、;；":
        clean_b = b.lstrip(",，、;； \t\r\n")
        return f"{a}, {clean_b}" if clean_b else a
    return f"{a}, {b}"


def mcut_threshold(scores, *, floor=None, min_threshold=0.0):
    """Compute Maximum Cut (MCut) adaptive threshold (Largeron et al., 2012).

    ``floor`` may be provided as a tight lower-bound sentinel when ``scores``
    only contains candidates above a fetch cutoff (e.g. from HF Space).
    Returns a float clamped to ``[min_threshold, 1.0]``, or ``None`` if no
    valid scores exist.
    """
    valid = sorted(
        (max(0.0, min(1.0, float(val))) for val in scores if isinstance(val, (int, float)) and not isinstance(val, bool)),
        reverse=True,
    )
    if not valid:
        return None
    seq = list(valid)
    if floor is not None and isinstance(floor, (int, float)) and not isinstance(floor, bool):
        bound = max(0.0, min(1.0, float(floor)))
        if seq[-1] > bound:
            seq.append(bound)
    if len(seq) < 2:
        return round(max(float(min_threshold), min(1.0, seq[0])), 5)
    best_idx = 0
    best_diff = -1.0
    for idx in range(len(seq) - 1):
        diff = seq[idx] - seq[idx + 1]
        if diff > best_diff:
            best_diff = diff
            best_idx = idx
    thresh = (seq[best_idx] + seq[best_idx + 1]) / 2.0
    return round(max(float(min_threshold), min(1.0, thresh)), 5)


def select_wd14_tags(labels, probabilities, params, *, general_prob_floor=None, character_prob_floor=None):
    """Select WD14 ratings, character tags, and general tags with optional MCut.

    Shared by the isolated Colab ONNX worker (full probability vector) and the
    HF Space client (candidate probability vector with tight floor sentinels).
    """
    general_thresh = float(params.get("general", WD14_DEFAULTS["general"]))
    char_thresh = float(params.get("character", WD14_DEFAULTS["character"]))
    general_mcut = bool(params.get("general_mcut", False))
    char_mcut = bool(params.get("character_mcut", False))
    keep_rating = bool(params.get("keep_rating", WD14_DEFAULTS["keep_rating"]))
    replace_us = bool(params.get("replace_underscores", WD14_DEFAULTS["replace_underscores"]))

    pairs = list(zip(labels, probabilities))
    if general_mcut:
        gen_scores = [float(score) for label, score in pairs if str(label["category"]) == "0"]
        computed_gen = mcut_threshold(gen_scores, floor=general_prob_floor, min_threshold=0.0)
        if computed_gen is not None:
            general_thresh = computed_gen
    if char_mcut:
        char_scores = [float(score) for label, score in pairs if str(label["category"]) == "4"]
        computed_char = mcut_threshold(char_scores, floor=character_prob_floor, min_threshold=WD14_CANDIDATE_FLOOR)
        if computed_char is not None:
            char_thresh = computed_char
        else:
            char_thresh = max(WD14_CANDIDATE_FLOOR, char_thresh)

    char_collect_floor = min(WD14_CANDIDATE_FLOOR, char_thresh)
    gen_collect_floor = min(WD14_CANDIDATE_FLOOR, general_thresh)
    if character_prob_floor is not None:
        char_collect_floor = max(char_collect_floor, float(character_prob_floor))
    if general_prob_floor is not None:
        gen_collect_floor = max(gen_collect_floor, float(general_prob_floor))

    ratings = []
    default_matched = []
    char_matched = []
    char_extra = []
    gen_matched = []
    gen_extra = []

    for label, score in pairs:
        category = str(label["category"])
        name = label["name"]
        display = name.replace("_", " ") if replace_us else name
        raw_score = float(score)
        rounded = round(raw_score, 5)
        if category == "9":
            ratings.append({"raw_tag": name, "tag": display, "score": rounded})
            if keep_rating and raw_score >= general_thresh:
                default_matched.append((raw_score, display))
        elif category == "4":
            entry = {"raw_tag": name, "tag": display, "category": "character", "score": rounded}
            if raw_score >= char_thresh:
                default_matched.append((raw_score, display))
                char_matched.append((raw_score, entry))
            elif raw_score >= char_collect_floor:
                char_extra.append((raw_score, entry))
        elif category == "0":
            entry = {"raw_tag": name, "tag": display, "category": "general", "score": rounded}
            if raw_score >= general_thresh:
                default_matched.append((raw_score, display))
                gen_matched.append((raw_score, entry))
            elif raw_score >= gen_collect_floor:
                gen_extra.append((raw_score, entry))

    ratings.sort(key=lambda item: item["score"], reverse=True)
    default_matched.sort(key=lambda item: item[0], reverse=True)
    char_matched = [entry for _, entry in sorted(char_matched, key=lambda item: item[0], reverse=True)]
    char_extra = [entry for _, entry in sorted(char_extra, key=lambda item: item[0], reverse=True)]
    gen_matched = [entry for _, entry in sorted(gen_matched, key=lambda item: item[0], reverse=True)]
    gen_extra = [entry for _, entry in sorted(gen_extra, key=lambda item: item[0], reverse=True)]

    max_total = WD14_MAX_TOTAL_CANDIDATES
    max_char = WD14_MAX_CHARACTER_CANDIDATES
    max_gen = WD14_MAX_GENERAL_CANDIDATES

    if len(char_matched) + len(gen_matched) <= max_total:
        rem_total = max_total - len(char_matched) - len(gen_matched)
        rem_char = max(0, max_char - len(char_matched))
        rem_gen = max(0, max_gen - len(gen_matched))
        kept_char_extra = char_extra[:min(rem_char, rem_total)]
        rem_total -= len(kept_char_extra)
        kept_gen_extra = gen_extra[:min(rem_gen, rem_total)]
        kept_char = char_matched + kept_char_extra
        kept_gen = gen_matched + kept_gen_extra
    else:
        char_reserve = min(len(char_matched), max_char)
        gen_take = min(len(gen_matched), max_total - char_reserve)
        char_take = min(len(char_matched), max_total - gen_take)
        kept_char = char_matched[:char_take]
        kept_gen = gen_matched[:gen_take]

    char_truncated = len(kept_char) < (len(char_matched) + len(char_extra))
    gen_truncated = len(kept_gen) < (len(gen_matched) + len(gen_extra))
    candidates_truncated = char_truncated or gen_truncated
    character_candidate_floor = (
        kept_char[-1]["score"] if (char_truncated and kept_char)
        else (round(char_thresh, 5) if char_truncated else round(char_collect_floor, 5))
    )
    general_candidate_floor = (
        kept_gen[-1]["score"] if (gen_truncated and kept_gen)
        else (round(general_thresh, 5) if gen_truncated else round(gen_collect_floor, 5))
    )
    candidate_floor = round(max(general_candidate_floor, character_candidate_floor), 5)
    combined_tags = sorted(kept_char + kept_gen, key=lambda item: item["score"], reverse=True)
    default_text = ", ".join(tag for _, tag in default_matched)
    return {
        "tags_text": default_text,
        "ratings": ratings,
        "tags": combined_tags,
        "candidate_floor": candidate_floor,
        "general_candidate_floor": general_candidate_floor,
        "character_candidate_floor": character_candidate_floor,
        "candidates_truncated": candidates_truncated,
        "empty_at_threshold": len(default_matched) == 0,
        "effective_general_threshold": round(general_thresh, 5),
        "effective_character_threshold": round(char_thresh, 5),
        "general_mcut_applied": general_mcut,
        "character_mcut_applied": char_mcut,
    }
