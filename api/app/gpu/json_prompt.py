"""Shared structured JSON prompt parsing, validation, serialization, and fixed-fragment merging."""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping
from typing import Any

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\r?\n([\s\S]*?)\r?\n?\s*```\s*$", re.IGNORECASE)
_PROMPT_KEY_RE = re.compile(r"prompt|caption", re.IGNORECASE)
_NEGATIVE_KEY_RE = re.compile(r"(?:^|_)negative(?:_prompt)?$", re.IGNORECASE)
_MAX_DEPTH = 32


def is_json_param(spec: Mapping | None) -> bool:
    """True when a manifest parameter is configured to accept structured JSON prompts/data."""
    if not isinstance(spec, Mapping):
        return False
    param_type = str(spec.get("type") or "").strip().lower()
    if param_type == "json":
        return True
    if str(spec.get("format") or "").strip().lower() == "json":
        return True
    if str(spec.get("widget") or "").strip().lower() == "json":
        return True
    if isinstance(spec.get("json_schema"), Mapping):
        return True
    return False


def strip_markdown_json_fence(raw: str) -> str:
    """Unwrap optional ```json ... ``` markdown fences around an LLM-generated JSON payload."""
    text = raw.strip()
    match = _FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _check_finite_and_depth(value: Any, depth: int = 0) -> None:
    if depth > _MAX_DEPTH:
        raise ValueError("JSON 嵌套层数超过限制")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON 包含非有限数值（NaN/Infinity）")
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("JSON 对象键必须是字符串")
            _check_finite_and_depth(v, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_finite_and_depth(item, depth + 1)


def _reject_non_finite_constant(token: str) -> None:
    raise ValueError(f"JSON 不允许非标准常量: {token}")


def parse_json_prompt(value: Any, *, allow_empty: bool = False) -> Any:
    """Parse and validate a structured JSON prompt (dict/list or JSON string, with optional markdown fence)."""
    if isinstance(value, (dict, list)):
        _check_finite_and_depth(value)
        return copy.deepcopy(value)
    if isinstance(value, str):
        cleaned = strip_markdown_json_fence(value)
        if not cleaned:
            if allow_empty:
                return {}
            raise ValueError("JSON 输入不能为空")
        try:
            parsed = json.loads(cleaned, parse_constant=_reject_non_finite_constant)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON 语法无效（第 {exc.lineno} 行第 {exc.colno} 列：{exc.msg}）") from exc
        if not isinstance(parsed, (dict, list)):
            raise ValueError("结构化 JSON 输入的根节点必须是 JSON 对象（{...}）或数组（[...]）")
        _check_finite_and_depth(parsed)
        return parsed
    raise ValueError("结构化 JSON 参数必须是 JSON 对象、数组或合法的 JSON 字符串")


def _is_empty_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, Mapping):
        return len(value) == 0
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    return False


def prune_empty_json(value: Any, *, _root: bool = True) -> Any:
    """Recursively drop empty strings, empty lists, empty dicts, and None while preserving False and 0."""
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            pruned = prune_empty_json(item, _root=False)
            if not _is_empty_value(pruned):
                cleaned[str(key)] = pruned
        return cleaned if (_root or cleaned) else {}
    if isinstance(value, list):
        cleaned_list: list[Any] = []
        for item in value:
            pruned = prune_empty_json(item, _root=False)
            if not _is_empty_value(pruned):
                cleaned_list.append(pruned)
        return cleaned_list if (_root or cleaned_list) else []
    if isinstance(value, str):
        return value.strip()
    return copy.deepcopy(value)


def serialize_json_prompt(value: Any, spec: Mapping | None = None, *, prune: bool | None = None) -> str:
    """Serialize a parsed JSON prompt according to manifest options (default: compact + prune empty)."""
    parsed = parse_json_prompt(value, allow_empty=True) if isinstance(value, str) else value
    if not isinstance(parsed, (dict, list)):
        parsed = parse_json_prompt(parsed, allow_empty=True)
    should_prune = (
        prune
        if prune is not None
        else (bool(spec.get("json_prune_empty", True)) if isinstance(spec, Mapping) else True)
    )
    target = prune_empty_json(parsed) if should_prune else copy.deepcopy(parsed)
    mode = str((spec or {}).get("json_serialize") or "compact").strip().lower()
    if mode == "pretty":
        return json.dumps(target, ensure_ascii=False, indent=2, allow_nan=False)
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def join_prompt_parts(first: str, second: str, separator: str = "comma") -> str:
    """Join two prompt fragments cleanly, mirroring web/src/lib/fixed-prompts.ts."""
    a = first.strip()
    b = second.strip()
    if not a:
        return b
    if not b:
        return a
    if separator == "newline":
        return first.rstrip(" \t\r\n") + "\n" + second.lstrip(" \t\r\n")
    if separator == "space":
        return f"{a} {b}"
    if a.endswith("\n") or b.startswith("\n"):
        return a.rstrip(" \t") + "\n" + b.lstrip(" \t")
    if re.search(r"[,;:]$", a):
        clean_b = re.sub(r"^[,，、;；\s]+", "", b)
        return f"{a} {clean_b}" if clean_b else a
    if re.search(r"[，、；：]$", a):
        clean_b = re.sub(r"^[,，、;；\s]+", "", b)
        return f"{a}{clean_b}" if clean_b else a
    if re.search(r"^[,，、;；]", b):
        clean_b = re.sub(r"^[,，、;；\s]+", "", b)
        return f"{a}, {clean_b}" if clean_b else a
    return f"{a}, {b}"


def _schema_child(schema: Mapping | None, key: str) -> Mapping | None:
    if not isinstance(schema, Mapping):
        return None
    for container in ("properties", "fields"):
        sub = schema.get(container)
        if isinstance(sub, Mapping) and isinstance(sub.get(key), Mapping):
            return sub[key]
    return None


def _is_enum_schema(schema: Mapping | None) -> bool:
    if not isinstance(schema, Mapping):
        return False
    for key in ("enum", "choices", "options"):
        val = schema.get(key)
        if isinstance(val, (list, tuple)) and len(val) > 0:
            return True
    return False


def _string_already_contains(haystack: str, needle: str) -> bool:
    target = needle.strip().lower()
    if not target:
        return True
    text = haystack.strip().lower()
    if text == target:
        return True
    segments = [part.strip() for part in re.split(r"[,，、\n]+", text) if part.strip()]
    if target in segments:
        return True
    return False


def merge_json_prompt(
    main_val: Any,
    fixed_val: Any,
    *,
    separator: str = "comma",
    schema: Mapping | None = None,
) -> Any:
    """Merge a fixed JSON fragment into the main JSON value.

    Rules (agreed contract):
    - Single-sided non-empty: keep the non-empty side.
    - Nested dicts: recursive deep merge preserving main key order, appending new fixed keys.
    - Both strings: main first, append fixed using ``separator`` (dedup identical/already-present;
      enum schema fields keep main without concatenating).
    - Both lists: main elements first, append fixed elements not already present (case-insensitive
      for strings, canonical JSON equality for objects).
    - Scalars/mismatched types: main wins.
    """
    if _is_empty_value(fixed_val):
        return copy.deepcopy(main_val)
    if _is_empty_value(main_val):
        return copy.deepcopy(fixed_val)

    if isinstance(main_val, Mapping) and isinstance(fixed_val, Mapping):
        merged: dict[str, Any] = {}
        for key, m_item in main_val.items():
            if key in fixed_val:
                merged[str(key)] = merge_json_prompt(
                    m_item,
                    fixed_val[key],
                    separator=separator,
                    schema=_schema_child(schema, str(key)),
                )
            else:
                merged[str(key)] = copy.deepcopy(m_item)
        for key, f_item in fixed_val.items():
            if key not in main_val:
                merged[str(key)] = copy.deepcopy(f_item)
        return merged

    if isinstance(main_val, list) and isinstance(fixed_val, list):
        result = [copy.deepcopy(item) for item in main_val if not _is_empty_value(item)]
        seen_strings = {item.strip().lower() for item in result if isinstance(item, str)}
        seen_canonical = {
            json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for item in result
            if not isinstance(item, str)
        }
        for item in fixed_val:
            if _is_empty_value(item):
                continue
            if isinstance(item, str):
                norm = item.strip().lower()
                if norm not in seen_strings:
                    seen_strings.add(norm)
                    result.append(item)
            else:
                sig = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                if sig not in seen_canonical:
                    seen_canonical.add(sig)
                    result.append(copy.deepcopy(item))
        return result

    if isinstance(main_val, str) and isinstance(fixed_val, str):
        if _is_enum_schema(schema):
            return main_val
        if _string_already_contains(main_val, fixed_val):
            return main_val
        return join_prompt_parts(main_val, fixed_val, separator)

    return copy.deepcopy(main_val)


def compose_text_prompt(main: str, slot: Mapping | None) -> str:
    """Plain-text fixed prompt composition mirroring web/src/lib/fixed-prompts.ts."""
    if not isinstance(slot, Mapping) or not slot.get("enabled"):
        return main
    fixed = str(slot.get("text") or "").strip()
    if not fixed:
        return main
    if not main.strip():
        return fixed
    separator = str(slot.get("separator") or "comma")
    position = str(slot.get("position") or "prefix")
    if position == "suffix":
        return join_prompt_parts(main, fixed, separator)
    return join_prompt_parts(fixed, main, separator)


def prompt_keys_of(definitions: Mapping[str, Mapping]) -> tuple[str | None, str | None]:
    """Identify primary positive prompt key and negative prompt key from manifest parameters."""
    keys = list(definitions.keys())
    prompt_key = (
        "prompt"
        if "prompt" in definitions
        else next((k for k in keys if _PROMPT_KEY_RE.search(k) and "negative" not in k.lower()), None)
    )
    negative_key = next((k for k in keys if _NEGATIVE_KEY_RE.search(k)), None)
    return prompt_key, negative_key


def apply_fixed_prompts_server(
    definitions: Mapping[str, Mapping],
    params: Mapping[str, Any],
    fixed_prompts: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Apply fixed prompts (text or JSON merge) on the server (used by Creation API)."""
    next_params = copy.deepcopy(dict(params))
    if not isinstance(fixed_prompts, Mapping):
        return next_params, None

    prompt_key, negative_key = prompt_keys_of(definitions)
    pos_slot = fixed_prompts.get("positive") if isinstance(fixed_prompts.get("positive"), Mapping) else None
    neg_slot = fixed_prompts.get("negative") if isinstance(fixed_prompts.get("negative"), Mapping) else None

    pos_active = bool(prompt_key and pos_slot and pos_slot.get("enabled") and str(pos_slot.get("text") or "").strip())
    neg_active = bool(negative_key and neg_slot and neg_slot.get("enabled") and str(neg_slot.get("text") or "").strip())
    if not pos_active and not neg_active:
        return next_params, None

    composition: dict[str, Any] = {}

    def _apply_one(slot_name: str, key: str, slot: Mapping, is_active: bool) -> None:
        spec = definitions.get(key) or {}
        json_mode = is_json_param(spec) or str(slot.get("mode") or "").lower() == "json"
        raw_main = params.get(key)
        raw_fixed = str(slot.get("text") or "")
        separator = str(slot.get("separator") or "comma")
        position = str(slot.get("position") or "prefix")

        if json_mode:
            main_str = (
                serialize_json_prompt(raw_main, spec, prune=False)
                if isinstance(raw_main, (dict, list))
                else str(raw_main or "")
            )
            if is_active:
                main_obj = parse_json_prompt(raw_main, allow_empty=True) if raw_main not in (None, "") else {}
                fixed_obj = parse_json_prompt(raw_fixed, allow_empty=True)
                merged = merge_json_prompt(
                    main_obj,
                    fixed_obj,
                    separator=separator,
                    schema=spec.get("json_schema") if isinstance(spec, Mapping) else None,
                )
                next_params[key] = serialize_json_prompt(merged, spec)
            composition[slot_name] = {
                "param_key": key,
                "main": main_str,
                "fixed": raw_fixed,
                "enabled": bool(slot.get("enabled")),
                "position": position,
                "separator": separator,
                "mode": "json",
            }
        else:
            main_str = str(raw_main or "")
            if is_active:
                next_params[key] = compose_text_prompt(main_str, slot)
            composition[slot_name] = {
                "param_key": key,
                "main": main_str,
                "fixed": raw_fixed,
                "enabled": bool(slot.get("enabled")),
                "position": position,
                "separator": separator,
                "mode": "text",
            }

    if prompt_key and pos_slot:
        _apply_one("positive", prompt_key, pos_slot, pos_active)
    if negative_key and neg_slot:
        _apply_one("negative", negative_key, neg_slot, neg_active)

    return next_params, (composition or None)


__all__ = [
    "apply_fixed_prompts_server",
    "compose_text_prompt",
    "is_json_param",
    "join_prompt_parts",
    "merge_json_prompt",
    "parse_json_prompt",
    "prompt_keys_of",
    "prune_empty_json",
    "serialize_json_prompt",
    "strip_markdown_json_fence",
]
