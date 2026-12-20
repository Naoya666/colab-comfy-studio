"""Shared helper primitives for Native ComfyUI route sub-routers.

Strictly unidirectional leaf module: never imports ``native_routes`` or any
``native_*_routes`` sub-router.
"""
from __future__ import annotations

from .common import APIError


def _require_bool(body: dict, field: str, default: bool = False) -> bool:
    if field not in body:
        return default
    val = body[field]
    if type(val) is not bool:
        raise APIError("WORKSPACE_INVALID_INPUT", f"{field} 必须为布尔值", 422)
    return val


def _optional_account_id(body: dict) -> str | None:
    if "account_id" not in body or body["account_id"] is None:
        return None
    val = body["account_id"]
    if not isinstance(val, str) or not val.strip() or len(val) > 128:
        raise APIError("WORKSPACE_INVALID_INPUT", "account_id 格式无效", 422)
    return val.strip()
