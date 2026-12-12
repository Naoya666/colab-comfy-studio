"""Unified Google Drive subdirectory resolver and Canary write-boundary guards for Native ComfyUI.

Production deployments use ``AI-Studio/<owner>/native-comfy``.
Canary validation deployments set ``NATIVE_DRIVE_SUBDIR=native-comfy-canary`` on an
isolated Studio instance (separate DATA_DIR/DB/caches), keeping production
``native-comfy/`` untouched and production ``models/`` strictly read-only.
"""

from __future__ import annotations

import os
import re
from typing import Any
from urllib.parse import quote

DEFAULT_NATIVE_DRIVE_SUBDIR = "native-comfy"
NATIVE_DRIVE_SUBDIR_ENV = "NATIVE_DRIVE_SUBDIR"
NATIVE_DRIVE_SUBDIR_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
RESERVED_DRIVE_SUBDIRS = frozenset({"models", "datasets", "training-runs"})
_DRIVE_FILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,200}$")
_FOLDER_MIME = "application/vnd.google-apps.folder"


def validate_native_drive_subdir(value: str) -> str:
    """Validate an explicit ``NATIVE_DRIVE_SUBDIR`` value and fail closed on invalid input."""
    if not isinstance(value, str):
        raise ValueError("NATIVE_DRIVE_SUBDIR must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("NATIVE_DRIVE_SUBDIR cannot be empty")
    if not NATIVE_DRIVE_SUBDIR_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError(
            f"Invalid NATIVE_DRIVE_SUBDIR {value!r}: must match {NATIVE_DRIVE_SUBDIR_RE.pattern} and not contain '..'"
        )
    if cleaned.lower() in RESERVED_DRIVE_SUBDIRS:
        raise ValueError(f"Invalid NATIVE_DRIVE_SUBDIR {value!r}: conflicts with reserved Drive root")
    return cleaned


def native_drive_subdir(override: str | None = None) -> str:
    """Return the active Native ComfyUI Drive subdirectory under ``AI-Studio/<owner>/``.

    Defaults to ``native-comfy`` when ``NATIVE_DRIVE_SUBDIR`` is unset or blank.
    Raises ``ValueError`` (fail-closed) if ``NATIVE_DRIVE_SUBDIR`` is set to an invalid value.
    """
    raw = os.environ.get(NATIVE_DRIVE_SUBDIR_ENV) if override is None else override
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return DEFAULT_NATIVE_DRIVE_SUBDIR
    return validate_native_drive_subdir(raw)


def is_canary_drive_subdir(subdir: str | None = None) -> bool:
    """Return True when running against an isolated non-production Native Drive subdirectory."""
    resolved = native_drive_subdir(subdir) if subdir is not None else native_drive_subdir()
    return resolved != DEFAULT_NATIVE_DRIVE_SUBDIR


def is_models_readonly(subdir: str | None = None) -> bool:
    """In Canary mode (``NATIVE_DRIVE_SUBDIR != 'native-comfy'``), production ``models/`` is read-only."""
    return is_canary_drive_subdir(subdir)


def protected_drive_roots(subdir: str | None = None) -> frozenset[str]:
    """Top-level ``AI-Studio/<owner>/`` directories protected from generic cleanup."""
    resolved = native_drive_subdir(subdir) if subdir is not None else native_drive_subdir()
    return frozenset({"models", DEFAULT_NATIVE_DRIVE_SUBDIR, resolved, "datasets", "training-runs"})


def verify_drive_id_under_folder(
    storage: Any,
    item_id: str,
    expected_ancestor_id: str,
    *,
    max_depth: int = 16,
    allow_trashed: bool = False,
    require_folder_ancestors: bool = True,
) -> tuple[bool, list[str]]:
    """Walk Drive parent pointers to prove ``item_id`` resides under ``expected_ancestor_id``.

    Fails closed (returns ``(False, [])``) on any missing/trashed/ambiguous parent, cycle,
    depth overflow, or non-200 metadata response.
    """
    if (
        not isinstance(item_id, str)
        or not isinstance(expected_ancestor_id, str)
        or not _DRIVE_FILE_ID_RE.fullmatch(item_id)
        or not _DRIVE_FILE_ID_RE.fullmatch(expected_ancestor_id)
    ):
        return False, []
    if item_id == expected_ancestor_id:
        return True, []

    visited: set[str] = set()
    segments: list[str] = []
    current_id = item_id

    for depth in range(max_depth + 1):
        if current_id in visited or not _DRIVE_FILE_ID_RE.fullmatch(current_id):
            return False, []
        visited.add(current_id)
        try:
            response = storage._request(
                "GET",
                f"{storage.base_url}/files/{quote(current_id, safe='')}",
                params={"fields": "id,name,parents,trashed,mimeType"},
            )
            if getattr(response, "status_code", None) != 200:
                return False, []
            meta = response.json()
        except Exception:
            return False, []
        if not isinstance(meta, dict):
            return False, []
        if not allow_trashed and meta.get("trashed") is True:
            return False, []
        if depth > 0 and require_folder_ancestors and meta.get("mimeType") != _FOLDER_MIME:
            return False, []
        name = str(meta.get("name") or "")
        if name:
            segments.append(name)
        parents = meta.get("parents")
        if not isinstance(parents, list) or len(parents) != 1 or not isinstance(parents[0], str) or not parents[0]:
            return False, []
        parent_id = parents[0]
        if parent_id == expected_ancestor_id:
            segments.reverse()
            return True, segments
        current_id = parent_id

    return False, []


def _boundary_error(message: str) -> Exception:
    try:
        from app.common import APIError

        return APIError("DRIVE_WRITE_BOUNDARY_VIOLATION", message, 403)
    except Exception:
        return PermissionError(message)


def assert_drive_write_in_native_subdir(
    storage: Any,
    *,
    native_subdir_folder_id: str | None,
    target_id: str,
    owner_folder_id: str | None = None,
    subdir: str | None = None,
    max_depth: int = 16,
    allow_trashed: bool = False,
) -> None:
    """Ensure ``target_id`` belongs to the active ``native_drive_subdir()`` subtree before writing.

    Raises ``APIError(403, 'DRIVE_WRITE_BOUNDARY_VIOLATION')`` if verification fails.
    """
    resolved_subdir = native_drive_subdir(subdir) if subdir is not None else native_drive_subdir()
    if not native_subdir_folder_id or not target_id:
        raise _boundary_error(f"拒绝写入：无法确认目标属于当前原生目录 {resolved_subdir}/ 子树")

    if owner_folder_id:
        ok_root, root_parts = verify_drive_id_under_folder(
            storage,
            native_subdir_folder_id,
            owner_folder_id,
            max_depth=1,
            allow_trashed=False,
        )
        if not ok_root or root_parts != [resolved_subdir]:
            raise _boundary_error(f"拒绝写入：原生目录根 ID 与当前配置 {resolved_subdir}/ 不匹配")

    ok, _ = verify_drive_id_under_folder(
        storage,
        target_id,
        native_subdir_folder_id,
        max_depth=max_depth,
        allow_trashed=allow_trashed,
    )
    if not ok:
        raise _boundary_error(f"拒绝跨目录写入：目标 {target_id} 不在当前原生目录 {resolved_subdir}/ 子树内")
