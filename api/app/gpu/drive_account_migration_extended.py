"""Phase 2 extended asset migration: Native plugins & referenced archives, 3-tier model library
migration (copy / convert_to_remote_only / skip with shared-weight deduplication), whole-dataset
migration with strict atomicity, and cross-account physical-read validation.

Specification: ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§2.2, §5.1, §5.4, §5.5, §8).
"""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

from sqlalchemy import select

from app.db import (
    DriveAccountMigrationItemRow,
    DriveAccountMigrationRefRow,
    SettingRow,
    Store,
)
from app.errors import APIError

from . import drive_storage_governance, native, native_drive_scope, native_workspace_rules
from .drive import FOLDER_MIME, DriveStorage
from .hashing import digest as plugin_digest
from .model_library import ACTIVE as MODEL_ACTIVE_STATES
from .model_library import ModelLibrary
from .repository import ModelLibraryRow, Repository
from .train_repository import (
    ACTIVE_FIZGIG_SESSION_STATES,
    FizgigSessionRow,
    TrainCaptionRunRow,
    TrainDatasetImportRow,
    TrainDatasetItemRow,
    TrainDatasetRow,
    TrainRunRow,
    is_uncleaned_train_run_row,
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_KNOWN_PLUGIN_ROOT_FILES = frozenset({"head.json", "pending.json", "disabled.json"})
_KNOWN_PLUGIN_ROOT_DIRS = frozenset({"history", "objects"})
_ACTIVE_CAPTION_STATES = frozenset({"queued", "running", "preparing", "uploading"})
_ACTIVE_IMPORT_STATES = frozenset({"pending", "running", "importing", "processing"})


def _parse_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = int(val)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def _download_json_strict(
    storage: DriveStorage,
    file_id: str,
    *,
    label: str,
    max_bytes: int = 4 * 1024 * 1024,
) -> tuple[Any, bytes]:
    resp = storage._request(
        "GET",
        f"{storage.base_url}/files/{quote(file_id, safe='')}",
        params={"alt": "media"},
        retryable=True,
    )
    if resp.status_code != 200:
        raise APIError(
            "PLUGIN_MANIFEST_UNREADABLE",
            f"无法读取 Drive 插件清单「{label}」（HTTP {resp.status_code}）",
            502,
        )
    raw = bytes(resp.content or b"")
    if len(raw) > max_bytes:
        raise APIError(
            "PLUGIN_MANIFEST_INVALID",
            f"Drive 插件清单「{label}」体积超过安全上限",
            409,
        )
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise APIError(
            "PLUGIN_MANIFEST_INVALID",
            f"Drive 插件清单「{label}」不是合法的 JSON：{str(exc)[:100]}",
            409,
        ) from exc
    return doc, raw


def _validate_plugin_manifest_doc(doc: Any, *, label: str) -> tuple[dict[str, Any], set[str]]:
    """Validate a ``head.json`` / ``pending.json`` / ``history/<gen>.json`` manifest strictly (§5.1)."""
    if not isinstance(doc, dict) or doc.get("schema") != 1 or not isinstance(doc.get("plugins"), list):
        raise APIError("PLUGIN_MANIFEST_INVALID", f"插件清单「{label}」schema 或格式无效", 409)
    expected_gen = plugin_digest(doc["plugins"])
    if doc.get("generation") != expected_gen:
        raise APIError(
            "PLUGIN_MANIFEST_INVALID",
            f"插件清单「{label}」代次校验和（generation）不一致",
            409,
        )
    referenced: set[str] = set()
    for p in doc["plugins"]:
        if not isinstance(p, dict):
            raise APIError("PLUGIN_MANIFEST_INVALID", f"插件清单「{label}」包含非法插件条目", 409)
        arch = p.get("archive")
        path = p.get("path")
        if not isinstance(path, str) or not path.strip():
            raise APIError("PLUGIN_MANIFEST_INVALID", f"插件清单「{label}」存在缺少 path 的插件条目", 409)
        if not isinstance(arch, str) or not _HEX64_RE.fullmatch(arch):
            raise APIError(
                "PLUGIN_MANIFEST_INVALID",
                f"插件清单「{label}」插件「{path}」引用了无效归档标识",
                409,
            )
        referenced.add(arch)
    return doc, referenced


def _validate_disabled_doc(doc: Any) -> tuple[list[dict[str, Any]], set[str]]:
    """Validate ``disabled.json`` strictly and return ``(entries, referenced_archive_shas)``."""
    if not isinstance(doc, dict) or doc.get("schema") != 1 or not isinstance(doc.get("plugins"), list):
        raise APIError("PLUGIN_MANIFEST_INVALID", "插件停用清单（disabled.json）格式无效", 409)
    parsed = native_workspace_rules.parse_disabled_doc(doc)
    if len(parsed) != len(doc["plugins"]):
        raise APIError("PLUGIN_MANIFEST_INVALID", "插件停用清单（disabled.json）包含无法解析或重复的条目", 409)
    referenced: set[str] = set()
    for item in parsed:
        entry = item.get("entry") if isinstance(item, dict) else None
        arch = entry.get("archive") if isinstance(entry, dict) else None
        if not isinstance(arch, str) or not _HEX64_RE.fullmatch(arch):
            raise APIError("PLUGIN_MANIFEST_INVALID", "停用插件条目缺少有效的 archive SHA-256", 409)
        referenced.add(arch)
    return parsed, referenced


def verify_plugin_archive_integrity(file_path: Path, expected_sha256: str | None = None) -> None:
    """Verify plugin ``objects/<sha256>.tar.gz`` exact SHA-256 and valid gzipped tar structure (§5.1)."""
    sha = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(256 * 1024), b""):
            sha.update(chunk)
    actual_sha = sha.hexdigest().lower()
    if expected_sha256 and actual_sha != expected_sha256.lower():
        raise APIError(
            "CORRUPT_PLUGIN_ARCHIVE",
            f"插件归档内容校验失败：预期 SHA-256 {expected_sha256}，实际 {actual_sha}",
            409,
        )
    try:
        with tarfile.open(file_path, mode="r:gz") as tf:
            for member in tf.getmembers():
                name = str(member.name or "")
                parts = [seg for seg in name.replace("\\", "/").split("/") if seg]
                if name.startswith("/") or ".." in parts:
                    raise APIError(
                        "CORRUPT_PLUGIN_ARCHIVE",
                        f"插件归档包含非法越界路径：{name[:120]}",
                        409,
                    )
    except APIError:
        raise
    except Exception as exc:
        raise APIError(
            "CORRUPT_PLUGIN_ARCHIVE",
            f"插件归档不是有效的 tar.gz 文件：{str(exc)[:140]}",
            409,
        ) from exc


def _lookup_child_path_readonly(
    storage: DriveStorage,
    root_folder_id: str | None,
    rel_segments: list[str],
    *,
    permission_id: str | None = None,
    list_children_fn,
    has_external_sharing_fn,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Walk ``rel_segments`` strictly read-only from ``root_folder_id``; returns ``(file_meta, blockers)``."""
    blockers: list[dict[str, Any]] = []
    if not root_folder_id or not rel_segments:
        return None, blockers

    cur_parent = root_folder_id
    for idx, seg in enumerate(rel_segments):
        is_leaf = idx == len(rel_segments) - 1
        matches = list_children_fn(
            storage,
            cur_parent,
            include_trashed=False,
            name_filter=seg,
            folders_only=False,
        )
        if not matches:
            return None, blockers
        if len(matches) > 1:
            blockers.append(
                {
                    "code": "DUPLICATE_FILE_CONFLICT" if is_leaf else "DUPLICATE_FOLDER_CONFLICT",
                    "message": f"目标路径「{'/'.join(rel_segments[: idx + 1])}」存在 {len(matches)} 个同名冲突项",
                    "path": "/".join(rel_segments[: idx + 1]),
                }
            )
            return None, blockers
        node = matches[0]
        if node.get("driveId") or node.get("ownedByMe") is False:
            blockers.append(
                {
                    "code": "OWNERSHIP_UNVERIFIABLE",
                    "message": f"目标路径「{'/'.join(rel_segments[: idx + 1])}」非目标账号所有或位于共享盘",
                    "path": "/".join(rel_segments[: idx + 1]),
                }
            )
            return None, blockers
        if has_external_sharing_fn(node, permission_id):
            blockers.append(
                {
                    "code": "SHARED_TARGET_BLOCKED",
                    "message": f"目标路径「{'/'.join(rel_segments[: idx + 1])}」存在外部共享权限，已阻断",
                    "path": "/".join(rel_segments[: idx + 1]),
                }
            )
            return None, blockers
        if is_leaf:
            if node.get("mimeType") == FOLDER_MIME:
                blockers.append(
                    {
                        "code": "CONFLICTING_NON_FOLDER_ENTRY",
                        "message": f"目标文件路径「{'/'.join(rel_segments)}」存在同名目录冲突",
                        "path": "/".join(rel_segments),
                    }
                )
                return None, blockers
            return node, blockers
        if node.get("mimeType") != FOLDER_MIME:
            blockers.append(
                {
                    "code": "CONFLICTING_NON_FOLDER_ENTRY",
                    "message": f"目标目录路径「{'/'.join(rel_segments[: idx + 1])}」存在同名非目录项",
                    "path": "/".join(rel_segments[: idx + 1]),
                }
            )
            return None, blockers
        cur_parent = str(node["id"])
    return None, blockers


# ---------------------------------------------------------------------------
# 1. Native Plugins Inspection, Reuse & Post-Cutover Validation (§5.1, T09)
# ---------------------------------------------------------------------------


def inspect_plugins_for_preview(
    store: Store,
    *,
    owner_id: str,
    source_account_id: str,
    target_account_id: str,
    src_drive: DriveStorage,
    dst_drive: DriveStorage,
    src_subdir_id: str | None,
    dst_subdir_id: str | None,
    src_permission_id: str,
    dst_permission_id: str,
    include_plugins: bool,
    list_children_fn,
    has_external_sharing_fn,
) -> dict[str, Any]:
    """Read-only inspection of ``plugins/`` manifests, referenced archives, legacy formats, and plugin settings.

    Returns dict with keys: ``items``, ``refs``, ``blockers``, ``warnings``, ``report``,
    ``has_source_plugins``, ``unreferenced_archive_ids``.
    """
    items: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    unreferenced_archive_ids: list[str] = []
    legacy_entries: list[str] = []
    referenced_shas: set[str] = set()
    active_plugin_paths: list[str] = []
    disabled_plugin_paths: list[str] = []
    history_generations: list[str] = []

    # Check account-isolated plugin settings & unfinished pending_commit mutation journal (§5.1)
    src_settings_key = native.plugin_settings_key(owner_id, source_account_id)
    with store.db_lock(), store.Session() as session:
        pl_row = session.get(SettingRow, src_settings_key)
        saved_settings = dict(pl_row.data or {}) if pl_row is not None and isinstance(pl_row.data, dict) else {}

    pending_commit = saved_settings.get("pending_commit")
    if isinstance(pending_commit, dict) and pending_commit.get("id"):
        blockers.append(
            {
                "code": "PLUGIN_PENDING_MUTATION",
                "message": (
                    f"源账号存在未完成的插件清单变更日志（commit={pending_commit['id']}），"
                    "请先在工作区管理完成对账后再迁移"
                ),
            }
        )

    src_top_by_name: dict[str, list[dict[str, Any]]] = {}
    if src_subdir_id:
        for ch in list_children_fn(src_drive, src_subdir_id, include_trashed=False):
            src_top_by_name.setdefault(str(ch.get("name") or ""), []).append(ch)

    # Check legacy custom_nodes directory (§2.2, §5.1)
    legacy_cn_dirs = [g for g in src_top_by_name.get("custom_nodes", []) if g.get("mimeType") == FOLDER_MIME]
    if legacy_cn_dirs:
        cn_children = list_children_fn(src_drive, str(legacy_cn_dirs[0]["id"]), include_trashed=False)
        for ch in cn_children:
            legacy_entries.append(f"custom_nodes/{ch.get('name')}")
        if cn_children:
            blockers.append(
                {
                    "code": "LEGACY_CUSTOM_NODES_DETECTED",
                    "entries": legacy_entries[:20],
                    "message": (
                        f"源工作区存在旧版 custom_nodes 目录（共 {len(cn_children)} 项未知旧格式插件），"
                        "请先迁移为受管插件清单或清理后再切流"
                    ),
                }
            )

    plugins_dirs = [g for g in src_top_by_name.get("plugins", []) if g.get("mimeType") == FOLDER_MIME]
    has_source_plugins = False
    src_plugins_fid: str | None = None
    if len(plugins_dirs) > 1:
        blockers.append(
            {
                "code": "DUPLICATE_FOLDER_CONFLICT",
                "message": f"源原生目录下存在 {len(plugins_dirs)} 个同名目录「plugins」",
            }
        )
    elif len(plugins_dirs) == 1:
        src_plugins_fid = str(plugins_dirs[0]["id"])

    manifest_files: list[dict[str, Any]] = []
    objects_by_sha: dict[str, dict[str, Any]] = {}
    unknown_plugin_files: list[str] = []

    if src_plugins_fid is not None:
        pl_children = list_children_fn(src_drive, src_plugins_fid, include_trashed=False)
        by_name: dict[str, list[dict[str, Any]]] = {}
        for ch in pl_children:
            cname = str(ch.get("name") or "")
            if not cname:
                continue
            by_name.setdefault(cname, []).append(ch)
            if ch.get("mimeType") == FOLDER_MIME:
                if cname not in _KNOWN_PLUGIN_ROOT_DIRS:
                    unknown_plugin_files.append(f"plugins/{cname}/")
            else:
                if cname not in _KNOWN_PLUGIN_ROOT_FILES:
                    unknown_plugin_files.append(f"plugins/{cname}")

        for cname, group in by_name.items():
            if len(group) > 1:
                blockers.append(
                    {
                        "code": "DUPLICATE_FILE_CONFLICT"
                        if group[0].get("mimeType") != FOLDER_MIME
                        else "DUPLICATE_FOLDER_CONFLICT",
                        "message": f"plugins/ 目录下存在 {len(group)} 个同名项「{cname}」",
                    }
                )

        if unknown_plugin_files:
            blockers.append(
                {
                    "code": "UNKNOWN_PLUGIN_FORMAT",
                    "entries": sorted(unknown_plugin_files)[:20],
                    "message": (
                        f"plugins/ 目录包含未知格式插件文件或目录（{', '.join(sorted(unknown_plugin_files)[:5])}），"
                        "已阻断相关工作区切流"
                    ),
                }
            )

        # Parse & validate head.json, pending.json, disabled.json
        for mname in ("head.json", "pending.json", "disabled.json"):
            hits = [g for g in by_name.get(mname, []) if g.get("mimeType") != FOLDER_MIME]
            if len(hits) != 1:
                continue
            has_source_plugins = True
            meta = hits[0]
            try:
                doc, raw = _download_json_strict(src_drive, str(meta["id"]), label=f"plugins/{mname}")
                if mname == "disabled.json":
                    entries, ref_shas = _validate_disabled_doc(doc)
                    for e in entries:
                        p_path = str((e.get("entry") or {}).get("path") or "")
                        if p_path and p_path not in disabled_plugin_paths:
                            disabled_plugin_paths.append(p_path)
                else:
                    mdoc, ref_shas = _validate_plugin_manifest_doc(doc, label=f"plugins/{mname}")
                    for p in mdoc["plugins"]:
                        p_path = str(p.get("path") or "")
                        if p_path and p_path not in active_plugin_paths:
                            active_plugin_paths.append(p_path)
                referenced_shas.update(ref_shas)
                manifest_files.append(
                    {
                        "meta": meta,
                        "parent_id": src_plugins_fid,
                        "relpath": f"plugins/{mname}",
                        "logical_relpath": mname,
                        "raw_sha256": hashlib.sha256(raw).hexdigest(),
                        "raw_size": len(raw),
                    }
                )
            except APIError as exc:
                blockers.append({"code": exc.code, "file_id": str(meta["id"]), "message": exc.message})

        # Parse & validate history/<sha256>.json
        hist_dirs = [g for g in by_name.get("history", []) if g.get("mimeType") == FOLDER_MIME]
        if len(hist_dirs) == 1:
            hist_fid = str(hist_dirs[0]["id"])
            hist_children = list_children_fn(src_drive, hist_fid, include_trashed=False)
            seen_hist_names: dict[str, int] = {}
            for hch in hist_children:
                hname = str(hch.get("name") or "")
                seen_hist_names[hname] = seen_hist_names.get(hname, 0) + 1
                if seen_hist_names[hname] > 1:
                    blockers.append(
                        {
                            "code": "DUPLICATE_FILE_CONFLICT",
                            "message": f"plugins/history/ 下存在同名清单「{hname}」",
                        }
                    )
                    continue
                if hch.get("mimeType") == FOLDER_MIME or not hname.endswith(".json"):
                    blockers.append(
                        {
                            "code": "UNKNOWN_PLUGIN_FORMAT",
                            "message": f"plugins/history/ 下存在非法历史条目「{hname}」",
                        }
                    )
                    continue
                gen = hname[: -len(".json")]
                if not _HEX64_RE.fullmatch(gen):
                    blockers.append(
                        {
                            "code": "PLUGIN_MANIFEST_INVALID",
                            "message": f"plugins/history/{hname} 文件名不是合法的代次 SHA-256",
                        }
                    )
                    continue
                has_source_plugins = True
                try:
                    hdoc, hraw = _download_json_strict(src_drive, str(hch["id"]), label=f"plugins/history/{hname}")
                    validated_h, ref_shas = _validate_plugin_manifest_doc(hdoc, label=f"plugins/history/{hname}")
                    if validated_h["generation"] != gen:
                        raise APIError(
                            "PLUGIN_MANIFEST_INVALID",
                            f"历史插件清单 plugins/history/{hname} 文件名与内容 generation 不一致",
                            409,
                        )
                    referenced_shas.update(ref_shas)
                    history_generations.append(gen)
                    manifest_files.append(
                        {
                            "meta": hch,
                            "parent_id": hist_fid,
                            "relpath": f"plugins/history/{hname}",
                            "logical_relpath": f"history/{hname}",
                            "raw_sha256": hashlib.sha256(hraw).hexdigest(),
                            "raw_size": len(hraw),
                        }
                    )
                except APIError as exc:
                    blockers.append({"code": exc.code, "file_id": str(hch["id"]), "message": exc.message})

        # Index objects/<sha256>.tar.gz (deduplicated; only referenced archives are transferred!)
        obj_dirs = [g for g in by_name.get("objects", []) if g.get("mimeType") == FOLDER_MIME]
        if len(obj_dirs) == 1:
            obj_fid = str(obj_dirs[0]["id"])
            obj_children = list_children_fn(src_drive, obj_fid, include_trashed=False)
            for och in obj_children:
                oname = str(och.get("name") or "")
                if och.get("mimeType") == FOLDER_MIME:
                    blockers.append(
                        {
                            "code": "UNKNOWN_PLUGIN_FORMAT",
                            "message": f"plugins/objects/ 下存在非法子目录「{oname}」",
                        }
                    )
                    continue
                if not oname.endswith(".tar.gz"):
                    warnings.append(
                        {
                            "code": "PLUGIN_UNKNOWN_OBJECT_EXCLUDED",
                            "message": f"plugins/objects/{oname} 不是受管 .tar.gz 归档，已排除",
                        }
                    )
                    continue
                sha = oname[: -len(".tar.gz")]
                if not _HEX64_RE.fullmatch(sha):
                    warnings.append(
                        {
                            "code": "PLUGIN_UNKNOWN_OBJECT_EXCLUDED",
                            "message": f"plugins/objects/{oname} 文件名不是合法 SHA-256，已排除",
                        }
                    )
                    continue
                if sha in objects_by_sha:
                    # Keep newest / deterministic archive if duplicate object file exists for same content-addressed sha
                    prev = objects_by_sha[sha]
                    if (str(och.get("modifiedTime") or ""), str(och.get("id") or "")) > (
                        str(prev["meta"].get("modifiedTime") or ""),
                        str(prev["meta"].get("id") or ""),
                    ):
                        objects_by_sha[sha] = {"meta": och, "parent_id": obj_fid, "sha256": sha}
                else:
                    objects_by_sha[sha] = {"meta": och, "parent_id": obj_fid, "sha256": sha}

    # Check every referenced archive exists on A (missing private node archive MUST block cutover!)
    missing_archives = sorted(sha for sha in referenced_shas if sha not in objects_by_sha)
    if missing_archives:
        blockers.append(
            {
                "code": "MISSING_PLUGIN_ARCHIVE",
                "missing_archives": missing_archives,
                "message": (
                    f"插件清单引用的 {len(missing_archives)} 个私有节点或历史归档在源盘缺失"
                    f"（{', '.join(missing_archives[:3])}），已阻断工作区切流"
                ),
            }
        )

    for sha, obj_info in sorted(objects_by_sha.items()):
        if sha not in referenced_shas:
            unreferenced_archive_ids.append(str(obj_info["meta"]["id"]))

    if unreferenced_archive_ids:
        warnings.append(
            {
                "code": "PLUGIN_ORPHAN_ARCHIVES_EXCLUDED",
                "count": len(unreferenced_archive_ids),
                "message": (
                    f"发现 {len(unreferenced_archive_ids)} 个未被任何清单或历史引用的插件归档，已排除搬运并保留在源端"
                ),
            }
        )

    if not include_plugins:
        # User unchecked native_plugins: check if source has active plugins not already equivalent on B (§2.2)
        if has_source_plugins and (active_plugin_paths or disabled_plugin_paths):
            b_equivalent = _check_target_plugins_equivalent(
                dst_drive,
                dst_subdir_id=dst_subdir_id,
                required_active_paths=set(active_plugin_paths),
                required_archive_shas=referenced_shas,
                list_children_fn=list_children_fn,
            )
            if not b_equivalent:
                blockers.append(
                    {
                        "code": "DEPENDENCY_BLOCKED",
                        "message": (
                            f"未勾选插件迁移（native_plugins=false），但源工作区依赖 {len(active_plugin_paths)} 个活跃插件"
                            f"与 {len(disabled_plugin_paths)} 个停用插件且目标 B 未验证等价可用，已阻断切流"
                        ),
                    }
                )
        return {
            "items": [],
            "refs": [],
            "blockers": blockers,
            "warnings": warnings,
            "has_source_plugins": has_source_plugins,
            "unreferenced_archive_ids": unreferenced_archive_ids,
            "report": {
                "included": False,
                "active_plugins": sorted(active_plugin_paths),
                "disabled_plugins": sorted(disabled_plugin_paths),
                "history_generations": sorted(history_generations),
                "referenced_archive_count": len(referenced_shas),
                "unreferenced_archive_count": len(unreferenced_archive_ids),
                "legacy_entries": legacy_entries,
                "has_settings": bool(saved_settings),
            },
        }

    # Build migration items for manifests + deduplicated referenced archives (all plaintext, never encrypted!)
    def _build_plugin_item(
        meta: dict[str, Any],
        *,
        parent_id: str,
        relpath: str,
        logical_relpath: str,
        expected_sha: str | None = None,
        is_archive: bool = False,
    ) -> dict[str, Any] | None:
        cid = str(meta.get("id") or "").strip()
        cname = str(meta.get("name") or "").strip()
        if not cid or not cname:
            return None
        if meta.get("driveId"):
            blockers.append(
                {
                    "code": "SHARED_DRIVE_UNSUPPORTED",
                    "file_id": cid,
                    "path": relpath,
                    "message": f"插件对象「{relpath}」位于共享云端硬盘，禁止迁移",
                }
            )
            return None
        if meta.get("ownedByMe") is False:
            blockers.append(
                {
                    "code": "OWNERSHIP_UNVERIFIABLE",
                    "file_id": cid,
                    "path": relpath,
                    "message": f"插件对象「{relpath}」非当前物理账号所有",
                }
            )
            return None
        if has_external_sharing_fn(meta, src_permission_id):
            warnings.append(
                {
                    "code": "SOURCE_FILE_SHARED",
                    "file_id": cid,
                    "path": relpath,
                    "message": f"源插件对象「{relpath}」存在既有共享权限，迁移不会复制或修改共享关系",
                }
            )
        src_sha = str(meta.get("sha256Checksum") or expected_sha or "").strip().lower() or None
        src_size = _parse_int_or_none(meta.get("size")) or 0
        return {
            "old_file_id": cid,
            "bucket": "native_plugins",
            "category": "plugin",
            "in_managed_enc_dir": False,
            "logical_relpath": logical_relpath,
            "parent_relpath": relpath.rsplit("/", 1)[0] if "/" in relpath else "",
            "source_parent_id": parent_id,
            "source_name": cname,
            "source_relpath": relpath,
            "source_version": str(meta.get("version") or "") or None,
            "source_revision": str(meta.get("headRevisionId") or "") or None,
            "source_digest": str(meta.get("sha256Checksum") or meta.get("md5Checksum") or expected_sha or "") or None,
            "source_size": src_size,
            "source_encrypted": False,
            "source_key_id": None,
            "target_path": relpath,
            "plain_size": src_size,
            "meta_json": {
                "target_root": "subdir",
                "mime_type": str(meta.get("mimeType") or ("application/gzip" if is_archive else "application/json")),
                "md5": meta.get("md5Checksum"),
                "sha256": src_sha,
                "logical_relpath": logical_relpath,
                "parent_relpath": relpath.rsplit("/", 1)[0] if "/" in relpath else "",
                "created_time": meta.get("createdTime"),
                "modified_time": meta.get("modifiedTime"),
                "app_properties": dict(meta.get("appProperties") or {}),
                "can_download": (meta.get("capabilities") or {}).get("canDownload", True),
                "can_trash": (meta.get("capabilities") or {}).get("canTrash", True),
                "plugin_archive": bool(is_archive),
                "expected_archive_sha256": expected_sha if is_archive else None,
                "crypto_op": "plain_copy",
            },
        }

    for mf in manifest_files:
        it = _build_plugin_item(
            mf["meta"],
            parent_id=mf["parent_id"],
            relpath=mf["relpath"],
            logical_relpath=mf["logical_relpath"],
            expected_sha=mf["raw_sha256"],
            is_archive=False,
        )
        if it is not None:
            items.append(it)

    for sha in sorted(referenced_shas):
        obj_info = objects_by_sha.get(sha)
        if obj_info is None:
            continue
        it = _build_plugin_item(
            obj_info["meta"],
            parent_id=obj_info["parent_id"],
            relpath=f"plugins/objects/{sha}.tar.gz",
            logical_relpath=f"objects/{sha}.tar.gz",
            expected_sha=sha,
            is_archive=True,
        )
        if it is not None:
            items.append(it)

    # Record plugin settings ref if present on A (§5.1)
    if saved_settings:
        refs.append(
            {
                "item_id": None,
                "entity_type": "plugin_settings",
                "entity_id": src_settings_key,
                "role": "account_settings",
                "action": "migrate_plugin_settings",
                "mapping_json": {
                    "source_settings_key": src_settings_key,
                    "target_settings_key": native.plugin_settings_key(owner_id, target_account_id),
                    "from_account_id": source_account_id,
                    "to_account_id": target_account_id,
                },
            }
        )

    return {
        "items": items,
        "refs": refs,
        "blockers": blockers,
        "warnings": warnings,
        "has_source_plugins": has_source_plugins,
        "unreferenced_archive_ids": unreferenced_archive_ids,
        "report": {
            "included": True,
            "active_plugins": sorted(active_plugin_paths),
            "disabled_plugins": sorted(disabled_plugin_paths),
            "history_generations": sorted(history_generations),
            "referenced_archive_count": len(referenced_shas),
            "unreferenced_archive_count": len(unreferenced_archive_ids),
            "legacy_entries": legacy_entries,
            "has_settings": bool(saved_settings),
        },
    }


def _check_target_plugins_equivalent(
    dst_drive: DriveStorage,
    *,
    dst_subdir_id: str | None,
    required_active_paths: set[str],
    required_archive_shas: set[str],
    list_children_fn,
) -> bool:
    if not dst_subdir_id:
        return False
    top = list_children_fn(dst_drive, dst_subdir_id, include_trashed=False)
    pl_dirs = [g for g in top if g.get("name") == "plugins" and g.get("mimeType") == FOLDER_MIME]
    if len(pl_dirs) != 1:
        return False
    pl_children = list_children_fn(dst_drive, str(pl_dirs[0]["id"]), include_trashed=False)
    by_name = {str(ch.get("name") or ""): ch for ch in pl_children}
    eff_file = by_name.get("pending.json") or by_name.get("head.json")
    if eff_file is None:
        return False
    try:
        doc, _ = _download_json_strict(dst_drive, str(eff_file["id"]), label="target:plugins/effective")
        mdoc, _ = _validate_plugin_manifest_doc(doc, label="target:plugins/effective")
    except APIError:
        return False
    b_paths = {str(p.get("path") or "") for p in mdoc["plugins"]}
    if not required_active_paths.issubset(b_paths):
        return False
    obj_dir = by_name.get("objects")
    if not obj_dir or obj_dir.get("mimeType") != FOLDER_MIME:
        return not bool(required_archive_shas)
    obj_names = {str(o.get("name") or "") for o in list_children_fn(dst_drive, str(obj_dir["id"]), include_trashed=False)}
    return all(f"{sha}.tar.gz" in obj_names for sha in required_archive_shas)


def validate_migrated_plugins_on_target(
    store: Store,
    *,
    owner_id: str,
    target_account_id: str,
    dst_drive: DriveStorage,
    dst_subdir_id: str | None,
    migrated_plugin_items: list[DriveAccountMigrationItemRow],
    list_children_fn,
) -> tuple[bool, list[dict[str, Any]]]:
    """Post-cutover validation that Target B can strictly read plugin manifests, disabled state & private archives (§5.1, §8)."""
    failures: list[dict[str, Any]] = []
    if not migrated_plugin_items:
        return True, failures
    if not dst_subdir_id:
        return False, [{"code": "PLUGIN_TARGET_MISSING", "message": "目标账号缺少原生子目录，无法校验插件"}]

    top = list_children_fn(dst_drive, dst_subdir_id, include_trashed=False)
    pl_dirs = [g for g in top if g.get("name") == "plugins" and g.get("mimeType") == FOLDER_MIME]
    if len(pl_dirs) != 1:
        return False, [{"code": "PLUGIN_TARGET_MISSING", "message": "目标账号缺少 plugins/ 目录"}]

    pl_fid = str(pl_dirs[0]["id"])
    pl_children = list_children_fn(dst_drive, pl_fid, include_trashed=False)
    by_name = {str(ch.get("name") or ""): ch for ch in pl_children}

    referenced_shas: set[str] = set()
    for mname in ("head.json", "pending.json", "disabled.json"):
        meta = by_name.get(mname)
        if meta is None:
            continue
        try:
            doc, _ = _download_json_strict(dst_drive, str(meta["id"]), label=f"target:plugins/{mname}")
            if mname == "disabled.json":
                _, ref_shas = _validate_disabled_doc(doc)
            else:
                _, ref_shas = _validate_plugin_manifest_doc(doc, label=f"target:plugins/{mname}")
            referenced_shas.update(ref_shas)
        except APIError as exc:
            failures.append({"code": exc.code, "message": f"目标插件清单校验失败：{exc.message}"})

    hist_dir = by_name.get("history")
    if hist_dir and hist_dir.get("mimeType") == FOLDER_MIME:
        for hch in list_children_fn(dst_drive, str(hist_dir["id"]), include_trashed=False):
            hname = str(hch.get("name") or "")
            if not hname.endswith(".json"):
                continue
            try:
                hdoc, _ = _download_json_strict(dst_drive, str(hch["id"]), label=f"target:plugins/history/{hname}")
                _, ref_shas = _validate_plugin_manifest_doc(hdoc, label=f"target:plugins/history/{hname}")
                referenced_shas.update(ref_shas)
            except APIError as exc:
                failures.append({"code": exc.code, "message": f"目标历史插件清单校验失败：{exc.message}"})

    obj_dir = by_name.get("objects")
    obj_by_name: dict[str, dict[str, Any]] = {}
    if obj_dir and obj_dir.get("mimeType") == FOLDER_MIME:
        for och in list_children_fn(dst_drive, str(obj_dir["id"]), include_trashed=False):
            obj_by_name[str(och.get("name") or "")] = och

    for sha in sorted(referenced_shas):
        obj = obj_by_name.get(f"{sha}.tar.gz")
        if obj is None:
            failures.append(
                {
                    "code": "MISSING_PLUGIN_ARCHIVE",
                    "archive_sha256": sha,
                    "message": f"目标 plugins/objects/ 缺失被清单引用的归档 {sha}.tar.gz",
                }
            )
            continue
        rem_sha = str(obj.get("sha256Checksum") or "").strip().lower()
        if len(rem_sha) == 64 and rem_sha != sha:
            failures.append(
                {
                    "code": "CORRUPT_PLUGIN_ARCHIVE",
                    "archive_sha256": sha,
                    "message": f"目标插件归档 {sha}.tar.gz 内容校验和不匹配",
                }
            )

    return len(failures) == 0, failures


# ---------------------------------------------------------------------------
# 2. Model Library 3-Tier Policies, Reverse Refs & Validation (§5.4, T09)
# ---------------------------------------------------------------------------


def _model_has_external_source(model: dict[str, Any]) -> bool:
    return bool(drive_storage_governance._model_source_url(model))


def _model_relative_target_path(model: dict[str, Any]) -> str:
    mtype = str(model.get("model_type") or "checkpoints").strip().strip("/")
    rel = str(model.get("relative_path") or model.get("filename") or "").strip().replace("\\", "/").lstrip("/")
    return f"models/{mtype}/{rel}"


def inspect_models_for_preview(
    repo: Repository,
    *,
    owner_id: str,
    source_account_id: str,
    target_account_id: str,
    subdir: str,
    effective_default_storage: str,
    src_drive: DriveStorage,
    dst_drive: DriveStorage,
    dst_owner_folder_id: str | None,
    src_permission_id: str,
    dst_permission_id: str,
    models_unlinked: bool,
    models_with_source_policy: str,
    list_children_fn,
    has_external_sharing_fn,
    fetch_file_meta_fn,
    verify_external_source_fn=None,
) -> dict[str, Any]:
    """Read-only inspection of ModelLibrary records on Source A with 3-tier policies & shared-weight dedup (§5.4)."""
    items: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    all_models = repo.list("model_library", owner_id)
    downloads = repo.list("model_downloads", owner_id)
    active_dl_model_ids = {
        str(t.get("model_id"))
        for t in downloads
        if str(t.get("state") or "") in MODEL_ACTIVE_STATES and t.get("model_id")
    }

    source_models: list[dict[str, Any]] = []
    target_models: list[dict[str, Any]] = []
    for m in all_models:
        m_acct = str(m.get("drive_account_id") or m.get("account_id") or effective_default_storage or "")
        if m_acct == source_account_id:
            source_models.append(m)
        elif m_acct == target_account_id:
            target_models.append(m)

    # Reverse reference map: old_file_id -> list[model_dict] (shared weights!)
    by_drive_file_id: dict[str, list[dict[str, Any]]] = {}
    for m in source_models:
        did = str(m.get("drive_file_id") or "").strip()
        if did:
            by_drive_file_id.setdefault(did, []).append(m)

    non_ready_models: list[dict[str, Any]] = []
    existing_remote_only: list[dict[str, Any]] = []
    retained_model_ids: list[str] = []
    converted_model_ids: list[str] = []
    copied_model_ids: list[str] = []

    # Per-model planned decision
    model_decisions: dict[str, dict[str, Any]] = {}
    physical_copy_groups: dict[str, list[dict[str, Any]]] = {}  # old_file_id -> models requesting physical copy
    forbid_cleanup_file_ids: set[str] = set()

    lib = ModelLibrary(repo, owner_id, drive=src_drive)
    verifier = verify_external_source_fn or drive_storage_governance.verify_model_external_source
    try:
        for m in sorted(source_models, key=lambda x: str(x.get("id") or "")):
            mid = str(m.get("id") or "")
            mstate = str(m.get("state") or "")
            did = str(m.get("drive_file_id") or "").strip() or None
            has_src = _model_has_external_source(m)

            if mid in active_dl_model_ids or mstate in MODEL_ACTIVE_STATES or mstate == "offloading":
                non_ready_models.append({"model_id": mid, "filename": m.get("filename"), "state": mstate, "reason": "active_transfer"})
                blockers.append(
                    {
                        "code": "MODEL_TRANSFER_ACTIVE",
                        "model_id": mid,
                        "message": f"模型「{m.get('display_name') or m.get('filename') or mid}」存在活跃下载、校验或卸载任务，禁止切流",
                    }
                )
                continue

            if mstate == "remote_only" and not did:
                existing_remote_only.append(
                    {
                        "model_id": mid,
                        "filename": m.get("filename"),
                        "source_url": drive_storage_governance._model_source_url(m),
                    }
                )
                if models_with_source_policy == "skip":
                    retained_model_ids.append(mid)
                    model_decisions[mid] = {"action": "retain_on_source", "model": m}
                else:
                    ok_src, err_reason = verifier(lib, m)
                    if not ok_src:
                        blockers.append(
                            {
                                "code": "MODEL_REMOTE_SOURCE_INVALID",
                                "model_id": mid,
                                "message": f"已有外链模型「{m.get('filename') or mid}」来源不可恢复：{err_reason}；请修复来源或改选 skip",
                            }
                        )
                        continue
                    converted_model_ids.append(mid)
                    model_decisions[mid] = {"action": "migrate_existing_remote_only", "model": m}
                continue

            if mstate != "ready" or not did:
                non_ready_models.append(
                    {
                        "model_id": mid,
                        "filename": m.get("filename"),
                        "state": mstate,
                        "drive_file_id": did,
                        "reason": "not_ready",
                    }
                )
                if models_with_source_policy == "skip" and not models_unlinked:
                    retained_model_ids.append(mid)
                    model_decisions[mid] = {"action": "retain_on_source", "model": m}
                else:
                    blockers.append(
                        {
                            "code": "MODEL_NOT_READY",
                            "model_id": mid,
                            "state": mstate,
                            "message": f"模型「{m.get('filename') or mid}」处于非就绪状态（{mstate}），无法验证可迁移性",
                        }
                    )
                continue

            # Ready physical model on A
            if not has_src:
                if models_unlinked:
                    copied_model_ids.append(mid)
                    model_decisions[mid] = {"action": "copy_file", "model": m}
                    physical_copy_groups.setdefault(did, []).append(m)
                else:
                    retained_model_ids.append(mid)
                    model_decisions[mid] = {"action": "retain_on_source", "model": m}
                    forbid_cleanup_file_ids.add(did)
            else:
                if models_with_source_policy == "copy_files":
                    copied_model_ids.append(mid)
                    model_decisions[mid] = {"action": "copy_file", "model": m}
                    physical_copy_groups.setdefault(did, []).append(m)
                elif models_with_source_policy == "skip":
                    retained_model_ids.append(mid)
                    model_decisions[mid] = {"action": "retain_on_source", "model": m}
                    forbid_cleanup_file_ids.add(did)
                else:  # convert_to_remote_only
                    ok_src, err_reason = verifier(lib, m)
                    if not ok_src:
                        blockers.append(
                            {
                                "code": "MODEL_REMOTE_SOURCE_INVALID",
                                "model_id": mid,
                                "filename": m.get("filename"),
                                "message": (
                                    f"外链模型「{m.get('filename') or mid}」来源校验失败：{err_reason}；"
                                    "请改选 copy_files 复制权重或 skip 保留在源端"
                                ),
                            }
                        )
                        continue
                    converted_model_ids.append(mid)
                    model_decisions[mid] = {"action": "convert_to_remote_only", "model": m}
                    # §5.4: source weight of convert_to_remote_only NEVER enters migration cleanup!
                    forbid_cleanup_file_ids.add(did)
    finally:
        lib.close()

    # Canary write boundary check (§4.2, §8.2): models/ outside native_drive_subdir is read-only in Canary mode!
    if physical_copy_groups and native_drive_scope.is_models_readonly(subdir):
        blockers.append(
            {
                "code": "DRIVE_WRITE_BOUNDARY_VIOLATION",
                "message": (
                    f"当前处于 Canary 隔离目录（{subdir}），禁止写入生产根路径 models/；"
                    "模型物理搬运只能在标准生产隔离环境（NATIVE_DRIVE_SUBDIR=native-comfy）执行"
                ),
            }
        )

    # Check post-migration duplicate index conflicts on Target B (§5.4)
    target_by_slot: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for tm in target_models:
        slot = (
            str(tm.get("model_type") or ""),
            str(tm.get("relative_path") or tm.get("filename") or "").strip().replace("\\", "/").lstrip("/"),
        )
        target_by_slot.setdefault(slot, []).append(tm)

    for mid, dec in model_decisions.items():
        if dec["action"] == "retain_on_source":
            continue
        m = dec["model"]
        slot = (
            str(m.get("model_type") or ""),
            str(m.get("relative_path") or m.get("filename") or "").strip().replace("\\", "/").lstrip("/"),
        )
        existing_on_b = target_by_slot.get(slot) or []
        m_sha = str(m.get("sha256") or m.get("expected_sha256") or "").strip().lower()
        for tm in existing_on_b:
            t_sha = str(tm.get("sha256") or tm.get("expected_sha256") or "").strip().lower()
            if not (m_sha and t_sha and m_sha == t_sha):
                blockers.append(
                    {
                        "code": "TARGET_MODEL_INDEX_CONFLICT",
                        "model_id": mid,
                        "target_model_id": tm.get("id"),
                        "message": f"目标账号模型库已存在同路径但不同内容的索引「{slot[0]}/{slot[1]}」，已阻断以防冲突",
                    }
                )

    # Verify retained models on Source A are physically reachable via A's Drive (§5.4)
    for mid in retained_model_ids:
        m = model_decisions[mid]["model"]
        did = str(m.get("drive_file_id") or "").strip()
        if did:
            st_a, meta_a = fetch_file_meta_fn(src_drive, did)
            if st_a != 200 or meta_a is None or meta_a.get("trashed") is True:
                blockers.append(
                    {
                        "code": "DEPENDENCY_BLOCKED",
                        "model_id": mid,
                        "file_id": did,
                        "message": f"保留在源账号 A 的模型「{m.get('filename') or mid}」物理文件不可访问，禁止影响该条目的切流",
                    }
                )

    # Build deduplicated physical items (1 item per old_file_id) + per-model refs!
    for old_fid, group_models in sorted(physical_copy_groups.items()):
        primary = group_models[0]
        target_path = _model_relative_target_path(primary)
        all_sharers = by_drive_file_id.get(old_fid) or group_models
        any_non_copy_sharer = any(
            (model_decisions.get(str(sm.get("id")), {}).get("action") != "copy_file")
            for sm in all_sharers
        )
        forbid_cleanup = (old_fid in forbid_cleanup_file_ids) or any_non_copy_sharer or (len(all_sharers) > len(group_models))

        st_a, meta_a = fetch_file_meta_fn(src_drive, old_fid)
        if st_a != 200 or meta_a is None or meta_a.get("trashed") is True:
            blockers.append(
                {
                    "code": "SOURCE_DRIFTED",
                    "file_id": old_fid,
                    "message": f"源模型权重文件 {old_fid}（{primary.get('filename')}）不存在或已进入回收站",
                }
            )
            continue
        if meta_a.get("driveId"):
            blockers.append(
                {
                    "code": "SHARED_DRIVE_UNSUPPORTED",
                    "file_id": old_fid,
                    "message": f"模型权重「{primary.get('filename')}」位于共享云端硬盘，禁止迁移",
                }
            )
            continue
        if meta_a.get("ownedByMe") is False:
            blockers.append(
                {
                    "code": "OWNERSHIP_UNVERIFIABLE",
                    "file_id": old_fid,
                    "message": f"模型权重「{primary.get('filename')}」非源物理账号所有",
                }
            )
            continue
        if has_external_sharing_fn(meta_a, src_permission_id):
            warnings.append(
                {
                    "code": "SOURCE_FILE_SHARED",
                    "file_id": old_fid,
                    "path": target_path,
                    "message": f"源模型权重「{target_path}」存在既有共享权限，迁移不会修改共享关系",
                }
            )

        src_size = _parse_int_or_none(meta_a.get("size")) or int(primary.get("size") or 0)
        parents_a = list(meta_a.get("parents") or [])
        src_parent = parents_a[0] if parents_a else None
        expected_sha = str(
            meta_a.get("sha256Checksum")
            or primary.get("sha256")
            or primary.get("expected_sha256")
            or ""
        ).strip().lower() or None

        # Check Target B for exact-path & exact-SHA-256 reuse vs conflict (§5.4)
        target_origin = "created"
        reused_file_id: str | None = None
        reused_digest: str | None = None
        if dst_owner_folder_id:
            rel_segs = [s for s in target_path.split("/") if s]
            existing_b, b_blks = _lookup_child_path_readonly(
                dst_drive,
                dst_owner_folder_id,
                rel_segs,
                permission_id=dst_permission_id,
                list_children_fn=list_children_fn,
                has_external_sharing_fn=has_external_sharing_fn,
            )
            blockers.extend(b_blks)
            if existing_b is not None:
                b_sha = str(existing_b.get("sha256Checksum") or "").strip().lower()
                b_sz = _parse_int_or_none(existing_b.get("size"))
                if expected_sha and b_sha and b_sha == expected_sha and b_sz == src_size:
                    target_origin = "reused"
                    reused_file_id = str(existing_b["id"])
                    reused_digest = b_sha
                else:
                    blockers.append(
                        {
                            "code": "TARGET_CONFLICT",
                            "file_id": old_fid,
                            "target_path": target_path,
                            "message": f"目标模型路径「{target_path}」已存在不同内容或无法校验摘要的文件，为防覆盖已阻断",
                        }
                    )

        item_dict = {
            "old_file_id": old_fid,
            "bucket": "models",
            "category": "model",
            "in_managed_enc_dir": False,
            "logical_relpath": target_path,
            "parent_relpath": target_path.rsplit("/", 1)[0],
            "source_parent_id": src_parent,
            "source_name": str(meta_a.get("name") or primary.get("filename") or ""),
            "source_relpath": target_path,
            "source_version": str(meta_a.get("version") or "") or None,
            "source_revision": str(meta_a.get("headRevisionId") or "") or None,
            "source_digest": str(meta_a.get("sha256Checksum") or meta_a.get("md5Checksum") or expected_sha or "") or None,
            "source_size": src_size,
            "source_encrypted": False,
            "source_key_id": None,
            "target_path": target_path,
            "new_file_id": reused_file_id,
            "target_digest": reused_digest,
            "target_size": src_size,
            "target_origin": target_origin,
            "plain_size": src_size,
            "meta_json": {
                "target_root": "owner",
                "mime_type": str(meta_a.get("mimeType") or "application/octet-stream"),
                "md5": meta_a.get("md5Checksum"),
                "sha256": expected_sha,
                "expected_model_sha256": expected_sha,
                "logical_relpath": target_path,
                "parent_relpath": target_path.rsplit("/", 1)[0],
                "model_ids": [str(m["id"]) for m in group_models],
                "shared_weight": len(all_sharers) > 1,
                "forbid_source_cleanup": bool(forbid_cleanup),
                "can_download": (meta_a.get("capabilities") or {}).get("canDownload", True),
                "can_trash": (meta_a.get("capabilities") or {}).get("canTrash", True),
                "crypto_op": "plain_copy",
            },
        }
        items.append(item_dict)

        for m in group_models:
            refs.append(
                {
                    "item_id": None,
                    "old_file_id_ref": old_fid,
                    "entity_type": "model",
                    "entity_id": str(m["id"]),
                    "role": "weight_file",
                    "expected_version": str(m.get("version") if m.get("version") is not None else ""),
                    "action": "migrate_model_copy",
                    "mapping_json": {
                        "model_id": str(m["id"]),
                        "old_file_id": old_fid,
                        "from_account_id": source_account_id,
                        "to_account_id": target_account_id,
                        "target_path": target_path,
                        "forbid_source_cleanup": bool(forbid_cleanup),
                    },
                }
            )

    # Record metadata-only refs for convert_to_remote_only, existing remote_only, and retained models
    for mid, dec in sorted(model_decisions.items()):
        action = dec["action"]
        m = dec["model"]
        if action == "convert_to_remote_only":
            refs.append(
                {
                    "item_id": None,
                    "entity_type": "model",
                    "entity_id": mid,
                    "role": "remote_only_conversion",
                    "expected_version": str(m.get("version") if m.get("version") is not None else ""),
                    "action": "convert_model_to_remote_only",
                    "mapping_json": {
                        "model_id": mid,
                        "old_file_id": m.get("drive_file_id"),
                        "from_account_id": source_account_id,
                        "to_account_id": target_account_id,
                        "forbid_source_cleanup": True,
                    },
                }
            )
        elif action == "migrate_existing_remote_only":
            refs.append(
                {
                    "item_id": None,
                    "entity_type": "model",
                    "entity_id": mid,
                    "role": "remote_only_index",
                    "expected_version": str(m.get("version") if m.get("version") is not None else ""),
                    "action": "migrate_remote_only_index",
                    "mapping_json": {
                        "model_id": mid,
                        "from_account_id": source_account_id,
                        "to_account_id": target_account_id,
                    },
                }
            )
        elif action == "retain_on_source":
            refs.append(
                {
                    "item_id": None,
                    "entity_type": "model",
                    "entity_id": mid,
                    "role": "retained_on_source",
                    "expected_version": str(m.get("version") if m.get("version") is not None else ""),
                    "action": "retain_model_on_source",
                    "mapping_json": {
                        "model_id": mid,
                        "old_file_id": m.get("drive_file_id"),
                        "retained_account_id": source_account_id,
                        "forbid_source_cleanup": True,
                    },
                }
            )

    if converted_model_ids:
        warnings.append(
            {
                "code": "EXTERNAL_MODEL_SOURCE_AVAILABILITY_NOTICE",
                "count": len(converted_model_ids),
                "message": (
                    f"共 {len(converted_model_ids)} 个外链模型将转为仅索引（remote_only）；"
                    "当前探测可访问不保证未来永久可下载，且源账号上的旧权重文件不会自动进入搬家回收清单"
                ),
            }
        )

    return {
        "items": items,
        "refs": refs,
        "blockers": blockers,
        "warnings": warnings,
        "copied_model_ids": sorted(copied_model_ids),
        "converted_model_ids": sorted(converted_model_ids),
        "retained_model_ids": sorted(retained_model_ids),
        "non_ready_models": non_ready_models,
        "existing_remote_only": existing_remote_only,
        "report": {
            "total_source_models": len(source_models),
            "copied_count": len(copied_model_ids),
            "unique_physical_files_to_copy": len(physical_copy_groups),
            "converted_to_remote_only_count": len(converted_model_ids),
            "retained_on_source_count": len(retained_model_ids),
            "non_ready_count": len(non_ready_models),
            "existing_remote_only_count": len(existing_remote_only),
        },
    }


def build_model_cutover_plan(
    repo: Repository,
    *,
    owner_id: str,
    job_id: str,
    source_account_id: str,
    target_account_id: str,
    selected_items_by_old_id: dict[str, DriveAccountMigrationItemRow],
    refs: list[DriveAccountMigrationRefRow],
    src_drive: DriveStorage,
    fetch_file_meta_fn,
    verify_external_source_fn=None,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """Re-verify model refs before cutover and build ``(model_updates, retained_model_ids, blockers)``."""
    model_updates: list[dict[str, Any]] = []
    retained_model_ids: list[str] = []
    blockers: list[dict[str, Any]] = []
    store = repo.store

    model_refs = [r for r in refs if r.entity_type == "model"]
    if not model_refs:
        return model_updates, retained_model_ids, blockers

    with store.db_lock(), store.Session() as session:
        model_rows = {
            r.id: r
            for r in session.scalars(select(ModelLibraryRow).where(ModelLibraryRow.owner_id == owner_id)).all()
        }

    lib = ModelLibrary(repo, owner_id, drive=src_drive)
    verifier = verify_external_source_fn or drive_storage_governance.verify_model_external_source
    try:
        for ref in model_refs:
            mid = str(ref.entity_id)
            mrow = model_rows.get(mid)
            if mrow is None:
                blockers.append({"code": "DEPENDENCY_BLOCKED", "model_id": mid, "message": f"模型记录 {mid} 已不存在，请重新预演"})
                continue
            mdata = dict(mrow.data or {})
            if ref.expected_version and str(mrow.version) != str(ref.expected_version):
                blockers.append(
                    {
                        "code": "SOURCE_DRIFTED",
                        "model_id": mid,
                        "message": f"模型「{mdata.get('filename') or mid}」元数据在等待切流期间被修改，请重新预演",
                    }
                )
                continue

            if ref.action == "retain_model_on_source":
                did = str(mdata.get("drive_file_id") or "").strip()
                if did:
                    st_a, meta_a = fetch_file_meta_fn(src_drive, did)
                    if st_a != 200 or meta_a is None or meta_a.get("trashed") is True:
                        blockers.append(
                            {
                                "code": "DEPENDENCY_BLOCKED",
                                "model_id": mid,
                                "message": f"保留在源账号 A 的模型「{mdata.get('filename') or mid}」已不可访问",
                            }
                        )
                        continue
                retained_model_ids.append(mid)
                continue

            if ref.action == "migrate_model_copy":
                old_fid = str((ref.mapping_json or {}).get("old_file_id") or mdata.get("drive_file_id") or "")
                item = selected_items_by_old_id.get(old_fid)
                if item is None or not item.new_file_id:
                    blockers.append(
                        {
                            "code": "ITEMS_NOT_READY",
                            "model_id": mid,
                            "message": f"模型「{mdata.get('filename') or mid}」缺少已验证的目标物理文件映射",
                        }
                    )
                    continue
                imeta = dict(item.meta_json or {})
                actual_sha = str(item.plain_sha256 or item.target_digest or mdata.get("sha256") or "").strip().lower() or None
                actual_size = int(item.target_size if item.target_size is not None else (mdata.get("size") or 0))
                patch: dict[str, Any] = {
                    "drive_account_id": target_account_id,
                    "drive_file_id": str(item.new_file_id),
                    "size": actual_size,
                    "state": "ready",
                    "error": None,
                }
                if actual_sha:
                    patch["sha256"] = actual_sha
                if imeta.get("target_remote_md5"):
                    patch["drive_md5"] = imeta["target_remote_md5"]
                model_updates.append({"model_id": mid, "expected_version": int(mrow.version), "patch": patch})
                continue

            if ref.action in {"convert_model_to_remote_only", "migrate_remote_only_index"}:
                model_dict = {**mdata, "id": mid}
                ok_src, err_reason = verifier(lib, model_dict)
                if not ok_src:
                    blockers.append(
                        {
                            "code": "MODEL_REMOTE_SOURCE_INVALID",
                            "model_id": mid,
                            "message": f"切流前复核外链模型「{mdata.get('filename') or mid}」失败：{err_reason}",
                        }
                    )
                    continue
                patch = {
                    "drive_account_id": target_account_id,
                    "drive_file_id": None,
                    "drive_md5": None,
                    "managed_file": False,
                    "state": "remote_only",
                    "error": None,
                }
                # Preserve expected_sha256 / expected_size from verified physical values if not already set (§5.4)
                if not mdata.get("expected_sha256") and mdata.get("sha256"):
                    patch["expected_sha256"] = mdata["sha256"]
                if not mdata.get("expected_size") and mdata.get("size"):
                    patch["expected_size"] = mdata["size"]
                model_updates.append({"model_id": mid, "expected_version": int(mrow.version), "patch": patch})
    finally:
        lib.close()

    return model_updates, sorted(set(retained_model_ids)), blockers


def validate_migrated_and_retained_models(
    repo: Repository,
    *,
    owner_id: str,
    job_id: str,
    source_account_id: str,
    target_account_id: str,
    src_drive: DriveStorage | None,
    dst_drive: DriveStorage | None,
    fetch_file_meta_fn,
) -> tuple[bool, list[dict[str, Any]]]:
    """Post-cutover validation for copied models, remote_only models on B, and retained models on A (§5.4, §8)."""
    failures: list[dict[str, Any]] = []
    store = repo.store
    with store.db_lock(), store.Session() as session:
        refs = list(
            session.scalars(
                select(DriveAccountMigrationRefRow).where(
                    DriveAccountMigrationRefRow.job_id == job_id,
                    DriveAccountMigrationRefRow.owner_id == owner_id,
                    DriveAccountMigrationRefRow.entity_type == "model",
                )
            ).all()
        )
        mrows = {
            r.id: dict(r.data or {})
            for r in session.scalars(select(ModelLibraryRow).where(ModelLibraryRow.owner_id == owner_id)).all()
        }

    if not refs:
        return True, failures

    for ref in refs:
        mid = str(ref.entity_id)
        mdata = mrows.get(mid)
        if mdata is None:
            failures.append({"code": "MODEL_MISSING", "model_id": mid, "message": f"模型索引 {mid} 缺失"})
            continue

        if ref.action == "migrate_model_copy":
            if mdata.get("drive_account_id") != target_account_id or not mdata.get("drive_file_id"):
                failures.append(
                    {"code": "MODEL_CUTOVER_MISMATCH", "model_id": mid, "message": f"模型 {mid} 未切入目标账号 B"}
                )
                continue
            if dst_drive is not None:
                st_b, meta_b = fetch_file_meta_fn(dst_drive, str(mdata["drive_file_id"]))
                if st_b != 200 or meta_b is None or meta_b.get("trashed") is True:
                    failures.append(
                        {"code": "TARGET_DRIFTED", "model_id": mid, "message": f"目标 B 模型物理文件 {mdata['drive_file_id']} 不可读"}
                    )
        elif ref.action in {"convert_model_to_remote_only", "migrate_remote_only_index"}:
            if (
                mdata.get("drive_account_id") != target_account_id
                or mdata.get("state") != "remote_only"
                or mdata.get("drive_file_id") is not None
                or not drive_storage_governance._model_source_url(mdata)
            ):
                failures.append(
                    {
                        "code": "MODEL_REMOTE_ONLY_INVALID",
                        "model_id": mid,
                        "message": f"模型 {mid} 转外链状态（remote_only）或外部源链接校验失败",
                    }
                )
        elif ref.action == "retain_model_on_source":
            if mdata.get("drive_account_id") != source_account_id:
                failures.append(
                    {"code": "RETAINED_MODEL_MISMATCH", "model_id": mid, "message": f"保留模型 {mid} 归属账号异常"}
                )
                continue
            did = str(mdata.get("drive_file_id") or "").strip()
            if did and src_drive is not None:
                st_a, meta_a = fetch_file_meta_fn(src_drive, did)
                if st_a != 200 or meta_a is None or meta_a.get("trashed") is True:
                    failures.append(
                        {"code": "RETAINED_SOURCE_UNREADABLE", "model_id": mid, "message": f"源盘 A 保留模型 {mid} 物理文件不可读"}
                    )

    return len(failures) == 0, failures


# ---------------------------------------------------------------------------
# 3. Datasets & Training Inspection, Whole-Group Atomicity & Validation (§5.5, T09)
# ---------------------------------------------------------------------------


def _dataset_member_snapshot(item_row: TrainDatasetItemRow) -> dict[str, Any]:
    idata = dict(item_row.data or {})
    return {
        "item_id": str(item_row.id),
        "version": int(item_row.version or 0),
        "state": str(item_row.state or ""),
        "sha256": str(item_row.sha256 or idata.get("sha256") or "").strip().lower() or None,
        "drive_file_id": str(idata.get("drive_file_id") or "").strip() or None,
        "filename": str(idata.get("filename") or f"{item_row.id}.png"),
        "caption": str(idata.get("caption") or ""),
        "tags": list(idata.get("tags") or []),
        "included": bool(idata.get("included", True)),
        "thumb_key": idata.get("thumb_key"),
    }


def inspect_datasets_for_preview(
    store: Store,
    *,
    owner_id: str,
    source_account_id: str,
    target_account_id: str,
    subdir: str,
    effective_default_storage: str,
    src_drive: DriveStorage,
    dst_drive: DriveStorage,
    dst_owner_folder_id: str | None,
    src_permission_id: str,
    dst_permission_id: str,
    include_datasets: bool,
    requested_dataset_ids: list[str],
    list_children_fn,
    has_external_sharing_fn,
    fetch_file_meta_fn,
) -> dict[str, Any]:
    """Read-only whole-dataset inspection & member freezing for Phase 2 preview (§5.5, T09)."""
    items: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    with store.db_lock(), store.Session() as session:
        all_ds = list(
            session.scalars(
                select(TrainDatasetRow).where(
                    TrainDatasetRow.owner_id == owner_id,
                    TrainDatasetRow.state != "deleted",
                )
            ).all()
        )
        source_ds: dict[str, TrainDatasetRow] = {}
        for drow in all_ds:
            d_acct = str((drow.data or {}).get("drive_account_id") or effective_default_storage or "")
            if d_acct == source_account_id:
                source_ds[str(drow.id)] = drow

        selected_ids: list[str] = []
        if include_datasets:
            if requested_dataset_ids:
                for did in requested_dataset_ids:
                    if did not in source_ds:
                        blockers.append(
                            {
                                "code": "DATASET_NOT_FOUND",
                                "dataset_id": did,
                                "message": f"所选数据集 {did} 不存在、已删除或不在源账号 A 上",
                            }
                        )
                    else:
                        selected_ids.append(did)
            else:
                selected_ids = sorted(source_ds.keys())

        selected_set = set(selected_ids)
        retained_ids = sorted(did for did in source_ds if did not in selected_set)

        # Check active caption runs, dataset imports, train runs, Fizgig sessions (§5.5, T09)
        active_caption_ds: set[str] = set()
        for crow in session.scalars(
            select(TrainCaptionRunRow).where(
                TrainCaptionRunRow.owner_id == owner_id,
                TrainCaptionRunRow.state.in_(tuple(_ACTIVE_CAPTION_STATES)),
            )
        ).all():
            active_caption_ds.add(str(crow.dataset_id))

        active_import_ds: set[str] = set()
        for irow in session.scalars(
            select(TrainDatasetImportRow).where(
                TrainDatasetImportRow.owner_id == owner_id,
                TrainDatasetImportRow.state.in_(tuple(_ACTIVE_IMPORT_STATES)),
            )
        ).all():
            active_import_ds.add(str(irow.dataset_id))

        uncleaned_runs_by_ds: dict[str, list[str]] = {}
        for trow in session.scalars(
            select(TrainRunRow).where(
                TrainRunRow.owner_id == owner_id,
                TrainRunRow.state != "deleted",
            )
        ).all():
            if is_uncleaned_train_run_row(trow) and trow.dataset_id:
                uncleaned_runs_by_ds.setdefault(str(trow.dataset_id), []).append(str(trow.id))

        active_fizgig_on_src = [
            str(frow.id)
            for frow in session.scalars(
                select(FizgigSessionRow).where(
                    FizgigSessionRow.owner_id == owner_id,
                    FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)),
                )
            ).all()
            if str((frow.data or {}).get("drive_account_id") or effective_default_storage or "") == source_account_id
        ]

        # Fetch members for all source datasets
        members_by_ds: dict[str, list[TrainDatasetItemRow]] = {}
        for did in source_ds:
            members_by_ds[did] = list(
                session.scalars(
                    select(TrainDatasetItemRow)
                    .where(
                        TrainDatasetItemRow.owner_id == owner_id,
                        TrainDatasetItemRow.dataset_id == did,
                        TrainDatasetItemRow.state != "deleted",
                    )
                    .order_by(TrainDatasetItemRow.created_at.asc(), TrainDatasetItemRow.id.asc())
                ).all()
            )

    if selected_ids and native_drive_scope.is_models_readonly(subdir):
        blockers.append(
            {
                "code": "DRIVE_WRITE_BOUNDARY_VIOLATION",
                "message": (
                    f"当前处于 Canary 隔离目录（{subdir}），禁止写入生产根路径 datasets/；"
                    "数据集搬运只能在标准生产隔离环境（NATIVE_DRIVE_SUBDIR=native-comfy）执行"
                ),
            }
        )

    if active_fizgig_on_src and selected_ids:
        blockers.append(
            {
                "code": "DEPENDENCY_BLOCKED",
                "fizgig_sessions": active_fizgig_on_src,
                "message": f"源账号存在 {len(active_fizgig_on_src)} 个活跃原生 Fizgig 会话，禁止迁移数据集",
            }
        )

    # Verify retained datasets on A remain physically accessible via A's Drive (§5.5)
    for did in retained_ids:
        drow = source_ds[did]
        for mrow in members_by_ds.get(did, []):
            fid = str((mrow.data or {}).get("drive_file_id") or "").strip()
            if fid and not fid.startswith("mock_"):
                st_a, meta_a = fetch_file_meta_fn(src_drive, fid)
                if st_a != 200 or meta_a is None or meta_a.get("trashed") is True:
                    blockers.append(
                        {
                            "code": "DEPENDENCY_BLOCKED",
                            "dataset_id": did,
                            "file_id": fid,
                            "message": f"保留在源账号 A 的数据集 {did} 图片 {fid} 不可访问",
                        }
                    )
                    break
        refs.append(
            {
                "item_id": None,
                "entity_type": "dataset",
                "entity_id": did,
                "role": "retained_on_source",
                "group_id": f"dataset:{did}",
                "expected_version": str(drow.version),
                "action": "retain_dataset_on_source",
                "mapping_json": {
                    "dataset_id": did,
                    "retained_account_id": source_account_id,
                },
            }
        )

    # Freeze each selected dataset & every single image member
    for did in selected_ids:
        drow = source_ds[did]
        if did in active_caption_ds:
            blockers.append(
                {
                    "code": "DATASET_BUSY",
                    "dataset_id": did,
                    "message": f"数据集 {did} 存在进行中的批量打标任务，请等待完成后再迁移",
                }
            )
            continue
        if did in active_import_ds:
            blockers.append(
                {
                    "code": "DATASET_BUSY",
                    "dataset_id": did,
                    "message": f"数据集 {did} 存在进行中的导入任务，请等待完成后再迁移",
                }
            )
            continue
        if did in uncleaned_runs_by_ds:
            blockers.append(
                {
                    "code": "DEPENDENCY_BLOCKED",
                    "dataset_id": did,
                    "train_runs": uncleaned_runs_by_ds[did],
                    "message": f"数据集 {did} 关联 {len(uncleaned_runs_by_ds[did])} 条未清理炼丹记录，禁止迁移数据集",
                }
            )
            continue

        ds_members = members_by_ds.get(did, [])
        frozen_members: list[dict[str, Any]] = []
        used_filenames: set[str] = set()

        for mrow in ds_members:
            snap = _dataset_member_snapshot(mrow)
            fid = snap["drive_file_id"]
            if not fid or snap["state"] != "ready":
                blockers.append(
                    {
                        "code": "DATASET_ITEM_NOT_READY",
                        "dataset_id": did,
                        "dataset_item_id": snap["item_id"],
                        "message": f"数据集 {did} 成员 {snap['item_id']} 非 ready 状态或缺少 Drive 文件 ID，禁止部分迁移",
                    }
                )
                continue

            st_a, meta_a = fetch_file_meta_fn(src_drive, fid)
            if st_a != 200 or meta_a is None or meta_a.get("trashed") is True:
                blockers.append(
                    {
                        "code": "SOURCE_DRIFTED",
                        "dataset_id": did,
                        "dataset_item_id": snap["item_id"],
                        "file_id": fid,
                        "message": f"数据集 {did} 图片文件 {fid} 在源账号 A 缺失或已进入回收站",
                    }
                )
                continue
            if meta_a.get("driveId") or meta_a.get("ownedByMe") is False:
                blockers.append(
                    {
                        "code": "OWNERSHIP_UNVERIFIABLE",
                        "dataset_id": did,
                        "file_id": fid,
                        "message": f"数据集 {did} 图片文件 {fid} 归属不可验证",
                    }
                )
                continue

            raw_name = str(meta_a.get("name") or snap["filename"] or f"{snap['item_id']}.png").strip()
            if raw_name in used_filenames:
                raw_name = f"{snap['item_id']}_{raw_name}"
            used_filenames.add(raw_name)
            target_path = f"datasets/{did}/images/{raw_name}"
            src_size = _parse_int_or_none(meta_a.get("size")) or 0
            parents_a = list(meta_a.get("parents") or [])
            src_parent = parents_a[0] if parents_a else None
            exp_sha = str(meta_a.get("sha256Checksum") or snap["sha256"] or "").strip().lower() or None

            # Check Target B for conflict/reuse under datasets/<did>/images/<raw_name>
            target_origin = "created"
            reused_file_id: str | None = None
            reused_digest: str | None = None
            if dst_owner_folder_id:
                existing_b, b_blks = _lookup_child_path_readonly(
                    dst_drive,
                    dst_owner_folder_id,
                    ["datasets", did, "images", raw_name],
                    permission_id=dst_permission_id,
                    list_children_fn=list_children_fn,
                    has_external_sharing_fn=has_external_sharing_fn,
                )
                blockers.extend(b_blks)
                if existing_b is not None:
                    b_sha = str(existing_b.get("sha256Checksum") or "").strip().lower()
                    b_sz = _parse_int_or_none(existing_b.get("size"))
                    if exp_sha and b_sha and b_sha == exp_sha and b_sz == src_size:
                        target_origin = "reused"
                        reused_file_id = str(existing_b["id"])
                        reused_digest = b_sha
                    else:
                        blockers.append(
                            {
                                "code": "TARGET_CONFLICT",
                                "dataset_id": did,
                                "file_id": fid,
                                "target_path": target_path,
                                "message": f"目标数据集路径「{target_path}」存在同名冲突文件",
                            }
                        )

            frozen_members.append({**snap, "target_filename": raw_name})
            items.append(
                {
                    "old_file_id": fid,
                    "bucket": "datasets",
                    "category": "dataset_image",
                    "group_id": f"dataset:{did}",
                    "in_managed_enc_dir": False,
                    "logical_relpath": target_path,
                    "parent_relpath": f"datasets/{did}/images",
                    "source_parent_id": src_parent,
                    "source_name": str(meta_a.get("name") or raw_name),
                    "source_relpath": target_path,
                    "source_version": str(meta_a.get("version") or "") or None,
                    "source_revision": str(meta_a.get("headRevisionId") or "") or None,
                    "source_digest": str(meta_a.get("sha256Checksum") or meta_a.get("md5Checksum") or exp_sha or "") or None,
                    "source_size": src_size,
                    "source_encrypted": False,
                    "source_key_id": None,
                    "target_path": target_path,
                    "new_file_id": reused_file_id,
                    "target_digest": reused_digest,
                    "target_size": src_size,
                    "target_origin": target_origin,
                    "plain_size": src_size,
                    "meta_json": {
                        "target_root": "owner",
                        "dataset_id": did,
                        "dataset_item_id": snap["item_id"],
                        "expected_dataset_sha256": snap["sha256"],
                        "mime_type": str(meta_a.get("mimeType") or "image/png"),
                        "md5": meta_a.get("md5Checksum"),
                        "sha256": exp_sha,
                        "logical_relpath": target_path,
                        "parent_relpath": f"datasets/{did}/images",
                        "can_download": (meta_a.get("capabilities") or {}).get("canDownload", True),
                        "can_trash": (meta_a.get("capabilities") or {}).get("canTrash", True),
                        "crypto_op": "plain_copy",
                    },
                }
            )

        refs.append(
            {
                "item_id": None,
                "entity_type": "dataset",
                "entity_id": did,
                "role": "dataset_group",
                "group_id": f"dataset:{did}",
                "expected_version": str(drow.version),
                "action": "migrate_dataset",
                "mapping_json": {
                    "dataset_id": did,
                    "from_account_id": source_account_id,
                    "to_account_id": target_account_id,
                    "frozen_members": frozen_members,
                    "member_count": len(frozen_members),
                },
            }
        )

    return {
        "items": items,
        "refs": refs,
        "blockers": blockers,
        "warnings": warnings,
        "selected_dataset_ids": sorted(selected_ids),
        "retained_dataset_ids": retained_ids,
        "report": {
            "total_source_datasets": len(source_ds),
            "selected_dataset_ids": sorted(selected_ids),
            "retained_dataset_ids": retained_ids,
            "selected_image_count": len(items),
        },
    }


def verify_datasets_for_cutover(
    store: Store,
    *,
    owner_id: str,
    source_account_id: str,
    target_account_id: str,
    refs: list[DriveAccountMigrationRefRow],
    selected_items: list[DriveAccountMigrationItemRow],
    excluded_groups: set[str],
    src_drive: DriveStorage,
    fetch_file_meta_fn,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """Re-verify whole-dataset integrity, member set & captions before cutover (§5.5, T09).

    Returns ``(dataset_plans, retained_dataset_ids, blockers)``.
    Any single-image failure, added/removed member, or caption/tag drift blocks that dataset completely.
    """
    dataset_plans: list[dict[str, Any]] = []
    retained_dataset_ids: list[str] = []
    blockers: list[dict[str, Any]] = []

    ds_refs = [r for r in refs if r.entity_type == "dataset"]
    if not ds_refs:
        return dataset_plans, retained_dataset_ids, blockers

    selected_by_item_id: dict[tuple[str, str], DriveAccountMigrationItemRow] = {}
    for it in selected_items:
        if it.bucket == "datasets":
            imeta = dict(it.meta_json or {})
            did = str(imeta.get("dataset_id") or "")
            ds_item_id = str(imeta.get("dataset_item_id") or "")
            if did and ds_item_id:
                selected_by_item_id[(did, ds_item_id)] = it

    with store.db_lock(), store.Session() as session:
        for ref in ds_refs:
            did = str(ref.entity_id)
            grp = f"dataset:{did}"
            drow = session.get(TrainDatasetRow, did)
            if drow is None or drow.owner_id != owner_id or drow.state == "deleted":
                blockers.append({"code": "DATASET_DRIFTED", "dataset_id": did, "message": f"数据集 {did} 已不存在或被删除"})
                continue

            if ref.action == "retain_dataset_on_source" or grp in excluded_groups:
                # Retained dataset on A: verify physical readability of its members on A
                ds_items = list(
                    session.scalars(
                        select(TrainDatasetItemRow).where(
                            TrainDatasetItemRow.owner_id == owner_id,
                            TrainDatasetItemRow.dataset_id == did,
                            TrainDatasetItemRow.state != "deleted",
                        )
                    ).all()
                )
                for mrow in ds_items:
                    fid = str((mrow.data or {}).get("drive_file_id") or "").strip()
                    if fid and not fid.startswith("mock_"):
                        st_a, meta_a = fetch_file_meta_fn(src_drive, fid)
                        if st_a != 200 or meta_a is None or meta_a.get("trashed") is True:
                            blockers.append(
                                {
                                    "code": "DEPENDENCY_BLOCKED",
                                    "dataset_id": did,
                                    "file_id": fid,
                                    "message": f"保留在源账号 A 的数据集 {did} 图片 {fid} 无法访问",
                                }
                            )
                            break
                retained_dataset_ids.append(did)
                continue

            # Selected for migration to B: verify NO drift in dataset version, members, captions, or tags!
            if ref.expected_version and str(drow.version) != str(ref.expected_version):
                blockers.append(
                    {
                        "code": "DATASET_DRIFTED",
                        "dataset_id": did,
                        "message": f"数据集 {did} 元数据在预演后已变化，禁止部分更新，请重新预演",
                    }
                )
                continue

            # Check active caption/import/train runs
            active_cap = session.scalar(
                select(TrainCaptionRunRow.id)
                .where(
                    TrainCaptionRunRow.owner_id == owner_id,
                    TrainCaptionRunRow.dataset_id == did,
                    TrainCaptionRunRow.state.in_(tuple(_ACTIVE_CAPTION_STATES)),
                )
                .limit(1)
            )
            if active_cap is not None:
                blockers.append({"code": "DATASET_BUSY", "dataset_id": did, "message": f"数据集 {did} 正在执行打标任务"})
                continue

            frozen_members = list((ref.mapping_json or {}).get("frozen_members") or [])
            frozen_by_id = {str(m["item_id"]): m for m in frozen_members if isinstance(m, dict) and m.get("item_id")}

            live_members = list(
                session.scalars(
                    select(TrainDatasetItemRow).where(
                        TrainDatasetItemRow.owner_id == owner_id,
                        TrainDatasetItemRow.dataset_id == did,
                        TrainDatasetItemRow.state != "deleted",
                    )
                ).all()
            )
            live_ids = {str(m.id) for m in live_members}
            if live_ids != set(frozen_by_id.keys()):
                blockers.append(
                    {
                        "code": "DATASET_DRIFTED",
                        "dataset_id": did,
                        "message": f"数据集 {did} 图片成员发生新增或删除，禁止部分切流（防止跨盘混合）",
                    }
                )
                continue

            item_drive_file_map: dict[str, str] = {}
            expected_member_versions: dict[str, int] = {}
            ds_failed = False
            for mrow in live_members:
                live_snap = _dataset_member_snapshot(mrow)
                frz = frozen_by_id[str(mrow.id)]
                if (
                    live_snap["version"] != int(frz.get("version", -1))
                    or live_snap["caption"] != str(frz.get("caption") or "")
                    or live_snap["tags"] != list(frz.get("tags") or [])
                    or live_snap["drive_file_id"] != frz.get("drive_file_id")
                    or live_snap["sha256"] != frz.get("sha256")
                ):
                    blockers.append(
                        {
                            "code": "DATASET_DRIFTED",
                            "dataset_id": did,
                            "dataset_item_id": str(mrow.id),
                            "message": f"数据集 {did} 成员 {mrow.id} 标注（caption/tags）或文件版本在预演后发生变化，已阻断",
                        }
                    )
                    ds_failed = True
                    break

                mig_item = selected_by_item_id.get((did, str(mrow.id)))
                if (
                    mig_item is None
                    or mig_item.state != "done"
                    or mig_item.checkpoint not in {"verified", "verified_reuse", "published"}
                    or not mig_item.new_file_id
                ):
                    blockers.append(
                        {
                            "code": "ITEMS_NOT_READY",
                            "dataset_id": did,
                            "dataset_item_id": str(mrow.id),
                            "message": f"数据集 {did} 图片 {mrow.id} 未完成复制校验，整组数据集禁止部分切流",
                        }
                    )
                    ds_failed = True
                    break

                item_drive_file_map[str(mrow.id)] = str(mig_item.new_file_id)
                expected_member_versions[str(mrow.id)] = int(mrow.version)

            if not ds_failed:
                dataset_plans.append(
                    {
                        "dataset_id": did,
                        "expected_version": int(drow.version),
                        "expected_member_versions": expected_member_versions,
                        "item_drive_file_map": item_drive_file_map,
                        "patch": {},
                    }
                )

    return dataset_plans, sorted(set(retained_dataset_ids)), blockers


def validate_migrated_and_retained_datasets(
    store: Store,
    *,
    owner_id: str,
    job_id: str,
    source_account_id: str,
    target_account_id: str,
    src_drive: DriveStorage | None,
    dst_drive: DriveStorage | None,
    fetch_file_meta_fn,
) -> tuple[bool, list[dict[str, Any]]]:
    """Post-cutover validation for datasets migrated to B (all members + folders on B) and retained on A (§5.5, §8)."""
    failures: list[dict[str, Any]] = []
    with store.db_lock(), store.Session() as session:
        refs = list(
            session.scalars(
                select(DriveAccountMigrationRefRow).where(
                    DriveAccountMigrationRefRow.job_id == job_id,
                    DriveAccountMigrationRefRow.owner_id == owner_id,
                    DriveAccountMigrationRefRow.entity_type == "dataset",
                )
            ).all()
        )
        if not refs:
            return True, failures

        for ref in refs:
            did = str(ref.entity_id)
            drow = session.get(TrainDatasetRow, did)
            if drow is None or drow.owner_id != owner_id or drow.state == "deleted":
                failures.append({"code": "DATASET_MISSING", "dataset_id": did, "message": f"数据集 {did} 缺失"})
                continue
            ddata = dict(drow.data or {})
            ds_items = list(
                session.scalars(
                    select(TrainDatasetItemRow).where(
                        TrainDatasetItemRow.owner_id == owner_id,
                        TrainDatasetItemRow.dataset_id == did,
                        TrainDatasetItemRow.state != "deleted",
                    )
                ).all()
            )
            cur_acct = str(ddata.get("drive_account_id") or "")
            if cur_acct == target_account_id:
                ds_fid = str(ddata.get("drive_folder_id") or "")
                imgs_fid = str(ddata.get("drive_images_folder_id") or "")
                if not ds_fid or not imgs_fid:
                    failures.append(
                        {"code": "DATASET_FOLDER_MISSING", "dataset_id": did, "message": f"目标数据集 {did} 缺少目录 ID"}
                    )
                elif dst_drive is not None:
                    st_f, meta_f = fetch_file_meta_fn(dst_drive, imgs_fid)
                    if st_f != 200 or meta_f is None or meta_f.get("trashed") is True:
                        failures.append(
                            {"code": "DATASET_FOLDER_MISSING", "dataset_id": did, "message": f"目标数据集图片目录 {imgs_fid} 不存在"}
                        )
                for mrow in ds_items:
                    mdata = dict(mrow.data or {})
                    if str(mdata.get("drive_account_id") or "") != target_account_id:
                        failures.append(
                            {
                                "code": "DATASET_CROSS_ACCOUNT_MIX",
                                "dataset_id": did,
                                "dataset_item_id": str(mrow.id),
                                "message": f"数据集 {did} 成员 {mrow.id} 归属账号与数据集不一致（禁止跨盘混合）",
                            }
                        )
                        continue
                    fid = str(mdata.get("drive_file_id") or "")
                    if dst_drive is not None and fid:
                        st_b, meta_b = fetch_file_meta_fn(dst_drive, fid)
                        if (
                            st_b != 200
                            or meta_b is None
                            or meta_b.get("trashed") is True
                            or (imgs_fid and imgs_fid not in (meta_b.get("parents") or []))
                        ):
                            failures.append(
                                {
                                    "code": "TARGET_DRIFTED",
                                    "dataset_id": did,
                                    "dataset_item_id": str(mrow.id),
                                    "message": f"目标数据集 {did} 图片 {fid} 不在目标 images/ 目录或不可读",
                                }
                            )
            elif cur_acct == source_account_id:
                for mrow in ds_items:
                    mdata = dict(mrow.data or {})
                    if str(mdata.get("drive_account_id") or "") != source_account_id:
                        failures.append(
                            {
                                "code": "DATASET_CROSS_ACCOUNT_MIX",
                                "dataset_id": did,
                                "dataset_item_id": str(mrow.id),
                                "message": f"保留数据集 {did} 成员 {mrow.id} 出现跨盘混合",
                            }
                        )
                        continue
                    fid = str(mdata.get("drive_file_id") or "")
                    if src_drive is not None and fid and not fid.startswith("mock_"):
                        st_a, meta_a = fetch_file_meta_fn(src_drive, fid)
                        if st_a != 200 or meta_a is None or meta_a.get("trashed") is True:
                            failures.append(
                                {
                                    "code": "RETAINED_SOURCE_UNREADABLE",
                                    "dataset_id": did,
                                    "dataset_item_id": str(mrow.id),
                                    "message": f"源盘 A 保留数据集 {did} 图片 {fid} 不可读",
                                }
                            )
            else:
                failures.append(
                    {
                        "code": "DATASET_ACCOUNT_MISMATCH",
                        "dataset_id": did,
                        "message": f"数据集 {did} 账号归属异常：{cur_acct}",
                    }
                )

    return len(failures) == 0, failures
