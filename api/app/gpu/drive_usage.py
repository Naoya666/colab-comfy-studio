"""Read-only Google Drive storage breakdown, strict account resolution, snapshots, and verified Studio trash."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import defaultdict, deque
from typing import Any

from app.common import APIError

from .account_health import account_credential, account_error, credential_state, is_drive_account_usable
from .accounts import AccountService
from .drive import FOLDER_MIME, DriveError, DriveStorage
from .google import GoogleError
from .model_library import ModelLibrary
from .native_drive_scope import DEFAULT_NATIVE_DRIVE_SUBDIR, native_drive_subdir

SHORTCUT_MIME = "application/vnd.google-apps.shortcut"
CACHE_TTL_SECONDS = 300.0
MAX_BULK_PAGES = 25
SNAPSHOT_SCHEMA_VERSION = 2
SNAPSHOT_MAX_BYTES = 480 * 1024  # Strictly < 512 KB persisted per account
MAX_DETAIL_ITEMS_PER_BUCKET = 500

_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}

_ACTIVE_CATEGORY_META: tuple[tuple[str, str, str], ...] = (
    ("models_indexed", "模型库已索引", "已在统一模型库登记并追踪的权重文件"),
    ("models_other", "models 目录未索引文件", "Drive models/ 中未纳入模型库索引的文件或旧缓存"),
    ("native_outputs", "原生 ComfyUI 作品", "native-comfy/output/ 中生成的图片与视频"),
    ("native_env_cache", "原生环境缓存", "native-comfy/env-cache/ 中的 Python 环境增量包"),
    ("native_plugins", "自定义节点归档", "native-comfy/plugins/ 与旧版 custom_nodes 归档"),
    ("native_input", "原生上传参考素材", "native-comfy/input/ 中上传的参考图与视频素材"),
    ("native_workspace", "原生工作流与配置", "native-comfy/user、warmup 与工作流归档配置"),
    ("train_datasets", "炼丹数据集", "datasets/ 中的 LoRA 炼丹数据集原图与元数据"),
    ("train_runs", "炼丹产物与状态", "training-runs/ 中的训练检查点、样图与断点状态"),
    ("studio_other", "其他 Studio 残留", "runtime-cache、旧版 outputs 及其他顶层目录"),
)

_TRASH_CATEGORY_META: tuple[str, str, str] = (
    "studio_trash",
    "Studio 回收站",
    "经归属核验的本应用回收站普通文件（移入回收站仍占配额）",
)

_CATEGORY_META: tuple[tuple[str, str, str], ...] = (*_ACTIVE_CATEGORY_META, _TRASH_CATEGORY_META)
_ACTIVE_CATEGORY_KEYS: frozenset[str] = frozenset(key for key, _, _ in _ACTIVE_CATEGORY_META)

_ACTIVE_FILE_FIELDS = (
    "nextPageToken,incompleteSearch,"
    "files(id,name,mimeType,size,quotaBytesUsed,parents,modifiedTime,version,headRevisionId,md5Checksum,appProperties,"
    "ownedByMe,capabilities(canTrash,canDelete))"
)
_TRASH_FILE_FIELDS = (
    "nextPageToken,incompleteSearch,"
    "files(id,name,mimeType,size,quotaBytesUsed,parents,modifiedTime,trashedTime,"
    "explicitlyTrashed,ownedByMe,capabilities(canDelete,canUntrash))"
)


def snapshot_setting_key(owner_id: str, account_id: str | None, *, subdir: str | None = None) -> str:
    scope = str(account_id or "default")
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    raw = (
        f"{owner_id}\0{scope}"
        if resolved_subdir == DEFAULT_NATIVE_DRIVE_SUBDIR
        else f"{owner_id}\0{scope}\0{resolved_subdir}"
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
    return f"drive-usage-snapshot:{digest}"


def _delete_persisted_snapshots(store: Any, owner_id: str, account_id: str | None = None) -> None:
    store = _store_of(store)
    if not hasattr(store, "delete"):
        return
    try:
        if account_id is not None:
            key = snapshot_setting_key(owner_id, account_id)
            store.delete("settings", key, owner_id)
            return
        if hasattr(store, "list"):
            for row in store.list("settings", owner_id):
                rid = str(row.get("id") or "")
                if rid.startswith("drive-usage-snapshot:"):
                    store.delete("settings", rid, owner_id)
    except Exception:
        pass


def invalidate_drive_usage_cache(
    owner_id: str | None = None,
    account_id: str | None = None,
    *,
    store: Any = None,
) -> None:
    with _CACHE_LOCK:
        if owner_id is None:
            _CACHE.clear()
            return
        for key in [
            k
            for k in _CACHE
            if k[0] == owner_id and (account_id is None or k[1] == str(account_id or "default"))
        ]:
            _CACHE.pop(key, None)
    if store is not None and owner_id is not None:
        _delete_persisted_snapshots(store, owner_id, account_id=account_id)


def _store_of(repo):
    return getattr(repo, "store", repo)


def _category_meta(subdir: str | None = None) -> list[tuple[str, str, str]]:
    resolved_subdir = subdir if subdir is not None else native_drive_subdir()
    out: list[tuple[str, str, str]] = []
    for key, label, desc in _CATEGORY_META:
        if resolved_subdir != DEFAULT_NATIVE_DRIVE_SUBDIR and desc.startswith("native-comfy/"):
            desc = f"{resolved_subdir}/" + desc[len("native-comfy/"):]
        out.append((key, label, desc))
    return out


def _empty_categories(subdir: str | None = None) -> list[dict[str, Any]]:
    return [
        {"key": key, "label": label, "description": desc, "bytes": 0, "quota_bytes": 0, "count": 0}
        for key, label, desc in _category_meta(subdir)
    ]


def _empty_trash_summary() -> dict[str, Any]:
    return {
        "verified_cleanable_bytes": 0,
        "verified_cleanable_quota_bytes": 0,
        "verified_cleanable_count": 0,
        "restricted_bytes": 0,
        "restricted_quota_bytes": 0,
        "restricted_count": 0,
        "studio_visible_trash_bytes": 0,
        "studio_visible_trash_quota_bytes": 0,
        "unattributed_trash_bytes": None,
        "truncated": False,
    }


def _int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def _item_bytes(item: dict[str, Any]) -> tuple[int, int]:
    size = _int_or_none(item.get("size")) or 0
    quota_bytes = _int_or_none(item.get("quotaBytesUsed"))
    if quota_bytes is None:
        quota_bytes = size
    return size, quota_bytes


def _classify_path(
    rel_parts: tuple[str, ...],
    file_id: str,
    indexed_ids: set[str],
    *,
    native_subdir: str | None = None,
) -> str:
    if not rel_parts:
        return "studio_other"
    top = rel_parts[0]
    if top == "models":
        return "models_indexed" if file_id in indexed_ids else "models_other"
    resolved_subdir = native_subdir if native_subdir is not None else native_drive_subdir()
    if top == resolved_subdir:
        sub = rel_parts[1] if len(rel_parts) > 1 else ""
        if sub == "env-cache":
            return "native_env_cache"
        if sub in {"plugins", "custom_nodes"}:
            return "native_plugins"
        if sub == "output":
            # Covers both plaintext output/ and encrypted output/_enc/YYYY-MM/<uuid>.cgsenc
            return "native_outputs"
        if sub == "input":
            # Covers both plaintext input/ and encrypted input/_enc/<uuid>.cgsenc
            return "native_input"
        if sub == "_migration_staging":
            # Explicitly excluded from business categories and accounted separately (§4.2)
            return "_migration_staging"
        if sub in {"user", "warmup", "workflows-archived", "_enc", "_enc_workflows"}:
            # Covers user/default/workflows/, user/_enc_workflows/, user/_enc/,
            # warmup/_enc/, workflows-archived/_enc/, and managed workspace roots
            return "native_workspace"
        return "native_workspace"
    if top == "datasets":
        return "train_datasets"
    if top == "training-runs":
        return "train_runs"
    return "studio_other"


def _save_persisted_snapshot(repo, owner_id: str, account_id: str | None, payload: dict[str, Any]) -> None:
    store = _store_of(repo)
    if not hasattr(store, "get") or not hasattr(store, "create"):
        return
    key = snapshot_setting_key(owner_id, account_id)
    compact = dict(payload)
    compact["schema"] = SNAPSHOT_SCHEMA_VERSION

    # Keep persisted payload strictly below SNAPSHOT_MAX_BYTES (< 512 KB)
    details = compact.get("details")
    if isinstance(details, dict):
        encoded = json.dumps(compact, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > SNAPSHOT_MAX_BYTES:
            trimmed = {k: list(v[:120]) if isinstance(v, list) else v for k, v in details.items()}
            compact["details"] = trimmed
            compact["details_trimmed"] = True
            encoded = json.dumps(compact, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if len(encoded) > SNAPSHOT_MAX_BYTES:
                compact["details"] = {
                    k: list(v[:30]) if isinstance(v, list) else v for k, v in trimmed.items()
                }
                encoded = json.dumps(compact, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                if len(encoded) > SNAPSHOT_MAX_BYTES:
                    compact.pop("details", None)
                    compact["details_trimmed"] = True

    row_data = {"kind": "drive_usage_snapshot", "snapshot": compact}
    try:
        if store.get("settings", key, owner_id) is None:
            store.create("settings", owner_id, row_data, record_id=key)
        else:
            store.update("settings", key, row_data, owner_id)
    except Exception:
        pass


def load_persisted_drive_usage_snapshot(repo, owner_id: str, account_id: str | None) -> dict[str, Any] | None:
    store = _store_of(repo)
    if not hasattr(store, "get"):
        return None
    key = snapshot_setting_key(owner_id, account_id)
    try:
        row = store.get("settings", key, owner_id)
    except Exception:
        return None
    if not isinstance(row, dict):
        return None
    snap = row.get("snapshot")
    if not isinstance(snap, dict) or snap.get("schema") != SNAPSHOT_SCHEMA_VERSION:
        return None
    return snap


def _snapshot_summary_for_account(snap: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(snap, dict) or not snap.get("connected"):
        return None
    quota = snap.get("quota") if isinstance(snap.get("quota"), dict) else None
    limit = _int_or_none(quota.get("limit")) if quota else None
    usage = _int_or_none(quota.get("usage")) if quota else None
    usage_pct = round((usage / limit) * 100, 1) if (limit and limit > 0 and usage is not None) else None
    trash_summary = snap.get("trash_summary") if isinstance(snap.get("trash_summary"), dict) else {}
    return {
        "scanned_at": snap.get("scanned_at") or snap.get("cached_at"),
        "quota": quota,
        "usage_percent": usage_pct,
        "studio_total_bytes": int(snap.get("studio_total_bytes") or 0),
        "studio_total_quota_bytes": int(snap.get("studio_total_quota_bytes") or 0),
        "verified_cleanable_trash_bytes": int(trash_summary.get("verified_cleanable_bytes") or 0),
        "verified_cleanable_trash_quota_bytes": int(trash_summary.get("verified_cleanable_quota_bytes") or 0),
        "verified_cleanable_trash_count": int(trash_summary.get("verified_cleanable_count") or 0),
        "truncated": bool(snap.get("truncated")),
    }


def resolve_owner_drive_account(repo, owner_id: str, preferred_account_id: str | None = None) -> tuple[str | None, str | None]:
    """Resolve the Drive storage account id and alias for legacy/default read-only Drive browsing."""
    accounts = AccountService(repo, owner_id)
    candidates: list[str] = []
    if preferred_account_id:
        candidates.append(preferred_account_id)
    lib = ModelLibrary(repo, owner_id)
    try:
        saved = lib.storage_settings().get("account_id")
        if saved:
            candidates.append(saved)
    finally:
        lib.close()

    from . import native

    lease = native.active_lease(repo, owner_id)
    if lease:
        lease_acc = native.resolve_lease_drive_account_id(repo, owner_id, lease=lease)
        if lease_acc:
            candidates.append(lease_acc)

    account_list = accounts.list()
    by_id = {row["account_id"]: row for row in account_list}

    for candidate in candidates:
        resolved = accounts.resolve_drive_account_id(candidate)
        if not resolved:
            continue
        row = by_id.get(resolved)
        if row:
            drive = (row.get("authorization") or {}).get("drive", {})
            if drive.get("auth_state") in {"reauth_required", "client_misconfigured"}:
                code = "OAUTH_CLIENT_MISCONFIGURED" if drive["auth_state"] == "client_misconfigured" else "DRIVE_ACCOUNT_REAUTH_REQUIRED"
                raise account_error(code)
            if drive.get("connected") and not row.get("archived") and row.get("enabled") is not False:
                return resolved, row.get("alias") or resolved

    connected = [
        row for row in account_list
        if row.get("enabled", True) is not False
        and not row.get("archived")
        and (row.get("authorization") or {}).get("drive", {}).get("connected")
    ]
    if connected:
        resolved = accounts.resolve_drive_account_id(connected[0]["account_id"])
        row = by_id.get(resolved or "", connected[0])
        return row["account_id"], row.get("alias") or row["account_id"]

    # Legacy single-account fallback (without explicit account rows)
    from .google import GoogleService

    if GoogleService(repo, owner_id).status().get("drive", {}).get("connected"):
        return None, "默认 Drive 账号"
    return None, None


def resolve_explicit_drive_account(
    repo,
    owner_id: str,
    account_id: str | None = None,
) -> tuple[str | None, str | None, dict[str, Any]]:
    """Strictly resolve a Drive storage account for governance operations.

    When ``account_id`` is explicitly provided, NEVER fall back to another account in the pool:
    disabled, archived, missing, or unauthenticated accounts must fail explicitly with 409/422.
    """
    accounts = AccountService(repo, owner_id)
    credentials = repo.list("credentials", owner_id)

    if account_id is not None and str(account_id).strip():
        requested_id = str(account_id).strip()
        raw_row = repo.get("accounts", requested_id, owner_id)
        if raw_row is None:
            # Allow explicit legacy "default" only if no multi-account rows exist and legacy Drive is connected.
            if requested_id == "default" and not repo.list("accounts", owner_id):
                from .google import GoogleService

                status = GoogleService(repo, owner_id).status().get("drive") or {}
                if status.get("connected") and status.get("auth_state") not in {"reauth_required", "client_misconfigured"}:
                    return None, "默认 Drive 账号", {"requested_account_id": requested_id, "legacy_default": True}
                if status.get("auth_state") == "client_misconfigured":
                    raise account_error("OAUTH_CLIENT_MISCONFIGURED")
                if status.get("auth_state") == "reauth_required":
                    raise account_error("DRIVE_ACCOUNT_REAUTH_REQUIRED")
                raise account_error("DRIVE_ACCOUNT_NOT_CONNECTED")
            raise APIError("DRIVE_ACCOUNT_NOT_FOUND", "指定的 Google Drive 账号不存在", 422)

        if raw_row.get("archived"):
            raise account_error("ACCOUNT_ARCHIVED")
        if raw_row.get("enabled") is False or raw_row.get("disabled"):
            raise account_error("ACCOUNT_DISABLED")

        delegated = raw_row.get("drive_account_id")
        if isinstance(delegated, str) and delegated.strip() and delegated.strip() != requested_id:
            target_id = delegated.strip()
            target_row = repo.get("accounts", target_id, owner_id)
            if target_row is None:
                raise APIError("DRIVE_ACCOUNT_NOT_FOUND", "所选账号绑定的共享 Drive 存储账号不存在", 409)
            cred = account_credential(target_row, "drive", credentials)
            usable, code = is_drive_account_usable(target_row, drive_credential=cred)
            if not usable:
                raise account_error(code)
            target_alias = str(target_row.get("alias") or target_id)
            return target_id, target_alias, {
                "requested_account_id": requested_id,
                "delegated_from": requested_id,
                "delegated_from_alias": str(raw_row.get("alias") or requested_id),
            }

        cred = account_credential(raw_row, "drive", credentials)
        usable, code = is_drive_account_usable(raw_row, drive_credential=cred)
        if not usable:
            raise account_error(code)
        return requested_id, str(raw_row.get("alias") or requested_id), {
            "requested_account_id": requested_id,
        }

    # No explicit account_id: choose recommended default display account (initial page load only)
    default_id, default_alias = _pick_recommended_drive_account(repo, owner_id, accounts=accounts, credentials=credentials)
    if default_id is None and default_alias is None:
        return None, None, {"connected": False}
    return default_id, default_alias, {"recommended": True}


def resolve_physical_drive_account(
    repo,
    owner_id: str,
    account_id: str | None,
) -> tuple[str, str, dict[str, Any]]:
    """Strictly resolve a physical Drive storage account using ONLY its own Drive credentials.

    Never follows ``drive_account_id`` delegation, never falls back to a recommended account,
    never accepts anonymous/legacy ``default`` slots, and never borrows unscoped legacy credentials.
    """
    owner = str(owner_id or "").strip()
    if not owner:
        raise APIError("VALIDATION_ERROR", "owner_id 不能为空", 422)
    if not isinstance(account_id, str) or not account_id.strip():
        raise APIError("DRIVE_ACCOUNT_REQUIRED", "必须明确指定物理 Google Drive 账号 ID", 422)
    requested_id = account_id.strip()
    if requested_id == "default":
        raise APIError("DRIVE_ACCOUNT_NOT_FOUND", "物理 Drive 访问禁止使用匿名 default 槽位，请指定具体账号 ID", 422)

    raw_row = repo.get("accounts", requested_id, owner)
    if raw_row is None:
        raise APIError("DRIVE_ACCOUNT_NOT_FOUND", "指定的物理 Google Drive 账号不存在或不属于当前用户", 422)

    if raw_row.get("archived"):
        raise account_error("ACCOUNT_ARCHIVED")
    if raw_row.get("enabled") is False or raw_row.get("disabled"):
        raise account_error("ACCOUNT_DISABLED")

    credentials = repo.list("credentials", owner)
    own_cred = next(
        (
            row
            for row in credentials
            if row.get("purpose") == "drive"
            and row.get("provider", "google") == "google"
            and not row.get("revoked")
            and row.get("account_id") == requested_id
        ),
        None,
    )
    state, subreason = credential_state("drive", own_cred)
    if state != "healthy":
        code = {
            "client_misconfigured": "OAUTH_CLIENT_MISCONFIGURED",
            "reauth_required": "DRIVE_ACCOUNT_REAUTH_REQUIRED",
        }.get(state, "DRIVE_ACCOUNT_NOT_CONNECTED")
        raise account_error(code)

    delegated = raw_row.get("drive_account_id")
    delegated_to = (
        delegated.strip()
        if isinstance(delegated, str) and delegated.strip() and delegated.strip() != requested_id
        else None
    )
    oauth_config_id = str(
        (own_cred or {}).get("oauth_config_id")
        or (own_cred or {}).get("client_id")
        or "default"
    ).strip()
    alias = str(raw_row.get("alias") or requested_id)
    return requested_id, alias, {
        "physical_account_id": requested_id,
        "requested_account_id": requested_id,
        "delegated_to": delegated_to,
        "credential_id": (own_cred or {}).get("id"),
        "oauth_config_id": oauth_config_id,
        "auth_state": state,
        "auth_subreason": subreason,
    }


def _pick_recommended_drive_account(
    repo,
    owner_id: str,
    *,
    accounts: AccountService | None = None,
    credentials: list[dict[str, Any]] | None = None,
) -> tuple[str | None, str | None]:
    svc = accounts or AccountService(repo, owner_id)
    creds = credentials if credentials is not None else repo.list("credentials", owner_id)
    candidates: list[str] = []

    lib = ModelLibrary(repo, owner_id)
    try:
        saved = lib.storage_settings().get("account_id")
        if saved:
            candidates.append(str(saved))
    finally:
        lib.close()

    from . import native

    lease = native.active_lease(repo, owner_id)
    if lease:
        lease_acc = native.resolve_lease_drive_account_id(repo, owner_id, lease=lease)
        if lease_acc:
            candidates.append(str(lease_acc))

    raw_accounts = repo.list("accounts", owner_id)
    by_id = {str(row.get("account_id") or row.get("id")): row for row in raw_accounts}

    def _usable_target(cid: str) -> tuple[str, str] | None:
        resolved = svc.resolve_drive_account_id(cid)
        if not resolved:
            return None
        row = by_id.get(resolved)
        if not row:
            return None
        cred = account_credential(row, "drive", creds)
        usable, _ = is_drive_account_usable(row, drive_credential=cred)
        if not usable:
            return None
        return resolved, str(row.get("alias") or resolved)

    for cid in candidates:
        hit = _usable_target(cid)
        if hit is not None:
            return hit

    for row in raw_accounts:
        aid = str(row.get("account_id") or row.get("id") or "")
        if not aid:
            continue
        hit = _usable_target(aid)
        if hit is not None:
            return hit

    if not raw_accounts:
        from .google import GoogleService

        status = GoogleService(repo, owner_id).status().get("drive") or {}
        if status.get("connected") and status.get("auth_state") not in {"reauth_required", "client_misconfigured"}:
            return None, "默认 Drive 账号"
    return None, None


def list_drive_storage_accounts(repo, owner_id: str) -> dict[str, Any]:
    """List independent Drive storage accounts with health state, defaults, and persisted snapshot summaries."""
    svc = AccountService(repo, owner_id)
    all_public = svc.list()
    raw_rows = {str(r.get("account_id") or r.get("id")): r for r in repo.list("accounts", owner_id)}
    credentials = repo.list("credentials", owner_id)

    lib = ModelLibrary(repo, owner_id)
    try:
        default_ml_account = lib.storage_settings().get("account_id")
    finally:
        lib.close()
    default_ml_resolved = svc.resolve_drive_account_id(default_ml_account) if default_ml_account else None

    recommended_id, recommended_alias = _pick_recommended_drive_account(
        repo, owner_id, accounts=svc, credentials=credentials
    )

    # Group dependents by resolved storage account
    dependents_map: dict[str, list[dict[str, str]]] = defaultdict(list)
    independent_ids: list[str] = []
    seen: set[str] = set()

    for row in all_public:
        aid = str(row.get("account_id") or "")
        if not aid or row.get("archived"):
            continue
        delegated = row.get("drive_account_id")
        if isinstance(delegated, str) and delegated.strip() and delegated.strip() != aid:
            dependents_map[delegated.strip()].append({"account_id": aid, "alias": str(row.get("alias") or aid)})
            continue
        if aid not in seen:
            seen.add(aid)
            independent_ids.append(aid)

    by_id = {str(r.get("account_id") or ""): r for r in all_public}
    items: list[dict[str, Any]] = []
    for aid in independent_ids:
        row = by_id.get(aid)
        if not row:
            continue
        raw_row = raw_rows.get(aid) or row
        cred = account_credential(raw_row, "drive", credentials)
        usable, unusable_code = is_drive_account_usable(raw_row, drive_credential=cred)
        drive_auth = (row.get("authorization") or {}).get("drive") or {}
        snap = load_persisted_drive_usage_snapshot(repo, owner_id, aid)
        items.append(
            {
                "account_id": aid,
                "alias": str(row.get("alias") or aid),
                "enabled": row.get("enabled", True) is not False,
                "archived": bool(row.get("archived")),
                "connected": bool(drive_auth.get("connected")),
                "usable": usable,
                "unusable_code": unusable_code,
                "auth_state": drive_auth.get("auth_state") or ("healthy" if drive_auth.get("connected") else "not_connected"),
                "auth_subreason": drive_auth.get("auth_subreason"),
                "is_default_model_library": bool(default_ml_resolved and default_ml_resolved == aid),
                "is_recommended": bool(recommended_id and recommended_id == aid),
                "dependents": dependents_map.get(aid, []),
                "snapshot": _snapshot_summary_for_account(snap),
            }
        )

    # Legacy single-account fallback when no explicit account rows exist
    if not items and not raw_rows:
        from .google import GoogleService

        status = GoogleService(repo, owner_id).status().get("drive") or {}
        if status.get("connected"):
            snap = load_persisted_drive_usage_snapshot(repo, owner_id, None)
            auth_state = status.get("auth_state") or "healthy"
            usable = auth_state not in {"reauth_required", "client_misconfigured"}
            items.append(
                {
                    "account_id": "default",
                    "alias": "默认 Drive 账号",
                    "enabled": True,
                    "archived": False,
                    "connected": True,
                    "usable": usable,
                    "unusable_code": None if usable else (
                        "OAUTH_CLIENT_MISCONFIGURED" if auth_state == "client_misconfigured" else "DRIVE_ACCOUNT_REAUTH_REQUIRED"
                    ),
                    "auth_state": auth_state,
                    "auth_subreason": status.get("auth_subreason"),
                    "is_default_model_library": True,
                    "is_recommended": True,
                    "dependents": [],
                    "snapshot": _snapshot_summary_for_account(snap),
                    "legacy_default": True,
                }
            )

    # Quota alerts across persisted snapshots (zero remote API calls)
    quota_alerts: list[dict[str, Any]] = []
    for item in items:
        if item.get("archived") or not item.get("enabled"):
            continue
        snap_sum = item.get("snapshot")
        if not isinstance(snap_sum, dict):
            continue
        pct = snap_sum.get("usage_percent")
        if isinstance(pct, (int, float)) and pct >= 85.0:
            quota = snap_sum.get("quota") or {}
            quota_alerts.append(
                {
                    "account_id": item["account_id"],
                    "alias": item["alias"],
                    "usage_percent": pct,
                    "level": "danger" if pct >= 95.0 else "warning",
                    "usage": quota.get("usage"),
                    "limit": quota.get("limit"),
                    "usage_in_drive_trash": quota.get("usage_in_drive_trash"),
                    "verified_cleanable_trash_bytes": snap_sum.get("verified_cleanable_trash_bytes", 0),
                    "scanned_at": snap_sum.get("scanned_at"),
                }
            )
    quota_alerts.sort(key=lambda a: -float(a.get("usage_percent") or 0))

    return {
        "accounts": items,
        "recommended_account_id": recommended_id or ("default" if items and items[0].get("legacy_default") else None),
        "recommended_account_alias": recommended_alias,
        "quota_alerts": quota_alerts,
    }


def _fetch_quota(drive: DriveStorage) -> dict[str, int | None] | None:
    try:
        response = drive._request(
            "GET",
            drive.base_url + "/about",
            params={"fields": "storageQuota"},
        )
        if response.status_code < 200 or response.status_code >= 300:
            return None
        payload = drive._json(response)
        raw = payload.get("storageQuota")
        if not isinstance(raw, dict):
            return None
        return {
            "limit": _int_or_none(raw.get("limit")),
            "usage": _int_or_none(raw.get("usage")),
            "usage_in_drive": _int_or_none(raw.get("usageInDrive")),
            "usage_in_drive_trash": _int_or_none(raw.get("usageInDriveTrash")),
        }
    except (DriveError, GoogleError):
        return None


def _find_owner_folder_readonly(drive: DriveStorage, owner_id: str) -> str | None:
    root_id = None
    for row in drive._repo_files():
        if row.get("kind") == "drive_root" and drive._account_matches(row):
            remote_id = row.get("remote_id") or row.get("root_id")
            if isinstance(remote_id, str) and remote_id:
                root_id = remote_id
                break
    if not root_id:
        root_id = drive._find_folder("AI-Studio", "root")
    if not root_id:
        return None
    return drive._find_folder(owner_id, root_id)


def _bulk_list_entries(
    drive: DriveStorage,
    *,
    query: str,
    fields: str,
    action_label: str,
    max_pages: int = MAX_BULK_PAGES,
) -> tuple[list[dict[str, Any]], bool]:
    entries: list[dict[str, Any]] = []
    page_token: str | None = None
    pages = 0
    truncated = False
    while True:
        if pages >= max_pages:
            truncated = True
            break
        params: dict[str, str] = {
            "q": query,
            "pageSize": "1000",
            "fields": fields,
        }
        if page_token:
            params["pageToken"] = page_token
        response = drive._request("GET", drive.base_url + "/files", params=params)
        payload = drive._ensure_ok(response, action_label)
        truncated = truncated or payload.get("incompleteSearch") is True
        pages += 1
        for item in payload.get("files") or []:
            if isinstance(item, dict) and item.get("id"):
                entries.append(item)
        page_token = payload.get("nextPageToken")
        if not page_token:
            break
    return entries, truncated


def _bulk_list_app_entries(drive: DriveStorage) -> tuple[dict[str, list[dict[str, Any]]], bool]:
    """Fetch all active app-visible Drive entries in bulk (drive.file scope keeps this tiny and fast)."""
    entries, truncated = _bulk_list_entries(
        drive,
        query="trashed = false",
        fields=_ACTIVE_FILE_FIELDS,
        action_label="空间统计批量读取",
    )
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in entries:
        parents = item.get("parents")
        if isinstance(parents, list):
            for parent_id in parents:
                if isinstance(parent_id, str) and parent_id:
                    children[parent_id].append(item)
    return children, truncated


def _collect_historical_studio_ids(repo, owner_id: str, indexed_model_ids: set[str]) -> set[str]:
    """Collect local DB evidence of Drive file IDs belonging to this owner's Studio records."""
    known = set(indexed_model_ids)
    try:
        for row in repo.list("files", owner_id):
            for field in ("remote_id", "file_id", "drive_file_id"):
                val = row.get(field)
                if isinstance(val, str) and val:
                    known.add(val)
    except Exception:
        pass
    store = _store_of(repo)
    if hasattr(store, "list"):
        try:
            for row in store.list("settings", owner_id):
                rid = str(row.get("id") or "")
                if rid.startswith("native-output-favorites:") or rid.startswith("native-output-imgbed:"):
                    for field in ("ids", "favorites", "items", "records"):
                        val = row.get(field)
                        if isinstance(val, dict):
                            known.update(str(k) for k in val.keys() if k)
                        elif isinstance(val, list):
                            known.update(str(k) for k in val if isinstance(k, str) and k)
        except Exception:
            pass
    if hasattr(store, "MODELS") and "native_offloaded_outputs" in getattr(store, "MODELS", {}):
        try:
            for row in store.list("native_offloaded_outputs", owner_id):
                fid = row.get("file_id")
                if isinstance(fid, str) and fid:
                    known.add(fid)
        except Exception:
            pass
    if hasattr(store, "Session") and hasattr(store, "db_lock"):
        try:
            from sqlalchemy import select

            from app.db import (
                DriveAccountMigrationItemRow,
                DriveEncryptionItemRow,
                DriveEncryptionJobRow,
                DriveWorkspaceEntryRow,
            )

            with store.db_lock(), store.Session() as session:
                for ws_row in session.scalars(
                    select(DriveWorkspaceEntryRow).where(DriveWorkspaceEntryRow.owner_id == owner_id)
                ).all():
                    if ws_row.file_id:
                        known.add(str(ws_row.file_id))
                    if ws_row.supersedes_file_id:
                        known.add(str(ws_row.supersedes_file_id))
                for acct_item in session.scalars(
                    select(DriveAccountMigrationItemRow).where(
                        DriveAccountMigrationItemRow.owner_id == owner_id
                    )
                ).all():
                    if acct_item.old_file_id:
                        known.add(str(acct_item.old_file_id))
                    if acct_item.new_file_id:
                        known.add(str(acct_item.new_file_id))
                job_ids = list(
                    session.scalars(
                        select(DriveEncryptionJobRow.id).where(DriveEncryptionJobRow.owner_id == owner_id)
                    ).all()
                )
                if job_ids:
                    for item_row in session.scalars(
                        select(DriveEncryptionItemRow).where(DriveEncryptionItemRow.job_id.in_(job_ids))
                    ).all():
                        if item_row.old_file_id:
                            known.add(str(item_row.old_file_id))
                        if item_row.new_file_id:
                            known.add(str(item_row.new_file_id))
        except Exception:
            pass
    return known


def _analyze_trash_entries(
    trashed_entries: list[dict[str, Any]],
    *,
    owner_folder: str | None,
    active_folder_paths: dict[str, tuple[str, ...]],
    historical_ids: set[str],
    quota: dict[str, int | None] | None,
    trash_truncated: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Classify trashed Drive items into verified cleanable ordinary files vs restricted items."""
    trashed_folder_by_id: dict[str, dict[str, Any]] = {
        str(item["id"]): item
        for item in trashed_entries
        if str(item.get("mimeType") or "") == FOLDER_MIME and item.get("id")
    }

    # Resolve parent chain upward to owner_folder (cycle-safe)
    resolved_folder_paths: dict[str, tuple[str, ...] | None] = dict(active_folder_paths)

    def _trace_folder_path(folder_id: str, visiting: set[str]) -> tuple[str, ...] | None:
        if folder_id in resolved_folder_paths:
            return resolved_folder_paths[folder_id]
        if not owner_folder or folder_id in visiting:
            return None
        folder_item = trashed_folder_by_id.get(folder_id)
        if not folder_item:
            resolved_folder_paths[folder_id] = None
            return None
        visiting.add(folder_id)
        folder_name = str(folder_item.get("name") or folder_id)
        for parent_id in folder_item.get("parents") or []:
            if not isinstance(parent_id, str) or not parent_id:
                continue
            parent_path = _trace_folder_path(parent_id, visiting)
            if parent_path is not None:
                full = (*parent_path, folder_name)
                resolved_folder_paths[folder_id] = full
                return full
        resolved_folder_paths[folder_id] = None
        return None

    cleanable: list[dict[str, Any]] = []
    restricted: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for item in trashed_entries:
        fid = str(item.get("id") or "")
        if not fid or fid in seen_ids:
            continue
        seen_ids.add(fid)

        name = str(item.get("name") or fid)
        mime = str(item.get("mimeType") or "")
        size, quota_bytes = _item_bytes(item)
        parents = [p for p in (item.get("parents") or []) if isinstance(p, str) and p]
        trashed_at = item.get("trashedTime") if isinstance(item.get("trashedTime"), str) and item.get("trashedTime") else None
        modified_at = item.get("modifiedTime") if isinstance(item.get("modifiedTime"), str) and item.get("modifiedTime") else None
        display_time = trashed_at or modified_at
        display_time_source = "trashed_at" if trashed_at else "modified_at"

        explicitly_trashed = item.get("explicitlyTrashed") is True
        owned_by_me = item.get("ownedByMe") is True
        caps = item.get("capabilities") if isinstance(item.get("capabilities"), dict) else {}
        can_delete = caps.get("canDelete") is True
        can_untrash = caps.get("canUntrash") is True

        # Check ownership proof via parent chain or historical Studio index
        matched_rel_parent: tuple[str, ...] | None = None
        for pid in parents:
            p_path = _trace_folder_path(pid, set())
            if p_path is not None:
                matched_rel_parent = p_path
                break
        proven_by_parent = matched_rel_parent is not None
        proven_by_index = fid in historical_ids
        proven_owner = proven_by_parent or proven_by_index
        rel_path = "/".join((*matched_rel_parent, name)) if matched_rel_parent is not None else name

        record = {
            "id": fid,
            "name": name,
            "path": rel_path,
            "mime": mime,
            "size": size,
            "quota_bytes": quota_bytes,
            "parents": parents,
            "trashed_at": trashed_at,
            "modified_at": modified_at,
            "display_time": display_time,
            "display_time_source": display_time_source,
            "explicitly_trashed": explicitly_trashed,
            "owned_by_me": owned_by_me,
            "can_delete": can_delete,
            "can_untrash": can_untrash,
            "proven_via": "parent_chain" if proven_by_parent else ("studio_index" if proven_by_index else "none"),
        }

        restricted_code: str | None = None
        restricted_reason: str | None = None
        if mime == FOLDER_MIME:
            restricted_code = "folder"
            restricted_reason = "文件夹：为防误删后代内容，请前往 Google Drive 网页处理"
        elif mime == SHORTCUT_MIME or mime.startswith("application/vnd.google-apps."):
            restricted_code = "google_apps_item"
            restricted_reason = "Google 快捷方式或文档项，不支持自动批量清空"
        elif not proven_owner:
            restricted_code = "unproven_ownership"
            restricted_reason = "无法证明归属于当前 AI-Studio/<owner>/ 目录，已禁止自动清空"
        elif not explicitly_trashed:
            restricted_code = "implicitly_trashed"
            restricted_reason = "随上级目录隐式移入回收站，请前往 Google Drive 网页处理"
        elif not owned_by_me:
            restricted_code = "not_owned_by_me"
            restricted_reason = "非当前账号所有文件，无法清空"
        elif not can_delete:
            restricted_code = "cannot_delete"
            restricted_reason = "当前账号缺少永久删除权限"

        if restricted_code is None:
            cleanable.append(record)
        else:
            restricted.append(
                {
                    **record,
                    "restricted_code": restricted_code,
                    "restricted_reason": restricted_reason,
                }
            )

    cleanable.sort(key=lambda r: (str(r.get("display_time") or ""), int(r.get("quota_bytes") or 0)), reverse=True)
    restricted.sort(key=lambda r: (str(r.get("display_time") or ""), int(r.get("quota_bytes") or 0)), reverse=True)

    cleanable_bytes = sum(int(r["size"]) for r in cleanable)
    cleanable_quota_bytes = sum(int(r["quota_bytes"]) for r in cleanable)
    restricted_bytes = sum(int(r["size"]) for r in restricted)
    restricted_quota_bytes = sum(int(r["quota_bytes"]) for r in restricted)
    visible_trash_bytes = cleanable_bytes + restricted_bytes
    visible_trash_quota_bytes = cleanable_quota_bytes + restricted_quota_bytes

    quota_trash = quota.get("usage_in_drive_trash") if isinstance(quota, dict) else None
    unattributed_trash_bytes = (
        max(0, int(quota_trash) - visible_trash_quota_bytes) if quota_trash is not None else None
    )

    summary = {
        "verified_cleanable_bytes": cleanable_bytes,
        "verified_cleanable_quota_bytes": cleanable_quota_bytes,
        "verified_cleanable_count": len(cleanable),
        "restricted_bytes": restricted_bytes,
        "restricted_quota_bytes": restricted_quota_bytes,
        "restricted_count": len(restricted),
        "studio_visible_trash_bytes": visible_trash_bytes,
        "studio_visible_trash_quota_bytes": visible_trash_quota_bytes,
        "unattributed_trash_bytes": unattributed_trash_bytes,
        "truncated": trash_truncated,
    }
    return summary, cleanable, restricted


def _build_diagnostics(
    *,
    categories: list[dict[str, Any]],
    trash_summary: dict[str, Any],
    migration_staging: dict[str, int] | None = None,
) -> dict[str, Any]:
    by_key = {cat["key"]: cat for cat in categories}
    env_cache = by_key.get("native_env_cache") or {}
    plugins = by_key.get("native_plugins") or {}
    models_other = by_key.get("models_other") or {}
    native_input = by_key.get("native_input") or {}
    studio_other = by_key.get("studio_other") or {}
    native_outputs = by_key.get("native_outputs") or {}
    mig_stg = migration_staging or {}
    return {
        "cleanable_trash_bytes": int(trash_summary.get("verified_cleanable_bytes") or 0),
        "cleanable_trash_quota_bytes": int(trash_summary.get("verified_cleanable_quota_bytes") or 0),
        "cleanable_trash_count": int(trash_summary.get("verified_cleanable_count") or 0),
        "models_other_bytes": int(models_other.get("bytes") or 0),
        "models_other_count": int(models_other.get("count") or 0),
        "native_outputs_bytes": int(native_outputs.get("bytes") or 0),
        "native_outputs_count": int(native_outputs.get("count") or 0),
        "native_input_bytes": int(native_input.get("bytes") or 0),
        "native_input_count": int(native_input.get("count") or 0),
        "env_and_plugins_bytes": int(env_cache.get("bytes") or 0) + int(plugins.get("bytes") or 0),
        "env_and_plugins_count": int(env_cache.get("count") or 0) + int(plugins.get("count") or 0),
        "studio_other_bytes": int(studio_other.get("bytes") or 0),
        "studio_other_count": int(studio_other.get("count") or 0),
        "migration_staging_bytes": int(mig_stg.get("bytes") or 0),
        "migration_staging_count": int(mig_stg.get("count") or 0),
    }


def collect_drive_usage(
    repo,
    owner_id: str,
    *,
    force_refresh: bool = False,
    drive: DriveStorage | None = None,
    account_id: str | None = None,
    strict_account: bool = False,
    cached_only: bool = False,
) -> dict[str, Any]:
    """Return read-only Drive quota, 9-bucket dual-metered breakdown, and verified Studio trash."""
    resolved_account_id: str | None
    account_alias: str | None
    account_meta: dict[str, Any] = {}

    if drive is not None:
        resolved_account_id = drive.account_id
        account_alias = resolved_account_id or "默认 Drive 账号"
    elif strict_account or (account_id is not None and str(account_id).strip()):
        resolved_account_id, account_alias, account_meta = resolve_explicit_drive_account(
            repo, owner_id, account_id
        )
        if resolved_account_id is None and account_alias is None:
            return {
                "schema": SNAPSHOT_SCHEMA_VERSION,
                "connected": False,
                "account_id": None,
                "account_alias": None,
                "owner_folder_id": None,
                "cached_at": time.time(),
                "scanned_at": None,
                "from_cache": False,
                "quota": None,
                "studio_total_bytes": 0,
                "studio_total_quota_bytes": 0,
                "studio_file_count": 0,
                "unclassified_usage_bytes": None,
                "other_google_services_bytes": None,
                "truncated": False,
                "active_truncated": False,
                "trash_truncated": False,
                "categories": _empty_categories(),
                "trash_summary": _empty_trash_summary(),
                "diagnostics": _build_diagnostics(categories=_empty_categories(), trash_summary=_empty_trash_summary()),
                "details": {
                    "models_other": [],
                    "native_input": [],
                    "studio_other": [],
                    "trash_cleanable": [],
                    "trash_restricted": [],
                },
                "message": "尚未连接 Google Drive 账号，请先在「设置 → 账号与授权」中完成授权。",
            }
    else:
        resolved_account_id, account_alias = resolve_owner_drive_account(repo, owner_id)
        if resolved_account_id is None and account_alias is None:
            return {
                "schema": SNAPSHOT_SCHEMA_VERSION,
                "connected": False,
                "account_id": None,
                "account_alias": None,
                "owner_folder_id": None,
                "cached_at": time.time(),
                "scanned_at": None,
                "from_cache": False,
                "quota": None,
                "studio_total_bytes": 0,
                "studio_total_quota_bytes": 0,
                "studio_file_count": 0,
                "unclassified_usage_bytes": None,
                "other_google_services_bytes": None,
                "truncated": False,
                "active_truncated": False,
                "trash_truncated": False,
                "categories": _empty_categories(),
                "trash_summary": _empty_trash_summary(),
                "diagnostics": _build_diagnostics(categories=_empty_categories(), trash_summary=_empty_trash_summary()),
                "details": {
                    "models_other": [],
                    "native_input": [],
                    "studio_other": [],
                    "trash_cleanable": [],
                    "trash_restricted": [],
                },
                "message": "尚未连接 Google Drive 账号，请先在「设置」中完成授权。",
            }

    resolved_subdir = native_drive_subdir()
    cache_key = (owner_id, str(resolved_account_id or "default"), resolved_subdir)
    now = time.time()
    if not force_refresh and drive is None:
        with _CACHE_LOCK:
            cached = _CACHE.get(cache_key)
            if cached and (cached_only or now - cached[0] < CACHE_TTL_SECONDS):
                return {**cached[1], "from_cache": True}
        persisted = load_persisted_drive_usage_snapshot(repo, owner_id, resolved_account_id)
        if persisted is not None:
            persisted_ts = float(persisted.get("scanned_at") or persisted.get("cached_at") or 0)
            if cached_only or (now - persisted_ts) < CACHE_TTL_SECONDS:
                with _CACHE_LOCK:
                    _CACHE[cache_key] = (persisted_ts or now, persisted)
                return {**persisted, "from_cache": True}
        if cached_only:
            return {
                "schema": SNAPSHOT_SCHEMA_VERSION,
                "connected": True,
                "account_id": resolved_account_id,
                "account_alias": account_alias,
                "owner_folder_id": None,
                "cached_at": None,
                "scanned_at": None,
                "from_cache": True,
                "snapshot_missing": True,
                "quota": None,
                "studio_total_bytes": 0,
                "studio_total_quota_bytes": 0,
                "studio_file_count": 0,
                "unclassified_usage_bytes": None,
                "other_google_services_bytes": None,
                "truncated": False,
                "active_truncated": False,
                "trash_truncated": False,
                "categories": _empty_categories(),
                "trash_summary": _empty_trash_summary(),
                "diagnostics": _build_diagnostics(categories=_empty_categories(), trash_summary=_empty_trash_summary()),
                "details": {
                    "models_other": [],
                    "native_input": [],
                    "studio_other": [],
                    "trash_cleanable": [],
                    "trash_restricted": [],
                },
            }

    lib = ModelLibrary(repo, owner_id)
    try:
        indexed_ids = {
            str(m["drive_file_id"])
            for m in lib.models()
            if m.get("drive_file_id")
        }
    finally:
        lib.close()

    historical_ids = _collect_historical_studio_ids(repo, owner_id, indexed_ids)

    storage = drive or DriveStorage(
        {"id": "drive-usage", "owner_id": owner_id},
        repo,
        account_id=resolved_account_id,
    )
    owns_storage = drive is None
    try:
        quota = _fetch_quota(storage)
        owner_folder = _find_owner_folder_readonly(storage, owner_id)
        totals: dict[str, dict[str, int]] = {
            key: {"bytes": 0, "quota_bytes": 0, "count": 0} for key, _, _ in _CATEGORY_META
        }
        migration_staging_totals = {"bytes": 0, "quota_bytes": 0, "count": 0}
        seen_files: set[str] = set()
        seen_folders: set[str] = set()
        active_folder_paths: dict[str, tuple[str, ...]] = {}
        active_truncated = False
        trash_truncated = False

        models_other_items: list[dict[str, Any]] = []
        native_input_items: list[dict[str, Any]] = []
        studio_other_items: list[dict[str, Any]] = []

        if owner_folder:
            active_folder_paths[owner_folder] = ()
            children_map, active_truncated = _bulk_list_app_entries(storage)
            queue: deque[tuple[str, tuple[str, ...]]] = deque([(owner_folder, ())])
            while queue:
                folder_id, prefix = queue.popleft()
                if folder_id in seen_folders:
                    continue
                seen_folders.add(folder_id)
                active_folder_paths[folder_id] = prefix
                for item in children_map.get(folder_id, ()):
                    fid = str(item.get("id") or "")
                    name = str(item.get("name") or "")
                    mime = str(item.get("mimeType") or "")
                    if not fid:
                        continue
                    if mime == FOLDER_MIME:
                        if prefix == ("models",) and name == "native-index":
                            continue
                        child_prefix = (*prefix, name)
                        active_folder_paths[fid] = child_prefix
                        queue.append((fid, child_prefix))
                        continue
                    if mime == SHORTCUT_MIME or mime.startswith("application/vnd.google-apps."):
                        continue
                    if fid in seen_files:
                        continue
                    seen_files.add(fid)
                    size, quota_bytes = _item_bytes(item)
                    rel_parts = (*prefix, name)
                    bucket = _classify_path(rel_parts, fid, indexed_ids, native_subdir=resolved_subdir)
                    if bucket == "_migration_staging":
                        migration_staging_totals["bytes"] += size
                        migration_staging_totals["quota_bytes"] += quota_bytes
                        migration_staging_totals["count"] += 1
                        continue
                    totals[bucket]["bytes"] += size
                    totals[bucket]["quota_bytes"] += quota_bytes
                    totals[bucket]["count"] += 1

                    if bucket in {"models_other", "native_input", "studio_other"}:
                        caps = item.get("capabilities") if isinstance(item.get("capabilities"), dict) else {}
                        app_props = item.get("appProperties") if isinstance(item.get("appProperties"), dict) else {}
                        is_enc_input = (
                            bucket == "native_input"
                            and (
                                (len(rel_parts) >= 3 and rel_parts[2] == "_enc")
                                or app_props.get("cgs_enc") == "1"
                                or name.lower().endswith(".cgsenc")
                            )
                        )
                        entry = {
                            "id": fid,
                            "name": name,
                            "path": "/".join(rel_parts),
                            "top_dir": rel_parts[0] if rel_parts else "",
                            "sub_dir": "/".join(rel_parts[:-1]),
                            "mime": mime,
                            "size": size,
                            "quota_bytes": quota_bytes,
                            "modified_at": item.get("modifiedTime"),
                            "owned_by_me": item.get("ownedByMe"),
                            "can_trash": caps.get("canTrash"),
                            "can_delete": caps.get("canDelete"),
                            **({"encrypted": True, "key_id": app_props.get("cgs_kid")} if is_enc_input else {}),
                        }
                        if bucket == "models_other":
                            models_other_items.append(entry)
                        elif bucket == "native_input":
                            native_input_items.append(entry)
                        else:
                            studio_other_items.append(entry)

        # Fetch and verify Studio trash entries (read-only)
        trashed_entries: list[dict[str, Any]] = []
        try:
            trashed_entries, trash_truncated = _bulk_list_entries(
                storage,
                query="trashed = true",
                fields=_TRASH_FILE_FIELDS,
                action_label="回收站统计读取",
            )
        except (DriveError, GoogleError):
            trashed_entries = []
            trash_truncated = False

        trash_summary, trash_cleanable, trash_restricted = _analyze_trash_entries(
            trashed_entries,
            owner_folder=owner_folder,
            active_folder_paths=active_folder_paths,
            historical_ids=historical_ids,
            quota=quota,
            trash_truncated=trash_truncated,
        )
        totals["studio_trash"]["bytes"] = trash_summary["verified_cleanable_bytes"]
        totals["studio_trash"]["quota_bytes"] = trash_summary["verified_cleanable_quota_bytes"]
        totals["studio_trash"]["count"] = trash_summary["verified_cleanable_count"]

        models_other_items.sort(key=lambda r: (-int(r["size"]), str(r.get("path") or "")))
        native_input_items.sort(key=lambda r: (-int(r["size"]), str(r.get("modified_at") or "")))
        studio_other_items.sort(key=lambda r: (-int(r["size"]), str(r.get("path") or "")))

        categories = [
            {
                "key": key,
                "label": label,
                "description": desc,
                "bytes": totals[key]["bytes"],
                "quota_bytes": totals[key]["quota_bytes"],
                "count": totals[key]["count"],
            }
            for key, label, desc in _category_meta(resolved_subdir)
        ]
        studio_total_bytes = sum(item["bytes"] for item in categories if item["key"] in _ACTIVE_CATEGORY_KEYS)
        studio_total_quota_bytes = sum(item["quota_bytes"] for item in categories if item["key"] in _ACTIVE_CATEGORY_KEYS)
        studio_file_count = sum(item["count"] for item in categories if item["key"] in _ACTIVE_CATEGORY_KEYS)

        unclassified_usage_bytes: int | None = None
        other_google_services_bytes: int | None = None
        if isinstance(quota, dict):
            if quota.get("usage") is not None:
                unclassified_usage_bytes = max(
                    0,
                    int(quota["usage"])
                    - studio_total_quota_bytes
                    - int(migration_staging_totals["quota_bytes"])
                    - int(trash_summary["verified_cleanable_quota_bytes"]),
                )
            if quota.get("usage") is not None and quota.get("usage_in_drive") is not None:
                other_google_services_bytes = max(0, int(quota["usage"]) - int(quota["usage_in_drive"]))

        truncated = active_truncated or trash_truncated
        scanned_at = time.time()
        result: dict[str, Any] = {
            "schema": SNAPSHOT_SCHEMA_VERSION,
            "connected": True,
            "account_id": resolved_account_id,
            "account_alias": account_alias,
            "owner_folder_id": owner_folder,
            "cached_at": scanned_at,
            "scanned_at": scanned_at,
            "from_cache": False,
            "quota": quota,
            "studio_total_bytes": studio_total_bytes,
            "studio_total_quota_bytes": studio_total_quota_bytes,
            "studio_file_count": studio_file_count,
            "migration_staging": migration_staging_totals,
            "unclassified_usage_bytes": unclassified_usage_bytes,
            "other_google_services_bytes": other_google_services_bytes,
            "truncated": truncated,
            "active_truncated": active_truncated,
            "trash_truncated": trash_truncated,
            "categories": categories,
            "trash_summary": trash_summary,
            "diagnostics": _build_diagnostics(
                categories=categories,
                trash_summary=trash_summary,
                migration_staging=migration_staging_totals,
            ),
            "details": {
                "models_other": models_other_items[:MAX_DETAIL_ITEMS_PER_BUCKET],
                "native_input": native_input_items[:MAX_DETAIL_ITEMS_PER_BUCKET],
                "studio_other": studio_other_items[:MAX_DETAIL_ITEMS_PER_BUCKET],
                "trash_cleanable": trash_cleanable[:MAX_DETAIL_ITEMS_PER_BUCKET],
                "trash_restricted": trash_restricted[:MAX_DETAIL_ITEMS_PER_BUCKET],
            },
        }
        if account_meta.get("delegated_from"):
            result["delegated_from"] = account_meta["delegated_from"]
            result["delegated_from_alias"] = account_meta.get("delegated_from_alias")
        if drive is None:
            with _CACHE_LOCK:
                _CACHE[cache_key] = (scanned_at, result)
            _save_persisted_snapshot(repo, owner_id, resolved_account_id, result)
        return result
    except (DriveError, GoogleError) as exc:
        if strict_account:
            raise
        return {
            "schema": SNAPSHOT_SCHEMA_VERSION,
            "connected": False,
            "account_id": resolved_account_id,
            "account_alias": account_alias,
            "owner_folder_id": None,
            "cached_at": time.time(),
            "scanned_at": None,
            "from_cache": False,
            "quota": None,
            "studio_total_bytes": 0,
            "studio_total_quota_bytes": 0,
            "studio_file_count": 0,
            "unclassified_usage_bytes": None,
            "other_google_services_bytes": None,
            "truncated": False,
            "active_truncated": False,
            "trash_truncated": False,
            "categories": _empty_categories(),
            "trash_summary": _empty_trash_summary(),
            "diagnostics": _build_diagnostics(categories=_empty_categories(), trash_summary=_empty_trash_summary()),
            "details": {
                "models_other": [],
                "native_input": [],
                "studio_other": [],
                "trash_cleanable": [],
                "trash_restricted": [],
            },
            "message": str(exc)[:200],
        }
    finally:
        if owns_storage and storage._owns_client:
            storage.client.close()
