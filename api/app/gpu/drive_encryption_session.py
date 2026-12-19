"""Control-plane Drive encryption session admission, policy freezing, and minimal key selection.

Specification: ``docs/specs/DRIVE_CLIENT_SIDE_ENCRYPTION.md`` (§2.2, §4.2, §5.2).
Implementation plan: Phase 3 — Commit 3a.

Design & security invariants:
- Zero FastAPI dependencies so workers, schedulers, MCP executors, and admission routes share
  the exact same fail-closed policy without pulling web frameworks.
- Strictly scoped by ``(owner_id, drive_account_id, native_drive_subdir)``; never searches keys
  across users, Drive accounts, or Canary subdirectories.
- Minimal key subset (§4.2):
  * Active key (only when encryption is enabled or remaining recoverable ciphertexts exist and a
    confirmed active key is configured for re-encrypting edits).
  * Historical decryption keys strictly discovered from authenticated container headers (or
    version-bound verified cache) in Colab-recoverable managed directories:
      - ``user/_enc_workflows`` (``workflow``)
      - ``warmup/_enc`` (``warmup``)
      - ``user/_enc`` (``user``)
      - ``input/_enc`` (``input``) — skipped entirely when ``enabled=True`` and
        ``input_sync_policy="ephemeral"``.
  * NEVER delivers keys used solely by historical ``output/_enc/`` or ``workflows-archived/_enc/``.
  * NEVER accepts client-submitted key IDs as authority for key selection.
- Fail-closed:
  * Blocks ``external_adopted`` runtimes and ``execute_code``-only backends whenever key delivery
    is required or encryption is enabled.
  * Blocks session start when vault is missing/corrupt/insecure, active key is unconfirmed, an
    encryption migration job is active, pagination is truncated, or any recoverable encrypted file
    is missing its key or fails header authentication.
  * Raw master keys are NEVER placed into ``SessionEncryptionPolicy``, ``native_secrets``,
    ``payload.json``, bootstrap code, URLs, logs, or exception messages.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select

from ..db import DriveEncryptionJobRow, DriveWorkspaceEntryRow
from ..errors import APIError
from . import drive_encryption_config
from .drive import FOLDER_MIME
from .drive_crypto import encode_key_b64url
from .drive_encrypted_reader import (
    STATUS_LEGACY_X25519,
    STATUS_MISSING_KEY,
    STATUS_OK,
    STATUS_VAULT_ERROR,
    DriveEncryptedReader,
    HeaderReadResult,
    RemoteObjectMeta,
    is_encrypted_drive_candidate,
)
from .drive_encryption_config import (
    ACTIVE_ENCRYPTION_JOB_STATES,
    INPUT_SYNC_POLICY_ENCRYPTED,
    INPUT_SYNC_POLICY_EPHEMERAL,
    load_encryption_config,
)
from .drive_vault import (
    DriveVaultError,
    DriveVaultStore,
    VaultCorruptError,
    VaultMissingError,
    VaultScope,
    VaultScopeMismatchError,
    VaultSecurityError,
)
from .native_drive_scope import (
    assert_drive_account_matches,
    native_drive_subdir,
    normalize_drive_account_scope,
)

log = logging.getLogger("studio.drive_encryption.session")

DRIVE_ENCRYPTION_PROTOCOL_VERSION = 1
KEY_BUNDLE_FORMAT = "CGS-SESSION-KEYS-V1"
MAX_SCAN_PAGES = 100
MAX_SCAN_DEPTH = 16
MAX_KEY_BUNDLE_BYTES = 56 * 1024  # Safely below Linux 64 KiB pipe atomic/buffer size

# Colab-recoverable managed directories (§2.1, §4.2):
# - output/_enc and workflows-archived/_enc are intentionally excluded!
RECOVERABLE_MANAGED_DIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("workflow", ("user", "_enc_workflows")),
    ("warmup", ("warmup", "_enc")),
    ("user", ("user", "_enc")),
    ("input", ("input", "_enc")),
)
RECOVERABLE_CATEGORIES = frozenset({"workflow", "warmup", "user", "input"})

_SCAN_FILE_FIELDS = (
    "nextPageToken,incompleteSearch,"
    "files(id,name,mimeType,size,version,headRevisionId,md5Checksum,modifiedTime,parents,appProperties,trashed)"
)
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")


class DriveEncryptionSessionError(RuntimeError):
    """Fail-closed error raised when preparing or authorizing an encrypted Colab session."""

    def __init__(self, code: str, message: str, *, status_code: int = 409) -> None:
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)

    def to_api_error(self) -> APIError:
        return APIError(self.code, self.message, self.status_code)


@dataclass(frozen=True)
class SessionEncryptionPolicy:
    """Non-secret frozen encryption policy for a single Native ComfyUI Colab session.

    Safe to attach to ``payload["drive_encryption"]`` and persist on lease metadata.
    Contains ZERO raw key material.
    """

    protocol_version: int
    scope_digest: str
    owner_id: str
    drive_account_id: str
    native_drive_subdir: str
    owner_folder_id: str | None
    lease_id: str
    enabled: bool
    ever_enabled: bool
    input_sync_policy: str
    policy_version: int
    active_key_id: str | None
    required_key_ids: tuple[str, ...]
    delivered_key_ids: tuple[str, ...]
    requires_key_delivery: bool

    def to_payload_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": int(self.protocol_version),
            "scope_digest": self.scope_digest,
            "owner_id": self.owner_id,
            "drive_account_id": self.drive_account_id,
            "native_drive_subdir": self.native_drive_subdir,
            "owner_folder_id": self.owner_folder_id,
            "lease_id": self.lease_id,
            "enabled": bool(self.enabled),
            "ever_enabled": bool(self.ever_enabled),
            "input_sync_policy": self.input_sync_policy,
            "policy_version": int(self.policy_version),
            "active_key_id": self.active_key_id,
            "required_key_ids": list(self.required_key_ids),
            "delivered_key_ids": list(self.delivered_key_ids),
            "requires_key_delivery": bool(self.requires_key_delivery),
        }


@dataclass(frozen=True)
class SessionKeyBundle:
    """In-memory confidential session key bundle.

    ``__repr__`` redacts all key material so tracebacks and logs never leak secrets.
    """

    policy: SessionEncryptionPolicy
    keys: Mapping[str, bytes]

    def __repr__(self) -> str:
        return (
            f"SessionKeyBundle(scope_digest={self.policy.scope_digest!r}, "
            f"requires_key_delivery={self.policy.requires_key_delivery!r}, "
            f"key_count={len(self.keys)}, keys='<redacted>')"
        )

    @property
    def requires_key_delivery(self) -> bool:
        return bool(self.policy.requires_key_delivery)

    def secret_needles(self) -> tuple[str, ...]:
        """Return encoded/hex representations of held keys for leakage auditing."""
        needles: list[str] = []
        for raw_mk in self.keys.values():
            if isinstance(raw_mk, (bytes, bytearray)) and len(raw_mk) == 32:
                b64u = encode_key_b64url(bytes(raw_mk))
                needles.append(b64u)
                needles.append(bytes(raw_mk).hex())
        return tuple(needles)

    def contains_secret_material(self, data: str | bytes | bytearray) -> bool:
        """Return True if any held master key representation appears in ``data``."""
        if not self.keys:
            return False
        if isinstance(data, (bytes, bytearray)):
            raw_bytes = bytes(data)
            for raw_mk in self.keys.values():
                if raw_mk in raw_bytes:
                    return True
            for needle in self.secret_needles():
                if needle.encode("ascii") in raw_bytes:
                    return True
            return False
        text = str(data)
        for needle in self.secret_needles():
            if needle in text:
                return True
        return False

    def to_wire_json(self) -> str:
        """Serialize minimal key bundle for single-use Jupyter stdin ``input_reply`` delivery."""
        import json

        if not self.requires_key_delivery or not self.keys:
            raise DriveEncryptionSessionError(
                "DRIVE_ENCRYPTION_EMPTY_KEY_BUNDLE",
                "当前会话不需要或缺少可交付的加密密钥",
                status_code=500,
            )
        encoded_keys = {
            kid: encode_key_b64url(self.keys[kid])
            for kid in sorted(self.keys.keys())
        }
        payload = {
            "format": KEY_BUNDLE_FORMAT,
            "protocol_version": int(self.policy.protocol_version),
            "scope_digest": self.policy.scope_digest,
            "owner_id": self.policy.owner_id,
            "drive_account_id": self.policy.drive_account_id,
            "native_drive_subdir": self.policy.native_drive_subdir,
            "lease_id": self.policy.lease_id,
            "policy_version": int(self.policy.policy_version),
            "active_key_id": self.policy.active_key_id,
            "keys": encoded_keys,
        }
        wire = json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
        if len(wire.encode("utf-8")) > MAX_KEY_BUNDLE_BYTES:
            raise DriveEncryptionSessionError(
                "DRIVE_ENCRYPTION_KEY_BUNDLE_TOO_LARGE",
                "会话密钥包超出匿名管道安全容量上限，请先执行密钥轮换与存量重加密清理历史版本",
                status_code=409,
            )
        return wire


def _store_of(repo_or_store: Any) -> Any:
    return getattr(repo_or_store, "store", repo_or_store)


def _has_active_migration_job(store: Any, scope: VaultScope) -> str | None:
    if not (hasattr(store, "Session") and hasattr(store, "db_lock")):
        return None
    with store.db_lock(), store.Session() as session:
        row = session.scalar(
            select(DriveEncryptionJobRow.id)
            .where(
                DriveEncryptionJobRow.owner_id == scope.owner_id,
                DriveEncryptionJobRow.account_id == scope.drive_account_id,
                DriveEncryptionJobRow.subdir == scope.native_drive_subdir,
                DriveEncryptionJobRow.state.in_(tuple(ACTIVE_ENCRYPTION_JOB_STATES)),
            )
            .limit(1)
        )
        return str(row) if row else None


def _has_encrypted_workspace_entries(
    store: Any,
    scope: VaultScope,
    *,
    categories: Iterable[str] = RECOVERABLE_CATEGORIES,
) -> bool:
    if not (hasattr(store, "Session") and hasattr(store, "db_lock")):
        return False
    cats = tuple(sorted(set(categories)))
    if not cats:
        return False
    with store.db_lock(), store.Session() as session:
        row = session.scalar(
            select(DriveWorkspaceEntryRow.id)
            .where(
                DriveWorkspaceEntryRow.owner_id == scope.owner_id,
                DriveWorkspaceEntryRow.account_id == scope.drive_account_id,
                DriveWorkspaceEntryRow.subdir == scope.native_drive_subdir,
                DriveWorkspaceEntryRow.encrypted.is_(True),
                DriveWorkspaceEntryRow.category.in_(cats),
                DriveWorkspaceEntryRow.state != "deleted",
            )
            .limit(1)
        )
        return row is not None


def _is_scope_encryption_relevant(
    store: Any,
    scope: VaultScope,
    cfg: Mapping[str, Any],
    vstore: DriveVaultStore,
) -> bool:
    """Return True if encryption is enabled, was ever enabled, has a vault, or has encrypted workspace entries."""
    if cfg.get("enabled") or cfg.get("ever_enabled") or cfg.get("vault_initialized") or cfg.get("active_key_id"):
        return True
    if vstore.vault_exists(scope):
        return True
    if _has_encrypted_workspace_entries(store, scope):
        return True
    return False


def _validate_vault_for_enabled_session(
    vstore: DriveVaultStore,
    scope: VaultScope,
) -> str:
    """Fail-closed check that vault exists, is healthy, and has a backup-confirmed active key."""
    try:
        active_kid, _mk = vstore.get_active_key(scope)
        return active_kid
    except (DriveVaultError,) as exc:
        api_err = drive_encryption_config._translate_vault_error(exc)
        raise DriveEncryptionSessionError(api_err.code, api_err.message, status_code=api_err.status) from exc


def check_external_adoption_encryption_block(
    repo: Any,
    owner_id: str,
    drive_account_id: str | None,
    *,
    subdir: str | None = None,
    vault: DriveVaultStore | None = None,
) -> APIError | None:
    """Return an ``APIError`` if external runtime adoption must be blocked due to Drive encryption.

    Per Phase 0c frozen policy (§4): ``external_adopted`` runtimes share a ``uid=0`` Colab VM
    with unverified provenance and cannot prove an exclusive cleanup boundary; therefore they are
    blocked whenever encryption is enabled, vault errors exist, or encrypted recoverable workspace
    entries require key delivery.
    """
    store = _store_of(repo)
    if store is None or not hasattr(store, "get"):
        return None
    resolved_subdir = native_drive_subdir(subdir)
    normalized_drive = normalize_drive_account_scope(drive_account_id)
    scope = VaultScope(owner_id, normalized_drive, resolved_subdir)
    vstore = vault if vault is not None else DriveVaultStore()

    try:
        cfg = load_encryption_config(store, scope)
    except APIError as exc:
        return exc

    active_mig = _has_active_migration_job(store, scope)
    if active_mig:
        return APIError(
            "ACTIVE_MIGRATION_CONFLICT",
            f"当前作用域存在进行中或暂停中的加密迁移任务（{active_mig}），禁止接管外部实例",
            409,
        )

    try:
        vault_present = vstore.vault_exists(scope)
    except VaultSecurityError as exc:
        return APIError(
            "DRIVE_ENCRYPTION_VAULT_ERROR",
            f"当前 Drive 作用域密钥环安全校验失败，已阻止外部接管：{exc}",
            409,
        )

    if cfg["enabled"]:
        return APIError(
            "DRIVE_ENCRYPTION_EXTERNAL_ADOPTION_FORBIDDEN",
            "客户端加密模式已开启，外部接管实例共享宿主机环境且无法证明独占清理边界，禁止接管并禁止下发密钥",
            409,
        )

    has_enc_entries = _has_encrypted_workspace_entries(store, scope)
    if has_enc_entries:
        return APIError(
            "DRIVE_ENCRYPTION_EXTERNAL_ADOPTION_FORBIDDEN",
            "当前 Drive 作用域仍存在受保护的加密工作区文件，外部接管实例禁止下发解密密钥；请改用 Studio 新建受管实例或先完成全量解密回滚",
            409,
        )

    if cfg["vault_initialized"] or cfg["ever_enabled"] or vault_present:
        try:
            vst = vstore.get_status(scope)
        except (VaultCorruptError, VaultScopeMismatchError, VaultSecurityError, VaultMissingError) as exc:
            return APIError(
                "DRIVE_ENCRYPTION_VAULT_ERROR",
                f"当前 Drive 作用域的客户端加密密钥环异常，已阻止外部接管：{exc}",
                409,
            )
        if not vst.vault_present and (cfg["vault_initialized"] or cfg["active_key_id"]):
            return APIError(
                "DRIVE_ENCRYPTION_VAULT_ERROR",
                "当前 Drive 作用域的客户端加密密钥环缺失，已阻止外部接管",
                409,
            )

    return None


def check_native_admission_encryption_preflight(
    repo: Any,
    owner_id: str,
    *,
    drive_account_ids: Iterable[str],
    compute_candidates: list[dict[str, Any]],
    explicit_account_id: str | None,
    is_adopted_standby: bool = False,
    subdir: str | None = None,
    vault: DriveVaultStore | None = None,
) -> list[dict[str, Any]]:
    """Fast local preflight during ``native._admit_locked`` (zero Drive network calls).

    Validates:
    - No active encryption migration job for the target Drive scope(s).
    - If encryption is enabled (or vault expected & corrupt/missing), fails closed before
      allocating a GPU.
    - Blocks ``external_adopted`` standby retries when encryption is enabled or protected
      entries exist.
    - Filters/validates Colab compute candidates so an ``execute_code``-only backend (without
      Colab CLI-tunnel Jupyter WSS ``stdin`` support) is explicitly rejected before VM allocation.
    """
    from . import native_admission

    store = _store_of(repo)
    if store is None or not hasattr(store, "get"):
        return compute_candidates

    resolved_subdir = native_drive_subdir(subdir)
    vstore = vault if vault is not None else DriveVaultStore()
    unique_drives = list(dict.fromkeys(normalize_drive_account_scope(d) for d in drive_account_ids))
    if not unique_drives:
        return compute_candidates

    encryption_required_any = False
    for drive_id in unique_drives:
        scope = VaultScope(owner_id, drive_id, resolved_subdir)
        cfg = load_encryption_config(store, scope)
        active_mig = _has_active_migration_job(store, scope)
        if active_mig:
            raise APIError(
                "ACTIVE_MIGRATION_CONFLICT",
                f"当前存在进行中或暂停中的加密迁移任务（{active_mig}），请等待迁移完成或取消后再启动原生会话",
                409,
            )
        try:
            relevant = _is_scope_encryption_relevant(store, scope, cfg, vstore)
        except VaultSecurityError as exc:
            raise drive_encryption_config._translate_vault_error(exc) from exc
        if not relevant:
            continue

        if is_adopted_standby:
            block_err = check_external_adoption_encryption_block(
                repo, owner_id, drive_id, subdir=resolved_subdir, vault=vstore
            )
            if block_err is not None:
                raise block_err

        # Validate vault integrity whenever encryption is enabled or vault is expected.
        if cfg["enabled"]:
            encryption_required_any = True
            try:
                _validate_vault_for_enabled_session(vstore, scope)
            except DriveEncryptionSessionError as exc:
                raise exc.to_api_error() from exc
        else:
            try:
                vst = vstore.get_status(scope)
                if not vst.vault_present and (cfg["vault_initialized"] or cfg["active_key_id"]):
                    raise APIError(
                        "VAULT_MISSING",
                        "当前作用域的客户端加密密钥环缺失，已阻止启动；请先导入备份密钥恢复",
                        409,
                    )
            except (DriveVaultError,) as exc:
                raise drive_encryption_config._translate_vault_error(exc) from exc
            if _has_encrypted_workspace_entries(store, scope):
                encryption_required_any = True

    if not encryption_required_any or not compute_candidates:
        return compute_candidates

    # Check Colab backend capability: encrypted sessions require CLI-tunnel Jupyter WSS stdin.
    cli_capable = [
        cand
        for cand in compute_candidates
        if native_admission.cli_authorized(repo, owner_id, cand.get("account_id") or cand["id"])
    ]
    if not cli_capable:
        if explicit_account_id is not None:
            raise APIError(
                "DRIVE_ENCRYPTION_BACKEND_INCOMPATIBLE",
                "客户端加密会话需要支持受控 Jupyter stdin 保密取钥通道的 Colab CLI 授权；当前所选账号仅支持 execute_code 后端，不兼容加密模式，已阻止启动",
                409,
            )
        raise APIError(
            "DRIVE_ENCRYPTION_BACKEND_INCOMPATIBLE",
            "客户端加密会话需要支持受控 Jupyter stdin 保密取钥通道的 Colab CLI 授权；当前没有满足条件的可用算力账号，已阻止启动",
            409,
        )
    return cli_capable


def _list_folder_children_exact(
    drive: Any,
    parent_id: str,
    *,
    max_pages: int = MAX_SCAN_PAGES,
) -> list[dict[str, Any]]:
    """List all non-trashed direct children of ``parent_id``; fail closed on incompleteSearch/truncation."""
    out: list[dict[str, Any]] = []
    page_token: str | None = None
    pages = 0
    safe_parent = parent_id.replace("'", "\\'")
    while True:
        if pages >= max_pages:
            raise DriveEncryptionSessionError(
                "DRIVE_ENCRYPTION_SCAN_INCOMPLETE",
                "受管加密目录分页超过安全上限，无法确认完整密钥集，已阻止启动",
                status_code=503,
            )
        params: dict[str, str] = {
            "q": f"'{safe_parent}' in parents and trashed = false",
            "pageSize": "1000",
            "fields": _SCAN_FILE_FIELDS,
        }
        if page_token:
            params["pageToken"] = page_token
        resp = drive._request("GET", f"{drive.base_url}/files", params=params)
        payload = drive._ensure_ok(resp, "扫描加密受管目录")
        if payload.get("incompleteSearch") is True:
            raise DriveEncryptionSessionError(
                "DRIVE_ENCRYPTION_SCAN_INCOMPLETE",
                "Google Drive 返回不完整的目录列表（incompleteSearch），无法确认完整密钥集，已阻止启动",
                status_code=503,
            )
        pages += 1
        for item in payload.get("files") or []:
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]:
                out.append(item)
        page_token = payload.get("nextPageToken")
        if not page_token:
            break
    return out


def _find_child_folder(drive: Any, parent_id: str, name: str) -> str | None:
    """Find a direct non-trashed subfolder ``name`` under ``parent_id``."""
    safe_parent = parent_id.replace("'", "\\'")
    safe_name = name.replace("\\", "\\\\").replace("'", "\\'")
    params = {
        "q": (
            f"'{safe_parent}' in parents and name = '{safe_name}' "
            f"and mimeType = '{FOLDER_MIME}' and trashed = false"
        ),
        "pageSize": "10",
        "fields": "files(id,name,mimeType,trashed,parents)",
    }
    resp = drive._request("GET", f"{drive.base_url}/files", params=params)
    payload = drive._ensure_ok(resp, f"查找目录 {name}")
    files = payload.get("files") or []
    if not files:
        return None
    if len(files) > 1:
        # Fail closed on ambiguous duplicate managed folders rather than picking arbitrarily.
        raise DriveEncryptionSessionError(
            "DRIVE_ENCRYPTION_AMBIGUOUS_FOLDER",
            f"Google Drive 受管目录 {name} 存在多个同名文件夹冲突，请先排查后再启动加密会话",
            status_code=409,
        )
    fid = files[0].get("id")
    return str(fid) if isinstance(fid, str) and fid else None


def _resolve_folder_path(drive: Any, root_folder_id: str, segments: tuple[str, ...]) -> str | None:
    cur = root_folder_id
    for seg in segments:
        nxt = _find_child_folder(drive, cur, seg)
        if not nxt:
            return None
        cur = nxt
    return cur


def _walk_managed_candidates(
    drive: Any,
    folder_id: str,
    *,
    base_relpath: str,
    category: str,
) -> list[tuple[str, RemoteObjectMeta]]:
    """Recursively enumerate non-folder candidate files inside a single managed encrypted directory."""
    candidates: list[tuple[str, RemoteObjectMeta]] = []
    stack: list[tuple[str, str, int]] = [(folder_id, base_relpath, 0)]
    visited_folders: set[str] = set()
    while stack:
        cur_id, cur_rel, depth = stack.pop()
        if cur_id in visited_folders:
            continue
        if depth > MAX_SCAN_DEPTH:
            raise DriveEncryptionSessionError(
                "DRIVE_ENCRYPTION_SCAN_DEPTH_EXCEEDED",
                f"受管加密目录 {base_relpath} 嵌套深度超过限制，无法完成密钥筛选",
                status_code=409,
            )
        visited_folders.add(cur_id)
        for item in _list_folder_children_exact(drive, cur_id):
            if item.get("trashed") is True:
                continue
            mime = str(item.get("mimeType") or "")
            name = str(item.get("name") or "")
            fid = str(item["id"])
            if mime == FOLDER_MIME:
                next_rel = f"{cur_rel}/{name}" if name else cur_rel
                stack.append((fid, next_rel, depth + 1))
                continue
            if is_encrypted_drive_candidate(
                name=name,
                parent_relpath=cur_rel,
                app_properties=item.get("appProperties") if isinstance(item.get("appProperties"), Mapping) else None,
            ):
                candidates.append((category, RemoteObjectMeta.from_drive_dict(item, parent_relpath=cur_rel)))
    return candidates


def _resolve_owner_and_subdir_ids(
    drive: Any,
    owner_id: str,
    subdir: str,
    *,
    owner_folder_id: str | None = None,
) -> tuple[str | None, str | None]:
    resolved_owner = owner_folder_id or getattr(drive, "_owner_folder_id", None)
    if not resolved_owner:
        from .drive_usage import _find_owner_folder_readonly

        resolved_owner = _find_owner_folder_readonly(drive, owner_id)
    if not resolved_owner:
        return None, None
    subdir_id = _find_child_folder(drive, resolved_owner, subdir)
    return resolved_owner, subdir_id


def discover_required_session_key_ids(
    drive: Any,
    scope: VaultScope,
    *,
    include_input: bool,
    owner_folder_id: str | None = None,
    reader: DriveEncryptedReader | None = None,
    vault: DriveVaultStore | None = None,
) -> tuple[set[str], set[str], list[HeaderReadResult]]:
    """Scan Colab-recoverable managed Drive directories and authenticate headers to find required key_ids.

    Returns ``(required_key_ids, missing_key_ids, inspected_results)``.
    - Scans ONLY ``user/_enc_workflows``, ``warmup/_enc``, ``user/_enc``, and (if ``include_input``)
      ``input/_enc``.
    - NEVER scans ``output/_enc`` or ``workflows-archived/_enc`` so historical output-only keys are
      never sent to Colab.
    - Uses ``DriveEncryptedReader.inspect_headers_batch`` (bounded concurrency 4 + version-bound
      verified disk cache) so key fingerprints come strictly from authenticated headers, NEVER
      from untrusted client input or unverified metadata.
    - Fails closed on vault errors or corrupted/tampered headers in recoverable workspace dirs.
    """
    assert_drive_account_matches(drive, scope.drive_account_id)
    _owner_id, subdir_id = _resolve_owner_and_subdir_ids(
        drive, scope.owner_id, scope.native_drive_subdir, owner_folder_id=owner_folder_id
    )
    if not subdir_id:
        return set(), set(), []

    dirs_to_scan = [
        (cat, segs)
        for cat, segs in RECOVERABLE_MANAGED_DIRS
        if include_input or cat != "input"
    ]

    by_category: dict[str, list[RemoteObjectMeta]] = {}
    for cat, segs in dirs_to_scan:
        managed_id = _resolve_folder_path(drive, subdir_id, segs)
        if not managed_id:
            continue
        base_relpath = "/".join(segs)
        found = _walk_managed_candidates(drive, managed_id, base_relpath=base_relpath, category=cat)
        if found:
            by_category.setdefault(cat, []).extend(meta for _, meta in found)

    if not by_category:
        return set(), set(), []

    enc_reader = reader if reader is not None else DriveEncryptedReader(vault=vault)
    required_kids: set[str] = set()
    missing_kids: set[str] = set()
    all_results: list[HeaderReadResult] = []
    corrupt_items: list[tuple[str, str, str]] = []

    for cat, metas in by_category.items():
        results = enc_reader.inspect_headers_batch(
            drive,
            scope,
            metas,
            expected_category=cat,
            use_cache=True,
            verify_thumb_decode=False,
        )
        all_results.extend(results)
        for res in results:
            if res.status == STATUS_OK:
                if res.key_id and _HEX32_RE.fullmatch(res.key_id):
                    required_kids.add(res.key_id)
            elif res.status == STATUS_MISSING_KEY:
                if res.key_id and _HEX32_RE.fullmatch(res.key_id):
                    missing_kids.add(res.key_id)
                else:
                    missing_kids.add("unknown")
            elif res.status == STATUS_VAULT_ERROR:
                raise DriveEncryptionSessionError(
                    "VAULT_ERROR",
                    f"读取客户端加密密钥环失败，已阻止启动会话：{res.reason or 'vault_error'}",
                    status_code=409,
                )
            elif res.status == STATUS_LEGACY_X25519:
                # Historical X25519 experimental objects are isolated and require no v1 key (§1, §2.3).
                log.warning(
                    "drive_encryption_session_isolated_legacy scope=%s file_id=%s category=%s",
                    scope.digest[:12],
                    res.file_id,
                    cat,
                )
            else:
                corrupt_items.append((cat, res.file_id, res.status))

    if corrupt_items:
        sample = ", ".join(f"{cat}:{fid}({st})" for cat, fid, st in corrupt_items[:3])
        raise DriveEncryptionSessionError(
            "DRIVE_ENCRYPTION_CORRUPT_OBJECT",
            f"检测到受保护工作区密文头部损坏或认证失败（{sample}），为防止静默回退已阻止启动",
            status_code=409,
        )

    return required_kids, missing_kids, all_results


def prepare_session_encryption(
    repo: Any,
    job: Mapping[str, Any],
    *,
    lease: Mapping[str, Any] | None = None,
    drive_account_id: str | None = None,
    owner_folder_id: str | None = None,
    subdir: str | None = None,
    drive_storage: Any | None = None,
    drive_factory: Callable[[], Any] | None = None,
    vault: DriveVaultStore | None = None,
    reader: DriveEncryptedReader | None = None,
    has_confidential_channel: bool = True,
) -> SessionKeyBundle:
    """Resolve scope, freeze encryption policy, and select the minimal Colab session key bundle.

    Fail-closed on:
    - Active encryption migration job in scope.
    - Corrupt / missing / insecure vault when encryption is enabled or ciphertexts remain.
    - Missing backup-confirmed active key when encryption is enabled.
    - Missing decryption key(s) for any recoverable encrypted workspace/input object.
    - Incompatible backend (``has_confidential_channel=False``) or ``external_adopted`` runtime
      whenever key delivery is required.
    """
    from . import native
    from .native_external_adoption import is_external_adopted

    owner_id = str(job.get("owner_id") or "").strip()
    if not owner_id:
        raise DriveEncryptionSessionError("INVALID_OWNER", "缺少会话所属 owner_id", status_code=400)

    lease_id = str((lease or {}).get("id") or job.get("lease_id") or "").strip()
    resolved_subdir = native_drive_subdir(subdir)

    resolved_drive_account = (
        drive_account_id
        or (getattr(drive_storage, "account_id", None) if drive_storage is not None else None)
        or native.resolve_lease_drive_account_id(repo, owner_id, dict(lease) if lease else None, dict(job))
    )
    normalized_drive = normalize_drive_account_scope(resolved_drive_account)
    scope = VaultScope(owner_id, normalized_drive, resolved_subdir)
    store = _store_of(repo)
    vstore = vault if vault is not None else DriveVaultStore()

    if store is None or not hasattr(store, "get"):
        policy = SessionEncryptionPolicy(
            protocol_version=DRIVE_ENCRYPTION_PROTOCOL_VERSION,
            scope_digest=scope.digest,
            owner_id=scope.owner_id,
            drive_account_id=scope.drive_account_id,
            native_drive_subdir=scope.native_drive_subdir,
            owner_folder_id=owner_folder_id,
            lease_id=lease_id,
            enabled=False,
            ever_enabled=False,
            input_sync_policy=INPUT_SYNC_POLICY_ENCRYPTED,
            policy_version=0,
            active_key_id=None,
            required_key_ids=(),
            delivered_key_ids=(),
            requires_key_delivery=False,
        )
        return SessionKeyBundle(policy=policy, keys={})

    try:
        cfg = load_encryption_config(store, scope)
    except APIError as exc:
        raise DriveEncryptionSessionError(exc.code, exc.message, status_code=exc.status) from exc

    active_mig = _has_active_migration_job(store, scope)
    if active_mig:
        raise DriveEncryptionSessionError(
            "ACTIVE_MIGRATION_CONFLICT",
            f"当前作用域存在进行中或暂停中的加密迁移任务（{active_mig}），禁止启动原生会话",
            status_code=409,
        )

    try:
        relevant = _is_scope_encryption_relevant(store, scope, cfg, vstore)
    except VaultSecurityError as exc:
        api_err = drive_encryption_config._translate_vault_error(exc)
        raise DriveEncryptionSessionError(api_err.code, api_err.message, status_code=api_err.status) from exc

    if not relevant:
        policy = SessionEncryptionPolicy(
            protocol_version=DRIVE_ENCRYPTION_PROTOCOL_VERSION,
            scope_digest=scope.digest,
            owner_id=scope.owner_id,
            drive_account_id=scope.drive_account_id,
            native_drive_subdir=scope.native_drive_subdir,
            owner_folder_id=owner_folder_id,
            lease_id=lease_id,
            enabled=False,
            ever_enabled=False,
            input_sync_policy=cfg["input_sync_policy"],
            policy_version=cfg["policy_version"],
            active_key_id=None,
            required_key_ids=(),
            delivered_key_ids=(),
            requires_key_delivery=False,
        )
        return SessionKeyBundle(policy=policy, keys={})

    enabled = bool(cfg["enabled"])
    ever_enabled = bool(cfg["ever_enabled"])
    input_sync_policy = str(cfg["input_sync_policy"])
    policy_version = int(cfg["policy_version"])
    if input_sync_policy not in {INPUT_SYNC_POLICY_ENCRYPTED, INPUT_SYNC_POLICY_EPHEMERAL}:
        raise DriveEncryptionSessionError(
            "DRIVE_ENCRYPTION_CONFIG_CORRUPT",
            f"未知的 input_sync_policy 配置：{input_sync_policy!r}，已阻止启动",
            status_code=500,
        )

    # Validate vault status fail-closed before inspecting Drive headers.
    active_key_id: str | None = None
    if enabled:
        active_key_id = _validate_vault_for_enabled_session(vstore, scope)
    else:
        try:
            vst = vstore.get_status(scope)
        except DriveVaultError as exc:
            api_err = drive_encryption_config._translate_vault_error(exc)
            raise DriveEncryptionSessionError(api_err.code, api_err.message, status_code=api_err.status) from exc
        if not vst.vault_present and (cfg["vault_initialized"] or cfg["active_key_id"]):
            raise DriveEncryptionSessionError(
                "VAULT_MISSING",
                "当前作用域的密钥环文件缺失，已阻止启动；请先导入备份密钥恢复",
                status_code=409,
            )
        if vst.vault_present and vst.active_key_id is not None:
            active_info = next((k for k in vst.keys if k.key_id == vst.active_key_id), None)
            if active_info is not None and active_info.backup_confirmed:
                active_key_id = vst.active_key_id

    # Scan recoverable managed Drive directories to determine exact historical key_ids needed.
    # Ephemeral input mode skips all remote input enumeration/recovery (§2.2).
    include_input = not (enabled and input_sync_policy == INPUT_SYNC_POLICY_EPHEMERAL)
    required_kids: set[str] = set()
    missing_kids: set[str] = set()
    active_drive = drive_storage
    owns_drive = False
    if active_drive is None and drive_factory is not None:
        active_drive = drive_factory()
        owns_drive = active_drive is not None
    try:
        if active_drive is not None:
            required_kids, missing_kids, _ = discover_required_session_key_ids(
                active_drive,
                scope,
                include_input=include_input,
                owner_folder_id=owner_folder_id,
                reader=reader,
                vault=vstore,
            )
    finally:
        if owns_drive and active_drive is not None and hasattr(active_drive, "close"):
            active_drive.close()

    if missing_kids:
        fingerprints = ", ".join(sorted(missing_kids))
        raise DriveEncryptionSessionError(
            "DRIVE_ENCRYPTION_MISSING_KEYS",
            f"恢复工作区或输入文件缺少对应的历史加密密钥（key_id: {fingerprints}），请先在设置页导入对应 .key 备份后再启动",
            status_code=409,
        )

    requires_key_delivery = enabled or bool(required_kids)

    if not requires_key_delivery:
        policy = SessionEncryptionPolicy(
            protocol_version=DRIVE_ENCRYPTION_PROTOCOL_VERSION,
            scope_digest=scope.digest,
            owner_id=scope.owner_id,
            drive_account_id=scope.drive_account_id,
            native_drive_subdir=scope.native_drive_subdir,
            owner_folder_id=owner_folder_id,
            lease_id=lease_id,
            enabled=False,
            ever_enabled=ever_enabled,
            input_sync_policy=input_sync_policy,
            policy_version=policy_version,
            active_key_id=active_key_id,
            required_key_ids=(),
            delivered_key_ids=(),
            requires_key_delivery=False,
        )
        return SessionKeyBundle(policy=policy, keys={})

    # Fail-closed compatibility checks whenever key delivery is required (§4.2, §4 PoC).
    if is_external_adopted(job) or is_external_adopted(lease):
        raise DriveEncryptionSessionError(
            "DRIVE_ENCRYPTION_EXTERNAL_ADOPTION_FORBIDDEN",
            "外部接管实例（external_adopted）共享宿主机环境且无法证明独占清理边界，禁止启动客户端加密会话并禁止下发密钥",
            status_code=409,
        )

    if not has_confidential_channel:
        raise DriveEncryptionSessionError(
            "DRIVE_ENCRYPTION_BACKEND_INCOMPATIBLE",
            "客户端加密会话需要受控 Jupyter stdin 保密取钥通道；当前仅支持 execute_code 的后端不兼容，已阻止启动（禁止将密钥写入代码）",
            status_code=409,
        )

    if not lease_id:
        raise DriveEncryptionSessionError(
            "DRIVE_ENCRYPTION_MISSING_LEASE",
            "启动客户端加密会话缺少有效的 lease_id 绑定，已阻止下发密钥",
            status_code=409,
        )

    include_active = enabled or (active_key_id is not None)
    try:
        selected_keys = vstore.select_keys_for_session(
            scope,
            required_kids,
            include_active=include_active,
        )
    except DriveVaultError as exc:
        api_err = drive_encryption_config._translate_vault_error(exc)
        raise DriveEncryptionSessionError(api_err.code, api_err.message, status_code=api_err.status) from exc

    still_missing = sorted(kid for kid in required_kids if kid not in selected_keys)
    if still_missing:
        raise DriveEncryptionSessionError(
            "DRIVE_ENCRYPTION_MISSING_KEYS",
            f"密钥环中缺少恢复所需的历史密钥（key_id: {', '.join(still_missing)}），已阻止启动",
            status_code=409,
        )
    if enabled and (active_key_id is None or active_key_id not in selected_keys):
        raise DriveEncryptionSessionError(
            "NO_ACTIVE_KEY",
            "未能从当前作用域密钥环加载已确认备份的活动密钥，已阻止启动",
            status_code=409,
        )

    policy = SessionEncryptionPolicy(
        protocol_version=DRIVE_ENCRYPTION_PROTOCOL_VERSION,
        scope_digest=scope.digest,
        owner_id=scope.owner_id,
        drive_account_id=scope.drive_account_id,
        native_drive_subdir=scope.native_drive_subdir,
        owner_folder_id=owner_folder_id,
        lease_id=lease_id,
        enabled=enabled,
        ever_enabled=ever_enabled,
        input_sync_policy=input_sync_policy,
        policy_version=policy_version,
        active_key_id=active_key_id if active_key_id in selected_keys else None,
        required_key_ids=tuple(sorted(required_kids)),
        delivered_key_ids=tuple(sorted(selected_keys.keys())),
        requires_key_delivery=True,
    )
    return SessionKeyBundle(policy=policy, keys=selected_keys)


__all__ = [
    "DRIVE_ENCRYPTION_PROTOCOL_VERSION",
    "KEY_BUNDLE_FORMAT",
    "MAX_KEY_BUNDLE_BYTES",
    "RECOVERABLE_CATEGORIES",
    "RECOVERABLE_MANAGED_DIRS",
    "DriveEncryptionSessionError",
    "SessionEncryptionPolicy",
    "SessionKeyBundle",
    "check_external_adoption_encryption_block",
    "check_native_admission_encryption_preflight",
    "discover_required_session_key_ids",
    "prepare_session_encryption",
]
