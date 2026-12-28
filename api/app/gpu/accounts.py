"""Multi-account Google identity directory and safe public projections."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Mapping
from typing import Any

from app.errors import APIError

# Keep this algorithm byte-for-byte compatible with migration 0003.
DEFAULT_ACCOUNT_NAMESPACE = uuid.NAMESPACE_URL
DEFAULT_ACCOUNT_PREFIX = "colab-gpu-studio:v0.2.0:legacy-account:"


class AccountService:
    """Owner-scoped account directory.

    Repository writes are deliberately small and contain no network calls. OAuth
    and remote runtime operations happen after the directory checks, outside any
    repository transaction.
    """

    PUBLIC_FIELDS = frozenset(
        {
            "account_id",
            "alias",
            "enabled",
            "allow_allocation",
            "disallowed_allocations",
            "eligible_gpus",
            "eligible_gpus_checked_at",
            "drive_account_id",
            "drive_account_alias",
            "drive_dependents",
            "workflows",
            "budget",
            "strategy",
            "status",
            "authorization",
            "instance_count",
            "active_instance_count",
            "created_at",
            "updated_at",
            "last_error_code",
            "last_checked_at",
            "archived", "archived_at", "archived_reason", "replaced_by_account_id",
            "colab_auth_state", "colab_connected",
            "colab_rest_auth_state", "colab_rest_connected",
            "rest_quota",
            "drive_auth_state", "drive_connected",
        }
    )
    MUTABLE_FIELDS = frozenset(
        {"alias", "enabled", "allow_allocation", "disallowed_allocations", "drive_account_id", "workflows", "budget", "strategy"}
    )
    ACTIVE_INSTANCE_STATES = frozenset(
        {"requested", "allocating", "ready", "busy", "retained_idle", "releasing", "unknown", "cleanup_pending", "quarantined", "transferring"}
    )

    def __init__(self, repo, owner_id: str):
        if repo is None or not isinstance(owner_id, str) or not owner_id:
            raise ValueError("AccountService需要Repository和owner_id")
        self.repo = repo
        self.owner_id = owner_id

    @staticmethod
    def default_account_id(owner_id: str) -> str:
        return str(uuid.uuid5(DEFAULT_ACCOUNT_NAMESPACE, DEFAULT_ACCOUNT_PREFIX + owner_id))

    @staticmethod
    def _hash(value: Any) -> str:
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()
        return hashlib.sha256(raw).hexdigest()

    def _rows(self, kind: str) -> list[dict]:
        return self.repo.list(kind, self.owner_id)

    def _get(self, account_id: str) -> dict | None:
        # Account records use the account id as their row id.
        return self.repo.get("accounts", account_id, self.owner_id)

    def _operation(self, key: str | None, body: Any) -> dict | None:
        if not key:
            return None
        digest = self._hash(body)
        for row in self._rows("operations"):
            if row.get("idempotency_key") != key:
                continue
            if row.get("body_hash") != digest:
                raise APIError("IDEMPOTENCY_CONFLICT", "幂等键已用于其他参数", 409)
            result = row.get("result")
            if isinstance(result, dict):
                return result
            return {"operation_id": row.get("id"), "state": row.get("state", "completed")}
        return None

    def _save_operation(self, key: str | None, body: Any, result: dict, *, operation: str) -> dict:
        if not key:
            return result
        data = {
            "kind": "account_operation",
            "operation": operation,
            "idempotency_key": key,
            "body_hash": self._hash(body),
            "state": "completed",
            "result": result,
        }
        try:
            self.repo.create("operations", self.owner_id, data, record_id=hashlib.sha256(f"{self.owner_id}:{key}".encode()).hexdigest())
        except ValueError:
            # A concurrent request with the same key won the insert; return its result.
            existing = self._operation(key, body)
            if existing is not None:
                return existing
            raise
        return result

    @staticmethod
    def _is_unscoped_legacy_job(row: Mapping[str, Any]) -> bool:
        """Return True only for genuine pre-v0.2 unscoped jobs, never modern unassigned auto-allocation/mock jobs."""
        if row.get("account_id") not in (None, ""):
            return False
        policy = row.get("execution_policy") if isinstance(row.get("execution_policy"), Mapping) else {}
        provider = row.get("provider") or policy.get("provider")
        if provider == "mock":
            return False
        # Any modern v0.2+ marker indicates a job created under the multi-account schema where
        # account_id=None is legal while awaiting auto-allocation or after pre-allocation exit.
        if (
            row.get("instance_pool")
            or row.get("generation_timeouts") is True
            or row.get("attempt_id")
            or row.get("attempt_retry_keys")
            or policy.get("allocation") is not None
            or policy.get("lifecycle") is not None
            or policy.get("reuse_action") is not None
        ):
            return False
        if row.get("state") in {"queued", "validating", "waiting_for_capacity"} and not (
            row.get("lease_id") or row.get("instance_id")
        ):
            return False
        return True

    def _ensure_default(self) -> None:
        # Existing explicit accounts must remain untouched, but they do not
        # prove that unscoped pre-v0.2 rows were repaired.  Materialize the
        # deterministic default whenever a legacy row still lacks identity.
        if hasattr(self.repo, "has_unscoped_legacy_rows"):
            if not self.repo.has_unscoped_legacy_rows(self.owner_id):
                return
        else:
            legacy = [
                *[row for row in self._rows("credentials") if row.get("purpose") in {"colab", "drive"}],
                *[row for row in self._rows("jobs") if self._is_unscoped_legacy_job(row)],
                *self._rows("leases"),
                *self._rows("instances"),
            ]
            if not any(row.get("account_id") in (None, "") for row in legacy):
                return
        account_id = self.default_account_id(self.owner_id)
        if self._get(account_id) is None:
            data = {
                "account_id": account_id,
                "alias": "Google账号",
                "enabled": True,
                "allow_allocation": False,
                "workflows": [],
                "budget": {},
                "strategy": "manual",
                "legacy_default": True,
            }
            try:
                self.repo.create("accounts", self.owner_id, data, record_id=account_id)
            except ValueError:
                pass  # created by a concurrent request
        # Migration is exact and local: it never exchanges or invents tokens.
        for kind in ("credentials", "jobs", "leases", "instances", "executions", "files"):
            for row in self._rows(kind):
                if row.get("account_id") in (None, ""):
                    if kind == "jobs" and not self._is_unscoped_legacy_job(row):
                        continue
                    self.repo.update(kind, row["id"], {"account_id": account_id}, self.owner_id)

    @staticmethod
    def _clean_text(value: Any, limit: int, default: str = "") -> str:
        return str(value if value is not None else default).strip()[:limit]

    def _validate_drive_account(self, drive_account_id: Any, *, self_account_id: str | None = None) -> tuple[str | None, dict | None]:
        if drive_account_id in (None, ""):
            return None, None
        if not isinstance(drive_account_id, str):
            raise APIError("VALIDATION_ERROR", "drive_account_id必须为字符串或null", 422)
        target_id = drive_account_id.strip()
        if not target_id or (self_account_id and target_id == self_account_id):
            return None, None
        self._ensure_default()
        target = self._get(target_id)
        if not target:
            raise APIError("NOT_FOUND", "绑定的Drive账号不存在或不属于当前用户", 404)
        resolved_id = str(target.get("account_id") or target.get("id"))
        if target.get("drive_account_id"):
            raise APIError("VALIDATION_ERROR", "不支持链式绑定Drive账号，请直接绑定拥有Drive授权的账号", 422)
        from .google import GoogleService

        drive_status = GoogleService(self.repo, self.owner_id, account_id=resolved_id).status().get("drive") or {}
        if not drive_status.get("connected"):
            raise APIError("DRIVE_ACCOUNT_UNAVAILABLE", "目标账号尚未连接Google Drive，无法作为共享存储盘", 409)
        return resolved_id, target

    def resolve_drive_account_id(self, account_id: str | None) -> str | None:
        if not account_id:
            return account_id
        row = self._get(account_id)
        if not row:
            return account_id
        delegated = row.get("drive_account_id")
        if isinstance(delegated, str) and delegated.strip() and delegated.strip() != account_id:
            target = self._get(delegated.strip())
            if target:
                return str(target.get("account_id") or target.get("id"))
        return account_id

    def _status(
        self,
        account_id: str,
        enabled: bool,
        drive_account_id: str | None = None,
        *,
        accounts_by_id: dict[str, dict] | None = None,
        credentials: list[dict] | None = None,
    ) -> tuple[str, dict[str, dict], str | None]:
        from .google import GoogleService

        google = GoogleService(self.repo, self.owner_id, account_id=account_id)
        authorization = google.status(credentials=credentials)
        own_drive = authorization["drive"]
        drive_alias = None
        if isinstance(drive_account_id, str) and drive_account_id.strip() and drive_account_id.strip() != account_id:
            target_key = drive_account_id.strip()
            target = accounts_by_id.get(target_key) if accounts_by_id is not None else self._get(target_key)
            if target:
                target_id = str(target.get("account_id") or target.get("id"))
                drive_alias = self._clean_text(target.get("alias"), 80, "主账号")
                target_drive = GoogleService(self.repo, self.owner_id, account_id=target_id).status(credentials=credentials).get("drive") or {}
                authorization["drive"] = {
                    **target_drive,
                    "delegated_to": target_id,
                    "delegated_alias": drive_alias,
                    "delegated_reauth_required": target_drive.get("auth_state") in {"reauth_required", "client_misconfigured"},

                }
            else:
                authorization["drive"] = {
                    "connected": False,
                    "configured": authorization.get("drive", {}).get("configured", False),
                    "expires_at": None,
                    "delegated_to": target_key,
                    "message": "绑定的Drive账号不存在，请重新选择",
                }
        if not enabled:
            return "disabled", authorization, drive_alias
        primary_entries = (authorization["colab"], own_drive)
        primary_with_delegated = (authorization["colab"], authorization["drive"], own_drive)
        if any(value.get("auth_state") == "client_misconfigured" for value in primary_entries):
            return "client_misconfigured", authorization, drive_alias
        if any(value.get("message") for value in primary_with_delegated):
            return "needs_reauth", authorization, drive_alias
        if any(value.get("connected") for value in primary_with_delegated):
            return "connected", authorization, drive_alias
        return "not_connected", authorization, drive_alias

    def _drive_dependents(self, account_id: str, *, all_accounts: list[dict] | None = None) -> list[str]:
        rows = all_accounts if all_accounts is not None else self._rows("accounts")
        return [
            self._clean_text(item.get("alias"), 80, str(item.get("account_id") or item.get("id"))[:8])
            for item in rows
            if str(item.get("account_id") or item.get("id")) != account_id
            and not item.get("archived") and item.get("drive_account_id") == account_id
        ]

    def _public(
        self,
        row: dict,
        *,
        all_accounts: list[dict] | None = None,
        accounts_by_id: dict[str, dict] | None = None,
        instances_by_account: dict[str, list[dict]] | None = None,
        instance_counts_by_account: dict[str, tuple[int, int]] | None = None,
        credentials: list[dict] | None = None,
        rest_quota_by_account: dict[str, dict | None] | None = None,
    ) -> dict:
        account_id = str(row.get("account_id") or row.get("id"))
        raw_drive_id = row.get("drive_account_id")
        drive_account_id = raw_drive_id.strip() if isinstance(raw_drive_id, str) and raw_drive_id.strip() and raw_drive_id.strip() != account_id else None
        status, authorization, drive_alias = self._status(
            account_id,
            row.get("enabled", True) is not False,
            drive_account_id,
            accounts_by_id=accounts_by_id,
            credentials=credentials,
        )
        if instance_counts_by_account is not None:
            instance_count, active_instance_count = instance_counts_by_account.get(account_id, (0, 0))
        elif instances_by_account is not None:
            instances = instances_by_account.get(account_id, [])
            instance_count = len(instances)
            active_instance_count = sum(item.get("state") in self.ACTIVE_INSTANCE_STATES for item in instances)
        elif hasattr(self.repo, "count_instances_by_account"):
            counts = self.repo.count_instances_by_account(self.owner_id, self.ACTIVE_INSTANCE_STATES)
            instance_count, active_instance_count = counts.get(account_id, (0, 0))
        else:
            instances = [item for item in self._rows("instances") if item.get("account_id") == account_id]
            instance_count = len(instances)
            active_instance_count = sum(item.get("state") in self.ACTIVE_INSTANCE_STATES for item in instances)
        own_drive = authorization["drive"]
        if drive_account_id:
            from .google import GoogleService

            own_drive = GoogleService(self.repo, self.owner_id, account_id=account_id).status(credentials=credentials)["drive"]
        from .account_health import normalize_disallowed_allocations

        eligible_gpus = [
            str(g).strip().upper()
            for g in (row.get("eligible_gpus") or [])
            if isinstance(g, str) and g.strip()
        ]
        rest_quota_snap = None
        if rest_quota_by_account is not None:
            rest_quota_snap = rest_quota_by_account.get(account_id)
        elif authorization.get("colab_rest", {}).get("connected"):
            from .colab_rest_quota import account_rest_quota_map

            creds_for_quota = credentials if credentials is not None else self._rows("credentials")
            rest_quota_snap = account_rest_quota_map(
                self.repo, self.owner_id, [row], creds_for_quota
            ).get(account_id)
        if rest_quota_snap is not None and isinstance(authorization.get("colab_rest"), dict):
            authorization["colab_rest"] = {**authorization["colab_rest"], "rest_quota": rest_quota_snap}
        result = {
            "account_id": account_id,
            "archived": bool(row.get("archived")),
            "colab_auth_state": authorization["colab"].get("auth_state"),
            "colab_connected": authorization["colab"].get("connected"),
            "colab_rest_auth_state": authorization.get("colab_rest", {}).get("auth_state"),
            "colab_rest_connected": authorization.get("colab_rest", {}).get("connected"),
            "rest_quota": rest_quota_snap,
            "drive_auth_state": own_drive.get("auth_state"),
            "drive_connected": own_drive.get("connected"),
            "alias": self._clean_text(row.get("alias"), 80, "未命名账号"),
            "enabled": row.get("enabled", True) is not False,
            "allow_allocation": bool(row.get("allow_allocation", False)),
            "disallowed_allocations": normalize_disallowed_allocations(row.get("disallowed_allocations")),
            "eligible_gpus": eligible_gpus,
            "drive_account_id": drive_account_id,
            "drive_account_alias": drive_alias,
            "drive_dependents": self._drive_dependents(account_id, all_accounts=all_accounts),
            "workflows": list(row.get("workflows") or []),
            "budget": dict(row.get("budget") or {}) if isinstance(row.get("budget") or {}, dict) else row.get("budget"),
            "strategy": self._clean_text(row.get("strategy"), 32, "manual"),
            "status": "archived" if row.get("archived") else status,
            "authorization": authorization,
            "instance_count": instance_count,
            "active_instance_count": active_instance_count,
        }
        for key in ("created_at", "updated_at", "last_error_code", "last_checked_at", "archived_at", "archived_reason", "replaced_by_account_id", "eligible_gpus_checked_at"):
            if row.get(key) is not None:
                result[key] = row[key]
        return {key: value for key, value in result.items() if key in self.PUBLIC_FIELDS}

    def list(self) -> list[dict]:
        self._ensure_default()
        all_accounts = self._rows("accounts")
        if not all_accounts:
            return []
        accounts_by_id = {str(item.get("account_id") or item.get("id")): item for item in all_accounts}
        credentials = self._rows("credentials")
        instance_counts_by_account: dict[str, tuple[int, int]] | None = None
        instances_by_account: dict[str, list[dict]] | None = None
        if hasattr(self.repo, "count_instances_by_account"):
            instance_counts_by_account = self.repo.count_instances_by_account(
                self.owner_id, self.ACTIVE_INSTANCE_STATES
            )
        else:
            instances_by_account = {}
            for inst in self._rows("instances"):
                aid = inst.get("account_id")
                if aid:
                    instances_by_account.setdefault(aid, []).append(inst)
        from .colab_rest_quota import account_rest_quota_map

        rest_quota_by_account = account_rest_quota_map(self.repo, self.owner_id, all_accounts, credentials)
        return [
            self._public(
                row,
                all_accounts=all_accounts,
                accounts_by_id=accounts_by_id,
                instances_by_account=instances_by_account,
                instance_counts_by_account=instance_counts_by_account,
                credentials=credentials,
                rest_quota_by_account=rest_quota_by_account,
            )
            for row in all_accounts
        ]

    def require(self, account_id: str) -> dict:
        self._ensure_default()
        row = self._get(account_id)
        if not row:
            raise APIError("NOT_FOUND", "Google账号不存在或不属于当前用户", 404)
        return row

    def create(self, body: dict, idempotency_key: str | None = None) -> dict:
        if not isinstance(body, dict):
            raise APIError("VALIDATION_ERROR", "账号参数必须是对象", 422)
        existing = self._operation(idempotency_key, body)
        if existing is not None:
            return existing
        unknown = set(body) - set(self.MUTABLE_FIELDS)
        if unknown:
            raise APIError("VALIDATION_ERROR", "账号参数包含不支持的字段", 422)
        alias = self._clean_text(body.get("alias"), 80)
        if not alias:
            raise APIError("VALIDATION_ERROR", "账号别名不能为空", 422)
        from .account_selection import RESERVED_ACCOUNT_ALIAS_LIST, is_reserved_account_alias

        if is_reserved_account_alias(alias):
            reserved_text = "、".join(RESERVED_ACCOUNT_ALIAS_LIST)
            raise APIError("VALIDATION_ERROR", f"账号别名不能使用保留策略名称（{reserved_text}）", 422)
        account_id = str(uuid.uuid4())
        drive_account_id, _ = self._validate_drive_account(body.get("drive_account_id"), self_account_id=account_id)
        from .account_health import normalize_disallowed_allocations

        disallowed = normalize_disallowed_allocations(body.get("disallowed_allocations"), strict=True) if "disallowed_allocations" in body else []
        data = {
            "account_id": account_id,
            "alias": alias,
            "enabled": body.get("enabled", True) is not False,
            "allow_allocation": bool(body.get("allow_allocation", False)),
            "disallowed_allocations": disallowed,
            "drive_account_id": drive_account_id,
            "workflows": [self._clean_text(item, 128) for item in body.get("workflows", [])] if isinstance(body.get("workflows", []), list) else [],
            "budget": body.get("budget") if isinstance(body.get("budget"), dict) else {},
            "strategy": self._clean_text(body.get("strategy"), 32, "manual"),
        }
        self.repo.create("accounts", self.owner_id, data, record_id=account_id)
        return self._save_operation(idempotency_key, body, self._public(data), operation="create")

    def update(self, account_id: str, body: dict, idempotency_key: str | None = None) -> dict:
        row = self.require(account_id)
        if row.get("archived"):
            raise APIError("ACCOUNT_ARCHIVED", "请先取消归档再修改账号", 409)
        existing = self._operation(idempotency_key, {"account_id": account_id, **(body or {})})
        if existing is not None:
            return existing
        if not isinstance(body, dict) or not body or set(body) - set(self.MUTABLE_FIELDS):
            raise APIError("VALIDATION_ERROR", "账号修改参数无效", 422)
        patch = dict(body)
        if "alias" in patch:
            patch["alias"] = self._clean_text(patch["alias"], 80)
            if not patch["alias"]:
                raise APIError("VALIDATION_ERROR", "账号别名不能为空", 422)
            from .account_selection import RESERVED_ACCOUNT_ALIAS_LIST, is_reserved_account_alias

            if is_reserved_account_alias(patch["alias"]):
                reserved_text = "、".join(RESERVED_ACCOUNT_ALIAS_LIST)
                raise APIError("VALIDATION_ERROR", f"账号别名不能使用保留策略名称（{reserved_text}）", 422)
        if "enabled" in patch and not isinstance(patch["enabled"], bool):
            raise APIError("VALIDATION_ERROR", "enabled必须为布尔值", 422)
        if "allow_allocation" in patch and not isinstance(patch["allow_allocation"], bool):
            raise APIError("VALIDATION_ERROR", "allow_allocation必须为布尔值", 422)
        if "disallowed_allocations" in patch:
            from .account_health import normalize_disallowed_allocations

            patch["disallowed_allocations"] = normalize_disallowed_allocations(patch["disallowed_allocations"], strict=True)
        if "workflows" in patch and not isinstance(patch["workflows"], list):
            raise APIError("VALIDATION_ERROR", "workflows必须为数组", 422)
        if "drive_account_id" in patch:
            patch["drive_account_id"], _ = self._validate_drive_account(patch["drive_account_id"], self_account_id=account_id)
        if (
            ("drive_account_id" in patch and patch["drive_account_id"] != row.get("drive_account_id"))
            or (patch.get("enabled") is False and row.get("enabled", True) is not False)
        ):
            from .account_lifecycle import protect_encryption_account_mutation

            protect_encryption_account_mutation(self, account_id)
        updated = self.repo.update("accounts", account_id, patch, self.owner_id)
        if "drive_account_id" in patch or "enabled" in patch:
            from .drive_usage import invalidate_drive_usage_cache
            from .native_outputs import invalidate_native_outputs_cache

            invalidate_native_outputs_cache(self.owner_id)
            invalidate_drive_usage_cache(self.owner_id)
        return self._save_operation(idempotency_key, {"account_id": account_id, **body}, self._public(updated), operation="update")

    def disconnect_purpose(
        self,
        account_id: str,
        body: dict | None = None,
        idempotency_key: str | None = None,
        *,
        google_factory=None,
    ) -> dict:
        self.require(account_id)
        raw_body = body or {}
        if not isinstance(raw_body, dict):
            raise APIError("VALIDATION_ERROR", "解除授权参数必须是对象", 422)
        purpose = raw_body.get("purpose")
        if not isinstance(purpose, str) or purpose not in {"colab", "colab_rest", "drive"}:
            raise APIError("GOOGLE_PURPOSE_INVALID", "解绑用途只能是 colab、colab_rest 或 drive", 422)
        revoke_remote = raw_body.get("revoke_remote", None)
        if "revoke_remote" in raw_body and not isinstance(revoke_remote, bool):
            raise APIError("VALIDATION_ERROR", "revoke_remote必须为布尔值", 422)
        confirm_project_scope_revoke = raw_body.get("confirm_project_scope_revoke", False)
        if not isinstance(confirm_project_scope_revoke, bool):
            raise APIError("VALIDATION_ERROR", "confirm_project_scope_revoke必须为布尔值", 422)
        op_body = {"account_id": account_id, "action": "auth_disconnect", **raw_body}
        existing = self._operation(idempotency_key, op_body)
        if existing is not None:
            return existing

        from .account_health import lease_credential_purpose

        unreleased_leases = [
            item
            for item in self._rows("leases")
            if item.get("account_id") == account_id and item.get("state") not in {None, "deleted", "released"}
        ]
        if purpose == "colab_rest":
            rest_leases = [item for item in unreleased_leases if lease_credential_purpose(item) == "colab_rest"]
            if rest_leases:
                raise APIError(
                    "ACCOUNT_ACTIVE_LEASE_EXISTS",
                    "该账号仍有未释放的官方 REST API 租约，请先停止并确认释放后再解绑",
                    409,
                )
        elif purpose == "colab":
            cli_leases = [item for item in unreleased_leases if lease_credential_purpose(item) == "colab"]
            if cli_leases:
                raise APIError(
                    "ACCOUNT_ACTIVE_LEASE_EXISTS",
                    "该账号仍有未释放的 Colab 租约，请先停止并确认释放后再解绑",
                    409,
                )
        elif purpose == "drive":
            from .account_lifecycle import protect_library_storage

            protect_library_storage(self, account_id)

        from .google import GoogleService

        service = google_factory() if callable(google_factory) else GoogleService(self.repo, self.owner_id, account_id=account_id)
        try:
            all_creds = self._rows("credentials")
            target_cred = service._credential(purpose, account_id=account_id, credentials=all_creds)
            if not target_cred:
                result = {
                    "account_id": account_id,
                    "purpose": purpose,
                    "disconnected": False,
                    "remote_confirmed": False,
                    "revoke_remote": False,
                    "status": "not_connected",
                }
                return self._save_operation(idempotency_key, op_body, result, operation="auth_disconnect")
            siblings = service.shared_web_oauth_siblings(
                purpose, account_id=account_id, credential=target_cred, credentials=all_creds,
            )
            shared_project_notice: str | None = None
            if revoke_remote is None:
                if purpose == "colab_rest":
                    effective_revoke = False
                    if any(item.get("purpose") == "drive" for item in siblings):
                        shared_project_notice = "官方 REST API 与 Google Drive 共用同一 GCP OAuth 项目，已默认仅清除本地凭据以保护 Drive 授权"
                elif purpose == "drive" and siblings:
                    effective_revoke = False
                    shared_project_notice = "远端撤销可能影响同一 GCP OAuth 项目下的其他授权，已默认仅清除本地 Drive 凭据"
                else:
                    effective_revoke = True
            else:
                effective_revoke = revoke_remote
            if os.getenv("STUDIO_OFFLINE_TEST") == "1" and not hasattr(self.repo, "commit_credential_refresh_result") and google_factory is None:
                effective_revoke = False

            outcome = service.disconnect(
                purpose,
                revoke_remote=effective_revoke,
                confirm_project_scope_revoke=confirm_project_scope_revoke,
            )
            updated_cred = self.repo.get("credentials", target_cred["id"], self.owner_id) or {}
            remote_confirmed = bool(updated_cred.get("disconnect_remote_confirmed"))
            status = str(updated_cred.get("disconnect_status") or ("local_only" if not effective_revoke else "remote_unconfirmed"))
            result = {
                "account_id": account_id,
                "purpose": purpose,
                "disconnected": bool(outcome),
                "remote_confirmed": remote_confirmed,
                "revoke_remote": bool(effective_revoke),
                "status": status,
                **({"shared_project_notice": shared_project_notice} if shared_project_notice else {}),
                **(
                    {
                        "affected_siblings": [
                            {"account_id": item.get("account_id"), "purpose": item.get("purpose")}
                            for item in siblings
                        ]
                    }
                    if remote_confirmed and siblings
                    else {}
                ),
            }
            return self._save_operation(idempotency_key, op_body, result, operation="auth_disconnect")
        finally:
            close = getattr(service, "close", None)
            if callable(close) and google_factory is None:
                close()

    def disconnect(self, account_id: str, idempotency_key: str | None = None, body: dict | None = None) -> dict:
        self.require(account_id)
        raw_body = body or {}
        if not isinstance(raw_body, dict):
            raise APIError("VALIDATION_ERROR", "解除授权参数必须是对象", 422)
        revoke_remote = raw_body.get("revoke_remote", True)
        if not isinstance(revoke_remote, bool):
            raise APIError("VALIDATION_ERROR", "revoke_remote必须为布尔值", 422)
        confirm_project_scope_revoke = raw_body.get("confirm_project_scope_revoke", False)
        if not isinstance(confirm_project_scope_revoke, bool):
            raise APIError("VALIDATION_ERROR", "confirm_project_scope_revoke必须为布尔值", 422)
        op_body = {"account_id": account_id, **raw_body}
        existing = self._operation(idempotency_key, op_body)
        if existing is not None:
            return existing
        active = [
            item
            for item in self._rows("instances")
            if item.get("account_id") == account_id and item.get("state") in self.ACTIVE_INSTANCE_STATES
        ]
        active += [
            item
            for item in self._rows("leases")
            if item.get("account_id") == account_id and item.get("state") not in {None, "deleted", "released"}
        ]
        if active:
            raise APIError("ACCOUNT_HAS_ACTIVE_RESOURCES", "账号仍有活动资源，停止并确认收尾后再断开", 409)
        from .account_lifecycle import protect_library_storage

        protect_library_storage(self, account_id)
        credential_rows = [row for row in self._rows("credentials") if row.get("account_id") == account_id]
        if os.getenv("STUDIO_OFFLINE_TEST") == "1" and not hasattr(self.repo, "commit_credential_refresh_result"):
            revoke_remote = False
        from .google import GoogleService

        service = GoogleService(self.repo, self.owner_id, account_id=account_id)
        remote_confirmed = revoke_remote
        # Decide before clearing REST, while the shared project is still visible.
        protect_drive = not confirm_project_scope_revoke and bool(service.shared_web_oauth_siblings("drive"))
        for purpose in ("colab_rest", "colab", "drive"):
            had_credential = any(item.get("purpose") == purpose and not item.get("revoked") for item in credential_rows)
            local_only = (purpose == "colab_rest" and not confirm_project_scope_revoke) or (purpose == "drive" and protect_drive)
            effective_revoke = revoke_remote and not local_only
            outcome = service.disconnect(
                purpose,
                revoke_remote=effective_revoke,
                confirm_project_scope_revoke=confirm_project_scope_revoke,
            )
            if had_credential and (not effective_revoke or not outcome):
                remote_confirmed = False
        if not revoke_remote:
            result = {
                "account_id": account_id,
                "disconnected": True,
                "remote_confirmed": False,
                "revoke_remote": False,
                "status": "local_only",
            }
        else:
            result = {
                "account_id": account_id,
                "disconnected": remote_confirmed,
                "remote_confirmed": remote_confirmed,
                "revoke_remote": True,
                "status": "confirmed" if remote_confirmed else "remote_unconfirmed",
            }
        return self._save_operation(idempotency_key, op_body, result, operation="disconnect")

    def delete(self, account_id: str, idempotency_key: str | None = None, *, revoke_remote: bool = True) -> dict:
        if not isinstance(revoke_remote, bool):
            raise APIError("VALIDATION_ERROR", "revoke_remote必须为布尔值", 422)
        body: dict[str, Any] = {"account_id": account_id, "action": "delete"}
        if not revoke_remote:
            body["revoke_remote"] = False
        existing = self._operation(idempotency_key, body)
        if existing is not None:
            return existing
        row = self.require(account_id)
        active = [
            item
            for item in self._rows("instances")
            if item.get("account_id") == account_id and item.get("state") in self.ACTIVE_INSTANCE_STATES
        ] + [
            item
            for item in self._rows("leases")
            if item.get("account_id") == account_id and item.get("state") not in {None, "deleted", "released"}
        ]
        if active:
            raise APIError("ACCOUNT_HAS_ACTIVE_RESOURCES", "账号仍有活动实例或任务，请先停止并确认释放后再删除", 409)
        from .account_lifecycle import protect_library_storage

        protect_library_storage(self, account_id)
        dependents = self._drive_dependents(account_id)
        if dependents:
            names = "、".join(dependents)
            raise APIError(
                "ACCOUNT_DRIVE_IN_USE",
                f"以下账号正在复用该账号的 Google Drive 存储：{names}。请先将它们的 Drive 存储来源切换为其他账号或独立 Drive 后再删除。",
                409,
            )

        credential_rows = [item for item in self._rows("credentials") if item.get("account_id") == account_id]
        # Detach any legacy owner-wide shared OAuth app config before removing the migrated default account.
        if row.get("legacy_default") is True or row.get("legacy_trusted") is True:
            from app.oauth_config_routes import config_id

            dedicated_cfg_id = config_id(self.owner_id, account_id)
            for cred in credential_rows:
                if (
                    cred.get("provider") == "google"
                    and cred.get("purpose") == "oauth_client_config"
                    and not cred.get("revoked")
                    and cred.get("id") != dedicated_cfg_id
                ):
                    self.repo.update("credentials", cred["id"], {"account_id": None}, self.owner_id)

        remote_confirmed = revoke_remote
        if os.getenv("STUDIO_OFFLINE_TEST") == "1":
            for cred in credential_rows:
                if cred.get("purpose") in {"colab", "colab_rest", "drive"}:
                    self.repo.update(
                        "credentials",
                        cred["id"],
                        {
                            "revoked": True,
                            "encrypted_access_token": None,
                            "encrypted_refresh_token": None,
                            "disconnect_status": "local_only" if not revoke_remote else "offline_unconfirmed",
                        },
                        self.owner_id,
                    )
            remote_confirmed = False
        else:
            from .google import GoogleService

            service = GoogleService(self.repo, self.owner_id, account_id=account_id)
            protect_drive = bool(service.shared_web_oauth_siblings("drive"))
            for purpose in ("colab_rest", "colab", "drive"):
                had_credential = any(item.get("purpose") == purpose and not item.get("revoked") for item in credential_rows)
                effective_revoke = revoke_remote and purpose != "colab_rest" and not (purpose == "drive" and protect_drive)
                outcome = service.disconnect(purpose, revoke_remote=effective_revoke)
                if had_credential and (not effective_revoke or not outcome):
                    remote_confirmed = False

        # Remove token/state credentials tied strictly to this account (never touch detached shared oauth_client_config).
        for cred in credential_rows:
            if cred.get("purpose") in {"colab", "colab_rest", "drive", "oauth_state", "_oauth_state"}:
                try:
                    self.repo.delete("credentials", cred["id"], self.owner_id)
                except KeyError:
                    pass

        cleared_defaults: list[str] = []
        store = getattr(self.repo, "store", None)
        if store is not None:
            for key_prefix, label in (("native-api", "原生 ComfyUI API"),):
                setting_id = f"{key_prefix}:{self.owner_id}"
                saved = store.get("settings", setting_id, self.owner_id)
                if not isinstance(saved, dict):
                    continue
                policy = saved.get("policy")
                patch: dict[str, Any] = {}
                if isinstance(policy, dict) and policy.get("account_id") == account_id:
                    next_policy = {**policy, "account_id": None}
                    next_policy["auto_start"] = False
                    next_policy["gpu"] = None
                    patch["policy"] = next_policy
                if saved.get("account_id") == account_id:
                    patch["account_id"] = None
                    patch["auto_start"] = False
                    patch["gpu"] = None
                if patch:
                    if hasattr(store, "admission_lock"):
                        with store.admission_lock(timeout=1.0):
                            store.update("settings", setting_id, patch, self.owner_id)
                    else:
                        store.update("settings", setting_id, patch, self.owner_id)
                    cleared_defaults.append(label)

            from .model_transfer_colab import transfer_settings_id

            transfer_id = transfer_settings_id(self.owner_id)
            transfer_row = self.repo.get("files", transfer_id, self.owner_id)
            if isinstance(transfer_row, dict) and transfer_row.get("account_id") == account_id:
                self.repo.update("files", transfer_id, {"account_id": None}, self.owner_id)
                cleared_defaults.append("模型库云端下载专用账号")

            # Clear CCU balance snapshot & stale anomalies referencing the deleted account.
            from . import ccu

            snapshot_key = ccu._snapshot_key(self.owner_id, account_id)
            try:
                store.delete("settings", snapshot_key, self.owner_id)
            except KeyError:
                pass
            anomaly_key = f"cu-anomalies:{self.owner_id}"
            anomaly_row = store.get("settings", anomaly_key, self.owner_id)
            if isinstance(anomaly_row, dict) and isinstance(anomaly_row.get("items"), list):
                kept = [item for item in anomaly_row["items"] if not (isinstance(item, dict) and item.get("account_id") == account_id)]
                if len(kept) != len(anomaly_row["items"]):
                    store.update("settings", anomaly_key, {"items": kept}, self.owner_id)

        self.repo.delete("accounts", account_id, self.owner_id)
        from .drive_usage import invalidate_drive_usage_cache
        from .native_outputs import invalidate_native_outputs_cache

        invalidate_native_outputs_cache(self.owner_id, store=self.repo, account_id=account_id)
        invalidate_drive_usage_cache(self.owner_id)
        result = {
            "account_id": account_id,
            "deleted": True,
            "remote_confirmed": remote_confirmed,
            "cleared_defaults": cleared_defaults,
        }
        return self._save_operation(idempotency_key, body, result, operation="delete")

    def runtimes(self, account_id: str) -> list[dict]:
        self.require(account_id)
        local = [
            {
                key: item.get(key)
                for key in ("instance_id", "id", "state", "current_job_id", "gpu_reported", "runtime_spec_reported", "last_seen_at", "retention_mode")
                if item.get(key) is not None
            }
            for item in self._rows("instances")
            if item.get("account_id") == account_id
        ]
        if os.getenv("STUDIO_OFFLINE_TEST") == "1":
            return local
        from .colab import GoogleColabProvider

        provider = GoogleColabProvider(self.repo, self.owner_id, account_id=account_id)
        return [{key: row.get(key) for key in ("name", "runtimeSpec", "version") if row.get(key) is not None} for row in provider.list_runtimes()]


__all__ = ["AccountService", "DEFAULT_ACCOUNT_NAMESPACE"]
