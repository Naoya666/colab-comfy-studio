"""Durable model catalog and a bounded, CPU-only transfer queue.

Task-owned scratch preserves download checkpoints across worker restarts. One dedicated
worker owns the queue lock, enabling safe restart/retry across API processes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

import httpx

from app.config import settings
from app.filelocks import file_lock
from app.security import decrypt_secret, encrypt_secret

from . import model_dependencies as deps
from .drive import _RETRYABLE_STATUSES, DriveError, DriveStorage, _DriveSessionExpired, _DriveTransportError
from .model_sources import (
    SAFE_EXTENSIONS,
    SHA,
    ModelError,
    SourceHTTP,
    Sources,
    filename,
    https_url,
    is_controlled_upscale_extension,
    is_ultralytics_model_type,
    normalize_hf_repo_type,
    normalize_source_url,
    relative_path,
    validate_controlled_upscale_source,
    validate_weight_file,
    validate_weight_prefix,
)

ACTIVE = {"pending", "downloading", "verifying", "uploading"}
BUFFER = 1024 ** 2
CHECKPOINT_BYTES = 256 * BUFFER
UPLOAD_CHUNK = 64 * BUFFER
CHUNK_ALIGNMENT = 256 * 1024
STREAM_UPLOAD_CHUNK = 16 * 1024 * 1024  # 16 MiB (64 x 256 KiB), zero-disk resumable stream chunk
STREAM_READ_BYTES = 512 * 1024
FIELDS = "id,name,size,mimeType,trashed,md5Checksum,sha256Checksum,appProperties"


def external_source(row):
    if "external_source" in row:
        return row["external_source"]
    if row.get("download_url"):
        return {"url": row.get("original_source_url") or row.get("source_url") or row["download_url"],
                "download_url": row["download_url"],
                "status": row.get("source_verification") or "unverified"}
    return None


class ModelLibrary:
    def __init__(self, repo, owner, *, drive=None, http=None):
        self.repo, self.owner = repo, owner
        self._drive, self._http = drive, http
        self._owns_drive = drive is None

    @property
    def drive(self):
        if self._drive is None:
            self._drive = DriveStorage(
                {"id": "model-library", "owner_id": self.owner},
                self.repo,
                account_id=self.storage_settings().get("account_id"),
                timeout=httpx.Timeout(30.0, read=180.0, write=180.0),
            )
        return self._drive

    def _drive_for_account(self, account_id: str | None) -> tuple[DriveStorage, bool]:
        """Return ``(drive, owns_drive)`` pinned to ``account_id``'s physical Drive when specified (§5.4)."""
        clean_acct = str(account_id or "").strip() or None
        if self._drive is not None and (not clean_acct or getattr(self._drive, "account_id", None) == clean_acct):
            return self._drive, False
        if clean_acct:
            try:
                physical = DriveStorage.for_physical_account(
                    self.repo,
                    self.owner,
                    clean_acct,
                    job_id="model-library",
                    timeout=httpx.Timeout(30.0, read=180.0, write=180.0),
                )
                return physical, True
            except Exception:
                if clean_acct != self.storage_account():
                    raise
        return self.drive, False

    @property
    def http(self):
        if self._http is None:
            self._http = SourceHTTP(self.tokens())
        return self._http

    def close(self):
        if self._http:
            self._http.close()
        if self._drive and self._owns_drive and self._drive._owns_client:
            self._drive.client.close()

    def models(self):
        return self.repo.list("model_library", self.owner)

    def get(self, ident):
        value = self.repo.get("model_library", ident, self.owner)
        if not value:
            raise ModelError("模型不存在或不属于当前用户")
        return value

    def update(self, ident, **changes):
        return self.repo.update("model_library", ident, changes, self.owner)

    def storage_settings(self):
        ident = hashlib.sha256(f"model-storage:{self.owner}".encode()).hexdigest()
        return self.repo.get("files", ident, self.owner) or {"account_id": None}

    def save_storage(self, account_id):
        from .accounts import AccountService
        if account_id is not None and not self.repo.get("accounts", account_id, self.owner):
            raise ModelError("Drive 存储账号不存在或不属于当前用户")
        resolved = AccountService(self.repo, self.owner).resolve_drive_account_id(account_id)
        old = self.storage_settings()
        if old.get("account_id") != resolved:
            if self.models():
                raise ModelError("已有模型索引，不能直接切换存储账号；请先迁移文件与索引")
            if hasattr(self.repo, "store"):
                from .train_repository import TrainRepository

                train_repo = TrainRepository(self.repo.store)
                dataset_count = train_repo.count_active_datasets(self.owner)
                if dataset_count > 0:
                    raise ModelError(f"已有 {dataset_count} 个炼丹数据集存储于当前 Drive，不能直接切换存储账号")
                run_count = train_repo.count_uncleaned_train_runs(self.owner)
                if run_count > 0:
                    raise ModelError(f"已有 {run_count} 条未清理的炼丹记录存储于当前 Drive，不能直接切换存储账号")
                session_count = train_repo.count_active_fizgig_sessions(self.owner)
                if session_count > 0:
                    raise ModelError(f"已有 {session_count} 个活跃的原生 Fizgig 会话绑定当前 Drive，不能直接切换存储账号")
                from .account_lifecycle import _find_active_drive_encryption_protections
                from .drive_account_migration import assert_no_active_account_migration

                try:
                    assert_no_active_account_migration(
                        self.repo.store, self.owner, account_id=resolved, operation="account_mutation"
                    )
                except Exception as exc:
                    raise ModelError(getattr(exc, "message", str(exc))) from exc

                old_acct = old.get("account_id") or AccountService.default_account_id(self.owner)
                if old_acct:
                    with self.repo.store.db_lock(), self.repo.store.Session() as session:
                        enc_subdirs, enc_jobs = _find_active_drive_encryption_protections(session, self.owner, old_acct)
                    if enc_subdirs or enc_jobs:
                        raise ModelError("当前 Drive 账号已启用客户端加密或存在进行中的加密迁移任务，不能直接切换存储账号")
        ident = hashlib.sha256(f"model-storage:{self.owner}".encode()).hexdigest()
        data = {"kind": "model_library_storage", "account_id": resolved}
        if old.get("id"):
            saved = self.repo.update("files", ident, data, self.owner)
        else:
            saved = self.repo.create("files", self.owner, data, record_id=ident)
        from .drive_usage import invalidate_drive_usage_cache
        from .native_outputs import invalidate_native_outputs_cache

        invalidate_native_outputs_cache(self.owner)
        invalidate_drive_usage_cache(self.owner)
        return saved

    def storage_account(self):
        from .accounts import AccountService

        accounts = AccountService(self.repo, self.owner)
        account = (getattr(self._drive, "account_id", None) if self._drive
                   else accounts.resolve_drive_account_id(self.storage_settings().get("account_id")))
        return account or accounts.default_account_id(self.owner)

    def transfer_settings(self):
        from .model_transfer_colab import normalize_transfer_settings, transfer_settings_id

        ident = transfer_settings_id(self.owner)
        row = self.repo.get("files", ident, self.owner)
        return normalize_transfer_settings(row)

    def save_transfer_settings(self, body):
        from .model_transfer_colab import (
            normalize_transfer_settings,
            transfer_settings_id,
            validate_transfer_settings,
        )

        validated = validate_transfer_settings(self.repo, self.owner, body)
        ident = transfer_settings_id(self.owner)
        old = self.repo.get("files", ident, self.owner)
        data = {"kind": "model_library_transfer", **validated}
        if old:
            saved = self.repo.update("files", ident, data, self.owner)
        else:
            saved = self.repo.create("files", self.owner, data, record_id=ident)
        return normalize_transfer_settings(saved)

    def transfer_instance(self):
        from .model_transfer_colab import get_active_transfer_instance

        return get_active_transfer_instance(self.repo, self.owner)

    def stop_transfer_instance(self):
        from .model_transfer_colab import stop_transfer_instance

        return stop_transfer_instance(self.repo, self.owner)

    def tokens(self):
        result = {}
        for row in self.repo.list("credentials", self.owner):
            if row.get("kind") == "model_source":
                result[row["source"]] = decrypt_secret(row["encrypted_secret"])
        return result

    def token_status(self):
        rows = self.repo.list("credentials", self.owner)
        return {s: any(r.get("kind") == "model_source" and r.get("source") == s for r in rows)
                for s in ("huggingface", "civitai")}

    def save_token(self, source, value):
        if source not in {"huggingface", "civitai"} or not isinstance(value, str) or len(value) > 4096:
            raise ModelError("下载源或凭据格式无效")
        ident = hashlib.sha256(f"model-token:{self.owner}:{source}".encode()).hexdigest()
        old = self.repo.get("credentials", ident, self.owner)
        if not value:
            if old:
                self.repo.store.delete("gpu_credentials", ident, self.owner)
        elif old:
            self.repo.update("credentials", ident, {"encrypted_secret": encrypt_secret(value)}, self.owner)
        else:
            self.repo.create("credentials", self.owner, {"kind": "model_source", "source": source,
                                                       "encrypted_secret": encrypt_secret(value)}, record_id=ident)
        return self.token_status()

    def resolve(self, body):
        files = Sources(self.http).resolve(body)
        if body.get("url") and not body.get("sha256") and not body.get("hash") and not body.get("repo_id"):
            return [{**item, "original_source_url": normalize_source_url(body["url"])} for item in files]
        return files

    def bind_external_source(self, row, url):
        if url is None or url == "":
            if row.get("state") == "remote_only" and not row.get("drive_file_id"):
                raise ModelError("仅外链虚拟模型必须保留外部下载链接，如需移除请删除该模型索引")
            return None
        original = normalize_source_url(url)
        choices = self.resolve({"url": original, "filename": row["filename"], "model_type": row.get("model_type")})
        known_hash = row.get("sha256") or row.get("expected_sha256")
        known_size = row.get("size") or row.get("expected_size")
        compatible = [
            item for item in choices
            if (not known_hash or item.get("expected_sha256") in {None, known_hash})
            and (not known_size or item.get("expected_size") in {None, known_size})
        ]
        exact = [item for item in compatible if known_hash and item.get("expected_sha256") == known_hash]
        selected = exact or [item for item in compatible if item["filename"] == row["filename"]]
        if len(selected) != 1:
            raise ModelError("来源文件不匹配或版本有歧义，请提供具体文件链接并核对 SHA-256 和大小")
        if is_controlled_upscale_extension(row["filename"]):
            validate_controlled_upscale_source(selected[0]["download_url"], source=selected[0].get("source"))
        return {"url": original, "download_url": selected[0]["download_url"],
                "status": "verified" if exact and row.get("state") == "ready" and row.get("sha256") else "unverified"}

    def add(self, data):
        category = data.get("model_type")
        if category not in deps.directories():
            raise ModelError("请选择模型类型（可通过 MODEL_LIBRARY_DIRECTORIES 扩展）")
        name = filename(data.get("filename"), model_type=category)
        legacy_target = relative_path(data["legacy_target"]) if data.get("legacy_target") else None
        legacy_split = deps.split_target_path(legacy_target) if legacy_target else None
        legacy_rel = legacy_split[1] if legacy_split else (legacy_target.split("/", 1)[-1] if legacy_target else None)
        model_path = relative_path(data.get("relative_path") or (legacy_rel or name))
        if PurePosixPath(model_path).name != name:
            raise ModelError("模型相对路径必须以所登记的文件名结尾")
        expected = data.get("expected_sha256")
        if expected is not None and (not isinstance(expected, str) or not SHA.fullmatch(expected)):
            raise ModelError("预期 SHA-256 必须为完整 64 位十六进制值")
        size = data.get("expected_size")
        if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size <= 0):
            raise ModelError("预期大小必须为正整数字节数")
        reported_size = data.get("reported_size")
        if reported_size is not None:
            if isinstance(reported_size, bool) or not isinstance(reported_size, int) or reported_size < 0:
                raise ModelError("报告大小必须为非负整数字节数")
            if reported_size == 0:
                reported_size = None
        source = data.get("source") or "https"
        if source not in {"https", "huggingface", "civitai", "drive", "upload", "legacy_cache"}:
            raise ModelError("不支持的模型来源")
        remote_only = bool(data.get("remote_only"))
        if remote_only and source in {"drive", "upload", "legacy_cache"}:
            raise ModelError("仅下载链接来源支持绑定为虚拟模型（不下载到 Drive）")
        account = self.storage_account()
        if hasattr(self.repo, "store"):
            from .drive_account_migration import assert_no_active_account_migration

            assert_no_active_account_migration(
                self.repo.store, self.owner, account_id=account, operation="business_write"
            )
        # All source fields are selected explicitly: never persist arbitrary client metadata/tokens.
        row = {"display_name": str(data.get("display_name") or name)[:300], "filename": name,
               "model_type": category, "relative_path": model_path, "drive_account_id": account, "architecture": str(data.get("architecture") or "unknown")[:120],
               "expected_sha256": expected.lower() if expected else None, "sha256": None,
               "expected_size": size, "reported_size": reported_size, "size": None, "source": source,
               "source_url": https_url(data["source_url"]) if data.get("source_url") else None,
               "original_source_url": https_url(data["original_source_url"]) if data.get("original_source_url") else None,
               "download_url": https_url(data["download_url"]) if data.get("download_url") else None,
               "source_identity": {}, "state": "remote_only" if remote_only else "pending", "error": None,
               "version_name": str(data.get("version_name") or "")[:200],
               "trigger_words": [str(x)[:200] for x in (data.get("trigger_words") or [])[:100]],
               "tags": [], "last_used_at": None, "managed_file": False,
               "legacy_target": legacy_target}
        identity = data.get("source_identity") or {}
        if not isinstance(identity, dict):
            raise ModelError("来源身份格式无效")
        keys = {"huggingface": ("repo_type", "repo_id", "revision", "filename"), "civitai": ("model_id", "version_id", "file_id")}.get(source, ())
        row["source_identity"] = {k: identity[k] for k in keys if k in identity}
        if source == "huggingface" and row["source_identity"].get("repo_type") in {None, "", "model", "models"}:
            row["source_identity"].pop("repo_type", None)
        elif source == "huggingface" and "repo_type" in row["source_identity"]:
            row["source_identity"]["repo_type"] = normalize_hf_repo_type(row["source_identity"]["repo_type"])
        if source in {"drive", "upload", "legacy_cache"}:
            if is_controlled_upscale_extension(name) and not is_ultralytics_model_type(category):
                raise ModelError("受控 .pt/.pth 超分模型仅允许通过受信任下载来源导入，禁止直接上传或导入未经验证的文件")
            file_id = data.get("drive_file_id")
            if not isinstance(file_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", file_id):
                raise ModelError("Drive 文件 ID 无效；drive.file 授权只能访问当前应用可见文件")
            row["drive_file_id"] = file_id
            row["state"] = "unverified"
        elif not row["download_url"]:
            raise ModelError("缺少下载来源，请先解析并选择文件")
        elif is_controlled_upscale_extension(name):
            validate_controlled_upscale_source(row["download_url"], source=source)
        identity_key = None
        if expected:
            identity_key = f"sha256:{expected.lower()}"
        elif row["source_identity"] and source in {"huggingface", "civitai"}:
            from .hashing import digest
            identity_key = source + ":" + digest(row["source_identity"])
        elif row.get("drive_file_id"):
            identity_key = "drive:" + row["drive_file_id"]
        row_origin = row.get("original_source_url") or row.get("source_url") or row.get("download_url")
        record_id = hashlib.sha256(
            json.dumps([self.owner, account, category, model_path, identity_key, row_origin, row.get("drive_file_id")]).encode()
        ).hexdigest() if identity_key else None
        def _maybe_mark_remote_only(existing):
            if (
                remote_only
                and existing.get("state") in {"pending", "failed"}
                and not existing.get("drive_file_id")
                and existing.get("download_url")
                and not any(
                    t.get("model_id") == existing["id"] and t.get("state") in ACTIVE
                    for t in self.repo.list("model_downloads", self.owner)
                )
            ):
                return self.update(existing["id"], state="remote_only", error=None)
            return existing

        if expected:
            from .accounts import AccountService

            legacy_account = AccountService.default_account_id(self.owner)
            for existing in self.models():
                if (existing["model_type"] == category and (existing.get("relative_path") or existing["filename"]) == model_path
                        and (existing.get("drive_account_id") or legacy_account) == account
                        and (existing.get("original_source_url") or existing.get("source_url") or existing.get("download_url")) == row_origin
                        and expected.lower() in {existing.get("expected_sha256"), existing.get("sha256")}
                        and (not row.get("drive_file_id") or row["drive_file_id"] == existing.get("drive_file_id"))):
                    return _maybe_mark_remote_only(existing)
        try:
            return self.repo.create("model_library", self.owner, row, record_id=record_id)
        except ValueError:
            existing = self.repo.get("model_library", record_id, self.owner) if record_id else None
            if existing:
                return _maybe_mark_remote_only(existing)
            raise

    def reference_analysis(self, *, account_id: str | None = None, force_refresh: bool = False) -> dict:
        from .drive_storage_governance import analyze_model_references

        return analyze_model_references(
            self.repo,
            self.owner,
            account_id=account_id,
            models=self.models(),
            force_refresh=force_refresh,
        )

    def references(self, ident):
        analysis = self.reference_analysis()
        entry = (analysis.get("by_model") or {}).get(ident) or {}
        return list(entry.get("active_references") or [])

    def reference_counts(self):
        return {}

    def enqueue(self, ident, action="prepare"):
        model = self.get(ident)
        if action not in {"prepare", "verify"}:
            raise ModelError("未知模型任务操作")
        if model.get("state") == "offloading":
            raise ModelError("该模型正在卸载 Drive 物理文件或等待对账，暂时不能启动下载或校验任务")
        if action == "verify" and model.get("state") == "remote_only" and not model.get("drive_file_id"):
            raise ModelError("该模型仅绑定外部链接、尚未写入 Drive，请先执行「缓存到 Drive」")
        if hasattr(self.repo, "store"):
            from .drive_account_migration import assert_no_active_account_migration

            assert_no_active_account_migration(
                self.repo.store,
                self.owner,
                account_id=model.get("drive_account_id") or model.get("account_id") or self.storage_account(),
                operation="business_write",
            )
        with self.repo.store.admission_lock() as acquired:
            if not acquired:
                raise ModelError("模型队列繁忙，请重试")
            existing = next((t for t in self.repo.list("model_downloads", self.owner)
                             if t["model_id"] == ident and t.get("state") in ACTIVE), None)
            if existing:
                return existing
            restore_remote_only = bool(
                model.get("state") == "remote_only" and not model.get("drive_file_id") and model.get("download_url")
            )
            failed = next((t for t in self.repo.list("model_downloads", self.owner)
                           if t["model_id"] == ident and t.get("state") == "failed" and t.get("action") == action), None)
            if failed:
                task = self.repo.update(
                    "model_downloads",
                    failed["id"],
                    {
                        "state": "pending",
                        "error": None,
                        "cancel_requested": False,
                        "restore_remote_only": restore_remote_only or bool(failed.get("restore_remote_only")),
                    },
                    self.owner,
                )
                self.update(ident, state="pending", error=None)
                return task
            task = self.repo.create("model_downloads", self.owner,
                                    {"model_id": ident, "action": action, "state": "pending", "bytes": 0,
                                     "original_source_url": model.get("original_source_url") or model.get("source_url") or model.get("download_url"),
                                     "restore_remote_only": restore_remote_only,
                                     "total": None, "speed": None, "error": None, "attempt": 0, "cancel_requested": False})
            self.update(ident, state="pending", error=None)
            return task

    def cancel(self, task_id):
        task = self.repo.get("model_downloads", task_id, self.owner)
        if not task:
            raise ModelError("任务不存在")
        if task.get("state") not in ACTIVE:
            return task
        # Worker observes cancellation at every chunk; pending tasks cancel immediately.
        patch = {"cancel_requested": True}
        if task["state"] == "pending":
            patch["state"] = "cancelled"
            model_row = self.repo.get("model_library", task["model_id"], self.owner) or {}
            fallback_state = (
                "remote_only"
                if task.get("restore_remote_only") and not model_row.get("drive_file_id") and model_row.get("download_url")
                else "failed"
            )
            self.update(task["model_id"], state=fallback_state, error="模型准备已取消，可重试")
        return self.repo.update("model_downloads", task_id, patch, self.owner)

    def metadata(self, file_id, *, drive_account_id: str | None = None):
        drive, owns = self._drive_for_account(drive_account_id)
        try:
            response = drive._request("GET", drive.base_url + "/files/" + quote(file_id, safe=""), params={"fields": FIELDS})
            if response.status_code == 404:
                raise ModelError("Drive 文件不存在，请重新导入或下载")
            meta = drive._ensure_ok(response, "模型元数据读取")
            if meta.get("trashed") or meta.get("mimeType", "").startswith("application/vnd.google-apps.") or int(meta.get("size") or 0) <= 0:
                raise ModelError("Drive 模型文件为空、已删除或是非权重文件")
            return meta
        finally:
            if owns:
                drive.close()

    def read_drive_prefix(self, file_id: str, max_bytes: int = 64, *, drive_account_id: str | None = None) -> bytes:
        cap = max(1, int(max_bytes))
        drive, owns = self._drive_for_account(drive_account_id)
        try:
            response = drive._request(
                "GET",
                drive.base_url + "/files/" + quote(file_id, safe=""),
                params={"alt": "media"},
                headers={
                    "Range": f"bytes=0-{cap - 1}",
                    "Accept": "*/*",
                    "Accept-Encoding": "identity",
                },
            )
            if response.status_code == 404:
                raise ModelError("Drive 文件不存在，请重新导入或下载")
            if response.status_code not in (200, 206):
                raise ModelError(f"Drive 模型文件头校验失败（HTTP {response.status_code}）")
            return (response.content or b"")[:cap]
        finally:
            if owns:
                drive.close()

    def check_remote(self, ident):
        row = self.get(ident)
        if not row.get("drive_file_id"):
            raise ModelError("模型尚未写入 Drive，请先准备模型")
        try:
            meta = self.metadata(row["drive_file_id"], drive_account_id=row.get("drive_account_id"))
        except ModelError:
            self.update(ident, state="missing", error="Drive 文件缺失，请重新下载或导入")
            raise
        if row.get("size") != int(meta["size"]) or (row.get("drive_md5") and row["drive_md5"] != meta.get("md5Checksum")):
            return self.update(ident, state="unverified", error="Drive 文件已变化，请重新校验")
        return row

    def upload_session(self, name, size, origin, *, model_type=None):
        filename(name, model_type=model_type)
        if hasattr(self.repo, "store"):
            from .drive_account_migration import assert_no_active_account_migration

            assert_no_active_account_migration(
                self.repo.store, self.owner, account_id=self.storage_account(), operation="business_write"
            )
        if not isinstance(size, int) or isinstance(size, bool) or not 0 < size <= max_file_bytes():
            raise ModelError("文件大小超过模型上传限制")
        folder = self.drive.model_cache()["folder_id"]
        parent = self.drive._folder("library-uploads", folder)
        response = self.drive._request("POST", self.drive.upload_url + "/files",
                                       params={"uploadType": "resumable", "fields": "id,name,size"},
                                       json_body={"name": name, "parents": [parent]},
                                       headers={"X-Upload-Content-Type": "application/octet-stream",
                                                "X-Upload-Content-Length": str(size), "Origin": origin})
        location = response.headers.get("location") or ""
        if response.status_code >= 300 or urlsplit(location).hostname not in {"www.googleapis.com", "content.googleapis.com"} or urlsplit(location).scheme != "https":
            raise ModelError("Drive 分块上传会话创建失败，请重新授权 Drive 后重试")
        return {"upload_url": location, "chunk_size": 8 * 1024 * 1024}

    def inspect_workflow(self, payload):
        if isinstance(payload, dict) and set(payload.keys()) == {"url"}:
            from .workflow_sources import fetch_workflow_source

            fetched = fetch_workflow_source(self.http, payload["url"])
            extra_warnings: list[str] = []
            if fetched["kind"] == "png":
                extracted = fetched["image_extraction"]
                extra_warnings = [
                    w for w in (extracted.get("warnings") or [])
                    if "无法可靠自动转换为 API prompt" not in w
                ]
                inspect_payload = {
                    "workflow": extracted.get("workflow"),
                    "prompt": extracted.get("prompt"),
                }
            else:
                extra_warnings = list(fetched.get("warnings") or [])
                inspect_payload = fetched["payload"]
            result = deps.inspect_workflow(inspect_payload, self.models())
            from . import native_presets
            native_presets.enrich_dependency_sources(result.get("dependencies") or [])
            if extra_warnings:
                result["warnings"] = [*extra_warnings, *(result.get("warnings") or [])]
            result["source_name"] = fetched["source_name"]
            result["source_host"] = fetched["source_host"]
            if fetched.get("note"):
                result["source_note"] = fetched["note"]
            return result
        result = deps.inspect_workflow(payload, self.models())
        from . import native_presets
        native_presets.enrich_dependency_sources(result.get("dependencies") or [])
        return result

    def delete(self, ident, *, confirm_references=False, delete_file=False):
        row = self.get(ident)
        if hasattr(self.repo, "store"):
            from .drive_account_migration import assert_no_active_account_migration

            assert_no_active_account_migration(
                self.repo.store,
                self.owner,
                account_id=row.get("drive_account_id") or row.get("account_id") or self.storage_account(),
                operation="business_write",
            )
        if any(t["model_id"] == ident and t.get("state") in ACTIVE for t in self.repo.list("model_downloads", self.owner)):
            raise ModelError("请先取消模型准备任务并等待停止")
        if delete_file and row.get("drive_file_id"):
            if not row.get("managed_file"):
                raise ModelError("外部导入/历史缓存文件仅允许移除索引，请在 Drive 手动管理原文件")
            if any(m["id"] != ident and m.get("drive_file_id") == row["drive_file_id"] for m in self.models()):
                raise ModelError("该物理文件仍被其他模型索引共享，不能删除")
            drive, owns = self._drive_for_account(row.get("drive_account_id"))
            try:
                response = drive._request("PATCH", drive.base_url + "/files/" + quote(row["drive_file_id"]), json_body={"trashed": True})
                drive._ensure_ok(response, "模型删除")
            finally:
                if owns:
                    drive.close()
        self.repo.store.delete("gpu_model_library", ident, self.owner)
        return {"removed": ident, "references": 0}

    def deduplicate_physical_records(self, *, dry_run: bool = True) -> dict:
        """Detect and optionally merge ready library index rows that point to the exact same physical file.

        Only merges rows sharing identical (drive_account_id, model_type, relative_path, drive_file_id, sha256)
        with no active transfer tasks. Never deletes or trashes the shared Drive file.
        """
        from .accounts import AccountService

        def _execute() -> dict:
            models = self.models()
            ref_counts = self.reference_counts()
            active_model_ids = {
                t.get("model_id")
                for t in self.repo.list("model_downloads", self.owner)
                if t.get("state") in ACTIVE and t.get("model_id")
            }
            default_acct = AccountService.default_account_id(self.owner)
            buckets: dict[tuple[str, str, str, str, str], list[dict]] = {}
            for m in models:
                if m.get("state") != "ready":
                    continue
                did = str(m.get("drive_file_id") or "").strip()
                sha = str(m.get("sha256") or "").strip().lower()
                if not did or not SHA.fullmatch(sha):
                    continue
                acct = str(m.get("drive_account_id") or default_acct or "")
                mtype = str(m.get("model_type") or "")
                rel = str(m.get("relative_path") or m.get("filename") or "").strip().replace("\\", "/").lstrip("/")
                if not mtype or not rel:
                    continue
                buckets.setdefault((acct, mtype, rel, did, sha), []).append(m)

            def _keeper_rank(row: dict) -> tuple:
                return (
                    0 if row.get("managed_file") else 1,
                    -int(ref_counts.get(row["id"], 0)),
                    0 if row.get("source_verification") == "verified" else 1,
                    0 if row.get("source_identity") else 1,
                    0 if (row.get("source_url") or row.get("download_url")) else 1,
                    str(row.get("created_at") or ""),
                    str(row.get("id") or ""),
                )

            groups: list[dict] = []
            skipped_active = 0
            dup_to_keeper: dict[str, str] = {}
            removed_ids: list[str] = []

            for (acct, mtype, rel, did, sha), members in sorted(buckets.items()):
                if len(members) <= 1:
                    continue
                if any(m["id"] in active_model_ids for m in members):
                    skipped_active += 1
                    continue
                ordered = sorted(members, key=_keeper_rank)
                keeper = ordered[0]
                dups = ordered[1:]
                dup_ids = [d["id"] for d in dups]
                for did_dup in dup_ids:
                    dup_to_keeper[did_dup] = keeper["id"]

                if not dry_run:
                    patch: dict = {}
                    merged_tags = list(dict.fromkeys([*(keeper.get("tags") or []), *(t for d in dups for t in (d.get("tags") or []))]))
                    if merged_tags != list(keeper.get("tags") or []):
                        patch["tags"] = merged_tags[:100]
                    merged_triggers = list(
                        dict.fromkeys([*(keeper.get("trigger_words") or []), *(t for d in dups for t in (d.get("trigger_words") or []))])
                    )
                    if merged_triggers != list(keeper.get("trigger_words") or []):
                        patch["trigger_words"] = merged_triggers[:100]
                    if (keeper.get("architecture") in {None, "", "unknown"}):
                        alt_arch = next((d.get("architecture") for d in dups if d.get("architecture") not in {None, "", "unknown"}), None)
                        if alt_arch:
                            patch["architecture"] = alt_arch
                    for field in ("source_identity", "source_url", "original_source_url", "download_url", "external_source"):
                        if not keeper.get(field):
                            alt_val = next((d.get(field) for d in dups if d.get(field)), None)
                            if alt_val:
                                patch[field] = copy.deepcopy(alt_val)
                    if patch:
                        self.update(keeper["id"], **patch)
                    for dup_id in dup_ids:
                        self.repo.store.delete("gpu_model_library", dup_id, self.owner)
                        removed_ids.append(dup_id)

                groups.append(
                    {
                        "model_type": mtype,
                        "relative_path": rel,
                        "filename": keeper.get("filename"),
                        "drive_file_id": did,
                        "sha256": sha,
                        "keeper_id": keeper["id"],
                        "duplicate_ids": dup_ids,
                        "redundant_count": len(dup_ids),
                    }
                )

            rebound_deps = 0
            rebound_models = 0

            return {
                "dry_run": bool(dry_run),
                "duplicate_group_count": len(groups),
                "total_redundant_records": sum(g["redundant_count"] for g in groups),
                "skipped_active_groups": skipped_active,
                "removed_record_ids": removed_ids,
                "rebound_dependency_records": rebound_deps,
                "rebound_registered_models": rebound_models,
                "groups": groups,
            }

        if dry_run:
            return _execute()
        with self.repo.store.admission_lock() as acquired:
            if not acquired:
                raise ModelError("模型库正在执行其他变更操作，请稍后重试")
            return _execute()

    def _read_drive_prefix_bytes(self, drive, file_id: str, max_bytes: int = 64) -> bytes:
        """Read first <=64 bytes of a Drive file using HTTP Range for .safetensors magic header validation."""
        response = drive._request(
            "GET",
            f"{drive.base_url}/files/{quote(file_id, safe='')}",
            params={"alt": "media"},
            headers={"Range": f"bytes=0-{max(0, int(max_bytes) - 1)}", "Accept": "application/octet-stream"},
        )
        if response.status_code not in (200, 206):
            raise ModelError(f"无法读取待入库权重头部以核验格式（HTTP {response.status_code}）")
        return bytes(response.content[:max_bytes])

    def _find_by_sha_object(self, drive, parent_folder_id: str, sha: str, expected_size: int | None = None) -> dict | None:
        query = f"'{drive._q(parent_folder_id)}' in parents and trashed = false and name = '{sha}'"
        response = drive._request(
            "GET",
            drive.base_url + "/files",
            params={"q": query, "pageSize": "10", "fields": f"files({FIELDS})"},
        )
        data = drive._ensure_ok(response, "模型去重查询")
        for entry in data.get("files") or []:
            if not isinstance(entry, dict) or entry.get("trashed"):
                continue
            remote_sha = str(entry.get("sha256Checksum") or (entry.get("appProperties") or {}).get("studio_sha256") or "").lower()
            try:
                remote_size = int(entry.get("size") or 0)
            except (TypeError, ValueError):
                remote_size = 0
            if remote_sha and remote_sha != sha:
                continue
            if expected_size is not None and remote_size > 0 and remote_size != expected_size:
                continue
            if entry.get("id"):
                return entry
        return None

    def copy_and_register_from_drive_file(
        self,
        *,
        source_file_id: str,
        filename_value: str,
        display_name: str | None = None,
        relative_path_value: str | None = None,
        architecture: str = "anima",
        trigger_words: list[str] | None = None,
        expected_sha256: str | None = None,
        expected_size: int | None = None,
        training_run_id: str | None = None,
        training_checkpoint_id: str | None = None,
        drive_account_id: str | None = None,
        idempotency_key: str | None = None,
        verify_prefix: bool = True,
    ) -> dict:
        """Two-phase idempotent LoRA promotion: COPY-only to models/by-sha256 + verify -> DB ready.

        Never moves or deletes the source checkpoint in ``training-runs/``.
        If Phase A (Drive copy) succeeds and Phase B (DB commit) fails, retrying with the same
        ``idempotency_key`` (or same sha256) reuses the already-copied verified Drive object.
        """
        if not isinstance(source_file_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", source_file_id):
            raise ModelError("源 Drive 文件 ID 无效")
        clean_name = filename(filename_value, model_type="loras")
        if PurePosixPath(clean_name).suffix.lower() != ".safetensors":
            raise ModelError("炼丹入库仅允许 .safetensors 安全权重文件")
        model_rel_path = relative_path(relative_path_value or clean_name)
        if PurePosixPath(model_rel_path).name != clean_name:
            raise ModelError("模型相对路径必须以文件名结尾")

        target_account = drive_account_id or self.storage_account()
        if hasattr(self.repo, "store"):
            from .drive_account_migration import assert_no_active_account_migration

            assert_no_active_account_migration(
                self.repo.store, self.owner, account_id=target_account, operation="business_write"
            )
        if drive_account_id and self._drive is None:
            drive = DriveStorage(
                {"id": "model-library-promote", "owner_id": self.owner},
                self.repo,
                account_id=drive_account_id,
                timeout=httpx.Timeout(30.0, read=180.0, write=180.0),
            )
            owns_drive = True
        else:
            drive = self.drive
            owns_drive = False

        try:
            # Phase A: Inspect source, validate .safetensors header + size + sha256, COPY (never move)
            src_resp = drive._request(
                "GET",
                f"{drive.base_url}/files/{quote(source_file_id, safe='')}",
                params={"fields": FIELDS},
            )
            src_meta = drive._ensure_ok(src_resp, "源检查点读取")
            if src_meta.get("trashed"):
                raise ModelError("源检查点文件已在 Drive 中被删除")
            try:
                src_size = int(src_meta.get("size") or expected_size or 0)
            except (TypeError, ValueError) as exc:
                raise ModelError("源检查点文件大小无效") from exc
            if src_size <= 0:
                raise ModelError("源检查点文件为空，无法入库")
            if expected_size is not None and src_size != int(expected_size):
                raise ModelError(f"源检查点大小不匹配（预期 {expected_size}，实际 {src_size}）")

            remote_sha = str(src_meta.get("sha256Checksum") or "").strip().lower()
            exp_sha = str(expected_sha256 or "").strip().lower()
            if exp_sha and not SHA.fullmatch(exp_sha):
                raise ModelError("预期 SHA-256 格式无效")
            if remote_sha and exp_sha and remote_sha != exp_sha:
                raise ModelError("源检查点 SHA-256 校验不匹配")
            resolved_sha = remote_sha or exp_sha
            if not resolved_sha or not SHA.fullmatch(resolved_sha):
                raise ModelError("缺少有效的 SHA-256 校验值，无法入库模型库")

            if verify_prefix:
                import struct

                prefix = self._read_drive_prefix_bytes(drive, source_file_id, 64)
                validate_weight_prefix(prefix, clean_name, src_size, model_type="loras")
                if len(prefix) < 9:
                    raise ModelError("无效的 .safetensors 文件头（文件过短）")
                header_len = struct.unpack("<Q", prefix[:8])[0]
                if header_len <= 0 or header_len > 100 * 1024 * 1024 or (8 + header_len) > src_size:
                    raise ModelError("无效的 .safetensors 魔数头长度，已拒绝入库")
                if prefix[8:9] != b"{":
                    raise ModelError("无效的 .safetensors JSON 头部起始标记，已拒绝入库")

            # Ensure AI-Studio/<owner>/models/by-sha256/<sha[:2]>/
            models_root = drive.model_cache()["folder_id"]
            by_sha_root = (
                drive._cached_folder("by-sha256", "by-sha256", models_root)
                if hasattr(drive, "_cached_folder")
                else drive._folder("by-sha256", models_root)
            )
            prefix_dir = (
                drive._cached_folder(f"by-sha256/{resolved_sha[:2]}", resolved_sha[:2], by_sha_root)
                if hasattr(drive, "_cached_folder")
                else drive._folder(resolved_sha[:2], by_sha_root)
            )

            copied = self._find_by_sha_object(drive, prefix_dir, resolved_sha, expected_size=src_size)
            if copied is None:
                copied = drive.copy_file_to_folder(
                    source_file_id,
                    prefix_dir,
                    resolved_sha,
                    app_properties={
                        "studio_sha256": resolved_sha,
                        "studio_source_kind": "studio_training",
                        **({"training_run_id": str(training_run_id)} if training_run_id else {}),
                    },
                )
            copied_id = copied.get("id")
            if not isinstance(copied_id, str) or not copied_id:
                raise ModelError("Drive 复制检查点未返回有效文件 ID")
            copied_size = int(copied.get("size") or src_size)
            copied_sha = str(copied.get("sha256Checksum") or resolved_sha).lower()
            if copied_size != src_size or copied_sha != resolved_sha:
                raise ModelError("复制后的模型库文件大小或 SHA-256 核验失败")

            # Phase B: Idempotent DB commit into gpu_model_library (model_type="loras", state="ready")
            clean_triggers = [
                str(t).strip()[:200]
                for t in (trigger_words or [])
                if isinstance(t, str) and t.strip()
            ][:100]
            seed = (
                f"promote:{self.owner}:{idempotency_key}"
                if idempotency_key
                else f"promote:{self.owner}:{target_account}:loras:{model_rel_path}:{resolved_sha}"
            )
            record_id = hashlib.sha256(seed.encode("utf-8")).hexdigest()
            existing = self.repo.get("model_library", record_id, self.owner)
            if existing is not None:
                return existing

            row = {
                "display_name": str(display_name or clean_name)[:300],
                "filename": clean_name,
                "model_type": "loras",
                "relative_path": model_rel_path,
                "drive_account_id": target_account,
                "drive_file_id": copied_id,
                "architecture": str(architecture or "anima")[:120],
                "expected_sha256": resolved_sha,
                "sha256": resolved_sha,
                "expected_size": src_size,
                "size": src_size,
                "md5": copied.get("md5Checksum") or src_meta.get("md5Checksum"),
                "source": "drive",
                "source_kind": "studio_training",
                "training_run_id": training_run_id,
                "training_checkpoint_id": training_checkpoint_id,
                "source_url": None,
                "original_source_url": None,
                "download_url": None,
                "source_identity": {},
                "state": "ready",
                "error": None,
                "version_name": "",
                "trigger_words": clean_triggers,
                "tags": ["lora-training"],
                "last_used_at": None,
                "managed_file": True,
                "legacy_target": None,
            }
            try:
                created = self.repo.create("model_library", self.owner, row, record_id=record_id)
            except ValueError:
                existing = self.repo.get("model_library", record_id, self.owner)
                if existing is not None:
                    return existing
                raise

            try:
                from .drive_usage import invalidate_drive_usage_cache

                invalidate_drive_usage_cache(self.owner)
            except Exception:
                pass
            return created
        finally:
            if owns_drive:
                drive.close()


def max_file_bytes():
    return int(os.getenv("MODEL_LIBRARY_MAX_FILE_BYTES", str(150 * 1024**3)))


def local_stream_enabled() -> bool:
    raw = os.getenv("MODEL_LIBRARY_LOCAL_STREAM", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def stream_upload_chunk_size() -> int:
    size = int(STREAM_UPLOAD_CHUNK)
    if size <= 0 or size % CHUNK_ALIGNMENT != 0:
        raise ValueError("STREAM_UPLOAD_CHUNK must be a positive multiple of 256 KiB")
    return size


class _DriveUploadError(ModelError):
    """Google Drive resumable upload failure (not an upstream source error)."""


class _UpstreamInterrupted(ModelError):
    """Transient upstream truncation or network drop eligible for in-stream Range resume."""


def transfer_directory(task_id):
    scratch = Path(os.getenv("MODEL_LIBRARY_SCRATCH", str(settings.data_dir / "model-scratch")))
    return scratch / ("transfer-" + hashlib.sha256(task_id.encode()).hexdigest())


@contextmanager
def transfer_lock():
    directory = settings.data_dir / "locks"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "model-library.lock").open("a+b") as handle, file_lock(handle, blocking=False) as acquired:
        yield acquired


class TransferPaused(Exception):
    """The worker is shutting down; leave the task active for its replacement."""


class ModelTransfer:
    def __init__(
        self,
        library,
        task,
        *,
        stopping=lambda: False,
        colab_provider_factory=None,
        colab_executor_factory=None,
        clock=time.time,
        sleep=time.sleep,
        poll_interval=1.0,
    ):
        self.lib, self.task = library, task
        self.stopping = stopping
        self.colab_provider_factory = colab_provider_factory
        self.colab_executor_factory = colab_executor_factory
        self.clock = clock
        self.sleep = sleep
        self.poll_interval = poll_interval
        self.model = library.get(task["model_id"])
        self.started = time.monotonic()
        self.last_progress = 0.0
        self.phase = None
        self.phase_started = self.started
        self.phase_offset = 0

    def progress(self, phase, written=0, total=None, *, force=False):
        if self.stopping():
            raise TransferPaused
        now = time.monotonic()
        phase_changed = self.phase != phase
        if phase_changed:
            self.phase = phase
            self.phase_started = now
            self.phase_offset = written
        if force or phase_changed or now - self.last_progress >= 1:
            current = self.lib.repo.get("model_downloads", self.task["id"], self.lib.owner)
            if current and current.get("cancel_requested"):
                raise ModelError("模型准备已取消，可重试")
            self.lib.repo.update(
                "model_downloads",
                self.task["id"],
                {
                    "state": phase,
                    "bytes": written,
                    "total": total,
                    "speed": round(max(0, written - self.phase_offset) / max(now - self.phase_started, 0.01)),
                    "heartbeat": time.time(),
                },
                self.lib.owner,
            )
            if phase_changed or force:
                self.lib.update(self.model["id"], state=phase)
            self.last_progress = now

    def read_drive(self, path):
        model_acct = self.model.get("drive_account_id")
        meta = self.lib.metadata(self.model["drive_file_id"], drive_account_id=model_acct)
        total = int(meta["size"])
        self.ensure_space(path, total)
        drive, owns = self.lib._drive_for_account(model_acct)
        try:
            token = drive.google.access_token("drive")
            # Reuse the runtime's Google-only authenticated media transport; no token enters catalog.
            from .runtime_worker import DriveCache
            cache = DriveCache(token, drive.model_cache()["folder_id"])
            written = 0
            sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
            with cache._open("GET", f"https://www.googleapis.com/drive/v3/files/{quote(meta['id'])}?alt=media") as response, path.open("wb") as output:
                for block in iter(lambda: response.read(BUFFER), b""):
                    written += len(block)
                    if written > total:
                        raise ModelError("Drive 文件大小变化，请重试")
                    output.write(block)
                    sha.update(block)
                    md5.update(block)
                    if written % CHECKPOINT_BYTES == 0:
                        self.flush_data(output)
                    self.progress("verifying", written, total)
                self.flush_data(output)
            if written != total:
                raise ModelError("Drive 文件读取不完整，请重试")
            return meta, (sha, md5, written)
        finally:
            if owns:
                drive.close()

    def read_drive_stream(self):
        model_acct = self.model.get("drive_account_id")
        meta = self.lib.metadata(self.model["drive_file_id"], drive_account_id=model_acct)
        total = int(meta["size"])
        if total > max_file_bytes():
            raise ModelError("模型文件超过管理员设置的单文件大小限制")
        drive, owns = self.lib._drive_for_account(model_acct)
        try:
            token = drive.google.access_token("drive")
            from .runtime_worker import DriveCache
            cache = DriveCache(token, drive.model_cache()["folder_id"])
            written = 0
            sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
            prefix = bytearray()
            prefix_checked = False
            with cache._open("GET", f"https://www.googleapis.com/drive/v3/files/{quote(meta['id'])}?alt=media") as response:
                for block in iter(lambda: response.read(BUFFER), b""):
                    written += len(block)
                    if written > total:
                        raise ModelError("Drive 文件大小变化，请重试")
                    if not prefix_checked:
                        need = 64 - len(prefix)
                        prefix.extend(block[:need])
                        if len(prefix) >= 64:
                            validate_weight_prefix(
                                bytes(prefix),
                                self.model["filename"],
                                total,
                                model_type=self.model.get("model_type"),
                            )
                            prefix_checked = True
                    sha.update(block)
                    md5.update(block)
                    self.progress("verifying", written, total)
            if written != total:
                raise ModelError("Drive 文件读取不完整，请重试")
            if not prefix_checked:
                validate_weight_prefix(
                    bytes(prefix),
                    self.model["filename"],
                    total,
                    model_type=self.model.get("model_type"),
                )
            return meta, (sha, md5, written)
        finally:
            if owns:
                drive.close()

    @staticmethod
    def _positive_int(value) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value if value > 0 else None

    def _probe_remote_size(self) -> int | None:
        """Best-effort 1-byte Range probe to discover file size before transfer routing."""
        url = self.model.get("download_url")
        if not isinstance(url, str) or not url:
            return None
        probe_fn = getattr(self.lib.http, "probe_range", None)
        if not callable(probe_fn):
            return None
        try:
            info = probe_fn(url)
        except Exception:
            return None
        if not isinstance(info, dict):
            return None
        status_code = info.get("status_code")
        if status_code not in {200, 206}:
            return None
        content_type = str(info.get("content_type") or "").split(";", 1)[0].strip().lower()
        if content_type in {"text/html", "application/xhtml+xml"}:
            return None
        if status_code == 206:
            content_range = str(info.get("content_range") or "").strip()
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
            if match:
                total = int(match.group(3))
                return total if total > 0 else None
            return None
        content_encoding = str(info.get("content_encoding") or "").strip().lower()
        if content_encoding and content_encoding != "identity":
            return None
        raw_cl = str(info.get("content_length") or "").strip()
        if raw_cl.isdigit():
            total = int(raw_cl)
            return total if total > 0 else None
        return None

    def _use_zero_disk_stream(self) -> bool:
        ext = PurePosixPath(self.model["filename"]).suffix.lower()
        return local_stream_enabled() and ext in SAFE_EXTENSIONS

    def ensure_space(self, path, size):
        if size > max_file_bytes():
            raise ModelError("模型文件超过管理员设置的单文件大小限制")
        if shutil.disk_usage(path.parent).free < size + 512 * 1024**2:
            raise ModelError("模型临时下载磁盘不足，请扩容 MODEL_LIBRARY_SCRATCH 或导入已有 Drive 文件")

    def task_update(self, **patch):
        self.lib.repo.update("model_downloads", self.task["id"], patch, self.lib.owner)

    @staticmethod
    def discard_cache(stream, offset=0, length=0):
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(stream.fileno(), offset, length, os.POSIX_FADV_DONTNEED)

    @classmethod
    def flush_data(cls, stream):
        stream.flush()
        os.fsync(stream.fileno())
        cls.discard_cache(stream)

    def source_key(self):
        from .hashing import digest

        return digest({key: self.model.get(key) for key in
                       ("download_url", "source_identity", "expected_size", "expected_sha256")})

    def hash_file(self, path, limit=None):
        sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
        total = path.stat().st_size if limit is None else limit
        with path.open("rb", buffering=0) as stream:
            while stream.tell() < total:
                block = stream.read(min(BUFFER, total - stream.tell()))
                if not block:
                    raise ModelError("模型暂存文件读取不完整")
                sha.update(block)
                md5.update(block)
                position = stream.tell()
                if position % CHECKPOINT_BYTES == 0:
                    self.discard_cache(stream, position - CHECKPOINT_BYTES, CHECKPOINT_BYTES)
                self.progress("verifying", position, total)
            self.discard_cache(stream)
        return sha, md5, total

    def checkpoint(self, path, stream, identity, sha, total, *, complete=False):
        self.flush_data(stream)
        marker = path.with_suffix(".json")
        tmp = marker.with_suffix(".tmp")
        with tmp.open("w") as output:
            json.dump({**identity, "bytes": stream.tell(), "sha256": sha.hexdigest(),
                       "total": total, "complete": complete}, output)
            output.flush()
            os.fsync(output.fileno())
        tmp.replace(marker)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def read_checkpoint(self, path):
        try:
            data = json.loads(path.with_suffix(".json").read_text())
            size = path.stat().st_size
            if (data["source_key"] != self.source_key() or type(data["bytes"]) is not int
                    or not 0 < data["bytes"] <= min(size, max_file_bytes())):
                return None, None
            sha, md5, _ = self.hash_file(path, data["bytes"])
            if sha.hexdigest() == data["sha256"]:
                return data, (sha, md5)
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            pass
        return None, None

    @staticmethod
    def response_etag(response):
        etag = response.headers.get("etag", "")
        return etag if re.fullmatch(r'"[^"\r\n]+"', etag) else None

    def response_total(self, response, checkpoint):
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            if checkpoint:
                return None
            raise ModelError("下载来源返回了压缩传输，无法验证文件字节范围")
        length = response.headers.get("content-length")
        expected = self.model.get("expected_size")
        if checkpoint:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("content-range", ""))
            if response.status_code != 206 or not match:
                return None
            start, end, total = map(int, match.groups())
            if (start != checkpoint["bytes"] or end != total - 1 or start >= total
                    or checkpoint.get("total") not in {None, total} or expected not in {None, total}
                    or (length and length != str(total - start))
                    or (checkpoint.get("etag") and (self.response_etag(response) != checkpoint["etag"]
                        or response.extensions.get("studio_source_resource") != checkpoint.get("resource")))):
                return None
            return total
        if length and length.isdecimal():
            total = int(length)
            if expected is not None and total != expected:
                raise ModelError("来源声明的文件大小与预期不匹配")
            return total
        return expected

    def consume_download(self, path, response, checkpoint, sha, total, *, md5=None):
        written = checkpoint["bytes"] if checkpoint else 0
        if md5 is None and written == 0:
            md5 = hashlib.md5(usedforsecurity=False)
        if total is not None and total > max_file_bytes():
            raise ModelError("模型文件超过管理员设置的单文件大小限制")
        self.ensure_space(path, (total - written) if total is not None else BUFFER)
        self.task_update(resume_offset=written, resume_phase="downloading")
        self.progress("downloading", written, total, force=True)
        identity = {"source_key": self.source_key(), "etag": self.response_etag(response),
                    "resource": response.extensions.get("studio_source_resource")}
        with path.open("r+b" if checkpoint else "wb", buffering=0) as output:
            output.seek(written)
            output.truncate()
            checkpoint_at = written
            for block in response.iter_bytes(BUFFER):
                written += len(block)
                if written > max_file_bytes() or (total is not None and written > total):
                    raise ModelError("下载文件大小超过预期或限制")
                output.write(block)
                sha.update(block)
                if md5 is not None:
                    md5.update(block)
                if written - checkpoint_at >= CHECKPOINT_BYTES:
                    self.ensure_space(path, 0)
                    self.checkpoint(path, output, identity, sha, total)
                    checkpoint_at = written
                if self.stopping():
                    self.checkpoint(path, output, identity, sha, total)
                self.progress("downloading", written, total)
            if not written or (total is not None and written != total):
                raise ModelError("下载中断或文件不完整，请重试")
            self.checkpoint(path, output, identity, sha, written, complete=True)
        return (sha, md5, written) if md5 is not None else None

    def download(self, path):
        prior = path.exists()
        checkpoint, hashes = self.read_checkpoint(path)
        if checkpoint:
            sha, md5 = hashes
            offset = checkpoint["bytes"]
            expected_hash = self.model.get("expected_sha256")
            if checkpoint.get("complete") or (
                expected_hash and offset == checkpoint.get("total") and sha.hexdigest() == expected_hash
            ):
                with path.open("r+b") as stream:
                    stream.truncate(offset)
                self.task_update(resume_offset=offset, resume_phase="verifying", restart_reason=None)
                return sha, md5, offset
            # A pinned upstream object with a known digest can resume without a strong ETag.
            pinned = (self.model.get("source") in {"huggingface", "civitai"}
                      and self.model.get("source_identity") and expected_hash)
            if checkpoint.get("etag") or pinned:
                with self.lib.http.stream(self.model["download_url"], offset=offset, validator=checkpoint.get("etag")) as response:
                    total = self.response_total(response, checkpoint)
                    if total is not None:
                        self.task_update(restart_reason=None)
                        return self.consume_download(path, response, checkpoint, sha, total, md5=md5)
                    if response.status_code == 200:
                        self.task_update(restart_reason="来源版本变化或忽略了 HTTP Range，已从头下载")
                        path.with_suffix(".json").unlink(missing_ok=True)
                        return self.consume_download(
                            path, response, None, hashlib.sha256(), self.response_total(response, None),
                            md5=hashlib.md5(usedforsecurity=False),
                        )
                reason = "来源版本变化或未返回匹配的 HTTP Range，已从头下载"
            else:
                reason = "无法确认下载来源版本，已从头下载"
        else:
            reason = "下载检查点缺失或校验失败，已从头下载"
        if prior or self.task.get("state") in {"downloading", "verifying", "uploading"}:
            self.task_update(restart_reason=reason)
        path.with_suffix(".json").unlink(missing_ok=True)
        with self.lib.http.stream(self.model["download_url"]) as response:
            return self.consume_download(
                path, response, None, hashlib.sha256(), self.response_total(response, None),
                md5=hashlib.md5(usedforsecurity=False),
            )

    @staticmethod
    def matches(entry, sha, md5, size):
        return (not entry.get("trashed") and str(entry.get("size")) == str(size)
                and entry.get("md5Checksum") == md5 and entry.get("sha256Checksum") in {None, sha})

    def find_uploaded(self, drive, parent, sha, md5, size):
        query = f"'{drive._q(parent)}' in parents and trashed = false and name = '{sha}'"
        params = {"q": query, "fields": f"nextPageToken,files({FIELDS})"}
        while True:
            response = drive._request("GET", drive.base_url + "/files", params=params)
            data = drive._ensure_ok(response, "模型去重查询")
            for entry in data.get("files") or []:
                if self.matches(entry, sha, md5, size):
                    return entry
            if not data.get("nextPageToken"):
                return None
            params["pageToken"] = data["nextPageToken"]

    def uploaded_by_id(self, drive, file_id, sha, md5, size):
        if not file_id:
            return None
        response = drive._request("GET", drive.base_url + "/files/" + quote(file_id), params={"fields": FIELDS})
        if response.status_code == 404:
            return None
        entry = drive._ensure_ok(response, "模型完整性核对")
        if not self.matches(entry, sha, md5, size):
            raise ModelError("Drive 已存在的上传对象大小或校验值不匹配")
        return entry

    def find_uploaded_by_sha(self, drive, parent, sha, expected_size=None):
        query = f"'{drive._q(parent)}' in parents and trashed = false and name = '{sha}'"
        params = {"q": query, "fields": f"nextPageToken,files({FIELDS})"}
        while True:
            response = drive._request("GET", drive.base_url + "/files", params=params)
            data = drive._ensure_ok(response, "模型去重查询")
            for entry in data.get("files") or []:
                if entry.get("trashed"):
                    continue
                remote_sha = (entry.get("sha256Checksum") or "").lower()
                remote_md5 = entry.get("md5Checksum")
                try:
                    remote_size = int(entry.get("size") or 0)
                except (TypeError, ValueError):
                    continue
                if (
                    remote_sha == sha
                    and remote_md5
                    and remote_size > 0
                    and (expected_size is None or remote_size == expected_size)
                ):
                    return entry
            if not data.get("nextPageToken"):
                return None
            params["pageToken"] = data["nextPageToken"]

    @staticmethod
    def _abort_drive_session(drive, upload_url: str | None) -> None:
        if not upload_url:
            return
        try:
            drive._request("DELETE", upload_url, retryable=False)
        except Exception:
            pass

    @staticmethod
    def _trash_drive_file(drive, file_id: str | None) -> None:
        if not file_id:
            return
        try:
            drive._request(
                "PATCH",
                drive.base_url + "/files/" + quote(file_id, safe=""),
                json_body={"trashed": True},
                retryable=False,
            )
        except Exception:
            pass

    @staticmethod
    def _parse_308_offset(response, prev_offset: int, max_end: int) -> int:
        value = response.headers.get("Range")
        match = re.fullmatch(r"bytes=0-(\d+)", value or "", re.IGNORECASE)
        if value and not match:
            raise ModelError("Drive 返回的上传范围无效")
        offset = int(match.group(1)) + 1 if match else 0
        if not prev_offset <= offset <= max_end:
            raise ModelError("Drive 返回的模型上传偏移无效")
        return offset

    @staticmethod
    def _stream_query_drive_offset(drive, upload_url: str, total_size: int | None, mime: str) -> tuple[int, dict | None]:
        cr = f"bytes */{total_size}" if total_size is not None else "bytes */*"
        response = drive._request(
            "PUT",
            upload_url,
            content=b"",
            retryable=False,
            headers={"Content-Type": mime, "Content-Length": "0", "Content-Range": cr},
        )
        if response.status_code in {200, 201}:
            row = drive._ensure_ok(response, "模型上传状态确认")
            size = int(row.get("size") or total_size or 0)
            return size, row
        if response.status_code in {404, 410}:
            raise _DriveSessionExpired("Drive 模型上传会话已过期")
        if response.status_code != 308:
            raise ModelError(f"Drive 断点偏移查询失败（HTTP {response.status_code}）")
        value = response.headers.get("Range")
        match = re.fullmatch(r"bytes=0-(\d+)", value or "", re.IGNORECASE)
        if value and not match:
            raise ModelError("Drive 返回的上传范围无效")
        offset = int(match.group(1)) + 1 if match else 0
        if offset < 0 or (total_size is not None and offset > total_size):
            raise ModelError("Drive 返回的模型上传偏移无效")
        return offset, None

    def _start_stream_upload_session(
        self,
        drive,
        *,
        total_size: int | None,
        target_sha: str | None,
        mime: str,
    ) -> tuple[str, str, str | None, bool]:
        root = drive.model_cache()["folder_id"]
        by_sha = drive._cached_folder("by-sha256", "by-sha256", root) if hasattr(drive, "_cached_folder") else drive._folder("by-sha256", root)
        if target_sha:
            parent = (
                drive._cached_folder(f"by-sha256/{target_sha[:2]}", target_sha[:2], by_sha)
                if hasattr(drive, "_cached_folder")
                else drive._folder(target_sha[:2], by_sha)
            )
            staging_parent = None
            name = target_sha
            app_props = {"sha256": target_sha}
            if total_size is not None:
                app_props["size"] = str(total_size)
            had_size = total_size is not None
        else:
            parent = (
                drive._cached_folder("streaming-staging", "streaming-staging", root)
                if hasattr(drive, "_cached_folder")
                else drive._folder("streaming-staging", root)
            )
            staging_parent = parent
            name = f"pending-{self.task['id']}"
            try:
                q_str = f"'{drive._q(parent)}' in parents and name='{drive._q(name)}' and trashed=false"
                list_resp = drive._request("GET", drive.base_url + "/files", params={"q": q_str, "fields": "files(id)"})
                if 200 <= list_resp.status_code < 300:
                    for stale in (list_resp.json().get("files") or []):
                        if stale.get("id"):
                            self._trash_drive_file(drive, stale["id"])
            except Exception:
                pass
            app_props = {"streaming_task_id": str(self.task["id"])}
            had_size = False

        response = drive._request("GET", drive.base_url + "/files/generateIds", params={"count": 1})
        ids = drive._ensure_ok(response, "模型上传文件 ID 分配").get("ids") or []
        if len(ids) != 1 or not re.fullmatch(r"[A-Za-z0-9_-]+", ids[0]):
            raise ModelError("Drive 未返回有效的上传文件 ID")
        file_id = ids[0]

        headers = {"X-Upload-Content-Type": mime}
        if total_size is not None:
            headers["X-Upload-Content-Length"] = str(total_size)
        response = drive._request(
            "POST",
            drive.upload_url + "/files",
            params={"uploadType": "resumable", "fields": FIELDS},
            json_body={"id": file_id, "name": name, "parents": [parent], "appProperties": app_props},
            headers=headers,
        )
        location = response.headers.get("location") or ""
        if response.status_code not in {200, 201} or not DriveStorage._controlled_upload_location(location):
            raise ModelError(f"Drive 模型上传会话创建失败（HTTP {response.status_code}）")
        return location, file_id, staging_parent, had_size

    def _stream_put_chunk(
        self,
        drive,
        upload_url: str,
        block: bytes,
        *,
        offset: int,
        total_size: int | None,
        is_final: bool,
        mime: str,
    ) -> tuple[int, int, dict | None]:
        initial_offset = offset
        sent_in_block = 0
        stalled = 0
        max_attempts = 4
        for attempt in range(max_attempts):
            remaining = block[sent_in_block:]
            if not remaining:
                return offset, sent_in_block, None
            if not is_final and len(remaining) % CHUNK_ALIGNMENT != 0:
                return offset, sent_in_block, None
            end = offset + len(remaining) - 1
            cr_total = str(offset + len(remaining)) if is_final else (str(total_size) if total_size is not None else "*")
            headers = {
                "Content-Type": mime,
                "Content-Length": str(len(remaining)),
                "Content-Range": f"bytes {offset}-{end}/{cr_total}",
            }
            try:
                response = drive._request("PUT", upload_url, content=remaining, retryable=False, headers=headers)
            except _DriveTransportError:
                response = None

            if response is not None and response.status_code in {200, 201}:
                row = drive._ensure_ok(response, "模型上传")
                return initial_offset + len(block), len(block), row

            if response is not None and response.status_code in {404, 410}:
                raise _DriveSessionExpired("Drive 模型上传会话已过期")

            if response is not None and response.status_code == 308:
                new_offset = self._parse_308_offset(response, offset, end + 1)
                advanced = new_offset - offset
                sent_in_block += advanced
                offset = new_offset
                if sent_in_block == len(block):
                    if is_final:
                        _, row = self._stream_query_drive_offset(drive, upload_url, offset, mime)
                        if row is not None:
                            return offset, len(block), row
                        raise _DriveUploadError("Drive 最终分片未确认完成，请重试")
                    return offset, sent_in_block, None
                if not is_final and advanced > 0:
                    return offset, sent_in_block, None
                stalled = stalled + 1 if advanced == 0 else 0
                if stalled >= 3:
                    raise _DriveUploadError("Drive 模型流式上传未继续推进，请重试")
                self.sleep(min(2**attempt, 4))
                continue

            if response is None or response.status_code in _RETRYABLE_STATUSES:
                if attempt + 1 >= max_attempts:
                    raise _DriveUploadError(
                        f"Drive 分块上传失败（HTTP {response.status_code}）"
                        if response is not None
                        else "Drive 分块上传网络中断，请重试"
                    )
                self.sleep(min(2**attempt, 4))
                q_total = (offset + len(remaining)) if is_final else total_size
                confirmed, row = self._stream_query_drive_offset(drive, upload_url, q_total, mime)
                if row is not None:
                    return initial_offset + len(block), len(block), row
                if not offset <= confirmed <= offset + len(remaining):
                    raise _DriveUploadError("Drive 返回的模型上传偏移无效")
                advanced = confirmed - offset
                sent_in_block += advanced
                offset = confirmed
                if sent_in_block == len(block):
                    if is_final:
                        _, row2 = self._stream_query_drive_offset(drive, upload_url, offset, mime)
                        if row2 is not None:
                            return offset, len(block), row2
                        raise _DriveUploadError("Drive 最终分片未确认完成，请重试")
                    return offset, sent_in_block, None
                if not is_final and advanced > 0:
                    return offset, sent_in_block, None
                continue

            raise _DriveUploadError(f"Drive 分块上传失败（HTTP {response.status_code}）")
        raise _DriveUploadError("Drive 分块上传重试次数耗尽，请稍后重试")

    @staticmethod
    def _is_retryable_upstream_error(exc: Exception) -> bool:
        if isinstance(exc, _DriveUploadError):
            return False
        if isinstance(exc, (_UpstreamInterrupted, httpx.HTTPError)):
            return True
        if isinstance(exc, ModelError):
            msg = str(exc)
            return (
                "来源网络连接中断" in msg
                or "来源限流" in msg
                or any(f"HTTP {code}" in msg for code in (429, 500, 502, 503, 504))
            )
        return False

    def stream_to_drive(self, *, expected_sha: str | None = None) -> tuple[dict, str, str, int, bool]:
        """Stream model directly from upstream to Google Drive in 16 MiB (256 KiB aligned) chunks.

        Zero host disk space is used: SHA-256, MD5, and weight prefix validation are computed
        in-stream while writing chunks directly to Drive's resumable upload endpoint.
        """
        drive = self.lib.drive
        chunk_size = stream_upload_chunk_size()
        mime = "application/octet-stream"
        expected_sha = expected_sha.lower() if expected_sha else None
        expected_size = self.model.get("expected_size")
        if expected_size is not None and expected_size > max_file_bytes():
            raise ModelError("模型文件超过管理员设置的单文件大小限制")

        root = drive.model_cache()["folder_id"]
        by_sha = drive._cached_folder("by-sha256", "by-sha256", root) if hasattr(drive, "_cached_folder") else drive._folder("by-sha256", root)

        if expected_sha:
            parent_known = (
                drive._cached_folder(f"by-sha256/{expected_sha[:2]}", expected_sha[:2], by_sha)
                if hasattr(drive, "_cached_folder")
                else drive._folder(expected_sha[:2], by_sha)
            )
            existing = self.find_uploaded_by_sha(drive, parent_known, expected_sha, expected_size)
            if existing:
                return existing, expected_sha, existing["md5Checksum"], int(existing["size"]), False

        sha = hashlib.sha256()
        md5 = hashlib.md5(usedforsecurity=False)
        uploaded_offset = 0
        total_bytes: int | None = expected_size
        etag: str | None = None
        resource: str | None = None
        prefix_checked = False
        prefix_buf = bytearray()

        upload_url: str | None = None
        staging_parent: str | None = None
        session_had_size = False
        drive_row: dict | None = None
        final_size = 0
        sha_hex = ""
        md5_hex = ""

        def abort_active_session() -> None:
            nonlocal upload_url
            if upload_url:
                self._abort_drive_session(drive, upload_url)
                upload_url = None

        def reset_stream_state() -> None:
            nonlocal sha, md5, uploaded_offset, total_bytes, etag, resource
            nonlocal prefix_checked, prefix_buf, upload_url, staging_parent, session_had_size, drive_row
            abort_active_session()
            staging_parent = None
            session_had_size = False
            drive_row = None
            uploaded_offset = 0
            total_bytes = expected_size
            etag = None
            resource = None
            sha = hashlib.sha256()
            md5 = hashlib.md5(usedforsecurity=False)
            prefix_checked = False
            prefix_buf = bytearray()

        pinned_upstream = bool(
            self.model.get("source") in {"huggingface", "civitai"}
            and self.model.get("source_identity")
            and expected_sha
        )

        max_attempts = 5
        for attempt in range(max_attempts):
            use_range = uploaded_offset > 0
            if use_range and not (etag or pinned_upstream):
                reset_stream_state()
                use_range = False

            self.progress("downloading", uploaded_offset, total_bytes, force=(attempt == 0))
            try:
                with self.lib.http.stream(
                    self.model["download_url"],
                    offset=uploaded_offset if use_range else 0,
                    validator=etag if use_range else None,
                ) as response:
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        raise ModelError("下载来源返回了压缩传输，无法验证文件字节范围")

                    if use_range:
                        matched_range = False
                        if response.status_code == 206:
                            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("content-range", ""))
                            cl = response.headers.get("content-length")
                            if match:
                                start, end, range_total = map(int, match.groups())
                                if (
                                    start == uploaded_offset
                                    and end == range_total - 1
                                    and start < range_total
                                    and total_bytes in {None, range_total}
                                    and expected_size in {None, range_total}
                                    and (not cl or cl == str(range_total - start))
                                    and (
                                        not etag
                                        or (
                                            self.response_etag(response) == etag
                                            and response.extensions.get("studio_source_resource") == resource
                                        )
                                    )
                                ):
                                    if range_total > max_file_bytes():
                                        raise ModelError("模型文件超过管理员设置的单文件大小限制")
                                    total_bytes = range_total
                                    matched_range = True
                        if not matched_range:
                            reset_stream_state()
                            if response.status_code != 200:
                                if attempt + 1 >= max_attempts:
                                    raise ModelError("下载来源未返回匹配的 HTTP Range，请重试")
                                self.sleep(min(2**attempt, 4))
                                continue
                            cl = response.headers.get("content-length")
                            if cl and cl.isdecimal():
                                cl_val = int(cl)
                                if expected_size is not None and cl_val != expected_size:
                                    raise ModelError("来源声明的文件大小与预期不匹配")
                                if cl_val > max_file_bytes():
                                    raise ModelError("模型文件超过管理员设置的单文件大小限制")
                                total_bytes = cl_val
                            etag = self.response_etag(response)
                            resource = response.extensions.get("studio_source_resource")
                    else:
                        cl = response.headers.get("content-length")
                        if cl and cl.isdecimal():
                            cl_val = int(cl)
                            if expected_size is not None and cl_val != expected_size:
                                raise ModelError("来源声明的文件大小与预期不匹配")
                            if cl_val > max_file_bytes():
                                raise ModelError("模型文件超过管理员设置的单文件大小限制")
                            total_bytes = cl_val
                        etag = self.response_etag(response)
                        resource = response.extensions.get("studio_source_resource")

                    buf = bytearray()
                    read_size = min(STREAM_READ_BYTES, chunk_size)
                    for piece in response.iter_bytes(read_size):
                        if not piece:
                            continue
                        pending_total = uploaded_offset + len(buf) + len(piece)
                        if pending_total > max_file_bytes() or (total_bytes is not None and pending_total > total_bytes):
                            abort_active_session()
                            raise ModelError("下载文件大小超过预期或限制")

                        if not prefix_checked:
                            need = 64 - len(prefix_buf)
                            prefix_buf.extend(piece[:need])
                            if len(prefix_buf) >= 64:
                                validate_weight_prefix(
                                    bytes(prefix_buf),
                                    self.model["filename"],
                                    total_bytes,
                                    model_type=self.model.get("model_type"),
                                )
                                prefix_checked = True

                        buf.extend(piece)
                        # Strictly > chunk_size holds the final 1..chunk_size tail until EOF so
                        # we validate SHA-256 and size before committing the file in Google Drive.
                        while len(buf) > chunk_size:
                            if upload_url is None:
                                upload_url, _fid, staging_parent, session_had_size = self._start_stream_upload_session(
                                    drive,
                                    total_size=total_bytes,
                                    target_sha=expected_sha,
                                    mime=mime,
                                )
                            block = bytes(buf[:chunk_size])
                            del buf[:chunk_size]
                            new_offset, committed, maybe_row = self._stream_put_chunk(
                                drive,
                                upload_url,
                                block,
                                offset=uploaded_offset,
                                total_size=total_bytes,
                                is_final=False,
                                mime=mime,
                            )
                            if committed > 0:
                                sha.update(block[:committed])
                                md5.update(block[:committed])
                            if committed < len(block):
                                buf[:0] = block[committed:]
                            uploaded_offset = new_offset
                            if maybe_row is not None:
                                if maybe_row.get("id"):
                                    self._trash_drive_file(drive, maybe_row["id"])
                                abort_active_session()
                                raise ModelError("Drive 提前结束上传，文件大小与来源不匹配")
                            self.progress("downloading", uploaded_offset, total_bytes)

                        self.progress("downloading", uploaded_offset + len(buf), total_bytes)

                    final_size = uploaded_offset + len(buf)
                    if not final_size or (total_bytes is not None and final_size != total_bytes):
                        raise _UpstreamInterrupted("下载中断或文件不完整，请重试")
                    if (
                        total_bytes is None
                        and not expected_sha
                        and PurePosixPath(self.model["filename"]).suffix.lower() == ".safetensors"
                        and len(prefix_buf) >= 9
                        and prefix_buf[8:9] == b"{"
                    ):
                        header_len = int.from_bytes(prefix_buf[:8], "little")
                        if 0 < header_len <= 100 * 1024 * 1024 and 8 + header_len > final_size:
                            raise _UpstreamInterrupted("下载中断或 safetensors 文件不完整，请重试")

                    if not prefix_checked:
                        validate_weight_prefix(
                            bytes(prefix_buf),
                            self.model["filename"],
                            final_size,
                            model_type=self.model.get("model_type"),
                        )
                        prefix_checked = True

                    final_sha = sha.copy()
                    final_md5 = md5.copy()
                    if buf:
                        final_sha.update(buf)
                        final_md5.update(buf)
                    sha_hex = final_sha.hexdigest()
                    md5_hex = final_md5.hexdigest()

                    if (expected_sha and sha_hex != expected_sha) or (expected_size is not None and final_size != expected_size):
                        abort_active_session()
                        if drive_row and drive_row.get("id"):
                            self._trash_drive_file(drive, drive_row["id"])
                        raise ModelError("模型 SHA-256 或文件大小不匹配，未提交 ready；请核对来源和预期值")

                    if upload_url is None:
                        target_parent = (
                            drive._cached_folder(f"by-sha256/{sha_hex[:2]}", sha_hex[:2], by_sha)
                            if hasattr(drive, "_cached_folder")
                            else drive._folder(sha_hex[:2], by_sha)
                        )
                        existing = self.find_uploaded(drive, target_parent, sha_hex, md5_hex, final_size)
                        if existing:
                            return existing, sha_hex, md5_hex, final_size, False
                        upload_url, _fid, staging_parent, session_had_size = self._start_stream_upload_session(
                            drive,
                            total_size=final_size,
                            target_sha=sha_hex,
                            mime=mime,
                        )

                    if buf:
                        self.progress("uploading", uploaded_offset, final_size, force=True)
                        new_offset, _committed, drive_row = self._stream_put_chunk(
                            drive,
                            upload_url,
                            bytes(buf),
                            offset=uploaded_offset,
                            total_size=final_size,
                            is_final=True,
                            mime=mime,
                        )
                        uploaded_offset = new_offset
                    elif drive_row is None:
                        self.progress("uploading", uploaded_offset, final_size, force=True)
                        _, drive_row = self._stream_query_drive_offset(drive, upload_url, final_size, mime)
                        if drive_row is None:
                            raise ModelError("Drive 尚未确认模型已完整上传，请重试")

                    sha = final_sha
                    md5 = final_md5
                break
            except _DriveSessionExpired:
                reset_stream_state()
                if attempt + 1 >= max_attempts:
                    raise ModelError("Drive 上传会话反复失效，请稍后重试")
                self.sleep(min(2**attempt, 4))
            except TransferPaused:
                abort_active_session()
                raise
            except Exception as exc:
                if self._is_retryable_upstream_error(exc) and attempt + 1 < max_attempts:
                    if upload_url is not None:
                        try:
                            confirmed, maybe_done = self._stream_query_drive_offset(drive, upload_url, total_bytes, mime)
                            if maybe_done is not None:
                                if maybe_done.get("id"):
                                    self._trash_drive_file(drive, maybe_done["id"])
                                reset_stream_state()
                            elif confirmed != uploaded_offset:
                                reset_stream_state()
                        except Exception:
                            reset_stream_state()
                    self.sleep(min(2**attempt, 8))
                    continue
                abort_active_session()
                if isinstance(exc, ModelError):
                    raise
                if isinstance(exc, httpx.HTTPError):
                    raise ModelError("来源网络连接中断，请重试；不会记录可能含凭据的响应内容") from None
                raise

        if not drive_row or not drive_row.get("id"):
            raise ModelError("Drive 尚未确认模型已完整上传，请重试")

        newly_uploaded = True
        if staging_parent is not None:
            target_parent = (
                drive._cached_folder(f"by-sha256/{sha_hex[:2]}", sha_hex[:2], by_sha)
                if hasattr(drive, "_cached_folder")
                else drive._folder(sha_hex[:2], by_sha)
            )
            existing = self.find_uploaded(drive, target_parent, sha_hex, md5_hex, final_size)
            if existing and existing.get("id") != drive_row.get("id"):
                self._trash_drive_file(drive, drive_row["id"])
                drive_row = existing
                newly_uploaded = False
            else:
                try:
                    patch_resp = drive._request(
                        "PATCH",
                        drive.base_url + "/files/" + quote(drive_row["id"], safe=""),
                        params={"addParents": target_parent, "removeParents": staging_parent, "fields": FIELDS},
                        json_body={"name": sha_hex, "appProperties": {"sha256": sha_hex, "size": str(final_size)}},
                    )
                    drive_row = drive._ensure_ok(patch_resp, "模型文件归档")
                except Exception:
                    if drive_row and drive_row.get("id"):
                        self._trash_drive_file(drive, drive_row["id"])
                    raise
        elif not session_had_size:
            try:
                patch_resp = drive._request(
                    "PATCH",
                    drive.base_url + "/files/" + quote(drive_row["id"], safe=""),
                    params={"fields": FIELDS},
                    json_body={"appProperties": {"sha256": sha_hex, "size": str(final_size)}},
                )
                if 200 <= patch_resp.status_code < 300:
                    drive_row = drive._ensure_ok(patch_resp, "模型元数据更新")
            except Exception:
                pass

        return drive_row, sha_hex, md5_hex, final_size, newly_uploaded

    def upload(self, path, sha, md5, size):
        drive = self.lib.drive
        root = drive.model_cache()["folder_id"]
        by_sha = drive._cached_folder("by-sha256", "by-sha256", root) if hasattr(drive, "_cached_folder") else drive._folder("by-sha256", root)
        parent = drive._cached_folder(f"by-sha256/{sha[:2]}", sha[:2], by_sha) if hasattr(drive, "_cached_folder") else drive._folder(sha[:2], by_sha)
        mime = "application/octet-stream"
        identity = [root, sha, size]
        file_id = self.task.get("upload_file_id") if self.task.get("upload_identity") == identity else None
        location = None
        if self.task.get("encrypted_upload_session") and self.task.get("upload_identity") in (None, identity):
            location = decrypt_secret(self.task["encrypted_upload_session"])
            if not DriveStorage._controlled_upload_location(location):
                raise ModelError("Drive 模型上传会话地址无效")
        offset = 0
        expired = False
        for _ in range(3):
            try:
                if location:
                    offset, result = drive._file_resume_status(location, size, mime)
                    self.task_update(resume_phase="uploading", resume_offset=offset)
                    if result:
                        return result
                else:
                    existing = self.uploaded_by_id(drive, file_id, sha, md5, size) or self.find_uploaded(drive, parent, sha, md5, size)
                    if existing:
                        return existing
                    if expired:
                        self.task_update(resume_phase="uploading", resume_offset=0,
                                         restart_reason="Drive 上传会话已过期，已用校验后的文件重新上传")
                    if not file_id:
                        response = drive._request("GET", drive.base_url + "/files/generateIds", params={"count": 1})
                        ids = drive._ensure_ok(response, "模型上传文件 ID 分配").get("ids") or []
                        if len(ids) != 1 or not re.fullmatch(r"[A-Za-z0-9_-]+", ids[0]):
                            raise ModelError("Drive 未返回有效的上传文件 ID")
                        file_id = ids[0]
                        self.task_update(upload_file_id=file_id, upload_identity=identity, encrypted_upload_session=None)
                    response = drive._request("POST", drive.upload_url + "/files",
                                              params={"uploadType": "resumable", "fields": FIELDS},
                                              json_body={"id": file_id, "name": sha, "parents": [parent],
                                                         "appProperties": {"sha256": sha, "size": str(size)}},
                                              headers={"X-Upload-Content-Length": str(size), "X-Upload-Content-Type": mime})
                    if response.status_code == 409:
                        existing = self.uploaded_by_id(drive, file_id, sha, md5, size)
                        if existing:
                            return existing
                    location = response.headers.get("location") or ""
                    if response.status_code not in {200, 201} or not DriveStorage._controlled_upload_location(location):
                        raise ModelError(f"Drive 模型上传会话创建失败（HTTP {response.status_code}）")
                    self.task_update(encrypted_upload_session=encrypt_secret(location), upload_identity=identity)
                self.progress("uploading", offset, size, force=True)
                return self.upload_chunks(drive, location, path, offset, size, mime)
            except _DriveSessionExpired:
                location, offset = None, 0
                expired = True
            except _DriveTransportError:
                existing = self.uploaded_by_id(drive, file_id, sha, md5, size) or self.find_uploaded(drive, parent, sha, md5, size)
                if existing:
                    return existing
                raise
        raise ModelError("Drive 上传会话反复失效，请稍后重试")

    def upload_chunks(self, drive, location, path, offset, size, mime):
        stalled = 0
        with path.open("rb", buffering=0) as stream:
            def chunks(length):
                while length > 0:
                    data = stream.read(min(BUFFER, length))
                    if not data:
                        raise ModelError("模型暂存文件在上传时发生变化")
                    yield data
                    length -= len(data)

            while offset < size:
                stream.seek(offset)
                previous = offset
                length = min(UPLOAD_CHUNK, size - offset)
                end = offset + length - 1
                try:
                    response = drive._request("PUT", location, content=chunks(length), retryable=False,
                                              headers={"Content-Type": mime, "Content-Length": str(length),
                                                       "Content-Range": f"bytes {offset}-{end}/{size}"})
                except _DriveTransportError:
                    response = None
                if response is None or response.status_code in _RETRYABLE_STATUSES:
                    offset, result = drive._file_resume_status(location, size, mime)
                    if result:
                        return result
                elif response.status_code in {404, 410}:
                    raise _DriveSessionExpired("Drive 模型上传会话已过期")
                elif response.status_code in {200, 201}:
                    return drive._ensure_ok(response, "模型上传")
                elif response.status_code == 308:
                    offset = DriveStorage._file_upload_offset(response, size)
                    if not previous <= offset <= end + 1:
                        raise ModelError("Drive 返回的模型上传偏移无效")
                else:
                    raise ModelError(f"Drive 分块上传失败（HTTP {response.status_code}）")
                self.discard_cache(stream, previous, length)
                stalled = stalled + 1 if offset <= previous else 0
                if stalled >= 3:
                    raise ModelError("Drive 模型上传未继续推进，请重试")
                self.progress("uploading", offset, size)
        _, result = drive._file_resume_status(location, size, mime)
        if not result:
            raise ModelError("Drive 尚未确认模型已完整上传，请重试")
        return result

    def run(self):
        directory = transfer_directory(self.task["id"])
        path = directory / "weight.partial"
        self.task_update(attempt=self.task.get("attempt", 0) + 1)
        try:
            if hasattr(self.lib.repo, "store"):
                from app.errors import APIError

                from .drive_account_migration import assert_no_active_account_migration

                try:
                    assert_no_active_account_migration(
                        self.lib.repo.store,
                        self.lib.owner,
                        account_id=self.model.get("drive_account_id") or self.lib.storage_account(),
                        operation="business_write",
                    )
                except APIError as exc:
                    raise ModelError(exc.message) from exc
            self.progress("verifying", force=True)
            # Reuse verified catalog content before any download. Check actual Drive metadata first.
            expected = self.model.get("expected_sha256") or self.model.get("sha256")
            if expected and self.task.get("action") != "verify":
                from .accounts import AccountService

                account = self.lib.storage_account()
                legacy_account = AccountService.default_account_id(self.lib.owner)
                for other in self.lib.models():
                    if (other["id"] != self.model["id"] and other.get("sha256") == expected
                            and other.get("state") == "ready" and (other.get("drive_account_id") or legacy_account) == account):
                        other = self.lib.check_remote(other["id"])
                        if other["state"] == "ready":
                            self.finish(other["drive_file_id"], expected, other["size"], other.get("drive_md5"), other.get("managed_file", False))
                            return
            verify_existing = self.model.get("source") in {"drive", "upload", "legacy_cache"} or self.task.get("action") == "verify"
            remote_meta = None
            if (verify_existing and self.model.get("drive_file_id")
                    and not is_controlled_upscale_extension(self.model["filename"])):
                model_acct = self.model.get("drive_account_id")
                remote = self.lib.metadata(self.model["drive_file_id"], drive_account_id=model_acct)
                remote_meta = remote
                native_hash = remote.get("sha256Checksum")
                if isinstance(native_hash, str) and SHA.fullmatch(native_hash) and remote.get("md5Checksum"):
                    native_hash = native_hash.lower()
                    size = int(remote["size"])
                    if (expected and native_hash != expected) or (self.model.get("expected_size") and size != self.model["expected_size"]):
                        raise ModelError("Drive 原生 SHA-256 或大小不匹配，未提交 ready")
                    prefix = self.lib.read_drive_prefix(remote["id"], 64, drive_account_id=model_acct)
                    validate_weight_prefix(
                        prefix,
                        self.model["filename"],
                        size,
                        model_type=self.model.get("model_type"),
                    )
                    self.finish(
                        remote["id"],
                        native_hash,
                        size,
                        remote["md5Checksum"],
                        self.model.get("managed_file", False),
                        storage_account_override=model_acct,
                    )
                    return
            legacy = False
            if self.model.get("legacy_target") and self.model.get("expected_sha256") and not self.model.get("drive_file_id"):
                from .runtime_worker import DriveCache
                config = self.lib.drive.model_cache()
                cache = DriveCache(config["access_token"], config["folder_id"])
                entry = cache.lookup(self.model["legacy_target"], self.model["expected_sha256"], self.model.get("expected_size"))
                if entry:
                    self.model["drive_file_id"] = entry["id"]
                    legacy = True
            imported = legacy or self.model.get("source") in {"drive", "upload", "legacy_cache"} or (self.task.get("action") == "verify" and bool(self.model.get("drive_file_id")))
            from .model_transfer_colab import resolve_transfer_mode, run_colab_cpu_transfer

            transfer_cfg = self.lib.transfer_settings()
            known_size = None
            if transfer_cfg["mode"] == "colab_cpu":
                if imported:
                    if remote_meta is None and self.model.get("drive_file_id"):
                        remote_meta = self.lib.metadata(self.model["drive_file_id"])
                    if remote_meta is not None:
                        known_size = int(remote_meta["size"])
                else:
                    known_size = (
                        self._positive_int(self.model.get("expected_size"))
                        or self._positive_int(self.model.get("size"))
                        or self._positive_int(self.model.get("reported_size"))
                    )
                    if known_size is None and transfer_cfg.get("small_file_filter_enabled"):
                        known_size = self._probe_remote_size()
            effective_mode = resolve_transfer_mode(transfer_cfg, known_size)
            self.task_update(transfer_mode=effective_mode)
            if effective_mode == "colab_cpu":
                run_colab_cpu_transfer(
                    self,
                    imported=imported,
                    remote_meta=remote_meta,
                    transfer_settings=transfer_cfg,
                    provider_factory=self.colab_provider_factory,
                    executor_factory=self.colab_executor_factory,
                    clock=self.clock,
                    sleep=self.sleep,
                    poll_interval=self.poll_interval,
                )
                return
            use_stream_verify = False
            if imported:
                use_stream_verify = (
                    self._use_zero_disk_stream()
                    and type(self).read_drive is _DEFAULT_READ_DRIVE
                    and type(self).hash_file is _DEFAULT_HASH_FILE
                )
                if use_stream_verify:
                    meta, verified = self.read_drive_stream()
                else:
                    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                    drive_result = self.read_drive(path)
                    if isinstance(drive_result, tuple) and len(drive_result) == 2:
                        meta, verified = drive_result
                    else:
                        meta, verified = drive_result, None
            elif self._use_zero_disk_stream():
                meta, sha, md5, size, newly_uploaded = self.stream_to_drive(expected_sha=expected)
                self.progress("verifying", size, size, force=True)
                remote = self.lib.metadata(meta["id"])
                if not self.matches(remote, sha, md5, size):
                    if newly_uploaded:
                        self._trash_drive_file(self.lib.drive, meta["id"])
                    raise ModelError("Drive 最终完整性检查失败，未提交 ready")
                self.finish(meta["id"], sha, size, md5, True, source_verified=True)
                return
            else:
                directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                meta = None
                verified = self.download(path)
            self.progress("verifying", force=True)
            if verified is not None and type(self).hash_file is _DEFAULT_HASH_FILE:
                sha, md5, size = verified
            else:
                sha, md5, size = self.hash_file(path)
            sha, md5 = sha.hexdigest(), md5.hexdigest()
            if not size or (expected and sha != expected) or (self.model.get("expected_size") and size != self.model["expected_size"]):
                path.unlink(missing_ok=True)
                path.with_suffix(".json").unlink(missing_ok=True)
                raise ModelError("模型 SHA-256 或文件大小不匹配，未提交 ready；请核对来源和预期值")
            if not use_stream_verify:
                try:
                    validate_weight_file(path, self.model["filename"], size, model_type=self.model.get("model_type"))
                except ModelError:
                    path.unlink(missing_ok=True)
                    path.with_suffix(".json").unlink(missing_ok=True)
                    raise
            if imported and meta.get("md5Checksum") and md5 != meta["md5Checksum"]:
                raise ModelError("Drive 文件传输校验失败，请重试")
            if not imported:
                meta = self.upload(path, sha, md5, size)
            self.progress("verifying", size, size, force=True)
            # Confirm remote commit, not just the final upload response.
            target_acct_for_meta = self.model.get("drive_account_id") if imported else None
            remote = self.lib.metadata(meta["id"], drive_account_id=target_acct_for_meta)
            if not self.matches(remote, sha, md5, size):
                raise ModelError("Drive 最终完整性检查失败，未提交 ready")
            self.finish(meta["id"], sha, size, md5, self.model.get("managed_file", False) if imported else True,
                        source_verified=not imported,
                        storage_account_override=target_acct_for_meta)
        except TransferPaused:
            return
        except Exception as exc:
            # Provider exception messages/responses may contain signed URLs or credentials.
            error = str(exc) if isinstance(exc, ModelError) else (
                str(exc) if isinstance(exc, DriveError) and "HTTP " in str(exc) else "模型准备失败，请检查 Drive 授权、网络、配额后重试")
            fresh_task = self.lib.repo.get("model_downloads", self.task["id"], self.lib.owner) or self.task
            cancelled = bool(fresh_task.get("cancel_requested"))
            fresh_model = self.lib.repo.get("model_library", self.model["id"], self.lib.owner) or self.model
            fallback_state = (
                "remote_only"
                if (
                    fresh_task.get("restore_remote_only")
                    and not fresh_model.get("drive_file_id")
                    and fresh_model.get("download_url")
                )
                else "failed"
            )
            self.lib.update(self.model["id"], state=fallback_state, error=error)
            self.lib.repo.update("model_downloads", self.task["id"], {"state": "cancelled" if cancelled else "failed", "error": error}, self.lib.owner)
            if not cancelled:
                from app import telegram_notify

                telegram_notify.notify_model_library_result(
                    self.lib.repo,
                    self.lib.owner,
                    succeeded=False,
                    task_id=str(self.task["id"]),
                    filename=self.model.get("filename") or self.model.get("display_name"),
                    model_type=self.model.get("model_type"),
                    source=self.model.get("source"),
                    error=error,
                )

        finally:
            current = self.lib.repo.get("model_downloads", self.task["id"], self.lib.owner) or {}
            if directory.exists() and (current.get("state") in {"ready", "cancelled"} or not path.exists()):
                shutil.rmtree(directory, ignore_errors=True)

    def finish(self, file_id, sha, size, md5, managed, *, source_verified=False, storage_account_override=None):
        from .accounts import AccountService

        current = self.lib.repo.get("model_downloads", self.task["id"], self.lib.owner)
        if current.get("cancel_requested"):
            raise ModelError("模型准备已取消，可重试")
        storage_account = (
            storage_account_override
            or getattr(self.lib.drive, "account_id", None)
            or AccountService.default_account_id(self.lib.owner)
        )
        self.lib.update(self.model["id"], drive_account_id=storage_account, state="ready", drive_file_id=file_id, sha256=sha, size=size,
                        drive_md5=md5, managed_file=managed, error=None,
                        **({"source_verification": "verified"} if source_verified else {}),
                        integrity="expected_hash_verified" if self.model.get("expected_sha256") else "computed_hash_only")
        self.lib.repo.update("model_downloads", self.task["id"], {"state": "ready", "bytes": size, "total": size, "drive_file_id": file_id,
                             "error": None, "encrypted_upload_session": None, "upload_identity": None,
                             "upload_file_id": None}, self.lib.owner)
        from app import telegram_notify

        telegram_notify.notify_model_library_result(
            self.lib.repo,
            self.lib.owner,
            succeeded=True,
            task_id=str(self.task["id"]),
            filename=self.model.get("filename") or self.model.get("display_name"),
            model_type=self.model.get("model_type"),
            size_bytes=size,
            source=self.model.get("source"),
        )


_DEFAULT_HASH_FILE = ModelTransfer.hash_file
_DEFAULT_READ_DRIVE = ModelTransfer.read_drive


def transfer_tick(repo, *, stopping=lambda: False):
    """Run in a dedicated worker; one active transfer per shared data directory."""
    with transfer_lock() as acquired:
        if not acquired or stopping():
            return {"advanced": False}
        scratch = Path(os.getenv("MODEL_LIBRARY_SCRATCH", str(settings.data_dir / "model-scratch")))
        if scratch.is_dir():
            try:
                has_scratch = any(scratch.iterdir())
            except OSError:
                has_scratch = False
            if has_scratch:
                for task in repo.list_by_states("model_downloads", {"ready", "cancelled"}):
                    directory = transfer_directory(task["id"])
                    if directory.is_dir():
                        shutil.rmtree(directory)
        tasks = repo.list_by_states("model_downloads", ACTIVE)
        if not tasks:
            return {"advanced": False}
        task = sorted(tasks, key=lambda t: str(t.get("created_at")))[0]
        lib = ModelLibrary(repo, task["owner_id"])
        try:
            # Interrupted active tasks are safely retried; no ready state is inferred.
            ModelTransfer(lib, task, stopping=stopping).run()
        finally:
            lib.close()
        return {"advanced": True, "job_id": task["id"], "state": "model_transfer"}
