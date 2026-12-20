"""Native Fizgig interactive workbench session orchestration (POOL_TRAINING + Native SSH only)."""

from __future__ import annotations

import copy
import secrets
import time
import uuid
from collections.abc import Mapping
from typing import Any

from app.common import APIError
from app.config import settings
from app.db import Store, utc_isoformat, utcnow
from app.fizgig_proxy import fizgig_public_url
from app.security import encrypt_secret, sign_session

from . import ccu, rates
from .compute import GpuConfig
from .instances import POOL_TRAINING, InstanceService
from .model_library import ModelLibrary
from .native_connection import SSH
from .repository import Repository
from .train_fizgig_backend import FIZGIG_WEB_PORT, FizgigBackend
from .train_recipes import (
    detect_base_model_warnings,
    native_model_mounts,
    normalize_arch,
    resolve_base_models_for_owner,
    resolve_custom_models_for_owner,
    unique_model_mounts,
)
from .train_repository import (
    ACTIVE_FIZGIG_SESSION_STATES,
    GPU_VRAM_GB,
    TRAINING_ARCH_MIN_VRAM_GB,
    TrainRepository,
    apply_training_stop_control_in_tx,
)


class FizgigSessionService:
    """Preview, start/hot-switch, query, handoff, and close `fizgig_native` sessions."""

    def __init__(self, store: Store, owner_id: str, *, clock=time.time):
        self.store = store
        self.repo = Repository(store)
        self.train_repo = TrainRepository(store)
        self.owner_id = owner_id
        self.clock = clock
        self.backend = FizgigBackend()

    def _require_enabled(self) -> None:
        if not settings.lora_training_enabled:
            raise APIError("LORA_TRAINING_DISABLED", "服务端已关闭炼丹工作台", 403)
        if not settings.lora_fizgig_native_enabled:
            raise APIError("FIZGIG_NATIVE_DISABLED", "服务端已通过 LORA_FIZGIG_NATIVE_ENABLED=0 关闭原生 Fizgig 工作台", 403)

    def _resolve_mounted_loras(self, raw_loras: list[Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not isinstance(raw_loras, list):
            return out
        for item in raw_loras[:10]:
            if not isinstance(item, Mapping):
                continue
            source_kind = str(item.get("source_kind") or "checkpoint").strip()
            ident = str(item.get("id") or "").strip()
            if not ident:
                continue
            if source_kind == "checkpoint":
                ckpt = self.train_repo.get_checkpoint(self.owner_id, ident)
                if not ckpt or ckpt.get("state") not in {"ready", "promoted"}:
                    raise APIError("CHECKPOINT_NOT_FOUND", f"检查点 {ident} 不存在或尚未就绪", 404)
                run = self.train_repo.get_train_run(self.owner_id, ckpt["run_id"])
                out.append({
                    "source_kind": "checkpoint",
                    "id": ckpt["id"],
                    "run_id": ckpt["run_id"],
                    "arch": (run or {}).get("arch") or item.get("arch"),
                    "filename": ckpt.get("filename") or f"{ckpt['id']}.safetensors",
                    "drive_file_id": ckpt.get("drive_file_id"),
                    "drive_account_id": (run or {}).get("drive_account_id"),
                    "sha256": ckpt.get("sha256"),
                    "size_bytes": ckpt.get("size_bytes"),
                })
            elif source_kind == "model_library":
                row = self.repo.get("model_library", ident, self.owner_id)
                if not row or row.get("state") not in {"ready", "remote_only"}:
                    raise APIError("MODEL_NOT_FOUND", f"模型库 LoRA {ident} 不存在或未就绪", 404)
                out.append({
                    "source_kind": "model_library",
                    "id": row["id"],
                    "arch": row.get("architecture") or item.get("arch"),
                    "filename": row.get("filename") or f"{row['id']}.safetensors",
                    "drive_file_id": row.get("drive_file_id"),
                    "drive_account_id": row.get("drive_account_id"),
                    "download_url": row.get("download_url"),
                    "sha256": row.get("sha256") or row.get("expected_sha256"),
                    "size_bytes": row.get("size") or row.get("expected_size"),
                })
            else:
                raise APIError("VALIDATION_ERROR", f"不支持的挂载 LoRA 来源：{source_kind}", 422)
        for lora in out:
            if not lora.get("drive_file_id") and not lora.get("download_url"):
                raise APIError("MODEL_UNAVAILABLE", f"待修 LoRA {lora['filename']} 没有可用的下载来源", 422)
        return unique_model_mounts(out)

    def _resolve_requested_spec(self, raw_spec: Mapping[str, Any] | str | None, arch_list: list[str]) -> dict[str, Any]:
        min_vram = max((TRAINING_ARCH_MIN_VRAM_GB.get(normalize_arch(a), 15) for a in arch_list), default=15)
        if raw_spec is None:
            default_accel = "L4" if min_vram >= 24 else "L4"
            raw_spec = {"variant": "VARIANT_GPU", "accelerator": default_accel, "shape": "SHAPE_STANDARD"}
        _, canonical = rates.normalize_rate_spec(raw_spec)
        if not canonical or canonical.get("variant") != "VARIANT_GPU":
            raise APIError("VALIDATION_ERROR", "原生 Fizgig 必须选择 GPU 实例规格", 422)
        accel = str(canonical["accelerator"]).upper()
        vram = GPU_VRAM_GB.get(accel, 16)
        if vram < min_vram:
            raise APIError(
                "GPU_VRAM_INSUFFICIENT",
                f"所选架构最低需要 {min_vram} GiB 显存，当前 {accel}（{vram} GiB）不足",
                422,
            )
        return canonical

    def preview(self, body: Mapping[str, Any]) -> dict[str, Any]:
        self._require_enabled()
        if "arch_list" in body and body.get("arch_list") is not None:
            raw_arches = body.get("arch_list") or []
            arch_list = [normalize_arch(a) for a in raw_arches if isinstance(a, str) and a.strip()]
        else:
            arch_list = ["anima"]
        download_priority = str(body.get("download_priority") or "external_first").strip().lower()
        if download_priority not in {"external_first", "drive_first"}:
            download_priority = "external_first"
        spec = self._resolve_requested_spec(body.get("requested_spec") or body.get("compute_spec"), arch_list)

        dataset_ids = [str(d).strip() for d in (body.get("mounted_dataset_ids") or []) if str(d).strip()]
        datasets = []
        for did in dataset_ids:
            ds = self.train_repo.get_dataset(self.owner_id, did)
            if not ds:
                raise APIError("DATASET_NOT_FOUND", f"数据集 {did} 不存在", 404)
            datasets.append({
                "id": ds["id"],
                "name": ds.get("name"),
                "target_arch": ds.get("target_arch"),
                "included_count": ds.get("included_count", 0),
            })

        base_models_by_arch: dict[str, Any] = {}
        base_model_warnings: list[str] = []
        overrides = body.get("base_model_overrides") if isinstance(body.get("base_model_overrides"), Mapping) else {}
        for arch in arch_list:
            resolved_arch = resolve_base_models_for_owner(
                self.repo,
                self.owner_id,
                arch,
                overrides=overrides.get(arch) if isinstance(overrides.get(arch), Mapping) else None,
                download_priority=download_priority,
            )
            base_models_by_arch[arch] = resolved_arch
            base_model_warnings.extend(detect_base_model_warnings(arch, resolved_arch))

        extra_models = resolve_custom_models_for_owner(
            self.repo,
            self.owner_id,
            list(body.get("extra_model_ids") or []),
            download_priority=download_priority,
        )

        mounted_loras = self._resolve_mounted_loras(list(body.get("mounted_loras") or []))
        inst_svc = InstanceService(self.repo, config=GpuConfig.from_env(), clock=self.clock)
        slot = inst_svc.training_slot_status(self.owner_id)
        active_inst = slot.get("active_instance")
        can_hot_reuse = False
        hot_reuse_reason = None
        if slot.get("hot_reusable_for_fizgig") and active_inst:
            inst_spec = active_inst.get("actual_spec") or active_inst.get("spec")
            _, inst_canon = rates.normalize_rate_spec(inst_spec)
            req_acct = body.get("account_id")
            same_spec = inst_canon == spec
            same_acct = (not req_acct) or (active_inst.get("account_id") == req_acct)
            if same_spec and same_acct:
                can_hot_reuse = True
                hot_reuse_reason = "检测到同规格保留热机，可 5 秒热切拉起原生 Fizgig（免重装环境与底模）"
            else:
                hot_reuse_reason = "当前已有不同规格或账号的炼丹实例占用槽位，请先释放后再新建"

        rate_info = rates.resolve_rate_info_for_owner(self.store, self.owner_id, spec)
        pub_url = fizgig_public_url(self.store, self.owner_id)
        idle_minutes = int(body.get("retain_idle_minutes") or settings.lora_fizgig_idle_retention_minutes)
        idle_minutes = max(5, min(60, idle_minutes))

        include_optional_roles = [
            str(r).strip() for r in (body.get("include_optional_roles") or []) if isinstance(r, str) and r.strip()
        ]
        native_model_mounts(base_models_by_arch, extra_models, include_optional_roles)
        return {
            "enabled": True,
            "connection_mode": SSH,
            "public_url": pub_url,
            "public_url_configured": bool(pub_url),
            "arch_list": arch_list,
            "download_priority": download_priority,
            "requested_spec": spec,
            "hourly_cu_rate": rate_info.get("hourly_rate"),
            "rate_source": rate_info.get("rate_source"),
            "mounted_datasets": datasets,
            "mounted_base_models": base_models_by_arch,
            "extra_models": extra_models,
            "base_model_warnings": base_model_warnings,
            "include_optional_roles": include_optional_roles,
            "mounted_loras": mounted_loras,
            "sync_state_enabled": bool(body.get("sync_state_enabled", False)),
            "retain_idle_minutes": idle_minutes,
            "max_runtime_minutes": int(body.get("max_runtime_minutes") or settings.lora_train_max_runtime_minutes),
            "slot": slot,
            "can_hot_reuse": can_hot_reuse,
            "hot_reuse_reason": hot_reuse_reason,
            "output_sync_notice": "仅保存在默认输出根目录 /content/ai-studio/fizgig/output_loras/ 内的产物会被 Sidecar 自动同步回 Drive。",
        }

    def start_session(
        self,
        body: Mapping[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        self._require_enabled()
        key = str(idempotency_key or "").strip()
        if not key:
            raise APIError("IDEMPOTENCY_KEY_REQUIRED", "启动原生 Fizgig 会话必须提供 Idempotency-Key 请求头", 422)

        # Idempotent replay check
        existing_sessions = self.train_repo.list_fizgig_sessions(self.owner_id, limit=50)
        for existing in existing_sessions:
            if existing.get("idempotency_key") == key:
                return existing

        preview = self.preview(body)
        if not preview["public_url_configured"]:
            raise APIError(
                "FIZGIG_NOT_CONFIGURED",
                "请先配置 LORA_FIZGIG_PUBLIC_URL 或 LORA_FIZGIG_LISTEN_PORT 再启动原生 Fizgig",
                503,
            )

        slot = preview["slot"]
        active_inst = slot.get("active_instance")
        reuse_instance_id: str | None = None
        if slot["occupied"]:
            if preview["can_hot_reuse"] and active_inst and bool(body.get("allow_hot_reuse", True)):
                reuse_instance_id = active_inst["id"]
            else:
                raise APIError(
                    "TRAINING_SLOT_OCCUPIED",
                    preview.get("hot_reuse_reason") or "当前已有活跃炼丹任务或原生 Fizgig 实例占用训练槽位（每用户限 1 台）",
                    409,
                )

        # Account selection (explicit or auto) & Drive storage account
        explicit_account_id = str(body.get("account_id") or "").strip() or None
        if explicit_account_id and not self.repo.get("accounts", explicit_account_id, self.owner_id):
            raise APIError("ACCOUNT_NOT_FOUND", "指定的 Colab 计算账号不存在", 404)
        drive_account_id = ModelLibrary(self.repo, self.owner_id).storage_account()
        if not drive_account_id:
            raise APIError("DRIVE_ACCOUNT_REQUIRED", "请先绑定 Google Drive 存储账号", 422)
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            self.store, self.owner_id, account_id=drive_account_id, operation="business_write"
        )

        spec = preview["requested_spec"]
        idle_minutes = int(preview["retain_idle_minutes"])
        max_runtime_minutes = max(30, min(720, int(body.get("max_runtime_minutes") or settings.lora_train_max_runtime_minutes)))
        raw_budget = body.get("max_cu_budget")
        max_cu_budget = float(raw_budget) if isinstance(raw_budget, (int, float)) and not isinstance(raw_budget, bool) and raw_budget > 0 else None
        sync_state_enabled = bool(body.get("sync_state_enabled", False))
        primary_arch = preview["arch_list"][0] if preview["arch_list"] else "custom"
        session_name = str(body.get("name") or f"fizgig-{primary_arch}-{int(self.clock())}")[:80]

        # Generate per-session credentials (PoC-4) — stored encrypted only
        fizgig_password = secrets.token_urlsafe(18)
        web_session_key = secrets.token_hex(24)

        # Compute per-workload CU baseline for hot-reused VM
        cu_baseline = 0.0
        if reuse_instance_id:
            cu_baseline = float(ccu.instance_allocated_cu(self.repo, self.owner_id, reuse_instance_id, now=self.clock()).get("total_cu") or 0.0)

        now_epoch = self.clock()
        provider_name = "colab" if GpuConfig.from_env().real_enabled else "mock"

        # Create artifact-collection train_run row first
        run_id = f"trn_{uuid.uuid4().hex[:24]}"
        session_id = f"fzs_{uuid.uuid4().hex[:24]}"
        job_id = f"job_{uuid.uuid4().hex[:24]}"

        mounted_base_models = preview["mounted_base_models"]
        extra_models = preview.get("extra_models") or []
        mounted_dataset_ids = [d["id"] for d in preview["mounted_datasets"]]

        run_data = {
            "name": session_name,
            "run_mode": "fizgig_native",
            "fizgig_session_id": session_id,
            "arch": primary_arch,
            "arch_list": preview["arch_list"],
            "recipe_id": None,
            "backend": self.backend.name,
            "backend_commit": self.backend.pinned_commit,
            "trigger_word": "",
            "base_models": mounted_base_models.get(primary_arch) or {},
            "mounted_base_models": mounted_base_models,
            "extra_models": extra_models,
            "config": {
                "sync_state_enabled": sync_state_enabled,
                "max_runtime_minutes": max_runtime_minutes,
                "max_cu_budget": max_cu_budget,
                "retain_idle_minutes": idle_minutes,
                "download_priority": preview.get("download_priority") or "external_first",
            },
            "account_id": explicit_account_id or (active_inst.get("account_id") if active_inst else None),
            "drive_account_id": drive_account_id,
            "requested_spec": {"key": spec},
            "actual_spec": (active_inst.get("actual_spec") or active_inst.get("spec")) if active_inst else None,
            "instance_id": reuse_instance_id,
            "cu_baseline_at_start": round(cu_baseline, 6),
        }
        self.train_repo.create_train_run(
            self.owner_id,
            run_data,
            dataset_id=mounted_dataset_ids[0] if mounted_dataset_ids else None,
            job_id=job_id,
            state="queued",
            run_id=run_id,
        )

        # Create GPU job (POOL_TRAINING, job_kind="fizgig_native", workflow_key="tool/fizgig-native")
        resolved_account_id = explicit_account_id or (active_inst.get("account_id") if active_inst else None)
        job_data = {
            "state": "queued",
            "provider": provider_name,
            "job_kind": "fizgig_native",
            "workflow_key": "tool/fizgig-native",
            "workflow_version": "1",
            "instance_pool": POOL_TRAINING,
            "account_id": resolved_account_id,
            "requested_account_id": resolved_account_id,
            "account_selection_mode": "explicit" if resolved_account_id else "auto",
            "auto_select_account": not bool(resolved_account_id),
            "drive_account_id": drive_account_id,
            "requested_spec": {"key": spec},
            "initial_requested_spec": {"key": spec},
            "unit_rate": preview.get("hourly_cu_rate"),
            "max_runtime_minutes": max_runtime_minutes,
            "max_cu_budget": max_cu_budget,
            "train_run_id": run_id,
            "fizgig_session_id": session_id,
            "native_connection_mode": SSH,
            "fizgig_native": True,
            "reused_instance_id": reuse_instance_id,
            "execution_policy": {
                "provider": provider_name,
                "account_id": explicit_account_id or (active_inst.get("account_id") if active_inst else None),
                "instance_pool": POOL_TRAINING,
                "lifecycle": "retain",
                "retention_mode": "retain",
                "retain_idle_minutes": idle_minutes,
                "max_runtime_minutes": max_runtime_minutes,
                "native_connection_mode": SSH,
                "arch_list": preview["arch_list"],
                "min_vram_gb": max((TRAINING_ARCH_MIN_VRAM_GB.get(a, 15) for a in preview["arch_list"]), default=15),
                "reuse_action": "reuse" if reuse_instance_id else "new",
                "instance_id": reuse_instance_id,
                "requested_instance_id": reuse_instance_id,
            },
            "snapshot": {
                "fizgig_native": True,
                "train_run_id": run_id,
                "fizgig_session_id": session_id,
                "arch_list": preview["arch_list"],
                "mounted_dataset_ids": mounted_dataset_ids,
                "mounted_base_models": mounted_base_models,
                "extra_models": extra_models,
                "mounted_loras": preview["mounted_loras"],
                "sync_state_enabled": sync_state_enabled,
                "remote_port": FIZGIG_WEB_PORT,
                "native_connection_mode": SSH,
            },
            "queued_at": now_epoch,
        }
        self.repo.create("jobs", self.owner_id, job_data, record_id=job_id)

        # Create fizgig_sessions row
        sess_data = {
            "name": session_name,
            "account_id": explicit_account_id or (active_inst.get("account_id") if active_inst else None),
            "drive_account_id": drive_account_id,
            "cu_baseline_at_start": round(cu_baseline, 6),
            "reused_from_instance_id": reuse_instance_id,
            "arch_list": preview["arch_list"],
            "download_priority": preview.get("download_priority") or "external_first",
            "mounted_dataset_ids": mounted_dataset_ids,
            "mounted_base_models": mounted_base_models,
            "extra_models": extra_models,
            "include_optional_roles": preview.get("include_optional_roles") or [],
            "mounted_loras": preview["mounted_loras"],
            "requested_spec": {"key": spec},
            "actual_spec": (active_inst.get("actual_spec") or active_inst.get("spec")) if active_inst else None,
            "sync_state_enabled": sync_state_enabled,
            "max_runtime_minutes": max_runtime_minutes,
            "max_cu_budget": max_cu_budget,
            "remote_port": FIZGIG_WEB_PORT,
            "webui_auth_mode": "gateway_session",
            "encrypted_fizgig_password": encrypt_secret(fizgig_password),
            "encrypted_web_session_key": encrypt_secret(web_session_key),
            "training_active": False,
            "last_proxy_activity_at": utc_isoformat(utcnow()),
            "pending_sync_files": 0,
            "synced_checkpoint_count": 0,
            "drive_run_folder_id": None,
            "close_reason": None,
        }
        session_row, _ = self.train_repo.create_fizgig_session(
            self.owner_id,
            sess_data,
            run_id=run_id,
            job_id=job_id,
            instance_id=reuse_instance_id,
            lease_id=active_inst.get("lease_id") if active_inst else None,
            idempotency_key=key,
            state="starting",
            session_id=session_id,
        )
        return self._public_session(session_row)

    def _public_session(self, row: dict[str, Any] | None) -> dict[str, Any] | None:
        if not row:
            return None
        out = copy.deepcopy(row)
        out.pop("encrypted_fizgig_password", None)
        out.pop("encrypted_web_session_key", None)
        out["public_url"] = fizgig_public_url(self.store, self.owner_id)
        if out.get("instance_id"):
            inst = self.repo.get("instances", out["instance_id"], self.owner_id)
            if isinstance(inst, dict):
                out["instance"] = {
                    "id": inst.get("id"),
                    "state": inst.get("state"),
                    "active_mode": inst.get("active_mode"),
                    "retention_mode": inst.get("retention_mode"),
                    "retain_idle_minutes": inst.get("retain_idle_minutes"),
                    "idle_deadline_at": inst.get("idle_deadline_at"),
                    "hard_deadline_at": inst.get("hard_deadline_at"),
                    "soft_deadline_epoch": inst.get("soft_deadline_epoch"),
                    "actual_spec": inst.get("actual_spec") or inst.get("spec"),
                    "account_id": inst.get("account_id"),
                }
        return out

    def get_active_session(self) -> dict[str, Any] | None:
        return self._public_session(self.train_repo.get_active_fizgig_session(self.owner_id))

    def get_session(self, session_id: str) -> dict[str, Any]:
        row = self.train_repo.get_fizgig_session(self.owner_id, session_id)
        if not row:
            raise APIError("FIZGIG_SESSION_NOT_FOUND", "原生 Fizgig 会话不存在", 404)
        return self._public_session(row)  # type: ignore[return-value]

    def issue_handoff(
        self,
        session_id: str,
        *,
        studio_session_claims: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._require_enabled()
        row = self.train_repo.get_fizgig_session(self.owner_id, session_id)
        if not row:
            raise APIError("FIZGIG_SESSION_NOT_FOUND", "原生 Fizgig 会话不存在", 404)
        if row.get("state") == "suspended_for_headless":
            raise APIError("FIZGIG_SUSPENDED", "当前实例正在执行轻炼丹，原生 Fizgig 暂已挂起", 409)
        if row.get("state") not in {"ready", "training"}:
            raise APIError("FIZGIG_NOT_READY", "原生 Fizgig 工作台尚未就绪", 409)
        pub_url = fizgig_public_url(self.store, self.owner_id)
        if not pub_url:
            raise APIError("FIZGIG_NOT_CONFIGURED", "未配置原生 Fizgig 反代地址", 503)

        now_int = int(self.clock())
        jti = uuid.uuid4().hex
        claims: dict[str, Any] = {
            "uid": self.owner_id,
            "sid": row["id"],
            "aud": pub_url.rstrip("/"),
            "purpose": "fizgig-handoff",
            "jti": jti,
            "iat": now_int,
            "exp": now_int + 60,
        }
        if isinstance(studio_session_claims, Mapping) and studio_session_claims.get("ss_id"):
            claims["ss_id"] = str(studio_session_claims["ss_id"])
            claims["ss_auth"] = str(studio_session_claims.get("ss_auth") or "password")
            if studio_session_claims.get("ss_pw") is not None:
                claims["ss_pw"] = studio_session_claims["ss_pw"]
            if studio_session_claims.get("ss_exp") is not None:
                claims["ss_exp"] = studio_session_claims["ss_exp"]

        ticket = sign_session(claims)
        return {
            "session_id": row["id"],
            "public_url": pub_url,
            "handoff_url": f"{pub_url}/_studio/fizgig-session",
            "ticket": ticket,
            "expires_in": 60,
        }

    def close_session(self, session_id: str, *, force: bool = False) -> dict[str, Any]:
        self._require_enabled()
        row = self.train_repo.get_fizgig_session(self.owner_id, session_id)
        if not row:
            raise APIError("FIZGIG_SESSION_NOT_FOUND", "原生 Fizgig 会话不存在", 404)
        if row.get("state") not in ACTIVE_FIZGIG_SESSION_STATES:
            return self._public_session(row)  # type: ignore[return-value]

        now_ts = self.clock()
        mode = "force_abort" if force else "save_and_stop"
        reason = "user_force_close" if force else "user_close"

        hard_cap = row.get("hard_deadline_at")
        if hard_cap is None and row.get("instance_id"):
            inst = self.repo.get("instances", row["instance_id"], self.owner_id)
            if isinstance(inst, dict):
                hard_cap = inst.get("hard_deadline_at")
        raw_grace = now_ts + float(settings.lora_train_graceful_upload_timeout_seconds)
        grace_deadline = min(raw_grace, float(hard_cap)) if isinstance(hard_cap, (int, float)) else raw_grace

        with self.store.db_lock(), self.store.Session() as db_sess:
            self.store.begin_immediate(db_sess)
            apply_training_stop_control_in_tx(
                db_sess,
                self.owner_id,
                mode=mode,
                reason=reason,
                now=now_ts,
                grace_deadline_epoch=grace_deadline,
                run_id=row.get("run_id"),
                job_id=row.get("job_id"),
                instance_id=row.get("instance_id"),
            )
            db_sess.commit()

        if force:
            if row.get("job_id"):
                self.repo.update("jobs", row["job_id"], {"cancel_requested": True}, self.owner_id)
            if row.get("instance_id"):
                self.repo.update(
                    "instances",
                    row["instance_id"],
                    {"force_stop": True, "manual_stop_requested": True},
                    self.owner_id,
                )
            if row.get("lease_id"):
                self.repo.update("leases", row["lease_id"], {"force_stop": True}, self.owner_id)

        updated = self.train_repo.get_fizgig_session(self.owner_id, session_id)
        return self._public_session(updated)  # type: ignore[return-value]
