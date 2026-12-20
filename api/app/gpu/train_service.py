"""Light-mode LoRA training (`lora_train`) orchestration, resume, promotion, and artifact cleanup."""

from __future__ import annotations

import copy
import hashlib
import json
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sqlalchemy.exc import IntegrityError

from app.common import APIError
from app.config import settings
from app.db import Store, utc_isoformat, utcnow

from . import ccu, rates
from .compute import GpuConfig
from .drive import DriveStorage
from .google import GoogleError
from .instances import POOL_TRAINING, InstanceService
from .model_library import ModelLibrary
from .repository import GpuInstanceRow, GpuJobRow, Repository
from .train_fizgig_backend import FizgigBackend
from .train_recipes import (
    bind_base_model_preset_to_library,
    estimate_training_cu,
    get_recipe,
    headless_model_mounts,
    list_recipes_payload,
    normalize_arch,
    resolve_base_models_for_owner,
)
from .train_repository import (
    ACTIVE_FIZGIG_SESSION_STATES,
    ACTIVE_TRAIN_RUN_STATES,
    TRAINING_ARCH_MIN_VRAM_GB,
    FizgigSessionRow,
    TrainRepository,
    TrainRunRow,
    _serialize_row,
)


def train_sample_thumbs_dir(owner_id: str, run_id: str) -> Path:
    owner_hash = hashlib.sha256(owner_id.encode("utf-8")).hexdigest()
    return (settings.data_dir / "train-sample-thumbs" / owner_hash / run_id).resolve()


class TrainRunService:
    """Service layer for light-mode `lora_train` runs, resume, promotion, and cleanup."""

    def __init__(self, store: Store, owner_id: str, *, clock=time.time):
        self.store = store
        self.repo = Repository(store)
        self.train_repo = TrainRepository(store)
        self.owner_id = owner_id
        self.clock = clock
        self.backend = FizgigBackend()

    def _require_enabled(self) -> None:
        if not settings.lora_training_enabled:
            raise APIError("LORA_TRAINING_DISABLED", "服务端已通过 LORA_TRAINING_ENABLED=0 关闭炼丹工作台", 403)

    def recipes(self, *, gpu_spec: Mapping[str, Any] | str | None = None) -> dict[str, Any]:
        self._require_enabled()
        return list_recipes_payload(self.repo, self.owner_id, gpu_spec=gpu_spec)

    def bind_preset_models(
        self,
        arch: str,
        *,
        mode: str = "remote_only",
        include_optional: bool = False,
        roles: list[str] | None = None,
    ) -> dict[str, Any]:
        self._require_enabled()
        return bind_base_model_preset_to_library(
            self.repo,
            self.owner_id,
            arch,
            mode=mode,
            include_optional=include_optional,
            roles=roles,
        )

    def _resolve_spec(self, raw_spec: Mapping[str, Any] | str | None, arch: str) -> dict[str, Any]:
        min_vram = TRAINING_ARCH_MIN_VRAM_GB.get(normalize_arch(arch), 15)
        if raw_spec is None:
            raw_spec = {"variant": "VARIANT_GPU", "accelerator": "L4" if min_vram >= 24 else "T4", "shape": "SHAPE_STANDARD"}
        _, canonical = rates.normalize_rate_spec(raw_spec)
        if not canonical or canonical.get("variant") != "VARIANT_GPU":
            raise APIError("VALIDATION_ERROR", "轻炼丹必须选择 GPU 实例规格", 422)
        return canonical

    def preview_run(self, body: Mapping[str, Any]) -> dict[str, Any]:
        self._require_enabled()
        dataset_id = str(body.get("dataset_id") or "").strip()
        if not dataset_id:
            raise APIError("VALIDATION_ERROR", "请选择要训练的数据集", 422)
        dataset = self.train_repo.get_dataset(self.owner_id, dataset_id)
        if not dataset:
            raise APIError("DATASET_NOT_FOUND", "数据集不存在", 404)
        included_count = int(dataset.get("included_count") or 0)
        if included_count <= 0:
            raise APIError("DATASET_EMPTY", "数据集内没有启用的图片，请先上传或勾选图片", 422)

        recipe = get_recipe(body.get("recipe_id"))
        arch = normalize_arch(body.get("arch") or (recipe["arch"] if recipe else dataset.get("target_arch") or "anima"))
        spec = self._resolve_spec(body.get("requested_spec") or body.get("compute_spec"), arch)

        merged_cfg: dict[str, Any] = {}
        if recipe:
            merged_cfg.update(recipe["defaults"])
        if isinstance(body.get("config"), Mapping):
            merged_cfg.update(body["config"])
        for top_key in (
            "network_type",
            "network_dim",
            "network_alpha",
            "learning_rate",
            "optimizer",
            "lr_scheduler",
            "max_train_epochs",
            "num_repeats",
            "batch_size",
            "save_every_n_epochs",
            "sample_every_n_epochs",
            "sample_prompts",
            "sample_seed",
            "resolution",
            "precision_mode",
            "enable_dop",
            "block_swap",
            "save_state",
            "keep_tokens",
            "use_speed_lora_preview",
            "moss_lownoise_schedule",
            "post_completion_retention",
            "max_cu_budget",
            "max_runtime_minutes",
        ):
            if top_key in body and body[top_key] is not None:
                merged_cfg[top_key] = body[top_key]

        base_models = resolve_base_models_for_owner(
            self.repo,
            self.owner_id,
            arch,
            overrides=body.get("base_model_overrides") if isinstance(body.get("base_model_overrides"), Mapping) else None,
            download_priority=str(body.get("download_priority") or "external_first"),
        )
        normalized_cfg = self.backend.validate_config(
            arch,
            merged_cfg,
            spec,
            base_models=base_models,
            allow_p3_arch=bool(body.get("allow_p3_arch", False)),
        )
        caps = self.backend.capabilities_for(arch, spec)
        runtime_params = self.backend.resolve_runtime_params(arch, normalized_cfg, spec)
        headless_model_mounts(base_models, normalized_cfg, runtime_params)

        inst_svc = InstanceService(self.repo, config=GpuConfig.from_env(), clock=self.clock)
        slot = inst_svc.training_slot_status(self.owner_id)
        active_inst = slot.get("active_instance")
        can_hot_reuse = False
        requires_suspend_webui = False
        hot_reuse_reason = None
        if slot.get("hot_reusable_for_headless") and active_inst:
            inst_spec = active_inst.get("actual_spec") or active_inst.get("spec")
            _, inst_canon = rates.normalize_rate_spec(inst_spec)
            req_acct = body.get("account_id")
            if inst_canon == spec and ((not req_acct) or active_inst.get("account_id") == req_acct):
                can_hot_reuse = True
                requires_suspend_webui = active_inst.get("active_mode") == "native_webui"
                hot_reuse_reason = (
                    "检测到空闲原生 Fizgig 热机，确认后将自动挂起 8081 WebUI 释放显存并 0 等待复用"
                    if requires_suspend_webui
                    else "检测到同规格保留热机，可 0 等待复用环境与底模"
                )
            else:
                hot_reuse_reason = "当前已有不同规格或账号的炼丹实例占用槽位，请先释放后再新建"

        post_idle = int((normalized_cfg.get("post_completion_retention") or {}).get("idle_minutes") or 0)
        estimate = estimate_training_cu(
            self.store,
            self.owner_id,
            arch=arch,
            gpu_spec=spec,
            image_count=included_count,
            num_repeats=normalized_cfg["num_repeats"],
            batch_size=normalized_cfg["batch_size"],
            max_train_epochs=normalized_cfg["max_train_epochs"],
            resolution=normalized_cfg["resolution"],
            sample_every_n_epochs=normalized_cfg["sample_every_n_epochs"],
            sample_prompt_count=len(normalized_cfg.get("sample_prompts") or []),
            warm_reuse=can_hot_reuse,
            post_idle_minutes=post_idle,
        )

        return {
            "dataset": {
                "id": dataset["id"],
                "name": dataset.get("name"),
                "included_count": included_count,
                "captioned_count": int(dataset.get("captioned_count") or 0),
                "trigger_word": dataset.get("trigger_word") or "",
            },
            "arch": arch,
            "recipe_id": recipe["id"] if recipe else None,
            "requested_spec": spec,
            "base_models": base_models,
            "config": normalized_cfg,
            "capabilities": caps,
            "runtime_params": runtime_params,
            "estimate": estimate,
            "slot": slot,
            "can_hot_reuse": can_hot_reuse,
            "requires_suspend_webui": requires_suspend_webui,
            "hot_reuse_reason": hot_reuse_reason,
        }

    def _freeze_manifest(
        self,
        *,
        run_id: str,
        dataset: dict[str, Any],
        arch: str,
        base_models: dict[str, Any],
        config: dict[str, Any],
        drive_account_id: str,
    ) -> dict[str, Any]:
        """Freeze immutable manifest.json for a light-mode run & upload to Drive when real Drive is active."""
        items = self.train_repo.list_ready_items(self.owner_id, dataset["id"])
        frozen_items = []
        referenced_ids = []
        for item in items:
            if item.get("state") != "ready" or not item.get("included", True):
                continue
            referenced_ids.append(item["id"])
            frozen_items.append({
                "item_id": item["id"],
                "filename": item.get("filename"),
                "drive_file_id": item.get("drive_file_id"),
                "sha256": item.get("sha256"),
                "caption": str(item.get("caption") or "").strip(),
                "width": item.get("width"),
                "height": item.get("height"),
                "has_alpha": bool(item.get("has_alpha")),
            })
        manifest_doc = {
            "schema_version": 1,
            "run_id": run_id,
            "dataset_id": dataset["id"],
            "arch": arch,
            "backend": self.backend.name,
            "backend_commit": self.backend.pinned_commit,
            "trigger_word": dataset.get("trigger_word") or "",
            "rgba_bg_color": dataset.get("rgba_bg_color") or "#FFFFFF",
            "base_models": base_models,
            "config": config,
            "items": frozen_items,
            "frozen_at": utc_isoformat(utcnow()),
        }
        raw_bytes = json.dumps(manifest_doc, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        manifest_sha = hashlib.sha256(raw_bytes).hexdigest()

        drive_file_id = None
        drive_run_folder_id = None
        if GpuConfig.from_env().real_enabled:
            storage = DriveStorage.open_for_recorded_account(
                {"id": run_id, "owner_id": self.owner_id},
                self.repo,
                self.owner_id,
                drive_account_id,
            )
            try:
                owner_folder = storage._owner_folder()
                runs_root = storage._cached_folder("training-runs", "training-runs", owner_folder)
                drive_run_folder_id = storage._cached_folder(f"training-runs/{run_id}", run_id, runs_root)
                uploaded = storage.upload_bytes_to_folder(
                    drive_run_folder_id,
                    "manifest.json",
                    raw_bytes,
                    "application/json",
                    app_properties={"studio_run_id": run_id, "studio_sha256": manifest_sha},
                )
                drive_file_id = uploaded.get("id")
            finally:
                storage.close()

        return {
            "drive_file_id": drive_file_id,
            "drive_run_folder_id": drive_run_folder_id,
            "sha256": manifest_sha,
            "included_count": len(frozen_items),
            "referenced_item_ids": referenced_ids,
            "items": frozen_items,
        }

    def _find_submitted_run(self, key: str) -> dict[str, Any] | None:
        with self.store.db_lock(), self.store.Session.begin() as session:
            self.store.begin_immediate(session)
            row = self.train_repo.train_run_by_key_in_tx(session, self.owner_id, key, lock=True)
            if row is None:
                return None
            if (
                row.state in {"queued", "stopping"}
                and (row.data or {}).get("run_mode") == "headless"
                and (not row.job_id or session.get(GpuJobRow, row.job_id) is None)
            ):
                # Earlier versions could commit a run without its job. Release the
                # stale pin and let a replay of the same request enqueue a new run.
                row.state = "failed"
                row.data = {
                    **(row.data or {}),
                    "pinned_state_folder_id": None,
                    "error_code": "TRAIN_JOB_MISSING",
                    "error_message": "训练任务未成功入队",
                }
                row.idempotency_key = None
                row.version += 1
                row.updated_at = utcnow()
                return None
            return _serialize_row(row)

    def frozen_manifest_items(self, run: dict[str, Any]) -> list[dict[str, Any]]:
        """Load the saved input list, including for children created before snapshots were copied."""
        source = run
        visited = set()
        while source and source["id"] not in visited:
            visited.add(source["id"])
            job = self.repo.get("jobs", source["job_id"], self.owner_id) if source.get("job_id") else None
            items = ((job or {}).get("snapshot") or {}).get("manifest_items")
            if isinstance(items, list) and items:
                return items
            parent_id = source.get("parent_run_id")
            source = self.train_repo.get_train_run(self.owner_id, parent_id) if parent_id else None

        manifest = run.get("manifest") or {}
        if manifest.get("drive_file_id") and manifest.get("sha256") and run.get("drive_account_id"):
            storage = DriveStorage.open_for_recorded_account(run, self.repo, self.owner_id, run["drive_account_id"])
            try:
                raw = storage.download_file_bytes(manifest["drive_file_id"])
                if hashlib.sha256(raw).hexdigest() == manifest["sha256"]:
                    doc = json.loads(raw)
                    items = doc.get("items") if isinstance(doc, dict) else None
                    if isinstance(items, list) and items and all(isinstance(item, dict) for item in items):
                        return items
            except GoogleError as exc:
                raise APIError("TRAIN_MANIFEST_UNAVAILABLE", "暂时无法读取冻结的数据集清单，请重试", 502, True) from exc
            except ValueError:
                raise APIError("TRAIN_MANIFEST_MISSING", "冻结的数据集清单格式无效，无法安全续训", 409) from None
            finally:
                storage.close()
        raise APIError("TRAIN_MANIFEST_MISSING", "找不到可核验的冻结数据集清单，无法安全续训", 409)

    def submit_run(self, body: Mapping[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        self._require_enabled()
        key = str(idempotency_key or "").strip()
        if not key:
            raise APIError("IDEMPOTENCY_KEY_REQUIRED", "提交炼丹任务必须提供 Idempotency-Key 请求头", 422)

        existing = self._find_submitted_run(key)
        if existing is not None:
            return existing

        preview = self.preview_run(body)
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

        dataset = self.train_repo.get_dataset(self.owner_id, preview["dataset"]["id"])
        assert dataset is not None

        run_id = f"trn_{uuid.uuid4().hex[:24]}"
        job_id = f"job_{uuid.uuid4().hex[:24]}"
        run_name = str(body.get("name") or f"{dataset.get('name') or 'lora'}_{preview['arch']}")[:80]
        trigger_word = str(body.get("trigger_word") if body.get("trigger_word") is not None else (dataset.get("trigger_word") or ""))[:120]

        manifest = self._freeze_manifest(
            run_id=run_id,
            dataset=dataset,
            arch=preview["arch"],
            base_models=preview["base_models"],
            config=preview["config"],
            drive_account_id=drive_account_id,
        )

        cu_baseline = 0.0
        if reuse_instance_id:
            cu_baseline = float(ccu.instance_allocated_cu(self.repo, self.owner_id, reuse_instance_id, now=self.clock()).get("total_cu") or 0.0)

        spec = preview["requested_spec"]
        cfg = preview["config"]
        ret_pol = cfg.get("post_completion_retention") or {"mode": "save", "idle_minutes": 0}
        provider_name = "colab" if GpuConfig.from_env().real_enabled else "mock"
        now_epoch = self.clock()

        run_data = {
            "name": run_name,
            "run_mode": "headless",
            "fizgig_session_id": None,
            "arch": preview["arch"],
            "recipe_id": preview["recipe_id"],
            "backend": self.backend.name,
            "backend_commit": self.backend.pinned_commit,
            "trigger_word": trigger_word,
            "base_models": preview["base_models"],
            "manifest": {
                "drive_file_id": manifest["drive_file_id"],
                "sha256": manifest["sha256"],
                "included_count": manifest["included_count"],
                "referenced_item_ids": manifest["referenced_item_ids"],
            },
            "config": cfg,
            "runtime_params": preview["runtime_params"],
            "account_id": explicit_account_id or (active_inst.get("account_id") if active_inst else None),
            "drive_account_id": drive_account_id,
            "requested_spec": {"key": spec},
            "actual_spec": (active_inst.get("actual_spec") or active_inst.get("spec")) if active_inst else None,
            "instance_id": reuse_instance_id,
            "drive_run_folder_id": manifest["drive_run_folder_id"],
            "cu_baseline_at_start": round(cu_baseline, 6),
            "progress": {
                "stage": "allocate_gpu",
                "current_epoch": 0,
                "total_epochs": cfg["max_train_epochs"],
                "current_step": 0,
                "total_steps": preview["estimate"]["total_steps"],
            },
        }
        resolved_account_id = explicit_account_id or (active_inst.get("account_id") if active_inst else None)
        job_data = {
            "state": "queued",
            "provider": provider_name,
            "job_kind": "lora_train",
            "workflow_key": "tool/lora-train",
            "workflow_version": "1",
            "instance_pool": POOL_TRAINING,
            "account_id": resolved_account_id,
            "requested_account_id": resolved_account_id,
            "account_selection_mode": "explicit" if resolved_account_id else "auto",
            "auto_select_account": not bool(resolved_account_id),
            "drive_account_id": drive_account_id,
            "requested_spec": {"key": spec},
            "initial_requested_spec": {"key": spec},
            "unit_rate": preview["estimate"]["hourly_cu_rate"],
            "max_runtime_minutes": cfg["max_runtime_minutes"],
            "max_cu_budget": cfg.get("max_cu_budget"),
            "train_run_id": run_id,
            "lora_train": True,
            "reused_instance_id": reuse_instance_id,
            "execution_policy": {
                "provider": provider_name,
                "account_id": explicit_account_id or (active_inst.get("account_id") if active_inst else None),
                "instance_pool": POOL_TRAINING,
                "lifecycle": ret_pol["mode"],
                "retention_mode": ret_pol["mode"],
                "retain_idle_minutes": int(ret_pol.get("idle_minutes") or 0),
                "max_runtime_minutes": cfg["max_runtime_minutes"],
                "arch": preview["arch"],
                "min_vram_gb": TRAINING_ARCH_MIN_VRAM_GB.get(preview["arch"], 15),
                "reuse_action": "reuse" if reuse_instance_id else "new",
                "instance_id": reuse_instance_id,
                "requested_instance_id": reuse_instance_id,
            },
            "snapshot": {
                "lora_train": True,
                "train_run_id": run_id,
                "dataset_id": dataset["id"],
                "arch": preview["arch"],
                "run_name": run_name,
                "trigger_word": trigger_word,
                "manifest_items": manifest["items"],
            },
            "queued_at": now_epoch,
        }
        job_row = self.repo.row_for_create("jobs", self.owner_id, job_data, record_id=job_id)

        def enqueue(session):
            if reuse_instance_id and preview["requires_suspend_webui"]:
                instance = session.get(GpuInstanceRow, reuse_instance_id, with_for_update=True)
                instance_data = (instance.data or {}) if instance and instance.owner_id == self.owner_id else {}
                sid = instance_data.get("fizgig_session_id")
                fizgig = session.get(FizgigSessionRow, sid, with_for_update=True) if sid else None
                if (
                    instance_data.get("active_mode") != "native_webui"
                    or instance_data.get("training_active")
                    or not fizgig
                    or fizgig.owner_id != self.owner_id
                    or fizgig.state != "ready"
                ):
                    raise APIError("TRAINING_SLOT_OCCUPIED", "原生 Fizgig 已忙碌或不可用，请稍后重试", 409)
                fizgig.data = {
                    **(fizgig.data or {}),
                    "suspended_at": utc_isoformat(utcnow()),
                    "suspended_by_run_id": run_id,
                }
                fizgig.state = "suspended_for_headless"
                fizgig.version += 1
                fizgig.updated_at = utcnow()
            session.add(job_row)

        run_row, _ = self.train_repo.create_train_run(
            self.owner_id,
            run_data,
            dataset_id=dataset["id"],
            job_id=job_id,
            idempotency_key=key,
            state="queued",
            run_id=run_id,
            before_insert=enqueue,
        )
        return run_row

    def list_runs(self, *, dataset_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        self._require_enabled()
        return self.train_repo.list_train_runs(self.owner_id, dataset_id=dataset_id, limit=limit)

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        self._require_enabled()
        run = self.train_repo.get_train_run(self.owner_id, run_id)
        if not run:
            raise APIError("TRAIN_RUN_NOT_FOUND", "炼丹任务不存在", 404)
        checkpoints = self.train_repo.list_checkpoints(self.owner_id, run_id)
        job = self.repo.get("jobs", run["job_id"], self.owner_id) if run.get("job_id") else None
        inst = self.repo.get("instances", run["instance_id"], self.owner_id) if run.get("instance_id") else None
        return {
            **run,
            "checkpoints": checkpoints,
            "job": job,
            "instance": inst,
        }

    def stop_run(self, run_id: str, *, mode: str = "save_and_stop") -> dict[str, Any]:
        self._require_enabled()
        if mode not in {"save_and_stop", "force_abort"}:
            raise APIError("VALIDATION_ERROR", "mode 仅支持 save_and_stop 或 force_abort", 422)
        run = self.train_repo.get_train_run(self.owner_id, run_id)
        if not run:
            raise APIError("TRAIN_RUN_NOT_FOUND", "炼丹任务不存在", 404)
        if run.get("state") not in ACTIVE_TRAIN_RUN_STATES:
            return run

        now_ts = self.clock()
        hard_cap = run.get("hard_deadline_at")
        if hard_cap is None and run.get("instance_id"):
            inst = self.repo.get("instances", run["instance_id"], self.owner_id)
            if isinstance(inst, dict):
                hard_cap = inst.get("hard_deadline_at")
        raw_grace = now_ts + float(settings.lora_train_graceful_upload_timeout_seconds)
        grace_deadline = min(raw_grace, float(hard_cap)) if isinstance(hard_cap, (int, float)) else raw_grace

        updated = self.train_repo.set_stop_control_atomic(
            self.owner_id,
            run_id,
            mode=mode,
            reason="user_force_abort" if mode == "force_abort" else "user_save_and_stop",
            now=now_ts,
            grace_deadline_epoch=grace_deadline,
        )
        if mode == "force_abort":
            if run.get("job_id"):
                self.repo.update("jobs", run["job_id"], {"cancel_requested": True}, self.owner_id)
            if run.get("instance_id"):
                self.repo.update(
                    "instances",
                    run["instance_id"],
                    {"force_stop": True, "manual_stop_requested": True},
                    self.owner_id,
                )
        return updated or run

    def resume_run(self, parent_run_id: str, body: Mapping[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        """Derive a child `train_run` from parent's `latest_verified_state_folder_id` with atomic pin lock."""
        self._require_enabled()
        key = str(idempotency_key or "").strip()
        if not key:
            raise APIError("IDEMPOTENCY_KEY_REQUIRED", "续训必须提供 Idempotency-Key 请求头", 422)

        existing = self._find_submitted_run(key)
        if existing is not None:
            return existing

        inst_svc = InstanceService(self.repo, config=GpuConfig.from_env(), clock=self.clock)
        slot = inst_svc.training_slot_status(self.owner_id)
        if slot["occupied"] and not slot.get("hot_reusable_for_headless"):
            raise APIError("TRAINING_SLOT_OCCUPIED", "当前已有活跃炼丹任务占用训练槽位，请先等待结束或释放", 409)

        parent = self.train_repo.get_train_run(self.owner_id, parent_run_id)
        if parent is None:
            raise APIError("TRAIN_RUN_NOT_FOUND", "源训练任务不存在", 404)
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            self.store, self.owner_id, account_id=parent.get("drive_account_id"), operation="business_write"
        )
        # Resolve the immutable snapshot before taking the parent lock, since
        # recovering old snapshots can require a Drive read.
        manifest_items = []
        if parent["state"] not in ACTIVE_TRAIN_RUN_STATES and parent.get("latest_verified_state_folder_id"):
            manifest_items = self.frozen_manifest_items(parent)

        try:
            return self._enqueue_resume(parent_run_id, body, key=key, slot=slot, manifest_items=manifest_items)
        except IntegrityError:
            existing = self._find_submitted_run(key)
            if existing is not None:
                return existing
            raise

    def _enqueue_resume(
        self,
        parent_run_id: str,
        body: Mapping[str, Any],
        *,
        key: str,
        slot: dict[str, Any],
        manifest_items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        active_inst = slot.get("active_instance")
        child_run_id = f"trn_{uuid.uuid4().hex[:24]}"
        child_job_id = f"job_{uuid.uuid4().hex[:24]}"
        now_epoch = self.clock()
        provider_name = "colab" if GpuConfig.from_env().real_enabled else "mock"

        with self.store.db_lock(), self.store.Session.begin() as db_sess:
            self.store.begin_immediate(db_sess)
            parent_row = db_sess.get(TrainRunRow, parent_run_id, with_for_update=True)
            existing_row = self.train_repo.train_run_by_key_in_tx(db_sess, self.owner_id, key)
            if existing_row is not None:
                return _serialize_row(existing_row)  # type: ignore[return-value]
            if parent_row is None or parent_row.owner_id != self.owner_id:
                raise APIError("TRAIN_RUN_NOT_FOUND", "源训练任务不存在", 404)
            if parent_row.state in ACTIVE_TRAIN_RUN_STATES:
                raise APIError("TRAIN_RUN_STILL_ACTIVE", "源训练任务仍在运行中，无法续训", 409)
            pdata = copy.deepcopy(parent_row.data if isinstance(parent_row.data, dict) else {})
            if pdata.get("artifacts_cleaned"):
                raise APIError("RESUME_STATE_CLEANED", "源任务的续训状态已被清理，无法续训", 409)
            state_folder_id = pdata.get("latest_verified_state_folder_id")
            state_epoch = pdata.get("latest_verified_state_epoch")
            if not state_folder_id or state_epoch is None:
                raise APIError("RESUME_STATE_MISSING", "源任务没有已核验的代际训练状态，无法续训", 409)
            if state_folder_id in (pdata.get("pending_state_cleanup") or []):
                raise APIError("RESUME_STATE_CLEANUP_PENDING", "源任务的断点正在清理，请先完成清理", 409)
            if not manifest_items:
                raise APIError("TRAIN_MANIFEST_MISSING", "找不到可核验的冻结数据集清单，无法安全续训", 409)

            arch = normalize_arch(pdata.get("arch") or "anima")
            cfg = copy.deepcopy(pdata.get("config") or {})
            if body.get("max_train_epochs") is not None:
                new_epochs = int(body["max_train_epochs"])
                if new_epochs <= int(state_epoch):
                    raise APIError(
                        "VALIDATION_ERROR",
                        f"续训目标总 Epoch ({new_epochs}) 必须大于当前已保存 Epoch ({state_epoch})",
                        422,
                    )
                cfg["max_train_epochs"] = new_epochs
            if body.get("max_cu_budget") is not None:
                cfg["max_cu_budget"] = float(body["max_cu_budget"])
            if body.get("post_completion_retention") is not None:
                cfg["post_completion_retention"] = dict(body["post_completion_retention"])
            if body.get("use_speed_lora_preview") is not None:
                cfg["use_speed_lora_preview"] = bool(body["use_speed_lora_preview"])
            if body.get("sample_every_n_epochs") is not None:
                cfg["sample_every_n_epochs"] = int(body["sample_every_n_epochs"])
            if body.get("sample_prompts") is not None:
                cfg["sample_prompts"] = list(body["sample_prompts"])
            if body.get("moss_lownoise_schedule") is not None:
                cfg["moss_lownoise_schedule"] = str(body["moss_lownoise_schedule"]).strip()

            spec = self._resolve_spec(body.get("requested_spec") or pdata.get("requested_spec"), arch)
            validated_cfg = self.backend.validate_config(arch, cfg, spec, base_models=pdata.get("base_models"))
            runtime_params = self.backend.resolve_runtime_params(arch, validated_cfg, spec)
            headless_model_mounts(pdata.get("base_models") or {}, validated_cfg, runtime_params)

            explicit_account_id = str(body.get("account_id") or pdata.get("account_id") or "").strip() or None
            reuse_instance_id: str | None = None
            if slot["occupied"]:
                inst_spec = (active_inst or {}).get("actual_spec") or (active_inst or {}).get("spec")
                _, inst_canon = rates.normalize_rate_spec(inst_spec)
                same_spec = inst_canon == spec
                same_acct = (not explicit_account_id) or ((active_inst or {}).get("account_id") == explicit_account_id)
                if slot.get("hot_reusable_for_headless") and active_inst and same_spec and same_acct and bool(body.get("allow_hot_reuse", True)):
                    reuse_instance_id = active_inst["id"]
                else:
                    raise APIError(
                        "TRAINING_SLOT_OCCUPIED",
                        "当前已有不同规格或账号的炼丹实例占用槽位，请先释放后再发起续训",
                        409,
                    )
            cu_baseline = 0.0
            if reuse_instance_id:
                cu_baseline = float(
                    ccu.instance_allocated_cu_in_tx(db_sess, self.owner_id, reuse_instance_id, now=now_epoch).get("total_cu") or 0.0
                )
            child_name = str(body.get("name") or f"{pdata.get('name') or 'lora'}_resume")[:80]
            remaining_epochs = max(1, int(validated_cfg["max_train_epochs"]) - int(state_epoch))

            manifest = copy.deepcopy(pdata.get("manifest") or {})
            manifest.setdefault("referenced_item_ids", [item["item_id"] for item in manifest_items])
            manifest.setdefault("included_count", len(manifest_items))
            child_data = {
                "name": child_name,
                "run_mode": "headless",
                "fizgig_session_id": None,
                "arch": arch,
                "recipe_id": pdata.get("recipe_id"),
                "backend": self.backend.name,
                "backend_commit": pdata.get("backend_commit") or self.backend.pinned_commit,
                "trigger_word": pdata.get("trigger_word") or "",
                "base_models": copy.deepcopy(pdata.get("base_models") or {}),
                "manifest": manifest,
                "config": validated_cfg,
                "runtime_params": runtime_params,
                "account_id": explicit_account_id or ((active_inst or {}).get("account_id") if reuse_instance_id else None),
                "drive_account_id": pdata.get("drive_account_id"),
                "requested_spec": {"key": spec},
                "actual_spec": ((active_inst or {}).get("actual_spec") or (active_inst or {}).get("spec")) if reuse_instance_id else None,
                "instance_id": reuse_instance_id,
                "cu_baseline_at_start": round(cu_baseline, 6),
                "pinned_state_folder_id": str(state_folder_id),
                "resume_from_epoch": int(state_epoch),
                "resume_from_run_id": parent_run_id,
                "resume_remaining_epochs": remaining_epochs,
                "stop_control": {
                    "requested_mode": None,
                    "requested_reason": None,
                    "requested_at": None,
                    "grace_deadline_epoch": None,
                    "ack_at": None,
                    "command_id": None,
                },
                "verified_states": [],
                "latest_verified_state_epoch": None,
                "latest_verified_state_folder_id": None,
                "loss_history": [],
                "tail_log": [],
                "stop_reason": None,
                "cu_spent": 0.0,
            }
            ts_now = utcnow()
            child_row = TrainRunRow(
                id=child_run_id,
                owner_id=self.owner_id,
                dataset_id=parent_row.dataset_id,
                job_id=child_job_id,
                parent_run_id=parent_run_id,
                idempotency_key=key,
                state="queued",
                version=0,
                data=child_data,
                created_at=ts_now,
                updated_at=ts_now,
            )
            db_sess.add(child_row)

            ret_pol = validated_cfg.get("post_completion_retention") or {"mode": "save", "idle_minutes": 0}
            rate_info = rates.resolve_rate_info_for_owner(self.store, self.owner_id, spec, session=db_sess)
            job_data = {
                "state": "queued",
                "provider": provider_name,
                "job_kind": "lora_train",
                "workflow_key": "tool/lora-train",
                "workflow_version": "1",
                "instance_pool": POOL_TRAINING,
                "account_id": explicit_account_id,
                "requested_account_id": explicit_account_id,
                "account_selection_mode": "explicit" if explicit_account_id else "auto",
                "auto_select_account": not bool(explicit_account_id),
                "drive_account_id": child_data["drive_account_id"],
                "requested_spec": {"key": spec},
                "initial_requested_spec": {"key": spec},
                "unit_rate": rate_info.get("hourly_rate"),
                "max_runtime_minutes": validated_cfg["max_runtime_minutes"],
                "max_cu_budget": validated_cfg.get("max_cu_budget"),
                "train_run_id": child_run_id,
                "lora_train": True,
                "reused_instance_id": reuse_instance_id,
                "execution_policy": {
                    "provider": provider_name,
                    "account_id": explicit_account_id or ((active_inst or {}).get("account_id") if reuse_instance_id else None),
                    "instance_pool": POOL_TRAINING,
                    "lifecycle": ret_pol["mode"],
                    "retention_mode": ret_pol["mode"],
                    "retain_idle_minutes": int(ret_pol.get("idle_minutes") or 0),
                    "max_runtime_minutes": validated_cfg["max_runtime_minutes"],
                    "arch": arch,
                    "min_vram_gb": TRAINING_ARCH_MIN_VRAM_GB.get(arch, 15),
                    "reuse_action": "reuse" if reuse_instance_id else "new",
                    "instance_id": reuse_instance_id,
                    "requested_instance_id": reuse_instance_id,
                },
                "snapshot": {
                    "lora_train": True,
                    "train_run_id": child_run_id,
                    "parent_run_id": parent_run_id,
                    "dataset_id": parent_row.dataset_id,
                    "arch": arch,
                    "run_name": child_name,
                    "manifest_items": manifest_items,
                    "resume_state_folder_id": str(state_folder_id),
                    "resume_from_epoch": int(state_epoch),
                },
                "queued_at": now_epoch,
            }
            db_sess.add(self.repo.row_for_create("jobs", self.owner_id, job_data, record_id=child_job_id))
            db_sess.flush()
            return _serialize_row(child_row)  # type: ignore[return-value]

    def promote_checkpoint(
        self,
        run_id: str,
        checkpoint_id: str,
        body: Mapping[str, Any],
        *,
        idempotency_key: str,
        model_library: ModelLibrary | None = None,
    ) -> dict[str, Any]:
        """Two-phase idempotent checkpoint promotion (COPY-only + verify -> model_library loras ready)."""
        self._require_enabled()
        key = str(idempotency_key or "").strip()
        if not key:
            raise APIError("IDEMPOTENCY_KEY_REQUIRED", "入库模型库必须提供 Idempotency-Key 请求头", 422)

        run = self.train_repo.get_train_run(self.owner_id, run_id)
        if not run:
            raise APIError("TRAIN_RUN_NOT_FOUND", "炼丹任务不存在", 404)
        ckpt = self.train_repo.get_checkpoint(self.owner_id, checkpoint_id)
        if not ckpt or ckpt.get("run_id") != run_id:
            raise APIError("CHECKPOINT_NOT_FOUND", "检查点不存在", 404)
        if ckpt.get("state") == "cleaned":
            raise APIError("CHECKPOINT_CLEANED", "该检查点已被清理，无法入库", 409)
        if ckpt.get("state") not in {"ready", "promoted"}:
            raise APIError("CHECKPOINT_NOT_READY", "检查点尚未完成核验上传，暂不可入库", 409)

        # Idempotent replay if already promoted
        if ckpt.get("state") == "promoted" and ckpt.get("promoted_model_id"):
            existing_model = self.repo.get("model_library", ckpt["promoted_model_id"], self.owner_id)
            if existing_model:
                return {"checkpoint": ckpt, "model": existing_model, "idempotent": True}

        drive_file_id = ckpt.get("drive_file_id")
        if not drive_file_id:
            raise APIError("CHECKPOINT_DRIVE_MISSING", "检查点缺少 Drive 文件 ID", 409)

        fname = str(body.get("filename") or ckpt.get("filename") or f"{checkpoint_id}.safetensors").strip()
        display_name = str(body.get("display_name") or ckpt.get("lora_name") or fname).strip()
        rel_path = str(body.get("relative_path") or fname).strip()
        triggers = body.get("trigger_words")
        if triggers is None:
            tw = str(run.get("trigger_word") or "").strip()
            triggers = [tw] if tw else []

        lib = model_library or ModelLibrary(self.repo, self.owner_id)
        owns_lib = model_library is None
        try:
            model = lib.copy_and_register_from_drive_file(
                source_file_id=str(drive_file_id),
                filename_value=fname,
                display_name=display_name,
                relative_path_value=rel_path,
                architecture=str(run.get("arch") or "anima"),
                trigger_words=list(triggers),
                expected_sha256=ckpt.get("sha256"),
                expected_size=ckpt.get("size_bytes"),
                training_run_id=run_id,
                training_checkpoint_id=checkpoint_id,
                drive_account_id=run.get("drive_account_id"),
                idempotency_key=key,
                verify_prefix=bool(body.get("verify_prefix", True)),
            )
        finally:
            if owns_lib:
                lib.close()

        updated_ckpt = self.train_repo.update_checkpoint(
            self.owner_id,
            checkpoint_id,
            {
                "promoted_model_id": model["id"],
                "promote_idempotency_key": key,
                "promoted_at": utc_isoformat(utcnow()),
            },
            state="promoted",
        )
        return {"checkpoint": updated_ckpt or ckpt, "model": model, "idempotent": False}

    def cleanup_artifacts(
        self,
        run_id: str,
        *,
        delete_unpromoted_checkpoints: bool = True,
        delete_state: bool = True,
        drive: DriveStorage | None = None,
    ) -> dict[str, Any]:
        """Explicit, opt-in cleanup of unpromoted intermediate checkpoints and unpinned state folders.

        Strict 409 guardrails (Spec §6.4.4):
        - Rejects if run is active (`queued` / `running` / `stopping`)
        - Rejects if linked `fizgig_session` is active
        - Rejects if any verified state folder of this run is pinned by an active/queued child run
        """
        self._require_enabled()
        run = self.train_repo.get_train_run(self.owner_id, run_id)
        if not run:
            raise APIError("TRAIN_RUN_NOT_FOUND", "炼丹任务不存在", 404)
        if run.get("state") in ACTIVE_TRAIN_RUN_STATES:
            raise APIError("RUN_STILL_ACTIVE", "训练任务仍在运行或停止收尾中，禁止清理中间产物", 409)

        fg_sid = run.get("fizgig_session_id")
        if fg_sid:
            sess = self.train_repo.get_fizgig_session(self.owner_id, str(fg_sid))
            if sess and sess.get("state") in ACTIVE_FIZGIG_SESSION_STATES:
                raise APIError("FIZGIG_SESSION_ACTIVE", "关联的原生 Fizgig 会话仍在活跃中，禁止清理产物", 409)

        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            self.store, self.owner_id, account_id=run.get("drive_account_id"), operation="governance_cleanup"
        )

        run_state_folders: list[str] = []
        storage = drive
        owns_storage = False
        cleaned_checkpoints: list[str] = []
        cleaned_state_folders: list[str] = []
        failed_checkpoints: list[str] = []
        failed_state_folders: list[str] = []
        freed_bytes = 0
        now_iso = utc_isoformat(utcnow())

        try:
            if storage is None:
                if GpuConfig.from_env().real_enabled and run.get("drive_account_id"):
                    storage = DriveStorage.open_for_recorded_account(run, self.repo, self.owner_id, run["drive_account_id"])
                    owns_storage = True
                else:
                    job = self.repo.get("jobs", run["job_id"], self.owner_id) if run.get("job_id") else None
                    if (job or {}).get("provider") == "colab" or (run.get("manifest") or {}).get("drive_file_id"):
                        raise APIError("TRAIN_DRIVE_UNAVAILABLE", "请先恢复该任务的 Drive 连接，再清理训练产物", 409)

            if delete_state:
                with self.store.db_lock(), self.store.Session.begin() as session:
                    self.store.begin_immediate(session)
                    row = session.get(TrainRunRow, run_id, with_for_update=True)
                    data = dict(row.data or {})
                    folders = [
                        str(entry["drive_folder_id"])
                        for entry in data.get("verified_states") or []
                        if isinstance(entry, Mapping) and entry.get("drive_folder_id")
                    ]
                    if data.get("latest_verified_state_folder_id"):
                        folders.append(str(data["latest_verified_state_folder_id"]))
                    run_state_folders = list(dict.fromkeys(folders))
                    if run_state_folders:
                        pinned = self.train_repo.pinned_state_folder_ids_in_tx(session, self.owner_id)
                        if pinned.intersection(run_state_folders):
                            raise APIError(
                                "STATE_PINNED_BY_RESUME_CHILD",
                                "该任务的续训状态正被排队或运行中的子续训任务引用锁定，禁止清理",
                                409,
                            )
                        # Reserve the targets before Drive I/O. Retain the reservation
                        # across failed/ambiguous deletions until cleanup can retry.
                        row.data = {**data, "pending_state_cleanup": run_state_folders}
                        row.version += 1
                        row.updated_at = utcnow()

            if delete_unpromoted_checkpoints:
                for ckpt in self.train_repo.list_checkpoints(self.owner_id, run_id):
                    if ckpt.get("state") in {"promoted", "cleaned"}:
                        continue  # NEVER touch promoted checkpoints or model_library objects
                    dfid = ckpt.get("drive_file_id")
                    removed = True
                    if dfid and storage is not None:
                        try:
                            removed = storage.delete_file(str(dfid))
                        except (GoogleError, APIError):
                            failed_checkpoints.append(ckpt["id"])
                            continue
                    if removed:
                        freed_bytes += int(ckpt.get("size_bytes") or 0)
                    self.train_repo.update_checkpoint(
                        self.owner_id,
                        ckpt["id"],
                        {"cleaned_at": now_iso, "drive_file_id": None},
                        state="cleaned",
                    )
                    cleaned_checkpoints.append(ckpt["id"])

            for folder_id in run_state_folders:
                if storage is not None:
                    try:
                        storage.delete_file(folder_id)
                    except (GoogleError, APIError):
                        failed_state_folders.append(folder_id)
                        continue
                cleaned_state_folders.append(folder_id)

            with self.store.db_lock(), self.store.Session.begin() as session:
                self.store.begin_immediate(session)
                row = session.get(TrainRunRow, run_id, with_for_update=True)
                data = dict(row.data or {})
                if cleaned_state_folders:
                    removed_folders = set(cleaned_state_folders)
                    data["pending_state_cleanup"] = [
                        fid for fid in (data.get("pending_state_cleanup") or []) if fid not in removed_folders
                    ]
                    data["verified_states"] = [
                        entry for entry in (data.get("verified_states") or [])
                        if not isinstance(entry, Mapping) or entry.get("drive_folder_id") not in removed_folders
                    ]
                    if data.get("latest_verified_state_folder_id") in removed_folders:
                        data["latest_verified_state_epoch"] = None
                        data["latest_verified_state_folder_id"] = None
                failed = failed_checkpoints or failed_state_folders
                if cleaned_checkpoints or cleaned_state_folders or not failed:
                    data["artifacts_cleaned_at"] = now_iso
                if delete_unpromoted_checkpoints and delete_state and not failed:
                    data["artifacts_cleaned"] = True
                row.data = data
                row.version += 1
                row.updated_at = utcnow()
        finally:
            if owns_storage and storage is not None:
                storage.close()

        result = {
            "run_id": run_id,
            "cleaned_checkpoint_ids": cleaned_checkpoints,
            "cleaned_state_folder_ids": cleaned_state_folders,
            "freed_bytes": freed_bytes,
            "samples_preserved": True,
            "promoted_models_preserved": True,
        }
        if failed_checkpoints or failed_state_folders:
            raise APIError(
                "TRAIN_ARTIFACT_CLEANUP_FAILED",
                f"Drive 未确认删除 {len(failed_checkpoints)} 个检查点和 {len(failed_state_folders)} 个状态目录，请重试清理",
                502,
                retryable=True,
                detail={
                    **result,
                    "failed_checkpoint_ids": failed_checkpoints,
                    "failed_state_folder_ids": failed_state_folders,
                },
            )
        return result

    def read_sample_thumb(self, run_id: str, checkpoint_id: str, prompt_idx: int) -> bytes:
        self._require_enabled()
        run = self.train_repo.get_train_run(self.owner_id, run_id)
        if not run:
            raise APIError("TRAIN_RUN_NOT_FOUND", "炼丹任务不存在", 404)
        ckpt = self.train_repo.get_checkpoint(self.owner_id, checkpoint_id)
        if not ckpt or ckpt.get("run_id") != run_id:
            raise APIError("CHECKPOINT_NOT_FOUND", "检查点不存在", 404)
        samples = ckpt.get("samples") or []
        matched = None
        for s in samples:
            if isinstance(s, Mapping) and int(s.get("prompt_index", -1)) == int(prompt_idx):
                matched = s
                break
        if not matched or not matched.get("thumb_relpath"):
            raise APIError("THUMB_NOT_FOUND", "样图缩略图不存在", 404)
        root = train_sample_thumbs_dir(self.owner_id, run_id)
        target = (root / str(matched["thumb_relpath"])).resolve()
        if not target.is_relative_to(root) or not target.is_file() or target.is_symlink():
            raise APIError("THUMB_NOT_FOUND", "样图缩略图不存在或已被清理", 404)
        return target.read_bytes()
