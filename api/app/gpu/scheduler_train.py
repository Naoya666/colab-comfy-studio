"""Scheduler mixin for LoRA training (`lora_train`) & Native Fizgig (`fizgig_native`) state machines."""

from __future__ import annotations

import base64
import hashlib
import logging
import re
import time
import uuid
from typing import Any

from app import telegram_notify
from app.common import APIError
from app.config import settings
from app.db import utc_isoformat, utcnow
from app.security import decrypt_secret

from . import ccu
from .caption_service import is_public_site_url, sign_caption_download_url
from .drive import DriveError, DriveStorage
from .instances import InstanceService
from .mcp import MCPTransient
from .model_library import ModelLibrary
from .native import close_ssh_session
from .native_connection import SSH
from .native_ssh import normalize_host_keys
from .train_fizgig_backend import FIZGIG_REMOTE_ROOT, FIZGIG_WEB_PORT, FizgigBackend
from .train_repository import (
    ACTIVE_FIZGIG_SESSION_STATES,
    TERMINAL_TRAIN_RUN_STATES,
    TrainRepository,
    apply_training_stop_control_in_tx,
    downsample_loss_history,
    handle_training_runtime_missing_in_tx,
    sanitize_tail_log_lines,
)
from .train_service import TrainRunService, train_sample_thumbs_dir

log = logging.getLogger(__name__)

_DRIVE_TOKEN_REFRESH_SECONDS = 30 * 60
_EPOCH_FROM_CKPT_RE = re.compile(r"-(\d{3,8})\.safetensors$", re.IGNORECASE)
_EPOCH_FROM_SAMPLE_RE = re.compile(r"_e(\d{3,8})(?:_(\d{1,3}))?(?:_|\.)", re.IGNORECASE)

TRAIN_STAGE_TEXT = {
    "allocate_gpu": "分配炼丹 GPU 实例",
    "prepare_env": "锁定安装 Fizgig 独立环境",
    "fetch_models": "预热单文件训练底模",
    "fetch_dataset": "同步冻结数据集并生成配置",
    "cache_features": "执行 Latent 与文本特征预缓存",
    "train_loop": "执行 LoRA 训练循环",
    "graceful_stopping": "写入早停信号并等待安全存盘同步",
    "finalize": "核验产物并收尾",
    "native_ready": "原生 Fizgig 工作台已就绪",
    "training": "原生 Fizgig 正在执行训练",
    "draining": "正在同步产物并优雅关闭原生 Fizgig",
}


def is_lora_train(job: dict[str, Any] | None) -> bool:
    if not isinstance(job, dict):
        return False
    snap = job.get("snapshot") if isinstance(job.get("snapshot"), dict) else {}
    return bool(
        job.get("job_kind") == "lora_train"
        or job.get("workflow_key") == "tool/lora-train"
        or job.get("lora_train") is True
        or snap.get("lora_train") is True
    )


def is_fizgig_native(job: dict[str, Any] | None) -> bool:
    if not isinstance(job, dict):
        return False
    snap = job.get("snapshot") if isinstance(job.get("snapshot"), dict) else {}
    return bool(
        job.get("job_kind") == "fizgig_native"
        or job.get("workflow_key") == "tool/fizgig-native"
        or job.get("fizgig_native") is True
        or snap.get("fizgig_native") is True
    )


def is_training_job(job: dict[str, Any] | None) -> bool:
    return is_lora_train(job) or is_fizgig_native(job)


def _parse_iso_ts(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None
    from datetime import datetime, timezone

    txt = raw.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(txt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


class SchedulerTrainMixin:
    """Lifecycle hooks for `lora_train` and `fizgig_native` jobs inside the shared Scheduler."""

    def _train_repo(self) -> TrainRepository:
        return TrainRepository(self.db_store)

    def _sync_training_terminal_failure(
        self,
        job: dict[str, Any],
        outcome: str,
        code: str,
        message: str,
    ) -> None:
        """Keep `train_runs` & `fizgig_sessions` synchronized when the underlying GPU job fails/cancels."""
        if not is_training_job(job):
            return
        owner_id = str(job.get("owner_id") or "")
        if not owner_id:
            return
        try:
            train_repo = self._train_repo()
            run_id = job.get("train_run_id") or (job.get("snapshot") or {}).get("train_run_id")
            if run_id:
                run = train_repo.get_train_run(owner_id, str(run_id))
                if run and run.get("state") not in {
                    "completed",
                    "failed",
                    "cancelled",
                    "stopped",
                    "stopped_early",
                    "interrupted_resumable",
                }:
                    target_state = "cancelled" if outcome == "cancelled" else "failed"
                    train_repo.update_train_run(
                        owner_id,
                        str(run_id),
                        {
                            "error_code": code,
                            "error_message": message,
                            "stop_reason": run.get("stop_reason") or code,
                            "finished_at": run.get("finished_at") or utcnow().isoformat(),
                        },
                        state=target_state,
                    )
            sess_id = job.get("fizgig_session_id") or (job.get("snapshot") or {}).get("fizgig_session_id")
            if sess_id:
                sess = train_repo.get_fizgig_session(owner_id, str(sess_id))
                if sess and sess.get("state") not in {"closed", "failed", "suspended_for_headless"}:
                    target_sess_state = "closed" if outcome == "cancelled" else "failed"
                    train_repo.update_fizgig_session(
                        owner_id,
                        str(sess_id),
                        {
                            "error_code": code,
                            "error_message": message,
                        },
                        state=target_sess_state,
                    )
        except Exception as exc:
            log.warning("failed to sync training terminal failure for job %s: %s", job.get("id"), exc)

    def _train_drive_storage(self, job: dict[str, Any], drive_account_id: str | None) -> DriveStorage | None:
        if self._provider_name(job) != "colab" or not drive_account_id:
            return None
        return DriveStorage(
            job,
            self.store,
            owner_id=job["owner_id"],
            account_id=drive_account_id,
        )

    def _train_drive_token(self, job: dict[str, Any], drive_account_id: str | None, *, force_refresh: bool = False) -> str | None:
        storage = self._train_drive_storage(job, drive_account_id)
        if storage is None:
            return None
        try:
            tok = storage._access_token()
            if force_refresh and tok:
                try:
                    fresh = storage._access_token(failed_token=tok)
                    if fresh:
                        return fresh
                except Exception:
                    return tok
            return tok
        except Exception as exc:
            log.warning("training Drive access token unavailable for job %s (%s)", job.get("id"), type(exc).__name__)
            return None
        finally:
            storage.close()

    def _ensure_run_drive_folders(
        self,
        job: dict[str, Any],
        run: dict[str, Any],
    ) -> dict[str, str]:
        """Ensure Drive folder hierarchy `training-runs/<run_id>/{checkpoints,samples,heatmaps,state}`."""
        cached = run.get("drive_subfolders") if isinstance(run.get("drive_subfolders"), dict) else {}
        if cached.get("run") and cached.get("checkpoints") and cached.get("samples") and cached.get("state"):
            return dict(cached)
        if self._provider_name(job) != "colab":
            mock_folders = {
                "run": run.get("drive_run_folder_id") or f"mock_run_{run['id']}",
                "checkpoints": f"mock_ckpt_{run['id']}",
                "samples": f"mock_samp_{run['id']}",
                "heatmaps": f"mock_hmap_{run['id']}",
                "state": f"mock_state_{run['id']}",
            }
            self._train_repo().update_train_run(
                job["owner_id"],
                run["id"],
                {"drive_run_folder_id": mock_folders["run"], "drive_subfolders": mock_folders},
            )
            return mock_folders

        storage = self._train_drive_storage(job, run.get("drive_account_id") or job.get("drive_account_id"))
        if storage is None:
            return {}
        try:
            owner_folder = storage._owner_folder()
            runs_root = storage._cached_folder("training-runs", "training-runs", owner_folder)
            run_folder = run.get("drive_run_folder_id") or storage._cached_folder(f"training-runs/{run['id']}", run["id"], runs_root)
            folders = {
                "run": run_folder,
                "checkpoints": storage._cached_folder(f"training-runs/{run['id']}/checkpoints", "checkpoints", run_folder),
                "samples": storage._cached_folder(f"training-runs/{run['id']}/samples", "samples", run_folder),
                "heatmaps": storage._cached_folder(f"training-runs/{run['id']}/heatmaps", "heatmaps", run_folder),
                "state": storage._cached_folder(f"training-runs/{run['id']}/state", "state", run_folder),
            }
            self._train_repo().update_train_run(
                job["owner_id"],
                run["id"],
                {"drive_run_folder_id": run_folder, "drive_subfolders": folders},
            )
            return folders
        finally:
            storage.close()

    def _training_start(self, job: dict[str, Any]) -> dict[str, Any]:
        lease = self._lease(job)
        if not lease or not lease.get("handle") or lease.get("state") == "deleted":
            return self._begin_failure(job, "train_lease_missing", "炼丹实例租约已失效")
        try:
            job = self.store.prepare_execution(job["id"], job["owner_id"], lease["id"], self.clock())
        except (KeyError, ValueError) as exc:
            return self._begin_failure(job, "train_execution_prepare_failed", str(exc))

        execution_id = job["execution_id"]
        execution = self._get("executions", execution_id, job["owner_id"])
        train_repo = self._train_repo()
        backend = FizgigBackend()
        owner_id = job["owner_id"]
        is_native_fg = is_fizgig_native(job)

        run_id = job.get("train_run_id") or (job.get("snapshot") or {}).get("train_run_id")
        run = train_repo.get_train_run(owner_id, run_id) if run_id else None
        if not run:
            return self._begin_failure(job, "train_run_missing", "炼丹任务记录不存在")

        session_id = job.get("fizgig_session_id") or (job.get("snapshot") or {}).get("fizgig_session_id")
        fg_session = train_repo.get_fizgig_session(owner_id, session_id) if (is_native_fg and session_id) else None
        if is_native_fg and not fg_session:
            return self._begin_failure(job, "fizgig_session_missing", "原生 Fizgig 会话记录不存在")

        actual_spec = job.get("runtime_spec_reported") or job.get("requested_spec")
        instance_id = job.get("instance_id")
        if instance_id:
            inst = self._get("instances", instance_id, owner_id)
            if isinstance(inst, dict):
                actual_spec = inst.get("actual_spec") or inst.get("spec") or actual_spec

        # Recompute adaptive runtime params using actual allocated GPU spec (handles T4 -> L4/A100 upgrade!)
        arch = str(run.get("arch") or "anima")
        cfg = dict(run.get("config") or {})
        runtime_params = (
            backend.resolve_runtime_params(arch, cfg, actual_spec)
            if (not is_native_fg or arch in {"anima", "krea2", "moss", "moss_image"})
            else {"arch": arch, "accelerator": str((actual_spec or {}).get("accelerator") or "L4")}
        )

        # Record CU baseline at start if not yet recorded (or if fresh instance)
        cu_baseline = float(run.get("cu_baseline_at_start") or 0.0)
        if instance_id and cu_baseline == 0.0:
            cu_baseline = float(ccu.instance_allocated_cu(self.store, owner_id, instance_id, now=self.clock()).get("total_cu") or 0.0)

        if execution and execution.get("state") == "starting":
            try:
                use_signed_url = is_public_site_url()
                ttl = max(3600, int(job.get("max_runtime_minutes") or 360) * 60 + 1800)
                drive_account_id = run.get("drive_account_id") or job.get("drive_account_id")

                tokens = ModelLibrary(self.store, owner_id).tokens()
                secrets_payload: dict[str, Any] = {}
                if tokens.get("huggingface"):
                    secrets_payload["hf_token"] = tokens["huggingface"]
                token_issued_at = None
                if not use_signed_url and self._provider_name(job) == "colab":
                    tok = self._train_drive_token(job, drive_account_id, force_refresh=True)
                    if tok:
                        secrets_payload["drive_token"] = tok
                        token_issued_at = self.clock()

                base_models_list: list[dict[str, Any]] = []
                model_paths_by_arch: dict[str, dict[str, str]] = {}

                if is_native_fg:
                    assert fg_session is not None
                    # Pin Native SSH metadata on lease (no CF fallback)
                    lease_patch = {
                        "fizgig_native": True,
                        "service_kind": "fizgig",
                        "remote_port": int(fg_session.get("remote_port") or FIZGIG_WEB_PORT),
                        "native_connection_mode": SSH,
                        "native_bootstrap_job_id": job["id"],
                        "domain_generation": lease.get("domain_generation") or 0,
                    }
                    if lease.get("native_bootstrap_job_id") != job["id"]:
                        lease_patch.update(ssh_host_pubkeys=None, fizgig_ready=False, native_ready=False)
                    lease = self._update("leases", lease["id"], lease_patch, owner_id)

                    from pathlib import Path

                    mounted_bm = fg_session.get("mounted_base_models") or {}
                    include_opt_roles = set(fg_session.get("include_optional_roles") or [])
                    seen_bm_filenames: set[str] = set()
                    for a_name, comp_map in mounted_bm.items():
                        if not isinstance(comp_map, dict):
                            continue
                        model_paths_by_arch[a_name] = {}
                        for role, entry in comp_map.items():
                            if not isinstance(entry, dict) or not entry.get("filename"):
                                continue
                            is_opt = bool(entry.get("optional", False))
                            if (
                                is_opt
                                and not entry.get("default_enabled_native")
                                and role not in include_opt_roles
                                and f"{a_name}:{role}" not in include_opt_roles
                            ):
                                continue
                            bm_spec = dict(entry)
                            if use_signed_url and bm_spec.get("drive_file_id"):
                                bm_spec["signed_drive_url"] = sign_caption_download_url(
                                    job["id"], str(bm_spec["drive_file_id"]), ttl_seconds=ttl, now_epoch=self.clock()
                                )
                            base_name = Path(str(bm_spec["filename"])).name
                            fname_key = base_name.strip().lower()
                            if fname_key not in seen_bm_filenames:
                                seen_bm_filenames.add(fname_key)
                                base_models_list.append(bm_spec)
                            model_paths_by_arch[a_name][role] = f"{FIZGIG_REMOTE_ROOT}/models/{base_name}"

                    for extra in fg_session.get("extra_models") or []:
                        if not isinstance(extra, dict) or not extra.get("filename"):
                            continue
                        extra_spec = dict(extra)
                        extra_spec.setdefault("role", f"custom:{extra_spec.get('model_id') or extra_spec['filename']}")
                        if use_signed_url and extra_spec.get("drive_file_id"):
                            extra_spec["signed_drive_url"] = sign_caption_download_url(
                                job["id"], str(extra_spec["drive_file_id"]), ttl_seconds=ttl, now_epoch=self.clock()
                            )
                        base_name = Path(str(extra_spec["filename"])).name
                        fname_key = base_name.strip().lower()
                        if fname_key not in seen_bm_filenames:
                            seen_bm_filenames.add(fname_key)
                            base_models_list.append(extra_spec)

                    # Datasets for native Fizgig
                    datasets_payload = []
                    for did in fg_session.get("mounted_dataset_ids") or []:
                        ds = train_repo.get_dataset(owner_id, did)
                        if not ds:
                            continue
                        items = [
                            it for it in train_repo.list_ready_items(owner_id, did)
                            if it.get("included", True)
                        ]
                        ds_items = []
                        for it in items:
                            entry = {
                                "item_id": it["id"],
                                "filename": it.get("filename"),
                                "drive_file_id": it.get("drive_file_id"),
                                "sha256": it.get("sha256"),
                                "caption": str(it.get("caption") or "").strip(),
                            }
                            if use_signed_url and it.get("drive_file_id"):
                                entry["download_url"] = sign_caption_download_url(
                                    job["id"], str(it["drive_file_id"]), ttl_seconds=ttl, now_epoch=self.clock()
                                )
                            ds_items.append(entry)
                        slug = f"ds_{did[:12]}"
                        toml_text = backend.render_dataset_toml(
                            image_directory=f"{FIZGIG_REMOTE_ROOT}/datasets/{slug}/dataset",
                            cache_directory=f"{FIZGIG_REMOTE_ROOT}/cache/{slug}",
                            resolution=1024,
                            dataset_label=str(ds.get("name") or slug),
                        )
                        datasets_payload.append({"dataset_id": did, "slug": slug, "items": ds_items, "dataset_toml": toml_text})

                    # Decrypt per-session password & web_session_key in memory only
                    enc_pwd = fg_session.get("encrypted_fizgig_password")
                    enc_key = fg_session.get("encrypted_web_session_key")
                    if not enc_pwd or not enc_key:
                        raise APIError("FIZGIG_AUTH_MISSING", "原生 Fizgig 密钥缺失", 500)
                    fg_pwd = decrypt_secret(str(enc_pwd))
                    fg_key = decrypt_secret(str(enc_key))
                    secrets_payload["fizgig_password"] = fg_pwd

                    prefs_json = backend.render_prefs_json(
                        web_session_key=fg_key,
                        model_paths_by_arch=model_paths_by_arch,
                        lora_output_dir=f"{FIZGIG_REMOTE_ROOT}/output_loras",
                        cache_dir=f"{FIZGIG_REMOTE_ROOT}/cache",
                        dataset_dir=f"{FIZGIG_REMOTE_ROOT}/datasets/{datasets_payload[0]['slug']}/dataset" if datasets_payload else None,
                        web_port=int(fg_session.get("remote_port") or FIZGIG_WEB_PORT),
                    )
                    worker_payload: dict[str, Any] = {
                        "execution_id": execution_id,
                        "mode": "native_webui",
                        "run_id": run["id"],
                        "session_id": fg_session["id"],
                        "run_name": run.get("name") or fg_session["id"],
                        "repo_url": backend.repo_url,
                        "pinned_commit": backend.pinned_commit,
                        "fizgig_root": FIZGIG_REMOTE_ROOT,
                        "output_dir": f"{FIZGIG_REMOTE_ROOT}/output_loras",
                        "remote_port": int(fg_session.get("remote_port") or FIZGIG_WEB_PORT),
                        "base_models": base_models_list,
                        "datasets": datasets_payload,
                        "imported_loras": list(fg_session.get("mounted_loras") or []),
                        "prefs_json": prefs_json,
                        "webui_command": backend.render_webui_command(
                            venv_python=f"{FIZGIG_REMOTE_ROOT}/venv/bin/python",
                            repo_dir=f"{FIZGIG_REMOTE_ROOT}/repo",
                            port=int(fg_session.get("remote_port") or FIZGIG_WEB_PORT),
                        ),
                        "sync_state_enabled": bool(fg_session.get("sync_state_enabled", False)),
                        "max_sync_file_bytes": int(settings.lora_fizgig_max_sync_file_mb) * 1024 * 1024,
                        "graceful_upload_timeout_seconds": int(settings.lora_train_graceful_upload_timeout_seconds),
                    }
                else:
                    # Headless `lora_train` mode
                    bm_map = run.get("base_models") or {}
                    sample_prompts_list = [str(p).strip() for p in (cfg.get("sample_prompts") or []) if str(p).strip()]
                    sample_every = int(cfg.get("sample_every_n_epochs") or 0)
                    want_speed_lora = bool(
                        runtime_params.get("use_speed_lora_preview")
                        and sample_every > 0
                        and sample_prompts_list
                    )
                    local_model_paths: dict[str, str] = {}
                    for role, entry in bm_map.items():
                        if not isinstance(entry, dict) or not entry.get("filename"):
                            continue
                        is_opt = bool(entry.get("optional", False))
                        if is_opt:
                            if role == "speed_lora" and want_speed_lora:
                                pass
                            else:
                                continue
                        bm_spec = dict(entry)
                        if use_signed_url and bm_spec.get("drive_file_id"):
                            bm_spec["signed_drive_url"] = sign_caption_download_url(
                                job["id"], str(bm_spec["drive_file_id"]), ttl_seconds=ttl, now_epoch=self.clock()
                            )
                        base_models_list.append(bm_spec)
                        local_model_paths[role] = f"{FIZGIG_REMOTE_ROOT}/models/{bm_spec['filename']}"

                    snap = job.get("snapshot") or {}
                    manifest_items = list(snap.get("manifest_items") or [])
                    if not manifest_items and run.get("parent_run_id"):
                        manifest_items = TrainRunService(self.store, owner_id).frozen_manifest_items(run)
                    elif not manifest_items and run.get("dataset_id"):
                        manifest_items = [
                            it for it in train_repo.list_ready_items(owner_id, run["dataset_id"])
                            if it.get("included", True)
                        ]
                    ds_items = []
                    for it in manifest_items:
                        entry = {
                            "item_id": it.get("item_id") or it.get("id"),
                            "filename": it.get("filename"),
                            "drive_file_id": it.get("drive_file_id"),
                            "sha256": it.get("sha256"),
                            "caption": str(it.get("caption") or "").strip(),
                        }
                        if use_signed_url and entry.get("drive_file_id"):
                            entry["download_url"] = sign_caption_download_url(
                                job["id"], str(entry["drive_file_id"]), ttl_seconds=ttl, now_epoch=self.clock()
                            )
                        ds_items.append(entry)

                    slug = f"run_{run['id'][:12]}"
                    ds_image_dir = f"{FIZGIG_REMOTE_ROOT}/datasets/{slug}/dataset"
                    ds_toml_path = f"{FIZGIG_REMOTE_ROOT}/datasets/{slug}/dataset.toml"
                    toml_text = backend.render_dataset_toml(
                        image_directory=ds_image_dir,
                        cache_directory=f"{FIZGIG_REMOTE_ROOT}/cache/{slug}",
                        resolution=int(cfg.get("resolution") or 1024),
                        batch_size=int(cfg.get("batch_size") or 1),
                        num_repeats=int(cfg.get("num_repeats") or 1),
                        keep_tokens=int(cfg.get("keep_tokens") or 0),
                        dataset_label=str(run.get("name") or slug),
                    )
                    output_dir = f"{FIZGIG_REMOTE_ROOT}/output_loras/{run['id']}"
                    sample_prompts_file = (
                        f"{FIZGIG_REMOTE_ROOT}/datasets/{slug}/sample_prompts.txt"
                        if (sample_every > 0 and sample_prompts_list)
                        else None
                    )
                    pinned_fid = str(run.get("pinned_state_folder_id") or "").strip() or None
                    resume_state_dir = f"{FIZGIG_REMOTE_ROOT}/resume/{pinned_fid}" if pinned_fid else None
                    resume_state_files: list[dict[str, Any]] = []
                    if pinned_fid and self._provider_name(job) == "colab":
                        st_storage = self._train_drive_storage(job, drive_account_id)
                        if st_storage is not None:
                            try:
                                resp = st_storage._request(
                                    "GET",
                                    f"{st_storage.base_url}/files",
                                    params={
                                        "q": f"'{st_storage._q(pinned_fid)}' in parents and trashed=false",
                                        "fields": "files(id,name,size)",
                                        "pageSize": "100",
                                    },
                                )
                                listed = st_storage._ensure_ok(resp, "列举续训状态文件")
                                for fdoc in listed.get("files") or []:
                                    fid = str(fdoc.get("id") or "").strip()
                                    fname = str(fdoc.get("name") or "").strip()
                                    if not fid or not fname:
                                        continue
                                    entry = {"filename": fname, "drive_file_id": fid}
                                    if use_signed_url:
                                        entry["download_url"] = sign_caption_download_url(
                                            job["id"], fid, ttl_seconds=ttl, now_epoch=self.clock()
                                        )
                                    resume_state_files.append(entry)
                            finally:
                                st_storage.close()
                    cache_cmds = backend.render_cache_commands(
                        venv_python=f"{FIZGIG_REMOTE_ROOT}/venv/bin/python",
                        repo_dir=f"{FIZGIG_REMOTE_ROOT}/repo",
                        arch=arch,
                        dataset_toml_path=ds_toml_path,
                        model_paths=local_model_paths,
                        runtime_params=runtime_params,
                    )
                    train_cmd, runtime_params = backend.render_train_command(
                        venv_python=f"{FIZGIG_REMOTE_ROOT}/venv/bin/python",
                        repo_dir=f"{FIZGIG_REMOTE_ROOT}/repo",
                        arch=arch,
                        run_name=str(run.get("name") or run["id"]),
                        dataset_toml_path=ds_toml_path,
                        output_dir=output_dir,
                        model_paths=local_model_paths,
                        config=cfg,
                        actual_spec=actual_spec,
                        sample_prompts_file=sample_prompts_file,
                        resume_state_dir=resume_state_dir,
                        trigger_word=str(run.get("trigger_word") or ""),
                    )
                    worker_payload = {
                        "execution_id": execution_id,
                        "mode": "headless",
                        "run_id": run["id"],
                        "run_name": str(run.get("name") or run["id"]),
                        "cli_family": runtime_params.get("cli_family") or backend.cli_family(arch),
                        "dataset_image_dir": ds_image_dir,
                        "repo_url": backend.repo_url,
                        "pinned_commit": backend.pinned_commit,
                        "fizgig_root": FIZGIG_REMOTE_ROOT,
                        "output_dir": output_dir,
                        "base_models": base_models_list,
                        "datasets": [{"dataset_id": run.get("dataset_id"), "slug": slug, "items": ds_items, "dataset_toml": toml_text}],
                        "sample_prompts_file": sample_prompts_file,
                        "sample_prompts": sample_prompts_list,
                        "resume_state_dir": resume_state_dir,
                        "resume_state_files": resume_state_files,
                        "cache_commands": cache_cmds,
                        "train_command": train_cmd,
                        "config": cfg,
                        "runtime_params": runtime_params,
                        "sync_state_enabled": bool(cfg.get("save_state", True)),
                        "max_sync_file_bytes": int(settings.lora_fizgig_max_sync_file_mb) * 1024 * 1024,
                        "graceful_upload_timeout_seconds": int(settings.lora_train_graceful_upload_timeout_seconds),
                    }

                self._executor(job).start_training(
                    self._lease_handle(lease),
                    job,
                    execution_id,
                    worker_payload,
                    secrets=secrets_payload,
                )
                job_patch: dict[str, Any] = {
                    "train_runtime_params": runtime_params,
                    "issued_upload_grants": {},
                    "synced_file_keys": [],
                    "train_allowed_file_ids": sorted({
                        str(fid)
                        for fid in [
                            *(bm.get("drive_file_id") for bm in base_models_list if isinstance(bm, dict)),
                            *(
                                it.get("drive_file_id")
                                for ds in (worker_payload.get("datasets") or [])
                                for it in (ds.get("items") or [])
                                if isinstance(it, dict)
                            ),
                            *(
                                lr.get("drive_file_id")
                                for lr in (worker_payload.get("imported_loras") or [])
                                if isinstance(lr, dict)
                            ),
                            *(
                                sf.get("drive_file_id")
                                for sf in (worker_payload.get("resume_state_files") or [])
                                if isinstance(sf, dict)
                            ),
                        ]
                        if fid
                    }),
                }
                if token_issued_at is not None:
                    job_patch["train_drive_token_issued_at"] = token_issued_at
                if is_native_fg and datasets_payload and datasets_payload[0]["dataset_id"] == run.get("dataset_id"):
                    job_patch["snapshot"] = {
                        **(job.get("snapshot") or {}),
                        "manifest_items": [
                            {key: value for key, value in item.items() if key != "download_url"}
                            for item in datasets_payload[0]["items"]
                        ],
                    }
                job = self._update("jobs", job["id"], job_patch, owner_id)
            except APIError as exc:
                return self._begin_failure(job, exc.code, exc.message)
            except MCPTransient as exc:
                retries = int(job.get("train_start_retries") or 0) + 1
                if retries <= 3:
                    log.warning("training start transient retry %d/3 for job %s: %s", retries, job.get("id"), exc)
                    return self._update("jobs", job["id"], {"train_start_retries": retries}, owner_id)
                log.warning("training start failed after retries for job %s: %s", job.get("id"), exc)
                return self._begin_failure(job, "train_start_failed", f"炼丹任务启动失败：{self._safe_error(exc)}")
            except Exception as exc:
                log.warning("training start failed for job %s: %s", job.get("id"), exc)
                return self._begin_failure(job, "train_start_failed", f"炼丹任务启动失败：{self._safe_error(exc)}")
            self._update("executions", execution_id, {"state": "running"}, owner_id)

        # Update run/session/instance states
        train_repo.update_train_run(
            owner_id,
            run["id"],
            {
                "actual_spec": actual_spec,
                "runtime_params": runtime_params,
                "instance_id": instance_id,
                "cu_baseline_at_start": round(cu_baseline, 6),
                "execution_id": execution_id,
            },
            state="running",
        )
        if is_native_fg and fg_session:
            train_repo.update_fizgig_session(
                owner_id,
                fg_session["id"],
                {
                    "actual_spec": actual_spec,
                    "cu_baseline_at_start": round(cu_baseline, 6),
                    "execution_id": execution_id,
                },
                state="preparing",
                instance_id=instance_id,
                lease_id=lease["id"],
            )
            if instance_id:
                try:
                    InstanceService(self.store, config=self.config, clock=self.clock).set_training_mode(
                        owner_id,
                        instance_id,
                        "native_webui",
                        training_active=False,
                        job_id=job["id"],
                        fizgig_session_id=fg_session["id"],
                        train_run_id=run["id"],
                    )
                except Exception:
                    pass
        elif instance_id:
            try:
                InstanceService(self.store, config=self.config, clock=self.clock).set_training_mode(
                    owner_id,
                    instance_id,
                    "headless",
                    training_active=True,
                    job_id=job["id"],
                    train_run_id=run["id"],
                    allow_suspend_idle_webui=True,
                )
            except Exception:
                pass

        job = self._mark_instance("job_busy", job)
        return self._set_state(
            job,
            "running",
            "炼丹任务已启动" if not is_native_fg else "原生 Fizgig 工作台正在启动",
            stage="prepare_env",
            stage_started=self.clock(),
        )

    def _sign_upload_grants(
        self,
        job: dict[str, Any],
        run: dict[str, Any],
        upload_requests: list[dict[str, Any]],
        expired_grants: list[str],
    ) -> dict[str, Any]:
        """Batch-sign Google Drive Resumable Upload Session URLs, deduplicating by file_key."""
        issued = dict(job.get("issued_upload_grants") or {})
        expired_set = {str(k) for k in (expired_grants or [])}
        new_grants: dict[str, Any] = {}
        folders = self._ensure_run_drive_folders(job, run)
        storage = self._train_drive_storage(job, run.get("drive_account_id") or job.get("drive_account_id"))
        state_subfolders: dict[int, str] = {}
        try:
            for req in upload_requests or []:
                if not isinstance(req, dict):
                    continue
                fk = str(req.get("file_key") or "").strip()
                if not fk:
                    continue
                if fk in issued and fk not in expired_set:
                    continue  # Deduplicated: do not re-sign in-flight upload across polls
                kind = str(req.get("kind") or "checkpoint")
                fname = str(req.get("filename") or "artifact.bin")
                mime = str(req.get("mime") or "application/octet-stream")
                size_bytes = int(req.get("size_bytes") or 0)
                sha = str(req.get("sha256") or "")

                if kind == "state_file":
                    ep = int(req.get("state_epoch") or 0)
                    ep_name = f"epoch-{ep:06d}"
                    if ep not in state_subfolders:
                        if storage is not None and folders.get("state"):
                            state_subfolders[ep] = storage._cached_folder(
                                f"training-runs/{run['id']}/state/{ep_name}", ep_name, folders["state"]
                            )
                        else:
                            state_subfolders[ep] = f"mock_state_{run['id']}_{ep_name}"
                    parent_id = state_subfolders[ep]
                elif kind == "sample":
                    parent_id = folders.get("samples") or folders.get("run") or ""
                elif kind == "heatmap":
                    parent_id = folders.get("heatmaps") or folders.get("run") or ""
                else:
                    parent_id = folders.get("checkpoints") or folders.get("run") or ""

                if storage is not None and parent_id:
                    fk_digest = hashlib.sha256(fk.encode("utf-8")).hexdigest()[:40]
                    upload_url = storage.start_resumable_upload(
                        parent_id,
                        fname,
                        mime,
                        size_bytes,
                        app_properties={
                            "studio_run_id": run["id"],
                            "studio_sha256": sha[:64],
                            "studio_file_key": fk_digest,
                        },
                    )
                else:
                    upload_url = (
                        f"https://www.googleapis.com/upload/drive/v3/files"
                        f"?uploadType=resumable&upload_id=mock_{uuid.uuid4().hex[:16]}"
                    )
                grant_doc = {
                    "upload_url": upload_url,
                    "parent_folder_id": parent_id,
                    "issued_at": self.clock(),
                }
                new_grants[fk] = grant_doc
                issued[fk] = {"parent_folder_id": parent_id, "issued_at": grant_doc["issued_at"]}
        finally:
            if storage is not None:
                storage.close()

        if new_grants:
            self._update("jobs", job["id"], {"issued_upload_grants": issued}, job["owner_id"])
        return new_grants

    def _process_completed_uploads(
        self,
        job: dict[str, Any],
        run: dict[str, Any],
        completed_uploads: list[dict[str, Any]],
    ) -> tuple[list[str], int | None]:
        """Verify completed Drive uploads, persist train_checkpoints & switch generational state pointer."""
        owner_id = job["owner_id"]
        train_repo = self._train_repo()
        synced_keys = list(job.get("synced_file_keys") or [])
        synced_set = set(synced_keys)
        new_synced: list[str] = []
        latest_state_epoch = run.get("latest_verified_state_epoch")
        verified_states = list(run.get("verified_states") or [])
        verified_epochs = {int(s["epoch"]) for s in verified_states if isinstance(s, dict) and s.get("epoch") is not None}
        existing_ckpts = train_repo.list_checkpoints(owner_id, run["id"])
        ckpt_by_key = {str(c.get("file_key")): c for c in existing_ckpts if c.get("file_key")}
        ckpt_by_epoch = {int(c["epoch"]): c for c in existing_ckpts if isinstance(c.get("epoch"), int)}
        issued_grants = job.get("issued_upload_grants") if isinstance(job.get("issued_upload_grants"), dict) else {}
        pending_samples_by_epoch: dict[str, list[dict[str, Any]]] = {
            str(k): list(v)
            for k, v in (run.get("pending_samples_by_epoch") or {}).items()
            if isinstance(v, list)
        }
        pending_samples_dirty = False

        # Process checkpoints before samples/heatmaps within the same batch
        ordered_completed = sorted(
            (c for c in (completed_uploads or []) if isinstance(c, dict)),
            key=lambda c: 0 if c.get("kind") == "checkpoint" else 1,
        )

        storage = self._train_drive_storage(job, run.get("drive_account_id") or job.get("drive_account_id"))
        state_folder_to_prune: list[str] = []
        try:
            for item in ordered_completed:
                fk = str(item.get("file_key") or "").strip()
                dfid = str(item.get("drive_file_id") or "").strip()
                if not fk or not dfid or fk in synced_set:
                    continue

                size_bytes = int(item.get("size_bytes") or 0)
                sha = str(item.get("sha256") or "").strip().lower()
                kind = str(item.get("kind") or "checkpoint")

                # Verify remote Drive metadata when real Drive is enabled
                if storage is not None:
                    try:
                        resp = storage._request(
                            "GET",
                            f"{storage.base_url}/files/{dfid}",
                            params={"fields": "id,size,sha256Checksum,trashed"},
                        )
                        meta = storage._ensure_ok(resp, "产物核验")
                        if meta.get("trashed"):
                            continue
                        if int(meta.get("size") or 0) != size_bytes:
                            continue
                        rsha = str(meta.get("sha256Checksum") or "").lower()
                        if rsha and sha and rsha != sha:
                            continue
                    except DriveError:
                        continue

                if kind == "checkpoint":
                    fname = str(item.get("filename") or f"{run['id']}.safetensors")
                    epoch = item.get("epoch")
                    if epoch is None:
                        m = _EPOCH_FROM_CKPT_RE.search(fname)
                        if m:
                            epoch = int(m.group(1))
                    step = item.get("step")
                    if fk not in ckpt_by_key:
                        initial_samples: list[dict[str, Any]] = []
                        initial_hmaps: list[dict[str, Any]] = []
                        if isinstance(epoch, int) and str(epoch) in pending_samples_by_epoch:
                            for queued_item in pending_samples_by_epoch.pop(str(epoch)):
                                if queued_item.get("_kind") == "heatmap":
                                    initial_hmaps.append({k: v for k, v in queued_item.items() if k != "_kind"})
                                else:
                                    initial_samples.append({k: v for k, v in queued_item.items() if k != "_kind"})
                            pending_samples_dirty = True
                        created_ckpt = train_repo.create_checkpoint(
                            owner_id,
                            run["id"],
                            {
                                "file_key": fk,
                                "artifact_origin": item.get("artifact_origin") or (
                                    "native_train" if is_fizgig_native(job) else "headless_train"
                                ),
                                "lora_name": fname.rsplit(".", 1)[0],
                                "epoch": int(epoch) if isinstance(epoch, int) else None,
                                "filename": fname,
                                "drive_file_id": dfid,
                                "size_bytes": size_bytes,
                                "sha256": sha,
                                "samples": initial_samples,
                                "heatmap_thumbs": initial_hmaps,
                            },
                            step=int(step) if isinstance(step, int) else None,
                            state="ready",
                        )
                        ckpt_by_key[fk] = created_ckpt
                        existing_ckpts.append(created_ckpt)
                        if isinstance(epoch, int):
                            ckpt_by_epoch[epoch] = created_ckpt
                    synced_set.add(fk)
                    new_synced.append(fk)

                elif kind in {"sample", "heatmap"}:
                    thumb_rel = None
                    thumb_b64 = item.get("thumb_b64")
                    if isinstance(thumb_b64, str) and thumb_b64:
                        try:
                            raw_thumb = base64.b64decode(thumb_b64)
                            tdir = train_sample_thumbs_dir(owner_id, run["id"])
                            tdir.mkdir(parents=True, exist_ok=True)
                            tname = f"{kind}_{uuid.uuid4().hex[:10]}.webp"
                            (tdir / tname).write_bytes(raw_thumb)
                            thumb_rel = tname
                        except Exception:
                            thumb_rel = None
                    ep = item.get("epoch")
                    parsed_prompt_idx = item.get("prompt_index")
                    sample_fname = str(item.get("filename") or "")
                    if ep is None and sample_fname:
                        sm = _EPOCH_FROM_SAMPLE_RE.search(sample_fname)
                        if sm:
                            ep = int(sm.group(1))
                            if parsed_prompt_idx is None and sm.group(2) is not None:
                                parsed_prompt_idx = int(sm.group(2))
                    target_ckpt = ckpt_by_epoch.get(int(ep)) if isinstance(ep, int) else (existing_ckpts[-1] if existing_ckpts else None)
                    if target_ckpt is None and existing_ckpts:
                        target_ckpt = existing_ckpts[-1]
                    if target_ckpt:
                        if kind == "sample":
                            samples = list(target_ckpt.get("samples") or [])
                            samples.append({
                                "prompt_index": int(parsed_prompt_idx if parsed_prompt_idx is not None else len(samples)),
                                "drive_file_id": dfid,
                                "filename": sample_fname or item.get("filename"),
                                "thumb_relpath": thumb_rel,
                            })
                            train_repo.update_checkpoint(owner_id, target_ckpt["id"], {"samples": samples})
                            target_ckpt["samples"] = samples
                        else:
                            hmaps = list(target_ckpt.get("heatmap_thumbs") or [])
                            hmaps.append({
                                "drive_file_id": dfid,
                                "filename": sample_fname or item.get("filename"),
                                "thumb_relpath": thumb_rel,
                            })
                            train_repo.update_checkpoint(owner_id, target_ckpt["id"], {"heatmap_thumbs": hmaps})
                            target_ckpt["heatmap_thumbs"] = hmaps
                    elif isinstance(ep, int):
                        # Buffer sample/heatmap until same-epoch checkpoint finishes uploading
                        pending_samples_by_epoch.setdefault(str(ep), []).append({
                            "_kind": kind,
                            "prompt_index": int(parsed_prompt_idx or 0),
                            "drive_file_id": dfid,
                            "filename": sample_fname or item.get("filename"),
                            "thumb_relpath": thumb_rel,
                        })
                        pending_samples_dirty = True
                    synced_set.add(fk)
                    new_synced.append(fk)

                elif kind == "state_file":
                    ep = int(item.get("state_epoch") or 0)
                    state_fname = str(item.get("filename") or "")
                    grant_meta = issued_grants.get(fk) if isinstance(issued_grants.get(fk), dict) else {}
                    folder_id = str(grant_meta.get("parent_folder_id") or f"state_folder_{run['id']}_e{ep}")
                    # Fizgig writes & Sidecar uploads `training_state.json` last as the atomic commit marker.
                    if state_fname == "training_state.json":
                        if ep not in verified_epochs:
                            verified_states.append({
                                "epoch": ep,
                                "step": item.get("step"),
                                "drive_folder_id": folder_id,
                                "files_sha256": sha,
                                "verified_at": utc_isoformat(utcnow()),
                            })
                            verified_epochs.add(ep)
                        if latest_state_epoch is None or ep >= int(latest_state_epoch):
                            latest_state_epoch = ep
                            # Keep only latest 1 verified state on Drive, checking pinned_state_folder_id first!
                            pinned = train_repo.list_pinned_state_folder_ids(owner_id)
                            kept_states = []
                            for st_entry in verified_states:
                                st_ep = int(st_entry.get("epoch") or 0)
                                st_fid = str(st_entry.get("drive_folder_id") or "")
                                if st_ep < ep and st_fid and st_fid not in pinned:
                                    state_folder_to_prune.append(st_fid)
                                else:
                                    kept_states.append(st_entry)
                            verified_states = kept_states
                            train_repo.update_train_run(
                                owner_id,
                                run["id"],
                                {
                                    "verified_states": verified_states,
                                    "latest_verified_state_epoch": ep,
                                    "latest_verified_state_folder_id": folder_id,
                                },
                            )
                    synced_set.add(fk)
                    new_synced.append(fk)

            for stale_fid in state_folder_to_prune:
                if storage is not None:
                    try:
                        storage.delete_file(stale_fid)
                    except DriveError:
                        pass
        finally:
            if storage is not None:
                storage.close()

        if pending_samples_dirty:
            train_repo.update_train_run(
                owner_id,
                run["id"],
                {"pending_samples_by_epoch": pending_samples_by_epoch},
            )
            run["pending_samples_by_epoch"] = pending_samples_by_epoch
        if new_synced:
            all_synced = synced_keys + new_synced
            self._update("jobs", job["id"], {"synced_file_keys": all_synced[-2000:]}, owner_id)
            return all_synced, latest_state_epoch
        return synced_keys, latest_state_epoch

    def _training_poll(self, job: dict[str, Any], stage_text: dict[str, str]) -> dict[str, Any]:
        if float(job.get("poll_retry_at") or 0) > self.clock():
            return job
        lease = self._lease(job)
        if not lease or not lease.get("handle") or lease.get("state") == "deleted":
            return self._begin_failure(job, "train_lease_missing", "炼丹实例租约已失效")

        owner_id = job["owner_id"]
        now = self.clock()
        train_repo = self._train_repo()
        is_native_fg = is_fizgig_native(job)
        run_id = job.get("train_run_id") or (job.get("snapshot") or {}).get("train_run_id")
        run = train_repo.get_train_run(owner_id, run_id) if run_id else None
        if not run:
            return self._begin_failure(job, "train_run_missing", "炼丹任务记录不存在")

        session_id = job.get("fizgig_session_id") or (job.get("snapshot") or {}).get("fizgig_session_id")
        fg_session = train_repo.get_fizgig_session(owner_id, session_id) if (is_native_fg and session_id) else None
        instance = self._get("instances", job["instance_id"], owner_id) if job.get("instance_id") else None

        # Compute per-workload incremental CU spent (Spec §6.3.3)
        cu_baseline = float(run.get("cu_baseline_at_start") or 0.0)
        max_cu_budget = (run.get("config") or {}).get("max_cu_budget") or job.get("max_cu_budget")
        cu_spent = 0.0
        budget_exceeded = False
        if job.get("instance_id"):
            cu_snap = ccu.workload_incremental_cu(
                self.store,
                owner_id,
                job["instance_id"],
                cu_baseline_at_start=cu_baseline,
                max_cu_budget=max_cu_budget,
                now=now,
            )
            cu_spent = round(float(cu_snap.get("incremental_cu") or 0.0), 4)
            budget_exceeded = bool(cu_snap.get("budget_exceeded"))

        # Check P0 / P1 / P2 / P3 stop priority enforcement
        hard_deadline = (
            (instance or {}).get("hard_deadline_at")
            or run.get("hard_deadline_at")
            or job.get("hard_deadline_at")
            or lease.get("deadline_epoch")
        )
        soft_deadline = (instance or {}).get("soft_deadline_epoch") or run.get("soft_deadline_epoch")
        if soft_deadline is None and isinstance(hard_deadline, (int, float)):
            soft_deadline = float(hard_deadline) - float(settings.lora_train_graceful_stop_lead_minutes) * 60.0

        stop_ctrl = dict((fg_session.get("stop_control") if (is_native_fg and fg_session) else None) or run.get("stop_control") or {})

        # P0: Absolute hard deadline or force_abort or balance floor
        p0_hit = (
            stop_ctrl.get("requested_mode") == "force_abort"
            or bool((instance or {}).get("force_stop"))
            or bool(lease.get("force_stop"))
            or (isinstance(hard_deadline, (int, float)) and now >= float(hard_deadline))
        )
        # P2: Graceful upload window expired -> escalate immediately to P0 force teardown!
        grace_dl = stop_ctrl.get("grace_deadline_epoch")
        grace_expired = bool(
            stop_ctrl.get("requested_mode") == "save_and_stop"
            and isinstance(grace_dl, (int, float))
            and now >= float(grace_dl)
        )
        if p0_hit or grace_expired:
            reason = "graceful_upload_timeout" if grace_expired else (stop_ctrl.get("requested_reason") or "hard_deadline_reached")
            try:
                self._executor(job).cancel_training_execution(self._lease_handle(lease), job, job["execution_id"])
            except Exception:
                pass
            # Mark any in-flight uploading checkpoints as upload_aborted
            for ckpt in train_repo.list_checkpoints(owner_id, run["id"]):
                if ckpt.get("state") == "uploading":
                    train_repo.update_checkpoint(owner_id, ckpt["id"], {"abort_reason": reason}, state="upload_aborted")
            has_state = bool(run.get("latest_verified_state_folder_id"))
            next_run_state = "interrupted_resumable" if has_state else "stopped_early"
            train_repo.update_train_run(
                owner_id,
                run["id"],
                {"stop_reason": reason, "cu_spent": cu_spent, "graceful_timeout": grace_expired},
                state=next_run_state,
            )
            if is_native_fg and fg_session:
                train_repo.update_fizgig_session(
                    owner_id,
                    fg_session["id"],
                    {"close_reason": reason, "training_active": False},
                    state="closed",
                )
                if self._provider_name(job) == "colab":
                    close_ssh_session(lease)
            if job.get("instance_id"):
                self._update(
                    "instances",
                    job["instance_id"],
                    {"force_stop": True, "graceful_timeout": grace_expired},
                    owner_id,
                )
            with self.db_store.db_lock(), self.db_store.Session() as db_sess:
                self.db_store.begin_immediate(db_sess)
                telegram_notify.notify_training_event_in_tx(
                    db_sess,
                    owner_id,
                    status=next_run_state,
                    run_id=run["id"],
                    name=str(run.get("name") or run["id"]),
                    arch=run.get("arch"),
                    spec=run.get("actual_spec") or run.get("requested_spec"),
                    verified_epoch=run.get("latest_verified_state_epoch"),
                    cu_spent=cu_spent,
                    reason=reason,
                    now=now,
                )
                db_sess.commit()
            return self._set_state(
                job,
                "cleaning_up",
                f"炼丹任务触发止损回收（{reason}）",
                requested_outcome="cancelled",
                cleanup_final_state="completed" if has_state else "cancelled",
                error_code=reason,
                graceful_timeout=grace_expired,
            )

        # P1: Soft deadline or single-workload CU budget exceeded -> persist save_and_stop
        if stop_ctrl.get("requested_mode") is None:
            p1_reason = None
            if isinstance(soft_deadline, (int, float)) and now >= float(soft_deadline):
                p1_reason = "soft_deadline_lead"
            elif budget_exceeded:
                p1_reason = "cu_budget_reached"
            elif is_native_fg and fg_session and fg_session.get("state") == "ready" and not fg_session.get("training_active"):
                # P3: Native Fizgig dual-signal idle auto-reclaim
                idle_min = int((instance or {}).get("retain_idle_minutes") or settings.lora_fizgig_idle_retention_minutes)
                last_act = _parse_iso_ts(fg_session.get("last_proxy_activity_at")) or _parse_iso_ts(fg_session.get("created_at"))
                if last_act is not None and (now - last_act) >= idle_min * 60.0:
                    p1_reason = "fizgig_idle_timeout"
            if p1_reason:
                raw_grace = now + float(settings.lora_train_graceful_upload_timeout_seconds)
                eff_grace = min(raw_grace, float(hard_deadline)) if isinstance(hard_deadline, (int, float)) else raw_grace
                with self.db_store.db_lock(), self.db_store.Session() as db_sess:
                    self.db_store.begin_immediate(db_sess)
                    apply_training_stop_control_in_tx(
                        db_sess,
                        owner_id,
                        mode="save_and_stop",
                        reason=p1_reason,
                        now=now,
                        grace_deadline_epoch=eff_grace,
                        run_id=run["id"],
                        job_id=job["id"],
                        instance_id=job.get("instance_id"),
                    )
                    db_sess.commit()
                run = train_repo.get_train_run(owner_id, run["id"]) or run
                if is_native_fg and fg_session:
                    fg_session = train_repo.get_fizgig_session(owner_id, fg_session["id"]) or fg_session
                stop_ctrl = dict((fg_session.get("stop_control") if (is_native_fg and fg_session) else None) or run.get("stop_control") or {})

        # Intranet Drive token refresh (> 45 min) for Headless mode ONLY (NEVER for Native WebUI!)
        refreshed_token = None
        if not is_native_fg and self._provider_name(job) == "colab":
            issued_at = float(job.get("train_drive_token_issued_at") or 0)
            if issued_at > 0 and (now - issued_at) >= _DRIVE_TOKEN_REFRESH_SECONDS:
                refreshed_token = self._train_drive_token(
                    job, run.get("drive_account_id") or job.get("drive_account_id"), force_refresh=True
                )
                if refreshed_token:
                    job = self._update("jobs", job["id"], {"train_drive_token_issued_at": now}, owner_id)

        # Redeliver unacked stop_control persistently across restarts
        control_to_send = None
        if stop_ctrl.get("requested_mode") and not stop_ctrl.get("ack_at"):
            control_to_send = {
                "requested_mode": stop_ctrl["requested_mode"],
                "requested_reason": stop_ctrl.get("requested_reason"),
                "command_id": stop_ctrl.get("command_id"),
            }

        pending_grants = dict(job.get("pending_upload_grants") or {}) if isinstance(job.get("pending_upload_grants"), dict) else {}
        try:
            result = self._executor(job).poll_training(
                self._lease_handle(lease),
                job,
                control=control_to_send,
                upload_grants=pending_grants or None,
                synced_file_keys=job.get("synced_file_keys") or [],
                verified_latest_state_epoch=run.get("latest_verified_state_epoch"),
                refreshed_drive_token=refreshed_token,
            )
            if pending_grants:
                job = self._update("jobs", job["id"], {"pending_upload_grants": {}}, owner_id)
                pending_grants = {}
        except Exception as exc:
            tries = int(job.get("poll_retry_count") or 0) + 1
            if isinstance(exc, MCPTransient) and tries <= 5:
                return self._set_state(
                    job,
                    "running",
                    "炼丹连接中断，正在重试",
                    poll_retry_count=tries,
                    poll_retry_at=now + min(2**tries, 30),
                )
            return self._begin_failure(job, "train_poll_failed", f"无法读取远端炼丹状态：{self._safe_error(exc)}")

        if result.get("execution_id") not in {None, job["execution_id"]}:
            return self._begin_failure(job, "train_execution_id_mismatch", "炼丹执行标识不匹配")

        # Acknowledge control command if worker echoed ack_command_id
        if (
            stop_ctrl.get("command_id")
            and result.get("ack_command_id") == stop_ctrl["command_id"]
            and not stop_ctrl.get("ack_at")
        ):
            stop_ctrl["ack_at"] = now

        # Process completed uploads & batch-sign any new / expired upload requests
        completed_uploads = result.get("completed_uploads") or []
        synced_keys, latest_ep = self._process_completed_uploads(job, run, completed_uploads)
        upload_requests = result.get("upload_requests") or []
        expired_grants = result.get("expired_grants") or []
        new_grants = self._sign_upload_grants(job, run, upload_requests, expired_grants)
        if new_grants:
            merged_grants = {**pending_grants, **new_grants}
            job = self._update("jobs", job["id"], {"pending_upload_grants": merged_grants}, owner_id)
            # Deliver newly signed grants immediately on a quick follow-up probe; if transient error occurs,
            # pending_upload_grants remains persisted and will be redelivered on the next poll tick.
            try:
                result = self._executor(job).poll_training(
                    self._lease_handle(lease),
                    job,
                    control=control_to_send,
                    upload_grants=merged_grants,
                    synced_file_keys=synced_keys,
                    verified_latest_state_epoch=latest_ep,
                )
                job = self._update("jobs", job["id"], {"pending_upload_grants": {}}, owner_id)
                if result.get("completed_uploads"):
                    synced_keys, latest_ep = self._process_completed_uploads(job, run, result["completed_uploads"])
            except Exception as exc:
                log.warning("transient error delivering upload grants for job %s (will retry next tick): %s", job["id"], type(exc).__name__)

        # Update run metrics, loss_history (<=1000 points), and sanitized tail_log (<=200 lines)
        existing_loss = list(run.get("loss_history") or [])
        incoming_loss = result.get("loss_points") or []
        last_seq = max((int(p.get("seq") or 0) for p in existing_loss if isinstance(p, dict)), default=0)
        for pt in incoming_loss:
            if isinstance(pt, dict) and int(pt.get("seq") or 0) > last_seq:
                existing_loss.append(pt)
                last_seq = int(pt.get("seq") or 0)

        run_patch: dict[str, Any] = {
            "stop_control": stop_ctrl,
            "cu_spent": cu_spent,
            "loss_history": downsample_loss_history(existing_loss),
        }
        if isinstance(result.get("progress"), dict):
            run_patch["progress"] = result["progress"]
        if isinstance(result.get("telemetry"), dict):
            run_patch["telemetry"] = result["telemetry"]
        if isinstance(result.get("tail_log"), list):
            run_patch["tail_log"] = sanitize_tail_log_lines(result["tail_log"])
        train_repo.update_train_run(owner_id, run["id"], run_patch)

        remote_state = str(result.get("state") or "running")
        training_active = bool(result.get("training_active"))

        if remote_state == "runtime_missing":
            err_code = str(result.get("error_code") or "gpu_runtime_missing")
            err_msg = str(result.get("error_message") or "Colab 运行时已被上游回收或断开")
            with self.db_store.db_lock(), self.db_store.Session() as db_sess:
                self.db_store.begin_immediate(db_sess)
                handle_training_runtime_missing_in_tx(
                    db_sess,
                    owner_id,
                    instance_id=str(job.get("instance_id") or ""),
                    job_id=job["id"],
                    checked_at=now,
                    error_code=err_code,
                    error_message=err_msg,
                )
                db_sess.commit()
            if is_native_fg and self._provider_name(job) == "colab":
                close_ssh_session(lease)
            return self._begin_failure(job, err_code, err_msg)

        # Pin SSH host keys & update Native Fizgig readiness
        if is_native_fg and fg_session:
            raw_keys = result.get("ssh_host_pubkeys")
            if raw_keys and not lease.get("ssh_host_pubkeys"):
                try:
                    norm_keys = normalize_host_keys(raw_keys)
                    lease = self._update("leases", lease["id"], {"ssh_host_pubkeys": norm_keys}, owner_id)
                except ValueError:
                    pass
            if remote_state in {"ready", "training"}:
                if not lease.get("fizgig_ready"):
                    lease = self._update("leases", lease["id"], {"fizgig_ready": True, "native_ready": True}, owner_id)
                sess_next = "training" if training_active else "ready"
                ckpts_cnt = len(train_repo.list_checkpoints(owner_id, run["id"]))
                train_repo.update_fizgig_session(
                    owner_id,
                    fg_session["id"],
                    {
                        "training_active": training_active,
                        "pending_sync_files": int(result.get("pending_sync_files") or 0),
                        "synced_checkpoint_count": ckpts_cnt,
                        "stop_control": stop_ctrl,
                    },
                    state=sess_next,
                    instance_id=job.get("instance_id"),
                    lease_id=lease["id"],
                )
                if job.get("instance_id"):
                    self._update("instances", job["instance_id"], {"training_active": training_active}, owner_id)
            elif remote_state in {"closed", "stopped"}:
                train_repo.update_fizgig_session(
                    owner_id,
                    fg_session["id"],
                    {"training_active": False, "close_reason": fg_session.get("close_reason") or "closed"},
                    state="closed",
                )
                train_repo.update_train_run(owner_id, run["id"], {"cu_spent": cu_spent}, state="completed")
                if self._provider_name(job) == "colab":
                    close_ssh_session(lease)
                return self._set_state(
                    job,
                    "cleaning_up",
                    "原生 Fizgig 会话已优雅关闭",
                    cleanup_final_state="completed",
                )

        # Headless completion / early stop / failure
        if remote_state == "failed":
            err_code = str(result.get("error_code") or "train_worker_failed")
            err_msg = str(result.get("error_message") or "远端训练异常退出")
            has_state = bool((train_repo.get_train_run(owner_id, run["id"]) or {}).get("latest_verified_state_folder_id"))
            next_state = "interrupted_resumable" if has_state else "failed"
            train_repo.update_train_run(
                owner_id,
                run["id"],
                {"error_code": err_code, "error_message": err_msg, "cu_spent": cu_spent},
                state=next_state,
            )
            if is_native_fg and fg_session:
                train_repo.update_fizgig_session(owner_id, fg_session["id"], {"close_reason": err_code}, state="failed")
                if self._provider_name(job) == "colab":
                    close_ssh_session(lease)
            return self._begin_failure(job, err_code, err_msg)

        if not is_native_fg and remote_state in {"completed", "stopped_early", "stopped"}:
            final_run_state = "completed" if remote_state == "completed" else "stopped_early"
            # Determine if a fuse or budget triggered early stop (must bypass retained_idle!)
            stop_reason = stop_ctrl.get("requested_reason")
            fuse_or_budget = stop_reason in {"cu_daily_limit", "cu_budget_reached", "soft_deadline_lead"}
            train_repo.update_train_run(
                owner_id,
                run["id"],
                {"cu_spent": cu_spent, "stop_reason": stop_reason},
                state=final_run_state,
            )
            if job.get("instance_id") and fuse_or_budget:
                self._update("instances", job["instance_id"], {"force_stop": True}, owner_id)
            with self.db_store.db_lock(), self.db_store.Session() as db_sess:
                self.db_store.begin_immediate(db_sess)
                telegram_notify.notify_training_event_in_tx(
                    db_sess,
                    owner_id,
                    status=final_run_state,
                    run_id=run["id"],
                    name=str(run.get("name") or run["id"]),
                    arch=run.get("arch"),
                    spec=run.get("actual_spec") or run.get("requested_spec"),
                    verified_epoch=(train_repo.get_train_run(owner_id, run["id"]) or {}).get("latest_verified_state_epoch"),
                    cu_spent=cu_spent,
                    reason=stop_reason,
                    now=now,
                )
                db_sess.commit()
            return self._set_state(
                job,
                "cleaning_up",
                "炼丹任务已完成" if final_run_state == "completed" else "炼丹任务已安全早停保存",
                cleanup_final_state="completed",
            )

        # Still running: update stage if changed
        stage = result.get("stage")
        merged_stages = {**stage_text, **TRAIN_STAGE_TEXT}
        job_patch: dict[str, Any] = {"poll_retry_count": 0, "poll_retry_at": 0}
        if isinstance(stage, str) and stage in merged_stages and stage != job.get("stage"):
            job_patch.update(stage=stage, stage_started=now)
            self._event(job, "running", merged_stages[stage])
        return self._update("jobs", job["id"], job_patch, owner_id)


def reconcile_training_watchdog(store, *, now_epoch: float | None = None) -> int:
    """Multi-process-safe watchdog reconciliation for uploading checkpoints & orphaned fizgig sessions."""
    now = float(time.time() if now_epoch is None else now_epoch)
    del now
    recovered = 0
    from sqlalchemy import select

    from .train_repository import FizgigSessionRow, TrainCheckpointRow, TrainRunRow

    with store.db_lock(), store.Session() as session:
        store.begin_immediate(session)
        # 1. Converge checkpoints stuck in 'uploading' whose parent train_run is already terminal
        uploading_ckpts = session.scalars(
            select(TrainCheckpointRow).where(TrainCheckpointRow.state == "uploading")
        ).all()
        for ckpt in uploading_ckpts:
            run_row = session.get(TrainRunRow, ckpt.run_id)
            if run_row is None or run_row.state in TERMINAL_TRAIN_RUN_STATES:
                cdata = dict(ckpt.data or {})
                cdata["abort_reason"] = "run_terminal_reconcile"
                ckpt.state = "upload_aborted"
                ckpt.data = cdata
                ckpt.version = int(ckpt.version or 0) + 1
                ckpt.updated_at = utcnow()
                recovered += 1

        # 2. Converge active fizgig_sessions whose linked instance is already deleted
        from app.db import MODELS as DB_MODELS

        instance_model = DB_MODELS.get("gpu_instances")
        active_sessions = session.scalars(
            select(FizgigSessionRow).where(FizgigSessionRow.state.in_(tuple(ACTIVE_FIZGIG_SESSION_STATES)))
        ).all()
        for srow in active_sessions:
            if not srow.instance_id or instance_model is None:
                continue
            inst = session.get(instance_model, srow.instance_id)
            if inst is None or inst.owner_id != srow.owner_id or inst.state == "deleted":
                sdata = dict(srow.data or {})
                sdata["close_reason"] = sdata.get("close_reason") or "instance_deleted_reconcile"
                sdata["training_active"] = False
                srow.state = "closed"
                srow.data = sdata
                srow.version = int(srow.version or 0) + 1
                srow.updated_at = utcnow()
                recovered += 1

        if recovered > 0:
            session.commit()
    return recovered
