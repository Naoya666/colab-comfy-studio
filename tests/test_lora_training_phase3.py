"""Stage 3 offline regression tests: Krea-2 RAW & MOSS-Image Base recipes, CLI, presets, resume & Repair Studio."""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

import pytest
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu import train_worker
from app.gpu.compute import GpuConfig, MockColabProvider, MockGPUExecutor
from app.gpu.drive import DriveError
from app.gpu.instances import InstanceService
from app.gpu.model_library import ModelLibrary
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.gpu.train_fizgig_backend import DEFAULT_MOSS_LOWNOISE_SCHEDULE, FizgigBackend
from app.gpu.train_recipes import (
    bind_base_model_preset_to_library,
    list_recipes_payload,
    resolve_base_models_for_owner,
)
from app.gpu.train_repository import TrainRepository
from app.gpu.train_service import TrainRunService
from app.main import app
from fastapi.testclient import TestClient
from sqlalchemy import event


def _make_store(tmp_path: Path) -> Store:
    db_path = tmp_path / "studio_p3.db"
    return Store(f"sqlite:///{db_path}")


def _seed_owner(st: Store, owner_id: str = "u_p3") -> dict[str, str]:
    repo = Repository(st)
    acct = repo.create(
        "accounts",
        owner_id,
        {
            "alias": "p3-ultra",
            "email_masked": "p3***@example.com",
            "provider": "colab",
            "enabled": True,
            "archived": False,
            "native_ssh_supported": True,
            "credentials": {"token": "mock"},
        },
        record_id="acct_p3",
    )
    ModelLibrary(repo, owner_id).save_storage(acct["id"])
    t_repo = TrainRepository(st)
    ds = t_repo.create_dataset(
        owner_id,
        {
            "name": "p3_portrait_set",
            "target_arch": "krea2",
            "concept_type": "character",
            "trigger_word": "sks_krea",
            "keep_tokens": 1,
            "rgba_bg_color": "#FFFFFF",
        },
        dataset_id="ds_p3",
    )
    for idx in range(4):
        t_repo.create_item_atomic(
            owner_id,
            ds["id"],
            sha256=f"{idx:064x}",
            data={
                "filename": f"img_{idx:02d}.png",
                "mime": "image/png",
                "size_bytes": 12345,
                "drive_file_id": f"drv_img_{idx:02d}",
                "caption": f"sks_krea, portrait photo {idx}",
                "included": True,
                "width": 1024,
                "height": 1024,
            },
            max_images=500,
        )
    return {"owner_id": owner_id, "account_id": acct["id"], "dataset_id": ds["id"]}


@pytest.fixture
def prepared_resume(tmp_path: Path):
    store = _make_store(tmp_path)
    seed = _seed_owner(store)
    svc = TrainRunService(store, seed["owner_id"])
    parent = svc.submit_run(
        {"dataset_id": seed["dataset_id"], "recipe_id": "krea2-character"},
        idempotency_key="parent",
    )
    svc.repo.update("jobs", parent["job_id"], {"state": "completed"}, svc.owner_id)
    parent = svc.train_repo.update_train_run(
        svc.owner_id,
        parent["id"],
        {
            "verified_states": [{"epoch": 2, "drive_folder_id": "drive_state"}],
            "latest_verified_state_folder_id": "drive_state",
            "latest_verified_state_epoch": 2,
        },
        state="completed",
    )
    return svc, parent


def test_resume_inherits_frozen_inputs_through_legacy_children(prepared_resume):
    svc, parent = prepared_resume
    owner = svc.owner_id
    frozen = svc.repo.get("jobs", parent["job_id"], owner)["snapshot"]["manifest_items"]
    item = svc.train_repo.get_item(owner, parent["dataset_id"], frozen[0]["item_id"])
    svc.train_repo.update_item_with_version(
        owner, parent["dataset_id"], item["id"], expected_version=item["version"],
        caption="edited after submit", included=False,
    )
    first = svc.resume_run(parent["id"], {"max_train_epochs": 6}, idempotency_key="resume")
    first_job = svc.repo.get("jobs", first["job_id"], owner)
    assert first_job["snapshot"]["manifest_items"] == frozen

    legacy_snapshot = dict(first_job["snapshot"])
    legacy_snapshot.pop("manifest_items")
    svc.repo.update("jobs", first["job_id"], {"state": "completed", "snapshot": legacy_snapshot}, owner)
    svc.train_repo.update_train_run(
        owner, first["id"], {"latest_verified_state_folder_id": "second_state", "latest_verified_state_epoch": 6},
        state="completed",
    )
    second = svc.resume_run(first["id"], {"max_train_epochs": 9}, idempotency_key="resume-again")
    assert svc.repo.get("jobs", second["job_id"], owner)["snapshot"]["manifest_items"] == frozen


@pytest.mark.parametrize("resume", [False, True])
def test_train_enqueue_failure_rolls_back_run_and_allows_retry(prepared_resume, resume):
    svc, parent = prepared_resume
    owner = svc.owner_id

    def submit():
        if resume:
            return svc.resume_run(parent["id"], {"max_train_epochs": 6}, idempotency_key="retry")
        return svc.submit_run({"dataset_id": parent["dataset_id"]}, idempotency_key="retry")

    def fail_insert(_conn, _cursor, statement, *_):
        if statement.startswith("INSERT INTO gpu_jobs"):
            raise RuntimeError("injected queue write failure")

    event.listen(svc.store.engine, "before_cursor_execute", fail_insert)
    try:
        with pytest.raises(RuntimeError, match="injected queue write failure"):
            submit()
    finally:
        event.remove(svc.store.engine, "before_cursor_execute", fail_insert)
    assert [run["id"] for run in svc.train_repo.list_train_runs(owner)] == [parent["id"]]
    assert svc.train_repo.list_pinned_state_folder_ids(owner) == set()

    run = submit()
    assert svc.repo.get("jobs", run["job_id"], owner)["train_run_id"] == run["id"]
    assert submit()["id"] == run["id"]


def test_cleanup_reserves_resume_state_and_keeps_failed_drive_references(prepared_resume):
    svc, parent = prepared_resume
    owner = svc.owner_id
    checkpoints = [
        svc.train_repo.create_checkpoint(
            owner, parent["id"], {"drive_file_id": fid, "size_bytes": 1024}, state="ready"
        )
        for fid in ("removed", "failed")
    ]

    class Drive:
        failed = True

        def delete_file(self, fid):
            if fid == "drive_state":
                with pytest.raises(APIError) as exc:
                    svc.resume_run(parent["id"], {"max_train_epochs": 6}, idempotency_key="racing-resume")
                assert exc.value.code == "RESUME_STATE_CLEANUP_PENDING"
            if self.failed and fid != "removed":
                raise DriveError("HTTP 503")
            return fid != "failed"  # Drive 404 after an earlier ambiguous deletion.

    drive = Drive()
    with pytest.raises(APIError) as exc:
        svc.cleanup_artifacts(parent["id"], drive=drive)
    assert exc.value.code == "TRAIN_ARTIFACT_CLEANUP_FAILED"
    assert exc.value.detail["cleaned_checkpoint_ids"] == [checkpoints[0]["id"]]
    assert exc.value.detail["failed_checkpoint_ids"] == [checkpoints[1]["id"]]
    assert exc.value.detail["failed_state_folder_ids"] == ["drive_state"]
    assert svc.train_repo.get_checkpoint(owner, checkpoints[1]["id"])["drive_file_id"] == "failed"
    updated = svc.train_repo.get_train_run(owner, parent["id"])
    assert updated["latest_verified_state_folder_id"] == "drive_state"
    assert not updated.get("artifacts_cleaned")

    drive.failed = False
    cleaned = svc.cleanup_artifacts(parent["id"], drive=drive)
    assert cleaned["cleaned_checkpoint_ids"] == [checkpoints[1]["id"]]
    assert cleaned["cleaned_state_folder_ids"] == ["drive_state"]
    assert cleaned["freed_bytes"] == 0
    updated = svc.train_repo.get_train_run(owner, parent["id"])
    assert updated["artifacts_cleaned"]
    assert not updated["pending_state_cleanup"]
    assert updated["latest_verified_state_folder_id"] is None


def test_phase3_recipes_catalog_and_pinned_fizgig_cli(tmp_path: Path):
    st = _make_store(tmp_path)
    seed = _seed_owner(st)
    repo = Repository(st)
    backend = FizgigBackend()

    payload = list_recipes_payload(repo, seed["owner_id"], gpu_spec="L4")
    assert len(payload["recipes"]) == 6
    assert all(r["available"] is True for r in payload["recipes"])
    assert "catalog" in payload and "base_model_catalog" in payload
    assert payload["selected_capabilities"]["krea2"]["gpu_accelerator"] == "L4"
    assert payload["selected_capabilities"]["moss"]["gpu_accelerator"] == "L4"

    # Verify pinned Fizgig v9.9.5 official filenames for Krea-2 & MOSS-Image
    krea_comps = payload["base_model_catalog"]["krea2"]["components"]
    assert krea_comps["dit"]["filename"] == "krea2_raw_bf16.safetensors"
    assert krea_comps["dit"]["repo_id"] == "Comfy-Org/Krea-2"
    assert krea_comps["speed_lora"]["filename"] == "krea2_turbo_lora_rank_64_bf16.safetensors"
    assert krea_comps["speed_lora"]["optional"] is True
    assert krea_comps["speed_lora"]["default_enabled_headless"] is True

    moss_comps = payload["base_model_catalog"]["moss"]["components"]
    assert moss_comps["dit"]["filename"] == "moss_image_base_bf16.safetensors"
    assert moss_comps["text_encoder"]["filename"] == "qwen3.5_9b_int8_convrot.safetensors"
    assert moss_comps["vae"]["filename"] == "flux2-vae_small.safetensors"

    # Existing Drive flux2-vae.safetensors matches via alt_filenames
    repo.create(
        "model_library",
        seed["owner_id"],
        {
            "filename": "flux2-vae.safetensors",
            "display_name": "FLUX.2 VAE",
            "model_type": "vae",
            "state": "ready",
            "drive_file_id": "drv_flux2_vae",
            "drive_account_id": seed["account_id"],
        },
        record_id="ml_flux2_vae",
    )
    resolved_moss = resolve_base_models_for_owner(repo, seed["owner_id"], "moss", download_priority="drive_first")
    assert resolved_moss["vae"]["in_drive"] is True
    assert resolved_moss["vae"]["drive_file_id"] == "drv_flux2_vae"
    assert resolved_moss["vae"]["resolved_source"] == "drive_library"

    # Krea-2 capability matrix: T4 rejected, L4 forbids bf16 and auto -> int8 + 16 block-swap, A100 -> bf16 + 0
    with pytest.raises(APIError) as exc_vram:
        backend.validate_config("krea2", {}, "T4")
    assert exc_vram.value.code == "GPU_VRAM_INSUFFICIENT"

    with pytest.raises(APIError) as exc_bf16:
        backend.validate_config("krea2", {"precision_mode": "bf16"}, "L4")
    assert exc_bf16.value.code == "CAPABILITY_CONFLICT"

    # Distilled base models & incompatible TE builds are blocked
    with pytest.raises(APIError) as exc_distilled:
        backend.validate_config(
            "krea2",
            {},
            "L4",
            base_models={"dit": {"filename": "krea2_turbo_fp8_scaled.safetensors"}},
        )
    assert exc_distilled.value.code == "DISTILLED_BASE_FORBIDDEN"

    with pytest.raises(APIError) as exc_bad_te:
        backend.validate_config(
            "moss",
            {},
            "L4",
            base_models={"text_encoder": {"filename": "qwen3.5_9b_w4a8_gptq.safetensors"}},
        )
    assert exc_bad_te.value.code == "INCOMPATIBLE_TEXT_ENCODER"

    # NF4 must force effective_block_swap = 0 and omit --blocks_to_swap
    krea_nf4_argv, krea_nf4_rt = backend.render_train_command(
        venv_python="/venv/bin/python",
        repo_dir="/repo",
        arch="krea2",
        run_name="krea_nf4",
        dataset_toml_path="/ds/dataset.toml",
        output_dir="/out",
        model_paths={
            "dit": "/m/krea2_raw_bf16.safetensors",
            "vae": "/m/qwen_image_vae.safetensors",
            "text_encoder": "/m/qwen3vl_4b_fp8_scaled.safetensors",
            "speed_lora": "/m/krea2_turbo_lora_rank_64_bf16.safetensors",
        },
        config={"precision_mode": "nf4", "block_swap": 16, "sample_every_n_epochs": 4, "use_speed_lora_preview": True},
        actual_spec="L4",
        sample_prompts_file="/ds/sample_prompts.txt",
        trigger_word="sks_krea",
    )
    assert krea_nf4_rt["effective_block_swap"] == 0
    assert "--blocks_to_swap" not in krea_nf4_argv
    assert "--speed_lora" in krea_nf4_argv
    assert "/m/krea2_turbo_lora_rank_64_bf16.safetensors" in krea_nf4_argv
    assert "--trigger_word" in krea_nf4_argv and "sks_krea" in krea_nf4_argv

    # Krea-2 on L4 with auto precision -> int8 + 16 block-swap; A100 upgrade -> bf16 + 0 block-swap
    krea_l4_argv, krea_l4_rt = backend.render_train_command(
        venv_python="/venv/bin/python",
        repo_dir="/repo",
        arch="krea2",
        run_name="krea_l4",
        dataset_toml_path="/ds/dataset.toml",
        output_dir="/out",
        model_paths={
            "dit": "/m/krea2_raw_bf16.safetensors",
            "vae": "/m/qwen_image_vae.safetensors",
            "text_encoder": "/m/qwen3vl_4b_fp8_scaled.safetensors",
            "speed_lora": "/m/krea2_turbo_lora_rank_64_bf16.safetensors",
        },
        config={"precision_mode": "auto", "block_swap": "auto", "sample_every_n_epochs": 4},
        actual_spec="L4",
        sample_prompts_file="/ds/sample_prompts.txt",
    )
    assert krea_l4_rt["effective_precision"] == "int8"
    assert krea_l4_rt["effective_block_swap"] == 8
    assert "--blocks_to_swap" in krea_l4_argv and "8" in krea_l4_argv

    krea_a100_rt = backend.resolve_runtime_params("krea2", {"precision_mode": "auto", "block_swap": "auto"}, "A100")
    assert krea_a100_rt["effective_precision"] == "bf16"
    assert krea_a100_rt["effective_block_swap"] == 0

    # MOSS-Image CLI maps to --family moss_image and passes recommended Clean-end share lownoise_pct
    moss_argv, moss_rt = backend.render_train_command(
        venv_python="/venv/bin/python",
        repo_dir="/repo",
        arch="moss",
        run_name="moss_char",
        dataset_toml_path="/ds/dataset.toml",
        output_dir="/out",
        model_paths={
            "dit": "/m/moss_image_base_bf16.safetensors",
            "vae": "/m/flux2-vae_small.safetensors",
            "text_encoder": "/m/qwen3.5_9b_int8_convrot.safetensors",
        },
        config={"precision_mode": "auto", "block_swap": "auto", "sample_every_n_epochs": 3},
        actual_spec="L4",
        sample_prompts_file="/ds/sample_prompts.txt",
    )
    assert "--family" in moss_argv
    assert moss_argv[moss_argv.index("--family") + 1] == "moss_image"
    assert "--family_option" in moss_argv
    assert f"lownoise_pct={DEFAULT_MOSS_LOWNOISE_SCHEDULE}" in moss_argv
    assert moss_rt["cache_latents"] is True and moss_rt["cache_text"] is True
    assert "--speed_lora" not in moss_argv

    # Prefs JSON maps Krea-2 & MOSS optional preview keys cleanly
    prefs = backend.render_prefs_json(
        web_session_key="secret_key_12345678901234567890",
        model_paths_by_arch={
            "krea2": {
                "dit": "/m/krea2_raw_bf16.safetensors",
                "vae": "/m/qwen_image_vae.safetensors",
                "text_encoder": "/m/qwen3vl_4b_fp8_scaled.safetensors",
                "speed_lora": "/m/krea2_turbo_lora_rank_64_bf16.safetensors",
                "preview_dit": "/m/krea2_turbo_fp8_scaled.safetensors",
            },
            "moss": {
                "dit": "/m/moss_image_base_bf16.safetensors",
                "vae": "/m/flux2-vae_small.safetensors",
                "text_encoder": "/m/qwen3.5_9b_int8_convrot.safetensors",
                "speed_lora": "/m/8-steps-dmd-lora.safetensors",
                "preview_dit": "/m/moss_image_sft_int8_convrot.safetensors",
            },
        },
    )
    assert prefs["krea2_raw_dit"] == "/m/krea2_raw_bf16.safetensors"
    assert prefs["krea2_turbo_lora"] == "/m/krea2_turbo_lora_rank_64_bf16.safetensors"
    assert prefs["krea2_turbo_dit"] == "/m/krea2_turbo_fp8_scaled.safetensors"
    assert prefs["moss_image_dit"] == "/m/moss_image_base_bf16.safetensors"
    assert prefs["moss_image_turbo_lora"] == "/m/8-steps-dmd-lora.safetensors"
    assert prefs["moss_image_sft_dit"] == "/m/moss_image_sft_int8_convrot.safetensors"


def test_phase3_one_click_base_model_preset_binding(tmp_path: Path):
    st = _make_store(tmp_path)
    seed = _seed_owner(st)
    repo = Repository(st)

    # Bind Krea-2 preset as remote_only (zero Drive quota) — includes dit/te/vae + default_enabled_native speed_lora
    res_remote = bind_base_model_preset_to_library(repo, seed["owner_id"], "krea2", mode="remote_only")
    assert res_remote["arch"] == "krea2"
    assert res_remote["mode"] == "remote_only"
    assert res_remote["bound_count"] == 4
    assert res_remote["queued_count"] == 0
    assert all(item["state"] == "remote_only" for item in res_remote["items"])

    # Idempotent second call does not duplicate records
    res_remote_2 = bind_base_model_preset_to_library(repo, seed["owner_id"], "krea2", mode="remote_only")
    assert res_remote_2["bound_count"] == 4
    assert len(repo.list("model_library", seed["owner_id"])) == 4

    # Bind MOSS-Image preset with import_drive -> enqueues Drive background tasks
    res_drive = bind_base_model_preset_to_library(repo, seed["owner_id"], "moss", mode="import_drive")
    assert res_drive["arch"] == "moss"
    assert res_drive["bound_count"] == 3  # dit + text_encoder + vae (optional speed_lora/preview_dit off by default)
    assert res_drive["queued_count"] == 3
    assert all(item["task_id"] for item in res_drive["items"])


def test_phase3_krea2_and_moss_end_to_end_resume_and_repair_shortcut(tmp_path: Path):
    st = _make_store(tmp_path)
    seed = _seed_owner(st)
    t_repo = TrainRepository(st)
    now = [1_750_000_000.0]
    provider = MockColabProvider()
    executor = MockGPUExecutor()
    sched = Scheduler(
        st,
        provider_factory=lambda *_: provider,
        executor_factory=lambda *_: executor,
        config=GpuConfig(enabled=True, real_enabled=False),
        clock=lambda: now[0],
    )
    svc = TrainRunService(st, seed["owner_id"], clock=lambda: now[0])

    repo = Repository(st)
    inst_svc = InstanceService(repo, config=GpuConfig(enabled=True, real_enabled=False), clock=lambda: now[0])

    def _run_and_drain(run_id: str) -> dict:
        for _ in range(40):
            sched.tick()
            now[0] += 5.0
            cur = t_repo.get_train_run(seed["owner_id"], run_id)
            if cur and cur["state"] == "completed" and not inst_svc.training_slot_status(seed["owner_id"])["occupied"]:
                return cur
        final = t_repo.get_train_run(seed["owner_id"], run_id)
        assert final is not None
        return final

    # 1) Submit & complete a Krea-2 light training run on L4
    krea_run = svc.submit_run(
        {
            "dataset_id": seed["dataset_id"],
            "recipe_id": "krea2-character",
            "arch": "krea2",
            "name": "krea2_char_test",
            "trigger_word": "sks_krea",
            "account_id": seed["account_id"],
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 4,
            "save_every_n_epochs": 2,
            "sample_every_n_epochs": 2,
            "sample_prompts": ["sks_krea, editorial portrait, soft lighting"],
            "use_speed_lora_preview": True,
            "post_completion_retention": {"mode": "save", "idle_minutes": 0},
        },
        idempotency_key="p3-krea-run-1",
    )
    assert krea_run["arch"] == "krea2"
    finished_krea = _run_and_drain(krea_run["id"])
    assert finished_krea["state"] == "completed"
    assert finished_krea["latest_verified_state_folder_id"]
    assert finished_krea["latest_verified_state_epoch"] is not None

    # Verify Krea-2 resume rejects T4 (< 24 GiB) and succeeds on L4 with pinned state lock
    with pytest.raises(APIError) as exc_t4_resume:
        svc.resume_run(
            krea_run["id"],
            {
                "max_train_epochs": int(finished_krea["latest_verified_state_epoch"]) + 4,
                "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            },
            idempotency_key="p3-krea-resume-t4",
        )
    assert exc_t4_resume.value.code == "GPU_VRAM_INSUFFICIENT"

    resumed_krea = svc.resume_run(
        krea_run["id"],
        {
            "max_train_epochs": int(finished_krea["latest_verified_state_epoch"]) + 4,
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "account_id": seed["account_id"],
            "post_completion_retention": {"mode": "save", "idle_minutes": 0},
        },
        idempotency_key="p3-krea-resume-l4",
    )
    assert resumed_krea["pinned_state_folder_id"] == finished_krea["latest_verified_state_folder_id"]
    assert resumed_krea["resume_remaining_epochs"] == 4
    assert _run_and_drain(resumed_krea["id"])["state"] == "completed"

    # 2) Submit & complete a MOSS-Image light training run on L4
    moss_run = svc.submit_run(
        {
            "dataset_id": seed["dataset_id"],
            "recipe_id": "moss-character",
            "arch": "moss",
            "name": "moss_char_test",
            "trigger_word": "sks_moss",
            "account_id": seed["account_id"],
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 3,
            "save_every_n_epochs": 3,
            "sample_every_n_epochs": 3,
            "sample_prompts": ["sks_moss, full body studio shot"],
            "post_completion_retention": {"mode": "save", "idle_minutes": 0},
        },
        idempotency_key="p3-moss-run-1",
    )
    assert moss_run["arch"] == "moss"
    assert moss_run["runtime_params"]["cli_family"] == "moss_image"
    assert moss_run["runtime_params"]["family_options"] == {"lownoise_pct": DEFAULT_MOSS_LOWNOISE_SCHEDULE}
    assert _run_and_drain(moss_run["id"])["state"] == "completed"


def test_phase3_http_preset_bind_and_worker_optional_prefetch(tmp_path: Path, monkeypatch):
    st = _make_store(tmp_path)
    seed = _seed_owner(st)
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_native_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_public_url", "https://fizgig.example.test")

    from app.common import current_user, get_store

    app.dependency_overrides[get_store] = lambda: st
    app.dependency_overrides[current_user] = lambda: {"id": seed["owner_id"], "role": "user", "username": "p3"}
    try:
        with TestClient(app) as client:
            r_bind = client.post(
                "/api/gpu/train/presets/krea2/bind-models",
                json={"mode": "remote_only", "include_optional": False},
            )
            assert r_bind.status_code == 200
            data = r_bind.json()["data"]
            assert data["arch"] == "krea2"
            assert data["bound_count"] == 4

            # Register a model_library LoRA and preview Native Fizgig Repair Studio mounting
            lib_lora = Repository(st).create(
                "model_library",
                seed["owner_id"],
                {
                    "filename": "my_krea_style.safetensors",
                    "display_name": "My Krea Style",
                    "model_type": "loras",
                    "architecture": "krea2",
                    "state": "ready",
                    "drive_file_id": "drv_lora_krea",
                    "drive_account_id": seed["account_id"],
                    "size": 120_000_000,
                },
                record_id="ml_lora_krea",
            )
            r_prev = client.post(
                "/api/gpu/train/fizgig/sessions/preview",
                json={
                    "arch_list": ["krea2"],
                    "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                    "mounted_loras": [{"source_kind": "model_library", "id": lib_lora["id"]}],
                    "include_optional_roles": ["krea2:preview_dit"],
                },
            )
            assert r_prev.status_code == 200
            prev = r_prev.json()["data"]
            assert prev["mounted_loras"][0]["arch"] == "krea2"
            assert prev["include_optional_roles"] == ["krea2:preview_dit"]
    finally:
        app.dependency_overrides.clear()

    # Worker prefetch: optional model download error is skipped gracefully, required raises
    logs: list[str] = []
    with patch.object(train_worker, "_download_stream_to_file", side_effect=RuntimeError("network timeout")):
        resolved = train_worker.prefetch_base_models(
            tmp_path / "models",
            [
                {
                    "role": "speed_lora",
                    "filename": "krea2_turbo_lora_rank_64_bf16.safetensors",
                    "download_url": "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/loras/krea2_turbo_lora_rank_64_bf16.safetensors",
                    "optional": True,
                }
            ],
            log_cb=logs.append,
        )
        assert resolved == {}
        assert any("optional krea2_turbo_lora_rank_64_bf16.safetensors skipped" in ln for ln in logs)

    # Worker prefetch: HEAD range-size probe triggers parallel range download for large models
    called_range = {}

    def _fake_range(url: str, dest: Path, total_size: int, headers: dict[str, str], **kwargs):
        called_range["size"] = total_size
        dest.write_bytes(b"mock-weights")
        return total_size

    with (
        patch.object(train_worker, "_probe_remote_range_size", return_value=25 * 1024 * 1024 * 1024),
        patch.object(train_worker, "_download_range_parallel", side_effect=_fake_range),
    ):
        resolved_big = train_worker.prefetch_base_models(
            tmp_path / "models_big",
            [
                {
                    "role": "dit",
                    "filename": "krea2_raw_bf16.safetensors",
                    "download_url": "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/diffusion_models/krea2_raw_bf16.safetensors",
                    "approx_gb": 25.9,
                }
            ],
        )
        assert "dit" in resolved_big
        assert called_range["size"] == 25 * 1024 * 1024 * 1024
        assert copy.deepcopy(Path(resolved_big["dit"]).read_bytes()) == b"mock-weights"


def test_phase3_resumable_upload_broken_pipe_offset_recovery(tmp_path: Path, monkeypatch):
    """Sidecar recovers from transient BrokenPipeError / URLError by probing Drive session offset."""
    monkeypatch.setattr(train_worker, "UPLOAD_CHUNK_BYTES", 8)
    monkeypatch.setattr(train_worker.time, "sleep", lambda *_: None)

    payload = b"0123456789ABCDEF01234567"  # 24 bytes = 3 chunks of 8 bytes
    sample = tmp_path / "krea2_ckpt.safetensors"
    sample.write_bytes(payload)

    received = bytearray()
    calls: list[tuple[str, int]] = []
    dropped_once = {"flag": False}

    def fake_http_put(url: str, data: bytes, headers: dict[str, str]):
        cr = headers.get("Content-Range", "")
        calls.append((cr, len(data)))
        if cr == f"bytes */{len(payload)}":
            if len(received) == 0:
                return 308, {}, b""
            return 308, {"Range": f"bytes=0-{len(received) - 1}"}, b""
        # Parse "bytes start-end/total"
        rng = cr.split(" ", 1)[1].split("/", 1)[0]
        start_s, _ = rng.split("-", 1)
        start = int(start_s)
        assert start == len(received), f"expected resume at {len(received)}, got {start}"
        if start == 8 and not dropped_once["flag"]:
            # Simulate server receiving bytes 8..15 then socket breaking before client reads 308
            received.extend(data)
            dropped_once["flag"] = True
            raise BrokenPipeError(32, "Broken pipe")
        received.extend(data)
        if len(received) >= len(payload):
            return 200, {}, b'{"id":"drv_uploaded_ok"}'
        return 308, {"Range": f"bytes=0-{len(received) - 1}"}, b""

    sidecar = train_worker.OutputSyncSidecar(
        tmp_path,
        tmp_path / "work",
        http_put_fn=fake_http_put,
    )
    upload_url = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=test123"
    result = sidecar._upload_file_to_session(sample, upload_url, "application/octet-stream", len(payload))
    assert result["id"] == "drv_uploaded_ok"
    assert bytes(received) == payload
    assert any(cr == f"bytes */{len(payload)}" for cr, _ in calls)


def test_phase3_resume_run_hot_reuses_retained_idle_instance(tmp_path: Path):
    """Resume immediately binds a matching retained_idle L4 instance instead of failing with TRAINING_SLOT_OCCUPIED."""
    st = _make_store(tmp_path)
    seed = _seed_owner(st)
    t_repo = TrainRepository(st)
    now = [1_760_000_000.0]
    provider = MockColabProvider()
    executor = MockGPUExecutor()
    sched = Scheduler(
        st,
        provider_factory=lambda *_: provider,
        executor_factory=lambda *_: executor,
        config=GpuConfig(enabled=True, real_enabled=False),
        clock=lambda: now[0],
    )
    svc = TrainRunService(st, seed["owner_id"], clock=lambda: now[0])
    repo = Repository(st)

    # 1) Complete a Krea-2 run with retain=20m so the L4 VM enters retained_idle
    run1 = svc.submit_run(
        {
            "dataset_id": seed["dataset_id"],
            "recipe_id": "krea2-character",
            "arch": "krea2",
            "name": "krea2_retain_hot",
            "trigger_word": "sks_krea",
            "account_id": seed["account_id"],
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 2,
            "save_every_n_epochs": 1,
            "sample_every_n_epochs": 0,
            "post_completion_retention": {"mode": "retain", "idle_minutes": 20},
        },
        idempotency_key="p3-hot-resume-1",
    )
    for _ in range(40):
        sched.tick()
        now[0] += 5.0
        cur = t_repo.get_train_run(seed["owner_id"], run1["id"])
        inst = repo.get("instances", cur["instance_id"], seed["owner_id"]) if (cur and cur.get("instance_id")) else None
        if cur and cur["state"] == "completed" and inst and inst["state"] == "retained_idle":
            break
    finished1 = t_repo.get_train_run(seed["owner_id"], run1["id"])
    assert finished1 is not None and finished1["state"] == "completed"
    retained_inst = repo.get("instances", finished1["instance_id"], seed["owner_id"])
    assert retained_inst is not None and retained_inst["state"] == "retained_idle"

    # Mismatched GPU spec while L4 is retained_idle still raises TRAINING_SLOT_OCCUPIED
    with pytest.raises(APIError) as exc_mismatch:
        svc.resume_run(
            run1["id"],
            {
                "max_train_epochs": int(finished1["latest_verified_state_epoch"]) + 2,
                "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"},
                "account_id": seed["account_id"],
            },
            idempotency_key="p3-hot-resume-mismatch",
        )
    assert exc_mismatch.value.code == "TRAINING_SLOT_OCCUPIED"

    # 2) Resume on the same L4 + account -> hot-reuses the exact retained_idle instance
    resumed = svc.resume_run(
        run1["id"],
        {
            "max_train_epochs": int(finished1["latest_verified_state_epoch"]) + 2,
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "account_id": seed["account_id"],
            "post_completion_retention": {"mode": "save", "idle_minutes": 0},
        },
        idempotency_key="p3-hot-resume-2",
    )
    assert resumed["instance_id"] == retained_inst["id"]
    job = repo.get("jobs", resumed["job_id"], seed["owner_id"])
    assert job is not None
    assert (job.get("execution_policy") or {}).get("reuse_action") == "reuse"
    assert (job.get("execution_policy") or {}).get("instance_id") == retained_inst["id"]

    # Run resumed job to completion & auto-release
    for _ in range(40):
        sched.tick()
        now[0] += 5.0
        cur2 = t_repo.get_train_run(seed["owner_id"], resumed["id"])
        if cur2 and cur2["state"] == "completed":
            break
    finished2 = t_repo.get_train_run(seed["owner_id"], resumed["id"])
    assert finished2 is not None and finished2["state"] == "completed"
    assert finished2["instance_id"] == retained_inst["id"]


def test_phase3_start_training_failure_syncs_train_run_to_failed(tmp_path: Path):
    """If remote start_training raises (e.g. kernel ReadTimeout), train_run must transition to failed instead of hanging in queued."""
    st = _make_store(tmp_path)
    seed = _seed_owner(st)
    t_repo = TrainRepository(st)
    now = [1_760_000_000.0]
    provider = MockColabProvider()

    class _FailingStartExecutor(MockGPUExecutor):
        def start_training(self, *args, **kwargs):
            raise RuntimeError("Colab kernel HTTP error (ReadTimeout)")

    sched = Scheduler(
        st,
        provider_factory=lambda *_: provider,
        executor_factory=lambda *_: _FailingStartExecutor(),
        config=GpuConfig(enabled=True, real_enabled=False),
        clock=lambda: now[0],
    )
    svc = TrainRunService(st, seed["owner_id"], clock=lambda: now[0])
    run = svc.submit_run(
        {
            "dataset_id": seed["dataset_id"],
            "recipe_id": "moss-character",
            "arch": "moss",
            "name": "moss_start_fail",
            "trigger_word": "sks_moss",
            "account_id": seed["account_id"],
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 1,
            "save_every_n_epochs": 1,
            "sample_every_n_epochs": 0,
            "post_completion_retention": {"mode": "save", "idle_minutes": 0},
        },
        idempotency_key="p3-start-fail-sync",
    )
    for _ in range(15):
        sched.tick()
        now[0] += 5.0
        cur = t_repo.get_train_run(seed["owner_id"], run["id"])
        if cur and cur["state"] == "failed":
            break
    final = t_repo.get_train_run(seed["owner_id"], run["id"])
    assert final is not None and final["state"] == "failed"
    assert final.get("error_code") == "train_start_failed"
    assert "炼丹任务启动失败" in str(final.get("error_message") or "")


def test_phase3_handoff_cleanup_from_fizgig_native_to_headless_resume(tmp_path: Path, monkeypatch):
    """When headless --resume hot-reuses an active fizgig_native VM, the superseded WebUI job must settle cleanly without InstanceConflict or deleting the shared lease."""
    from app.gpu.fizgig_session_service import FizgigSessionService
    from cryptography.fernet import Fernet

    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_native_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_public_url", "https://fizgig.example.test")

    st = _make_store(tmp_path)
    seed = _seed_owner(st)
    repo = Repository(st)
    t_repo = TrainRepository(st)
    now = [1_760_100_000.0]
    provider = MockColabProvider()
    executor = MockGPUExecutor()
    sched = Scheduler(
        st,
        provider_factory=lambda *_: provider,
        executor_factory=lambda *_: executor,
        config=GpuConfig(enabled=True, real_enabled=False),
        clock=lambda: now[0],
    )
    train_svc = TrainRunService(st, seed["owner_id"], clock=lambda: now[0])
    fg_svc = FizgigSessionService(st, seed["owner_id"], clock=lambda: now[0])

    # 1) Complete initial MOSS run with retain=20m
    run1 = train_svc.submit_run(
        {
            "dataset_id": seed["dataset_id"],
            "recipe_id": "moss-character",
            "arch": "moss",
            "name": "moss_handoff_base",
            "trigger_word": "sks_moss",
            "account_id": seed["account_id"],
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "max_train_epochs": 1,
            "save_every_n_epochs": 1,
            "sample_every_n_epochs": 0,
            "post_completion_retention": {"mode": "retain", "idle_minutes": 20},
        },
        idempotency_key="p3-ho-1",
    )
    for _ in range(40):
        sched.tick()
        now[0] += 5.0
        cur = t_repo.get_train_run(seed["owner_id"], run1["id"])
        inst = repo.get("instances", cur["instance_id"], seed["owner_id"]) if (cur and cur.get("instance_id")) else None
        if cur and cur["state"] == "completed" and inst and inst["state"] == "retained_idle":
            break
    finished1 = t_repo.get_train_run(seed["owner_id"], run1["id"])
    assert finished1 is not None and finished1["state"] == "completed"
    inst_id = finished1["instance_id"]

    # 2) Hot-switch same L4 VM to Native Fizgig WebUI
    fg = fg_svc.start_session(
        {
            "arch_list": ["moss"],
            "account_id": seed["account_id"],
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "retain_idle_minutes": 15,
            "allow_hot_reuse": True,
        },
        idempotency_key="p3-ho-fg",
    )
    assert fg["reused_from_instance_id"] == inst_id
    for _ in range(30):
        sched.tick()
        now[0] += 5.0
        if fg_svc.get_session(fg["id"])["state"] == "ready":
            break
    assert fg_svc.get_session(fg["id"])["state"] == "ready"
    fg_job_id = fg["job_id"]

    # 3) Hot-reuse same L4 VM directly from idle fizgig_native -> headless --resume
    resumed = train_svc.resume_run(
        run1["id"],
        {
            "max_train_epochs": 2,
            "account_id": seed["account_id"],
            "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            "post_completion_retention": {"mode": "save", "idle_minutes": 0},
        },
        idempotency_key="p3-ho-resume",
    )
    assert resumed["instance_id"] == inst_id

    # Advance until resumed takes ownership of the hot-reused instance
    for _ in range(10):
        sched.tick()
        now[0] += 5.0
        inst_now = repo.get("instances", inst_id, seed["owner_id"])
        if inst_now and inst_now.get("current_job_id") == resumed["job_id"]:
            break
    inst_now = repo.get("instances", inst_id, seed["owner_id"])
    assert inst_now is not None and inst_now.get("current_job_id") == resumed["job_id"]

    # Force superseded fizgig_native job into cleanup_pending (as happens when remote worker exits on takeover)
    repo.update(
        "jobs",
        fg_job_id,
        {"state": "cleanup_pending", "cleanup_final_state": "failed", "requested_outcome": "failed"},
        seed["owner_id"],
    )

    for _ in range(60):
        sched.tick()
        now[0] += 5.0
        cur_r = t_repo.get_train_run(seed["owner_id"], resumed["id"])
        if cur_r and cur_r["state"] == "completed":
            break

    fg_job_final = repo.get("jobs", fg_job_id, seed["owner_id"])
    assert fg_job_final is not None and fg_job_final["state"] in {"failed", "completed", "cancelled"}
    resumed_final = t_repo.get_train_run(seed["owner_id"], resumed["id"])
    assert resumed_final is not None and resumed_final["state"] == "completed"
    assert resumed_final["instance_id"] == inst_id



