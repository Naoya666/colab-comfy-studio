"""Tests for dynamic Native Fizgig setup wizard, G4/HIGHMEM GPU specs, and free-form model mounting."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from app.config import settings
from app.db import Store
from app.gpu import fizgig_config, native_config, native_relay
from app.gpu.fizgig_session_service import FizgigSessionService
from app.gpu.model_library import ModelLibrary
from app.gpu.repository import Repository
from app.gpu.train_recipes import (
    detect_base_model_warnings,
    list_recipes_payload,
    resolve_base_models_for_owner,
    resolve_custom_models_for_owner,
)
from app.gpu.train_repository import TrainRepository
from app.main import app
from cryptography.fernet import Fernet
from starlette.testclient import TestClient


@pytest.fixture
def fizgig_env(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "fizgig_setup.db"
    store = Store(f"sqlite:///{db_path}")
    repo = Repository(store)

    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(settings, "studio_api_token", "test-fizgig-admin-token")
    monkeypatch.setattr(settings, "site_url", "https://studio.example.test")
    monkeypatch.setattr(settings, "native_comfy_url", "https://comfy.example.test")
    monkeypatch.setenv("BIND_PORT", "8788")
    monkeypatch.setattr(settings, "studio_internal_relay_port", 8789)
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_native_enabled", True)
    monkeypatch.setattr(settings, "lora_fizgig_public_url", "")
    monkeypatch.setattr(settings, "lora_fizgig_listen_port", 0)
    monkeypatch.setattr(settings, "lora_fizgig_allow_lan", False)
    monkeypatch.setattr(native_relay, "check_local_relay", lambda: True)
    fizgig_config.invalidate_cache()
    native_config.invalidate_cache()

    old_store = getattr(app.state, "store", None)
    old_repo = getattr(app.state, "repo", None)
    old_listeners = getattr(app.state, "port_listeners", None)
    fake_listeners = MagicMock()
    fake_listeners.status.return_value = {"active": False, "host": None, "port": None, "error": None}
    fake_listeners.apply = AsyncMock(
        side_effect=lambda name, port, allow_lan=False, strict=False: {
            "active": bool(port),
            "host": ("0.0.0.0" if allow_lan else "127.0.0.1") if port else None,
            "port": port,
            "error": None,
        }
    )
    fake_listeners.shutdown = AsyncMock(return_value=None)

    app.state.store = store
    app.state.repo = repo
    app.state.port_listeners = fake_listeners
    try:
        yield app, store, repo, fake_listeners
    finally:
        fizgig_config.invalidate_cache()
        native_config.invalidate_cache()
        app.state.store = old_store
        app.state.repo = old_repo
        app.state.port_listeners = old_listeners


def _auth():
    return {"Authorization": "Bearer test-fizgig-admin-token"}


def _seed_owner_with_models(store: Store, owner_id: str = "owner") -> dict[str, str]:
    repo = Repository(store)
    acct = repo.create(
        "accounts",
        owner_id,
        {
            "alias": "fizgig-main",
            "email_masked": "fg***@example.com",
            "provider": "colab",
            "enabled": True,
            "archived": False,
            "native_ssh_supported": True,
            "credentials": {"token": "mock"},
        },
        record_id="acct_fg",
    )
    ModelLibrary(repo, owner_id).save_storage(acct["id"])
    dit_model = repo.create(
        "model_library",
        owner_id,
        {
            "filename": "custom_anima_dit_fp16.safetensors",
            "display_name": "Custom Anima DiT",
            "model_type": "diffusion_models",
            "architecture": "anima",
            "state": "ready",
            "drive_file_id": "drv_custom_dit_01",
            "size": 4 * (1024**3),
        },
        record_id="mdl_custom_dit",
    )
    lora_model = repo.create(
        "model_library",
        owner_id,
        {
            "filename": "my_extra_lora.safetensors",
            "display_name": "Extra LoRA",
            "model_type": "loras",
            "architecture": "other",
            "state": "remote_only",
            "download_url": "https://example.test/my_extra_lora.safetensors",
            "expected_size": 256 * (1024**2),
        },
        record_id="mdl_extra_lora",
    )
    vae_model = repo.create(
        "model_library",
        owner_id,
        {
            "filename": "custom_vae.safetensors",
            "display_name": "Custom VAE",
            "model_type": "vae",
            "architecture": "other",
            "state": "ready",
            "drive_file_id": "drv_custom_vae_01",
            "size": 512 * (1024**2),
        },
        record_id="mdl_custom_vae",
    )
    return {
        "owner_id": owner_id,
        "account_id": acct["id"],
        "dit_id": dit_model["id"],
        "lora_id": lora_model["id"],
        "vae_id": vae_model["id"],
    }


def test_fizgig_setup_env_fallback_db_override_and_clear(fizgig_env, monkeypatch):
    fastapi_app, store, repo, fake_listeners = fizgig_env
    monkeypatch.setattr(settings, "lora_fizgig_public_url", "https://env-fizgig.example.test")

    with TestClient(fastapi_app) as client:
        fastapi_app.state.store = store
        fastapi_app.state.repo = repo
        fastapi_app.state.port_listeners = fake_listeners
        # 1. Reads .env fallback when no DB override
        res = client.get("/api/gpu/train/fizgig/setup", headers=_auth())
        assert res.status_code == 200
        body = res.json()["data"]
        assert body["configured"] is True
        assert body["entry_mode"] == "domain"
        assert body["has_db_override"] is False
        assert body["effective_public_url"] == "https://env-fizgig.example.test"
        assert body["sources"]["public_url"] == "environment"

        # 2. Save port mode -> overrides .env immediately & calls PortListenerManager.apply
        put_port = client.put(
            "/api/gpu/train/fizgig/setup",
            headers=_auth(),
            json={"entry_mode": "port", "listen_port": 8792, "allow_lan": True},
        )
        assert put_port.status_code == 200
        pbody = put_port.json()["data"]
        assert pbody["entry_mode"] == "port"
        assert pbody["has_db_override"] is True
        assert pbody["values"]["listen_port"] == 8792
        assert pbody["values"]["allow_lan"] is True
        assert pbody["effective_public_url"] == "http://studio.example.test:8792"
        fake_listeners.apply.assert_called_with("fizgig", 8792, allow_lan=True, strict=True)

        # 3. Switch to domain mode -> stops dedicated port listener
        put_dom = client.put(
            "/api/gpu/train/fizgig/setup",
            headers=_auth(),
            json={"entry_mode": "domain", "public_url": "https://fizgig-custom.example.test/"},
        )
        assert put_dom.status_code == 200
        dbody = put_dom.json()["data"]
        assert dbody["entry_mode"] == "domain"
        assert dbody["effective_public_url"] == "https://fizgig-custom.example.test"
        fake_listeners.apply.assert_called_with("fizgig", None, allow_lan=False, strict=True)

        # 4. Clear DB override -> reverts to .env fallback
        cleared = client.delete("/api/gpu/train/fizgig/setup", headers=_auth())
        assert cleared.status_code == 200
        cbody = cleared.json()["data"]
        assert cbody["has_db_override"] is False
        assert cbody["effective_public_url"] == "https://env-fizgig.example.test"


def test_fizgig_setup_validation_conflicts(fizgig_env):
    fastapi_app, store, repo, fake_listeners = fizgig_env
    with TestClient(fastapi_app) as client:
        fastapi_app.state.store = store
        fastapi_app.state.repo = repo
        fastapi_app.state.port_listeners = fake_listeners
        # Conflicts with SITE_URL
        r1 = client.put(
            "/api/gpu/train/fizgig/setup",
            headers=_auth(),
            json={"entry_mode": "domain", "public_url": "https://studio.example.test"},
        )
        assert r1.status_code == 422

        # Conflicts with NATIVE_COMFY_URL
        r2 = client.put(
            "/api/gpu/train/fizgig/setup",
            headers=_auth(),
            json={"entry_mode": "domain", "public_url": "https://comfy.example.test"},
        )
        assert r2.status_code == 422

        # Rejects URL with path
        r3 = client.put(
            "/api/gpu/train/fizgig/setup",
            headers=_auth(),
            json={"entry_mode": "domain", "public_url": "https://fizgig.example.test/subpath"},
        )
        assert r3.status_code == 422

        # Rejects bind_port and relay_port conflicts
        r4 = client.put(
            "/api/gpu/train/fizgig/setup",
            headers=_auth(),
            json={"entry_mode": "port", "listen_port": 8788},
        )
        assert r4.status_code == 422

        r5 = client.put(
            "/api/gpu/train/fizgig/setup",
            headers=_auth(),
            json={"entry_mode": "port", "listen_port": 8789},
        )
        assert r5.status_code == 422

        # Rejects out-of-range port
        r6 = client.put(
            "/api/gpu/train/fizgig/setup",
            headers=_auth(),
            json={"entry_mode": "port", "listen_port": 80},
        )
        assert r6.status_code == 422


def test_fizgig_setup_diagnose_port_and_locked_session(fizgig_env):
    fastapi_app, store, repo, fake_listeners = fizgig_env
    _seed_owner_with_models(store, "owner")

    with TestClient(fastapi_app) as client:
        fastapi_app.state.store = store
        fastapi_app.state.repo = repo
        fastapi_app.state.port_listeners = fake_listeners
        put_res = client.put(
            "/api/gpu/train/fizgig/setup",
            headers=_auth(),
            json={"entry_mode": "port", "listen_port": 8795, "allow_lan": False},
        )
        assert put_res.status_code == 200
        fake_listeners.status.return_value = {"active": True, "host": "127.0.0.1", "port": 8795, "error": None}

        diag_res = client.post("/api/gpu/train/fizgig/setup/diagnose", headers=_auth(), json={})
        assert diag_res.status_code == 200
        checks = {c["id"]: c for c in diag_res.json()["data"]["checks"]}
        assert checks["feature_flags"]["status"] == "pass"
        assert checks["gateway_entry"]["status"] == "pass"
        assert "8795" in checks["gateway_entry"]["detail"]

        # Create active session -> saving setup is blocked with 409
        t_repo = TrainRepository(store)
        t_repo.create_fizgig_session(
            "owner",
            {"run_id": "run_lock_1", "name": "active_sess", "arch_list": ["anima"]},
            state="ready",
        )
        locked = client.put(
            "/api/gpu/train/fizgig/setup",
            headers=_auth(),
            json={"entry_mode": "port", "listen_port": 8796},
        )
        assert locked.status_code == 409


def test_recipes_include_g4_and_base_model_override_metadata(fizgig_env):
    _, store, repo, _ = fizgig_env
    seed = _seed_owner_with_models(store, "owner")

    payload = list_recipes_payload(repo, "owner", gpu_spec="G4")
    assert payload["gpu_spec"]["accelerator"] == "G4"
    assert "G4" in payload["capabilities"]["anima"]
    assert payload["capabilities"]["krea2"]["G4"]["gpu_supported"] is True

    # Override DiT slot with Drive-only custom model -> no preset download_url leak, marks is_override
    resolved = resolve_base_models_for_owner(
        repo,
        "owner",
        "anima",
        overrides={"dit": seed["dit_id"]},
        download_priority="external_first",
    )
    dit = resolved["dit"]
    assert dit["is_override"] is True
    assert dit["filename"] == "custom_anima_dit_fp16.safetensors"
    assert dit["drive_file_id"] == "drv_custom_dit_01"
    assert dit["resolved_source"] == "drive_library"
    assert not dit.get("download_url")
    assert dit["default_filename"]

    # Overriding DiT with a LoRA triggers a non-fatal warning
    mismatch = resolve_base_models_for_owner(
        repo,
        "owner",
        "anima",
        overrides={"dit": seed["lora_id"]},
    )
    warnings = detect_base_model_warnings("anima", mismatch)
    assert any("dit" in w for w in warnings)

    # Custom extra models resolution
    extras = resolve_custom_models_for_owner(
        repo,
        "owner",
        [seed["vae_id"], seed["lora_id"], seed["vae_id"]],
        download_priority="drive_first",
    )
    assert len(extras) == 2
    assert extras[0]["model_id"] == seed["vae_id"]
    assert extras[0]["resolved_source"] == "drive_library"
    assert extras[1]["model_id"] == seed["lora_id"]
    assert extras[1]["resolved_source"] == "external_url"


def test_fizgig_preview_and_start_free_mount_and_highmem_spec(fizgig_env, monkeypatch):
    _, store, repo, _ = fizgig_env
    seed = _seed_owner_with_models(store, "owner")
    monkeypatch.setattr(settings, "lora_fizgig_public_url", "https://fizgig.example.test")

    svc = FizgigSessionService(store, "owner")

    # 1. Free-form mount with arch_list=[] + extra_model_ids + T4 SHAPE_HIGHMEM
    preview = svc.preview({
        "arch_list": [],
        "extra_model_ids": [seed["dit_id"], seed["vae_id"]],
        "download_priority": "drive_first",
        "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"},
    })
    assert preview["arch_list"] == []
    assert preview["mounted_base_models"] == {}
    assert len(preview["extra_models"]) == 2
    assert preview["download_priority"] == "drive_first"
    assert preview["requested_spec"] == {
        "variant": "VARIANT_GPU",
        "accelerator": "T4",
        "shape": "SHAPE_HIGHMEM",
    }

    # 2. Start session with arch_list=[] sets run arch="custom" and stores extra_models
    session = svc.start_session({
        "arch_list": [],
        "extra_model_ids": [seed["dit_id"]],
        "download_priority": "drive_first",
        "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
    }, idempotency_key="fg-custom-1")
    assert session["arch_list"] == []
    assert len(session["extra_models"]) == 1
    assert session["requested_spec"]["key"]["accelerator"] == "G4"
    run = TrainRepository(store).get_train_run("owner", session["run_id"])
    assert run is not None
    assert run["arch"] == "custom"

    # 3. Preview with mismatched override produces non-fatal base_model_warnings
    preview_warn = svc.preview({
        "arch_list": ["anima"],
        "base_model_overrides": {"anima": {"dit": seed["lora_id"]}},
        "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"},
    })
    assert preview_warn["requested_spec"]["shape"] == "SHAPE_HIGHMEM"
    assert len(preview_warn["base_model_warnings"]) >= 1
    assert preview_warn["mounted_base_models"]["anima"]["dit"]["is_override"] is True


def test_extra_models_are_protected_in_drive_reference_scan(fizgig_env, monkeypatch):
    _, store, _, _ = fizgig_env
    seed = _seed_owner_with_models(store, "owner")
    monkeypatch.setattr(settings, "lora_fizgig_public_url", "https://fizgig.example.test")

    svc = FizgigSessionService(store, "owner")
    svc.start_session({
        "arch_list": [],
        "extra_model_ids": [seed["dit_id"], seed["vae_id"]],
        "download_priority": "drive_first",
        "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
    }, idempotency_key="fg-extra-ref-1")

    refs = TrainRepository(store).list_referenced_base_model_refs("owner")
    ref_ids = {mid for mid, _ in refs}
    assert seed["dit_id"] in ref_ids
    assert seed["vae_id"] in ref_ids


def test_fizgig_port_ipv6_oidc_admin_fallback_and_reverse_port_conflict(fizgig_env, monkeypatch):
    from app.api_access import validate_listen_port
    from app.common import APIError

    _, store, repo, _ = fizgig_env
    monkeypatch.setattr(settings, "site_url", "https://[::1]:8788")

    # Non-"owner" admin (e.g. OIDC) saves port config; server-wide gateway/listener lookups still see it.
    validated = fizgig_config.validate_setup_input(repo, "oidc:admin-1", {"entry_mode": "port", "listen_port": 8794, "allow_lan": False})
    fizgig_config.persist_setup(repo, "oidc:admin-1", validated)
    resolved_default = fizgig_config.resolve(store, "owner", use_cache=False)
    assert resolved_default.entry_mode == "port"
    assert resolved_default.listen_port == 8794
    assert resolved_default.effective_public_url == "http://[::1]:8794"

    # Bidirectional check: Native ComfyUI port validator rejects Fizgig's active listen_port.
    with pytest.raises(APIError) as exc_info:
        validate_listen_port(8794, kind="native", store=store, owner="owner")
    assert exc_info.value.code == "PORT_CONFLICT"
    assert exc_info.value.status == 409


def test_g4_vram_and_capability_matrix_consistency(fizgig_env):
    from app.gpu.train_fizgig_backend import FizgigBackend
    from app.gpu.train_repository import GPU_VRAM_GB

    assert GPU_VRAM_GB["G4"] == 96
    backend = FizgigBackend()
    g4_krea = backend.capabilities_for("krea2", "G4")
    assert g4_krea["supported"] is True
    assert g4_krea["gpu_vram_gb"] == 96
    assert g4_krea["resolved_auto_precision"] == "bf16"
    assert g4_krea["resolved_auto_block_swap"] == 0
    assert "bf16" in g4_krea["allowed_precisions"]

    l4_krea = backend.capabilities_for("krea2", "L4")
    assert l4_krea["supported"] is True
    assert l4_krea["gpu_vram_gb"] == 24
    assert l4_krea["resolved_auto_precision"] == "int8"
    assert l4_krea["resolved_auto_block_swap"] == 8
    assert "bf16" not in l4_krea["allowed_precisions"]
