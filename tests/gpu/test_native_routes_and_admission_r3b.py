"""R3b baseline contract tests for native workspace/workflows/create HTTP routes
and native ComfyUI admission decisions (concurrency, idempotency, standby retry, SSH).
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import pytest
from app import (
    native_create_routes,
    native_route_helpers,
    native_routes,
    native_workflow_routes,
    native_workspace_routes,
)
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu import native, native_admission, native_config
from app.gpu.compute import GpuConfig
from app.gpu.native_connection import CLOUDFLARE, SSH
from app.gpu.repository import Repository
from app.main import app as studio_app
from app.studio_sessions import issue_studio_session
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.routing import Mount
from starlette.testclient import TestClient

from tests.studio_auth import issue_test_studio_session


def _collect_route_methods(routes, prefix: str = "") -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for route in routes:
        if hasattr(route, "effective_route_contexts"):
            for ctx in route.effective_route_contexts():
                full_path = f"{prefix.rstrip('/')}/{ctx.path.lstrip('/')}" if prefix else ctx.path
                for method in ctx.methods or ():
                    if method not in {"HEAD", "OPTIONS"}:
                        counts[(method.upper(), full_path)] += 1
            continue
        route_path = getattr(route, "path", "") or ""
        full_path = f"{prefix.rstrip('/')}/{route_path.lstrip('/')}" if prefix else route_path
        if isinstance(route, Mount) or hasattr(route, "routes"):
            nested = getattr(route, "routes", None)
            if nested is not None:
                counts.update(_collect_route_methods(nested, full_path))
                continue
        methods = getattr(route, "methods", None) or ()
        for method in methods:
            if method in {"HEAD", "OPTIONS"}:
                continue
            counts[(method.upper(), full_path)] += 1
    return counts


EXPECTED_R3B_OPERATIONS: dict[tuple[str, str], str] = {
    # Parent (20)
    ("DELETE", "/api/gpu/native/api-keys/{key_id}"): "revoke_api_key_api_gpu_native_api_keys__key_id__delete",
    ("GET", "/api/gpu/native/api-settings"): "api_settings_api_gpu_native_api_settings_get",
    ("GET", "/api/gpu/native/external-runtimes"): "list_external_runtimes_api_gpu_native_external_runtimes_get",
    ("GET", "/api/gpu/native/model-preparation/{ident}"): "model_preparation_api_gpu_native_model_preparation__ident__get",
    ("GET", "/api/gpu/native/plugins"): "plugins_api_gpu_native_plugins_get",
    ("GET", "/api/gpu/native/status"): "status_api_gpu_native_status_get",
    ("GET", "/api/gpu/native/storage"): "local_storage_overview_api_gpu_native_storage_get",
    ("GET", "/api/gpu/native/telemetry"): "telemetry_api_gpu_native_telemetry_get",
    ("PATCH", "/api/gpu/native/api-keys/{key_id}"): "update_api_key_api_gpu_native_api_keys__key_id__patch",
    ("POST", "/api/gpu/native/adopt"): "adopt_external_runtime_api_gpu_native_adopt_post",
    ("POST", "/api/gpu/native/api-check"): "check_native_api_workflow_api_gpu_native_api_check_post",
    ("POST", "/api/gpu/native/api-keys"): "create_api_key_api_gpu_native_api_keys_post",
    ("POST", "/api/gpu/native/api-settings/reset-code"): "rotate_native_path_code_api_gpu_native_api_settings_reset_code_post",
    ("POST", "/api/gpu/native/free-memory"): "free_memory_api_gpu_native_free_memory_post",
    ("POST", "/api/gpu/native/model-preparation"): "prepare_models_api_gpu_native_model_preparation_post",
    ("POST", "/api/gpu/native/restart"): "restart_api_gpu_native_restart_post",
    ("POST", "/api/gpu/native/start"): "start_api_gpu_native_start_post",
    ("POST", "/api/gpu/native/storage/cleanup"): "cleanup_local_storage_api_gpu_native_storage_cleanup_post",
    ("POST", "/api/gpu/native/ticket"): "ticket_api_gpu_native_ticket_post",
    ("PUT", "/api/gpu/native/api-settings"): "update_api_settings_api_gpu_native_api_settings_put",
    # Setup (4)
    ("DELETE", "/api/gpu/native/setup"): "clear_setup_api_gpu_native_setup_delete",
    ("GET", "/api/gpu/native/setup"): "get_setup_api_gpu_native_setup_get",
    ("POST", "/api/gpu/native/setup/diagnose"): "diagnose_setup_api_gpu_native_setup_diagnose_post",
    ("PUT", "/api/gpu/native/setup"): "save_setup_api_gpu_native_setup_put",
    # Workspace group (6)
    ("GET", "/api/gpu/native/workspace/overview"): "workspace_overview_api_gpu_native_workspace_overview_get",
    ("POST", "/api/gpu/native/workspace/workflows/action"): "workspace_workflows_action_api_gpu_native_workspace_workflows_action_post",
    ("POST", "/api/gpu/native/workspace/plugins/action"): "workspace_plugins_action_api_gpu_native_workspace_plugins_action_post",
    ("POST", "/api/gpu/native/workspace/plugins/rollback"): "workspace_plugins_rollback_api_gpu_native_workspace_plugins_rollback_post",
    ("DELETE", "/api/gpu/native/workspace/env-cache"): "workspace_delete_env_cache_api_gpu_native_workspace_env_cache_delete",
    ("POST", "/api/gpu/native/workspace/orphan-objects/cleanup"): "workspace_cleanup_orphans_api_gpu_native_workspace_orphan_objects_cleanup_post",
    # Workflows & presets group (13)
    ("GET", "/api/gpu/native/workflows"): "list_workflows_api_gpu_native_workflows_get",
    ("POST", "/api/gpu/native/workflows"): "save_workflow_api_gpu_native_workflows_post",
    ("DELETE", "/api/gpu/native/workflows"): "delete_workflow_api_gpu_native_workflows_delete",
    ("GET", "/api/gpu/native/workflow-prefs"): "get_workflow_prefs_api_gpu_native_workflow_prefs_get",
    ("PATCH", "/api/gpu/native/workflow-prefs"): "patch_workflow_prefs_api_gpu_native_workflow_prefs_patch",
    ("GET", "/api/gpu/native/workflows/content"): "get_native_workflow_content_api_gpu_native_workflows_content_get",
    ("POST", "/api/gpu/native/workflows/fetch-url"): "fetch_native_workflow_url_api_gpu_native_workflows_fetch_url_post",
    ("POST", "/api/gpu/native/workflows/import"): "import_native_workflow_api_gpu_native_workflows_import_post",
    ("GET", "/api/gpu/native/presets"): "list_native_presets_api_gpu_native_presets_get",
    ("POST", "/api/gpu/native/presets/{preset_id}/import"): "import_native_preset_api_gpu_native_presets__preset_id__import_post",
    ("POST", "/api/gpu/native/workflows/bind-api"): "bind_native_workflow_api_api_gpu_native_workflows_bind_api_post",
    ("DELETE", "/api/gpu/native/workflows/bind-api"): "unbind_native_workflow_api_api_gpu_native_workflows_bind_api_delete",
    ("GET", "/api/gpu/native/workflows/export-tavern"): "export_native_workflow_tavern_api_gpu_native_workflows_export_tavern_get",
    # Create group (13)
    ("GET", "/api/gpu/native/create/schema"): "get_native_create_schema_api_gpu_native_create_schema_get",
    ("POST", "/api/gpu/native/create/upload-image"): "upload_native_create_image_api_gpu_native_create_upload_image_post",
    ("POST", "/api/gpu/native/create/upload-video"): "upload_native_create_video_api_gpu_native_create_upload_video_post",
    ("POST", "/api/gpu/native/create/prepare"): "prepare_native_create_models_api_gpu_native_create_prepare_post",
    ("POST", "/api/gpu/native/create/submit"): "submit_native_create_api_gpu_native_create_submit_post",
    ("POST", "/api/gpu/native/create/submit-batch"): "submit_native_create_batch_api_gpu_native_create_submit_batch_post",
    ("GET", "/api/gpu/native/create/status"): "get_native_create_status_api_gpu_native_create_status_get",
    ("GET", "/api/gpu/native/create/view"): "view_native_create_output_api_gpu_native_create_view_get",
    ("POST", "/api/gpu/native/create/interrupt"): "interrupt_native_create_api_gpu_native_create_interrupt_post",
    ("PUT", "/api/gpu/native/create/fixed-prompts"): "save_native_create_fixed_prompts_api_gpu_native_create_fixed_prompts_put",
    ("POST", "/api/gpu/native/create/presets"): "create_native_create_preset_api_gpu_native_create_presets_post",
    ("PATCH", "/api/gpu/native/create/presets/{preset_id}"): "update_native_create_preset_api_gpu_native_create_presets__preset_id__patch",
    ("DELETE", "/api/gpu/native/create/presets/{preset_id}"): "delete_native_create_preset_api_gpu_native_create_presets__preset_id__delete",
}


# ---------------------------------------------------------------------------
# 1. HTTP route registration, OpenAPI parity & standalone mount contracts
# ---------------------------------------------------------------------------


def test_r3b_routes_registered_once_and_openapi_operation_ids_stable():
    app_counts = _collect_route_methods(studio_app.routes)
    standalone = FastAPI()
    standalone.include_router(native_routes.router)
    standalone_counts = _collect_route_methods(standalone.routes)

    assert {key for key in standalone_counts if key[1].startswith("/api/gpu/native/")} == set(EXPECTED_R3B_OPERATIONS)
    for key in EXPECTED_R3B_OPERATIONS:
        assert app_counts[key] == 1, f"expected {key} registered once on studio_app, got {app_counts[key]}"
        assert standalone_counts[key] == 1, f"expected {key} registered once on standalone router, got {standalone_counts[key]}"

    schema_paths = studio_app.openapi()["paths"]
    standalone_paths = standalone.openapi()["paths"]
    for (method, path), expected_op_id in EXPECTED_R3B_OPERATIONS.items():
        m = method.lower()
        assert path in schema_paths and m in schema_paths[path], f"missing {method} {path} in studio_app OpenAPI"
        assert schema_paths[path][m]["operationId"] == expected_op_id
        assert standalone_paths[path][m] == schema_paths[path][m]


def test_r3b_route_groups_work_on_standalone_native_router_and_enforce_auth(tmp_path: Path, monkeypatch):
    store = Store(f"sqlite:///{tmp_path}/studio.db")
    repo = Repository(store)
    monkeypatch.setattr(settings, "studio_password", "r3b-pass")
    monkeypatch.setattr(settings, "session_secret", "r3b-secret")
    monkeypatch.setattr(settings, "studio_api_token", "r3b-token")

    standalone = FastAPI()
    standalone.state.store = store
    standalone.state.repo = repo
    standalone.include_router(native_routes.router)

    @standalone.exception_handler(APIError)
    async def _api_err_handler(_request, exc: APIError):
        return JSONResponse(status_code=exc.status, content={"error": {"code": exc.code, "message": exc.message}})

    admin_token, _ = issue_studio_session(store)
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    user_token = issue_test_studio_session(store, "guest-r3b", "user")
    user_headers = {"Authorization": f"Bearer {user_token}"}

    try:
        with TestClient(standalone, base_url=settings.site_url) as client:
            for method, path in EXPECTED_R3B_OPERATIONS:
                url = path.format(preset_id="preset", key_id="key", ident="prep")
                assert client.request(method, url).status_code == 401, (method, url)

            # Workspace route: non-admin 403, admin 200 with Cache-Control: no-store
            assert client.get("/api/gpu/native/workspace/overview", headers=user_headers).status_code == 403
            ws_resp = client.get("/api/gpu/native/workspace/overview", headers=admin_headers)
            assert ws_resp.status_code == 200
            assert ws_resp.headers.get("Cache-Control") == "no-store"
            assert ws_resp.json()["data"]["drive_connected"] is False

            # Workflows route: prefs GET/PATCH with Cache-Control: no-store
            prefs_get = client.get("/api/gpu/native/workflow-prefs", headers=admin_headers)
            assert prefs_get.status_code == 200
            assert prefs_get.headers.get("Cache-Control") == "no-store"
            presets_get = client.get("/api/gpu/native/presets", headers=admin_headers)
            assert presets_get.status_code == 200
            assert isinstance(presets_get.json()["data"]["presets"], list)

            # Create route: offline status returns 200 with online=False for requested prompt_ids
            status_resp = client.get("/api/gpu/native/create/status?prompt_ids=pid-1", headers=admin_headers)
            assert status_resp.status_code == 200
            assert status_resp.json()["data"]["online"] is False
            assert status_resp.json()["data"]["items"]["pid-1"]["state"] == "offline"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 2. Native admission contracts: idempotency, concurrency, reuse, standby, SSH
# ---------------------------------------------------------------------------


def _setup_admit_env(tmp_path: Path, monkeypatch, *, mode: str = CLOUDFLARE):
    store = Store(f"sqlite:///{tmp_path}/studio.db")
    repo = Repository(store)
    monkeypatch.setattr(GpuConfig, "from_env", classmethod(lambda cls: GpuConfig(real_enabled=True)))
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(settings, "native_comfy_url", "https://comfy.example.test")
    monkeypatch.setattr(settings, "native_comfy_backend_url", "https://backend.example.test")
    monkeypatch.setenv("NATIVE_COMFY_COMMIT", native_config.RECOMMENDED_COMFY_COMMIT)
    monkeypatch.setattr(native, "backend_for", lambda *a, **kw: ("https://backend.example.test", {}))
    monkeypatch.setattr(native, "secret_file", lambda name: "token-value")
    if mode == SSH:
        monkeypatch.setattr("app.gpu.native_ssh.supported", lambda: True)
        native_config.save_setup(
            repo,
            "owner",
            {
                "connection_mode": SSH,
                "native_comfy_commit": native_config.RECOMMENDED_COMFY_COMMIT,
            },
        )
    else:
        native_config.save_setup(
            repo,
            "owner",
            {
                "connection_mode": CLOUDFLARE,
                "native_comfy_url": "https://comfy.example.test",
                "native_comfy_backend_url": "https://backend.example.test",
                "native_comfy_commit": native_config.RECOMMENDED_COMFY_COMMIT,
                "access_client_id": "cid.access",
                "access_client_secret": "csec-1234",
                "tunnel_token": "eyJhIjoiYWNjIiwidCI6InR1biIsInMiOiJzZWMifQ==",
            },
        )
    acc = repo.create(
        "accounts",
        "owner",
        {
            "alias": "主账号",
            "email": "main@example.test",
            "enabled": True,
            "colab_connected": True,
            "drive_connected": True,
        },
        record_id="acc-1",
    )
    return store, repo, acc["id"]


SPEC_L4 = {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}}
SPEC_A100 = {"key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}}


class TestNativeAdmissionContracts:
    def test_duplicate_submit_idempotent_replay_and_conflict(self, tmp_path: Path, monkeypatch):
        store, repo, aid = _setup_admit_env(tmp_path, monkeypatch)
        try:
            body = {"account_id": aid, "spec": SPEC_L4}
            job1 = native.admit(repo, "owner", body, "idem-r3b-1")
            job2 = native.admit(repo, "owner", body, "idem-r3b-1")
            assert job2["id"] == job1["id"]
            assert len(repo.list("jobs", "owner")) == 1

            # Same idempotency key with different payload -> 409 IDEMPOTENCY_CONFLICT
            with pytest.raises(APIError) as conflict:
                native.admit(repo, "owner", {"account_id": aid, "spec": SPEC_A100}, "idem-r3b-1")
            assert conflict.value.code == "IDEMPOTENCY_CONFLICT"
            assert conflict.value.status == 409
            assert len(repo.list("jobs", "owner")) == 1
        finally:
            store.engine.dispose()

    def test_concurrent_starts_coalesce_same_spec_and_block_different_spec(self, tmp_path: Path, monkeypatch):
        store, repo, aid = _setup_admit_env(tmp_path, monkeypatch)
        try:
            # 1. Concurrent submissions with same spec & distinct idempotency keys:
            #    one acquires dispatch_lock; the other either gets 503 SCHEDULER_BUSY (retryable)
            #    or coalesces onto the same job. Never creates 2 jobs!
            barrier = threading.Barrier(2)
            results: list[dict] = []
            errors: list[APIError] = []

            def _worker(idem: str, spec: dict):
                try:
                    barrier.wait(timeout=3.0)
                    results.append(native.admit(repo, "owner", {"account_id": aid, "spec": spec}, idem))
                except APIError as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=_worker, args=("idem-conc-a", SPEC_L4))
            t2 = threading.Thread(target=_worker, args=("idem-conc-b", SPEC_L4))
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            assert len(results) >= 1
            assert all(err.code == "SCHEDULER_BUSY" and err.status == 503 for err in errors)
            assert len(results) + len(errors) == 2
            assert len({r["id"] for r in results}) == 1
            assert len(repo.list("jobs", "owner")) == 1

            # Retrying the second key after lock release coalesces onto the exact same job
            coalesced = native.admit(repo, "owner", {"account_id": aid, "spec": SPEC_L4}, "idem-conc-retry")
            assert coalesced["id"] == results[0]["id"]
            assert len(repo.list("jobs", "owner")) == 1

            # 2. Different spec while running -> 409 NATIVE_ACTIVE (never allocates a second job)
            with pytest.raises(APIError) as diff_spec:
                native.admit(repo, "owner", {"account_id": aid, "spec": SPEC_A100}, "idem-diff-spec")
            assert diff_spec.value.code == "NATIVE_ACTIVE"
            assert diff_spec.value.status == 409
            assert len(repo.list("jobs", "owner")) == 1

            # 3. Different timeout while running -> 409 NATIVE_ACTIVE
            with pytest.raises(APIError) as diff_timeout:
                native.admit(
                    repo,
                    "owner",
                    {"account_id": aid, "spec": SPEC_L4, "retain_idle_minutes": settings.native_comfy_idle_minutes + 15},
                    "idem-diff-timeout",
                )
            assert diff_timeout.value.code == "NATIVE_ACTIVE"
        finally:
            store.engine.dispose()

    def test_dispatch_lock_busy_returns_503_without_creating_job(self, tmp_path: Path, monkeypatch):
        store, repo, aid = _setup_admit_env(tmp_path, monkeypatch)
        try:
            @contextmanager
            def _busy_lock():
                yield False

            monkeypatch.setattr(repo.store, "dispatch_lock", _busy_lock)
            with pytest.raises(APIError) as exc:
                native.admit(repo, "owner", {"account_id": aid, "spec": SPEC_L4}, "idem-busy")
            assert exc.value.code == "SCHEDULER_BUSY"
            assert exc.value.status == 503
            assert repo.list("jobs", "owner") == []
        finally:
            store.engine.dispose()

    def test_instance_blocks_lingering_lease_and_standby_retry(self, tmp_path: Path, monkeypatch):
        store, repo, aid = _setup_admit_env(tmp_path, monkeypatch)
        try:
            # 1. Transferring instance into native blocks admission
            repo.create(
                "instances",
                "owner",
                {"state": "transferring", "account_id": aid, "transfer_state": {"to_pool": "native"}},
                record_id="inst-xfer",
            )
            with pytest.raises(APIError) as exc_xfer:
                native.admit(repo, "owner", {"account_id": aid, "spec": SPEC_L4}, "idem-xfer")
            assert exc_xfer.value.code == "NATIVE_ACTIVE"
            repo.update("instances", "inst-xfer", {"state": "deleted"}, "owner")

            # 2. Lingering releasing native lease blocks admission
            repo.create(
                "leases",
                "owner",
                {"instance_id": "inst-rel", "state": "releasing", "native_comfy": True},
                record_id="lease-rel",
            )
            with pytest.raises(APIError) as exc_rel:
                native.admit(repo, "owner", {"account_id": aid, "spec": SPEC_L4}, "idem-rel")
            assert exc_rel.value.code == "NATIVE_ACTIVE"
            repo.update("leases", "lease-rel", {"state": "deleted"}, "owner")

            # 3. Failed standby instance: mismatched spec rejected, matching spec retries in-place
            future = time.time() + 1800
            repo.create(
                "instances",
                "owner",
                {
                    "state": "retained_idle",
                    "account_id": aid,
                    "native_bootstrap_failed": True,
                    "runtime_spec_reported": SPEC_L4,
                    "idle_deadline_at": future,
                },
                record_id="inst-standby",
            )
            repo.create(
                "leases",
                "owner",
                {
                    "instance_id": "inst-standby",
                    "state": "idle",
                    "native_comfy": True,
                    "native_ready": False,
                    "idle_deadline_at": future,
                },
                record_id="lease-standby",
            )
            with pytest.raises(APIError) as exc_mismatch:
                native.admit(repo, "owner", {"account_id": aid, "spec": SPEC_A100}, "idem-standby-bad")
            assert exc_mismatch.value.code == "NATIVE_ACTIVE"

            with pytest.raises(APIError) as exc_inst_conflict:
                native.admit(
                    repo,
                    "owner",
                    {"account_id": aid, "spec": SPEC_L4, "instance_id": "inst-other"},
                    "idem-standby-wrong-id",
                )
            assert exc_inst_conflict.value.code == "INSTANCE_CONFLICT"

            retry_job = native.admit(
                repo,
                "owner",
                {"account_id": aid, "spec": SPEC_L4, "instance_id": "inst-standby"},
                "idem-standby-ok",
            )
            assert retry_job["native_standby_retry"] is True
            assert retry_job["requested_instance_id"] == "inst-standby"
        finally:
            store.engine.dispose()

    def test_ssh_admission_uses_live_verification_and_recheck(self, tmp_path: Path, monkeypatch):
        store, repo, aid = _setup_admit_env(tmp_path, monkeypatch, mode=SSH)
        try:
            events: list[str] = []
            sample_ts = time.time()

            def fake_verify_live(r, o, a):
                events.append(f"verify:{a}")
                return sample_ts

            def fake_recheck_live(r, o, a, ts):
                events.append(f"recheck:{a}:{ts == sample_ts}")
                return {"balance": 10.0, "sampled_at": ts}

            monkeypatch.setattr(native_admission, "verify_live", fake_verify_live)
            monkeypatch.setattr(native_admission, "recheck_live", fake_recheck_live)
            monkeypatch.setattr(native_admission, "cli_authorized", lambda *a, **kw: True)

            job = native.admit(repo, "owner", {"account_id": aid, "spec": SPEC_L4}, "idem-ssh-1")
            assert job["snapshot"]["native_connection_mode"] == SSH
            assert events == [f"verify:{aid}", f"recheck:{aid}:True"]

            # Replaying same idempotency key skips live verify_live network call
            events.clear()
            replay = native.admit(repo, "owner", {"account_id": aid, "spec": SPEC_L4}, "idem-ssh-1")
            assert replay["id"] == job["id"]
            assert events == []
        finally:
            store.engine.dispose()


# ---------------------------------------------------------------------------
# 3. Standalone admission decision unit tests & sub-router isolation guards
# ---------------------------------------------------------------------------


class TestExtractedAdmissionAndSubrouterGuards:
    def test_pure_admission_decision_helpers(self):
        # 1. check_idempotent_replay
        assert native_admission.check_idempotent_replay(None, "h1") is None
        job = {"id": "j1", "native_request_hash": "h1"}
        assert native_admission.check_idempotent_replay(job, "h1") is job
        with pytest.raises(APIError) as exc_idem:
            native_admission.check_idempotent_replay(job, "h2")
        assert exc_idem.value.code == "IDEMPOTENCY_CONFLICT"

        # 2. evaluate_native_instance_blocks
        warnings = native_admission.evaluate_native_instance_blocks(
            [
                {"state": "deleted"},
                {"state": "quarantined", "pool": "creation", "account_id": "acc-1"},
                {"state": "quarantined", "pool": "native", "account_id": "acc-old", "auth_lost": True},
            ],
            account="acc-new",
            pool_native="native",
            instance_pool_of=lambda inst: inst.get("pool"),
            auth_lost_quarantine=lambda inst: bool(inst.get("auth_lost")),
        )
        assert len(warnings) == 1
        with pytest.raises(APIError) as exc_same_q:
            native_admission.evaluate_native_instance_blocks(
                [{"state": "quarantined", "pool": "native", "account_id": "acc-old", "auth_lost": True}],
                account="acc-old",
                pool_native="native",
                instance_pool_of=lambda inst: inst.get("pool"),
                auth_lost_quarantine=lambda inst: bool(inst.get("auth_lost")),
            )
        assert exc_same_q.value.code == "NATIVE_ACTIVE"

        # 3. evaluate_standby_retry_candidate with fixed clock
        live = {"state": "idle", "native_ready": False, "idle_deadline_at": 2000.0}
        live_inst = {
            "id": "inst-1",
            "state": "retained_idle",
            "account_id": "acc-1",
            "native_bootstrap_failed": True,
            "runtime_spec_reported": SPEC_L4,
            "idle_deadline_at": 2000.0,
        }
        # Expired deadline -> not standby retry
        assert native_admission.evaluate_standby_retry_candidate(
            live, live_inst, SPEC_L4, account="acc-1", now=2000.0
        ) == (None, "acc-1")
        # Valid deadline -> returns standby instance
        assert native_admission.evaluate_standby_retry_candidate(
            live, live_inst, SPEC_L4, account=None, now=1500.0
        ) == (live_inst, "acc-1")
        # Mismatched spec -> 409 NATIVE_ACTIVE
        with pytest.raises(APIError) as exc_spec:
            native_admission.evaluate_standby_retry_candidate(
                live, live_inst, SPEC_A100, account="acc-1", now=1500.0
            )
        assert exc_spec.value.code == "NATIVE_ACTIVE"

        # 4. evaluate_existing_native_session
        existing = {
            "id": "job-live",
            "account_id": "acc-1",
            "requested_spec": SPEC_L4,
            "execution_policy": {"retain_idle_minutes": 30, "max_runtime_minutes": 180, "model_storage_mode": "local"},
        }
        assert (
            native_admission.evaluate_existing_native_session(
                existing,
                {"account_id": "acc-1", "spec": SPEC_L4},
                account="acc-1",
                timeouts={"retain_idle_minutes": 30, "max_runtime_minutes": 180},
                storage={"model_storage_mode": "local"},
                default_idle_minutes=30,
                default_max_runtime_minutes=180,
                model_storage_fn=lambda p: {"model_storage_mode": p.get("model_storage_mode", "local")},
            )
            is existing
        )
        with pytest.raises(APIError) as exc_api_key:
            native_admission.evaluate_existing_native_session(
                existing,
                {"account_id": "acc-2", "spec": SPEC_L4},
                account="acc-2",
                timeouts={"retain_idle_minutes": 30, "max_runtime_minutes": 180},
                storage={"model_storage_mode": "local"},
                default_idle_minutes=30,
                default_max_runtime_minutes=180,
                model_storage_fn=lambda p: {"model_storage_mode": p.get("model_storage_mode", "local")},
                api_key_id="k1",
            )
        assert exc_api_key.value.code == "NATIVE_ACTIVE"

        # 5. find_lingering_native_lease & normalize_native_spec
        leases = [
            {"id": "l1", "native_comfy": True, "state": "deleted", "instance_id": "i1"},
            {"id": "l2", "native_comfy": True, "state": "idle", "instance_id": "i-standby"},
            {"id": "l3", "native_comfy": True, "state": "releasing", "instance_id": "i3"},
        ]
        assert native_admission.find_lingering_native_lease(leases, standby_retry_instance_id="i-standby")["id"] == "l3"
        assert native_admission.find_lingering_native_lease(leases[:2], standby_retry_instance_id="i-standby") is None

        canon_key, norm_spec = native_admission.normalize_native_spec(SPEC_L4)
        assert norm_spec == {"key": canon_key}

    def test_parent_router_reexports_match_subrouter_handlers(self):
        assert native_routes.workspace_overview is native_workspace_routes.workspace_overview
        assert native_routes.workspace_workflows_action is native_workspace_routes.workspace_workflows_action
        assert native_routes.list_workflows is native_workflow_routes.list_workflows
        assert native_routes.import_native_workflow is native_workflow_routes.import_native_workflow
        assert native_routes.list_native_presets is native_workflow_routes.list_native_presets
        assert native_routes.get_native_create_schema is native_create_routes.get_native_create_schema
        assert native_routes.submit_native_create is native_create_routes.submit_native_create
        assert native_routes._http_client is native_route_helpers._http_client

    @pytest.mark.parametrize(
        ("module_name", "forbidden"),
        [
            (
                "app.native_route_helpers",
                {
                    "app.native_routes",
                    "app.native_setup_routes",
                    "app.native_workspace_routes",
                    "app.native_workflow_routes",
                    "app.native_create_routes",
                },
            ),
            (
                "app.native_workspace_routes",
                {
                    "app.native_routes",
                    "app.native_setup_routes",
                    "app.native_workflow_routes",
                    "app.native_create_routes",
                },
            ),
            (
                "app.native_workflow_routes",
                {
                    "app.native_routes",
                    "app.native_setup_routes",
                    "app.native_workspace_routes",
                    "app.native_create_routes",
                },
            ),
            (
                "app.native_create_routes",
                {
                    "app.native_routes",
                    "app.native_setup_routes",
                    "app.native_workspace_routes",
                    "app.native_workflow_routes",
                },
            ),
            (
                "app.gpu.native_admission",
                {
                    "app.native_routes",
                    "app.gpu.native",
                    "fastapi",
                    "starlette",
                },
            ),
        ],
    )
    def test_r3b_modules_import_unidirectionally_without_cycles(self, module_name: str, forbidden: set[str]):
        repo_root = Path(__file__).resolve().parents[2]
        code = (
            "import importlib, json, sys; "
            f"importlib.import_module({module_name!r}); "
            f"leaked = sorted(m for m in {sorted(forbidden)!r} if m in sys.modules); "
            "print(json.dumps(leaked))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(repo_root / "api"),
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        leaked = json.loads(proc.stdout.strip())
        assert leaked == [], f"{module_name} unexpectedly imported: {leaked}"

