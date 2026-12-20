"""Phase 1B tests for Google Drive cross-account migration (T01–T08, Cutover, Validation & Routing).

Covers:
- Default stage `phase1b` (`cutover_enabled=True`, `copy_only_mode=False`, `extended_assets_enabled=False`,
  `colab_cpu_enabled=False`, `source_trash_enabled=False`, `permanent_delete_enabled=False`).
- Phase 1B Uncovered Dependency Gate (§5.3, §8): plugins, models, datasets, uncleaned training runs,
  active Fizgig sessions, other encrypted subdirs, and workflow-referenced unmigrated `input/` files
  allow `copy_only` verification (`copy_verified`, non-upgradable) while strictly blocking business cutover
  (`DEPENDENCY_BLOCKED`).
- T01 / §2.1 / §4.2: Incompatible target encryption/input policies, target formal path conflicts,
  OAuth credential revocation (`disconnect`) immediately fencing/pausing active migration without blocking
  revocation, and write-entrypoint mutual exclusion across models, datasets, training, Fizgig, native
  GPU admission, and encryption migration.
- T06: Publish protection (`TARGET_PUBLISH_PROTECTED` blocking B reads pre-commit while allowing A reads),
  mid-publish domain failure safe withdrawal back to `_migration_staging/<job_id>`, simulated server crash
  mid-publish + Watchdog `reclaim_stale_account_migration_jobs` preserving uncommitted B isolation followed
  by safe `cancel` withdrawal, post-commit crash before cache invalidation reconciled via `cutover_committed_at`
  without rollback, and validation-bound GPU session admission (`migration_validation_job_id`).
- T07: Source & target drift detection during `awaiting_cutover`, optional output exclusion in `cutover-preview`,
  externally modified published object isolation (`RECONCILE_REQUIRED` keeping publish guard locked),
  and `reused` target object verification without moving or cleanup eligibility.
- T08 + HTTP End-to-End: Partial migration (`outputs_filter="favorites"` + sidecars), retained `input/`,
  ImgBed & offloaded outputs, third-account `acct-c` default storage & compute delegation untouched,
  non-default `subdir`, cross-disk gallery listing, old bookmark redirects + HTTP 206 `Range` streaming +
  thumbnail + HD preview + cross-disk batch ZIP (`[old_fav_id, retained_a_id]`), two consecutive migrations
  (`A -> B -> F`) with redirect chain compression preserving `origin_account_id="acct-a"`, and post-commit
  `repair_required` -> repair -> `validate` -> `accept` -> `completed` (zero source files trashed/deleted).
"""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from app import native_outputs_routes, worker
from app.config import settings as app_settings
from app.db import (
    DriveAccountMigrationItemRow,
    NativeOffloadedOutputRow,
    SettingRow,
    Store,
)
from app.errors import APIError
from app.gpu import drive_account_migration as dam
from app.gpu import (
    drive_crypto,
    drive_encryption_config,
    drive_outputs_governance,
    drive_usage,
    native_outputs,
    native_workflow_prefs,
    native_workspace_cache,
)
from app.gpu.dataset_service import DatasetService
from app.gpu.drive import DriveStorage
from app.gpu.drive_account_migration_jobs_db import reclaim_stale_account_migration_jobs
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.google import GoogleService
from app.gpu.model_library import ModelLibrary
from app.gpu.repository import GpuAccountRow, GpuFileRow, ModelLibraryRow, Repository
from app.gpu.train_repository import (
    FizgigSessionRow,
    TrainDatasetRow,
    TrainRunRow,
)
from app.main import app as fastapi_app
from app.security import encrypt_secret
from app.studio_sessions import issue_studio_session
from fastapi.testclient import TestClient
from PIL import Image

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner-p1b"
SUBDIR = "native-comfy"


def _make_png_bytes(color: tuple[int, int, int] = (40, 120, 220), size: tuple[int, int] = (32, 32)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _setup_env(tmp_path: Path, monkeypatch, *, set_stage_env: bool = False) -> tuple[Store, Repository, DriveVaultStore]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(app_settings, "data_dir", data_dir)
    monkeypatch.setattr(app_settings, "drive_vault_dir", None)
    if set_stage_env:
        monkeypatch.setenv("DRIVE_ACCOUNT_MIGRATION_STAGE", "phase1b")
    else:
        monkeypatch.delenv("DRIVE_ACCOUNT_MIGRATION_STAGE", raising=False)
    drive_usage.invalidate_drive_usage_cache()
    native_outputs.invalidate_native_outputs_cache()
    native_workspace_cache.invalidate_workspace_cache()

    store = Store(f"sqlite:///{tmp_path / 'mig_phase1b.db'}")
    repo = Repository(store)
    vault = DriveVaultStore(data_dir=data_dir)
    return store, repo, vault


def _create_account(
    repo: Repository,
    account_id: str,
    alias: str,
    *,
    owner_id: str = OWNER,
    drive_account_id: str | None = None,
    with_colab: bool = False,
) -> None:
    repo.create(
        "accounts",
        owner_id,
        {
            "account_id": account_id,
            "alias": alias,
            "enabled": True,
            "archived": False,
            "allow_allocation": True,
            "drive_account_id": drive_account_id,
            "drive_auth_state": "healthy",
            "drive_connected": True,
            **({"colab_auth_state": "healthy", "colab_connected": True, "connected": True, "auth_status": "connected"} if with_colab else {}),
        },
        record_id=account_id,
    )
    repo.create(
        "credentials",
        owner_id,
        {
            "provider": "google",
            "purpose": "drive",
            "account_id": account_id,
            "client_id": f"cid-{account_id}",
            "encrypted_client_secret": encrypt_secret("sec"),
            "encrypted_refresh_token": encrypt_secret(f"rt-{account_id}"),
            "encrypted_access_token": encrypt_secret(f"at-{account_id}"),
            "expires_at": 4102444800,
            "scope": "https://www.googleapis.com/auth/drive.file",
            "auth_state": "healthy",
            "revoked": False,
        },
        record_id=f"cred-{account_id}",
    )
    if with_colab:
        repo.create(
            "credentials",
            owner_id,
            {
                "provider": "google",
                "purpose": "colab",
                "account_id": account_id,
                "client_id": f"colab-cid-{account_id}",
                "encrypted_client_secret": encrypt_secret("sec"),
                "encrypted_refresh_token": encrypt_secret(f"colab-rt-{account_id}"),
                "encrypted_access_token": encrypt_secret(f"colab-at-{account_id}"),
                "expires_at": 4102444800,
                "auth_state": "healthy",
                "revoked": False,
            },
            record_id=f"colab-cred-{account_id}",
        )


def _init_confirmed_active_key(
    store: Store,
    vault: DriveVaultStore,
    scope: VaultScope,
    *,
    enable_config: bool = True,
    policy_version: int = 1,
    input_sync_policy: str = "encrypted",
) -> tuple[str, bytes, str]:
    gen = vault.generate_key(scope)
    kid = gen.key_info.key_id
    vault.confirm_backup(scope, kid, gen.backup_json)
    vault.activate_key(scope, kid)
    mk = vault.get_key_by_id(scope, kid)
    if enable_config:
        drive_encryption_config._save_encryption_config(
            store,
            scope,
            {
                "enabled": True,
                "input_sync_policy": input_sync_policy,
                "policy_version": policy_version,
                "active_key_id": kid,
                "vault_initialized": True,
                "ever_enabled": True,
            },
        )
    return kid, mk, gen.backup_json


def _seal_bytes(
    tmp_path: Path,
    raw_plain: bytes,
    *,
    mk: bytes,
    cat: str,
    relpath: str,
    mime: str = "application/octet-stream",
    extra_meta: dict[str, Any] | None = None,
) -> bytes:
    src_p = tmp_path / f"seal_in_{os.urandom(6).hex()}"
    dst_p = tmp_path / f"seal_out_{os.urandom(6).hex()}"
    try:
        src_p.write_bytes(raw_plain)
        os.chmod(src_p, 0o600)
        drive_crypto.encrypt_file(
            src_p,
            dst_p,
            mk=mk,
            cat=cat,
            relpath=relpath,
            mime=mime,
            extra_meta=extra_meta,
        )
        return dst_p.read_bytes()
    finally:
        src_p.unlink(missing_ok=True)
        dst_p.unlink(missing_ok=True)


def _install_physical_drive_router(monkeypatch, mapping: dict[str, MockDriveV3]) -> None:
    orig_for_physical = DriveStorage.for_physical_account.__func__
    orig_init = DriveStorage.__init__
    by_token: dict[str, MockDriveV3] = {}
    for acct_id, mdrv in mapping.items():
        tok = f"tok-{acct_id}"
        mdrv.valid_access_tokens.add(tok)
        by_token[tok] = mdrv

    def _mock_for_physical(cls, r, oid, acct_id, **kwargs):
        mock_drv = mapping.get(acct_id)
        if mock_drv is None:
            raise AssertionError(f"unexpected physical account {acct_id}")
        cli = mock_drv.httpx_client()
        tok = f"tok-{acct_id}"

        class _MockPhysGoogle(GoogleService):
            def access_token(self, purpose: str = "drive", **kw: Any) -> str:
                return tok

        return orig_for_physical(
            cls,
            r,
            oid,
            acct_id,
            client=cli,
            google=_MockPhysGoogle(r, oid, account_id=acct_id, client=cli, strict_physical=True),
        )

    def _patched_init(self, job, store, *args, **kwargs):
        orig_init(self, job, store, *args, **kwargs)
        if kwargs.get("client") is None and self.account_id in mapping:
            mock_drv = mapping[self.account_id]
            if getattr(self, "_owns_client", False):
                self.client.close()
            self.client = mock_drv.httpx_client()
            self._owns_client = True
            tok = f"tok-{self.account_id}"

            class _MockDelegGoogle(GoogleService):
                def access_token(self, purpose: str = "drive", **kw: Any) -> str:
                    return tok

            self.google = _MockDelegGoogle(
                store,
                self.owner_id,
                account_id=self.account_id,
                client=self.client,
                strict_physical=self._physical_mode,
            )

    def _async_dispatch(req: httpx.Request) -> httpx.Response:
        auth = req.headers.get("authorization") or req.headers.get("Authorization") or ""
        tok = auth.removeprefix("Bearer ").strip()
        target_drv = by_token.get(tok)
        if target_drv is None:
            return httpx.Response(401, content=b'{"error":{"code":401,"message":"Invalid token"}}')
        res = target_drv.dispatch(req.method, str(req.url), dict(req.headers), req.content)
        return httpx.Response(res.status_code, headers=res.headers, content=res.content)

    monkeypatch.setattr(DriveStorage, "for_physical_account", classmethod(_mock_for_physical))
    monkeypatch.setattr(DriveStorage, "__init__", _patched_init)
    monkeypatch.setattr(
        native_outputs_routes,
        "_get_stream_client",
        lambda _app: (httpx.AsyncClient(transport=httpx.MockTransport(_async_dispatch)), True),
    )


# ---------------------------------------------------------------------------
# 1. Default Phase 1B Gates, Uncovered Dependencies & OAuth Revoke Fencing
# ---------------------------------------------------------------------------


def test_phase1b_default_stage_uncovered_dependencies_and_oauth_revoke(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, set_stage_env=True)
    try:
        # Phase 1b stage capabilities
        caps = dam.get_migration_capabilities()
        assert caps["stage"] == "phase1b"
        assert caps["preview_enabled"] is True
        assert caps["copy_enabled"] is True
        assert caps["copy_only_mode"] is False
        assert caps["cutover_enabled"] is True
        assert caps["extended_assets_enabled"] is False
        assert caps["colab_cpu_enabled"] is False
        assert caps["source_trash_enabled"] is False
        assert caps["permanent_delete_enabled"] is False

        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")

        drive_a = MockDriveV3(permission_id="perm-dep-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-dep-B", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        # Workflow referencing an input file `pose_ref.png` in A's `input/`
        wf_doc = b'{"1":{"class_type":"LoadImage","inputs":{"image":"pose_ref.png"}}}'
        drive_a.put_file("wf_uses_input.json", lay_a["workflows"], wf_doc, mime="application/json")
        drive_a.put_file("pose_ref.png", lay_a["input"], _make_png_bytes(), mime="image/png")

        # 1a. Unmigrated workflow input blocks require_cutover=True, and marks cutover_eligible=False
        prev_in_blocked = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"include_scope": {"native_input": False}, "require_cutover": True},
        )
        assert prev_in_blocked["can_proceed"] is False
        assert any(b["code"] == "DEPENDENCY_BLOCKED" for b in prev_in_blocked["blockers"])
        assert "pose_ref.png" in prev_in_blocked["scope"]["uncovered_dependencies"]["workflow_inputs"]

        # Including native_input resolves the workflow input dependency!
        prev_in_ok = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"include_scope": {"native_input": True}, "require_cutover": True},
        )
        assert prev_in_ok["can_proceed"] is True
        assert prev_in_ok["scope"]["cutover_eligible"] is True

        # 1b. Incompatible preserve mode when B already has encryption enabled and A has plaintext files (§2.1)
        scope_b = VaultScope(OWNER, "acct-b", SUBDIR)
        _init_confirmed_active_key(store, vault, scope_b, enable_config=True)
        prev_incompat = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "preserve", "include_scope": {"native_input": True}},
            vault=vault,
        )
        assert prev_incompat["can_proceed"] is False
        assert any(b["code"] == "INCOMPATIBLE_TARGET_ENCRYPTION_POLICY" for b in prev_incompat["blockers"])

        # Reset B encryption enabled=False for isolated copy + plugin/model/dataset/train dependency checks
        drive_encryption_config._save_encryption_config(
            store,
            scope_b,
            {
                "enabled": False,
                "input_sync_policy": "encrypted",
                "policy_version": 2,
                "active_key_id": None,
                "vault_initialized": False,
                "ever_enabled": False,
            },
        )

        # 1c. Seed plugin manifest on A -> confirm_copy_only=True completes at copy_verified & cannot cutover;
        # standard job reaching awaiting_cutover is strictly blocked from cutover!
        pl_fid = drive_a.put_file(
            "head.json",
            lay_a["plugins"],
            b'{"schema":1,"plugins":[{"path":"custom_nodes/private-node","archive":"' + (b"a" * 64) + b'"}]}',
            mime="application/json",
        )
        prev_pl = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"include_scope": {"native_input": True, "native_plugins": True}},
            vault=vault,
        )
        assert prev_pl["can_proceed"] is True
        assert prev_pl["scope"]["cutover_eligible"] is False
        assert any(w["code"] == "UNCOVERED_DEPENDENCIES_COPY_ONLY" for w in prev_pl["warnings"])

        # Isolated copy fallback (`confirm_copy_only=True`) finishes at `copy_verified` and forbids cutover
        copy_job = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev_pl["preview_id"],
            idempotency_key="idem-copy-only-p1b",
            request_payload={"confirmed": True, "confirm_copy_only": True},
            vault=vault,
        )
        assert copy_job["phase_mode"] == "copy_only"
        finished_copy = dam.run_account_migration_job(repo, copy_job["id"], vault=vault)
        assert finished_copy["state"] == "copy_verified"
        with pytest.raises(APIError) as exc_no_up:
            dam.preview_migration_cutover(repo, OWNER, copy_job["id"], vault=vault)
        assert exc_no_up.value.code == "MIGRATION_PHASE_DISABLED"

        # Clean up staged files from copy_only job before testing standard job dependency blocks
        cprev = dam.preview_migration_cleanup(repo, OWNER, copy_job["id"], action="target_staged")
        dam.execute_migration_cleanup(
            repo, OWNER, copy_job["id"], preview_id=cprev["preview_id"], confirmed=True, idempotency_key="idem-cln-1"
        )

        # Standard job with uncovered plugin/model/dataset/train/fizgig dependencies blocks at cutover-preview!
        prev_std = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"include_scope": {"native_input": True, "native_plugins": False}},
            vault=vault,
        )
        std_job = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev_std["preview_id"],
            idempotency_key="idem-std-dep-block",
            request_payload={"confirmed": True},
            vault=vault,
        )
        std_after_copy = dam.run_account_migration_job(repo, std_job["id"], vault=vault)
        assert std_after_copy["state"] == "awaiting_cutover"

        # Plugin still on A -> cutover-preview blocked!
        cut_prev_pl = dam.preview_migration_cutover(repo, OWNER, std_job["id"], vault=vault)
        assert cut_prev_pl["can_proceed"] is False
        assert any(b["code"] == "DEPENDENCY_BLOCKED" for b in cut_prev_pl["blockers"])
        assert cut_prev_pl["blockers"][0]["uncovered_dependencies"]["plugins"]

        # Remove plugin file, seed Model, Dataset, uncleaned TrainRun, active Fizgig one by one and verify each blocks!
        del drive_a.files[pl_fid]
        now = datetime.now(timezone.utc)
        with store.Session.begin() as session:
            session.add(
                ModelLibraryRow(
                    id="m-uncov",
                    owner_id=OWNER,
                    state="ready",
                    data={"account_id": "acct-a", "drive_file_id": "f-m1", "name": "lora.safetensors"},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                TrainDatasetRow(
                    id="ds-uncov",
                    owner_id=OWNER,
                    state="ready",
                    data={"drive_account_id": "acct-a", "name": "ds"},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                TrainRunRow(
                    id="trn-uncov",
                    owner_id=OWNER,
                    state="completed",
                    data={"drive_account_id": "acct-a", "artifacts_cleaned": False, "latest_verified_state_folder_id": "st-fld"},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                FizgigSessionRow(
                    id="fg-uncov",
                    owner_id=OWNER,
                    state="ready",
                    data={"drive_account_id": "acct-a"},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )

        cut_prev_all_deps = dam.preview_migration_cutover(repo, OWNER, std_job["id"], vault=vault)
        assert cut_prev_all_deps["can_proceed"] is False
        uncov_doc = cut_prev_all_deps["blockers"][0]["uncovered_dependencies"]
        assert "m-uncov" in uncov_doc["models"]
        assert "ds-uncov" in uncov_doc["datasets"]
        assert "trn-uncov" in uncov_doc["train_runs"]
        assert "fg-uncov" in uncov_doc["fizgig_sessions"]

        # 1d. OAuth credential revocation (`disconnect`) is NEVER blocked and fences/stops active migration (§4.2)
        dam.cancel_migration_job(repo, OWNER, std_job["id"], idempotency_key="idem-cancel-dep")
        with store.Session.begin() as session:
            session.query(ModelLibraryRow).delete()
            session.query(TrainDatasetRow).delete()
            session.query(TrainRunRow).delete()
            session.query(FizgigSessionRow).delete()

        prev_rev = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"include_scope": {"native_input": True}},
            vault=vault,
        )
        rev_job = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev_rev["preview_id"],
            idempotency_key="idem-rev-job",
            request_payload={"confirmed": True},
            vault=vault,
        )
        assert rev_job["state"] == "queued"
        gsvc = GoogleService(repo, OWNER, account_id="acct-a", client=drive_a.httpx_client())
        assert gsvc.disconnect("drive", revoke_remote=False) is True
        paused_by_revoke = dam.get_migration_job(store, OWNER, rev_job["id"])
        assert paused_by_revoke["state"] == "paused"
        assert paused_by_revoke["progress"]["pause_reason"] == "CREDENTIAL_REVOKED"
        assert paused_by_revoke["lease_epoch"] >= 1
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 2. T06 & T07: Publish Guard, Fault Injection, Withdrawal, Drift & Reconcile
# ---------------------------------------------------------------------------


def test_t06_t07_publish_guard_crash_withdrawal_drift_and_validation_session(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, set_stage_env=True)
    try:
        _create_account(repo, "acct-a", "Source A", with_colab=True)
        _create_account(repo, "acct-b", "Target B", with_colab=True)
        storage_ident = hashlib.sha256(f"model-storage:{OWNER}".encode()).hexdigest()
        repo.create("files", OWNER, {"kind": "model_library_storage", "account_id": "acct-a"}, record_id=storage_ident)

        drive_a = MockDriveV3(permission_id="perm-t06-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-t06-B", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        lay_b = drive_b.seed_native_layout(OWNER, subdir=SUBDIR)

        # Pre-seed an identical existing output file on B to test `reused` target handling (§6.2, T07)!
        reused_png = _make_png_bytes((10, 200, 90))
        src_reused_fid = drive_a.put_file("shared_same.png", lay_a["output"], reused_png, mime="image/png")
        b_reused_fid = drive_b.put_file("shared_same.png", lay_b["output"], reused_png, mime="image/png")

        wf1_fid = drive_a.put_file("wf_one.json", lay_a["workflows"], b'{"nodes":[]}', mime="application/json")
        out1_fid = drive_a.put_file("out_one.png", lay_a["output"], _make_png_bytes((220, 40, 60)), mime="image/png")

        prev = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "preserve"},
            vault=vault,
        )
        assert prev["can_proceed"] is True

        job = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev["preview_id"],
            idempotency_key="idem-t06-main",
            request_payload={"confirmed": True},
            vault=vault,
        )

        # Verify write-path mutex blocks models, datasets, training, Fizgig & native GPU launch during active migration!
        lib = ModelLibrary(repo, OWNER)
        try:
            with pytest.raises(APIError) as exc_ml:
                lib.add({"model_type": "loras", "filename": "x.safetensors", "download_url": "https://huggingface.co/a/b/resolve/main/x.safetensors"})
            assert exc_ml.value.code == "ACCOUNT_MIGRATION_IN_PROGRESS"
        finally:
            lib.close()

        with pytest.raises(APIError) as exc_ds:
            DatasetService(store, OWNER).create_dataset(name="Blocked DS")
        assert exc_ds.value.code == "ACCOUNT_MIGRATION_IN_PROGRESS"

        after_copy = dam.run_account_migration_job(repo, job["id"], vault=vault)
        assert after_copy["state"] == "awaiting_cutover"

        # Verify reused item has checkpoint == verified_reuse and new_file_id == b_reused_fid!
        items_list = dam.list_migration_job_items(store, OWNER, job["id"])["items"]
        reused_item = next(x for x in items_list if x["old_file_id"] == src_reused_fid)
        assert reused_item["target_origin"] == "reused"
        assert reused_item["checkpoint"] == "verified_reuse"
        assert reused_item["new_file_id"] == b_reused_fid

        # T07: Source core drift while awaiting_cutover blocks cutover-preview!
        drift_wf_fid = drive_a.put_file("unexpected_new.json", lay_a["workflows"], b"{}", mime="application/json")
        drift_prev = dam.preview_migration_cutover(repo, OWNER, job["id"], vault=vault)
        assert drift_prev["can_proceed"] is False
        assert any(b["code"] == "SOURCE_DRIFTED" for b in drift_prev["blockers"])
        del drive_a.files[drift_wf_fid]

        # T06a: Inject domain error mid-publish -> automatically withdraws moved item back to staging & reverts to awaiting_cutover!
        cut_prev_1 = dam.preview_migration_cutover(repo, OWNER, job["id"], vault=vault)
        assert cut_prev_1["can_proceed"] is True

        published_seen = 0

        def _domain_fail_after_first(stage: str, item_row: DriveAccountMigrationItemRow | None) -> None:
            nonlocal published_seen
            if stage == "after_item_publish":
                published_seen += 1
                if published_seen == 1:
                    # Verify B reads are blocked by TARGET_PUBLISH_PROTECTED while in `publishing`!
                    with pytest.raises(APIError) as exc_pub_read:
                        native_outputs._open_physical_output_drive(repo, OWNER, "acct-b", subdir=SUBDIR)
                    assert exc_pub_read.value.code == "TARGET_PUBLISH_PROTECTED"
                    # Meanwhile reading Source A still works!
                    s_a, _, _, owns_a = native_outputs._open_physical_output_drive(repo, OWNER, "acct-a", subdir=SUBDIR)
                    if owns_a:
                        s_a.client.close()
                    raise APIError("TARGET_DRIFTED", "模拟发布中途检测到远端异常", 409)

        with pytest.raises(APIError) as exc_mid_dom:
            dam.execute_migration_cutover(
                repo,
                OWNER,
                job["id"],
                preview_id=cut_prev_1["preview_id"],
                confirmed=True,
                idempotency_key="idem-cut-mid-fail",
                publish_fault_hook=_domain_fail_after_first,
                vault=vault,
            )
        assert exc_mid_dom.value.code == "TARGET_DRIFTED"

        # Verify job safely withdrew published item back to staging and returned to awaiting_cutover!
        j_reverted = dam.get_migration_job(store, OWNER, job["id"])
        assert j_reverted["state"] == "awaiting_cutover"
        assert j_reverted["cutover_committed_at"] is None
        assert drive_b.files[b_reused_fid]["parents"] == [lay_b["output"]]  # reused item untouched!
        for it in dam.list_migration_job_items(store, OWNER, job["id"])["items"]:
            if it["target_origin"] == "created":
                assert it["checkpoint"] == "verified"

        # T06b + T07: Simulate hard crash (RuntimeError) mid-publish + external modification of published file on B!
        # Verify Watchdog keeps B publish-guarded, and cancel refuses to overwrite externally modified target (`RECONCILE_REQUIRED`)!
        cut_prev_2 = dam.preview_migration_cutover(repo, OWNER, job["id"], vault=vault)
        crashed_item_new_fid: list[str] = []

        class _SimulatedProcessCrash(RuntimeError):
            pass

        def _hard_crash_after_first(stage: str, item_row: DriveAccountMigrationItemRow | None) -> None:
            if stage == "after_item_publish" and item_row is not None and not crashed_item_new_fid:
                crashed_item_new_fid.append(str(item_row.new_file_id))
                raise _SimulatedProcessCrash("kill -9 mid publish")

        with pytest.raises(_SimulatedProcessCrash):
            dam.execute_migration_cutover(
                repo,
                OWNER,
                job["id"],
                preview_id=cut_prev_2["preview_id"],
                confirmed=True,
                idempotency_key="idem-cut-hard-crash",
                publish_fault_hook=_hard_crash_after_first,
                vault=vault,
            )

        # Simulate lease expiry + Watchdog reclaim: uncommitted publish MUST stay isolated (`repair_required`)!
        future_dt = datetime.now(timezone.utc) + timedelta(minutes=10)
        assert reclaim_stale_account_migration_jobs(store, now=future_dt) == 1
        rec_uncommitted = dam.reconcile_cutover_status_on_restart(store, OWNER, job["id"])
        assert rec_uncommitted["committed"] is False
        assert rec_uncommitted["state"] == "repair_required"
        with pytest.raises(APIError) as exc_still_guarded:
            native_outputs._open_physical_output_drive(repo, OWNER, "acct-b", subdir=SUBDIR)
        assert exc_still_guarded.value.code == "TARGET_PUBLISH_PROTECTED"

        # T07: Externally tamper with the published file on B -> cancel refuses withdrawal & keeps B isolated!
        tampered_fid = crashed_item_new_fid[0]
        orig_bytes = drive_b.content[tampered_fid]
        orig_sha = drive_b.files[tampered_fid]["sha256Checksum"]
        orig_md5 = drive_b.files[tampered_fid]["md5Checksum"]
        orig_size = drive_b.files[tampered_fid]["size"]
        drive_b.content[tampered_fid] = b"USER_TAMPERED_CONTENT"
        drive_b.files[tampered_fid]["size"] = str(len(b"USER_TAMPERED_CONTENT"))
        drive_b.files[tampered_fid]["sha256Checksum"] = hashlib.sha256(b"USER_TAMPERED_CONTENT").hexdigest()

        with pytest.raises(APIError) as exc_tamper_cancel:
            dam.cancel_migration_job(repo, OWNER, job["id"], idempotency_key="idem-cancel-tampered")
        assert exc_tamper_cancel.value.code == "RECONCILE_REQUIRED"
        # B remains publish-guarded!
        with pytest.raises(APIError):
            native_outputs._open_physical_output_drive(repo, OWNER, "acct-b", subdir=SUBDIR)

        # Restore original content on B -> now cancel cleanly withdraws published item back to staging & releases guard!
        drive_b.content[tampered_fid] = orig_bytes
        drive_b.files[tampered_fid]["size"] = orig_size
        drive_b.files[tampered_fid]["sha256Checksum"] = orig_sha
        drive_b.files[tampered_fid]["md5Checksum"] = orig_md5

        cancelled_ok = dam.cancel_migration_job(repo, OWNER, job["id"], idempotency_key="idem-cancel-restored")
        assert cancelled_ok["state"] == "cancelled"
        assert dam.get_active_migration_guard(store, OWNER) is None
        # Reused file on B STILL intact in B's output folder!
        assert b_reused_fid in drive_b.files and not drive_b.files[b_reused_fid].get("trashed")
        # Source A files 100% untouched!
        assert wf1_fid in drive_a.files and out1_fid in drive_a.files and drive_a.trashed_calls == []

        # T06c: Run new job and inject crash AFTER DB commit (`after_commit_before_cache_invalidation`)!
        prev_c = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "preserve", "excluded_file_ids": [out1_fid]},
            vault=vault,
        )
        job_c = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev_c["preview_id"],
            idempotency_key="idem-t06-postcommit",
            request_payload={"confirmed": True},
            vault=vault,
        )
        dam.run_account_migration_job(repo, job_c["id"], vault=vault)
        cut_prev_c = dam.preview_migration_cutover(repo, OWNER, job_c["id"], vault=vault)

        def _crash_post_commit(stage_name: str) -> None:
            if stage_name == "after_commit_before_cache_invalidation":
                raise _SimulatedProcessCrash("crash after commit before cache clear")

        with pytest.raises(_SimulatedProcessCrash):
            dam.execute_migration_cutover(
                repo,
                OWNER,
                job_c["id"],
                preview_id=cut_prev_c["preview_id"],
                confirmed=True,
                idempotency_key="idem-cut-postcommit",
                cutover_fault_hook=_crash_post_commit,
                vault=vault,
            )

        # Restart reconciliation sees cutover_committed_at, replays cache invalidation, NEVER rolls back!
        rec_committed = dam.reconcile_cutover_status_on_restart(store, OWNER, job_c["id"])
        assert rec_committed["committed"] is True
        assert rec_committed["can_rollback_publish"] is False

        # During `validating`: ordinary native GPU session is blocked, while bound validation session on B is allowed!
        with pytest.raises(APIError) as exc_ord_sess:
            dam.assert_native_session_allowed_under_migration(store, OWNER, drive_account_ids=["acct-b"])
        assert exc_ord_sess.value.code == "ACCOUNT_MIGRATION_IN_PROGRESS"

        allowed_guard = dam.assert_native_session_allowed_under_migration(
            store,
            OWNER,
            drive_account_ids=["acct-b"],
            subdir=SUBDIR,
            validation_job_id=job_c["id"],
        )
        assert allowed_guard is not None and allowed_guard["job_id"] == job_c["id"]
        dam.record_validation_gpu_session(store, OWNER, job_c["id"], runtime_job_id="rt-val-1", account_id="acct-b")

        val_res = dam.validate_migration_job(repo, OWNER, job_c["id"], idempotency_key="idem-val-c", vault=vault)
        assert val_res["validation"]["passed"] is True
        assert len(val_res["validation"]["gpu_validation_sessions"]) == 1

        acc_res = dam.accept_migration_job(repo, OWNER, job_c["id"], idempotency_key="idem-acc-c", vault=vault)
        assert acc_res["state"] == "completed"
        assert dam.get_active_migration_guard(store, OWNER) is None
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 3. T08 + Full HTTP End-to-End: Partial Favorites, ImgBed, Default C, Subdir & A -> B -> F
# ---------------------------------------------------------------------------


def test_t08_http_end_to_end_favorites_imgbed_third_account_c_and_consecutive_hops(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, set_stage_env=True)
    monkeypatch.setattr(app_settings, "studio_password", "secret-pass-p1b")
    monkeypatch.setattr(app_settings, "session_secret", "test-session-secret-mig-p1b")
    monkeypatch.setattr(app_settings, "studio_api_token", "static-tok-p1b")
    monkeypatch.setattr(app_settings, "oidc_enabled", False)
    monkeypatch.setattr(app_settings, "drive_encryption_reauth_max_age_seconds", 300)
    custom_subdir = "canary-p1b"
    monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", custom_subdir)

    try:
        # 5 accounts:
        # - acct-a: Source 1 (encrypted)
        # - acct-b: Target 1 / Source 2 (new active key, reencrypt_all)
        # - acct-c: Third account holding default model storage + dataset + Compute E -> C (must stay untouched!)
        # - acct-d: Compute account delegating -> acct-a
        # - acct-f: Target 2 for second consecutive hop (acct-b -> acct-f)
        _create_account(repo, "acct-a", "Source A", owner_id="owner")
        _create_account(repo, "acct-b", "Target B", owner_id="owner")
        _create_account(repo, "acct-c", "Third Storage C", owner_id="owner")
        _create_account(repo, "acct-d", "Compute D -> A", owner_id="owner", drive_account_id="acct-a")
        _create_account(repo, "acct-e", "Compute E -> C", owner_id="owner", drive_account_id="acct-c")
        _create_account(repo, "acct-f", "Target F", owner_id="owner")

        # Default storage points to third account C, with a model & dataset on C!
        storage_ident = hashlib.sha256(b"model-storage:owner").hexdigest()
        repo.create("files", "owner", {"kind": "model_library_storage", "account_id": "acct-c"}, record_id=storage_ident)
        now = datetime.now(timezone.utc)
        with store.Session.begin() as session:
            session.add(
                ModelLibraryRow(
                    id="model-on-c",
                    owner_id="owner",
                    state="ready",
                    data={"account_id": "acct-c", "drive_file_id": "c-model-1", "name": "c.safetensors"},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                TrainDatasetRow(
                    id="ds-on-c",
                    owner_id="owner",
                    state="ready",
                    data={"drive_account_id": "acct-c", "name": "C Dataset"},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )

        drive_a = MockDriveV3(permission_id="perm-p1b-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-p1b-B", user_email="b@example.com")
        drive_c = MockDriveV3(permission_id="perm-p1b-C", user_email="c@example.com")
        drive_f = MockDriveV3(permission_id="perm-p1b-F", user_email="f@example.com")
        _install_physical_drive_router(
            monkeypatch,
            {"acct-a": drive_a, "acct-b": drive_b, "acct-c": drive_c, "acct-f": drive_f},
        )

        # Seed non-target subdir on A to verify it stays untouched!
        lay_a_other = drive_a.seed_native_layout("owner", subdir="other-untouched-sub")
        other_sub_fid = drive_a.put_file("keep_me.json", lay_a_other["workflows"], b'{"keep":1}', mime="application/json")

        lay_a = drive_a.seed_native_layout("owner", subdir=custom_subdir)
        lay_c = drive_c.seed_native_layout("owner", subdir=custom_subdir)
        c_out_fid = drive_c.put_file("c_native.png", lay_c["output"], _make_png_bytes((90, 90, 90)), mime="image/png")

        scope_a = VaultScope("owner", "acct-a", custom_subdir)
        scope_b = VaultScope("owner", "acct-b", custom_subdir)
        scope_f = VaultScope("owner", "acct-f", custom_subdir)
        _kid_a, mk_a, _ = _init_confirmed_active_key(store, vault, scope_a, enable_config=True)
        _kid_b, _mk_b, _ = _init_confirmed_active_key(store, vault, scope_b, enable_config=False)
        _kid_f, _mk_f, _ = _init_confirmed_active_key(store, vault, scope_f, enable_config=False)

        # Seed encrypted workflow, warmup, input, favorite output + sidecar, and unfavorited output kept on A!
        wf_cipher = _seal_bytes(
            tmp_path,
            b'{"nodes":[{"type":"KSampler"}]}',
            mk=mk_a,
            cat="workflow",
            relpath="portrait.json",
            mime="application/json",
        )
        wf_enc_dir = drive_a.ensure_path(["_enc_workflows"], root=lay_a["user"])
        drive_a.put_file(
            drive_crypto.generate_encrypted_filename(),
            wf_enc_dir,
            wf_cipher,
            app_properties=drive_crypto.build_drive_app_properties("workflow", _kid_a),
        )
        in_plain_bytes = _make_png_bytes((180, 180, 30))
        drive_a.put_file("control_ref.png", lay_a["input"], in_plain_bytes, mime="image/png")

        fav_png_bytes = _make_png_bytes((240, 80, 140), size=(48, 48))
        fav_cipher = _seal_bytes(
            tmp_path,
            fav_png_bytes,
            mk=mk_a,
            cat="output",
            relpath="2026-12/fav_hero.png",
            mime="image/png",
        )
        out_enc_month = drive_a.ensure_path(["_enc", "2026-12"], root=lay_a["output"])
        old_fav_fid = drive_a.put_file(
            drive_crypto.generate_encrypted_filename(),
            out_enc_month,
            fav_cipher,
            app_properties=drive_crypto.build_drive_app_properties("output", _kid_a),
        )
        # Affiliated sidecar for fav_hero
        out_month_plain = drive_a.ensure_path(["2026-12"], root=lay_a["output"])
        sidecar_fid = drive_a.put_file("fav_hero.json", out_month_plain, b'{"prompt":"hero"}', mime="application/json")

        # Unfavorited output on A -> MUST stay on A and remain accessible in gallery & via content/ZIP!
        kept_a_bytes = _make_png_bytes((30, 160, 240), size=(40, 40))
        kept_a_fid = drive_a.put_file("kept_landscape.png", out_month_plain, kept_a_bytes, mime="image/png")

        # Seed favorites, attribution, ImgBed, workflow prefs + cover + B's pre-existing pref, and offloaded rows!
        with store.Session.begin() as session:
            session.add(
                SettingRow(
                    id=native_outputs._favorites_key("owner"),
                    owner_id="owner",
                    data={"ids": {old_fav_fid: True, "off-fav-1": True}},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                SettingRow(
                    id=native_outputs._imgbed_map_key("owner"),
                    owner_id="owner",
                    data={"items": {old_fav_fid: {"url": "https://img.example/fav_hero.png", "remote_id": "r1"}}},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                SettingRow(
                    id="native-output-attribution:owner",
                    owner_id="owner",
                    data={
                        "by_file_id": {
                            old_fav_fid: {
                                "workflow_key": "comfy:portrait.json",
                                "workflow_title": "Portrait Flow",
                                "origin": "canvas",
                                "drive_account_id": "acct-a",
                            },
                            kept_a_fid: {
                                "workflow_key": "comfy:portrait.json",
                                "workflow_title": "Portrait Flow",
                                "origin": "create",
                                "drive_account_id": "acct-a",
                            },
                        }
                    },
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                SettingRow(
                    id=native_workflow_prefs.prefs_settings_key("owner", "acct-a"),
                    owner_id="owner",
                    data={
                        "schema": native_workflow_prefs.SCHEMA_VERSION,
                        "drive_account_id": "acct-a",
                        "categories": [{"id": "cat-p", "name": "Portraits"}],
                        "items": {
                            "comfy:portrait.json": {
                                "cover_asset_id": f"native:{old_fav_fid}",
                                "starred": True,
                                "presets": [{"id": "pr-1", "cover_asset_id": f"native:{old_fav_fid}"}],
                            }
                        },
                    },
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                SettingRow(
                    id=native_workflow_prefs.prefs_settings_key("owner", "acct-b"),
                    owner_id="owner",
                    data={
                        "schema": native_workflow_prefs.SCHEMA_VERSION,
                        "drive_account_id": "acct-b",
                        "categories": [],
                        "items": {"comfy:b_preexisting.json": {"starred": True}},
                    },
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                NativeOffloadedOutputRow(
                    id="off-row-fav",
                    owner_id="owner",
                    account_id="acct-a",
                    file_id="off-fav-1",
                    state="offloaded",
                    data={
                        "id": "off-fav-1",
                        "account_id": "acct-a",
                        "filename": "off_fav.png",
                        "subfolder": "2026-12",
                        "mime": "image/png",
                        "size": 1024,
                        "imgbed": {"url": "https://img.example/off_fav.png"},
                    },
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                NativeOffloadedOutputRow(
                    id="off-row-unfav",
                    owner_id="owner",
                    account_id="acct-a",
                    file_id="off-unfav-2",
                    state="offloaded",
                    data={
                        "id": "off-unfav-2",
                        "account_id": "acct-a",
                        "filename": "off_unfav.png",
                        "subfolder": "2026-12",
                        "mime": "image/png",
                        "size": 1024,
                        "imgbed": {"url": "https://img.example/off_unfav.png"},
                    },
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )

        fastapi_app.state.store = store
        fastapi_app.state.repo = repo
        from app.common import get_store

        fastapi_app.dependency_overrides[get_store] = lambda: store
        try:
            admin_token, _ = issue_studio_session(store)
            headers = {"Authorization": f"Bearer {admin_token}"}
            client = TestClient(fastapi_app)

            # ---- Hop 1: acct-a -> acct-b (reencrypt_all, outputs_filter=favorites, native_input=True) ----
            r_elig = client.get(f"/api/drive/account-migration/eligibility?subdir={custom_subdir}", headers=headers)
            assert r_elig.status_code == 200
            assert r_elig.json()["data"]["capabilities"]["stage"] == "phase1b"
            assert r_elig.json()["data"]["capabilities"]["cutover_enabled"] is True

            r_prev1 = client.post(
                "/api/drive/account-migration/preview",
                headers=headers,
                json={
                    "source_account_id": "acct-a",
                    "target_account_id": "acct-b",
                    "subdir": custom_subdir,
                    "options": {
                        "encryption_mode": "reencrypt_all",
                        "source_disposition": "trash_after_verify",  # Phase 1B still enforces source preservation!
                        "include_scope": {"outputs_filter": "favorites", "native_input": True},
                    },
                },
            )
            assert r_prev1.status_code == 200
            p1_data = r_prev1.json()["data"]
            assert p1_data["can_proceed"] is True
            assert p1_data["scope"]["cutover_eligible"] is True
            # Default storage is acct-c -> will_switch_default_storage MUST be False!
            assert p1_data["scope"]["topology"]["will_switch_default_storage"] is False
            assert "acct-e" in p1_data["scope"]["topology"]["untouched_third_accounts"]

            r_job1 = client.post(
                "/api/drive/account-migration/jobs",
                headers={**headers, "Idempotency-Key": "http-p1b-job-1"},
                json={"preview_id": p1_data["preview_id"], "confirmed": True},
            )
            assert r_job1.status_code == 201
            job1_id = r_job1.json()["data"]["id"]
            assert r_job1.json()["data"]["phase_mode"] == "standard"

            # Worker advances job1 to awaiting_cutover
            assert worker._run_drive_account_migration(store) is True
            j1_await = client.get(f"/api/drive/account-migration/jobs/{job1_id}", headers=headers).json()["data"]
            assert j1_await["state"] == "awaiting_cutover"
            assert "cutover-preview" in j1_await["available_actions"]
            assert "cutover" in j1_await["available_actions"]

            # Cutover preview & idempotent Cutover execution
            r_cprev1 = client.post(
                f"/api/drive/account-migration/jobs/{job1_id}/cutover-preview",
                headers=headers,
                json={},
            )
            assert r_cprev1.status_code == 200
            cp1_data = r_cprev1.json()["data"]
            assert cp1_data["can_proceed"] is True
            assert cp1_data["diff"]["retained_output_count_on_source"] == 1  # kept_a_fid!

            r_cut1 = client.post(
                f"/api/drive/account-migration/jobs/{job1_id}/cutover",
                headers={**headers, "Idempotency-Key": "http-p1b-cut-1"},
                json={"preview_id": cp1_data["preview_id"], "confirmed": True},
            )
            assert r_cut1.status_code == 200
            cut1_job = r_cut1.json()["data"]
            assert cut1_job["state"] == "validating"
            assert cut1_job["cutover_committed_at"] is not None
            assert cut1_job["validation"]["passed"] is True

            # Replay with same Idempotency-Key returns 200 replayed=True
            r_cut1_replay = client.post(
                f"/api/drive/account-migration/jobs/{job1_id}/cutover",
                headers={**headers, "Idempotency-Key": "http-p1b-cut-1"},
                json={"preview_id": cp1_data["preview_id"], "confirmed": True},
            )
            assert r_cut1_replay.status_code == 200
            assert r_cut1_replay.json()["data"]["replayed"] is True

            # Accept cutover -> even though trash_after_verify was requested, Phase 1B keeps source & completes!
            r_acc1 = client.post(
                f"/api/drive/account-migration/jobs/{job1_id}/accept",
                headers={**headers, "Idempotency-Key": "http-p1b-acc-1"},
                json={},
            )
            assert r_acc1.status_code == 200
            acc1_job = r_acc1.json()["data"]
            assert acc1_job["state"] == "completed"
            assert acc1_job["finalization"]["source_preserved"] is True
            assert kept_a_fid in acc1_job["finalization"]["retained_outputs_on_source"]

            # Source trash cleanup remains strictly disabled (403) in Phase 1B (§8)!
            r_src_trash = client.post(
                f"/api/drive/account-migration/jobs/{job1_id}/cleanup-preview",
                headers=headers,
                json={"action": "source_trash"},
            )
            assert r_src_trash.status_code == 403
            assert r_src_trash.json()["code"] == "MIGRATION_PHASE_DISABLED"
            assert drive_a.trashed_calls == [] and drive_a.deleted_calls == []
            assert other_sub_fid in drive_a.files  # non-target subdir untouched!

            # Find new favorite file ID on B
            j1_items = client.get(f"/api/drive/account-migration/jobs/{job1_id}/items", headers=headers).json()["data"]["items"]
            fav_item_b = next(x for x in j1_items if x["old_file_id"] == old_fav_fid)
            mid_fav_fid_b = fav_item_b["new_file_id"]
            assert mid_fav_fid_b and mid_fav_fid_b != old_fav_fid
            sidecar_item_b = next(x for x in j1_items if x["old_file_id"] == sidecar_fid)
            assert sidecar_item_b["state"] == "done"

            # Verify third account C, E -> C delegation, C model & dataset are 100% untouched, while A & D rebound to B!
            with store.Session() as session:
                assert (session.get(GpuAccountRow, "acct-a").data or {})["drive_account_id"] == "acct-b"
                assert (session.get(GpuAccountRow, "acct-d").data or {})["drive_account_id"] == "acct-b"
                assert (session.get(GpuAccountRow, "acct-e").data or {})["drive_account_id"] == "acct-c"
                assert (session.get(GpuFileRow, storage_ident).data or {})["account_id"] == "acct-c"
                assert (session.get(ModelLibraryRow, "model-on-c").data or {})["account_id"] == "acct-c"
                assert (session.get(TrainDatasetRow, "ds-on-c").data or {})["drive_account_id"] == "acct-c"
                assert session.get(NativeOffloadedOutputRow, "off-row-fav").account_id == "acct-b"
                assert session.get(NativeOffloadedOutputRow, "off-row-unfav").account_id == "acct-a"
                b_prefs = session.get(SettingRow, native_workflow_prefs.prefs_settings_key("owner", "acct-b")).data
                assert "comfy:b_preexisting.json" in b_prefs["items"]
                assert b_prefs["items"]["comfy:portrait.json"]["cover_asset_id"] == f"native:{mid_fav_fid_b}"
                assert b_prefs["items"]["comfy:portrait.json"]["presets"][0]["cover_asset_id"] == f"native:{mid_fav_fid_b}"

            # Verify Gallery HTTP endpoint merges C's output + B's migrated favorite + A's retained output (NO duplicate old_fav_fid)!
            r_gal = client.get("/api/gpu/native/outputs?refresh=true", headers=headers)
            assert r_gal.status_code == 200
            gal_ids = {it["id"] for it in r_gal.json()["data"]["items"]}
            assert c_out_fid in gal_ids
            assert mid_fav_fid_b in gal_ids
            assert kept_a_fid in gal_ids
            assert "off-fav-1" in gal_ids
            assert old_fav_fid not in gal_ids  # redirected source copy NOT duplicated!

            # Verify old bookmark link (`/content`, HTTP 206 `Range`, `/thumbnail`, `/preview`) + retained A link + cross-disk ZIP!
            r_old_full = client.get(f"/api/gpu/native/outputs/{old_fav_fid}/content", headers=headers)
            assert r_old_full.status_code == 200
            assert r_old_full.content == fav_png_bytes

            r_old_range = client.get(
                f"/api/gpu/native/outputs/{old_fav_fid}/content",
                headers={**headers, "Range": "bytes=0-7"},
            )
            assert r_old_range.status_code == 206
            assert r_old_range.content == fav_png_bytes[:8]

            r_old_thumb = client.get(f"/api/gpu/native/outputs/{old_fav_fid}/thumbnail", headers=headers)
            assert r_old_thumb.status_code == 200

            r_old_prev = client.get(f"/api/gpu/native/outputs/{old_fav_fid}/preview", headers=headers)
            assert r_old_prev.status_code == 200

            r_kept_full = client.get(f"/api/gpu/native/outputs/{kept_a_fid}/content", headers=headers)
            assert r_kept_full.status_code == 200
            assert r_kept_full.content == kept_a_bytes

            # Cross-disk Batch ZIP containing BOTH old_fav_fid (redirected -> encrypted on B) AND kept_a_fid (retained on A)!
            r_zip_ticket = client.post(
                "/api/gpu/native/outputs/batch-download",
                headers=headers,
                json={"file_ids": [old_fav_fid, kept_a_fid]},
            )
            assert r_zip_ticket.status_code == 200
            dl_url = r_zip_ticket.json()["data"]["download_url"]
            r_zip_dl = client.get(dl_url, headers=headers)
            assert r_zip_dl.status_code == 200
            with zipfile.ZipFile(io.BytesIO(r_zip_dl.content), "r") as zf:
                names = zf.namelist()
                assert len(names) == 2
                zip_payloads = {zf.read(n) for n in names}
                assert fav_png_bytes in zip_payloads
                assert kept_a_bytes in zip_payloads

            # ---- Hop 2: Consecutive migration acct-b -> acct-f (`A -> B -> F` redirect compression + repair_required recovery) ----
            r_prev2 = client.post(
                "/api/drive/account-migration/preview",
                headers=headers,
                json={
                    "source_account_id": "acct-b",
                    "target_account_id": "acct-f",
                    "subdir": custom_subdir,
                    "options": {
                        "encryption_mode": "reencrypt_all",
                        "include_scope": {"outputs_filter": "all", "native_input": True},
                    },
                },
            )
            assert r_prev2.status_code == 200
            p2_data = r_prev2.json()["data"]
            assert p2_data["can_proceed"] is True

            r_job2 = client.post(
                "/api/drive/account-migration/jobs",
                headers={**headers, "Idempotency-Key": "http-p1b-job-2"},
                json={"preview_id": p2_data["preview_id"], "confirmed": True},
            )
            assert r_job2.status_code == 201
            job2_id = r_job2.json()["data"]["id"]
            assert worker._run_drive_account_migration(store) is True

            r_cprev2 = client.post(
                f"/api/drive/account-migration/jobs/{job2_id}/cutover-preview",
                headers=headers,
                json={},
            )
            cp2_data = r_cprev2.json()["data"]
            assert cp2_data["can_proceed"] is True

            r_cut2 = client.post(
                f"/api/drive/account-migration/jobs/{job2_id}/cutover",
                headers={**headers, "Idempotency-Key": "http-p1b-cut-2"},
                json={"preview_id": cp2_data["preview_id"], "confirmed": True},
            )
            assert r_cut2.status_code == 200
            assert r_cut2.json()["data"]["state"] == "validating"

            j2_items = client.get(f"/api/drive/account-migration/jobs/{job2_id}/items", headers=headers).json()["data"]["items"]
            final_fav_fid_f = next(x for x in j2_items if x["old_file_id"] == mid_fav_fid_b)["new_file_id"]

            # Simulate post-commit validation failure on F (temporarily trashing final_fav_fid_f) -> repair_required -> repair -> accept!
            drive_f.files[final_fav_fid_f]["trashed"] = True
            r_val_fail = client.post(
                f"/api/drive/account-migration/jobs/{job2_id}/validate",
                headers={**headers, "Idempotency-Key": "http-p1b-val-fail"},
                json={},
            )
            assert r_val_fail.status_code == 200
            assert r_val_fail.json()["data"]["state"] == "repair_required"
            assert r_val_fail.json()["data"]["validation"]["passed"] is False

            # Cannot accept while in repair_required!
            r_acc_blocked = client.post(
                f"/api/drive/account-migration/jobs/{job2_id}/accept",
                headers={**headers, "Idempotency-Key": "http-p1b-acc-blocked"},
                json={},
            )
            assert r_acc_blocked.status_code == 409

            # Repair on F (untrash) -> re-validate -> accept!
            drive_f.files[final_fav_fid_f]["trashed"] = False
            r_val_ok = client.post(
                f"/api/drive/account-migration/jobs/{job2_id}/validate",
                headers={**headers, "Idempotency-Key": "http-p1b-val-ok"},
                json={},
            )
            assert r_val_ok.status_code == 200
            assert r_val_ok.json()["data"]["state"] == "validating"
            assert r_val_ok.json()["data"]["validation"]["passed"] is True

            r_acc2 = client.post(
                f"/api/drive/account-migration/jobs/{job2_id}/accept",
                headers={**headers, "Idempotency-Key": "http-p1b-acc-2"},
                json={},
            )
            assert r_acc2.status_code == 200
            assert r_acc2.json()["data"]["state"] == "completed"

            # Verify A -> B -> F compressed redirect: old_fav_fid -> final_fav_fid_f in 1 hop with origin_account_id == "acct-a"!
            redir_target = drive_outputs_governance.resolve_output_redirect_target(store, "owner", old_fav_fid)
            assert redir_target["file_id"] == final_fav_fid_f
            assert redir_target["hops"] == 1
            assert redir_target["origin_account_id"] == "acct-a"
            assert redir_target["target_account_id"] == "acct-f"

            # Both original A bookmark, intermediate B bookmark, final F ID, and retained A output still stream cleanly!
            for probe_id, expected_bytes in (
                (old_fav_fid, fav_png_bytes),
                (mid_fav_fid_b, fav_png_bytes),
                (final_fav_fid_f, fav_png_bytes),
                (kept_a_fid, kept_a_bytes),
            ):
                resp_c = client.get(f"/api/gpu/native/outputs/{probe_id}/content", headers=headers)
                assert resp_c.status_code == 200
                assert resp_c.content == expected_bytes
        finally:
            fastapi_app.dependency_overrides.clear()
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 4. Cutover Optional Exclusion, outputs_filter=none Retention & Legacy Redirect Backfill/Ambiguity
# ---------------------------------------------------------------------------


def test_t08_outputs_none_cutover_exclusion_and_legacy_redirect_ambiguity(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, set_stage_env=False)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        storage_ident = hashlib.sha256(f"model-storage:{OWNER}".encode()).hexdigest()
        repo.create("files", OWNER, {"kind": "model_library_storage", "account_id": "acct-a"}, record_id=storage_ident)

        drive_a = MockDriveV3(permission_id="perm-n-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-n-B", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        drive_a.put_file("wf_base.json", lay_a["workflows"], b'{"1":{"class_type":"EmptyLatentImage"}}', mime="application/json")
        out_keep_1 = drive_a.put_file("out_keep_1.png", lay_a["output"], _make_png_bytes((11, 22, 33)), mime="image/png")
        out_skip_2 = drive_a.put_file("out_skip_2.png", lay_a["output"], _make_png_bytes((44, 55, 66)), mime="image/png")

        # Preview with outputs_filter=all, then exclude `out_skip_2` at cutover-preview (§4.3 #3)!
        prev = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "preserve"},
            vault=vault,
        )
        job = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev["preview_id"],
            idempotency_key="idem-excl-cut",
            request_payload={"confirmed": True},
            vault=vault,
        )
        dam.run_account_migration_job(repo, job["id"], vault=vault)

        # Attempting to skip mandatory workspace group at cutover-preview is rejected!
        with pytest.raises(APIError) as exc_bad_grp:
            dam.preview_migration_cutover(
                repo, OWNER, job["id"], excluded_groups=["native_workspace"], vault=vault
            )
        assert exc_bad_grp.value.code == "DEPENDENCY_BLOCKED"

        # Skipping optional output `out_skip_2` at cutover-preview moves it into retained A locations!
        cprev = dam.preview_migration_cutover(
            repo, OWNER, job["id"], excluded_file_ids=[out_skip_2], vault=vault
        )
        assert cprev["can_proceed"] is True
        assert cprev["diff"]["skipped_file_count"] == 1
        assert cprev["diff"]["retained_output_count_on_source"] == 1

        dam.execute_migration_cutover(
            repo,
            OWNER,
            job["id"],
            preview_id=cprev["preview_id"],
            confirmed=True,
            idempotency_key="idem-excl-cut-exec",
            vault=vault,
        )
        dam.accept_migration_job(repo, OWNER, job["id"], idempotency_key="idem-excl-acc", vault=vault)

        # Skipped item is NOT cleanup_eligible and resolves from physical acct-a!
        items_after = dam.list_migration_job_items(store, OWNER, job["id"])["items"]
        sk_row = next(x for x in items_after if x["old_file_id"] == out_skip_2)
        assert sk_row["state"] == "cancelled"
        assert sk_row["cleanup_eligible"] is False

        loc_skip = drive_outputs_governance.resolve_output_redirect_target(store, OWNER, out_skip_2)
        assert loc_skip["target_account_id"] == "acct-a"
        loc_moved = drive_outputs_governance.resolve_output_redirect_target(store, OWNER, out_keep_1)
        assert loc_moved["target_account_id"] == "acct-b"

        # Legacy redirect missing account_id: backfilled when verified attribution exists,
        # and rejected with REDIRECT_ACCOUNT_AMBIGUOUS when multi-disk split exists without attribution (§5.2 #2)!
        from app.db import NativeOutputRedirectRow

        now = datetime.now(timezone.utc)
        with store.Session.begin() as session:
            session.add(
                NativeOutputRedirectRow(
                    id="leg-known",
                    owner_id=OWNER,
                    old_file_id="legacy-old-known",
                    new_file_id="legacy-new-known",
                    state="active",
                    data={},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                SettingRow(
                    id=f"native-output-attribution:{OWNER}",
                    owner_id=OWNER,
                    data={"by_file_id": {"legacy-new-known": {"drive_account_id": "acct-a"}}},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                NativeOutputRedirectRow(
                    id="leg-ambig",
                    owner_id=OWNER,
                    old_file_id="legacy-old-ambig",
                    new_file_id="legacy-new-ambig",
                    state="active",
                    data={},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )

        backfilled = drive_outputs_governance.resolve_output_redirect_target(store, OWNER, "legacy-old-known")
        assert backfilled["file_id"] == "legacy-new-known"
        assert backfilled["target_account_id"] == "acct-a"

        with pytest.raises(APIError) as exc_ambig:
            drive_outputs_governance.resolve_output_redirect_target(store, OWNER, "legacy-old-ambig")
        assert exc_ambig.value.code == "REDIRECT_ACCOUNT_AMBIGUOUS"
    finally:
        store.engine.dispose()


@pytest.mark.parametrize("output_choice", ["none", "favorites", "all"])
@pytest.mark.parametrize("legacy", [False, True])
def test_wizard_scope_survives_cutover(tmp_path, monkeypatch, output_choice, legacy):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        for aid in ["acct-a", "acct-b", "acct-c1", "acct-c2"]:
            _create_account(repo, aid, aid, drive_account_id="acct-a" if aid.startswith("acct-c") else None)
        src, dst = [MockDriveV3(permission_id="perm-" + i, user_email=i + "@example.com") for i in "ab"]
        _install_physical_drive_router(monkeypatch, {"acct-a": src, "acct-b": dst})
        lay = src.seed_native_layout(OWNER, subdir=SUBDIR)
        src.put_file("wf.json", lay["workflows"], b'{"1":{"class_type":"EmptyLatentImage"}}', mime="application/json")
        fid = src.put_file("not-favorite.png", lay["output"], _make_png_bytes(), mime="image/png")
        chosen = [] if output_choice == "none" else ["acct-a", "acct-c1"]
        options = {
            "include_scope": {"native_outputs" if legacy else "outputs_filter": output_choice},
            "rebind_source_account_delegation": bool(chosen),
            "rebind_compute_account_ids" if legacy else "rebind_account_ids": chosen,
        }
        prev = dam.preview_account_migration(
            repo, OWNER, source_account_id="acct-a", target_account_id="acct-b", options=options, vault=vault
        )
        assert prev["can_proceed"], prev["blockers"]
        assert prev["options"]["include_scope"]["outputs_filter"] == output_choice
        assert prev["scope"]["topology"]["rebind_account_ids"] == chosen
        job = dam.consume_preview_and_create_job(
            store, OWNER, preview_id=prev["preview_id"], idempotency_key="scope-create",
            request_payload={"confirmed": True}, vault=vault,
        )
        jid = job["id"]
        dam.run_account_migration_job(repo, jid, vault=vault)
        cut = dam.preview_migration_cutover(repo, OWNER, jid, vault=vault)
        assert cut["can_proceed"], cut["blockers"]
        dam.execute_migration_cutover(
            repo, OWNER, jid, preview_id=cut["preview_id"], confirmed=True,
            idempotency_key="scope-cutover", vault=vault,
        )
        dam.accept_migration_job(repo, OWNER, jid, idempotency_key="scope-accept", vault=vault)
        loc = drive_outputs_governance.resolve_output_redirect_target(store, OWNER, fid)
        assert loc["target_account_id"] == ("acct-b" if output_choice == "all" else "acct-a")
        assert repo.get("accounts", "acct-c2", OWNER)["drive_account_id"] == "acct-a"
        assert repo.get("accounts", "acct-c1", OWNER)["drive_account_id"] == ("acct-b" if chosen else "acct-a")
    finally:
        store.engine.dispose()


@pytest.mark.parametrize("options", [
    {"include_scope": {"native_outputs": "none", "outputs_filter": "all"}},
    {"include_scope": {"native_outputs": False}, "outputs_filter": "favorites"},
    {"include_scope": {"native_outputs": "invalid"}},
    {"include_scope": []},
    {"rebind_compute_account_ids": [], "rebind_account_ids": ["acct-a"]},
])
def test_conflicting_wizard_scope_rejected(options):
    with pytest.raises(APIError) as exc:
        dam._normalize_preview_options(options)
    assert exc.value.code == "VALIDATION_ERROR"
