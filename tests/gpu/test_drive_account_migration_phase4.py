"""Phase 4 tests for Google Drive cross-account migration (Source Trash Cleanup, Crash/Timeout
Reconciliation, Scoped Permanent Delete, Independent Release Toggle, and T12 Fault Injection).

Covers ``docs/specs/GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md`` (§2.4, §6.2, §6.4, §7.2, §8, T12):
- Default stage ``phase4`` (``source_trash_enabled=True``, ``permanent_delete_enabled=True``) and
  independent toggle ``DRIVE_MIGRATION_SOURCE_CLEANUP_ENABLED=0`` closing source cleanup/delete on
  both service & HTTP layers without affecting ``keep`` migration or ``colab_cpu``.
- Abandoning source cleanup from ``validating`` or ``awaiting_cleanup`` via ``POST /jobs/{id}/accept``
  (``abandon_source_cleanup=True``) -> transitions to ``completed`` and blocks ``source_trash``.
- T12 Fault Injection 1 — Target B modified / trashed after acceptance:
  - Retains Source A file when its corresponding Target B copy was modified/overwritten or trashed
    after ``accept`` (both before ``source_trash`` and before ``trash_delete``).
- T12 Fault Injection 2 — Lost trash response, crash lease expiry, HTTP 404 non-deletion & reconciliation:
  - Lost HTTP response after ``PATCH {'trashed': True}`` -> ``uncertain_reconcile``; does NOT expand
    candidates, does NOT re-trash uncertain items, and blocks ``trash_delete`` until reconciled.
  - ``reconcile_source_trash_cleanup`` promotes ONLY items carrying our exact ``appProperties['cgs_mig_trash']``
    receipt without extra version jumps; externally-trashed items without receipt and ``404`` items are
    STRICTLY excluded from permanent deletion!
  - Stale ``trashing_source`` lease reclamation transitions ``trash_intent`` -> ``uncertain_reconcile``
    and releases owner guard.
- T12 Fault Injection 3 — User restores file on Drive A and manually re-trashes it:
  - ``trash_delete`` preview & execution detect version/receipt mismatch and refuse to reuse old
    migration trash authorization.
- T12 Fault Injection 4 — Replay permanent delete request, recent reauth enforcement, unrelated trash
  preservation, and per-ID 6-bucket final report (``trashed``, ``still_using_quota``, ``permanently_deleted``,
  ``retained``, ``restricted``, ``unknown``).
"""

from __future__ import annotations

import hashlib
import io
import time
import uuid
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from app.common import get_store
from app.config import settings as app_settings
from app.db import (
    DriveAccountMigrationGuardRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    Store,
    utcnow,
)
from app.errors import APIError
from app.gpu import (
    drive_account_migration as dam,
)
from app.gpu import (
    drive_crypto,
    drive_encryption_config,
    drive_storage_governance,
    drive_usage,
    native_outputs,
    native_workspace_cache,
)
from app.gpu.drive import DriveStorage
from app.gpu.drive_account_migration_jobs_db import reclaim_stale_account_migration_jobs
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.google import GoogleService
from app.gpu.repository import Repository
from app.main import app as fastapi_app
from app.security import encrypt_secret
from app.studio_sessions import issue_studio_session
from fastapi.testclient import TestClient
from PIL import Image

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner"
SUBDIR = "native-comfy-p4-canary"


def _make_png_bytes(color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    img = Image.new("RGB", (32, 32), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _setup_env(tmp_path: Path, monkeypatch) -> tuple[Store, Repository, DriveVaultStore]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(app_settings, "data_dir", data_dir)
    monkeypatch.setattr(app_settings, "drive_vault_dir", None)
    monkeypatch.delenv("DRIVE_ACCOUNT_MIGRATION_STAGE", raising=False)
    monkeypatch.delenv("DRIVE_MIGRATION_SOURCE_CLEANUP_ENABLED", raising=False)
    monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", SUBDIR)
    drive_usage.invalidate_drive_usage_cache()
    native_outputs.invalidate_native_outputs_cache()
    native_workspace_cache.invalidate_workspace_cache()

    store = Store(f"sqlite:///{tmp_path / 'mig_phase4.db'}")
    repo = Repository(store)
    vault = DriveVaultStore(data_dir=data_dir)
    return store, repo, vault


def _create_account(repo: Repository, account_id: str, alias: str, *, owner_id: str = OWNER) -> None:
    repo.create(
        "accounts",
        owner_id,
        {
            "account_id": account_id,
            "alias": alias,
            "enabled": True,
            "archived": False,
            "allow_allocation": True,
            "drive_auth_state": "healthy",
            "drive_connected": True,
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
            "client_id": f"drive-cid-{account_id}",
            "encrypted_client_secret": encrypt_secret("drive-sec"),
            "encrypted_refresh_token": encrypt_secret(f"rt-{account_id}"),
            "encrypted_access_token": encrypt_secret(f"tok-{account_id}"),
            "expires_at": int(time.time()) + 2400,
            "scope": "https://www.googleapis.com/auth/drive.file",
            "auth_state": "healthy",
            "revoked": False,
        },
        record_id=f"cred-drive-{account_id}",
    )


def _init_confirmed_active_key(
    store: Store,
    vault: DriveVaultStore,
    scope: VaultScope,
    *,
    enable_config: bool = True,
) -> tuple[str, bytes]:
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
                "input_sync_policy": "encrypted",
                "policy_version": 1,
                "active_key_id": kid,
                "vault_initialized": True,
                "ever_enabled": True,
            },
        )
    return kid, mk


def _install_physical_drive_router(monkeypatch, mapping: dict[str, MockDriveV3]) -> None:
    orig_for_physical = DriveStorage.for_physical_account.__func__
    orig_init = DriveStorage.__init__
    for acct_id, mdrv in mapping.items():
        if not mdrv.valid_access_tokens:
            mdrv.valid_access_tokens.add(f"tok-{acct_id}")

    def _mock_for_physical(cls, r, oid, acct_id, **kwargs):
        if kwargs.get("client") is not None:
            return orig_for_physical(cls, r, oid, acct_id, **kwargs)
        mock_drv = mapping.get(str(acct_id))
        if mock_drv is None:
            raise AssertionError(f"unexpected physical account {acct_id}")
        cli = mock_drv.httpx_client()

        class _MockPhysGoogle(GoogleService):
            def access_token(self, purpose: str = "drive", **kw):
                if mock_drv.valid_access_tokens:
                    return sorted(mock_drv.valid_access_tokens)[0]
                return f"tok-{acct_id}"

        return orig_for_physical(
            cls,
            r,
            oid,
            acct_id,
            client=cli,
            google=_MockPhysGoogle(r, oid, account_id=str(acct_id), client=cli, strict_physical=True),
        )

    def _patched_init(self, job, store, *args, **kwargs):
        orig_init(self, job, store, *args, **kwargs)
        if kwargs.get("client") is None and self.account_id in mapping:
            mock_drv = mapping[self.account_id]
            if getattr(self, "_owns_client", False):
                self.client.close()
            self.client = mock_drv.httpx_client()
            self._owns_client = True
            acct_id = self.account_id

            class _MockDelegGoogle(GoogleService):
                def access_token(self, purpose: str = "drive", **kw):
                    if mock_drv.valid_access_tokens:
                        return sorted(mock_drv.valid_access_tokens)[0]
                    return f"tok-{acct_id}"

            self.google = _MockDelegGoogle(store, self.owner_id, account_id=acct_id, client=self.client)

    monkeypatch.setattr(DriveStorage, "for_physical_account", classmethod(_mock_for_physical))
    monkeypatch.setattr(DriveStorage, "__init__", _patched_init)


# ---------------------------------------------------------------------------
# 1. Phase 4 Default Stage, Independent Cleanup Toggle & Abandon Source Cleanup
# ---------------------------------------------------------------------------


def test_phase4_default_stage_independent_toggle_and_abandon_cleanup(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        caps = dam.get_migration_capabilities()
        assert caps["stage"] == "phase4"
        assert caps["source_trash_enabled"] is True
        assert caps["permanent_delete_enabled"] is True

        # Independent toggle closes source_trash & permanent_delete while keeping local/colab_cpu untouched
        monkeypatch.setenv("DRIVE_MIGRATION_SOURCE_CLEANUP_ENABLED", "0")
        caps_toggled = dam.get_migration_capabilities()
        assert caps_toggled["stage"] == "phase4"
        assert caps_toggled["cutover_enabled"] is True
        assert caps_toggled["source_trash_enabled"] is False
        assert caps_toggled["permanent_delete_enabled"] is False
        monkeypatch.delenv("DRIVE_MIGRATION_SOURCE_CLEANUP_ENABLED", raising=False)

        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        repo.create(
            "files",
            OWNER,
            {"kind": "model_library_storage", "account_id": "acct-a"},
            record_id=hashlib.sha256(f"model-storage:{OWNER}".encode()).hexdigest(),
        )

        drive_a = MockDriveV3(permission_id="perm-p4-a", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-p4-b", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        wf_fid = drive_a.put_file("wf.json", lay_a["workflows"], b'{"nodes":[]}', mime="application/json")

        prev = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "preserve", "source_disposition": "trash_after_verify"},
        )
        assert prev["can_proceed"] is True
        job = dam.consume_preview_and_create_job(
            store, OWNER, preview_id=prev["preview_id"], idempotency_key="p4-ab-create", request_payload={"confirmed": True}
        )
        ran = dam.run_account_migration_job(repo, job["id"], vault=vault)
        assert ran["state"] == "awaiting_cutover"

        cprev = dam.preview_migration_cutover(repo, OWNER, job["id"], vault=vault)
        dam.execute_migration_cutover(
            repo, OWNER, job["id"], preview_id=cprev["preview_id"], confirmed=True, idempotency_key="p4-ab-cut", vault=vault
        )

        # Accept without abandoning enters awaiting_cleanup in Phase 4!
        accepted = dam.accept_migration_job(repo, OWNER, job["id"], idempotency_key="p4-ab-acc1", vault=vault)
        assert accepted["state"] == "awaiting_cleanup"
        assert "cleanup-preview" in accepted["available_actions"]
        assert "accept" in accepted["available_actions"]

        # User then chooses to abandon source cleanup -> transitions to completed & keeps source!
        abandoned = dam.accept_migration_job(
            repo,
            OWNER,
            job["id"],
            idempotency_key="p4-ab-acc2",
            abandon_source_cleanup=True,
            vault=vault,
        )
        assert abandoned["state"] == "completed"
        assert abandoned["finalization"]["source_disposition_effective"] == "keep"
        assert drive_a.files[wf_fid]["trashed"] is False

        with pytest.raises(APIError) as exc_keep:
            dam.preview_migration_cleanup(repo, OWNER, job["id"], action="source_trash")
        assert exc_keep.value.code == "SOURCE_DISPOSITION_KEEP"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 2. T12 Comprehensive Fault Injection: Target B Modified, Lost Response,
#    404 Non-Deletion, Stale Lease Reclaim, Restore+Retrash & Replay Delete
# ---------------------------------------------------------------------------


def test_t12_target_modified_lost_response_restore_retrash_replay_delete_and_report(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    monkeypatch.setattr(app_settings, "studio_password", "secret-pass-p4")
    monkeypatch.setattr(app_settings, "session_secret", "test-session-secret-mig-p4")
    monkeypatch.setattr(app_settings, "studio_api_token", "static-tok-p4")
    monkeypatch.setattr(app_settings, "oidc_enabled", False)
    monkeypatch.setattr(app_settings, "drive_encryption_reauth_max_age_seconds", 300)

    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        repo.create(
            "files",
            OWNER,
            {"kind": "model_library_storage", "account_id": "acct-a"},
            record_id=hashlib.sha256(f"model-storage:{OWNER}".encode()).hexdigest(),
        )

        src_scope = VaultScope(OWNER, "acct-a", SUBDIR)
        dst_scope = VaultScope(OWNER, "acct-b", SUBDIR)
        src_kid, src_mk = _init_confirmed_active_key(store, vault, src_scope, enable_config=True)
        _dst_kid, _dst_mk = _init_confirmed_active_key(store, vault, dst_scope, enable_config=True)

        drive_a = MockDriveV3(permission_id="perm-t12-a", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-t12-b", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        lay_b = drive_b.seed_native_layout(OWNER, subdir=SUBDIR)

        # Unrelated active sentinels & unrelated historical trash on BOTH A and B (§8.2, T12)
        a_sentinel = drive_a.put_file("sentinel_a.txt", "root", b"DO_NOT_TOUCH_A")
        b_sentinel = drive_b.put_file("sentinel_b.txt", "root", b"DO_NOT_TOUCH_B")
        a_unrelated_trash = drive_a.put_file(
            "unrelated_old_a.png", lay_a["output"], b"UNRELATED_TRASH_A", trashed=True, explicitly_trashed=True
        )
        b_unrelated_trash = drive_b.put_file(
            "unrelated_old_b.png", lay_b["output"], b"UNRELATED_TRASH_B", trashed=True, explicitly_trashed=True
        )

        # Seed 1 encrypted workflow + 5 encrypted outputs on Source A:
        # - out_ok: normal clean trash -> permanent delete -> replay test
        # - out_b_mod: Target B copy modified AFTER acceptance -> MUST retain on Source A!
        # - out_lost_resp: PATCH succeeds on A, then HTTP response lost -> uncertain_reconcile -> reconciled!
        # - out_404: disappears (404) before trash -> unknown_404 -> NEVER assumed deleted, excluded from permanent delete!
        # - out_retrash: trashed by job, then user restores & manually re-trashes on A -> rejected by trash_delete!
        enc_wf_dir = drive_a.ensure_path(["user", "default", "workflows", "_enc"], root=lay_a["native_subdir"])
        wf_ct = drive_crypto.encrypt_bytes(
            b'{"last_node_id":1,"nodes":[]}',
            mk=src_mk,
            cat="workflow",
            relpath="t12_wf.json",
            mime="application/json",
        )
        wf_fid_a = drive_a.put_file(
            f"{uuid.uuid4()}.cgsenc",
            enc_wf_dir,
            wf_ct,
            mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
            app_properties=drive_crypto.build_drive_app_properties("workflow", src_kid),
        )

        enc_out_dir = drive_a.ensure_path(["output", "_enc", "2026-12"], root=lay_a["native_subdir"])
        out_fids: dict[str, str] = {}
        for idx, key_name in enumerate(["out_ok", "out_b_mod", "out_lost_resp", "out_404", "out_retrash"], start=1):
            ct = drive_crypto.encrypt_bytes(
                _make_png_bytes((20 * idx, 40, 90)),
                mk=src_mk,
                cat="output",
                relpath=f"2026-12/{key_name}.png",
                mime="image/png",
            )
            out_fids[key_name] = drive_a.put_file(
                f"{uuid.uuid4()}.cgsenc",
                enc_out_dir,
                ct,
                mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
                app_properties=drive_crypto.build_drive_app_properties("output", src_kid),
            )

        # Run full reencrypt_all migration + cutover + accept (with trash_after_verify)
        prev = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "reencrypt_all", "source_disposition": "trash_after_verify"},
            vault=vault,
        )
        assert prev["can_proceed"] is True
        job = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev["preview_id"],
            idempotency_key="t12-create",
            request_payload={"confirmed": True, "confirm_key_import": True},
            vault=vault,
        )
        ran = dam.run_account_migration_job(repo, job["id"], vault=vault)
        assert ran["state"] == "awaiting_cutover"

        cprev = dam.preview_migration_cutover(repo, OWNER, job["id"], vault=vault)
        dam.execute_migration_cutover(
            repo,
            OWNER,
            job["id"],
            preview_id=cprev["preview_id"],
            confirmed=True,
            idempotency_key="t12-cutover",
            vault=vault,
        )
        accepted = dam.accept_migration_job(repo, OWNER, job["id"], idempotency_key="t12-accept", vault=vault)
        assert accepted["state"] == "awaiting_cleanup"
        # Verify A was rebound to B, yet physical cleanup will strictly access physical A!
        assert repo.get("accounts", "acct-a", OWNER)["drive_account_id"] == "acct-b"

        items_map = {
            it["old_file_id"]: it
            for it in dam.list_migration_job_items(store, OWNER, job["id"], limit=50)["items"]
        }

        # ---- Inject 1: Modify Target B's copy of out_b_mod AFTER acceptance ----
        b_mod_new_fid = items_map[out_fids["out_b_mod"]]["new_file_id"]
        assert b_mod_new_fid is not None
        drive_b.content[b_mod_new_fid] = b"TAMPERED_AFTER_ACCEPT"
        drive_b.files[b_mod_new_fid]["size"] = str(len(b"TAMPERED_AFTER_ACCEPT"))
        drive_b.files[b_mod_new_fid]["sha256Checksum"] = hashlib.sha256(b"TAMPERED_AFTER_ACCEPT").hexdigest()
        drive_b.files[b_mod_new_fid]["version"] = "99"

        # Preview source_trash: out_b_mod MUST be excluded & retained on Source A!
        cprev_src = dam.preview_migration_cleanup(repo, OWNER, job["id"], action="source_trash", vault=vault)
        eligible_old_ids = {e["old_file_id"] for e in cprev_src["eligible_items"]}
        assert out_fids["out_b_mod"] not in eligible_old_ids
        assert any(
            r["old_file_id"] == out_fids["out_b_mod"] and "target_modified" in str(r.get("reason"))
            for r in cprev_src["retained_items"]
        )
        assert out_fids["out_ok"] in eligible_old_ids
        assert out_fids["out_lost_resp"] in eligible_old_ids
        assert out_fids["out_404"] in eligible_old_ids
        assert out_fids["out_retrash"] in eligible_old_ids
        assert wf_fid_a in eligible_old_ids

        # ---- Inject 2: out_404 vanishes (404) right before execute, AND out_lost_resp loses HTTP response AFTER PATCH ----
        del drive_a.files[out_fids["out_404"]]
        drive_a.content.pop(out_fids["out_404"], None)

        def _fault_after_patch(stage: str, ctx: dict):
            if stage == "after_source_trash_patch" and ctx.get("old_file_id") == out_fids["out_lost_resp"]:
                raise httpx.ReadTimeout("Simulated lost HTTP response after Drive trashed file")

        exec_res = dam.execute_migration_cleanup(
            repo,
            OWNER,
            job["id"],
            preview_id=cprev_src["preview_id"],
            confirmed=True,
            idempotency_key="t12-src-trash-1",
            action="source_trash",
            vault=vault,
            fault_hook=_fault_after_patch,
        )
        assert exec_res["job_state"] == "completed_with_errors"
        assert set(exec_res["trashed_file_ids"]) == {wf_fid_a, out_fids["out_ok"], out_fids["out_retrash"]}
        # out_b_mod untouched on A!
        assert drive_a.files[out_fids["out_b_mod"]]["trashed"] is False
        # out_lost_resp WAS trashed on Drive A, but local state is uncertain_reconcile!
        assert drive_a.files[out_fids["out_lost_resp"]]["trashed"] is True
        uncertain_fids = {u["old_file_id"] for u in exec_res["uncertain_items"]}
        assert uncertain_fids == {out_fids["out_lost_resp"], out_fids["out_404"]}

        # While uncertain_reconcile:
        # 1) New source_trash preview MUST NOT clean uncertain items or expand candidates!
        cprev_after_err = dam.preview_migration_cleanup(repo, OWNER, job["id"], action="source_trash", vault=vault)
        assert cprev_after_err["eligible_count"] == 0
        assert {u["old_file_id"] for u in cprev_after_err["unknown_items"]} == {
            out_fids["out_lost_resp"],
            out_fids["out_404"],
        }
        # 2) Permanent delete MUST REJECT uncertain & 404 items!
        for blocked_fid in (out_fids["out_lost_resp"], out_fids["out_404"], out_fids["out_b_mod"], a_unrelated_trash):
            with pytest.raises(APIError) as exc_blk:
                drive_storage_governance.preview_cleanup(
                    repo,
                    OWNER,
                    account_id="acct-a",
                    action="trash_delete",
                    delete_mode="permanent",
                    params={"file_ids": [blocked_fid]},
                    migration_job_id=job["id"],
                )
            assert exc_blk.value.code == "TRASH_SCOPE_RESTRICTED"

        # ---- Reconcile uncertain items: out_lost_resp (has receipt) -> source_trashed; out_404 -> stays unknown_404! ----
        rec_res = dam.reconcile_source_trash_cleanup(repo, OWNER, job["id"])
        assert rec_res["reconciled_trashed"] == [out_fids["out_lost_resp"]]
        assert rec_res["still_unknown"] == [out_fids["out_404"]]
        # 404 is STILL strictly barred from permanent delete!
        with pytest.raises(APIError) as exc_404:
            drive_storage_governance.preview_cleanup(
                repo,
                OWNER,
                account_id="acct-a",
                action="trash_delete",
                delete_mode="permanent",
                params={"file_ids": [out_fids["out_404"]]},
                migration_job_id=job["id"],
            )
        assert exc_404.value.code == "TRASH_SCOPE_RESTRICTED"

        # ---- Inject 3: User restores out_retrash on Drive A and manually re-trashes it ----
        src_phys = drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a")
        r_untrash = src_phys._request(
            "PATCH",
            f"{src_phys.base_url}/files/{out_fids['out_retrash']}",
            json_body={"trashed": False},
            retryable=False,
        )
        assert r_untrash.status_code == 200
        r_retrash = src_phys._request(
            "PATCH",
            f"{src_phys.base_url}/files/{out_fids['out_retrash']}",
            json_body={"trashed": True},
            retryable=False,
        )
        assert r_retrash.status_code == 200

        # Permanent delete MUST reject out_retrash because version bumped on restore+retrash!
        with pytest.raises(APIError) as exc_retrash:
            drive_storage_governance.preview_cleanup(
                repo,
                OWNER,
                account_id="acct-a",
                action="trash_delete",
                delete_mode="permanent",
                params={"file_ids": [out_fids["out_retrash"]]},
                migration_job_id=job["id"],
            )
        assert exc_retrash.value.code == "TRASH_SCOPE_RESTRICTED"
        assert "版本" in exc_retrash.value.message

        # Also if Target B's copy of wf_fid_a becomes trashed on B BEFORE permanent delete, wf_fid_a is protected!
        wf_new_fid_b = items_map[wf_fid_a]["new_file_id"]
        drive_b.files[wf_new_fid_b]["trashed"] = True
        with pytest.raises(APIError) as exc_b_unsafe:
            drive_storage_governance.preview_cleanup(
                repo,
                OWNER,
                account_id="acct-a",
                action="trash_delete",
                delete_mode="permanent",
                params={"file_ids": [wf_fid_a]},
                migration_job_id=job["id"],
            )
        assert exc_b_unsafe.value.code == "TRASH_SCOPE_RESTRICTED"
        assert "目标盘 B" in exc_b_unsafe.value.message
        drive_b.files[wf_new_fid_b]["trashed"] = False

        # ---- Inject 4: HTTP End-to-End Permanent Delete, Reauth Gate, Idempotent Replay & Final Per-ID Report ----
        fastapi_app.state.store = store
        fastapi_app.state.repo = repo
        fastapi_app.dependency_overrides[get_store] = lambda: store
        try:
            fresh_token, _ = issue_studio_session(store)
            stale_token, _ = issue_studio_session(store, reauth_at=int(time.time()) - 3600)
            h_fresh = {"Authorization": f"Bearer {fresh_token}"}
            h_stale = {"Authorization": f"Bearer {stale_token}"}
            client = TestClient(fastapi_app)

            # Preview permanent delete of [out_ok, out_lost_resp] via HTTP
            r_pd_prev = client.post(
                "/api/gpu/storage/drive/cleanup/preview",
                headers=h_fresh,
                json={
                    "account_id": "acct-a",
                    "action": "trash_delete",
                    "delete_mode": "permanent",
                    "physical_account": True,
                    "migration_job_id": job["id"],
                    "params": {"file_ids": [out_fids["out_ok"], out_fids["out_lost_resp"]]},
                },
            )
            assert r_pd_prev.status_code == 200, r_pd_prev.text
            pd_prev_data = r_pd_prev.json()["data"]
            assert pd_prev_data["item_count"] == 2
            pd_prev_id = pd_prev_data["preview_id"]

            # Stale reauth MUST be rejected on migration-scoped permanent delete execute!
            r_pd_stale = client.post(
                "/api/gpu/storage/drive/cleanup/execute",
                headers={**h_stale, "Idempotency-Key": "t12-pd-exec-1"},
                json={"preview_id": pd_prev_id, "confirmed": True},
            )
            assert r_pd_stale.status_code in {401, 403}

            # Fresh reauth executes permanent delete on physical A!
            del_calls_before = list(drive_a.deleted_calls)
            execute_body = {
                "preview_id": pd_prev_id,
                "confirmed": True,
                "migration_job_id": job["id"],
                "account_id": "acct-a",
                "selected_file_ids": [out_fids["out_lost_resp"], out_fids["out_ok"]],
            }
            for invalid in (
                {"preview_id": pd_prev_id, "confirmed": True},
                {**execute_body, "migration_job_id": "another-job"},
                {**execute_body, "account_id": "acct-b"},
                {**execute_body, "selected_file_ids": [out_fids["out_ok"]]},
            ):
                refused = client.post(
                    "/api/gpu/storage/drive/cleanup/execute",
                    headers={**h_fresh, "Idempotency-Key": "t12-pd-exec-1"},
                    json=invalid,
                )
                assert refused.status_code == 409
                assert refused.json()["error"]["code"] == "TRASH_SCOPE_RESTRICTED"
                assert drive_a.deleted_calls == del_calls_before

            r_pd_exec = client.post(
                "/api/gpu/storage/drive/cleanup/execute",
                headers={**h_fresh, "Idempotency-Key": "t12-pd-exec-1"},
                json=execute_body,
            )
            assert r_pd_exec.status_code == 200, r_pd_exec.text
            pd_job = r_pd_exec.json()["data"]
            assert pd_job["succeeded_count"] == 2
            assert out_fids["out_ok"] not in drive_a.files
            assert out_fids["out_lost_resp"] not in drive_a.files
            del_calls_after_first = list(drive_a.deleted_calls)
            assert len(del_calls_after_first) == len(del_calls_before) + 2

            # Replay 1: exact same Idempotency-Key -> 200 cached result, ZERO new Drive DELETEs!
            r_pd_replay_same = client.post(
                "/api/gpu/storage/drive/cleanup/execute",
                headers={**h_fresh, "Idempotency-Key": "t12-pd-exec-1"},
                json=execute_body,
            )
            assert r_pd_replay_same.status_code == 200
            assert drive_a.deleted_calls == del_calls_after_first

            # Replay 2: different Idempotency-Key on consumed preview -> 409 PREVIEW_ALREADY_CONSUMED, ZERO new DELETEs!
            r_pd_replay_new_idem = client.post(
                "/api/gpu/storage/drive/cleanup/execute",
                headers={**h_fresh, "Idempotency-Key": "t12-pd-exec-2"},
                json=execute_body,
            )
            assert r_pd_replay_new_idem.status_code == 409
            assert r_pd_replay_new_idem.json()["error"]["code"] == "PREVIEW_ALREADY_CONSUMED"
            assert drive_a.deleted_calls == del_calls_after_first

            # Replay 3: fresh preview for already-permanently-deleted IDs -> 409 TRASH_SCOPE_RESTRICTED, ZERO new DELETEs!
            r_pd_reprev = client.post(
                "/api/gpu/storage/drive/cleanup/preview",
                headers=h_fresh,
                json={
                    "account_id": "acct-a",
                    "action": "trash_delete",
                    "delete_mode": "permanent",
                    "physical_account": True,
                    "migration_job_id": job["id"],
                    "params": {"file_ids": [out_fids["out_ok"]]},
                },
            )
            assert r_pd_reprev.status_code == 409
            assert drive_a.deleted_calls == del_calls_after_first

            # Verify unrelated sentinels & unrelated historical trash on BOTH A and B remain 100% untouched!
            assert a_sentinel in drive_a.files and drive_a.files[a_sentinel]["trashed"] is False
            assert b_sentinel in drive_b.files and drive_b.files[b_sentinel]["trashed"] is False
            assert a_unrelated_trash in drive_a.files and drive_a.files[a_unrelated_trash]["trashed"] is True
            assert b_unrelated_trash in drive_b.files and drive_b.files[b_unrelated_trash]["trashed"] is True
            assert len(drive_b.deleted_calls) == 0

            # Verify final per-ID 6-bucket report via HTTP (§6.4.5, T12)!
            r_rep = client.get(
                f"/api/drive/account-migration/jobs/{job['id']}/source-cleanup-report",
                headers=h_fresh,
            )
            assert r_rep.status_code == 200, r_rep.text
            rep = r_rep.json()["data"]
            assert {x["old_file_id"] for x in rep["permanently_deleted"]} == {
                out_fids["out_ok"],
                out_fids["out_lost_resp"],
            }
            assert {x["old_file_id"] for x in rep["trashed"]} == {wf_fid_a, out_fids["out_retrash"]}
            assert {x["old_file_id"] for x in rep["retained"]} == {out_fids["out_b_mod"]}
            assert {x["old_file_id"] for x in rep["unknown"]} == {out_fids["out_404"]}
            assert {x["old_file_id"] for x in rep["still_using_quota"]} == {
                wf_fid_a,
                out_fids["out_retrash"],
                out_fids["out_b_mod"],
            }
            assert "30 天" in rep["trash_auto_delete_notice"]
            assert "不会自动回切" in rep["restore_warning_notice"]
        finally:
            fastapi_app.dependency_overrides.pop(get_store, None)

        # ---- Stale trashing_source lease reclamation test ----
        expired_time = utcnow() - timedelta(minutes=10)
        with store.Session.begin() as session:
            jrow = session.get(DriveAccountMigrationJobRow, job["id"])
            assert jrow is not None
            jrow.state = "trashing_source"
            jrow.lease_token = "stale-tok"
            jrow.lease_until = expired_time
            wf_item = session.get(DriveAccountMigrationItemRow, items_map[wf_fid_a]["id"])
            assert wf_item is not None
            wf_item.checkpoint = "trash_intent"
            wf_item.trash_evidence_json = {"state": "trash_intent", "intent_at": "2026-12-20T00:00:00Z"}
            session.add(
                DriveAccountMigrationGuardRow(
                    owner_id=OWNER,
                    job_id=job["id"],
                    source_account_id="acct-a",
                    target_account_id="acct-b",
                    subdir=SUBDIR,
                    guard_phase="active",
                    version=0,
                )
            )

        reclaimed = reclaim_stale_account_migration_jobs(store)
        assert reclaimed >= 1
        after_reclaim = dam.get_migration_job(store, OWNER, job["id"])
        assert after_reclaim["state"] == "completed_with_errors"
        wf_after = next(
            x for x in dam.list_migration_job_items(store, OWNER, job["id"])["items"] if x["old_file_id"] == wf_fid_a
        )
        assert wf_after["checkpoint"] == "uncertain_reconcile"
        assert dam.get_active_migration_guard(store, OWNER) is None
    finally:
        store.engine.dispose()


def test_real_machine_regression_model_library_does_not_close_caller_owned_drive(tmp_path: Path):
    """Regression: ModelLibrary(repo, owner, drive=caller_drive).close() must NOT close caller-owned Drive client."""
    from app.gpu.drive import DriveStorage
    from app.gpu.model_library import ModelLibrary

    store = Store(f"sqlite:///{tmp_path / 'reg1.db'}")
    try:
        repo = Repository(store)
        _create_account(repo, "acct-a", "Source A")

        class _FakeGoogle:
            def access_token(self, purpose: str = "drive", **kwargs):
                return "tok-a"

        caller_drive = DriveStorage(
            {"id": "caller", "owner_id": OWNER},
            repo,
            OWNER,
            account_id="acct-a",
            client=None,
            google=_FakeGoogle(),
            _physical_account=True,
        )
        assert caller_drive._owns_client is True
        assert caller_drive.client.is_closed is False

        lib = ModelLibrary(repo, OWNER, drive=caller_drive)
        lib.close()
        assert caller_drive.client.is_closed is False, "ModelLibrary.close() must not close caller-injected drive client"
        caller_drive.client.close()
        assert caller_drive.client.is_closed is True

        # Owned default drive (drive=None) must still be closed by ModelLibrary.close()
        lib2 = ModelLibrary(repo, OWNER)
        lib2._drive = DriveStorage(
            {"id": "owned", "owner_id": OWNER},
            repo,
            OWNER,
            account_id="acct-a",
            client=None,
            google=_FakeGoogle(),
            _physical_account=True,
        )
        lib2._owns_drive = True
        lib2.close()
        assert lib2._drive.client.is_closed is True
    finally:
        store.engine.dispose()


def test_real_machine_regression_native_start_route_accepts_migration_validation_job_id(tmp_path: Path, monkeypatch):
    """Regression: POST /api/gpu/native/start must allow migration_validation_job_id without 422 NATIVE_INPUT."""
    store, repo, _vault = _setup_env(tmp_path, monkeypatch)
    monkeypatch.setattr(app_settings, "studio_password", "secret-pass-reg")
    monkeypatch.setattr(app_settings, "session_secret", "test-session-secret-reg")
    monkeypatch.setattr(app_settings, "studio_api_token", "static-tok-reg")
    monkeypatch.setattr(app_settings, "oidc_enabled", False)

    captured: dict[str, object] = {}

    def _fake_admit(r, owner_id, body, idem_key):
        captured["owner_id"] = owner_id
        captured["body"] = dict(body)
        return {"id": "native-val-job-1", "state": "queued", "warnings": []}

    from app.gpu import native as native_mod

    monkeypatch.setattr(native_mod, "admit", _fake_admit)
    try:
        tok, _ = issue_studio_session(store)
        fastapi_app.dependency_overrides[get_store] = lambda: store
        fastapi_app.state.store = store
        fastapi_app.state.repo = repo
        try:
            client = TestClient(fastapi_app)
            resp = client.post(
                "/api/gpu/native/start",
                headers={"Authorization": f"Bearer {tok}", "Idempotency-Key": "reg-val-start-1"},
                json={
                    "account_id": "acct-b",
                    "spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
                    "migration_validation_job_id": "migjob-test-123",
                },
            )
            assert resp.status_code == 202, resp.text
            assert captured.get("body", {}).get("migration_validation_job_id") == "migjob-test-123"
        finally:
            fastapi_app.dependency_overrides.pop(get_store, None)
    finally:
        store.engine.dispose()
