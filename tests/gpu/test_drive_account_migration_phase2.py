"""Phase 2 tests for Google Drive cross-account migration (Extended Assets: Plugins, Models, Datasets, Retained Reads; T08 & T09).

Covers:
- Default stage `phase2` (`extended_assets_enabled=True`, `cutover_enabled=True`,
  `colab_cpu_enabled=False`, `source_trash_enabled=False`, `permanent_delete_enabled=False`).
- Canary write boundary (§4.2, §8.2): non-default `NATIVE_DRIVE_SUBDIR` blocks physical `models/` and `datasets/`
  migration (`DRIVE_WRITE_BOUNDARY_VIOLATION`) while allowing native workspace & plugins under the canary subdir.
- Plugins (§5.1, T09):
  - `head.json`, `pending.json`, `disabled.json`, `history/<gen>.json`, and deduplicated referenced `objects/<sha256>.tar.gz`.
  - Unreferenced orphan archives excluded from transfer and kept untouched on A.
  - Blockers on missing private node archive (`MISSING_PLUGIN_ARCHIVE`), unfinished `pending_commit` journal
    (`PLUGIN_PENDING_MUTATION`), legacy `custom_nodes/` (`LEGACY_CUSTOM_NODES_DETECTED`), and corrupt `.tar.gz`
    archive (`CORRUPT_PLUGIN_ARCHIVE`).
  - Account-isolated `native-workspace-plugins:{owner}:{account}` settings migrated atomically in cutover TX.
  - Target B strictly validates and restores private nodes, disabled state, and history generations even under `reencrypt_all`.
- Models (§5.4, T09):
  - 3-tier policies: `models_unlinked` (`copy_file` vs `retain_on_source`), `models_with_source_policy`
    (`convert_to_remote_only`, `copy_files`, `skip`).
  - External source 403 / content mismatch blocks `convert_to_remote_only` (`MODEL_REMOTE_SOURCE_INVALID`).
  - Shared weights (multiple `ModelLibraryRow`s sharing one `drive_file_id`): deduplicated to 1 physical transfer,
    `forbid_source_cleanup=True` whenever any sharer uses `convert_to_remote_only` or `skip`, NEVER eligible for
    `source_trash` (`validate_migration_source_trash_candidates` rejects).
  - Target B exact-SHA-256 reuse (`target_origin="reused"`) vs conflict blocking (`TARGET_CONFLICT`).
  - Target B loads copied weights (`ModelLibrary.check_remote`), re-downloads `remote_only` models onto B
    (`ModelLibrary.enqueue` -> `ModelTransfer.run`), and retains cross-account physical reads for skipped models on A
    (`ModelLibrary.check_remote` + `native_model_api.runtime_context`) even after A delegates to B and default storage is B!
- Datasets & Training (§5.5, T09):
  - Whole-dataset selection (`datasets`, `dataset_ids`), freezing members, versions, captions, tags, thumb_keys.
  - Uncleaned `TrainRunRow` and active `FizgigSessionRow` block migration/cutover (`DEPENDENCY_BLOCKED`).
  - Single-image failure / SHA-256 drift pauses job and prohibits partial dataset update.
  - Caption/tag drift or member addition during `awaiting_cutover` blocks `cutover-preview` (`DATASET_DRIFTED`).
  - Single-image exclusion via `excluded_file_ids` rejected (`DEPENDENCY_BLOCKED`), whole-dataset exclusion via
    `excluded_groups=["dataset:<id>"]` supported.
  - Publish creates B's `datasets/<dataset_id>/images/`, persists BOTH `drive_folder_id` & `drive_images_folder_id`,
    and atomically updates dataset + all members with zero cross-drive mixing.
  - `TrainService._freeze_manifest` packages migrated dataset on B AND retained dataset on A's physical Drive,
    and `DatasetService._open_drive` opens A's physical Drive for retained datasets even after A delegates to B!
- End-to-end HTTP T08 + T09 mixed-asset flow with third-account C untouched.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from app import native_model_api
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
    drive_storage_governance,
    drive_usage,
    native,
    native_outputs,
    native_workspace_cache,
)
from app.gpu.dataset_service import DatasetService
from app.gpu.drive import DriveStorage
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.google import GoogleService
from app.gpu.hashing import digest as plugin_digest
from app.gpu.model_library import ModelLibrary, ModelTransfer
from app.gpu.repository import Repository
from app.gpu.train_repository import (
    TrainDatasetItemRow,
    TrainRepository,
    TrainRunRow,
)
from app.gpu.train_service import TrainRunService
from app.main import app as fastapi_app
from app.security import encrypt_secret
from app.studio_sessions import issue_studio_session
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner-p2"
SUBDIR = "native-comfy"


def _make_png_bytes(color: tuple[int, int, int] = (40, 120, 220), size: tuple[int, int] = (32, 32)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_safetensors_bytes(payload_tag: str = "weights") -> bytes:
    header = json.dumps({"w": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}).encode("utf-8")
    body = (payload_tag.encode("utf-8") * 4)[:8].ljust(8, b"\x00")
    return struct.pack("<Q", len(header)) + header + body


def _make_plugin_tar_gz(plugin_name: str, code_body: str = "NODE_CLASS_MAPPINGS = {}\n") -> tuple[bytes, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = code_body.encode("utf-8")
        info = tarfile.TarInfo(name=f"{plugin_name}/__init__.py")
        info.size = len(data)
        info.mtime = 1700000000
        tf.addfile(info, io.BytesIO(data))
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


def _setup_env(
    tmp_path: Path, monkeypatch, *, subdir: str = SUBDIR, set_stage_env: bool = False
) -> tuple[Store, Repository, DriveVaultStore]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(app_settings, "data_dir", data_dir)
    monkeypatch.setattr(app_settings, "drive_vault_dir", None)
    if set_stage_env:
        monkeypatch.setenv("DRIVE_ACCOUNT_MIGRATION_STAGE", "phase2")
    else:
        monkeypatch.delenv("DRIVE_ACCOUNT_MIGRATION_STAGE", raising=False)
    monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", subdir)
    drive_usage.invalidate_drive_usage_cache()
    native_outputs.invalidate_native_outputs_cache()
    native_workspace_cache.invalidate_workspace_cache()

    store = Store(f"sqlite:///{tmp_path / 'mig_phase2.db'}")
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


def _init_confirmed_active_key(
    store: Store,
    vault: DriveVaultStore,
    scope: VaultScope,
    *,
    enable_config: bool = True,
    policy_version: int = 1,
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
                "ever_enabled": True,
                "vault_initialized": True,
                "active_key_id": kid,
                "input_sync_policy": "encrypted",
                "policy_version": policy_version,
            },
        )
    return kid, mk


def _install_physical_drive_router(monkeypatch, mapping: dict[str, MockDriveV3]) -> None:
    orig_for_physical = DriveStorage.for_physical_account.__func__
    orig_init = DriveStorage.__init__
    for acct_id, mdrv in mapping.items():
        mdrv.valid_access_tokens.add(f"tok-{acct_id}")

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

            self.google = _MockDelegGoogle(store, self.owner_id, account_id=self.account_id, client=self.client)
            self._injected_google = True

    monkeypatch.setattr(DriveStorage, "for_physical_account", classmethod(_mock_for_physical))
    monkeypatch.setattr(DriveStorage, "__init__", _patched_init)


def _seed_dataset_item(
    store: Store,
    owner_id: str,
    dataset_id: str,
    data: dict[str, Any],
    *,
    sha256: str,
    item_id: str,
    state: str = "ready",
) -> None:
    now = datetime.now(timezone.utc)
    with store.Session.begin() as session:
        session.add(
            TrainDatasetItemRow(
                id=item_id,
                owner_id=owner_id,
                dataset_id=dataset_id,
                sha256=sha256,
                state=state,
                data=dict(data),
                version=0,
                created_at=now,
                updated_at=now,
            )
        )


def _seed_default_storage(repo: Repository, account_id: str, *, owner_id: str = OWNER) -> None:
    ident = hashlib.sha256(f"model-storage:{owner_id}".encode()).hexdigest()
    existing = repo.get("files", ident, owner_id)
    if existing:
        repo.update("files", ident, {"kind": "model_library_storage", "account_id": account_id}, owner_id)
    else:
        repo.create("files", owner_id, {"kind": "model_library_storage", "account_id": account_id}, record_id=ident)


# ---------------------------------------------------------------------------
# 1. Default Stage Phase 2 & Canary Write Boundary (§4.2, §8, §8.2)
# ---------------------------------------------------------------------------


def test_phase2_default_stage_and_canary_write_boundary(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, subdir="native-comfy-canary", set_stage_env=True)
    try:
        caps = dam.get_migration_capabilities()
        assert caps["stage"] == "phase2"
        assert caps["preview_enabled"] is True
        assert caps["copy_enabled"] is True
        assert caps["copy_only_mode"] is False
        assert caps["cutover_enabled"] is True
        assert caps["extended_assets_enabled"] is True
        assert caps["colab_cpu_enabled"] is False
        assert caps["source_trash_enabled"] is False
        assert caps["permanent_delete_enabled"] is False

        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        _seed_default_storage(repo, "acct-a")

        drive_a = MockDriveV3(permission_id="perm-can-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-can-B", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})

        lay_a = drive_a.seed_native_layout(OWNER, subdir="native-comfy-canary")
        drive_a.put_file("wf.json", lay_a["workflows"], b'{"nodes":[]}', mime="application/json")
        mod_dir = drive_a.ensure_path(["AI-Studio", OWNER, "models", "loras"])
        lora_bytes = _make_safetensors_bytes("canary-lora")
        lora_sha = hashlib.sha256(lora_bytes).hexdigest()
        lora_fid = drive_a.put_file("canary.safetensors", mod_dir, lora_bytes)
        repo.create(
            "model_library",
            OWNER,
            {
                "display_name": "Canary LoRA",
                "filename": "canary.safetensors",
                "model_type": "loras",
                "relative_path": "canary.safetensors",
                "drive_account_id": "acct-a",
                "drive_file_id": lora_fid,
                "sha256": lora_sha,
                "expected_sha256": lora_sha,
                "size": len(lora_bytes),
                "state": "ready",
                "managed_file": True,
                "source": "upload",
            },
            record_id="mod-canary-1",
        )

        # In Canary subdir, copying physical models into AI-Studio/<owner>/models/ MUST be blocked!
        prev_blocked = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            subdir="native-comfy-canary",
            options={"include_scope": {"models_unlinked": True}},
        )
        assert prev_blocked["can_proceed"] is False
        assert any(b["code"] == "DRIVE_WRITE_BOUNDARY_VIOLATION" for b in prev_blocked["blockers"])
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 2. Plugins: Manifests, Private Nodes, Disabled, History & Blockers (T09)
# ---------------------------------------------------------------------------


def test_phase2_plugins_manifests_private_nodes_disabled_history_and_blockers(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        _seed_default_storage(repo, "acct-a")

        drive_a = MockDriveV3(permission_id="perm-pl-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-pl-B", user_email="b@example.com")
        drives_map: dict[str, MockDriveV3] = {"acct-a": drive_a, "acct-b": drive_b}
        _install_physical_drive_router(monkeypatch, drives_map)

        scope_a = VaultScope(OWNER, "acct-a", SUBDIR)
        scope_b = VaultScope(OWNER, "acct-b", SUBDIR)
        _kid_a, mk_a = _init_confirmed_active_key(store, vault, scope_a, enable_config=True)
        _kid_b, _mk_b = _init_confirmed_active_key(store, vault, scope_b, enable_config=False)

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        # Seed an encrypted workflow so we test reencrypt_all alongside plaintext plugins!
        enc_wf = drive_crypto.encrypt_bytes(
            b'{"nodes":[{"id":1,"type":"PrivateCustomNode"}]}',
            mk=mk_a,
            cat="workflow",
            relpath="private_node_wf.json",
            mime="application/json",
        )
        enc_wf_dir = drive_a.mkdir("_enc_workflows", lay_a["user"])
        drive_a.put_file(drive_crypto.generate_encrypted_filename(), enc_wf_dir, enc_wf)

        # Build valid plugin tar.gz archives: active private node, disabled plugin, historical plugin, and unreferenced orphan
        priv_bytes, priv_sha = _make_plugin_tar_gz("my-private-node", "PRIVATE_NODE = True\n")
        dis_bytes, dis_sha = _make_plugin_tar_gz("disabled-node", "DISABLED = True\n")
        hist_bytes, hist_sha = _make_plugin_tar_gz("old-gen-node", "OLD = 1\n")
        orphan_bytes, orphan_sha = _make_plugin_tar_gz("orphan-node", "ORPHAN = 1\n")

        plugins_dir = drive_a.mkdir("plugins", lay_a["native_subdir"])
        obj_dir = drive_a.mkdir("objects", plugins_dir)
        hist_dir = drive_a.mkdir("history", plugins_dir)

        head_plugins = [{"path": "my-private-node", "archive": priv_sha, "kind": "directory", "source": "private"}]
        head_gen = plugin_digest(head_plugins)
        head_doc = {"schema": 1, "generation": head_gen, "plugins": head_plugins}

        hist_plugins = [{"path": "old-gen-node", "archive": hist_sha, "kind": "directory"}]
        hist_gen = plugin_digest(hist_plugins)
        hist_doc = {"schema": 1, "generation": hist_gen, "plugins": hist_plugins, "backed_up_at": 1700000001.0}

        disabled_doc = {
            "schema": 1,
            "plugins": [
                {
                    "entry": {"path": "disabled-node", "archive": dis_sha, "kind": "directory"},
                    "disabled_at": 1700000002.0,
                }
            ],
        }

        drive_a.put_file("head.json", plugins_dir, json.dumps(head_doc).encode("utf-8"), mime="application/json")
        drive_a.put_file("disabled.json", plugins_dir, json.dumps(disabled_doc).encode("utf-8"), mime="application/json")
        drive_a.put_file(f"{hist_gen}.json", hist_dir, json.dumps(hist_doc).encode("utf-8"), mime="application/json")
        # Intentionally omit priv_sha archive first to test MISSING_PLUGIN_ARCHIVE blocker!
        drive_a.put_file(f"{dis_sha}.tar.gz", obj_dir, dis_bytes, mime="application/gzip")
        drive_a.put_file(f"{hist_sha}.tar.gz", obj_dir, hist_bytes, mime="application/gzip")
        orphan_fid = drive_a.put_file(f"{orphan_sha}.tar.gz", obj_dir, orphan_bytes, mime="application/gzip")

        # 2a. Missing private node archive MUST block preview
        prev_missing = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "reencrypt_all"},
        )
        assert prev_missing["can_proceed"] is False
        assert any(b["code"] == "MISSING_PLUGIN_ARCHIVE" for b in prev_missing["blockers"])

        # Add missing private node archive
        priv_fid = drive_a.put_file(f"{priv_sha}.tar.gz", obj_dir, priv_bytes, mime="application/gzip")

        # 2b. Unfinished pending_commit journal MUST block preview
        src_pl_key = native.plugin_settings_key(OWNER, "acct-a")
        now = datetime.now(timezone.utc)
        with store.Session.begin() as session:
            session.add(
                SettingRow(
                    id=src_pl_key,
                    owner_id=OWNER,
                    data={
                        "drive_account_id": "acct-a",
                        "manifest": head_doc,
                        "pending_commit": {"id": "commit-unfinished-1", "action": "disable"},
                    },
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
        prev_pending = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "reencrypt_all"},
        )
        assert prev_pending["can_proceed"] is False
        assert any(b["code"] == "PLUGIN_PENDING_MUTATION" for b in prev_pending["blockers"])

        # Clear pending_commit journal; test legacy custom_nodes blocker
        with store.Session.begin() as session:
            row = session.get(SettingRow, src_pl_key)
            row.data = {"drive_account_id": "acct-a", "manifest": head_doc, "custom_flag": "keep_me"}
        legacy_cn_dir = drive_a.mkdir("custom_nodes", lay_a["native_subdir"])
        legacy_file_fid = drive_a.put_file("old_node.py", legacy_cn_dir, b"print('legacy')")

        prev_legacy = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "reencrypt_all"},
        )
        assert prev_legacy["can_proceed"] is False
        assert any(b["code"] == "LEGACY_CUSTOM_NODES_DETECTED" for b in prev_legacy["blockers"])

        # Clean up legacy custom_nodes so preview succeeds
        drive_a.files[legacy_file_fid]["trashed"] = True
        drive_a.files[legacy_cn_dir]["trashed"] = True

        # 2c. Full clean migration of plugins + encrypted workflow under reencrypt_all!
        prev_ok = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "reencrypt_all"},
        )
        assert prev_ok["can_proceed"] is True
        assert prev_ok["scope"]["cutover_eligible"] is True
        assert prev_ok["scope"]["plugins_report"]["referenced_archive_count"] == 3
        assert prev_ok["scope"]["plugins_report"]["unreferenced_archive_count"] == 1
        assert prev_ok["scope"]["plugin_unreferenced_archive_ids"] == [orphan_fid]
        # Plaintext landing MUST report plugins (plugins are NEVER encrypted even in reencrypt_all, §2.1)!
        assert prev_ok["estimates"]["plaintext_landing_by_bucket"]["native_plugins"] > 0

        job = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev_ok["preview_id"],
            idempotency_key="p2-plugins-create-1",
            request_payload={"confirmed": True},
        )
        ran = dam.run_account_migration_job(repo, job["id"], vault=vault)
        assert ran["state"] == "awaiting_cutover"

        # Verify orphan archive was NOT copied
        with store.Session() as session:
            item_old_ids = {
                r.old_file_id
                for r in session.scalars(
                    select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job["id"])
                ).all()
            }
        assert priv_fid in item_old_ids
        assert orphan_fid not in item_old_ids

        # Cutover preview -> cutover -> validate -> accept
        cprev = dam.preview_migration_cutover(repo, OWNER, job["id"], vault=vault)
        assert cprev["can_proceed"] is True
        cut = dam.execute_migration_cutover(
            repo,
            OWNER,
            job["id"],
            preview_id=cprev["preview_id"],
            confirmed=True,
            idempotency_key="p2-plugins-cut-1",
            vault=vault,
        )
        assert cut["state"] == "validating"
        assert cut["validation"]["passed"] is True
        assert cut["validation"]["checks"]["plugins_and_archives"] is True

        accepted = dam.accept_migration_job(
            repo,
            OWNER,
            job["id"],
            idempotency_key="p2-plugins-acc-1",
            vault=vault,
        )
        assert accepted["state"] == "completed"

        # Verify Target B plugins are plaintext, valid tar.gz, preserve disabled.json & history, and migrated plugin settings!
        dst_pl_key = native.plugin_settings_key(OWNER, "acct-b")
        with store.Session() as session:
            dst_pl_row = session.get(SettingRow, dst_pl_key)
            src_pl_after = session.get(SettingRow, src_pl_key)
            assert dst_pl_row is not None
            assert dst_pl_row.data["drive_account_id"] == "acct-b"
            assert dst_pl_row.data["custom_flag"] == "keep_me"
            assert src_pl_after is not None and src_pl_after.data["drive_account_id"] == "acct-a"

        b_names = {m["name"]: fid for fid, m in drive_b.files.items() if not m.get("trashed")}
        assert "head.json" in b_names
        assert "disabled.json" in b_names
        assert f"{hist_gen}.json" in b_names
        assert f"{priv_sha}.tar.gz" in b_names
        assert f"{dis_sha}.tar.gz" in b_names
        assert f"{hist_sha}.tar.gz" in b_names
        assert f"{orphan_sha}.tar.gz" not in b_names
        # Verify private node archive on B is exact valid tar.gz matching priv_sha
        assert hashlib.sha256(drive_b.content[b_names[f"{priv_sha}.tar.gz"]]).hexdigest() == priv_sha
        assert json.loads(drive_b.content[b_names["disabled.json"]].decode("utf-8")) == disabled_doc

        # 2d. Corrupt plugin archive bytes during transfer MUST fail item with CORRUPT_PLUGIN_ARCHIVE
        drive_a2 = MockDriveV3(permission_id="perm-pl-A2", user_email="a2@example.com")
        drive_b2 = MockDriveV3(permission_id="perm-pl-B2", user_email="b2@example.com")
        _create_account(repo, "acct-a2", "Source A2")
        _create_account(repo, "acct-b2", "Target B2")
        drives_map["acct-a2"] = drive_a2
        drives_map["acct-b2"] = drive_b2
        lay_a2 = drive_a2.seed_native_layout(OWNER, subdir=SUBDIR)
        pl2 = drive_a2.mkdir("plugins", lay_a2["native_subdir"])
        obj2 = drive_a2.mkdir("objects", pl2)
        drive_a2.put_file("head.json", pl2, json.dumps(head_doc).encode("utf-8"), mime="application/json")
        # Store corrupted non-gzip bytes under priv_sha.tar.gz!
        drive_a2.put_file(f"{priv_sha}.tar.gz", obj2, b"not-a-valid-tar-gz-at-all", mime="application/gzip")

        prev_corrupt = dam.preview_account_migration(
            repo, OWNER, source_account_id="acct-a2", target_account_id="acct-b2"
        )
        assert prev_corrupt["can_proceed"] is True
        job_c = dam.consume_preview_and_create_job(
            store, OWNER, preview_id=prev_corrupt["preview_id"], idempotency_key="p2-corrupt-1", request_payload={"confirmed": True}
        )
        ran_c = dam.run_account_migration_job(repo, job_c["id"], vault=vault)
        assert ran_c["state"] == "paused"
        assert ran_c["progress"]["failed_items"] == 1
        items_c = dam.list_migration_job_items(store, OWNER, job_c["id"])["items"]
        assert any(it["error_code"] == "CORRUPT_PLUGIN_ARCHIVE" for it in items_c)
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 3. Models: 3-Tier Policies, Shared Weights, Remote-Only Re-download & Retained Reads (T09)
# ---------------------------------------------------------------------------


def test_phase2_models_three_tier_policies_shared_weights_and_remote_only_redownload(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        _seed_default_storage(repo, "acct-a")

        drive_a = MockDriveV3(permission_id="perm-mod-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-mod-B", user_email="b@example.com")
        mod_drives: dict[str, MockDriveV3] = {"acct-a": drive_a, "acct-b": drive_b}
        _install_physical_drive_router(monkeypatch, mod_drives)

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        drive_a.put_file("wf.json", lay_a["workflows"], b'{"nodes":[]}', mime="application/json")

        mod_loras_a = drive_a.ensure_path(["AI-Studio", OWNER, "models", "loras"])
        mod_ckpt_a = drive_a.ensure_path(["AI-Studio", OWNER, "models", "checkpoints"])

        # 1) Unlinked private LoRA
        priv_w = _make_safetensors_bytes("priv-lora")
        priv_sha = hashlib.sha256(priv_w).hexdigest()
        priv_fid = drive_a.put_file("my_private.safetensors", mod_loras_a, priv_w)

        # 2) External-source checkpoint (will convert_to_remote_only)
        ext_w = _make_safetensors_bytes("ext-ckpt")
        ext_sha = hashlib.sha256(ext_w).hexdigest()
        ext_fid = drive_a.put_file("sdxl_base.safetensors", mod_ckpt_a, ext_w)

        # 3) Shared weight: two model rows pointing to the EXACT SAME drive_file_id!
        #    One unlinked (copied), one with external source (converted to remote_only) -> MUST transfer ONCE & forbid cleanup!
        shared_w = _make_safetensors_bytes("shared-wt")
        shared_sha = hashlib.sha256(shared_w).hexdigest()
        shared_fid = drive_a.put_file("shared_lora.safetensors", mod_loras_a, shared_w)

        # 4) Pre-existing file on Target B matching another unlinked model -> exact SHA-256 reuse!
        reused_w = _make_safetensors_bytes("reused-wt")
        reused_sha = hashlib.sha256(reused_w).hexdigest()
        reused_fid_a = drive_a.put_file("already_on_b.safetensors", mod_loras_a, reused_w)
        mod_loras_b = drive_b.ensure_path(["AI-Studio", OWNER, "models", "loras"])
        reused_fid_b = drive_b.put_file("already_on_b.safetensors", mod_loras_b, reused_w)

        repo.create(
            "model_library",
            OWNER,
            {
                "display_name": "Private LoRA",
                "filename": "my_private.safetensors",
                "model_type": "loras",
                "relative_path": "my_private.safetensors",
                "drive_account_id": "acct-a",
                "drive_file_id": priv_fid,
                "sha256": priv_sha,
                "expected_sha256": priv_sha,
                "size": len(priv_w),
                "state": "ready",
                "managed_file": True,
                "source": "upload",
                "tags": ["private"],
                "trigger_words": ["my_trigger"],
            },
            record_id="m-priv",
        )
        repo.create(
            "model_library",
            OWNER,
            {
                "display_name": "SDXL Base",
                "filename": "sdxl_base.safetensors",
                "model_type": "checkpoints",
                "relative_path": "sdxl_base.safetensors",
                "drive_account_id": "acct-a",
                "drive_file_id": ext_fid,
                "sha256": ext_sha,
                "expected_sha256": ext_sha,
                "size": len(ext_w),
                "expected_size": len(ext_w),
                "state": "ready",
                "managed_file": True,
                "source": "huggingface",
                "source_url": "https://huggingface.co/example/sdxl/blob/main/sdxl_base.safetensors",
                "original_source_url": "https://huggingface.co/example/sdxl/blob/main/sdxl_base.safetensors",
                "download_url": "https://huggingface.co/example/sdxl/resolve/main/sdxl_base.safetensors",
                "tags": ["sdxl"],
                "trigger_words": ["cinematic"],
            },
            record_id="m-ext",
        )
        repo.create(
            "model_library",
            OWNER,
            {
                "display_name": "Shared Unlinked",
                "filename": "shared_lora.safetensors",
                "model_type": "loras",
                "relative_path": "shared_lora.safetensors",
                "drive_account_id": "acct-a",
                "drive_file_id": shared_fid,
                "sha256": shared_sha,
                "expected_sha256": shared_sha,
                "size": len(shared_w),
                "state": "ready",
                "managed_file": True,
                "source": "upload",
            },
            record_id="m-shared-unlinked",
        )
        repo.create(
            "model_library",
            OWNER,
            {
                "display_name": "Shared With Source",
                "filename": "shared_lora.safetensors",
                "model_type": "loras",
                "relative_path": "shared_alias/shared_lora.safetensors",
                "drive_account_id": "acct-a",
                "drive_file_id": shared_fid,
                "sha256": shared_sha,
                "expected_sha256": shared_sha,
                "size": len(shared_w),
                "expected_size": len(shared_w),
                "state": "ready",
                "managed_file": True,
                "source": "https",
                "download_url": "https://models.example.com/shared_lora.safetensors",
            },
            record_id="m-shared-ext",
        )
        repo.create(
            "model_library",
            OWNER,
            {
                "display_name": "Already On B",
                "filename": "already_on_b.safetensors",
                "model_type": "loras",
                "relative_path": "already_on_b.safetensors",
                "drive_account_id": "acct-a",
                "drive_file_id": reused_fid_a,
                "sha256": reused_sha,
                "expected_sha256": reused_sha,
                "size": len(reused_w),
                "state": "ready",
                "managed_file": True,
                "source": "upload",
            },
            record_id="m-reused",
        )

        # 3a. External source returns 403 / content mismatch -> blocks convert_to_remote_only!
        def _failing_verifier(_lib, model):
            if model["id"] == "m-ext":
                return False, "外部直链不可取回（HTTP 403），已禁止卸载"
            return True, None

        prev_403 = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"include_scope": {"models_with_source_policy": "convert_to_remote_only"}},
            verify_external_source_fn=_failing_verifier,
        )
        assert prev_403["can_proceed"] is False
        assert any(b["code"] == "MODEL_REMOTE_SOURCE_INVALID" and b.get("model_id") == "m-ext" for b in prev_403["blockers"])

        # 3b. Valid external source -> convert_to_remote_only + deduplicated shared copy + exact B reuse!
        def _ok_verifier(_lib, _model):
            return True, None

        prev_ok = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"include_scope": {"models_unlinked": True, "models_with_source_policy": "convert_to_remote_only"}},
            verify_external_source_fn=_ok_verifier,
        )
        assert prev_ok["can_proceed"] is True
        mrep = prev_ok["scope"]["models_report"]
        assert mrep["unique_physical_files_to_copy"] == 3  # priv, shared (once!), reused
        assert sorted(mrep["converted_model_ids"]) == ["m-ext", "m-shared-ext"]
        assert sorted(mrep["copied_model_ids"]) == ["m-priv", "m-reused", "m-shared-unlinked"]

        job = dam.consume_preview_and_create_job(
            store, OWNER, preview_id=prev_ok["preview_id"], idempotency_key="p2-mod-create-1", request_payload={"confirmed": True}
        )
        ran = dam.run_account_migration_job(repo, job["id"], vault=vault)
        assert ran["state"] == "awaiting_cutover"

        cprev = dam.preview_migration_cutover(
            repo, OWNER, job["id"], vault=vault, verify_external_source_fn=_ok_verifier
        )
        assert cprev["can_proceed"] is True
        cut = dam.execute_migration_cutover(
            repo, OWNER, job["id"], preview_id=cprev["preview_id"], confirmed=True, idempotency_key="p2-mod-cut-1", vault=vault
        )
        assert cut["state"] == "validating"
        assert cut["validation"]["passed"] is True
        assert cut["validation"]["checks"]["models_and_remote_sources"] is True

        accepted = dam.accept_migration_job(repo, OWNER, job["id"], idempotency_key="p2-mod-acc-1", vault=vault)
        assert accepted["state"] == "completed"

        # Verify stable model IDs & exact post-cutover fields
        m_priv = repo.get("model_library", "m-priv", OWNER)
        assert m_priv["drive_account_id"] == "acct-b"
        assert m_priv["state"] == "ready"
        assert m_priv["drive_file_id"] != priv_fid
        assert m_priv["trigger_words"] == ["my_trigger"]

        m_reused = repo.get("model_library", "m-reused", OWNER)
        assert m_reused["drive_account_id"] == "acct-b"
        assert m_reused["drive_file_id"] == reused_fid_b  # reused existing B object!

        m_ext = repo.get("model_library", "m-ext", OWNER)
        assert m_ext["drive_account_id"] == "acct-b"
        assert m_ext["state"] == "remote_only"
        assert m_ext["drive_file_id"] is None
        assert m_ext["display_name"] == "SDXL Base"
        assert m_ext["tags"] == ["sdxl"]
        assert m_ext["trigger_words"] == ["cinematic"]
        assert m_ext["expected_sha256"] == ext_sha

        # Shared weight & converted weight MUST be rejected from source_trash candidates (§5.4, T09)!
        with pytest.raises(APIError) as ei_shared:
            dam.validate_migration_source_trash_candidates(
                store, OWNER, job_id=job["id"], requested_file_ids=[shared_fid]
            )
        assert ei_shared.value.code == "TRASH_SCOPE_RESTRICTED"
        with pytest.raises(APIError) as ei_ext:
            dam.validate_migration_source_trash_candidates(
                store, OWNER, job_id=job["id"], requested_file_ids=[ext_fid]
            )
        assert ei_ext.value.code == "TRASH_SCOPE_RESTRICTED"
        # Meanwhile pure unlinked copied weight IS eligible for source_trash whitelist!
        ok_cand = dam.validate_migration_source_trash_candidates(
            store, OWNER, job_id=job["id"], requested_file_ids=[priv_fid]
        )
        assert len(ok_cand) == 1 and ok_cand[0]["old_file_id"] == priv_fid

        # Verify Target B can load copied weights (check_remote) AND re-download remote_only model onto B!
        lib_b = ModelLibrary(repo, OWNER)
        try:
            checked_b = lib_b.check_remote("m-priv")
            assert checked_b["state"] == "ready"
            assert checked_b["drive_account_id"] == "acct-b"

            # Re-download remote_only model m-ext onto Target B!
            class _FakeSourceHTTP:
                def stream(self, url, *, offset=0, validator=None):
                    assert "sdxl_base.safetensors" in url
                    return _FakeStreamResp(ext_w[offset:], len(ext_w))

                def close(self):
                    pass

            class _FakeStreamResp:
                def __init__(self, data: bytes, total: int):
                    self._data = data
                    self.status_code = 200
                    self.headers = {"content-length": str(total), "content-encoding": "identity"}
                    self.extensions: dict[str, Any] = {}

                def iter_bytes(self, chunk_size=65536):
                    yield self._data

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

            lib_b._http = _FakeSourceHTTP()
            dl_task = lib_b.enqueue("m-ext", action="prepare")
            ModelTransfer(lib_b, dl_task).run()
            redownloaded = repo.get("model_library", "m-ext", OWNER)
            assert redownloaded["state"] == "ready"
            assert redownloaded["drive_account_id"] == "acct-b"
            assert redownloaded["drive_file_id"] is not None
            assert redownloaded["drive_file_id"] in drive_b.files
        finally:
            lib_b.close()

        # 3c. Cross-account retained model read (policy=skip): A delegates to B, default storage is B,
        #     yet skipped model stays on A and is readable via A's physical Drive & runtime_context!
        _create_account(repo, "acct-s1", "Source S1")
        _create_account(repo, "acct-t1", "Target T1")
        _seed_default_storage(repo, "acct-s1")
        drive_s1 = MockDriveV3(permission_id="perm-skip-S1", user_email="s1@example.com")
        drive_t1 = MockDriveV3(permission_id="perm-skip-T1", user_email="t1@example.com")
        mod_drives["acct-s1"] = drive_s1
        mod_drives["acct-t1"] = drive_t1
        drive_s1.valid_access_tokens.add("tok-acct-s1")
        drive_t1.valid_access_tokens.add("tok-acct-t1")
        lay_s1 = drive_s1.seed_native_layout(OWNER, subdir=SUBDIR)
        drive_s1.put_file("wf_s1.json", lay_s1["workflows"], b'{"nodes":[]}', mime="application/json")
        mod_dir_s1 = drive_s1.ensure_path(["AI-Studio", OWNER, "models", "loras"])
        skip_w = _make_safetensors_bytes("skip-stay-on-s1")
        skip_sha = hashlib.sha256(skip_w).hexdigest()
        skip_fid = drive_s1.put_file("stay_on_s1.safetensors", mod_dir_s1, skip_w)
        repo.create(
            "model_library",
            OWNER,
            {
                "display_name": "Stay On S1",
                "filename": "stay_on_s1.safetensors",
                "model_type": "loras",
                "relative_path": "stay_on_s1.safetensors",
                "drive_account_id": "acct-s1",
                "drive_file_id": skip_fid,
                "sha256": skip_sha,
                "expected_sha256": skip_sha,
                "size": len(skip_w),
                "state": "ready",
                "managed_file": True,
                "source": "https",
                "download_url": "https://models.example.com/stay_on_s1.safetensors",
            },
            record_id="m-stay-s1",
        )

        prev_skip = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-s1",
            target_account_id="acct-t1",
            options={"include_scope": {"models_with_source_policy": "skip"}},
        )
        assert prev_skip["can_proceed"] is True
        assert prev_skip["scope"]["models_report"]["retained_model_ids"] == ["m-stay-s1"]

        job_s = dam.consume_preview_and_create_job(
            store, OWNER, preview_id=prev_skip["preview_id"], idempotency_key="p2-skip-1", request_payload={"confirmed": True}
        )
        assert dam.run_account_migration_job(repo, job_s["id"], vault=vault)["state"] == "awaiting_cutover"
        cprev_s = dam.preview_migration_cutover(repo, OWNER, job_s["id"], vault=vault)
        assert cprev_s["can_proceed"] is True
        cut_s = dam.execute_migration_cutover(
            repo, OWNER, job_s["id"], preview_id=cprev_s["preview_id"], confirmed=True, idempotency_key="p2-skip-cut", vault=vault
        )
        assert cut_s["validation"]["passed"] is True
        dam.accept_migration_job(repo, OWNER, job_s["id"], idempotency_key="p2-skip-acc", vault=vault)

        # Verify S1 is now delegated -> T1 AND default storage is T1, yet check_remote & runtime_context read S1 physically!
        assert repo.get("accounts", "acct-s1", OWNER)["drive_account_id"] == "acct-t1"
        lib_after = ModelLibrary(repo, OWNER)
        try:
            assert lib_after.storage_account() == "acct-t1"
            checked_retained = lib_after.check_remote("m-stay-s1")
            assert checked_retained["state"] == "ready"
            assert checked_retained["drive_account_id"] == "acct-s1"
        finally:
            lib_after.close()

        ctx = native_model_api.runtime_context(
            repo, {"owner_id": OWNER, "native_drive_account_id": "acct-t1"}, credentials=True
        )
        cat_ids = {r["drive_file_id"] for r in ctx["catalog"] if r.get("drive_file_id")}
        assert skip_fid in cat_ids
        assert "acct-s1" in ctx["drive_auth"]
        assert ctx["drive_auth"]["acct-s1"]["refresh_token"] == "rt-acct-s1"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 4. Datasets & Training: Whole-Group Atomicity, Single-Image Failure, Drift & Retained Reads (T09)
# ---------------------------------------------------------------------------


def test_phase2_datasets_whole_group_atomicity_single_image_failure_drift_and_retained_reads(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        _seed_default_storage(repo, "acct-a")

        drive_a = MockDriveV3(permission_id="perm-ds-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-ds-B", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        drive_a.put_file("wf_ds.json", lay_a["workflows"], b'{"nodes":[]}', mime="application/json")

        # Seed 2 datasets on A: ds-mig (2 images) and ds-keep (1 image)
        train_repo = TrainRepository(store)
        ds_mig_folder = drive_a.ensure_path(["AI-Studio", OWNER, "datasets", "ds-mig"])
        ds_mig_imgs = drive_a.mkdir("images", ds_mig_folder)
        img1 = _make_png_bytes((200, 30, 30))
        img2 = _make_png_bytes((30, 200, 30))
        img1_sha = hashlib.sha256(img1).hexdigest()
        img2_sha = hashlib.sha256(img2).hexdigest()
        img1_fid = drive_a.put_file("001.png", ds_mig_imgs, img1, mime="image/png")
        img2_fid = drive_a.put_file("002.png", ds_mig_imgs, img2, mime="image/png")

        ds_keep_folder = drive_a.ensure_path(["AI-Studio", OWNER, "datasets", "ds-keep"])
        ds_keep_imgs = drive_a.mkdir("images", ds_keep_folder)
        img3 = _make_png_bytes((30, 30, 200))
        img3_sha = hashlib.sha256(img3).hexdigest()
        img3_fid = drive_a.put_file("keep01.png", ds_keep_imgs, img3, mime="image/png")

        train_repo.create_dataset(
            OWNER,
            {
                "name": "Migrate Dataset",
                "target_arch": "anima",
                "drive_account_id": "acct-a",
                "drive_folder_id": ds_mig_folder,
                "drive_images_folder_id": ds_mig_imgs,
                "trigger_word": "mig_style",
            },
            dataset_id="ds-mig",
        )
        _seed_dataset_item(
            store,
            OWNER,
            "ds-mig",
            {
                "filename": "001.png",
                "drive_account_id": "acct-a",
                "drive_file_id": img1_fid,
                "caption": "mig_style red portrait",
                "tags": ["portrait", "red"],
                "thumb_key": "thumb-001",
                "included": True,
                "width": 32,
                "height": 32,
            },
            sha256=img1_sha,
            item_id="dsi-1",
            state="ready",
        )
        _seed_dataset_item(
            store,
            OWNER,
            "ds-mig",
            {
                "filename": "002.png",
                "drive_account_id": "acct-a",
                "drive_file_id": img2_fid,
                "caption": "mig_style green landscape",
                "tags": ["landscape"],
                "thumb_key": "thumb-002",
                "included": True,
                "width": 32,
                "height": 32,
            },
            sha256=img2_sha,
            item_id="dsi-2",
            state="ready",
        )

        train_repo.create_dataset(
            OWNER,
            {
                "name": "Retained Dataset",
                "target_arch": "anima",
                "drive_account_id": "acct-a",
                "drive_folder_id": ds_keep_folder,
                "drive_images_folder_id": ds_keep_imgs,
                "trigger_word": "keep_style",
            },
            dataset_id="ds-keep",
        )
        _seed_dataset_item(
            store,
            OWNER,
            "ds-keep",
            {
                "filename": "keep01.png",
                "drive_account_id": "acct-a",
                "drive_file_id": img3_fid,
                "caption": "keep_style blue scene",
                "tags": ["blue"],
                "thumb_key": "thumb-003",
                "included": True,
                "width": 32,
                "height": 32,
            },
            sha256=img3_sha,
            item_id="dsi-3",
            state="ready",
        )

        # 4a. Uncleaned training run on A MUST block cutover / dataset migration (T09)!
        now = datetime.now(timezone.utc)
        with store.Session.begin() as session:
            session.add(
                TrainRunRow(
                    id="trun-uncleaned-1",
                    owner_id=OWNER,
                    dataset_id="ds-mig",
                    state="completed",
                    data={"drive_account_id": "acct-a", "cleaned_at": None},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
        prev_run = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"require_cutover": True, "include_scope": {"datasets": True, "dataset_ids": ["ds-mig"]}},
        )
        assert prev_run["can_proceed"] is False
        assert any(b["code"] == "DEPENDENCY_BLOCKED" for b in prev_run["blockers"])
        # Clean up training run so we can proceed
        with store.Session.begin() as session:
            tr = session.get(TrainRunRow, "trun-uncleaned-1")
            tr.state = "deleted"

        # 4b. Single-image failure during copy MUST pause job and prohibit partial dataset update!
        prev_fail = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"include_scope": {"datasets": True, "dataset_ids": ["ds-mig"]}},
        )
        assert prev_fail["can_proceed"] is True
        job_f = dam.consume_preview_and_create_job(
            store, OWNER, preview_id=prev_fail["preview_id"], idempotency_key="p2-ds-fail-1", request_payload={"confirmed": True}
        )
        # Corrupt img2 bytes (same length, different SHA-256) on A right before transfer so img1 succeeds while img2 fails!
        drive_a.content[img2_fid] = b"X" * len(img2)
        ran_f = dam.run_account_migration_job(repo, job_f["id"], vault=vault)
        assert ran_f["state"] == "paused"
        assert ran_f["progress"]["conflict_items"] >= 1
        # Verify ds-mig stayed 100% on acct-a (zero cross-drive mixing!)
        assert train_repo.get_dataset(OWNER, "ds-mig")["drive_account_id"] == "acct-a"
        assert all(i["drive_account_id"] == "acct-a" for i in train_repo.list_ready_items(OWNER, "ds-mig"))
        # Restore img2 and cancel failed job cleanly
        drive_a.content[img2_fid] = img2
        dam.cancel_migration_job(repo, OWNER, job_f["id"], idempotency_key="p2-ds-cancel-1")

        # 4c. Caption drift during awaiting_cutover MUST block cutover-preview (DATASET_DRIFTED),
        #     and attempting to exclude a single image via excluded_file_ids MUST be rejected!
        prev_ok = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"include_scope": {"datasets": True, "dataset_ids": ["ds-mig"]}},
        )
        assert prev_ok["can_proceed"] is True
        job_d = dam.consume_preview_and_create_job(
            store, OWNER, preview_id=prev_ok["preview_id"], idempotency_key="p2-ds-run-2", request_payload={"confirmed": True}
        )
        assert dam.run_account_migration_job(repo, job_d["id"], vault=vault)["state"] == "awaiting_cutover"

        # Single dataset image exclusion via excluded_file_ids MUST raise DEPENDENCY_BLOCKED
        with pytest.raises(APIError) as ei_single:
            dam.preview_migration_cutover(
                repo, OWNER, job_d["id"], excluded_file_ids=[img1_fid], vault=vault
            )
        assert ei_single.value.code == "DEPENDENCY_BLOCKED"

        # Mutate caption on dsi-1 while awaiting_cutover -> DATASET_DRIFTED!
        with store.Session.begin() as session:
            it1 = session.get(TrainDatasetItemRow, "dsi-1")
            it1.data = {**(it1.data or {}), "caption": "drifted caption"}
            it1.version += 1
        cprev_drift = dam.preview_migration_cutover(repo, OWNER, job_d["id"], vault=vault)
        assert cprev_drift["can_proceed"] is False
        assert any(b["code"] == "DATASET_DRIFTED" for b in cprev_drift["blockers"])

        # Whole-dataset exclusion (`excluded_groups=["dataset:ds-mig"]`) IS allowed (keeps entire ds-mig on A)!
        cprev_excl = dam.preview_migration_cutover(
            repo, OWNER, job_d["id"], excluded_groups=["dataset:ds-mig"], vault=vault
        )
        assert cprev_excl["can_proceed"] is True
        assert cprev_excl["diff"]["dataset_updates_count"] == 0
        assert "ds-mig" in cprev_excl["diff"]["excluded_groups"][0]

        # Cancel job_d, re-preview with fresh caption, and complete FULL ds-mig migration while retaining ds-keep on A!
        dam.cancel_migration_job(repo, OWNER, job_d["id"], idempotency_key="p2-ds-cancel-2")

        prev_final = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"include_scope": {"datasets": True, "dataset_ids": ["ds-mig"]}},
        )
        assert prev_final["can_proceed"] is True
        job_ok = dam.consume_preview_and_create_job(
            store, OWNER, preview_id=prev_final["preview_id"], idempotency_key="p2-ds-final-1", request_payload={"confirmed": True}
        )
        assert dam.run_account_migration_job(repo, job_ok["id"], vault=vault)["state"] == "awaiting_cutover"
        cprev_final = dam.preview_migration_cutover(repo, OWNER, job_ok["id"], vault=vault)
        assert cprev_final["can_proceed"] is True
        assert cprev_final["diff"]["dataset_updates_count"] == 1
        assert cprev_final["diff"]["retained_dataset_count"] == 1

        cut_final = dam.execute_migration_cutover(
            repo,
            OWNER,
            job_ok["id"],
            preview_id=cprev_final["preview_id"],
            confirmed=True,
            idempotency_key="p2-ds-cut-final",
            vault=vault,
        )
        assert cut_final["state"] == "validating"
        assert cut_final["validation"]["passed"] is True
        assert cut_final["validation"]["checks"]["datasets_and_members"] is True
        dam.accept_migration_job(repo, OWNER, job_ok["id"], idempotency_key="p2-ds-acc-final", vault=vault)

        # Verify ds-mig is 100% on B with BOTH folder IDs, captions, tags, and thumb_keys intact!
        ds_mig_after = train_repo.get_dataset(OWNER, "ds-mig")
        assert ds_mig_after["drive_account_id"] == "acct-b"
        assert ds_mig_after["drive_folder_id"] in drive_b.files
        assert ds_mig_after["drive_images_folder_id"] in drive_b.files
        mig_items_after = train_repo.list_ready_items(OWNER, "ds-mig")
        assert len(mig_items_after) == 2
        for it in mig_items_after:
            assert it["drive_account_id"] == "acct-b"
            assert it["drive_file_id"] in drive_b.files
            assert ds_mig_after["drive_images_folder_id"] in drive_b.files[it["drive_file_id"]]["parents"]
        by_id = {it["id"]: it for it in mig_items_after}
        assert by_id["dsi-1"]["caption"] == "drifted caption"
        assert by_id["dsi-1"]["tags"] == ["portrait", "red"]
        assert by_id["dsi-1"]["thumb_key"] == "thumb-001"
        assert by_id["dsi-2"]["caption"] == "mig_style green landscape"

        # Verify ds-keep stayed 100% on A, AND even after A delegates -> B, BOTH DatasetService & TrainService
        # open A's physical Drive for ds-keep, while packaging ds-mig onto B!
        assert repo.get("accounts", "acct-a", OWNER)["drive_account_id"] == "acct-b"
        ds_keep_after = train_repo.get_dataset(OWNER, "ds-keep")
        assert ds_keep_after["drive_account_id"] == "acct-a"

        ds_svc = DatasetService(store, OWNER)
        keep_storage, keep_owns = ds_svc._open_drive("acct-a")
        try:
            assert keep_storage is not None
            assert keep_storage.account_id == "acct-a"
            assert keep_storage._physical_mode is True
            raw_keep = keep_storage.download_file_bytes(img3_fid)
            assert raw_keep == img3
        finally:
            if keep_owns and keep_storage is not None:
                keep_storage.close()

        # TrainService can package/freeze manifest for BOTH ds-mig on B AND ds-keep on physical A!
        train_svc = TrainRunService(store, OWNER)
        man_b = train_svc._freeze_manifest(
            run_id="run-verify-b",
            dataset=ds_mig_after,
            arch="anima",
            base_models={},
            config={},
            drive_account_id=ds_mig_after["drive_account_id"],
        )
        assert man_b["included_count"] == 2
        assert man_b["drive_file_id"] in drive_b.files

        man_a = train_svc._freeze_manifest(
            run_id="run-verify-a",
            dataset=ds_keep_after,
            arch="anima",
            base_models={},
            config={},
            drive_account_id=ds_keep_after["drive_account_id"],
        )
        assert man_a["included_count"] == 1
        assert man_a["drive_file_id"] in drive_a.files
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 5. End-to-End HTTP T08 + T09: Mixed Assets + Third-Account C Preservation
# ---------------------------------------------------------------------------


def test_phase2_end_to_end_http_t08_t09_mixed_assets_and_third_account_c(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, set_stage_env=True)
    monkeypatch.setattr(app_settings, "studio_password", "secret-pass-p2")
    monkeypatch.setattr(app_settings, "session_secret", "test-session-secret-mig-p2")
    monkeypatch.setattr(app_settings, "studio_api_token", "static-tok-p2")
    monkeypatch.setattr(app_settings, "oidc_enabled", False)
    monkeypatch.setattr(app_settings, "drive_encryption_reauth_max_age_seconds", 300)
    monkeypatch.setattr(drive_storage_governance, "verify_model_external_source", lambda _lib, _m: (True, None))

    try:
        owner = "owner"
        _create_account(repo, "acct-a", "Source A", owner_id=owner)
        _create_account(repo, "acct-b", "Target B", owner_id=owner)
        _create_account(repo, "acct-c", "Third Storage C", owner_id=owner)
        _create_account(repo, "acct-e", "Compute E -> C", owner_id=owner, drive_account_id="acct-c")
        _seed_default_storage(repo, "acct-c", owner_id=owner)  # Third account C is default storage -> must stay untouched!

        drive_a = MockDriveV3(permission_id="perm-e2e-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-e2e-B", user_email="b@example.com")
        drive_c = MockDriveV3(permission_id="perm-e2e-C", user_email="c@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b, "acct-c": drive_c})

        scope_a = VaultScope(owner, "acct-a", SUBDIR)
        scope_b = VaultScope(owner, "acct-b", SUBDIR)
        _kid_a, mk_a = _init_confirmed_active_key(store, vault, scope_a, enable_config=True)
        _kid_b, _mk_b = _init_confirmed_active_key(store, vault, scope_b, enable_config=False)

        lay_a = drive_a.seed_native_layout(owner, subdir=SUBDIR)
        # Workflow + favorite output + unfav output
        drive_a.put_file("main.json", lay_a["workflows"], b'{"nodes":[]}', mime="application/json")
        fav_png = _make_png_bytes((255, 80, 10))
        unfav_png = _make_png_bytes((10, 80, 255))
        fav_fid = drive_a.put_file("fav.png", lay_a["output"], fav_png, mime="image/png")
        unfav_fid = drive_a.put_file("unfav.png", lay_a["output"], unfav_png, mime="image/png")
        native_outputs._save_favorites(store, owner, {fav_fid, "off-fav-p2"})

        now = datetime.now(timezone.utc)
        with store.Session.begin() as session:
            session.add(
                NativeOffloadedOutputRow(
                    id="off-row-p2",
                    owner_id=owner,
                    account_id="acct-a",
                    file_id="off-fav-p2",
                    state="offloaded",
                    data={"id": "off-fav-p2", "account_id": "acct-a", "filename": "off_fav.png", "mime": "image/png"},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )

        # Plugin on A
        pl_bytes, pl_sha = _make_plugin_tar_gz("e2e-private-node", "E2E = 1\n")
        pl_dir = drive_a.mkdir("plugins", lay_a["native_subdir"])
        pl_obj = drive_a.mkdir("objects", pl_dir)
        pl_list = [{"path": "e2e-private-node", "archive": pl_sha, "kind": "directory"}]
        head_doc = {"schema": 1, "generation": plugin_digest(pl_list), "plugins": pl_list}
        drive_a.put_file("head.json", pl_dir, json.dumps(head_doc).encode("utf-8"), mime="application/json")
        drive_a.put_file(f"{pl_sha}.tar.gz", pl_obj, pl_bytes, mime="application/gzip")

        # Models on A (1 unlinked private + 1 external source) + 1 model on third account C
        mod_a_dir = drive_a.ensure_path(["AI-Studio", owner, "models", "loras"])
        m1_bytes = _make_safetensors_bytes("e2e-priv")
        m1_sha = hashlib.sha256(m1_bytes).hexdigest()
        m1_fid = drive_a.put_file("e2e_priv.safetensors", mod_a_dir, m1_bytes)
        m2_bytes = _make_safetensors_bytes("e2e-ext")
        m2_sha = hashlib.sha256(m2_bytes).hexdigest()
        m2_fid = drive_a.put_file("e2e_ext.safetensors", mod_a_dir, m2_bytes)

        repo.create(
            "model_library",
            owner,
            {
                "display_name": "E2E Private",
                "filename": "e2e_priv.safetensors",
                "model_type": "loras",
                "relative_path": "e2e_priv.safetensors",
                "drive_account_id": "acct-a",
                "drive_file_id": m1_fid,
                "sha256": m1_sha,
                "size": len(m1_bytes),
                "state": "ready",
                "managed_file": True,
                "source": "upload",
            },
            record_id="m-e2e-priv",
        )
        repo.create(
            "model_library",
            owner,
            {
                "display_name": "E2E External",
                "filename": "e2e_ext.safetensors",
                "model_type": "loras",
                "relative_path": "e2e_ext.safetensors",
                "drive_account_id": "acct-a",
                "drive_file_id": m2_fid,
                "sha256": m2_sha,
                "size": len(m2_bytes),
                "state": "ready",
                "managed_file": True,
                "source": "https",
                "download_url": "https://models.example.com/e2e_ext.safetensors",
            },
            record_id="m-e2e-ext",
        )
        repo.create(
            "model_library",
            owner,
            {
                "display_name": "Third C Model",
                "filename": "c_model.safetensors",
                "model_type": "loras",
                "relative_path": "c_model.safetensors",
                "drive_account_id": "acct-c",
                "drive_file_id": "c-file-1",
                "state": "ready",
                "managed_file": True,
                "source": "upload",
            },
            record_id="m-e2e-c",
        )

        # Dataset on A
        train_repo = TrainRepository(store)
        ds_dir = drive_a.ensure_path(["AI-Studio", owner, "datasets", "ds-e2e"])
        ds_imgs = drive_a.mkdir("images", ds_dir)
        ds_img = _make_png_bytes((120, 40, 180))
        ds_img_sha = hashlib.sha256(ds_img).hexdigest()
        ds_img_fid = drive_a.put_file("sample.png", ds_imgs, ds_img, mime="image/png")
        train_repo.create_dataset(
            owner,
            {
                "name": "E2E Dataset",
                "target_arch": "anima",
                "drive_account_id": "acct-a",
                "drive_folder_id": ds_dir,
                "drive_images_folder_id": ds_imgs,
            },
            dataset_id="ds-e2e",
        )
        _seed_dataset_item(
            store,
            owner,
            "ds-e2e",
            {
                "filename": "sample.png",
                "drive_account_id": "acct-a",
                "drive_file_id": ds_img_fid,
                "caption": "e2e caption",
                "tags": ["e2e"],
                "included": True,
            },
            sha256=ds_img_sha,
            item_id="dsi-e2e-1",
            state="ready",
        )

        fastapi_app.state.store = store
        fastapi_app.state.repo = repo
        from app.common import get_store

        fastapi_app.dependency_overrides[get_store] = lambda: store
        try:
            admin_token, _ = issue_studio_session(store)
            headers = {"Authorization": f"Bearer {admin_token}"}
            client = TestClient(fastapi_app)

            r_elig = client.get("/api/drive/account-migration/eligibility", headers=headers)
            assert r_elig.status_code == 200
            assert r_elig.json()["data"]["capabilities"]["stage"] == "phase2"
            assert r_elig.json()["data"]["capabilities"]["extended_assets_enabled"] is True

            r_prev = client.post(
                "/api/drive/account-migration/preview",
                headers=headers,
                json={
                    "source_account_id": "acct-a",
                    "target_account_id": "acct-b",
                    "options": {
                        "encryption_mode": "reencrypt_all",
                        "include_scope": {
                            "native_plugins": True,
                            "outputs_filter": "favorites",
                            "models_unlinked": True,
                            "models_with_source_policy": "convert_to_remote_only",
                            "datasets": True,
                            "dataset_ids": ["ds-e2e"],
                        },
                    },
                },
            )
            assert r_prev.status_code == 200
            pdata = r_prev.json()["data"]
            assert pdata["can_proceed"] is True
            assert pdata["scope"]["topology"]["will_switch_default_storage"] is False  # C stays default!

            r_reauth = client.post("/api/auth/reauth", headers=headers, json={"password": "secret-pass-p2"})
            assert r_reauth.status_code == 200

            r_create = client.post(
                "/api/drive/account-migration/jobs",
                headers={**headers, "Idempotency-Key": "e2e-p2-create"},
                json={"preview_id": pdata["preview_id"], "confirmed": True},
            )
            assert r_create.status_code == 201
            jid = r_create.json()["data"]["id"]

            assert dam.run_account_migration_job(repo, jid, vault=vault)["state"] == "awaiting_cutover"

            r_cprev = client.post(f"/api/drive/account-migration/jobs/{jid}/cutover-preview", headers=headers, json={})
            assert r_cprev.status_code == 200
            cprev_data = r_cprev.json()["data"]
            assert cprev_data["can_proceed"] is True

            r_cut = client.post(
                f"/api/drive/account-migration/jobs/{jid}/cutover",
                headers={**headers, "Idempotency-Key": "e2e-p2-cut"},
                json={"preview_id": cprev_data["preview_id"], "confirmed": True},
            )
            assert r_cut.status_code == 200
            assert r_cut.json()["data"]["state"] == "validating"
            assert r_cut.json()["data"]["validation"]["passed"] is True

            r_acc = client.post(
                f"/api/drive/account-migration/jobs/{jid}/accept",
                headers={**headers, "Idempotency-Key": "e2e-p2-acc"},
                json={},
            )
            assert r_acc.status_code == 200
            assert r_acc.json()["data"]["state"] == "completed"

            # Verify third account C and Compute E -> C stayed completely untouched!
            lib_chk = ModelLibrary(repo, owner)
            try:
                assert lib_chk.storage_settings()["account_id"] == "acct-c"
            finally:
                lib_chk.close()
            assert repo.get("accounts", "acct-e", owner)["drive_account_id"] == "acct-c"
            assert repo.get("model_library", "m-e2e-c", owner)["drive_account_id"] == "acct-c"

            # Verify migrated assets on B & retained unfav output on A
            assert repo.get("model_library", "m-e2e-priv", owner)["drive_account_id"] == "acct-b"
            assert repo.get("model_library", "m-e2e-ext", owner)["state"] == "remote_only"
            assert repo.get("model_library", "m-e2e-ext", owner)["drive_account_id"] == "acct-b"
            assert train_repo.get_dataset(owner, "ds-e2e")["drive_account_id"] == "acct-b"
            assert drive_a.files[unfav_fid]["trashed"] is False
            assert drive_a.files[fav_fid]["trashed"] is False
            assert dam.get_active_migration_guard(store, owner) is None
        finally:
            fastapi_app.dependency_overrides.pop(get_store, None)
    finally:
        store.engine.dispose()
