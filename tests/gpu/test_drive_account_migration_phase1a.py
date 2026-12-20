"""Phase 1A tests for Google Drive cross-account migration (T04, T05, T07, T11 + HTTP/Worker/Watchdog).

Covers:
- T04: Three encryption modes (`preserve`, `encrypt_plaintext_only`, `reencrypt_all`) across mixed
       plaintext/ciphertext native workspace (`workflow`, `user`, `warmup`, `archived`), `plugins`
       (always plaintext), `outputs` (`all`/`favorites`/`none`), and `input` (`encrypted` vs `ephemeral`);
       controlled readonly key import (`confirm_key_import`), historical key duplicate import idempotency,
       B active key & backup confirmation preservation, key material collision rejection, mandatory
       missing-key & corrupt header blocking, optional unreadable output exclusion, superseded legacy
       plaintext retention, and B key rotation detection.
- T05: Pre-generated ID reconciliation on 409 Conflict, lost final upload response reconciliation
       (including stream readback when `sha256Checksum` is absent), 410 Gone expired resumable session
       recovery, and lost local staged ciphertext under `reencrypt_all` (freezing old attempt in
       `drive_account_migration_attempts`, cancelling old session URI via DELETE, never splicing new
       ciphertext onto old offset).
- T07: Pause & resume with source core-file drift (`SOURCE_DRIFTED`, never expanding frozen manifest)
       and verified-target drift (`TARGET_DRIFTED`); cancel preserving B isolated copies & imported
       readonly keys by default; `target_staged` cleanup-preview & cleanup trashing ONLY authorized
       unmodified `created` copies on B (`trashed=True`, zero `DELETE`), retaining `reused` objects,
       `metadata_only` items, user-modified target copies, B pre-existing sentinels, and ALL source A files.
- T11: Bounded resource metrics (`download_bytes`, `upload_bytes`, `readback_bytes`, `retry_count`,
       `peak_rss_bytes`, `peak_staging_bytes`, `staging_reconciled`), near-full local disk pause/resume,
       target B quota exhaustion pause/resume, symlink/path-escape rejection, Drive usage `_migration_staging`
       isolation, `local_storage` active-job protection + orphan cleanup, and lightweight Watchdog reclaim.
- HTTP Phase 1A API & strict phase capability gates (`copy_only` -> `copy_verified`, cutover & `source_trash`
       strictly blocked with 403 `MIGRATION_PHASE_DISABLED`, recent reauth, idempotency, zero secret leaks).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from app import local_storage, worker
from app.config import settings as app_settings
from app.db import (
    DriveAccountMigrationAttemptRow,
    DriveAccountMigrationGuardRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    Store,
)
from app.errors import APIError
from app.gpu import (
    account_lifecycle,
    drive_crypto,
    drive_encryption_config,
    drive_usage,
    native_outputs,
)
from app.gpu import drive_account_migration as dam
from app.gpu.accounts import AccountService
from app.gpu.drive import DriveStorage
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.repository import Repository
from app.main import app as fastapi_app
from app.security import encrypt_secret
from app.studio_sessions import issue_studio_session
from fastapi.testclient import TestClient
from sqlalchemy import select

from tests.gpu.mock_drive_v3 import MockDriveV3
from tests.studio_auth import issue_test_studio_session

OWNER = "owner-p1a"
SUBDIR = "native-comfy"
DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])


def _setup_env(tmp_path: Path, monkeypatch) -> tuple[Store, Repository, DriveVaultStore]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(app_settings, "data_dir", data_dir)
    monkeypatch.setattr(app_settings, "drive_vault_dir", None)
    monkeypatch.setenv("DRIVE_ACCOUNT_MIGRATION_STAGE", "phase1a")
    drive_usage.invalidate_drive_usage_cache()

    store = Store(f"sqlite:///{tmp_path / 'mig_phase1a.db'}")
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


# ---------------------------------------------------------------------------
# T04: Three encryption modes, mixed plain/cipher, controlled key import & isolation
# ---------------------------------------------------------------------------


def test_t04_three_modes_mixed_plain_cipher_and_controlled_key_import(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b1", "Target B1 (preserve/encrypt_plain)")
        _create_account(repo, "acct-b2", "Target B2 (reencrypt_all)")

        scope_a = VaultScope(OWNER, "acct-a", SUBDIR)
        scope_b1 = VaultScope(OWNER, "acct-b1", SUBDIR)
        scope_b2 = VaultScope(OWNER, "acct-b2", SUBDIR)

        # Source A has a rotated historical key (decrypt_only) + current active key
        kid_a_hist, mk_a_hist, backup_a_hist = _init_confirmed_active_key(
            store, vault, scope_a, policy_version=1
        )
        kid_a_act, mk_a_act, _ = _init_confirmed_active_key(
            store, vault, scope_a, policy_version=2
        )
        assert kid_a_hist != kid_a_act

        # Seed mixed plaintext + ciphertext on Source A
        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        layout_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)

        plain_wf_bytes = b'{"workflow":"plain-v1","nodes":[1,2,3]}'
        plain_wf_id = drive_a.put_file("plain_wf.json", layout_a["workflows"], plain_wf_bytes, mime="application/json")

        # Superseded legacy plaintext workflow + authoritative encrypted workflow (sealed with historical key!)
        legacy_wf_bytes = b'{"workflow":"old-plain"}'
        legacy_wf_id = drive_a.put_file("enc_wf.json", layout_a["workflows"], legacy_wf_bytes, mime="application/json")
        legacy_meta = drive_a.files[legacy_wf_id]

        enc_wf_plain = b'{"workflow":"authoritative-encrypted-v2"}'
        enc_wf_cipher = _seal_bytes(
            tmp_path,
            enc_wf_plain,
            mk=mk_a_hist,
            cat="workflow",
            relpath="enc_wf.json",
            mime="application/json",
            extra_meta={
                "supersedes": {
                    "file_id": legacy_wf_id,
                    "scope_digest": scope_a.digest,
                    "cat": "workflow",
                    "relpath": "enc_wf.json",
                    "version": legacy_meta["version"],
                    "md5": legacy_meta["md5Checksum"],
                    "size": len(legacy_wf_bytes),
                }
            },
        )
        enc_wf_dir = drive_a.mkdir("_enc_workflows", layout_a["user"])
        enc_wf_name = drive_crypto.generate_encrypted_filename()
        enc_wf_id = drive_a.put_file(
            enc_wf_name,
            enc_wf_dir,
            enc_wf_cipher,
            app_properties=drive_crypto.build_drive_app_properties("workflow", kid_a_hist),
        )

        # User settings, warmup, archived (encrypted with active key), output (plain + encrypted), input, plugin
        user_cfg_bytes = b'{"theme":"dark"}'
        drive_a.put_file("comfy.settings.json", layout_a["user"], user_cfg_bytes, mime="application/json")

        warmup_bytes = b'{"warmup":true}'
        drive_a.put_file("warm.json", layout_a["warmup"], warmup_bytes, mime="application/json")

        arch_plain = b'{"archived":1}'
        arch_cipher = _seal_bytes(
            tmp_path, arch_plain, mk=mk_a_act, cat="archived", relpath="old_arch.json", mime="application/json"
        )
        arch_enc_dir = drive_a.mkdir("_enc", layout_a["archived"])
        drive_a.put_file(
            drive_crypto.generate_encrypted_filename(),
            arch_enc_dir,
            arch_cipher,
            app_properties=drive_crypto.build_drive_app_properties("archived", kid_a_act),
        )

        out_plain_bytes = b"\x89PNG\r\n\x1a\n" + b"PLAIN_OUT" * 30
        drive_a.put_file("out_plain.png", layout_a["output"], out_plain_bytes, mime="image/png")

        out_enc_plain = b"ENCRYPTED_OUTPUT_PAYLOAD_" * 40
        out_enc_cipher = _seal_bytes(
            tmp_path, out_enc_plain, mk=mk_a_hist, cat="output", relpath="secret_art.bin"
        )
        out_enc_month = drive_a.ensure_path(["_enc", "2026-12"], root=layout_a["output"])
        out_enc_id = drive_a.put_file(
            drive_crypto.generate_encrypted_filename(),
            out_enc_month,
            out_enc_cipher,
            app_properties=drive_crypto.build_drive_app_properties("output", kid_a_hist),
        )

        inp_plain_bytes = b"INPUT_REF_BYTES_" * 20
        drive_a.put_file("ref.bin", layout_a["input"], inp_plain_bytes)

        plugin_manifest_bytes = b'{"schema":1,"plugins":["node-a"]}'
        drive_a.put_file("head.json", layout_a["plugins"], plugin_manifest_bytes, mime="application/json")

        # ---- 1. Mode `preserve` onto brand-new Target B1 ----
        drive_b1 = MockDriveV3(permission_id="perm-B1", user_email="b1@example.com")
        prev_preserve = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b1",
            options={
                "encryption_mode": "preserve",
                "target_new_write_encryption": False,
                "include_scope": {"native_input": True, "native_plugins": True, "outputs_filter": "all"},
            },
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b1.make_physical_drive_storage(repo, OWNER, account_id="acct-b1"),
            vault=vault,
        )
        assert prev_preserve["can_proceed"] is True
        # Legacy superseded plaintext is excluded from copy & retained on A!
        sup_list = prev_preserve["scope"]["superseded_plaintexts"]
        assert len(sup_list) == 1 and sup_list[0]["old_file_id"] == legacy_wf_id
        assert set(prev_preserve["scope"]["keys_to_import"]) == {kid_a_hist, kid_a_act}
        # 8 authoritative items (plain_wf, enc_wf, user_cfg, warmup, arch_enc, out_plain, out_enc, inp_ref, plugin_head -> 9 total minus legacy_wf = 9!)
        assert prev_preserve["estimates"]["total_files"] == 9
        assert prev_preserve["estimates"]["plaintext_landing_by_bucket"]["native_plugins"] == len(plugin_manifest_bytes)

        # Without confirm_key_import=True -> MUST be rejected (unconsented key import forbidden!)
        with pytest.raises(APIError) as exc_consent:
            dam.consume_preview_and_create_job(
                store,
                OWNER,
                preview_id=prev_preserve["preview_id"],
                idempotency_key="idem-no-consent",
                request_payload={"confirmed": True},
                phase_mode="copy_only",
                vault=vault,
            )
        assert exc_consent.value.code == "KEY_IMPORT_CONFIRMATION_REQUIRED"

        job_p = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev_preserve["preview_id"],
            idempotency_key="idem-preserve-ok",
            request_payload={"confirmed": True, "confirm_key_import": True},
            phase_mode="copy_only",
            vault=vault,
        )
        res_p = dam.run_account_migration_job(
            repo,
            job_p["id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b1.make_physical_drive_storage(repo, OWNER, account_id="acct-b1"),
            vault=vault,
        )
        assert res_p["state"] == "copy_verified"
        assert res_p["progress"]["completed_items"] == 9
        assert dam.get_active_migration_guard(store, OWNER) is None  # guard released on copy_verified!

        # Verify Source A completely untouched (ZERO non-GET calls on drive_a, legacy_wf still active!)
        assert all(r["method"] == "GET" for r in drive_a.request_log)
        assert drive_a.files[legacy_wf_id]["trashed"] is False

        # Verify B1 Vault imported both keys strictly as decrypt_only without backup_confirmed or active_key_id
        b1_vst = vault.get_status(scope_b1)
        assert b1_vst.active_key_id is None
        for kinfo in b1_vst.keys:
            assert kinfo.state == "decrypt_only"
            assert kinfo.backup_confirmed is False

        # Verify B1 staged copies: opaque names in _migration_staging/<job_id>, container parity for ciphertexts!
        p_items = dam.list_migration_job_items(store, OWNER, job_p["id"])["items"]
        b1_keyring = vault.get_keyring(scope_b1)
        for it in p_items:
            assert it["checkpoint"] == "verified"
            b_meta = drive_b1.files[it["new_file_id"]]
            b_bytes = drive_b1.get_bytes(it["new_file_id"])
            # Staged name never exposes business path
            assert "/" not in b_meta["name"]
            assert "plain_wf" not in b_meta["name"] and "head.json" not in b_meta["name"]
            if it["old_file_id"] == out_enc_id:
                assert hashlib.sha256(b_bytes).hexdigest() == hashlib.sha256(out_enc_cipher).hexdigest()
                assert b_meta["name"] != drive_a.files[out_enc_id]["name"]  # new UUID .cgsenc!
                tmp_dec = tmp_path / "check_preserve_dec"
                tmp_dec.write_bytes(b_bytes)
                opened = drive_crypto.decrypt_file(tmp_dec, b1_keyring, verify_only=True)
                assert opened.metadata.plain_sha256 == hashlib.sha256(out_enc_plain).hexdigest()
            elif it["old_file_id"] == plain_wf_id:
                assert b_bytes == plain_wf_bytes

        # ---- 2. Mode `encrypt_plaintext_only` on B1 (with B1's own confirmed active key + duplicate historical keys!) ----
        kid_b1_act, mk_b1_act, _ = _init_confirmed_active_key(store, vault, scope_b1, policy_version=1)
        # Re-importing historical keys that ALREADY exist in B1 MUST preserve B1's active key & backup_confirmed!
        prev_epo = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b1",
            options={
                "encryption_mode": "encrypt_plaintext_only",
                "include_scope": {"native_input": True, "native_plugins": True, "outputs_filter": "all"},
            },
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b1.make_physical_drive_storage(repo, OWNER, account_id="acct-b1"),
            vault=vault,
        )
        assert prev_epo["can_proceed"] is True
        assert prev_epo["scope"]["keys_to_import"] == []  # already present in B1!

        job_epo = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev_epo["preview_id"],
            idempotency_key="idem-epo-ok",
            request_payload={"confirmed": True},
            phase_mode="copy_only",
            vault=vault,
        )
        res_epo = dam.run_account_migration_job(
            repo,
            job_epo["id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b1.make_physical_drive_storage(repo, OWNER, account_id="acct-b1"),
            vault=vault,
        )
        assert res_epo["state"] == "copy_verified"
        b1_vst_after = vault.get_status(scope_b1)
        assert b1_vst_after.active_key_id == kid_b1_act
        assert next(k for k in b1_vst_after.keys if k.key_id == kid_b1_act).backup_confirmed is True

        epo_items = dam.list_migration_job_items(store, OWNER, job_epo["id"])["items"]
        for it in epo_items:
            b_bytes = drive_b1.get_bytes(it["new_file_id"])
            if it["category"] == "plugin":
                # Plugins are NEVER encrypted in any mode (§2.1)!
                assert b_bytes == plugin_manifest_bytes
                assert it["target_key_id"] is None
            elif it["old_file_id"] == plain_wf_id:
                assert it["target_key_id"] == kid_b1_act
                tmp_f = tmp_path / "epo_wf.cgsenc"
                tmp_f.write_bytes(b_bytes)
                opened = drive_crypto.decrypt_file(tmp_f, {kid_b1_act: mk_b1_act}, verify_only=True)
                assert opened.metadata.plain_sha256 == hashlib.sha256(plain_wf_bytes).hexdigest()
            elif it["old_file_id"] == enc_wf_id:
                # Existing ciphertext passed through with original key_id & container digest!
                assert it["target_key_id"] == kid_a_hist
                assert hashlib.sha256(b_bytes).hexdigest() == hashlib.sha256(enc_wf_cipher).hexdigest()

        # ---- 3. Mode `reencrypt_all` onto isolated Target B2 (zero A keys ever imported into B2!) ----
        drive_b2 = MockDriveV3(permission_id="perm-B2", user_email="b2@example.com")
        kid_b2_act, mk_b2_act, _ = _init_confirmed_active_key(store, vault, scope_b2, policy_version=1)

        prev_re = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b2",
            options={
                "encryption_mode": "reencrypt_all",
                "include_scope": {"native_input": True, "native_plugins": True, "outputs_filter": "all"},
            },
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b2.make_physical_drive_storage(repo, OWNER, account_id="acct-b2"),
            vault=vault,
        )
        assert prev_re["can_proceed"] is True
        assert prev_re["scope"]["keys_to_import"] == []

        job_re = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev_re["preview_id"],
            idempotency_key="idem-reenc-ok",
            request_payload={"confirmed": True},
            phase_mode="copy_only",
            vault=vault,
        )
        res_re = dam.run_account_migration_job(
            repo,
            job_re["id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b2.make_physical_drive_storage(repo, OWNER, account_id="acct-b2"),
            vault=vault,
        )
        assert res_re["state"] == "copy_verified"

        # B2 Vault MUST contain ONLY kid_b2_act (complete cryptographic isolation from A!)
        b2_vst = vault.get_status(scope_b2)
        assert [k.key_id for k in b2_vst.keys] == [kid_b2_act]

        re_items = dam.list_migration_job_items(store, OWNER, job_re["id"])["items"]
        for it in re_items:
            b_bytes = drive_b2.get_bytes(it["new_file_id"])
            if it["category"] == "plugin":
                assert b_bytes == plugin_manifest_bytes
            else:
                assert it["target_key_id"] == kid_b2_act
                tmp_f = tmp_path / f"re_{it['id']}.cgsenc"
                tmp_f.write_bytes(b_bytes)
                opened = drive_crypto.decrypt_file(tmp_f, {kid_b2_act: mk_b2_act}, verify_only=True)
                if it["old_file_id"] == enc_wf_id:
                    # Re-encrypted container bytes MUST differ from A's ciphertext, while plaintext matches 100%!
                    assert hashlib.sha256(b_bytes).hexdigest() != hashlib.sha256(enc_wf_cipher).hexdigest()
                    assert opened.metadata.plain_sha256 == hashlib.sha256(enc_wf_plain).hexdigest()
                    assert "supersedes" not in opened.metadata.raw
    finally:
        store.engine.dispose()


def test_t04_missing_key_corrupt_header_optional_exclusion_favorites_and_key_rotation(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        scope_a = VaultScope(OWNER, "acct-a", SUBDIR)
        scope_b = VaultScope(OWNER, "acct-b", SUBDIR)
        kid_a, mk_a, backup_a = _init_confirmed_active_key(store, vault, scope_a)
        kid_b, _, _ = _init_confirmed_active_key(store, vault, scope_b)

        # Lost key not in A's Vault!
        lost_mk = drive_crypto.generate_master_key()
        lost_kid = drive_crypto.key_id_hex(lost_mk)

        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-B", user_email="b@example.com")
        lay = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)

        # 1. Mandatory workspace missing-key -> hard blocker, CANNOT be bypassed with exclude_unreadable_optional!
        enc_wf_dir = drive_a.mkdir("_enc_workflows", lay["user"])
        missing_wf_cipher = _seal_bytes(
            tmp_path, b'{"x":1}', mk=lost_mk, cat="workflow", relpath="lost.json", mime="application/json"
        )
        missing_wf_id = drive_a.put_file(
            drive_crypto.generate_encrypted_filename(),
            enc_wf_dir,
            missing_wf_cipher,
            app_properties=drive_crypto.build_drive_app_properties("workflow", lost_kid),
        )
        prev_blk = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "preserve", "exclude_unreadable_optional": True},
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert prev_blk["can_proceed"] is False
        assert prev_blk["preview_id"] is None
        assert any(
            b["code"] == "MISSING_KEY" and b["status"] == "blocked_missing_key" and b["excludable"] is False
            for b in prev_blk["blockers"]
        )

        # Remove missing mandatory workflow, inject corrupt header in warmup/_enc -> CORRUPT_CIPHERTEXT blocker!
        del drive_a.files[missing_wf_id]
        warm_enc = drive_a.mkdir("_enc", lay["warmup"])
        corrupt_id = drive_a.put_file(
            drive_crypto.generate_encrypted_filename(),
            warm_enc,
            b"NOT_VALID_CGSENC_MAGIC" * 10,
            app_properties={"cgs_enc": "1", "cgs_cat": "warmup", "cgs_kid": kid_a},
        )
        prev_corrupt = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "preserve"},
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert prev_corrupt["can_proceed"] is False
        assert any(b["code"] == "CORRUPT_CIPHERTEXT" and b["status"] == "corrupt" for b in prev_corrupt["blockers"])
        del drive_a.files[corrupt_id]

        # 2. Optional output missing-key + favorites filter + affiliated sidecar!
        drive_a.put_file("ok_wf.json", lay["workflows"], b'{"ok":true}', mime="application/json")
        fav_img = drive_a.put_file("hero.png", lay["output"], b"\x89PNG\r\n\x1a\nFAV", mime="image/png")
        fav_sidecar = drive_a.put_file("hero.json", lay["output"], b'{"prompt":"cat"}', mime="application/json")
        assert fav_sidecar != fav_img
        unfav_img = drive_a.put_file("other.png", lay["output"], b"\x89PNG\r\n\x1a\nOTHER", mime="image/png")
        out_enc_dir = drive_a.ensure_path(["_enc", "2026-12"], root=lay["output"])
        unreadable_out_id = drive_a.put_file(
            drive_crypto.generate_encrypted_filename(),
            out_enc_dir,
            _seal_bytes(tmp_path, b"secret", mk=lost_mk, cat="output", relpath="lost_out.png", mime="image/png"),
            app_properties=drive_crypto.build_drive_app_properties("output", lost_kid),
        )
        native_outputs._save_favorites(store, OWNER, {fav_img})

        # Default preview blocks on unreadable optional output with excludable=True
        prev_opt_blk = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "reencrypt_all"},
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert prev_opt_blk["can_proceed"] is False
        assert any(b["code"] == "MISSING_KEY" and b["excludable"] is True for b in prev_opt_blk["blockers"])

        # Exclude unreadable optional + outputs_filter="favorites" -> succeeds, copies ONLY ok_wf + hero.png + hero.json!
        prev_opt_ok = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={
                "encryption_mode": "reencrypt_all",
                "exclude_unreadable_optional": True,
                "include_scope": {"outputs_filter": "favorites"},
            },
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert prev_opt_ok["can_proceed"] is True
        assert prev_opt_ok["estimates"]["total_files"] == 3
        assert prev_opt_ok["scope"]["retained_unreadable"][0]["old_file_id"] == unreadable_out_id
        assert unfav_img in prev_opt_ok["scope"]["retained_outputs_ids"]

        # 3. Rotate B's active key AFTER preview -> create_job MUST reject with KEY_VERSION_CHANGED!
        gen_rot = vault.generate_key(scope_b)
        vault.confirm_backup(scope_b, gen_rot.key_info.key_id, gen_rot.backup_json)
        vault.activate_key(scope_b, gen_rot.key_info.key_id)
        assert vault.get_status(scope_b).active_key_id != kid_b

        with pytest.raises(APIError) as exc_rot:
            dam.consume_preview_and_create_job(
                store,
                OWNER,
                preview_id=prev_opt_ok["preview_id"],
                idempotency_key="idem-rot-fail",
                request_payload={"confirmed": True},
                phase_mode="copy_only",
                vault=vault,
            )
        assert exc_rot.value.code == "KEY_VERSION_CHANGED"

        # 4. Import A's key into B and activate it -> reencrypt_all MUST block with KEY_ISOLATION_VIOLATION!
        vault.import_key(scope_b, backup_a)
        vault.confirm_backup(scope_b, kid_a, backup_a)
        vault.activate_key(scope_b, kid_a)
        drive_encryption_config._save_encryption_config(
            store,
            scope_b,
            {
                "enabled": True,
                "input_sync_policy": "encrypted",
                "policy_version": 2,
                "active_key_id": kid_a,
                "vault_initialized": True,
                "ever_enabled": True,
            },
        )
        prev_iso = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "reencrypt_all", "exclude_unreadable_optional": True},
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert prev_iso["can_proceed"] is False
        assert any(b["code"] == "KEY_ISOLATION_VIOLATION" for b in prev_iso["blockers"])
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# T05: 409 reconcile, lost final upload response, 410 session expiry, lost staged cipher
# ---------------------------------------------------------------------------


def test_t05_reconcile_409_lost_response_410_and_lost_staged_ciphertext_reencrypt(
    tmp_path: Path, monkeypatch
):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        scope_a = VaultScope(OWNER, "acct-a", SUBDIR)
        scope_b = VaultScope(OWNER, "acct-b", SUBDIR)
        kid_a, mk_a, _ = _init_confirmed_active_key(store, vault, scope_a)
        kid_b, mk_b, _ = _init_confirmed_active_key(store, vault, scope_b)

        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-B", user_email="b@example.com")
        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)

        # Multi-chunk encrypted file (> 512 KiB so resumable upload spans 3 x 256 KiB chunks!)
        big_plain = os.urandom(600 * 1024)
        big_cipher_a = _seal_bytes(
            tmp_path, big_plain, mk=mk_a, cat="output", relpath="big_video.mp4", mime="video/mp4"
        )
        out_enc_dir = drive_a.ensure_path(["_enc", "2026-12"], root=lay_a["output"])
        drive_a.put_file(
            drive_crypto.generate_encrypted_filename(),
            out_enc_dir,
            big_cipher_a,
            app_properties=drive_crypto.build_drive_app_properties("output", kid_a),
        )

        # ---- Scenario 1: Staged ciphertext lost mid-upload under `reencrypt_all`! ----
        prev1 = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "reencrypt_all"},
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        job1 = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev1["preview_id"],
            idempotency_key="idem-t05-1",
            request_payload={"confirmed": True},
            phase_mode="copy_only",
            vault=vault,
        )

        # Interrupt right after first 256 KiB chunk receives 308!
        class _SimulatedCrash(RuntimeError):
            pass

        hit_first_chunk = {"done": False}

        def _crash_after_first_chunk(ev: str, off: int) -> None:
            if ev == "after_chunk_308" and not hit_first_chunk["done"]:
                hit_first_chunk["done"] = True
                raise _SimulatedCrash("simulated crash at 256 KiB")

        with pytest.raises(_SimulatedCrash):
            dam.run_account_migration_job(
                repo,
                job1["id"],
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                vault=vault,
                upload_chunk_bytes=256 * 1024,
                upload_hook=_crash_after_first_chunk,
            )

        # Inspect attempt 1: confirmed_offset == 256 KiB, upload_session_ref encrypted in DB!
        with store.Session() as session:
            att1 = session.scalar(
                select(DriveAccountMigrationAttemptRow).where(
                    DriveAccountMigrationAttemptRow.job_id == job1["id"],
                    DriveAccountMigrationAttemptRow.attempt == 1,
                )
            )
            assert att1 is not None
            assert att1.confirmed_offset == 256 * 1024
            assert att1.upload_session_ref is not None
            assert "https://" not in att1.upload_session_ref  # strictly encrypted!
            old_staged = Path(att1.staged_path)
            old_digest = att1.target_digest
            old_fid = att1.new_file_id

        # Wipe local staged ciphertext & expire old lease so takeover happens!
        old_staged.unlink()
        with store.Session.begin() as session:
            jrow = session.get(DriveAccountMigrationJobRow, job1["id"])
            jrow.lease_until = datetime.now(timezone.utc) - timedelta(seconds=10)

        # Re-run: MUST freeze attempt 1 (`abandoned_inflight`), cancel old session via DELETE,
        # allocate attempt 2 with NEW file ID & NEW random ciphertext digest, and verify 100% plaintext parity!
        res1 = dam.run_account_migration_job(
            repo,
            job1["id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
            upload_chunk_bytes=256 * 1024,
        )
        assert res1["state"] == "copy_verified"

        with store.Session() as session:
            atts = list(
                session.scalars(
                    select(DriveAccountMigrationAttemptRow)
                    .where(DriveAccountMigrationAttemptRow.job_id == job1["id"])
                    .order_by(DriveAccountMigrationAttemptRow.attempt.asc())
                ).all()
            )
            assert len(atts) == 2
            assert atts[0].state == "abandoned_inflight"
            assert atts[0].meta_json.get("session_cancel_http_status") == 499
            assert atts[1].state == "completed"
            assert atts[1].new_file_id != old_fid
            assert atts[1].target_digest != old_digest  # random re-encryption produced distinct bytes!

            final_bytes = drive_b.get_bytes(atts[1].new_file_id)
            tmp_ver = tmp_path / "ver_t05_1.cgsenc"
            tmp_ver.write_bytes(final_bytes)
            opened = drive_crypto.decrypt_file(tmp_ver, {kid_b: mk_b}, verify_only=True)
            assert opened.metadata.plain_sha256 == hashlib.sha256(big_plain).hexdigest()

        # ---- Scenario 2: 410 expired session (with intact local staging) + 409 / lost final response + readback! ----
        drive_b2 = MockDriveV3(permission_id="perm-B2", user_email="b2@example.com")
        _create_account(repo, "acct-b2", "Target B2")
        scope_b2 = VaultScope(OWNER, "acct-b2", SUBDIR)
        _init_confirmed_active_key(store, vault, scope_b2)

        prev2 = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b2",
            options={"encryption_mode": "preserve", "target_new_write_encryption": True},
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b2.make_physical_drive_storage(repo, OWNER, account_id="acct-b2"),
            vault=vault,
        )
        job2 = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev2["preview_id"],
            idempotency_key="idem-t05-2",
            request_payload={"confirmed": True, "confirm_key_import": True},
            phase_mode="copy_only",
            vault=vault,
        )

        # Step 2a: Crash after 256 KiB chunk, keep local staged file intact, expire session on drive_b2 (410 Gone)!
        hit2 = {"done": False}

        def _crash_once(ev: str, off: int) -> None:
            if ev == "after_chunk_308" and not hit2["done"]:
                hit2["done"] = True
                raise _SimulatedCrash("pause mid-session")

        with pytest.raises(_SimulatedCrash):
            dam.run_account_migration_job(
                repo,
                job2["id"],
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b2.make_physical_drive_storage(repo, OWNER, account_id="acct-b2"),
                vault=vault,
                upload_chunk_bytes=256 * 1024,
                upload_hook=_crash_once,
            )

        for sid in list(drive_b2.sessions.keys()):
            drive_b2.expire_upload_session(sid)
        with store.Session.begin() as session:
            jrow2 = session.get(DriveAccountMigrationJobRow, job2["id"])
            jrow2.lease_until = datetime.now(timezone.utc) - timedelta(seconds=10)

        # Step 2b: Pre-populate pregen file on drive_b2 (simulating lost final response + 409 on next session init!)
        # AND strip sha256Checksum so independent stream readback is exercised!
        with store.Session() as session:
            att_j2 = session.scalar(
                select(DriveAccountMigrationAttemptRow).where(DriveAccountMigrationAttemptRow.job_id == job2["id"])
            )
            j2_row = session.get(DriveAccountMigrationJobRow, job2["id"])
            stg_folder_id = j2_row.publish_guard_json["staging_job_folder_id"]
            stg_name = att_j2.meta_json["staged_remote_name"]
            pregen_fid = att_j2.new_file_id

        drive_b2.put_file(
            stg_name,
            stg_folder_id,
            big_cipher_a,
            file_id=pregen_fid,
            app_properties=drive_crypto.build_drive_app_properties("output", kid_a),
        )
        drive_b2.files[pregen_fid].pop("sha256Checksum", None)

        res2 = dam.run_account_migration_job(
            repo,
            job2["id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b2.make_physical_drive_storage(repo, OWNER, account_id="acct-b2"),
            vault=vault,
            upload_chunk_bytes=256 * 1024,
        )
        assert res2["state"] == "copy_verified"
        assert res2["progress"]["readback_bytes"] >= len(big_cipher_a)

        # Verify NO second attempt / NO second file ID was allocated!
        with store.Session() as session:
            atts2 = list(
                session.scalars(
                    select(DriveAccountMigrationAttemptRow).where(DriveAccountMigrationAttemptRow.job_id == job2["id"])
                ).all()
            )
            assert len(atts2) == 1
            assert atts2[0].new_file_id == pregen_fid
            assert atts2[0].state == "completed"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# T07: Pause drift block, cancel isolation, and selective `target_staged` cleanup
# ---------------------------------------------------------------------------


def test_t07_pause_drift_cancel_and_selective_target_staged_cleanup(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        scope_a = VaultScope(OWNER, "acct-a", SUBDIR)
        kid_a, mk_a, _ = _init_confirmed_active_key(store, vault, scope_a)

        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-B", user_email="b@example.com")
        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        # Pre-existing unrelated sentinel file & trash on B and A!
        b_out = drive_b.ensure_path(["AI-Studio", OWNER, SUBDIR, "output"])
        b_sentinel = drive_b.put_file("existing_b.png", b_out, b"KEEP_ME_ON_B", mime="image/png")
        b_reused_obj = drive_b.put_file("reused_b.png", b_out, b"REUSED_ON_B", mime="image/png")
        a_trash_sentinel = drive_a.put_file("old_a_trash.png", lay_a["output"], b"A_TRASH", trashed=True)

        enc_wf_dir = drive_a.mkdir("_enc_workflows", lay_a["user"])
        drive_a.put_file(
            drive_crypto.generate_encrypted_filename(),
            enc_wf_dir,
            _seal_bytes(tmp_path, b'{"wf":1}', mk=mk_a, cat="workflow", relpath="w1.json", mime="application/json"),
            app_properties=drive_crypto.build_drive_app_properties("workflow", kid_a),
        )
        drive_a.put_file("out1.png", lay_a["output"], b"OUT_ONE_BYTES", mime="image/png")
        drive_a.put_file("out2.png", lay_a["output"], b"OUT_TWO_BYTES", mime="image/png")

        prev = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "preserve", "target_new_write_encryption": False},
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        job = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev["preview_id"],
            idempotency_key="idem-t07-create",
            request_payload={"confirmed": True, "confirm_key_import": True},
            phase_mode="copy_only",
            vault=vault,
        )

        # Copy first 2 items via max_items=2, then pause!
        step1 = dam.run_account_migration_job(
            repo,
            job["id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
            max_items=2,
        )
        assert step1["state"] == "queued"
        assert step1["progress"]["completed_items"] == 2

        paused = dam.pause_migration_job(
            store, OWNER, job["id"], idempotency_key="idem-t07-pause", expected_version=step1["version"]
        )
        assert paused["state"] == "paused"

        # During pause: ordinary business write allowed, account mutation & encryption config blocked (§4.2)
        dam.assert_no_active_account_migration(store, OWNER, account_id="acct-a", operation="business_write")
        with pytest.raises(APIError) as exc_mut:
            account_lifecycle.protect_encryption_account_mutation(AccountService(repo, OWNER), "acct-a")
        assert exc_mut.value.code == "ACCOUNT_MIGRATION_IN_PROGRESS"

        # 1. Add a new core workflow file on A while paused -> resume MUST block with SOURCE_DRIFTED!
        added_core_id = drive_a.put_file("sneaky_new.json", lay_a["workflows"], b'{"new":true}', mime="application/json")
        with pytest.raises(APIError) as exc_src_drift:
            dam.resume_migration_job(
                repo,
                OWNER,
                job["id"],
                idempotency_key="idem-t07-resume-1",
                expected_version=paused["version"],
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                vault=vault,
            )
        assert exc_src_drift.value.code == "SOURCE_DRIFTED"
        # Frozen item count MUST NOT expand!
        assert dam.list_migration_job_items(store, OWNER, job["id"])["total"] == 3
        del drive_a.files[added_core_id]

        # 2. User modifies one of the verified staged copies on B -> resume MUST block with TARGET_DRIFTED!
        items_now = dam.list_migration_job_items(store, OWNER, job["id"])["items"]
        done_items = [it for it in items_now if it["state"] == "done"]
        assert len(done_items) == 2
        untouched_created_fid = done_items[0]["new_file_id"]
        modified_created_fid = done_items[1]["new_file_id"]

        # Mutate modified_created_fid content & version on B!
        drive_b.content[modified_created_fid] = b"USER_EDITED_TARGET_BYTES"
        drive_b.files[modified_created_fid]["size"] = str(len(b"USER_EDITED_TARGET_BYTES"))
        drive_b.files[modified_created_fid]["sha256Checksum"] = hashlib.sha256(b"USER_EDITED_TARGET_BYTES").hexdigest()
        drive_b.files[modified_created_fid]["version"] = "99"

        with pytest.raises(APIError) as exc_tgt_drift:
            dam.resume_migration_job(
                repo,
                OWNER,
                job["id"],
                idempotency_key="idem-t07-resume-2",
                expected_version=paused["version"],
                source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
                vault=vault,
            )
        assert exc_tgt_drift.value.code == "TARGET_DRIFTED"

        # Seed a reused item and a metadata_only item on this job to verify cleanup retention rules!
        now_dt = datetime.now(timezone.utc)
        with store.Session.begin() as session:
            session.add(
                DriveAccountMigrationItemRow(
                    id="itm-reused-t07",
                    preview_id=prev["preview_id"],
                    job_id=job["id"],
                    owner_id=OWNER,
                    old_file_id="src-for-reused",
                    new_file_id=b_reused_obj,
                    bucket="models_unlinked",
                    target_origin="reused",
                    checkpoint="verified_reuse",
                    state="done",
                    created_at=now_dt,
                    updated_at=now_dt,
                )
            )
            session.add(
                DriveAccountMigrationItemRow(
                    id="itm-meta-t07",
                    preview_id=prev["preview_id"],
                    job_id=job["id"],
                    owner_id=OWNER,
                    old_file_id="src-for-meta",
                    new_file_id=None,
                    bucket="models_with_source",
                    target_origin="metadata_only",
                    checkpoint="reference_ready",
                    state="done",
                    created_at=now_dt,
                    updated_at=now_dt,
                )
            )

        # 3. Cancel job -> MUST retain B isolated copies AND imported readonly key by default!
        cancelled = dam.cancel_migration_job(
            repo,
            OWNER,
            job["id"],
            idempotency_key="idem-t07-cancel",
            expected_version=paused["version"],
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )
        assert cancelled["state"] == "cancelled"
        assert cancelled["finalization"]["target_staged_retained_by_default"] is True
        assert kid_a in cancelled["finalization"]["added_readonly_key_ids"]
        assert drive_b.files[untouched_created_fid]["trashed"] is False
        assert drive_b.files[modified_created_fid]["trashed"] is False
        # Imported decrypt_only key is preserved in B's Vault (§3.1 rule 3)
        assert kid_a in vault.get_keyring(VaultScope(OWNER, "acct-b", SUBDIR))

        # 4. Cleanup preview & execution (`target_staged`):
        #    ONLY untouched_created_fid is eligible! modified_created_fid, b_reused_obj, metadata_only,
        #    b_sentinel, and ALL Source A files MUST remain completely untouched!
        drive_a_reqs_before = len(drive_a.request_log)
        cprev = dam.preview_migration_cleanup(
            repo,
            OWNER,
            job["id"],
            action="target_staged",
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )
        eligible_fids = [e["new_file_id"] for e in cprev["eligible_items"]]
        assert eligible_fids == [untouched_created_fid]
        retained_by_fid = {r.get("new_file_id"): r["reason"] for r in cprev["retained_items"]}
        assert retained_by_fid[modified_created_fid] == "target_modified_after_creation"
        assert retained_by_fid[b_reused_obj] == "reused_object_retained"

        # Attempting to expand cleanup scope beyond eligible_items MUST fail with TRASH_SCOPE_RESTRICTED!
        with pytest.raises(APIError) as exc_expand:
            dam.execute_migration_cleanup(
                repo,
                OWNER,
                job["id"],
                preview_id=cprev["preview_id"],
                confirmed=True,
                idempotency_key="idem-t07-clean-bad",
                selected_file_ids=[untouched_created_fid, modified_created_fid],
                target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            )
        assert exc_expand.value.code == "TRASH_SCOPE_RESTRICTED"

        cres = dam.execute_migration_cleanup(
            repo,
            OWNER,
            job["id"],
            preview_id=cprev["preview_id"],
            confirmed=True,
            idempotency_key="idem-t07-clean-ok",
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
        )
        assert cres["trashed_file_ids"] == [untouched_created_fid]
        assert drive_b.files[untouched_created_fid]["trashed"] is True
        assert len(drive_b.deleted_calls) == 0  # NEVER permanent DELETE!
        # Modified copy, reused object, B sentinel, and staging dir (still holding modified copy) stay active!
        assert drive_b.files[modified_created_fid]["trashed"] is False
        assert drive_b.files[b_reused_obj]["trashed"] is False
        assert drive_b.files[b_sentinel]["trashed"] is False
        # ZERO requests made to Source A during target cleanup, and A's existing trash untouched!
        assert len(drive_a.request_log) == drive_a_reqs_before
        assert a_trash_sentinel in drive_a.files and len(drive_a.deleted_calls) == 0
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# T11: Bounded resources, near-full disk & quota pause, symlink guard, usage/watchdog isolation
# ---------------------------------------------------------------------------


def test_t11_bounded_resources_disk_quota_pause_symlink_and_system_isolation(
    tmp_path: Path, monkeypatch
):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")

        drive_a = MockDriveV3(permission_id="perm-A", user_email="a@example.com")
        # Start Target B with generous quota for preview, then tighten mid-run!
        drive_b = MockDriveV3(permission_id="perm-B", user_email="b@example.com", quota_limit=10 * 1024**3)
        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)

        # Seed a multi-chunk 1.1 MiB video + 15 small files
        big_video = os.urandom(1100 * 1024)
        drive_a.put_file("clip.mp4", lay_a["output"], big_video, mime="video/mp4")
        for idx in range(15):
            drive_a.put_file(f"wf_{idx:02d}.json", lay_a["workflows"], f'{{"idx":{idx}}}'.encode(), mime="application/json")

        prev = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"encryption_mode": "preserve"},
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        job = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev["preview_id"],
            idempotency_key="idem-t11",
            request_payload={"confirmed": True},
            phase_mode="copy_only",
            vault=vault,
        )

        # 1. Near-full local staging disk -> pauses cleanly BEFORE OOM or partial out-of-bounds write!
        paused_disk = dam.run_account_migration_job(
            repo,
            job["id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
            disk_usage_fn=lambda _p: DiskUsage(total=10**9, used=10**9 - 1024, free=1024),
        )
        assert paused_disk["state"] == "paused"
        assert paused_disk["progress"]["pause_reason"] == "INSUFFICIENT_STAGING_DISK"
        assert paused_disk["progress"]["staging_reconciled"] is True

        # Active/paused job local staging directory MUST be protected from `local_storage` orphan cleanup!
        active_stg = app_settings.data_dir / "migration-staging" / job["id"]
        active_stg.mkdir(parents=True, exist_ok=True)
        sentinel_local = active_stg / "keep.staged"
        sentinel_local.write_bytes(b"active-staged")
        os.utime(active_stg, (1000, 1000))
        os.utime(sentinel_local, (1000, 1000))

        orphan_stg = app_settings.data_dir / "migration-staging" / "migjob-finished-orphan"
        orphan_stg.mkdir(parents=True, exist_ok=True)
        orphan_file = orphan_stg / "stale.staged"
        orphan_file.write_bytes(b"stale-orphan")
        os.utime(orphan_stg, (1000, 1000))
        os.utime(orphan_file, (1000, 1000))

        prev_ls = local_storage.preview_local_storage_cleanup(store, OWNER, action="temp_and_orphans")
        assert prev_ls["item_count"] >= 1
        local_storage.execute_local_storage_cleanup(store, OWNER, action="temp_and_orphans")
        assert sentinel_local.exists()  # active/paused job untouched!
        assert not orphan_stg.exists()  # orphan job reclaimed!
        sentinel_local.unlink()

        # 2. Resume, then hit Target B Drive quota exhaustion -> pauses cleanly!
        dam.resume_migration_job(
            repo,
            OWNER,
            job["id"],
            idempotency_key="idem-t11-res1",
            expected_version=paused_disk["version"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        drive_b.quota_limit = 10  # 10 bytes quota -> insufficient!
        paused_quota = dam.run_account_migration_job(
            repo,
            job["id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        assert paused_quota["state"] == "paused"
        assert paused_quota["progress"]["pause_reason"] == "TARGET_QUOTA_INSUFFICIENT"

        # 3. Restore Target B quota, resume, and complete all 16 files!
        drive_b.quota_limit = 10 * 1024**3
        dam.resume_migration_job(
            repo,
            OWNER,
            job["id"],
            idempotency_key="idem-t11-res2",
            expected_version=paused_quota["version"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
        )
        done = dam.run_account_migration_job(
            repo,
            job["id"],
            source_storage=drive_a.make_physical_drive_storage(repo, OWNER, account_id="acct-a"),
            target_storage=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            vault=vault,
            upload_chunk_bytes=256 * 1024,
        )
        assert done["state"] == "copy_verified"
        prog = done["progress"]
        assert prog["completed_items"] == 16
        assert prog["download_bytes"] >= len(big_video)
        assert prog["upload_bytes"] >= len(big_video)
        assert prog["peak_rss_bytes"] > 0
        assert prog["peak_staging_bytes"] >= len(big_video)
        assert prog["staging_reconciled"] is True
        assert prog["staging_files_remaining"] == 0

        # 4. Verify Drive usage breakdown on B excludes `_migration_staging` from business categories
        #    and accounts it separately in `migration_staging` (§4.2)!
        usage_b = drive_usage.collect_drive_usage(
            repo,
            OWNER,
            force_refresh=True,
            drive=drive_b.make_physical_drive_storage(repo, OWNER, account_id="acct-b"),
            account_id="acct-b",
            strict_account=True,
        )
        assert usage_b["studio_total_bytes"] == 0  # ZERO pollution of active business categories!
        assert usage_b["migration_staging"]["count"] == 16
        assert usage_b["migration_staging"]["bytes"] >= len(big_video)
        assert usage_b["diagnostics"]["migration_staging_count"] == 16

        # 5. Symlink & path traversal rejection on local staging helpers
        from app.gpu.drive_account_migration_staging import _ItemTransferFailure, _prepare_item_staging_dir

        with pytest.raises(_ItemTransferFailure) as exc_path:
            _prepare_item_staging_dir("../escape", "item1")
        assert exc_path.value.code == "STAGING_PATH_INVALID"

        sym_target = tmp_path / "outside_dir"
        sym_target.mkdir()
        bad_link = app_settings.data_dir / "migration-staging" / "symjob"
        bad_link.parent.mkdir(parents=True, exist_ok=True)
        bad_link.symlink_to(sym_target)
        with pytest.raises(_ItemTransferFailure) as exc_sym:
            _prepare_item_staging_dir("symjob", "item1")
        assert exc_sym.value.code == "STAGING_SYMLINK_REJECTED"
        bad_link.unlink()

        # 6. Crash recovery during `prepare_job_keys` (after_vault_file_written before DB keys_ready)
        #    + input_sync_policy=ephemeral unscanned handling (§3.1 rule 3, §5.3)
        _create_account(repo, "acct-a-eph", "Source A Ephemeral")
        _create_account(repo, "acct-b-kp", "Target B KeyPrep Crash")
        scope_a_eph = VaultScope(OWNER, "acct-a-eph", SUBDIR)
        scope_b_kp = VaultScope(OWNER, "acct-b-kp", SUBDIR)
        kid_eph, mk_eph, _ = _init_confirmed_active_key(
            store, vault, scope_a_eph, input_sync_policy="ephemeral"
        )

        drive_a_eph = MockDriveV3(permission_id="perm-A-eph", user_email="aeph@example.com")
        drive_b_kp = MockDriveV3(permission_id="perm-B-kp", user_email="bkp@example.com")
        lay_eph = drive_a_eph.seed_native_layout(OWNER, subdir=SUBDIR)
        # Put an input file under ephemeral policy -> MUST be unscanned (NOT copied, NOT reported as zero)!
        drive_a_eph.put_file("do_not_scan.png", lay_eph["input"], b"EPHEMERAL_INPUT")
        eph_wf_enc = drive_a_eph.mkdir("_enc_workflows", lay_eph["user"])
        drive_a_eph.put_file(
            drive_crypto.generate_encrypted_filename(),
            eph_wf_enc,
            _seal_bytes(tmp_path, b'{"eph":1}', mk=mk_eph, cat="workflow", relpath="e.json", mime="application/json"),
            app_properties=drive_crypto.build_drive_app_properties("workflow", kid_eph),
        )

        prev_eph = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a-eph",
            target_account_id="acct-b-kp",
            options={"encryption_mode": "preserve", "target_new_write_encryption": False, "include_scope": {"native_input": True}},
            source_storage=drive_a_eph.make_physical_drive_storage(repo, OWNER, account_id="acct-a-eph"),
            target_storage=drive_b_kp.make_physical_drive_storage(repo, OWNER, account_id="acct-b-kp"),
            vault=vault,
        )
        assert prev_eph["can_proceed"] is True
        assert "native_input:ephemeral" in prev_eph["scope"]["unscanned_scopes"]
        assert prev_eph["estimates"]["total_files"] == 1  # ephemeral input excluded!

        job_kp = dam.consume_preview_and_create_job(
            store,
            OWNER,
            preview_id=prev_eph["preview_id"],
            idempotency_key="idem-kp-crash",
            request_payload={"confirmed": True, "confirm_key_import": True},
            phase_mode="copy_only",
            vault=vault,
        )

        class _VaultCrash(RuntimeError):
            pass

        crashed_once = {"hit": False}

        def _kp_fault(stage: str) -> None:
            if stage == "after_vault_file_written" and not crashed_once["hit"]:
                crashed_once["hit"] = True
                raise _VaultCrash("crash after Vault atomic write, before DB keys_ready=True")

        with pytest.raises(_VaultCrash):
            dam.run_account_migration_job(
                repo,
                job_kp["id"],
                source_storage=drive_a_eph.make_physical_drive_storage(repo, OWNER, account_id="acct-a-eph"),
                target_storage=drive_b_kp.make_physical_drive_storage(repo, OWNER, account_id="acct-b-kp"),
                vault=vault,
                key_fault_hook=_kp_fault,
            )

        # Expire lease & rerun: idempotent recovery reconciles pre_existing_target_key_ids and marks keys_ready!
        with store.Session.begin() as session:
            j_kp_row = session.get(DriveAccountMigrationJobRow, job_kp["id"])
            assert j_kp_row.key_prep_json.get("keys_ready") is False
            j_kp_row.lease_until = datetime.now(timezone.utc) - timedelta(seconds=10)

        done_kp = dam.run_account_migration_job(
            repo,
            job_kp["id"],
            source_storage=drive_a_eph.make_physical_drive_storage(repo, OWNER, account_id="acct-a-eph"),
            target_storage=drive_b_kp.make_physical_drive_storage(repo, OWNER, account_id="acct-b-kp"),
            vault=vault,
        )
        assert done_kp["state"] == "copy_verified"
        assert done_kp["key_prep"]["keys_ready"] is True
        # Net added_readonly_key_ids accurately reports kid_eph even though Vault write happened before the crash!
        assert done_kp["key_prep"]["added_readonly_key_ids"] == [kid_eph]
        assert vault.get_status(scope_b_kp).active_key_id is None
    finally:
        store.engine.dispose()


def test_watchdog_reclaims_stale_account_migration_without_heavy_imports(tmp_path: Path):
    """Watchdog reclaims expired `running` cross-account migration leases without importing heavy modules."""
    db_path = tmp_path / "wd_acct_mig.db"
    data_dir = tmp_path / "wd_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    store = Store(f"sqlite:///{db_path}")
    now_epoch = 1_800_000_000.0
    expired_dt = datetime.fromtimestamp(now_epoch - 30.0, tz=timezone.utc)
    created_dt = datetime.fromtimestamp(now_epoch - 120.0, tz=timezone.utc)

    with store.Session.begin() as session:
        from app.db import DriveAccountMigrationPreviewRow

        session.add(
            DriveAccountMigrationPreviewRow(
                id="prev-wd-1",
                owner_id=OWNER,
                kind="initial",
                job_id="job-wd-1",
                expires_at=created_dt + timedelta(minutes=15),
                consumed_at=created_dt,
                snapshot_digest="d",
                state="consumed",
                created_at=created_dt,
                updated_at=created_dt,
            )
        )
        session.add(
            DriveAccountMigrationJobRow(
                id="job-wd-1",
                owner_id=OWNER,
                preview_id="prev-wd-1",
                idempotency_key="ik-wd-1",
                request_hash="rh",
                source_account_id="acct-a",
                target_account_id="acct-b",
                subdir=SUBDIR,
                phase_mode="copy_only",
                state="running",
                lease_epoch=1,
                lease_token="expired-tok",
                lease_until=expired_dt,
                created_at=created_dt,
                updated_at=created_dt,
            )
        )
        session.add(
            DriveAccountMigrationGuardRow(
                owner_id=OWNER,
                job_id="job-wd-1",
                source_account_id="acct-a",
                target_account_id="acct-b",
                subdir=SUBDIR,
                guard_phase="active",
                created_at=created_dt,
                updated_at=created_dt,
            )
        )
    store.engine.dispose()

    api_dir = Path(__file__).resolve().parents[2] / "api"
    env = dict(os.environ)
    env["DATABASE_URL"] = f"sqlite:///{db_path}"
    env["DATA_DIR"] = str(data_dir)
    env["PYTHONPATH"] = str(api_dir)
    code = (
        "import json, sys\n"
        "from app.db import Store, DriveAccountMigrationJobRow, DriveAccountMigrationGuardRow\n"
        "from app.gpu.repository import Repository\n"
        "from app.gpu.scheduler_watchdog import WatchdogScheduler\n"
        f"store = Store({f'sqlite:///{db_path}'!r})\n"
        f"wd = WatchdogScheduler(Repository(store), clock=lambda: {now_epoch!r})\n"
        "res = wd.watchdog()\n"
        "with store.Session() as s:\n"
        "    j = s.get(DriveAccountMigrationJobRow, 'job-wd-1')\n"
        "    g = s.get(DriveAccountMigrationGuardRow, 'owner-p1a')\n"
        "    state, epoch, gphase = j.state, j.lease_epoch, g.guard_phase\n"
        "heavy = {k: (k in sys.modules) for k in ("
        "'app.gpu.drive_account_migration', 'app.gpu.model_library', 'app.gpu.drive_encryption_migration', "
        "'PIL', 'fastapi'"
        ")}\n"
        "print(json.dumps({'recovered': res['recovered'], 'state': state, 'epoch': epoch, 'gphase': gphase, 'heavy': heavy}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True, timeout=30)
    import json

    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["recovered"] >= 1
    assert out["state"] == "paused"
    assert out["epoch"] == 2
    assert out["gphase"] == "paused"
    assert all(v is False for v in out["heavy"].values())


# ---------------------------------------------------------------------------
# Phase 1A HTTP End-to-End Contract & Capability Gates
# ---------------------------------------------------------------------------


def test_phase1a_http_end_to_end_and_strict_phase_gates(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch)
    monkeypatch.setattr(app_settings, "studio_password", "secret-pass")
    monkeypatch.setattr(app_settings, "session_secret", "test-session-secret-mig-p1a")
    monkeypatch.setattr(app_settings, "studio_api_token", "static-tok")
    monkeypatch.setattr(app_settings, "oidc_enabled", False)
    monkeypatch.setattr(app_settings, "drive_encryption_reauth_max_age_seconds", 300)

    try:
        _create_account(repo, "acct-a", "Source A", owner_id="owner")
        _create_account(repo, "acct-b", "Target B", owner_id="owner")

        drive_a = MockDriveV3(permission_id="perm-http-A", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-http-B", user_email="b@example.com")
        lay_a = drive_a.seed_native_layout("owner", subdir=SUBDIR)
        drive_a.put_file("demo.json", lay_a["workflows"], b'{"http":true}', mime="application/json")
        drive_a.put_file("pic.png", lay_a["output"], b"\x89PNG\r\n\x1a\nHTTP", mime="image/png")

        orig_for_physical = DriveStorage.for_physical_account.__func__

        def _mock_for_physical(cls, r, oid, acct_id, **kwargs):
            from app.gpu.google import GoogleService

            mock_drv = drive_a if acct_id == "acct-a" else (drive_b if acct_id == "acct-b" else None)
            if mock_drv is None:
                raise AssertionError(f"unexpected account {acct_id}")
            cli = mock_drv.httpx_client()
            tok = next(iter(mock_drv.valid_access_tokens), "mock-access-token-1")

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

        monkeypatch.setattr(DriveStorage, "for_physical_account", classmethod(_mock_for_physical))

        fastapi_app.state.store = store
        fastapi_app.state.repo = repo
        from app.common import get_store

        fastapi_app.dependency_overrides[get_store] = lambda: store
        try:
            admin_token, _ = issue_studio_session(store)  # carries fresh interactive reauth!
            user_token = issue_test_studio_session(store, "owner", "user")
            headers = {"Authorization": f"Bearer {admin_token}"}
            non_admin_headers = {"Authorization": f"Bearer {user_token}"}

            client = TestClient(fastapi_app)

            # Non-admin rejected with 403
            assert client.get("/api/drive/account-migration/eligibility", headers=non_admin_headers).status_code == 403

            # 1. Eligibility reports phase1a capabilities
            r_elig = client.get("/api/drive/account-migration/eligibility", headers=headers)
            assert r_elig.status_code == 200
            assert "no-store" in r_elig.headers.get("cache-control", "")
            caps = r_elig.json()["data"]["capabilities"]
            assert caps["stage"] == "phase1a"
            assert caps["copy_enabled"] is True
            assert caps["copy_only_mode"] is True
            assert caps["cutover_enabled"] is False
            assert caps["colab_cpu_enabled"] is False
            assert caps["source_trash_enabled"] is False

            # 2. Preview -> Create Job (201 + 200 idempotent replay + 409 conflict)
            r_prev = client.post(
                "/api/drive/account-migration/preview",
                headers=headers,
                json={"source_account_id": "acct-a", "target_account_id": "acct-b", "encryption_mode": "preserve"},
            )
            assert r_prev.status_code == 200
            prev_id = r_prev.json()["data"]["preview_id"]
            assert prev_id

            r_create = client.post(
                "/api/drive/account-migration/jobs",
                headers={**headers, "Idempotency-Key": "http-create-1"},
                json={"preview_id": prev_id, "confirmed": True},
            )
            assert r_create.status_code == 201
            job_data = r_create.json()["data"]
            job_id = job_data["id"]
            assert job_data["phase_mode"] == "copy_only"

            r_replay = client.post(
                "/api/drive/account-migration/jobs",
                headers={**headers, "Idempotency-Key": "http-create-1"},
                json={"preview_id": prev_id, "confirmed": True},
            )
            assert r_replay.status_code == 200
            assert r_replay.json()["data"]["replayed"] is True

            # 3. Pause -> Resume -> Worker executes -> `copy_verified`!
            r_pause = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/pause",
                headers={**headers, "Idempotency-Key": "http-pause-1"},
                json={"expected_version": job_data["version"]},
            )
            assert r_pause.status_code == 200
            paused_data = r_pause.json()["data"]
            assert paused_data["state"] == "paused"

            r_resume = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/resume",
                headers={**headers, "Idempotency-Key": "http-resume-1"},
                json={"expected_version": paused_data["version"]},
            )
            assert r_resume.status_code == 200
            assert r_resume.json()["data"]["state"] == "queued"

            # Execute via worker entrypoint
            assert worker._run_drive_account_migration(store) is True

            r_job = client.get(f"/api/drive/account-migration/jobs/{job_id}", headers=headers)
            assert r_job.status_code == 200
            j_done = r_job.json()["data"]
            assert j_done["state"] == "copy_verified"
            assert j_done["available_actions"] == ["cleanup-preview"]
            # Zero secret/token/path leaks!
            raw_text = r_job.text
            assert "lease_token" not in raw_text
            assert "upload_session_ref" not in raw_text
            assert "staged_path" not in raw_text

            # 4. Cutover, transport-preview, validate, accept, AND `source_trash` cleanup MUST all return 403!
            for blocked_path, blocked_body in (
                (f"/api/drive/account-migration/jobs/{job_id}/cutover-preview", {}),
                (f"/api/drive/account-migration/jobs/{job_id}/cutover", {}),
                (f"/api/drive/account-migration/jobs/{job_id}/validate", {}),
                (f"/api/drive/account-migration/jobs/{job_id}/accept", {}),
                (f"/api/drive/account-migration/jobs/{job_id}/transport-preview", {}),
                (f"/api/drive/account-migration/jobs/{job_id}/cleanup-preview", {"action": "source_trash"}),
                (f"/api/drive/account-migration/jobs/{job_id}/cleanup", {"action": "source_trash", "preview_id": "x", "confirmed": True}),
            ):
                resp_blk = client.post(
                    blocked_path,
                    headers={**headers, "Idempotency-Key": f"blk-{blocked_path}"},
                    json=blocked_body,
                )
                assert resp_blk.status_code == 403, f"Expected 403 for {blocked_path}, got {resp_blk.status_code}"
                assert resp_blk.json()["code"] == "MIGRATION_PHASE_DISABLED"

            # 5. Confirmed `target_staged` cleanup works cleanly on `copy_verified` job!
            r_cprev = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/cleanup-preview",
                headers=headers,
                json={"action": "target_staged"},
            )
            assert r_cprev.status_code == 200
            cprev_data = r_cprev.json()["data"]
            assert cprev_data["eligible_count"] == 2

            r_clean = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/cleanup",
                headers={**headers, "Idempotency-Key": "http-clean-1"},
                json={
                    "action": "target_staged",
                    "preview_id": cprev_data["preview_id"],
                    "confirmed": True,
                },
            )
            assert r_clean.status_code == 200
            assert r_clean.json()["data"]["trashed_count"] == 2
            assert len(drive_b.deleted_calls) == 0
            assert all(req["method"] == "GET" for req in drive_a.request_log)
        finally:
            fastapi_app.dependency_overrides.clear()
    finally:
        store.engine.dispose()
