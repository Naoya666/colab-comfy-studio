"""Unit and recovery tests for Phase 4b Drive client-side encryption migration engine."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from collections import namedtuple
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from app.db import (
    DriveEncryptionItemRow,
    DriveEncryptionJobRow,
    DriveWorkspaceEntryRow,
    NativeOutputRedirectRow,
    Store,
    utcnow,
)
from app.errors import APIError
from app.gpu import (
    drive_crypto,
    drive_encryption_config,
    native,
    native_output_attribution,
    native_outputs,
    native_workflow_prefs,
)
from app.gpu import (
    drive_encryption_migration as dem,
)
from app.gpu import (
    drive_outputs_governance as dog,
)
from app.gpu.drive import DriveStorage, _DriveTransportError
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.repository import Repository
from app.security import decrypt_secret
from PIL import Image
from sqlalchemy import select

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner-4b"
OTHER_OWNER = "owner-other"
ACCOUNT_ID = "acc-mig-1"
SUBDIR = "native-comfy"
REPO_ROOT = Path(__file__).resolve().parents[2]
DECRYPT_SCRIPT = REPO_ROOT / "scripts" / "cgs_decrypt.py"

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


class _FakeGoogleService:
    def access_token(self, *_args: Any, **_kwargs: Any) -> str:
        return "mock-access-token-1"


def _make_png(color: tuple[int, int, int] = (40, 120, 200), size: tuple[int, int] = (96, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _make_storage(repo: Repository, mock_drive: MockDriveV3, *, owner_id: str = OWNER, account_id: str = ACCOUNT_ID) -> DriveStorage:
    client = mock_drive.httpx_client()
    return DriveStorage(
        {"id": "test-mig", "owner_id": owner_id, "account_id": account_id},
        repo,
        owner_id=owner_id,
        account_id=account_id,
        client=client,
        google=_FakeGoogleService(),
        sleeper=lambda _s: None,
    )


def _setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ENCRYPTION_KEY", "test-encryption-key-phase4b-0123456789")
    from app.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "drive_vault_dir", tmp_path / "vault")

    store = Store(f"sqlite:///{tmp_path / 'mig4b.db'}")
    repo = Repository(store)
    repo.create(
        "accounts",
        OWNER,
        {
            "account_id": ACCOUNT_ID,
            "provider": "google",
            "alias": "Main Drive",
            "enabled": True,
            "archived": False,
            "allow_allocation": True,
            "drive_enabled": True,
            "drive_connected": True,
            "is_default_drive": True,
        },
        record_id=ACCOUNT_ID,
    )
    repo.create(
        "credentials",
        OWNER,
        {
            "account_id": ACCOUNT_ID,
            "provider": "google",
            "purpose": "drive",
            "revoked": False,
            "auth_state": "healthy",
            "encrypted_refresh_token": "enc-refresh",
            "scope": "https://www.googleapis.com/auth/drive.file",
            "expires_at": 9999999999,
        },
        record_id=f"cred-drive-{ACCOUNT_ID}",
    )
    vault = DriveVaultStore(data_dir=tmp_path / "data")
    scope = VaultScope(OWNER, ACCOUNT_ID, SUBDIR)
    return store, repo, vault, scope


def _init_key_and_enable(repo: Repository, vault: DriveVaultStore, *, enable: bool = True) -> tuple[str, str]:
    gen = drive_encryption_config.generate_encryption_key(repo, OWNER, account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault)
    kid = gen["key"]["key_id"]
    backup_json = gen["backup_content"]
    drive_encryption_config.confirm_encryption_key_backup(
        repo, OWNER, key_id=kid, backup_content=backup_json, account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
    )
    st = drive_encryption_config.get_encryption_status(repo, OWNER, account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault)
    drive_encryption_config.update_encryption_config(
        repo,
        OWNER,
        expected_policy_version=st["policy_version"],
        confirmed=True,
        enabled=enable,
        active_key_id=kid,
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )
    return kid, backup_json


def _rotate_to_new_key(repo: Repository, vault: DriveVaultStore) -> tuple[str, str]:
    gen = drive_encryption_config.generate_encryption_key(repo, OWNER, account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault)
    kid = gen["key"]["key_id"]
    backup_json = gen["backup_content"]
    drive_encryption_config.confirm_encryption_key_backup(
        repo, OWNER, key_id=kid, backup_content=backup_json, account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
    )
    st = drive_encryption_config.get_encryption_status(repo, OWNER, account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault)
    drive_encryption_config.update_encryption_config(
        repo,
        OWNER,
        expected_policy_version=st["policy_version"],
        confirmed=True,
        active_key_id=kid,
        account_id=ACCOUNT_ID,
        subdir=SUBDIR,
        vault=vault,
    )
    return kid, backup_json


def test_full_roundtrip_encrypt_rekey_decrypt_and_offline_script_sha256(tmp_path, monkeypatch):
    """End-to-end encrypt -> rekey -> offline cgs_decrypt.py -> decrypt across all 6 categories with 100% SHA-256 parity."""
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    kid_v1, backup_v1 = _init_key_and_enable(repo, vault, enable=True)

    mock_drive = MockDriveV3()
    dirs = mock_drive.seed_native_layout(OWNER, subdir=SUBDIR)
    out_month = mock_drive.mkdir("2026-12", dirs["output"])

    # Seed files across ALL 6 categories (including PNG, non-media .txt sidecar, and 0-byte file!)
    png_bytes = _make_png((180, 90, 45))
    sidecar_txt = b"prompt: sunset over mountains\nseed: 42\n"
    empty_txt = b""
    wf_canvas = json.dumps({"id": "wf-1", "nodes": [{"id": 1, "type": "KSampler"}]}).encode("utf-8")
    wf_archived = json.dumps({"id": "wf-arch", "nodes": []}).encode("utf-8")
    wf_warmup = json.dumps({"1": {"class_type": "KSampler", "inputs": {}}}).encode("utf-8")
    input_png = _make_png((20, 200, 100), (64, 64))
    user_tpl = json.dumps({"templates": ["portrait"]}).encode("utf-8")

    out_png_id = mock_drive.put_file("art_01.png", out_month, png_bytes, mime="image/png")
    out_txt_id = mock_drive.put_file("art_01.txt", out_month, sidecar_txt, mime="text/plain")
    out_zero_id = mock_drive.put_file("empty.txt", out_month, empty_txt, mime="text/plain")
    wf_id = mock_drive.put_file("main.json", dirs["workflows"], wf_canvas, mime="application/json")
    arch_id = mock_drive.put_file("old.json", dirs["archived"], wf_archived, mime="application/json")
    warmup_id = mock_drive.put_file("api_main.json", dirs["warmup"], wf_warmup, mime="application/json")
    inp_id = mock_drive.put_file("ref.png", dirs["input"], input_png, mime="image/png")
    user_default_fid = mock_drive.find_path(["AI-Studio", OWNER, SUBDIR, "user", "default"])["id"]
    user_tpl_id = mock_drive.put_file("comfy.templates.json", user_default_fid, user_tpl, mime="application/json")

    expected_sha_by_rel = {
        ("output", "2026-12/art_01.png"): hashlib.sha256(png_bytes).hexdigest(),
        ("output", "2026-12/art_01.txt"): hashlib.sha256(sidecar_txt).hexdigest(),
        ("output", "2026-12/empty.txt"): hashlib.sha256(empty_txt).hexdigest(),
        ("workflow", "main.json"): hashlib.sha256(wf_canvas).hexdigest(),
        ("archived", "old.json"): hashlib.sha256(wf_archived).hexdigest(),
        ("warmup", "api_main.json"): hashlib.sha256(wf_warmup).hexdigest(),
        ("input", "ref.png"): hashlib.sha256(input_png).hexdigest(),
        ("user", "default/comfy.templates.json"): hashlib.sha256(user_tpl).hexdigest(),
    }

    # Seed Studio DB metadata referencing out_png_id and warmup_id
    native_outputs._save_favorites(store, OWNER, {out_png_id})
    native_outputs.set_native_output_imgbed(
        store,
        OWNER,
        out_png_id,
        {"remote_id": "ib/art_01.png", "url": "https://img.example.com/art_01.png"},
    )
    attr_doc = native_output_attribution._load_attr_doc(store, OWNER)
    attr_doc["by_file_id"][out_png_id] = {
        "workflow_key": "comfy:main.json",
        "origin": "create",
        "drive_account_id": ACCOUNT_ID,
    }
    native_output_attribution._save_attr_doc(store, OWNER, attr_doc)
    native_workflow_prefs.update_prefs(
        repo,
        OWNER,
        {"items": [{"source": "comfy", "path": "main.json", "cover_asset_id": f"native:{out_png_id}"}]},
        drive_account_id=ACCOUNT_ID,
    )
    native_workflow_prefs.upsert_cached_api_doc(
        repo,
        OWNER,
        "api_main.json",
        {"1": {"class_type": "KSampler", "inputs": {}}},
        file_id=warmup_id,
        drive_account_id=ACCOUNT_ID,
    )

    storage = _make_storage(repo, mock_drive)
    try:
        # ---- Phase A: ENCRYPT ----
        prev_enc = dem.create_migration_preview(
            repo,
            OWNER,
            direction="encrypt",
            history_input_mode="encrypt",
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            drive=storage,
            vault=vault,
        )
        assert prev_enc["confirmable"] is True
        assert prev_enc["pagination_complete"] is True
        assert prev_enc["total_files"] == 8
        assert prev_enc["per_category"]["output"]["count"] == 3  # PNG + .txt sidecar + 0-byte .txt!

        job_enc, created = dem.start_migration_job(
            repo,
            OWNER,
            preview_id=prev_enc["preview_id"],
            confirmed=True,
            idempotency_key="idem-enc-all",
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            vault=vault,
        )
        assert created is True
        assert job_enc["state"] == "queued"

        res_enc = dem.run_migration_job(repo, job_enc["id"], drive=storage, vault=vault)
        assert res_enc["state"] == "completed"
        assert res_enc["progress"]["completed_items"] == 8
        assert res_enc["progress"]["failed_items"] == 0
        assert res_enc["progress"]["conflict_items"] == 0
        assert "trash_retention_notice" in res_enc["progress"]
        # ZERO permanent deletes; all 8 originals trashed!
        assert mock_drive.deleted_calls == []
        for orig_id in (out_png_id, out_txt_id, out_zero_id, wf_id, arch_id, warmup_id, inp_id, user_tpl_id):
            assert mock_drive.files[orig_id]["trashed"] is True

        # Verify encrypted files on Drive have ONLY spec appProperties and UUID .cgsenc names
        enc_png_id = dog.resolve_output_redirect(store, OWNER, out_png_id, max_hops=1)
        assert enc_png_id != out_png_id
        enc_png_meta = mock_drive.files[enc_png_id]
        assert enc_png_meta["name"].endswith(".cgsenc")
        assert enc_png_meta["mimeType"] == "application/octet-stream"
        assert enc_png_meta["appProperties"] == {"cgs_enc": "1", "cgs_cat": "output", "cgs_kid": kid_v1}
        assert "art_01" not in enc_png_meta["name"]
        # Verify favorites, imgbed, attribution, cover, warmup API cache & workspace entries migrated!
        assert enc_png_id in native_outputs._load_favorites(store, OWNER)
        assert native_outputs.get_native_output_imgbed(store, OWNER, enc_png_id)["remote_id"] == "ib/art_01.png"
        assert native_output_attribution.load_attribution_map(store, OWNER)[enc_png_id]["workflow_key"] == "comfy:main.json"
        assert native_workflow_prefs.load_prefs(repo, OWNER, ACCOUNT_ID)["items"]["comfy:main.json"]["cover_asset_id"] == f"native:{enc_png_id}"
        enc_warmup_item = next(it for it in res_enc["items"] if it["old_file_id"] == warmup_id)
        assert native_workflow_prefs.get_cached_api_doc(repo, OWNER, "api_main.json", drive_account_id=ACCOUNT_ID)["file_id"] == enc_warmup_item["new_file_id"]
        # Security check: upload_session_ref NEVER appears anywhere in serialized response!
        assert "upload_session_ref" not in json.dumps(res_enc)

        # ---- Phase B: REKEY (v1 -> v2) ----
        kid_v2, backup_v2 = _rotate_to_new_key(repo, vault)
        assert kid_v2 != kid_v1

        prev_rekey = dem.create_migration_preview(
            repo, OWNER, direction="rekey", account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        assert prev_rekey["confirmable"] is True
        assert prev_rekey["total_files"] == 8
        assert prev_rekey["target_key_id"] == kid_v2

        job_rekey, _ = dem.start_migration_job(
            repo,
            OWNER,
            preview_id=prev_rekey["preview_id"],
            confirmed=True,
            idempotency_key="idem-rekey-v2",
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            vault=vault,
        )
        res_rekey = dem.run_migration_job(repo, job_rekey["id"], drive=storage, vault=vault)
        assert res_rekey["state"] == "completed"
        assert res_rekey["progress"]["completed_items"] == 8
        assert mock_drive.deleted_calls == []

        # Redirect chain compressed directly to 1 hop: out_png_id -> rekeyed_png_id!
        rekey_png_id = dog.resolve_output_redirect(store, OWNER, out_png_id, max_hops=1)
        assert rekey_png_id != enc_png_id
        assert dog.resolve_output_redirect(store, OWNER, enc_png_id, max_hops=1) == rekey_png_id
        assert mock_drive.files[rekey_png_id]["appProperties"]["cgs_kid"] == kid_v2
        assert mock_drive.files[enc_png_id]["trashed"] is True

        # ---- Phase B2: Independent offline recovery via scripts/cgs_decrypt.py ----
        dl_dir = tmp_path / "offline_in"
        restore_dir = tmp_path / "offline_out"
        dl_dir.mkdir()
        for it in res_rekey["items"]:
            nfid = it["new_file_id"]
            (dl_dir / mock_drive.files[nfid]["name"]).write_bytes(mock_drive.content[nfid])
        k1_file = tmp_path / "v1.key"
        k2_file = tmp_path / "v2.key"
        k1_file.write_text(backup_v1, encoding="utf-8")
        k2_file.write_text(backup_v2, encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(DECRYPT_SCRIPT),
                "decrypt",
                "--key-file",
                str(k1_file),
                "--key-file",
                str(k2_file),
                "--input",
                str(dl_dir),
                "--output",
                str(restore_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.returncode == 0
        cat_roots = {
            "output": restore_dir / "output",
            "workflow": restore_dir / "user" / "default" / "workflows",
            "archived": restore_dir / "workflows-archived",
            "warmup": restore_dir / "warmup",
            "input": restore_dir / "input",
            "user": restore_dir / "user",
        }
        for (cat, rel), exp_sha in expected_sha_by_rel.items():
            restored_p = cat_roots[cat] / rel
            assert restored_p.is_file(), f"Missing offline restored file {restored_p}"
            assert hashlib.sha256(restored_p.read_bytes()).hexdigest() == exp_sha

        # ---- Phase C: DECRYPT rollback ----
        prev_dec = dem.create_migration_preview(
            repo, OWNER, direction="decrypt", account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        assert prev_dec["confirmable"] is True
        assert prev_dec["total_files"] == 8

        # Must require confirm_plaintext_exposure=True!
        with pytest.raises(APIError) as exc_dec_gate:
            dem.start_migration_job(
                repo,
                OWNER,
                preview_id=prev_dec["preview_id"],
                confirmed=True,
                idempotency_key="idem-dec-fail",
                confirm_plaintext_exposure=False,
                account_id=ACCOUNT_ID,
                subdir=SUBDIR,
                vault=vault,
            )
        assert exc_dec_gate.value.status == 422
        assert exc_dec_gate.value.code == "PLAINTEXT_EXPOSURE_CONFIRMATION_REQUIRED"

        job_dec, _ = dem.start_migration_job(
            repo,
            OWNER,
            preview_id=prev_dec["preview_id"],
            confirmed=True,
            idempotency_key="idem-dec-ok",
            confirm_plaintext_exposure=True,
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            vault=vault,
        )
        res_dec = dem.run_migration_job(repo, job_dec["id"], drive=storage, vault=vault)
        assert res_dec["state"] == "completed"
        assert res_dec["progress"]["completed_items"] == 8
        assert mock_drive.deleted_calls == []

        # Verify restored plaintext Drive files match original SHA-256 100%!
        dec_png_id = dog.resolve_output_redirect(store, OWNER, out_png_id, max_hops=1)
        assert dog.resolve_output_redirect(store, OWNER, enc_png_id, max_hops=1) == dec_png_id
        assert dog.resolve_output_redirect(store, OWNER, rekey_png_id, max_hops=1) == dec_png_id
        assert hashlib.sha256(mock_drive.content[dec_png_id]).hexdigest() == expected_sha_by_rel[("output", "2026-12/art_01.png")]
        assert mock_drive.files[dec_png_id]["name"] == "art_01.png"
        assert mock_drive.files[dec_png_id]["mimeType"] == "image/png"
        assert dec_png_id in native_outputs._load_favorites(store, OWNER)
        assert native_workflow_prefs.load_prefs(repo, OWNER, ACCOUNT_ID)["items"]["comfy:main.json"]["cover_asset_id"] == f"native:{dec_png_id}"

        # Check every restored non-output file matches original bytes & workspace entry
        for it in res_dec["items"]:
            cat = it["category"]
            rel = it["relpath"]
            nfid = it["new_file_id"]
            assert hashlib.sha256(mock_drive.content[nfid]).hexdigest() == expected_sha_by_rel[(cat, rel)]
            assert mock_drive.files[it["old_file_id"]]["trashed"] is True

        with store.Session() as session:
            ws_entries = session.scalars(
                select(DriveWorkspaceEntryRow).where(
                    DriveWorkspaceEntryRow.owner_id == OWNER,
                    DriveWorkspaceEntryRow.account_id == ACCOUNT_ID,
                )
            ).all()
        assert len(ws_entries) == 5  # workflow, archived, warmup, input, user
        assert all(w.encrypted is False for w in ws_entries)
    finally:
        storage.client.close()
        store.engine.dispose()


def test_preview_guards_pagination_supersedes_conflicts_reserved_dir_and_history_input(tmp_path, monkeypatch):
    """Verify preview blocks incomplete pagination, detects supersedes/conflicts/reserved dirs, and gates history input trash."""
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    kid, _ = _init_key_and_enable(repo, vault, enable=True)
    _, mk = vault.get_active_key(scope)

    mock_drive = MockDriveV3()
    dirs = mock_drive.seed_native_layout(OWNER, subdir=SUBDIR)
    enc_wf_dir = mock_drive.mkdir("_enc_workflows", dirs["user"])

    # 1. Reserved dir collision: file literally named `_enc` inside `output/`
    mock_drive.put_file("_enc", dirs["output"], b"user-file", mime="text/plain")
    # 2. Superseded legacy plaintext workflow + valid newer ciphertext with `supersedes`
    plain_sup_id = mock_drive.put_file("sup.json", dirs["workflows"], b'{"v":1}', mime="application/json")
    sup_meta = mock_drive.files[plain_sup_id]
    ct_sup = drive_crypto.encrypt_bytes(
        b'{"v":2}',
        mk=mk,
        cat="workflow",
        relpath="sup.json",
        mime="application/json",
        extra_meta={
            "supersedes": {
                "scope_digest": scope.digest,
                "cat": "workflow",
                "relpath": "sup.json",
                "file_id": plain_sup_id,
                "version": sup_meta["version"],
                "remote_version": f"v={sup_meta['version']}|md5={sup_meta['md5Checksum']}|sz={sup_meta['size']}",
                "md5": sup_meta["md5Checksum"],
            }
        },
    )
    mock_drive.put_file(
        drive_crypto.generate_encrypted_filename(),
        enc_wf_dir,
        ct_sup,
        app_properties=drive_crypto.build_drive_app_properties("workflow", kid),
    )
    sup_meta.update(headRevisionId="plain-rev-1", version="2")
    # 3. Coexistence conflict (no supersedes proof)
    mock_drive.put_file("conflict.json", dirs["workflows"], b'{"plain":true}', mime="application/json")
    ct_conf = drive_crypto.encrypt_bytes(b'{"enc":true}', mk=mk, cat="workflow", relpath="conflict.json", mime="application/json")
    mock_drive.put_file(
        drive_crypto.generate_encrypted_filename(),
        enc_wf_dir,
        ct_conf,
        app_properties=drive_crypto.build_drive_app_properties("workflow", kid),
    )
    # 4. History input file + normal workflow
    inp_id = mock_drive.put_file("pose.png", dirs["input"], _make_png(), mime="image/png")
    normal_wf_id = mock_drive.put_file("clean.json", dirs["workflows"], b'{"clean":1}', mime="application/json")

    storage = _make_storage(repo, mock_drive)
    try:
        # Incomplete pagination -> confirmable=False, start rejected 409!
        prev_trunc = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault, max_pages_per_folder=0
        )
        assert prev_trunc["pagination_complete"] is False
        assert prev_trunc["confirmable"] is False
        with pytest.raises(APIError) as exc_trunc:
            dem.start_migration_job(
                repo, OWNER, preview_id=prev_trunc["preview_id"], confirmed=True, idempotency_key="idem-trunc", account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
            )
        assert exc_trunc.value.status == 409
        assert exc_trunc.value.code == "PREVIEW_NOT_CONFIRMABLE"

        # Normal encrypt preview with history_input_mode="keep"
        prev_keep = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", history_input_mode="keep", account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        assert prev_keep["confirmable"] is True
        assert prev_keep["skipped_history_input_count"] == 1
        assert prev_keep["total_files"] == 1  # ONLY clean.json! sup.json, conflict.json, _enc, pose.png excluded!
        reasons = {c["reason"] for c in prev_keep["conflicts"]}
        assert "reserved_dir_name_collision" in reasons
        assert "superseded_legacy_plaintext" in reasons
        assert "coexistence_conflict" in reasons

        # Scope expansion rejection (passing file_id outside preview manifest)
        with pytest.raises(APIError) as exc_exp:
            dem.start_migration_job(
                repo,
                OWNER,
                preview_id=prev_keep["preview_id"],
                confirmed=True,
                idempotency_key="idem-scope-exp",
                selected_file_ids=[normal_wf_id, inp_id],
                account_id=ACCOUNT_ID,
                subdir=SUBDIR,
                vault=vault,
            )
        assert exc_exp.value.status == 409
        assert exc_exp.value.code == "PREVIEW_SCOPE_EXPANSION_FORBIDDEN"

        # history_input_mode="trash" requires explicit confirm_trash_history_input=True
        prev_trash_in = dem.create_migration_preview(
            repo,
            OWNER,
            direction="encrypt",
            categories=["input"],
            history_input_mode="trash",
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            drive=storage,
            vault=vault,
        )
        assert prev_trash_in["total_files"] == 1
        assert prev_trash_in["estimated_extra_cloud_bytes"] == 0
        with pytest.raises(APIError) as exc_tin:
            dem.start_migration_job(
                repo,
                OWNER,
                preview_id=prev_trash_in["preview_id"],
                confirmed=True,
                idempotency_key="idem-tin-no-auth",
                confirm_trash_history_input=False,
                account_id=ACCOUNT_ID,
                subdir=SUBDIR,
                vault=vault,
            )
        assert exc_tin.value.status == 422
        assert exc_tin.value.code == "TRASH_INPUT_CONFIRMATION_REQUIRED"

        job_tin, created1 = dem.start_migration_job(
            repo,
            OWNER,
            preview_id=prev_trash_in["preview_id"],
            confirmed=True,
            idempotency_key="idem-tin-auth",
            confirm_trash_history_input=True,
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            vault=vault,
        )
        assert created1 is True
        # Idempotency replay returns same job without duplicating!
        job_tin_dup, created2 = dem.start_migration_job(
            repo,
            OWNER,
            preview_id=prev_trash_in["preview_id"],
            confirmed=True,
            idempotency_key="idem-tin-auth",
            confirm_trash_history_input=True,
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            vault=vault,
        )
        assert created2 is False
        assert job_tin_dup["id"] == job_tin["id"]

        res_tin = dem.run_migration_job(repo, job_tin["id"], drive=storage, vault=vault)
        assert res_tin["state"] == "completed"
        assert mock_drive.files[inp_id]["trashed"] is True
        assert mock_drive.deleted_calls == []

        # Missing key blocks decrypt preview!
        other_mk = drive_crypto.generate_master_key()
        other_kid = drive_crypto.key_id_hex(other_mk)
        ct_unknown = drive_crypto.encrypt_bytes(b"secret", mk=other_mk, cat="warmup", relpath="missing.json", mime="application/json")
        enc_w_dir = mock_drive.mkdir("_enc", dirs["warmup"])
        mock_drive.put_file(
            drive_crypto.generate_encrypted_filename(),
            enc_w_dir,
            ct_unknown,
            app_properties=drive_crypto.build_drive_app_properties("warmup", other_kid),
        )
        prev_dec_blocked = dem.create_migration_preview(
            repo, OWNER, direction="decrypt", categories=["warmup"], account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        assert prev_dec_blocked["confirmable"] is False
        assert len(prev_dec_blocked["missing_keys"]) == 1
        assert prev_dec_blocked["missing_keys"][0]["key_id"] == other_kid
        assert any(r["code"] == "DECRYPT_UNREADABLE_SOURCES" for r in prev_dec_blocked["blocking_reasons"])
    finally:
        storage.client.close()
        store.engine.dispose()


def test_quota_and_vps_disk_gates_pause_without_emptying_trash(tmp_path, monkeypatch):
    """Quota or VPS local disk shortfall pauses cleanly without emptying Drive trash, and resumes to completion."""
    store, repo, vault, _ = _setup_env(tmp_path, monkeypatch)
    _init_key_and_enable(repo, vault, enable=True)

    payload = b"Q" * 16_384
    mock_drive = MockDriveV3(quota_limit=len(payload) + 100)  # Too small for encrypted container + original!
    dirs = mock_drive.seed_native_layout(OWNER, subdir=SUBDIR)
    fid = mock_drive.put_file("big.bin", dirs["output"], payload, mime="application/octet-stream")
    storage = _make_storage(repo, mock_drive)
    try:
        prev = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", categories=["output"], account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        assert prev["quota"]["sufficient"] is False

        job, _ = dem.start_migration_job(
            repo, OWNER, preview_id=prev["preview_id"], confirmed=True, idempotency_key="idem-quota", account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
        )

        # 1. VPS disk gate triggers BEFORE staging!
        paused_disk = dem.run_migration_job(
            repo,
            job["id"],
            drive=storage,
            vault=vault,
            disk_usage_fn=lambda _p: _DiskUsage(total=1024, used=1000, free=24),
        )
        assert paused_disk["state"] == "paused"
        assert paused_disk["progress"]["pause_reason"] == "VPS_DISK_INSUFFICIENT"
        assert mock_drive.deleted_calls == []
        assert mock_drive.files[fid]["trashed"] is False

        # 2. Resume with plenty of VPS disk -> stages file, then hits Drive quota gate!
        dem.control_migration_job(repo, OWNER, job["id"], action="resume")
        paused_quota = dem.run_migration_job(
            repo,
            job["id"],
            drive=storage,
            vault=vault,
            disk_safety_margin_bytes=0,
        )
        assert paused_quota["state"] == "paused"
        assert paused_quota["progress"]["pause_reason"] == "DRIVE_QUOTA_INSUFFICIENT"
        assert mock_drive.deleted_calls == []  # NEVER auto-empties trash!
        assert paused_quota["items"][0]["checkpoint"] == "staged"

        # 3. Increase Drive quota & resume -> completes cleanly from `staged`!
        mock_drive.quota_limit = 100 * 1024**3
        dem.control_migration_job(repo, OWNER, job["id"], action="resume")
        done = dem.run_migration_job(repo, job["id"], drive=storage, vault=vault, disk_safety_margin_bytes=0)
        assert done["state"] == "completed"
        assert done["progress"]["completed_items"] == 1
        assert mock_drive.files[fid]["trashed"] is True
        assert mock_drive.deleted_calls == []
    finally:
        storage.client.close()
        store.engine.dispose()


def test_resumable_upload_encrypted_session_ref_resume_and_final_chunk_lost_response(tmp_path, monkeypatch):
    """Multi-chunk resumable upload encrypts upload_session_ref in DB, resumes from 308 offset, and reconciles lost final response."""
    store, repo, vault, _ = _setup_env(tmp_path, monkeypatch)
    _init_key_and_enable(repo, vault, enable=True)

    # 600 KiB payload -> 3 resumable chunks at 256 KiB granularity
    big_plain = bytes((i % 251 for i in range(600 * 1024)))
    mock_drive = MockDriveV3(strict_chunk_alignment=True)
    dirs = mock_drive.seed_native_layout(OWNER, subdir=SUBDIR)
    fid1 = mock_drive.put_file("clip1.bin", dirs["output"], big_plain, mime="application/octet-stream")
    fid2 = mock_drive.put_file("clip2.bin", dirs["output"], b"lost-final-response-payload" * 400, mime="application/octet-stream")
    storage = _make_storage(repo, mock_drive)
    try:
        prev = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", categories=["output"], account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        job, _ = dem.start_migration_job(
            repo, OWNER, preview_id=prev["preview_id"], confirmed=True, idempotency_key="idem-resumable", account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
        )

        # Wrap storage._request to:
        # (a) fail chunk #2 of clip1 with _DriveTransportError (after chunk #1 confirmed 256 KiB)
        # (b) let final chunk of clip2 succeed on Drive, then raise _DriveTransportError (lost final response!)
        orig_req = storage._request
        put_calls_clip1 = 0
        fail_clip1_once = True
        fail_clip2_final_once = True
        seen_put_ranges: list[str] = []

        def _faulty_request(method: str, url: str, **kwargs: Any):
            nonlocal put_calls_clip1, fail_clip1_once, fail_clip2_final_once
            headers = kwargs.get("headers") or {}
            crange = str(headers.get("Content-Range") or "")
            if method.upper() == "PUT" and "upload_id=" in url:
                seen_put_ranges.append(crange)
                if fail_clip1_once and crange.startswith("bytes 262144-"):
                    put_calls_clip1 += 1
                    fail_clip1_once = False
                    raise _DriveTransportError("simulated disconnect on chunk 2")
                if fail_clip2_final_once and "/1" in crange and crange.startswith("bytes 0-"):
                    # Actually execute final PUT on MockDriveV3, THEN drop the response!
                    resp = orig_req(method, url, **kwargs)
                    if resp.status_code in {200, 201}:
                        fail_clip2_final_once = False
                        raise _DriveTransportError("simulated lost response after Drive persisted final chunk")
                    return resp
            return orig_req(method, url, **kwargs)

        monkeypatch.setattr(storage, "_request", _faulty_request)

        # Run 1: clip1 fails on chunk 2 (preserving encrypted upload_session_ref + confirmed_offset=262144),
        #        clip2 experiences lost final-chunk response -> reconciles by pre-allocated ID and succeeds!
        res1 = dem.run_migration_job(
            repo, job["id"], drive=storage, vault=vault, upload_chunk_bytes=256 * 1024, disk_safety_margin_bytes=0
        )
        assert res1["state"] == "partial"
        it1_pub = next(it for it in res1["items"] if it["old_file_id"] == fid1)
        it2_pub = next(it for it in res1["items"] if it["old_file_id"] == fid2)
        assert it1_pub["state"] == "failed"
        assert it1_pub["confirmed_offset"] == 262144
        assert it2_pub["state"] == "done"  # Reconciled lost final-chunk response seamlessly!
        assert "upload_session_ref" not in json.dumps(res1)

        # Inspect DB row directly to prove upload_session_ref IS stored encrypted via encrypt_secret!
        with store.Session() as session:
            db_it1 = session.get(DriveEncryptionItemRow, it1_pub["id"])
            assert db_it1 is not None
            assert db_it1.upload_session_ref is not None
            assert "https://" not in db_it1.upload_session_ref
            assert "upload_id=" not in db_it1.upload_session_ref
            decrypted_uri = decrypt_secret(db_it1.upload_session_ref)
            assert decrypted_uri.startswith("https://") and "upload_id=" in decrypted_uri

        # Run 2: retry-failed resumes clip1 from 262144 via 308 probe (no re-upload of chunk 0!)
        seen_put_ranges.clear()
        dem.control_migration_job(repo, OWNER, job["id"], action="retry-failed")
        res2 = dem.run_migration_job(
            repo, job["id"], drive=storage, vault=vault, upload_chunk_bytes=256 * 1024, disk_safety_margin_bytes=0
        )
        assert res2["state"] == "completed"
        assert res2["progress"]["completed_items"] == 2
        # Verify probe `bytes */...` followed by chunk starting at 262144 (never re-sent `bytes 0-262143/...`)!
        assert any(r.startswith("bytes */") for r in seen_put_ranges)
        assert any(r.startswith("bytes 262144-") for r in seen_put_ranges)
        assert not any(r.startswith("bytes 0-262143/") for r in seen_put_ranges)

        # Verify clip1 and clip2 decrypted bytes match originals with zero duplicate files on Drive
        all_keys = vault.get_keyring(VaultScope(OWNER, ACCOUNT_ID, SUBDIR))
        for orig_fid, orig_bytes in ((fid1, big_plain), (fid2, b"lost-final-response-payload" * 400)):
            nfid = dog.resolve_output_redirect(store, OWNER, orig_fid, max_hops=1)
            _opened, dec = drive_crypto.decrypt_bytes(mock_drive.content[nfid], all_keys)
            assert dec == orig_bytes
    finally:
        storage.client.close()
        store.engine.dispose()


def test_checkpoint_crash_recovery_source_drift_404_lock_loss_and_empty_dirs(tmp_path, monkeypatch):
    """Verify crash recovery across checkpoints, source-drift protection, 404!=success, lock-loss pause, watchdog recovery, and empty-dir cleanup."""
    store, repo, vault, _ = _setup_env(tmp_path, monkeypatch)
    _init_key_and_enable(repo, vault, enable=True)

    mock_drive = MockDriveV3()
    dirs = mock_drive.seed_native_layout(OWNER, subdir=SUBDIR)
    empty_sub_keep = mock_drive.mkdir("empty-legacy-keep", dirs["output"])
    empty_sub_trash = mock_drive.mkdir("empty-legacy-trash", dirs["output"])

    fid_crash = mock_drive.put_file("crash.txt", dirs["output"], b"crash-safe-content", mime="text/plain")
    fid_drift = mock_drive.put_file("drift.txt", dirs["output"], b"original-v1", mime="text/plain")
    fid_404 = mock_drive.put_file("vanish.txt", dirs["output"], b"will-404", mime="text/plain")
    fid_lock = mock_drive.put_file("lock.txt", dirs["output"], b"lock-protected", mime="text/plain")
    storage = _make_storage(repo, mock_drive)
    try:
        prev = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", categories=["output"], account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        assert {d["folder_id"] for d in prev["empty_dirs"]} == {empty_sub_keep, empty_sub_trash}

        # Empty dir trashing requires confirm_trash_empty_dirs=True
        with pytest.raises(APIError) as exc_ed:
            dem.start_migration_job(
                repo,
                OWNER,
                preview_id=prev["preview_id"],
                confirmed=True,
                idempotency_key="idem-ed-no-auth",
                empty_dir_ids=[empty_sub_trash],
                confirm_trash_empty_dirs=False,
                account_id=ACCOUNT_ID,
                subdir=SUBDIR,
                vault=vault,
            )
        assert exc_ed.value.status == 422

        # ---- 1. Crash recovery at every checkpoint + watchdog stale-lease reclaim ----
        job_c, _ = dem.start_migration_job(
            repo,
            OWNER,
            preview_id=prev["preview_id"],
            confirmed=True,
            idempotency_key="idem-crash-1",
            selected_file_ids=[fid_crash],
            empty_dir_ids=[empty_sub_trash],
            confirm_trash_empty_dirs=True,
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            vault=vault,
        )
        crash_stages = ["after_id_allocated", "after_staged", "after_uploaded", "after_verified", "after_metadata_migrated", "after_source_trashed"]
        for target_stage in crash_stages:
            class _SimulatedProcessCrash(BaseException):
                pass

            def _crash_hook(stage: str, _it: DriveEncryptionItemRow, wanted: str = target_stage):
                if stage == wanted:
                    raise _SimulatedProcessCrash(f"crash at {wanted}")

            with pytest.raises(_SimulatedProcessCrash):
                dem.run_migration_job(
                    repo, job_c["id"], drive=storage, vault=vault, checkpoint_hook=_crash_hook, disk_safety_margin_bytes=0
                )
            # Simulate expired lease -> watchdog safely reclaims job to paused!
            with store.Session.begin() as session:
                jrow = session.get(DriveEncryptionJobRow, job_c["id"])
                assert jrow is not None and jrow.state == "running"
                jrow.lease_until = utcnow() - timedelta(seconds=10)
            reclaimed = dem.reclaim_stale_migration_jobs(store)
            assert reclaimed == 1
            st_paused = dem.get_migration_job(store, OWNER, job_c["id"])
            assert st_paused["state"] == "paused"
            assert st_paused["progress"]["pause_reason"] == "LEASE_EXPIRED_RECOVERED"
            dem.control_migration_job(repo, OWNER, job_c["id"], action="resume")

        final_c = dem.run_migration_job(repo, job_c["id"], drive=storage, vault=vault, disk_safety_margin_bytes=0)
        assert final_c["state"] == "completed"
        assert final_c["progress"]["empty_dirs_trashed"] == [empty_sub_trash]
        assert mock_drive.files[empty_sub_trash]["trashed"] is True
        assert mock_drive.files[empty_sub_keep]["trashed"] is False
        # Exactly one redirect row created (idempotent across crashes!)
        with store.Session() as session:
            redirs = session.scalars(
                select(NativeOutputRedirectRow).where(
                    NativeOutputRedirectRow.owner_id == OWNER,
                    NativeOutputRedirectRow.old_file_id == fid_crash,
                )
            ).all()
        assert len(redirs) == 1

        # ---- 2. Source externally modified before source_trashed -> conflict, original NOT trashed! ----
        prev2 = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", categories=["output"], account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        job_d, _ = dem.start_migration_job(
            repo,
            OWNER,
            preview_id=prev2["preview_id"],
            confirmed=True,
            idempotency_key="idem-drift-404",
            selected_file_ids=[fid_drift, fid_404],
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            vault=vault,
        )

        def _drift_and_404_hook(stage: str, it: DriveEncryptionItemRow):
            if stage == "before_source_trashed" and it.old_file_id == fid_drift:
                # External client modifies source file before trash!
                mock_drive.files[fid_drift]["version"] = "99"
            if stage == "before_source_trashed" and it.old_file_id == fid_404:
                # Source vanishes (404) before trash -> 404 is NOT success!
                mock_drive.files.pop(fid_404, None)

        res_d = dem.run_migration_job(
            repo, job_d["id"], drive=storage, vault=vault, checkpoint_hook=_drift_and_404_hook, disk_safety_margin_bytes=0
        )
        assert res_d["state"] == "failed"
        assert res_d["progress"]["conflict_items"] == 2
        it_drift = next(it for it in res_d["items"] if it["old_file_id"] == fid_drift)
        it_404 = next(it for it in res_d["items"] if it["old_file_id"] == fid_404)
        assert it_drift["state"] == "conflict" and it_drift["error_code"] == "SOURCE_VERSION_CHANGED"
        assert mock_drive.files[fid_drift]["trashed"] is False  # Original preserved!
        assert it_404["state"] == "conflict" and it_404["error_code"] == "SOURCE_NOT_FOUND_BEFORE_TRASH"

        # ---- 3. Workspace write lock lost mid-job -> pauses immediately, NEVER trashes source! ----
        prev3 = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", categories=["output"], account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        job_l, _ = dem.start_migration_job(
            repo,
            OWNER,
            preview_id=prev3["preview_id"],
            confirmed=True,
            idempotency_key="idem-lock-loss",
            selected_file_ids=[fid_lock],
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            vault=vault,
        )

        def _steal_lock_hook(stage: str, _it: DriveEncryptionItemRow):
            if stage == "before_source_trashed":
                # Simulate workspace lock stolen / expired!
                key = native._workspace_lock_key(OWNER)
                store.update("settings", key, {"lock_id": "other-holder", "expires_at": 1.0}, OWNER)

        res_l = dem.run_migration_job(
            repo, job_l["id"], drive=storage, vault=vault, checkpoint_hook=_steal_lock_hook, disk_safety_margin_bytes=0
        )
        assert res_l["state"] == "paused"
        assert res_l["progress"]["pause_reason"] == "WORKSPACE_LOCK_LOST"
        assert mock_drive.files[fid_lock]["trashed"] is False  # Did NOT trash after losing lock!

        # Cross-owner control rejected with 404; owner cancel cleans up cleanly
        with pytest.raises(APIError) as exc_other:
            dem.control_migration_job(repo, OTHER_OWNER, job_l["id"], action="cancel")
        assert exc_other.value.status == 404

        cancelled = dem.control_migration_job(repo, OWNER, job_l["id"], action="cancel")
        assert cancelled["state"] == "cancelled"
        assert dem.active_staging_job_ids(store) == set()
    finally:
        storage.client.close()
        store.engine.dispose()


def test_staged_file_missing_rewinds_and_never_reuses_old_upload_session(tmp_path, monkeypatch):
    """If staged file disappears before upload completes, wipe old upload_session_ref, rewind to id_allocated, and re-seal cleanly."""
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    _init_key_and_enable(repo, vault, enable=True)

    payload = b"S" * (300 * 1024)
    mock_drive = MockDriveV3(strict_chunk_alignment=True)
    dirs = mock_drive.seed_native_layout(OWNER, subdir=SUBDIR)
    fid = mock_drive.put_file("staged_lost.bin", dirs["output"], payload, mime="application/octet-stream")
    storage = _make_storage(repo, mock_drive)
    try:
        prev = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", categories=["output"], account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        job, _ = dem.start_migration_job(
            repo, OWNER, preview_id=prev["preview_id"], confirmed=True, idempotency_key="idem-staged-lost", account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
        )

        # Fail chunk 2 once so upload_session_ref is persisted, then unlink staged_path on disk!
        orig_req = storage._request
        fail_once = True

        def _fail_chunk2(method: str, url: str, **kwargs: Any):
            nonlocal fail_once
            crange = str((kwargs.get("headers") or {}).get("Content-Range") or "")
            if fail_once and method.upper() == "PUT" and crange.startswith("bytes 262144-"):
                fail_once = False
                raise _DriveTransportError("disconnect before final chunk")
            return orig_req(method, url, **kwargs)

        monkeypatch.setattr(storage, "_request", _fail_chunk2)
        r1 = dem.run_migration_job(repo, job["id"], drive=storage, vault=vault, upload_chunk_bytes=256 * 1024, disk_safety_margin_bytes=0)
        assert r1["state"] == "failed"

        with store.Session() as session:
            it_row = session.scalar(select(DriveEncryptionItemRow).where(DriveEncryptionItemRow.job_id == job["id"]))
            assert it_row is not None
            assert it_row.staged_path is not None
            old_session_ref = it_row.upload_session_ref
            assert old_session_ref is not None
            Path(it_row.staged_path).unlink()

        # Retry 1 detects missing staged file -> wipes old session & rewinds to id_allocated
        dem.control_migration_job(repo, OWNER, job["id"], action="retry-failed")
        r2 = dem.run_migration_job(repo, job["id"], drive=storage, vault=vault, upload_chunk_bytes=256 * 1024, disk_safety_margin_bytes=0)
        assert r2["state"] == "failed"
        assert r2["items"][0]["error_code"] == "STAGED_FILE_MISSING"
        assert r2["items"][0]["checkpoint"] == "id_allocated"
        assert r2["items"][0]["confirmed_offset"] == 0
        with store.Session() as session:
            it_row2 = session.scalar(select(DriveEncryptionItemRow).where(DriveEncryptionItemRow.job_id == job["id"]))
            assert it_row2 is not None and it_row2.upload_session_ref is None

        # Retry 2 re-stages fresh ciphertext and uploads cleanly from 0 using same pre-allocated file ID!
        dem.control_migration_job(repo, OWNER, job["id"], action="retry-failed")
        r3 = dem.run_migration_job(repo, job["id"], drive=storage, vault=vault, upload_chunk_bytes=256 * 1024, disk_safety_margin_bytes=0)
        assert r3["state"] == "completed"
        assert mock_drive.files[fid]["trashed"] is True
        nfid = r3["items"][0]["new_file_id"]
        _opened, dec = drive_crypto.decrypt_bytes(mock_drive.content[nfid], vault.get_keyring(scope))
        assert dec == payload
    finally:
        storage.client.close()
        store.engine.dispose()


def test_start_guards_expired_preview_policy_drift_active_session_and_concurrency_1(tmp_path, monkeypatch):
    """Verify preview expiration, policy_version drift, active session conflict, idempotency conflict, and concurrency-1 picker."""
    store, repo, vault, _ = _setup_env(tmp_path, monkeypatch)
    _init_key_and_enable(repo, vault, enable=True)

    mock_drive = MockDriveV3()
    dirs = mock_drive.seed_native_layout(OWNER, subdir=SUBDIR)
    mock_drive.put_file("one.txt", dirs["output"], b"hello", mime="text/plain")
    storage = _make_storage(repo, mock_drive)
    try:
        prev1 = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", categories=["output"], account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        prev2 = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", categories=["output"], account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )

        # 1. Expired preview rejected
        key_p1 = dem._preview_setting_id(prev1["preview_id"])
        p1_doc = store.get("settings", key_p1, OWNER)
        assert p1_doc is not None
        store.update("settings", key_p1, {**p1_doc, "expires_at": "2020-01-01T00:00:00+00:00"}, OWNER)
        with pytest.raises(APIError) as exc_exp:
            dem.start_migration_job(
                repo, OWNER, preview_id=prev1["preview_id"], confirmed=True, idempotency_key="idem-exp", account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
            )
        assert exc_exp.value.code == "PREVIEW_EXPIRED"

        # 2. Active instance blocks start
        repo.create(
            "instances",
            OWNER,
            {"state": "ready", "native_drive_account_id": ACCOUNT_ID},
            record_id="inst-active-1",
        )
        with pytest.raises(APIError) as exc_act:
            dem.start_migration_job(
                repo, OWNER, preview_id=prev2["preview_id"], confirmed=True, idempotency_key="idem-act", account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
            )
        assert exc_act.value.status == 409
        assert exc_act.value.code == "ACTIVE_SESSION_CONFLICT"
        repo.update("instances", "inst-active-1", {"state": "deleted", "runtime_deleted": True}, OWNER)

        # 3. Policy version drift after preview rejected
        st = drive_encryption_config.get_encryption_status(repo, OWNER, account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault)
        drive_encryption_config.update_encryption_config(
            repo,
            OWNER,
            expected_policy_version=st["policy_version"],
            confirmed=True,
            input_sync_policy="ephemeral",
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            vault=vault,
        )
        with pytest.raises(APIError) as exc_pv:
            dem.start_migration_job(
                repo, OWNER, preview_id=prev2["preview_id"], confirmed=True, idempotency_key="idem-pv", account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
            )
        assert exc_pv.value.status == 409
        assert exc_pv.value.code == "POLICY_VERSION_CONFLICT"

        # 4. Fresh preview + start + idempotency conflict with different preview_id + concurrency-1 picker
        prev3 = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", categories=["output"], account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        job3, created = dem.start_migration_job(
            repo, OWNER, preview_id=prev3["preview_id"], confirmed=True, idempotency_key="idem-shared-key", account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
        )
        assert created is True
        assert dem.pick_next_queued_migration_job_id(store) == job3["id"]

        with pytest.raises(APIError) as exc_ic:
            dem.start_migration_job(
                repo, OWNER, preview_id=prev2["preview_id"], confirmed=True, idempotency_key="idem-shared-key", account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault
            )
        assert exc_ic.value.status == 409
        assert exc_ic.value.code == "IDEMPOTENCY_CONFLICT"

        # While job3 is running, concurrency-1 picker returns None!
        with store.Session.begin() as session:
            jrow = session.get(DriveEncryptionJobRow, job3["id"])
            assert jrow is not None
            jrow.state = "running"
        assert dem.pick_next_queued_migration_job_id(store) is None
    finally:
        storage.client.close()
        store.engine.dispose()


def test_real_drive_async_version_bump_with_stable_head_revision_id_and_real_rev_drift_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Phase 5a regression: real Google Drive v3 bumps `file.version` asynchronously after upload
    and on read (`viewedByMeTime`) without modifying bytes or `headRevisionId`.

    - When `headRevisionId` + checksums + size + parents + appProperties remain identical,
      bare `version` increments MUST NOT trigger false `TARGET_VERSION_DRIFT_BEFORE_TRASH`
      or `SOURCE_VERSION_CHANGED`.
    - When `headRevisionId` actually changes (real external content overwrite), migration MUST
      still fail closed and preserve the original file.
    """
    store, repo, vault, _ = _setup_env(tmp_path, monkeypatch)
    _init_key_and_enable(repo, vault, enable=True)
    mock_drive = MockDriveV3()
    dirs = mock_drive.seed_native_layout(OWNER, subdir=SUBDIR)
    storage = _make_storage(repo, mock_drive)
    try:
        fid_ok = mock_drive.put_file("async_bump_ok.png", dirs["output"], _make_png((20, 40, 60)), mime="image/png")
        fid_rev_drift = mock_drive.put_file("real_rev_drift.png", dirs["output"], _make_png((80, 90, 100)), mime="image/png")
        mock_drive.files[fid_ok]["headRevisionId"] = "rev-src-ok-1"
        mock_drive.files[fid_rev_drift]["headRevisionId"] = "rev-src-drift-1"

        prev = dem.create_migration_preview(
            repo, OWNER, direction="encrypt", categories=["output"], account_id=ACCOUNT_ID, subdir=SUBDIR, drive=storage, vault=vault
        )
        job, _ = dem.start_migration_job(
            repo,
            OWNER,
            preview_id=prev["preview_id"],
            confirmed=True,
            idempotency_key="idem-head-rev-phase5a",
            account_id=ACCOUNT_ID,
            subdir=SUBDIR,
            vault=vault,
        )

        def _hook(stage: str, it: DriveEncryptionItemRow):
            if it.old_file_id == fid_ok:
                if stage == "after_uploaded" and it.new_file_id:
                    mock_drive.files[it.new_file_id]["headRevisionId"] = "rev-tgt-ok-1"
                if stage == "before_source_trashed":
                    # Simulate Google Drive v3 async AV/index bump on both target and source
                    mock_drive.files[it.new_file_id]["version"] = "2"
                    mock_drive.files[fid_ok]["version"] = "3"
            elif it.old_file_id == fid_rev_drift:
                if stage == "after_uploaded" and it.new_file_id:
                    mock_drive.files[it.new_file_id]["headRevisionId"] = "rev-tgt-drift-1"
                if stage == "before_source_trashed":
                    # Simulate a REAL content revision overwrite on target (headRevisionId changes!)
                    mock_drive.files[it.new_file_id]["headRevisionId"] = "rev-tgt-drift-2"
                    mock_drive.files[it.new_file_id]["version"] = "2"

        res = dem.run_migration_job(
            repo, job["id"], drive=storage, vault=vault, checkpoint_hook=_hook, disk_safety_margin_bytes=0
        )
        by_old = {it["old_file_id"]: it for it in res["items"]}
        assert by_old[fid_ok]["state"] == "done"
        assert mock_drive.files[fid_ok]["trashed"] is True
        assert by_old[fid_rev_drift]["state"] == "conflict"
        assert by_old[fid_rev_drift]["error_code"] == "TARGET_VERSION_DRIFT_BEFORE_TRASH"
        assert mock_drive.files[fid_rev_drift]["trashed"] is False
    finally:
        storage.client.close()
        store.engine.dispose()


@pytest.fixture
def workflow_migration(tmp_path, monkeypatch):
    store, repo, vault, _ = _setup_env(tmp_path, monkeypatch)
    _init_key_and_enable(repo, vault)
    drive = MockDriveV3()
    dirs = drive.seed_native_layout(OWNER, subdir=SUBDIR)
    drive.put_file("example.json", dirs["workflows"], b'{"nodes":[]}', mime="application/json")
    storage = _make_storage(repo, drive)
    opts = dict(account_id=ACCOUNT_ID, subdir=SUBDIR, vault=vault)

    def start(direction="encrypt", **selection):
        preview = dem.create_migration_preview(
            repo, OWNER, direction=direction, categories=["workflow"], drive=storage, **opts
        )
        job, _ = dem.start_migration_job(
            repo, OWNER, preview_id=preview["preview_id"], confirmed=True,
            idempotency_key=f"idem-{direction}", confirm_plaintext_exposure=direction == "decrypt",
            **selection, **opts,
        )
        return job

    def run(job, **kwargs):
        return dem.run_migration_job(
            repo, job["id"], drive=storage, vault=vault, disk_safety_margin_bytes=0, **kwargs
        )

    try:
        yield repo, drive, start, run
    finally:
        storage.client.close()
        store.engine.dispose()


@pytest.mark.parametrize("direction", ["encrypt", "decrypt"])
@pytest.mark.parametrize("when", ["before_verified", "before_metadata_migrated", "before_source_trashed"])
def test_renamed_target_preserves_source_at_each_boundary(workflow_migration, direction, when):
    _, drive, start, run = workflow_migration
    if direction == "decrypt":
        assert run(start())["state"] == "completed"
    job = start(direction)

    def rename(stage, item):
        if stage == "after_uploaded":
            drive.files[item.new_file_id]["headRevisionId"] = "rev-1"
        if stage == when:
            drive.files[item.new_file_id].update(name="renamed.bin", version="2")

    result = run(job, checkpoint_hook=rename)
    item = result["items"][0]
    assert item["state"] == "conflict"
    assert item["error_code"] == "TARGET_NAME_CHANGED"
    assert drive.files[item["old_file_id"]]["trashed"] is False


@pytest.mark.parametrize("action,expected", [(None, "queued"), ("pause", "paused"), ("cancel", "cancelled")])
def test_shutdown_respects_user_control_and_persists_counts(workflow_migration, action, expected):
    repo, _, start, run = workflow_migration
    job = start()
    stopped = False

    def stop(stage, item):
        nonlocal stopped
        if stage == "after_id_allocated":
            if action:
                dem.control_migration_job(repo, OWNER, item.job_id, action=action)
            stopped = True

    result = run(job, checkpoint_hook=stop, stopping=lambda: stopped)
    assert result["state"] == expected
    if action == "pause":
        assert result["progress"]["pause_reason"] == "USER_PAUSED"
    summary = dem.list_migration_jobs(repo, OWNER)[0]
    assert summary["state"] == expected
    assert summary["progress"] == result["progress"]
    assert summary["progress"]["cancelled_items"] == int(action == "cancel")
    assert summary["progress"]["pending_items"] == int(action != "cancel")


def test_explicit_empty_selection_does_not_migrate_files(workflow_migration):
    _, _, start, _ = workflow_migration
    job = start(selected_file_ids=[])
    assert job["items"] == []
    assert job["progress"]["total_items"] == 0
