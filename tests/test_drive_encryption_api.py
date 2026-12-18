"""API, security, re-authentication, and 409 conflict tests for /api/drive/encryption/* (Commit 1c)."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from app.config import settings
from app.db import (
    DriveCleanupJobRow,
    DriveEncryptionJobRow,
    DriveWorkspaceEntryRow,
    Store,
)
from app.gpu import drive_usage, drive_vault
from app.gpu.drive_crypto import compute_key_id, format_key_file, generate_master_key
from app.gpu.drive_encryption_config import config_setting_id
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.repository import Repository
from app.main import app
from app.studio_sessions import issue_studio_session
from fastapi.testclient import TestClient

from tests.studio_auth import issue_test_studio_session


def _seed_drive_account(
    repo: Repository,
    account_id: str,
    alias: str,
    *,
    owner_id: str = "owner",
    connected: bool = True,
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
        },
        record_id=account_id,
    )
    if connected:
        repo.create(
            "credentials",
            owner_id,
            {
                "provider": "google",
                "purpose": "drive",
                "account_id": account_id,
                "encrypted_refresh_token": "enc-refresh",
                "scope": "https://www.googleapis.com/auth/drive.file",
                "auth_state": "healthy",
                "revoked": False,
            },
            record_id=f"cred-drive-{account_id}",
        )


@pytest.fixture
def enc_client(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "drive_vault_dir", None)
    monkeypatch.setattr(settings, "studio_password", "super-secret-pass")
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-drive-enc")
    monkeypatch.setattr(settings, "studio_api_token", "static-api-token-xyz")
    monkeypatch.setattr(settings, "oidc_enabled", False)
    monkeypatch.setattr(settings, "oidc_disable_password_login", False)
    monkeypatch.setattr(settings, "drive_encryption_reauth_max_age_seconds", 300)
    monkeypatch.delenv("NATIVE_DRIVE_SUBDIR", raising=False)
    drive_usage.invalidate_drive_usage_cache()

    db_file = tmp_path / "studio.db"
    store = Store(f"sqlite:///{db_file}")
    repo = Repository(store)
    app.state.store = store
    app.state.repo = repo

    admin_token, _ = issue_studio_session(store)
    user_token = issue_test_studio_session(store, "owner", "user")
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    user_headers = {"Authorization": f"Bearer {user_token}"}
    api_token_headers = {"Authorization": "Bearer static-api-token-xyz"}

    with TestClient(app) as client:
        yield client, store, repo, tmp_path, admin_headers, user_headers, api_token_headers

    drive_usage.invalidate_drive_usage_cache()
    store.engine.dispose()


def _assert_no_store(resp) -> None:
    cc = resp.headers.get("cache-control", "").lower()
    assert "no-store" in cc


# ---------------------------------------------------------------------------
# 1. Default status & disconnected state
# ---------------------------------------------------------------------------


def test_status_disconnected_and_default_disabled(enc_client):
    client, _store, repo, _tmp, admin_headers, _user_headers, _api_headers = enc_client

    # No Drive account connected yet
    resp = client.get("/api/drive/encryption/status", headers=admin_headers)
    assert resp.status_code == 200
    _assert_no_store(resp)
    data = resp.json()["data"]
    assert data["connected"] is False
    assert data["enabled"] is False
    assert data["input_sync_policy"] == "encrypted"
    assert data["policy_version"] == 0
    assert data["reauth"]["recent"] is True

    # Write endpoint rejects when no Drive account is connected
    gen_resp = client.post("/api/drive/encryption/keys/generate", json={}, headers=admin_headers)
    assert gen_resp.status_code == 409
    assert gen_resp.json()["code"] == "DRIVE_ACCOUNT_NOT_CONNECTED"

    # Seed Drive account -> still disabled by default
    _seed_drive_account(repo, "acc-1", "Main Drive")
    resp2 = client.get("/api/drive/encryption/status", headers=admin_headers)
    assert resp2.status_code == 200
    _assert_no_store(resp2)
    d2 = resp2.json()["data"]
    assert d2["connected"] is True
    assert d2["enabled"] is False
    assert d2["input_sync_policy"] == "encrypted"
    assert d2["policy_version"] == 0
    assert d2["vault_present"] is False
    assert d2["active_key_id"] is None
    assert d2["keys"] == []
    assert d2["idle"] is True
    assert d2["scope"]["drive_account_id"] == "acc-1"
    assert d2["scope"]["native_drive_subdir"] == "native-comfy"


# ---------------------------------------------------------------------------
# 2. Auth, RBAC, CSRF, Recent Re-authentication & /api/auth/reauth
# ---------------------------------------------------------------------------


def test_auth_rbac_csrf_and_reauth_enforcement(enc_client, monkeypatch):
    client, store, repo, _tmp, admin_headers, user_headers, api_headers = enc_client
    _seed_drive_account(repo, "acc-1", "Main Drive")

    # Unauthenticated -> 401
    assert client.get("/api/drive/encryption/status").status_code == 401
    assert client.post("/api/drive/encryption/keys/generate", json={}).status_code == 401

    # Non-admin user -> 403 FORBIDDEN on writes
    r_user = client.post("/api/drive/encryption/keys/generate", json={}, headers=user_headers)
    assert r_user.status_code == 403
    assert r_user.json()["code"] == "FORBIDDEN"

    # Cross-origin CSRF write -> 403 CSRF_ORIGIN
    r_csrf = client.post(
        "/api/drive/encryption/keys/generate",
        json={},
        headers={**admin_headers, "Origin": "https://evil.example"},
    )
    assert r_csrf.status_code == 403
    assert r_csrf.json()["code"] == "CSRF_ORIGIN"

    # Static API token: GET status allowed (reauth.recent=False), all sensitive writes blocked with 403 REAUTH_REQUIRED
    r_api_st = client.get("/api/drive/encryption/status", headers=api_headers)
    assert r_api_st.status_code == 200
    assert r_api_st.json()["data"]["reauth"]["recent"] is False
    assert r_api_st.json()["data"]["reauth"]["auth_method"] == "api_token"

    for method, path, body in (
        ("POST", "/api/drive/encryption/keys/generate", {}),
        ("POST", "/api/drive/encryption/keys/import", {"backup_content": "{}"}),
        ("POST", "/api/drive/encryption/keys/confirm-backup", {"key_id": "0" * 32, "backup_content": "{}"}),
        ("POST", "/api/drive/encryption/keys/discard-pending", {}),
        ("PATCH", "/api/drive/encryption/config", {"expected_policy_version": 0, "confirmed": True, "enabled": False}),
        ("POST", "/api/auth/reauth", {"password": "super-secret-pass"}),
    ):
        r = client.request(method, path, json=body, headers=api_headers)
        assert r.status_code == 403, (method, path, r.text)
        assert r.json()["code"] == "REAUTH_REQUIRED"

    # Stale interactive session -> blocked with 403 REAUTH_REQUIRED until /api/auth/reauth
    stale_token, _ = issue_studio_session(store, reauth_at=int(time.time()) - 900)
    stale_headers = {"Authorization": f"Bearer {stale_token}"}
    st_stale = client.get("/api/drive/encryption/status", headers=stale_headers)
    assert st_stale.status_code == 200
    assert st_stale.json()["data"]["reauth"]["recent"] is False

    r_stale = client.post("/api/drive/encryption/keys/generate", json={}, headers=stale_headers)
    assert r_stale.status_code == 403
    assert r_stale.json()["code"] == "REAUTH_REQUIRED"

    # Wrong password on /api/auth/reauth -> 401
    r_bad_pw = client.post("/api/auth/reauth", json={"password": "wrong-password"}, headers=stale_headers)
    assert r_bad_pw.status_code == 401
    assert r_bad_pw.json()["code"] == "INVALID_CREDENTIALS"

    # Correct password on /api/auth/reauth -> fresh token passes recent reauth
    r_reauth = client.post("/api/auth/reauth", json={"password": "super-secret-pass"}, headers=stale_headers)
    assert r_reauth.status_code == 200
    _assert_no_store(r_reauth)
    fresh_token = r_reauth.json()["access_token"]
    fresh_headers = {"Authorization": f"Bearer {fresh_token}"}

    r_gen = client.post("/api/drive/encryption/keys/generate", json={}, headers=fresh_headers)
    assert r_gen.status_code == 201
    _assert_no_store(r_gen)

    # OIDC-only mode: /api/auth/reauth password endpoint disabled, fresh OIDC session passes reauth directly
    monkeypatch.setattr(settings, "oidc_enabled", True)
    monkeypatch.setattr(settings, "oidc_disable_password_login", True)
    oidc_tok, _ = issue_studio_session(
        store,
        identity={"iss": "https://idp.example", "sub": "user-1", "sid": "sid-1", "iat": int(time.time())},
    )
    oidc_headers = {"Authorization": f"Bearer {oidc_tok}"}
    r_oidc_pw = client.post("/api/auth/reauth", json={"password": "super-secret-pass"}, headers=oidc_headers)
    assert r_oidc_pw.status_code == 403
    assert r_oidc_pw.json()["code"] == "PASSWORD_LOGIN_DISABLED"
    r_oidc_discard = client.post("/api/drive/encryption/keys/discard-pending", json={}, headers=oidc_headers)
    assert r_oidc_discard.status_code == 200


# ---------------------------------------------------------------------------
# 3. Full key lifecycle, backup confirmation gate, rotation & no secret in DB
# ---------------------------------------------------------------------------


def test_full_key_lifecycle_backup_gate_rotation_and_no_secret_leak(enc_client):
    client, store, repo, _tmp, admin_headers, _user_headers, _api_headers = enc_client
    _seed_drive_account(repo, "acc-1", "Main Drive")

    # 1. Generate v1 -> pending, unconfirmed
    r_gen1 = client.post("/api/drive/encryption/keys/generate", json={}, headers=admin_headers)
    assert r_gen1.status_code == 201
    _assert_no_store(r_gen1)
    g1 = r_gen1.json()["data"]
    v1_kid = g1["key"]["key_id"]
    v1_backup = g1["backup_content"]
    v1_b64 = json.loads(v1_backup)["key"]
    assert g1["key"]["state"] == "pending"
    assert g1["key"]["backup_confirmed"] is False

    # Confirm raw key never appears in status or settings DB row
    r_st = client.get("/api/drive/encryption/status", headers=admin_headers)
    assert v1_b64 not in r_st.text
    scope = VaultScope("owner", "acc-1", "native-comfy")
    db_row = store.get("settings", config_setting_id(scope), "owner")
    assert db_row is not None
    assert v1_b64 not in json.dumps(db_row)

    # 2. Cannot activate or enable before backup confirmation
    r_unconf = client.patch(
        "/api/drive/encryption/config",
        json={
            "expected_policy_version": 0,
            "confirmed": True,
            "enabled": True,
            "active_key_id": v1_kid,
        },
        headers=admin_headers,
    )
    assert r_unconf.status_code == 409
    assert r_unconf.json()["code"] == "KEY_BACKUP_UNCONFIRMED"

    r_en_no_active = client.patch(
        "/api/drive/encryption/config",
        json={"expected_policy_version": 0, "confirmed": True, "enabled": True},
        headers=admin_headers,
    )
    assert r_en_no_active.status_code == 409
    assert r_en_no_active.json()["code"] == "KEY_BACKUP_UNCONFIRMED"

    # 3. Wrong backup rejected; exact backup confirms v1
    wrong_backup = format_key_file(generate_master_key())
    r_wrong = client.post(
        "/api/drive/encryption/keys/confirm-backup",
        json={"key_id": v1_kid, "backup_content": wrong_backup},
        headers=admin_headers,
    )
    assert r_wrong.status_code == 422
    assert r_wrong.json()["code"] == "BACKUP_MISMATCH"
    assert v1_b64 not in r_wrong.text

    r_conf1 = client.post(
        "/api/drive/encryption/keys/confirm-backup",
        json={"key_id": v1_kid, "backup_content": v1_backup},
        headers=admin_headers,
    )
    assert r_conf1.status_code == 200
    _assert_no_store(r_conf1)
    assert r_conf1.json()["data"]["key"]["backup_confirmed"] is True

    # 4. Missing confirmed=true or stale policy_version rejected
    r_noconf = client.patch(
        "/api/drive/encryption/config",
        json={"expected_policy_version": 0, "confirmed": False, "enabled": True, "active_key_id": v1_kid},
        headers=admin_headers,
    )
    assert r_noconf.status_code == 422
    assert r_noconf.json()["code"] == "CONFIRMATION_REQUIRED"

    r_stale_ver = client.patch(
        "/api/drive/encryption/config",
        json={"expected_policy_version": 99, "confirmed": True, "enabled": True, "active_key_id": v1_kid},
        headers=admin_headers,
    )
    assert r_stale_ver.status_code == 409
    assert r_stale_ver.json()["code"] == "POLICY_VERSION_CONFLICT"

    # 5. Activate v1 + enable + set ephemeral input policy -> policy_version becomes 1
    r_en1 = client.patch(
        "/api/drive/encryption/config",
        json={
            "expected_policy_version": 0,
            "confirmed": True,
            "enabled": True,
            "input_sync_policy": "ephemeral",
            "active_key_id": v1_kid,
        },
        headers=admin_headers,
    )
    assert r_en1.status_code == 200
    _assert_no_store(r_en1)
    d1 = r_en1.json()["data"]
    assert d1["enabled"] is True
    assert d1["input_sync_policy"] == "ephemeral"
    assert d1["active_key_id"] == v1_kid
    assert d1["policy_version"] == 1

    # 6. Key rotation: generate v2 -> must confirm v2 independently -> rotate active key
    r_gen2 = client.post("/api/drive/encryption/keys/generate", json={}, headers=admin_headers)
    assert r_gen2.status_code == 201
    v2_kid = r_gen2.json()["data"]["key"]["key_id"]
    v2_backup = r_gen2.json()["data"]["backup_content"]

    r_rot_unconf = client.patch(
        "/api/drive/encryption/config",
        json={"expected_policy_version": 1, "confirmed": True, "active_key_id": v2_kid},
        headers=admin_headers,
    )
    assert r_rot_unconf.status_code == 409
    assert r_rot_unconf.json()["code"] == "KEY_BACKUP_UNCONFIRMED"

    r_conf2 = client.post(
        "/api/drive/encryption/keys/confirm-backup",
        json={"key_id": v2_kid, "backup_content": v2_backup},
        headers=admin_headers,
    )
    assert r_conf2.status_code == 200

    r_rot = client.patch(
        "/api/drive/encryption/config",
        json={"expected_policy_version": 1, "confirmed": True, "active_key_id": v2_kid},
        headers=admin_headers,
    )
    assert r_rot.status_code == 200
    d2 = r_rot.json()["data"]
    assert d2["policy_version"] == 2
    assert d2["active_key_id"] == v2_kid
    states = {k["key_id"]: k["state"] for k in d2["keys"]}
    assert states == {v1_kid: "decrypt_only", v2_kid: "active"}

    # 7. Pending discard works on pending v3, fails on active v2 / decrypt_only v1
    r_gen3 = client.post("/api/drive/encryption/keys/generate", json={}, headers=admin_headers)
    v3_kid = r_gen3.json()["data"]["key"]["key_id"]
    r_disc_active = client.post(
        "/api/drive/encryption/keys/discard-pending",
        json={"key_id": v2_kid},
        headers=admin_headers,
    )
    assert r_disc_active.status_code == 409
    assert r_disc_active.json()["code"] == "INVALID_KEY_STATE"

    r_disc_ok = client.post(
        "/api/drive/encryption/keys/discard-pending",
        json={"key_id": v3_kid},
        headers=admin_headers,
    )
    assert r_disc_ok.status_code == 200
    assert r_disc_ok.json()["data"]["discarded_key_ids"] == [v3_kid]


# ---------------------------------------------------------------------------
# 4. Import key & fingerprint conflict rejection
# ---------------------------------------------------------------------------


def test_import_key_and_conflict_rejection(enc_client, monkeypatch):
    client, _store, repo, _tmp, admin_headers, _user_headers, _api_headers = enc_client
    _seed_drive_account(repo, "acc-1", "Main Drive")

    mk1 = generate_master_key()
    mk2 = generate_master_key()
    kid1 = compute_key_id(mk1).hex()
    backup1 = format_key_file(mk1)

    r_imp = client.post(
        "/api/drive/encryption/keys/import",
        json={"backup_content": backup1},
        headers=admin_headers,
    )
    assert r_imp.status_code == 200
    _assert_no_store(r_imp)
    d = r_imp.json()["data"]
    assert d["key"]["key_id"] == kid1
    assert d["key"]["state"] == "decrypt_only"
    assert d["already_existed"] is False
    assert d["active_key_id"] is None

    # Invalid JSON rejected with 422
    r_bad = client.post(
        "/api/drive/encryption/keys/import",
        json={"backup_content": "{not-json"},
        headers=admin_headers,
    )
    assert r_bad.status_code == 422
    assert r_bad.json()["code"] == "INVALID_KEY_FILE"

    # Simulated fingerprint collision with different key material -> 409 KEY_FINGERPRINT_CONFLICT
    monkeypatch.setattr(drive_vault, "parse_key_file", lambda _raw: (kid1, mk2))
    r_conflict = client.post(
        "/api/drive/encryption/keys/import",
        json={"backup_content": "simulated"},
        headers=admin_headers,
    )
    assert r_conflict.status_code == 409
    assert r_conflict.json()["code"] == "KEY_FINGERPRINT_CONFLICT"


# ---------------------------------------------------------------------------
# 5. 409 idle preconditions (active session / lease / job / migration / cleanup)
# ---------------------------------------------------------------------------


def test_config_update_blocked_with_409_during_active_sessions_and_migrations(enc_client):
    client, store, repo, _tmp, admin_headers, _user_headers, _api_headers = enc_client
    _seed_drive_account(repo, "acc-1", "Main Drive")

    # Prepare confirmed key
    g1 = client.post("/api/drive/encryption/keys/generate", json={}, headers=admin_headers).json()["data"]
    v1_kid = g1["key"]["key_id"]
    client.post(
        "/api/drive/encryption/keys/confirm-backup",
        json={"key_id": v1_kid, "backup_content": g1["backup_content"]},
        headers=admin_headers,
    )
    patch_body = {
        "expected_policy_version": 0,
        "confirmed": True,
        "enabled": True,
        "active_key_id": v1_kid,
    }

    # 1. Active instance blocks with 409
    repo.create(
        "instances",
        "owner",
        {"state": "ready", "instance_pool": "native", "native_drive_account_id": "acc-1"},
        record_id="inst-active-1",
    )
    r_inst = client.patch("/api/drive/encryption/config", json=patch_body, headers=admin_headers)
    assert r_inst.status_code == 409
    assert r_inst.json()["code"] == "ACTIVE_SESSION_CONFLICT"
    st_busy = client.get("/api/drive/encryption/status", headers=admin_headers).json()["data"]
    assert st_busy["idle"] is False
    assert st_busy["blocking_reason"]
    repo.update("instances", "inst-active-1", {"state": "deleted", "runtime_deleted": True}, "owner")

    # 2. Active lease blocks with 409
    repo.create(
        "leases",
        "owner",
        {"state": "active", "account_id": "acc-1"},
        record_id="lease-active-1",
    )
    r_lease = client.patch("/api/drive/encryption/config", json=patch_body, headers=admin_headers)
    assert r_lease.status_code == 409
    assert r_lease.json()["code"] == "ACTIVE_SESSION_CONFLICT"
    repo.update("leases", "lease-active-1", {"state": "deleted"}, "owner")

    # 3. Active job blocks with 409
    repo.create(
        "jobs",
        "owner",
        {"state": "running", "account_id": "acc-1"},
        record_id="job-active-1",
    )
    r_job = client.patch("/api/drive/encryption/config", json=patch_body, headers=admin_headers)
    assert r_job.status_code == 409
    assert r_job.json()["code"] == "ACTIVE_SESSION_CONFLICT"
    repo.update("jobs", "job-active-1", {"state": "completed"}, "owner")

    # 4. Active DriveEncryptionJobRow blocks with 409 AND appears in status
    now = datetime.now(timezone.utc)
    with store.Session.begin() as session:
        session.add(
            DriveEncryptionJobRow(
                id="enc-mig-1",
                owner_id="owner",
                account_id="acc-1",
                subdir="native-comfy",
                direction="encrypt",
                preview_id="prev-1",
                idempotency_key="idem-1",
                policy_version=0,
                target_key_id=v1_kid,
                state="paused",
                progress_json={"done": 2, "total": 10},
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            DriveWorkspaceEntryRow(
                id="ws-missing-1",
                owner_id="owner",
                account_id="acc-1",
                subdir="native-comfy",
                category="workflow",
                relpath="old.json",
                file_id="f-1",
                encrypted=True,
                key_id="deadbeef" * 4,
                state="missing_key",
                created_at=now,
                updated_at=now,
            )
        )
    r_mig = client.patch("/api/drive/encryption/config", json=patch_body, headers=admin_headers)
    assert r_mig.status_code == 409
    assert r_mig.json()["code"] == "ACTIVE_MIGRATION_CONFLICT"

    st_mig = client.get("/api/drive/encryption/status", headers=admin_headers).json()["data"]
    assert st_mig["active_migration_job"]["id"] == "enc-mig-1"
    assert st_mig["active_migration_job"]["state"] == "paused"
    assert st_mig["missing_key_ids"] == ["deadbeef" * 4]

    with store.Session.begin() as session:
        row = session.get(DriveEncryptionJobRow, "enc-mig-1")
        assert row is not None
        row.state = "completed"

    # 5. Active DriveCleanupJobRow blocks with 409
    with store.Session.begin() as session:
        session.add(
            DriveCleanupJobRow(
                id="cleanup-1",
                owner_id="owner",
                account_id="acc-1",
                preview_id="p-clean",
                idempotency_key="clean-idem",
                state="running",
                data={},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
    r_clean = client.patch("/api/drive/encryption/config", json=patch_body, headers=admin_headers)
    assert r_clean.status_code == 409
    assert r_clean.json()["code"] == "ACTIVE_CLEANUP_CONFLICT"

    with store.Session.begin() as session:
        crow = session.get(DriveCleanupJobRow, "cleanup-1")
        assert crow is not None
        crow.state = "completed"

    # 6. Once all tasks are terminal, config update succeeds!
    r_ok = client.patch("/api/drive/encryption/config", json=patch_body, headers=admin_headers)
    assert r_ok.status_code == 200
    assert r_ok.json()["data"]["enabled"] is True
    assert r_ok.json()["data"]["policy_version"] == 1


# ---------------------------------------------------------------------------
# 6. Cross-scope isolation (account + canary subdir) and corrupt/missing vault fail-closed
# ---------------------------------------------------------------------------


def test_cross_scope_isolation_and_vault_missing_or_corrupt_fail_closed(enc_client):
    client, _store, repo, tmp_path, admin_headers, _user_headers, _api_headers = enc_client
    _seed_drive_account(repo, "acc-1", "Account One")
    _seed_drive_account(repo, "acc-2", "Account Two")

    # Enable encryption on acc-1 / native-comfy
    g1 = client.post(
        "/api/drive/encryption/keys/generate",
        json={"account_id": "acc-1", "subdir": "native-comfy"},
        headers=admin_headers,
    ).json()["data"]
    v1_kid = g1["key"]["key_id"]
    v1_backup = g1["backup_content"]
    client.post(
        "/api/drive/encryption/keys/confirm-backup",
        json={"account_id": "acc-1", "subdir": "native-comfy", "key_id": v1_kid, "backup_content": v1_backup},
        headers=admin_headers,
    )
    r_en = client.patch(
        "/api/drive/encryption/config",
        json={
            "account_id": "acc-1",
            "subdir": "native-comfy",
            "expected_policy_version": 0,
            "confirmed": True,
            "enabled": True,
            "active_key_id": v1_kid,
        },
        headers=admin_headers,
    )
    assert r_en.status_code == 200

    # acc-2 and canary subdir remain completely isolated & disabled
    st_acc2 = client.get("/api/drive/encryption/status?account_id=acc-2", headers=admin_headers).json()["data"]
    assert st_acc2["enabled"] is False
    assert st_acc2["vault_present"] is False
    assert st_acc2["keys"] == []

    st_canary = client.get(
        "/api/drive/encryption/status?account_id=acc-1&subdir=native-comfy-canary",
        headers=admin_headers,
    ).json()["data"]
    assert st_canary["enabled"] is False
    assert st_canary["vault_present"] is False
    assert st_canary["scope"]["native_drive_subdir"] == "native-comfy-canary"

    # Missing vault file after initialization -> fail closed on status & generate, allow DR import
    vstore = DriveVaultStore(data_dir=tmp_path)
    scope1 = VaultScope("owner", "acc-1", "native-comfy")
    vpath = vstore.vault_path(scope1)
    vpath.unlink()

    st_missing = client.get("/api/drive/encryption/status?account_id=acc-1", headers=admin_headers).json()["data"]
    assert st_missing["enabled"] is True  # NEVER silently falls back to disabled
    assert st_missing["vault_present"] is False
    assert st_missing["vault_error"] == "vault_missing"

    r_gen_missing = client.post(
        "/api/drive/encryption/keys/generate",
        json={"account_id": "acc-1"},
        headers=admin_headers,
    )
    assert r_gen_missing.status_code == 409
    assert r_gen_missing.json()["code"] == "VAULT_MISSING"

    # Corrupt vault file -> fail closed on status, generate, import, and config update without overwriting
    corrupt_bytes = b"{corrupt vault!!!"
    vpath.write_bytes(corrupt_bytes)
    os.chmod(vpath, 0o600)

    st_corrupt = client.get("/api/drive/encryption/status?account_id=acc-1", headers=admin_headers).json()["data"]
    assert st_corrupt["vault_error"] == "vault_corrupt"

    assert (
        client.post("/api/drive/encryption/keys/generate", json={"account_id": "acc-1"}, headers=admin_headers).status_code
        == 409
    )
    assert (
        client.post(
            "/api/drive/encryption/keys/import",
            json={"account_id": "acc-1", "backup_content": v1_backup},
            headers=admin_headers,
        ).status_code
        == 409
    )
    assert (
        client.patch(
            "/api/drive/encryption/config",
            json={"account_id": "acc-1", "expected_policy_version": 1, "confirmed": True, "enabled": False},
            headers=admin_headers,
        ).status_code
        == 409
    )
    assert vpath.read_bytes() == corrupt_bytes
