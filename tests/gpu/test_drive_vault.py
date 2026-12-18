"""Unit, security, corruption, and concurrency tests for DriveVaultStore (Commit 1b)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from app.config import Settings
from app.gpu import drive_vault
from app.gpu.drive_crypto import (
    InvalidKeyError,
    compute_key_id,
    decrypt_bytes,
    encrypt_bytes,
    format_key_file,
    generate_master_key,
    parse_key_file,
)
from app.gpu.drive_vault import (
    KEY_STATE_ACTIVE,
    KEY_STATE_DECRYPT_ONLY,
    KEY_STATE_PENDING,
    DriveVaultStore,
    VaultBackupMismatchError,
    VaultBackupUnconfirmedError,
    VaultCorruptError,
    VaultKeyConflictError,
    VaultKeyNotFoundError,
    VaultMissingError,
    VaultNoActiveKeyError,
    VaultScope,
    VaultScopeMismatchError,
    VaultSecurityError,
    VaultStateError,
    compute_scope_digest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
API_DIR = REPO_ROOT / "api"


def _scope(owner: str = "owner-1", account: str = "acc-1", subdir: str = "native-comfy") -> VaultScope:
    return VaultScope(owner_id=owner, drive_account_id=account, native_drive_subdir=subdir)


# ---------------------------------------------------------------------------
# 1. Scope digest, validation, and isolation
# ---------------------------------------------------------------------------


def test_scope_digest_matches_spec_and_validates_inputs():
    scope = VaultScope("owner-1", "acc-1", "native-comfy")
    expected = hashlib.sha256(b'["owner-1","acc-1","native-comfy"]').hexdigest()
    assert scope.digest == expected
    assert compute_scope_digest("owner-1", "acc-1", "native-comfy") == expected

    # Canary subdir produces a completely separate digest
    canary = VaultScope("owner-1", "acc-1", "native-comfy-canary")
    assert canary.digest != scope.digest

    # Fail closed on invalid inputs
    for bad in (
        ("", "acc-1", "native-comfy"),
        ("owner-1", "   ", "native-comfy"),
        ("owner\x001", "acc-1", "native-comfy"),
        ("owner-1", "acc-1", "../escape"),
        ("owner-1", "acc-1", "models"),
    ):
        with pytest.raises(ValueError):
            VaultScope(*bad)


def test_config_resolved_drive_vault_dir(tmp_path: Path):
    s_default = Settings(_env_file=None, data_dir=tmp_path / "studio-data")
    assert s_default.resolved_drive_vault_dir == tmp_path / "studio-data" / "vault"

    custom_vault = tmp_path / "custom-vault"
    s_custom = Settings(_env_file=None, data_dir=tmp_path / "studio-data", drive_vault_dir=custom_vault)
    assert s_custom.resolved_drive_vault_dir == custom_vault


def test_strict_cross_scope_isolation_and_copied_vault_rejection(tmp_path: Path):
    store = DriveVaultStore(data_dir=tmp_path)
    scope_a = _scope("owner-a", "acc-1", "native-comfy")
    scope_b_owner = _scope("owner-b", "acc-1", "native-comfy")
    scope_b_acc = _scope("owner-a", "acc-2", "native-comfy")
    scope_canary = _scope("owner-a", "acc-1", "native-comfy-canary")

    gen = store.generate_key(scope_a)
    kid = gen.key_info.key_id
    store.confirm_backup(scope_a, kid, gen.backup_json)
    store.activate_key(scope_a, kid)

    # Other scopes see vault_present=False and cannot look up or confirm Scope A's key
    for other in (scope_b_owner, scope_b_acc, scope_canary):
        assert store.vault_exists(other) is False
        st = store.get_status(other)
        assert st.vault_present is False
        assert st.active_key_id is None
        assert st.keys == ()
        with pytest.raises(VaultMissingError):
            store.get_keyring(other)
        with pytest.raises(VaultMissingError):
            store.get_key_by_id(other, kid)
        with pytest.raises(VaultMissingError):
            store.confirm_backup(other, kid, gen.backup_json)

    # Copying Scope A's vault file into Canary's directory MUST fail closed with VaultScopeMismatchError
    canary_dir = store.scope_dir(scope_canary)
    canary_dir.mkdir(parents=True, mode=0o700)
    os.chmod(canary_dir, 0o700)
    canary_vault = store.vault_path(scope_canary)
    canary_vault.write_bytes(store.vault_path(scope_a).read_bytes())
    os.chmod(canary_vault, 0o600)

    with pytest.raises(VaultScopeMismatchError):
        store.get_status(scope_canary)
    with pytest.raises(VaultScopeMismatchError):
        store.get_keyring(scope_canary)
    with pytest.raises(VaultScopeMismatchError):
        store.generate_key(scope_canary)


# ---------------------------------------------------------------------------
# 2. Filesystem security: permissions (0700/0600) and symlink rejection
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits and symlinks")
def test_permissions_0700_0600_and_insecure_mode_rejection(tmp_path: Path):
    old_umask = os.umask(0o000)
    try:
        store = DriveVaultStore(data_dir=tmp_path)
        scope = _scope()
        store.generate_key(scope)
    finally:
        os.umask(old_umask)

    assert stat.S_IMODE(os.lstat(store.vault_root).st_mode) == 0o700
    assert stat.S_IMODE(os.lstat(store.scope_dir(scope)).st_mode) == 0o700
    assert stat.S_IMODE(os.lstat(store.vault_path(scope)).st_mode) == 0o600
    assert stat.S_IMODE(os.lstat(store.lock_path(scope)).st_mode) == 0o600

    # Loose permissions on drive-vault.json must be rejected fail-closed
    os.chmod(store.vault_path(scope), 0o644)
    with pytest.raises(VaultSecurityError, match="0600"):
        store.get_status(scope)
    with pytest.raises(VaultSecurityError, match="0600"):
        store.vault_exists(scope)
    os.chmod(store.vault_path(scope), 0o600)
    assert store.vault_exists(scope) is True

    # Loose permissions on scope_dir must be rejected fail-closed
    os.chmod(store.scope_dir(scope), 0o755)
    with pytest.raises(VaultSecurityError, match="0700"):
        store.get_status(scope)
    os.chmod(store.scope_dir(scope), 0o700)
    assert store.get_status(scope).vault_present is True


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks")
def test_symlink_rejection_at_every_path_component(tmp_path: Path):
    scope = _scope()

    # 1. Symlinked data_dir
    real_data = tmp_path / "real-data"
    real_data.mkdir(mode=0o700)
    link_data = tmp_path / "link-data"
    link_data.symlink_to(real_data)
    with pytest.raises(VaultSecurityError, match="symlink"):
        DriveVaultStore(data_dir=link_data).generate_key(scope)

    # 2. Symlinked vault_root
    d2 = tmp_path / "d2"
    d2.mkdir()
    real_vroot = tmp_path / "real-vroot"
    real_vroot.mkdir(mode=0o700)
    (d2 / "vault").symlink_to(real_vroot)
    with pytest.raises(VaultSecurityError, match="symlink"):
        DriveVaultStore(data_dir=d2).generate_key(scope)

    # 3. Symlinked scope_dir
    d3 = tmp_path / "d3"
    s3 = DriveVaultStore(data_dir=d3)
    s3.vault_root.mkdir(parents=True, mode=0o700)
    os.chmod(s3.vault_root, 0o700)
    real_sdir = tmp_path / "real-sdir"
    real_sdir.mkdir(mode=0o700)
    s3.scope_dir(scope).symlink_to(real_sdir)
    with pytest.raises(VaultSecurityError, match="symlink"):
        s3.generate_key(scope)

    # 4. Symlinked drive-vault.json
    d4 = tmp_path / "d4"
    s4 = DriveVaultStore(data_dir=d4)
    s4.generate_key(scope)
    decoy = tmp_path / "decoy.json"
    decoy.write_text("{}", encoding="utf-8")
    os.chmod(decoy, 0o600)
    s4.vault_path(scope).unlink()
    s4.vault_path(scope).symlink_to(decoy)
    with pytest.raises(VaultSecurityError, match="symlink"):
        s4.get_status(scope)
    with pytest.raises(VaultSecurityError, match="symlink"):
        s4.generate_key(scope, replace_pending=True)

    # 5. Symlinked drive-vault.lock
    d5 = tmp_path / "d5"
    s5 = DriveVaultStore(data_dir=d5)
    s5.generate_key(scope)
    decoy_lock = tmp_path / "decoy.lock"
    decoy_lock.write_bytes(b"")
    os.chmod(decoy_lock, 0o600)
    s5.lock_path(scope).unlink()
    s5.lock_path(scope).symlink_to(decoy_lock)
    with pytest.raises(VaultSecurityError, match="symlink"):
        s5.get_status(scope)


# ---------------------------------------------------------------------------
# 3. Key lifecycle: pending -> backup confirmation -> active -> rotation
# ---------------------------------------------------------------------------


def test_key_lifecycle_backup_confirmation_rotation_and_crypto_roundtrip(tmp_path: Path):
    store = DriveVaultStore(data_dir=tmp_path)
    scope = _scope()

    # Generate v1 -> pending, unconfirmed, repr redacts secret
    v1 = store.generate_key(scope)
    v1_kid = v1.key_info.key_id
    assert v1.key_info.state == KEY_STATE_PENDING
    assert v1.key_info.backup_confirmed is False
    assert v1.key_info.backup_confirmed_at is None
    assert "<redacted>" in repr(v1)
    assert v1.backup_json not in repr(v1)

    # Unconfirmed pending key cannot be activated or retrieved via default keyring/active APIs
    with pytest.raises(VaultBackupUnconfirmedError):
        store.activate_key(scope, v1_kid)
    with pytest.raises(VaultNoActiveKeyError):
        store.get_active_key(scope)
    assert store.get_keyring(scope) == {}
    with pytest.raises(VaultStateError):
        store.get_key_by_id(scope, v1_kid)

    # Duplicate generate without replace_pending rejected; replace_pending discards old pending
    with pytest.raises(VaultStateError):
        store.generate_key(scope)
    v1_replaced = store.generate_key(scope, replace_pending=True)
    v1_kid = v1_replaced.key_info.key_id
    assert [k.key_id for k in store.get_status(scope).keys] == [v1_kid]

    # Wrong backup content or tampered backup rejected
    other_mk = generate_master_key()
    with pytest.raises(VaultBackupMismatchError):
        store.confirm_backup(scope, v1_kid, format_key_file(other_mk))
    tampered = json.loads(v1_replaced.backup_json)
    tampered["key"] = json.loads(format_key_file(other_mk))["key"]
    with pytest.raises(InvalidKeyError):
        store.confirm_backup(scope, v1_kid, json.dumps(tampered))

    # Full backup confirmation succeeds and is idempotent
    confirmed_v1 = store.confirm_backup(scope, v1_kid, v1_replaced.backup_json)
    assert confirmed_v1.backup_confirmed is True
    assert confirmed_v1.state == KEY_STATE_PENDING  # explicit activation still required
    confirmed_v1_again = store.confirm_backup(scope, v1_kid, v1_replaced.backup_json)
    assert confirmed_v1_again.backup_confirmed_at == confirmed_v1.backup_confirmed_at

    # Activate v1
    active_v1 = store.activate_key(scope, v1_kid)
    assert active_v1.state == KEY_STATE_ACTIVE
    assert store.get_status(scope).active_key_id == v1_kid
    got_kid, got_mk1 = store.get_active_key(scope)
    assert got_kid == v1_kid
    assert compute_key_id(got_mk1).hex() == v1_kid

    # Cannot discard an active key
    with pytest.raises(VaultStateError):
        store.discard_pending_key(scope, v1_kid)

    # Rotate to v2: v2 must NOT inherit v1's backup confirmation
    v2 = store.generate_key(scope)
    v2_kid = v2.key_info.key_id
    assert v2.key_info.state == KEY_STATE_PENDING
    assert v2.key_info.backup_confirmed is False
    with pytest.raises(VaultBackupUnconfirmedError):
        store.activate_key(scope, v2_kid)
    with pytest.raises(VaultBackupMismatchError):
        store.confirm_backup(scope, v2_kid, v1_replaced.backup_json)

    # Confirm and activate v2 -> v1 atomically demoted to decrypt_only
    store.confirm_backup(scope, v2_kid, v2.backup_json)
    store.activate_key(scope, v2_kid)
    status = store.get_status(scope)
    assert status.active_key_id == v2_kid
    states = {k.key_id: k.state for k in status.keys}
    assert states == {v1_kid: KEY_STATE_DECRYPT_ONLY, v2_kid: KEY_STATE_ACTIVE}

    # Cannot discard historical decrypt_only key
    with pytest.raises(VaultStateError):
        store.discard_pending_key(scope, v1_kid)

    # Minimal session key selection: only active by default, plus requested historical key
    assert set(store.select_keys_for_session(scope).keys()) == {v2_kid}
    assert set(store.select_keys_for_session(scope, [v1_kid]).keys()) == {v1_kid, v2_kid}
    assert set(store.select_keys_for_session(scope, [v1_kid], include_active=False).keys()) == {v1_kid}

    # Verify compatibility with drive_crypto container sealing & multi-version decryption
    ct1 = encrypt_bytes(b"hello-v1", mk=got_mk1, cat="workflow", relpath="a.json", mime="application/json")
    _, got_mk2 = store.get_active_key(scope)
    ct2 = encrypt_bytes(b"hello-v2", mk=got_mk2, cat="workflow", relpath="b.json", mime="application/json")
    keyring = store.get_keyring(scope)
    assert decrypt_bytes(ct1, keyring)[1] == b"hello-v1"
    assert decrypt_bytes(ct2, keyring)[1] == b"hello-v2"


def test_discard_pending_key_explicit_and_all(tmp_path: Path):
    store = DriveVaultStore(data_dir=tmp_path)
    scope = _scope()
    v1 = store.generate_key(scope)
    assert store.discard_pending_key(scope, v1.key_info.key_id) == [v1.key_info.key_id]
    assert store.get_status(scope).keys == ()

    v2 = store.generate_key(scope)
    assert store.discard_pending_key(scope) == [v2.key_info.key_id]
    assert store.discard_pending_key(scope) == []
    with pytest.raises(VaultKeyNotFoundError):
        store.discard_pending_key(scope, v2.key_info.key_id)


# ---------------------------------------------------------------------------
# 4. Import, fingerprint conflict rejection, and disaster recovery
# ---------------------------------------------------------------------------


def test_import_key_does_not_replace_active_and_supports_disaster_recovery(tmp_path: Path):
    # Original VPS generates v1 and rotates to v2
    src_store = DriveVaultStore(data_dir=tmp_path / "vps-old")
    scope = _scope()
    v1 = src_store.generate_key(scope)
    src_store.confirm_backup(scope, v1.key_info.key_id, v1.backup_json)
    src_store.activate_key(scope, v1.key_info.key_id)

    v2 = src_store.generate_key(scope)
    src_store.confirm_backup(scope, v2.key_info.key_id, v2.backup_json)
    src_store.activate_key(scope, v2.key_info.key_id)

    # Importing another historical key on old VPS does NOT change active_key_id
    hist_mk = generate_master_key()
    hist_backup = format_key_file(hist_mk)
    hist_kid, _ = parse_key_file(hist_backup)
    imp = src_store.import_key(scope, hist_backup)
    assert imp.already_existed is False
    assert imp.key_info.state == KEY_STATE_DECRYPT_ONLY
    assert imp.key_info.backup_confirmed is False
    assert src_store.get_status(scope).active_key_id == v2.key_info.key_id

    # Re-importing identical key is idempotent
    imp_dup = src_store.import_key(scope, hist_backup)
    assert imp_dup.already_existed is True
    assert imp_dup.key_info.key_id == hist_kid

    # Disaster recovery on brand-new VPS: import v1 & v2 -> read-only decrypt immediately
    dr_store = DriveVaultStore(data_dir=tmp_path / "vps-new")
    dr_store.import_key(scope, v1.backup_json)
    dr_store.import_key(scope, v2.backup_json)
    dr_status = dr_store.get_status(scope)
    assert dr_status.active_key_id is None
    assert set(dr_store.get_keyring(scope).keys()) == {v1.key_info.key_id, v2.key_info.key_id}

    # Explicit confirmation + activation required before enabling writes on recovered VPS
    with pytest.raises(VaultBackupUnconfirmedError):
        dr_store.activate_key(scope, v2.key_info.key_id)
    dr_store.confirm_backup(scope, v2.key_info.key_id, v2.backup_json)
    dr_store.activate_key(scope, v2.key_info.key_id)
    assert dr_store.get_active_key(scope)[0] == v2.key_info.key_id


def test_import_rejects_same_fingerprint_different_key_material(tmp_path: Path, monkeypatch):
    store = DriveVaultStore(data_dir=tmp_path)
    scope = _scope()
    mk1 = generate_master_key()
    mk2 = generate_master_key()
    assert mk1 != mk2
    kid1 = compute_key_id(mk1).hex()

    store.import_key(scope, format_key_file(mk1))

    # Simulate a key_id collision returning mk2 with kid1 to verify defense-in-depth rejection
    monkeypatch.setattr(drive_vault, "parse_key_file", lambda _raw: (kid1, mk2))
    with pytest.raises(VaultKeyConflictError):
        store.import_key(scope, "ignored")

    # Original stored key remains untouched
    assert store.get_key_by_id(scope, kid1) == mk1


# ---------------------------------------------------------------------------
# 5. Corruption & missing vault fail-closed (never recreate or overwrite)
# ---------------------------------------------------------------------------


def test_corrupt_vault_fails_closed_and_is_never_overwritten(tmp_path: Path):
    store = DriveVaultStore(data_dir=tmp_path)
    scope = _scope()
    v1 = store.generate_key(scope)
    v1_kid = v1.key_info.key_id
    store.confirm_backup(scope, v1_kid, v1.backup_json)
    store.activate_key(scope, v1_kid)
    vpath = store.vault_path(scope)
    valid_doc = json.loads(vpath.read_text(encoding="utf-8"))

    # Missing vault with allow_create=False refuses silent recreation
    empty_store = DriveVaultStore(data_dir=tmp_path / "empty")
    with pytest.raises(VaultMissingError):
        empty_store.generate_key(scope, allow_create=False)
    with pytest.raises(VaultMissingError):
        empty_store.import_key(scope, v1.backup_json, allow_create=False)
    assert not empty_store.vault_root.exists()

    corrupt_payloads: list[bytes] = [
        b"",
        b"{not valid json",
        b"\xef\xbb\xbf" + json.dumps(valid_doc).encode("utf-8"),  # UTF-8 BOM
        b'{"format":"CGS-DRIVE-VAULT-1","format":"CGS-DRIVE-VAULT-1"}',  # duplicate key
        json.dumps({**valid_doc, "format": "UNKNOWN"}).encode("utf-8"),
        json.dumps({**valid_doc, "version": 2}).encode("utf-8"),
        json.dumps({**valid_doc, "active_key_id": "0" * 32}).encode("utf-8"),
        json.dumps({**valid_doc, "active_key_id": None}).encode("utf-8"),  # entry still active
        json.dumps(
            {
                **valid_doc,
                "keys": [{**valid_doc["keys"][0], "backup_confirmed_at": None}],
            }
        ).encode("utf-8"),  # active without backup confirmation
        json.dumps(
            {
                **valid_doc,
                "keys": [{**valid_doc["keys"][0], "state": "unknown_state"}],
            }
        ).encode("utf-8"),
        json.dumps(
            {
                **valid_doc,
                "keys": [{**valid_doc["keys"][0], "key": json.loads(format_key_file(generate_master_key()))["key"]}],
            }
        ).encode("utf-8"),  # key bytes don't match key_id
        json.dumps(
            {
                **valid_doc,
                "keys": [valid_doc["keys"][0], valid_doc["keys"][0]],
            }
        ).encode("utf-8"),  # duplicate key_id
    ]

    for payload in corrupt_payloads:
        vpath.write_bytes(payload)
        os.chmod(vpath, 0o600)
        with pytest.raises(VaultCorruptError):
            store.get_status(scope)
        with pytest.raises(VaultCorruptError):
            store.generate_key(scope, replace_pending=True)
        with pytest.raises(VaultCorruptError):
            store.import_key(scope, format_key_file(generate_master_key()))
        # Corrupt file bytes must NEVER be overwritten or replaced
        assert vpath.read_bytes() == payload


# ---------------------------------------------------------------------------
# 6. Concurrency (threads + multi-process file lock) & ENCRYPTION_KEY independence
# ---------------------------------------------------------------------------


def test_multithread_concurrent_imports_preserve_all_keys(tmp_path: Path):
    store = DriveVaultStore(data_dir=tmp_path)
    scope = _scope()
    backups = [format_key_file(generate_master_key()) for _ in range(16)]
    expected_kids = {parse_key_file(b)[0] for b in backups}

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda b: store.import_key(scope, b), backups))

    assert len(results) == 16
    assert set(store.get_keyring(scope).keys()) == expected_kids
    # No leftover temporary files
    leftovers = [p.name for p in store.scope_dir(scope).iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_multiprocess_concurrent_imports_use_cross_process_lock(tmp_path: Path):
    scope = _scope()
    backups = [format_key_file(generate_master_key()) for _ in range(8)]
    expected_kids = {parse_key_file(b)[0] for b in backups}

    worker_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from app.gpu.drive_vault import DriveVaultStore, VaultScope\n"
        "store = DriveVaultStore(data_dir=Path(sys.argv[1]))\n"
        "scope = VaultScope('owner-1', 'acc-1', 'native-comfy')\n"
        "store.import_key(scope, sys.argv[2])\n"
    )
    env = {**os.environ, "PYTHONPATH": str(API_DIR)}
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_code, str(tmp_path), backup],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for backup in backups
    ]
    for proc in procs:
        _, stderr = proc.communicate(timeout=30)
        assert proc.returncode == 0, stderr

    store = DriveVaultStore(data_dir=tmp_path)
    assert set(store.get_keyring(scope).keys()) == expected_kids
    leftovers = [p.name for p in store.scope_dir(scope).iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_vault_is_independent_of_encryption_key(tmp_path: Path, monkeypatch):
    from app.config import settings as global_settings

    scope = _scope()
    store = DriveVaultStore(data_dir=tmp_path)

    monkeypatch.setattr(global_settings, "encryption_key", "key-alpha-1234567890")
    gen = store.generate_key(scope)
    kid = gen.key_info.key_id
    store.confirm_backup(scope, kid, gen.backup_json)
    store.activate_key(scope, kid)
    _, mk_before = store.get_active_key(scope)

    # Rotating ENCRYPTION_KEY must not affect Drive vault decryption or key IDs
    monkeypatch.setattr(global_settings, "encryption_key", "completely-different-key-99999")
    got_kid, mk_after = store.get_active_key(scope)
    assert got_kid == kid
    assert mk_after == mk_before
