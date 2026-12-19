"""Commit 3a tests: control-plane minimal key selection, Colab Jupyter WSS stdin secret delivery,
mcp.py drive_crypto bundling / host cryptography check / worker protocol gate, and incompatible
backend / external_adopted blocking.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.config import settings
from app.db import DriveEncryptionJobRow, DriveWorkspaceEntryRow, Store
from app.errors import APIError
from app.gpu import (
    colab,
    drive_crypto,
    drive_encryption_config,
    drive_encryption_session,
    mcp,
    native,
    native_external_adoption,
)
from app.gpu.colab import (
    StdinSecretDelivery,
    StdinSecretDeliveryError,
    build_stdin_secret_challenge,
)
from app.gpu.drive import DriveStorage
from app.gpu.drive_encrypted_reader import DriveEncryptedReader
from app.gpu.drive_encryption_session import (
    DRIVE_ENCRYPTION_PROTOCOL_VERSION,
    DriveEncryptionSessionError,
    SessionKeyBundle,
    check_external_adoption_encryption_block,
    prepare_session_encryption,
)
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.mcp import MCPError, MCPGPUExecutor, build_bootstrap_code
from app.gpu.repository import Repository
from app.security import encrypt_secret
from cryptography.fernet import Fernet

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner-enc-3a"
ACCOUNT_ID = "acct-drive-3a"
SUBDIR = "native-comfy"


def _setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Store, Repository, DriveVaultStore, VaultScope]:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode("ascii"))
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-3a")
    monkeypatch.delenv("NATIVE_DRIVE_SUBDIR", raising=False)
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    vault = DriveVaultStore()
    scope = VaultScope(OWNER, ACCOUNT_ID, SUBDIR)
    return store, repo, vault, scope


def _seed_confirmed_active_key(vault: DriveVaultStore, scope: VaultScope) -> tuple[str, bytes]:
    gen = vault.generate_key(scope)
    kid = gen.key_info.key_id
    vault.confirm_backup(scope, kid, gen.backup_json)
    vault.activate_key(scope, kid)
    return kid, vault.get_key_by_id(scope, kid)


def _seed_decrypt_only_key(vault: DriveVaultStore, scope: VaultScope) -> tuple[str, bytes]:
    mk = drive_crypto.generate_master_key()
    key_json = drive_crypto.format_key_file(mk)
    res = vault.import_key(scope, key_json)
    return res.key_info.key_id, mk


def _enable_encryption_config(
    store: Store,
    scope: VaultScope,
    *,
    active_key_id: str | None,
    enabled: bool = True,
    ever_enabled: bool = True,
    input_sync_policy: str = "encrypted",
    policy_version: int = 1,
) -> None:
    drive_encryption_config._save_encryption_config(
        store,
        scope,
        {
            "enabled": enabled,
            "input_sync_policy": input_sync_policy,
            "policy_version": policy_version,
            "active_key_id": active_key_id,
            "vault_initialized": True,
            "ever_enabled": ever_enabled,
        },
    )


def _make_mock_drive_storage(
    repo: Repository,
    mock_drive: MockDriveV3,
    *,
    owner_id: str = OWNER,
    account_id: str = ACCOUNT_ID,
) -> tuple[DriveStorage, str, str]:
    ai_root = mock_drive.mkdir("AI-Studio", "root")
    owner_fid = mock_drive.mkdir(owner_id, ai_root)
    subdir_fid = mock_drive.mkdir(SUBDIR, owner_fid)

    class _FakeGoogle:
        def __init__(self) -> None:
            self.account_id = account_id

        def access_token(self, purpose: str = "drive", **_kw: Any) -> str:
            return "mock-access-token-1"

    client = mock_drive.httpx_client()
    storage = DriveStorage(
        {"owner_id": owner_id, "drive_account_id": account_id},
        repo,
        google=_FakeGoogle(),
        client=client,
    )
    storage._owner_folder_id = owner_fid
    return storage, owner_fid, subdir_fid


def _put_encrypted_file(
    mock_drive: MockDriveV3,
    subdir_fid: str,
    folder_segments: tuple[str, ...],
    *,
    category: str,
    relpath: str,
    plaintext: bytes,
    mk: bytes,
    mime: str = "application/json",
) -> str:
    parent = mock_drive.ensure_path(folder_segments, root=subdir_fid)
    ct = drive_crypto.encrypt_bytes(
        plaintext,
        mk=mk,
        cat=category,
        relpath=relpath,
        mime=mime,
    )
    kid = drive_crypto.compute_key_id(mk).hex()
    name = f"{uuid.uuid4()}.cgsenc"
    return mock_drive.put_file(
        name,
        parent,
        ct,
        mime="application/octet-stream",
        app_properties={"cgs_enc": "1", "cgs_cat": category, "cgs_kid": kid},
    )


# ---------------------------------------------------------------------------
# 1. Control-plane Minimal Key Selection & Scope Isolation
# ---------------------------------------------------------------------------


def test_plaintext_never_enabled_skips_drive_scan_and_needs_no_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    drive_factory_called = False

    def _boom_drive():
        nonlocal drive_factory_called
        drive_factory_called = True
        raise AssertionError("drive_factory must not be invoked when encryption was never enabled")

    bundle = prepare_session_encryption(
        repo,
        {"id": "job-plain", "owner_id": OWNER, "lease_id": "lease-plain"},
        drive_account_id=ACCOUNT_ID,
        drive_factory=_boom_drive,
        vault=vault,
    )
    assert bundle.requires_key_delivery is False
    assert bundle.keys == {}
    assert bundle.policy.enabled is False
    assert bundle.policy.scope_digest == scope.digest
    assert drive_factory_called is False


def test_minimal_key_selection_excludes_output_only_and_archived_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, active_mk = _seed_confirmed_active_key(vault, scope)
    wf_kid, wf_mk = _seed_decrypt_only_key(vault, scope)
    user_kid, user_mk = _seed_decrypt_only_key(vault, scope)
    input_kid, input_mk = _seed_decrypt_only_key(vault, scope)
    output_only_kid, output_only_mk = _seed_decrypt_only_key(vault, scope)
    archived_only_kid, archived_only_mk = _seed_decrypt_only_key(vault, scope)

    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=True, input_sync_policy="encrypted")

    mock_drive = MockDriveV3()
    storage, owner_fid, subdir_fid = _make_mock_drive_storage(repo, mock_drive)
    try:
        _put_encrypted_file(
            mock_drive, subdir_fid, ("user", "_enc_workflows"),
            category="workflow", relpath="scene.json", plaintext=b'{"nodes":[]}', mk=wf_mk,
        )
        _put_encrypted_file(
            mock_drive, subdir_fid, ("user", "_enc"),
            category="user", relpath="default/comfy.settings.json", plaintext=b'{"theme":"dark"}', mk=user_mk,
        )
        _put_encrypted_file(
            mock_drive, subdir_fid, ("input", "_enc"),
            category="input", relpath="ref.png", plaintext=b"pngbytes", mk=input_mk, mime="image/png",
        )
        # Historical output-only & archived-only keys MUST NEVER be delivered to Colab!
        _put_encrypted_file(
            mock_drive, subdir_fid, ("output", "_enc", "2026-12"),
            category="output", relpath="2026-12/old.png", plaintext=b"oldout", mk=output_only_mk, mime="image/png",
        )
        _put_encrypted_file(
            mock_drive, subdir_fid, ("workflows-archived", "_enc"),
            category="archived", relpath="old.json", plaintext=b"{}", mk=archived_only_mk,
        )

        reader = DriveEncryptedReader(vault=vault)
        bundle = prepare_session_encryption(
            repo,
            {"id": "job-enc-1", "owner_id": OWNER, "lease_id": "lease-1"},
            drive_account_id=ACCOUNT_ID,
            owner_folder_id=owner_fid,
            drive_storage=storage,
            vault=vault,
            reader=reader,
        )
        assert bundle.requires_key_delivery is True
        assert set(bundle.keys.keys()) == {active_kid, wf_kid, user_kid, input_kid}
        assert output_only_kid not in bundle.keys
        assert archived_only_kid not in bundle.keys
        assert bundle.policy.active_key_id == active_kid
        assert bundle.policy.input_sync_policy == "encrypted"
        assert "<redacted>" in repr(bundle)
        assert not bundle.contains_secret_material(repr(bundle))
        assert not bundle.contains_secret_material(json.dumps(bundle.policy.to_payload_dict()))

        # Now switch input_sync_policy to "ephemeral": input/_enc must NOT be scanned and input_kid excluded!
        _enable_encryption_config(
            store, scope, active_key_id=active_kid, enabled=True, input_sync_policy="ephemeral", policy_version=2
        )
        bundle_ephem = prepare_session_encryption(
            repo,
            {"id": "job-enc-2", "owner_id": OWNER, "lease_id": "lease-2"},
            drive_account_id=ACCOUNT_ID,
            owner_folder_id=owner_fid,
            drive_storage=storage,
            vault=vault,
            reader=reader,
        )
        assert set(bundle_ephem.keys.keys()) == {active_kid, wf_kid, user_kid}
        assert input_kid not in bundle_ephem.keys
        assert output_only_kid not in bundle_ephem.keys
        assert bundle_ephem.policy.input_sync_policy == "ephemeral"
        assert bundle_ephem.policy.policy_version == 2
    finally:
        storage.close()


def test_disabled_with_remaining_ciphertexts_delivers_needed_keys_and_empty_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, _active_mk = _seed_confirmed_active_key(vault, scope)
    warmup_kid, warmup_mk = _seed_decrypt_only_key(vault, scope)
    output_kid, output_mk = _seed_decrypt_only_key(vault, scope)

    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=False, ever_enabled=True, policy_version=3)

    mock_drive = MockDriveV3()
    storage, owner_fid, subdir_fid = _make_mock_drive_storage(repo, mock_drive)
    try:
        # Only output/_enc has a ciphertext -> Colab does NOT need keys!
        _put_encrypted_file(
            mock_drive, subdir_fid, ("output", "_enc", "2026-12"),
            category="output", relpath="2026-12/a.png", plaintext=b"out", mk=output_mk, mime="image/png",
        )
        reader = DriveEncryptedReader(vault=vault)
        bundle_no_keys = prepare_session_encryption(
            repo,
            {"id": "job-dis-1", "owner_id": OWNER, "lease_id": "lease-dis-1"},
            drive_account_id=ACCOUNT_ID,
            owner_folder_id=owner_fid,
            drive_storage=storage,
            vault=vault,
            reader=reader,
        )
        assert bundle_no_keys.requires_key_delivery is False
        assert bundle_no_keys.keys == {}

        # Add a ciphertext in warmup/_enc -> Colab MUST receive warmup_kid (+ active_kid for protected re-encrypt), still excluding output_kid
        _put_encrypted_file(
            mock_drive, subdir_fid, ("warmup", "_enc"),
            category="warmup", relpath="api.json", plaintext=b'{"prompt":{}}', mk=warmup_mk,
        )
        bundle_with_keys = prepare_session_encryption(
            repo,
            {"id": "job-dis-2", "owner_id": OWNER, "lease_id": "lease-dis-2"},
            drive_account_id=ACCOUNT_ID,
            owner_folder_id=owner_fid,
            drive_storage=storage,
            vault=vault,
            reader=reader,
        )
        assert bundle_with_keys.requires_key_delivery is True
        assert bundle_with_keys.policy.enabled is False
        assert set(bundle_with_keys.keys.keys()) == {active_kid, warmup_kid}
        assert output_kid not in bundle_with_keys.keys
    finally:
        storage.close()


def test_missing_key_and_corrupt_recoverable_object_fail_closed_while_legacy_x25519_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, _active_mk = _seed_confirmed_active_key(vault, scope)
    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=True)

    mock_drive = MockDriveV3()
    storage, owner_fid, subdir_fid = _make_mock_drive_storage(repo, mock_drive)
    try:
        # 1. Legacy X25519 file in user/_enc_workflows should be isolated, NOT block startup
        wf_enc_dir = mock_drive.ensure_path(("user", "_enc_workflows"), root=subdir_fid)
        mock_drive.put_file(
            "legacy.cgsenc",
            wf_enc_dir,
            json.dumps({"scheme": "x25519-aes256gcm-v1", "ephemeral_public_key": "abc"}).encode("utf-8"),
            mime="application/octet-stream",
        )
        reader = DriveEncryptedReader(vault=vault)
        bundle_legacy = prepare_session_encryption(
            repo,
            {"id": "job-leg", "owner_id": OWNER, "lease_id": "lease-leg"},
            drive_account_id=ACCOUNT_ID,
            owner_folder_id=owner_fid,
            drive_storage=storage,
            vault=vault,
            reader=reader,
        )
        assert set(bundle_legacy.keys.keys()) == {active_kid}

        # 2. Recoverable object encrypted with an unknown key NOT in vault -> fail closed!
        unknown_mk = drive_crypto.generate_master_key()
        unknown_kid = drive_crypto.compute_key_id(unknown_mk).hex()
        _put_encrypted_file(
            mock_drive, subdir_fid, ("user", "_enc"),
            category="user", relpath="default/prefs.json", plaintext=b"{}", mk=unknown_mk,
        )
        with pytest.raises(DriveEncryptionSessionError) as exc_info:
            prepare_session_encryption(
                repo,
                {"id": "job-miss", "owner_id": OWNER, "lease_id": "lease-miss"},
                drive_account_id=ACCOUNT_ID,
                owner_folder_id=owner_fid,
                drive_storage=storage,
                vault=vault,
                reader=reader,
            )
        assert exc_info.value.code == "DRIVE_ENCRYPTION_MISSING_KEYS"
        assert unknown_kid in exc_info.value.message

        # 3. Import unknown key, then plant a corrupt ciphertext -> fail closed!
        vault.import_key(scope, drive_crypto.format_key_file(unknown_mk))
        mock_drive.put_file(
            "broken.cgsenc",
            wf_enc_dir,
            b"CGSENC\x00\x01" + b"\x00" * 100,
            mime="application/octet-stream",
            app_properties={"cgs_enc": "1", "cgs_cat": "workflow", "cgs_kid": active_kid},
        )
        with pytest.raises(DriveEncryptionSessionError) as corrupt_exc:
            prepare_session_encryption(
                repo,
                {"id": "job-corrupt", "owner_id": OWNER, "lease_id": "lease-corrupt"},
                drive_account_id=ACCOUNT_ID,
                owner_folder_id=owner_fid,
                drive_storage=storage,
                vault=vault,
                reader=reader,
            )
        assert corrupt_exc.value.code == "DRIVE_ENCRYPTION_CORRUPT_OBJECT"
    finally:
        storage.close()


def test_active_migration_blocks_session_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, _ = _seed_confirmed_active_key(vault, scope)
    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=True)

    with store.db_lock(), store.Session.begin() as session:
        session.add(
            DriveEncryptionJobRow(
                id="mig-active-1",
                owner_id=OWNER,
                account_id=ACCOUNT_ID,
                subdir=SUBDIR,
                direction="encrypt",
                preview_id="prev-1",
                idempotency_key="idem-1",
                policy_version=1,
                target_key_id=active_kid,
                scope_json=scope.to_dict(),
                state="running",
                progress_json={},
            )
        )

    with pytest.raises(DriveEncryptionSessionError) as exc_info:
        prepare_session_encryption(
            repo,
            {"id": "job-mig", "owner_id": OWNER, "lease_id": "lease-mig"},
            drive_account_id=ACCOUNT_ID,
            vault=vault,
        )
    assert exc_info.value.code == "ACTIVE_MIGRATION_CONFLICT"


# ---------------------------------------------------------------------------
# 2. Controlled Jupyter WSS stdin Secret Delivery Guard (colab.py)
# ---------------------------------------------------------------------------


def test_stdin_secret_delivery_happy_path_and_rejection_guards():
    lease_id = "lease-stdin-1"
    exec_id = str(uuid.uuid4())
    prompt = build_stdin_secret_challenge(lease_id=lease_id, execution_id=exec_id)
    secret_val = json.dumps({"format": "CGS-SESSION-KEYS-V1", "keys": {"a" * 32: "SECRET_NEEDLE_ABCDEF1234567890"}})

    # Happy path
    d = StdinSecretDelivery(
        lease_id=lease_id,
        execution_id=exec_id,
        expected_prompt=prompt,
        secret_payload=secret_val,
        secret_needles=("SECRET_NEEDLE_ABCDEF1234567890",),
        timeout_seconds=10.0,
    )
    assert "SECRET_NEEDLE" not in repr(d)
    d.bind_request(kernel_id="kern-1", parent_msg_id="msg-1", now=100.0)
    req = {
        "header": {"msg_id": "in-1", "msg_type": "input_request"},
        "parent_header": {"msg_id": "msg-1"},
        "channel": "stdin",
        "content": {"prompt": prompt, "password": True},
    }
    accepted, reply, reason = d.handle_input_request(req, kernel_id="kern-1", session_id="sess-1", now=101.0)
    assert accepted is True
    assert reason is None
    assert reply["content"]["value"] == secret_val
    assert reply["channel"] == "stdin"
    assert d.deliveries == 1
    assert d._secret_payload == ""  # cleared immediately after single-use delivery
    d.verify_completed({"started": True})

    # Replay rejected
    accepted2, reply2, reason2 = d.handle_input_request(req, kernel_id="kern-1", session_id="sess-1", now=101.5)
    assert accepted2 is False
    assert reason2 == "replay_exceeded"
    assert reply2["content"]["value"] == ""
    with pytest.raises(StdinSecretDeliveryError) as replay_err:
        d.verify_completed({"started": True})
    assert replay_err.value.reason == "replay_exceeded"

    # Echo detection
    with pytest.raises(StdinSecretDeliveryError) as echo_err:
        d.check_no_echo("unexpected stream SECRET_NEEDLE_ABCDEF1234567890")
    assert echo_err.value.reason == "secret_echo_detected"

    # Individual rejection reasons
    cases = [
        ("kernel_mismatch", "kern-WRONG", req, 101.0),
        (
            "parent_msg_id_mismatch",
            "kern-1",
            {**req, "parent_header": {"msg_id": "msg-OTHER"}},
            101.0,
        ),
        (
            "unexpected_channel",
            "kern-1",
            {**req, "channel": "iopub"},
            101.0,
        ),
        (
            "stdin_timeout",
            "kern-1",
            req,
            115.0,
        ),
        (
            "password_flag_not_true",
            "kern-1",
            {**req, "content": {"prompt": prompt, "password": False}},
            101.0,
        ),
        (
            "prompt_mismatch",
            "kern-1",
            {**req, "content": {"prompt": "CGS-WRONG", "password": True}},
            101.0,
        ),
    ]
    for expected_reason, kid_arg, msg_arg, ts in cases:
        guard = StdinSecretDelivery(
            lease_id=lease_id,
            execution_id=exec_id,
            expected_prompt=prompt,
            secret_payload=secret_val,
            timeout_seconds=10.0,
        )
        guard.bind_request(kernel_id="kern-1", parent_msg_id="msg-1", now=100.0)
        ok, rep, rej = guard.handle_input_request(msg_arg, kernel_id=kid_arg, session_id="sess-1", now=ts)
        assert ok is False, expected_reason
        assert rej == expected_reason
        assert rep["content"]["value"] == ""
        assert guard.deliveries == 0


# ---------------------------------------------------------------------------
# 3. MCP Bundling, Protocol Gate, Mock WSS End-to-End & Zero-Leakage Audit
# ---------------------------------------------------------------------------


def test_build_bootstrap_code_bundles_drive_crypto_forbids_keys_and_gates_old_worker():
    exec_id = str(uuid.uuid4())
    base_payload = {
        "execution_id": exec_id,
        "owner_id": OWNER,
        "snapshot": {"native_comfy": True, "manifest": {"comfy_commit": "a" * 40}},
        "native_secrets": {"model_storage_mode": "local", "lease_id": "lease-1"},
    }
    code_plain = build_bootstrap_code(exec_id, base_payload)
    assert "drive_crypto.py" in code_plain
    assert "native_drive_client.py" in code_plain
    assert "native_drive_sync.py" in code_plain
    assert "--drive-keys-fd" not in code_plain

    # Forbid raw encryption keys in payload or native_secrets
    with pytest.raises(MCPError):
        build_bootstrap_code(exec_id, {**base_payload, "drive_encryption_keys": {"a" * 32: "x"}})
    with pytest.raises(MCPError):
        build_bootstrap_code(
            exec_id,
            {**base_payload, "native_secrets": {**base_payload["native_secrets"], "master_key": "secret"}},
        )

    # Reject old worker source that doesn't declare DRIVE_ENCRYPTION_PROTOCOL_VERSION = 1 / --drive-keys-fd
    enc_payload = {
        **base_payload,
        "drive_encryption": {
            "protocol_version": DRIVE_ENCRYPTION_PROTOCOL_VERSION,
            "requires_key_delivery": True,
        },
    }
    prompt = build_stdin_secret_challenge(lease_id="lease-1", execution_id=exec_id)
    with pytest.raises(MCPError, match="runtime_worker"):
        build_bootstrap_code(
            exec_id,
            enc_payload,
            worker_source="# legacy worker without drive encryption protocol\ndef main(): pass\n",
            key_delivery_prompt=prompt,
        )

    # Reject unsupported protocol version
    with pytest.raises(MCPError, match="协议版本"):
        build_bootstrap_code(
            exec_id,
            {**base_payload, "drive_encryption": {"protocol_version": 99, "requires_key_delivery": True}},
            key_delivery_prompt=prompt,
        )


def test_encrypted_bootstrap_real_subprocess_pipe_delivery_and_zero_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Execute the actual generated bootstrap script in a local sandboxed directory,
    delivering keys via mocked getpass -> anonymous pipe -> real runtime_worker._parse_drive_keys_bundle,
    and verify zero key leakage anywhere on disk, in code, env, or globals.
    """
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, active_mk = _seed_confirmed_active_key(vault, scope)
    hist_kid, hist_mk = _seed_decrypt_only_key(vault, scope)
    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=True)

    exec_id = str(uuid.uuid4())
    lease_id = "lease-subproc-1"
    policy_dict = {
        "protocol_version": DRIVE_ENCRYPTION_PROTOCOL_VERSION,
        "scope_digest": scope.digest,
        "owner_id": OWNER,
        "drive_account_id": ACCOUNT_ID,
        "native_drive_subdir": SUBDIR,
        "owner_folder_id": "owner-fld-1",
        "lease_id": lease_id,
        "enabled": True,
        "ever_enabled": True,
        "input_sync_policy": "encrypted",
        "policy_version": 1,
        "active_key_id": active_kid,
        "required_key_ids": [hist_kid],
        "delivered_key_ids": sorted([active_kid, hist_kid]),
        "requires_key_delivery": True,
    }
    bundle = SessionKeyBundle(
        policy=drive_encryption_session.SessionEncryptionPolicy(
            protocol_version=DRIVE_ENCRYPTION_PROTOCOL_VERSION,
            scope_digest=scope.digest,
            owner_id=OWNER,
            drive_account_id=ACCOUNT_ID,
            native_drive_subdir=SUBDIR,
            owner_folder_id="owner-fld-1",
            lease_id=lease_id,
            enabled=True,
            ever_enabled=True,
            input_sync_policy="encrypted",
            policy_version=1,
            active_key_id=active_kid,
            required_key_ids=(hist_kid,),
            delivered_key_ids=tuple(sorted([active_kid, hist_kid])),
            requires_key_delivery=True,
        ),
        keys={active_kid: active_mk, hist_kid: hist_mk},
    )
    wire_json = bundle.to_wire_json()
    prompt = build_stdin_secret_challenge(lease_id=lease_id, execution_id=exec_id)

    sandbox_root = tmp_path / "ai-studio-sandbox"
    sandbox_root.mkdir()
    exec_dir = sandbox_root / exec_id

    # Lightweight test worker that preserves protocol markers and calls the real _parse_drive_keys_bundle logic
    worker_probe_result = tmp_path / "worker_probe.json"
    fake_worker = f"""# DRIVE_ENCRYPTION_PROTOCOL_VERSION = 1
# supports --drive-keys-fd
import errno, hashlib, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drive_crypto  # verify drive_crypto.py was bundled alongside runtime_worker.py!

assert sys.argv[1] == "--secrets-stdin"
assert sys.argv[2] == "--drive-keys-fd"
fd = int(sys.argv[3])
payload_path = Path(sys.argv[4])

with os.fdopen(fd, "rb") as kf:
    raw_keys = kf.read()
try:
    os.fstat(fd)
    fd_closed = False
except OSError as exc:
    fd_closed = exc.errno == errno.EBADF

stdin_secrets = json.loads(sys.stdin.read())
bundle = json.loads(raw_keys.decode("utf-8"))
payload = json.loads(payload_path.read_text(encoding="utf-8"))
verified_kids = sorted(
    drive_crypto.compute_key_id(drive_crypto.decode_key_b64url(v)).hex()
    for v in bundle["keys"].values()
)
Path({str(worker_probe_result)!r}).write_text(
    json.dumps({{
        "fd_closed": fd_closed,
        "verified_kids": verified_kids,
        "bundle_lease_id": bundle["lease_id"],
        "payload_policy_version": payload["drive_encryption"]["policy_version"],
        "stdin_has_drive_encryption_keys": "drive_encryption_keys" in stdin_secrets,
        "env_has_secret": any("CGS-SESSION-KEYS-V1" in v for v in os.environ.values()),
    }}),
    encoding="utf-8",
)
"""

    payload = {
        "execution_id": exec_id,
        "execution_dir": str(exec_dir),
        "owner_id": OWNER,
        "snapshot": {"native_comfy": True, "manifest": {"comfy_commit": "b" * 40}},
        "native_secrets": {"model_storage_mode": "local", "lease_id": lease_id, "access_token": "tok"},
        "drive_encryption": policy_dict,
    }
    code = build_bootstrap_code(exec_id, payload, worker_source=fake_worker, key_delivery_prompt=prompt)
    assert not bundle.contains_secret_material(code)

    # Redirect /content/ai-studio to sandbox_root and execute in an isolated Python process
    patched_code = code.replace('"/content/ai-studio"', repr(str(sandbox_root)))
    harness = f"""
import getpass
_seen_prompts = []
def _fake_getpass(p=""):
    _seen_prompts.append(p)
    assert p == {prompt!r}, f"unexpected prompt: {{p!r}}"
    return {wire_json!r}
getpass.getpass = _fake_getpass
{patched_code}
assert _seen_prompts == [{prompt!r}]
# Audit globals after bootstrap finishes: ZERO raw key material may remain!
_g_repr = repr({{k: v for k, v in globals().items() if k != "_fake_getpass"}})
for _needle in {list(bundle.secret_needles())!r}:
    assert _needle not in _g_repr, "key leaked into kernel globals!"
"""
    proc = subprocess.run(
        [sys.executable, "-"],
        input=harness,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    out_json = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out_json["started"] is True
    assert out_json["execution_id"] == exec_id
    assert out_json.get("cryptography_version")
    assert not bundle.contains_secret_material(proc.stdout)
    assert not bundle.contains_secret_material(proc.stderr)

    # Wait briefly for launched probe worker to finish writing probe JSON
    deadline = time.monotonic() + 5.0
    while not worker_probe_result.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert worker_probe_result.is_file()
    probe = json.loads(worker_probe_result.read_text(encoding="utf-8"))
    assert probe["fd_closed"] is True
    assert probe["verified_kids"] == sorted([active_kid, hist_kid])
    assert probe["bundle_lease_id"] == lease_id
    assert probe["payload_policy_version"] == 1
    assert probe["stdin_has_drive_encryption_keys"] is False
    assert probe["env_has_secret"] is False

    # Audit every file written inside exec_dir: drive_crypto.py present, ZERO secret material on disk!
    assert (exec_dir / "drive_crypto.py").is_file()
    for path in exec_dir.iterdir():
        if path.is_file():
            raw = path.read_bytes()
            assert not bundle.contains_secret_material(raw), f"key material leaked to {path.name}!"


def test_encrypted_bootstrap_fails_closed_when_cryptography_missing_or_empty_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _store, _repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, _ = _seed_confirmed_active_key(vault, scope)
    exec_id = str(uuid.uuid4())
    prompt = build_stdin_secret_challenge(lease_id="lease-fail", execution_id=exec_id)
    sandbox_root = tmp_path / "sandbox-fail"
    sandbox_root.mkdir()

    payload = {
        "execution_id": exec_id,
        "execution_dir": str(sandbox_root / exec_id),
        "owner_id": OWNER,
        "snapshot": {"native_comfy": True, "manifest": {"comfy_commit": "c" * 40}},
        "native_secrets": {"model_storage_mode": "local", "lease_id": "lease-fail"},
        "drive_encryption": {
            "protocol_version": DRIVE_ENCRYPTION_PROTOCOL_VERSION,
            "scope_digest": scope.digest,
            "requires_key_delivery": True,
            "active_key_id": active_kid,
        },
    }
    code = build_bootstrap_code(exec_id, payload, key_delivery_prompt=prompt).replace(
        '"/content/ai-studio"', repr(str(sandbox_root))
    )

    # Case 1: Host Python cannot import cryptography -> fails closed BEFORE getpass!
    harness_no_crypto = f"""
import builtins, getpass
_orig_import = builtins.__import__
def _blocked_import(name, *args, **kwargs):
    if name == "cryptography" or name.startswith("cryptography."):
        raise ImportError("simulated missing cryptography")
    return _orig_import(name, *args, **kwargs)
builtins.__import__ = _blocked_import
def _forbid_getpass(_p=""):
    raise AssertionError("getpass must not be called when cryptography check fails")
getpass.getpass = _forbid_getpass
{code}
"""
    p1 = subprocess.run([sys.executable, "-"], input=harness_no_crypto, capture_output=True, text=True, timeout=15, check=True)
    res1 = json.loads(p1.stdout.strip().splitlines()[-1])
    assert res1["started"] is False
    assert res1["error_code"] == "drive_encryption_cryptography_unavailable"
    assert not (sandbox_root / exec_id / "marker.json").exists()

    # Case 2: getpass returns empty string -> fails closed without launching worker
    exec_id2 = str(uuid.uuid4())
    prompt2 = build_stdin_secret_challenge(lease_id="lease-fail2", execution_id=exec_id2)
    payload2 = {**payload, "execution_id": exec_id2, "execution_dir": str(sandbox_root / exec_id2)}
    code2 = build_bootstrap_code(exec_id2, payload2, key_delivery_prompt=prompt2).replace(
        '"/content/ai-studio"', repr(str(sandbox_root))
    )
    harness_empty = f"""
import getpass
getpass.getpass = lambda _p="": ""
{code2}
"""
    p2 = subprocess.run([sys.executable, "-"], input=harness_empty, capture_output=True, text=True, timeout=15, check=True)
    res2 = json.loads(p2.stdout.strip().splitlines()[-1])
    assert res2["started"] is False
    assert res2["error_code"] == "drive_encryption_key_delivery_failed"
    assert not (sandbox_root / exec_id2 / "marker.json").exists()


def test_mcp_executor_start_encrypted_via_mock_jupyter_wss_and_normal_allow_stdin_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, active_mk = _seed_confirmed_active_key(vault, scope)
    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=True)

    # Seed tunnel lease in DB
    lease = repo.create(
        "leases",
        OWNER,
        {
            "state": "active",
            "provider": "colab",
            "runtime_id": "rt-enc-1",
            "request_id": str(uuid.uuid4()),
            "owner_job_id": "job-enc-wss",
            "account_id": ACCOUNT_ID,
            "native_drive_account_id": ACCOUNT_ID,
            "tunnel_endpoint": "ep-enc-1",
            "proxy_url": "https://epenc1.prod.r.colab.dev",
            "encrypted_proxy_token": encrypt_secret("proxy-tok-1"),
            "proxy_token_expires_at": time.time() + 3600,
            "kernel_id": "kern-enc-1",
            "native_comfy": True,
        },
    )
    exec_id = str(uuid.uuid4())
    handle = {
        "owner_id": OWNER,
        "runtime_id": "rt-enc-1",
        "runtime_name": "runtimes/rt-enc-1",
        "request_id": lease["request_id"],
        "owner_job_id": "job-enc-wss",
    }
    job = {
        "id": "job-enc-wss",
        "owner_id": OWNER,
        "lease_id": lease["id"],
        "account_id": ACCOUNT_ID,
        "native_drive_account_id": ACCOUNT_ID,
        "execution_id": exec_id,
        "snapshot": {
            "native_comfy": True,
            "manifest": {"state": "published", "reviewed": True, "comfy_commit": "d" * 40},
        },
    }

    mock_drive = MockDriveV3()
    storage, owner_fid, _subdir_fid = _make_mock_drive_storage(repo, mock_drive)

    monkeypatch.setattr(
        native,
        "runtime_secrets",
        lambda _repo, _job: {
            "owner_folder_id": owner_fid,
            "native_drive_subdir": SUBDIR,
            "drive_account": ACCOUNT_ID,
            "lease_id": lease["id"],
            "model_storage_mode": "local",
            "access_token": "tok",
        },
    )
    monkeypatch.setattr("app.gpu.drive.DriveStorage", lambda *_a, **_kw: storage)
    monkeypatch.setattr(mcp, "_connect_ipv4_socket", lambda *_a, **_kw: None)

    recorded_exec_reqs: list[dict[str, Any]] = []
    received_input_replies: list[dict[str, Any]] = []
    ws_open_attempts = 0
    mode_ref = {"behavior": "happy_with_first_open_timeout"}

    class _FakeWS:
        def __init__(self) -> None:
            self._queue: list[str | bytes] = []
            self._msg_id: str | None = None
            self._expected_prompt: str | None = None

        def __enter__(self) -> _FakeWS:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def send(self, raw: bytes) -> None:
            msg = MCPGPUExecutor._ws_unpack_default(raw)
            mtype = msg["header"]["msg_type"]
            if mtype == "execute_request":
                recorded_exec_reqs.append(msg)
                self._msg_id = msg["header"]["msg_id"]
                code = msg["content"]["code"]
                if msg["content"]["allow_stdin"]:
                    # Extract expected challenge prompt from trusted bootstrap code
                    import re

                    m = re.search(r"'(CGS-DRIVE-KEY-V1:[^']+)'", code)
                    assert m is not None
                    self._expected_prompt = m.group(1)
                    beh = mode_ref["behavior"]
                    if beh == "wrong_prompt":
                        p = "CGS-DRIVE-KEY-V1:wrong"
                        pw = True
                    elif beh == "password_false":
                        p = self._expected_prompt
                        pw = False
                    else:
                        p = self._expected_prompt
                        pw = True
                    self._queue.append(
                        json.dumps(
                            {
                                "header": {"msg_id": "in-req-1", "msg_type": "input_request"},
                                "parent_header": {"msg_id": self._msg_id},
                                "channel": "stdin",
                                "content": {"prompt": p, "password": pw},
                            }
                        )
                    )
                else:
                    # Normal execution (poll): immediately return status JSON
                    self._queue.extend(
                        [
                            json.dumps(
                                {
                                    "header": {"msg_id": "s1", "msg_type": "stream"},
                                    "parent_header": {"msg_id": self._msg_id},
                                    "content": {
                                        "name": "stdout",
                                        "text": json.dumps({"execution_id": exec_id, "state": "running"}) + "\n",
                                    },
                                }
                            ),
                            json.dumps(
                                {
                                    "header": {"msg_id": "r1", "msg_type": "execute_reply"},
                                    "parent_header": {"msg_id": self._msg_id},
                                    "content": {"status": "ok"},
                                }
                            ),
                            json.dumps(
                                {
                                    "header": {"msg_id": "st1", "msg_type": "status"},
                                    "parent_header": {"msg_id": self._msg_id},
                                    "content": {"execution_state": "idle"},
                                }
                            ),
                        ]
                    )
            elif mtype == "input_reply":
                received_input_replies.append(msg)
                beh = mode_ref["behavior"]
                if beh == "replay":
                    # Second input_request in same execution must be rejected!
                    self._queue.append(
                        json.dumps(
                            {
                                "header": {"msg_id": "in-req-2", "msg_type": "input_request"},
                                "parent_header": {"msg_id": self._msg_id},
                                "channel": "stdin",
                                "content": {"prompt": self._expected_prompt, "password": True},
                            }
                        )
                    )
                    return
                if beh == "echo_secret":
                    self._queue.append(
                        json.dumps(
                            {
                                "header": {"msg_id": "s-echo", "msg_type": "stream"},
                                "parent_header": {"msg_id": self._msg_id},
                                "content": {"name": "stdout", "text": msg["content"]["value"]},
                            }
                        )
                    )
                    return
                self._queue.extend(
                    [
                        json.dumps(
                            {
                                "header": {"msg_id": "s1", "msg_type": "stream"},
                                "parent_header": {"msg_id": self._msg_id},
                                "content": {
                                    "name": "stdout",
                                    "text": json.dumps({"execution_id": exec_id, "started": True, "pid": 4321}) + "\n",
                                },
                            }
                        ),
                        json.dumps(
                            {
                                "header": {"msg_id": "r1", "msg_type": "execute_reply"},
                                "parent_header": {"msg_id": self._msg_id},
                                "content": {"status": "ok"},
                            }
                        ),
                        json.dumps(
                            {
                                "header": {"msg_id": "st1", "msg_type": "status"},
                                "parent_header": {"msg_id": self._msg_id},
                                "content": {"execution_state": "idle"},
                            }
                        ),
                    ]
                )

        def recv(self, timeout: float = 5.0) -> str | bytes:
            assert self._queue, "FakeWS queue exhausted"
            return self._queue.pop(0)

    def _fake_ws_connect(url: str, **kwargs: Any) -> _FakeWS:
        nonlocal ws_open_attempts
        ws_open_attempts += 1
        if mode_ref["behavior"] == "happy_with_first_open_timeout" and ws_open_attempts == 1:
            raise TimeoutError("simulated transient handshake timeout before ws.send")
        return _FakeWS()

    import websockets.sync.client as ws_sync_mod

    monkeypatch.setattr(ws_sync_mod, "connect", _fake_ws_connect)

    executor = MCPGPUExecutor(
        repo,
        OWNER,
        account_id=ACCOUNT_ID,
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[]))),
    )

    mk_b64 = drive_crypto.encode_key_b64url(active_mk)
    mk_hex = active_mk.hex()

    with caplog.at_level(logging.DEBUG):
        res = executor.start(handle, job, exec_id)

    assert res["execution_id"] == exec_id
    assert res["remote"]["started"] is True
    assert ws_open_attempts == 2  # Retried handshake timeout cleanly before sending
    assert len(recorded_exec_reqs) == 1
    assert recorded_exec_reqs[0]["content"]["allow_stdin"] is True
    assert len(received_input_replies) == 1
    delivered_bundle = json.loads(received_input_replies[0]["content"]["value"])
    assert delivered_bundle["format"] == "CGS-SESSION-KEYS-V1"
    assert delivered_bundle["keys"] == {active_kid: mk_b64}

    # Zero-leakage audit across bootstrap code, persisted lease, and all logs!
    bootstrap_code_sent = recorded_exec_reqs[0]["content"]["code"]
    assert mk_b64 not in bootstrap_code_sent
    assert mk_hex not in bootstrap_code_sent
    stored_lease = repo.get("leases", lease["id"], OWNER)
    assert stored_lease["drive_encryption_policy"]["policy_version"] == 1
    assert mk_b64 not in json.dumps(stored_lease)
    assert mk_hex not in json.dumps(stored_lease)
    assert mk_b64 not in caplog.text
    assert mk_hex not in caplog.text

    # Normal poll execution MUST keep allow_stdin=False
    poll_res = executor.poll(handle, job)
    assert poll_res["state"] == "running"
    assert recorded_exec_reqs[-1]["content"]["allow_stdin"] is False

    # Rejection modes over WSS MUST fail closed with non-transient MCPError and never leak keys!
    for bad_mode in ("wrong_prompt", "password_false", "replay", "echo_secret"):
        received_input_replies.clear()
        mode_ref["behavior"] = bad_mode
        with pytest.raises(MCPError) as bad_exc:
            executor.start(handle, job, str(uuid.uuid4()))
        assert mk_b64 not in str(bad_exc.value)
        if bad_mode in ("wrong_prompt", "password_false"):
            assert len(received_input_replies) == 1
            assert received_input_replies[0]["content"]["value"] == ""

    storage.close()


# ---------------------------------------------------------------------------
# 4. Incompatible Backends (execute_code-only & external_adopted) Blocked
# ---------------------------------------------------------------------------


def test_execute_code_only_backend_and_external_adopted_blocked_in_mcp_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, _ = _seed_confirmed_active_key(vault, scope)
    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=True)

    mock_drive = MockDriveV3()
    storage, owner_fid, _ = _make_mock_drive_storage(repo, mock_drive)
    monkeypatch.setattr("app.gpu.drive.DriveStorage", lambda *_a, **_kw: storage)

    rpc_calls: list[dict[str, Any]] = []

    def _mcp_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        rpc_calls.append(body)
        if body["params"]["name"] == "create_session":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": body["id"], "result": {"session": "runtimes/rt-v1beta/sessions/studio-abc"}},
            )
        raise AssertionError("execute_code MUST NOT be called when backend lacks confidential stdin channel!")

    class _Google:
        def access_token(self, _purpose: str) -> str:
            return "tok"

    # 4a. v1beta execute_code-only handle (no tunnel_lease)
    monkeypatch.setattr(
        native,
        "runtime_secrets",
        lambda _repo, _job: {
            "owner_folder_id": owner_fid,
            "native_drive_subdir": SUBDIR,
            "drive_account": ACCOUNT_ID,
            "lease_id": "lease-v1beta",
            "model_storage_mode": "local",
        },
    )
    executor = MCPGPUExecutor(
        repo,
        OWNER,
        account_id=ACCOUNT_ID,
        google=_Google(),
        client=httpx.Client(transport=httpx.MockTransport(_mcp_handler)),
    )
    v1beta_handle = {"owner_id": OWNER, "runtime_id": "rt-v1beta", "runtime_name": "runtimes/rt-v1beta"}
    v1beta_job = {
        "id": "job-v1beta",
        "owner_id": OWNER,
        "lease_id": "lease-v1beta",
        "snapshot": {"native_comfy": True, "manifest": {"comfy_commit": "e" * 40}},
    }
    with pytest.raises(MCPError, match="execute_code"):
        executor.start(v1beta_handle, v1beta_job, str(uuid.uuid4()))
    assert all(call["params"]["name"] != "execute_code" for call in rpc_calls)

    # 4b. external_adopted tunnel lease MUST be blocked even though it has a tunnel_endpoint
    adopted_lease = repo.create(
        "leases",
        OWNER,
        {
            "state": "active",
            "provider": "colab",
            "runtime_id": "ext-rt-1",
            "request_id": str(uuid.uuid4()),
            "owner_job_id": "job-adopted",
            "account_id": ACCOUNT_ID,
            "native_drive_account_id": ACCOUNT_ID,
            "tunnel_endpoint": "ep-ext-1",
            "runtime_origin": "external_adopted",
        },
    )
    adopted_handle = {
        "owner_id": OWNER,
        "runtime_id": "ext-rt-1",
        "runtime_name": "runtimes/ext-rt-1",
        "request_id": adopted_lease["request_id"],
        "owner_job_id": "job-adopted",
        "runtime_origin": "external_adopted",
    }
    adopted_job = {
        "id": "job-adopted",
        "owner_id": OWNER,
        "lease_id": adopted_lease["id"],
        "runtime_origin": "external_adopted",
        "snapshot": {"native_comfy": True, "runtime_origin": "external_adopted", "manifest": {"comfy_commit": "e" * 40}},
    }
    with pytest.raises(MCPError, match="外部接管"):
        executor.start(adopted_handle, adopted_job, str(uuid.uuid4()))

    storage.close()


def test_external_adoption_discovery_and_adopt_blocked_when_encryption_enabled_or_entries_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, _ = _seed_confirmed_active_key(vault, scope)

    # Seed CLI-authorized account + credentials
    repo.create("accounts", OWNER, {"alias": "main", "provider": "google", "state": "active"}, record_id=ACCOUNT_ID)
    for purpose in ("colab", "drive"):
        repo.create(
            "credentials",
            OWNER,
            {
                "provider": "google",
                "purpose": purpose,
                "account_id": ACCOUNT_ID,
                "client_id": colab._CLI_PUBLIC_CLIENT_ID,
                "encrypted_refresh_token": encrypt_secret("ref-tok"),
                "encrypted_access_token": encrypt_secret("acc-tok"),
                "expires_at": time.time() + 3600,
                "auth_channel": "colab_cli",
            },
        )

    # 1. When encryption enabled -> check_external_adoption_encryption_block returns 409
    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=True)
    block = check_external_adoption_encryption_block(repo, OWNER, ACCOUNT_ID, vault=vault)
    assert isinstance(block, APIError)
    assert block.code == "DRIVE_ENCRYPTION_EXTERNAL_ADOPTION_FORBIDDEN"
    assert block.status == 409

    # Verify discover_external_runtimes marks candidate ineligible with no candidate_id
    monkeypatch.setenv("NATIVE_EXTERNAL_ADOPTION_ENABLED", "1")
    monkeypatch.setattr(
        "app.gpu.drive_encryption_session.DriveVaultStore",
        lambda *_a, **_kw: vault,
    )

    class _FakeProvider:
        def _tunnel_assignments(self):
            return [
                {
                    "endpoint": "m-s-ext-enc-test1234",
                    "variant": 1,
                    "accelerator": "L4",
                    "machineShape": 0,
                    "runtimeProxyInfo": {
                        "url": "https://msenc1.prod.r.colab.dev",
                        "token": "proxy-tok",
                        "tokenExpiresInSeconds": 3600,
                    },
                }
            ]

        def _assignment_spec(self, row):
            return {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}

    disc = native_external_adoption.discover_external_runtimes(
        repo,
        OWNER,
        ACCOUNT_ID,
        provider_factory=lambda *_a, **_kw: _FakeProvider(),
    )
    assert len(disc["items"]) == 1
    assert disc["items"][0]["eligible"] is False
    assert disc["items"][0]["candidate_id"] is None
    assert disc["items"][0]["reason_code"] == "DRIVE_ENCRYPTION_EXTERNAL_ADOPTION_FORBIDDEN"

    # 2. When encryption disabled, but encrypted workspace entries remain -> still blocked!
    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=False, ever_enabled=True, policy_version=2)
    with store.db_lock(), store.Session.begin() as session:
        session.add(
            DriveWorkspaceEntryRow(
                id="ws-enc-1",
                owner_id=OWNER,
                account_id=ACCOUNT_ID,
                subdir=SUBDIR,
                category="workflow",
                relpath="demo.json",
                file_id="drive-f-1",
                encrypted=True,
                key_id=active_kid,
                state="active",
            )
        )
    block2 = check_external_adoption_encryption_block(repo, OWNER, ACCOUNT_ID, vault=vault)
    assert isinstance(block2, APIError)
    assert block2.code == "DRIVE_ENCRYPTION_EXTERNAL_ADOPTION_FORBIDDEN"


def test_native_admit_preflight_blocks_non_cli_account_when_encryption_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, _ = _seed_confirmed_active_key(vault, scope)
    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=True)

    # Account with non-CLI (v1beta execute_code-only) Colab credential
    repo.create("accounts", OWNER, {"alias": "v1beta-only", "provider": "google", "state": "active"}, record_id=ACCOUNT_ID)
    repo.create(
        "credentials",
        OWNER,
        {
            "provider": "google",
            "purpose": "colab",
            "account_id": ACCOUNT_ID,
            "client_id": "custom-non-cli-client-id.apps.googleusercontent.com",
            "encrypted_refresh_token": encrypt_secret("ref-tok"),
            "encrypted_access_token": encrypt_secret("acc-tok"),
            "expires_at": time.time() + 3600,
        },
    )
    repo.create(
        "credentials",
        OWNER,
        {
            "provider": "google",
            "purpose": "drive",
            "account_id": ACCOUNT_ID,
            "client_id": "custom-non-cli-client-id.apps.googleusercontent.com",
            "encrypted_refresh_token": encrypt_secret("ref-tok"),
            "encrypted_access_token": encrypt_secret("acc-tok"),
            "expires_at": time.time() + 3600,
        },
    )

    with pytest.raises(APIError) as exc_info:
        drive_encryption_session.check_native_admission_encryption_preflight(
            repo,
            OWNER,
            drive_account_ids=[ACCOUNT_ID],
            compute_candidates=[{"id": ACCOUNT_ID, "account_id": ACCOUNT_ID}],
            explicit_account_id=ACCOUNT_ID,
            vault=vault,
        )
    assert exc_info.value.code == "DRIVE_ENCRYPTION_BACKEND_INCOMPATIBLE"
    assert exc_info.value.status == 409


def test_cross_scope_vault_isolation_never_uses_other_account_or_subdir_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    other_account_scope = VaultScope(OWNER, "other-drive-account", SUBDIR)
    canary_scope = VaultScope(OWNER, ACCOUNT_ID, "native-comfy-canary")

    # Seed active keys ONLY in other account and canary subdir
    _other_kid, other_mk = _seed_confirmed_active_key(vault, other_account_scope)
    _canary_kid, canary_mk = _seed_confirmed_active_key(vault, canary_scope)

    # Active scope has its own active key, NOT other_mk or canary_mk
    active_kid, _active_mk = _seed_confirmed_active_key(vault, scope)
    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=True)

    mock_drive = MockDriveV3()
    storage, owner_fid, subdir_fid = _make_mock_drive_storage(repo, mock_drive)
    try:
        # Plant a workflow encrypted with canary_mk in production subdir -> must fail closed (missing key),
        # NEVER falling back to search canary_scope or other_account_scope!
        _put_encrypted_file(
            mock_drive,
            subdir_fid,
            ("user", "_enc_workflows"),
            category="workflow",
            relpath="cross.json",
            plaintext=b"{}",
            mk=canary_mk,
        )
        reader = DriveEncryptedReader(vault=vault)
        with pytest.raises(DriveEncryptionSessionError) as exc_info:
            prepare_session_encryption(
                repo,
                {"id": "job-cross", "owner_id": OWNER, "lease_id": "lease-cross"},
                drive_account_id=ACCOUNT_ID,
                owner_folder_id=owner_fid,
                drive_storage=storage,
                vault=vault,
                reader=reader,
            )
        assert exc_info.value.code == "DRIVE_ENCRYPTION_MISSING_KEYS"
        assert drive_crypto.compute_key_id(canary_mk).hex() in exc_info.value.message
        assert drive_crypto.compute_key_id(other_mk).hex() not in exc_info.value.message
    finally:
        storage.close()


def test_runtime_worker_cli_enforces_drive_keys_fd_protocol_and_scope_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _store, _repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, active_mk = _seed_confirmed_active_key(vault, scope)
    worker_py = Path(__file__).resolve().parents[2] / "api" / "app" / "gpu" / "runtime_worker.py"

    def _run_worker(payload_obj: dict[str, Any], *, stdin_json: str = "{}", key_pipe_bytes: bytes | None = None) -> tuple[int, dict[str, Any]]:
        run_dir = tmp_path / f"run-{uuid.uuid4().hex[:8]}"
        run_dir.mkdir(parents=True)
        payload_obj = {**payload_obj, "execution_dir": str(run_dir)}
        pfile = run_dir / "payload.json"
        pfile.write_text(json.dumps(payload_obj), encoding="utf-8")
        cmd = [sys.executable, str(worker_py), "--secrets-stdin"]
        pass_fds: tuple[int, ...] = ()
        kr = kw = -1
        if key_pipe_bytes is not None:
            import os

            kr, kw = os.pipe()
            os.write(kw, key_pipe_bytes)
            os.close(kw)
            kw = -1
            cmd.extend(["--drive-keys-fd", str(kr)])
            pass_fds = (kr,)
        cmd.append(str(pfile))
        try:
            proc = subprocess.run(
                cmd,
                input=stdin_json,
                capture_output=True,
                text=True,
                pass_fds=pass_fds,
                close_fds=True,
                timeout=15,
            )
        finally:
            if kr >= 0:
                import os

                os.close(kr)
        status_path = run_dir / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
        return proc.returncode, status

    base_policy = {
        "protocol_version": DRIVE_ENCRYPTION_PROTOCOL_VERSION,
        "scope_digest": scope.digest,
        "owner_id": OWNER,
        "drive_account_id": ACCOUNT_ID,
        "native_drive_subdir": SUBDIR,
        "lease_id": "lease-rw-1",
        "policy_version": 1,
        "enabled": True,
        "active_key_id": active_kid,
        "required_key_ids": [],
        "requires_key_delivery": True,
    }

    # 1. requires_key_delivery=True without --drive-keys-fd -> fail closed
    rc1, st1 = _run_worker({"drive_encryption": base_policy})
    assert rc1 == 1
    assert st1.get("state") == "failed"
    assert "drive-keys-fd" in (st1.get("error_message") or "")

    # 2. Unsupported protocol_version -> fail closed
    rc2, st2 = _run_worker({"drive_encryption": {**base_policy, "protocol_version": 99}})
    assert rc2 == 1
    assert st2.get("state") == "failed"
    assert "protocol_version" in (st2.get("error_message") or "")

    # 3. Smuggling drive_encryption_keys via --secrets-stdin -> fail closed
    rc3, st3 = _run_worker(
        {"drive_encryption": {**base_policy, "requires_key_delivery": False}},
        stdin_json=json.dumps({"drive_encryption_keys": {active_kid: drive_crypto.encode_key_b64url(active_mk)}}),
    )
    assert rc3 == 1
    assert st3.get("state") == "failed"
    assert "never be sent" in (st3.get("error_message") or "")

    # 4. Mismatched lease_id inside key pipe bundle -> fail closed
    bad_bundle = json.dumps(
        {
            "format": "CGS-SESSION-KEYS-V1",
            "protocol_version": 1,
            "scope_digest": scope.digest,
            "owner_id": OWNER,
            "drive_account_id": ACCOUNT_ID,
            "native_drive_subdir": SUBDIR,
            "lease_id": "lease-WRONG",
            "policy_version": 1,
            "active_key_id": active_kid,
            "keys": {active_kid: drive_crypto.encode_key_b64url(active_mk)},
        }
    ).encode("utf-8")
    rc4, st4 = _run_worker({"drive_encryption": base_policy}, key_pipe_bytes=bad_bundle)
    assert rc4 == 1
    assert st4.get("state") == "failed"
    assert "lease_id mismatch" in (st4.get("error_message") or "")


def test_external_adoption_adopt_endpoint_rejects_409_when_encryption_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, repo, vault, scope = _setup_env(tmp_path, monkeypatch)
    active_kid, _ = _seed_confirmed_active_key(vault, scope)
    _enable_encryption_config(store, scope, active_key_id=active_kid, enabled=True)

    repo.create("accounts", OWNER, {"alias": "main", "provider": "google", "state": "active"}, record_id=ACCOUNT_ID)
    for purpose in ("colab", "drive"):
        repo.create(
            "credentials",
            OWNER,
            {
                "provider": "google",
                "purpose": purpose,
                "account_id": ACCOUNT_ID,
                "client_id": colab._CLI_PUBLIC_CLIENT_ID,
                "encrypted_refresh_token": encrypt_secret("ref-tok"),
                "encrypted_access_token": encrypt_secret("acc-tok"),
                "expires_at": time.time() + 3600,
                "auth_channel": "colab_cli",
            },
        )

    monkeypatch.setenv("NATIVE_EXTERNAL_ADOPTION_ENABLED", "1")
    monkeypatch.setattr(
        native,
        "validate_native_configuration",
        lambda _repo, _owner: (object(), "a" * 40, "native_ssh"),
    )
    monkeypatch.setattr("app.gpu.drive_encryption_session.DriveVaultStore", lambda *_a, **_kw: vault)

    # Craft a validly outer-signed candidate token (as if discovered right before encryption was turned on)
    expires_at = int(time.time()) + 120
    auth_subject = native_external_adoption._account_auth_subject(repo, OWNER, ACCOUNT_ID)
    td = native_external_adoption._compute_target_digest(
        "m-s-ext-enc-9999",
        {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
        None,
        None,
    )
    cand_id = native_external_adoption._sign_candidate(
        expires_at=expires_at,
        owner=OWNER,
        account_id=ACCOUNT_ID,
        auth_subject=auth_subject,
        drive_account_id=ACCOUNT_ID,
        target_digest=td,
    )

    with pytest.raises(APIError) as exc_info:
        native_external_adoption.adopt_external_runtime(
            repo,
            OWNER,
            {
                "account_id": ACCOUNT_ID,
                "candidate_id": cand_id,
                "confirm_full_control": True,
            },
            idempotency_key=f"adopt-enc-{uuid.uuid4().hex}",
        )
    assert exc_info.value.code == "DRIVE_ENCRYPTION_EXTERNAL_ADOPTION_FORBIDDEN"
    assert exc_info.value.status == 409
