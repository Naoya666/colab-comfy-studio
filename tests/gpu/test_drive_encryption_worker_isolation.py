"""Commit 3b tests: runtime_worker/sync/watchdog process hardening (PR_SET_DUMPABLE=0,
RLIMIT_CORE=0), dedicated anonymous pipe FD delivery & ComfyUI non-inheritance isolation,
lease-bounded watchdog key retention & restart, all-key-holders-lost rekey / fail-closed
quarantine, and ordered teardown / VM reuse purity verification.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.config import settings
from app.db import Store
from app.gpu import (
    drive_crypto,
    drive_encryption_config,
    mcp,
    native_drain,
    native_drive_client,
    native_drive_sync,
    native_runtime,
    runtime_worker,
)
from app.gpu.drive import DriveStorage
from app.gpu.drive_encryption_session import DRIVE_ENCRYPTION_PROTOCOL_VERSION
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.mcp import MCPError, MCPGPUExecutor, build_rekey_sync_code
from app.gpu.repository import Repository
from app.security import encrypt_secret
from cryptography.fernet import Fernet

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner-enc-3b"
ACCOUNT_ID = "acct-drive-3b"
SUBDIR = "native-comfy"


def _make_key_bundle_bytes(
    *,
    scope: VaultScope,
    lease_id: str,
    keys: dict[str, bytes],
    active_key_id: str | None = None,
    policy_version: int = 1,
) -> bytes:
    payload = {
        "format": "CGS-SESSION-KEYS-V1",
        "protocol_version": DRIVE_ENCRYPTION_PROTOCOL_VERSION,
        "scope_digest": scope.digest,
        "owner_id": scope.owner_id,
        "drive_account_id": scope.drive_account_id,
        "native_drive_subdir": scope.native_drive_subdir,
        "lease_id": lease_id,
        "policy_version": policy_version,
        "active_key_id": active_key_id,
        "keys": {kid: drive_crypto.encode_key_b64url(mk) for kid, mk in keys.items()},
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Process Hardening (PR_SET_DUMPABLE=0 + RLIMIT_CORE=0) Across All Holders
# ---------------------------------------------------------------------------


def test_key_holding_processes_enforce_prctl_dumpable_zero_and_rlimit_core_zero(tmp_path: Path):
    scope = VaultScope(OWNER, ACCOUNT_ID, SUBDIR)
    mk = drive_crypto.generate_master_key()
    kid = drive_crypto.compute_key_id(mk).hex()
    bundle_bytes = _make_key_bundle_bytes(scope=scope, lease_id="lease-harden-1", keys={kid: mk}, active_key_id=kid)
    api_dir = Path(__file__).resolve().parents[2] / "api"

    probe_code = f"""
import ctypes, errno, json, os, resource, sys
sys.path.insert(0, {str(api_dir)!r})
from app.gpu import native_drive_sync, native_runtime, runtime_worker

# 1. runtime_worker hardening
rw_info = runtime_worker.harden_key_holding_process()

# 2. native_drive_sync pipe load + immediate FD close + redacted repr
r1, w1 = os.pipe()
os.write(w1, {bundle_bytes!r})
os.close(w1)
sync_ks = native_drive_sync.load_sync_key_store_from_fd(r1)
try:
    os.fstat(r1)
    sync_fd_closed = False
except OSError as exc:
    sync_fd_closed = exc.errno == errno.EBADF
sync_repr = repr(sync_ks)
sync_kids = list(sync_ks.key_ids)
sync_ks.clear()

# 3. WATCHDOG pipe load + immediate FD close + redacted repr
wd_ns = {{}}
exec(compile(native_runtime.WATCHDOG, "watchdog.py", "exec"), wd_ns)
r2, w2 = os.pipe()
os.write(w2, {bundle_bytes!r})
os.close(w2)
wd_ks = wd_ns["load_watchdog_key_store_from_fd"](r2, lease_id="lease-harden-1", deadline_epoch=9999999999.0)
try:
    os.fstat(r2)
    wd_fd_closed = False
except OSError as exc:
    wd_fd_closed = exc.errno == errno.EBADF
wd_repr = repr(wd_ks)
wd_ks.clear()

libc = ctypes.CDLL("libc.so.6", use_errno=True) if sys.platform.startswith("linux") else None
dumpable_now = int(libc.prctl(3, 0, 0, 0, 0)) if libc is not None else 0
rlimit_now = list(resource.getrlimit(resource.RLIMIT_CORE))

print(json.dumps({{
    "rw_info": rw_info,
    "dumpable_now": dumpable_now,
    "rlimit_now": rlimit_now,
    "sync_fd_closed": sync_fd_closed,
    "sync_kids": sync_kids,
    "sync_repr": sync_repr,
    "wd_fd_closed": wd_fd_closed,
    "wd_repr": wd_repr,
}}))
"""
    proc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True, check=True, timeout=20)
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["dumpable_now"] == 0
    assert out["rlimit_now"] == [0, 0]
    assert out["sync_fd_closed"] is True
    assert out["sync_kids"] == [kid]
    assert "<redacted>" in out["sync_repr"]
    assert drive_crypto.encode_key_b64url(mk) not in out["sync_repr"]
    assert out["wd_fd_closed"] is True
    assert "<redacted>" in out["wd_repr"]
    assert drive_crypto.encode_key_b64url(mk) not in out["wd_repr"]


# ---------------------------------------------------------------------------
# 2. Dedicated Pipe FD Handoff & Strict Non-Inheritance by Untrusted Children
# ---------------------------------------------------------------------------


def test_worker_pipe_handoff_to_authorized_children_and_comfyui_ebadf_isolation(tmp_path: Path):
    scope = VaultScope(OWNER, ACCOUNT_ID, SUBDIR)
    mk1 = drive_crypto.generate_master_key()
    mk2 = drive_crypto.generate_master_key()
    kid1 = drive_crypto.compute_key_id(mk1).hex()
    kid2 = drive_crypto.compute_key_id(mk2).hex()
    mk1_b64 = drive_crypto.encode_key_b64url(mk1)
    mk2_b64 = drive_crypto.encode_key_b64url(mk2)

    holder = runtime_worker._DriveEncryptionKeyHolder(
        {
            "scope_digest": scope.digest,
            "owner_id": OWNER,
            "drive_account_id": ACCOUNT_ID,
            "native_drive_subdir": SUBDIR,
            "lease_id": "lease-pipe-1",
            "policy_version": 1,
            "active_key_id": kid1,
        },
        {kid1: mk1, kid2: mk2},
    )
    assert "<redacted>" in repr(holder)
    assert mk1_b64 not in repr(holder)
    assert mk2_b64 not in repr(holder)

    # 1. Authorized hydrate child via run_with_keys_pipe
    auth_child = """
import errno, json, os, sys
fd = int(sys.argv[1])
with os.fdopen(fd, "rb") as f:
    data = json.loads(f.read().decode("utf-8"))
try:
    os.fstat(fd)
    closed = False
except OSError as exc:
    closed = exc.errno == errno.EBADF
print(json.dumps({"kids": sorted(data["keys"].keys()), "closed": closed}))
"""
    res = holder.run_with_keys_pipe(
        lambda kr: [sys.executable, "-c", auth_child, str(kr)],
        timeout=15.0,
    )
    auth_out = json.loads(res.stdout.strip())
    assert auth_out["kids"] == sorted([kid1, kid2])
    assert auth_out["closed"] is True

    # 2. Untrusted child (ComfyUI / model prep / plugin installer) via runtime_worker._run
    #    spawned WHILE another sensitive pipe is STILL OPEN in the parent process!
    live_r, live_w = os.pipe()
    try:
        untrusted_child = """
import errno, json, os, sys
probed = [int(x) for x in sys.argv[1:]]
inherited = []
for fd in probed:
    try:
        os.fstat(fd)
        inherited.append(fd)
    except OSError as exc:
        if exc.errno != errno.EBADF:
            inherited.append(fd)
print(json.dumps({
    "inherited": inherited,
    "env_has_bundle": any("CGS-SESSION-KEYS-V1" in v for v in os.environ.values()),
}))
"""
        proc = runtime_worker._run(
            [sys.executable, "-c", untrusted_child, str(live_r), str(live_w)],
            timeout=15.0,
        )
        untrusted_out = json.loads(proc.stdout.strip())
        assert untrusted_out["inherited"] == []
        assert untrusted_out["env_has_bundle"] is False
    finally:
        os.close(live_r)
        os.close(live_w)

    # 3. After clear(), holder refuses further pipe serialization
    holder.clear()
    with pytest.raises(runtime_worker.WorkerError):
        holder.to_pipe_bytes()


# ---------------------------------------------------------------------------
# 3. native_drive_sync Fail-Closed Policy Gate & Clean Arg Stripping
# ---------------------------------------------------------------------------


def test_native_drive_sync_enforces_keys_fd_and_strips_fd_from_saved_args(tmp_path: Path):
    scope = VaultScope(OWNER, ACCOUNT_ID, SUBDIR)
    mk = drive_crypto.generate_master_key()
    kid = drive_crypto.compute_key_id(mk).hex()
    root = tmp_path / "native"
    root.mkdir(parents=True)
    policy = {
        "protocol_version": DRIVE_ENCRYPTION_PROTOCOL_VERSION,
        "scope_digest": scope.digest,
        "owner_id": OWNER,
        "drive_account_id": ACCOUNT_ID,
        "native_drive_subdir": SUBDIR,
        "lease_id": "lease-sync-1",
        "enabled": True,
        "policy_version": 2,
        "active_key_id": kid,
        "required_key_ids": [],
        "requires_key_delivery": True,
    }
    native_runtime._write_drive_encryption_policy(root, policy, lease_deadline_epoch=9999999999.0)
    assert (root / "drive-encryption-policy.json").is_file()
    assert drive_crypto.encode_key_b64url(mk) not in (root / "drive-encryption-policy.json").read_text()

    # Invoking hydrate WITHOUT --drive-keys-fd when policy requires keys -> fail closed!
    with pytest.raises(native_drive_client.DriveSecurityError, match="drive-keys-fd"):
        native_drive_sync.main(["hydrate", "--root", str(root)])

    # Mismatched scope_digest in pipe bundle -> fail closed!
    bad_scope = VaultScope(OWNER, "other-account", SUBDIR)
    bad_bytes = _make_key_bundle_bytes(scope=bad_scope, lease_id="lease-sync-1", keys={kid: mk}, active_key_id=kid, policy_version=2)
    kr, kw = os.pipe()
    os.write(kw, bad_bytes)
    os.close(kw)
    with pytest.raises(native_drive_client.DriveSecurityError, match="scope_digest mismatch"):
        native_drive_sync.load_sync_key_store_from_fd(kr, policy=policy)

    # _strip_drive_keys_fd_arg ensures transient FD numbers are never saved to sync-state.json
    cleaned = native_drive_sync._strip_drive_keys_fd_arg(
        ["python3", "/x/native_drive_sync.py", "serve", "--root", "/x", "--drive-keys-fd", "9", "--port", "5573"]
    )
    assert cleaned == ["python3", "/x/native_drive_sync.py", "serve", "--root", "/x", "--port", "5573"]
    cleaned_eq = native_drive_sync._strip_drive_keys_fd_arg(
        ["python3", "native_drive_sync.py", "serve", "--drive-keys-fd=11"]
    )
    assert cleaned_eq == ["python3", "native_drive_sync.py", "serve"]


# ---------------------------------------------------------------------------
# 4. Watchdog Lease-Bounded Key Retention, Restart Delivery & Key-Loss Guard
# ---------------------------------------------------------------------------


def test_watchdog_restarts_crashed_sync_over_pipe_clears_on_expiry_and_blocks_plaintext(tmp_path: Path):
    wd: dict[str, Any] = {}
    exec(compile(native_runtime.WATCHDOG, "watchdog.py", "exec"), wd)

    scope = VaultScope(OWNER, ACCOUNT_ID, SUBDIR)
    mk = drive_crypto.generate_master_key()
    kid = drive_crypto.compute_key_id(mk).hex()
    lease_id = "lease-wd-1"
    deadline_epoch = 2000.0
    bundle_bytes = _make_key_bundle_bytes(scope=scope, lease_id=lease_id, keys={kid: mk}, active_key_id=kid)

    root = tmp_path / "native"
    root.mkdir(parents=True)
    (root / "sync-token").write_text("tok-wd-123\n")
    (root / "restart-lease").write_text(lease_id)
    (root / "heartbeat").write_text("100.0")
    native_runtime._write_drive_encryption_policy(
        root,
        {
            "protocol_version": 1,
            "scope_digest": scope.digest,
            "owner_id": OWNER,
            "drive_account_id": ACCOUNT_ID,
            "native_drive_subdir": SUBDIR,
            "lease_id": lease_id,
            "enabled": True,
            "policy_version": 1,
            "active_key_id": kid,
            "requires_key_delivery": True,
        },
        lease_deadline_epoch=deadline_epoch,
    )

    # Real helper script acting as the restarted sync daemon to prove real anonymous pipe delivery!
    received_file = tmp_path / "sync_received_keys.json"
    fake_sync_py = root / "native_drive_sync.py"
    fake_sync_py.write_text(
        f"""
import errno, json, os, sys, time
fd = int(sys.argv[sys.argv.index("--drive-keys-fd") + 1])
with os.fdopen(fd, "rb") as f:
    bundle = json.loads(f.read().decode("utf-8"))
try:
    os.fstat(fd)
    closed = False
except OSError as exc:
    closed = exc.errno == errno.EBADF
with open({str(received_file)!r}, "w") as out:
    json.dump({{"kids": sorted(bundle["keys"].keys()), "closed": closed, "lease_id": bundle["lease_id"]}}, out)
time.sleep(0.5)
""",
        encoding="utf-8",
    )

    state = {
        "connection_mode": "native_ssh",
        "pid": 1111,
        "comfy_start_id": "100",
        "comfy_args": [sys.executable, "-c", "pass"],
        "comfy_cwd": str(root),
        "sync_pid": 2222,
        "sync_start_id": "200",
        "sync_args": [sys.executable, str(fake_sync_py), "serve", "--root", str(root)],
        "sync_addr": "127.0.0.1:5573",
        "self_heal_enabled": True,
    }
    (root / "state.json").write_text(json.dumps(state))

    # Load key_store into watchdog from real pipe FD
    kr, kw = os.pipe()
    os.write(kw, bundle_bytes)
    os.close(kw)
    key_store = wd["load_watchdog_key_store_from_fd"](kr, lease_id=lease_id, deadline_epoch=deadline_epoch)

    # Case A: Sync dead while lease valid -> watchdog restarts sync via fresh anonymous pipe!
    alive_set = {(1111, "100")}
    wd["proc_alive"] = lambda pid, sid=None, **kw: (pid, sid) in alive_set
    wd["proc_start_id"] = lambda pid, **kw: "999"

    def _http_ok(url, **kw):
        if "5573" in url:
            return received_file.is_file()
        return True

    status = wd["heal_cycle"](
        root,
        clock=lambda: 1500.0,
        sleep_fn=lambda _s: time.sleep(0.05),
        http_ok_fn=_http_ok,
        key_store=key_store,
    )
    assert status["sync_restarts"] == 1
    assert status["key_loss_blocked"] is False
    assert received_file.is_file()
    rec = json.loads(received_file.read_text())
    assert rec == {"kids": [kid], "closed": True, "lease_id": lease_id}
    assert not (root / "sync-keys-lost.json").exists()

    # Case B: Lease expires (now >= deadline_epoch) -> watchdog clears keys & blocks plaintext restart!
    launches_after_expiry: list[list[str]] = []

    def _forbid_popen(args, **kw):
        launches_after_expiry.append(list(args))
        raise AssertionError("sync MUST NOT be restarted in plaintext after lease expiry / key loss!")

    # Mark sync dead again
    cur_state = json.loads((root / "state.json").read_text())
    alive_set.discard((cur_state["sync_pid"], cur_state["sync_start_id"]))
    status_exp = wd["heal_cycle"](
        root,
        clock=lambda: 2050.0,
        sleep_fn=lambda _s: None,
        popen_fn=_forbid_popen,
        http_ok_fn=lambda url, **kw: "8188" in url,
        key_store=key_store,
    )
    assert launches_after_expiry == []
    assert key_store._cleared is True
    assert status_exp["keys_cleared_reason"] == "lease_expired"
    assert status_exp["key_loss_blocked"] is True
    assert status_exp["unrecoverable"] is True
    assert status_exp["last_component"] == "drive_sync_keys_lost"
    assert (root / "sync-keys-lost.json").is_file()

    # Idle unassign MUST refuse to destroy VM while keys are lost!
    assert (
        wd["check_idle_unassign"](
            root,
            {"probe": lambda: {"busy": False}},
            clock=lambda: 9999.0,
            sleep_fn=lambda _s: None,
            unassign_fn=lambda: (_ for _ in ()).throw(AssertionError("must not unassign!")),
        )
        is False
    )

    # Case C: Lease ID changed -> fresh key_store clears immediately with lease_changed
    kr2, kw2 = os.pipe()
    os.write(kw2, bundle_bytes)
    os.close(kw2)
    key_store2 = wd["load_watchdog_key_store_from_fd"](kr2, lease_id=lease_id, deadline_epoch=9999.0)
    (root / "restart-lease").write_text("lease-DIFFERENT")
    valid, reason = key_store2.is_valid_for_lease(root, 1500.0)
    assert valid is False
    assert reason == "lease_changed"
    key_store2.clear()


# ---------------------------------------------------------------------------
# 5. Control-Plane Lost-Key Re-Authentication & Fail-Closed Quarantine
# ---------------------------------------------------------------------------


def test_control_plane_rekey_success_and_fail_closed_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode("ascii"))
    monkeypatch.delenv("NATIVE_DRIVE_SUBDIR", raising=False)
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    vault = DriveVaultStore()
    scope = VaultScope(OWNER, ACCOUNT_ID, SUBDIR)
    gen = vault.generate_key(scope)
    active_kid = gen.key_info.key_id
    vault.confirm_backup(scope, active_kid, gen.backup_json)
    vault.activate_key(scope, active_kid)
    active_mk = vault.get_key_by_id(scope, active_kid)
    mk_b64 = drive_crypto.encode_key_b64url(active_mk)

    drive_encryption_config._save_encryption_config(
        store,
        scope,
        {
            "enabled": True,
            "input_sync_policy": "encrypted",
            "policy_version": 1,
            "active_key_id": active_kid,
            "vault_initialized": True,
            "ever_enabled": True,
        },
    )

    mock_drive = MockDriveV3()
    ai_root = mock_drive.mkdir("AI-Studio", "root")
    owner_fid = mock_drive.mkdir(OWNER, ai_root)
    mock_drive.mkdir(SUBDIR, owner_fid)

    class _FakeGoogle:
        account_id = ACCOUNT_ID

        def access_token(self, purpose: str = "drive", **_kw: Any) -> str:
            return "mock-access-token-1"

    storage = DriveStorage(
        {"owner_id": OWNER, "drive_account_id": ACCOUNT_ID},
        repo,
        google=_FakeGoogle(),
        client=mock_drive.httpx_client(),
    )
    storage._owner_folder_id = owner_fid
    monkeypatch.setattr("app.gpu.drive.DriveStorage", lambda *_a, **_kw: storage)
    monkeypatch.setattr(mcp, "_connect_ipv4_socket", lambda *_a, **_kw: None)

    inst = repo.create(
        "instances",
        OWNER,
        {"state": "ready", "provider": "colab", "instance_pool": "native", "account_id": ACCOUNT_ID},
    )
    req_id = str(uuid.uuid4())
    lease = repo.create(
        "leases",
        OWNER,
        {
            "state": "idle",
            "provider": "colab",
            "native_comfy": True,
            "instance_id": inst["id"],
            "runtime_id": "rt-rk-1",
            "request_id": req_id,
            "account_id": ACCOUNT_ID,
            "native_drive_account_id": ACCOUNT_ID,
            "tunnel_endpoint": "ep-rk-1",
            "proxy_url": "https://eprk1.prod.r.colab.dev",
            "encrypted_proxy_token": encrypt_secret("tok-rk-1"),
            "proxy_token_expires_at": time.time() + 3600,
            "kernel_id": "kern-rk-1",
            "deadline_epoch": time.time() + 3600,
            "handle": {
                "owner_id": OWNER,
                "runtime_id": "rt-rk-1",
                "runtime_name": "runtimes/rt-rk-1",
                "request_id": req_id,
            },
            "drive_encryption_policy": {
                "protocol_version": 1,
                "scope_digest": scope.digest,
                "owner_id": OWNER,
                "drive_account_id": ACCOUNT_ID,
                "native_drive_subdir": SUBDIR,
                "owner_folder_id": owner_fid,
                "policy_version": 1,
                "requires_key_delivery": True,
            },
        },
    )
    job = repo.create(
        "jobs",
        OWNER,
        {
            "state": "completed",
            "provider": "colab",
            "lease_id": lease["id"],
            "instance_id": inst["id"],
            "account_id": ACCOUNT_ID,
            "native_drive_account_id": ACCOUNT_ID,
            "snapshot": {"native_comfy": True},
        },
    )
    lease = repo.update(
        "leases",
        lease["id"],
        {"owner_job_id": job["id"], "native_bootstrap_job_id": job["id"]},
        OWNER,
    )

    rekey_mode = {"fail": False}
    seen_replies: list[dict[str, Any]] = []
    seen_codes: list[str] = []

    class _FakeWS:
        def __init__(self) -> None:
            self._q: list[str] = []
            self._msg_id = ""
            self._exec_id = ""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def send(self, raw: bytes) -> None:
            msg = MCPGPUExecutor._ws_unpack_default(raw)
            mtype = msg["header"]["msg_type"]
            if mtype == "execute_request":
                self._msg_id = msg["header"]["msg_id"]
                code = msg["content"]["code"]
                seen_codes.append(code)
                assert msg["content"]["allow_stdin"] is True
                m_exec = re.search(r"_exec_id = '([^']+)'", code)
                m_prompt = re.search(r"'(CGS-DRIVE-KEY-V1:[^']+)'", code)
                assert m_exec and m_prompt
                self._exec_id = m_exec.group(1)
                prompt = "CGS-WRONG" if rekey_mode["fail"] else m_prompt.group(1)
                self._q.append(
                    json.dumps(
                        {
                            "header": {"msg_id": "ir-1", "msg_type": "input_request"},
                            "parent_header": {"msg_id": self._msg_id},
                            "channel": "stdin",
                            "content": {"prompt": prompt, "password": True},
                        }
                    )
                )
            elif mtype == "input_reply":
                seen_replies.append(msg)
                self._q.extend(
                    [
                        json.dumps(
                            {
                                "header": {"msg_id": "s1", "msg_type": "stream"},
                                "parent_header": {"msg_id": self._msg_id},
                                "content": {
                                    "name": "stdout",
                                    "text": json.dumps(
                                        {"execution_id": self._exec_id, "rekeyed": True, "sync_pid": 555, "watchdog_pid": 666}
                                    )
                                    + "\n",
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

        def recv(self, timeout: float = 5.0) -> str:
            return self._q.pop(0)

    import websockets.sync.client as ws_sync_mod

    monkeypatch.setattr(ws_sync_mod, "connect", lambda *_a, **_kw: _FakeWS())

    executor = MCPGPUExecutor(
        repo,
        OWNER,
        account_id=ACCOUNT_ID,
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[]))),
    )

    # 1. Happy path: control plane re-authenticates & re-delivers keys via stdin (zero key in code/logs)
    with caplog.at_level(logging.DEBUG):
        outcome = native_drain.recover_or_quarantine_lost_keys(repo, lease, executor_factory=lambda _j: executor)
    assert outcome == "recovered"
    assert len(seen_replies) == 1
    assert json.loads(seen_replies[0]["content"]["value"])["keys"] == {active_kid: mk_b64}
    assert mk_b64 not in seen_codes[-1]
    assert mk_b64 not in caplog.text
    assert repo.get("leases", lease["id"], OWNER)["state"] == "idle"

    # 2. Failure path (stdin rejected): MUST preserve pending data & quarantine lease + instance!
    rekey_mode["fail"] = True
    outcome_fail = native_drain.recover_or_quarantine_lost_keys(repo, lease, executor_factory=lambda _j: executor)
    assert outcome_fail == "quarantined"
    q_lease = repo.get("leases", lease["id"], OWNER)
    q_inst = repo.get("instances", inst["id"], OWNER)
    assert q_lease["state"] == "quarantined"
    assert str(q_lease["quarantine_reason"]).startswith("drive_encryption_keys_lost:")
    assert q_inst["state"] == "quarantined"
    storage.close()


def test_build_rekey_sync_code_rejects_mismatched_lease_in_sandbox(tmp_path: Path):
    scope = VaultScope(OWNER, ACCOUNT_ID, SUBDIR)
    native_dir = tmp_path / "native"
    native_dir.mkdir(parents=True)
    (native_dir / "restart-lease").write_text("lease-ACTUAL")
    native_runtime._write_drive_encryption_policy(
        native_dir,
        {"protocol_version": 1, "scope_digest": scope.digest, "policy_version": 1, "requires_key_delivery": True},
    )
    exec_id = str(uuid.uuid4())
    code = build_rekey_sync_code(
        exec_id,
        lease_id="lease-EXPECTED",
        policy_dict={"protocol_version": 1, "scope_digest": scope.digest, "policy_version": 1},
        key_delivery_prompt=f"CGS-DRIVE-KEY-V1:lease-EXPECTED:{exec_id}:deadbeef",
    ).replace('"/content/ai-studio/native"', repr(str(native_dir)))

    harness = f"""
import getpass
getpass.getpass = lambda _p="": (_ for _ in ()).throw(AssertionError("getpass must not run on lease mismatch!"))
{code}
"""
    proc = subprocess.run([sys.executable, "-"], input=harness, capture_output=True, text=True, check=True, timeout=15)
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["rekeyed"] is False
    assert res["error_code"] == "rekey_lease_mismatch"
    assert isinstance(MCPError("x"), Exception)


# ---------------------------------------------------------------------------
# 6. Ordered Teardown, Key-Loss Unsynced Protection & VM Reuse Purity Gate
# ---------------------------------------------------------------------------


def test_teardown_protects_lost_keys_cleans_staging_and_blocks_vm_reuse_when_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    studio_root = tmp_path / "ai-studio"
    native_root = studio_root / "native"
    native_root.mkdir(parents=True)
    exec_dir = studio_root / "exec-td-1"
    exec_dir.mkdir(parents=True)

    # Case A: sync-keys-lost.json present while sync daemon is down -> MUST abort teardown & keep workspace!
    (native_root / "sync-keys-lost.json").write_text(json.dumps({"reason": "all_key_holders_lost"}))
    (native_root / "workspace" / SUBDIR / "output").mkdir(parents=True)
    (native_root / "workspace" / SUBDIR / "output" / "unsynced.png").write_bytes(b"precious")

    monkeypatch.setattr(runtime_worker, "_check_port_free", lambda port, host="127.0.0.1": True)
    monkeypatch.setattr(runtime_worker, "_native_open_writes", lambda _w: False)
    monkeypatch.setattr(runtime_worker, "_scan_matching_pids", lambda _pred: [])

    res_lost = runtime_worker.run_teardown(
        {"from_pool": "native", "allow_mock_gpu": True},
        exec_dir,
        home_dir=tmp_path / "home",
        mountinfo_path=tmp_path / "no-mountinfo",
    )
    assert res_lost["cleaned"] is False
    assert res_lost["state"] == "aborted_unsynced"
    assert "drive_encryption_keys_lost" in res_lost["teardown_report"]["reason"]
    assert (native_root / "workspace" / SUBDIR / "output" / "unsynced.png").is_file()

    # Case B: verify_vm_purity blocks VM reuse if workspace / enc-staging / drive-encryption-policy.json remains!
    digest_now, _ = runtime_worker.global_site_digest()
    (studio_root / "enc-staging").mkdir(parents=True, exist_ok=True)
    (native_root / "drive-encryption-policy.json").write_text("{}")
    purity_dirty = runtime_worker.verify_vm_purity(
        digest_now,
        studio_root=studio_root,
        check_ports=True,
        check_gpu=False,
        check_mounts=False,
        allow_mock_gpu=True,
        home_dir=tmp_path / "empty-home",
    )
    assert purity_dirty["ok"] is False
    assert purity_dirty["workspace_clean_ok"] is False
    assert "native/workspace" in purity_dirty["leftover_sensitive_paths"]
    assert "enc-staging" in purity_dirty["leftover_sensitive_paths"]
    assert "native/drive-encryption-policy.json" in purity_dirty["leftover_sensitive_paths"]

    # Case C: verify_vm_purity blocks VM reuse if a lingering key-holder process is still alive!
    monkeypatch.setattr(
        runtime_worker,
        "_scan_matching_pids",
        lambda _pred: [(4242, "100")],
    )
    purity_alive = runtime_worker.verify_vm_purity(
        digest_now,
        studio_root=studio_root,
        check_ports=True,
        check_gpu=False,
        check_mounts=False,
        allow_mock_gpu=True,
        home_dir=tmp_path / "empty-home",
    )
    assert purity_alive["ok"] is False
    assert purity_alive["key_holders_stopped_ok"] is False
    assert purity_alive["lingering_key_holder_pids"] == [4242]

    # Case D: native_bootstrap_failed=True teardown aborts if pending DB jobs exist, otherwise cleans native/ & enc-staging/
    monkeypatch.setattr(runtime_worker, "_scan_matching_pids", lambda _pred: [])
    db_path = native_root / "sync-queue.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE upload_jobs (job_id TEXT PRIMARY KEY, state TEXT NOT NULL)")
    conn.execute("INSERT INTO upload_jobs VALUES ('j-enc', 'pending')")
    conn.commit()
    conn.close()

    res_fail_pending = runtime_worker.run_teardown(
        {"from_pool": "native", "native_bootstrap_failed": True, "allow_mock_gpu": True},
        exec_dir,
        home_dir=tmp_path / "empty-home",
        mountinfo_path=tmp_path / "no-mountinfo",
    )
    assert res_fail_pending["cleaned"] is False
    assert res_fail_pending["state"] == "aborted_unsynced"

    # Mark job done -> teardown succeeds, removes workspace + enc-staging, and passes full purity verification!
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE upload_jobs SET state = 'done'")
    conn.commit()
    conn.close()

    res_clean = runtime_worker.run_teardown(
        {
            "from_pool": "native",
            "native_bootstrap_failed": True,
            "expected_baseline_digest": digest_now,
            "allow_mock_gpu": True,
        },
        exec_dir,
        home_dir=tmp_path / "empty-home",
        mountinfo_path=tmp_path / "no-mountinfo",
    )
    assert res_clean["cleaned"] is True
    assert not native_root.exists()
    assert not (studio_root / "enc-staging").exists()
    assert res_clean["teardown_report"]["workspace_clean_ok"] is True
    assert res_clean["teardown_report"]["key_holders_stopped_ok"] is True
