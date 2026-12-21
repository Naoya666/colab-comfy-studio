"""Phase 3 tests for Google Drive cross-account migration (Optional Colab CPU Relay, Confidential
Channel, Channel Switching, Preemption & Resumable Upload Recovery; T05, T10, T11).

Covers:
- Default stage ``phase3`` (``colab_cpu_enabled=True``, ``source_trash_enabled=False``,
  ``permanent_delete_enabled=False``) and independent toggle ``DRIVE_MIGRATION_COLAB_CPU_ENABLED=0``
  keeping local path unaffected (§3.3, §8).
- Eligibility & CPU account selection (§2.3, §3.3, §6.1):
  - Runtime condition gate (``COLAB_RUNTIME_UNAVAILABLE`` when real Colab disabled).
  - Auto-selection prefers qualified Target B, strictly excludes Source A, never rotates across accounts.
  - Blocks accounts missing Colab CLI confidential channel (``CONFIDENTIAL_CHANNEL_UNAVAILABLE``),
    CPU spec permission (``CPU_SPEC_DISABLED``), Colab auth (``COLAB_AUTH_REQUIRED``), or CuGuard (``CU_GUARD_BLOCKED``).
- T10 Confidential Channel & Secret Delivery Boundaries (§3.3):
  - Real subprocess execution of ``build_account_migration_relay_bootstrap_code`` + ``drive_account_migration_worker.py``
    and mock Jupyter WSS ``stdin`` (``allow_stdin=True``, ``password=True``, single-use ``CGS-DRIVE-KEY-V1`` challenge,
    WSS echo abort, ``external_adopted`` & ``execute_code``-only rejection).
  - Zero Refresh Tokens and zero Target B Access Tokens ever delivered.
  - Per-file minimal master key boundaries: ``preserve`` / ``cipher_passthrough`` / plain models/plugins/datasets
    deliver ZERO keys; ``encrypt_plaintext_only`` delivers ONLY B active key when sealing plaintext;
    ``reencrypt_all`` delivers ONLY that single file's A read key + B active key.
  - Exclusive CPU instance isolation: never reuses idle ``model_transfer`` instances, actively destroys
    migration relay CPU instance upon pause/completion/cancel, and stops secret delivery immediately on
    lease loss or OAuth credential revocation.
  - Mid-download 401 Source A token refresh over confidential FIFO only while leases remain valid.
  - Preemption recovery, 3 consecutive allocation failures -> ``paused`` (``COLAB_ALLOCATION_FAILED``),
    and unconfirmed instance destruction -> ``COLAB_INSTANCE_DESTROY_UNCONFIRMED`` / ``RECONCILE_REQUIRED``
    blocking concurrent workers & cutover until Watchdog confirms deletion.
- T05 Resumable Upload Reconciliation & Anti-Splice (§6.2, §6.3):
  - 308 chunked resume, 409 session init reconciliation, lost final 200 response recovery by pre-generated ID,
    410 expired session recreation, anti-splice freeze when preempted VM loses random re-encrypted bytes,
    and VPS zero-disk streaming verification catching tampered worker ciphertexts.
- T10 + T11 Bidirectional Channel Switching & Bounded VPS Resources:
  - ``small_file_local_threshold_mb`` per-item routing (small files local, large files ``colab_cpu``, reused ``none``).
  - Tight VPS disk (blocks ``local`` with ``INSUFFICIENT_STAGING_DISK``, allows ``colab_cpu``, blocks downgrade
    until space is available), reauth + explicit trust-boundary consent on ``local -> colab_cpu`` upgrade,
    skipping already-``verified`` items, and full end-to-end HTTP cutover + validation + acceptance.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import sysconfig
import time
import uuid
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest
from app.config import settings as app_settings
from app.db import (
    DriveAccountMigrationAttemptRow,
    DriveAccountMigrationItemRow,
    Store,
)
from app.errors import APIError
from app.gpu import (
    colab,
    drive_crypto,
    drive_encryption_config,
    drive_usage,
    mcp,
    model_transfer_colab,
    native_outputs,
    native_workspace_cache,
)
from app.gpu import (
    drive_account_migration as dam,
)
from app.gpu import (
    drive_account_migration_colab as dam_colab,
)
from app.gpu import (
    drive_account_migration_worker as dam_worker,
)
from app.gpu.colab import ColabError, StdinSecretDeliveryError
from app.gpu.compute import GpuConfig
from app.gpu.drive import DriveStorage
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.google import GoogleService
from app.gpu.instances import POOL_CPU_TRANSFER
from app.gpu.mcp import MCPError, MCPGPUExecutor
from app.gpu.repository import Repository
from app.gpu.scheduler_watchdog import WatchdogScheduler
from app.gpu.specs import CPU_TRANSFER_SPEC_KEY as PREP_SPEC_KEY
from app.main import app as fastapi_app
from app.security import encrypt_secret
from app.studio_sessions import issue_studio_session
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner-p3"
SUBDIR = "native-comfy"
CLI_CLIENT_ID = colab._CLI_PUBLIC_CLIENT_ID
DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])


def _make_png_bytes(color: tuple[int, int, int] = (30, 140, 210), size: tuple[int, int] = (48, 48)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _setup_env(
    tmp_path: Path, monkeypatch, *, real_colab: bool = True, set_stage_env: bool = False
) -> tuple[Store, Repository, DriveVaultStore]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(app_settings, "data_dir", data_dir)
    monkeypatch.setattr(app_settings, "drive_vault_dir", None)
    if set_stage_env:
        monkeypatch.setenv("DRIVE_ACCOUNT_MIGRATION_STAGE", "phase3")
    else:
        monkeypatch.delenv("DRIVE_ACCOUNT_MIGRATION_STAGE", raising=False)
    monkeypatch.delenv("DRIVE_MIGRATION_COLAB_CPU_ENABLED", raising=False)
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)
    monkeypatch.setenv("CCU_SAMPLING_ENABLED", "0")
    monkeypatch.setenv("GPU_REAL_ENABLED", "1" if real_colab else "0")
    monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", SUBDIR)
    drive_usage.invalidate_drive_usage_cache()
    native_outputs.invalidate_native_outputs_cache()
    native_workspace_cache.invalidate_workspace_cache()

    store = Store(f"sqlite:///{tmp_path / 'mig_phase3.db'}")
    repo = Repository(store)
    vault = DriveVaultStore(data_dir=data_dir)
    return store, repo, vault


def _create_account(
    repo: Repository,
    account_id: str,
    alias: str,
    *,
    owner_id: str = OWNER,
    drive_connected: bool = True,
    colab_connected: bool = True,
    cli_tunnel: bool = True,
    allow_cpu: bool = True,
    allow_allocation: bool = True,
    drive_account_id: str | None = None,
    cu_balance: float = 50.0,
) -> None:
    disallowed = [] if allow_cpu else ["CPU"]
    repo.create(
        "accounts",
        owner_id,
        {
            "account_id": account_id,
            "alias": alias,
            "enabled": True,
            "archived": False,
            "allow_allocation": allow_allocation,
            "disallowed_allocations": disallowed,
            "drive_account_id": drive_account_id,
            "drive_auth_state": "healthy" if drive_connected else "missing",
            "drive_connected": drive_connected,
            "colab_auth_state": "healthy" if colab_connected else "missing",
            "colab_connected": colab_connected,
        },
        record_id=account_id,
    )
    if drive_connected:
        repo.create(
            "credentials",
            owner_id,
            {
                "provider": "google",
                "purpose": "drive",
                "account_id": account_id,
                "client_id": f"drive-cid-{account_id}",
                "encrypted_client_secret": encrypt_secret("drive-sec"),
                "encrypted_refresh_token": encrypt_secret(f"drive-rt-{account_id}"),
                "encrypted_access_token": encrypt_secret(f"tok-{account_id}"),
                "expires_at": int(time.time()) + 2400,
                "scope": "https://www.googleapis.com/auth/drive.file",
                "auth_state": "healthy",
                "revoked": False,
            },
            record_id=f"cred-drive-{account_id}",
        )
    if colab_connected:
        repo.create(
            "credentials",
            owner_id,
            {
                "provider": "google",
                "purpose": "colab",
                "account_id": account_id,
                "client_id": CLI_CLIENT_ID if cli_tunnel else "non-cli-web-client.apps.googleusercontent.com",
                "encrypted_client_secret": encrypt_secret("colab-sec"),
                "encrypted_refresh_token": encrypt_secret(f"colab-rt-{account_id}"),
                "encrypted_access_token": encrypt_secret(f"colab-at-{account_id}"),
                "expires_at": int(time.time()) + 3600,
                "scope": "https://www.googleapis.com/auth/colaboratory",
                "auth_state": "healthy",
                "revoked": False,
            },
            record_id=f"cred-colab-{account_id}",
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
        if not mdrv.valid_access_tokens:
            mdrv.valid_access_tokens.add(f"tok-{acct_id}")

    def _mock_for_physical(cls, r, oid, acct_id, **kwargs):
        mock_drv = mapping.get(acct_id)
        if mock_drv is None:
            raise AssertionError(f"unexpected physical account {acct_id}")
        cli = mock_drv.httpx_client()

        class _MockPhysGoogle(GoogleService):
            def access_token(self, purpose: str = "drive", **kw: Any) -> str:
                if kw.get("failed_token"):
                    new_tok = f"tok-{acct_id}-refreshed-{uuid.uuid4().hex[:8]}"
                    mock_drv.valid_access_tokens.add(new_tok)
                    return new_tok
                # Return currently active token from mock_drv if any, else default
                if mock_drv.valid_access_tokens:
                    return sorted(mock_drv.valid_access_tokens)[0]
                return f"tok-{acct_id}-expired"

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
            acct_id = self.account_id

            class _MockDelegGoogle(GoogleService):
                def access_token(self, purpose: str = "drive", **kw: Any) -> str:
                    if mock_drv.valid_access_tokens:
                        return sorted(mock_drv.valid_access_tokens)[0]
                    return f"tok-{acct_id}"

            self.google = _MockDelegGoogle(store, self.owner_id, account_id=acct_id, client=self.client)

    monkeypatch.setattr(DriveStorage, "for_physical_account", classmethod(_mock_for_physical))
    monkeypatch.setattr(DriveStorage, "__init__", _patched_init)


def _route_multi_drive_urllib(monkeypatch, drives_by_token: dict[str, MockDriveV3], target_drive: MockDriveV3) -> None:
    """Route stdlib ``urllib.request.urlopen`` calls from ``drive_account_migration_worker`` to the
    corresponding ``MockDriveV3`` (upload session URIs go to ``target_drive``; Bearer downloads go
    to the source ``MockDriveV3`` matching the token or first registered source drive).
    """
    import urllib.request

    default_source = next(iter(drives_by_token.values()))

    def _dispatch(req, timeout=None, *args, **kwargs):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "/upload/drive/v3/files" in url:
            return target_drive.urlopen(req, timeout=timeout)
        hdrs = {k.lower(): v for k, v in (req.header_items() if hasattr(req, "header_items") else [])}
        auth = str(hdrs.get("authorization") or "")
        tok = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        for drv in set(drives_by_token.values()):
            if tok and tok in drv.valid_access_tokens:
                return drv.urlopen(req, timeout=timeout)
        return default_source.urlopen(req, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", _dispatch)


class _SandboxColabProvider:
    """Deterministic Colab CPU provider simulator tracking create/inspect/delete & fault injections."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.deleted: list[dict[str, Any]] = []
        self.live_runtimes: set[str] = set()
        self.fail_create_remaining = 0
        self.create_error: Exception | None = None
        self.delete_confirm = True
        self.delete_raises: Exception | None = None
        self.return_external_adopted = False

    def factory(self, job: dict[str, Any]) -> _SandboxColabProvider:
        self._last_job = dict(job)
        return self

    def list_specs(self) -> list[dict[str, Any]]:
        return [{"key": dict(PREP_SPEC_KEY), "eligible": True}]

    def create(self, spec: dict, request_id: str, job_id: str, runtime_id: str) -> dict[str, Any]:
        assert spec["key"] == PREP_SPEC_KEY
        if self.fail_create_remaining > 0:
            self.fail_create_remaining -= 1
            err = self.create_error or ColabError(
                "Colab CPU capacity temporarily unavailable",
                error_code="colab_capacity_unavailable",
                remote_state_unknown=False,
            )
            raise err
        self.live_runtimes.add(runtime_id)
        handle: dict[str, Any] = {
            "runtime_name": f"runtimes/{runtime_id}",
            "runtime_id": runtime_id,
            "request_id": request_id,
            "owner_job_id": job_id,
            "ready": True,
        }
        if self.return_external_adopted:
            handle["runtime_origin"] = "external_adopted"
        self.created.append(
            {
                "account_id": self._last_job.get("account_id"),
                "runtime_id": runtime_id,
                "job_id": job_id,
                "handle": handle,
            }
        )
        return handle

    def inspect(self, handle: dict[str, Any]) -> dict[str, Any]:
        rid = str(handle.get("runtime_id") or "")
        alive = rid in self.live_runtimes
        return {"ready": alive, "deleted": not alive}

    def delete(self, handle: dict[str, Any]) -> bool | dict[str, Any]:
        self.deleted.append(dict(handle))
        if self.delete_raises is not None:
            raise self.delete_raises
        if not self.delete_confirm:
            return False
        rid = str(handle.get("runtime_id") or "")
        self.live_runtimes.discard(rid)
        return {"deleted": True}

    def close(self) -> None:
        pass


class _RealWorkerInProcessExecutor:
    """Executes the real ``drive_account_migration_worker.run_from_args`` over real OS anonymous pipes
    inside an isolated per-instance ``vm_root`` directory, recording every ``RelaySecretBundle`` for
    strict §3.3 / T10 audit assertions!
    """

    def __init__(
        self,
        base_vm_dir: Path,
        *,
        supports_stdin: bool = True,
        on_before_stage: Any | None = None,
        tamper_staged_plaintext: bytes | None = None,
    ) -> None:
        self.base_vm_dir = base_vm_dir
        self._supports_stdin = supports_stdin
        self.on_before_stage = on_before_stage
        self.tamper_staged_plaintext = tamper_staged_plaintext
        self.delivered_bundles: list[dam_colab.RelaySecretBundle] = []
        self.reauth_deliveries: list[dict[str, Any]] = []
        self.cancelled_executions: list[str] = []
        self.cleaned_executions: list[str] = []
        self._pending_threads: dict[str, Any] = {}
        self._vm_roots_by_runtime: dict[str, Path] = {}

    def factory(self, _job: dict[str, Any]) -> _RealWorkerInProcessExecutor:
        return self

    def supports_confidential_stdin(self, _handle: dict[str, Any]) -> bool:
        return self._supports_stdin

    def _vm_root_for(self, handle: dict[str, Any]) -> Path:
        rid = str(handle.get("runtime_id") or "default-rt")
        root = self._vm_roots_by_runtime.get(rid)
        if root is None:
            root = self.base_vm_dir / rid / "account-migration"
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._vm_roots_by_runtime[rid] = root
        return root

    def start_account_migration_relay(
        self,
        handle: dict[str, Any],
        job: dict[str, Any],
        execution_id: str,
        payload: dict[str, Any],
        *,
        secret_bundle: dam_colab.RelaySecretBundle,
        check_allowed: Any | None = None,
    ) -> dict[str, Any]:
        import os
        import threading

        if check_allowed is not None:
            check_allowed()
        # Validate payload has ZERO secrets and bundle obeys strict §3.3 rules
        dam_colab.assert_no_secrets_in_relay_payload(payload)
        wire_json = secret_bundle.to_wire_json()
        self.delivered_bundles.append(secret_bundle)

        vm_root = self._vm_root_for(handle)
        work_dir = vm_root / execution_id
        work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        payload_path = work_dir / "payload.json"
        payload_path.write_text(json.dumps({**payload, "execution_id": execution_id}), encoding="utf-8")
        os.chmod(payload_path, 0o600)

        if self.on_before_stage is not None:
            self.on_before_stage(handle, job, execution_id, payload, secret_bundle)

        r_fd, w_fd = os.pipe()
        with os.fdopen(w_fd, "wb") as wf:
            wf.write(wire_json.encode("utf-8"))

        def _runner() -> None:
            old_root = dam_worker.ROOT_DIR
            dam_worker.ROOT_DIR = vm_root
            try:
                dam_worker.run_from_args(r_fd, payload_path)
                if (
                    self.tamper_staged_plaintext is not None
                    and payload.get("action") == "stage_item"
                    and payload.get("crypto_op") in {"seal_plaintext", "reencrypt_ciphertext"}
                ):
                    # Corrupt/replace sealed container on VM with valid container over DIFFERENT plaintext
                    # so worker checksum matches container, testing VPS independent plaintext digest check!
                    tgt_kid = str(payload.get("target_key_id") or "")
                    mk = (secret_bundle.keys or {}).get(tgt_kid)
                    if mk is not None:
                        forged_ct = drive_crypto.encrypt_bytes(
                            self.tamper_staged_plaintext,
                            mk=mk,
                            cat=str(payload.get("category") or "user"),
                            relpath=str(payload.get("logical_relpath") or "forged.json"),
                            mime=str(payload.get("mime_type") or "application/json"),
                        )
                        staged_f = work_dir / "target.staged"
                        staged_f.write_bytes(forged_ct)
                        st_doc = json.loads((work_dir / "status.json").read_text(encoding="utf-8"))
                        st_doc["target_size"] = len(forged_ct)
                        st_doc["target_sha256"] = hashlib.sha256(forged_ct).hexdigest()
                        st_doc["target_md5"] = hashlib.md5(forged_ct, usedforsecurity=False).hexdigest()
                        dam_worker._atomic_status_json(work_dir / "status.json", st_doc)
            finally:
                dam_worker.ROOT_DIR = old_root

        t = threading.Thread(target=_runner, daemon=True)
        self._pending_threads[execution_id] = t
        t.start()
        return {"execution_id": execution_id, "started": True}

    def reauth_account_migration_relay(
        self,
        handle: dict[str, Any],
        _job: dict[str, Any],
        target_execution_id: str,
        *,
        lease_id: str,
        source_access_token: str,
        check_allowed: Any | None = None,
    ) -> dict[str, Any]:
        import os

        if check_allowed is not None:
            check_allowed()
        self.reauth_deliveries.append(
            {"target_execution_id": target_execution_id, "lease_id": lease_id, "token": source_access_token}
        )
        vm_root = self._vm_root_for(handle)
        fifo_path = vm_root / target_execution_id / ".token.fifo"
        doc = json.dumps(
            {
                "format": dam_worker.MIGRATION_RELAY_TOKEN_REFRESH_FORMAT,
                "lease_id": lease_id,
                "execution_id": target_execution_id,
                "source_access_token": source_access_token,
            }
        ).encode("utf-8")
        fd = os.open(fifo_path, os.O_WRONLY | os.O_NONBLOCK)
        try:
            os.write(fd, doc)
        finally:
            os.close(fd)
        return {"delivered": True}

    def poll_account_migration_relay(
        self,
        handle: dict[str, Any],
        _job: dict[str, Any],
        execution_id: str,
    ) -> dict[str, Any]:
        vm_root = self._vm_root_for(handle)
        status_p = vm_root / execution_id / "status.json"
        t = self._pending_threads.get(execution_id)
        if not status_p.exists():
            return {"execution_id": execution_id, "state": "running"}
        try:
            doc = json.loads(status_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"execution_id": execution_id, "state": "running"}
        if doc.get("state") in {"staged", "completed", "failed", "cancelled"} and t is not None:
            t.join(timeout=2.0)
            # Re-read status in case post-stage tamper hook updated status.json before thread exit
            if status_p.exists():
                doc = json.loads(status_p.read_text(encoding="utf-8"))
        return doc

    def cancel_account_migration_relay(
        self,
        handle: dict[str, Any],
        _job: dict[str, Any],
        execution_id: str,
    ) -> bool:
        self.cancelled_executions.append(execution_id)
        vm_root = self._vm_root_for(handle)
        wdir = vm_root / execution_id
        if wdir.is_dir():
            (wdir / "cancel.flag").write_text("1", encoding="utf-8")
        return True

    def cleanup_account_migration_relay(
        self,
        handle: dict[str, Any],
        _job: dict[str, Any],
        execution_id: str,
    ) -> bool:
        import shutil

        self.cleaned_executions.append(execution_id)
        vm_root = self._vm_root_for(handle)
        wdir = vm_root / execution_id
        if wdir.exists():
            shutil.rmtree(wdir, ignore_errors=True)
        return True

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 1. Default Stage Phase 3, Independent Toggle, Runtime Gate & Account Selection
# ---------------------------------------------------------------------------


def test_phase3_default_stage_independent_toggle_and_cpu_account_qualification(tmp_path: Path, monkeypatch):
    store, repo, _vault = _setup_env(tmp_path, monkeypatch, real_colab=True, set_stage_env=True)
    try:
        caps = dam.get_migration_capabilities()
        assert caps["stage"] == "phase3"
        assert caps["preview_enabled"] is True
        assert caps["copy_enabled"] is True
        assert caps["copy_only_mode"] is False
        assert caps["cutover_enabled"] is True
        assert caps["extended_assets_enabled"] is True
        assert caps["colab_cpu_enabled"] is True
        assert caps["source_trash_enabled"] is False
        assert caps["permanent_delete_enabled"] is False

        # Source A (qualified for Colab, but MUST be excluded from auto-select!),
        # Target B (qualified!), Third C (non-CLI execute_code only), D (CPU spec disabled)
        _create_account(repo, "acct-a", "Source A", cli_tunnel=True, allow_cpu=True)
        _create_account(repo, "acct-b", "Target B", cli_tunnel=True, allow_cpu=True)
        _create_account(repo, "acct-c", "Non-CLI C", cli_tunnel=False, allow_cpu=True)
        _create_account(repo, "acct-d", "GPU-Only D", cli_tunnel=True, allow_cpu=False)

        elig = dam.get_migration_eligibility(repo, OWNER)
        assert elig["colab_cpu"]["available"] is True
        by_acct = {a["account_id"]: a for a in elig["accounts"]}
        assert by_acct["acct-b"]["colab_cpu_qualified"] is True
        assert by_acct["acct-c"]["colab_cpu_qualified"] is False
        assert "CONFIDENTIAL_CHANNEL_UNAVAILABLE" in by_acct["acct-c"]["colab_ineligible_reasons"]
        assert by_acct["acct-d"]["colab_cpu_qualified"] is False
        assert "CPU_SPEC_DISABLED" in by_acct["acct-d"]["colab_ineligible_reasons"]

        drive_a = MockDriveV3(permission_id="perm-p3-a", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-p3-b", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})
        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        drive_a.put_file("wf.json", lay_a["workflows"], b'{"nodes":[]}', mime="application/json")

        # 1) Auto-select prefers qualified Target B and excludes Source A (§2.3)
        prev_auto = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"transport": "colab_cpu", "small_file_local_threshold_mb": 0},
        )
        assert prev_auto["can_proceed"] is True
        assert prev_auto["options"]["effective_colab_account_id"] == "acct-b"
        assert prev_auto["trust_boundary"]["requires_explicit_consent"] is True
        assert prev_auto["trust_boundary"]["refresh_tokens_delivered"] is False
        assert prev_auto["trust_boundary"]["target_access_token_delivered"] is False
        assert prev_auto["trust_boundary"]["source_oauth_scope"] == "https://www.googleapis.com/auth/drive.file"
        assert 0 < prev_auto["trust_boundary"]["source_access_token_ttl_seconds"] <= 3600

        # 2) If Target B lacks Colab auth and only Source A is qualified, auto-select MUST NOT pick Source A!
        repo.update("credentials", "cred-colab-acct-b", {"revoked": True}, OWNER)
        prev_no_non_src = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"transport": "colab_cpu"},
        )
        assert prev_no_non_src["can_proceed"] is False
        assert any(b["code"] in {"COLAB_CPU_NO_ELIGIBLE_ACCOUNT", "CONFIDENTIAL_CHANNEL_UNAVAILABLE"} for b in prev_no_non_src["blockers"])

        # Manual selection of non-CLI account C blocked with CONFIDENTIAL_CHANNEL_UNAVAILABLE
        prev_bad_cli = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"transport": "colab_cpu", "colab_account_id": "acct-c"},
        )
        assert prev_bad_cli["can_proceed"] is False
        assert any(b["code"] == "CONFIDENTIAL_CHANNEL_UNAVAILABLE" for b in prev_bad_cli["blockers"])

        # Independent toggle DRIVE_MIGRATION_COLAB_CPU_ENABLED=0 disables colab_cpu while keeping local healthy (§3.3, §8)
        monkeypatch.setenv("DRIVE_MIGRATION_COLAB_CPU_ENABLED", "0")
        assert dam.get_migration_capabilities()["colab_cpu_enabled"] is False
        prev_disabled = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"transport": "colab_cpu"},
        )
        assert prev_disabled["can_proceed"] is False
        assert any(b["code"] == "MIGRATION_PHASE_DISABLED" for b in prev_disabled["blockers"])

        prev_local_ok = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"transport": "local"},
        )
        assert prev_local_ok["can_proceed"] is True

        # Runtime disabled (GPU_REAL_ENABLED=0) reports colab_cpu unavailable in eligibility while local works
        monkeypatch.delenv("DRIVE_MIGRATION_COLAB_CPU_ENABLED", raising=False)
        monkeypatch.setenv("GPU_REAL_ENABLED", "0")
        elig_offline = dam.get_migration_eligibility(repo, OWNER)
        assert elig_offline["colab_cpu"]["available"] is False
        assert "COLAB_RUNTIME_UNAVAILABLE" in elig_offline["colab_cpu"]["unavailability_reasons"]
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 2. T10 Confidential Bootstrap Subprocess, Mock Jupyter WSS & Per-Mode Key Boundaries
# ---------------------------------------------------------------------------


def test_t10_confidential_bootstrap_subprocess_and_mock_wss_echo_and_backend_gates(
    tmp_path: Path, monkeypatch
):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, real_colab=True)
    try:
        _create_account(repo, "acct-b", "Target B", cli_tunnel=True, allow_cpu=True)
        dst_scope = VaultScope(OWNER, "acct-b", SUBDIR)
        dst_kid, dst_mk = _init_confirmed_active_key(store, vault, dst_scope)

        exec_id = str(uuid.uuid4())
        lease_id = "lease-wss-p3"
        src_tok = "ya29.super-secret-source-access-token-123456"
        bundle = dam_colab.RelaySecretBundle(
            lease_id=lease_id,
            execution_id=exec_id,
            job_id="migjob-test1",
            item_id="item-test1",
            attempt=1,
            action="stage_item",
            crypto_op="seal_plaintext",
            source_access_token=src_tok,
            target_key_id=dst_kid,
            keys={dst_kid: dst_mk},
        )
        assert "<redacted>" in repr(bundle)
        wire_json = bundle.to_wire_json()

        # Setup MockDriveV3 for urllib inside real child subprocess
        drive_a = MockDriveV3(permission_id="perm-sub-a", user_email="a@example.com")
        drive_a.valid_access_tokens.add(src_tok)
        fid_a = drive_a.put_file("secret_wf.json", "root", b'{"secret_prompt":"moonlight"}', mime="application/json")

        sandbox_root = tmp_path / "colab-vm-sandbox"
        sandbox_root.mkdir()
        prompt = colab.build_stdin_secret_challenge(lease_id=lease_id, execution_id=exec_id)
        payload = {
            "lease_id": lease_id,
            "job_id": "migjob-test1",
            "item_id": "item-test1",
            "attempt": 1,
            "action": "stage_item",
            "crypto_op": "seal_plaintext",
            "requires_crypto": True,
            "old_file_id": fid_a,
            "category": "workflow",
            "logical_relpath": "secret_wf.json",
            "mime_type": "application/json",
            "target_key_id": dst_kid,
            "expected_source_size": len(b'{"secret_prompt":"moonlight"}'),
        }

        # Forbid secrets in public payload!
        with pytest.raises(MCPError):
            dam_colab.build_account_migration_relay_bootstrap_code(
                exec_id,
                {**payload, "source_access_token": src_tok},
                secret_delivery_prompt=prompt,
            )
        with pytest.raises(MCPError):
            dam_colab.build_account_migration_relay_bootstrap_code(
                exec_id,
                {**payload, "note": "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=1"},
                secret_delivery_prompt=prompt,
            )

        # Generate real bootstrap code & run in isolated subprocess with simulated Drive HTTP handler
        custom_worker_src = Path(dam_worker.__file__).read_text(encoding="utf-8").replace(
            'ROOT_DIR = Path("/content/ai-studio/account-migration")',
            f"ROOT_DIR = Path({str(sandbox_root)!r})",
        )
        expected_auth_sha = hashlib.sha256(f"Bearer {src_tok}".encode("utf-8")).hexdigest()
        # Inject tiny local HTTP stub inside worker AFTER __future__ import for isolated subprocess download test
        worker_with_http = custom_worker_src.replace(
            "from __future__ import annotations\n",
            "from __future__ import annotations\n"
            "import importlib.util\n"
            "assert importlib.util.find_spec('app') is None\n"
            "import hashlib as _t_hl, io as _t_io, urllib.request as _t_ur\n"
            "_orig_uopen = _t_ur.urlopen\n"
            "def _mock_uopen(req, timeout=None):\n"
            "    hdrs = {k.lower(): v for k, v in req.header_items()}\n"
            f"    assert _t_hl.sha256(hdrs.get('authorization', '').encode('utf-8')).hexdigest() == {expected_auth_sha!r}\n"
            "    class _R:\n"
            "        headers = {'Content-Length': '29', 'Content-Encoding': 'identity'}\n"
            "        def __init__(self): self._b = _t_io.BytesIO(b'{\"secret_prompt\":\"moonlight\"}')\n"
            "        def read(self, n=-1): return self._b.read(n)\n"
            "        def __enter__(self): return self\n"
            "        def __exit__(self, *a): pass\n"
            "    return _R()\n"
            "_t_ur.urlopen = _mock_uopen\n",
            1,
        )
        code = dam_colab.build_account_migration_relay_bootstrap_code(
            exec_id,
            payload,
            secret_delivery_prompt=prompt,
            worker_source=worker_with_http,
        ).replace('"/content/ai-studio/account-migration"', repr(str(sandbox_root)))
        assert not bundle.contains_secret_material(code)

        harness = f"""
import getpass
import subprocess

# Skip editable installs in the actual worker too, while keeping cryptography available.
_popen = subprocess.Popen
def _isolated_worker(argv, **kwargs):
    return _popen([argv[0], "-S", *argv[1:]], **kwargs)
subprocess.Popen = _isolated_worker
_prompts = []
def _gp(p=""):
    _prompts.append(p)
    assert p == {prompt!r}
    return {wire_json!r}
getpass.getpass = _gp
{code}
assert _prompts == [{prompt!r}]
_glob_dump = repr({{k: v for k, v in globals().items() if k != "_gp"}})
for _n in {list(bundle.secret_needles())!r}:
    assert _n not in _glob_dump, "secret leaked into kernel globals!"
"""
        proc = subprocess.run(
            [sys.executable, "-S", "-"], input=harness, cwd=sandbox_root,
            env={"HOME": str(sandbox_root), "PYTHONPATH": sysconfig.get_path("purelib")},
            capture_output=True, text=True, timeout=20, check=True,
        )
        launch_out = json.loads(proc.stdout.strip().splitlines()[-1])
        assert launch_out["started"] is True
        assert not bundle.contains_secret_material(proc.stdout)
        assert not bundle.contains_secret_material(proc.stderr)

        exec_dir = sandbox_root / exec_id
        assert {p.name for p in exec_dir.glob("*.py")} == {"drive_account_migration_worker.py", "drive_crypto.py"}
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if (exec_dir / "status.json").is_file():
                st_doc = json.loads((exec_dir / "status.json").read_text(encoding="utf-8"))
                if st_doc.get("state") in {"staged", "failed"}:
                    break
            time.sleep(0.05)

        st_doc = json.loads((exec_dir / "status.json").read_text(encoding="utf-8"))
        assert st_doc["state"] == "staged", st_doc
        assert not (exec_dir / "payload.json").exists()
        assert not (exec_dir / "source.snap").exists()
        assert (exec_dir / "target.staged").is_file()
        # Audit every file on VM scratch disk: ZERO secret tokens or master keys anywhere!
        for p in exec_dir.iterdir():
            if p.is_file():
                assert not bundle.contains_secret_material(p.read_bytes()), f"secret leaked into {p.name}"

        # Test MCPGPUExecutor over mock Jupyter WSS: rejects execute_code-only, external_adopted, and WSS secret echo!
        lease_row = repo.create(
            "leases",
            OWNER,
            {
                "state": "active",
                "provider": "colab",
                "runtime_id": "rt-mig-wss",
                "request_id": str(uuid.uuid4()),
                "owner_job_id": "job-mig-wss",
                "account_id": "acct-b",
                "tunnel_endpoint": "ep-mig-wss",
                "proxy_url": "https://epmigwss.prod.r.colab.dev",
                "encrypted_proxy_token": encrypt_secret("proxy-tok-wss"),
                "proxy_token_expires_at": time.time() + 3600,
                "kernel_id": "kern-mig-1",
                "migration_relay": True,
            },
            record_id=lease_id,
        )
        handle = {
            "owner_id": OWNER,
            "runtime_id": "rt-mig-wss",
            "runtime_name": "runtimes/rt-mig-wss",
            "request_id": lease_row["request_id"],
            "owner_job_id": "job-mig-wss",
        }
        monkeypatch.setattr(mcp, "_connect_ipv4_socket", lambda *_a, **_kw: None)

        ws_mode = {"echo_secret": False}
        seen_allow_stdin: list[bool] = []

        class _MockWS:
            def __init__(self) -> None:
                self._q: list[str] = []
                self._exec_msg_id: str | None = None

            def __enter__(self) -> _MockWS:
                return self

            def __exit__(self, *a: Any) -> None:
                pass

            def send(self, raw: bytes) -> None:
                msg = MCPGPUExecutor._ws_unpack_default(raw)
                mtype = msg["header"]["msg_type"]
                if mtype == "execute_request":
                    seen_allow_stdin.append(bool(msg["content"]["allow_stdin"]))
                    mid = msg["header"]["msg_id"]
                    self._exec_msg_id = mid
                    if msg["content"]["allow_stdin"]:
                        import re

                        m = re.search(r"'(CGS-DRIVE-KEY-V1:[^']+)'", msg["content"]["code"])
                        assert m is not None
                        self._q.append(
                            json.dumps(
                                {
                                    "header": {"msg_id": "in-1", "msg_type": "input_request"},
                                    "parent_header": {"msg_id": mid},
                                    "channel": "stdin",
                                    "content": {"prompt": m.group(1), "password": True},
                                }
                            )
                        )
                    else:
                        self._q.extend(
                            [
                                json.dumps(
                                    {
                                        "header": {"msg_id": "s-poll", "msg_type": "stream"},
                                        "parent_header": {"msg_id": mid},
                                        "content": {
                                            "name": "stdout",
                                            "text": json.dumps({"execution_id": exec_id, "state": "staged"}) + "\n",
                                        },
                                    }
                                ),
                                json.dumps(
                                    {
                                        "header": {"msg_id": "r-poll", "msg_type": "execute_reply"},
                                        "parent_header": {"msg_id": mid},
                                        "content": {"status": "ok"},
                                    }
                                ),
                                json.dumps(
                                    {
                                        "header": {"msg_id": "i-poll", "msg_type": "status"},
                                        "parent_header": {"msg_id": mid},
                                        "content": {"execution_state": "idle"},
                                    }
                                ),
                            ]
                        )
                elif mtype == "input_reply":
                    mid = self._exec_msg_id or msg["parent_header"]["msg_id"]
                    leaked_text = src_tok if ws_mode["echo_secret"] else json.dumps({"execution_id": exec_id, "started": True})
                    self._q.extend(
                        [
                            json.dumps(
                                {
                                    "header": {"msg_id": "s-boot", "msg_type": "stream"},
                                    "parent_header": {"msg_id": mid},
                                    "content": {"name": "stdout", "text": leaked_text + "\n"},
                                }
                            ),
                            json.dumps(
                                {
                                    "header": {"msg_id": "r-boot", "msg_type": "execute_reply"},
                                    "parent_header": {"msg_id": mid},
                                    "content": {"status": "ok"},
                                }
                            ),
                            json.dumps(
                                {
                                    "header": {"msg_id": "i-boot", "msg_type": "status"},
                                    "parent_header": {"msg_id": mid},
                                    "content": {"execution_state": "idle"},
                                }
                            ),
                        ]
                    )

            def recv(self, timeout: float = 1.0) -> str:
                assert self._q
                return self._q.pop(0)

        import httpx
        import websockets.sync.client as ws_sync_mod

        monkeypatch.setattr(ws_sync_mod, "connect", lambda *_a, **_kw: _MockWS())

        executor = MCPGPUExecutor(
            repo,
            OWNER,
            account_id="acct-b",
            client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[]))),
        )
        try:
            exec_ok_id = str(uuid.uuid4())
            b_ok = dam_colab.RelaySecretBundle(
                lease_id=lease_id,
                execution_id=exec_ok_id,
                job_id="migjob-test1",
                item_id="item-test1",
                attempt=1,
                action="stage_item",
                crypto_op="plain_copy",
                source_access_token=src_tok,
                keys={},
            )
            res_wss = executor.start_account_migration_relay(
                handle,
                {"id": "job-mig-wss", "owner_id": OWNER},
                exec_ok_id,
                {**payload, "crypto_op": "plain_copy", "requires_crypto": False},
                secret_bundle=b_ok,
            )
            assert res_wss["remote"]["started"] is True
            poll_wss = executor.poll_account_migration_relay(handle, {"id": "job-mig-wss", "owner_id": OWNER}, exec_id)
            assert poll_wss["state"] == "staged"
            # Bootstrap used allow_stdin=True; poll used allow_stdin=False!
            assert seen_allow_stdin == [True, False]

            # WSS echo of token immediately aborts with MCPError wrapping StdinSecretDeliveryError!
            ws_mode["echo_secret"] = True
            exec_echo_id = str(uuid.uuid4())
            b_echo = dam_colab.RelaySecretBundle(
                lease_id=lease_id,
                execution_id=exec_echo_id,
                job_id="migjob-test1",
                item_id="item-test1",
                attempt=1,
                action="stage_item",
                crypto_op="plain_copy",
                source_access_token=src_tok,
                keys={},
            )
            with pytest.raises(MCPError, match="回显") as echo_exc_info:
                executor.start_account_migration_relay(
                    handle,
                    {"id": "job-mig-wss", "owner_id": OWNER},
                    exec_echo_id,
                    {**payload, "crypto_op": "plain_copy", "requires_crypto": False},
                    secret_bundle=b_echo,
                )
            assert isinstance(echo_exc_info.value.__cause__, StdinSecretDeliveryError)
            assert echo_exc_info.value.__cause__.reason == "secret_echo_detected"

            # Reject external_adopted handle fail-closed BEFORE WSS connect!
            assert executor.supports_confidential_stdin({**handle, "runtime_origin": "external_adopted"}) is False
            with pytest.raises(MCPError, match="external_adopted"):
                executor.start_account_migration_relay(
                    {**handle, "runtime_origin": "external_adopted"},
                    {"id": "job-mig-wss", "owner_id": OWNER},
                    str(uuid.uuid4()),
                    {**payload, "crypto_op": "plain_copy", "requires_crypto": False},
                    secret_bundle=b_ok,
                )
        finally:
            executor.close()
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 3. T10 Per-Mode Key Boundaries, Exclusive Instance Non-Reuse & 401 Token Refresh
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enc_mode", ["preserve", "encrypt_plaintext_only", "reencrypt_all"])
def test_t10_three_encryption_modes_minimal_keys_exclusive_instance_and_token_refresh(
    tmp_path: Path, monkeypatch, enc_mode: str
):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, real_colab=True)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")

        src_scope = VaultScope(OWNER, "acct-a", SUBDIR)
        dst_scope = VaultScope(OWNER, "acct-b", SUBDIR)
        src_active_kid, src_active_mk = _init_confirmed_active_key(store, vault, src_scope, enable_config=True)
        # Seed an extra unrelated historical key on Source A that is NOT used by any migrated file:
        # MUST NEVER be delivered to Colab in ANY mode!
        unused_mk = drive_crypto.generate_master_key()
        unused_kid = vault.import_key(src_scope, drive_crypto.format_key_file(unused_mk)).key_info.key_id

        dst_active_kid: str | None = None
        if enc_mode == "preserve":
            drive_encryption_config._save_encryption_config(
                store,
                dst_scope,
                {
                    "enabled": False,
                    "ever_enabled": False,
                    "vault_initialized": False,
                    "active_key_id": None,
                    "input_sync_policy": "encrypted",
                    "policy_version": 0,
                },
            )
        else:
            dst_active_kid, _ = _init_confirmed_active_key(store, vault, dst_scope, enable_config=True)

        drive_a = MockDriveV3(permission_id="perm-m-a", user_email="a@example.com", enforce_auth=True)
        drive_b = MockDriveV3(permission_id="perm-m-b", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})
        _route_multi_drive_urllib(monkeypatch, {"acct-a": drive_a}, drive_b)

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        # 1) Plaintext workspace file on A
        drive_a.put_file("plain_wf.json", lay_a["workflows"], b'{"plain":1}', mime="application/json")
        # 2) Encrypted workspace file on A (sealed with src_active_mk)
        enc_wf_dir = drive_a.ensure_path(["user", "_enc_workflows"], root=lay_a["native_subdir"])
        ct_wf = drive_crypto.encrypt_bytes(
            b'{"encrypted":2}',
            mk=src_active_mk,
            cat="workflow",
            relpath="enc_wf.json",
            mime="application/json",
        )
        drive_a.put_file(
            f"{uuid.uuid4()}.cgsenc",
            enc_wf_dir,
            ct_wf,
            mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
            app_properties=drive_crypto.build_drive_app_properties("workflow", src_active_kid),
        )
        # 3) Unlinked model weight on A (ordinary file -> ZERO keys in ALL modes!)
        mod_dir = drive_a.ensure_path(["AI-Studio", OWNER, "models", "loras"])
        lora_raw = b"SAFETENSORS_DUMMY_" * 64
        lora_fid = drive_a.put_file("my_lora.safetensors", mod_dir, lora_raw)
        repo.create(
            "model_library",
            OWNER,
            {
                "display_name": "My Private LoRA",
                "filename": "my_lora.safetensors",
                "model_type": "loras",
                "relative_path": "my_lora.safetensors",
                "state": "ready",
                "drive_account_id": "acct-a",
                "drive_file_id": lora_fid,
                "size": len(lora_raw),
                "sha256": hashlib.sha256(lora_raw).hexdigest(),
                "managed_file": True,
                "source": "upload",
                "download_url": None,
            },
            record_id="model-lora-1",
        )

        idle_lease_id = "idle-mt-lease-1"
        idle_inst_id = "idle-mt-inst-1"

        prev = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={
                "encryption_mode": enc_mode,
                "transport": "colab_cpu",
                "small_file_local_threshold_mb": 0,  # Route all files to colab_cpu
                "target_new_write_encryption": (False if enc_mode == "preserve" else True),
            },
        )
        assert prev["can_proceed"] is True, prev["blockers"]

        # Without confirm_colab_trust_boundary=True, job creation MUST be rejected!
        with pytest.raises(APIError) as exc_consent:
            dam.consume_preview_and_create_job(
                repo,
                OWNER,
                preview_id=prev["preview_id"],
                idempotency_key=f"idem-no-consent-{enc_mode}",
                request_payload={"confirmed": True, "confirm_key_import": True},
            )
        assert exc_consent.value.code == "COLAB_TRUST_BOUNDARY_CONFIRMATION_REQUIRED"

        created = dam.consume_preview_and_create_job(
            repo,
            OWNER,
            preview_id=prev["preview_id"],
            idempotency_key=f"idem-ok-{enc_mode}",
            request_payload={
                "confirmed": True,
                "confirm_key_import": True,
                "confirm_colab_trust_boundary": True,
            },
        )
        job_id = created["id"]

        seeded_idle = {"done": False}

        def _seed_idle_mt_before_alloc(stage: str, _row):
            # Seed a retained_idle model_transfer CPU instance on Target B right before Colab CPU allocation:
            # migration relay MUST NEVER reuse or touch it (§3.3)!
            if stage == "before_staged" and not seeded_idle["done"]:
                seeded_idle["done"] = True
                now_ts = time.time()
                repo.create(
                    "instances",
                    OWNER,
                    {
                        "state": "retained_idle",
                        "provider": "colab",
                        "account_id": "acct-b",
                        "instance_pool": POOL_CPU_TRANSFER,
                        "model_transfer": True,
                        "retention_mode": "save",
                        "idle_deadline_at": now_ts + 600,
                        "lease_id": idle_lease_id,
                        "runtime_deleted": False,
                    },
                    record_id=idle_inst_id,
                )
                repo.create(
                    "leases",
                    OWNER,
                    {
                        "state": "idle",
                        "provider": "colab",
                        "owner_job_id": "model-transfer-idle",
                        "instance_id": idle_inst_id,
                        "account_id": "acct-b",
                        "model_transfer": True,
                        "handle": {"runtime_id": "studio-mt-idle", "ready": True},
                        "idle_deadline_at": now_ts + 600,
                        "deadline_epoch": now_ts + 600,
                        "last_seen": now_ts,
                    },
                    record_id=idle_lease_id,
                )

        provider = _SandboxColabProvider()
        expired_once = {"done": False}

        def _expire_token_on_first_stage(_handle, _job, _exec_id, payload, _bundle):
            if enc_mode == "preserve" and not expired_once["done"] and payload.get("action") == "stage_item":
                expired_once["done"] = True
                # Force 401 on Source A so worker exercises confidential FIFO token refresh!
                drive_a.expire_access_tokens()

        executor = _RealWorkerInProcessExecutor(
            tmp_path / f"vm-{enc_mode}",
            on_before_stage=_expire_token_on_first_stage,
        )

        # While migration runs, verify model_transfer_colab only sees its own idle instance
        res = dam.run_account_migration_job(
            repo,
            job_id,
            vault=vault,
            checkpoint_hook=_seed_idle_mt_before_alloc,
            colab_provider_factory=provider.factory,
            colab_executor_factory=executor.factory,
            colab_poll_interval=0.02,
            sleep=lambda s: time.sleep(min(s, 0.02)),
        )
        assert res["state"] == "awaiting_cutover", res
        assert res["progress"]["completed_items"] == 3
        assert res["progress"]["peak_staging_bytes"] == 0  # Zero VPS local disk used!
        assert res["progress"]["peak_colab_staging_bytes"] > 0
        assert res["progress"]["readback_bytes"] > 0

        # 1) Exclusive CPU instance allocated (NOT reusing idle_inst_id) AND actively destroyed at stage end!
        assert len(provider.created) == 1
        assert provider.created[0]["account_id"] == "acct-b"
        assert len(provider.deleted) == 1
        assert provider.live_runtimes == set()
        assert repo.get("instances", idle_inst_id, OWNER)["state"] == "retained_idle"
        assert model_transfer_colab.get_active_transfer_instance(repo, OWNER)["instance_id"] == idle_inst_id
        assert dam_colab.find_migration_relay_instances(repo, OWNER, job_id=job_id, include_deleted=False) == []

        # 2) Token refresh on 401 worked in preserve mode
        if enc_mode == "preserve":
            assert len(executor.reauth_deliveries) == 1

        # 3) Audit EVERY delivered RelaySecretBundle for §3.3 boundaries!
        stage1_bundles = [b for b in executor.delivered_bundles if b.action == "stage_item"]
        stage2_bundles = [b for b in executor.delivered_bundles if b.action == "upload_staged"]
        assert len(stage1_bundles) == 3
        assert len(stage2_bundles) == 3

        for b2 in stage2_bundles:
            assert b2.source_access_token is None
            assert dict(b2.keys or {}) == {}
            assert b2.target_upload_url and b2.target_upload_url.startswith("https://www.googleapis.com/upload/drive/v3/files")

        for b1 in stage1_bundles:
            assert b1.target_upload_url is None
            assert b1.source_access_token is not None
            delivered_kids = set((b1.keys or {}).keys())
            assert unused_kid not in delivered_kids, "Unreferenced historical key must NEVER be sent!"
            if enc_mode == "preserve":
                assert delivered_kids == set()
            elif enc_mode == "encrypt_plaintext_only":
                if b1.crypto_op == "seal_plaintext":
                    assert delivered_kids == {dst_active_kid}
                else:
                    assert delivered_kids == set()
            elif enc_mode == "reencrypt_all":
                if b1.crypto_op == "plain_copy":
                    # Model weight -> ZERO master keys even in reencrypt_all!
                    assert delivered_kids == set()
                elif b1.crypto_op == "seal_plaintext":
                    assert delivered_kids == {dst_active_kid}
                elif b1.crypto_op == "reencrypt_ciphertext":
                    assert delivered_kids == {src_active_kid, dst_active_kid}
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 4. T10 Preemption, 3-Strike Allocation Failure, Lease Loss & Unconfirmed Destroy
# ---------------------------------------------------------------------------


def test_t10_preemption_3_alloc_failures_lease_loss_token_denial_and_unconfirmed_destroy(
    tmp_path: Path, monkeypatch
):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, real_colab=True)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")
        _create_account(repo, "acct-c", "Backup C")

        drive_a = MockDriveV3(permission_id="perm-f-a", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-f-b", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})
        _route_multi_drive_urllib(monkeypatch, {"acct-a": drive_a}, drive_b)

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        drive_a.put_file("wf1.json", lay_a["workflows"], b'{"step":1}', mime="application/json")
        drive_a.put_file("wf2.json", lay_a["workflows"], b'{"step":2}', mime="application/json")

        prev = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={"transport": "colab_cpu", "small_file_local_threshold_mb": 0},
        )
        created = dam.consume_preview_and_create_job(
            repo,
            OWNER,
            preview_id=prev["preview_id"],
            idempotency_key="idem-faults-p3",
            request_payload={"confirmed": True, "confirm_colab_trust_boundary": True},
        )
        job_id = created["id"]

        provider = _SandboxColabProvider()
        executor = _RealWorkerInProcessExecutor(tmp_path / "vm-faults")

        # Case A: 3 consecutive allocation failures -> pauses with COLAB_ALLOCATION_FAILED and NEVER rotates to acct-c!
        provider.fail_create_remaining = 3
        paused_alloc = dam.run_account_migration_job(
            repo,
            job_id,
            vault=vault,
            colab_provider_factory=provider.factory,
            colab_executor_factory=executor.factory,
            colab_poll_interval=0.01,
            sleep=lambda _s: None,
        )
        assert paused_alloc["state"] == "paused"
        assert paused_alloc["progress"]["pause_reason"] == "COLAB_ALLOCATION_FAILED"
        assert paused_alloc["progress"]["colab_consecutive_alloc_failures"] == 3
        assert provider.created == []

        # Resume resets consecutive alloc failure counter
        resumed1 = dam.resume_migration_job(repo, OWNER, job_id, idempotency_key="idem-res-1")
        assert resumed1["state"] == "queued"

        # Case B: Lease lost / job paused while worker requests 401 token refresh -> REFUSES to deliver token & destroys VM!
        pause_during_refresh = {"triggered": False}

        def _trigger_401_and_pause(_handle, _job, _exec_id, payload, _bundle):
            if not pause_during_refresh["triggered"] and payload.get("action") == "stage_item":
                pause_during_refresh["triggered"] = True
                drive_a.expire_access_tokens()
                # Simulate concurrent user pause / lease loss before token refresh is polled
                dam.pause_migration_job(repo, OWNER, job_id, idempotency_key="idem-concurrent-pause")

        executor.on_before_stage = _trigger_401_and_pause
        paused_lease = dam.run_account_migration_job(
            repo,
            job_id,
            vault=vault,
            colab_provider_factory=provider.factory,
            colab_executor_factory=executor.factory,
            colab_poll_interval=0.02,
            sleep=lambda s: time.sleep(min(s, 0.02)),
        )
        assert paused_lease["state"] == "paused"
        assert executor.reauth_deliveries == [], "Must NEVER issue refreshed token after lease loss / pause!"
        assert provider.live_runtimes == set()
        executor.on_before_stage = None
        drive_a.valid_access_tokens.add("tok-acct-a")

        # Case C: Preemption mid-job + Unconfirmed instance destruction fences concurrent workers & cutover!
        dam.resume_migration_job(repo, OWNER, job_id, idempotency_key="idem-res-2")
        preempt_state = {"count": 0}

        def _preempt_after_first_item(stage: str, _row):
            if stage == "after_verified" and preempt_state["count"] == 0:
                preempt_state["count"] += 1
                # Externally preempt active CPU lease AND make delete unconfirmed!
                relays = dam_colab.find_migration_relay_instances(repo, OWNER, job_id=job_id)
                assert len(relays) == 1
                inst_cur, lease_cur = relays[0]
                repo.update("leases", lease_cur["id"], {"force_stop": True}, OWNER)
                provider.delete_confirm = False

        paused_unconfirmed = dam.run_account_migration_job(
            repo,
            job_id,
            vault=vault,
            checkpoint_hook=_preempt_after_first_item,
            colab_provider_factory=provider.factory,
            colab_executor_factory=executor.factory,
            colab_poll_interval=0.02,
            sleep=lambda s: time.sleep(min(s, 0.02)),
        )
        assert paused_unconfirmed["state"] == "paused"
        assert paused_unconfirmed["progress"]["pause_reason"] == "COLAB_INSTANCE_DESTROY_UNCONFIRMED"
        assert len(paused_unconfirmed["progress"]["pending_instance_reconcile"]) == 1
        assert paused_unconfirmed["progress"]["completed_items"] == 1  # Item 1 completed before preemption!

        # Attempting to resume while delete is STILL unconfirmed MUST block with COLAB_INSTANCE_DESTROY_UNCONFIRMED!
        with pytest.raises(APIError) as exc_unconf:
            dam.resume_migration_job(
                repo,
                OWNER,
                job_id,
                idempotency_key="idem-res-blocked",
                colab_provider_factory=provider.factory,
            )
        assert exc_unconf.value.code == "COLAB_INSTANCE_DESTROY_UNCONFIRMED"

        # Watchdog confirms remote runtime deletion once provider delete succeeds!
        provider.delete_confirm = True
        wd = WatchdogScheduler(repo, provider_factory=provider.factory, config=GpuConfig(enabled=True, real_enabled=True))
        wd.watchdog()
        assert dam_colab.find_migration_relay_instances(repo, OWNER, job_id=job_id, include_deleted=False) == []

        # Now resume allocates fresh exclusive CPU instance #2 on SAME acct-b, skips item 1, and finishes item 2!
        dam.resume_migration_job(
            repo,
            OWNER,
            job_id,
            idempotency_key="idem-res-ok",
            colab_provider_factory=provider.factory,
        )
        done_res = dam.run_account_migration_job(
            repo,
            job_id,
            vault=vault,
            colab_provider_factory=provider.factory,
            colab_executor_factory=executor.factory,
            colab_poll_interval=0.02,
            sleep=lambda s: time.sleep(min(s, 0.02)),
        )
        assert done_res["state"] == "awaiting_cutover"
        assert done_res["progress"]["completed_items"] == 2
        assert all(c["account_id"] == "acct-b" for c in provider.created)
        assert len(provider.created) == 3  # 1 (case B) + 1 (case C before preemption) + 1 (case C recovery)
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 5. T05 Colab CPU Upload Recovery, Lost 200, Expired Session, Anti-Splice & Tamper Detection
# ---------------------------------------------------------------------------


def test_t05_colab_upload_409_lost_200_expired_session_anti_splice_and_vps_tamper_catch(
    tmp_path: Path, monkeypatch
):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, real_colab=True)
    try:
        _create_account(repo, "acct-a", "Source A")
        _create_account(repo, "acct-b", "Target B")

        src_scope = VaultScope(OWNER, "acct-a", SUBDIR)
        dst_scope = VaultScope(OWNER, "acct-b", SUBDIR)
        src_kid, src_mk = _init_confirmed_active_key(store, vault, src_scope, enable_config=True)
        dst_kid, _dst_mk = _init_confirmed_active_key(store, vault, dst_scope, enable_config=True)
        assert src_kid != dst_kid

        drive_a = MockDriveV3(permission_id="perm-t05-a", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-t05-b", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})
        _route_multi_drive_urllib(monkeypatch, {"acct-a": drive_a}, drive_b)

        lay_a = drive_a.seed_native_layout(OWNER, subdir=SUBDIR)
        enc_out_dir = drive_a.ensure_path(["output", "_enc", "2026-12"], root=lay_a["native_subdir"])
        big_plain = b"VIDEO_FRAME_PAYLOAD_" * (40 * 1024)  # ~800 KiB (> 256 KiB chunk granularity)
        ct_src = drive_crypto.encrypt_bytes(
            big_plain,
            mk=src_mk,
            cat="output",
            relpath="2026-12/clip.mp4",
            mime="video/mp4",
        )
        src_fid = drive_a.put_file(
            f"{uuid.uuid4()}.cgsenc",
            enc_out_dir,
            ct_src,
            mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
            app_properties=drive_crypto.build_drive_app_properties("output", src_kid),
        )

        prev = dam.preview_account_migration(
            repo,
            OWNER,
            source_account_id="acct-a",
            target_account_id="acct-b",
            options={
                "encryption_mode": "reencrypt_all",
                "transport": "colab_cpu",
                "small_file_local_threshold_mb": 0,
            },
        )
        created = dam.consume_preview_and_create_job(
            repo,
            OWNER,
            preview_id=prev["preview_id"],
            idempotency_key="idem-t05-colab",
            request_payload={"confirmed": True, "confirm_colab_trust_boundary": True},
        )
        job_id = created["id"]

        provider = _SandboxColabProvider()

        # Step 1: Tampered worker ciphertext MUST be caught by VPS independent verification (§6.2 rule 5)!
        bad_exec = _RealWorkerInProcessExecutor(
            tmp_path / "vm-tampered",
            tamper_staged_plaintext=b"ATTACKER_SUBSTITUTED_PLAINTEXT",
        )
        tampered_res = dam.run_account_migration_job(
            repo,
            job_id,
            vault=vault,
            colab_provider_factory=provider.factory,
            colab_executor_factory=bad_exec.factory,
            colab_poll_interval=0.02,
            sleep=lambda _s: None,
        )
        assert tampered_res["state"] == "paused"
        items_after_tamper = dam.list_migration_job_items(store, OWNER, job_id)["items"]
        assert items_after_tamper[0]["state"] == "failed"
        assert items_after_tamper[0]["error_code"] == "VERIFY_PLAINTEXT_DIGEST_MISMATCH"

        # Reset failed item -> previous attempt was already uploaded with tampered digest, so reset attempt by simulating
        # mid-upload VM preemption on a fresh item / resetting item to test anti-splice + lost final 200 recovery!
        with store.db_lock(), store.Session.begin() as s_rst:
            it_row = s_rst.scalar(select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id))
            att_row = s_rst.scalar(select(DriveAccountMigrationAttemptRow).where(DriveAccountMigrationAttemptRow.item_id == it_row.id))
            # Delete tampered object from B staging and simulate an in-flight half-uploaded session on a dead VM!
            if it_row.new_file_id and it_row.new_file_id in drive_b.files:
                del drive_b.files[it_row.new_file_id]
            fake_sess_uri = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=dead-sess-1"
            att_row.state = "active"
            att_row.confirmed_offset = 262144
            att_row.upload_session_ref = encrypt_secret(fake_sess_uri)
            att_row.meta_json = {**(att_row.meta_json or {}), "colab_instance_id": "dead-vm-id", "stage_execution_id": str(uuid.uuid4())}
            it_row.checkpoint = "staged"
            it_row.state = "pending"
            it_row.error_code = None

        # Step 2: Run with clean worker, injecting:
        #   - 1st session expire (410 Gone) on Stage 2 while VM is alive -> recreates session from offset 0 without re-sealing!
        #   - AND verify old attempt #1 (from dead VM) was frozen as 'abandoned_inflight' (NEVER spliced onto offset 262144!)
        good_exec = _RealWorkerInProcessExecutor(tmp_path / "vm-clean")
        expired_injected = {"done": False}

        def _expire_first_live_upload(_handle, _job, _exec_id, payload, _bundle):
            if not expired_injected["done"] and payload.get("action") == "upload_staged":
                expired_injected["done"] = True
                for sid in list(drive_b.sessions.keys()):
                    drive_b.expire_upload_session(sid)

        good_exec.on_before_stage = _expire_first_live_upload
        dam.resume_migration_job(repo, OWNER, job_id, idempotency_key="idem-t05-resume")

        # Also test lost final 200 response: after Stage 1 sets attempt #2 staged, pre-populate new_file_id on B
        # on a second item? Even simpler: let attempt #2 finish via 410 session recreation first and inspect attempts!
        res_clean = dam.run_account_migration_job(
            repo,
            job_id,
            vault=vault,
            upload_chunk_bytes=256 * 1024,
            colab_provider_factory=provider.factory,
            colab_executor_factory=good_exec.factory,
            colab_poll_interval=0.02,
            sleep=lambda _s: None,
        )
        assert res_clean["state"] == "awaiting_cutover", res_clean

        with store.db_lock(), store.Session() as s_chk:
            attempts = list(
                s_chk.scalars(
                    select(DriveAccountMigrationAttemptRow)
                    .where(DriveAccountMigrationAttemptRow.job_id == job_id)
                    .order_by(DriveAccountMigrationAttemptRow.attempt.asc())
                ).all()
            )
            assert len(attempts) == 2
            assert attempts[0].state == "abandoned_inflight"
            assert attempts[0].upload_session_ref is None
            assert attempts[0].new_file_id != attempts[1].new_file_id
            assert attempts[0].target_digest != attempts[1].target_digest  # Fresh random .cgsenc nonce/FK!
            assert attempts[1].state == "completed"

            it_final = s_chk.scalar(select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id))
            assert it_final.checkpoint == "verified"
            assert it_final.plain_sha256 == hashlib.sha256(big_plain).hexdigest()

        # Verify Source A ciphertext is untouched and Target B staged ciphertext decrypts to exact big_plain with B's key!
        assert drive_a.get_bytes(src_fid) == ct_src
        _, dec_b = drive_crypto.decrypt_bytes(drive_b.get_bytes(it_final.new_file_id), {dst_kid: _dst_mk})
        assert dec_b == big_plain

        # Step 3: Lost final 200 response reconciliation by pre-generated new_file_id (ZERO duplicate upload)!
        with store.db_lock(), store.Session.begin() as s_l200:
            from app.db import DriveAccountMigrationJobRow

            it_l = s_l200.scalar(select(DriveAccountMigrationItemRow).where(DriveAccountMigrationItemRow.job_id == job_id))
            att_l = s_l200.scalar(
                select(DriveAccountMigrationAttemptRow)
                .where(DriveAccountMigrationAttemptRow.item_id == it_l.id, DriveAccountMigrationAttemptRow.attempt == 2)
            )
            att_l.state = "active"
            att_l.confirmed_offset = 262144
            it_l.checkpoint = "staged"
            it_l.state = "pending"
            j_l = s_l200.get(DriveAccountMigrationJobRow, job_id)
            j_l.state = "queued"

        zero_call_exec = _RealWorkerInProcessExecutor(tmp_path / "vm-lost200")
        res_l200 = dam.run_account_migration_job(
            repo,
            job_id,
            vault=vault,
            colab_provider_factory=provider.factory,
            colab_executor_factory=zero_call_exec.factory,
            colab_poll_interval=0.02,
            sleep=lambda _s: None,
        )
        assert res_l200["state"] == "awaiting_cutover"
        assert len(zero_call_exec.delivered_bundles) == 0
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 6. T10 + T11 HTTP End-to-End: Small-File Split, Tight VPS Disk & Bidirectional Channel Switch
# ---------------------------------------------------------------------------


def test_t10_t11_http_bidirectional_transport_switch_tight_disk_and_cutover(tmp_path: Path, monkeypatch):
    store, repo, vault = _setup_env(tmp_path, monkeypatch, real_colab=True, set_stage_env=True)
    monkeypatch.setattr(app_settings, "studio_password", "secret-pass-p3")
    monkeypatch.setattr(app_settings, "session_secret", "test-session-secret-mig-p3")
    monkeypatch.setattr(app_settings, "studio_api_token", "static-tok-p3")
    monkeypatch.setattr(app_settings, "oidc_enabled", False)
    monkeypatch.setattr(app_settings, "drive_encryption_reauth_max_age_seconds", 300)

    try:
        owner = "owner"
        _create_account(repo, "acct-a", "Source A", owner_id=owner)
        _create_account(repo, "acct-b", "Target B", owner_id=owner)
        repo.create(
            "files",
            owner,
            {"kind": "model_library_storage", "account_id": "acct-a"},
            record_id=hashlib.sha256(f"model-storage:{owner}".encode()).hexdigest(),
        )

        src_scope = VaultScope(owner, "acct-a", SUBDIR)
        dst_scope = VaultScope(owner, "acct-b", SUBDIR)
        src_kid, src_mk = _init_confirmed_active_key(store, vault, src_scope, enable_config=True)
        _dst_kid, _dst_mk = _init_confirmed_active_key(store, vault, dst_scope, enable_config=True)

        drive_a = MockDriveV3(permission_id="perm-http-a", user_email="a@example.com")
        drive_b = MockDriveV3(permission_id="perm-http-b", user_email="b@example.com")
        _install_physical_drive_router(monkeypatch, {"acct-a": drive_a, "acct-b": drive_b})
        _route_multi_drive_urllib(monkeypatch, {"acct-a": drive_a}, drive_b)

        lay_a = drive_a.seed_native_layout(owner, subdir=SUBDIR)
        _lay_b = drive_b.seed_native_layout(owner, subdir=SUBDIR)

        # 1) Reused unlinked model weight already identical on B -> target_origin == 'reused', effective_transport == 'none'
        reused_bytes = b"REUSED_LORA_WEIGHT_" * 64
        reused_sha = hashlib.sha256(reused_bytes).hexdigest()
        mod_dir_a = drive_a.ensure_path(["AI-Studio", owner, "models", "loras"])
        mod_dir_b = drive_b.ensure_path(["AI-Studio", owner, "models", "loras"])
        reused_fid_a = drive_a.put_file("shared_lora.safetensors", mod_dir_a, reused_bytes)
        drive_b.put_file("shared_lora.safetensors", mod_dir_b, reused_bytes)
        repo.create(
            "model_library",
            owner,
            {
                "display_name": "Shared LoRA",
                "filename": "shared_lora.safetensors",
                "model_type": "loras",
                "relative_path": "shared_lora.safetensors",
                "state": "ready",
                "drive_account_id": "acct-a",
                "drive_file_id": reused_fid_a,
                "size": len(reused_bytes),
                "sha256": reused_sha,
                "managed_file": True,
                "source": "upload",
            },
            record_id="model-reused-p3",
        )

        # 2) Small workflow (<= 1 MiB) -> effective_transport == 'local'
        enc_wf_dir = drive_a.ensure_path(["user", "_enc_workflows"], root=lay_a["native_subdir"])
        small_ct = drive_crypto.encrypt_bytes(
            b'{"nodes":[{"id":1}]}',
            mk=src_mk,
            cat="workflow",
            relpath="small_wf.json",
            mime="application/json",
        )
        drive_a.put_file(
            f"{uuid.uuid4()}.cgsenc",
            enc_wf_dir,
            small_ct,
            mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
            app_properties=drive_crypto.build_drive_app_properties("workflow", src_kid),
        )

        # 3) Four larger encrypted outputs (~1.5 MiB each, > 1 MiB threshold) -> effective_transport == 'colab_cpu'
        enc_out_dir = drive_a.ensure_path(["output", "_enc", "2026-12"], root=lay_a["native_subdir"])
        large_plains = [
            _make_png_bytes((10 * idx, 20 * idx, 30 * idx)) + (bytes([idx * 17]) * (1500 * 1024))
            for idx in range(1, 5)
        ]
        for idx, lp in enumerate(large_plains, start=1):
            ct_lp = drive_crypto.encrypt_bytes(
                lp,
                mk=src_mk,
                cat="output",
                relpath=f"2026-12/large_{idx}.png",
                mime="image/png",
            )
            drive_a.put_file(
                f"{uuid.uuid4()}.cgsenc",
                enc_out_dir,
                ct_lp,
                mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
                app_properties=drive_crypto.build_drive_app_properties("output", src_kid),
            )

        # Simulate tight 66 MiB VPS disk (data_dir), while simulated Colab VM disk (vm-http) has 50 GiB free!
        tight_free = {"bytes": 66 * 1024 * 1024}
        data_dir_resolved = app_settings.data_dir.resolve()

        def _scoped_disk_usage(p):
            probe = Path(p).resolve()
            if probe == data_dir_resolved or data_dir_resolved in probe.parents:
                return DiskUsage(total=100 * 1024 * 1024, used=34 * 1024 * 1024, free=tight_free["bytes"])
            return DiskUsage(total=60 * 1024**3, used=10 * 1024**3, free=50 * 1024**3)

        monkeypatch.setattr("shutil.disk_usage", _scoped_disk_usage)

        fastapi_app.state.store = store
        fastapi_app.state.repo = repo
        from app.common import get_store

        fastapi_app.dependency_overrides[get_store] = lambda: store
        try:
            fresh_token, _ = issue_studio_session(store)
            stale_reauth_token, _ = issue_studio_session(store, reauth_at=int(time.time()) - 3600)
            headers_fresh = {"Authorization": f"Bearer {fresh_token}"}
            headers_stale = {"Authorization": f"Bearer {stale_reauth_token}"}

            client = TestClient(fastapi_app)

            # A) Eligibility check
            r_elig = client.get("/api/drive/account-migration/eligibility", headers=headers_fresh)
            assert r_elig.status_code == 200
            assert r_elig.json()["data"]["capabilities"]["stage"] == "phase3"
            assert r_elig.json()["data"]["colab_cpu"]["available"] is True

            # B) Local preview on tight 66 MiB VPS disk BLOCKS with INSUFFICIENT_STAGING_DISK!
            r_prev_local_blocked = client.post(
                "/api/drive/account-migration/preview",
                headers=headers_fresh,
                json={
                    "source_account_id": "acct-a",
                    "target_account_id": "acct-b",
                    "options": {"encryption_mode": "reencrypt_all", "transport": "local"},
                },
            )
            assert r_prev_local_blocked.status_code == 200
            d_blocked = r_prev_local_blocked.json()["data"]
            assert d_blocked["can_proceed"] is False
            assert any(b["code"] == "INSUFFICIENT_STAGING_DISK" for b in d_blocked["blockers"])

            # C) Colab CPU preview with small_file_local_threshold_mb=1 SUCCEEDS on the same 66 MiB VPS disk!
            r_prev_colab = client.post(
                "/api/drive/account-migration/preview",
                headers=headers_fresh,
                json={
                    "source_account_id": "acct-a",
                    "target_account_id": "acct-b",
                    "options": {
                        "encryption_mode": "reencrypt_all",
                        "transport": "colab_cpu",
                        "small_file_local_threshold_mb": 1,
                    },
                },
            )
            assert r_prev_colab.status_code == 200
            d_colab = r_prev_colab.json()["data"]
            assert d_colab["can_proceed"] is True, d_colab["blockers"]
            assert d_colab["estimates"]["reused_files_count"] == 1
            assert d_colab["estimates"]["local_files_count"] == 1
            assert d_colab["estimates"]["colab_cpu_files_count"] == 4
            assert d_colab["estimates"]["estimated_readback_bytes"] > 0

            r_create = client.post(
                "/api/drive/account-migration/jobs",
                headers={**headers_fresh, "Idempotency-Key": "http-create-p3"},
                json={
                    "preview_id": d_colab["preview_id"],
                    "confirmed": True,
                    "confirm_colab_trust_boundary": True,
                },
            )
            assert r_create.status_code == 201, r_create.text
            job_id = r_create.json()["data"]["id"]

            # Execute first 3 items, then pause!
            provider = _SandboxColabProvider()
            executor = _RealWorkerInProcessExecutor(tmp_path / "vm-http")
            batch_res = dam.run_account_migration_job(
                repo,
                job_id,
                vault=vault,
                max_items=3,
                colab_provider_factory=provider.factory,
                colab_executor_factory=executor.factory,
                colab_poll_interval=0.02,
                sleep=lambda s: time.sleep(min(s, 0.002)),
            )
            assert batch_res["state"] == "queued", batch_res
            assert batch_res["progress"]["completed_items"] == 3
            assert batch_res["progress"]["failed_items"] == 0
            r_pause = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/pause",
                headers={**headers_fresh, "Idempotency-Key": "http-pause-1"},
                json={},
            )
            assert r_pause.status_code == 200
            assert "transport-preview" in r_pause.json()["data"]["available_actions"]

            # D) Transport-preview rejects encryption_mode mutation & scope expansion (§6.3)!
            r_tp_bad_enc = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/transport-preview",
                headers=headers_fresh,
                json={"transport": "local", "encryption_mode": "preserve"},
            )
            assert r_tp_bad_enc.status_code == 409
            assert r_tp_bad_enc.json()["error"]["code"] == "ENCRYPTION_MODE_IMMUTABLE"

            r_tp_bad_scope = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/transport-preview",
                headers=headers_fresh,
                json={"transport": "local", "include_scope": {"datasets": True}},
            )
            assert r_tp_bad_scope.status_code == 409
            assert r_tp_bad_scope.json()["error"]["code"] == "SCOPE_EXPANSION_FORBIDDEN"

            # E) Downgrade colab_cpu -> local on tight 66 MiB disk recalculates resources and BLOCKS!
            r_tp_down_tight = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/transport-preview",
                headers=headers_fresh,
                json={"transport": "local"},
            )
            assert r_tp_down_tight.status_code == 200
            assert r_tp_down_tight.json()["data"]["can_proceed"] is False
            assert any(b["code"] == "INSUFFICIENT_STAGING_DISK" for b in r_tp_down_tight.json()["data"]["blockers"])

            # Free VPS disk to 200 MiB -> downgrade colab_cpu -> local succeeds EVEN WITH STALE REAUTH!
            tight_free["bytes"] = 200 * 1024 * 1024
            r_tp_down_ok = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/transport-preview",
                headers=headers_stale,
                json={"transport": "local"},
            )
            assert r_tp_down_ok.status_code == 200
            d_down = r_tp_down_ok.json()["data"]
            assert d_down["can_proceed"] is True
            assert d_down["estimates"]["completed_files_skipped"] == 3
            assert d_down["estimates"]["remaining_files"] in {2, 3}

            r_res_down = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/resume",
                headers={**headers_stale, "Idempotency-Key": "http-res-down"},
                json={"transport_preview_id": d_down["preview_id"]},
            )
            assert r_res_down.status_code == 200
            assert r_res_down.json()["data"]["options"]["transport"] == "local"

            # Now pause and upgrade local -> colab_cpu: MUST require recent reauth AND confirm_colab_trust_boundary!
            client.post(
                f"/api/drive/account-migration/jobs/{job_id}/pause",
                headers={**headers_fresh, "Idempotency-Key": "http-pause-2"},
                json={},
            )
            r_tp_up = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/transport-preview",
                headers=headers_fresh,
                json={"transport": "colab_cpu", "small_file_local_threshold_mb": 1},
            )
            assert r_tp_up.status_code == 200
            d_up = r_tp_up.json()["data"]
            assert d_up["can_proceed"] is True
            assert d_up["trust_boundary"]["requires_explicit_consent"] is True

            # Without recent reauth -> 401/403 REAUTH_REQUIRED!
            r_up_no_reauth = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/resume",
                headers={**headers_stale, "Idempotency-Key": "http-res-up-noreauth"},
                json={"transport_preview_id": d_up["preview_id"], "confirm_colab_trust_boundary": True},
            )
            assert r_up_no_reauth.status_code in {401, 403}

            # With fresh reauth, omit confirm_colab_trust_boundary -> 422 COLAB_TRUST_BOUNDARY_CONFIRMATION_REQUIRED!
            r_up_no_consent = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/resume",
                headers={**headers_fresh, "Idempotency-Key": "http-res-up-noconsent"},
                json={"transport_preview_id": d_up["preview_id"], "confirm_colab_trust_boundary": False},
            )
            assert r_up_no_consent.status_code == 422
            assert r_up_no_consent.json()["error"]["code"] == "COLAB_TRUST_BOUNDARY_CONFIRMATION_REQUIRED"

            # With fresh reauth + confirm_colab_trust_boundary=True -> switches back to colab_cpu cleanly!
            r_up_ok = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/resume",
                headers={**headers_fresh, "Idempotency-Key": "http-res-up-ok"},
                json={"transport_preview_id": d_up["preview_id"], "confirm_colab_trust_boundary": True},
            )
            assert r_up_ok.status_code == 200
            assert r_up_ok.json()["data"]["options"]["transport"] == "colab_cpu"

            # Finish remaining items on colab_cpu (already verified 3 items are NOT re-uploaded!)
            expected_colab_rem = d_up["estimates"]["colab_cpu_remaining_files"]
            assert expected_colab_rem >= 1
            prev_stage1_count = sum(1 for b in executor.delivered_bundles if b.action == "stage_item")
            fin_copy = dam.run_account_migration_job(
                repo,
                job_id,
                vault=vault,
                colab_provider_factory=provider.factory,
                colab_executor_factory=executor.factory,
                colab_poll_interval=0.02,
                sleep=lambda s: time.sleep(min(s, 0.002)),
            )
            assert fin_copy["state"] == "awaiting_cutover"
            new_stage1_count = sum(1 for b in executor.delivered_bundles if b.action == "stage_item")
            assert new_stage1_count - prev_stage1_count == expected_colab_rem  # Only remaining colab items ran!
            assert fin_copy["progress"]["staging_reconciled"] is True
            assert fin_copy["progress"]["staging_files_remaining"] == 0
            assert fin_copy["progress"]["peak_rss_bytes"] > 0

            # Complete full cutover -> validate -> accept!
            r_cprev = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/cutover-preview",
                headers=headers_fresh,
                json={},
            )
            assert r_cprev.status_code == 200
            cprev_id = r_cprev.json()["data"]["preview_id"]
            assert cprev_id

            r_cut = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/cutover",
                headers={**headers_fresh, "Idempotency-Key": "http-cutover-p3"},
                json={"preview_id": cprev_id, "confirmed": True},
            )
            assert r_cut.status_code == 200, r_cut.text
            assert r_cut.json()["data"]["state"] == "validating"

            r_val = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/validate",
                headers=headers_fresh,
                json={},
                # note: validate also accepts optional Idempotency-Key
            )
            assert r_val.status_code == 200
            assert r_val.json()["data"]["validation"]["passed"] is True

            r_acc = client.post(
                f"/api/drive/account-migration/jobs/{job_id}/accept",
                headers={**headers_fresh, "Idempotency-Key": "http-accept-p3"},
                json={},
            )
            assert r_acc.status_code == 200
            assert r_acc.json()["data"]["state"] == "completed"
        finally:
            fastapi_app.dependency_overrides.clear()
    finally:
        store.engine.dispose()
