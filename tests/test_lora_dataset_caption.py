"""Stage 1.3 tests for Colab batch dataset captioning (`dataset_caption`).

Covers:
- Anima-dual formatting, single caption formatting, and tail_log redaction
- Compute preview recommendations & strict POOL_TRAINING exclusion
- Dual-channel download credentials (public HMAC signed zero-disk streaming + immediate revocation;
  intranet short-lived token + >45m refresh without Refresh Token)
- Strict drain order (acked_seq == final_seq -> process_exited && input_cleaned -> release/return)
- Idempotent duplicate replay & control-plane restart recovery
- Concurrent manual & batch-caption-edit optimistic-lock conflicts + resolve-conflicts secondary lock (409)
- Four-state resume (completed skipped, conflict held, failed optional, unacked re-run)
- Native borrow mutex fence zero-breakage & delayed-exit cleanup_pending holding fence
- Remote VM caption_probe / pending_results.jsonl ack pruning & drive_token.secret cleanup
- Idempotency-Key, owner isolation, and CCU session kind
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import time
from pathlib import Path

import pytest
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu import ccu, reverse_borrow, reverse_vm
from app.gpu.caption_batch_worker import (
    format_anima_dual_caption,
    format_single_caption,
    redact_log_line,
)
from app.gpu.caption_service import (
    is_public_site_url,
    sign_caption_download_url,
    verify_caption_download_sig,
)
from app.gpu.compute import GpuConfig
from app.gpu.compute import MockColabProvider as MockProvider
from app.gpu.compute import MockGPUExecutor as MockExecutor
from app.gpu.drive import DriveStorage
from app.gpu.instances import POOL_NATIVE, POOL_TRAINING
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.gpu.train_repository import TrainRepository
from app.main import app
from fastapi.testclient import TestClient
from PIL import Image

from tests.studio_auth import issue_test_studio_session


def _make_png(color: tuple[int, int, int] = (90, 140, 210), size: tuple[int, int] = (512, 512)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeDriveMem:
    """Minimal in-memory Drive mock for dataset upload + signed streaming tests."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.counter = 0

    def next_id(self, prefix: str = "drv") -> str:
        self.counter += 1
        return f"{prefix}_{self.counter:016d}"

    def install(self, monkeypatch) -> None:
        fake = self

        def _fake_folder(self_drv, name: str, parent: str) -> str:
            return f"fld_{hashlib.sha256(f'{parent}:{name}'.encode()).hexdigest()[:16]}"

        def _fake_upload(self_drv, name: str, parent: str, payload: bytes, mime: str, **_kw):
            fid = fake.next_id("img")
            fake.files[fid] = bytes(payload)
            return {"id": fid, "size": str(len(payload)), "mimeType": mime}

        def _fake_delete(self_drv, file_id: str) -> bool:
            fake.files.pop(file_id, None)
            return True

        def _fake_download_bytes(self_drv, file_id: str, *, max_bytes: int = 128 * 1024 * 1024) -> bytes:
            return fake.files[file_id]

        def _fake_access_token(self_drv, *, failed_token=None):
            return "ya29.mock_short_lived_drive_token_1234567890"

        monkeypatch.setattr(DriveStorage, "_folder", _fake_folder)
        monkeypatch.setattr(DriveStorage, "_root_folder", lambda self_drv: "fld_root_000000000001")
        monkeypatch.setattr(DriveStorage, "upload_file_bytes", _fake_upload)
        monkeypatch.setattr(DriveStorage, "delete_file", _fake_delete)
        monkeypatch.setattr(DriveStorage, "download_file_bytes", _fake_download_bytes)
        monkeypatch.setattr(DriveStorage, "_access_token", _fake_access_token)


def _setup_env(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "studio.db"
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "database_url", f"sqlite:///{db_path}")
    monkeypatch.setattr(settings, "data_dir", data_dir)
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    monkeypatch.setattr(settings, "studio_password", "secret-pass")
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-caption-1234567890")
    monkeypatch.setattr(settings, "site_url", "http://localhost:8788")
    monkeypatch.setenv("GPU_REAL_ENABLED", "0")

    store = Store(f"sqlite:///{db_path}")
    app.state.store = store
    repo = Repository(store)
    app.state.repo = repo

    owner = "user-caption-1"
    token = issue_test_studio_session(store, owner, "admin")
    headers = {"Authorization": f"Bearer {token}"}
    client = TestClient(app)

    repo.create(
        "accounts",
        owner,
        {
            "alias": "storage-main",
            "enabled": True,
            "archived": False,
            "drive": {"connected": True, "email": "storage@example.com"},
            "colab": {"connected": True, "email": "storage@example.com"},
        },
        record_id="acct_storage_1",
    )
    fake_drive = _FakeDriveMem()
    return store, repo, client, headers, owner, fake_drive


def _create_dataset_with_images(client: TestClient, headers: dict[str, str], count: int = 4, *, trigger: str = "artist_alpha") -> tuple[str, list[dict]]:
    res = client.post(
        "/api/gpu/train/datasets",
        headers=headers,
        json={"name": "测试打标集", "target_arch": "anima", "concept_type": "style", "trigger_word": trigger},
    )
    assert res.status_code == 200, res.text
    ds_id = res.json()["data"]["id"]

    files = [
        ("files", (f"img_{i:02d}.png", _make_png(color=(20 + i * 25, 80 + i * 10, 160)), "image/png"))
        for i in range(count)
    ]
    up = client.post(
        f"/api/gpu/train/datasets/{ds_id}/import/files",
        headers=headers,
        files=files,
        data={"inherit_prompt": "false"},
    )
    assert up.status_code == 200, up.text
    items = up.json()["data"]["items"]
    assert len(items) == count
    return ds_id, items


def _make_scheduler(store: Store, *, executor: MockExecutor | None = None, provider: MockProvider | None = None, clock=None):
    ex = executor or MockExecutor(polls_before_complete=0)
    pr = provider or MockProvider()
    cfg = GpuConfig(enabled=True, real_enabled=False, unit_rate=0.05)
    sched = Scheduler(
        store,
        provider_factory=lambda _job: pr,
        executor_factory=lambda _job: ex,
        config=cfg,
        clock=clock or time.time,
    )
    return sched, ex, pr


def _tick_until_terminal(sched: Scheduler, repo: Repository, owner: str, job_id: str, *, max_ticks: int = 30):
    job = repo.get("jobs", job_id, owner)
    for _ in range(max_ticks):
        if job and job.get("state") in {"completed", "failed", "cancelled"}:
            return job
        sched.tick()
        job = repo.get("jobs", job_id, owner)
    return job


# ── 1. Formatting & Log Redaction ─────────────────────────────────────────────


def test_anima_dual_and_single_formatting_and_log_redaction():
    assert (
        format_anima_dual_caption("artist_alpha", "1girl, solo, blue eyes", "A portrait in soft sunlight.")
        == "artist_alpha, 1girl, solo, blue eyes. A portrait in soft sunlight."
    )
    # Deduplicate trigger if already present in WD14 tags
    assert (
        format_anima_dual_caption("1girl", "1girl, solo", "Standing outdoors.")
        == "1girl, solo. Standing outdoors."
    )
    # Empty trigger omits prefix cleanly
    assert (
        format_anima_dual_caption("", "1girl, solo", "Standing outdoors.")
        == "1girl, solo. Standing outdoors."
    )
    assert format_single_caption("artist_alpha", "1girl, solo", prepend_trigger=True) == "artist_alpha, 1girl, solo"
    assert format_single_caption("artist_alpha", "artist_alpha, 1girl", prepend_trigger=True) == "artist_alpha, 1girl"

    dirty = "GET https://studio.example.com/api/dl/1?exp=123&sig=secretval Authorization: Bearer ya29.abc token=xyz"
    clean = redact_log_line(dirty)
    assert "secretval" not in clean
    assert "ya29.abc" not in clean
    assert "xyz" not in clean
    assert "?[redacted]" in clean


# ── 2. Preview Recommendations & Strict POOL_TRAINING Exclusion ───────────────


def test_caption_preview_recommendations_and_pool_training_exclusion(tmp_path, monkeypatch):
    store, repo, client, headers, owner, _ = _setup_env(tmp_path, monkeypatch)
    ds_id, _ = _create_dataset_with_images(client, headers, count=4)

    now = time.time()
    # Seed 1: idle NATIVE T4 instance + lease
    repo.create(
        "leases",
        owner,
        {
            "state": "idle",
            "provider": "mock",
            "account_id": "acct_storage_1",
            "instance_id": "inst_native_t4",
            "native_comfy": True,
            "native_ready": True,
            "handle": {"runtime_name": "rt-native-t4"},
            "deadline_epoch": now + 3600,
            "mock_native_queue_state": "idle",
        },
        record_id="lease_native_t4",
    )
    repo.create(
        "instances",
        owner,
        {
            "state": "retained_idle",
            "provider": "mock",
            "instance_pool": POOL_NATIVE,
            "native_comfy": True,
            "account_id": "acct_storage_1",
            "lease_id": "lease_native_t4",
            "instance_label": "Native-T4",
            "runtime_spec_reported": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            "idle_deadline_at": now + 3600,
        },
        record_id="inst_native_t4",
    )

    # Seed 2: idle POOL_TRAINING T4 instance (MUST NEVER be selectable or returned!)
    repo.create(
        "leases",
        owner,
        {
            "state": "idle",
            "provider": "mock",
            "account_id": "acct_storage_1",
            "instance_id": "inst_training_t4",
            "handle": {"runtime_name": "rt-training-t4"},
            "deadline_epoch": now + 3600,
        },
        record_id="lease_training_t4",
    )
    repo.create(
        "instances",
        owner,
        {
            "state": "retained_idle",
            "provider": "mock",
            "instance_pool": POOL_TRAINING,
            "account_id": "acct_storage_1",
            "lease_id": "lease_training_t4",
            "instance_label": "Training-T4-Exclusive",
            "runtime_spec_reported": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            "idle_deadline_at": now + 3600,
        },
        record_id="inst_training_t4",
    )

    # WD14 preview -> recommends create_new CPU (save) and excludes POOL_TRAINING
    p_wd14 = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/preview",
        headers=headers,
        json={"engine": "wd14-swinv2-v3", "provider": "mock"},
    )
    assert p_wd14.status_code == 200, p_wd14.text
    d_wd14 = p_wd14.json()["data"]
    assert d_wd14["recommendation"]["target_mode"] == "create_new"
    assert d_wd14["create_new"]["effective_spec"]["variant"] == "VARIANT_CPU"
    assert d_wd14["create_new"]["lifecycle"] == "save"
    reusable_ids = [r["target_instance_id"] for r in d_wd14["reusable_instances"]]
    assert "inst_native_t4" in reusable_ids
    assert "inst_training_t4" not in reusable_ids

    # VLM preview with 4 images (<= 80) & idle T4 native -> recommends borrowing native T4
    p_vlm = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/preview",
        headers=headers,
        json={"engine": "qwen3-vl-8b-instruct-q4", "provider": "mock"},
    )
    assert p_vlm.status_code == 200, p_vlm.text
    d_vlm = p_vlm.json()["data"]
    assert d_vlm["recommendation"]["target_mode"] == "reuse_instance"
    assert d_vlm["recommendation"]["target_instance_id"] == "inst_native_t4"
    assert "inst_training_t4" not in [r["target_instance_id"] for r in d_vlm["reusable_instances"]]

    # VLM preview when target_count > lora_caption_max_borrow_images -> recommends create_new T4
    monkeypatch.setattr(settings, "lora_caption_max_borrow_images", 2)
    p_vlm_many = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/preview",
        headers=headers,
        json={"engine": "anima-dual", "provider": "mock"},
    )
    assert p_vlm_many.status_code == 200
    assert p_vlm_many.json()["data"]["recommendation"]["target_mode"] == "create_new"

    # Explicit attempt to submit targeting POOL_TRAINING instance -> 409 CAPTION_INSTANCE_POOL_FORBIDDEN
    bad = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/jobs",
        headers={**headers, "Idempotency-Key": "forbid-training-pool-1"},
        json={
            "engine": "qwen3-vl-8b-instruct-q4",
            "provider": "mock",
            "target_mode": "reuse_instance",
            "target_instance_id": "inst_training_t4",
        },
    )
    assert bad.status_code == 409
    assert bad.json()["error"]["code"] == "CAPTION_INSTANCE_POOL_FORBIDDEN"


# ── 3. Dual-Channel Download Credentials & Immediate Revocation ──────────────


def test_dual_channel_download_signed_url_and_revocation(tmp_path, monkeypatch):
    store, repo, client, headers, owner, fake_drive = _setup_env(tmp_path, monkeypatch)
    assert is_public_site_url("http://localhost:8788") is False
    assert is_public_site_url("http://192.168.1.50:8788") is False
    assert is_public_site_url("https://studio.example.com") is True

    monkeypatch.setattr(settings, "site_url", "https://studio.example.com")
    ds_id, items = _create_dataset_with_images(client, headers, count=2)
    target_fid = items[0]["drive_file_id"]
    raw_expected = _make_png(color=(11, 22, 33))
    fake_drive.files[target_fid] = raw_expected

    # Create a running dataset_caption job allowing target_fid
    job_id = "job-signed-dl-001"
    repo.create(
        "jobs",
        owner,
        {
            "job_kind": "dataset_caption",
            "state": "running",
            "drive_account_id": "acct_storage_1",
            "caption_allowed_file_ids": [target_fid],
        },
        record_id=job_id,
    )
    signed = sign_caption_download_url(job_id, target_fid, ttl_seconds=600)
    path_and_qs = signed.split("https://studio.example.com", 1)[1]

    # Mock open_drive_readonly_stream to return zero-disk chunks supporting Range

    def _fake_stream(st, own_id, drv_acc, fid, *, range_header=None):
        data = fake_drive.files[fid]
        if range_header and range_header.startswith("bytes="):
            start_s, end_s = range_header.removeprefix("bytes=").split("-", 1)
            start = int(start_s)
            end = int(end_s) if end_s else len(data) - 1
            part = data[start : end + 1]
            return 206, {"Content-Type": "image/png", "Content-Range": f"bytes {start}-{end}/{len(data)}", "Content-Length": str(len(part))}, iter([part])
        return 200, {"Content-Type": "image/png", "Content-Length": str(len(data))}, iter([data[:64], data[64:]])

    monkeypatch.setattr("app.train_routes.open_drive_readonly_stream", _fake_stream)

    # Full GET succeeds without browser cookies (HMAC-authenticated)
    r_full = client.get(path_and_qs)
    assert r_full.status_code == 200, r_full.text
    assert r_full.content == raw_expected

    # Range GET succeeds (206 Partial Content)
    r_range = client.get(path_and_qs, headers={"Range": "bytes=0-15"})
    assert r_range.status_code == 206
    assert r_range.content == raw_expected[:16]

    # Tampered signature rejected
    r_bad_sig = client.get(path_and_qs[:-4] + "0000")
    assert r_bad_sig.status_code == 403

    # File outside job's allowed_file_ids rejected even with valid signature
    other_fid = items[1]["drive_file_id"]
    other_url = sign_caption_download_url(job_id, other_fid).split("https://studio.example.com", 1)[1]
    assert client.get(other_url).status_code == 403

    # Revocation: once job transitions to completed, signed URL immediately returns 403 CAPTION_DOWNLOAD_REVOKED
    repo.update("jobs", job_id, {"state": "completed"}, owner)
    with store.db_lock(), store.Session() as sess:
        from app.gpu.repository import GpuJobRow
        jrow = sess.get(GpuJobRow, job_id)
        jrow.state = "completed"
        sess.commit()
    r_revoked = client.get(path_and_qs)
    assert r_revoked.status_code == 403
    assert r_revoked.json()["error"]["code"] == "CAPTION_DOWNLOAD_REVOKED"
    assert verify_caption_download_sig(job_id, target_fid, int(time.time()) - 10, "deadbeef") is False


# ── 4. Strict Drain Order & Idempotent Duplicate Replay ──────────────────────


def test_strict_drain_order_and_idempotent_duplicate_replay(tmp_path, monkeypatch):
    store, repo, client, headers, owner, _ = _setup_env(tmp_path, monkeypatch)
    ds_id, items = _create_dataset_with_images(client, headers, count=5, trigger="artist_alpha")

    sub = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/jobs",
        headers={**headers, "Idempotency-Key": "strict-drain-1"},
        json={"engine": "anima-dual", "provider": "mock", "target_mode": "create_new"},
    )
    assert sub.status_code == 202, sub.text
    run_id = sub.json()["data"]["id"]
    job_id = sub.json()["data"]["job_id"]

    ex = MockExecutor(polls_before_complete=0)
    ex.caption_batch_step = 2  # produces 2, 4, 5 across polls
    ex.caption_exit_delay_polls = 2  # holds process_exited=False for 2 drain polls after finish
    sched, _, _ = _make_scheduler(store, executor=ex)

    # Tick through queued -> validating -> waiting -> allocating -> preparing -> loading -> running
    for _ in range(8):
        sched.tick()
        j = repo.get("jobs", job_id, owner)
        if j["state"] == "running":
            break
    assert repo.get("jobs", job_id, owner)["state"] == "running"

    # Poll 1: produces 2/5 -> acked_seq=2, still running
    sched.tick()
    run1 = client.get(f"/api/gpu/train/caption/runs/{run_id}", headers=headers).json()["data"]
    assert run1["acked_seq"] == 2
    assert run1["state"] == "running"

    # Poll 2: produces 4/5 -> acked_seq=4, still running
    sched.tick()
    run2 = client.get(f"/api/gpu/train/caption/runs/{run_id}", headers=headers).json()["data"]
    assert run2["acked_seq"] == 4
    assert run2["state"] == "running"

    # Poll 3: produces 5/5 (final_seq=5), acked_seq becomes 5, sends finish=True,
    # BUT exit_delay_polls > 0 so process_exited is STILL False -> MUST NOT finish or release VM yet!
    sched.tick()
    run3 = client.get(f"/api/gpu/train/caption/runs/{run_id}", headers=headers).json()["data"]
    job3 = repo.get("jobs", job_id, owner)
    assert run3["acked_seq"] == 5
    assert run3["final_seq"] == 5
    assert job3["state"] == "running"
    assert job3["stage"] == "caption_draining"

    # Advance remaining drain polls until process_exited && input_cleaned confirmed -> completed & VM released!
    final_job = _tick_until_terminal(sched, repo, owner, job_id)
    assert final_job["state"] == "completed"
    assert final_job.get("caption_execution_exited") is True

    final_run = client.get(f"/api/gpu/train/caption/runs/{run_id}", headers=headers).json()["data"]
    assert final_run["state"] == "completed"
    assert final_run["completed_count"] == 5
    assert final_run["conflict_count"] == 0

    # Verify anima-dual format and raw wd14_tags / vlm_caption persisted
    detail = client.get(f"/api/gpu/train/datasets/{ds_id}", headers=headers).json()["data"]
    assert detail["dataset"]["captioned_count"] == 5
    first_item = detail["items"][0]
    assert first_item["caption"].startswith("artist_alpha, 1girl, solo, ")
    assert ". A detailed illustration" in first_item["caption"]
    assert isinstance(first_item["wd14_tags"], list) and len(first_item["wd14_tags"]) >= 2
    assert "A detailed illustration" in first_item["vlm_caption"]

    # Idempotent duplicate replay test: re-applying seq 1..5 MUST NOT double-increment versions
    versions_before = {it["id"]: it["version"] for it in detail["items"]}
    train_repo = TrainRepository(store)
    replay = train_repo.apply_caption_results_batch_atomic(
        owner,
        run_id,
        [{"seq": i + 1, "item_id": items[i]["id"], "caption": "DUPLICATE OVERWRITE", "error": None} for i in range(5)],
    )
    assert replay["applied_count"] == 0
    assert replay["conflict_count"] == 0
    detail_after = client.get(f"/api/gpu/train/datasets/{ds_id}", headers=headers).json()["data"]
    assert {it["id"]: it["version"] for it in detail_after["items"]} == versions_before


# ── 5. Control-Plane Restart Recovery ────────────────────────────────────────


def test_control_plane_restart_recovery_mid_caption_run(tmp_path, monkeypatch):
    store, repo, client, headers, owner, _ = _setup_env(tmp_path, monkeypatch)
    ds_id, _ = _create_dataset_with_images(client, headers, count=5)

    sub = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/jobs",
        headers={**headers, "Idempotency-Key": "restart-recovery-1"},
        json={"engine": "wd14-swinv2-v3", "provider": "mock", "target_mode": "create_new"},
    )
    run_id = sub.json()["data"]["id"]
    job_id = sub.json()["data"]["job_id"]

    ex = MockExecutor(polls_before_complete=0)
    ex.caption_batch_step = 2
    pr = MockProvider()
    sched1, _, _ = _make_scheduler(store, executor=ex, provider=pr)

    # Advance until acked_seq == 2
    for _ in range(12):
        sched1.tick()
        r = client.get(f"/api/gpu/train/caption/runs/{run_id}", headers=headers).json()["data"]
        if r["acked_seq"] >= 2:
            break
    assert r["acked_seq"] == 2

    # Simulate control-plane restart: brand new Scheduler sharing the same DB & remote executor
    sched2, _, _ = _make_scheduler(store, executor=ex, provider=pr)
    final_job = _tick_until_terminal(sched2, repo, owner, job_id)
    assert final_job["state"] == "completed"

    final_run = client.get(f"/api/gpu/train/caption/runs/{run_id}", headers=headers).json()["data"]
    assert final_run["state"] == "completed"
    assert final_run["acked_seq"] == 5
    assert final_run["completed_count"] == 5


# ── 6. Concurrent Manual & Batch Edits + Secondary Optimistic Lock ───────────


def test_concurrent_manual_and_batch_edit_conflicts_and_secondary_optimistic_lock(tmp_path, monkeypatch):
    store, repo, client, headers, owner, _ = _setup_env(tmp_path, monkeypatch)
    ds_id, items = _create_dataset_with_images(client, headers, count=4, trigger="artist_alpha")
    item_manual = items[0]
    item_batch = items[1]

    # Submit caption job (snapshots expected_version=1 for all 4 items)
    sub = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/jobs",
        headers={**headers, "Idempotency-Key": "conflict-lock-1"},
        json={"engine": "qwen3-vl-8b-instruct-q4", "provider": "mock", "target_mode": "create_new"},
    )
    assert sub.status_code == 202
    run_id = sub.json()["data"]["id"]
    job_id = sub.json()["data"]["job_id"]

    # While job is queued/running:
    # (a) User manually edits item_manual -> version 1 -> 2
    r_man = client.patch(
        f"/api/gpu/train/datasets/{ds_id}/items/{item_manual['id']}",
        headers=headers,
        json={"expected_version": 1, "caption": "my hand-crafted caption v2"},
    )
    assert r_man.status_code == 200
    assert r_man.json()["data"]["version"] == 2

    # (b) User runs batch-caption-edit on item_batch -> version 1 -> 2
    r_bat = client.post(
        f"/api/gpu/train/datasets/{ds_id}/items/batch-caption-edit",
        headers=headers,
        json={"action": "prepend_trigger", "item_ids": [item_batch["id"]], "trigger_word": "artist_alpha"},
    )
    assert r_bat.status_code == 200
    assert r_bat.json()["data"]["updated_count"] == 1

    # Run caption job to completion
    sched, _, _ = _make_scheduler(store)
    final_job = _tick_until_terminal(sched, repo, owner, job_id)
    assert final_job["state"] == "completed"

    run_doc = client.get(f"/api/gpu/train/caption/runs/{run_id}", headers=headers).json()["data"]
    assert run_doc["completed_count"] == 2
    assert run_doc["conflict_count"] == 2
    conflict_by_id = {c["item_id"]: c for c in run_doc["conflict_items"]}
    assert set(conflict_by_id.keys()) == {item_manual["id"], item_batch["id"]}
    assert conflict_by_id[item_manual["id"]]["conflict_version"] == 2
    assert conflict_by_id[item_manual["id"]]["current_caption"] == "my hand-crafted caption v2"

    # Secondary optimistic lock test: user edits item_manual AGAIN (version 2 -> 3) BEFORE resolving conflict!
    r_man2 = client.patch(
        f"/api/gpu/train/datasets/{ds_id}/items/{item_manual['id']}",
        headers=headers,
        json={"expected_version": 2, "caption": "my newer manual caption v3"},
    )
    assert r_man2.status_code == 200
    assert r_man2.json()["data"]["version"] == 3

    # Attempting accept_new with stale expected_version=2 MUST return 409 VERSION_CONFLICT!
    r_stale = client.post(
        f"/api/gpu/train/caption/runs/{run_id}/resolve-conflicts",
        headers=headers,
        json={
            "resolutions": [
                {"item_id": item_manual["id"], "decision": "accept_new", "expected_version": 2},
            ]
        },
    )
    assert r_stale.status_code == 409
    assert r_stale.json()["error"]["code"] == "VERSION_CONFLICT"
    assert r_stale.json()["error"]["detail"]["current_version"] == 3

    # Refresh run -> live_version is 3 and stale_since_conflict is True
    refreshed = client.get(f"/api/gpu/train/caption/runs/{run_id}", headers=headers).json()["data"]
    ref_map = {c["item_id"]: c for c in refreshed["conflict_items"]}
    assert ref_map[item_manual["id"]]["live_version"] == 3
    assert ref_map[item_manual["id"]]["stale_since_conflict"] is True

    # Resolving with fresh expected_version=3 + keep_manual on item_batch succeeds atomically
    r_ok = client.post(
        f"/api/gpu/train/caption/runs/{run_id}/resolve-conflicts",
        headers=headers,
        json={
            "resolutions": [
                {"item_id": item_manual["id"], "decision": "accept_new", "expected_version": 3},
                {"item_id": item_batch["id"], "decision": "keep_manual"},
            ]
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    resolved_data = r_ok.json()["data"]
    assert resolved_data["accepted_count"] == 1
    assert resolved_data["kept_count"] == 1
    assert resolved_data["conflict_count"] == 0

    # Verify DB state: item_manual got new caption (v4), item_batch preserved manual/batch caption (v2)
    train_repo = TrainRepository(store)
    it1 = train_repo.get_item(owner, ds_id, item_manual["id"])
    it2 = train_repo.get_item(owner, ds_id, item_batch["id"])
    assert it1["version"] == 4
    assert "Mock VLM caption" in it1["caption"]
    assert it2["version"] == 2
    assert it2["caption"] == "artist_alpha"


# ── 7. Four-State Resume After Partial Interruption ──────────────────────────


def test_four_state_resume_after_partial_interruption(tmp_path, monkeypatch):
    store, repo, client, headers, owner, _ = _setup_env(tmp_path, monkeypatch)
    ds_id, items = _create_dataset_with_images(client, headers, count=5)

    sub = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/jobs",
        headers={**headers, "Idempotency-Key": "partial-resume-1"},
        json={"engine": "wd14-swinv2-v3", "provider": "mock", "target_mode": "create_new"},
    )
    run_id = sub.json()["data"]["id"]
    job_id = sub.json()["data"]["job_id"]
    seq1_item_id = sub.json()["data"]["target_items"][0]["item_id"]

    # Manually edit seq=1 item so seq=1 becomes conflict; simulate seq=3 item error; crash after seq=3!
    client.patch(
        f"/api/gpu/train/datasets/{ds_id}/items/{seq1_item_id}",
        headers=headers,
        json={"expected_version": 1, "caption": "edited before crash"},
    )

    ex = MockExecutor(polls_before_complete=0)
    ex.caption_batch_step = 3
    ex.caption_fail_after_seq = 3
    orig_start = ex.start_caption

    def _inject_item3_error(handle, job, execution_id, payload, *, secrets=None):
        res = orig_start(handle, job, execution_id, payload, secrets=secrets)
        ex._executions[execution_id]["caption"]["all_results"][2]["error"] = "mock_decode_error"
        ex._executions[execution_id]["caption"]["all_results"][2]["caption"] = None
        return res

    ex.start_caption = _inject_item3_error  # type: ignore[method-assign]
    sched, _, _ = _make_scheduler(store, executor=ex)
    final_job = _tick_until_terminal(sched, repo, owner, job_id)
    assert final_job["state"] == "failed"

    run_doc = client.get(f"/api/gpu/train/caption/runs/{run_id}", headers=headers).json()["data"]
    assert run_doc["state"] == "partial_interrupted"
    assert run_doc["can_resume"] is True
    assert run_doc["completed_count"] == 1  # seq 2
    assert run_doc["conflict_count"] == 1   # seq 1
    assert run_doc["failed_count"] == 1     # seq 3
    assert run_doc["unacked_count"] == 2    # seq 4, 5

    # Preview resume without retry_failed -> ONLY 2 unacked items (conflict held, completed skipped, failed skipped)
    p1 = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/preview",
        headers=headers,
        json={"engine": "wd14-swinv2-v3", "provider": "mock", "resume_from_run_id": run_id, "retry_failed": False},
    ).json()["data"]
    assert p1["target_summary"]["target_count"] == 2
    assert p1["target_summary"]["held_conflict_count"] == 1
    assert p1["target_summary"]["skipped_completed_count"] == 1

    # Preview resume WITH retry_failed -> 3 items (1 failed + 2 unacked), conflict STILL held!
    p2 = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/preview",
        headers=headers,
        json={"engine": "wd14-swinv2-v3", "provider": "mock", "resume_from_run_id": run_id, "retry_failed": True},
    ).json()["data"]
    assert p2["target_summary"]["target_count"] == 3
    assert p2["target_summary"]["requeued_failed_count"] == 1
    assert p2["target_summary"]["held_conflict_count"] == 1


# ── 8. Native Borrow Mutex Fence Zero-Breakage & Cancel Cleanup ──────────────


def test_reverse_borrow_native_mutex_fence_zero_breakage_and_cancel_cleanup(tmp_path, monkeypatch):
    store, repo, client, headers, owner, _ = _setup_env(tmp_path, monkeypatch)
    ds_id, _ = _create_dataset_with_images(client, headers, count=4)

    now_box = [time.time()]
    clock = lambda: now_box[0]  # noqa: E731

    repo.create(
        "leases",
        owner,
        {
            "state": "idle",
            "provider": "mock",
            "account_id": "acct_storage_1",
            "instance_id": "inst_native_borrow_1",
            "native_comfy": True,
            "native_ready": True,
            "handle": {"runtime_name": "rt-native-borrow-1"},
            "deadline_epoch": now_box[0] + 7200,
            "mock_native_queue_state": "idle",
        },
        record_id="lease_native_borrow_1",
    )
    repo.create(
        "instances",
        owner,
        {
            "state": "retained_idle",
            "provider": "mock",
            "instance_pool": POOL_NATIVE,
            "native_comfy": True,
            "account_id": "acct_storage_1",
            "lease_id": "lease_native_borrow_1",
            "instance_label": "Native-Borrow-T4",
            "runtime_spec_reported": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            "idle_deadline_at": now_box[0] + 7200,
        },
        record_id="inst_native_borrow_1",
    )

    sub = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/jobs",
        headers={**headers, "Idempotency-Key": "borrow-fence-1"},
        json={
            "engine": "qwen3-vl-8b-instruct-q4",
            "provider": "mock",
            "target_mode": "reuse_instance",
            "target_instance_id": "inst_native_borrow_1",
        },
    )
    assert sub.status_code == 202, sub.text
    job_id = sub.json()["data"]["job_id"]
    run_id = sub.json()["data"]["id"]

    # Immediately verify reverse_borrow fence is held and blocks concurrent native writes
    lease = repo.get("leases", "lease_native_borrow_1", owner)
    inst = repo.get("instances", "inst_native_borrow_1", owner)
    assert reverse_borrow.borrowed(lease, inst) == job_id
    with pytest.raises(APIError) as exc_info:
        reverse_borrow.guard(lease, inst)
    assert exc_info.value.code == "NATIVE_BORROWED_FOR_REVERSE"

    ex = MockExecutor(polls_before_complete=0)
    ex.caption_batch_step = 1
    ex.caption_cancel_block_once = True  # simulate llama-server still exiting on first cancel check!
    sched, _, _ = _make_scheduler(store, executor=ex, clock=clock)

    # Advance to running and process 1 item
    for _ in range(10):
        sched.tick()
        if repo.get("jobs", job_id, owner)["state"] == "running":
            break
    sched.tick()  # seq 1 committed

    # User cancels job
    c_res = client.post(f"/api/gpu/train/caption/jobs/{job_id}/cancel", headers=headers)
    assert c_res.status_code == 200

    # Tick once -> enters cleaning_up -> cancel_caption_execution returns process_exited=False ->
    # MUST hold cleanup_pending and MUST NOT release reverse_borrow fence yet!
    sched.tick()
    j_pending = repo.get("jobs", job_id, owner)
    assert j_pending["state"] == "cleanup_pending"
    lease_mid = repo.get("leases", "lease_native_borrow_1", owner)
    assert reverse_borrow.borrowed(lease_mid) == job_id

    # Advance clock past cleanup_next_epoch (+12s) and tick -> now exit & cleanup confirmed -> fence released!
    now_box[0] += 12.0
    sched.tick()
    j_done = repo.get("jobs", job_id, owner)
    assert j_done["state"] == "cancelled"
    lease_after = repo.get("leases", "lease_native_borrow_1", owner)
    inst_after = repo.get("instances", "inst_native_borrow_1", owner)
    assert reverse_borrow.borrowed(lease_after, inst_after) is None
    assert inst_after["instance_pool"] == POOL_NATIVE
    assert inst_after["state"] == "retained_idle"

    # Already-acked seq 1 was preserved!
    run_after = client.get(f"/api/gpu/train/caption/runs/{run_id}", headers=headers).json()["data"]
    assert run_after["state"] == "cancelled"
    assert run_after["completed_count"] >= 1


# ── 9. Remote VM pending_results.jsonl Ack Pruning & Secret Cleanup ──────────


def test_caption_vm_pending_jsonl_ack_pruning_and_token_secret_cleanup(tmp_path):
    root = tmp_path / "exec_001"
    root.mkdir(mode=0o700)
    (root / "marker.json").write_text(json.dumps({"execution_id": root.name, "state": "launched", "pid": 99999999}))
    (root / "status.json").write_text(json.dumps({"state": "draining", "final_seq": 4}))
    pending = root / "pending_results.jsonl"
    pending.write_text(
        "\n".join(json.dumps({"seq": i, "item_id": f"tdi_{i}", "caption": f"cap {i}", "error": None}) for i in range(1, 5)) + "\n",
        encoding="utf-8",
    )

    # Probe with acked_seq=None MUST NOT prune any lines
    p1 = reverse_vm.caption_probe(root, after_seq=0, acked_seq=None)
    assert [r["seq"] for r in p1["pending_results"]] == [1, 2, 3, 4]
    assert len(pending.read_text(encoding="utf-8").splitlines()) == 4

    # Probe with acked_seq=2 prunes seq <= 2 and returns seq > 2
    p2 = reverse_vm.caption_probe(root, after_seq=2, acked_seq=2, refreshed_drive_token="ya29.refreshed_tok")
    assert [r["seq"] for r in p2["pending_results"]] == [3, 4]
    remaining_seqs = [json.loads(line)["seq"] for line in pending.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert remaining_seqs == [3, 4]
    # Because fake PID is not alive, caption_probe automatically cleans drive_token.secret and reports input_cleaned=True
    assert p2["process_exited"] is True
    assert p2["input_cleaned"] is True
    assert not (root / "drive_token.secret").exists()

    # Direct private atomic write check for token file permissions
    secret_path = root / "drive_token.secret"
    reverse_vm._write_private_atomic(secret_path, b"ya29.test_perm")
    assert stat.S_IMODE(os.stat(secret_path).st_mode) == 0o600
    reverse_vm._remove_caption_inputs(root)
    assert not secret_path.exists()


# ── 10. Idempotency-Key, Owner Isolation & CCU Kind ──────────────────────────


def test_idempotency_key_owner_isolation_and_ccu_kind(tmp_path, monkeypatch):
    store, repo, client, headers, owner, _ = _setup_env(tmp_path, monkeypatch)
    ds_id, _ = _create_dataset_with_images(client, headers, count=2)

    body = {"engine": "wd14-swinv2-v3", "provider": "mock", "target_mode": "create_new"}
    r1 = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/jobs",
        headers={**headers, "Idempotency-Key": "idem-cap-001"},
        json=body,
    )
    assert r1.status_code == 202
    r2 = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/jobs",
        headers={**headers, "Idempotency-Key": "idem-cap-001"},
        json=body,
    )
    assert r2.status_code == 202
    assert r2.json()["data"]["id"] == r1.json()["data"]["id"]
    assert r2.json()["data"]["job_id"] == r1.json()["data"]["job_id"]

    # Same Idempotency-Key with different engine -> 409 IDEMPOTENCY_CONFLICT
    r3 = client.post(
        f"/api/gpu/train/datasets/{ds_id}/caption/jobs",
        headers={**headers, "Idempotency-Key": "idem-cap-001"},
        json={**body, "engine": "qwen3-vl-8b-instruct-q4"},
    )
    assert r3.status_code == 409
    assert r3.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

    # Cross-owner isolation -> 404
    other_token = issue_test_studio_session(store, "user-other-2", "admin")
    other_headers = {"Authorization": f"Bearer {other_token}"}
    run_id = r1.json()["data"]["id"]
    job_id = r1.json()["data"]["job_id"]
    assert client.get(f"/api/gpu/train/caption/runs/{run_id}", headers=other_headers).status_code == 404
    assert client.post(f"/api/gpu/train/caption/jobs/{job_id}/cancel", headers=other_headers).status_code == 404
    assert client.post(
        f"/api/gpu/train/caption/runs/{run_id}/resolve-conflicts",
        headers=other_headers,
        json={"resolutions": [{"item_id": "tdi_x", "decision": "keep_manual"}]},
    ).status_code == 404

    # CCU kind recognition
    assert ccu._kind({}, {"job_kind": "dataset_caption"}) == "dataset_caption"
