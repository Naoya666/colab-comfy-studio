"""Deterministic synthetic SQLite database generator for control-plane memory benchmarks.

Produces 1x (production-like §2.1 scale) and 10x (10x history, unchanged active records)
SQLite databases with multi-user records, same-timestamp pagination ties, and a
non-first-page instance with pending Drive sync. Contains only synthetic placeholders —
never real credentials, tokens, or user prompts.

Usage:
    .venv/bin/python scripts/memory_bench_seed.py --output /tmp/studio-1x.db --scale 1
    .venv/bin/python scripts/memory_bench_seed.py --output-dir /tmp/bench-dbs --scales 1,10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sqlite3
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
API_DIR = REPO_ROOT / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

# Default fixed anchor timestamp: 2026-12-13T02:40:00Z (10:40 Asia/Shanghai)
DEFAULT_BASE_EPOCH = 1797129600.0
DEFAULT_SEED = 20261213
DEFAULT_TZ = "Asia/Shanghai"

# §2.1 baseline scale counts for primary owner ("owner")
BASE_FINISHED_JOBS = 437
BASE_DELETED_INSTANCES = 1465
BASE_DELETED_LEASES = 1465
BASE_EVENTS = 15044
BASE_CCU_LEDGER = 7401
BASE_USAGE_SEGMENTS = 240
BASE_LEGACY_USAGE = 80
BASE_EXECUTIONS = 450

# Secondary tenant counts (multi-user isolation coverage)
OTHER_FINISHED_JOBS = 12
OTHER_DELETED_INSTANCES = 20
OTHER_EVENTS = 80
OTHER_CCU_LEDGER = 60

# Target byte budgets for 1x primary finished jobs (§2.1: ~7.35 MiB total, ~4.11 MiB snapshot)
TARGET_TOTAL_JOB_JSON_BYTES_1X = int(7.35 * 1024 * 1024)
TARGET_SNAPSHOT_JSON_BYTES_1X = int(4.11 * 1024 * 1024)

_TERMINAL_JOB_WEIGHTS = (
    ("completed", 72),
    ("failed", 14),
    ("failed_final", 6),
    ("cancelled", 5),
    ("cancelled_local", 2),
    ("expired", 1),
)
_GPU_SPECS = (
    {"variant": "GPU", "accelerator": "NVIDIA_L4", "shape": "STANDARD"},
    {"variant": "GPU", "accelerator": "NVIDIA_A100_SXM4_40GB", "shape": "HIGHMEM"},
    {"variant": "GPU", "accelerator": "NVIDIA_TESLA_T4", "shape": "STANDARD"},
)
_WORKFLOW_KEYS = (
    "txt2img/sdxl-studio",
    "txt2img/illustrious-v2",
    "img2img/upscale-4x",
    "video/wan-i2v-720p",
    "system/native-comfy",
    "system/smoke-check",
)
_EVENT_KINDS = (
    "job.queued",
    "job.validating",
    "instance.allocating",
    "instance.ready",
    "job.preparing",
    "job.loading",
    "job.running",
    "job.uploading",
    "job.completed",
    "instance.retained",
    "instance.released",
)


def _det_uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def _det_hex(rng: random.Random) -> str:
    return f"{rng.getrandbits(128):032x}"


def _dt_str(epoch: float) -> str:
    """Format UTC datetime string matching SQLAlchemy SQLite DateTime representation."""
    dt = datetime.fromtimestamp(epoch, tz=timezone.utc).replace(tzinfo=None)
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")


def _local_date(epoch: float, tz_name: str = DEFAULT_TZ) -> str:
    tz = ZoneInfo(tz_name)
    return datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(tz).date().isoformat()


def _pick_weighted(rng: random.Random, weights: tuple[tuple[str, int], ...]) -> str:
    total = sum(w for _, w in weights)
    pick = rng.randrange(total)
    acc = 0
    for name, w in weights:
        acc += w
        if pick < acc:
            return name
    return weights[0][0]


def _synthetic_tokens(rng: random.Random, count: int) -> str:
    return ", ".join(f"syn_tok_{rng.randrange(1, 4096):04d}" for _ in range(count))


def _build_snapshot_payload(
    rng: random.Random,
    *,
    workflow_key: str,
    spec: dict[str, str],
    is_native: bool,
    is_smoke: bool,
    target_bytes: int,
) -> dict[str, Any]:
    """Construct a realistic synthetic ComfyUI job snapshot close to target_bytes."""
    nodes: dict[str, Any] = {}
    base_nodes = 14 if not is_native else 6
    for idx in range(1, base_nodes + 1):
        nodes[str(idx)] = {
            "class_type": f"SyntheticNodeType_{idx % 7}",
            "inputs": {
                "seed": rng.randrange(1, 2**31),
                "steps": 28,
                "cfg": 6.5,
                "sampler_name": "euler_ancestral",
                "scheduler": "normal",
                "width": 1024,
                "height": 1536,
                "text": _synthetic_tokens(rng, 18),
            },
            "_meta": {"title": f"Stage {idx}"},
        }
    snapshot: dict[str, Any] = {
        "native_comfy": is_native,
        "system_smoke": is_smoke,
        "workflow_smoke": is_smoke,
        "workflow_key": workflow_key,
        "workflow_version": "2.4.0",
        "resolved_params": {
            "prompt": _synthetic_tokens(rng, 24),
            "negative_prompt": _synthetic_tokens(rng, 12),
            "width": 1024,
            "height": 1536,
            "steps": 28,
            "cfg": 6.5,
            "batch_size": 1,
            "model_name": f"synthetic_ckpt_{rng.randrange(1, 16):02d}.safetensors",
            "loras": [
                {"name": f"syn_lora_{rng.randrange(1, 40):02d}.safetensors", "weight": 0.75}
                for _ in range(3)
            ],
        },
        "manifest": {
            "model_id": "native-comfy" if is_native else "sdxl-studio",
            "compute_spec": {"key": spec},
            "required_models": [
                {
                    "filename": f"syn_model_{i:02d}.safetensors",
                    "target": "checkpoints" if i == 0 else "loras",
                    "size_bytes": 1024 * 1024 * (128 + i * 32),
                }
                for i in range(4)
            ],
        },
        "graph": nodes,
    }
    raw_len = len(json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if raw_len < target_bytes:
        # Pad with realistic ComfyUI graph nodes so JSON structure & decoder allocation
        # closely match production workflow snapshots.
        extra_idx = base_nodes + 1
        while raw_len < target_bytes:
            remaining = target_bytes - raw_len
            token_count = max(4, min(42, remaining // 16))
            node_obj = {
                "class_type": f"SyntheticWorkflowNode_{extra_idx % 11}",
                "inputs": {
                    "conditioning": [str(max(1, extra_idx - 1)), 0],
                    "weight": round(rng.random(), 4),
                    "tags": _synthetic_tokens(rng, token_count),
                },
                "_meta": {"title": f"Node {extra_idx}"},
            }
            nodes[str(extra_idx)] = node_obj
            raw_len += len(json.dumps({str(extra_idx): node_obj}, separators=(",", ":")).encode("utf-8")) + 1
            extra_idx += 1
    return snapshot


def _build_job_data(
    rng: random.Random,
    *,
    job_id: str,
    owner_id: str,
    account_id: str,
    account_alias: str,
    instance_id: str | None,
    state: str,
    created_epoch: float,
    updated_epoch: float,
    is_native: bool,
    is_smoke: bool,
    cleared: bool,
    target_total_bytes: int,
    target_snapshot_bytes: int,
    active_hold: bool = False,
) -> tuple[dict[str, Any], int, int]:
    spec = _GPU_SPECS[rng.randrange(len(_GPU_SPECS))]
    workflow_key = (
        "system/native-comfy"
        if is_native
        else ("system/smoke-check" if is_smoke else _WORKFLOW_KEYS[rng.randrange(4)])
    )
    snapshot = _build_snapshot_payload(
        rng,
        workflow_key=workflow_key,
        spec=spec,
        is_native=is_native,
        is_smoke=is_smoke,
        target_bytes=target_snapshot_bytes,
    )
    snap_bytes = len(json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    data: dict[str, Any] = {
        "project_id": f"proj-{owner_id}-default",
        "model_id": "native-comfy" if is_native else "sdxl-studio",
        "job_kind": "native_comfy" if is_native else "generate",
        "workflow_key": workflow_key,
        "workflow_version": "2.4.0",
        "state": state,
        "provider": "mock",
        "account_id": account_id,
        "drive_account_id": account_id,
        "account_alias_snapshot": account_alias,
        "instance_id": instance_id,
        "instance_label": f"inst-{instance_id[:8]}" if instance_id else None,
        "instance_state": "deleted" if not active_hold else "quarantined",
        "instance_pool": "native",
        "progress": 100 if state == "completed" else (0 if active_hold else rng.randrange(15, 95)),
        "stage": "completed" if state == "completed" else ("waiting_for_capacity" if active_hold else state),
        "stage_detail": f"synthetic stage detail for {state}",
        "attempt_number": 1,
        "execution_seconds": round(rng.uniform(12.0, 240.0), 2) if not active_hold else None,
        "estimated_units": round(rng.uniform(0.05, 1.25), 4),
        "actual_units": round(rng.uniform(0.04, 1.15), 4) if state == "completed" else None,
        "unit_rate": 1.96,
        "max_runtime_minutes": 180,
        "max_allocation_attempts": 3,
        "started_epoch": created_epoch + 4.0 if not active_hold else None,
        "started_at": datetime.fromtimestamp(created_epoch + 4.0, tz=timezone.utc).isoformat()
        if not active_hold
        else None,
        "completed_at": datetime.fromtimestamp(updated_epoch, tz=timezone.utc).isoformat()
        if not active_hold
        else None,
        "output_asset_ids": [],
        "resolved_seed": rng.randrange(1, 2**31),
        "params": {
            "prompt": _synthetic_tokens(rng, 22),
            "negative_prompt": _synthetic_tokens(rng, 10),
            "width": 1024,
            "height": 1536,
            "steps": 28,
            "cfg": 6.5,
        },
        "prompt_composition": {
            "positive": {"main": _synthetic_tokens(rng, 20), "quality": "syn_quality_high"},
            "negative": {"main": _synthetic_tokens(rng, 10)},
        },
        "requested_spec": {"key": spec},
        "runtime_spec_reported": spec,
        "gpu_reported": spec["accelerator"],
        "gpu_diagnostics": {
            "driver": "550.90.07",
            "cuda": "12.4",
            "vram_total_mb": 23034,
            "vram_peak_mb": rng.randrange(8000, 19500),
            "checks": [f"diag_check_{i}:ok" for i in range(12)],
        },
        "execution_policy": {
            "provider": "mock",
            "requested_spec": {"key": spec},
            "retention_mode": "smart",
            "idle_minutes": 30,
        },
        "compute_warnings": [],
        "snapshot": snapshot,
    }
    if active_hold:
        data["recovery_hold"] = True
        data["retry_not_before_epoch"] = created_epoch + 86400.0 * 365.0
    if cleared and not active_hold:
        data["history_cleared_at"] = updated_epoch + 300.0
    if state in {"failed", "failed_final"}:
        data["error_code"] = "MOCK_SYNTHETIC_FAILURE"
        data["error_message"] = "Synthetic failure record for benchmark coverage"
        data["error_details"] = {
            "error_code": "MOCK_SYNTHETIC_FAILURE",
            "category": "runtime",
            "phase": "running",
            "elapsed_seconds": 42.5,
            "outcome": state,
        }
    total_bytes = len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if total_bytes < target_total_bytes:
        # Add realistic non-snapshot diagnostic/stage metadata entries to match §2.1 total JSON size.
        trace: list[dict[str, Any]] = []
        step_idx = 0
        while total_bytes < target_total_bytes:
            remaining = target_total_bytes - total_bytes
            tok_n = max(4, min(36, remaining // 16))
            entry = {
                "seq": step_idx,
                "phase": "execution_trace",
                "elapsed_s": round(step_idx * 1.5, 2),
                "metrics": {"vram_mb": 10240 + (step_idx % 12) * 256, "note": _synthetic_tokens(rng, tok_n)},
            }
            trace.append(entry)
            total_bytes += len(json.dumps(entry, separators=(",", ":")).encode("utf-8")) + 1
            step_idx += 1
        data["gpu_diagnostics"]["stage_trace"] = trace
    final_total_bytes = len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return data, final_total_bytes, snap_bytes


def _snapshot_setting_key(owner: str, account: str) -> str:
    return "ccu:" + uuid.uuid5(uuid.NAMESPACE_URL, f"{owner}:{account}").hex


def generate_benchmark_db(
    output_path: Path,
    *,
    scale: int = 1,
    seed: int = DEFAULT_SEED,
    base_epoch: float = DEFAULT_BASE_EPOCH,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate a deterministic SQLite database at output_path and return verification metrics."""
    if scale < 1:
        raise ValueError("scale must be >= 1")
    output_path = Path(output_path).expanduser().resolve()
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output DB already exists: {output_path} (pass --overwrite)")
        for suffix in ("", "-wal", "-shm", ".dispatch.lock", ".admission.lock", ".schema.lock"):
            candidate = Path(str(output_path) + suffix)
            if candidate.exists():
                candidate.unlink()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    # Initialize exact production ORM schema + indexes using Store & Repository
    prev_offline = os.environ.get("STUDIO_OFFLINE_TEST")
    os.environ["STUDIO_OFFLINE_TEST"] = "1"
    try:
        from app.db import Store
        from app.gpu.ccu import ARCHIVE_UNALLOCATED_SETTING_KEY
        from app.gpu.repository import Repository

        store = Store(f"sqlite:///{output_path}")
        Repository(store)
        store.engine.dispose()
    finally:
        if prev_offline is None:
            os.environ.pop("STUDIO_OFFLINE_TEST", None)
        else:
            os.environ["STUDIO_OFFLINE_TEST"] = prev_offline

    rng = random.Random(seed + scale * 1009)
    now_dt = _dt_str(base_epoch)

    conn = sqlite3.connect(str(output_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")

    stats: dict[str, Any] = {
        "output_path": str(output_path),
        "scale": scale,
        "seed": seed,
        "base_epoch": base_epoch,
        "owners": {},
        "primary_job_json_bytes": 0,
        "primary_snapshot_json_bytes": 0,
        "tie_timestamp_groups": {},
        "non_first_page_drive_sync_instance_id": None,
    }

    with conn:
        # Ensure one-time migration / cutover settings exist with deterministic epoch
        settings_rows: list[tuple[Any, ...]] = [
            (
                "cu-ledger-cutover",
                None,
                None,
                None,
                0,
                json.dumps({"epoch": base_epoch - 86400.0 * 45.0}, separators=(",", ":")),
                now_dt,
                now_dt,
            ),
            (
                ARCHIVE_UNALLOCATED_SETTING_KEY,
                None,
                None,
                None,
                0,
                json.dumps({"archived": 0, "at": base_epoch - 3600.0}, separators=(",", ":")),
                now_dt,
                now_dt,
            ),
        ]

        # Seed both primary owner ("owner") and secondary tenant ("other-user-1")
        tenants = [
            {
                "owner_id": "owner",
                "accounts": [
                    ("acct-owner-01", "基准主账号 A", True, False),
                    ("acct-owner-02", "基准备用账号 B", True, False),
                    ("acct-owner-03", "基准归档账号 C", False, True),
                ],
                "finished_jobs": BASE_FINISHED_JOBS * scale,
                "active_jobs": 2,
                "deleted_instances": BASE_DELETED_INSTANCES * scale,
                "active_instances": 2,
                "events": BASE_EVENTS * scale,
                "ccu_ledger": BASE_CCU_LEDGER * scale,
                "usage_segments": BASE_USAGE_SEGMENTS * scale,
                "legacy_usage": BASE_LEGACY_USAGE * scale,
                "executions": BASE_EXECUTIONS * scale,
                "assets": 30,
                "is_primary": True,
            },
            {
                "owner_id": "other-user-1",
                "accounts": [
                    ("acct-other-01", "隔离测试账号", True, False),
                ],
                "finished_jobs": OTHER_FINISHED_JOBS * scale,
                "active_jobs": 1,
                "deleted_instances": OTHER_DELETED_INSTANCES * scale,
                "active_instances": 1,
                "events": OTHER_EVENTS * scale,
                "ccu_ledger": OTHER_CCU_LEDGER * scale,
                "usage_segments": 12 * scale,
                "legacy_usage": 6 * scale,
                "executions": 14 * scale,
                "assets": 4,
                "is_primary": False,
            },
        ]

        account_rows: list[tuple[Any, ...]] = []
        instance_rows: list[tuple[Any, ...]] = []
        lease_rows: list[tuple[Any, ...]] = []
        job_rows: list[tuple[Any, ...]] = []
        execution_rows: list[tuple[Any, ...]] = []
        event_rows: list[tuple[Any, ...]] = []
        ledger_rows: list[tuple[Any, ...]] = []
        segment_rows: list[tuple[Any, ...]] = []
        usage_rows: list[tuple[Any, ...]] = []
        asset_rows: list[tuple[Any, ...]] = []

        for tenant in tenants:
            owner_id = tenant["owner_id"]
            is_primary = tenant["is_primary"]
            acct_defs = tenant["accounts"]
            acct_ids = [a[0] for a in acct_defs]
            acct_aliases = {a[0]: a[1] for a in acct_defs}

            # 1) Accounts + CCU balance snapshots + anomaly setting
            for idx, (acct_id, alias, enabled, archived) in enumerate(acct_defs):
                acct_epoch = base_epoch - 86400.0 * (60 - idx)
                acct_data = {
                    "account_id": acct_id,
                    "alias": alias,
                    "enabled": enabled,
                    "allow_allocation": enabled and not archived,
                    "archived": archived,
                    "archived_at": (base_epoch - 86400.0 * 10) if archived else None,
                    "archived_reason": "synthetic_archived" if archived else None,
                    "colab_connected": False,
                    "colab_auth_state": "disconnected",
                    "drive_connected": False,
                    "drive_auth_state": "disconnected",
                    "eligible_gpus": ["NVIDIA_L4", "NVIDIA_TESLA_T4"],
                    "eligible_gpus_checked_at": base_epoch - 1800.0,
                    "budget": {"daily_limit_cu": 50.0, "min_balance_cu": 2.0},
                    "strategy": {"priority": idx + 1},
                }
                account_rows.append((
                    acct_id,
                    owner_id,
                    None,
                    "archived" if archived else "active",
                    1,
                    json.dumps(acct_data, ensure_ascii=False, separators=(",", ":")),
                    _dt_str(acct_epoch),
                    now_dt,
                ))
                balance_val = round(140.0 - idx * 35.5, 2)
                snap_data = {
                    "sampled_at": base_epoch - 180.0 - idx * 30.0,
                    "last_balance_changed_at": base_epoch - 3600.0,
                    "balance": balance_val,
                    "rate_hourly": 1.96,
                    "assignments": 0,
                    "error": None,
                    "consecutive_failures": 0,
                    "active_instance_ids": [],
                    "reconciling_instance_ids": [],
                    "last_written": base_epoch - 180.0,
                }
                settings_rows.append((
                    _snapshot_setting_key(owner_id, acct_id),
                    owner_id,
                    None,
                    None,
                    1,
                    json.dumps(snap_data, separators=(",", ":")),
                    now_dt,
                    now_dt,
                ))
            settings_rows.append((
                f"cu-anomalies:{owner_id}",
                owner_id,
                None,
                None,
                1,
                json.dumps({"items": [], "inventory_checked_at": {}}, separators=(",", ":")),
                now_dt,
                now_dt,
            ))

            # 2) Instances & Leases (deleted history + fixed active quarantined instances)
            deleted_inst_count = tenant["deleted_instances"]
            owner_deleted_inst_ids: list[str] = []
            inst_tie_epoch = base_epoch - 86400.0 * 1.25  # straddles page 1/2 boundary (~index 18..23)
            inst_tie_ids: list[str] = []

            for i in range(deleted_inst_count):
                inst_id = _det_uuid(rng)
                lease_id = _det_uuid(rng)
                owner_deleted_inst_ids.append(inst_id)
                acct_id = acct_ids[i % len(acct_ids)]
                spec = _GPU_SPECS[i % len(_GPU_SPECS)]
                # Spread timestamps newest-first (i=0 is newest); create exact tie group at indices 18..23
                if is_primary and 18 <= i <= 23:
                    created_ep = inst_tie_epoch
                    inst_tie_ids.append(inst_id)
                else:
                    # Leave a clean slot at index 28 (base_epoch - 86400 * 1.60) for non-first-page Drive sync instance
                    created_ep = base_epoch - 3600.0 - i * (86400.0 * 30.0 / max(1, deleted_inst_count))
                deleted_ep = created_ep + rng.uniform(180.0, 2400.0)
                cleared = (i % 10 == 0) and (i > 40)
                is_native_inst = (i % 5 == 0)
                inst_data: dict[str, Any] = {
                    "id": inst_id,
                    "account_id": acct_id,
                    "account_alias_snapshot": acct_aliases[acct_id],
                    "lease_id": lease_id,
                    "provider": "mock",
                    "state": "deleted",
                    "label": f"bench-inst-{i:05d}",
                    "instance_pool": "native" if is_native_inst else "native",
                    "native_comfy": is_native_inst,
                    "retention_mode": "smart",
                    "runtime_spec_requested": {"key": spec},
                    "runtime_spec_reported": spec,
                    "gpu_reported": spec["accelerator"],
                    "allocation_requested_at": created_ep,
                    "vm_allocated_at": created_ep + 12.0,
                    "deleted_at": deleted_ep,
                    "deleted_reason": "idle_timeout" if i % 3 else "manual_stop",
                    "created_epoch": created_ep,
                }
                if cleared:
                    inst_data["history_cleared_at"] = deleted_ep + 600.0
                instance_rows.append((
                    inst_id,
                    owner_id,
                    f"proj-{owner_id}-default",
                    "deleted",
                    3,
                    json.dumps(inst_data, ensure_ascii=False, separators=(",", ":")),
                    _dt_str(created_ep),
                    _dt_str(deleted_ep),
                    acct_id,
                    None,
                ))

                lease_data: dict[str, Any] = {
                    "id": lease_id,
                    "account_id": acct_id,
                    "instance_id": inst_id,
                    "provider": "mock",
                    "state": "deleted",
                    "request_id": f"req-{lease_id[:12]}",
                    "runtime_id": f"rt-{lease_id[:12]}",
                    "native_comfy": is_native_inst,
                    "native_ready": False,
                    "created_epoch": created_ep,
                    "vm_allocated_at": created_ep + 12.0,
                    "deadline_epoch": deleted_ep,
                    "allocation_confirmed": True,
                }
                # Seed historical native_restart entries on 12 deleted leases (exercises native_routes scan)
                if is_primary and is_native_inst and i < 60:
                    restart_ts = deleted_ep - 90.0
                    lease_data["native_restart"] = {
                        "id": _det_uuid(rng),
                        "instance_id": inst_id,
                        "phase": "succeeded" if i % 4 else "failed",
                        "retry_blocked": False,
                        "boot_id": f"boot-{i:04d}",
                        "runtime_id": lease_data["runtime_id"],
                        "lease_deadline": deleted_ep,
                        "created_at": restart_ts,
                        "completed_at": restart_ts + 24.0,
                        "phase_timings": {"checking": 2.1, "syncing": 8.4, "rebooting": 4.2, "recovering": 9.3},
                    }
                lease_rows.append((
                    lease_id,
                    owner_id,
                    f"proj-{owner_id}-default",
                    "deleted",
                    3,
                    json.dumps(lease_data, ensure_ascii=False, separators=(",", ":")),
                    _dt_str(created_ep),
                    _dt_str(deleted_ep),
                    acct_id,
                    inst_id,
                ))

            # Active instances (fixed count regardless of scale!)
            # Using state="quarantined" with force_stop=False so:
            #  1) AccountService & App count them as active instances
            #  2) Watchdog never deletes them during 30m/6h runs
            #  3) native.active_lease() ignores quarantined leases -> exercises full fallback scan
            #     without attempting outbound HTTP probes to fake Colab tunnels
            active_specs = [
                # Recent active instance (page 1)
                (base_epoch - 600.0, False, None, "active-quarantined-recent"),
                # Non-first-page instance (positioned ~index 30 in created_at DESC) with pending Drive sync!
                (
                    base_epoch - 3600.0 - 30.5 * (86400.0 * 30.0 / max(1, deleted_inst_count)),
                    True,
                    {
                        "state": "syncing",
                        "pending_files": 3,
                        "unsynced_count": 3,
                        "pending_bytes": 18_874_368,
                        "last_sync_at": base_epoch - 180.0,
                        "quarantine_reason": "drive_drain_pending",
                    },
                    "active-non-first-page-drive-sync",
                ),
            ]
            for a_idx in range(tenant["active_instances"]):
                created_ep, is_native_q, drive_sync_obj, label_tag = active_specs[a_idx % len(active_specs)]
                inst_id = _det_uuid(rng)
                lease_id = _det_uuid(rng)
                acct_id = acct_ids[a_idx % len(acct_ids)]
                spec = _GPU_SPECS[0]
                if is_primary and drive_sync_obj is not None:
                    stats["non_first_page_drive_sync_instance_id"] = inst_id
                inst_data = {
                    "id": inst_id,
                    "account_id": acct_id,
                    "account_alias_snapshot": acct_aliases[acct_id],
                    "lease_id": lease_id,
                    "provider": "mock",
                    "state": "quarantined",
                    "force_stop": False,
                    "label": f"bench-{label_tag}",
                    "instance_pool": "native",
                    "native_comfy": is_native_q,
                    "native_draining": bool(drive_sync_obj),
                    "native_drive_sync": drive_sync_obj,
                    "retention_mode": "retain",
                    "runtime_spec_requested": {"key": spec},
                    "runtime_spec_reported": spec,
                    "gpu_reported": spec["accelerator"],
                    "allocation_requested_at": created_ep,
                    "vm_allocated_at": created_ep + 10.0,
                    "created_epoch": created_ep,
                }
                instance_rows.append((
                    inst_id,
                    owner_id,
                    f"proj-{owner_id}-default",
                    "quarantined",
                    2,
                    json.dumps(inst_data, ensure_ascii=False, separators=(",", ":")),
                    _dt_str(created_ep),
                    _dt_str(base_epoch - 120.0),
                    acct_id,
                    None,
                ))
                lease_data = {
                    "id": lease_id,
                    "account_id": acct_id,
                    "instance_id": inst_id,
                    "provider": "mock",
                    "state": "quarantined",
                    "force_stop": False,
                    "request_id": f"req-{lease_id[:12]}",
                    "runtime_id": f"rt-{lease_id[:12]}",
                    "native_comfy": is_native_q,
                    "native_ready": False,
                    "native_draining": bool(drive_sync_obj),
                    "native_drive_sync": drive_sync_obj,
                    "created_epoch": created_ep,
                    "vm_allocated_at": created_ep + 10.0,
                    "deadline_epoch": base_epoch + 86400.0 * 30.0,
                    "allocation_confirmed": True,
                }
                lease_rows.append((
                    lease_id,
                    owner_id,
                    f"proj-{owner_id}-default",
                    "quarantined",
                    2,
                    json.dumps(lease_data, ensure_ascii=False, separators=(",", ":")),
                    _dt_str(created_ep),
                    _dt_str(base_epoch - 120.0),
                    acct_id,
                    inst_id,
                ))

            # 3) Jobs (finished history + fixed active jobs)
            finished_count = tenant["finished_jobs"]
            owner_job_ids: list[str] = []
            owner_completed_job_ids: list[str] = []
            job_tie_epoch_1 = base_epoch - 86400.0 * 1.50
            job_tie_epoch_2 = base_epoch - 86400.0 * 3.25
            job_tie_ids: list[str] = []

            avg_total_bytes = TARGET_TOTAL_JOB_JSON_BYTES_1X // BASE_FINISHED_JOBS
            avg_snap_bytes = TARGET_SNAPSHOT_JSON_BYTES_1X // BASE_FINISHED_JOBS

            for i in range(finished_count):
                job_id = _det_uuid(rng)
                owner_job_ids.append(job_id)
                state = _pick_weighted(rng, _TERMINAL_JOB_WEIGHTS)
                if state == "completed":
                    owner_completed_job_ids.append(job_id)
                is_native = (i % 8 == 0)
                is_smoke = (not is_native) and (i % 25 == 0)
                cleared = (i % 9 == 0) and (i > 35)
                acct_id = acct_ids[i % len(acct_ids)]
                inst_id = owner_deleted_inst_ids[i % len(owner_deleted_inst_ids)]

                if is_primary and 18 <= i <= 23:
                    created_ep = job_tie_epoch_1
                    job_tie_ids.append(job_id)
                elif is_primary and 40 <= i <= 45:
                    created_ep = job_tie_epoch_2
                else:
                    created_ep = base_epoch - 1800.0 - i * (86400.0 * 30.0 / max(1, finished_count))
                updated_ep = created_ep + rng.uniform(20.0, 300.0)

                # Deterministic realistic size variance centered tightly on §2.1 averages
                size_factor = 0.55 if (is_native or is_smoke) else rng.uniform(0.85, 1.32)
                target_snap = int(avg_snap_bytes * size_factor)
                target_total = int(avg_total_bytes * size_factor)

                job_data, j_bytes, s_bytes = _build_job_data(
                    rng,
                    job_id=job_id,
                    owner_id=owner_id,
                    account_id=acct_id,
                    account_alias=acct_aliases[acct_id],
                    instance_id=inst_id,
                    state=state,
                    created_epoch=created_ep,
                    updated_epoch=updated_ep,
                    is_native=is_native,
                    is_smoke=is_smoke,
                    cleared=cleared,
                    target_total_bytes=target_total,
                    target_snapshot_bytes=target_snap,
                    active_hold=False,
                )
                if is_primary:
                    stats["primary_job_json_bytes"] += j_bytes
                    stats["primary_snapshot_json_bytes"] += s_bytes

                raw_json = json.dumps(job_data, ensure_ascii=False, separators=(",", ":"))
                body_hash = hashlib.sha256(f"{owner_id}:{job_id}".encode()).hexdigest()
                job_rows.append((
                    job_id,
                    owner_id,
                    f"proj-{owner_id}-default",
                    state,
                    2,
                    raw_json,
                    _dt_str(created_ep),
                    _dt_str(updated_ep),
                    acct_id,
                    inst_id,
                    f"idem-{job_id}",
                    body_hash,
                ))

            # Active jobs (held in waiting_for_capacity via recovery_hold=True so scheduler.tick skips cleanly)
            for a_idx in range(tenant["active_jobs"]):
                job_id = _det_uuid(rng)
                owner_job_ids.append(job_id)
                acct_id = acct_ids[a_idx % len(acct_ids)]
                created_ep = base_epoch - 300.0 - a_idx * 45.0
                job_data, _, _ = _build_job_data(
                    rng,
                    job_id=job_id,
                    owner_id=owner_id,
                    account_id=acct_id,
                    account_alias=acct_aliases[acct_id],
                    instance_id=None,
                    state="waiting_for_capacity",
                    created_epoch=created_ep,
                    updated_epoch=base_epoch - 60.0,
                    is_native=False,
                    is_smoke=False,
                    cleared=False,
                    target_total_bytes=6000,
                    target_snapshot_bytes=3200,
                    active_hold=True,
                )
                raw_json = json.dumps(job_data, ensure_ascii=False, separators=(",", ":"))
                body_hash = hashlib.sha256(f"{owner_id}:{job_id}".encode()).hexdigest()
                job_rows.append((
                    job_id,
                    owner_id,
                    f"proj-{owner_id}-default",
                    "waiting_for_capacity",
                    1,
                    raw_json,
                    _dt_str(created_ep),
                    _dt_str(base_epoch - 60.0),
                    acct_id,
                    None,
                    f"idem-active-{job_id}",
                    body_hash,
                ))

            # 4) Executions
            for i in range(tenant["executions"]):
                exec_id = _det_uuid(rng)
                jid = owner_job_ids[i % len(owner_job_ids)]
                inst_id = owner_deleted_inst_ids[i % len(owner_deleted_inst_ids)]
                acct_id = acct_ids[i % len(acct_ids)]
                created_ep = base_epoch - 1800.0 - i * (86400.0 * 30.0 / max(1, tenant["executions"]))
                exec_data = {
                    "job_id": jid,
                    "instance_id": inst_id,
                    "account_id": acct_id,
                    "attempt": 1,
                    "state": "completed" if i % 5 else "failed",
                    "started_at": datetime.fromtimestamp(created_ep, tz=timezone.utc).isoformat(),
                    "finished_at": datetime.fromtimestamp(created_ep + 95.0, tz=timezone.utc).isoformat(),
                    "error_code": None if i % 5 else "MOCK_SYNTHETIC_FAILURE",
                }
                execution_rows.append((
                    exec_id,
                    owner_id,
                    f"proj-{owner_id}-default",
                    exec_data["state"],
                    1,
                    json.dumps(exec_data, separators=(",", ":")),
                    _dt_str(created_ep),
                    _dt_str(created_ep + 95.0),
                    acct_id,
                    inst_id,
                ))

            # 5) Events (15,044 * scale for primary owner)
            ev_count = tenant["events"]
            for i in range(ev_count):
                ev_id = _det_hex(rng)
                jid = owner_job_ids[i % len(owner_job_ids)]
                inst_id = owner_deleted_inst_ids[i % len(owner_deleted_inst_ids)]
                kind = _EVENT_KINDS[i % len(_EVENT_KINDS)]
                created_ep = base_epoch - 1200.0 - i * (86400.0 * 30.0 / max(1, ev_count))
                ev_data = {
                    "job_id": jid,
                    "instance_id": inst_id,
                    "event": kind,
                    "state": kind.split(".")[-1],
                    "message": f"Synthetic timeline event {kind} #{i}",
                    "ts": created_ep,
                }
                event_rows.append((
                    ev_id,
                    owner_id,
                    f"proj-{owner_id}-default",
                    kind.split(".")[-1],
                    0,
                    json.dumps(ev_data, separators=(",", ":")),
                    _dt_str(created_ep),
                    _dt_str(created_ep),
                ))

            # 6) CCU Ledger (7,401 * scale for primary owner)
            ledger_count = tenant["ccu_ledger"]
            acct_balances = {a: 200.0 + idx * 50.0 for idx, a in enumerate(acct_ids)}
            for i in range(ledger_count):
                lid = _det_hex(rng)
                acct_id = acct_ids[i % len(acct_ids)]
                # Spread over last 30 days including today
                created_ep = base_epoch - 120.0 - i * (86400.0 * 30.0 / max(1, ledger_count))
                is_spend = (i % 10) < 6
                delta_spent = round(rng.uniform(0.01, 0.25), 6) if is_spend else 0.0
                bal_after = round(max(1.0, acct_balances[acct_id] - (i % 50) * 0.05), 4)
                bal_before = round(bal_after + delta_spent, 4)
                l_state = "spend" if is_spend else "snapshot"
                l_data = {
                    "sampled_at": created_ep,
                    "last_balance_changed_at": created_ep,
                    "balance": bal_after,
                    "prev_balance": bal_before,
                    "delta_spent": delta_spent,
                    "rate_hourly": 1.96,
                    "assignments": 1 if is_spend else 0,
                    "error": None,
                    "consecutive_failures": 0,
                    "active_instance_ids": [],
                    "reconciling_instance_ids": [],
                    "source": "tick",
                }
                ledger_rows.append((
                    lid,
                    owner_id,
                    None,
                    l_state,
                    0,
                    json.dumps(l_data, separators=(",", ":")),
                    _dt_str(created_ep),
                    _dt_str(created_ep),
                    acct_id,
                    _local_date(created_ep),
                ))

            # 7) Instance Usage Segments (closed sessions across 30 days)
            seg_count = tenant["usage_segments"]
            for i in range(seg_count):
                seg_id = _det_hex(rng)
                acct_id = acct_ids[i % len(acct_ids)]
                inst_id = owner_deleted_inst_ids[i % len(owner_deleted_inst_ids)]
                started_ep = base_epoch - 3600.0 - i * (86400.0 * 30.0 / max(1, seg_count))
                ended_ep = started_ep + rng.uniform(300.0, 2700.0)
                duration_min = round((ended_ep - started_ep) / 60.0, 2)
                actual_cu = round(rng.uniform(0.08, 1.45), 4)
                gpu_name = _GPU_SPECS[i % len(_GPU_SPECS)]["accelerator"]
                seg_data = {
                    "session_kind": "native" if i % 3 == 0 else "job",
                    "local_date": _local_date(started_ep),
                    "account_id": acct_id,
                    "account_alias": acct_aliases[acct_id],
                    "instance_id": inst_id,
                    "started_at": started_ep,
                    "ended_at": ended_ep,
                    "duration_minutes": duration_min,
                    "actual_cu": actual_cu,
                    "estimated_cu": round(actual_cu * 1.05, 4),
                    "unit_rate": round(1.96 / 60.0, 6),
                    "rate_hourly": 1.96,
                    "gpu_reported": gpu_name,
                    "gpu_label": gpu_name,
                    "close_reason": "released",
                }
                segment_rows.append((
                    seg_id,
                    owner_id,
                    None,
                    "closed",
                    1,
                    json.dumps(seg_data, separators=(",", ":")),
                    _dt_str(started_ep),
                    _dt_str(ended_ep),
                    acct_id,
                    inst_id,
                ))

            # 8) Legacy Usage rows
            legacy_count = tenant["legacy_usage"]
            for i in range(legacy_count):
                uid = _det_hex(rng)
                acct_id = acct_ids[i % len(acct_ids)]
                created_ep = base_epoch - 86400.0 * 50.0 - i * 1800.0
                u_data = {
                    "account_id": acct_id,
                    "provider": "colab",
                    "mock": False,
                    "units_estimate": round(rng.uniform(0.1, 0.8), 4),
                    "units_actual": round(rng.uniform(0.1, 0.8), 4),
                    "created_epoch": created_ep,
                    "stopped_at": created_ep + 600.0,
                }
                usage_rows.append((
                    uid,
                    owner_id,
                    f"proj-{owner_id}-default",
                    "recorded",
                    0,
                    json.dumps(u_data, separators=(",", ":")),
                    _dt_str(created_ep),
                    _dt_str(created_ep),
                ))

            # 9) Synthetic gallery assets linked to recent completed jobs
            for i in range(tenant["assets"]):
                aid = _det_hex(rng)
                src_job = (
                    owner_completed_job_ids[i % len(owner_completed_job_ids)]
                    if owner_completed_job_ids
                    else owner_job_ids[0]
                )
                created_ep = base_epoch - 3600.0 - i * 900.0
                a_data = {
                    "filename": f"syn_output_{i:04d}.png",
                    "mime": "image/png",
                    "size": 1024 * (256 + (i % 10) * 32),
                    "sha256": hashlib.sha256(f"asset-{owner_id}-{i}".encode()).hexdigest(),
                    "source_job_id": src_job,
                    "gpu_job_id": src_job,
                    "storage_key": f"synthetic/{owner_id}/{aid}.png",
                    "local_offloaded": True,
                    "width": 1024,
                    "height": 1536,
                    "tags": [f"syn_tok_{i:04d}", "bench"],
                }
                asset_rows.append((
                    aid,
                    owner_id,
                    f"proj-{owner_id}-default",
                    "ready",
                    0,
                    json.dumps(a_data, separators=(",", ":")),
                    _dt_str(created_ep),
                    _dt_str(created_ep),
                ))

            stats["owners"][owner_id] = {
                "accounts": len(acct_defs),
                "finished_jobs": finished_count,
                "active_jobs": tenant["active_jobs"],
                "deleted_instances": deleted_inst_count,
                "active_instances": tenant["active_instances"],
                "deleted_leases": deleted_inst_count,
                "active_leases": tenant["active_instances"],
                "events": ev_count,
                "ccu_ledger": ledger_count,
                "usage_segments": seg_count,
                "legacy_usage": legacy_count,
                "executions": tenant["executions"],
                "assets": tenant["assets"],
            }
            if is_primary:
                stats["tie_timestamp_groups"] = {
                    "jobs_tie_count": len(job_tie_ids),
                    "instances_tie_count": len(inst_tie_ids),
                }

        conn.executemany(
            "INSERT OR REPLACE INTO settings (id, owner_id, project_id, state, version, data, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            settings_rows,
        )
        conn.executemany(
            "INSERT INTO gpu_accounts (id, owner_id, project_id, state, version, data, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            account_rows,
        )
        conn.executemany(
            "INSERT INTO gpu_instances "
            "(id, owner_id, project_id, state, version, data, created_at, updated_at, account_id, current_job_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            instance_rows,
        )
        conn.executemany(
            "INSERT INTO gpu_leases "
            "(id, owner_id, project_id, state, version, data, created_at, updated_at, account_id, instance_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            lease_rows,
        )
        conn.executemany(
            "INSERT INTO gpu_jobs "
            "(id, owner_id, project_id, state, version, data, created_at, updated_at, account_id, instance_id, idempotency_key, body_hash) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            job_rows,
        )
        conn.executemany(
            "INSERT INTO gpu_executions "
            "(id, owner_id, project_id, state, version, data, created_at, updated_at, account_id, instance_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            execution_rows,
        )
        conn.executemany(
            "INSERT INTO gpu_events (id, owner_id, project_id, state, version, data, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            event_rows,
        )
        conn.executemany(
            "INSERT INTO gpu_ccu_ledger "
            "(id, owner_id, project_id, state, version, data, created_at, updated_at, account_id, local_date) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ledger_rows,
        )
        conn.executemany(
            "INSERT INTO gpu_instance_usage_segments "
            "(id, owner_id, project_id, state, version, data, created_at, updated_at, account_id, instance_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            segment_rows,
        )
        conn.executemany(
            "INSERT INTO gpu_usage (id, owner_id, project_id, state, version, data, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            usage_rows,
        )
        conn.executemany(
            "INSERT INTO assets (id, owner_id, project_id, state, version, data, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            asset_rows,
        )

    # Flush WAL cleanly into the main DB file so it can be copied standalone into isolated containers.
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("ANALYZE")
    conn.close()

    # Clean up any lock sidecars created during schema bootstrap
    for suffix in (".dispatch.lock", ".admission.lock", ".schema.lock", "-wal", "-shm"):
        sidecar = Path(str(output_path) + suffix)
        if sidecar.exists():
            sidecar.unlink()

    db_size_bytes = output_path.stat().st_size
    stats["db_size_bytes"] = db_size_bytes
    stats["db_size_mib"] = round(db_size_bytes / (1024 * 1024), 2)
    stats["primary_job_json_mib"] = round(stats["primary_job_json_bytes"] / (1024 * 1024), 2)
    stats["primary_snapshot_json_mib"] = round(stats["primary_snapshot_json_bytes"] / (1024 * 1024), 2)
    stats["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic 1x / 10x SQLite benchmark databases.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="Output SQLite DB file path (single scale).")
    group.add_argument("--output-dir", type=Path, help="Output directory for studio-{scale}x.db files.")
    parser.add_argument("--scale", type=int, default=1, help="Scale multiplier for --output (default: 1).")
    parser.add_argument(
        "--scales",
        type=str,
        default="1,10",
        help="Comma-separated scale multipliers for --output-dir (default: 1,10).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Random seed (default: {DEFAULT_SEED}).")
    parser.add_argument(
        "--base-epoch",
        type=float,
        default=DEFAULT_BASE_EPOCH,
        help="Fixed UTC anchor epoch for deterministic timestamps.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output DB files.")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional JSON summary output path.")
    args = parser.parse_args(argv)

    results: list[dict[str, Any]] = []
    if args.output is not None:
        results.append(
            generate_benchmark_db(
                args.output,
                scale=args.scale,
                seed=args.seed,
                base_epoch=args.base_epoch,
                overwrite=args.overwrite,
            )
        )
    else:
        scales = [int(s.strip()) for s in args.scales.split(",") if s.strip()]
        for sc in scales:
            target = args.output_dir / f"studio-{sc}x.db"
            results.append(
                generate_benchmark_db(
                    target,
                    scale=sc,
                    seed=args.seed,
                    base_epoch=args.base_epoch,
                    overwrite=args.overwrite,
                )
            )

    payload: Any = results[0] if len(results) == 1 else {"datasets": results}
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
