"""Local VPS/host storage breakdown, safe previewed cleanup, SQLite VACUUM, and snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import text

from .asset_routes import _asset_thumb_dir, _delete_asset, _delete_asset_thumbs
from .batch_zip import STREAM_CHUNK_BYTES, open_zip_spool
from .common import APIError
from .config import settings
from .db import utc_isoformat, utcnow
from .gpu.inputs import active_staged_input_assets
from .gpu.model_library import ACTIVE as ACTIVE_MODEL_DOWNLOAD_STATES
from .gpu.model_library import transfer_lock
from .gpu.repository import Repository
from .storage import (
    asset_mutation_lock,
    asset_path,
    create_pinned_thumb_from_path,
    delete_asset_file,
    native_pinned_thumb_root,
    pinned_thumb_dir,
)

_TERMINAL_JOB_STATES = frozenset({
    "completed",
    "succeeded",
    "failed",
    "failed_final",
    "cancelled",
    "cancelled_local",
    "blocked",
})
_TERMINAL_EXECUTION_STATES = frozenset({"completed", "succeeded", "failed", "cancelled"})
_PARTIAL_GRACE_SECONDS = 600.0  # Never touch .partial uploads newer than 10 minutes
_SCRATCH_GRACE_SECONDS = 60.0
_MAX_OLDER_THAN_DAYS = 3650
_CLEANUP_ACTIONS = frozenset({
    "thumb_cache",
    "preview_cache",
    "reverse_thumbs",
    "llm_thumbs",
    "train_sample_thumbs",
    "llm_history",
    "temp_and_orphans",
    "diagnostics",
    "unfavorited_outputs",
    "uploaded_local_originals",
})


def _parse_iso_epoch(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _is_uploaded_imgbed_image(asset: dict) -> bool:
    imgbed = asset.get("imgbed")
    return (
        isinstance(imgbed, dict)
        and bool(imgbed.get("remote_id"))
        and bool(imgbed.get("url"))
        and str(asset.get("mime") or "").startswith("image/")
    )


def _is_diagnostic_asset(asset: dict) -> bool:
    if str(asset.get("mime") or "").lower() == "application/json":
        return True
    if asset.get("system_smoke") is True:
        return True
    meta = asset.get("metadata")
    return isinstance(meta, dict) and meta.get("system_smoke") is True


def _is_generated_asset(asset: dict) -> bool:
    return bool(asset.get("source_job_id") or asset.get("gpu_job_id"))


def _safe_stat_size(path: Path) -> tuple[int, bool]:
    try:
        if path.is_symlink():
            return 0, False
        st = path.lstat()
        return int(st.st_size), True
    except OSError:
        return 0, False


def _iter_regular_files(root: Path) -> list[tuple[Path, int, float]]:
    """Walk regular non-symlink files under root safely."""
    if not root.is_dir() or root.is_symlink():
        return []
    found: list[tuple[Path, int, float]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dir_p = Path(dirpath)
        # Prune symlinked subdirectories defensively
        dirnames[:] = [d for d in dirnames if not (dir_p / d).is_symlink()]
        for name in filenames:
            fp = dir_p / name
            try:
                if fp.is_symlink():
                    continue
                st = fp.lstat()
                if not os.path.isfile(fp):
                    continue
                found.append((fp, int(st.st_size), float(st.st_mtime)))
            except OSError:
                continue
    return found


def _sqlite_db_path(st) -> Path | None:
    engine = getattr(st, "engine", None)
    if engine is None or engine.dialect.name != "sqlite":
        return None
    database = engine.url.database
    if not database or database == ":memory:":
        return None
    return Path(database).expanduser().resolve()


def _sqlite_storage_info(st) -> dict[str, Any]:
    engine = getattr(st, "engine", None)
    dialect = engine.dialect.name if engine is not None else "unknown"
    db_path = _sqlite_db_path(st)
    if db_path is None:
        reason = (
            "当前为内存测试数据库，不支持空间回收与快照下载。"
            if dialect == "sqlite"
            else "当前使用外部数据库（如 PostgreSQL），请使用 pg_dump -Fc 进行备份维护。"
        )
        return {
            "dialect": dialect,
            "supported": False,
            "db_bytes": 0,
            "wal_bytes": 0,
            "shm_bytes": 0,
            "total_bytes": 0,
            "reclaimable_bytes": 0,
            "page_size": 0,
            "page_count": 0,
            "freelist_count": 0,
            "message": reason,
        }

    db_bytes, _ = _safe_stat_size(db_path)
    wal_bytes, _ = _safe_stat_size(db_path.with_name(db_path.name + "-wal"))
    shm_bytes, _ = _safe_stat_size(db_path.with_name(db_path.name + "-shm"))
    page_size = page_count = freelist_count = 0
    try:
        with engine.connect() as conn:
            page_size = int(conn.execute(text("PRAGMA page_size")).scalar() or 0)
            page_count = int(conn.execute(text("PRAGMA page_count")).scalar() or 0)
            freelist_count = int(conn.execute(text("PRAGMA freelist_count")).scalar() or 0)
    except Exception:
        pass
    return {
        "dialect": "sqlite",
        "supported": True,
        "filename": db_path.name,
        "db_bytes": db_bytes,
        "wal_bytes": wal_bytes,
        "shm_bytes": shm_bytes,
        "total_bytes": db_bytes + wal_bytes + shm_bytes,
        "reclaimable_bytes": max(0, freelist_count * page_size),
        "page_size": page_size,
        "page_count": page_count,
        "freelist_count": freelist_count,
        "message": None,
    }


def _load_known_asset_paths(st, owner_id: str) -> set[Path]:
    known: set[Path] = set()
    for asset in st.list("assets", owner_id):
        try:
            known.add(asset_path(asset))
        except ValueError:
            continue
    return known


def _collect_active_protections(
    st,
    owner_id: str,
    known_asset_ids: set[str],
    raw_assets: list[dict] | None = None,
) -> dict[str, set[str]]:
    repo = Repository(st)
    active_job_ids: set[str] = set()
    active_execution_ids: set[str] = set()
    protected_asset_ids: set[str] = set()
    active_scratch_names: set[str] = set()

    for job in repo.list("jobs", owner_id):
        state = str(job.get("state") or "").lower()
        if state in _TERMINAL_JOB_STATES:
            continue
        active_job_ids.add(str(job["id"]))
        exec_id = job.get("execution_id")
        if isinstance(exec_id, str) and exec_id:
            active_execution_ids.add(exec_id)
        for field in ("asset_ids", "output_asset_ids"):
            vals = job.get(field)
            if isinstance(vals, list):
                for aid in vals:
                    if isinstance(aid, str) and aid in known_asset_ids:
                        protected_asset_ids.add(aid)
        for param_map in (
            job.get("params"),
            (job.get("snapshot") or {}).get("resolved_params") if isinstance(job.get("snapshot"), dict) else None,
        ):
            if isinstance(param_map, dict):
                for val in param_map.values():
                    if isinstance(val, str) and val in known_asset_ids:
                        protected_asset_ids.add(val)

    for execution in repo.list("executions", owner_id):
        state = str(execution.get("state") or "").lower()
        if state not in _TERMINAL_EXECUTION_STATES:
            active_execution_ids.add(str(execution["id"]))

    if raw_assets is not None:
        for asset in raw_assets:
            aid = str(asset.get("id") or "")
            if not aid or aid not in known_asset_ids:
                continue
            src_job_id = str(asset.get("source_job_id") or asset.get("gpu_job_id") or "")
            exec_id = str(asset.get("execution_id") or "")
            if (src_job_id and src_job_id in active_job_ids) or (exec_id and exec_id in active_execution_ids):
                protected_asset_ids.add(aid)

    try:
        for task in repo.list_by_states("model_downloads", ACTIVE_MODEL_DOWNLOAD_STATES):
            tid = task.get("id")
            if isinstance(tid, str) and tid:
                active_scratch_names.add("transfer-" + hashlib.sha256(tid.encode()).hexdigest())
    except Exception:
        pass

    return {
        "active_job_ids": active_job_ids,
        "active_execution_ids": active_execution_ids,
        "protected_asset_ids": protected_asset_ids,
        "active_scratch_names": active_scratch_names,
    }


def _scan_thumb_caches(owner_id: str) -> list[tuple[Path, int, float]]:
    files: list[tuple[Path, int, float]] = []
    studio_thumb_root = _asset_thumb_dir()
    files.extend(_iter_regular_files(studio_thumb_root))
    owner_hash = hashlib.sha256(owner_id.encode()).hexdigest()[:20]
    native_thumb_root = (settings.data_dir / "native-thumb-cache" / owner_hash).resolve()
    files.extend(_iter_regular_files(native_thumb_root))
    return files


def _scan_preview_caches(*, now: float) -> list[tuple[Path, int, float]]:
    preview_root = (settings.data_dir / "native-preview-cache").resolve()
    files: list[tuple[Path, int, float]] = []
    for fp, sz, mtime in _iter_regular_files(preview_root):
        if fp.name.endswith(".tmp") and (now - mtime) < _SCRATCH_GRACE_SECONDS:
            continue
        files.append((fp, sz, mtime))
    return files


def _scan_reverse_thumbs(owner_id: str) -> list[tuple[Path, int, float]]:
    owner_hash = hashlib.sha256(owner_id.encode()).hexdigest()
    reverse_thumb_root = (settings.data_dir.resolve() / "reverse-thumbs" / owner_hash)
    return [
        (fp, sz, mtime)
        for fp, sz, mtime in _iter_regular_files(reverse_thumb_root)
        if fp.name.endswith(".webp")
    ]


def _scan_llm_thumbs(owner_id: str) -> list[tuple[Path, int, float]]:
    owner_hash = hashlib.sha256(owner_id.encode()).hexdigest()
    llm_thumb_root = settings.data_dir.resolve() / "llm-thumbs" / owner_hash
    return [
        (fp, sz, mtime)
        for fp, sz, mtime in _iter_regular_files(llm_thumb_root)
        if fp.name.endswith(".webp")
    ]


def _scan_train_sample_thumbs(owner_id: str) -> list[tuple[Path, int, float]]:
    owner_hash = hashlib.sha256(owner_id.encode()).hexdigest()
    root = settings.data_dir.resolve() / "train-sample-thumbs" / owner_hash
    return [
        (fp, sz, mtime)
        for fp, sz, mtime in _iter_regular_files(root)
        if fp.name.endswith(".webp")
    ]


def _load_llm_stage_sets(st, owner_id: str, now: float) -> tuple[set[str], set[str]] | None:
    """Return (active_stage_ids, expired_stage_ids), or None on DB error (fail closed)."""
    if st is None:
        return None
    active_stage_ids: set[str] = set()
    expired_stage_ids: set[str] = set()
    try:
        for row in st.list("llm_stages", owner_id):
            sid = str(row["id"])
            state = str(row.get("state") or "")
            if state == "bound":
                exp = row.get("bound_expires_at")
                if exp is None or float(exp) > now:
                    active_stage_ids.add(sid)
                else:
                    expired_stage_ids.add(sid)
            elif state == "staged":
                exp = row.get("expires_at")
                if exp is None or float(exp) > now:
                    active_stage_ids.add(sid)
                else:
                    expired_stage_ids.add(sid)
            else:
                expired_stage_ids.add(sid)
    except Exception:
        return None
    return active_stage_ids, expired_stage_ids


def _llm_stage_id_for_filename(name: str) -> str | None:
    if name.endswith(".thumb.webp"):
        return name[: -len(".thumb.webp")]
    if name.endswith(".bin"):
        return name[: -len(".bin")]
    return None


def _scan_llm_stage_files(st, owner_id: str, now: float) -> list[tuple[Path, int]]:
    owner_hash = hashlib.sha256(owner_id.encode()).hexdigest()
    stage_root = settings.data_dir.resolve() / "llm-stage" / owner_hash
    if not stage_root.is_dir() or stage_root.is_symlink():
        return []
    stage_sets = _load_llm_stage_sets(st, owner_id, now)
    if stage_sets is None:
        return []
    active_stage_ids, expired_stage_ids = stage_sets
    reclaimable: list[tuple[Path, int]] = []
    for fp, sz, mtime in _iter_regular_files(stage_root):
        name = fp.name
        if name.endswith(".tmp"):
            if (now - mtime) >= _PARTIAL_GRACE_SECONDS:
                reclaimable.append((fp, sz))
            continue
        sid = _llm_stage_id_for_filename(name)
        if sid is None:
            if (now - mtime) >= _PARTIAL_GRACE_SECONDS:
                reclaimable.append((fp, sz))
            continue
        if sid in active_stage_ids:
            continue
        if sid in expired_stage_ids or (now - mtime) >= _PARTIAL_GRACE_SECONDS:
            reclaimable.append((fp, sz))
    return reclaimable


def _scan_gpu_results(owner_id: str, active_job_ids: set[str]) -> tuple[list[tuple[Path, int, float]], list[Path]]:
    root = (settings.data_dir / "gpu-results" / owner_id).resolve()
    if not root.is_dir() or root.is_symlink():
        return [], []
    reclaimable_files: list[tuple[Path, int, float]] = []
    reclaimable_dirs: list[Path] = []
    for child in root.iterdir():
        if child.is_symlink():
            continue
        if child.is_dir():
            if child.name in active_job_ids:
                continue
            reclaimable_dirs.append(child)
            reclaimable_files.extend(_iter_regular_files(child))
        elif child.is_file():
            size, ok_flag = _safe_stat_size(child)
            if ok_flag:
                reclaimable_files.append((child, size, 0.0))
    return reclaimable_files, reclaimable_dirs


def _scan_temp_and_orphans(
    owner_id: str,
    known_asset_paths: set[Path],
    active_execution_ids: set[str],
    active_scratch_names: set[str],
    *,
    now: float,
    st=None,
) -> dict[str, Any]:
    orphan_candidates: list[tuple[Path, Path, int]] = []
    artifact_candidates: list[tuple[str, Path, Path, int]] = []
    scratch_dirs: list[tuple[Path, int, int]] = []  # (dir_path, bytes, file_count)

    # 1. Orphan files under assets/<owner_id> (including stale .partial files)
    owner_assets_root = (settings.data_dir / "assets" / owner_id).resolve()
    for fp, size, mtime in _iter_regular_files(owner_assets_root):
        try:
            resolved = fp.resolve()
        except OSError:
            continue
        if resolved in known_asset_paths:
            continue
        if fp.name.endswith(".partial") and (now - mtime) < _PARTIAL_GRACE_SECONDS:
            continue
        orphan_candidates.append((fp, resolved, size))

    # 2. Reclaimable artifacts under assets/artifacts (owned by owner_id and not active)
    artifacts_root = (settings.data_dir / "assets" / "artifacts").resolve()
    seen_artifact_paths: set[Path] = set()
    if artifacts_root.is_dir() and not artifacts_root.is_symlink():
        for entry in artifacts_root.iterdir():
            if entry.is_symlink() or not entry.is_file() or not entry.name.endswith(".json"):
                continue
            try:
                meta = json.loads(entry.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(meta, dict):
                continue
            if meta.get("owner_id") != owner_id:
                continue
            exec_id = str(meta.get("execution_id") or "")
            if exec_id and exec_id in active_execution_ids:
                continue
            if entry.name.endswith(".e2ee.json"):
                key = entry.name[: -len(".e2ee.json")]
                for suffix in (".e2ee.bin", ".e2ee.tmp", ".e2ee.json"):
                    candidate = artifacts_root / f"{key}{suffix}"
                    if candidate.is_file() and not candidate.is_symlink():
                        resolved_cand = candidate.resolve()
                        if resolved_cand in seen_artifact_paths:
                            continue
                        sz, ok_flag = _safe_stat_size(candidate)
                        if ok_flag:
                            seen_artifact_paths.add(resolved_cand)
                            artifact_candidates.append((exec_id, resolved_cand, candidate, sz))
                continue
            key = entry.stem
            # Also reclaim any orphaned E2EE staging files paired with this inactive artifact key
            # (e.g., if .e2ee.json was deleted earlier while .e2ee.bin remained on disk).
            if not (artifacts_root / f"{key}.e2ee.json").exists():
                for suffix in (".e2ee.bin", ".e2ee.tmp"):
                    candidate = artifacts_root / f"{key}{suffix}"
                    if candidate.is_file() and not candidate.is_symlink():
                        resolved_cand = candidate.resolve()
                        if resolved_cand in seen_artifact_paths:
                            continue
                        sz, ok_flag = _safe_stat_size(candidate)
                        if ok_flag:
                            seen_artifact_paths.add(resolved_cand)
                            artifact_candidates.append((exec_id, resolved_cand, candidate, sz))
            data_candidate = (artifacts_root / f"{key}.data").resolve()
            if data_candidate in known_asset_paths:
                continue
            for suffix in (".data", ".tmp", ".json"):
                candidate = artifacts_root / f"{key}{suffix}"
                if candidate.is_file() and not candidate.is_symlink():
                    resolved_cand = candidate.resolve()
                    if resolved_cand in seen_artifact_paths:
                        continue
                    sz, ok_flag = _safe_stat_size(candidate)
                    if ok_flag:
                        seen_artifact_paths.add(resolved_cand)
                        artifact_candidates.append((exec_id, data_candidate, candidate, sz))

    # Re-confirm against DB AFTER disk scan so concurrent uploads are never classified as orphans.
    fresh_known = _load_known_asset_paths(st, owner_id) if (st is not None and (orphan_candidates or artifact_candidates)) else known_asset_paths
    orphan_files: list[tuple[Path, int]] = [
        (fp, size) for fp, resolved, size in orphan_candidates if resolved not in fresh_known
    ]
    artifact_files: list[tuple[Path, int]] = [
        (candidate, sz)
        for _exec_id, data_candidate, candidate, sz in artifact_candidates
        if data_candidate not in fresh_known
    ]
    artifact_meta: dict[Path, tuple[str, Path]] = {
        candidate: (exec_id, data_candidate)
        for exec_id, data_candidate, candidate, _sz in artifact_candidates
        if data_candidate not in fresh_known
    }

    # 3. Inactive model-scratch transfer directories
    scratch_root = Path(os.getenv("MODEL_LIBRARY_SCRATCH", str(settings.data_dir / "model-scratch"))).resolve()
    if scratch_root.is_dir() and not scratch_root.is_symlink():
        for entry in scratch_root.iterdir():
            if entry.is_symlink() or not entry.is_dir():
                continue
            if not entry.name.startswith("transfer-"):
                continue
            if entry.name in active_scratch_names:
                continue
            try:
                st_info = entry.lstat()
                if (now - st_info.st_mtime) < _SCRATCH_GRACE_SECONDS:
                    continue
            except OSError:
                continue
            nested = _iter_regular_files(entry)
            dir_bytes = sum(sz for _, sz, _ in nested)
            scratch_dirs.append((entry, dir_bytes, max(1, len(nested))))

    llm_stage_files = _scan_llm_stage_files(st, owner_id, now)

    # 4. Orphaned train-import-tmp/<import_id> directories (never touch active uploading/queued/processing imports)
    train_import_orphan_dirs: list[tuple[Path, int, int]] = []
    train_tmp_root = (settings.data_dir / "train-import-tmp").resolve()
    if train_tmp_root.is_dir() and not train_tmp_root.is_symlink():
        active_train_imports: set[str] | None = None
        if st is not None:
            try:
                from .gpu.train_repository import TrainRepository

                active_train_imports = TrainRepository(st).list_active_import_ids()
            except Exception:
                active_train_imports = None
        if active_train_imports is not None:
            for entry in train_tmp_root.iterdir():
                if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
                    continue
                if entry.name in active_train_imports:
                    continue
                try:
                    st_info = entry.lstat()
                    if (now - st_info.st_mtime) < _SCRATCH_GRACE_SECONDS:
                        continue
                except OSError:
                    continue
                nested = _iter_regular_files(entry)
                dir_bytes = sum(sz for _, sz, _ in nested)
                train_import_orphan_dirs.append((entry, dir_bytes, max(1, len(nested))))

    # 5. Orphaned/terminal drive-encryption-staging/<scope>/<job_id> directories
    # (never touch queued/running/paused migration jobs; fail closed on DB error)
    drive_enc_staging_orphan_dirs: list[tuple[Path, int, int]] = []
    from .gpu.drive_encryption_jobs_db import (
        active_staging_job_ids as active_drive_enc_staging_job_ids,
    )
    from .gpu.drive_encryption_jobs_db import (
        staging_root_dir as drive_enc_staging_root_dir,
    )

    enc_staging_root = drive_enc_staging_root_dir()
    if not enc_staging_root.is_symlink() and enc_staging_root.is_dir():
        active_enc_jobs: set[str] | None = None
        if st is not None:
            try:
                active_enc_jobs = active_drive_enc_staging_job_ids(st)
            except Exception:
                active_enc_jobs = None
        if active_enc_jobs is not None:
            for scope_dir in enc_staging_root.iterdir():
                if scope_dir.is_symlink() or not scope_dir.is_dir() or scope_dir.name.startswith("."):
                    continue
                for job_dir in scope_dir.iterdir():
                    if job_dir.is_symlink() or not job_dir.is_dir() or job_dir.name.startswith("."):
                        continue
                    if job_dir.name in active_enc_jobs:
                        continue
                    try:
                        st_info = job_dir.lstat()
                        newest_mtime = float(st_info.st_mtime)
                    except OSError:
                        continue
                    nested = _iter_regular_files(job_dir)
                    for _, _, f_mtime in nested:
                        if f_mtime > newest_mtime:
                            newest_mtime = f_mtime
                    if (now - newest_mtime) < _SCRATCH_GRACE_SECONDS:
                        continue
                    dir_bytes = sum(sz for _, sz, _ in nested)
                    drive_enc_staging_orphan_dirs.append((job_dir, dir_bytes, max(1, len(nested))))

    # 6. Orphaned/terminal migration-staging/<job_id> directories for cross-account migration
    # (never touch queued/preparing/running/paused/post-cutover jobs; fail closed on DB error)
    drive_acct_mig_staging_orphan_dirs: list[tuple[Path, int, int]] = []
    from .gpu.drive_account_migration_jobs_db import (
        account_migration_staging_root_dir,
        active_account_migration_staging_job_ids,
    )

    acct_mig_staging_root = account_migration_staging_root_dir()
    if not acct_mig_staging_root.is_symlink() and acct_mig_staging_root.is_dir():
        active_acct_mig_jobs: set[str] | None = None
        if st is not None:
            try:
                active_acct_mig_jobs = active_account_migration_staging_job_ids(st)
            except Exception:
                active_acct_mig_jobs = None
        if active_acct_mig_jobs is not None:
            for job_dir in acct_mig_staging_root.iterdir():
                if job_dir.is_symlink() or not job_dir.is_dir() or job_dir.name.startswith("."):
                    continue
                if job_dir.name in active_acct_mig_jobs:
                    continue
                try:
                    st_info = job_dir.lstat()
                    newest_mtime = float(st_info.st_mtime)
                except OSError:
                    continue
                nested = _iter_regular_files(job_dir)
                for _, _, f_mtime in nested:
                    if f_mtime > newest_mtime:
                        newest_mtime = f_mtime
                if (now - newest_mtime) < _SCRATCH_GRACE_SECONDS:
                    continue
                dir_bytes = sum(sz for _, sz, _ in nested)
                drive_acct_mig_staging_orphan_dirs.append((job_dir, dir_bytes, max(1, len(nested))))

    total_bytes = (
        sum(sz for _, sz in orphan_files)
        + sum(sz for _, sz in artifact_files)
        + sum(sz for _, sz, _ in scratch_dirs)
        + sum(sz for _, sz in llm_stage_files)
        + sum(sz for _, sz, _ in train_import_orphan_dirs)
        + sum(sz for _, sz, _ in drive_enc_staging_orphan_dirs)
        + sum(sz for _, sz, _ in drive_acct_mig_staging_orphan_dirs)
    )
    total_count = (
        len(orphan_files)
        + len(artifact_files)
        + sum(cnt for _, _, cnt in scratch_dirs)
        + len(llm_stage_files)
        + sum(cnt for _, _, cnt in train_import_orphan_dirs)
        + sum(cnt for _, _, cnt in drive_enc_staging_orphan_dirs)
        + sum(cnt for _, _, cnt in drive_acct_mig_staging_orphan_dirs)
    )
    return {
        "orphan_files": orphan_files,
        "artifact_files": artifact_files,
        "artifact_meta": artifact_meta,
        "scratch_dirs": scratch_dirs,
        "llm_stage_files": llm_stage_files,
        "train_import_orphan_dirs": train_import_orphan_dirs,
        "drive_enc_staging_orphan_dirs": drive_enc_staging_orphan_dirs,
        "drive_acct_mig_staging_orphan_dirs": drive_acct_mig_staging_orphan_dirs,
        "total_bytes": total_bytes,
        "total_count": total_count,
    }


def _build_local_storage_state(st, owner_id: str, *, now: float | None = None) -> dict[str, Any]:
    current = time.time() if now is None else now
    raw_assets = st.list("assets", owner_id)
    known_asset_ids = {str(a["id"]) for a in raw_assets}
    protections = _collect_active_protections(st, owner_id, known_asset_ids, raw_assets)
    protected_asset_ids = protections["protected_asset_ids"]

    known_asset_paths: set[Path] = set()
    outputs_favorite: list[tuple[dict, Path, int]] = []
    outputs_unfavorited: list[tuple[dict, Path, int]] = []
    uploaded_local_originals: list[tuple[dict, Path, int]] = []
    reference_uploads: list[tuple[dict, Path, int]] = []
    diagnostic_assets: list[tuple[dict, Path, int]] = []
    missing_disk_assets = 0
    offloaded_asset_count = 0

    for asset in raw_assets:
        try:
            fp = asset_path(asset)
        except ValueError:
            continue
        known_asset_paths.add(fp)
        disk_size, exists = _safe_stat_size(fp)
        is_offloaded = asset.get("local_offloaded") is True
        if is_offloaded:
            offloaded_asset_count += 1
        elif not exists:
            missing_disk_assets += 1
        if _is_diagnostic_asset(asset):
            diagnostic_assets.append((asset, fp, disk_size))
        elif _is_generated_asset(asset):
            if asset.get("favorite") is True:
                outputs_favorite.append((asset, fp, disk_size))
            else:
                outputs_unfavorited.append((asset, fp, disk_size))
            if not is_offloaded and exists and _is_uploaded_imgbed_image(asset):
                uploaded_local_originals.append((asset, fp, disk_size))
        else:
            reference_uploads.append((asset, fp, disk_size))
            if not is_offloaded and exists and _is_uploaded_imgbed_image(asset):
                uploaded_local_originals.append((asset, fp, disk_size))

    thumb_files = _scan_thumb_caches(owner_id)
    preview_files = _scan_preview_caches(now=current)
    reverse_thumb_files = _scan_reverse_thumbs(owner_id)
    llm_generations_all = st.list("llm_generations", owner_id)
    llm_running_ids = {str(g["id"]) for g in llm_generations_all if g.get("state") == "running"}
    llm_thumb_files = [
        item for item in _scan_llm_thumbs(owner_id)
        if not any(item[0].name.startswith(f"{gid}_") for gid in llm_running_ids)
    ]
    train_sample_thumb_files = _scan_train_sample_thumbs(owner_id)
    llm_generations_terminal = [g for g in llm_generations_all if g.get("state") != "running"]
    pinned_thumb_files = _iter_regular_files(pinned_thumb_dir()) + _iter_regular_files(native_pinned_thumb_root())
    pinned_thumb_bytes = sum(sz for _, sz, _ in pinned_thumb_files)
    gpu_result_files, gpu_result_dirs = _scan_gpu_results(owner_id, protections["active_job_ids"])
    temp_orphans = _scan_temp_and_orphans(
        owner_id,
        known_asset_paths,
        protections["active_execution_ids"],
        protections["active_scratch_names"],
        now=current,
        st=st,
    )
    db_info = _sqlite_storage_info(st)

    data_root = settings.data_dir.resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    try:
        du = shutil.disk_usage(data_root)
        disk = {
            "total_bytes": int(du.total),
            "used_bytes": int(du.used),
            "free_bytes": int(du.free),
            "used_percent": round((du.used / du.total) * 100, 1) if du.total > 0 else 0.0,
        }
    except OSError:
        disk = {
            "total_bytes": 0,
            "used_bytes": 0,
            "free_bytes": 0,
            "used_percent": 0.0,
        }

    fav_bytes = sum(sz for _, _, sz in outputs_favorite)
    unfav_bytes = sum(sz for _, _, sz in outputs_unfavorited)
    ref_bytes = sum(sz for _, _, sz in reference_uploads)
    diag_bytes = sum(sz for _, _, sz in diagnostic_assets) + sum(sz for _, sz, _ in gpu_result_files)
    diag_count = len(diagnostic_assets) + len(gpu_result_files)
    thumb_bytes = sum(sz for _, sz, _ in thumb_files)
    preview_bytes = sum(sz for _, sz, _ in preview_files)
    preview_limit_mb = max(1, int(settings.native_preview_cache_mb))
    reverse_thumb_bytes = sum(sz for _, sz, _ in reverse_thumb_files)
    llm_thumb_bytes = sum(sz for _, sz, _ in llm_thumb_files)
    train_sample_thumb_bytes = sum(sz for _, sz, _ in train_sample_thumb_files)
    temp_bytes = temp_orphans["total_bytes"]
    db_bytes = db_info["total_bytes"]

    categories = [
        {
            "key": "outputs_favorite",
            "label": "本地作品（已收藏）",
            "description": "你标星收藏的 Studio 生成图片与视频，受保护不会被按天清理",
            "bytes": fav_bytes,
            "count": len(outputs_favorite),
            "cleanable": False,
        },
        {
            "key": "outputs_unfavorited",
            "label": "本地作品（未收藏）",
            "description": "未收藏的 Studio 生成作品，可按保留天数与项目选择性清理",
            "bytes": unfav_bytes,
            "count": len(outputs_unfavorited),
            "cleanable": True,
        },
        {
            "key": "reference_uploads",
            "label": "上传与参考素材",
            "description": "手动上传或从原生图库导入的参考图/音视频，不会被自动清理",
            "bytes": ref_bytes,
            "count": len(reference_uploads),
            "cleanable": False,
        },
        {
            "key": "diagnostics",
            "label": "诊断与任务元数据",
            "description": "系统冒烟诊断 JSON 与已完成任务的本地 gpu-results 记录",
            "bytes": diag_bytes,
            "count": diag_count,
            "cleanable": True,
        },
        {
            "key": "thumb_cache",
            "label": "缩略图缓存",
            "description": "Studio 与原生图库本地 WebP 缩略图缓存，清空后按需自动重建",
            "bytes": thumb_bytes,
            "count": len(thumb_files),
            "cleanable": True,
        },
        {
            "key": "preview_cache",
            "label": "高清预览缓存",
            "description": f"原生图库 1600px WebP 高清预览本地缓存（全站自动 LRU 上限 {preview_limit_mb} MB），清空后按需自动重建",
            "bytes": preview_bytes,
            "count": len(preview_files),
            "cleanable": True,
        },
        {
            "key": "reverse_thumbs",
            "label": "图片反推历史缩略图",
            "description": "图片反推历史任务的低清 WebP 缩略图，清理后保留提示词文本",
            "bytes": reverse_thumb_bytes,
            "count": len(reverse_thumb_files),
            "cleanable": True,
        },
        {
            "key": "llm_thumbs",
            "label": "提示词助手附图缩略图",
            "description": "提示词助手历史记录的 400px 去 EXIF 私有缩略图，清理后保留提示词文本",
            "bytes": llm_thumb_bytes,
            "count": len(llm_thumb_files),
            "cleanable": True,
        },
        {
            "key": "train_sample_thumbs",
            "label": "炼丹样图与热力图缩略图",
            "description": "炼丹工作台验证样图与热力图的 512px 去 EXIF 私有缩略图，清理后不影响 Drive 原图与模型",
            "bytes": train_sample_thumb_bytes,
            "count": len(train_sample_thumb_files),
            "cleanable": True,
        },
        {
            "key": "temp_and_orphans",
            "label": "临时与孤立残留",
            "description": "已结束任务的产物中转分块、过期 LLM 临时附图、非活跃模型传输/加密迁移临时目录与孤立磁盘文件",
            "bytes": temp_bytes,
            "count": temp_orphans["total_count"],
            "cleanable": True,
        },
        {
            "key": "database",
            "label": "SQLite 数据库",
            "description": "任务、工作流、作品索引与加密凭据（含 WAL/SHM 日志文件）",
            "bytes": db_bytes,
            "count": 1 if db_info["supported"] else 0,
            "cleanable": False,
        },
    ]

    uploaded_local_bytes = sum(sz for _, _, sz in uploaded_local_originals)
    uploaded_local_stripped_count = sum(
        1 for asset, _, _ in uploaded_local_originals if (asset.get("imgbed") or {}).get("upload_mode") == "stripped"
    )
    studio_total_bytes = sum(cat["bytes"] for cat in categories) + pinned_thumb_bytes
    safe_reclaimable_bytes = (
        thumb_bytes
        + preview_bytes
        + reverse_thumb_bytes
        + llm_thumb_bytes
        + train_sample_thumb_bytes
        + temp_bytes
        + diag_bytes
        + db_info["reclaimable_bytes"]
    )

    summary = {
        "scanned_at": current,
        "disk": disk,
        "studio_total_bytes": studio_total_bytes,
        "safe_reclaimable_bytes": safe_reclaimable_bytes,
        "preview_cache_limit_bytes": preview_limit_mb * 1024 * 1024,
        "unfavorited_bytes": unfav_bytes,
        "unfavorited_count": len(outputs_unfavorited),
        "uploaded_local_bytes": uploaded_local_bytes,
        "uploaded_local_count": len(uploaded_local_originals),
        "uploaded_local_stripped_count": uploaded_local_stripped_count,
        "offloaded_asset_count": offloaded_asset_count,
        "pinned_thumb_bytes": pinned_thumb_bytes,
        "protected_asset_count": len(protected_asset_ids),
        "missing_disk_assets": missing_disk_assets,
        "categories": categories,
        "database": db_info,
        "llm_generations_count": len(llm_generations_terminal),
    }
    return {
        "summary": summary,
        "outputs_unfavorited": outputs_unfavorited,
        "uploaded_local_originals": uploaded_local_originals,
        "diagnostic_assets": diagnostic_assets,
        "gpu_result_files": gpu_result_files,
        "gpu_result_dirs": gpu_result_dirs,
        "thumb_files": thumb_files,
        "preview_files": preview_files,
        "reverse_thumb_files": reverse_thumb_files,
        "llm_thumb_files": llm_thumb_files,
        "train_sample_thumb_files": train_sample_thumb_files,
        "llm_generations_terminal": llm_generations_terminal,
        "temp_orphans": temp_orphans,
        "protected_asset_ids": protected_asset_ids,
        "now": current,
    }


def get_local_storage_overview(st, owner_id: str) -> dict[str, Any]:
    return _build_local_storage_state(st, owner_id)["summary"]


def _validate_cleanup_request(action: str, older_than_days: int | None) -> tuple[str, int]:
    if action not in _CLEANUP_ACTIONS:
        raise APIError("VALIDATION_ERROR", "不支持的本地清理操作类型", 422)
    days = 30
    if action == "unfavorited_outputs":
        if older_than_days is None:
            days = 30
        elif isinstance(older_than_days, bool) or not isinstance(older_than_days, int) or not (0 <= older_than_days <= _MAX_OLDER_THAN_DAYS):
            raise APIError("VALIDATION_ERROR", f"older_than_days 必须为 0~{_MAX_OLDER_THAN_DAYS} 的整数", 422)
        else:
            days = older_than_days
    return action, days


def _select_unfavorited_targets(
    state: dict[str, Any],
    *,
    older_than_days: int,
) -> tuple[list[tuple[dict, Path, int]], int]:
    now = state["now"]
    cutoff = now - older_than_days * 86400.0 if older_than_days > 0 else None
    protected = state["protected_asset_ids"]
    targets: list[tuple[dict, Path, int]] = []
    protected_skipped = 0
    for asset, fp, disk_size in state["outputs_unfavorited"]:
        if cutoff is not None:
            created_epoch = _parse_iso_epoch(asset.get("created_at"))
            if created_epoch is None or created_epoch > cutoff:
                continue
        if str(asset["id"]) in protected:
            protected_skipped += 1
            continue
        targets.append((asset, fp, disk_size))
    return targets, protected_skipped


def _select_uploaded_local_targets(
    state: dict[str, Any],
) -> tuple[list[tuple[dict, Path, int]], int]:
    protected = state["protected_asset_ids"]
    targets: list[tuple[dict, Path, int]] = []
    protected_skipped = 0
    for asset, fp, disk_size in state["uploaded_local_originals"]:
        if str(asset["id"]) in protected:
            protected_skipped += 1
            continue
        targets.append((asset, fp, disk_size))
    return targets, protected_skipped


def preview_local_storage_cleanup(
    st,
    owner_id: str,
    *,
    action: str,
    older_than_days: int | None = None,
) -> dict[str, Any]:
    action, days = _validate_cleanup_request(action, older_than_days)
    state = _build_local_storage_state(st, owner_id)
    warnings: list[str] = []
    samples: list[dict[str, Any]] = []
    protected_skipped = 0
    favorite_count = 0
    stripped_only_count = 0

    if action == "thumb_cache":
        files = state["thumb_files"]
        item_count = len(files)
        reclaimable_bytes = sum(sz for _, sz, _ in files)
        samples = [{"name": fp.name, "bytes": sz} for fp, sz, _ in files[:8]]
    elif action == "preview_cache":
        files = state["preview_files"]
        item_count = len(files)
        reclaimable_bytes = sum(sz for _, sz, _ in files)
        samples = [{"name": fp.name, "bytes": sz, "kind": "preview_cache"} for fp, sz, _ in files[:8]]
        warnings.append("仅清理本地 1600px 高清预览 WebP 缓存，不影响列表缩略图与 Drive 原图；下次点开大图时按需重建。")
    elif action == "reverse_thumbs":
        files = state["reverse_thumb_files"]
        item_count = len(files)
        reclaimable_bytes = sum(sz for _, sz, _ in files)
        samples = [{"name": fp.name, "bytes": sz, "kind": "reverse_thumb"} for fp, sz, _ in files[:8]]
        warnings.append("仅清理反推历史缩略图，保留反推提示词文本与任务记录。")
    elif action == "llm_thumbs":
        files = state["llm_thumb_files"]
        item_count = len(files)
        reclaimable_bytes = sum(sz for _, sz, _ in files)
        samples = [{"name": fp.name, "bytes": sz, "kind": "llm_thumb"} for fp, sz, _ in files[:8]]
        warnings.append("仅清理提示词助手附图历史缩略图，保留生成文本与历史记录。")
    elif action == "train_sample_thumbs":
        files = state["train_sample_thumb_files"]
        item_count = len(files)
        reclaimable_bytes = sum(sz for _, sz, _ in files)
        samples = [{"name": fp.name, "bytes": sz, "kind": "train_sample_thumb"} for fp, sz, _ in files[:8]]
        warnings.append("仅清理本地 512px 炼丹验证样图与热力图缩略图，不影响 Google Drive 原图与模型。")
    elif action == "llm_history":
        gens = state["llm_generations_terminal"]
        item_count = len(gens)
        target_prefixes = tuple(f"{g['id']}_" for g in gens)
        thumb_map_bytes = sum(
            sz for fp, sz, _ in state["llm_thumb_files"]
            if target_prefixes and fp.name.startswith(target_prefixes)
        )
        reclaimable_bytes = thumb_map_bytes
        samples = [
            {"id": g["id"], "name": str(g.get("user_input") or g.get("preset_name") or g["id"])[:60], "bytes": 0, "kind": "llm_generation"}
            for g in gens[:8]
        ]
        warnings.append("将删除已结束的提示词助手历史记录并级联清理其附图缩略图（运行中的任务会被自动跳过）。")
    elif action == "temp_and_orphans":
        temp = state["temp_orphans"]
        item_count = temp["total_count"]
        reclaimable_bytes = temp["total_bytes"]
        for fp, sz in temp["orphan_files"][:4]:
            samples.append({"name": fp.name, "bytes": sz, "kind": "orphan"})
        for fp, sz in temp["artifact_files"][:2]:
            samples.append({"name": fp.name, "bytes": sz, "kind": "artifact"})
        for fp, sz in temp.get("llm_stage_files", [])[:2]:
            samples.append({"name": fp.name, "bytes": sz, "kind": "llm_stage"})
        for dp, sz, _ in temp["scratch_dirs"][:2]:
            samples.append({"name": dp.name, "bytes": sz, "kind": "scratch"})
        for dp, sz, _ in temp.get("drive_enc_staging_orphan_dirs", [])[:2]:
            samples.append({"name": dp.name, "bytes": sz, "kind": "drive_encryption_staging"})
        for dp, sz, _ in temp.get("drive_acct_mig_staging_orphan_dirs", [])[:2]:
            samples.append({"name": dp.name, "bytes": sz, "kind": "drive_account_migration_staging"})
    elif action == "diagnostics":
        diag_assets = state["diagnostic_assets"]
        gpu_files = state["gpu_result_files"]
        item_count = len(diag_assets) + len(gpu_files)
        reclaimable_bytes = sum(sz for _, _, sz in diag_assets) + sum(sz for _, sz, _ in gpu_files)
        for asset, _, sz in diag_assets[:5]:
            samples.append({"name": str(asset.get("filename") or asset["id"]), "bytes": sz, "kind": "diagnostic_asset"})
        for fp, sz, _ in gpu_files[:3]:
            samples.append({"name": f"{fp.parent.name}/{fp.name}", "bytes": sz, "kind": "gpu_result"})
    elif action == "uploaded_local_originals":
        targets, protected_skipped = _select_uploaded_local_targets(state)
        item_count = len(targets)
        reclaimable_bytes = sum(sz for _, _, sz in targets)
        favorite_count = sum(1 for asset, _, _ in targets if asset.get("favorite") is True)
        stripped_only_count = sum(
            1 for asset, _, _ in targets if (asset.get("imgbed") or {}).get("upload_mode") == "stripped"
        )
        samples = [
            {
                "id": asset["id"],
                "name": str(asset.get("filename") or asset["id"]),
                "bytes": sz,
                "kind": "stripped" if (asset.get("imgbed") or {}).get("upload_mode") == "stripped" else "original",
                "created_at": asset.get("created_at"),
            }
            for asset, _, sz in targets[:8]
        ]
        if protected_skipped > 0:
            warnings.append(f"已自动跳过 {protected_skipped} 件正被运行中任务引用的作品。")
        if favorite_count > 0:
            warnings.append(f"默认包含 {favorite_count} 件已收藏作品：仅删除本地原图并保留持久化缩略图与图床外链，不会删除作品记录。")
        if stripped_only_count > 0:
            warnings.append(
                f"提示：其中 {stripped_only_count} 件在图床保存的是「去元数据版」，删除本地原图后将无法从图片文件恢复 PNG 内嵌工作流，但作品库中的提示词与生成参数仍会保留。"
            )
        warnings.append("清理前会先生成受保护的本地 WebP 缩略图（不会被清空缩略图缓存误删），后续可随时在作品详情点击「从图床拉回本地」。")
    else:  # unfavorited_outputs
        targets, protected_skipped = _select_unfavorited_targets(state, older_than_days=days)
        item_count = len(targets)
        reclaimable_bytes = sum(sz for _, _, sz in targets)
        samples = [
            {
                "id": asset["id"],
                "name": str(asset.get("filename") or asset["id"]),
                "bytes": sz,
                "created_at": asset.get("created_at"),
            }
            for asset, _, sz in targets[:8]
        ]
        if protected_skipped > 0:
            warnings.append(f"已自动跳过 {protected_skipped} 件正被运行中任务引用的作品。")
        warnings.append("已收藏作品与上传/导入的参考素材不会被删除；删除后无法恢复。")

    result: dict[str, Any] = {
        "action": action,
        "older_than_days": days if action == "unfavorited_outputs" else None,
        "item_count": item_count,
        "reclaimable_bytes": reclaimable_bytes,
        "protected_skipped_count": protected_skipped,
        "samples": samples,
        "warnings": warnings,
    }
    if action == "uploaded_local_originals":
        result["favorite_count"] = favorite_count
        result["stripped_only_count"] = stripped_only_count
    return result


def _prune_empty_dirs(root: Path, *, stop_at: Path) -> None:
    try:
        cur = root.resolve()
        boundary = stop_at.resolve()
        while cur != boundary and cur.is_relative_to(boundary):
            if not cur.is_dir() or any(cur.iterdir()):
                break
            cur.rmdir()
            cur = cur.parent
    except OSError:
        pass


def execute_local_storage_cleanup(
    st,
    owner_id: str,
    *,
    action: str,
    older_than_days: int | None = None,
) -> dict[str, Any]:
    action, days = _validate_cleanup_request(action, older_than_days)
    state = _build_local_storage_state(st, owner_id)
    deleted_count = 0
    freed_bytes = 0
    skipped_count = 0
    skipped_reasons: list[str] = []

    if action == "thumb_cache":
        for fp, sz, _ in state["thumb_files"]:
            try:
                fp.unlink(missing_ok=True)
                deleted_count += 1
                freed_bytes += sz
            except OSError:
                skipped_count += 1

    elif action == "preview_cache":
        preview_root = (settings.data_dir / "native-preview-cache").resolve()
        for fp, sz, _ in state["preview_files"]:
            try:
                fp.unlink(missing_ok=True)
                deleted_count += 1
                freed_bytes += sz
                _prune_empty_dirs(fp.parent, stop_at=preview_root)
            except OSError:
                skipped_count += 1

    elif action == "reverse_thumbs":
        repo = Repository(st)
        failed_count = 0
        for fp, sz, _ in state["reverse_thumb_files"]:
            try:
                fp.unlink(missing_ok=True)
            except OSError:
                skipped_count += 1
                failed_count += 1
                continue
            deleted_count += 1
            freed_bytes += sz
            job_id = fp.stem
            try:
                job = repo.get("jobs", job_id, owner_id)
                if job and isinstance(job.get("reverse_request"), dict):
                    req_data = dict(job["reverse_request"])
                    summary = dict(req_data.get("source_summary") or {})
                    if summary.get("has_thumbnail"):
                        summary["has_thumbnail"] = False
                        req_data["source_summary"] = summary
                        repo.update("jobs", job_id, {"reverse_request": req_data}, owner_id)
            except Exception:
                pass
        if failed_count > 0:
            skipped_reasons.append(f"有 {failed_count} 张反推缩略图未能删除，已保留原任务标记待重试。")

    elif action == "train_sample_thumbs":
        owner_hash = hashlib.sha256(owner_id.encode()).hexdigest()
        thumb_root = settings.data_dir.resolve() / "train-sample-thumbs" / owner_hash
        for fp, sz, _ in state["train_sample_thumb_files"]:
            try:
                fp.unlink(missing_ok=True)
                deleted_count += 1
                freed_bytes += sz
                _prune_empty_dirs(fp.parent, stop_at=thumb_root)
            except OSError:
                skipped_count += 1

    elif action == "llm_thumbs":
        deleted_names: set[str] = set()
        affected_gen_ids: set[str] = set()
        running_ids_now = {
            str(g["id"])
            for g in st.list("llm_generations", owner_id)
            if g.get("state") == "running"
        }
        for fp, sz, _ in state["llm_thumb_files"]:
            gen_prefix = fp.name.rsplit("_", 1)[0] if "_" in fp.name else ""
            if gen_prefix and gen_prefix in running_ids_now:
                skipped_count += 1
                continue
            try:
                fp.unlink(missing_ok=True)
                deleted_count += 1
                freed_bytes += sz
                deleted_names.add(fp.name)
                if gen_prefix:
                    affected_gen_ids.add(gen_prefix)
            except OSError:
                skipped_count += 1
        for gid in affected_gen_ids:
            try:
                gen = st.get("llm_generations", gid, owner_id)
                if not gen or gen.get("state") == "running":
                    continue
                imgs = gen.get("attached_images")
                if not isinstance(imgs, list):
                    continue
                changed = False
                next_imgs = []
                for img in imgs:
                    if isinstance(img, dict) and img.get("thumb_relpath"):
                        if Path(str(img["thumb_relpath"])).name in deleted_names:
                            next_img = dict(img)
                            next_img["thumb_relpath"] = ""
                            next_imgs.append(next_img)
                            changed = True
                            continue
                    next_imgs.append(img)
                if changed:
                    st.update("llm_generations", gid, {"attached_images": next_imgs}, owner_id)
            except Exception:
                pass

    elif action == "llm_history":
        from .llm_image_prep import delete_generation_thumbs

        gens = state["llm_generations_terminal"]
        thumb_by_gen: dict[str, list[tuple[Path, int]]] = {}
        for fp, sz, _ in state["llm_thumb_files"]:
            gen_prefix = fp.name.rsplit("_", 1)[0] if "_" in fp.name else ""
            if gen_prefix:
                thumb_by_gen.setdefault(gen_prefix, []).append((fp, sz))
        for g in gens:
            try:
                fresh = st.get("llm_generations", g["id"], owner_id)
                if not fresh or fresh.get("state") == "running":
                    skipped_count += 1
                    continue
                st.delete("llm_generations", g["id"], owner_id)
                deleted_count += 1
                candidates = thumb_by_gen.get(str(g["id"]), [])
                delete_generation_thumbs(owner_id, g["id"])
                for fp, fsz in candidates:
                    if not fp.exists():
                        freed_bytes += fsz
            except (OSError, KeyError):
                skipped_count += 1

    elif action == "temp_and_orphans":
        temp = state["temp_orphans"]
        owner_assets_root = (settings.data_dir / "assets" / owner_id).resolve()
        llm_stage_files = temp.get("llm_stage_files", [])
        fresh_stage_sets = _load_llm_stage_sets(st, owner_id, time.time()) if llm_stage_files else (set(), set())
        fresh_stage_ids = fresh_stage_sets[0] if fresh_stage_sets is not None else None
        for fp, sz in llm_stage_files:
            if fresh_stage_ids is None:
                skipped_count += 1
                continue
            sid = _llm_stage_id_for_filename(fp.name)
            if sid is not None and sid in fresh_stage_ids:
                skipped_count += 1
                continue
            try:
                fp.unlink(missing_ok=True)
                deleted_count += 1
                freed_bytes += sz
            except OSError:
                skipped_count += 1
        fresh_known_paths = (
            _load_known_asset_paths(st, owner_id)
            if (temp["orphan_files"] or temp["artifact_files"])
            else set()
        )
        for fp, sz in temp["orphan_files"]:
            try:
                if fp.resolve() in fresh_known_paths:
                    skipped_count += 1
                    continue
                fp.unlink(missing_ok=True)
                deleted_count += 1
                freed_bytes += sz
                _prune_empty_dirs(fp.parent, stop_at=owner_assets_root)
            except OSError:
                skipped_count += 1

        fresh_active_exec_ids = (
            _collect_active_protections(st, owner_id, set())["active_execution_ids"]
            if temp["artifact_files"]
            else set()
        )
        artifact_meta = temp.get("artifact_meta") or {}
        for fp, sz in temp["artifact_files"]:
            try:
                exec_id, data_candidate = artifact_meta.get(fp, ("", fp.resolve()))
                if (exec_id and exec_id in fresh_active_exec_ids) or (data_candidate in fresh_known_paths):
                    skipped_count += 1
                    continue
                fp.unlink(missing_ok=True)
                deleted_count += 1
                freed_bytes += sz
            except OSError:
                skipped_count += 1

        if temp["scratch_dirs"]:
            with transfer_lock() as acquired:
                if not acquired:
                    skipped_count += sum(cnt for _, _, cnt in temp["scratch_dirs"])
                    skipped_reasons.append("模型后台传输正在进行，已自动跳过 model-scratch 清理。")
                else:
                    for dp, sz, cnt in temp["scratch_dirs"]:
                        try:
                            shutil.rmtree(dp)
                            deleted_count += cnt
                            freed_bytes += sz
                        except OSError:
                            skipped_count += cnt

        train_orphan_dirs = temp.get("train_import_orphan_dirs") or []
        if train_orphan_dirs:
            try:
                from .gpu.train_repository import TrainRepository

                fresh_active_imports = TrainRepository(st).list_active_import_ids()
            except Exception:
                fresh_active_imports = None
            for dp, sz, cnt in train_orphan_dirs:
                if fresh_active_imports is None or dp.name in fresh_active_imports:
                    skipped_count += cnt
                    continue
                try:
                    shutil.rmtree(dp)
                    deleted_count += cnt
                    freed_bytes += sz
                except OSError:
                    skipped_count += cnt

        enc_staging_orphan_dirs = temp.get("drive_enc_staging_orphan_dirs") or []
        if enc_staging_orphan_dirs:
            from .gpu.drive_encryption_jobs_db import (
                active_staging_job_ids as active_drive_enc_staging_job_ids,
            )
            from .gpu.drive_encryption_jobs_db import remove_staging_directory

            try:
                fresh_active_enc_jobs = active_drive_enc_staging_job_ids(st)
            except Exception:
                fresh_active_enc_jobs = None
            for dp, sz, cnt in enc_staging_orphan_dirs:
                if dp.is_symlink() or fresh_active_enc_jobs is None or dp.name in fresh_active_enc_jobs:
                    skipped_count += cnt
                    continue
                try:
                    remove_staging_directory(dp, prune_scope=True)
                    deleted_count += cnt
                    freed_bytes += sz
                except OSError:
                    skipped_count += cnt

        acct_mig_staging_orphan_dirs = temp.get("drive_acct_mig_staging_orphan_dirs") or []
        if acct_mig_staging_orphan_dirs:
            from .gpu.drive_account_migration_jobs_db import (
                active_account_migration_staging_job_ids,
                remove_account_migration_staging_directory,
            )

            try:
                fresh_active_acct_mig_jobs = active_account_migration_staging_job_ids(st)
            except Exception:
                fresh_active_acct_mig_jobs = None
            for dp, sz, cnt in acct_mig_staging_orphan_dirs:
                if (
                    dp.is_symlink()
                    or fresh_active_acct_mig_jobs is None
                    or dp.name in fresh_active_acct_mig_jobs
                ):
                    skipped_count += cnt
                    continue
                try:
                    remove_account_migration_staging_directory(dp)
                    deleted_count += cnt
                    freed_bytes += sz
                except OSError:
                    skipped_count += cnt

    elif action == "diagnostics":
        repo = Repository(st)
        for asset, _, sz in state["diagnostic_assets"]:
            try:
                with asset_mutation_lock(owner_id, asset["id"]):
                    if active_staged_input_assets(repo, owner_id, [asset["id"]]):
                        skipped_count += 1
                        continue
                    _delete_asset(repo, asset, staged_checked=True)
                deleted_count += 1
                freed_bytes += sz
            except (OSError, KeyError):
                skipped_count += 1
        for dp in state["gpu_result_dirs"]:
            nested = _iter_regular_files(dp)
            dir_bytes = sum(sz for _, sz, _ in nested)
            try:
                shutil.rmtree(dp)
                deleted_count += len(nested)
                freed_bytes += dir_bytes
            except OSError:
                skipped_count += len(nested)

    elif action == "uploaded_local_originals":
        from .imgbed_routes import open_optional_client, verify_asset_remote_copy

        targets, protected_skipped = _select_uploaded_local_targets(state)
        skipped_count += protected_skipped
        if protected_skipped > 0:
            skipped_reasons.append(f"已跳过 {protected_skipped} 件正被活跃任务引用的作品。")
        owner_assets_root = (settings.data_dir / "assets" / owner_id).resolve()
        fresh_protections = (
            _collect_active_protections(
                st,
                owner_id,
                {str(a["id"]) for a, _, _ in targets},
                [a for a, _, _ in targets],
            )
            if targets
            else {"protected_asset_ids": set()}
        )
        fresh_protected = fresh_protections["protected_asset_ids"]
        remote_unverified_skipped = 0
        repo = Repository(st)
        with open_optional_client(st, owner_id) as client_bundle:
            for asset, fp, sz in targets:
                try:
                    if str(asset["id"]) in fresh_protected:
                        skipped_count += 1
                        continue
                    with asset_mutation_lock(owner_id, str(asset["id"])):
                        fresh_asset = st.get("assets", asset["id"], owner_id)
                        if (
                            fresh_asset is None
                            or fresh_asset.get("local_offloaded") is True
                            or not _is_uploaded_imgbed_image(fresh_asset)
                            or not fp.is_file()
                            or active_staged_input_assets(repo, owner_id, [asset["id"]])
                        ):
                            skipped_count += 1
                            continue
                        if not verify_asset_remote_copy(
                            st,
                            owner_id,
                            fresh_asset,
                            client_bundle=client_bundle,
                        ):
                            skipped_count += 1
                            remote_unverified_skipped += 1
                            continue
                        # Step 1: persist protected WebP thumbnail BEFORE removing local original.
                        thumb_fp = create_pinned_thumb_from_path(fresh_asset, fp)
                        thumb_size, _ = _safe_stat_size(thumb_fp)
                        # Step 2: mark offloaded in DB before unlinking original.
                        st.update(
                            "assets",
                            asset["id"],
                            {
                                "local_offloaded": True,
                                "local_offloaded_at": utc_isoformat(utcnow()),
                            },
                            owner_id,
                        )
                        # Step 3: remove local original & duplicate volatile thumb cache.
                        delete_asset_file(fresh_asset)
                        _delete_asset_thumbs(fresh_asset)
                        _prune_empty_dirs(fp.parent, stop_at=owner_assets_root)
                        deleted_count += 1
                        freed_bytes += max(0, sz - thumb_size)
                except (OSError, ValueError, KeyError):
                    skipped_count += 1
        if remote_unverified_skipped > 0:
            skipped_reasons.append(
                f"已跳过 {remote_unverified_skipped} 件远端图床校验未通过或已失效的作品，本地原图已保留。"
            )

    else:  # unfavorited_outputs
        repo = Repository(st)
        targets, protected_skipped = _select_unfavorited_targets(state, older_than_days=days)
        skipped_count += protected_skipped
        if protected_skipped > 0:
            skipped_reasons.append(f"已跳过 {protected_skipped} 件正被活跃任务引用的作品。")
        owner_assets_root = (settings.data_dir / "assets" / owner_id).resolve()
        fresh_protections = (
            _collect_active_protections(
                st,
                owner_id,
                {str(a["id"]) for a, _, _ in targets},
                [a for a, _, _ in targets],
            )
            if targets
            else {"protected_asset_ids": set()}
        )
        fresh_protected = fresh_protections["protected_asset_ids"]
        for asset, fp, sz in targets:
            try:
                if str(asset["id"]) in fresh_protected:
                    skipped_count += 1
                    continue
                with asset_mutation_lock(owner_id, str(asset["id"])):
                    fresh_asset = st.get("assets", asset["id"], owner_id)
                    if (
                        fresh_asset is None or fresh_asset.get("favorite") is True
                        or active_staged_input_assets(repo, owner_id, [asset["id"]])
                    ):
                        skipped_count += 1
                        continue
                    _delete_asset(repo, fresh_asset, staged_checked=True)
                    _prune_empty_dirs(fp.parent, stop_at=owner_assets_root)
                    deleted_count += 1
                    freed_bytes += sz
            except (OSError, KeyError):
                skipped_count += 1

    fresh = get_local_storage_overview(st, owner_id)
    return {
        "action": action,
        "deleted_count": deleted_count,
        "freed_bytes": freed_bytes,
        "skipped_count": skipped_count,
        "skipped_reasons": skipped_reasons,
        "overview": fresh,
    }


def vacuum_local_sqlite(st, owner_id: str) -> dict[str, Any]:
    db_path = _sqlite_db_path(st)
    if db_path is None:
        raise APIError("SQLITE_ONLY", "仅本地文件 SQLite 数据库支持在线空间回收（VACUUM）", 409)
    before_info = _sqlite_storage_info(st)
    before_bytes = before_info["total_bytes"]
    with st.admission_lock() as acquired:
        if not acquired:
            raise APIError("SCHEDULER_BUSY", "后台调度繁忙，请稍后再执行数据库空间回收", 503, True)
        with st.db_lock():
            st.engine.dispose()
            conn = sqlite3.connect(str(db_path), timeout=20.0, isolation_level=None)
            try:
                conn.execute("PRAGMA busy_timeout=20000")
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                conn.execute("VACUUM")
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error as exc:
                raise APIError("SQLITE_VACUUM_FAILED", f"SQLite 空间回收失败：{str(exc)[:180]}", 500, True) from exc
            finally:
                conn.close()
    after_info = _sqlite_storage_info(st)
    after_bytes = after_info["total_bytes"]
    return {
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "freed_bytes": max(0, before_bytes - after_bytes),
        "reclaimable_bytes_after": after_info["reclaimable_bytes"],
        "overview": get_local_storage_overview(st, owner_id),
    }


def build_sqlite_snapshot_spool(st):
    """Create a verified consistent SQLite online backup and copy it into a bounded spool."""
    db_path = _sqlite_db_path(st)
    if db_path is None:
        raise APIError("SQLITE_ONLY", "仅本地文件 SQLite 支持网页端快照下载；PostgreSQL 请使用 pg_dump -Fc", 409)
    if not db_path.is_file():
        raise APIError("NOT_FOUND", "数据库文件不存在", 404)

    spool = open_zip_spool()
    try:
        with tempfile.TemporaryDirectory(prefix="studio-db-snap-") as tmp_dir:
            snapshot_path = Path(tmp_dir) / "studio.db"
            source = sqlite3.connect(str(db_path), timeout=30.0)
            target = sqlite3.connect(str(snapshot_path))
            try:
                source.backup(target)
                check = target.execute("PRAGMA integrity_check").fetchone()
                if not check or check[0] != "ok":
                    raise APIError("SNAPSHOT_VERIFY_FAILED", "数据库快照完整性校验失败", 500)
            except sqlite3.Error as exc:
                raise APIError("SNAPSHOT_FAILED", f"生成数据库快照失败：{str(exc)[:180]}", 500, True) from exc
            finally:
                target.close()
                source.close()

            with snapshot_path.open("rb") as src:
                while True:
                    chunk = src.read(STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    spool.write(chunk)
        return spool
    except BaseException:
        spool.close()
        raise
