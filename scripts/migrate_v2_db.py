#!/usr/bin/env python3
"""One-time migration CLI from v1 (Creation + Native) studio.db to v2 (Native-unified) schema.

IMPORTANT:
  v2 removes the legacy "Studio 作品" (local Studio gallery) UI tab. Before upgrading
  from v1 to v2, users should export or migrate any legacy Studio images/videos
  (via v1 batch ZIP download, CloudFlare-ImgBed upload, or backing up `data/assets/`).
  See `docs/MIGRATION_V2.md` for full pre-upgrade instructions.

Usage:
  # Dry run (inspect what will be migrated / cleaned without writing):
  PYTHONPATH=api uv run python scripts/migrate_v2_db.py --source ./data/studio.db --dry-run

  # Migrate to a new clean database file:
  PYTHONPATH=api uv run python scripts/migrate_v2_db.py --source ./data/studio.db --target ./data/studio-v2.db

  # Migrate in-place (automatically creates a timestamped backup next to the DB):
  PYTHONPATH=api uv run python scripts/migrate_v2_db.py --source ./data/studio.db --in-place
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

# Ensure api/ is importable when invoked from repo root.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_API_DIR = _REPO_ROOT / "api"
if str(_API_DIR) not in sys.path:
    sys.path.insert(0, str(_API_DIR))

from app.db import Base, Store  # noqa: E402
from app.gpu.repository import Repository  # noqa: E402

RETIRED_TABLES = (
    "creation_api_keys",
    "gpu_models",
    "gpu_workflows",
    "gpu_batches",
    "gpu_presets",
    "gpu_model_dependencies",
    "projects",
)

RETIRED_SETTING_PREFIXES = (
    "creation-workflow-prefs:",
    "creation-workflow-prefs-",
    "creation-api:",
    "creation-api-config:",
    "creation_api_config:",
    "creation-output-transport:",
    "creation_output_transport:",
    "fixed-prompts:",
    "fixed_prompts:",
)

RETIRED_SETTING_IDS = frozenset({
    "creation_api_config",
    "creation_output_transport",
})

RETIRED_SETTING_KINDS = frozenset({
    "fixed_prompts",
})

TARGET_ALEMBIC_REVISION = "0015_v2_cleanup"

_POOL_TABLES = ("gpu_instances", "gpu_leases", "gpu_jobs")

_CREATION_DATA_KEYS_TO_STRIP = (
    "creation_runtime",
    "creation_fingerprint",
    "creation_api",
    "creation_existing_only",
    "creation_body_hash",
    "creation_key_id",
    "ephemeral_standby",
    "transfer_state",
    "transfer_from_pool",
    "transfer_to_pool",
    "transfer_operation_id",
)


def _normalize_pool_in_payload(table: str, payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    changed = False
    out = dict(payload)

    for key in _CREATION_DATA_KEYS_TO_STRIP:
        if key in out:
            out.pop(key, None)
            changed = True

    pool = out.get("instance_pool")
    if isinstance(pool, str):
        norm = pool.strip().lower()
        if norm == "ephemeral":
            is_cpu_transfer = bool(
                out.get("model_transfer")
                or out.get("job_kind") == "model_transfer"
                or (isinstance(out.get("snapshot"), dict) and out["snapshot"].get("model_transfer"))
            )
            out["instance_pool"] = "cpu_transfer" if is_cpu_transfer else "native"
            changed = True
        elif norm == "creation":
            if out.get("job_kind") == "image_reverse":
                out["instance_pool"] = "reverse"
            else:
                out["instance_pool"] = "legacy_creation"
            changed = True

    if table == "gpu_instances" and out.get("state") == "transferring":
        out["state"] = "unknown"
        changed = True

    return out, changed


def _parse_json_object(raw_data: Any) -> dict[str, Any] | None:
    if isinstance(raw_data, dict):
        return raw_data
    if isinstance(raw_data, (str, bytes, bytearray)):
        try:
            parsed = json.loads(raw_data)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _is_retired_setting(setting_id: str, raw_data: Any = None) -> bool:
    if setting_id in RETIRED_SETTING_IDS:
        return True
    if any(setting_id.startswith(prefix) for prefix in RETIRED_SETTING_PREFIXES):
        return True
    parsed = _parse_json_object(raw_data)
    if parsed is not None:
        kind = parsed.get("kind")
        if isinstance(kind, str) and kind in RETIRED_SETTING_KINDS:
            return True
    return False


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def _count_legacy_studio_media_assets(conn: sqlite3.Connection) -> int:
    if not _table_exists(conn, "assets"):
        return 0
    cols = _table_columns(conn, "assets")
    if "data" not in cols:
        return 0
    count = 0
    for row in conn.execute("SELECT data FROM assets"):
        payload = _parse_json_object(row["data"])
        if not payload:
            continue
        if not (payload.get("source_job_id") or payload.get("gpu_job_id")):
            continue
        mime = str(payload.get("mime") or "").lower()
        if mime == "application/json":
            continue
        count += 1
    return count


def _count_rows(conn: sqlite3.Connection, table: str) -> int:
    if not _table_exists(conn, table):
        return 0
    return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def migrate_database(
    source_path: Path,
    *,
    target_path: Path | None = None,
    in_place: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    source = source_path.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"源数据库不存在: {source}")
    if in_place and target_path is not None:
        raise ValueError("--in-place 与 --target 不能同时指定")
    if not dry_run and not in_place and target_path is None:
        raise ValueError("必须指定 --target 或 --in-place（或使用 --dry-run）")

    src_uri = f"file:{quote(source.as_posix(), safe='/')}?mode=ro"
    src_conn = sqlite3.connect(src_uri, uri=True)
    src_conn.row_factory = sqlite3.Row
    try:
        integrity = src_conn.execute("PRAGMA integrity_check").fetchone()[0]
        if str(integrity).lower() != "ok":
            raise RuntimeError(f"源数据库完整性校验失败: {integrity}")

        src_tables = {
            row[0]
            for row in src_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }

        retired_counts = {table: _count_rows(src_conn, table) for table in RETIRED_TABLES if table in src_tables}

        retired_settings_count = 0
        if "settings" in src_tables:
            settings_cols = _table_columns(src_conn, "settings")
            has_data = "data" in settings_cols
            query = "SELECT id, data FROM settings" if has_data else "SELECT id FROM settings"
            for row in src_conn.execute(query):
                if _is_retired_setting(str(row["id"]), row["data"] if has_data else None):
                    retired_settings_count += 1

        legacy_studio_media_count = _count_legacy_studio_media_assets(src_conn)

        report: dict[str, Any] = {
            "source": str(source),
            "dry_run": dry_run,
            "retired_tables_dropped": retired_counts,
            "retired_settings_dropped": retired_settings_count,
            "legacy_studio_media_assets": legacy_studio_media_count,
            "tables_migrated": {},
            "rows_normalized": {},
            "target": None,
            "backup": None,
            "alembic_revision": TARGET_ALEMBIC_REVISION,
        }

        if dry_run:
            v2_schema_tables = set(Base.metadata.tables.keys()) - set(RETIRED_TABLES)
            for table in sorted((src_tables & v2_schema_tables) - {"alembic_version"}):
                count = _count_rows(src_conn, table)
                if table == "settings":
                    count -= retired_settings_count
                report["tables_migrated"][table] = count
            return report

        if in_place:
            final_target = source
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup_path = source.with_name(f"{source.stem}.v1-backup-{stamp}{source.suffix}")
            work_dir = Path(tempfile.mkdtemp(prefix="studio-v2-migrate-", dir=str(source.parent)))
            staging_path = work_dir / source.name
        else:
            final_target = target_path.expanduser().resolve()
            if final_target == source:
                raise ValueError("--target 不能与 --source 相同，请改用 --in-place")
            final_target.parent.mkdir(parents=True, exist_ok=True)
            backup_path = None
            work_dir = Path(tempfile.mkdtemp(prefix="studio-v2-migrate-", dir=str(final_target.parent)))
            staging_path = work_dir / final_target.name

        try:
            # 1. Initialize clean v2 schema via SQLAlchemy metadata only (defer Repository bootstrap until after data copy).
            store = Store(f"sqlite:///{staging_path}")
            store.engine.dispose()

            dst_conn = sqlite3.connect(str(staging_path))
            try:
                dst_conn.execute("PRAGMA foreign_keys=OFF")
                for retired in RETIRED_TABLES:
                    dst_conn.execute(f'DROP TABLE IF EXISTS "{retired}"')
                dst_tables = {
                    row[0]
                    for row in dst_conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                    ).fetchall()
                } - set(RETIRED_TABLES)

                # 2. Copy all retained tables using intersection of columns.
                for table in sorted(dst_tables):
                    if table not in src_tables:
                        report["tables_migrated"][table] = 0
                        continue
                    src_cols = _table_columns(src_conn, table)
                    dst_cols = _table_columns(dst_conn, table)
                    shared_cols = [c for c in dst_cols if c in src_cols]
                    if not shared_cols:
                        report["tables_migrated"][table] = 0
                        continue

                    cols_sql = ", ".join(f'"{c}"' for c in shared_cols)
                    placeholders = ", ".join("?" for _ in shared_cols)
                    insert_sql = f'INSERT OR REPLACE INTO "{table}" ({cols_sql}) VALUES ({placeholders})'

                    migrated = 0
                    normalized = 0
                    batch: list[tuple[Any, ...]] = []
                    for row in src_conn.execute(f'SELECT {cols_sql} FROM "{table}"'):
                        values = {c: row[c] for c in shared_cols}
                        if table == "settings" and _is_retired_setting(
                            str(values.get("id") or ""), values.get("data")
                        ):
                            continue
                        row_changed = False
                        if table in _POOL_TABLES and "data" in values and values["data"] is not None:
                            raw_data = values["data"]
                            try:
                                parsed = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
                            except Exception:
                                parsed = None
                            if isinstance(parsed, dict):
                                new_payload, changed = _normalize_pool_in_payload(table, parsed)
                                if table == "gpu_instances" and values.get("state") == "transferring":
                                    if new_payload.get("state") != "unknown":
                                        new_payload["state"] = "unknown"
                                        changed = True
                                if changed:
                                    row_changed = True
                                    values["data"] = json.dumps(new_payload, ensure_ascii=False)
                        if table == "gpu_instances" and values.get("state") == "transferring":
                            values["state"] = "unknown"
                            row_changed = True
                        if row_changed:
                            normalized += 1
                        batch.append(tuple(values[c] for c in shared_cols))
                        migrated += 1
                        if len(batch) >= 500:
                            dst_conn.executemany(insert_sql, batch)
                            batch.clear()
                    if batch:
                        dst_conn.executemany(insert_sql, batch)
                    report["tables_migrated"][table] = migrated
                    if normalized:
                        report["rows_normalized"][table] = normalized

                # 3. Record Alembic head revision so future `alembic upgrade head` is clean.
                dst_conn.execute(
                    "CREATE TABLE IF NOT EXISTS alembic_version (version_num VARCHAR(32) NOT NULL, CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num))"
                )
                dst_conn.execute("DELETE FROM alembic_version")
                dst_conn.execute(
                    "INSERT INTO alembic_version (version_num) VALUES (?)",
                    (TARGET_ALEMBIC_REVISION,),
                )
                dst_conn.commit()
            finally:
                dst_conn.close()

            # 3b. Run Repository post-copy bootstrap on populated data, then remove any retired tables recreated by metadata and VACUUM.
            post_store = Store(f"sqlite:///{staging_path}")
            Repository(post_store)
            post_store.engine.dispose()

            final_conn = sqlite3.connect(str(staging_path))
            try:
                for retired in RETIRED_TABLES:
                    final_conn.execute(f'DROP TABLE IF EXISTS "{retired}"')
                final_conn.commit()
                final_conn.execute("VACUUM")
                dst_integrity = final_conn.execute("PRAGMA integrity_check").fetchone()[0]
                if str(dst_integrity).lower() != "ok":
                    raise RuntimeError(f"目标数据库完整性校验失败: {dst_integrity}")
            finally:
                final_conn.close()

            # 4. Commit atomically.
            if in_place and backup_path is not None:
                # Copy source (including WAL snapshot via sqlite backup API for consistency).
                b_conn = sqlite3.connect(str(backup_path))
                try:
                    src_conn.backup(b_conn)
                finally:
                    b_conn.close()
                src_conn.close()
                for suffix in ("-wal", "-shm"):
                    sidecar = Path(str(source) + suffix)
                    if sidecar.exists():
                        sidecar.unlink()
                os.replace(staging_path, final_target)
                report["backup"] = str(backup_path)
            else:
                for suffix in ("-wal", "-shm"):
                    sidecar = Path(str(final_target) + suffix)
                    if sidecar.exists():
                        sidecar.unlink()
                os.replace(staging_path, final_target)
            report["target"] = str(final_target)
            return report
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
    finally:
        try:
            src_conn.close()
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="将旧版 studio.db 一键迁移为 v2 原生统一架构数据库")
    parser.add_argument("--source", required=True, help="旧版 SQLite 数据库路径（如 ./data/studio.db）")
    parser.add_argument("--target", help="输出的新版数据库路径（与 --in-place 二选一）")
    parser.add_argument("--in-place", action="store_true", help="原地替换（会自动在同一目录创建时间戳备份）")
    parser.add_argument("--dry-run", action="store_true", help="仅预检统计，不写入任何文件")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出迁移报告")
    args = parser.parse_args()

    result = migrate_database(
        Path(args.source),
        target_path=Path(args.target) if args.target else None,
        in_place=args.in_place,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        mode = "预检 (--dry-run)" if result["dry_run"] else "迁移完成"
        print(f"=== Studio DB v1 -> v2 {mode} ===")
        print(f"源库: {result['source']}")
        if result["target"]:
            print(f"目标库: {result['target']}")
        if result["backup"]:
            print(f"自动备份: {result['backup']}")
        print(f"Alembic 版本: {result['alembic_revision']}")
        print(f"已移除旧表: {result['retired_tables_dropped']}")
        print(f"已清理旧创作配置项: {result['retired_settings_dropped']}")
        if result["rows_normalized"]:
            print(f"已规范化历史记录: {result['rows_normalized']}")
        non_empty = {k: v for k, v in result["tables_migrated"].items() if v > 0}
        print(f"保留并迁移的非空表 ({len(non_empty)} 张): {non_empty}")
        legacy_media = int(result.get("legacy_studio_media_assets") or 0)
        if legacy_media > 0:
            print(
                f"\n[重要提醒] 检测到源库包含 {legacy_media} 件旧版「Studio 作品」本地媒体记录。"
                "v2 已移除前端「Studio 作品」页签，请确保在升级前已通过旧版批量导出 ZIP 或备份 data/assets/ 完成数据迁移"
                "（迁移脚本不会删除磁盘原图，详见 docs/MIGRATION_V2.md）。"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
