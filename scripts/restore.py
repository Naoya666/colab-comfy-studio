"""Staged, verified SQLite and private media/config restore from backup archives."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.parse import quote

BACKUP_DATA_DIRS = ("assets", "asset-thumbs-pinned", "gpu", "gpu-results", "metadata")
ALLOWED_TOP_LEVEL = frozenset({"studio.db", *BACKUP_DATA_DIRS})


def _sqlite_ro_uri(db: Path) -> str:
    return f"file:{quote(db.resolve().as_posix(), safe='/')}?mode=ro"


def _validate_member(member: tarfile.TarInfo) -> str:
    raw = member.name.strip()
    if not raw or raw.startswith("/"):
        raise SystemExit(f"备份归档包含非法路径：{member.name!r}，已中止恢复。")
    posix = PurePosixPath(raw)
    parts = [part for part in posix.parts if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise SystemExit(f"备份归档包含越界路径：{member.name!r}，已中止恢复。")
    top = parts[0]
    if top not in ALLOWED_TOP_LEVEL:
        raise SystemExit(f"备份归档包含未受支持的顶层条目：{top!r}，已中止恢复。")
    if member.issym() or member.islnk():
        raise SystemExit(f"备份归档不允许包含链接条目：{member.name!r}，已中止恢复。")
    if not (member.isfile() or member.isdir()):
        raise SystemExit(f"备份归档包含非法文件类型：{member.name!r}，已中止恢复。")
    return top


def _extract_stream(stream: BinaryIO, extract_dir: Path) -> None:
    extracted_count = 0
    try:
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                _validate_member(member)
                archive.extract(member, path=extract_dir, filter="data")
                extracted_count += 1
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise SystemExit(f"读取或解压备份归档失败：{exc}，现有数据未做任何修改。") from exc
    if extracted_count == 0:
        raise SystemExit("备份归档为空，已中止恢复；现有数据未做任何修改。")


def _verify_sqlite_snapshot(db: Path) -> int:
    if not db.is_file() or db.stat().st_size == 0:
        raise SystemExit("备份归档缺少有效的 studio.db，已中止恢复；现有数据未做任何修改。")
    try:
        with sqlite3.connect(_sqlite_ro_uri(db), uri=True) as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()
            if not integrity or integrity[0] != "ok":
                raise SystemExit(f"备份中的 SQLite 完整性校验失败：{integrity}，现有数据未做任何修改。")
            table_count = int(
                conn.execute(
                    "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                ).fetchone()[0]
            )
    except sqlite3.DatabaseError as exc:
        raise SystemExit(f"备份中的 SQLite 数据库无法校验：{exc}，现有数据未做任何修改。") from exc
    if table_count <= 0:
        raise SystemExit("备份中的 SQLite 数据库不包含任何业务表（0 张表），已中止恢复；现有数据未做任何修改。")
    return table_count


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def restore_backup(
    archive: Path | str | None = None,
    *,
    stream: BinaryIO | None = None,
    database_url: str | None = None,
    data_dir: Path | None = None,
) -> dict:
    from app.config import settings

    db_url = settings.database_url if database_url is None else database_url
    root_dir = settings.data_dir if data_dir is None else Path(data_dir)
    if not db_url.startswith("sqlite:///"):
        raise SystemExit("PostgreSQL 请使用 pg_restore 恢复；此脚本仅用于 SQLite 数据目录恢复。")
    db_path = Path(db_url.removeprefix("sqlite:///"))

    root_dir.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    stage_dir = Path(tempfile.mkdtemp(prefix=".restore-stage-", dir=root_dir))
    extract_dir = stage_dir / "extract"
    previous_dir = stage_dir / "previous"
    extract_dir.mkdir(mode=0o700)
    previous_dir.mkdir(mode=0o700)

    try:
        if stream is not None:
            _extract_stream(stream, extract_dir)
        elif archive is None or str(archive) == "-":
            _extract_stream(sys.stdin.buffer, extract_dir)
        else:
            archive_path = Path(archive)
            try:
                with archive_path.open("rb") as fh:
                    _extract_stream(fh, extract_dir)
            except OSError as exc:
                raise SystemExit(
                    f"无法打开备份归档：{archive_path}（{exc}），现有数据未做任何修改。"
                ) from exc

        staged_db = extract_dir / "studio.db"
        table_count = _verify_sqlite_snapshot(staged_db)

        restored_dirs = [name for name in BACKUP_DATA_DIRS if (extract_dir / name).is_dir()]
        wal_path = Path(f"{db_path}-wal")
        shm_path = Path(f"{db_path}-shm")

        existing_targets = [db_path, wal_path, shm_path, *(root_dir / name for name in BACKUP_DATA_DIRS)]
        moved_previous: list[tuple[Path, Path]] = []
        placed_targets: list[Path] = []

        try:
            for idx, target in enumerate(existing_targets):
                if target.exists() or target.is_symlink():
                    backup_slot = previous_dir / f"{idx:02d}-{target.name}"
                    shutil.move(str(target), str(backup_slot))
                    moved_previous.append((target, backup_slot))

            shutil.move(str(staged_db), str(db_path))
            placed_targets.append(db_path)
            for name in restored_dirs:
                dest_dir = root_dir / name
                shutil.move(str(extract_dir / name), str(dest_dir))
                placed_targets.append(dest_dir)
        except BaseException:
            for placed in reversed(placed_targets):
                _remove_path(placed)
            for original, backup_slot in reversed(moved_previous):
                if backup_slot.exists() or backup_slot.is_symlink():
                    shutil.move(str(backup_slot), str(original))
            raise

        # Restrict permissions on restored SQLite file to owner read/write.
        os.chmod(db_path, 0o600)
        return {
            "database": str(db_path.resolve()),
            "data_dir": str(root_dir.resolve()),
            "tables": table_count,
            "restored_dirs": restored_dirs,
        }
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and restore a Studio SQLite backup archive.")
    parser.add_argument(
        "--archive",
        default="-",
        help="Path to backup .tgz archive, or '-' to read from stdin (recommended for Docker Compose).",
    )
    parser.add_argument("--database-url", default=None, help="Optional override for DATABASE_URL.")
    parser.add_argument("--data-dir", default=None, help="Optional override for DATA_DIR.")
    args = parser.parse_args()
    result = restore_backup(
        args.archive,
        database_url=args.database_url,
        data_dir=Path(args.data_dir) if args.data_dir else None,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
