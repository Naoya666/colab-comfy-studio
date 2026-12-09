"""Staged, verified SQLite and private media/config restore from backup archives."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import zlib
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.parse import quote

BACKUP_DATA_DIRS = (
    "assets",
    "asset-thumbs-pinned",
    "gpu",
    "gpu-results",
    "metadata",
    "prompt_library",
    "wildcards",
    "reverse-thumbs",
    "llm-thumbs",
)
ALLOWED_TOP_LEVEL = frozenset({"studio.db", *BACKUP_DATA_DIRS})


def _sqlite_ro_uri(db: Path) -> str:
    return f"file:{quote(db.resolve().as_posix(), safe='/')}?mode=ro"


def _validate_member(member: tarfile.TarInfo) -> str:
    raw = member.name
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
    if top == "studio.db" and (len(parts) != 1 or not member.isfile()):
        raise SystemExit("备份中的 studio.db 必须是顶层文件，已中止恢复。")
    if top != "studio.db" and len(parts) == 1 and not member.isdir():
        raise SystemExit(f"备份中的 {top} 必须是目录，已中止恢复。")
    return top


def _extract_member(archive: tarfile.TarFile, member: tarfile.TarInfo, directory: Path) -> None:
    if hasattr(tarfile, "data_filter"):
        archive.extract(member, path=directory, filter="data")
        return

    # Some supported Python 3.11 builds have no extraction filters.
    relative = PurePosixPath(member.name)
    if os.name == "nt" and any("\\" in part or ":" in part for part in relative.parts):
        raise tarfile.ReadError(f"无法在 Windows 恢复归档路径：{member.name!r}")
    target = directory.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(directory.resolve()):
        raise tarfile.ReadError(f"归档路径超出暂存目录：{member.name!r}")
    if member.isdir():
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        return

    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with archive.extractfile(member) as source:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as destination:
            shutil.copyfileobj(source, destination)
    os.utime(target, (member.mtime, member.mtime))


class _RestoreTarInfo(tarfile.TarInfo):
    @classmethod
    def fromtarfile(cls, archive):
        try:
            return super().fromtarfile(archive)
        except tarfile.EOFHeaderError:
            if archive.fileobj.read(tarfile.BLOCKSIZE) != bytes(tarfile.BLOCKSIZE):
                raise tarfile.ReadError("tar 结束标记不完整") from None
            raise
        except tarfile.HeaderError as exc:
            raise tarfile.ReadError(f"tar 条目不完整或无效：{exc}") from exc


def _extract_stream(stream: BinaryIO, extract_dir: Path) -> None:
    extracted_count = 0
    try:
        with (
            gzip.GzipFile(fileobj=stream, mode="rb") as decompressed,
            tarfile.open(fileobj=decompressed, mode="r|", tarinfo=_RestoreTarInfo) as archive,
        ):
            for member in archive:
                _validate_member(member)
                _extract_member(archive, member, extract_dir)
                extracted_count += 1
            # Read past the tar padding to make gzip verify its checksum and length.
            while padding := archive.fileobj.read(1024 * 1024):
                if padding.strip(b"\0"):
                    raise tarfile.ReadError("tar 结束标记之后包含非填充数据")
    except (tarfile.TarError, EOFError, OSError, zlib.error) as exc:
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


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _rollback_moves(
    previous: list[tuple[Path, Path]], replacements: list[tuple[Path, Path]],
) -> list[str]:
    errors = []
    for staged, target in reversed(replacements):
        try:
            if not _exists(staged) and _exists(target):
                os.replace(target, staged)
        except OSError as exc:
            errors.append(f"{target}：{exc}")
    for target, saved in reversed(previous):
        try:
            if _exists(saved):
                os.replace(saved, target)
        except OSError as exc:
            errors.append(f"{target}：{exc}")
    return errors


def restore_backup(
    archive: Path | str | None = None,
    *,
    stream: BinaryIO | None = None,
    database_url: str | None = None,
    data_dir: Path | None = None,
) -> dict:
    from app.config import settings
    from app.filelocks import file_lock

    db_url = settings.database_url if database_url is None else database_url
    root_dir = settings.data_dir if data_dir is None else Path(data_dir)
    if not db_url.startswith("sqlite:///"):
        raise SystemExit("PostgreSQL 请使用 pg_restore 恢复；此脚本仅用于 SQLite 数据目录恢复。")
    db_path = Path(db_url.removeprefix("sqlite:///"))

    root_dir.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    stage_dir = Path(tempfile.mkdtemp(prefix=".restore-stage-", dir=root_dir))
    staging_dirs = [stage_dir]
    preserve_staging = False
    extract_dir = stage_dir / "extract"
    previous_dir = stage_dir / "previous"

    try:
        extract_dir.mkdir(mode=0o700)
        previous_dir.mkdir(mode=0o700)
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

        db_previous_dir = previous_dir
        if db_path.parent.resolve() != root_dir.resolve():
            # Keep database renames on its own filesystem, including custom SQLite locations.
            db_stage_dir = Path(tempfile.mkdtemp(prefix=".restore-stage-", dir=db_path.parent))
            staging_dirs.append(db_stage_dir)
            db_previous_dir = db_stage_dir / "previous"
            db_previous_dir.mkdir(mode=0o700)
            shutil.copyfile(staged_db, db_stage_dir / "studio.db")
            staged_db = db_stage_dir / "studio.db"
        staged_db.chmod(0o600)

        previous = [
            (target, db_previous_dir / f"{idx:02d}-{target.name}")
            for idx, target in enumerate((db_path, wal_path, shm_path))
        ]
        previous.extend((root_dir / name, previous_dir / name) for name in BACKUP_DATA_DIRS)
        replacements = [(staged_db, db_path)]
        replacements.extend((extract_dir / name, root_dir / name) for name in restored_dirs)

        with (root_dir / ".restore.lock").open("a+b") as lock_handle, file_lock(lock_handle, blocking=False) as locked:
            if not locked:
                raise SystemExit("数据目录中已有恢复操作正在切换文件，请稍后重试。")
            preserve_staging = True
            try:
                for target, saved in previous:
                    if _exists(target):
                        os.replace(target, saved)
                for staged, target in replacements:
                    os.replace(staged, target)
            except BaseException as exc:
                errors = _rollback_moves(previous, replacements)
                if errors:
                    paths = "、".join(str(path.resolve()) for path in staging_dirs)
                    raise SystemExit(
                        f"恢复失败：{exc}。回滚未完成，已保留暂存目录：{paths}。"
                        f"请保持服务停止并检查 previous 中的原始数据。回滚错误：{'、'.join(errors)}"
                    ) from exc
                preserve_staging = False
                raise

            preserve_staging = False
        return {
            "database": str(db_path.resolve()),
            "data_dir": str(root_dir.resolve()),
            "tables": table_count,
            "restored_dirs": restored_dirs,
        }
    finally:
        if not preserve_staging:
            for path in staging_dirs:
                shutil.rmtree(path, ignore_errors=True)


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
