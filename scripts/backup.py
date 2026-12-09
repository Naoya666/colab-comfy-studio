"""Consistent SQLite snapshot and private media/config backup without printing secrets."""

import argparse
import hashlib
import json
import os
import sqlite3
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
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


def _sqlite_ro_uri(db: Path) -> str:
    return f"file:{quote(db.resolve().as_posix(), safe='/')}?mode=ro"


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def create_backup(output_dir: Path, *, database_url: str | None = None, data_dir: Path | None = None) -> dict:
    from app.config import settings

    db_url = settings.database_url if database_url is None else database_url
    root_dir = settings.data_dir if data_dir is None else Path(data_dir)
    if not db_url.startswith("sqlite:///"):
        raise SystemExit("PostgreSQL请先使用pg_dump -Fc；不要把运行中的数据库目录直接打包。")
    db = Path(db_url.removeprefix("sqlite:///"))
    if not db.is_file():
        raise SystemExit(
            f"未找到 SQLite 数据库文件：{db}。"
            "若使用 Docker Compose 部署，请在容器内执行备份"
            "（例如 docker compose exec api python scripts/backup.py --output /tmp）。"
        )
    if db.stat().st_size == 0:
        raise SystemExit(f"SQLite 数据库文件为空（0 字节）：{db}，已中止备份。")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = out / ("gpu-studio-" + stamp + ".tgz")

    with tempfile.TemporaryDirectory(prefix="gpu-backup-") as d:
        snapshot = Path(d) / "studio.db"
        with (
            sqlite3.connect(_sqlite_ro_uri(db), uri=True) as source,
            sqlite3.connect(str(snapshot)) as target,
        ):
            source.backup(target)
            if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise SystemExit(f"SQLite 快照完整性校验失败：{db}")
            table_count = target.execute(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchone()[0]
            if table_count <= 0:
                raise SystemExit(f"SQLite 数据库不包含任何业务表（0 张表）：{db}，已中止备份。")

        included_dirs: list[str] = []
        fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            with os.fdopen(fd, "wb") as raw, tarfile.open(fileobj=raw, mode="w:gz") as archive:
                archive.add(snapshot, arcname="studio.db")
                if root_dir.is_dir():
                    for name in BACKUP_DATA_DIRS:
                        child = root_dir / name
                        if child.is_dir():
                            archive.add(child, arcname=name)
                            included_dirs.append(name)
            digest = _sha256_file(dest)
        except BaseException:
            dest.unlink(missing_ok=True)
            raise

    return {
        "path": str(dest.resolve()),
        "sha256": digest,
        "tables": table_count,
        "included_dirs": included_dirs,
        "notice": "含加密业务凭据；主密钥需另行受限备份，未打包.env",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="backups")
    a = p.parse_args()
    result = create_backup(Path(a.output))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
