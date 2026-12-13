"""Pure-stdlib builder and verifier for the read-only SQLite prompt library index.

This module intentionally uses only the Python standard library so it can run
inside a minimal Docker build stage before application dependencies are installed,
as well as inside the API process for development-mode cache rebuilds.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote as url_quote

PROMPT_INDEX_FORMAT_VERSION = "1"
REQUIRED_TABLES = frozenset({"meta", "translations", "tags", "aliases"})


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file, or return 'missing' if absent."""
    if not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_source_fingerprint(csv_path: Path, builtin_path: Path) -> dict[str, str]:
    """Compute deterministic source hashes and combined index fingerprint."""
    csv_sha = sha256_file(csv_path)
    builtin_sha = sha256_file(builtin_path)
    combined = hashlib.sha256(
        f"v={PROMPT_INDEX_FORMAT_VERSION}\ncsv={csv_sha}\nbuiltin={builtin_sha}\n".encode("utf-8")
    ).hexdigest()
    return {
        "format_version": PROMPT_INDEX_FORMAT_VERSION,
        "csv_sha256": csv_sha,
        "builtin_sha256": builtin_sha,
        "source_fingerprint": combined,
    }


def load_tags_csv(csv_path: Path) -> list[tuple[str, int, int, list[str], str]]:
    """Parse Danbooru bilingual CSV with the exact ordering and normalization of memory mode."""
    tags: list[tuple[str, int, int, list[str], str]] = []
    if not csv_path.is_file():
        return tags
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if not row or not row[0].strip():
                continue
            tag = row[0].strip()
            cat = int(row[1]) if len(row) >= 2 and row[1].strip().isdigit() else 0
            count = int(row[2]) if len(row) >= 3 and row[2].strip().isdigit() else 0
            aliases = [a.strip().lower() for a in row[3].split(",") if a.strip()] if len(row) >= 4 else []
            zh = row[4].strip() if len(row) >= 5 else ""
            if zh == tag:
                zh = ""
            tags.append((tag, cat, count, aliases, zh))
    # Python's Timsort is stable: preserves original CSV order on count ties.
    tags.sort(key=lambda x: x[2], reverse=True)
    return tags


def load_builtin_zh(builtin_path: Path) -> dict[str, str]:
    """Parse builtin prompt Chinese mapping JSON with exact memory-mode semantics."""
    if not builtin_path.is_file():
        return {}
    raw = json.loads(builtin_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    return {str(k).lower(): str(v) for k, v in raw.items()}


def build_zh_map(
    tag_rows: list[tuple[str, int, int, list[str], str]],
    builtin_zh: dict[str, str],
) -> dict[str, str]:
    """Build exact ordered translation mapping matching prompt_library.get_zh_map()."""
    mapping: dict[str, str] = {}
    for tag, _cat, _count, aliases, zh in tag_rows:
        if zh:
            tag_l = tag.lower()
            mapping[tag_l] = zh
            for alias in aliases:
                mapping.setdefault(alias, zh)
    for key, zh in builtin_zh.items():
        mapping.setdefault(key, zh)
    return mapping


def _sqlite_ro_uri(path: Path, *, immutable: bool = False) -> str:
    encoded = url_quote(str(path.resolve()), safe="/:")
    return f"file:{encoded}?mode=ro" + ("&immutable=1" if immutable else "")


def _prefix_upper_bound(prefix: str) -> str | None:
    if not prefix:
        return None
    last = ord(prefix[-1])
    if last >= 0x10FFFF:
        return None
    return prefix[:-1] + chr(last + 1)


def build_prompt_index(
    csv_path: Path,
    builtin_path: Path,
    output_path: Path,
    *,
    verify_full_mapping: bool = True,
    verify_queries: bool = True,
    require_sources: bool = True,
) -> dict[str, Any]:
    """Build a read-only SQLite prompt index atomically via temp file + rename."""
    started = time.perf_counter()
    if require_sources:
        if not csv_path.is_file():
            raise FileNotFoundError(f"CSV source not found: {csv_path}")
        if not builtin_path.is_file():
            raise FileNotFoundError(f"Builtin JSON source not found: {builtin_path}")

    fingerprints = compute_source_fingerprint(csv_path, builtin_path)
    tag_rows = load_tags_csv(csv_path)
    builtin_zh = load_builtin_zh(builtin_path)
    zh_map = build_zh_map(tag_rows, builtin_zh)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".{output_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    if tmp_path.exists():
        tmp_path.unlink()

    aliases_count = 0
    try:
        conn = sqlite3.connect(str(tmp_path))
        try:
            conn.execute("PRAGMA page_size = 4096")
            conn.execute("PRAGMA journal_mode = OFF")
            conn.execute("PRAGMA synchronous = OFF")
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.executescript(
                """
                CREATE TABLE meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE translations (
                    ordinal INTEGER PRIMARY KEY,
                    key TEXT NOT NULL,
                    zh TEXT NOT NULL,
                    zh_lower TEXT NOT NULL,
                    in_reverse INTEGER NOT NULL
                );
                CREATE TABLE tags (
                    rank INTEGER PRIMARY KEY,
                    tag TEXT NOT NULL,
                    normalized TEXT NOT NULL,
                    category INTEGER NOT NULL,
                    count INTEGER NOT NULL,
                    zh TEXT NOT NULL,
                    zh_lower TEXT NOT NULL
                );
                CREATE TABLE aliases (
                    rank INTEGER NOT NULL,
                    position INTEGER NOT NULL,
                    normalized TEXT NOT NULL,
                    PRIMARY KEY (rank, position)
                ) WITHOUT ROWID;
                """
            )

            seen_reverse: set[str] = set()
            tr_batch: list[tuple[int, str, str, str, int]] = []
            for ordinal, (k, v) in enumerate(zh_map.items()):
                raw_rev = str(k).strip().lower().replace(" ", "_")
                vs = str(v).strip()
                in_rev = 1 if (k and v and raw_rev not in seen_reverse) else 0
                if in_rev:
                    seen_reverse.add(raw_rev)
                tr_batch.append((ordinal, k, v, vs.lower(), in_rev))
            conn.executemany(
                "INSERT INTO translations(ordinal, key, zh, zh_lower, in_reverse) VALUES (?, ?, ?, ?, ?)",
                tr_batch,
            )

            conn.executemany(
                "INSERT INTO tags(rank, tag, normalized, category, count, zh, zh_lower) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    (rank, tag, tag.lower(), cat, count, zh, zh.lower())
                    for rank, (tag, cat, count, _aliases, zh) in enumerate(tag_rows)
                ),
            )

            alias_rows: list[tuple[int, int, str]] = []
            for rank, (_tag, _cat, _count, aliases, _zh) in enumerate(tag_rows):
                for pos, alias in enumerate(aliases):
                    alias_rows.append((rank, pos, alias))
            aliases_count = len(alias_rows)
            conn.executemany(
                "INSERT INTO aliases(rank, position, normalized) VALUES (?, ?, ?)",
                alias_rows,
            )

            conn.executescript(
                """
                CREATE UNIQUE INDEX idx_translations_key ON translations(key);
                CREATE INDEX idx_tags_norm_cat_rank ON tags(normalized, category, rank);
                CREATE INDEX idx_aliases_norm_rank ON aliases(normalized, rank, position);
                """
            )

            meta_items = {
                **fingerprints,
                "tags_count": str(len(tag_rows)),
                "aliases_count": str(aliases_count),
                "translations_count": str(len(zh_map)),
            }
            conn.executemany(
                "INSERT INTO meta(key, value) VALUES (?, ?)",
                list(meta_items.items()),
            )
            conn.execute("ANALYZE")
            conn.commit()
            conn.execute("VACUUM")
        finally:
            conn.close()

        verify_prompt_index(
            tmp_path,
            csv_path,
            builtin_path,
            expected_tag_rows=tag_rows,
            expected_zh_map=zh_map,
            expected_fingerprints=fingerprints,
            verify_full_mapping=verify_full_mapping,
            verify_queries=verify_queries,
        )

        os.replace(tmp_path, output_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "output_path": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "format_version": PROMPT_INDEX_FORMAT_VERSION,
        "csv_sha256": fingerprints["csv_sha256"],
        "builtin_sha256": fingerprints["builtin_sha256"],
        "source_fingerprint": fingerprints["source_fingerprint"],
        "tags_count": len(tag_rows),
        "aliases_count": aliases_count,
        "translations_count": len(zh_map),
        "elapsed_ms": round(elapsed_ms, 1),
    }


def verify_prompt_index(
    db_path: Path,
    csv_path: Path,
    builtin_path: Path,
    *,
    expected_tag_rows: list[tuple[str, int, int, list[str], str]] | None = None,
    expected_zh_map: dict[str, str] | None = None,
    expected_fingerprints: dict[str, str] | None = None,
    verify_full_mapping: bool = True,
    verify_queries: bool = True,
) -> dict[str, Any]:
    """Verify SQLite integrity, schema, metadata, full mapping parity, and representative queries."""
    if not db_path.is_file():
        raise RuntimeError(f"Prompt index file missing: {db_path}")

    fingerprints = expected_fingerprints or compute_source_fingerprint(csv_path, builtin_path)
    if verify_full_mapping or verify_queries:
        tag_rows = expected_tag_rows if expected_tag_rows is not None else load_tags_csv(csv_path)
        if expected_zh_map is None:
            builtin_zh = load_builtin_zh(builtin_path)
            zh_map = build_zh_map(tag_rows, builtin_zh)
        else:
            zh_map = expected_zh_map
    else:
        tag_rows = expected_tag_rows or []
        zh_map = expected_zh_map or {}

    conn = sqlite3.connect(_sqlite_ro_uri(db_path, immutable=False), uri=True)
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA cache_size = -2048")

        # 1. SQLite integrity check
        integrity_rows = conn.execute("PRAGMA integrity_check").fetchall()
        if integrity_rows != [("ok",)]:
            raise RuntimeError(f"SQLite integrity_check failed: {integrity_rows[:5]}")

        # 2. Required tables check
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        missing_tables = REQUIRED_TABLES - tables
        if missing_tables:
            raise RuntimeError(f"Missing required tables: {sorted(missing_tables)}")

        # 3. Metadata check
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        for k in ("format_version", "csv_sha256", "builtin_sha256", "source_fingerprint"):
            if meta.get(k) != fingerprints[k]:
                raise RuntimeError(f"Meta mismatch for {k}: got {meta.get(k)!r}, expected {fingerprints[k]!r}")

        tags_db_count = int(conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0])
        aliases_db_count = int(conn.execute("SELECT COUNT(*) FROM aliases").fetchone()[0])
        tr_db_count = int(conn.execute("SELECT COUNT(*) FROM translations").fetchone()[0])

        if meta.get("tags_count") != str(tags_db_count):
            raise RuntimeError(f"Meta tags_count mismatch: {meta.get('tags_count')} vs {tags_db_count}")
        if meta.get("aliases_count") != str(aliases_db_count):
            raise RuntimeError(f"Meta aliases_count mismatch: {meta.get('aliases_count')} vs {aliases_db_count}")
        if meta.get("translations_count") != str(tr_db_count):
            raise RuntimeError(f"Meta translations_count mismatch: {meta.get('translations_count')} vs {tr_db_count}")

        # 4. Full mapping item-by-item verification
        if verify_full_mapping:
            expected_aliases_count = sum(len(r[3]) for r in tag_rows)
            if tags_db_count != len(tag_rows):
                raise RuntimeError(f"tags count mismatch: db={tags_db_count} expected={len(tag_rows)}")
            if aliases_db_count != expected_aliases_count:
                raise RuntimeError(f"aliases count mismatch: db={aliases_db_count} expected={expected_aliases_count}")
            if tr_db_count != len(zh_map):
                raise RuntimeError(f"translations count mismatch: db={tr_db_count} expected={len(zh_map)}")

            cur = conn.execute("SELECT ordinal, key, zh FROM translations ORDER BY ordinal ASC")
            checked = 0
            for expected_ord, (exp_key, exp_zh) in enumerate(zh_map.items()):
                row = cur.fetchone()
                if row is None:
                    raise RuntimeError(f"translations truncated at ordinal {expected_ord}")
                db_ord, db_key, db_zh = row
                if db_ord != expected_ord or db_key != exp_key or db_zh != exp_zh:
                    raise RuntimeError(
                        f"translations mismatch at ordinal {expected_ord}: "
                        f"db=({db_ord}, {db_key!r}) expected=({expected_ord}, {exp_key!r})"
                    )
                checked += 1
            if cur.fetchone() is not None:
                raise RuntimeError("translations has unexpected trailing rows")
            cur.close()
            if checked != len(zh_map):
                raise RuntimeError(f"Verified translation count mismatch: {checked} != {len(zh_map)}")

        # 5. Representative query & index plan verification
        if verify_queries:
            indexes = {
                row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
            }
            required_indexes = {"idx_translations_key", "idx_tags_norm_cat_rank", "idx_aliases_norm_rank"}
            missing_indexes = required_indexes - indexes
            if missing_indexes:
                raise RuntimeError(f"Missing required indexes: {sorted(missing_indexes)}")

            if tr_db_count >= 100:
                eqp_tr = " ".join(
                    str(r[-1])
                    for r in conn.execute(
                        "EXPLAIN QUERY PLAN SELECT key, zh FROM translations WHERE key IN (?, ?)",
                        ("1girl", "solo"),
                    ).fetchall()
                )
                if "idx_translations_key" not in eqp_tr:
                    raise RuntimeError(f"translations lookup did not use idx_translations_key: {eqp_tr}")

            if tags_db_count >= 100:
                eqp_tags = " ".join(
                    str(r[-1])
                    for r in conn.execute(
                        "EXPLAIN QUERY PLAN SELECT rank, tag FROM tags "
                        "WHERE normalized >= ? AND normalized < ? ORDER BY rank ASC LIMIT 40",
                        ("1g", "1h"),
                    ).fetchall()
                )
                if "idx_tags_norm_cat_rank" not in eqp_tags:
                    raise RuntimeError(f"tags prefix query did not use idx_tags_norm_cat_rank: {eqp_tags}")

            if aliases_db_count >= 100:
                eqp_alias = " ".join(
                    str(r[-1])
                    for r in conn.execute(
                        "EXPLAIN QUERY PLAN SELECT rank, position, normalized FROM aliases "
                        "WHERE normalized >= ? AND normalized < ? ORDER BY rank ASC, position ASC",
                        ("1g", "1h"),
                    ).fetchall()
                )
                if "idx_aliases_norm_rank" not in eqp_alias:
                    raise RuntimeError(f"aliases prefix query did not use idx_aliases_norm_rank: {eqp_alias}")

            # Verify representative lookups when keys exist in source
            for probe_key in ("1girl", "long_hair", "masterpiece"):
                if probe_key in zh_map:
                    row = conn.execute("SELECT zh FROM translations WHERE key = ?", (probe_key,)).fetchone()
                    if not row or row[0] != zh_map[probe_key]:
                        raise RuntimeError(f"Representative translation probe failed for {probe_key!r}")

            if any(t[0].lower() == "1girl" for t in tag_rows):
                hi = _prefix_upper_bound("1gir")
                hits = conn.execute(
                    "SELECT tag FROM tags WHERE normalized >= ? AND normalized < ? ORDER BY rank ASC LIMIT 10",
                    ("1gir", hi),
                ).fetchall()
                if not any(r[0] == "1girl" for r in hits):
                    raise RuntimeError("Representative prefix suggest probe failed for '1gir'")

            if any(t[1] == 1 and t[0].lower().startswith("cilor") for t in tag_rows):
                hi = _prefix_upper_bound("cilor")
                hits = conn.execute(
                    "SELECT tag, category FROM tags "
                    "WHERE normalized >= ? AND normalized < ? AND category = 1 ORDER BY rank ASC LIMIT 10",
                    ("cilor", hi),
                ).fetchall()
                if not hits or not all(r[1] == 1 for r in hits):
                    raise RuntimeError("Representative artist prefix probe failed for 'cilor'")

            if any("女仆" in v for v in zh_map.values()):
                zh_hits = conn.execute(
                    "SELECT key FROM translations WHERE in_reverse = 1 AND instr(zh_lower, ?) > 0 "
                    "ORDER BY ordinal ASC LIMIT 5",
                    ("女仆",),
                ).fetchall()
                if not zh_hits:
                    raise RuntimeError("Representative reverse Chinese probe failed for '女仆'")

        return {
            "ok": True,
            "tags_count": tags_db_count,
            "aliases_count": aliases_db_count,
            "translations_count": tr_db_count,
            "source_fingerprint": fingerprints["source_fingerprint"],
        }
    finally:
        conn.close()
