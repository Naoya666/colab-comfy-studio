"""Prompt library domain service: dictionary, favorites, PoseWear catalogs, Danbooru helpers, and Wildcards."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import re
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote as url_quote
from urllib.parse import urlsplit

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from .common import APIError
from .config import settings
from .db import SettingRow, utcnow
from .prompt_index_builder import (
    PROMPT_INDEX_FORMAT_VERSION,
    REQUIRED_TABLES,
    build_prompt_index,
    compute_source_fingerprint,
)

logger = logging.getLogger(__name__)

PROMPT_DATA_DIR = Path(__file__).resolve().parent / "prompt_data"
DANBOORU_CSV_PATH = PROMPT_DATA_DIR / "danbooru_tags_full_zh.csv"
BUILTIN_ZH_PATH = PROMPT_DATA_DIR / "builtin_prompt_zh.json"
DEFAULT_PROMPT_INDEX_PATH = PROMPT_DATA_DIR / "prompt_index.sqlite"
POSEWEAR_DIR = PROMPT_DATA_DIR / "posewear"

DANBOORU_BASE = "https://danbooru.donmai.us"
DANBOORU_UA = "Colab-GPU-Studio/1.0"
DANBOORU_ALLOWED_HOSTS = {"cdn.donmai.us", "danbooru.donmai.us", "safebooru.donmai.us"}
POSEWEAR_ALLOWED_HOSTS = {
    "pwimg.0vo.pro",
    "charadb-2fi.pages.dev",
    "posewear.pages.dev",
    "ai-pose-depth-gallery.pages.dev",
}

DANBOORU_JUNK_GENERAL = {
    "watermark",
    "web_address",
    "twitter_username",
    "patreon_username",
    "artist_name",
    "signature",
    "dated",
    "copyright_notice",
    "text",
    "logo",
    "english_text",
    "japanese_text",
    "chinese_text",
    "korean_text",
    "commentary",
    "commentary_request",
    "translated",
    "translation_request",
    "speech_bubble",
    "comic",
    "4koma",
    "scan",
    "photoshop_(medium)",
    "highres",
    "absurdres",
    "incredibly_absurdres",
    "bad_id",
    "bad_pixiv_id",
    "bad_twitter_id",
    "tagme",
    "artist_request",
    "character_request",
}

_SUGGEST_LIMIT = 20
_SUGGEST_LAYER_CAP = 40
_SUGGEST_SCAN_MAX_ROWS = 150_000
_SUGGEST_SCAN_MAX_MS = 100.0
_PROMPT_INDEX_POOL_MAX_CONNS = 2
_PROMPT_INDEX_CACHE_SIZE_KIB = 2048
_PROMPT_TRANSLATE_BATCH_SIZE = 400
_PROMPT_INDEX_ACQUIRE_TIMEOUT_SECONDS = 30.0
_PROMPT_INDEX_SCAN_BATCH_SIZE = 15_000


class PromptIndexUnavailableError(APIError):
    """Recognizable service error raised when the SQLite prompt index is missing or corrupt."""

    def __init__(self, message: str = "提示词索引不可用，请检查词库索引配置或稍后重试"):
        super().__init__("PROMPT_INDEX_UNAVAILABLE", message, status=503, retryable=True)

_TAGS_LOCK = threading.Lock()
_TAGS_CACHE: dict[str, Any] | None = None
_ZH_LOCK = threading.Lock()
_ZH_MAP: dict[str, str] | None = None
_ZH_REVERSE_CACHE: list[tuple[str, str, str]] | None = None
_BUILTIN_ZH: dict[str, str] | None = None

_POSEWEAR_LOCK = threading.Lock()
_POSEWEAR_CACHE: dict[str, list[dict[str, Any]]] = {}
_CHAR_POOL_CACHE: list[dict[str, Any]] | None = None

_WILDCARD_LOCK = threading.RLock()
_FAV_LOCK = threading.RLock()
_IMAGE_CACHE_LOCK = threading.Lock()

_COVER_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
_RESERVED_CARD_NAMES = {"随机", "顺序", "random", "seq", "sequential"}
_RESERVED_ANGLE_PREFIXES = {"lora", "lyco", "hypernet", "embedding", "ti"}
_NAME_BAD_CHARS = re.compile(r'[/\\:*?"<>|\x00-\x1f]')
_MAX_WILDCARD_NAME_LENGTH = 80


# ---------------------------------------------------------------------------
# Proxy & Disk Image Cache Helpers
# ---------------------------------------------------------------------------


def resolve_proxy_url(kind: str) -> str | None:
    """Resolve outbound proxy URL for Danbooru or PoseWear requests.

    Priority:
      1) Per-upstream env/setting (DANBOORU_PROXY_URL / POSEWEAR_PROXY_URL)
      2) Unified prompt library setting (PROMPT_LIBRARY_PROXY_URL)
      3) Unified application outbound proxy (OUTBOUND_PROXY_URL)
      4) Standard environment (HTTPS_PROXY / HTTP_PROXY)
      5) None (direct connection)
    """
    from .net_proxy import resolve_outbound_proxy

    candidates: list[str] = []
    if kind == "danbooru":
        candidates.append(os.getenv("DANBOORU_PROXY_URL", "") or settings.danbooru_proxy_url)
    elif kind == "posewear":
        candidates.append(os.getenv("POSEWEAR_PROXY_URL", "") or settings.posewear_proxy_url)
    candidates.append(os.getenv("PROMPT_LIBRARY_PROXY_URL", "") or settings.prompt_library_proxy_url)
    outbound = resolve_outbound_proxy("default")
    if outbound:
        candidates.append(outbound)
    candidates.append(
        os.getenv("HTTPS_PROXY")
        or os.getenv("https_proxy")
        or os.getenv("HTTP_PROXY")
        or os.getenv("http_proxy")
        or ""
    )
    for raw in candidates:
        val = (raw or "").strip()
        if val:
            return val
    return None


def _image_cache_root(kind: str) -> Path:
    root = Path(settings.data_dir) / "prompt_image_cache" / kind
    root.mkdir(parents=True, exist_ok=True)
    return root


def read_cached_image(kind: str, url: str) -> tuple[bytes, str] | None:
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()
    root = _image_cache_root(kind)
    data_path = root / f"{key}.bin"
    meta_path = root / f"{key}.meta"
    if not data_path.is_file():
        return None
    try:
        ctype = meta_path.read_text(encoding="utf-8").strip() if meta_path.is_file() else "image/webp"
        content = data_path.read_bytes()
        os.utime(data_path, None)
        return content, (ctype or "image/webp")
    except OSError:
        return None


def write_cached_image(kind: str, url: str, content: bytes, content_type: str) -> None:
    if not content or len(content) > 16 * 1024 * 1024:
        return
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()
    root = _image_cache_root(kind)
    data_path = root / f"{key}.bin"
    meta_path = root / f"{key}.meta"
    tmp_path = root / f"{key}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        tmp_path.write_bytes(content)
        tmp_path.replace(data_path)
        meta_path.write_text(content_type.split(";")[0].strip() or "image/webp", encoding="utf-8")
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return
    _prune_image_cache_if_needed()


def _prune_image_cache_if_needed() -> None:
    cap_bytes = int(settings.prompt_image_cache_mb) * 1024 * 1024
    base = Path(settings.data_dir) / "prompt_image_cache"
    if not base.is_dir():
        return
    if not _IMAGE_CACHE_LOCK.acquire(blocking=False):
        return
    try:
        entries: list[tuple[float, int, Path]] = []
        total = 0
        for p in base.rglob("*.bin"):
            try:
                st = p.stat()
            except OSError:
                continue
            total += st.st_size
            entries.append((st.st_mtime, st.st_size, p))
        if total <= cap_bytes:
            return
        entries.sort(key=lambda item: item[0])
        target = int(cap_bytes * 0.8)
        for _, sz, p in entries:
            if total <= target:
                break
            try:
                p.unlink(missing_ok=True)
                p.with_suffix(".meta").unlink(missing_ok=True)
                total -= sz
            except OSError:
                continue
    finally:
        _IMAGE_CACHE_LOCK.release()


# ---------------------------------------------------------------------------
# Dictionary & Tag Suggestion (320k+ Danbooru bilingual CSV + builtin zh)
# ---------------------------------------------------------------------------


def _tags_fingerprint() -> tuple[int, int] | None:
    try:
        st = os.stat(DANBOORU_CSV_PATH)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _load_tags_csv() -> list[tuple[str, int, int, list[str], str]]:
    tags: list[tuple[str, int, int, list[str], str]] = []
    if not DANBOORU_CSV_PATH.is_file():
        return tags
    with DANBOORU_CSV_PATH.open("r", encoding="utf-8", errors="ignore") as f:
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
    tags.sort(key=lambda x: x[2], reverse=True)
    return tags


def _build_tag_cache() -> dict[str, Any]:
    rows = [(tag.lower(), tag, cat, count, aliases, zh) for tag, cat, count, aliases, zh in _load_tags_csv()]
    exact2: dict[str, list[int]] = {}
    alias2: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        tag_l, aliases = row[0], row[4]
        if len(tag_l) >= 2:
            exact2.setdefault(tag_l[:2], []).append(idx)
        for a in aliases:
            if len(a) >= 2:
                alias2.setdefault(a[:2], []).append(idx)
    return {"rows": rows, "exact2": exact2, "alias2": alias2, "fp": _tags_fingerprint()}


def get_tag_cache() -> dict[str, Any]:
    global _TAGS_CACHE, _ZH_MAP, _ZH_REVERSE_CACHE
    cache = _TAGS_CACHE
    if cache is not None and cache["fp"] == _tags_fingerprint():
        return cache
    with _TAGS_LOCK:
        cache = _TAGS_CACHE
        if cache is None or cache["fp"] != _tags_fingerprint():
            cache = _build_tag_cache()
            _TAGS_CACHE = cache
            _ZH_MAP = None
            _ZH_REVERSE_CACHE = None
        return cache


def get_builtin_zh() -> dict[str, str]:
    global _BUILTIN_ZH
    if _BUILTIN_ZH is None:
        try:
            if BUILTIN_ZH_PATH.is_file():
                raw = json.loads(BUILTIN_ZH_PATH.read_text(encoding="utf-8"))
                _BUILTIN_ZH = {str(k).lower(): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
            else:
                _BUILTIN_ZH = {}
        except Exception:
            _BUILTIN_ZH = {}
    return _BUILTIN_ZH


def get_zh_map() -> dict[str, str]:
    global _ZH_MAP
    if _ZH_MAP is not None:
        return _ZH_MAP
    with _ZH_LOCK:
        if _ZH_MAP is None:
            mapping: dict[str, str] = {}
            for tag_l, _tag, _cat, _count, aliases, zh in get_tag_cache()["rows"]:
                if zh:
                    mapping[tag_l] = zh
                    for alias in aliases:
                        mapping.setdefault(alias, zh)
            for key, zh in get_builtin_zh().items():
                mapping.setdefault(key, zh)
            _ZH_MAP = mapping
        return _ZH_MAP


def _translation_candidates(tag_raw: str) -> tuple[str, ...]:
    raw = str(tag_raw or "").strip().lower()
    if not raw:
        return ()
    stripped = re.sub(r"^(?:artist:|by\s+|@)", "", raw).strip()
    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in (
        raw,
        raw.replace(" ", "_"),
        raw.replace("_", " "),
        stripped,
        stripped.replace(" ", "_"),
        stripped.replace("_", " "),
    ):
        if candidate and candidate not in seen:
            seen.add(candidate)
            ordered.append(candidate)
    return tuple(ordered)


def _prefix_upper_bound(prefix: str) -> str | None:
    if not prefix:
        return None
    last = ord(prefix[-1])
    if last >= 0x10FFFF:
        return None
    return prefix[:-1] + chr(last + 1)


def _prompt_library_backend() -> str:
    backend = str(settings.prompt_library_backend or "sqlite").strip().lower()
    if backend in {"sqlite", "memory"}:
        return backend
    logger.error("Prompt library backend configuration invalid: backend_len=%d", len(backend))
    raise PromptIndexUnavailableError("提示词库后端配置无效")


def _file_stat_sig(path: Path) -> tuple[int, int, int] | None:
    try:
        st = os.stat(path)
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _sqlite_ro_uri(path: Path, *, immutable: bool) -> str:
    encoded = url_quote(str(path.resolve()), safe="/:")
    return f"file:{encoded}?mode=ro" + ("&immutable=1" if immutable else "")


class _PromptIndexPool:
    """Bounded read-only SQLite connection pool for the static prompt dictionary."""

    def __init__(
        self,
        *,
        max_connections: int = _PROMPT_INDEX_POOL_MAX_CONNS,
        cache_size_kib: int = _PROMPT_INDEX_CACHE_SIZE_KIB,
    ) -> None:
        self._max_connections = max(1, int(max_connections))
        self._cache_size_kib = max(256, int(cache_size_kib))
        self._lock = threading.Lock()
        self._build_lock = threading.Lock()
        self._slots = threading.Semaphore(self._max_connections)
        self._idle: list[sqlite3.Connection] = []
        self._generation = 0
        self._active_key: tuple[str, bool, int, int, int] | None = None
        self._validated_gen = -1
        self._fp_cache: tuple[tuple[int, int, int] | None, tuple[int, int, int] | None, str] | None = None

    def _source_fingerprint(self) -> str:
        csv_sig = _file_stat_sig(DANBOORU_CSV_PATH)
        builtin_sig = _file_stat_sig(BUILTIN_ZH_PATH)
        cached = self._fp_cache
        if cached is not None and cached[0] == csv_sig and cached[1] == builtin_sig:
            return cached[2]
        fp = compute_source_fingerprint(DANBOORU_CSV_PATH, BUILTIN_ZH_PATH)["source_fingerprint"]
        self._fp_cache = (csv_sig, builtin_sig, fp)
        return fp

    def _ensure_dev_prompt_index(self) -> Path:
        fp = self._source_fingerprint()
        cache_dir = Path(settings.data_dir) / "prompt_index_cache"
        target = cache_dir / f"prompt_index-{fp[:16]}.sqlite"
        if target.is_file():
            return target
        with self._build_lock:
            if target.is_file():
                return target
            cache_dir.mkdir(parents=True, exist_ok=True)
            lock_path = cache_dir / f"prompt_index-{fp[:16]}.lock"
            try:
                with lock_path.open("a+b") as lock_fh:
                    if fcntl is not None:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                    try:
                        if not target.is_file():
                            build_prompt_index(
                                DANBOORU_CSV_PATH,
                                BUILTIN_ZH_PATH,
                                target,
                                verify_full_mapping=False,
                                verify_queries=False,
                                require_sources=False,
                            )
                    finally:
                        if fcntl is not None:
                            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except Exception as exc:
                logger.error(
                    "Prompt library dev SQLite index build failed: err=%s",
                    type(exc).__name__,
                )
                raise PromptIndexUnavailableError() from exc
            return target

    def _resolve_target(self) -> tuple[Path, bool, tuple[str, bool, int, int, int]]:
        explicit = str(settings.prompt_library_sqlite_path or "").strip()
        if explicit:
            path = Path(explicit)
            immutable = bool(settings.prompt_library_sqlite_immutable)
            sig = _file_stat_sig(path)
            if sig is None or not path.is_file():
                logger.error("Prompt library SQLite index unavailable: reason=missing_explicit_file")
                raise PromptIndexUnavailableError()
            key = (str(path.resolve()), immutable, *( (0, 0, 0) if immutable else sig ))
            return path, immutable, key

        if DEFAULT_PROMPT_INDEX_PATH.is_file():
            path = DEFAULT_PROMPT_INDEX_PATH
            immutable = bool(settings.prompt_library_sqlite_immutable)
            sig = _file_stat_sig(path)
            if sig is None:
                logger.error("Prompt library SQLite index unavailable: reason=stat_failed")
                raise PromptIndexUnavailableError()
            key = (str(path.resolve()), immutable, *( (0, 0, 0) if immutable else sig ))
            return path, immutable, key

        if str(settings.environment or "").strip().lower() == "production":
            logger.error("Prompt library SQLite index unavailable: reason=missing_prebuilt_index")
            raise PromptIndexUnavailableError()

        path = self._ensure_dev_prompt_index()
        sig = _file_stat_sig(path)
        if sig is None or not path.is_file():
            logger.error("Prompt library SQLite index unavailable: reason=missing_dev_cache")
            raise PromptIndexUnavailableError()
        key = (str(path.resolve()), False, *sig)
        return path, False, key

    def _open_connection(self, path: Path, immutable: bool, *, validate: bool) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                _sqlite_ro_uri(path, immutable=immutable),
                uri=True,
                check_same_thread=False,
                timeout=5.0,
            )
            conn.execute("PRAGMA query_only = ON")
            conn.execute(f"PRAGMA cache_size = -{self._cache_size_kib}")
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute("PRAGMA mmap_size = 0")
            if validate:
                tables = {
                    row[0]
                    for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if not REQUIRED_TABLES.issubset(tables):
                    raise RuntimeError("schema_mismatch")
                meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
                if meta.get("format_version") != PROMPT_INDEX_FORMAT_VERSION:
                    raise RuntimeError("format_version_mismatch")
                for count_key in ("tags_count", "aliases_count", "translations_count"):
                    int(meta[count_key])
                # Lightweight B-tree root probes for all data tables (avoids full-file page-cache warmup).
                conn.execute("SELECT ordinal FROM translations LIMIT 1").fetchone()
                conn.execute("SELECT rank FROM tags LIMIT 1").fetchone()
                conn.execute("SELECT rank FROM aliases LIMIT 1").fetchone()
            return conn
        except Exception as exc:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            logger.error(
                "Prompt library SQLite index open/validate failed: err=%s",
                type(exc).__name__,
            )
            raise PromptIndexUnavailableError() from exc

    @contextmanager
    def connection(self):
        path, immutable, key = self._resolve_target()
        if not self._slots.acquire(timeout=_PROMPT_INDEX_ACQUIRE_TIMEOUT_SECONDS):
            logger.error("Prompt library SQLite pool acquire timeout")
            raise PromptIndexUnavailableError("提示词查询繁忙，请稍后重试")

        conn: sqlite3.Connection | None = None
        gen = -1
        broken = False
        try:
            with self._lock:
                if self._active_key != key:
                    self._drain_idle_locked()
                    self._generation += 1
                    self._active_key = key
                gen = self._generation
                if self._idle:
                    conn = self._idle.pop()
                need_validate = self._validated_gen != gen

            if conn is None:
                conn = self._open_connection(path, immutable, validate=need_validate)
                if need_validate:
                    with self._lock:
                        if self._generation == gen:
                            self._validated_gen = gen

            try:
                yield conn
            except sqlite3.Error as exc:
                broken = True
                logger.error("Prompt library SQLite query failed: err=%s", type(exc).__name__)
                raise PromptIndexUnavailableError() from exc
        finally:
            if conn is not None:
                with self._lock:
                    if broken or self._generation != gen or len(self._idle) >= self._max_connections:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    else:
                        self._idle.append(conn)
            self._slots.release()

    def _drain_idle_locked(self) -> None:
        while self._idle:
            c = self._idle.pop()
            try:
                c.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._generation += 1
            self._active_key = None
            self._validated_gen = -1
            self._fp_cache = None
            self._drain_idle_locked()


_PROMPT_INDEX_POOL = _PromptIndexPool()


def close_prompt_index_pool() -> None:
    """Close and release all pooled read-only SQLite prompt index connections."""
    _PROMPT_INDEX_POOL.close()


def _lookup_tag_zh_memory(tag_raw: str) -> str:
    zh_map = get_zh_map()
    if not zh_map:
        return ""
    for candidate in _translation_candidates(tag_raw):
        if candidate in zh_map:
            return zh_map[candidate]
    return ""


def _lookup_zh_batch_memory(tags: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in tags[:400]:
        s = str(raw or "").strip()
        if not s or s in out:
            continue
        out[s] = _lookup_tag_zh_memory(s)
    return out


def _fetch_translations_map(conn: sqlite3.Connection, keys: list[str]) -> dict[str, str]:
    if not keys:
        return {}
    found: dict[str, str] = {}
    for start in range(0, len(keys), _PROMPT_TRANSLATE_BATCH_SIZE):
        chunk = keys[start : start + _PROMPT_TRANSLATE_BATCH_SIZE]
        placeholders = ",".join("?" for _ in chunk)
        for key, zh in conn.execute(
            f"SELECT key, zh FROM translations WHERE key IN ({placeholders})",
            chunk,
        ).fetchall():
            found[key] = zh
    return found


def _lookup_tag_zh_sqlite(tag_raw: str) -> str:
    candidates = _translation_candidates(tag_raw)
    if not candidates:
        return ""
    with _PROMPT_INDEX_POOL.connection() as conn:
        found = _fetch_translations_map(conn, list(candidates))
    for candidate in candidates:
        if candidate in found:
            return found[candidate]
    return ""


def _lookup_zh_batch_sqlite(tags: list[str]) -> dict[str, str]:
    ordered_inputs: list[tuple[str, tuple[str, ...]]] = []
    seen_inputs: set[str] = set()
    unique_keys: list[str] = []
    seen_keys: set[str] = set()

    for raw in tags[:400]:
        s = str(raw or "").strip()
        if not s or s in seen_inputs:
            continue
        seen_inputs.add(s)
        candidates = _translation_candidates(s)
        ordered_inputs.append((s, candidates))
        for candidate in candidates:
            if candidate not in seen_keys:
                seen_keys.add(candidate)
                unique_keys.append(candidate)

    if not ordered_inputs:
        return {}

    with _PROMPT_INDEX_POOL.connection() as conn:
        found = _fetch_translations_map(conn, unique_keys)

    out: dict[str, str] = {}
    for s, candidates in ordered_inputs:
        matched = ""
        for candidate in candidates:
            if candidate in found:
                matched = found[candidate]
                break
        out[s] = matched
    return out


def lookup_tag_zh(tag_raw: str) -> str:
    if _prompt_library_backend() == "memory":
        return _lookup_tag_zh_memory(tag_raw)
    return _lookup_tag_zh_sqlite(tag_raw)


def lookup_zh_batch(tags: list[str]) -> dict[str, str]:
    if _prompt_library_backend() == "memory":
        return _lookup_zh_batch_memory(tags)
    return _lookup_zh_batch_sqlite(tags)


def _suggest_tags_memory(
    keyword: str,
    *,
    limit: int = _SUGGEST_LIMIT,
    artists_only: bool = False,
) -> list[dict[str, Any]]:
    kw = (keyword or "").strip().lower()
    if not kw:
        return []
    limit = max(1, min(50, int(limit or _SUGGEST_LIMIT)))
    cache = get_tag_cache()
    rows = cache["rows"]
    kw_tag = kw.replace(" ", "_")
    kw_zh = kw

    t_exact: list[tuple[str, int, int, str, str]] = []
    t_contains: list[tuple[str, int, int, str, str]] = []
    t_alias_sub: list[tuple[str, int, int, str, str]] = []
    t_zh: list[tuple[str, int, int, str, str]] = []
    used: set[int] = set()

    if len(kw_tag) >= 2:
        b = kw_tag[:2]
        bucket = sorted(set(cache["exact2"].get(b, ())) | set(cache["alias2"].get(b, ())))
        for idx in bucket:
            if len(t_exact) >= _SUGGEST_LAYER_CAP:
                break
            tag_l, tag, cat, count, aliases, zh = rows[idx]
            if artists_only and cat != 1:
                continue
            if tag_l.startswith(kw_tag):
                t_exact.append((tag, cat, count, "", zh))
                used.add(idx)
            else:
                hit = next((a for a in aliases if a.startswith(kw_tag)), None)
                if hit is not None:
                    t_exact.append((tag, cat, count, hit, zh))
                    used.add(idx)

    sealed = len(kw_tag) >= 2
    if len(t_exact) < limit:
        deadline = time.monotonic() + _SUGGEST_SCAN_MAX_MS / 1000.0
        for idx, (tag_l, tag, cat, count, aliases, zh) in enumerate(rows):
            if idx >= _SUGGEST_SCAN_MAX_ROWS or (idx % 512 == 0 and time.monotonic() > deadline):
                break
            if idx in used:
                continue
            if artists_only and cat != 1:
                continue
            if tag_l.startswith(kw_tag):
                if len(t_exact) < _SUGGEST_LAYER_CAP:
                    t_exact.append((tag, cat, count, "", zh))
                continue
            hit = next((a for a in aliases if a.startswith(kw_tag)), None)
            if hit is not None:
                if len(t_exact) < _SUGGEST_LAYER_CAP:
                    t_exact.append((tag, cat, count, hit, zh))
                continue
            if kw_tag in tag_l:
                if len(t_contains) < _SUGGEST_LAYER_CAP:
                    t_contains.append((tag, cat, count, "", zh))
            else:
                hit2 = next((a for a in aliases if kw_tag in a), None)
                if hit2 is not None:
                    if len(t_alias_sub) < _SUGGEST_LAYER_CAP:
                        t_alias_sub.append((tag, cat, count, hit2, zh))
                elif zh and kw_zh in zh.lower():
                    if len(t_zh) < _SUGGEST_LAYER_CAP:
                        t_zh.append((tag, cat, count, "", zh))
            if len(t_exact) >= limit:
                break
            if sealed and len(t_exact) + len(t_contains) >= limit:
                break

    merged = (t_exact + t_contains + t_alias_sub + t_zh)[:limit]
    return [
        {"tag": t, "display": t.replace("_", " "), "category": c, "count": n, "alias": a, "zh": z}
        for t, c, n, a, z in merged
    ]


def _suggest_tags_sqlite(
    keyword: str,
    *,
    limit: int = _SUGGEST_LIMIT,
    artists_only: bool = False,
) -> list[dict[str, Any]]:
    kw = (keyword or "").strip().lower()
    if not kw:
        return []
    limit = max(1, min(50, int(limit or _SUGGEST_LIMIT)))
    kw_tag = kw.replace(" ", "_")
    kw_zh = kw
    cap = _SUGGEST_LAYER_CAP
    max_rows = _SUGGEST_SCAN_MAX_ROWS
    deadline = time.monotonic() + _SUGGEST_SCAN_MAX_MS / 1000.0

    hi = _prefix_upper_bound(kw_tag)
    all_ranks_prefix = len(kw_tag) >= 2
    rank_clause_t = "" if all_ranks_prefix else " AND rank < ?"
    rank_clause_a = "" if all_ranks_prefix else " AND a.rank < ?"
    cat_clause_t = " AND category = 1" if artists_only else ""
    cat_clause_a = " AND t.category = 1" if artists_only else ""

    with _PROMPT_INDEX_POOL.connection() as conn:
        # Phase 1: indexed prefix matches on tags + aliases (merged by rank ascending).
        if hi is not None:
            t_params: list[Any] = [kw_tag, hi] + ([] if all_ranks_prefix else [max_rows])
            t_rows = conn.execute(
                f"SELECT rank, tag, category, count, zh FROM tags "
                f"WHERE normalized >= ? AND normalized < ?{cat_clause_t}{rank_clause_t} "
                f"ORDER BY rank ASC LIMIT ?",
                (*t_params, cap),
            ).fetchall()
            a_params: list[Any] = [kw_tag, hi] + ([] if all_ranks_prefix else [max_rows])
            a_cur = conn.execute(
                f"SELECT a.rank, a.normalized, t.tag, t.category, t.count, t.zh "
                f"FROM aliases a JOIN tags t ON t.rank = a.rank "
                f"WHERE a.normalized >= ? AND a.normalized < ?{cat_clause_a}{rank_clause_a} "
                f"ORDER BY a.rank ASC, a.position ASC",
                a_params,
            )
        else:
            t_params = [kw_tag, len(kw_tag), kw_tag] + ([] if all_ranks_prefix else [max_rows])
            t_rows = conn.execute(
                f"SELECT rank, tag, category, count, zh FROM tags "
                f"WHERE normalized >= ? AND substr(normalized, 1, ?) = ?{cat_clause_t}{rank_clause_t} "
                f"ORDER BY rank ASC LIMIT ?",
                (*t_params, cap),
            ).fetchall()
            a_params = [kw_tag, len(kw_tag), kw_tag] + ([] if all_ranks_prefix else [max_rows])
            a_cur = conn.execute(
                f"SELECT a.rank, a.normalized, t.tag, t.category, t.count, t.zh "
                f"FROM aliases a JOIN tags t ON t.rank = a.rank "
                f"WHERE a.normalized >= ? AND substr(a.normalized, 1, ?) = ?{cat_clause_a}{rank_clause_a} "
                f"ORDER BY a.rank ASC, a.position ASC",
                a_params,
            )

        tag_hits = {row[0]: (row[1], row[2], row[3], "", row[4]) for row in t_rows}
        alias_hits: dict[int, tuple[str, int, int, str, str]] = {}
        try:
            while len(alias_hits) < cap:
                chunk = a_cur.fetchmany(64)
                if not chunk:
                    break
                for rank, a_norm, tag, cat, count, zh in chunk:
                    if rank not in alias_hits:
                        alias_hits[rank] = (tag, cat, count, a_norm, zh)
                        if len(alias_hits) >= cap:
                            break
        finally:
            a_cur.close()

        t_exact: list[tuple[str, int, int, str, str]] = []
        used: set[int] = set()
        for rank in sorted(set(tag_hits) | set(alias_hits))[:cap]:
            t_exact.append(tag_hits[rank] if rank in tag_hits else alias_hits[rank])
            used.add(rank)

        t_contains: list[tuple[str, int, int, str, str]] = []
        t_alias_sub: list[tuple[str, int, int, str, str]] = []
        t_zh: list[tuple[str, int, int, str, str]] = []

        if len(t_exact) < limit:
            need_contains = min(cap, limit - len(t_exact))
            # If t_exact hit cap (only possible when limit > 40), exclude remaining alias-prefix ranks
            # so they are not misclassified into substring layers.
            alias_prefix_ranks: set[int] = set()
            if len(t_exact) >= cap and time.monotonic() <= deadline:
                if hi is not None:
                    extra_a = conn.execute(
                        "SELECT DISTINCT rank FROM aliases WHERE rank < ? AND normalized >= ? AND normalized < ?",
                        (max_rows, kw_tag, hi),
                    ).fetchall()
                else:
                    extra_a = conn.execute(
                        "SELECT DISTINCT rank FROM aliases WHERE rank < ? AND normalized >= ? AND substr(normalized, 1, ?) = ?",
                        (max_rows, kw_tag, len(kw_tag), kw_tag),
                    ).fetchall()
                alias_prefix_ranks = {row[0] for row in extra_a}

            # Phase 2a: scan tags in rank batches for tag substring & zh substring hits.
            batch_bounds: list[tuple[int, int]] = []
            if max_rows > 0:
                first_end = min(max_rows, 2000)
                batch_bounds.append((0, first_end))
                if first_end < max_rows:
                    second_end = min(max_rows, _PROMPT_INDEX_SCAN_BATCH_SIZE)
                    if second_end > first_end:
                        batch_bounds.append((first_end, second_end))
                    for lo_r in range(second_end, max_rows, _PROMPT_INDEX_SCAN_BATCH_SIZE):
                        batch_bounds.append((lo_r, min(max_rows, lo_r + _PROMPT_INDEX_SCAN_BATCH_SIZE)))

            for lo_r, hi_r in batch_bounds:
                if time.monotonic() > deadline:
                    break
                want_contains = len(t_contains) < need_contains
                want_zh = len(t_zh) < cap
                if not want_contains and not want_zh:
                    break
                conds: list[str] = []
                params: list[Any] = [lo_r, hi_r]
                if want_contains:
                    conds.append("instr(normalized, ?) > 0")
                    params.append(kw_tag)
                if want_zh:
                    conds.append("(zh_lower != '' AND instr(zh_lower, ?) > 0)")
                    params.append(kw_zh)
                where_match = " OR ".join(conds)
                cur = conn.execute(
                    f"SELECT rank, tag, normalized, category, count, zh FROM tags "
                    f"WHERE rank >= ? AND rank < ?{cat_clause_t} AND ({where_match}) ORDER BY rank ASC",
                    params,
                )
                stopped = False
                try:
                    while True:
                        chunk = cur.fetchmany(64)
                        if not chunk:
                            break
                        for rank, tag, tag_l, cat, count, zh in chunk:
                            if rank in used or rank in alias_prefix_ranks or tag_l.startswith(kw_tag):
                                continue
                            if kw_tag in tag_l:
                                if len(t_contains) < cap:
                                    t_contains.append((tag, cat, count, "", zh))
                                if len(t_contains) >= need_contains:
                                    stopped = True
                                    break
                            elif want_zh and zh and kw_zh in zh.lower():
                                # Alias substring takes priority over zh substring; probe only matching rows by PK.
                                has_alias_match = conn.execute(
                                    "SELECT 1 FROM aliases WHERE rank = ? AND instr(normalized, ?) > 0 LIMIT 1",
                                    (rank, kw_tag),
                                ).fetchone()
                                if has_alias_match is not None:
                                    continue
                                if len(t_zh) < cap:
                                    t_zh.append((tag, cat, count, "", zh))
                        if stopped:
                            break
                finally:
                    cur.close()
                if stopped:
                    break

            # Phase 2b: lazily scan aliases (~29k rows total) only if exact + contains did not fill limit.
            if len(t_exact) + len(t_contains) < limit and time.monotonic() <= deadline:
                need_alias = min(cap, limit - len(t_exact) - len(t_contains))
                if artists_only:
                    a_sub_rows = conn.execute(
                        "SELECT a.rank, a.normalized FROM aliases a JOIN tags t ON t.rank = a.rank "
                        "WHERE a.rank < ? AND t.category = 1 AND instr(a.normalized, ?) > 0 "
                        "ORDER BY a.rank ASC, a.position ASC",
                        (max_rows, kw_tag),
                    ).fetchall()
                else:
                    a_sub_rows = conn.execute(
                        "SELECT rank, normalized FROM aliases "
                        "WHERE rank < ? AND instr(normalized, ?) > 0 "
                        "ORDER BY rank ASC, position ASC",
                        (max_rows, kw_tag),
                    ).fetchall()

                alias_sub_map: dict[int, str] = {}
                local_prefix_ranks = set(alias_prefix_ranks)
                for r, a_norm in a_sub_rows:
                    if r in used or r in local_prefix_ranks:
                        continue
                    if a_norm.startswith(kw_tag):
                        local_prefix_ranks.add(r)
                        alias_sub_map.pop(r, None)
                    elif r not in alias_sub_map:
                        alias_sub_map[r] = a_norm

                cand_ranks = sorted(alias_sub_map)
                for start in range(0, len(cand_ranks), _PROMPT_TRANSLATE_BATCH_SIZE):
                    if len(t_alias_sub) >= need_alias or time.monotonic() > deadline:
                        break
                    sub = cand_ranks[start : start + _PROMPT_TRANSLATE_BATCH_SIZE]
                    placeholders = ",".join("?" for _ in sub)
                    tag_rows = conn.execute(
                        f"SELECT rank, tag, normalized, category, count, zh FROM tags "
                        f"WHERE rank IN ({placeholders}) ORDER BY rank ASC",
                        sub,
                    ).fetchall()
                    for rank, tag, tag_l, cat, count, zh in tag_rows:
                        if artists_only and cat != 1:
                            continue
                        if tag_l.startswith(kw_tag) or kw_tag in tag_l:
                            continue
                        t_alias_sub.append((tag, cat, count, alias_sub_map[rank], zh))
                        if len(t_alias_sub) >= need_alias:
                            break

    merged = (t_exact + t_contains + t_alias_sub + t_zh)[:limit]
    return [
        {"tag": t, "display": t.replace("_", " "), "category": c, "count": n, "alias": a, "zh": z}
        for t, c, n, a, z in merged
    ]


def suggest_tags(
    keyword: str,
    *,
    limit: int = _SUGGEST_LIMIT,
    artists_only: bool = False,
) -> list[dict[str, Any]]:
    if _prompt_library_backend() == "memory":
        return _suggest_tags_memory(keyword, limit=limit, artists_only=artists_only)
    return _suggest_tags_sqlite(keyword, limit=limit, artists_only=artists_only)


def _search_zh_to_en_memory(query: str, limit: int = 10) -> list[dict[str, Any]]:
    global _ZH_REVERSE_CACHE
    q = (query or "").strip().lower()
    if not q:
        return []
    zh_map = get_zh_map()
    if _ZH_REVERSE_CACHE is None and zh_map:
        seen: set[str] = set()
        items: list[tuple[str, str, str]] = []
        for k, v in zh_map.items():
            if not v or not k:
                continue
            raw = str(k).strip().lower().replace(" ", "_")
            if raw in seen:
                continue
            seen.add(raw)
            vs = str(v).strip()
            items.append((raw, vs, vs.lower()))
        _ZH_REVERSE_CACHE = items
    rows = _ZH_REVERSE_CACHE or []
    exact: list[tuple[str, str]] = []
    prefix: list[tuple[str, str]] = []
    contains: list[tuple[str, str]] = []
    for raw, vs, vl in rows:
        if vl == q:
            exact.append((raw, vs))
        elif vl.startswith(q) or (f"/{q}" in vl) or (f"、{q}" in vl) or (f",{q}" in vl):
            prefix.append((raw, vs))
        elif q in vl:
            contains.append((raw, vs))
        if len(exact) + len(prefix) >= limit * 3:
            break
    merged = (exact + prefix + contains)[:limit]
    return [{"value": raw, "label": raw.replace("_", " "), "zh": vs, "count": 0} for raw, vs in merged]


def _search_zh_to_en_sqlite(query: str, limit: int = 10) -> list[dict[str, Any]]:
    q = (query or "").strip().lower()
    if not q:
        return []
    stop_threshold = limit * 3
    exact: list[tuple[str, str]] = []
    prefix: list[tuple[str, str]] = []
    contains: list[tuple[str, str]] = []
    slash_q = f"/{q}"
    dun_q = f"、{q}"
    comma_q = f",{q}"

    with _PROMPT_INDEX_POOL.connection() as conn:
        cur = conn.execute(
            "SELECT key, zh, zh_lower FROM translations "
            "WHERE in_reverse = 1 AND instr(zh_lower, ?) > 0 ORDER BY ordinal ASC",
            (q,),
        )
        try:
            while True:
                chunk = cur.fetchmany(64)
                if not chunk:
                    break
                for k, v, vl in chunk:
                    raw = str(k).strip().lower().replace(" ", "_")
                    vs = str(v).strip()
                    if vl == q:
                        exact.append((raw, vs))
                    elif vl.startswith(q) or (slash_q in vl) or (dun_q in vl) or (comma_q in vl):
                        prefix.append((raw, vs))
                    else:
                        contains.append((raw, vs))
                    if len(exact) + len(prefix) >= stop_threshold:
                        break
                if len(exact) + len(prefix) >= stop_threshold:
                    break
        finally:
            cur.close()

    merged = (exact + prefix + contains)[:limit]
    return [{"value": raw, "label": raw.replace("_", " "), "zh": vs, "count": 0} for raw, vs in merged]


def search_zh_to_en(query: str, limit: int = 10) -> list[dict[str, Any]]:
    if _prompt_library_backend() == "memory":
        return _search_zh_to_en_memory(query, limit=limit)
    return _search_zh_to_en_sqlite(query, limit=limit)


def format_danbooru_post(post: dict[str, Any]) -> dict[str, Any] | None:
    pid = post.get("id")
    preview = post.get("preview_file_url") or ""
    sample = post.get("large_file_url") or post.get("file_url") or preview
    if not pid or not preview:
        return None
    ext = str(post.get("file_ext") or "").lower()
    if ext in {"mp4", "webm", "zip", "swf"}:
        return None

    def _split_tags(field_name: str, check_junk: bool = False) -> list[dict[str, Any]]:
        raw_str = str(post.get(field_name) or "").strip()
        if not raw_str:
            return []
        out: list[dict[str, Any]] = []
        for tok in raw_str.split():
            clean = tok.replace("_", " ")
            item: dict[str, Any] = {
                "raw": tok,
                "tag": clean,
                "zh": lookup_tag_zh(tok),
            }
            if check_junk:
                item["junk"] = tok.lower() in DANBOORU_JUNK_GENERAL
            out.append(item)
        return out

    return {
        "id": int(pid),
        "score": int(post.get("score") or 0),
        "rating": str(post.get("rating") or "g"),
        "width": int(post.get("image_width") or 0),
        "height": int(post.get("image_height") or 0),
        "thumb_url": f"/api/prompt-library/danbooru/image?url={url_quote(preview, safe='')}",
        "sample_url": f"/api/prompt-library/danbooru/image?url={url_quote(sample, safe='')}",
        "artists": _split_tags("tag_string_artist"),
        "characters": _split_tags("tag_string_character"),
        "copyrights": _split_tags("tag_string_copyright"),
        "general": _split_tags("tag_string_general", check_junk=True),
    }


# ---------------------------------------------------------------------------
# Danbooru Quick Tags (DB-backed per owner for multi-device sync)
# ---------------------------------------------------------------------------

DANBOORU_HOT_CHIP: dict[str, Any] = {
    "id": "builtin_hot",
    "label": "🔥 今日热门",
    "query": "",
    "builtin": True,
}

DEFAULT_DANBOORU_QUICK_TAGS: list[dict[str, Any]] = [
    DANBOORU_HOT_CHIP,
    {"id": "builtin_ba", "label": "蔚蓝档案", "query": "blue_archive", "builtin": True},
    {"id": "builtin_genshin", "label": "原神", "query": "genshin_impact", "builtin": True},
    {"id": "builtin_maid", "label": "女仆装", "query": "maid", "builtin": True},
    {"id": "builtin_white_thighhighs", "label": "白丝", "query": "white_thighhighs", "builtin": True},
    {"id": "builtin_serafuku", "label": "水手服", "query": "serafuku", "builtin": True},
    {"id": "builtin_beach", "label": "海边蓝天", "query": "beach blue_sky", "builtin": True},
]

_DANBOORU_QUICK_TAGS_MAX = 60
_DANBOORU_QUICK_TAGS_LOCK = threading.Lock()


def _danbooru_quick_tags_key(owner_id: str) -> str:
    return "danbooru-quick-tags:" + hashlib.sha256(str(owner_id or "owner").encode("utf-8")).hexdigest()[:40]


def _normalize_danbooru_quick_tags(raw_items: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = [dict(DANBOORU_HOT_CHIP)]
    seen_queries: set[str] = {""}
    seen_ids: set[str] = {DANBOORU_HOT_CHIP["id"]}
    if not isinstance(raw_items, list):
        return result
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        clean_query = " ".join(str(entry.get("query") or "").strip().split())[:200]
        q_key = clean_query.lower()
        if not clean_query or q_key in seen_queries:
            continue
        clean_label = str(entry.get("label") or "").strip()[:40] or clean_query[:40]
        raw_id = str(entry.get("id") or "").strip()[:48]
        if not raw_id or raw_id in seen_ids:
            raw_id = f"custom_{hashlib.sha256(q_key.encode('utf-8')).hexdigest()[:12]}"
        seen_queries.add(q_key)
        seen_ids.add(raw_id)
        result.append(
            {
                "id": raw_id,
                "label": clean_label,
                "query": clean_query,
                "builtin": bool(entry.get("builtin", False)),
            }
        )
        if len(result) >= _DANBOORU_QUICK_TAGS_MAX:
            break
    return result


def get_danbooru_quick_tags(store, owner_id: str) -> dict[str, Any]:
    key = _danbooru_quick_tags_key(owner_id)
    row = store.get("settings", key, owner_id)
    if not row or not isinstance(row.get("items"), list):
        return {
            "items": [dict(x) for x in DEFAULT_DANBOORU_QUICK_TAGS],
            "is_custom": False,
        }
    return {
        "items": _normalize_danbooru_quick_tags(row.get("items")),
        "is_custom": True,
    }


def _save_danbooru_quick_tags(store, owner_id: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    key = _danbooru_quick_tags_key(owner_id)
    normalized = _normalize_danbooru_quick_tags(items)
    payload = {"items": normalized}
    if store.get("settings", key, owner_id) is not None:
        store.update("settings", key, payload, owner_id)
    else:
        store.create("settings", owner_id, payload, record_id=key)
    return normalized


def _mutate_danbooru_quick_tags(store, owner_id: str, mutator) -> dict[str, Any]:
    """Run Danbooru quick-tag read-modify-write inside one atomic DB transaction.

    Uses ``BEGIN IMMEDIATE`` on SQLite and ``SELECT ... FOR UPDATE`` (plus
    ``IntegrityError`` retry on first-row creation) on PostgreSQL so concurrent
    multi-process workers cannot drop each other's updates.
    """
    key = _danbooru_quick_tags_key(owner_id)
    base_store = getattr(store, "store", store)
    has_sql_tx = (
        hasattr(base_store, "Session")
        and hasattr(base_store, "db_lock")
        and hasattr(base_store, "begin_immediate")
        and hasattr(base_store, "engine")
    )
    if not has_sql_tx:
        with _DANBOORU_QUICK_TAGS_LOCK:
            current = get_danbooru_quick_tags(store, owner_id)["items"]
            next_items = mutator(current)
            if next_items is None:
                if store.get("settings", key, owner_id) is not None:
                    store.delete("settings", key, owner_id)
                return {
                    "items": [dict(x) for x in DEFAULT_DANBOORU_QUICK_TAGS],
                    "is_custom": False,
                }
            saved = _save_danbooru_quick_tags(store, owner_id, next_items)
            return {"items": saved, "is_custom": True}

    for attempt in range(4):
        try:
            with base_store.db_lock():
                with base_store.Session.begin() as session:
                    base_store.begin_immediate(session)
                    stmt = select(SettingRow).where(
                        SettingRow.id == key,
                        SettingRow.owner_id == owner_id,
                    )
                    if base_store.engine.dialect.name != "sqlite":
                        stmt = stmt.with_for_update()
                    row = session.scalar(stmt)
                    if row is not None and isinstance((row.data or {}).get("items"), list):
                        current = _normalize_danbooru_quick_tags(row.data.get("items"))
                    else:
                        current = [dict(x) for x in DEFAULT_DANBOORU_QUICK_TAGS]
                    next_items = mutator(current)
                    if next_items is None:
                        if row is not None:
                            session.delete(row)
                            session.flush()
                        return {
                            "items": [dict(x) for x in DEFAULT_DANBOORU_QUICK_TAGS],
                            "is_custom": False,
                        }
                    normalized = _normalize_danbooru_quick_tags(next_items)
                    payload = {"items": normalized}
                    if row is not None:
                        row.data = {**(row.data or {}), **payload}
                        row.version += 1
                        row.updated_at = utcnow()
                    else:
                        now = utcnow()
                        session.add(
                            SettingRow(
                                id=key,
                                owner_id=owner_id,
                                project_id=None,
                                state=None,
                                data=payload,
                                version=0,
                                created_at=now,
                                updated_at=now,
                            )
                        )
                    session.flush()
                    return {"items": normalized, "is_custom": True}
        except IntegrityError:
            if attempt == 3:
                raise
            continue
    raise RuntimeError("unreachable")


def add_danbooru_quick_tag(store, owner_id: str, label: str, query: str) -> dict[str, Any]:
    clean_query = " ".join(str(query or "").strip().split())
    if not clean_query:
        raise ValueError("快捷标签查询词不能为空")
    if len(clean_query) > 200:
        raise ValueError("快捷标签查询词不能超过 200 个字符")
    clean_label = str(label or "").strip()[:40] or clean_query[:40]
    q_key = clean_query.lower()

    def _apply(current: list[dict[str, Any]]) -> list[dict[str, Any]]:
        updated = False
        next_items: list[dict[str, Any]] = []
        for item in current:
            if str(item.get("query") or "").strip().lower() == q_key:
                next_items.append({**item, "label": clean_label, "query": clean_query})
                updated = True
            else:
                next_items.append(item)
        if not updated:
            if len(next_items) >= _DANBOORU_QUICK_TAGS_MAX:
                raise ValueError(f"最多保存 {_DANBOORU_QUICK_TAGS_MAX} 个快捷标签")
            next_items.append(
                {
                    "id": f"custom_{uuid.uuid4().hex[:12]}",
                    "label": clean_label,
                    "query": clean_query,
                    "builtin": False,
                }
            )
        return next_items

    return _mutate_danbooru_quick_tags(store, owner_id, _apply)


def delete_danbooru_quick_tag(store, owner_id: str, tag_id: str) -> dict[str, Any]:
    clean_id = str(tag_id or "").strip()
    if not clean_id or clean_id == DANBOORU_HOT_CHIP["id"]:
        raise ValueError("默认热门标签不可删除")
    return _mutate_danbooru_quick_tags(
        store,
        owner_id,
        lambda current: [item for item in current if item.get("id") != clean_id],
    )


def reset_danbooru_quick_tags(store, owner_id: str) -> dict[str, Any]:
    return _mutate_danbooru_quick_tags(store, owner_id, lambda _current: None)


# ---------------------------------------------------------------------------
# Owner-scoped Storage Helpers
# ---------------------------------------------------------------------------


def _owner_slug(owner_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", str(owner_id or "owner")).strip("._")
    if not clean:
        clean = "owner"
    if len(clean) > 48:
        clean = f"{clean[:32]}_{hashlib.sha256(owner_id.encode()).hexdigest()[:12]}"
    return clean


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _validate_safe_name(
    value: str,
    label: str,
    *,
    forbid_reserved: bool = False,
    forbid_token_delimiters: bool = False,
) -> str:
    name = str(value or "").strip()
    if not name or name in {".", ".."} or _NAME_BAD_CHARS.search(name) or len(name) > _MAX_WILDCARD_NAME_LENGTH:
        raise ValueError(f"{label}不合法")
    if forbid_token_delimiters and ("__" in name or name.startswith("_") or name.endswith("_")):
        raise ValueError(f"{label}不能包含 __ 或以下划线开头/结尾")
    if forbid_reserved and name.lower() in _RESERVED_CARD_NAMES:
        raise ValueError(f"{label}不能使用保留字「{name}」")
    return name


# ---------------------------------------------------------------------------
# User Prompt Favorites & Meta
# ---------------------------------------------------------------------------


def _fav_dir(owner_id: str) -> Path:
    return Path(settings.data_dir) / "prompt_library" / _owner_slug(owner_id)


def list_favorites(owner_id: str) -> list[dict[str, str]]:
    with _FAV_LOCK:
        raw = _read_json(_fav_dir(owner_id) / "favorites.json", [])
        if not isinstance(raw, list):
            return []
        items: list[dict[str, str]] = []
        for entry in raw:
            if isinstance(entry, dict) and str(entry.get("text") or "").strip():
                row = {
                    "text": str(entry["text"]).strip(),
                    "category": str(entry.get("category") or "默认").strip() or "默认",
                }
                zh = str(entry.get("zh") or "").strip()
                if zh:
                    row["zh"] = zh
                items.append(row)
        return items


def add_favorite(owner_id: str, text: str, category: str = "默认", zh: str = "") -> list[dict[str, str]]:
    clean_text = str(text or "").strip()
    if not clean_text:
        raise ValueError("提示词内容不能为空")
    clean_cat = str(category or "默认").strip() or "默认"
    clean_zh = str(zh or "").strip()
    with _FAV_LOCK:
        old = list_favorites(owner_id)
        prev = next((x for x in old if x["text"] == clean_text), None)
        if clean_zh:
            final_zh = clean_zh
        elif (prev or {}).get("zh", ""):
            final_zh = str((prev or {}).get("zh", ""))
        else:
            try:
                final_zh = lookup_tag_zh(clean_text)
            except PromptIndexUnavailableError:
                final_zh = ""
        items = [x for x in old if x["text"] != clean_text]
        entry: dict[str, str] = {"text": clean_text, "category": clean_cat}
        if final_zh:
            entry["zh"] = final_zh
        items.insert(0, entry)
        items = items[:500]
        _write_json(_fav_dir(owner_id) / "favorites.json", items)
        return items


def delete_favorite(owner_id: str, text: str) -> list[dict[str, str]]:
    target = str(text or "").strip()
    with _FAV_LOCK:
        items = [x for x in list_favorites(owner_id) if x["text"] != target]
        _write_json(_fav_dir(owner_id) / "favorites.json", items)
        return items


def get_prompt_meta(owner_id: str) -> dict[str, list[str]]:
    base: dict[str, list[str]] = {
        "hidden_tags": [],
        "hidden_categories": [],
        "category_order": [],
        "categories": [],
    }
    raw = _read_json(_fav_dir(owner_id) / "meta.json", {})
    if isinstance(raw, dict):
        for k in base:
            if isinstance(raw.get(k), list):
                base[k] = [str(x) for x in raw[k] if str(x).strip()]
    return base


def save_prompt_meta(owner_id: str, payload: dict[str, Any]) -> dict[str, list[str]]:
    with _FAV_LOCK:
        meta = get_prompt_meta(owner_id)
        for k in ("hidden_tags", "hidden_categories", "category_order", "categories"):
            if k in payload and isinstance(payload[k], list):
                meta[k] = [str(x) for x in payload[k] if str(x).strip()]
        _write_json(_fav_dir(owner_id) / "meta.json", meta)
        return meta


def delete_favorite_category(owner_id: str, category: str) -> tuple[list[dict[str, str]], dict[str, list[str]]]:
    clean_cat = str(category or "").strip()
    if not clean_cat:
        raise ValueError("分类名不能为空")
    with _FAV_LOCK:
        items = [x for x in list_favorites(owner_id) if x["category"] != clean_cat]
        _write_json(_fav_dir(owner_id) / "favorites.json", items)
        meta = get_prompt_meta(owner_id)
        if clean_cat in meta["categories"]:
            meta["categories"] = [c for c in meta["categories"] if c != clean_cat]
            _write_json(_fav_dir(owner_id) / "meta.json", meta)
        return items, meta


# ---------------------------------------------------------------------------
# Wildcards Card Library & Dynamic Expansion
# ---------------------------------------------------------------------------


def _wc_root(owner_id: str) -> Path:
    return Path(settings.data_dir) / "wildcards" / _owner_slug(owner_id)


def _wc_order_file(owner_id: str) -> Path:
    return _wc_root(owner_id) / "_order.json"


def _wc_seq_file(owner_id: str) -> Path:
    return _wc_root(owner_id) / "_seq_state.json"


def list_wildcard_types(owner_id: str) -> list[str]:
    root = _wc_root(owner_id)
    if not root.is_dir():
        return []
    actual = sorted(
        p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("_") and not p.name.startswith(".")
    )
    order = _read_json(_wc_order_file(owner_id), [])
    if not isinstance(order, list):
        order = []
    known = [t for t in order if isinstance(t, str) and t in actual]
    rest = [t for t in actual if t not in known]
    return known + rest


def save_wildcard_types_order(owner_id: str, types: list[str]) -> list[str]:
    with _WILDCARD_LOCK:
        root = _wc_root(owner_id)
        root.mkdir(parents=True, exist_ok=True)
        actual = set(list_wildcard_types(owner_id))
        ordered = [t for t in types if t in actual]
        rest = sorted(t for t in actual if t not in ordered)
        final = ordered + rest
        _write_json(_wc_order_file(owner_id), final)
        return final


def create_wildcard_type(owner_id: str, wtype: str) -> tuple[bool, list[str]]:
    name = _validate_safe_name(wtype, "分类名", forbid_token_delimiters=True)
    if name.startswith("."):
        raise ValueError("分类名不能以 _ 或 . 开头")
    with _WILDCARD_LOCK:
        target = _wc_root(owner_id) / name
        if target.is_dir():
            return False, list_wildcard_types(owner_id)
        target.mkdir(parents=True, exist_ok=True)
        return True, list_wildcard_types(owner_id)


def delete_wildcard_type(owner_id: str, wtype: str) -> list[str]:
    name = _validate_safe_name(wtype, "分类名")
    with _WILDCARD_LOCK:
        target = _wc_root(owner_id) / name
        if not target.is_dir():
            raise FileNotFoundError(f"分类不存在: {name}")
        shutil.rmtree(target)
        return list_wildcard_types(owner_id)


def find_wildcard_cover(owner_id: str, wtype: str, card_name: str) -> Path | None:
    cat = _validate_safe_name(wtype, "分类名")
    name = _validate_safe_name(card_name, "卡片名")
    folder = _wc_root(owner_id) / cat
    for ext in _COVER_EXTS:
        p = folder / f"{name}{ext}"
        if p.is_file():
            return p
    return None


def list_wildcard_cards(owner_id: str, wtype: str) -> list[dict[str, Any]]:
    cat = _validate_safe_name(wtype, "分类名")
    folder = _wc_root(owner_id) / cat
    if not folder.is_dir():
        return []
    cards: list[dict[str, Any]] = []
    for txt in sorted(folder.glob("*.txt")):
        name = txt.stem
        try:
            tags = txt.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            tags = ""
        lines = [ln.strip() for ln in tags.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        cover = find_wildcard_cover(owner_id, cat, name)
        cover_url = (
            f"/api/prompt-library/wildcards/cover/{url_quote(cat, safe='')}/{url_quote(name, safe='')}"
            f"?v={int(cover.stat().st_mtime)}"
            if cover
            else ""
        )
        cards.append({
            "type": cat,
            "name": name,
            "tags": tags,
            "line_count": len(lines),
            "has_cover": bool(cover),
            "cover_url": cover_url,
            "token": f"__{cat}/{name}__",
        })
    return cards


def save_wildcard_card(owner_id: str, wtype: str, card_name: str, tags: str) -> dict[str, Any]:
    cat = _validate_safe_name(wtype, "分类名", forbid_token_delimiters=True)
    if cat.startswith("."):
        raise ValueError("分类名不能以 _ 或 . 开头")
    name = _validate_safe_name(card_name, "卡片名", forbid_reserved=True, forbid_token_delimiters=True)
    with _WILDCARD_LOCK:
        folder = _wc_root(owner_id) / cat
        folder.mkdir(parents=True, exist_ok=True)
        txt = folder / f"{name}.txt"
        txt.write_text(str(tags or ""), encoding="utf-8")
    return {
        "type": cat,
        "name": name,
        "tags": str(tags or ""),
        "token": f"__{cat}/{name}__",
    }


def delete_wildcard_card(owner_id: str, wtype: str, card_name: str) -> None:
    cat = _validate_safe_name(wtype, "分类名")
    name = _validate_safe_name(card_name, "卡片名")
    with _WILDCARD_LOCK:
        folder = _wc_root(owner_id) / cat
        txt = folder / f"{name}.txt"
        if txt.is_file():
            txt.unlink()
        for ext in _COVER_EXTS:
            c = folder / f"{name}{ext}"
            if c.is_file():
                c.unlink()


def save_wildcard_cover(owner_id: str, wtype: str, card_name: str, content: bytes, ext: str) -> str:
    cat = _validate_safe_name(wtype, "分类名", forbid_token_delimiters=True)
    name = _validate_safe_name(card_name, "卡片名", forbid_reserved=True, forbid_token_delimiters=True)
    clean_ext = ext.lower() if ext.lower() in _COVER_EXTS else ".png"
    with _WILDCARD_LOCK:
        folder = _wc_root(owner_id) / cat
        folder.mkdir(parents=True, exist_ok=True)
        for old_ext in _COVER_EXTS:
            old = folder / f"{name}{old_ext}"
            if old.is_file():
                old.unlink()
        target = folder / f"{name}{clean_ext}"
        target.write_bytes(content)
        mtime = int(target.stat().st_mtime)
    return f"/api/prompt-library/wildcards/cover/{url_quote(cat, safe='')}/{url_quote(name, safe='')}?v={mtime}"


def _resolve_category_dir(owner_id: str, cat: str) -> Path | None:
    try:
        clean_cat = _validate_safe_name(cat, "分类名")
    except ValueError:
        return None
    if clean_cat.startswith("_") or clean_cat.startswith("."):
        return None
    root = _wc_root(owner_id).resolve()
    folder = root / clean_cat
    if folder.is_symlink():
        return None
    try:
        resolved = folder.resolve()
    except OSError:
        return None
    if resolved.parent != root or not resolved.is_dir():
        return None
    return resolved


def _resolve_card_txt(folder: Path, card_name: str) -> Path | None:
    try:
        clean_name = _validate_safe_name(card_name, "卡片名")
    except ValueError:
        return None
    try:
        base = folder.resolve()
    except OSError:
        return None
    candidate = base / f"{clean_name}.txt"
    if candidate.is_symlink():
        return None
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if resolved.parent != base or not resolved.is_file():
        return None
    return resolved


def _read_card_lines(folder: Path, card_name: str) -> list[str]:
    txt = _resolve_card_txt(folder, card_name)
    if txt is None:
        return []
    raw = txt.read_text(encoding="utf-8", errors="ignore")
    return [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def load_wildcard_seq_state(owner_id: str) -> dict[str, int]:
    """Return a shallow integer copy of the owner's current sequential wildcard cursor map."""
    with _WILDCARD_LOCK:
        raw = _read_json(_wc_seq_file(owner_id), {})
    if not isinstance(raw, dict):
        return {}
    state: dict[str, int] = {}
    for k, v in raw.items():
        if isinstance(k, str):
            try:
                state[k] = int(v)
            except (TypeError, ValueError):
                continue
    return state


class WildcardSequenceConflict(Exception):
    """Another admission committed a draw from the same sequence."""


class WildcardSequence:
    """Render draws optimistically and commit the cursor with the job or batch."""

    def __init__(self, store, owner_id: str):
        self.store = store
        self.owner_id = owner_id
        self.key = "wildcard-sequence:" + hashlib.sha256(owner_id.encode()).hexdigest()[:40]
        self.initial: dict[str, int] | None = None
        self.positions: dict[str, int] = {}

    def _positions(self, record) -> dict[str, int]:
        if record is None:
            return load_wildcard_seq_state(self.owner_id)
        return record["positions"]

    def pick(self, category: str, card_count: int, *, advance: bool) -> int:
        if self.initial is None:
            self.initial = self._positions(self.store.get("settings", self.key, self.owner_id))
        current = self.positions.get(category, self.initial.get(category, 0)) % card_count
        if advance:
            self.positions[category] = (current + 1) % card_count
        return current

    def _check(self, record) -> dict[str, int]:
        assert self.initial is not None
        current = self._positions(record)
        for category in self.positions:
            if current.get(category, 0) != self.initial.get(category, 0):
                raise WildcardSequenceConflict
        return current

    def verify(self) -> None:
        if self.positions:
            self._check(self.store.get("settings", self.key, self.owner_id))

    def persist(self, session) -> None:
        if not self.positions:
            return
        row = session.get(SettingRow, self.key, with_for_update=True)
        existing = row.data if row else None
        current = self._check(existing)
        data = {"positions": {**current, **self.positions}}
        if row is None:
            session.add(SettingRow(id=self.key, owner_id=self.owner_id, data=data))
        else:
            row.data = data


def admit_with_wildcard_sequence(store, owner_id: str, admit):
    for _ in range(4):
        try:
            return admit(WildcardSequence(store, owner_id))
        except WildcardSequenceConflict:
            continue
    raise APIError("SCHEDULER_BUSY", "顺序卡片正在被其他任务使用，请沿用幂等键重试", 503, True)


def _pick_from_category(
    owner_id: str,
    cat: str,
    selector: str,
    rng: random.Random,
    *,
    advance_seq: bool = True,
    sequence: WildcardSequence | None = None,
) -> tuple[str | None, str | None]:
    folder = _resolve_category_dir(owner_id, cat)
    if folder is None:
        return None, None
    sel_l = selector.lower()
    if sel_l in {"随机", "random"}:
        names = sorted(p.stem for p in folder.glob("*.txt") if not p.is_symlink())
        if not names:
            return None, None
        picked_card = rng.choice(names)
        lines = _read_card_lines(folder, picked_card)
        return (rng.choice(lines) if lines else ""), picked_card
    if sel_l in {"顺序", "seq", "sequential"}:
        names = sorted(p.stem for p in folder.glob("*.txt") if not p.is_symlink())
        if not names:
            return None, None
        if sequence is not None:
            picked_card = names[sequence.pick(cat, len(names), advance=advance_seq)]
        else:
            with _WILDCARD_LOCK:
                seq_file = _wc_seq_file(owner_id)
                state = _read_json(seq_file, {})
                if not isinstance(state, dict):
                    state = {}
                idx = int(state.get(cat, 0)) % len(names)
                picked_card = names[idx]
                if advance_seq:
                    state[cat] = (idx + 1) % len(names)
                    _write_json(seq_file, state)
        lines = _read_card_lines(folder, picked_card)
        return (rng.choice(lines) if lines else ""), picked_card
    txt = _resolve_card_txt(folder, selector)
    if txt is None:
        return None, None
    lines = _read_card_lines(folder, selector)
    return (rng.choice(lines) if lines else ""), selector


_MAX_WILDCARD_TOKEN_BODY = 2 * _MAX_WILDCARD_NAME_LENGTH + 1  # category, separator, and card
_DUNDER_WC_RE = re.compile(rf"__(?!_)((?:(?!__)[^\n\r]){{1,{_MAX_WILDCARD_TOKEN_BODY}}}?)(?<!_)__")
_ANGLE_WC_RE = re.compile(
    rf"<([^<>:\n\r/\\]{{1,{_MAX_WILDCARD_NAME_LENGTH}}}):([^<>\n\r]{{1,{_MAX_WILDCARD_NAME_LENGTH}}})>"
)


def expand_wildcards_in_text(
    owner_id: str,
    text: str,
    *,
    rng: random.Random | None = None,
    advance_seq: bool = True,
    max_depth: int = 6,
    sequence: WildcardSequence | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Expand dynamic wildcard tokens in a prompt string.

    Supported syntaxes:
      - Primary: __category/card__, __category/随机__, __category/顺序__, __card__
      - NAI-compatible: <category:card>, <category:随机>, <category:顺序>
        (automatically skips reserved <lora:...>, <lyco:...>, <hypernet:...>, and unknown categories)
    """
    if not text or ("__" not in text and "<" not in text):
        return text, []
    root = _wc_root(owner_id)
    if not root.is_dir():
        return text, []
    r = rng or random.Random()
    available_types = set(list_wildcard_types(owner_id))
    if not available_types:
        return text, []

    expansions: list[dict[str, str]] = []
    current = text

    for _depth in range(max_depth):
        changed = False

        def _replace_dunder(match: re.Match[str]) -> str:
            nonlocal changed
            body = match.group(1).strip()
            if not body:
                return match.group(0)
            cat: str | None = None
            selector: str | None = None
            if "/" in body:
                parts = body.split("/", 1)
                c, s = parts[0].strip(), parts[1].strip()
                if c in available_types and s:
                    cat, selector = c, s
            elif ":" in body:
                parts = body.split(":", 1)
                c, s = parts[0].strip(), parts[1].strip()
                if c in available_types and s:
                    cat, selector = c, s
            else:
                if body in available_types:
                    cat, selector = body, "随机"
                else:
                    for candidate_cat in sorted(available_types):
                        cat_dir = _resolve_category_dir(owner_id, candidate_cat)
                        if cat_dir is not None and _resolve_card_txt(cat_dir, body) is not None:
                            cat, selector = candidate_cat, body
                            break
            if not cat or not selector:
                return match.group(0)
            val, picked_card = _pick_from_category(
                owner_id,
                cat,
                selector,
                r,
                advance_seq=advance_seq,
                sequence=sequence,
            )
            if val is None:
                return match.group(0)
            changed = True
            expansions.append({
                "token": match.group(0),
                "category": cat,
                "card": picked_card or selector,
                "value": val,
            })
            return val

        def _replace_angle(match: re.Match[str]) -> str:
            nonlocal changed
            cat = match.group(1).strip()
            selector = match.group(2).strip()
            if not cat or not selector or cat.lower() in _RESERVED_ANGLE_PREFIXES:
                return match.group(0)
            if cat not in available_types:
                return match.group(0)
            val, picked_card = _pick_from_category(
                owner_id,
                cat,
                selector,
                r,
                advance_seq=advance_seq,
                sequence=sequence,
            )
            if val is None:
                return match.group(0)
            changed = True
            expansions.append({
                "token": match.group(0),
                "category": cat,
                "card": picked_card or selector,
                "value": val,
            })
            return val

        next_text = _DUNDER_WC_RE.sub(_replace_dunder, current)
        next_text = _ANGLE_WC_RE.sub(_replace_angle, next_text)
        current = next_text
        if not changed:
            break

    return current, expansions


def expand_wildcards_in_params(
    owner_id: str,
    manifest: dict[str, Any],
    params: dict[str, Any],
    *,
    advance_seq: bool = True,
    sequence: WildcardSequence | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, str]]]]:
    """Expand wildcards across string/text prompt parameters in resolved job params."""
    if not isinstance(params, dict):
        return params, {}
    raw_specs = manifest.get("parameters") or []
    specs_by_key: dict[str, dict[str, Any]] = {}
    if isinstance(raw_specs, list):
        for item in raw_specs:
            if isinstance(item, dict):
                k = item.get("id") or item.get("key") or item.get("name")
                if k:
                    specs_by_key[str(k)] = item
    elif isinstance(raw_specs, dict):
        for k, item in raw_specs.items():
            if isinstance(item, dict):
                specs_by_key[str(k)] = item

    next_params = dict(params)
    all_expansions: dict[str, list[dict[str, str]]] = {}
    rng = random.Random()

    for key, val in params.items():
        if not isinstance(val, str) or ("__" not in val and "<" not in val):
            continue
        spec = specs_by_key.get(key) or {}
        ptype = str(spec.get("type") or "string").lower()
        if ptype not in {"string", "text", ""}:
            continue
        if spec.get("format") == "json" or spec.get("widget") == "json":
            continue
        expanded, exps = expand_wildcards_in_text(
            owner_id,
            val,
            rng=rng,
            advance_seq=advance_seq,
            sequence=sequence,
        )
        if exps:
            next_params[key] = expanded
            all_expansions[key] = exps

    return next_params, all_expansions


# ---------------------------------------------------------------------------
# PoseWear 19 Catalogs + Blindbox Draw
# ---------------------------------------------------------------------------

POSEWEAR_CATALOG_META: list[tuple[str, str, str, bool]] = [
    # (key, label, icon, booru_specific)
    ("characters", "角色", "👤", True),
    ("poses", "姿势", "🕺", False),
    ("anime", "二次元服装", "👗", False),
    ("costumes", "常规服装", "👔", False),
    ("expressions", "表情", "😊", False),
    ("hair", "发型", "💇", False),
    ("body_parts", "身体部位", "🧬", False),
    ("camera", "镜头画幅", "🎥", False),
    ("accessories", "配饰鞋袜", "🧦", False),
    ("art_style", "质感媒介", "🖌️", False),
    ("dynasties", "古风服饰", "🏮", False),
    ("scenes", "场景", "🏞️", False),
    ("lights", "光影", "💡", False),
    ("props", "道具", "🎸", False),
    ("furniture", "家具", "🪑", False),
    ("depths", "景深姿势", "📐", False),
    ("portraits", "人像构图", "📷", False),
    ("adult_props", "情趣道具", "🎀", False),
    ("danbooru_dict", "全量词典", "📖", True),
]

_CHAR_SERIES_RULES = [
    ("蔚蓝档案", "blue_archive"),
    ("原神", "genshin_impact"),
    ("崩坏：星穹铁道", "honkai:_star_rail"),
    ("明日方舟", "arknights"),
    ("碧蓝航线", "azur_lane"),
    ("赛马娘", "umamusume"),
    ("FGO / Fate", "fate"),
    ("绝区零", "zenless_zone_zero"),
    ("鸣潮", "wuthering_waves"),
    ("东方Project", "touhou"),
    ("Vocaloid", "vocaloid"),
    ("Hololive", "hololive"),
    ("偶像大师", "idolmaster"),
]

_DICT_SUBCAT_ORDER = [
    "超热门通用 (≥5万)",
    "高频通用 (1万-5万)",
    "常用通用 (2千-1万)",
    "细分通用 (500-2千)",
    "作品 / 版权",
    "画质 / 元信息",
]

_BODY_PARTS = [
    ("loc_head_top", "头顶 / 发旋", "top of head, head", "基础部位"),
    ("loc_forehead", "额头", "forehead", "基础部位"),
    ("loc_temples", "太阳穴 / 鬓角", "temples, sideburns", "基础部位"),
    ("loc_eyebrows", "眉毛", "eyebrows", "基础部位"),
    ("loc_eyes", "眼睛 / 眼眸", "eyes", "基础部位"),
    ("loc_eyelids", "眼睑 / 双眼皮", "eyelids, double eyelids", "基础部位"),
    ("loc_nose", "鼻子 / 鼻梁", "nose, nose bridge", "基础部位"),
    ("loc_cheeks", "脸颊 / 苹果肌", "cheeks", "基础部位"),
    ("loc_ears", "耳朵 / 耳垂", "ears, earlobes", "基础部位"),
    ("loc_lips", "嘴唇", "lips", "基础部位"),
    ("loc_mouth", "口腔 / 嘴角", "mouth, open mouth", "基础部位"),
    ("loc_tongue", "舌头", "tongue, tongue out", "基础部位"),
    ("loc_chin", "下巴 / 下颌线", "chin, jawline", "基础部位"),
    ("loc_neck", "脖子 / 颈部", "neck", "基础部位"),
    ("loc_nape", "后颈 / 颈背", "nape, back of neck", "基础部位"),
    ("loc_throat", "喉咙 / 颈窝", "throat, hollow of throat", "基础部位"),
    ("loc_collarbone", "锁骨（部位）", "collarbone", "基础部位"),
    ("loc_shoulders", "肩膀", "shoulders", "基础部位"),
    ("loc_armpits", "腋下 / 腋窝", "armpits", "基础部位"),
    ("loc_chest", "胸口 / 胸前", "chest, upper chest", "基础部位"),
    ("loc_cleavage", "锁骨下方 / 事业线", "cleavage", "基础部位"),
    ("loc_ribs", "肋骨 / 侧胸线条", "ribs, side torso", "基础部位"),
    ("loc_upper_back", "上背 / 肩胛骨", "upper back, shoulder blades", "基础部位"),
    ("loc_lower_back", "后腰 / 腰窝", "lower back, back dimples", "基础部位"),
    ("loc_waist", "腰部 / 侧腰", "waist, side waist", "基础部位"),
    ("loc_stomach", "腹部 / 小腹", "stomach, belly, abdomen", "基础部位"),
    ("loc_navel", "肚脐", "navel, belly button", "基础部位"),
    ("loc_hips", "胯部 / 髋骨", "hips, hip bones", "基础部位"),
    ("loc_pelvic_curtain", "人鱼线 / 骨盆线", "pelvic lines, hip bones, iliac crest", "基础部位"),
    ("loc_buttocks", "臀部 / 臀线", "ass, buttocks, glutes", "基础部位"),
    ("loc_upper_arms", "上臂 / 大臂", "upper arms, arms", "基础部位"),
    ("loc_elbows", "手肘 / 肘窝", "elbows", "基础部位"),
    ("loc_forearms", "前臂 / 小臂", "forearms", "基础部位"),
    ("loc_wrists", "手腕", "wrists", "基础部位"),
    ("loc_hands", "手背 / 手掌", "hands, palms", "基础部位"),
    ("loc_fingers", "手指 / 指尖", "fingers, fingertips", "基础部位"),
    ("loc_thighs", "大腿", "thighs", "基础部位"),
    ("loc_inner_thighs", "大腿内侧", "inner thighs, between thighs", "基础部位"),
    ("loc_thigh_gap", "大腿缝", "thigh gap", "基础部位"),
    ("loc_knees", "膝盖 / 膝窝", "knees, back of knees", "基础部位"),
    ("loc_calves", "小腿 / 腿肚", "calves, lower legs", "基础部位"),
    ("loc_ankles", "脚踝 / 踝骨", "ankles", "基础部位"),
    ("loc_instep", "脚背 / 足弓", "instep, arched foot, top of feet", "基础部位"),
    ("loc_soles", "脚底 / 足底", "soles, foot soles", "基础部位"),
    ("loc_heels", "脚后跟", "heels, foot heels", "基础部位"),
    ("loc_toes", "脚趾", "toes", "基础部位"),
    ("heterochromia", "异色瞳", "heterochromia, multicolored eyes", "眼部瞳孔"),
    ("glowing_eyes", "发光瞳", "glowing eyes, luminous eyes", "眼部瞳孔"),
    ("star_pupils", "星辰瞳 / 星星眼", "symbol-shaped pupils, star-shaped pupils, sparkling eyes", "眼部瞳孔"),
    ("heart_pupils", "爱心瞳", "heart-shaped pupils, detailed eyes", "眼部瞳孔"),
    ("slit_pupils", "猫眼 / 竖瞳", "slit pupils, cat eyes", "眼部瞳孔"),
    ("ringed_eyes", "环状瞳 / 同心圆瞳", "ringed eyes, concentric pupils", "眼部瞳孔"),
    ("tareme", "下垂眼 / 狗狗眼", "tareme, gentle eyes, soft gaze", "眼部瞳孔"),
    ("tsurime", "上挑眼 / 猫系眼", "tsurime, sharp eyes", "眼部瞳孔"),
    ("long_eyelashes", "长睫毛", "long eyelashes, detailed eyes", "眼部瞳孔"),
    ("aegyo_sal", "卧蚕 / 桃花眼", "aegyo sal, lower eyelashes, charming eyes", "眼部瞳孔"),
    ("half_closed_eyes", "半眯眼 / 慵懒眼神", "half-closed eyes, lidded eyes", "眼部瞳孔"),
    ("empty_eyes", "无高光空洞眼 / 病娇眼", "empty eyes, dull eyes, lifeless eyes", "眼部瞳孔"),
    ("black_sclera", "黑巩膜 / 异色眼白", "black sclera, colored sclera", "眼部瞳孔"),
    ("eyebags", "微黑眼圈 / 倦怠感", "bags under eyes, tired eyes", "眼部瞳孔"),
    ("gradient_eyes", "渐变宝石瞳", "gradient eyes, jewel-like eyes, glossy eyes", "眼部瞳孔"),
    ("mole_under_eye", "泪痣", "mole under eye, beauty mark", "面部五官"),
    ("mole_under_mouth", "唇边痣 / 美人痣", "mole under mouth, beauty mark", "面部五官"),
    ("freckles", "雀斑", "freckles, nose freckles", "面部五官"),
    ("dimples", "甜美酒窝", "dimples, charming smile", "面部五官"),
    ("fang", "小虎牙", "fang, cute fang", "面部五官"),
    ("sharp_teeth", "鲨鱼齿", "sharp teeth, grin", "面部五官"),
    ("parted_lips", "微张双唇 / 水润唇妆", "parted lips, glossy lips", "面部五官"),
    ("plump_lips", "饱满嘟嘟唇", "plump lips, soft lips, lip gloss", "面部五官"),
    ("biting_lip", "轻咬下唇", "biting own lip, expressive lips", "面部五官"),
    ("pointy_ears", "精灵尖耳", "pointy ears, elf ears", "面部五官"),
    ("long_pointy_ears", "超长精灵耳", "long pointy ears, slender elf ears", "面部五官"),
    ("blush_cheeks", "微醺红晕", "light blush, rosy cheeks", "面部五官"),
    ("ear_blush", "耳尖泛红", "ear blush, red ears, shy flush", "面部五官"),
    ("thick_eyebrows", "英气粗眉 / 剑眉", "thick eyebrows, expressive eyebrows", "面部五官"),
    ("thin_eyebrows", "纤细弯眉", "thin eyebrows, delicate eyebrows", "面部五官"),
    ("petite", "娇小玲珑", "petite, small frame, slender", "身材比例"),
    ("slender", "纤细修长", "slender, slim body, graceful proportions", "身材比例"),
    ("tall_model", "高挑模特身材", "tall female, long limbs, model proportions", "身材比例"),
    ("flat_chest", "纤瘦平胸 / 少年感", "flat chest, slender torso, petite", "身材比例"),
    ("small_breasts", "小巧匀称上围", "small breasts, delicate frame", "身材比例"),
    ("medium_breasts", "标准匀称身材", "medium breasts, balanced proportions", "身材比例"),
    ("large_breasts", "丰满傲人曲线", "large breasts, curvy, hourglass figure", "身材比例"),
    ("curvy_hips", "圆润宽胯 / 沙漏曲线", "wide hips, curvy, hourglass figure", "身材比例"),
    ("athletic", "运动紧致 / 马甲线", "athletic, toned body, abs, defined midriff", "身材比例"),
    ("muscular_female", "力量感肌肉线条", "muscular female, toned muscles, athletic build", "身材比例"),
    ("soft_belly", "柔美腰腹曲线", "soft belly, slender waist, gentle curves", "身材比例"),
    ("narrow_waist", "纤细蚂蚁腰", "narrow waist, slender waist", "身材比例"),
    ("long_legs", "修长大长腿", "long legs, slender legs", "身材比例"),
    ("thick_thighs", "肉感大腿 / 勒肉感", "thick thighs, soft thighs, skindentation", "身材比例"),
    ("swan_neck", "修长天鹅颈", "long neck, slender neck", "肩颈腰背"),
    ("collarbone", "精致锁骨", "collarbone, hollow of throat, delicate neck", "肩颈腰背"),
    ("neck_mole", "颈侧痣 / 锁骨痣", "mole on neck, mole on collarbone", "肩颈腰背"),
    ("bare_shoulders", "香肩 / 露肩线条", "bare shoulders, delicate shoulders", "肩颈腰背"),
    ("bare_back", "修长美背 / 蝴蝶骨", "bare back, shoulder blades, back view", "肩颈腰背"),
    ("spinal_line", "背部脊柱沟线条", "back, slender back, graceful posture", "肩颈腰背"),
    ("midriff_navel", "小蛮腰与肚脐", "midriff, navel, slim waist", "肩颈腰背"),
    ("neck_blush", "颈肩泛红微晕", "neck blush, shoulder blush", "肩颈腰背"),
    ("broad_shoulders", "挺拔宽肩（男/御姐）", "broad shoulders, strong silhouette", "肩颈腰背"),
    ("slender_arms", "纤细手臂与腕线", "slender arms, delicate wrists", "肩颈腰背"),
    ("slender_hands", "纤长玉手 / 钢琴手", "delicate hands, slender fingers, graceful hands", "手足细节"),
    ("nail_polish", "精致美甲 / 涂指甲油", "nail polish, manicured nails, fingernails", "手足细节"),
    ("long_nails", "修长尖美甲", "long fingernails, ornate nail art", "手足细节"),
    ("hand_focus", "手部特写构图", "hand focus, detailed fingers", "手足细节"),
    ("bare_legs", "光滑修长美腿", "bare legs, smooth legs", "手足细节"),
    ("slender_calves", "纤细小腿与脚踝", "slender calves, delicate ankles", "手足细节"),
    ("leg_focus", "腿部线条特写", "leg focus, long legs", "手足细节"),
    ("barefoot", "赤足 / 脚踝细节", "barefoot, delicate ankles, bare feet", "手足细节"),
    ("arched_feet", "脚背弓起与脚趾细节", "feet, arched foot, delicate toes", "手足细节"),
    ("foot_focus", "足部特写构图", "foot focus, soles, barefoot", "手足细节"),
    ("paw_hands", "毛绒兽爪 / 肉球手", "animal hands, paws, paw pads", "手足细节"),
    ("cat_ears_tail", "猫耳 + 猫尾", "cat ears, cat tail, animal ears", "兽耳幻想"),
    ("fox_ears_tail", "狐耳 + 蓬松狐尾", "fox ears, fluffy fox tail, animal ears", "兽耳幻想"),
    ("nine_tails", "九尾狐 / 多尾", "multiple tails, nine tails, fluffy fox tails", "兽耳幻想"),
    ("rabbit_ears", "长兔耳 + 毛球尾", "rabbit ears, rabbit tail", "兽耳幻想"),
    ("floppy_ears", "垂耳（兔耳/犬耳）", "floppy ears, droopy animal ears", "兽耳幻想"),
    ("wolf_ears_tail", "狼耳 + 狼尾", "wolf ears, wolf tail", "兽耳幻想"),
    ("demon_horns", "恶魔弯角", "demon horns, curved horns", "兽耳幻想"),
    ("ram_horns", "盘旋羊角", "ram horns, curled horns", "兽耳幻想"),
    ("oni_horns", "鬼族单角 / 双角", "oni horns, forehead horns", "兽耳幻想"),
    ("dragon_horns_tail", "龙角 + 龙尾 + 龙鳞", "dragon horns, dragon tail, dragon scales", "兽耳幻想"),
    ("angel_wings_halo", "天使羽翼 + 光环", "angel wings, feathered wings, halo", "兽耳幻想"),
    ("demon_wings_tail", "恶魔蝠翼 + 尖尾", "demon wings, bat wings, demon tail", "兽耳幻想"),
    ("fairy_wings", "半透明妖精翅", "fairy wings, translucent wings, iridescent", "兽耳幻想"),
    ("energy_wings", "光翼 / 晶化能量翼", "luminous wings, crystal wings, glowing wings", "兽耳幻想"),
    ("mermaid_tail", "人鱼鱼尾与珠光鳞片", "mermaid tail, iridescent scales, fish fins", "兽耳幻想"),
    ("doll_joints", "球形人偶关节 (BJD)", "ball-jointed doll, doll joints, porcelain limbs", "机械人偶"),
    ("cyber_arms", "赛博机械义肢手臂", "mechanical arms, cybernetic limbs, futuristic joints", "机械人偶"),
    ("cyber_legs", "机械义腿 / 仿生腿", "mechanical legs, prosthetic legs, cybernetic", "机械人偶"),
    ("android_seams", "仿生人面板接缝", "android, cybernetic face seams, subtle mechanical lines", "机械人偶"),
    ("crystal_body", "晶化 / 半透明琉璃肢体", "translucent body, crystal limbs, ethereal glow", "机械人偶"),
    ("halo_tech", "科幻悬浮光环（二游风）", "geometric halo, glowing tech halo, floating halo", "机械人偶"),
    ("pale_skin", "冷白皮 / 雪白瓷肌", "pale skin, porcelain skin", "肤色印记"),
    ("fair_skin", "粉白通透肌", "fair skin, soft glowing skin", "肤色印记"),
    ("tan_skin", "小麦色健康肌", "tanned skin, sun-kissed skin", "肤色印记"),
    ("tanlines", "阳光晒痕", "tanlines, tanned skin", "肤色印记"),
    ("dark_skin", "深色魅惑肌", "dark skin, dark-skinned female", "肤色印记"),
    ("albino_look", "白化美学（雪肤白睫）", "albino aesthetic, white eyelashes, pale complexion", "肤色印记"),
    ("glossy_skin", "水润光泽肌", "glossy skin, shiny skin, luminous highlights", "肤色印记"),
    ("wet_skin", "水珠湿润肌肤", "wet skin, water droplets on skin", "肤色印记"),
    ("sweat_glow", "运动微汗光泽", "light sweat, glistening skin, sweatdrop", "肤色印记"),
    ("tattoo_mark", "艺术纹身 / 花臂印记", "tattoo, intricate body markings", "肤色印记"),
    ("glowing_runes", "发光魔法符文印记", "glowing tattoo, luminous runes on skin", "肤色印记"),
    ("battle_scar", "战损伤疤 / 划痕", "scar, facial scar, subtle battle scar", "肤色印记"),
    ("bandages_wrap", "创可贴 / 绷带缠绕", "bandaid on face, bandages, wrapped limbs", "肤色印记"),
]

_CAMERA_TAGS = [
    ("face_closeup", "面部特写", "close-up, face focus, portrait", "画幅景别"),
    ("portrait", "大头胸像", "portrait, head and shoulders", "画幅景别"),
    ("upper_body", "半身像", "upper body, medium shot", "画幅景别"),
    ("cowboy_shot", "牛仔镜头（大腿以上）", "cowboy shot, three-quarter view", "画幅景别"),
    ("full_body", "全身完整入画", "full body, feet in frame", "画幅景别"),
    ("wide_shot", "大远景 / 人物融景", "wide shot, very wide shot, scenery focus", "画幅景别"),
    ("extreme_closeup", "极近特写（眼唇局部）", "extreme close-up, eye focus", "画幅景别"),
    ("cropped_torso", "半身裁切艺术感", "cropped torso, stylish framing", "画幅景别"),
    ("from_above", "俯拍 / 高机位", "from above, high angle", "拍摄视角"),
    ("from_below", "仰拍 / 低机位（显腿长）", "from below, low angle", "拍摄视角"),
    ("straight_on", "平视正机位", "straight-on, eye-level shot", "拍摄视角"),
    ("from_side", "侧面轮廓视角", "from side, profile", "拍摄视角"),
    ("from_behind", "背影视角", "from behind, back view", "拍摄视角"),
    ("over_shoulder", "过肩回眸视角", "over the shoulder, looking back", "拍摄视角"),
    ("pov", "第一人称主观视角 (POV)", "pov, first-person view", "拍摄视角"),
    ("pov_hands", "第一人称牵手/互动视角", "pov hands, reaching towards viewer", "拍摄视角"),
    ("birds_eye", "上帝视角 / 顶拍", "top-down, bird's-eye view, overhead shot", "拍摄视角"),
    ("worms_eye", "超低贴地仰拍", "worm's-eye view, dramatic low angle", "拍摄视角"),
    ("dutch_angle", "倾斜镜头（动感）", "dutch angle, tilted frame, dynamic angle", "镜头构图"),
    ("fisheye", "鱼眼超广角镜头", "fisheye, wide-angle lens, foreshortening", "镜头构图"),
    ("foreshortening", "强透视 / 伸手出屏感", "foreshortening, intense perspective", "镜头构图"),
    ("depth_of_field", "浅景深 / 背景虚化", "depth of field, blurry background, bokeh", "镜头构图"),
    ("foreground_blur", "前景虚化层次感", "blurry foreground, depth of field", "镜头构图"),
    ("cinematic_comp", "电影宽画幅构图", "cinematic composition, rule of thirds, letterboxed", "镜头构图"),
    ("symmetrical", "对称构图", "symmetrical composition, centered", "镜头构图"),
    ("framing_border", "画框 / 窗框套景构图", "frame within a frame, window framing", "镜头构图"),
    ("reflection", "镜面 / 水面倒影构图", "reflection, mirror reflection", "镜头构图"),
    ("motion_blur", "动态模糊 / 速度感", "motion blur, dynamic motion", "镜头构图"),
    ("looking_at_viewer", "直视镜头", "looking at viewer, eye contact", "视线交互"),
    ("looking_away", "看向画面外（故事感）", "looking away, candid shot", "视线交互"),
    ("looking_back", "回头看镜头", "looking back, looking at viewer", "视线交互"),
    ("looking_up", "仰头望向镜头", "looking up, upturned eyes", "视线交互"),
    ("looking_down", "低头俯视镜头", "looking down, looking down at viewer", "视线交互"),
    ("looking_to_side", "侧目瞥视", "looking to the side, sidelong glance", "视线交互"),
]

_ACCESSORIES_TAGS = [
    ("white_thighhighs", "纯白过膝袜 / 白丝", "white thighhighs, zettai ryouiki", "丝袜腿饰"),
    ("black_thighhighs", "黑丝过膝袜", "black thighhighs, sheer thighhighs", "丝袜腿饰"),
    ("black_pantyhose", "黑色连裤袜 / 黑丝", "black pantyhose, sheer legwear", "丝袜腿饰"),
    ("white_pantyhose", "白色连裤袜 / 白丝", "white pantyhose, translucent legwear", "丝袜腿饰"),
    ("fishnets", "渔网袜", "fishnet thighhighs, fishnets", "丝袜腿饰"),
    ("lace_thighhighs", "蕾丝花边过膝袜", "lace-trimmed legwear, thighhighs", "丝袜腿饰"),
    ("garter_straps", "吊袜带 / 腿环", "garter straps, thigh strap, garter belt", "丝袜腿饰"),
    ("loose_socks", "JK 泡泡袜", "loose socks, white socks", "丝袜腿饰"),
    ("kneehighs", "中筒小腿袜", "kneehighs, striped socks", "丝袜腿饰"),
    ("bare_legs_anklet", "光腿 + 脚链", "bare legs, anklet", "丝袜腿饰"),
    ("hair_ribbon", "大蝴蝶结发带", "hair ribbon, hair bow", "头饰发饰"),
    ("hairclip", "精致发卡 / 侧边夹", "hairclip, hair ornament", "头饰发饰"),
    ("beret", "贝雷帽", "beret, stylish hat", "头饰发饰"),
    ("witch_hat", "尖顶魔女帽", "witch hat, wide-brimmed hat", "头饰发饰"),
    ("maid_headdress", "蕾丝女仆发箍", "maid headdress, frilled hairband", "头饰发饰"),
    ("flower_hair", "鲜花发饰 / 花环", "hair flower, floral hair ornament", "头饰发饰"),
    ("tiara_crown", "皇冠 / 宝石头冠", "tiara, mini crown, jeweled ornament", "头饰发饰"),
    ("headphones", "头戴式耳机", "headphones, headphones around neck", "头饰发饰"),
    ("hairpin_chinese", "古风发簪 / 步摇", "hairpin, tassel hair ornament", "头饰发饰"),
    ("round_glasses", "细框圆眼镜", "round eyewear, thin-framed glasses", "眼镜首饰"),
    ("under_rim_glasses", "半框 / 下框眼镜", "under-rim eyewear, glasses", "眼镜首饰"),
    ("sunglasses", "墨镜 / 架在头顶", "sunglasses, eyewear on head", "眼镜首饰"),
    ("black_choker", "黑色项圈 / Choker", "black choker, neck ribbon", "眼镜首饰"),
    ("lace_choker", "蕾丝颈链", "lace choker, pendant choker", "眼镜首饰"),
    ("pearl_necklace", "珍珠项链", "pearl necklace, jewelry", "眼镜首饰"),
    ("drop_earrings", "长款流苏/宝石耳环", "drop earrings, crystal earrings", "眼镜首饰"),
    ("piercings", "潮流耳钉 / 耳骨夹", "ear piercing, multiple earrings", "眼镜首饰"),
    ("fingerless_gloves", "露指手套", "fingerless gloves, black gloves", "手套袖饰"),
    ("elbow_gloves", "过肘礼服长手套", "elbow gloves, satin gloves", "手套袖饰"),
    ("lace_gloves", "蕾丝短手套", "lace gloves, bridal gloves", "手套袖饰"),
    ("detached_sleeves", "分离式袖套", "detached sleeves, wide sleeves", "手套袖饰"),
    ("arm_warmers", "针织袖套 / 暖袖", "arm warmers, wrist cuffs", "手套袖饰"),
    ("bracelet_rings", "手链与戒指叠戴", "bracelet, rings, delicate jewelry", "手套袖饰"),
    ("mary_janes", "玛丽珍漆皮小皮鞋", "mary janes, glossy shoes", "鞋靴包袋"),
    ("loafers", "JK 乐福鞋", "loafers, brown loafers", "鞋靴包袋"),
    ("knee_boots", "及膝长靴 / 骑士靴", "knee boots, leather boots", "鞋靴包袋"),
    ("high_heels", "细高跟鞋 / 绑带跟", "high heels, strappy heels", "鞋靴包袋"),
    ("sneakers", "潮流运动板鞋", "sneakers, casual shoes", "鞋靴包袋"),
    ("crossbody_bag", "精致斜挎小包", "shoulder bag, crossbody bag", "鞋靴包袋"),
    ("school_bag", "日系手提书包", "school bag, bag charm", "鞋靴包袋"),
]

_ART_STYLE_TAGS = [
    ("impasto", "厚涂油画质感", "impasto, painterly, visible brushstrokes, rich texture", "涂色笔触"),
    ("cel_shading", "赛璐璐动画平涂", "cel shading, crisp lineart, anime coloring, clean colors", "涂色笔触"),
    ("semi_impasto", "日系半厚涂（赛璐璐融合）", "semi-impasto, soft shading, detailed anime coloring", "涂色笔触"),
    ("flat_color", "扁平插画 / 潮酷平涂", "flat color, graphic illustration, bold shapes", "涂色笔触"),
    ("glossy_render", "高光果冻 / 晶莹质感", "glossy, luminous highlights, polished rendering, translucent", "涂色笔触"),
    ("delicate_lineart", "精致细线稿 + 轻上色", "fine lineart, delicate lines, light shading, airy feel", "涂色笔触"),
    ("bold_outline", "粗描边漫画感", "thick outline, bold lineart, pop art vibe", "涂色笔触"),
    ("soft_pastel", "粉彩柔和奶油风", "pastel colors, soft rendering, gentle gradients", "涂色笔触"),
    ("watercolor", "透明水彩晕染", "watercolor (medium), wet on wet, watercolor paper texture", "传统媒介"),
    ("oil_painting", "古典油画画布质感", "oil painting (medium), canvas texture, classical aesthetic", "传统媒介"),
    ("acrylic_gouache", "水粉 / 丙烯哑光质感", "gouache (medium), matte finish, opaque brushstrokes", "传统媒介"),
    ("colored_pencil", "彩铅手绘质感", "colored pencil (medium), sketchy shading, warm texture", "传统媒介"),
    ("pencil_sketch", "铅笔素描 / 速写感", "graphite (medium), pencil sketch, hatching, monochrome", "传统媒介"),
    ("ink_wash", "水墨国风晕染", "ink wash painting, sumi-e, flowing ink, rice paper texture", "传统媒介"),
    ("stained_glass", "彩色玻璃 / 华丽镶嵌", "stained glass, jewel tones, ornate linework", "传统媒介"),
    ("ukiyo_e", "浮世绘木版画风", "ukiyo-e, woodblock print texture, traditional Japanese art", "传统媒介"),
    ("retro_90s", "90年代复古赛璐璐动画", "1990s (style), retro artstyle, vintage anime aesthetic", "时代后期"),
    ("film_grain", "胶片颗粒 / 空气感", "film grain, analog film aesthetic, subtle vignette", "时代后期"),
    ("chromatic_aberration", "色散 / 赛博光学边缘", "chromatic aberration, optical aberration, glowing edges", "时代后期"),
    ("soft_focus", "柔焦梦幻 / 雾面滤镜", "soft focus, dreamy atmosphere, blooming highlights", "时代后期"),
    ("bloom_glow", "高光溢出 / 圣光柔晕", "bloom, halation, glowing light, ethereal", "时代后期"),
    ("halftone_manga", "网点纸黑白漫画感", "manga (style), screentone, halftone, crisp ink", "时代后期"),
    ("pixel_art", "精致像素艺术", "pixel art, crisp pixels, retro game aesthetic", "时代后期"),
    ("chiaroscuro", "强明暗对比 / 伦勃朗光感", "chiaroscuro, dramatic shadows, high contrast", "明暗色调"),
    ("high_key", "高明度通透日系小清新", "high key, bright airy lighting, pure whites, clean aesthetic", "明暗色调"),
    ("low_key", "低调暗黑深邃氛围", "low key, dark aesthetic, moody shadows, dramatic", "明暗色调"),
    ("muted_morandi", "莫兰迪低饱和高级灰", "muted colors, desaturated palette, understated elegance", "明暗色调"),
    ("vivid_pop", "高饱和霓虹撞色", "vibrant colors, vivid palette, colorful contrast", "明暗色调"),
    ("limited_palette", "限定双色 / 少色系高级感", "limited palette, selective color, artistic restraint", "明暗色调"),
    ("warm_cinematic", "电影暖橙青色调", "teal and orange, cinematic color grading, atmospheric", "明暗色调"),
]

_ADULT_PROPS = [
    ("egg_vibrator", "跳蛋", "egg vibrator, vibrator under clothes", "振动类"),
    ("remote_vibrator", "遥控跳蛋", "remote control vibrator, holding remote control", "振动类"),
    ("vibrator", "振动棒", "vibrator, sex toy", "振动类"),
    ("magic_wand", "电动按摩棒", "hitachi magic wand, vibrator", "振动类"),
    ("dildo", "假阳具", "dildo, sex toy", "玩具类"),
    ("suction_dildo", "吸盘玩具", "suction cup dildo, sex toy", "玩具类"),
    ("anal_beads", "拉珠", "anal beads, sex toy", "玩具类"),
    ("tail_plug", "兽尾肛塞", "butt plug, tail plug", "玩具类"),
    ("jewel_plug", "宝石肛塞", "butt plug, jeweled butt plug", "玩具类"),
    ("nipple_clamps", "乳夹 / 链条夹", "nipple clamps, chain", "饰品道具"),
    ("nipple_vibrator", "震动乳贴", "nipple vibrators, sex toy", "振动类"),
    ("collar_leash", "项圈与牵引绳", "collar, leash, bell collar", "束缚配饰"),
    ("handcuffs", "手铐", "handcuffs, wrists bound", "束缚配饰"),
    ("fuzzy_handcuffs", "毛绒手铐", "fuzzy handcuffs, pink handcuffs", "束缚配饰"),
    ("blindfold", "丝绸眼罩", "blindfold, lace blindfold", "束缚配饰"),
    ("ribbon_bondage", "丝带捆绑", "ribbon bondage, tied up, silk ribbon", "束缚配饰"),
    ("shibari", "龟甲缚 / 绳艺", "rope, shibari, bondage", "束缚配饰"),
    ("ball_gag", "口球", "ball gag, gag", "束缚配饰"),
    ("vibrator_panties", "震动内裤", "vibrator in panties, wet panties", "振动类"),
    ("feather_tickle", "羽毛挑逗", "feather, holding feather, teasing", "情趣小物"),
    ("riding_crop", "马鞭 / 小皮鞭", "riding crop, whip", "情趣小物"),
    ("ankle_cuffs", "脚铐", "ankle cuffs, shackles", "束缚配饰"),
]

_EXTRA_TEXT_CATALOGS = {
    "camera": ("cam", _CAMERA_TAGS),
    "accessories": ("acc", _ACCESSORIES_TAGS),
    "art_style": ("art", _ART_STYLE_TAGS),
}

_OC_SPECIES = [
    ("人类少女", "human girl", "少女"),
    ("猫耳娘", "cat girl, cat ears, cat tail", "猫娘"),
    ("狐耳娘", "fox girl, fox ears, fluffy fox tail", "狐娘"),
    ("兔耳娘", "bunny girl, rabbit ears, rabbit tail", "兔娘"),
    ("狼耳娘", "wolf girl, wolf ears, wolf tail", "狼娘"),
    ("精灵少女", "elf, pointy ears", "精灵"),
    ("魅魔少女", "succubus, demon horns, demon tail, demon wings", "魅魔"),
    ("龙娘", "dragon girl, dragon horns, dragon tail", "龙娘"),
    ("天使少女", "angel, halo, white wings", "天使"),
    ("吸血鬼少女", "vampire, sharp fangs, red eyes", "吸血鬼"),
    ("神社巫女", "miko, shrine maiden", "巫女"),
    ("魔法少女", "magical girl", "魔法少女"),
    ("大小姐", "ojou-sama, noble girl", "大小姐"),
    ("赛博少女", "cyberpunk girl, futuristic accessories", "赛博"),
    ("幽灵少女", "ghost girl, translucent hair", "幽灵"),
    ("机械姬", "android girl, mechanical joints", "机械姬"),
]

_OC_HAIR_COLORS = [
    ("银白发", "silver hair"),
    ("金发", "blonde hair"),
    ("黑发", "black hair"),
    ("粉发", "pink hair"),
    ("浅蓝发", "light blue hair"),
    ("淡紫发", "lavender hair"),
    ("酒红发", "red hair"),
    ("亚麻棕发", "light brown hair"),
    ("薄荷绿发", "aqua hair"),
    ("白发挑染", "white hair, multicolored hair"),
]

_OC_EYE_COLORS = [
    ("红瞳", "red eyes"),
    ("金瞳", "golden eyes"),
    ("蓝瞳", "blue eyes"),
    ("紫瞳", "purple eyes"),
    ("翠绿瞳", "green eyes"),
    ("粉瞳", "pink eyes"),
    ("异色瞳", "heterochromia"),
    ("琥珀瞳", "amber eyes"),
]

_OC_VIBES = [
    ("娇小可爱", "petite, cute"),
    ("清纯元气", "cheerful, youthful"),
    ("优雅修长", "slender, elegant"),
    ("温柔御姐", "mature female, gentle"),
    ("高冷美少女", "cool beauty, aloof"),
    ("软萌慵懒", "soft, dreamy"),
]


def _pw_img_url(raw_rel: str) -> str:
    s = str(raw_rel or "").strip()
    if not s:
        return ""
    full = s if (s.startswith("http://") or s.startswith("https://")) else "https://pwimg.0vo.pro/" + s.lstrip("/")
    return f"/api/prompt-library/posewear/image?url={url_quote(full, safe='')}"


def _clean_pw_prompt(en_text: str, line_en: str = "") -> str:
    s = str(en_text or "").strip()
    s = re.sub(r"\b(?:a\s+|the\s+)?(?:neutral\s+|white\s+|wooden\s+|blank\s+)?mannequin(?:'s)?\b", "", s, flags=re.I)
    s = re.sub(r"\bthe\s+sphere\b", "", s, flags=re.I)
    s = re.sub(r"\bas\s+a\s+character\s+reference[^.,;]*[.,;]?", "", s, flags=re.I)
    s = re.sub(r"\bkeep(?:ing)?\s+facial\s+features[^.,;]*[.,;]?", "", s, flags=re.I)
    s = re.sub(r"\s{2,}", " ", s)
    s = re.sub(r"\s*,\s*,+", ", ", s)
    s = s.strip(" ,;.")
    if line_en:
        le = str(line_en).strip()
        if le and le.lower() in {"full body, solo", "upper body, solo", "full body, solo, sexy"}:
            first = le.split(",")[0].strip()
            if first.lower() not in s.lower():
                s = f"{first}, {s}" if s else le
    return s


def _get_popular_characters() -> list[dict[str, Any]]:
    global _CHAR_POOL_CACHE
    if _CHAR_POOL_CACHE is not None:
        return _CHAR_POOL_CACHE
    out: list[dict[str, Any]] = []
    skip_words = (
        "(cosplay)",
        "costume)",
        "trainer_(",
        "producer_(",
        "sensei_(",
        "doctor_(",
        "commander_(",
        "admiral_(",
        "manjuu_(",
        "protagonist",
        "master_(",
        "kanchou",
        "rover_(",
    )
    if DANBOORU_CSV_PATH.is_file():
        with DANBOORU_CSV_PATH.open("r", encoding="utf-8", errors="ignore") as f:
            for row in csv.reader(f):
                if len(row) < 5 or row[1] != "4":
                    continue
                try:
                    cnt = int(row[2])
                except ValueError:
                    continue
                if cnt < 500:
                    continue
                raw_tag = row[0].strip()
                tl = raw_tag.lower()
                if any(w in tl for w in skip_words):
                    continue
                zh = row[4].strip()
                clean_en = raw_tag.replace("_", " ")
                display_zh = zh if re.search(r"[\u4e00-\u9fff]", zh) else clean_en
                out.append({
                    "id": f"char:{raw_tag}",
                    "raw": raw_tag,
                    "en": clean_en,
                    "zh": display_zh,
                    "count": cnt,
                })
    _CHAR_POOL_CACHE = out
    return out


def _load_pw_danbooru_dict_catalog() -> list[dict[str, Any]]:
    if not DANBOORU_CSV_PATH.is_file():
        return []
    rows: list[tuple[int, str, str, str, str]] = []
    with DANBOORU_CSV_PATH.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if len(row) < 5 or row[1] not in {"0", "3", "5"}:
                continue
            try:
                cnt = int(row[2])
            except ValueError:
                continue
            if cnt < 500:
                continue
            raw_tag = row[0].strip()
            if not raw_tag:
                continue
            zh = row[4].strip()
            clean_en = raw_tag.replace("_", " ")
            display_zh = zh if re.search(r"[\u4e00-\u9fff]", zh) else clean_en
            if row[1] == "3":
                subcat = "作品 / 版权"
            elif row[1] == "5":
                subcat = "画质 / 元信息"
            elif cnt >= 50000:
                subcat = "超热门通用 (≥5万)"
            elif cnt >= 10000:
                subcat = "高频通用 (1万-5万)"
            elif cnt >= 2000:
                subcat = "常用通用 (2千-1万)"
            else:
                subcat = "细分通用 (500-2千)"
            rows.append((cnt, raw_tag, clean_en, display_zh, subcat))
    rows.sort(key=lambda x: -x[0])
    parsed: list[dict[str, Any]] = []
    for cnt, raw_tag, clean_en, display_zh, subcat in rows:
        cnt_k = f"{cnt / 1000:.1f}k 图" if cnt >= 1000 else f"{cnt} 图"
        parsed.append({
            "id": f"db:{raw_tag}",
            "catalog": "danbooru_dict",
            "title_zh": display_zh[:48] + ("…" if len(display_zh) > 48 else ""),
            "desc_zh": clean_en,
            "cat": subcat,
            "line": f"🔥 {cnt_k}",
            "adult": False,
            "prompt": clean_en,
            "thumb_url": "",
            "full_url": "",
            "angles": [],
            "_blob": f"{display_zh} {clean_en} {raw_tag} {subcat}".lower(),
        })
    return parsed


def _load_pw_characters_catalog() -> list[dict[str, Any]]:
    ordered = sorted(_get_popular_characters(), key=lambda x: -int(x.get("count") or 0))
    parsed: list[dict[str, Any]] = []
    for c in ordered:
        raw_l = c["raw"].lower()
        series_cat = "其他热门"
        for label, needle in _CHAR_SERIES_RULES:
            if needle in raw_l:
                series_cat = label
                break
        cnt = int(c.get("count") or 0)
        cnt_k = f"{cnt / 1000:.1f}k 图" if cnt >= 1000 else f"{cnt} 图"
        parsed.append({
            "id": c["id"],
            "catalog": "characters",
            "title_zh": c["zh"][:48] + ("…" if len(c["zh"]) > 48 else ""),
            "desc_zh": c["en"],
            "cat": series_cat,
            "line": f"🔥 {cnt_k}",
            "adult": False,
            "prompt": c["en"],
            "thumb_url": "",
            "full_url": "",
            "angles": [],
            "_blob": f"{c['zh']} {c['en']} {c['raw']} {series_cat}".lower(),
        })
    return parsed


def _load_pw_text_rows(
    catalog_key: str,
    prefix: str,
    rows: list[tuple[str, str, str, str]],
    *,
    adult: bool = False,
) -> list[dict[str, Any]]:
    return [
        {
            "id": f"{prefix}:{k}",
            "catalog": catalog_key,
            "title_zh": zh,
            "desc_zh": en,
            "cat": cat,
            "line": "18+" if adult else cat,
            "adult": adult,
            "prompt": en,
            "thumb_url": "",
            "full_url": "",
            "angles": [],
            "_blob": f"{k} {zh} {en} {cat}".lower(),
        }
        for k, zh, en, cat in rows
    ]


def load_posewear_catalog(key: str) -> list[dict[str, Any]]:
    with _POSEWEAR_LOCK:
        if key in _POSEWEAR_CACHE:
            return _POSEWEAR_CACHE[key]
        if key == "characters":
            parsed = _load_pw_characters_catalog()
        elif key == "danbooru_dict":
            parsed = _load_pw_danbooru_dict_catalog()
        elif key == "adult_props":
            parsed = _load_pw_text_rows("adult_props", "ap", _ADULT_PROPS, adult=True)
        elif key == "body_parts":
            parsed = _load_pw_text_rows("body_parts", "bp", _BODY_PARTS)
        elif key in _EXTRA_TEXT_CATALOGS:
            prefix, rows = _EXTRA_TEXT_CATALOGS[key]
            parsed = _load_pw_text_rows(key, prefix, rows)
        else:
            fp = POSEWEAR_DIR / f"{key}.json"
            if not fp.is_file():
                parsed = []
            else:
                raw = json.loads(fp.read_text(encoding="utf-8"))
                rows_list = raw.get("items") if isinstance(raw, dict) else raw
                parsed = []
                for it in rows_list or []:
                    if not isinstance(it, dict):
                        continue
                    item_id = str(it.get("id") or "")
                    title_zh = str(it.get("ti") or it.get("zh") or item_id).strip()
                    desc_zh = str(it.get("zh") or "").strip()
                    cat = str(it.get("cat") or it.get("sec") or "").strip()
                    line = str(it.get("line") or "").strip()
                    is_adult = bool(it.get("a")) or ("性感" in line) or ("sexy" in str(it.get("lineEn") or "").lower())
                    prompt = _clean_pw_prompt(it.get("en") or it.get("kw") or "", it.get("lineEn") or "")
                    angles_out: list[dict[str, Any]] = []
                    raw_angles = it.get("angles")
                    if isinstance(raw_angles, list):
                        for a in raw_angles:
                            if not isinstance(a, dict):
                                continue
                            at = _pw_img_url(a.get("t") or a.get("o") or "")
                            af = _pw_img_url(a.get("o") or a.get("t") or "")
                            angles_out.append({
                                "zh": str(a.get("zh") or "").strip(),
                                "en": _clean_pw_prompt(a.get("en") or ""),
                                "thumb_url": at,
                                "full_url": af or at,
                            })
                    thumb = _pw_img_url(it.get("t") or it.get("o") or "")
                    full = _pw_img_url(it.get("o") or it.get("t") or "")
                    if not thumb and angles_out:
                        thumb = angles_out[0]["thumb_url"]
                        full = angles_out[0]["full_url"]
                    blob = " ".join([
                        item_id,
                        title_zh,
                        desc_zh,
                        cat,
                        line,
                        str(it.get("catEn") or ""),
                        str(it.get("lineEn") or ""),
                        str(it.get("en") or ""),
                        str(it.get("kw") or ""),
                        str(it.get("ja") or ""),
                    ]).lower()
                    parsed.append({
                        "id": item_id,
                        "catalog": key,
                        "title_zh": title_zh[:48] + ("…" if len(title_zh) > 48 else ""),
                        "desc_zh": desc_zh,
                        "cat": cat,
                        "line": line,
                        "adult": is_adult,
                        "prompt": prompt,
                        "thumb_url": thumb,
                        "full_url": full or thumb,
                        "angles": angles_out,
                        "_blob": blob,
                    })
        _POSEWEAR_CACHE[key] = parsed
        return parsed


def _filter_pw_items(
    rows: list[dict[str, Any]], *, cat: str = "", q: str = "", adult: str = "all"
) -> list[dict[str, Any]]:
    out = rows
    if adult == "safe":
        out = [r for r in out if not r["adult"]]
    elif adult == "adult_only":
        out = [r for r in out if r["adult"]]
    if cat:
        out = [r for r in out if r["cat"] == cat]
    if q and q.strip():
        qs = q.strip()
        toks = [t.strip().lower() for t in re.split(r"[\s,|/]+", qs) if t.strip()]
        if toks:
            if "|" in qs:
                out = [r for r in out if any(t in r["_blob"] for t in toks)]
            else:
                out = [r for r in out if all(t in r["_blob"] for t in toks)]
    return out


def _strip_pw_internal(it: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in it.items() if not k.startswith("_")}


def posewear_meta_payload() -> dict[str, Any]:
    catalogs = []
    for key, label, icon, booru_specific in POSEWEAR_CATALOG_META:
        rows = load_posewear_catalog(key)
        cats: list[str] = []
        seen: set[str] = set()
        for r in rows:
            c = r["cat"]
            if c and c not in seen:
                seen.add(c)
                cats.append(c)
        if key == "danbooru_dict":
            present = set(cats)
            cats = [lbl for lbl in _DICT_SUBCAT_ORDER if lbl in present]
        catalogs.append({
            "key": key,
            "label": label,
            "icon": icon,
            "booru_specific": booru_specific,
            "total": len(rows),
            "adult_count": sum(1 for r in rows if r["adult"]),
            "cats": cats,
        })
    return {"catalogs": catalogs}


def posewear_list_payload(
    *,
    catalog: str = "poses",
    cat: str = "",
    q: str = "",
    adult: str = "all",
    page: int = 1,
    limit: int = 20,
) -> dict[str, Any]:
    valid = {k for k, _, _, _ in POSEWEAR_CATALOG_META}
    key = catalog if catalog in valid else "poses"
    page = max(1, int(page or 1))
    limit = max(1, min(40, int(limit or 20)))
    filtered = _filter_pw_items(load_posewear_catalog(key), cat=cat.strip(), q=q, adult=(adult or "all").lower())
    total = len(filtered)
    total_pages = max(1, (total + limit - 1) // limit)
    page = min(page, total_pages)
    start = (page - 1) * limit
    slice_items = [_strip_pw_internal(r) for r in filtered[start : start + limit]]
    return {
        "catalog": key,
        "total": total,
        "page": page,
        "total_pages": total_pages,
        "items": slice_items,
    }


def _draw_character_slot(
    char_mode: str, char_series: str, people: str, excl: set[str], rng: random.Random
) -> dict[str, Any]:
    is_couple = people == "couple"
    prefix = "2girls" if is_couple else "1girl, solo"
    if char_mode == "oc":
        sp_zh, sp_en, sp_tag = rng.choice(_OC_SPECIES)
        hc_zh, hc_en = rng.choice(_OC_HAIR_COLORS)
        ec_zh, ec_en = rng.choice(_OC_EYE_COLORS)
        vb_zh, vb_en = rng.choice(_OC_VIBES)
        title = f"{hc_zh}{ec_zh} · {sp_zh}" + ("（双人）" if is_couple else "")
        return {
            "id": f"oc:{sp_tag}:{hc_zh}:{ec_zh}:{vb_zh}",
            "catalog": "character",
            "mode": "oc",
            "title_zh": title,
            "sub_zh": f"原创人设 · {vb_zh}",
            "badges": [sp_tag, hc_zh, ec_zh, vb_zh],
            "adult": False,
            "prompt": f"{prefix}, {sp_en}, {hc_en}, {ec_en}, {vb_en}",
            "thumb_url": "",
            "full_url": "",
        }
    pool = _get_popular_characters()
    series_key = (char_series or "all").strip().lower()
    if series_key and series_key != "all":
        filtered = [c for c in pool if series_key in c["raw"].lower()]
        if filtered:
            pool = filtered
    if not pool:
        return _draw_character_slot("oc", "all", people, excl, rng)
    cand = [c for c in pool if c["id"] not in excl] or pool
    if is_couple and len(cand) >= 2:
        c1, c2 = rng.sample(cand, 2)
        return {
            "id": f"{c1['id']}+{c2['id']}",
            "catalog": "character",
            "mode": "anime_char",
            "title_zh": f"{c1['zh']} & {c2['zh']}",
            "sub_zh": "双人同框 · Danbooru 热门角色",
            "badges": [c1["zh"].split("(")[0].strip(), c2["zh"].split("(")[0].strip()],
            "adult": False,
            "prompt": f"2girls, {c1['en']}, {c2['en']}",
            "thumb_url": "",
            "full_url": "",
        }
    picked = rng.choice(cand)
    cnt_k = f"{picked['count'] / 1000:.1f}k 图" if picked["count"] >= 1000 else f"{picked['count']} 图"
    return {
        "id": picked["id"],
        "catalog": "character",
        "mode": "anime_char",
        "title_zh": picked["zh"],
        "sub_zh": picked["en"],
        "badges": [f"🔥 {cnt_k}", "双人" if is_couple else "单人"],
        "adult": False,
        "prompt": f"{prefix}, {picked['en']}",
        "thumb_url": "",
        "full_url": "",
    }


def _is_couple_pose(row: dict[str, Any]) -> bool:
    blob = (row.get("line", "") + " " + row.get("title_zh", "") + " " + row.get("prompt", "")).lower()
    return any(
        k in blob for k in ("双人", "情侣", "2人", "couple", "partner", "2girls", "2boys", "1boy, 1girl", "two people")
    )


def posewear_draw_payload(
    *,
    slots: str = "character,poses,outfit,expressions",
    char_mode: str = "anime_char",
    char_series: str = "all",
    pose_lib: str = "poses",
    people: str = "solo",
    outfit: str = "anime",
    adult: str = "all",
    exclude: str = "",
) -> dict[str, Any]:
    rng = random.Random()
    req_slots = [s.strip() for s in (slots or "").split(",") if s.strip()]
    excl = {x.strip() for x in (exclude or "").split(",") if x.strip()}
    outfit_cat = outfit if outfit in {"anime", "costumes", "dynasties"} else "anime"
    pose_cat = pose_lib if pose_lib in {"poses", "depths"} else "poses"
    people_mode = (people or "solo").lower()
    valid = {k for k, _, _, _ in POSEWEAR_CATALOG_META}
    adult_mode = (adult or "all").lower()

    result: dict[str, Any] = {}
    for slot in req_slots:
        if slot == "character":
            result["character"] = _draw_character_slot(char_mode, char_series, people_mode, excl, rng)
            continue
        if slot == "adult_props":
            if adult_mode != "safe":
                cand = [x for x in _ADULT_PROPS if f"ap:{x[0]}" not in excl] or _ADULT_PROPS
                k, zh, en, cat = rng.choice(cand)
                result["adult_props"] = {
                    "id": f"ap:{k}",
                    "catalog": "adult_props",
                    "title_zh": zh,
                    "sub_zh": cat,
                    "badges": ["18+", cat],
                    "adult": True,
                    "prompt": en,
                    "thumb_url": "",
                    "full_url": "",
                }
            continue
        if slot == "body_parts":
            cand = [x for x in _BODY_PARTS if f"bp:{x[0]}" not in excl] or _BODY_PARTS
            k, zh, en, cat = rng.choice(cand)
            result["body_parts"] = {
                "id": f"bp:{k}",
                "catalog": "body_parts",
                "title_zh": zh,
                "sub_zh": cat,
                "badges": [cat],
                "adult": False,
                "prompt": en,
                "thumb_url": "",
                "full_url": "",
            }
            continue
        if slot in _EXTRA_TEXT_CATALOGS:
            prefix, rows = _EXTRA_TEXT_CATALOGS[slot]
            cand = [x for x in rows if f"{prefix}:{x[0]}" not in excl] or rows
            k, zh, en, cat = rng.choice(cand)
            result[slot] = {
                "id": f"{prefix}:{k}",
                "catalog": slot,
                "title_zh": zh,
                "sub_zh": cat,
                "badges": [cat],
                "adult": False,
                "prompt": en,
                "thumb_url": "",
                "full_url": "",
            }
            continue
        if slot == "outfit":
            cat_key = outfit_cat
        elif slot == "poses":
            cat_key = pose_cat
        elif slot in valid:
            cat_key = slot
        else:
            continue

        rows = load_posewear_catalog(cat_key)
        pool = _filter_pw_items(rows, adult=adult_mode)
        if not pool and adult_mode == "adult_only":
            pool = rows
        if slot == "poses" and people_mode in {"solo", "couple"}:
            p_filtered = [
                r for r in pool if (_is_couple_pose(r) if people_mode == "couple" else not _is_couple_pose(r))
            ]
            if p_filtered:
                pool = p_filtered
        if not pool:
            continue
        cand = [r for r in pool if r["id"] not in excl] or pool
        picked = rng.choice(cand)
        item = _strip_pw_internal(picked)
        angles = item.get("angles") or []
        if angles:
            ang = rng.choice(angles)
            item["angle_zh"] = ang.get("zh") or ""
            item["thumb_url"] = ang.get("thumb_url") or item["thumb_url"]
            item["full_url"] = ang.get("full_url") or item["full_url"]
            ang_en = ang.get("en") or ""
            if ang_en and ang_en.lower() not in item["prompt"].lower():
                item["prompt"] = f"{item['prompt']}, {ang_en}" if item["prompt"] else ang_en
        result[slot] = item
    return {"slots": result}


def validate_proxy_image_url(url: str, allowed_hosts: set[str]) -> str:
    u = (url or "").strip()
    parts = urlsplit(u)
    if parts.scheme != "https" or (parts.hostname or "").lower() not in allowed_hosts:
        raise ValueError("不允许的图片来源地址")
    return u
