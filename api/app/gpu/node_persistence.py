"""Native nodes: local execution, immutable Drive objects, restart-verified manifests.

Only stdlib: shipped to Colab alongside native_runtime, never imports the VPS app.
Third-party code runs with the runtime's privileges, not in a security sandbox.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

NATIVE_FLAG_NAMES = (
    'NATIVE_FAST_SCAN',
    'NATIVE_PARALLEL_RESTORE',
    'NATIVE_USE_UV',
    'NATIVE_FAST_CONTROL_PLANE',
    'NATIVE_ENV_CACHE',
    'NATIVE_BATCH_PLUGIN_PIP',
    'NATIVE_PARALLEL_BOOTSTRAP',
    'GPU_IN_VM_SELF_HEAL',
    'NATIVE_DISABLE_RCLONE_MOUNT',
)


def env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {'0', 'false', 'off', 'no'}


DEPENDENCY_LAUNCHER = '''import runpy, sys
namespace = runpy.run_path(sys.argv[1], run_name='studio_manager_cli')
manager = namespace['unified_manager']
original = manager.execute_install_script
failed = []
def checked(*args, **kwargs):
    result = original(*args, **kwargs)
    if result is False:
        failed.append(str(args[1] if len(args) > 1 else args))
    return result
manager.execute_install_script = checked
sys.argv = sys.argv[1:]
try:
    namespace['app']()
finally:
    if failed:
        print('ERROR: Manager dependency installation failed: ' + ', '.join(failed))
        raise SystemExit(1)
'''

EXCLUDE = {'.git', '__pycache__', '.venv', 'venv', 'node_modules', '.env', 'tokens', 'credentials',
           '.cache', '.pytest_cache', 'models', 'checkpoints', 'output', 'input'}
SECRET = re.compile(rb'(?i:(?:access_token|refresh_token|client_secret|api_key|password)["\s]*[:=]["\s]*(?P<assignment_value>[A-Za-z0-9_./+\-]{8,}))|(?:gh[pousr]_|hf_)[A-Za-z0-9]{16,}|-----BEGIN .*PRIVATE KEY-----')
_DEFAULT_SECRET = SECRET
_SECRET_TOKEN_PREFIXES = (b'ghp_', b'gho_', b'ghu_', b'ghs_', b'ghr_', b'hf_')
_SECRET_LOWER_HINTS = (b'access_token', b'refresh_token', b'client_secret', b'api_key', b'password')
_SECRET_ASSIGN_SKIP = frozenset(b' \t\r\n\f\v"')
_SECRET_ASSIGN_DELIM = frozenset(b':=')
_SCAN_CACHE_LOCK = threading.Lock()
_MEM_SCAN_CACHE: dict[str, str] = {}
_LOADED_SCAN_CACHE_PATH: Path | None = None


_SECRET_HINT_RE = re.compile(rb'(?i:(?:access_token|refresh_token|client_secret|api_key|password)[ \t\r\n\f\v"]*[:=])')


def _may_contain_secret(chunk: bytes) -> bool:
    """Exact pre-filter using C memmem / compiled regex before full credential AST scan."""
    if SECRET is not _DEFAULT_SECRET or not env_flag('NATIVE_FAST_SCAN', True):
        return True
    if b'-----BEGIN ' in chunk:
        return True
    chunk_len = len(chunk)
    for prefix in _SECRET_TOKEN_PREFIXES:
        pos = chunk.find(prefix)
        plen = len(prefix)
        while pos != -1:
            end = pos + plen + 16
            if end <= chunk_len:
                tail = chunk[pos + plen:end]
                if tail.isascii() and tail.isalnum():
                    return True
            pos = chunk.find(prefix, pos + 1)
    if b':' not in chunk and b'=' not in chunk:
        return False
    return _SECRET_HINT_RE.search(chunk) is not None


def is_verified_binary(path: Path, header: bytes) -> bool:
    """Skip regex credential scans only when both extension and magic bytes match."""
    if SECRET is not _DEFAULT_SECRET or not env_flag('NATIVE_FAST_SCAN', True):
        return False
    if _may_contain_secret(header):
        return False
    ext = path.suffix.lower()
    if ext == '.png':
        return header.startswith(b'\x89PNG\r\n\x1a\n')
    if ext == '.gif':
        return header.startswith((b'GIF87a', b'GIF89a'))
    if ext in {'.jpg', '.jpeg'}:
        return header.startswith(b'\xff\xd8\xff')
    if ext == '.webp':
        return len(header) >= 12 and header[:4] == b'RIFF' and header[8:12] == b'WEBP'
    if ext == '.bmp':
        return len(header) >= 14 and header.startswith(b'BM')
    if ext == '.ico':
        return header.startswith((b'\x00\x00\x01\x00', b'\x00\x00\x02\x00'))
    if ext in {'.mp4', '.mov', '.m4v'}:
        return len(header) >= 12 and header[4:8] in {b'ftyp', b'moov', b'mdat', b'wide', b'free'}
    if ext in {'.webm', '.mkv'}:
        return header.startswith(b'\x1a\x45\xdf\xa3')
    if ext == '.wav':
        return len(header) >= 12 and header[:4] == b'RIFF' and header[8:12] == b'WAVE'
    if ext == '.ogg':
        return header.startswith(b'OggS')
    if ext == '.mp3':
        return header.startswith((b'ID3', b'\xff\xfb', b'\xff\xf3', b'\xff\xf2', b'\xff\xe3'))
    if ext == '.ttf':
        return header.startswith((b'\x00\x01\x00\x00', b'true'))
    if ext == '.otf':
        return header.startswith(b'OTTO')
    if ext == '.ttc':
        return header.startswith(b'ttcf')
    if ext == '.woff':
        return header.startswith(b'wOFF')
    if ext == '.woff2':
        return header.startswith(b'wOF2')
    if ext == '.eot':
        return len(header) >= 36 and header[34:36] == b'LP'
    if ext == '.so':
        return header.startswith(b'\x7fELF')
    return False


def check_credentials(data, path):
    """Ignore proven Python dynamic values; keep literals and parse failures blocked."""
    dynamic_starts = None
    for match in SECRET.finditer(data):
        if match.group('assignment_value') is not None and path.suffix == '.py':
            if dynamic_starts is None:
                dynamic_starts = set()
                try:
                    tree = ast.parse(data)
                    offsets = [0]
                    for line in data.splitlines(keepends=True):
                        offsets.append(offsets[-1] + len(line))
                    for node in ast.walk(tree):
                        if isinstance(node, (ast.Name, ast.Attribute, ast.Call, ast.Subscript)):
                            dynamic_starts.add(offsets[node.lineno - 1] + node.col_offset)
                except (SyntaxError, ValueError, UnicodeError):
                    pass
            if match.start('assignment_value') in dynamic_starts:
                continue
        raise RuntimeError(f'Possible credential in plugin backup: {path}; remove it before syncing')


def file_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True))
    temp.replace(path)


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def safe_url(value):
    p = urlsplit(value)
    if p.scheme == 'https' and p.hostname and not p.username and not p.password and not p.query and not p.fragment:
        return value
    return None


def source_stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _load_disk_scan_cache(cache_path: Path | None) -> None:
    global _LOADED_SCAN_CACHE_PATH
    if cache_path is None or not env_flag('NATIVE_FAST_SCAN', True) or SECRET is not _DEFAULT_SECRET:
        return
    with _SCAN_CACHE_LOCK:
        if _LOADED_SCAN_CACHE_PATH == cache_path and _MEM_SCAN_CACHE:
            return
        try:
            if cache_path.is_file():
                raw = json.loads(cache_path.read_text())
                if isinstance(raw, dict):
                    _MEM_SCAN_CACHE.update({str(k): str(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)})
            _LOADED_SCAN_CACHE_PATH = cache_path
        except (OSError, ValueError, TypeError):
            pass


def _save_disk_scan_cache(cache_path: Path | None) -> None:
    if cache_path is None or not env_flag('NATIVE_FAST_SCAN', True) or SECRET is not _DEFAULT_SECRET:
        return
    with _SCAN_CACHE_LOCK:
        if len(_MEM_SCAN_CACHE) > 16384:
            keys = list(_MEM_SCAN_CACHE.keys())[-12000:]
            snapshot = {k: _MEM_SCAN_CACHE[k] for k in keys}
            _MEM_SCAN_CACHE.clear()
            _MEM_SCAN_CACHE.update(snapshot)
        else:
            snapshot = dict(_MEM_SCAN_CACHE)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp = cache_path.with_name(f'.scan-cache.{os.getpid()}.{threading.get_ident()}.tmp')
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as handle:
            json.dump(snapshot, handle, separators=(',', ':'))
        temp.replace(cache_path)
    except OSError:
        pass


@lru_cache(maxsize=8192)
def _cached_checked_source(path, stamp, expected_checksum=None):
    """Reuse scans only while content metadata (including ctime) is unchanged."""
    with path.open('rb') as source:
        header = source.read(64)
        source.seek(0)
        if is_verified_binary(path, header):
            result = expected_checksum if expected_checksum is not None else hashlib.file_digest(source, 'sha256').hexdigest()
        else:
            checksum = hashlib.sha256()
            previous = b''
            while block := source.read(1024**2):
                window = previous + block
                if _may_contain_secret(window) and SECRET.search(window):
                    check_credentials(path.read_bytes(), path)
                checksum.update(block)
                previous = block[-512:]
            result = checksum.hexdigest()
    if source_stamp(path) != stamp:
        raise RuntimeError(f'Plugin file changed during scan: {path}; retrying after settling')
    if expected_checksum is not None and result != expected_checksum:
        raise RuntimeError(f'Plugin file changed during scan: {path}; retrying after settling')
    return result


def checked_source(path, stamp, *, check_secrets=True, use_disk_cache=False):
    if not check_secrets:
        result = file_hash(path)
        if source_stamp(path) != stamp:
            raise RuntimeError(f'Plugin file changed during scan: {path}; retrying after settling')
        return result
    use_cache = use_disk_cache and env_flag('NATIVE_FAST_SCAN', True) and SECRET is _DEFAULT_SECRET
    # Small writes may share coarse timestamps. Hash their content on every read,
    # then reuse credential validation only for the exact same content/metadata.
    checksum = file_hash(path) if stamp[2] < 1024**2 else None
    cache_key = None
    if use_cache:
        if checksum is not None:
            cache_key = f's:{stamp[0]}:{stamp[1]}:{stamp[2]}:{stamp[3]}:{stamp[4]}:{checksum}'
        else:
            cache_key = f'l:{stamp[0]}:{stamp[1]}:{stamp[2]}:{stamp[3]}:{stamp[4]}'
        with _SCAN_CACHE_LOCK:
            cached = _MEM_SCAN_CACHE.get(cache_key)
        if cached:
            if source_stamp(path) != stamp:
                raise RuntimeError(f'Plugin file changed during scan: {path}; retrying after settling')
            return cached
    result = _cached_checked_source(path, stamp, checksum)
    if source_stamp(path) != stamp:
        raise RuntimeError(f'Plugin file changed during scan: {path}; retrying after settling')
    if use_cache and cache_key:
        with _SCAN_CACHE_LOCK:
            _MEM_SCAN_CACHE[cache_key] = result
    return result


@contextmanager
def sqlite_snapshot(path, limit):
    deadline = time.monotonic() + 5

    def check_progress(_status, _remaining, _total):
        if time.monotonic() >= deadline:
            raise RuntimeError(f'SQLite snapshot timed out: {path}; retrying after settling')

    with tempfile.TemporaryDirectory(prefix='studio-plugin-db-') as temp:
        snapshot = Path(temp) / path.name
        try:
            with closing(sqlite3.connect(path.absolute().as_uri() + '?mode=ro', uri=True, timeout=1)) as source:
                source.execute('BEGIN')
                page_size = source.execute('PRAGMA page_size').fetchone()[0]
                page_count = source.execute('PRAGMA page_count').fetchone()[0]
                if page_count * page_size > limit * 1024**2:
                    raise RuntimeError(f'Plugin SQLite snapshot exceeds {limit} MiB: {path}')
                with closing(sqlite3.connect(snapshot)) as target:
                    source.backup(target, pages=256, progress=check_progress)
        except sqlite3.Error as exc:
            raise RuntimeError(f'Cannot snapshot plugin SQLite database: {path}; retrying after settling') from exc
        snapshot.chmod(path.stat().st_mode & 0o777)
        yield snapshot


_MODEL_WEIGHT_SUFFIXES = ('.safetensors', '.sft', '.ckpt', '.pt', '.pth', '.bin', '.gguf', '.onnx')


def _include_plugin_directory(path: Path) -> bool:
    # SeedVR2 uses a namespace package under src/models with no __init__.py.
    if path.name == 'models' and not path.is_symlink():
        return path.parent.name == 'src' or (path / '__init__.py').is_file()
    return path.name not in EXCLUDE


def _is_excluded_model_weight(rel_parts: tuple[str, ...], name: str) -> bool:
    return 'models' in rel_parts and name.lower().endswith(_MODEL_WEIGHT_SUFFIXES)


def files(folder, *, archive=None, snapshot_databases=True, check_secrets=True, use_disk_cache=False):
    """Never follow links or archive credentials, environments, or Git auth config."""
    folder = Path(folder)
    for base, dirs, names in os.walk(folder, followlinks=False):
        base_path = Path(base)
        rel_parts = base_path.relative_to(folder).parts
        dirs[:] = sorted(d for d in dirs if _include_plugin_directory(base_path / d))
        if any((base_path / d).is_symlink() for d in dirs):
            raise RuntimeError(f'Plugin directory symlink is not supported: {base}')
        for name in sorted(names):
            path = base_path / name
            if (
                name in EXCLUDE
                or name.startswith('.env')
                or name.endswith(('.pem', '.key', '.pyc', '-wal', '-shm', '-journal'))
                or _is_excluded_model_weight(rel_parts, name)
            ):
                continue
            if path.is_symlink() or not path.is_file():
                raise RuntimeError(f'Unsupported plugin file: {path}')
            limit = 128 if path.suffix.lower() == '.csv' else 64
            if path.stat().st_size > limit * 1024**2:
                raise RuntimeError(f'Plugin source file exceeds {limit} MiB: {path}; store weights under Drive models')
            with path.open('rb') as source:
                is_database = snapshot_databases and source.read(16) == b'SQLite format 3\x00'
            if is_database:
                with sqlite_snapshot(path, limit) as snapshot:
                    checksum = checked_source(snapshot, source_stamp(snapshot), check_secrets=check_secrets)
                    if archive is not None:
                        archive.add(snapshot, arcname=str(path.relative_to(folder)), recursive=False)
            else:
                checksum = checked_source(
                    path, source_stamp(path), check_secrets=check_secrets, use_disk_cache=use_disk_cache,
                )
                if archive is not None:
                    archive.add(path, arcname=str(path.relative_to(folder)), recursive=False)
            yield path, checksum


def _scan_cache_path_for_nodes(nodes: Path) -> Path | None:
    for candidate_root in (nodes.parent.parent, nodes.parent):
        if (candidate_root / 'plugin-cache').is_dir() or (candidate_root / 'plugins-config.json').is_file():
            return candidate_root / 'scan-cache.json'
    return None


def _scan_single_plugin(nodes: Path, node: Path, enabled: bool, *, snapshot_databases: bool, check_secrets: bool, use_disk_cache: bool) -> dict | None:
    if node.is_symlink():
        raise RuntimeError(f'Plugin symlink is not supported: {node}')
    if node.is_file() and not node.name.endswith(('.py', '.py.disabled')):
        return None
    entries = (
        list(files(node, snapshot_databases=snapshot_databases, check_secrets=check_secrets, use_disk_cache=use_disk_cache))
        if node.is_dir()
        else [(node, file_hash(node))]
    )
    if node.is_file() and check_secrets:
        check_credentials(node.read_bytes(), node)
    checks = [(str(path.relative_to(node)) if node.is_dir() else node.name, h) for path, h in entries]
    item = {'path': str(node.relative_to(nodes)), 'checksum': digest(checks),
            'enabled': enabled, 'repo': None, 'commit': None, 'version': None}
    if (node / '.git').exists():
        def git(*args):
            return subprocess.check_output(['git', '-C', str(node), *args], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        try:
            item['commit'] = git('rev-parse', 'HEAD')
        except subprocess.CalledProcessError:
            item['commit'] = None
        try:
            item['repo'] = safe_url(git('config', '--get', 'remote.origin.url'))
        except subprocess.CalledProcessError:
            pass
        if any((node / '.git' / lock).exists() for lock in ('index.lock', 'HEAD.lock', 'shallow.lock')):
            raise RuntimeError(f'Git operation still in progress: {node.name}')
    project = node / 'pyproject.toml'
    if project.is_file() and not project.is_symlink():
        try:
            parsed = tomllib.loads(project.read_text(encoding='utf-8'))
            proj = parsed.get('project') if isinstance(parsed, dict) else None
            if isinstance(proj, dict) and isinstance(proj.get('version'), str):
                item['version'] = proj['version']
        except (OSError, UnicodeError, tomllib.TOMLDecodeError, AttributeError, ValueError):
            pass
    return item


def inventory(nodes, *, snapshot_databases=True, check_secrets=True):
    started = time.monotonic()
    nodes = Path(nodes)
    cache_path = _scan_cache_path_for_nodes(nodes) if check_secrets else None
    use_disk_cache = cache_path is not None
    if use_disk_cache:
        _load_disk_scan_cache(cache_path)
    before_cache_size = len(_MEM_SCAN_CACHE) if use_disk_cache else 0
    candidates = []
    for path in sorted(nodes.iterdir()):
        if path.name in {'studio_native_state.py', 'studio_native_guard', '__pycache__'}:
            continue
        if path.name in {'.disabled', 'disabled'} and path.is_dir():
            candidates.extend((node, False) for node in sorted(path.iterdir()))
        elif not path.name.startswith('.'):
            candidates.append((path, not path.name.endswith('.disabled')))

    timings: list[tuple[float, str]] = []

    def worker_fn(pair):
        t0 = time.monotonic()
        item = _scan_single_plugin(
            nodes, pair[0], pair[1],
            snapshot_databases=snapshot_databases,
            check_secrets=check_secrets,
            use_disk_cache=use_disk_cache,
        )
        if item is not None:
            timings.append((time.monotonic() - t0, item['path']))
        return item

    if env_flag('NATIVE_FAST_SCAN', True) and len(candidates) > 1:
        max_workers = min(8, len(candidates), os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            scanned = list(pool.map(worker_fn, candidates))
    else:
        scanned = [worker_fn(pair) for pair in candidates]

    if use_disk_cache and len(_MEM_SCAN_CACHE) != before_cache_size:
        _save_disk_scan_cache(cache_path)
    elapsed = time.monotonic() - started
    if elapsed >= 1.0 and timings:
        top = ', '.join(f'{name}={sec:.2f}s' for sec, name in sorted(timings, reverse=True)[:3])
        print(
            f'[studio-native] inventory(secrets={check_secrets}, db={snapshot_databases}) '
            f'{elapsed:.2f}s ({len(timings)} plugins; top: {top})',
            flush=True,
        )
    result = [item for item in scanned if item is not None]
    return sorted(result, key=lambda item: item['path'])


def _full_tree_stat_fingerprint(nodes: Path) -> str:
    """Directory metadata stamp, including SQLite sidecars that can affect snapshots."""
    nodes = Path(nodes)
    if not nodes.is_dir():
        return 'missing'
    entries: list[tuple] = []
    for base, dirs, names in os.walk(nodes, followlinks=False):
        base_path = Path(base)
        rel_base = '' if base_path == nodes else str(base_path.relative_to(nodes))
        if rel_base == '':
            dirs[:] = sorted(d for d in dirs if d not in {'studio_native_guard', '__pycache__'} and (d in {'.disabled', 'disabled'} or not d.startswith('.')))
        else:
            git_dir = base_path / '.git'
            if git_dir.is_dir():
                for git_file in ('HEAD', 'packed-refs', 'shallow'):
                    gp = git_dir / git_file
                    try:
                        gst = gp.lstat()
                        entries.append((f'{rel_base}/.git/{git_file}', gst.st_ino, gst.st_size, gst.st_mtime_ns, gst.st_ctime_ns))
                    except OSError:
                        pass
            dirs[:] = sorted(d for d in dirs if _include_plugin_directory(base_path / d))
        rel_parts = () if base_path == nodes else base_path.relative_to(nodes).parts
        plugin_rel_parts = rel_parts[2:] if rel_parts and rel_parts[0] in {'.disabled', 'disabled'} else rel_parts[1:]
        for name in sorted(names):
            if rel_base == '' and (name in {'studio_native_state.py', '__pycache__'} or name.startswith('.')):
                continue
            if (
                name in EXCLUDE
                or name.startswith('.env')
                or name.endswith(('.pem', '.key', '.pyc', '-shm'))
                or _is_excluded_model_weight(plugin_rel_parts, name)
            ):
                continue
            try:
                st = (base_path / name).lstat()
            except OSError:
                return f'err:{time.monotonic_ns()}'
            if name.endswith(('-wal', '-journal')):
                # Read-only sqlite_snapshot() connections on WAL-mode plugin DBs can create
                # a 0-byte -wal file or bump st_ctime_ns via fchmod/overlayfs metadata touches
                # without altering database content. Empty sidecars carry no frames, while real
                # WAL/journal writes update st_size and/or st_mtime_ns.
                if st.st_size == 0:
                    continue
                entries.append((f'{rel_base}/{name}', st.st_ino, st.st_size, st.st_mtime_ns))
                continue
            entries.append((f'{rel_base}/{name}', st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return digest(entries)


def fast_tree_fingerprint(nodes: Path) -> str:
    """Lightweight directory & dependency-file metadata stamp (<2ms) for prestartup guard."""
    nodes = Path(nodes)
    if not nodes.is_dir():
        return 'missing'
    entries = []
    candidates = []
    for path in sorted(nodes.iterdir()):
        if path.name in {'studio_native_state.py', 'studio_native_guard', '__pycache__'}:
            continue
        if path.name in {'.disabled', 'disabled'} and path.is_dir():
            candidates.extend((node, False) for node in sorted(path.iterdir()))
        elif not path.name.startswith('.'):
            candidates.append((path, not path.name.endswith('.disabled')))
    for node, enabled in candidates:
        st = node.lstat()
        dep_meta = {}
        if node.is_dir() and not node.is_symlink():
            for fname in ('requirements.txt', 'install.py', 'pyproject.toml', '__init__.py'):
                fp = node / fname
                if fp.exists():
                    fst = fp.lstat()
                    dep_meta[fname] = [fst.st_size, fst.st_mtime_ns, fst.st_ctime_ns]
            entries.append([str(node.relative_to(nodes)), enabled, st.st_ino, dep_meta])
        else:
            entries.append([str(node.relative_to(nodes)), enabled, st.st_ino, st.st_size, st.st_mtime_ns, dep_meta])
    return digest(entries)


def mark_prestartup_verified(root: Path, nodes: Path, dep_key: str, *, ttl: float = 180.0) -> None:
    if not env_flag('NATIVE_FAST_SCAN', True) or not dep_key:
        return
    atomic(Path(root) / 'prestartup-verified.json', {
        'dep_key': dep_key,
        'tree_fp': fast_tree_fingerprint(Path(nodes)),
        'expires_at': time.time() + ttl,
    })


def _load_drive_client_module():
    try:
        from . import native_drive_client as mod
        return mod
    except ImportError:
        try:
            import native_drive_client as mod
            return mod
        except ImportError:
            sibling = Path(__file__).with_name('native_drive_client.py')
            spec = importlib.util.spec_from_file_location('native_drive_client', sibling)
            if spec is None or spec.loader is None:
                raise ImportError(f'Unable to load native_drive_client from {sibling}') from None
            mod = importlib.util.module_from_spec(spec)
            sys.modules['native_drive_client'] = mod
            spec.loader.exec_module(mod)
            return mod


class Remote:
    """Direct Google Drive API v3 transfers for plugin objects, manifests, and env-cache."""

    def __init__(self, root, *, client=None):
        self.root = Path(root)
        self._client = client
        self._client_lock = threading.Lock()

    def _auth_path(self) -> Path:
        return self.root / 'drive-auth.json'

    def _get_client(self):
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is None:
                mod = _load_drive_client_module()
                self._client = mod.NativeDriveClient.from_auth_file(self._auth_path())
            return self._client

    def available(self) -> bool:
        if self._client is not None:
            return True
        try:
            mod = _load_drive_client_module()
            return bool(mod.NativeDriveClient.is_auth_file_valid(self._auth_path()))
        except Exception:
            return False

    def get(self, key, target):
        mod = _load_drive_client_module()
        relpath = 'plugins/' + str(key).lstrip('/')
        try:
            client = self._get_client()
            res = client.download_relpath(relpath, Path(target), verify_md5=True)
            return res is not None
        except mod.DriveNotFoundError:
            return False
        except mod.DriveClientError as exc:
            raise RuntimeError(f'Drive download failed ({key}): {exc}') from None

    def get_objects(self, names: list[str], target_dir: Path) -> None:
        if not names:
            return
        mod = _load_drive_client_module()
        target_dir = Path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        wanted = sorted(set(names))
        try:
            client = self._get_client()
            listed = client.list_folder('plugins/objects', recursive=False)
        except mod.DriveClientError as exc:
            raise RuntimeError(f'Drive download failed (plugins/objects): {exc}') from None

        by_name: dict[str, dict] = {}
        wanted_set = set(wanted)
        for item in listed:
            name = str(item.get('name') or '')
            if name not in wanted_set or not item.get('id'):
                continue
            prev = by_name.get(name)
            if prev is None or (str(item.get('modifiedTime') or ''), str(item.get('id') or '')) > (
                str(prev.get('modifiedTime') or ''),
                str(prev.get('id') or ''),
            ):
                by_name[name] = item

        to_download = [name for name in wanted if name in by_name]
        if not to_download:
            return

        def _fetch(name: str) -> None:
            meta = by_name[name]
            expected_md5 = str(meta.get('md5Checksum') or '').lower() or None
            expected_size = int(meta['size']) if meta.get('size') is not None else None
            client.download_file(
                str(meta['id']),
                target_dir / name,
                expected_md5=expected_md5,
                expected_size=expected_size,
            )

        try:
            with ThreadPoolExecutor(max_workers=min(8, max(1, len(to_download)))) as pool:
                futures = [pool.submit(_fetch, name) for name in to_download]
                for fut in futures:
                    fut.result()
        except mod.DriveClientError as exc:
            raise RuntimeError(f'Drive download failed (plugins/objects): {exc}') from None

    def put(self, source, key):
        mod = _load_drive_client_module()
        source = Path(source)
        relpath = 'plugins/' + str(key).lstrip('/')
        try:
            client = self._get_client()
            if relpath.endswith('.tar.gz'):
                client.upload_archive(relpath, source, chunk_mb=64)
            else:
                client.upsert_by_file_id(relpath, source)
        except mod.DriveClientError as exc:
            raise RuntimeError(f'Drive upload failed ({key}): {exc}') from None

    def get_env_cache(self, name: str, target: Path) -> bool:
        if not self.available():
            return False
        mod = _load_drive_client_module()
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        relpath = 'env-cache/' + str(name).lstrip('/')
        try:
            client = self._get_client()
            res = client.download_relpath(relpath, target, verify_md5=True)
            return bool(res is not None and target.is_file())
        except (mod.DriveClientError, OSError):
            return False

    def put_env_cache(self, source: Path, name: str, *, verify: bool = False) -> None:
        mod = _load_drive_client_module()
        source = Path(source)
        relpath = 'env-cache/' + str(name).lstrip('/')
        try:
            client = self._get_client()
            if name.endswith('.tar.gz'):
                client.upload_archive(relpath, source, chunk_mb=64)
            else:
                client.upsert_by_file_id(relpath, source)
        except mod.DriveClientError as exc:
            raise RuntimeError(f'Drive env-cache upload failed ({name}): {exc}') from None
        if verify:
            with tempfile.TemporaryDirectory() as temp:
                check = Path(temp) / 'verify'
                if not self.get_env_cache(name, check) or file_hash(check) != file_hash(source):
                    raise RuntimeError('Drive env-cache verification mismatch: ' + name)

    def prune_env_cache(self, keep: int = 3) -> None:
        if not self.available() or keep < 1:
            return
        mod = _load_drive_client_module()
        try:
            client = self._get_client()
            items = client.list_folder('env-cache', recursive=False)
        except mod.DriveClientError:
            return

        def _trash_quietly(file_id: str) -> None:
            try:
                client.trash_by_file_id(file_id)
            except mod.DriveClientError:
                pass

        legacy_ids: list[str] = []
        v4_groups: dict[str, dict[str, list[dict]]] = {}
        for item in items:
            fid = str(item.get('id') or '')
            fname = str(item.get('name') or '').strip()
            if not fid or not fname:
                continue
            if fname.startswith(('native-env-v1-', 'native-env-v2-', 'native-env-v3-')) and fname.endswith(
                ('.meta.json', '.tar.gz')
            ):
                legacy_ids.append(fid)
            elif fname.startswith('native-env-v4-') and fname.endswith('.meta.json'):
                key = fname[: -len('.meta.json')]
                v4_groups.setdefault(key, {'meta': [], 'tar': []})['meta'].append(item)
            elif fname.startswith('native-env-v4-') and fname.endswith('.tar.gz'):
                key = fname[: -len('.tar.gz')]
                v4_groups.setdefault(key, {'meta': [], 'tar': []})['tar'].append(item)

        for fid in legacy_ids:
            _trash_quietly(fid)

        def _sort_newest(entries: list[dict]) -> list[dict]:
            return sorted(
                entries,
                key=lambda e: (str(e.get('modifiedTime') or ''), str(e.get('id') or '')),
                reverse=True,
            )

        complete_groups: list[tuple[str, str, dict[str, list[dict]]]] = []
        incomplete_meta_only: list[dict[str, list[dict]]] = []

        for key, group in v4_groups.items():
            metas = _sort_newest(group['meta'])
            tars = _sort_newest([t for t in group['tar'] if int(t.get('size') or 0) > 0])
            zero_tars = [t for t in group['tar'] if int(t.get('size') or 0) <= 0]
            group['meta'] = metas
            group['tar'] = tars
            if metas and tars:
                newest_ts = max(
                    str(metas[0].get('modifiedTime') or ''),
                    str(tars[0].get('modifiedTime') or ''),
                )
                complete_groups.append((newest_ts, key, group))
                for z in zero_tars:
                    _trash_quietly(str(z['id']))
            elif metas and not tars:
                # Broken restore point (meta without valid tar archive): never counts toward keep.
                incomplete_meta_only.append({'meta': metas, 'tar': zero_tars})
            # Note: tar-only groups are left untouched in case another process is mid-upload before writing .meta.json.

        complete_groups.sort(key=lambda item: (item[0], item[1]), reverse=True)

        # Preserve at least `keep` complete valid pairs; clean up duplicate files within kept pairs.
        for _, _, group in complete_groups[:keep]:
            for dup in group['meta'][1:] + group['tar'][1:]:
                _trash_quietly(str(dup['id']))

        # Trash stale complete version groups in (.meta.json + .tar.gz) pairs.
        for _, _, group in complete_groups[keep:]:
            for entry in group['meta'] + group['tar']:
                _trash_quietly(str(entry['id']))

        # Trash broken meta-only orphans.
        for orphan in incomplete_meta_only:
            for entry in orphan['meta'] + orphan['tar']:
                _trash_quietly(str(entry['id']))


def _venv_site_candidates(venv_dir: Path | None) -> list[Path]:
    if venv_dir is None:
        return []
    vdir = Path(venv_dir)
    out: list[Path] = []
    lib_dir = vdir / 'lib'
    if lib_dir.is_dir():
        for pattern in ('python*/site-packages', 'python*/dist-packages'):
            for cand in sorted(lib_dir.glob(pattern)):
                if cand.is_dir():
                    out.append(cand)
    return out


def manager_cli(comfy, *, venv_dir: Path | None = None):
    for site_dir in _venv_site_candidates(venv_dir):
        cm_main = site_dir / 'cm_cli' / '__main__.py'
        if cm_main.is_file():
            return cm_main
    packaged = importlib.util.find_spec('cm_cli')
    if packaged and packaged.origin:
        return Path(packaged.origin).with_name('__main__.py')
    candidates = list((comfy / 'custom_nodes').glob('*/cm-cli.py'))
    for site_dir in _venv_site_candidates(venv_dir):
        mgr_dir = site_dir / 'comfyui_manager'
        if mgr_dir.is_dir():
            candidates.extend(mgr_dir.rglob('cm-cli.py'))
    spec = importlib.util.find_spec('comfyui_manager')
    if spec and spec.submodule_search_locations:
        for folder in spec.submodule_search_locations:
            candidates.extend(Path(folder).rglob('cm-cli.py'))
    if not candidates:
        raise RuntimeError('Installed Manager has no cm-cli.py; install a compatible pinned Manager release')
    return sorted(candidates)[0]


_DEFAULT_MANAGER_CLI = manager_cli


def _resolve_manager_cli(comfy, venv_dir: Path | None = None):
    if manager_cli is _DEFAULT_MANAGER_CLI:
        return manager_cli(comfy, venv_dir=venv_dir)
    return manager_cli(comfy)


_PIP_CHECK_CONFLICT_RE = re.compile(
    r'^([A-Za-z0-9][A-Za-z0-9._-]*)\s+\S+\s+(?:has requirement\b|requires\b|is not supported\b)'
)


def _norm_dist_name(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


_OPENCV_PIP_CONFLICT_RE = re.compile(
    r'^([\w.-]+) \S+ (?:has requirement|requires) ([\w.-]+)'
)
_LAYERSTYLE_OPENCV = 'opencv-contrib-python==4.13.0.92'
_OPENCV_VARIANTS = frozenset({
    'opencv-python', 'opencv-python-headless', 'opencv-contrib-python', 'opencv-contrib-python-headless',
})


def _layerstyle_opencv(plugins: list[dict]) -> str | None:
    if any(p.get('enabled') and _norm_dist_name(p['path']) == 'comfyui-layerstyle' for p in plugins):
        return _LAYERSTYLE_OPENCV
    return None


# Probe in ComfyUI's interpreter. pip alone cannot check a shared import namespace.
_LAYERSTYLE_OPENCV_PROBE = '''
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import sysconfig

from pip._vendor.packaging.requirements import InvalidRequirement, Requirement
from pip._vendor.packaging.utils import canonicalize_name

import cv2
from cv2.ximgproc import guidedFilter

wheel, version = sys.argv[1].split('==')
alternatives = set(sys.argv[2:])
site = Path(sysconfig.get_path('purelib')).resolve()
dist = metadata.distribution(wheel)
if (dist.version != version or Path(dist.locate_file('')).resolve() != site
        or not Path(cv2.__file__).resolve().is_relative_to(site) or not callable(guidedFilter)):
    raise RuntimeError('guidedFilter is not provided by the pinned OpenCV wheel in the ComfyUI venv')
if any(canonicalize_name(d.metadata.get('Name') or '') in alternatives
       for d in metadata.distributions(path=[str(site)])):
    raise RuntimeError('More than one OpenCV distribution is installed in the ComfyUI venv')

# These wheels expose the same cv2 import. Match the declared version before accepting an alias.
checked = set()
compatible = []
for consumer in metadata.distributions():
    name = canonicalize_name(consumer.metadata.get('Name') or '')
    if name in checked:
        continue
    checked.add(name)
    requirements = {}
    for raw in consumer.requires or ():
        try:
            req = Requirement(raw)
        except InvalidRequirement:
            continue
        target = canonicalize_name(req.name)
        if target in alternatives and (req.marker is None or req.marker.evaluate({'extra': ''})):
            requirements.setdefault(target, []).append(req)
    for target, specs in requirements.items():
        if all(not req.url and req.specifier.contains(version) for req in specs):
            compatible.append([name, target])
        elif Path(consumer.locate_file('')).resolve() == site:
            raise RuntimeError(f'{name} requires an incompatible {target} version')
print(json.dumps(compatible))
'''


def _check_layerstyle_opencv(py_bin: str, env: dict, requirement: str) -> set[tuple[str, str]]:
    wheel = requirement.split('==', 1)[0]
    try:
        probe = subprocess.run(
            [py_bin, '-c', _LAYERSTYLE_OPENCV_PROBE, requirement, *sorted(_OPENCV_VARIANTS - {wheel})],
            env=env, capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f'LayerStyle OpenCV verification could not run: {type(exc).__name__}') from exc
    if probe.returncode:
        detail = SECRET.sub(b'[redacted]', probe.stderr.encode()).decode(errors='replace').strip()
        raise RuntimeError(f'LayerStyle OpenCV verification failed ({requirement}): {detail[-600:]}')
    return {tuple(pair) for pair in json.loads(probe.stdout)}


def _is_protected_dist(name: str) -> bool:
    norm = _norm_dist_name(name)
    return norm in {'torch', 'torchvision', 'torchaudio', 'triton'} or norm.startswith('nvidia-')


def _venv_dist_names(venv_dir: Path | None) -> set[str]:
    from importlib.metadata import distributions
    vsites = _venv_site_candidates(venv_dir)
    if not vsites:
        return set()
    names: set[str] = set()
    for dist in distributions(path=[str(s) for s in vsites]):
        raw = dist.metadata.get('Name') if dist.metadata else None
        if isinstance(raw, str) and raw.strip():
            names.add(_norm_dist_name(raw.strip()))
    return names


def _install_layerstyle_opencv(py_bin: str, env: dict, venv_dir: Path, requirement: str) -> None:
    pip = [py_bin, '-m', 'pip', '--disable-pip-version-check']
    with tempfile.TemporaryDirectory(prefix='studio-opencv-') as directory:
        _run_opencv_pip([*pip, 'download', '--only-binary=:all:', '--no-deps', '--dest', directory, requirement], env)
        wheels = list(Path(directory).glob('*.whl'))
        if len(wheels) != 1:
            raise RuntimeError('Expected one wheel for the pinned LayerStyle OpenCV package')
        installed = sorted(_venv_dist_names(venv_dir) & _OPENCV_VARIANTS)
        if installed:
            _run_opencv_pip([*pip, 'uninstall', '-y', *installed], env)
        _run_opencv_pip([*pip, 'install', '--no-index', '--no-deps', str(wheels[0])], env)


def _run_opencv_pip(command: list[str], env: dict) -> None:
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f'LayerStyle OpenCV {command[4]} could not finish: {type(exc).__name__}') from exc
    if result.returncode:
        detail = SECRET.sub(b'[redacted]', result.stderr.encode()).decode(errors='replace').strip()
        raise RuntimeError(f'LayerStyle OpenCV {command[4]} failed: {detail[-600:]}')


_PIP_RESOLVER_WARNING_RE = re.compile(
    r"(?im)^ERROR:\s*pip's dependency resolver does not currently take into account.*$"
)


def _strip_pip_resolver_conflict_warnings(log: str) -> str:
    """Remove pip's non-fatal post-install dependency-resolver banner before ERROR scanning.

    Colab base images frequently ship pre-installed system packages (e.g. bigframes, cudf)
    whose version pins conflict with venv packages even when pip exits 0. Real venv-scoped
    compatibility is enforced immediately afterward by ``_run_pip_check()``.
    """
    return _PIP_RESOLVER_WARNING_RE.sub("", log)


def _run_pip_check(
    py_bin: str, env: dict, venv_dir: Path | None, *,
    timeout: int | None = None, opencv_aliases: set[tuple[str, str]] | None = None,
) -> tuple[bool, str]:
    kwargs = {'env': env, 'capture_output': True, 'text': True}
    if timeout is not None:
        kwargs['timeout'] = timeout
    check = subprocess.run([py_bin, '-m', 'pip', 'check'], **kwargs)
    if check.returncode == 0:
        return True, ''
    raw_output = (check.stdout or '') + (check.stderr or '')
    venv_pkgs = _venv_dist_names(venv_dir)
    if not venv_pkgs:
        return False, raw_output
    fatal: list[str] = []
    ignored_system: list[str] = []
    accepted_opencv = False
    for line in raw_output.splitlines():
        stripped = line.strip()
        alias_match = _OPENCV_PIP_CONFLICT_RE.match(stripped) if opencv_aliases else None
        if alias_match and tuple(map(_norm_dist_name, alias_match.groups())) in opencv_aliases:
            accepted_opencv = True
            continue
        if not stripped:
            continue
        match = _PIP_CHECK_CONFLICT_RE.match(stripped)
        if not match:
            fatal.append(stripped)
            continue
        pkg = _norm_dist_name(match.group(1))
        if pkg in venv_pkgs or _is_protected_dist(pkg):
            fatal.append(stripped)
        else:
            ignored_system.append(stripped)
    if fatal:
        return False, '\n'.join(fatal)
    if not ignored_system and not accepted_opencv:
        return False, raw_output or 'pip check exited non-zero without diagnostics'
    if ignored_system:
        print(
            f'[studio-native] Ignored {len(ignored_system)} unrelated system-site pip check conflict(s): '
            + '; '.join(ignored_system[:5]),
            flush=True,
        )
    return True, ''


def protect_environment(root):
    """Pip constraints inherited by Manager and ordinary install.py subprocesses."""
    from importlib.metadata import distributions
    packages = {d.metadata['Name'].lower().replace('_', '-'): d.version for d in distributions() if d.metadata['Name']}
    protected = {k: v for k, v in packages.items()
                 if k in {'torch', 'torchvision', 'torchaudio', 'triton'} or k.startswith('nvidia-')}
    constraints = root / 'gpu-constraints.txt'
    constraints.write_text(''.join(f'{k}=={v}\n' for k, v in sorted(protected.items())))
    os.environ['PIP_CONSTRAINT'] = str(constraints)
    os.environ['UV_CONSTRAINT'] = str(constraints)
    return protected


def _detected_cuda_arch_list() -> str | None:
    smi = shutil.which('nvidia-smi')
    if not smi:
        return None
    try:
        proc = subprocess.Popen(
            [smi, '--query-gpu=compute_cap', '--format=csv,noheader'],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        out, _ = proc.communicate(timeout=5)
        if proc.returncode != 0:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    caps = sorted({line.strip() for line in out.splitlines() if re.fullmatch(r'\d+\.\d+', line.strip())})
    return ';'.join(caps) if caps else None


def prestartup(root):
    """Manager exec-restarts keep their PID; verify every startup, including those."""
    root = Path(root)
    os.environ['PYTHONNOUSERSITE'] = '1'
    os.environ['UV_SYSTEM_PYTHON'] = 'false'
    if sys.prefix != sys.base_prefix:
        os.environ['PIP_REQUIRE_VIRTUALENV'] = 'true'
    config = read(root / 'plugins-config.json')
    if not config:
        return
    for flag_name, flag_val in (config.get('flags') or {}).items():
        if flag_name in NATIVE_FLAG_NAMES:
            os.environ.setdefault(flag_name, str(flag_val))
    config['log_offset'] = Path(config['log']).stat().st_size
    config['pid'] = os.getpid()
    atomic(root / 'plugins-config.json', config)
    protect_environment(root)
    verified_marker = root / 'prestartup-verified.json'
    if verified_marker.is_file():
        verified = read(verified_marker)
        verified_marker.unlink(missing_ok=True)
        if (
            env_flag('NATIVE_FAST_SCAN', True)
            and isinstance(verified, dict)
            and time.time() <= float(verified.get('expires_at') or 0)
            and read(root / 'plugin-dependencies.json', {}).get('key') == verified.get('dep_key')
            and fast_tree_fingerprint(Path(config['comfy']) / 'custom_nodes') == verified.get('tree_fp')
        ):
            (root / 'plugin-errors.json').unlink(missing_ok=True)
            print('[studio-native] Prestartup fast-path verified; skipping redundant plugin scan', flush=True)
            return
    try:
        Persistence(root, Path(config['comfy']), Path(config['user'])).dependencies()
    except Exception as exc:
        atomic(root / 'plugin-errors.json', {'error': str(exc)})
        raise


def _extract_plugin_archive(archive: Path, target_dir: Path, *, allow_pigz: bool = True) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    use_pigz = allow_pigz and archive.stat().st_size >= 16 * 1024**2 and bool(shutil.which('pigz'))
    if use_pigz:
        proc = subprocess.Popen(['pigz', '-dc', str(archive)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        total = 0
        try:
            assert proc.stdout is not None
            with tarfile.open(fileobj=proc.stdout, mode='r|') as source:
                for member in source:
                    if not (member.isfile() or member.isdir()) or Path(member.name).is_absolute() or '..' in Path(member.name).parts:
                        raise RuntimeError('Unsafe plugin archive')
                    total += member.size
                    if total > 4 * 1024**3:
                        raise RuntimeError('Plugin archive exceeds 4 GiB')
                    member.mode &= 0o777
                    member.uid = member.gid = 0
                    source.extract(member, target_dir, set_attrs=True)
            _, stderr_bytes = proc.communicate(timeout=300)
            if proc.returncode != 0:
                raise RuntimeError('pigz decompression failed: ' + stderr_bytes.decode(errors='replace')[-200:])
            return
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            raise
    with tarfile.open(archive) as source:
        members = source.getmembers()
        if sum(m.size for m in members) > 4 * 1024**3:
            raise RuntimeError('Plugin archive exceeds 4 GiB')
        if any(not (m.isfile() or m.isdir()) or Path(m.name).is_absolute() or '..' in Path(m.name).parts for m in members):
            raise RuntimeError('Unsafe plugin archive')
        for member in members:
            member.mode &= 0o777
            member.uid = member.gid = 0
        _tar_kwargs = {'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}
        source.extractall(target_dir, members=members, **_tar_kwargs)


def _restore_git_bundle(node: Path, item: dict) -> None:
    bundle = node / '.studio-repo.pack'
    if bundle.is_file():
        commit = item.get('commit')
        if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-f]{40}', commit):
            raise RuntimeError(f'Invalid git commit in plugin manifest: {item.get("path")}')
        repo_url = safe_url(item.get('repo')) if item.get('repo') else None
        if item.get('repo') and not repo_url:
            raise RuntimeError(f'Unsafe git remote URL in plugin manifest: {item.get("path")}')
        subprocess.run(['git', 'init', '--', str(node)], check=True, capture_output=True)
        with bundle.open('rb') as packed:
            subprocess.run(['git', '-C', str(node), 'index-pack', '--stdin'], stdin=packed, check=True, capture_output=True)
        (node / '.git' / 'shallow').write_text(commit + '\n')
        subprocess.run(['git', '-C', str(node), 'reset', '--mixed', commit, '--'], check=True, capture_output=True)
        if repo_url:
            subprocess.run(['git', '-C', str(node), 'remote', 'add', '--', 'origin', repo_url], check=True, capture_output=True)
        bundle.unlink()


class PluginFilesChanged(RuntimeError):
    """The plugin tree changed during an archive attempt and needs another scan."""


class Persistence:
    def __init__(self, root, comfy, user, remote=None, *, venv_dir: Path | None = None):
        self.root, self.comfy, self.user = Path(root), Path(comfy), Path(user)
        self.nodes = self.comfy / 'custom_nodes'
        self.remote = remote or Remote(root)
        self.venv_dir = Path(venv_dir) if venv_dir is not None else None
        self.cache = self.root / 'plugin-cache'
        self.cache.mkdir(parents=True, exist_ok=True)
        self.previous = None
        self.stable_since = 0
        self.boot = None
        self.boot_scan_done = threading.Event()
        self.boot_scan_done.set()
        self.manifest = read(self.root / 'plugins-verified.json')
        self.error = None
        self.backup_failed = False
        self._inv_lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._inv_cache: tuple[str, str, float] | None = None

    def _resolved_venv_dir(self) -> Path | None:
        if self.venv_dir is not None and (self.venv_dir / 'bin' / 'python').is_file():
            return self.venv_dir
        default_venv = self.root / 'venv'
        if (default_venv / 'bin' / 'python').is_file():
            return default_venv
        return None

    def _python_bin(self) -> str:
        vdir = self._resolved_venv_dir()
        if vdir is not None:
            return str(vdir / 'bin' / 'python')
        return sys.executable

    def _python_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env['COMFYUI_PATH'] = str(self.comfy)
        env['PYTHONNOUSERSITE'] = '1'
        env['UV_SYSTEM_PYTHON'] = 'false'
        env.pop('PYTHONPATH', None)
        vdir = self._resolved_venv_dir()
        if vdir is not None:
            env['VIRTUAL_ENV'] = str(vdir)
            env['PIP_REQUIRE_VIRTUALENV'] = 'true'
            vbin = str(vdir / 'bin')
            parts = [p for p in env.get('PATH', '').split(os.pathsep) if p and p != vbin]
            env['PATH'] = os.pathsep.join([vbin, *parts])
        return env

    def download_json(self, key):
        path = self.cache / 'download.json'
        return read(path) if self.remote.get(key, path) else None

    def publish_json(self, value, key):
        path = self.cache / 'upload.json'
        atomic(path, value)
        self.remote.put(path, key)

    def restore(self, generation=None):
        # A candidate survives VM death but cannot replace the verified VPS list until it loads.
        manifest = self.download_json('history/' + generation + '.json') if generation else self.download_json('pending.json') or self.download_json('head.json')
        if not manifest:
            if generation:
                raise RuntimeError('Requested plugin generation not found: ' + generation)
            return None
        if manifest.get('schema') != 1 or manifest.get('generation') != digest(manifest['plugins']):
            raise RuntimeError('Invalid plugin manifest')
        plugins = manifest['plugins']
        for item in plugins:
            relative = Path(item['path'])
            if not relative.parts or relative.is_absolute() or '..' in relative.parts or len(relative.parts) > 2 or not re.fullmatch(r'[0-9a-f]{64}', item['archive']):
                raise RuntimeError('Invalid plugin path')
        parallel = env_flag('NATIVE_PARALLEL_RESTORE', True)
        stage = self.root / 'plugins-restore'
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir()
        try:
            if parallel and plugins:
                max_workers = min(8, max(1, len(plugins)), os.cpu_count() or 4)

                def check_cached(item):
                    archive = self.cache / (item['archive'] + '.tar.gz')
                    if archive.is_file() and file_hash(archive) == item['archive']:
                        return None
                    archive.unlink(missing_ok=True)
                    return item

                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    missing_items = [m for m in pool.map(check_cached, plugins) if m is not None]

                if missing_items:
                    missing_names = sorted({m['archive'] + '.tar.gz' for m in missing_items})
                    if hasattr(self.remote, 'get_objects') and callable(getattr(self.remote, 'available', None)) and self.remote.available():
                        self.remote.get_objects(missing_names, self.cache)
                    else:
                        by_archive = {m['archive']: m for m in missing_items}

                        def fetch_one(sha):
                            target = self.cache / (sha + '.tar.gz')
                            if not self.remote.get('objects/' + target.name, target):
                                raise RuntimeError('Missing plugin cache: ' + by_archive[sha]['path'])

                        with ThreadPoolExecutor(max_workers=min(8, len(by_archive))) as pool:
                            list(pool.map(fetch_one, sorted(by_archive)))

                def verify_and_extract(item):
                    relative = Path(item['path'])
                    archive = self.cache / (item['archive'] + '.tar.gz')
                    if not archive.is_file():
                        raise RuntimeError('Missing plugin cache: ' + item['path'])
                    if file_hash(archive) != item['archive']:
                        archive.unlink(missing_ok=True)
                        raise RuntimeError('Corrupt plugin cache: ' + item['path'] + '; select a verified historical generation')
                    dest = stage / relative if item.get('kind', 'directory') == 'directory' else stage / relative.parent
                    _extract_plugin_archive(archive, dest, allow_pigz=True)
                    _restore_git_bundle(stage / relative, item)

                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    list(pool.map(verify_and_extract, plugins))
            else:
                for item in plugins:
                    relative = Path(item['path'])
                    archive = self.cache / (item['archive'] + '.tar.gz')
                    if not archive.exists() or file_hash(archive) != item['archive']:
                        if not self.remote.get('objects/' + archive.name, archive):
                            raise RuntimeError('Missing plugin cache: ' + item['path'])
                    if file_hash(archive) != item['archive']:
                        archive.unlink(missing_ok=True)
                        raise RuntimeError('Corrupt plugin cache: ' + item['path'] + '; select a verified historical generation')
                    dest = stage / relative if item.get('kind', 'directory') == 'directory' else stage / relative.parent
                    _extract_plugin_archive(archive, dest, allow_pigz=False)
                    _restore_git_bundle(stage / relative, item)
            # Verify semantic source checksums as well as compressed object integrity.
            # Archives already contain standalone database files. Hash their exact bytes,
            # including in older archives that captured the original main database.
            actual = inventory(
                stage,
                snapshot_databases=False,
                check_secrets=not env_flag('NATIVE_FAST_SCAN', True),
            )
            if [(p['path'], p['checksum']) for p in actual] != [(p['path'], p['checksum']) for p in plugins]:
                raise RuntimeError('Restored plugin source checksum mismatch')
            # Replace the whole set; omissions are tombstones, preventing deleted nodes reappearing.
            backup = self.root / 'plugins-before-restore'
            shutil.rmtree(backup, ignore_errors=True)
            self.nodes.rename(backup)
            stage.rename(self.nodes)
            atomic(self.root / 'plugins-restored.json', manifest)
            return actual
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def _dependency_key(self, plugins: list[dict], protected: dict) -> str:
        import platform
        spec = {
            'plugins': plugins,
            'python': sys.version,
            'platform': platform.platform(),
            'gpu': protected,
            'comfy': (self.comfy / '.git' / 'HEAD').read_text() if (self.comfy / '.git' / 'HEAD').exists() else '',
        }
        if opencv := _layerstyle_opencv(plugins):
            spec['layerstyle_opencv'] = opencv
        return digest(spec)

    def _write_install_notes(self, plugins: list[dict]) -> None:
        notes = []
        for plugin in plugins:
            node = self.nodes / plugin['path']
            if not plugin['enabled'] or (node / 'requirements.txt').is_file():
                continue
            docs = [str(path.relative_to(node)) for path in node.glob('[Rr][Ee][Aa][Dd][Mm][Ee]*') if path.is_file()]
            notes.append({'plugin': plugin['path'], 'install_py': (node / 'install.py').is_file(),
                          'instructions': docs, 'message': 'Manager runs install.py when provided; inspect listed instructions for manual dependencies'})
            # Check installation instructions without executing arbitrary README shell commands.
            for name in docs:
                text = (node / name).read_text(errors='replace')
                if re.search(r'(?i)pip install|installation|安装', text):
                    print('[studio-native] Installation instructions: ' + str(node / name), flush=True)
        atomic(self.root / 'plugin-install-notes.json', notes)

    def stamp_cached_dependencies(self, plugins: list[dict] | None = None) -> str | None:
        if plugins is None or not env_flag('NATIVE_FAST_SCAN', True):
            plugins = inventory(self.nodes)
        if not plugins:
            return None
        protected = protect_environment(self.root)
        key = self._dependency_key(plugins, protected)
        self._write_install_notes(plugins)
        atomic(self.root / 'plugin-dependencies.json', {'key': key})
        (self.root / 'plugin-errors.json').unlink(missing_ok=True)
        return key

    def dependencies(self, plugins: list[dict] | None = None) -> str | None:
        if plugins is None or not env_flag('NATIVE_FAST_SCAN', True):
            plugins = inventory(self.nodes)
        if not plugins:
            (self.root / 'plugin-errors.json').unlink(missing_ok=True)
            self.error = None
            return None
        protected = protect_environment(self.root)
        key = self._dependency_key(plugins, protected)
        env = self._python_env()
        py_bin = self._python_bin()
        vdir = self._resolved_venv_dir()
        opencv = _layerstyle_opencv(plugins) if vdir is not None else None
        if read(self.root / 'plugin-dependencies.json', {}).get('key') == key:
            if not opencv:
                (self.root / 'plugin-errors.json').unlink(missing_ok=True)
                self.error = None
                return key
            try:
                _check_layerstyle_opencv(py_bin, env, opencv)
            except RuntimeError:
                pass  # An installer may have overwritten cv2 since the dependency stamp.
            else:
                (self.root / 'plugin-errors.json').unlink(missing_ok=True)
                self.error = None
                return key
        if env_flag('NATIVE_BATCH_PLUGIN_PIP', True):
            arch_list = _detected_cuda_arch_list()
            if arch_list:
                env.setdefault('TORCH_CUDA_ARCH_LIST', arch_list)
            env.setdefault('MAX_JOBS', str(min(8, os.cpu_count() or 4)))
        self._write_install_notes(plugins)
        batch_ok = False
        if env_flag('NATIVE_BATCH_PLUGIN_PIP', True):
            req_files = [
                self.nodes / p['path'] / 'requirements.txt'
                for p in plugins
                if p.get('enabled') and (self.nodes / p['path'] / 'requirements.txt').is_file()
            ]
            if req_files:
                constraints = self.root / 'gpu-constraints.txt'
                req_args = [arg for req in req_files for arg in ('-r', str(req))]
                uv_bin = shutil.which('uv') if env_flag('NATIVE_USE_UV', True) else None
                if uv_bin:
                    uv_flags = ['--no-system', '--python', py_bin] if vdir is not None else ['--system', '--python', py_bin]
                    batch_cmd = [uv_bin, 'pip', 'install', *uv_flags, '--constraint', str(constraints), '-q', *req_args]
                else:
                    batch_cmd = [py_bin, '-m', 'pip', 'install', '--disable-pip-version-check', '-q', '-c', str(constraints), *req_args]
                try:
                    t_batch = time.monotonic()
                    batch_res = subprocess.run(batch_cmd, cwd=self.comfy, env=env, capture_output=True, text=True, timeout=1500)
                    if batch_res.returncode == 0:
                        batch_ok = True
                        print(
                            f'[studio-native] Batch plugin requirements installed ({len(req_files)} files in {time.monotonic() - t_batch:.1f}s)',
                            flush=True,
                        )
                    else:
                        print('[studio-native] Batch plugin requirements install exited non-zero; Manager restore-dependencies will reconcile', flush=True)
                except (subprocess.SubprocessError, OSError):
                    print('[studio-native] Batch plugin requirements install skipped; falling back to Manager restore-dependencies', flush=True)
        if batch_ok:
            install_scripts = [
                (p['path'], self.nodes / p['path'] / 'install.py')
                for p in plugins
                if p.get('enabled') and (self.nodes / p['path'] / 'install.py').is_file()
            ]
            print(
                f'[studio-native] Skipping redundant Manager restore-dependencies; executing {len(install_scripts)} install.py script(s)',
                flush=True,
            )
            for plugin_path, script in install_scripts:
                t_script = time.monotonic()
                try:
                    script_res = subprocess.run(
                        [py_bin, str(script)],
                        cwd=script.parent,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=900,
                    )
                except (subprocess.TimeoutExpired, OSError) as exc:
                    err_msg = f'Plugin install.py could not finish ({plugin_path}): {type(exc).__name__}'
                    atomic(self.root / 'plugin-errors.json', {'plugins': [p['path'] for p in plugins], 'error': err_msg})
                    raise RuntimeError(err_msg) from None
                script_log = script_res.stdout + '\n' + script_res.stderr
                if script_res.returncode != 0:
                    error = {
                        'plugins': [p['path'] for p in plugins],
                        'error': f'Plugin install.py failed ({plugin_path}); see local plugin-dependencies.log',
                        'detail': SECRET.sub(b'[redacted]', script_log.encode()).decode(errors='replace')[-3000:],
                    }
                    atomic(self.root / 'plugin-errors.json', error)
                    (self.root / 'plugin-dependencies.log').write_text(script_log)
                    (self.root / 'plugin-dependencies.log').chmod(0o600)
                    raise RuntimeError(error['error'] + ': ' + error['detail'])
                print(
                    f'[studio-native] Plugin install.py completed: {plugin_path} ({time.monotonic() - t_script:.1f}s)',
                    flush=True,
                )
        else:
            command = [py_bin, '-c', DEPENDENCY_LAUNCHER, str(_resolve_manager_cli(self.comfy, venv_dir=vdir)),
                       'restore-dependencies', '--user-directory', str(self.user)]
            try:
                result = subprocess.run(command, cwd=self.comfy, env=env, capture_output=True, text=True, timeout=1800)
            except (subprocess.TimeoutExpired, OSError) as exc:
                atomic(self.root / 'plugin-errors.json', {'plugins': [p['path'] for p in plugins],
                                                         'error': 'Manager dependency restore could not finish: ' + type(exc).__name__})
                raise RuntimeError('Manager dependency restore could not finish: ' + type(exc).__name__) from None
            log = result.stdout + '\n' + result.stderr
            # Manager versions can swallow execute_install_script's False return value.
            # Strip pip's post-install dependency-resolver banner (Colab pre-installed system
            # packages like bigframes trigger `ERROR: pip's dependency resolver...` even on
            # exit 0); actual venv compatibility is checked below by `_run_pip_check()`.
            filtered_log = _strip_pip_resolver_conflict_warnings(log) if result.returncode == 0 else log
            if result.returncode or re.search(r'(?im)(?:^ERROR:|Traceback|installation failed|Failed to install|\[ERROR\])', filtered_log):
                error = {'plugins': [p['path'] for p in plugins], 'error': 'Manager dependency restore failed; see local plugin-dependencies.log',
                         'detail': SECRET.sub(b'[redacted]', log.encode()).decode(errors='replace')[-3000:]}
                atomic(self.root / 'plugin-errors.json', error)
                (self.root / 'plugin-dependencies.log').write_text(log)
                (self.root / 'plugin-dependencies.log').chmod(0o600)
                raise RuntimeError(error['error'] + ': ' + error['detail'])
        opencv_aliases = None
        if opencv:
            try:
                opencv_aliases = _check_layerstyle_opencv(py_bin, env, opencv)
            except RuntimeError:
                _install_layerstyle_opencv(py_bin, env, vdir, opencv)
                opencv_aliases = _check_layerstyle_opencv(py_bin, env, opencv)
            print(f'[studio-native] Verified LayerStyle guidedFilter ({opencv})', flush=True)
        after = protect_environment(self.root)
        if protected != after:
            raise RuntimeError('Plugin installer changed protected PyTorch/CUDA packages; recreate runtime')
        for vsite in _venv_site_candidates(vdir):
            for entry in vsite.iterdir():
                if _is_protected_site_top_name(entry.name, vsite):
                    raise RuntimeError(f'Plugin installer overrode protected package in venv: {entry.name}')
        pip_check_kwargs = {'opencv_aliases': opencv_aliases} if opencv_aliases else {}
        pip_ok, pip_detail = _run_pip_check(py_bin, env, vdir, **pip_check_kwargs)
        if not pip_ok:
            error = {'plugins': [p['path'] for p in plugins], 'error': 'Python dependency compatibility check failed',
                     'detail': SECRET.sub(b'[redacted]', pip_detail.encode()).decode(errors='replace')[-3000:]}
            atomic(self.root / 'plugin-errors.json', error)
            raise RuntimeError(error['error'] + ': ' + error['detail'])
        atomic(self.root / 'plugin-dependencies.json', {'key': key})
        (self.root / 'plugin-errors.json').unlink(missing_ok=True)
        return key

    def snapshot(self):
        path = self.cache / 'manager-snapshot.json'
        path.unlink(missing_ok=True)
        vdir = self._resolved_venv_dir()
        result = subprocess.run([self._python_bin(), str(_resolve_manager_cli(self.comfy, venv_dir=vdir)), 'save-snapshot', '--output', str(path),
                                 '--user-directory', str(self.user)], cwd=self.comfy,
                                env=self._python_env(), capture_output=True, text=True, timeout=180)
        if result.returncode or not path.exists():
            raise RuntimeError('Manager save-snapshot failed')
        # Snapshot pip records can contain authenticated URLs; persist only node state.
        data = read(path)
        return {k: v for k, v in data.items() if k in {'comfyui', 'git_custom_nodes', 'cnr_custom_nodes', 'file_custom_nodes'}}

    def tick(self, busy=False, now=None):
        now = time.monotonic() if now is None else now
        with self._scan_lock:
            tree_before = _full_tree_stat_fingerprint(self.nodes)
            plugins = inventory(self.nodes)
            fingerprint = digest(plugins)
            tree_after = _full_tree_stat_fingerprint(self.nodes)
            if tree_before == tree_after:
                with self._inv_lock:
                    self._inv_cache = (tree_after, fingerprint, time.monotonic())
        if busy or fingerprint != self.previous:
            self.previous, self.stable_since = fingerprint, now
            return False
        if now - self.stable_since < 30:
            return False
        restored = read(self.root / 'plugins-restored.json', {})
        old = {p['path']: p for p in restored.get('plugins', [])}
        for p in plugins:
            if p['path'] in old and p['checksum'] == old[p['path']]['checksum']:
                for k in ('repo', 'commit', 'version'):
                    p[k] = p[k] or old[p['path']].get(k)
        pending = read(self.root / 'plugins-pending.json', {})
        if pending.get('source') == fingerprint:
            manifest = pending['manifest']
        else:
            snapshot = self.snapshot()
            # Reject secrets in Manager metadata too, including URL credentials.
            raw = json.dumps(snapshot).encode()
            if SECRET.search(raw) or re.search(rb'https?://[^/\s"]+@', raw):
                raise RuntimeError('Manager snapshot contains credentials')
            known = {p['path']: p for p in pending.get('manifest', restored).get('plugins', [])}
            for p in plugins:
                prior = known.get(p['path'], {})
                if prior.get('checksum') == p['checksum'] and prior.get('commit') == p['commit'] and prior.get('archive'):
                    p['archive'] = prior['archive']
                    p['kind'] = prior.get('kind', 'directory')
                    continue
                node = self.nodes / p['path']
                with tempfile.NamedTemporaryFile(dir=self.cache, suffix='.tar.gz', delete=False) as temp:
                    archive = Path(temp.name)
                try:
                    p['kind'] = 'directory' if node.is_dir() else 'file'

                    def _pack_plugin(target: tarfile.TarFile) -> None:
                        if node.is_dir():
                            checks = [(str(path.relative_to(node)), checksum)
                                      for path, checksum in files(node, archive=target, use_disk_cache=True)]
                            if digest(checks) != p['checksum']:
                                raise PluginFilesChanged('Plugin files changed during backup; retrying after settling')
                            if (node / '.git').exists():
                                # Pack only this commit/tree, never repository history or Git config.
                                committed = subprocess.check_output(['git', '-C', str(node), 'archive', 'HEAD'])
                                commit_data = subprocess.check_output(['git', '-C', str(node), 'cat-file', 'commit', 'HEAD'])
                                if SECRET.search(commit_data) or re.search(rb'https?://[^/\s"]+@', committed):
                                    raise RuntimeError('Possible credential in committed plugin source: ' + p['path'])
                                with tarfile.open(fileobj=io.BytesIO(committed)) as source:
                                    for member in source:
                                        if member.isfile():
                                            content = source.extractfile(member).read()
                                            if is_verified_binary(Path(member.name), content[:64]):
                                                continue
                                            check_credentials(content, Path(member.name))
                                objects = subprocess.check_output(['git', '-C', str(node), 'rev-list', '--objects', '--no-walk', 'HEAD'])
                                ids = b'\n'.join(line.split(b' ')[0] for line in objects.splitlines()) + b'\n'
                                bundle = self.cache / 'repo.pack'
                                with bundle.open('wb') as packed:
                                    subprocess.run(['git', '-C', str(node), 'pack-objects', '--stdout'], input=ids,
                                                   stdout=packed, stderr=subprocess.PIPE, check=True)
                                target.add(bundle, arcname='.studio-repo.pack', recursive=False)
                                bundle.unlink()
                        else:
                            # File nodes use a containing directory in the archive.
                            target.add(node, arcname=node.name, recursive=False)

                    if shutil.which('pigz'):
                        with archive.open('wb') as out_stream:
                            pigz = subprocess.Popen(
                                ['pigz', '-1', '-p', '4', '-c'],
                                stdin=subprocess.PIPE,
                                stdout=out_stream,
                                stderr=subprocess.PIPE,
                            )
                            try:
                                assert pigz.stdin is not None
                                with tarfile.open(fileobj=pigz.stdin, mode='w|') as target:
                                    _pack_plugin(target)
                                pigz.stdin.close()
                                pigz.stdin = None
                                _, err = pigz.communicate(timeout=600)
                                if pigz.returncode != 0:
                                    raise RuntimeError('pigz plugin archive failed: ' + err.decode(errors='replace')[-200:])
                            finally:
                                if pigz.poll() is None:
                                    pigz.kill()
                                    pigz.wait(timeout=5)
                    else:
                        with tarfile.open(archive, 'w:gz', compresslevel=1) as target:
                            _pack_plugin(target)
                    p['archive'] = file_hash(archive)
                    cached = self.cache / (p['archive'] + '.tar.gz')
                    if not cached.exists():
                        self.remote.put(archive, 'objects/' + cached.name)
                        archive.replace(cached)
                finally:
                    archive.unlink(missing_ok=True)
            if digest(inventory(self.nodes)) != fingerprint:
                raise PluginFilesChanged('Plugin files changed during backup; retrying after settling')
            manifest = {'schema': 1, 'plugins': plugins, 'snapshot': snapshot, 'backed_up_at': time.time()}
            manifest['generation'] = digest(plugins)
            self.publish_json(manifest, 'history/' + manifest['generation'] + '.json')
            self.publish_json(manifest, 'pending.json')
            atomic(self.root / 'plugins-pending.json', {'source': fingerprint, 'manifest': manifest})
        if self.boot == fingerprint:
            if not self.manifest or self.manifest['generation'] != manifest['generation']:
                self.publish_json(manifest, 'head.json')
                atomic(self.root / 'plugins-verified.json', manifest)
                self.manifest = manifest
            (self.root / 'plugin-errors.json').unlink(missing_ok=True)
            self.error = None
        return True

    _INV_CACHE_TTL_SECONDS = 60.0

    def status(self, *, use_cache: bool = False):
        pending_doc = read(self.root / 'plugins-pending.json', {})
        pending = pending_doc.get('manifest')
        error = self.error or read(self.root / 'plugin-errors.json')
        try:
            tree_stamp = _full_tree_stat_fingerprint(self.nodes)
            cached = None
            cache_allowed = env_flag('NATIVE_FAST_SCAN', True) and SECRET is _DEFAULT_SECRET
            if use_cache and cache_allowed:
                with self._inv_lock:
                    cached = self._inv_cache
            if cached and cached[0] == tree_stamp and time.monotonic() - cached[2] < self._INV_CACHE_TTL_SECONDS:
                current_fp = cached[1]
                stable = True
            else:
                with self._scan_lock:
                    tree_stamp = _full_tree_stat_fingerprint(self.nodes)
                    cached = None
                    if use_cache and cache_allowed:
                        with self._inv_lock:
                            cached = self._inv_cache
                    if cached and cached[0] == tree_stamp and time.monotonic() - cached[2] < self._INV_CACHE_TTL_SECONDS:
                        current_fp = cached[1]
                        stable = True
                    else:
                        current_fp = digest(inventory(self.nodes))
                        stable = _full_tree_stat_fingerprint(self.nodes) == tree_stamp
                        if cache_allowed and stable:
                            with self._inv_lock:
                                self._inv_cache = (tree_stamp, current_fp, time.monotonic())
            durable = stable and pending_doc.get('source') == current_fp
        except Exception as exc:
            durable = False
            error = str(exc)
        return {'manifest': self.manifest, 'pending_generation': (pending or {}).get('generation'),
                'restart_required': bool(pending and (not self.manifest or pending['generation'] != self.manifest['generation'])),
                'durable': durable,
                'backup_failed': self.backup_failed,
                'telemetry_digest': read(self.root / 'plugins-telemetry-digest.json', {}).get('digest'),
                'install_notes': read(self.root / 'plugin-install-notes.json', []),
                'error': error}


# --- Phase 2: Incremental Native Environment Cache (venv site-packages delta v4) ---

_ENV_CACHE_SCHEMA = 4
_PROTECTED_TOP_DIRS = frozenset({'torch', 'torchvision', 'torchaudio', 'triton', 'torchgen', 'functorch', 'nvidia'})
_MAX_ENV_ARCHIVE_BYTES = 8 * 1024**3


def _normalize_dist_name(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name.strip()).lower()


def _is_protected_dist_name(name: str) -> bool:
    norm = _normalize_dist_name(name)
    return norm in {'torch', 'torchvision', 'torchaudio', 'triton'} or norm.startswith('nvidia-')


def _dist_name_from_entry(entry: Path) -> str:
    if entry.is_dir():
        for meta_name in ('METADATA', 'PKG-INFO'):
            meta_file = entry / meta_name
            if meta_file.is_file():
                try:
                    for line in meta_file.read_text(errors='replace').splitlines():
                        if line.lower().startswith('name:'):
                            raw = line.split(':', 1)[1].strip()
                            if raw:
                                return _normalize_dist_name(raw)
                        if not line.strip():
                            break
                except OSError:
                    pass
    base = entry.name
    for suffix in ('.dist-info', '.egg-info'):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    if '-' in base:
        base = base.split('-', 1)[0]
    return _normalize_dist_name(base)


def _is_protected_site_top_name(name: str, site: Path | None = None) -> bool:
    if name in _PROTECTED_TOP_DIRS:
        return True
    if name.endswith(('.dist-info', '.egg-info')):
        if site is not None and (site / name).exists():
            return _is_protected_dist_name(_dist_name_from_entry(site / name))
        base = name.rsplit('.', 1)[0]
        prefix = base.split('-', 1)[0]
        return _is_protected_dist_name(prefix)
    return False


def _is_pycache_rel(rel: str) -> bool:
    parts = Path(rel).parts
    return '__pycache__' in parts or rel.endswith(('.pyc', '.pyo'))


def _normalize_site_rel(raw_path: str) -> str | None:
    cleaned = raw_path.strip().replace('\\', '/')
    if not cleaned or cleaned.startswith('/'):
        return None
    norm = os.path.normpath(cleaned).replace('\\', '/')
    if norm in {'', '.'} or norm == '..' or norm.startswith('../') or os.path.isabs(norm):
        return None
    return norm


def _read_dist_record_paths(site: Path, dist_entry: Path) -> tuple[list[str] | None, int]:
    """Parse PEP 376 RECORD (or egg-info installed-files.txt) relative to site-packages.

    Returns (relative_paths_in_site, external_ignored_count), or (None, 0) if missing.
    External paths (e.g. ../../../bin/<cli>) are ignored cleanly rather than aborting cache builds.
    """
    if not dist_entry.is_dir():
        return None, 0
    record = dist_entry / 'RECORD'
    if record.is_file():
        paths: set[str] = set()
        external = 0
        try:
            with record.open('r', encoding='utf-8', errors='replace', newline='') as stream:
                for row in csv.reader(stream):
                    if not row:
                        continue
                    raw = row[0].strip()
                    if not raw:
                        continue
                    rel = _normalize_site_rel(raw)
                    if rel is None:
                        external += 1
                        continue
                    if _is_pycache_rel(rel):
                        continue
                    paths.add(rel)
        except (OSError, csv.Error):
            return None, 0
        return sorted(paths), external
    installed = dist_entry / 'installed-files.txt'
    if installed.is_file():
        paths = set()
        external = 0
        dist_rel = dist_entry.name
        try:
            for line in installed.read_text(encoding='utf-8', errors='replace').splitlines():
                raw = line.strip()
                if not raw:
                    continue
                joined = f'{dist_rel}/{raw}' if not raw.startswith('/') else raw
                rel = _normalize_site_rel(joined)
                if rel is None:
                    external += 1
                    continue
                if _is_pycache_rel(rel):
                    continue
                paths.add(rel)
        except OSError:
            return None, 0
        return sorted(paths), external
    return None, 0


def _dist_fingerprint(entry: Path) -> str:
    if entry.is_symlink():
        return digest(['symlink', os.readlink(entry)])
    if entry.is_file():
        return file_hash(entry)
    items: list[tuple[str, str]] = []
    for base, dirs, names in os.walk(entry, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for name in sorted(names):
            if name.endswith(('.pyc', '.pyo')):
                continue
            fp = Path(base) / name
            rel = str(fp.relative_to(entry))
            if fp.is_symlink():
                items.append((rel, 'symlink:' + os.readlink(fp)))
            elif fp.is_file():
                items.append((rel, file_hash(fp)))
    return digest(items)


def _env_cache_tar_filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(tarinfo.name).parts
    if '__pycache__' in parts or tarinfo.name.endswith(('.pyc', '.pyo')):
        return None
    return tarinfo


def plugin_dep_fingerprint(nodes: Path, plugins: list[dict]) -> str:
    """Hash only dependency-relevant plugin inputs so runtime SQLite/config writes do not bust env-cache."""
    nodes = Path(nodes)
    entries = []
    for item in sorted(plugins, key=lambda x: x['path']):
        if not item.get('enabled', True):
            continue
        node = nodes / item['path']
        dep_files = {}
        if node.is_dir() and not node.is_symlink():
            for fname in ('requirements.txt', 'install.py', 'pyproject.toml', 'setup.py', 'setup.cfg'):
                fp = node / fname
                if fp.is_file() and not fp.is_symlink():
                    dep_files[fname] = file_hash(fp)
            if 'install.py' in dep_files and not item.get('commit'):
                for py in sorted(node.glob('*.py')):
                    if py.is_file() and not py.is_symlink():
                        dep_files[py.name] = file_hash(py)
        entries.append({
            'path': item['path'],
            'commit': item.get('commit') if 'install.py' in dep_files else None,
            'files': dep_files,
        })
    return digest(entries)


def compute_env_cache_key(
    comfy: Path,
    commit: str,
    gpu_tag: str,
    nodes: Path,
    plugins: list[dict],
    *,
    base_packages: tuple[str, ...],
    base_pkg_sha: str | None = None,
) -> dict:
    if not base_pkg_sha:
        dists = sorted(
            f"{(d.metadata.get('Name') or '').lower().replace('_', '-')}=={d.version}"
            for d in importlib.metadata.distributions()
            if d.metadata.get('Name')
        )
        base_pkg_sha = hashlib.sha256('\n'.join(dists).encode()).hexdigest()
    comfy_req_sha = file_hash(comfy / 'requirements.txt')
    manager_req_sha = file_hash(comfy / 'manager_requirements.txt')
    plugin_deps_sha = plugin_dep_fingerprint(nodes, plugins)
    ext_suffix = sysconfig.get_config_var('EXT_SUFFIX') or ''
    spec = {
        'schema': _ENV_CACHE_SCHEMA,
        'comfy_commit': commit,
        'python': sys.version,
        'ext_suffix': ext_suffix,
        'base_pkg_sha': base_pkg_sha,
        'base_packages': sorted(base_packages),
        'gpu_tag': gpu_tag,
        'comfy_req_sha': comfy_req_sha,
        'manager_req_sha': manager_req_sha,
        'plugin_deps_sha': plugin_deps_sha,
    }
    if opencv := _layerstyle_opencv(plugins):
        spec['layerstyle_opencv'] = opencv
    spec_sha = digest(spec)
    py_tag = f'py{sys.version_info.major}{sys.version_info.minor}'
    key = f'native-env-v{_ENV_CACHE_SCHEMA}-{commit[:12]}-{py_tag}-img{base_pkg_sha[:12]}-gpu{gpu_tag[:12]}-deps{spec_sha[:16]}'
    return {'key': key, 'spec': spec}


def site_snapshot(site: Path) -> dict:
    if not site.is_dir():
        return {'version': _ENV_CACHE_SCHEMA, 'entries': {}, 'dists': {}}
    entries: dict[str, list] = {}
    dists: dict[str, dict] = {}
    for entry in site.iterdir():
        if entry.name == '__pycache__' or entry.name.startswith('.studio-native-'):
            continue
        st = entry.lstat()
        kind = 'l' if entry.is_symlink() else ('d' if entry.is_dir() else 'f')
        entries[entry.name] = [kind, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
        if entry.name.endswith(('.dist-info', '.egg-info')):
            rec_files, ext_ignored = _read_dist_record_paths(site, entry)
            dists[entry.name] = {
                'name': _dist_name_from_entry(entry),
                'fp': _dist_fingerprint(entry),
                'files': rec_files,
                'external_ignored': ext_ignored,
            }
    return {'version': _ENV_CACHE_SCHEMA, 'entries': entries, 'dists': dists}


def _remove_entry(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def _safe_extract_env_archive(archive: Path, stage_dir: Path) -> None:
    stage_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    stage_resolved = stage_dir.resolve()
    total_bytes = 0

    def _subtree_root(rel: Path) -> Path:
        if rel.parts and rel.parts[0] in {'site', 'overlay'}:
            return (stage_resolved / rel.parts[0]).resolve()
        return stage_resolved

    def _check_no_symlink_parents(rel: Path) -> None:
        cur = stage_resolved
        for part in rel.parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise RuntimeError('Unsafe env-cache symlink parent traversal')

    def check_member(member: tarfile.TarInfo) -> None:
        nonlocal total_bytes
        rel = Path(member.name)
        if not rel.parts or rel.is_absolute() or '..' in rel.parts:
            raise RuntimeError('Unsafe env-cache member path')
        if not (member.isfile() or member.isdir() or member.issym()):
            raise RuntimeError('Unsupported env-cache member type')
        total_bytes += max(0, int(member.size or 0))
        if total_bytes > _MAX_ENV_ARCHIVE_BYTES:
            raise RuntimeError('env-cache archive exceeds maximum extracted size')
        _check_no_symlink_parents(rel)
        target_path = (stage_resolved / rel).resolve() if not member.issym() else None
        if target_path is not None and stage_resolved != target_path and stage_resolved not in target_path.parents:
            raise RuntimeError('Unsafe env-cache resolved member path')
        if member.issym():
            if os.path.isabs(member.linkname):
                raise RuntimeError('Unsafe absolute env-cache symlink target')
            boundary = _subtree_root(rel)
            link_target = (stage_resolved / rel.parent / member.linkname).resolve()
            if boundary != link_target and boundary not in link_target.parents:
                raise RuntimeError('Unsafe env-cache symlink target')
        member.uid = member.gid = 0
        if not member.issym():
            member.mode &= 0o777

    def _extract_one(tar: tarfile.TarFile, member: tarfile.TarInfo) -> None:
        check_member(member)
        _tar_kwargs = {'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}
        tar.extract(member, stage_dir, set_attrs=not member.issym(), **_tar_kwargs)

    if shutil.which('pigz'):
        proc = subprocess.Popen(['pigz', '-dc', str(archive)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert proc.stdout is not None
            with tarfile.open(fileobj=proc.stdout, mode='r|') as tar:
                for member in tar:
                    _extract_one(tar, member)
            _, err = proc.communicate(timeout=300)
            if proc.returncode != 0:
                raise RuntimeError('pigz env-cache extract failed: ' + err.decode(errors='replace')[-200:])
            return
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            raise
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            _extract_one(tar, member)


def _walk_overlay_relpaths(overlay_root: Path) -> list[str]:
    if not overlay_root.is_dir():
        return []
    rels: list[str] = []
    for base, dirs, names in os.walk(overlay_root, followlinks=False):
        dirs.sort()
        for name in sorted(names):
            fp = Path(base) / name
            rels.append(str(fp.relative_to(overlay_root)).replace('\\', '/'))
    return sorted(rels)


def _prune_empty_dirs(dirs: list[Path], stop_at: Path) -> None:
    stop_resolved = stop_at.resolve()
    for folder in sorted(set(dirs), key=lambda p: len(p.parts), reverse=True):
        try:
            if folder.is_dir() and not folder.is_symlink() and folder.resolve() != stop_resolved:
                folder.rmdir()
        except OSError:
            pass


def try_restore_env_cache(
    root: Path,
    site: Path,
    key_info: dict,
    baseline_protected: dict,
    remote: Remote,
    *,
    venv_dir: Path | None = None,
) -> bool:
    """Restore incremental site-packages cache atomically (top-level + file-level overlay); return False cleanly on miss or failure."""
    if not env_flag('NATIVE_ENV_CACHE', True) or not site.is_dir():
        return False
    if not (hasattr(remote, 'get_env_cache') and callable(getattr(remote, 'available', None)) and remote.available()):
        return False
    key = key_info['key']
    cache_dir = Path(root) / 'env-cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / f'{key}.meta.json'
    tar_path = cache_dir / f'{key}.tar.gz'
    try:
        if not remote.get_env_cache(f'{key}.meta.json', meta_path):
            return False
        meta = read(meta_path)
        if (
            not isinstance(meta, dict)
            or meta.get('schema') != _ENV_CACHE_SCHEMA
            or meta.get('key') != key
            or meta.get('spec') != key_info['spec']
            or not re.fullmatch(r'[0-9a-f]{64}', str(meta.get('archive_sha256') or ''))
        ):
            return False
        expected_sha = meta['archive_sha256']
        if not tar_path.is_file() or file_hash(tar_path) != expected_sha:
            tar_path.unlink(missing_ok=True)
            if not remote.get_env_cache(f'{key}.tar.gz', tar_path):
                return False
            if file_hash(tar_path) != expected_sha:
                tar_path.unlink(missing_ok=True)
                return False
    except Exception as exc:
        print(f'[studio-native] env-cache fetch skipped ({type(exc).__name__}); falling back to clean install', flush=True)
        return False

    stage = site.parent / f'.studio-native-env-stage-{os.getpid()}'
    rollback = site.parent / f'.studio-native-env-rollback-{os.getpid()}'
    shutil.rmtree(stage, ignore_errors=True)
    shutil.rmtree(rollback, ignore_errors=True)
    moved_top: list[str] = []
    installed_top: list[str] = []
    moved_overlay: list[str] = []
    installed_overlay: list[str] = []
    created_overlay_dirs: list[Path] = []
    try:
        _safe_extract_env_archive(tar_path, stage)
        staged_site = stage / 'site'
        staged_overlay = stage / 'overlay'
        removed = [
            str(x) for x in (meta.get('removed') or [])
            if isinstance(x, str) and '/' not in x and x not in {'', '.', '..'}
        ]
        removed_files = []
        for raw_rel in (meta.get('removed_files') or []):
            if not isinstance(raw_rel, str):
                raise RuntimeError('Invalid removed_files entry in env-cache metadata')
            norm = _normalize_site_rel(raw_rel)
            if norm is None:
                raise RuntimeError('Unsafe removed_files path in env-cache metadata')
            removed_files.append(norm)
        incoming_top = sorted(entry.name for entry in staged_site.iterdir()) if staged_site.is_dir() else []
        incoming_overlay = _walk_overlay_relpaths(staged_overlay)
        for name in set(removed) | set(incoming_top):
            if _is_protected_site_top_name(name, site):
                raise RuntimeError(f'env-cache attempted to touch protected entry: {name}')
        for rel in set(removed_files) | set(incoming_overlay):
            top = rel.split('/', 1)[0]
            if _is_protected_site_top_name(top, site):
                raise RuntimeError(f'env-cache attempted to touch protected path: {rel}')

        rb_site = rollback / 'site'
        rb_overlay = rollback / 'overlay'
        rb_site.mkdir(mode=0o700, parents=True, exist_ok=True)
        rb_overlay.mkdir(mode=0o700, parents=True, exist_ok=True)
        site_resolved = site.resolve()

        # Phase 1: top-level additions and removals
        for name in sorted(set(removed) | set(incoming_top)):
            target = site / name
            if target.exists() or target.is_symlink():
                shutil.move(str(target), str(rb_site / name))
                moved_top.append(name)
        for name in incoming_top:
            shutil.move(str(staged_site / name), str(site / name))
            installed_top.append(name)

        # Phase 2: file-level overlay and deletions inside pre-existing directories
        for rel in sorted(set(removed_files) | set(incoming_overlay)):
            target = site / rel
            if target.exists() or target.is_symlink():
                backup = rb_overlay / rel
                backup.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                shutil.move(str(target), str(backup))
                moved_overlay.append(rel)
        for rel in incoming_overlay:
            target = site / rel
            cur = site
            for part in Path(rel).parts[:-1]:
                cur = cur / part
                if cur.is_symlink():
                    raise RuntimeError(f'env-cache overlay parent is symlink: {cur}')
                if not cur.exists():
                    cur.mkdir(mode=0o755)
                    created_overlay_dirs.append(cur)
            if target.parent.resolve() != site_resolved and site_resolved not in target.parent.resolve().parents:
                raise RuntimeError(f'env-cache overlay path escaped site-packages: {rel}')
            shutil.move(str(staged_overlay / rel), str(target))
            installed_overlay.append(rel)

        importlib.invalidate_caches()
        after_protected = protect_environment(Path(root))
        if after_protected != baseline_protected:
            raise RuntimeError('env-cache altered protected PyTorch/CUDA packages')
        py_bin = sys.executable
        check_env = dict(os.environ, PYTHONNOUSERSITE='1', UV_SYSTEM_PYTHON='false')
        check_env.pop('PYTHONPATH', None)
        resolved_venv = Path(venv_dir) if venv_dir is not None else (Path(root) / 'venv')
        if (resolved_venv / 'bin' / 'python').is_file():
            py_bin = str(resolved_venv / 'bin' / 'python')
            check_env['VIRTUAL_ENV'] = str(resolved_venv)
            check_env['PIP_REQUIRE_VIRTUALENV'] = 'true'
            vbin = str(resolved_venv / 'bin')
            parts = [p for p in check_env.get('PATH', '').split(os.pathsep) if p and p != vbin]
            check_env['PATH'] = os.pathsep.join([vbin, *parts])
        pip_check_kwargs = {}
        if opencv := key_info['spec'].get('layerstyle_opencv'):
            aliases = _check_layerstyle_opencv(py_bin, check_env, opencv)
            pip_check_kwargs['opencv_aliases'] = aliases
        pip_ok, pip_detail = _run_pip_check(py_bin, check_env, resolved_venv, timeout=60, **pip_check_kwargs)
        if not pip_ok:
            raise RuntimeError('env-cache failed pip check: ' + pip_detail[:500])
        print(
            f'[studio-native] Restored native env-cache: {key} '
            f'({len(installed_top)} site entries, {len(installed_overlay)} overlay files)',
            flush=True,
        )
        return True
    except Exception as exc:
        print(f'[studio-native] env-cache restore rejected ({exc}); rolling back to clean base image', flush=True)
        for rel in reversed(installed_overlay):
            _remove_entry(site / rel)
        _prune_empty_dirs(created_overlay_dirs, site)
        for rel in reversed(moved_overlay):
            src = rollback / 'overlay' / rel
            if src.exists() or src.is_symlink():
                dst = site / rel
                dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                _remove_entry(dst)
                shutil.move(str(src), str(dst))
        for name in reversed(installed_top):
            _remove_entry(site / name)
        for name in reversed(moved_top):
            src = rollback / 'site' / name
            if src.exists() or src.is_symlink():
                _remove_entry(site / name)
                shutil.move(str(src), str(site / name))
        importlib.invalidate_caches()
        return False
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(rollback, ignore_errors=True)
        tar_path.unlink(missing_ok=True)


def _check_pth_entries(site: Path, root: Path, pth_rels: list[str]) -> bool:
    site_resolved = site.resolve()
    native_resolved = Path(root).resolve()
    for rel in pth_rels:
        pth = site / rel
        if not pth.is_file():
            continue
        for line in pth.read_text(errors='replace').splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(('#', 'import ')):
                continue
            candidate = Path(stripped)
            if candidate.is_absolute():
                resolved = candidate.resolve()
                if (
                    resolved != site_resolved
                    and site_resolved not in resolved.parents
                    and resolved != native_resolved
                    and native_resolved not in resolved.parents
                ):
                    print(f'[studio-native] Skipping env-cache build due to external .pth entry in {rel}', flush=True)
                    return False
    return True


def prepare_env_cache_plan(root: Path, site: Path, before_site: dict, key_info: dict) -> Path | None:
    if not env_flag('NATIVE_ENV_CACHE', True) or not site.is_dir():
        return None
    if not isinstance(before_site, dict) or before_site.get('version') != _ENV_CACHE_SCHEMA:
        return None
    after_site = site_snapshot(site)
    before_entries: dict[str, list] = before_site.get('entries') or {}
    after_entries: dict[str, list] = after_site.get('entries') or {}
    before_dists: dict[str, dict] = before_site.get('dists') or {}
    after_dists: dict[str, dict] = after_site.get('dists') or {}

    changed_dists = {
        dist_dir for dist_dir, info in after_dists.items()
        if before_dists.get(dist_dir, {}).get('fp') != info['fp']
    }
    removed_dists = {dist_dir for dist_dir in before_dists if dist_dir not in after_dists}

    protected_paths: set[str] = set()
    for dist_dir, info in before_dists.items():
        if _is_protected_dist_name(info.get('name', '')):
            if dist_dir in changed_dists or dist_dir in removed_dists:
                print(f'[studio-native] Skipping env-cache build: protected distribution changed ({dist_dir})', flush=True)
                return None
            protected_paths.add(dist_dir)
            for rel in (info.get('files') or ()):
                protected_paths.add(rel)

    new_top = {name for name in after_entries if name not in before_entries}
    removed_top = {name for name in before_entries if name not in after_entries}
    # Top-level regular files / symlinks (e.g. .pth, standalone .py/.so) cannot be dirtied by __pycache__.
    changed_top_files = {
        name for name, st in after_entries.items()
        if name in before_entries and st[0] != 'd' and before_entries[name] != st
    }
    added_top: set[str] = set(new_top) | set(changed_top_files)
    overlay_files: set[str] = set()
    removed_files: set[str] = set()
    external_ignored = 0

    for dist_dir in sorted(changed_dists):
        info = after_dists[dist_dir]
        if _is_protected_dist_name(info.get('name', '')):
            print(f'[studio-native] Skipping env-cache build: protected distribution added ({dist_dir})', flush=True)
            return None
        added_top.add(dist_dir)
        external_ignored += int(info.get('external_ignored') or 0)
        rec_files = info.get('files')
        if rec_files is None:
            top_level_txt = site / dist_dir / 'top_level.txt'
            if top_level_txt.is_file():
                tops = [ln.strip() for ln in top_level_txt.read_text(errors='replace').splitlines() if ln.strip()]
                if tops and all(t in new_top or (t + '.py') in new_top for t in tops):
                    continue
            print(f'[studio-native] Skipping env-cache build: changed distribution lacks RECORD ({dist_dir})', flush=True)
            return None
        for rel in rec_files:
            top = rel.split('/', 1)[0]
            if top in added_top:
                continue
            target = site / rel
            if target.is_dir() and not target.is_symlink():
                continue
            if target.exists() or target.is_symlink():
                overlay_files.add(rel)

    for dist_dir in sorted(removed_dists | (changed_dists & set(before_dists))):
        old_files = before_dists[dist_dir].get('files')
        if not old_files:
            continue
        for rel in old_files:
            top = rel.split('/', 1)[0]
            if top in removed_top or top in added_top:
                continue
            if rel in overlay_files:
                continue
            target = site / rel
            if not (target.exists() or target.is_symlink()):
                removed_files.add(rel)

    for name in added_top | removed_top:
        if _is_protected_site_top_name(name, site):
            print(f'[studio-native] Skipping env-cache build: protected top-level entry touched ({name})', flush=True)
            return None
    for rel in overlay_files | removed_files:
        top = rel.split('/', 1)[0]
        if rel in protected_paths or _is_protected_site_top_name(top, site):
            print(f'[studio-native] Skipping env-cache build: protected path touched ({rel})', flush=True)
            return None

    pth_candidates = [n for n in added_top if n.endswith('.pth')] + [r for r in overlay_files if r.endswith('.pth')]
    if not _check_pth_entries(site, root, pth_candidates):
        return None

    plan_path = Path(root) / 'env-cache-plan.json'
    atomic(plan_path, {
        'schema': _ENV_CACHE_SCHEMA,
        'key': key_info['key'],
        'spec': key_info['spec'],
        'site': str(site),
        'added': sorted(added_top),
        'removed': sorted(removed_top),
        'overlay_files': sorted(overlay_files),
        'removed_files': sorted(removed_files),
        'external_ignored': external_ignored,
    })
    print(
        f'[studio-native] Prepared env-cache plan v{_ENV_CACHE_SCHEMA}: added={len(added_top)}, '
        f'overlay_files={len(overlay_files)}, removed={len(removed_top)}, '
        f'removed_files={len(removed_files)}, external_ignored={external_ignored}',
        flush=True,
    )
    return plan_path


def upload_env_cache_from_plan(root: Path, plan_path: Path, remote: Remote | None = None) -> bool:
    """Pack and upload site-packages delta in background; .meta.json is published last for atomicity."""
    import fcntl

    root = Path(root)
    remote = remote or Remote(root)
    lock_file = root / '.env-cache-upload.lock'
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with lock_file.open('a+') as lock_stream:
        try:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        plan = read(Path(plan_path))
        if not isinstance(plan, dict) or plan.get('schema') != _ENV_CACHE_SCHEMA:
            return False
        key = plan['key']
        site = Path(plan['site'])
        added = [str(x) for x in (plan.get('added') or [])]
        removed = [str(x) for x in (plan.get('removed') or [])]
        overlay_files = [str(x) for x in (plan.get('overlay_files') or [])]
        removed_files = [str(x) for x in (plan.get('removed_files') or [])]
        cache_dir = root / 'env-cache'
        cache_dir.mkdir(parents=True, exist_ok=True)
        existing_meta = cache_dir / f'{key}.remote.meta.json'
        if remote.get_env_cache(f'{key}.meta.json', existing_meta):
            existing_meta.unlink(missing_ok=True)
            return True
        if any(not ((site / name).exists() or (site / name).is_symlink()) for name in added) or any(
            not ((site / rel).exists() or (site / rel).is_symlink()) for rel in overlay_files
        ):
            print('[studio-native] Aborting env-cache pack: site-packages changed before archive build', flush=True)
            return False
        tar_tmp = cache_dir / f'{key}.tar.gz.tmp'
        tar_final = cache_dir / f'{key}.tar.gz'
        meta_file = cache_dir / f'{key}.meta.json'
        tar_tmp.unlink(missing_ok=True)
        try:
            def _write_archive(tar: tarfile.TarFile) -> None:
                for name in added:
                    tar.add(site / name, arcname=f'site/{name}', filter=_env_cache_tar_filter)
                for rel in overlay_files:
                    if not _is_pycache_rel(rel):
                        tar.add(site / rel, arcname=f'overlay/{rel}', recursive=False)

            if shutil.which('pigz'):
                with tar_tmp.open('wb') as out_stream:
                    pigz = subprocess.Popen(['pigz', '-1', '-p', '4', '-c'], stdin=subprocess.PIPE, stdout=out_stream, stderr=subprocess.PIPE)
                    try:
                        assert pigz.stdin is not None
                        with tarfile.open(fileobj=pigz.stdin, mode='w|') as tar:
                            _write_archive(tar)
                        pigz.stdin.close()
                        pigz.stdin = None
                        _, err = pigz.communicate(timeout=600)
                        if pigz.returncode != 0:
                            raise RuntimeError('pigz pack failed: ' + err.decode(errors='replace')[-200:])
                    finally:
                        if pigz.poll() is None:
                            pigz.kill()
                            pigz.wait(timeout=5)
            else:
                with tarfile.open(tar_tmp, 'w:gz', compresslevel=1) as tar:
                    _write_archive(tar)
            tar_tmp.replace(tar_final)
            archive_sha = file_hash(tar_final)
            size = tar_final.stat().st_size
            remote.put_env_cache(tar_final, f'{key}.tar.gz', verify=False)
            atomic(meta_file, {
                'schema': _ENV_CACHE_SCHEMA,
                'key': key,
                'spec': plan['spec'],
                'archive_sha256': archive_sha,
                'size': size,
                'added_count': len(added),
                'overlay_count': len(overlay_files),
                'removed': removed,
                'removed_files': removed_files,
                'created_at': time.time(),
            })
            remote.put_env_cache(meta_file, f'{key}.meta.json', verify=True)
            remote.prune_env_cache(keep=3)
            print(
                f'[studio-native] Uploaded env-cache {key} ({size / 1024**2:.1f} MiB; '
                f'{len(added)} site entries, {len(overlay_files)} overlay files)',
                flush=True,
            )
            return True
        finally:
            tar_tmp.unlink(missing_ok=True)
            tar_final.unlink(missing_ok=True)


_ANSI_ESCAPE_RE = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
_LOG_PREFIX_RE = re.compile(
    r'^(?:\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\s+)?(?:\[(?:INFO|WARN|WARNING|ERROR|DEBUG)\]\s*)+'
)
_IMPORT_TIME_RE = re.compile(
    r'^\s*([0-9]+(?:\.[0-9]+)?)\s+seconds(?:\s+\((IMPORT FAILED)\))?:\s+(.+?)\s*$'
)
_INTERNAL_CUSTOM_NODES = frozenset({'studio_native_state.py', 'studio_native_guard', '__pycache__'})
_JS_SKIP_DIRS = frozenset({'.git', 'node_modules', '__pycache__', '.venv', 'venv', 'tests', 'test', 'examples'})


def _clean_log_line(line: str) -> str:
    stripped = _ANSI_ESCAPE_RE.sub('', line)
    return _LOG_PREFIX_RE.sub('', stripped.lstrip())


def _normalize_imported_plugin_path(raw_path: str, nodes_dir: Path) -> str | None:
    cleaned = raw_path.strip().rstrip('/\\')
    if not cleaned:
        return None
    normalized = cleaned.replace('\\', '/')
    nodes_prefix = str(nodes_dir).replace('\\', '/').rstrip('/') + '/'
    if normalized.startswith(nodes_prefix):
        rel = normalized[len(nodes_prefix):]
    elif '/custom_nodes/' in normalized:
        rel = normalized.rsplit('/custom_nodes/', 1)[1]
    else:
        rel = Path(normalized).name
    rel = rel.strip('/')
    if not rel or rel.split('/', 1)[0] in _INTERNAL_CUSTOM_NODES:
        return None
    return rel


def parse_import_times(startup_log: str, nodes_dir: str | Path) -> tuple[dict[str, float], list[str]]:
    """Extract per-plugin import times from ComfyUI startup stdout log (handles ANSI/[INFO] prefixes)."""
    nodes_path = Path(nodes_dir)
    import_times: dict[str, float] = {}
    import_failed: list[str] = []
    in_section = False
    for raw_line in startup_log.splitlines():
        cleaned = _clean_log_line(raw_line)
        stripped = cleaned.strip()
        if 'Import times for custom nodes:' in cleaned:
            in_section = True
            import_times.clear()
            import_failed.clear()
            continue
        if not in_section:
            continue
        if not stripped:
            if import_times or import_failed:
                in_section = False
            continue
        match = _IMPORT_TIME_RE.match(cleaned)
        if not match:
            if import_times or import_failed:
                in_section = False
            continue
        seconds = round(float(match.group(1)), 2)
        failed = bool(match.group(2))
        plugin_path = _normalize_imported_plugin_path(match.group(3), nodes_path)
        if not plugin_path:
            continue
        import_times[plugin_path] = seconds
        if failed and plugin_path not in import_failed:
            import_failed.append(plugin_path)
    return import_times, sorted(import_failed)


def _count_js_in_dir(directory: Path, *, limit: int = 2000) -> int:
    count = 0
    if not directory.is_dir():
        return 0
    for cur, dirs, filenames in os.walk(directory):
        dirs[:] = [d for d in dirs if d not in _JS_SKIP_DIRS and not d.startswith('.')]
        for fname in filenames:
            if fname.endswith(('.js', '.mjs')):
                count += 1
                if count >= limit:
                    return count
    return count


def _count_plugin_js_files(nodes_dir: Path, plugin_path: str, web_dirs: dict[str, str] | None = None) -> int:
    node = nodes_dir / plugin_path
    if not node.is_dir():
        return 0
    if isinstance(web_dirs, dict):
        matched_dirs: list[Path] = []
        plugin_resolved = node.resolve()
        for key, raw_dir in web_dirs.items():
            if not isinstance(raw_dir, str) or not raw_dir:
                continue
            cand = Path(raw_dir)
            if not cand.is_dir():
                continue
            try:
                cand_resolved = cand.resolve()
            except OSError:
                continue
            if key == plugin_path or key == node.name or cand_resolved == plugin_resolved or plugin_resolved in cand_resolved.parents:
                matched_dirs.append(cand_resolved)
        if matched_dirs:
            total = 0
            seen: set[Path] = set()
            for d in matched_dirs:
                if d in seen:
                    continue
                seen.add(d)
                total += _count_js_in_dir(d)
            return total
    total = 0
    for sub in ('web', 'js', 'web_version', 'frontend'):
        sub_dir = node / sub
        if sub_dir.is_dir():
            total += _count_js_in_dir(sub_dir)
    return total


def _resolve_class_plugin(cls, nodes_dir: Path, known_plugins: dict[str, str]) -> str | None:
    mod = getattr(cls, '__module__', None) or ''
    if isinstance(mod, str) and mod.startswith('custom_nodes.'):
        rest = mod[len('custom_nodes.'):]
        top = rest.split('.', 1)[0]
        if top in _INTERNAL_CUSTOM_NODES:
            return None
        if top in known_plugins:
            return known_plugins[top]
        if (top + '.py') in known_plugins:
            return known_plugins[top + '.py']
        if top:
            return top
    try:
        src = inspect.getsourcefile(cls)
    except (TypeError, OSError):
        src = None
    if src:
        try:
            rel = Path(src).resolve().relative_to(nodes_dir.resolve())
            top = rel.parts[0] if rel.parts else ''
            if top and top not in _INTERNAL_CUSTOM_NODES:
                return known_plugins.get(top, top)
        except ValueError:
            pass
    return None


def _plugin_from_python_module(mod: object, known_plugins: dict[str, str]) -> str | None:
    if not isinstance(mod, str) or not mod.startswith('custom_nodes.'):
        return None
    rest = mod[len('custom_nodes.'):]
    top = rest.split('.', 1)[0]
    if not top or top in _INTERNAL_CUSTOM_NODES:
        return None
    if top in known_plugins:
        return known_plugins[top]
    if (top + '.py') in known_plugins:
        return known_plugins[top + '.py']
    return top


def _fetch_local_object_info(url: str = 'http://127.0.0.1:8188/object_info', timeout: float = 10.0) -> dict:
    from urllib.request import urlopen

    try:
        with urlopen(url, timeout=timeout) as response:
            data = json.load(response)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def collect_plugin_telemetry(
    root: Path,
    comfy: Path,
    startup_log: str,
    *,
    node_class_mappings: dict | None = None,
    extension_web_dirs: dict | None = None,
    object_info: dict | None = None,
    gpu_reported: str | None = None,
    comfy_commit: str | None = None,
    generation: str | None = None,
) -> dict:
    """Build compact plugin startup telemetry (import times, V1+V3 node_map, JS/dependency profile)."""
    nodes_dir = Path(comfy) / 'custom_nodes'
    import_times, import_failed = parse_import_times(startup_log, nodes_dir)

    installed_paths: list[str] = []
    known_lookup: dict[str, str] = {}
    if nodes_dir.is_dir():
        for entry in sorted(nodes_dir.iterdir()):
            if entry.name in _INTERNAL_CUSTOM_NODES:
                continue
            if entry.name in {'.disabled', 'disabled'} and entry.is_dir():
                for child in sorted(entry.iterdir()):
                    rel = f'{entry.name}/{child.name}'
                    installed_paths.append(rel)
                    known_lookup[rel] = rel
                continue
            if entry.name.startswith('.'):
                continue
            if entry.is_dir() or entry.name.endswith(('.py', '.py.disabled')):
                installed_paths.append(entry.name)
                known_lookup[entry.name] = entry.name
                if entry.name.endswith('.py'):
                    known_lookup[entry.name[:-3]] = entry.name

    mappings = node_class_mappings
    web_dirs = extension_web_dirs
    if mappings is None or web_dirs is None:
        try:
            import nodes as comfy_nodes  # type: ignore[import-not-found]

            if mappings is None:
                mappings = getattr(comfy_nodes, 'NODE_CLASS_MAPPINGS', {}) or {}
            if web_dirs is None:
                web_dirs = getattr(comfy_nodes, 'EXTENSION_WEB_DIRS', {}) or {}
        except Exception:
            mappings = mappings or {}
            web_dirs = web_dirs or {}

    oi = object_info
    if oi is None and node_class_mappings is None:
        # Local loopback /object_info includes both V1 NODE_CLASS_MAPPINGS and V3 ComfyExtension nodes (e.g. zml-image).
        oi = _fetch_local_object_info()

    node_map: dict[str, str] = {}
    if isinstance(oi, dict):
        for node_type, info in oi.items():
            if not isinstance(node_type, str) or not node_type or not isinstance(info, dict):
                continue
            plugin_path = _plugin_from_python_module(info.get('python_module'), known_lookup)
            if plugin_path:
                node_map[node_type] = plugin_path

    if isinstance(mappings, dict):
        for node_type, cls in mappings.items():
            if not isinstance(node_type, str) or not node_type or node_type in node_map:
                continue
            plugin_path = _resolve_class_plugin(cls, nodes_dir, known_lookup)
            if plugin_path:
                node_map[node_type] = plugin_path

    node_counts: dict[str, int] = {}
    for plugin_path in node_map.values():
        node_counts[plugin_path] = node_counts.get(plugin_path, 0) + 1

    plugins_meta: dict[str, dict] = {}
    all_paths = sorted(set(installed_paths) | set(import_times) | set(node_counts))
    for plugin_path in all_paths:
        if plugin_path.split('/', 1)[0] in _INTERNAL_CUSTOM_NODES:
            continue
        node = nodes_dir / plugin_path
        plugins_meta[plugin_path] = {
            'node_count': node_counts.get(plugin_path, 0),
            'js_count': _count_plugin_js_files(nodes_dir, plugin_path, web_dirs if isinstance(web_dirs, dict) else None),
            'has_requirements': (node / 'requirements.txt').is_file() if node.is_dir() else False,
            'has_install_py': (node / 'install.py').is_file() if node.is_dir() else False,
        }

    commit = comfy_commit
    if not commit:
        state_doc = read(Path(root) / 'state.json', {})
        commit = state_doc.get('commit') if isinstance(state_doc, dict) else None
    if not commit:
        head_file = Path(comfy) / '.git' / 'HEAD'
        if head_file.is_file():
            commit = head_file.read_text(errors='replace').strip()

    gen = generation
    if not gen:
        for fname in ('plugins-verified.json', 'plugins-restored.json'):
            doc = read(Path(root) / fname, {})
            if isinstance(doc, dict) and doc.get('generation'):
                gen = doc['generation']
                break

    return {
        'schema': 1,
        'collected_at': time.time(),
        'gpu_reported': gpu_reported,
        'comfy_commit': commit,
        'generation': gen,
        'import_times': import_times,
        'import_failed': import_failed,
        'plugins': plugins_meta,
        'node_map': node_map,
    }


def save_plugin_telemetry(root: Path, telemetry: dict) -> str:
    root = Path(root)
    tel_digest = digest(telemetry)
    atomic(root / 'plugins-telemetry.json', telemetry)
    atomic(root / 'plugins-telemetry-digest.json', {'digest': tel_digest, 'collected_at': telemetry.get('collected_at')})
    return tel_digest


def install(server, root, manager_busy):
    """Called by the native extension. A restart captures a new immutable boot set."""
    import asyncio
    import logging

    root = Path(root)
    config = read(root / 'plugins-config.json')
    for flag_name, flag_val in ((config or {}).get('flags') or {}).items():
        if flag_name in NATIVE_FLAG_NAMES:
            os.environ.setdefault(flag_name, str(flag_val))
    persistence = Persistence(root, config['comfy'], config['user'])
    # A rejected plugin must not prevent the status endpoint/loop from loading.
    # Leave boot unset on failure: later repairs require restart before head promotion.
    boot_result: dict[str, object] = {'fingerprint': None, 'error': None}
    persistence.boot_scan_done.clear()

    def _run_boot_scan() -> None:
        t0 = time.monotonic()
        try:
            boot_result['fingerprint'] = digest(inventory(persistence.nodes))
        except Exception as exc:
            boot_result['error'] = str(exc)
            persistence.error = str(exc)
        finally:
            persistence.boot_scan_done.set()
            print(
                f'[studio-native] boot_fingerprint scan completed in {time.monotonic() - t0:.2f}s '
                f'(ok={boot_result["error"] is None})',
                flush=True,
            )

    if env_flag('NATIVE_FAST_SCAN', True):
        threading.Thread(target=_run_boot_scan, name='studio-native-boot-scan', daemon=True).start()
    else:
        _run_boot_scan()

    def healthy():
        from urllib.request import urlopen
        try:
            with urlopen('http://127.0.0.1:8188/system_stats', timeout=3) as response:
                return isinstance(json.load(response).get('system'), dict)
        except Exception:
            return False

    async def loop():
        # PromptServer starts its event loop after node imports. The startup log
        # includes earlier nodes as well as later ones, unlike extension order hooks.
        while not await asyncio.to_thread(healthy):
            await asyncio.sleep(1)
        await asyncio.to_thread(persistence.boot_scan_done.wait)
        try:
            dependency_error = read(root / 'plugin-errors.json')
            if dependency_error:
                raise RuntimeError(dependency_error['error'])
            log = Path(config['log'])
            with log.open('rb') as source:
                source.seek(config['log_offset'])
                startup = source.read().decode(errors='replace')
            failed = [line for line in startup.splitlines() if '(IMPORT FAILED)' in line or 'Cannot import ' in line]
            try:
                tel = await asyncio.to_thread(
                    collect_plugin_telemetry,
                    root,
                    Path(config['comfy']),
                    startup,
                )
                await asyncio.to_thread(save_plugin_telemetry, root, tel)
            except Exception as tel_exc:
                logging.warning('Plugin telemetry collection skipped: %s', tel_exc)
            if failed:
                raise RuntimeError('Plugin load verification failed: ' + '; '.join(failed)[-2000:])
            persistence.boot = boot_result['fingerprint']
        except Exception as exc:
            persistence.error = str(exc)
            atomic(root / 'plugin-errors.json', {'error': str(exc)})
        # Scan failures are retried by tick; startup/dependency failures stay sticky.
        load_error = persistence.error if read(root / 'plugin-errors.json') else None
        while True:
            try:
                success = await asyncio.to_thread(persistence.tick, await asyncio.to_thread(manager_busy))
                if success:
                    persistence.error = load_error
                    persistence.backup_failed = False
            except Exception as exc:
                persistence.error = str(exc)
                persistence.backup_failed = not isinstance(exc, PluginFilesChanged)
                logging.error('Plugin persistence: %s', exc)
            status_payload = await asyncio.to_thread(persistence.status, use_cache=True)
            await asyncio.to_thread(atomic, root / 'plugins-status.json', status_payload)
            await asyncio.sleep(10)

    # Comfy imports nodes before run_until_complete; create_task on that loop works.
    server.loop.create_task(loop())
    return persistence


def _main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == 'upload-env-cache':
        plan_path = Path(argv[1]).resolve()
        try:
            # Scheme D: yield CPU and wait briefly after startup so ComfyUI initial UI/model loads are never starved.
            try:
                os.nice(15)
            except OSError:
                pass
            default_delay = 0.0 if (os.getenv('PYTEST_CURRENT_TEST') or os.getenv('STUDIO_OFFLINE_TEST') == '1') else 15.0
            try:
                delay = float(os.getenv('NATIVE_ENV_CACHE_UPLOAD_DELAY_SECONDS', str(default_delay)))
            except ValueError:
                delay = default_delay
            if delay > 0:
                time.sleep(min(delay, 60.0))
            upload_env_cache_from_plan(plan_path.parent, plan_path)
            return 0
        except Exception as exc:
            print(f'[studio-native] Background env-cache upload failed: {exc}', flush=True)
            return 1
    return 2


if __name__ == '__main__':
    raise SystemExit(_main(sys.argv[1:]))
