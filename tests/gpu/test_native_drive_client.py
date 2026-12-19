"""Unit tests for Phase 1: pure-stdlib VM Google Drive API v3 client (`native_drive_client.py`)."""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
import os
import stat
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from app.gpu.native_drive_client import (
    RESUMABLE_CHUNK_GRANULARITY,
    DriveAuthError,
    DriveBoundaryError,
    DriveChecksumError,
    DriveNotFoundError,
    DriveSecurityError,
    DriveValidationError,
    NativeDriveClient,
    align_chunk_size,
    build_output_app_properties,
    conflict_relpath,
    is_allowed_google_url,
    redact_sensitive_text,
    validate_app_properties,
    validate_google_url,
    write_drive_auth_file,
)

from tests.gpu.mock_drive_v3 import MockDriveV3

CLIENT_MODULE_PATH = Path(__file__).resolve().parents[2] / "api" / "app" / "gpu" / "native_drive_client.py"


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_client(
    mock_drive: MockDriveV3,
    owner_folder_id: str,
    *,
    subdir: str = "native-comfy",
    auth_path: Path | None = None,
    access_token: str = "mock-access-token-1",
    expires_at: float | None = None,
    clock: _FakeClock | None = None,
    sleeps: list[float] | None = None,
    max_retries: int = 4,
    use_httpx: bool = False,
    httpx_client=None,
) -> NativeDriveClient:
    clk = clock or _FakeClock()
    sleep_log = sleeps if sleeps is not None else []
    exp = (clk.now + 3600.0) if expires_at is None else expires_at
    return NativeDriveClient(
        client_id=mock_drive.client_id,
        client_secret=mock_drive.client_secret,
        refresh_token=mock_drive.refresh_token,
        owner_folder_id=owner_folder_id,
        native_drive_subdir=subdir,
        access_token=access_token,
        expires_at=exp,
        lease_id="lease-test-001",
        auth_path=auth_path,
        clock=clk,
        sleeper=lambda s: sleep_log.append(s),
        rng=lambda: 0.5,
        max_retries=max_retries,
        use_httpx=use_httpx,
        httpx_client=httpx_client,
    )


# ---------------------------------------------------------------------------
# 1. Pure stdlib verification
# ---------------------------------------------------------------------------


def test_pure_stdlib_top_level_imports():
    """Module-level imports in native_drive_client.py must be 100% Python stdlib."""
    tree = ast.parse(CLIENT_MODULE_PATH.read_text(encoding="utf-8"))
    top_level_modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_modules.add(node.module.split(".")[0])
    non_stdlib = top_level_modules - set(sys.stdlib_module_names)
    assert not non_stdlib, f"Non-stdlib top-level imports found: {sorted(non_stdlib)}"


def test_standalone_import_without_site_packages():
    """native_drive_client.py must import cleanly with `python -S` (no site-packages, no app package)."""
    script = (
        f"import importlib.util; "
        f"spec = importlib.util.spec_from_file_location('native_drive_client', {str(CLIENT_MODULE_PATH)!r}); "
        f"mod = importlib.util.module_from_spec(spec); "
        f"import sys; sys.modules['native_drive_client'] = mod; "
        f"spec.loader.exec_module(mod); "
        f"assert hasattr(mod, 'NativeDriveClient')"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Standalone -S import failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. OAuth auth file, proactive renewal, 401 retry & thread safety
# ---------------------------------------------------------------------------


def test_auth_file_permissions_and_from_auth_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3(enforce_auth=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    clk = _FakeClock()

    auth_file = tmp_path / "drive-auth.json"
    write_drive_auth_file(
        auth_file,
        {
            "client_id": mock_drive.client_id,
            "client_secret": mock_drive.client_secret,
            "refresh_token": mock_drive.refresh_token,
            "access_token": "stale-token",
            "expires_at": clk.now + 30.0,  # within 120s refresh margin -> triggers proactive refresh
            "owner_folder_id": ids["owner"],
            "native_drive_subdir": "native-comfy",
            "lease_id": "lease-abc",
        },
    )

    mode = stat.S_IMODE(os.stat(auth_file).st_mode)
    assert mode == 0o600
    assert NativeDriveClient.is_auth_file_valid(auth_file) is True

    client = NativeDriveClient.from_auth_file(auth_file, clock=clk, sleeper=lambda _: None)
    token = client.get_access_token()
    assert token == "mock-access-token-2"

    # Updated token persisted atomically with 0600 permissions
    persisted = json.loads(auth_file.read_text(encoding="utf-8"))
    assert persisted["access_token"] == "mock-access-token-2"
    assert persisted["expires_at"] == pytest.approx(clk.now + 3600.0)
    assert stat.S_IMODE(os.stat(auth_file).st_mode) == 0o600


def test_401_triggers_force_refresh_and_retries_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3(enforce_auth=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    # Invalidate initial access token server-side while client still thinks it's valid
    mock_drive.expire_access_tokens()

    gen = client.generate_ids(3)
    assert len(gen) == 3

    oauth_calls = [r for r in mock_drive.request_log if r["path"] == "/token"]
    assert len(oauth_calls) == 1
    assert oauth_calls[0]["status"] == 200

    # Also verify 401 refresh during streaming download (even when max_retries=1)
    fid = mock_drive.put_file("sample.txt", ids["user"], b"hello-401-download")
    mock_drive.expire_access_tokens()
    client_one_retry = _make_client(mock_drive, ids["owner"], max_retries=1)
    dest = tmp_path / "sample.txt"
    res = client_one_retry.download_file(fid, dest)
    assert dest.read_bytes() == b"hello-401-download"
    assert res["md5"] == hashlib.md5(b"hello-401-download").hexdigest()


def test_concurrent_401_stampede_refreshes_once(monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3(enforce_auth=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])
    mock_drive.expire_access_tokens()

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: client.generate_ids(1), range(8)))

    assert all(len(r) == 1 for r in results)
    oauth_calls = [r for r in mock_drive.request_log if r["path"] == "/token"]
    assert len(oauth_calls) == 1


def test_invalid_refresh_token_raises_redacted_auth_error(monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3(enforce_auth=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = NativeDriveClient(
        client_id=mock_drive.client_id,
        client_secret="super-secret-xyz",
        refresh_token="1//bad-refresh-secret-token",
        owner_folder_id=ids["owner"],
        access_token="expired-access-token",
        expires_at=0.0,
        sleeper=lambda _: None,
    )
    with pytest.raises(DriveAuthError) as exc_info:
        client.generate_ids(1)
    msg = str(exc_info.value)
    assert "super-secret-xyz" not in msg
    assert "bad-refresh-secret-token" not in msg


# ---------------------------------------------------------------------------
# 3. Google Domain Whitelist & Path Security
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.googleapis.com/drive/v3/files", True),
        ("https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable", True),
        ("https://oauth2.googleapis.com/token", True),
        ("https://doc-00-00-docs.googleusercontent.com/docs/securesc/abc", True),
        ("https://lh3.googleusercontent.com/d/123", True),
        ("http://www.googleapis.com/drive/v3/files", False),
        ("https://evil.example.com/drive/v3/files", False),
        ("https://www.googleapis.com.evil.com/drive/v3/files", False),
        ("https://googleusercontent.com/abc", False),
        ("https://user:pass@www.googleapis.com/drive/v3/files", False),
        ("https://www.googleapis.com:8443/drive/v3/files", False),
        ("https://evil-googleapis.com/token", False),
    ],
)
def test_google_domain_whitelist(url: str, expected: bool):
    assert is_allowed_google_url(url) is expected
    if not expected:
        with pytest.raises(DriveSecurityError):
            validate_google_url(url)


def test_probe_rejects_non_google_session_uri(monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])
    with pytest.raises(DriveSecurityError):
        client.probe_resumable_session("https://attacker.invalid/upload?upload_id=abc", 1024)


def test_path_traversal_and_reserved_subdir_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    f = tmp_path / "x.png"
    f.write_bytes(b"img")

    for bad in ("../models/evil.safetensors", "/etc/passwd", "output/../../secret", "a\x00b"):
        with pytest.raises(DriveSecurityError):
            client.upload_new_immutable(bad, f)

    for reserved in ("models", "datasets", "training-runs"):
        with pytest.raises(DriveValidationError):
            _make_client(mock_drive, ids["owner"], subdir=reserved)


# ---------------------------------------------------------------------------
# 4. Retry / Backoff on 429 & 5xx
# ---------------------------------------------------------------------------


def test_429_and_503_retry_with_backoff_and_retry_after(monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    sleeps: list[float] = []
    client = _make_client(mock_drive, ids["owner"], sleeps=sleeps)

    mock_drive.inject_error("/drive/v3/files/generateIds", 429, headers={"Retry-After": "3"})
    mock_drive.inject_error("/drive/v3/files/generateIds", 503)

    generated = client.generate_ids(2)
    assert len(generated) == 2
    assert sleeps[0] == pytest.approx(3.0)
    assert sleeps[1] > 0.0


# ---------------------------------------------------------------------------
# 5. Directory Tree Cache & Concurrent Folder Creation
# ---------------------------------------------------------------------------


def test_concurrent_ensure_folder_creates_no_duplicates(monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        folder_ids = list(pool.map(lambda _: client.ensure_folder("output/2026/batch_alpha"), range(12)))

    assert len(set(folder_ids)) == 1
    out_children = [c for c in mock_drive.children(ids["output"]) if c["name"] == "2026"]
    assert len(out_children) == 1
    batch_children = [c for c in mock_drive.children(out_children[0]["id"]) if c["name"] == "batch_alpha"]
    assert len(batch_children) == 1

    # Subsequent calls hit in-memory cache with zero Drive requests
    before = len(mock_drive.request_log)
    assert client.ensure_folder("output/2026/batch_alpha") == folder_ids[0]
    assert len(mock_drive.request_log) == before


# ---------------------------------------------------------------------------
# 6. Official Resumable Upload (256 KiB alignment, 308/Range resume, 410 recovery)
# ---------------------------------------------------------------------------


def test_resumable_chunk_alignment_and_multichunk_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3(strict_chunk_alignment=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    assert align_chunk_size(100) == RESUMABLE_CHUNK_GRANULARITY
    assert align_chunk_size(300_000) == RESUMABLE_CHUNK_GRANULARITY
    assert align_chunk_size(600_000) == 2 * RESUMABLE_CHUNK_GRANULARITY

    # 700 KiB payload with unaligned requested chunk_size=300_000 -> auto-aligned to 256 KiB -> 3 chunks
    payload = os.urandom(700 * 1024)
    src = tmp_path / "video.mp4"
    src.write_bytes(payload)

    sessions_seen: list[str] = []
    offsets_seen: list[int] = []
    pregen_id = client.generate_ids(1)[0]

    meta = client.upload_new_immutable(
        "output/video.mp4",
        src,
        pregen_id=pregen_id,
        chunk_size=300_000,
        on_session_created=sessions_seen.append,
        on_chunk_confirmed=offsets_seen.append,
    )

    assert meta["id"] == pregen_id
    assert len(sessions_seen) == 1
    assert offsets_seen == [262_144, 524_288, len(payload)]
    assert mock_drive.get_bytes(pregen_id) == payload


def test_resumable_308_range_resume_after_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Simulate a crash after chunk 1, then resume using persisted session_uri via 308/Range probe."""
    mock_drive = MockDriveV3(strict_chunk_alignment=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    payload = b"A" * (256 * 1024) + b"B" * (256 * 1024) + b"C" * (100 * 1024)
    src = tmp_path / "render.mp4"
    src.write_bytes(payload)

    pregen_id = client.generate_ids(1)[0]
    parent_id = client.ensure_folder("output")

    # Manually initiate a resumable session and upload only chunk 1 (256 KiB) to simulate pre-crash state
    init_resp = mock_drive.dispatch(
        "POST",
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"id": pregen_id, "name": "render.mp4", "parents": [parent_id]}).encode(),
    )
    session_uri = init_resp.headers["Location"]
    put_chunk1 = mock_drive.dispatch(
        "PUT",
        session_uri,
        headers={
            "Content-Type": "video/mp4",
            "Content-Range": f"bytes 0-{256*1024 - 1}/{len(payload)}",
        },
        body=payload[: 256 * 1024],
    )
    assert put_chunk1.status_code == 308

    # Now resume with NativeDriveClient using persisted pregen_id + session_uri
    offsets: list[int] = []
    meta = client.upload_new_immutable(
        "output/render.mp4",
        src,
        pregen_id=pregen_id,
        session_uri=session_uri,
        chunk_size=RESUMABLE_CHUNK_GRANULARITY,
        on_chunk_confirmed=offsets.append,
    )

    assert meta["id"] == pregen_id
    # Probe confirmed 262144, then uploaded chunk 2 (524288) and chunk 3 (len(payload))
    assert offsets == [262_144, 524_288, len(payload)]
    assert mock_drive.get_bytes(pregen_id) == payload
    # Only 1 file exists in output/
    assert len(mock_drive.children(ids["output"])) == 1


def test_resumable_410_expired_session_restarts_with_same_pregen_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3(strict_chunk_alignment=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    payload = b"X" * (300 * 1024)
    src = tmp_path / "img.png"
    src.write_bytes(payload)
    pregen_id = client.generate_ids(1)[0]
    parent_id = client.ensure_folder("output")

    # Create a session and expire it before resume
    init_resp = mock_drive.dispatch(
        "POST",
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
        body=json.dumps({"id": pregen_id, "name": "img.png", "parents": [parent_id]}).encode(),
    )
    expired_uri = init_resp.headers["Location"]
    upload_id = expired_uri.split("upload_id=")[1]
    mock_drive.expire_upload_session(upload_id)

    new_sessions: list[str] = []
    meta = client.upload_new_immutable(
        "output/img.png",
        src,
        pregen_id=pregen_id,
        session_uri=expired_uri,
        chunk_size=RESUMABLE_CHUNK_GRANULARITY,
        on_session_created=new_sessions.append,
    )

    assert meta["id"] == pregen_id
    assert len(new_sessions) == 1
    assert new_sessions[0] != expired_uri
    assert mock_drive.get_bytes(pregen_id) == payload
    assert len(mock_drive.children(ids["output"])) == 1


def test_resumable_probe_200_and_pregen_id_crash_idempotency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """If upload already landed before crash, retrying with same pregen_id creates NO duplicate."""
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    payload = b"finalized-image-bytes"
    src = tmp_path / "ComfyUI_00001_.png"
    src.write_bytes(payload)
    pregen_id = client.generate_ids(1)[0]

    sessions: list[str] = []
    first = client.upload_new_immutable(
        "output/ComfyUI_00001_.png",
        src,
        pregen_id=pregen_id,
        on_session_created=sessions.append,
    )
    assert first["id"] == pregen_id

    # Retry with same pregen_id (simulating crash right after commit, before SQLite marked completed)
    req_before = len(mock_drive.request_log)
    second = client.upload_new_immutable(
        "output/ComfyUI_00001_.png",
        src,
        pregen_id=pregen_id,
        session_uri=sessions[0],
    )
    assert second["id"] == pregen_id
    assert len(mock_drive.children(ids["output"])) == 1
    # Only metadata GET was needed; zero POST/PUT upload calls
    new_reqs = mock_drive.request_log[req_before:]
    assert all(r["method"] == "GET" for r in new_reqs)

    # Probe directly on the completed session also returns status="completed"
    probe = client.probe_resumable_session(sessions[0], len(payload))
    assert probe.status == "completed"
    assert probe.file_meta is not None and probe.file_meta["id"] == pregen_id


def test_resumable_empty_file_and_transient_503_during_chunk_put(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3(strict_chunk_alignment=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    # Empty file (0 bytes)
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    meta_empty = client.upload_new_immutable("user/empty.txt", empty)
    assert int(meta_empty["size"]) == 0
    assert mock_drive.get_bytes(meta_empty["id"]) == b""

    # Transient 503 during chunk PUT triggers 308 probe and succeeds
    big = tmp_path / "big.bin"
    raw = b"Z" * (400 * 1024)
    big.write_bytes(raw)
    mock_drive.inject_error("/upload/drive/v3/files", 503, method="PUT")
    meta_big = client.upload_new_immutable(
        "output/big.bin",
        big,
        chunk_size=RESUMABLE_CHUNK_GRANULARITY,
    )
    assert mock_drive.get_bytes(meta_big["id"]) == raw


# ---------------------------------------------------------------------------
# 7. Output Immutability (Same Name Never Overwrites or Trashes) & appProperties
# ---------------------------------------------------------------------------


def test_output_same_name_never_overwrites_or_trashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    f1 = tmp_path / "v1.png"
    f2 = tmp_path / "v2.png"
    f1.write_bytes(b"PNG-GENERATION-ONE")
    f2.write_bytes(b"PNG-GENERATION-TWO")

    props1 = build_output_app_properties("lease-1", "output/ComfyUI_00001_.png", prompt_id="p-1", uploaded_at=1000)
    props2 = build_output_app_properties("lease-2", "output/ComfyUI_00001_.png", prompt_id="p-2", uploaded_at=2000)

    r1 = client.upload_new_immutable("output/ComfyUI_00001_.png", f1, app_props=props1)
    r2 = client.upload_new_immutable("output/ComfyUI_00001_.png", f2, app_props=props2)

    assert r1["id"] != r2["id"]
    assert r1["name"] == "ComfyUI_00001_.png"
    assert r2["name"] == "ComfyUI_00001_.png"
    assert mock_drive.get_bytes(r1["id"]) == b"PNG-GENERATION-ONE"
    assert mock_drive.get_bytes(r2["id"]) == b"PNG-GENERATION-TWO"
    assert mock_drive.trashed_calls == []
    assert mock_drive.deleted_calls == []
    assert len(mock_drive.children(ids["output"])) == 2
    assert mock_drive.files[r1["id"]]["appProperties"]["st_p"] == "p-1"
    assert mock_drive.files[r2["id"]]["appProperties"]["st_p"] == "p-2"


def test_app_properties_124_utf8_byte_limit():
    # Multi-byte UTF-8 Chinese string exceeding 124 bytes must fail client-side validation
    with pytest.raises(DriveValidationError):
        validate_app_properties({"st_path": "这是一个非常非常长的中文工作流输出路径名字" * 3})

    # build_output_app_properties handles long Chinese paths safely via SHA-256 short hash
    props = build_output_app_properties(
        "lease-" + "x" * 80,
        "output/子目录/" + "中文作品名" * 20 + ".png",
        prompt_id="prompt-12345",
    )
    for k, v in props.items():
        assert len(k.encode("utf-8")) + len(v.encode("utf-8")) <= 124


# ---------------------------------------------------------------------------
# 8. upsert_by_file_id: In-Place PATCH, Dedup & Conflict Copy
# ---------------------------------------------------------------------------


def test_upsert_by_file_id_patches_in_place_and_skips_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    wf = tmp_path / "flow.json"
    wf.write_text('{"version": 1}', encoding="utf-8")

    # Initial create (no expected_file_id)
    r1 = client.upsert_by_file_id("user/default/workflows/flow.json", wf)
    assert r1["_action"] == "created"
    assert r1["_conflict"] is False
    fid = r1["id"]
    md5_v1 = r1["md5Checksum"]

    # Unchanged re-upsert skips upload
    req_before = len(mock_drive.request_log)
    r_same = client.upsert_by_file_id(
        "user/default/workflows/flow.json",
        wf,
        expected_file_id=fid,
        expected_md5=md5_v1,
    )
    assert r_same["id"] == fid
    assert r_same["_action"] == "unchanged"
    assert all(r["method"] == "GET" for r in mock_drive.request_log[req_before:])

    # Edit locally and upsert with matching expected_md5 -> PATCH in-place (same file_id)
    wf.write_text('{"version": 2}', encoding="utf-8")
    r2 = client.upsert_by_file_id(
        "user/default/workflows/flow.json",
        wf,
        expected_file_id=fid,
        expected_md5=md5_v1,
    )
    assert r2["id"] == fid
    assert r2["_action"] == "updated"
    assert r2["_conflict"] is False
    assert mock_drive.get_bytes(fid) == b'{"version": 2}'
    assert len(mock_drive.children(ids["workflows"])) == 1

    # Upsert without expected_file_id finds unique remote file and PATCHes it (no duplicate)
    wf.write_text('{"version": 3}', encoding="utf-8")
    r3 = client.upsert_by_file_id("user/default/workflows/flow.json", wf)
    assert r3["id"] == fid
    assert r3["_action"] == "updated"
    assert mock_drive.get_bytes(fid) == b'{"version": 3}'
    assert len(mock_drive.children(ids["workflows"])) == 1


def test_upsert_by_file_id_remote_drift_creates_conflict_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    # Seed initial remote file (v1)
    v1_bytes = b'{"step": "v1"}'
    fid = mock_drive.put_file("scene.json", ids["workflows"], v1_bytes, mime="application/json")
    v1_md5 = hashlib.md5(v1_bytes).hexdigest()

    # Simulate someone editing the file directly in Google Drive web UI (v2_remote)
    v2_remote = b'{"step": "v2-edited-in-drive-web"}'
    mock_drive.content[fid] = v2_remote
    mock_drive.files[fid]["md5Checksum"] = hashlib.md5(v2_remote).hexdigest()
    mock_drive.files[fid]["size"] = str(len(v2_remote))

    # Local VM saves its own edit (v2_local) with stale baseline expected_md5 = v1_md5
    local_wf = tmp_path / "scene.json"
    v2_local = b'{"step": "v2-edited-on-vm"}'
    local_wf.write_bytes(v2_local)

    res = client.upsert_by_file_id(
        "user/default/workflows/scene.json",
        local_wf,
        expected_file_id=fid,
        expected_md5=v1_md5,
        conflict_timestamp="20261212T220000Z",
    )

    assert res["_conflict"] is True
    assert res["_action"] == "conflict_copy"
    assert res["id"] != fid
    assert res["name"] == "scene.conflict-20261212T220000Z.json"
    assert res["_conflict_relpath"] == "user/default/workflows/scene.conflict-20261212T220000Z.json"
    # Remote original untouched; local version safely saved in conflict copy
    assert mock_drive.get_bytes(fid) == v2_remote
    assert mock_drive.get_bytes(res["id"]) == v2_local
    assert len(mock_drive.children(ids["workflows"])) == 2


def test_conflict_relpath_formatting():
    assert conflict_relpath("user/default/workflows/a.json", "20261212T000000Z") == (
        "user/default/workflows/a.conflict-20261212T000000Z.json"
    )
    assert conflict_relpath("user/README", "12345") == "user/README.conflict-12345"


# ---------------------------------------------------------------------------
# 9. upload_archive: MD5 Dedup & Resumable Chunking
# ---------------------------------------------------------------------------


def test_upload_archive_skips_matching_md5_and_updates_when_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3(strict_chunk_alignment=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    arc = tmp_path / "pkg.tar.gz"
    raw_v1 = b"GZIP-ARCHIVE-BYTES-" * 20_000
    arc.write_bytes(raw_v1)

    r1 = client.upload_archive("plugins/objects/abc123.tar.gz", arc, chunk_mb=1)
    assert r1["_skipped"] is False
    assert r1["_action"] == "created"
    assert mock_drive.get_bytes(r1["id"]) == raw_v1

    # Second upload with identical content skips without any upload call
    req_before = len(mock_drive.request_log)
    r2 = client.upload_archive("plugins/objects/abc123.tar.gz", arc, chunk_mb=1)
    assert r2["_skipped"] is True
    assert r2["id"] == r1["id"]
    assert all(r["method"] == "GET" for r in mock_drive.request_log[req_before:])

    # Changed bytes update in-place without creating duplicate archive
    raw_v2 = b"UPDATED-ARCHIVE-" * 20_000
    arc.write_bytes(raw_v2)
    r3 = client.upload_archive("plugins/objects/abc123.tar.gz", arc, chunk_mb=1)
    assert r3["_skipped"] is False
    assert r3["_action"] == "updated"
    assert r3["id"] == r1["id"]
    assert mock_drive.get_bytes(r1["id"]) == raw_v2
    assert len(mock_drive.children(ids["objects"])) == 1


# ---------------------------------------------------------------------------
# 10. MD5 Checksum Enforcement (Upload & Download) + httpx Optional Download
# ---------------------------------------------------------------------------


def test_upload_md5_mismatch_raises_checksum_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    src = tmp_path / "corrupt.png"
    src.write_bytes(b"real-png-data")

    mock_drive.corrupt_next_upload_md5(1)
    with pytest.raises(DriveChecksumError):
        client.upload_new_immutable("output/corrupt.png", src)

    mock_drive.corrupt_next_upload_md5(1)
    with pytest.raises(DriveChecksumError):
        client.upload_archive("env-cache/native-env-v4-x.tar.gz", src, chunk_mb=1)


def test_download_md5_verification_atomic_and_httpx_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3(enforce_auth=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    raw = b"binary-plugin-object-" * 1024
    good_md5 = hashlib.md5(raw).hexdigest()
    fid = mock_drive.put_file("obj.tar.gz", ids["objects"], raw)

    # Wrong expected_md5 must fail and NOT leave target or temp files behind
    bad_target = tmp_path / "bad.tar.gz"
    with pytest.raises(DriveChecksumError):
        client.download_file(fid, bad_target, expected_md5="f" * 32)
    assert not bad_target.exists()
    assert list(tmp_path.glob(".drive-dl-*")) == []

    # Valid download via download_relpath
    ok_target = tmp_path / "nested" / "obj.tar.gz"
    res = client.download_relpath("plugins/objects/obj.tar.gz", ok_target)
    assert res is not None
    assert ok_target.read_bytes() == raw
    assert res["md5"] == good_md5

    # Missing relpath returns None
    assert client.download_relpath("plugins/objects/does-not-exist.tar.gz", tmp_path / "x") is None

    # Optional httpx streaming path with MockDriveV3.httpx_client()
    httpx_cli = mock_drive.httpx_client()
    try:
        client_httpx = _make_client(
            mock_drive,
            ids["owner"],
            use_httpx=True,
            httpx_client=httpx_cli,
        )
        httpx_target = tmp_path / "httpx_obj.tar.gz"
        res_hx = client_httpx.download_file(fid, httpx_target, expected_md5=good_md5, expected_size=len(raw))
        assert httpx_target.read_bytes() == raw
        assert res_hx["md5"] == good_md5
    finally:
        httpx_cli.close()


# ---------------------------------------------------------------------------
# 11. Controlled Soft-Trash & Canary Boundary Guard
# ---------------------------------------------------------------------------


def test_trash_by_file_id_enforces_subdir_boundary_and_never_hard_deletes(monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    prod_ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy")
    canary_ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")

    prod_file = mock_drive.put_file("keep.json", prod_ids["warmup"], b"{}")
    model_file = mock_drive.put_file("ckpt.safetensors", prod_ids["models"], b"weights")
    canary_file = mock_drive.put_file("old.json", canary_ids["warmup"], b"{}")

    canary_client = _make_client(mock_drive, canary_ids["owner"], subdir="native-comfy-canary")

    # Cannot trash production native-comfy file from Canary client
    with pytest.raises(DriveBoundaryError):
        canary_client.trash_by_file_id(prod_file)

    # Cannot trash models/ file from Canary client
    with pytest.raises(DriveBoundaryError):
        canary_client.trash_by_file_id(model_file)

    # Nonexistent ID raises DriveNotFoundError
    with pytest.raises(DriveNotFoundError):
        canary_client.trash_by_file_id("nonexistent-file-id")

    # Trashing file inside native-comfy-canary succeeds via PATCH trashed=true (never DELETE)
    trashed = canary_client.trash_by_file_id(canary_file)
    assert trashed["trashed"] is True
    assert canary_file in mock_drive.trashed_calls
    assert mock_drive.deleted_calls == []
    assert mock_drive.files[prod_file]["trashed"] is False
    assert mock_drive.files[model_file]["trashed"] is False


# ---------------------------------------------------------------------------
# 12. Recursive Listing & Credential Redaction
# ---------------------------------------------------------------------------


def test_list_folder_recursive_annotates_relpath(monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    mock_drive.put_file("a.json", ids["workflows"], b"{}")
    mock_drive.put_file("comfy.settings.json", ids["user"], b"{}")

    client = _make_client(mock_drive, ids["owner"])
    items = client.list_folder("user", recursive=True)
    rels = {item["relpath"] for item in items}
    assert rels == {"user/comfy.settings.json", "user/default/workflows/a.json"}


def test_credential_redaction_in_repr_and_errors(monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3(
        client_secret="sec-very-sensitive-999",
        refresh_token="1//ref-very-sensitive-888",
        initial_access_token="ya29.acc-very-sensitive-777",
    )
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(
        mock_drive,
        ids["owner"],
        access_token="ya29.acc-very-sensitive-777",
    )

    rep = repr(client)
    assert "sec-very-sensitive-999" not in rep
    assert "ref-very-sensitive-888" not in rep
    assert "acc-very-sensitive-777" not in rep

    # Inject a 400 error whose body echoes back secrets & upload_id
    mock_drive.inject_error(
        "/drive/v3/files/generateIds",
        400,
        body={
            "error": (
                "Authorization: Bearer ya29.acc-very-sensitive-777 "
                "client_secret=sec-very-sensitive-999 "
                "refresh_token=1//ref-very-sensitive-888 "
                "https://www.googleapis.com/upload/drive/v3/files?upload_id=secret-session-42"
            )
        },
    )
    with pytest.raises(Exception) as exc_info:
        client.generate_ids(1)
    msg = str(exc_info.value)
    for leaked in ("sec-very-sensitive-999", "ref-very-sensitive-888", "acc-very-sensitive-777", "secret-session-42"):
        assert leaked not in msg

    # Direct helper check
    cleaned = redact_sensitive_text(
        'Bearer abc123 {"access_token":"tok1","client_secret":"s1"} upload_id=u99',
        extra_secrets=["custom-secret-val"],
    )
    assert "abc123" not in cleaned
    assert "tok1" not in cleaned
    assert "s1" not in cleaned
    assert "u99" not in cleaned


# ---------------------------------------------------------------------------
# 13. Additional Resilience Edge Cases (mid-upload 401/410, pagination, redirects)
# ---------------------------------------------------------------------------


def test_mid_upload_401_and_410_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3(enforce_auth=True, strict_chunk_alignment=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    payload = b"M" * (256 * 1024) + b"N" * (256 * 1024) + b"O" * (64 * 1024)
    src = tmp_path / "mid.bin"
    src.write_bytes(payload)

    # 1) 401 token expiry mid-upload right after chunk 1
    expired_once = {"done": False}

    def on_chunk_401(off: int) -> None:
        if off == 256 * 1024 and not expired_once["done"]:
            expired_once["done"] = True
            mock_drive.expire_access_tokens()

    m1 = client.upload_new_immutable(
        "output/mid_401.bin",
        src,
        chunk_size=RESUMABLE_CHUNK_GRANULARITY,
        on_chunk_confirmed=on_chunk_401,
    )
    assert mock_drive.get_bytes(m1["id"]) == payload
    assert expired_once["done"] is True

    # 2) 410 session expiry mid-upload right after chunk 1 -> restarts with SAME pregen_id
    pregen_id = client.generate_ids(1)[0]
    sessions: list[str] = []
    expired_session = {"done": False}

    def on_chunk_410(off: int) -> None:
        if off == 256 * 1024 and not expired_session["done"] and sessions:
            expired_session["done"] = True
            upload_id = sessions[-1].split("upload_id=")[1]
            mock_drive.expire_upload_session(upload_id)

    m2 = client.upload_new_immutable(
        "output/mid_410.bin",
        src,
        pregen_id=pregen_id,
        chunk_size=RESUMABLE_CHUNK_GRANULARITY,
        on_session_created=sessions.append,
        on_chunk_confirmed=on_chunk_410,
    )
    assert m2["id"] == pregen_id
    assert len(sessions) == 2
    assert mock_drive.get_bytes(pregen_id) == payload
    assert len([c for c in mock_drive.children(ids["output"]) if c["name"] == "mid_410.bin"]) == 1


def test_pregen_id_mismatch_and_trashed_expected_file_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    # Pre-existing file with same pregen_id but different content must raise DriveChecksumError
    pregen_id = client.generate_ids(1)[0]
    mock_drive.put_file("x.png", ids["output"], b"existing-different-content", file_id=pregen_id)
    src = tmp_path / "x.png"
    src.write_bytes(b"new-content")
    with pytest.raises(DriveChecksumError):
        client.upload_new_immutable("output/x.png", src, pregen_id=pregen_id)

    # upsert_by_file_id skips trashed expected_file_id and creates a fresh file
    trashed_id = mock_drive.put_file("w.json", ids["warmup"], b'{"old":1}', trashed=True)
    wf = tmp_path / "w.json"
    wf.write_text('{"new":2}', encoding="utf-8")
    res = client.upsert_by_file_id("warmup/w.json", wf, expected_file_id=trashed_id)
    assert res["id"] != trashed_id
    assert res["_action"] == "created"
    assert mock_drive.get_bytes(res["id"]) == b'{"new":2}'


def test_list_children_pagination_and_download_bytes(monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    created_ids = [mock_drive.put_file(f"f{i}.txt", ids["input"], f"body-{i}".encode()) for i in range(5)]
    listed = client.list_children(ids["input"], page_size=2)
    assert {item["id"] for item in listed} == set(created_ids)

    raw = client.download_bytes(created_ids[0], expected_md5=hashlib.md5(b"body-0").hexdigest())
    assert raw == b"body-0"
    with pytest.raises(DriveChecksumError):
        client.download_bytes(created_ids[0], expected_md5="0" * 32)


def test_redirect_handler_blocks_non_google_and_strips_auth_cross_subdomain():
    from app.gpu.native_drive_client import _GoogleOnlyRedirectHandler

    handler = _GoogleOnlyRedirectHandler()
    orig_req = urllib.request.Request(
        "https://www.googleapis.com/drive/v3/files/abc?alt=media",
        headers={"Authorization": "Bearer secret-token-123"},
    )

    # Redirect to non-Google host must be blocked
    with pytest.raises(DriveSecurityError):
        handler.redirect_request(orig_req, None, 302, "Found", {}, "https://evil.example.com/steal")

    # Redirect to googleusercontent.com is allowed, and Authorization header is stripped
    redir_req = handler.redirect_request(
        orig_req,
        None,
        302,
        "Found",
        {},
        "https://doc-00-00-docs.googleusercontent.com/docs/securesc/signed",
    )
    assert redir_req is not None
    assert all(k.lower() != "authorization" for k in redir_req.headers)
    assert all(k.lower() != "authorization" for k in redir_req.unredirected_hdrs)


def test_upsert_by_file_id_patches_landed_pregen_id_when_local_file_edited_before_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """If pregen_id already landed v1 on Drive and local mutable file changed to v2 before retry, PATCH in-place."""
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    client = _make_client(mock_drive, ids["owner"])

    pregen_id = client.generate_ids(1)[0]
    wf = tmp_path / "rapid_edit.json"
    v1_bytes = b'{"rev": 1}'
    wf.write_bytes(v1_bytes)
    # Simulate attempt 1 already created pregen_id with v1 bytes on Drive
    mock_drive.put_file("rapid_edit.json", ids["workflows"], v1_bytes, file_id=pregen_id, mime="application/json")

    # User rapidly edits local file to v2 (different size & MD5) before attempt 2 retries with same pregen_id
    v2_bytes = b'{"rev": 2, "extra": "modified_before_retry"}'
    wf.write_bytes(v2_bytes)

    res = client.upsert_by_file_id(
        "user/default/workflows/rapid_edit.json",
        wf,
        pregen_id=pregen_id,
    )
    assert res["id"] == pregen_id
    assert res["_action"] == "updated"
    assert res["_conflict"] is False
    assert mock_drive.get_bytes(pregen_id) == v2_bytes
    assert len(mock_drive.children(ids["workflows"])) == 1


def test_canonical_remote_version_prefers_head_revision_id():
    from app.gpu.native_drive_client import _canonical_remote_version, _remote_version_matches

    meta_v1 = {"version": "1", "headRevisionId": "rev-1", "md5Checksum": "aaaa", "size": "123"}
    meta_v2_async = {"version": "2", "headRevisionId": "rev-1", "md5Checksum": "aaaa", "size": "123"}
    meta_v2_edit = {"version": "2", "headRevisionId": "rev-2", "md5Checksum": "aaaa", "size": "123"}

    tok = _canonical_remote_version(meta_v1)
    assert tok == "rev=rev-1|md5=aaaa|sz=123"
    assert _remote_version_matches(meta_v2_async, tok) is True
    assert _remote_version_matches(meta_v2_edit, tok) is False
    # Legacy v= baseline upgrades cleanly when md5+size match
    assert _remote_version_matches(meta_v2_async, "v=1|md5=aaaa|sz=123") is True
    assert _remote_version_matches({"version": "2", "headRevisionId": "rev-2", "md5Checksum": "bbbb", "size": "123"}, "v=1|md5=aaaa|sz=123") is False


def test_supersedes_version_upgrade_requires_matching_content_and_rejects_new_revisions():
    from app.gpu.native_drive_client import supersedes_version_matches

    live = {"version": "2", "headRevisionId": "r1", "md5Checksum": "aaaa", "size": "0"}
    old = {"version": "1", "remote_version": "v=1|md5=aaaa|sz=0"}
    assert supersedes_version_matches(live, old)
    assert not supersedes_version_matches({**live, "size": "1"}, old)
    assert not supersedes_version_matches({**live, "md5Checksum": "bbbb"}, old)
    assert not supersedes_version_matches({**live, "headRevisionId": None}, old)
    assert not supersedes_version_matches(live, {"version": "1"})
    assert not supersedes_version_matches(live, {"remote_version": " "})
    assert not supersedes_version_matches(live, {"remote_version": "v=1|md5=aaaa|sz="})
    current = {"version": "1", "remote_version": "rev=r1|md5=aaaa|sz=0"}
    assert supersedes_version_matches(live, current)
    assert not supersedes_version_matches({**live, "headRevisionId": "r2"}, current)
