"""In-memory Google Drive v3 + OAuth2 mock server for offline Phase 0–4 tests.

Supports:
- OAuth2 refresh_token exchange (`POST https://oauth2.googleapis.com/token`) & 401 expiry testing
- `files.generateIds`, `files.list` (with query parsing & pagination), `files.get` (metadata & `alt=media` + `Range` 206),
  `files.create`, `files.update` (`PATCH`), `files.delete` (`DELETE`)
- Multipart upload (`uploadType=multipart`), simple media patch (`uploadType=media`),
  and full Google Drive Resumable Upload protocol (`uploadType=resumable`, 256 KiB chunk alignment,
  `308 Resume Incomplete` + `Range` status probes, `410 Gone` session expiry, pre-generated `id` idempotency)
- `changes.getStartPageToken` & `changes.list` incremental delta feed
- `about.get` storage quota
- Strict 124-UTF-8-byte `appProperties` validation (matching real Drive API limits)
- Fault injection (401/429/5xx, expired resumable sessions, MD5 mismatch)
- Transport adapters for both `httpx.MockTransport` (control plane) and stdlib `urllib.request.urlopen` (VM client)
"""

from __future__ import annotations

import email.message
import hashlib
import io
import json
import re
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import httpx

FOLDER_MIME = "application/vnd.google-apps.folder"
RESUMABLE_CHUNK_GRANULARITY = 256 * 1024  # 256 KiB
MAX_APP_PROPERTY_BYTES = 124


@dataclass
class MockHTTPResponse:
    status_code: int
    headers: dict[str, str] = field(default_factory=dict)
    content: bytes = b""

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _UrllibMockResponse(io.BytesIO):
    """Minimal urllib.request.urlopen compatible response object."""

    def __init__(self, status: int, headers: dict[str, str], body: bytes, url: str) -> None:
        super().__init__(body)
        self.status = status
        self.code = status
        self._url = url
        msg = email.message.Message()
        for k, v in headers.items():
            msg[k] = v
        self.headers = msg

    def getcode(self) -> int:
        return self.status

    def geturl(self) -> str:
        return self._url

    def info(self) -> email.message.Message:
        return self.headers

    def __enter__(self) -> _UrllibMockResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


@dataclass
class _ResumableSession:
    session_id: str
    op: str  # "create" | "update"
    target_file_id: str | None  # pregen id for create, or existing file_id for update
    metadata: dict[str, Any]
    buf: bytearray = field(default_factory=bytearray)
    total_size: int | None = None
    finalized: bool = False
    expired: bool = False
    result_file_id: str | None = None


@dataclass
class _InjectedFault:
    method: str | None
    path_contains: str
    status_code: int
    remaining: int
    body: bytes
    headers: dict[str, str]


class MockDriveV3:
    """Thread-safe in-memory Google Drive v3 + OAuth2 API test double."""

    _global_lock = threading.Lock()
    _instance_seq = 0

    def __init__(
        self,
        *,
        enforce_auth: bool = False,
        client_id: str = "mock-client-id",
        client_secret: str = "mock-client-secret",
        refresh_token: str = "mock-refresh-token",
        initial_access_token: str = "mock-access-token-1",
        strict_chunk_alignment: bool = True,
        quota_limit: int | None = 100 * 1024**3,
        max_upload_size: int = 5 * 1024**3,
        permission_id: str = "perm-mock-user-1",
        user_email: str = "mock-user@example.com",
    ) -> None:
        self._lock = threading.RLock()
        self.enforce_auth = enforce_auth
        self.client_id = client_id
        self.client_secret = client_secret
        self.refresh_token = refresh_token
        self.valid_access_tokens: set[str] = {initial_access_token}
        self._token_seq = 1
        self.strict_chunk_alignment = strict_chunk_alignment
        self.quota_limit = quota_limit
        self.max_upload_size = max_upload_size
        self.permission_id = permission_id
        self.user_email = user_email
        self.incomplete_search_remaining = 0

        with MockDriveV3._global_lock:
            MockDriveV3._instance_seq += 1
            self._instance_id = MockDriveV3._instance_seq
        self._seq = 0
        self._pregen_seq = 0
        self._session_seq = 0
        self._ts_seq = 0

        self.files: dict[str, dict[str, Any]] = {}
        self.content: dict[str, bytes] = {}
        self.generated_ids: set[str] = set()
        self.sessions: dict[str, _ResumableSession] = {}
        self.changes: list[dict[str, Any]] = []

        self.request_log: list[dict[str, Any]] = []
        self.trashed_calls: list[str] = []
        self.deleted_calls: list[str] = []
        self._faults: list[_InjectedFault] = []
        self._corrupt_md5_remaining = 0

    # ------------------------------------------------------------------
    # Time, IDs & Change Log
    # ------------------------------------------------------------------
    def _next_id(self, prefix: str = "fid") -> str:
        self._seq += 1
        return f"{prefix}-d{self._instance_id}-{self._seq}"

    def _next_timestamp(self) -> str:
        self._ts_seq += 1
        sec = self._ts_seq % 60
        minute = (self._ts_seq // 60) % 60
        hour = (self._ts_seq // 3600) % 24
        return f"2026-12-12T{hour:02d}:{minute:02d}:{sec:02d}Z"

    def _record_change(self, file_id: str, *, removed: bool = False) -> None:
        entry: dict[str, Any] = {
            "kind": "drive#change",
            "changeType": "file",
            "time": self._next_timestamp(),
            "fileId": file_id,
            "removed": removed,
        }
        if not removed and file_id in self.files:
            entry["file"] = self._public_meta(self.files[file_id])
        self.changes.append(entry)

    def _public_meta(self, meta: dict[str, Any]) -> dict[str, Any]:
        out = dict(meta)
        if "parents" in out:
            out["parents"] = list(out["parents"])
        if "appProperties" in out and isinstance(out["appProperties"], dict):
            out["appProperties"] = dict(out["appProperties"])
        if "capabilities" in out and isinstance(out["capabilities"], dict):
            out["capabilities"] = dict(out["capabilities"])
        return out

    # ------------------------------------------------------------------
    # Test Setup / Inspection Helpers
    # ------------------------------------------------------------------
    def mkdir(
        self,
        name: str,
        parent: str = "root",
        *,
        file_id: str | None = None,
        allow_duplicate: bool = False,
        shared: bool = False,
        permissions: list[dict[str, Any]] | None = None,
        owned_by_me: bool = True,
        drive_id: str | None = None,
        app_properties: dict[str, str] | None = None,
    ) -> str:
        with self._lock:
            if file_id is None and not allow_duplicate:
                for fid, meta in self.files.items():
                    if (
                        not meta["trashed"]
                        and meta["mimeType"] == FOLDER_MIME
                        and meta["name"] == name
                        and parent in meta["parents"]
                    ):
                        return fid
            fid = file_id or self._next_id("fld")
            ts = self._next_timestamp()
            node: dict[str, Any] = {
                "id": fid,
                "name": name,
                "mimeType": FOLDER_MIME,
                "parents": [parent],
                "size": "0",
                "quotaBytesUsed": "0",
                "createdTime": ts,
                "modifiedTime": ts,
                "trashed": False,
                "explicitlyTrashed": False,
                "ownedByMe": owned_by_me,
                "shared": shared,
                "permissions": (
                    list(permissions)
                    if permissions is not None
                    else [{"id": self.permission_id, "type": "user", "role": "owner"}]
                ),
                "capabilities": {"canTrash": True, "canDelete": True, "canUntrash": True},
            }
            if drive_id:
                node["driveId"] = drive_id
            if app_properties is not None:
                node["appProperties"] = dict(app_properties)
            self.files[fid] = node
            self._record_change(fid)
            return fid

    def ensure_path(self, parts: tuple[str, ...] | list[str], root: str = "root") -> str:
        cur = root
        for part in parts:
            cur = self.mkdir(part, cur)
        return cur

    def put_file(
        self,
        name: str,
        parent: str,
        raw: bytes,
        *,
        mime: str = "application/octet-stream",
        file_id: str | None = None,
        app_properties: dict[str, str] | None = None,
        modified: str | None = None,
        trashed: bool = False,
        explicitly_trashed: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> str:
        with self._lock:
            fid = file_id or self._next_id("file")
            ts = modified or self._next_timestamp()
            md5 = hashlib.md5(raw).hexdigest()
            sha256 = hashlib.sha256(raw).hexdigest()
            meta: dict[str, Any] = {
                "id": fid,
                "name": name,
                "mimeType": mime,
                "parents": [parent],
                "size": str(len(raw)),
                "quotaBytesUsed": str(len(raw)),
                "md5Checksum": md5,
                "sha256Checksum": sha256,
                "version": "1",
                "createdTime": ts,
                "modifiedTime": ts,
                "trashed": trashed,
                "explicitlyTrashed": explicitly_trashed or trashed,
                "ownedByMe": True,
                "shared": False,
                "permissions": [{"id": self.permission_id, "type": "user", "role": "owner"}],
                "capabilities": {"canTrash": True, "canDelete": True, "canUntrash": True, "canDownload": True},
            }
            if app_properties is not None:
                meta["appProperties"] = dict(app_properties)
            if extra:
                meta.update(extra)
            self.files[fid] = meta
            self.content[fid] = raw
            self._record_change(fid)
            return fid

    def put_json(self, name: str, parent: str, obj: Any, **kwargs: Any) -> str:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        return self.put_file(name, parent, raw, mime="application/json", **kwargs)

    def get_bytes(self, file_id: str) -> bytes:
        with self._lock:
            return self.content[file_id]

    def children(self, parent_id: str, *, include_trashed: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            return [
                self._public_meta(m)
                for m in self.files.values()
                if parent_id in m.get("parents", []) and (include_trashed or not m.get("trashed"))
            ]

    def find_path(self, parts: tuple[str, ...] | list[str], root: str = "root") -> dict[str, Any] | None:
        with self._lock:
            cur = root
            found: dict[str, Any] | None = None
            for idx, part in enumerate(parts):
                is_last = idx == len(parts) - 1
                matches = [
                    m
                    for m in self.files.values()
                    if not m["trashed"]
                    and cur in m["parents"]
                    and m["name"] == part
                    and (is_last or m["mimeType"] == FOLDER_MIME)
                ]
                if not matches:
                    return None
                found = matches[0]
                cur = found["id"]
            return self._public_meta(found) if found else None

    def seed_native_layout(
        self,
        owner_id: str,
        *,
        subdir: str = "native-comfy",
        include_models: bool = True,
    ) -> dict[str, str]:
        """Seed standard `AI-Studio/<owner>/<subdir>/{user,warmup,input,output,plugins,env-cache}`."""
        ai = self.mkdir("AI-Studio", "root")
        owner = self.mkdir(owner_id, ai)
        nc = self.mkdir(subdir, owner)
        user = self.mkdir("user", nc)
        default = self.mkdir("default", user)
        workflows = self.mkdir("workflows", default)
        archived = self.mkdir("workflows-archived", nc)
        warmup = self.mkdir("warmup", nc)
        inp = self.mkdir("input", nc)
        out = self.mkdir("output", nc)
        plugins = self.mkdir("plugins", nc)
        objects = self.mkdir("objects", plugins)
        history = self.mkdir("history", plugins)
        env_cache = self.mkdir("env-cache", nc)
        ids = {
            "ai_studio": ai,
            "owner": owner,
            "native_subdir": nc,
            "user": user,
            "workflows": workflows,
            "archived": archived,
            "warmup": warmup,
            "input": inp,
            "output": out,
            "plugins": plugins,
            "objects": objects,
            "history": history,
            "env_cache": env_cache,
        }
        if include_models:
            ids["models"] = self.mkdir("models", owner)
        return ids

    # ------------------------------------------------------------------
    # Fault Injection Helpers
    # ------------------------------------------------------------------
    def expire_access_tokens(self) -> None:
        with self._lock:
            self.valid_access_tokens.clear()

    def expire_upload_session(self, upload_id: str) -> None:
        with self._lock:
            if upload_id in self.sessions:
                self.sessions[upload_id].expired = True

    def inject_error(
        self,
        path_contains: str,
        status_code: int,
        *,
        method: str | None = None,
        count: int = 1,
        body: dict[str, Any] | bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        raw_body = (
            body
            if isinstance(body, bytes)
            else json.dumps(body or {"error": {"code": status_code, "message": f"injected {status_code}"}}).encode()
        )
        with self._lock:
            self._faults.append(
                _InjectedFault(
                    method=method.upper() if method else None,
                    path_contains=path_contains,
                    status_code=status_code,
                    remaining=count,
                    body=raw_body,
                    headers=dict(headers or {"Content-Type": "application/json"}),
                )
            )

    def corrupt_next_upload_md5(self, count: int = 1) -> None:
        with self._lock:
            self._corrupt_md5_remaining += count

    # ------------------------------------------------------------------
    # Validation Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_app_properties(app_props: Any) -> str | None:
        if app_props is None:
            return None
        if not isinstance(app_props, dict):
            return "appProperties must be an object"
        for k, v in app_props.items():
            if not isinstance(k, str) or (v is not None and not isinstance(v, str)):
                return "appProperties keys and values must be strings"
            if v is not None and len(k.encode("utf-8")) + len(v.encode("utf-8")) > MAX_APP_PROPERTY_BYTES:
                return (
                    f"appProperties entry {k!r} exceeds Google Drive {MAX_APP_PROPERTY_BYTES}-byte UTF-8 limit"
                )
        return None

    @staticmethod
    def _json_response(status: int, payload: Any, headers: dict[str, str] | None = None) -> MockHTTPResponse:
        hdrs = {"Content-Type": "application/json; charset=utf-8"}
        if headers:
            hdrs.update(headers)
        return MockHTTPResponse(
            status_code=status,
            headers=hdrs,
            content=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )

    def _check_auth(self, headers: dict[str, str]) -> MockHTTPResponse | None:
        if not self.enforce_auth:
            return None
        auth = ""
        for k, v in headers.items():
            if k.lower() == "authorization":
                auth = v
                break
        if not auth.startswith("Bearer "):
            return self._json_response(401, {"error": {"code": 401, "message": "Missing Bearer token"}})
        token = auth[len("Bearer "):].strip()
        if token not in self.valid_access_tokens:
            return self._json_response(401, {"error": {"code": 401, "message": "Invalid or expired access token"}})
        return None

    def _consume_fault(self, method: str, path: str, full_url: str) -> MockHTTPResponse | None:
        for fault in list(self._faults):
            if fault.remaining <= 0:
                continue
            if fault.method and fault.method != method:
                continue
            if fault.path_contains in path or fault.path_contains in full_url:
                fault.remaining -= 1
                if fault.remaining <= 0:
                    self._faults.remove(fault)
                return MockHTTPResponse(fault.status_code, dict(fault.headers), fault.body)
        return None

    # ------------------------------------------------------------------
    # Query Filter Engine
    # ------------------------------------------------------------------
    def _filter_files(self, q: str) -> list[dict[str, Any]]:
        matches = list(self.files.values())
        if "trashed = false" in q:
            matches = [m for m in matches if not m.get("trashed")]
        elif "trashed = true" in q:
            matches = [m for m in matches if m.get("trashed")]

        if f"mimeType = '{FOLDER_MIME}'" in q:
            matches = [m for m in matches if m.get("mimeType") == FOLDER_MIME]
        if f"mimeType != '{FOLDER_MIME}'" in q:
            matches = [m for m in matches if m.get("mimeType") != FOLDER_MIME]

        m_name = re.search(r"name = '((?:\\.|[^'\\])*)'", q)
        if m_name:
            target_name = m_name.group(1).replace("\\'", "'").replace("\\\\", "\\")
            matches = [m for m in matches if m.get("name") == target_name]

        for m_parent in re.finditer(r"'((?:\\.|[^'\\])*)' in parents", q):
            parent_id = m_parent.group(1).replace("\\'", "'").replace("\\\\", "\\")
            matches = [m for m in matches if parent_id in (m.get("parents") or [])]

        for m_prop in re.finditer(
            r"appProperties\s+has\s*\{\s*key\s*=\s*'([^']*)'\s+and\s+value\s*=\s*'([^']*)'\s*\}",
            q,
        ):
            pk, pv = m_prop.group(1), m_prop.group(2)
            matches = [
                m
                for m in matches
                if isinstance(m.get("appProperties"), dict) and m["appProperties"].get(pk) == pv
            ]

        return matches

    # ------------------------------------------------------------------
    # Core Dispatcher
    # ------------------------------------------------------------------
    def dispatch(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        body: bytes = b"",
    ) -> MockHTTPResponse:
        method = method.upper()
        hdrs = {k.lower(): v for k, v in (headers or {}).items()}
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        path = parsed.path
        qs = parse_qs(parsed.query)

        with self._lock:
            fault_resp = self._consume_fault(method, path, url)
            if fault_resp is not None:
                self.request_log.append({"method": method, "url": url, "path": path, "status": fault_resp.status_code})
                return fault_resp

            # 1. OAuth2 token endpoint
            if host == "oauth2.googleapis.com" and path == "/token" and method == "POST":
                resp = self._handle_oauth_token(body)
                self.request_log.append({"method": method, "url": url, "path": path, "status": resp.status_code})
                return resp

            # 2. Enforce Bearer auth for Drive endpoints if enabled
            auth_err = self._check_auth(hdrs)
            if auth_err is not None:
                self.request_log.append({"method": method, "url": url, "path": path, "status": auth_err.status_code})
                return auth_err

            # 3. Route Drive v3 endpoints
            if path.startswith("/upload/drive/v3/files"):
                resp = self._handle_upload(method, path, qs, hdrs, body)
            elif path == "/drive/v3/files/generateIds" and method == "GET":
                resp = self._handle_generate_ids(qs)
            elif path == "/drive/v3/files":
                resp = self._handle_files_collection(method, qs, body)
            elif path.startswith("/drive/v3/files/"):
                fid = unquote(path[len("/drive/v3/files/"):])
                resp = self._handle_file_item(method, fid, qs, hdrs, body)
            elif path == "/drive/v3/changes/startPageToken" and method == "GET":
                resp = self._json_response(200, {"kind": "drive#startPageToken", "startPageToken": str(len(self.changes) + 1)})
            elif path == "/drive/v3/changes" and method == "GET":
                resp = self._handle_changes_list(qs)
            elif path == "/drive/v3/about" and method == "GET":
                resp = self._handle_about()
            else:
                resp = self._json_response(404, {"error": {"code": 404, "message": f"Unhandled {method} {path}"}})

            self.request_log.append({"method": method, "url": url, "path": path, "status": resp.status_code})
            return resp

    def _handle_oauth_token(self, body: bytes) -> MockHTTPResponse:
        form = parse_qs(body.decode("utf-8", errors="replace"))
        grant = (form.get("grant_type") or [""])[0]
        cid = (form.get("client_id") or [""])[0]
        csec = (form.get("client_secret") or [""])[0]
        rtok = (form.get("refresh_token") or [""])[0]
        if grant != "refresh_token" or rtok != self.refresh_token or cid != self.client_id or csec != self.client_secret:
            return self._json_response(400, {"error": "invalid_grant", "error_description": "Bad refresh credentials"})
        self._token_seq += 1
        new_token = f"mock-access-token-{self._token_seq}"
        self.valid_access_tokens.add(new_token)
        return self._json_response(
            200,
            {"access_token": new_token, "expires_in": 3600, "token_type": "Bearer"},
        )

    def _handle_generate_ids(self, qs: dict[str, list[str]]) -> MockHTTPResponse:
        raw_count = (qs.get("count") or ["10"])[0]
        try:
            count = max(1, min(int(raw_count), 1000))
        except ValueError:
            return self._json_response(400, {"error": {"code": 400, "message": "Invalid count"}})
        ids: list[str] = []
        for _ in range(count):
            self._pregen_seq += 1
            gid = f"pregen-d{self._instance_id}-{self._pregen_seq}"
            self.generated_ids.add(gid)
            ids.append(gid)
        return self._json_response(200, {"kind": "drive#generatedIds", "space": "drive", "ids": ids})

    def _handle_files_collection(self, method: str, qs: dict[str, list[str]], body: bytes) -> MockHTTPResponse:
        if method == "GET":
            q = (qs.get("q") or [""])[0]
            matches = [self._public_meta(m) for m in self._filter_files(q)]
            page_size = int((qs.get("pageSize") or ["100"])[0])
            offset = int((qs.get("pageToken") or ["0"])[0])
            page = matches[offset : offset + page_size]
            payload: dict[str, Any] = {"kind": "drive#fileList", "files": page}
            if self.incomplete_search_remaining > 0:
                self.incomplete_search_remaining -= 1
                payload["incompleteSearch"] = True
            if offset + page_size < len(matches):
                payload["nextPageToken"] = str(offset + page_size)
            return self._json_response(200, payload)

        if method == "POST":
            meta = json.loads(body.decode("utf-8")) if body else {}
            err = self._validate_app_properties(meta.get("appProperties"))
            if err:
                return self._json_response(400, {"error": {"code": 400, "message": err}})
            requested_id = meta.get("id")
            if requested_id and requested_id in self.files:
                return self._json_response(409, {"error": {"code": 409, "message": "File ID already exists"}})
            parents = meta.get("parents") or ["root"]
            if meta.get("mimeType") == FOLDER_MIME:
                fid = self.mkdir(
                    meta["name"],
                    parents[0],
                    file_id=requested_id,
                    app_properties=meta.get("appProperties"),
                )
                return self._json_response(200, self._public_meta(self.files[fid]))
            fid = self.put_file(
                meta["name"],
                parents[0],
                b"",
                mime=meta.get("mimeType", "application/octet-stream"),
                file_id=requested_id,
                app_properties=meta.get("appProperties"),
            )
            return self._json_response(200, self._public_meta(self.files[fid]))

        return self._json_response(405, {"error": {"code": 405, "message": f"Method {method} not allowed"}})

    def _handle_file_item(
        self,
        method: str,
        fid: str,
        qs: dict[str, list[str]],
        hdrs: dict[str, str],
        body: bytes,
    ) -> MockHTTPResponse:
        if method == "GET":
            meta = self.files.get(fid)
            if meta is None:
                return self._json_response(404, {"error": {"code": 404, "message": "File not found"}})
            if (qs.get("alt") or [""])[0] == "media":
                if meta.get("trashed"):
                    return self._json_response(404, {"error": {"code": 404, "message": "File trashed"}})
                raw = self.content.get(fid, b"")
                range_hdr = hdrs.get("range")
                if range_hdr:
                    m = re.fullmatch(r"bytes=(\d+)-(\d*)", range_hdr.strip())
                    if not m:
                        return MockHTTPResponse(416, {}, b"")
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else len(raw) - 1
                    if start >= len(raw) or end < start:
                        return MockHTTPResponse(416, {"Content-Range": f"bytes */{len(raw)}"}, b"")
                    end = min(end, len(raw) - 1)
                    chunk = raw[start : end + 1]
                    return MockHTTPResponse(
                        206,
                        {
                            "Content-Type": meta.get("mimeType", "application/octet-stream"),
                            "Content-Range": f"bytes {start}-{end}/{len(raw)}",
                            "Content-Length": str(len(chunk)),
                        },
                        chunk,
                    )
                return MockHTTPResponse(
                    200,
                    {
                        "Content-Type": meta.get("mimeType", "application/octet-stream"),
                        "Content-Length": str(len(raw)),
                    },
                    raw,
                )
            return self._json_response(200, self._public_meta(meta))

        if method == "PATCH":
            meta = self.files.get(fid)
            if meta is None:
                return self._json_response(404, {"error": {"code": 404, "message": "File not found"}})
            patch = json.loads(body.decode("utf-8")) if body else {}
            if "appProperties" in patch:
                err = self._validate_app_properties(patch["appProperties"])
                if err:
                    return self._json_response(400, {"error": {"code": 400, "message": err}})
                cur_props = dict(meta.get("appProperties") or {})
                for k, v in patch["appProperties"].items():
                    if v is None:
                        cur_props.pop(k, None)
                    else:
                        cur_props[k] = v
                meta["appProperties"] = cur_props
            if "name" in patch:
                meta["name"] = patch["name"]
            if "trashed" in patch:
                meta["trashed"] = bool(patch["trashed"])
                meta["explicitlyTrashed"] = bool(patch["trashed"])
                if meta["trashed"]:
                    self.trashed_calls.append(fid)
            add_p = (qs.get("addParents") or [""])[0]
            rem_p = (qs.get("removeParents") or [""])[0]
            if add_p or rem_p:
                parents = list(meta.get("parents") or [])
                for rp in [p for p in rem_p.split(",") if p]:
                    if rp in parents:
                        parents.remove(rp)
                for ap in [p for p in add_p.split(",") if p]:
                    if ap not in parents:
                        parents.append(ap)
                meta["parents"] = parents
            meta["modifiedTime"] = self._next_timestamp()
            try:
                meta["version"] = str(int(meta.get("version") or 1) + 1)
            except (TypeError, ValueError):
                meta["version"] = "2"
            self._record_change(fid)
            return self._json_response(200, self._public_meta(meta))

        if method == "DELETE":
            self.deleted_calls.append(fid)
            if fid not in self.files:
                return self._json_response(404, {"error": {"code": 404, "message": "File not found"}})
            del self.files[fid]
            self.content.pop(fid, None)
            self._record_change(fid, removed=True)
            return MockHTTPResponse(204, {}, b"")

        return self._json_response(405, {"error": {"code": 405, "message": f"Method {method} not allowed"}})

    def _commit_uploaded_bytes(
        self,
        *,
        op: str,
        target_file_id: str | None,
        metadata: dict[str, Any],
        raw: bytes,
    ) -> MockHTTPResponse:
        err = self._validate_app_properties(metadata.get("appProperties"))
        if err:
            return self._json_response(400, {"error": {"code": 400, "message": err}})

        if op == "update":
            if not target_file_id or target_file_id not in self.files:
                return self._json_response(404, {"error": {"code": 404, "message": "File not found"}})
            meta = self.files[target_file_id]
            self.content[target_file_id] = raw
            meta["size"] = str(len(raw))
            meta["quotaBytesUsed"] = str(len(raw))
            meta["md5Checksum"] = hashlib.md5(raw).hexdigest()
            meta["modifiedTime"] = self._next_timestamp()
            try:
                meta["version"] = str(int(meta.get("version") or 1) + 1)
            except (TypeError, ValueError):
                meta["version"] = "2"
            if "name" in metadata:
                meta["name"] = metadata["name"]
            if "mimeType" in metadata:
                meta["mimeType"] = metadata["mimeType"]
            if "appProperties" in metadata and isinstance(metadata["appProperties"], dict):
                cur_props = dict(meta.get("appProperties") or {})
                cur_props.update({k: v for k, v in metadata["appProperties"].items() if v is not None})
                meta["appProperties"] = cur_props
            self._record_change(target_file_id)
            pub = self._public_meta(meta)
        else:
            req_id = target_file_id or metadata.get("id")
            if req_id and req_id in self.files:
                return self._json_response(409, {"error": {"code": 409, "message": "File ID already exists"}})
            parents = metadata.get("parents") or ["root"]
            fid = self.put_file(
                metadata["name"],
                parents[0],
                raw,
                mime=metadata.get("mimeType", "application/octet-stream"),
                file_id=req_id,
                app_properties=metadata.get("appProperties"),
            )
            pub = self._public_meta(self.files[fid])

        if self._corrupt_md5_remaining > 0:
            self._corrupt_md5_remaining -= 1
            pub["md5Checksum"] = "0" * 32
        return self._json_response(200, pub)

    def _handle_upload(
        self,
        method: str,
        path: str,
        qs: dict[str, list[str]],
        hdrs: dict[str, str],
        body: bytes,
    ) -> MockHTTPResponse:
        upload_type = (qs.get("uploadType") or [""])[0]
        upload_id = (qs.get("upload_id") or [""])[0]

        # Cancel resumable upload session (`DELETE` to session URI)
        if method == "DELETE" and upload_id:
            session = self.sessions.get(upload_id)
            if session is None or session.expired:
                return self._json_response(410, {"error": {"code": 410, "message": "Resumable upload session expired"}})
            if session.finalized:
                return self._json_response(409, {"error": {"code": 409, "message": "Session already finalized"}})
            session.expired = True
            return MockHTTPResponse(499, {}, b"")

        # Resumable upload chunk / status probe (`PUT` to session URI)
        if method == "PUT" and upload_id:
            session = self.sessions.get(upload_id)
            if session is None or session.expired:
                return self._json_response(410, {"error": {"code": 410, "message": "Resumable upload session expired"}})
            if session.finalized and session.result_file_id and session.result_file_id in self.files:
                return self._json_response(200, self._public_meta(self.files[session.result_file_id]))

            content_range = hdrs.get("content-range", "").strip()
            # Status probe: Content-Range: bytes */<total> or bytes */* with empty body
            if content_range.startswith("bytes */"):
                total_part = content_range[len("bytes */"):]
                if total_part == "0" and len(body) == 0 and len(session.buf) == 0:
                    resp = self._commit_uploaded_bytes(
                        op=session.op,
                        target_file_id=session.target_file_id,
                        metadata=session.metadata,
                        raw=b"",
                    )
                    if resp.status_code in {200, 201}:
                        session.finalized = True
                        session.result_file_id = resp.json()["id"]
                    return resp
                probe_headers: dict[str, str] = {}
                if len(session.buf) > 0:
                    probe_headers["Range"] = f"bytes=0-{len(session.buf) - 1}"
                return MockHTTPResponse(308, probe_headers, b"")

            # Single-shot PUT without Content-Range
            if not content_range:
                session.buf = bytearray(body)
                resp = self._commit_uploaded_bytes(
                    op=session.op,
                    target_file_id=session.target_file_id,
                    metadata=session.metadata,
                    raw=bytes(session.buf),
                )
                if resp.status_code in {200, 201}:
                    session.finalized = True
                    session.result_file_id = resp.json()["id"]
                return resp

            m = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", content_range)
            if not m:
                return self._json_response(400, {"error": {"code": 400, "message": f"Invalid Content-Range: {content_range}"}})
            start, end = int(m.group(1)), int(m.group(2))
            total = None if m.group(3) == "*" else int(m.group(3))
            expected_len = end - start + 1
            if expected_len != len(body):
                return self._json_response(400, {"error": {"code": 400, "message": "Content-Range length mismatch"}})

            cur_len = len(session.buf)
            if start > cur_len:
                # Gap detected: tell client current confirmed range via 308
                probe_headers = {"Range": f"bytes=0-{cur_len - 1}"} if cur_len > 0 else {}
                return MockHTTPResponse(308, probe_headers, b"")

            is_final = total is not None and (end + 1 == total)
            if not is_final and self.strict_chunk_alignment and (expected_len % RESUMABLE_CHUNK_GRANULARITY) != 0:
                return self._json_response(
                    400,
                    {
                        "error": {
                            "code": 400,
                            "message": f"Non-final chunk size {expected_len} is not a multiple of 256 KiB",
                        }
                    },
                )

            # Append only the non-overlapping tail if client retried an overlapping range
            overlap = cur_len - start
            if overlap < len(body):
                session.buf.extend(body[overlap:])
            if total is not None:
                session.total_size = total

            if is_final:
                resp = self._commit_uploaded_bytes(
                    op=session.op,
                    target_file_id=session.target_file_id,
                    metadata=session.metadata,
                    raw=bytes(session.buf),
                )
                if resp.status_code in {200, 201}:
                    session.finalized = True
                    session.result_file_id = resp.json()["id"]
                return resp

            return MockHTTPResponse(308, {"Range": f"bytes=0-{len(session.buf) - 1}"}, b"")

        # Initiate resumable session (`POST /upload/drive/v3/files?uploadType=resumable` or `PATCH /upload/drive/v3/files/{id}?uploadType=resumable`)
        if upload_type == "resumable" and method in {"POST", "PATCH"}:
            meta = json.loads(body.decode("utf-8")) if body else {}
            err = self._validate_app_properties(meta.get("appProperties"))
            if err:
                return self._json_response(400, {"error": {"code": 400, "message": err}})
            if method == "PATCH":
                fid = unquote(path[len("/upload/drive/v3/files/"):])
                if fid not in self.files:
                    return self._json_response(404, {"error": {"code": 404, "message": "File not found"}})
                op = "update"
                target_id = fid
            else:
                op = "create"
                target_id = meta.get("id")
                if target_id and target_id in self.files:
                    return self._json_response(409, {"error": {"code": 409, "message": "File ID already exists"}})

            self._session_seq += 1
            sid = f"resumable-{self._session_seq}"
            self.sessions[sid] = _ResumableSession(
                session_id=sid,
                op=op,
                target_file_id=target_id,
                metadata=meta,
            )
            location = f"https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id={sid}"
            return MockHTTPResponse(200, {"Location": location}, b"")

        # Multipart upload (`POST /upload/drive/v3/files?uploadType=multipart` or `PATCH /upload/drive/v3/files/{id}?uploadType=multipart`)
        if method in {"POST", "PATCH"} and upload_type == "multipart":
            ct = hdrs.get("content-type", "")
            m = re.search(r"boundary=([^\s;]+)", ct)
            if not m:
                return self._json_response(400, {"error": {"code": 400, "message": "Missing multipart boundary"}})
            boundary = ("--" + m.group(1)).encode()
            parts = [p for p in body.split(boundary) if p.strip() and p.strip() != b"--"]
            if len(parts) < 2:
                return self._json_response(400, {"error": {"code": 400, "message": "Malformed multipart body"}})
            meta_raw = parts[0].split(b"\r\n\r\n", 1)[1].removesuffix(b"\r\n")
            data_raw = parts[1].split(b"\r\n\r\n", 1)[1].removesuffix(b"\r\n")
            meta = json.loads(meta_raw.decode("utf-8"))
            if method == "PATCH" and path.startswith("/upload/drive/v3/files/"):
                fid = unquote(path[len("/upload/drive/v3/files/"):])
                return self._commit_uploaded_bytes(
                    op="update",
                    target_file_id=fid,
                    metadata=meta,
                    raw=data_raw,
                )
            return self._commit_uploaded_bytes(
                op="create",
                target_file_id=meta.get("id"),
                metadata=meta,
                raw=data_raw,
            )

        # Simple media patch (`PATCH /upload/drive/v3/files/{id}?uploadType=media`)
        if method == "PATCH" and upload_type == "media" and path.startswith("/upload/drive/v3/files/"):
            fid = unquote(path[len("/upload/drive/v3/files/"):])
            return self._commit_uploaded_bytes(op="update", target_file_id=fid, metadata={}, raw=body)

        return self._json_response(400, {"error": {"code": 400, "message": f"Unsupported upload {method} {path}"}})

    def _handle_changes_list(self, qs: dict[str, list[str]]) -> MockHTTPResponse:
        raw_tok = (qs.get("pageToken") or ["1"])[0]
        try:
            start_idx = max(0, int(raw_tok) - 1)
        except ValueError:
            return self._json_response(400, {"error": {"code": 400, "message": "Invalid pageToken"}})
        page_size = int((qs.get("pageSize") or ["100"])[0])
        batch = self.changes[start_idx : start_idx + page_size]
        payload: dict[str, Any] = {
            "kind": "drive#changeList",
            "changes": batch,
        }
        next_idx = start_idx + len(batch)
        if next_idx < len(self.changes):
            payload["nextPageToken"] = str(next_idx + 1)
        else:
            payload["newStartPageToken"] = str(len(self.changes) + 1)
        return self._json_response(200, payload)

    def _handle_about(self) -> MockHTTPResponse:
        usage = sum(int(m.get("quotaBytesUsed") or 0) for m in self.files.values())
        trash_usage = sum(int(m.get("quotaBytesUsed") or 0) for m in self.files.values() if m.get("trashed"))
        quota: dict[str, str] = {
            "usage": str(usage),
            "usageInDrive": str(usage),
            "usageInDriveTrash": str(trash_usage),
        }
        if self.quota_limit is not None:
            quota["limit"] = str(self.quota_limit)
        payload: dict[str, Any] = {
            "user": {
                "permissionId": self.permission_id,
                "emailAddress": self.user_email,
                "displayName": self.user_email.split("@", 1)[0],
            },
            "storageQuota": quota,
            "maxUploadSize": str(self.max_upload_size),
        }
        return self._json_response(200, payload)

    # ------------------------------------------------------------------
    # Transport Adapters (httpx & stdlib urllib)
    # ------------------------------------------------------------------
    def httpx_handler(self, request: httpx.Request) -> httpx.Response:
        resp = self.dispatch(
            request.method,
            str(request.url),
            dict(request.headers.items()),
            request.content,
        )
        return httpx.Response(resp.status_code, headers=resp.headers, content=resp.content)

    def httpx_client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.httpx_handler))

    def make_drive_storage(
        self,
        repo: Any,
        owner_id: str,
        *,
        account_id: str | None = None,
        access_token: str | None = None,
    ):
        from app.gpu.drive import DriveStorage
        from app.gpu.google import GoogleService

        client = self.httpx_client()
        tok = access_token or next(iter(self.valid_access_tokens), "mock-access-token-1")

        class _MockGoogle(GoogleService):
            def access_token(self, purpose: str = "drive", **kwargs: Any) -> str:
                return tok

        return DriveStorage(
            {"id": "mock-drive-v3", "owner_id": owner_id},
            repo,
            owner_id,
            account_id=account_id,
            client=client,
            google=_MockGoogle(repo, owner_id, account_id=account_id, client=client),
        )

    def make_physical_drive_storage(
        self,
        repo: Any,
        owner_id: str,
        *,
        account_id: str,
        access_token: str | None = None,
    ):
        from app.gpu.drive import DriveStorage
        from app.gpu.google import GoogleService

        client = self.httpx_client()
        tok = access_token or next(iter(self.valid_access_tokens), "mock-access-token-1")

        class _MockPhysicalGoogle(GoogleService):
            def access_token(self, purpose: str = "drive", **kwargs: Any) -> str:
                return tok

        return DriveStorage.for_physical_account(
            repo,
            owner_id,
            account_id,
            client=client,
            google=_MockPhysicalGoogle(repo, owner_id, account_id=account_id, client=client, strict_physical=True),
        )

    def urlopen(self, req: urllib.request.Request | str, data: bytes | None = None, timeout: float | None = None):
        if isinstance(req, str):
            url = req
            method = "POST" if data is not None else "GET"
            headers: dict[str, str] = {}
            body = data or b""
        else:
            url = req.full_url
            method = req.get_method()
            headers = {k: v for k, v in req.header_items()}
            raw_data = req.data if req.data is not None else data
            if raw_data is None:
                body = b""
            elif isinstance(raw_data, (bytes, bytearray)):
                body = bytes(raw_data)
            elif hasattr(raw_data, "read"):
                body = raw_data.read()
            else:
                body = bytes(raw_data)

        resp = self.dispatch(method, url, headers, body)
        msg = email.message.Message()
        for k, v in resp.headers.items():
            msg[k] = v
        if 200 <= resp.status_code < 300:
            return _UrllibMockResponse(resp.status_code, resp.headers, resp.content, url)
        raise urllib.error.HTTPError(
            url,
            resp.status_code,
            f"HTTP {resp.status_code}",
            msg,
            io.BytesIO(resp.content),
        )

    def install_urllib(self, monkeypatch: Any) -> None:
        """Monkeypatch `urllib.request.urlopen` to route all Google API calls through this mock."""
        monkeypatch.setattr(urllib.request, "urlopen", self.urlopen)
