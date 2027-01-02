"""HTTP client and path helpers for MarSeventh/CloudFlare-ImgBed (latest upstream API).

All remote calls run on the Studio backend with encrypted API Tokens so
credentials are never exposed to the browser and cross-origin CORS issues are
avoided.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote, unquote, urlsplit

import httpx

ALLOWED_UPLOAD_CHANNELS = frozenset({
    "",
    "telegram",
    "cfr2",
    "s3",
    "discord",
    "huggingface",
    "webdav",
})

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_FORBIDDEN_SEGMENT_CHARS_RE = re.compile(r'[<>:"|?*#%,\\]')
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{4,}", re.IGNORECASE)
_QUERY_SECRET_RE = re.compile(r"([?&](?:authCode|token|key|api_token)=)[^&\s\"'<>]+", re.IGNORECASE)
_MAX_FOLDER_LEN = 240
_MAX_FOLDER_SEGMENTS = 12


class ImgBedError(RuntimeError):
    """Structured error raised by CloudFlare-ImgBed operations."""

    def __init__(self, code: str, message: str, status_code: int = 502):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def redact_imgbed_text(text: Any, *, token: str | None = None, max_len: int = 300) -> str:
    value = str(text or "").strip()
    if not value:
        return ""
    if token and len(token) >= 4:
        value = value.replace(token, "[REDACTED]")
    value = _BEARER_RE.sub(r"\1[REDACTED]", value)
    value = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", value)
    if len(value) > max_len:
        value = value[: max_len - 1] + "…"
    return value


def mask_api_token(token: str | None) -> str | None:
    if not isinstance(token, str) or not token.strip():
        return None
    raw = token.strip()
    if len(raw) <= 8:
        return "****"
    return f"{raw[:4]}****{raw[-4:]}"


def normalize_base_url(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("请填写 CloudFlare-ImgBed 站点地址")
    value = raw.strip().rstrip("/")
    parsed = urlsplit(value)
    scheme = parsed.scheme.lower()
    if scheme not in {"https", "http"} or not parsed.netloc or not parsed.hostname:
        raise ValueError("图床地址格式无效，例如 https://img.example.com")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("图床地址不能包含用户名、密码或查询参数")
    if scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("非本机图床地址必须使用 HTTPS")
    return value


def normalize_upload_channel(raw: Any) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("上传渠道参数格式无效")
    val = raw.strip().lower()
    if val not in ALLOWED_UPLOAD_CHANNELS:
        raise ValueError(f"不支持的上传渠道：{val}")
    return val


def sanitize_folder_path(raw: Any, *, allow_empty: bool = True, field_label: str = "目录路径") -> str:
    """Validate and normalize a CloudFlare-ImgBed relative folder path (without leading/trailing '/')."""
    if raw is None:
        raw = ""
    if not isinstance(raw, str):
        raise ValueError(f"{field_label}必须是字符串")
    text = raw.strip().replace("\\", "/")
    if _CONTROL_RE.search(text):
        raise ValueError(f"{field_label}包含非法控制字符")
    # Collapse repeated slashes and trim leading/trailing slashes.
    parts = [seg.strip() for seg in text.split("/") if seg.strip()]
    if not parts:
        if not allow_empty:
            raise ValueError(f"{field_label}不能为空")
        return ""
    if len(parts) > _MAX_FOLDER_SEGMENTS:
        raise ValueError(f"{field_label}层级不能超过 {_MAX_FOLDER_SEGMENTS} 级")
    cleaned: list[str] = []
    for seg in parts:
        if seg in {".", ".."} or ".." in seg:
            raise ValueError(f"{field_label}不能包含相对路径符号（. 或 ..）")
        if _FORBIDDEN_SEGMENT_CHARS_RE.search(seg):
            raise ValueError(f'{field_label}包含非法字符（不支持 < > : " | ? * # % , \\）')
        cleaned.append(seg)
    normalized = "/".join(cleaned)
    if len(normalized) > _MAX_FOLDER_LEN:
        raise ValueError(f"{field_label}长度不能超过 {_MAX_FOLDER_LEN} 个字符")
    return normalized


def sanitize_project_segment(name: str | None) -> str:
    """Convert an arbitrary project title into a safe single folder segment."""
    if not isinstance(name, str) or not name.strip():
        return ""
    cleaned = _CONTROL_RE.sub("", name.strip())
    cleaned = cleaned.replace("/", "-").replace("\\", "-")
    cleaned = _FORBIDDEN_SEGMENT_CHARS_RE.sub("-", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned).strip(" .-")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned in {"", ".", ".."}:
        return ""
    return cleaned[:80]


def compose_upload_folder(root_folder: str | None, sub_folder: str | None) -> tuple[str, str, str]:
    """Combine locked root folder and user-editable sub folder into (full_folder, root, sub)."""
    root = sanitize_folder_path(root_folder or "", allow_empty=True, field_label="默认根目录")
    sub = sanitize_folder_path(sub_folder or "", allow_empty=True, field_label="上传子目录")
    if root and sub:
        full = f"{root}/{sub}"
    elif root:
        full = root
    else:
        full = sub
    if len(full) > _MAX_FOLDER_LEN:
        raise ValueError(f"完整上传目录长度不能超过 {_MAX_FOLDER_LEN} 个字符")
    return full, root, sub


def encode_remote_id_path(remote_id: str) -> str:
    """URL-encode each segment of remote_id while preserving '/' separators for [[path]].js."""
    segments = [seg for seg in str(remote_id or "").strip().strip("/").split("/") if seg]
    if not segments:
        raise ValueError("远端文件标识不能为空")
    return "/".join(quote(seg, safe="") for seg in segments)


def build_remote_url(url_prefix: str, remote_id: str) -> str:
    prefix = str(url_prefix or "").rstrip("/")
    encoded = encode_remote_id_path(remote_id)
    return f"{prefix}/{encoded}"


def extract_remote_id_and_url(
    base_url: str,
    src: str,
    public_url: str | None = None,
) -> tuple[str, str, str]:
    """Extract (remote_id, public_url, url_prefix) from CloudFlare-ImgBed upload response."""
    raw_src = str(src or "").strip()
    if not raw_src:
        raise ImgBedError("IMGBED_BAD_RESPONSE", "图床返回结果缺少文件链接（src）", 502)

    parsed_src = urlsplit(raw_src)
    src_path = parsed_src.path or ""
    if "/file/" in src_path:
        raw_id = src_path.split("/file/", 1)[1]
    else:
        raw_id = src_path.lstrip("/")
    remote_id = unquote(raw_id).strip("/")
    if not remote_id:
        raise ImgBedError("IMGBED_BAD_RESPONSE", "无法从图床返回链接中解析文件标识", 502)

    # Compute canonical accessible URL & url_prefix so move_file can accurately rebuild the URL.
    raw_public = str(public_url or "").strip()
    if raw_public and urlsplit(raw_public).scheme in {"http", "https"}:
        final_url = raw_public
        encoded_id = encode_remote_id_path(remote_id)
        if raw_public.endswith("/" + encoded_id):
            url_prefix = raw_public[: -(len(encoded_id) + 1)]
        elif raw_public.endswith("/" + remote_id):
            url_prefix = raw_public[: -(len(remote_id) + 1)]
        else:
            url_prefix = f"{base_url.rstrip('/')}/file"
    else:
        if parsed_src.scheme in {"http", "https"} and parsed_src.netloc:
            final_url = raw_src
            url_prefix = f"{parsed_src.scheme}://{parsed_src.netloc}/file"
        else:
            url_prefix = f"{base_url.rstrip('/')}/file"
            final_url = f"{base_url.rstrip('/')}{raw_src if raw_src.startswith('/') else '/' + raw_src}"

    return remote_id, final_url, url_prefix


class CloudFlareImgBedClient:
    """Synchronous HTTP client for upstream MarSeventh/CloudFlare-ImgBed."""

    def __init__(
        self,
        base_url: str,
        api_token: str,
        *,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = normalize_base_url(base_url)
        token = str(api_token or "").strip()
        if not token:
            raise ValueError("请填写 CloudFlare-ImgBed API Token")
        self.api_token = token
        # Do NOT attach Authorization as a client-level default header; httpx merges
        # default headers into per-request headers (even when headers={}), which would
        # leak the management token when downloading files from third-party/CDN origins.
        from ..net_proxy import httpx_proxy_kwargs

        proxy_kwargs = (
            httpx_proxy_kwargs("default", target_url=self.base_url, trust_env=True)
            if transport is None
            else {}
        )
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=15.0),
            headers={
                "User-Agent": "Colab-GPU-Studio/1.0",
            },
            follow_redirects=False,
            transport=transport,
            **proxy_kwargs,
        )

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_token}"}

    def _is_same_origin(self, target_url: str) -> bool:
        parsed = urlsplit(target_url)
        base_parsed = urlsplit(self.base_url)
        return (parsed.scheme.lower(), parsed.netloc.lower()) == (
            base_parsed.scheme.lower(),
            base_parsed.netloc.lower(),
        )

    def __enter__(self) -> CloudFlareImgBedClient:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _handle_http_error(self, response: httpx.Response, action: str, required_perm: str) -> None:
        if response.status_code in {401, 403}:
            raise ImgBedError(
                "IMGBED_AUTH_FAILED",
                f"图床鉴权失败（HTTP {response.status_code}），请确认 API Token 有效且已勾选「{required_perm}」权限。",
                401 if response.status_code == 401 else 403,
            )
        detail = redact_imgbed_text(response.text, token=self.api_token, max_len=200)
        raise ImgBedError(
            "IMGBED_REQUEST_FAILED",
            f"{action}失败（HTTP {response.status_code}）：{detail or '远端未返回详细信息'}",
            502,
        )

    def test_connection(self) -> dict[str, Any]:
        """Verify base URL reachability and API Token validity via /api/manage/list?count=1."""
        url = f"{self.base_url}/api/manage/list"
        try:
            response = self._client.get(url, params={"count": "1"}, headers=self._auth_headers())
        except httpx.HTTPError as exc:
            raise ImgBedError(
                "IMGBED_UNREACHABLE",
                f"无法连接图床站点：{redact_imgbed_text(exc, token=self.api_token)}",
                502,
            ) from exc
        if response.status_code != 200:
            self._handle_http_error(response, "图床连通测试", "list")
        try:
            payload = response.json()
        except ValueError as exc:
            raise ImgBedError(
                "IMGBED_BAD_RESPONSE",
                "图床返回内容不是有效的 JSON，请确认填写的是 CloudFlare-ImgBed 站点根地址。",
                502,
            ) from exc
        if not isinstance(payload, dict) or ("files" not in payload and "directories" not in payload):
            raise ImgBedError(
                "IMGBED_BAD_RESPONSE",
                "图床接口响应格式不符合 CloudFlare-ImgBed 规范，请确认站点地址与版本。",
                502,
            )
        return {
            "ok": True,
            "base_url": self.base_url,
            "sample_file_count": len(payload.get("files") or []),
            "directory_count": len(payload.get("directories") or []),
        }

    def upload_file(
        self,
        content: bytes,
        filename: str,
        mime: str,
        *,
        upload_folder: str = "",
        upload_channel: str = "",
        channel_name: str = "",
        server_compress: bool = False,
    ) -> dict[str, Any]:
        """Upload an image file to CloudFlare-ImgBed via POST /upload."""
        params: dict[str, str] = {
            "returnFormat": "full",
            "serverCompress": "true" if server_compress else "false",
        }
        if upload_folder:
            params["uploadFolder"] = upload_folder
        if upload_channel:
            params["uploadChannel"] = upload_channel
        if channel_name:
            params["channelName"] = channel_name

        url = f"{self.base_url}/upload"
        try:
            response = self._client.post(
                url,
                params=params,
                headers=self._auth_headers(),
                files={"file": (filename or "image.png", content, mime or "application/octet-stream")},
            )
        except httpx.HTTPError as exc:
            raise ImgBedError(
                "IMGBED_UNREACHABLE",
                f"上传到图床时网络异常：{redact_imgbed_text(exc, token=self.api_token)}",
                502,
            ) from exc

        if response.status_code != 200:
            self._handle_http_error(response, "上传到图床", "upload")

        try:
            payload = response.json()
        except ValueError as exc:
            raise ImgBedError("IMGBED_BAD_RESPONSE", "图床上传成功但返回内容不是有效 JSON", 502) from exc

        item: dict[str, Any] | None = None
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            item = payload[0]
        elif isinstance(payload, dict):
            item = payload
        if not item or not item.get("src"):
            raise ImgBedError("IMGBED_BAD_RESPONSE", "图床上传响应缺少文件链接（src）", 502)

        remote_id, public_url, url_prefix = extract_remote_id_and_url(
            self.base_url,
            str(item.get("src")),
            item.get("publicUrl") if isinstance(item.get("publicUrl"), str) else None,
        )
        # Derive actual folder from remote_id (everything before last '/')
        actual_folder = remote_id.rsplit("/", 1)[0] if "/" in remote_id else ""
        return {
            "remote_id": remote_id,
            "url": public_url,
            "url_prefix": url_prefix,
            "folder": actual_folder,
        }

    def move_file(self, remote_id: str, target_folder: str) -> dict[str, Any]:
        """Move a remote file to target_folder via GET /api/manage/move/{remote_id}?dist=..."""
        encoded_path = encode_remote_id_path(remote_id)
        dist = sanitize_folder_path(target_folder, allow_empty=True, field_label="目标目录")
        url = f"{self.base_url}/api/manage/move/{encoded_path}"
        try:
            response = self._client.get(url, params={"dist": dist}, headers=self._auth_headers())
        except httpx.HTTPError as exc:
            raise ImgBedError(
                "IMGBED_UNREACHABLE",
                f"修改图床目录时网络异常：{redact_imgbed_text(exc, token=self.api_token)}",
                502,
            ) from exc

        if response.status_code != 200:
            self._handle_http_error(response, "修改图床目录", "manage")

        try:
            payload = response.json()
        except ValueError as exc:
            raise ImgBedError("IMGBED_BAD_RESPONSE", "图床移动目录响应不是有效 JSON", 502) from exc

        if not isinstance(payload, dict) or payload.get("success") is not True or not payload.get("newFileId"):
            err = redact_imgbed_text(
                payload.get("error") if isinstance(payload, dict) else payload,
                token=self.api_token,
            )
            raise ImgBedError("IMGBED_MOVE_FAILED", f"图床移动目录失败：{err or '未返回新文件路径'}", 502)

        new_remote_id = str(payload["newFileId"]).strip("/")
        actual_folder = new_remote_id.rsplit("/", 1)[0] if "/" in new_remote_id else ""
        return {
            "file_id": str(payload.get("fileId") or remote_id).strip("/"),
            "new_remote_id": new_remote_id,
            "folder": actual_folder,
        }

    def delete_file(self, remote_id: str) -> dict[str, Any]:
        """Delete a remote file via DELETE /api/manage/delete/{remote_id}."""
        encoded_path = encode_remote_id_path(remote_id)
        url = f"{self.base_url}/api/manage/delete/{encoded_path}"
        try:
            response = self._client.delete(url, headers=self._auth_headers())
        except httpx.HTTPError as exc:
            raise ImgBedError(
                "IMGBED_UNREACHABLE",
                f"从图床删除时网络异常：{redact_imgbed_text(exc, token=self.api_token)}",
                502,
            ) from exc

        if response.status_code == 404:
            return {"deleted": True, "existed": False, "remote_id": remote_id}
        if response.status_code != 200:
            self._handle_http_error(response, "从图床删除", "delete")

        try:
            payload = response.json()
        except ValueError:
            return {"deleted": True, "existed": True, "remote_id": remote_id}

        if isinstance(payload, dict) and payload.get("success") is False:
            err = redact_imgbed_text(payload.get("error"), token=self.api_token)
            raise ImgBedError("IMGBED_DELETE_FAILED", f"从图床删除失败：{err or '远端拒绝删除'}", 502)

        return {
            "deleted": True,
            "existed": bool(payload.get("existed", True)) if isinstance(payload, dict) else True,
            "remote_id": remote_id,
        }

    def verify_file_exists(self, url: str, *, allow_auth: bool = True) -> bool:
        """Probe whether a remote ImgBed image URL is still reachable before offloading local originals."""
        target = str(url or "").strip()
        parsed = urlsplit(target)
        if parsed.scheme.lower() not in {"https", "http"} or not parsed.netloc:
            return False
        if parsed.scheme.lower() == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            return False

        headers: dict[str, str] = {"Range": "bytes=0-0"}
        if allow_auth and self._is_same_origin(target):
            headers.update(self._auth_headers())

        try:
            with self._client.stream("GET", target, headers=headers, follow_redirects=True) as response:
                if response.status_code not in {200, 206}:
                    return False
                content_type = str(response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if content_type.startswith("text/") or content_type == "application/json":
                    return False
                first_chunk = next((chunk for chunk in response.iter_bytes(chunk_size=64) if chunk), b"")
                return bool(first_chunk)
        except httpx.HTTPError:
            return False

    def download_file(self, url: str, *, max_bytes: int, allow_auth: bool = True) -> tuple[bytes, str]:
        """Download image bytes from a remote ImgBed URL with size & protocol checks."""
        target = str(url or "").strip()
        parsed = urlsplit(target)
        if parsed.scheme.lower() not in {"https", "http"} or not parsed.netloc:
            raise ImgBedError("IMGBED_INVALID_URL", "图床外链格式无效，无法拉回本地", 422)
        if parsed.scheme.lower() == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ImgBedError("IMGBED_INVALID_URL", "非本机图床外链必须使用 HTTPS", 422)

        # Only send Bearer auth header when downloading from the configured ImgBed origin.
        headers = self._auth_headers() if (allow_auth and self._is_same_origin(target)) else None

        chunks: list[bytes] = []
        total = 0
        try:
            with self._client.stream("GET", target, headers=headers, follow_redirects=True) as response:
                if response.status_code == 404:
                    raise ImgBedError("IMGBED_REMOTE_NOT_FOUND", "图床上找不到该图片（HTTP 404），可能已被删除", 404)
                if response.status_code != 200:
                    raise ImgBedError(
                        "IMGBED_DOWNLOAD_FAILED",
                        f"从图床拉回图片失败（HTTP {response.status_code}）",
                        502,
                    )
                content_type = str(response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                for chunk in response.iter_bytes(chunk_size=65536):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        raise ImgBedError(
                            "PAYLOAD_TOO_LARGE",
                            f"图床图片大小超过本地上限（{max_bytes // (1024 * 1024)} MB）",
                            413,
                        )
                    chunks.append(chunk)
        except ImgBedError:
            raise
        except httpx.HTTPError as exc:
            raise ImgBedError(
                "IMGBED_UNREACHABLE",
                f"从图床拉回图片时网络异常：{redact_imgbed_text(exc, token=self.api_token)}",
                502,
            ) from exc

        data = b"".join(chunks)
        if not data:
            raise ImgBedError("IMGBED_DOWNLOAD_FAILED", "图床返回空文件内容", 502)
        return data, content_type


def verify_public_image_url(url: str, *, timeout: float = 15.0, transport: httpx.BaseTransport | None = None) -> bool:
    """Verify a public image URL without sending any ImgBed credentials."""
    target = str(url or "").strip()
    parsed = urlsplit(target)
    if parsed.scheme.lower() not in {"https", "http"} or not parsed.netloc:
        return False
    if parsed.scheme.lower() == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        return False
    try:
        from ..net_proxy import httpx_proxy_kwargs

        proxy_kwargs = (
            httpx_proxy_kwargs("default", target_url=target, trust_env=True)
            if transport is None
            else {}
        )
        with httpx.Client(
            timeout=httpx.Timeout(timeout, connect=10.0),
            headers={"User-Agent": "Colab-GPU-Studio/1.0"},
            follow_redirects=False,
            transport=transport,
            **proxy_kwargs,
        ) as client:
            with client.stream("GET", target, headers={"Range": "bytes=0-0"}, follow_redirects=True) as response:
                if response.status_code not in {200, 206}:
                    return False
                content_type = str(response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if content_type.startswith("text/") or content_type == "application/json":
                    return False
                first_chunk = next((chunk for chunk in response.iter_bytes(chunk_size=64) if chunk), b"")
                return bool(first_chunk)
    except httpx.HTTPError:
        return False
