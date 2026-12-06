"""Hugging Face Space (SmilingWolf/wd-tagger) cloud WD14 reverse integration.

All remote calls run on the Studio backend with optional encrypted HF Tokens so
credentials are never exposed to the browser and the host stays free of local
ML dependencies/weights.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

from ..db import utc_isoformat, utcnow
from ..gpu.reverse_models import WD14_CANDIDATE_FLOOR, select_wd14_tags
from ..security import decrypt_secret, encrypt_secret

DEFAULT_HF_SPACE_SLUG = "SmilingWolf/wd-tagger"
DEFAULT_HF_SPACE_URL = f"https://huggingface.co/spaces/{DEFAULT_HF_SPACE_SLUG}"

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SLUG_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]{0,95})/([A-Za-z0-9][A-Za-z0-9._-]{0,95})$")
_HF_SPACE_PATH_RE = re.compile(r"^/spaces/([A-Za-z0-9][A-Za-z0-9._-]{0,95})/([A-Za-z0-9][A-Za-z0-9._-]{0,95})/?$")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{4,}", re.IGNORECASE)
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{8,}\b")
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class HfSpaceReverseError(RuntimeError):
    """Structured error raised by Hugging Face Space WD14 operations."""

    def __init__(self, code: str, message: str, status_code: int = 502):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class HfSpaceCancelled(HfSpaceReverseError):
    """Raised when an in-flight HF Space request is cancelled by the user."""

    def __init__(self) -> None:
        super().__init__("HF_SPACE_CANCELLED", "云端反推已取消", 499)


def redact_hf_text(text: Any, *, token: str | None = None, max_len: int = 300) -> str:
    value = str(text or "").strip()
    if not value:
        return ""
    if token and len(token) >= 4:
        value = value.replace(token, "[REDACTED]")
    value = _BEARER_RE.sub(r"\1[REDACTED]", value)
    value = _HF_TOKEN_RE.sub("hf_[REDACTED]", value)
    if len(value) > max_len:
        value = value[: max_len - 1] + "…"
    return value


def mask_hf_token(token: str | None) -> str | None:
    if not isinstance(token, str) or not token.strip():
        return None
    raw = token.strip()
    if len(raw) <= 8:
        return "****"
    return f"{raw[:5]}****{raw[-4:]}"


def normalize_hf_space_url(raw: Any) -> str:
    """Normalize a custom HF Space URL/slug. Empty string means use official default."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("Hugging Face Space 地址格式无效")
    text = raw.strip()
    if not text:
        return ""
    if _CONTROL_RE.search(text):
        raise ValueError("Hugging Face Space 地址包含非法字符")
    if len(text) > 512:
        raise ValueError("Hugging Face Space 地址过长")

    slug_match = _SLUG_RE.match(text)
    if slug_match:
        return f"https://huggingface.co/spaces/{slug_match.group(1)}/{slug_match.group(2)}"

    value = text.rstrip("/")
    parsed = urlsplit(value)
    scheme = parsed.scheme.lower()
    if scheme not in {"https", "http"} or not parsed.netloc or not parsed.hostname:
        raise ValueError(
            "Space 地址格式无效，可填写如 https://huggingface.co/spaces/SmilingWolf/wd-tagger 或 SmilingWolf/wd-tagger"
        )
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Space 地址不能包含用户名、密码、查询参数或锚点")
    host = parsed.hostname.lower()
    if scheme == "http" and host not in _LOCAL_HOSTS:
        raise ValueError("非本机 Space 地址必须使用 HTTPS")

    if host in {"huggingface.co", "www.huggingface.co", "hf.co"}:
        match = _HF_SPACE_PATH_RE.match(parsed.path or "")
        if not match:
            raise ValueError("Hugging Face Space 地址应为 https://huggingface.co/spaces/<用户>/<Space名称>")
        return f"https://huggingface.co/spaces/{match.group(1)}/{match.group(2)}"

    return value


def parse_hf_space_slug(space_url: str) -> tuple[str, str] | None:
    parsed = urlsplit((space_url or "").strip())
    if (parsed.hostname or "").lower() not in {"huggingface.co", "www.huggingface.co", "hf.co"}:
        return None
    match = _HF_SPACE_PATH_RE.match(parsed.path or "")
    if not match:
        return None
    return match.group(1), match.group(2)


def fallback_hf_runtime_url(owner: str, space: str) -> str:
    o = re.sub(r"[^a-z0-9-]+", "-", owner.lower()).strip("-")
    s = re.sub(r"[^a-z0-9-]+", "-", space.lower()).strip("-")
    return f"https://{o}-{s}.hf.space"


def _config_id(owner_id: str) -> str:
    return "hf-reverse:" + hashlib.sha256(owner_id.encode("utf-8")).hexdigest()[:48]


def _load_raw_config(st, owner_id: str) -> dict[str, Any] | None:
    return st.get("provider_credentials", _config_id(owner_id), owner_id)


def _extract_secret(row: dict[str, Any] | None) -> dict[str, Any]:
    if not row or not row.get("encrypted_secret"):
        return {}
    try:
        parsed = json.loads(decrypt_secret(row["encrypted_secret"]))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def get_public_config(st, owner_id: str) -> dict[str, Any]:
    row = _load_raw_config(st, owner_id)
    secret = _extract_secret(row)
    token = str(secret.get("hf_token") or "").strip()
    custom_url = str(row.get("space_url") or "").strip() if row else ""
    effective = custom_url or DEFAULT_HF_SPACE_URL
    return {
        "default_space_url": DEFAULT_HF_SPACE_URL,
        "space_url": custom_url,
        "effective_space_url": effective,
        "is_custom_space": bool(custom_url and custom_url.rstrip("/") != DEFAULT_HF_SPACE_URL),
        "hf_token_configured": bool(token),
        "hf_token_hint": mask_hf_token(token),
        "last_checked": row.get("last_checked") if row else None,
    }


def get_runtime_config(st, owner_id: str) -> tuple[str, str | None, bool]:
    row = _load_raw_config(st, owner_id)
    secret = _extract_secret(row)
    token = str(secret.get("hf_token") or "").strip() or None
    custom_url = str(row.get("space_url") or "").strip() if row else ""
    effective = custom_url or DEFAULT_HF_SPACE_URL
    is_custom = bool(custom_url and custom_url.rstrip("/") != DEFAULT_HF_SPACE_URL)
    return effective, token, is_custom


def save_config(st, owner_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("配置参数格式无效")
    existing = _load_raw_config(st, owner_id)
    existing_secret = _extract_secret(existing)
    existing_token = str(existing_secret.get("hf_token") or "").strip()

    if payload.get("reset_defaults"):
        if existing:
            st.delete("provider_credentials", _config_id(owner_id), owner_id)
        return get_public_config(st, owner_id)

    if "space_url" in payload:
        space_url = normalize_hf_space_url(payload.get("space_url"))
    else:
        space_url = str((existing or {}).get("space_url") or "").strip()
    if space_url.rstrip("/") == DEFAULT_HF_SPACE_URL:
        space_url = ""

    if payload.get("clear_token"):
        token = ""
    elif "hf_token" in payload and payload.get("hf_token") is not None:
        raw_token = payload.get("hf_token")
        if not isinstance(raw_token, str):
            raise ValueError("HF Token 必须是字符串")
        candidate = raw_token.strip()
        if candidate:
            if _CONTROL_RE.search(candidate) or len(candidate) > 512:
                raise ValueError("HF Token 格式无效")
            token = candidate
        else:
            token = existing_token
    else:
        token = existing_token

    if not space_url and not token:
        if existing:
            st.delete("provider_credentials", _config_id(owner_id), owner_id)
        return get_public_config(st, owner_id)

    encrypted = encrypt_secret(json.dumps({"hf_token": token})) if token else None
    same_target = (existing or {}).get("space_url", "") == space_url and existing_token == token
    record = {
        "kind": "hf_reverse_wd14",
        "space_url": space_url,
        "encrypted_secret": encrypted,
        "last_checked": existing.get("last_checked") if (existing and same_target) else None,
    }
    if existing:
        st.update("provider_credentials", _config_id(owner_id), record, owner_id)
    else:
        st.create("provider_credentials", owner_id, record, record_id=_config_id(owner_id))
    return get_public_config(st, owner_id)


def _normalize_raw_tag_name(raw_name: str) -> str:
    text = str(raw_name or "").strip()
    if not text:
        return ""
    text = text.replace("\\(", "(").replace("\\)", ")")
    if " " in text and "_" not in text:
        return text.replace(" ", "_")
    return text


def _extract_label_scores(payload: Any) -> list[tuple[str, float]]:
    """Extract (tag_name, score) pairs from a Gradio Label output or dict."""
    items: list[tuple[str, float]] = []
    if isinstance(payload, dict):
        confidences = payload.get("confidences")
        if isinstance(confidences, list):
            for entry in confidences:
                if not isinstance(entry, dict):
                    continue
                label = entry.get("label")
                conf = entry.get("confidence")
                if isinstance(label, str) and isinstance(conf, (int, float)) and not isinstance(conf, bool):
                    items.append((label, float(conf)))
            return items
        for key, val in payload.items():
            if isinstance(key, str) and isinstance(val, (int, float)) and not isinstance(val, bool):
                items.append((key, float(val)))
    return items


class HfSpaceWdTaggerClient:
    """HTTP client for SmilingWolf/wd-tagger Gradio Space (Gradio 4 & 5 compatible)."""

    def __init__(
        self,
        space_url: str = DEFAULT_HF_SPACE_URL,
        *,
        hf_token: str | None = None,
        timeout_seconds: float = 90.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        normalized = normalize_hf_space_url(space_url) or DEFAULT_HF_SPACE_URL
        self.space_url = normalized
        self.hf_token = (hf_token or "").strip() or None
        self.timeout_seconds = float(timeout_seconds)
        headers: dict[str, str] = {"User-Agent": "ColabGPUStudio/wd-tagger-client"}
        if self.hf_token:
            headers["Authorization"] = f"Bearer {self.hf_token}"
        self._client = httpx.Client(
            headers=headers,
            timeout=httpx.Timeout(connect=15.0, read=self.timeout_seconds, write=30.0, pool=15.0),
            follow_redirects=True,
            transport=transport,
        )

    def __enter__(self) -> "HfSpaceWdTaggerClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _err(self, code: str, message: str, status_code: int = 502) -> HfSpaceReverseError:
        return HfSpaceReverseError(code, redact_hf_text(message, token=self.hf_token), status_code)

    def resolve_runtime_url(self) -> str:
        slug = parse_hf_space_slug(self.space_url)
        if not slug:
            return self.space_url.rstrip("/")
        owner, space = slug
        meta_url = f"https://huggingface.co/api/spaces/{owner}/{space}"
        try:
            resp = self._client.get(meta_url, timeout=12.0)
        except httpx.HTTPError:
            return fallback_hf_runtime_url(owner, space)
        if resp.status_code in {401, 403}:
            raise self._err(
                "HF_SPACE_AUTH_FAILED",
                "Hugging Face Space 鉴权失败：若为私有 Space，请在「设置」中填写有效的 HF Token",
                401,
            )
        if resp.status_code == 404:
            raise self._err("HF_SPACE_NOT_FOUND", f"未找到 Hugging Face Space：{owner}/{space}", 404)
        if resp.status_code == 200:
            try:
                body = resp.json()
            except ValueError:
                body = None
            if isinstance(body, dict):
                host = body.get("host")
                if isinstance(host, str) and host.startswith("https://"):
                    return host.rstrip("/")
                runtime = body.get("runtime")
                if isinstance(runtime, dict) and runtime.get("stage") in {"RUNTIME_ERROR", "BUILD_ERROR"}:
                    raise self._err(
                        "HF_SPACE_UNAVAILABLE",
                        f"目标 Hugging Face Space 当前状态异常（{runtime.get('stage')}）",
                        502,
                    )
        return fallback_hf_runtime_url(owner, space)

    def _probe_info(self, runtime_url: str) -> tuple[str, dict[str, Any]]:
        last_status = 0
        for prefix in ("/gradio_api", ""):
            url = f"{runtime_url}{prefix}/info"
            try:
                resp = self._client.get(url, timeout=20.0)
            except httpx.TimeoutException as exc:
                raise self._err("HF_SPACE_TIMEOUT", "连接 Hugging Face Space 超时，可能正在冷启动或网络受限", 504) from exc
            except httpx.HTTPError as exc:
                raise self._err("HF_SPACE_UNREACHABLE", f"无法连接 Hugging Face Space：{exc}", 502) from exc
            last_status = resp.status_code
            if resp.status_code in {401, 403}:
                raise self._err(
                    "HF_SPACE_AUTH_FAILED",
                    "Hugging Face Space 拒绝访问，请检查 HF Token 权限",
                    401,
                )
            if resp.status_code == 200:
                try:
                    data = resp.json()
                except ValueError:
                    data = None
                if isinstance(data, dict) and (
                    "named_endpoints" in data or "unnamed_endpoints" in data
                ):
                    return prefix, data
        if last_status == 503:
            raise self._err("HF_SPACE_SLEEPING", "Hugging Face Space 正在休眠或启动中，请稍后重试", 503)
        raise self._err(
            "HF_SPACE_INVALID_API",
            f"目标地址不是有效的 Gradio WD Tagger Space（HTTP {last_status or 'error'}）",
            502,
        )

    def test_connection(self) -> dict[str, Any]:
        runtime_url = self.resolve_runtime_url()
        prefix, info = self._probe_info(runtime_url)
        named = info.get("named_endpoints") if isinstance(info.get("named_endpoints"), dict) else {}
        has_predict = "/predict" in named
        if not has_predict:
            raise self._err(
                "HF_SPACE_PREDICT_MISSING",
                "已连通 Gradio 服务，但未检测到 /predict 接口，请确认地址为 wd-tagger Space",
                502,
            )
        return {
            "space_url": self.space_url,
            "runtime_url": runtime_url,
            "api_prefix": prefix or "/",
            "has_predict": True,
            "checked_at": utc_isoformat(utcnow()),
        }

    def _upload_image(self, runtime_url: str, api_prefix: str, image_bytes: bytes) -> str:
        url = f"{runtime_url}{api_prefix}/upload"
        try:
            resp = self._client.post(
                url,
                files={"files": ("image.jpg", image_bytes, "image/jpeg")},
                timeout=30.0,
            )
        except httpx.TimeoutException as exc:
            raise self._err("HF_SPACE_TIMEOUT", "上传图片到 Hugging Face Space 超时", 504) from exc
        except httpx.HTTPError as exc:
            raise self._err("HF_SPACE_UPLOAD_FAILED", f"上传图片到 Hugging Face Space 失败：{exc}", 502) from exc
        if resp.status_code in {401, 403}:
            raise self._err("HF_SPACE_AUTH_FAILED", "Hugging Face Space 鉴权失败，请检查 HF Token", 401)
        if resp.status_code == 429:
            raise self._err("HF_SPACE_RATE_LIMITED", "Hugging Face Space 请求限流，请稍后重试或改用 Colab", 429)
        if resp.status_code != 200:
            raise self._err(
                "HF_SPACE_UPLOAD_FAILED",
                f"上传图片到 Hugging Face Space 失败（HTTP {resp.status_code}）",
                502,
            )
        try:
            uploaded = resp.json()
        except ValueError as exc:
            raise self._err("HF_SPACE_UPLOAD_FAILED", "Space 上传响应格式无效", 502) from exc
        if not isinstance(uploaded, list) or not uploaded or not isinstance(uploaded[0], str):
            raise self._err("HF_SPACE_UPLOAD_FAILED", "Space 未返回有效图片路径", 502)
        return uploaded[0]

    def _call_predict(
        self,
        runtime_url: str,
        api_prefix: str,
        uploaded_path: str,
        model_repo: str,
        fetch_gen_floor: float,
        fetch_char_floor: float,
    ) -> str:
        url = f"{runtime_url}{api_prefix}/call/predict"
        body = {
            "data": [
                {"path": uploaded_path, "meta": {"_type": "gradio.FileData"}},
                model_repo,
                round(fetch_gen_floor, 4),
                False,
                round(fetch_char_floor, 4),
                False,
            ]
        }
        try:
            resp = self._client.post(url, json=body, timeout=30.0)
        except httpx.TimeoutException as exc:
            raise self._err("HF_SPACE_TIMEOUT", "提交 Hugging Face Space 推理请求超时", 504) from exc
        except httpx.HTTPError as exc:
            raise self._err("HF_SPACE_PREDICT_FAILED", f"调用 Hugging Face Space 推理失败：{exc}", 502) from exc
        if resp.status_code in {401, 403}:
            raise self._err("HF_SPACE_AUTH_FAILED", "Hugging Face Space 鉴权失败，请检查 HF Token", 401)
        if resp.status_code == 429:
            raise self._err("HF_SPACE_RATE_LIMITED", "Hugging Face Space 当前限流或配额耗尽，请稍后重试或改用 Colab", 429)
        if resp.status_code != 200:
            raise self._err(
                "HF_SPACE_PREDICT_FAILED",
                f"Hugging Face Space 提交推理失败（HTTP {resp.status_code}）",
                502,
            )
        try:
            parsed = resp.json()
        except ValueError as exc:
            raise self._err("HF_SPACE_PREDICT_FAILED", "Space 推理响应格式无效", 502) from exc
        event_id = parsed.get("event_id") if isinstance(parsed, dict) else None
        if not isinstance(event_id, str) or not event_id.strip():
            raise self._err("HF_SPACE_PREDICT_FAILED", "Space 未返回推理事件编号", 502)
        return event_id.strip()

    def _stream_result(
        self,
        runtime_url: str,
        api_prefix: str,
        event_id: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> list[Any]:
        url = f"{runtime_url}{api_prefix}/call/predict/{event_id}"
        current_event = ""
        data_lines: list[str] = []

        def _flush_event() -> list[Any] | None:
            nonlocal current_event, data_lines
            event_name = current_event.strip()
            raw_data = "\n".join(data_lines).strip()
            current_event = ""
            data_lines = []
            if event_name == "complete":
                try:
                    parsed = json.loads(raw_data)
                except ValueError as exc:
                    raise self._err("HF_SPACE_RESULT_INVALID", "Space 返回的推理结果无法解析", 502) from exc
                if not isinstance(parsed, list):
                    raise self._err("HF_SPACE_RESULT_INVALID", "Space 返回的推理结果格式异常", 502)
                return parsed
            if event_name == "error":
                detail = raw_data
                try:
                    parsed_err = json.loads(raw_data)
                    if isinstance(parsed_err, dict):
                        detail = str(parsed_err.get("message") or parsed_err.get("error") or detail)
                    elif isinstance(parsed_err, str):
                        detail = parsed_err
                except ValueError:
                    pass
                lowered = detail.lower()
                if "quota" in lowered or "rate" in lowered or "zerogpu" in lowered:
                    raise self._err(
                        "HF_SPACE_RATE_LIMITED",
                        "Hugging Face Space 配额已用尽或触发限流，请稍后重试、配置 HF Token 或改用 Colab",
                        429,
                    )
                raise self._err(
                    "HF_SPACE_PREDICT_FAILED",
                    f"Hugging Face Space 推理报错：{detail or '未知错误'}",
                    502,
                )
            return None

        try:
            with self._client.stream("GET", url, timeout=self.timeout_seconds) as resp:
                if resp.status_code in {401, 403}:
                    raise self._err("HF_SPACE_AUTH_FAILED", "Hugging Face Space 鉴权失败", 401)
                if resp.status_code == 429:
                    raise self._err("HF_SPACE_RATE_LIMITED", "Hugging Face Space 触发限流，请稍后重试或改用 Colab", 429)
                if resp.status_code != 200:
                    raise self._err(
                        "HF_SPACE_PREDICT_FAILED",
                        f"读取 Hugging Face Space 结果失败（HTTP {resp.status_code}）",
                        502,
                    )
                for line in resp.iter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        raise HfSpaceCancelled()
                    if line == "":
                        result = _flush_event()
                        if result is not None:
                            return result
                        continue
                    if line.startswith("event:"):
                        current_event = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip(" "))
                # Handle streams that end without a trailing blank line.
                result = _flush_event()
                if result is not None:
                    return result
        except HfSpaceReverseError:
            raise
        except httpx.TimeoutException as exc:
            raise self._err("HF_SPACE_TIMEOUT", "等待 Hugging Face Space 推理结果超时", 504) from exc
        except httpx.HTTPError as exc:
            raise self._err("HF_SPACE_PREDICT_FAILED", f"读取 Hugging Face Space 结果失败：{exc}", 502) from exc

        raise self._err("HF_SPACE_RESULT_INVALID", "Hugging Face Space 未返回完成事件，请重试", 502)

    def predict(
        self,
        image_bytes: bytes,
        *,
        model_repo: str,
        general_threshold: float,
        character_threshold: float,
        general_mcut: bool = False,
        character_mcut: bool = False,
        keep_rating: bool = False,
        replace_underscores: bool = True,
        on_progress: Callable[[float, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        started = time.monotonic()

        def _check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise HfSpaceCancelled()

        def _report(progress: float, detail: str) -> None:
            if on_progress is not None:
                on_progress(progress, detail)

        _check_cancel()
        _report(10.0, "正在连接 Hugging Face Space…")
        runtime_url = self.resolve_runtime_url()
        _check_cancel()
        api_prefix, _ = self._probe_info(runtime_url)
        _check_cancel()

        _report(28.0, "正在上传图片至 Hugging Face Space…")
        uploaded_path = self._upload_image(runtime_url, api_prefix, image_bytes)
        _check_cancel()

        fetch_gen_floor = min(WD14_CANDIDATE_FLOOR, max(0.0, float(general_threshold)))
        fetch_char_floor = min(WD14_CANDIDATE_FLOOR, max(0.0, float(character_threshold)))
        _report(52.0, "Hugging Face Space 推理中…")
        event_id = self._call_predict(
            runtime_url, api_prefix, uploaded_path, model_repo, fetch_gen_floor, fetch_char_floor
        )
        _check_cancel()
        outputs = self._stream_result(runtime_url, api_prefix, event_id, cancel_event=cancel_event)
        _check_cancel()

        if len(outputs) < 4:
            raise self._err("HF_SPACE_RESULT_INVALID", "Space 返回字段不完整，请确认目标为 wd-tagger", 502)

        rating_pairs = _extract_label_scores(outputs[1])
        char_pairs = _extract_label_scores(outputs[2])
        gen_pairs = _extract_label_scores(outputs[3])

        labels: list[dict[str, str]] = []
        probabilities: list[float] = []
        for raw_name, score in rating_pairs:
            name = _normalize_raw_tag_name(raw_name)
            if name:
                labels.append({"name": name, "category": "9"})
                probabilities.append(score)
        for raw_name, score in char_pairs:
            name = _normalize_raw_tag_name(raw_name)
            if name:
                labels.append({"name": name, "category": "4"})
                probabilities.append(score)
        for raw_name, score in gen_pairs:
            name = _normalize_raw_tag_name(raw_name)
            if name:
                labels.append({"name": name, "category": "0"})
                probabilities.append(score)

        selected = select_wd14_tags(
            labels,
            probabilities,
            {
                "general": general_threshold,
                "character": character_threshold,
                "general_mcut": general_mcut,
                "character_mcut": character_mcut,
                "keep_rating": keep_rating,
                "replace_underscores": replace_underscores,
            },
            general_prob_floor=fetch_gen_floor,
            character_prob_floor=fetch_char_floor,
        )
        elapsed = round(max(0.01, time.monotonic() - started), 3)
        return {
            **selected,
            "prompt_text": selected["tags_text"],
            "inference_seconds": elapsed,
        }


def test_hf_reverse_settings(
    st,
    owner_id: str,
    payload: dict[str, Any] | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    existing = _load_raw_config(st, owner_id)
    existing_secret = _extract_secret(existing)
    existing_token = str(existing_secret.get("hf_token") or "").strip()
    existing_url = str((existing or {}).get("space_url") or "").strip()

    if "space_url" in body:
        custom_url = normalize_hf_space_url(body.get("space_url"))
    else:
        custom_url = existing_url
    effective_url = custom_url or DEFAULT_HF_SPACE_URL

    if body.get("clear_token"):
        token = None
    elif isinstance(body.get("hf_token"), str) and body["hf_token"].strip():
        candidate = body["hf_token"].strip()
        if _CONTROL_RE.search(candidate) or len(candidate) > 512:
            raise ValueError("HF Token 格式无效")
        token = candidate
    else:
        token = existing_token or None

    with HfSpaceWdTaggerClient(effective_url, hf_token=token, timeout_seconds=25.0, transport=transport) as client:
        result = client.test_connection()

    if existing and (existing_url or DEFAULT_HF_SPACE_URL) == effective_url and (existing_token or None) == token:
        st.update("provider_credentials", _config_id(owner_id), {"last_checked": result["checked_at"]}, owner_id)
    return result
