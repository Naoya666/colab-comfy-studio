"""Reusable HTTP client for Colab GPU Studio agent workflows and CLI."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import mimetypes
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx


class StudioClientError(RuntimeError):
    """Structured error raised when a Studio API request fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        detail: Any = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.detail = detail
        self.retryable = retryable

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": self.message,
            "code": self.code,
            "status_code": self.status_code,
            "retryable": self.retryable,
            **({"detail": self.detail} if self.detail is not None else {}),
        }


DEFAULT_LARGE_SEED = 7525368325651798
_ST_PLACEHOLDER_MARKERS = ("%prompt%", "%negative_prompt%", "%nl%", "%seed%", "%width%", "%height%")


def has_st_placeholders(obj: Any) -> bool:
    """Return True if any string inside a ComfyUI API graph contains a SillyTavern placeholder."""
    if isinstance(obj, str):
        return any(marker in obj for marker in _ST_PLACEHOLDER_MARKERS)
    if isinstance(obj, dict):
        return any(has_st_placeholders(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_st_placeholders(item) for item in obj)
    return False


def substitute_st_placeholders(
    graph: dict[str, Any],
    *,
    prompt: str = "a scenic landscape, detailed lighting",
    negative: str = "",
    nl: str | None = None,
    seed: int = 42,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, Any]:
    """Replace standard SillyTavern placeholders in a ComfyUI API graph copy."""
    text_map = {
        "%prompt%": prompt,
        "%negative_prompt%": negative,
        "%nl%": "\n" if nl is None else nl,
    }
    num_map: dict[str, int] = {"%seed%": int(seed)}
    if width is not None:
        num_map["%width%"] = int(width)
    if height is not None:
        num_map["%height%"] = int(height)

    def walk(val: Any) -> Any:
        if isinstance(val, str):
            if val in num_map:
                return num_map[val]
            if val in text_map:
                return text_map[val]
            out = val
            for marker, replacement in text_map.items():
                if marker in out:
                    out = out.replace(marker, replacement)
            for marker, num_val in num_map.items():
                if marker in out:
                    out = out.replace(marker, str(num_val))
            return out
        if isinstance(val, dict):
            return {k: walk(v) for k, v in val.items()}
        if isinstance(val, list):
            return [walk(item) for item in val]
        return val

    return walk(copy.deepcopy(graph))


def _safe_filename(name: str, fallback: str = "output.bin") -> str:
    cleaned = Path(name).name.replace("\0", "").strip()
    return cleaned if cleaned and cleaned not in {".", ".."} else fallback


def _unique_dest_path(dest_root: Path, filename: str) -> Path:
    """Return a non-colliding file path under dest_root, incrementing suffix when needed."""
    base = dest_root / filename
    if not base.exists():
        return base
    stem, suffix = base.stem, base.suffix
    counter = 1
    while True:
        candidate = dest_root / f"{stem}-{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _inspect_output_bytes(blob: bytes) -> dict[str, Any]:
    """Return size, SHA-256, and image dimensions (when blob is a decodable image)."""
    meta: dict[str, Any] = {
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
    }
    try:
        from PIL import Image

        with Image.open(io.BytesIO(blob)) as img:
            width, height = img.size
            if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
                meta["width"] = width
                meta["height"] = height
    except Exception:
        pass
    return meta


def normalize_native_workflow_path(name: str, *, ensure_json_ext: bool = True) -> str:
    """Validate and normalize a relative ComfyUI workflow path (e.g. 'sub/demo.json')."""
    if not isinstance(name, str):
        raise StudioClientError("工作流名称必须为字符串", code="CLI_INPUT")
    cleaned = name.strip().replace("\\", "/").lstrip("/")
    if ensure_json_ext and cleaned and not cleaned.lower().endswith(".json"):
        cleaned += ".json"
    if not cleaned or "\0" in cleaned or len(cleaned) > 255:
        raise StudioClientError(f"工作流路径无效：{name!r}", code="CLI_INPUT")
    parts = [p for p in cleaned.split("/") if p != ""]
    if (
        not parts
        or any(p in {".", ".."} or p.startswith(".") or len(p) > 120 for p in parts)
        or not parts[-1].lower().endswith(".json")
        or len(parts[-1]) <= 5
    ):
        raise StudioClientError(
            f"工作流路径无效（需为非隐藏 .json 相对路径，且不能含 ..）：{name!r}",
            code="CLI_INPUT",
        )
    return "/".join(parts)


def parse_workflow_ref(ref: str) -> dict[str, str]:
    """Parse '<source>:<path>' (default source='comfy') into {'source', 'path'}."""
    raw = (ref or "").strip()
    if not raw:
        raise StudioClientError("工作流引用不能为空，格式如 comfy:demo.json 或 warmup:demo.json", code="CLI_INPUT")
    if ":" in raw:
        source, _, path = raw.partition(":")
        source = source.strip().lower()
    else:
        source, path = "comfy", raw
    if source not in {"comfy", "warmup"}:
        raise StudioClientError(
            f"不支持的工作流来源 {source!r}，仅支持 comfy 或 warmup",
            code="CLI_INPUT",
        )
    return {"source": source, "path": normalize_native_workflow_path(path, ensure_json_ext=True)}


class StudioClient:
    """Thin synchronous client over Studio REST, Native ComfyUI, and Creation API endpoints."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.token = token.strip()
        self._owns_client = client is None
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout, follow_redirects=True)

    @classmethod
    def from_cli_config(
        cls,
        *,
        base_url: str | None = None,
        token: str | None = None,
        config_path: str | Path | None = None,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> StudioClient:
        """Create a StudioClient using CLI config (~/.config/colab-comfy-studio/cli.json) and env vars."""
        from .service import CONFIG_PATH, resolve_connection

        cfg_path = Path(config_path) if config_path is not None else CONFIG_PATH
        resolved_url, resolved_token = resolve_connection(
            base_url=base_url,
            token=token,
            config_path=cfg_path,
        )
        return cls(resolved_url, resolved_token, timeout=timeout, client=client)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> StudioClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if extra:
            headers.update(extra)
        return headers

    def _url(self, path: str) -> str:
        if path.startswith(("http://", "https://")):
            return path
        if not path.startswith("/"):
            path = "/" + path
        return path if not self._owns_client else f"{self.base_url}{path}"

    def _raise_for_response(self, resp: httpx.Response) -> None:
        if resp.is_success:
            return
        code = None
        message = f"HTTP {resp.status_code}"
        detail = None
        retryable = resp.status_code in {429, 502, 503, 504}
        try:
            payload = resp.json()
            if isinstance(payload, dict):
                err = payload.get("error")
                if isinstance(err, dict):
                    code = err.get("code") or err.get("type") or payload.get("code")
                    message = err.get("message") or payload.get("message") or message
                    detail = err.get("detail")
                    if "retryable" in err:
                        retryable = bool(err["retryable"])
                elif isinstance(err, str) and err.strip():
                    code = err.strip()
                    message = payload.get("message") if isinstance(payload.get("message"), str) else err.strip()
                    if isinstance(payload.get("detail"), (dict, list, str)):
                        detail = payload["detail"]
                elif isinstance(payload.get("detail"), str):
                    message = payload["detail"]
                elif isinstance(payload.get("message"), str):
                    message = payload["message"]
                    code = payload.get("code")
                if payload.get("node_errors"):
                    detail = {"node_errors": payload["node_errors"], **({"detail": detail} if detail else {})}
        except ValueError:
            text = resp.text.strip()
            if text:
                message = f"HTTP {resp.status_code}: {text[:300]}"
        raise StudioClientError(message, status_code=resp.status_code, code=code, detail=detail, retryable=retryable)

    def request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        files: Any = None,
        data: Any = None,
        headers: dict[str, str] | None = None,
        unwrap_envelope: bool = True,
        timeout: float | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "params": params,
            "headers": self._headers(headers),
        }
        if json_body is not None:
            kwargs["json"] = json_body
        if files is not None:
            kwargs["files"] = files
        if data is not None:
            kwargs["data"] = data
        if timeout is not None:
            kwargs["timeout"] = timeout
        try:
            resp = self._client.request(method, self._url(path), **kwargs)
        except httpx.HTTPError as exc:
            raise StudioClientError(
                f"网络请求失败（{type(exc).__name__}）：{exc}",
                code="HTTP_TRANSPORT_ERROR",
                retryable=True,
            ) from exc
        self._raise_for_response(resp)
        if not resp.content:
            return {}
        payload = resp.json()
        if unwrap_envelope and isinstance(payload, dict) and "data" in payload and "error" in payload:
            if payload["error"]:
                err = payload["error"]
                raise StudioClientError(
                    err.get("message") if isinstance(err, dict) else str(err),
                    status_code=resp.status_code,
                    code=err.get("code") if isinstance(err, dict) else None,
                    detail=err.get("detail") if isinstance(err, dict) else None,
                    retryable=bool(err.get("retryable")) if isinstance(err, dict) else False,
                )
            return payload["data"]
        return payload

    def request_bytes(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[bytes, str]:
        kwargs: dict[str, Any] = {"params": params, "headers": self._headers(headers)}
        if content is not None:
            kwargs["content"] = content
        if timeout is not None:
            kwargs["timeout"] = timeout
        try:
            resp = self._client.request(method, self._url(path), **kwargs)
        except httpx.HTTPError as exc:
            raise StudioClientError(
                f"网络请求失败（{type(exc).__name__}）：{exc}",
                code="HTTP_TRANSPORT_ERROR",
                retryable=True,
            ) from exc
        self._raise_for_response(resp)
        return resp.content, resp.headers.get("content-type", "application/octet-stream")

    # ── Core / Status / Projects ─────────────────────────────────────────────

    def health(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/health", unwrap_envelope=False)

    def me(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/me", unwrap_envelope=False)

    def settings(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/gpu/settings")

    def usage(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/gpu/usage")

    def list_projects(self) -> list[dict[str, Any]]:
        return self.request_json("GET", "/api/gpu/projects")

    def create_project(self, title: str) -> dict[str, Any]:
        return self.request_json("POST", "/api/gpu/projects", json_body={"title": title})

    def ensure_project(self, project_id: str | None = None, default_title: str = "Agent Studio") -> str:
        if project_id:
            return project_id
        projects = self.list_projects()
        active = [p for p in projects if not p.get("archived_at") and not p.get("system")]
        if active:
            return active[0]["id"]
        created = self.create_project(default_title)
        return created["id"]

    # ── Model Library (M1 & M2) ──────────────────────────────────────────────

    def list_model_library(
        self,
        *,
        model_type: str | None = None,
        query: str | None = None,
        state: str | None = None,
        architecture: str | None = None,
    ) -> dict[str, Any]:
        params = {}
        if model_type:
            params["model_type"] = model_type
        if query:
            params["q"] = query
        if state:
            params["state"] = state
        if architecture:
            params["architecture"] = architecture
        return self.request_json("GET", "/api/gpu/model-library", params=params or None)

    def inspect_workflow_models(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/api/gpu/model-library/inspect-workflow", json_body=payload)

    def deduplicate_model_library(self, *, dry_run: bool = True) -> dict[str, Any]:
        return self.request_json("POST", "/api/gpu/model-library/deduplicate", json_body={"dry_run": bool(dry_run)})

    def search_models(
        self,
        query: str = "",
        *,
        include_nsfw: bool = True,
        creator: str | None = None,
        source: str | None = None,
        model_type: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "q": query or "",
            "include_nsfw": "true" if include_nsfw else "false",
        }
        if creator:
            params["creator"] = creator
        if source:
            params["source"] = source
        if model_type:
            params["model_type"] = model_type
        if limit is not None:
            params["limit"] = int(limit)
        return self.request_json("GET", "/api/gpu/model-library/search", params=params)

    def resolve_model_url(self, url: str, *, model_type: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"url": url}
        if model_type:
            body["model_type"] = model_type
        return self.request_json("POST", "/api/gpu/model-library/resolve", json_body=body)

    def resolve_model_urls_batch(
        self,
        *,
        urls: list[str] | None = None,
        items: list[dict[str, Any]] | None = None,
        model_type: str | None = None,
        max_files_per_url: int | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if urls:
            body["urls"] = list(urls)
        if items:
            body["items"] = list(items)
        if model_type:
            body["model_type"] = model_type
        if max_files_per_url is not None:
            body["max_files_per_url"] = int(max_files_per_url)
        try:
            return self.request_json("POST", "/api/gpu/model-library/resolve-batch", json_body=body)
        except StudioClientError as exc:
            if exc.status_code not in {404, 405}:
                raise
        # Graceful client-side fallback when talking to an older Studio server.
        specs: list[dict[str, Any]] = []
        for entry in items or []:
            if isinstance(entry, dict) and entry.get("url"):
                specs.append(
                    {
                        "url": str(entry["url"]).strip(),
                        "model_type": entry.get("model_type") or entry.get("type") or model_type,
                    }
                )
        for u in urls or []:
            if isinstance(u, str) and u.strip():
                specs.append({"url": u.strip(), "model_type": model_type})
        if not specs:
            raise StudioClientError("请提供 urls 或 items 数组", code="CLI_INPUT")
        file_cap = max(1, min(int(max_files_per_url), 200)) if max_files_per_url is not None else 50
        results: list[dict[str, Any]] = []
        for spec in specs:
            try:
                res = self.resolve_model_url(spec["url"], model_type=spec.get("model_type"))
                files = res.get("files") if isinstance(res, dict) and isinstance(res.get("files"), list) else []
                results.append(
                    {
                        "url": spec["url"],
                        "ok": True,
                        "file_count": len(files),
                        "truncated": len(files) > file_cap,
                        "files": files[:file_cap],
                    }
                )
            except StudioClientError as item_exc:
                results.append({"url": spec["url"], "ok": False, "error": item_exc.message, "code": item_exc.code})
        ok_cnt = sum(1 for r in results if r.get("ok"))
        return {"summary": {"total": len(results), "ok": ok_cnt, "failed": len(results) - ok_cnt}, "results": results}

    def search_hf_files(
        self,
        *,
        repo_id: str | None = None,
        repo_ids: list[str] | None = None,
        query: str = "",
        filenames: list[str] | None = None,
        model_type: str | None = None,
        revision: str = "main",
        repo_type: str = "models",
        limit: int = 50,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "query": query or "",
            "revision": revision or "main",
            "repo_type": repo_type or "models",
            "limit": int(limit),
        }
        if repo_ids:
            body["repo_ids"] = list(repo_ids)
        elif repo_id:
            body["repo_id"] = repo_id
        if filenames:
            body["filenames"] = list(filenames)
        if model_type:
            body["model_type"] = model_type
        return self.request_json("POST", "/api/gpu/model-library/search-hf-files", json_body=body)

    def add_library_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/api/gpu/model-library", json_body=payload)

    def prepare_library_model(self, model_id: str, *, action: str = "prepare") -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/api/gpu/model-library/{model_id}/prepare",
            json_body={"action": action},
        )

    def cancel_model_task(self, task_id: str) -> dict[str, Any]:
        return self.request_json("POST", f"/api/gpu/model-library/tasks/{task_id}/cancel")

    def get_library_model(self, model_id: str) -> dict[str, Any]:
        return self.request_json("GET", f"/api/gpu/model-library/{model_id}")

    def list_model_tasks(self) -> list[dict[str, Any]]:
        data = self.request_json("GET", "/api/gpu/model-library/tasks")
        return data if isinstance(data, list) else data.get("items", [])

    def _find_model_task(self, model_id: str) -> dict[str, Any] | None:
        try:
            tasks = self.list_model_tasks()
        except StudioClientError:
            return None
        matching = [t for t in tasks if isinstance(t, dict) and t.get("model_id") == model_id]
        if not matching:
            return None
        active = [t for t in matching if t.get("state") in {"pending", "downloading", "verifying", "uploading"}]
        pool = active or matching
        pool.sort(key=lambda t: str(t.get("updated_at") or t.get("created_at") or ""), reverse=True)
        return pool[0]

    def wait_library_model(
        self,
        model_id: str,
        *,
        timeout: float = 1800.0,
        poll_interval: float = 3.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        terminal = {"ready", "failed", "cancelled"}
        while True:
            model = self.get_library_model(model_id)
            if on_progress:
                task = self._find_model_task(model_id)
                on_progress({**model, **({"task": task} if task is not None else {})})
            if model.get("state") in terminal:
                return model
            if time.monotonic() >= deadline:
                raise StudioClientError(
                    f"等待模型入库超时（当前状态：{model.get('state')}）",
                    code="WAIT_TIMEOUT",
                    detail=model,
                    retryable=True,
                )
            time.sleep(poll_interval)

    def wait_library_models(
        self,
        model_ids: list[str],
        *,
        timeout: float = 1800.0,
        poll_interval: float = 3.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Concurrently poll multiple model library records until all reach a terminal state."""
        ordered_ids = list(dict.fromkeys(str(mid).strip() for mid in model_ids if str(mid).strip()))
        deadline = time.monotonic() + timeout
        terminal = {"ready", "failed", "cancelled"}
        latest: dict[str, dict[str, Any]] = {}
        while True:
            tasks_by_model: dict[str, dict[str, Any]] = {}
            if on_progress:
                try:
                    tasks = self.list_model_tasks()
                except StudioClientError:
                    tasks = []
                for t in tasks:
                    if not isinstance(t, dict) or not t.get("model_id"):
                        continue
                    mid = str(t["model_id"])
                    prev = tasks_by_model.get(mid)
                    is_active = t.get("state") in {"pending", "downloading", "verifying", "uploading"}
                    prev_active = bool(prev and prev.get("state") in {"pending", "downloading", "verifying", "uploading"})
                    if prev is None or (is_active and not prev_active) or (
                        is_active == prev_active
                        and str(t.get("updated_at") or t.get("created_at") or "")
                        > str(prev.get("updated_at") or prev.get("created_at") or "")
                    ):
                        tasks_by_model[mid] = t

            for mid in ordered_ids:
                prev_row = latest.get(mid)
                if prev_row and prev_row.get("state") in terminal:
                    continue
                latest[mid] = self.get_library_model(mid)

            models_list = [latest[mid] for mid in ordered_ids if mid in latest]
            ready_cnt = sum(1 for m in models_list if m.get("state") == "ready")
            failed_cnt = sum(1 for m in models_list if m.get("state") == "failed")
            cancelled_cnt = sum(1 for m in models_list if m.get("state") == "cancelled")
            done_cnt = ready_cnt + failed_cnt + cancelled_cnt
            active_items = [
                {**m, **({"task": tasks_by_model[str(m.get("id"))]} if str(m.get("id")) in tasks_by_model else {})}
                for m in models_list
                if m.get("state") not in terminal
            ]
            if on_progress:
                on_progress(
                    {
                        "total": len(ordered_ids),
                        "ready": ready_cnt,
                        "failed": failed_cnt,
                        "cancelled": cancelled_cnt,
                        "active": active_items,
                    }
                )
            if done_cnt >= len(ordered_ids):
                return {
                    "all_ready": ready_cnt == len(ordered_ids),
                    "summary": {
                        "total": len(ordered_ids),
                        "ready": ready_cnt,
                        "failed": failed_cnt,
                        "cancelled": cancelled_cnt,
                    },
                    "models": models_list,
                }
            if time.monotonic() >= deadline:
                raise StudioClientError(
                    f"批量等待模型入库超时（已就绪 {ready_cnt}/{len(ordered_ids)}）",
                    code="WAIT_TIMEOUT",
                    detail={"models": models_list},
                    retryable=True,
                )
            time.sleep(poll_interval)

    # ── Native ComfyUI (M3) ──────────────────────────────────────────────────

    def native_status(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/gpu/native/status")

    def native_telemetry(self, *, refresh: bool = False) -> dict[str, Any]:
        return self.request_json("GET", "/api/gpu/native/telemetry", params={"refresh": "true"} if refresh else None)

    def native_start(
        self,
        payload: dict[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        return self.request_json(
            "POST",
            "/api/gpu/native/start",
            json_body=payload or {},
            headers={"Idempotency-Key": idempotency_key or f"native-start-{uuid.uuid4()}"},
        )

    def wait_native_ready(
        self,
        *,
        timeout: float = 600.0,
        poll_interval: float = 3.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            status = self.native_status()
            if on_progress:
                on_progress(status)
            if status.get("ready"):
                return status
            job = status.get("job") if isinstance(status.get("job"), dict) else {}
            state = status.get("state") or job.get("state")
            if state in {"failed", "cancelled"}:
                raise StudioClientError(
                    status.get("error") or job.get("error_message") or f"原生 ComfyUI 启动失败：{state}",
                    code=status.get("error_code") or job.get("error_code") or "NATIVE_START_FAILED",
                    detail=status,
                )
            if time.monotonic() >= deadline:
                raise StudioClientError("等待原生 ComfyUI 就绪超时", code="WAIT_TIMEOUT", detail=status, retryable=True)
            time.sleep(poll_interval)

    def native_prep_models(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/api/gpu/native/model-preparation", json_body=payload)

    def native_prep_status(self, ident: str) -> dict[str, Any]:
        return self.request_json("GET", f"/api/gpu/native/model-preparation/{ident}")

    def wait_native_prep(
        self,
        ident: str,
        *,
        timeout: float = 900.0,
        poll_interval: float = 3.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        terminal = {"ready", "completed", "failed", "cancelled", "partial_disk_limit"}
        while True:
            status = self.native_prep_status(ident)
            if on_progress:
                on_progress(status)
            if status.get("state") in terminal:
                return status
            if time.monotonic() >= deadline:
                raise StudioClientError("等待原生模型预热超时", code="WAIT_TIMEOUT", detail=status, retryable=True)
            time.sleep(poll_interval)

    def native_free_memory(self, *, unload_models: bool = True, free_memory: bool = True) -> dict[str, Any]:
        return self.request_json(
            "POST",
            "/api/gpu/native/free-memory",
            json_body={"unload_models": unload_models, "free_memory": free_memory},
        )

    def native_restart(
        self,
        instance_id: str | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        target_id = instance_id
        if not target_id:
            status = self.native_status()
            target_id = status.get("instance_id")
        if not target_id:
            raise StudioClientError("当前没有可重启的原生 ComfyUI 实例（缺少 instance_id）", code="NATIVE_NOT_READY")
        return self.request_json(
            "POST",
            "/api/gpu/native/restart",
            json_body={"instance_id": str(target_id)},
            headers={"Idempotency-Key": idempotency_key or f"native-restart-{uuid.uuid4()}"},
        )

    def native_workflows_list(self, *, refresh: bool = False) -> dict[str, Any]:
        try:
            return self.request_json(
                "GET",
                "/api/gpu/native/workflows",
                params={"refresh": "true"} if refresh else None,
            )
        except StudioClientError as exc:
            if exc.code != "NATIVE_NOT_LOCAL":
                raise
        # Fallback for drive_mount mode: list via ComfyUI userdata API.
        try:
            raw = self.request_json(
                "GET",
                "/comfy/native/v2/userdata",
                params={"path": "workflows"},
                unwrap_envelope=False,
            )
        except StudioClientError as exc:
            if exc.status_code != 404:
                raise
            raw = self.request_json(
                "GET",
                "/comfy/native/userdata",
                params={"dir": "workflows"},
                unwrap_envelope=False,
            )
        items: list[dict[str, Any]] = []
        if isinstance(raw, list):
            for entry in raw:
                if isinstance(entry, str) and entry.lower().endswith(".json"):
                    items.append({"source": "comfy", "path": entry.removeprefix("workflows/")})
                elif isinstance(entry, dict):
                    if entry.get("type") not in {None, "file"}:
                        continue
                    rel = str(entry.get("path") or entry.get("name") or "").removeprefix("workflows/")
                    if rel.lower().endswith(".json"):
                        items.append(
                            {
                                "source": "comfy",
                                "path": rel,
                                **({"size": entry["size"]} if entry.get("size") is not None else {}),
                                **({"modified_at": entry["modified"]} if entry.get("modified") is not None else {}),
                            }
                        )
        return {"workflows": items, "via": "userdata"}

    def native_workflows_pull(self, name: str) -> tuple[bytes, dict[str, Any]]:
        rel = normalize_native_workflow_path(name, ensure_json_ext=True)
        encoded = quote(f"workflows/{rel}", safe="")
        raw, content_type = self.request_bytes("GET", f"/comfy/native/userdata/{encoded}")
        digest = hashlib.sha256(raw).hexdigest()
        return raw, {"path": rel, "size": len(raw), "sha256": digest, "content_type": content_type}

    def native_workflows_push(
        self,
        name: str,
        raw_bytes: bytes,
        *,
        overwrite: bool = False,
        refresh: bool = True,
        via_userdata: bool = False,
        sync_local: str | Path | None = None,
    ) -> dict[str, Any]:
        rel = normalize_native_workflow_path(name, ensure_json_ext=True)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise StudioClientError(f"工作流文件不是有效的 UTF-8 JSON：{exc}", code="CLI_INPUT") from exc
        if not isinstance(parsed, dict):
            raise StudioClientError("工作流 JSON 顶层必须是对象", code="CLI_INPUT")

        local_sha = hashlib.sha256(raw_bytes).hexdigest()
        used_via = "control_plane"
        saved_meta: dict[str, Any] = {}
        saved_source = "comfy"

        if not via_userdata:
            try:
                res = self.request_json(
                    "POST",
                    "/api/gpu/native/workflows",
                    json_body={"name": rel, "workflow": parsed, "overwrite": overwrite},
                )
                saved_meta = res.get("workflow") if isinstance(res, dict) and isinstance(res.get("workflow"), dict) else (res if isinstance(res, dict) else {})
                saved_source = str(saved_meta.get("source") or "comfy")
                if saved_meta.get("path"):
                    rel = str(saved_meta["path"])
            except StudioClientError as exc:
                if exc.code != "NATIVE_NOT_LOCAL":
                    raise
                via_userdata = True

        if via_userdata:
            used_via = "userdata"
            saved_source = "comfy"
            encoded = quote(f"workflows/{rel}", safe="")
            self.request_bytes(
                "POST",
                f"/comfy/native/userdata/{encoded}",
                params={"overwrite": "true" if overwrite else "false", "full_info": "true"},
                content=raw_bytes,
                headers={"Content-Type": "application/json"},
            )
            saved_meta = {"source": "comfy", "path": rel, "size": len(raw_bytes)}

        readback: dict[str, Any] | None = None
        synced_local = False
        if saved_source == "comfy":
            rb_bytes, rb_meta = self.native_workflows_pull(rel)
            try:
                rb_parsed = json.loads(rb_bytes.decode("utf-8"))
                json_match = rb_parsed == parsed
            except (UnicodeDecodeError, ValueError):
                json_match = False
            exact_match = rb_meta["sha256"] == local_sha
            normalized_match = rb_bytes.rstrip(b"\r\n") == raw_bytes.rstrip(b"\r\n")
            if sync_local is not None and json_match and not exact_match:
                sync_path = Path(sync_local)
                sync_path.write_bytes(rb_bytes)
                raw_bytes = rb_bytes
                local_sha = rb_meta["sha256"]
                exact_match = True
                normalized_match = True
                synced_local = True
            readback = {
                "size": rb_meta["size"],
                "sha256": rb_meta["sha256"],
                "exact_bytes_match": exact_match,
                "normalized_bytes_match": normalized_match,
                "trailing_newline_only_diff": (not exact_match) and normalized_match,
                "json_equal": json_match,
            }

        refreshed_count: int | None = None
        if refresh:
            try:
                listed = self.native_workflows_list(refresh=True)
                refreshed_count = len(listed.get("workflows") or [])
            except StudioClientError:
                refreshed_count = None

        verified = bool(readback.get("json_equal")) if readback is not None else True
        return {
            "verified": verified,
            "source": saved_source,
            "path": rel,
            "via": used_via,
            "local_size": len(raw_bytes),
            "local_sha256": local_sha,
            **({"synced_local": True} if synced_local else {}),
            "workflow": saved_meta,
            "readback": readback,
            **({"refreshed_workflow_count": refreshed_count} if refreshed_count is not None else {}),
        }

    def native_object_info(
        self,
        node: str | None = None,
        *,
        nodes: list[str] | None = None,
    ) -> dict[str, Any]:
        targets = [n for n in (nodes or []) if isinstance(n, str) and n.strip()]
        if node and node.strip():
            targets = [node.strip(), *[n for n in targets if n != node.strip()]]
        if not targets:
            return self.request_json("GET", "/comfy/native/object_info", unwrap_envelope=False)
        if len(targets) == 1:
            encoded = quote(targets[0], safe="")
            return self.request_json("GET", f"/comfy/native/object_info/{encoded}", unwrap_envelope=False)
        merged: dict[str, Any] = {}
        for cls in targets:
            encoded = quote(cls, safe="")
            part = self.request_json("GET", f"/comfy/native/object_info/{encoded}", unwrap_envelope=False)
            if isinstance(part, dict):
                merged.update(part)
        return merged

    def native_plugins(self, *, include_live: bool = True) -> dict[str, Any]:
        studio_plugins = self.request_json("GET", "/api/gpu/native/plugins")
        result: dict[str, Any] = {
            "studio": studio_plugins,
            "offline": bool(studio_plugins.get("offline")) if isinstance(studio_plugins, dict) else False,
        }
        if not include_live:
            return result
        if isinstance(studio_plugins, dict) and studio_plugins.get("offline"):
            result["live_installed"] = None
            return result
        live_data = None
        live_error = None
        for ep in ("/comfy/native/v2/customnode/installed", "/comfy/native/customnode/installed"):
            try:
                live_data = self.request_json("GET", ep, unwrap_envelope=False)
                result["live_source"] = ep.removeprefix("/comfy/native")
                break
            except StudioClientError as exc:
                live_error = exc.to_dict()
                if exc.status_code != 404:
                    break
        result["live_installed"] = live_data
        if live_data is None and live_error is not None:
            result["live_error"] = live_error
        return result

    def native_logs(self, *, tail: int = 200, raw: bool = False) -> dict[str, Any]:
        tail_n = max(1, int(tail))
        try:
            payload = self.request_json("GET", "/comfy/native/internal/logs/raw", unwrap_envelope=False)
            if isinstance(payload, dict) and isinstance(payload.get("entries"), list):
                entries = payload["entries"]
                all_lines: list[str] = []
                for entry in entries:
                    if isinstance(entry, dict):
                        ts = str(entry.get("t") or "").strip()
                        msg = str(entry.get("m") or "")
                        for part in msg.splitlines() or [""]:
                            all_lines.append(f"{ts} {part}".rstrip() if ts else part.rstrip())
                    else:
                        all_lines.append(str(entry).rstrip())
                sliced = all_lines[-tail_n:]
                out: dict[str, Any] = {
                    "source": "/internal/logs/raw",
                    "total_lines": len(all_lines),
                    "returned_lines": len(sliced),
                    "lines": sliced,
                }
                if raw:
                    out["entries"] = entries[-tail_n:]
                return out
        except StudioClientError as exc:
            if exc.status_code not in {404, 405}:
                raise
        blob, _ = self.request_bytes("GET", "/comfy/native/internal/logs")
        text = blob.decode("utf-8", errors="replace")
        all_lines = text.splitlines()
        sliced = all_lines[-tail_n:]
        return {
            "source": "/internal/logs",
            "total_lines": len(all_lines),
            "returned_lines": len(sliced),
            "lines": sliced,
        }

    def native_queue(self) -> dict[str, Any]:
        return self.request_json("GET", "/comfy/native/queue", unwrap_envelope=False)

    def native_queue_update(self, *, clear: bool = False, delete_ids: list[str] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if clear:
            body["clear"] = True
        if delete_ids:
            body["delete"] = list(delete_ids)
        if not body:
            raise StudioClientError("队列更新需要提供 clear=True 或 delete_ids", code="CLI_INPUT")
        return self.request_json("POST", "/comfy/native/queue", json_body=body, unwrap_envelope=False)

    def native_interrupt(self, prompt_id: str | None = None) -> dict[str, Any]:
        body = {"prompt_id": prompt_id} if prompt_id else {}
        return self.request_json("POST", "/comfy/native/interrupt", json_body=body, unwrap_envelope=False)

    def native_prompt(
        self,
        graph: dict[str, Any],
        *,
        client_id: str | None = None,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"prompt": graph}
        if client_id:
            body["client_id"] = client_id
        return self.request_json(
            "POST",
            "/comfy/native/prompt",
            json_body=body,
            unwrap_envelope=False,
            timeout=timeout,
        )

    def native_history(self, prompt_id: str | None = None, *, max_items: int | None = None) -> dict[str, Any]:
        if prompt_id:
            return self.request_json("GET", f"/comfy/native/history/{prompt_id}", unwrap_envelope=False)
        params = {"max_items": int(max_items)} if max_items is not None else None
        return self.request_json("GET", "/comfy/native/history", params=params, unwrap_envelope=False)

    def native_view(self, filename: str, *, subfolder: str = "", file_type: str = "output") -> tuple[bytes, str]:
        return self.request_bytes(
            "GET",
            "/comfy/native/view",
            params={"filename": filename, "subfolder": subfolder, "type": file_type},
        )

    def _inspect_queue_position(self, prompt_id: str) -> dict[str, Any]:
        try:
            q = self.native_queue()
        except StudioClientError:
            return {"state": "running"}
        running = q.get("queue_running") if isinstance(q, dict) and isinstance(q.get("queue_running"), list) else []
        pending = q.get("queue_pending") if isinstance(q, dict) and isinstance(q.get("queue_pending"), list) else []
        running_ids = [item[1] for item in running if isinstance(item, list) and len(item) >= 2]
        pending_ids = [item[1] for item in pending if isinstance(item, list) and len(item) >= 2]
        if prompt_id in running_ids:
            return {"state": "running", "queue_running": len(running), "queue_pending": len(pending)}
        if prompt_id in pending_ids:
            return {
                "state": "queued",
                "queue_position": pending_ids.index(prompt_id) + 1,
                "queue_running": len(running),
                "queue_pending": len(pending),
            }
        return {"state": "waiting", "queue_running": len(running), "queue_pending": len(pending)}

    def native_wait(
        self,
        prompt_id: str,
        *,
        out_dir: str | Path | None = None,
        timeout: float = 600.0,
        poll_interval: float = 2.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        started = time.monotonic()
        deadline = started + timeout
        entry = None
        while True:
            hist = self.native_history(prompt_id)
            if isinstance(hist, dict) and prompt_id in hist:
                entry = hist[prompt_id]
                break
            if on_progress:
                q_info = self._inspect_queue_position(prompt_id)
                on_progress({"prompt_id": prompt_id, "elapsed_s": round(time.monotonic() - started, 1), **q_info})
            if time.monotonic() >= deadline:
                raise StudioClientError(
                    f"等待原生任务 {prompt_id} 完成超时",
                    code="WAIT_TIMEOUT",
                    detail={"prompt_id": prompt_id},
                    retryable=True,
                )
            time.sleep(poll_interval)

        status = entry.get("status") if isinstance(entry, dict) else {}
        status_str = status.get("status_str") if isinstance(status, dict) else None
        messages = status.get("messages") if isinstance(status, dict) else []
        errors = [m[1] for m in (messages or []) if isinstance(m, list) and len(m) >= 2 and m[0] == "execution_error"]

        files: list[dict[str, Any]] = []
        outputs = entry.get("outputs") if isinstance(entry, dict) else {}
        if isinstance(outputs, dict):
            for node_id, node_out in outputs.items():
                if not isinstance(node_out, dict):
                    continue
                for category in ("images", "gifs", "videos", "audio"):
                    for item in node_out.get(category) or []:
                        if isinstance(item, dict) and item.get("filename"):
                            files.append(
                                {
                                    "node_id": str(node_id),
                                    "category": category,
                                    "filename": item["filename"],
                                    "subfolder": item.get("subfolder", ""),
                                    "type": item.get("type", "output"),
                                }
                            )

        saved_paths: list[str] = []
        if out_dir and files and status_str != "error":
            dest_root = Path(out_dir)
            dest_root.mkdir(parents=True, exist_ok=True)
            for idx, item in enumerate(files):
                blob, _ = self.native_view(item["filename"], subfolder=item["subfolder"], file_type=item["type"])
                fname = _safe_filename(item["filename"], f"native-{idx}.png")
                target = _unique_dest_path(dest_root, fname)
                target.write_bytes(blob)
                item["local_path"] = str(target.resolve())
                item.update(_inspect_output_bytes(blob))
                saved_paths.append(item["local_path"])

        return {
            "prompt_id": prompt_id,
            "status": status_str or ("error" if errors else "success"),
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "errors": errors,
            "outputs": files,
            "saved_paths": saved_paths,
        }

    def native_run(
        self,
        graph: dict[str, Any],
        *,
        out_dir: str | Path | None = None,
        timeout: float = 600.0,
        poll_interval: float = 2.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        submitted = self.native_prompt(graph)
        prompt_id = submitted.get("prompt_id")
        if not prompt_id:
            raise StudioClientError("原生 ComfyUI 未返回 prompt_id", detail=submitted)
        return self.native_wait(
            str(prompt_id),
            out_dir=out_dir,
            timeout=timeout,
            poll_interval=poll_interval,
            on_progress=on_progress,
        )

    # ── Native SillyTavern API (M3, High-Frequency) ──────────────────────────

    def native_api_settings(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/gpu/native/api-settings")

    def native_api_update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("PUT", "/api/gpu/native/api-settings", json_body=payload)

    def native_api_check(
        self,
        workflow: dict[str, Any],
        *,
        key_id: str | None = None,
        check_live_nodes: bool = True,
        generate_template: bool = False,
        placeholders: dict[str, bool] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "workflow": workflow,
            "check_live_nodes": check_live_nodes,
            "generate_template": generate_template,
        }
        if key_id:
            body["key_id"] = key_id
        if placeholders is not None:
            body["placeholders"] = placeholders
        return self.request_json("POST", "/api/gpu/native/api-check", json_body=body)

    def native_api_test(
        self,
        template_graph: dict[str, Any],
        *,
        prompt: str = "a quiet studio test scene",
        negative: str = "",
        nl: str | None = None,
        seed: int = 42,
        width: int | None = 1024,
        height: int | None = 1024,
        out_dir: str | Path | None = None,
        timeout: float = 600.0,
        poll_interval: float = 2.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        concrete = substitute_st_placeholders(
            template_graph, prompt=prompt, negative=negative, nl=nl, seed=seed, width=width, height=height
        )
        return self.native_run(
            concrete,
            out_dir=out_dir,
            timeout=timeout,
            poll_interval=poll_interval,
            on_progress=on_progress,
        )

    # ── Creation Workflows (M4) ──────────────────────────────────────────────

    def list_workflows(self, *, model_id: str | None = None) -> list[dict[str, Any]]:
        return self.request_json("GET", "/api/gpu/workflows", params={"model_id": model_id} if model_id else None)

    def workflow_schema(self, workflow_id: str) -> dict[str, Any]:
        return self.request_json("GET", f"/api/gpu/workflows/{workflow_id}/schema")

    def list_registered_models(self) -> list[dict[str, Any]]:
        return self.request_json("GET", "/api/gpu/models")

    def register_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/api/gpu/models/register", json_body=payload)

    def scaffold_workflow(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/api/gpu/workflows/scaffold", json_body=payload)

    def import_workflow(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/api/gpu/workflows/import", json_body=payload)

    def update_workflow_draft(self, workflow_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("PUT", f"/api/gpu/workflows/{workflow_id}/configuration", json_body=payload)

    def validate_workflow(self, workflow_id: str) -> dict[str, Any]:
        return self.request_json("POST", f"/api/gpu/workflows/{workflow_id}/validate")

    def upsert_workflow_draft(
        self,
        bundle: dict[str, Any],
        *,
        workflow_id: str | None = None,
        auto_validate: bool = True,
    ) -> dict[str, Any]:
        target_id = workflow_id
        inner = bundle["workflow"] if isinstance(bundle.get("workflow"), dict) else bundle
        manifest = inner.get("manifest") if isinstance(inner.get("manifest"), dict) else {}
        wf_key = inner.get("workflow_key") or manifest.get("workflow_key")
        wf_version = manifest.get("version")
        if not target_id and wf_key and wf_version is not None:
            for row in self.list_workflows():
                if (
                    row.get("workflow_key") == wf_key
                    and str(row.get("workflow_version")) == str(wf_version)
                    and row.get("state") in {"draft", "validated"}
                ):
                    target_id = row["id"]
                    break
        if target_id:
            payload = {
                "workflow_key": wf_key,
                "model_id": inner.get("model_id") or manifest.get("model_id") or "unconfigured",
                "manifest": manifest,
                "api_graph": inner.get("api_graph"),
                "object_info": inner.get("object_info"),
            }
            row = self.update_workflow_draft(target_id, payload)
            action = "updated"
        else:
            row = self.import_workflow(bundle)
            action = "imported"

        validation = None
        validation_error = None
        if auto_validate:
            try:
                validation = self.validate_workflow(row["id"])
            except StudioClientError as exc:
                validation_error = exc.to_dict()
        return {"action": action, "workflow": row, "validation": validation, "validation_error": validation_error}

    def workflow_dependencies(self, workflow_id: str) -> dict[str, Any]:
        return self.request_json("GET", f"/api/gpu/workflows/{workflow_id}/model-dependencies")

    def review_model(self, model_row_id: str, *, confirmed: bool = True, license_accepted: bool = True) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/api/gpu/models/{model_row_id}/review",
            json_body={"confirmed": confirmed, "license_accepted": license_accepted},
        )

    def review_workflow(self, workflow_id: str, *, confirmed: bool = True) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/api/gpu/workflows/{workflow_id}/review",
            json_body={"confirmed": confirmed},
        )

    def real_smoke(
        self,
        workflow_id: str,
        *,
        project_id: str,
        params: dict[str, Any] | None = None,
        asset_ids: list[str] | None = None,
        spec: dict[str, Any] | None = None,
        account_id: str | None = None,
        requested_instance_id: str | None = None,
        retain_after_smoke: bool = False,
        preserve_original_images: bool | None = None,
        max_allocation_attempts: int | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "confirmed": True,
            "project_id": project_id,
            "params": params or {},
            "asset_ids": asset_ids or [],
        }
        if spec:
            body["spec"] = spec
        if account_id:
            body["account_id"] = account_id
        if requested_instance_id and requested_instance_id.strip():
            body["requested_instance_id"] = requested_instance_id.strip()
        if retain_after_smoke:
            body["retain_after_smoke"] = True
        if preserve_original_images is not None:
            body["preserve_original_images"] = bool(preserve_original_images)
        if max_allocation_attempts is not None:
            body["max_allocation_attempts"] = int(max_allocation_attempts)
        return self.request_json(
            "POST",
            f"/api/gpu/workflows/{workflow_id}/real-smoke",
            json_body=body,
            headers={"Idempotency-Key": idempotency_key or f"smoke-{uuid.uuid4()}"},
        )

    def accept_smoke(self, workflow_id: str, job_id: str, *, confirmed: bool = True) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/api/gpu/workflows/{workflow_id}/accept-smoke",
            json_body={"job_id": job_id, "confirmed": confirmed},
        )

    def publish_workflow(self, workflow_id: str, *, confirmed: bool = True) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/api/gpu/workflows/{workflow_id}/publish",
            json_body={"confirmed": confirmed},
        )

    def delete_workflow(self, workflow_id: str) -> dict[str, Any]:
        return self.request_json("DELETE", f"/api/gpu/workflows/{workflow_id}")

    # ── Creation SillyTavern API (M5) ────────────────────────────────────────

    def creation_api_status(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/gpu/creation-api")

    def creation_api_template(
        self,
        workflow_id: str,
        *,
        include_prompt: bool = True,
        include_negative: bool = True,
        include_width: bool = True,
        include_height: bool = True,
        include_seed: bool = True,
        prompt_prefix: str = "",
        prompt_nl_position: str = "before",
        negative_prefix: str = "",
        keep_negative_base: bool = False,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if not include_prompt:
            params["include_prompt"] = "false"
        if not include_negative:
            params["include_negative"] = "false"
        if not include_width:
            params["include_width"] = "false"
        if not include_height:
            params["include_height"] = "false"
        if not include_seed:
            params["include_seed"] = "false"
        if prompt_prefix:
            params["prompt_prefix"] = prompt_prefix
        if prompt_nl_position and prompt_nl_position != "before":
            params["prompt_nl_position"] = prompt_nl_position
        if negative_prefix:
            params["negative_prefix"] = negative_prefix
        if keep_negative_base:
            params["keep_negative_base"] = "true"
        return self.request_json(
            "GET",
            f"/api/gpu/creation-api/workflows/{workflow_id}/template",
            params=params or None,
        )

    def creation_api_check(self, workflow: dict[str, Any], *, key_id: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"workflow": workflow}
        if key_id:
            body["key_id"] = key_id
        return self.request_json("POST", "/api/gpu/creation-api/check", json_body=body)

    def creation_api_update_key(self, key_id: str, *, name: str, workflow_ids: list[str]) -> dict[str, Any]:
        return self.request_json(
            "PUT",
            f"/api/gpu/creation-api/keys/{key_id}",
            json_body={"name": name, "workflow_ids": workflow_ids},
        )

    def creation_api_warmup(self, workflow_id: str) -> dict[str, Any]:
        return self.request_json("POST", "/api/gpu/creation-api/warmups", json_body={"workflow_id": workflow_id})

    def creation_api_warmup_status(self, job_id: str) -> dict[str, Any]:
        return self.request_json("GET", f"/api/gpu/creation-api/warmups/{job_id}")

    def creation_api_test(
        self,
        template_graph: dict[str, Any],
        *,
        prompt: str = "a quiet studio test scene",
        negative: str = "",
        nl: str | None = None,
        seed: int = 42,
        width: int | None = 1024,
        height: int | None = 1024,
        workflow_id: str | None = None,
        key_id: str | None = None,
        out_dir: str | Path | None = None,
        timeout: float = 600.0,
        poll_interval: float = 2.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        concrete = substitute_st_placeholders(
            template_graph, prompt=prompt, negative=negative, nl=nl, seed=seed, width=width, height=height
        )
        headers: dict[str, str] = {"Idempotency-Key": f"creation-test-{uuid.uuid4()}"}
        if workflow_id:
            headers["X-Studio-Workflow-Id"] = workflow_id
        if key_id:
            headers["X-Studio-Creation-Key-Id"] = key_id
        submitted = self.request_json(
            "POST",
            "/comfy/creation/prompt",
            json_body={"prompt": concrete},
            headers=headers,
            unwrap_envelope=False,
        )
        prompt_id = submitted.get("prompt_id")
        if not prompt_id:
            raise StudioClientError("创作 API 未返回 prompt_id", detail=submitted)

        started = time.monotonic()
        deadline = started + timeout
        entry = None
        while True:
            hist = self.request_json("GET", f"/comfy/creation/history/{prompt_id}", unwrap_envelope=False)
            if isinstance(hist, dict) and prompt_id in hist:
                entry = hist[prompt_id]
                break
            if on_progress:
                on_progress(
                    {
                        "prompt_id": prompt_id,
                        "state": "running",
                        "elapsed_s": round(time.monotonic() - started, 1),
                    }
                )
            if time.monotonic() >= deadline:
                raise StudioClientError(
                    f"等待创作 API 任务 {prompt_id} 完成超时",
                    code="WAIT_TIMEOUT",
                    detail={"prompt_id": prompt_id},
                    retryable=True,
                )
            time.sleep(poll_interval)

        status = entry.get("status") if isinstance(entry, dict) else {}
        status_str = status.get("status_str") if isinstance(status, dict) else "success"
        files: list[dict[str, Any]] = []
        outputs = entry.get("outputs") if isinstance(entry, dict) else {}
        if isinstance(outputs, dict):
            for node_id, node_out in outputs.items():
                if not isinstance(node_out, dict):
                    continue
                for category, items in node_out.items():
                    if not isinstance(items, list):
                        continue
                    for item in items:
                        if isinstance(item, dict) and item.get("filename"):
                            files.append(
                                {
                                    "node_id": str(node_id),
                                    "category": category,
                                    "filename": item["filename"],
                                    "subfolder": item.get("subfolder", ""),
                                    "type": item.get("type", "output"),
                                }
                            )

        saved_paths: list[str] = []
        if out_dir and files and status_str == "success":
            dest_root = Path(out_dir)
            dest_root.mkdir(parents=True, exist_ok=True)
            for idx, item in enumerate(files):
                blob, _ = self.request_bytes(
                    "GET",
                    "/comfy/creation/view",
                    params={
                        "filename": item["filename"],
                        "subfolder": item["subfolder"],
                        "type": item["type"],
                    },
                )
                fname = _safe_filename(item["filename"], f"creation-{idx}.png")
                target = _unique_dest_path(dest_root, fname)
                target.write_bytes(blob)
                item["local_path"] = str(target.resolve())
                item.update(_inspect_output_bytes(blob))
                saved_paths.append(item["local_path"])

        return {
            "prompt_id": prompt_id,
            "status": status_str,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "status_detail": status,
            "outputs": files,
            "saved_paths": saved_paths,
        }

    # ── Jobs, Assets & Generation ────────────────────────────────────────────

    def upload_asset(self, project_id: str, file_path: str | Path) -> dict[str, Any]:
        path = Path(file_path)
        if not path.is_file():
            raise StudioClientError(f"本地参考文件不存在：{path}", code="FILE_NOT_FOUND")
        mime, _ = mimetypes.guess_type(path.name)
        with path.open("rb") as handle:
            return self.request_json(
                "POST",
                "/api/assets",
                data={"project_id": project_id},
                files={"file": (path.name, handle, mime or "application/octet-stream")},
            )

    def download_asset_bytes(self, asset_id: str) -> tuple[bytes, str]:
        return self.request_bytes("GET", f"/api/assets/{asset_id}/download")

    def download_asset(self, asset_id: str, dest_path: str | Path) -> str:
        blob, _ = self.download_asset_bytes(asset_id)
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
        return str(target.resolve())

    def submit_job(self, payload: dict[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
        return self.request_json(
            "POST",
            "/api/gpu/jobs",
            json_body=payload,
            headers={"Idempotency-Key": idempotency_key or str(uuid.uuid4())},
        )

    def list_jobs(
        self,
        *,
        project_id: str | None = None,
        include_cleared: bool = False,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if project_id:
            params["project_id"] = project_id
        if include_cleared:
            params["include_cleared"] = "true"
        data = self.request_json("GET", "/api/gpu/jobs", params=params or None)
        return data if isinstance(data, list) else data.get("items", [])

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self.request_json("GET", f"/api/gpu/jobs/{job_id}")

    def job_events(self, job_id: str) -> list[dict[str, Any]]:
        data = self.request_json("GET", f"/api/gpu/jobs/{job_id}/events")
        return data if isinstance(data, list) else data.get("items", [])

    def job_outputs(self, job_id: str) -> list[dict[str, Any]]:
        return self.request_json("GET", f"/api/gpu/jobs/{job_id}/outputs")

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        return self.request_json("POST", f"/api/gpu/jobs/{job_id}/cancel")

    def list_leases(self) -> list[dict[str, Any]]:
        return self.request_json("GET", "/api/gpu/leases")

    def list_accounts(self) -> list[dict[str, Any]]:
        data = self.request_json("GET", "/api/gpu/accounts")
        return data if isinstance(data, list) else data.get("accounts", data.get("items", []))

    def wait_job(
        self,
        job_id: str,
        *,
        timeout: float = 900.0,
        poll_interval: float = 3.0,
        wait_lease_deleted: bool = False,
        max_attempts: int | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        terminal = {"completed", "failed", "cancelled"}
        pre_running = {"queued", "validating", "waiting_for_capacity", "allocating"}
        job: dict[str, Any]
        while True:
            job = self.get_job(job_id)
            if on_progress:
                on_progress(job)
            state = job.get("state")
            if state in terminal:
                break
            if max_attempts is not None and max_attempts > 0 and state in pre_running:
                retry_info = job.get("allocation_retry") if isinstance(job.get("allocation_retry"), dict) else None
                retries_used = int(retry_info.get("retries_used") or 0) if retry_info else 0
                attempt = int(retry_info.get("attempt") or 0) if retry_info else 0
                if not retry_info and state == "waiting_for_capacity":
                    retries_used = max(0, int(job.get("attempt_number") or 1) - 1)
                exceeded = retries_used >= max_attempts or (
                    bool(retry_info and retry_info.get("active")) and attempt > max_attempts
                )
                if exceeded:
                    try:
                        cancelled = self.cancel_job(job_id)
                    except StudioClientError as cancel_exc:
                        raise StudioClientError(
                            f"任务 {job_id} 抢卡尝试已达上限（{max_attempts} 次），但自动取消失败（{cancel_exc.message}），请手动取消或检查任务状态",
                            code="MAX_ATTEMPTS_CANCEL_FAILED",
                            status_code=cancel_exc.status_code,
                            detail={"job": job, "cancel_error": cancel_exc.to_dict()},
                            retryable=True,
                        ) from cancel_exc
                    if cancelled.get("state") in {"completed", "failed"}:
                        job = cancelled
                        break
                    is_cancelled = cancelled.get("state") == "cancelled"
                    if not is_cancelled and not cancelled.get("cancel_requested"):
                        raise StudioClientError(
                            f"任务 {job_id} 抢卡尝试已达上限（{max_attempts} 次），服务端尚未确认取消请求",
                            code="MAX_ATTEMPTS_CANCEL_FAILED",
                            detail=cancelled,
                            retryable=True,
                        )
                    outcome = "已自动取消" if is_cancelled else "已请求取消"
                    raise StudioClientError(
                        f"任务 {job_id} 抢卡尝试已达上限（{max_attempts} 次），{outcome}",
                        code="MAX_ATTEMPTS_EXCEEDED",
                        detail=cancelled,
                        retryable=True,
                    )
            if time.monotonic() >= deadline:
                raise StudioClientError(
                    f"等待任务 {job_id} 超时（当前状态：{job.get('state')} / {job.get('stage')}）",
                    code="WAIT_TIMEOUT",
                    detail=job,
                    retryable=True,
                )
            time.sleep(poll_interval)

        if wait_lease_deleted and job.get("state") == "completed":
            lease_id = job.get("lease_id")
            if lease_id:
                while True:
                    leases = self.list_leases()
                    lease = next((item for item in leases if item.get("id") == lease_id), None)
                    if not lease or lease.get("state") == "deleted" or lease.get("runtime_deleted"):
                        break
                    if time.monotonic() >= deadline:
                        raise StudioClientError(
                            f"任务 {job_id} 已完成，但等待租约 {lease_id} 释放超时",
                            code="WAIT_LEASE_TIMEOUT",
                            detail={"job": job, "lease": lease},
                            retryable=True,
                        )
                    time.sleep(poll_interval)
            elif job.get("runtime_deleted") is False and (
                job.get("instance_id") or job.get("instance_pool") == "ephemeral"
            ):
                while True:
                    refreshed = self.get_job(job_id)
                    if isinstance(refreshed, dict):
                        job = refreshed
                    if job.get("runtime_deleted") is True or str(job.get("instance_state") or "").lower() in {
                        "deleted",
                        "released",
                    }:
                        break
                    leases = self.list_leases()
                    matched_lease = next(
                        (
                            item
                            for item in leases
                            if isinstance(item, dict)
                            and item.get("current_job_id") == job_id
                            and str(item.get("state") or "").lower() != "deleted"
                        ),
                        None,
                    )
                    if matched_lease is None and job.get("runtime_deleted") is not False:
                        break
                    if time.monotonic() >= deadline:
                        raise StudioClientError(
                            f"任务 {job_id} 已完成，但等待 GPU 租约释放超时",
                            code="WAIT_LEASE_TIMEOUT",
                            detail={"job": job, "lease": matched_lease},
                            retryable=True,
                        )
                    time.sleep(poll_interval)
        return job

    def download_job_outputs(self, job_id: str, out_dir: str | Path) -> list[dict[str, Any]]:
        outputs = self.job_outputs(job_id)
        dest_root = Path(out_dir)
        dest_root.mkdir(parents=True, exist_ok=True)
        saved: list[dict[str, Any]] = []
        for idx, asset in enumerate(outputs):
            fname = _safe_filename(asset.get("filename") or f"{asset['id']}.png")
            target = _unique_dest_path(dest_root, fname)
            local_path = self.download_asset(asset["id"], target)
            meta = _inspect_output_bytes(Path(local_path).read_bytes())
            saved.append({**asset, "local_path": local_path, **meta})
        return saved

    def gallery(self, *, project_id: str | None = None, query: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if project_id:
            params["project_id"] = project_id
        if query:
            params["q"] = query
        return self.request_json("GET", "/api/gpu/gallery", params=params or None)

    # ── Instances ────────────────────────────────────────────────────────────

    def list_instances(self) -> list[dict[str, Any]]:
        data = self.request_json("GET", "/api/gpu/instances")
        return data if isinstance(data, list) else data.get("instances", data.get("items", []))

    def stop_instance(
        self,
        instance_id: str,
        *,
        confirmed: bool = True,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        resolved_key = (idempotency_key or "").strip() or f"stop-{uuid.uuid4()}"
        return self.request_json(
            "POST",
            f"/api/gpu/instances/{instance_id}/stop",
            json_body={"confirmed": confirmed},
            headers={"Idempotency-Key": resolved_key},
        )

    def transfer_instance_preview(self, instance_id: str, target_pool: str | None = None) -> dict[str, Any]:
        params = {"target_pool": target_pool} if target_pool else None
        return self.request_json(
            "GET",
            f"/api/gpu/instances/{instance_id}/transfer-preview",
            params=params,
        )

    def transfer_instance(
        self,
        instance_id: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        body = dict(payload or {})
        body_key = body.get("key")
        if isinstance(body_key, str) and body_key.strip():
            resolved_key = body_key.strip()
            if idempotency_key and idempotency_key.strip() != resolved_key:
                raise StudioClientError("payload.key 与 idempotency_key 不一致", code="CLI_INPUT")
        else:
            resolved_key = (idempotency_key or "").strip() or f"transfer-{uuid.uuid4()}"
        return self.request_json(
            "POST",
            f"/api/gpu/instances/{instance_id}/transfer",
            json_body=body,
            headers={"Idempotency-Key": resolved_key},
        )

    # ── Image Prompt Reverse ─────────────────────────────────────────────────

    def reverse_catalog(
        self,
        *,
        provider: str = "hf_space",
        account_id: str | None = None,
        project_id: str | None = None,
        account_selection_strategy: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"provider": provider}
        if account_id:
            params["account_id"] = account_id
        if project_id:
            params["project_id"] = project_id
        if account_selection_strategy:
            params["account_selection_strategy"] = account_selection_strategy
        return self.request_json("GET", "/api/gpu/reverse/catalog", params=params)

    def reverse_stage_file(self, file_path: str | Path) -> dict[str, Any]:
        path = Path(file_path)
        if not path.is_file():
            raise StudioClientError(f"反推本地图片不存在：{path}", code="FILE_NOT_FOUND")
        mime, _ = mimetypes.guess_type(path.name)
        with path.open("rb") as handle:
            return self.request_json(
                "POST",
                "/api/gpu/reverse/stage",
                files={"image": (path.name, handle, mime or "application/octet-stream")},
            )

    def reverse_stage_asset(self, asset_id: str) -> dict[str, Any]:
        return self.request_json(
            "POST",
            "/api/gpu/reverse/stage",
            json_body={"source_kind": "asset", "asset_id": asset_id},
        )

    def reverse_stage_url(self, url: str) -> dict[str, Any]:
        return self.request_json(
            "POST",
            "/api/gpu/reverse/stage",
            json_body={"source_kind": "url", "url": url},
        )

    def reverse_delete_stage(self, stage_id: str) -> dict[str, Any]:
        return self.request_json("DELETE", f"/api/gpu/reverse/stage/{stage_id}")

    def reverse_preview(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/api/gpu/reverse/preview", json_body=payload)

    def reverse_submit(self, payload: dict[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
        return self.request_json(
            "POST",
            "/api/gpu/reverse/jobs",
            json_body=payload,
            headers={"Idempotency-Key": idempotency_key or f"reverse-{uuid.uuid4()}"},
        )


def load_json_file(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
