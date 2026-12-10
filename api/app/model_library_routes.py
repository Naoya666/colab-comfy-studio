"""Authenticated model catalog API, separate from the existing reviewed workflow registry."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from fastapi import APIRouter, Depends, Header, Request

from .common import APIError, admin, current_user, get_store, ok
from .config import settings
from .gpu.model_dependencies import directories
from .gpu.model_library import ModelLibrary, external_source
from .gpu.model_sources import ModelError, SourceHTTP, Sources, is_civitai_obfuscated_filename
from .gpu.repository import Repository

router = APIRouter(prefix="/api/gpu")


@contextmanager
def library(st, user):
    lib = ModelLibrary(Repository(st), user["id"])
    try:
        yield lib
    except ModelError as exc:
        raise APIError("MODEL_LIBRARY_ERROR", str(exc), 422) from exc
    finally:
        lib.close()


def public_task(task):
    return {k: v for k, v in task.items() if not k.startswith("encrypted_")}


@router.get("/model-library")
def list_models(
    q: str = "",
    model_type: str = "",
    architecture: str = "",
    state: str = "",
    include_references: bool = False,
    user=Depends(current_user),
    st=Depends(get_store),
):
    with library(st, user) as lib:
        models = lib.models()
        ref_analysis = lib.reference_analysis() if include_references else None
        ref_by_model = (ref_analysis or {}).get("by_model") or {}
        ref_counts = lib.reference_counts()
        visible = [m for m in models if (not q or q.lower() in f"{m['display_name']} {m['filename']}".lower())
                   and (not model_type or m["model_type"] == model_type)
                   and (not architecture or m["architecture"] == architecture) and (not state or m["state"] == state)]
        physical = {m["drive_file_id"]: m.get("size") or 0 for m in models if m.get("drive_file_id")}
        items_out = []
        for m in visible:
            entry = {**m, "external_source": external_source(m), "reference_count": ref_counts.get(m["id"], 0)}
            if include_references:
                ri = ref_by_model.get(m["id"]) or {}
                entry["reference_state"] = ri.get("reference_state", "unknown")
                entry["reference_count"] = int(ri.get("reference_count", 0))
                entry["reference_unknown_reason"] = ri.get("reference_unknown_reason")
            items_out.append(entry)
        return ok({
            "statistics": {
                "count": len(models),
                "remote_only_count": sum(m.get("state") == "remote_only" for m in models),
                "bytes": sum(physical.values()),
                "by_type": {
                    t: {
                        "count": sum(m["model_type"] == t for m in models),
                        "bytes": sum(
                            {
                                m["drive_file_id"]: m.get("size") or 0
                                for m in models
                                if m["model_type"] == t and m.get("drive_file_id")
                            }.values()
                        ),
                    }
                    for t in directories()
                },
            },
            "items": items_out,
            "types": directories(),
        })


@router.post("/model-library/resolve")
def resolve(body: dict, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok({"files": lib.resolve(body), "requires_selection": True})


@router.post("/model-library/resolve-batch")
def resolve_batch(body: dict, user=Depends(current_user), st=Depends(get_store)):
    if not isinstance(body, dict):
        raise APIError("MODEL_LIBRARY_ERROR", "请求体必须是 JSON 对象", 422)
    raw_items = body.get("items")
    raw_urls = body.get("urls")
    default_type = body.get("model_type")
    specs: list[dict] = []
    if isinstance(raw_items, list):
        for entry in raw_items:
            if not isinstance(entry, dict) or not isinstance(entry.get("url"), str) or not entry["url"].strip():
                raise APIError("MODEL_LIBRARY_ERROR", "items 中每一项必须包含非空 url 字段", 422)
            specs.append(
                {
                    "url": entry["url"].strip(),
                    "model_type": entry.get("model_type") or entry.get("type") or default_type,
                }
            )
    if isinstance(raw_urls, list):
        for raw_u in raw_urls:
            if not isinstance(raw_u, str) or not raw_u.strip():
                raise APIError("MODEL_LIBRARY_ERROR", "urls 中每一项必须为非空字符串", 422)
            specs.append({"url": raw_u.strip(), "model_type": default_type})
    if not specs:
        raise APIError("MODEL_LIBRARY_ERROR", "请提供 urls 或 items 数组", 422)
    if len(specs) > 25:
        raise APIError("MODEL_LIBRARY_ERROR", "单次批量核验最多支持 25 个链接", 422)

    file_cap = 50
    try:
        if body.get("max_files_per_url") is not None:
            file_cap = max(1, min(int(body["max_files_per_url"]), 200))
    except (TypeError, ValueError) as exc:
        raise APIError("MODEL_LIBRARY_ERROR", "max_files_per_url 必须为整数", 422) from exc

    with library(st, user) as lib:
        tokens = dict(lib.http.tokens)

    def _resolve_one(spec: dict) -> dict:
        item_lib = ModelLibrary(Repository(st), user["id"], http=SourceHTTP(dict(tokens)))
        try:
            files = item_lib.resolve({"url": spec["url"], **({"model_type": spec["model_type"]} if spec.get("model_type") else {})})
            total_files = len(files)
            return {
                "url": spec["url"],
                "ok": True,
                "file_count": total_files,
                "truncated": total_files > file_cap,
                "files": files[:file_cap],
            }
        except ModelError as exc:
            return {"url": spec["url"], "ok": False, "error": str(exc)}
        except Exception:
            return {"url": spec["url"], "ok": False, "error": "链接核验发生内部错误，请稍后重试"}
        finally:
            item_lib.close()

    workers = min(4, len(specs))
    if workers <= 1:
        results = [_resolve_one(specs[0])]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_resolve_one, specs))
    succeeded = sum(1 for r in results if r.get("ok"))
    return ok(
        {
            "summary": {"total": len(results), "ok": succeeded, "failed": len(results) - succeeded},
            "results": results,
        }
    )


@router.post("/model-library/search-hf-files")
def search_hf_files(body: dict, user=Depends(current_user), st=Depends(get_store)):
    if not isinstance(body, dict):
        raise APIError("MODEL_LIBRARY_ERROR", "请求体必须是 JSON 对象", 422)
    repos = body.get("repo_ids")
    if repos is None and body.get("repo_id"):
        repos = [body["repo_id"]]
    with library(st, user) as lib:
        result = Sources(lib.http).search_hf_files(
            repos or [],
            query=str(body.get("query") or ""),
            filenames=body.get("filenames"),
            model_type=body.get("model_type"),
            revision=str(body.get("revision") or "main"),
            repo_type=str(body.get("repo_type") or "models"),
            limit=body.get("limit") if body.get("limit") is not None else 50,
        )
        return ok(result)


@router.get("/model-library/search")
def search(
    q: str = "",
    include_nsfw: bool = True,
    include_civitai_red: bool = False,
    creator: str | None = None,
    source: str | None = None,
    model_type: str | None = None,
    base_model: str | None = None,
    limit: int = 20,
    user=Depends(current_user),
    st=Depends(get_store),
):
    with library(st, user) as lib:
        candidates, warnings = Sources(lib.http).search_with_warnings(
            q,
            include_nsfw=include_nsfw,
            include_civitai_red=include_civitai_red,
            creator=creator,
            source=source,
            model_type=model_type,
            base_model=base_model,
            limit=limit,
        )
        return ok({
            "candidates": candidates,
            "warnings": warnings,
            "requires_confirmation": True,
            "auth_status": {
                "civitai": bool(lib.http.tokens.get("civitai")),
                "huggingface": bool(lib.http.tokens.get("huggingface")),
            },
        })


@router.post("/model-library/inspect-workflow")
def inspect_workflow(body: dict, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(lib.inspect_workflow(body))


@router.post("/model-library/deduplicate")
def deduplicate_models(body: dict | None = None, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    if body is not None and not isinstance(body, dict):
        raise APIError("MODEL_LIBRARY_ERROR", "请求体必须是 JSON 对象", 422)
    raw_dry = (body or {}).get("dry_run", True)
    if not isinstance(raw_dry, bool):
        raise APIError("MODEL_LIBRARY_ERROR", "dry_run 必须为布尔值", 422)
    with library(st, user) as lib:
        return ok(lib.deduplicate_physical_records(dry_run=raw_dry))


@router.get("/model-library/drive-usage")
def drive_usage(refresh: bool = False, user=Depends(current_user), st=Depends(get_store)):
    from .gpu.drive_usage import collect_drive_usage

    return ok(collect_drive_usage(Repository(st), user["id"], force_refresh=refresh))


@router.get("/model-library/storage-settings")
def storage_settings(user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(lib.storage_settings())


@router.put("/model-library/storage-settings")
def save_storage(body: dict, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(lib.save_storage(body.get("account_id")))


@router.get("/model-library/transfer-settings")
def transfer_settings(user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(lib.transfer_settings())


@router.put("/model-library/transfer-settings")
def save_transfer_settings(body: dict, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(lib.save_transfer_settings(body))


@router.get("/model-library/transfer-instance")
def transfer_instance(user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok({"instance": lib.transfer_instance()})


@router.post("/model-library/transfer-instance/stop")
def stop_transfer_instance(user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(lib.stop_transfer_instance())


@router.get("/model-library/source-settings")
def source_settings(user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(lib.token_status())


@router.put("/model-library/source-settings/{source}")
def source_save(source: str, body: dict, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(lib.save_token(source, body.get("token")))


@router.post("/model-library/upload-session")
def upload_session(body: dict, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(lib.upload_session(body.get("filename"), body.get("size"), settings.site_url, model_type=body.get("model_type")))


@router.get("/model-library/tasks")
def tasks(user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok([public_task(t) for t in lib.repo.list("model_downloads", user["id"])])


@router.post("/model-library/tasks/{task_id}/cancel")
def cancel(task_id: str, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(public_task(lib.cancel(task_id)))


@router.post("/model-library")
def add(body: dict, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        # Source adapters are re-run server-side to avoid trusting user-supplied platform identities.
        if body.get("source") in {"huggingface", "civitai"}:
            options = lib.resolve({
                "url": body.get("original_source_url") or body.get("source_url"),
                "model_type": body.get("model_type"),
            })
            selected = [f for f in options if f.get("source_identity") == body.get("source_identity")]
            if len(selected) != 1:
                raise ModelError("所选来源文件身份已变化，请重新解析")
            preserved = {
                k: body[k]
                for k in ("model_type", "architecture", "display_name", "relative_path", "remote_only")
                if k in body
            }
            if not selected[0].get("expected_sha256") and body.get("expected_sha256"):
                preserved["expected_sha256"] = body["expected_sha256"]
            if (
                body.get("source") == "civitai"
                and is_civitai_obfuscated_filename(selected[0].get("filename"))
                and isinstance(body.get("filename"), str)
                and body["filename"].strip()
                and not is_civitai_obfuscated_filename(body["filename"])
            ):
                preserved["filename"] = body["filename"].strip()
            body = {**selected[0], **preserved}
        return ok(lib.add(body), status=201)


@router.get("/model-library/{model_id}")
def detail(model_id: str, user=Depends(current_user), st=Depends(get_store)):
    from .gpu import drive_storage_governance

    with library(st, user) as lib:
        row = lib.get(model_id)
        all_models = lib.models()
        active_downloads = drive_storage_governance._active_model_download_ids(lib.repo, user["id"])
        can_offload, blocked_reason = drive_storage_governance.evaluate_model_offload_eligibility(
            row, all_models=all_models, active_download_ids=active_downloads
        )
        ref_analysis = drive_storage_governance.analyze_model_references(
            lib.repo, user["id"], models=all_models
        )
        ri = (ref_analysis.get("by_model") or {}).get(model_id) or {}
        return ok({
            **row,
            "external_source": external_source(row),
            "references": list(ri.get("active_references") or []),
            "archived_references": list(ri.get("archived_references") or []),
            "reference_state": ri.get("reference_state", "unknown"),
            "reference_count": int(ri.get("reference_count", 0)),
            "reference_unknown_reason": ri.get("reference_unknown_reason"),
            "can_offload_remote": can_offload,
            "offload_blocked_reason": blocked_reason,
        })


@router.post("/model-library/{model_id}/offload-remote")
def offload_model_remote(
    model_id: str,
    body: dict,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    from .gpu import drive_storage_governance

    admin(user)
    if not isinstance(body, dict):
        raise APIError("MODEL_LIBRARY_ERROR", "请求体必须是 JSON 对象", 422)
    repo = Repository(st)
    job, http_status = drive_storage_governance.offload_single_model_to_remote(
        repo,
        user["id"],
        model_id,
        body=body,
        idempotency_key=str(idempotency_key or ""),
    )
    return ok(job, request, status=http_status)


@router.patch("/model-library/{model_id}")
def update(model_id: str, body: dict, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        model = lib.get(model_id)
        patch = {k: str(body[k])[:300] for k in ("display_name", "architecture") if k in body}
        if "tags" in body:
            if not isinstance(body["tags"], list):
                raise ModelError("标签需为数组")
            patch["tags"] = [str(t)[:100] for t in body["tags"][:100]]
        if "trigger_words" in body:
            if not isinstance(body["trigger_words"], list):
                raise ModelError("触发词需为数组")
            seen: set[str] = set()
            cleaned_words: list[str] = []
            for item in body["trigger_words"]:
                word = str(item).strip()[:200]
                if word and word not in seen:
                    seen.add(word)
                    cleaned_words.append(word)
                    if len(cleaned_words) >= 100:
                        break
            patch["trigger_words"] = cleaned_words
        if "external_source_url" in body:
            patch["external_source"] = lib.bind_external_source(model, body["external_source_url"])
        return ok(lib.update(model_id, **patch))


@router.post("/model-library/{model_id}/prepare")
def prepare(model_id: str, body: dict | None = None, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(public_task(lib.enqueue(model_id, (body or {}).get("action", "prepare"))), status=202)


@router.post("/model-library/{model_id}/check")
def check(model_id: str, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(lib.check_remote(model_id))


@router.delete("/model-library/{model_id}")
def delete(model_id: str, confirm_references: bool = False, delete_file: bool = False, user=Depends(current_user), st=Depends(get_store)):
    with library(st, user) as lib:
        return ok(lib.delete(model_id, confirm_references=confirm_references, delete_file=delete_file))
