"""Authenticated image reversal catalog, staging and explicit admission."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import threading
import time
import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Body, Depends, Header, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .admission import _google_status, _validate_allocation, repo_registry
from .common import APIError, admin, current_user, get_store, ok, own
from .gpu import ccu, reverse_borrow
from .gpu.colab import GoogleColabProvider
from .gpu.compute import GpuConfig
from .gpu.cu_guard import CuGuardService
from .gpu.instances import (
    POOL_CREATION,
    POOL_NATIVE,
    InstanceService,
    evaluate_lifetime_shortening,
    instance_pool_of,
)
from .gpu.json_prompt import is_json_param
from .gpu.manifest import digest
from .gpu.rates import dynamic_rate_map, resolve_rate_info
from .gpu.repository import GpuEventRow, GpuJobRow, Repository
from .gpu.reverse_models import (
    MODELS,
    NATURAL_LANGUAGE_STYLES,
    VRAM_GB,
    WD14_DEFAULTS,
    check_reverse_compute_eligibility,
    check_reverse_models_compute_eligibility,
    reverse_model_keys,
)
from .gpu.specs import compare_specs, gpu_spec_order_settings, spec_key
from .integrations import hf_wd_tagger, openai_compat
from .llm_image_prep import REVERSE_MAX_EDGE
from .llm_presets import get_preset
from .presenters import public_job
from .reverse_hf_runner import (
    HfSpaceQueueFullError,
    launch_hf_space_job,
    release_hf_space_slot,
    reserve_hf_space_slot,
)
from .reverse_llm_runner import (
    LlmReverseQueueFullError,
    launch_llm_reverse_job,
    release_llm_reverse_slot,
    reserve_llm_reverse_slot,
)
from .reverse_stage import (
    bind_stage,
    delete_job_thumbnail,
    delete_stage,
    persist_job_thumbnail,
    read_job_thumbnail,
    stage_image,
    unbind_stage,
)
from .reverse_url_fetch import MAX_IMAGE_BYTES, fetch_reverse_image, too_large
from .storage import asset_path

router = APIRouter(prefix="/api/gpu/reverse", tags=["image reversal"])
hf_settings_router = APIRouter(prefix="/api/settings/reverse-hf-space", tags=["image reversal"])
Id = Annotated[str, Field(min_length=1, max_length=128)]
Provider = Literal["mock", "colab", "hf_space", "llm_api"]
HF_SPACE_SPEC = {"variant": "VARIANT_CLOUD", "accelerator": "HF_SPACE", "shape": "SHAPE_STANDARD"}
LLM_API_SPEC = {"variant": "VARIANT_CLOUD", "accelerator": "LLM_API", "shape": "SHAPE_STANDARD"}


class ReverseSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_id: Id | None = None
    model_key: Id
    tag_model_key: Id | None = None
    provider: Provider = "mock"
    compute_spec: dict | None = None
    account_id: Id | None = None
    account_selection_strategy: Literal["smart", "round_robin", "max_balance", "idle_first"] | None = None
    lifecycle: Literal["save", "smart", "retain"] = "smart"
    retain_idle_minutes: int = Field(default=15, ge=1)
    max_runtime_minutes: int = Field(default=15, ge=1)
    llm_provider_id: Id | None = None
    llm_preset_id: Id | None = None
    expected_provider_version: int | None = None
    expected_target: Annotated[str, Field(min_length=1, max_length=512)] | None = None
    expected_model: Annotated[str, Field(min_length=1, max_length=160)] | None = None


class ReverseJob(ReverseSelection):
    project_id: Id
    staged_image_id: uuid.UUID
    target_mode: Literal["create_new", "reuse_instance", "hf_space", "llm_api"]
    target_instance_id: Id | None = None
    expected_space_url: Annotated[str, Field(min_length=1, max_length=512)] | None = None
    confirm_lifetime_shortening: bool = False
    output_style: Id
    workflow_id: Id | None = None
    workflow_version: int | str | None = None
    extra_instruction: str = Field(default="", max_length=500)
    wd14_general_threshold: float = Field(default=WD14_DEFAULTS["general"], ge=0, le=1)
    wd14_character_threshold: float = Field(default=WD14_DEFAULTS["character"], ge=0, le=1)
    wd14_general_mcut: bool = WD14_DEFAULTS["general_mcut"]
    wd14_character_mcut: bool = WD14_DEFAULTS["character_mcut"]
    wd14_keep_rating: bool = WD14_DEFAULTS["keep_rating"]
    wd14_replace_underscores: bool = WD14_DEFAULTS["replace_underscores"]


def _model(key):
    model = MODELS.get(key)
    if not model:
        raise APIError("REVERSE_MODEL_INVALID", "请选择目录中的反推模型", 422)
    return model


def _selected_models(body):
    model = _model(body.model_key)
    tag_model = None
    if body.tag_model_key:
        if not any(style in NATURAL_LANGUAGE_STYLES for style in model["output_styles"]):
            raise APIError("REVERSE_MODEL_INVALID", "主模型不支持自然语言描述，无法同时输出标签", 422)
        tag_model = _model(body.tag_model_key)
        if "danbooru_tags" not in tag_model["output_styles"]:
            raise APIError("REVERSE_MODEL_INVALID", "所选标签模型不支持 Danbooru 标签输出", 422)
    keys = reverse_model_keys(body.model_key, body.tag_model_key)
    return model, tag_model, keys, [MODELS[key] for key in keys]


def _real_enabled():
    return GpuConfig.from_env().real_enabled and os.getenv("STUDIO_OFFLINE_TEST") != "1"


def _specs_with_accounts(repo, owner, provider, account, *, project_id=None, account_selection_strategy=None):
    if provider == "mock":
        specs = [
            {"key": {"variant": "VARIANT_GPU" if accelerator != "NONE" else "VARIANT_CPU",
                     "accelerator": accelerator, "shape": "SHAPE_STANDARD"},
             "eligible": True, "name": "CPU" if accelerator == "NONE" else accelerator}
            for accelerator in ("NONE", *VRAM_GB)
        ]
        return specs, {}
    if not _real_enabled():
        raise APIError("REAL_GPU_DISABLED", "真实 Colab 算力未启用", 409)
    policy = _validate_allocation(repo, {"id": owner}, {"provider": provider, "account_id": account})
    target_account = policy.get("account_id")
    if target_account is not None:
        if project_id is not None:
            from .gpu.account_health import account_error, colab_account_eligibility

            acc_row = repo.get("accounts", target_account, owner)
            if acc_row is not None:
                allowed, code = colab_account_eligibility(
                    acc_row, repo.list("credentials", owner), project_id=project_id, allow_test_stub=True
                )
                if not allowed:
                    if code in {"ACCOUNT_COLAB_REAUTH_REQUIRED", "OAUTH_CLIENT_MISCONFIGURED", "ACCOUNT_ARCHIVED"}:
                        raise account_error(code)
                    raise APIError("ACCOUNT_UNAVAILABLE", "指定账号不允许当前项目使用", 409)
        try:
            adapter = GoogleColabProvider(repo, owner, account_id=target_account)
            try:
                items = adapter.list_specs()
            finally:
                adapter.close()
        except Exception as exc:
            raise APIError("REVERSE_SPECS_UNAVAILABLE", "无法读取 Colab 可用算力规格，请检查账号授权", 409) from exc
        from .gpu.account_health import account_allows_allocation_spec

        acct_row = repo.get("accounts", target_account, owner) if isinstance(target_account, str) and target_account else None
        filtered_items: list[dict] = []
        eligible_accounts: dict[tuple[str, str, str], list[str]] = {}
        for item in items or []:
            try:
                k = spec_key(item)
                sig = (k["variant"], k["accelerator"], k["shape"])
            except Exception:
                continue
            if acct_row and not account_allows_allocation_spec(acct_row, k):
                continue
            filtered_items.append(item)
            if item.get("eligible") is True and isinstance(target_account, str) and target_account:
                eligible_accounts.setdefault(sig, [target_account])
        return filtered_items, eligible_accounts
    from .admission import _eligible_colab_accounts
    from .gpu.account_selection import (
        DEFAULT_GPU_STRATEGY,
        STRATEGY_MAX_BALANCE,
        normalize_strategy,
        order_accounts_in_tx,
    )

    usable, _ = (
        _eligible_colab_accounts(repo, owner, project_id=project_id)
        if project_id is not None
        else _eligible_colab_accounts(repo, owner)
    )
    if project_id is not None and not usable:
        return [], {}
    try:
        strategy = normalize_strategy(account_selection_strategy, default=DEFAULT_GPU_STRATEGY)
    except ValueError:
        strategy = DEFAULT_GPU_STRATEGY
    if strategy == STRATEGY_MAX_BALANCE and usable:
        from .gpu.cu_guard import CuGuardService

        def aid_of(row):
            return row.get("account_id") or row["id"]
        guard = CuGuardService(repo, time.time)
        try:
            guard_eligible = set(guard.filter_accounts(guard.state(owner), [aid_of(r) for r in usable]))
            usable = [row for row in usable if aid_of(row) in guard_eligible]
        except APIError:
            usable = []
        if not usable:
            return [], {}
        store = getattr(repo, "store", None)
        if store is not None and hasattr(store, "Session"):
            with store.Session() as session:
                usable = order_accounts_in_tx(
                    session,
                    usable,
                    owner,
                    project_id,
                    strategy=STRATEGY_MAX_BALANCE,
                    provider=provider,
                    id_of=aid_of,
                )
        else:
            usable = order_accounts_in_tx(
                None,
                usable,
                owner,
                project_id,
                strategy=STRATEGY_MAX_BALANCE,
                provider=provider,
                id_of=aid_of,
            )
    from .gpu.account_health import account_allows_allocation_spec

    accounts_by_id = {str(row.get("account_id") or row["id"]): row for row in usable}
    account_ids = [row.get("account_id") or row["id"] for row in usable] or [None]
    merged: list[dict] = []
    seen: dict[tuple[str, str, str], int] = {}
    eligible_accounts: dict[tuple[str, str, str], list[str]] = {}
    last_exc: Exception | None = None
    any_ok = False
    for aid in account_ids:
        try:
            acct_row = accounts_by_id.get(aid) if isinstance(aid, str) else None
            adapter = GoogleColabProvider(repo, owner, account_id=aid)
            try:
                items = adapter.list_specs() or []
            finally:
                adapter.close()
            any_ok = True
            for item in items:
                try:
                    k = spec_key(item)
                    sig = (k["variant"], k["accelerator"], k["shape"])
                except Exception:
                    continue
                if acct_row and not account_allows_allocation_spec(acct_row, k):
                    continue
                if item.get("eligible") is True and isinstance(aid, str) and aid:
                    bucket = eligible_accounts.setdefault(sig, [])
                    if aid not in bucket:
                        bucket.append(aid)
                if sig not in seen:
                    seen[sig] = len(merged)
                    merged.append(item)
                elif item.get("eligible") is True and merged[seen[sig]].get("eligible") is not True:
                    merged[seen[sig]] = item
        except Exception as exc:
            last_exc = exc
            continue
    if not any_ok:
        raise APIError("REVERSE_SPECS_UNAVAILABLE", "无法读取 Colab 可用算力规格，请检查账号授权", 409) from last_exc
    return merged, eligible_accounts


def _specs(repo, owner, provider, account, *, project_id=None, account_selection_strategy=None):
    specs, _ = _specs_with_accounts(
        repo,
        owner,
        provider,
        account,
        project_id=project_id,
        account_selection_strategy=account_selection_strategy,
    )
    return specs


def _compute_intent(value):
    if value is None:
        return None
    try:
        key = spec_key(value)
        if not re.fullmatch(r"[A-Z0-9_-]{1,40}", key["accelerator"]):
            raise ValueError("invalid accelerator")
        return key
    except (ValueError, TypeError, AttributeError) as exc:
        raise APIError("REVERSE_COMPUTE_INVALID", "算力规格格式无效", 422) from exc


def _pick_spec_with_accounts(repo, owner, body, models):
    if not body.compute_spec:
        raise APIError("REVERSE_COMPUTE_REQUIRED", "请选择新建实例的算力规格", 422)
    wanted = _compute_intent(body.compute_spec)
    specs, eligible_accounts = _specs_with_accounts(
        repo,
        owner,
        body.provider,
        body.account_id,
        project_id=getattr(body, "project_id", None),
        account_selection_strategy=getattr(body, "account_selection_strategy", None),
    )
    for spec in specs:
        if spec.get("eligible") is True and _compute_intent(spec) == wanted:
            eligible, warning = check_reverse_models_compute_eligibility(models, spec)
            if eligible:
                sig = (wanted["variant"], wanted["accelerator"], wanted["shape"])
                return spec, warning, list(eligible_accounts.get(sig, ()))
            raise APIError("REVERSE_COMPUTE_INELIGIBLE", warning, 422)
    raise APIError("REVERSE_COMPUTE_UNAVAILABLE", "当前账号无法新建所选算力规格", 409)


def _pick_spec(repo, owner, body, models):
    spec, warning, _ = _pick_spec_with_accounts(repo, owner, body, models)
    return spec, warning


def _rate_info(repo, owner, provider, spec, instance=None, *, dynamic_rates=None):
    if provider == "mock":
        return {"minute_rate": 0.0, "hourly_rate": 0.0, "rate_source": None, "sample_count": 0, "stale_window": False, "latest_local_date": None}
    live = None
    if instance:
        with repo.store.db_lock(), repo.store.Session() as session:
            live = ccu.instance_live_rate(session, owner, instance.get("account_id"), instance["id"])
    dyn = dynamic_rates if dynamic_rates is not None else (dynamic_rate_map(repo, owner) if not live else None)
    return resolve_rate_info(spec, live_rate_hourly=live, dynamic_rates=dyn, fallback_rate=GpuConfig.from_env().unit_rate)


def _rate(repo, owner, provider, spec, instance=None, *, dynamic_rates=None):
    return _rate_info(repo, owner, provider, spec, instance=instance, dynamic_rates=dynamic_rates)["minute_rate"]


def _check_cost(repo, owner, body, instance=None):
    if body.provider == "colab":
        CuGuardService(repo).check(
            owner, body.provider, instance.get("account_id") if instance else body.account_id,
            instance["id"] if instance else None,
        )


def _instance(repo, owner, instance, body, models, *, probe_native=True):
    pool = instance_pool_of(instance)
    actual = InstanceService._instance_spec(instance)
    if pool not in {POOL_CREATION, POOL_NATIVE} or not actual or instance.get("provider", "mock") != body.provider:
        raise APIError("REVERSE_INSTANCE_INELIGIBLE", "该实例不在可复用的算力范围内", 409)
    eligible, warning = check_reverse_models_compute_eligibility(models, actual)
    if not eligible:
        raise APIError("REVERSE_INSTANCE_INELIGIBLE", warning, 409)
    lease = repo.get("leases", instance.get("lease_id"), owner)
    if not lease or not lease.get("handle") or lease.get("runtime_deleted") or instance.get("runtime_deleted"):
        raise APIError("REVERSE_INSTANCE_UNAVAILABLE", "实例租约尚未确认或已经释放", 409)
    now = time.time()
    shortened, reasons = False, []
    if pool == POOL_NATIVE:
        reverse_borrow.availability(lease, instance, now)
        if probe_native and reverse_borrow.probe(repo, owner, lease) != "idle":
            raise APIError("NATIVE_INSTANCE_BUSY", "原生 ComfyUI 队列忙碌或当前无法确认空闲", 409)
    else:
        if (instance.get("state") not in {"ready", "retained_idle"} or instance.get("current_job_id")
                or instance.get("manual_stop_requested") or instance.get("cleanup_claim_token")
                or lease.get("state") != "idle" or lease.get("current_job_id") or lease.get("cleanup_claim_token")
                or any(float(value) <= now for value in (
                    lease.get("idle_deadline_at"), lease.get("deadline_epoch"), instance.get("hard_deadline_at"),
                ) if value is not None)):
            raise APIError("REVERSE_INSTANCE_UNAVAILABLE", "创作实例已经占用或过期", 409)
        shortened, reasons = evaluate_lifetime_shortening(
            instance, is_busy=False, new_lifecycle=body.lifecycle, new_retain_minutes=body.retain_idle_minutes,
            now=now, lease_idle_deadline=lease.get("idle_deadline_at"),
        )
    _check_cost(repo, owner, body, instance)
    return lease, actual, warning, shortened, reasons


def _relation(actual, selected, order):
    try:
        if spec_key(actual) == spec_key(selected):
            return "match"
        a = spec_key(actual)["variant"]
        b = spec_key(selected)["variant"]
        if a != b:
            return "upgrade" if a == "VARIANT_GPU" else "downgrade"
        relation = compare_specs(actual, selected, order)
        if relation == "unknown":
            ac = VRAM_GB.get(spec_key(actual)["accelerator"], 0)
            bc = VRAM_GB.get(spec_key(selected)["accelerator"], 0)
            return "upgrade" if ac > bc else "downgrade" if ac < bc else "match"
        return {"higher": "upgrade", "lower": "downgrade"}.get(relation, "match")
    except (ValueError, TypeError, KeyError):
        return "match"


@router.get("/catalog")
def catalog(request: Request, provider: Provider = "mock", account_id: Id | None = None,
            project_id: Id | None = None,
            account_selection_strategy: Literal["smart", "round_robin", "max_balance", "idle_first"] | None = None,
            user=Depends(current_user), store=Depends(get_store)):
    repo = Repository(store)
    specs, error = [], None
    if provider not in {"hf_space", "llm_api"}:
        try:
            available = _specs(
                repo,
                user["id"],
                provider,
                account_id,
                project_id=project_id,
                account_selection_strategy=account_selection_strategy,
            )
            dyn_rates = dynamic_rate_map(repo, user["id"]) if provider != "mock" else {}
            for spec in available:
                if spec.get("eligible") is not True:
                    continue
                eligible = [key for key, model in MODELS.items() if check_reverse_compute_eligibility(model, spec)[0]]
                if not eligible:
                    continue
                info = _rate_info(repo, user["id"], provider, spec, dynamic_rates=dyn_rates)
                specs.append({
                    "key": spec_key(spec), "name": spec.get("name"), "hourly_rate": info["hourly_rate"],
                    "rate_source": info["rate_source"],
                    "rate_sample_count": info["sample_count"],
                    "rate_stale_window": info["stale_window"],
                    "rate_latest_local_date": info["latest_local_date"],
                    "eligible_models": eligible,
                })
            order = {accelerator: index for index, accelerator in enumerate(("NONE", *VRAM_GB))}
            specs.sort(key=lambda item: (order.get(item["key"]["accelerator"], len(order)),
                                         item["key"]["shape"] != "SHAPE_STANDARD"))
        except APIError as exc:
            error = exc.message
    models = [{"model_key": key, **{name: model[name] for name in
               ("label", "family", "engine", "min_compute", "min_vram_gb", "output_styles")}}
              for key, model in MODELS.items()]
    hf_space_cfg = hf_wd_tagger.get_public_config(store, user["id"])
    llm_vision_providers = openai_compat.list_enabled_vision_providers(store, user["id"])
    llm_defaults = openai_compat.get_llm_defaults(store, user["id"])
    return ok({
        "models": models,
        "specs": specs,
        "spec_error": error,
        "hf_space": hf_space_cfg,
        "llm_vision_providers": llm_vision_providers,
        "llm_defaults": llm_defaults,
        "llm_reverse_max_edge": REVERSE_MAX_EDGE,
        "defaults": {
            "lifecycle": "smart", "retain_idle_minutes": 15, "max_runtime_minutes": 15, "wd14": WD14_DEFAULTS,
        },
    }, request)


async def _limited_body(request, limit):
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise too_large()
        yield chunk


def _read_asset(store, user, asset_id):
    asset = own(store, "assets", asset_id, user)
    try:
        with asset_path(asset).open("rb") as stream:
            data = stream.read(MAX_IMAGE_BYTES + 1)
    except (OSError, ValueError) as exc:
        raise APIError("REVERSE_ASSET_UNAVAILABLE", "无法读取所选图片", 404) from exc
    return data


class _ImageMultipart(MultiPartParser):
    def on_part_data(self, data, start, end):
        size = getattr(self, "image_size", 0) + end - start
        if size > MAX_IMAGE_BYTES:
            raise too_large()
        self.image_size = size
        super().on_part_data(data, start, end)


@router.post("/stage")
async def stage(request: Request, user=Depends(current_user), store=Depends(get_store)):
    content_type = request.headers.get("content-type", "")
    host = asset_id = None
    if content_type.startswith("multipart/form-data"):
        try:
            form = await _ImageMultipart(
                request.headers, _limited_body(request, MAX_IMAGE_BYTES + 65536), max_files=1, max_fields=0,
            ).parse()
        except MultiPartException as exc:
            raise APIError("REVERSE_IMAGE_INVALID", "请选择一张图片上传", 400) from exc
        try:
            upload = form.get("image")
            if not isinstance(upload, UploadFile):
                raise APIError("REVERSE_IMAGE_INVALID", "请选择一张图片上传", 400)
            data = await upload.read(MAX_IMAGE_BYTES + 1)
        finally:
            await form.close()
        kind = "upload"
    else:
        try:
            payload = json.loads(b"".join([chunk async for chunk in _limited_body(request, 8192)]))
        except (ValueError, UnicodeError) as exc:
            raise APIError("REVERSE_IMAGE_INVALID", "图片来源参数无效", 400) from exc
        kind = payload.get("source_kind") if isinstance(payload, dict) else None
        if kind == "url" and isinstance(payload.get("url"), str):
            data, host = await fetch_reverse_image(payload["url"])
        elif kind == "asset" and isinstance(payload.get("asset_id"), str):
            asset_id = payload["asset_id"]
            data = await run_in_threadpool(_read_asset, store, user, asset_id)
        else:
            raise APIError("REVERSE_IMAGE_INVALID", "请选择图片地址或已有图片", 400)
    result = await run_in_threadpool(stage_image, store, user["id"], kind, data, host=host, asset_id=asset_id)
    return ok(result, request, 201)


@router.delete("/stage/{stage_id}")
def remove_stage(stage_id: uuid.UUID, request: Request, user=Depends(current_user), store=Depends(get_store)):
    delete_stage(store, user["id"], str(stage_id))
    return ok({"deleted": True}, request)


@router.post("/preview")
def preview(body: ReverseSelection, request: Request, user=Depends(current_user), store=Depends(get_store)):
    repo, owner = Repository(store), user["id"]
    model, tag_model, model_keys, models = _selected_models(body)
    if body.provider == "hf_space":
        hf_cfg = hf_wd_tagger.get_public_config(store, owner)
        supported = model["family"] == "wd14" and tag_model is None
        cloud_option = {
            "target_mode": "hf_space",
            "selectable": supported,
            "instance_pool": "hf_space",
            "effective_spec": HF_SPACE_SPEC,
            "hourly_rate": 0.0,
            "space_url": hf_cfg["effective_space_url"],
            "is_custom_space": hf_cfg["is_custom_space"],
            "hf_token_configured": hf_cfg["hf_token_configured"],
            "warning": "图片将发送至外部 Hugging Face Space 推理，请勿上传私密或敏感图片",
        }
        if not supported:
            cloud_option.update(
                reason="Hugging Face Space 云端免费模式仅支持 WD14 单模型打标",
                reason_code="REVERSE_HF_SPACE_WD14_ONLY",
            )
        return ok({"create_new": cloud_option, "reusable_instances": []}, request)

    if body.provider == "llm_api":
        llm_defaults = openai_compat.get_llm_defaults(store, owner)
        target_pid = body.llm_provider_id or llm_defaults.get("default_vision_provider_id")
        prov = store.get("llm_providers", target_pid, owner) if target_pid else None
        supported_model = body.model_key == "llm-api-vision" and tag_model is None
        prov_ok = bool(prov and prov.get("state") == "enabled" and prov.get("supports_vision") and str(prov.get("model") or "").strip())
        edge_cfg = int(llm_defaults.get("image_max_edge") if llm_defaults.get("image_max_edge") is not None else 1536)
        effective_edge = REVERSE_MAX_EDGE if edge_cfg == 0 else min(edge_cfg, REVERSE_MAX_EDGE)
        llm_option: dict[str, Any] = {
            "target_mode": "llm_api",
            "selectable": bool(supported_model and prov_ok),
            "instance_pool": "llm_api",
            "effective_spec": LLM_API_SPEC,
            "hourly_rate": 0.0,
            "llm_provider_id": prov["id"] if prov_ok else None,
            "llm_provider_version": int(prov.get("version") or 0) if prov_ok else None,
            "llm_provider_name": str(prov.get("name") or "") if prov_ok else None,
            "llm_canonical_target": str(prov.get("canonical_target") or "") if prov_ok else None,
            "llm_model": str(prov.get("model") or "") if prov_ok else None,
            "effective_max_edge": effective_edge,
            "warning": f"图片将发送至所选外部 LLM 视觉 API 推理（反推输入最高 {REVERSE_MAX_EDGE}px，免 GPU / 零 CU）",
        }
        if not supported_model:
            llm_option.update(
                reason="LLM 视觉 API 反推仅支持虚拟模型 llm-api-vision（不支持双模型拼接）",
                reason_code="REVERSE_LLM_MODEL_ONLY",
            )
        elif not prov_ok:
            llm_option.update(
                reason="尚未配置或启用支持视觉能力的 LLM 渠道，请先前往设置 → 通知与外部服务添加视觉渠道",
                reason_code="LLM_VISION_PROVIDER_REQUIRED",
            )
        return ok({"create_new": llm_option, "reusable_instances": []}, request)

    create = {"target_mode": "create_new", "selectable": False, "instance_pool": POOL_CREATION,
              "effective_spec": body.compute_spec, "lifecycle": body.lifecycle,
              "retain_idle_minutes": body.retain_idle_minutes, "max_runtime_minutes": body.max_runtime_minutes}
    dyn_rates = dynamic_rate_map(repo, owner) if body.provider != "mock" else {}
    try:
        spec, warning = _pick_spec(repo, owner, body, models)
        info = _rate_info(repo, owner, body.provider, spec, dynamic_rates=dyn_rates)
        create.update(
            effective_spec=spec_key(spec),
            hourly_rate=info["hourly_rate"],
            rate_source=info["rate_source"],
            rate_sample_count=info["sample_count"],
            rate_stale_window=info["stale_window"],
            rate_latest_local_date=info["latest_local_date"],
            warning=warning,
        )
        _check_cost(repo, owner, body)
        create["selectable"] = True
    except APIError as exc:
        create.update(reason=exc.message, reason_code=exc.code)

    instances = []
    order = gpu_spec_order_settings(store, owner)["ordered_specs"]
    for instance in repo.list("instances", owner):
        pool = instance_pool_of(instance)
        if pool not in {POOL_CREATION, POOL_NATIVE} or instance.get("provider", "mock") != body.provider:
            continue
        actual = InstanceService._instance_spec(instance)
        if not actual or not check_reverse_models_compute_eligibility(models, actual)[0]:
            continue
        if instance.get("state") not in {"ready", "retained_idle", "busy"}:
            continue
        info = _rate_info(repo, owner, body.provider, actual, instance, dynamic_rates=dyn_rates)
        cached = instance.get("cached_reverse_models") or []
        option = {
            "target_mode": "reuse_instance", "target_instance_id": instance["id"], "instance_pool": pool,
            "effective_spec": spec_key(actual), "instance_label": instance.get("instance_label"),
            "spec_relation": _relation(actual, body.compute_spec, order) if body.compute_spec else "match",
            "selectable": False, "cached_model_hit": all(key in cached for key in model_keys),
            "hourly_rate": info["hourly_rate"],
            "rate_source": info["rate_source"],
            "rate_sample_count": info["sample_count"],
            "rate_stale_window": info["stale_window"],
            "rate_latest_local_date": info["latest_local_date"],
            "idle_deadline_at": instance.get("idle_deadline_at"),
        }
        try:
            lease, _, warning, shortened, reasons = _instance(repo, owner, instance, body, models)
            option.update(selectable=True, warning=warning, will_shorten_lifetime=shortened,
                          shortening_reasons=reasons,
                          idle_deadline_at=option["idle_deadline_at"] or lease.get("idle_deadline_at"))
        except APIError as exc:
            if pool == POOL_CREATION and exc.code == "REVERSE_INSTANCE_UNAVAILABLE":
                continue
            option.update(reason=exc.message, reason_code=exc.code)
        instances.append(option)
    return ok({"create_new": create, "reusable_instances": instances}, request)


def _workflow_prompt(store, user, body):
    if body.output_style != "workflow_json":
        return None, None
    if not body.workflow_id:
        raise APIError("REVERSE_WORKFLOW_REQUIRED", "结构化反推需要绑定已发布的 JSON 提示词工作流", 422)
    repo, _ = repo_registry(store, user)
    workflow = repo.get("workflows", body.workflow_id, user["id"])
    if (not workflow or workflow.get("state") != "published" or
            (body.workflow_version is not None and str(body.workflow_version) != str(workflow["workflow_version"]))):
        raise APIError("REVERSE_WORKFLOW_UNAVAILABLE", "绑定的工作流尚未发布或版本已变化", 409)
    params = (workflow.get("manifest") or {}).get("parameters") or {}
    key = "prompt" if "prompt" in params else next(
        (key for key in params if ("prompt" in key.lower() or "caption" in key.lower()) and "negative" not in key.lower()), None,
    )
    param = params.get(key)
    if not is_json_param(param):
        raise APIError("REVERSE_WORKFLOW_NOT_JSON", "该工作流主提示词使用文本格式", 422)
    schema = {key: param[key] for key in ("json_schema", "default") if key in param}
    if len(json.dumps(schema).encode()) > 32768:
        raise APIError("REVERSE_SCHEMA_TOO_LARGE", "工作流 JSON 提示词约束过大", 422)
    return {"workflow_id": workflow["id"], "workflow_key": workflow["workflow_key"],
            "workflow_version": workflow["workflow_version"]}, schema


def _existing(repo, owner, key, raw):
    job = repo.get_by_idempotency_key("jobs", owner, key)
    if job and job.get("body_hash") != digest(raw):
        raise APIError("IDEMPOTENCY_CONFLICT", "相同幂等键不能用于不同参数", 409)
    return job


_IDEMPOTENCY_GUARD_LOCK = threading.Lock()
_IDEMPOTENCY_LOCKS: dict[tuple[str, str], list[Any]] = {}


@contextlib.contextmanager
def _idempotency_guard(owner: str, key: str):
    """Serialize concurrent submissions sharing the same (owner, idempotency_key)."""
    lk_key = (owner, key)
    with _IDEMPOTENCY_GUARD_LOCK:
        entry = _IDEMPOTENCY_LOCKS.get(lk_key)
        if entry is None:
            entry = [threading.Lock(), 0]
            _IDEMPOTENCY_LOCKS[lk_key] = entry
        entry[1] += 1
        lock = entry[0]
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
        with _IDEMPOTENCY_GUARD_LOCK:
            cur = _IDEMPOTENCY_LOCKS.get(lk_key)
            if cur is not None:
                cur[1] -= 1
                if cur[1] <= 0:
                    _IDEMPOTENCY_LOCKS.pop(lk_key, None)


def _rollback_unlaunched_hf_job(store, owner: str, job_id: str, stage_id: str) -> None:
    """Undo job insertion and stage binding if HF Space background launch fails before execution."""
    with store.db_lock(), store.Session.begin() as session:
        store.begin_immediate(session)
        unbind_stage(session, owner, stage_id, job_id)
        for ev in session.scalars(select(GpuEventRow).where(GpuEventRow.owner_id == owner)):
            if isinstance(ev.data, dict) and ev.data.get("job_id") == job_id:
                session.delete(ev)
        job_row = session.get(GpuJobRow, job_id)
        if job_row is not None and job_row.owner_id == owner:
            session.delete(job_row)
    with contextlib.suppress(OSError):
        delete_job_thumbnail(owner, job_id)


@router.post("/jobs")
def submit(payload: dict, request: Request, idempotency_key: Annotated[str | None, Header()] = None,
           user=Depends(current_user), store=Depends(get_store)):
    if not idempotency_key or len(idempotency_key) > 200:
        raise APIError("IDEMPOTENCY_REQUIRED", "必须提供 Idempotency-Key，重试沿用原值", 422)
    with _idempotency_guard(user["id"], idempotency_key):
        return _submit_locked(payload, request, idempotency_key, user, store)


def _submit_locked(payload: dict, request: Request, idempotency_key: str, user: dict, store):
    repo, owner = Repository(store), user["id"]
    raw = {"kind": "image_reverse", "reverse_submission": payload}
    existing = _existing(repo, owner, idempotency_key, raw)
    if existing:
        return ok(public_job(existing), request, 202)
    try:
        body = ReverseJob.model_validate(payload)
    except ValidationError as exc:
        raise APIError("REVERSE_REQUEST_INVALID", "反推任务参数无效", 422) from exc
    own(store, "projects", body.project_id, user)
    if body.provider == "colab" and not _real_enabled():
        raise APIError("REAL_GPU_DISABLED", "真实 Colab 算力未启用", 409)
    model, tag_model, _, models = _selected_models(body)
    if body.output_style not in model["output_styles"]:
        raise APIError("REVERSE_STYLE_INVALID", "此模型不支持所选输出风格", 422)
    if body.tag_model_key and body.output_style not in NATURAL_LANGUAGE_STYLES:
        raise APIError("REVERSE_STYLE_INVALID", "仅自然语言输出风格支持同时输出 Danbooru 标签", 422)
    if body.provider == "hf_space":
        if model["family"] != "wd14" or tag_model is not None or body.output_style != "danbooru_tags":
            raise APIError("REVERSE_HF_SPACE_WD14_ONLY", "Hugging Face Space 云端免费模式仅支持 WD14 单模型打标", 422)
        if body.target_mode != "hf_space" or body.target_instance_id is not None:
            raise APIError("REVERSE_TARGET_INVALID", "云端免费反推必须使用 hf_space 目标模式", 422)
        effective_url, _, is_custom = hf_wd_tagger.get_runtime_config(store, owner)
        if body.expected_space_url is not None and body.expected_space_url != effective_url:
            raise APIError("HF_SPACE_TARGET_CHANGED", "Hugging Face Space 地址已变更，请重新预览并确认上传目标", 409)
        job_id = str(uuid.uuid4())
        try:
            reserved_cancel = reserve_hf_space_slot(job_id, store=store)
        except HfSpaceQueueFullError as exc:
            raise APIError(exc.code, exc.message, exc.status_code) from exc
        launched = False
        try:
            reverse_request = {
                "model_key": body.model_key, "model_label": model["label"],
                "tag_model_key": None, "tag_model_label": None,
                "output_style": body.output_style,
                "workflow_binding": None, "extra_instruction": "",
                "wd14_general_threshold": body.wd14_general_threshold,
                "wd14_character_threshold": body.wd14_character_threshold,
                "wd14_general_mcut": body.wd14_general_mcut,
                "wd14_character_mcut": body.wd14_character_mcut,
                "wd14_keep_rating": body.wd14_keep_rating,
                "wd14_replace_underscores": body.wd14_replace_underscores,
                "target_mode": "hf_space", "target_instance_id": None,
                "requested_spec_intent": HF_SPACE_SPEC, "effective_spec": HF_SPACE_SPEC,
                "borrowed_native": False,
                "hf_space_url": effective_url,
                "hf_space_custom": is_custom,
            }
            admitted = {
                "provider": "hf_space", "project_id": body.project_id, "job_kind": "image_reverse",
                "workflow_key": "tool/image-reverse", "workflow_version": "1.0.0", "model_id": body.model_key,
                "execution_policy": {"provider": "hf_space", "reuse_action": "hf_space"},
                "account_id": None, "requested_account_id": None, "auto_select_account": False,
                "max_runtime_minutes": 5,
                "instance_pool": "hf_space", "requested_spec": HF_SPACE_SPEC,
                "initial_requested_spec": HF_SPACE_SPEC,
                "reverse_stage_id": str(body.staged_image_id), "reverse_request": reverse_request,
                "reverse_queue_deadline": time.time() + 600, "generation_timeouts": False,
                "unit_rate": 0.0, "estimated_units": 0.0, "actual_units": 0.0,
                "cu_accounting_mode": "external_free",
                "snapshot": {"image_reverse": True, "hf_space": True},
            }
            created = False
            try:
                def before_insert_hf(session, row):
                    bind_stage(session, row, str(body.staged_image_id))

                job, created = repo.create_job(
                    owner, {"kind": "image_reverse", "project_id": body.project_id}, idempotency_key, admitted=admitted,
                    record_id=job_id, before_insert=before_insert_hf, request_hash=digest(raw),
                )
            except APIError:
                existing = _existing(repo, owner, idempotency_key, raw)
                if not existing:
                    raise
                job = existing
            except ValueError as exc:
                raise APIError("IDEMPOTENCY_CONFLICT", "相同幂等键不能用于不同参数", 409) from exc
            if created:
                thumb_written = False
                try:
                    persist_job_thumbnail(owner, job["id"], str(body.staged_image_id))
                    thumb_written = True
                    req_data = dict(job.get("reverse_request") or {})
                    summary = dict(req_data.get("source_summary") or {})
                    summary["has_thumbnail"] = True
                    req_data["source_summary"] = summary
                    job = repo.update("jobs", job["id"], {"reverse_request": req_data}, owner)
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "reverse thumbnail persist failed for job %s (%s)", job["id"], type(exc).__name__,
                    )
                    if thumb_written:
                        with contextlib.suppress(OSError):
                            delete_job_thumbnail(owner, job["id"])
                now = time.time()
                try:
                    job = repo.transition_job(
                        job["id"], owner, "running", "云端图片反推已启动",
                        {
                            "stage": "reverse_infer",
                            "stage_started": now,
                            "execution_started_at": now,
                            "task_deadline_epoch": now + 300,
                            "stage_progress": 5.0,
                            "stage_detail": "正在连接 Hugging Face Space…",
                        },
                        now,
                        expected_state="queued",
                    )
                    launch_hf_space_job(store, owner, job["id"], cancel_event=reserved_cancel)
                    launched = True
                except Exception:
                    try:
                        _rollback_unlaunched_hf_job(store, owner, job["id"], str(body.staged_image_id))
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Failed to rollback unlaunched hf_space job %s; marking failed", job["id"],
                        )
                        fail_now = time.time()
                        for expected in ("running", "queued"):
                            with contextlib.suppress(Exception):
                                repo.transition_job(
                                    job["id"], owner, "failed", "云端图片反推启动失败",
                                    {
                                        "error_code": "HF_SPACE_LAUNCH_FAILED",
                                        "error_message": "云端图片反推启动失败，请重试或改用 Colab",
                                        "stage_progress": None,
                                        "stage_detail": None,
                                        "execution_ended_at": fail_now,
                                        "actual_units": 0.0,
                                    },
                                    fail_now,
                                    expected_state=expected,
                                )
                        with contextlib.suppress(Exception):
                            delete_stage(store, owner, str(body.staged_image_id), job_id=job["id"])
                    raise
            return ok(public_job(job), request, 202)
        finally:
            if not launched:
                release_hf_space_slot(job_id)

    if body.provider == "llm_api":
        if body.model_key != "llm-api-vision" or tag_model is not None:
            raise APIError("REVERSE_LLM_MODEL_ONLY", "LLM 视觉 API 反推仅支持模型 llm-api-vision 且不支持附加标签模型", 422)
        if body.target_mode != "llm_api" or body.target_instance_id is not None:
            raise APIError("REVERSE_TARGET_INVALID", "LLM 视觉 API 反推必须使用 llm_api 目标模式", 422)

        binding, schema = _workflow_prompt(store, user, body)
        llm_defaults = openai_compat.get_llm_defaults(store, owner)
        provider_id = body.llm_provider_id or llm_defaults.get("default_vision_provider_id")
        if not provider_id:
            raise APIError("LLM_VISION_PROVIDER_REQUIRED", "请选择或配置默认支持视觉能力的 LLM 渠道", 422)
        prov = store.get("llm_providers", provider_id, owner)
        if not prov or prov.get("state") != "enabled" or not prov.get("supports_vision"):
            raise APIError("LLM_VISION_PROVIDER_UNAVAILABLE", "所选视觉渠道不存在、已停用或未启用视觉能力", 409)
        llm_model = str(prov.get("model") or "").strip()
        if not llm_model:
            raise APIError("LLM_MODEL_REQUIRED", "所选视觉渠道未配置模型名称", 422)

        if body.expected_provider_version is not None and int(body.expected_provider_version) != int(prov.get("version") or 0):
            raise APIError("LLM_PROVIDER_CHANGED", "视觉渠道配置版本已变更，请刷新确认后重新提交", 409)
        if body.expected_target is not None and body.expected_target != str(prov.get("canonical_target") or ""):
            raise APIError("LLM_PROVIDER_CHANGED", "视觉渠道目标地址已变更，请刷新确认后重新提交", 409)
        if body.expected_model is not None and body.expected_model != llm_model:
            raise APIError("LLM_PROVIDER_CHANGED", "视觉渠道模型已变更，请刷新确认后重新提交", 409)

        preset_id = body.llm_preset_id or llm_defaults.get("default_reverse_preset_id") or "builtin:reverse_default"
        preset = get_preset(store, owner, preset_id)
        if preset.get("scope") != "reverse":
            raise APIError("LLM_PRESET_SCOPE_INVALID", "所选预设不属于视觉反推作用域", 422)

        job_id = str(uuid.uuid4())
        try:
            reserved_cancel = reserve_llm_reverse_slot(job_id, store=store)
        except LlmReverseQueueFullError as exc:
            raise APIError(exc.code, exc.message, exc.status_code) from exc

        launched = False
        try:
            reverse_request = {
                "model_key": body.model_key,
                "model_label": model["label"],
                "tag_model_key": None,
                "tag_model_label": None,
                "output_style": body.output_style,
                "workflow_binding": binding,
                "extra_instruction": body.extra_instruction,
                "target_mode": "llm_api",
                "target_instance_id": None,
                "requested_spec_intent": LLM_API_SPEC,
                "effective_spec": LLM_API_SPEC,
                "borrowed_native": False,
                "llm_provider_id": prov["id"],
                "llm_provider_version": int(prov.get("version") or 0),
                "llm_provider_name": str(prov.get("name") or ""),
                "llm_canonical_target": str(prov.get("canonical_target") or ""),
                "llm_model": llm_model,
                "llm_preset_id": preset["id"],
                "llm_preset_name": str(preset.get("name") or ""),
            }
            admitted = {
                "provider": "llm_api",
                "project_id": body.project_id,
                "job_kind": "image_reverse",
                "workflow_key": "tool/image-reverse",
                "workflow_version": "1.0.0",
                "model_id": body.model_key,
                "execution_policy": {"provider": "llm_api", "reuse_action": "llm_api"},
                "account_id": None,
                "requested_account_id": None,
                "auto_select_account": False,
                "max_runtime_minutes": 5,
                "instance_pool": "llm_api",
                "requested_spec": LLM_API_SPEC,
                "initial_requested_spec": LLM_API_SPEC,
                "reverse_stage_id": str(body.staged_image_id),
                "reverse_request": reverse_request,
                "reverse_queue_deadline": time.time() + 600,
                "generation_timeouts": False,
                "unit_rate": 0.0,
                "estimated_units": 0.0,
                "actual_units": 0.0,
                "cu_accounting_mode": "external_free",
                "snapshot": {"image_reverse": True, "llm_api": True, "schema_spec": schema},
            }
            created = False
            try:
                def before_insert_llm(session, row):
                    bind_stage(session, row, str(body.staged_image_id))

                job, created = repo.create_job(
                    owner,
                    {"kind": "image_reverse", "project_id": body.project_id},
                    idempotency_key,
                    admitted=admitted,
                    record_id=job_id,
                    before_insert=before_insert_llm,
                    request_hash=digest(raw),
                )
            except APIError:
                existing = _existing(repo, owner, idempotency_key, raw)
                if not existing:
                    raise
                job = existing
            except ValueError as exc:
                raise APIError("IDEMPOTENCY_CONFLICT", "相同幂等键不能用于不同参数", 409) from exc

            if created:
                thumb_written = False
                try:
                    persist_job_thumbnail(owner, job["id"], str(body.staged_image_id))
                    thumb_written = True
                    req_data = dict(job.get("reverse_request") or {})
                    summary = dict(req_data.get("source_summary") or {})
                    summary["has_thumbnail"] = True
                    req_data["source_summary"] = summary
                    job = repo.update("jobs", job["id"], {"reverse_request": req_data}, owner)
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "reverse thumbnail persist failed for llm_api job %s (%s)", job["id"], type(exc).__name__,
                    )
                    if thumb_written:
                        with contextlib.suppress(OSError):
                            delete_job_thumbnail(owner, job["id"])
                now = time.time()
                try:
                    job = repo.transition_job(
                        job["id"],
                        owner,
                        "running",
                        "LLM 视觉反推已启动",
                        {
                            "stage": "reverse_infer",
                            "stage_started": now,
                            "execution_started_at": now,
                            "task_deadline_epoch": now + 300,
                            "stage_progress": 5.0,
                            "stage_detail": f"正在连接 {prov.get('name') or llm_model}…",
                        },
                        now,
                        expected_state="queued",
                    )
                    launch_llm_reverse_job(store, owner, job["id"], cancel_event=reserved_cancel)
                    launched = True
                except Exception:
                    try:
                        _rollback_unlaunched_hf_job(store, owner, job["id"], str(body.staged_image_id))
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Failed to rollback unlaunched llm_api job %s; marking failed", job["id"],
                        )
                        fail_now = time.time()
                        for expected in ("running", "queued"):
                            with contextlib.suppress(Exception):
                                repo.transition_job(
                                    job["id"],
                                    owner,
                                    "failed",
                                    "LLM 视觉反推启动失败",
                                    {
                                        "error_code": "LLM_REVERSE_LAUNCH_FAILED",
                                        "error_message": "LLM 视觉反推启动失败，请重试",
                                        "stage_progress": None,
                                        "stage_detail": None,
                                        "execution_ended_at": fail_now,
                                        "actual_units": 0.0,
                                    },
                                    fail_now,
                                    expected_state=expected,
                                )
                        with contextlib.suppress(Exception):
                            delete_stage(store, owner, str(body.staged_image_id), job_id=job["id"])
                    raise
            return ok(public_job(job), request, 202)
        finally:
            if not launched:
                release_llm_reverse_slot(job_id)

    if body.target_mode in {"hf_space", "llm_api"}:
        raise APIError("REVERSE_TARGET_INVALID", f"当前 provider 不支持 {body.target_mode} 目标模式", 422)
    requested = _compute_intent(body.compute_spec)
    binding, schema = _workflow_prompt(store, user, body)
    reuse = body.target_mode == "reuse_instance"
    if reuse != bool(body.target_instance_id):
        raise APIError("REVERSE_TARGET_INVALID", "请明确选择新建实例或指定一台复用实例", 422)
    instance = lease = None
    account = body.account_id
    borrowed = False
    eligible_account_ids: list[str] = []
    if reuse:
        instance = own(repo, "instances", body.target_instance_id, user)
        borrowed = instance_pool_of(instance) == POOL_NATIVE
        lease, effective, _, shortened, _ = _instance(repo, owner, instance, body, models, probe_native=False)
        if shortened and not body.confirm_lifetime_shortening:
            raise APIError("REVERSE_LIFETIME_CONFIRMATION_REQUIRED", "请确认缩短创作实例的保留时间", 409)
        account = instance.get("account_id")
    else:
        effective, _, eligible_account_ids = _pick_spec_with_accounts(repo, owner, body, models)
        account = _validate_allocation(repo, user, {"provider": body.provider, "account_id": account}).get("account_id")
        if body.provider == "colab" and account and not _google_status(repo, owner, account)["colab"]["connected"]:
            raise APIError("GOOGLE_NOT_CONNECTED", "请先授权对应 Google Colab 账户", 409)
        _check_cost(repo, owner, body)

    rate = _rate(repo, owner, body.provider, effective, instance)
    job_id = str(uuid.uuid4())
    effective_key = spec_key(effective)
    reverse_request = {
        "model_key": body.model_key, "model_label": model["label"],
        "tag_model_key": body.tag_model_key, "tag_model_label": tag_model["label"] if tag_model else None,
        "output_style": body.output_style,
        "workflow_binding": binding, "extra_instruction": body.extra_instruction,
        "wd14_general_threshold": body.wd14_general_threshold, "wd14_character_threshold": body.wd14_character_threshold,
        "wd14_general_mcut": body.wd14_general_mcut, "wd14_character_mcut": body.wd14_character_mcut,
        "wd14_keep_rating": body.wd14_keep_rating, "wd14_replace_underscores": body.wd14_replace_underscores,
        "target_mode": body.target_mode, "target_instance_id": body.target_instance_id,
        "requested_spec_intent": requested, "effective_spec": effective_key, "borrowed_native": borrowed,
    }
    from .gpu.account_selection import DEFAULT_GPU_STRATEGY, normalize_strategy

    user_auto_account = not reuse and not bool(body.account_id)
    account_strategy = (
        normalize_strategy(body.account_selection_strategy, default=DEFAULT_GPU_STRATEGY)
        if user_auto_account
        else None
    )
    policy = {
        "provider": body.provider, "account_id": account,
        **({"account_selection_strategy": account_strategy} if account_strategy is not None else {}),
        "lifecycle": body.lifecycle,
        "retain_idle_minutes": body.retain_idle_minutes, "max_runtime_minutes": body.max_runtime_minutes,
        "reuse_action": "reuse" if reuse else "new", "instance_id": body.target_instance_id,
        "confirm_lifetime_shortening": body.confirm_lifetime_shortening,
    }
    admitted = {
        "provider": body.provider, "project_id": body.project_id, "job_kind": "image_reverse",
        "workflow_key": "tool/image-reverse", "workflow_version": "1.0.0", "model_id": body.model_key,
        "execution_policy": policy, "account_id": account,
        "requested_account_id": None if user_auto_account else account,
        "auto_select_account": user_auto_account,
        **({"account_selection_strategy": account_strategy} if account_strategy is not None else {}),
        **({"eligible_account_ids": eligible_account_ids} if user_auto_account and eligible_account_ids else {}),
        "max_runtime_minutes": body.max_runtime_minutes,
        "instance_pool": POOL_NATIVE if borrowed else POOL_CREATION, "requested_spec": effective_key,
        "initial_requested_spec": effective_key,
        "reverse_stage_id": str(body.staged_image_id), "reverse_request": reverse_request,
        "reverse_queue_deadline": time.time() + 86400, "generation_timeouts": not borrowed,
        "unit_rate": rate, "estimated_units": round(rate * body.max_runtime_minutes, 4) if rate is not None else None,
        "cu_accounting_mode": "native_session_reference" if borrowed else "session_proportional",
        "snapshot": {"image_reverse": True, "schema_spec": schema},
    }
    if borrowed:
        admitted.update(instance_id=instance["id"], lease_id=lease["id"],
                        drive_account_id=lease.get("drive_account_id"),
                        borrowed_native_session_id=ccu._session_id(owner, instance["id"]))
    reserved = created = False
    try:
        if borrowed:
            reverse_borrow.reserve(repo, owner, instance["id"], lease["id"], job_id)
            reserved = True
            if reverse_borrow.probe(repo, owner, lease) != "idle":
                raise APIError("NATIVE_INSTANCE_BUSY", "原生 ComfyUI 队列忙碌或当前无法确认空闲", 409)

        def before_insert(session, row):
            if borrowed:
                fresh = reverse_borrow._locked(session, reverse_borrow.GpuLeaseRow, owner, lease["id"])
                if not fresh or reverse_borrow.borrowed(fresh.data) != job_id:
                    raise APIError("NATIVE_INSTANCE_BUSY", "原生借用已失效，请重新确认", 409)
            bind_stage(session, row, str(body.staged_image_id))

        job, created = repo.create_job(
            owner, {"kind": "image_reverse", "project_id": body.project_id}, idempotency_key, admitted=admitted,
            record_id=job_id, before_insert=before_insert, request_hash=digest(raw),
        )
    except APIError:
        existing = _existing(repo, owner, idempotency_key, raw)
        if not existing:
            raise
        job = existing
    except ValueError as exc:
        raise APIError("IDEMPOTENCY_CONFLICT", "相同幂等键不能用于不同参数", 409) from exc
    finally:
        if reserved and not created:
            reverse_borrow.release(repo, owner, instance["id"], lease["id"], job_id)
    if created:
        thumb_written = False
        try:
            persist_job_thumbnail(owner, job["id"], str(body.staged_image_id))
            thumb_written = True
            req_data = dict(job.get("reverse_request") or {})
            summary = dict(req_data.get("source_summary") or {})
            summary["has_thumbnail"] = True
            req_data["source_summary"] = summary
            job = repo.update("jobs", job["id"], {"reverse_request": req_data}, owner)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "reverse thumbnail persist failed for job %s (%s)", job["id"], type(exc).__name__,
            )
            if thumb_written:
                with contextlib.suppress(OSError):
                    delete_job_thumbnail(owner, job["id"])
    return ok(public_job(job), request, 202)


_NO_STORE_HEADERS = {
    "Cache-Control": "private, no-store",
    "Pragma": "no-cache",
    "X-Content-Type-Options": "nosniff",
}


@router.get("/jobs/{job_id}/thumbnail")
def job_thumbnail(job_id: Id, user=Depends(current_user), store=Depends(get_store)):
    repo = Repository(store)
    job = own(repo, "jobs", job_id, user)
    if job.get("job_kind") != "image_reverse" or job.get("history_cleared_at") is not None:
        return Response(status_code=404, headers=_NO_STORE_HEADERS)
    content = read_job_thumbnail(user["id"], job["id"])
    if content is None:
        return Response(status_code=404, headers=_NO_STORE_HEADERS)
    return Response(content=content, media_type="image/webp", headers=_NO_STORE_HEADERS)


@router.get("/jobs/{job_id}/native-session")
def native_session(job_id: Id, request: Request, user=Depends(current_user), store=Depends(get_store)):
    repo = Repository(store)
    job = own(repo, "jobs", job_id, user)
    session_id = job.get("borrowed_native_session_id")
    session = repo.get("instance_usage_segments", session_id, user["id"]) if session_id else None
    if not session:
        raise APIError("REVERSE_NATIVE_SESSION_UNAVAILABLE", "原生会话账单尚不可用", 404)
    return ok({key: session.get(key) for key in (
        "id", "state", "gpu_label", "started_at", "ended_at", "actual_cu", "estimated_cu",
    )}, request)


@hf_settings_router.get("")
def get_hf_reverse_settings(request: Request, user=Depends(current_user), store=Depends(get_store)):
    return ok(hf_wd_tagger.get_public_config(store, user["id"]), request)


@hf_settings_router.put("")
def put_hf_reverse_settings(body: dict, request: Request, user=Depends(current_user), store=Depends(get_store)):
    admin(user)
    try:
        saved = hf_wd_tagger.save_config(store, user["id"], body)
    except ValueError as exc:
        raise APIError("INVALID_HF_REVERSE_SETTINGS", str(exc), 422) from exc
    return ok(saved, request)


@hf_settings_router.post("/test")
def test_hf_reverse_settings(
    request: Request,
    body: dict | None = Body(default=None),
    user=Depends(current_user),
    store=Depends(get_store),
):
    admin(user)
    try:
        result = hf_wd_tagger.test_hf_reverse_settings(store, user["id"], body or {})
    except ValueError as exc:
        raise APIError("INVALID_HF_REVERSE_SETTINGS", str(exc), 422) from exc
    except hf_wd_tagger.HfSpaceReverseError as exc:
        raise APIError(exc.code, exc.message, exc.status_code) from exc
    return ok(result, request)
