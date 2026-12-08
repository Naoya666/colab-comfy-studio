"""Job admission domain service: validate, freeze inputs, estimate and persist."""
import copy
import os

from .common import APIError, own
from .gpu import loras as lora_registry
from .gpu.compute import GpuConfig
from .gpu.inputs import lock_staged_input_assets, resolve_input_images
from .gpu.instances import POOL_CREATION, InstanceService, instance_pool_of
from .gpu.manifest import bind_parameters, digest, resolve_parameters, validate_manifest
from .gpu.rates import estimate as estimate_units
from .gpu.rates import length_factor, mode_param
from .gpu.registry import Registry
from .gpu.repository import Repository
from .gpu.specs import (
    compatibility_signature,
    gpu_spec_order_settings,
    is_below_workflow_default,
    resolve_compute,
    spec_id,
    spec_key,
)
from .job_schemas import normalize_policy
from .prompt_library import (
    admit_with_wildcard_sequence,
    expand_wildcards_in_params,
)


def repo_registry(st, user):
    repo = Repository(st)
    registry = Registry(repo)
    registry.ensure_bootstrapped(user["id"])
    return repo, registry


def _job_estimate(repo, owner, workflow, policy, cfg, params) -> dict:
    """Estimate the cost of the submitted workflow and inputs."""
    if policy["provider"] == "mock":
        return {"estimated_units": 0.0, "unit_rate": cfg.unit_rate}
    cap = policy["max_runtime_minutes"]
    manifest = workflow["manifest"]
    picked = mode_param(manifest)
    mode = params.get(picked[0]) if picked else None
    live_rate = None
    if policy.get("instance_id") and policy.get("account_id"):
        from .gpu.ccu import instance_live_rate

        with repo.store.db_lock(), repo.store.Session() as session:
            live_rate = instance_live_rate(session, owner, policy["account_id"], policy["instance_id"])
    spec = policy.get("resolved_compute_spec") or manifest.get("compute_spec")
    units, rate = estimate_units(repo, owner, workflow["workflow_key"], manifest, spec, cap,
                                 mode=mode, fallback_rate=cfg.unit_rate, live_rate_hourly=live_rate)
    if units is not None:
        units = round(min(units * length_factor(manifest, params), cap * rate), 3)
    return {"estimated_units": units, "unit_rate": rate}


def _resource(repo, kind, resource_id, user, code, message):
    """Read a v0.2 resource through the owner-scoped Repository boundary."""
    value = repo.get(kind, resource_id, user["id"])
    if not value:
        raise APIError(code, message, 404)
    return value


def _account_is_usable(account: dict) -> bool:
    return (
        not account.get("archived") and not account.get("disabled")
        and account.get("enabled") is not False and account.get("allow_allocation") is not False
        and account.get("provider", "colab") in {"colab", "google"}
        and not account.get("is_mock")
    )


def _colab_eligibility(repo, owner, row, credentials, *, status_checker=None, **kwargs):
    from .gpu.account_health import colab_account_eligibility

    allowed, code = colab_account_eligibility(row, credentials, **kwargs)
    if code == "ACCOUNT_COLAB_NOT_CONNECTED" and row.get("colab_auth_state") is None:
        status = (status_checker or _google_status)(repo, owner, row.get("account_id") or row["id"])["colab"]
        if status.get("connected"):
            return colab_account_eligibility({**row, "colab_auth_state": "healthy"}, credentials, **kwargs)
    return allowed, code


def _eligible_colab_accounts(repo, owner, *, project_id=None, allow_test_stub=False, requested_spec=None):
    rows = [row for row in repo.list("accounts", owner) if _account_is_usable(row)]
    credentials = repo.list("credentials", owner)
    valid, rejected = [], []
    for row in rows:
        usable, code = _colab_eligibility(
            repo, owner, row, credentials, project_id=project_id, allow_test_stub=allow_test_stub,
            requested_spec=requested_spec,
        )
        (valid if usable else rejected).append(row if usable else code)
    return valid, rejected


def _require_colab_account(
    repo,
    owner,
    account,
    *,
    require_allocation=True,
    allow_test_stub=False,
    status_checker=None,
    requested_spec=None,
):
    from .gpu.account_health import account_error

    row = _resource(repo, "accounts", account, {"id": owner}, "ACCOUNT_NOT_FOUND", "指定的 Google 账号不存在或不属于当前用户")
    usable, code = _colab_eligibility(
        repo, owner, row, repo.list("credentials", owner), require_allow_allocation=require_allocation,
        allow_test_stub=allow_test_stub, status_checker=status_checker, requested_spec=requested_spec,
    )
    if not usable:
        raise account_error(code, account_alias=row.get("alias"), spec=requested_spec)
    return row


def _has_reusable_creation_instance(
    repo,
    owner_id: str,
    provider: str,
    account_id: str | None,
    target_spec: dict | None,
    order_table: list[dict] | None,
    *,
    allow_busy: bool = False,
    allowed_account_ids: set[str] | None = None,
) -> bool:
    """Return True if an active creation-pool instance can be reused instead of allocating a new VM."""
    from .gpu.specs import compare_specs

    idle_states = {"ready", "retained_idle"}
    non_reusable = {"released", "deleted", "releasing", "unknown", "cleanup_pending", "quarantined", "transferring"}
    for inst in repo.list("instances", owner_id):
        if instance_pool_of(inst) != POOL_CREATION:
            continue
        state = str(inst.get("state") or "").lower()
        if allow_busy:
            if state in non_reusable:
                continue
        else:
            if state not in idle_states or inst.get("current_job_id") is not None:
                continue
        if inst.get("manual_stop_requested") or inst.get("force_stop") or inst.get("runtime_deleted") or inst.get("cleanup_claim_token"):
            continue
        if inst.get("provider", provider) != provider:
            continue
        inst_account_id = inst.get("account_id")
        if account_id and inst_account_id != account_id:
            continue
        if allowed_account_ids is not None and inst_account_id not in allowed_account_ids:
            continue
        if target_spec is None:
            return True
        actual = inst.get("runtime_spec_reported") or inst.get("runtime_spec_requested")
        if not isinstance(actual, dict):
            continue
        try:
            if compare_specs(dict(actual), dict(target_spec), order_table) in {"equal", "higher"}:
                return True
        except ValueError:
            continue
    return False


def _validate_allocation(repo, user, policy: dict) -> dict:
    """Validate explicit account/instance requests without cross-identity fallback."""
    checked = dict(policy)
    account = None
    if checked.get("account_id"):
        account = _resource(repo, "accounts", checked["account_id"], user,
                            "ACCOUNT_NOT_FOUND", "指定的 Google 账号不存在或不属于当前用户")
        if checked["provider"] == "colab":
            _require_colab_account(repo, user["id"], checked["account_id"])
        elif account.get("archived") or account.get("enabled") is False:
            raise APIError("ACCOUNT_UNAVAILABLE", "指定账号已停用、未授权或不允许自动分配", 409)

    if checked.get("instance_id"):
        instance = _resource(repo, "instances", checked["instance_id"], user,
                             "INSTANCE_NOT_FOUND", "指定 GPU 实例不存在或不属于当前用户")
        if instance_pool_of(instance) != POOL_CREATION:
            raise APIError("INSTANCE_POOL_MISMATCH", "指定实例不属于创作池，不能跨域复用", 409)
        state = str(instance.get("state", "")).lower()
        if state in {"released", "deleted", "releasing", "unknown", "cleanup_pending", "quarantined"}:
            raise APIError("INSTANCE_UNAVAILABLE", "指定 GPU 实例已释放或当前不可复用", 409)
        instance_account = instance.get("account_id")
        if instance_account and checked.get("account_id") and instance_account != checked["account_id"]:
            raise APIError("ACCOUNT_INSTANCE_CONFLICT", "指定账号与实例不属于同一身份", 422)
        if instance_account and not checked.get("account_id"):
            checked["account_id"] = instance_account
            account = _resource(repo, "accounts", instance_account, user,
                                "ACCOUNT_NOT_FOUND", "实例所属账号不存在或不属于当前用户")
            if checked["provider"] == "colab":
                _require_colab_account(repo, user["id"], instance_account)
            elif account.get("archived") or account.get("enabled") is False:
                raise APIError("ACCOUNT_UNAVAILABLE", "实例所属账号已停用或未授权", 409)
        if instance.get("provider") and instance["provider"] != checked["provider"]:
            raise APIError("PROVIDER_INVALID", "指定实例与请求 Provider 不匹配", 422)
        if checked.get("reuse_action") != "reuse" and (instance.get("current_job_id") or state in {"busy", "running"}):
            raise APIError("INSTANCE_BUSY", "指定 GPU 实例当前正在执行其他任务", 409)

    if checked.get("reuse_action") == "replace" and checked.get("replace_instance_id"):
        target = _resource(repo, "instances", checked["replace_instance_id"], user,
                           "INSTANCE_NOT_FOUND", "待替换的 GPU 实例不存在或不属于当前用户")
        if instance_pool_of(target) != POOL_CREATION:
            raise APIError("INSTANCE_POOL_MISMATCH", "只能温和替换创作池实例，不能操作原生或一次性实例", 409)
        target_state = str(target.get("state", "")).lower()
        if target_state in {"unknown", "quarantined"}:
            raise APIError("INSTANCE_UNAVAILABLE", "待替换的 GPU 实例状态未知或异常，请先在算力页处理", 409)
        if target.get("provider") and target["provider"] != checked["provider"]:
            raise APIError("PROVIDER_INVALID", "待替换实例与请求 Provider 不匹配", 422)

    if checked["provider"] == "colab" and not checked.get("account_id"):
        from .gpu.account_health import account_error

        usable, rejected = _eligible_colab_accounts(repo, user["id"])
        if not usable and any(code in {"ACCOUNT_COLAB_REAUTH_REQUIRED", "OAUTH_CLIENT_MISCONFIGURED"} for code in rejected):
            raise account_error("ALL_ACCOUNTS_REAUTH_REQUIRED")
        if not usable and not rejected and repo.list("accounts", user["id"]):
            raise APIError("ACCOUNT_UNAVAILABLE", "没有允许分配且已授权的 Google 账号", 409)
        if len(usable) == 1:
            checked["account_id"] = usable[0].get("account_id") or usable[0]["id"]
    return checked


def _google_status(repo, owner_id, account_id):
    from .gpu.google import GoogleService

    return GoogleService(repo, owner_id, account_id=account_id).status()


def _resolve_drive_account_id(repo, owner_id, account_id):
    from .gpu.accounts import AccountService

    return AccountService(repo, owner_id).resolve_drive_account_id(account_id)


def _account_alias_snapshot(repo, owner_id, account_id):
    if not account_id:
        return None
    account = repo.get("accounts", account_id, owner_id)
    if not isinstance(account, dict):
        return None
    return account.get("alias") or account.get("label") or None


def admit_job(st, user, body, key, *, _wildcard_sequence=None, **options):
    if _wildcard_sequence is not None:
        return _admit_job(st, user, body, key, _wildcard_sequence, **options)
    return admit_with_wildcard_sequence(
        st, user["id"], lambda sequence: _admit_job(st, user, body, key, sequence, **options),
    )


def _admit_job(
    st,
    user,
    body,
    key,
    sequence,
    *,
    validate_only=False,
    creation=None,
    before_create=None,
    _lock_held: bool = False,
    extra_job_fields: dict | None = None,
):
    repo, registry = repo_registry(st, user)
    if not key or len(key) > 200:
        raise APIError("IDEMPOTENCY_REQUIRED", "必须提供 Idempotency-Key，重试必须沿用原值")
    if hasattr(repo, "get_by_idempotency_key"):
        existing = repo.get_by_idempotency_key("jobs", user["id"], key)
    else:
        existing = next((j for j in repo.list("jobs", user["id"]) if j.get("idempotency_key") == key), None)
    if existing:
        same = (existing.get("creation_body_hash") == creation["creation_body_hash"]
                if creation and creation.get("creation_key_id") else existing.get("body_hash") == digest(body))
        if not same:
            raise APIError("IDEMPOTENCY_CONFLICT", "相同幂等键不能用于不同参数", 409)
        return existing
    project = own(st, "projects", body["project_id"], user)
    cfg = GpuConfig.from_env()
    normalized_policy = normalize_policy(body["execution_policy"])
    user_auto_account = not bool(normalized_policy.get("account_id")) and not bool(normalized_policy.get("instance_id"))
    policy = _validate_allocation(repo, user, normalized_policy)
    if policy["provider"] not in {"mock", "colab"}:
        raise APIError("PROVIDER_INVALID", "仅允许已配置的 mock 或 colab Provider")
    if policy["provider"] == "colab" and not cfg.real_enabled:
        raise APIError("REAL_GPU_DISABLED", "真实 GPU 默认关闭：请先配置 OAuth 并完成模型审查")
    try:
        workflow = registry.get_workflow(user["id"], body["workflow_key"], body["workflow_version"])
    except KeyError as exc:
        raise APIError("WORKFLOW_UNPUBLISHED", "工作流未发布或与模型不匹配", 404) from exc
    if workflow.get("state") != "published" or workflow["model_id"] != body["model_id"]:
        raise APIError("WORKFLOW_UNPUBLISHED", "工作流未发布或与模型不匹配")
    model = next((m for m in registry.models(user["id"]) if m["model_id"] == body["model_id"]), None)
    if not model or not model.get("enabled"):
        raise APIError("MODEL_UNAVAILABLE", "模型尚未通过许可、权重与硬件验证")
    if bool(model.get("is_mock")) != (policy["provider"] == "mock"):
        raise APIError("EXECUTOR_MISMATCH", "模拟模板只能使用 Mock，真实模型不能伪装模拟成功")
    validate_manifest(workflow["manifest"], workflow["api_graph"], workflow["object_info"])
    order_table = gpu_spec_order_settings(st, user["id"])["ordered_specs"]
    if creation:
        # Creation API reuses compatible creation-pool instances by workflow default;
        # config.gpu is checked against workflow default only when booting a new VM
        # (inside before_create and InstanceService.allocate).
        override = policy.get("compute_spec")
        if override is not None:
            requested_key = spec_key(override)
            requested_spec = {"key": requested_key}
            verified = workflow["manifest"].get("verified_compute_specs") or (
                [workflow["manifest"]["compute_spec"]] if workflow["manifest"].get("compute_spec") else []
            )
            compute_warnings = (
                []
                if any(spec_key(s) == requested_key for s in verified)
                else ["此 GPU 规格尚未经过该工作流验证，可能运行失败；不会自动修改参数或切换 GPU。"]
            )
        else:
            requested_spec, compute_warnings = resolve_compute(workflow["manifest"], None)
    else:
        requested_spec, compute_warnings = resolve_compute(workflow["manifest"], policy.get("compute_spec"))
        if (
            policy["provider"] == "colab"
            and requested_spec is not None
            and is_below_workflow_default(workflow["manifest"], requested_spec, order_table)
        ):
            wf_default = workflow["manifest"]["compute_spec"]
            raise APIError(
                "GPU_SPEC_BELOW_WORKFLOW_DEFAULT",
                f"所选 GPU 规格（{spec_id(requested_spec)}）低于工作流默认最低规格（{spec_id(wf_default)}），不支持降配运行",
                422,
            )
    policy["resolved_compute_spec"] = requested_spec.get("key") if requested_spec else None
    if policy["provider"] == "colab" and not policy.get("instance_id"):
        from .gpu.account_health import (
            account_allows_allocation_spec,
            account_error,
            normalize_allocation_key,
        )

        resolved_spec = policy.get("resolved_compute_spec")
        reuse_baseline = (
            workflow["manifest"].get("compute_spec")
            if creation and isinstance(workflow["manifest"].get("compute_spec"), dict)
            else resolved_spec
        )
        can_reuse_existing = policy.get("reuse_action") not in {"new", "replace"}
        allow_busy_reuse = bool(creation) or policy.get("reuse_action") == "reuse"
        if not user_auto_account and policy.get("account_id"):
            acct_row = repo.get("accounts", policy["account_id"], user["id"])
            if acct_row and resolved_spec and not account_allows_allocation_spec(acct_row, resolved_spec):
                if not (
                    can_reuse_existing
                    and _has_reusable_creation_instance(
                        repo,
                        user["id"],
                        "colab",
                        policy["account_id"],
                        reuse_baseline,
                        order_table,
                        allow_busy=allow_busy_reuse,
                    )
                ):
                    raise account_error(
                        "ACCOUNT_SPEC_ALLOCATION_DISABLED",
                        account_alias=acct_row.get("alias"),
                        spec=resolved_spec,
                    )
        else:
            usable, _ = _eligible_colab_accounts(repo, user["id"], project_id=project["id"])
            if usable and resolved_spec:
                spec_usable = [row for row in usable if account_allows_allocation_spec(row, resolved_spec)]
                if not spec_usable:
                    usable_ids = {str(row.get("account_id") or row["id"]) for row in usable}
                    if not (
                        can_reuse_existing
                        and _has_reusable_creation_instance(
                            repo,
                            user["id"],
                            "colab",
                            None,
                            reuse_baseline,
                            order_table,
                            allow_busy=allow_busy_reuse,
                            allowed_account_ids=usable_ids,
                        )
                    ):
                        spec_label = normalize_allocation_key(resolved_spec) or "所选算力"
                        raise APIError(
                            "ACCOUNT_SPEC_ALLOCATION_DISABLED",
                            f"当前没有允许分配 {spec_label} 的可用 Google 账号，请在账号设置中开启",
                            409,
                        )
    from .gpu.account_selection import DEFAULT_GPU_STRATEGY, normalize_strategy

    account_strategy = (
        normalize_strategy(policy.get("account_selection_strategy"), default=DEFAULT_GPU_STRATEGY)
        if user_auto_account
        else None
    )
    if account_strategy is not None:
        policy["account_selection_strategy"] = account_strategy
    compute_fields = {
        "instance_pool": POOL_CREATION,
        "requested_spec": requested_spec,
        "initial_requested_spec": requested_spec,
        "auto_select_account": user_auto_account,
        **({"account_selection_strategy": account_strategy} if account_strategy is not None else {}),
        "compute_warnings": compute_warnings,
        "workflow_version_id": workflow["id"],
        "generation_timeouts": True,
        "reuse_action": policy.get("reuse_action", "auto"),
    }
    if policy.get("reuse_action") == "replace" and policy.get("replace_instance_id"):
        compute_fields["wait_for_deleted_instance_id"] = policy["replace_instance_id"]
    preset = own(repo, "presets", body["preset_id"], user) if body.get("preset_id") else None
    if preset and preset["workflow_version_id"] != workflow["id"]:
        raise APIError("PRESET_INCOMPATIBLE", "预设属于不同工作流版本，请先迁移预设")
    params = resolve_parameters(
        workflow["manifest"], body["params"], preset.get("overrides") if preset else None
    )
    params, wildcard_expansions = expand_wildcards_in_params(
        user["id"],
        workflow["manifest"],
        params,
        advance_seq=True,
        sequence=sequence,
    )
    preserve_original = body.get("preserve_original_images")
    if preserve_original is not None and not isinstance(preserve_original, bool):
        raise APIError("VALIDATION_ERROR", "preserve_original_images 必须为布尔值")
    bind_params, input_files = resolve_input_images(
        lambda aid: own(st, "assets", aid, user),
        project["id"],
        workflow["manifest"],
        params,
        preserve_original=preserve_original,
    )
    bound = bind_parameters(workflow["manifest"], workflow["api_graph"], bind_params)
    for asset_id in body["asset_ids"]:
        own(st, "assets", asset_id, user)
    snapshot = {
        "manifest": workflow["manifest"],
        "api_graph": workflow["api_graph"],
        "object_info": workflow["object_info"],
        "resolved_params": params,
        "bound_graph": bound,
        "input_files": input_files,
        "workflow_sha256": workflow["sha256"],
        "model_revision": model.get("revision"),
        "dependency_lock": workflow["manifest"].get("dependencies", {}),
        **({"wildcard_expansions": wildcard_expansions} if wildcard_expansions else {}),
    }
    snapshot["runtime_compute_spec"] = policy["resolved_compute_spec"]
    if creation:
        snapshot["creation_api"] = True
        if creation.get("warmup"):
            snapshot["creation_warmup"] = True
    if policy["provider"] == "colab":
        if not workflow.get("review_approved") or workflow.get("smoke_test_kind") != "real":
            raise APIError("REVIEW_REQUIRED", "真实工作流尚未通过后台审核及真实冒烟")
        snapshot["manifest"] = {**snapshot["manifest"], "state": "published", "reviewed": True}
        account = policy.get("account_id")
        if account:
            connected = _google_status(repo, user["id"], account)["colab"]["connected"]
        else:
            candidates, _ = _eligible_colab_accounts(repo, user["id"])
            connected = bool(candidates)
            if not connected and not repo.list("accounts", user["id"]):
                connected = _google_status(repo, user["id"], None)["colab"]["connected"]
        if not connected:
            raise APIError("GOOGLE_NOT_CONNECTED", "请先授权对应 Google Colab 账户")
    # After the published stamp, so the curated LoRA weight files stay in the manifest the runtime restores.
    if body.get("loras"):
        _apply_loras(repo, user, workflow, body["loras"], snapshot, policy["provider"])
    from .gpu.model_dependencies import approved_alternates, bind, runtime_copy
    from .gpu.model_library import ModelLibrary
    from .gpu.model_sources import ModelError
    library = ModelLibrary(repo, user["id"])
    model_drive_account = None
    binding = None
    try:
        binding = next((r for r in repo.list("model_dependencies", user["id"])
                        if r.get("workflow_id") == workflow["id"]), None)
        if body.get("model_overrides"):
            binding = library.dependency_record(workflow["id"])
            dependencies = copy.deepcopy(binding["dependencies"])
            for override in body["model_overrides"]:
                dep = next((d for d in dependencies if d["id"] == override.get("dependency_id")), None)
                if dep is None:
                    raise ModelError("任务模型覆盖引用了未知依赖")
                replacement = library.get(override.get("model_id"))
                dep.update(bind(dep, replacement, confirm_unknown=override.get("confirm_unknown") is True,
                                strengths=override.get("strengths"), disabled=override.get("disabled") is True))
            binding = {**binding, "dependencies": dependencies}
        if binding:
            bound_models = []
            model_ids = sorted({d.get("model_id") for d in binding["dependencies"] if d.get("model_id")})
            if policy["provider"] == "colab" and not creation:
                from concurrent.futures import ThreadPoolExecutor

                from .gpu.node_persistence import env_flag

                if len(model_ids) > 1 and env_flag("CREATION_FAST_CONTROL_PLANE", True):
                    # Prime lazy DriveStorage on the main thread before concurrent metadata checks.
                    _ = library.drive
                    with ThreadPoolExecutor(max_workers=min(6, len(model_ids))) as pool:
                        bound_models = list(pool.map(library.check_remote, model_ids))
                else:
                    bound_models = [library.check_remote(ident) for ident in model_ids]
            else:
                bound_models = [library.get(ident) for ident in model_ids]
            drive_accounts = {m.get("drive_account_id") for m in bound_models if m.get("drive_account_id")}
            if len(drive_accounts) > 1:
                raise ModelError("本次模型来自不同 Drive 账号，请先统一存储账号")
            model_drive_account = next(iter(drive_accounts), None)
            if policy["provider"] == "colab" and model_drive_account:
                from .gpu.account_health import require_drive_account

                require_drive_account(repo, user["id"], model_drive_account, resolve=False)
            snapshot = runtime_copy(snapshot, binding["dependencies"], bound_models,
                                    approved=approved_alternates(repo, user["id"], workflow))
    except ModelError as exc:
        raise APIError("MODEL_DEPENDENCIES_NOT_READY", str(exc), 409) from exc
    finally:
        library.close()
    if policy["provider"] == "colab" and os.getenv("GPU_STORAGE", "local").strip().lower() == "drive" and not model_drive_account:
        from .gpu.account_health import require_drive_account

        if policy.get("account_id"):
            require_drive_account(repo, user["id"], policy["account_id"])
        compute_fields["requires_drive"] = True
    environment = {k: v for k, v in snapshot.items() if k not in {"creation_api", "creation_warmup"}}
    compute_fields["compatibility_signature"] = compatibility_signature(
        policy["provider"], environment, requested_spec, workflow["workflow_key"], workflow["workflow_version"]
    )
    compute_fields["creation_fingerprint"] = compatibility_signature(
        policy["provider"], {k: v for k, v in environment.items() if k != "runtime_compute_spec"},
        None, workflow["workflow_key"], workflow["workflow_version"],
    )
    if creation:
        compute_fields.update(creation, creation_binding_digest=digest(
            {"dependencies": binding["dependencies"] if binding else None}))
    account_alias = _account_alias_snapshot(repo, user["id"], policy.get("account_id"))
    if validate_only:
        return {**body, **compute_fields, "execution_policy": policy,
                **({"account_alias_snapshot": account_alias} if account_alias else {}),
                "requested_account_id": policy.get("account_id"),
                "requested_instance_id": policy.get("instance_id"),
                **({"drive_account_id": model_drive_account or _resolve_drive_account_id(repo, user["id"], policy.get("account_id"))} if model_drive_account or policy.get("account_id") else {}),
                "snapshot": snapshot, "params": params,
                "resolved_seed": params.get("seed"),
                "max_runtime_minutes": policy["max_runtime_minutes"],
                **({"max_allocation_attempts": policy["max_allocation_attempts"]} if policy.get("max_allocation_attempts") is not None else {}),
                **_job_estimate(repo, user["id"], workflow, policy, cfg, params)}
    # A worker cannot observe a queued record without its immutable snapshot.
    replace_target = (
        policy.get("replace_instance_id")
        if policy.get("reuse_action") == "replace" and policy.get("replace_instance_id")
        else None
    )
    from contextlib import nullcontext

    lock_cm = nullcontext(True) if _lock_held else st.admission_lock()
    with lock_cm as acquired:
        if not acquired:
            raise APIError("SCHEDULER_BUSY", "队列正在同步，请用相同幂等键稍后重试", 503, True)
        from .gpu.native import guard_generation

        if repo.get("workflows", workflow["id"], user["id"]) is None:
            raise APIError("WORKFLOW_UNPUBLISHED", "工作流版本已删除", 409)
        if before_create:
            sequence.verify()
            reused = before_create(repo, {**compute_fields, "snapshot": snapshot, "execution_policy": policy})
            if reused:
                return reused
            from .gpu.cu_guard import CuGuardService
            CuGuardService(repo).check(user["id"], policy["provider"], policy.get("account_id"), policy.get("instance_id"))
        else:
            guard_generation(repo, user["id"], policy)
        admitted_payload = {
            **compute_fields,
            "execution_policy": policy,
            **({"account_id": policy.get("account_id")} if policy.get("account_id") else {}),
            **({"account_alias_snapshot": account_alias} if account_alias else {}),
            "requested_account_id": policy.get("account_id"),
            "requested_instance_id": policy.get("instance_id"),
            **({"drive_account_id": model_drive_account or _resolve_drive_account_id(repo, user["id"], policy.get("account_id"))} if model_drive_account or policy.get("account_id") else {}),
            "snapshot": snapshot,
            "params": params,
            **({"prompt_composition": copy.deepcopy(body["prompt_composition"])} if body.get("prompt_composition") is not None else {}),
            "resolved_seed": params.get("seed"),
            "atelier_project_id": project.get("atelier_project_id"),
            "max_runtime_minutes": policy["max_runtime_minutes"],
            **({"max_allocation_attempts": policy["max_allocation_attempts"]} if policy.get("max_allocation_attempts") is not None else {}),
            **_job_estimate(repo, user["id"], workflow, policy, cfg, params),
        }
        if isinstance(extra_job_fields, dict):
            admitted_payload.update(extra_job_fields)
        with lock_staged_input_assets(st, user["id"], [admitted_payload["snapshot"]]):
            job, created = repo.create_job(
                user["id"], body, key, admitted=admitted_payload,
                before_insert=lambda session, _row: sequence.persist(session),
            )
        if created:
            repo.event(job["id"], user["id"], "queued", "任务已持久化；请求规格：" + str(requested_spec) + "；" + "；".join(compute_warnings))
    if replace_target:
        # Gentle stop runs outside the outer admission_lock because request_gentle_stop takes its own lock.
        InstanceService(repo).request_gentle_stop(user["id"], replace_target, f"replace:{job['id']}")
    return job


def preview_job_reuse(st, user, body: dict) -> dict:
    """Preview creation-pool reuse/conflict/lifetime shortening before frontend submission."""
    repo, registry = repo_registry(st, user)
    try:
        workflow = registry.get_workflow(user["id"], body["workflow_key"], body["workflow_version"])
    except KeyError as exc:
        raise APIError("WORKFLOW_UNPUBLISHED", "工作流未发布或不存在", 404) from exc
    if workflow.get("state") != "published":
        raise APIError("WORKFLOW_UNPUBLISHED", "工作流尚未发布", 409)
    model = next((m for m in registry.models(user["id"]) if m["model_id"] == workflow["model_id"]), None)
    provider = str(body.get("provider") or "colab")
    snapshot = {
        "manifest": copy.deepcopy(workflow["manifest"]),
        "api_graph": copy.deepcopy(workflow["api_graph"]),
        "object_info": copy.deepcopy(workflow["object_info"]),
        "resolved_params": {},
        "bound_graph": copy.deepcopy(workflow["api_graph"]),
        "input_files": [],
        "workflow_sha256": workflow["sha256"],
        "model_revision": model.get("revision") if model else None,
        "dependency_lock": workflow["manifest"].get("dependencies", {}),
    }
    if provider == "colab":
        snapshot["manifest"] = {**snapshot["manifest"], "state": "published", "reviewed": True}
    if body.get("loras"):
        try:
            _apply_loras(repo, user, workflow, body["loras"], snapshot, provider)
        except APIError:
            pass
    from .gpu.model_dependencies import approved_alternates, bind, runtime_copy
    from .gpu.model_library import ModelLibrary
    from .gpu.model_sources import ModelError

    library = ModelLibrary(repo, user["id"])
    try:
        binding = next(
            (r for r in repo.list("model_dependencies", user["id"]) if r.get("workflow_id") == workflow["id"]),
            None,
        )
        if body.get("model_overrides"):
            binding = library.dependency_record(workflow["id"])
            dependencies = copy.deepcopy(binding["dependencies"])
            for override in body["model_overrides"]:
                dep = next((d for d in dependencies if d["id"] == override.get("dependency_id")), None)
                if dep is not None:
                    replacement = library.get(override.get("model_id"))
                    dep.update(
                        bind(
                            dep,
                            replacement,
                            confirm_unknown=override.get("confirm_unknown") is True,
                            strengths=override.get("strengths"),
                            disabled=override.get("disabled") is True,
                        )
                    )
            binding = {**binding, "dependencies": dependencies}
        if binding:
            bound_models = [
                library.get(ident)
                for ident in {d.get("model_id") for d in binding["dependencies"] if d.get("model_id")}
            ]
            snapshot = runtime_copy(
                snapshot,
                binding["dependencies"],
                bound_models,
                approved=approved_alternates(repo, user["id"], workflow),
            )
    except (ModelError, KeyError, ValueError):
        pass
    finally:
        library.close()

    environment = {k: v for k, v in snapshot.items() if k not in {"creation_api", "creation_warmup", "runtime_compute_spec"}}
    fingerprint = compatibility_signature(
        provider, environment, None, workflow["workflow_key"], workflow["workflow_version"]
    )
    selected_spec = body.get("compute_spec")
    return InstanceService(repo).preview_creation_reuse(
        user["id"],
        project_id=body.get("project_id"),
        provider=provider,
        manifest=snapshot["manifest"],
        creation_fingerprint=fingerprint,
        selected_spec=selected_spec,
        account_id=body.get("account_id"),
        account_selection_strategy=body.get("account_selection_strategy"),
        instance_id=body.get("instance_id"),
        lifecycle=str(body.get("lifecycle") or "save"),
        retain_idle_minutes=int(body.get("retain_idle_minutes") or 15),
    )


def _apply_loras(repo, user, workflow, picks, snapshot, provider):
    """Curated picks become extra weight files; own picks are Drive files the runtime fetches."""
    if workflow["workflow_key"] not in lora_registry.H3_WORKFLOWS:
        raise APIError("LORA_UNSUPPORTED", "这个工作流不支持自定义 LoRA")
    curated = {c["id"]: c for c in lora_registry.CURATED if workflow["workflow_key"] in c["workflows"]}
    own_files = None
    chain, weights, user_files = [], [], []
    for pick in picks:
        ref, strength = str(pick.get("id") or ""), pick.get("strength", 0.8)
        if not isinstance(strength, int | float) or not -3.0 <= strength <= 3.0:
            raise APIError("VALIDATION_ERROR", "LoRA 强度需在 -3.0 到 3.0 之间")
        if ref in curated:
            weight = lora_registry.curated_weight(curated[ref])
            weights.append(weight)
            chain.append((weight["target"].removeprefix("loras/"), float(strength)))
            continue
        if own_files is None:
            own_files = {} if provider == "mock" else {f["id"]: f for f in _drive(repo, user).list_loras()}
        found = own_files.get(ref)
        if not found or not lora_registry.is_lora_file(found["name"], found["size"]):
            raise APIError("LORA_NOT_FOUND", "LoRA 文件不在 Drive 的 loras/h3 文件夹里，或不是 1.5GB 以内的 .safetensors")
        name = f"user/{found['id']}_{found['name']}"
        user_files.append({"id": found["id"], "name": found["name"], "size": found["size"], "md5Checksum": found["md5"], "target": name})
        chain.append((name, float(strength)))
    snapshot["bound_graph"] = lora_registry.insert_loras(snapshot["bound_graph"], chain)
    manifest = copy.deepcopy(snapshot["manifest"])
    manifest["weight_files"] = [*(manifest.get("weight_files") or []), *weights]
    allow = manifest.get("node_allowlist")
    if isinstance(allow, list) and "LoraLoaderModelOnly" not in allow:
        allow.append("LoraLoaderModelOnly")
    snapshot["manifest"] = manifest
    snapshot["lora_files"] = user_files
    snapshot["loras"] = [{"id": p.get("id"), "strength": p.get("strength", 0.8)} for p in picks]


def _drive(repo, user):
    from .gpu.drive import DriveStorage

    return DriveStorage({"owner_id": user["id"]}, repo)
