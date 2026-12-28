"""Allowlisted public representations; never expose runtime connection handles."""

_ERROR_DETAIL_KEYS = (
    "error_code",
    "category",
    "phase",
    "http_status",
    "timeout_kind",
    "elapsed_seconds",
    "outcome",
    "reconciling",
    "reconciliation_result",
    "retry_attempt",
)


def _public_error_details(raw):
    if not isinstance(raw, dict):
        return None
    cleaned = {k: raw[k] for k in _ERROR_DETAIL_KEYS if k in raw and raw[k] is not None}
    return cleaned or None


def public_asset(asset):
    return {k: v for k, v in asset.items() if k not in {"storage_key", "owner_id"}}


def _public_allocation_channel(job):
    channel = job.get("allocation_channel") or (job.get("execution_policy") or {}).get("allocation_channel")
    return {"allocation_channel": channel} if channel in ("colab_cli", "colab_rest") else {}


def public_job(job):
    # Only explicit business fields are exposed. Runtime handles/connectionInfo never leave the server.
    keys = {
        "id",
        "project_id",
        "model_id",
        "job_kind",
        "reverse_request",
        "reverse_result",
        "caption_run_id",
        "caption_request",
        "caption_summary",
        "train_run_id",
        "fizgig_session_id",
        "lora_train",
        "fizgig_native",
        "max_cu_budget",
        "reused_instance_id",
        "cu_accounting_mode",
        "borrowed_native_session_id",
        "estimated_reference_cu",
        "workflow_key",
        "workflow_version",
        "state",
        "provider",
        "params",
        "resolved_seed",
        "error_code",
        "error_message",
        "created_at",
        "updated_at",
        "started_at",
        "completed_at",
        "estimated_units",
        "actual_units",
        "ccu_before",
        "ccu_before_at",
        "ccu_after",
        "ccu_after_at",
        "ccu_attribution",
        "ccu_source",
        "ccu_measured_at",
        "simulated_units",
        "unit_rate",
        "max_runtime_minutes",
        "max_allocation_attempts",
        "output_asset_ids",
        "cancel_requested",
        "progress",
        "runtime_deleted",
        "execution_id",
        "attempt_number",
        "batch_id",
        "queue_order",
        "stage",
        "stage_progress",
        "stage_detail",
        "execution_seconds",
        "prep",
        "for_job_id",
        "prep_job_id",
        "awaiting_prep",
        "requested_account_id",
        "requested_instance_id",
        "account_id",
        "drive_account_id",
        "account_alias_snapshot",
        "instance_id",
        "instance_label",
        "instance_state",
        "instance_deleted_reason",
        "gpu_reported",
        "gpu_diagnostics",
        "runtime_spec_reported",
        "compute_warnings",
        "retained_until",
        "selection_reason",
        "instance_pool",
        "creation_runtime",
        "auto_select_account",
        "account_selection_strategy",
        "retry_not_before_epoch",
    }
    result = {k: v for k, v in job.items() if k in keys}
    if job.get("prompt_composition") is not None:
        result["prompt_composition"] = job["prompt_composition"]
    if job.get("allocation_retry") is not None:
        from .gpu.allocation_retry import public_allocation_retry

        retry_info = public_allocation_retry(job.get("allocation_retry"))
        if retry_info is not None:
            result["allocation_retry"] = retry_info
    error_details = _public_error_details(job.get("error_details"))
    if error_details is not None:
        result["error_details"] = error_details
    snapshot = job.get("snapshot") or {}
    workflow_key = str(job.get("workflow_key") or "")
    result["job_id"] = job["id"]
    result.update(_public_allocation_channel(job))
    result["mock"] = job.get("provider") == "mock"
    result["system"] = bool(
        snapshot.get("native_comfy") is True
        or snapshot.get("system_smoke") is True
        or workflow_key.startswith("system/")
    )
    result["workflow_smoke"] = job.get("workflow_smoke") is True or snapshot.get("workflow_smoke") is True
    result["resolved_params"] = snapshot.get("resolved_params", {})
    if job.get("job_kind") in {"lora_train", "fizgig_native"} or snapshot.get("lora_train") or snapshot.get("fizgig_native"):
        result["train_summary"] = {
            "train_run_id": job.get("train_run_id") or snapshot.get("train_run_id"),
            "fizgig_session_id": job.get("fizgig_session_id") or snapshot.get("fizgig_session_id"),
            "run_name": snapshot.get("run_name"),
            "arch": snapshot.get("arch"),
            "arch_list": snapshot.get("arch_list"),
            "dataset_id": snapshot.get("dataset_id"),
            "resume_from_epoch": snapshot.get("resume_from_epoch"),
        }
    # The requested Colab spec is shown separately from the GPU the worker actually measured.
    requested = (job.get("requested_spec") or (job.get("execution_policy") or {}).get("requested_spec")
                 or ((job.get("snapshot") or {}).get("manifest") or {}).get("compute_spec"))
    if isinstance(requested, dict):
        requested = requested.get("key", requested)
        result["runtime_spec_requested"] = {k: requested[k] for k in ("variant", "accelerator", "shape") if k in requested}
    return result


_SUMMARY_SECRET_NAMES = frozenset(
    {
        "handle",
        "runtime_handle",
        "connectioninfo",
        "connection_info",
        "connection_token",
        "access_token",
        "refresh_token",
        "token",
        "secret",
        "password",
        "cookie",
        "authorization",
        "signed_url",
        "runtime_name",
    }
)


def _strip_secrets(value):
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            norm = str(key).lower()
            if norm in _SUMMARY_SECRET_NAMES or any(
                marker in norm for marker in ("token", "secret", "password", "authorization", "cookie")
            ):
                continue
            cleaned[key] = _strip_secrets(item)
        return cleaned
    if isinstance(value, list):
        return [_strip_secrets(item) for item in value]
    return value


_JOB_SUMMARY_KEYS = frozenset(
    {
        "id",
        "project_id",
        "account_id",
        "instance_id",
        "state",
        "created_at",
        "updated_at",
        "workflow_key",
        "workflow_version",
        "model_id",
        "job_kind",
        "provider",
        "progress",
        "stage",
        "stage_progress",
        "stage_detail",
        "batch_id",
        "queue_order",
        "prep",
        "lora_train",
        "fizgig_native",
        "train_run_id",
        "fizgig_session_id",
        "cancel_requested",
        "started_at",
        "completed_at",
        "execution_seconds",
        "error_code",
        "error_message",
        "account_alias_snapshot",
        "instance_label",
        "instance_state",
        "instance_deleted_reason",
        "instance_pool",
        "gpu_reported",
        "retained_until",
        "output_asset_ids",
        "runtime_spec_requested",
    }
)

_INSTANCE_SUMMARY_KEYS = frozenset(
    {
        "id",
        "project_id",
        "state",
        "version",
        "account_id",
        "account_alias_snapshot",
        "provider",
        "instance_pool",
        "instance_label",
        "runtime_spec_requested",
        "runtime_spec_reported",
        "gpu_reported",
        "current_job_id",
        "lease_id",
        "hard_deadline_at",
        "idle_deadline_at",
        "retention_mode",
        "retain_idle_minutes",
        "manual_stop_requested",
        "created_at",
        "updated_at",
        "last_seen_at",
        "runtime_deleted",
        "allocation_requested_at",
        "deletion_confirmed_at",
        "remote_delete_source",
        "recovery_group_id",
        "recovery_generation",
        "parent_instance_id",
        "replaced_by_instance_id",
        "recovery_plan_id",
        "recovery_source",
        "venv_isolated",
        "vm_allocated_at",
        "domain_generation",
        "transfer_state",
        "native_bootstrap_failed",
        "native_bootstrap_error",
        "quarantine_reason",
        "model_transfer",
        "current_model_task_id",
        "current_model_filename",
        "auth_lost_at",
        "remote_delete_unconfirmed",
        "auth_loss_acknowledged_at",
        "active_mode",
        "training_active",
        "actual_spec",
        "soft_deadline_epoch",
        "fizgig_session_id",
        "train_run_id",
        "history_cleared_at",
    }
)


def public_job_summary(job: dict) -> dict:
    """Allowlisted lightweight job summary for overview and cursor-paginated history lists.

    Never exposes full data, snapshot, request_body, params, prompt text, or runtime handles.
    """
    result = {k: _strip_secrets(v) for k, v in job.items() if k in _JOB_SUMMARY_KEYS}
    result["job_id"] = job["id"]
    result.update(_public_allocation_channel(job))
    result["mock"] = job.get("provider") == "mock"
    workflow_key = str(job.get("workflow_key") or "")
    if "system" in job:
        result["system"] = bool(job["system"])
    else:
        snapshot = job.get("snapshot") or {}
        result["system"] = bool(
            snapshot.get("native_comfy") is True
            or snapshot.get("system_smoke") is True
            or workflow_key.startswith("system/")
        )
    if "workflow_smoke" in job:
        result["workflow_smoke"] = bool(job["workflow_smoke"])
    else:
        snapshot = job.get("snapshot") or {}
        result["workflow_smoke"] = bool(job.get("workflow_smoke") is True or snapshot.get("workflow_smoke") is True)
    result["output_asset_ids"] = list(job.get("output_asset_ids") or [])

    if job.get("allocation_retry") is not None:
        from .gpu.allocation_retry import public_allocation_retry

        retry_info = public_allocation_retry(job.get("allocation_retry"))
        if retry_info is not None:
            result["allocation_retry"] = _strip_secrets(retry_info)

    if isinstance(job.get("train_summary"), dict):
        ts = job["train_summary"]
        result["train_summary"] = {
            k: ts.get(k)
            for k in (
                "train_run_id",
                "fizgig_session_id",
                "run_name",
                "arch",
                "arch_list",
                "dataset_id",
                "resume_from_epoch",
            )
        }

    if isinstance(job.get("reverse_request"), dict):
        rev = job["reverse_request"]
        rev_clean = {
            k: _strip_secrets(rev[k])
            for k in (
                "model_key",
                "model_label",
                "tag_model_label",
                "output_style",
                "target_mode",
                "effective_spec",
                "borrowed_native",
                "hf_space_custom",
            )
            if k in rev and rev[k] is not None
        }
        src_summary = rev.get("source_summary")
        if isinstance(src_summary, dict) and src_summary.get("has_thumbnail") is not None:
            rev_clean["source_summary"] = {"has_thumbnail": bool(src_summary["has_thumbnail"])}
        if rev_clean:
            result["reverse_request"] = rev_clean

    if isinstance(job.get("caption_request"), dict):
        cap = job["caption_request"]
        cap_clean = {
            k: _strip_secrets(cap[k])
            for k in ("dataset_name", "engine", "engine_label", "effective_spec", "borrowed_native")
            if k in cap and cap[k] is not None
        }
        if cap_clean:
            result["caption_request"] = cap_clean

    if isinstance(job.get("caption_summary"), dict):
        cs = job["caption_summary"]
        cs_clean = {k: cs[k] for k in ("total_count", "acked_seq") if k in cs and cs[k] is not None}
        if cs_clean:
            result["caption_summary"] = cs_clean

    return result


def public_instance_summary(instance: dict) -> dict:
    """Allowlisted lightweight instance summary for overview and cursor-paginated history lists.

    Never exposes runtime handles, credentials, transfer_history, or full raw data blobs.
    """
    result = {k: _strip_secrets(v) for k, v in instance.items() if k in _INSTANCE_SUMMARY_KEYS}
    result["venv_isolated"] = bool(instance.get("venv_isolated") is True)
    result.setdefault("domain_generation", int(instance.get("domain_generation") or 0))
    result["native_bootstrap_failed"] = bool(instance.get("native_bootstrap_failed"))
    return result


def public_overview(overview: dict) -> dict:
    """Public representation of /api/gpu/overview."""
    return {
        "active_jobs_total": int(overview.get("active_jobs_total") or 0),
        "active_jobs_count": int(overview.get("active_jobs_count") or 0),
        "has_active_jobs": bool(overview.get("has_active_jobs")),
        "active_instances_count": int(overview.get("active_instances_count") or 0),
        "has_active_instances": bool(overview.get("has_active_instances")),
        "native_ready": bool(overview.get("native_ready")),
        "recent_jobs": [public_job_summary(item) for item in (overview.get("recent_jobs") or [])],
        "recent_instances": [public_instance_summary(item) for item in (overview.get("recent_instances") or [])],
        "recent_limit": int(overview.get("recent_limit") or 20),
        "updated_at": overview.get("updated_at"),
    }


