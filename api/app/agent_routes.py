"""White-listed Agent API routes."""

from __future__ import annotations

import os
import secrets

from fastapi import APIRouter, Depends, Request

from .common import APIError, current_user, get_store, ok, own
from .gpu.ccu import usage_summary
from .gpu.repository import Repository
from .gpu.scheduler import Scheduler
from .presenters import public_asset, public_job

router = APIRouter()

AGENT_TOOLS = {
    "job.get",
    "job.cancel",
    "job.list_logs_redacted",
    "storage.list_files",
    "usage.inspect",
}


def agent_user(request: Request):
    supplied = request.headers.get("Authorization", "").removeprefix("Bearer ")
    expected = os.getenv("GPU_AGENT_TOKEN", "")
    owner = os.getenv("GPU_AGENT_OWNER_ID", "")
    if expected and owner and supplied and secrets.compare_digest(supplied, expected):
        return {"id": owner, "role": "agent"}
    return current_user(request)


@router.get("/agent/tools")
def agent_tools(request: Request):
    agent_user(request)
    return ok(sorted(AGENT_TOOLS), request)


@router.post("/agent/invoke")
def agent_invoke(body: dict, request: Request, st=Depends(get_store)):
    user = agent_user(request)
    tool, args = body.get("tool"), body.get("arguments", {})
    if tool not in AGENT_TOOLS or not isinstance(args, dict):
        raise APIError("TOOL_FORBIDDEN", "Agent 不具备该工具权限", 403)
    repo = Repository(st)
    if tool == "usage.inspect":
        result = usage_summary(repo, user["id"])
    elif tool in {"job.get", "job.cancel", "job.list_logs_redacted"}:
        job = own(repo, "jobs", args.get("id"), user)
        if tool == "job.cancel":
            job = Scheduler(st).cancel(user["id"], job["id"])
        result = (
            [e for e in repo.list("events", user["id"]) if e.get("job_id") == job["id"]]
            if tool.endswith("redacted")
            else public_job(job)
        )
    elif tool == "storage.list_files":
        native_items: list[dict] = []
        try:
            from .gpu import native_outputs

            out = native_outputs.list_native_outputs(repo, user["id"], limit=200)
            for row in out.get("items") or []:
                if isinstance(row, dict) and row.get("id"):
                    rid = str(row["id"])
                    prefixed = rid if rid.startswith("native:") else f"native:{rid}"
                    native_items.append({**row, "id": prefixed, "drive_file_id": rid, "source": "native"})
        except APIError:
            native_items = []
        result = native_items if native_items else [public_asset(a) for a in st.list("assets", user["id"])]
    else:
        raise APIError("TOOL_FORBIDDEN", "工具不可用", 403)
    return ok(result, request)
