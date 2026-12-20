"""Native ComfyUI setup configuration and zero-GPU diagnostics routes."""

import asyncio

from fastapi import APIRouter, Depends, Request

from .common import admin, current_user, ok
from .gpu import native_config

router = APIRouter()


@router.get("/setup")
def get_setup(request: Request, user=Depends(current_user)):
    admin(user)
    response = ok(native_config.public_setup(request.app.state.repo, user["id"]), request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.put("/setup")
def save_setup(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    response = ok(native_config.save_setup(request.app.state.repo, user["id"], body), request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.delete("/setup")
def clear_setup(request: Request, user=Depends(current_user)):
    admin(user)
    response = ok(native_config.clear_setup(request.app.state.repo, user["id"]), request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/setup/diagnose")
async def diagnose_setup(request: Request, body: dict | None = None, user=Depends(current_user)):
    admin(user)
    result = await asyncio.to_thread(
        native_config.diagnose_setup,
        request.app.state.repo,
        user["id"],
        connection_mode=(body or {}).get("connection_mode"),
        relay_listening=getattr(request.app.state, "native_ssh_relay_listening", None),
    )
    response = ok(result, request)
    response.headers["Cache-Control"] = "no-store"
    return response
