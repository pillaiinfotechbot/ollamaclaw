"""
Model management and system config routes.
"""
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel, ConfigDict
from typing import Optional
import json
from pathlib import Path
import os
import asyncio

from app.auth import require_auth, ApiKey
from app import llm as llm_module
from app.config import get, get_config, _load_yaml, _find_config_path, _lock, _config
from app.events import emit
import yaml
import threading

router = APIRouter()
config_router = APIRouter()

DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
REGISTRY_PATH = DATA_DIR / "models" / "model_registry.json"


# ─── Models ──────────────────────────────────────────────────────────────────

@router.get("", tags=["Models"])
async def get_models(_: ApiKey = Depends(require_auth)):
    """Return the full model registry."""
    registry = llm_module._load_registry()
    if not registry:
        raise HTTPException(status_code=503, detail="Model registry not initialised. Run POST /models/refresh")
    return registry


@router.get("/available", tags=["Models"])
async def get_available_models(_: ApiKey = Depends(require_auth)):
    """Return lists of available models from registry."""
    registry = llm_module._load_registry()
    return {
        "available_primary_models": registry.get("available_primary_models", []),
        "available_fallback_models": registry.get("available_fallback_models", []),
    }


@router.post("/refresh", status_code=202, tags=["Models"])
async def refresh_models(
    background_tasks: BackgroundTasks,
    _: ApiKey = Depends(require_auth)
):
    """Trigger model benchmarking in the background. Returns 202 immediately."""
    background_tasks.add_task(llm_module.refresh_model_registry)
    return {"status": "benchmarking_started", "message": "Model refresh running in background. Check GET /models for updates."}


@router.get("/categories", tags=["Models"])
async def get_model_categories(_: ApiKey = Depends(require_auth)):
    """List all model categories with current config."""
    registry = llm_module._load_registry()
    cats = registry.get("categories", get("model_categories", {}))
    return {"categories": cats}


class CategoryUpdate(BaseModel):
    active: Optional[str] = None
    tier: Optional[str] = None
    fallback: Optional[list[str]] = None


@router.patch("/categories/{category}", tags=["Models"])
async def update_model_category(
    category: str,
    body: CategoryUpdate,
    _: ApiKey = Depends(require_auth),
):
    """Manually set the active model or tier for a category."""
    registry = llm_module._load_registry()
    if "categories" not in registry:
        raise HTTPException(status_code=503, detail="Model registry not initialised")
    if category not in registry["categories"]:
        raise HTTPException(status_code=404, detail=f"Category '{category}' not found")

    cat = registry["categories"][category]
    if body.active is not None:
        cat["active"] = body.active
    if body.tier is not None:
        if body.tier not in ("primary", "fallback"):
            raise HTTPException(status_code=400, detail="tier must be 'primary' or 'fallback'")
        cat["tier"] = body.tier
    if body.fallback is not None:
        cat["fallback"] = body.fallback

    llm_module._save_registry(registry)
    await emit("ModelCategoryUpdated", entity_type="model", entity_id=category,
               payload={"category": category, "active": cat.get("active"), "tier": cat.get("tier")})
    return {"status": "updated", "category": category, "config": cat}


# ─── System Config ────────────────────────────────────────────────────────────

@config_router.get("/config", tags=["System"])
async def get_system_config(_: ApiKey = Depends(require_auth)):
    """
    Return current system config with secrets redacted.
    Reads from in-memory config (hot-reloaded).
    """
    cfg = get_config()
    # Redact api_key fields
    def redact(obj):
        if isinstance(obj, dict):
            return {
                k: "***REDACTED***" if "key" in k.lower() or "secret" in k.lower() else redact(v)
                for k, v in obj.items()
            }
        if isinstance(obj, list):
            return [redact(i) for i in obj]
        return obj
    return redact(cfg)


class ConfigPatch(BaseModel):
    path: str   # dot-notation e.g. "engine.worker_concurrency"
    value: object


@config_router.patch("/config", tags=["System"])
async def update_system_config(
    body: ConfigPatch,
    _: ApiKey = Depends(require_auth),
):
    """
    Update a config value at runtime. Writes back to config.yaml.
    The hot-reload watcher picks up the change automatically.
    Does not allow patching provider keys (secrets must be in .env).
    """
    if "key" in body.path.lower() or "secret" in body.path.lower():
        raise HTTPException(status_code=400, detail="Cannot set secrets via API. Edit .env instead.")

    # Load config.yaml, apply patch, write back
    config_path = _find_config_path()

    def _read_and_patch():
        with open(config_path) as f:
            data = yaml.safe_load(f)
        keys = body.path.split(".")
        node = data
        for key in keys[:-1]:
            if key not in node:
                node[key] = {}
            node = node[key]
        node[keys[-1]] = body.value
        with open(config_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)

    await asyncio.to_thread(_read_and_patch)
    await emit("ConfigUpdated", entity_type="config",
               payload={"path": body.path, "value": body.value})
    return {"status": "updated", "path": body.path, "value": body.value}
