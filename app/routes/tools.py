"""Tool registry routes."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Any, Optional

from app.auth import require_auth, ApiKey
from app import tools as tools_module
from app.events import emit

router = APIRouter(prefix="/tools", tags=["Tools"])


class ToolResponse(BaseModel):
    name: str
    description: str
    file: str
    created_at: str
    success_count: int
    fail_count: int
    status: str


class RunToolRequest(BaseModel):
    kwargs: dict = {}


@router.get("", response_model=list[ToolResponse])
async def list_tools(_: ApiKey = Depends(require_auth)):
    """List all registered tools from manifest."""
    manifest = tools_module.load_manifest()
    return [
        ToolResponse(
            name=t["name"],
            description=t.get("description", ""),
            file=t.get("file", ""),
            created_at=t.get("created_at", ""),
            success_count=t.get("success_count", 0),
            fail_count=t.get("fail_count", 0),
            status=t.get("status", "active"),
        )
        for t in manifest.get("tools", [])
    ]


@router.get("/{name}", response_model=ToolResponse)
async def get_tool(name: str, _: ApiKey = Depends(require_auth)):
    """Get a tool's metadata."""
    entry = tools_module.get_tool_entry(name)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Tool '{name}' not found")
    return ToolResponse(
        name=entry["name"],
        description=entry.get("description", ""),
        file=entry.get("file", ""),
        created_at=entry.get("created_at", ""),
        success_count=entry.get("success_count", 0),
        fail_count=entry.get("fail_count", 0),
        status=entry.get("status", "active"),
    )


@router.post("/{name}/run")
async def run_tool(
    name: str,
    body: RunToolRequest,
    _: ApiKey = Depends(require_auth),
):
    """Invoke a registered tool directly."""
    try:
        result = await tools_module.execute_tool(name, body.kwargs)
        return {"status": "ok", "result": result}
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/{name}")
async def remove_tool(name: str, _: ApiKey = Depends(require_auth)):
    """Remove a tool from the registry (does not delete the .py file)."""
    manifest = tools_module.load_manifest()
    original = len(manifest["tools"])
    manifest["tools"] = [t for t in manifest["tools"] if t["name"] != name]
    if len(manifest["tools"]) == original:
        raise HTTPException(status_code=404, detail=f"Tool '{name}' not found")
    tools_module.save_manifest(manifest)
    await emit("ToolRemoved", entity_type="tool", entity_id=name, payload={"name": name})
    return {"status": "removed", "name": name}
