"""Expert management routes."""
import asyncio
import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.auth import require_auth, ApiKey
from app import experts as experts_module

router = APIRouter(prefix="/experts", tags=["Experts"])


class ExpertProfileResponse(BaseModel):
    name: str
    domain: str
    system_prompt: str
    tool_affinity: list[str]
    model_category: str


class CreateExpertRequest(BaseModel):
    name: str
    domain: str
    system_prompt: str
    tool_affinity: list[str] = []
    model_category: str = "agent"


class PatchExpertRequest(BaseModel):
    domain: Optional[str] = None
    system_prompt: Optional[str] = None
    tool_affinity: Optional[list[str]] = None
    model_category: Optional[str] = None


class MemoryEntryResponse(BaseModel):
    ts: str
    task: str
    solution: str
    tools: list[str]
    outcome: str
    score: float


@router.get("", response_model=list[ExpertProfileResponse])
async def list_experts(_: ApiKey = Depends(require_auth)):
    """List all loaded expert profiles."""
    return [
        ExpertProfileResponse(
            name=p.name,
            domain=p.domain,
            system_prompt=p.system_prompt,
            tool_affinity=p.tool_affinity,
            model_category=p.model_category,
        )
        for p in experts_module.get_all_profiles()
    ]


@router.post("", response_model=ExpertProfileResponse)
async def create_expert(
    body: CreateExpertRequest,
    _: ApiKey = Depends(require_auth),
):
    """Create or update an expert profile."""
    expert = await experts_module.save_profile(body.model_dump())
    return ExpertProfileResponse(
        name=expert.name, domain=expert.domain,
        system_prompt=expert.system_prompt,
        tool_affinity=expert.tool_affinity,
        model_category=expert.model_category,
    )


@router.get("/{name}", response_model=ExpertProfileResponse)
async def get_expert(name: str, _: ApiKey = Depends(require_auth)):
    """Get a single expert profile."""
    expert = experts_module.get_profile(name)
    if not expert:
        raise HTTPException(status_code=404, detail=f"Expert '{name}' not found")
    return ExpertProfileResponse(
        name=expert.name, domain=expert.domain,
        system_prompt=expert.system_prompt,
        tool_affinity=expert.tool_affinity,
        model_category=expert.model_category,
    )


@router.patch("/{name}", response_model=ExpertProfileResponse)
async def update_expert(
    name: str,
    body: PatchExpertRequest,
    _: ApiKey = Depends(require_auth),
):
    """Update fields on an expert profile."""
    expert = experts_module.get_profile(name)
    if not expert:
        raise HTTPException(status_code=404, detail=f"Expert '{name}' not found")
    current = {
        "name": expert.name, "domain": expert.domain,
        "system_prompt": expert.system_prompt,
        "tool_affinity": expert.tool_affinity,
        "model_category": expert.model_category,
    }
    current.update(body.model_dump(exclude_none=True))
    updated = await experts_module.save_profile(current)
    return ExpertProfileResponse(
        name=updated.name, domain=updated.domain,
        system_prompt=updated.system_prompt,
        tool_affinity=updated.tool_affinity,
        model_category=updated.model_category,
    )


@router.get("/{name}/memory", response_model=list[MemoryEntryResponse])
async def get_expert_memory(name: str, _: ApiKey = Depends(require_auth)):
    """View all memory entries for an expert."""
    expert = experts_module.get_profile(name)
    if not expert:
        raise HTTPException(status_code=404, detail=f"Expert '{name}' not found")
    memories = await experts_module.read_memories(name)
    return [MemoryEntryResponse(**m.to_dict()) for m in memories]


@router.delete("/{name}/memory")
async def clear_expert_memory(name: str, _: ApiKey = Depends(require_auth)):
    """Clear all memory entries for an expert (delete .jsonl file)."""
    expert = experts_module.get_profile(name)
    if not expert:
        raise HTTPException(status_code=404, detail=f"Expert '{name}' not found")
    experts_dir = Path(os.getenv("DATA_DIR", "./data")) / "experts"
    memory_file = experts_dir / f"{name}.jsonl"
    if memory_file.exists():
        await asyncio.to_thread(memory_file.unlink)
    return {"status": "cleared", "expert": name}
