"""
AI-powered workflow and node generation routes.
"""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional
import uuid
from datetime import datetime, timezone

from app.auth import require_auth, ApiKey
from app.db import Workflow, get_session
from app.config import get
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter(tags=["Generate"])


class GenerateWorkflowRequest(BaseModel):
    goal: str
    save: bool = True        # if True, save to DB and return workflow with ID
    use_wwwh: bool = None    # None = use config default


class GenerateWorkflowResponse(BaseModel):
    model_config = {"json_schema_extra": {}}
    id: Optional[str] = None   # only set if save=True
    name: str
    description: str
    trigger: dict
    nodes: list
    edges: list
    wwwh_context: Optional[dict] = None  # None when use_wwwh=False


class GenerateNodeRequest(BaseModel):
    description: str
    node_type: Optional[str] = None   # hint for preferred node type


@router.post("/workflow", response_model=GenerateWorkflowResponse)
async def generate_workflow(
    body: GenerateWorkflowRequest,
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    """
    Generate a workflow DAG from a natural language goal.
    Optionally runs WWWH intake for better context.
    If save=True (default), saves to DB and returns the workflow with an ID.
    """
    from app.engine import workflow_generator

    wwwh_enabled = get("workflow_generator.wwwh_enabled", True)
    use_wwwh = body.use_wwwh if body.use_wwwh is not None else wwwh_enabled

    try:
        # Optionally run WWWH intake
        wwwh_context = None
        if use_wwwh:
            wwwh_context = await workflow_generator.wwwh_intake(body.goal)

        # Generate DAG
        dag = await workflow_generator.generate(body.goal, wwwh_context=wwwh_context)

    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Workflow generation failed: {str(e)}")

    # Optionally save to DB
    workflow_id = None
    if body.save:
        now = datetime.now(timezone.utc)
        wf = Workflow(
            id=str(uuid.uuid4()),
            name=dag["name"],
            description=dag.get("description", body.goal),
            trigger=dag.get("trigger", {"type": "api", "config": {}}),
            nodes=dag["nodes"],
            edges=dag["edges"],
            version=1,
            created_at=now,
            updated_at=now,
        )
        session.add(wf)
        await session.commit()
        await session.refresh(wf)
        workflow_id = wf.id

    return GenerateWorkflowResponse(
        id=workflow_id,
        name=dag["name"],
        description=dag.get("description", body.goal),
        trigger=dag.get("trigger", {"type": "api", "config": {}}),
        nodes=dag["nodes"],
        edges=dag["edges"],
        wwwh_context=wwwh_context,
    )


@router.post("/node")
async def generate_node(
    body: GenerateNodeRequest,
    _: ApiKey = Depends(require_auth),
):
    """
    Generate a single node config from a natural language description.
    Returns a node dict ready to be added to a workflow.
    """
    from app import llm as llm_module
    import json

    type_hint = f"Preferred type: {body.node_type}." if body.node_type else ""

    prompt = f"""Generate a single workflow node configuration for: {body.description}
{type_hint}

Return ONLY valid JSON with this structure:
{{
  "id": "n1",
  "type": "node_type_here",
  "config": {{}},
  "label": "Short label"
}}

Available types: trigger.api, llm, agent, tool, http, decision, transform, output
Choose the most appropriate type for the description.
"""
    try:
        result = await llm_module.complete(prompt, category="fast", temperature=0.0)
        result = result.strip()
        if result.startswith("```"):
            lines = result.split("\n")
            result = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        node = json.loads(result)
        return {"node": node}
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Node generation failed: {str(e)}")
