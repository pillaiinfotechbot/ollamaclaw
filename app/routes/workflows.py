"""
Workflow and run management routes.
"""
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc
from pydantic import BaseModel, ConfigDict
from datetime import datetime, timezone
from typing import Optional
import uuid

from app.db import Workflow, WorkflowRun, NodeExecution, get_session
from app.auth import require_auth, ApiKey
from app.events import tail, publish, Event, emit

router = APIRouter()


async def execute_workflow_task(run_id: str, workflow_id: str) -> None:
    """Background task wrapper for workflow execution."""
    from app.engine import execute_workflow
    await execute_workflow(run_id, workflow_id)

# ─── Pydantic schemas ────────────────────────────────────────────────────────

class WorkflowCreate(BaseModel):
    name: str
    description: Optional[str] = None
    trigger: dict = {}
    nodes: list = []
    edges: list = []

class WorkflowUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    trigger: Optional[dict] = None
    nodes: Optional[list] = None
    edges: Optional[list] = None

class WorkflowResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    description: Optional[str]
    trigger: dict
    nodes: list
    edges: list
    version: int
    created_at: datetime
    updated_at: datetime

class RunTriggerRequest(BaseModel):
    input_data: dict = {}

class WorkflowRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    workflow_id: str
    status: str
    trigger_data: Optional[dict]
    result: Optional[dict]
    started_at: datetime
    completed_at: Optional[datetime]

class NodeExecutionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    run_id: str
    node_id: str
    node_type: str
    status: str
    input_data: Optional[dict]
    output_data: Optional[dict]
    error: Optional[str]
    retry_count: int
    started_at: Optional[datetime]
    completed_at: Optional[datetime]

class RunDetailResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    workflow_id: str
    status: str
    trigger_data: Optional[dict]
    result: Optional[dict]
    started_at: datetime
    completed_at: Optional[datetime]
    nodes: list[NodeExecutionResponse] = []

# ─── Workflow CRUD ────────────────────────────────────────────────────────────

@router.post("/workflows", response_model=WorkflowResponse, tags=["Workflows"])
async def create_workflow(
    body: WorkflowCreate,
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    now = datetime.now(timezone.utc)
    wf = Workflow(
        id=str(uuid.uuid4()),
        name=body.name,
        description=body.description,
        trigger=body.trigger,
        nodes=body.nodes,
        edges=body.edges,
        version=1,
        created_at=now,
        updated_at=now,
    )
    session.add(wf)
    await session.commit()
    await session.refresh(wf)
    await emit("WorkflowCreated", entity_type="workflow", entity_id=wf.id,
               payload={"name": wf.name, "id": wf.id})
    return wf


@router.get("/workflows", response_model=list[WorkflowResponse], tags=["Workflows"])
async def list_workflows(
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    result = await session.execute(select(Workflow).order_by(desc(Workflow.created_at)))
    return result.scalars().all()


@router.get("/workflows/{workflow_id}", response_model=WorkflowResponse, tags=["Workflows"])
async def get_workflow(
    workflow_id: str,
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    wf = await session.get(Workflow, workflow_id)
    if not wf:
        raise HTTPException(status_code=404, detail="Workflow not found")
    return wf


@router.put("/workflows/{workflow_id}", response_model=WorkflowResponse, tags=["Workflows"])
async def update_workflow(
    workflow_id: str,
    body: WorkflowUpdate,
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    wf = await session.get(Workflow, workflow_id)
    if not wf:
        raise HTTPException(status_code=404, detail="Workflow not found")
    for field, value in body.model_dump(exclude_none=True).items():
        setattr(wf, field, value)
    wf.version += 1
    wf.updated_at = datetime.now(timezone.utc)
    await session.commit()
    await session.refresh(wf)
    await emit("WorkflowUpdated", entity_type="workflow", entity_id=wf.id,
               payload={"name": wf.name, "version": wf.version})
    return wf


@router.delete("/workflows/{workflow_id}", tags=["Workflows"])
async def delete_workflow(
    workflow_id: str,
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    wf = await session.get(Workflow, workflow_id)
    if not wf:
        raise HTTPException(status_code=404, detail="Workflow not found")
    await session.delete(wf)
    await session.commit()
    await emit("WorkflowDeleted", entity_type="workflow", entity_id=workflow_id,
               payload={"id": workflow_id})
    return {"status": "deleted", "id": workflow_id}


# ─── Run Management ───────────────────────────────────────────────────────────

@router.post("/workflows/{workflow_id}/run", response_model=WorkflowRunResponse, tags=["Runs"])
async def trigger_run(
    workflow_id: str,
    body: RunTriggerRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    wf = await session.get(Workflow, workflow_id)
    if not wf:
        raise HTTPException(status_code=404, detail="Workflow not found")

    now = datetime.now(timezone.utc)
    run = WorkflowRun(
        id=str(uuid.uuid4()),
        workflow_id=workflow_id,
        status="pending",
        trigger_data=body.input_data,
        started_at=now,
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)

    background_tasks.add_task(execute_workflow_task, run.id, workflow_id)

    # Publish WorkflowTriggered event
    await publish(Event(
        event_type="WorkflowTriggered",
        run_id=run.id,
        source="api",
        payload={"workflow_id": workflow_id, "workflow_name": wf.name, "input": body.input_data},
    ))

    return run


@router.post("/workflows/{workflow_id}/run/{run_id}/cancel", tags=["Runs"])
async def cancel_run(
    workflow_id: str,
    run_id: str,
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    run = await session.get(WorkflowRun, run_id)
    if not run or run.workflow_id != workflow_id:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status not in ("pending", "running"):
        raise HTTPException(status_code=400, detail=f"Cannot cancel run with status '{run.status}'")
    run.status = "cancelled"
    run.completed_at = datetime.now(timezone.utc)
    await session.commit()
    await publish(Event(event_type="WorkflowCancelled", run_id=run_id, source="api", payload={}))
    await emit("RunCancelled", entity_type="run", entity_id=run_id,
               payload={"workflow_id": workflow_id, "run_id": run_id})
    return {"status": "cancelled", "run_id": run_id}


@router.get("/runs", response_model=list[WorkflowRunResponse], tags=["Runs"])
async def list_runs(
    workflow_id: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(50, le=200),
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    q = select(WorkflowRun).order_by(desc(WorkflowRun.started_at)).limit(limit)
    if workflow_id:
        q = q.where(WorkflowRun.workflow_id == workflow_id)
    if status:
        q = q.where(WorkflowRun.status == status)
    result = await session.execute(q)
    return result.scalars().all()


@router.get("/runs/{run_id}", response_model=RunDetailResponse, tags=["Runs"])
async def get_run(
    run_id: str,
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    run = await session.get(WorkflowRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    node_execs = await session.execute(
        select(NodeExecution).where(NodeExecution.run_id == run_id)
    )
    nodes = node_execs.scalars().all()
    return RunDetailResponse(
        id=run.id,
        workflow_id=run.workflow_id,
        status=run.status,
        trigger_data=run.trigger_data,
        result=run.result,
        started_at=run.started_at,
        completed_at=run.completed_at,
        nodes=[NodeExecutionResponse.model_validate(n) for n in nodes],
    )


@router.get("/runs/{run_id}/stream", tags=["Runs"])
async def stream_run_events(
    run_id: str,
    last_id: str = Query("0", description="Redis stream ID to resume from"),
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    """Server-Sent Events stream for a workflow run."""
    run = await session.get(WorkflowRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    return StreamingResponse(
        tail(run_id, last_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─── Human-in-loop ────────────────────────────────────────────────────────────

@router.post("/runs/{run_id}/nodes/{node_id}/respond", tags=["Runs"])
async def human_node_respond(
    run_id: str,
    node_id: str,
    body: dict,
    session: AsyncSession = Depends(get_session),
    _: ApiKey = Depends(require_auth),
):
    """Provide human input to unblock a paused human node."""
    run = await session.get(WorkflowRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    await publish(Event(
        event_type="HumanResponse",
        run_id=run_id,
        node_id=node_id,
        source="api",
        payload={"response": body},
    ))
    return {"status": "response_submitted", "run_id": run_id, "node_id": node_id}
