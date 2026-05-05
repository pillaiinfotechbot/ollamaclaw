"""
Workflow engine -- DAG executor with parallel execution, retry, timeout, and dead-letter.
"""
import asyncio
import logging
import json
from datetime import datetime, timezone
from pathlib import Path
import os
from collections import defaultdict

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.exc import IntegrityError
from app.db import Workflow, WorkflowRun, NodeExecution, async_session_factory
from app.events import publish, Event
from app.nodes import get_node
from app.config import get

log = logging.getLogger("ollamaclaw.engine")
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))

# ─── Heartbeat ─────────────────────────────────────────────────────────────────

_active_nodes: dict[str, dict] = {}  # node_execution_id -> {run_id, node_id, started_at}
_active_nodes_lock = asyncio.Lock()
_recovery_tick = 0  # throttle orphan recovery to once per minute


async def register_active_node(run_id: str, node_id: str) -> None:
    """Register a node as actively running. Called when node execution starts."""
    key = f"{run_id}-{node_id}"
    async with _active_nodes_lock:
        _active_nodes[key] = {
            "run_id": run_id,
            "node_id": node_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "last_heartbeat": datetime.now(timezone.utc).isoformat(),
        }


async def deregister_active_node(run_id: str, node_id: str) -> None:
    """Deregister a node when it completes or fails."""
    key = f"{run_id}-{node_id}"
    async with _active_nodes_lock:
        _active_nodes.pop(key, None)


async def heartbeat_loop() -> None:
    """
    Background coroutine: publishes heartbeat for all active nodes every N seconds.
    Writes heartbeat to Redis Stream workers:heartbeat.
    Runs forever until cancelled.
    """
    from app import state
    interval = get("engine.watchdog_interval_seconds", 5)

    while True:
        try:
            async with _active_nodes_lock:
                active_copy = dict(_active_nodes)

            if active_copy:
                ts = datetime.now(timezone.utc).isoformat()
                for key, info in active_copy.items():
                    # Update in-memory last_heartbeat on every tick
                    async with _active_nodes_lock:
                        if key in _active_nodes:
                            _active_nodes[key]["last_heartbeat"] = ts
                    # Write to Redis if available
                    if state.redis_client:
                        try:
                            await state.redis_client.xadd(
                                "workers:heartbeat",
                                {"node_key": key, "run_id": info["run_id"], "node_id": info["node_id"], "ts": ts},
                                maxlen=500,
                            )
                        except Exception:
                            pass  # Redis unavailable

        except asyncio.CancelledError:
            return
        except Exception as e:
            log.debug("Heartbeat loop error: %s", e)

        await asyncio.sleep(interval)


# ─── Watchdog ──────────────────────────────────────────────────────────────────

async def watchdog_loop() -> None:
    """
    Background coroutine: monitors active nodes for stalls.
    If a node has been running longer than its workflow timeout * 2,
    OR if a NodeExecution record shows 'running' status but the node is no
    longer in _active_nodes (process restart recovery), marks it as failed
    and publishes WorkerStalled event.
    Runs forever until cancelled.
    """
    interval = get("engine.watchdog_interval_seconds", 5)
    node_timeout = get("engine.node_timeout_seconds", 120)
    stall_threshold = node_timeout * 2  # seconds before declaring stall

    while True:
        try:
            await _check_stalled_nodes(stall_threshold)
            await _recover_orphaned_runs()
        except asyncio.CancelledError:
            return
        except Exception as e:
            log.debug("Watchdog loop error: %s", e)

        await asyncio.sleep(interval)


async def _check_stalled_nodes(stall_threshold: float) -> None:
    """Check _active_nodes for nodes running too long and mark them stalled."""
    now = datetime.now(timezone.utc)
    stalled = []

    async with _active_nodes_lock:
        for key, info in list(_active_nodes.items()):
            try:
                started = datetime.fromisoformat(info["started_at"].replace("Z", "+00:00"))
                elapsed = (now - started).total_seconds()
                if elapsed > stall_threshold:
                    stalled.append((key, info))
            except Exception:
                pass

    for key, info in stalled:
        run_id = info["run_id"]
        node_id = info["node_id"]
        log.warning("Watchdog: node %s in run %s stalled (>%ds)", node_id, run_id, stall_threshold)

        await publish(Event(
            event_type="WorkerStalled",
            run_id=run_id,
            node_id=node_id,
            source="watchdog",
            payload={"elapsed_seconds": stall_threshold, "key": key},
        ))

        # Update NodeExecution status in DB
        async with async_session_factory() as s:
            ne = await s.get(NodeExecution, key)
            if ne and ne.status == "running":
                ne.status = "failed"
                ne.error = f"Stalled: running for >{stall_threshold}s"
                ne.completed_at = now
                await s.commit()

        # Remove from active nodes
        async with _active_nodes_lock:
            _active_nodes.pop(key, None)

        # Dead-letter the stalled run
        _dead_letter(run_id, "unknown", f"Node {node_id} stalled")


async def _recover_orphaned_runs() -> None:
    """
    On startup or periodically: find WorkflowRun records stuck in 'running'
    status where no active node is registered (process restart recovery).
    Mark them as 'failed' with a recovery note.
    Only runs every 60 seconds (not every watchdog tick).
    """
    global _recovery_tick
    _recovery_tick += 1
    if _recovery_tick % 12 != 0:  # every 12 * 5s = 60s
        return

    try:
        from sqlalchemy import select
        async with async_session_factory() as s:
            result = await s.execute(
                select(WorkflowRun).where(WorkflowRun.status == "running")
            )
            stuck_runs = result.scalars().all()

        async with _active_nodes_lock:
            active_run_ids = {info["run_id"] for info in _active_nodes.values()}

        for run in stuck_runs:
            if run.id not in active_run_ids:
                log.warning("Watchdog: orphaned run %s (status=running, no active nodes) — marking failed", run.id)
                async with async_session_factory() as s:
                    r = await s.get(WorkflowRun, run.id)
                    if r and r.status == "running":
                        r.status = "failed"
                        r.completed_at = datetime.now(timezone.utc)
                        await s.commit()
                await publish(Event(
                    event_type="WorkflowFailed",
                    run_id=run.id,
                    source="watchdog",
                    payload={"error": "Orphaned run recovered by watchdog"},
                ))
    except Exception as e:
        log.debug("_recover_orphaned_runs error: %s", e)


async def execute_workflow(run_id: str, workflow_id: str) -> None:
    """
    Main entry point: load workflow from DB, execute DAG, update run status.
    Designed to be called as a background asyncio task.
    """
    async with async_session_factory() as session:
        run = await session.get(WorkflowRun, run_id)
        workflow = await session.get(Workflow, workflow_id)

        if not run or not workflow:
            log.error("execute_workflow: run or workflow not found run=%s wf=%s", run_id, workflow_id)
            return

        run.status = "running"
        await session.commit()

        await publish(Event(
            event_type="WorkflowStarted",
            run_id=run_id,
            source="engine",
            payload={"workflow_name": workflow.name},
        ))

        nodes = workflow.nodes
        edges = workflow.edges
        trigger_data = run.trigger_data or {}

    try:
        result = await _run_dag(
            run_id=run_id,
            nodes=nodes,
            edges=edges,
            trigger_data=trigger_data,
        )

        async with async_session_factory() as s2:
            r2 = await s2.get(WorkflowRun, run_id)
            if r2 and r2.status == "running":
                r2.status = "completed"
                r2.result = result
                r2.completed_at = datetime.now(timezone.utc)
                await s2.commit()

        await publish(Event(
            event_type="WorkflowCompleted",
            run_id=run_id,
            source="engine",
            payload={"result": result},
        ))

    except asyncio.CancelledError:
        async with async_session_factory() as s2:
            r2 = await s2.get(WorkflowRun, run_id)
            if r2:
                r2.status = "cancelled"
                r2.completed_at = datetime.now(timezone.utc)
                await s2.commit()
        raise  # propagate cancellation to asyncio task machinery

    except Exception as e:
        log.exception("Workflow run %s failed: %s", run_id, e)
        async with async_session_factory() as s2:
            r2 = await s2.get(WorkflowRun, run_id)
            if r2 and r2.status == "running":
                r2.status = "failed"
                r2.completed_at = datetime.now(timezone.utc)
                await s2.commit()

        await publish(Event(
            event_type="WorkflowFailed",
            run_id=run_id,
            source="engine",
            payload={"error": str(e)},
        ))

        _dead_letter(run_id, workflow_id, str(e))


async def _run_dag(
    run_id: str,
    nodes: list,
    edges: list,
    trigger_data: dict,
) -> dict:
    """
    Execute DAG nodes in topological order.
    Handles parallel branches and passes data between nodes.
    Returns the final output dict (from terminal output nodes).
    """
    node_map = {n["id"]: n for n in nodes}
    successors: dict[str, list[str]] = defaultdict(list)
    predecessors: dict[str, list[str]] = defaultdict(list)

    for edge in edges:
        src = edge["from"]
        dst = edge["to"]
        successors[src].append(dst)
        predecessors[dst].append(src)

    all_ids = set(node_map.keys())
    non_roots = set(predecessors.keys())
    roots = all_ids - non_roots

    outputs: dict[str, dict] = {}
    final_outputs: list[dict] = []

    async def run_node(node_id: str, input_data: dict) -> None:
        node_def = node_map[node_id]
        node_type = node_def.get("type", "unknown")
        config = node_def.get("config", {})
        timeout_secs = get("engine.node_timeout_seconds", 120)
        max_retries = get("engine.node_max_retries", 2)

        async with async_session_factory() as s:
            try:
                ne = NodeExecution(
                    id=f"{run_id}-{node_id}",
                    run_id=run_id,
                    node_id=node_id,
                    node_type=node_type,
                    status="running",
                    input_data=input_data,
                    started_at=datetime.now(timezone.utc),
                    retry_count=0,
                )
                s.add(ne)
                await s.commit()
            except IntegrityError:
                # Node already registered by a parallel branch — this is a duplicate
                log.debug("NodeExecution %s-%s already exists (parallel branch), skipping insert", run_id, node_id)
                await s.rollback()

        await register_active_node(run_id, node_id)

        node_executor = get_node(node_id, node_type, config, run_id)
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                output = await asyncio.wait_for(
                    node_executor.execute(input_data),
                    timeout=timeout_secs,
                )

                async with async_session_factory() as s:
                    ne2 = await s.get(NodeExecution, f"{run_id}-{node_id}")
                    if ne2:
                        ne2.status = "completed"
                        ne2.output_data = output
                        ne2.completed_at = datetime.now(timezone.utc)
                        ne2.retry_count = attempt
                        await s.commit()

                await deregister_active_node(run_id, node_id)

                outputs[node_id] = output

                if node_type == "output":
                    final_outputs.append(output)
                    return

                next_nodes = successors.get(node_id, [])

                # If output contains _branch, filter edges to only follow matching branch
                if output.get("_branch") and len(next_nodes) > 1:
                    branch_label = output["_branch"]
                    filtered = []
                    for edge in edges:
                        if edge.get("from") == node_id and edge.get("condition") == branch_label:
                            filtered.append(edge["to"])
                    if filtered:
                        next_nodes = filtered
                    else:
                        log.warning(
                            "DecisionNode %s chose branch '%s' but no edge has condition='%s'. "
                            "Routing to all %d successors.",
                            node_id, branch_label, branch_label, len(next_nodes)
                        )

                if len(next_nodes) > 1:
                    await asyncio.gather(*[run_node(nid, output) for nid in next_nodes])
                elif len(next_nodes) == 1:
                    await run_node(next_nodes[0], output)

                return

            except asyncio.TimeoutError:
                last_error = f"Node {node_id} timed out after {timeout_secs}s"
                log.warning(last_error)
                await publish(Event(
                    event_type="NodeTimedOut",
                    run_id=run_id, node_id=node_id, source="engine",
                    payload={"attempt": attempt, "timeout": timeout_secs},
                ))
            except Exception as e:
                last_error = str(e)
                log.warning("Node %s attempt %d failed: %s", node_id, attempt, e)
                if attempt < max_retries:
                    await asyncio.sleep(2 ** attempt)

        async with async_session_factory() as s:
            ne3 = await s.get(NodeExecution, f"{run_id}-{node_id}")
            if ne3:
                ne3.status = "failed"
                ne3.error = last_error
                ne3.completed_at = datetime.now(timezone.utc)
                ne3.retry_count = max_retries
                await s.commit()

        await deregister_active_node(run_id, node_id)

        await publish(Event(
            event_type="NodeFailed",
            run_id=run_id, node_id=node_id, source="engine",
            payload={"error": last_error},
        ))

        raise RuntimeError(f"Node {node_id} failed after {max_retries + 1} attempts: {last_error}")

    await asyncio.gather(*[run_node(root, trigger_data) for root in roots])

    if final_outputs:
        result = {}
        for fo in final_outputs:
            result.update(fo)
        return result
    return outputs.get(list(all_ids)[-1], {}) if all_ids else {}


def _dead_letter(run_id: str, workflow_id: str, error: str) -> None:
    """Append failed run info to dead-letter log file."""
    try:
        log_file = DATA_DIR / "logs" / "failed_tasks.jsonl"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        entry = json.dumps({
            "run_id": run_id,
            "workflow_id": workflow_id,
            "error": error,
            "ts": datetime.now(timezone.utc).isoformat(),
        })
        with open(log_file, "a") as f:
            f.write(entry + "\n")
    except Exception as e:
        log.error("Dead-letter write failed: %s", e)
