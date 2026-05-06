"""
Event bus — Redis Streams for OllamaClaw.
All workflow execution events are published here and consumed by SSE endpoints.
"""
import json
import asyncio
import logging
from datetime import datetime, timezone
from typing import AsyncGenerator
from pydantic import BaseModel, Field
import uuid
from app import state

log = logging.getLogger("ollamaclaw.events")


class Event(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    event_type: str
    run_id: str | None = None
    node_id: str | None = None
    entity_type: str | None = None   # e.g. "expert", "tool", "workflow", "model", "config"
    entity_id: str | None = None     # e.g. expert name, tool name, workflow id
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source: str = "system"
    payload: dict = Field(default_factory=dict)


async def publish(event: Event) -> None:
    """
    Publish event to Redis Stream events:{run_id}.
    If run_id is None, publishes to stream events:system.
    Silently skips if Redis not connected.
    """
    if state.redis_client is None:
        return
    stream_key = f"events:{event.run_id}" if event.run_id else "events:system"
    try:
        await state.redis_client.xadd(
            stream_key,
            {"data": event.model_dump_json()},
            maxlen=1000,  # keep last 1000 events per stream
        )
    except Exception as e:
        log.debug("Event publish failed: %s", e)


async def tail(run_id: str, last_id: str = "0") -> AsyncGenerator[str, None]:
    """
    Async generator that yields SSE-formatted strings from events:{run_id}.
    Reads from last_id onwards. Blocks waiting for new messages.
    Yields 'data: {json}\\n\\n' format for SSE.
    Stops when WorkflowCompleted or WorkflowFailed event is seen,
    or after 10 minutes (timeout guard).
    Handles CancelledError gracefully (client disconnect).
    """
    if state.redis_client is None:
        yield f"data: {json.dumps({'event_type': 'Error', 'payload': {'message': 'Redis not connected'}})}\n\n"
        return

    stream_key = f"events:{run_id}"
    current_id = last_id
    deadline = asyncio.get_running_loop().time() + 600  # 10 min max

    try:
        while asyncio.get_running_loop().time() < deadline:
            try:
                results = await state.redis_client.xread(
                    {stream_key: current_id},
                    count=10,
                    block=2000,  # 2 second block
                )
            except asyncio.CancelledError:
                return
            except Exception:
                await asyncio.sleep(1)
                continue

            if results:
                for _, messages in results:
                    for msg_id, fields in messages:
                        current_id = msg_id
                        data_str = fields.get(b"data", fields.get("data", "{}"))
                        if isinstance(data_str, bytes):
                            data_str = data_str.decode()
                        yield f"data: {data_str}\n\n"

                        # Check terminal events
                        try:
                            event_data = json.loads(data_str)
                            if event_data.get("event_type") in ("WorkflowCompleted", "WorkflowFailed"):
                                return
                        except Exception as e:
                            log.debug("Event parse error: %s", e)
    except asyncio.CancelledError:
        return


async def publish_system(event_type: str, payload: dict = None) -> None:
    """Convenience: publish a system-level event (no run_id)."""
    await publish(Event(event_type=event_type, payload=payload or {}))


async def subscribe_system(last_id: str = "$") -> AsyncGenerator[str, None]:
    """
    Async generator that tails the events:system Redis Stream.
    Yields SSE-formatted strings.
    Used by GET /events/stream endpoint.
    Stops only on CancelledError or timeout (10 min max).
    """
    if state.redis_client is None:
        yield f"data: {json.dumps({'event_type': 'Error', 'payload': {'message': 'Redis not connected'}})}\n\n"
        return

    current_id = last_id
    deadline = asyncio.get_running_loop().time() + 600

    try:
        while asyncio.get_running_loop().time() < deadline:
            try:
                results = await state.redis_client.xread(
                    {"events:system": current_id},
                    count=20,
                    block=2000,
                )
            except asyncio.CancelledError:
                return
            except Exception:
                await asyncio.sleep(1)
                continue

            if results:
                for _, messages in results:
                    for msg_id, fields in messages:
                        current_id = msg_id
                        data_str = fields.get(b"data", fields.get("data", "{}"))
                        if isinstance(data_str, bytes):
                            data_str = data_str.decode()
                        yield f"data: {data_str}\n\n"
    except asyncio.CancelledError:
        return


async def emit(
    event_type: str,
    entity_type: str = None,
    entity_id: str = None,
    payload: dict = None,
    source: str = "system",
) -> None:
    """Emit a system-level event to events:system stream."""
    await publish(Event(
        event_type=event_type,
        entity_type=entity_type,
        entity_id=entity_id,
        source=source,
        payload=payload or {},
    ))
