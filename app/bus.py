"""
Internal event bus — in-process pub/sub with request/reply pattern.

This is separate from Redis Streams (which are for external SSE clients).
All internal module-to-module communication goes through this bus.
No module imports another module directly — they communicate via events.

Event types follow the pattern: {Module}{Action}{Requested|Completed|Failed}
e.g. LLMCompletionRequested, ExpertTaskCompleted, ToolExecutionFailed
"""
import asyncio
import logging
import uuid
from collections import defaultdict
from typing import Any, Awaitable, Callable

log = logging.getLogger("ollamaclaw.bus")

# Handler type: async function(event_type: str, payload: dict) -> None
Handler = Callable[[str, dict], Awaitable[None]]

_handlers: dict[str, list[Handler]] = defaultdict(list)
_pending_replies: dict[str, asyncio.Future] = {}
_registered_modules: list[str] = []


def on(event_type: str, handler: Handler) -> None:
    """Register an async handler for an event type. Multiple handlers allowed."""
    _handlers[event_type].append(handler)


def registered(module_name: str) -> None:
    """Mark a module as having registered its handlers."""
    _registered_modules.append(module_name)
    log.debug("Bus: module '%s' registered handlers", module_name)


async def emit(event_type: str, payload: dict = None) -> None:
    """
    Fire-and-forget: call all handlers for event_type concurrently.
    Exceptions in handlers are logged but not re-raised.
    """
    handlers = _handlers.get(event_type, [])
    if not handlers:
        return
    results = await asyncio.gather(
        *[h(event_type, payload or {}) for h in handlers],
        return_exceptions=True,
    )
    for r in results:
        if isinstance(r, Exception):
            log.warning("Bus handler error for '%s': %s", event_type, r)


async def request(event_type: str, payload: dict, timeout: float = 120.0) -> dict:
    """
    Request/reply pattern: emit event, await a reply keyed by request_id.
    Returns the reply payload dict.
    Raises asyncio.TimeoutError if no reply within timeout seconds.
    Raises RuntimeError if the handler replied with an error.
    """
    request_id = str(uuid.uuid4())
    loop = asyncio.get_running_loop()
    future: asyncio.Future = loop.create_future()
    _pending_replies[request_id] = future

    try:
        await emit(event_type, {**(payload or {}), "request_id": request_id})
        return await asyncio.wait_for(asyncio.shield(future), timeout=timeout)
    finally:
        _pending_replies.pop(request_id, None)


def reply(request_id: str, payload: dict) -> None:
    """Resolve a pending request with a success payload."""
    future = _pending_replies.get(request_id)
    if future and not future.done():
        future.set_result(payload)


def reply_error(request_id: str, error: str) -> None:
    """Resolve a pending request with an error."""
    future = _pending_replies.get(request_id)
    if future and not future.done():
        future.set_exception(RuntimeError(error))


def list_registered() -> list[str]:
    """Return list of modules that have registered handlers."""
    return list(_registered_modules)


def list_event_types() -> list[str]:
    """Return all event types that have at least one handler registered."""
    return [k for k, v in _handlers.items() if v]
