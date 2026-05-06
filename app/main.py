"""
OllamaClaw FastAPI application entry point.
"""
import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get, load_config, watch_config
from app.db import init_db
from app import state

log = logging.getLogger("ollamaclaw")


async def system_event_listener() -> None:
    """
    Background task: listen to events:system and trigger in-memory reloads.
    This makes state updates event-driven rather than file-watch-driven.
    """
    from app.events import subscribe_system
    from app import experts as experts_module

    _log = logging.getLogger("ollamaclaw.listener")

    async for sse_line in subscribe_system("$"):
        try:
            if not sse_line.startswith("data: "):
                continue
            event = json.loads(sse_line[6:])
            event_type = event.get("event_type", "")
            entity_id = event.get("entity_id")

            if event_type in ("ExpertCreated", "ExpertUpdated") and entity_id:
                await experts_module.reload_profile(entity_id)
                _log.debug("Event-driven reload: expert '%s'", entity_id)
            elif event_type == "MetaAgentCycleCompleted":
                await experts_module.load_registry()
                _log.debug("Event-driven reload: all experts after meta-agent cycle")

        except asyncio.CancelledError:
            return
        except Exception as e:
            _log.debug("system_event_listener error: %s", e)


def _write_default_model_registry(path: Path) -> None:
    """
    Write default model_registry.json to /data/models/model_registry.json.
    Structure mirrors config model_categories + providers.
    """
    from app.config import get_config
    cfg = get_config()

    registry = {
        "providers": cfg.get("providers", {}),
        "categories": cfg.get("model_categories", {}),
        "available_primary_models": [],
        "available_fallback_models": [],
        "last_benchmarked": None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(registry, f, indent=2)
    log.info("Wrote default model_registry.json")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Load config
    load_config()

    # 2. Configure logging level from config
    log_level = get("logging.level", "INFO")
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    # 3. Create /data subdirs
    data_dir = Path(os.getenv("DATA_DIR", "./data"))
    for subdir in ("experts", "tools", "models", "logs", "workflows"):
        (data_dir / subdir).mkdir(parents=True, exist_ok=True)

    # 4. Init DB (creates tables, enables WAL)
    await init_db()
    log.info("Database initialised")

    # 4b. Load expert registry
    from app.experts import load_registry as load_expert_registry
    await load_expert_registry()

    # 5. Ping Redis
    try:
        import redis.asyncio as aioredis
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        state.redis_client = aioredis.from_url(redis_url, decode_responses=True)
        await state.redis_client.ping()
        log.info("Redis connected")
    except Exception as exc:
        log.warning("Redis not available: %s", exc)

    # 6. Write default model_registry.json if missing
    registry_path = data_dir / "models" / "model_registry.json"
    if not registry_path.exists():
        _write_default_model_registry(registry_path)

    # 7. Start config hot-reload watcher
    watcher_task = asyncio.create_task(watch_config(), name="config-watcher")

    # 7b. Register bus handlers
    from app.llm import register_handlers as llm_register
    llm_register()
    log.info("LLM bus handlers registered")

    from app.experts import register_handlers as experts_register
    experts_register()
    log.info("Experts bus handlers registered")

    from app.tools import register_handlers as tools_register
    tools_register()
    log.info("Tools bus handlers registered")

    # 8. Preload engine module and start background loops
    watchdog_task = None
    heartbeat_task = None
    meta_agent_task = None
    try:
        from app.engine import watchdog_loop, heartbeat_loop, meta_agent_loop
        watchdog_task = asyncio.create_task(watchdog_loop(), name="watchdog")
        heartbeat_task = asyncio.create_task(heartbeat_loop(), name="heartbeat")
        meta_agent_task = asyncio.create_task(meta_agent_loop(), name="meta-agent")
        log.info("Watchdog, heartbeat, and meta-agent loops started")
    except ImportError:
        pass

    # 9. Start event-driven in-memory state listener
    event_listener_task = asyncio.create_task(system_event_listener(), name="event-listener")

    log.info("OllamaClaw ready")

    yield

    # SHUTDOWN — cancel background tasks
    for bg_task in (watchdog_task, heartbeat_task, meta_agent_task, event_listener_task):
        if bg_task is not None:
            bg_task.cancel()
            try:
                await bg_task
            except asyncio.CancelledError:
                pass

    watcher_task.cancel()
    try:
        await watcher_task
    except asyncio.CancelledError:
        pass

    if state.redis_client is not None:
        await state.redis_client.aclose()


app = FastAPI(
    title="OllamaClaw",
    description="""Headless agentic workflow automation engine with LLM intelligence.

## Event-Driven Architecture

OllamaClaw is fully event-driven. Every state change emits an event to a Redis Stream.
Clients subscribe to event streams and update themselves — no polling required.

**System events stream:** `GET /events/stream` — all state changes (experts, tools, models, config)

**Run events stream:** `GET /runs/{run_id}/stream` — live workflow execution events

All components self-update via event listeners. No component directly notifies another.
""",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware using config cors_origins
cors_origins = get("server.cors_origins", ["*"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
from app.routes.health import router as health_router  # noqa: E402
app.include_router(health_router, prefix="", tags=["System"])

try:
    from app.routes.workflows import router as workflows_router
    app.include_router(workflows_router)
except ImportError:
    pass

try:
    from app.routes.experts import router as experts_router
    app.include_router(experts_router)
except ImportError:
    pass

try:
    from app.routes.tools import router as tools_router
    app.include_router(tools_router)
except ImportError:
    pass

try:
    from app.routes.models import router as models_router, config_router
    app.include_router(models_router, prefix="/models", tags=["Models"])
    app.include_router(config_router)
except ImportError:
    pass

try:
    from app.routes.generate import router as generate_router
    app.include_router(generate_router, prefix="/generate", tags=["Generate"])
except ImportError:
    pass


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    log.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": str(type(exc).__name__)},
    )
