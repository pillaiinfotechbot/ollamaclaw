"""
Config loader — reads config.yaml, resolves secrets from env, supports hot-reload.
"""
import os
import asyncio
import logging
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()  # loads .env file if present

log = logging.getLogger("ollamaclaw.config")

_config: dict = {}
_lock = threading.RLock()


def _find_config_path() -> Path:
    """Check CONFIG_PATH env var, then ./config.yaml, then /app/config.yaml."""
    env_path = os.environ.get("CONFIG_PATH")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p

    for candidate in (Path("./config.yaml"), Path("/app/config.yaml")):
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "config.yaml not found. Set CONFIG_PATH env var or place it in "
        "./config.yaml or /app/config.yaml"
    )


def _load_yaml(path: Path) -> dict:
    """Load and parse YAML file."""
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _resolve_secrets(cfg: dict) -> dict:
    """
    Walk providers section, resolve key_env fields to actual values from os.environ.
    Adds resolved 'api_key' field next to each key_env field.
    Does NOT modify the original dict structure otherwise.
    """
    providers = cfg.get("providers", {})
    for tier_cfg in providers.values():
        if isinstance(tier_cfg, dict):
            key_env = tier_cfg.get("key_env")
            if key_env:
                tier_cfg["api_key"] = os.environ.get(key_env, "")
    return cfg


def load_config() -> None:
    """Load config from disk into _config (thread-safe)."""
    global _config
    path = _find_config_path()
    raw = _load_yaml(path)
    resolved = _resolve_secrets(raw)
    with _lock:
        _config = resolved


def get_config() -> dict:
    """Return current config dict (thread-safe copy)."""
    with _lock:
        return deepcopy(_config)


def get(key_path: str, default: Any = None) -> Any:
    """
    Dot-notation accessor. e.g. get('server.port') -> 8000
    get('model_categories.agent.active') -> 'llama3.3'
    """
    with _lock:
        node = dict(_config)  # shallow copy under lock
    # traverse on the copy (safe — no mutation)
    for key in key_path.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


async def watch_config() -> None:
    """
    Async task that watches config.yaml for changes using watchfiles.
    On change: reloads config, logs INFO message.
    Runs forever until cancelled.
    """
    from watchfiles import awatch

    path = str(_find_config_path())
    async for _ in awatch(path):
        load_config()
        log.info("config.yaml changed — hot-reloaded")


# Load config at module import time so config is available immediately.
load_config()
