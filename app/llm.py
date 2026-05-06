"""
LLM client — provider-agnostic OpenAI-compatible API wrapper.
Supports primary (paid) and fallback (free) providers.
Model categories: orchestrator, agent, coding, fast, embedding.
"""
import asyncio
import json
import time
from pathlib import Path
from typing import AsyncGenerator, Optional
import httpx
import os
from app.config import get

DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
REGISTRY_PATH = DATA_DIR / "models" / "model_registry.json"


def _load_registry() -> dict:
    """Load model_registry.json, return empty dict if missing."""
    try:
        return json.loads(REGISTRY_PATH.read_text())
    except Exception:
        return {}


def _save_registry(registry: dict) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2))


def _get_provider_config(tier: str) -> tuple[str, str]:
    """
    Return (base_url, api_key) for the given tier ('primary' or 'fallback').
    Reads from config.yaml providers section. Resolves api_key from env.
    """
    provider = get(f"providers.{tier}", {})
    base_url = provider.get("base_url", "")
    key_env = provider.get("key_env", "")
    api_key = os.getenv(key_env, "")
    return base_url, api_key


def _get_category_config(category: str) -> dict:
    """
    Return config for a model category from registry or config.yaml.
    Falls back to config.yaml model_categories if registry not available.
    """
    registry = _load_registry()
    cats = registry.get("categories", {})
    if category in cats:
        return cats[category]
    # Fall back to config.yaml
    return get(f"model_categories.{category}", {
        "tier": "primary",
        "active": None,
        "fallback": []
    })


async def complete(
    prompt: str,
    *,
    category: str = "agent",
    system_prompt: str = "You are a helpful assistant.",
    temperature: float = 0.7,
    max_tokens: int = 2048,
    stream: bool = False,
) -> str:
    """
    Send a completion request using the model for the given category.
    Tries active model first, then falls back through fallback chain.
    Returns the full response text.
    Raises RuntimeError if all models fail.
    """
    cat_config = _get_category_config(category)
    tier = cat_config.get("tier", "primary")
    active = cat_config.get("active")
    fallback_chain = cat_config.get("fallback", [])

    models_to_try = []
    if active:
        models_to_try.append((active, tier))
    for m in fallback_chain:
        models_to_try.append((m, tier))
    # Also try opposite tier as last resort
    other_tier = "fallback" if tier == "primary" else "primary"
    if fallback_chain:
        models_to_try.append((fallback_chain[-1], other_tier))

    if not models_to_try:
        # No models configured — use a safe default
        models_to_try.append(("llama3.1:8b", "fallback"))

    timeout = get("llm.request_timeout_seconds", 60)
    max_retries = get("llm.max_retries", 3)

    last_error = None
    for model, model_tier in models_to_try:
        base_url, api_key = _get_provider_config(model_tier)
        if not base_url:
            continue
        for attempt in range(max_retries):
            try:
                result = await _call_api(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
                return result
            except httpx.TimeoutException as e:
                last_error = e
                await asyncio.sleep(2 ** attempt)
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (429, 503):  # rate limit or overloaded
                    last_error = e
                    await asyncio.sleep(2 ** attempt)
                else:
                    last_error = e
                    break  # don't retry 4xx errors
            except Exception as e:
                last_error = e
                break

    raise RuntimeError(f"All LLM models failed. Last error: {last_error}")


async def stream_complete(
    prompt: str,
    *,
    category: str = "agent",
    system_prompt: str = "You are a helpful assistant.",
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> AsyncGenerator[str, None]:
    """
    Stream a completion request, yielding token chunks as they arrive.
    Uses same fallback logic as complete().
    Yields string chunks (not SSE-formatted).
    """
    cat_config = _get_category_config(category)
    tier = cat_config.get("tier", "primary")
    active = cat_config.get("active")
    fallback_chain = cat_config.get("fallback", [])

    models_to_try = []
    if active:
        models_to_try.append((active, tier))
    for m in fallback_chain:
        models_to_try.append((m, tier))

    if not models_to_try:
        # No models configured — use a safe default
        models_to_try.append(("llama3.1:8b", "fallback"))

    timeout = get("llm.request_timeout_seconds", 60)

    for model, model_tier in models_to_try:
        base_url, api_key = _get_provider_config(model_tier)
        if not base_url:
            continue
        try:
            async for chunk in _stream_api(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            ):
                yield chunk
            return
        except Exception:
            continue

    yield "[LLM Error: all models failed]"


async def _call_api(
    base_url: str,
    api_key: str,
    model: str,
    messages: list,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> str:
    """Make a single non-streaming API call. Returns content string."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(f"{base_url}/chat/completions", json=payload, headers=headers)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"]


async def _stream_api(
    base_url: str,
    api_key: str,
    model: str,
    messages: list,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> AsyncGenerator[str, None]:
    """Stream API call, yielding content delta chunks."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", f"{base_url}/chat/completions", json=payload, headers=headers) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    delta = data["choices"][0].get("delta", {}).get("content", "")
                    if delta:
                        yield delta
                except Exception:
                    continue


async def benchmark_model(base_url: str, api_key: str, model: str) -> float:
    """
    Run a quick benchmark probe against a model.
    Returns a score 0.0-1.0 (higher=better).
    Tests: correctness (2+2=4?), latency.
    Returns 0.0 on failure.
    """
    probe = "What is 2+2? Reply with just the number."
    try:
        start = time.time()
        result = await _call_api(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=[{"role": "user", "content": probe}],
            temperature=0.0,
            max_tokens=10,
            timeout=15,
        )
        elapsed = time.time() - start
        correct = "4" in result
        # Score: correctness (0.7 weight) + speed (0.3 weight, max 10s=0, 1s=1)
        speed_score = max(0.0, 1.0 - (elapsed / 10.0))
        return round(0.7 * float(correct) + 0.3 * speed_score, 3)
    except Exception:
        return 0.0


async def refresh_model_registry() -> dict:
    """
    Query both providers for available models.
    Benchmark each model in each category's fallback chain.
    Update model_registry.json with scores and re-rank active models.
    Returns updated registry dict.
    """
    registry = await asyncio.to_thread(_load_registry)
    if not registry:
        # Build from config
        cats = get("model_categories", {})
        registry = {
            "providers": {
                "primary": {k: v for k, v in get("providers.primary", {}).items() if k != "key_env"},
                "fallback": {k: v for k, v in get("providers.fallback", {}).items() if k != "key_env"},
            },
            "categories": {
                name: {
                    "tier": cfg.get("tier", "primary"),
                    "active": cfg.get("active"),
                    "fallback": cfg.get("fallback", []),
                }
                for name, cfg in cats.items()
            },
            "available_primary_models": [],
            "available_fallback_models": [],
            "rankings": {},
            "last_benchmarked": None,
        }

    rankings = {}

    # Benchmark models in each category
    for cat_name, cat_cfg in registry.get("categories", {}).items():
        tier = cat_cfg.get("tier", "primary")
        candidates = [cat_cfg.get("active")] + cat_cfg.get("fallback", [])
        candidates = [m for m in candidates if m]

        base_url, api_key = _get_provider_config(tier)
        if not base_url or not api_key:
            continue

        cat_rankings = []
        for model in candidates:
            score = await benchmark_model(base_url, api_key, model)
            cat_rankings.append({"model": model, "score": score, "tier": tier})

        # Sort by score descending
        cat_rankings.sort(key=lambda x: x["score"], reverse=True)
        rankings[cat_name] = cat_rankings

        # Update active to highest scorer (if score > 0)
        best = next((r for r in cat_rankings if r["score"] > 0), None)
        if best:
            registry["categories"][cat_name]["active"] = best["model"]

    registry["rankings"] = rankings
    registry["last_benchmarked"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    await asyncio.to_thread(_save_registry, registry)

    try:
        from app.events import emit
        await emit("ModelRegistryRefreshed", entity_type="model",
                   payload={"last_benchmarked": registry.get("last_benchmarked"),
                            "active_models": {k: v.get("active") for k, v in registry.get("categories", {}).items()}})
    except Exception:
        pass

    return registry


# ─── Bus handlers ─────────────────────────────────────────────────────────────

def register_handlers() -> None:
    """Register all LLM bus event handlers. Called once at startup."""
    from app import bus as _bus

    async def handle_completion(event_type: str, payload: dict) -> None:
        request_id = payload.get("request_id")
        if not request_id:
            return
        try:
            result = await complete(
                payload["prompt"],
                category=payload.get("category", "agent"),
                system_prompt=payload.get("system_prompt", "You are a helpful assistant."),
                temperature=float(payload.get("temperature", 0.7)),
                max_tokens=int(payload.get("max_tokens", 2048)),
            )
            _bus.reply(request_id, {"text": result})
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    async def handle_stream(event_type: str, payload: dict) -> None:
        """
        Streaming completion: collects all chunks and replies with full text.
        Token chunks are emitted as LLMTokenChunk events to the run's Redis stream.
        """
        request_id = payload.get("request_id")
        run_id = payload.get("run_id")
        node_id = payload.get("node_id")
        if not request_id:
            return
        try:
            full_text = ""
            async for chunk in stream_complete(
                payload["prompt"],
                category=payload.get("category", "agent"),
                system_prompt=payload.get("system_prompt", "You are a helpful assistant."),
                temperature=float(payload.get("temperature", 0.7)),
                max_tokens=int(payload.get("max_tokens", 2048)),
            ):
                full_text += chunk
                # Emit token to Redis SSE stream if run context provided
                if run_id:
                    from app.events import publish, Event
                    await publish(Event(
                        event_type="TokenStream",
                        run_id=run_id,
                        node_id=node_id,
                        source="llm",
                        payload={"token": chunk},
                    ))
            _bus.reply(request_id, {"text": full_text})
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    _bus.on("LLMCompletionRequested", handle_completion)
    _bus.on("LLMStreamRequested", handle_stream)
    _bus.registered("llm")
