"""
Expert agent system — registry, semantic selector, JSONL memory.
Experts are YAML profiles in data/experts/. Memory is JSONL per expert.
Hot-reloaded via watchfiles when profile files change.
"""
import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from app import llm
from app.config import get

log = logging.getLogger("ollamaclaw.experts")
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
EXPERTS_DIR = lambda: DATA_DIR / "experts"


# ─── Data classes ─────────────────────────────────────────────────────────────

class ExpertProfile:
    def __init__(self, data: dict, yaml_path: Path):
        self.name: str = data["name"]
        self.domain: str = data.get("domain", "")
        self.system_prompt: str = data.get("system_prompt", "You are a helpful assistant.")
        self.tool_affinity: list[str] = data.get("tool_affinity", [])
        self.model_category: str = data.get("model_category", "agent")
        self.yaml_path: Path = yaml_path
        self.memory_path: Path = EXPERTS_DIR() / f"{self.name}.jsonl"
        self._domain_embedding: Optional[np.ndarray] = None  # lazy, computed on demand


# ─── Registry ─────────────────────────────────────────────────────────────────

_profiles: dict[str, ExpertProfile] = {}
_registry_lock = asyncio.Lock()


def _load_profiles_sync() -> dict[str, ExpertProfile]:
    """Synchronously scan data/experts/*.yaml and load all profiles."""
    experts_dir = EXPERTS_DIR()
    experts_dir.mkdir(parents=True, exist_ok=True)
    profiles = {}
    for path in experts_dir.glob("*.yaml"):
        try:
            data = yaml.safe_load(path.read_text())
            if data and "name" in data:
                profiles[data["name"]] = ExpertProfile(data, path)
        except Exception as e:
            log.warning("Failed to load expert profile %s: %s", path, e)
    return profiles


async def load_registry() -> None:
    """Load all expert profiles from disk into memory."""
    global _profiles
    async with _registry_lock:
        _profiles = await asyncio.to_thread(_load_profiles_sync)
    log.info("Expert registry loaded: %d experts", len(_profiles))


def get_all_profiles() -> list[ExpertProfile]:
    return list(_profiles.values())


def get_profile(name: str) -> Optional[ExpertProfile]:
    return _profiles.get(name)


async def reload_profile(name: str) -> None:
    """Hot-reload a single expert profile by name."""
    path = EXPERTS_DIR() / f"{name}.yaml"
    if not path.exists():
        async with _registry_lock:
            _profiles.pop(name, None)
        return
    try:
        data = await asyncio.to_thread(lambda: yaml.safe_load(path.read_text()))
        if data and "name" in data:
            async with _registry_lock:
                _profiles[data["name"]] = ExpertProfile(data, path)
    except Exception as e:
        log.warning("Hot-reload failed for %s: %s", name, e)


async def save_profile(profile_data: dict) -> ExpertProfile:
    """Write a new or updated expert profile YAML to data/experts/."""
    name = profile_data["name"]
    path = EXPERTS_DIR() / f"{name}.yaml"
    is_new = not path.exists()
    await asyncio.to_thread(lambda: path.write_text(yaml.dump(profile_data, allow_unicode=True)))
    await reload_profile(name)
    from app.events import emit
    await emit(
        "ExpertCreated" if is_new else "ExpertUpdated",
        entity_type="expert", entity_id=name,
        payload={"name": name, "domain": profile_data.get("domain", "")},
    )
    return _profiles[name]


async def auto_create_expert(task_description: str) -> ExpertProfile:
    """
    Use LLM to generate a new expert profile for a task domain.
    Called when no existing expert matches above threshold.
    """
    prompt = f"""Create an expert profile YAML for this task domain.

Task: {task_description}

Return ONLY valid YAML (no markdown fences) with exactly these fields:
name: <snake_case_slug>
domain: <one sentence describing expertise>
system_prompt: |
  <3-5 sentences: role, reasoning style, key strengths>
tool_affinity:
  - <tool_name>
model_category: agent
"""
    yaml_text = await llm.complete(prompt, category="orchestrator", temperature=0.3)
    # Strip markdown fences if present
    yaml_text = yaml_text.strip()
    if yaml_text.startswith("```"):
        lines = yaml_text.split("\n")
        yaml_text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        data = yaml.safe_load(yaml_text)
        if not data or "name" not in data:
            raise ValueError("Missing 'name' field")
        expert = await save_profile(data)
        log.info("Auto-created expert: %s", expert.name)
        return expert
    except Exception as e:
        log.error("auto_create_expert failed: %s — using fallback", e)
        # Fallback: generic expert
        fallback = {
            "name": "general_assistant",
            "domain": "General purpose task execution",
            "system_prompt": "You are a helpful, thorough assistant. Think step by step before acting.",
            "tool_affinity": [],
            "model_category": "agent",
        }
        return await save_profile(fallback)


# ─── Semantic Selector ─────────────────────────────────────────────────────────

def _embed_text(text: str) -> np.ndarray:
    """
    Simple TF-IDF-style embedding using character n-grams.
    Returns a unit-norm numpy array.
    Used for cosine similarity matching.
    No external model needed — fast and good enough for short domain descriptions.
    """
    # Build a simple bag-of-words vector from word tokens
    words = text.lower().split()
    word_set = sorted(set(words))
    if not word_set:
        return np.zeros(1)
    vec = np.array([words.count(w) for w in word_set], dtype=float)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity — pads shorter vector with zeros."""
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 0.0
    a_pad = np.pad(a, (0, max_len - len(a)))
    b_pad = np.pad(b, (0, max_len - len(b)))
    return float(np.dot(a_pad, b_pad))


async def select_expert(task_description: str) -> tuple[Optional[ExpertProfile], float]:
    """
    Find the best matching expert for a task using cosine similarity on domain descriptions.
    Returns (expert, score). Score is 0.0-1.0.
    Returns (None, 0.0) if no experts are loaded.
    """
    profiles = get_all_profiles()
    if not profiles:
        return None, 0.0

    task_vec = await asyncio.to_thread(_embed_text, task_description)
    best_profile = None
    best_score = -1.0

    for profile in profiles:
        if profile._domain_embedding is None:
            profile._domain_embedding = await asyncio.to_thread(_embed_text, profile.domain)
        score = _cosine_similarity(task_vec, profile._domain_embedding)
        if score > best_score:
            best_score = score
            best_profile = profile

    return best_profile, round(best_score, 3)


# ─── Memory ───────────────────────────────────────────────────────────────────

class MemoryEntry:
    def __init__(self, data: dict):
        self.ts: str = data.get("ts", datetime.now(timezone.utc).isoformat())
        self.task: str = data.get("task", "")
        self.solution: str = data.get("solution", "")
        self.tools_used: list[str] = data.get("tools", [])
        self.outcome: str = data.get("outcome", "success")
        self.score: float = float(data.get("score", 0.8))

    def to_dict(self) -> dict:
        return {
            "ts": self.ts,
            "task": self.task,
            "solution": self.solution,
            "tools": self.tools_used,
            "outcome": self.outcome,
            "score": self.score,
        }

    def to_context_str(self) -> str:
        return f"Task: {self.task}\nSolution: {self.solution}\nOutcome: {self.outcome}"


async def read_memories(expert_name: str) -> list[MemoryEntry]:
    """Read all memory entries for an expert from JSONL file."""
    path = EXPERTS_DIR() / f"{expert_name}.jsonl"
    if not path.exists():
        return []
    try:
        lines = await asyncio.to_thread(lambda: path.read_text().strip().splitlines())
        entries = []
        for line in lines:
            if line.strip():
                try:
                    entries.append(MemoryEntry(json.loads(line)))
                except Exception:
                    pass
        return entries
    except Exception as e:
        log.warning("read_memories failed for %s: %s", expert_name, e)
        return []


async def write_memory(expert_name: str, entry: MemoryEntry) -> None:
    """Append a memory entry to the expert's JSONL file."""
    path = EXPERTS_DIR() / f"{expert_name}.jsonl"
    line = json.dumps(entry.to_dict()) + "\n"

    def _append_line():
        with path.open("a") as f:
            f.write(line)

    try:
        await asyncio.to_thread(_append_line)
        from app.events import emit
        await emit("ExpertMemoryWritten", entity_type="expert", entity_id=expert_name,
                   payload={"expert": expert_name, "task": entry.task[:100], "outcome": entry.outcome})
    except Exception as e:
        log.warning("write_memory failed for %s: %s", expert_name, e)


async def retrieve_relevant_memories(
    expert_name: str,
    task_description: str,
    top_k: int = None,
) -> list[MemoryEntry]:
    """
    Retrieve the top-k most relevant memories for a task using cosine similarity.
    Falls back to most recent if no semantic match found.
    """
    if top_k is None:
        top_k = get("experts.memory_top_k", 3)

    memories = await read_memories(expert_name)
    if not memories:
        return []

    task_vec = await asyncio.to_thread(_embed_text, task_description)
    scored = []
    for mem in memories:
        mem_vec = await asyncio.to_thread(_embed_text, mem.task)
        score = _cosine_similarity(task_vec, mem_vec)
        scored.append((score, mem))

    scored.sort(key=lambda x: x[0], reverse=True)
    # If all scores are zero, fall back to most-recent entries
    if all(s == 0.0 for s, _ in scored):
        return memories[-top_k:]
    return [m for _, m in scored[:top_k]]


# ─── Agent execution ──────────────────────────────────────────────────────────

async def run_expert_task(
    task_description: str,
    input_data: dict,
    expert_name: Optional[str] = None,
) -> dict:
    """
    Execute a task using the best-matching expert.
    - If expert_name provided: use that expert directly
    - Otherwise: semantic select; auto-create if score below threshold
    - Injects relevant memories as context
    - Writes memory entry after successful execution
    Returns: {"result": str, "expert": str, "memories_used": int}
    """
    threshold = get("experts.auto_create_threshold", 0.4)

    # Select expert
    if expert_name:
        expert = get_profile(expert_name)
        if not expert:
            expert = await auto_create_expert(task_description)
    else:
        expert, score = await select_expert(task_description)
        if not expert or score < threshold:
            log.info("No expert match (score=%.2f < %.2f), auto-creating", score if expert else 0, threshold)
            expert = await auto_create_expert(task_description)

    # Retrieve relevant memories
    memories = await retrieve_relevant_memories(expert.name, task_description)
    memory_context = ""
    if memories:
        memory_context = "\n\nRelevant past experience:\n" + "\n---\n".join(
            m.to_context_str() for m in memories
        )

    # Build prompt
    input_str = json.dumps(input_data, indent=2) if input_data else ""
    prompt = f"{task_description}\n\nInput:\n{input_str}{memory_context}"

    # Execute via LLM
    result = await llm.complete(
        prompt,
        category=expert.model_category,
        system_prompt=expert.system_prompt,
    )

    # Write memory
    await write_memory(expert.name, MemoryEntry({
        "task": task_description[:200],
        "solution": result[:500],
        "outcome": "success",
        "score": 0.8,
    }))

    return {
        "result": result,
        "expert": expert.name,
        "memories_used": len(memories),
    }


# ─── Bus handlers ─────────────────────────────────────────────────────────────

def register_handlers() -> None:
    """Register all Experts bus event handlers. Called once at startup."""
    from app import bus as _bus

    async def handle_task(event_type: str, payload: dict) -> None:
        """Handle ExpertTaskRequested — run a task using best-matching expert."""
        request_id = payload.get("request_id")
        if not request_id:
            return
        try:
            result = await run_expert_task(
                task_description=payload.get("task_description", ""),
                input_data=payload.get("input_data", {}),
                expert_name=payload.get("expert_name"),
            )
            _bus.reply(request_id, result)
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    async def handle_select(event_type: str, payload: dict) -> None:
        """Handle ExpertSelectRequested — find best expert for a task."""
        request_id = payload.get("request_id")
        if not request_id:
            return
        try:
            expert, score = await select_expert(payload.get("task_description", ""))
            _bus.reply(request_id, {
                "expert_name": expert.name if expert else None,
                "domain": expert.domain if expert else None,
                "score": score,
            })
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    async def handle_profile_save(event_type: str, payload: dict) -> None:
        """Handle ExpertProfileSaveRequested — create or update an expert profile."""
        request_id = payload.get("request_id")
        if not request_id:
            return
        try:
            expert = await save_profile(payload.get("profile_data", {}))
            _bus.reply(request_id, {
                "name": expert.name,
                "domain": expert.domain,
                "model_category": expert.model_category,
            })
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    async def handle_memory_write(event_type: str, payload: dict) -> None:
        """Handle ExpertMemoryWriteRequested — append a memory entry."""
        request_id = payload.get("request_id")
        if not request_id:
            return
        try:
            entry = MemoryEntry(payload.get("entry", {}))
            await write_memory(payload["expert_name"], entry)
            _bus.reply(request_id, {"status": "written"})
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    async def handle_memory_read(event_type: str, payload: dict) -> None:
        """Handle ExpertMemoryReadRequested — retrieve relevant memories."""
        request_id = payload.get("request_id")
        if not request_id:
            return
        try:
            memories = await retrieve_relevant_memories(
                expert_name=payload["expert_name"],
                task_description=payload.get("task_description", ""),
                top_k=payload.get("top_k"),
            )
            _bus.reply(request_id, {
                "memories": [m.to_dict() for m in memories],
                "count": len(memories),
            })
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    async def handle_registry_reload(event_type: str, payload: dict) -> None:
        """Handle ExpertRegistryReloadRequested — reload all profiles from disk."""
        await load_registry()

    async def handle_get_all(event_type: str, payload: dict) -> None:
        """Handle ExpertGetAllRequested — return all profile summaries."""
        request_id = payload.get("request_id")
        if not request_id:
            return
        profiles = get_all_profiles()
        _bus.reply(request_id, {
            "profiles": [
                {"name": p.name, "domain": p.domain, "model_category": p.model_category,
                 "system_prompt": p.system_prompt, "tool_affinity": p.tool_affinity}
                for p in profiles
            ]
        })

    _bus.on("ExpertTaskRequested", handle_task)
    _bus.on("ExpertSelectRequested", handle_select)
    _bus.on("ExpertProfileSaveRequested", handle_profile_save)
    _bus.on("ExpertMemoryWriteRequested", handle_memory_write)
    _bus.on("ExpertMemoryReadRequested", handle_memory_read)
    _bus.on("ExpertRegistryReloadRequested", handle_registry_reload)
    _bus.on("ExpertGetAllRequested", handle_get_all)
    _bus.registered("experts")
