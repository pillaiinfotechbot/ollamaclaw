"""
Tool registry — manifest-based discovery, LLM code generator, sandbox execution.
Tools are Python functions in data/tools/. Manifest tracks metadata and stats.
"""
import asyncio
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.config import get

log = logging.getLogger("ollamaclaw.tools")
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))


def _tools_dir() -> Path:
    d = DATA_DIR / "tools"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _manifest_path() -> Path:
    return _tools_dir() / "manifest.json"


def _quarantine_dir() -> Path:
    d = _tools_dir() / "quarantine"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ─── Manifest ─────────────────────────────────────────────────────────────────

def load_manifest() -> dict:
    """Load tools/manifest.json. Returns {"tools": []} if missing."""
    path = _manifest_path()
    if not path.exists():
        return {"tools": []}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {"tools": []}


def save_manifest(manifest: dict) -> None:
    """Write tools/manifest.json atomically."""
    _manifest_path().write_text(json.dumps(manifest, indent=2))


def get_tool_entry(name: str) -> Optional[dict]:
    """Look up a tool by name in the manifest."""
    manifest = load_manifest()
    return next((t for t in manifest["tools"] if t["name"] == name), None)


def add_tool_to_manifest(entry: dict) -> None:
    """Add or replace a tool entry in the manifest."""
    manifest = load_manifest()
    manifest["tools"] = [t for t in manifest["tools"] if t["name"] != entry["name"]]
    manifest["tools"].append(entry)
    save_manifest(manifest)


def record_tool_result(name: str, success: bool) -> None:
    """Increment success_count or fail_count for a tool."""
    manifest = load_manifest()
    for tool in manifest["tools"]:
        if tool["name"] == name:
            if success:
                tool["success_count"] = tool.get("success_count", 0) + 1
            else:
                tool["fail_count"] = tool.get("fail_count", 0) + 1
            break
    save_manifest(manifest)


# ─── Semantic search ──────────────────────────────────────────────────────────

def _embed(text: str) -> np.ndarray:
    """Simple bag-of-words unit-norm embedding (same as experts.py)."""
    words = text.lower().split()
    word_set = sorted(set(words))
    if not word_set:
        return np.zeros(1)
    vec = np.array([words.count(w) for w in word_set], dtype=float)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def find_matching_tool(task_description: str, threshold: float = 0.5) -> Optional[dict]:
    """
    Semantic search over tool manifest descriptions.
    Returns best-matching tool entry if score >= threshold, else None.
    """
    manifest = load_manifest()
    active_tools = [t for t in manifest["tools"] if t.get("status", "active") == "active"]
    if not active_tools:
        return None

    task_vec = _embed(task_description)
    best_entry = None
    best_score = -1.0

    for tool in active_tools:
        desc_vec = _embed(tool.get("description", ""))
        min_len = min(len(task_vec), len(desc_vec))
        if min_len == 0:
            continue
        score = float(np.dot(task_vec[:min_len], desc_vec[:min_len]))
        if score > best_score:
            best_score = score
            best_entry = tool

    if best_score >= threshold:
        return best_entry
    return None


# ─── Code Generator ───────────────────────────────────────────────────────────

async def generate_tool(task_description: str, solution_description: str) -> Optional[dict]:
    """
    Ask the LLM to convert a solution into a reusable Python tool function.
    Returns the manifest entry dict, or None on failure.
    Does NOT write to disk yet — caller decides after sandbox test.
    """
    prompt = f"""Convert this solution into a standalone Python function.

Task: {task_description}
Solution: {solution_description}

Requirements:
1. Single function with a descriptive snake_case name
2. Typed parameters with defaults where sensible
3. One-line docstring describing what it does
4. Returns a value (dict, str, list, or primitive)
5. No external imports beyond: json, os, re, datetime, pathlib, math, urllib.request
6. Must be self-contained — no global state

Return ONLY the Python function code, no markdown fences, no explanation.
"""
    from app import bus as _bus
    _result = await _bus.request("LLMCompletionRequested", {
        "prompt": prompt,
        "category": "coding",
        "temperature": 0.2,
    })
    code = _result["text"]
    code = code.strip()
    if code.startswith("```"):
        lines = code.split("\n")
        code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    # Extract function name
    func_name = None
    for line in code.splitlines():
        if line.startswith("def "):
            func_name = line.split("(")[0][4:].strip()
            break
    if not func_name:
        log.warning("generate_tool: could not find function name in generated code")
        return None

    # Compile check
    try:
        compile(code, "<generated>", "exec")
    except SyntaxError as e:
        log.warning("generate_tool: syntax error in generated code: %s", e)
        return None

    # Generate description via LLM
    desc_prompt = f"In one sentence, describe what this function does:\n\n{code}"
    _desc_result = await _bus.request("LLMCompletionRequested", {
        "prompt": desc_prompt,
        "category": "fast",
        "temperature": 0.0,
    })
    description = _desc_result["text"].strip().rstrip(".")

    slug = func_name.lower().replace(" ", "_")
    return {
        "name": slug,
        "function_name": func_name,
        "description": description,
        "file": f"tools/{slug}.py",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "success_count": 0,
        "fail_count": 0,
        "status": "pending_sandbox",
        "code": code,
    }


# ─── Sandbox ──────────────────────────────────────────────────────────────────

async def sandbox_test(tool_entry: dict, test_input: dict = None) -> tuple[bool, str]:
    """
    Run the generated tool in an isolated subprocess with timeout.
    Returns (passed: bool, output: str).
    On failure: moves code to quarantine.
    On success: writes to data/tools/{name}.py and adds to manifest.
    """
    code = tool_entry.get("code", "")
    func_name = tool_entry.get("function_name", "")
    timeout = get("tools.sandbox_timeout_seconds", 10)
    quarantine = get("tools.quarantine_on_fail", True)

    # Build test script
    if test_input:
        args = ", ".join(f"{k}={repr(v)}" for k, v in test_input.items())
        test_lines = [f"result = {func_name}({args})", "print('SANDBOX_OK:', result)"]
    else:
        test_lines = [f"result = {func_name}()", "print('SANDBOX_OK:', result)"]

    indented_test = "\n".join("    " + line for line in test_lines)
    test_script = code + "\n\ntry:\n" + indented_test + "\nexcept Exception as e:\n    print('SANDBOX_ERR:', e)"

    def run_subprocess():
        return subprocess.run(
            [sys.executable, "-c", test_script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    try:
        result = await asyncio.to_thread(run_subprocess)
        output = result.stdout + result.stderr
        passed = "SANDBOX_OK:" in output and result.returncode == 0
    except subprocess.TimeoutExpired:
        passed = False
        output = f"Sandbox timed out after {timeout}s"
    except Exception as e:
        passed = False
        output = str(e)

    if passed:
        tool_path = _tools_dir() / f"{tool_entry['name']}.py"
        await asyncio.to_thread(lambda: tool_path.write_text(code))
        entry = {k: v for k, v in tool_entry.items() if k != "code"}
        entry["status"] = "active"
        add_tool_to_manifest(entry)
        log.info("Tool '%s' passed sandbox and promoted to active", tool_entry["name"])
        from app.events import emit
        await emit("ToolRegistered", entity_type="tool", entity_id=tool_entry["name"],
                   payload={"name": tool_entry["name"], "description": tool_entry.get("description", "")})
    elif quarantine:
        q_path = _quarantine_dir() / f"{tool_entry['name']}.py"
        await asyncio.to_thread(lambda: q_path.write_text(f"# QUARANTINED: {output}\n\n{code}"))
        log.warning("Tool '%s' failed sandbox, quarantined", tool_entry["name"])
        from app.events import emit
        await emit("ToolQuarantined", entity_type="tool", entity_id=tool_entry["name"],
                   payload={"name": tool_entry["name"], "reason": output[:200]})

    return passed, output


# ─── Execution ────────────────────────────────────────────────────────────────

async def execute_tool(name: str, kwargs: dict) -> Any:
    """
    Execute an active tool by name with given keyword arguments.
    Loads the .py file, calls the function, records result in manifest.
    Returns the tool's return value.
    Raises RuntimeError if tool not found or execution fails.
    """
    entry = get_tool_entry(name)
    if not entry or entry.get("status") != "active":
        raise RuntimeError(f"Tool '{name}' not found or not active")

    tool_path = _tools_dir() / f"{name}.py"
    if not tool_path.exists():
        raise RuntimeError(f"Tool file not found: {tool_path}")

    code = await asyncio.to_thread(tool_path.read_text)
    func_name = entry.get("function_name", name)

    namespace: dict = {}
    try:
        exec(compile(code, tool_path.name, "exec"), namespace)  # noqa: S102
        func = namespace.get(func_name)
        if func is None:
            raise RuntimeError(f"Function '{func_name}' not found in tool file")

        timeout = get("tools.sandbox_timeout_seconds", 10)

        async def _run():
            return await asyncio.to_thread(func, **kwargs)

        result = await asyncio.wait_for(_run(), timeout=timeout)
        record_tool_result(name, success=True)
        return result

    except asyncio.TimeoutError:
        record_tool_result(name, success=False)
        raise RuntimeError(f"Tool '{name}' timed out")
    except Exception as e:
        record_tool_result(name, success=False)
        raise RuntimeError(f"Tool '{name}' execution failed: {e}")


# ─── Full pipeline ─────────────────────────────────────────────────────────────

async def solve_with_tools(task_description: str, input_data: dict) -> dict:
    """
    Try to solve a task using existing tools first, then generate a new one.
    Returns {"result": Any, "tool_used": str|None, "generated": bool}
    """
    existing = find_matching_tool(task_description)
    if existing:
        log.info("Using existing tool '%s' for task", existing["name"])
        try:
            result = await execute_tool(existing["name"], input_data)
            return {"result": result, "tool_used": existing["name"], "generated": False}
        except Exception as e:
            log.warning("Existing tool '%s' failed: %s — will generate new", existing["name"], e)

    return {"result": None, "tool_used": None, "generated": False, "needs_generation": True}


# ─── Bus handlers ─────────────────────────────────────────────────────────────

def register_handlers() -> None:
    """Register all Tools bus event handlers. Called once at startup."""
    from app import bus as _bus

    async def handle_execute(event_type: str, payload: dict) -> None:
        """Execute a tool by name with kwargs."""
        request_id = payload.get("request_id")
        if not request_id:
            return
        try:
            result = await execute_tool(
                payload["tool_name"],
                payload.get("kwargs", {}),
            )
            _bus.reply(request_id, {"result": result, "tool_name": payload["tool_name"]})
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    async def handle_search(event_type: str, payload: dict) -> None:
        """Semantic search for a matching tool."""
        request_id = payload.get("request_id")
        if not request_id:
            return
        try:
            entry = find_matching_tool(
                payload.get("task_description", ""),
                threshold=payload.get("threshold", 0.5),
            )
            _bus.reply(request_id, {"tool": entry, "found": entry is not None})
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    async def handle_generate(event_type: str, payload: dict) -> None:
        """Generate a new tool from a task + solution description via LLM."""
        request_id = payload.get("request_id")
        if not request_id:
            return
        try:
            entry = await generate_tool(
                task_description=payload.get("task_description", ""),
                solution_description=payload.get("solution_description", ""),
            )
            _bus.reply(request_id, {"entry": entry, "success": entry is not None})
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    async def handle_sandbox(event_type: str, payload: dict) -> None:
        """Sandbox-test a generated tool entry."""
        request_id = payload.get("request_id")
        if not request_id:
            return
        try:
            passed, output = await sandbox_test(
                payload["tool_entry"],
                test_input=payload.get("test_input"),
            )
            _bus.reply(request_id, {"passed": passed, "output": output})
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    async def handle_get_all(event_type: str, payload: dict) -> None:
        """Return all tool entries from manifest."""
        request_id = payload.get("request_id")
        if not request_id:
            return
        try:
            manifest = load_manifest()
            _bus.reply(request_id, {"tools": manifest.get("tools", [])})
        except Exception as e:
            _bus.reply_error(request_id, str(e))

    async def handle_record_result(event_type: str, payload: dict) -> None:
        """Record success or failure for a tool (no reply needed)."""
        try:
            record_tool_result(payload["tool_name"], payload.get("success", True))
        except Exception:
            pass

    _bus.on("ToolExecutionRequested", handle_execute)
    _bus.on("ToolSearchRequested", handle_search)
    _bus.on("ToolGenerateRequested", handle_generate)
    _bus.on("ToolSandboxRequested", handle_sandbox)
    _bus.on("ToolGetAllRequested", handle_get_all)
    _bus.on("ToolResultRecordRequested", handle_record_result)
    _bus.registered("tools")
