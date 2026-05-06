"""
Node executors — BaseNode interface and all node type implementations.
Each node receives input_data dict, returns output_data dict.
"""
import asyncio
import json
import logging
from abc import ABC, abstractmethod
from typing import Any
import httpx
from jinja2 import Environment, BaseLoader
from app.events import publish, Event

log = logging.getLogger("ollamaclaw.nodes")
_jinja = Environment(loader=BaseLoader())


class BaseNode(ABC):
    """Base interface for all node executors."""

    node_type: str = "base"

    def __init__(self, node_id: str, config: dict, run_id: str):
        self.node_id = node_id
        self.config = config
        self.run_id = run_id

    @abstractmethod
    async def execute(self, input_data: dict) -> dict:
        """Execute this node. Returns output_data dict."""
        ...

    async def _emit(self, event_type: str, payload: dict = None):
        await publish(Event(
            event_type=event_type,
            run_id=self.run_id,
            node_id=self.node_id,
            source=f"node:{self.node_type}",
            payload=payload or {},
        ))

    def _render_template(self, template_str: str, data: dict) -> str:
        """Render a Jinja2 template string with the given data."""
        try:
            tmpl = _jinja.from_string(template_str)
            return tmpl.render(**data)
        except Exception as e:
            log.warning("Template render failed: %s", e)
            return template_str


# --- trigger.api node ---------------------------------------------------------

class TriggerApiNode(BaseNode):
    """
    Trigger node for API-initiated workflows.
    Simply passes trigger_data through as output.
    config: {} (no config needed)
    input_data: the trigger payload from POST /workflows/{id}/run
    output: same as input_data
    """
    node_type = "trigger.api"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})
        await self._emit("NodeCompleted", {"output": input_data})
        return input_data


# --- llm node -----------------------------------------------------------------

class LLMNode(BaseNode):
    """
    LLM completion node.
    config:
      prompt_template: str -- Jinja2 template, receives input_data as variables
      model_category: str -- which model category to use (default: "agent")
      system_prompt: str -- optional system prompt override
      temperature: float -- default 0.7
      max_tokens: int -- default 2048
      stream: bool -- whether to stream tokens as events (default False)
    output: {"text": str, "model_category": str}
    """
    node_type = "llm"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})

        prompt_template = self.config.get("prompt_template", "{{input}}")
        category = self.config.get("model_category", "agent")
        system_prompt = self.config.get("system_prompt", "You are a helpful assistant.")
        temperature = float(self.config.get("temperature", 0.7))
        max_tokens = int(self.config.get("max_tokens", 2048))
        should_stream = self.config.get("stream", False)

        prompt = self._render_template(prompt_template, input_data)

        try:
            from app import bus
            event_type = "LLMStreamRequested" if should_stream else "LLMCompletionRequested"
            result = await bus.request(event_type, {
                "prompt": prompt,
                "category": category,
                "system_prompt": system_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "run_id": self.run_id,
                "node_id": self.node_id,
            })
            result_text = result["text"]
        except Exception as e:
            await self._emit("NodeFailed", {"error": str(e), "node_type": self.node_type})
            raise

        output = {"text": result_text, "model_category": category}
        await self._emit("NodeCompleted", {"output": output})
        return output


# --- http node ----------------------------------------------------------------

class HTTPNode(BaseNode):
    """
    HTTP request node -- calls any external API.
    config:
      method: str -- GET, POST, PUT, DELETE, PATCH (default: GET)
      url: str -- Jinja2 template
      headers: dict -- optional, values can be Jinja2 templates
      body: dict|str -- optional request body, Jinja2 template if string
      timeout: int -- seconds (default 30)
    output: {"status_code": int, "body": str|dict, "headers": dict}
    """
    node_type = "http"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})

        method = self.config.get("method", "GET").upper()
        url = self._render_template(self.config.get("url", ""), input_data)
        timeout = int(self.config.get("timeout", 30))

        raw_headers = self.config.get("headers", {})
        headers = {k: self._render_template(str(v), input_data) for k, v in raw_headers.items()}

        body = self.config.get("body")
        json_body = None
        content = None
        if isinstance(body, dict):
            json_body = body
        elif isinstance(body, str):
            rendered = self._render_template(body, input_data)
            try:
                json_body = json.loads(rendered)
            except Exception:
                content = rendered.encode()

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.request(
                    method=method,
                    url=url,
                    headers=headers,
                    json=json_body,
                    content=content,
                )
            try:
                resp_body = resp.json()
            except Exception:
                resp_body = resp.text

            output = {
                "status_code": resp.status_code,
                "body": resp_body,
                "headers": dict(resp.headers),
            }
            await self._emit("NodeCompleted", {"output": {"status_code": resp.status_code}})
            return output

        except Exception as e:
            await self._emit("NodeFailed", {"error": str(e), "node_type": self.node_type})
            raise


# --- transform node -----------------------------------------------------------

class TransformNode(BaseNode):
    """
    Data transformation node -- Jinja2 template or Python expression.
    config:
      expression: str -- Jinja2 template (mode=jinja) or Python expression (mode=python)
      mode: str -- "jinja" (default) or "python"
      output_key: str -- key to store result under (default: "result")
    output: {output_key: transformed_value}
    """
    node_type = "transform"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})

        expression = self.config.get("expression", "{{input}}")
        mode = self.config.get("mode", "jinja")
        output_key = self.config.get("output_key", "result")

        try:
            if mode == "python":
                safe_builtins = {"len": len, "str": str, "int": int, "float": float,
                                 "list": list, "dict": dict, "bool": bool, "None": None}
                # intentional restricted eval for transform expressions
                result = eval(expression, {"__builtins__": safe_builtins}, input_data)  # noqa: S307
            else:
                result = self._render_template(expression, input_data)

            output = {output_key: result, **input_data}
            await self._emit("NodeCompleted", {"output": {output_key: str(result)[:200]}})
            return output

        except Exception as e:
            await self._emit("NodeFailed", {"error": str(e), "node_type": self.node_type})
            raise


# --- output node --------------------------------------------------------------

class OutputNode(BaseNode):
    """
    Terminal node -- stores final result on the WorkflowRun.
    config:
      output_key: str -- which input_data key to use as the final result (default: uses all input_data)
    output: input_data (pass-through)
    """
    node_type = "output"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})

        output_key = self.config.get("output_key")
        if output_key and output_key in input_data:
            result = {output_key: input_data[output_key]}
        else:
            result = input_data

        await self._emit("NodeCompleted", {"output": result})
        return result


# --- agent node ---------------------------------------------------------------

class AgentNode(BaseNode):
    """
    Expert agent node — selects best expert and executes task with memory.
    config:
      expert_name: str — optional, force a specific expert
      task_description: str — Jinja2 template for the task
    output: {"result": str, "expert": str, "memories_used": int}
    """
    node_type = "agent"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})

        expert_name = self.config.get("expert_name")
        task_template = self.config.get("task_description", "Complete the following task: {{input}}")
        task_description = self._render_template(task_template, input_data)

        try:
            from app import bus
            output = await bus.request("ExpertTaskRequested", {
                "task_description": task_description,
                "input_data": input_data,
                "expert_name": expert_name,
            })
        except Exception as e:
            await self._emit("NodeFailed", {"error": str(e), "node_type": self.node_type})
            raise

        await self._emit("NodeCompleted", {
            "output": {"expert": output.get("expert"), "memories_used": output.get("memories_used")}
        })
        return output


# --- tool node ----------------------------------------------------------------

class ToolNode(BaseNode):
    """
    Tool execution node — searches registry then executes matching tool.
    config:
      tool_name: str — optional, force a specific tool by name
      task_description: str — used for semantic search if tool_name not set
      input_mapping: dict — maps input_data keys to tool kwargs (optional)
    output: {"result": Any, "tool_used": str}
    """
    node_type = "tool"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})

        tool_name = self.config.get("tool_name")
        task_description = self.config.get("task_description", "")
        input_mapping = self.config.get("input_mapping", {})

        # Map input_data to tool kwargs
        kwargs = {k: input_data.get(v, v) for k, v in input_mapping.items()} if input_mapping else input_data

        try:
            from app import bus

            if tool_name:
                result_payload = await bus.request("ToolExecutionRequested", {
                    "tool_name": tool_name,
                    "kwargs": kwargs,
                })
                output = {"result": result_payload["result"], "tool_used": tool_name}
            else:
                # Semantic search first
                search_reply = await bus.request("ToolSearchRequested", {
                    "task_description": task_description,
                })
                if search_reply["found"]:
                    found_tool = search_reply["tool"]["name"]
                    exec_reply = await bus.request("ToolExecutionRequested", {
                        "tool_name": found_tool,
                        "kwargs": kwargs,
                    })
                    output = {"result": exec_reply["result"], "tool_used": found_tool}
                else:
                    output = {"result": None, "tool_used": None, "message": "No matching tool found"}

        except Exception as e:
            await self._emit("NodeFailed", {"error": str(e), "node_type": self.node_type})
            raise

        await self._emit("NodeCompleted", {"output": {"tool_used": output.get("tool_used")}})
        return output


# --- decision node ------------------------------------------------------------

class DecisionNode(BaseNode):
    """
    LLM-powered routing node — evaluates condition and routes to one branch.
    config:
      prompt: str — Jinja2 template. The LLM response must be one of the branch labels.
      branches: dict — {label: next_node_id} mapping
      model_category: str — default "fast"
    output: input_data merged with {"_branch": chosen_label}
    Note: The engine uses _branch to determine which edge to follow.
    """
    node_type = "decision"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})

        prompt_template = self.config.get("prompt", "Choose one: {{options}}")
        branches = self.config.get("branches", {})
        category = self.config.get("model_category", "fast")

        if not branches:
            log.warning("DecisionNode %s has no branches configured — passing through", self.node_id)
            await self._emit("NodeCompleted", {"output": input_data})
            return {**input_data, "_branch": None}

        # Build prompt with branch options listed
        options_str = ", ".join(branches.keys())
        render_data = {**input_data, "options": options_str, "branches": list(branches.keys())}
        prompt = self._render_template(prompt_template, render_data)
        full_prompt = f"{prompt}\n\nRespond with ONLY one of these exact labels: {options_str}"

        try:
            from app import bus
            response_payload = await bus.request("LLMCompletionRequested", {
                "prompt": full_prompt,
                "category": category,
                "temperature": 0.0,
            })
            response = response_payload["text"]
            # Find which branch label appears in the response
            chosen = None
            response_lower = response.strip().lower()
            for label in branches:
                if label.lower() in response_lower:
                    chosen = label
                    break
            if chosen is None:
                # Default to first branch
                chosen = list(branches.keys())[0]
                log.warning("DecisionNode: LLM response '%s' matched no branch, defaulting to '%s'", response[:50], chosen)
        except Exception as e:
            await self._emit("NodeFailed", {"error": str(e), "node_type": self.node_type})
            raise

        output = {**input_data, "_branch": chosen}
        await self._emit("NodeCompleted", {"output": {"branch": chosen}})
        return output


# --- parallel node ------------------------------------------------------------

class ParallelNode(BaseNode):
    """
    Fan-out node — signals the engine to execute multiple branches in parallel.
    config:
      targets: list[str] — node IDs to execute in parallel (used by engine for routing)
    output: input_data unchanged (the engine handles the parallel dispatch)
    Note: actual parallel execution is handled by _run_dag via asyncio.gather.
    This node simply passes data through and marks the fan-out point.
    """
    node_type = "parallel"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type, "targets": self.config.get("targets", [])})
        await self._emit("NodeCompleted", {"output": {"fanout": len(self.config.get("targets", []))}})
        return input_data


# --- merge node ---------------------------------------------------------------

class MergeNode(BaseNode):
    """
    Fan-in node — waits for all parallel branches to complete, merges results.
    config:
      wait_for: list[str] — node IDs to wait for (used by engine)
      merge_strategy: str — "dict_merge" (default) or "list"
    output: merged dict of all branch outputs, or list of outputs
    Note: actual waiting is handled by _run_dag. This node receives the merged
    input from all completed branches.
    """
    node_type = "merge"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})
        # input_data arrives already merged by the engine
        strategy = self.config.get("merge_strategy", "dict_merge")
        if strategy == "list":
            output = {"merged": list(input_data.values())}
        else:
            output = input_data  # already a merged dict
        await self._emit("NodeCompleted", {"output": {"keys": list(output.keys())[:5]}})
        return output


# --- human node ---------------------------------------------------------------

class HumanNode(BaseNode):
    """
    Human-in-the-loop node — pauses execution and waits for a human response.
    config:
      prompt: str — message shown to human (Jinja2 template)
      timeout_seconds: int — how long to wait (default: 3600 = 1 hour). 0 = wait forever.
    output: input_data merged with {"human_response": <the response payload>}
    Mechanism: publishes HumanInputRequired event, then polls Redis for HumanResponse event.
    """
    node_type = "human"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})

        prompt_template = self.config.get("prompt", "Please provide input to continue.")
        timeout_secs = int(self.config.get("timeout_seconds", 3600))
        prompt = self._render_template(prompt_template, input_data)

        # Signal that human input is needed
        await self._emit("HumanInputRequired", {
            "prompt": prompt,
            "node_id": self.node_id,
            "run_id": self.run_id,
            "hint": f"POST /runs/{self.run_id}/nodes/{self.node_id}/respond with your response",
        })

        # Poll Redis for HumanResponse event directed at this node
        from app import state
        human_response = None
        poll_interval = 2  # seconds
        elapsed = 0
        last_id = "$"  # Start from "now" — only new events after this node starts

        while timeout_secs == 0 or elapsed < timeout_secs:
            try:
                if state.redis_client:
                    stream_key = f"events:{self.run_id}"
                    # Use XREAD with block=1900ms (just under poll_interval * 1000)
                    results = await state.redis_client.xread(
                        {stream_key: last_id},
                        count=50,
                        block=1900,
                    )
                    if results:
                        for _, messages in results:
                            for msg_id, fields in messages:
                                last_id = msg_id  # advance cursor
                                data_str = fields.get(b"data", fields.get("data", "{}"))
                                if isinstance(data_str, bytes):
                                    data_str = data_str.decode()
                                try:
                                    event_data = json.loads(data_str)
                                except Exception:
                                    continue
                                if (event_data.get("event_type") == "HumanResponse"
                                        and event_data.get("node_id") == self.node_id):
                                    human_response = event_data.get("payload", {}).get("response", {})
                                    break
                        if human_response is not None:
                            break
                else:
                    await asyncio.sleep(poll_interval)
            except asyncio.CancelledError:
                return {**input_data, "human_response": {"cancelled": True}}
            except Exception:
                await asyncio.sleep(poll_interval)

            elapsed += poll_interval

        if human_response is None:
            # Timeout — continue with empty response
            log.warning("HumanNode %s timed out after %ds", self.node_id, timeout_secs)
            human_response = {"timed_out": True}

        output = {**input_data, "human_response": human_response}
        await self._emit("NodeCompleted", {"output": {"has_response": human_response is not None}})
        return output


# --- trigger.schedule node ----------------------------------------------------

class TriggerScheduleNode(BaseNode):
    """
    Schedule trigger node — placeholder for APScheduler-triggered runs.
    When executed directly (e.g. in tests), behaves like TriggerApiNode.
    config:
      cron: str — cron expression (handled by scheduler, not by this node at runtime)
    output: input_data unchanged
    """
    node_type = "trigger.schedule"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})
        await self._emit("NodeCompleted", {"output": input_data})
        return input_data


# --- trigger.event node -------------------------------------------------------

class TriggerEventNode(BaseNode):
    """
    Event trigger node — placeholder for Redis-event-triggered runs.
    When executed directly, behaves like TriggerApiNode.
    config:
      event_type: str — the event type that triggers this workflow
      filter: dict — optional key/value filter on event payload
    output: input_data unchanged
    """
    node_type = "trigger.event"

    async def execute(self, input_data: dict) -> dict:
        await self._emit("NodeStarted", {"node_type": self.node_type})
        await self._emit("NodeCompleted", {"output": input_data})
        return input_data


# --- Node registry ------------------------------------------------------------

NODE_REGISTRY: dict[str, type[BaseNode]] = {
    "trigger.api": TriggerApiNode,
    "trigger.schedule": TriggerScheduleNode,
    "trigger.event": TriggerEventNode,
    "llm": LLMNode,
    "http": HTTPNode,
    "transform": TransformNode,
    "output": OutputNode,
    "agent": AgentNode,
    "tool": ToolNode,
    "decision": DecisionNode,
    "parallel": ParallelNode,
    "merge": MergeNode,
    "human": HumanNode,
}


def get_node(node_id: str, node_type: str, config: dict, run_id: str) -> BaseNode:
    """
    Instantiate the correct node class for the given type.
    Returns a stub node that logs a warning for unknown types.
    """
    cls = NODE_REGISTRY.get(node_type)
    if cls is None:
        _nt = node_type

        class StubNode(BaseNode):
            node_type = _nt  # type: ignore

            async def execute(self, input_data: dict) -> dict:
                log.warning("Stub node executed for type '%s' (not yet implemented)", _nt)
                await self._emit("NodeCompleted", {"output": input_data, "stub": True})
                return input_data

        return StubNode(node_id, config, run_id)
    return cls(node_id, config, run_id)
