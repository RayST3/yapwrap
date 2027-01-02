"""Minimal OpenAI-compatible streaming LLM + Python tool-calling client.

Uses only stdlib + httpx (already a core YapWrap dependency). Works with Gemini's
OpenAI-compatible endpoint, OpenAI, Groq, OpenRouter, vLLM, llama.cpp, and Ollama.
Pass ``agent.respond`` to ``yapwrap.agents.CallableAgent``.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import types
from collections.abc import AsyncIterator, Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, Optional, Union, get_args, get_origin, get_type_hints

from yapwrap.core.events import AgentEvent

if TYPE_CHECKING:
    import httpx

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _schema_for(annotation: Any) -> dict[str, Any]:
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Literal:
        schema: dict[str, Any] = {"enum": list(args)}
        if args and all(isinstance(v, str) for v in args):
            schema["type"] = "string"
        return schema

    if origin in (Union, types.UnionType):
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1:
            return _schema_for(non_none[0])

    if origin in (list, tuple, set):
        return {"type": "array", "items": _schema_for(args[0]) if args else {"type": "string"}}

    if origin is dict:
        return {"type": "object"}

    return {"type": _JSON_TYPES.get(annotation, "string")}


def function_to_tool(fn: Callable[..., Any]) -> dict[str, Any]:
    """Build an OpenAI function-tool schema from a plain Python callable."""
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}
    properties = {}
    required = []
    for name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        properties[name] = _schema_for(hints.get(name, str))
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": (inspect.getdoc(fn) or "").strip(),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


class DemoAgent:
    """Tiny streaming Chat Completions + Python tool-calling client.

    Does not inherit from ``BaseAgent`` — pass ``agent.respond`` to
    ``CallableAgent(agent.respond)``.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: Optional[str],
        instructions: str,
        tools: Sequence[Callable[..., Any]] = (),
        max_turns: int = 20,
        max_tool_rounds: int = 4,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or ""
        self.instructions = instructions
        self.tools = {fn.__name__: fn for fn in tools}
        self._schemas = [function_to_tool(fn) for fn in tools]
        self.max_turns = max_turns
        self.max_tool_rounds = max_tool_rounds
        self._transport = transport
        self._timeout = timeout
        self.messages: list[dict[str, Any]] = []

    async def respond(self, text: str) -> AsyncIterator[AgentEvent]:
        import httpx

        self.messages.append({"role": "user", "content": text})
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        url = f"{self.base_url}/chat/completions"

        async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
            for _ in range(self.max_tool_rounds + 1):
                messages = [{"role": "system", "content": self.instructions}] if self.instructions else []
                messages.extend(self.messages)
                payload: dict[str, Any] = {"model": self.model, "messages": messages, "stream": True}
                if self._schemas:
                    payload["tools"] = self._schemas

                content_parts: list[str] = []
                tool_calls: dict[int, dict[str, Any]] = {}

                async with client.stream("POST", url, headers=headers, json=payload) as response:
                    if response.is_error:
                        body = (await response.aread()).decode("utf-8", errors="replace")
                        raise RuntimeError(f"LLM API {response.status_code}: {body[:500]}")
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if not data or data == "[DONE]":
                            break
                        choices = json.loads(data).get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if isinstance(piece, str) and piece:
                            content_parts.append(piece)
                            yield AgentEvent.text(piece)
                        for tc in delta.get("tool_calls") or []:
                            slot = tool_calls.setdefault(
                                tc.get("index", 0), {"id": "", "name": "", "arguments": ""}
                            )
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            if tc.get("extra_content") is not None:
                                slot["extra_content"] = tc["extra_content"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["arguments"] += fn["arguments"]

                assistant_text = "".join(content_parts)
                if not tool_calls:
                    if assistant_text:
                        self.messages.append({"role": "assistant", "content": assistant_text})
                    break

                ordered = [tool_calls[idx] for idx in sorted(tool_calls)]
                self.messages.append({
                    "role": "assistant",
                    "content": assistant_text or None,
                    "tool_calls": [
                        {
                            "id": call["id"] or f"call_{idx}",
                            "type": "function",
                            "function": {"name": call["name"], "arguments": call["arguments"]},
                            **({"extra_content": call["extra_content"]} if "extra_content" in call else {}),
                        }
                        for idx, call in enumerate(ordered)
                    ],
                })

                for idx, call in enumerate(ordered):
                    call_id = call["id"] or f"call_{idx}"
                    name = call["name"]
                    fn = self.tools.get(name)
                    try:
                        parsed_args = json.loads(call["arguments"]) if call["arguments"].strip() else {}
                    except json.JSONDecodeError:
                        parsed_args = {"raw": call["arguments"]}
                    yield AgentEvent.tool_start(name, parsed_args)

                    if fn is None:
                        result = f"Error: unknown tool '{name}'"
                    else:
                        try:
                            args = json.loads(call["arguments"]) if call["arguments"].strip() else {}
                            raw = await fn(**args) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, **args)
                            result = raw if isinstance(raw, str) else json.dumps(raw)
                        except Exception as exc:
                            result = f"Error running {name}: {exc}"

                    yield AgentEvent.tool_end(name, result)
                    self.messages.append(
                        {"role": "tool", "tool_call_id": call_id, "name": name, "content": result}
                    )

        limit = self.max_turns * 2
        if limit > 0 and len(self.messages) > limit:
            self.messages = self.messages[-limit:]
            while self.messages and self.messages[0].get("role") == "tool":
                self.messages.pop(0)
