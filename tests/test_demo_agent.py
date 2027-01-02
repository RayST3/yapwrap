"""Unit tests for yapwrap.demo using httpx.MockTransport (no network)."""

import json

import httpx
import pytest

from yapwrap.agents import BaseAgent, CallableAgent
from yapwrap.demo import DemoAgent, function_to_tool


def _sse_response(events: list[dict | str]) -> httpx.Response:
    lines = []
    for item in events:
        payload = item if isinstance(item, str) else json.dumps(item)
        lines.append(f"data: {payload}\n\n")
    return httpx.Response(200, text="".join(lines), headers={"content-type": "text/event-stream"})


def test_function_to_tool_schema():
    def schedule(title: str, minutes: int = 15, urgent: bool = False) -> str:
        """Schedule a meeting."""
        return title

    schema = function_to_tool(schedule)
    fn = schema["function"]
    assert fn["name"] == "schedule"
    assert fn["description"] == "Schedule a meeting."
    assert fn["parameters"]["properties"] == {
        "title": {"type": "string"},
        "minutes": {"type": "integer"},
        "urgent": {"type": "boolean"},
    }
    assert fn["parameters"]["required"] == ["title"]


@pytest.mark.asyncio
async def test_demo_agent_streams_text_and_keeps_history():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return _sse_response([
            {"choices": [{"delta": {"content": "Hello "}}]},
            {"choices": [{"delta": {"content": "world."}}]},
            "[DONE]",
        ])

    agent = DemoAgent(
        api_key="test-key",
        base_url="https://example.test/v1",
        model="test-model",
        instructions="You are a test assistant.",
        transport=httpx.MockTransport(handler),
    )
    assert not issubclass(DemoAgent, BaseAgent)
    events = [event async for event in CallableAgent(agent.respond).respond("hi")]
    assert [(e.type, e.content) for e in events] == [("text_delta", "Hello "), ("text_delta", "world.")]
    assert agent.messages == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello world."},
    ]
    assert requests[0]["stream"] is True
    assert requests[0]["model"] == "test-model"


@pytest.mark.asyncio
async def test_demo_agent_executes_sync_and_async_tools():
    calls = 0

    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    async def greet(name: str) -> str:
        """Return a greeting."""
        return f"Hi {name}"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _sse_response([
                {
                    "choices": [{
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "c1", "extra_content": {"google": {"thought_signature": "sig-123"}}, "function": {"name": "add", "arguments": '{"a": 2,'}},
                                {"index": 1, "id": "c2", "function": {"name": "greet", "arguments": '{"name": "Ada"}'}},
                            ]
                        }
                    }]
                },
                {
                    "choices": [{
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": ' "b": 3}'}},
                            ]
                        }
                    }]
                },
                "[DONE]",
            ])
        body = json.loads(request.content)
        assistant_msg = next(m for m in body["messages"] if m["role"] == "assistant")
        assert assistant_msg["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "sig-123"}}
        assert "extra_content" not in assistant_msg["tool_calls"][1]
        tool_msgs = [m for m in body["messages"] if m["role"] == "tool"]
        assert [(m["name"], m["content"]) for m in tool_msgs] == [("add", "5"), ("greet", "Hi Ada")]
        return _sse_response([
            {"choices": [{"delta": {"content": "5 and Hi Ada."}}]},
            "[DONE]",
        ])

    agent = DemoAgent(
        api_key="test-key",
        base_url="https://example.test/v1",
        model="test-model",
        instructions="You are a test assistant.",
        tools=[add, greet],
        transport=httpx.MockTransport(handler),
    )
    events = [event async for event in CallableAgent(agent.respond).respond("add and greet")]
    assert [(e.type, e.name or e.content) for e in events] == [
        ("tool_start", "add"),
        ("tool_end", "add"),
        ("tool_start", "greet"),
        ("tool_end", "greet"),
        ("text_delta", "5 and Hi Ada."),
    ]
    assert calls == 2


def test_function_to_tool_handles_optional_list_and_literal():
    from typing import List, Literal, Optional

    def act(keys: List[str], number: Optional[int] = None, mode: Literal["click", "hover"] = "click") -> str:
        """Perform an action."""
        return mode

    fn = function_to_tool(act)["function"]
    assert fn["parameters"]["properties"] == {
        "keys": {"type": "array", "items": {"type": "string"}},
        "number": {"type": "integer"},
        "mode": {"type": "string", "enum": ["click", "hover"]},
    }
    assert fn["parameters"]["required"] == ["keys"]


