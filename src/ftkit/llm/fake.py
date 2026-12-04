"""Deterministic offline provider for tests and keyless demos. Its outputs mean nothing about
model quality; results produced with it are labelled as such."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

from ftkit.llm.base import ChatMessage, ChatResult, LLMProvider, ToolSpec

Responder = Callable[[list[ChatMessage], str | None], str]


def _placeholder(schema: dict[str, Any]) -> Any:
    kind = schema.get("type")
    if "enum" in schema:
        return schema["enum"][0]
    if kind == "object":
        props = schema.get("properties", {})
        return {k: _placeholder(v) for k, v in props.items()}
    if kind == "integer":
        if "minimum" in schema and "maximum" in schema:
            return (schema["minimum"] + schema["maximum"]) // 2
        return 3
    if kind == "number":
        return 0.5
    if kind == "boolean":
        return False
    if kind == "array":
        return []
    return "fake"


class FakeProvider(LLMProvider):
    name = "fake"
    default_model = "fake-1"

    def __init__(
        self, model: str | None = None, responses: list[str] | None = None, responder: Responder | None = None
    ) -> None:
        super().__init__(model)
        self._responses = list(responses or [])
        self._responder = responder
        self.calls: list[dict[str, Any]] = []

    def _next_text(
        self, messages: list[ChatMessage], system: str | None, json_schema: dict[str, Any] | None
    ) -> str:
        if self._responses:
            return self._responses.pop(0)
        if self._responder:
            return self._responder(messages, system)
        if json_schema:
            return json.dumps(_placeholder(json_schema))
        last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        return f"[fake] {last[:200]}"

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
        json_schema: dict[str, Any] | None = None,
    ) -> ChatResult:
        self.calls.append(
            {"messages": messages, "system": system, "tools": tools, "json_schema": json_schema}
        )
        return ChatResult(
            text=self._next_text(messages, system, json_schema), stop_reason="end_turn", model=self.model
        )

    def stream(
        self, messages: list[ChatMessage], *, system: str | None = None, max_tokens: int = 1024
    ) -> Iterator[str]:
        text = self._next_text(messages, system, None)
        for word in text.split(" "):
            yield word + " "
