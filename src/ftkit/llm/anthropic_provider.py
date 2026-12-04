"""Anthropic (Claude) provider, the default.

Defaults to ``claude-sonnet-5-5``. On that model ``temperature``/``top_p``, forced
``tool_choice`` and disabled thinking are rejected, so none of them is sent. Refusals arrive
as ``stop_reason == "refusal"`` and are raised as :class:`LLMRefusalError`.

Server-side refusal fallbacks are on by default (``ANTHROPIC_FALLBACKS=default``): the API
re-runs a declined request on a fallback model inside the same call. Set
``ANTHROPIC_FALLBACKS=off`` to disable (for example on a proxy that rejects beta fields).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from ftkit.llm.base import ChatMessage, ChatResult, LLMProvider, LLMRefusalError, ToolCall, ToolSpec

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    default_model = "claude-sonnet-5-5"

    def __init__(self, model: str | None = None, client: Any | None = None) -> None:
        super().__init__(model)
        if client is None:
            import anthropic  # optional dependency

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY (or an `ant auth` profile)
        self._client = client
        self.fallbacks = os.getenv("ANTHROPIC_FALLBACKS", "default").strip().lower()

    def _params(
        self,
        messages: list[ChatMessage],
        system: str | None,
        max_tokens: int,
        tools: list[ToolSpec] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        }
        if system:
            params["system"] = system
        if tools:
            params["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools
            ]
        if json_schema:
            params["output_config"] = {"format": {"type": "json_schema", "schema": json_schema}}
        if self.fallbacks != "off":
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        return params

    def _messages_api(self) -> Any:
        return self._client.beta.messages if self.fallbacks != "off" else self._client.messages

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
        json_schema: dict[str, Any] | None = None,
    ) -> ChatResult:
        response = self._messages_api().create(
            **self._params(messages, system, max_tokens, tools, json_schema)
        )
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMRefusalError(f"Anthropic declined the request (category={category})")
        text = "".join(block.text for block in response.content if block.type == "text")
        calls = [
            ToolCall(id=block.id, name=block.name, arguments=dict(block.input))
            for block in response.content
            if block.type == "tool_use"
        ]
        return ChatResult(text=text, tool_calls=calls, stop_reason=response.stop_reason, model=response.model)

    def stream(
        self, messages: list[ChatMessage], *, system: str | None = None, max_tokens: int = 1024
    ) -> Iterator[str]:
        with self._messages_api().stream(**self._params(messages, system, max_tokens)) as stream:
            yield from stream.text_stream
