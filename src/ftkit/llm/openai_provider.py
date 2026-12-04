"""OpenAI provider (Chat Completions). Set ``LLM_MODEL`` to the model you want to use."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from ftkit.llm.base import ChatMessage, ChatResult, LLMProvider, ToolCall, ToolSpec


class OpenAIProvider(LLMProvider):
    name = "openai"
    default_model = "gpt-5-mini"

    def __init__(self, model: str | None = None, client: Any | None = None) -> None:
        super().__init__(model)
        if client is None:
            import openai  # optional dependency

            client = openai.OpenAI()  # reads OPENAI_API_KEY
        self._client = client

    @staticmethod
    def _messages(messages: list[ChatMessage], system: str | None) -> list[dict[str, str]]:
        out = [{"role": "system", "content": system}] if system else []
        return out + [{"role": m["role"], "content": m["content"]} for m in messages]

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
        json_schema: dict[str, Any] | None = None,
    ) -> ChatResult:
        params: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(messages, system),
            "max_completion_tokens": max_tokens,
        }
        if tools:
            params["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ]
        if json_schema:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": json_schema, "strict": True},
            }
        response = self._client.chat.completions.create(**params)
        choice = response.choices[0]
        calls = [
            ToolCall(id=c.id, name=c.function.name, arguments=json.loads(c.function.arguments or "{}"))
            for c in (choice.message.tool_calls or [])
        ]
        return ChatResult(
            text=choice.message.content or "",
            tool_calls=calls,
            stop_reason=choice.finish_reason,
            model=response.model,
        )

    def stream(
        self, messages: list[ChatMessage], *, system: str | None = None, max_tokens: int = 1024
    ) -> Iterator[str]:
        stream = self._client.chat.completions.create(
            model=self.model,
            messages=self._messages(messages, system),
            max_completion_tokens=max_tokens,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
