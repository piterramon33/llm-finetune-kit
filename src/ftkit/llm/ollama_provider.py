"""Ollama provider over its local REST API (``OLLAMA_BASE_URL``, default localhost:11434).

Useful both as a local judge and to chat with the GGUF this kit exports.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

from ftkit.llm.base import ChatMessage, ChatResult, LLMError, LLMProvider, ToolCall, ToolSpec


class OllamaProvider(LLMProvider):
    name = "ollama"
    default_model = "qwen2.5:7b-instruct"

    def __init__(self, model: str | None = None, client: httpx.Client | None = None, timeout: float = 120.0):
        super().__init__(model)
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout)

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
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(messages, system),
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        if json_schema:
            body["format"] = json_schema
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ]
        response = self._client.post("/api/chat", json=body)
        if response.status_code >= 400:
            raise LLMError(f"ollama returned HTTP {response.status_code}: {response.text[:200]}")
        message = response.json().get("message", {})
        calls = [
            ToolCall(
                id=f"call_{i}", name=c["function"]["name"], arguments=c["function"].get("arguments") or {}
            )
            for i, c in enumerate(message.get("tool_calls") or [])
        ]
        return ChatResult(text=message.get("content", ""), tool_calls=calls, model=self.model)

    def stream(
        self, messages: list[ChatMessage], *, system: str | None = None, max_tokens: int = 1024
    ) -> Iterator[str]:
        body = {
            "model": self.model,
            "messages": self._messages(messages, system),
            "stream": True,
            "options": {"num_predict": max_tokens},
        }
        with self._client.stream("POST", "/api/chat", json=body) as response:
            for line in response.iter_lines():
                if line:
                    chunk = json.loads(line)
                    text = chunk.get("message", {}).get("content")
                    if text:
                        yield text
