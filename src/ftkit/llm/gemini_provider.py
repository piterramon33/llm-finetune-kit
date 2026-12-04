"""Google Gemini provider (``google-genai`` SDK). Set ``LLM_MODEL`` to the model you want.

Tool calling is not implemented in the core for Gemini; the judge does not need it.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from ftkit.llm.base import ChatMessage, ChatResult, LLMProvider, ToolSpec


class GeminiProvider(LLMProvider):
    name = "gemini"
    default_model = "gemini-2.5-flash"

    def __init__(self, model: str | None = None, client: Any | None = None) -> None:
        super().__init__(model)
        if client is None:
            from google import genai  # optional dependency

            client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self._client = client

    @staticmethod
    def _contents(messages: list[ChatMessage]) -> list[dict[str, Any]]:
        return [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
        ]

    @staticmethod
    def _config(system: str | None, max_tokens: int, json_mode: bool) -> dict[str, Any]:
        config: dict[str, Any] = {"max_output_tokens": max_tokens}
        if system:
            config["system_instruction"] = system
        if json_mode:
            config["response_mime_type"] = "application/json"
        return config

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
        json_schema: dict[str, Any] | None = None,
    ) -> ChatResult:
        if tools:
            raise NotImplementedError("tool calling is not implemented for the gemini provider")
        response = self._client.models.generate_content(
            model=self.model,
            contents=self._contents(messages),
            config=self._config(system, max_tokens, json_schema is not None),
        )
        return ChatResult(text=response.text or "", model=self.model)

    def stream(
        self, messages: list[ChatMessage], *, system: str | None = None, max_tokens: int = 1024
    ) -> Iterator[str]:
        for chunk in self._client.models.generate_content_stream(
            model=self.model,
            contents=self._contents(messages),
            config=self._config(system, max_tokens, False),
        ):
            if chunk.text:
                yield chunk.text
