"""Provider-neutral LLM interface used by the LLM-as-judge (and anything Pro layers on).

Messages are plain dicts: ``{"role": "user" | "assistant", "content": str}``. The system
prompt is passed separately because every provider treats it differently.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

ChatMessage = dict[str, str]


class LLMError(RuntimeError):
    """Raised for provider failures the caller should record rather than crash on."""


class LLMRefusalError(LLMError):
    """The provider declined to answer (e.g. Anthropic ``stop_reason == "refusal"``)."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema for the arguments


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatResult:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str | None = None
    model: str | None = None


class LLMProvider(ABC):
    name: str = "base"
    default_model: str = ""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or self.default_model

    @abstractmethod
    def chat(
        self,
        messages: list[ChatMessage],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
        json_schema: dict[str, Any] | None = None,
    ) -> ChatResult:
        """One completion. ``json_schema`` asks for a JSON object matching the schema."""

    @abstractmethod
    def stream(
        self, messages: list[ChatMessage], *, system: str | None = None, max_tokens: int = 1024
    ) -> Iterator[str]:
        """Yield text deltas."""
