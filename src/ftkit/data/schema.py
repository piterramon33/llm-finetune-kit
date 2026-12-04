"""Record schema shared by every pipeline stage."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Role = Literal["system", "user", "assistant"]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Role
    content: str

    @field_validator("content")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message content must not be empty")
        return value


class Conversation(BaseModel):
    """One supervised example: an optional system turn, alternating user/assistant turns,
    ending with the assistant reply the model should learn."""

    model_config = ConfigDict(extra="forbid")

    id: str
    messages: list[Message]
    intent: str = "unknown"
    escalate: bool = False
    template_id: str | None = None
    facts: list[str] = Field(default_factory=list)  # substrings a correct reply must contain
    source: str = "synthetic"

    @model_validator(mode="after")
    def _check_turns(self) -> Conversation:
        msgs = self.messages
        if not msgs:
            raise ValueError("conversation has no messages")
        body = msgs[1:] if msgs[0].role == "system" else msgs
        if any(m.role == "system" for m in body):
            raise ValueError("only the first message may be a system message")
        if len(body) < 2:
            raise ValueError("need at least one user and one assistant turn")
        for i, m in enumerate(body):
            expected = "user" if i % 2 == 0 else "assistant"
            if m.role != expected:
                raise ValueError(f"turn {i} should be {expected!r}, got {m.role!r}")
        if body[-1].role != "assistant":
            raise ValueError("conversation must end with an assistant turn")
        return self

    @property
    def group_key(self) -> str:
        return self.template_id or self.id

    def prompt_messages(self) -> list[dict[str, str]]:
        return [m.model_dump() for m in self.messages[:-1]]

    def completion_messages(self) -> list[dict[str, str]]:
        return [self.messages[-1].model_dump()]
