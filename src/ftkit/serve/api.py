"""FastAPI inference endpoint.

The store policy (system prompt) is built server-side; clients send only user/assistant
turns plus optional order/product ``context``, so a client cannot rewrite the policy.
The ``[ESCALATE: ...]`` marker is parsed out of the reply into structured fields.
"""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from ftkit.inference.generator import ChatGenerator
from ftkit.prompts import DEFAULT_STORE_NAME, build_system_prompt, parse_reply

ModelArm = Literal["base", "finetuned"]


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[Turn] = Field(min_length=1, max_length=40)
    model: ModelArm = "finetuned"
    context: str | None = Field(default=None, max_length=4000)
    max_new_tokens: int | None = Field(default=None, ge=1, le=1024)

    @field_validator("messages")
    @classmethod
    def _last_is_user(cls, msgs: list[Turn]) -> list[Turn]:
        if msgs[-1].role != "user":
            raise ValueError("the last message must come from the user")
        return msgs


class ChatResponse(BaseModel):
    model: ModelArm
    reply: str
    escalate: bool
    escalation_reason: str | None
    raw: str


class CompareResponse(BaseModel):
    base: ChatResponse
    finetuned: ChatResponse


def build_prompt(req: ChatRequest, store_name: str) -> list[dict[str, str]]:
    system = {"role": "system", "content": build_system_prompt(store_name, req.context)}
    return [system] + [t.model_dump() for t in req.messages]


def _respond(arm: ModelArm, raw: str) -> ChatResponse:
    parsed = parse_reply(raw)
    return ChatResponse(
        model=arm, reply=parsed.text, escalate=parsed.escalate, escalation_reason=parsed.reason, raw=raw
    )


def create_app(generator: ChatGenerator, store_name: str = DEFAULT_STORE_NAME) -> FastAPI:
    app = FastAPI(title="Support Assistant API", version="0.1.0")

    def run(arm: ModelArm, req: ChatRequest) -> ChatResponse:
        if arm == "finetuned" and not generator.has_adapter:
            raise HTTPException(status_code=409, detail="no fine-tuned adapter is loaded")
        raw = generator.generate(
            [build_prompt(req, store_name)], use_adapter=arm == "finetuned", max_new_tokens=req.max_new_tokens
        )[0]
        return _respond(arm, raw)

    @app.get("/health")
    def health() -> dict[str, object]:
        models = ["base", "finetuned"] if generator.has_adapter else ["base"]
        return {"status": "ok", "models": models}

    @app.post("/v1/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        return run(req.model, req)

    @app.post("/v1/compare", response_model=CompareResponse)
    def compare(req: ChatRequest) -> CompareResponse:
        return CompareResponse(base=run("base", req), finetuned=run("finetuned", req))

    return app
