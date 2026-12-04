from __future__ import annotations

from types import SimpleNamespace

import pytest

from ftkit.llm import LLMRefusalError, ToolSpec, available_providers, get_provider, register_provider
from ftkit.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider
from ftkit.llm.fake import FakeProvider
from ftkit.llm.openai_provider import OpenAIProvider


def test_registry_lists_all_providers() -> None:
    assert available_providers() == ["anthropic", "fake", "gemini", "ollama", "openai"]


def test_get_provider_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("LLM_MODEL", "fake-xl")
    p = get_provider()
    assert isinstance(p, FakeProvider) and p.model == "fake-xl"


def test_unknown_provider_raises() -> None:
    with pytest.raises(ValueError, match="unknown LLM provider"):
        get_provider("nope")


def test_register_custom_provider() -> None:
    register_provider("fake2", "ftkit.llm.fake:FakeProvider")
    assert isinstance(get_provider("fake2"), FakeProvider)
    with pytest.raises(ValueError):
        register_provider("bad", "no_colon")


def test_fake_stream_and_echo() -> None:
    p = FakeProvider()
    assert p.chat([{"role": "user", "content": "hello"}]).text == "[fake] hello"
    assert "".join(p.stream([{"role": "user", "content": "a b"}])).strip() == "[fake] a b"


class _FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def _anthropic_client(response):
    msgs, beta_msgs = _FakeMessages(response), _FakeMessages(response)
    return SimpleNamespace(messages=msgs, beta=SimpleNamespace(messages=beta_msgs)), msgs, beta_msgs


def _resp(content, stop_reason="end_turn"):
    return SimpleNamespace(
        content=content, stop_reason=stop_reason, model="claude-sonnet-5-5", stop_details=None
    )


def test_anthropic_defaults_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_FALLBACKS", raising=False)
    client, plain, beta = _anthropic_client(_resp([SimpleNamespace(type="text", text='{"a": 1}')]))
    p = AnthropicProvider(client=client)
    assert p.model == "claude-sonnet-5-5"
    result = p.chat([{"role": "user", "content": "hi"}], system="sys", json_schema={"type": "object"})
    assert result.text == '{"a": 1}'
    kw = beta.kwargs
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["system"] == "sys"
    assert kw["output_config"] == {"format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert "temperature" not in kw and "tool_choice" not in kw and "thinking" not in kw
    assert plain.kwargs is None


def test_anthropic_fallbacks_off_and_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_FALLBACKS", "off")
    block = SimpleNamespace(type="tool_use", id="tu_1", name="lookup", input={"order": "LG-1"})
    client, plain, beta = _anthropic_client(_resp([block], stop_reason="tool_use"))
    p = AnthropicProvider(client=client)
    tool = ToolSpec(
        "lookup", "Look up an order", {"type": "object", "properties": {"order": {"type": "string"}}}
    )
    result = p.chat([{"role": "user", "content": "x"}], tools=[tool])
    assert result.tool_calls[0].name == "lookup" and result.tool_calls[0].arguments == {"order": "LG-1"}
    assert plain.kwargs["tools"][0]["input_schema"]["type"] == "object"
    assert "betas" not in plain.kwargs and beta.kwargs is None


def test_anthropic_refusal_raises() -> None:
    client, _, _ = _anthropic_client(_resp([], stop_reason="refusal"))
    with pytest.raises(LLMRefusalError):
        AnthropicProvider(client=client).chat([{"role": "user", "content": "x"}])


def test_openai_maps_json_schema_and_tools() -> None:
    message = SimpleNamespace(
        content="ok",
        tool_calls=[SimpleNamespace(id="c1", function=SimpleNamespace(name="f", arguments='{"x": 1}'))],
    )
    response = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], model="m")
    completions = _FakeMessages(response)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    p = OpenAIProvider(model="m", client=client)
    out = p.chat(
        [{"role": "user", "content": "q"}],
        system="s",
        json_schema={"type": "object"},
        tools=[ToolSpec("f", "d", {"type": "object"})],
    )
    assert out.text == "ok" and out.tool_calls[0].arguments == {"x": 1}
    kw = completions.kwargs
    assert kw["messages"][0] == {"role": "system", "content": "s"}
    assert kw["response_format"]["json_schema"]["strict"] is True
    assert kw["tools"][0]["function"]["name"] == "f"
