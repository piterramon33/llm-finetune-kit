"""Provider registry. Providers are registered as ``module:Class`` strings and imported lazily,
so an SDK is only needed when its provider is actually used. Extensions (for example a Pro
package) can add providers with :func:`register_provider`."""

from __future__ import annotations

import importlib
import os

from ftkit.llm.base import LLMProvider

_REGISTRY: dict[str, str] = {
    "anthropic": "ftkit.llm.anthropic_provider:AnthropicProvider",
    "openai": "ftkit.llm.openai_provider:OpenAIProvider",
    "gemini": "ftkit.llm.gemini_provider:GeminiProvider",
    "ollama": "ftkit.llm.ollama_provider:OllamaProvider",
    "fake": "ftkit.llm.fake:FakeProvider",
}

DEFAULT_PROVIDER = "anthropic"


def register_provider(name: str, target: str) -> None:
    """Register ``name`` -> ``"package.module:ClassName"`` (a subclass of LLMProvider)."""
    if ":" not in target:
        raise ValueError("target must look like 'package.module:ClassName'")
    _REGISTRY[name] = target


def available_providers() -> list[str]:
    return sorted(_REGISTRY)


def get_provider(name: str | None = None, model: str | None = None, **kwargs: object) -> LLMProvider:
    """Build a provider. Falls back to ``LLM_PROVIDER`` / ``LLM_MODEL`` env vars, then defaults."""
    name = (name or os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    model = model or os.getenv("LLM_MODEL") or None
    if name not in _REGISTRY:
        raise ValueError(f"unknown LLM provider {name!r}; choose from {available_providers()}")
    module_name, cls_name = _REGISTRY[name].split(":")
    cls = getattr(importlib.import_module(module_name), cls_name)
    provider = cls(model=model, **kwargs)
    if not isinstance(provider, LLMProvider):
        raise TypeError(f"{_REGISTRY[name]} is not an LLMProvider")
    return provider
