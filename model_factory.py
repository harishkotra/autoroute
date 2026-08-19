"""Model factory — creates Agno Model instances from provider configs.

Each provider has its own model class with slightly different parameters.
This module bridges config.yaml provider entries to the right Agno model.
"""

from typing import Any, Dict, Optional

from agno.models.base import Model


def resolve_model_string(model_string: str,
                         providers: Dict[str, Any],
                         default_provider: str = "openai") -> Model:
    """Resolve a model string like 'openai:gpt-4o' to a Model instance.

    Uses the provider's config to set API keys and base URLs.
    """
    if ":" not in model_string:
        model_string = f"{default_provider}:{model_string}"

    provider_name, model_id = model_string.split(":", 1)
    provider_cfg = providers.get(provider_name, {})

    return create_model(
        provider=provider_name,
        model_id=model_id,
        api_key=provider_cfg.get("api_key"),
        base_url=provider_cfg.get("base_url"),
        host=provider_cfg.get("host"),
    )


def create_model(provider: str, model_id: str,
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 host: Optional[str] = None) -> Model:
    """Create an Agno Model from provider name + model ID + optional params."""
    provider = provider.lower().strip()

    if provider in ("openai",):
        from agno.models.openai import OpenAIChat
        kwargs = {"id": model_id}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAIChat(**kwargs)

    elif provider in ("anthropic",):
        from agno.models.anthropic import Claude
        kwargs = {"id": model_id}
        if api_key:
            kwargs["api_key"] = api_key
        return Claude(**kwargs)

    elif provider in ("google", "gemini"):
        from agno.models.google import Gemini
        kwargs = {"id": model_id}
        if api_key:
            kwargs["api_key"] = api_key
        return Gemini(**kwargs)

    elif provider in ("ollama",):
        from agno.models.ollama import Ollama
        kwargs = {"id": model_id}
        if host:
            kwargs["host"] = host
        if api_key:
            kwargs["api_key"] = api_key
        return Ollama(**kwargs)

    elif provider in ("lmstudio",):
        from agno.models.lmstudio import LMStudio
        kwargs = {"id": model_id}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        return LMStudio(**kwargs)

    elif provider in ("openai_compatible", "openai-compatible"):
        # Generic OpenAI-compatible endpoint (vLLM, TGI, etc.)
        from agno.models.openai import OpenAIChat
        kwargs = {"id": model_id}
        if api_key:
            kwargs["api_key"] = api_key
        else:
            kwargs["api_key"] = "no-key-required"
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAIChat(**kwargs)

    else:
        # Fallback to Agno's built-in resolver
        from agno.models.utils import get_model as agno_get_model
        return agno_get_model(f"{provider}:{model_id}")