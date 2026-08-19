"""Configuration loader — reads config.yaml + environment variables."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from YAML file with ${ENV_VAR} substitution."""
    load_dotenv()

    if path is None:
        path = str(Path(__file__).parent / "config.yaml")

    with open(path) as f:
        raw = f.read()

    # Substitute ${ENV_VAR} or ${ENV_VAR:-default}
    def _substitute(match):
        expr = match.group(1)
        if ":-" in expr:
            var, default = expr.split(":-", 1)
            return os.environ.get(var.strip(), default.strip())
        return os.environ.get(expr.strip(), "")

    import re
    resolved = re.sub(r"\$\{([^}]+)\}", _substitute, raw)
    config = yaml.safe_load(resolved)

    # Validate required API keys based on configured providers
    providers = config.get("providers", {})
    default_provider = providers.get("default", "openai")

    routing = config.get("routing", {})

    # Fill in eval model defaults from default provider if not specified
    if not routing.get("eval_model_provider"):
        routing["eval_model_provider"] = default_provider
    if not routing.get("eval_model_id"):
        routing["eval_model_id"] = providers.get(default_provider, {}).get("model", "gpt-4o-mini")

    config["routing"] = routing

    return config