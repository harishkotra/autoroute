"""Agent profiles — the roster of available worker agents."""

AGENT_PROFILES = {
    "fast_drafter": {
        "model": "openai:gpt-4o-mini",
        "strength": "speed, cost efficiency, simple tasks",
        "weakness": "complex reasoning, nuanced writing",
        "cost_tier": 1,   # 1 = cheapest
        "speed_tier": 5,  # 5 = fastest
    },
    "balanced_worker": {
        "model": "openai:gpt-4o",
        "strength": "general tasks, good reasoning",
        "weakness": "deep technical depth",
        "cost_tier": 3,
        "speed_tier": 3,
    },
    "deep_thinker": {
        "model": "anthropic:claude-sonnet-4-6",
        "strength": "complex reasoning, long-form, nuance",
        "weakness": "slower, more expensive",
        "cost_tier": 4,
        "speed_tier": 2,
    },
    "creative_specialist": {
        "model": "anthropic:claude-opus-4-6",
        "strength": "creative tasks, storytelling, ideation",
        "weakness": "factual precision, structured data",
        "cost_tier": 5,
        "speed_tier": 1,
    },
    "local_runner": {
        "model": "ollama:llama3.1",
        "strength": "privacy, offline, no API cost",
        "weakness": "reasoning quality varies by model",
        "cost_tier": 0,
        "speed_tier": 3,
    },
}


def get_profile_names() -> list[str]:
    """Return sorted list of profile names."""
    return list(AGENT_PROFILES.keys())


def get_profile(agent_id: str) -> dict:
    """Get a single profile by agent_id."""
    if agent_id not in AGENT_PROFILES:
        raise KeyError(f"Unknown agent profile: {agent_id}. "
                       f"Available: {get_profile_names()}")
    return AGENT_PROFILES[agent_id]