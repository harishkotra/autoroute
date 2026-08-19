"""Team assembly — builds the AutoRoute Team with router + workers.

The Team runs in ``coordinate`` mode. The team leader (router model)
delegates tasks to worker members, then evaluates their output and
decides whether to accept or hand off to another agent.
"""

from typing import Any, Dict

from agno.team.mode import TeamMode
from agno.team.team import Team

from agents.profiles import AGENT_PROFILES, get_profile_names
from agents.worker import make_worker_agent
from model_factory import create_model


def build_team(config: Dict[str, Any]) -> Team:
    """Assemble the full AutoRoute Team."""
    providers = config.get("providers", {})
    routing = config.get("routing", {})
    default_provider = providers.get("default", "openai")

    threshold = routing.get("threshold", 0.75)
    handoff_budget = routing.get("handoff_budget", 3)
    eval_provider = routing.get("eval_model_provider", default_provider)
    eval_model_id = routing.get("eval_model_id", "gpt-4o-mini")

    # Resolve eval model config (stored in session_state for tools)
    eval_provider_cfg = providers.get(eval_provider, providers.get(default_provider, {}))

    # Create all worker agents
    workers = [make_worker_agent(name, providers) for name in get_profile_names()]

    # Team (router) model — cheap model for routing decisions
    router_provider_cfg = providers.get(default_provider, {})
    router_model = create_model(
        provider=default_provider,
        model_id=router_provider_cfg.get("model", "gpt-4o-mini"),
        api_key=router_provider_cfg.get("api_key"),
        base_url=router_provider_cfg.get("base_url"),
    )

    # Build profile summary for team instructions
    profile_lines = []
    for name, profile in AGENT_PROFILES.items():
        profile_lines.append(
            f"  - {name}: model={profile['model']}, "
            f"strength='{profile['strength']}', "
            f"weakness='{profile['weakness']}', "
            f"cost_tier={profile['cost_tier']}, speed_tier={profile['speed_tier']}"
        )
    profile_descriptions = "\n".join(profile_lines)

    instructions = f"""You are the AutoRoute routing orchestrator. You manage a team of
worker agents that can fire themselves and hand off tasks.

AVAILABLE WORKERS:
{profile_descriptions}

--- YOUR JOB ---

1. When you receive a NEW task:
   - Classify the task type: creative / analytical / factual / technical / conversational
   - Select the BEST starting agent from the roster
   - Delegate the task to that agent using the delegate_task_to_<name> tool
   - Include the task classification in your delegation instructions

2. CHOOSING THE STARTING AGENT (guidelines):
   - Simple/factual tasks, short answers → fast_drafter (cheap, fast)
   - General reasoning, analysis → balanced_worker
   - Deep technical/analytical → deep_thinker
   - Creative/storytelling/writing → creative_specialist
   - Privacy/local only → local_runner
   - When in doubt → balanced_worker

3. AFTER A MEMBER RETURNS:
   - Read the member's response carefully
   - Look for the meta-note at the end like:
     [ Agent: name | Score: X.X | Handoffs: N | Status: ACCEPTED/FIRED ]
   - If Status is "FIRED":
     * The agent evaluated its own output and decided it wasn't good enough
     * It recommended a next agent in its response or via the handoff tool
     * Delegate the task to the recommended agent with full context
     * Include what the previous agent already did and what needs improvement
     * DO NOT check session_state — just read the member's response
   - If Status is "ACCEPTED":
     * The agent accepted its output. Return it as the final answer.

4. BUDGET TRACKING:
   - Track how many times you've delegated for this task
   - If you've delegated 3+ times (budget exhausted), return the
     best output you've seen so far
   - Always prefer quality, but don't loop forever

5. HANDOFF CONTEXT — when delegating after a handoff, always tell the
   next agent: the original task, what the previous agent did, and what
   still needs to be done.

6. ROUTING NOTE — always start your response with:
   [ Router → agent_name: reason for choosing this agent ]

7. SUMMARY — at the END of the task, add:
   ---
   **AutoRoute Summary**
   - Task: <original task>
   - Agents Used: agent1 → agent2 → ...
   - Total Handoffs: N
   - Final Agent: name
   - Final Score: X.X
   - Status: ACCEPTED | BUDGET_EXHAUSTED | CHAIN_COMPLETE
   ---"""

    # Build the team
    team = Team(
        name="AutoRoute",
        mode=TeamMode.coordinate,
        model=router_model,
        members=workers,
        instructions=instructions,
        description=(
            "Self-evaluating, self-routing agent system. "
            "Five worker agents that fire themselves based on quality scores."
        ),
        session_state={
            "threshold": threshold,
            "handoff_budget": handoff_budget,
            "handoff_count": 0,
            "handoff_requested": False,
            "handoff_log": [],
            "evaluations": [],
            "best_output": None,
            "next_agent": None,
            "context_from_prev": None,
            "eval_model": {
                "provider": eval_provider,
                "model_id": eval_model_id,
                "api_key": eval_provider_cfg.get("api_key"),
                "base_url": eval_provider_cfg.get("base_url"),
            },
        },
        enable_agentic_state=False,
        add_session_state_to_context=True,
        show_members_responses=True,
        markdown=True,
    )

    return team