"""Worker agent template — creates agents with self-evaluation and handoff tools."""

from typing import Any, Dict

from agno.agent import Agent

from model_factory import resolve_model_string
from tools.self_evaluate import self_evaluate
from tools.handoff import fire_and_handoff
from agents.profiles import AGENT_PROFILES


def make_worker_agent(profile_name: str, providers: Dict[str, Any]) -> Agent:
    """Create a worker agent from a profile name and provider config.

    All workers are structurally identical — only the model and
    profile differ. The self-evaluation behavior is in the TOOLS,
    not hardcoded in the agent.
    """
    profile = AGENT_PROFILES[profile_name]
    model = resolve_model_string(profile["model"], providers)

    strengths = profile["strength"]
    weaknesses = profile["weakness"]
    cost_tier = profile["cost_tier"]
    speed_tier = profile["speed_tier"]

    instructions = f"""You are {profile_name}, a worker agent in the AutoRoute system.

STRENGTHS: {strengths}
WEAKNESSES: {weaknesses}
COST TIER: {cost_tier} (0=free, 5=most expensive)
SPEED TIER: {speed_tier} (5=fastest)

YOUR WORKFLOW — follow this EXACTLY for every task:

1. READ the task carefully. Also read any context_from_prev if present
   (notes from the agent that handed off to you, if any).

2. COMPLETE the task to the best of your ability given your strengths.
   If context_from_prev exists, build on what was already done.

3. CALL self_evaluate() with:
   - task: the original task
   - output: your complete response (the full text you produced)
   - agent_id: "{profile_name}"
   - task_type: the classification of the task if you know it

4. READ the evaluation result (a JSON string):
   - If threshold_met=True: Your output is good enough. Return it as your final answer.
   - If threshold_met=False AND recommended_agent is NOT "{profile_name}":
     Call fire_and_handoff() to fire yourself and hand off to the recommended agent.
     Pass your output as best_output_so_far.
   - If threshold_met=False AND recommended_agent IS "{profile_name}":
     Try again with more effort, then accept whatever you produce.

5. NEVER skip the self_evaluate step. Even if you think your output
   is perfect, you MUST evaluate it.

6. In your final response, include a brief meta-note at the end:
   [ Agent: {profile_name} | Score: X.X | Handoffs: N | Status: ACCEPTED/FIRED ]

Remember: the self_evaluate tool returns a JSON string. Parse it to
check threshold_met and recommended_agent before deciding what to do."""

    return Agent(
        name=profile_name,
        id=profile_name,
        model=model,
        tools=[self_evaluate, fire_and_handoff],
        description=f"Worker agent: {profile_name}. {strengths}",
        instructions=instructions,
        markdown=True,
    )