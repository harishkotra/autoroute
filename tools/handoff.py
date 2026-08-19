"""Fire-and-handoff tool — agent fires itself and triggers a transition.

When an agent decides its own output isn't good enough (based on
self_evaluate), it calls this tool to log the handoff and update
shared state so the Router can pick the next agent.
"""

from agno.run import RunContext


def fire_and_handoff(
    run_context: RunContext,
    firing_agent_id: str,
    recommended_agent: str,
    handoff_notes: str,
    best_output_so_far: str,
) -> str:
    """
    Agent fires itself. Logs the handoff and updates shared state
    so the orchestrator/router picks the next agent.

    Args:
        firing_agent_id: The agent_id of the agent firing itself.
        recommended_agent: Which agent profile should take over
                           (e.g. "deep_thinker", "creative_specialist").
        handoff_notes: Key context the next agent must know — what was
                       done, what's missing, what to focus on.
        best_output_so_far: The best output produced by any agent in
                            this chain so far.

    Returns:
        JSON string with status, next_agent, and remaining_budget.
    """
    state = run_context.session_state or {}

    # Check budget
    handoff_count = state.get("handoff_count", 0)
    budget = state.get("handoff_budget", 3)

    if handoff_count >= budget:
        return (
            '{"status": "budget_exhausted", "action": "accept_best_output", '
            f'"output": {best_output_so_far!r}, '
            f'"message": "Handoff budget ({budget}) exhausted. Returning best output seen."}}'
        )

    # Log the firing event
    if "handoff_log" not in state:
        state["handoff_log"] = []

    state["handoff_log"].append({
        "from_agent": firing_agent_id,
        "to_agent": recommended_agent,
        "handoff_count": handoff_count + 1,
        "notes": handoff_notes,
    })

    state["handoff_count"] = handoff_count + 1
    state["next_agent"] = recommended_agent
    state["context_from_prev"] = handoff_notes
    state["best_output"] = best_output_so_far
    state["handoff_requested"] = True

    remaining = budget - handoff_count - 1

    return (
        '{"status": "fired", '
        f'"next_agent": {recommended_agent!r}, '
        f'"remaining_budget": {remaining}, '
        f'"message": "Agent {firing_agent_id} fired itself. Handing off to {recommended_agent}."}}'
    )