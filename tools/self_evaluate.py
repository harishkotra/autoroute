"""Self-evaluation tool — the core of the AutoRoute system.

Any worker agent calls this on its own output to decide whether
to accept the result or fire itself and hand off to a stronger agent.
"""

import json
import re
from typing import Any, Dict

from pydantic import BaseModel, Field

from agno.run import RunContext

from agents.profiles import get_profile_names


class EvaluationResult(BaseModel):
    """Structured evaluation of an agent's output."""

    task_id: str = ""
    agent_id: str = ""
    scores: Dict[str, float] = Field(
        default_factory=lambda: {
            "accuracy": 0.0,
            "completeness": 0.0,
            "confidence": 0.0,
            "task_fit": 0.0,
        }
    )
    overall_score: float = 0.0
    threshold_met: bool = False
    firing_reason: str = ""
    recommended_agent: str = ""
    handoff_notes: str = ""


def self_evaluate(
    run_context: RunContext,
    task: str,
    output: str,
    agent_id: str,
    task_type: str = "general",
) -> str:
    """
    Agent calls this on its own output to decide whether to accept it
    or fire itself and hand off to a better agent.

    Args:
        task: The original task description.
        output: The agent's complete response to evaluate.
        agent_id: ID of the agent that produced this output
                  (e.g. "fast_drafter", "deep_thinker").
        task_type: Classification of the task
                   (creative / analytical / factual / technical / conversational).

    Returns:
        JSON string of EvaluationResult with scores, threshold check,
        and handoff recommendation.
    """
    state = run_context.session_state or {}
    threshold = state.get("threshold", 0.75)
    agent_names = get_profile_names()

    # Get the eval model config from session_state
    eval_model_info = state.get("eval_model", {})

    if eval_model_info:
        try:
            from model_factory import create_model

            eval_llm = create_model(
                provider=eval_model_info.get("provider", "openai"),
                model_id=eval_model_info.get("model_id", "gpt-4o-mini"),
                api_key=eval_model_info.get("api_key"),
                base_url=eval_model_info.get("base_url"),
            )

            prompt = f"""You are a ruthless quality evaluator. Score this agent output.

TASK: {task}
TASK TYPE: {task_type}
AGENT: {agent_id}
OUTPUT:
{output}

Score each dimension 0.0 to 1.0:
- accuracy: Is the content factually/logically correct? Any errors?
- completeness: Does it fully address ALL parts of the task?
- confidence: How certain are you this output is good?
- task_fit: Was this agent the right type for this task?

Available agents: {agent_names}

Then determine:
- overall_score: Weighted average (accuracy 0.3, completeness 0.25, confidence 0.2, task_fit 0.25)
- threshold_met: True if overall_score >= {threshold}
- firing_reason: If threshold NOT met, WHY is this output insufficient? Be specific.
- recommended_agent: Which agent profile from {agent_names} would do better?
  If the output should be accepted anyway, use the current agent_id.
- handoff_notes: Key context the next agent must know. Use the current agent_id
  if no handoff is needed.

Return ONLY valid JSON with these exact keys:
scores (object with accuracy, completeness, confidence, task_fit),
overall_score (float), threshold_met (bool), firing_reason (str),
recommended_agent (str), handoff_notes (str).

Be harsh. 0.7 means "good enough". 0.9 means excellent. Do NOT inflate scores.
"""

            response = eval_llm.response(prompt)
            result_text = response
            if hasattr(response, "content"):
                result_text = response.content

            # Try to extract JSON from the response
            json_match = re.search(r"\{.*\}", result_text, re.DOTALL)
            if json_match:
                result_text = json_match.group()

            result_dict = json.loads(result_text)
            evaluation = EvaluationResult(
                task_id=state.get("current_run_id", state.get("session_id", "")),
                agent_id=agent_id,
                scores=result_dict.get("scores", {}),
                overall_score=result_dict.get("overall_score", 0.0),
                threshold_met=result_dict.get("threshold_met", False),
                firing_reason=result_dict.get("firing_reason", ""),
                recommended_agent=result_dict.get("recommended_agent", agent_id),
                handoff_notes=result_dict.get("handoff_notes", ""),
            )
        except Exception as e:
            # Fallback: use a simple heuristic if eval LLM fails
            evaluation = _heuristic_evaluate(task, output, agent_id, threshold)
            evaluation.handoff_notes = f"Eval LLM failed ({e}), used heuristic scoring."
    else:
        # No eval model configured — use heuristic
        evaluation = _heuristic_evaluate(task, output, agent_id, threshold)

    # Write to shared session state for tracing
    if "evaluations" not in state:
        state["evaluations"] = []
    state["evaluations"].append(evaluation.model_dump())

    return evaluation.model_dump_json(indent=2)


def _heuristic_evaluate(
    task: str, output: str, agent_id: str, threshold: float
) -> EvaluationResult:
    """Simple heuristic fallback when eval LLM is unavailable."""
    output_len = len(output)
    task_len = len(task)

    # Completeness: longer outputs relative to task length are more complete
    completeness = min(1.0, output_len / max(1, task_len * 3))
    completeness = min(1.0, completeness * 0.5 + 0.3)  # normalize

    # Confidence based on output substance
    confidence = 0.5
    if output_len > 50:
        confidence = 0.6
    if output_len > 200:
        confidence = 0.7
    if output_len > 500:
        confidence = 0.8

    # Accuracy: always uncertain without evaluation
    accuracy = 0.6

    # Task fit based on agent profile
    task_fit_scores = {
        "fast_drafter": 0.45,
        "balanced_worker": 0.55,
        "deep_thinker": 0.65,
        "creative_specialist": 0.50,
        "local_runner": 0.40,
    }
    task_fit = task_fit_scores.get(agent_id, 0.5)

    overall = accuracy * 0.3 + completeness * 0.25 + confidence * 0.2 + task_fit * 0.25

    # Recommend next agent based on what's lacking
    if overall >= threshold:
        recommended = agent_id
        firing_reason = ""
    else:
        # Simple escalation chain
        escalation = [
            "fast_drafter",
            "balanced_worker",
            "deep_thinker",
            "creative_specialist",
        ]
        if agent_id in escalation:
            idx = escalation.index(agent_id)
            recommended = escalation[min(idx + 1, len(escalation) - 1)]
        else:
            recommended = "deep_thinker"
        firing_reason = "Heuristic: output needs stronger reasoning or completeness."

    return EvaluationResult(
        agent_id=agent_id,
        scores={
            "accuracy": round(accuracy, 2),
            "completeness": round(completeness, 2),
            "confidence": round(confidence, 2),
            "task_fit": round(task_fit, 2),
        },
        overall_score=round(overall, 2),
        threshold_met=overall >= threshold,
        firing_reason=firing_reason if overall < threshold else "",
        recommended_agent=recommended if overall < threshold else agent_id,
        handoff_notes="",
    )
