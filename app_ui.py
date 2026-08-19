"""AutoRoute — Streamlit Frontend

A self-contained chat UI for the AutoRoute self-evaluating,
self-routing agent system. No external services required.

Usage:
    streamlit run app_ui.py
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st

st.set_page_config(
    page_title="AutoRoute",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded",
)

from config_loader import load_config
from team import build_team
from agents.profiles import AGENT_PROFILES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def format_score(score: float) -> str:
    if score >= 0.9:
        return f"🟢 {score:.2f}"
    elif score >= 0.75:
        return f"🟡 {score:.2f}"
    elif score >= 0.5:
        return f"🟠 {score:.2f}"
    return f"🔴 {score:.2f}"


def get_agent_emoji(name: str) -> str:
    return {
        "fast_drafter": "⚡",
        "balanced_worker": "⚖️",
        "deep_thinker": "🧠",
        "creative_specialist": "🎨",
        "local_runner": "💻",
    }.get(name, "🤖")


# ---------------------------------------------------------------------------
# Initialise session state
# ---------------------------------------------------------------------------

if "team" not in st.session_state:
    with st.spinner("Building AutoRoute team..."):
        config = load_config()
        team = build_team(config)
        st.session_state.team = team
        st.session_state.config = config
        st.session_state.messages = []
        st.session_state.run_count = 0
        st.session_state.conversation_started = False

team = st.session_state.team
config = st.session_state.config

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🔄 AutoRoute")
    st.caption("Self-Evaluating, Self-Routing Agent System")

    st.divider()

    with st.expander("⚙️ Configuration", expanded=False):
        threshold = st.slider(
            "Acceptance Threshold",
            0.0,
            1.0,
            0.75,
            0.05,
            help="Minimum self-evaluation score to accept output",
        )
        handoff_budget = st.slider(
            "Handoff Budget",
            1,
            10,
            3,
            1,
            help="Max handoffs before forced acceptance",
        )
        if threshold != team.session_state.get("threshold"):
            team.session_state["threshold"] = threshold
        if handoff_budget != team.session_state.get("handoff_budget"):
            team.session_state["handoff_budget"] = handoff_budget

    with st.expander("👥 Agent Roster", expanded=True):
        for name, profile in AGENT_PROFILES.items():
            emoji = get_agent_emoji(name)
            c1, c2 = st.columns([1, 4])
            with c1:
                st.markdown(f"### {emoji}")
            with c2:
                st.markdown(f"**{name}**")
                st.caption(f"_{profile['strength']}_")
                cost_dots = "💰" * profile["cost_tier"] or "🆓"
                speed_dots = "⚡" * profile["speed_tier"]
                st.caption(f"Cost: {cost_dots} | Speed: {speed_dots}")

    with st.expander("📋 Routing Config", expanded=False):
        st.markdown(f"**Threshold:** {threshold}")
        st.markdown(f"**Budget:** {handoff_budget} handoffs")
        routing = config.get("routing", {})
        st.markdown(
            f"**Eval model:** {routing.get('eval_model_provider')}:{routing.get('eval_model_id')}"
        )
        st.markdown(f"**Starting:** {routing.get('starting_agent', 'auto')}")

    st.divider()

    if st.button("🗑️ New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.run_count = 0
        st.session_state.conversation_started = False
        team.session_state["handoff_count"] = 0
        team.session_state["handoff_requested"] = False
        team.session_state["handoff_log"] = []
        team.session_state["evaluations"] = []
        team.session_state["best_output"] = None
        team.session_state["next_agent"] = None
        team.session_state["context_from_prev"] = None
        st.rerun()

    st.divider()
    st.caption("[Agno](https://agno.com) · v0.1.0")
    st.markdown(
        "Built by **[Harish Kotra](https://harishkotra.me)** · "
        "[Checkout my other builds](https://dailybuild.xyz)"
    )

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.title("🔄 AutoRoute")
st.markdown(
    "A single entry-point agent that evaluates its **own** output, "
    "fires itself if needed, and hands off to a stronger agent."
)

# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "trace" in msg:
            with st.expander("🔍 View trace", expanded=False):
                st.json(msg["trace"])

# ---------------------------------------------------------------------------
# Process a queued prompt
# ---------------------------------------------------------------------------


def run_autoroute(prompt: str):
    """Execute a prompt through the AutoRoute team and render results."""
    # Reset tracking
    team.session_state["handoff_count"] = 0
    team.session_state["handoff_requested"] = False
    team.session_state["handoff_log"] = []
    team.session_state["evaluations"] = []

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()

        try:
            with st.status("🤔 AutoRoute is processing...", expanded=True) as status:
                st.markdown("**Router** classifying task and selecting agent...")
                result = team.run(prompt)
                st.markdown("✅ Complete")

            # Extract response text
            response_text = ""
            if hasattr(result, "content"):
                response_text = result.content
            elif isinstance(result, str):
                response_text = result
            else:
                response_text = str(result)

            placeholder.markdown(response_text)

            # Evaluation data
            evaluations = team.session_state.get("evaluations", [])
            handoff_log = team.session_state.get("handoff_log", [])

            # Dashboard panels
            col1, col2 = st.columns(2)

            with col1:
                with st.expander(f"📊 Evaluations ({len(evaluations)})", expanded=True):
                    if evaluations:
                        for i, ev in enumerate(evaluations):
                            agent = ev.get("agent_id", "?")
                            emoji = get_agent_emoji(agent)
                            overall = ev.get("overall_score", 0)
                            met = ev.get("threshold_met", False)
                            st.markdown(f"**Run {i + 1}:** {emoji} {agent}")
                            st.markdown(
                                f"Overall: {format_score(overall)} "
                                f"{'✅ ACCEPTED' if met else '❌ FIRED'}"
                            )
                            scores = ev.get("scores", {})
                            cols_s = st.columns(4)
                            for ci, (dim, val) in enumerate(scores.items()):
                                cols_s[ci].metric(dim.capitalize(), f"{val:.2f}")
                            if ev.get("firing_reason"):
                                st.warning(ev["firing_reason"])
                            if ev.get("handoff_notes"):
                                st.info(f"→ {ev['handoff_notes']}")
                            if i < len(evaluations) - 1:
                                st.divider()
                    else:
                        st.info(
                            "No evaluations recorded (eval model may be unavailable)."
                        )

            with col2:
                with st.expander(f"🔄 Handoff Log ({len(handoff_log)})", expanded=True):
                    if handoff_log:
                        for i, hop in enumerate(handoff_log):
                            fr = hop.get("from_agent", "?")
                            to = hop.get("to_agent", "?")
                            st.markdown(
                                f"**Handoff {i + 1}:** "
                                f"{get_agent_emoji(fr)} {fr} → "
                                f"{get_agent_emoji(to)} {to}"
                            )
                            if hop.get("notes"):
                                st.caption(hop["notes"])
                            if i < len(handoff_log) - 1:
                                st.divider()
                    else:
                        st.info("No handoffs in this run.")

            with st.expander("📋 Run Summary", expanded=False):
                agents_used = []
                for ev in evaluations:
                    a = ev.get("agent_id")
                    if a and a not in agents_used:
                        agents_used.append(a)

                if agents_used:
                    chain = " → ".join(f"{get_agent_emoji(a)} {a}" for a in agents_used)
                    st.markdown(f"**Agents Used:** {chain}")
                st.markdown(f"**Handoffs:** {len(handoff_log)} / {handoff_budget}")
                st.markdown(f"**Final Threshold:** {threshold}")

                state_snapshot = {
                    k: v
                    for k, v in team.session_state.items()
                    if k not in ("eval_model",)
                }
                st.json(state_snapshot)

            # Save to history
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response_text,
                    "trace": {
                        "evaluations": evaluations,
                        "handoff_log": handoff_log,
                    },
                }
            )
            st.session_state.run_count += 1
            st.session_state.conversation_started = True

        except Exception as e:
            placeholder.error(f"Error: {e}")
            import traceback

            st.exception(e)


# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------

if prompt := st.chat_input("Ask the AutoRoute system anything..."):
    run_autoroute(prompt)
    st.rerun()

# ---------------------------------------------------------------------------
# Demo task buttons (shown before first conversation)
# ---------------------------------------------------------------------------

if not st.session_state.conversation_started:
    st.divider()
    st.markdown("### 🎯 Try these demo tasks:")

    demos = [
        {
            "title": "⚡ Simple task — one handoff max",
            "prompt": "Write a one-line tagline for a coffee shop",
            "expect": "fast_drafter accepts immediately. Zero handoffs.",
        },
        {
            "title": "🧠 Hard task — multi-handoff cascade",
            "prompt": "Explain the tradeoffs between RAG and fine-tuning for a production LLM system with 10M daily queries",
            "expect": "fast_drafter → balanced_worker → deep_thinker cascade",
        },
        {
            "title": "🎨 Creative — wrong agent correction",
            "prompt": "Write a short poem about recursion in the style of Lewis Carroll",
            "expect": "balanced_worker → creative_specialist (task_fit routing)",
        },
        {
            "title": "📊 Complex — may exhaust budget",
            "prompt": "Design a complete distributed microservices architecture with 15 services, event sourcing, CQRS, saga patterns, and deployment strategy",
            "expect": "Multiple agents try, graceful degradation on budget exhaust",
        },
    ]

    cols = st.columns(2)
    for i, demo in enumerate(demos):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"**{demo['title']}**")
                st.caption(demo["expect"])
                if st.button("▶️ Run", key=f"demo_{i}", use_container_width=True):
                    run_autoroute(demo["prompt"])
                    st.rerun()

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.divider()
st.caption("Built with [Agno](https://agno.com) · AutoRoute v0.1.0")
st.markdown(
    "Built by **[Harish Kotra](https://harishkotra.me)** · "
    "[Checkout my other builds](https://dailybuild.xyz)"
)
