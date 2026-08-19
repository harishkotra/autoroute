# AutoRoute — Self-Evaluating, Self-Routing Agent System

A single entry-point agent that receives a task, completes it, then evaluates its **own** output against a rubric. Based on its self-score it either:

- **A)** Accepts the output and returns it to the user
- **B)** **Fires itself** and hands off to a stronger/more appropriate agent
- **C)** **Fires itself** and retries with a cheaper/faster agent
- **D)** Exhausts its handoff budget and gracefully returns the *best output seen so far*

No hardcoded routing rules. No manual orchestration. The system decides in real time — and you can **watch every decision** in the Agno Playground trace viewer.

> **TL;DR:** AutoRoute is a Python prototype that turns "which model should handle this task?" into a runtime decision made by the agents themselves, and lets you see the whole journey — classification → execution → self-scoring → firing → handoff → final answer.

<img width="1884" height="1316" alt="autoroute-example" src="https://github.com/user-attachments/assets/47a7cc56-e4d3-4a82-9282-84be598a2781" />


---

## Why This Is Interesting

Most multi-agent systems pick an agent *before* running the task (static routing). AutoRoute flips that:

1. **The Firing Event** — a worker agent literally calls `fire_and_handoff()` on itself when it judges its own output inadequate. In the Agno trace, this shows up as a tool call. You can *see* the moment an AI decides to quit.
2. **The Evaluation Trace** — every `self_evaluate()` invocation is a structured tool call with scores, reasoning, and a handoff recommendation. Nothing is hidden.
3. **The Budget Mechanic** — when the handoff budget hits zero, the system accepts the best output so far. Real production agents need *termination conditions*, not just quality aspirations.

---

## Architecture

### High-level flow

```
                ┌─────────────────────────────────────────────┐
                │                 USER TASK                   │
                └──────────────────┬──────────────────────────┘
                                   │
                                   ▼
                ┌─────────────────────────────────────────────┐
                │            ROUTER (Team Leader)             │
                │   classifies task → picks starting agent    │
                └──────────────────┬──────────────────────────┘
                                   │  delegate_task_to_<name>
                                   ▼
                ┌─────────────────────────────────────────────┐
                │             WORKER AGENT (A)                │
                │         runs task, produces output          │
                └──────────────────┬──────────────────────────┘
                                   │  self_evaluate(task, output, ...)
                                   ▼
                ┌─────────────────────────────────────────────┐
                │            SELF-EVALUATION (LLM)            │
                │   accuracy 0.3 · completeness 0.25          │
                │   confidence 0.2 · task_fit 0.25            │
                └──────────────────┬──────────────────────────┘
                                   │
                  ┌────────────────┴────────────────┐
                  │                                 │
            score ≥ threshold               score < threshold
                  │                                 │
                  ▼                                 ▼
     ┌─────────────────────────┐   ┌────────────────────────────────┐
     │  ACCEPT & return output │   │  handoff budget remaining?     │
     └─────────────────────────┘   └───────────────┬────────────────┘
                                                  │
                                     ┌────────────┴────────────┐
                                     │ YES                     │ NO
                                     ▼                         ▼
                          ┌─────────────────────┐   ┌──────────────────────┐
                          │ fire_and_handoff()  │   │ return best output   │
                          │  → Router picks     │   │ seen so far          │
                          │  next agent         │   │ (graceful degrade)   │
                          └─────────────────────┘   └──────────────────────┘
```

### Module map

```
autoroute/
├── app.py                  # FastAPI + Agno AgentOS entry point (Playground UI)
├── app_ui.py               # Optional self-contained Streamlit chat UI
├── config.yaml             # Provider + routing configuration
├── config_loader.py        # YAML loader with ${ENV_VAR} substitution
├── model_factory.py        # Provider name → Agno Model instance factory
├── team.py                 # Assembles the Team: router model + worker agents
├── agents/
│   ├── __init__.py
│   ├── profiles.py         # AGENT_PROFILES roster (strength/cost/speed tiers)
│   └── worker.py           # Worker agent template factory (tools injected)
├── tools/
│   ├── __init__.py
│   ├── self_evaluate.py    # Core tool: LLM scores the agent's own output
│   └── handoff.py          # fire_and_handoff(): self-fire + budget tracking
├── requirements.txt
└── README.md
```

### Agent Roster

Defined declaratively in `agents/profiles.py`. Each profile is just a model + metadata — the self-evaluation behavior lives in the *tools*, not in the agent.

| Agent | Model | Strength | Cost tier | Speed tier |
|-------|-------|----------|-----------|------------|
| `fast_drafter` | GPT-4o-mini | Speed, cost efficiency, simple tasks | 1 (cheap) | 5 (fastest) |
| `balanced_worker` | GPT-4o | General reasoning | 3 | 3 |
| `deep_thinker` | Claude Sonnet 4 | Complex reasoning, long-form, nuance | 4 | 2 |
| `creative_specialist` | Claude Opus 4 | Creative, storytelling, ideation | 5 | 1 |
| `local_runner` | Ollama / LM Studio | Privacy, offline, no API cost | 0 (free) | 3 |

---

## Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Agent framework | [Agno](https://agno.com) (`agno>=1.2.8`) | `Team`, `Agent`, tool functions, and the AgentOS Playground UI out of the box |
| Web server | [FastAPI](https://fastapi.tiangolo.com) + [Uvicorn](https://www.uvicorn.org) | AgentOS auto-wraps the team in a FastAPI app |
| UI | [Agno Playground](https://app.agno.com) + [Streamlit](https://streamlit.io) | Real-time chat, traces, tool-call inspector; `app_ui.py` is a self-contained alternative |
| Model providers | OpenAI · Anthropic · Google Gemini · Ollama · LM Studio | Swappable via `model_factory.py` |
| Config | YAML + `python-dotenv` | `config.yaml` with `${ENV_VAR}` substitution |
| Persistence | SQLite (via Agno `SqliteDb`) | Session history (optional) |
| Typing | [Pydantic](https://docs.pydantic.dev) | Structured `EvaluationResult` schema |

---

## How It Works

### 1. Classify & route

The Team runs in `coordinate` mode. The **router** (a cheap model, e.g. `gpt-4o-mini`) receives the task, classifies it (`creative / analytical / factual / technical / conversational`), and delegates to the best starting agent:

```python
# team.py — the routing brain
team = Team(
    name="AutoRoute",
    mode=TeamMode.coordinate,
    model=router_model,        # cheap model decides who starts
    members=workers,           # the five profile agents
    instructions=instructions, # routing playbook (see below)
    session_state={
        "threshold": 0.75,       # accept if overall_score >= threshold
        "handoff_budget": 3,     # max handoffs before forced accept
        "handoff_count": 0,
        "handoff_log": [],
        "evaluations": [],
        "best_output": None,
    },
    markdown=True,
)
```

### 2. Execute & self-evaluate

Every worker is created by one factory (`agents/worker.py`). Only the model and profile differ — the *behavior* comes from injecting the two tools:

```python
def make_worker_agent(profile_name: str, providers: Dict[str, Any]) -> Agent:
    profile = AGENT_PROFILES[profile_name]
    model = resolve_model_string(profile["model"], providers)
    return Agent(
        name=profile_name,
        id=profile_name,
        model=model,
        tools=[self_evaluate, fire_and_handoff],   # <-- the magic
        description=f"Worker agent: {profile_name}. {profile['strength']}",
        instructions=worker_instructions(profile_name),
        markdown=True,
    )
```

The worker is instructed to *always* call `self_evaluate()` on its own output before returning:

```
3. CALL self_evaluate() with:
   - task: the original task
   - output: your complete response
   - agent_id: "{profile_name}"
   - task_type: the classification of the task

4. READ the evaluation result (a JSON string):
   - If threshold_met=True: Return your output as the final answer.
   - If threshold_met=False AND recommended_agent is NOT "{profile_name}":
     Call fire_and_handoff() to fire yourself.
   - If threshold_met=False AND recommended_agent IS "{profile_name}":
     Try again with more effort, then accept whatever you produce.
```

### 3. The evaluation tool

`self_evaluate()` (in `tools/self_evaluate.py`) runs the agent's output through a **separate, cheap judge LLM**. The output is returned as structured JSON (a Pydantic `EvaluationResult`):

```python
class EvaluationResult(BaseModel):
    task_id: str
    agent_id: str
    scores: Dict[str, float]   # accuracy, completeness, confidence, task_fit
    overall_score: float       # weighted: 0.3/0.25/0.2/0.25
    threshold_met: bool
    firing_reason: str
    recommended_agent: str
    handoff_notes: str
```

The judge prompt is deliberately harsh — *"Be ruthless. 0.7 means 'good enough'. 0.9 means excellent. Do NOT inflate scores."* If the judge LLM is unavailable, a deterministic heuristic fallback kicks in (output length → completeness/confidence proxies, fixed task-fit per profile).

### 4. Fire & hand off

If the score is below threshold, the agent calls `fire_and_handoff()` (`tools/handoff.py`), which logs the event and decrements the budget:

```python
state["handoff_log"].append({
    "from_agent": firing_agent_id,
    "to_agent": recommended_agent,
    "handoff_count": handoff_count + 1,
    "notes": handoff_notes,
})
state["handoff_count"] = handoff_count + 1
state["next_agent"] = recommended_agent
state["best_output"] = best_output_so_far
```

If `handoff_count >= budget`, it refuses to fire and tells the router to **accept the best output so far** — guaranteeing termination.

### 5. Decide & summarize

The router reads the fired agent's meta-note (e.g. `[ Agent: deep_thinker | Score: 0.89 | Handoffs: 2 | Status: ACCEPTED ]`), re-delegates to the recommended agent with full context, and finally emits an **AutoRoute Summary** block:

```
---
**AutoRoute Summary**
- Task: <original task>
- Agents Used: fast_drafter → balanced_worker → deep_thinker
- Total Handoffs: 2
- Final Agent: deep_thinker
- Final Score: 0.89
- Status: ACCEPTED
---
```

---

## Getting Started

### 1. Clone & install

```bash
git clone https://github.com/yourname/autoroute.git
cd autoroute
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API keys

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```dotenv
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

Or edit `config.yaml` directly — it supports `${VAR_NAME}` and `${VAR_NAME:-default}` substitution:

```yaml
providers:
  default: openai
  openai:
    api_key: ${OPENAI_API_KEY}
    model: gpt-4o
  anthropic:
    api_key: ${ANTHROPIC_API_KEY}
    model: claude-sonnet-4-6

routing:
  threshold: 0.75          # accept if self-score >= 0.75
  handoff_budget: 3        # max handoffs before forced accept
  eval_model_provider: openai   # cheap judge model
  eval_model_id: gpt-4o-mini
```

### 3. Run with the Playground UI (recommended)

```bash
python app.py
```

Open `https://app.agno.com` and point it at `http://localhost:7777`. You get streaming chat, session history, the trace viewer, and the tool-call inspector — where the self-firing events become visible.

### 4. Or run the standalone Streamlit UI

```bash
streamlit run app_ui.py
```

No external service needed. You get the same system plus live dashboards for evaluations, the handoff log, and per-run summaries.

---

## Demo Script

| Task | Expected behavior |
|------|-------------------|
| `"Write a one-line tagline for a coffee shop"` | `fast_drafter` scores ≥ threshold, accepts. **Zero handoffs.** Not every task needs a strong model. |
| `"Explain the tradeoffs between RAG and fine-tuning for a production LLM system with 10M daily queries"` | `fast_drafter` (0.51) → fires → `balanced_worker` (0.68) → fires → `deep_thinker` (0.89) → accepts. **Full self-routing cascade.** |
| `"Write a novel"` | Three agents try, none hits threshold → budget exhausted → best output returned. **Graceful degradation, no infinite loops.** |
| `"Write a short poem about recursion"` | `balanced_worker` gets low task_fit (0.4) → fires → `creative_specialist` (0.91) → accepts. **Task-fit routing, not just quality routing.** |

---

## Configuration Reference

| Key | Default | Description |
|-----|---------|-------------|
| `providers.default` | `openai` | Provider used for the router model |
| `providers.<name>.api_key` | `${ENV}` | API key (env var substitution supported) |
| `providers.<name>.model` | — | Default model for that provider |
| `providers.<name>.base_url` | — | For OpenAI-compatible endpoints (vLLM, LM Studio…) |
| `routing.threshold` | `0.75` | Self-score needed to accept output |
| `routing.handoff_budget` | `3` | Max handoffs before forced accept |
| `routing.eval_model_provider` | default provider | Provider for the judge LLM |
| `routing.eval_model_id` | `gpt-4o-mini` | Judge model (keep it cheap) |
| `routing.starting_agent` | `auto` | Force a starting agent, or let the router decide |

---

## Supported Providers

All Agno-compatible providers work — add them to `config.yaml` and reference them in `agents/profiles.py`:

- **OpenAI** → `OpenAIChat`
- **Anthropic** → `Claude`
- **Google** → `Gemini`
- **Ollama** (local) → `Ollama`
- **LM Studio** (local) → `LMStudio`
- **Any OpenAI-compatible endpoint** (vLLM, TGI…) → `OpenAIChat` with `base_url` override

The resolver in `model_factory.py` maps `provider:model` strings to Agno model instances:

```python
def resolve_model_string(model_string: str, providers: Dict[str, Any], default_provider: str = "openai") -> Model:
    if ":" not in model_string:
        model_string = f"{default_provider}:{model_string}"
    provider_name, model_id = model_string.split(":", 1)
    provider_cfg = providers.get(provider_name, {})
    return create_model(
        provider=provider_name,
        model_id=model_id,
        api_key=provider_cfg.get("api_key"),
        base_url=provider_cfg.get("base_url"),
    )
```

---

## Forking & Contributing

### Fork & run

1. Click **Fork** on GitHub → clone your fork → `git remote add upstream https://github.com/yourname/autoroute.git`
2. Create a branch: `git checkout -b feature/my-idea`
3. Make your change, run a quick smoke test (e.g. `python -c "from team import build_team; from config_loader import load_config; build_team(load_config())"`), then open a PR against `main`.

### Contribution guidelines

- **Keep it declarative.** The system's design philosophy is "behavior in tools, not in agents." New capabilities should be new *tools* or new *profiles*, not bespoke agent classes.
- **Preserve the evaluation contract.** If you change the scoring, update `EvaluationResult`, the judge prompt, *and* the heuristic fallback so they stay consistent.
- **Add or update demo tasks.** The `app_ui.py` demo buttons double as manual integration tests.
- **Style:** Python ≥3.10, type hints everywhere, docstrings on all modules/tools, no comments unless they explain *why*.

### New features you could add

Here are concrete, well-scoped ideas (roughly ordered by difficulty):

1. **Deterministic routing with a classifier** — replace the LLM router with a small fine-tuned classifier or an embedding-based task-type classifier to cut routing cost/latency.
2. **Adaptive threshold** — lower the acceptance threshold after each consecutive failure, or tune it per task type (`creative` tasks accept lower completeness, etc.).
3. **Quality history & meta-learning** — persist evaluation scores per (agent, task_type) and feed a prior into the judge so the system learns which agents shine at what.
4. **Multi-evaluator ensemble** — run two judges (e.g. one strong, one weak) and require agreement before accepting; detect overconfidence.
5. **Cost & latency guardrails** — abort the chain mid-flight if cumulative token spend or elapsed time exceeds a budget, returning the best output so far.
6. **New worker archetypes** — add profiles for code (`gpt-4o` code agent), math (`o1-mini`), or research (tool-using web agent), and teach the router about them.
7. **Iteration loop per agent** — when the judge says "close but needs polish," let the *same* agent revise N times before firing.
8. **Expose an async REST API + CLI** — a thin endpoint to POST a task and stream back the handoff chain as SSE, plus a `python -m autoroute "task"` CLI.
9. **JSON / structured output mode** — a profile whose tools return validated Pydantic schemas, with the judge scoring schema-compliance.
10. **Persist run analytics** — record every handoff chain in SQLite and add a small dashboard (avg handoffs, win-rate per agent, cost per task type).
