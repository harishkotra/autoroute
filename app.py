"""AutoRoute — Self-Evaluating, Self-Routing Agent System.

Entry point that builds the AgentOS FastAPI application.

Usage:
    python app.py          # uses uvicorn (auto-reload)
    # OR
    uvicorn app:app --reload --port 7777

Then open app.agno.com and point to http://localhost:7777
"""

import os
import sys
from pathlib import Path

# Ensure the project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent))

from agno.db.sqlite import SqliteDb
from agno.os import AgentOS

from config_loader import load_config
from team import build_team

# ---------------------------------------------------------------------------
# Load configuration
# ---------------------------------------------------------------------------
config = load_config()

# ---------------------------------------------------------------------------
# Build the AutoRoute team
# ---------------------------------------------------------------------------
team = build_team(config)

# ---------------------------------------------------------------------------
# Database for session persistence (optional but recommended)
# The AgentOS auto-provisions tables during lifespan startup.
# ---------------------------------------------------------------------------
db_path = os.environ.get(
    "AUTOROUTE_DB_PATH",
    str(Path(__file__).parent / "autoroute.db"),
)
db = SqliteDb(id="autoroute-db", db_file=db_path)

# ---------------------------------------------------------------------------
# AgentOS — wraps agents/teams in FastAPI with Playground UI support
# ---------------------------------------------------------------------------
agent_os = AgentOS(
    name="AutoRoute",
    description="Self-evaluating, self-routing agent system. "
                "Five worker agents that fire themselves based on quality scores.",
    teams=[team],
    db=db,
    # Enable tracing for the Playground trace viewer
    tracing=False,  # set to True if opentelemetry is installed
)

# ---------------------------------------------------------------------------
# FastAPI app — ready to serve
# ---------------------------------------------------------------------------
app = agent_os.get_app()


# ---------------------------------------------------------------------------
# CLI runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7777"))
    host = os.environ.get("HOST", "localhost")
    print(f"\n{'='*60}")
    print(f"  🚀 AutoRoute starting at http://{host}:{port}")
    print(f"  📡 Point app.agno.com to http://{host}:{port}")
    print(f"  💡 Press Ctrl+C to stop")
    print(f"{'='*60}\n")
    agent_os.serve(
        app="app:app",
        host=host,
        port=port,
        reload=True,
        reload_includes=["*.yaml", "*.py"],
    )