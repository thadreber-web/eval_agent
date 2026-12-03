"""Local FastAPI analytics and triage dashboard backed by DuckDB."""

from eval_agent.dashboard.app import create_app

__all__ = ["create_app"]
