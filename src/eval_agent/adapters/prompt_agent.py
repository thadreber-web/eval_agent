"""Structured prompt/rules agent adapter (classifiers, extractors, job vetting)."""

from __future__ import annotations

from typing import Any

from eval_agent.datasets.loader import LoadedSuite


class PromptAgentAdapter:
    """Runs a system prompt + single/multi-turn generation without external tool calls."""

    name = "prompt_agent"

    def allowed_tools(self, loaded: LoadedSuite) -> list[str]:
        return []

    def build_solver(self, loaded: LoadedSuite) -> Any:
        from inspect_ai.solver import generate, system_message

        steps: list[Any] = []
        if loaded.system_prompt:
            steps.append(system_message(loaded.system_prompt))
        steps.append(generate())
        return steps
