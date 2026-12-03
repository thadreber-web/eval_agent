"""Sandboxed tool-calling ReAct agent adapter using Inspect AI's built-in sandbox tools."""

from __future__ import annotations

from typing import Any

from eval_agent.datasets.loader import LoadedSuite


class ToolAgentAdapter:
    """Runs an iterative tool-calling agent inside an isolated Inspect AI sandbox."""

    name = "tool_agent"

    def allowed_tools(self, loaded: LoadedSuite) -> list[str]:
        if loaded.spec.default_env and loaded.spec.default_env.allowed_tools:
            return sorted(loaded.spec.default_env.allowed_tools)
        return ["bash", "text_editor"]

    def build_solver(self, loaded: LoadedSuite) -> Any:
        from inspect_ai.solver import basic_agent, system_message
        from inspect_ai.tool import bash, python, text_editor

        tool_factories: dict[str, Any] = {
            "bash": lambda: bash(timeout=60),
            "python": lambda: python(timeout=60),
            "text_editor": lambda: text_editor(),
        }
        selected = [
            tool_factories[t]()
            for t in self.allowed_tools(loaded)
            if t in tool_factories
        ]
        init_steps: list[Any] = []
        if loaded.system_prompt:
            init_steps.append(system_message(loaded.system_prompt))

        return basic_agent(
            init=init_steps,
            tools=selected,
            max_attempts=1,
            message_limit=loaded.spec.budget.message_limit,
        )
