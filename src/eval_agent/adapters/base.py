"""Extensible AgentAdapter protocol for prompt, tool, CLI, and MCP agent harnesses."""

from __future__ import annotations

from typing import Any, Protocol

from eval_agent.datasets.loader import LoadedSuite


class AgentAdapter(Protocol):
    """Protocol implemented by harness adapters that return an Inspect AI Solver or Solver list."""

    name: str

    def build_solver(self, loaded: LoadedSuite) -> Any:
        """Build an Inspect AI solver pipeline for the given suite."""
        ...

    def allowed_tools(self, loaded: LoadedSuite) -> list[str]:
        """Return the sorted list of tool names exposed by this adapter for fingerprinting."""
        ...


class AdapterRegistry:
    """In-memory registry of named agent harness adapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, AgentAdapter] = {}

    def register(self, name: str, adapter: AgentAdapter) -> None:
        self._adapters[name] = adapter

    def get(self, name: str) -> AgentAdapter:
        if name not in self._adapters:
            available = ", ".join(sorted(self._adapters))
            raise KeyError(f"Unknown adapter '{name}'. Registered adapters: {available}")
        return self._adapters[name]

    def names(self) -> list[str]:
        return sorted(self._adapters)


_REGISTRY = AdapterRegistry()


def register_adapter(name: str, adapter: AgentAdapter) -> None:
    _REGISTRY.register(name, adapter)


def get_adapter(name: str) -> AgentAdapter:
    return _REGISTRY.get(name)
