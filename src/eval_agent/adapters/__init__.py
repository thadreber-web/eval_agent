"""Agent harness adapters translating declarative suite specs into Inspect AI solvers."""

from eval_agent.adapters.base import AdapterRegistry, AgentAdapter, get_adapter, register_adapter
from eval_agent.adapters.prompt_agent import PromptAgentAdapter
from eval_agent.adapters.tool_agent import ToolAgentAdapter

register_adapter("prompt_agent", PromptAgentAdapter())
register_adapter("tool_agent", ToolAgentAdapter())

__all__ = [
    "AdapterRegistry",
    "AgentAdapter",
    "PromptAgentAdapter",
    "ToolAgentAdapter",
    "get_adapter",
    "register_adapter",
]
