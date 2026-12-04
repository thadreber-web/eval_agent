"""Agent harness adapters translating declarative suite specs into Inspect AI solvers."""

from eval_agent.adapters.base import AdapterRegistry, AgentAdapter, get_adapter, register_adapter
from eval_agent.adapters.hermes_agent import HermesGatewayAdapter
from eval_agent.adapters.prompt_agent import PromptAgentAdapter
from eval_agent.adapters.tool_agent import ToolAgentAdapter

register_adapter("prompt_agent", PromptAgentAdapter())
register_adapter("tool_agent", ToolAgentAdapter())
register_adapter("hermes_gateway", HermesGatewayAdapter())

__all__ = [
    "AdapterRegistry",
    "AgentAdapter",
    "HermesGatewayAdapter",
    "PromptAgentAdapter",
    "ToolAgentAdapter",
    "get_adapter",
    "register_adapter",
]
