"""7-layer harness failure attribution taxonomy and triage labels."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class HarnessLayer(StrEnum):
    """Named harness layers for root-cause failure attribution."""

    SANDBOX = "sandbox"
    AUTH = "auth"
    MEMORY_CONTEXT = "memory_context"
    TOOLS = "tools"
    ORCHESTRATION = "orchestration"
    COST_GOVERNANCE = "cost_governance"
    OUTPUT_QUALITY = "output_quality"


class TriageLabel(StrEnum):
    """Human review verdict distinguishing agent bugs from eval bugs."""

    UNREVIEWED = "unreviewed"
    AGENT_BUG = "agent_bug"
    EVAL_BUG = "eval_bug"
    AMBIGUOUS = "ambiguous"
    EXPECTED = "expected"


class FailureAttribution(BaseModel):
    """Root-cause attribution attached to a failed or degraded sample."""

    layer: HarnessLayer
    reason: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = "deterministic"  # "deterministic" | "scout_scanner" | "human"
    is_infra_fault: bool = False
