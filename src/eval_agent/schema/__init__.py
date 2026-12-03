"""Core Pydantic schemas for cases, runs, provenance, and failure attribution."""

from eval_agent.schema.attribution import FailureAttribution, HarnessLayer, TriageLabel
from eval_agent.schema.case import (
    Case,
    CaseStatus,
    CheckSpec,
    EnvSpec,
    Provenance,
    Split,
    SuiteSpec,
    T1Checks,
    T2Checks,
    T3Checks,
)
from eval_agent.schema.run import (
    BudgetPolicy,
    GitProvenance,
    RunSummary,
    SampleResult,
    SystemFingerprint,
    TierScore,
)

__all__ = [
    "BudgetPolicy",
    "Case",
    "CaseStatus",
    "CheckSpec",
    "EnvSpec",
    "FailureAttribution",
    "GitProvenance",
    "HarnessLayer",
    "Provenance",
    "RunSummary",
    "SampleResult",
    "Split",
    "SuiteSpec",
    "SystemFingerprint",
    "T1Checks",
    "T2Checks",
    "T3Checks",
    "TierScore",
    "TriageLabel",
]
