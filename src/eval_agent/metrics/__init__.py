"""Reliability metrics, verdict confusion analytics, and DuckDB persistence."""

from eval_agent.metrics.reliability import (
    ReliabilityMetrics,
    bootstrap_ci,
    compute_pass_at_k,
    compute_pass_pow_k,
    compute_reliability,
    percentile,
    verdict_confusion_matrix,
)
from eval_agent.metrics.store import EvalStore

__all__ = [
    "EvalStore",
    "ReliabilityMetrics",
    "bootstrap_ci",
    "compute_pass_at_k",
    "compute_pass_pow_k",
    "compute_reliability",
    "percentile",
    "verdict_confusion_matrix",
]
