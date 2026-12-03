"""Schemas for runs, system provenance fingerprints, scores, and summaries."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from eval_agent.schema.attribution import FailureAttribution, TriageLabel


class GitProvenance(BaseModel):
    """Git repository provenance stamped on every evaluation run."""

    git_sha: str = "unknown"
    git_dirty: bool = False
    branch: str = "unknown"


class BudgetPolicy(BaseModel):
    """Per-sample budget caps enforced by the runner."""

    token_limit: int | None = None
    time_limit_s: int | None = None
    message_limit: int | None = None
    cost_limit_usd: float | None = None


class SystemFingerprint(BaseModel):
    """Complete identity of the `(model + harness + config)` system under test."""

    tool_version: str
    git_sha: str
    git_dirty: bool
    suite_name: str
    suite_version: str
    split: str
    case_set_hash: str
    harness_id: str
    prompt_sha256: str | None = None
    tool_schema_hash: str | None = None
    model_id: str
    model_params: dict[str, Any] = Field(default_factory=dict)


class TierScore(BaseModel):
    """Score emitted by a single tier of the grader pyramid."""

    tier: str  # "t1" | "t2" | "t3"
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    explanation: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class SampleResult(BaseModel):
    """Full evaluation result for a single `(case_id, epoch)` attempt."""

    run_id: str
    case_id: str
    epoch: int = Field(ge=1)
    passed: bool
    overall_score: float = Field(ge=0.0, le=1.0)
    t1: TierScore
    t2: TierScore
    t3: TierScore | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    tool_recoveries: int = 0
    unnecessary_actions: int = 0
    loop_detected: bool = False
    limit_triggered: str | None = None
    cutoff_respected: bool = True
    error_message: str | None = None
    output_text: str = ""
    parsed_output: dict[str, Any] | None = None
    attributions: list[FailureAttribution] = Field(default_factory=list)
    triage_label: TriageLabel = TriageLabel.UNREVIEWED
    triage_notes: str = ""
    eval_log_path: str | None = None


class RunSummary(BaseModel):
    """Aggregated metrics and provenance for a completed evaluation run."""

    run_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    fingerprint: SystemFingerprint
    budget: BudgetPolicy = Field(default_factory=BudgetPolicy)
    epochs: int = Field(ge=1)
    total_cases: int = 0
    total_samples: int = 0
    pass_at_1: float = 0.0
    pass_at_k: float = 0.0
    pass_pow_k: float = 0.0
    variance_tax: float = 0.0
    t1_pass_rate: float = 0.0
    t2_pass_rate: float = 0.0
    t3_mean_score: float | None = None
    infra_error_rate: float = 0.0
    tool_call_accuracy: float = 1.0
    unnecessary_action_rate: float = 0.0
    recovery_rate: float = 1.0
    mean_cost_usd: float = 0.0
    cost_per_pass_usd: float | None = None
    total_cost_usd: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    layer_counts: dict[str, int] = Field(default_factory=dict)
    eval_log_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
