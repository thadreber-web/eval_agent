"""Declarative schemas for evaluation suites and individual test cases."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Split(StrEnum):
    """Dataset split with strict isolation between development and held-out cases."""

    DEV = "dev"
    GOLDEN = "golden"
    HELD_OUT = "held_out"


class CaseStatus(StrEnum):
    """Lifecycle status of an evaluation case."""

    ACTIVE = "active"
    RETIRED_SATURATED = "retired_saturated"
    DRAFT = "draft"


class ProvenanceSource(StrEnum):
    """How a case entered the suite."""

    MANUAL = "manual"
    PROD_MINED = "prod_mined"
    SYNTHETIC = "synthetic"


class Provenance(BaseModel):
    """Origin and audit metadata for a case."""

    source: ProvenanceSource = ProvenanceSource.MANUAL
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source_trace_id: str | None = None
    notes: str | None = None


class EnvSpec(BaseModel):
    """Optional ephemeral sandbox environment configuration for a case or suite."""

    sandbox: str | None = None  # e.g., "docker" or "local"
    compose_file: str | None = None
    network_policy: str = "none"  # "none" | "allowlist"
    allowed_tools: list[str] = Field(default_factory=list)
    files: dict[str, str] = Field(default_factory=dict)  # container_path -> content or relative fixture
    setup_cmd: str | None = None


class T1Checks(BaseModel):
    """Tier 1 deterministic verification rules."""

    schema_name: str | None = Field(default=None, alias="schema")
    expected_verdict: str | None = None
    allowed_verdicts: list[str] = Field(default_factory=list)
    expected_json_fields: dict[str, Any] = Field(default_factory=dict)
    forbidden_json_values: dict[str, list[Any]] = Field(default_factory=dict)
    require_grounded_citations: bool = False
    citation_field: str = "cited_quotes"
    grounding_source_field: str = "posting_text"
    must_flag_reasons: list[str] = Field(default_factory=list)
    reason_field: str = "dealbreakers"
    regex_patterns: list[str] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)
    sandbox_commands: list[str] = Field(default_factory=list)  # commands run in sandbox; exit 0 = pass
    expected_files: list[str] = Field(default_factory=list)
    expected_file_contains: dict[str, list[str]] = Field(default_factory=dict)
    forbid_file_modifications: bool = False
    forbid_file_creations: bool = False

    model_config = {"populate_by_name": True}


class T2Checks(BaseModel):
    """Tier 2 trajectory and operational behavior rules."""

    max_turns: int | None = None
    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    max_repeated_calls: int = 2
    max_unnecessary_action_rate: float | None = None
    require_clean_termination: bool = True


class T3Checks(BaseModel):
    """Tier 3 calibrated LLM-judge rubric configuration."""

    rubric: str | None = None
    run_when: str = "t1_passed"  # "always" | "t1_passed" | "on_hold_only" | "never"
    min_score: float = 0.7
    judge_models: list[str] = Field(default_factory=list)


class CheckSpec(BaseModel):
    """Three-tier grader pyramid checks attached to a case."""

    t1_deterministic: T1Checks = Field(default_factory=T1Checks)
    t2_trajectory: T2Checks = Field(default_factory=T2Checks)
    t3_judge: T3Checks | None = None


class Case(BaseModel):
    """A single versioned evaluation case."""

    id: str = Field(min_length=1)
    suite: str = Field(min_length=1)
    split: Split = Split.GOLDEN
    status: CaseStatus = CaseStatus.ACTIVE
    human_minutes: float | None = Field(default=None, gt=0)
    tags: list[str] = Field(default_factory=list)
    provenance: Provenance = Field(default_factory=Provenance)
    input: dict[str, Any]
    prompt: str | None = None
    reference_trajectory: list[str] = Field(default_factory=list)
    env: EnvSpec | None = None
    checks: CheckSpec = Field(default_factory=CheckSpec)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or " " in cleaned:
            raise ValueError("Case id must be non-empty and contain no whitespace")
        return cleaned


class BudgetConfig(BaseModel):
    """Default resource limits for a suite (enforced per sample)."""

    token_limit: int | None = 16_000
    time_limit_s: int | None = 120
    message_limit: int | None = 20
    cost_limit_usd: float | None = 0.50


class SuiteSpec(BaseModel):
    """Declarative specification for an evaluation suite (`suite.yaml`)."""

    name: str = Field(min_length=1)
    version: str = "1.0.0"
    description: str = ""
    adapter: str = "prompt_agent"  # "prompt_agent" | "tool_agent"
    system_prompt_file: str | None = None
    output_schema: str | None = None
    default_env: EnvSpec | None = None
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    default_epochs: int = Field(default=1, ge=1)
    splits: dict[str, str] = Field(
        default_factory=lambda: {
            "dev": "cases/dev.jsonl",
            "golden": "cases/golden.jsonl",
            "held_out": "cases/held_out/cases.jsonl",
        }
    )
    anchor_file: str | None = None
    gate_config: str | None = None
    tags: list[str] = Field(default_factory=list)
