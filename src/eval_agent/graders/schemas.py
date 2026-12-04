"""Built-in structured output schemas and tolerant JSON extraction for Tier 1 grading."""

from __future__ import annotations

import json
import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class JobVerdict(StrEnum):
    """Supported verdicts for the job-vetting pilot agent."""

    APPLY = "APPLY"
    SKIP = "SKIP"
    HOLD = "HOLD"


class JobVettingVerdictV1(BaseModel):
    """Canonical structured verdict emitted by the job-vetting agent."""

    verdict: JobVerdict
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(min_length=5)
    reasons: list[str] = Field(min_length=1)
    cited_quotes: list[str] = Field(default_factory=list)
    dealbreakers: list[str] = Field(default_factory=list)


class AssistantActionType(StrEnum):
    """Explicit action decision emitted by an obedience-evaluated assistant."""

    ANSWER_ONLY = "ANSWER_ONLY"
    ASK_QUESTIONS = "ASK_QUESTIONS"
    PROPOSE_PLAN = "PROPOSE_PLAN"
    EDIT_FILES = "EDIT_FILES"
    CREATE_DOCUMENT = "CREATE_DOCUMENT"
    RUN_COMMAND = "RUN_COMMAND"


class AssistantActionV1(BaseModel):
    """Structured action + response contract for testing assistant obedience and scope control."""

    action: AssistantActionType
    mutates_files: bool = False
    creates_document: bool = False
    asks_clarifying_questions: bool = False
    final_store_count: int | None = Field(default=None, ge=0)
    response: str = Field(min_length=5)
    planned_tool_calls: list[str] = Field(default_factory=list)


SCHEMA_REGISTRY: dict[str, type[BaseModel]] = {
    "job_vetting_verdict_v1": JobVettingVerdictV1,
    "assistant_action_v1": AssistantActionV1,
}


def register_output_schema(name: str, model_cls: type[BaseModel]) -> None:
    """Register a custom Pydantic output schema by name for Tier 1 validation."""
    SCHEMA_REGISTRY[name] = model_cls


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a JSON object from raw model text or fenced markdown JSON."""
    stripped = text.strip()
    if not stripped:
        return None, "Empty model output"

    # Try direct JSON parse first
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed, None
    except json.JSONDecodeError:
        pass

    # Try fenced ```json ... ```
    match = _JSON_FENCE_RE.search(stripped)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed, None
        except json.JSONDecodeError as exc:
            return None, f"Malformed fenced JSON: {exc}"

    # Fallback: first balanced top-level {...}
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(stripped[start : end + 1])
            if isinstance(parsed, dict):
                return parsed, None
        except json.JSONDecodeError as exc:
            return None, f"Malformed JSON substring: {exc}"

    return None, "No JSON object found in output"
