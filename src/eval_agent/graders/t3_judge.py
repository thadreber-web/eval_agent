"""Tier 3: Calibrated multi-judge LLM rubric grading & Cohen's kappa anchor verification."""

from __future__ import annotations

import json
import statistics
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from eval_agent.graders.schemas import extract_json_object
from eval_agent.schema.case import Case
from eval_agent.schema.run import TierScore


class JudgeRubric(BaseModel):
    """Versioned rubric loaded from `configs/judge_rubrics/<name>.yaml`."""

    name: str
    version: str = "1.0.0"
    description: str = ""
    criteria: list[str]
    instructions: str
    pass_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    default_judges: list[str] = Field(default_factory=lambda: ["mockllm/model"])


class JudgeVote(BaseModel):
    """Single structured vote emitted by one judge model."""

    judge_model: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""
    evidence: list[str] = Field(default_factory=list)


class JudgeAnchor(BaseModel):
    """Human-labeled calibration example for measuring judge reliability."""

    id: str
    input_text: str
    candidate_output: str
    human_passed: bool
    human_score: float = Field(ge=0.0, le=1.0)
    notes: str = ""


@dataclass(slots=True)
class CalibrationReport:
    """Judge calibration health measured against human-labeled anchor examples."""

    rubric_name: str
    judge_models: list[str]
    total_anchors: int
    exact_agreement: float
    cohens_kappa: float
    mean_abs_score_error: float
    healthy: bool
    threshold_kappa: float = 0.75
    disagreements: list[dict[str, Any]] = field(default_factory=list)


JudgeCallable = Callable[[str, str], Awaitable[str]]


def load_rubric(rubric_name: str, rubrics_dir: Path | None = None) -> JudgeRubric:
    """Load a rubric YAML from `configs/judge_rubrics/`."""
    base = rubrics_dir or Path("configs/judge_rubrics")
    path = base / f"{rubric_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Judge rubric not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return JudgeRubric.model_validate(raw)


def load_anchors(anchor_file: Path) -> list[JudgeAnchor]:
    """Load human-labeled judge anchor examples from a JSONL file."""
    anchors: list[JudgeAnchor] = []
    for line in anchor_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        anchors.append(JudgeAnchor.model_validate(json.loads(stripped)))
    return anchors


def build_judge_prompt(rubric: JudgeRubric, input_text: str, candidate_output: str) -> str:
    """Construct the structured grading prompt for a Tier 3 judge."""
    criteria_block = "\n".join(f"- {c}" for c in rubric.criteria)
    return (
        f"You are a calibrated evaluation judge for rubric '{rubric.name}' (v{rubric.version}).\n"
        f"{rubric.instructions}\n\n"
        f"Criteria:\n{criteria_block}\n\n"
        f"--- TASK INPUT ---\n{input_text}\n\n"
        f"--- CANDIDATE OUTPUT ---\n{candidate_output}\n\n"
        'Respond ONLY with JSON: {"passed": true|false, "score": 0.0..1.0, '
        '"reasoning": "...", "evidence": ["..."]}.'
    )


def parse_judge_response(judge_model: str, raw_text: str, threshold: float) -> JudgeVote:
    """Parse structured JSON vote returned by a judge model."""
    obj, err = extract_json_object(raw_text)
    if err or obj is None:
        return JudgeVote(
            judge_model=judge_model,
            passed=False,
            score=0.0,
            reasoning=f"Unparseable judge response: {err}",
        )
    score = float(obj.get("score", 1.0 if obj.get("passed") else 0.0))
    score = max(0.0, min(1.0, score))
    passed = bool(obj["passed"]) if "passed" in obj else (score >= threshold)
    evidence_raw = obj.get("evidence", [])
    evidence = [str(e) for e in evidence_raw] if isinstance(evidence_raw, list) else []
    return JudgeVote(
        judge_model=judge_model,
        passed=passed,
        score=score,
        reasoning=str(obj.get("reasoning", "")),
        evidence=evidence,
    )


def aggregate_votes(votes: list[JudgeVote], threshold: float) -> TierScore:
    """Aggregate multi-judge votes via majority pass + median score."""
    if not votes:
        return TierScore(
            tier="t3",
            passed=False,
            score=0.0,
            explanation="No judge votes produced.",
        )
    scores = [v.score for v in votes]
    median_score = float(statistics.median(scores))
    yes_votes = sum(1 for v in votes if v.passed)
    majority_passed = yes_votes > (len(votes) / 2.0) and median_score >= threshold
    unanimous = yes_votes in {0, len(votes)}
    explanation = (
        f"Judge panel ({yes_votes}/{len(votes)} passed, median={median_score:.2f}, "
        f"{'unanimous' if unanimous else 'split'}): {votes[0].reasoning}"
    )
    return TierScore(
        tier="t3",
        passed=majority_passed,
        score=median_score,
        explanation=explanation.strip(),
        details={
            "votes": [v.model_dump(mode="json") for v in votes],
            "yes_votes": yes_votes,
            "total_votes": len(votes),
            "unanimous": unanimous,
            "median_score": median_score,
        },
    )


async def _default_inspect_judge_call(model_name: str, prompt: str) -> str:
    """Invoke an Inspect AI model provider for a judge call, resolving aliases & base URLs."""
    from inspect_ai.model import get_model

    from eval_agent.runner.models import load_model_registry

    registry = load_model_registry()
    cfg = registry.get_config(model_name)
    resolved = registry.resolve(model_name)
    kwargs: dict[str, Any] = dict(cfg.model_args) if cfg else {}
    if cfg and cfg.base_url:
        kwargs["base_url"] = cfg.base_url
    if cfg and cfg.api_key_env:
        kwargs.setdefault("api_key_var", cfg.api_key_env)
    model = get_model(resolved, **kwargs)
    response = await model.generate(prompt)
    return response.completion


async def grade_t3_judge(
    case: Case,
    input_text: str,
    candidate_output: str,
    t1_score: TierScore,
    rubrics_dir: Path | None = None,
    judge_fn: JudgeCallable | None = None,
) -> TierScore | None:
    """Execute Tier 3 rubric judge panel if case rules trigger it."""
    cfg = case.checks.t3_judge
    if cfg is None or not cfg.rubric or cfg.run_when == "never":
        return None

    if cfg.run_when == "t1_passed" and not t1_score.passed:
        return None
    if cfg.run_when == "on_hold_only":
        expected = (case.checks.t1_deterministic.expected_verdict or "").upper()
        predicted = str(t1_score.details.get("predicted_verdict") or "").upper()
        if expected != "HOLD" and predicted != "HOLD":
            return None

    rubric = load_rubric(cfg.rubric, rubrics_dir=rubrics_dir)
    judges = cfg.judge_models or rubric.default_judges
    prompt = build_judge_prompt(rubric, input_text, candidate_output)
    caller = judge_fn or _default_inspect_judge_call

    votes: list[JudgeVote] = []
    for judge_model in judges:
        raw = await caller(judge_model, prompt)
        votes.append(parse_judge_response(judge_model, raw, threshold=cfg.min_score))
    return aggregate_votes(votes, threshold=cfg.min_score)


def compute_cohens_kappa(human_labels: list[bool], judge_labels: list[bool]) -> float:
    """Compute binary Cohen's kappa between human anchors and judge decisions."""
    if not human_labels or len(human_labels) != len(judge_labels):
        return 0.0
    n = len(human_labels)
    agree = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if h == j)
    p_o = agree / n
    p_h_yes = sum(1 for h in human_labels if h) / n
    p_j_yes = sum(1 for j in judge_labels if j) / n
    p_e = (p_h_yes * p_j_yes) + ((1.0 - p_h_yes) * (1.0 - p_j_yes))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


async def calibrate_judge(
    rubric_name: str,
    anchor_file: Path,
    judge_models: list[str] | None = None,
    rubrics_dir: Path | None = None,
    judge_fn: JudgeCallable | None = None,
    min_kappa: float = 0.75,
) -> CalibrationReport:
    """Run a judge panel against human-labeled anchors and compute agreement & Cohen's kappa."""
    rubric = load_rubric(rubric_name, rubrics_dir=rubrics_dir)
    anchors = load_anchors(anchor_file)
    models = judge_models or rubric.default_judges
    caller = judge_fn or _default_inspect_judge_call

    human_bools: list[bool] = []
    judge_bools: list[bool] = []
    abs_errors: list[float] = []
    disagreements: list[dict[str, Any]] = []

    for anchor in anchors:
        prompt = build_judge_prompt(rubric, anchor.input_text, anchor.candidate_output)
        votes = [
            parse_judge_response(m, await caller(m, prompt), threshold=rubric.pass_threshold)
            for m in models
        ]
        agg = aggregate_votes(votes, threshold=rubric.pass_threshold)
        human_bools.append(anchor.human_passed)
        judge_bools.append(agg.passed)
        abs_errors.append(abs(anchor.human_score - agg.score))
        if anchor.human_passed != agg.passed:
            disagreements.append(
                {
                    "anchor_id": anchor.id,
                    "human_passed": anchor.human_passed,
                    "judge_passed": agg.passed,
                    "human_score": anchor.human_score,
                    "judge_score": agg.score,
                    "explanation": agg.explanation,
                }
            )

    total = len(anchors)
    exact = (
        sum(1 for h, j in zip(human_bools, judge_bools, strict=True) if h == j) / total
        if total
        else 0.0
    )
    kappa = compute_cohens_kappa(human_bools, judge_bools)
    mae = (sum(abs_errors) / total) if total else 0.0

    return CalibrationReport(
        rubric_name=rubric.name,
        judge_models=models,
        total_anchors=total,
        exact_agreement=exact,
        cohens_kappa=kappa,
        mean_abs_score_error=mae,
        healthy=kappa >= min_kappa,
        threshold_kappa=min_kappa,
        disagreements=disagreements,
    )
