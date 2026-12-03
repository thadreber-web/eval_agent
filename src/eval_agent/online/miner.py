"""Mine production trace failures into draft inbox cases and promote reviewed cases."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from eval_agent.datasets.loader import load_suite_spec
from eval_agent.graders.schemas import extract_json_object
from eval_agent.schema.case import (
    Case,
    CaseStatus,
    CheckSpec,
    Provenance,
    ProvenanceSource,
    Split,
    T1Checks,
)
from eval_agent.telemetry.trace_ingest import TraceRecord, ingest_prod_traces
from eval_agent.triage.scanners import run_heuristic_scanners


@dataclass(slots=True)
class MinedCandidate:
    """Summary of a draft case written to `cases/_inbox/` for human review."""

    case_id: str
    trace_id: str
    reasons: list[str]
    inbox_path: Path


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-")
    return cleaned[:40] or "mined"


def _analyze_trace(trace: TraceRecord, expected_schema: str | None) -> list[str]:
    """Identify why a production trace is a candidate regression case."""
    reasons: list[str] = []
    if trace.error:
        reasons.append(f"runtime_error:{trace.error[:80]}")
    if trace.user_feedback and any(
        tok in trace.user_feedback.lower() for tok in ("down", "wrong", "bad", "correct", "disagree")
    ):
        reasons.append(f"user_feedback:{trace.user_feedback}")

    if expected_schema:
        obj, err = extract_json_object(trace.output_text)
        if err or obj is None:
            reasons.append(f"invalid_json:{err}")

    findings = run_heuristic_scanners("prod", trace.trace_id, 1, trace.output_text)
    for finding in findings:
        if finding.detected:
            reasons.append(f"scanner:{finding.scanner_name}")

    return reasons


def mine_prod_traces(
    traces_path: Path,
    suite_dir: Path,
    max_cases: int = 25,
) -> list[MinedCandidate]:
    """Scan production traces, cluster failures/disagreements, and write draft YAML cases to `_inbox/`."""
    spec = load_suite_spec(suite_dir)
    traces = ingest_prod_traces(traces_path)
    inbox_dir = suite_dir / "cases" / "_inbox"
    inbox_dir.mkdir(parents=True, exist_ok=True)

    mined: list[MinedCandidate] = []
    for trace in traces:
        if len(mined) >= max_cases:
            break
        reasons = _analyze_trace(trace, spec.output_schema)
        if not reasons:
            continue

        case_id = f"mined-{_slugify(trace.trace_id)}"
        suggested_verdict: str | None = None
        if trace.user_feedback and "corrected:" in trace.user_feedback.lower():
            suggested_verdict = trace.user_feedback.split(":", 1)[1].strip().upper()

        draft_case = Case(
            id=case_id,
            suite=spec.name,
            split=Split.GOLDEN,
            status=CaseStatus.DRAFT,
            tags=["prod_mined", *[r.split(":")[0] for r in reasons]],
            provenance=Provenance(
                source=ProvenanceSource.PROD_MINED,
                source_trace_id=trace.trace_id,
                notes="; ".join(reasons),
            ),
            input=trace.input_data or {"prompt": trace.prompt_text},
            prompt=trace.prompt_text or None,
            checks=CheckSpec(
                t1_deterministic=T1Checks(
                    schema=spec.output_schema,
                    expected_verdict=suggested_verdict,
                )
            ),
            metadata={
                "original_model": trace.model_id,
                "original_output_excerpt": trace.output_text[:400],
            },
        )

        out_path = inbox_dir / f"{case_id}.yaml"
        out_path.write_text(
            yaml.safe_dump(draft_case.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        mined.append(
            MinedCandidate(
                case_id=case_id,
                trace_id=trace.trace_id,
                reasons=reasons,
                inbox_path=out_path,
            )
        )

    return mined


def promote_case(
    inbox_case_path: Path,
    suite_dir: Path,
    target_split: Split = Split.GOLDEN,
    expected_verdict: str | None = None,
) -> Case:
    """Promote a reviewed `_inbox` YAML case into an active split JSONL file."""
    spec = load_suite_spec(suite_dir)
    raw = yaml.safe_load(inbox_case_path.read_text(encoding="utf-8"))
    case = Case.model_validate(raw)
    case.suite = spec.name
    case.split = target_split
    case.status = CaseStatus.ACTIVE
    if expected_verdict:
        case.checks.t1_deterministic.expected_verdict = expected_verdict.upper()

    split_rel = spec.splits.get(target_split.value)
    if not split_rel:
        raise ValueError(f"Split '{target_split.value}' not configured in {suite_dir / 'suite.yaml'}")

    dest_file = suite_dir / split_rel
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    with dest_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(case.model_dump(mode="json"), ensure_ascii=False) + "\n")

    inbox_case_path.unlink(missing_ok=True)
    return case
