"""Meta-evaluation health checks for suite saturation and golden-vs-held-out overfitting drift."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from eval_agent.metrics.store import DEFAULT_DB_PATH, EvalStore
from eval_agent.schema.case import Split


@dataclass(slots=True)
class MetaAuditReport:
    """Health report of an evaluation suite itself."""

    suite_name: str
    saturated_cases: list[str] = field(default_factory=list)
    golden_pass_at_1: float | None = None
    held_out_pass_at_1: float | None = None
    overfitting_gap: float | None = None
    overfitting_warning: bool = False
    recommendations: list[str] = field(default_factory=list)


def run_meta_audit(
    suite_name: str,
    db_path: Path = DEFAULT_DB_PATH,
    saturation_min_runs: int = 3,
    max_overfitting_gap: float = 0.10,
) -> MetaAuditReport:
    """Audit suite saturation and golden-vs-held-out score divergence using DuckDB history."""
    with EvalStore(db_path) as store:
        saturated = store.saturated_cases(suite_name, min_runs=saturation_min_runs)
        golden_runs = store.list_runs(suite_name=suite_name, split=Split.GOLDEN.value, limit=1)
        held_out_runs = store.list_runs(suite_name=suite_name, split=Split.HELD_OUT.value, limit=1)

    golden_p1 = golden_runs[0].pass_at_1 if golden_runs else None
    held_out_p1 = held_out_runs[0].pass_at_1 if held_out_runs else None

    gap: float | None = None
    overfit = False
    recommendations: list[str] = []

    if saturated:
        recommendations.append(
            f"Retire or harden {len(saturated)} saturated case(s) passing 100% across the last "
            f"{saturation_min_runs} runs: {', '.join(saturated[:10])}"
        )

    if golden_p1 is not None and held_out_p1 is not None:
        gap = golden_p1 - held_out_p1
        if gap > max_overfitting_gap:
            overfit = True
            recommendations.append(
                f"Golden ({golden_p1:.1%}) exceeds held_out ({held_out_p1:.1%}) by {gap:.1%} "
                f"(>{max_overfitting_gap:.0%}): likely prompt overfitting or contamination."
            )
    elif held_out_p1 is None:
        recommendations.append(
            "No held_out run recorded yet — add a private held_out split to monitor overfitting."
        )

    if not recommendations:
        recommendations.append("Suite health looks good: no saturation or drift warnings.")

    return MetaAuditReport(
        suite_name=suite_name,
        saturated_cases=saturated,
        golden_pass_at_1=golden_p1,
        held_out_pass_at_1=held_out_p1,
        overfitting_gap=gap,
        overfitting_warning=overfit,
        recommendations=recommendations,
    )
