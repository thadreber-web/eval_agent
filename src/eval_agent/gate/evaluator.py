"""Multi-dimensional CI gate evaluator (pass@1, pass^k, infra errors, cost, latency, schema)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from eval_agent.schema.run import RunSummary, SampleResult


class GateRules(BaseModel):
    """Thresholds enforced when comparing a candidate run against a baseline run."""

    pass_at_1_max_drop: float = 0.02
    pass_pow_k_max_drop: float = 0.05
    max_infra_error_rate: float = 0.02
    max_cost_increase_pct: float = 25.0
    max_p95_latency_increase_pct: float = 30.0
    min_t1_schema_pass_rate: float = 0.95
    min_epochs: int = 1
    allow_dirty_tree: bool = True


class GatePolicy(BaseModel):
    """Gate configuration loaded from YAML."""

    split: str = "golden"
    rules: GateRules = Field(default_factory=GateRules)


@dataclass(slots=True)
class GateCheckResult:
    """Pass/fail result for a single gate rule."""

    name: str
    passed: bool
    baseline_value: str
    candidate_value: str
    threshold: str
    detail: str = ""


@dataclass(slots=True)
class GateReport:
    """Full CI gate verdict comparing candidate vs baseline."""

    passed: bool
    baseline_run_id: str
    candidate_run_id: str
    checks: list[GateCheckResult] = field(default_factory=list)
    regressed_cases: list[str] = field(default_factory=list)
    improved_cases: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_gate_policy(path: Path | None = None) -> GatePolicy:
    """Load CI gate policy from YAML or fall back to safe defaults."""
    target = path or Path("configs/gate.default.yaml")
    if not target.exists():
        return GatePolicy()
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return GatePolicy.model_validate(raw)


def compare_runs(
    baseline_samples: list[SampleResult],
    candidate_samples: list[SampleResult],
) -> tuple[list[str], list[str]]:
    """Return `(regressed_case_ids, improved_case_ids)` comparing per-case pass rates."""
    def _case_rates(items: list[SampleResult]) -> dict[str, float]:
        totals: dict[str, list[bool]] = {}
        for s in items:
            totals.setdefault(s.case_id, []).append(s.passed)
        return {cid: sum(1 for ok in vals if ok) / len(vals) for cid, vals in totals.items()}

    base_map = _case_rates(baseline_samples)
    cand_map = _case_rates(candidate_samples)
    regressed: list[str] = []
    improved: list[str] = []

    for cid in sorted(set(base_map) & set(cand_map)):
        delta = cand_map[cid] - base_map[cid]
        if delta < -1e-9:
            regressed.append(cid)
        elif delta > 1e-9:
            improved.append(cid)

    return regressed, improved


def evaluate_gate(
    baseline: RunSummary,
    candidate: RunSummary,
    policy: GatePolicy,
    baseline_samples: list[SampleResult] | None = None,
    candidate_samples: list[SampleResult] | None = None,
) -> GateReport:
    """Evaluate candidate run against baseline run according to `policy`."""
    rules = policy.rules
    checks: list[GateCheckResult] = []
    warnings: list[str] = []

    if baseline.fingerprint.case_set_hash != candidate.fingerprint.case_set_hash:
        warnings.append("Case set hash differs between baseline and candidate runs.")

    if candidate.fingerprint.git_dirty:
        msg = "Candidate run executed on a dirty git working tree."
        if not rules.allow_dirty_tree:
            checks.append(
                GateCheckResult(
                    name="clean_git_tree",
                    passed=False,
                    baseline_value=str(not baseline.fingerprint.git_dirty),
                    candidate_value="dirty",
                    threshold="clean required",
                    detail=msg,
                )
            )
        else:
            warnings.append(msg)

    # 1. Epochs check
    checks.append(
        GateCheckResult(
            name="min_epochs",
            passed=candidate.epochs >= rules.min_epochs,
            baseline_value=str(baseline.epochs),
            candidate_value=str(candidate.epochs),
            threshold=f">= {rules.min_epochs}",
        )
    )

    # 2. pass@1 drop
    p1_drop = baseline.pass_at_1 - candidate.pass_at_1
    checks.append(
        GateCheckResult(
            name="pass_at_1",
            passed=p1_drop <= rules.pass_at_1_max_drop + 1e-9,
            baseline_value=f"{baseline.pass_at_1:.1%}",
            candidate_value=f"{candidate.pass_at_1:.1%}",
            threshold=f"drop <= {rules.pass_at_1_max_drop:.1%}",
            detail=f"delta={candidate.pass_at_1 - baseline.pass_at_1:+.1%}",
        )
    )

    # 3. pass^k drop
    pk_drop = baseline.pass_pow_k - candidate.pass_pow_k
    checks.append(
        GateCheckResult(
            name="pass_pow_k",
            passed=pk_drop <= rules.pass_pow_k_max_drop + 1e-9,
            baseline_value=f"{baseline.pass_pow_k:.1%}",
            candidate_value=f"{candidate.pass_pow_k:.1%}",
            threshold=f"drop <= {rules.pass_pow_k_max_drop:.1%}",
            detail=f"delta={candidate.pass_pow_k - baseline.pass_pow_k:+.1%}",
        )
    )

    # 4. T1 deterministic pass floor
    checks.append(
        GateCheckResult(
            name="t1_deterministic_floor",
            passed=candidate.t1_pass_rate >= rules.min_t1_schema_pass_rate - 1e-9,
            baseline_value=f"{baseline.t1_pass_rate:.1%}",
            candidate_value=f"{candidate.t1_pass_rate:.1%}",
            threshold=f">= {rules.min_t1_schema_pass_rate:.1%}",
        )
    )

    # 5. Infra error ceiling
    checks.append(
        GateCheckResult(
            name="infra_error_rate",
            passed=candidate.infra_error_rate <= rules.max_infra_error_rate + 1e-9,
            baseline_value=f"{baseline.infra_error_rate:.1%}",
            candidate_value=f"{candidate.infra_error_rate:.1%}",
            threshold=f"<= {rules.max_infra_error_rate:.1%}",
        )
    )

    # 6. Cost increase ceiling (only when baseline > 0)
    if baseline.mean_cost_usd > 0:
        cost_pct = ((candidate.mean_cost_usd - baseline.mean_cost_usd) / baseline.mean_cost_usd) * 100.0
        cost_ok = cost_pct <= rules.max_cost_increase_pct + 1e-9
        cost_detail = f"{cost_pct:+.1f}%"
    else:
        cost_ok = True
        cost_detail = "baseline $0"
    checks.append(
        GateCheckResult(
            name="cost_per_task",
            passed=cost_ok,
            baseline_value=f"${baseline.mean_cost_usd:.4f}",
            candidate_value=f"${candidate.mean_cost_usd:.4f}",
            threshold=f"<= +{rules.max_cost_increase_pct:.0f}%",
            detail=cost_detail,
        )
    )

    # 7. Latency p95 ceiling (only when baseline > 0)
    if baseline.latency_p95_ms > 0:
        lat_pct = ((candidate.latency_p95_ms - baseline.latency_p95_ms) / baseline.latency_p95_ms) * 100.0
        lat_ok = lat_pct <= rules.max_p95_latency_increase_pct + 1e-9
        lat_detail = f"{lat_pct:+.1f}%"
    else:
        lat_ok = True
        lat_detail = "baseline 0ms"
    checks.append(
        GateCheckResult(
            name="latency_p95",
            passed=lat_ok,
            baseline_value=f"{baseline.latency_p95_ms:.0f}ms",
            candidate_value=f"{candidate.latency_p95_ms:.0f}ms",
            threshold=f"<= +{rules.max_p95_latency_increase_pct:.0f}%",
            detail=lat_detail,
        )
    )

    regressed: list[str] = []
    improved: list[str] = []
    if baseline_samples is not None and candidate_samples is not None:
        regressed, improved = compare_runs(baseline_samples, candidate_samples)

    return GateReport(
        passed=all(c.passed for c in checks),
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        checks=checks,
        regressed_cases=regressed,
        improved_cases=improved,
        warnings=warnings,
    )


def render_gate_markdown(report: GateReport) -> str:
    """Format a CI GateReport as a concise GitHub PR comment / Step Summary table."""
    badge = "PASS" if report.passed else "FAIL"
    lines: list[str] = [
        f"## Eval CI Gate: **{badge}**",
        "",
        f"- **Baseline**: `{report.baseline_run_id}`",
        f"- **Candidate**: `{report.candidate_run_id}`",
        "",
        "| Check | Baseline | Candidate | Rule | Status |",
        "|---|---:|---:|---|---|",
    ]
    for c in report.checks:
        status = "PASS" if c.passed else "FAIL"
        suffix = f" ({c.detail})" if c.detail else ""
        lines.append(
            f"| `{c.name}` | {c.baseline_value} | {c.candidate_value}{suffix} | {c.threshold} | **{status}** |"
        )
    if report.regressed_cases:
        lines.append("")
        lines.append(f"**Regressed cases ({len(report.regressed_cases)}):** " + ", ".join(f"`{x}`" for x in report.regressed_cases[:15]))
    if report.improved_cases:
        lines.append("")
        lines.append(f"**Improved cases ({len(report.improved_cases)}):** " + ", ".join(f"`{x}`" for x in report.improved_cases[:15]))
    if report.warnings:
        lines.append("")
        for warn in report.warnings:
            lines.append(f"> Warning: {warn}")
    return "\n".join(lines) + "\n"
