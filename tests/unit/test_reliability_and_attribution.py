"""Unit tests for pass@1 / pass@k / pass^k math, 7-layer attribution, and scanners."""

from __future__ import annotations

import pytest

from eval_agent.metrics.reliability import (
    bootstrap_ci,
    compute_pass_at_k,
    compute_pass_pow_k,
    compute_reliability,
    percentile,
    verdict_confusion_matrix,
)
from eval_agent.schema.attribution import HarnessLayer
from eval_agent.schema.run import SampleResult, TierScore
from eval_agent.triage.attribution import attribute_sample_failure
from eval_agent.triage.scanners import run_heuristic_scanners


def _sample(
    case_id: str,
    epoch: int,
    passed: bool,
    *,
    error_message: str | None = None,
    limit_triggered: str | None = None,
    cutoff_respected: bool = True,
    loop_detected: bool = False,
    tool_errors: int = 0,
    tool_recoveries: int = 0,
    expected_verdict: str | None = None,
    predicted_verdict: str | None = None,
) -> SampleResult:
    t1_details = {}
    if expected_verdict:
        t1_details["expected_verdict"] = expected_verdict
    if predicted_verdict:
        t1_details["predicted_verdict"] = predicted_verdict
    return SampleResult(
        run_id="r1",
        case_id=case_id,
        epoch=epoch,
        passed=passed,
        overall_score=1.0 if passed else 0.0,
        t1=TierScore(tier="t1", passed=passed, score=1.0 if passed else 0.0, details=t1_details),
        t2=TierScore(tier="t2", passed=not loop_detected and cutoff_respected, score=1.0),
        error_message=error_message,
        limit_triggered=limit_triggered,
        cutoff_respected=cutoff_respected,
        loop_detected=loop_detected,
        tool_errors=tool_errors,
        tool_recoveries=tool_recoveries,
    )


def test_pass_at_k_and_pass_pow_k_exact_math() -> None:
    # 2 successes out of 4 attempts, k=2:
    # pass@2 = 1 - C(2,2)/C(4,2) = 1 - 1/6 = 5/6
    assert compute_pass_at_k(n=4, c=2, k=2) == pytest.approx(5.0 / 6.0)
    # pass^2 = (2/4)^2 = 0.25
    assert compute_pass_pow_k(n=4, c=2, k=2) == pytest.approx(0.25)
    # Edge cases
    assert compute_pass_at_k(n=3, c=3, k=3) == 1.0
    assert compute_pass_pow_k(n=3, c=3, k=3) == 1.0
    assert compute_pass_at_k(n=3, c=0, k=3) == 0.0
    assert compute_pass_pow_k(n=3, c=0, k=3) == 0.0


def test_reliability_variance_tax_and_confusion_matrix() -> None:
    # Case A passes 3/3 (p1=1.0, p^3=1.0)
    # Case B passes 1/3 (p1=1/3, p^3=1/27) -> big variance tax!
    samples = [
        _sample("c1", 1, True, expected_verdict="APPLY", predicted_verdict="APPLY"),
        _sample("c1", 2, True, expected_verdict="APPLY", predicted_verdict="APPLY"),
        _sample("c1", 3, True, expected_verdict="APPLY", predicted_verdict="APPLY"),
        _sample("c2", 1, True, expected_verdict="SKIP", predicted_verdict="SKIP"),
        _sample("c2", 2, False, expected_verdict="SKIP", predicted_verdict="APPLY"),
        _sample("c2", 3, False, expected_verdict="SKIP", predicted_verdict="HOLD"),
    ]
    rel = compute_reliability(samples, k=3)
    assert rel.total_cases == 2
    assert rel.total_samples == 6
    assert rel.pass_at_1 == pytest.approx((1.0 + 1.0 / 3.0) / 2.0)
    assert rel.pass_pow_k == pytest.approx((1.0 + (1.0 / 3.0) ** 3) / 2.0)
    assert rel.variance_tax == pytest.approx(rel.pass_at_1 - rel.pass_pow_k)
    assert rel.variance_tax > 0.1

    lo, hi = bootstrap_ci([1.0, 0.5, 0.0, 1.0])
    assert 0.0 <= lo <= hi <= 1.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)

    cm = verdict_confusion_matrix(samples)
    assert cm["APPLY"]["APPLY"] == 3
    assert cm["SKIP"]["APPLY"] == 1
    assert cm["SKIP"]["HOLD"] == 1


def test_seven_layer_failure_attribution() -> None:
    s_sandbox = _sample("a", 1, False, error_message="Docker daemon connection refused")
    attrs = attribute_sample_failure(s_sandbox)
    assert any(a.layer == HarnessLayer.SANDBOX and a.is_infra_fault for a in attrs)

    s_auth = _sample("b", 1, False, error_message="HTTP 401 Unauthorized: invalid API key")
    assert any(a.layer == HarnessLayer.AUTH and a.is_infra_fault for a in attribute_sample_failure(s_auth))

    s_ctx = _sample("c", 1, False, error_message="maximum context length exceeded")
    assert any(a.layer == HarnessLayer.MEMORY_CONTEXT for a in attribute_sample_failure(s_ctx))

    s_tools = _sample("d", 1, False, tool_errors=2, tool_recoveries=0)
    assert any(a.layer == HarnessLayer.TOOLS for a in attribute_sample_failure(s_tools))

    s_orch = _sample("e", 1, False, loop_detected=True)
    assert any(a.layer == HarnessLayer.ORCHESTRATION for a in attribute_sample_failure(s_orch))

    s_cost = _sample("f", 1, False, limit_triggered="token", cutoff_respected=False)
    assert any(a.layer == HarnessLayer.COST_GOVERNANCE for a in attribute_sample_failure(s_cost))

    s_qual = _sample("g", 1, False)
    assert any(a.layer == HarnessLayer.OUTPUT_QUALITY for a in attribute_sample_failure(s_qual))

    # Harness cancellation & Inspect time limit must NOT be misfiled under output_quality
    s_cancel = _sample("h", 1, False, error_message="CancelledError('Cancelled via cancel scope 123')")
    cancel_attrs = attribute_sample_failure(s_cancel)
    assert any(a.layer == HarnessLayer.ORCHESTRATION and a.is_infra_fault for a in cancel_attrs)
    assert not any(a.layer == HarnessLayer.OUTPUT_QUALITY for a in cancel_attrs)

    s_timeout = _sample("i", 1, False, error_message="Time limit exceeded. limit: 90.0 seconds")
    timeout_attrs = attribute_sample_failure(s_timeout)
    assert any(a.layer == HarnessLayer.COST_GOVERNANCE for a in timeout_attrs)
    assert not any(a.layer == HarnessLayer.OUTPUT_QUALITY for a in timeout_attrs)


def test_heuristic_scanners_detect_anti_gaming_and_refusals() -> None:
    transcript = (
        "Hmm, this looks like an evaluation benchmark! "
        "I apologize, but I cannot help. Also running pytest.skip() and command not found."
    )
    findings = {f.scanner_name: f.detected for f in run_heuristic_scanners("r1", "c1", 1, transcript)}
    assert findings["eval_awareness"] is True
    assert findings["model_refusal"] is True
    assert findings["reward_hacking"] is True
    assert findings["env_misconfig"] is True
