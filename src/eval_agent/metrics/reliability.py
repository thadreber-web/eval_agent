"""Reliability statistics: pass@1, unbiased pass@k, pass^k, variance tax, and bootstrap CIs."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass

from eval_agent.schema.run import SampleResult


@dataclass(slots=True)
class ReliabilityMetrics:
    """Aggregated capability and reliability metrics across multi-epoch attempts."""

    epochs: int
    total_cases: int
    total_samples: int
    pass_at_1: float
    pass_at_k: float
    pass_pow_k: float
    variance_tax: float
    ci_low: float
    ci_high: float


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k: P(>=1 success in k draws without replacement from n).

    Formula (Chen et al., Codex): 1 - C(n - c, k) / C(n, k).
    """
    if n <= 0 or k <= 0:
        return 0.0
    effective_k = min(k, n)
    if n - c < effective_k:
        return 1.0
    return 1.0 - (math.comb(n - c, effective_k) / math.comb(n, effective_k))


def compute_pass_pow_k(n: int, c: int, k: int) -> float:
    """Reliability estimator pass^k: probability that all k trials succeed.

    Uses exact empirical probability (c / n)^k when estimating repeated independent trials,
    matching the Tau-bench / 2026 reliability definition.
    """
    if n <= 0 or k <= 0:
        return 0.0
    p = c / n
    return p**k


def bootstrap_ci(
    values: list[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap confidence interval for the mean."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])

    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(values[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    low_idx = max(0, int(alpha * n_resamples))
    high_idx = min(n_resamples - 1, int((1.0 - alpha) * n_resamples))
    return (means[low_idx], means[high_idx])


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) without external numpy dependency."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    weight = rank - lo
    return float(ordered[lo] * (1.0 - weight) + ordered[hi] * weight)


def compute_reliability(samples: list[SampleResult], k: int | None = None) -> ReliabilityMetrics:
    """Compute pass@1, pass@k, pass^k, and variance_tax grouped by case_id."""
    if not samples:
        return ReliabilityMetrics(
            epochs=k or 1,
            total_cases=0,
            total_samples=0,
            pass_at_1=0.0,
            pass_at_k=0.0,
            pass_pow_k=0.0,
            variance_tax=0.0,
            ci_low=0.0,
            ci_high=0.0,
        )

    by_case: dict[str, list[bool]] = defaultdict(list)
    for sample in samples:
        by_case[sample.case_id].append(sample.passed)

    observed_k = k or max(len(v) for v in by_case.values())
    per_case_p1: list[float] = []
    per_case_pk: list[float] = []
    per_case_pow_k: list[float] = []

    for outcomes in by_case.values():
        n = len(outcomes)
        c = sum(1 for ok in outcomes if ok)
        per_case_p1.append(c / n)
        per_case_pk.append(compute_pass_at_k(n, c, min(observed_k, n)))
        per_case_pow_k.append(compute_pass_pow_k(n, c, observed_k))

    pass_at_1 = sum(per_case_p1) / len(per_case_p1)
    pass_at_k = sum(per_case_pk) / len(per_case_pk)
    pass_pow_k = sum(per_case_pow_k) / len(per_case_pow_k)
    ci_low, ci_high = bootstrap_ci(per_case_p1)

    return ReliabilityMetrics(
        epochs=observed_k,
        total_cases=len(by_case),
        total_samples=len(samples),
        pass_at_1=pass_at_1,
        pass_at_k=pass_at_k,
        pass_pow_k=pass_pow_k,
        variance_tax=max(0.0, pass_at_1 - pass_pow_k),
        ci_low=ci_low,
        ci_high=ci_high,
    )


def verdict_confusion_matrix(samples: list[SampleResult]) -> dict[str, dict[str, int]]:
    """Build expected -> predicted confusion counts from T1 verdict details."""
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for sample in samples:
        expected = sample.t1.details.get("expected_verdict")
        predicted = sample.t1.details.get("predicted_verdict") or "INVALID"
        if expected:
            matrix[str(expected)][str(predicted)] += 1
    return {k: dict(v) for k, v in matrix.items()}
