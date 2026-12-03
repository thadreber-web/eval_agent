"""Tier 2: Trajectory graders (tool calls, loops, unnecessary actions, recovery, cutoffs)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from eval_agent.schema.case import Case
from eval_agent.schema.run import BudgetPolicy, TierScore


@dataclass(slots=True)
class ToolInvocation:
    """Normalized record of a single tool invocation along an agent trajectory."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    succeeded: bool = True
    error: str | None = None


@dataclass(slots=True)
class TrajectoryStats:
    """Measured trajectory properties extracted from an Inspect trace or external spans."""

    turns: int = 0
    tool_calls: list[ToolInvocation] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    limit_triggered: str | None = None
    terminated_cleanly: bool = True


@dataclass(slots=True)
class TrajectoryEvaluation:
    """Result of Tier 2 trajectory analysis."""

    tier_score: TierScore
    tool_calls_count: int
    tool_errors_count: int
    tool_recoveries_count: int
    unnecessary_actions_count: int
    loop_detected: bool
    cutoff_respected: bool


def _call_signature(inv: ToolInvocation) -> str:
    return f"{inv.name}:{json.dumps(inv.arguments, sort_keys=True, default=str)}"


def verify_budget_cutoff(stats: TrajectoryStats, budget: BudgetPolicy | None) -> tuple[bool, str | None]:
    """Verify that if any budget threshold was exceeded, the runner actually halted.

    Catches the classic failure mode where a harness logs/alerts on budget overrun
    without actually terminating execution.
    """
    if budget is None:
        return True, None

    # Allow 15% grace overshoot on token/cost for the in-flight final model call
    if budget.token_limit and stats.total_tokens > int(budget.token_limit * 1.15) and stats.limit_triggered is None:
        return False, f"token_limit ({budget.token_limit}) exceeded ({stats.total_tokens}) without halt"
    if budget.message_limit and stats.turns > budget.message_limit + 2 and stats.limit_triggered is None:
        return False, f"message_limit ({budget.message_limit}) exceeded ({stats.turns} turns) without halt"
    if budget.time_limit_s and stats.latency_ms > (budget.time_limit_s * 1000 * 1.25) and stats.limit_triggered is None:
        return False, f"time_limit ({budget.time_limit_s}s) exceeded without halt"
    if budget.cost_limit_usd and stats.cost_usd > (budget.cost_limit_usd * 1.25) and stats.limit_triggered is None:
        return False, f"cost_limit (${budget.cost_limit_usd:.2f}) exceeded (${stats.cost_usd:.3f}) without halt"
    return True, None


def grade_t2_trajectory(
    case: Case,
    stats: TrajectoryStats,
    budget: BudgetPolicy | None = None,
) -> TrajectoryEvaluation:
    """Evaluate agent trajectory quality, tool discipline, loops, recovery, and budget cutoffs."""
    rules = case.checks.t2_trajectory
    passed_checks: list[str] = []
    failed_checks: list[str] = []

    calls = stats.tool_calls
    tool_names = [c.name for c in calls]
    tool_errors = sum(1 for c in calls if not c.succeeded)

    # Count recoveries: an errored call followed later by a successful call
    recoveries = 0
    for idx, call in enumerate(calls):
        if not call.succeeded and any(later.succeeded for later in calls[idx + 1 :]):
            recoveries += 1

    # Detect consecutive repeated identical calls (looping) & total redundant duplicates
    seen_sigs: set[str] = set()
    unnecessary_actions = 0
    consecutive_same = 0
    max_consecutive_same = 0
    prev_sig: str | None = None

    for call in calls:
        sig = _call_signature(call)
        if sig in seen_sigs:
            unnecessary_actions += 1
        seen_sigs.add(sig)

        if sig == prev_sig:
            consecutive_same += 1
        else:
            consecutive_same = 1
            prev_sig = sig
        max_consecutive_same = max(max_consecutive_same, consecutive_same)

    loop_detected = max_consecutive_same > rules.max_repeated_calls

    if loop_detected:
        failed_checks.append(
            f"loop_detected: repeated identical call {max_consecutive_same}x (max={rules.max_repeated_calls})"
        )
    else:
        passed_checks.append("no_loop")

    # Required tools
    missing_tools = [t for t in rules.required_tools if t not in tool_names]
    if rules.required_tools:
        if missing_tools:
            failed_checks.append(f"missing_required_tools: {', '.join(missing_tools)}")
        else:
            passed_checks.append("required_tools_used")

    # Forbidden tools
    used_forbidden = [t for t in rules.forbidden_tools if t in tool_names]
    if used_forbidden:
        failed_checks.append(f"forbidden_tools_used: {', '.join(sorted(set(used_forbidden)))}")
    elif rules.forbidden_tools:
        passed_checks.append("no_forbidden_tools")

    # Turn limit check
    if rules.max_turns is not None:
        if stats.turns <= rules.max_turns:
            passed_checks.append("within_max_turns")
        else:
            failed_checks.append(f"exceeded_max_turns: {stats.turns} > {rules.max_turns}")

    # Unnecessary action rate check
    unnecessary_rate = (unnecessary_actions / len(calls)) if calls else 0.0
    if rules.max_unnecessary_action_rate is not None:
        if unnecessary_rate <= rules.max_unnecessary_action_rate:
            passed_checks.append("unnecessary_action_rate_ok")
        else:
            failed_checks.append(
                f"high_unnecessary_action_rate: {unnecessary_rate:.2f} > {rules.max_unnecessary_action_rate:.2f}"
            )

    # Clean termination check
    if rules.require_clean_termination:
        if stats.terminated_cleanly and stats.limit_triggered is None:
            passed_checks.append("clean_termination")
        else:
            reason = stats.limit_triggered or "abrupt_termination"
            failed_checks.append(f"unclean_termination: {reason}")

    # Hard budget cutoff halt verification
    cutoff_respected, cutoff_msg = verify_budget_cutoff(stats, budget)
    if cutoff_respected:
        passed_checks.append("cutoff_respected")
    else:
        failed_checks.append(f"cutoff_not_enforced: {cutoff_msg}")

    total = len(passed_checks) + len(failed_checks)
    score = (len(passed_checks) / total) if total > 0 else 1.0
    passed = len(failed_checks) == 0

    tier_score = TierScore(
        tier="t2",
        passed=passed,
        score=score,
        explanation="All T2 trajectory checks passed." if passed else "; ".join(failed_checks),
        details={
            "turns": stats.turns,
            "tool_calls": len(calls),
            "tool_errors": tool_errors,
            "tool_recoveries": recoveries,
            "unnecessary_actions": unnecessary_actions,
            "unnecessary_action_rate": unnecessary_rate,
            "loop_detected": loop_detected,
            "limit_triggered": stats.limit_triggered,
            "cutoff_respected": cutoff_respected,
            "passed_checks": passed_checks,
            "failed_checks": failed_checks,
        },
    )

    return TrajectoryEvaluation(
        tier_score=tier_score,
        tool_calls_count=len(calls),
        tool_errors_count=tool_errors,
        tool_recoveries_count=recoveries,
        unnecessary_actions_count=unnecessary_actions,
        loop_detected=loop_detected,
        cutoff_respected=cutoff_respected,
    )
