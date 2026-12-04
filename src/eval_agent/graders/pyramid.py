"""Grader pyramid orchestration (T1 deterministic -> T2 trajectory -> T3 calibrated judge)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_agent.graders.t1_deterministic import grade_t1_deterministic, verify_sandbox_state
from eval_agent.graders.t2_trajectory import (
    TrajectoryEvaluation,
    TrajectoryStats,
    grade_t2_trajectory,
)
from eval_agent.graders.t3_judge import JudgeCallable, grade_t3_judge
from eval_agent.schema.case import Case
from eval_agent.schema.run import BudgetPolicy, TierScore


@dataclass(slots=True)
class PyramidResult:
    """Combined 3-tier grader output for a single sample attempt."""

    passed: bool
    overall_score: float
    t1: TierScore
    t2: TierScore
    t3: TierScore | None
    parsed_output: dict[str, Any] | None
    trajectory: TrajectoryEvaluation


async def evaluate_pyramid(
    case: Case,
    input_text: str,
    output_text: str,
    stats: TrajectoryStats,
    budget: BudgetPolicy | None = None,
    sandbox_results: dict[str, Any] | None = None,
    remote_fs_diff: dict[str, Any] | None = None,
    rubrics_dir: Path | None = None,
    judge_fn: JudgeCallable | None = None,
) -> PyramidResult:
    """Run T1 -> T2 -> T3 graders and compute composite pass/score."""
    t1, parsed_output = grade_t1_deterministic(
        case=case,
        output_text=output_text,
        sandbox_results=sandbox_results,
        remote_fs_diff=remote_fs_diff,
    )
    traj_eval = grade_t2_trajectory(case=case, stats=stats, budget=budget)
    t2 = traj_eval.tier_score
    t3 = await grade_t3_judge(
        case=case,
        input_text=input_text,
        candidate_output=output_text,
        t1_score=t1,
        rubrics_dir=rubrics_dir,
        judge_fn=judge_fn,
    )

    # Deterministic-first pass rule: T1 & T2 must pass; if T3 ran, it must also pass
    passed = t1.passed and t2.passed and (t3.passed if t3 is not None else True)

    if t3 is not None:
        overall_score = (0.60 * t1.score) + (0.25 * t2.score) + (0.15 * t3.score)
    else:
        overall_score = (0.75 * t1.score) + (0.25 * t2.score)

    return PyramidResult(
        passed=passed,
        overall_score=round(overall_score, 4),
        t1=t1,
        t2=t2,
        t3=t3,
        parsed_output=parsed_output,
        trajectory=traj_eval,
    )


def make_inspect_pyramid_scorer(
    budget: BudgetPolicy | None = None,
    rubrics_dir: Path | None = None,
    judge_fn: JudgeCallable | None = None,
) -> Any:
    """Create an Inspect AI `@scorer` wrapping our 3-tier grader pyramid."""
    from inspect_ai.scorer import Score, accuracy, scorer
    from inspect_ai.solver import TaskState

    from eval_agent.graders.t2_trajectory import ToolInvocation

    @scorer(metrics=[accuracy()])
    def pyramid_scorer() -> Any:
        async def score(state: TaskState, target: Any) -> Score:
            case = Case.model_validate(state.metadata["case"])
            output_text = state.output.completion if state.output else ""

            # Extract trajectory tool calls from Inspect messages
            tool_invocations: list[ToolInvocation] = []
            tool_errors_by_id: dict[str, tuple[bool, str | None]] = {}
            turns = 0
            for msg in state.messages:
                role = getattr(msg, "role", "")
                if role == "assistant":
                    turns += 1
                elif role == "tool":
                    call_id = getattr(msg, "tool_call_id", None)
                    err = getattr(msg, "error", None)
                    if call_id:
                        tool_errors_by_id[str(call_id)] = (
                            err is None,
                            str(err.message) if err is not None and hasattr(err, "message") else (str(err) if err else None),
                        )

            for msg in state.messages:
                for tc in getattr(msg, "tool_calls", None) or []:
                    tc_id = str(getattr(tc, "id", ""))
                    ok, err_msg = tool_errors_by_id.get(tc_id, (True, None))
                    args = getattr(tc, "arguments", {})
                    tool_invocations.append(
                        ToolInvocation(
                            name=str(getattr(tc, "function", "unknown")),
                            arguments=args if isinstance(args, dict) else {"raw": args},
                            succeeded=ok,
                            error=err_msg,
                        )
                    )

            usage = getattr(state.output, "usage", None) if state.output else None
            in_tok = int(getattr(usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(usage, "output_tokens", 0) or 0)
            tot_tok = int(getattr(usage, "total_tokens", in_tok + out_tok) or (in_tok + out_tok))
            stats = TrajectoryStats(
                turns=turns,
                tool_calls=tool_invocations,
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                terminated_cleanly=state.completed,
            )

            sandbox_results = await verify_sandbox_state(case)
            remote_fs_diff = state.metadata.get("remote_fs_diff")
            result = await evaluate_pyramid(
                case=case,
                input_text=state.input_text,
                output_text=output_text,
                stats=stats,
                budget=budget,
                sandbox_results=sandbox_results,
                remote_fs_diff=remote_fs_diff if isinstance(remote_fs_diff, dict) else None,
                rubrics_dir=rubrics_dir,
                judge_fn=judge_fn,
            )

            return Score(
                value=1.0 if result.passed else 0.0,
                answer=output_text[:500],
                explanation=f"T1={result.t1.passed} ({result.t1.score:.2f}) | T2={result.t2.passed} ({result.t2.score:.2f})"
                + (f" | T3={result.t3.passed} ({result.t3.score:.2f})" if result.t3 else ""),
                metadata={
                    "overall_score": result.overall_score,
                    "t1": result.t1.model_dump(mode="json"),
                    "t2": result.t2.model_dump(mode="json"),
                    "t3": result.t3.model_dump(mode="json") if result.t3 else None,
                    "parsed_output": result.parsed_output,
                    "trajectory": {
                        "turns": stats.turns,
                        "tool_calls": result.trajectory.tool_calls_count,
                        "tool_errors": result.trajectory.tool_errors_count,
                        "tool_recoveries": result.trajectory.tool_recoveries_count,
                        "unnecessary_actions": result.trajectory.unnecessary_actions_count,
                        "loop_detected": result.trajectory.loop_detected,
                        "cutoff_respected": result.trajectory.cutoff_respected,
                    },
                },
            )

        return score

    return pyramid_scorer()
