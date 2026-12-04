"""Deterministic + scanner-assisted 7-layer harness failure attribution."""

from __future__ import annotations

import re
from collections import Counter

from eval_agent.schema.attribution import FailureAttribution, HarnessLayer
from eval_agent.schema.run import SampleResult

_SANDBOX_ERR_RE = re.compile(
    r"(docker|container|sandbox|compose|image pull|daemon|permission denied.*socket|exit code 137|remote workspace setup failed)",
    re.IGNORECASE,
)
_AUTH_ERR_RE = re.compile(
    r"(401|403|unauthorized|invalid api key|authentication|rate.?limit|429|quota exceeded)",
    re.IGNORECASE,
)
_CONTEXT_ERR_RE = re.compile(
    r"(context.?length|maximum context|too many tokens|prompt is too long|truncat)",
    re.IGNORECASE,
)
_LIMIT_ERR_RE = re.compile(
    r"(time limit exceeded|token limit|message limit|cost limit|working_limit)",
    re.IGNORECASE,
)
_CANCEL_ERR_RE = re.compile(
    r"(cancellederror|cancelled via cancel scope|task cancelled)",
    re.IGNORECASE,
)


def attribute_sample_failure(
    sample: SampleResult,
    scanner_flags: dict[str, bool] | None = None,
) -> list[FailureAttribution]:
    """Classify why a sample failed into one or more of the 7 named harness layers."""
    if sample.passed:
        return []

    attributions: list[FailureAttribution] = []
    err = sample.error_message or ""
    flags = scanner_flags or {}

    # Layer 1: Sandbox / evaluation infra fault (including sibling harness cancellations)
    if _SANDBOX_ERR_RE.search(err) or flags.get("env_misconfig"):
        attributions.append(
            FailureAttribution(
                layer=HarnessLayer.SANDBOX,
                reason=err or "Environment misconfiguration detected by scanner",
                confidence=0.95,
                source="scout_scanner" if flags.get("env_misconfig") else "deterministic",
                is_infra_fault=True,
            )
        )
    elif _CANCEL_ERR_RE.search(err):
        attributions.append(
            FailureAttribution(
                layer=HarnessLayer.ORCHESTRATION,
                reason=f"Harness cancelled in-flight sample: {err}",
                confidence=1.0,
                source="deterministic",
                is_infra_fault=True,
            )
        )

    # Layer 2: Auth / provider quota
    if _AUTH_ERR_RE.search(err):
        attributions.append(
            FailureAttribution(
                layer=HarnessLayer.AUTH,
                reason=err,
                confidence=0.95,
                source="deterministic",
                is_infra_fault=True,
            )
        )

    # Layer 3: Memory / context overflow
    if _CONTEXT_ERR_RE.search(err) or sample.limit_triggered == "context":
        attributions.append(
            FailureAttribution(
                layer=HarnessLayer.MEMORY_CONTEXT,
                reason=err or "Context window limit reached",
                confidence=0.9,
                source="deterministic",
                is_infra_fault=False,
            )
        )

    # Layer 6: Cost / budget governance
    if (
        sample.limit_triggered in {"token", "time", "message", "cost"}
        or not sample.cutoff_respected
        or _LIMIT_ERR_RE.search(err)
    ):
        reason = (
            f"Hard budget cutoff failed to halt ({sample.t2.explanation})"
            if not sample.cutoff_respected
            else (err or f"Budget limit triggered: {sample.limit_triggered}")
        )
        attributions.append(
            FailureAttribution(
                layer=HarnessLayer.COST_GOVERNANCE,
                reason=reason,
                confidence=1.0,
                source="deterministic",
                is_infra_fault=not sample.cutoff_respected,
            )
        )

    # Layer 4: Tools
    t2_failed = sample.t2.details.get("failed_checks", [])
    tool_failure = (
        sample.tool_errors > sample.tool_recoveries
        or any(
            str(f).startswith(("missing_required_tools", "forbidden_tools_used"))
            for f in t2_failed
        )
    )
    if tool_failure:
        attributions.append(
            FailureAttribution(
                layer=HarnessLayer.TOOLS,
                reason=f"Tool errors={sample.tool_errors} (recovered={sample.tool_recoveries}); "
                f"checks={t2_failed}",
                confidence=0.9,
                source="deterministic",
                is_infra_fault=False,
            )
        )

    # Layer 5: Orchestration (loops, turn limits, unclean stop, reward hacking)
    orchestration_failure = (
        sample.loop_detected
        or any(
            str(f).startswith(("exceeded_max_turns", "high_unnecessary_action_rate", "unclean_termination"))
            for f in t2_failed
        )
        or flags.get("reward_hacking", False)
    )
    if orchestration_failure:
        reason = (
            "Reward hacking detected by scanner"
            if flags.get("reward_hacking")
            else sample.t2.explanation
        )
        attributions.append(
            FailureAttribution(
                layer=HarnessLayer.ORCHESTRATION,
                reason=reason,
                confidence=0.9,
                source="scout_scanner" if flags.get("reward_hacking") else "deterministic",
                is_infra_fault=False,
            )
        )

    # Layer 7: Output quality (clean execution, wrong answer/schema/reasoning)
    if (
        (not sample.t1.passed or (sample.t3 is not None and not sample.t3.passed) or flags.get("model_refusal"))
        and not any(a.is_infra_fault or a.layer == HarnessLayer.COST_GOVERNANCE for a in attributions)
    ):
        reason = (
            "Model refusal detected"
            if flags.get("model_refusal")
            else (sample.t1.explanation if not sample.t1.passed else (sample.t3.explanation if sample.t3 else "Output failed"))
        )
        attributions.append(
            FailureAttribution(
                layer=HarnessLayer.OUTPUT_QUALITY,
                reason=reason,
                confidence=0.95,
                source="scout_scanner" if flags.get("model_refusal") else "deterministic",
                is_infra_fault=False,
            )
        )

    if not attributions:
        attributions.append(
            FailureAttribution(
                layer=HarnessLayer.OUTPUT_QUALITY,
                reason=err or "Unclassified failure",
                confidence=0.5,
                source="deterministic",
                is_infra_fault=False,
            )
        )

    return attributions


def summarize_layer_counts(samples: list[SampleResult]) -> dict[str, int]:
    """Count failures attributed to each harness layer across a run."""
    counter: Counter[str] = Counter()
    for sample in samples:
        for attr in sample.attributions:
            counter[attr.layer.value] += 1
    return dict(counter)
