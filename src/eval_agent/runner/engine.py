"""Inspect AI evaluation runner with fingerprinting, hard cutoffs, OTel bridge, and DuckDB logging."""

from __future__ import annotations

import shutil
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval_agent.adapters import get_adapter
from eval_agent.datasets.loader import LoadedSuite, load_suite, to_inspect_samples
from eval_agent.graders.pyramid import make_inspect_pyramid_scorer
from eval_agent.graders.t3_judge import JudgeCallable
from eval_agent.metrics.reliability import compute_reliability, percentile
from eval_agent.metrics.store import DEFAULT_DB_PATH, EvalStore
from eval_agent.provenance import build_fingerprint
from eval_agent.runner.models import ModelRegistry, load_model_registry
from eval_agent.schema.case import Split
from eval_agent.schema.run import BudgetPolicy, RunSummary, SampleResult, TierScore
from eval_agent.telemetry.otel_bridge import export_spans_jsonl, extract_otel_spans_from_log
from eval_agent.triage.attribution import attribute_sample_failure, summarize_layer_counts
from eval_agent.triage.scanners import run_heuristic_scanners


def _check_docker_available() -> None:
    if shutil.which("docker") is None:
        raise RuntimeError("Docker CLI not found on PATH; required for sandboxed suite.")
    proc = subprocess.run(
        ["docker", "info"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Docker daemon is not reachable. Start Docker Desktop before running sandboxed suites. "
            f"Details: {proc.stderr.strip()}"
        )


def _needs_docker(loaded: LoadedSuite) -> bool:
    if loaded.spec.default_env and loaded.spec.default_env.sandbox == "docker":
        return True
    return any(c.env and c.env.sandbox == "docker" for c in loaded.cases)


def _extract_sample_results(
    run_id: str,
    eval_log: Any,
    model_id: str,
    registry: ModelRegistry,
    eval_log_path: str | None,
) -> list[SampleResult]:
    """Translate Inspect AI EvalLog samples into typed SampleResult records with attribution."""
    results: list[SampleResult] = []
    for sample in getattr(eval_log, "samples", None) or []:
        case_id = str(getattr(sample, "id", "unknown"))
        epoch = int(getattr(sample, "epoch", 1) or 1)
        scores_map = getattr(sample, "scores", None) or {}
        primary_score = next(iter(scores_map.values()), None)
        meta = (getattr(primary_score, "metadata", None) or {}) if primary_score else {}

        t1_raw = meta.get("t1")
        t2_raw = meta.get("t2")
        t3_raw = meta.get("t3")

        error_obj = getattr(sample, "error", None)
        error_message = str(error_obj.message) if error_obj is not None and hasattr(error_obj, "message") else (str(error_obj) if error_obj else None)

        t1 = (
            TierScore.model_validate(t1_raw)
            if isinstance(t1_raw, dict)
            else TierScore(
                tier="t1",
                passed=False,
                score=0.0,
                explanation=error_message or "No T1 score produced",
            )
        )
        t2 = (
            TierScore.model_validate(t2_raw)
            if isinstance(t2_raw, dict)
            else TierScore(
                tier="t2",
                passed=error_message is None,
                score=1.0 if error_message is None else 0.0,
                explanation=error_message or "",
            )
        )
        t3 = TierScore.model_validate(t3_raw) if isinstance(t3_raw, dict) else None

        limit_obj = getattr(sample, "limit", None)
        limit_triggered = str(getattr(limit_obj, "type", limit_obj)) if limit_obj else None

        traj = meta.get("trajectory", {}) if isinstance(meta.get("trajectory"), dict) else {}
        usage_map = getattr(sample, "model_usage", None) or {}
        in_tok = sum(int(getattr(u, "input_tokens", 0) or 0) for u in usage_map.values())
        out_tok = sum(int(getattr(u, "output_tokens", 0) or 0) for u in usage_map.values())
        tot_tok = sum(int(getattr(u, "total_tokens", 0) or 0) for u in usage_map.values()) or (in_tok + out_tok)
        output_obj = getattr(sample, "output", None)
        if output_obj is not None:
            out_usage = getattr(output_obj, "usage", None)
            if out_usage is not None:
                o_in = int(getattr(out_usage, "input_tokens", 0) or 0)
                o_out = int(getattr(out_usage, "output_tokens", 0) or 0)
                o_tot = int(getattr(out_usage, "total_tokens", o_in + o_out) or (o_in + o_out))
                if o_tot > tot_tok:
                    in_tok, out_tok, tot_tok = o_in, o_out, o_tot
        cost_usd = registry.estimate_cost(model_id, in_tok, out_tok)
        latency_ms = float(getattr(sample, "total_time", 0.0) or 0.0) * 1000.0

        output_text = str(getattr(output_obj, "completion", "") or "") if output_obj else ""

        passed = (
            error_message is None
            and primary_score is not None
            and float(getattr(primary_score, "value", 0.0) or 0.0) >= 0.5
        )
        overall_score = float(meta.get("overall_score", 1.0 if passed else 0.0))

        # Run lightweight heuristic transcript scanners to inform layer attribution immediately
        msg_text = "\n".join(
            str(getattr(m, "text", None) or getattr(m, "content", ""))
            for m in (getattr(sample, "messages", None) or [])
        )
        if error_message:
            msg_text += f"\n{error_message}"
        heuristic_findings = run_heuristic_scanners(run_id, case_id, epoch, msg_text)
        scanner_flags = {f.scanner_name: f.detected for f in heuristic_findings}

        result = SampleResult(
            run_id=run_id,
            case_id=case_id,
            epoch=epoch,
            passed=passed,
            overall_score=overall_score,
            t1=t1,
            t2=t2,
            t3=t3,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            turns=int(traj.get("turns", 0)),
            tool_calls=int(traj.get("tool_calls", 0)),
            tool_errors=int(traj.get("tool_errors", 0)),
            tool_recoveries=int(traj.get("tool_recoveries", 0)),
            unnecessary_actions=int(traj.get("unnecessary_actions", 0)),
            loop_detected=bool(traj.get("loop_detected", False)),
            limit_triggered=limit_triggered,
            cutoff_respected=bool(traj.get("cutoff_respected", True)),
            error_message=error_message,
            output_text=output_text,
            parsed_output=meta.get("parsed_output"),
            eval_log_path=eval_log_path,
        )
        result.attributions = attribute_sample_failure(result, scanner_flags=scanner_flags)
        results.append(result)

    return results


def summarize_run(
    run_id: str,
    loaded: LoadedSuite,
    model_id: str,
    epochs: int,
    budget: BudgetPolicy,
    samples: list[SampleResult],
    eval_log_path: str | None = None,
    allowed_tools: list[str] | None = None,
    model_params: dict[str, Any] | None = None,
    repo_dir: Path | None = None,
) -> RunSummary:
    """Aggregate sample results into a RunSummary with reliability & operational KPIs."""
    fp = build_fingerprint(
        suite=loaded.spec,
        split=loaded.split,
        cases=loaded.cases,
        model_id=model_id,
        prompt_text=loaded.system_prompt,
        allowed_tools=allowed_tools,
        model_params=model_params,
        repo_dir=repo_dir,
    )
    rel = compute_reliability(samples, k=epochs)
    n = len(samples) or 1
    t1_rate = sum(1 for s in samples if s.t1.passed) / n
    t2_rate = sum(1 for s in samples if s.t2.passed) / n
    t3_scores = [s.t3.score for s in samples if s.t3 is not None]
    t3_mean = (sum(t3_scores) / len(t3_scores)) if t3_scores else None

    infra_faults = sum(
        1 for s in samples if any(a.is_infra_fault for a in s.attributions)
    )
    total_tool_calls = sum(s.tool_calls for s in samples)
    total_tool_errors = sum(s.tool_errors for s in samples)
    total_tool_recoveries = sum(s.tool_recoveries for s in samples)
    total_unnecessary = sum(s.unnecessary_actions for s in samples)

    tool_acc = (
        (total_tool_calls - total_tool_errors) / total_tool_calls
        if total_tool_calls > 0
        else 1.0
    )
    unnecessary_rate = (total_unnecessary / total_tool_calls) if total_tool_calls > 0 else 0.0
    recovery_rate = (
        total_tool_recoveries / total_tool_errors if total_tool_errors > 0 else 1.0
    )

    total_cost = sum(s.cost_usd for s in samples)
    mean_cost = total_cost / n
    passed_count = sum(1 for s in samples if s.passed)
    cost_per_pass = (total_cost / passed_count) if passed_count > 0 else None

    latencies = [s.latency_ms for s in samples]
    return RunSummary(
        run_id=run_id,
        created_at=datetime.now(UTC),
        fingerprint=fp,
        budget=budget,
        epochs=epochs,
        total_cases=rel.total_cases,
        total_samples=rel.total_samples,
        pass_at_1=rel.pass_at_1,
        pass_at_k=rel.pass_at_k,
        pass_pow_k=rel.pass_pow_k,
        variance_tax=rel.variance_tax,
        t1_pass_rate=t1_rate,
        t2_pass_rate=t2_rate,
        t3_mean_score=t3_mean,
        infra_error_rate=infra_faults / n,
        tool_call_accuracy=tool_acc,
        unnecessary_action_rate=unnecessary_rate,
        recovery_rate=recovery_rate,
        mean_cost_usd=mean_cost,
        cost_per_pass_usd=cost_per_pass,
        total_cost_usd=total_cost,
        latency_p50_ms=percentile(latencies, 50.0),
        latency_p95_ms=percentile(latencies, 95.0),
        layer_counts=summarize_layer_counts(samples),
        eval_log_path=eval_log_path,
        metadata={
            "pass_at_1_ci95": [rel.ci_low, rel.ci_high],
        },
    )


def run_suite(
    suite_dir: Path,
    model: str,
    split: str = Split.GOLDEN.value,
    epochs: int | None = None,
    tags: list[str] | None = None,
    case_ids: list[str] | None = None,
    prompt_override: Path | None = None,
    db_path: Path = DEFAULT_DB_PATH,
    log_dir: Path = Path("logs"),
    models_config: Path | None = None,
    rubrics_dir: Path | None = None,
    judge_fn: JudgeCallable | None = None,
    model_base_url: str | None = None,
    model_args: dict[str, Any] | None = None,
    max_connections: int | None = None,
    fail_on_error: bool = False,
    export_otel: bool = True,
) -> tuple[RunSummary, list[SampleResult]]:
    """Execute an evaluation suite via Inspect AI, grade with the pyramid, and persist to DuckDB."""
    from inspect_ai import Task
    from inspect_ai import eval as inspect_eval
    from inspect_ai.dataset import MemoryDataset

    loaded = load_suite(suite_dir, split=split, tags=tags, case_ids=case_ids)
    if prompt_override is not None:
        if not prompt_override.exists():
            raise FileNotFoundError(f"Prompt override file not found: {prompt_override}")
        loaded.system_prompt = prompt_override.read_text(encoding="utf-8")
    if not loaded.cases:
        raise ValueError(f"No active cases found for suite '{loaded.spec.name}' split '{split}'.")

    if _needs_docker(loaded):
        _check_docker_available()

    registry = load_model_registry(models_config)
    model_cfg = registry.get_config(model)
    model_id = registry.resolve(model)
    effective_base_url = model_base_url or (model_cfg.base_url if model_cfg else None)
    effective_model_args: dict[str, Any] = dict(model_cfg.model_args) if model_cfg else {}
    if model_cfg and model_cfg.api_key_env:
        effective_model_args.setdefault("api_key_var", model_cfg.api_key_env)
    if model_args:
        effective_model_args.update(model_args)
    effective_epochs = epochs or loaded.spec.default_epochs
    if max_connections is not None:
        effective_connections = max_connections
    elif loaded.spec.adapter in {"hermes_ssh", "hermes_gateway"}:
        effective_connections = 1
    elif model_cfg and model_cfg.provider_type in {"self_hosted", "local"}:
        effective_connections = 2
    else:
        effective_connections = 4

    budget = BudgetPolicy(
        token_limit=loaded.spec.budget.token_limit,
        time_limit_s=loaded.spec.budget.time_limit_s,
        message_limit=loaded.spec.budget.message_limit,
        cost_limit_usd=loaded.spec.budget.cost_limit_usd,
    )

    adapter = get_adapter(loaded.spec.adapter)
    solver = adapter.build_solver(loaded)
    scorer = make_inspect_pyramid_scorer(
        budget=budget,
        rubrics_dir=rubrics_dir,
        judge_fn=judge_fn,
    )

    samples = to_inspect_samples(loaded)
    task = Task(
        name=f"{loaded.spec.name}:{split}",
        dataset=MemoryDataset(samples=samples, name=loaded.spec.name),
        solver=solver,
        scorer=scorer,
        token_limit=budget.token_limit,
        time_limit=budget.time_limit_s,
        message_limit=budget.message_limit,
    )

    log_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{loaded.spec.name}-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

    eval_kwargs: dict[str, Any] = {
        "model": model_id,
        "epochs": effective_epochs,
        "log_dir": str(log_dir),
        "max_connections": effective_connections,
        "fail_on_error": fail_on_error,
        "display": "none",
    }
    if effective_base_url:
        eval_kwargs["model_base_url"] = effective_base_url
    if effective_model_args:
        eval_kwargs["model_args"] = effective_model_args

    logs = inspect_eval(task, **eval_kwargs)
    eval_log = logs[0]
    eval_log_path = getattr(eval_log, "location", None)

    sample_results = _extract_sample_results(
        run_id=run_id,
        eval_log=eval_log,
        model_id=model_id,
        registry=registry,
        eval_log_path=str(eval_log_path) if eval_log_path else None,
    )

    summary = summarize_run(
        run_id=run_id,
        loaded=loaded,
        model_id=model_id,
        epochs=effective_epochs,
        budget=budget,
        samples=sample_results,
        eval_log_path=str(eval_log_path) if eval_log_path else None,
        allowed_tools=adapter.allowed_tools(loaded),
        model_params=model_args or {},
    )

    spans = extract_otel_spans_from_log(run_id, eval_log)
    if export_otel and spans:
        export_spans_jsonl(spans, log_dir / f"{run_id}.otel.jsonl")

    with EvalStore(db_path) as store:
        store.save_run(summary, sample_results)
        if spans:
            store.save_spans([s.to_dict() for s in spans])

    return summary, sample_results


def sweep_suite(
    suite_dir: Path,
    models: list[str],
    split: str = Split.GOLDEN.value,
    epochs: int | None = None,
    db_path: Path = DEFAULT_DB_PATH,
    log_dir: Path = Path("logs"),
    models_config: Path | None = None,
) -> list[RunSummary]:
    """Run the same suite across multiple models for apples-to-apples comparison."""
    summaries: list[RunSummary] = []
    for model in models:
        summary, _ = run_suite(
            suite_dir=suite_dir,
            model=model,
            split=split,
            epochs=epochs,
            db_path=db_path,
            log_dir=log_dir,
            models_config=models_config,
        )
        summaries.append(summary)
    return summaries
