"""CLI entry point for eval-agent (`evalctl`)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from eval_agent import __version__
from eval_agent.datasets.validator import validate_suite
from eval_agent.gate.evaluator import (
    compare_runs,
    evaluate_gate,
    load_gate_policy,
    render_gate_markdown,
)
from eval_agent.graders.t3_judge import calibrate_judge
from eval_agent.meta.audit import run_meta_audit
from eval_agent.metrics.store import DEFAULT_DB_PATH, EvalStore
from eval_agent.online.miner import mine_prod_traces, promote_case
from eval_agent.runner.engine import run_suite, sweep_suite
from eval_agent.schema.case import Split
from eval_agent.triage.scanners import scan_eval_log

app = typer.Typer(
    name="evalctl",
    help="Reliable AI agent evaluation harness built on Inspect AI.",
    no_args_is_help=True,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"evalctl {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the evalctl version and exit.",
    ),
) -> None:
    """eval-agent command-line interface."""


@app.command()
def validate(suite_dir: Path = typer.Argument(..., help="Path to suite directory.")) -> None:
    """Validate suite manifest, case schemas, fixtures, and held-out split hygiene."""
    report = validate_suite(suite_dir)
    table = Table(title=f"Validation: {report.suite_name}")
    table.add_column("Split")
    table.add_column("Cases", justify="right")
    for split_name, count in report.case_counts.items():
        table.add_row(split_name, str(count))
    console.print(table)

    for warn in report.warnings:
        console.print(f"[yellow]WARNING:[/yellow] {warn}")
    for err in report.errors:
        console.print(f"[red]ERROR:[/red] {err}")

    if not report.valid:
        raise typer.Exit(code=1)
    console.print("[green]Suite validation passed.[/green]")


@app.command()
def run(
    suite_dir: Path = typer.Argument(..., help="Path to suite directory."),
    model: str = typer.Option("hosted", "--model", "-m", help="Model alias (default: hosted) or Inspect model id."),
    base_url: str | None = typer.Option(None, "--base-url", help="Override OpenAI-compatible base URL."),
    split: str = typer.Option(Split.GOLDEN.value, "--split", "-s", help="Dataset split."),
    epochs: int | None = typer.Option(None, "--epochs", "-k", help="Number of epochs per case."),
    prompt_file: Path | None = typer.Option(
        None, "--prompt", help="Override the suite's system prompt file for A/B prompt tests."
    ),
    max_connections: int | None = typer.Option(
        None, "--max-connections", help="Concurrent requests (default: 2 for self-hosted, 4 for cloud)."
    ),
    tag: list[str] = typer.Option([], "--tag", help="Filter cases by tag (repeatable)."),
    db: Path = typer.Option(DEFAULT_DB_PATH, "--db", help="Path to DuckDB store."),
    log_dir: Path = typer.Option(Path("logs"), "--log-dir", help="Inspect & OTel log directory."),
) -> None:
    """Run an evaluation suite against a single model+harness configuration."""
    summary, _ = run_suite(
        suite_dir=suite_dir,
        model=model,
        split=split,
        epochs=epochs,
        tags=tag or None,
        prompt_override=prompt_file,
        db_path=db,
        log_dir=log_dir,
        model_base_url=base_url,
        max_connections=max_connections,
    )
    fp = summary.fingerprint
    console.print(
        f"[bold]Run complete:[/bold] {summary.run_id} "
        f"(v{fp.tool_version} @ {fp.git_sha[:7]}{'*' if fp.git_dirty else ''})"
    )
    table = Table(title=f"{fp.suite_name}:{fp.split} on {fp.model_id}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Cases x Epochs", f"{summary.total_cases} x {summary.epochs} ({summary.total_samples})")
    table.add_row("pass@1", f"{summary.pass_at_1:.1%}")
    table.add_row(f"pass@{summary.epochs}", f"{summary.pass_at_k:.1%}")
    table.add_row(f"pass^{summary.epochs}", f"{summary.pass_pow_k:.1%}")
    table.add_row("variance_tax", f"{summary.variance_tax:.1%}")
    table.add_row("T1 deterministic", f"{summary.t1_pass_rate:.1%}")
    table.add_row("T2 trajectory", f"{summary.t2_pass_rate:.1%}")
    table.add_row("Infra error rate", f"{summary.infra_error_rate:.1%}")
    table.add_row("Mean cost / task", f"${summary.mean_cost_usd:.4f}")
    table.add_row("Latency p50 / p95", f"{summary.latency_p50_ms:.0f}ms / {summary.latency_p95_ms:.0f}ms")
    if summary.layer_counts:
        layers = ", ".join(f"{k}={v}" for k, v in sorted(summary.layer_counts.items()))
        table.add_row("Failure layers", layers)
    console.print(table)


@app.command()
def sweep(
    suite_dir: Path = typer.Argument(..., help="Path to suite directory."),
    models: str = typer.Option(..., "--models", help="Comma-separated list of models/aliases."),
    split: str = typer.Option(Split.GOLDEN.value, "--split", "-s"),
    epochs: int | None = typer.Option(None, "--epochs", "-k"),
    db: Path = typer.Option(DEFAULT_DB_PATH, "--db"),
    log_dir: Path = typer.Option(Path("logs"), "--log-dir"),
) -> None:
    """Run the same suite across multiple models and print a side-by-side table."""
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    summaries = sweep_suite(
        suite_dir=suite_dir,
        models=model_list,
        split=split,
        epochs=epochs,
        db_path=db,
        log_dir=log_dir,
    )
    table = Table(title=f"Model Sweep: {suite_dir.name} ({split})")
    table.add_column("Run ID")
    table.add_column("Model")
    table.add_column("pass@1", justify="right")
    table.add_column("pass^k", justify="right")
    table.add_column("Var Tax", justify="right")
    table.add_column("Cost/Task", justify="right")
    for s in summaries:
        table.add_row(
            s.run_id,
            s.fingerprint.model_id,
            f"{s.pass_at_1:.1%}",
            f"{s.pass_pow_k:.1%}",
            f"{s.variance_tax:.1%}",
            f"${s.mean_cost_usd:.4f}",
        )
    console.print(table)


@app.command()
def runs(
    suite: str | None = typer.Option(None, "--suite"),
    split: str | None = typer.Option(None, "--split"),
    limit: int = typer.Option(20, "--limit"),
    db: Path = typer.Option(DEFAULT_DB_PATH, "--db"),
) -> None:
    """List recorded evaluation runs from DuckDB."""
    with EvalStore(db) as store:
        items = store.list_runs(suite_name=suite, split=split, limit=limit)
    table = Table(title="Recorded Eval Runs")
    table.add_column("Run ID")
    table.add_column("Suite:Split")
    table.add_column("Model")
    table.add_column("pass@1", justify="right")
    table.add_column("pass^k", justify="right")
    table.add_column("Provenance")
    for r in items:
        fp = r.fingerprint
        table.add_row(
            r.run_id,
            f"{fp.suite_name}:{fp.split}",
            fp.model_id,
            f"{r.pass_at_1:.1%}",
            f"{r.pass_pow_k:.1%}",
            f"v{fp.tool_version}@{fp.git_sha[:7]}{'*' if fp.git_dirty else ''}",
        )
    console.print(table)


@app.command()
def compare(
    baseline_run_id: str = typer.Argument(...),
    candidate_run_id: str = typer.Argument(...),
    db: Path = typer.Option(DEFAULT_DB_PATH, "--db"),
) -> None:
    """Compare two recorded runs side-by-side."""
    with EvalStore(db) as store:
        base = store.get_run(baseline_run_id)
        cand = store.get_run(candidate_run_id)
        if base is None or cand is None:
            console.print("[red]Baseline or candidate run_id not found.[/red]")
            raise typer.Exit(code=1)
        regressed, improved = compare_runs(
            store.get_samples(baseline_run_id), store.get_samples(candidate_run_id)
        )
    table = Table(title="Run Comparison")
    table.add_column("Metric")
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Delta", justify="right")
    table.add_row("pass@1", f"{base.pass_at_1:.1%}", f"{cand.pass_at_1:.1%}", f"{cand.pass_at_1 - base.pass_at_1:+.1%}")
    table.add_row("pass^k", f"{base.pass_pow_k:.1%}", f"{cand.pass_pow_k:.1%}", f"{cand.pass_pow_k - base.pass_pow_k:+.1%}")
    table.add_row("Cost/Task", f"${base.mean_cost_usd:.4f}", f"${cand.mean_cost_usd:.4f}", f"${cand.mean_cost_usd - base.mean_cost_usd:+.4f}")
    table.add_row("Latency p95", f"{base.latency_p95_ms:.0f}ms", f"{cand.latency_p95_ms:.0f}ms", f"{cand.latency_p95_ms - base.latency_p95_ms:+.0f}ms")
    console.print(table)
    if regressed:
        console.print(f"[red]Regressed cases ({len(regressed)}):[/red] {', '.join(regressed)}")
    if improved:
        console.print(f"[green]Improved cases ({len(improved)}):[/green] {', '.join(improved)}")


@app.command()
def gate(
    baseline_run_id: str = typer.Argument(...),
    candidate_run_id: str = typer.Argument(...),
    policy: Path | None = typer.Option(None, "--policy", "-p"),
    markdown_out: Path | None = typer.Option(None, "--markdown-out"),
    db: Path = typer.Option(DEFAULT_DB_PATH, "--db"),
) -> None:
    """Evaluate a candidate run against a baseline run and exit non-zero on regression."""
    gate_policy = load_gate_policy(policy)
    with EvalStore(db) as store:
        base = store.get_run(baseline_run_id)
        cand = store.get_run(candidate_run_id)
        if base is None or cand is None:
            console.print("[red]Baseline or candidate run_id not found.[/red]")
            raise typer.Exit(code=2)
        report = evaluate_gate(
            baseline=base,
            candidate=cand,
            policy=gate_policy,
            baseline_samples=store.get_samples(baseline_run_id),
            candidate_samples=store.get_samples(candidate_run_id),
        )
    md = render_gate_markdown(report)
    if markdown_out:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(md, encoding="utf-8")
    console.print(md)
    if not report.passed:
        raise typer.Exit(code=1)


@app.command()
def scan(
    run_id: str = typer.Argument(...),
    llm: bool = typer.Option(False, "--llm", help="Also run Inspect Scout LLM scanners."),
    scout_model: str | None = typer.Option(None, "--scout-model"),
    db: Path = typer.Option(DEFAULT_DB_PATH, "--db"),
) -> None:
    """Run transcript scanners (env errors, refusals, reward hacking, eval awareness)."""
    with EvalStore(db) as store:
        run_obj = store.get_run(run_id)
        if run_obj is None or not run_obj.eval_log_path:
            console.print("[red]Run or eval_log_path not found.[/red]")
            raise typer.Exit(code=1)
        findings = scan_eval_log(
            run_id=run_id,
            eval_log_path=Path(run_obj.eval_log_path),
            use_llm_scout=llm,
            scout_model=scout_model,
        )
        store.save_scanner_findings([f.to_dict() for f in findings])
    hits = [f for f in findings if f.detected]
    console.print(f"Scanned {run_id}: {len(hits)} detection(s) across {len(findings)} checks.")
    for h in hits:
        console.print(f"  [yellow]{h.scanner_name}[/yellow] {h.case_id} (epoch {h.epoch}): {h.explanation}")


@app.command()
def calibrate(
    rubric: str = typer.Argument(..., help="Rubric name under configs/judge_rubrics/."),
    anchors: Path = typer.Option(..., "--anchors", help="Path to human-labeled anchor JSONL."),
    judges: str | None = typer.Option(None, "--judges", help="Comma-separated judge models."),
    min_kappa: float = typer.Option(0.75, "--min-kappa"),
) -> None:
    """Measure Tier 3 LLM judge agreement (Cohen's kappa) against human anchors."""
    judge_list = [j.strip() for j in judges.split(",") if j.strip()] if judges else None
    report = asyncio.run(
        calibrate_judge(
            rubric_name=rubric,
            anchor_file=anchors,
            judge_models=judge_list,
            min_kappa=min_kappa,
        )
    )
    console.print(
        f"Rubric '{report.rubric_name}' ({report.total_anchors} anchors): "
        f"exact={report.exact_agreement:.1%}, kappa={report.cohens_kappa:.3f}, "
        f"MAE={report.mean_abs_score_error:.3f}"
    )
    if not report.healthy:
        console.print(f"[red]Calibration FAILED (kappa < {report.threshold_kappa:.2f})[/red]")
        raise typer.Exit(code=1)
    console.print("[green]Judge calibration healthy.[/green]")


@app.command()
def mine(
    traces: Path = typer.Option(..., "--traces", help="Production traces JSONL path."),
    suite: Path = typer.Option(..., "--suite", help="Target suite directory."),
    max_cases: int = typer.Option(25, "--max-cases"),
) -> None:
    """Mine production trace failures into draft cases under `cases/_inbox/`."""
    candidates = mine_prod_traces(traces_path=traces, suite_dir=suite, max_cases=max_cases)
    console.print(f"Mined {len(candidates)} candidate case(s) into {suite / 'cases' / '_inbox'}")
    for c in candidates:
        console.print(f"  - {c.case_id} ({', '.join(c.reasons)}) -> {c.inbox_path}")


@app.command()
def promote(
    inbox_case: Path = typer.Argument(..., help="Path to reviewed draft YAML in cases/_inbox/."),
    suite: Path = typer.Option(..., "--suite", help="Target suite directory."),
    split: Split = typer.Option(Split.GOLDEN, "--split"),
    verdict: str | None = typer.Option(None, "--verdict"),
) -> None:
    """Promote a reviewed draft case from `_inbox/` into an active split."""
    case = promote_case(inbox_case, suite_dir=suite, target_split=split, expected_verdict=verdict)
    console.print(f"[green]Promoted[/green] '{case.id}' -> {suite.name}:{split.value}")


@app.command()
def meta(
    suite_name: str = typer.Argument(..., help="Suite name recorded in DuckDB."),
    min_runs: int = typer.Option(3, "--min-runs"),
    db: Path = typer.Option(DEFAULT_DB_PATH, "--db"),
) -> None:
    """Audit suite health: saturated case retirement and golden-vs-held-out drift."""
    report = run_meta_audit(suite_name=suite_name, db_path=db, saturation_min_runs=min_runs)
    console.print(f"[bold]Meta-Eval Audit: {report.suite_name}[/bold]")
    if report.golden_pass_at_1 is not None:
        console.print(f"  Latest golden pass@1:   {report.golden_pass_at_1:.1%}")
    if report.held_out_pass_at_1 is not None:
        console.print(f"  Latest held_out pass@1: {report.held_out_pass_at_1:.1%}")
    for rec in report.recommendations:
        console.print(f"  - {rec}")
    if report.overfitting_warning:
        raise typer.Exit(code=1)


@app.command()
def dashboard(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
    db: Path = typer.Option(DEFAULT_DB_PATH, "--db"),
) -> None:
    """Launch the local FastAPI eval analytics & triage dashboard."""
    import uvicorn

    from eval_agent.dashboard.app import create_app

    console.print(f"Starting eval-agent dashboard at http://{host}:{port} (DB: {db})")
    uvicorn.run(create_app(db_path=db), host=host, port=port, log_level="warning")
