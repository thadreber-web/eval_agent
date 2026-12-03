"""Unit tests for OTel bridge, DuckDB store, CI gate, online mining, meta-eval, dashboard, and mockllm run."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from eval_agent.dashboard.app import create_app
from eval_agent.gate.evaluator import (
    GatePolicy,
    GateRules,
    evaluate_gate,
    render_gate_markdown,
)
from eval_agent.meta.audit import run_meta_audit
from eval_agent.metrics.store import EvalStore
from eval_agent.online.miner import mine_prod_traces, promote_case
from eval_agent.runner.engine import run_suite
from eval_agent.schema.attribution import TriageLabel
from eval_agent.schema.case import Split
from eval_agent.schema.run import RunSummary, SampleResult, SystemFingerprint, TierScore
from eval_agent.telemetry.otel_bridge import export_spans_jsonl, extract_otel_spans_from_log


def _make_run(
    run_id: str,
    *,
    suite: str = "job_vetting",
    split: str = "golden",
    pass_at_1: float = 0.90,
    pass_pow_k: float = 0.85,
    t1_pass_rate: float = 0.98,
    infra_error_rate: float = 0.0,
    mean_cost_usd: float = 0.01,
    latency_p95_ms: float = 500.0,
    git_dirty: bool = False,
) -> RunSummary:
    return RunSummary(
        run_id=run_id,
        fingerprint=SystemFingerprint(
            tool_version="0.1.0",
            git_sha="abc1234",
            git_dirty=git_dirty,
            suite_name=suite,
            suite_version="1.0.0",
            split=split,
            case_set_hash="hash123",
            harness_id="prompt_agent",
            model_id="mockllm/model",
        ),
        epochs=3,
        total_cases=10,
        total_samples=30,
        pass_at_1=pass_at_1,
        pass_at_k=0.95,
        pass_pow_k=pass_pow_k,
        variance_tax=max(0.0, pass_at_1 - pass_pow_k),
        t1_pass_rate=t1_pass_rate,
        t2_pass_rate=1.0,
        infra_error_rate=infra_error_rate,
        mean_cost_usd=mean_cost_usd,
        latency_p95_ms=latency_p95_ms,
    )


def test_ci_gate_pass_and_fail_thresholds() -> None:
    policy = GatePolicy(
        rules=GateRules(
            pass_at_1_max_drop=0.02,
            pass_pow_k_max_drop=0.05,
            max_infra_error_rate=0.02,
            max_cost_increase_pct=20.0,
            max_p95_latency_increase_pct=25.0,
            min_t1_schema_pass_rate=0.95,
            allow_dirty_tree=False,
        )
    )
    base = _make_run("base-1")
    good_cand = _make_run("cand-ok", pass_at_1=0.89, pass_pow_k=0.83, mean_cost_usd=0.011)
    ok_report = evaluate_gate(base, good_cand, policy)
    assert ok_report.passed
    assert "**PASS**" in render_gate_markdown(ok_report)

    bad_cand = _make_run(
        "cand-bad",
        pass_at_1=0.70,
        pass_pow_k=0.50,
        t1_pass_rate=0.80,
        infra_error_rate=0.10,
        mean_cost_usd=0.05,
        latency_p95_ms=2000.0,
        git_dirty=True,
    )
    bad_report = evaluate_gate(base, bad_cand, policy)
    assert not bad_report.passed
    failed_names = {c.name for c in bad_report.checks if not c.passed}
    assert {
        "clean_git_tree",
        "pass_at_1",
        "pass_pow_k",
        "t1_deterministic_floor",
        "infra_error_rate",
        "cost_per_task",
        "latency_p95",
    }.issubset(failed_names)
    assert "**FAIL**" in render_gate_markdown(bad_report)


def test_otel_span_extraction_and_jsonl_export(tmp_path: Path) -> None:
    fake_log = SimpleNamespace(
        eval=SimpleNamespace(model="ollama/qwen2.5:14b"),
        samples=[
            SimpleNamespace(
                id="jv-1",
                epoch=1,
                total_time=0.42,
                error=None,
                events=[
                    SimpleNamespace(
                        event="model",
                        timestamp="2026-12-03T10:00:00Z",
                        working_start=0.0,
                        model="ollama/qwen2.5:14b",
                        output=SimpleNamespace(
                            time=0.35,
                            usage=SimpleNamespace(input_tokens=120, output_tokens=45),
                        ),
                    ),
                    SimpleNamespace(
                        event="tool",
                        timestamp="2026-12-03T10:00:01Z",
                        working_start=0.35,
                        function="bash",
                        id="tc-1",
                        arguments={"cmd": "pytest"},
                        error=None,
                    ),
                ],
            )
        ],
    )
    spans = extract_otel_spans_from_log("run-otel-1", fake_log)
    assert len(spans) == 3
    names = [s.name for s in spans]
    assert "gen_ai.agent.invoke" in names
    assert "gen_ai.client.operation" in names
    assert "gen_ai.tool.bash" in names

    out_file = export_spans_jsonl(spans, tmp_path / "spans.jsonl")
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[1])["attributes"]["gen_ai.usage.input_tokens"] == 120


def test_online_mine_and_promote_round_trip(tmp_path: Path) -> None:
    suite_dir = tmp_path / "demo_suite"
    (suite_dir / "cases").mkdir(parents=True)
    (suite_dir / "suite.yaml").write_text(
        "name: demo_suite\n"
        "output_schema: job_vetting_verdict_v1\n"
        "splits:\n"
        "  golden: cases/golden.jsonl\n",
        encoding="utf-8",
    )
    (suite_dir / "cases" / "golden.jsonl").write_text("", encoding="utf-8")

    traces_file = tmp_path / "prod.jsonl"
    traces_file.write_text(
        json.dumps(
            {
                "trace_id": "tr-991",
                "model_id": "ollama/qwen2.5:14b",
                "input": {"posting_text": "Onsite 5 days/week in Miami"},
                "output_text": "not json at all",
                "user_feedback": "thumbs_down corrected:SKIP",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    mined = mine_prod_traces(traces_file, suite_dir)
    assert len(mined) == 1
    assert mined[0].inbox_path.exists()

    promoted = promote_case(mined[0].inbox_path, suite_dir, target_split=Split.GOLDEN)
    assert promoted.checks.t1_deterministic.expected_verdict == "SKIP"
    assert not mined[0].inbox_path.exists()
    golden_lines = (suite_dir / "cases" / "golden.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(golden_lines) == 1


def test_meta_eval_saturation_and_overfitting_drift(tmp_path: Path) -> None:
    db_path = tmp_path / "meta.duckdb"
    with EvalStore(db_path) as store:
        for i in range(3):
            run = _make_run(f"g-{i}", split="golden", pass_at_1=0.95)
            samples = [
                SampleResult(
                    run_id=f"g-{i}",
                    case_id="always-easy",
                    epoch=1,
                    passed=True,
                    overall_score=1.0,
                    t1=TierScore(tier="t1", passed=True, score=1.0),
                    t2=TierScore(tier="t2", passed=True, score=1.0),
                )
            ]
            store.save_run(run, samples)
        # Held-out run with much lower score -> triggers overfitting warning
        ho = _make_run("ho-1", split="held_out", pass_at_1=0.70)
        store.save_run(ho, [])

    report = run_meta_audit("job_vetting", db_path=db_path, saturation_min_runs=3)
    assert "always-easy" in report.saturated_cases
    assert report.overfitting_warning
    assert report.overfitting_gap is not None and report.overfitting_gap > 0.2


def test_end_to_end_offline_inspect_run_and_dashboard(tmp_path: Path) -> None:
    db_path = tmp_path / "e2e.duckdb"
    log_dir = tmp_path / "logs"

    summary, samples = run_suite(
        suite_dir=Path("suites/job_vetting"),
        model="mockllm/model",
        split="dev",
        epochs=2,
        case_ids=["jv-dev-001", "jv-dev-002"],
        db_path=db_path,
        log_dir=log_dir,
    )
    assert summary.total_cases == 2
    assert summary.total_samples == 4
    assert summary.fingerprint.tool_version == "0.1.0"
    assert summary.fingerprint.git_sha != "unknown"
    assert len(samples) == 4
    # OTel JSONL file should have been exported
    assert (log_dir / f"{summary.run_id}.otel.jsonl").exists()

    # Test FastAPI dashboard endpoints against the persisted DuckDB
    client = TestClient(create_app(db_path=db_path))
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["version"] == "0.1.0"

    runs_resp = client.get("/api/runs")
    assert runs_resp.status_code == 200
    assert len(runs_resp.json()) == 1

    detail = client.get(f"/api/runs/{summary.run_id}").json()
    assert len(detail["samples"]) == 4

    triage_resp = client.post(
        "/api/triage",
        json={
            "run_id": summary.run_id,
            "case_id": "jv-dev-001",
            "epoch": 1,
            "label": TriageLabel.EVAL_BUG.value,
            "notes": "mockllm expected non-JSON output",
        },
    )
    assert triage_resp.status_code == 200
    assert triage_resp.json()["label"] == "eval_bug"
