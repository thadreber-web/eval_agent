"""Local DuckDB analytics store for eval runs, samples, spans, attributions, and triage."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from eval_agent.schema.attribution import TriageLabel
from eval_agent.schema.run import RunSummary, SampleResult

DEFAULT_DB_PATH = Path("data/evals.duckdb")


class EvalStore:
    """Thin DuckDB persistence and query layer for local-first eval analytics."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path))
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> EvalStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id VARCHAR PRIMARY KEY,
                created_at TIMESTAMP,
                tool_version VARCHAR,
                git_sha VARCHAR,
                git_dirty BOOLEAN,
                suite_name VARCHAR,
                suite_version VARCHAR,
                split VARCHAR,
                case_set_hash VARCHAR,
                harness_id VARCHAR,
                prompt_sha256 VARCHAR,
                tool_schema_hash VARCHAR,
                model_id VARCHAR,
                epochs INTEGER,
                total_cases INTEGER,
                total_samples INTEGER,
                pass_at_1 DOUBLE,
                pass_at_k DOUBLE,
                pass_pow_k DOUBLE,
                variance_tax DOUBLE,
                t1_pass_rate DOUBLE,
                t2_pass_rate DOUBLE,
                t3_mean_score DOUBLE,
                infra_error_rate DOUBLE,
                tool_call_accuracy DOUBLE,
                unnecessary_action_rate DOUBLE,
                recovery_rate DOUBLE,
                mean_cost_usd DOUBLE,
                cost_per_pass_usd DOUBLE,
                total_cost_usd DOUBLE,
                latency_p50_ms DOUBLE,
                latency_p95_ms DOUBLE,
                eval_log_path VARCHAR,
                summary_json VARCHAR
            );

            CREATE TABLE IF NOT EXISTS samples (
                run_id VARCHAR,
                case_id VARCHAR,
                epoch INTEGER,
                passed BOOLEAN,
                overall_score DOUBLE,
                t1_passed BOOLEAN,
                t1_score DOUBLE,
                t2_passed BOOLEAN,
                t2_score DOUBLE,
                t3_passed BOOLEAN,
                t3_score DOUBLE,
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                cost_usd DOUBLE,
                latency_ms DOUBLE,
                turns INTEGER,
                tool_calls INTEGER,
                tool_errors INTEGER,
                tool_recoveries INTEGER,
                unnecessary_actions INTEGER,
                loop_detected BOOLEAN,
                limit_triggered VARCHAR,
                cutoff_respected BOOLEAN,
                error_message VARCHAR,
                triage_label VARCHAR,
                triage_notes VARCHAR,
                sample_json VARCHAR,
                PRIMARY KEY (run_id, case_id, epoch)
            );

            CREATE TABLE IF NOT EXISTS attributions (
                run_id VARCHAR,
                case_id VARCHAR,
                epoch INTEGER,
                layer VARCHAR,
                reason VARCHAR,
                confidence DOUBLE,
                source VARCHAR,
                is_infra_fault BOOLEAN
            );

            CREATE TABLE IF NOT EXISTS spans (
                span_id VARCHAR,
                trace_id VARCHAR,
                run_id VARCHAR,
                case_id VARCHAR,
                epoch INTEGER,
                parent_span_id VARCHAR,
                name VARCHAR,
                kind VARCHAR,
                start_time_ns BIGINT,
                end_time_ns BIGINT,
                duration_ms DOUBLE,
                status VARCHAR,
                attributes_json VARCHAR
            );

            CREATE TABLE IF NOT EXISTS scanner_findings (
                run_id VARCHAR,
                case_id VARCHAR,
                epoch INTEGER,
                scanner_name VARCHAR,
                detected BOOLEAN,
                value_json VARCHAR,
                explanation VARCHAR,
                created_at TIMESTAMP
            );
            """
        )

    def save_run(self, summary: RunSummary, samples: list[SampleResult]) -> None:
        """Persist a completed run, all its sample results, and layer attributions."""
        fp = summary.fingerprint
        self.conn.execute(
            """
            INSERT OR REPLACE INTO runs VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            [
                summary.run_id,
                summary.created_at.replace(tzinfo=None),
                fp.tool_version,
                fp.git_sha,
                fp.git_dirty,
                fp.suite_name,
                fp.suite_version,
                fp.split,
                fp.case_set_hash,
                fp.harness_id,
                fp.prompt_sha256,
                fp.tool_schema_hash,
                fp.model_id,
                summary.epochs,
                summary.total_cases,
                summary.total_samples,
                summary.pass_at_1,
                summary.pass_at_k,
                summary.pass_pow_k,
                summary.variance_tax,
                summary.t1_pass_rate,
                summary.t2_pass_rate,
                summary.t3_mean_score,
                summary.infra_error_rate,
                summary.tool_call_accuracy,
                summary.unnecessary_action_rate,
                summary.recovery_rate,
                summary.mean_cost_usd,
                summary.cost_per_pass_usd,
                summary.total_cost_usd,
                summary.latency_p50_ms,
                summary.latency_p95_ms,
                summary.eval_log_path,
                summary.model_dump_json(),
            ],
        )

        self.conn.execute("DELETE FROM samples WHERE run_id = ?", [summary.run_id])
        self.conn.execute("DELETE FROM attributions WHERE run_id = ?", [summary.run_id])

        for sample in samples:
            self.conn.execute(
                """
                INSERT INTO samples VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                [
                    sample.run_id,
                    sample.case_id,
                    sample.epoch,
                    sample.passed,
                    sample.overall_score,
                    sample.t1.passed,
                    sample.t1.score,
                    sample.t2.passed,
                    sample.t2.score,
                    sample.t3.passed if sample.t3 else None,
                    sample.t3.score if sample.t3 else None,
                    sample.input_tokens,
                    sample.output_tokens,
                    sample.total_tokens,
                    sample.cost_usd,
                    sample.latency_ms,
                    sample.turns,
                    sample.tool_calls,
                    sample.tool_errors,
                    sample.tool_recoveries,
                    sample.unnecessary_actions,
                    sample.loop_detected,
                    sample.limit_triggered,
                    sample.cutoff_respected,
                    sample.error_message,
                    sample.triage_label.value,
                    sample.triage_notes,
                    sample.model_dump_json(),
                ],
            )
            for attr in sample.attributions:
                self.conn.execute(
                    "INSERT INTO attributions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        sample.run_id,
                        sample.case_id,
                        sample.epoch,
                        attr.layer.value,
                        attr.reason,
                        attr.confidence,
                        attr.source,
                        attr.is_infra_fault,
                    ],
                )

    def save_spans(self, spans: list[dict[str, Any]]) -> None:
        """Persist OTel-formatted span records for replay and analysis."""
        for span in spans:
            self.conn.execute(
                "INSERT INTO spans VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    span["span_id"],
                    span["trace_id"],
                    span.get("run_id"),
                    span.get("case_id"),
                    span.get("epoch", 1),
                    span.get("parent_span_id"),
                    span["name"],
                    span.get("kind", "INTERNAL"),
                    span.get("start_time_ns", 0),
                    span.get("end_time_ns", 0),
                    span.get("duration_ms", 0.0),
                    span.get("status", "OK"),
                    json.dumps(span.get("attributes", {}), default=str),
                ],
            )

    def save_scanner_findings(self, findings: list[dict[str, Any]]) -> None:
        """Store Scout scanner detections against a run."""
        now = datetime.now(UTC).replace(tzinfo=None)
        for item in findings:
            self.conn.execute(
                "INSERT INTO scanner_findings VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    item["run_id"],
                    item["case_id"],
                    item.get("epoch", 1),
                    item["scanner_name"],
                    bool(item.get("detected", False)),
                    json.dumps(item.get("value"), default=str),
                    item.get("explanation", ""),
                    now,
                ],
            )

    def get_run(self, run_id: str) -> RunSummary | None:
        row = self.conn.execute(
            "SELECT summary_json FROM runs WHERE run_id = ?", [run_id]
        ).fetchone()
        if not row:
            return None
        return RunSummary.model_validate_json(row[0])

    def list_runs(
        self,
        suite_name: str | None = None,
        split: str | None = None,
        limit: int = 50,
    ) -> list[RunSummary]:
        clauses: list[str] = []
        params: list[Any] = []
        if suite_name:
            clauses.append("suite_name = ?")
            params.append(suite_name)
        if split:
            clauses.append("split = ?")
            params.append(split)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = self.conn.execute(
            f"SELECT summary_json FROM runs {where} ORDER BY created_at DESC LIMIT ?",
            params,
        ).fetchall()
        return [RunSummary.model_validate_json(r[0]) for r in rows]

    def get_samples(self, run_id: str) -> list[SampleResult]:
        rows = self.conn.execute(
            "SELECT sample_json FROM samples WHERE run_id = ? ORDER BY case_id, epoch",
            [run_id],
        ).fetchall()
        return [SampleResult.model_validate_json(r[0]) for r in rows]

    def update_triage(
        self,
        run_id: str,
        case_id: str,
        epoch: int,
        label: TriageLabel,
        notes: str = "",
    ) -> bool:
        """Record a human triage verdict (`agent_bug` vs `eval_bug`) on a sample."""
        row = self.conn.execute(
            "SELECT sample_json FROM samples WHERE run_id = ? AND case_id = ? AND epoch = ?",
            [run_id, case_id, epoch],
        ).fetchone()
        if not row:
            return False
        sample = SampleResult.model_validate_json(row[0])
        sample.triage_label = label
        sample.triage_notes = notes
        self.conn.execute(
            """
            UPDATE samples
            SET triage_label = ?, triage_notes = ?, sample_json = ?
            WHERE run_id = ? AND case_id = ? AND epoch = ?
            """,
            [label.value, notes, sample.model_dump_json(), run_id, case_id, epoch],
        )
        return True

    def layer_breakdown(self, run_id: str) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT layer, COUNT(*) FROM attributions WHERE run_id = ? GROUP BY layer",
            [run_id],
        ).fetchall()
        return {str(layer): int(count) for layer, count in rows}

    def get_spans(self, run_id: str, case_id: str | None = None) -> list[dict[str, Any]]:
        if case_id:
            rows = self.conn.execute(
                """
                SELECT span_id, trace_id, case_id, epoch, parent_span_id, name, kind,
                       duration_ms, status, attributes_json
                FROM spans WHERE run_id = ? AND case_id = ? ORDER BY start_time_ns
                """,
                [run_id, case_id],
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT span_id, trace_id, case_id, epoch, parent_span_id, name, kind,
                       duration_ms, status, attributes_json
                FROM spans WHERE run_id = ? ORDER BY start_time_ns
                """,
                [run_id],
            ).fetchall()
        return [
            {
                "span_id": r[0],
                "trace_id": r[1],
                "case_id": r[2],
                "epoch": r[3],
                "parent_span_id": r[4],
                "name": r[5],
                "kind": r[6],
                "duration_ms": r[7],
                "status": r[8],
                "attributes": json.loads(r[9]) if r[9] else {},
            }
            for r in rows
        ]

    def saturated_cases(
        self,
        suite_name: str,
        min_runs: int = 3,
        split: str = "golden",
    ) -> list[str]:
        """Return case_ids that achieved 100% pass rate across the last `min_runs` runs of `split`."""
        rows = self.conn.execute(
            """
            WITH recent_runs AS (
                SELECT run_id FROM runs
                WHERE suite_name = ? AND split = ?
                ORDER BY created_at DESC
                LIMIT ?
            )
            SELECT s.case_id
            FROM samples s
            JOIN recent_runs r ON s.run_id = r.run_id
            GROUP BY s.case_id
            HAVING COUNT(DISTINCT s.run_id) >= ? AND BOOL_AND(s.passed)
            ORDER BY s.case_id
            """,
            [suite_name, split, min_runs, min_runs],
        ).fetchall()
        return [str(r[0]) for r in rows]
