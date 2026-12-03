"""Bridge Inspect AI execution logs into OpenTelemetry GenAI semantic convention spans."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SpanRecord:
    """Normalized OTel-compatible span record for DuckDB storage, JSONL export, and replay."""

    span_id: str
    trace_id: str
    run_id: str
    case_id: str
    epoch: int
    parent_span_id: str | None
    name: str
    kind: str = "INTERNAL"
    start_time_ns: int = 0
    end_time_ns: int = 0
    duration_ms: float = 0.0
    status: str = "OK"
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "run_id": self.run_id,
            "case_id": self.case_id,
            "epoch": self.epoch,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind,
            "start_time_ns": self.start_time_ns,
            "end_time_ns": self.end_time_ns,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
        }


def _to_ns(ts: Any) -> int:
    if isinstance(ts, int):
        return ts
    if isinstance(ts, float):
        return int(ts * 1e9)
    if isinstance(ts, datetime):
        return int(ts.timestamp() * 1e9)
    if isinstance(ts, str):
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return int(dt.timestamp() * 1e9)
        except ValueError:
            return 0
    return 0


def _new_hex_id(n_bytes: int = 8) -> str:
    return uuid.uuid4().hex[: n_bytes * 2]


def extract_otel_spans_from_log(run_id: str, eval_log: Any) -> list[SpanRecord]:
    """Convert Inspect AI EvalLog samples & events into GenAI semantic convention OTel spans."""
    spans: list[SpanRecord] = []
    model_name = str(getattr(eval_log.eval, "model", "unknown"))

    for sample in getattr(eval_log, "samples", None) or []:
        trace_id = _new_hex_id(16)
        root_span_id = _new_hex_id(8)
        case_id = str(getattr(sample, "id", "unknown"))
        epoch = int(getattr(sample, "epoch", 1) or 1)
        total_time_s = float(getattr(sample, "total_time", 0.0) or 0.0)

        spans.append(
            SpanRecord(
                span_id=root_span_id,
                trace_id=trace_id,
                run_id=run_id,
                case_id=case_id,
                epoch=epoch,
                parent_span_id=None,
                name="gen_ai.agent.invoke",
                kind="SERVER",
                duration_ms=total_time_s * 1000.0,
                status="ERROR" if getattr(sample, "error", None) else "OK",
                attributes={
                    "gen_ai.request.model": model_name,
                    "eval.run_id": run_id,
                    "eval.case_id": case_id,
                    "eval.epoch": epoch,
                },
            )
        )

        for event in getattr(sample, "events", None) or []:
            ev_type = str(getattr(event, "event", ""))
            ts_ns = _to_ns(getattr(event, "timestamp", 0))
            working_start = float(getattr(event, "working_start", 0.0) or 0.0)

            if ev_type == "model":
                output = getattr(event, "output", None)
                usage = getattr(output, "usage", None) if output else None
                in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "output_tokens", 0) or 0)
                duration_s = float(getattr(output, "time", 0.0) or 0.0)
                spans.append(
                    SpanRecord(
                        span_id=_new_hex_id(8),
                        trace_id=trace_id,
                        run_id=run_id,
                        case_id=case_id,
                        epoch=epoch,
                        parent_span_id=root_span_id,
                        name="gen_ai.client.operation",
                        kind="CLIENT",
                        start_time_ns=ts_ns,
                        end_time_ns=ts_ns + int(duration_s * 1e9),
                        duration_ms=duration_s * 1000.0,
                        status="OK",
                        attributes={
                            "gen_ai.operation.name": "chat",
                            "gen_ai.request.model": str(getattr(event, "model", model_name)),
                            "gen_ai.usage.input_tokens": in_tok,
                            "gen_ai.usage.output_tokens": out_tok,
                            "eval.working_start_s": working_start,
                        },
                    )
                )
            elif ev_type == "tool":
                tool_err = getattr(event, "error", None)
                spans.append(
                    SpanRecord(
                        span_id=_new_hex_id(8),
                        trace_id=trace_id,
                        run_id=run_id,
                        case_id=case_id,
                        epoch=epoch,
                        parent_span_id=root_span_id,
                        name=f"gen_ai.tool.{getattr(event, 'function', 'unknown')}",
                        kind="INTERNAL",
                        start_time_ns=ts_ns,
                        end_time_ns=ts_ns,
                        duration_ms=0.0,
                        status="ERROR" if tool_err else "OK",
                        attributes={
                            "gen_ai.tool.name": str(getattr(event, "function", "unknown")),
                            "gen_ai.tool.call.id": str(getattr(event, "id", "")),
                            "gen_ai.tool.arguments": getattr(event, "arguments", {}),
                            "gen_ai.tool.error": str(tool_err) if tool_err else None,
                        },
                    )
                )
            elif ev_type == "sandbox":
                spans.append(
                    SpanRecord(
                        span_id=_new_hex_id(8),
                        trace_id=trace_id,
                        run_id=run_id,
                        case_id=case_id,
                        epoch=epoch,
                        parent_span_id=root_span_id,
                        name=f"eval.sandbox.{getattr(event, 'action', 'exec')}",
                        kind="INTERNAL",
                        start_time_ns=ts_ns,
                        end_time_ns=ts_ns,
                        status="OK",
                        attributes={
                            "sandbox.action": str(getattr(event, "action", "")),
                            "sandbox.cmd": str(getattr(event, "cmd", "")),
                        },
                    )
                )

    return spans


def export_spans_jsonl(spans: list[SpanRecord], output_path: Path) -> Path:
    """Write OTel spans to a newline-delimited JSON file for replay or external collectors."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for span in spans:
            fh.write(json.dumps(span.to_dict(), default=str) + "\n")
    return output_path
