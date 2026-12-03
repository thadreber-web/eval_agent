"""Normalize external production traces (OTel JSONL or agent logs) for online case mining."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class TraceRecord(BaseModel):
    """Unified trace representation shared between eval runs and production traffic."""

    trace_id: str
    model_id: str = "unknown"
    input_data: dict[str, Any] = Field(default_factory=dict)
    prompt_text: str = ""
    output_text: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    user_feedback: str | None = None  # e.g. "thumbs_down", "corrected:SKIP"
    metadata: dict[str, Any] = Field(default_factory=dict)


def ingest_prod_traces(path: Path) -> list[TraceRecord]:
    """Load production traces from JSONL (supports both flat agent logs and OTel span bundles)."""
    if not path.exists():
        raise FileNotFoundError(f"Trace file not found: {path}")

    records: list[TraceRecord] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        raw = json.loads(stripped)
        if not isinstance(raw, dict):
            continue

        # Accept either already-normalized TraceRecord fields or OTel-style attributes
        attrs = raw.get("attributes", {}) if isinstance(raw.get("attributes"), dict) else {}
        trace_id = str(raw.get("trace_id") or attrs.get("trace_id") or f"trace-{idx:04d}")
        input_data = raw.get("input_data") or raw.get("input") or {}
        if isinstance(input_data, str):
            input_data = {"posting_text": input_data}

        records.append(
            TraceRecord(
                trace_id=trace_id,
                model_id=str(
                    raw.get("model_id")
                    or attrs.get("gen_ai.request.model")
                    or "unknown"
                ),
                input_data=input_data,
                prompt_text=str(raw.get("prompt_text") or raw.get("prompt") or ""),
                output_text=str(raw.get("output_text") or raw.get("output") or ""),
                tool_calls=list(raw.get("tool_calls", [])),
                error=raw.get("error"),
                latency_ms=float(raw.get("latency_ms") or raw.get("duration_ms") or 0.0),
                cost_usd=float(raw.get("cost_usd") or 0.0),
                user_feedback=raw.get("user_feedback"),
                metadata=dict(raw.get("metadata", {})),
            )
        )
    return records
