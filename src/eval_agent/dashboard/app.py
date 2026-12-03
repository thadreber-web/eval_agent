"""FastAPI local comparison, layer-attribution, and triage dashboard for eval-agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from eval_agent import __version__
from eval_agent.gate.evaluator import compare_runs
from eval_agent.metrics.store import DEFAULT_DB_PATH, EvalStore
from eval_agent.schema.attribution import TriageLabel

_TEMPLATE_PATH = Path(__file__).parent / "templates" / "index.html"


class TriageUpdateRequest(BaseModel):
    """Payload to classify a failed sample as agent_bug vs eval_bug."""

    run_id: str
    case_id: str
    epoch: int
    label: TriageLabel
    notes: str = ""


def create_app(db_path: Path = DEFAULT_DB_PATH) -> FastAPI:
    """Create the FastAPI dashboard application bound to `db_path`."""
    app = FastAPI(title="eval-agent dashboard", version=__version__)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_TEMPLATE_PATH.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/runs")
    def list_runs(
        suite: str | None = None,
        split: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        with EvalStore(db_path) as store:
            runs = store.list_runs(suite_name=suite, split=split, limit=limit)
        return [r.model_dump(mode="json") for r in runs]

    @app.get("/api/runs/{run_id}")
    def get_run_detail(run_id: str) -> dict[str, Any]:
        with EvalStore(db_path) as store:
            run = store.get_run(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
            samples = store.get_samples(run_id)
            layers = store.layer_breakdown(run_id)
        return {
            "run": run.model_dump(mode="json"),
            "layers": layers,
            "samples": [s.model_dump(mode="json") for s in samples],
        }

    @app.get("/api/compare")
    def compare(baseline: str, candidate: str) -> dict[str, Any]:
        with EvalStore(db_path) as store:
            base_run = store.get_run(baseline)
            cand_run = store.get_run(candidate)
            if base_run is None or cand_run is None:
                raise HTTPException(status_code=404, detail="Baseline or candidate run not found")
            base_samples = store.get_samples(baseline)
            cand_samples = store.get_samples(candidate)
        regressed, improved = compare_runs(base_samples, cand_samples)
        return {
            "baseline": base_run.model_dump(mode="json"),
            "candidate": cand_run.model_dump(mode="json"),
            "deltas": {
                "pass_at_1": cand_run.pass_at_1 - base_run.pass_at_1,
                "pass_pow_k": cand_run.pass_pow_k - base_run.pass_pow_k,
                "variance_tax": cand_run.variance_tax - base_run.variance_tax,
                "mean_cost_usd": cand_run.mean_cost_usd - base_run.mean_cost_usd,
                "latency_p95_ms": cand_run.latency_p95_ms - base_run.latency_p95_ms,
            },
            "regressed_cases": regressed,
            "improved_cases": improved,
        }

    @app.post("/api/triage")
    def update_triage(payload: TriageUpdateRequest) -> dict[str, Any]:
        with EvalStore(db_path) as store:
            ok = store.update_triage(
                run_id=payload.run_id,
                case_id=payload.case_id,
                epoch=payload.epoch,
                label=payload.label,
                notes=payload.notes,
            )
        if not ok:
            raise HTTPException(status_code=404, detail="Sample not found")
        return {"updated": True, "label": payload.label.value}

    return app
