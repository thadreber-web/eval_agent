# eval-agent (`evalctl`)

A local-first, reliable AI agent evaluation harness built on top of **Inspect AI** and **Inspect Scout**.

## Core Principles

- **Evaluate the system `(model + harness + config)`**: every run stamps `tool_version`, `git_sha`, `git_dirty`, prompt hash, and case-set hash.
- **Deterministic-first Grader Pyramid**: Tier 1 deterministic checks (schema, ground truth, grounded citations, sandbox state) → Tier 2 trajectory checks (tools, loops, recovery, cutoff halts) → Tier 3 calibrated multi-judge LLM scoring.
- **Capability vs. Reliability**: tracks `pass@1`, unbiased `pass@k`, `pass^k` (all-k success), and `variance_tax = pass@1 - pass^k`.
- **7-Layer Failure Attribution**: attributes failures to `sandbox`, `auth`, `memory_context`, `tools`, `orchestration`, `cost_governance`, or `output_quality`.
- **Closed Loop**: OTel GenAI span capture, Inspect Scout scanners, local DuckDB comparison & triage dashboard, GitHub Actions CI gate, online trace mining, and meta-eval calibration/saturation audits.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

evalctl --version
evalctl validate suites/job_vetting
evalctl run suites/job_vetting --model hosted --split golden --epochs 3
evalctl dashboard
```

## Testing

```powershell
pytest -m "not integration" --cov=eval_agent
ruff check src tests
mypy src
```
