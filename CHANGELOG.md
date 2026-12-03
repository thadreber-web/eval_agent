# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-03

### Added
- Initial repository bootstrap (`pyproject.toml`, MIT `LICENSE`, `.gitignore`, `CHANGELOG.md`).
- Core `eval-agent` package (`evalctl` CLI) built on Inspect AI and Inspect Scout.
- Declarative case sets with `dev`, `golden`, and gitignored `held_out` splits plus `evalctl validate`.
- System fingerprinting (`tool_version`, `git_sha`, `git_dirty`, harness/prompt/case hashes) and DuckDB local analytics store.
- Three-tier grader pyramid (T1 deterministic, T2 trajectory, T3 multi-judge calibrated LLM judge).
- Reliability metrics (`pass@1`, unbiased `pass@k`, `pass^k`, `variance_tax`, bootstrap CIs) and 7-layer failure attribution.
- OpenTelemetry GenAI span bridge (`otel_bridge`) and production trace mining/promotion (`evalctl mine`, `evalctl promote`).
- Inspect Scout scanner integration (`evalctl scan`) for environment faults, refusals, reward hacking, and eval awareness.
- CI gate (`evalctl gate`) with GitHub Actions workflows (`.github/workflows/ci.yml`, `.github/workflows/eval-gate.yml`).
- Local FastAPI comparison & triage dashboard (`evalctl dashboard`) and meta-eval audits (`evalctl meta`, `evalctl calibrate`).
- Concrete pilot suites: `suites/job_vetting/` (structured verdict agent) and `suites/sandbox_smoke/` (Docker sandboxed tool agent).
