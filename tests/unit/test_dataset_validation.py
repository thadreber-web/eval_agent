"""Unit tests for case-set schema validation, split isolation, and held-out hygiene."""

from __future__ import annotations

import json
from pathlib import Path

from eval_agent.datasets.validator import validate_suite


def test_builtin_pilot_suites_validate() -> None:
    jv = validate_suite(Path("suites/job_vetting"))
    assert jv.valid, jv.errors
    assert jv.case_counts["dev"] == 5
    assert jv.case_counts["golden"] == 10

    sbx = validate_suite(Path("suites/sandbox_smoke"))
    assert sbx.valid, sbx.errors
    assert sbx.case_counts["dev"] == 2
    assert sbx.case_counts["golden"] == 5

    ho = validate_suite(Path("suites/hermes_obedience"))
    assert ho.valid, ho.errors
    assert ho.case_counts["dev"] == 3
    assert ho.case_counts["golden"] == 9

    hl = validate_suite(Path("suites/hermes_live"))
    assert hl.valid, hl.errors
    assert hl.case_counts["dev"] == 1
    assert hl.case_counts["golden"] == 5


def test_validator_rejects_duplicate_ids_and_split_mismatch(tmp_path: Path) -> None:
    suite_dir = tmp_path / "bad_suite"
    (suite_dir / "cases").mkdir(parents=True)
    (suite_dir / "suite.yaml").write_text(
        "name: bad_suite\n"
        "adapter: prompt_agent\n"
        "splits:\n"
        "  dev: cases/dev.jsonl\n"
        "  golden: cases/golden.jsonl\n",
        encoding="utf-8",
    )
    bad_case_1 = {
        "id": "dup-1",
        "suite": "bad_suite",
        "split": "dev",
        "input": {"task": "hello"},
    }
    bad_case_2 = {
        "id": "dup-1",
        "suite": "wrong_suite",
        "split": "dev",  # mismatched with golden file
        "input": {"task": "world"},
    }
    (suite_dir / "cases" / "dev.jsonl").write_text(json.dumps(bad_case_1) + "\n", encoding="utf-8")
    (suite_dir / "cases" / "golden.jsonl").write_text(
        json.dumps(bad_case_2) + "\n", encoding="utf-8"
    )

    report = validate_suite(suite_dir, repo_root=tmp_path)
    assert not report.valid
    joined = "\n".join(report.errors)
    assert "Duplicate case id 'dup-1'" in joined
    assert "wrong_suite" in joined
    assert "mismatched split" in joined
