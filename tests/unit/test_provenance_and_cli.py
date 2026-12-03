"""Unit tests for SemVer versioning, CLI --version, and git/content provenance."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from eval_agent import __version__
from eval_agent.cli import app
from eval_agent.datasets.loader import load_suite
from eval_agent.provenance import build_fingerprint, get_git_provenance, hash_cases
from eval_agent.runner.models import load_model_registry


def test_version_exposed_and_cli_flag() -> None:
    assert __version__ == "0.1.0"
    runner = CliRunner()
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_git_provenance_captures_sha_and_dirty_flag() -> None:
    prov = get_git_provenance(Path.cwd())
    assert prov.git_sha != "unknown"
    assert len(prov.git_sha) >= 7
    assert prov.branch != "unknown"
    assert isinstance(prov.git_dirty, bool)


def test_fingerprint_deterministic_hashes() -> None:
    loaded = load_suite(Path("suites/job_vetting"), split="dev")
    fp1 = build_fingerprint(
        suite=loaded.spec,
        split="dev",
        cases=loaded.cases,
        model_id="mockllm/model",
        prompt_text=loaded.system_prompt,
    )
    fp2 = build_fingerprint(
        suite=loaded.spec,
        split="dev",
        cases=list(reversed(loaded.cases)),
        model_id="mockllm/model",
        prompt_text=loaded.system_prompt,
    )
    assert fp1.tool_version == __version__
    assert fp1.case_set_hash == fp2.case_set_hash
    assert fp1.prompt_sha256 == fp2.prompt_sha256
    assert hash_cases(loaded.cases) == fp1.case_set_hash


def test_hosted_vllm_model_alias_and_local_override(tmp_path: Path) -> None:
    base_cfg = tmp_path / "models.yaml"
    base_cfg.write_text(
        "models:\n"
        "  - alias: hosted\n"
        "    model_id: openai-api/vllm/default\n"
        "    provider_type: self_hosted\n"
        "    api_key_env: VLLM_API_KEY\n",
        encoding="utf-8",
    )
    local_cfg = tmp_path / "models.local.yaml"
    local_cfg.write_text(
        "models:\n"
        "  - alias: hosted\n"
        "    model_id: openai-api/vllm/custom-local\n"
        "    provider_type: self_hosted\n"
        "    base_url: https://localhost:8000/v1\n"
        "    api_key_env: VLLM_API_KEY\n",
        encoding="utf-8",
    )

    base_only = load_model_registry(base_cfg, include_local_override=False)
    assert base_only.resolve("hosted") == "openai-api/vllm/default"

    with_override = load_model_registry(base_cfg, include_local_override=True)
    cfg = with_override.get_config("hosted")
    assert cfg is not None
    assert cfg.model_id == "openai-api/vllm/custom-local"
    assert cfg.base_url == "https://localhost:8000/v1"
    assert cfg.api_key_env == "VLLM_API_KEY"
    assert with_override.estimate_cost(cfg.model_id, 50_000, 10_000) == 0.0
