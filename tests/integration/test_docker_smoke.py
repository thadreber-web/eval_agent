"""Integration smoke tests requiring Docker or live LLM provider credentials."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from eval_agent.datasets.validator import validate_suite


@pytest.mark.integration
def test_docker_daemon_and_sandbox_suite_ready() -> None:
    assert shutil.which("docker") is not None, "Docker CLI must be installed"
    proc = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Docker daemon not running: {proc.stderr}"
    report = validate_suite(Path("suites/sandbox_smoke"))
    assert report.valid, report.errors
