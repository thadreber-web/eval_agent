"""Git and content-hash provenance utilities for reproducible eval runs."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from eval_agent import __version__
from eval_agent.schema.case import Case, SuiteSpec
from eval_agent.schema.run import GitProvenance, SystemFingerprint


def get_git_provenance(repo_dir: Path | None = None) -> GitProvenance:
    """Capture current git SHA, branch, and dirty-tree status safely."""
    cwd = str(repo_dir or Path.cwd())
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return GitProvenance(
            git_sha=sha or "unknown",
            git_dirty=bool(porcelain),
            branch=branch or "unknown",
        )
    except (OSError, subprocess.CalledProcessError):
        return GitProvenance()


def sha256_text(text: str) -> str:
    """Return hex SHA-256 of UTF-8 normalized text."""
    normalized = text.replace("\r\n", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def hash_cases(cases: list[Case]) -> str:
    """Deterministic content hash over an ordered set of cases."""
    canonical = [
        case.model_dump(mode="json", exclude={"provenance"})
        for case in sorted(cases, key=lambda c: c.id)
    ]
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return sha256_text(payload)


def hash_tool_schemas(tools: list[str]) -> str | None:
    """Deterministic hash of tool names / schema identifiers."""
    if not tools:
        return None
    payload = json.dumps(sorted(tools), separators=(",", ":"))
    return sha256_text(payload)


def build_fingerprint(
    suite: SuiteSpec,
    split: str,
    cases: list[Case],
    model_id: str,
    prompt_text: str | None = None,
    allowed_tools: list[str] | None = None,
    model_params: dict[str, Any] | None = None,
    repo_dir: Path | None = None,
) -> SystemFingerprint:
    """Build a full SystemFingerprint for a `(model + harness + config)` eval run."""
    git = get_git_provenance(repo_dir)
    return SystemFingerprint(
        tool_version=__version__,
        git_sha=git.git_sha,
        git_dirty=git.git_dirty,
        suite_name=suite.name,
        suite_version=suite.version,
        split=split,
        case_set_hash=hash_cases(cases),
        harness_id=suite.adapter,
        prompt_sha256=sha256_text(prompt_text) if prompt_text else None,
        tool_schema_hash=hash_tool_schemas(allowed_tools or []),
        model_id=model_id,
        model_params=model_params or {},
    )
