"""Validation checks for evaluation suites, splits, fixtures, and held-out hygiene."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from eval_agent.datasets.loader import load_cases_file, load_suite_spec
from eval_agent.schema.case import Split


@dataclass(slots=True)
class ValidationReport:
    """Structured result from validating a suite directory."""

    suite_name: str
    valid: bool
    case_counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _is_git_tracked(path: Path, repo_root: Path) -> bool:
    try:
        rel = path.resolve().relative_to(repo_root.resolve())
    except ValueError:
        return False
    try:
        out = subprocess.check_output(
            ["git", "ls-files", str(rel)],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return bool(out)
    except (OSError, subprocess.CalledProcessError):
        return False


def validate_suite(suite_dir: Path, repo_root: Path | None = None) -> ValidationReport:
    """Validate suite manifest, cases across splits, fixtures, and held-out hygiene."""
    root = suite_dir.resolve()
    errors: list[str] = []
    warnings: list[str] = []
    counts: dict[str, int] = {}

    try:
        spec = load_suite_spec(root)
    except Exception as exc:
        return ValidationReport(
            suite_name=root.name,
            valid=False,
            errors=[f"Failed to load suite.yaml: {exc}"],
        )

    if spec.system_prompt_file and not (root / spec.system_prompt_file).exists():
        errors.append(f"Missing system_prompt_file: {spec.system_prompt_file}")

    if spec.default_env and spec.default_env.compose_file:
        compose_path = root / spec.default_env.compose_file
        if not compose_path.exists():
            errors.append(f"Missing default_env compose_file: {spec.default_env.compose_file}")

    seen_ids: dict[str, str] = {}
    git_root = repo_root or Path.cwd()

    for split_name, rel_path in spec.splits.items():
        case_file = root / rel_path
        if split_name == Split.HELD_OUT.value and case_file.exists() and _is_git_tracked(case_file, git_root):
            errors.append(
                f"Held-out split '{rel_path}' is tracked by git! "
                "Keep held_out splits untracked/private to avoid contamination."
            )

        if not case_file.exists():
            if split_name == Split.HELD_OUT.value:
                counts[split_name] = 0
                warnings.append(f"Optional private held_out split not present locally: {rel_path}")
            else:
                errors.append(f"Missing split file for '{split_name}': {rel_path}")
            continue

        try:
            cases = load_cases_file(case_file)
        except Exception as exc:
            errors.append(f"Invalid cases in '{rel_path}': {exc}")
            continue

        counts[split_name] = len(cases)
        if split_name == Split.GOLDEN.value and len(cases) == 0:
            errors.append("Golden split must contain at least 1 case.")

        for case in cases:
            if case.id in seen_ids:
                errors.append(
                    f"Duplicate case id '{case.id}' found in '{split_name}' "
                    f"(already defined in '{seen_ids[case.id]}')"
                )
            else:
                seen_ids[case.id] = split_name

            if case.suite != spec.name:
                errors.append(
                    f"Case '{case.id}' declares suite '{case.suite}' != manifest '{spec.name}'"
                )

            if case.split.value != split_name:
                errors.append(
                    f"Case '{case.id}' in '{split_name}' file has mismatched split='{case.split.value}'"
                )

            if case.env and case.env.compose_file and not (root / case.env.compose_file).exists():
                errors.append(
                    f"Case '{case.id}' references missing compose_file '{case.env.compose_file}'"
                )

    return ValidationReport(
        suite_name=spec.name,
        valid=len(errors) == 0,
        case_counts=counts,
        errors=errors,
        warnings=warnings,
    )
