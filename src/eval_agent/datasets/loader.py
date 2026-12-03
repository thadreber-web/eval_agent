"""Load declarative evaluation suites and cases into typed objects & Inspect datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from eval_agent.schema.case import Case, CaseStatus, Split, SuiteSpec


@dataclass(slots=True)
class LoadedSuite:
    """A resolved suite directory with its spec, prompt text, and loaded cases."""

    root: Path
    spec: SuiteSpec
    split: str
    cases: list[Case]
    system_prompt: str | None = None


def load_suite_spec(suite_dir: Path) -> SuiteSpec:
    """Read and validate `suite.yaml` inside `suite_dir`."""
    spec_path = suite_dir / "suite.yaml"
    if not spec_path.exists():
        raise FileNotFoundError(f"Suite manifest not found: {spec_path}")
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid suite.yaml (expected mapping): {spec_path}")
    return SuiteSpec.model_validate(raw)


def load_cases_file(path: Path) -> list[Case]:
    """Load cases from a `.jsonl`, `.json`, `.yaml`, or `.yml` file."""
    if not path.exists():
        return []
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    records: list[dict[str, Any]] = []
    if suffix == ".jsonl":
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {path}")
            records.append(item)
    elif suffix == ".json":
        parsed = json.loads(text)
        records = parsed if isinstance(parsed, list) else [parsed]
    elif suffix in {".yaml", ".yml"}:
        parsed = yaml.safe_load(text)
        if isinstance(parsed, list):
            records = parsed
        elif isinstance(parsed, dict):
            records = parsed.get("cases", [parsed])
        else:
            raise ValueError(f"Unsupported YAML root in {path}")
    else:
        raise ValueError(f"Unsupported case file extension '{suffix}': {path}")

    return [Case.model_validate(record) for record in records]


def load_suite(
    suite_dir: Path,
    split: str = Split.GOLDEN.value,
    include_retired: bool = False,
    tags: list[str] | None = None,
    case_ids: list[str] | None = None,
) -> LoadedSuite:
    """Load a suite manifest, system prompt, and filtered cases for the requested split."""
    root = suite_dir.resolve()
    spec = load_suite_spec(root)

    if split not in spec.splits:
        available = ", ".join(sorted(spec.splits))
        raise ValueError(f"Unknown split '{split}' for suite '{spec.name}'. Available: {available}")

    cases_path = root / spec.splits[split]
    cases = load_cases_file(cases_path)

    if not include_retired:
        cases = [c for c in cases if c.status == CaseStatus.ACTIVE]

    if tags:
        wanted = set(tags)
        cases = [c for c in cases if wanted.intersection(c.tags)]

    if case_ids:
        wanted_ids = set(case_ids)
        cases = [c for c in cases if c.id in wanted_ids]

    system_prompt: str | None = None
    if spec.system_prompt_file:
        prompt_path = root / spec.system_prompt_file
        if not prompt_path.exists():
            raise FileNotFoundError(f"System prompt file not found: {prompt_path}")
        system_prompt = prompt_path.read_text(encoding="utf-8")

    return LoadedSuite(
        root=root,
        spec=spec,
        split=split,
        cases=cases,
        system_prompt=system_prompt,
    )


def format_case_input(case: Case) -> str:
    """Render a case's prompt/input into a deterministic user prompt string."""
    if case.prompt:
        return case.prompt
    if "posting_text" in case.input:
        meta = case.input.get("metadata", {})
        header_lines = [f"{k}: {v}" for k, v in meta.items()] if isinstance(meta, dict) else []
        header = ("\n".join(header_lines) + "\n\n") if header_lines else ""
        return f"{header}{case.input['posting_text']}"
    if "task" in case.input:
        return str(case.input["task"])
    return json.dumps(case.input, indent=2, ensure_ascii=False)


def to_inspect_samples(loaded: LoadedSuite) -> list[Any]:
    """Convert a LoadedSuite's cases into `inspect_ai.dataset.Sample` instances."""
    from inspect_ai.dataset import Sample

    samples: list[Sample] = []
    for case in loaded.cases:
        env = case.env or loaded.spec.default_env
        files: dict[str, str] | None = None
        sandbox: tuple[str, str] | str | None = None

        if env and env.sandbox:
            if env.compose_file:
                compose_path = (loaded.root / env.compose_file).resolve()
                sandbox = (env.sandbox, str(compose_path))
            else:
                sandbox = env.sandbox
        if env and env.files:
            files = {}
            for target_path, content_or_rel in env.files.items():
                candidate = loaded.root / content_or_rel
                if candidate.is_file():
                    # Normalize Windows CRLF -> LF for Linux containers
                    files[target_path] = candidate.read_text(encoding="utf-8").replace("\r\n", "\n")
                else:
                    files[target_path] = content_or_rel.replace("\r\n", "\n")

        target = case.checks.t1_deterministic.expected_verdict or ""
        samples.append(
            Sample(
                id=case.id,
                input=format_case_input(case),
                target=target,
                files=files,
                sandbox=sandbox,
                metadata={
                    "case": case.model_dump(mode="json"),
                    "suite_name": loaded.spec.name,
                    "split": loaded.split,
                },
            )
        )
    return samples
