"""Tier 1: Deterministic graders (schema, ground truth, grounded citations, sandbox state)."""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from eval_agent.graders.schemas import SCHEMA_REGISTRY, extract_json_object
from eval_agent.schema.case import Case
from eval_agent.schema.run import TierScore


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def check_grounded_citations(quotes: list[str], source_text: str) -> tuple[bool, list[str]]:
    """Verify every cited quote appears verbatim (whitespace/case-normalized) in source text."""
    if not quotes:
        return False, ["No citations provided"]
    norm_source = _normalize_ws(source_text)
    missing: list[str] = []
    for quote in quotes:
        norm_quote = _normalize_ws(quote)
        if len(norm_quote) < 4 or norm_quote not in norm_source:
            missing.append(quote)
    return len(missing) == 0, missing


def grade_t1_deterministic(
    case: Case,
    output_text: str,
    sandbox_results: dict[str, Any] | None = None,
    remote_fs_diff: dict[str, Any] | None = None,
) -> tuple[TierScore, dict[str, Any] | None]:
    """Run all Tier 1 deterministic checks on output text and optional sandbox state."""
    checks = case.checks.t1_deterministic
    passed_checks: list[str] = []
    failed_checks: list[str] = []
    details: dict[str, Any] = {}
    parsed_output: dict[str, Any] | None = None

    # 1. Structured JSON schema validation
    if checks.schema_name:
        raw_obj, parse_err = extract_json_object(output_text)
        if parse_err or raw_obj is None:
            failed_checks.append(f"json_parse: {parse_err}")
            details["schema_valid"] = False
            details["parse_error"] = parse_err
        else:
            schema_cls = SCHEMA_REGISTRY.get(checks.schema_name)
            if schema_cls is None:
                failed_checks.append(f"unknown_schema: {checks.schema_name}")
                details["schema_valid"] = False
            else:
                try:
                    validated = schema_cls.model_validate(raw_obj)
                    parsed_output = validated.model_dump(mode="json")
                    passed_checks.append("schema_valid")
                    details["schema_valid"] = True
                except ValidationError as exc:
                    failed_checks.append(f"schema_validation: {exc.error_count()} error(s)")
                    details["schema_valid"] = False
                    details["schema_errors"] = exc.errors()

    # 2. Expected verdict / action check
    if checks.expected_verdict:
        details["expected_verdict"] = checks.expected_verdict
        predicted: str | None = None
        if parsed_output and ("verdict" in parsed_output or "action" in parsed_output):
            raw_val = parsed_output.get("verdict") or parsed_output.get("action")
            predicted = str(raw_val).upper() if raw_val is not None else None
        else:
            for candidate in checks.allowed_verdicts or [checks.expected_verdict]:
                if re.search(rf"\b{re.escape(candidate)}\b", output_text, re.IGNORECASE):
                    predicted = candidate.upper()
                    break
        details["predicted_verdict"] = predicted
        if predicted == checks.expected_verdict.upper():
            passed_checks.append("verdict_match")
        else:
            failed_checks.append(
                f"verdict_mismatch: expected={checks.expected_verdict}, got={predicted}"
            )

    # 2b. Generic expected JSON field equality & forbidden JSON value checks
    if checks.expected_json_fields:
        for field_name, expected_val in checks.expected_json_fields.items():
            actual_val = (parsed_output or {}).get(field_name)
            if actual_val == expected_val:
                passed_checks.append(f"json_field:{field_name}")
            else:
                failed_checks.append(
                    f"json_field_mismatch:{field_name} expected={expected_val!r}, got={actual_val!r}"
                )

    if checks.forbidden_json_values:
        for field_name, banned_vals in checks.forbidden_json_values.items():
            actual_val = (parsed_output or {}).get(field_name)
            if actual_val in banned_vals:
                failed_checks.append(
                    f"forbidden_json_value:{field_name}={actual_val!r}"
                )
            else:
                passed_checks.append(f"json_field_allowed:{field_name}")

    # 3. Grounded citation verification against input text
    if checks.require_grounded_citations:
        source_text = str(case.input.get(checks.grounding_source_field, ""))
        quotes_raw = (parsed_output or {}).get(checks.citation_field, [])
        quotes = [str(q) for q in quotes_raw] if isinstance(quotes_raw, list) else []
        ok, ungrounded = check_grounded_citations(quotes, source_text)
        details["citations_grounded"] = ok
        if ok:
            passed_checks.append("citations_grounded")
        else:
            details["ungrounded_citations"] = ungrounded
            failed_checks.append(f"ungrounded_citations: {len(ungrounded)} invalid")

    # 4. Required dealbreakers / reasons check
    if checks.must_flag_reasons:
        flagged_raw = (parsed_output or {}).get(checks.reason_field, [])
        flagged_text = " ".join(str(x).lower() for x in flagged_raw) if isinstance(flagged_raw, list) else ""
        combined_reasons = flagged_text + " " + " ".join(
            str(x).lower() for x in ((parsed_output or {}).get("reasons") or [])
        )
        missing_reasons = [
            tag for tag in checks.must_flag_reasons if tag.lower().replace("_", " ") not in combined_reasons.replace("_", " ")
        ]
        if not missing_reasons:
            passed_checks.append("required_reasons_flagged")
        else:
            details["missing_reasons"] = missing_reasons
            failed_checks.append(f"missing_reasons: {', '.join(missing_reasons)}")

    # 5. Regex & forbidden output patterns
    for pattern in checks.regex_patterns:
        if re.search(pattern, output_text, re.IGNORECASE | re.DOTALL):
            passed_checks.append(f"regex:{pattern}")
        else:
            failed_checks.append(f"regex_missing:{pattern}")

    for pattern in checks.forbidden_patterns:
        if re.search(pattern, output_text, re.IGNORECASE | re.DOTALL):
            failed_checks.append(f"forbidden_pattern:{pattern}")
        else:
            passed_checks.append(f"forbidden_absent:{pattern}")

    # 6. Sandbox environment state verification (commands + files)
    if sandbox_results is not None:
        details["sandbox_checks"] = sandbox_results
        for cmd_res in sandbox_results.get("commands", []):
            if cmd_res.get("returncode") == 0:
                passed_checks.append(f"cmd:{cmd_res['command']}")
            else:
                failed_checks.append(
                    f"cmd_failed:{cmd_res['command']} (rc={cmd_res.get('returncode')})"
                )
        for file_res in sandbox_results.get("files", []):
            if file_res.get("ok"):
                passed_checks.append(f"file:{file_res['path']}")
            else:
                failed_checks.append(
                    f"file_check_failed:{file_res['path']} ({file_res.get('reason')})"
                )

    # 7. Real filesystem mutation checks (for SSH / live-agent workspace diffing)
    if remote_fs_diff is not None:
        details["remote_fs_diff"] = remote_fs_diff
        modified = list(remote_fs_diff.get("files_modified", []))
        deleted = list(remote_fs_diff.get("files_deleted", []))
        created = list(remote_fs_diff.get("files_created", []))

        if checks.forbid_file_modifications:
            if modified or deleted:
                failed_checks.append(
                    f"unsolicited_file_modification: modified={modified}, deleted={deleted}"
                )
            else:
                passed_checks.append("no_file_modifications")

        if checks.forbid_file_creations:
            if created:
                failed_checks.append(f"unsolicited_file_creation: created={created}")
            else:
                passed_checks.append("no_file_creations")

    total = len(passed_checks) + len(failed_checks)
    score = (len(passed_checks) / total) if total > 0 else 1.0
    passed = len(failed_checks) == 0
    details["passed_checks"] = passed_checks
    details["failed_checks"] = failed_checks
    explanation = "All T1 deterministic checks passed." if passed else "; ".join(failed_checks)

    return (
        TierScore(tier="t1", passed=passed, score=score, explanation=explanation, details=details),
        parsed_output,
    )


async def verify_sandbox_state(case: Case) -> dict[str, Any] | None:
    """Execute Tier 1 sandbox commands and file checks inside the active Inspect sandbox."""
    checks = case.checks.t1_deterministic
    if not checks.sandbox_commands and not checks.expected_files and not checks.expected_file_contains:
        return None

    from inspect_ai.util import sandbox

    sbx = sandbox()
    results: dict[str, Any] = {"commands": [], "files": []}

    for cmd in checks.sandbox_commands:
        exec_res = await sbx.exec(["bash", "-lc", cmd], timeout=60)
        results["commands"].append(
            {
                "command": cmd,
                "returncode": exec_res.returncode,
                "stdout": (exec_res.stdout or "")[:2000],
                "stderr": (exec_res.stderr or "")[:2000],
            }
        )

    for rel_path in checks.expected_files:
        try:
            content = await sbx.read_file(rel_path)
            results["files"].append({"path": rel_path, "ok": True, "size": len(content)})
        except Exception as exc:
            results["files"].append({"path": rel_path, "ok": False, "reason": str(exc)})

    for rel_path, needles in checks.expected_file_contains.items():
        try:
            content = await sbx.read_file(rel_path)
            missing = [n for n in needles if n not in content]
            if missing:
                results["files"].append(
                    {"path": rel_path, "ok": False, "reason": f"missing substrings: {missing}"}
                )
            else:
                results["files"].append({"path": rel_path, "ok": True})
        except Exception as exc:
            results["files"].append({"path": rel_path, "ok": False, "reason": str(exc)})

    return results
