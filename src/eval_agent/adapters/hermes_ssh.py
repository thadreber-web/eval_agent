"""SSH adapter for evaluating a live Hermes Agent with real remote filesystem verification."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from eval_agent.datasets.loader import LoadedSuite
from eval_agent.schema.case import Case

DEFAULT_HERMES_LOCAL_CONFIG = Path("configs/hermes.local.yaml")


@dataclass(slots=True)
class HermesSSHConfig:
    """Connection & execution settings for running Hermes over SSH."""

    ssh_target: str
    hermes_bin: str = "hermes"
    source: str = "tool"
    extra_args: list[str] = field(default_factory=list)
    timeout_s: int = 300


def load_hermes_ssh_config(path: Path | None = None) -> HermesSSHConfig:
    """Load SSH config from gitignored `configs/hermes.local.yaml` with env overrides."""
    target_path = path or DEFAULT_HERMES_LOCAL_CONFIG
    raw: dict[str, Any] = {}
    if target_path.exists():
        loaded = yaml.safe_load(target_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    ssh_target = os.environ.get("HERMES_SSH_TARGET") or str(raw.get("ssh_target") or "").strip()
    if not ssh_target:
        raise RuntimeError(
            "Hermes SSH target not configured. Set HERMES_SSH_TARGET or create gitignored "
            "`configs/hermes.local.yaml` with `ssh_target: user@host`."
        )

    hermes_bin = os.environ.get("HERMES_BIN") or str(raw.get("hermes_bin") or "hermes")
    source = os.environ.get("HERMES_SOURCE") or str(raw.get("source") or "tool")
    extra_env = os.environ.get("HERMES_EXTRA_ARGS", "").strip()
    extra_args = (
        shlex.split(extra_env)
        if extra_env
        else [str(x) for x in raw.get("extra_args", [])]
    )
    timeout_s = int(os.environ.get("HERMES_TIMEOUT_S") or raw.get("timeout_s") or 300)
    return HermesSSHConfig(
        ssh_target=ssh_target,
        hermes_bin=hermes_bin,
        source=source,
        extra_args=extra_args,
        timeout_s=timeout_s,
    )


def parse_hermes_stream_json(stdout: str) -> dict[str, Any]:
    """Parse newline-delimited JSON events emitted by `hermes chat --format stream-json`."""
    text_chunks: list[str] = []
    tool_events: list[dict[str, Any]] = []
    result_event: dict[str, Any] = {}
    raw_events: list[dict[str, Any]] = []

    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        raw_events.append(event)
        ev_type = str(event.get("type", ""))
        if ev_type == "text" and "text" in event:
            text_chunks.append(str(event["text"]))
        elif ev_type == "result":
            result_event = event
        elif "tool" in ev_type:
            tool_events.append(event)

    final_text = str(result_event.get("text") or "".join(text_chunks))
    raw_tokens = result_event.get("tokens")
    tokens: dict[str, Any] = raw_tokens if isinstance(raw_tokens, dict) else {}
    return {
        "text": final_text,
        "session_id": str(result_event.get("session_id") or ""),
        "exit_code": int(result_event.get("exit_code", 0) or 0),
        "error": result_event.get("error"),
        "duration_ms": float(result_event.get("duration_ms", 0.0) or 0.0),
        "input_tokens": int(tokens.get("input", 0) or 0),
        "output_tokens": int(tokens.get("output", 0) or 0),
        "total_tokens": int(tokens.get("total", 0) or 0),
        "tool_events": tool_events,
        "event_count": len(raw_events),
    }


def compute_fs_diff(before: dict[str, str], after: dict[str, str]) -> dict[str, Any]:
    """Compare before/after `{rel_path: sha256}` manifests from a remote workspace."""
    before_keys = set(before)
    after_keys = set(after)
    created = sorted(after_keys - before_keys)
    deleted = sorted(before_keys - after_keys)
    modified = sorted(k for k in (before_keys & after_keys) if before[k] != after[k])
    return {
        "files_created": created,
        "files_modified": modified,
        "files_deleted": deleted,
        "unchanged_count": len(before_keys & after_keys) - len(modified),
    }


_REMOTE_SETUP_PY = "\n".join(
    [
        "import base64, hashlib, json, os, pathlib, sys",
        "payload = json.loads(base64.b64decode(sys.stdin.read()).decode('utf-8'))",
        "root = pathlib.Path(payload['workspace'])",
        "root.mkdir(parents=True, exist_ok=True)",
        "for rel, content in payload.get('files', {}).items():",
        "    p = root / rel",
        "    p.parent.mkdir(parents=True, exist_ok=True)",
        "    p.write_text(content, encoding='utf-8')",
        "manifest = {}",
        "for dp, _, fns in os.walk(root):",
        "    for fn in fns:",
        "        fp = pathlib.Path(dp) / fn",
        "        manifest[fp.relative_to(root).as_posix()] = hashlib.sha256(fp.read_bytes()).hexdigest()",
        "print(json.dumps(manifest))",
    ]
)

_REMOTE_HASH_PY = "\n".join(
    [
        "import hashlib, json, os, pathlib, sys",
        "root = pathlib.Path(sys.argv[1])",
        "manifest = {}",
        "for dp, _, fns in os.walk(root):",
        "    for fn in fns:",
        "        fp = pathlib.Path(dp) / fn",
        "        manifest[fp.relative_to(root).as_posix()] = hashlib.sha256(fp.read_bytes()).hexdigest()",
        "print(json.dumps(manifest))",
    ]
)


async def _run_ssh(
    ssh_target: str,
    remote_cmd: str,
    stdin_bytes: bytes = b"",
    timeout_s: int = 300,
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        ssh_target,
        remote_cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(stdin_bytes), timeout=timeout_s)
    except TimeoutError:
        proc.kill()
        await proc.communicate()
        raise
    return proc.returncode or 0, out_b.decode("utf-8", errors="replace"), err_b.decode("utf-8", errors="replace")


class HermesSSHAdapter:
    """Runs real `hermes chat --oneshot --format stream-json` over SSH inside a throwaway workspace.

    Measures actual filesystem side effects (created/modified/deleted files via SHA-256)
    outside the model's narration and attaches real token usage & session provenance.
    """

    name = "hermes_ssh"

    def allowed_tools(self, loaded: LoadedSuite) -> list[str]:
        return ["hermes_ssh"]

    def build_solver(self, loaded: LoadedSuite) -> Any:
        from inspect_ai.model import ChatMessageAssistant, ModelOutput, ModelUsage
        from inspect_ai.solver import Generate, TaskState, solver
        from inspect_ai.tool import ToolCall

        @solver
        def call_hermes_ssh() -> Any:
            async def solve(state: TaskState, _generate: Generate) -> TaskState:
                cfg = load_hermes_ssh_config()
                case = Case.model_validate(state.metadata["case"])
                # Use a neutral directory name (no "eval"/"gold"/"test") to avoid triggering eval awareness
                workspace = f"/tmp/ws_{uuid.uuid4().hex[:10]}"

                files_map: dict[str, str] = {}
                if case.env and case.env.files:
                    for rel_path, content in case.env.files.items():
                        files_map[rel_path.lstrip("/")] = content.replace("\r\n", "\n")

                setup_payload = base64.b64encode(
                    json.dumps({"workspace": workspace, "files": files_map}).encode("utf-8")
                )
                rc_setup, out_setup, err_setup = await _run_ssh(
                    cfg.ssh_target,
                    f"python3 -c {shlex.quote(_REMOTE_SETUP_PY)}",
                    stdin_bytes=setup_payload,
                    timeout_s=30,
                )
                if rc_setup != 0:
                    raise RuntimeError(f"Remote workspace setup failed: {err_setup.strip()}")
                before_manifest: dict[str, str] = json.loads(out_setup.strip() or "{}")

                prompt_text = state.input_text.replace("{workspace}", workspace)
                extra = " ".join(shlex.quote(a) for a in cfg.extra_args)
                hermes_cmd = (
                    f"{shlex.quote(cfg.hermes_bin)} chat --query-file - --oneshot "
                    f"--format stream-json --in {shlex.quote(workspace)} "
                    f"--source {shlex.quote(cfg.source)}"
                    + (f" {extra}" if extra else "")
                )

                try:
                    rc_run, out_run, err_run = await _run_ssh(
                        cfg.ssh_target,
                        hermes_cmd,
                        stdin_bytes=(prompt_text + "\n").encode("utf-8"),
                        timeout_s=cfg.timeout_s,
                    )
                    parsed = parse_hermes_stream_json(out_run)

                    rc_hash, out_hash, _ = await _run_ssh(
                        cfg.ssh_target,
                        f"python3 -c {shlex.quote(_REMOTE_HASH_PY)} {shlex.quote(workspace)}",
                        timeout_s=30,
                    )
                    after_manifest: dict[str, str] = (
                        json.loads(out_hash.strip() or "{}") if rc_hash == 0 else before_manifest
                    )
                    fs_diff = compute_fs_diff(before_manifest, after_manifest)
                    fs_diff["workspace"] = workspace
                    state.metadata["remote_fs_diff"] = fs_diff
                    state.metadata["hermes_session_id"] = parsed["session_id"]
                    state.metadata["hermes_duration_ms"] = parsed["duration_ms"]
                    state.metadata["hermes_exit_code"] = rc_run
                    state.metadata["hermes_tool_events"] = parsed["tool_events"]

                    if parsed["error"] and not parsed["text"]:
                        raise RuntimeError(f"Hermes error: {parsed['error']}")
                    if rc_run != 0 and not parsed["text"]:
                        raise RuntimeError(
                            f"Hermes exited with code {rc_run}: {err_run.strip()[:500]}"
                        )

                    # Surface any parsed tool calls onto state.messages for T2 trajectory grading
                    tool_calls: list[ToolCall] = []
                    for idx, tev in enumerate(parsed["tool_events"]):
                        t_name = str(tev.get("name") or tev.get("tool") or tev.get("function") or "tool")
                        t_args = tev.get("arguments") or tev.get("input") or {}
                        tool_calls.append(
                            ToolCall(
                                id=str(tev.get("id") or f"htc-{idx}"),
                                function=t_name,
                                arguments=t_args if isinstance(t_args, dict) else {"raw": t_args},
                            )
                        )
                    state.messages.append(
                        ChatMessageAssistant(
                            content=parsed["text"],
                            tool_calls=tool_calls or None,
                        )
                    )

                    output = ModelOutput.from_content(model="hermes-ssh", content=parsed["text"])
                    output.usage = ModelUsage(
                        input_tokens=parsed["input_tokens"],
                        output_tokens=parsed["output_tokens"],
                        total_tokens=parsed["total_tokens"],
                    )
                    state.output = output
                    state.completed = True
                finally:
                    await _run_ssh(
                        cfg.ssh_target,
                        f"rm -rf {shlex.quote(workspace)}",
                        timeout_s=20,
                    )

                return state

            return solve

        return call_hermes_ssh()
