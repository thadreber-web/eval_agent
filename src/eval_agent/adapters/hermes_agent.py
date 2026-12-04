"""Hermes Agent gateway adapter with per-sample isolated session keys."""

from __future__ import annotations

import os
import uuid
from typing import Any

from eval_agent.datasets.loader import LoadedSuite


class HermesGatewayAdapter:
    """Evaluates a live Hermes Agent gateway (`hermes gateway`, OpenAI-compatible HTTP API).

    Assigns a fresh `X-Hermes-Session-Key` per sample attempt so eval prompts never
    pollute interactive chat history. Configure endpoint via `HERMES_BASE_URL`
    (default `http://127.0.0.1:8642/v1`) and `HERMES_API_KEY` (or `API_SERVER_KEY`).
    """

    name = "hermes_gateway"

    def allowed_tools(self, loaded: LoadedSuite) -> list[str]:
        return ["hermes_gateway"]

    def build_solver(self, loaded: LoadedSuite) -> Any:
        from inspect_ai.model import ModelOutput
        from inspect_ai.solver import Generate, TaskState, solver
        from openai import AsyncOpenAI

        @solver
        def call_hermes_gateway() -> Any:
            async def solve(state: TaskState, _generate: Generate) -> TaskState:
                base_url = os.environ.get("HERMES_BASE_URL", "http://127.0.0.1:8642/v1")
                api_key = (
                    os.environ.get("HERMES_API_KEY")
                    or os.environ.get("API_SERVER_KEY")
                    or "no-key"
                )
                model_name = os.environ.get("HERMES_MODEL", "hermes-agent")
                session_key = f"eval-{loaded.spec.name}-{state.sample_id}-{uuid.uuid4().hex[:8]}"

                client = AsyncOpenAI(
                    base_url=base_url,
                    api_key=api_key,
                    default_headers={"X-Hermes-Session-Key": session_key},
                )
                try:
                    resp = await client.chat.completions.create(
                        model=model_name,
                        messages=[{"role": "user", "content": state.input_text}],
                    )
                    content = (resp.choices[0].message.content or "") if resp.choices else ""
                    state.output = ModelOutput.from_content(model=model_name, content=content)
                    state.completed = True
                finally:
                    await client.close()
                return state

            return solve

        return call_hermes_gateway()
