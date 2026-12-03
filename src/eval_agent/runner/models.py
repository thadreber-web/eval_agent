"""Model alias resolution, endpoint config, and token pricing registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ModelPricing(BaseModel):
    """USD cost per 1M input/output tokens."""

    input_per_1m_usd: float = 0.0
    output_per_1m_usd: float = 0.0


class ModelConfig(BaseModel):
    """Named model alias mapped to an Inspect AI model identifier, optional base URL, and pricing."""

    alias: str
    model_id: str
    provider_type: str = "self_hosted"  # "self_hosted" | "cloud" | "local" | "mock"
    base_url: str | None = None
    api_key_env: str | None = None
    model_args: dict[str, Any] = Field(default_factory=dict)
    pricing: ModelPricing = Field(default_factory=ModelPricing)
    notes: str = ""


class ModelRegistry:
    """Resolves user-friendly aliases to Inspect model strings, base URLs, and sample costs."""

    def __init__(self, models: list[ModelConfig] | None = None) -> None:
        self._by_alias: dict[str, ModelConfig] = {}
        self._by_model_id: dict[str, ModelConfig] = {}
        for cfg in models or []:
            self._by_alias[cfg.alias] = cfg
            self._by_model_id[cfg.model_id] = cfg

    def get_config(self, model_or_alias: str) -> ModelConfig | None:
        """Return full ModelConfig for an alias or canonical model_id, if registered."""
        return self._by_alias.get(model_or_alias) or self._by_model_id.get(model_or_alias)

    def resolve(self, model_or_alias: str) -> str:
        """Return the canonical Inspect AI model identifier."""
        cfg = self._by_alias.get(model_or_alias)
        return cfg.model_id if cfg else model_or_alias

    def estimate_cost(self, model_id: str, input_tokens: int, output_tokens: int) -> float:
        """Compute USD cost from token counts using configured pricing table."""
        cfg = self._by_model_id.get(model_id) or self._by_alias.get(model_id)
        if cfg is None:
            return 0.0
        cost = (input_tokens / 1_000_000.0) * cfg.pricing.input_per_1m_usd + (
            output_tokens / 1_000_000.0
        ) * cfg.pricing.output_per_1m_usd
        return round(cost, 6)

    def all_configs(self) -> list[ModelConfig]:
        return list(self._by_alias.values())


def _read_model_configs(path: Path) -> list[ModelConfig]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [ModelConfig.model_validate(item) for item in raw.get("models", [])]


def load_model_registry(
    path: Path | None = None,
    include_local_override: bool = True,
) -> ModelRegistry:
    """Load model aliases & pricing from `configs/models.yaml`, overlaying `models.local.yaml` if present."""
    target = path or Path("configs/models.yaml")
    merged: dict[str, ModelConfig] = {cfg.alias: cfg for cfg in _read_model_configs(target)}

    if include_local_override:
        local_override = target.with_name(f"{target.stem}.local{target.suffix}")
        for cfg in _read_model_configs(local_override):
            merged[cfg.alias] = cfg

    return ModelRegistry(list(merged.values()))
