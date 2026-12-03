"""Model alias resolution and token pricing registry for cloud & local providers."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ModelPricing(BaseModel):
    """USD cost per 1M input/output tokens."""

    input_per_1m_usd: float = 0.0
    output_per_1m_usd: float = 0.0


class ModelConfig(BaseModel):
    """Named model alias mapped to an Inspect AI model identifier and pricing."""

    alias: str
    model_id: str
    provider_type: str = "cloud"  # "cloud" | "local" | "mock"
    pricing: ModelPricing = Field(default_factory=ModelPricing)
    notes: str = ""


class ModelRegistry:
    """Resolves user-friendly aliases to Inspect model strings and computes sample costs."""

    def __init__(self, models: list[ModelConfig] | None = None) -> None:
        self._by_alias: dict[str, ModelConfig] = {}
        self._by_model_id: dict[str, ModelConfig] = {}
        for cfg in models or []:
            self._by_alias[cfg.alias] = cfg
            self._by_model_id[cfg.model_id] = cfg

    def resolve(self, model_or_alias: str) -> str:
        """Return the canonical Inspect AI model identifier."""
        if model_or_alias in self._by_alias:
            return self._by_alias[model_or_alias].model_id
        return model_or_alias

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


def load_model_registry(path: Path | None = None) -> ModelRegistry:
    """Load model aliases & pricing from `configs/models.yaml` if present."""
    target = path or Path("configs/models.yaml")
    if not target.exists():
        return ModelRegistry()
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    items = raw.get("models", [])
    configs = [ModelConfig.model_validate(item) for item in items]
    return ModelRegistry(configs)
