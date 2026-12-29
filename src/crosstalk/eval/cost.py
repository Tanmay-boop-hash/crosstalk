"""Worst-case cost estimates for paid API calls, in INR."""

import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _Price(_Strict):
    source: str
    checked: datetime.date


class LLMPrice(_Price):
    input_per_1m_tokens: float = Field(gt=0)
    output_per_1m_tokens: float = Field(gt=0)


class TTSPrice(_Price):
    per_1k_chars: float = Field(gt=0)


class STTPrice(_Price):
    per_minute: float = Field(gt=0)


class Pricing(_Strict):
    max_run_inr: float = Field(gt=0)
    llm: dict[str, LLMPrice]
    tts: dict[str, TTSPrice]
    stt: dict[str, STTPrice]


class LLMUsage(_Strict):
    input_tokens: int = Field(ge=0)
    # Includes reasoning tokens. For a worst case, pass max_tokens per call.
    output_tokens: int = Field(ge=0)


class Usage(_Strict):
    """Uncached calls only, keyed by model name."""

    llm: dict[str, LLMUsage] = Field(default_factory=dict)
    tts_chars: dict[str, int] = Field(default_factory=dict)
    stt_seconds: dict[str, float] = Field(default_factory=dict)


class BudgetExceededError(RuntimeError):
    pass


def load_pricing(path: Path) -> Pricing:
    return Pricing.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def estimate(usage: Usage, pricing: Pricing) -> float:
    """Return the cost in INR. An unknown model raises KeyError."""
    total = 0.0
    for model, used in usage.llm.items():
        price = pricing.llm[model]
        total += used.input_tokens * price.input_per_1m_tokens / 1_000_000
        total += used.output_tokens * price.output_per_1m_tokens / 1_000_000
    for model, chars in usage.tts_chars.items():
        total += chars * pricing.tts[model].per_1k_chars / 1_000
    for model, seconds in usage.stt_seconds.items():
        total += seconds * pricing.stt[model].per_minute / 60
    return total


def check_budget(usage: Usage, pricing: Pricing) -> float:
    """Return the estimate, or raise if it is over the per-run cap."""
    cost = estimate(usage, pricing)
    if cost > pricing.max_run_inr:
        raise BudgetExceededError(
            f"Estimated ₹{cost:.2f} exceeds the cap of ₹{pricing.max_run_inr:.2f}"
        )
    return cost
