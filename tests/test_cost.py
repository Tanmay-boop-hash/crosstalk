from pathlib import Path

import pytest
from pydantic import ValidationError

from crosstalk.eval.cost import (
    BudgetExceededError,
    LLMUsage,
    Pricing,
    Usage,
    check_budget,
    estimate,
    load_pricing,
)

REAL_CONFIG = Path(__file__).parents[1] / "configs" / "pricing.yaml"
META = {"source": "test", "checked": "2026-01-01"}


def fake_config() -> dict:
    """Round, made-up prices so the expected values are easy to check by hand."""
    return {
        "max_run_inr": 10,
        "llm": {"m": {"input_per_1m_tokens": 10, "output_per_1m_tokens": 50, **META}},
        "tts": {"t": {"per_1k_chars": 2, **META}},
        "stt": {"s": {"per_minute": 0.6, **META}},
    }


@pytest.fixture
def pricing() -> Pricing:
    return Pricing.model_validate(fake_config())


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (Usage(llm={"m": LLMUsage(input_tokens=1_000_000, output_tokens=0)}), 10),
        (Usage(llm={"m": LLMUsage(input_tokens=0, output_tokens=1_000_000)}), 50),
        (Usage(tts_chars={"t": 500}), 1),
        (Usage(stt_seconds={"s": 30}), 0.3),
    ],
)
def test_estimate_each_service(pricing, usage, expected):
    assert estimate(usage, pricing) == pytest.approx(expected)


def test_over_cap_raises(pricing):
    with pytest.raises(BudgetExceededError):
        check_budget(Usage(tts_chars={"t": 6000}), pricing)  # ₹12 against a ₹10 cap


def test_unknown_model_raises(pricing):
    with pytest.raises(KeyError):
        estimate(Usage(tts_chars={"nope": 1}), pricing)


def test_misspelled_key_is_rejected():
    config = fake_config()
    config["tts"]["t"]["per_1k_char"] = 2
    with pytest.raises(ValidationError):
        Pricing.model_validate(config)


def test_real_config_loads():
    load_pricing(REAL_CONFIG)
