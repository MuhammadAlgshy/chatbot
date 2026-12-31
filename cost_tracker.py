"""Cost estimates based on API token usage and configured model pricing."""

import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Mapping, Optional

TOKENS_PER_MILLION = Decimal("1000000")
ZERO = Decimal("0")

RATE_ENV_VARS = (
    "OPENAI_INPUT_USD_PER_MILLION",
    "OPENAI_CACHED_INPUT_USD_PER_MILLION",
    "OPENAI_CACHE_WRITE_USD_PER_MILLION",
    "OPENAI_OUTPUT_USD_PER_MILLION",
)


@dataclass(frozen=True)
class ModelPricing:
    input_usd_per_million: Decimal
    cached_input_usd_per_million: Decimal
    cache_write_usd_per_million: Decimal
    output_usd_per_million: Decimal

    def __post_init__(self) -> None:
        rates = (
            self.input_usd_per_million,
            self.cached_input_usd_per_million,
            self.cache_write_usd_per_million,
            self.output_usd_per_million,
        )
        if any(not rate.is_finite() or rate < ZERO for rate in rates):
            raise ValueError("Pricing rates must be finite, non-negative numbers.")


@dataclass
class CostBreakdown:
    input_usd: Decimal = ZERO
    cached_input_usd: Decimal = ZERO
    cache_write_usd: Decimal = ZERO
    output_usd: Decimal = ZERO

    @property
    def total_usd(self) -> Decimal:
        return (
            self.input_usd
            + self.cached_input_usd
            + self.cache_write_usd
            + self.output_usd
        )

    def add(self, other: "CostBreakdown") -> None:
        self.input_usd += other.input_usd
        self.cached_input_usd += other.cached_input_usd
        self.cache_write_usd += other.cache_write_usd
        self.output_usd += other.output_usd

    def __str__(self) -> str:
        return (
            f"input ${self.input_usd:.8f} | cached ${self.cached_input_usd:.8f} "
            f"| cache writes ${self.cache_write_usd:.8f} "
            f"| output ${self.output_usd:.8f} | total ${self.total_usd:.8f}"
        )


DEFAULT_MODEL_PRICING = {
    "gpt-6-luna": ModelPricing(
        input_usd_per_million=Decimal("0.10"),
        cached_input_usd_per_million=Decimal("0.01"),
        cache_write_usd_per_million=Decimal("0.125"),
        output_usd_per_million=Decimal("0.50"),
    )
}


def get_model_pricing(
    model: str,
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[ModelPricing]:
    """Get default pricing or a complete set of custom rates from the environment."""
    environment = os.environ if environ is None else environ
    values = [environment.get(name, "").strip() for name in RATE_ENV_VARS]
    if not any(values):
        return DEFAULT_MODEL_PRICING.get(model)
    if not all(values):
        raise ValueError(
            "Set all four OPENAI_*_USD_PER_MILLION pricing variables together."
        )

    try:
        rates = [Decimal(value) for value in values]
    except InvalidOperation as error:
        raise ValueError("Pricing rates must be valid decimal numbers.") from error
    if any(not rate.is_finite() or rate < ZERO for rate in rates):
        raise ValueError("Pricing rates must be finite, non-negative numbers.")

    return ModelPricing(
        input_usd_per_million=rates[0],
        cached_input_usd_per_million=rates[1],
        cache_write_usd_per_million=rates[2],
        output_usd_per_million=rates[3],
    )


def calculate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    cached_input_tokens: int,
    cache_write_tokens: int,
    pricing: ModelPricing,
) -> CostBreakdown:
    """Estimate one API call's USD cost from usage and per-million-token rates."""
    token_counts = (
        prompt_tokens,
        completion_tokens,
        cached_input_tokens,
        cache_write_tokens,
    )
    if any(count < 0 for count in token_counts):
        raise ValueError("Token counts cannot be negative.")
    if cached_input_tokens + cache_write_tokens > prompt_tokens:
        raise ValueError("Cached and cache-write tokens exceed prompt tokens.")

    uncached_input_tokens = prompt_tokens - cached_input_tokens - cache_write_tokens
    return CostBreakdown(
        input_usd=(
            Decimal(uncached_input_tokens)
            * pricing.input_usd_per_million
            / TOKENS_PER_MILLION
        ),
        cached_input_usd=(
            Decimal(cached_input_tokens)
            * pricing.cached_input_usd_per_million
            / TOKENS_PER_MILLION
        ),
        cache_write_usd=(
            Decimal(cache_write_tokens)
            * pricing.cache_write_usd_per_million
            / TOKENS_PER_MILLION
        ),
        output_usd=(
            Decimal(completion_tokens)
            * pricing.output_usd_per_million
            / TOKENS_PER_MILLION
        ),
    )
