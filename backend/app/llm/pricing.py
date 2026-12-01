"""Turn token counts into money. Prices live in config (USD per million tokens), not in code."""

from dataclasses import dataclass
from decimal import Decimal

from app.config import Settings
from app.llm.base import Usage

_MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class Prices:
    input: Decimal  # USD per million tokens
    output: Decimal
    cache_read: Decimal
    cache_write: Decimal


def cost_usd(usage: Usage, prices: Prices) -> Decimal:
    """Exact cost in USD. Decimal, so many tiny per-request costs add up without float drift."""
    return (
        usage.input_tokens * prices.input
        + usage.output_tokens * prices.output
        + usage.cache_read_tokens * prices.cache_read
        + usage.cache_write_tokens * prices.cache_write
    ) / _MILLION


def to_chf(usd: Decimal, usd_chf_rate: Decimal) -> Decimal:
    """USD (as billed) to CHF with the configured rate. Exact Decimal, rounded only when stored."""
    return usd * usd_chf_rate


def prices_from(settings: Settings) -> Prices:
    return Prices(
        input=settings.llm_price_input_usd_per_mtok,
        output=settings.llm_price_output_usd_per_mtok,
        cache_read=settings.llm_price_cache_read_usd_per_mtok,
        cache_write=settings.llm_price_cache_write_usd_per_mtok,
    )
