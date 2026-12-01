"""All configuration comes from environment variables (see .env.example)."""

from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # The repo-root .env, wherever we are started from (backend/ for pytest, repo root for make).
    # In Docker that file does not exist and the variables come from compose instead.
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    database_url: str = "postgresql://leasemate:leasemate@localhost:5432/leasemate"
    log_level: str = "INFO"
    # Allowed browser origins for the frontend (comma separated).
    cors_origins: str = "http://localhost:5173"

    # Knowledge base and embeddings. The vector column size must match the model's output size.
    docs_dir: str = str(REPO_ROOT / "data" / "docs")
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_dim: int = 384
    embedding_max_tokens: int = 512

    # Swiss VAT in percent, applied to leasing rates by the rate tool.
    vat_pct: Decimal = Decimal("8.1")

    # LLM provider. The key is read from the environment / repo-root .env only. SecretStr keeps
    # it out of reprs and logs; it is unwrapped in exactly one place (AnthropicLLM.from_settings).
    llm_provider: Literal["anthropic"] = "anthropic"
    anthropic_api_key: SecretStr | None = None
    llm_model: str = "claude-haiku-5-5"
    # Effort controls how much the model thinks (and so output tokens and latency).
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    llm_max_output_tokens: int = 4096  # per call; thinking counts toward it
    llm_max_retries: int = 2  # SDK retries with backoff on connection errors, 429 and 5xx

    # Prices in USD per million tokens, for cost tracking. Claude Haiku 5.5, prompts up to 100K
    # tokens (ours stay far below: see agent_max_total_tokens). Cache reads 0.1x input, 5-minute
    # cache writes 1.25x input.
    llm_price_input_usd_per_mtok: Decimal = Decimal("0.10")
    llm_price_output_usd_per_mtok: Decimal = Decimal("0.50")
    llm_price_cache_read_usd_per_mtok: Decimal = Decimal("0.01")
    llm_price_cache_write_usd_per_mtok: Decimal = Decimal("0.125")

    # Agent loop limits (per /chat request).
    agent_max_iterations: int = 5  # LLM calls
    agent_max_total_tokens: int = 50_000  # input + output, summed over all calls
    agent_timeout_s: float = 45.0

    # Guardrails (M4).
    max_input_chars: int = 2000  # longer messages get a polite refusal and an event
    # Below this top-1 cosine score a search counts as "nothing relevant". Tuned on real e5 scores
    # (README "Guardrails"): valid DE/EN queries scored >= 0.80, clearly unrelated ones 0.70-0.77.
    retrieval_min_score: float = 0.77


@lru_cache
def get_settings() -> Settings:
    return Settings()
