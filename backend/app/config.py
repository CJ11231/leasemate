"""All configuration comes from environment variables (see .env.example)."""

from decimal import Decimal
from functools import lru_cache
from pathlib import Path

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
