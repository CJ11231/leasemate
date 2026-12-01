import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from app.api.chat import _llm, get_answer_cache, get_rate_limiter
from app.config import Settings, get_settings
from app.llm.anthropic_client import AnthropicLLM
from app.ops.requests_log import ensure_schema as ensure_requests_schema
from app.rag.store import ensure_schema

DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"
DIM = 384


def make_settings(**overrides: Any) -> Settings:
    """Settings from defaults + overrides only: ignores .env, so tests never see a real key.

    (Environment variables would still apply; anthropic_api_key can be overridden explicitly.)
    """
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]  # pydantic-settings kwarg


def skip_or_fail(reason: str) -> None:
    """Missing infrastructure skips a test on a laptop but must fail in CI (GitHub sets CI=true)."""
    if os.environ.get("CI"):
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(autouse=True)
def no_real_llm(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """No test may build a real LLM client, even though .env may hold a real key locally.

    `AnthropicLLM.from_settings` is the only place a real client is created (via make_llm).
    Adapter tests build `AnthropicLLM` directly around a client with a mock HTTP transport.
    """
    _llm.cache_clear()
    # Fresh rate limiter and answer cache for every test (both are per-process singletons).
    get_rate_limiter.cache_clear()
    get_answer_cache.cache_clear()
    if request.node.get_closest_marker("allow_llm_factory"):
        return

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("tests must not create a real LLM client; use FakeLLM")

    monkeypatch.setattr(AnthropicLLM, "from_settings", refuse)


@pytest.fixture(scope="session")
def test_db_url() -> str:
    """A separate database, so tests never touch the dev data."""
    base = get_settings().database_url
    test_url = os.environ.get("TEST_DATABASE_URL") or make_conninfo(base, dbname="leasemate_test")
    try:
        with psycopg.connect(base, autocommit=True, connect_timeout=3) as admin:
            exists = admin.execute(
                "SELECT 1 FROM pg_database WHERE datname = 'leasemate_test'"
            ).fetchone()
            if not exists:
                admin.execute("CREATE DATABASE leasemate_test")
    except psycopg.Error as exc:
        skip_or_fail(f"Postgres not reachable: {exc}")
    return test_url


@pytest.fixture
def conn(test_db_url: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(test_db_url, autocommit=True) as connection:
        ensure_schema(connection, DIM)
        ensure_requests_schema(connection)
        connection.execute("TRUNCATE chunks, requests RESTART IDENTITY")
        yield connection
