import os
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from app.config import get_settings
from app.rag.store import ensure_schema

DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"
DIM = 384


def skip_or_fail(reason: str) -> None:
    """Missing infrastructure skips a test on a laptop but must fail in CI (GitHub sets CI=true)."""
    if os.environ.get("CI"):
        pytest.fail(reason)
    pytest.skip(reason)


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
        connection.execute("TRUNCATE chunks RESTART IDENTITY")
        yield connection
