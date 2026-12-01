"""Postgres access. For now only a connectivity check; schema arrives in M1/M5."""

import psycopg

from app.config import get_settings


def check_db() -> bool:
    """Return True if Postgres answers `SELECT 1` within 2 seconds."""
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.Error:
        return False
