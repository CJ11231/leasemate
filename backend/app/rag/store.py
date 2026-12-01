"""Postgres + pgvector access for chunks. Plain SQL, no ORM."""

import logging

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel

from app.rag.chunking import Chunk

log = logging.getLogger("leasemate")


class SearchHit(BaseModel):
    doc_id: str
    title: str
    section: str
    language: str
    text: str
    score: float  # cosine similarity, 1.0 = identical direction


def _vector(values: list[float]) -> str:
    """pgvector accepts '[0.1,0.2,...]' as text; casting with ::vector avoids a client package."""
    return "[" + ",".join(str(v) for v in values) + "]"


def ensure_schema(conn: psycopg.Connection, dim: int) -> None:
    """Create the table if needed. Safe to run any number of times."""
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id BIGSERIAL PRIMARY KEY,
            doc_id TEXT NOT NULL,
            language TEXT NOT NULL,
            title TEXT NOT NULL,
            section TEXT NOT NULL,
            chunk_index INT NOT NULL,
            text TEXT NOT NULL,
            embedding vector({int(dim)}) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (doc_id, language, chunk_index)
        )
        """
    )
    # HNSW index for cosine distance. With ~60 rows Postgres will just scan the table;
    # the index matters once the corpus grows.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS chunks_embedding_idx "
        "ON chunks USING hnsw (embedding vector_cosine_ops)"
    )


def replace_doc(
    conn: psycopg.Connection,
    doc_id: str,
    language: str,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    """Swap all chunks of one document in a single transaction (delete, then insert)."""
    with conn.transaction():
        conn.execute("DELETE FROM chunks WHERE doc_id = %s AND language = %s", (doc_id, language))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks"
                " (doc_id, language, title, section, chunk_index, text, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s::vector)",
                [
                    (c.doc_id, c.language, c.title, c.section, c.chunk_index, c.text, _vector(e))
                    for c, e in zip(chunks, embeddings, strict=True)
                ],
            )


def delete_missing(conn: psycopg.Connection, keep: set[tuple[str, str]]) -> int:
    """Remove documents (doc_id, language) that no longer exist on disk. Returns rows deleted."""
    stored = conn.execute("SELECT DISTINCT doc_id, language FROM chunks").fetchall()
    deleted = 0
    for doc_id, language in stored:
        if (doc_id, language) not in keep:
            with conn.transaction():
                cur = conn.execute(
                    "DELETE FROM chunks WHERE doc_id = %s AND language = %s", (doc_id, language)
                )
            deleted += cur.rowcount
    return deleted


def count_chunks(conn: psycopg.Connection) -> int:
    row = conn.execute("SELECT count(*) FROM chunks").fetchone()
    assert row is not None
    return int(row[0])


def search_chunks(conn: psycopg.Connection, query_vector: list[float], k: int) -> list[SearchHit]:
    """The k chunks closest to the query by cosine distance (`<=>`), best first."""
    vec = _vector(query_vector)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT doc_id, title, section, language, text,"
            " 1 - (embedding <=> %s::vector) AS score"
            " FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s",
            (vec, vec, k),
        )
        return [SearchHit(**row) for row in cur.fetchall()]
