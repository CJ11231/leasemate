"""Load data/docs into Postgres. Safe to run repeatedly: `python -m app.ingest`."""

import logging
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import psycopg

from app.config import get_settings
from app.logging_setup import setup_logging
from app.rag.chunking import Chunk, load_chunks
from app.rag.embedder import Embedder, make_e5_embedder
from app.rag.store import count_chunks, delete_missing, ensure_schema, replace_doc
from app.rag.tokens import find_oversize, load_passage_token_counter

log = logging.getLogger("leasemate")


class IngestError(Exception):
    pass


def ingest(
    conn: psycopg.Connection,
    docs_dir: Path,
    embedder: Embedder,
    count_tokens: Callable[[str], int] | None,
    *,
    dim: int,
    max_tokens: int,
) -> int:
    """Embed and store every document. Returns the number of chunks in the table afterwards."""
    chunks = load_chunks(docs_dir)
    if not chunks:
        # A wrong DOCS_DIR must not wipe the database.
        raise IngestError(f"no documents found in {docs_dir}")

    if count_tokens is not None:
        too_long = find_oversize(chunks, count_tokens, max_tokens)
        if too_long:
            details = ", ".join(f"{c.doc_id}.{c.language} § {c.section} ({n})" for c, n in too_long)
            raise IngestError(f"chunks over {max_tokens} tokens would be truncated: {details}")

    by_doc: dict[tuple[str, str], list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_doc[(chunk.doc_id, chunk.language)].append(chunk)

    ensure_schema(conn, dim)
    for (doc_id, language), doc_chunks in by_doc.items():
        embeddings = embedder.embed_passages([c.text for c in doc_chunks])
        if any(len(e) != dim for e in embeddings):
            raise IngestError(f"embedding size is not {dim} (wrong EMBEDDING_MODEL?)")
        replace_doc(conn, doc_id, language, doc_chunks, embeddings)
        log.info("ingested %s (%s): %d chunks", doc_id, language, len(doc_chunks))
    removed = delete_missing(conn, set(by_doc))
    if removed:
        log.info("removed %d chunks of documents that no longer exist", removed)
    return count_chunks(conn)


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    embedder = make_e5_embedder(settings.embedding_model)
    counter = load_passage_token_counter(settings.embedding_model)
    # autocommit: each `conn.transaction()` block is then a real transaction.
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        total = ingest(
            conn,
            Path(settings.docs_dir),
            embedder,
            counter,
            dim=settings.embedding_dim,
            max_tokens=settings.embedding_max_tokens,
        )
    log.info("done: %d chunks in the database", total)


if __name__ == "__main__":
    main()
