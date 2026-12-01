from pathlib import Path

import psycopg
import pydantic
import pytest

from app.ingest import IngestError, ingest
from app.rag.embedder import FakeEmbedder
from app.rag.store import count_chunks
from app.tools.search import SearchArgs, search_documents
from tests.conftest import DIM, DOCS_DIR

FAKE = FakeEmbedder(DIM)


def run_ingest(conn: psycopg.Connection, docs_dir: Path) -> int:
    return ingest(conn, docs_dir, FAKE, None, dim=DIM, max_tokens=512)


# --- arguments (no database) ---


def test_args_default_k_is_5_and_query_is_stripped() -> None:
    args = SearchArgs(query="  Mehrkilometer  ")
    assert (args.query, args.k) == ("Mehrkilometer", 5)


@pytest.mark.parametrize("bad", ["", "   ", "x" * 501])
def test_args_reject_bad_queries(bad: str) -> None:
    with pytest.raises(pydantic.ValidationError):
        SearchArgs(query=bad)


@pytest.mark.parametrize("k", [0, 11, -1])
def test_args_reject_bad_k(k: int) -> None:
    with pytest.raises(pydantic.ValidationError):
        SearchArgs(query="x", k=k)


# --- ingest and search against Postgres ---


def test_ingest_is_idempotent(conn: psycopg.Connection) -> None:
    first = run_ingest(conn, DOCS_DIR)
    second = run_ingest(conn, DOCS_DIR)
    assert first == second > 0


def test_editing_a_document_replaces_its_chunks(conn: psycopg.Connection, tmp_path: Path) -> None:
    doc = tmp_path / "a.de.md"
    doc.write_text("# A\n## S1\nalt eins\n## S2\nalt zwei", encoding="utf-8")
    assert run_ingest(conn, tmp_path) == 2
    doc.write_text("# A\n## S1\nneu", encoding="utf-8")
    assert run_ingest(conn, tmp_path) == 1
    rows = conn.execute("SELECT text FROM chunks").fetchall()
    assert rows == [("A – S1\nneu",)]


def test_removed_document_is_deleted(conn: psycopg.Connection, tmp_path: Path) -> None:
    (tmp_path / "a.de.md").write_text("# A\n## S\ntext a", encoding="utf-8")
    (tmp_path / "b.de.md").write_text("# B\n## S\ntext b", encoding="utf-8")
    assert run_ingest(conn, tmp_path) == 2
    (tmp_path / "b.de.md").unlink()
    assert run_ingest(conn, tmp_path) == 1
    assert conn.execute("SELECT doc_id FROM chunks").fetchall() == [("a",)]


def test_empty_docs_dir_does_not_wipe_the_database(
    conn: psycopg.Connection, tmp_path: Path
) -> None:
    run_ingest(conn, DOCS_DIR)
    before = count_chunks(conn)
    with pytest.raises(IngestError):
        run_ingest(conn, tmp_path)
    assert count_chunks(conn) == before


def test_oversize_chunk_is_rejected_before_anything_is_written(
    conn: psycopg.Connection, tmp_path: Path
) -> None:
    (tmp_path / "a.de.md").write_text("# A\n## S\nein zwei drei vier", encoding="utf-8")
    with pytest.raises(IngestError, match="truncated"):
        ingest(conn, tmp_path, FAKE, lambda text: 600, dim=DIM, max_tokens=512)
    assert count_chunks(conn) == 0


def test_search_finds_the_matching_section_first(conn: psycopg.Connection) -> None:
    run_ingest(conn, DOCS_DIR)
    hits = search_documents(SearchArgs(query="Mehrkilometer Toleranz"), FAKE, conn)
    assert (hits[0].doc_id, hits[0].section) == ("kilometerregelung", "Mehrkilometer")
    assert hits[0].language == "de"
    assert hits[0].title == "Kilometerregelung"


def test_search_respects_k_and_orders_by_score(conn: psycopg.Connection) -> None:
    run_ingest(conn, DOCS_DIR)
    hits = search_documents(SearchArgs(query="Wallbox Installation", k=3), FAKE, conn)
    assert len(hits) == 3
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0].doc_id == "e-fahrzeuge"


def test_search_on_empty_table_returns_nothing(conn: psycopg.Connection) -> None:
    assert search_documents(SearchArgs(query="irgendwas"), FAKE, conn) == []
