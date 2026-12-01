"""Smoke test with the REAL embedding model: `make test-model`. Needs Postgres and the model.

Not a replacement for the M6 evals; it checks that retrieval works end to end (including
German/English cross-lingual queries) and prints the score range, which the M4 threshold needs.
"""

import psycopg
import pytest

from app.config import get_settings
from app.ingest import ingest
from app.rag.embedder import make_e5_embedder
from app.rag.tokens import load_passage_token_counter
from app.tools.search import SearchArgs, search_documents
from tests.conftest import DOCS_DIR

pytestmark = pytest.mark.model

# (query, doc_id that must be in the top 5)
CASES = [
    ("Wie viel kostet ein zusätzlicher Kilometer?", "kilometerregelung"),
    ("What do I pay for each extra kilometre?", "kilometerregelung"),
    ("Welche Versicherung ist Pflicht?", "allgemeine-leasingbedingungen"),
    ("Which insurance do I need during the lease?", "allgemeine-leasingbedingungen"),
    ("Was kostet eine Wallbox?", "e-fahrzeuge"),
    (
        "Wie wird die Abrechnung bei vorzeitiger Kündigung berechnet?",
        "vorzeitige-vertragsaufloesung",
    ),
    ("Was kostet ein Felgenschaden bei der Rückgabe?", "fahrzeugrueckgabe-schadenkatalog"),
    (
        "Wie hoch ist die Monatsrate bei 50000 Franken Preis und 20000 Restwert?",
        "restwert-anzahlung",
    ),
    ("Wie lange speichert ihr meine Chat-Daten?", "datenschutzhinweis"),
]


def test_real_model_retrieval_hit_at_5(
    conn: psycopg.Connection, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = get_settings()
    embedder = make_e5_embedder(settings.embedding_model)
    counter = load_passage_token_counter(settings.embedding_model)
    ingest(
        conn,
        DOCS_DIR,
        embedder,
        counter,
        dim=settings.embedding_dim,
        max_tokens=settings.embedding_max_tokens,
    )

    misses: list[str] = []
    top_scores: list[float] = []
    for query, expected in CASES:
        hits = search_documents(SearchArgs(query=query, k=5), embedder, conn)
        top_scores.append(hits[0].score)
        if expected not in {h.doc_id for h in hits}:
            misses.append(query)
        with capsys.disabled():
            print(f"{hits[0].score:.3f} {hits[0].doc_id} § {hits[0].section} <- {query}")

    off_topic = search_documents(
        SearchArgs(query="Wie wird das Wetter morgen in Zürich?"), embedder, conn
    )
    with capsys.disabled():
        print(
            f"on-topic top-1 scores: {min(top_scores):.3f}..{max(top_scores):.3f}; "
            f"off-topic top-1 score: {off_topic[0].score:.3f}"
        )
    assert not misses, f"hit@5 misses: {misses}"
