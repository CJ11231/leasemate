"""Checks on the real documents in data/docs."""

from collections import Counter
from collections.abc import Callable

import pytest

from app.config import get_settings
from app.rag.chunking import load_chunks
from app.rag.tokens import find_oversize, load_passage_token_counter
from tests.conftest import DOCS_DIR, skip_or_fail

GERMAN_DOCS = {
    "allgemeine-leasingbedingungen",
    "kilometerregelung",
    "vorzeitige-vertragsaufloesung",
    "fahrzeugrueckgabe-schadenkatalog",
    "restwert-anzahlung",
    "e-fahrzeuge",
    "faq",
    "datenschutzhinweis",
}
ENGLISH_DOCS = {"allgemeine-leasingbedingungen", "kilometerregelung"}


def test_expected_documents_exist() -> None:
    files = {p.name for p in DOCS_DIR.glob("*.md")}
    assert files == {f"{d}.de.md" for d in GERMAN_DOCS} | {f"{d}.en.md" for d in ENGLISH_DOCS}


def test_every_document_has_sections_with_a_title() -> None:
    chunks = load_chunks(DOCS_DIR)
    per_doc = Counter((c.doc_id, c.language) for c in chunks)
    assert len(per_doc) == len(GERMAN_DOCS) + len(ENGLISH_DOCS)
    assert all(n >= 3 for n in per_doc.values())
    assert all(c.title for c in chunks)


def test_english_versions_have_the_same_structure_as_german() -> None:
    chunks = load_chunks(DOCS_DIR)
    for doc_id in ENGLISH_DOCS:
        de = [c for c in chunks if c.doc_id == doc_id and c.language == "de"]
        en = [c for c in chunks if c.doc_id == doc_id and c.language == "en"]
        assert len(de) == len(en)


@pytest.fixture(scope="module")
def count_tokens() -> Callable[[str], int]:
    try:
        return load_passage_token_counter(get_settings().embedding_model)
    except Exception as exc:  # no network and no cached tokenizer
        skip_or_fail(f"tokenizer not available: {exc}")
        raise


def test_no_chunk_exceeds_the_model_window(count_tokens: Callable[[str], int]) -> None:
    limit = get_settings().embedding_max_tokens
    too_long = find_oversize(load_chunks(DOCS_DIR), count_tokens, limit)
    assert not too_long, [(c.doc_id, c.section, n) for c, n in too_long]
