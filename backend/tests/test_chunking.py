from pathlib import Path

import pytest

from app.rag.chunking import chunk_markdown, load_chunks, parse_filename

DOC = """# Kilometerregelung

## Mehrkilometer
CHF 0.12 pro km.

## Leer

## Minderkilometer
CHF 0.06 pro km.
Zweite Zeile.
"""


def test_one_chunk_per_section_with_metadata() -> None:
    chunks = chunk_markdown(DOC, "kilometerregelung", "de")
    assert [c.section for c in chunks] == ["Mehrkilometer", "Minderkilometer"]
    first = chunks[0]
    assert (first.doc_id, first.language, first.title) == (
        "kilometerregelung",
        "de",
        "Kilometerregelung",
    )
    assert first.text == "Kilometerregelung – Mehrkilometer\nCHF 0.12 pro km."


def test_empty_sections_are_skipped_and_indexes_stay_consecutive() -> None:
    chunks = chunk_markdown(DOC, "k", "de")
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert chunks[1].text.endswith("CHF 0.06 pro km.\nZweite Zeile.")


def test_missing_title_is_an_error() -> None:
    with pytest.raises(ValueError, match="missing"):
        chunk_markdown("## A\ntext", "x", "de")


def test_text_before_first_section_is_an_error() -> None:
    with pytest.raises(ValueError, match="before the first"):
        chunk_markdown("# T\nlose Zeile\n## A\ntext", "x", "de")


def test_second_title_is_an_error() -> None:
    with pytest.raises(ValueError, match="more than one"):
        chunk_markdown("# T\n# U\n## A\ntext", "x", "de")


@pytest.mark.parametrize("name", ["faq.md", "faq.fr.md", "faq.de.txt", ".de.md"])
def test_bad_filenames_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="expected"):
        parse_filename(Path(name))


def test_filename_gives_doc_id_and_language() -> None:
    assert parse_filename(Path("kilometerregelung.en.md")) == ("kilometerregelung", "en")


def test_load_chunks_reads_all_files_sorted(tmp_path: Path) -> None:
    (tmp_path / "b.de.md").write_text("# B\n## S\ntext", encoding="utf-8")
    (tmp_path / "a.en.md").write_text("# A\n## S\ntext", encoding="utf-8")
    assert [(c.doc_id, c.language) for c in load_chunks(tmp_path)] == [("a", "en"), ("b", "de")]
