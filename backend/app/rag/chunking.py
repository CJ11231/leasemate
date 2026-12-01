"""Turn the Markdown documents in data/docs into chunks (one chunk per `##` section).

Pure functions: no database, no model. File naming: `<doc_id>.<language>.md`,
e.g. `kilometerregelung.de.md`. The first `# ` line is the document title.
"""

from dataclasses import dataclass
from pathlib import Path

LANGUAGES = {"de", "en"}


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    language: str
    title: str
    section: str
    chunk_index: int
    # What gets embedded and shown to the LLM: "<title> – <section>\n<body>".
    # The prefix keeps a section like "Gebühren" tied to the document it belongs to.
    text: str


def parse_filename(path: Path) -> tuple[str, str]:
    """`kilometerregelung.de.md` -> ("kilometerregelung", "de")."""
    doc_id, _, rest = path.name.partition(".")
    language = rest.removesuffix(".md")
    if not doc_id or language not in LANGUAGES or not rest.endswith(".md"):
        raise ValueError(f"{path.name}: expected <doc_id>.<de|en>.md")
    return doc_id, language


def chunk_markdown(markdown: str, doc_id: str, language: str) -> list[Chunk]:
    title: str | None = None
    sections: list[tuple[str, list[str]]] = []  # (heading, body lines)
    for line in markdown.splitlines():
        if line.startswith("## "):
            sections.append((line.removeprefix("## ").strip(), []))
        elif line.startswith("# "):
            if title is not None:
                raise ValueError(f"{doc_id}.{language}: more than one '# ' title")
            title = line.removeprefix("# ").strip()
        elif sections:
            sections[-1][1].append(line)
        elif line.strip():
            raise ValueError(f"{doc_id}.{language}: text before the first '## ' section")
    if title is None:
        raise ValueError(f"{doc_id}.{language}: missing '# ' title")

    chunks: list[Chunk] = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:  # a heading without content is not worth a chunk
            continue
        chunks.append(
            Chunk(
                doc_id=doc_id,
                language=language,
                title=title,
                section=heading,
                chunk_index=len(chunks),
                text=f"{title} – {heading}\n{body}",
            )
        )
    return chunks


def load_chunks(docs_dir: Path) -> list[Chunk]:
    """All chunks of all documents in `docs_dir`, in a stable order."""
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        doc_id, language = parse_filename(path)
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), doc_id, language))
    return chunks
