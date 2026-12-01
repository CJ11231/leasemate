"""Try retrieval by hand: `python -m app.search_cli "Wie viel kostet ein Mehrkilometer?"`."""

import argparse

import psycopg

from app.config import get_settings
from app.rag.embedder import make_e5_embedder
from app.tools.search import SearchArgs, search_documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    settings = get_settings()
    embedder = make_e5_embedder(settings.embedding_model)
    with psycopg.connect(settings.database_url) as conn:
        hits = search_documents(SearchArgs(query=args.query, k=args.k), embedder, conn)
    for hit in hits:
        snippet = hit.text.split("\n", 1)[1][:110].replace("\n", " ")
        print(f"{hit.score:.3f}  {hit.doc_id}.{hit.language} § {hit.section}\n       {snippet}…")


if __name__ == "__main__":
    main()
