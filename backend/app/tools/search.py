"""The `search_documents` tool. M3 hands this to the LLM; for now it is a plain function."""

from typing import Annotated

import psycopg
from pydantic import BaseModel, Field, StringConstraints

from app.rag.embedder import Embedder
from app.rag.store import SearchHit, search_chunks


class SearchArgs(BaseModel):
    """Validated tool arguments: whatever the LLM sends must pass this before we touch the DB."""

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    k: int = Field(default=5, ge=1, le=10)


def search_documents(
    args: SearchArgs, embedder: Embedder, conn: psycopg.Connection
) -> list[SearchHit]:
    return search_chunks(conn, embedder.embed_query(args.query), args.k)
