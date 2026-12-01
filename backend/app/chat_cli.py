"""Ask the agent one question by hand: `python -m app.chat_cli "Was kostet ein Mehrkilometer?"`.

Uses the real LLM provider from config (costs money) and prints the structured result as JSON.
"""

import argparse

import psycopg

from app.agent.loop import run_agent
from app.agent.tools import ToolContext
from app.config import get_settings
from app.llm.factory import make_llm
from app.logging_setup import setup_logging
from app.rag.embedder import make_e5_embedder
from app.rag.store import SearchHit
from app.tools.search import SearchArgs, search_documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    args = parser.parse_args()
    if not args.question.strip():  # /chat rejects this with a 422; don't spend an API call on it
        parser.error("question must not be empty")

    settings = get_settings()
    setup_logging("WARNING")  # keep stdout for the JSON result
    llm = make_llm(settings)
    embedder = make_e5_embedder(settings.embedding_model)
    with psycopg.connect(settings.database_url) as conn:

        def search(search_args: SearchArgs) -> list[SearchHit]:
            return search_documents(search_args, embedder, conn)

        ctx = ToolContext(
            search=search, vat_pct=settings.vat_pct, min_score=settings.retrieval_min_score
        )
        result = run_agent(args.question, llm, ctx, settings)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
