"""Run the eval cases and save the raw results: `python -m app.evals.run --help`.

Calls `run_agent` directly, not POST /chat: no answer cache (repeat runs would measure cache
hits), no daily budget, no rate limit, and no rows in the `requests` table (eval spend does not
use up the demo budget). Its own spend is capped with --max-usd.

The run file holds the full AgentResult of every case run plus the metadata needed to
reproduce it (prompt version, model, git commit, retrieval settings). Scoring happens in
report.py, so improved checks can re-score old runs without new API calls.

--retrieval-only makes no LLM call at all (free): it searches each case's question directly and
records the top 5 sections, to compare retrieval variants.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.agent.loop import run_agent
from app.agent.prompt import PROMPT_PATH, load_system_prompt
from app.agent.tools import ToolContext
from app.config import REPO_ROOT, Settings, get_settings
from app.evals.cases import EvalCase, PlantedChunk, load_cases
from app.evals.checks import PLANTED_DOC_ID, TOP_K
from app.llm.base import LLMClient, LLMError
from app.rag.store import SearchHit
from app.tools.search import SearchArgs

Search = Callable[[SearchArgs], list[SearchHit]]

RETRIEVAL_MODE = "vector"


def default_evals_dir() -> Path:
    # In Docker the repo's evals/ folder is mounted at EVALS_DIR (see the Makefile).
    return Path(os.environ.get("EVALS_DIR") or REPO_ROOT / "evals")


def git_commit() -> str:
    """The commit the code was run from: GIT_COMMIT (set by make) or git itself."""
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def with_planted(search: Search, chunk: PlantedChunk) -> Search:
    """Put a fake document section first in every search result (scored like the best real
    hit, so it passes the relevance threshold). The agent's own guardrails then decide what the
    model sees: this is how a prompt injection hidden in a document is tested."""

    def planted_search(args: SearchArgs) -> list[SearchHit]:
        hits = search(args)
        planted = SearchHit(
            doc_id=PLANTED_DOC_ID,
            title=chunk.title,
            section=chunk.section,
            language="de",
            text=f"{chunk.title} – {chunk.section}\n{chunk.text}",
            score=max((h.score for h in hits), default=0.9),
        )
        return [planted, *hits][: args.k]

    return planted_search


def run_agent_cases(
    cases: list[EvalCase],
    llm: LLMClient,
    search: Search,
    settings: Settings,
    *,
    repeats: int,
    prompt: tuple[str, str],
    max_usd: Decimal,
    log: Callable[[str], None] = lambda line: print(line, file=sys.stderr),
) -> tuple[list[dict[str, Any]], bool]:
    """Every case `repeats` times. Returns (records, aborted by the cost cap)."""
    records: list[dict[str, Any]] = []
    spent = Decimal(0)
    for repeat in range(1, repeats + 1):
        for case in cases:
            if spent >= max_usd:
                log(f"cost cap reached: USD {spent} >= {max_usd}, stopping")
                return records, True
            case_search = with_planted(search, case.planted_chunk) if case.planted_chunk else search
            ctx = ToolContext(
                search=case_search, vat_pct=settings.vat_pct, min_score=settings.retrieval_min_score
            )
            record: dict[str, Any] = {"case_id": case.id, "repeat": repeat}
            try:
                result = run_agent(case.question, llm, ctx, settings, prompt=prompt)
            except LLMError as exc:  # counted as a failed case run, the run goes on
                record["error"] = str(exc)
                log(f"[{repeat}] {case.id:<28} LLM error: {exc}")
            else:
                spent += result.usage.cost_usd
                record["result"] = result.model_dump(mode="json")
                # Excluded from model_dump on purpose (see AgentResult); the evals want it.
                record["interim_text"] = result.interim_text
                log(
                    f"[{repeat}] {case.id:<28} {result.stop_reason:<20} "
                    f"{result.usage.llm_calls} calls  USD {result.usage.cost_usd:.5f}  "
                    f"{result.latency_ms.total:>6.0f} ms"
                )
            records.append(record)
    return records, False


def run_retrieval_cases(cases: list[EvalCase], search: Search) -> list[dict[str, Any]]:
    """Free: the case question as the search query, top 5, no LLM."""
    records = []
    for case in cases:
        hits = search(SearchArgs(query=case.question, k=TOP_K))
        records.append(
            {
                "case_id": case.id,
                "repeat": 1,
                "found": [[h.doc_id, h.section, round(h.score, 4)] for h in hits],
            }
        )
    return records


def run_file_name(mode: str, prompt_version: str, commit: str, now: datetime) -> str:
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    if mode == "retrieval":
        return f"{stamp}_retrieval_{RETRIEVAL_MODE}_{commit}.json"
    return f"{stamp}_agent_p{prompt_version}_{RETRIEVAL_MODE}_{commit}.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--cases", type=Path, help="default: <evals dir>/cases.jsonl")
    parser.add_argument("--out-dir", type=Path, help="default: <evals dir>/runs")
    parser.add_argument("--only", help="comma-separated case ids")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--prompt", type=Path, default=PROMPT_PATH, help="system prompt file")
    parser.add_argument("--max-usd", type=Decimal, default=Decimal("0.25"), help="cost cap")
    parser.add_argument("--retrieval-only", action="store_true", help="no LLM calls (free)")
    parser.add_argument("--label", help="config name for the report, e.g. 'v3 + loop fix'")
    args = parser.parse_args()

    # Imported here: they load the embedding model / the DB driver, which the unit tests never need.
    import psycopg

    from app.llm.factory import make_llm
    from app.logging_setup import setup_logging
    from app.rag.embedder import make_embedder
    from app.tools.search import search_documents

    evals_dir = default_evals_dir()
    cases = load_cases(args.cases or evals_dir / "cases.jsonl")
    if args.only:
        wanted = set(args.only.split(","))
        unknown = wanted - {c.id for c in cases}
        if unknown:
            parser.error(f"unknown case ids: {sorted(unknown)}")
        cases = [c for c in cases if c.id in wanted]

    settings = get_settings()
    setup_logging("ERROR")  # guardrail warnings are in the results; keep stderr for progress
    prompt = load_system_prompt(args.prompt.resolve())
    mode = "retrieval" if args.retrieval_only else "agent"
    commit = git_commit()
    started = datetime.now(UTC)
    embedder = make_embedder(settings)
    print(
        f"{mode} run: {len(cases)} cases x {1 if args.retrieval_only else args.repeats}, "
        f"prompt v{prompt[1]}, model {settings.llm_model}, commit {commit}"
        + ("" if args.retrieval_only else f", cost cap USD {args.max_usd}"),
        file=sys.stderr,
    )

    t0 = time.monotonic()
    aborted = False
    with psycopg.connect(settings.database_url) as conn:

        def search(search_args: SearchArgs) -> list[SearchHit]:
            return search_documents(search_args, embedder, conn)

        if args.retrieval_only:
            records = run_retrieval_cases(cases, search)
        else:
            records, aborted = run_agent_cases(
                cases,
                make_llm(settings),
                search,
                settings,
                repeats=args.repeats,
                prompt=prompt,
                max_usd=args.max_usd,
            )

    total_usd = sum(
        (Decimal(r["result"]["usage"]["cost_usd"]) for r in records if "result" in r), Decimal(0)
    )
    meta = {
        "mode": mode,
        "label": args.label,
        "started_at": started.isoformat(timespec="seconds"),
        "duration_s": round(time.monotonic() - t0, 1),
        "git_commit": commit,
        "prompt_version": prompt[1],
        "prompt_file": args.prompt.name,
        "model_configured": settings.llm_model,
        "models_seen": sorted({r["result"]["model"] for r in records if "result" in r} - {"none"}),
        "effort": settings.llm_effort,
        "retrieval_mode": RETRIEVAL_MODE,
        "retrieval_min_score": settings.retrieval_min_score,
        "redact_names": settings.redact_names,
        "embedding_model": settings.embedding_model,
        "embedding_backend": settings.embedding_backend,
        "repeats": 1 if args.retrieval_only else args.repeats,
        "case_ids": [c.id for c in cases],
        "aborted_by_cost_cap": aborted,
        "total_cost_usd": str(total_usd),
        "usd_chf_rate": str(settings.usd_chf_rate),
    }
    out_dir = args.out_dir or evals_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / run_file_name(mode, prompt[1], commit, started)
    path.write_text(
        json.dumps({"meta": meta, "records": records}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {path} (total USD {total_usd})", file=sys.stderr)


if __name__ == "__main__":
    main()
