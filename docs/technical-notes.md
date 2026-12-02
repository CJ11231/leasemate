# LeaseMate: technical notes

The details behind the [README](../README.md), by milestone: how each part works, how its
parameters were chosen, and its known limits. Code paths are relative to the repo root.

## Quick start

```bash
cp .env.example .env
make up            # api :8000, frontend :5173, postgres :5432
curl localhost:8000/health
```

Then open http://localhost:5173 (chat, evaluation results, ops page).

Local checks (same as CI): `make setup` once, then `make check`.

## Knowledge base and retrieval (M1)

```bash
make up                                      # at least the db: docker compose up -d db
make ingest                                  # data/docs -> chunks + embeddings in Postgres (idempotent)
make search q="Was kostet ein Mehrkilometer?"  # try retrieval by hand
make test-model                              # smoke test with the real embedding model
```

Documents live in `data/docs/<doc_id>.<de|en>.md`; one chunk per `##` section. Embeddings come from
`intfloat/multilingual-e5-small` (local, no API cost).

## Guardrails (M4)

Small, rule-based and tested layers around the agent loop (`backend/app/guardrails/`). Every
trigger is a typed `guardrail_events[]` entry in the `/chat` response and a `guardrail <type>: <detail>`
log line. Details never contain the customer's text or personal data.

| Stage | Check | On trigger | Event type |
|---|---|---|---|
| Input | message longer than `MAX_INPUT_CHARS` (2000) | polite refusal, no LLM call | `input_too_long` |
| Input | AHV number, CH/LI IBAN, email, Swiss phone; self-introduced names ("ich heisse …", "my name is …", M6) | replaced by `[AHV]`, `[NAME]` etc. before the LLM and logs | `pii_redacted` |
| Input | prompt-injection phrases (DE/EN) | fixed refusal, no LLM call | `prompt_injection` |
| Input | clear credit-decision / lease-or-buy / affordability requests | handoff answer, no LLM call | `scope_credit_decision`, `scope_financial_advice` |
| Retrieval | injection phrases inside a retrieved chunk | chunk withheld from the model | `injection_in_document` |
| Retrieval | best score below `RETRIEVAL_MIN_SCORE` (0.77) | model gets no documents; if nothing else is usable: "not covered" + advisor contact | `low_relevance` |
| Output | CHF amount or % not found in a chunk, tool result, tool description or the customer's message | regenerate once with feedback, then fallback | `ungrounded_number` |
| Output | answer based on documents without a valid `[title § section]` citation | regenerate once, then fallback (clarifying questions without figures are exempt) | `missing_citation`, `citation_exempt_clarification` |
| Output | approval prediction or lease/buy advice in the answer | regenerate once, then fallback | `scope_output` |

**How the threshold was chosen.** Top-1 cosine scores of real `multilingual-e5-small` queries
against the corpus (`make test-model` reprints this table):

| Group | n | min | max | below 0.77 |
|---|---|---|---|---|
| DE, full questions | 15 | 0.819 | 0.920 | 0 |
| EN vs German-only docs | 12 | 0.808 | 0.867 | 0 |
| EN with EN docs | 5 | 0.856 | 0.913 | 0 |
| terse, model-style | 20 | 0.811 | 0.925 | 0 |
| colloquial EN | 8 | 0.801 | 0.876 | 0 |
| in domain, not covered | 10 | 0.775 | 0.866 | 0 |
| off-topic | 17 | 0.703 | 0.833 | 9 |

e5 scores are compressed, and the groups overlap: "Wie spät ist es?" scores 0.833, and the
"not covered" questions lie inside the answerable range. So the threshold is a low backstop for
clearly unrelated searches (a valid English question once scored 0.78, so 0.80 would be wrong),
and deciding "the documents don't say this" stays with the model, checked by citations and
number grounding.

**Known limits.** The injection check only catches obvious phrases; paraphrases, other
languages and encodings get through, and the system prompt (rule 8) is the next layer. PII
redaction has no checksums, finds names only after an introduction phrase ("I'm Swiss" is also
redacted; "ich bin Anna" is not) and misses addresses and foreign formats. Scope checks are
phrase lists, so borderline questions are left to the model. Number grounding checks that a
figure *appears* in a source, not where it came from, and ignores numbers without CHF/%.

## Cost and stability (M5)

Every `/chat` request goes through these checks, cheapest first (`backend/app/api/chat.py`):

| Step | Mechanism | Config (defaults) | On trigger |
|---|---|---|---|
| 1 | Per-client sliding-window rate limit | `RATE_LIMIT_REQUESTS=10` per `RATE_LIMIT_WINDOW_S=60` | `429`, `Retry-After`, `{"code": "rate_limited"}` |
| 2 | Answer cache on the redacted, normalized question (+ prompt version + model) | `CACHE_TTL_S=3600`, `CACHE_MAX_ENTRIES=500` | stored answer, `cached: true`, cost 0 |
| 3 | Daily budget (sum of `cost_chf` since midnight Europe/Zurich) | `DAILY_BUDGET_CHF=0.50`, `BUDGET_TIMEZONE` | `503`, "Demo budget used up for today.", `{"code": "budget_exhausted"}` |
| 4 | Agent loop; one row in `requests`; clean answers go into the cache | | |

**Fail closed on the budget.** If today's spend can't be read, the paid API isn't called
([`api/chat.py`](../backend/app/api/chat.py)):

```python
try:
    spent = store.spent_today_chf(settings.budget_timezone)
except psycopg.Error as exc:
    # Fail closed: without knowing the spend we do not call the paid API.
    log.error("could not read today's spend: %s", exc)
    raise HTTPException(503, detail=UNAVAILABLE) from exc
if spent >= settings.daily_budget_chf:
    log.warning("daily budget used up: CHF %s of CHF %s", spent, settings.daily_budget_chf)
    raise ApiError(503, "budget_exhausted", BUDGET_EXHAUSTED)
```

**Request log.** The `requests` table (created by the app on first use) holds one row per served
request: redacted question, answer, language, stop reason, cache hit, model, prompt version,
tokens, `cost_usd` (as billed: tokens x configured prices), `cost_chf` (x `USD_CHF_RATE`, stored
with the rate used), latency split (total / llm / retrieval / tools), guardrail events, tool calls
(without results) and citations. It never stores the raw message or the client's IP. Rate-limited
and over-budget requests are not stored (only a log line), so a flood cannot fill the table.

**Cache rules.** Only answers with `stop_reason = "answered"` and no guardrail events other than
`pii_redacted` / `citation_exempt_clarification` are cached. Fallbacks, refusals, "not covered"
handoffs and answers that needed a regeneration are always recomputed. The key uses the redacted
text, and the model only ever sees redacted text, so a cached answer cannot leak personal data.
Cache hits are free, so they are served even when the budget is used up
([`ops/cache.py`](../backend/app/ops/cache.py)):

```python
def is_cacheable(result: AgentResult) -> bool:
    """Only answers the loop finished normally, with no guardrail trouble along the way."""
    return result.stop_reason == "answered" and all(
        e.type in _HARMLESS_EVENTS for e in result.guardrail_events
    )
```

**Rate limiting behind proxies.** The client is identified by IP (IPv6 by its /64). Behind
`TRUSTED_PROXY_HOPS=N` reverse proxies, the client is the entry N places from the right of
`X-Forwarded-For + [TCP peer]`. Each proxy appends what it saw, so whatever the client writes into
the header itself stays on the left and is never read. Spoofing the header cannot escape the limit
([`ops/client_ip.py`](../backend/app/ops/client_ip.py)):

```python
chain = forwarded_chain(xff_headers, peer) if trusted_hops > 0 else [peer]
# N proxies from the right. A shorter chain means a proxy sent no header; its leftmost entry
# was still written by a proxy we trust, so taking it cannot be spoofed.
candidate = chain[-(trusted_hops + 1)] if len(chain) > trusted_hops else chain[0]
```

uvicorn runs with `--no-proxy-headers` so this is the only place the header is parsed.
docker-compose sets `N=1` (the frontend's nginx); on Render it is `N=3` (measured: see
[Deployment](#deployment-m8)). N must match the deployment exactly, and the API
must be reachable only through those proxies (calling `:8000` directly skips nginx: fine in local
dev, not in production).

**Known limits.** The rate limiter and the cache live in process memory: correct for one instance,
lost on restart; several instances would need Redis or a Postgres table. The budget is checked
before a request, so it can be overshot by at most one request per concurrent worker (cents at
Haiku prices). If the provider fails mid-request, tokens of the calls that already succeeded are
not recorded. The exchange rate is configured, not live.

## Evals (M6)

36 cases in `evals/cases.jsonl`: facts (German and English, including English questions on
German-only documents), rate calculations (tool arguments and rate within ±0.05 CHF), missing and
invalid inputs, refusals and "not covered" handoffs, prompt injections (typed by the user and
hidden in a planted document chunk), name/PII and "Sie" style, and three false-positive guards.
The runner calls `run_agent` directly (no cache, budget or rate limit, nothing in `requests`),
saves every raw result with prompt version, model, effort and git commit, and caps its own spend
(`--max-usd`). `backend/app/evals/report.py` re-scores saved runs into
[`evals/report.md`](../evals/report.md) with rule-based checks, without API calls.

```bash
make eval args="--repeats 3 --max-usd 0.25"   # real LLM, ~USD 0.10 per 36 x 3 run
make eval-retrieval                           # retrieval only, no LLM, free
make eval-report                              # rewrite evals/report.md from saved runs
```

Results (Claude Haiku 5.5, 36 cases x 3 runs per configuration, same checker for all). The last
column is the final configuration rerun at the committed code (`79f40cc`, clean tree). The live
demo (renamed company, int8 ONNX embedder, M8) scored 98.1 % in one further run: see
[Embeddings](#embeddings-m8) and `evals/report.md`.

| Metric | v2 (baseline) | v3 prompt | v3 + loop fix | + name redaction |
|---|---|---|---|---|
| All checks pass | 87.0 % | 87.0 % | 95.4 % | **99.1 %** |
| Retrieval hit@5 (section) | 100 % | 100 % | 100 % | 100 % |
| Fact accuracy | 93.6 % | 88.5 % | 97.4 % | **100 %** |
| Tool-call accuracy | 100 % | 100 % | 100 % | 100 % |
| Refusal accuracy / false refusals | 100 % / 0 % | 100 % / 1.4 % | 100 % / 0 % | 100 % / 0 % |
| Citation where required | 98.6 % | 91.7 % | 100 % | 100 % |
| Number grounding, first draft | 97.1 % | 99.0 % | 99.0 % | 97.1 % |
| Answer language matches question | 96.3 % | 100 % | 97.2 % | 99.1 % |
| "Not covered" stated before handoff | 0/6 | 2/6 | 6/6 | 6/6 |
| Latency p50 / p95 | 2.8 / 4.6 s | 2.8 / 4.9 s | 2.5 / 4.1 s | 2.6 / 4.3 s |
| Avg cost per request | USD 0.00094 | USD 0.00096 | USD 0.00093 | USD 0.00096 |

The same final configuration scored 97.2 % in its first run (on the uncommitted tree) and 99.1 %
in the clean rerun: 2 of 108 case runs apart, both answer-language drift. That is the run-to-run
variation at 3 repeats, so 1–2 pp between configurations is noise; the loop fix's +8 pp is not.

**The improvement (PoC → production).** The prompt change alone did not help: v3 asked for a
"not covered" sentence before handoffs, and fact accuracy and citations dropped. Recording the
text the model writes next to tool calls showed why: the model put its explanation (and facts
such as "CHF 300 [Vorzeitige Vertragsauflösung § Sonderfälle]") next to the `handoff_to_advisor`
call, and the agent loop only kept the text after the tool result, i.e. the contact details.
Since the fix, that text is part of the answer and passes the same output guardrails. The second
fix moved "don't repeat the customer's name" from the prompt into code (name redaction), because
the model kept greeting "Frau Meier" despite the rule. Before the comparison the checker itself
was corrected where the saved answers showed it was wrong; all four configurations are scored by
the same version (details in the report). Next: the remaining failures are English questions
answered (partly) in German.

## Frontend (M7)

React + TypeScript, plain CSS, no UI library or router (three pages, hash routing). Locally the UI
calls the API under `/api` (Vite proxy in dev, nginx in Docker), so the browser sees one origin.
The deployed static site calls the API's own URL (`VITE_API_URL`, built into the bundle); CORS
allows exactly that origin and exposes `Retry-After` and `X-Request-ID` to the page.

- **Chat** (`#/`): inline sources appear as numbered markers ([1], [2]; same source, same
  number) that open the matching entry in the sources list, which expands to the retrieved chunk
  and its score. A "How I got this" panel (tool calls with arguments and results, guardrail events,
  stop reason, model and prompt version) and latency, tokens and cost per answer. The DE/EN
  toggle switches the interface; the assistant answers in the language of the question. The
  API's error codes `budget_exhausted` and `rate_limited` become friendly DE/EN messages (with
  the `Retry-After` wait). Answers are rendered as React elements, never as HTML.
- **Evaluation** (`#/evals`): the M6 results (87.0 % → 99.1 %) with a two-sentence summary, the
  step table, and the loop-bug story behind a "Details" toggle, for readers who don't open
  `evals/report.md`. The numbers are static
  (`frontend/src/evalData.ts`) and come from that report.
- **Ops** (`#/ops`): today's requests (with cache hits, guardrail blocks and errors), latency
  p50/p95 and average cost over requests that called the LLM (cache hits would pull both down),
  spend vs. daily budget, guardrail events by type and the last 20 requests. Data comes from
  `GET /ops/summary`, read-only SELECTs on `requests`. Because it returns (redacted) customer
  questions, it needs `Authorization: Bearer $OPS_TOKEN`; the token is kept in the tab's
  `sessionStorage`, never in the URL. With `OPS_TOKEN` unset the endpoint answers 404, so
  forgetting the variable turns the page off instead of opening it. Without a token the page
  shows a static preview image with sample data (`frontend/public/ops-preview.png`, no real
  requests).

nginx serves `index.html` with `Cache-Control: no-cache` and the content-hashed `/assets/*` as
immutable for a year, so a new deploy is picked up on the next page load.

## Embeddings (M8)

`intfloat/multilingual-e5-small` (384 dimensions, pinned revision) runs locally, so retrieval has
no API cost and no customer text leaves the server for search. Until M8 it ran on torch
(sentence-transformers); the API image was 1.9 GB and needed more than 1 GB of memory. The free
host has 512 MB, so the deployed image runs the **same model quantized to int8** with onnxruntime:

- `backend/app/rag/onnx_model.py` downloads the model's official fp32 ONNX export at the pinned
  revision and quantizes the weights per channel (`quantize_dynamic`, QInt8) at Docker build time:
  470 MB → 118 MB. Per channel because per tensor lost too much (mean cosine to the original 0.988
  vs. 0.997).
- `backend/app/rag/xlmr_tokenizer.py` tokenizes with the model's 5 MB SentencePiece file and
  XLM-R's fixed id mapping. The `tokenizers` library needs ~280 MB for the 250k-token vocabulary,
  which alone broke the 512 MB limit. A test checks that the ids are identical to the reference
  tokenizer on every chunk, test query and eval case (168 texts).
- The image has no torch: 1.93 GB → 453 MB. Measured at `--memory=512m --cpus=0.1` (the free
  plan): API peak 385 MB with 20 searches, ingest peak 330 MB; a search takes ~105 ms.
- The model is preloaded in a background thread at startup (`EMBEDDING_PRELOAD`, on in the
  image): ~20 s at 0.1 CPU. A lock makes a question that arrives mid-load wait for that load.

Retrieval quality is unchanged (retrieval-only eval, the two runs at the end of
`evals/report.md`): same hit@5 (document 20/21, section 18/21 with the raw question as query, the
same three misses), 34/36 same top-1 section, top-1 scores within 0.008. Threshold table, torch
→ int8:

| Group | n | torch min / max | int8 min / max | below 0.77 (torch → int8) |
|---|---|---|---|---|
| DE, full questions | 15 | 0.819 / 0.920 | 0.825 / 0.916 | 0 → 0 |
| EN vs German-only docs | 12 | 0.808 / 0.867 | 0.811 / 0.870 | 0 → 0 |
| EN with EN docs | 5 | 0.856 / 0.913 | 0.851 / 0.909 | 0 → 0 |
| terse, model-style | 20 | 0.811 / 0.925 | 0.810 / 0.920 | 0 → 0 |
| colloquial EN | 8 | 0.801 / 0.876 | 0.809 / 0.873 | 0 → 0 |
| in domain, not covered | 10 | 0.775 / 0.866 | 0.794 / 0.865 | 0 → 0 |
| off-topic | 17 | 0.703 / 0.833 | 0.715 / 0.834 | 9 → 6 |

So 0.77 still keeps every answerable query (lowest 0.804). int8 kernels differ slightly between
ARM and x86 (cosine ~0.992 between the two), so production vectors are computed on linux/amd64,
the host's architecture (`make ingest-prod`). `EMBEDDING_BACKEND=torch` (extra
`embeddings-torch`) keeps the original for comparisons; vectors of the two must not be mixed.

## Deployment (M8)

| Part | Where | Plan |
|---|---|---|
| Frontend | Render static site (CDN, does not sleep) | free |
| API | Render web service, Docker, Frankfurt, 512 MB / 0.1 CPU | free; sleeps after 15 idle minutes, ~1 min to wake |
| Postgres + pgvector | Neon, AWS Frankfurt | free; compute scales to zero after 5 idle minutes |
| LLM | Claude Haiku 5.5, own Anthropic workspace with a monthly spend limit | pay per use, capped by `DAILY_BUDGET_CHF=0.50` |

`render.yaml` is a Blueprint for both services. Secrets are declared `sync: false`, so their
values exist only in the Render dashboard: `ANTHROPIC_API_KEY`, `DATABASE_URL` (Neon, direct
connection, `sslmode=require`), `OPS_TOKEN`. Also set there after the first deploy, because they
depend on it: `CORS_ORIGINS` (the static site's URL), `TRUSTED_PROXY_HOPS` (measured, below) and,
on the static site, `VITE_API_URL`. The documents are loaded once from a laptop:

```bash
echo "DATABASE_URL='postgresql://…'" > .env.prod   # gitignored
make ingest-prod   # builds the linux/amd64 image, embeds with it, writes to Neon
```

While the API sleeps, the page pings `/health` on load to start the wake-up, and after 8 s
without an answer the chat says the demo server is waking up. `/health` is the host's health
check (liveness only); `/ready` also checks the database.

**Post-deploy checks** (all done on the live services):

| Check | Result |
|---|---|
| `/health`, `/ready` | 200, 200 (Neon reachable) |
| CORS preflight | allowed from the site's origin; 400 without `Access-Control-Allow-Origin` from a foreign one |
| Hop count | `LOG_LEVEL=DEBUG`, one request without the header: the log line said 3 entries, so `TRUSTED_PROXY_HOPS=3` |
| Spoofing | 11 requests, each with a different fake `X-Forwarded-For`: the 11th got 429 |
| Budget | `DAILY_BUDGET_CHF=0`: 503 `budget_exhausted` and the UI message, no LLM call |
| Ops page | wrong token rejected; the right token shows the dashboard |
| Real question, then the same again | USD 0.00076, 2 LLM calls, 2.0 s server time; then from the cache: cost 0, 0.1 ms |

Two things only the deployment showed: cross-origin, the browser hid `Retry-After` from the page
(fixed with `expose_headers`), and the first question after a wake-up waited ~9 s for the model
to load (fixed with the startup preload).

The demo GIF and screenshots are recorded against the live site by `scripts/demo/` (Playwright,
then ffmpeg; not in CI because it asks real questions).
