# LeaseMate

AI leasing assistant for a fictional Swiss car-leasing company (work in progress; full README comes in M8).

> Fictional company with synthetic documents. Not affiliated with any real leasing provider.

## Quick start

```bash
cp .env.example .env
make up            # api :8000, frontend :5173, postgres :5432
curl localhost:8000/health
```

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
| Input | AHV number, CH/LI IBAN, email, Swiss phone | replaced by `[AHV]` etc. before the LLM and logs | `pii_redacted` |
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
redaction has no checksums and misses names, addresses and foreign formats. Scope checks are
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
Cache hits are free, so they are served even when the budget is used up.

**Rate limiting behind proxies.** The client is identified by IP (IPv6 by its /64). Behind
`TRUSTED_PROXY_HOPS=N` reverse proxies, the client is the entry N places from the right of
`X-Forwarded-For + [TCP peer]`. Each proxy appends what it saw, so whatever the client writes into
the header itself stays on the left and is never read. Spoofing the header cannot escape the limit.
uvicorn runs with `--no-proxy-headers` so this is the only place the header is parsed.
docker-compose sets `N=1` (the frontend's nginx). N must match the deployment exactly, and the API
must be reachable only through those proxies (calling `:8000` directly skips nginx: fine in local
dev, not in production).

**Known limits.** The rate limiter and the cache live in process memory: correct for one instance,
lost on restart; several instances would need Redis or a Postgres table. The budget is checked
before a request, so it can be overshot by at most one request per concurrent worker (cents at
Haiku prices). If the provider fails mid-request, tokens of the calls that already succeeded are
not recorded. The exchange rate is configured, not live.
