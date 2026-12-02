# LeaseMate

A bilingual (German/English) AI assistant for a fictional Swiss car-leasing company. It answers
questions from the company's contract documents with citations, works out monthly rates with a
tested calculator instead of letting the model do arithmetic, and passes anything involving
credit decisions or financial advice to a human advisor. It runs as a small production-style
service: guardrails before and after the model, a daily spend cap, rate limiting, an answer
cache, a request log with cost per answer, an ops dashboard and an evaluation suite that found
and measured a real bug.

**Live demo: https://leasemate-cp9m.onrender.com** (free hosting: after 15 idle minutes the first
request takes about a minute to wake the server)

![Demo: a rate calculation with its tool call, a fact question with its source, the evaluation and ops pages](docs/img/demo.gif)

> Fictional company (Brunnwald Auto Leasing AG) with synthetic documents. Not affiliated with any
> real leasing provider. Contact details use the reserved `.example` domain.

| Chat with "How I got this" open | Evaluation | Ops (public preview) |
|---|---|---|
| [![Chat](docs/img/chat.png)](docs/img/chat.png) | [![Evaluation](docs/img/evals.png)](docs/img/evals.png) | [![Ops](docs/img/ops.png)](docs/img/ops.png) |

**Stack:** Python 3.13, FastAPI, Anthropic SDK (Claude Haiku 5.5), Postgres + pgvector,
`multilingual-e5-small` (int8 ONNX, local), React + TypeScript, Docker, GitHub Actions, Render +
Neon. No agent framework: the backend's dependencies are FastAPI, uvicorn, pydantic-settings,
psycopg and the Anthropic SDK, plus onnxruntime, sentencepiece and numpy for embeddings.

## Architecture

```mermaid
flowchart TB
    user(["Browser"]) --> site["Static site<br/>React + TypeScript"]
    user -- "POST /chat" --> rl
    ops(["Ops page"]) -- "GET /ops/summary<br/>Bearer token" --> api
    llm["Claude Haiku 5.5"]

    subgraph api["FastAPI (Docker, 512 MB)"]
        direction TB
        rl["Rate limit"] --> cache["Answer cache"] --> budget["Daily budget"] --> gin["Input guardrails<br/>length, PII, injection, scope"]
        gin --> loop["Agent loop<br/>max 5 LLM calls, 45 s"]
        loop --> gout["Output guardrails<br/>number grounding, citations, scope"]
        loop <--> tools["Tools<br/>search_documents<br/>calculate_leasing_rate<br/>handoff_to_advisor"]
    end

    llm <--> loop
    tools --> emb["e5-small int8<br/>local embeddings"]
    tools <--> db[("Postgres + pgvector<br/>chunks, requests")]
    gout --> log["Request log<br/>tokens, cost, latency, events"]
    log --> db
```

The model only decides *what* to do: which documents to search, which tool to call with which
arguments, how to phrase the answer. Retrieval, arithmetic, the checks on its output and every
decision about money and access happen in plain, tested Python around it.

## Secure, stable, cost-efficient

### Secure

**Nothing the model says goes out unchecked.** Every CHF amount and percentage in a draft must
appear in a retrieved chunk, a tool result or the customer's own message; otherwise the draft is
regenerated once with feedback, then replaced by a safe fallback
([`guardrails/grounding.py`](backend/app/guardrails/grounding.py)):

```python
def ungrounded(answer: str, sources: list[str]) -> list[Figure]:
    """The CHF amounts and percentages in the answer that appear in none of the sources."""
    known: set[Decimal] = set()
    for source in sources:
        known |= numbers_in(source)
    return [f for f in extract_figures(answer) if f.value not in known]
```

Document-based answers also need a valid `[title § section]` citation, and approval predictions
or lease-or-buy advice are blocked on the way out as well as on the way in.

**Personal data never reaches the model or the logs.** AHV numbers, IBANs, emails, phone numbers
and self-introduced names ("my name is …") are replaced with `[AHV]`, `[NAME]` etc. before the
LLM call. The cache key and the request log use the redacted text; the client's IP is never
stored.

**Prompt injection is handled in layers:** obvious phrases in the question get a fixed refusal
without an LLM call, retrieved chunks containing them are withheld from the model, and the system
prompt treats documents as data, not instructions.

**The rate limit can't be bypassed with a forged `X-Forwarded-For`.** Each proxy appends what it
saw, so the client is the entry exactly N places from the right; whatever a client writes into
the header stays on the left and is never read ([`ops/client_ip.py`](backend/app/ops/client_ip.py)):

```python
chain = forwarded_chain(xff_headers, peer) if trusted_hops > 0 else [peer]
candidate = chain[-(trusted_hops + 1)] if len(chain) > trusted_hops else chain[0]
```

N was measured on the live host (3) from a log line that counts entries without recording
addresses, then verified: 11 requests with 11 different fake headers, and the 11th got a 429.

Also: secrets only in the host's dashboard (`sync: false` in [`render.yaml`](render.yaml)), a
separate production API key in its own workspace with a spend limit, non-root containers, CORS
for exactly one origin, `pip-audit` in CI, a token-protected ops endpoint that returns 404 when
the token is unset, and a full-history secret scan (gitleaks, no findings).

### Stable

**It fails closed when it can't check the budget.** If today's spend can't be read, the paid API
isn't called ([`api/chat.py`](backend/app/api/chat.py)):

```python
try:
    spent = store.spent_today_chf(settings.budget_timezone)
except psycopg.Error as exc:
    # Fail closed: without knowing the spend we do not call the paid API.
    raise HTTPException(503, detail=UNAVAILABLE) from exc
if spent >= settings.daily_budget_chf:
    raise ApiError(503, "budget_exhausted", BUDGET_EXHAUSTED)
```

**Every request is bounded:** at most 5 LLM calls, 50,000 tokens and 45 s per question; the SDK
retries with backoff on connection errors, 429 and 5xx, never on other 4xx; a blocked draft is
regenerated at most once. When a limit
hits, the customer gets a bilingual fallback with the advisor contact, never a stack trace.

**Built for a small, sleepy host.** `/health` (liveness) is separate from `/ready` (also checks
the database, which scales to zero). The embedding model loads in a background thread at startup,
behind a lock, so the first question doesn't wait for it and two loads can't double memory on
512 MB. The page pings the API on load to start the wake-up and says so if it takes long.

**Tested without the network:** 486 tests run in CI with a `FakeLLM` and a fake embedder (no API
key, no model download); ruff, mypy (strict), `pip-audit`, the frontend build and both Docker
images run on every push.

### Cost-efficient

**Checks run cheapest first**, so a flood or a repeated question costs nothing: rate limit →
answer cache → daily budget → input guardrails → model. Cache hits are free and are served even
when the budget is used up. Only clean answers are cached
([`ops/cache.py`](backend/app/ops/cache.py)):

```python
def is_cacheable(result: AgentResult) -> bool:
    """Only answers the loop finished normally, with no guardrail trouble along the way."""
    return result.stop_reason == "answered" and all(
        e.type in _HARMLESS_EVENTS for e in result.guardrail_events
    )
```

**Every answer knows its price.** Tokens × configured prices (checked against the official price
list) are stored per request in USD and CHF with the exchange rate used, shown under each answer
and summed on the ops page against `DAILY_BUDGET_CHF=0.50`. An average answer costs about
USD 0.001 (Haiku 5.5, low effort, ~2 LLM calls); a full 108-question eval run costs USD 0.10.

**Clear refusals don't reach the model at all:** injections, credit decisions and over-long
messages are answered by rules. Embeddings run locally (no per-query cost), and the whole
deployment runs on free tiers.

## Evaluation: 87.0 % → 99.1 %

36 test cases × 3 runs per configuration against the real model, scored by rule-based checks:
facts, citations, tool calls and arguments, refusals and handoffs, number grounding, answer
language, formal "Sie" style. Cases include English questions on German-only documents, missing
inputs, a prompt injection hidden in a document, and false-positive guards. Every raw result is
saved with prompt version, model and git commit, and all configurations are rescored by the same
checker ([`evals/report.md`](evals/report.md)).

| Step | Change | All checks pass | Run cost |
|---|---|---|---|
| 1 | Prompt v2 (baseline) | 87.0 % | USD 0.096 |
| 2 | Prompt v3: say "not covered" before a handoff, no names, always "Sie" | 87.0 % | USD 0.098 |
| 3 | **Loop fix:** text written next to `handoff_to_advisor` becomes part of the answer | 95.4 % | USD 0.095 |
| 4 | + name redaction in code (names removed before the LLM call) | 97.2 % | USD 0.097 |
| 4′ | Step 4 rerun at the clean commit | **99.1 %** | USD 0.098 |
| 5 | Live configuration: renamed company (prompt v4) + int8 ONNX embeddings | 98.1 % | USD 0.101 |

| Metric | Step 1 | Step 4′ | Live (5) |
|---|---|---|---|
| Fact accuracy | 93.6 % | 100 % | 100 % |
| Citation where required | 98.6 % | 100 % | 100 % |
| "Not covered" stated before a handoff | 0 / 6 | 6 / 6 | 6 / 6 |
| Refusal accuracy / tool-call accuracy | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % |
| Retrieval hit@5 (section) | 100 % | 100 % | 100 % |
| Answer language matches the question | 96.3 % | 99.1 % | 99.1 % |
| Latency p50 / p95 | 2.8 / 4.6 s | 2.6 / 4.3 s | 2.9 / 4.6 s |
| Avg cost per request | USD 0.00094 | USD 0.00096 | USD 0.00099 |

**The finding was a bug, not a prompt.** Prompt v3 asked the model to say a topic isn't covered
before handing over to an advisor; the score didn't move and fact accuracy dropped five points.
A small diagnostic run (USD 0.017) recorded the text the model writes *alongside* a tool call: in
all 12 runs the real explanation, sometimes with a cited fact, sat next to the
`handoff_to_advisor` call. The agent loop kept only the final turn's text, and in 10 of the 12
that was just the contact details. Keeping that text (through the same output guardrails) brought +8.3 points, a
change no prompt could have made.

Steps 4 and 4′ are the same configuration; their 2-run difference is the run-to-run noise at
3 repeats, so differences of 1–2 points (including step 5) aren't improvements or regressions.

## Design decisions

- **No LangChain or agent framework.** The loop is one file ([`agent/loop.py`](backend/app/agent/loop.py))
  with the Anthropic SDK's tool use. The guardrails need to sit *between* the steps (check the
  draft, regenerate once with feedback, keep text written next to tool calls), and the loop bug
  above was found because every step was visible and testable. A framework would have hidden
  exactly that step.
- **pgvector instead of a vector database.** 43 chunks and a request log fit one Postgres with an
  HNSW index; one database to run, back up and secure, with SQL for the ops page.
- **Local embeddings.** `multilingual-e5-small` handles German and English and costs nothing per
  query, and questions aren't sent anywhere for search. For the 512 MB host it runs as int8 ONNX
  with a SentencePiece tokenizer; retrieval results matched torch (same hits, top-1 scores within
  0.008) and the image shrank from 1.9 GB to 453 MB.
- **The model never does arithmetic.** `calculate_leasing_rate` computes the rate in `Decimal`
  with validated inputs and Swiss VAT; the model only extracts the arguments, which the
  "How I got this" panel shows. Wrong arguments are caught by the eval (tool-call accuracy), wrong
  figures by number grounding.
- **Guardrails cheapest first.** Rules that need no model call run before it (and can answer
  alone), checks that need the draft run after it; a blocked draft is regenerated once, then a
  fixed fallback. Each trigger is a typed `guardrail_events[]` entry, so the UI, the logs, the ops
  page and the eval all see the same thing.
- **No hybrid search, because the data said so.** Section-level hit@5 in the agent runs is
  100 %; full-text search would add a second index and a ranking step without a measurable gain.
  Searching with the customer's raw question misses 3 of 21 sections, but the agent writes its own
  search queries, and with those it found the right section every time.
- **A low relevance threshold (0.77), chosen from measured scores.** e5 scores are compressed
  and answerable questions overlap with off-topic ones, so the threshold only catches clearly
  unrelated searches; "the documents don't say this" is left to the model and checked by
  citations ([details](docs/technical-notes.md#guardrails-m4)).

## How I'd run this in production at a company

- **Keyless access to the model.** Replace the static API key with Anthropic's
  [Workload Identity Federation](https://platform.claude.com/docs/en/manage-claude/workload-identity-federation):
  the service presents a short-lived token from the company's identity provider (Kubernetes, AWS,
  Entra ID, …) and gets a short-lived Anthropic token for a named service account in one
  workspace. Nothing to rotate or leak, and every call is attributable.
- **SSO for internal pages.** The ops page and the request log sit behind the company's SSO
  (OIDC) with roles, instead of a shared bearer token; access to stored questions is audited.
- **Data residency and governance.** Decide with legal and data protection which data may leave
  Switzerland. The direct Claude API currently offers inference in the US or globally
  ([data residency](https://platform.claude.com/docs/en/manage-claude/data-residency)), so a
  Swiss/EU requirement means using Claude through a cloud provider's regional endpoint and
  confirming model availability there, plus a zero-data-retention agreement. Keep embeddings,
  the database and the logs in Switzerland; redact before anything leaves; set retention periods
  for the request log; version prompts and model IDs and pin them per release.
- **Monitoring and alerting.** Ship the structured logs and the per-request metrics (latency,
  cost, guardrail events, fallbacks, errors) to the company's observability stack; alert on spend
  rate, error and fallback rate, p95 latency and unusual guardrail spikes; a nightly eval run on
  a fixed sample catches drift after model or document changes.
- **Human review of edge cases.** Fallbacks, handoffs, `low_relevance` and blocked drafts go into
  a review queue; reviewed cases become new eval cases, and recurring "not covered" topics go back
  to the document owners. Handoffs create a ticket for an advisor instead of only showing an
  address.
- **Rollout.** Internal pilot with advisors first (they see answers and sources and flag
  problems), then a small share of customer traffic behind a feature flag with the eval as a
  release gate (no merge below the current score), then wider. Each document update re-runs
  ingest and the eval before it goes live; shared state (rate limits, cache) moves to Redis or
  Postgres once there is more than one instance.

## Known limitations and next steps

1. **Language drift.** The most common remaining failure: an English question about a
   German-only document is sometimes answered partly in German (1 of 108 runs in the last two
   evals). Next step: detect the answer language and regenerate, like the other output checks.
2. **No conversation memory.** Each question stands alone; follow-ups like "and for 36 months?"
   don't work yet.
3. **Rule-based guardrails have gaps.** Injection detection catches obvious phrases only, PII
   redaction misses addresses and foreign formats, and number grounding checks that a figure
   appears in a source, not that it was used correctly. The prompt and the output checks are the
   next layers, not a guarantee.
4. **Single instance.** The rate limiter and the cache live in process memory and reset on
   restart; the budget can be overshot by at most one request per concurrent worker.
5. **Cold starts on the free tier.** About a minute after 15 idle minutes, plus ~20 s for the
   embedding model.
6. **No prompt caching yet.** The system prompt and tool definitions are below Haiku's minimum
   cacheable length, so every answer pays the full input price (5,000–6,500 tokens over its
   ~2 calls).
7. **Rule-based scoring.** The eval checks facts by patterns; an LLM-as-judge for answer quality
   and streaming answers are the stretch goals.

## Running it locally

```bash
cp .env.example .env      # add ANTHROPIC_API_KEY for real answers
make setup                # Python venv, frontend deps, builds the int8 model
make up && make ingest    # api :8000, frontend :5173, postgres :5432; load the documents
make check                # what CI runs: ruff, mypy, pytest, pip-audit, frontend build
```

Then open http://localhost:5173. Evals: `make eval args="--repeats 3 --max-usd 0.25"` (real
model, about USD 0.10), `make eval-retrieval` (free), `make eval-report`.

More detail on each part (retrieval and threshold, every guardrail, the cost and stability
mechanisms, the eval cases, embeddings and deployment) is in
[`docs/technical-notes.md`](docs/technical-notes.md); the original brief is [`SPEC.md`](SPEC.md).

## Disclaimer

Brunnwald Auto Leasing AG is a fictional company; the name was checked against the Swiss
commercial register (no match). All documents, rates and conditions are synthetic and written for
this demo. Contact details use the reserved `.example` domain. Answers are not offers or advice.
