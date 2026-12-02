PY = backend/.venv/bin

.PHONY: setup up down lint typecheck test test-model ingest ingest-prod search chat eval eval-retrieval eval-report audit frontend check

setup:
	python3 -m venv backend/.venv
	$(PY)/pip install --upgrade pip
	$(PY)/pip install -e "backend[dev,embeddings,embeddings-build,embeddings-torch]"
	cd backend && .venv/bin/python -m app.rag.onnx_model
	cd frontend && npm ci

up:
	docker compose up --build -d

down:
	docker compose down

lint:
	cd backend && .venv/bin/ruff check . && .venv/bin/ruff format --check .

typecheck:
	cd backend && .venv/bin/mypy app tests

test:
	cd backend && .venv/bin/pytest -q

# Needs Postgres (make up), the ONNX model (make setup builds it) and the torch reference model
# (downloaded on first run). EMBEDDING_BACKEND=torch make test-model runs the same tests on torch.
test-model:
	cd backend && .venv/bin/pytest -m model -s

# Load data/docs into Postgres (safe to run repeatedly). Runs in the api container, like production.
ingest:
	docker compose run --rm api python -m app.ingest

# Load data/docs into the PRODUCTION database (Neon). DATABASE_URL comes from the gitignored
# .env.prod, never from the command line or this file. linux/amd64: the int8 model's vectors differ
# slightly between ARM and x86 kernels (cosine ~0.99), so we embed on the architecture production
# queries run on (Render is x86-64).
ingest-prod:
	@test -f .env.prod || (echo "create .env.prod with DATABASE_URL=<Neon connection string>" && exit 1)
	docker build --platform linux/amd64 -t leasemate-api:amd64 backend
	@set -a && . ./.env.prod && set +a && docker run --rm --platform linux/amd64 \
		-e DATABASE_URL -e DOCS_DIR=/srv/data/docs -v "$(CURDIR)/data:/srv/data:ro" \
		leasemate-api:amd64 python -m app.ingest

# Try retrieval by hand: make search q="Was kostet ein Mehrkilometer?"
search:
	docker compose run --rm api python -m app.search_cli "$(q)"

# Ask the agent with the real LLM (costs money; needs ANTHROPIC_API_KEY in .env):
# make chat q="Was kostet ein Mehrkilometer?"
chat:
	docker compose run --rm api python -m app.chat_cli "$(q)"

# Evals (M6). Run in the api container, like production, with the repo's evals/ folder mounted.
# The commit is passed in (the image has no .git); "-dirty" marks uncommitted changes.
GIT_COMMIT = $(shell git rev-parse --short HEAD)$(shell git diff --quiet HEAD -- || echo -dirty)
EVAL_RUN = docker compose run --rm --build -v "$(CURDIR)/evals:/srv/evals" \
	-e EVALS_DIR=/srv/evals -e GIT_COMMIT=$(GIT_COMMIT) $(EVAL_ENV) api

# Real LLM, costs money (see evals/report.md for measured costs). Options via args, e.g.
# make eval args="--repeats 3 --max-usd 0.25"   or   args="--only fact_de_mehrkilometer"
# Extra settings for the run: EVAL_ENV="-e REDACT_NAMES=false"
eval:
	$(EVAL_RUN) python -m app.evals.run $(args)

# Retrieval only: the case questions as search queries, top 5. No LLM, free.
eval-retrieval:
	$(EVAL_RUN) python -m app.evals.run --retrieval-only $(args)

# Rewrite evals/report.md from saved runs (no API calls). Defaults: the M6 comparison.
REPORT_RUNS ?= evals/runs/20261201T171136Z_agent_p2_vector_82b5c70-dirty.json \
	evals/runs/20261201T173221Z_agent_p3_vector_82b5c70-dirty.json \
	evals/runs/20261201T174604Z_agent_p3_vector_82b5c70-dirty.json \
	evals/runs/20261201T175301Z_agent_p3_vector_82b5c70-dirty.json \
	evals/runs/20261201T180512Z_agent_p3_vector_79f40cc.json \
	evals/runs/20261202T095601Z_agent_p4_vector_b8c3330.json \
	evals/runs/20261201T170554Z_retrieval_vector_82b5c70-dirty.json \
	evals/runs/20261202T093301Z_retrieval_vector_2477c55-dirty.json \
	evals/runs/20261202T093310Z_retrieval_vector_2477c55-dirty.json
REPORT_LABELS ?= v2,v3,v3 + loop fix,v3 + loop fix + name redaction,same rerun @ 79f40cc,live: v4 + ONNX
# Agent runs (1-based) that repeat the previous configuration: their delta is noise, no ✅/⚠️.
REPORT_RERUNS ?= 5
eval-report:
	cd backend && .venv/bin/python -m app.evals.report $(addprefix ../,$(REPORT_RUNS)) \
		--labels "$(REPORT_LABELS)" --reruns "$(REPORT_RERUNS)" --notes ../evals/notes.md

audit:
	cd backend && .venv/bin/pip-audit

frontend:
	cd frontend && npm run build

# Same steps as CI.
check: lint typecheck test audit frontend
