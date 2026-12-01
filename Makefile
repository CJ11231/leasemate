PY = backend/.venv/bin

.PHONY: setup up down lint typecheck test test-model ingest search chat audit frontend check

setup:
	python3 -m venv backend/.venv
	$(PY)/pip install --upgrade pip
	$(PY)/pip install -e "backend[dev,embeddings]"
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

# Needs Postgres (make up) and the real embedding model (downloaded on first run).
test-model:
	cd backend && .venv/bin/pytest -m model -s

# Load data/docs into Postgres (safe to run repeatedly). Runs in the api container, like production.
ingest:
	docker compose run --rm api python -m app.ingest

# Try retrieval by hand: make search q="Was kostet ein Mehrkilometer?"
search:
	docker compose run --rm api python -m app.search_cli "$(q)"

# Ask the agent with the real LLM (costs money; needs ANTHROPIC_API_KEY in .env):
# make chat q="Was kostet ein Mehrkilometer?"
chat:
	docker compose run --rm api python -m app.chat_cli "$(q)"

audit:
	cd backend && .venv/bin/pip-audit

frontend:
	cd frontend && npm run build

# Same steps as CI.
check: lint typecheck test audit frontend
