PY = backend/.venv/bin

.PHONY: setup up down lint typecheck test audit frontend check

setup:
	python3 -m venv backend/.venv
	$(PY)/pip install --upgrade pip
	$(PY)/pip install -e "backend[dev]"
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

audit:
	cd backend && .venv/bin/pip-audit

frontend:
	cd frontend && npm run build

# Same steps as CI.
check: lint typecheck test audit frontend
