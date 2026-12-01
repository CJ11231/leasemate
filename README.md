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
