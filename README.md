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
