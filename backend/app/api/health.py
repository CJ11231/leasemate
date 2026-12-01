from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.db import check_db

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    """Liveness: the process is up. Never touches dependencies."""
    return {"status": "ok"}


@router.get("/ready", response_model=None)
def ready() -> Any:
    """Readiness: can we serve traffic? Requires a working database connection."""
    if check_db():
        return {"status": "ready"}
    return JSONResponse(status_code=503, content={"status": "database unavailable"})
