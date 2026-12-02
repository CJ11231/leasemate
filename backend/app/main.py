import logging
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat, health, ops
from app.api.errors import ApiError, api_error_handler
from app.config import get_settings
from app.logging_setup import request_id_var, setup_logging

settings = get_settings()
setup_logging(settings.log_level)
log = logging.getLogger("leasemate")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # In a thread, so the server accepts requests (health checks, the page's wake-up ping)
    # while the model loads.
    if settings.embedding_preload:
        threading.Thread(target=chat.preload_embedder, name="embedder-preload", daemon=True).start()
    yield


app = FastAPI(title="LeaseMate API", lifespan=lifespan)
app.add_exception_handler(ApiError, api_error_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    # Cross-origin, browsers hide all but a few response headers from JavaScript. The chat UI
    # reads Retry-After to say how long to wait, and X-Request-ID helps when reporting a problem.
    expose_headers=["Retry-After", "X-Request-ID"],
)
app.include_router(health.router)
app.include_router(chat.router)
app.include_router(ops.router)


@app.middleware("http")
async def request_id_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give every request an id: reuse the caller's X-Request-ID or make one, log it, echo it."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request_id_var.set(request_id)
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    log.info("%s %s -> %s", request.method, request.url.path, response.status_code)
    return response
