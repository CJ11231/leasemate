"""Polite API errors with a machine-readable `code`, so the UI can show its own (DE/EN) message."""

from fastapi import Request
from fastapi.responses import JSONResponse


class ApiError(Exception):
    """Rendered as `{"detail": <text>, "code": <code>}` with the given status and headers."""

    def __init__(
        self, status_code: int, code: str, detail: str, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail
        self.headers = headers


async def api_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ApiError)
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "code": exc.code},
        headers=exc.headers,
    )
