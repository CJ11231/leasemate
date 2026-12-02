import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_is_ok_without_database() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_200_when_db_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.api.health.check_db", lambda: True)
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_ready_503_when_db_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.api.health.check_db", lambda: False)
    response = client.get("/ready")
    assert response.status_code == 503


def test_request_id_is_generated_and_echoed() -> None:
    generated = client.get("/health").headers["X-Request-ID"]
    assert len(generated) == 32
    echoed = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert echoed.headers["X-Request-ID"] == "abc-123"


def test_cross_origin_responses_expose_retry_after_and_request_id() -> None:
    # The deployed frontend calls the API from another origin; without this the browser hides
    # Retry-After and the rate-limit message cannot say how long to wait.
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    header = response.headers["Access-Control-Expose-Headers"]
    exposed = {h.strip().lower() for h in header.split(",")}
    assert {"retry-after", "x-request-id"} <= exposed
    foreign = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "Access-Control-Allow-Origin" not in foreign.headers
