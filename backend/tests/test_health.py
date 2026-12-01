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
