import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.api import chat
from app.config import get_settings
from app.main import app
from app.rag.embedder import FakeEmbedder


@pytest.fixture(autouse=True)
def fresh_embedder() -> object:
    chat._load_embedder.cache_clear()
    yield
    chat._load_embedder.cache_clear()


def test_concurrent_first_use_loads_the_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    loads = []

    def slow_load(_: object) -> FakeEmbedder:
        loads.append(1)
        time.sleep(0.2)  # the startup thread is mid-load when the first question arrives
        return FakeEmbedder()

    monkeypatch.setattr(chat, "make_embedder", slow_load)
    threads = [threading.Thread(target=chat._embedder) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert loads == [1]


def test_startup_preloads_only_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = threading.Event()

    def load(_: object) -> FakeEmbedder:
        loaded.set()
        return FakeEmbedder()

    monkeypatch.setattr(chat, "make_embedder", load)
    with TestClient(app):
        assert not loaded.wait(0.2)  # off by default (tests, CLIs)

    monkeypatch.setattr(get_settings(), "embedding_preload", True)
    with TestClient(app):
        assert loaded.wait(5)


def test_a_failed_preload_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(_: object) -> FakeEmbedder:
        raise OSError("model file missing")

    monkeypatch.setattr(chat, "make_embedder", broken)
    chat.preload_embedder()  # logs, returns
