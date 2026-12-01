import math

from app.rag.embedder import E5Embedder, FakeEmbedder


def test_e5_embedder_adds_the_right_prefixes() -> None:
    seen: list[list[str]] = []

    def encode(texts: list[str]) -> list[list[float]]:
        seen.append(texts)
        return [[0.0] for _ in texts]

    embedder = E5Embedder(encode)
    embedder.embed_passages(["a", "b"])
    embedder.embed_query("frage")
    assert seen == [["passage: a", "passage: b"], ["query: frage"]]


def test_fake_embedder_is_deterministic_unit_length_and_right_size() -> None:
    fake = FakeEmbedder()
    first = fake.embed_query("CHF pro Kilometer")
    assert first == fake.embed_query("CHF pro Kilometer")
    assert len(first) == 384
    assert math.isclose(sum(x * x for x in first), 1.0)


def test_fake_embedder_ranks_shared_words_higher() -> None:
    fake = FakeEmbedder()
    q = fake.embed_query("Mehrkilometer Toleranz")
    close = fake.embed_passages(["Mehrkilometer Toleranz kostenlos"])[0]
    far = fake.embed_passages(["Wallbox Installation Elektriker"])[0]
    assert sum(a * b for a, b in zip(q, close, strict=True)) > sum(
        a * b for a, b in zip(q, far, strict=True)
    )
