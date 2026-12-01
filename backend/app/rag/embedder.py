"""Text -> vector. The rest of the app only sees the `Embedder` protocol.

We use intfloat/multilingual-e5-small (384 dims, 512-token window). e5 models were trained with
prefixes: "passage: " for documents and "query: " for questions. Leaving them out silently makes
retrieval worse, so the prefixes live here, where no caller can forget them.
"""

import hashlib
import math
import re
from collections.abc import Callable
from typing import Protocol, cast

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


class Embedder(Protocol):
    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class E5Embedder:
    """Adds the e5 prefixes and delegates the actual model call to `encode`."""

    def __init__(self, encode: Callable[[list[str]], list[list[float]]]) -> None:
        self._encode = encode

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode([PASSAGE_PREFIX + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([QUERY_PREFIX + text])[0]


def make_e5_embedder(model_name: str) -> E5Embedder:
    """Load the real model (slow, needs the `embeddings` extra)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def encode(texts: list[str]) -> list[list[float]]:
        # normalize_embeddings=True: unit vectors, so cosine similarity is a plain dot product.
        return cast(list[list[float]], model.encode(texts, normalize_embeddings=True).tolist())

    return E5Embedder(encode)


class FakeEmbedder:
    """Deterministic stand-in for tests and CI: hashed bag of words, unit length.

    Texts that share words get similar vectors, which is enough to test the database plumbing
    and ranking without downloading a model. It says nothing about real retrieval quality.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            # md5, not hash(): Python's hash() changes between runs.
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
