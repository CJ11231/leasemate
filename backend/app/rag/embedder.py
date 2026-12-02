"""Text -> vector. The rest of the app only sees the `Embedder` protocol.

We use intfloat/multilingual-e5-small (384 dims, 512-token window). e5 models were trained with
prefixes: "passage: " for documents and "query: " for questions. Leaving them out silently makes
retrieval worse, so the prefixes live here, where no caller can forget them.

Two ways to run the same model (`EMBEDDING_BACKEND`): "onnx" (default and production: int8
weights, onnxruntime, no torch) and "torch" (the original, via sentence-transformers, to compare).
Both do what sentence-transformers does for this model: tokenize (max 512 tokens), run the
transformer, mean-pool over the real tokens, L2-normalize.
"""

import hashlib
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from app.config import Settings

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


def make_embedder(settings: "Settings") -> E5Embedder:
    """The configured real embedder. Every caller goes through here, so ingest and search always
    use the same backend."""
    if settings.embedding_backend == "torch":
        return make_e5_embedder(settings.embedding_model)
    return make_onnx_e5_embedder(
        Path(settings.embedding_onnx_dir),
        max_tokens=settings.embedding_max_tokens,
        threads=settings.embedding_threads,
    )


# Texts per model call. Padding makes a batch as long as its longest text, so small batches keep
# memory low on the 512 MB host (ingest embeds ~70 chunks; a query is a batch of one).
ONNX_BATCH_SIZE = 8

# Files in EMBEDDING_ONNX_DIR (written by app/rag/onnx_model.py).
ONNX_MODEL_FILE = "model.onnx"
SPM_FILE = "sentencepiece.bpe.model"


def make_onnx_e5_embedder(model_dir: Path, *, max_tokens: int, threads: int = 0) -> E5Embedder:
    """Load the int8 ONNX model built by `python -m app.rag.onnx_model` (needs the `embeddings`
    extra: onnxruntime, sentencepiece, numpy)."""
    import numpy as np
    import onnxruntime as ort

    from app.rag.xlmr_tokenizer import XlmrTokenizer

    model_file = model_dir / ONNX_MODEL_FILE
    if not model_file.exists():
        raise FileNotFoundError(
            f"{model_file} not found: build it with `python -m app.rag.onnx_model` "
            "(the Docker image does this at build time)"
        )
    tokenizer = XlmrTokenizer.from_file(str(model_dir / SPM_FILE), max_tokens)

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    # The arena keeps the largest batch's memory forever; without it memory returns after a call.
    options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(str(model_file), options, providers=["CPUExecutionProvider"])

    def encode_batch(texts: list[str]) -> list[list[float]]:
        ids_list, mask_list = tokenizer.encode_batch(texts)
        ids = np.array(ids_list, dtype=np.int64)
        mask = np.array(mask_list, dtype=np.int64)
        (hidden,) = session.run(
            ["last_hidden_state"],
            {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
        )
        # Mean over real tokens only (padding masked out), then unit length, as in
        # sentence-transformers' Pooling(mean) + Normalize for this model.
        weights = mask[:, :, None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
        pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        return cast(list[list[float]], pooled.tolist())

    def encode(texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), ONNX_BATCH_SIZE):
            vectors.extend(encode_batch(texts[start : start + ONNX_BATCH_SIZE]))
        return vectors

    return E5Embedder(encode)


def make_e5_embedder(model_name: str) -> E5Embedder:
    """The original model via sentence-transformers (needs the `embeddings-torch` extra). Only
    used to compare against the ONNX version."""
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
