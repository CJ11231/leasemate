"""Token counting with the embedding model's real tokenizer (no torch needed).

The model silently ignores everything beyond its 512-token window, so we check chunk sizes
instead of hoping they fit.
"""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from app.rag.chunking import Chunk
from app.rag.embedder import PASSAGE_PREFIX, SPM_FILE

if TYPE_CHECKING:
    from app.config import Settings


def load_passage_token_counter(source: str, max_tokens: int = 512) -> Callable[[str], int]:
    """`source`: the ONNX model's SentencePiece file (offline, light) or a Hub model name (the
    reference tokenizer via `tokenizers`; CI uses this)."""
    if source.endswith(".model"):
        from app.rag.xlmr_tokenizer import XlmrTokenizer

        xlmr = XlmrTokenizer.from_file(source, max_tokens)

        def count_spm(text: str) -> int:
            return xlmr.count_untruncated(PASSAGE_PREFIX + text)

        return count_spm

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_pretrained(source)

    def count(text: str) -> int:
        # Count what the model really sees: prefix and special tokens (<s>, </s>) included.
        return len(tokenizer.encode(PASSAGE_PREFIX + text).ids)

    return count


def find_oversize(
    chunks: list[Chunk], count_tokens: Callable[[str], int], limit: int
) -> list[tuple[Chunk, int]]:
    """Chunks that would be truncated by the model, with their token counts."""
    sizes = [(chunk, count_tokens(chunk.text)) for chunk in chunks]
    return [(chunk, n) for chunk, n in sizes if n > limit]


def tokenizer_source(settings: "Settings") -> str:
    """The configured model's tokenizer: the local SentencePiece file for ONNX (works offline)."""
    if settings.embedding_backend == "onnx":
        return str(Path(settings.embedding_onnx_dir) / SPM_FILE)
    return settings.embedding_model
