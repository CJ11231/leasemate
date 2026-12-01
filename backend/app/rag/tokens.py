"""Token counting with the embedding model's real tokenizer (no torch needed).

The model silently ignores everything beyond its 512-token window, so we check chunk sizes
instead of hoping they fit.
"""

from collections.abc import Callable

from app.rag.chunking import Chunk
from app.rag.embedder import PASSAGE_PREFIX


def load_passage_token_counter(model_name: str) -> Callable[[str], int]:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_pretrained(model_name)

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
