"""The e5 model's tokenizer (XLM-RoBERTa's), from its 5 MB SentencePiece file.

Why not the `tokenizers` library with tokenizer.json? It builds ~280 MB of lookup structures for
the 250k-token vocabulary: more than the model itself on a 512 MB host. XLM-R's tokenizer is
SentencePiece plus a fixed id mapping (from fairseq), so we apply that mapping ourselves:

- SentencePiece ids are shifted by +1, except SentencePiece's <unk> (0), which becomes 3;
- the text is wrapped in <s> (0) ... </s> (2) and truncated so the total fits `max_tokens`;
- <pad> is 1.

`tests/model/test_xlmr_tokenizer_model.py` checks that the ids are identical to the reference
tokenizer on every chunk and test query.
"""

from collections.abc import Callable

BOS, PAD, EOS, UNK = 0, 1, 2, 3
_SPM_UNK = 0
_FAIRSEQ_OFFSET = 1


def to_model_ids(spm_ids: list[int], max_tokens: int) -> list[int]:
    """SentencePiece ids -> the model's input ids, with <s>/</s> and truncation."""
    ids = [UNK if i == _SPM_UNK else i + _FAIRSEQ_OFFSET for i in spm_ids]
    return [BOS, *ids[: max_tokens - 2], EOS]


class XlmrTokenizer:
    def __init__(self, encode_pieces: Callable[[str], list[int]], max_tokens: int) -> None:
        self._encode_pieces = encode_pieces
        self.max_tokens = max_tokens

    @classmethod
    def from_file(cls, model_file: str, max_tokens: int) -> "XlmrTokenizer":
        import sentencepiece as spm

        processor = spm.SentencePieceProcessor(model_file=model_file)
        return cls(processor.encode, max_tokens)

    def encode(self, text: str) -> list[int]:
        return to_model_ids(self._encode_pieces(text), self.max_tokens)

    def count_untruncated(self, text: str) -> int:
        """Tokens the model would need, special tokens included (to find chunks that don't fit)."""
        return len(self._encode_pieces(text)) + 2

    def encode_batch(self, texts: list[str]) -> tuple[list[list[int]], list[list[int]]]:
        """(input ids, attention mask), padded to the longest text of the batch."""
        encoded = [self.encode(t) for t in texts]
        width = max(len(ids) for ids in encoded)
        ids = [e + [PAD] * (width - len(e)) for e in encoded]
        mask = [[1] * len(e) + [0] * (width - len(e)) for e in encoded]
        return ids, mask
