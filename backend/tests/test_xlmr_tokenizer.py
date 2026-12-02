from app.rag.xlmr_tokenizer import BOS, EOS, PAD, UNK, XlmrTokenizer, to_model_ids


def test_ids_are_shifted_and_wrapped_in_bos_eos() -> None:
    # fairseq mapping: SentencePiece id + 1, SentencePiece <unk> (0) -> 3.
    assert to_model_ids([5, 0, 7], max_tokens=512) == [BOS, 6, UNK, 8, EOS]


def test_truncation_keeps_bos_and_eos_within_the_limit() -> None:
    ids = to_model_ids(list(range(10, 30)), max_tokens=8)
    assert len(ids) == 8
    assert ids[0] == BOS and ids[-1] == EOS
    assert ids[1:-1] == [11, 12, 13, 14, 15, 16]


def test_count_untruncated_sees_texts_that_would_be_cut() -> None:
    tok = XlmrTokenizer(lambda text: [10] * len(text.split()), max_tokens=4)
    assert len(tok.encode("a b c d e")) == 4
    assert tok.count_untruncated("a b c d e") == 7


def test_batch_is_padded_with_a_matching_mask() -> None:
    tok = XlmrTokenizer(lambda text: [10] * len(text.split()), max_tokens=512)
    ids, mask = tok.encode_batch(["a", "a b c"])
    assert ids == [[BOS, 11, EOS, PAD, PAD], [BOS, 11, 11, 11, EOS]]
    assert mask == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
