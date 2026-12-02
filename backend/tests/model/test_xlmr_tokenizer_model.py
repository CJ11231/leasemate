"""Our SentencePiece-based tokenizer gives the reference tokenizer's ids: `make test-model`.

Needs the ONNX model directory (`python -m app.rag.onnx_model`) and downloads the reference
tokenizer.json from the Hub.
"""

from pathlib import Path

import pytest

from app.config import get_settings
from app.evals.cases import load_cases
from app.rag.chunking import load_chunks
from app.rag.embedder import PASSAGE_PREFIX, QUERY_PREFIX, SPM_FILE
from app.rag.xlmr_tokenizer import XlmrTokenizer
from tests.conftest import DOCS_DIR
from tests.model.test_relevance_threshold_model import ANSWERABLE, NOT_COVERED, OFF_TOPIC

pytestmark = pytest.mark.model

EVAL_CASES = Path(__file__).resolve().parents[3] / "evals" / "cases.jsonl"


def test_ids_match_the_reference_tokenizer() -> None:
    from tokenizers import Tokenizer

    settings = get_settings()
    ours = XlmrTokenizer.from_file(
        str(Path(settings.embedding_onnx_dir) / SPM_FILE), settings.embedding_max_tokens
    )
    reference = Tokenizer.from_pretrained(settings.embedding_model)
    reference.enable_truncation(max_length=settings.embedding_max_tokens)

    queries = [q for group in ANSWERABLE.values() for q in group] + NOT_COVERED + OFF_TOPIC
    queries += [c.question for c in load_cases(EVAL_CASES)]
    queries += ["Ünïcødé – 🚗 CHF 1'234.50 «Test» ½ ﬁ"]
    texts = [PASSAGE_PREFIX + c.text for c in load_chunks(DOCS_DIR)]
    texts += [QUERY_PREFIX + q for q in queries]
    texts += [PASSAGE_PREFIX + "Kilometer " * 1000]  # truncated

    different = [t[:60] for t in texts if ours.encode(t) != reference.encode(t).ids]
    assert not different, f"{len(different)} of {len(texts)} texts differ: {different[:5]}"
