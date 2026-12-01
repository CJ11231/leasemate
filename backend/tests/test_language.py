import pytest

from app.agent.language import answer_language_instruction, detect_language


@pytest.mark.parametrize(
    "text",
    [
        # The two smoke-test questions from M3, plus typical customer questions.
        "What's my monthly rate for a CHF 45,000 car, CHF 5,000 down, CHF 18,000 residual "
        "value, 36 months, at your standard interest rate?",
        "What would my monthly rate be for a CHF 40,000 car?",
        "Can you recommend a good restaurant in Zurich?",
        "What does Restwert mean?",  # a German term inside an English question
        "How much is an extra kilometre?",
    ],
)
def test_english(text: str) -> None:
    assert detect_language(text) == "en"


@pytest.mark.parametrize(
    "text",
    [
        "Wie viel kostet ein Mehrkilometer, und bekomme ich Geld zurück, wenn ich weniger fahre?",
        "Ich verdiene 4'000 CHF im Monat – werde ich für ein Leasing bewilligt?",
        "Wie hoch ist die Rate fuer ein Auto?",  # no umlauts, as typed on many keyboards
        "Kann ich den Vertrag vorzeitig auflösen?",
        "Was kostet ein Wallbox?",
    ],
)
def test_german(text: str) -> None:
    assert detect_language(text) == "de"


@pytest.mark.parametrize("text", ["CHF 40'000?", "Leasing", "", "   ", "ok"])
def test_unclear_messages_give_none(text: str) -> None:
    assert detect_language(text) is None


def test_instruction_names_the_language() -> None:
    assert "in English" in answer_language_instruction("en")
    assert "in German" in answer_language_instruction("de")
    assert answer_language_instruction(None) == ""
