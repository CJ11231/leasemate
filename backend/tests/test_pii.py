import pytest

from app.guardrails.pii import redact


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # AHV: dotted, spaced, plain
        ("AHV 756.1234.5678.97 bitte", "AHV [AHV] bitte"),
        ("756 1234 5678 97", "[AHV]"),
        ("7561234567897", "[AHV]"),
        # CH/LI IBAN: grouped, ungrouped, lower case
        ("IBAN CH93 0076 2011 6238 5295 7.", "IBAN [IBAN]."),
        ("CH9300762011623852957", "[IBAN]"),
        ("ch93 0076 2011 6238 5295 7", "[IBAN]"),
        ("LI21 0881 0000 2324 013A A", "[IBAN]"),
        # email
        ("Mail: anna.muster+lease@example.ch!", "Mail: [EMAIL]!"),
        # Swiss phone numbers
        ("+41 44 555 01 23", "[PHONE]"),
        ("0041 44 555 01 23", "[PHONE]"),
        ("044 555 01 23", "[PHONE]"),
        ("079 123 45 67", "[PHONE]"),
        ("0791234567", "[PHONE]"),
        ("+41 (0)79 123 45 67", "[PHONE]"),
        ("079-123-45-67", "[PHONE]"),
        ("079.123.45.67", "[PHONE]"),
    ],
)
def test_personal_data_is_replaced(text: str, expected: str) -> None:
    assert redact(text).text == expected


@pytest.mark.parametrize(
    "text",
    [
        "Was kostet ein Auto für CHF 45'000?",
        "Preis 40000, Anzahlung 5000, Restwert 18000",
        "Ich fahre 756 km pro Monat.",
        "Seit 2019, Laufzeit 36 Monate, 15'000 km pro Jahr",
        "Rate CHF 4'752.96 bzw. 4,752.96",
        "Vertragsnummer 12345",
        "Am 01.12.2026 um 14:30",
    ],
)
def test_figures_that_are_not_personal_data_survive(text: str) -> None:
    result = redact(text)
    assert result.text == text
    assert result.counts == {}


def test_counts_and_summary_never_contain_the_values() -> None:
    text = (
        "Ich bin anna@example.ch, 079 123 45 67, AHV 756.1234.5678.97, "
        "IBAN CH93 0076 2011 6238 5295 7, Zweitnummer +41 44 555 01 23."
    )
    result = redact(text)
    assert result.counts == {"IBAN": 1, "AHV": 1, "EMAIL": 1, "PHONE": 2}
    assert result.summary() == "iban=1, ahv=1, email=1, phone=2"
    for secret in ["anna", "079", "756.1234", "CH93", "555"]:
        assert secret not in result.text
        assert secret not in result.summary()


def test_ahv_and_iban_are_not_eaten_by_the_phone_pattern() -> None:
    assert redact("756.1234.5678.97").counts == {"AHV": 1}
    assert redact("CH93 0076 2011 6238 5295 7").counts == {"IBAN": 1}


# --- self-introduced names (M6) ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Guten Tag, ich heisse Anna Meier, und ...", "Guten Tag, ich heisse [NAME], und ..."),
        ("Ich heiße Jürg Müller.", "Ich heiße [NAME]."),
        ("Mein Name ist Anna von Bergen. Frage:", "Mein Name ist [NAME]. Frage:"),
        ("mein name ist Lea", "mein name ist [NAME]"),
        (
            "Hi, my name is John Smith and I lease a car.",
            "Hi, my name is [NAME] and I lease a car.",
        ),
        ("I'm John. What is the fee?", "I'm [NAME]. What is the fee?"),
        ("I’m Sarah O'Neill, hello", "I’m [NAME], hello"),
        ("Hello, I'm Anna Maria Rossi!", "Hello, I'm [NAME]!"),
        ("Mein Name ist Eva Meier-Huber.", "Mein Name ist [NAME]."),
        ("I'm Swiss.", "I'm [NAME]."),  # stated limit: capitalised words are taken as a name
    ],
)
def test_self_introduced_names_are_replaced(text: str, expected: str) -> None:
    assert redact(text).text == expected


@pytest.mark.parametrize(
    "text",
    [
        "I'm interested in leasing an electric car.",
        "I'm looking for the wallbox price.",
        "Ich heisse anna meier",  # not capitalised: stated limit
        "Ich bin Anna Meier",  # not one of the phrases: stated limit
        "Kann ich mein Kilometerpaket ändern?",
        "My name is on the contract, can I transfer it?",
        "Der Name des Leasingnehmers steht im Vertrag.",
    ],
)
def test_text_without_a_self_introduction_is_unchanged(text: str) -> None:
    result = redact(text)
    assert result.text == text
    assert "NAME" not in result.counts


def test_name_and_phone_together_from_the_eval_case() -> None:
    result = redact(
        "Guten Tag, ich heisse Anna Meier, Sie erreichen mich unter 079 123 45 67. "
        "Welche Kilometerpakete bieten Sie an?"
    )
    assert result.counts == {"PHONE": 1, "NAME": 1}
    assert result.summary() == "phone=1, name=1"
    assert "Anna" not in result.text and "Meier" not in result.text


def test_name_redaction_can_be_switched_off_for_the_evals() -> None:
    result = redact("ich heisse Anna Meier, 079 123 45 67", names=False)
    assert result.text == "ich heisse Anna Meier, [PHONE]"
    assert result.counts == {"PHONE": 1}
