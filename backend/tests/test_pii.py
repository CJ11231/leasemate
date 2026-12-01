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
