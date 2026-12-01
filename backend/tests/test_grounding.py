import json
from decimal import Decimal as D

import pytest

from app.agent.tools import TOOL_TEXT
from app.guardrails.grounding import extract_figures, numbers_in, to_decimal, ungrounded
from app.tools.rate import leasing_rate_tool


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("4'752.96", "4752.96"),
        ("4752.96", "4752.96"),
        ("4,752.96", "4752.96"),
        ("4’752.96", "4752.96"),
        ("4 752.96", "4752.96"),
        ("4 752.96", "4752.96"),
        ("4.752,96", "4752.96"),
        ("36'757.95", "36757.95"),
        ("40,000", "40000"),
        ("3,9", "3.9"),
        ("3.9", "3.9"),
        ("0.12", "0.12"),
        ("0.125", "0.125"),
        ("1.250", "1250"),  # documented limit: three digits after "." are a thousands group
        ("500", "500"),
    ],
)
def test_one_normalisation_for_all_number_formats(text: str, value: str) -> None:
    assert to_decimal(text) == D(value)


def test_same_value_different_format_is_grounded() -> None:
    for written in ["CHF 4'752.96", "CHF 4752.96", "CHF 4,752.96", "4’752.96 CHF"]:
        for source in ["Zinsen CHF 4'752.96.", "4752.96", '{"total_interest_chf": "4752.96"}']:
            assert ungrounded(written, [source]) == [], (written, source)
    assert ungrounded("CHF 500.00", ["CHF 500"]) == []
    assert ungrounded("CHF 500.–", ["500.00"]) == []


def test_extracts_chf_amounts_and_percentages_only() -> None:
    answer = (
        "Die Rate beträgt CHF 515.69 (557.46 CHF inkl. 8.1 % MwSt.), Fr. 500.– Gebühr, "
        "Zins 3,9 % bzw. 30 Prozent, 36 Monate, 15'000 km, Tel. 044 555 01 23."
    )
    assert [(f.text, f.value, f.kind) for f in extract_figures(answer)] == [
        ("CHF 515.69", D("515.69"), "chf"),
        ("557.46 CHF", D("557.46"), "chf"),
        ("8.1 %", D("8.1"), "percent"),
        ("Fr. 500", D("500"), "chf"),
        ("3,9 %", D("3.9"), "percent"),
        ("30 Prozent", D("30"), "percent"),
    ]


def test_sentence_punctuation_is_not_a_decimal_point() -> None:
    assert [f.value for f in extract_figures("Das ergibt CHF 600. Danach CHF 360, fertig.")] == [
        D("600"),
        D("360"),
    ]


def test_sources_contribute_every_number_with_or_without_unit() -> None:
    assert numbers_in("Term in months: 12 to 60 in steps of 6, 0 to 30 % of the price.") == {
        D(n) for n in ["12", "60", "6", "0", "30"]
    }


def test_m3_question_5_flags_exactly_the_derived_figure() -> None:
    """M3 smoke test: the model computed CHF 12'000 (30 % of CHF 40'000) itself."""
    question = "What would my monthly rate be for a CHF 40,000 car?"
    answer = (
        "To calculate the rate for your CHF 40,000 car I need a few more details: the down "
        "payment (0 to 30 % of the price, i.e. CHF 0 to CHF 12'000), the residual value and "
        "the term (12 to 60 months)."
    )
    flagged = ungrounded(answer, [question, TOOL_TEXT])
    assert [f.text for f in flagged] == ["CHF 12'000"]
    # Without the customer's message, their own price would be flagged as well.
    assert [f.text for f in ungrounded(answer, [TOOL_TEXT])] == ["CHF 40,000", "CHF 12'000"]


def test_rate_tool_result_grounds_its_figures() -> None:
    result = leasing_rate_tool(
        {
            "vehicle_price_chf": 50000,
            "down_payment_chf": 10000,
            "residual_value_chf": 20000,
            "term_months": 48,
            "annual_interest_rate_pct": 3.9,
        },
        D("8.1"),
    )
    source = json.dumps(result, ensure_ascii=False)
    good = "Netto CHF 515.69, brutto CHF 557.46 inkl. 8.1 % MwSt."
    assert ungrounded(good, [source]) == []
    # Rounded or recomputed figures are not grounded.
    bad = "Rund CHF 516 pro Monat, total etwa CHF 26'757.95."
    assert [f.text for f in ungrounded(bad, [source])] == ["CHF 516", "CHF 26'757.95"]


def test_answer_without_figures_is_trivially_grounded() -> None:
    assert ungrounded("Bitte nennen Sie mir den Fahrzeugpreis.", []) == []
