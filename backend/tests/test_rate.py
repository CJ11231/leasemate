import json
import re
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Any

import pytest

from app.rag.chunking import load_chunks
from app.tools.rate import (
    RateArgs,
    annuity_rate,
    calculate_leasing_rate,
    leasing_rate_tool,
    round_money,
)
from tests.conftest import DOCS_DIR

VAT = Decimal("8.1")
D = Decimal

# The worked example from data/docs/restwert-anzahlung.de.md.
EXAMPLE: dict[str, Any] = {
    "vehicle_price_chf": 50000,
    "down_payment_chf": 10000,
    "residual_value_chf": 20000,
    "term_months": 48,
    "annual_interest_rate_pct": 3.9,
}


def tool(**overrides: Any) -> dict[str, Any]:
    return leasing_rate_tool({**EXAMPLE, **overrides}, VAT)


def calc(**overrides: Any) -> dict[str, str]:
    result = tool(**overrides)
    assert result["ok"], result
    return {k: str(v) for k, v in result.items() if k != "ok"}


# --- the worked example ---


def test_worked_example_matches_the_documentation_exactly() -> None:
    assert calc() == {
        "financed_amount_chf": "40000.00",
        "monthly_rate_net_chf": "515.69",
        "monthly_rate_gross_chf": "557.46",
        "vat_pct": "8.1",
        "total_cost_chf": "36757.95",
        "total_interest_chf": "4752.96",
    }


def test_figures_in_the_document_and_the_calculator_cannot_drift() -> None:
    chunk = next(
        c
        for c in load_chunks(DOCS_DIR)
        if (c.doc_id, c.language, c.section) == ("restwert-anzahlung", "de", "Rechenbeispiel")
    )
    in_doc = [m.replace("'", "") for m in re.findall(r"CHF ([\d']+\.\d\d)", chunk.text)]
    result = calc()
    assert in_doc == [
        result["monthly_rate_net_chf"],
        result["monthly_rate_gross_chf"],
        result["total_interest_chf"],
        result["total_cost_chf"],
    ]


def test_rounding_the_rate_before_multiplying_gives_the_wrong_interest() -> None:
    # The trap: 48 * the ROUNDED rate overstates the interest by 16 cents.
    naive = 48 * D("515.69") + 20000 - 40000
    assert naive == D("4753.12")
    assert calc()["total_interest_chf"] == "4752.96" != str(naive)


# --- hand-checked edge cases ---


def test_zero_interest_is_a_plain_division() -> None:
    # (40'000 - 20'000) / 48 = 416.666...; gross = 416.666... * 1.081 = 450.4166...
    assert calc(annual_interest_rate_pct=0) == {
        "financed_amount_chf": "40000.00",
        "monthly_rate_net_chf": "416.67",
        "monthly_rate_gross_chf": "450.42",
        "vat_pct": "8.1",
        "total_cost_chf": "31620.00",  # 10'000 + 48 * 450.41666... = 10'000 + 21'620
        "total_interest_chf": "0.00",  # not 0.16, which 48 * 416.67 - 20'000 would give
    }


def test_zero_down_payment() -> None:
    assert calc(
        vehicle_price_chf=30000,
        down_payment_chf=0,
        residual_value_chf=12000,
        term_months=36,
    ) == {
        "financed_amount_chf": "30000.00",
        "monthly_rate_net_chf": "569.63",
        "monthly_rate_gross_chf": "615.77",
        "vat_pct": "8.1",
        "total_cost_chf": "22167.77",
        "total_interest_chf": "2506.73",
    }


def test_residual_value_zero_pays_off_the_whole_amount() -> None:
    assert calc(
        vehicle_price_chf=24000,
        down_payment_chf=0,
        residual_value_chf=0,
        term_months=24,
        annual_interest_rate_pct=6,
    ) == {
        "financed_amount_chf": "24000.00",
        "monthly_rate_net_chf": "1063.69",
        "monthly_rate_gross_chf": "1149.85",
        "vat_pct": "8.1",
        "total_cost_chf": "27596.49",
        "total_interest_chf": "1528.67",
    }


def test_maximum_down_payment_and_maximum_term_are_accepted() -> None:
    result = calc(down_payment_chf=15000, residual_value_chf=0, term_months=60)
    assert result["monthly_rate_net_chf"] == "643.00"
    assert result["total_interest_chf"] == "3580.00"


def test_without_vat_gross_equals_net_and_total_cost_uses_the_net_rate() -> None:
    result = calc(include_vat=False)
    assert result["monthly_rate_gross_chf"] == result["monthly_rate_net_chf"] == "515.69"
    assert result["vat_pct"] == "0"
    assert result["total_cost_chf"] == "34752.96"  # 10'000 + 48 * 515.6866...


def test_vat_comes_from_the_caller() -> None:
    result = leasing_rate_tool(EXAMPLE, D("7.7"))
    assert result["monthly_rate_net_chf"] == "515.69"
    assert result["monthly_rate_gross_chf"] == "555.39"  # 515.6866... * 1.077
    assert result["vat_pct"] == "7.7"


# --- independent cross-check ---


@pytest.mark.parametrize(
    ("financed", "residual", "annual_pct", "months"),
    [
        ("40000", "20000", "3.9", 48),
        ("30000", "12000", "3.9", 36),
        ("24000", "0", "6", 24),
        ("35000", "0", "14.999", 60),
        ("10000", "9999.99", "0.5", 12),
        ("40000", "20000", "0", 48),
    ],
)
def test_simulating_the_loan_month_by_month_ends_at_the_residual_value(
    financed: str, residual: str, annual_pct: str, months: int
) -> None:
    """A second method: balance = balance * (1 + i) - rate, n times, must land on the residual."""
    with localcontext() as ctx:
        ctx.prec = 50
        rate = annuity_rate(D(financed), D(residual), D(annual_pct), months)
        i = D(annual_pct) / 100 / 12
        balance = D(financed)
        for _ in range(months):
            balance = balance * (1 + i) - rate
        assert abs(balance - D(residual)) < D("1e-30")


def test_round_money_rounds_half_up_not_to_even() -> None:
    assert round(D("0.125"), 2) == D("0.12")  # banker's rounding, which we do NOT want
    assert round_money(D("0.125")) == D("0.13")
    assert round_money(D("2.675")) == D("2.68")
    assert round_money(D("0.124999999")) == D("0.12")
    assert round_money(D("1.005")).as_tuple().exponent == -2
    assert D("0.125").quantize(D("0.01"), rounding=ROUND_HALF_UP) == D("0.13")


# --- invalid input ---


def errors(**overrides: Any) -> dict[str, str]:
    result = tool(**overrides)
    assert result["ok"] is False, result
    return {e["field"]: e["message"] for e in result["errors"]}


@pytest.mark.parametrize("term", [0, 11, 61, 72, 50, 13])
def test_term_outside_12_to_60_or_not_a_multiple_of_6_is_rejected(term: int) -> None:
    message = errors(term_months=term)["term_months"]
    assert "between 12 and 60 in steps of 6" in message
    assert f"got {term}" in message


@pytest.mark.parametrize("term", [12, 18, 54, 60])
def test_valid_terms_are_accepted(term: int) -> None:
    assert tool(term_months=term)["ok"] is True


@pytest.mark.parametrize("residual", [40000, 45000])
def test_residual_not_below_the_financed_amount_is_rejected(residual: int) -> None:
    message = errors(residual_value_chf=residual)["residual_value_chf"]
    assert "must be below the financed amount CHF 40000.00" in message


def test_residual_just_below_the_financed_amount_is_accepted() -> None:
    assert tool(residual_value_chf="39999.99")["ok"] is True


def test_down_payment_over_30_percent_is_rejected() -> None:
    message = errors(down_payment_chf="15000.50", residual_value_chf=0)["down_payment_chf"]
    # 30.0033 % is shown as 30.01 %, so it never reads like exactly the limit.
    assert message == (
        "down_payment_chf 15000.50 is 30.01 % of the vehicle price; "
        "the maximum is 30 % (CHF 15000.00)"
    )


def test_down_payment_message_names_the_actual_percentage() -> None:
    message = errors(down_payment_chf=20000, residual_value_chf=0)["down_payment_chf"]
    assert message == (
        "down_payment_chf 20000 is 40.00 % of the vehicle price; the maximum is 30 % (CHF 15000.00)"
    )


def test_down_payment_of_exactly_30_percent_is_accepted() -> None:
    assert tool(down_payment_chf=15000, residual_value_chf=0)["ok"] is True


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"vehicle_price_chf": 0}, "vehicle_price_chf"),
        ({"vehicle_price_chf": -5}, "vehicle_price_chf"),
        ({"vehicle_price_chf": 1_000_001}, "vehicle_price_chf"),
        ({"vehicle_price_chf": "50000.123"}, "vehicle_price_chf"),
        ({"down_payment_chf": -1}, "down_payment_chf"),
        ({"residual_value_chf": -1}, "residual_value_chf"),
        ({"annual_interest_rate_pct": -0.1}, "annual_interest_rate_pct"),
        ({"annual_interest_rate_pct": 15.5}, "annual_interest_rate_pct"),
        ({"annual_interest_rate_pct": "3.9001"}, "annual_interest_rate_pct"),
    ],
)
def test_out_of_range_values_name_the_offending_field(
    overrides: dict[str, Any], field: str
) -> None:
    assert field in errors(**overrides)


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "abc", "", None, [1], {}])
def test_non_numbers_are_rejected_without_an_exception(bad: Any) -> None:
    assert "vehicle_price_chf" in errors(vehicle_price_chf=bad)


def test_non_integer_term_is_rejected() -> None:
    assert "term_months" in errors(term_months=48.5)


def test_missing_and_unknown_arguments_are_reported() -> None:
    raw = {k: v for k, v in EXAMPLE.items() if k != "annual_interest_rate_pct"}
    result = leasing_rate_tool({**raw, "interest": 3.9}, VAT)
    found = {e["field"]: e["message"] for e in result["errors"]}
    assert found["annual_interest_rate_pct"] == "is required"
    assert found["interest"] == "is not a parameter of this tool"


def test_all_problems_are_reported_at_once() -> None:
    found = errors(term_months=7, annual_interest_rate_pct=-1, vehicle_price_chf=0)
    assert set(found) == {"term_months", "annual_interest_rate_pct", "vehicle_price_chf"}


def test_a_cross_field_check_is_skipped_when_the_other_field_is_invalid() -> None:
    # Price is invalid, so the down payment cannot be compared with it: only the price is reported.
    assert set(errors(vehicle_price_chf=-1)) == {"vehicle_price_chf"}


# --- JSON in, JSON out ---


def test_result_is_json_serialisable_with_exact_strings() -> None:
    result = tool()
    assert json.loads(json.dumps(result)) == result
    assert result["monthly_rate_net_chf"] == "515.69"


def test_json_numbers_are_not_polluted_by_binary_floating_point() -> None:
    args = RateArgs.model_validate(EXAMPLE)  # 3.9 arrives as a float
    assert args.annual_interest_rate_pct == D("3.9")
    assert calculate_leasing_rate(args, VAT).monthly_rate_net_chf == D("515.69")
