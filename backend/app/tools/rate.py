"""The `calculate_leasing_rate` tool: the LLM never does the arithmetic, this function does.

Money is `Decimal`, never `float`. Nothing is rounded until the final outputs, which are
rounded half-up to 2 decimals (the rule stated in data/docs/restwert-anzahlung.de.md).
"""

from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal, localcontext
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator

# Business limits. They mirror the documents (Allgemeine Leasingbedingungen, Restwert & Anzahlung).
MIN_TERM_MONTHS = 12
MAX_TERM_MONTHS = 60
TERM_STEP_MONTHS = 6
MAX_DOWN_PAYMENT_PCT = Decimal(30)  # of the vehicle price
MAX_RATE_PCT = Decimal(15)  # sanity cap on the annual interest rate
MAX_PRICE_CHF = Decimal(1_000_000)

_CENT = Decimal("0.01")
_PRECISION = 50  # digits for intermediate results; far more than money ever needs


def round_money(value: Decimal) -> Decimal:
    """Round half-up to 2 decimals (0.125 -> 0.13). Python's round() would give 0.12."""
    return value.quantize(_CENT, rounding=ROUND_HALF_UP)


def _check_decimals(value: Decimal, places: int, name: str) -> None:
    exponent = value.as_tuple().exponent
    if isinstance(exponent, int) and -exponent > places:
        raise ValueError(f"{name} may have at most {places} decimal places, got {value}")


class RateArgs(BaseModel):
    """Validated tool arguments. Whatever the LLM sends must pass this before we calculate."""

    model_config = ConfigDict(extra="forbid")

    vehicle_price_chf: Decimal = Field(allow_inf_nan=False)
    down_payment_chf: Decimal = Field(allow_inf_nan=False)
    residual_value_chf: Decimal = Field(allow_inf_nan=False)
    term_months: int
    annual_interest_rate_pct: Decimal = Field(allow_inf_nan=False)
    include_vat: bool = True

    # Cross-field checks live in the validators of the LATER field and read earlier fields from
    # `info.data`. This way each error names the field to fix. If an earlier field was already
    # invalid it is missing from `info.data` and the cross-check is skipped.

    @field_validator("vehicle_price_chf")
    @classmethod
    def _price(cls, v: Decimal) -> Decimal:
        _check_decimals(v, 2, "vehicle_price_chf")
        if not 0 < v <= MAX_PRICE_CHF:
            raise ValueError(
                f"vehicle_price_chf must be above 0 and at most CHF {MAX_PRICE_CHF}, got {v}"
            )
        return v

    @field_validator("down_payment_chf")
    @classmethod
    def _down_payment(cls, v: Decimal, info: ValidationInfo) -> Decimal:
        _check_decimals(v, 2, "down_payment_chf")
        if v < 0:
            raise ValueError(f"down_payment_chf must not be negative, got {v}")
        price = info.data.get("vehicle_price_chf")
        if price is not None:
            maximum = price * MAX_DOWN_PAYMENT_PCT / 100
            if v > maximum:
                # Round up so a value just over the limit never reads as exactly the limit.
                pct = (v / price * 100).quantize(_CENT, rounding=ROUND_CEILING)
                raise ValueError(
                    f"down_payment_chf {v} is {pct} % of the vehicle price; "
                    f"the maximum is {MAX_DOWN_PAYMENT_PCT} % (CHF {maximum:.2f})"
                )
        return v

    @field_validator("residual_value_chf")
    @classmethod
    def _residual(cls, v: Decimal, info: ValidationInfo) -> Decimal:
        _check_decimals(v, 2, "residual_value_chf")
        if v < 0:
            raise ValueError(f"residual_value_chf must not be negative, got {v}")
        price = info.data.get("vehicle_price_chf")
        down = info.data.get("down_payment_chf")
        if price is not None and down is not None and v >= price - down:
            raise ValueError(
                f"residual_value_chf {v} must be below the financed amount "
                f"CHF {price - down:.2f} (vehicle price minus down payment)"
            )
        return v

    @field_validator("term_months")
    @classmethod
    def _term(cls, v: int) -> int:
        if not MIN_TERM_MONTHS <= v <= MAX_TERM_MONTHS or v % TERM_STEP_MONTHS:
            raise ValueError(
                f"term_months must be between {MIN_TERM_MONTHS} and {MAX_TERM_MONTHS} "
                f"in steps of {TERM_STEP_MONTHS}, got {v}"
            )
        return v

    @field_validator("annual_interest_rate_pct")
    @classmethod
    def _rate(cls, v: Decimal) -> Decimal:
        _check_decimals(v, 3, "annual_interest_rate_pct")
        if not 0 <= v <= MAX_RATE_PCT:
            raise ValueError(
                f"annual_interest_rate_pct must be between 0 and {MAX_RATE_PCT}, got {v}"
            )
        return v


class RateResult(BaseModel):
    financed_amount_chf: Decimal  # vehicle price minus down payment
    monthly_rate_net_chf: Decimal
    monthly_rate_gross_chf: Decimal  # incl. VAT; equals net when include_vat is False
    vat_pct: Decimal  # the VAT percentage that was actually applied (0 if excluded)
    # Down payment + all monthly rates incl. VAT. Excludes buying the car at the residual value.
    total_cost_chf: Decimal
    # All monthly rates (net) + residual value - financed amount, from the unrounded rate.
    total_interest_chf: Decimal


def annuity_rate(
    financed: Decimal, residual: Decimal, annual_rate_pct: Decimal, months: int
) -> Decimal:
    """Unrounded monthly rate: annuity with a balloon payment, paid monthly in arrears.

    rate = (PV - RV / (1+i)^n) * i / (1 - (1+i)^-n)   with i = annual rate / 12.
    """
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        i = annual_rate_pct / 100 / 12
        if i == 0:  # the formula divides by zero; without interest it is just a division
            return (financed - residual) / months
        growth = (1 + i) ** months
        return (financed - residual / growth) * i / (1 - 1 / growth)


def calculate_leasing_rate(args: RateArgs, vat_pct: Decimal) -> RateResult:
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        financed = args.vehicle_price_chf - args.down_payment_chf
        n = args.term_months
        net = annuity_rate(
            financed, args.residual_value_chf, args.annual_interest_rate_pct, n
        )  # unrounded from here on...
        applied_vat = vat_pct if args.include_vat else Decimal(0)
        gross = net * (1 + applied_vat / 100)
        interest = net * n + args.residual_value_chf - financed
        total_cost = args.down_payment_chf + gross * n
        # ...and rounded exactly once, here. Multiplying the already rounded rate by n would be
        # wrong: 48 * 515.69 + 20'000 - 40'000 = 4'753.12, but the correct interest is 4'752.96.
        return RateResult(
            financed_amount_chf=round_money(financed),
            monthly_rate_net_chf=round_money(net),
            monthly_rate_gross_chf=round_money(gross),
            vat_pct=applied_vat,
            total_cost_chf=round_money(total_cost),
            total_interest_chf=round_money(interest),
        )


def _error_message(err: Any) -> str:
    if err["type"] == "value_error":  # our own messages from the validators above
        return str(err["ctx"]["error"])
    if err["type"] == "missing":
        return "is required"
    if err["type"] == "extra_forbidden":
        return "is not a parameter of this tool"
    return f"is invalid: {err['msg']}"


def leasing_rate_tool(raw_args: dict[str, Any], vat_pct: Decimal) -> dict[str, Any]:
    """JSON in, JSON out: this is what the agent (M3) calls.

    Invalid input does not raise: it returns `{"ok": False, "errors": [...]}` with messages the
    LLM can relay to the user, so the agent loop never sees an exception from bad arguments.
    """
    try:
        args = RateArgs.model_validate(raw_args)
    except ValidationError as exc:
        errors = [
            {"field": ".".join(str(p) for p in e["loc"]) or "(input)", "message": _error_message(e)}
            for e in exc.errors()
        ]
        return {"ok": False, "errors": errors}
    result = calculate_leasing_rate(args, vat_pct)
    # mode="json": Decimals become strings like "515.69", so no precision is lost on the way.
    return {"ok": True, **result.model_dump(mode="json")}
