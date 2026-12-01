from decimal import Decimal as D

from app.llm.base import Usage
from app.llm.pricing import Prices, cost_usd, prices_from
from tests.conftest import make_settings

HAIKU = Prices(input=D("0.10"), output=D("0.50"), cache_read=D("0.01"), cache_write=D("0.125"))


def test_cost_by_hand() -> None:
    # 12'000 in * 0.10 + 800 out * 0.50 + 2'000 read * 0.01 + 1'000 write * 0.125 = 1'745 / 1M
    usage = Usage(
        input_tokens=12_000, output_tokens=800, cache_read_tokens=2_000, cache_write_tokens=1_000
    )
    assert cost_usd(usage, HAIKU) == D("0.001745")


def test_one_million_of_each_costs_the_list_prices() -> None:
    assert cost_usd(Usage(1_000_000, 0), HAIKU) == D("0.10")
    assert cost_usd(Usage(0, 1_000_000), HAIKU) == D("0.50")


def test_no_tokens_cost_nothing() -> None:
    assert cost_usd(Usage(), HAIKU) == 0


def test_tiny_costs_add_up_exactly() -> None:
    one = cost_usd(Usage(1, 1), HAIKU)
    assert sum([one] * 1_000_000, D(0)) == D("0.60")  # floats would drift here


def test_default_config_prices_are_haiku_5_5() -> None:
    assert prices_from(make_settings()) == HAIKU


def test_usage_adds_up() -> None:
    total = Usage(1, 2, 3, 4) + Usage(10, 20, 30, 40)
    assert total == Usage(11, 22, 33, 44)
    assert total.total_tokens == 110
