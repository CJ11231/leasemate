"""Sliding-window rate limiter, driven by a fake clock."""

from app.ops.rate_limit import SlidingWindowLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_allows_limit_requests_then_says_when_to_retry() -> None:
    clock = Clock()
    limiter = SlidingWindowLimiter(3, 60, clock=clock)
    for _ in range(3):
        assert limiter.check("a") is None
        clock.now += 10
    # Requests at 1000, 1010, 1020; now 1030. The first leaves the window at 1060.
    assert limiter.check("a") == 30


def test_the_window_slides() -> None:
    clock = Clock()
    limiter = SlidingWindowLimiter(2, 60, clock=clock)
    assert limiter.check("a") is None  # t=1000
    clock.now += 30
    assert limiter.check("a") is None  # t=1030
    assert limiter.check("a") is not None
    clock.now += 30  # t=1060: the first request has left the window
    assert limiter.check("a") is None
    assert limiter.check("a") is not None


def test_rejected_requests_do_not_extend_the_block() -> None:
    clock = Clock()
    limiter = SlidingWindowLimiter(1, 60, clock=clock)
    assert limiter.check("a") is None
    for _ in range(5):
        clock.now += 10
        assert limiter.check("a") is not None
    clock.now = 1060
    assert limiter.check("a") is None


def test_clients_are_counted_separately() -> None:
    limiter = SlidingWindowLimiter(1, 60, clock=Clock())
    assert limiter.check("a") is None
    assert limiter.check("a") is not None
    assert limiter.check("b") is None


def test_memory_is_bounded_least_recently_seen_client_goes_first() -> None:
    limiter = SlidingWindowLimiter(1, 60, max_keys=2, clock=Clock())
    limiter.check("a")
    limiter.check("b")
    limiter.check("c")  # drops "a"
    assert len(limiter) == 2
    assert limiter.check("a") is None  # forgotten, so allowed again
    assert limiter.check("c") is not None  # still remembered
