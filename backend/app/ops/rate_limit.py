"""Per-client rate limiting with a sliding window: at most `limit` requests in any `window_s`.

Kept in process memory. Correct for one API instance (our deployment); several instances would
each count separately, so they would need a shared store (Redis, or a Postgres table).
"""

import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable


class SlidingWindowLimiter:
    def __init__(
        self,
        limit: int,
        window_s: float,
        *,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = limit
        self.window_s = window_s
        self.max_keys = max_keys
        self._clock = clock
        # key -> timestamps of its requests inside the window, oldest first. Ordered by last use,
        # so the least recently seen client is dropped first when there are too many keys.
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        # /chat runs in a thread pool, so two requests can arrive at the same time.
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Count one request. Returns None if allowed, else seconds until the next one is."""
        now = self._clock()
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                hits = self._hits[key] = deque()
            self._hits.move_to_end(key)
            while hits and hits[0] <= now - self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                return hits[0] + self.window_s - now  # when the oldest request leaves the window
            hits.append(now)
            # Bounded memory: a flood of distinct keys cannot grow the table without limit.
            while len(self._hits) > self.max_keys:
                self._hits.popitem(last=False)
            return None

    def __len__(self) -> int:
        return len(self._hits)
