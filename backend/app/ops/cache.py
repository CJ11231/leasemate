"""Answer cache: the same question (after redaction and normalization) is answered once per TTL.

Why it is safe:
- The key is built from the *redacted* question, and the model only ever saw redacted text, so a
  cached answer cannot carry one customer's personal data to another.
- The prompt version and model are part of the key: changing either starts a fresh cache.
- Only clean answers are stored (`is_cacheable`). Fallbacks, refusals, handoffs and answers that
  needed a guardrail regeneration are always recomputed.
- /chat is single-turn. Once conversation memory exists, the history must become part of the key.

In process memory, like the rate limiter: lost on restart, one copy per instance.
"""

import hashlib
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable

from app.agent.schemas import AgentResult

# Guardrail events that say nothing bad about the answer itself.
_HARMLESS_EVENTS = frozenset({"pii_redacted", "citation_exempt_clarification"})

_SPACES = re.compile(r"\s+")


def normalize(question: str) -> str:
    """Fold away differences that do not change the question: case, spacing, final ?!. marks."""
    text = unicodedata.normalize("NFKC", question).casefold()
    return _SPACES.sub(" ", text).strip().rstrip("?!. ").strip()


def cache_key(redacted_question: str, prompt_version: str, model: str) -> str:
    raw = "\x1f".join((prompt_version, model, normalize(redacted_question)))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def is_cacheable(result: AgentResult) -> bool:
    """Only answers the loop finished normally, with no guardrail trouble along the way."""
    return result.stop_reason == "answered" and all(
        e.type in _HARMLESS_EVENTS for e in result.guardrail_events
    )


class TTLCache:
    """At most `max_entries` results, each valid for `ttl_s`; least recently used goes first."""

    def __init__(
        self,
        ttl_s: float,
        max_entries: int,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, AgentResult]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> AgentResult | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires, result = entry
            if self._clock() >= expires:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return result

    def put(self, key: str, result: AgentResult) -> None:
        with self._lock:
            self._entries[key] = (self._clock() + self.ttl_s, result)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)
