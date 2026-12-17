"""Retries with backoff, a circuit breaker and a TTL cache: standard reliability primitives.

* **Exponential backoff with full jitter**: delay = uniform(0, base * 2^attempt), capped. Jitter
  stops many clients retrying in lock-step (the "thundering herd").
* **Circuit breaker**: after `threshold` consecutive failures the circuit *opens* and calls fail
  fast for `cooldown` seconds (protecting the failing dependency and our latency); then one
  trial call is allowed (*half-open*): success closes it, failure re-opens it.
* **TTL cache**: identical deterministic requests (temperature 0) return the stored answer:
  zero cost and ~zero latency. Keys are hashes of the full request; entries expire.
"""

import hashlib
import json
import random
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from cognivex_api.modules.genai.types import ProviderError


def retry[T](
    fn: Callable[[], T],
    attempts: int = 3,
    base: float = 0.2,
    cap: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> T:
    r = rng or random.Random()
    for attempt in range(attempts):
        try:
            return fn()
        except ProviderError as exc:
            if not exc.retryable or attempt == attempts - 1:
                raise
            sleep(r.uniform(0, min(cap, base * 2**attempt)))
    raise AssertionError("unreachable")  # pragma: no cover


class CircuitBreaker:
    def __init__(
        self,
        threshold: int = 3,
        cooldown: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock
        self.failures = 0
        self.opened_at: float | None = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.cooldown else "open"

    def allow(self) -> bool:
        return self.state != "open"

    def success(self) -> None:
        self.failures, self.opened_at = 0, None

    def failure(self) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.threshold:
            self.opened_at = self.clock()


class TTLCache:
    def __init__(
        self, ttl: float = 300.0, max_items: int = 1024, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.ttl, self.max_items, self.clock = ttl, max_items, clock
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.hits = self.misses = 0

    @staticmethod
    def key(payload: Any) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, key: str) -> Any | None:
        item = self._data.get(key)
        if item is None or self.clock() - item[0] > self.ttl:
            self._data.pop(key, None)
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return item[1]

    def put(self, key: str, value: Any) -> None:
        self._data[key] = (self.clock(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:  # LRU eviction
            self._data.popitem(last=False)
