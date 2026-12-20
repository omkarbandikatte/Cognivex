"""Token-bucket rate limiting per API key.

Each key has a bucket of `burst` tokens refilled at `rate` tokens/second; a request spends
one. Bursts are allowed up to the bucket size, the long-run rate is capped. Limits abuse,
cost runaway (LLM calls) and model-extraction attacks that need many queries.

In-memory: correct for ONE process. With several replicas each has its own buckets (the
effective limit multiplies); production uses a shared store (Redis + an atomic Lua script)
or the API gateway's limiter.
"""

import threading
import time
from collections.abc import Callable


class TokenBucketLimiter:
    def __init__(
        self,
        per_minute: int,
        burst: int,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 100_000,
    ) -> None:
        self.rate = per_minute / 60.0
        self.burst = float(burst)
        self.clock = clock
        self.max_keys = max_keys
        self._state: dict[str, tuple[float, float]] = {}  # key -> (tokens, last refill time)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        """-> (allowed, seconds until the next token if refused)."""
        with self._lock:
            now = self.clock()
            tokens, last = self._state.get(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._state[key] = (tokens - 1, now)
                ok, wait = True, 0.0
            else:
                self._state[key] = (tokens, now)
                ok, wait = False, (1 - tokens) / self.rate
            if len(self._state) > self.max_keys:  # bound memory against key-spraying
                self._state.pop(next(iter(self._state)))
        return ok, wait
