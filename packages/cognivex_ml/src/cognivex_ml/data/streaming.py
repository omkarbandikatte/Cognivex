"""Streaming algorithms: process unbounded data in one pass with bounded memory.

| Algorithm | Question it answers | Memory |
|---|---|---|
| `tumbling_windows` | totals per fixed, non-overlapping time bucket | one bucket |
| `SlidingWindow` | mean over the last N seconds | events in the window |
| `reservoir_sample` | uniform random sample of a stream of unknown length | k items |
| `CountMinSketch` | approximate frequency of each key | width x depth counters |
| `StreamingZScoreDetector` | is this value unusual compared with the recent past? | O(1) |
"""

import hashlib
import math
import random
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from cognivex_ml.stats.descriptive import RunningStats


def tumbling_windows(
    events: Iterable[tuple[float, float]], size: float
) -> Iterator[tuple[float, float, int]]:
    """Group time-ordered (timestamp, value) events into [k*size, (k+1)*size) buckets.

    Yields (window_start, sum, count) whenever a window closes. Assumes events are in order;
    real systems handle late events with watermarks.
    """
    current: float | None = None
    total, count = 0.0, 0
    for ts, value in events:
        start = math.floor(ts / size) * size
        if current is not None and start != current:
            yield current, total, count
            total, count = 0.0, 0
        current = start
        total += value
        count += 1
    if current is not None:
        yield current, total, count


@dataclass
class SlidingWindow:
    """Mean of the values whose timestamp is within `span` of the newest event."""

    span: float
    _items: deque[tuple[float, float]] = field(default_factory=deque)
    _sum: float = 0.0

    def push(self, ts: float, value: float) -> float:
        self._items.append((ts, value))
        self._sum += value
        while self._items and self._items[0][0] <= ts - self.span:
            _, old = self._items.popleft()
            self._sum -= old
        return self.mean

    @property
    def mean(self) -> float:
        return self._sum / len(self._items) if self._items else 0.0

    def __len__(self) -> int:
        return len(self._items)


def reservoir_sample[T](stream: Iterable[T], k: int, seed: int | None = None) -> list[T]:
    """Algorithm R: every item ends up in the sample with probability k / n.

    Item i (0-based) replaces a random slot with probability k / (i + 1). Induction shows each
    earlier item survives with exactly the right probability.
    """
    rng = random.Random(seed)
    sample: list[T] = []
    for i, item in enumerate(stream):
        if i < k:
            sample.append(item)
        else:
            j = rng.randint(0, i)
            if j < k:
                sample[j] = item
    return sample


class CountMinSketch:
    """Approximate counts in sub-linear memory. Never under-counts; may over-count.

    Each of `depth` rows hashes the key to one of `width` counters. Collisions only add, so
    taking the minimum across rows gives the tightest estimate. With width = ceil(e / eps) and
    depth = ceil(ln(1 / delta)), the error is at most eps * total with probability 1 - delta.
    """

    def __init__(self, width: int = 2048, depth: int = 4) -> None:
        self.width, self.depth = width, depth
        self.table = [[0] * width for _ in range(depth)]
        self.total = 0

    def _index(self, key: str, row: int) -> int:
        digest = hashlib.blake2b(f"{row}:{key}".encode(), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.width

    def add(self, key: str, count: int = 1) -> None:
        self.total += count
        for r in range(self.depth):
            self.table[r][self._index(key, r)] += count

    def estimate(self, key: str) -> int:
        return min(self.table[r][self._index(key, r)] for r in range(self.depth))


@dataclass
class StreamingZScoreDetector:
    """Flags a value as anomalous when |z| > threshold versus the values seen so far.

    Uses Welford's running mean/variance, so memory is O(1). The anomaly itself isn't added
    to the statistics, so one spike doesn't mask the next.
    """

    threshold: float = 3.0
    warmup: int = 10
    stats: RunningStats = field(default_factory=RunningStats)

    def update(self, value: float) -> tuple[bool, float]:
        if self.stats.n < self.warmup:
            self.stats.push(value)
            return False, 0.0
        sd = math.sqrt(self.stats.variance(ddof=1))
        z = 0.0 if sd == 0.0 else (value - self.stats.mean) / sd
        is_anomaly = abs(z) > self.threshold
        if not is_anomaly:
            self.stats.push(value)
        return is_anomaly, z
