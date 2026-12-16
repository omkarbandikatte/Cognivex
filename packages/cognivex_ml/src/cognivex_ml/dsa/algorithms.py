"""Small algorithms that show why complexity matters.

* `has_duplicates_quadratic` compares every pair: O(n^2) time, O(1) extra space.
* `has_duplicates` uses a hash set: O(n) average time, O(n) space. Set membership is O(1)
  on average because the hash locates the bucket directly.
* `top_k` uses a heap of size k: O(n log k), better than sorting (O(n log n)) when k << n.
  Vector search uses exactly this to keep the k nearest neighbours.
* `LRUCache` is the classic hash map + ordering structure. Cognivex's LLM gateway uses the
  same idea for response caching (Phase 07).
"""

import heapq
from collections import OrderedDict
from collections.abc import Hashable, Iterable, Sequence


def has_duplicates_quadratic(items: Sequence[Hashable]) -> bool:
    n = len(items)
    for i in range(n):
        for j in range(i + 1, n):
            if items[i] == items[j]:
                return True
    return False


def has_duplicates(items: Iterable[Hashable]) -> bool:
    seen: set[Hashable] = set()
    for item in items:
        if item in seen:
            return True
        seen.add(item)
    return False


def top_k[T](items: Iterable[tuple[float, T]], k: int) -> list[tuple[float, T]]:
    """Return the k items with the highest score, best first.

    A *min*-heap of size k holds the best k seen so far; its root is the weakest of them, so
    a new item only needs comparing with the root.
    """
    if k <= 0:
        return []
    heap: list[tuple[float, int, T]] = []
    for idx, (score, value) in enumerate(items):
        entry = (score, -idx, value)  # -idx: stable tie-break; never compares T values
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif entry[:2] > heap[0][:2]:
            heapq.heapreplace(heap, entry)
    heap.sort(key=lambda e: (e[0], e[1]), reverse=True)
    return [(score, value) for score, _, value in heap]


class LRUCache[K: Hashable, V]:
    """Least-recently-used cache with O(1) get and put."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._data: OrderedDict[K, V] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: K) -> V | None:
        if key not in self._data:
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return self._data[key]

    def put(self, key: K, value: V) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = value
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)
