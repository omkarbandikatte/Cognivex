import pytest

from cognivex_ml.dsa import LRUCache, has_duplicates, has_duplicates_quadratic, top_k


@pytest.mark.parametrize(
    ("items", "expected"),
    [([], False), ([1], False), ([1, 2, 3], False), ([1, 2, 1], True), (["a", "a"], True)],
)
def test_duplicates_both_versions_agree(items: list[object], expected: bool) -> None:
    assert has_duplicates(items) is expected
    assert has_duplicates_quadratic(items) is expected


def test_top_k() -> None:
    scored = [(0.2, "a"), (0.9, "b"), (0.5, "c"), (0.9, "d"), (0.1, "e")]
    assert top_k(scored, 3) == [(0.9, "b"), (0.9, "d"), (0.5, "c")]
    assert top_k(scored, 0) == []
    assert len(top_k(scored, 10)) == 5


def test_lru_evicts_least_recently_used() -> None:
    cache: LRUCache[str, int] = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # a is now most recent
    cache.put("c", 3)  # evicts b
    assert cache.get("b") is None
    assert cache.get("c") == 3
    assert (cache.hits, cache.misses, len(cache)) == (2, 1, 2)
