"""Byte-level Byte-Pair Encoding (BPE), the tokeniser family used by GPT models.

Start from the 256 byte values, so *any* string is encodable and there's no "unknown token".
Repeatedly merge the most frequent adjacent pair into a new token. Frequent words become
single tokens; rare words split into pieces. Text is pre-split on spaces/punctuation, and
merges never cross those boundaries ("dog." and "dog" share the "dog" token).

Trade-off: a bigger vocabulary gives shorter sequences (cheaper attention, which is O(n^2)) but
a bigger embedding matrix and rarer tokens.
"""

import itertools
import re
from collections import Counter

PRETOKEN = re.compile(r" ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+")


def _merge(ids: list[int], pair: tuple[int, int], new: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special: dict[str, int] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special)

    def train(
        self, text: str, vocab_size: int, specials: tuple[str, ...] = ("<|endoftext|>",)
    ) -> "BPETokenizer":
        if vocab_size < 256 + len(specials):
            raise ValueError("vocab_size must exceed 256 + number of special tokens")
        words = Counter(tuple(w.encode()) for w in PRETOKEN.findall(text))
        chunks: dict[tuple[int, ...], int] = dict(words)
        next_id = 256
        while next_id < vocab_size - len(specials):
            pairs: Counter[tuple[int, int]] = Counter()
            for w, c in chunks.items():
                for a, b in itertools.pairwise(w):
                    pairs[(a, b)] += c
            if not pairs:
                break
            best = max(pairs, key=lambda p: (pairs[p], -p[0], -p[1]))  # deterministic ties
            self.merges[best] = next_id
            self.vocab[next_id] = self.vocab[best[0]] + self.vocab[best[1]]
            chunks = {tuple(_merge(list(w), best, next_id)): c for w, c in chunks.items()}
            next_id += 1
        for s in specials:
            self.special[s] = next_id
            next_id += 1
        return self

    def _encode_chunk(self, chunk: bytes) -> list[int]:
        ids = list(chunk)
        while len(ids) > 1:
            # Apply the earliest-learned merge present (same order as training).
            pairs = [(self.merges.get(p, 1 << 30), p) for p in itertools.pairwise(ids)]
            rank, pair = min(pairs)
            if rank == 1 << 30:
                break
            ids = _merge(ids, pair, rank)
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        if self.special:
            pattern = "(" + "|".join(re.escape(s) for s in self.special) + ")"
            parts = re.split(pattern, text)
        else:
            parts = [text]
        for part in parts:
            if part in self.special:
                out.append(self.special[part])
            elif part:
                for w in PRETOKEN.findall(part):
                    out.extend(self._encode_chunk(w.encode()))
        return out

    def decode(self, ids: list[int]) -> str:
        inv_special = {v: k for k, v in self.special.items()}
        buf = b"".join(inv_special[i].encode() if i in inv_special else self.vocab[i] for i in ids)
        return buf.decode("utf-8", errors="replace")
