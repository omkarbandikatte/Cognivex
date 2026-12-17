"""Chunking: split documents into retrievable units.

Too large: one chunk mixes topics, its embedding is a blurry average, and it wastes prompt
tokens. Too small: the chunk lacks the context needed to answer. Overlap keeps a sentence that
straddles a boundary retrievable from both sides.

* `fixed_chunks`: N characters with overlap. Simple, ignores structure.
* `recursive_chunks`: split on the coarsest separator (paragraph, line, sentence, word) that
  brings pieces under the limit, then greedily pack pieces. Respects natural boundaries.
* `markdown_sections`: split on headings, keeping the heading path as metadata. The heading
  is often the best retrieval signal ("Returns > Damaged goods").
"""

import re
from dataclasses import dataclass, field


def fixed_chunks(text: str, size: int, overlap: int = 0) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    step = size - overlap
    return [text[i : i + size] for i in range(0, max(len(text) - overlap, 1), step)]


SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split(text: str, max_chars: int, seps: list[str]) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    if not seps:
        return fixed_chunks(text, max_chars)
    sep, rest = seps[0], seps[1:]
    parts = [
        p + (sep if i < len(text.split(sep)) - 1 else "") for i, p in enumerate(text.split(sep))
    ]
    out: list[str] = []
    for p in parts:
        out.extend(_split(p, max_chars, rest) if len(p) > max_chars else [p])
    return out


def recursive_chunks(text: str, max_chars: int = 500, overlap_pieces: int = 0) -> list[str]:
    pieces = [p for p in _split(text, max_chars, SEPARATORS) if p.strip()]
    chunks: list[list[str]] = [[]]
    for p in pieces:
        if chunks[-1] and sum(map(len, chunks[-1])) + len(p) > max_chars:
            carry = chunks[-1][-overlap_pieces:] if overlap_pieces else []
            if sum(map(len, carry)) + len(p) > max_chars:
                carry = []
            chunks.append(list(carry))
        chunks[-1].append(p)
    return ["".join(c).strip() for c in chunks if c]


@dataclass
class Section:
    path: list[str]
    text: str
    meta: dict[str, str] = field(default_factory=dict)


HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def markdown_sections(markdown: str) -> list[Section]:
    sections: list[Section] = []
    path: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(list(path), body))
        buf.clear()

    for line in markdown.splitlines():
        m = HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = [*path[: level - 1], m.group(2).strip()]
        else:
            buf.append(line)
    flush()
    return sections
