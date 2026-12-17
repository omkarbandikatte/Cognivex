"""Template-matching OCR for fixed-font labels (serial numbers on parts).

Pipeline: binarise (Otsu) -> segment characters by vertical projection (columns with no ink
separate glyphs) -> resize each glyph to the template grid -> pick the template with the highest
normalised cross-correlation. This is what OCR looked like before deep learning, and it still
works for controlled, single-font industrial labels. Modern OCR (Tesseract LSTM, TrOCR, PaddleOCR)
handles arbitrary fonts, handwriting and layout with CNN/transformer encoders + CTC or seq2seq.
"""

import numpy as np
from numpy.typing import NDArray

from cognivex_ml.vision.filters import otsu_threshold

FloatArray = NDArray[np.float64]

# 5x7 bitmap font for the characters used in serials.
FONT_ROWS: dict[str, list[str]] = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
}
FONT: dict[str, FloatArray] = {
    c: np.array([[float(ch) for ch in row] for row in rows]) for c, rows in FONT_ROWS.items()
}
# Segmentation crops each glyph to its inked columns, so templates must be cropped the same way.
# (Without this, a narrow '1' was stretched to full width and matched with low confidence.)
CROPPED: dict[str, FloatArray] = {c: t[:, t.any(0)] for c, t in FONT.items()}


def render_text(text: str, scale: int = 3, gap: int = 1, margin: int = 2) -> FloatArray:
    """Dark ink (0) on light paper (1), each font pixel scaled to scale x scale."""
    glyphs = [np.kron(FONT[c], np.ones((scale, scale))) for c in text]
    h = 7 * scale
    spacer = np.zeros((h, gap * scale))
    parts: list[NDArray[np.floating]] = []
    for i, g in enumerate(glyphs):
        if i:
            parts.append(spacer)
        parts.append(g)
    ink = np.hstack(parts)
    ink = np.pad(ink, margin * scale)
    result: FloatArray = 1.0 - ink
    return result


def _resize_nearest(img: FloatArray, shape: tuple[int, int]) -> FloatArray:
    ys = (np.arange(shape[0]) * img.shape[0] / shape[0]).astype(int)
    xs = (np.arange(shape[1]) * img.shape[1] / shape[1]).astype(int)
    result: FloatArray = img[np.ix_(ys, xs)]
    return result


def _ncc(a: FloatArray, b: FloatArray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else 0.0


def read_text(img: FloatArray) -> tuple[str, list[float]]:
    """Return the decoded string and the per-character match confidence (NCC)."""
    ink = img < otsu_threshold(img)
    rows = np.flatnonzero(ink.any(1))
    if not len(rows):
        return "", []
    ink = ink[rows.min() : rows.max() + 1]
    cols = ink.any(0)
    out, confs = [], []
    x = 0
    while x < len(cols):
        if not cols[x]:
            x += 1
            continue
        start = x
        while x < len(cols) and cols[x]:
            x += 1
        crop = ink[:, start:x].astype(np.float64)
        # Glyphs keep the full line height (only the line is row-cropped), so a short glyph like
        # '-' keeps its vertical position and matches its template.
        scores = {
            c: _ncc(_resize_nearest(crop, (t.shape[0], t.shape[1])), t) for c, t in CROPPED.items()
        }
        best = max(scores, key=lambda c: scores[c])
        out.append(best)
        confs.append(round(scores[best], 3))
    return "".join(out), confs
