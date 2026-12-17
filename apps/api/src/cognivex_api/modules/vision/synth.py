"""Synthetic top-down images of bearing faces (32x32 grayscale) for visual inspection.

OK parts: a bright ring on a dark background with random lighting gain/offset, slight centre
jitter, blur and sensor noise. Defects (half the set, with a ground-truth box):
* scratch: a thin dark groove across the ring
* dent: a dark blob on the ring
* crack: a dark jagged line from the inner edge outward
Real inspection data would come from line cameras. The synthetic set lets us control labels and
measure localisation (IoU), which is rarely possible with real images.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cognivex_ml.vision import convolve2d, gaussian_kernel

SIZE = 32
DEFECTS = ["scratch", "dent", "crack"]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Sample:
    image: FloatArray
    defect: str | None
    box: tuple[int, int, int, int] | None  # x0, y0, x1, y1 (exclusive)


# Two "product lines": the target bearing and a related source part (wider ring, other lighting)
# used to demonstrate transfer learning across domains.
DOMAINS: dict[str, dict[str, tuple[float, float]]] = {
    "target": {"ring": (6.0, 13.0), "gain": (0.75, 1.15), "level": (0.8, 0.1)},
    "source": {"ring": (4.0, 14.5), "gain": (0.9, 1.3), "level": (0.65, 0.2)},
}


def _ring(rng: np.random.Generator, domain: str) -> tuple[FloatArray, NDArray[np.bool_]]:
    cfg = DOMAINS[domain]
    yy, xx = np.mgrid[:SIZE, :SIZE].astype(np.float64)
    cy, cx = SIZE / 2 + rng.uniform(-1, 1), SIZE / 2 + rng.uniform(-1, 1)
    r = np.hypot(yy - cy, xx - cx)
    ring = (r > cfg["ring"][0]) & (r < cfg["ring"][1])
    bright, dark = cfg["level"]
    return ring.astype(np.float64) * bright + dark, ring


def _box(mask: NDArray[np.bool_]) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def make_sample(rng: np.random.Generator, defect: str | None, domain: str = "target") -> Sample:
    img, ring = _ring(rng, domain)
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    if defect == "scratch":
        y0 = int(rng.integers(6, 26))
        x0 = int(rng.integers(4, 12))
        length = int(rng.integers(8, 16))
        slope = rng.uniform(-0.4, 0.4)
        for i in range(length):
            y, x = round(y0 + slope * i), x0 + i
            if 0 <= y < SIZE and 0 <= x < SIZE:
                mask[y, x] = True
        mask &= ring  # a groove is only visible on the bright surface; label only what's visible
        img[mask] = 0.3
    elif defect == "dent":
        # On the ring (radius 7-12): a dark dent on the dark background would be invisible,
        # i.e. a label the image can't support. (An early version had exactly that bug.)
        ang, rr = rng.uniform(0, 2 * np.pi), rng.uniform(8, 11)
        cy, cx = SIZE / 2 + rr * np.sin(ang), SIZE / 2 + rr * np.cos(ang)
        rad = rng.uniform(1.8, 2.8)
        yy, xx = np.mgrid[:SIZE, :SIZE]
        mask = (np.hypot(yy - cy, xx - cx) < rad) & ring
        img[mask] = 0.05
    elif defect == "crack":
        angle = rng.uniform(0, 2 * np.pi)
        r = 6.0
        for _ in range(9):
            r += 1.0
            angle += rng.uniform(-0.35, 0.35)
            yi = round(SIZE / 2 + r * float(np.sin(angle)))
            xi = round(SIZE / 2 + r * float(np.cos(angle)))
            if 0 <= yi < SIZE and 0 <= xi < SIZE:
                mask[yi, xi] = True
        mask &= ring
        img[mask] = 0.05
    img = convolve2d(img, gaussian_kernel(3, 0.6))
    gain, offset = rng.uniform(*DOMAINS[domain]["gain"]), rng.uniform(-0.08, 0.08)
    img = np.clip(img * gain + offset + rng.normal(0, 0.04, img.shape), 0, 1)
    if defect and not mask.any():  # defect fell entirely off the surface: resample
        return make_sample(rng, defect, domain)
    return Sample(img, defect, _box(mask) if defect else None)


def make_dataset(
    n: int, seed: int = 0, defect_rate: float = 0.5, domain: str = "target"
) -> list[Sample]:
    rng = np.random.default_rng(seed)
    return [
        make_sample(rng, str(rng.choice(DEFECTS)) if rng.random() < defect_rate else None, domain)
        for _ in range(n)
    ]
