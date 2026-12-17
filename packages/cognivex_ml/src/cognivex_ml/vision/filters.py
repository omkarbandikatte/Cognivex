"""Classical image processing in NumPy: what OpenCV's cv2.filter2D / GaussianBlur / Sobel /
equalizeHist / threshold(OTSU) / connectedComponents do under the hood.

Images are float arrays in [0, 1], shape (H, W). (OpenCV uses uint8 BGR; convert at the edges.)

* Convolution slides a kernel over the image. Here it is vectorised with a strided window view
  instead of Python loops: O(H W k^2) arithmetic, but in C.
* Gaussian blur suppresses noise before differentiation (derivatives amplify noise).
* Sobel approximates dI/dx and dI/dy; the gradient magnitude highlights edges.
* Otsu picks the threshold that maximises between-class variance of the histogram. No tuning,
  but it assumes a roughly bimodal histogram, and with very unequal class sizes it drifts toward
  the larger class (letting noise specks through). Filter components by minimum area afterwards.
"""

from collections import deque

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def convolve2d(img: FloatArray, kernel: FloatArray, pad: str = "reflect") -> FloatArray:
    """'Same'-size 2-D convolution (kernel flipped, as in the mathematical definition)."""
    kh, kw = kernel.shape
    padded = np.pad(img, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode=pad)  # type: ignore[call-overload]
    windows = sliding_window_view(padded, (kh, kw))
    result: FloatArray = np.einsum("ijkl,kl->ij", windows, kernel[::-1, ::-1])
    return result


def gaussian_kernel(size: int = 5, sigma: float = 1.0) -> FloatArray:
    ax = np.arange(size) - size // 2
    g = np.exp(-(ax**2) / (2 * sigma**2))
    k = np.outer(g, g)
    result: FloatArray = k / k.sum()
    return result


SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])


def sobel(img: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    gx = convolve2d(img, SOBEL_X[::-1, ::-1])  # pre-flip so the result is a correlation
    gy = convolve2d(img, SOBEL_X.T[::-1, ::-1])
    return gx, gy, np.hypot(gx, gy)


def equalize_histogram(img: FloatArray, bins: int = 256) -> FloatArray:
    """Map intensities through the CDF so the output histogram is ~uniform (more contrast)."""
    q = np.clip((img * (bins - 1)).round().astype(int), 0, bins - 1)
    cdf = np.bincount(q.ravel(), minlength=bins).cumsum().astype(np.float64)
    cdf_min = cdf[cdf > 0].min()  # first occupied bin maps to 0 (standard formula)
    cdf = np.clip((cdf - cdf_min) / max(cdf.max() - cdf_min, 1.0), 0.0, 1.0)
    result: FloatArray = cdf[q]
    return result


def otsu_threshold(img: FloatArray, bins: int = 256) -> float:
    hist, edges = np.histogram(img, bins=bins, range=(0.0, 1.0))
    p = hist / hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_t * w0 - mu) ** 2 / (w0 * (1 - w0))
    if not np.isfinite(between).any():  # constant image: no split exists
        return float(img.min())
    return float(centers[int(np.nanargmax(between))])


def connected_components(mask: NDArray[np.bool_], connectivity: int = 4) -> tuple[IntArray, int]:
    """Labelling by BFS. Label 0 = background, then 1..n.

    4-connectivity (edge neighbours) splits thin diagonal structures, like a 1-px crack, into
    single pixels; 8-connectivity (edges + corners) keeps them whole.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        steps += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    labels = np.zeros(mask.shape, dtype=np.int64)
    n = 0
    h, w = mask.shape
    for y, x in zip(*np.nonzero(mask), strict=True):
        if labels[y, x]:
            continue
        n += 1
        labels[y, x] = n
        q = deque([(int(y), int(x))])
        while q:
            cy, cx = q.popleft()
            for dy, dx in steps:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = n
                    q.append((ny, nx))
    return labels, n


def bounding_boxes(
    labels: IntArray, n: int, min_area: int = 1
) -> list[tuple[int, int, int, int, int]]:
    """(x0, y0, x1, y1, area) per component, x1/y1 exclusive."""
    boxes = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(labels == k)
        if len(ys) >= min_area:
            boxes.append(
                (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, len(ys))
            )
    return boxes
