"""Video basics: a video is a (T, H, W) tensor of frames.

Frame differencing |I_t - I_{t-1}| > tau flags moving pixels: cheap motion detection for
"is anything happening on the line camera?". Background subtraction keeps a running average
background B <- (1 - a) B + a I_t and compares frames against it, which tolerates slow lighting
changes. Deep video models add temporal convolutions/attention, or sample key frames and reuse
an image model.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def motion_scores(frames: FloatArray, threshold: float = 0.1) -> FloatArray:
    diffs = np.abs(np.diff(frames, axis=0)) > threshold
    result: FloatArray = diffs.mean(axis=(1, 2))
    return result


def background_subtract(
    frames: FloatArray, alpha: float = 0.05, threshold: float = 0.15
) -> NDArray[np.bool_]:
    bg = frames[0].copy()
    masks = np.zeros(frames.shape, dtype=bool)
    for t, frame in enumerate(frames):
        masks[t] = np.abs(frame - bg) > threshold
        bg = (1 - alpha) * bg + alpha * frame
    return masks
