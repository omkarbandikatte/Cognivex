"""Computer vision from scratch (NumPy)."""

from cognivex_ml.vision.detection import average_precision, iou, nms
from cognivex_ml.vision.diffusion import alpha_bar, linear_beta_schedule, predict_x0, q_sample
from cognivex_ml.vision.filters import (
    bounding_boxes,
    connected_components,
    convolve2d,
    equalize_histogram,
    gaussian_kernel,
    otsu_threshold,
    sobel,
)
from cognivex_ml.vision.ocr import read_text, render_text
from cognivex_ml.vision.video import background_subtract, motion_scores

__all__ = [
    "alpha_bar",
    "average_precision",
    "background_subtract",
    "bounding_boxes",
    "connected_components",
    "convolve2d",
    "equalize_histogram",
    "gaussian_kernel",
    "iou",
    "linear_beta_schedule",
    "motion_scores",
    "nms",
    "otsu_threshold",
    "predict_x0",
    "q_sample",
    "read_text",
    "render_text",
    "sobel",
]
