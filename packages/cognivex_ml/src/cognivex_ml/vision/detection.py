"""Detection building blocks: IoU, non-maximum suppression and average precision.

* IoU = area(A and B) / area(A or B). Used to match predictions to ground truth (IoU >= 0.5 = hit)
  and to suppress duplicates.
* NMS: sort boxes by score; keep the best, drop every remaining box overlapping it above a
  threshold; repeat. Detectors emit many overlapping candidates per object.
* AP: rank predictions by confidence, mark each TP/FP by greedy IoU matching, integrate the
  precision-recall curve (all-point interpolation, as in PASCAL VOC 2010+). mAP averages AP
  over classes (COCO also averages over IoU thresholds 0.5:0.95).
"""

import numpy as np
from numpy.typing import NDArray

Box = tuple[float, float, float, float]  # x0, y0, x1, y1


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: list[Box], scores: list[float], threshold: float = 0.5) -> list[int]:
    order = list(np.argsort(-np.asarray(scores), kind="stable"))
    keep: list[int] = []
    while order:
        best = int(order.pop(0))
        keep.append(best)
        order = [i for i in order if iou(boxes[best], boxes[int(i)]) < threshold]
    return keep


def average_precision(
    preds: list[tuple[int, Box, float]], gts: dict[int, list[Box]], iou_threshold: float = 0.5
) -> float:
    """preds: (image_id, box, score). gts: image_id -> boxes (single class)."""
    n_gt = sum(len(b) for b in gts.values())
    if n_gt == 0:
        return 0.0
    used = {img: [False] * len(b) for img, b in gts.items()}
    tp: list[float] = []
    for img, box, _ in sorted(preds, key=lambda p: -p[2]):
        cands = gts.get(img, [])
        ious = [iou(box, g) for g in cands]
        j = int(np.argmax(ious)) if ious else -1
        if j >= 0 and ious[j] >= iou_threshold and not used[img][j]:
            used[img][j] = True
            tp.append(1.0)
        else:
            tp.append(0.0)
    tps = np.cumsum(tp)
    recall = tps / n_gt
    precision = tps / np.arange(1, len(tp) + 1)
    r: NDArray[np.float64] = np.concatenate([[0.0], recall, [1.0]])
    p: NDArray[np.float64] = np.concatenate([[1.0], precision, [0.0]])
    for i in range(len(p) - 2, -1, -1):  # precision envelope (monotone non-increasing)
        p[i] = max(p[i], p[i + 1])
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))
