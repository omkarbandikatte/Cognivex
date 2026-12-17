"""Model compression and alignment objectives.

**Int8 quantisation** (symmetric, per output channel): scale = max|w| / 127, q = round(w / scale).
Storage drops 4x vs float32, and the error per weight is at most scale / 2. Per-channel scales
keep one outlier row from destroying the precision of every other row.

**Knowledge distillation:** the student matches the teacher's *softened* distribution,
KL(softmax(t/T) || softmax(s/T)) * T^2. The "dark knowledge" (which wrong answers are nearly
right) carries more signal than hard labels.

**DPO** (Direct Preference Optimisation): given a prompt with a chosen answer y_w and a rejected
answer y_l, increase the policy's log-ratio margin over a frozen reference model:
    L = -log sigmoid( beta * [(log pi(y_w) - log ref(y_w)) - (log pi(y_l) - log ref(y_l))] )
It gives RLHF-like preference tuning without training a reward model or running PPO.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def quantize_int8(w: FloatArray) -> tuple[NDArray[np.int8], FloatArray]:
    scale = np.abs(w).max(axis=1, keepdims=True) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize_int8(q: NDArray[np.int8], scale: FloatArray) -> FloatArray:
    result: FloatArray = q.astype(np.float64) * scale
    return result


def _log_softmax(x: FloatArray) -> FloatArray:
    z = x - x.max(-1, keepdims=True)
    result: FloatArray = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return result


def distillation_loss(
    student_logits: FloatArray, teacher_logits: FloatArray, T: float = 2.0
) -> float:
    ls, lt = _log_softmax(student_logits / T), _log_softmax(teacher_logits / T)
    kl = (np.exp(lt) * (lt - ls)).sum(-1).mean()
    return float(kl * T * T)


def dpo_loss(
    pi_chosen: float, pi_rejected: float, ref_chosen: float, ref_rejected: float, beta: float = 0.1
) -> float:
    margin = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
    return float(np.logaddexp(0.0, -margin))  # -log sigmoid(margin), stable
