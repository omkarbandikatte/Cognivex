"""Loss functions.

* **MSE** for regression: the Gaussian negative log-likelihood up to constants.
* **Cross-entropy** for classification: -log p(correct class). Computed from **logits** with
  log-softmax, never softmax followed by log (log(0) = -inf). Its gradient w.r.t. the logits is
  simply softmax - onehot, which is why it pairs so well with softmax.
* **Binary cross-entropy with logits** uses the stable form max(z, 0) - z y + log(1 + e^{-|z|}).
"""

import numpy as np

from cognivex_ml.nn.autograd import Tensor


def mse(pred: Tensor, target: Tensor) -> Tensor:
    return ((pred - target) ** 2).mean()


def cross_entropy(logits: Tensor, labels: np.ndarray) -> Tensor:
    logp = logits.log_softmax(axis=-1)
    n = logits.shape[0]
    return -(logp[(np.arange(n), labels.astype(int))].mean())


def bce_with_logits(logits: Tensor, target: Tensor) -> Tensor:
    z = logits
    abs_z = z.relu() + (-z).relu()  # |z|, written with differentiable ops
    return (z.relu() - z * target + ((-abs_z).exp() + 1.0).log()).mean()
