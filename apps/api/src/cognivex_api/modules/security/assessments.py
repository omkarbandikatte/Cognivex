"""Model assessments: fairness of the churn model and adversarial robustness of the vision CNN."""

from typing import Any

import numpy as np
import torch
from torch import nn

from cognivex_api.modules.features.service import FEATURE_COLUMNS
from cognivex_api.modules.insights import churn
from cognivex_api.modules.vision.models import SmallCNN
from cognivex_api.modules.vision.service import _normalise
from cognivex_api.modules.vision.synth import make_dataset
from cognivex_ml.security import group_report, summary


def churn_fairness(model: Any, data: Any, threshold: float = 0.5) -> dict[str, Any]:
    """Group metrics by customer segment and region on the forward holdout. Churn scores drive
    retention offers, so unequal error rates mean some groups get fewer offers."""
    X = data[FEATURE_COLUMNS + churn.CATEGORICAL]
    y = data["churned"].to_numpy(float)
    score = model.predict_proba(X)[:, 1]
    pred = (score >= threshold).astype(float)
    out: dict[str, Any] = {"threshold": threshold, "n": len(y)}
    for attr in churn.CATEGORICAL:
        groups = group_report(y, pred, score, data[attr].astype(str).to_numpy())
        out[attr] = {"groups": groups, "summary": summary(groups)}
    return out


def vision_robustness(
    artefact: dict[str, Any],
    epsilons: tuple[float, ...] = (0.0, 0.02, 0.05, 0.1),
    n: int = 300,
    pgd_steps: int = 10,
    seed: int = 7,
) -> dict[str, Any]:
    """Accuracy of the defect classifier under FGSM and PGD (L-inf perturbations)."""
    model = SmallCNN()
    model.load_state_dict(artefact["cnn_state"])
    model.eval()
    samples = make_dataset(n, seed=seed)
    x0 = torch.tensor(np.stack([_normalise(s.image) for s in samples]), dtype=torch.float32)[
        :, None
    ]
    y = torch.tensor([int(s.defect is not None) for s in samples])
    loss_fn = nn.CrossEntropyLoss()

    def grad(x: torch.Tensor) -> torch.Tensor:
        x = x.clone().requires_grad_(True)
        loss = loss_fn(model(x), y)
        g: torch.Tensor = torch.autograd.grad(loss, x)[0]
        return g

    def acc(x: torch.Tensor) -> float:
        with torch.no_grad():
            return round(float((model(x).argmax(1) == y).float().mean()), 4)

    rows = []
    for eps in epsilons:
        # inputs are robustly normalised (5th-95th percentile -> 0-1), so eps is a fraction of
        # the image's contrast range; no clamping because normalised pixels exceed [0, 1]
        fgsm_x = x0 + eps * grad(x0).sign()
        xa = x0.clone()
        for _ in range(pgd_steps):
            xa = xa + 2.5 * eps / pgd_steps * grad(xa).sign()
            xa = x0 + (xa - x0).clamp(-eps, eps)  # project into the L-inf ball
        rows.append({"epsilon": eps, "clean": acc(x0), "fgsm": acc(fgsm_x), "pgd": acc(xa)})
    return {
        "n": n,
        "pgd_steps": pgd_steps,
        "results": rows,
        "note": "epsilon = max change per pixel as a fraction of the image's 5-95% contrast range",
    }
