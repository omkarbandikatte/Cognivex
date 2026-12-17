"""Group fairness metrics for a binary classifier.

Different definitions conflict: with different base rates across groups, a classifier can't
be calibrated AND have equal false-positive AND false-negative rates (Kleinberg et al. 2016;
Chouldechova 2017). Choosing a metric is a policy decision; report several and explain.
"""

from typing import Any

import numpy as np

FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]


def group_report(
    y: FloatArray, pred: FloatArray, score: FloatArray, group: np.ndarray[Any, Any]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for g in sorted(set(group.tolist())):
        m = group == g
        yt, yp = y[m], pred[m]
        pos, neg = yt == 1, yt == 0
        out[str(g)] = {
            "n": int(m.sum()),
            "base_rate": round(float(yt.mean()), 4),
            "selection_rate": round(float(yp.mean()), 4),  # P(pred = 1 | group)
            "tpr": round(float(yp[pos].mean()), 4) if pos.any() else None,  # equal opportunity
            "fpr": round(float(yp[neg].mean()), 4) if neg.any() else None,
            "mean_score": round(float(score[m].mean()), 4),  # calibration-in-the-large:
        }  # compare mean predicted probability with base_rate
    return out


def summary(groups: dict[str, Any]) -> dict[str, float]:
    sel = [g["selection_rate"] for g in groups.values()]
    tpr = [g["tpr"] for g in groups.values() if g["tpr"] is not None]
    fpr = [g["fpr"] for g in groups.values() if g["fpr"] is not None]
    cal = [abs(g["mean_score"] - g["base_rate"]) for g in groups.values()]
    return {
        "demographic_parity_difference": round(max(sel) - min(sel), 4),
        # the "four-fifths rule": < 0.8 is a common red flag in hiring/lending audits
        "disparate_impact_ratio": round(min(sel) / max(sel), 4) if max(sel) > 0 else 1.0,
        "equal_opportunity_difference": round(max(tpr) - min(tpr), 4) if tpr else 0.0,
        "equalized_odds_difference": round(max(max(tpr) - min(tpr), max(fpr) - min(fpr)), 4)
        if tpr and fpr
        else 0.0,
        "max_calibration_gap": round(max(cal), 4),
    }
