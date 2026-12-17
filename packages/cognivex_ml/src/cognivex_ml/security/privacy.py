"""Privacy: differential privacy mechanisms and a membership-inference attack.

Differential privacy (DP): a randomised algorithm M is eps-DP if for any two datasets D, D'
differing in ONE person and any output set S:  P[M(D) in S] <= e^eps * P[M(D') in S].
Whatever an attacker knows, your participation changes the output distribution by at most a
factor e^eps. Smaller eps = more privacy = more noise.
"""

import math

import numpy as np
from scipy.stats import rankdata

FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]


def laplace_mechanism(
    value: float, sensitivity: float, epsilon: float, rng: np.random.Generator
) -> float:
    """Add Laplace(sensitivity / eps) noise -> eps-DP. Sensitivity = the most one person can
    change the true answer (1 for a count; the clipping bound for a sum)."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    return value + float(rng.laplace(0.0, sensitivity / epsilon))


def gaussian_sigma(sensitivity: float, epsilon: float, delta: float) -> float:
    """Classic (eps, delta)-DP Gaussian mechanism for eps < 1:
    sigma = sensitivity * sqrt(2 ln(1.25 / delta)) / eps. delta = small chance of failure."""
    if not 0 < epsilon < 1:
        raise ValueError("this bound holds for 0 < epsilon < 1")
    return sensitivity * math.sqrt(2 * math.log(1.25 / delta)) / epsilon


def dp_mean(
    x: FloatArray, lower: float, upper: float, epsilon: float, rng: np.random.Generator
) -> float:
    """Clip each value to [lower, upper] (bounding sensitivity), then spend eps/2 on the noisy
    sum and eps/2 on the noisy count (sequential composition: budgets add up)."""
    clipped = np.clip(x, lower, upper)
    s = laplace_mechanism(float(clipped.sum()), max(abs(lower), abs(upper)), epsilon / 2, rng)
    n = laplace_mechanism(float(len(x)), 1.0, epsilon / 2, rng)
    return s / max(n, 1.0)


def randomized_response(
    truth: np.ndarray[tuple[int, ...], np.dtype[np.bool_]], p_truth: float, rng: np.random.Generator
) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]]:
    """Each person answers truthfully with probability p, otherwise flips a fair coin.
    eps = ln( (p + (1-p)/2) / ((1-p)/2) ). Privacy happens on the user's device: no one,
    including us, ever sees true answers."""
    honest = rng.random(len(truth)) < p_truth
    coin = rng.random(len(truth)) < 0.5
    out: np.ndarray[tuple[int, ...], np.dtype[np.bool_]] = np.where(honest, truth, coin)
    return out


def estimate_from_randomized(
    answers: np.ndarray[tuple[int, ...], np.dtype[np.bool_]], p_truth: float
) -> float:
    """Unbiased estimate of the true 'yes' rate: E[yes] = p * pi + (1 - p) / 2."""
    return float((answers.mean() - (1 - p_truth) / 2) / p_truth)


def membership_inference_auc(loss_members: FloatArray, loss_nonmembers: FloatArray) -> float:
    """Loss-threshold attack (Yeom et al., 2018): training examples tend to have lower loss.
    AUC of 'score = -loss' separating members from non-members; 0.5 = no leakage."""
    scores = np.concatenate([-loss_members, -loss_nonmembers])
    labels = np.concatenate([np.ones(len(loss_members)), np.zeros(len(loss_nonmembers))])
    ranks = rankdata(scores)  # average ranks for ties (plain argsort ranks gave AUC 0.33, not
    # 0.5, for identical losses)
    n1, n0 = labels.sum(), len(labels) - labels.sum()
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))  # Mann-Whitney U
