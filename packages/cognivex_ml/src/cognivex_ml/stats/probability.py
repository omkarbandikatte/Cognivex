"""Bayes' theorem, applied to classifiers and alerts.

P(H | E) = P(E | H) P(H) / P(E), with P(E) = P(E | H) P(H) + P(E | not H) P(not H).

The key lesson: with a rare condition (low prior), even an accurate detector produces mostly
false alarms. That is why precision collapses on imbalanced data.
"""


def _check_prob(name: str, p: float) -> None:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must be a probability in [0, 1], got {p}")


def bayes_posterior(prior: float, likelihood: float, false_positive_rate: float) -> float:
    """P(H | positive) given P(H), P(positive | H) and P(positive | not H)."""
    for name, p in (
        ("prior", prior),
        ("likelihood", likelihood),
        ("false_positive_rate", false_positive_rate),
    ):
        _check_prob(name, p)
    evidence = likelihood * prior + false_positive_rate * (1.0 - prior)
    if evidence == 0.0:
        raise ValueError("P(evidence) is zero; posterior undefined")
    return likelihood * prior / evidence


def precision_from_rates(prevalence: float, recall: float, false_positive_rate: float) -> float:
    """Precision of a classifier = P(actually positive | predicted positive).

    This is the same formula as `bayes_posterior`, written in ML vocabulary:
    prevalence = prior, recall (TPR) = likelihood.
    """
    return bayes_posterior(prevalence, recall, false_positive_rate)
