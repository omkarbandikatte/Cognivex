"""Multi-armed bandits: explore vs exploit with K arms of unknown reward.

Regret after T pulls = sum_t (mu* - mu_{a_t}). Random play has linear regret; good algorithms
have logarithmic regret (Lai-Robbins lower bound: no algorithm does better than O(log T)).
"""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]


class BanditPolicy(Protocol):
    def select(self, rng: np.random.Generator) -> int: ...
    def update(self, arm: int, reward: float) -> None: ...


@dataclass
class _Counts:
    n_arms: int
    counts: FloatArray = field(init=False)
    values: FloatArray = field(init=False)

    def __post_init__(self) -> None:
        self.counts = np.zeros(self.n_arms)
        self.values = np.zeros(self.n_arms)

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]  # incremental mean


@dataclass
class EpsilonGreedy(_Counts):
    """Exploit the best estimate; explore uniformly with probability epsilon. Constant epsilon
    keeps exploring forever, so regret grows linearly (epsilon * T * average gap)."""

    epsilon: float = 0.1

    def select(self, rng: np.random.Generator) -> int:
        if rng.random() < self.epsilon or self.counts.min() == 0:
            return int(rng.integers(self.n_arms))
        return int(np.argmax(self.values))


@dataclass
class UCB1(_Counts):
    """Optimism under uncertainty: pick argmax mean + sqrt(2 ln t / n). Rarely tried arms get a
    large bonus; the bonus shrinks as evidence accumulates. Regret O(sum_i ln T / gap_i)."""

    def select(self, rng: np.random.Generator) -> int:
        untried = np.flatnonzero(self.counts == 0)
        if untried.size:
            return int(untried[0])
        t = self.counts.sum()
        return int(np.argmax(self.values + np.sqrt(2 * np.log(t) / self.counts)))


@dataclass
class ThompsonBernoulli:
    """Bayesian: keep a Beta(alpha, beta) posterior per arm, sample a plausible rate from each and
    play the best sample. Arms are chosen with the probability they are optimal (probability
    matching). Beta is conjugate to Bernoulli, so the update is just counting."""

    n_arms: int
    alpha: FloatArray = field(init=False)
    beta: FloatArray = field(init=False)

    def __post_init__(self) -> None:
        self.alpha = np.ones(self.n_arms)  # Beta(1,1) = uniform prior
        self.beta = np.ones(self.n_arms)

    def select(self, rng: np.random.Generator) -> int:
        return int(np.argmax(rng.beta(self.alpha, self.beta)))

    def update(self, arm: int, reward: float) -> None:
        self.alpha[arm] += reward
        self.beta[arm] += 1 - reward


def simulate_regret(
    policy: BanditPolicy, probs: FloatArray, horizon: int, rng: np.random.Generator
) -> FloatArray:
    """Cumulative pseudo-regret on Bernoulli arms with success probabilities `probs`."""
    best = float(probs.max())
    regret = np.empty(horizon)
    total = 0.0
    for t in range(horizon):
        arm = policy.select(rng)
        policy.update(arm, float(rng.random() < probs[arm]))
        total += best - float(probs[arm])
        regret[t] = total
    return regret
