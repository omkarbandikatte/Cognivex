"""Policy-gradient building blocks (used by REINFORCE and PPO).

Policy gradient theorem:  grad J(theta) = E[ sum_t grad log pi(a_t|s_t) * A_t ].
Increase the log-probability of actions in proportion to how much better than expected they
turned out (the advantage A). Subtracting a baseline b(s) leaves the gradient unbiased
(E[grad log pi * b(s)] = 0) but can cut variance enormously.
"""

import numpy as np

FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]


def discounted_returns(rewards: FloatArray, gamma: float) -> FloatArray:
    """G_t = r_t + gamma * G_{t+1}, computed backwards in O(T)."""
    out = np.zeros_like(rewards, dtype=np.float64)
    g = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = float(rewards[t]) + gamma * g
        out[t] = g
    return out


def gae(
    rewards: FloatArray,
    values: FloatArray,
    last_value: float,
    gamma: float,
    lam: float,
    dones: FloatArray | None = None,
) -> FloatArray:
    """Generalised Advantage Estimation (Schulman et al., 2016).

    delta_t = r_t + gamma V(s_{t+1}) - V(s_t);  A_t = sum_k (gamma lam)^k delta_{t+k}
    lam = 0: one-step TD advantage (low variance, biased by V). lam = 1: Monte-Carlo return
    minus V (unbiased, high variance). `dones` cuts bootstrapping at episode ends.
    """
    T = len(rewards)
    dones = np.zeros(T) if dones is None else dones
    adv = np.zeros(T)
    nxt_v, running = last_value, 0.0
    for t in range(T - 1, -1, -1):
        mask = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * nxt_v * mask - values[t]
        running = delta + gamma * lam * mask * running
        adv[t] = running
        nxt_v = values[t]
    return adv


def ppo_clip_objective(ratio: FloatArray, advantage: FloatArray, eps: float = 0.2) -> FloatArray:
    """L = min(r A, clip(r, 1-eps, 1+eps) A), with r = pi_new / pi_old.

    The min makes it a pessimistic bound: once the new policy moved more than eps in the
    advantageous direction, the gradient is zero, so a batch can't push the policy too far
    from the one that collected it (a cheap stand-in for TRPO's KL trust region)."""
    out: FloatArray = np.minimum(ratio * advantage, np.clip(ratio, 1 - eps, 1 + eps) * advantage)
    return out
