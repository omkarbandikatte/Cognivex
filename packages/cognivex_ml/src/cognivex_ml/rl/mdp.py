"""Tabular Markov decision processes: dynamic programming and model-free control.

An MDP is (S, A, P, R, gamma): P[s, a, s'] transition probabilities, R[s, a] expected reward.
Bellman optimality:  V*(s) = max_a [ R(s,a) + gamma * sum_s' P(s'|s,a) V*(s') ].
The Bellman operator is a gamma-contraction in the max-norm, so value iteration converges to
the unique fixed point from any start, with error shrinking by gamma per sweep.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]
IntArray = np.ndarray[tuple[int, ...], np.dtype[np.int64]]
StepFn = Callable[[int, int, np.random.Generator], tuple[int, float, bool]]


@dataclass(frozen=True)
class TabularMDP:
    P: FloatArray  # (S, A, S)
    R: FloatArray  # (S, A)
    gamma: float

    def __post_init__(self) -> None:
        if not np.allclose(self.P.sum(axis=2), 1.0):
            raise ValueError("each P[s, a] must be a probability distribution")
        if not 0 <= self.gamma < 1:
            raise ValueError("gamma must be in [0, 1) for a discounted MDP")

    @property
    def n_states(self) -> int:
        return int(self.P.shape[0])

    def q_values(self, V: FloatArray) -> FloatArray:
        q: FloatArray = self.R + self.gamma * self.P @ V
        return q


def value_iteration(
    mdp: TabularMDP, tol: float = 1e-8, max_iter: int = 10_000
) -> tuple[FloatArray, IntArray, int]:
    V = np.zeros(mdp.n_states)
    for it in range(1, max_iter + 1):
        V_new = mdp.q_values(V).max(axis=1)
        if np.abs(V_new - V).max() < tol:
            V = V_new
            return V, mdp.q_values(V).argmax(axis=1), it
        V = V_new
    raise RuntimeError("value iteration did not converge")


def policy_evaluation(mdp: TabularMDP, policy: IntArray) -> FloatArray:
    """Exact V^pi by solving the linear system (I - gamma P_pi) V = R_pi in O(S^3)."""
    idx = np.arange(mdp.n_states)
    P_pi, R_pi = mdp.P[idx, policy], mdp.R[idx, policy]
    V: FloatArray = np.linalg.solve(np.eye(mdp.n_states) - mdp.gamma * P_pi, R_pi)
    return V


def policy_iteration(mdp: TabularMDP, max_iter: int = 1000) -> tuple[FloatArray, IntArray, int]:
    """Evaluate, then improve greedily; stops when the policy is stable. Each improvement is
    monotone (policy improvement theorem) and there are finitely many policies, so it
    terminates, usually in a handful of iterations."""
    policy = np.zeros(mdp.n_states, dtype=np.int64)
    for it in range(1, max_iter + 1):
        V = policy_evaluation(mdp, policy)
        q = mdp.q_values(V)
        # keep the current action on ties, so the loop can't cycle between equal actions
        better = q.max(axis=1) > q[np.arange(mdp.n_states), policy] + 1e-12
        if not better.any():
            return V, policy, it
        policy = np.where(better, q.argmax(axis=1), policy)
    raise RuntimeError("policy iteration did not converge")


def td_control(
    step: StepFn,
    n_states: int,
    n_actions: int,
    start: Callable[[np.random.Generator], int],
    episodes: int,
    rng: np.random.Generator,
    gamma: float,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    max_steps: int = 100,
    method: str = "q_learning",
) -> FloatArray:
    """Model-free TD control from sampled transitions.

    Q-learning (off-policy):  target = r + gamma * max_a' Q(s', a')
    SARSA (on-policy):        target = r + gamma * Q(s', a')  with a' the action actually taken
    Q-learning learns the greedy policy's values while exploring; SARSA learns the value of the
    exploring policy itself (safer near cliffs, slightly worse greedy policy).
    """
    if method not in {"q_learning", "sarsa"}:
        raise ValueError(method)
    Q = np.zeros((n_states, n_actions))

    def act(s: int) -> int:
        return int(rng.integers(n_actions)) if rng.random() < epsilon else int(np.argmax(Q[s]))

    for _ in range(episodes):
        s = start(rng)
        a = act(s)
        for _ in range(max_steps):
            s2, r, done = step(s, a, rng)
            a2 = act(s2)
            nxt = 0.0 if done else (Q[s2].max() if method == "q_learning" else Q[s2, a2])
            Q[s, a] += alpha * (r + gamma * nxt - Q[s, a])
            if done:
                break
            s, a = s2, a2
    return Q
