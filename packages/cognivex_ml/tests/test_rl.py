from collections.abc import Callable

import numpy as np
import pytest

from cognivex_ml.rl import (
    UCB1,
    EpsilonGreedy,
    TabularMDP,
    ThompsonBernoulli,
    discounted_returns,
    gae,
    policy_evaluation,
    policy_iteration,
    ppo_clip_objective,
    simulate_regret,
    td_control,
    value_iteration,
)
from cognivex_ml.rl.bandits import BanditPolicy

N, SLIP, GAMMA = 6, 0.1, 0.9  # corridor: state N-1 is the absorbing goal


def corridor() -> TabularMDP:
    P = np.zeros((N, 2, N))
    R = np.zeros((N, 2))
    for s in range(N - 1):
        for a, move in ((0, -1), (1, 1)):
            intended, other = min(max(s + move, 0), N - 1), min(max(s - move, 0), N - 1)
            P[s, a, intended] += 1 - SLIP
            P[s, a, other] += SLIP
            R[s, a] = (1 - SLIP) * (intended == N - 1) + SLIP * (other == N - 1)
    P[N - 1, :, N - 1] = 1.0  # absorbing, no reward
    return TabularMDP(P, R, GAMMA)


def step(s: int, a: int, rng: np.random.Generator) -> tuple[int, float, bool]:
    move = (1 if a == 1 else -1) * (-1 if rng.random() < SLIP else 1)
    s2 = min(max(s + move, 0), N - 1)
    return s2, float(s2 == N - 1), s2 == N - 1


def test_value_and_policy_iteration_agree_and_satisfy_bellman() -> None:
    mdp = corridor()
    V, pi, vi_iters = value_iteration(mdp)
    V2, pi2, pi_iters = policy_iteration(mdp)
    assert np.allclose(V, V2, atol=1e-6)
    assert (pi[: N - 1] == 1).all() and (pi2[: N - 1] == 1).all()  # always walk right
    assert np.abs(mdp.q_values(V).max(axis=1) - V).max() < 1e-6  # Bellman fixed point
    assert pi_iters < vi_iters  # PI: few expensive iterations; VI: many cheap sweeps
    assert np.allclose(policy_evaluation(mdp, pi), V, atol=1e-6)
    left = policy_evaluation(mdp, np.zeros(N, dtype=np.int64))
    assert (left[: N - 1] < V[: N - 1]).all()  # a worse policy is worse everywhere


def test_mdp_validation() -> None:
    with pytest.raises(ValueError, match="probability"):
        TabularMDP(np.ones((2, 1, 2)), np.zeros((2, 1)), 0.9)
    with pytest.raises(ValueError, match="gamma"):
        TabularMDP(corridor().P, corridor().R, 1.0)


@pytest.mark.parametrize("method", ["q_learning", "sarsa"])
def test_td_control_learns_optimal_policy(method: str) -> None:
    rng = np.random.default_rng(0)
    Q = td_control(step, N, 2, lambda r: int(r.integers(N - 1)), 600, rng, GAMMA, method=method)
    assert (Q[: N - 1].argmax(axis=1) == 1).all()
    V, _, _ = value_iteration(corridor())
    if method == "q_learning":  # off-policy: estimates approach V* itself
        assert np.abs(Q[: N - 1].max(axis=1) - V[: N - 1]).max() < 0.1


def test_bandit_regret_ordering() -> None:
    probs = np.array([0.05, 0.10, 0.12, 0.08])
    T, runs = 3000, 8
    makers: dict[str, Callable[[], BanditPolicy]] = {
        "eps": lambda: EpsilonGreedy(4, epsilon=0.1),
        "ucb": lambda: UCB1(4),
        "ts": lambda: ThompsonBernoulli(4),
    }
    final = {
        name: np.mean(
            [simulate_regret(make(), probs, T, np.random.default_rng(i))[-1] for i in range(runs)]
        )
        for name, make in makers.items()
    }
    random_regret = T * (probs.max() - probs.mean())
    assert all(v < random_regret for v in final.values())
    assert final["ts"] < final["eps"]  # constant epsilon never stops paying for exploration


def test_returns_and_gae() -> None:
    r = np.array([1.0, 0.0, 2.0])
    assert np.allclose(discounted_returns(r, 0.5), [1.5, 1.0, 2.0])
    # lam=1, V=0: GAE equals the discounted return; lam=0: the one-step TD error
    assert np.allclose(gae(r, np.zeros(3), 0.0, 0.5, 1.0), discounted_returns(r, 0.5))
    v = np.array([0.5, 0.2, 0.1])
    assert np.allclose(gae(r, v, 0.3, 0.9, 0.0), r + 0.9 * np.array([0.2, 0.1, 0.3]) - v)
    cut = gae(r, v, 99.0, 0.9, 0.95, dones=np.array([0.0, 0.0, 1.0]))
    assert cut[2] == pytest.approx(2.0 - 0.1)  # no bootstrapping past the episode end


def test_ppo_clip() -> None:
    ratio = np.array([0.5, 1.0, 1.5, 1.5, 0.5])
    adv = np.array([1.0, 1.0, 1.0, -1.0, -1.0])
    # gains are capped at 1+eps for good actions; losses for bad actions are not softened
    assert np.allclose(ppo_clip_objective(ratio, adv, 0.2), [0.5, 1.0, 1.2, -1.5, -0.8])
