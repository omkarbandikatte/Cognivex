import time
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from cognivex_api.modules.rl import agents
from cognivex_api.modules.rl.env import IntArray, InventoryEnv
from cognivex_api.modules.rl.models import BanditArm, BanditExperiment
from cognivex_ml.rl import (
    UCB1,
    EpsilonGreedy,
    ThompsonBernoulli,
    policy_evaluation,
    policy_iteration,
    simulate_regret,
    value_iteration,
)
from cognivex_ml.rl.bandits import BanditPolicy


class RLError(Exception):
    pass


# ---------------------------------------------------------------- bandit experiments
def create_experiment(
    session: Session, tenant_id: int, name: str, arms: list[str]
) -> BanditExperiment:
    if len(set(arms)) != len(arms):
        raise RLError("arm names must be unique")
    exists = session.scalar(
        select(BanditExperiment).where(
            BanditExperiment.tenant_id == tenant_id, BanditExperiment.name == name
        )
    )
    if exists is not None:
        raise RLError(f"experiment {name!r} already exists")
    exp = BanditExperiment(tenant_id=tenant_id, name=name)
    session.add(exp)
    session.flush()
    session.add_all(BanditArm(experiment_id=exp.id, name=a, successes=0, failures=0) for a in arms)
    session.flush()
    return exp


def get_experiment(
    session: Session, tenant_id: int, name: str
) -> tuple[BanditExperiment, list[BanditArm]]:
    exp = session.scalar(
        select(BanditExperiment).where(
            BanditExperiment.tenant_id == tenant_id, BanditExperiment.name == name
        )
    )
    if exp is None:
        raise LookupError(name)
    arms = list(
        session.scalars(
            select(BanditArm).where(BanditArm.experiment_id == exp.id).order_by(BanditArm.id)
        )
    )
    return exp, arms


def assign(arms: list[BanditArm], rng: np.random.Generator) -> str:
    """Thompson sampling from the stored posteriors. Stateless per request: any replica can
    serve it, because the whole bandit state lives in two integers per arm."""
    samples = rng.beta(
        np.array([a.successes + 1 for a in arms]), np.array([a.failures + 1 for a in arms])
    )
    return arms[int(np.argmax(samples))].name


def record_reward(session: Session, arm: BanditArm, reward: int) -> None:
    # Atomic increment in SQL (UPDATE ... SET n = n + 1), not read-modify-write in Python:
    # two concurrent requests would otherwise both read 5 and both write 6, losing a count.
    col = BanditArm.successes if reward else BanditArm.failures
    session.execute(update(BanditArm).where(BanditArm.id == arm.id).values({col: col + 1}))


def summarise(
    arms: list[BanditArm], rng: np.random.Generator, draws: int = 20_000
) -> list[dict[str, Any]]:
    a = np.array([x.successes + 1 for x in arms], dtype=float)
    b = np.array([x.failures + 1 for x in arms], dtype=float)
    p_best = (
        np.bincount(
            rng.beta(a[:, None], b[:, None], (len(arms), draws)).argmax(0), minlength=len(arms)
        )
        / draws
    )
    return [
        {
            "arm": x.name,
            "pulls": x.successes + x.failures,
            "successes": x.successes,
            "posterior_mean": round(float(a[i] / (a[i] + b[i])), 4),
            "credible_95": [
                round(float(beta_dist.ppf(0.025, a[i], b[i])), 4),
                round(float(beta_dist.ppf(0.975, a[i], b[i])), 4),
            ],
            "prob_best": round(float(p_best[i]), 4),
        }
        for i, x in enumerate(arms)
    ]


def simulate(probs: list[float], horizon: int, runs: int, seed: int = 0) -> dict[str, Any]:
    p = np.array(probs, dtype=float)
    k = len(p)
    makers: dict[str, Callable[[], BanditPolicy]] = {
        "epsilon_greedy": lambda: EpsilonGreedy(k, epsilon=0.1),
        "ucb1": lambda: UCB1(k),
        "thompson": lambda: ThompsonBernoulli(k),
    }
    out: dict[str, Any] = {"random": round(float(horizon * (p.max() - p.mean())), 2)}
    for name, make in makers.items():
        curves = np.stack(
            [
                simulate_regret(make(), p, horizon, np.random.default_rng(seed + r))
                for r in range(runs)
            ]
        )
        out[name] = round(float(curves[:, -1].mean()), 2)
    return {"final_regret": out, "horizon": horizon, "runs": runs}


# ---------------------------------------------------------------- inventory control
def train_inventory(
    seed: int = 0, q_episodes: int = 3000, dqn_steps: int = 30_000, ppo_iterations: int = 150
) -> tuple[dict[str, Any], dict[str, Any]]:
    env = InventoryEnv()
    mdp = env.mdp
    timings: dict[str, float] = {}

    t = time.perf_counter()
    V_star, optimal, vi_iters = value_iteration(mdp)
    timings["value_iteration"] = time.perf_counter() - t
    _, pi_policy, pi_iters = policy_iteration(mdp)
    if not np.array_equal(pi_policy, optimal):
        raise RLError("value and policy iteration disagree")

    t = time.perf_counter()
    s_low, s_up = max(
        (policy_evaluation(mdp, env.reorder_policy(a, b)).mean(), a, b)
        for a in range(env.n_states)
        for b in range(a, env.n_states)
    )[1:]
    timings["s_S_search"] = time.perf_counter() - t

    policies: dict[str, IntArray] = {
        "optimal": optimal,
        "s_S": env.reorder_policy(s_low, s_up),
        "order_daily": np.full(env.n_states, round(env.demand_mean), dtype=np.int64),
    }
    learners: dict[str, Callable[[], IntArray]] = {
        "q_learning": lambda: agents.q_learning(
            env, np.random.default_rng(seed), episodes=q_episodes
        ),
        "dqn": lambda: agents.dqn(env, seed, steps=dqn_steps),
        "ppo": lambda: agents.ppo(env, seed, iterations=ppo_iterations),
    }
    for name, fn in learners.items():
        t = time.perf_counter()
        policies[name] = fn()
        timings[name] = time.perf_counter() - t

    mean_opt = float(V_star.mean())
    report = {}
    for name, pol in policies.items():
        V = policy_evaluation(mdp, pol)
        report[name] = {
            "mean_value": round(float(V.mean()), 2),
            "pct_of_optimal": round(float(V.mean()) / mean_opt, 4),
            "worst_state_gap": round(float((V_star - V).max()), 2),
            "policy": pol.tolist(),
            "train_s": round(timings.get(name, 0.0), 3),
        }
    meta = {
        "env": {
            k: getattr(env, k)
            for k in (
                "capacity",
                "max_order",
                "demand_mean",
                "price",
                "unit_cost",
                "fixed_cost",
                "holding",
                "stockout",
                "gamma",
            )
        },
        "value_iteration_sweeps": vi_iters,
        "policy_iteration_iters": pi_iters,
        "value_iteration_s": round(timings["value_iteration"], 4),
        "best_s_S": [s_low, s_up],
        "policies": report,
        "seed": seed,
    }
    return {k: v.tolist() for k, v in policies.items()}, meta
