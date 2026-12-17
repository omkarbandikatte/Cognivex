from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cognivex_api.modules.rl.env import InventoryEnv
from cognivex_api.modules.warehouse.seed import SeededTenant
from cognivex_ml.rl import policy_evaluation, value_iteration


def _h(t: dict[str, SeededTenant], role: str, slug: str = "helio") -> dict[str, str]:
    return {"X-API-Key": t[slug].keys[role]}


def test_inventory_optimum_is_a_reorder_point_policy() -> None:
    env = InventoryEnv()
    V, pi, _ = value_iteration(env.mdp)
    below = np.flatnonzero(pi > 0)
    s_low, s_up = int(below.max()) + 1, int(below[0] + pi[below[0]])
    assert (pi[below] + below == s_up).all()  # order UP TO the same level S ...
    assert (pi[s_low:] == 0).all()  # ... only when stock is below s (Scarf's theorem)
    assert np.allclose(policy_evaluation(env.mdp, env.reorder_policy(s_low, s_up)), V)
    assert np.allclose(env.mdp.P.sum(2), 1.0)


def test_experiment_lifecycle(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    body = {"name": "banner-test", "arms": ["spring", "summer", "free-shipping"]}
    assert (
        client.post("/v1/rl/experiments", json=body, headers=_h(tenants, "viewer")).status_code
        == 403
    )
    assert (
        client.post("/v1/rl/experiments", json=body, headers=_h(tenants, "analyst")).status_code
        == 201
    )
    assert (
        client.post("/v1/rl/experiments", json=body, headers=_h(tenants, "analyst")).status_code
        == 409
    )
    bad = {"name": "x", "arms": ["a", "a"]}
    assert (
        client.post("/v1/rl/experiments", json=bad, headers=_h(tenants, "analyst")).status_code
        == 409
    )
    assert (
        client.post(
            "/v1/rl/experiments",
            json={"name": "Bad Name!", "arms": ["a", "b"]},
            headers=_h(tenants, "analyst"),
        ).status_code
        == 422
    )

    rates = {"spring": 0.04, "summer": 0.06, "free-shipping": 0.15}
    rng = np.random.default_rng(0)
    h = _h(tenants, "viewer")
    pulls = {a: 0 for a in rates}
    # 800 visitors: with 400, P(best) <= 0.9 in 28% of 200 simulated seeds (a flaky test);
    # with 800 it never fell below 0.83, so the bound below holds by a wide margin.
    for _ in range(800):  # a simulated traffic loop: assign, observe, report
        arm = client.post("/v1/rl/experiments/banner-test/assign", headers=h).json()["arm"]
        pulls[arm] += 1
        r = client.post(
            "/v1/rl/experiments/banner-test/reward",
            json={"arm": arm, "reward": int(rng.random() < rates[arm])},
            headers=h,
        )
        assert r.status_code == 204
    assert max(pulls, key=lambda a: pulls[a]) == "free-shipping"  # traffic shifts to the winner
    summary = {
        a["arm"]: a for a in client.get("/v1/rl/experiments/banner-test", headers=h).json()["arms"]
    }
    assert sum(a["pulls"] for a in summary.values()) == 800  # no lost updates
    assert summary["free-shipping"]["prob_best"] > 0.75
    lo, hi = summary["free-shipping"]["credible_95"]
    assert lo < summary["free-shipping"]["posterior_mean"] < hi
    assert (
        client.post(
            "/v1/rl/experiments/banner-test/reward", json={"arm": "nope", "reward": 1}, headers=h
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v1/rl/experiments/banner-test/reward", json={"arm": "spring", "reward": 5}, headers=h
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/v1/rl/experiments/banner-test", headers=_h(tenants, "viewer", "orbit")
        ).status_code
        == 404
    )


def test_bandit_simulation(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    r = client.post(
        "/v1/rl/bandits/simulate",
        json={"probs": [0.05, 0.1, 0.12], "horizon": 3000, "runs": 5},
        headers=_h(tenants, "analyst"),
    ).json()["final_regret"]
    assert r["thompson"] < r["epsilon_greedy"] < r["random"] and r["ucb1"] < r["random"]
    assert (
        client.post(
            "/v1/rl/bandits/simulate", json={"probs": [0.5, 1.5]}, headers=_h(tenants, "analyst")
        ).status_code
        == 422
    )


@pytest.fixture(scope="module")
def inventory(client: TestClient, tenants: dict[str, SeededTenant]) -> dict[str, Any]:
    body = {"q_episodes": 3000, "dqn_steps": 8000, "ppo_iterations": 60}
    r = client.post("/v1/rl/inventory/train", json=body, headers=_h(tenants, "admin"))
    assert r.status_code == 201, r.text
    meta: dict[str, Any] = r.json()["meta"]
    return meta


def test_inventory_training(inventory: dict[str, Any]) -> None:
    pol = inventory["policies"]
    assert pol["optimal"]["pct_of_optimal"] == 1.0 and pol["s_S"][
        "pct_of_optimal"
    ] == pytest.approx(1.0)
    assert inventory["policy_iteration_iters"] < inventory["value_iteration_sweeps"]
    assert pol["order_daily"]["pct_of_optimal"] < 0.5  # the naive rule leaves most profit behind
    for learner in ("q_learning", "dqn", "ppo"):
        assert pol[learner]["pct_of_optimal"] > 0.9, learner


def test_inventory_recommend(
    client: TestClient, tenants: dict[str, SeededTenant], inventory: dict[str, Any]
) -> None:
    h = _h(tenants, "viewer")
    s_low, s_up = inventory["best_s_S"]
    low = client.get(
        "/v1/rl/inventory/recommend", params={"stock": 0, "method": "optimal"}, headers=h
    ).json()
    assert low["order"] == s_up
    high = client.get("/v1/rl/inventory/recommend", params={"stock": s_low + 2}, headers=h).json()
    assert high["optimal_order"] == 0
    assert (
        client.get("/v1/rl/inventory/recommend", params={"stock": 99}, headers=h).status_code == 422
    )
    assert (
        client.get(
            "/v1/rl/inventory/recommend",
            params={"stock": 1},
            headers=_h(tenants, "viewer", "orbit"),
        ).status_code
        == 404
    )
