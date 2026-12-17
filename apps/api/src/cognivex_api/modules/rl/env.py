"""Warehouse inventory replenishment as a Markov decision process.

Each day: observe stock s, order a units (arrive immediately, capped by shelf capacity),
random demand d ~ Poisson(lambda) is served from stock, unmet demand is lost.

reward = price * sold - unit_cost * a - fixed_cost * [a > 0] - holding * leftover - stockout * unmet

The fixed ordering cost makes "order a little every day" expensive and holding cost makes
"keep the shelf full" expensive; the optimum is a classic (s, S) policy (Scarf, 1960): when
stock falls below s, order up to S. Because the model is known we can solve it EXACTLY with
dynamic programming and score every learned policy against the true optimum.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.stats import poisson

from cognivex_ml.rl import TabularMDP

FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]
IntArray = np.ndarray[tuple[int, ...], np.dtype[np.int64]]


@dataclass(frozen=True)
class InventoryEnv:
    capacity: int = 20
    max_order: int = 20
    demand_mean: float = 4.0
    price: float = 8.0
    unit_cost: float = 3.0
    fixed_cost: float = 10.0
    holding: float = 0.5
    stockout: float = 4.0
    gamma: float = 0.95

    @property
    def n_states(self) -> int:
        return self.capacity + 1

    @property
    def n_actions(self) -> int:
        return self.max_order + 1

    def _outcome(self, s: int, a: int, d: int) -> tuple[int, float]:
        stock = min(s + a, self.capacity)
        sold = min(stock, d)
        left = stock - sold
        r = (
            self.price * sold
            - self.unit_cost * (stock - s)
            - self.fixed_cost * (a > 0)
            - self.holding * left
            - self.stockout * (d - sold)
        )
        return left, r

    def step(self, s: int, a: int, rng: np.random.Generator) -> tuple[int, float, bool]:
        s2, r = self._outcome(s, a, int(rng.poisson(self.demand_mean)))
        return s2, r, False  # continuing task: no terminal state

    @cached_property
    def mdp(self) -> TabularMDP:
        d_max = int(poisson.ppf(1 - 1e-10, self.demand_mean)) + 1
        pd = poisson.pmf(np.arange(d_max + 1), self.demand_mean)
        pd[-1] += 1 - pd.sum()  # fold the far tail into the last bucket
        P = np.zeros((self.n_states, self.n_actions, self.n_states))
        R = np.zeros((self.n_states, self.n_actions))
        for s in range(self.n_states):
            for a in range(self.n_actions):
                for d, p in enumerate(pd):
                    s2, r = self._outcome(s, a, d)
                    P[s, a, s2] += p
                    R[s, a] += p * r
        return TabularMDP(P, R, self.gamma)

    def reorder_policy(self, s_low: int, s_up: int) -> IntArray:
        return np.array(
            [
                min(max(s_up - x, 0), self.max_order) if x < s_low else 0
                for x in range(self.n_states)
            ],
            dtype=np.int64,
        )
