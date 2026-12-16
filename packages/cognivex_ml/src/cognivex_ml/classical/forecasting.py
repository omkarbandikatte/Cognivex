"""Time-series forecasting: baselines and additive Holt-Winters.

Always compare against **baselines**. A "clever" model that loses to "same as last year"
(seasonal naive) is worse than useless.

Holt-Winters (additive) keeps three smoothed components:
    level_t  = alpha (y_t - season_{t-m}) + (1 - alpha)(level_{t-1} + trend_{t-1})
    trend_t  = beta (level_t - level_{t-1}) + (1 - beta) trend_{t-1}
    season_t = gamma (y_t - level_t) + (1 - gamma) season_{t-m}
    forecast_{t+h} = level_t + h * trend_t + season_{t-m+((h-1) mod m)+1}
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from cognivex_ml.classical._types import FloatArray


def naive_forecast(y: ArrayLike, horizon: int) -> FloatArray:
    return np.full(horizon, float(np.asarray(y)[-1]))


def seasonal_naive_forecast(y: ArrayLike, horizon: int, season: int) -> FloatArray:
    ya = np.asarray(y, dtype=np.float64)
    last = ya[-season:]
    result: FloatArray = np.array([last[h % season] for h in range(horizon)])
    return result


@dataclass
class HoltWinters:
    season: int
    alpha: float = 0.3
    beta: float = 0.05
    gamma: float = 0.2

    def fit(self, y: ArrayLike) -> "HoltWinters":
        ya = np.asarray(y, dtype=np.float64)
        m = self.season
        if len(ya) < 2 * m:
            raise ValueError("need at least two full seasons")
        level = ya[:m].mean()
        trend = (ya[m : 2 * m].mean() - ya[:m].mean()) / m
        seasonals = list(ya[:m] - level)
        fitted = []
        for t, obs in enumerate(ya):
            s = seasonals[t % m]
            fitted.append(level + trend + s)
            new_level = self.alpha * (obs - s) + (1 - self.alpha) * (level + trend)
            trend = self.beta * (new_level - level) + (1 - self.beta) * trend
            seasonals[t % m] = self.gamma * (obs - new_level) + (1 - self.gamma) * s
            level = new_level
        self.level_, self.trend_, self.seasonals_ = level, trend, seasonals
        self.n_ = len(ya)
        self.fitted_ = np.array(fitted)
        return self

    def forecast(self, horizon: int) -> FloatArray:
        m = self.season
        return np.array(
            [
                self.level_ + (h + 1) * self.trend_ + self.seasonals_[(self.n_ + h) % m]
                for h in range(horizon)
            ]
        )
