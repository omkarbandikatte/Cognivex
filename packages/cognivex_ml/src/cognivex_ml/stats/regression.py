"""Simple linear regression y = a + b x by ordinary least squares (closed form).

Minimising sum (y_i - a - b x_i)^2, set both partial derivatives to zero:
    b = cov(x, y) / var(x) = sum (x_i - x̄)(y_i - ȳ) / sum (x_i - x̄)^2
    a = ȳ - b x̄
R^2 = 1 - SS_res / SS_tot is the fraction of variance in y explained by the line.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class LineFit:
    intercept: float
    slope: float
    r_squared: float

    def predict(self, x: float) -> float:
        return self.intercept + self.slope * x


def fit_line(x: Sequence[float], y: Sequence[float]) -> LineFit:
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) < 2:
        raise ValueError("need at least two points")
    n = len(x)
    xm, ym = math.fsum(x) / n, math.fsum(y) / n
    sxx = math.fsum((xi - xm) ** 2 for xi in x)
    if sxx == 0.0:
        raise ValueError("x has zero variance; slope undefined")
    sxy = math.fsum((xi - xm) * (yi - ym) for xi, yi in zip(x, y, strict=True))
    slope = sxy / sxx
    intercept = ym - slope * xm
    ss_tot = math.fsum((yi - ym) ** 2 for yi in y)
    ss_res = math.fsum((yi - (intercept + slope * xi)) ** 2 for xi, yi in zip(x, y, strict=True))
    r2 = 1.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    return LineFit(intercept=intercept, slope=slope, r_squared=r2)
