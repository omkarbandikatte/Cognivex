"""Segmentation, anomaly detection, forecasting and recommendations.

These are cheap enough to compute on request, so they aren't persisted as models.
"""

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from cognivex_api.modules.features.service import customer_features
from cognivex_api.modules.insights.service import monthly_revenue
from cognivex_api.modules.warehouse.models import Order, OrderLine, Product
from cognivex_ml.classical import HoltWinters, ItemItemCF, seasonal_naive_forecast
from cognivex_ml.classical.metrics import mae

# ---------------------------------------------------------------- segmentation


def segment_customers(session: Session, tenant_id: int, as_of: date, k: int = 4) -> dict[str, Any]:
    """k-means on log-scaled RFM features.

    log1p tames the heavy right tail of monetary/frequency, and standardising stops one feature
    dominating the distance. Silhouette in [-1, 1] measures how well-separated the clusters are.
    """
    f = customer_features(session, tenant_id, as_of)
    # Customers with no orders yet at `as_of` have no recency (NaN) and nothing to segment by.
    f = f[f["frequency"] > 0].copy()
    if len(f) < k:
        raise ValueError(f"only {len(f)} customers have orders by {as_of}; need at least k={k}")
    cols = ["recency_days", "frequency", "monetary"]
    X = StandardScaler().fit_transform(np.log1p(f[cols].to_numpy(dtype=float)))
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    f["segment_id"] = km.labels_
    profile = f.groupby("segment_id")[cols].mean().round(1)
    profile["customers"] = f.groupby("segment_id").size()
    # Name segments by value rank so ids are interpretable.
    order = profile.sort_values("monetary", ascending=False).index.tolist()
    names = ["champions", "loyal", "at_risk", "dormant", "other", "other2"][: len(order)]
    label = dict(zip(order, names, strict=False))
    return {
        "k": k,
        "silhouette": round(float(silhouette_score(X, km.labels_)), 4),
        "segments": [
            {
                "segment": label[i],
                **{c: float(profile.loc[i, c]) for c in cols},
                "customers": int(profile.loc[i, "customers"]),
            }
            for i in order
        ],
        "assignments": {
            int(c): label[s] for c, s in zip(f["customer_id"], f["segment_id"], strict=True)
        },
    }


# ---------------------------------------------------------------- anomalies


@dataclass(frozen=True)
class DayAnomaly:
    day: str
    revenue: float
    zscore: float
    isolation_score: float


def daily_revenue(session: Session, tenant_id: int) -> pd.Series:
    rows = session.execute(
        select(Order.order_date, func.sum(OrderLine.quantity * OrderLine.unit_price))
        .join(OrderLine, OrderLine.order_id == Order.id)
        .where(Order.tenant_id == tenant_id)
        .group_by(Order.order_date)
        .order_by(Order.order_date)
    ).all()
    s = pd.Series({pd.Timestamp(d): float(v) for d, v in rows}, dtype=float)
    return s.asfreq("D", fill_value=0.0)


def revenue_anomalies(
    session: Session, tenant_id: int, z_threshold: float = 4.0
) -> list[DayAnomaly]:
    """Flag days that are extreme by a robust z-score AND by isolation forest.

    Robust z uses the median and MAD (median absolute deviation), which outliers barely move,
    unlike the mean and std. Requiring both detectors to agree cuts false alarms.
    """
    s = daily_revenue(session, tenant_id)
    if len(s) < 30:
        return []
    med = s.median()
    mad = (s - med).abs().median() * 1.4826  # scales MAD to match std for normal data
    z = (s - med) / (mad or 1.0)
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=0)
    iso.fit(s.to_numpy().reshape(-1, 1))
    iso_score = -iso.score_samples(s.to_numpy().reshape(-1, 1))
    cutoff = np.quantile(iso_score, 0.99)
    flags = (z.abs() > z_threshold) & (iso_score >= cutoff)
    return [
        DayAnomaly(str(d.date()), round(v, 2), round(float(z[d]), 2), round(float(sc), 4))
        for d, v, sc, flagged in zip(s.index, s.to_numpy(), iso_score, flags, strict=True)
        if flagged
    ]


# ---------------------------------------------------------------- forecasting


def _candidates(n_train: int) -> dict[str, Any]:
    """Forecasters the history can support. Holt-Winters needs two full seasons to initialise."""
    cands: dict[str, Any] = {
        "naive": lambda y, h: np.full(h, y[-1]),
        # season=1 turns Holt-Winters into Holt's linear trend method (level + trend).
        "holt_linear": lambda y, h: (
            HoltWinters(season=1, alpha=0.4, beta=0.1, gamma=0.0).fit(y).forecast(h)
        ),
    }
    if n_train >= 12:
        cands["seasonal_naive"] = lambda y, h: seasonal_naive_forecast(y, h, 12)
    if n_train >= 24:
        cands["holt_winters"] = lambda y, h: HoltWinters(season=12).fit(y).forecast(h)
    return cands


def forecast_revenue(session: Session, tenant_id: int, horizon: int = 6) -> dict[str, Any]:
    """Backtest every supported forecaster on the last months, then refit the winner on all data.

    Never trust a forecaster that can't beat the naive baselines on a holdout.
    """
    months = monthly_revenue(session, tenant_id)
    y = np.array([m.revenue for m in months])
    if len(y) < 6:
        raise ValueError("need at least 6 months of history")
    test_n = min(6, len(y) // 4)
    train, test = y[:-test_n], y[-test_n:]
    scores = {
        name: round(mae(test, fn(train, test_n)), 2) for name, fn in _candidates(len(train)).items()
    }
    best = min(scores, key=lambda k: scores[k])
    fc = _candidates(len(y))[best](y, horizon)
    last = pd.Period(months[-1].month, freq="M")
    return {
        "method": best,
        "backtest_mae": scores,
        "backtest_months": test_n,
        "forecast": [
            {"month": str(last + h + 1), "revenue": round(float(v), 2)} for h, v in enumerate(fc)
        ],
    }


# ---------------------------------------------------------------- recommendations


def recommend_products(
    session: Session, tenant_id: int, customer_id: int, k: int = 5
) -> list[dict[str, Any]]:
    rows = session.execute(
        select(Order.customer_id, OrderLine.product_id)
        .join(OrderLine, OrderLine.order_id == Order.id)
        .where(Order.tenant_id == tenant_id)
        .distinct()
    ).all()
    if not rows:
        return []
    customers = sorted({c for c, _ in rows})
    products = sorted({p for _, p in rows})
    if customer_id not in customers:
        return []
    ci, pi = {c: i for i, c in enumerate(customers)}, {p: i for i, p in enumerate(products)}
    R = np.zeros((len(customers), len(products)))
    for c, p in rows:
        R[ci[c], pi[p]] = 1.0
    recs = ItemItemCF().fit(R).recommend(ci[customer_id], k)
    names = dict(
        (pid, (sku, name, cat))
        for pid, sku, name, cat in session.execute(
            select(Product.id, Product.sku, Product.name, Product.category).where(
                Product.tenant_id == tenant_id
            )
        )
    )
    out = []
    for j, score in recs:
        sku, name, cat = names[products[j]]
        out.append(
            {
                "product_id": products[j],
                "sku": sku,
                "name": name,
                "category": cat,
                "score": round(score, 4),
            }
        )
    return out
