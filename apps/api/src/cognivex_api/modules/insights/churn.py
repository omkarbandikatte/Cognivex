"""Churn prediction: will a customer place **no** order in the next 90 days?

Training data is a set of monthly **snapshots**. At each snapshot date T, the features use only
orders before T (Phase 02 point-in-time features), and the label looks at [T, T + 90 days).
We split by time: train on early snapshots, test on later ones. A random split would put the
same customer's near-identical rows in both sets and inflate the score.

Two candidates are trained: a regularised logistic regression (interpretable baseline) and
histogram gradient boosting (non-linear). The one with the higher test ROC AUC is kept.
Metrics, calibration (Brier, ECE) and permutation importances are stored with the model.
"""

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import select
from sqlalchemy.orm import Session

from cognivex_api.modules.features.service import FEATURE_COLUMNS, customer_features
from cognivex_api.modules.warehouse.models import Order
from cognivex_ml.classical.model_selection import expected_calibration_error

CATEGORICAL = ["segment", "region"]
HORIZON_DAYS = 90
MODEL_NAME = "churn"


def _label(session: Session, tenant_id: int, as_of: date) -> set[int]:
    """Customers with at least one order in [as_of, as_of + horizon)."""
    rows = session.scalars(
        select(Order.customer_id).where(
            Order.tenant_id == tenant_id,
            Order.order_date >= as_of,
            Order.order_date < as_of + timedelta(days=HORIZON_DAYS),
        )
    )
    return set(rows)


def build_snapshots(session: Session, tenant_id: int, dates: list[date]) -> pd.DataFrame:
    frames = []
    for d in dates:
        f = customer_features(session, tenant_id, d)
        active = _label(session, tenant_id, d)
        f["churned"] = (~f["customer_id"].isin(active)).astype(int)
        f["as_of"] = d
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def _snapshot_dates(session: Session, tenant_id: int) -> list[date]:
    first = session.scalar(
        select(Order.order_date).where(Order.tenant_id == tenant_id).order_by(Order.order_date)
    )
    last = session.scalar(
        select(Order.order_date)
        .where(Order.tenant_id == tenant_id)
        .order_by(Order.order_date.desc())
    )
    if first is None or last is None:
        return []
    dates, d = [], date(first.year, first.month, 1) + timedelta(days=180)
    while d + timedelta(days=HORIZON_DAYS) <= last:
        dates.append(d)
        d = date(d.year + (d.month // 12), d.month % 12 + 1, 1)
    return dates


def _pipeline(estimator: Any) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), FEATURE_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline([("pre", pre), ("model", estimator)])


def train_churn(session: Session, tenant_id: int) -> tuple[Pipeline, dict[str, Any]]:
    dates = _snapshot_dates(session, tenant_id)
    if len(dates) < 4:
        raise ValueError("not enough history to train a churn model")
    data = build_snapshots(session, tenant_id, dates)
    cutoff = dates[int(len(dates) * 0.7)]
    train, test = data[data["as_of"] < cutoff], data[data["as_of"] >= cutoff]
    if train["churned"].nunique() < 2 or test["churned"].nunique() < 2:
        raise ValueError("both classes are needed in train and test windows")
    X_cols = FEATURE_COLUMNS + CATEGORICAL
    candidates = {
        "logistic_regression": LogisticRegression(
            alpha=1.0, max_iter=2000, class_weight="balanced"
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, random_state=0
        ),
    }
    results: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}
    for name, est in candidates.items():
        pipe = _pipeline(est).fit(train[X_cols], train["churned"])
        proba = pipe.predict_proba(test[X_cols])[:, 1]
        results[name] = {
            "roc_auc": round(float(roc_auc_score(test["churned"], proba)), 4),
            "pr_auc": round(float(average_precision_score(test["churned"], proba)), 4),
            "brier": round(float(brier_score_loss(test["churned"], proba)), 4),
            "ece": round(expected_calibration_error(test["churned"].to_numpy(), proba), 4),
        }
        fitted[name] = pipe
    best = max(results, key=lambda n: results[n]["roc_auc"])
    model = fitted[best]
    imp = permutation_importance(
        model, test[X_cols], test["churned"], scoring="roc_auc", n_repeats=5, random_state=0
    )
    importances = dict(
        sorted(
            zip(X_cols, np.round(imp.importances_mean, 4).tolist(), strict=True),
            key=lambda kv: -kv[1],
        )
    )
    meta = {
        "algorithm": best,
        "candidates": results,
        "metrics": results[best],
        "base_rate_test": round(float(test["churned"].mean()), 4),
        "n_train": len(train),
        "n_test": len(test),
        "train_window": [str(dates[0]), str(cutoff)],
        "test_window": [str(cutoff), str(dates[-1])],
        "horizon_days": HORIZON_DAYS,
        "features": X_cols,
        "permutation_importance": importances,
    }
    return model, meta


def score_customers(model: Pipeline, session: Session, tenant_id: int, as_of: date) -> pd.DataFrame:
    f = customer_features(session, tenant_id, as_of)
    f["churn_probability"] = model.predict_proba(f[FEATURE_COLUMNS + CATEGORICAL])[:, 1]
    return f.sort_values("churn_probability", ascending=False)
