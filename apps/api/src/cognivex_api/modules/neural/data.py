"""Data extraction for the neural models."""

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from cognivex_api.modules.warehouse.models import Order, OrderLine


def daily_order_counts(session: Session, tenant_id: int) -> pd.Series:
    rows = session.execute(
        select(Order.order_date, func.count(Order.id))
        .where(Order.tenant_id == tenant_id)
        .group_by(Order.order_date)
        .order_by(Order.order_date)
    ).all()
    s = pd.Series({pd.Timestamp(d): float(c) for d, c in rows}, dtype=float)
    return s.asfreq("D", fill_value=0.0)


# No weekday: it is uniform noise the bottleneck cannot reconstruct, and it drowns the signal.
ORDER_FEATURES = ["log_value", "n_lines", "log_max_qty", "log_mean_price"]


def order_feature_frame(session: Session, tenant_id: int) -> pd.DataFrame:
    rows = session.execute(
        select(
            Order.id,
            Order.external_ref,
            Order.order_date,
            func.sum(OrderLine.quantity * OrderLine.unit_price),
            func.count(OrderLine.id),
            func.max(OrderLine.quantity),
            func.avg(OrderLine.unit_price),
        )
        .join(OrderLine, OrderLine.order_id == Order.id)
        .where(Order.tenant_id == tenant_id)
        .group_by(Order.id, Order.external_ref, Order.order_date)
    ).all()
    df = pd.DataFrame(
        rows,
        columns=[
            "order_id",
            "external_ref",
            "order_date",
            "value",
            "n_lines",
            "max_qty",
            "mean_price",
        ],
    )
    df["log_value"] = np.log1p(df["value"].astype(float))
    df["log_max_qty"] = np.log1p(df["max_qty"].astype(float))
    df["log_mean_price"] = np.log1p(df["mean_price"].astype(float))
    df["n_lines"] = df["n_lines"].astype(float)
    return df
