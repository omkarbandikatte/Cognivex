"""Customer features (RFM + profile) computed from the warehouse.

RFM is a classic, interpretable customer representation:
* **Recency:** days since the last order (lower means more engaged).
* **Frequency:** number of orders.
* **Monetary:** total revenue.

All features are computed **as of a date**, using only orders before it. That point-in-time
correctness prevents leakage when the same features train a churn model in Phase 03.
"""

from datetime import date

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from cognivex_api.modules.warehouse.models import Customer, Order, OrderLine

FEATURE_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_order_value",
    "tenure_days",
    "orders_last_90d",
]


def customer_features(session: Session, tenant_id: int, as_of: date) -> pd.DataFrame:
    order_value = (
        select(
            Order.id.label("order_id"),
            Order.customer_id,
            Order.order_date,
            func.sum(OrderLine.quantity * OrderLine.unit_price).label("value"),
        )
        .join(OrderLine, OrderLine.order_id == Order.id)
        .where(Order.tenant_id == tenant_id, Order.order_date < as_of)
        .group_by(Order.id, Order.customer_id, Order.order_date)
    )
    orders = pd.DataFrame(
        session.execute(order_value).all(),
        columns=["order_id", "customer_id", "order_date", "value"],
    )
    customers = pd.DataFrame(
        session.execute(
            select(Customer.id, Customer.segment, Customer.region, Customer.signup_date).where(
                Customer.tenant_id == tenant_id
            )
        ).all(),
        columns=["customer_id", "segment", "region", "signup_date"],
    )
    as_of_ts = pd.Timestamp(as_of)
    if orders.empty:
        agg = pd.DataFrame(columns=["customer_id", "last", "frequency", "monetary", "recent"])
    else:
        orders["order_date"] = pd.to_datetime(orders["order_date"])
        orders["value"] = orders["value"].astype(float)
        orders["recent"] = orders["order_date"] >= as_of_ts - pd.Timedelta(days=90)
        agg = (
            orders.groupby("customer_id")
            .agg(
                last=("order_date", "max"),
                frequency=("order_id", "count"),
                monetary=("value", "sum"),
                recent=("recent", "sum"),
            )
            .reset_index()
        )
    df = customers.merge(agg, on="customer_id", how="left")
    df["frequency"] = df["frequency"].fillna(0).astype(int)
    df["monetary"] = df["monetary"].fillna(0.0).astype(float).round(2)
    df["orders_last_90d"] = df["recent"].fillna(0).astype(int)
    tenure = (as_of_ts - pd.to_datetime(df["signup_date"])).dt.days
    last = pd.to_datetime(df["last"])
    # Never-ordered customers: recency = tenure (inactive since signup).
    df["recency_days"] = (as_of_ts - last).dt.days.fillna(tenure).astype(int)
    df["tenure_days"] = tenure.astype(int)
    df["avg_order_value"] = (
        (df["monetary"] / df["frequency"].where(df["frequency"] > 0)).fillna(0.0).round(2)
    )
    return (
        df[["customer_id", "segment", "region", *FEATURE_COLUMNS]]
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
