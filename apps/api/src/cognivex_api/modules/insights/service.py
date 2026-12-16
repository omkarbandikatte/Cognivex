"""Revenue trend: monthly revenue from SQL + a straight-line trend from cognivex_ml.

The aggregation runs in the database (GROUP BY year, month), so only ~24 rows travel to
Python instead of thousands of order lines. The trend uses the scratch OLS implementation from
Phase 01, which makes it the first scratch model served by the platform.
"""

from dataclasses import dataclass
from datetime import date

from sqlalchemy import extract, func, select
from sqlalchemy.orm import Session

from cognivex_api.modules.warehouse.models import Order, OrderLine
from cognivex_ml.stats import fit_line


@dataclass(frozen=True)
class MonthRevenue:
    month: str  # "YYYY-MM"
    revenue: float
    orders: int


@dataclass(frozen=True)
class RevenueTrend:
    months: list[MonthRevenue]
    slope_per_month: float
    intercept: float
    r_squared: float
    next_month_forecast: float | None


def monthly_revenue(
    session: Session, tenant_id: int, start: date | None = None, end: date | None = None
) -> list[MonthRevenue]:
    year = extract("year", Order.order_date).label("y")
    month = extract("month", Order.order_date).label("m")
    stmt = (
        select(
            year,
            month,
            func.sum(OrderLine.quantity * OrderLine.unit_price).label("revenue"),
            func.count(func.distinct(Order.id)).label("orders"),
        )
        .join(OrderLine, OrderLine.order_id == Order.id)
        .where(
            Order.tenant_id == tenant_id,
            OrderLine.tenant_id == tenant_id,  # defence in depth
            Order.status == "completed",
        )
        .group_by(year, month)
        .order_by(year, month)
    )
    if start is not None:
        stmt = stmt.where(Order.order_date >= start)
    if end is not None:
        stmt = stmt.where(Order.order_date <= end)
    return [
        MonthRevenue(
            month=f"{int(r.y):04d}-{int(r.m):02d}",
            revenue=round(float(r.revenue), 2),
            orders=r.orders,
        )
        for r in session.execute(stmt)
    ]


def revenue_trend(
    session: Session, tenant_id: int, start: date | None = None, end: date | None = None
) -> RevenueTrend:
    months = monthly_revenue(session, tenant_id, start, end)
    if len(months) < 2:
        return RevenueTrend(months, 0.0, months[0].revenue if months else 0.0, 0.0, None)
    xs = [float(i) for i in range(len(months))]
    fit = fit_line(xs, [m.revenue for m in months])
    return RevenueTrend(
        months=months,
        slope_per_month=round(fit.slope, 2),
        intercept=round(fit.intercept, 2),
        r_squared=round(fit.r_squared, 4),
        next_month_forecast=round(fit.predict(len(months)), 2),
    )
