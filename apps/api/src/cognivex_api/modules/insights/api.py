from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from cognivex_api.core.db import SessionDep
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.insights.service import revenue_trend

router = APIRouter(prefix="/v1/insights", tags=["insights"])


class MonthOut(BaseModel):
    month: str
    revenue: float
    orders: int


class RevenueTrendOut(BaseModel):
    months: list[MonthOut]
    slope_per_month: float
    intercept: float
    r_squared: float
    next_month_forecast: float | None
    method: str = "ordinary least squares on month index (cognivex_ml.stats.fit_line)"


@router.get("/revenue-trend", response_model=RevenueTrendOut)
def get_revenue_trend(
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
    start: Annotated[date | None, Query()] = None,
    end: Annotated[date | None, Query()] = None,
) -> RevenueTrendOut:
    if start and end and start > end:
        raise HTTPException(422, "start must be on or before end")
    trend = revenue_trend(session, principal.tenant_id, start, end)
    record(session, principal, "insights.revenue_trend.read", "revenue-trend")
    return RevenueTrendOut(
        months=[MonthOut(**m.__dict__) for m in trend.months],
        slope_per_month=trend.slope_per_month,
        intercept=trend.intercept,
        r_squared=trend.r_squared,
        next_month_forecast=trend.next_month_forecast,
    )
