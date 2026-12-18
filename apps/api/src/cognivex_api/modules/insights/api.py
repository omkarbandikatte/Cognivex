from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from cognivex_api.core.db import DbId, SessionDep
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


# ---------------------------------------------------------------- Phase 03: ML insights
from typing import Any  # noqa: E402

from fastapi import Request, status  # noqa: E402

from cognivex_api.core.model_store import ModelNotFoundError, ModelStore  # noqa: E402
from cognivex_api.core.observability import span  # noqa: E402
from cognivex_api.modules.insights import analytics, churn  # noqa: E402
from cognivex_api.modules.mlops import registry  # noqa: E402


def get_model_store(request: Request) -> ModelStore:
    store: ModelStore = request.app.state.model_store
    return store


StoreDep = Annotated[ModelStore, Depends(get_model_store)]
Analyst = Annotated[Principal, Depends(require_role(Role.ANALYST))]


class TrainOut(BaseModel):
    model: str
    version: str
    meta: dict[str, Any]


class ChurnScore(BaseModel):
    customer_id: int
    segment: str
    churn_probability: float
    recency_days: int
    orders_last_90d: int


class ChurnScoresOut(BaseModel):
    model_version: str
    algorithm: str
    as_of: date
    customers: list[ChurnScore]


@router.post("/churn/train", response_model=TrainOut, status_code=status.HTTP_201_CREATED)
def train_churn_model(
    session: SessionDep,
    store: StoreDep,
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> TrainOut:
    try:
        model, meta = churn.train_churn(session, principal.tenant_id)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    version = store.save(principal.tenant_id, churn.MODEL_NAME, model, meta)
    record(session, principal, "insights.churn.train", f"model:churn:{version}")
    return TrainOut(model=churn.MODEL_NAME, version=version, meta=meta)


@router.get("/churn/scores", response_model=ChurnScoresOut)
def churn_scores(
    request: Request,
    session: SessionDep,
    store: StoreDep,
    principal: Analyst,
    as_of: Annotated[date | None, Query()] = None,
    top: Annotated[int, Query(ge=1, le=500)] = 20,
) -> ChurnScoresOut:
    # The registry decides what serves: the production version if the model is under registry
    # control, otherwise the latest artefact (so training alone never changes production).
    version = registry.serving_version(session, principal.tenant_id, churn.MODEL_NAME)
    try:
        stored = store.load(principal.tenant_id, churn.MODEL_NAME, version)
    except ModelNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    when = as_of or date.today()
    with span("churn.score"):
        df = churn.score_customers(stored.model, session, principal.tenant_id, when).head(top)
    request.app.state.metrics.count_prediction(churn.MODEL_NAME, stored.meta["version"])
    record(session, principal, "insights.churn.scores.read", "churn-scores")
    return ChurnScoresOut(
        model_version=stored.meta["version"],
        algorithm=stored.meta.get("algorithm", "unknown"),  # descriptive only; never crash on it
        as_of=when,
        customers=[
            ChurnScore.model_validate(r)
            for r in df[list(ChurnScore.model_fields)].round(4).to_dict(orient="records")
        ],
    )


@router.get("/segments")
def segments(
    session: SessionDep,
    principal: Analyst,
    as_of: Annotated[date | None, Query()] = None,
    k: Annotated[int, Query(ge=2, le=6)] = 4,
) -> dict[str, Any]:
    try:
        return analytics.segment_customers(session, principal.tenant_id, as_of or date.today(), k)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


@router.get("/anomalies/daily-revenue")
def daily_revenue_anomalies(session: SessionDep, principal: Analyst) -> dict[str, Any]:
    found = analytics.revenue_anomalies(session, principal.tenant_id)
    return {
        "method": "robust z-score AND isolation forest",
        "anomalies": [a.__dict__ for a in found],
    }


@router.get("/forecast")
def revenue_forecast(
    session: SessionDep,
    principal: Analyst,
    horizon: Annotated[int, Query(ge=1, le=12)] = 6,
) -> dict[str, Any]:
    try:
        return analytics.forecast_revenue(session, principal.tenant_id, horizon)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


@router.get("/recommendations/{customer_id}")
def recommendations(
    customer_id: DbId,
    session: SessionDep,
    principal: Analyst,
    k: Annotated[int, Query(ge=1, le=20)] = 5,
) -> dict[str, Any]:
    recs = analytics.recommend_products(session, principal.tenant_id, customer_id, k)
    return {
        "customer_id": customer_id,
        "method": "item-item collaborative filtering",
        "items": recs,
    }
