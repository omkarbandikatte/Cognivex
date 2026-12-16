from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from cognivex_api.core.db import SessionDep
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.features.service import customer_features

router = APIRouter(prefix="/v1/features", tags=["features"])


class CustomerFeaturesOut(BaseModel):
    customer_id: int
    segment: str
    region: str
    recency_days: int
    frequency: int
    monetary: float
    avg_order_value: float
    tenure_days: int
    orders_last_90d: int


@router.get("/customers", response_model=list[CustomerFeaturesOut])
def get_customer_features(
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
    as_of: Annotated[date | None, Query()] = None,
) -> list[CustomerFeaturesOut]:
    df = customer_features(session, principal.tenant_id, as_of or date.today())
    return [CustomerFeaturesOut.model_validate(r) for r in df.to_dict(orient="records")]
