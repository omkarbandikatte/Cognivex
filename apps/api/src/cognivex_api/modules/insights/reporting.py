"""Tenant-scoped aggregates for the overview and monthly report."""

from calendar import monthrange
from datetime import date
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import distinct, func, select

from cognivex_api.core.db import SessionDep
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.rag.models import KBDocument
from cognivex_api.modules.text.models import SupportTicket
from cognivex_api.modules.warehouse.models import Customer, Order, OrderLine, Product

router = APIRouter(prefix="/v1/reporting", tags=["reporting"])
Analyst = Annotated[Principal, Depends(require_role(Role.ANALYST))]


@router.get("/overview")
def overview(session: SessionDep, principal: Analyst) -> dict[str, int]:
    tenant = principal.tenant_id
    roles = [role.value for role in Role if role.rank <= principal.role.rank]
    row = (
        session.execute(
            select(
                select(func.count(Customer.id))
                .where(Customer.tenant_id == tenant)
                .scalar_subquery()
                .label("customers"),
                select(func.count(Product.id))
                .where(Product.tenant_id == tenant)
                .scalar_subquery()
                .label("products"),
                select(func.count(SupportTicket.id))
                .where(SupportTicket.tenant_id == tenant)
                .scalar_subquery()
                .label("tickets"),
                select(func.count(KBDocument.id))
                .where(KBDocument.tenant_id == tenant, KBDocument.min_role.in_(roles))
                .scalar_subquery()
                .label("documents"),
            )
        )
        .mappings()
        .one()
    )
    return dict(row)


@router.get("/monthly")
def monthly(
    session: SessionDep,
    principal: Analyst,
    month: Annotated[str, Query(pattern=r"^[1-9][0-9]{3}-(0[1-9]|1[0-2])$")],
) -> dict[str, Any]:
    start = date.fromisoformat(month + "-01")
    end = start.replace(day=monthrange(start.year, start.month)[1])
    tenant = principal.tenant_id
    revenue = func.sum(OrderLine.quantity * OrderLine.unit_price).label("revenue")
    units = func.sum(OrderLine.quantity).label("units")
    base = (
        select(revenue, units)
        .select_from(Order)
        .join(OrderLine, OrderLine.order_id == Order.id)
        .where(
            Order.tenant_id == tenant,
            OrderLine.tenant_id == tenant,
            Order.status == "completed",
            Order.order_date.between(start, end),
        )
    )
    days = (
        session.execute(
            base.add_columns(
                Order.order_date.label("day"), func.count(distinct(Order.id)).label("orders")
            )
            .group_by(Order.order_date)
            .order_by(Order.order_date)
        )
        .mappings()
        .all()
    )
    products = (
        session.execute(
            base.join(Product, Product.id == OrderLine.product_id)
            .where(Product.tenant_id == tenant)
            .add_columns(Product.name, Product.sku)
            .group_by(Product.id, Product.name, Product.sku)
            .order_by(revenue.desc(), Product.id)
            .limit(5)
        )
        .mappings()
        .all()
    )
    record(session, principal, "report.monthly.read", month)
    return {
        "month": month,
        "days": [dict(r, revenue=float(r["revenue"])) for r in days],
        "products": [dict(r, revenue=float(r["revenue"])) for r in products],
    }
