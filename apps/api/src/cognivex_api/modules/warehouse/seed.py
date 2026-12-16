"""Deterministic synthetic data for two tenants (Helio and Orbit).

The data is generated with a fixed seed, so every run, test and screenshot sees the same
numbers. It has a gentle upward trend, a seasonal (yearly) wave and noise, which gives the
revenue-trend model something real to find.
"""

import math
import random
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from sqlalchemy.orm import Session

from cognivex_api.core.security import Role
from cognivex_api.modules.identity.service import create_tenant, issue_api_key
from cognivex_api.modules.warehouse.models import Customer, Order, OrderLine, Product

CATEGORIES = {
    "bearings": (12.0, 80.0),
    "gearboxes": (250.0, 1200.0),
    "sensors": (40.0, 300.0),
    "motors": (150.0, 900.0),
}
SEGMENTS = ["enterprise", "mid-market", "smb"]
REGIONS = ["north", "south", "east", "west"]


@dataclass
class SeededTenant:
    tenant_id: int
    slug: str
    keys: dict[str, str]  # role -> raw API key (shown once)


def seed_tenant(
    session: Session,
    *,
    slug: str,
    name: str,
    seed: int,
    start: date = date(2024, 1, 1),
    months: int = 24,
    n_customers: int = 40,
    n_products: int = 20,
    orders_per_month: int = 60,
    growth: float = 0.02,
) -> SeededTenant:
    rng = random.Random(seed)
    tenant = create_tenant(session, slug, name)
    keys = {
        role.value: issue_api_key(session, tenant, f"{role.value}-key", role)
        for role in (Role.VIEWER, Role.ANALYST, Role.ADMIN)
    }

    products = []
    for i in range(n_products):
        cat = rng.choice(list(CATEGORIES))
        lo, hi = CATEGORIES[cat]
        products.append(
            Product(
                tenant_id=tenant.id,
                sku=f"{slug[:3].upper()}-{i:04d}",
                name=f"{cat[:-1].title()} model {i}",
                category=cat,
                unit_price=Decimal(str(round(rng.uniform(lo, hi), 2))),
            )
        )
    customers = [
        Customer(
            tenant_id=tenant.id,
            name=f"{slug.title()} customer {i}",
            segment=rng.choice(SEGMENTS),
            region=rng.choice(REGIONS),
            signup_date=start - timedelta(days=rng.randint(0, 720)),
        )
        for i in range(n_customers)
    ]
    session.add_all([*products, *customers])
    session.flush()

    for m in range(months):
        year, month = start.year + (start.month - 1 + m) // 12, (start.month - 1 + m) % 12 + 1
        seasonal = 1.0 + 0.15 * math.sin(2 * math.pi * (month - 3) / 12)
        n_orders = max(1, round(orders_per_month * (1 + growth) ** m * seasonal))
        for _ in range(n_orders):
            order = Order(
                tenant_id=tenant.id,
                customer_id=rng.choice(customers).id,
                order_date=date(year, month, rng.randint(1, 28)),
            )
            session.add(order)
            for product in rng.sample(products, k=rng.randint(1, 3)):
                order.lines.append(
                    OrderLine(
                        tenant_id=tenant.id,
                        product_id=product.id,
                        quantity=rng.randint(1, 10),
                        unit_price=product.unit_price,
                    )
                )
    session.flush()
    return SeededTenant(tenant_id=tenant.id, slug=slug, keys=keys)


def seed_demo(session: Session) -> list[SeededTenant]:
    return [
        seed_tenant(session, slug="helio", name="Helio Components Ltd.", seed=7),
        seed_tenant(session, slug="orbit", name="Orbit Logistics", seed=11, orders_per_month=25),
    ]
