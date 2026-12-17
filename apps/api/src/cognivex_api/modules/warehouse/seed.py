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

    # Behaviour that the Phase 03 models must discover:
    # * each customer has a buying propensity (enterprise buys most often);
    # * ~25% of customers churn at a random month and never order again;
    # * customers favour a "home" category, which gives the recommender co-purchase signal;
    # * two incident days get a burst of orders (for daily-revenue anomaly detection).
    seg_weight = {"enterprise": 3.0, "mid-market": 1.5, "smb": 1.0}
    propensity = [seg_weight[c.segment] * rng.uniform(0.5, 1.5) for c in customers]
    churn_month = [rng.randint(6, months - 3) if rng.random() < 0.25 else None for c in customers]
    home_cat = [rng.choice(list(CATEGORIES)) for _ in customers]
    by_cat: dict[str, list[Product]] = {}
    for p in products:
        by_cat.setdefault(p.category, []).append(p)
    incident_days = [(start.year, start.month + 4, 14), (start.year + 1, 3, 9)]

    for m in range(months):
        year, month = start.year + (start.month - 1 + m) // 12, (start.month - 1 + m) % 12 + 1
        seasonal = 1.0 + 0.15 * math.sin(2 * math.pi * (month - 3) / 12)
        n_orders = max(1, round(orders_per_month * (1 + growth) ** m * seasonal))
        active = [i for i, cm in enumerate(churn_month) if cm is None or m < cm]
        weights = [propensity[i] for i in active]
        days = [rng.randint(1, 28) for _ in range(n_orders)]
        days += [d for (y_, m_, d) in incident_days if (y_, m_) == (year, month)] * 25
        for day in days:
            ci = rng.choices(active, weights=weights)[0]
            order = Order(
                tenant_id=tenant.id,
                customer_id=customers[ci].id,
                order_date=date(year, month, day),
            )
            session.add(order)
            favoured = by_cat.get(home_cat[ci]) or products
            pool = favoured if rng.random() < 0.8 else products
            for product in rng.sample(pool, k=min(len(pool), rng.randint(1, 3))):
                order.lines.append(
                    OrderLine(
                        tenant_id=tenant.id,
                        product_id=product.id,
                        quantity=rng.randint(1, 10),
                        unit_price=product.unit_price,
                    )
                )
    session.flush()

    # A few "fat-finger" orders (absurd quantities) for order-level anomaly detection. A separate
    # RNG keeps the main data stream identical to earlier phases.
    bad = random.Random(seed + 1000)
    for _ in range(5):
        product = bad.choice(products)
        order = Order(
            tenant_id=tenant.id,
            customer_id=bad.choice(customers).id,
            order_date=date(start.year + 1, bad.randint(1, 12), bad.randint(1, 28)),
            external_ref=f"FATFINGER-{bad.randint(1000, 9999)}",
        )
        order.lines.append(
            OrderLine(
                tenant_id=tenant.id,
                product_id=product.id,
                quantity=bad.randint(400, 900),
                unit_price=product.unit_price,
            )
        )
        session.add(order)
    session.flush()

    from cognivex_api.modules.text.models import SupportTicket
    from cognivex_api.modules.text.synth import generate

    for st in generate(600, [p.sku for p in products], seed=seed):
        session.add(
            SupportTicket(
                tenant_id=tenant.id,
                customer_id=bad.choice(customers).id,
                subject=st.subject,
                body=st.body,
                category=st.category,
                sentiment=st.sentiment,
            )
        )
    session.flush()

    from cognivex_api.modules.rag.corpus import documents
    from cognivex_api.modules.rag.service import ingest

    for title, role, markdown in documents(tenant.name, days=30 if slug == "helio" else 14):
        ingest(session, tenant.id, title, markdown, Role(role), source="seed")
    session.flush()
    return SeededTenant(tenant_id=tenant.id, slug=slug, keys=keys)


def seed_demo(session: Session) -> list[SeededTenant]:
    return [
        seed_tenant(session, slug="helio", name="Helio Components Ltd.", seed=7),
        seed_tenant(session, slug="orbit", name="Orbit Logistics", seed=11, orders_per_month=25),
    ]
