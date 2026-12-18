"""Extract -> transform -> validate -> load, with a data-quality report.

Design rules:
* **Never silently drop data.** Every rejected row is counted and given a reason.
* **Idempotent loads.** Re-uploading the same file loads nothing new (`external_ref`).
* **All-or-nothing load.** Valid rows are inserted in one transaction.
* **PII is masked before storage.**
"""

import io
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any

import pandas as pd
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from cognivex_api.modules.ingestion.models import IngestionRun
from cognivex_api.modules.ingestion.pii import mask_pii
from cognivex_api.modules.ingestion.schemas import OrderRow
from cognivex_api.modules.warehouse.models import Customer, Order, OrderLine, Product

REQUIRED_COLUMNS = {
    "external_ref",
    "customer_name",
    "product_sku",
    "quantity",
    "unit_price",
    "order_date",
}
MAX_REJECT_SAMPLES = 50


class IngestionError(ValueError):
    """The file as a whole is unusable (not individual bad rows)."""


@dataclass
class IngestionReport:
    rows_received: int = 0
    duplicate_rows_dropped: int = 0
    rows_rejected: int = 0
    rows_valid: int = 0
    orders_loaded: int = 0
    lines_loaded: int = 0
    orders_skipped_existing: int = 0
    pii_fields_masked: int = 0
    null_rate: dict[str, float] = field(default_factory=dict)
    rejections: list[dict[str, Any]] = field(default_factory=list)


def extract(raw: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, na_values=[""])
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise IngestionError(f"could not parse CSV: {exc}") from exc
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise IngestionError(f"missing required columns: {sorted(missing)}")
    return df


def transform(df: pd.DataFrame, report: IngestionReport) -> pd.DataFrame:
    report.rows_received = len(df)
    report.null_rate = {c: round(float(df[c].isna().mean()), 4) for c in sorted(df.columns)}
    for col in df.columns:
        df[col] = df[col].str.strip()
    before = len(df)
    df = df.drop_duplicates()
    report.duplicate_rows_dropped = before - len(df)
    # Accept ISO dates and day-first dates (12/03/2025); anything else is left to validation.
    parsed = pd.to_datetime(df["order_date"], format="ISO8601", errors="coerce")
    dayfirst = pd.to_datetime(df["order_date"], format="%d/%m/%Y", errors="coerce")
    df["order_date"] = (
        parsed.fillna(dayfirst)
        .dt.date.astype(object)
        .where(parsed.fillna(dayfirst).notna(), df["order_date"])
    )
    if "notes" in df.columns:
        masked = df["notes"].map(lambda v: mask_pii(v) if isinstance(v, str) else v)
        report.pii_fields_masked = int((masked.fillna("") != df["notes"].fillna("")).sum())
        df["notes"] = masked
    return df


def validate(
    df: pd.DataFrame, report: IngestionReport, customers: dict[str, int], products: dict[str, int]
) -> list[OrderRow]:
    valid: list[OrderRow] = []

    def reject(line: int, reason: str) -> None:
        report.rows_rejected += 1
        if len(report.rejections) < MAX_REJECT_SAMPLES:
            report.rejections.append({"line": line, "reason": reason})

    for i, record in enumerate(df.to_dict(orient="records")):
        line = i + 2  # header is line 1
        clean = {k: v for k, v in record.items() if not (isinstance(v, float) and pd.isna(v))}
        try:
            row = OrderRow.model_validate(clean)
        except ValidationError as exc:
            first = exc.errors()[0]
            reject(line, f"{'.'.join(map(str, first['loc']))}: {first['msg']}")
            continue
        if row.customer_name not in customers:
            reject(line, f"unknown customer '{row.customer_name}'")
            continue
        if row.product_sku not in products:
            reject(line, f"unknown product '{row.product_sku}'")
            continue
        valid.append(row)
    report.rows_valid = len(valid)
    return valid


def load(
    session: Session,
    tenant_id: int,
    rows: list[OrderRow],
    report: IngestionReport,
    customers: dict[str, int],
    products: dict[str, int],
) -> None:
    by_ref: dict[str, list[OrderRow]] = defaultdict(list)
    for row in rows:
        by_ref[row.external_ref].append(row)
    existing = set(
        session.scalars(
            select(Order.external_ref).where(
                Order.tenant_id == tenant_id, Order.external_ref.in_(list(by_ref))
            )
        )
    )
    for ref, group in by_ref.items():
        if ref in existing:
            report.orders_skipped_existing += 1
            continue
        head = group[0]
        order = Order(
            tenant_id=tenant_id,
            customer_id=customers[head.customer_name],
            order_date=head.order_date,
            external_ref=ref,
            notes=head.notes,
        )
        for row in group:
            order.lines.append(
                OrderLine(
                    tenant_id=tenant_id,
                    product_id=products[row.product_sku],
                    quantity=row.quantity,
                    unit_price=Decimal(row.unit_price),
                )
            )
        session.add(order)
        report.orders_loaded += 1
        report.lines_loaded += len(group)


def run_ingestion(session: Session, tenant_id: int, raw: bytes, source: str) -> IngestionRun:
    report = IngestionReport()
    # Note: dict(result) would fail. Result has .keys(), so dict() treats it as a mapping.
    customers = {
        name: cid
        for name, cid in session.execute(
            select(Customer.name, Customer.id).where(Customer.tenant_id == tenant_id)
        )
    }
    products = {
        sku: pid
        for sku, pid in session.execute(
            select(Product.sku, Product.id).where(Product.tenant_id == tenant_id)
        )
    }
    df = transform(extract(raw), report)
    rows = validate(df, report, customers, products)
    load(session, tenant_id, rows, report, customers, products)
    status = "completed" if report.rows_rejected == 0 else "completed_with_rejections"
    run = IngestionRun(tenant_id=tenant_id, source=source, status=status, report=asdict(report))
    session.add(run)
    session.commit()
    return run
