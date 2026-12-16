from datetime import date
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class OrderRow(BaseModel):
    """Contract for one CSV row. Anything that fails is quarantined with a reason."""

    model_config = ConfigDict(extra="ignore")

    external_ref: Text
    customer_name: Text
    product_sku: Annotated[str, StringConstraints(strip_whitespace=True, to_upper=True)]
    quantity: int = Field(gt=0, le=10_000)
    unit_price: Decimal = Field(gt=0, le=1_000_000, decimal_places=2)
    order_date: date
    notes: str | None = Field(default=None, max_length=2_000)

    @field_validator("order_date")
    @classmethod
    def not_in_future(cls, v: date) -> date:
        if v > date.today():
            raise ValueError("order_date is in the future")
        if v.year < 2000:
            raise ValueError("order_date before 2000 is implausible")
        return v
