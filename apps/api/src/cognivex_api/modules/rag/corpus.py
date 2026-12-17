# ruff: noqa: E501  (policy prose is data; wrapping it would change the chunk text)
"""Seed knowledge base (policies) and a golden question set for retrieval evaluation.

Each tenant gets the same policy shapes with tenant-specific numbers, so a cross-tenant leak
would be visible in answers. Two documents are admin-only. Questions deliberately use
paraphrases ("money back" for refund) to separate lexical from semantic retrieval.
"""

from dataclasses import dataclass


def documents(tenant: str, days: int) -> list[tuple[str, str, str]]:
    """(title, min_role, markdown)."""
    return [
        (
            "Returns policy",
            "viewer",
            f"""# Returns policy
## Standard returns
Unused parts can be returned within {days} days of delivery for a full refund. The customer pays return shipping.
## Damaged goods
If goods arrive damaged, report it within 48 hours with photos of the packaging and the part. We ship a replacement at no cost and collect the damaged item.
## Exclusions
Custom-machined parts and opened lubricants cannot be returned.
""",
        ),
        (
            "Shipping and delivery",
            "viewer",
            f"""# Shipping and delivery
## Lead times
Stock items ship within 2 business days. {tenant} uses tracked courier delivery for every order.
## Late deliveries
If tracking has not updated for 5 business days, the parcel is treated as lost and we reship it immediately.
## Expedited shipping
Next-day delivery is available for orders placed before 2pm, for a surcharge of 35 dollars.
""",
        ),
        (
            "Warranty",
            "viewer",
            """# Warranty
## Coverage
Motors, gearboxes and bearings carry a 24-month warranty against manufacturing defects.
## Claims
Warranty claims need the order reference and the serial number. Faulty units are inspected within 10 business days.
## Not covered
Wear from overloading, incorrect installation or missing maintenance voids the warranty.
""",
        ),
        (
            "Invoicing and payments",
            "viewer",
            """# Invoicing and payments
## Payment terms
Invoices are payable within 30 days. Late payments incur 1.5 percent interest per month.
## Billing errors
Duplicate charges are reversed within 5 business days once finance confirms the error. Corrected invoices are issued on request.
""",
        ),
        (
            "Portal account help",
            "viewer",
            """# Portal account help
## Password reset
Use Forgot password on the login page. Reset links expire after 30 minutes. If no email arrives, check the spam folder and contact support.
## Adding users
Account administrators can invite new users from Settings, Team.
""",
        ),
        (
            "Internal pricing guidelines",
            "admin",
            f"""# Internal pricing guidelines
## Discount authority
Account managers may approve discounts up to 12 percent. Larger discounts need the sales director. Floor margin for {tenant} is 18 percent.
""",
        ),
        (
            "Security incident runbook",
            "admin",
            """# Security incident runbook
## Suspected API key leak
Revoke the key immediately, rotate dependent secrets, review audit events for the key, and notify the tenant admin within 24 hours.
""",
        ),
    ]


@dataclass(frozen=True)
class GoldenQuestion:
    question: str
    expected_title: str


GOLDEN: list[GoldenQuestion] = [
    GoldenQuestion("How many days do I have to send back an unused part?", "Returns policy"),
    GoldenQuestion("The gearbox arrived smashed, what do I do?", "Returns policy"),
    GoldenQuestion("Can I get my money back for opened lubricant?", "Returns policy"),
    GoldenQuestion(
        "My parcel tracking is stuck, when is it considered lost?", "Shipping and delivery"
    ),
    GoldenQuestion("How much does next-day delivery cost?", "Shipping and delivery"),
    GoldenQuestion("How long is the motor guarantee?", "Warranty"),
    GoldenQuestion("What do I need to file a warranty claim?", "Warranty"),
    GoldenQuestion("We were billed twice, how fast is it reversed?", "Invoicing and payments"),
    GoldenQuestion("What interest applies to overdue invoices?", "Invoicing and payments"),
    GoldenQuestion("The password reset email never came", "Portal account help"),
    GoldenQuestion("How do I invite a colleague to the portal?", "Portal account help"),
    GoldenQuestion("What discount can an account manager approve?", "Internal pricing guidelines"),
    GoldenQuestion("What should we do if an API key leaked?", "Security incident runbook"),
]
