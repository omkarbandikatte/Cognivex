"""Deterministic synthetic support tickets with realistic mess.

Four categories with overlapping vocabulary (a damaged delivery mentions both "delivery" and
"broken"), typos, 5% label noise and mixed sentiment. A model that scores 100% here would be
suspicious. Entities (order refs, SKUs, money, dates) are embedded for the NER pipeline.
"""

import random
from dataclasses import dataclass

CATEGORIES = ["billing", "delivery", "product_defect", "account"]

TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "I was charged twice for order {ref}, please refund {money}.",
        "The invoice for {ref} shows {money} but we agreed a lower price.",
        "Why is there an extra charge of {money} on our account statement?",
        "Payment for {ref} failed but the money left our bank on {date}.",
        "Please send a corrected invoice, VAT is missing for {ref}.",
    ],
    "delivery": [
        "Order {ref} has not arrived, it was due on {date}.",
        "The courier says {ref} was delivered but nothing reached our site.",
        "Delivery of {sku} is late again, this delay is hurting production.",
        "Tracking for {ref} has not updated since {date}, where is the parcel?",
        "Can you expedite shipping for {ref}? We need {sku} urgently.",
    ],
    "product_defect": [
        "The {sku} we received in {ref} is broken and leaking oil.",
        "Bearing {sku} failed after two days, clearly defective.",
        "Sensor {sku} gives wrong readings straight out of the box.",
        "The motor {sku} overheats, we need a replacement for {ref}.",
        "Parts in {ref} arrived damaged, the gearbox casing is cracked.",
    ],
    "account": [
        "I cannot log in to the portal, password reset email never arrives.",
        "Please add a new user for our purchasing team.",
        "How do I change the billing address on our account?",
        "Our account manager left, who is our new contact?",
        "Please remove access for an employee who left on {date}.",
    ],
}
OPENERS = ["Hi team,", "Hello,", "Urgent:", "", "Good morning,"]
CLOSERS = {
    "negative": [
        "This is unacceptable.",
        "Very disappointed.",
        "Fix this now please.",
        "Terrible service.",
    ],
    "neutral": ["Thanks.", "Regards.", "", "Let me know."],
    "positive": [
        "Thanks for the quick help last time!",
        "Great service otherwise.",
        "Appreciate it.",
    ],
}
SUBJECTS = {
    "billing": ["Invoice question", "Double charge", "Refund request", "Payment issue"],
    "delivery": ["Where is my order", "Late delivery", "Shipping update", "Missing parcel"],
    "product_defect": ["Faulty part", "Defective product", "Broken item", "Replacement needed"],
    "account": ["Portal access", "User management", "Account change", "Login problem"],
}


@dataclass(frozen=True)
class SynthTicket:
    subject: str
    body: str
    category: str
    sentiment: str


def _typo(text: str, rng: random.Random) -> str:
    if len(text) < 10 or rng.random() > 0.3:
        return text
    i = rng.randrange(1, len(text) - 1)
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]  # swap two characters


def generate(
    n: int, skus: list[str], seed: int = 0, label_noise: float = 0.05
) -> list[SynthTicket]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        cat = rng.choice(CATEGORIES)
        sentiment = rng.choices(["negative", "neutral", "positive"], weights=[5, 4, 1])[0]
        body = rng.choice(TEMPLATES[cat]).format(
            ref=f"EXT-{rng.randint(1000, 99999)}",
            sku=rng.choice(skus),
            money=f"${rng.randint(20, 5000):,}.{rng.randint(0, 99):02d}",
            date=f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        )
        text = " ".join(
            x for x in (rng.choice(OPENERS), _typo(body, rng), rng.choice(CLOSERS[sentiment])) if x
        )
        label = rng.choice(CATEGORIES) if rng.random() < label_noise else cat
        out.append(SynthTicket(f"{rng.choice(SUBJECTS[cat])} #{i}", text, label, sentiment))
    return out
