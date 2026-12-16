"""PII masking for free-text fields before they are stored or sent to any model.

Regexes catch the common, structured identifiers. Card numbers are confirmed with the Luhn
checksum to avoid masking ordinary long numbers such as order ids. Names and addresses need
NER (Phase 05). This layer is deliberately conservative and is unit-tested.
"""

import re

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Requires separators between digit groups so plain ids (1234567890123) are not masked.
PHONE = re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-])?\(?\d{2,4}\)?[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\d)")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def luhn_valid(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def mask_pii(text: str) -> str:
    text = EMAIL.sub("[EMAIL]", text)
    text = CARD.sub(lambda m: "[CARD]" if luhn_valid(m.group()) else m.group(), text)
    return PHONE.sub("[PHONE]", text)
