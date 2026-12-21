"""Minimal PII redaction for audit records (`question_redacted`) and logs (R7, R10)."""

from __future__ import annotations

import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+91[\s-]?)?[6-9]\d{9}(?!\w)")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
AADHAAR_RE = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")


def redact_pii(text: str) -> str:
    """Redact common personal identifiers while preserving order/SKU/customer reference codes."""
    if not text:
        return ""
    redacted = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    redacted = AADHAAR_RE.sub("[REDACTED_ID]", redacted)
    redacted = CARD_RE.sub("[REDACTED_CARD]", redacted)
    redacted = PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    return redacted
