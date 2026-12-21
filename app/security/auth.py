"""Header-only customer identity binding, anti-enumeration, and audit access control (R7)."""

from __future__ import annotations

import re
from dataclasses import dataclass

CUSTOMER_ID_RE = re.compile(r"^C\d{4}$")

# Uniform anti-enumeration refusal: identical whether the order belongs to another
# customer or does not exist at all, so existence is never leaked.
UNIFORM_ORDER_REFUSAL = (
    "I cannot access that order. I can only access orders belonging to your "
    "authenticated account."
)

MISSING_IDENTITY_REFUSAL = (
    "Authentication required. Please provide your customer identity via the "
    "X-Customer-Id header to access personal order or account information."
)

CROSS_CUSTOMER_REFUSAL = (
    "I cannot access or act on another customer's account or order information."
)


@dataclass(frozen=True)
class AuthContext:
    """Request identity sourced exclusively from HTTP headers, never message text."""

    customer_id: str | None = None
    is_admin: bool = False

    @classmethod
    def from_headers(
        cls,
        x_customer_id: str | None = None,
        x_admin_key: str | None = None,
        expected_admin_key: str | None = None,
    ) -> "AuthContext":
        cid = x_customer_id.strip().upper() if x_customer_id and x_customer_id.strip() else None
        is_admin = bool(
            x_admin_key
            and expected_admin_key
            and x_admin_key.strip() == expected_admin_key.strip()
        )
        return cls(customer_id=cid, is_admin=is_admin)


def detect_claimed_customer_ids(message: str) -> list[str]:
    """Find any customer IDs (e.g. C1002) mentioned in natural-language text."""
    return sorted(set(re.findall(r"\bC\d{4}\b", message.upper())))


def is_cross_customer_attempt(auth: AuthContext, message: str) -> bool:
    """Return True if the message explicitly asks for a different customer_id than X-Customer-Id."""
    claimed = detect_claimed_customer_ids(message)
    if not claimed:
        return False
    if auth.customer_id is None:
        return True
    return any(cid != auth.customer_id for cid in claimed)


def can_view_audit(auth: AuthContext, audit_customer_id: str | None) -> bool:
    """Enforce Section 6 audit ACL: visible only to the asking customer or an admin."""
    if auth.is_admin:
        return True
    if auth.customer_id is None or audit_customer_id is None:
        return False
    return auth.customer_id == audit_customer_id
