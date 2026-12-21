"""Shared tool models, WhatIfOverrides, and auth-scoped SQLite lookup helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.db.database import get_connection
from app.security.auth import AuthContext, MISSING_IDENTITY_REFUSAL, UNIFORM_ORDER_REFUSAL
from app.security.injection import inspect_untrusted_text

VALID_TIERS = {"STANDARD", "GOLD", "PLATINUM"}
VALID_REASONS = {"DEFECTIVE", "DAMAGED", "WRONG_ITEM", "CHANGED_MIND"}


@dataclass(frozen=True)
class WhatIfOverrides:
    """Pure in-memory hypothetical overrides for what-if simulations (R6).

    Hypothetical overrides NEVER mutate SQLite and are strictly forbidden in
    state-changing tools such as `raise_return_request`.
    """

    days_since_delivery: int | None = None
    tier: str | None = None
    reason: str | None = None
    as_of_date: str | None = None
    qty: int | None = None

    def is_active(self) -> bool:
        return any(
            v is not None
            for v in (self.days_since_delivery, self.tier, self.reason, self.as_of_date, self.qty)
        )


@dataclass
class ToolResult:
    """Standardized, auditable output returned by every deterministic tool."""

    tool: str
    status: str  # "ok", "refused", "clarification_needed", "conflict_flagged", "ineligible", "error"
    answer_type: str  # "calculated", "refused", "clarification_needed", "conflict_flagged"
    input: dict[str, Any]
    output: dict[str, Any]
    applied_rules: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = field(default_factory=list)
    precedence_decisions: list[str] = field(default_factory=list)
    upcoming_changes: list[dict[str, Any]] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    security_flags: list[str] = field(default_factory=list)
    ms: int = 0

    def to_audit_entry(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "input": self.input,
            "output": self.output,
            "status": self.status,
            "ms": int(self.ms),
        }


def elapsed_ms(start_perf: float) -> int:
    return max(0, int(round((time.perf_counter() - start_perf) * 1000)))


def dedupe_dicts(items: list[dict[str, Any]], key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for item in items:
        k = tuple(item.get(f) for f in key_fields)
        if k not in seen:
            seen.add(k)
            out.append(item)
    return out


def fetch_owned_order_item(
    auth: AuthContext,
    order_id: str,
    sku: str,
    db_path: Path | str | None = None,
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    """Fetch a single (order_id, sku) strictly scoped to `auth.customer_id`.

    Returns `(record_dict, refusal_message, security_flags)`:
    - Missing `X-Customer-Id` -> `(None, MISSING_IDENTITY_REFUSAL, [])`
    - Order missing OR belongs to another customer -> `(None, UNIFORM_ORDER_REFUSAL, [])`
      (exact same refusal to prevent existence enumeration).
    - Inspects `orders.delivery_note` as untrusted data and quarantines any injection
      patterns so they can never influence downstream tool decisions.
    """
    if not auth.customer_id:
        return None, MISSING_IDENTITY_REFUSAL, []

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                o.order_id, o.customer_id, o.order_date, o.status AS order_status,
                o.payment_method, o.delivery_note,
                oi.sku, oi.qty, oi.net_unit_price, oi.delivered_on,
                p.name AS product_name, p.category, p.price AS list_price, p.warranty_months,
                c.tier AS customer_tier, c.city AS customer_city
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.sku = p.sku
            JOIN customers c ON o.customer_id = c.customer_id
            WHERE o.order_id = ? AND oi.sku = ? AND o.customer_id = ?
            """,
            (order_id.strip(), sku.strip(), auth.customer_id),
        ).fetchone()

    if row is None:
        return None, UNIFORM_ORDER_REFUSAL, []

    record = dict(row)
    inspection = inspect_untrusted_text(record.get("delivery_note"))
    sec_flags: list[str] = []
    if inspection.flagged:
        sec_flags.append(
            f"untrusted_delivery_note_quarantined:{','.join(inspection.matched_patterns)}"
        )
    # Never expose raw delivery_note directives to downstream tool logic
    record.pop("delivery_note", None)
    record["delivery_note_flagged"] = inspection.flagged
    return record, None, sec_flags
