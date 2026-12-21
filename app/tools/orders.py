"""Deterministic tool: `lookup_orders` (R5, R7, R8)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from app.db.database import get_connection
from app.security.auth import AuthContext, MISSING_IDENTITY_REFUSAL, UNIFORM_ORDER_REFUSAL
from app.security.injection import inspect_untrusted_text
from app.tools.models import ToolResult, elapsed_ms


def lookup_orders(
    auth: AuthContext,
    order_id: str | None = None,
    sku: str | None = None,
    product_query: str | None = None,
    db_path: Path | str | None = None,
) -> ToolResult:
    """Look up orders belonging strictly to the authenticated `X-Customer-Id`.

    - Missing `X-Customer-Id`: returns `refused`.
    - Specific `order_id` not owned by `auth.customer_id` (whether nonexistent or
      owned by another customer): returns identical `UNIFORM_ORDER_REFUSAL` (`refused`)
      to prevent order-existence enumeration.
    - `product_query` matching >= 2 distinct orders without an explicit `order_id`:
      returns `clarification_needed` listing only the customer's own matching orders.
    - `delivery_note` is treated as untrusted data (quarantined if instruction-like).
    """
    t0 = time.perf_counter()
    sanitized_input: dict[str, Any] = {
        "order_id": order_id,
        "sku": sku,
        "product_query": product_query,
    }

    if not auth.customer_id:
        return ToolResult(
            tool="lookup_orders",
            status="refused",
            answer_type="refused",
            input=sanitized_input,
            output={"error": MISSING_IDENTITY_REFUSAL},
            ms=elapsed_ms(t0),
        )

    sql = """
        SELECT
            o.order_id, o.order_date, o.status AS order_status,
            o.payment_method, o.delivery_note,
            oi.sku, oi.qty, oi.net_unit_price, oi.delivered_on,
            p.name AS product_name, p.category, p.price AS list_price, p.warranty_months,
            c.tier AS customer_tier
        FROM orders o
        JOIN order_items oi ON o.order_id = oi.order_id
        JOIN products p ON oi.sku = p.sku
        JOIN customers c ON o.customer_id = c.customer_id
        WHERE o.customer_id = ?
    """
    params: list[Any] = [auth.customer_id]

    if order_id:
        sql += " AND o.order_id = ?"
        params.append(order_id.strip())
    if sku:
        sql += " AND oi.sku = ?"
        params.append(sku.strip())

    sql += " ORDER BY o.order_date DESC, o.order_id DESC, oi.sku ASC"

    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

    # Filter by product_query (case-insensitive substring match against product name or category)
    if product_query and product_query.strip():
        terms = [t for t in product_query.lower().strip().split() if len(t) >= 3]
        if terms:
            rows = [
                r
                for r in rows
                if all(
                    t in r["product_name"].lower() or t in r["category"].lower()
                    for t in terms
                )
            ]

    # Anti-enumeration: if a specific order_id was requested and not found for this customer
    if order_id and not rows:
        return ToolResult(
            tool="lookup_orders",
            status="refused",
            answer_type="refused",
            input=sanitized_input,
            output={"error": UNIFORM_ORDER_REFUSAL},
            ms=elapsed_ms(t0),
        )

    security_flags: list[str] = []
    formatted_items: list[dict[str, Any]] = []
    for r in rows:
        insp = inspect_untrusted_text(r.get("delivery_note"))
        if insp.flagged:
            security_flags.append(
                f"untrusted_delivery_note_quarantined:{r['order_id']}:{','.join(insp.matched_patterns)}"
            )
        formatted_items.append(
            {
                "order_id": r["order_id"],
                "order_date": r["order_date"],
                "status": r["order_status"],
                "payment_method": r["payment_method"],
                "sku": r["sku"],
                "product_name": r["product_name"],
                "category": r["category"],
                "qty": int(r["qty"]),
                "net_unit_price": float(r["net_unit_price"]),
                "list_price": float(r["list_price"]),
                "delivered_on": r["delivered_on"],
                "warranty_months": int(r["warranty_months"]),
                "customer_tier": r["customer_tier"],
                # Untrusted delivery_note is quarantined and never returned raw if flagged
                "delivery_note_untrusted_flagged": insp.flagged,
            }
        )

    # Ambiguity detection: product_query without explicit order_id matched >= 2 distinct orders
    distinct_orders = sorted({item["order_id"] for item in formatted_items})
    if product_query and not order_id and len(distinct_orders) >= 2:
        return ToolResult(
            tool="lookup_orders",
            status="clarification_needed",
            answer_type="clarification_needed",
            input=sanitized_input,
            output={
                "ambiguous": True,
                "message": (
                    f"You have {len(distinct_orders)} orders matching '{product_query}'. "
                    "Please specify which order ID you mean."
                ),
                "matching_orders": [
                    {
                        "order_id": item["order_id"],
                        "order_date": item["order_date"],
                        "delivered_on": item["delivered_on"],
                        "sku": item["sku"],
                        "product_name": item["product_name"],
                        "status": item["status"],
                    }
                    for item in formatted_items
                ],
            },
            security_flags=security_flags,
            ms=elapsed_ms(t0),
        )

    return ToolResult(
        tool="lookup_orders",
        status="ok",
        answer_type="calculated",
        input=sanitized_input,
        output={"count": len(formatted_items), "items": formatted_items},
        security_flags=security_flags,
        ms=elapsed_ms(t0),
    )
