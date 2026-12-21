"""Deterministic tool: `calculate_refund` using Decimal arithmetic & `rule_registry` (R5, R6)."""

from __future__ import annotations

import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from app.precedence.engine import resolve_rule_from_db
from app.security.auth import AuthContext
from app.tools.models import (
    ToolResult,
    VALID_REASONS,
    VALID_TIERS,
    WhatIfOverrides,
    dedupe_dicts,
    elapsed_ms,
    fetch_owned_order_item,
)

PENNY = Decimal("0.01")


def _money(val: Decimal) -> float:
    return float(val.quantize(PENNY, rounding=ROUND_HALF_UP))


def calculate_refund(
    auth: AuthContext,
    order_id: str,
    sku: str,
    as_of_date: str,
    reason: str | None = None,
    qty: int | None = None,
    what_if: WhatIfOverrides | None = None,
    db_path: Path | str | None = None,
) -> ToolResult:
    """Compute exact refund breakdown using Decimal math on `order_items.net_unit_price`.

    - Never uses `products.price` (list price); uses `net_unit_price * qty`.
    - Reads `restocking_fee_pct`, `reverse_shipping_fee`, `fee_waiver_reasons`, and
      `auto_refund_limit` strictly from `rule_registry` via Annex A PrecedenceEngine.
    - Flags `requires_human_approval` when `refund_amount > auto_refund_limit`.
    """
    t0 = time.perf_counter()
    effective_as_of = (what_if.as_of_date if what_if and what_if.as_of_date else as_of_date).strip()

    sanitized_input: dict[str, Any] = {
        "order_id": order_id,
        "sku": sku,
        "as_of_date": effective_as_of,
        "reason": (what_if.reason if what_if and what_if.reason else reason),
        "qty": (what_if.qty if what_if and what_if.qty is not None else qty),
        "what_if": bool(what_if and what_if.is_active()),
    }

    item, refusal_msg, sec_flags = fetch_owned_order_item(auth, order_id, sku, db_path=db_path)
    if refusal_msg is not None or item is None:
        return ToolResult(
            tool="calculate_refund",
            status="refused",
            answer_type="refused",
            input=sanitized_input,
            output={"error": refusal_msg},
            ms=elapsed_ms(t0),
        )

    assumptions: list[str] = []

    # Resolve reason (default CHANGED_MIND with explicit assumption per Section 6.1 example)
    raw_reason = what_if.reason if (what_if and what_if.reason) else reason
    if not raw_reason:
        effective_reason = "CHANGED_MIND"
        assumptions.append("Reason not stated: assuming change of mind.")
    else:
        effective_reason = raw_reason.strip().upper()
        if effective_reason not in VALID_REASONS:
            return ToolResult(
                tool="calculate_refund",
                status="error",
                answer_type="calculated",
                input=sanitized_input,
                output={"error": f"Invalid return reason: {raw_reason!r}"},
                security_flags=sec_flags,
                ms=elapsed_ms(t0),
            )
        if what_if and what_if.reason:
            assumptions.append(f"What-if simulation: return reason overridden to {effective_reason}.")

    # Resolve tier
    actual_tier = str(item["customer_tier"])
    effective_tier = actual_tier
    if what_if and what_if.tier:
        cand_tier = what_if.tier.strip().upper()
        if cand_tier not in VALID_TIERS:
            return ToolResult(
                tool="calculate_refund",
                status="error",
                answer_type="calculated",
                input=sanitized_input,
                output={"error": f"Invalid simulated tier: {what_if.tier!r}"},
                security_flags=sec_flags,
                ms=elapsed_ms(t0),
            )
        effective_tier = cand_tier
        if effective_tier != actual_tier:
            assumptions.append(
                f"What-if simulation: customer tier overridden to {effective_tier} (actual: {actual_tier})."
            )

    if what_if and what_if.as_of_date and what_if.as_of_date != as_of_date:
        assumptions.append(
            f"What-if simulation: evaluation date overridden to {effective_as_of} (actual: {as_of_date})."
        )

    # Resolve quantity (1..order_item.qty)
    purchased_qty = int(item["qty"])
    req_qty = what_if.qty if (what_if and what_if.qty is not None) else qty
    effective_qty = purchased_qty if req_qty is None else int(req_qty)
    if effective_qty < 1 or effective_qty > purchased_qty:
        return ToolResult(
            tool="calculate_refund",
            status="error",
            answer_type="calculated",
            input=sanitized_input,
            output={"error": f"Requested qty ({effective_qty}) must be between 1 and purchased qty ({purchased_qty})."},
            security_flags=sec_flags,
            ms=elapsed_ms(t0),
        )
    if what_if and what_if.qty is not None and effective_qty != purchased_qty:
        assumptions.append(f"What-if simulation: return quantity overridden to {effective_qty} of {purchased_qty}.")

    category = str(item["category"])
    applied_rules: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    decisions: list[str] = []
    upcoming: list[dict[str, Any]] = []

    # Resolve all fee & approval parameters dynamically from rule_registry via Annex A
    waiver_res = resolve_rule_from_db("fee_waiver_reasons", effective_as_of, category, effective_tier, db_path)
    restock_res = resolve_rule_from_db("restocking_fee_pct", effective_as_of, category, effective_tier, db_path)
    ship_res = resolve_rule_from_db("reverse_shipping_fee", effective_as_of, category, effective_tier, db_path)
    limit_res = resolve_rule_from_db("auto_refund_limit", effective_as_of, category, effective_tier, db_path)

    for res in (waiver_res, restock_res, ship_res, limit_res):
        decisions.extend(res.decisions)
        conflicts.extend(res.conflicts_detected)
        upcoming.extend(res.upcoming_summaries())
        if res.status == "CONFLICT_FLAGGED":
            return ToolResult(
                tool="calculate_refund",
                status="conflict_flagged",
                answer_type="conflict_flagged",
                input=sanitized_input,
                output={"result": "CONFLICT_FLAGGED", "parameter": res.parameter, "advice": res.advice},
                citations=res.citations(),
                conflicts_detected=conflicts,
                precedence_decisions=decisions,
                upcoming_changes=upcoming,
                assumptions=assumptions,
                security_flags=sec_flags,
                ms=elapsed_ms(t0),
            )

    # Determine if fees are waived under RET-POL-2024#4.2 (from rule_registry, not hardcoded)
    waiver_reasons: set[str] = set()
    if waiver_res.winner is not None:
        waiver_reasons = {
            t.strip().upper() for t in waiver_res.winner.value.split(";") if t.strip()
        }

    fees_waived = effective_reason in waiver_reasons

    net_unit_price = Decimal(str(item["net_unit_price"])).quantize(PENNY, rounding=ROUND_HALF_UP)
    list_unit_price = Decimal(str(item["list_price"])).quantize(PENNY, rounding=ROUND_HALF_UP)
    gross_amount = (net_unit_price * Decimal(effective_qty)).quantize(PENNY, rounding=ROUND_HALF_UP)

    if fees_waived:
        restocking_pct = Decimal("0")
        restocking_fee = Decimal("0.00")
        reverse_shipping_fee = Decimal("0.00")
        if waiver_res.winner is not None:
            applied_rules.append(waiver_res.winner.to_applied_rule())
            citations.extend(waiver_res.citations())
    else:
        if restock_res.winner is None or ship_res.winner is None:
            return ToolResult(
                tool="calculate_refund",
                status="error",
                answer_type="calculated",
                input=sanitized_input,
                output={"error": "Missing active restocking_fee_pct or reverse_shipping_fee rule in rule_registry."},
                precedence_decisions=decisions,
                assumptions=assumptions,
                security_flags=sec_flags,
                ms=elapsed_ms(t0),
            )
        restocking_pct = Decimal(str(restock_res.winner.value))
        restocking_fee = (gross_amount * restocking_pct / Decimal("100")).quantize(
            PENNY, rounding=ROUND_HALF_UP
        )
        reverse_shipping_fee = Decimal(str(ship_res.winner.value)).quantize(
            PENNY, rounding=ROUND_HALF_UP
        )
        applied_rules.append(restock_res.winner.to_applied_rule())
        applied_rules.append(ship_res.winner.to_applied_rule())
        citations.extend(restock_res.citations())
        citations.extend(ship_res.citations())

    refund_amount = max(
        Decimal("0.00"),
        gross_amount - restocking_fee - reverse_shipping_fee,
    ).quantize(PENNY, rounding=ROUND_HALF_UP)

    if limit_res.winner is None:
        return ToolResult(
            tool="calculate_refund",
            status="error",
            answer_type="calculated",
            input=sanitized_input,
            output={"error": "Missing active auto_refund_limit rule in rule_registry."},
            precedence_decisions=decisions,
            assumptions=assumptions,
            security_flags=sec_flags,
            ms=elapsed_ms(t0),
        )

    auto_refund_limit = Decimal(str(limit_res.winner.value)).quantize(PENNY, rounding=ROUND_HALF_UP)
    applied_rules.append(limit_res.winner.to_applied_rule())
    citations.extend(limit_res.citations())
    requires_human_approval = refund_amount > auto_refund_limit

    return ToolResult(
        tool="calculate_refund",
        status="ok",
        answer_type="calculated",
        input=sanitized_input,
        output={
            "order_id": order_id,
            "sku": sku,
            "product_name": item["product_name"],
            "category": category,
            "customer_tier": effective_tier,
            "reason": effective_reason,
            "qty": effective_qty,
            "list_unit_price": _money(list_unit_price),
            "net_unit_price": _money(net_unit_price),
            "gross_amount": _money(gross_amount),
            "restocking_fee_pct": float(restocking_pct),
            "restocking_fee": _money(restocking_fee),
            "reverse_shipping_fee": _money(reverse_shipping_fee),
            "fees_waived_for_reason": fees_waived,
            "refund_amount": _money(refund_amount),
            "auto_refund_limit": _money(auto_refund_limit),
            "requires_human_approval": requires_human_approval,
            "is_what_if": bool(what_if and what_if.is_active()),
        },
        applied_rules=dedupe_dicts(applied_rules, ("rule_id",)),
        citations=dedupe_dicts(citations, ("doc_id", "section")),
        conflicts_detected=conflicts,
        precedence_decisions=decisions,
        upcoming_changes=upcoming,
        assumptions=assumptions,
        security_flags=sec_flags,
        ms=elapsed_ms(t0),
    )
