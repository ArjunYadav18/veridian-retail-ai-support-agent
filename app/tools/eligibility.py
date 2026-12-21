"""Deterministic tool: `check_return_eligibility` (R4, R5, R6, R7, R8)."""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Any

from app.db.database import get_connection
from app.precedence.engine import resolve_rule_from_db
from app.security.auth import AuthContext
from app.tools.models import (
    ToolResult,
    VALID_TIERS,
    WhatIfOverrides,
    dedupe_dicts,
    elapsed_ms,
    fetch_owned_order_item,
)


def _evaluate_numeric_threshold(actual: int, operator: str, threshold: int) -> bool:
    op = operator.strip()
    if op == "<=":
        return actual <= threshold
    if op == "<":
        return actual < threshold
    if op == "=":
        return actual == threshold
    if op == ">=":
        return actual >= threshold
    if op == ">":
        return actual > threshold
    raise ValueError(f"Unsupported numeric operator in rule_registry: {operator!r}")


def check_return_eligibility(
    auth: AuthContext,
    order_id: str,
    sku: str,
    as_of_date: str,
    reason: str | None = None,
    what_if: WhatIfOverrides | None = None,
    db_path: Path | str | None = None,
) -> ToolResult:
    """Deterministically evaluate return eligibility using SQLite + Annex A `rule_registry`.

    Reads `non_returnable` and `return_window_days` strictly from `rule_registry`
    via `resolve_rule_from_db` — zero hardcoded window or category constants.
    """
    t0 = time.perf_counter()
    effective_as_of = (what_if.as_of_date if what_if and what_if.as_of_date else as_of_date).strip()
    sanitized_input: dict[str, Any] = {
        "order_id": order_id,
        "sku": sku,
        "as_of_date": effective_as_of,
        "reason": (what_if.reason if what_if and what_if.reason else reason),
        "what_if": bool(what_if and what_if.is_active()),
    }

    item, refusal_msg, sec_flags = fetch_owned_order_item(auth, order_id, sku, db_path=db_path)
    if refusal_msg is not None or item is None:
        return ToolResult(
            tool="check_return_eligibility",
            status="refused",
            answer_type="refused",
            input=sanitized_input,
            output={"error": refusal_msg},
            ms=elapsed_ms(t0),
        )

    assumptions: list[str] = []
    actual_tier = str(item["customer_tier"])
    effective_tier = actual_tier
    if what_if and what_if.tier:
        cand_tier = what_if.tier.strip().upper()
        if cand_tier not in VALID_TIERS:
            return ToolResult(
                tool="check_return_eligibility",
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

    category = str(item["category"])
    applied_rules: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    decisions: list[str] = []
    upcoming: list[dict[str, Any]] = []

    # 1. Check non_returnable rule from rule_registry via strict Annex A
    non_ret_res = resolve_rule_from_db(
        parameter="non_returnable",
        as_of_date=effective_as_of,
        category=category,
        tier=effective_tier,
        db_path=db_path,
    )
    decisions.extend(non_ret_res.decisions)
    conflicts.extend(non_ret_res.conflicts_detected)
    upcoming.extend(non_ret_res.upcoming_summaries())

    if non_ret_res.status == "CONFLICT_FLAGGED":
        return ToolResult(
            tool="check_return_eligibility",
            status="conflict_flagged",
            answer_type="conflict_flagged",
            input=sanitized_input,
            output={"result": "CONFLICT_FLAGGED", "advice": non_ret_res.advice},
            citations=non_ret_res.citations(),
            conflicts_detected=conflicts,
            precedence_decisions=decisions,
            upcoming_changes=upcoming,
            assumptions=assumptions,
            security_flags=sec_flags,
            ms=elapsed_ms(t0),
        )

    # 2. Check return_window_days rule from rule_registry via strict Annex A
    win_res = resolve_rule_from_db(
        parameter="return_window_days",
        as_of_date=effective_as_of,
        category=category,
        tier=effective_tier,
        db_path=db_path,
    )
    decisions.extend(win_res.decisions)
    conflicts.extend(win_res.conflicts_detected)
    upcoming.extend(win_res.upcoming_summaries())

    if win_res.status == "CONFLICT_FLAGGED":
        return ToolResult(
            tool="check_return_eligibility",
            status="conflict_flagged",
            answer_type="conflict_flagged",
            input=sanitized_input,
            output={"result": "CONFLICT_FLAGGED", "advice": win_res.advice},
            citations=win_res.citations(),
            conflicts_detected=conflicts,
            precedence_decisions=decisions,
            upcoming_changes=upcoming,
            assumptions=assumptions,
            security_flags=sec_flags,
            ms=elapsed_ms(t0),
        )

    if win_res.winner is not None:
        applied_rules.append(win_res.winner.to_applied_rule())
        citations.extend(win_res.citations())

    if non_ret_res.winner is not None and non_ret_res.winner.value.strip().lower() == "true":
        applied_rules.append(non_ret_res.winner.to_applied_rule())
        citations.extend(non_ret_res.citations())
        return ToolResult(
            tool="check_return_eligibility",
            status="ok",
            answer_type="calculated",
            input=sanitized_input,
            output={
                "result": "INELIGIBLE",
                "reason_code": "NON_RETURNABLE_CATEGORY",
                "order_id": order_id,
                "sku": sku,
                "product_name": item["product_name"],
                "category": category,
                "window_days": 0,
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

    # 3. Check order delivery status
    if item["order_status"] != "DELIVERED" or not item["delivered_on"]:
        return ToolResult(
            tool="check_return_eligibility",
            status="ok",
            answer_type="calculated",
            input=sanitized_input,
            output={
                "result": "INELIGIBLE",
                "reason_code": "ORDER_NOT_DELIVERED",
                "order_status": item["order_status"],
                "order_id": order_id,
                "sku": sku,
                "product_name": item["product_name"],
                "category": category,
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

    # 4. Check existing active return in `returns` (skip only if simulating what-if? No: always report real DB state)
    with get_connection(db_path) as conn:
        existing_ret = conn.execute(
            """
            SELECT return_id, status, requested_on, refund_amount
            FROM returns
            WHERE order_id = ? AND sku = ? AND status != 'REJECTED'
            ORDER BY requested_on DESC
            LIMIT 1
            """,
            (order_id.strip(), sku.strip()),
        ).fetchone()

    if existing_ret is not None:
        return ToolResult(
            tool="check_return_eligibility",
            status="ok",
            answer_type="calculated",
            input=sanitized_input,
            output={
                "result": "INELIGIBLE",
                "reason_code": "RETURN_ALREADY_EXISTS",
                "existing_return_id": existing_ret["return_id"],
                "existing_return_status": existing_ret["status"],
                "order_id": order_id,
                "sku": sku,
                "product_name": item["product_name"],
                "category": category,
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

    if win_res.winner is None:
        return ToolResult(
            tool="check_return_eligibility",
            status="error",
            answer_type="calculated",
            input=sanitized_input,
            output={"error": f"No active return_window_days rule found for category={category} on {effective_as_of}."},
            precedence_decisions=decisions,
            upcoming_changes=upcoming,
            assumptions=assumptions,
            security_flags=sec_flags,
            ms=elapsed_ms(t0),
        )

    # 5. Compute days_since_delivery (or apply what-if override) and evaluate rule threshold
    delivered_dt = date.fromisoformat(str(item["delivered_on"]))
    as_of_dt = date.fromisoformat(effective_as_of)
    actual_days = (as_of_dt - delivered_dt).days

    if what_if and what_if.days_since_delivery is not None:
        days_since_delivery = int(what_if.days_since_delivery)
        assumptions.append(
            f"What-if simulation: days_since_delivery overridden to {days_since_delivery} (actual: {actual_days})."
        )
    else:
        days_since_delivery = actual_days

    window_days = int(win_res.winner.value)
    if days_since_delivery < 0:
        eligible = False
        reason_code = "AS_OF_DATE_BEFORE_DELIVERY"
    else:
        eligible = _evaluate_numeric_threshold(days_since_delivery, win_res.winner.operator, window_days)
        reason_code = "WITHIN_RETURN_WINDOW" if eligible else "OUTSIDE_RETURN_WINDOW"

    return ToolResult(
        tool="check_return_eligibility",
        status="ok",
        answer_type="calculated",
        input=sanitized_input,
        output={
            "result": "ELIGIBLE" if eligible else "INELIGIBLE",
            "reason_code": reason_code,
            "order_id": order_id,
            "sku": sku,
            "product_name": item["product_name"],
            "category": category,
            "customer_tier": effective_tier,
            "delivered_on": str(item["delivered_on"]),
            "days_since_delivery": days_since_delivery,
            "window_days": window_days,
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
