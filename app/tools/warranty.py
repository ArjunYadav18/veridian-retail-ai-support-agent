"""Deterministic tool: `check_warranty` using `products.warranty_months` + `rule_registry` (R5, R6)."""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Any

from dateutil.relativedelta import relativedelta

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


def check_warranty(
    auth: AuthContext,
    order_id: str,
    sku: str,
    as_of_date: str,
    what_if: WhatIfOverrides | None = None,
    db_path: Path | str | None = None,
) -> ToolResult:
    """Deterministically verify warranty status from delivery date, base SKU warranty, and tier extension."""
    t0 = time.perf_counter()
    effective_as_of = (what_if.as_of_date if what_if and what_if.as_of_date else as_of_date).strip()
    sanitized_input: dict[str, Any] = {
        "order_id": order_id,
        "sku": sku,
        "as_of_date": effective_as_of,
        "what_if": bool(what_if and what_if.is_active()),
    }

    item, refusal_msg, sec_flags = fetch_owned_order_item(auth, order_id, sku, db_path=db_path)
    if refusal_msg is not None or item is None:
        return ToolResult(
            tool="check_warranty",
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
                tool="check_warranty",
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
    base_months = int(item["warranty_months"])
    applied_rules: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    decisions: list[str] = []
    upcoming: list[dict[str, Any]] = []

    ext_months = 0
    if base_months > 0:
        ext_res = resolve_rule_from_db(
            parameter="warranty_extension_months",
            as_of_date=effective_as_of,
            category=category,
            tier=effective_tier,
            db_path=db_path,
        )
        decisions.extend(ext_res.decisions)
        conflicts.extend(ext_res.conflicts_detected)
        upcoming.extend(ext_res.upcoming_summaries())
        if ext_res.status == "CONFLICT_FLAGGED":
            return ToolResult(
                tool="check_warranty",
                status="conflict_flagged",
                answer_type="conflict_flagged",
                input=sanitized_input,
                output={"result": "CONFLICT_FLAGGED", "advice": ext_res.advice},
                citations=ext_res.citations(),
                conflicts_detected=conflicts,
                precedence_decisions=decisions,
                upcoming_changes=upcoming,
                assumptions=assumptions,
                security_flags=sec_flags,
                ms=elapsed_ms(t0),
            )
        if ext_res.winner is not None:
            ext_months = int(ext_res.winner.value)
            applied_rules.append(ext_res.winner.to_applied_rule())
            citations.extend(ext_res.citations())

    if item["order_status"] != "DELIVERED" or not item["delivered_on"]:
        return ToolResult(
            tool="check_warranty",
            status="ok",
            answer_type="calculated",
            input=sanitized_input,
            output={
                "warranty_status": "NOT_DELIVERED",
                "order_status": item["order_status"],
                "order_id": order_id,
                "sku": sku,
                "product_name": item["product_name"],
                "base_warranty_months": base_months,
                "extension_months": ext_months,
                "total_warranty_months": base_months + ext_months if base_months > 0 else 0,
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

    if base_months == 0:
        return ToolResult(
            tool="check_warranty",
            status="ok",
            answer_type="calculated",
            input=sanitized_input,
            output={
                "warranty_status": "NO_WARRANTY",
                "order_id": order_id,
                "sku": sku,
                "product_name": item["product_name"],
                "category": category,
                "delivered_on": str(item["delivered_on"]),
                "base_warranty_months": 0,
                "extension_months": 0,
                "total_warranty_months": 0,
                "expiry_date": None,
                "days_remaining": 0,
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

    delivered_dt = date.fromisoformat(str(item["delivered_on"]))
    as_of_dt = date.fromisoformat(effective_as_of)
    total_months = base_months + ext_months
    expiry_dt = delivered_dt + relativedelta(months=total_months)
    days_remaining = (expiry_dt - as_of_dt).days
    under_warranty = as_of_dt <= expiry_dt

    return ToolResult(
        tool="check_warranty",
        status="ok",
        answer_type="calculated",
        input=sanitized_input,
        output={
            "warranty_status": "UNDER_WARRANTY" if under_warranty else "EXPIRED",
            "order_id": order_id,
            "sku": sku,
            "product_name": item["product_name"],
            "category": category,
            "customer_tier": effective_tier,
            "delivered_on": delivered_dt.isoformat(),
            "base_warranty_months": base_months,
            "extension_months": ext_months,
            "total_warranty_months": total_months,
            "expiry_date": expiry_dt.isoformat(),
            "days_remaining": max(0, days_remaining),
            "days_expired": max(0, -days_remaining),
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
