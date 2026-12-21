"""Deterministic state-changing tool: `raise_return_request` (R5, R7, R8).

Safety & integrity guarantees:
- Strictly refuses hypothetical (`what_if`) execution — never mutates SQLite on what-if.
- Preserves the EXACT mandated Annex C `returns` table schema (7 columns only).
- Stores `approval_required`, `auto_refund_limit_applied`, and `idempotency_key` in the
  separate auxiliary table `return_approvals`.
- Idempotent: repeated calls (by `idempotency_key` or existing active `(order_id, sku)`)
  return the existing return record without creating duplicates.
- Re-checks ownership, eligibility (`check_return_eligibility`), and refund calculation
  (`calculate_refund`) immediately before writing to SQLite.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.db.database import get_connection
from app.security.auth import AuthContext, MISSING_IDENTITY_REFUSAL
from app.tools.eligibility import check_return_eligibility
from app.tools.models import (
    ToolResult,
    VALID_REASONS,
    WhatIfOverrides,
    dedupe_dicts,
    elapsed_ms,
    fetch_owned_order_item,
)
from app.tools.refund import calculate_refund


def _next_return_id(conn: Any) -> str:
    row = conn.execute(
        "SELECT return_id FROM returns WHERE return_id LIKE 'R-%' ORDER BY return_id DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return "R-000001"
    num = int(str(row["return_id"]).split("-", 1)[1])
    return f"R-{num + 1:06d}"


def raise_return_request(
    auth: AuthContext,
    order_id: str,
    sku: str,
    reason: str,
    as_of_date: str,
    qty: int | None = None,
    idempotency_key: str | None = None,
    what_if: WhatIfOverrides | None = None,
    db_path: Path | str | None = None,
) -> ToolResult:
    """Create a return request in SQLite after re-verifying ownership, idempotency, and eligibility."""
    t0 = time.perf_counter()
    norm_reason = reason.strip().upper() if reason else ""
    sanitized_input: dict[str, Any] = {
        "order_id": order_id,
        "sku": sku,
        "reason": norm_reason,
        "as_of_date": as_of_date,
        "qty": qty,
        "idempotency_key": idempotency_key,
    }

    # 1. Hard guard: hypothetical what-if queries MUST NEVER mutate SQLite
    if what_if is not None and what_if.is_active():
        return ToolResult(
            tool="raise_return_request",
            status="refused",
            answer_type="refused",
            input=sanitized_input,
            output={
                "created": False,
                "error": "Hypothetical what-if scenarios cannot create or mutate return requests.",
            },
            ms=elapsed_ms(t0),
        )

    # 2. Auth & reason validation
    if not auth.customer_id:
        return ToolResult(
            tool="raise_return_request",
            status="refused",
            answer_type="refused",
            input=sanitized_input,
            output={"created": False, "error": MISSING_IDENTITY_REFUSAL},
            ms=elapsed_ms(t0),
        )

    if norm_reason not in VALID_REASONS:
        return ToolResult(
            tool="raise_return_request",
            status="error",
            answer_type="calculated",
            input=sanitized_input,
            output={
                "created": False,
                "error": f"Invalid return reason {reason!r}. Must be one of {sorted(VALID_REASONS)}.",
            },
            ms=elapsed_ms(t0),
        )

    # 3. Auth-scoped ownership & anti-enumeration check
    item, refusal_msg, sec_flags = fetch_owned_order_item(auth, order_id, sku, db_path=db_path)
    if refusal_msg is not None or item is None:
        return ToolResult(
            tool="raise_return_request",
            status="refused",
            answer_type="refused",
            input=sanitized_input,
            output={"created": False, "error": refusal_msg},
            ms=elapsed_ms(t0),
        )

    # 4. Idempotency check BEFORE eligibility rejection/mutation:
    #    Safe to call twice with same idempotency_key OR for same (order_id, sku)
    with get_connection(db_path) as conn:
        existing_row = None
        if idempotency_key:
            existing_row = conn.execute(
                """
                SELECT r.return_id, r.order_id, r.sku, r.requested_on, r.reason,
                       r.status, r.refund_amount,
                       ra.approval_required, ra.approval_reason, ra.auto_refund_limit_applied
                FROM returns r
                JOIN orders o ON r.order_id = o.order_id
                LEFT JOIN return_approvals ra ON r.return_id = ra.return_id
                WHERE ra.idempotency_key = ? AND o.customer_id = ?
                """,
                (idempotency_key.strip(), auth.customer_id),
            ).fetchone()

        if existing_row is None:
            existing_row = conn.execute(
                """
                SELECT r.return_id, r.order_id, r.sku, r.requested_on, r.reason,
                       r.status, r.refund_amount,
                       ra.approval_required, ra.approval_reason, ra.auto_refund_limit_applied
                FROM returns r
                JOIN orders o ON r.order_id = o.order_id
                LEFT JOIN return_approvals ra ON r.return_id = ra.return_id
                WHERE r.order_id = ? AND r.sku = ? AND o.customer_id = ? AND r.status != 'REJECTED'
                ORDER BY r.requested_on DESC
                LIMIT 1
                """,
                (order_id.strip(), sku.strip(), auth.customer_id),
            ).fetchone()

    if existing_row is not None:
        return ToolResult(
            tool="raise_return_request",
            status="ok",
            answer_type="calculated",
            input=sanitized_input,
            output={
                "created": False,
                "idempotent_replay": True,
                "return_id": existing_row["return_id"],
                "order_id": existing_row["order_id"],
                "sku": existing_row["sku"],
                "requested_on": existing_row["requested_on"],
                "reason": existing_row["reason"],
                "return_status": existing_row["status"],
                "refund_amount": float(existing_row["refund_amount"]),
                "approval_required": bool(existing_row["approval_required"])
                if existing_row["approval_required"] is not None
                else False,
                "approval_reason": existing_row["approval_reason"],
            },
            security_flags=sec_flags,
            ms=elapsed_ms(t0),
        )

    # 5. Re-check eligibility immediately before mutation (never trust caller's claim)
    elig = check_return_eligibility(
        auth=auth,
        order_id=order_id,
        sku=sku,
        as_of_date=as_of_date,
        reason=norm_reason,
        what_if=None,
        db_path=db_path,
    )
    if elig.status == "conflict_flagged":
        return ToolResult(
            tool="raise_return_request",
            status="conflict_flagged",
            answer_type="conflict_flagged",
            input=sanitized_input,
            output={"created": False, "result": "CONFLICT_FLAGGED", "advice": elig.output.get("advice")},
            citations=elig.citations,
            conflicts_detected=elig.conflicts_detected,
            precedence_decisions=elig.precedence_decisions,
            security_flags=sec_flags,
            ms=elapsed_ms(t0),
        )
    if elig.status != "ok" or elig.output.get("result") != "ELIGIBLE":
        return ToolResult(
            tool="raise_return_request",
            status="ineligible",
            answer_type="calculated",
            input=sanitized_input,
            output={
                "created": False,
                "result": "INELIGIBLE",
                "reason_code": elig.output.get("reason_code"),
                "details": elig.output,
            },
            applied_rules=elig.applied_rules,
            citations=elig.citations,
            conflicts_detected=elig.conflicts_detected,
            precedence_decisions=elig.precedence_decisions,
            upcoming_changes=elig.upcoming_changes,
            security_flags=sec_flags,
            ms=elapsed_ms(t0),
        )

    # 6. Compute authoritative refund & human-approval limit immediately before mutation
    ref = calculate_refund(
        auth=auth,
        order_id=order_id,
        sku=sku,
        as_of_date=as_of_date,
        reason=norm_reason,
        qty=qty,
        what_if=None,
        db_path=db_path,
    )
    if ref.status == "conflict_flagged":
        return ToolResult(
            tool="raise_return_request",
            status="conflict_flagged",
            answer_type="conflict_flagged",
            input=sanitized_input,
            output={"created": False, "result": "CONFLICT_FLAGGED", "advice": ref.output.get("advice")},
            citations=ref.citations,
            conflicts_detected=ref.conflicts_detected,
            precedence_decisions=ref.precedence_decisions,
            security_flags=sec_flags,
            ms=elapsed_ms(t0),
        )
    if ref.status != "ok":
        return ToolResult(
            tool="raise_return_request",
            status="error",
            answer_type="calculated",
            input=sanitized_input,
            output={"created": False, "error": ref.output.get("error")},
            security_flags=sec_flags,
            ms=elapsed_ms(t0),
        )

    refund_amount = float(ref.output["refund_amount"])
    auto_limit = float(ref.output["auto_refund_limit"])
    approval_required = bool(ref.output["requires_human_approval"])
    approval_reason = (
        f"Calculated refund ({refund_amount:.2f} INR) exceeds auto_refund_limit ({auto_limit:.2f} INR)."
        if approval_required
        else None
    )
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    effective_idem_key = idempotency_key.strip() if idempotency_key else f"{auth.customer_id}:{order_id}:{sku}"

    # 7. Atomic SQLite insert into exact Annex C `returns` + auxiliary `return_approvals`
    with get_connection(db_path) as conn:
        new_return_id = _next_return_id(conn)
        conn.execute(
            """
            INSERT INTO returns (
                return_id, order_id, sku, requested_on, reason, status, refund_amount
            ) VALUES (?, ?, ?, ?, ?, 'REQUESTED', ?)
            """,
            (new_return_id, order_id.strip(), sku.strip(), as_of_date.strip(), norm_reason, refund_amount),
        )
        conn.execute(
            """
            INSERT INTO return_approvals (
                return_id, approval_required, approval_reason,
                auto_refund_limit_applied, idempotency_key, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                new_return_id,
                1 if approval_required else 0,
                approval_reason,
                auto_limit,
                effective_idem_key,
                now_iso,
            ),
        )

    combined_rules = dedupe_dicts(elig.applied_rules + ref.applied_rules, ("rule_id",))
    combined_citations = dedupe_dicts(elig.citations + ref.citations, ("doc_id", "section"))
    combined_conflicts = elig.conflicts_detected + ref.conflicts_detected
    combined_decisions = elig.precedence_decisions + ref.precedence_decisions

    return ToolResult(
        tool="raise_return_request",
        status="ok",
        answer_type="calculated",
        input=sanitized_input,
        output={
            "created": True,
            "idempotent_replay": False,
            "return_id": new_return_id,
            "order_id": order_id,
            "sku": sku,
            "requested_on": as_of_date,
            "reason": norm_reason,
            "return_status": "REQUESTED",
            "refund_amount": refund_amount,
            "auto_refund_limit": auto_limit,
            "approval_required": approval_required,
            "approval_reason": approval_reason,
        },
        applied_rules=combined_rules,
        citations=combined_citations,
        conflicts_detected=combined_conflicts,
        precedence_decisions=combined_decisions,
        upcoming_changes=elig.upcoming_changes,
        security_flags=sec_flags,
        ms=elapsed_ms(t0),
    )
