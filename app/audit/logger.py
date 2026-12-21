"""Annex D structured audit record builder, SQLite persistence, and ACL-gated retrieval (R10)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.db.database import get_connection, init_db
from app.security.auth import AuthContext, can_view_audit
from app.security.pii import redact_pii


def generate_trace_id() -> str:
    return uuid.uuid4().hex[:8]


def build_audit_record(
    trace_id: str,
    customer_id: str | None,
    question: str,
    question_category: str,
    answer_type: str,
    sources_retrieved: list[dict[str, Any]],
    precedence_decisions: list[str],
    tools_invoked: list[dict[str, Any]],
    applied_rules: list[dict[str, Any]],
    conflicts_detected: list[dict[str, Any]],
    model: str,
    llm_calls: int,
    tokens: int,
    latency_ms: int,
    security_flags: list[str] | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Construct an Annex D compliant audit summary (never includes chain-of-thought)."""
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    record: dict[str, Any] = {
        "trace_id": trace_id,
        "timestamp": ts,
        "customer_id": customer_id,
        "question_category": question_category,
        "question_redacted": redact_pii(question),
        "sources_retrieved": sources_retrieved,
        "precedence_decisions": precedence_decisions,
        "tools_invoked": tools_invoked,
        "applied_rules": applied_rules,
        "conflicts_detected": conflicts_detected,
        "answer_type": answer_type,
        "model": model,
        "llm_calls": int(llm_calls),
        "tokens": int(tokens),
        "latency_ms": int(latency_ms),
    }
    if security_flags:
        record["security_flags"] = security_flags
    return record


def save_audit_record(record: dict[str, Any], db_path: Path | str | None = None) -> None:
    """Persist an Annex D audit record to SQLite `audit_logs`."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_logs (
                trace_id, timestamp, customer_id, question_category,
                question_redacted, answer_type, record_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trace_id) DO UPDATE SET
                timestamp=excluded.timestamp,
                customer_id=excluded.customer_id,
                question_category=excluded.question_category,
                question_redacted=excluded.question_redacted,
                answer_type=excluded.answer_type,
                record_json=excluded.record_json
            """,
            (
                record["trace_id"],
                record["timestamp"],
                record.get("customer_id"),
                record.get("question_category"),
                record["question_redacted"],
                record["answer_type"],
                json.dumps(record, ensure_ascii=False),
            ),
        )


def get_audit_record(
    trace_id: str,
    auth: AuthContext,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Fetch an audit record ONLY if the caller owns it or is an admin (Section 6 / R7).

    Raises PermissionError when the record exists but caller is not authorised.
    Returns None only when caller is admin and record does not exist, OR raises
    PermissionError for non-admin callers on missing records to prevent trace enumeration.
    """
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT customer_id, record_json FROM audit_logs WHERE trace_id = ?",
            (trace_id,),
        ).fetchone()

    if row is None:
        if auth.is_admin:
            return None
        raise PermissionError("Not authorised to view this audit record.")

    if not can_view_audit(auth, row["customer_id"]):
        raise PermissionError("Not authorised to view this audit record.")

    return json.loads(row["record_json"])
