"""Typed LangGraph state for the Veridian Retail Support Agent."""

from __future__ import annotations

from typing import Any, TypedDict

from app.retrieval.retriever import RetrievedChunk
from app.security.auth import AuthContext


class SupportGraphState(TypedDict, total=False):
    # Request inputs
    trace_id: str
    question: str
    sanitized_question: str
    as_of_date: str
    auth: AuthContext
    start_perf: float

    # Planning & intent
    question_category: str
    needs_personal_data: bool
    needs_retrieval: bool
    needs_llm_planner: bool
    needs_llm_synthesis: bool
    target_parameter: str | None
    category: str | None
    tier: str | None
    order_id: str | None
    sku: str | None
    product_query: str | None
    reason: str | None
    what_if_days: int | None
    what_if_tier: str | None
    what_if_reason: str | None
    what_if_as_of_date: str | None
    search_query: str

    # Retrieval & Precedence outputs
    sources_retrieved: list[dict[str, Any]]
    active_chunks: list[RetrievedChunk]
    upcoming_changes: list[dict[str, Any]]
    precedence_decisions: list[str]
    conflicts_detected: list[dict[str, Any]]
    applied_rules: list[dict[str, Any]]
    candidate_citations: list[dict[str, Any]]
    policy_rule_result: dict[str, Any] | None

    # Deterministic tool outputs
    tools_invoked: list[dict[str, Any]]
    tool_outputs: dict[str, Any]
    assumptions: list[str]
    security_flags: list[str]

    # Gate / Final response fields
    short_circuit: bool
    answer_type: str
    answer: str
    explanation: str
    citations: list[dict[str, Any]]
    partial_evidence_note: str | None

    # LLM telemetry
    llm_calls: int
    tokens: int
    model_used: str

    # Final validated response dict & audit record
    final_response: dict[str, Any]
    audit_record: dict[str, Any]
