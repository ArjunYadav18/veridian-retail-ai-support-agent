"""Pydantic v2 schemas matching the mandatory HCL Section 6 API contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

AnswerType = Literal[
    "retrieved_fact",
    "calculated",
    "not_found",
    "clarification_needed",
    "refused",
    "conflict_flagged",
]

QuestionCategory = Literal[
    "POLICY",
    "PROCEDURE",
    "ORDER",
    "RETURN",
    "REFUND",
    "WARRANTY",
    "MULTI_STEP",
    "RETURN_ACTION",
    "OUT_OF_SCOPE",
    "UNAUTHORIZED",
]

NOT_FOUND_MESSAGE = "I could not find this information in the authorised sources."


class CitationItem(BaseModel):
    doc_id: str
    title: str
    section: str
    page: int
    version: str
    effective_from: str


class AskResponse(BaseModel):
    """Exact Section 6.1 response schema for POST /ask."""

    trace_id: str
    answer: str
    answer_type: AnswerType
    citations: list[CitationItem] = Field(default_factory=list)
    tools_invoked: list[dict[str, Any]] = Field(default_factory=list)
    applied_rules: list[dict[str, Any]] = Field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    explanation: str
    as_of_date: str


class PlannerOutput(BaseModel):
    """Structured JSON schema for conditional LLM #1 (intent & entity planner)."""

    question_category: QuestionCategory
    needs_personal_data: bool = False
    needs_retrieval: bool = True
    target_parameter: str | None = None
    category: str | None = None
    tier: str | None = None
    order_id: str | None = None
    sku: str | None = None
    product_query: str | None = None
    reason: str | None = None
    what_if_days: int | None = None
    what_if_tier: str | None = None
    what_if_reason: str | None = None
    what_if_as_of_date: str | None = None
    search_query: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class SynthesizerOutput(BaseModel):
    """Structured JSON schema for conditional LLM #2 (grounded synthesis)."""

    answer: str
    explanation: str
    cited_sources: list[str] = Field(default_factory=list)
    partial_evidence_note: str | None = None
