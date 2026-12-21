"""Pydantic v2 schemas matching the mandatory HCL Section 6 API contract."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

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


class AskRequest(BaseModel):
    """Mandatory POST /ask request payload (Section 6)."""

    question: str = Field(..., min_length=1, max_length=4000)
    as_of_date: str | None = Field(default=None)

    @field_validator("question")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty or whitespace.")
        return cleaned

    @field_validator("as_of_date")
    @classmethod
    def _valid_iso_date(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        cleaned = value.strip()
        date.fromisoformat(cleaned)
        return cleaned


class SourceMetadataIn(BaseModel):
    """Mandatory Annex B Source Register metadata for POST /ingest."""

    doc_id: str = Field(..., min_length=1, max_length=100)
    title: str = Field(..., min_length=1, max_length=300)
    issuer: str = Field(..., min_length=1, max_length=200)
    authority_level: int = Field(..., ge=1, le=5)
    doc_type: Literal["regulation", "circular", "notice", "faq", "handbook", "unofficial"]
    version: str = Field(..., min_length=1, max_length=50)
    effective_from: str
    effective_to: str | None = None
    supersedes: str | None = None
    scope_categories: str = Field(..., min_length=1)
    scope_tiers: str = Field(..., min_length=1)
    provenance: str | None = None
    retrieved_on: str | None = None
    synthetic: Literal["Y", "N"] = "Y"

    @field_validator("effective_from")
    @classmethod
    def _valid_eff_from(cls, value: str) -> str:
        date.fromisoformat(value.strip())
        return value.strip()

    @field_validator("effective_to")
    @classmethod
    def _valid_eff_to(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        date.fromisoformat(value.strip())
        return value.strip()

    @field_validator("retrieved_on")
    @classmethod
    def _valid_retrieved_on(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        date.fromisoformat(value.strip())
        return value.strip()


class IngestResponse(BaseModel):
    """Mandatory POST /ingest response schema (Section 6)."""

    doc_id: str
    chunks_indexed: int
    status: str
    ocr_used: bool = False
    rules_activated: list[str] = Field(default_factory=list)
    rules_pending_review: list[dict[str, Any]] = Field(default_factory=list)


class SourcesResponse(BaseModel):
    """Response schema for GET /sources."""

    count: int
    sources: list[dict[str, Any]]


class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    status: str
    api: str
    sqlite: dict[str, Any]
    vector_store: dict[str, Any]
    llm: dict[str, Any]
