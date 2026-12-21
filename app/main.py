"""FastAPI application implementing the mandatory HCL Section 6 API contract.

Endpoints:
- POST /ask              : Ask a support question (header X-Customer-Id, body question & optional as_of_date)
- POST /ingest           : Live document ingestion (multipart file + Annex B metadata JSON + optional rules JSON)
- GET  /health           : Readiness status of API, SQLite, ChromaDB/BM25 vector store, and LLM
- GET  /audit/{trace_id} : Full Annex D audit record (restricted to asking customer or admin)
- GET  /sources          : Source Register listing all ingested documents and metadata
- POST /admin/load-data  : Admin CSV loader endpoint (mirrors `python scripts/load_data.py --dir <path>`)
"""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from pydantic import ValidationError

from app.audit.logger import get_audit_record
from app.config import Settings, get_settings
from app.db.database import get_connection, init_db
from app.graph.workflow import SupportOrchestrator
from app.ingestion.parser import IMAGE_EXTENSIONS
from app.ingestion.pipeline import ingest_document
from app.llm.client import LLMClient
from app.retrieval.retriever import RetrievalStore, build_dense_baseline_store, build_hybrid_store
from app.schemas.models import (
    AskRequest,
    AskResponse,
    HealthResponse,
    IngestResponse,
    SourceMetadataIn,
    SourcesResponse,
)
from app.security.auth import AuthContext
from scripts.load_data import load_csv_directory

ALLOWED_INGEST_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt"} | IMAGE_EXTENSIONS
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class AppRuntime:
    """Holds initialized runtime dependencies for FastAPI handlers."""

    def __init__(
        self,
        settings: Settings,
        retrieval_store: RetrievalStore | None = None,
        dense_store: RetrievalStore | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.settings = settings
        self._retrieval_store = retrieval_store
        self._dense_store = dense_store
        self._llm_client = llm_client
        self._orchestrator: SupportOrchestrator | None = None

    def ensure_initialized(self) -> None:
        init_db(self.settings.sqlite_path)
        if self._retrieval_store is None:
            if self.settings.retrieval_mode == "dense":
                self._retrieval_store = build_dense_baseline_store(self.settings.chroma_dir)
            else:
                self._retrieval_store = build_hybrid_store(
                    self.settings.chroma_dir,
                    embedding_model=self.settings.embedding_model,
                )
        if self._llm_client is None:
            self._llm_client = LLMClient(
                mock_llm=self.settings.mock_llm,
                ollama_base_url=self.settings.ollama_base_url,
                ollama_model=self.settings.ollama_model,
                enable_cloud_fallback=self.settings.enable_cloud_fallback,
            )
        if self._orchestrator is None:
            self._orchestrator = SupportOrchestrator(
                retrieval_store=self._retrieval_store,
                llm_client=self._llm_client,
                db_path=self.settings.sqlite_path,
            )

    @property
    def retrieval_store(self) -> RetrievalStore:
        self.ensure_initialized()
        assert self._retrieval_store is not None
        return self._retrieval_store

    @property
    def llm_client(self) -> LLMClient:
        self.ensure_initialized()
        assert self._llm_client is not None
        return self._llm_client

    @property
    def orchestrator(self) -> SupportOrchestrator:
        self.ensure_initialized()
        assert self._orchestrator is not None
        return self._orchestrator

    def close(self) -> None:
        if self._retrieval_store is not None:
            self._retrieval_store.close()
        if self._dense_store is not None:
            self._dense_store.close()


def create_app(
    settings: Settings | None = None,
    retrieval_store: RetrievalStore | None = None,
    dense_store: RetrievalStore | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    cfg = settings or get_settings()
    runtime = AppRuntime(
        settings=cfg,
        retrieval_store=retrieval_store,
        dense_store=dense_store,
        llm_client=llm_client,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        runtime.ensure_initialized()
        yield
        runtime.close()

    application = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        description="HCL AI Engineer Hackathon — Grounded, Deterministic Retail Customer Support Agent",
        lifespan=lifespan,
    )
    application.state.runtime = runtime

    def _get_auth(
        x_customer_id: str | None = Header(default=None, alias="X-Customer-Id"),
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    ) -> AuthContext:
        return AuthContext.from_headers(
            x_customer_id=x_customer_id,
            x_admin_key=x_admin_key,
            expected_admin_key=cfg.admin_api_key,
        )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        rt: AppRuntime = application.state.runtime
        sqlite_status: dict[str, Any]
        try:
            with get_connection(cfg.sqlite_path) as conn:
                conn.execute("SELECT 1").fetchone()
                sqlite_status = {
                    "status": "ok",
                    "customers": conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0],
                    "orders": conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0],
                    "sources": conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0],
                    "rule_registry": conn.execute("SELECT COUNT(*) FROM rule_registry").fetchone()[0],
                }
        except Exception as exc:
            sqlite_status = {"status": "error", "error": str(exc)}

        vector_status: dict[str, Any]
        try:
            store = rt.retrieval_store
            vector_status = {
                "status": "ok",
                "collection": store.collection_name,
                "mode": store.mode,
                "chunks": store.count(),
            }
        except Exception as exc:
            vector_status = {"status": "error", "error": str(exc)}

        llm_status = rt.llm_client.check_health()

        overall = (
            "ok"
            if sqlite_status.get("status") == "ok"
            and vector_status.get("status") == "ok"
            and llm_status.get("status") == "ok"
            else "degraded"
        )
        return HealthResponse(
            status=overall,
            api="ok",
            sqlite=sqlite_status,
            vector_store=vector_status,
            llm=llm_status,
        )

    @application.get("/sources", response_model=SourcesResponse)
    def list_sources() -> SourcesResponse:
        with get_connection(cfg.sqlite_path) as conn:
            rows = conn.execute(
                """
                SELECT doc_id, title, issuer, authority_level, doc_type, version,
                       effective_from, effective_to, supersedes, scope_categories,
                       scope_tiers, provenance, retrieved_on, synthetic
                FROM sources
                ORDER BY authority_level ASC, effective_from DESC, doc_id ASC
                """
            ).fetchall()
        items = [dict(r) for r in rows]
        return SourcesResponse(count=len(items), sources=items)

    @application.post("/ask", response_model=AskResponse)
    def ask_question(
        payload: AskRequest,
        x_customer_id: str | None = Header(default=None, alias="X-Customer-Id"),
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    ) -> AskResponse:
        auth = _get_auth(x_customer_id=x_customer_id, x_admin_key=x_admin_key)
        rt: AppRuntime = application.state.runtime
        return rt.orchestrator.ask(
            question=payload.question,
            auth=auth,
            as_of_date=payload.as_of_date,
        )

    @application.get("/audit/{trace_id}")
    def read_audit(
        trace_id: str,
        x_customer_id: str | None = Header(default=None, alias="X-Customer-Id"),
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    ) -> dict[str, Any]:
        auth = _get_auth(x_customer_id=x_customer_id, x_admin_key=x_admin_key)
        try:
            record = get_audit_record(trace_id, auth, db_path=cfg.sqlite_path)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if record is None:
            raise HTTPException(status_code=404, detail=f"Audit trace {trace_id!r} not found.")
        return record

    @application.post("/ingest", response_model=IngestResponse)
    async def ingest_live_document(
        file: UploadFile = File(...),
        metadata: str = Form(...),
        rules: str | None = Form(default=None),
    ) -> IngestResponse:
        # 1. Validate filename & extension
        raw_filename = Path(file.filename or "upload.txt").name
        ext = Path(raw_filename).suffix.lower()
        if ext not in ALLOWED_INGEST_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file extension {ext!r}. Allowed: {sorted(ALLOWED_INGEST_EXTENSIONS)}",
            )

        # 2. Parse & strictly validate Annex B metadata JSON
        try:
            meta_raw = json.loads(metadata)
            if not isinstance(meta_raw, dict):
                raise ValueError("metadata must be a JSON object.")
            meta_obj = SourceMetadataIn.model_validate(meta_raw)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid metadata JSON: {exc}") from exc

        if meta_obj.effective_to and date.fromisoformat(meta_obj.effective_to) < date.fromisoformat(
            meta_obj.effective_from
        ):
            raise HTTPException(
                status_code=422,
                detail="metadata.effective_to cannot precede metadata.effective_from.",
            )

        # 3. Parse optional explicit rules JSON
        explicit_rules: list[dict[str, Any]] | None = None
        if rules is not None and rules.strip():
            try:
                parsed_rules = json.loads(rules)
                if not isinstance(parsed_rules, list) or not all(
                    isinstance(r, dict) for r in parsed_rules
                ):
                    raise ValueError("rules must be a JSON list of rule objects.")
                explicit_rules = parsed_rules
            except (json.JSONDecodeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=f"Invalid rules JSON: {exc}") from exc

        # 4. Read uploaded bytes and stage file safely
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded document file is empty.")

        safe_name = SAFE_FILENAME_RE.sub("_", raw_filename)
        cfg.documents_dir.mkdir(parents=True, exist_ok=True)
        saved_path = cfg.documents_dir / f"{meta_obj.doc_id}_{safe_name}"
        existed_before = saved_path.exists()
        previous_bytes = saved_path.read_bytes() if existed_before else None
        saved_path.write_bytes(file_bytes)

        meta_dict = meta_obj.model_dump()
        meta_dict["provenance"] = meta_dict.get("provenance") or str(saved_path)
        meta_dict["retrieved_on"] = meta_dict.get("retrieved_on") or date.today().isoformat()
        meta_dict["effective_to"] = meta_dict.get("effective_to") or ""
        meta_dict["supersedes"] = meta_dict.get("supersedes") or ""

        # 5. Rollback-safe ingestion across SQLite + ChromaDB + BM25 + source_register.csv
        rt: AppRuntime = application.state.runtime
        try:
            result = ingest_document(
                file_path=saved_path,
                metadata=meta_dict,
                hybrid_store=rt.retrieval_store,
                db_path=cfg.sqlite_path,
                source_register_csv=cfg.source_register_path,
                dense_baseline_store=rt._dense_store,
                explicit_rules=explicit_rules,
                auto_extract_rules=(explicit_rules is None),
            )
        except ValueError as exc:
            # Clean up staged file on failure so disk stays consistent
            if existed_before and previous_bytes is not None:
                saved_path.write_bytes(previous_bytes)
            elif saved_path.exists():
                saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Document ingestion failed: {exc}") from exc
        except Exception as exc:
            if existed_before and previous_bytes is not None:
                saved_path.write_bytes(previous_bytes)
            elif saved_path.exists():
                saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"Indexing failed safely (rolled back): {exc}") from exc

        return IngestResponse(
            doc_id=result.doc_id,
            chunks_indexed=result.chunks_indexed,
            status=result.status,
            ocr_used=result.ocr_used,
            rules_activated=result.rules_activated,
            rules_pending_review=result.rules_pending_review,
        )

    @application.post("/admin/load-data")
    def admin_load_csv_data(
        request: Request,
        dir_path: str = Form(...),
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    ) -> dict[str, Any]:
        auth = _get_auth(x_customer_id=None, x_admin_key=x_admin_key)
        if not auth.is_admin:
            raise HTTPException(status_code=403, detail="Admin key required.")
        try:
            counts = load_csv_directory(Path(dir_path), cfg.sqlite_path)
            return {"status": "loaded", "counts": counts}
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return application


# Module-level ASGI app for `uvicorn app.main:app`
app = create_app()
