# Veridian Retail India — AI-Powered Customer Support Agent

Official solution for the **HCLTech Future Ready AI Engineer Hackathon** (`Retail_AI_Support_Agent_Usecase.docx`).

An accurate, grounded, deterministic, and auditable retail customer support assistant built with **FastAPI**, **LangGraph**, **ChromaDB**, **BM25 + RRF**, **SQLite**, **RapidOCR**, **sentence-transformers**, **Ollama** (with `MOCK_LLM=true` deterministic offline mode), **Streamlit**, and **Docker Compose**.

---

## 1. Architecture Overview

We deliberately chose a **single controlled 7-node LangGraph `StateGraph`** backed by pure deterministic Python engines instead of a multi-agent swarm:

- **Deterministic where truth is deterministic**: Authentication (`X-Customer-Id`), PII redaction, hybrid retrieval, strict 5-step **Annex A PrecedenceEngine**, SQLite lookups, `Decimal` refund math, eligibility boundaries, warranty checks, idempotent return creation, citation validation, and numeric fidelity checks run in pure Python — zero hallucination and 100% unit-testable.
- **Conditional LLM calls (0, 1, or 2 calls per query)**: Simple calculations, auth refusals, unresolved conflicts, and clarifications execute in **0 LLM calls**. Narrative policy/procedure synthesis or paraphrased query planning invokes **1 or 2** strictly schema-validated Pydantic v2 LLM calls.
- **Unified Precedence Source of Truth**: Both retrieved document chunks and `rule_registry` rows pass through the exact same 5-step Annex A `PrecedenceEngine`, guaranteeing RAG answers and tool calculations never contradict each other — even immediately after a live circular is uploaded via `POST /ingest`.

```mermaid
flowchart TD
    UI["Streamlit Minimal UI (:8501)"] -->|HTTP + X-Customer-Id| API["FastAPI + Uvicorn (:8000)"]
    Judge["Judge Live Tests / curl / CLI Loader"] --> API

    subgraph Graph["Single Controlled LangGraph StateGraph (0 / 1 / 2 Conditional LLM Calls)"]
        N1["1. authenticate_and_parse (Header Auth + Injection Check + Fast-Path Parser)"]
        N2["2. llm_plan (Conditional LLM #1: Paraphrase / Complex Intent Planner)"]
        N3["3. retrieve_and_precedence (ChromaDB + BM25 RRF + Cross-Ref + Strict 5-Step Annex A)"]
        N4["4. execute_tools (lookup_orders, check_return_eligibility, calculate_refund, check_warranty, raise_return_request)"]
        N5["5. validate_evidence (Abstention / Conflict / Clarification / 0-LLM Deterministic Fast-Path)"]
        N6["6. synthesize_response (Conditional LLM #2: Grounded Synthesis with Untrusted Data Delimiters)"]
        N7["7. verify_and_audit (Citation Verification, Numeric Fidelity Guard, Annex D SQLite Audit)"]

        N1 -->|Refused| N7
        N1 -->|Needs LLM Plan| N2 --> N3
        N1 -->|Fast-Path| N3
        N2 -->|Refused| N7
        N3 -->|Conflict Flagged| N7
        N3 -->|Personal Data| N4 --> N5
        N3 -->|Policy / General| N5
        N5 -->|Deterministic / Short-Circuit| N7
        N5 -->|Needs Grounded Synthesis| N6 --> N7
    end

    API --> N1
    API --> ING["Rollback-Safe Live Ingestion (PDF/OCR/DOCX/MD/TXT -> Strict 7-Point Rule Validator)"]
    ING --> Chroma[("ChromaDB Persistent Store + BM25 JSONL")]
    ING --> SQLite[("SQLite (Exact Annex C Schema + Auxiliary Tables)")]
    N3 <--> Chroma
    N3 <--> SQLite
    N4 <--> SQLite
    N7 --> SQLite
    N2 <--> LLM["LLMClient (MOCK_LLM=true / Local Ollama / Opt-in Cloud Switch)"]
    N6 <--> LLM
```

---

## 2. Installation & Local Setup

### Prerequisites
- Python **3.12+**
- Docker + Docker Compose (optional, for containerized deployment)
- Ollama (optional, for live local LLM inference; not required when `MOCK_LLM=true`)

### Local Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate synthetic data & policy corpus (already committed in data/)
python scripts/generate_data.py --out data/synthetic
python scripts/validate_data.py --dir data/synthetic
python scripts/build_corpus.py
python scripts/validate_corpus.py

# 3. Bootstrap persistent SQLite + ChromaDB/BM25 indices (run once; persists across restarts)
python scripts/bootstrap_corpus.py

# 4. Start FastAPI backend (default MOCK_LLM=true)
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 5. In a second terminal, start the Streamlit UI
streamlit run ui/app.py --server.port 8501
```

---

## 3. Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MOCK_LLM` | `true` | Deterministic offline mode for development, CI, and evaluation without a live model. Set `false` for Ollama. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint (`http://host.docker.internal:11434` inside Docker). |
| `OLLAMA_MODEL` | `qwen2.5:7b-instruct` | Local Ollama model tag (also tested for `llama3.1:8b`). |
| `ENABLE_CLOUD_FALLBACK` | `false` | Optional cloud fallback switch (**disabled by default**). Only triggers if `true` AND `CLOUD_LLM_API_URL`, `CLOUD_LLM_API_KEY`, `CLOUD_LLM_MODEL` are set. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | `sentence-transformers` embedding model (`all-MiniLM-L6-v2` also supported). |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` (Config B: BGE + section/table chunks + BM25 + RRF + cross-ref) or `dense` (Config A baseline). |
| `ADMIN_API_KEY` | `veridian-admin-dev-key` | Admin key header (`X-Admin-Key`) for admin audit access & CSV data loader endpoint. |
| `SQLITE_PATH` | `data/sqlite/retail_support.db` | Persistent SQLite database path. |
| `CHROMA_DIR` | `data/chroma` | Persistent ChromaDB & BM25 corpus directory. |
| `API_BASE_URL` | `http://localhost:8000` | FastAPI URL used by the Streamlit UI (`http://api:8000` in Docker Compose). |

---

## 4. Docker Compose Deployment

Persistent volumes mount `./data/sqlite`, `./data/chroma`, `./data/documents`, and `./data/source_register.csv` so restarts never trigger re-ingestion.

```bash
# Build containers
docker compose build

# Start API (:8000) and Streamlit UI (:8501) in MOCK_LLM=true mode
docker compose up -d

# Check container health
curl http://localhost:8000/health
curl http://localhost:8501/_stcore/health

# Stop containers (persisted SQLite & ChromaDB volumes remain intact)
docker compose down
```

### Connecting Docker to Host Ollama
```bash
# 1. Pull a local model on the host machine
ollama pull qwen2.5:7b-instruct
# (or: ollama pull llama3.1:8b)

# 2. Verify Ollama is serving on host port 11434
ollama list

# 3. Start Docker Compose pointing to host Ollama (extra_hosts maps host.docker.internal automatically)
MOCK_LLM=false OLLAMA_MODEL=qwen2.5:7b-instruct docker compose up -d
```

---

## 5. API Documentation & Sample `curl` Commands

| Endpoint | Method | Purpose | Auth |
|---|---|---|---|
| `/ask` | `POST` | Ask policy, procedure, order, eligibility, refund, warranty, what-if, or return-action question | Optional `X-Customer-Id` (mandatory for personal data) |
| `/ingest` | `POST` | Multipart live document ingestion (`file`, `metadata` JSON, optional `rules` JSON) | Open for live judge ingestion |
| `/health` | `GET` | Readiness status of API, SQLite, ChromaDB/BM25, and LLM | Public |
| `/audit/{trace_id}` | `GET` | Full Annex D audit record (no chain-of-thought) | Owning `X-Customer-Id` or `X-Admin-Key` (`403` otherwise) |
| `/sources` | `GET` | Full Annex B Source Register from SQLite | Public |
| `/admin/load-data` | `POST` | Load Annex C CSV directory into SQLite | `X-Admin-Key` required |

### Judge Test-Data Loader CLI
```bash
# Idempotently loads Annex C CSVs (supports reserved judge IDs C9000-C9999, SKU-JDG*, O-900000+)
python scripts/load_data.py --dir path/to/judge_test_customers/
```

### Sample `curl` Calls

**1. Cited Policy Question (Annex A Supersession + Authority Resolution)**
```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the return window for electronics?", "as_of_date": "2026-12-21"}'
```
Sample response (`answer_type: "retrieved_fact"`):
```json
{
  "trace_id": "230ef3f9",
  "answer": "The active return window for ELECTRONICS is 7 calendar days from delivery (per CIRC-2026-10 Section 1, effective 2026-10-01).",
  "answer_type": "retrieved_fact",
  "citations": [
    {"doc_id": "CIRC-2026-10", "title": "Head Office Circular on Electronics Return Window", "section": "1", "page": 1, "version": "1.0", "effective_from": "2026-10-01"}
  ],
  "applied_rules": [{"rule_id": "RET-WIN-ELEC-02", "parameter": "return_window_days", "operator": "<=", "value": 7, "source_doc_id": "CIRC-2026-10", "source_section": "1"}],
  "as_of_date": "2026-12-21"
}
```

**2. Authenticated Eligibility + Refund Calculation (0 LLM Calls)**
```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-Customer-Id: C1001" \
  -d '{"question": "Can I return the headphones from order O-100001?", "as_of_date": "2026-12-21"}'
```

**3. Live Circular Ingestion (`POST /ingest` — Immediately Updates Tools Without Restart)**
```bash
curl -s -X POST http://localhost:8000/ingest \
  -F "file=@circular.md" \
  -F 'metadata={"doc_id":"CIRC-2026-99","title":"Updated Electronics Return Window","issuer":"Head Office Operations","authority_level":2,"doc_type":"circular","version":"1.0","effective_from":"2026-12-20","supersedes":"CIRC-2026-10#1","scope_categories":"ELECTRONICS","scope_tiers":"ALL","synthetic":"Y"}'
```

**4. Audit Record Inspection (`GET /audit/{trace_id}`)**
```bash
curl -s http://localhost:8000/audit/<trace_id> -H "X-Customer-Id: C1001"
```

---

## 6. Empirical Evaluation Results (36 Questions, Config A vs Config B)

Full methodology, failure diagnostics, and per-question metrics are in [`eval/report.md`](eval/report.md) and [`eval/results.json`](eval/results.json). Reproduce with `python eval/run_eval.py`.

| Metric | Config A (`all-MiniLM-L6-v2` Dense + Fixed Chunks) | Config B (`BAAI/bge-small-en-v1.5` Section/Table + BM25 + RRF + Cross-Ref) |
|---|---:|---:|
| **Answer correctness** | 94.4% (34/36) | **100.0% (36/36)** |
| **Citation accuracy** | 95.8% (23/24) | **100.0% (24/24)** |
| **Abstention accuracy** | 100.0% (36/36) | **100.0% (36/36)** |
| **Tool-result correctness** | 100.0% (15/15) | **100.0% (15/15)** |
| **Retrieval hit rate (Doc-level, top-k)** | 100.0% (13/13) | **100.0% (13/13)** |
| **Retrieval hit rate (Exact Clause-level, top-k)** | 84.6% (11/13) | **100.0% (13/13)** |
| **Latency p50 / p95** | 71.02 ms / 157.13 ms | 105.98 ms / 219.04 ms |
| **LLM calls (total / mean / 0-1-2 split)** | 21 / 0.583 / 18-15-3 | 21 / 0.583 / 18-15-3 |

**Selected Default**: **Config B (`hybrid_section`)** — fixed-size chunking in Config A split procedure steps mid-clause (`Q07`) and drifted section citation labels (`Q11`), whereas Config B achieved 100% exact clause-level hit rate and 100% citation accuracy at a ~35 ms median latency trade-off.

---

## 7. Assumptions, Limitations & Known Edge Cases

- **Synthetic Fictional Retailer**: All policies and customer/order records belong to the fictional Indian retailer **Veridian Retail India**, anchored on demo reference date **`2026-12-21`**. Zero real personal data is used anywhere.
- **Strict Annex A Precedence**: Follows the exact 5-step Annex A policy without hidden scope-specificity tie-breakers; overlapping equal-authority, equal-date rules with conflicting values are surfaced as `conflict_flagged`.
- **Automatic Rule Extraction Guardrails**: When `POST /ingest` is called without explicit `rules` JSON, automatic rule extraction runs only for authority levels 1–3 and requires all 7 validation checks (including literal value grounding in the cited clause). Ambiguous or ungrounded candidates are quarantined in `pending_rule_candidates` rather than silently activated.
- **Offline Evaluation Mode**: Reported benchmarks were measured under `MOCK_LLM=true` (local Ollama integration, retries, timeout handling, and Pydantic schema validation are verified via unit tests and ready for live Ollama once a model is pulled).
- **Schema Preservation**: All 6 Annex C tables (`customers`, `products`, `orders`, `order_items`, `returns`, `rule_registry`) preserve exact mandated columns; approval metadata (`return_approvals`), source register mirror (`sources`), quarantined rules (`pending_rule_candidates`), and audit logs (`audit_logs`) live in separate auxiliary tables.

---

## 8. Deliverables Checklist (HCL Section 8)

- [x] Git repository with full phase-by-phase commit history and `final` tag
- [x] `README.md` with architecture diagram, setup/run steps, `curl` samples, Ollama guide, assumptions & limitations
- [x] `Dockerfile` & `docker-compose.yml` with persistent SQLite and ChromaDB volumes
- [x] Annex B Source Register ([`data/source_register.csv`](data/source_register.csv)) & 10-document corpus including genuinely scanned OCR PDF ([`data/documents/`](data/documents/))
- [x] SQLite `rule_registry` ([`data/rule_registry.csv`](data/rule_registry.csv)) with all 23 rules linked to cited clauses
- [x] Synthetic data kit: verbatim prompts ([`data/synthetic/prompts.md`](data/synthetic/prompts.md)), generator ([`scripts/generate_data.py`](scripts/generate_data.py)), validator ([`scripts/validate_data.py`](scripts/validate_data.py)), judge CSV loader ([`scripts/load_data.py`](scripts/load_data.py)), Annex E Data Card ([`data/synthetic/data_card.md`](data/synthetic/data_card.md))
- [x] Evaluation dataset ([`eval/dataset.json`](eval/dataset.json)), runner ([`eval/run_eval.py`](eval/run_eval.py)), raw results ([`eval/results.json`](eval/results.json)), and A/B comparison report ([`eval/report.md`](eval/report.md))
- [x] Genuine redacted sample audit records across distinct `answer_type` values ([`eval/sample_audits.json`](eval/sample_audits.json))
- [x] Comprehensive automated regression test suite ([`tests/`](tests/))

---

## 9. AI-Usage Disclosure, Team Contribution & Declaration of Original Work

### AI Coding Assistant Disclosure
- **Assistant used**: Antigravity (Google DeepMind coding agent) was used to scaffold and implement the FastAPI endpoints, LangGraph state machine, Annex A precedence engine, deterministic tools, synthetic data/document generators, Streamlit UI, evaluation harness, and pytest suites under explicit human architectural direction and iterative design review.
- **Verification**: Every generated component was verified independently through automated unit, integration, security/prompt-injection, live-ingestion, rollback, and empirical A/B retrieval tests (`pytest tests/ -v` and `python eval/run_eval.py`), plus code review of every business rule, SQL schema, and Annex A precedence path.

### Team Contribution Statement
| Member | Responsibilities |
|---|---|
| Arjun Yadav (`ArjunYadav18`) | End-to-end architecture specification, review & constraint enforcement (Annex A/B/C/D/E compliance), verification of data/corpus, precedence & deterministic tools, LangGraph orchestration, FastAPI/Streamlit/Docker integration, and empirical evaluation. |

### Declaration of Original Work
I/We declare that this submission is original work built specifically for the HCLTech Future Ready AI Engineer Hackathon, contains zero real customer personal data, uses zero hardcoded demo answers, shares no code with other teams, and accurately discloses all AI-assisted development and open-source libraries used.

- Signature / Name: `Arjun Yadav` | Date: `2026-12-21`
