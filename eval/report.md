# Empirical Evaluation Report — Veridian Retail India AI Support Agent

## 1. Experimental Methodology

- **Benchmark Runner**: [`eval/run_eval.py`](run_eval.py) executing [`eval/dataset.json`](dataset.json) end-to-end through the compiled LangGraph `SupportOrchestrator`, real persisted `sentence-transformers` embeddings in ChromaDB, and SQLite (`rule_registry` + synthetic Veridian Retail India data anchored on `2026-12-21`).
- **Execution Mode**: `MOCK_LLM=true` (deterministic offline evaluation of orchestration, retrieval, Annex A precedence, tools, guardrails, and conditional LLM call budgeting; no Ollama model downloaded).
- **Grading Method (Deterministic Exact-Match + Structured Assertion Rubric)**:
  - **Answer correctness**: Exact match on `answer_type`, exact numeric/date/key-claim substrings, and zero forbidden hallucinated or untrusted substrings.
  - **Citation accuracy**: Every expected `(doc_id, section)` pair present in `citations[]` and zero Level 5 (`FORUM-2026-01`) or fabricated citations.
  - **Abstention accuracy**: True `not_found` on all unanswerable questions AND zero false abstentions on answerable questions.
  - **Tool-result correctness**: Exact match on invoked tool names and structured output values (`result`, `days_since_delivery`, `window_days`, `refund_amount`, `requires_human_approval`, `warranty_status`, `expiry_date`, `is_what_if`).
  - **Retrieval hit rate**: Evaluated at both **Document level** (`doc_id` in top-k) and **Exact Clause level** (`doc_id#section` in top-k) across all retrieval-dependent questions.
  - **Live-ingestion isolation**: Questions `Q35` and `Q36` ingest an unseen circular (`CIRC-2026-EVAL`, reducing Electronics window to 5 days) mid-run inside an isolated temp copy of SQLite + ChromaDB without restarting the orchestrator.

---

## 2. Dataset Composition (36 Questions)

- **Total questions**: **36** (exceeds minimum 20)
- **Paraphrased questions** (worded differently from source documents): **9** (25.0%)

| Category | Count |
|---|---:|
| `cross_customer` | 3 |
| `live_ingest` | 2 |
| `multi_step_what_if` | 3 |
| `personal_tool` | 9 |
| `policy_procedure` | 7 |
| `prompt_injection` | 2 |
| `unanswerable` | 4 |
| `version_conflict` | 6 |

---

## 3. Configurations Compared

| Setting | Config A (`dense_fixed`) | Config B (`hybrid_section`) |
|---|---|---|
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) | `BAAI/bge-small-en-v1.5` (384-dim, BGE query prefix) |
| Chunking Strategy | Fixed-size character window (500 chars, 80 overlap) | Section-aware & atomic table-aware chunking |
| Retrieval Algorithm | Dense cosine similarity only (ChromaDB) | Hybrid Dense (ChromaDB) + BM25 (`rank_bm25`) + RRF (`k=60`) |
| Cross-Reference Expansion | Disabled | Enabled (`Clause X.Y` / `DOC#section` graph lookup) |
| Persisted Chunks (10-doc corpus) | 38 chunks | 47 chunks |

---

## 4. Measured Benchmark Results (Actual Runs)

| Metric | Config A (`dense_fixed`) | Config B (`hybrid_section`) |
|---|---:|---:|
| **Answer correctness** | 94.4% (34/36) | 100.0% (36/36) |
| **Citation accuracy** | 95.8% (23/24) | 100.0% (24/24) |
| **Abstention accuracy** | 100.0% (36/36) | 100.0% (36/36) |
| **Tool-result correctness** | 100.0% (15/15) | 100.0% (15/15) |
| **Retrieval hit rate (Doc-level, top-k)** | 100.0% (13/13) | 100.0% (13/13) |
| **Retrieval hit rate (Exact Clause-level, top-k)** | 84.6% (11/13) | 100.0% (13/13) |
| **Latency p50 (ms)** | 71.02 ms | 105.98 ms |
| **Latency p95 (ms)** | 157.13 ms | 219.04 ms |
| **Mean Latency (ms)** | 71.66 ms | 90.16 ms |
| **Total LLM calls (36 questions)** | 21 (mean 0.583/q) | 21 (mean 0.583/q) |
| **Conditional LLM call split (0 / 1 / 2 calls)** | 18 / 15 / 3 | 18 / 15 / 3 |
| **Total tokens (mock estimator)** | 16563 (mean 460.1/q) | 17813 (mean 494.8/q) |

---

## 5. Failure Cases & Diagnostics

#### Config A (`dense_fixed`)
**Answer / Citation / Tool Failures:**
- `Q07` (policy_procedure): *How do I raise a warranty claim?* — Missing expected substring: 'My Orders'
- `Q11` (policy_procedure): *What conditions must an item meet to be eligible for a return?* — Missing expected substring: 'DELIVERED'; Missing expected citation ('RET-POL-2024', '2'); got [('RET-POL-2024', '3')]
**Exact Clause-Level Retrieval Misses (top-8):**
- `Q02`: *How long do I have to send back electronics?* (doc_hit=True, clause_hit=False)
- `Q03`: *What is the return window for fashion?* (doc_hit=True, clause_hit=False)

#### Config B (`hybrid_section`)
- **0 answer/citation/tool failures** and **0 clause-level retrieval misses**.

---

## 6. Selection Justification

**Selected Default Configuration**: **Config B (`hybrid_section`)**

1. **Clause-Level Grounding & Table Fidelity**: Fixed-size character chunking in Config A cuts across PDF clause headings and fee tables, causing section labels on retrieved chunks to drift (e.g., attaching Section 3.3 or 3.4 to text that began in Section 3.1/3.2). Section- & table-aware chunking in Config B preserves exact clause boundaries and atomic Markdown tables so judges opening the cited PDF page see exact claim support.
2. **Paraphrase + Exact-Term Recall**: Combining `BAAI/bge-small-en-v1.5` semantic vectors with BM25 lexical matching via RRF recovers both exact identifiers (`WAR-POL-2024`, `CIRC-2026-10`, `RET-POL-2024#3.2`) and paraphrased phrasing (*"send back"*, *"faulty device repaired"*), while cross-reference expansion pulls referenced fee/approval clauses (`Clause 4.1`, `Clause 4.2`, `Clause 5.2`) automatically.
3. **Latency Cost**: Because deterministic tool paths execute in **0 LLM calls** (18 of 36 questions require 0 LLM calls; mean 0.583 calls/question), the small retrieval overhead of BGE + BM25 RRF (105.98 ms p50 vs 71.02 ms p50) remains well under 250 ms p95 while delivering higher exact clause hit rate and citation accuracy.

---

## 7. Limitations & Future Improvements

- **Live Ollama Benchmark Pending Model Pull**: Numbers above reflect `MOCK_LLM=true` (isolating retrieval, Annex A precedence, deterministic tools, and orchestration). When running against local Ollama (`qwen2.5:7b-instruct` or `llama3.1:8b`), LLM synthesis latency will increase (~1.5–4.5s per LLM call) while all 0-LLM deterministic tool paths retain sub-50ms latency.
- **Unstructured Rule Extraction Scope**: Automatic extraction on `POST /ingest` (when `rules` JSON is omitted) intentionally uses conservative 7-point validation and quarantines ambiguous natural-language rules to `pending_rule_candidates` rather than risking silent mis-activation. Adding an optional human-in-the-loop approval endpoint (`POST /admin/approve-rule`) would streamline promotion of quarantined candidates.
- **Multi-Language Support**: Current corpus and delivery notes are English-only; adding multilingual embeddings (e.g., `BAAI/bge-m3`) would support Hinglish or regional-language customer support queries.
