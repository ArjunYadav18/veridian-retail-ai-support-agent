"""Bootstrap script to index all Veridian Retail India corpus documents into ChromaDB + BM25.

Indexes both retrieval configurations so Section 7 empirical comparison can run
directly against persistent stores without re-ingesting on restart:
- Config B (hybrid_section): BAAI/bge-small-en-v1.5 + section/table-aware + BM25 RRF + Cross-Ref
- Config A (dense_fixed):    all-MiniLM-L6-v2 + fixed-size chunks + Dense-only ChromaDB

Usage:
    python scripts/bootstrap_corpus.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings  # noqa: E402
from app.ingestion.pipeline import ingest_document  # noqa: E402
from app.retrieval.retriever import build_dense_baseline_store, build_hybrid_store  # noqa: E402
from scripts.load_data import load_csv_directory  # noqa: E402


def bootstrap_all() -> dict:
    settings = get_settings()
    # 1. Load synthetic customer/order data + curated source_register & rule_registry into SQLite
    load_csv_directory(settings.synthetic_dir, settings.sqlite_path)
    load_csv_directory(REPO_ROOT / "data", settings.sqlite_path)

    # 2. Initialize both persistent retrieval stores
    hybrid_store = build_hybrid_store(settings.chroma_dir)
    dense_store = build_dense_baseline_store(settings.chroma_dir)

    with settings.source_register_path.open("r", encoding="utf-8", newline="") as fh:
        sources = list(csv.DictReader(fh))

    results = []
    for meta in sources:
        doc_file = REPO_ROOT / meta["provenance"]
        # Seeded curated rules are already loaded from data/rule_registry.csv, so disable
        # auto_extract_rules during initial bootstrap to avoid duplicating curated rule IDs.
        res = ingest_document(
            file_path=doc_file,
            metadata=meta,
            hybrid_store=hybrid_store,
            db_path=settings.sqlite_path,
            source_register_csv=None,
            dense_baseline_store=dense_store,
            explicit_rules=None,
            auto_extract_rules=False,
        )
        results.append(
            {
                "doc_id": res.doc_id,
                "chunks_indexed_hybrid": res.chunks_indexed,
                "ocr_used": res.ocr_used,
            }
        )

    return {
        "documents_indexed": len(results),
        "hybrid_total_chunks": hybrid_store.count(),
        "dense_baseline_total_chunks": dense_store.count(),
        "details": results,
    }


if __name__ == "__main__":
    summary = bootstrap_all()
    print(json.dumps(summary, indent=2))
