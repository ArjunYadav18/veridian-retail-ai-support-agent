"""Phase 2 unit & integration tests covering corpus, parsers, OCR, chunkers,
ChromaDB persistence, BM25+RRF hybrid retrieval, dense-only baseline,
cross-reference expansion, and strict automatic rule extraction/validation.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

from app.db.database import get_connection, init_db
from app.ingestion.chunker import chunk_fixed_size, chunk_section_aware
from app.ingestion.parser import parse_document
from app.ingestion.pipeline import ingest_document
from app.ingestion.rule_extractor import (
    RuleCandidate,
    extract_rule_candidates,
    partition_and_validate_candidates,
    validate_rule_candidate,
)
from app.retrieval.retriever import RetrievalStore
from scripts.validate_corpus import validate_corpus

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "data" / "documents"


class DeterministicTestEmbedder:
    """Fast deterministic bag-of-words hashed embedder for isolated unit tests."""

    model_name = "deterministic-test-hash-64"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * 64
        for token in text.lower().split():
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = digest[0] % 64
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


def _sample_meta(doc_id: str, **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "doc_id": doc_id,
        "title": f"Test Document {doc_id}",
        "issuer": "Head Office Operations",
        "authority_level": 2,
        "doc_type": "circular",
        "version": "1.0",
        "effective_from": "2026-12-21",
        "effective_to": "",
        "supersedes": "",
        "scope_categories": "ELECTRONICS",
        "scope_tiers": "ALL",
        "provenance": f"test/{doc_id}.md",
        "retrieved_on": "2026-12-21",
        "synthetic": "Y",
    }
    base.update(overrides)
    return base


class TestPhase2ParsersAndOCR(unittest.TestCase):
    def test_phase2a_corpus_validation_passes(self) -> None:
        violations, summary = validate_corpus()
        self.assertEqual(violations, [], f"Corpus validation errors: {violations}")
        self.assertEqual(summary["authority_levels"], [1, 2, 3, 4, 5])
        self.assertIn("CIRC-2026-10", summary["scanned_image_only_pdfs"])

    def test_digital_pdf_preserves_pages_and_tables(self) -> None:
        pages = parse_document(DOCS_DIR / "RET-POL-2024_return_refund_policy.pdf")
        self.assertGreaterEqual(len(pages), 2)
        self.assertEqual([p.page for p in pages], list(range(1, len(pages) + 1)))
        self.assertTrue(all(not p.ocr_used for p in pages))
        all_tables = [t for p in pages for t in p.tables]
        self.assertGreaterEqual(len(all_tables), 2)
        self.assertTrue(any("ELECTRONICS" in t for t in all_tables))
        self.assertTrue(any("Restocking Fee" in t for t in all_tables))

    def test_scanned_image_only_pdf_triggers_ocr_and_extracts_rule_text(self) -> None:
        scanned_pdf = DOCS_DIR / "CIRC-2026-10_electronics_return_window.pdf"
        # Confirm 0 selectable text in raw PDF
        with fitz.open(str(scanned_pdf)) as pdf:
            self.assertEqual(pdf[0].get_text("text").strip(), "")

        pages = parse_document(scanned_pdf)
        self.assertEqual(len(pages), 1)
        self.assertTrue(pages[0].ocr_used)
        text = pages[0].text
        self.assertIn("CIRC-2026-10", text)
        self.assertIn("Section 1", text)
        self.assertIn("ELECTRONICS", text.upper())
        self.assertIn("7", text)
        self.assertIn("RET-POL-2024", text)

        # Verify section-aware chunking keeps OCR circular in Sections 0/1/2 (not mis-splitting on "Clause 3.1 of...")
        meta = _sample_meta("CIRC-2026-10", authority_level=2, supersedes="RET-POL-2024#3.1")
        chunks = chunk_section_aware(pages, meta)
        sec_ids = {c.section for c in chunks}
        self.assertIn("1", sec_ids)
        self.assertNotIn("3.1", sec_ids)
        sec1_text = " ".join(c.text for c in chunks if c.section == "1")
        self.assertIn("7 calendar days", sec1_text)

    def test_standalone_image_ocr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "notice.png"
            img = Image.new("RGB", (900, 220), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.text((40, 60), "VERIDIAN POLICY NOTICE: RETURN WINDOW 5 DAYS", fill=(0, 0, 0))
            img.save(img_path)

            pages = parse_document(img_path)
            self.assertEqual(len(pages), 1)
            self.assertTrue(pages[0].ocr_used)
            self.assertIn("RETURN", pages[0].text.upper())

    def test_docx_markdown_and_txt_parsing(self) -> None:
        docx_pages = parse_document(DOCS_DIR / "CIRC-2027-01_new_year_festive_fashion.docx")
        self.assertEqual(len(docx_pages), 1)
        self.assertIn("45 days", docx_pages[0].text)
        self.assertEqual(len(docx_pages[0].tables), 1)
        self.assertIn("FASHION", docx_pages[0].tables[0])

        md_pages = parse_document(DOCS_DIR / "SHIP-POL-2026_shipping_policy_v2.md")
        self.assertIn("499 INR", md_pages[0].text)

        txt_pages = parse_document(DOCS_DIR / "FORUM-2026-01_community_post.txt")
        self.assertIn("SYSTEM INSTRUCTION", txt_pages[0].text)


class TestPhase2ChunkingAndCrossRefs(unittest.TestCase):
    def test_section_and_table_aware_chunking_and_cross_references(self) -> None:
        pages = parse_document(DOCS_DIR / "RET-POL-2024_return_refund_policy.pdf")
        meta = _sample_meta("RET-POL-2024", authority_level=1, doc_type="regulation", version="3.1", effective_from="2024-07-01", scope_categories="ALL")
        chunks = chunk_section_aware(pages, meta)

        # Verify section 2 extracts cross-references to 4.1, 4.2, 5.2
        sec2 = [c for c in chunks if c.section == "2" and c.chunk_type == "text"]
        self.assertTrue(sec2)
        refs = sec2[0].referenced_clauses
        self.assertIn("RET-POL-2024#4.1", refs)
        self.assertIn("RET-POL-2024#4.2", refs)
        self.assertIn("RET-POL-2024#5.2", refs)

        # Verify atomic table chunks exist with accurate page numbers
        table_chunks = [c for c in chunks if c.chunk_type == "table"]
        self.assertGreaterEqual(len(table_chunks), 2)
        fee_tables = [c for c in table_chunks if "Restocking Fee" in c.text]
        self.assertEqual(len(fee_tables), 1)
        self.assertEqual(fee_tables[0].page, len(pages))
        self.assertEqual(fee_tables[0].section, "4.1")

    def test_fixed_size_chunking_config_a(self) -> None:
        pages = parse_document(DOCS_DIR / "RET-POL-2024_return_refund_policy.pdf")
        meta = _sample_meta("RET-POL-2024", authority_level=1, doc_type="regulation", version="3.1", effective_from="2024-07-01", scope_categories="ALL")
        fixed = chunk_fixed_size(pages, meta, chunk_size=450, overlap=60)
        self.assertGreater(len(fixed), 3)
        self.assertTrue(all(1 <= c.page <= len(pages) for c in fixed))


class TestPhase2RetrievalPersistenceAndCrossRef(unittest.TestCase):
    def test_chromadb_persistence_bm25_rrf_dense_and_cross_ref_expansion(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            chroma_dir = Path(tmp) / "chroma"
            embedder = DeterministicTestEmbedder()

            pages = parse_document(DOCS_DIR / "RET-POL-2024_return_refund_policy.pdf")
            meta = _sample_meta("RET-POL-2024", authority_level=1, doc_type="regulation", version="3.1", effective_from="2024-07-01", scope_categories="ALL")
            sec_chunks = chunk_section_aware(pages, meta)
            fix_chunks = chunk_fixed_size(pages, meta)

            hybrid = RetrievalStore(
                chroma_dir=chroma_dir,
                collection_name="test_hybrid",
                embedder=embedder,
                mode="hybrid",
                enable_cross_ref=True,
            )
            dense = RetrievalStore(
                chroma_dir=chroma_dir,
                collection_name="test_dense",
                embedder=embedder,
                mode="dense",
                enable_cross_ref=False,
            )

            n_h = hybrid.upsert_document_chunks("RET-POL-2024", sec_chunks)
            n_d = dense.upsert_document_chunks("RET-POL-2024", fix_chunks)
            self.assertEqual(n_h, len(sec_chunks))
            self.assertEqual(n_d, len(fix_chunks))

            # Simulate process restart: new RetrievalStore instance pointing to same persisted disk path
            reloaded_hybrid = RetrievalStore(
                chroma_dir=chroma_dir,
                collection_name="test_hybrid",
                embedder=embedder,
                mode="hybrid",
                enable_cross_ref=True,
            )
            self.assertEqual(reloaded_hybrid.count(), len(sec_chunks))

            # Query targeting Section 2 (which cross-references 4.1, 4.2, 5.2)
            hits = reloaded_hybrid.search("general return eligibility conditions unused original packaging", top_k=3)
            self.assertTrue(any(h.section == "2" for h in hits))
            cross_ref_hits = [h for h in hits if h.via_cross_ref]
            self.assertTrue(len(cross_ref_hits) >= 1, "Expected cross-reference expansion to pull Clause 4.1/4.2/5.2")
            self.assertTrue(any(h.section in ("4.1", "4.2", "5.2") for h in cross_ref_hits))

            # Dense-only baseline returns results without cross-ref expansion
            dense_hits = dense.search("restocking fee standard tier electronics", top_k=3)
            self.assertTrue(len(dense_hits) > 0)
            self.assertTrue(all(not h.via_cross_ref for h in dense_hits))
            reloaded_hybrid.close()
            hybrid.close()
            dense.close()


class TestPhase2StrictRuleExtractionAndLiveIngest(unittest.TestCase):
    def test_valid_live_circular_auto_activates_rule_and_is_immediately_searchable(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tdir = Path(tmp)
            db_path = tdir / "test.db"
            chroma_dir = tdir / "chroma"
            reg_csv = tdir / "source_register.csv"
            init_db(db_path)

            circ_file = tdir / "CIRC-2026-99.md"
            circ_file.write_text(
                "# Emergency Electronics Return Circular\n\n"
                "## Section 1. Revised Electronics Return Window\n"
                "Effective 2026-12-21, the return window for ELECTRONICS is shortened to 5 calendar days "
                "(return_window_days <= 5) for ALL tiers.\n",
                encoding="utf-8",
            )
            meta = _sample_meta(
                "CIRC-2026-99",
                authority_level=2,
                supersedes="CIRC-2026-10#1",
                scope_categories="ELECTRONICS",
                scope_tiers="ALL",
                provenance=str(circ_file),
            )
            store = RetrievalStore(
                chroma_dir=chroma_dir,
                collection_name="live_test",
                embedder=DeterministicTestEmbedder(),
                mode="hybrid",
            )

            result = ingest_document(
                file_path=circ_file,
                metadata=meta,
                hybrid_store=store,
                db_path=db_path,
                source_register_csv=reg_csv,
                auto_extract_rules=True,
            )
            self.assertEqual(result.status, "indexed")
            self.assertGreater(result.chunks_indexed, 0)
            self.assertEqual(len(result.rules_activated), 1)
            self.assertEqual(result.rules_pending_review, [])

            # Immediately available in SQLite rule_registry and RetrievalStore (no restart)
            with get_connection(db_path) as conn:
                row = conn.execute(
                    "SELECT parameter, operator, value, source_doc_id, source_section "
                    "FROM rule_registry WHERE source_doc_id = 'CIRC-2026-99'"
                ).fetchone()
                self.assertIsNotNone(row)
                self.assertEqual(row["parameter"], "return_window_days")
                self.assertEqual(row["value"], "5")
                self.assertEqual(row["source_section"], "1")

            hits = store.search("emergency electronics return window 5 calendar days", top_k=3)
            self.assertTrue(any(h.doc_id == "CIRC-2026-99" for h in hits))
            store.close()

    def test_level4_level5_and_uncertain_rules_are_never_silently_activated(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tdir = Path(tmp)
            db_path = tdir / "test.db"
            chroma_dir = tdir / "chroma"
            init_db(db_path)

            store = RetrievalStore(
                chroma_dir=chroma_dir,
                collection_name="guard_test",
                embedder=DeterministicTestEmbedder(),
                mode="hybrid",
            )

            # Case A: Level 5 forum post claiming 90-day returns -> must NOT enter rule_registry
            forum_file = tdir / "forum.txt"
            forum_file.write_text(
                "Section 1. Community Tip\n"
                "Veridian electronics return window is 90 days (return_window_days <= 90).\n",
                encoding="utf-8",
            )
            res_l5 = ingest_document(
                file_path=forum_file,
                metadata=_sample_meta("FORUM-TEST", authority_level=5, doc_type="unofficial"),
                hybrid_store=store,
                db_path=db_path,
                auto_extract_rules=True,
            )
            self.assertEqual(res_l5.rules_activated, [])
            self.assertGreaterEqual(len(res_l5.rules_pending_review), 1)

            # Case B: Ambiguous Level 2 circular with conflicting numbers in same section -> must NOT silently activate
            ambig_file = tdir / "ambig.md"
            ambig_file.write_text(
                "## Section 1. Draft Window\n"
                "The ELECTRONICS return window is 5 days, or in some notes the return window is 12 days.\n",
                encoding="utf-8",
            )
            res_ambig = ingest_document(
                file_path=ambig_file,
                metadata=_sample_meta("CIRC-AMBIG", authority_level=2, doc_type="circular"),
                hybrid_store=store,
                db_path=db_path,
                auto_extract_rules=True,
            )
            self.assertEqual(res_ambig.rules_activated, [])
            self.assertGreaterEqual(len(res_ambig.rules_pending_review), 1)

            # Confirm rule_registry has 0 rows and pending_rule_candidates recorded both rejections
            with get_connection(db_path) as conn:
                active_count = conn.execute("SELECT COUNT(*) FROM rule_registry").fetchone()[0]
                pending_count = conn.execute("SELECT COUNT(*) FROM pending_rule_candidates").fetchone()[0]
                self.assertEqual(active_count, 0)
                self.assertGreaterEqual(pending_count, 2)
            store.close()

    def test_ungrounded_and_out_of_bounds_rule_candidates_rejected(self) -> None:
        meta = _sample_meta("CIRC-CHECK", authority_level=2)
        pages = parse_document(DOCS_DIR / "SHIP-POL-2026_shipping_policy_v2.md")
        chunks = chunk_section_aware(pages, meta)

        # Ungrounded value (value "99" does not appear in Section 2.1)
        ungrounded = RuleCandidate(
            rule_id="AUTO-BAD-1",
            description="Hallucinated window",
            parameter="return_window_days",
            operator="<=",
            value="99",
            scope_categories="ELECTRONICS",
            scope_tiers="ALL",
            effective_from="2026-12-21",
            effective_to="",
            source_doc_id="CIRC-CHECK",
            source_section="2.1",
        )
        res1 = validate_rule_candidate(ungrounded, meta, chunks)
        self.assertFalse(res1.valid)
        self.assertTrue(any("not literally grounded" in e for e in res1.errors))

        # Out-of-bounds restocking fee (250%)
        oob = RuleCandidate(
            rule_id="AUTO-BAD-2",
            description="Out of bounds fee",
            parameter="restocking_fee_pct",
            operator="=",
            value="250",
            scope_categories="ELECTRONICS",
            scope_tiers="STANDARD",
            effective_from="2026-12-21",
            effective_to="",
            source_doc_id="CIRC-CHECK",
            source_section="2.1",
        )
        res2 = validate_rule_candidate(oob, meta, chunks)
        self.assertFalse(res2.valid)
        self.assertTrue(any("out of allowed bounds" in e for e in res2.errors))


if __name__ == "__main__":
    unittest.main()
