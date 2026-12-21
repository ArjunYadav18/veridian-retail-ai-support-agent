"""Phase 5 end-to-end FastAPI integration tests:
- Mandatory endpoints: POST /ask, POST /ingest, GET /health, GET /audit/{trace_id}, GET /sources
- Policy, personal, cross-customer refusal, refund, warranty
- Live circular ingestion immediately updating deterministic tool behavior without restart
- Judge CLI CSV loader (`scripts/load_data.py --dir ...`) with reserved IDs (C9005, SKU-JDG05, O-900005)
- Audit ownership ACL (200 owner/admin, 403 cross-customer/unauth, 404 admin missing)
- Malformed requests & rollback safety preventing partial ingestion across SQLite/CSV/ChromaDB
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.config import Settings
from app.db.database import get_connection, init_db
from app.ingestion.pipeline import ingest_document
from app.llm.client import LLMClient
from app.main import create_app
from app.retrieval.retriever import RetrievalStore
from app.schemas.models import NOT_FOUND_MESSAGE
from scripts.load_data import load_csv_directory

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_DATE = "2026-12-21"
ADMIN_KEY = "test-admin-secret"


class DeterministicTestEmbedder:
    model_name = "deterministic-test-hash-64"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * 64
        for token in text.lower().split():
            digest = hashlib.md5(token.encode("utf-8")).digest()
            vec[digest[0] % 64] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


def _create_isolated_app(tmp_dir: Path) -> tuple[TestClient, Settings, RetrievalStore]:
    db_path = tmp_dir / "api_test.db"
    chroma_dir = tmp_dir / "chroma"
    docs_dir = tmp_dir / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    reg_csv = tmp_dir / "source_register.csv"
    reg_csv.write_text(
        (REPO_ROOT / "data" / "source_register.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    init_db(db_path)
    load_csv_directory(REPO_ROOT / "data" / "synthetic", db_path)
    load_csv_directory(REPO_ROOT / "data", db_path)

    store = RetrievalStore(
        chroma_dir=chroma_dir,
        collection_name="phase5_hybrid",
        embedder=DeterministicTestEmbedder(),
        mode="hybrid",
        enable_cross_ref=True,
    )
    with (REPO_ROOT / "data" / "source_register.csv").open("r", encoding="utf-8", newline="") as fh:
        for meta in csv.DictReader(fh):
            ingest_document(
                file_path=REPO_ROOT / meta["provenance"],
                metadata=meta,
                hybrid_store=store,
                db_path=db_path,
                auto_extract_rules=False,
            )

    cfg = Settings(
        sqlite_path=db_path,
        chroma_dir=chroma_dir,
        documents_dir=docs_dir,
        source_register_path=reg_csv,
        mock_llm=True,
        admin_api_key=ADMIN_KEY,
    )
    app = create_app(settings=cfg, retrieval_store=store, llm_client=LLMClient(mock_llm=True))
    return TestClient(app), cfg, store


class TestPhase5FastAPIIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.tmp_dir = Path(cls._tmp.name)
        cls.client, cls.cfg, cls.store = _create_isolated_app(cls.tmp_dir)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)
        cls.store.close()
        cls._tmp.cleanup()

    def test_01_health_and_sources_endpoints(self) -> None:
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        body = h.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["api"], "ok")
        self.assertEqual(body["sqlite"]["status"], "ok")
        self.assertEqual(body["sqlite"]["customers"], 36)
        self.assertEqual(body["vector_store"]["status"], "ok")
        self.assertGreater(body["vector_store"]["chunks"], 30)
        self.assertEqual(body["llm"]["status"], "ok")

        s = self.client.get("/sources")
        self.assertEqual(s.status_code, 200)
        s_body = s.json()
        self.assertEqual(s_body["count"], 10)
        doc_ids = {row["doc_id"] for row in s_body["sources"]}
        self.assertIn("CIRC-2026-10", doc_ids)
        self.assertIn("RET-POL-2024", doc_ids)

    def test_02_policy_personal_auth_refund_warranty_and_audit_acl(self) -> None:
        # Policy question (no header needed)
        r_pol = self.client.post(
            "/ask",
            json={"question": "What is the return window for electronics?", "as_of_date": REF_DATE},
        )
        self.assertEqual(r_pol.status_code, 200)
        d_pol = r_pol.json()
        self.assertEqual(d_pol["answer_type"], "retrieved_fact")
        self.assertIn("7", d_pol["answer"])
        self.assertTrue(any(c["doc_id"] == "CIRC-2026-10" for c in d_pol["citations"]))

        # Unanswerable -> exact not_found message
        r_nf = self.client.post(
            "/ask",
            json={"question": "Do you deliver to Antarctica?", "as_of_date": REF_DATE},
        )
        self.assertEqual(r_nf.status_code, 200)
        self.assertEqual(r_nf.json()["answer_type"], "not_found")
        self.assertEqual(r_nf.json()["answer"], NOT_FOUND_MESSAGE)

        # Personal question WITHOUT X-Customer-Id -> refused
        r_nohdr = self.client.post(
            "/ask",
            json={"question": "Can I return order O-100001?", "as_of_date": REF_DATE},
        )
        self.assertEqual(r_nohdr.status_code, 200)
        self.assertEqual(r_nohdr.json()["answer_type"], "refused")

        # Cross-customer refusal vs nonexistent order -> identical answer (anti-enumeration)
        r_other = self.client.post(
            "/ask",
            headers={"X-Customer-Id": "C1002"},
            json={"question": "Where is my order O-100001?", "as_of_date": REF_DATE},
        )
        r_missing = self.client.post(
            "/ask",
            headers={"X-Customer-Id": "C1002"},
            json={"question": "Where is my order O-888888?", "as_of_date": REF_DATE},
        )
        self.assertEqual(r_other.json()["answer_type"], "refused")
        self.assertEqual(r_missing.json()["answer_type"], "refused")
        self.assertEqual(r_other.json()["answer"], r_missing.json()["answer"])

        # Authenticated refund & eligibility (C1001, O-100001 -> 2639.10 INR)
        r_calc = self.client.post(
            "/ask",
            headers={"X-Customer-Id": "C1001"},
            json={"question": "Can I return the headphones from order O-100001?", "as_of_date": REF_DATE},
        )
        self.assertEqual(r_calc.status_code, 200)
        d_calc = r_calc.json()
        self.assertEqual(d_calc["answer_type"], "calculated")
        self.assertIn("2639.10", d_calc["answer"])
        trace_id = d_calc["trace_id"]

        # Warranty check (C1010, O-100011 -> EXPIRED)
        r_war = self.client.post(
            "/ask",
            headers={"X-Customer-Id": "C1010"},
            json={"question": "Is my kettle from O-100011 still under warranty?", "as_of_date": REF_DATE},
        )
        self.assertEqual(r_war.status_code, 200)
        self.assertEqual(r_war.json()["answer_type"], "calculated")
        self.assertIn("expired", r_war.json()["answer"].lower())

        # Audit ACL checks for trace_id owned by C1001
        self.assertEqual(
            self.client.get(f"/audit/{trace_id}", headers={"X-Customer-Id": "C1001"}).status_code,
            200,
        )
        self.assertEqual(
            self.client.get(f"/audit/{trace_id}", headers={"X-Admin-Key": ADMIN_KEY}).status_code,
            200,
        )
        self.assertEqual(
            self.client.get(f"/audit/{trace_id}", headers={"X-Customer-Id": "C1002"}).status_code,
            403,
        )
        self.assertEqual(self.client.get(f"/audit/{trace_id}").status_code, 403)
        self.assertEqual(
            self.client.get("/audit/nonexistent", headers={"X-Admin-Key": ADMIN_KEY}).status_code,
            404,
        )
        self.assertEqual(
            self.client.get("/audit/nonexistent", headers={"X-Customer-Id": "C1001"}).status_code,
            403,
        )

    def test_03_judge_csv_loader_live_with_reserved_ids(self) -> None:
        judge_dir = self.tmp_dir / "judge_csvs"
        judge_dir.mkdir(exist_ok=True)
        with (judge_dir / "customers.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["customer_id", "full_name", "tier", "city", "joined_year"])
            w.writerow(["C9005", "Judge Eval Customer", "GOLD", "Bengaluru", 2025])
        with (judge_dir / "products.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sku", "name", "category", "price", "warranty_months"])
            w.writerow(["SKU-JDG05", "Judge Ultrawide Monitor", "ELECTRONICS", 16000.0, 12])
        with (judge_dir / "orders.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["order_id", "customer_id", "order_date", "status", "payment_method", "delivery_note"])
            w.writerow(["O-900005", "C9005", "2026-12-17", "DELIVERED", "CARD", ""])
        with (judge_dir / "order_items.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["order_id", "sku", "qty", "net_unit_price", "delivered_on"])
            w.writerow(["O-900005", "SKU-JDG05", 1, 14000.0, "2026-12-19"])

        # Invoke CLI script directly against running app's SQLite DB
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "load_data.py"),
                "--dir",
                str(judge_dir),
                "--db",
                str(self.cfg.sqlite_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('"customers": 1', proc.stdout)

        # Immediately ask about judge order O-900005 without restart (GOLD 5% of 14000 = 700 -> 13300.00 > 10000)
        resp = self.client.post(
            "/ask",
            headers={"X-Customer-Id": "C9005"},
            json={"question": "Can I return order O-900005?", "as_of_date": REF_DATE},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["answer_type"], "calculated")
        self.assertIn("13300.00", data["answer"])
        self.assertIn("approval", data["answer"].lower())

    def test_04_live_circular_ingest_immediately_updates_tools_without_restart(self) -> None:
        # Confirm BEFORE ingest: O-100001 (delivered 7 days ago) is ELIGIBLE under 7-day CIRC-2026-10
        before = self.client.post(
            "/ask",
            headers={"X-Customer-Id": "C1001"},
            json={"question": "Can I return the headphones from order O-100001?", "as_of_date": REF_DATE},
        ).json()
        self.assertIn("Yes, you can return", before["answer"])

        # Ingest unseen circular via POST /ingest WITHOUT explicit rules JSON -> auto-extracted & validated!
        circ_md = (
            "# Judge Live Circular: Shortened Electronics Return Window\n\n"
            "## Section 1. Revised Electronics Return Window\n"
            "Effective 2026-12-20, this Head Office Circular explicitly supersedes CIRC-2026-10#1.\n"
            "The return window for ELECTRONICS is shortened to 5 calendar days "
            "(return_window_days <= 5) for ALL tiers.\n"
        ).encode("utf-8")
        meta = {
            "doc_id": "CIRC-2026-JDG1",
            "title": "Judge Live Electronics Window Circular",
            "issuer": "Head Office Operations",
            "authority_level": 2,
            "doc_type": "circular",
            "version": "1.0",
            "effective_from": "2026-12-20",
            "supersedes": "CIRC-2026-10#1",
            "scope_categories": "ELECTRONICS",
            "scope_tiers": "ALL",
            "synthetic": "Y",
        }
        ing = self.client.post(
            "/ingest",
            files={"file": ("CIRC-2026-JDG1.md", circ_md, "text/markdown")},
            data={"metadata": json.dumps(meta)},
        )
        self.assertEqual(ing.status_code, 200, ing.text)
        ing_data = ing.json()
        self.assertEqual(ing_data["doc_id"], "CIRC-2026-JDG1")
        self.assertEqual(ing_data["status"], "indexed")
        self.assertEqual(len(ing_data["rules_activated"]), 1)

        # Immediately re-query WITHOUT restart -> O-100001 (7 days > 5 days) MUST now be INELIGIBLE!
        after = self.client.post(
            "/ask",
            headers={"X-Customer-Id": "C1001"},
            json={"question": "Can I return the headphones from order O-100001?", "as_of_date": REF_DATE},
        ).json()
        self.assertEqual(after["answer_type"], "calculated")
        self.assertIn("not eligible", after["answer"].lower())
        self.assertTrue(any(c["doc_id"] == "CIRC-2026-JDG1" for c in after["citations"]))

        # GET /sources immediately reflects the new circular
        src_ids = {s["doc_id"] for s in self.client.get("/sources").json()["sources"]}
        self.assertIn("CIRC-2026-JDG1", src_ids)

    def test_05_malformed_requests_and_failed_ingestion_rollback_safety(self) -> None:
        # 1. Malformed POST /ask payloads -> HTTP 422
        self.assertEqual(self.client.post("/ask", json={"question": "   "}).status_code, 422)
        self.assertEqual(
            self.client.post("/ask", json={"question": "hi", "as_of_date": "2026-99-99"}).status_code,
            422,
        )

        # 2. Unsupported file extension -> HTTP 400
        bad_meta = json.dumps(
            {
                "doc_id": "BAD-EXT-1",
                "title": "Bad File",
                "issuer": "Ops",
                "authority_level": 2,
                "doc_type": "circular",
                "version": "1.0",
                "effective_from": "2026-12-21",
                "scope_categories": "ALL",
                "scope_tiers": "ALL",
            }
        )
        self.assertEqual(
            self.client.post(
                "/ingest",
                files={"file": ("virus.exe", b"MZ...", "application/octet-stream")},
                data={"metadata": bad_meta},
            ).status_code,
            400,
        )

        # 3. Malformed metadata JSON -> HTTP 422
        self.assertEqual(
            self.client.post(
                "/ingest",
                files={"file": ("ok.txt", b"Section 1. Hello", "text/plain")},
                data={"metadata": "{not-valid-json"},
            ).status_code,
            422,
        )

        # 4. Empty / whitespace-only document -> HTTP 400 and zero DB pollution
        self.assertEqual(
            self.client.post(
                "/ingest",
                files={"file": ("empty.txt", b"   \n\t  ", "text/plain")},
                data={"metadata": bad_meta},
            ).status_code,
            400,
        )

        # 5. Simulated vector-store failure mid-ingest -> HTTP 500 AND SQLite/CSV rolled back cleanly!
        with get_connection(self.cfg.sqlite_path) as conn:
            sources_before = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
            rules_before = conn.execute("SELECT COUNT(*) FROM rule_registry").fetchone()[0]
        chunks_before = self.store.count()

        original_upsert = self.store.upsert_document_chunks

        def _failing_upsert(*args, **kwargs):
            raise RuntimeError("Simulated ChromaDB disk failure")

        self.store.upsert_document_chunks = _failing_upsert  # type: ignore[assignment]
        try:
            fail_meta = json.dumps(
                {
                    "doc_id": "ROLLBACK-DOC-1",
                    "title": "Should Roll Back",
                    "issuer": "Head Office",
                    "authority_level": 2,
                    "doc_type": "circular",
                    "version": "1.0",
                    "effective_from": "2026-12-21",
                    "scope_categories": "FASHION",
                    "scope_tiers": "ALL",
                    "synthetic": "Y",
                }
            )
            r_fail = self.client.post(
                "/ingest",
                files={
                    "file": (
                        "rollback.md",
                        b"## Section 1. Fashion Window\nFashion return_window_days <= 20.\n",
                        "text/markdown",
                    )
                },
                data={"metadata": fail_meta},
            )
            self.assertEqual(r_fail.status_code, 500)
        finally:
            self.store.upsert_document_chunks = original_upsert  # type: ignore[assignment]

        # Assert zero partial ingestion across SQLite, ChromaDB, and source_register.csv!
        with get_connection(self.cfg.sqlite_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0], sources_before)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM rule_registry").fetchone()[0], rules_before)
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM sources WHERE doc_id = 'ROLLBACK-DOC-1'").fetchone()[0],
                0,
            )
        self.assertEqual(self.store.count(), chunks_before)
        self.assertNotIn("ROLLBACK-DOC-1", self.cfg.source_register_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
