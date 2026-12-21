"""Phase 1 tests: Annex C schema fidelity, synthetic data validation, and judge CSV loader."""

from __future__ import annotations

import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.db.database import get_connection, init_db
from app.db.schema import ANNEX_C_EXPECTED_COLUMNS
from scripts.load_data import load_csv_directory
from scripts.validate_data import validate_directory

SYNTHETIC_DIR = Path(__file__).resolve().parent.parent / "data" / "synthetic"


class TestPhase1SchemaAndData(unittest.TestCase):
    def test_exact_annex_c_columns_no_extra_columns(self) -> None:
        """Every mandatory Annex C table must have the exact specified columns (including `returns`)."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            init_db(db_path)
            with get_connection(db_path) as conn:
                for table_name, expected_cols in ANNEX_C_EXPECTED_COLUMNS.items():
                    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
                    actual_cols = tuple(r["name"] for r in rows)
                    self.assertEqual(
                        actual_cols,
                        expected_cols,
                        f"Table {table_name} columns drifted from Annex C!",
                    )
                # Auxiliary tables exist separately
                aux_tables = {
                    r["name"]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                for required_aux in (
                    "sources",
                    "return_approvals",
                    "pending_rule_candidates",
                    "audit_logs",
                ):
                    self.assertIn(required_aux, aux_tables)

    def test_synthetic_dataset_passes_validation_with_zero_violations(self) -> None:
        violations, summary = validate_directory(
            SYNTHETIC_DIR,
            forbid_reserved=True,
            check_minimums=True,
            check_edge_cases=True,
        )
        self.assertEqual(violations, [], f"Unexpected violations: {violations}")
        self.assertGreaterEqual(summary["counts"]["customers"], 30)
        self.assertGreaterEqual(summary["counts"]["products"], 20)
        self.assertGreaterEqual(summary["counts"]["orders"], 60)
        self.assertTrue(all(summary["edge_cases"].values()))

    def test_validator_rejects_reserved_judge_ids_in_own_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Copy synthetic CSVs and inject a reserved customer_id C9001
            for fname in ("customers.csv", "products.csv", "orders.csv", "order_items.csv", "returns.csv"):
                (tdir / fname).write_text((SYNTHETIC_DIR / fname).read_text(encoding="utf-8"), encoding="utf-8")
            with (tdir / "customers.csv").open("a", encoding="utf-8", newline="") as fh:
                csv.writer(fh).writerow(["C9001", "Judge Test", "GOLD", "Delhi", 2024])

            violations, _ = validate_directory(tdir, forbid_reserved=True)
            self.assertTrue(any("C9001" in v for v in violations))

            # Allowed when validating judge bundle
            violations_judge, _ = validate_directory(
                tdir, forbid_reserved=False, check_minimums=False, check_edge_cases=False
            )
            self.assertEqual(violations_judge, [])

    def test_csv_loader_loads_synthetic_and_judge_reserved_bundle_idempotently(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            # 1. Load our synthetic dataset
            loaded = load_csv_directory(SYNTHETIC_DIR, db_path)
            self.assertEqual(loaded["customers"], 36)
            self.assertEqual(loaded["products"], 25)
            self.assertEqual(loaded["orders"], 75)

            # Reloading is idempotent
            loaded_again = load_csv_directory(SYNTHETIC_DIR, db_path)
            self.assertEqual(loaded_again["orders"], 75)

            # 2. Load a simulated judge bundle with reserved IDs (C9001, SKU-JDG01, O-900001)
            judge_dir = Path(tmp) / "judge_bundle"
            judge_dir.mkdir()
            with (judge_dir / "customers.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["customer_id", "full_name", "tier", "city", "joined_year"])
                w.writerow(["C9001", "Judge Synthetic User", "PLATINUM", "Bengaluru", 2025])
            with (judge_dir / "products.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["sku", "name", "category", "price", "warranty_months"])
                w.writerow(["SKU-JDG01", "Judge Test Monitor", "ELECTRONICS", 14999.0, 12])
            with (judge_dir / "orders.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["order_id", "customer_id", "order_date", "status", "payment_method", "delivery_note"])
                w.writerow(["O-900001", "C9001", "2026-12-15", "DELIVERED", "UPI", ""])
            with (judge_dir / "order_items.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["order_id", "sku", "qty", "net_unit_price", "delivered_on"])
                w.writerow(["O-900001", "SKU-JDG01", 1, 13999.0, "2026-12-18"])

            judge_loaded = load_csv_directory(judge_dir, db_path)
            self.assertEqual(judge_loaded["customers"], 1)
            self.assertEqual(judge_loaded["products"], 1)
            self.assertEqual(judge_loaded["orders"], 1)
            self.assertEqual(judge_loaded["order_items"], 1)

            with get_connection(db_path) as conn:
                total_customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
                self.assertEqual(total_customers, 37)
                row = conn.execute(
                    "SELECT o.order_id, oi.sku, oi.net_unit_price FROM orders o "
                    "JOIN order_items oi ON o.order_id = oi.order_id WHERE o.customer_id = 'C9001'"
                ).fetchone()
                self.assertEqual(row["order_id"], "O-900001")
                self.assertEqual(row["sku"], "SKU-JDG01")
                self.assertAlmostEqual(row["net_unit_price"], 13999.0)

    def test_loader_rejects_invalid_delivered_on_for_shipped_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            load_csv_directory(SYNTHETIC_DIR, db_path)

            bad_dir = Path(tmp) / "bad_bundle"
            bad_dir.mkdir()
            with (bad_dir / "orders.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["order_id", "customer_id", "order_date", "status", "payment_method", "delivery_note"])
                w.writerow(["O-900099", "C1001", "2026-12-19", "SHIPPED", "UPI", ""])
            with (bad_dir / "order_items.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["order_id", "sku", "qty", "net_unit_price", "delivered_on"])
                w.writerow(["O-900099", "SKU-E001", 1, 2999.0, "2026-12-20"])

            with self.assertRaises(ValueError):
                load_csv_directory(bad_dir, db_path)

            # Transaction rolled back cleanly: O-900099 was NOT committed
            with get_connection(db_path) as conn:
                count = conn.execute(
                    "SELECT COUNT(*) FROM orders WHERE order_id = 'O-900099'"
                ).fetchone()[0]
                self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
