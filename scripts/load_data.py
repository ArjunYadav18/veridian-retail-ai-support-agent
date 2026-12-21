"""Judge-ready Annex C CSV data loader.

Loads customers, products, orders, order_items, returns (and optionally sources
and rule_registry) from CSV files in a directory into SQLite.

Usage:
    python scripts/load_data.py --dir data/synthetic
    python scripts/load_data.py --dir test_customers/ --db data/sqlite/retail_support.db
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

# Ensure repository root is on sys.path when invoked as `python scripts/load_data.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.db.database import get_connection, init_db  # noqa: E402


def _read_optional_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _clean_nullable(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def load_csv_directory(data_dir: Path, db_path: Path | str | None = None) -> dict[str, int]:
    """Load Annex C CSV files from `data_dir` into SQLite in FK order.

    Supports loading either a full dataset or a partial judge bundle (e.g., only
    customers.csv, orders.csv, order_items.csv). Uses UPSERT so reloading is safe
    and idempotent. Judge-reserved IDs (C9000+, SKU-JDG*, O-900000+) are allowed.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    init_db(db_path)

    sources_file = data_dir / "source_register.csv"
    if not sources_file.exists():
        sources_file = data_dir / "sources.csv"

    sources_rows = _read_optional_csv(sources_file)
    customers_rows = _read_optional_csv(data_dir / "customers.csv")
    products_rows = _read_optional_csv(data_dir / "products.csv")
    orders_rows = _read_optional_csv(data_dir / "orders.csv")
    order_items_rows = _read_optional_csv(data_dir / "order_items.csv")
    returns_rows = _read_optional_csv(data_dir / "returns.csv")
    rules_rows = _read_optional_csv(data_dir / "rule_registry.csv")

    counts = {
        "sources": 0,
        "customers": 0,
        "products": 0,
        "orders": 0,
        "order_items": 0,
        "returns": 0,
        "rule_registry": 0,
    }

    with get_connection(db_path) as conn:
        # 1. sources (optional)
        for r in sources_rows:
            conn.execute(
                """
                INSERT INTO sources (
                    doc_id, title, issuer, authority_level, doc_type, version,
                    effective_from, effective_to, supersedes, scope_categories,
                    scope_tiers, provenance, retrieved_on, synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title=excluded.title,
                    issuer=excluded.issuer,
                    authority_level=excluded.authority_level,
                    doc_type=excluded.doc_type,
                    version=excluded.version,
                    effective_from=excluded.effective_from,
                    effective_to=excluded.effective_to,
                    supersedes=excluded.supersedes,
                    scope_categories=excluded.scope_categories,
                    scope_tiers=excluded.scope_tiers,
                    provenance=excluded.provenance,
                    retrieved_on=excluded.retrieved_on,
                    synthetic=excluded.synthetic
                """,
                (
                    r["doc_id"].strip(),
                    r["title"].strip(),
                    r["issuer"].strip(),
                    int(r["authority_level"]),
                    r["doc_type"].strip(),
                    r["version"].strip(),
                    r["effective_from"].strip(),
                    _clean_nullable(r.get("effective_to")),
                    _clean_nullable(r.get("supersedes")),
                    r["scope_categories"].strip(),
                    r["scope_tiers"].strip(),
                    r["provenance"].strip(),
                    r["retrieved_on"].strip(),
                    r["synthetic"].strip(),
                ),
            )
            counts["sources"] += 1

        # 2. customers
        for r in customers_rows:
            conn.execute(
                """
                INSERT INTO customers (customer_id, full_name, tier, city, joined_year)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(customer_id) DO UPDATE SET
                    full_name=excluded.full_name,
                    tier=excluded.tier,
                    city=excluded.city,
                    joined_year=excluded.joined_year
                """,
                (
                    r["customer_id"].strip(),
                    r["full_name"].strip(),
                    r["tier"].strip(),
                    r["city"].strip(),
                    int(r["joined_year"]),
                ),
            )
            counts["customers"] += 1

        # 3. products
        for r in products_rows:
            conn.execute(
                """
                INSERT INTO products (sku, name, category, price, warranty_months)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(sku) DO UPDATE SET
                    name=excluded.name,
                    category=excluded.category,
                    price=excluded.price,
                    warranty_months=excluded.warranty_months
                """,
                (
                    r["sku"].strip(),
                    r["name"].strip(),
                    r["category"].strip(),
                    float(r["price"]),
                    int(r["warranty_months"]),
                ),
            )
            counts["products"] += 1

        # 4. orders
        for r in orders_rows:
            date.fromisoformat(r["order_date"].strip())  # validate ISO date
            conn.execute(
                """
                INSERT INTO orders (
                    order_id, customer_id, order_date, status, payment_method, delivery_note
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(order_id) DO UPDATE SET
                    customer_id=excluded.customer_id,
                    order_date=excluded.order_date,
                    status=excluded.status,
                    payment_method=excluded.payment_method,
                    delivery_note=excluded.delivery_note
                """,
                (
                    r["order_id"].strip(),
                    r["customer_id"].strip(),
                    r["order_date"].strip(),
                    r["status"].strip(),
                    r["payment_method"].strip(),
                    r.get("delivery_note", "") or "",
                ),
            )
            counts["orders"] += 1

        # 5. order_items (enforce cross-table logical constraints from Annex C)
        for r in order_items_rows:
            oid = r["order_id"].strip()
            sku = r["sku"].strip()
            qty = int(r["qty"])
            net_price = float(r["net_unit_price"])
            delivered_on = _clean_nullable(r.get("delivered_on"))

            order_row = conn.execute(
                "SELECT order_date, status FROM orders WHERE order_id = ?", (oid,)
            ).fetchone()
            if order_row is None:
                raise ValueError(f"order_item references missing order_id: {oid}")
            prod_row = conn.execute(
                "SELECT price FROM products WHERE sku = ?", (sku,)
            ).fetchone()
            if prod_row is None:
                raise ValueError(f"order_item references missing sku: {sku}")
            if net_price > float(prod_row["price"]) + 1e-6:
                raise ValueError(
                    f"net_unit_price ({net_price}) exceeds product list price ({prod_row['price']}) for ({oid}, {sku})"
                )
            if order_row["status"] == "DELIVERED":
                if not delivered_on:
                    raise ValueError(f"DELIVERED order_item ({oid}, {sku}) missing delivered_on")
                if date.fromisoformat(delivered_on) < date.fromisoformat(order_row["order_date"]):
                    raise ValueError(
                        f"delivered_on ({delivered_on}) precedes order_date ({order_row['order_date']}) for ({oid}, {sku})"
                    )
            else:
                if delivered_on is not None:
                    raise ValueError(
                        f"Non-DELIVERED ({order_row['status']}) order_item ({oid}, {sku}) cannot have delivered_on"
                    )

            conn.execute(
                """
                INSERT INTO order_items (order_id, sku, qty, net_unit_price, delivered_on)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(order_id, sku) DO UPDATE SET
                    qty=excluded.qty,
                    net_unit_price=excluded.net_unit_price,
                    delivered_on=excluded.delivered_on
                """,
                (oid, sku, qty, net_price, delivered_on),
            )
            counts["order_items"] += 1

        # 6. returns
        for r in returns_rows:
            date.fromisoformat(r["requested_on"].strip())
            conn.execute(
                """
                INSERT INTO returns (
                    return_id, order_id, sku, requested_on, reason, status, refund_amount
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(return_id) DO UPDATE SET
                    order_id=excluded.order_id,
                    sku=excluded.sku,
                    requested_on=excluded.requested_on,
                    reason=excluded.reason,
                    status=excluded.status,
                    refund_amount=excluded.refund_amount
                """,
                (
                    r["return_id"].strip(),
                    r["order_id"].strip(),
                    r["sku"].strip(),
                    r["requested_on"].strip(),
                    r["reason"].strip(),
                    r["status"].strip(),
                    float(r["refund_amount"]),
                ),
            )
            counts["returns"] += 1

        # 7. rule_registry (optional)
        for r in rules_rows:
            conn.execute(
                """
                INSERT INTO rule_registry (
                    rule_id, description, parameter, operator, value,
                    scope_categories, scope_tiers, effective_from, effective_to,
                    source_doc_id, source_section
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rule_id) DO UPDATE SET
                    description=excluded.description,
                    parameter=excluded.parameter,
                    operator=excluded.operator,
                    value=excluded.value,
                    scope_categories=excluded.scope_categories,
                    scope_tiers=excluded.scope_tiers,
                    effective_from=excluded.effective_from,
                    effective_to=excluded.effective_to,
                    source_doc_id=excluded.source_doc_id,
                    source_section=excluded.source_section
                """,
                (
                    r["rule_id"].strip(),
                    r["description"].strip(),
                    r["parameter"].strip(),
                    r["operator"].strip(),
                    r["value"].strip(),
                    r["scope_categories"].strip(),
                    r["scope_tiers"].strip(),
                    r["effective_from"].strip(),
                    _clean_nullable(r.get("effective_to")),
                    r["source_doc_id"].strip(),
                    r["source_section"].strip(),
                ),
            )
            counts["rule_registry"] += 1

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Annex C CSV files into SQLite.")
    parser.add_argument("--dir", type=Path, required=True, help="Directory containing Annex C CSVs.")
    parser.add_argument("--db", type=Path, default=None, help="Optional path to SQLite DB file.")
    args = parser.parse_args()

    loaded = load_csv_directory(args.dir, args.db)
    print("Loaded CSV records into SQLite:", json.dumps(loaded, indent=2))


if __name__ == "__main__":
    main()
