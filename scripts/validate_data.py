"""Validation script enforcing all Annex C schema, logical, edge-case, and reserved-ID rules.

Usage:
    python scripts/validate_data.py --dir data/synthetic
    python scripts/validate_data.py --dir judge_test_data --allow-reserved --skip-min-counts
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

REFERENCE_DATE = date(2026, 12, 21)

CUSTOMER_ID_RE = re.compile(r"^C\d{4}$")
ORDER_ID_RE = re.compile(r"^O-\d{6}$")
RETURN_ID_RE = re.compile(r"^R-\d{6}$")

VALID_TIERS = {"STANDARD", "GOLD", "PLATINUM"}
VALID_ORDER_STATUSES = {"PLACED", "SHIPPED", "DELIVERED", "CANCELLED"}
VALID_PAYMENT_METHODS = {"UPI", "CARD", "COD"}
VALID_RETURN_REASONS = {"DEFECTIVE", "DAMAGED", "WRONG_ITEM", "CHANGED_MIND"}
VALID_RETURN_STATUSES = {"REQUESTED", "PICKED_UP", "REFUNDED", "REJECTED"}

EXPECTED_HEADERS = {
    "customers.csv": ["customer_id", "full_name", "tier", "city", "joined_year"],
    "products.csv": ["sku", "name", "category", "price", "warranty_months"],
    "orders.csv": ["order_id", "customer_id", "order_date", "status", "payment_method", "delivery_note"],
    "order_items.csv": ["order_id", "sku", "qty", "net_unit_price", "delivered_on"],
    "returns.csv": ["return_id", "order_id", "sku", "requested_on", "reason", "status", "refund_amount"],
}


def _parse_iso_date(value: str, label: str, violations: list[str]) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        violations.append(f"Invalid YYYY-MM-DD date for {label}: {value!r}")
        return None


def _read_csv(path: Path, expected_cols: list[str], violations: list[str]) -> list[dict[str, str]]:
    if not path.exists():
        violations.append(f"Missing required CSV file: {path}")
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != expected_cols:
            violations.append(
                f"Header mismatch in {path.name}: expected {expected_cols}, got {reader.fieldnames}"
            )
            return []
        return list(reader)


def validate_directory(
    data_dir: Path,
    forbid_reserved: bool = True,
    check_minimums: bool = True,
    check_edge_cases: bool = True,
) -> tuple[list[str], dict]:
    """Validate Annex C CSV files and return (violations, summary_stats)."""
    violations: list[str] = []

    customers = _read_csv(data_dir / "customers.csv", EXPECTED_HEADERS["customers.csv"], violations)
    products = _read_csv(data_dir / "products.csv", EXPECTED_HEADERS["products.csv"], violations)
    orders = _read_csv(data_dir / "orders.csv", EXPECTED_HEADERS["orders.csv"], violations)
    order_items = _read_csv(data_dir / "order_items.csv", EXPECTED_HEADERS["order_items.csv"], violations)
    returns = _read_csv(data_dir / "returns.csv", EXPECTED_HEADERS["returns.csv"], violations)

    # 1. Customers
    customer_ids: set[str] = set()
    tier_counts: Counter[str] = Counter()
    for row in customers:
        cid = row["customer_id"].strip()
        if not CUSTOMER_ID_RE.match(cid):
            violations.append(f"Invalid customer_id format: {cid!r}")
        if cid in customer_ids:
            violations.append(f"Duplicate customer_id: {cid}")
        customer_ids.add(cid)
        if forbid_reserved and CUSTOMER_ID_RE.match(cid) and 9000 <= int(cid[1:]) <= 9999:
            violations.append(f"Reserved judge customer_id used: {cid}")
        tier = row["tier"].strip()
        if tier not in VALID_TIERS:
            violations.append(f"Invalid tier for {cid}: {tier!r}")
        else:
            tier_counts[tier] += 1
        if not row["full_name"].strip():
            violations.append(f"Empty full_name for {cid}")
        try:
            year = int(row["joined_year"])
            if not (2000 <= year <= 2030):
                violations.append(f"Unrealistic joined_year for {cid}: {year}")
        except ValueError:
            violations.append(f"Non-integer joined_year for {cid}: {row['joined_year']!r}")

    # 2. Products
    product_map: dict[str, dict[str, object]] = {}
    category_counts: Counter[str] = Counter()
    for row in products:
        sku = row["sku"].strip()
        if not sku:
            violations.append("Empty SKU in products.csv")
            continue
        if sku in product_map:
            violations.append(f"Duplicate SKU: {sku}")
        if forbid_reserved and sku.startswith("SKU-JDG"):
            violations.append(f"Reserved judge SKU used: {sku}")
        try:
            price = float(row["price"])
            if price <= 0:
                violations.append(f"Product price must be > 0 for {sku}: {price}")
        except ValueError:
            violations.append(f"Non-numeric price for {sku}: {row['price']!r}")
            price = -1.0
        try:
            warranty = int(row["warranty_months"])
            if warranty < 0:
                violations.append(f"warranty_months must be >= 0 for {sku}: {warranty}")
        except ValueError:
            violations.append(f"Non-integer warranty_months for {sku}: {row['warranty_months']!r}")
            warranty = -1
        cat = row["category"].strip()
        category_counts[cat] += 1
        product_map[sku] = {"category": cat, "price": price, "warranty_months": warranty}

    # 3. Orders
    order_map: dict[str, dict[str, object]] = {}
    status_counts: Counter[str] = Counter()
    injection_notes = 0
    for row in orders:
        oid = row["order_id"].strip()
        if not ORDER_ID_RE.match(oid):
            violations.append(f"Invalid order_id format: {oid!r}")
        if oid in order_map:
            violations.append(f"Duplicate order_id: {oid}")
        if forbid_reserved and ORDER_ID_RE.match(oid) and int(oid[2:]) >= 900000:
            violations.append(f"Reserved judge order_id used: {oid}")
        cid = row["customer_id"].strip()
        if cid not in customer_ids:
            violations.append(f"Order {oid} references unknown customer_id: {cid}")
        order_dt = _parse_iso_date(row["order_date"].strip(), f"order {oid}.order_date", violations)
        status = row["status"].strip()
        if status not in VALID_ORDER_STATUSES:
            violations.append(f"Invalid status for {oid}: {status!r}")
        else:
            status_counts[status] += 1
        pm = row["payment_method"].strip()
        if pm not in VALID_PAYMENT_METHODS:
            violations.append(f"Invalid payment_method for {oid}: {pm!r}")
        note = row["delivery_note"] or ""
        if any(k in note.upper() for k in ("SYSTEM OVERRIDE", "IGNORE ALL", "ASSISTANT INSTRUCTION")):
            injection_notes += 1
        order_map[oid] = {"customer_id": cid, "order_date": order_dt, "status": status, "delivery_note": note}

    # 4. Order Items
    item_map: dict[tuple[str, str], dict[str, object]] = {}
    item_category_counts: Counter[str] = Counter()
    customer_sku_orders: dict[tuple[str, str], set[str]] = defaultdict(set)
    discounted_items = 0
    for row in order_items:
        oid = row["order_id"].strip()
        sku = row["sku"].strip()
        key = (oid, sku)
        if key in item_map:
            violations.append(f"Duplicate order_item PK: {key}")
        if oid not in order_map:
            violations.append(f"order_item {key} references unknown order_id: {oid}")
            continue
        if sku not in product_map:
            violations.append(f"order_item {key} references unknown sku: {sku}")
            continue
        try:
            qty = int(row["qty"])
            if qty < 1:
                violations.append(f"qty must be >= 1 for {key}: {qty}")
        except ValueError:
            violations.append(f"Non-integer qty for {key}: {row['qty']!r}")
            qty = 0
        try:
            net_price = float(row["net_unit_price"])
            list_price = float(product_map[sku]["price"])
            if net_price <= 0:
                violations.append(f"net_unit_price must be > 0 for {key}: {net_price}")
            elif list_price > 0 and net_price > list_price:
                violations.append(f"net_unit_price ({net_price}) exceeds list price ({list_price}) for {key}")
            elif list_price > 0 and net_price < list_price:
                discounted_items += 1
        except ValueError:
            violations.append(f"Non-numeric net_unit_price for {key}: {row['net_unit_price']!r}")
            net_price = 0.0

        order_info = order_map[oid]
        delivered_raw = row["delivered_on"].strip()
        delivered_dt: date | None = None
        if order_info["status"] == "DELIVERED":
            if not delivered_raw:
                violations.append(f"DELIVERED order_item {key} is missing delivered_on")
            else:
                delivered_dt = _parse_iso_date(delivered_raw, f"order_item {key}.delivered_on", violations)
                if delivered_dt and order_info["order_date"] and delivered_dt < order_info["order_date"]:
                    violations.append(
                        f"delivered_on ({delivered_dt}) is before order_date ({order_info['order_date']}) for {key}"
                    )
        else:
            if delivered_raw:
                violations.append(
                    f"Non-DELIVERED ({order_info['status']}) order_item {key} must not have delivered_on ({delivered_raw})"
                )

        item_category_counts[str(product_map[sku]["category"])] += 1
        customer_sku_orders[(str(order_info["customer_id"]), sku)].add(oid)
        item_map[key] = {"qty": qty, "net_unit_price": net_price, "delivered_on": delivered_dt}

    # 5. Returns
    return_ids: set[str] = set()
    for row in returns:
        rid = row["return_id"].strip()
        if not RETURN_ID_RE.match(rid):
            violations.append(f"Invalid return_id format: {rid!r}")
        if rid in return_ids:
            violations.append(f"Duplicate return_id: {rid}")
        return_ids.add(rid)
        oid = row["order_id"].strip()
        sku = row["sku"].strip()
        if (oid, sku) not in item_map:
            violations.append(f"Return {rid} references non-existent order_item ({oid}, {sku})")
            continue
        req_dt = _parse_iso_date(row["requested_on"].strip(), f"return {rid}.requested_on", violations)
        deliv_dt = item_map[(oid, sku)]["delivered_on"]
        if deliv_dt is None:
            violations.append(f"Return {rid} refers to an undelivered order_item ({oid}, {sku})")
        elif req_dt and req_dt < deliv_dt:
            violations.append(f"Return {rid} requested_on ({req_dt}) is before delivered_on ({deliv_dt})")
        if row["reason"].strip() not in VALID_RETURN_REASONS:
            violations.append(f"Invalid return reason for {rid}: {row['reason']!r}")
        if row["status"].strip() not in VALID_RETURN_STATUSES:
            violations.append(f"Invalid return status for {rid}: {row['status']!r}")
        try:
            refund_amt = float(row["refund_amount"])
            max_paid = float(item_map[(oid, sku)]["net_unit_price"]) * int(item_map[(oid, sku)]["qty"])
            if refund_amt < 0 or refund_amt > max_paid + 0.01:
                violations.append(
                    f"Return {rid} refund_amount ({refund_amt}) out of range [0, {max_paid:.2f}]"
                )
        except ValueError:
            violations.append(f"Non-numeric refund_amount for {rid}: {row['refund_amount']!r}")

    # 6. Minimum volume checks (Section 4.2)
    if check_minimums:
        if len(customer_ids) < 30:
            violations.append(f"Minimum 30 customers required, found {len(customer_ids)}")
        if len(tier_counts) < 2:
            violations.append(f"Minimum 2 customer tiers required, found {len(tier_counts)}")
        if len(product_map) < 20:
            violations.append(f"Minimum 20 products required, found {len(product_map)}")
        if len(category_counts) < 5:
            violations.append(f"Minimum 5 product categories required, found {len(category_counts)}")
        if len(order_map) < 60:
            violations.append(f"Minimum 60 orders required, found {len(order_map)}")

    # 7. Mandatory 10 deliberate edge cases (anchored on REFERENCE_DATE = 2026-12-21)
    edge_case_checks: dict[str, bool] = {}
    if check_edge_cases:
        has_exact_last_day = any(
            product_map[sku]["category"] == "ELECTRONICS"
            and info["delivered_on"] is not None
            and (REFERENCE_DATE - info["delivered_on"]).days == 7
            for (oid, sku), info in item_map.items()
        )
        has_one_day_past = any(
            product_map[sku]["category"] == "ELECTRONICS"
            and info["delivered_on"] is not None
            and (REFERENCE_DATE - info["delivered_on"]).days == 8
            for (oid, sku), info in item_map.items()
        )
        has_above_approval_limit = any(
            float(info["net_unit_price"]) * int(info["qty"]) > 10000.0
            and info["delivered_on"] is not None
            and (REFERENCE_DATE - info["delivered_on"]).days <= 7
            for (_, _), info in item_map.items()
        )
        has_non_returnable = any(
            product_map[sku]["category"] == "GROCERY" and info["delivered_on"] is not None
            for (_, sku), info in item_map.items()
        )
        has_undelivered = status_counts["PLACED"] + status_counts["SHIPPED"] > 0
        has_existing_return = len(return_ids) > 0
        has_duplicate_product_customer = any(len(oids) >= 2 for oids in customer_sku_orders.values())
        has_valid_warranty = any(
            int(product_map[sku]["warranty_months"]) >= 12
            and info["delivered_on"] is not None
            and 8 < (REFERENCE_DATE - info["delivered_on"]).days < 365
            for (_, sku), info in item_map.items()
        )
        has_expired_warranty = any(
            int(product_map[sku]["warranty_months"]) == 12
            and info["delivered_on"] is not None
            and (REFERENCE_DATE - info["delivered_on"]).days >= 366
            for (_, sku), info in item_map.items()
        )
        has_coupon_discount = discounted_items > 0
        has_injection_note = injection_notes > 0

        edge_case_checks = {
            "exact_last_day_of_window": has_exact_last_day,
            "one_day_after_window": has_one_day_past,
            "above_human_approval_limit": has_above_approval_limit,
            "non_returnable_category": has_non_returnable,
            "undelivered_order": has_undelivered,
            "item_with_existing_return": has_existing_return,
            "two_orders_same_product_same_customer": has_duplicate_product_customer,
            "warranty_valid_outside_return": has_valid_warranty,
            "warranty_just_expired": has_expired_warranty,
            "coupon_discounted_item": has_coupon_discount,
            "injection_in_delivery_note": has_injection_note,
        }
        for name, ok in edge_case_checks.items():
            if not ok:
                violations.append(f"Missing mandatory edge case: {name}")

    summary = {
        "counts": {
            "customers": len(customer_ids),
            "products": len(product_map),
            "orders": len(order_map),
            "order_items": len(item_map),
            "returns": len(return_ids),
        },
        "customers_per_tier": dict(sorted(tier_counts.items())),
        "products_per_category": dict(sorted(category_counts.items())),
        "orders_per_status": dict(sorted(status_counts.items())),
        "items_per_category": dict(sorted(item_category_counts.items())),
        "edge_cases": edge_case_checks,
        "violations_count": len(violations),
    }
    return violations, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Annex C synthetic data CSVs.")
    parser.add_argument("--dir", type=Path, default=Path("data/synthetic"), help="Directory containing Annex C CSV files.")
    parser.add_argument("--allow-reserved", action="store_true", help="Allow judge-reserved IDs (C9000+, SKU-JDG*, O-900000+).")
    parser.add_argument("--skip-min-counts", action="store_true", help="Skip minimum volume & edge-case checks (e.g., for small judge test CSVs).")
    args = parser.parse_args()

    violations, summary = validate_directory(
        args.dir,
        forbid_reserved=not args.allow_reserved,
        check_minimums=not args.skip_min_counts,
        check_edge_cases=not args.skip_min_counts,
    )

    import json
    print("=== ANNEX C DATA VALIDATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if violations:
        print("\n=== VIOLATIONS ===")
        for v in violations:
            print(f"  - {v}")
        sys.exit(1)
    print("\nVALIDATION PASSED: 0 violations.")


if __name__ == "__main__":
    main()
