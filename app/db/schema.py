"""Exact Annex C SQLite schema plus approved auxiliary tables.

Mandatory Annex C tables (columns must NEVER be renamed, removed, or altered):
- customers
- products
- orders
- order_items
- returns
- rule_registry

Auxiliary tables (separate from Annex C core tables):
- sources                 (mirrors Annex B Source Register)
- return_approvals        (stores approval_required & idempotency_key outside `returns`)
- pending_rule_candidates (stores uncertain auto-extracted rules pending review)
- audit_logs              (persists Annex D audit records)
"""

from __future__ import annotations

ANNEX_C_EXPECTED_COLUMNS: dict[str, tuple[str, ...]] = {
    "customers": ("customer_id", "full_name", "tier", "city", "joined_year"),
    "products": ("sku", "name", "category", "price", "warranty_months"),
    "orders": (
        "order_id",
        "customer_id",
        "order_date",
        "status",
        "payment_method",
        "delivery_note",
    ),
    "order_items": ("order_id", "sku", "qty", "net_unit_price", "delivered_on"),
    "returns": (
        "return_id",
        "order_id",
        "sku",
        "requested_on",
        "reason",
        "status",
        "refund_amount",
    ),
    "rule_registry": (
        "rule_id",
        "description",
        "parameter",
        "operator",
        "value",
        "scope_categories",
        "scope_tiers",
        "effective_from",
        "effective_to",
        "source_doc_id",
        "source_section",
    ),
}

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

-- ============================================================================
-- Auxiliary table: sources (Annex B Source Register)
-- Defined first so rule_registry.source_doc_id can reference sources(doc_id).
-- ============================================================================
CREATE TABLE IF NOT EXISTS sources (
    doc_id           TEXT PRIMARY KEY,
    title            TEXT NOT NULL,
    issuer           TEXT NOT NULL,
    authority_level  INTEGER NOT NULL CHECK (authority_level BETWEEN 1 AND 5),
    doc_type         TEXT NOT NULL CHECK (
        doc_type IN ('regulation', 'circular', 'notice', 'faq', 'handbook', 'unofficial')
    ),
    version          TEXT NOT NULL,
    effective_from   TEXT NOT NULL,
    effective_to     TEXT,
    supersedes       TEXT,
    scope_categories TEXT NOT NULL,
    scope_tiers      TEXT NOT NULL,
    provenance       TEXT NOT NULL,
    retrieved_on     TEXT NOT NULL,
    synthetic        TEXT NOT NULL CHECK (synthetic IN ('Y', 'N'))
);

-- ============================================================================
-- Annex C fixed schema: customers
-- ============================================================================
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    full_name   TEXT NOT NULL,
    tier        TEXT NOT NULL CHECK (tier IN ('STANDARD', 'GOLD', 'PLATINUM')),
    city        TEXT NOT NULL,
    joined_year INTEGER NOT NULL
);

-- ============================================================================
-- Annex C fixed schema: products
-- ============================================================================
CREATE TABLE IF NOT EXISTS products (
    sku             TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    category        TEXT NOT NULL,
    price           REAL NOT NULL CHECK (price > 0),
    warranty_months INTEGER NOT NULL CHECK (warranty_months >= 0)
);

-- ============================================================================
-- Annex C fixed schema: orders
-- ============================================================================
CREATE TABLE IF NOT EXISTS orders (
    order_id       TEXT PRIMARY KEY,
    customer_id    TEXT NOT NULL REFERENCES customers(customer_id),
    order_date     TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('PLACED', 'SHIPPED', 'DELIVERED', 'CANCELLED')),
    payment_method TEXT NOT NULL CHECK (payment_method IN ('UPI', 'CARD', 'COD')),
    delivery_note  TEXT
);

-- ============================================================================
-- Annex C fixed schema: order_items
-- ============================================================================
CREATE TABLE IF NOT EXISTS order_items (
    order_id       TEXT NOT NULL REFERENCES orders(order_id),
    sku            TEXT NOT NULL REFERENCES products(sku),
    qty            INTEGER NOT NULL CHECK (qty >= 1),
    net_unit_price REAL NOT NULL CHECK (net_unit_price > 0),
    delivered_on   TEXT,
    PRIMARY KEY (order_id, sku)
);

-- ============================================================================
-- Annex C fixed schema: returns (EXACT columns preserved; NO extra columns)
-- ============================================================================
CREATE TABLE IF NOT EXISTS returns (
    return_id     TEXT PRIMARY KEY,
    order_id      TEXT NOT NULL,
    sku           TEXT NOT NULL,
    requested_on  TEXT NOT NULL,
    reason        TEXT NOT NULL CHECK (
        reason IN ('DEFECTIVE', 'DAMAGED', 'WRONG_ITEM', 'CHANGED_MIND')
    ),
    status        TEXT NOT NULL CHECK (
        status IN ('REQUESTED', 'PICKED_UP', 'REFUNDED', 'REJECTED')
    ),
    refund_amount REAL NOT NULL CHECK (refund_amount >= 0),
    FOREIGN KEY (order_id, sku) REFERENCES order_items(order_id, sku)
);

-- ============================================================================
-- Annex C fixed schema: rule_registry
-- ============================================================================
CREATE TABLE IF NOT EXISTS rule_registry (
    rule_id          TEXT PRIMARY KEY,
    description      TEXT NOT NULL,
    parameter        TEXT NOT NULL,
    operator         TEXT NOT NULL,
    value            TEXT NOT NULL,
    scope_categories TEXT NOT NULL,
    scope_tiers      TEXT NOT NULL,
    effective_from   TEXT NOT NULL,
    effective_to     TEXT,
    source_doc_id    TEXT NOT NULL REFERENCES sources(doc_id),
    source_section   TEXT NOT NULL
);

-- ============================================================================
-- Auxiliary table: return_approvals (approval_required & idempotency metadata)
-- ============================================================================
CREATE TABLE IF NOT EXISTS return_approvals (
    return_id                 TEXT PRIMARY KEY REFERENCES returns(return_id),
    approval_required         INTEGER NOT NULL CHECK (approval_required IN (0, 1)),
    approval_reason           TEXT,
    auto_refund_limit_applied REAL,
    idempotency_key           TEXT UNIQUE,
    created_at                TEXT NOT NULL
);

-- ============================================================================
-- Auxiliary table: pending_rule_candidates (uncertain auto-extracted rules)
-- ============================================================================
CREATE TABLE IF NOT EXISTS pending_rule_candidates (
    candidate_id      TEXT PRIMARY KEY,
    source_doc_id     TEXT NOT NULL REFERENCES sources(doc_id),
    source_section    TEXT,
    raw_json          TEXT NOT NULL,
    validation_errors TEXT NOT NULL,
    status            TEXT NOT NULL CHECK (status IN ('PENDING_REVIEW', 'APPROVED', 'REJECTED')),
    created_at        TEXT NOT NULL
);

-- ============================================================================
-- Auxiliary table: audit_logs (Annex D audit records)
-- ============================================================================
CREATE TABLE IF NOT EXISTS audit_logs (
    trace_id          TEXT PRIMARY KEY,
    timestamp         TEXT NOT NULL,
    customer_id       TEXT,
    question_category TEXT,
    question_redacted TEXT NOT NULL,
    answer_type       TEXT NOT NULL,
    record_json       TEXT NOT NULL
);

-- Helpful indexes for common lookups
CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);
CREATE INDEX IF NOT EXISTS idx_order_items_sku ON order_items(sku);
CREATE INDEX IF NOT EXISTS idx_returns_order_sku ON returns(order_id, sku);
CREATE INDEX IF NOT EXISTS idx_rule_registry_param ON rule_registry(parameter);
CREATE INDEX IF NOT EXISTS idx_audit_logs_customer ON audit_logs(customer_id);
"""
