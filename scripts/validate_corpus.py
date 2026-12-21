"""Validate Phase 2A document corpus, Annex B source_register.csv, and rule_registry.csv.

Checks:
1. Exact Annex B header columns and valid field values in data/source_register.csv.
2. Every document file exists on disk.
3. All 5 authority levels (1..5) are represented.
4. Scanned PDF (CIRC-2026-10) genuinely has ZERO selectable text layer (requires OCR).
5. Every rule in data/rule_registry.csv references a valid doc_id in source_register.csv
   and valid Annex C columns.
6. Loads source_register.csv + rule_registry.csv into SQLite and verifies FK integrity.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import date
from pathlib import Path

import fitz  # PyMuPDF

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.load_data import load_csv_directory  # noqa: E402

ANNEX_B_HEADERS = [
    "doc_id",
    "title",
    "issuer",
    "authority_level",
    "doc_type",
    "version",
    "effective_from",
    "effective_to",
    "supersedes",
    "scope_categories",
    "scope_tiers",
    "provenance",
    "retrieved_on",
    "synthetic",
]

RULE_REGISTRY_HEADERS = [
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
]

VALID_DOC_TYPES = {"regulation", "circular", "notice", "faq", "handbook", "unofficial"}


def validate_corpus(data_dir: Path | None = None) -> tuple[list[str], dict]:
    data_dir = data_dir or (REPO_ROOT / "data")
    violations: list[str] = []

    reg_path = data_dir / "source_register.csv"
    rules_path = data_dir / "rule_registry.csv"

    # 1. Validate source_register.csv
    with reg_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != ANNEX_B_HEADERS:
            violations.append(f"source_register.csv header mismatch: {reader.fieldnames}")
            sources = []
        else:
            sources = list(reader)

    doc_ids: set[str] = set()
    auth_levels: set[int] = set()
    scanned_pdfs_verified: list[str] = []

    for row in sources:
        did = row["doc_id"].strip()
        if did in doc_ids:
            violations.append(f"Duplicate doc_id: {did}")
        doc_ids.add(did)

        lvl = int(row["authority_level"])
        if lvl not in (1, 2, 3, 4, 5):
            violations.append(f"Invalid authority_level for {did}: {lvl}")
        auth_levels.add(lvl)

        if row["doc_type"].strip() not in VALID_DOC_TYPES:
            violations.append(f"Invalid doc_type for {did}: {row['doc_type']}")
        if row["synthetic"].strip() not in ("Y", "N"):
            violations.append(f"Invalid synthetic flag for {did}: {row['synthetic']}")

        eff_from = date.fromisoformat(row["effective_from"].strip())
        if row["effective_to"].strip():
            eff_to = date.fromisoformat(row["effective_to"].strip())
            if eff_to < eff_from:
                violations.append(f"{did}: effective_to < effective_from")
        date.fromisoformat(row["retrieved_on"].strip())

        doc_file = REPO_ROOT / row["provenance"].strip()
        if not doc_file.exists():
            violations.append(f"Document file missing for {did}: {doc_file}")
        elif doc_file.suffix.lower() == ".pdf":
            with fitz.open(str(doc_file)) as pdf:
                text_len = sum(len(page.get_text("text").strip()) for page in pdf)
                if text_len == 0:
                    scanned_pdfs_verified.append(did)

    if auth_levels != {1, 2, 3, 4, 5}:
        violations.append(f"Expected all authority levels 1..5, found {sorted(auth_levels)}")
    if not scanned_pdfs_verified:
        violations.append("No genuinely scanned image-only PDF (0 selectable text) found in corpus!")

    # 2. Validate rule_registry.csv
    with rules_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != RULE_REGISTRY_HEADERS:
            violations.append(f"rule_registry.csv header mismatch: {reader.fieldnames}")
            rules = []
        else:
            rules = list(reader)

    rule_ids: set[str] = set()
    for r in rules:
        rid = r["rule_id"].strip()
        if rid in rule_ids:
            violations.append(f"Duplicate rule_id: {rid}")
        rule_ids.add(rid)
        if r["source_doc_id"].strip() not in doc_ids:
            violations.append(f"Rule {rid} references unknown source_doc_id: {r['source_doc_id']}")
        if not r["source_section"].strip():
            violations.append(f"Rule {rid} is missing source_section")
        date.fromisoformat(r["effective_from"].strip())
        if r["effective_to"].strip():
            date.fromisoformat(r["effective_to"].strip())

    summary = {
        "documents": len(sources),
        "authority_levels": sorted(auth_levels),
        "scanned_image_only_pdfs": scanned_pdfs_verified,
        "rules_seeded": len(rules),
        "violations_count": len(violations),
    }
    return violations, summary


def main() -> None:
    violations, summary = validate_corpus()
    print("=== PHASE 2A CORPUS VALIDATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if violations:
        print("\n=== VIOLATIONS ===")
        for v in violations:
            print(f"  - {v}")
        sys.exit(1)

    # Seed sources + rule_registry into SQLite to verify FK integrity
    loaded = load_csv_directory(REPO_ROOT / "data")
    print("Seeded into SQLite:", json.dumps({"sources": loaded["sources"], "rule_registry": loaded["rule_registry"]}))
    print("PHASE 2A VALIDATION PASSED: 0 violations.")


if __name__ == "__main__":
    main()
