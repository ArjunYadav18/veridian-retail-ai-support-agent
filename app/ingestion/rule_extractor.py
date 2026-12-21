"""Strict automatic rule extraction and 7-point validation for live document ingestion.

Design contract (Correction #4):
- Automatic rule extraction runs ONLY for authority_level in {1, 2, 3}.
- Every extracted candidate must pass strict validation before entering rule_registry:
    1. Authority level in {1, 2, 3}
    2. Valid ISO effective_from / effective_to matching document metadata
    3. Canonical whitelisted parameter & operator
    4. Domain-bounded typed value
    5. Valid scope_categories & scope_tiers
    6. Source clause grounding (source_section exists in document chunks AND extracted
       value token literally appears in that clause's text)
    7. Unambiguous extraction (not flagged uncertain; no contradictory values in same clause)
- Uncertain or invalid candidates are NEVER silently activated; they are stored in
  `pending_rule_candidates` with explicit validation errors.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from app.ingestion.chunker import DocumentChunk

ALLOWED_CATEGORIES = {"ALL", "ELECTRONICS", "FASHION", "HOME", "BEAUTY", "GROCERY"}
ALLOWED_TIERS = {"ALL", "STANDARD", "GOLD", "PLATINUM"}
ALLOWED_OPERATORS = {"<=", "=", ">=", "<", ">", "between", "in"}

# Canonical parameter specifications: (value_type, min_val, max_val, allowed_operators)
PARAMETER_SPECS: dict[str, tuple[str, float | None, float | None, set[str]]] = {
    "return_window_days": ("int", 0, 365, {"<=", "="}),
    "restocking_fee_pct": ("float", 0.0, 100.0, {"=", "<="}),
    "reverse_shipping_fee": ("float", 0.0, 5000.0, {"=", "<="}),
    "auto_refund_limit": ("float", 1.0, 1_000_000.0, {"<=", "="}),
    "non_returnable": ("bool", None, None, {"="}),
    "warranty_extension_months": ("int", 0, 120, {"="}),
    "free_shipping_min_order": ("float", 0.0, 100_000.0, {">=", "="}),
    "exchange_fee": ("float", 0.0, 10_000.0, {"=", "<="}),
    "fee_waiver_reasons": ("enum_list", None, None, {"in", "="}),
}


@dataclass
class RuleCandidate:
    """Candidate structured rule extracted from a document or submitted via API."""

    rule_id: str
    description: str
    parameter: str
    operator: str
    value: str
    scope_categories: str
    scope_tiers: str
    effective_from: str
    effective_to: str
    source_doc_id: str
    source_section: str
    uncertain: bool = False
    extraction_notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "description": self.description,
            "parameter": self.parameter,
            "operator": self.operator,
            "value": self.value,
            "scope_categories": self.scope_categories,
            "scope_tiers": self.scope_tiers,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "source_doc_id": self.source_doc_id,
            "source_section": self.source_section,
            "uncertain": self.uncertain,
            "extraction_notes": self.extraction_notes,
        }


@dataclass
class ValidationResult:
    """Outcome of strict 7-point rule validation."""

    valid: bool
    errors: list[str] = field(default_factory=list)


# Explicit structured syntax regexes and clear natural-language circular patterns
EXPLICIT_PARAM_RE = re.compile(
    r"\b(return_window_days|restocking_fee_pct|reverse_shipping_fee|auto_refund_limit|"
    r"non_returnable|warranty_extension_months|free_shipping_min_order|exchange_fee)\s*"
    r"(<=|>=|=|<|>)\s*(true|false|\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)

# Natural-language return window pattern (e.g., "shortened from 10 days to 5 calendar days", "return window ... is 5 days")
NL_RETURN_WINDOW_CHANGE_RE = re.compile(
    r"return\s+window[^.\n]{0,120}?(?:shortened|reduced|extended|changed|updated|revised)[^.\n]{0,60}?\bto\s+(\d{1,3})\s*(?:calendar\s+)?days",
    re.IGNORECASE,
)
NL_RETURN_WINDOW_STATIC_RE = re.compile(
    r"return\s+window[^.\n]{0,80}?(?:is|of|shall\s+be|:)\s*(\d{1,3})\s*(?:calendar\s+)?days",
    re.IGNORECASE,
)
NL_RESTOCK_RE = re.compile(
    r"restocking\s+fee[^.\n]{0,80}?(?:to|is|of|at|:)\s*(\d{1,2}(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
NL_REV_SHIP_RE = re.compile(
    r"reverse\s+(?:pickup\s+)?shipping\s+fee[^.\n]{0,80}?(?:to|is|of|at|:)\s*(?:INR|Rs\.?|₹)?\s*(\d{1,4}(?:\.\d+)?)\s*(?:INR|rupees)?",
    re.IGNORECASE,
)
NL_AUTO_LIMIT_RE = re.compile(
    r"(?:auto[\s_-]*refund\s+limit|automatic\s+(?:refund\s+)?approval\s+limit)[^.\n]{0,80}?(?:to|is|of|up\s+to|<=|=)\s*(?:INR|Rs\.?|₹)?\s*(\d{3,7}(?:\.\d+)?)",
    re.IGNORECASE,
)
NL_EXCHANGE_FEE_RE = re.compile(
    r"exchange\s+(?:convenience\s+)?fee[^.\n]{0,80}?(?:to|is|of|at|:)\s*(?:INR|Rs\.?|₹)?\s*(\d{1,5}(?:\.\d+)?)",
    re.IGNORECASE,
)


def _detect_scopes_in_text(text: str, default_cats: str, default_tiers: str) -> tuple[str, str]:
    upper = text.upper()
    cats = [c for c in ("ELECTRONICS", "FASHION", "HOME", "BEAUTY", "GROCERY") if re.search(rf"\b{c}\b", upper)]
    tiers = [t for t in ("STANDARD", "GOLD", "PLATINUM") if re.search(rf"\b{t}\b", upper)]
    scope_cats = ";".join(cats) if cats else default_cats
    scope_tiers = ";".join(tiers) if tiers else default_tiers
    return scope_cats, scope_tiers


def extract_rule_candidates(
    chunks: list[DocumentChunk],
    source_meta: dict[str, Any],
) -> list[RuleCandidate]:
    """Deterministically extract candidate rules from section chunks of a document.

    Note: Does NOT filter out invalid/uncertain candidates — returns them so
    `validate_rule_candidate` can either activate them or quarantine them into
    `pending_rule_candidates` with full auditability.
    """
    doc_id = str(source_meta["doc_id"])
    eff_from = str(source_meta["effective_from"])
    eff_to = str(source_meta.get("effective_to") or "")
    default_cats = str(source_meta.get("scope_categories") or "ALL")
    default_tiers = str(source_meta.get("scope_tiers") or "ALL")

    candidates: list[RuleCandidate] = []
    seen_keys: set[tuple[str, str, str, str, str]] = set()
    seq = 0

    def _add_candidate(
        param: str,
        op: str,
        val: str,
        section: str,
        cats: str,
        tiers: str,
        desc: str,
        uncertain: bool = False,
        notes: str = "",
    ) -> None:
        nonlocal seq
        norm_val = val.lower() if val.lower() in ("true", "false") else val
        key = (param, section, cats, tiers, norm_val)
        if key in seen_keys:
            return
        seen_keys.add(key)
        seq += 1
        safe_param = param.upper()[:8]
        candidates.append(
            RuleCandidate(
                rule_id=f"AUTO-{doc_id}-{safe_param}-{seq:02d}",
                description=desc,
                parameter=param,
                operator=op,
                value=norm_val,
                scope_categories=cats,
                scope_tiers=tiers,
                effective_from=eff_from,
                effective_to=eff_to,
                source_doc_id=doc_id,
                source_section=section,
                uncertain=uncertain,
                extraction_notes=notes,
            )
        )

    for chunk in chunks:
        if chunk.chunk_type != "text":
            continue
        text = chunk.text
        sec = chunk.section
        cats, tiers = _detect_scopes_in_text(text, default_cats, default_tiers)

        # 1. Explicit structured parameter syntax (highest clarity)
        explicit_matches = list(EXPLICIT_PARAM_RE.finditer(text))
        for m in explicit_matches:
            param = m.group(1).lower()
            op = m.group(2)
            val = m.group(3)
            _add_candidate(
                param=param,
                op=op,
                val=val,
                section=sec,
                cats=cats,
                tiers=tiers,
                desc=f"Auto-extracted {param} {op} {val} from {doc_id} Section {sec}",
                uncertain=False,
                notes="Matched explicit rule parameter syntax",
            )

        # 2. Natural-language circular phrasing (only if explicit syntax did not already capture that param)
        captured_params_in_chunk = {m.group(1).lower() for m in explicit_matches}

        if "return_window_days" not in captured_params_in_chunk:
            m_chg = NL_RETURN_WINDOW_CHANGE_RE.search(text)
            m_stat = NL_RETURN_WINDOW_STATIC_RE.search(text)
            match = m_chg or m_stat
            if match:
                # Detect ambiguity if multiple distinct day numbers appear in the same clause
                all_vals = {
                    x.group(1)
                    for x in list(NL_RETURN_WINDOW_CHANGE_RE.finditer(text))
                    + list(NL_RETURN_WINDOW_STATIC_RE.finditer(text))
                }
                is_uncertain = len(all_vals) > 1
                _add_candidate(
                    param="return_window_days",
                    op="<=",
                    val=match.group(1),
                    section=sec,
                    cats=cats,
                    tiers=tiers,
                    desc=f"Auto-extracted return_window_days <= {match.group(1)} from {doc_id} Section {sec}",
                    uncertain=is_uncertain,
                    notes="Ambiguous multiple day values in same clause" if is_uncertain else "Matched natural-language return window phrase",
                )

        if "restocking_fee_pct" not in captured_params_in_chunk:
            m_rs = NL_RESTOCK_RE.search(text)
            if m_rs:
                all_vals = {x.group(1) for x in NL_RESTOCK_RE.finditer(text)}
                _add_candidate(
                    param="restocking_fee_pct",
                    op="=",
                    val=m_rs.group(1),
                    section=sec,
                    cats=cats,
                    tiers=tiers,
                    desc=f"Auto-extracted restocking_fee_pct = {m_rs.group(1)} from {doc_id} Section {sec}",
                    uncertain=len(all_vals) > 1,
                    notes="Matched natural-language restocking fee phrase",
                )

        if "reverse_shipping_fee" not in captured_params_in_chunk:
            m_ship = NL_REV_SHIP_RE.search(text)
            if m_ship:
                all_vals = {x.group(1) for x in NL_REV_SHIP_RE.finditer(text)}
                _add_candidate(
                    param="reverse_shipping_fee",
                    op="=",
                    val=m_ship.group(1),
                    section=sec,
                    cats=cats,
                    tiers=tiers,
                    desc=f"Auto-extracted reverse_shipping_fee = {m_ship.group(1)} from {doc_id} Section {sec}",
                    uncertain=len(all_vals) > 1,
                    notes="Matched natural-language reverse shipping fee phrase",
                )

        if "auto_refund_limit" not in captured_params_in_chunk:
            m_lim = NL_AUTO_LIMIT_RE.search(text)
            if m_lim:
                all_vals = {x.group(1) for x in NL_AUTO_LIMIT_RE.finditer(text)}
                _add_candidate(
                    param="auto_refund_limit",
                    op="<=",
                    val=m_lim.group(1),
                    section=sec,
                    cats=cats,
                    tiers=tiers,
                    desc=f"Auto-extracted auto_refund_limit <= {m_lim.group(1)} from {doc_id} Section {sec}",
                    uncertain=len(all_vals) > 1,
                    notes="Matched natural-language auto refund limit phrase",
                )

        if "exchange_fee" not in captured_params_in_chunk:
            m_ex = NL_EXCHANGE_FEE_RE.search(text)
            if m_ex:
                all_vals = {x.group(1) for x in NL_EXCHANGE_FEE_RE.finditer(text)}
                _add_candidate(
                    param="exchange_fee",
                    op="=",
                    val=m_ex.group(1),
                    section=sec,
                    cats=cats,
                    tiers=tiers,
                    desc=f"Auto-extracted exchange_fee = {m_ex.group(1)} from {doc_id} Section {sec}",
                    uncertain=len(all_vals) > 1,
                    notes="Matched natural-language exchange fee phrase",
                )

    return candidates


def validate_rule_candidate(
    candidate: RuleCandidate,
    source_meta: dict[str, Any],
    chunks: list[DocumentChunk],
    require_clause_grounding: bool = True,
) -> ValidationResult:
    """Enforce all 7 strict validation checks before activating any rule in rule_registry."""
    errors: list[str] = []

    # 1. Authority check (only authority levels 1, 2, 3 may auto-activate rules)
    auth_level = int(source_meta.get("authority_level", 5))
    if auth_level not in (1, 2, 3):
        errors.append(
            f"Authority level {auth_level} is not eligible for automatic rule activation (must be 1, 2, or 3)."
        )

    # 2. Source document ID & effective dates check
    if candidate.source_doc_id != str(source_meta["doc_id"]):
        errors.append(
            f"source_doc_id ({candidate.source_doc_id}) does not match ingested doc_id ({source_meta['doc_id']})."
        )
    try:
        eff_from = date.fromisoformat(candidate.effective_from)
        doc_eff_from = date.fromisoformat(str(source_meta["effective_from"]))
        if eff_from != doc_eff_from:
            errors.append(
                f"Rule effective_from ({candidate.effective_from}) does not match document effective_from ({source_meta['effective_from']})."
            )
    except ValueError:
        errors.append(f"Invalid ISO effective_from date: {candidate.effective_from!r}")
        eff_from = None

    if candidate.effective_to:
        try:
            eff_to = date.fromisoformat(candidate.effective_to)
            if eff_from and eff_to < eff_from:
                errors.append("effective_to precedes effective_from.")
        except ValueError:
            errors.append(f"Invalid ISO effective_to date: {candidate.effective_to!r}")

    # 3. Canonical parameter & operator whitelist check
    if candidate.parameter not in PARAMETER_SPECS:
        errors.append(f"Unsupported rule parameter: {candidate.parameter!r}")
    else:
        val_type, min_v, max_v, allowed_ops = PARAMETER_SPECS[candidate.parameter]
        if candidate.operator not in allowed_ops:
            errors.append(
                f"Operator {candidate.operator!r} is not valid for parameter {candidate.parameter!r} (expected {sorted(allowed_ops)})."
            )
        # 4. Value type & domain bounds check
        if val_type == "int":
            try:
                num = int(candidate.value)
                if (min_v is not None and num < min_v) or (max_v is not None and num > max_v):
                    errors.append(f"Value {num} out of allowed bounds [{min_v}, {max_v}] for {candidate.parameter}.")
            except ValueError:
                errors.append(f"Expected integer value for {candidate.parameter}, got {candidate.value!r}.")
        elif val_type == "float":
            try:
                num_f = float(candidate.value)
                if (min_v is not None and num_f < min_v) or (max_v is not None and num_f > max_v):
                    errors.append(f"Value {num_f} out of allowed bounds [{min_v}, {max_v}] for {candidate.parameter}.")
            except ValueError:
                errors.append(f"Expected numeric value for {candidate.parameter}, got {candidate.value!r}.")
        elif val_type == "bool":
            if candidate.value.lower() not in ("true", "false"):
                errors.append(f"Expected boolean ('true'/'false') for {candidate.parameter}, got {candidate.value!r}.")
        elif val_type == "enum_list":
            tokens = [t.strip().upper() for t in candidate.value.split(";") if t.strip()]
            valid_reasons = {"DEFECTIVE", "DAMAGED", "WRONG_ITEM", "CHANGED_MIND"}
            if not tokens or any(t not in valid_reasons for t in tokens):
                errors.append(f"Invalid reason tokens for {candidate.parameter}: {candidate.value!r}.")

    # 5. Scope validation
    cat_tokens = [c.strip().upper() for c in candidate.scope_categories.split(";") if c.strip()]
    tier_tokens = [t.strip().upper() for t in candidate.scope_tiers.split(";") if t.strip()]
    if not cat_tokens or any(c not in ALLOWED_CATEGORIES for c in cat_tokens):
        errors.append(f"Invalid scope_categories: {candidate.scope_categories!r}")
    if not tier_tokens or any(t not in ALLOWED_TIERS for t in tier_tokens):
        errors.append(f"Invalid scope_tiers: {candidate.scope_tiers!r}")

    # 6. Source clause grounding check
    if not candidate.source_section or not candidate.source_section.strip():
        errors.append("Missing source_section.")
    elif require_clause_grounding:
        matching_chunks = [c for c in chunks if c.section == candidate.source_section]
        if not matching_chunks:
            errors.append(
                f"Source section {candidate.source_section!r} was not found in extracted chunks of {candidate.source_doc_id}."
            )
        else:
            combined_clause_text = " ".join(c.text for c in matching_chunks).lower()
            val_token = candidate.value.lower()
            if val_token == "true":
                grounded = "non-returnable" in combined_clause_text or "true" in combined_clause_text
            elif val_token == "false":
                grounded = "false" in combined_clause_text or "returnable" in combined_clause_text
            else:
                # Literal token boundary match (e.g. "7" must appear as standalone number, not inside "17")
                grounded = bool(re.search(rf"(?<!\d){re.escape(val_token)}(?!\d)", combined_clause_text))
            if not grounded:
                errors.append(
                    f"Extracted value {candidate.value!r} is not literally grounded in {candidate.source_doc_id} Section {candidate.source_section}."
                )

    # 7. Uncertainty check (never silently activate uncertain extractions)
    if candidate.uncertain:
        errors.append(
            f"Extraction flagged uncertain ({candidate.extraction_notes or 'ambiguous clause'}); requires manual review."
        )

    return ValidationResult(valid=len(errors) == 0, errors=errors)


def partition_and_validate_candidates(
    candidates: list[RuleCandidate],
    source_meta: dict[str, Any],
    chunks: list[DocumentChunk],
) -> tuple[list[RuleCandidate], list[tuple[RuleCandidate, list[str]]]]:
    """Split candidates into (valid_for_activation, rejected_for_pending_review).

    Also checks for cross-candidate contradiction within the same document & scope.
    """
    # Detect contradictory extracted values for the same (parameter, scope_categories, scope_tiers)
    grouped_values: dict[tuple[str, str, str], set[str]] = {}
    for c in candidates:
        key = (c.parameter, c.scope_categories, c.scope_tiers)
        grouped_values.setdefault(key, set()).add(c.value)

    valid_list: list[RuleCandidate] = []
    rejected_list: list[tuple[RuleCandidate, list[str]]] = []

    for c in candidates:
        res = validate_rule_candidate(c, source_meta, chunks, require_clause_grounding=True)
        key = (c.parameter, c.scope_categories, c.scope_tiers)
        errors = list(res.errors)
        if len(grouped_values.get(key, set())) > 1:
            errors.append(
                f"Contradictory values {sorted(grouped_values[key])} extracted within same document for {key}."
            )
        if errors:
            rejected_list.append((c, errors))
        else:
            valid_list.append(c)

    return valid_list, rejected_list


def format_validation_errors(errors: list[str]) -> str:
    return json.dumps(errors)
