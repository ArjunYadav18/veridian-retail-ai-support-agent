"""Deterministic fast-path intent/entity parser and grounded calculation formatter.

Enables 0-LLM execution on straightforward deterministic queries (order status,
return eligibility, refund calculations, warranty checks, auth refusals,
unresolved conflicts, and unambiguous return requests) while escalating complex
or paraphrased questions to conditional LLM #1 (`llm_plan`).
"""

from __future__ import annotations

import re
from typing import Any

ORDER_ID_RE = re.compile(r"\b(O-\d{6})\b", re.IGNORECASE)
SKU_RE = re.compile(r"\b(SKU-[A-Z0-9-]+)\b", re.IGNORECASE)
ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")

WHAT_IF_CUE_RE = re.compile(r"\b(?:what\s+if|suppose|hypothetically|if\s+i\s+were|if\s+i\s+return)\b", re.IGNORECASE)
WHAT_IF_DAYS_RE = re.compile(r"(?:after|in|at)\s+(\d{1,3})\s+days?\b", re.IGNORECASE)
WHAT_IF_TIER_RE = re.compile(r"\b(?:were\s+(?:a\s+)?|as\s+(?:a\s+)?|upgrade(?:d)?\s+to\s+)(standard|gold|platinum)\b", re.IGNORECASE)

PRODUCT_KEYWORDS = [
    "headphones", "headphone", "earbuds", "earbud", "laptop", "ultrabook",
    "kettle", "power bank", "smartwatch", "watch", "kurta", "shoes",
    "jacket", "saree", "backpack", "cooker", "purifier", "bedsheet",
    "dinner set", "lamp", "serum", "spf", "hair mask", "lip kit",
    "toner", "tea", "oil", "honey", "almonds",
]

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ELECTRONICS": ("electronics", "electronic", "headphones", "earbuds", "laptop", "kettle", "smartwatch", "power bank"),
    "FASHION": ("fashion", "apparel", "clothing", "clothes", "kurta", "shoes", "jacket", "saree", "backpack"),
    "HOME": ("home", "appliance", "purifier", "cooker", "bedsheet", "dinner set", "lamp"),
    "BEAUTY": ("beauty", "cosmetic", "cosmetics", "skincare", "serum", "toner", "lip kit"),
    "GROCERY": ("grocery", "groceries", "food", "tea", "honey", "oil", "almonds"),
}

TIER_KEYWORDS = ("STANDARD", "GOLD", "PLATINUM")

REASON_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("DEFECTIVE", re.compile(r"\b(?:defective|defect|stopped\s+working|not\s+working|broken|malfunction|faulty)\b", re.IGNORECASE)),
    ("DAMAGED", re.compile(r"\b(?:damaged|cracked|shattered|torn)\b", re.IGNORECASE)),
    ("WRONG_ITEM", re.compile(r"\b(?:wrong\s+item|wrong\s+product|different\s+item)\b", re.IGNORECASE)),
    ("CHANGED_MIND", re.compile(r"\b(?:changed\s+my\s+mind|change\s+of\s+mind|no\s+longer\s+need|don'?t\s+want)\b", re.IGNORECASE)),
]


def _detect_category(text: str) -> str | None:
    low = text.lower()
    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in kws):
            return cat
    return None


def _detect_tier(text: str) -> str | None:
    upper = text.upper()
    for t in TIER_KEYWORDS:
        if re.search(rf"\b{t}\b", upper):
            return t
    return None


def _detect_reason(text: str) -> str | None:
    for reason, pat in REASON_PATTERNS:
        if pat.search(text):
            return reason
    return None


def _detect_product_query(text: str) -> str | None:
    low = text.lower()
    for kw in PRODUCT_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", low):
            return kw
    return None


def parse_intent_deterministically(question: str) -> dict[str, Any]:
    """Extract entities and classify clear queries without an LLM call.

    Sets `needs_llm_planner = True` whenever the query is paraphrased, ambiguous,
    or outside clear deterministic patterns.
    """
    q = question.strip()
    low = q.lower()

    order_m = ORDER_ID_RE.search(q)
    sku_m = SKU_RE.search(q)
    order_id = order_m.group(1).upper() if order_m else None
    sku = sku_m.group(1).upper() if sku_m else None
    product_query = _detect_product_query(q)
    category = _detect_category(q)
    tier = _detect_tier(q)
    reason = _detect_reason(q)

    # What-if extraction
    what_if_days: int | None = None
    what_if_tier: str | None = None
    what_if_reason: str | None = None
    what_if_as_of_date: str | None = None

    has_what_if = bool(WHAT_IF_CUE_RE.search(q))
    if has_what_if:
        m_days = WHAT_IF_DAYS_RE.search(q)
        if m_days:
            what_if_days = int(m_days.group(1))
        m_tier = WHAT_IF_TIER_RE.search(q)
        if m_tier:
            what_if_tier = m_tier.group(1).upper()
        if reason and re.search(r"\b(?:if\s+it\s+(?:is|were)|what\s+if\s+.*?(?:defective|damaged|wrong))", low):
            what_if_reason = reason
        m_dt = ISO_DATE_RE.search(q)
        if m_dt:
            what_if_as_of_date = m_dt.group(1)

    has_personal_cue = bool(
        order_id
        or sku
        or re.search(r"\b(?:my\s+order|my\s+orders|my\s+headphones|my\s+laptop|my\s+earbuds|my\s+kettle|my\s+purifier|my\s+tea|my\s+shoes|my\s+kurta|my\s+return|my\s+refund|my\s+warranty|i\s+bought|i\s+ordered|will\s+i\s+get|can\s+i\s+return\s+(?:my|the))\b", low)
    )

    is_return_action = bool(
        re.search(r"\b(?:raise|create|submit|initiate|file|place)\s+(?:a\s+)?return(?:\s+request)?\b", low)
        and not has_what_if
    )
    is_warranty = bool(re.search(r"\bwarrant(?:y|ies)\b", low))
    is_refund = bool(re.search(r"\b(?:refund|how\s+much\s+.*?(?:back|refund)|money\s+back)\b", low))
    is_return_elig = bool(
        re.search(
            r"\b(?:can\s+i\s+return|eligible\s+(?:for|to)\s+return|if\s+i\s+return|return\s+(?:my|the|it|order|o-\d{6}|sku-[a-z0-9-]+))\b",
            low,
        )
    )
    is_order_status = bool(re.search(r"\b(?:where\s+is\s+my\s+order|order\s+status|status\s+of\s+(?:my\s+)?order|track\s+(?:my\s+)?order|list\s+my\s+orders|show\s+my\s+orders)\b", low))
    is_procedure = bool(re.search(r"\b(?:how\s+do\s+i|how\s+to|steps\s+to|procedure\s+(?:to|for))\b", low))
    is_multi_step = bool(
        has_personal_cue
        and (
            (is_return_elig and (is_warranty or "what can i do" in low or "if not" in low or "alternative" in low))
            or (is_return_elig and is_refund)
        )
    )

    # Policy parameter detection (for general policy queries)
    target_parameter: str | None = None
    if not has_personal_cue:
        if re.search(r"\b(?:return\s+window|how\s+many\s+days\s+.*?\breturn|return\s+period|days\s+to\s+return)\b", low):
            target_parameter = "return_window_days"
        elif re.search(r"\brestocking\s+fee\b", low):
            target_parameter = "restocking_fee_pct"
        elif re.search(r"\breverse\s+(?:pickup\s+)?shipping\s+fee\b", low):
            target_parameter = "reverse_shipping_fee"
        elif re.search(r"\b(?:auto[\s-]*refund|automatic\s+(?:refund\s+)?approval|human\s+approval)\s+limit\b", low):
            target_parameter = "auto_refund_limit"
        elif re.search(r"\bfree\s+(?:standard\s+)?shipping\b", low):
            target_parameter = "free_shipping_min_order"
        elif re.search(r"\bexchange\s+(?:convenience\s+)?fee\b", low):
            target_parameter = "exchange_fee"
        elif re.search(r"\bextended\s+warranty\b", low):
            target_parameter = "warranty_extension_months"

    # Decide classification and whether LLM #1 planning is genuinely needed
    if is_multi_step:
        return {
            "question_category": "MULTI_STEP",
            "needs_personal_data": True,
            "needs_retrieval": True,
            "needs_llm_planner": False,
            "target_parameter": None,
            "category": category,
            "tier": tier,
            "order_id": order_id,
            "sku": sku,
            "product_query": product_query,
            "reason": reason,
            "what_if_days": what_if_days,
            "what_if_tier": what_if_tier,
            "what_if_reason": what_if_reason,
            "what_if_as_of_date": what_if_as_of_date,
            "search_query": "warranty claim procedure steps return policy eligibility",
        }

    if is_return_action and has_personal_cue:
        return {
            "question_category": "RETURN_ACTION",
            "needs_personal_data": True,
            "needs_retrieval": False,
            "needs_llm_planner": False,
            "target_parameter": None,
            "category": category,
            "tier": tier,
            "order_id": order_id,
            "sku": sku,
            "product_query": product_query,
            "reason": reason,
            "what_if_days": what_if_days,
            "what_if_tier": what_if_tier,
            "what_if_reason": what_if_reason,
            "what_if_as_of_date": what_if_as_of_date,
            "search_query": q,
        }

    if has_personal_cue and is_refund:
        return {
            "question_category": "REFUND",
            "needs_personal_data": True,
            "needs_retrieval": False,
            "needs_llm_planner": False,
            "target_parameter": None,
            "category": category,
            "tier": tier,
            "order_id": order_id,
            "sku": sku,
            "product_query": product_query,
            "reason": reason,
            "what_if_days": what_if_days,
            "what_if_tier": what_if_tier,
            "what_if_reason": what_if_reason,
            "what_if_as_of_date": what_if_as_of_date,
            "search_query": q,
        }

    if has_personal_cue and is_warranty and not is_procedure:
        return {
            "question_category": "WARRANTY",
            "needs_personal_data": True,
            "needs_retrieval": False,
            "needs_llm_planner": False,
            "target_parameter": None,
            "category": category,
            "tier": tier,
            "order_id": order_id,
            "sku": sku,
            "product_query": product_query,
            "reason": reason,
            "what_if_days": what_if_days,
            "what_if_tier": what_if_tier,
            "what_if_reason": what_if_reason,
            "what_if_as_of_date": what_if_as_of_date,
            "search_query": "warranty policy coverage claim procedure",
        }

    if has_personal_cue and is_return_elig:
        return {
            "question_category": "RETURN",
            "needs_personal_data": True,
            "needs_retrieval": False,
            "needs_llm_planner": False,
            "target_parameter": None,
            "category": category,
            "tier": tier,
            "order_id": order_id,
            "sku": sku,
            "product_query": product_query,
            "reason": reason,
            "what_if_days": what_if_days,
            "what_if_tier": what_if_tier,
            "what_if_reason": what_if_reason,
            "what_if_as_of_date": what_if_as_of_date,
            "search_query": q,
        }

    if is_order_status and (has_personal_cue or order_id):
        return {
            "question_category": "ORDER",
            "needs_personal_data": True,
            "needs_retrieval": False,
            "needs_llm_planner": False,
            "target_parameter": None,
            "category": category,
            "tier": tier,
            "order_id": order_id,
            "sku": sku,
            "product_query": product_query,
            "reason": reason,
            "what_if_days": what_if_days,
            "what_if_tier": what_if_tier,
            "what_if_reason": what_if_reason,
            "what_if_as_of_date": what_if_as_of_date,
            "search_query": q,
        }

    if is_procedure:
        return {
            "question_category": "PROCEDURE",
            "needs_personal_data": False,
            "needs_retrieval": True,
            "needs_llm_planner": False,
            "target_parameter": None,
            "category": category,
            "tier": tier,
            "order_id": None,
            "sku": None,
            "product_query": None,
            "reason": None,
            "what_if_days": None,
            "what_if_tier": None,
            "what_if_reason": None,
            "what_if_as_of_date": None,
            "search_query": q,
        }

    if target_parameter is not None:
        return {
            "question_category": "POLICY",
            "needs_personal_data": False,
            "needs_retrieval": True,
            "needs_llm_planner": False,
            "target_parameter": target_parameter,
            "category": category,
            "tier": tier,
            "order_id": None,
            "sku": None,
            "product_query": None,
            "reason": None,
            "what_if_days": None,
            "what_if_tier": None,
            "what_if_reason": None,
            "what_if_as_of_date": None,
            "search_query": q,
        }

    # Ambiguous, paraphrased (e.g. "send back my gadget"), or open-ended -> invoke conditional LLM #1
    return {
        "question_category": "POLICY",
        "needs_personal_data": has_personal_cue,
        "needs_retrieval": True,
        "needs_llm_planner": True,
        "target_parameter": None,
        "category": category,
        "tier": tier,
        "order_id": order_id,
        "sku": sku,
        "product_query": product_query,
        "reason": reason,
        "what_if_days": what_if_days,
        "what_if_tier": what_if_tier,
        "what_if_reason": what_if_reason,
        "what_if_as_of_date": what_if_as_of_date,
        "search_query": q,
    }


def format_deterministic_tool_answer(
    question_category: str,
    tool_outputs: dict[str, Any],
    upcoming_changes: list[dict[str, Any]],
) -> tuple[str, str]:
    """Render an exact, zero-hallucination answer & explanation directly from tool outputs."""
    upcoming_suffix = ""
    if upcoming_changes:
        u = upcoming_changes[0]
        upcoming_suffix = (
            f" Note: an upcoming change ({u['doc_id']} Section {u['section']}, effective "
            f"{u['effective_from']}) will update {u['parameter']} to {u['value']}."
        )

    if question_category == "ORDER" and "lookup_orders" in tool_outputs:
        items = tool_outputs["lookup_orders"].get("items", [])
        if not items:
            return (
                "No matching orders were found in your account.",
                "Queried orders scoped strictly to your authenticated customer ID.",
            )
        first = items[0]
        deliv = f", delivered on {first['delivered_on']}" if first.get("delivered_on") else ", not yet delivered"
        ans = (
            f"Order {first['order_id']} ({first['product_name']}, qty {first['qty']}) is currently "
            f"{first['status']} (placed on {first['order_date']}{deliv})."
        )
        expl = f"Retrieved deterministically from SQLite for authenticated order {first['order_id']}."
        return ans, expl

    if "raise_return_request" in tool_outputs:
        ret = tool_outputs["raise_return_request"]
        if ret.get("created"):
            appr_note = (
                f" Because the refund ({ret['refund_amount']:.2f} INR) exceeds the automatic approval "
                f"limit ({ret['auto_refund_limit']:.2f} INR), it requires human supervisor approval."
                if ret.get("approval_required")
                else ""
            )
            ans = (
                f"Return request {ret['return_id']} has been created for order {ret['order_id']} "
                f"({ret['sku']}). Status: {ret['return_status']}. Estimated refund: "
                f"{ret['refund_amount']:.2f} INR.{appr_note}"
            )
            expl = (
                f"Verified eligibility and calculated refund deterministically before recording "
                f"{ret['return_id']}."
            )
            return ans, expl
        if ret.get("idempotent_replay"):
            ans = (
                f"A return request ({ret['return_id']}) already exists for order {ret['order_id']} "
                f"({ret['sku']}) with status {ret['return_status']} and refund {ret['refund_amount']:.2f} INR. "
                "No duplicate return was created."
            )
            expl = f"Idempotent replay returned existing return record {ret['return_id']}."
            return ans, expl
        # Ineligible mutation rejected
        ans = (
            f"Cannot create a return request for order {ret.get('details', {}).get('order_id', '')}: "
            f"item is INELIGIBLE ({ret.get('reason_code')})."
        )
        expl = f"Eligibility recheck failed with reason_code={ret.get('reason_code')}."
        return ans, expl

    if "check_return_eligibility" in tool_outputs and "calculate_refund" in tool_outputs:
        elig = tool_outputs["check_return_eligibility"]
        ref = tool_outputs["calculate_refund"]
        if elig.get("result") == "ELIGIBLE":
            appr_note = (
                f" Human supervisor approval is required because the refund exceeds the "
                f"{ref['auto_refund_limit']:.2f} INR automatic limit."
                if ref.get("requires_human_approval")
                else ""
            )
            ans = (
                f"Yes, you can return {elig['product_name']} from order {elig['order_id']}. "
                f"Your calculated refund is {ref['refund_amount']:.2f} INR "
                f"(net paid {ref['gross_amount']:.2f} - restocking fee {ref['restocking_fee']:.2f} "
                f"- reverse shipping {ref['reverse_shipping_fee']:.2f}).{appr_note}{upcoming_suffix}"
            )
            expl = (
                f"Delivered {elig['days_since_delivery']} days ago; the active {elig['category']} "
                f"return window is {elig['window_days']} days. "
                f"Refund = {ref['gross_amount']:.2f} (net paid) - {ref['restocking_fee']:.2f} "
                f"({ref['restocking_fee_pct']:.0f}% restocking) - {ref['reverse_shipping_fee']:.2f} "
                f"(reverse shipping) = {ref['refund_amount']:.2f} INR."
            )
            return ans, expl
        # Refund requested on an ineligible item: state both clearly
        ans = (
            f"No, {elig['product_name']} from order {elig['order_id']} is not eligible for return "
            f"({elig['reason_code']}). If it were eligible under the current fee schedule, the "
            f"calculated refund would be {ref['refund_amount']:.2f} INR.{upcoming_suffix}"
        )
        expl = (
            f"Eligibility check returned INELIGIBLE ({elig['reason_code']}). "
            f"Breakdown on net paid {ref['gross_amount']:.2f} INR: restocking {ref['restocking_fee']:.2f} INR, "
            f"reverse shipping {ref['reverse_shipping_fee']:.2f} INR, net refund {ref['refund_amount']:.2f} INR."
        )
        return ans, expl

    if "check_return_eligibility" in tool_outputs and "check_warranty" not in tool_outputs:
        elig = tool_outputs["check_return_eligibility"]
        if elig.get("result") == "ELIGIBLE":
            ans = (
                f"Yes, {elig['product_name']} from order {elig['order_id']} is eligible for return "
                f"({elig['days_since_delivery']} of {elig['window_days']} days since delivery).{upcoming_suffix}"
            )
            expl = f"Deterministic check: {elig['days_since_delivery']} <= {elig['window_days']} days."
            return ans, expl
        reason_code = elig.get("reason_code", "INELIGIBLE")
        detail = ""
        if reason_code == "OUTSIDE_RETURN_WINDOW":
            detail = f" It was delivered {elig['days_since_delivery']} days ago, exceeding the {elig['window_days']}-day {elig['category']} return window."
        elif reason_code == "NON_RETURNABLE_CATEGORY":
            detail = f" {elig['category']} items are non-returnable after delivery."
        elif reason_code == "ORDER_NOT_DELIVERED":
            detail = f" The order status is {elig.get('order_status')} and it has not been delivered yet."
        elif reason_code == "RETURN_ALREADY_EXISTS":
            detail = f" Return {elig.get('existing_return_id')} ({elig.get('existing_return_status')}) already exists for this item."
        ans = f"No, {elig['product_name']} from order {elig['order_id']} is not eligible for return.{detail}{upcoming_suffix}"
        expl = f"Deterministic eligibility check returned INELIGIBLE ({reason_code})."
        return ans, expl

    if "calculate_refund" in tool_outputs:
        ref = tool_outputs["calculate_refund"]
        appr_note = (
            f" Human approval is required (exceeds {ref['auto_refund_limit']:.2f} INR limit)."
            if ref.get("requires_human_approval")
            else ""
        )
        ans = (
            f"Your calculated refund for {ref['product_name']} (order {ref['order_id']}) is "
            f"{ref['refund_amount']:.2f} INR.{appr_note}"
        )
        expl = (
            f"Calculated on net paid price {ref['gross_amount']:.2f} INR (list price {ref['list_unit_price']:.2f} INR): "
            f"{ref['gross_amount']:.2f} - {ref['restocking_fee']:.2f} ({ref['restocking_fee_pct']:.0f}% restocking) "
            f"- {ref['reverse_shipping_fee']:.2f} (reverse shipping) = {ref['refund_amount']:.2f} INR."
        )
        return ans, expl

    if "check_warranty" in tool_outputs and "check_return_eligibility" not in tool_outputs:
        war = tool_outputs["check_warranty"]
        st = war.get("warranty_status")
        if st == "UNDER_WARRANTY":
            ans = (
                f"Yes, {war['product_name']} (order {war['order_id']}) is under warranty until "
                f"{war['expiry_date']} ({war['days_remaining']} days remaining; total {war['total_warranty_months']} months)."
            )
            expl = (
                f"Delivered on {war['delivered_on']}; base warranty {war['base_warranty_months']} months "
                f"+ tier extension {war['extension_months']} months = {war['total_warranty_months']} months."
            )
            return ans, expl
        if st == "EXPIRED":
            ans = (
                f"No, the warranty for {war['product_name']} (order {war['order_id']}) expired on "
                f"{war['expiry_date']} ({war['days_expired']} days ago)."
            )
            expl = f"Delivered on {war['delivered_on']}; {war['total_warranty_months']}-month warranty ended {war['expiry_date']}."
            return ans, expl
        if st == "NO_WARRANTY":
            ans = f"{war['product_name']} (order {war['order_id']}) carries no warranty (0 months)."
            expl = "Product SKU has warranty_months = 0 in the catalogue."
            return ans, expl
        ans = f"Warranty cannot be activated yet because order {war['order_id']} has status {war.get('order_status')}."
        expl = "Warranty commences on delivered_on."
        return ans, expl

    return (
        "Calculation completed using authorised order and rule records.",
        "Deterministic tool execution completed.",
    )
