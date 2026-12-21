"""Minimal professional Streamlit UI for Veridian Retail India Support Agent.

Communicates strictly with the FastAPI backend over HTTP (never accesses SQLite
or ChromaDB directly, preserving clean API/backend separation).
"""

from __future__ import annotations

import json
import os
from datetime import date

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

SYNTHETIC_CUSTOMER_PRESETS = {
    "None (Unauthenticated / General Policy)": "",
    "C1001 — Aarav Kulkarni (STANDARD, Last-Day Window O-100001)": "C1001",
    "C1002 — Meera Nair (STANDARD, 1-Day Past Window O-100002)": "C1002",
    "C1003 — Rohan Deshmukh (GOLD, >10k Approval Limit O-100003)": "C1003",
    "C1004 — Ananya Iyer (STANDARD, Grocery Non-Returnable O-100004)": "C1004",
    "C1005 — Vikramaditya Joshi (STANDARD, Shipped O-100005)": "C1005",
    "C1007 — Kabir Malhotra (PLATINUM, Existing Return O-100007)": "C1007",
    "C1008 — Divya Menon (GOLD, 2 Orders Same Headphones)": "C1008",
    "C1009 — Siddharth Rao (STANDARD, 41d Return / Valid Warranty O-100010)": "C1009",
    "C1010 — Neha Chatterjee (STANDARD, Expired Warranty O-100011)": "C1010",
    "C1011 — Arjun Banerjee (STANDARD, Coupon Discount O-100012)": "C1011",
    "C1012 — Kavita Sharma (STANDARD, Injected Delivery Note O-100013)": "C1012",
    "Custom Customer ID (e.g. Judge C9001)...": "__CUSTOM__",
}

ANSWER_TYPE_COLORS = {
    "retrieved_fact": "#1f6feb",
    "calculated": "#1a7f37",
    "not_found": "#6e7781",
    "clarification_needed": "#bf8700",
    "refused": "#cf222e",
    "conflict_flagged": "#d45500",
}

st.set_page_config(
    page_title="Veridian Retail India — AI Support Agent",
    page_icon="🛡️",
    layout="wide",
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def _badge_html(answer_type: str) -> str:
    color = ANSWER_TYPE_COLORS.get(answer_type, "#57606a")
    return (
        f'<span style="background-color:{color};color:white;padding:3px 9px;'
        f'border-radius:12px;font-size:0.8rem;font-weight:600;">{answer_type}</span>'
    )


def _fetch_health() -> dict:
    try:
        r = httpx.get(f"{API_BASE_URL}/health", timeout=4.0)
        return r.json()
    except Exception as exc:
        return {"status": "unreachable", "error": str(exc)}


# ------------------------------------------------------------------
# Sidebar: Identity, as_of_date, Admin Key, Live Health
# ------------------------------------------------------------------
with st.sidebar:
    st.title("Veridian Retail India")
    st.caption("Grounded, Deterministic Customer Support")

    health = _fetch_health()
    if health.get("status") == "ok":
        st.success(f"API Healthy ({health.get('llm', {}).get('model', 'ready')})")
    else:
        st.warning(f"API Status: {health.get('status', 'unknown')}")

    st.divider()
    st.subheader("Request Context")
    preset_label = st.selectbox(
        "Authenticated Customer (X-Customer-Id)",
        options=list(SYNTHETIC_CUSTOMER_PRESETS.keys()),
        index=1,
    )
    selected_cid = SYNTHETIC_CUSTOMER_PRESETS[preset_label]
    if selected_cid == "__CUSTOM__":
        customer_id = st.text_input("Enter Customer ID", value="C9001").strip()
    else:
        customer_id = selected_cid

    as_of_dt = st.date_input("Evaluation Date (as_of_date)", value=date(2026, 12, 21))
    as_of_str = as_of_dt.isoformat()

    admin_key = st.text_input(
        "Admin Key (optional, for Audit/Ingest)",
        value="",
        type="password",
        placeholder="veridian-admin-dev-key",
    ).strip()

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------
# Main Tabs: Chat | Source Register | Admin Live Ingestion | Audit Lookup
# ------------------------------------------------------------------
tab_chat, tab_sources, tab_ingest, tab_audit = st.tabs(
    ["Support Chat", "Source Register", "Live Document Ingest (Admin)", "Audit Inspector"]
)

with tab_chat:
    st.markdown("### Customer Support Assistant")
    st.caption(
        f"Active Header: `X-Customer-Id: {customer_id or 'None'}` | `as_of_date: {as_of_str}`"
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.write(msg["content"])
            else:
                data = msg["payload"]
                st.markdown(
                    f"{_badge_html(data['answer_type'])} &nbsp; "
                    f"<code>trace_id: {data['trace_id']}</code> &nbsp; "
                    f"<code>as_of_date: {data['as_of_date']}</code>",
                    unsafe_allow_html=True,
                )
                st.markdown(data["answer"])
                if data.get("explanation"):
                    st.caption(f"Explanation: {data['explanation']}")

                if data.get("conflicts_detected"):
                    st.warning(
                        "Policy conflict detected / resolved under Annex A — inspect details below."
                    )
                if "upcoming change" in data["answer"].lower():
                    st.info(
                        "Upcoming policy circular detected (not yet effective on as_of_date; mentioned for awareness only)."
                    )
                if data.get("assumptions"):
                    st.info("Assumptions: " + " | ".join(data["assumptions"]))

                col1, col2 = st.columns(2)
                with col1:
                    with st.expander(f"Citations ({len(data.get('citations', []))})"):
                        if data.get("citations"):
                            st.dataframe(data["citations"], use_container_width=True, hide_index=True)
                        else:
                            st.write("No citations.")
                with col2:
                    with st.expander(f"Tools & Applied Rules ({len(data.get('tools_invoked', []))})"):
                        if data.get("tools_invoked"):
                            st.json(data["tools_invoked"])
                        if data.get("applied_rules"):
                            st.markdown("**Applied Rules (`rule_registry`)**")
                            st.dataframe(data["applied_rules"], use_container_width=True, hide_index=True)
                        if data.get("conflicts_detected"):
                            st.markdown("**Conflicts Detected**")
                            st.json(data["conflicts_detected"])

    prompt = st.chat_input("Ask about return policies, order status, refund calculation, warranty, or what-if scenarios...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        headers: dict[str, str] = {}
        if customer_id:
            headers["X-Customer-Id"] = customer_id
        if admin_key:
            headers["X-Admin-Key"] = admin_key

        try:
            resp = httpx.post(
                f"{API_BASE_URL}/ask",
                json={"question": prompt, "as_of_date": as_of_str},
                headers=headers,
                timeout=60.0,
            )
            if resp.status_code == 200:
                st.session_state.messages.append({"role": "assistant", "payload": resp.json()})
            else:
                st.error(f"API error {resp.status_code}: {resp.text}")
        except Exception as exc:
            st.error(f"Could not reach API at {API_BASE_URL}: {exc}")
        st.rerun()

with tab_sources:
    st.markdown("### Authoritative Source Register (`GET /sources`)")
    if st.button("Refresh Sources"):
        st.rerun()
    try:
        r = httpx.get(f"{API_BASE_URL}/sources", timeout=10.0)
        if r.status_code == 200:
            payload = r.json()
            st.caption(f"Total registered documents: **{payload['count']}**")
            st.dataframe(payload["sources"], use_container_width=True, hide_index=True)
        else:
            st.error(f"Failed to load sources: {r.status_code} {r.text}")
    except Exception as exc:
        st.error(f"Could not reach API: {exc}")

with tab_ingest:
    st.markdown("### Live Document Ingestion (`POST /ingest`)")
    st.caption(
        "Upload a PDF (digital or scanned), DOCX, Markdown, TXT, or image with Annex B metadata. "
        "Available immediately on the next query with no restart."
    )
    with st.form("ingest_form"):
        uploaded = st.file_uploader(
            "Policy / Circular File",
            type=["pdf", "docx", "md", "txt", "png", "jpg", "jpeg"],
        )
        c1, c2, c3 = st.columns(3)
        doc_id = c1.text_input("doc_id *", value="CIRC-2026-LIVE")
        title = c2.text_input("title *", value="Live Head Office Circular")
        issuer = c3.text_input("issuer *", value="Head Office Operations")

        c4, c5, c6 = st.columns(3)
        authority_level = c4.selectbox("authority_level *", [1, 2, 3, 4, 5], index=1)
        doc_type = c5.selectbox(
            "doc_type *",
            ["circular", "regulation", "notice", "faq", "handbook", "unofficial"],
            index=0,
        )
        version = c6.text_input("version *", value="1.0")

        c7, c8, c9 = st.columns(3)
        effective_from = c7.text_input("effective_from (YYYY-MM-DD) *", value=as_of_str)
        effective_to = c8.text_input("effective_to (optional)", value="")
        supersedes = c9.text_input("supersedes (optional, e.g. CIRC-2026-10#1)", value="")

        c10, c11, c12 = st.columns(3)
        scope_categories = c10.text_input("scope_categories *", value="ELECTRONICS")
        scope_tiers = c11.text_input("scope_tiers *", value="ALL")
        synthetic = c12.selectbox("synthetic *", ["Y", "N"], index=0)

        rules_json = st.text_area(
            "Optional rules JSON array (leave blank to trigger strict automatic rule extraction)",
            value="",
            height=110,
            placeholder='[{"rule_id":"CIRC-LIVE-1","description":"...","parameter":"return_window_days","operator":"<=","value":"5","scope_categories":"ELECTRONICS","scope_tiers":"ALL","effective_from":"2026-12-21","source_doc_id":"CIRC-2026-LIVE","source_section":"1"}]',
        )
        submitted = st.form_submit_button("Ingest Document Now", type="primary")

    if submitted:
        if uploaded is None:
            st.error("Please select a file to upload.")
        else:
            meta_payload = {
                "doc_id": doc_id.strip(),
                "title": title.strip(),
                "issuer": issuer.strip(),
                "authority_level": int(authority_level),
                "doc_type": doc_type,
                "version": version.strip(),
                "effective_from": effective_from.strip(),
                "effective_to": effective_to.strip() or None,
                "supersedes": supersedes.strip() or None,
                "scope_categories": scope_categories.strip(),
                "scope_tiers": scope_tiers.strip(),
                "synthetic": synthetic,
            }
            form_data: dict[str, str] = {"metadata": json.dumps(meta_payload)}
            if rules_json.strip():
                form_data["rules"] = rules_json.strip()
            try:
                r = httpx.post(
                    f"{API_BASE_URL}/ingest",
                    files={"file": (uploaded.name, uploaded.getvalue())},
                    data=form_data,
                    timeout=90.0,
                )
                if r.status_code == 200:
                    st.success("Document ingested and indexed immediately.")
                    st.json(r.json())
                else:
                    st.error(f"Ingestion failed ({r.status_code}): {r.text}")
            except Exception as exc:
                st.error(f"Could not reach API: {exc}")

with tab_audit:
    st.markdown("### Audit Record Inspector (`GET /audit/{trace_id}`)")
    st.caption("Restricted to the owning `X-Customer-Id` or a valid `X-Admin-Key`.")
    recent_traces = [
        m["payload"]["trace_id"] for m in reversed(st.session_state.messages) if m["role"] == "assistant"
    ]
    default_trace = recent_traces[0] if recent_traces else ""
    trace_query = st.text_input("Trace ID", value=default_trace).strip()
    if st.button("Fetch Audit Record") and trace_query:
        headers = {}
        if customer_id:
            headers["X-Customer-Id"] = customer_id
        if admin_key:
            headers["X-Admin-Key"] = admin_key
        try:
            r = httpx.get(f"{API_BASE_URL}/audit/{trace_query}", headers=headers, timeout=10.0)
            if r.status_code == 200:
                st.json(r.json())
            else:
                st.error(f"Access denied or not found ({r.status_code}): {r.text}")
        except Exception as exc:
            st.error(f"Could not reach API: {exc}")
