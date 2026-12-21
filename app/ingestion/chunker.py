"""Section-aware & table-aware chunking plus fixed-size chunking for A/B retrieval evaluation.

Both chunkers preserve full Annex B document metadata, exact page numbers,
section identifiers, and extracted cross-references (e.g., 'Clause 4.1', 'RET-POL-2024#3.1').
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.ingestion.parser import ParsedPage

# Matches headings like:
#   "Section 3.1 Electronics Return Window"
#   "## Section 2.1 Standard Shipping"
#   "Section 1. Purpose"
#   "Clause 4.2: Fee Waivers"
SECTION_HEADING_RE = re.compile(
    r"^(?:#{1,4}\s*)?(?:Section|Clause)\s+(\d+(?:\.\d+)*)(?:[.:]\s*|\s+)(.*)$",
    re.IGNORECASE,
)

PROSE_CONTINUATION_WORDS = {
    "of", "in", "for", "to", "and", "or", "is", "are", "was", "were",
    "shall", "may", "must", "will", "remains", "remain", "applies", "apply",
    "governed", "under", "from", "by", "with", "that", "which",
}


def _match_section_heading(line: str) -> tuple[str, str] | None:
    """Return (section_id, title_text) only when `line` is a genuine heading, not wrapped prose."""
    m = SECTION_HEADING_RE.match(line)
    if not m:
        return None
    sec_id = m.group(1)
    rest = m.group(2).strip()
    is_markdown_heading = line.lstrip().startswith("#")
    if not is_markdown_heading:
        if len(line) > 100:
            return None
        first_word = rest.split()[0].lower().rstrip(".,;:") if rest else ""
        if first_word in PROSE_CONTINUATION_WORDS:
            return None
        # Wrapped body sentences ending with a period and containing > 8 words are prose, not headings
        if rest.endswith(".") and len(rest.split()) > 8:
            return None
    return sec_id, rest

# Cross-references inside prose, e.g.:
#   "Clause 4.1", "Section 3", "RET-POL-2024#3.1", "WAR-POL-2024 Section 3"
CROSS_REF_EXPLICIT_RE = re.compile(
    r"\b([A-Z]{2,10}-[A-Z0-9-]+)#(\d+(?:\.\d+)*)\b"
)
CROSS_REF_DOC_SECTION_RE = re.compile(
    r"\b([A-Z]{2,10}-[A-Z0-9-]+)\s+(?:Section|Clause)\s+(\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
CROSS_REF_LOCAL_RE = re.compile(
    r"\b(?:subject to|under|see|in|per)\s+(?:Clause|Section)\s+(\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
# Also capture comma/and-chained clauses like "subject to Clause 4.1 (Fee Schedule), Clause 4.2 (Fee Waivers), and Clause 5.2"
CROSS_REF_ANY_CLAUSE_RE = re.compile(
    r"\b(?:Clause|Section)\s+(\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)


@dataclass
class DocumentChunk:
    """Normalized chunk ready for ChromaDB and BM25 indexing."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    page: int
    version: str
    authority_level: int
    doc_type: str
    effective_from: str
    effective_to: str
    supersedes: str
    scope_categories: str
    scope_tiers: str
    chunk_type: str  # "text" or "table"
    referenced_clauses: str  # semicolon-separated targets, e.g. "RET-POL-2024#4.1;RET-POL-2024#5.2"
    text: str

    def to_metadata(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
            "page": int(self.page),
            "version": self.version,
            "authority_level": int(self.authority_level),
            "doc_type": self.doc_type,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to or "",
            "supersedes": self.supersedes or "",
            "scope_categories": self.scope_categories,
            "scope_tiers": self.scope_tiers,
            "chunk_type": self.chunk_type,
            "referenced_clauses": self.referenced_clauses,
        }


def extract_cross_references(text: str, own_doc_id: str, own_section: str) -> list[str]:
    """Extract normalized cross-reference targets like 'DOC-ID#section'."""
    refs: list[str] = []
    seen: set[str] = set()

    def _add(target: str) -> None:
        if target == f"{own_doc_id}#{own_section}":
            return
        if target not in seen:
            seen.add(target)
            refs.append(target)

    for m in CROSS_REF_EXPLICIT_RE.finditer(text):
        _add(f"{m.group(1)}#{m.group(2)}")

    for m in CROSS_REF_DOC_SECTION_RE.finditer(text):
        _add(f"{m.group(1)}#{m.group(2)}")

    # Capture local clause references in sentences that use reference cues ("subject to", "under", "see", etc.)
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if CROSS_REF_LOCAL_RE.search(sentence):
            # Ignore references already bound to another doc_id in that sentence
            other_doc_sections = {m.group(2) for m in CROSS_REF_DOC_SECTION_RE.finditer(sentence)}
            for m in CROSS_REF_ANY_CLAUSE_RE.finditer(sentence):
                sec = m.group(1)
                if sec not in other_doc_sections:
                    _add(f"{own_doc_id}#{sec}")

    return refs


def _split_long_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if not sent:
            continue
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if overlap > 0 and len(current) > overlap else ""
            current = f"{tail} {sent}".strip() if tail else sent
    if current:
        chunks.append(current)
    return chunks


def _make_chunk(
    chunk_id: str,
    meta: dict[str, Any],
    section: str,
    page: int,
    chunk_type: str,
    text: str,
) -> DocumentChunk:
    doc_id = str(meta["doc_id"])
    refs = extract_cross_references(text, doc_id, section)
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=str(meta["title"]),
        section=section,
        page=int(page),
        version=str(meta["version"]),
        authority_level=int(meta["authority_level"]),
        doc_type=str(meta["doc_type"]),
        effective_from=str(meta["effective_from"]),
        effective_to=str(meta.get("effective_to") or ""),
        supersedes=str(meta.get("supersedes") or ""),
        scope_categories=str(meta["scope_categories"]),
        scope_tiers=str(meta["scope_tiers"]),
        chunk_type=chunk_type,
        referenced_clauses=";".join(refs),
        text=text.strip(),
    )


def chunk_section_aware(
    pages: list[ParsedPage],
    meta: dict[str, Any],
    max_chars: int = 900,
    overlap: int = 120,
) -> list[DocumentChunk]:
    """Split parsed pages along logical sections while keeping tables atomic (Config B)."""
    doc_id = str(meta["doc_id"])
    chunks: list[DocumentChunk] = []
    seq = 0
    current_section = "0"
    current_heading = meta["title"]

    for page_obj in pages:
        page_num = page_obj.page
        section_lines: list[tuple[str, str, list[str]]] = []
        buf: list[str] = []
        in_table_block = False

        for raw_line in page_obj.text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line == "[TABLE]":
                in_table_block = True
                continue
            if line == "[/TABLE]":
                in_table_block = False
                continue
            if in_table_block:
                continue

            heading_match = _match_section_heading(line)
            if heading_match:
                if buf:
                    section_lines.append((current_section, current_heading, buf))
                    buf = []
                current_section, heading_rest = heading_match
                current_heading = f"Section {current_section} {heading_rest}".strip()
                buf.append(line)
            else:
                buf.append(line)

        if buf:
            section_lines.append((current_section, current_heading, buf))

        # Emit prose chunks for each section on this page
        for sec_id, sec_title, lines in section_lines:
            sec_text = "\n".join(lines).strip()
            if not sec_text:
                continue
            for piece in _split_long_text(sec_text, max_chars=max_chars, overlap=overlap):
                seq += 1
                header_prefix = f"[{doc_id} | {sec_title} | Page {page_num}]\n"
                full_text = piece if piece.startswith(f"[{doc_id}") else header_prefix + piece
                chunks.append(
                    _make_chunk(
                        chunk_id=f"{doc_id}__sec_{sec_id}__p{page_num}__{seq}",
                        meta=meta,
                        section=sec_id,
                        page=page_num,
                        chunk_type="text",
                        text=full_text,
                    )
                )

        # Emit each table on this page as an atomic table chunk attached to its nearest section
        page_sections = [s for s, _, _ in section_lines]
        for t_idx, md_table in enumerate(page_obj.tables, start=1):
            # Prefer specific section like 4.1 or 3 if present on this page
            table_section = current_section
            if page_sections:
                # Match table context: fee table belongs to 4.1 if present, window table to 3
                if "Restocking Fee" in md_table and "4.1" in page_sections:
                    table_section = "4.1"
                elif "Return Window" in md_table and "3" in page_sections:
                    table_section = "3"
                elif "Warranty" in md_table and "2" in page_sections:
                    table_section = "2"
                else:
                    table_section = page_sections[0]
            seq += 1
            table_text = (
                f"[{doc_id} | Section {table_section} | Table {t_idx} | Page {page_num}]\n"
                f"{md_table}"
            )
            chunks.append(
                _make_chunk(
                    chunk_id=f"{doc_id}__tbl_{table_section}__p{page_num}__{seq}",
                    meta=meta,
                    section=table_section,
                    page=page_num,
                    chunk_type="table",
                    text=table_text,
                )
            )

    return chunks


def chunk_fixed_size(
    pages: list[ParsedPage],
    meta: dict[str, Any],
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[DocumentChunk]:
    """Simple fixed-window character chunker (Config A baseline for Section 7 evaluation)."""
    doc_id = str(meta["doc_id"])
    chunks: list[DocumentChunk] = []
    seq = 0
    current_section = "0"

    for page_obj in pages:
        full_page_text = page_obj.text
        if page_obj.tables and "[TABLE]" not in full_page_text:
            full_page_text = full_page_text + "\n" + "\n".join(page_obj.tables)
        full_page_text = full_page_text.strip()
        if not full_page_text:
            continue

        start = 0
        while start < len(full_page_text):
            end = min(len(full_page_text), start + chunk_size)
            slice_text = full_page_text[start:end].strip()
            # Track most recent section heading seen inside this slice
            for line in slice_text.splitlines():
                hm = _match_section_heading(line.strip())
                if hm:
                    current_section = hm[0]
            if slice_text:
                seq += 1
                chunks.append(
                    _make_chunk(
                        chunk_id=f"{doc_id}__fixed__p{page_num}__{seq}" if (page_num := page_obj.page) else "",
                        meta=meta,
                        section=current_section,
                        page=page_obj.page,
                        chunk_type="text",
                        text=slice_text,
                    )
                )
            if end >= len(full_page_text):
                break
            start = max(start + 1, end - overlap)

    return chunks
