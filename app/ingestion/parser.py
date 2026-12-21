"""Multi-format document parser with table preservation and scanned PDF / image OCR.

Supported formats:
- Digital PDF (.pdf) via pdfplumber (text + Markdown tables, exact 1-based page numbers)
- Scanned / image-only PDF pages via PyMuPDF rendering + RapidOCR fallback
- Standalone images (.png, .jpg, .jpeg, .webp, .tif, .tiff) via RapidOCR
- Word documents (.docx) via python-docx (paragraphs + Markdown tables in body order)
- Markdown (.md) and plain text (.txt)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import pdfplumber
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph

MIN_DIGITAL_CHARS_PER_PAGE = 40
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}

_OCR_ENGINE: Any = None


@dataclass
class ParsedPage:
    """Extracted content for a single logical page of a document."""

    page: int
    text: str
    tables: list[str] = field(default_factory=list)
    ocr_used: bool = False


def _get_ocr_engine() -> Any:
    """Lazy-load RapidOCR singleton so startup remains fast when OCR is not needed."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _run_ocr_on_bytes(image_bytes: bytes) -> str:
    """Run RapidOCR on PNG/JPEG bytes and return lines sorted top-to-bottom."""
    engine = _get_ocr_engine()
    result, _ = engine(image_bytes)
    if not result:
        return ""
    # Each item is [box_points, text, confidence]; sort by top-left y then x
    sorted_items = sorted(result, key=lambda item: (item[0][0][1], item[0][0][0]))
    lines: list[str] = []
    current_line: list[str] = []
    last_y: float | None = None
    for box, text, _conf in sorted_items:
        y_top = float(box[0][1])
        cleaned = str(text).strip()
        if not cleaned:
            continue
        if last_y is not None and abs(y_top - last_y) > 16:
            lines.append(" ".join(current_line))
            current_line = [cleaned]
        else:
            current_line.append(cleaned)
        last_y = y_top
    if current_line:
        lines.append(" ".join(current_line))
    return "\n".join(lines)


def _format_markdown_table(rows: list[list[str | None]]) -> str:
    """Convert raw table rows into a clean Markdown table."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [
            " ".join((cell or "").replace("\n", " ").split())
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def _parse_pdf(path: Path) -> list[ParsedPage]:
    pages: list[ParsedPage] = []
    with pdfplumber.open(str(path)) as plumber_pdf, fitz.open(str(path)) as fitz_pdf:
        for idx, plumber_page in enumerate(plumber_pdf.pages):
            page_num = idx + 1
            raw_text = (plumber_page.extract_text() or "").strip()
            raw_tables = plumber_page.extract_tables() or []
            md_tables = [t for t in (_format_markdown_table(tbl) for tbl in raw_tables) if t]

            if len(raw_text) < MIN_DIGITAL_CHARS_PER_PAGE and not md_tables:
                # Scanned or image-only PDF page -> render at 200 DPI and run OCR
                pix = fitz_pdf[idx].get_pixmap(dpi=200)
                ocr_text = _run_ocr_on_bytes(pix.tobytes("png"))
                pages.append(ParsedPage(page=page_num, text=ocr_text, tables=[], ocr_used=True))
            else:
                pages.append(
                    ParsedPage(page=page_num, text=raw_text, tables=md_tables, ocr_used=False)
                )
    return pages


def _parse_docx(path: Path) -> list[ParsedPage]:
    doc = DocxDocument(str(path))
    text_parts: list[str] = []
    tables: list[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = DocxParagraph(child, doc)
            t = para.text.strip()
            if not t:
                continue
            style_name = (para.style.name or "") if para.style else ""
            if style_name.startswith("Heading"):
                text_parts.append(f"## {t}")
            else:
                text_parts.append(t)
        elif isinstance(child, CT_Tbl):
            tbl = DocxTable(child, doc)
            rows = [[cell.text for cell in row.cells] for row in tbl.rows]
            md = _format_markdown_table(rows)
            if md:
                tables.append(md)
                text_parts.append(f"\n[TABLE]\n{md}\n[/TABLE]\n")

    return [ParsedPage(page=1, text="\n".join(text_parts), tables=tables, ocr_used=False)]


def _parse_markdown_or_text(path: Path) -> list[ParsedPage]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    # Detect inline Markdown tables if present
    tables: list[str] = []
    lines = raw.splitlines()
    buf: list[str] = []
    for line in lines:
        if line.strip().startswith("|") and line.strip().endswith("|"):
            buf.append(line.strip())
        else:
            if len(buf) >= 2:
                tables.append("\n".join(buf))
            buf = []
    if len(buf) >= 2:
        tables.append("\n".join(buf))
    return [ParsedPage(page=1, text=raw, tables=tables, ocr_used=False)]


def parse_document(path: Path | str) -> list[ParsedPage]:
    """Parse PDF (digital or scanned OCR), image, DOCX, Markdown, or TXT into ParsedPages."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(file_path)
    if ext == ".docx":
        return _parse_docx(file_path)
    if ext in {".md", ".markdown", ".txt"}:
        return _parse_markdown_or_text(file_path)
    if ext in IMAGE_EXTENSIONS:
        ocr_text = _run_ocr_on_bytes(file_path.read_bytes())
        return [ParsedPage(page=1, text=ocr_text, tables=[], ocr_used=True)]

    raise ValueError(f"Unsupported document extension: {ext}")
