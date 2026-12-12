"""Render the bundled Markdown policies into PDFs and read PDFs back into pages.

Building the PDFs ourselves keeps the repo small and the corpus reproducible, while the
ingestion path (pypdf -> cleaned page text) is exactly the one you would use for real PDFs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fpdf import FPDF
from pypdf import PdfReader

_FIXED_DATE = datetime(2026, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class Page:
    doc_id: str
    page: int  # 1-based
    text: str


def markdown_to_pdf(md_path: Path, pdf_path: Path) -> Path:
    """Render a minimal Markdown subset (#, ## and paragraphs) to an A4 PDF."""
    pdf = FPDF(format="A4")
    pdf.set_creation_date(_FIXED_DATE)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.set_margins(left=22, top=20, right=22)
    pdf.add_page()
    for block in md_path.read_text(encoding="utf-8").split("\n\n"):
        block = " ".join(line.strip() for line in block.strip().splitlines())
        if not block:
            continue
        if block.startswith("## "):
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(0, 7, block[3:], new_x="LMARGIN", new_y="NEXT")
        elif block.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(0, 9, block[2:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        else:
            pdf.set_font("Helvetica", "", 11)
            pdf.multi_cell(0, 6, block, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(pdf_path))
    return pdf_path


def build_corpus_pdfs(corpus_dir: Path, out_dir: Path) -> list[Path]:
    """Render every ``*.md`` in ``corpus_dir`` to ``out_dir/<name>.pdf``."""
    return [markdown_to_pdf(md, out_dir / f"{md.stem}.pdf") for md in sorted(corpus_dir.glob("*.md"))]


def clean_page_text(raw: str) -> str:
    """Repair typical PDF extraction artefacts.

    * joins words hyphenated across a line break ("Verfueg-\\nbarkeit" -> "Verfuegbarkeit")
      but keeps German coordination hyphens ("An- und Abreise")
    * collapses line breaks and repeated whitespace
    """
    text = re.sub(r"(\w)-\n(?!und\b|oder\b|bzw\b)([a-zäöüß])", r"\1\2", raw)
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def read_pdf(pdf_path: Path) -> list[Page]:
    """Extract cleaned text per page; empty pages are skipped."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_page_text(page.extract_text() or "")
        if text:
            pages.append(Page(doc_id=pdf_path.stem, page=number, text=text))
    return pages


def read_pdf_dir(pdf_dir: Path) -> list[Page]:
    pages: list[Page] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        pages.extend(read_pdf(pdf_path))
    return pages
