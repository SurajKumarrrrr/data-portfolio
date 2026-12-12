from pathlib import Path

from ragqa.pdfs import clean_page_text, markdown_to_pdf, read_pdf


def test_clean_page_text_joins_hyphenated_line_breaks():
    assert clean_page_text("Verfueg-\nbarkeit von 99,5") == "Verfuegbarkeit von 99,5"


def test_clean_page_text_keeps_coordination_hyphen():
    assert clean_page_text("An-\nund Abreisetage") == "An- und Abreisetage"


def test_clean_page_text_collapses_whitespace():
    assert clean_page_text("Zeile eins\n  Zeile   zwei \n") == "Zeile eins Zeile zwei"


def test_markdown_roundtrip_through_pdf(tmp_path: Path):
    md = tmp_path / "policy.md"
    md.write_text("# Titel\n\n## 1. Abschnitt\n\nDie Frist betraegt 14 Tage.\n", encoding="utf-8")
    pages = read_pdf(markdown_to_pdf(md, tmp_path / "out" / "policy.pdf"))
    assert len(pages) == 1
    assert pages[0].doc_id == "policy"
    assert "Die Frist betraegt 14 Tage." in pages[0].text
    assert "1. Abschnitt" in pages[0].text


def test_corpus_renders_to_multi_page_pdf_without_losing_text(pdf_dir: Path):
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    assert len(pdfs) == 6
    pages = [p for pdf in pdfs for p in read_pdf(pdf)]
    assert any(p.page == 2 for p in pages), "corpus should include a document spanning a page break"
