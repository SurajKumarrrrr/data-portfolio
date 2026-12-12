from pathlib import Path

from ragqa.cli import main

from .conftest import CORPUS_DIR


def test_cli_build_index_and_ask(tmp_path: Path, capsys):
    pdfs, index = tmp_path / "pdfs", tmp_path / "index.pkl"
    main(["--pdfs", str(pdfs), "build-pdfs", "--corpus", str(CORPUS_DIR)])
    main(["--pdfs", str(pdfs), "--index", str(index), "index"])
    main(["--index", str(index), "ask", "Wann ist die Kernarbeitszeit?"])
    out = capsys.readouterr().out
    assert "Rendered 6 PDFs" in out
    assert "10 und 15 Uhr" in out
    assert "mobiles_arbeiten.pdf" in out


def test_cli_ask_abstains(tmp_path: Path, capsys, pdf_dir: Path):
    index = tmp_path / "index.pkl"
    main(["--pdfs", str(pdf_dir), "--index", str(index), "index"])
    main(["--index", str(index), "ask", "Gibt es eine Kantine mit vegetarischem Essen?", "--show-context"])
    out = capsys.readouterr().out
    assert "Keine Antwort" in out
    assert "[1]" in out
