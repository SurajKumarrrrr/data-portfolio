from __future__ import annotations

from pathlib import Path

import pytest

from ragqa.pdfs import build_corpus_pdfs
from ragqa.pipeline import Index, build_index

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
EVAL_PATH = ROOT / "data" / "eval" / "questions.jsonl"


@pytest.fixture(scope="session")
def pdf_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("pdfs")
    build_corpus_pdfs(CORPUS_DIR, out)
    return out


@pytest.fixture(scope="session")
def index(pdf_dir: Path) -> Index:
    return build_index(pdf_dir)
