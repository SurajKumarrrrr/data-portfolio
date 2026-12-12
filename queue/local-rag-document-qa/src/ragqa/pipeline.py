"""End-to-end wiring: PDFs -> pages -> chunks -> retrievers, with a pickled index cache."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

from ragqa.chunking import Chunk, chunk_pages
from ragqa.pdfs import read_pdf_dir
from ragqa.retrieval import BM25Retriever, Retriever, build_retrievers

INDEX_VERSION = 1


@dataclass
class Index:
    chunks: list[Chunk]
    retrievers: dict[str, Retriever]
    n_pages: int
    n_docs: int

    @property
    def bm25(self) -> BM25Retriever:
        retriever = self.retrievers["bm25"]
        assert isinstance(retriever, BM25Retriever)
        return retriever


def build_index(pdf_dir: Path, max_words: int = 70, overlap_sentences: int = 1, n_components: int = 128) -> Index:
    pages = read_pdf_dir(pdf_dir)
    if not pages:
        raise FileNotFoundError(f"no readable PDFs found in {pdf_dir}")
    chunks = chunk_pages(pages, max_words=max_words, overlap_sentences=overlap_sentences)
    return Index(
        chunks=chunks,
        retrievers=build_retrievers(chunks, n_components=n_components),
        n_pages=len(pages),
        n_docs=len({p.doc_id for p in pages}),
    )


def save_index(index: Index, path: Path) -> None:
    """Pickle is fine here: the file is produced and consumed locally by this project only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump({"version": INDEX_VERSION, "index": index}, fh)


def load_index(path: Path) -> Index:
    with path.open("rb") as fh:
        payload = pickle.load(fh)  # noqa: S301 - local, self-produced artefact
    if payload.get("version") != INDEX_VERSION:
        raise ValueError("index was built by another version; rebuild it with `make index`")
    return payload["index"]
