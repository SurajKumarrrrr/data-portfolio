"""Sentence-aware chunking with overlap.

Chunks are built per *document*, not per page: a sentence that starts on page 1 and ends on
page 2 must stay intact, otherwise facts at page breaks become unretrievable. Each chunk keeps
the page range it spans so answers can still be cited as (document, page).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

from ragqa.pdfs import Page
from ragqa.text import split_sentences


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    page: int  # page where the chunk starts (1-based)
    page_end: int
    text: str


def sentences_with_pages(pages: list[Page]) -> list[tuple[str, int, int]]:
    """Split one document's pages into sentences annotated with (start_page, end_page)."""
    text_parts, page_starts, offset = [], [], 0
    for page in pages:
        page_starts.append((offset, page.page))
        text_parts.append(page.text)
        offset += len(page.text) + 1
    full = " ".join(text_parts)

    def page_at(pos: int) -> int:
        return max(p for start, p in page_starts if start <= pos)

    out, cursor = [], 0
    for sentence in split_sentences(full):
        start = full.find(sentence[:30], cursor)
        start = cursor if start < 0 else start
        end = start + len(sentence) - 1
        out.append((sentence, page_at(start), page_at(min(end, len(full) - 1))))
        cursor = start + 1
    return out


def chunk_document(pages: list[Page], max_words: int = 70, overlap_sentences: int = 1) -> list[Chunk]:
    """Greedily pack sentences into chunks of at most ``max_words`` words.

    A single sentence longer than ``max_words`` becomes its own chunk rather than being cut.
    The last ``overlap_sentences`` sentences of a chunk are repeated at the start of the next
    one so facts that straddle a boundary are still retrievable.
    """
    if max_words < 1:
        raise ValueError("max_words must be positive")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")
    if not pages:
        return []

    def n_words(group: list[tuple[str, int, int]]) -> int:
        return sum(len(s.split()) for s, _, _ in group)

    groups: list[list[tuple[str, int, int]]] = []
    current: list[tuple[str, int, int]] = []
    for item in sentences_with_pages(pages):
        if current and n_words(current) + len(item[0].split()) > max_words:
            groups.append(current)
            current = current[-overlap_sentences:] if overlap_sentences else []
            if n_words(current) + len(item[0].split()) > max_words:
                current = []
        current.append(item)
    if current:  # always holds at least one sentence not emitted yet
        groups.append(current)

    doc_id = pages[0].doc_id
    return [
        Chunk(
            chunk_id=f"{doc_id}#c{i}",
            doc_id=doc_id,
            page=g[0][1],
            page_end=g[-1][2],
            text=" ".join(s for s, _, _ in g),
        )
        for i, g in enumerate(groups)
    ]


def chunk_pages(pages: list[Page], max_words: int = 70, overlap_sentences: int = 1) -> list[Chunk]:
    """Chunk a list of pages from possibly several documents (grouped by ``doc_id``)."""
    chunks: list[Chunk] = []
    for _, doc_pages in groupby(pages, key=lambda p: p.doc_id):
        chunks.extend(chunk_document(sorted(doc_pages, key=lambda p: p.page), max_words, overlap_sentences))
    return chunks
