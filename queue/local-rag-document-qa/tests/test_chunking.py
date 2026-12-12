import pytest

from ragqa.chunking import chunk_document, chunk_pages, sentences_with_pages
from ragqa.pdfs import Page


def _page(text: str, page: int = 1, doc: str = "doc") -> Page:
    return Page(doc_id=doc, page=page, text=text)


def test_chunks_respect_word_limit_and_overlap():
    text = " ".join(f"Satz nummer {i} hat genau sechs Woerter." for i in range(10))
    chunks = chunk_document([_page(text)], max_words=14, overlap_sentences=1)
    assert all(len(c.text.split()) <= 14 for c in chunks)
    # The last sentence of chunk i is the first sentence of chunk i+1.
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a.text.split(". ")[-1].rstrip(".") == b.text.split(". ")[0].rstrip(".")


def test_no_overlap_partitions_sentences():
    text = "Eins ist hier. Zwei ist hier. Drei ist hier."
    chunks = chunk_document([_page(text)], max_words=3, overlap_sentences=0)
    assert [c.text for c in chunks] == ["Eins ist hier.", "Zwei ist hier.", "Drei ist hier."]


def test_long_sentence_becomes_its_own_chunk():
    long_sentence = "Wort " * 30 + "Ende."
    chunks = chunk_document([_page(f"Kurz ist gut. {long_sentence}")], max_words=10)
    assert len(chunks) == 2
    assert chunks[1].text.startswith("Wort")


def test_sentence_across_page_break_stays_intact_with_page_range():
    pages = [_page("Erster Satz. Der Anspruch betraegt fuenf", 1), _page("Tage pro Jahr. Ende hier.", 2)]
    sentences = sentences_with_pages(pages)
    assert ("Der Anspruch betraegt fuenf Tage pro Jahr.", 1, 2) in sentences
    chunks = chunk_document(pages, max_words=100)
    assert chunks[0].page == 1 and chunks[0].page_end == 2


def test_chunk_pages_groups_by_document_and_ids_are_unique():
    pages = [_page("A ist hier.", doc="a"), _page("B ist hier.", doc="b")]
    chunks = chunk_pages(pages)
    assert [c.doc_id for c in chunks] == ["a", "b"]
    assert len({c.chunk_id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("kwargs", [{"max_words": 0}, {"overlap_sentences": -1}])
def test_invalid_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        chunk_document([_page("Text hier.")], **kwargs)


def test_empty_document():
    assert chunk_document([]) == []
