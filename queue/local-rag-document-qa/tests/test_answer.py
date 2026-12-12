from ragqa.answer import answer_question, idf_coverage
from ragqa.chunking import Chunk
from ragqa.retrieval import BM25Retriever

CHUNKS = [
    Chunk("a#c0", "a", 1, 1, "Hotelkosten werden bis 120 Euro erstattet. Die Bahn ist bevorzugt."),
    Chunk("b#c0", "b", 2, 2, "Passwoerter muessen 14 Zeichen lang sein. Updates kommen schnell."),
]


def test_idf_coverage_bounds():
    idf = {"passwoert": 2.0, "zeich": 1.0}
    assert idf_coverage({"passwoert", "zeich"}, "Passwoerter mit Zeichen", idf, 2.0) == 1.0
    assert idf_coverage({"passwoert", "kantin"}, "Passwoerter", idf, 2.0) == 0.5
    assert idf_coverage(set(), "egal", idf, 2.0) == 0.0


def test_answer_returns_exact_sentence_with_citation():
    bm25 = BM25Retriever(CHUNKS)
    ans = answer_question("Wie viele Zeichen braucht ein Passwort?", bm25, bm25, k=2)
    assert ans.text == "Passwoerter muessen 14 Zeichen lang sein."
    assert ans.citation == "b.pdf, S. 2"
    assert not ans.abstained


def test_answer_abstains_for_out_of_scope_question():
    bm25 = BM25Retriever(CHUNKS)
    ans = answer_question("Gibt es eine Kantine?", bm25, bm25)
    assert ans.abstained
    assert ans.citation == "-"
    assert ans.contexts  # contexts are still returned for inspection
