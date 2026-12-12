"""Extractive answering: pick the best-supported sentence from the retrieved chunks.

No generative model is involved, so every answer is a verbatim quote with a citation and
cannot hallucinate. The retrieved chunks are also returned, ready to be passed to a local
LLM as context if one is available (see README, "What I'd do next").
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ragqa.retrieval import BM25Retriever, Hit, Retriever
from ragqa.text import split_sentences, tokenize


@dataclass(frozen=True)
class Answer:
    question: str
    text: str | None  # None means the system abstained
    doc_id: str | None
    page: int | None
    coverage: float
    contexts: list[Hit] = field(default_factory=list)

    @property
    def abstained(self) -> bool:
        return self.text is None

    @property
    def citation(self) -> str:
        if not self.doc_id:
            return "-"
        return f"{self.doc_id}.pdf, S. {self.page}"


def idf_coverage(query_terms: set[str], sentence: str, idf: dict[str, float], unknown_idf: float) -> float:
    """Share of the query's idf mass that appears in ``sentence`` (0..1).

    Terms the corpus has never seen get ``unknown_idf`` (the maximum idf), so questions about
    topics that are not in the documents end up with low coverage and trigger abstention.
    """
    if not query_terms:
        return 0.0
    weights = {t: idf.get(t, unknown_idf) for t in query_terms}
    present = set(tokenize(sentence))
    return sum(w for t, w in weights.items() if t in present) / sum(weights.values())


def answer_question(
    question: str,
    retriever: Retriever,
    bm25: BM25Retriever,
    k: int = 3,
    min_coverage: float = 0.15,
    rank_bonus: float = 0.1,
) -> Answer:
    """Retrieve ``k`` chunks and return the sentence with the highest idf coverage.

    ``rank_bonus / rank`` is added so that, between equally covering sentences, the one from
    the better-ranked chunk wins. If the best coverage is below ``min_coverage`` we abstain.
    """
    hits = retriever.search(question, k=k)
    terms = set(tokenize(question))
    unknown_idf = max(bm25.idf.values(), default=1.0)

    best: tuple[float, float, str, Hit] | None = None
    for hit in hits:
        for sentence in split_sentences(hit.chunk.text):
            coverage = idf_coverage(terms, sentence, bm25.idf, unknown_idf)
            score = coverage + rank_bonus / hit.rank
            if best is None or score > best[0]:
                best = (score, coverage, sentence, hit)

    if best is None or best[1] < min_coverage:
        coverage = best[1] if best else 0.0
        return Answer(question, None, None, None, coverage, hits)
    _, coverage, sentence, hit = best
    return Answer(question, sentence, hit.chunk.doc_id, hit.chunk.page, coverage, hits)
