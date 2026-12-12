import numpy as np
import pytest

from ragqa.chunking import Chunk
from ragqa.retrieval import BM25Retriever, DenseRetriever, HybridRetriever


def _chunks(*texts: str) -> list[Chunk]:
    return [Chunk(f"d#c{i}", "d", 1, 1, t) for i, t in enumerate(texts)]


CHUNKS = _chunks(
    "Der Urlaubsanspruch betraegt 30 Arbeitstage.",
    "Hotelkosten werden bis 120 Euro erstattet.",
    "Passwoerter muessen 14 Zeichen lang sein.",
    "Die Sicherungen werden 35 Tage aufbewahrt.",
)


def test_bm25_ranks_matching_chunk_first():
    hits = BM25Retriever(CHUNKS).search("Wie lang muss ein Passwort sein?", k=2)
    assert hits[0].chunk.chunk_id == "d#c2"
    assert [h.rank for h in hits] == [1, 2]


def test_bm25_unknown_terms_score_zero_and_idf_is_positive():
    bm25 = BM25Retriever(CHUNKS)
    assert np.all(bm25.scores("Kantine Jobticket") == 0)
    assert all(v > 0 for v in bm25.idf.values())


def test_bm25_rejects_empty_corpus():
    with pytest.raises(ValueError):
        BM25Retriever([])


def test_dense_handles_compounds_and_caps_dimensions():
    dense = DenseRetriever(CHUNKS, n_components=128)
    assert dense.dim == len(CHUNKS) - 1
    assert dense.search("Urlaubstage", k=1)[0].chunk.chunk_id == "d#c0"
    norms = np.linalg.norm(dense.embeddings, axis=1)
    assert np.allclose(norms, 1.0)


def test_dense_is_deterministic():
    a = DenseRetriever(CHUNKS).scores("Hotel Euro")
    b = DenseRetriever(CHUNKS).scores("Hotel Euro")
    assert np.allclose(a, b)


class _Fixed:
    """Stub retriever returning fixed scores."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = np.array(scores)
        self.chunks = CHUNKS

    def scores(self, query: str) -> np.ndarray:
        return self._scores


def test_hybrid_rrf_combines_ranks():
    hybrid = HybridRetriever([_Fixed([4, 3, 2, 1]), _Fixed([1, 4, 3, 2])], rrf_k=60)
    fused = hybrid.scores("q")
    # chunk 1 is ranked 2nd and 1st -> best fused score
    assert int(np.argmax(fused)) == 1
    assert fused[1] == pytest.approx(1 / 62 + 1 / 61)


def test_hybrid_requires_retrievers():
    with pytest.raises(ValueError):
        HybridRetriever([])
