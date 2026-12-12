"""Three retrievers over the same chunks: lexical (BM25), dense (local LSA embeddings over
character n-grams) and hybrid (reciprocal rank fusion of both).

The dense retriever runs fully offline: embeddings are learned from the corpus itself, so
no model download is needed. Character n-grams matter for German, where compounds such as
"Urlaubstage" / "Urlaubsanspruch" share meaning that word tokens do not see.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2_normalize

from ragqa.chunking import Chunk
from ragqa.text import normalize, tokenize


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int  # 1-based


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5) -> list[Hit]: ...


def _top_k(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[Hit]:
    # Stable sort: ties keep corpus order, which makes results deterministic.
    order = np.argsort(-scores, kind="stable")[:k]
    return [Hit(chunks[i], float(scores[i]), rank) for rank, i in enumerate(order, start=1)]


class BM25Retriever:
    """Okapi BM25 implemented directly so the scoring is transparent and testable."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("cannot index an empty corpus")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        self.doc_len = np.array([len(t) for t in self.doc_tokens], dtype=float)
        self.avgdl = float(self.doc_len.mean()) or 1.0
        self.tf = [Counter(t) for t in self.doc_tokens]
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(chunks)
        # BM25+ style idf that never goes negative for very common terms.
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([counts.get(term, 0) for counts in self.tf], dtype=float)
            scores += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return _top_k(self.chunks, self.scores(query), k)


class DenseRetriever:
    """Local embeddings: char n-gram TF-IDF -> truncated SVD (LSA) -> cosine similarity."""

    name = "dense"

    def __init__(self, chunks: list[Chunk], n_components: int = 128, seed: int = 42) -> None:
        if not chunks:
            raise ValueError("cannot index an empty corpus")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), preprocessor=normalize, sublinear_tf=True, min_df=1
        )
        tfidf = self.vectorizer.fit_transform([c.text for c in chunks])
        # SVD rank cannot exceed min(n_docs, n_features) - 1.
        dims = max(1, min(n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=dims, random_state=seed)
        self.embeddings = l2_normalize(self.svd.fit_transform(tfidf))

    @property
    def dim(self) -> int:
        return self.embeddings.shape[1]

    def embed(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(self.svd.transform(self.vectorizer.transform(texts)))

    def scores(self, query: str) -> np.ndarray:
        return self.embeddings @ self.embed([query])[0]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return _top_k(self.chunks, self.scores(query), k)


class HybridRetriever:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (rrf_k + rank).

    RRF only uses ranks, so it needs no calibration between BM25 scores (unbounded) and
    cosine similarities ([-1, 1]).
    """

    name = "hybrid"

    def __init__(self, retrievers: list[BM25Retriever | DenseRetriever], rrf_k: int = 60) -> None:
        if not retrievers:
            raise ValueError("need at least one retriever")
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.chunks = retrievers[0].chunks

    def scores(self, query: str) -> np.ndarray:
        fused = np.zeros(len(self.chunks))
        for retriever in self.retrievers:
            order = np.argsort(-retriever.scores(query), kind="stable")
            ranks = np.empty(len(order), dtype=float)
            ranks[order] = np.arange(1, len(order) + 1)
            fused += 1.0 / (self.rrf_k + ranks)
        return fused

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return _top_k(self.chunks, self.scores(query), k)


def build_retrievers(chunks: list[Chunk], n_components: int = 128) -> dict[str, Retriever]:
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(chunks, n_components=n_components)
    return {"bm25": bm25, "dense": dense, "hybrid": HybridRetriever([bm25, dense])}
