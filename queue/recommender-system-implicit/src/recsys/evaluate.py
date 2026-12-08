"""Offline evaluation loop shared by all recommenders."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import scipy.sparse as sp

from recsys.metrics import (
    average_precision_at_k,
    catalog_coverage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from recsys.models import Recommender


@dataclass
class EvalResult:
    model: str
    k: int
    precision: float
    recall: float
    map: float
    ndcg: float
    coverage: float
    n_users: int
    fit_seconds: float = 0.0

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            key: (round(v, 4) if isinstance(v, float) else v) for key, v in asdict(self).items()
        }


def evaluate(
    model: Recommender,
    train: sp.csr_matrix,
    truth: dict[int, set[int]],
    k: int = 10,
    fit_seconds: float = 0.0,
) -> EvalResult:
    """Score a *fitted* model on held-out items, averaging per-user metrics."""
    p, r, ap, nd, all_recs = [], [], [], [], []
    for user, relevant in truth.items():
        recs = model.recommend(user, train, k=k).tolist()
        all_recs.append(recs)
        p.append(precision_at_k(recs, relevant, k))
        r.append(recall_at_k(recs, relevant, k))
        ap.append(average_precision_at_k(recs, relevant, k))
        nd.append(ndcg_at_k(recs, relevant, k))
    return EvalResult(
        model=model.name,
        k=k,
        precision=float(np.mean(p)),
        recall=float(np.mean(r)),
        map=float(np.mean(ap)),
        ndcg=float(np.mean(nd)),
        coverage=catalog_coverage(all_recs, train.shape[1]),
        n_users=len(truth),
        fit_seconds=fit_seconds,
    )


def fit_and_evaluate(
    model: Recommender,
    fit_matrix: sp.csr_matrix,
    train: sp.csr_matrix,
    truth: dict[int, set[int]],
    k: int = 10,
) -> EvalResult:
    """Fit on ``fit_matrix`` (e.g. confidence-weighted) and score vs ``train`` seen items."""
    start = time.perf_counter()
    model.fit(fit_matrix)
    return evaluate(model, train, truth, k=k, fit_seconds=time.perf_counter() - start)
