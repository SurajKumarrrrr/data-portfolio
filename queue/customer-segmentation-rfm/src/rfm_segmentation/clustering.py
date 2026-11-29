"""KMeans clustering on log-scaled RFM features, k selection and cluster naming."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["recency", "frequency", "monetary"]


def prepare_features(rfm: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """log1p-transform RFM (all three are heavily right-skewed) and standardise."""
    logged = np.log1p(rfm[FEATURES].to_numpy(dtype=float))
    scaler = StandardScaler().fit(logged)
    return scaler.transform(logged), scaler


@dataclass(frozen=True)
class KSelection:
    """Metrics per candidate k plus the chosen k."""

    table: pd.DataFrame
    best_k: int


def select_k(
    x: np.ndarray,
    k_values: range = range(2, 9),
    min_k: int = 4,
    seed: int = 42,
    sample_size: int = 3000,
) -> KSelection:
    """Evaluate candidate k by inertia, silhouette and Davies-Bouldin.

    The best k maximises silhouette among ``k >= min_k``. The floor exists
    because a 2-cluster split ("active vs inactive") often wins on silhouette
    but is useless for CRM targeting. Silhouette is computed on a fixed random
    sample to keep it O(sample^2) rather than O(n^2).
    """
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
        rows.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": float(
                    silhouette_score(
                        x, km.labels_, sample_size=min(sample_size, len(x)), random_state=seed
                    )
                ),
                "davies_bouldin": float(davies_bouldin_score(x, km.labels_)),
            }
        )
    table = pd.DataFrame(rows)
    eligible = table[table["k"] >= min_k]
    if eligible.empty:
        raise ValueError("no candidate k >= min_k")
    best_k = int(eligible.loc[eligible["silhouette"].idxmax(), "k"])
    return KSelection(table=table, best_k=best_k)


def fit_kmeans(x: np.ndarray, k: int, seed: int = 42) -> KMeans:
    """Fit the final KMeans model."""
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit(x)


def stability(x: np.ndarray, k: int, seeds: tuple[int, ...] = (1, 2, 3, 4, 5)) -> float:
    """Mean pairwise ARI of cluster labels across random initialisations.

    Values near 1 mean the partition does not depend on the seed.
    """
    labels = [KMeans(n_clusters=k, n_init=1, random_state=s).fit_predict(x) for s in seeds]
    scores = [
        adjusted_rand_score(labels[i], labels[j])
        for i in range(len(labels))
        for j in range(i + 1, len(labels))
    ]
    return float(np.mean(scores))


# prototype positions in (mean R score, mean of F and M scores) on the 1..5 scale
PROTOTYPES: dict[str, tuple[float, float]] = {
    "Champions": (4.8, 4.8),
    "Loyal Regulars": (3.9, 3.8),
    "New & Promising": (4.3, 1.7),
    "At-Risk High Value": (2.0, 4.2),
    "Drifting Occasionals": (2.8, 2.6),
    "Lost": (1.4, 1.4),
}


def name_clusters(scored: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Give each cluster a unique business name.

    Each cluster is summarised by its mean R score and mean F/M score, then
    matched one-to-one to the nearest named prototype with the Hungarian
    algorithm (so two clusters never get the same name). If there are more
    clusters than prototypes, the leftovers get the nearest name plus a suffix.
    Requires ``r_score``, ``f_score`` and ``m_score`` columns.
    """
    df = scored[["r_score", "f_score", "m_score"]].copy()
    df["cluster"] = labels
    means = df.groupby("cluster").mean()
    points = np.column_stack([means["r_score"], (means["f_score"] + means["m_score"]) / 2])
    proto_names = list(PROTOTYPES)
    protos = np.array([PROTOTYPES[n] for n in proto_names])
    cost = np.linalg.norm(points[:, None, :] - protos[None, :, :], axis=2)

    rows, cols = linear_sum_assignment(cost)
    names = {int(means.index[r]): proto_names[c] for r, c in zip(rows, cols, strict=True)}
    counts: dict[str, int] = {}
    for i, cluster in enumerate(means.index):
        if int(cluster) in names:
            continue
        base = proto_names[int(np.argmin(cost[i]))]
        counts[base] = counts.get(base, 1) + 1
        names[int(cluster)] = f"{base} {counts[base]}"
    return names
