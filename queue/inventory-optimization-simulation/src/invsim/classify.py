"""ABC (value) and Syntetos-Boylan (demand pattern) classification."""

from __future__ import annotations

import numpy as np
import pandas as pd

ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49


def abc_classes(annual_value: pd.Series, a_share: float = 0.80, b_share: float = 0.95) -> pd.Series:
    """Pareto classes: A = top items making up `a_share` of value, B up to `b_share`, C rest.

    An item is A if the cumulative share *before* it is below `a_share`, so the item
    that crosses the threshold still counts as A.
    """
    ordered = annual_value.sort_values(ascending=False)
    total = ordered.sum()
    share_before = (ordered.cumsum() - ordered) / total if total > 0 else ordered * 0
    labels = np.where(share_before < a_share, "A", np.where(share_before < b_share, "B", "C"))
    return pd.Series(labels, index=ordered.index).reindex(annual_value.index)


def adi_cv2(demand: np.ndarray) -> tuple[float, float]:
    """Average demand interval and squared CV of the non-zero demand sizes."""
    demand = np.asarray(demand, dtype=float)
    nonzero = demand[demand > 0]
    if nonzero.size == 0:
        return float("inf"), 0.0
    adi = demand.size / nonzero.size
    cv2 = float(nonzero.var() / nonzero.mean() ** 2) if nonzero.size > 1 else 0.0
    return float(adi), cv2


def syntetos_boylan(demand: np.ndarray) -> str:
    """Classify a demand series as smooth, erratic, intermittent or lumpy."""
    adi, cv2 = adi_cv2(demand)
    if adi < ADI_CUTOFF:
        return "smooth" if cv2 < CV2_CUTOFF else "erratic"
    return "intermittent" if cv2 < CV2_CUTOFF else "lumpy"
