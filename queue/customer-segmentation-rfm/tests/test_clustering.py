import json

import numpy as np
import pandas as pd
import pytest

from rfm_segmentation.clustering import (
    PROTOTYPES,
    name_clusters,
    prepare_features,
    select_k,
    stability,
)
from rfm_segmentation.pipeline import run_pipeline, write_outputs
from rfm_segmentation.profiles import action_for, segment_profiles


def _blobs(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [6, 0], [0, 6], [6, 6], [3, 12]])
    return np.vstack([c + rng.normal(0, 0.4, size=(60, 2)) for c in centers])


def test_prepare_features_standardises():
    rfm = pd.DataFrame({"recency": [1, 10, 100], "frequency": [1, 2, 30], "monetary": [5, 50, 900]})
    x, _ = prepare_features(rfm)
    assert np.allclose(x.mean(axis=0), 0) and np.allclose(x.std(axis=0), 1)


def test_select_k_finds_true_k_and_respects_floor():
    x = _blobs()
    assert select_k(x, k_values=range(2, 8), min_k=2).best_k == 5
    assert select_k(x, k_values=range(2, 8), min_k=6).best_k >= 6
    with pytest.raises(ValueError):
        select_k(x, k_values=range(2, 4), min_k=5)


def test_stability_high_on_clean_blobs():
    assert stability(_blobs(), 5) > 0.9


def test_name_clusters_unique_and_matches_prototypes():
    rows = []
    for label, (r, fm) in enumerate(PROTOTYPES.values()):
        rows += [{"r_score": r, "f_score": fm, "m_score": fm, "label": label}] * 3
    df = pd.DataFrame(rows)
    names = name_clusters(df, df["label"].to_numpy())
    assert list(names.values()) == list(PROTOTYPES)


def test_name_clusters_more_clusters_than_prototypes_gets_suffix():
    pts = [(5, 5), (4.9, 4.9), (1, 1), (4, 1.5), (2, 4), (3, 3), (4, 4)]
    df = pd.DataFrame([{"r_score": r, "f_score": f, "m_score": f} for r, f in pts])
    names = name_clusters(df, np.arange(len(pts)))
    assert len(set(names.values())) == len(pts)
    assert any(n.endswith(" 2") for n in names.values())


def test_profiles_shares_sum_to_100():
    rfm = pd.DataFrame(
        {
            "recency": [1, 2, 300, 400],
            "frequency": [10, 8, 1, 2],
            "monetary": [900.0, 700.0, 50.0, 50.0],
            "segment": ["Champions", "Champions", "Lost", "Lost"],
        }
    )
    prof = segment_profiles(rfm)
    assert prof.index.tolist() == ["Champions", "Lost"]
    assert prof["customer_share_pct"].sum() == pytest.approx(100)
    assert prof.loc["Champions", "revenue_share_pct"] == pytest.approx(94.1)
    assert prof.loc["Champions", "avg_order_value_eur"] == pytest.approx(88.9)


def test_action_for_handles_suffix_and_unknown():
    assert action_for("Champions 2") == action_for("Champions")
    assert action_for("Something") == "Review manually."


def test_pipeline_end_to_end(tmp_path):
    result = run_pipeline(n_customers=600, seed=3)
    m = result.metrics
    assert m["customers"] == 600 and m["chosen_k"] >= 4
    assert result.customers["segment"].nunique() == m["chosen_k"]
    assert result.profiles["customers"].sum() == 600
    assert m["ari_vs_hidden_persona"] > 0.3
    paths = write_outputs(result, tmp_path)
    assert all(p.exists() for p in paths)
    assert json.loads((tmp_path / "metrics.json").read_text())["customers"] == 600
    assert "Segment profiles" in (tmp_path / "report.md").read_text()
