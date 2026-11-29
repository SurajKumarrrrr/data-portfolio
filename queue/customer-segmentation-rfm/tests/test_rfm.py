import pandas as pd
import pytest

from rfm_segmentation.data import SNAPSHOT_DATE, generate_transactions
from rfm_segmentation.rfm import (
    assign_rule_segments,
    clean_transactions,
    compute_rfm,
    rule_segment,
    score_rfm,
)


def _tx() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "invoice_no": ["1", "1", "2", "C3", "4", "5", "6"],
            "customer_id": [1, 1, 1, 1, 2, None, 3],
            "invoice_date": pd.to_datetime(
                [
                    "2026-06-01",
                    "2026-06-01",
                    "2026-06-20",
                    "2026-06-21",
                    "2026-01-10",
                    "2026-06-01",
                    "2026-03-01",
                ]
            ),
            "quantity": [2, 1, 5, -5, 10, 1, 3],
            "unit_price": [10.0, 5.0, 2.0, 2.0, 1.0, 9.0, 0.0],
        }
    )


def test_clean_drops_cancellations_anonymous_and_zero_price():
    clean = clean_transactions(_tx())
    assert set(clean["invoice_no"]) == {"1", "2", "4"}
    assert clean["revenue"].tolist() == [20.0, 5.0, 10.0, 10.0]


def test_clean_requires_columns():
    with pytest.raises(ValueError, match="missing columns"):
        clean_transactions(_tx().drop(columns="unit_price"))


def test_compute_rfm_values():
    rfm = compute_rfm(clean_transactions(_tx()), pd.Timestamp("2026-07-01"))
    assert rfm.loc[1].tolist() == [11, 2, 35.0]
    assert rfm.loc[2].tolist() == [172, 1, 10.0]


def test_compute_rfm_rejects_future_transactions():
    with pytest.raises(ValueError, match="after snapshot"):
        compute_rfm(clean_transactions(_tx()), pd.Timestamp("2026-06-05"))


def test_scores_are_balanced_and_oriented():
    rfm = pd.DataFrame(
        {"recency": range(100), "frequency": [1] * 50 + list(range(50)), "monetary": range(100)}
    )
    scored = score_rfm(rfm)
    for col in ["r_score", "f_score", "m_score"]:
        assert scored[col].value_counts().tolist() == [20] * 5
    # lowest recency -> best R score
    assert scored.loc[0, "r_score"] == 5 and scored.loc[99, "r_score"] == 1
    assert scored.loc[99, "m_score"] == 5
    assert scored.loc[0, "rfm_code"] == "511"


@pytest.mark.parametrize(
    ("r", "f", "expected"),
    [
        (5, 5, "Champions"),
        (4, 4, "Loyal Customers"),
        (5, 1, "New Customers"),
        (1, 5, "Can't Lose Them"),
        (2, 3, "At Risk"),
        (1, 1, "Hibernating"),
        (3, 3, "Need Attention"),
    ],
)
def test_rule_segment(r, f, expected):
    assert rule_segment(r, f) == expected


def test_rule_segment_covers_full_grid():
    labels = {rule_segment(r, f) for r in range(1, 6) for f in range(1, 6)}
    assert len(labels) == 10


def test_generator_is_deterministic_and_dirty():
    a, pa = generate_transactions(n_customers=200, seed=7)
    b, _ = generate_transactions(n_customers=200, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert a["customer_id"].isna().any()
    assert a["invoice_no"].str.startswith("C").any()
    assert (a["unit_price"] == 0).any()
    assert len(pa) == 200
    assert (a["invoice_date"] <= SNAPSHOT_DATE).all()


def test_full_rfm_on_generated_data():
    tx, _ = generate_transactions(n_customers=300, seed=1)
    out = assign_rule_segments(score_rfm(compute_rfm(clean_transactions(tx), SNAPSHOT_DATE)))
    assert len(out) == 300
    assert (out["recency"] >= 0).all() and (out["monetary"] > 0).all()
