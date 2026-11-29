"""Cleaning, RFM feature computation, quintile scoring and rule-based segments."""

from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = {"invoice_no", "customer_id", "invoice_date", "quantity", "unit_price"}


def clean_transactions(tx: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that must not count towards customer value.

    Removes lines without a customer id, cancellations (invoice numbers starting
    with ``C`` or non-positive quantity) and non-positive prices, then adds a
    ``revenue`` column.
    """
    missing = REQUIRED_COLUMNS - set(tx.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    out = tx.dropna(subset=["customer_id"]).copy()
    out["invoice_no"] = out["invoice_no"].astype(str)
    is_cancel = out["invoice_no"].str.startswith("C") | (out["quantity"] <= 0)
    out = out[~is_cancel & (out["unit_price"] > 0)]
    out["customer_id"] = out["customer_id"].astype("int64")
    out["invoice_date"] = pd.to_datetime(out["invoice_date"])
    out["revenue"] = out["quantity"] * out["unit_price"]
    return out.reset_index(drop=True)


def compute_rfm(tx: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
    """Compute Recency (days), Frequency (distinct invoices) and Monetary (EUR).

    ``snapshot_date`` should be the day *after* the last observed purchase, so a
    purchase on the last day has recency 0 or more.
    """
    if (tx["invoice_date"] > snapshot_date).any():
        raise ValueError("transactions after snapshot_date")
    grouped = tx.groupby("customer_id")
    rfm = pd.DataFrame(
        {
            "recency": (snapshot_date - grouped["invoice_date"].max()).dt.days,
            "frequency": grouped["invoice_no"].nunique(),
            "monetary": grouped["revenue"].sum().round(2),
        }
    )
    return rfm


def _quantile_score(values: pd.Series, q: int, ascending: bool) -> pd.Series:
    # rank first so ties (very common for frequency) do not break qcut bins
    ranks = values.rank(method="first", ascending=ascending)
    return pd.qcut(ranks, q=q, labels=list(range(1, q + 1))).astype(int)


def score_rfm(rfm: pd.DataFrame, q: int = 5) -> pd.DataFrame:
    """Add 1..q scores; higher is better for all three (low recency = high R)."""
    out = rfm.copy()
    out["r_score"] = _quantile_score(out["recency"], q, ascending=False)
    out["f_score"] = _quantile_score(out["frequency"], q, ascending=True)
    out["m_score"] = _quantile_score(out["monetary"], q, ascending=True)
    out["rfm_code"] = (
        out["r_score"].astype(str) + out["f_score"].astype(str) + out["m_score"].astype(str)
    )
    return out


def rule_segment(r: int, f: int) -> str:
    """Classic R x F grid used by marketing teams (5-point scores)."""
    if r >= 4 and f >= 4:
        return "Champions" if r == 5 else "Loyal Customers"
    if r == 3 and f >= 4:
        return "Loyal Customers"
    if r >= 4 and f in (2, 3):
        return "Potential Loyalists"
    if r == 5 and f == 1:
        return "New Customers"
    if r == 4 and f == 1:
        return "Promising"
    if r == 3 and f == 3:
        return "Need Attention"
    if r == 3 and f <= 2:
        return "About to Sleep"
    if r <= 2 and f == 5:
        return "Can't Lose Them"
    if r <= 2 and f in (3, 4):
        return "At Risk"
    return "Hibernating"


def assign_rule_segments(scored: pd.DataFrame) -> pd.DataFrame:
    """Attach the rule-based segment to a scored RFM table."""
    out = scored.copy()
    out["rule_segment"] = [
        rule_segment(r, f) for r, f in zip(out["r_score"], out["f_score"], strict=True)
    ]
    return out
