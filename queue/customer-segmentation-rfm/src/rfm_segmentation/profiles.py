"""Business-ready segment profiles and recommended actions."""

from __future__ import annotations

import pandas as pd

ACTIONS: dict[str, str] = {
    "Champions": "Reward and retain: early access, referral programme, no discounts needed.",
    "Loyal Regulars": "Upsell and cross-sell; loyalty points to move them towards Champions.",
    "New & Promising": "Onboarding journey: second-purchase incentive within 30 days.",
    "At-Risk High Value": "Win-back now: personal outreach, targeted voucher, ask for feedback.",
    "Drifting Occasionals": "Low-cost reactivation: seasonal campaigns, bundles.",
    "Lost": "Suppress from paid channels; one last low-cost win-back, then sunset.",
}


def action_for(segment: str) -> str:
    """Return the recommended action; numbered duplicates reuse the base name."""
    base = segment.rstrip("0123456789 ").strip()
    return ACTIONS.get(base, "Review manually.")


def segment_profiles(rfm: pd.DataFrame, segment_col: str = "segment") -> pd.DataFrame:
    """Aggregate customers into one row per segment.

    Columns: customer count and share, revenue and revenue share, medians of
    R/F/M, average order value and the recommended action. Sorted by revenue.
    """
    total_customers = len(rfm)
    total_revenue = rfm["monetary"].sum()
    g = rfm.groupby(segment_col)
    prof = pd.DataFrame(
        {
            "customers": g.size(),
            "revenue_eur": g["monetary"].sum().round(0),
            "median_recency_days": g["recency"].median(),
            "median_frequency": g["frequency"].median(),
            "median_monetary_eur": g["monetary"].median().round(0),
            "avg_order_value_eur": (g["monetary"].sum() / g["frequency"].sum()).round(1),
        }
    )
    prof["customer_share_pct"] = (100 * prof["customers"] / total_customers).round(1)
    prof["revenue_share_pct"] = (100 * prof["revenue_eur"] / total_revenue).round(1)
    prof["action"] = [action_for(s) for s in prof.index]
    cols = [
        "customers",
        "customer_share_pct",
        "revenue_eur",
        "revenue_share_pct",
        "median_recency_days",
        "median_frequency",
        "median_monetary_eur",
        "avg_order_value_eur",
        "action",
    ]
    return prof[cols].sort_values("revenue_eur", ascending=False)
