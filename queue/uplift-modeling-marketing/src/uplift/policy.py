"""Turn uplift scores into a coupon targeting policy that maximises profit.

Economics of one customer (all in EUR):

* order margin            = ``margin_rate * basket``
* coupon (redeemed only if the customer orders) = ``coupon_value``
* contact cost (email/push, paid for everyone targeted) = ``contact_cost``

Incremental profit of targeting customer *i* instead of leaving them alone::

    p1 * (margin - coupon_value) - contact_cost - p0 * margin

Note that a "sure thing" (p0 ~ p1, high) produces a *loss* of roughly
``p1 * coupon_value`` - that is why response models burn budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CampaignEconomics:
    margin_rate: float = 0.35
    coupon_value: float = 5.0
    contact_cost: float = 0.15

    def treated_profit(self, converted: np.ndarray, basket: np.ndarray) -> np.ndarray:
        return converted * (self.margin_rate * basket - self.coupon_value) - self.contact_cost

    def control_profit(self, converted: np.ndarray, basket: np.ndarray) -> np.ndarray:
        return converted * self.margin_rate * basket

    def expected_incremental_profit(
        self, p0: np.ndarray, p1: np.ndarray, basket: np.ndarray
    ) -> np.ndarray:
        """Ground-truth incremental profit per customer (needs true p0/p1)."""
        margin = self.margin_rate * basket
        return p1 * (margin - self.coupon_value) - self.contact_cost - p0 * margin


def top_share_mask(score: np.ndarray, share: float) -> np.ndarray:
    """Boolean mask selecting the top ``share`` of customers by score."""
    if not 0.0 <= share <= 1.0:
        raise ValueError("share must be in [0, 1]")
    n_top = int(round(len(score) * share))
    mask = np.zeros(len(score), dtype=bool)
    mask[np.argsort(-np.asarray(score), kind="stable")[:n_top]] = True
    return mask


def observed_incremental_profit(
    mask: np.ndarray,
    treatment: np.ndarray,
    converted: np.ndarray,
    basket: np.ndarray,
    econ: CampaignEconomics,
) -> float:
    """RCT estimate of the incremental profit of targeting ``mask`` (in EUR, total).

    Within the targeted segment, the treated arm tells us what targeting earns and
    the control arm what doing nothing earns; their mean difference times the
    segment size is the incremental profit. Works without ground truth.
    """
    if mask.sum() == 0:
        return 0.0
    t = treatment[mask] == 1
    if t.sum() == 0 or (~t).sum() == 0:
        return float("nan")
    tp = econ.treated_profit(converted[mask][t], basket[mask][t]).mean()
    cp = econ.control_profit(converted[mask][~t], basket[mask][~t]).mean()
    return float(mask.sum() * (tp - cp))


def choose_share(
    score: np.ndarray,
    treatment: np.ndarray,
    converted: np.ndarray,
    basket: np.ndarray,
    econ: CampaignEconomics,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Pick the targeting share that maximises observed incremental profit.

    Run this on a validation split, then apply the chosen share on the test split.
    Returns (best share, profit at that share).
    """
    grid = np.round(np.linspace(0, 1, 21), 2) if grid is None else grid
    best_share, best_profit = 0.0, 0.0
    for share in grid:
        profit = observed_incremental_profit(
            top_share_mask(score, share), treatment, converted, basket, econ
        )
        if np.isfinite(profit) and profit > best_profit:
            best_share, best_profit = float(share), profit
    return best_share, best_profit
