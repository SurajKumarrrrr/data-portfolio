"""Analytic (s, Q) policy formulas: EOQ, lead-time demand and safety stock."""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq
from scipy.stats import norm


@dataclass(frozen=True)
class Policy:
    """Continuous-review (s, Q) policy: order Q units whenever inventory position <= s."""

    s: int
    q: int
    name: str = ""


def eoq(annual_demand: float, order_cost: float, holding_cost_year: float) -> float:
    """Economic order quantity sqrt(2DK/h)."""
    if annual_demand <= 0 or holding_cost_year <= 0:
        return 1.0
    return math.sqrt(2 * annual_demand * order_cost / holding_cost_year)


def lead_time_demand(
    mean_daily: float, std_daily: float, lt_mean: float, lt_std: float
) -> tuple[float, float]:
    """Mean and std of demand over a random lead time (independent daily demand)."""
    mu = mean_daily * lt_mean
    sigma = math.sqrt(lt_mean * std_daily**2 + mean_daily**2 * lt_std**2)
    return mu, sigma


def normal_loss(z: float) -> float:
    """Standard normal loss function G(z) = E[(Z - z)+]."""
    return float(norm.pdf(z) - z * norm.sf(z))


def z_for_fill_rate(fill_rate: float, q: float, sigma_l: float) -> float:
    """Safety factor z so that expected shortage per cycle sigma_L * G(z) = (1 - fill) * Q."""
    if sigma_l <= 0:
        return 0.0
    target = (1 - fill_rate) * q / sigma_l
    lo, hi = -5.0, 8.0
    if target >= normal_loss(lo):
        return lo
    if target <= normal_loss(hi):
        return hi
    return float(brentq(lambda z: normal_loss(z) - target, lo, hi))


def naive_csl_policy(mu_l: float, sigma_l: float, q: float, target: float) -> Policy:
    """The common shortcut: use the fill-rate target as a cycle service level, s = mu + z*sigma."""
    s = mu_l + norm.ppf(target) * sigma_l
    return Policy(s=math.ceil(s), q=max(1, round(q)), name="naive_csl")


def fill_rate_policy(mu_l: float, sigma_l: float, q: float, target: float) -> Policy:
    """Loss-function policy that targets a fill rate under a normal lead-time demand."""
    z = z_for_fill_rate(target, q, sigma_l)
    return Policy(s=math.ceil(mu_l + z * sigma_l), q=max(1, round(q)), name="loss_function")


def expected_undershoot(mean_daily: float, std_daily: float) -> float:
    """Mean amount by which a daily-reviewed position falls below s when it crosses it.

    Renewal-theory approximation E[D^2] / (2 E[D]). The textbook formulas assume the
    position hits s exactly, which is only true for continuous review with unit demand.
    """
    if mean_daily <= 0:
        return 0.0
    return (std_daily**2 + mean_daily**2) / (2 * mean_daily)


def undershoot_policy(
    mu_l: float, sigma_l: float, q: float, target: float, mean_daily: float, std_daily: float
) -> Policy:
    """Loss-function policy with s raised by the expected undershoot."""
    base = fill_rate_policy(mu_l, sigma_l, q, target)
    s = base.s + math.ceil(expected_undershoot(mean_daily, std_daily))
    return Policy(s=s, q=base.q, name="loss_undershoot")
