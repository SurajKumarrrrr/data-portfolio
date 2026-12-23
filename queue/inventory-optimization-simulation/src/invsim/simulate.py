"""Vectorised Monte Carlo simulation of a daily-review (s, Q) policy with backorders.

All replications are simulated at once as NumPy arrays; the only Python loop is
over days. Demand paths and lead times are sampled up front, so different
policies can be evaluated on exactly the same random numbers (common random
numbers), which makes comparisons between policies far less noisy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class Scenario:
    """Pre-sampled randomness for one SKU: demand (reps, days) and lead times (reps, days)."""

    demand: np.ndarray
    lead_times: np.ndarray
    warmup: int = 0

    def __post_init__(self) -> None:
        if self.demand.shape != self.lead_times.shape:
            raise ValueError("demand and lead_times must have the same shape")
        if self.warmup >= self.demand.shape[1]:
            raise ValueError("warmup must be shorter than the horizon")


@dataclass(frozen=True)
class SimResult:
    """Averages over replications, measured after the warm-up period."""

    fill_rate: float
    fill_rate_se: float
    fill_rate_p05: float
    ready_rate: float
    avg_on_hand: float
    avg_backorder: float
    orders_per_year: float
    holding_cost_year: float
    ordering_cost_year: float

    def fill_rate_lcb(self, z: float = 1.645) -> float:
        """One-sided lower confidence bound of the mean fill rate."""
        return self.fill_rate - z * self.fill_rate_se

    @property
    def total_cost_year(self) -> float:
        return self.holding_cost_year + self.ordering_cost_year


def bootstrap_demand(
    history: np.ndarray, n_days: int, reps: int, rng: np.random.Generator, start_dow: int = 0
) -> np.ndarray:
    """Resample daily demand from history, keeping the weekday (weekday-matched bootstrap)."""
    history = np.asarray(history)
    hist_dow = np.arange(history.size) % 7
    pools = [history[hist_dow == d] for d in range(7)]
    out = np.empty((reps, n_days), dtype=float)
    for d in range(7):
        cols = np.flatnonzero((start_dow + np.arange(n_days)) % 7 == d)
        out[:, cols] = rng.choice(pools[d], size=(reps, cols.size), replace=True)
    return out


def sample_lead_times(
    lt_mean: float, lt_std: float, shape: tuple[int, int], rng: np.random.Generator
) -> np.ndarray:
    """Integer lead times in days from a rounded normal, at least 1 day."""
    return np.maximum(1, np.rint(rng.normal(lt_mean, lt_std, size=shape))).astype(int)


def make_scenario(
    history: np.ndarray,
    lt_mean: float,
    lt_std: float,
    horizon: int,
    warmup: int,
    reps: int,
    seed: int,
) -> Scenario:
    """Bootstrap demand and lead times for `warmup + horizon` days."""
    rng = np.random.default_rng(seed)
    n_days = warmup + horizon
    demand = bootstrap_demand(history, n_days, reps, rng)
    leads = sample_lead_times(lt_mean, lt_std, (reps, n_days), rng)
    return Scenario(demand=demand, lead_times=leads, warmup=warmup)


def simulate_sq(
    scenario: Scenario,
    s: int,
    q: int,
    holding_cost_day: float,
    order_cost: float,
) -> SimResult:
    """Simulate (s, Q) with daily review and full backordering.

    Event order each day: receive arrivals, serve demand (unmet demand is backordered),
    review inventory position and order n*Q units so that the position is above s.
    """
    if q < 1:
        raise ValueError("q must be >= 1")
    demand, leads, warmup = scenario.demand, scenario.lead_times, scenario.warmup
    reps, n_days = demand.shape
    arrivals = np.zeros((reps, n_days + int(leads.max()) + 2))
    net = np.full(reps, float(s + q))  # on hand minus backorders
    outstanding = np.zeros(reps)
    rows = np.arange(reps)

    tot_demand = np.zeros(reps)
    tot_short = np.zeros(reps)
    tot_on_hand = np.zeros(reps)
    tot_backorder = np.zeros(reps)
    stockout_days = np.zeros(reps)
    n_orders = np.zeros(reps)

    for t in range(n_days):
        arriving = arrivals[:, t]
        net += arriving
        outstanding -= arriving

        d = demand[:, t]
        short = np.maximum(d - np.maximum(net, 0.0), 0.0)
        net -= d

        position = net + outstanding
        need = position <= s
        placed = np.zeros(reps)
        if need.any():
            n = np.floor((s - position[need]) / q) + 1
            placed[need] = n
            idx = rows[need]
            # placed at the end of day t, usable from the start of day t + L + 1, so the
            # position must cover exactly L days of demand (matches the analytic formula)
            arrivals[idx, t + leads[idx, t] + 1] += n * q
            outstanding[need] += n * q

        if t >= warmup:
            tot_demand += d
            tot_short += short
            tot_on_hand += np.maximum(net, 0.0)
            tot_backorder += np.maximum(-net, 0.0)
            stockout_days += short > 0
            n_orders += placed > 0

    measured = n_days - warmup
    fill = np.where(tot_demand > 0, 1 - tot_short / np.maximum(tot_demand, 1e-12), 1.0)
    avg_on_hand = tot_on_hand / measured
    per_year = DAYS_PER_YEAR / measured
    return SimResult(
        fill_rate=float(fill.mean()),
        fill_rate_se=float(fill.std(ddof=1) / np.sqrt(reps)) if reps > 1 else 0.0,
        fill_rate_p05=float(np.quantile(fill, 0.05)),
        ready_rate=float(1 - (stockout_days / measured).mean()),
        avg_on_hand=float(avg_on_hand.mean()),
        avg_backorder=float((tot_backorder / measured).mean()),
        orders_per_year=float((n_orders * per_year).mean()),
        holding_cost_year=float((avg_on_hand * holding_cost_day * DAYS_PER_YEAR).mean()),
        ordering_cost_year=float((n_orders * per_year * order_cost).mean()),
    )
