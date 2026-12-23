"""Simulation-based search for the cheapest (s, Q) that meets a fill-rate target."""

from __future__ import annotations

from dataclasses import dataclass

from invsim.policy import Policy
from invsim.simulate import Scenario, SimResult, simulate_sq

Q_MULTIPLIERS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


@dataclass(frozen=True)
class CostParams:
    holding_cost_day: float
    order_cost: float


def min_s_for_fill_rate(
    scenario: Scenario, q: int, target: float, costs: CostParams, s_start: int
) -> tuple[int, SimResult, int]:
    """Smallest integer s whose simulated mean fill rate reaches `target` with confidence.

    The check uses the one-sided 95% lower confidence bound of the mean fill rate
    (mean - 1.645 * standard error), so the chosen s still meets the target on a
    fresh sample instead of passing only on the sample it was tuned on.

    Brackets the answer by doubling steps from `s_start`, then bisects. With common
    random numbers the fill rate is monotone in s, so bisection is valid.
    Returns (s, result at s, number of simulations run).
    """
    n_sims = 0
    cache: dict[int, SimResult] = {}

    def ok(s: int) -> bool:
        return run(s).fill_rate_lcb() >= target

    def run(s: int) -> SimResult:
        nonlocal n_sims
        if s not in cache:
            cache[s] = simulate_sq(scenario, s, q, costs.holding_cost_day, costs.order_cost)
            n_sims += 1
        return cache[s]

    step = max(1, q // 4)
    lo, hi = s_start, s_start
    if ok(s_start):
        lo = s_start - step
        while ok(lo):
            hi, lo, step = lo, lo - step, step * 2
    else:
        hi = s_start + step
        while not ok(hi):
            lo, hi, step = hi, hi + step, step * 2
    # invariant: not ok(lo) and ok(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi, run(hi), n_sims


def optimise_policy(
    scenario: Scenario,
    q_eoq: float,
    target: float,
    costs: CostParams,
    s_start: int,
    q_multipliers: tuple[float, ...] = Q_MULTIPLIERS,
) -> tuple[Policy, SimResult, int]:
    """Grid over Q (multiples of EOQ); for each Q the minimal feasible s; keep cheapest."""
    best: tuple[Policy, SimResult] | None = None
    total_sims = 0
    for mult in q_multipliers:
        q = max(1, round(q_eoq * mult))
        s, res, n = min_s_for_fill_rate(scenario, q, target, costs, s_start)
        total_sims += n
        if best is None or res.total_cost_year < best[1].total_cost_year:
            best = (Policy(s=s, q=q, name="simulation_opt"), res)
    assert best is not None
    return best[0], best[1], total_sims
