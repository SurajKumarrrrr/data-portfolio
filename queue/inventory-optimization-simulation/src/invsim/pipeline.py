"""End-to-end run: data -> classification -> analytic policies -> simulation -> backtest.

Year 1 of the synthetic history is used to estimate parameters and to drive the
Monte Carlo simulation. Year 2 is never seen by any policy and is used as a
backtest: each policy is replayed on the actual year-2 demand.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from invsim.classify import abc_classes, syntetos_boylan
from invsim.data import HOLDING_RATE_PER_YEAR, make_catalog, make_demand
from invsim.optimize import CostParams, optimise_policy
from invsim.policy import (
    Policy,
    eoq,
    fill_rate_policy,
    lead_time_demand,
    naive_csl_policy,
    undershoot_policy,
)
from invsim.simulate import (
    DAYS_PER_YEAR,
    Scenario,
    SimResult,
    make_scenario,
    sample_lead_times,
    simulate_sq,
)

FILL_TARGETS = {"A": 0.98, "B": 0.95, "C": 0.90}
POLICY_ORDER = ["naive_csl", "loss_function", "loss_undershoot", "simulation_opt"]


def backtest_scenario(
    actual: np.ndarray, lt_mean: float, lt_std: float, reps: int, warmup: int, seed: int
) -> Scenario:
    """Actual held-out demand path, repeated with `reps` different lead-time draws."""
    rng = np.random.default_rng(seed)
    demand = np.tile(np.asarray(actual, dtype=float), (reps, 1))
    leads = sample_lead_times(lt_mean, lt_std, demand.shape, rng)
    return Scenario(demand=demand, lead_times=leads, warmup=warmup)


def _row(sku: str, policy: Policy, kind: str, res: SimResult, unit_cost: float) -> dict:
    return {
        "sku": sku,
        "policy": policy.name,
        "eval": kind,
        "s": policy.s,
        "q": policy.q,
        "fill_rate": res.fill_rate,
        "fill_rate_p05": res.fill_rate_p05,
        "ready_rate": res.ready_rate,
        "avg_on_hand": res.avg_on_hand,
        "inventory_value": res.avg_on_hand * unit_cost,
        "orders_per_year": res.orders_per_year,
        "holding_cost_year": res.holding_cost_year,
        "ordering_cost_year": res.ordering_cost_year,
        "total_cost_year": res.total_cost_year,
    }


def run(
    n_skus: int = 40,
    reps: int = 300,
    seed: int = 42,
    warmup: int = 56,
    out_dir: Path | None = Path("reports"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full study. Returns (sku table, long results table)."""
    catalog = make_catalog(n_skus, seed)
    demand = make_demand(catalog, 2 * DAYS_PER_YEAR, seed)
    wide = demand.pivot(index="date", columns="sku", values="demand")
    train, test = wide.iloc[:DAYS_PER_YEAR], wide.iloc[DAYS_PER_YEAR:]

    skus = catalog.set_index("sku")
    skus["mean_daily"] = train.mean()
    skus["std_daily"] = train.std(ddof=1)
    skus["annual_value"] = skus["mean_daily"] * DAYS_PER_YEAR * skus["unit_cost"]
    skus["abc"] = abc_classes(skus["annual_value"])
    skus["sb_class"] = [syntetos_boylan(train[s].to_numpy()) for s in skus.index]
    skus["fill_target"] = skus["abc"].map(FILL_TARGETS)

    rows: list[dict] = []
    total_sims = 0
    for i, (sku, r) in enumerate(skus.iterrows()):
        h_year = r.unit_cost * HOLDING_RATE_PER_YEAR
        costs = CostParams(holding_cost_day=h_year / DAYS_PER_YEAR, order_cost=r.order_cost)
        q_eoq = eoq(r.mean_daily * DAYS_PER_YEAR, r.order_cost, h_year)
        mu_l, sigma_l = lead_time_demand(
            r.mean_daily, r.std_daily, r.lead_time_mean, r.lead_time_std
        )
        target = r.fill_target
        naive = naive_csl_policy(mu_l, sigma_l, q_eoq, target)
        loss = fill_rate_policy(mu_l, sigma_l, q_eoq, target)
        under = undershoot_policy(mu_l, sigma_l, q_eoq, target, r.mean_daily, r.std_daily)

        hist = train[sku].to_numpy()
        lt = (r.lead_time_mean, r.lead_time_std)
        # Separate random numbers for optimising and for evaluating, so the optimised
        # policy is not graded on the exact sample it was tuned on.
        opt_sc = make_scenario(hist, *lt, DAYS_PER_YEAR, warmup, reps, seed=seed * 1000 + i)
        eval_sc = make_scenario(hist, *lt, DAYS_PER_YEAR, warmup, reps, seed=seed * 2000 + i)
        bt_sc = backtest_scenario(test[sku].to_numpy(), *lt, 50, warmup, seed * 3000 + i)

        opt, _, n = optimise_policy(opt_sc, q_eoq, target, costs, s_start=loss.s)
        total_sims += n
        for pol in (naive, loss, under, opt):
            for kind, sc in (("monte_carlo", eval_sc), ("backtest", bt_sc)):
                res = simulate_sq(sc, pol.s, pol.q, costs.holding_cost_day, costs.order_cost)
                rows.append(_row(sku, pol, kind, res, r.unit_cost))

    results = pd.DataFrame(rows).merge(
        skus[["pattern", "abc", "sb_class", "fill_target"]], left_on="sku", right_index=True
    )
    results["meets_target"] = results["fill_rate"] >= results["fill_target"] - 1e-9
    results["within_1pp"] = results["fill_rate"] >= results["fill_target"] - 0.01
    skus.attrs["n_simulations"] = total_sims

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        skus.to_csv(out_dir / "skus.csv")
        results.to_csv(out_dir / "results.csv", index=False)
        (out_dir / "summary.md").write_text(render_summary(skus, results))
    return skus, results


def policy_summary(results: pd.DataFrame, kind: str) -> pd.DataFrame:
    """One row per policy: share of SKUs meeting target, inventory value and cost."""
    sub = results[results["eval"] == kind]
    g = sub.groupby("policy")
    out = pd.DataFrame(
        {
            "skus_meeting_target": g["meets_target"].mean() * 100,
            "skus_within_1pp": g["within_1pp"].mean() * 100,
            "mean_fill_rate": g["fill_rate"].mean() * 100,
            "inventory_value": g["inventory_value"].sum(),
            "holding_plus_ordering_cost": g["total_cost_year"].sum(),
        }
    )
    return out.reindex(POLICY_ORDER)


def class_gap(results: pd.DataFrame, kind: str = "monte_carlo") -> pd.DataFrame:
    """Mean (achieved - target) fill rate in percentage points by demand class and policy."""
    sub = results[results["eval"] == kind].copy()
    sub["gap_pp"] = (sub["fill_rate"] - sub["fill_target"]) * 100
    table = sub.pivot_table(index="sb_class", columns="policy", values="gap_pp", aggfunc="mean")
    counts = sub[sub["policy"] == "naive_csl"].groupby("sb_class").size()
    table.index = [f"{c} (n={counts[c]})" for c in table.index]
    table.index.name = "sb_class"
    return table[POLICY_ORDER]


def calibration(results: pd.DataFrame) -> pd.Series:
    """Share of SKUs whose backtest fill rate is at or above the simulated 5th percentile.

    If the simulation describes year-to-year variability correctly, this is about 95%.
    """
    key = ["sku", "policy"]
    mc = results[results["eval"] == "monte_carlo"].set_index(key)["fill_rate_p05"]
    bt = results[results["eval"] == "backtest"].set_index(key)["fill_rate"]
    inside = (bt >= mc).groupby(level="policy").mean() * 100
    return inside.reindex(POLICY_ORDER)


def render_summary(skus: pd.DataFrame, results: pd.DataFrame) -> str:
    agree = (skus["pattern"] == skus["sb_class"]).mean() * 100
    parts = [
        "# Inventory policy study (synthetic data)\n",
        f"SKUs: {len(skus)} | ABC: {skus['abc'].value_counts().sort_index().to_dict()} | "
        f"Syntetos-Boylan classes: {skus['sb_class'].value_counts().sort_index().to_dict()} | "
        f"class agrees with generator: {agree:.0f}% | "
        f"simulations in optimiser: {skus.attrs.get('n_simulations', 'n/a')}\n",
    ]
    for kind, title in (("monte_carlo", "Monte Carlo evaluation (fresh random numbers)"),
                        ("backtest", "Backtest on held-out year 2")):
        parts.append(f"\n## {title}\n\n")
        parts.append(policy_summary(results, kind).to_markdown(floatfmt=",.1f"))
        parts.append("\n")
    for kind in ("monte_carlo", "backtest"):
        parts.append(f"\n## Fill-rate gap vs target by demand class (pp, {kind})\n\n")
        parts.append(class_gap(results, kind).to_markdown(floatfmt="+.2f"))
        parts.append("\n")
    cal = calibration(results)
    parts.append("\n## Calibration: backtest fill rate >= simulated P5 (% of SKUs)\n\n")
    parts.append(" | ".join(f"{k}: {v:.1f}%" for k, v in cal.items()) + "\n")
    return "".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-skus", type=int, default=40)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=int, default=56)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    skus, results = run(args.n_skus, args.reps, args.seed, args.warmup, args.out)
    print(render_summary(skus, results))
    print(f"done in {time.perf_counter() - t0:.1f}s, reports in {args.out}/")


if __name__ == "__main__":
    main()
