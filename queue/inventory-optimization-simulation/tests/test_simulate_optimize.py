import numpy as np
import pytest

from invsim.optimize import CostParams, min_s_for_fill_rate, optimise_policy
from invsim.pipeline import POLICY_ORDER, calibration, class_gap, policy_summary, run
from invsim.simulate import Scenario, bootstrap_demand, make_scenario, simulate_sq


def constant_scenario(demand=10, lead=3, days=200, reps=2, warmup=20):
    shape = (reps, days)
    return Scenario(
        demand=np.full(shape, float(demand)),
        lead_times=np.full(shape, lead, dtype=int),
        warmup=warmup,
    )


def test_deterministic_case_matches_hand_calculation():
    # d = 10/day, L = 3, s = 30 covers lead-time demand exactly -> never short.
    sc = constant_scenario()
    res = simulate_sq(sc, s=30, q=50, holding_cost_day=1.0, order_cost=100)
    assert res.fill_rate == pytest.approx(1.0)
    assert res.ready_rate == pytest.approx(1.0)
    # one order of 50 every 5 days -> 73 orders a year
    assert res.orders_per_year == pytest.approx(73, abs=2)
    # saw-tooth on hand between 0 and 50, measured end of day -> mean ~ 20
    assert 15 <= res.avg_on_hand <= 25
    assert res.ordering_cost_year == pytest.approx(res.orders_per_year * 100)


def test_reorder_point_below_lead_time_demand_causes_shortage():
    sc = constant_scenario()
    res = simulate_sq(sc, s=20, q=50, holding_cost_day=1.0, order_cost=100)
    # 10 units of each 50-unit cycle are short -> fill rate 80%
    assert res.fill_rate == pytest.approx(0.8, abs=0.01)
    assert res.avg_backorder > 0


def test_fill_rate_monotone_in_s_with_common_random_numbers():
    hist = np.random.default_rng(0).poisson(8, size=365)
    sc = make_scenario(hist, 5, 1.5, horizon=200, warmup=30, reps=50, seed=1)
    fills = [simulate_sq(sc, s, 60, 0.01, 50).fill_rate for s in range(0, 100, 10)]
    assert all(b >= a for a, b in zip(fills, fills[1:], strict=False))


def test_bootstrap_keeps_weekday_values():
    hist = np.tile(np.arange(7) * 10, 10)  # weekday d always has demand 10*d
    out = bootstrap_demand(hist, 21, 3, np.random.default_rng(0), start_dow=2)
    expected = ((2 + np.arange(21)) % 7) * 10
    assert (out == expected).all()


def test_scenario_validation():
    with pytest.raises(ValueError):
        Scenario(np.zeros((2, 5)), np.ones((2, 4), dtype=int))
    with pytest.raises(ValueError):
        Scenario(np.zeros((2, 5)), np.ones((2, 5), dtype=int), warmup=5)


def test_min_s_search_finds_boundary():
    hist = np.random.default_rng(3).poisson(12, size=365)
    sc = make_scenario(hist, 6, 1.0, horizon=250, warmup=30, reps=80, seed=4)
    costs = CostParams(0.02, 40)
    s, res, n = min_s_for_fill_rate(sc, q=80, target=0.95, costs=costs, s_start=10)
    assert res.fill_rate_lcb() >= 0.95
    below = simulate_sq(sc, s - 1, 80, costs.holding_cost_day, costs.order_cost)
    assert below.fill_rate_lcb() < 0.95
    assert n > 1
    # starting far above the answer gives the same s
    assert min_s_for_fill_rate(sc, 80, 0.95, costs, s_start=300)[0] == s


def test_optimise_policy_is_no_worse_than_eoq_only():
    hist = np.random.default_rng(5).poisson(20, size=365)
    sc = make_scenario(hist, 7, 2.0, horizon=200, warmup=30, reps=60, seed=6)
    costs = CostParams(0.05, 80)
    pol, res, _ = optimise_policy(sc, q_eoq=150, target=0.95, costs=costs, s_start=140)
    _, eoq_res, _ = min_s_for_fill_rate(sc, 150, 0.95, costs, s_start=140)
    assert res.total_cost_year <= eoq_res.total_cost_year + 1e-9
    assert res.fill_rate_lcb() >= 0.95
    assert pol.name == "simulation_opt"


def test_pipeline_small_run(tmp_path):
    skus, results = run(n_skus=6, reps=30, seed=1, warmup=28, out_dir=tmp_path)
    assert len(skus) == 6
    assert len(results) == 6 * 4 * 2
    assert (tmp_path / "summary.md").read_text().startswith("# Inventory policy study")
    summary = policy_summary(results, "monte_carlo")
    assert list(summary.index) == POLICY_ORDER
    assert summary.loc["naive_csl", "inventory_value"] >= summary.loc[
        "loss_function", "inventory_value"
    ]
    assert class_gap(results).shape[1] == 4
    assert calibration(results).between(0, 100).all()
