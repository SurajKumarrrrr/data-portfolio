import math

import pytest
from scipy.stats import norm

from invsim.policy import (
    eoq,
    expected_undershoot,
    fill_rate_policy,
    lead_time_demand,
    naive_csl_policy,
    normal_loss,
    undershoot_policy,
    z_for_fill_rate,
)


def test_eoq_textbook_example():
    # D = 1200/yr, K = 100, h = 6  ->  sqrt(2*1200*100/6) = 200
    assert eoq(1200, 100, 6) == pytest.approx(200)
    assert eoq(0, 100, 6) == 1.0


def test_lead_time_demand_formula():
    mu, sigma = lead_time_demand(10, 3, 4, 1)
    assert mu == 40
    assert sigma == pytest.approx(math.sqrt(4 * 9 + 100 * 1))
    # deterministic lead time reduces to sqrt(L) * sigma_d
    assert lead_time_demand(10, 3, 4, 0)[1] == pytest.approx(6.0)


def test_normal_loss_known_values():
    assert normal_loss(0.0) == pytest.approx(norm.pdf(0))  # 0.3989
    assert normal_loss(2.0) == pytest.approx(0.00849, abs=1e-5)
    assert normal_loss(-3.0) == pytest.approx(3.0, abs=1e-3)


def test_z_for_fill_rate_roundtrip():
    z = z_for_fill_rate(0.98, q=200, sigma_l=50)
    assert 50 * normal_loss(z) == pytest.approx(0.02 * 200, rel=1e-6)
    # higher target -> higher z
    assert z_for_fill_rate(0.99, 200, 50) > z
    # large Q relative to sigma can give a negative safety factor
    assert z_for_fill_rate(0.90, 1000, 20) < 0


def test_naive_policy_carries_more_safety_stock_than_loss_policy():
    mu, sigma, q = 100.0, 30.0, 300.0
    naive = naive_csl_policy(mu, sigma, q, 0.95)
    loss = fill_rate_policy(mu, sigma, q, 0.95)
    assert naive.s == math.ceil(mu + norm.ppf(0.95) * sigma)
    assert loss.s < naive.s
    assert naive.q == loss.q == 300


def test_undershoot():
    # constant demand of 10/day -> crossing undershoot of 5 units on average
    assert expected_undershoot(10, 0) == pytest.approx(5)
    assert expected_undershoot(0, 0) == 0.0
    base = fill_rate_policy(100, 30, 300, 0.95)
    under = undershoot_policy(100, 30, 300, 0.95, mean_daily=10, std_daily=4)
    assert under.s == base.s + math.ceil((16 + 100) / 20)
