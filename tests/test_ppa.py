import numpy as np
import pytest

from ppa import AssetConfig, MarketConfig, PPAConfig, hedge_analysis, simulate_scenarios, value_ppa
from ppa.valuation import buyer_pnl


@pytest.fixture(scope="module")
def setup():
    market, asset, ppa = MarketConfig(), AssetConfig(), PPAConfig(n_scenarios=60, seed=1)
    return market, asset, ppa, simulate_scenarios(market, asset, ppa.n_scenarios, ppa.seed)


def test_monthly_average_matches_forward(setup):
    market, _, _, sc = setup
    for m in range(12):
        assert sc.prices[:, sc.month == m].mean() == pytest.approx(market.forwards[m], abs=1e-6)


def test_production_matches_p50(setup):
    _, asset, _, sc = setup
    flh = sc.production.sum(axis=1).mean() / asset.capacity_mw
    assert flh == pytest.approx(asset.p50_full_load_hours, rel=0.03)
    assert (sc.production[:, sc.index.hour == 2] == 0).all()  # no production at night


def test_fair_strike_gives_zero_expected_pnl(setup):
    market, _, ppa, sc = setup
    res = value_ppa(sc, market, ppa)
    assert buyer_pnl(sc, market, ppa, res.fair_strike).mean() == pytest.approx(0, abs=1e-3)


def test_cannibalisation_lowers_capture_rate(setup):
    market, asset, ppa, _ = setup
    from dataclasses import replace
    low = value_ppa(simulate_scenarios(replace(market, solar_beta=0), asset, 60, 1), market, ppa)
    high = value_ppa(simulate_scenarios(replace(market, solar_beta=150), asset, 60, 1), market, ppa)
    assert high.capture_rate < low.capture_rate


def test_baseload_hedge_reduces_variance(setup):
    market, _, ppa, sc = setup
    res = value_ppa(sc, market, ppa)
    h = hedge_analysis(sc, market, ppa, res.fair_strike)
    assert h.hedged_std < h.unhedged_std
