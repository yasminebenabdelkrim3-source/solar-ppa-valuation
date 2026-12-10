"""Fair price, capture price, decomposition and risk of a pay-as-produced PPA.

Convention: BUYER (offtaker) side. The buyer receives the production Q_t, pays
the strike K and sells (or values) the energy at the spot price P_t:
    buyer P&L = sum_t DF_t * Q_t * (P_t - K)
The producer has the opposite P&L relative to a merchant sale.
"""
from dataclasses import dataclass, asdict

import numpy as np

from .config import MarketConfig, PPAConfig
from .simulation import Scenarios


def discount_factors(sc: Scenarios, rate: float) -> np.ndarray:
    t_years = (sc.index - sc.index[0]).total_seconds().values / (365.25 * 24 * 3600)
    return np.exp(-rate * t_years)


def cvar(x: np.ndarray, alpha: float) -> float:
    """Mean of the worst alpha % outcomes (losses = low values)."""
    q = np.quantile(x, alpha)
    return float(x[x <= q].mean())


@dataclass
class ValuationResult:
    baseload_price: float          # discounted average of the forwards (EUR/MWh)
    capture_price: float           # E[sum DF Q P] / E[sum DF Q]
    capture_rate: float            # capture / baseload
    profile_cost: float            # baseload - capture (cannibalisation + shape)
    fair_strike: float             # zero-value strike (= capture price, adjusted for the negative-price clause)
    risk_premium: float            # discount the buyer asks for to cover the CVaR
    risk_adjusted_strike: float
    strike_used: float
    expected_volume_mwh: float
    pnl_mean: float                # discounted buyer P&L at the strike used (EUR)
    pnl_std: float
    pnl_var: float                 # alpha quantile
    pnl_cvar: float
    negative_hours_share: float
    capture_price_p05: float
    capture_price_p95: float

    def to_dict(self):
        return asdict(self)


def effective_volume(sc: Scenarios, ppa: PPAConfig) -> np.ndarray:
    q = sc.production
    if ppa.curtail_negative:
        q = np.where(sc.prices < 0, 0.0, q)
    return q


def value_ppa(sc: Scenarios, market: MarketConfig, ppa: PPAConfig,
              risk_aversion_share: float = 0.10) -> ValuationResult:
    """risk_aversion_share: [A] the buyer asks for a discount that reduces its
    CVaR by this fraction of |CVaR| (a simple, transparent rule)."""
    df = discount_factors(sc, market.discount_rate)
    q = effective_volume(sc, ppa)
    p = sc.prices

    dq = q * df[None, :]
    vol_disc = dq.sum(axis=1)                    # per scenario
    rev_disc = (dq * p).sum(axis=1)
    capture_by_scen = rev_disc / vol_disc

    baseload = float((df * p.mean(axis=0)).sum() / df.sum())
    fair = float(rev_disc.mean() / vol_disc.mean())
    capture_raw = float((sc.production * df * p).sum() / (sc.production * df).sum())

    k = fair if ppa.strike is None else ppa.strike
    pnl = rev_disc - k * vol_disc
    c = cvar(pnl, ppa.cvar_alpha)
    premium = risk_aversion_share * abs(c) / vol_disc.mean()

    return ValuationResult(
        baseload_price=baseload,
        capture_price=capture_raw,
        capture_rate=capture_raw / baseload,
        profile_cost=baseload - capture_raw,
        fair_strike=fair,
        risk_premium=premium,
        risk_adjusted_strike=fair - premium,
        strike_used=k,
        expected_volume_mwh=float(q.sum(axis=1).mean()),
        pnl_mean=float(pnl.mean()),
        pnl_std=float(pnl.std()),
        pnl_var=float(np.quantile(pnl, ppa.cvar_alpha)),
        pnl_cvar=c,
        negative_hours_share=float((p < 0).mean()),
        capture_price_p05=float(np.quantile(capture_by_scen, 0.05)),
        capture_price_p95=float(np.quantile(capture_by_scen, 0.95)),
    )


def buyer_pnl(sc: Scenarios, market: MarketConfig, ppa: PPAConfig, strike: float) -> np.ndarray:
    df = discount_factors(sc, market.discount_rate)
    q = effective_volume(sc, ppa)
    return ((q * df[None, :]) * (sc.prices - strike)).sum(axis=1)
