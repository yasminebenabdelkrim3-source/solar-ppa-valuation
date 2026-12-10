"""Hedging the PPA with monthly baseload forwards.

The PPA buyer is long a solar profile. It sells monthly baseload forwards to
lock in the price level. It stays exposed to profile risk (hourly shape) and
volume risk, which a baseload product cannot hedge.
"""
from dataclasses import dataclass, asdict

import numpy as np

from .config import MarketConfig, PPAConfig
from .simulation import Scenarios
from .valuation import buyer_pnl, cvar, discount_factors, effective_volume


@dataclass
class HedgeResult:
    hedge_mw: list                 # baseload power sold per month (MW)
    unhedged_std: float
    hedged_std: float
    variance_reduction: float
    unhedged_cvar: float
    hedged_cvar: float
    min_var_hedge_ratio: float     # optimal multiplier of the naive volume
    min_var_std: float

    def to_dict(self):
        return asdict(self)


def forward_hedge_pnl(sc: Scenarios, market: MarketConfig, hedge_mw: np.ndarray) -> np.ndarray:
    """P&L of a baseload sale: sum_t DF_t * MW_m * (F_m - P_t)."""
    df = discount_factors(sc, market.discount_rate)
    mw_t = hedge_mw[sc.month]
    f_t = sc.forwards[sc.month]
    return ((mw_t * df)[None, :] * (f_t[None, :] - sc.prices)).sum(axis=1)


def hedge_analysis(sc: Scenarios, market: MarketConfig, ppa: PPAConfig, strike: float) -> HedgeResult:
    q = effective_volume(sc, ppa)
    hours_per_month = np.bincount(sc.month, minlength=12)
    exp_monthly_mwh = np.array([q[:, sc.month == m].sum(axis=1).mean() for m in range(12)])
    naive_mw = exp_monthly_mwh / hours_per_month  # baseload-equivalent volume

    pnl_ppa = buyer_pnl(sc, market, ppa, strike)
    pnl_hedge = forward_hedge_pnl(sc, market, naive_mw)
    hedged = pnl_ppa + pnl_hedge

    # Minimum-variance hedge ratio: h* = -cov(PPA, H) / var(H)
    h_star = float(-np.cov(pnl_ppa, pnl_hedge)[0, 1] / np.var(pnl_hedge, ddof=1))
    mv = pnl_ppa + h_star * pnl_hedge

    return HedgeResult(
        hedge_mw=[round(float(x), 2) for x in naive_mw],
        unhedged_std=float(pnl_ppa.std()),
        hedged_std=float(hedged.std()),
        variance_reduction=float(1 - hedged.var() / pnl_ppa.var()),
        unhedged_cvar=cvar(pnl_ppa, ppa.cvar_alpha),
        hedged_cvar=cvar(hedged, ppa.cvar_alpha),
        min_var_hedge_ratio=h_star,
        min_var_std=float(mv.std()),
    )
