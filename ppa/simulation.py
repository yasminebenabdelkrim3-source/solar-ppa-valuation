"""Joint simulation of hourly spot prices and solar production.

The key link is a shared weather factor: on a sunny day the national solar
fleet produces a lot, the price drops (cannibalisation) AND the asset produces
a lot. This is what creates the profile cost and the correlated volume risk.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import AssetConfig, MarketConfig


@dataclass
class Scenarios:
    index: pd.DatetimeIndex     # hourly timestamps (n_hours)
    month: np.ndarray           # month 0..11 for each hour
    prices: np.ndarray          # (n_scen, n_hours) EUR/MWh
    production: np.ndarray      # (n_scen, n_hours) MWh
    fleet_cf: np.ndarray        # (n_scen, n_hours) solar fleet load factor
    forwards: np.ndarray        # (12,) forwards used


def clear_sky_profile(index: pd.DatetimeIndex, latitude: float) -> np.ndarray:
    """Clear-sky load factor (simple geometric approximation)."""
    doy = index.dayofyear.values
    hour = index.hour.values + 0.5
    phi = np.radians(latitude)
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    hour_angle = np.radians(15 * (hour - 13.0))  # solar noon ~13:00 local time (assumption)
    sin_elev = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle)
    return np.clip(sin_elev, 0, None) ** 1.3


def intraday_shape(hours: np.ndarray, weekday: np.ndarray, amplitude: float) -> np.ndarray:
    """Non-solar price shape: peaks at 8:00 and 19:00, night trough, lower weekends."""
    morning = np.exp(-0.5 * ((hours - 8) / 1.5) ** 2)
    evening = np.exp(-0.5 * ((hours - 19) / 2.0) ** 2)
    night = np.exp(-0.5 * ((hours - 3) / 2.5) ** 2)
    shape = amplitude * (morning + 1.3 * evening - 1.0 * night)
    shape -= np.where(weekday >= 5, 0.4 * amplitude, 0.0)
    return shape


def _daily_cloud(rng, n_scen, n_days, phi, sigma):
    x = np.zeros((n_scen, n_days))
    eps = rng.standard_normal((n_scen, n_days))
    x[:, 0] = eps[:, 0] * sigma / np.sqrt(1 - phi**2)
    for d in range(1, n_days):
        x[:, d] = phi * x[:, d - 1] + sigma * eps[:, d]
    return x


def simulate_scenarios(market: MarketConfig, asset: AssetConfig, n_scen: int, seed: int) -> Scenarios:
    rng = np.random.default_rng(seed)
    index = pd.date_range(f"{market.year}-01-01", f"{market.year + 1}-01-01", freq="h", inclusive="left")
    n_h = len(index)
    month = index.month.values - 1
    day = (index.dayofyear.values - 1)
    n_days = day.max() + 1

    clear = clear_sky_profile(index, asset.latitude)

    # --- Weather: factor shared by fleet and asset ---
    z_fleet = _daily_cloud(rng, n_scen, n_days, asset.cloud_phi, asset.cloud_sigma)
    z_idio = _daily_cloud(rng, n_scen, n_days, asset.cloud_phi, asset.cloud_sigma)
    rho = asset.asset_fleet_corr
    z_asset = rho * z_fleet + np.sqrt(1 - rho**2) * z_idio
    clearness = lambda z: 0.25 + 0.75 / (1 + np.exp(-(z + 0.8)))  # in [0.25, 1]
    fleet_cf = clear[None, :] * clearness(z_fleet)[:, day]
    asset_cf = clear[None, :] * clearness(z_asset)[:, day]

    # Scale to the P50 yield and add annual volume uncertainty
    scale = asset.p50_full_load_hours / asset_cf.sum(axis=1).mean()
    vol_shock = np.exp(asset.annual_volume_vol * rng.standard_normal(n_scen) - 0.5 * asset.annual_volume_vol**2)
    production = asset.capacity_mw * asset_cf * scale * vol_shock[:, None]
    fleet_cf = fleet_cf / fleet_cf.max()

    # --- Prices ---
    shape = intraday_shape(index.hour.values, index.dayofweek.values, market.shape_amplitude)
    # Random monthly level (multiplicative, mean 1)
    lvl = np.exp(market.monthly_level_vol * rng.standard_normal((n_scen, 12)) - 0.5 * market.monthly_level_vol**2)
    base = market.forwards[month][None, :] * lvl[:, month] + shape[None, :]

    # Hourly OU + decaying jumps
    ou = np.zeros((n_scen, n_h))
    jumps = np.zeros((n_scen, n_h))
    eps = rng.standard_normal((n_scen, n_h))
    jump_hit = rng.random((n_scen, n_h)) < market.jump_prob
    jump_size = rng.normal(market.jump_mean, market.jump_std, (n_scen, n_h)) * jump_hit
    a = 1 - market.ou_kappa
    for t in range(1, n_h):
        ou[:, t] = a * ou[:, t - 1] + market.ou_sigma * eps[:, t]
        jumps[:, t] = (1 - market.jump_decay) * jumps[:, t - 1] + jump_size[:, t]

    prices = base + ou + jumps - market.solar_beta * fleet_cf

    # Martingale adjustment: the monthly baseload average (across scenarios)
    # must equal the forward -> consistency with the market curve.
    for m in range(12):
        cols = month == m
        prices[:, cols] += market.forwards[m] - prices[:, cols].mean()

    return Scenarios(index=index, month=month, prices=prices, production=production,
                     fleet_cf=fleet_cf, forwards=market.forwards.copy())
