"""Model parameters.

Every default value is an ILLUSTRATIVE ASSUMPTION (tagged [A]), not market data.
They are meant to be replaced by a calibration on real data (ENTSO-E / EPEX for
prices, PVGIS for production).
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class MarketConfig:
    year: int = 2027
    # [A] Monthly French baseload forwards (EUR/MWh), Jan -> Dec
    forwards: np.ndarray = field(default_factory=lambda: np.array(
        [88, 82, 70, 58, 50, 52, 60, 58, 66, 76, 86, 92], dtype=float))
    # [A] Intraday hourly shape (morning / evening peaks), EUR/MWh around 0
    shape_amplitude: float = 12.0
    # [A] Hourly Ornstein-Uhlenbeck residual noise
    ou_kappa: float = 0.05        # mean reversion per hour (half-life ~14 h)
    ou_sigma: float = 6.0         # EUR/MWh per sqrt(hour)
    # [A] Jumps (short system stress events)
    jump_prob: float = 0.002      # hourly probability
    jump_mean: float = 80.0
    jump_std: float = 40.0
    jump_decay: float = 0.3       # hourly decay of a jump
    # [A] Cannibalisation: price drop per unit of national solar fleet load factor
    solar_beta: float = 60.0      # EUR/MWh for a fleet load factor of 1
    # [A] Random monthly level (level risk vs forward), relative std
    monthly_level_vol: float = 0.12
    discount_rate: float = 0.03


@dataclass
class AssetConfig:
    capacity_mw: float = 50.0
    latitude: float = 44.0                 # [A] southern France
    p50_full_load_hours: float = 1350.0    # [A] P50 yield (full-load hours / year)
    # Weather: daily AR(1) cloud factor shared by the fleet and the asset
    cloud_phi: float = 0.6
    cloud_sigma: float = 0.9
    asset_fleet_corr: float = 0.85         # [A] weather correlation asset / national fleet
    annual_volume_vol: float = 0.05        # [A] annual yield uncertainty


@dataclass
class PPAConfig:
    strike: float | None = None            # None -> compute the fair price
    curtail_negative: bool = False         # no payment when price < 0
    n_scenarios: int = 500
    seed: int = 42
    cvar_alpha: float = 0.05
