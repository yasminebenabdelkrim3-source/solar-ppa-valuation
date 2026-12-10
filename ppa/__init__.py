"""Valuation and risk of a pay-as-produced solar PPA on the French power market."""
from .config import MarketConfig, AssetConfig, PPAConfig
from .simulation import simulate_scenarios
from .valuation import value_ppa
from .hedging import hedge_analysis

__all__ = ["MarketConfig", "AssetConfig", "PPAConfig", "simulate_scenarios", "value_ppa", "hedge_analysis"]
