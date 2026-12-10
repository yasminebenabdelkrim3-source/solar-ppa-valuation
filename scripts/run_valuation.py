"""Run the full valuation and write results/summary.json + figures."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ppa import AssetConfig, MarketConfig, PPAConfig, hedge_analysis, simulate_scenarios, value_ppa
from ppa.hedging import forward_hedge_pnl
from ppa.valuation import buyer_pnl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-scenarios", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    market, asset = MarketConfig(), AssetConfig()
    ppa = PPAConfig(n_scenarios=args.n_scenarios, seed=args.seed)
    sc = simulate_scenarios(market, asset, ppa.n_scenarios, ppa.seed)

    base = value_ppa(sc, market, ppa)
    curtail = value_ppa(sc, market, replace(ppa, curtail_negative=True))
    hedge = hedge_analysis(sc, market, ppa, base.fair_strike)

    # Sensitivity of the fair price to cannibalisation
    sens = {}
    for beta in [0.0, 30.0, 60.0, 90.0, 120.0]:
        s = simulate_scenarios(replace(market, solar_beta=beta), asset, 200, ppa.seed)
        sens[beta] = value_ppa(s, market, ppa).fair_strike

    summary = {"base": base.to_dict(), "curtail_negative": curtail.to_dict(),
               "hedge": hedge.to_dict(), "fair_strike_vs_solar_beta": sens}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # --- Figures ---
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    hours = sc.index.hour.values
    summer = np.isin(sc.month, [5, 6, 7])
    prof_p = [sc.prices[:, summer & (hours == h)].mean() for h in range(24)]
    prof_q = [sc.production[:, summer & (hours == h)].mean() for h in range(24)]
    ax[0].plot(prof_p, color="#1f4e79", label="Mean price")
    ax[0].set_xlabel("Hour"); ax[0].set_ylabel("EUR/MWh"); ax[0].set_title("Summer: price vs production")
    ax2 = ax[0].twinx(); ax2.fill_between(range(24), prof_q, color="#f2a900", alpha=0.35, label="Production")
    ax2.set_ylabel("MWh")

    pnl = buyer_pnl(sc, market, ppa, base.fair_strike) / 1e6
    hedged = pnl + forward_hedge_pnl(sc, market, np.array(hedge.hedge_mw)) / 1e6
    ax[1].hist(pnl, bins=40, alpha=0.6, label="Unhedged", color="#1f4e79")
    ax[1].hist(hedged, bins=40, alpha=0.6, label="Baseload hedge", color="#c0504d")
    ax[1].set_title("Buyer P&L at the fair price (MEUR)"); ax[1].legend()

    labels = ["Baseload", "Profile cost", "Risk premium", "Risk-adj. strike"]
    vals = [base.baseload_price, -base.profile_cost, -base.risk_premium, base.risk_adjusted_strike]
    ax[2].bar(labels, vals, color=["#1f4e79", "#c0504d", "#c0504d", "#2e7d32"])
    ax[2].set_title("From baseload to PPA price (EUR/MWh)")
    for i, v in enumerate(vals):
        ax[2].text(i, v, f"{v:.1f}", ha="center", va="bottom" if v >= 0 else "top")
    fig.tight_layout(); fig.savefig(out / "ppa_overview.png", dpi=130)

    b = base
    print(f"Discounted baseload     : {b.baseload_price:7.2f} EUR/MWh")
    print(f"Capture price           : {b.capture_price:7.2f} EUR/MWh (capture rate {b.capture_rate:.1%})")
    print(f"Capture price P05-P95   : {b.capture_price_p05:7.2f} - {b.capture_price_p95:.2f}")
    print(f"Profile cost            : {b.profile_cost:7.2f} EUR/MWh")
    print(f"Fair strike             : {b.fair_strike:7.2f} EUR/MWh")
    print(f"Risk premium (CVaR)     : {b.risk_premium:7.2f} EUR/MWh -> risk-adjusted strike {b.risk_adjusted_strike:.2f}")
    print(f"Fair strike with negative-price clause: {curtail.fair_strike:.2f} EUR/MWh "
          f"(hours < 0: {b.negative_hours_share:.1%})")
    print(f"Baseload hedge: std {hedge.unhedged_std/1e6:.2f} -> {hedge.hedged_std/1e6:.2f} MEUR "
          f"(variance reduction {hedge.variance_reduction:.0%}), min-variance ratio {hedge.min_var_hedge_ratio:.2f}")
    print("Fair strike vs cannibalisation beta:", {k: round(v, 2) for k, v in sens.items()})


if __name__ == "__main__":
    main()
