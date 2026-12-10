# Solar PPA Valuation & Risk

[![CI](https://github.com/yasminebenabdelkrim3-source/solar-ppa-valuation/actions/workflows/ci.yml/badge.svg)](https://github.com/yasminebenabdelkrim3-source/solar-ppa-valuation/actions/workflows/ci.yml)

**What is the fair price of a 50 MW pay-as-produced solar PPA in France, and how much risk does the buyer carry?**

This project prices a pay-as-produced solar Power Purchase Agreement (50 MW, southern France, delivery 2027),
explains the gap to the baseload price (cannibalisation, shape, volume) and measures the buyer's risk with and
without a hedge.

> **Illustrative market assumptions.** Every parameter tagged `[A]` in [`ppa/config.py`](ppa/config.py) is an
> assumption chosen to be plausible, not market data. The numbers below show what the model does; they are not a
> market quote. Calibration on real data is the next step (see [Roadmap](#roadmap)).

## Questions
1. What is the expected capture price of the plant, and its P05-P95 range?
2. How large is the profile cost (baseload minus capture price)?
3. What strike should the buyer offer, with a CVaR-based risk premium?
4. What is a "no payment when the price is negative" clause worth?
5. How much risk does a monthly baseload hedge remove, and what is left?

## Model
- **Hourly prices**: monthly forward × random monthly level shock + intraday shape + Ornstein-Uhlenbeck noise + decaying
  jumps − β × national solar fleet load factor (cannibalisation). Prices are then shifted so that each monthly average
  across scenarios equals the forward (consistency with the curve).
- **Production**: clear-sky solar geometry × daily AR(1) cloud factor. The same weather factor drives the national fleet
  and the asset (correlation 0.85), which creates the negative price / volume correlation. Scaled to a P50 yield of
  1,350 full-load hours with a 5 % annual volume uncertainty.
- **Valuation** (buyer side): fair strike = E[Σ DF·Q·P] / E[Σ DF·Q]; buyer P&L = Σ DF·Q·(P − K); VaR / CVaR at 5 %.
  Risk-adjusted strike = fair strike minus a discount that offsets 10 % of |CVaR|.
- **Hedge**: sell monthly baseload forwards at the expected monthly volume, then compute the minimum-variance hedge ratio.

## Results (500 scenarios, seed 42, default assumptions)

Produced by `python -m scripts.run_valuation --n-scenarios 500`; full output in
[`results/summary.json`](results/summary.json).

| Metric | Value |
|---|---|
| Discounted baseload price | 69.8 €/MWh |
| Capture price (capture rate) | 47.2 €/MWh (67.7 %) |
| Capture price P05-P95 | 42.6 to 51.8 €/MWh |
| Profile cost | 22.6 €/MWh |
| CVaR risk premium → risk-adjusted strike | 0.6 €/MWh → 46.6 €/MWh |
| Negative-price clause | fair strike 47.2 → 50.2 €/MWh (+3.0) |
| Monthly baseload hedge | P&L std 0.19 → 0.05 M€ (−94 % variance) |

Sensitivity of the fair strike to cannibalisation (β, €/MWh per unit of fleet load factor):

| β | 0 | 30 | 60 (base) | 90 | 120 |
|---|---|---|---|---|---|
| Fair strike (€/MWh) | 64.3 | 55.8 | 47.2 | 38.7 | 30.2 |

![Overview](results/ppa_overview.png)

**Reading.** Most of the discount to baseload comes from the profile: the plant produces when the whole solar fleet
does, when prices are lowest. A baseload hedge removes the level risk (most of the variance) but not the profile and
volume risk, which is what remains in the hedged P&L.

## Run it
```bash
pip install -r requirements.txt
python -m pytest -q                               # 5 tests
python -m scripts.run_valuation --n-scenarios 500 # ~5 s, writes results/
```

## Tests
- monthly average price matches the forward curve;
- simulated yield matches the P50 and there is no production at night;
- the fair strike gives a zero expected buyer P&L;
- stronger cannibalisation lowers the capture rate;
- the baseload hedge reduces the P&L variance.

## Roadmap
- [ ] Calibrate on real data: French day-ahead prices (ENTSO-E Transparency, 2019-2025), PV production (PVGIS, RTE éCO2mix).
- [ ] Replace the fixed β with a seasonal regression of price on solar and wind production.
- [ ] Multi-year horizon (10-15 year PPA) with a forward curve and solar fleet growth scenarios.
- [ ] Compare pay-as-produced, baseload and hybrid solar + battery PPAs.
- [ ] Backtest: strike offered at t vs capture price realised at t+1.

## Structure
```
ppa/config.py            assumptions (tagged [A])
ppa/simulation.py        joint price / production scenarios
ppa/valuation.py         fair strike, capture price, CVaR
ppa/hedging.py           baseload hedge and minimum-variance ratio
scripts/run_valuation.py full run -> results/summary.json, results/ppa_overview.png
tests/test_ppa.py
```

## License
MIT
