# ⚡ Quant Research Workbench

[![CI](https://github.com/BTW-ITZAyaan/quant_workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/BTW-ITZAyaan/quant_workbench/actions/workflows/ci.yml)

A Streamlit and Python workbench for researching equity factor strategies: backtesting with trading
costs, factor IC analysis, a LightGBM model, portfolio optimizers and walk-forward validation.

**Live app:** https://quant-workbench.streamlit.app/

## Features

- **Backtester**: positions drift between monthly rebalances; costs are commission + half-spread + volatility-scaled square-root market impact
- **Factors**: 12-1 momentum, 5-day reversal, low volatility, 50/200 trend, winsorised and z-scored
- **Factor lab**: rank IC on h-day forward returns, overlap-adjusted t-stat, IC decay, bucket spreads
- **ML model**: LightGBM on cross-sectionally demeaned 21-day returns, purged 60/20/20 split by date
- **Optimizers**: Risk Parity, Hierarchical Risk Parity, Black-Litterman with a view, capped Max Sharpe
- **Walk-forward**: picks a factor mix on 12 months, trades it on the next 3, stitched into one backtest
- **Benchmarks**: every backtest is shown against equal weight and SPY

## Quick start

```bash
pip install -r requirements.txt
python run_backtest.py            # live data from Yahoo Finance
python run_backtest.py --demo     # offline, synthetic data
streamlit run research/dashboard.py
```

Tests and lint:

```bash
pip install -r requirements-dev.txt
pytest -q && ruff check .
```

## Layout

```
backtest/    engine, costs, metrics, walk-forward
factors/     factor library, IC analysis, LightGBM model
portfolio/   optimizers, Black-Litterman
data/        Yahoo Finance loader and synthetic generator
research/    Streamlit dashboard
tests/       pytest suite, including lookahead and leakage checks
```

## Assumptions and limitations

- Trades fill at the close that produced the signal. Real fills would be later.
- The default universe is today's large caps, so results carry **survivorship bias**.
- A handful of assets is too few for reliable cross-sectional IC or ML conclusions.
- Long-only; idle cash earns nothing; no taxes or borrow costs.
- Walk-forward only selects among a few fixed mixes, and those mixes were designed with hindsight.

This is a research and learning project, not investment advice.

## Roadmap

- [ ] Larger, point-in-time universe
- [ ] Next-day execution option
- [ ] Paper trading (Alpaca)
- [ ] Experiment tracking
