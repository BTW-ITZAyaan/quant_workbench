# ⚡ Quant Research Workbench

Institutional-grade **quantitative finance research platform**: vectorized backtesting, factor research, machine-learning alpha, and portfolio optimization — the exact skill set systematic trading firms and hedge funds hire for.

## Features

- **Backtesting Engine** — Vectorized, multi-asset, realistic transaction costs (commission + half-spread + square-root market impact)
- **Factor Library** — Momentum (12-1), Short-Term Reversal, Low-Volatility, Trend-Following with z-score normalization & winsorization, blended into a composite alpha signal
- **IC Research Lab** — Spearman Information Coefficient analysis: IC mean/IR/t-stat, IC decay across horizons (1d→63d), quintile long-short spreads, factor crowding proxy
- **ML Alpha (LightGBM)** — Gradient-boosted trees on a flattened (date × ticker) feature panel predicting 21-day forward returns; chronological train/validation split, early stopping, purged time-series CV; blended with rule-based factors in an ensemble
- **Portfolio Optimization** — Max Sharpe Mean-Variance, Hierarchical Risk Parity (HRP), Risk Parity, **Black-Litterman** with custom investor views, Equal Weight
- **Market Regime Detection** — Trend × Volatility state machine (Bull/Bear × Low/High Vol)
- **Walk-Forward Validation** — Rolling 12M-train / 3M-test out-of-sample backtests with no lookahead
- **Research Dashboard** — Interactive Streamlit app: 6 tabs (Backtest, Factor Lab, ML Alpha, Optimizer, Regime, Walk-Forward)
- **Testing** — Pytest suite (11 tests) covering engine, factors, IC, optimizers, and walk-forward structure

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run full multi-factor backtest + walk-forward comparison
python run_backtest.py

# Launch interactive research dashboard
streamlit run research/dashboard.py
```

## Architecture

```
quant-workbench/
├── backtest/       # Vectorized engine, cost models, performance metrics, walk-forward
├── factors/        # Factor library, IC analysis, ML alpha (LightGBM)
├── portfolio/      # MV/HRP/Risk-Parity optimizers, Black-Litterman
├── data/           # yfinance data provider
├── research/       # Streamlit dashboard (6 research tabs)
└── tests/          # Pytest suite
```

## Methodology Highlights

- **No lookahead**: signal weights are lagged one period before execution; walk-forward windows use only data up to each split point
- **No curve-fitting**: ML validation is chronological (never shuffled); purged CV inserts a gap equal to the forward-return horizon to kill target leakage
- **Cost realism**: per-trade costs = commission + half-spread + √(trade size / ADV) market impact
- **Factor hygiene**: cross-sectional winsorization (3σ) + z-score normalization on every rebalance date

## Roadmap

- [x] IC decay & quintile analysis
- [x] Walk-forward validation framework
- [x] Black-Litterman optimizer
- [x] ML alpha signals (LightGBM)
- [ ] Live paper trading (Alpaca)
- [ ] MLflow experiment tracking
