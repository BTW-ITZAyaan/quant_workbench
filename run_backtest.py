import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.providers import DataProvider
from factors.library import MultiFactorEngine, RegimeDetector
from backtest.engine import VectorizedBacktester, TransactionCostModel, calculate_performance_metrics
from backtest.walk_forward import WalkForwardValidator
from portfolio.optimizers import PortfolioOptimizer

def main():
    print("==================================================")
    print("🚀 QUANT RESEARCH WORKBENCH - FULL SUITE DEMO")
    print("==================================================")

    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "JNJ", "XOM", "JPM", "PG", "SPY"]
    print(f"📊 Downloading OHLCV history for {len(tickers)} core tickers...")
    prices = DataProvider.fetch_universe_data(tickers, start_date="2021-01-01")
    volume = DataProvider.fetch_volume(tickers, start_date="2021-01-01")

    # 1. Multi-Factor Alpha Composite
    print("⚡ Constructing Multi-Factor Alpha Model (Momentum + Volatility + Trend)...")
    weights_dict = {"momentum": 0.4, "low_vol": 0.3, "trend": 0.3}
    composite_z = MultiFactorEngine.composite_factor(prices, weights_dict)

    # 2. Market Regime Detection
    print("🔍 Detecting Macro Volatility & Trend Regimes on SPY...")
    spy_prices = prices["SPY"] if "SPY" in prices.columns else prices.iloc[:, 0]
    regimes = RegimeDetector.detect_regimes(spy_prices)
    latest_regime = regimes.iloc[-1]
    active_regime = [col for col in latest_regime.index if latest_regime[col]][0] if any(latest_regime) else "Unknown"
    print(f"💡 Active Market Regime: {active_regime}")

    # 3. Target Weights (Hierarchical Risk Parity vs Z-Score proportional)
    target_weights = composite_z.clip(lower=0.0)
    target_weights = target_weights.div(target_weights.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    target_weights = target_weights.resample('ME').last().reindex(prices.index).ffill().fillna(0.0)

    # 4. Standard Backtest
    print("📈 Running Standard Vectorized Backtest...")
    cost_model = TransactionCostModel(commission_bps=1.0, spread_bps=2.0)
    bt = VectorizedBacktester(initial_capital=1_000_000.0, cost_model=cost_model)
    res_standard = bt.run(prices, target_weights, volume)
    metrics_standard = calculate_performance_metrics(res_standard["returns"])

    # 5. Out-Of-Sample Walk-Forward Backtest
    print("🛡️ Running Walk-Forward Out-Of-Sample Validation (12M train / 3M test)...")
    def weight_builder(price_df):
        comp = MultiFactorEngine.composite_factor(price_df, weights_dict)
        w = comp.clip(lower=0.0)
        w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        return w.resample('ME').last().reindex(price_df.index).ffill().fillna(0.0)

    wf = WalkForwardValidator(train_months=12, test_months=3, cost_model=cost_model)
    res_wf = wf.run_walk_forward(prices, weight_builder, volume)
    metrics_wf = calculate_performance_metrics(res_wf["returns"]) if not res_wf["returns"].empty else {}

    print("\n" + "="*55)
    print("🏆 COMPARATIVE PERFORMANCE RESULTS")
    print("="*55)
    print(f"{'Metric':25s} | {'Standard':12s} | {'Walk-Forward (OOS)':18s}")
    print("-" * 58)
    for k in metrics_standard.keys():
        std_val = f"{metrics_standard[k]:,.2f}"
        wf_val = f"{metrics_wf.get(k, 0.0):,.2f}" if metrics_wf else "N/A"
        print(f"{k:25s} | {std_val:12s} | {wf_val:18s}")
    print("="*55)
    print(f"Final Standard Equity : ${res_standard['equity_curve'].iloc[-1]:,.2f}")
    if not res_wf['equity_curve'].empty:
        print(f"Final OOS Walk-Forward: ${res_wf['equity_curve'].iloc[-1]:,.2f}")
    print("="*55)

if __name__ == "__main__":
    main()
