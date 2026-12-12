import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backtest.engine import TransactionCostModel, VectorizedBacktester, calculate_performance_metrics
from backtest.walk_forward import WalkForwardValidator
from factors.library import MultiFactorEngine, RegimeDetector
from factors.ic_analysis import ICAnalyzer
from factors.ml_alpha import MLAlphaModel
from portfolio.optimizers import PortfolioOptimizer
from portfolio.black_litterman import BlackLittermanModel

@pytest.fixture
def synthetic_prices():
    """Generate synthetic geometric brownian motion prices for 5 assets over 3 years."""
    np.random.seed(42)
    dates = pd.date_range("2021-01-01", periods=756, freq="B")
    n_assets = 5
    drift = np.linspace(0.0002, 0.0008, n_assets)
    vol = np.linspace(0.01, 0.02, n_assets)

    rets = np.random.normal(drift, vol, size=(len(dates), n_assets))
    price_paths = 100 * np.exp(np.cumsum(rets, axis=0))

    return pd.DataFrame(price_paths, index=dates, columns=[f"ASSET_{i}" for i in range(n_assets)])

def test_transaction_costs_positive():
    model = TransactionCostModel(commission_bps=10.0, spread_bps=20.0)
    turnover = pd.DataFrame([[0.1, -0.1], [0.2, -0.2]])
    prices = pd.DataFrame([[100.0, 50.0], [105.0, 48.0]])
    costs = model.calculate_costs(turnover, prices)
    assert not costs.empty
    assert (costs >= 0.0).all().all()

def test_backtester_shape(synthetic_prices):
    weights = pd.DataFrame(
        1.0 / 5, index=synthetic_prices.index, columns=synthetic_prices.columns
    )
    bt = VectorizedBacktester(initial_capital=100000.0)
    res = bt.run(synthetic_prices, weights)
    assert "equity_curve" in res
    assert len(res["equity_curve"]) == len(synthetic_prices)
    assert res["equity_curve"].iloc[-1] > 0

def test_metrics_sharpe():
    returns = pd.Series([0.01, -0.005, 0.02, 0.003, -0.01] * 50)
    metrics = calculate_performance_metrics(returns)
    assert "Sharpe Ratio" in metrics
    assert "Max Drawdown (%)" in metrics
    assert metrics["Max Drawdown (%)"] <= 0

def test_momentum_factor(synthetic_prices):
    mom = MultiFactorEngine.momentum(synthetic_prices, lookback=126, skip=21)
    assert mom.shape == synthetic_prices.shape

def test_zscore_normalization():
    df = pd.DataFrame({
        "A": [1.0, 2.0, 3.0, 100.0],
        "B": [1.0, 2.0, 3.0, 4.0]
    })
    z = MultiFactorEngine.winsorize_zscore(df)
    assert abs(z.mean(axis=1).iloc[-1]) < 1.5

def test_composite_factor(synthetic_prices):
    weights = {"momentum": 0.5, "low_vol": 0.5}
    composite = MultiFactorEngine.composite_factor(synthetic_prices, weights)
    assert composite.shape == synthetic_prices.shape

def test_regime_detector(synthetic_prices):
    regimes = RegimeDetector.detect_regimes(synthetic_prices.iloc[:, 0])
    assert regimes.shape[0] == synthetic_prices.shape[0]
    assert (regimes.sum(axis=1) <= 1).all()

def test_hrp_optimizer(synthetic_prices):
    returns = synthetic_prices.pct_change().dropna()
    hrp = PortfolioOptimizer.hierarchical_risk_parity(returns)
    assert abs(hrp.sum() - 1.0) < 1e-6
    assert (hrp >= 0).all()

def test_walk_forward_structure(synthetic_prices):
    def simple_weights(price_df):
        mom = MultiFactorEngine.momentum(price_df, lookback=63, skip=5)
        w = mom.clip(lower=0.0)
        return w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    wf = WalkForwardValidator(train_months=12, test_months=3)
    res = wf.run_walk_forward(synthetic_prices, simple_weights)
    assert "returns" in res

def test_ic_analysis(synthetic_prices):
    mom = MultiFactorEngine.momentum(synthetic_prices, lookback=63, skip=5)
    fwd = synthetic_prices.pct_change(1)
    ic = ICAnalyzer.compute_ic(mom, fwd, horizon=1)
    summary = ICAnalyzer.ic_summary(ic)
    assert "IC Mean" in summary

def test_black_litterman(synthetic_prices):
    returns = synthetic_prices.pct_change().dropna()
    cov = returns.cov()
    bl = BlackLittermanModel()
    res = bl.run(cov)
    assert "weights" in res
    assert abs(res["weights"].sum() - 1.0) < 1e-6
