import numpy as np
import pandas as pd
import pytest

from backtest.engine import (
    TransactionCostModel,
    VectorizedBacktester,
    calculate_performance_metrics,
)
from backtest.walk_forward import WalkForwardValidator
from data.providers import DataProvider
from factors.ic_analysis import ICAnalyzer
from factors.library import MultiFactorEngine, RegimeDetector
from factors.ml_alpha import HAS_LGBM, AlphaEnsemble, MLAlphaModel, PurgedTimeSeriesCV
from portfolio.black_litterman import BlackLittermanModel
from portfolio.optimizers import PortfolioOptimizer
from strategies import CANDIDATE_MIXES, candidate_strategies, factor_targets

TICKERS = [f"ASSET_{i}" for i in range(6)]


@pytest.fixture(scope="module")
def data():
    return DataProvider.synthetic(TICKERS, "2019-01-01", periods=1000)


@pytest.fixture(scope="module")
def prices(data):
    return data[0]


@pytest.fixture(scope="module")
def cov(prices):
    returns = prices.pct_change().dropna()
    return returns.cov() * 252


FREE = TransactionCostModel(commission_bps=0, spread_bps=0, impact_coeff=0)


def two_assets():
    return pd.DataFrame({"A": [100.0, 100, 200, 200], "B": [100.0, 100, 100, 100]},
                        index=pd.bdate_range("2024-01-01", periods=4))


# ── Engine ──
def test_signal_earns_only_from_next_day():
    px = two_assets()
    late = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=px.index[[2]])  # decided after the jump
    res = VectorizedBacktester(cost_model=FREE).run(px, late)
    assert res["equity_curve"].iloc[-1] == pytest.approx(1_000_000)


def test_weights_drift_between_rebalances():
    px = two_assets()
    target = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=px.index[[0]])
    res = VectorizedBacktester(cost_model=FREE).run(px, target)
    assert res["weights"].iloc[-1]["A"] == pytest.approx(2 / 3)
    assert res["turnover"].sum() == pytest.approx(1.0)


def test_cost_uses_half_of_full_spread():
    model = TransactionCostModel(commission_bps=1.0, spread_bps=4.0, impact_coeff=0)
    assert model.calculate_costs(1.0) == pytest.approx(3e-4)


def test_impact_grows_with_capital(data):
    px, volume = data
    targets = factor_targets(px, CANDIDATE_MIXES["Balanced"])
    small = VectorizedBacktester(1e5).run(px, targets, volume)["costs"].sum()
    large = VectorizedBacktester(1e9).run(px, targets, volume)["costs"].sum()
    assert large > small > 0


# ── Metrics ──
def test_losing_strategy_has_negative_calmar():
    m = calculate_performance_metrics(pd.Series([-0.01] * 100))
    assert m["Calmar Ratio"] < 0 and m["Sortino Ratio"] < 0


def test_first_day_loss_counts_as_drawdown():
    m = calculate_performance_metrics(pd.Series([-0.1, 0.0]))
    assert m["Max Drawdown (%)"] == pytest.approx(-10.0)


# ── Factors ──
@pytest.mark.parametrize("name", list(CANDIDATE_MIXES))
def test_targets_have_no_lookahead(prices, name):
    cut = prices.index[700]
    full = factor_targets(prices, CANDIDATE_MIXES[name])
    partial = factor_targets(prices.loc[:cut], CANDIDATE_MIXES[name])
    common = partial.index.intersection(full.index)
    pd.testing.assert_frame_equal(partial.loc[common], full.loc[common])


def test_rebalances_in_months_ending_on_a_weekend():
    dates = pd.bdate_range("2024-08-01", "2024-09-30")  # 31 Aug 2024 is a Saturday
    scores = pd.DataFrame({"A": 1.0, "B": -1.0}, index=dates)
    targets = MultiFactorEngine.monthly_targets(scores)
    assert list(targets.index) == [pd.Timestamp("2024-08-30"), pd.Timestamp("2024-09-30")]


def test_zero_factor_weights_stay_in_cash(prices):
    assert factor_targets(prices, {"momentum": 0.0}).empty


def test_regimes_unclassified_during_warmup(prices):
    regimes = RegimeDetector.detect_regimes(prices.iloc[:, 0])
    assert not regimes.iloc[:199].any().any()
    assert (regimes.sum(axis=1) <= 1).all()


# ── IC ──
def test_ic_uses_the_full_horizon_return(prices):
    perfect = prices.shift(-5) / prices - 1
    ic = ICAnalyzer.compute_ic(perfect, prices, horizon=5)
    assert ic.min() == pytest.approx(1.0)


def test_tstat_discounts_overlap():
    ic = pd.Series(np.random.default_rng(0).normal(0.05, 0.2, 500))
    one, many = ICAnalyzer.ic_summary(ic, 1), ICAnalyzer.ic_summary(ic, 25)
    assert many["IC t-stat"] == pytest.approx(one["IC t-stat"] / 5)


# ── ML ──
def test_purged_cv_leaves_a_gap(prices):
    X, _ = MLAlphaModel.build_dataset(prices)
    dates = X.index.get_level_values("date")
    unique = dates.unique()
    for train, test in PurgedTimeSeriesCV(n_splits=3, purge_days=21).split(X):
        gap = unique.get_loc(dates[test].min()) - unique.get_loc(dates[train].max())
        assert gap > 21


@pytest.mark.skipif(not HAS_LGBM, reason="LightGBM not available")
def test_ensemble_never_scores_in_sample_dates(data):
    px, volume = data
    composite = MultiFactorEngine.composite_factor(px, CANDIDATE_MIXES["Balanced"])
    ensemble = AlphaEnsemble().fit(px, volume)
    signal = ensemble.get_signal(px, composite, volume)
    end = ensemble.ml_model.train_end
    pd.testing.assert_frame_equal(signal.loc[:end], composite.loc[:end])


# ── Optimizers ──
def assert_valid(weights, cap=1.0):
    assert weights.sum() == pytest.approx(1.0)
    assert (weights >= -1e-9).all() and (weights <= cap + 1e-6).all()


def test_risk_parity_equalises_risk(cov):
    w = PortfolioOptimizer.risk_parity(cov)
    contribution = w * (cov @ w)
    assert_valid(w)
    assert contribution.max() / contribution.min() == pytest.approx(1.0, abs=1e-3)


def test_max_sharpe_beats_equal_weight(prices, cov):
    mu = prices.pct_change().mean() * 252
    w = PortfolioOptimizer.max_sharpe(mu, cov, max_weight=0.35)
    assert_valid(w, 0.35)

    def sharpe(x):
        return (x @ mu - 0.02) / np.sqrt(x @ cov @ x)

    assert sharpe(w) >= sharpe(pd.Series(1 / len(mu), index=mu.index)) - 1e-9


def test_max_sharpe_with_all_negative_returns(cov):
    assert_valid(PortfolioOptimizer.max_sharpe(pd.Series(-0.1, index=cov.index), cov), 0.35)


def test_hrp(prices):
    assert_valid(PortfolioOptimizer.hierarchical_risk_parity(prices.pct_change().dropna()))


def test_black_litterman_respects_cap_and_views(cov):
    model = BlackLittermanModel(max_weight=0.25)
    base = model.run(cov)
    viewed = model.run(cov, views={"up": (["ASSET_0"], 0.5), "ignored": (["NOPE"], 0.1)})
    assert_valid(base["weights"], 0.25)
    assert_valid(viewed["weights"], 0.25)
    assert viewed["posterior_returns"]["ASSET_0"] > base["posterior_returns"]["ASSET_0"]


# ── Walk-forward ──
def test_walk_forward_selects_out_of_sample(data):
    px, volume = data
    res = WalkForwardValidator().run_walk_forward(px, candidate_strategies(), volume)
    assert res["returns"].index.min() > px.index[0] + pd.DateOffset(months=12)
    assert res["returns"].index.is_unique
    assert set(res["selections"]["Selected"]) <= set(CANDIDATE_MIXES)


def test_walk_forward_ignores_future_prices(prices):
    cut = prices.index[700]
    wf = WalkForwardValidator()
    full = wf.run_walk_forward(prices, candidate_strategies())["returns"]
    shocked = prices.copy()
    shocked.loc[shocked.index > cut] *= np.linspace(1, 3, (shocked.index > cut).sum())[:, None]
    again = wf.run_walk_forward(shocked, candidate_strategies())["returns"]
    pd.testing.assert_series_equal(full.loc[:cut], again.loc[:cut])


# ── Data loader (Yahoo response mocked; no network) ──
def test_fetch_drops_failed_tickers(monkeypatch):
    columns = pd.MultiIndex.from_product([["Close", "Volume"], ["AAA", "BAD"]])
    frame = pd.DataFrame([[1.0, np.nan, 10, np.nan]] * 3, index=pd.bdate_range("2024-01-01", periods=3),
                         columns=columns)
    monkeypatch.setattr("data.providers.yf.download", lambda *a, **k: frame)
    prices, volume = DataProvider.fetch(["AAA", "BAD"])
    assert list(prices.columns) == list(volume.columns) == ["AAA"]
