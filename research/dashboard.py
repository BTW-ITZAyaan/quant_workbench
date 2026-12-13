import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backtest.engine import (  # noqa: E402
    TransactionCostModel,
    VectorizedBacktester,
    calculate_performance_metrics,
    trim_to_first_trade,
)
from backtest.walk_forward import WalkForwardValidator  # noqa: E402
from data.providers import DataProvider  # noqa: E402
from factors.ic_analysis import ICAnalyzer  # noqa: E402
from factors.library import MultiFactorEngine, RegimeDetector  # noqa: E402
from factors.ml_alpha import HAS_LGBM, MLAlphaModel  # noqa: E402
from portfolio.black_litterman import BlackLittermanModel  # noqa: E402
from portfolio.optimizers import PortfolioOptimizer  # noqa: E402
from strategies import candidate_strategies, factor_targets  # noqa: E402

BLUE, GREEN, RED, YELLOW, GREY = "#58A6FF", "#3FB950", "#F85149", "#D29922", "#8B949E"

st.set_page_config(page_title="Quant Workbench", page_icon="⚡", layout="wide")


@st.cache_data(ttl=3600, show_spinner="Fetching market data...")
def load_live(tickers, start):
    prices, volume = DataProvider.fetch(list(tickers), start)
    if len(prices) < 300:
        raise ValueError("Not enough data returned")  # raising keeps failures out of the cache
    return prices, volume


def load_data(tickers, start, demo):
    if not demo:
        try:
            return (*load_live(tickers, start), False)
        except Exception as error:  # network or provider failure
            st.warning(f"Live data is unavailable ({error}). Showing synthetic data instead.")
    return (*DataProvider.synthetic(list(tickers), start), True)


def chart(fig, title, height=340, **layout):
    fig.update_layout(title=title, height=height, margin=dict(l=40, r=20, t=50, b=30),
                      hovermode="x unified", legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1,
                                                         xanchor="right"), **layout)
    st.plotly_chart(fig, width="stretch")


def lines(series_by_name, title, **layout):
    fig = go.Figure()
    for (name, series), color in zip(series_by_name.items(), [BLUE, GREY, YELLOW, GREEN]):
        fig.add_trace(go.Scatter(x=series.index, y=series.values, name=name, line=dict(color=color, width=1.6)))
    chart(fig, title, **layout)


def metric_row(metrics, keys):
    for column, key in zip(st.columns(len(keys)), keys):
        suffix = "%" if "%" in key else ""
        column.metric(key.replace(" (%)", ""), f"{metrics[key]:.2f}{suffix}")


HEADLINE = ["CAGR (%)", "Volatility (%)", "Sharpe Ratio", "Sortino Ratio", "Max Drawdown (%)", "Calmar Ratio"]

# ── Sidebar ──
with st.sidebar:
    st.header("Universe")
    text = st.text_input("Tickers (comma separated)", "AAPL, MSFT, GOOGL, AMZN, JNJ, XOM, JPM, PG")
    benchmark_ticker = st.text_input("Benchmark", "SPY").strip().upper()
    start_date = st.date_input("Start date", value=pd.Timestamp("2019-01-01"),
                               max_value=pd.Timestamp.today() - pd.DateOffset(years=2))
    demo = st.toggle("Use synthetic demo data", value=False)
    st.header("Factor weights")
    mix = {
        "momentum": st.slider("Momentum (12-1)", 0.0, 1.0, 0.4, 0.05),
        "low_vol": st.slider("Low volatility (63d)", 0.0, 1.0, 0.3, 0.05),
        "trend": st.slider("Trend (50/200)", 0.0, 1.0, 0.3, 0.05),
        "reversal": st.slider("Short-term reversal (5d)", 0.0, 1.0, 0.0, 0.05),
    }
    st.header("Execution costs")
    commission = st.slider("Commission (bps)", 0.0, 5.0, 1.0, 0.5)
    spread = st.slider("Bid-ask spread (bps)", 0.0, 20.0, 2.0, 0.5, help="Each trade pays half.")
    capital = st.number_input("Capital ($)", 10_000, 1_000_000_000, 1_000_000, step=100_000,
                              help="Larger capital means more market impact.")

universe = list(dict.fromkeys(t.strip().upper() for t in text.split(",") if t.strip()))
universe = [t for t in universe if t != benchmark_ticker]
if len(universe) < 2 or not benchmark_ticker:
    st.error("Enter at least two tickers and a benchmark.")
    st.stop()

data, volume, is_synthetic = load_data(tuple(universe + [benchmark_ticker]), str(start_date), demo)

st.title("⚡ Quant Research Workbench")
if is_synthetic:
    st.error("**SYNTHETIC DEMO DATA.** Prices are random numbers, not market history.", icon="⚠️")
missing = [t for t in universe + [benchmark_ticker] if t not in data]
if missing:
    st.warning(f"No data for: {', '.join(missing)}")
prices = data[[t for t in universe if t in data]]
if prices.shape[1] < 2 or benchmark_ticker not in data:
    st.error("Need data for the benchmark and at least two tickers.")
    st.stop()
benchmark = data[benchmark_ticker]
volume = volume[prices.columns]
st.caption(f"{prices.shape[1]} assets · {prices.index[0]:%d %b %Y} to {prices.index[-1]:%d %b %Y} · "
           f"{'synthetic' if is_synthetic else 'Yahoo Finance daily closes'} · research tool, not investment advice")

costs = TransactionCostModel(commission_bps=commission, spread_bps=spread)
backtester = VectorizedBacktester(initial_capital=capital, cost_model=costs)
composite = MultiFactorEngine.composite_factor(prices, mix)
result = backtester.run(prices, factor_targets(prices, mix), volume)
strategy = trim_to_first_trade(result)

tabs = st.tabs(["Performance", "Factor Lab", "ML Alpha", "Optimizers", "Regimes", "Walk-Forward"])

with tabs[0]:
    if strategy.empty:
        st.info("No trades yet. Raise a factor weight or choose an earlier start date.")
    else:
        equal_targets = MultiFactorEngine.monthly_targets(prices.notna().astype(float))
        returns = {
            "Strategy": strategy,
            "Equal weight": backtester.run(prices, equal_targets, volume)["returns"].loc[strategy.index],
            benchmark_ticker: benchmark.pct_change().loc[strategy.index].fillna(0.0),
        }
        table = pd.DataFrame({name: calculate_performance_metrics(r) for name, r in returns.items()}).T
        metric_row(table.loc["Strategy"], HEADLINE)
        lines({n: capital * (1 + r).cumprod() for n, r in returns.items()}, "Equity ($), net of costs")
        st.dataframe(table.style.format("{:.2f}"), width="stretch")
        a, b = st.columns(2)
        a.metric("Total turnover", f"{result['turnover'].sum():.1f}x")
        b.metric("Sum of daily cost drag", f"{result['costs'].sum():.2%}")
        st.download_button("Download daily returns (CSV)", pd.DataFrame(returns).to_csv(), "returns.csv", "text/csv")
        st.caption("Fills at the signal day's close. The universe is chosen today, so it has survivorship bias.")

with tabs[1]:
    factors = {
        "Momentum (12-1)": MultiFactorEngine.momentum(prices),
        "Short-term reversal (5d)": MultiFactorEngine.short_term_reversal(prices),
        "Low volatility (63d)": MultiFactorEngine.low_volatility(prices),
        "Trend (50/200)": MultiFactorEngine.trend_following(prices),
        "Composite (sidebar weights)": composite.where(composite.ne(0).any(axis=1), axis=0),
    }
    left, right = st.columns([2, 1])
    name = left.selectbox("Factor", list(factors))
    horizon = right.select_slider("Forward horizon (days)", [1, 5, 10, 21, 42, 63], value=21)
    ic = ICAnalyzer.compute_ic(factors[name], prices, horizon)
    summary = ICAnalyzer.ic_summary(ic, horizon)
    metric_row(summary, ["IC Mean", "IC IR (ann.)", "IC t-stat", "IC % Positive"])
    st.caption(f"With only {prices.shape[1]} assets, cross-sectional IC is very noisy. |t| below 2 is weak evidence.")
    lines({"63-day average IC": ic.rolling(63).mean()}, f"Rolling rank IC: {name}, {horizon}d", height=300)
    left, right = st.columns(2)
    with left:
        decay = ICAnalyzer.ic_decay(factors[name], prices)
        chart(go.Figure(go.Bar(x=[f"{h}d" for h in decay.index], y=decay["IC Mean"],
                               marker_color=[GREEN if v > 0 else RED for v in decay["IC Mean"]])),
              "IC by horizon", height=300)
    with right:
        quantiles = ICAnalyzer.quantile_analysis(factors[name], prices, horizon, min(5, prices.shape[1]))
        if quantiles:
            means = quantiles["mean_returns"]["Mean Forward Return"] * 100
            chart(go.Figure(go.Bar(x=means.index, y=means.values, marker_color=BLUE)),
                  f"Mean {horizon}d return by factor bucket (%)", height=300)
            st.caption(f"Top minus bottom: {quantiles['long_short_spread']:.2%} per {horizon} days")

with tabs[2]:
    st.write("LightGBM predicts each asset's 21-day return relative to the universe. "
             "Dates are split 60/20/20 with a 21-day purge; the metrics below come from the untouched final 20%.")
    key = (tuple(prices.columns), str(prices.index[0]), str(prices.index[-1]), is_synthetic)
    if not HAS_LGBM:
        st.error("LightGBM is not available on this machine.")
    elif st.button("Train model", type="primary"):
        try:
            with st.spinner("Training..."):
                model = MLAlphaModel()
                model.train(*MLAlphaModel.build_dataset(prices, model.horizon, volume))
                st.session_state["ml"] = (key, model)
        except ValueError as error:
            st.warning(str(error))
    if st.session_state.get("ml", (None,))[0] == key:
        model = st.session_state["ml"][1]
        m = model.validation_metrics
        a, b, c, d = st.columns(4)
        a.metric("Test rank IC", f"{m['Test Rank IC']:.3f}")
        b.metric("Test IC t-stat", f"{m['Test IC t-stat']:.2f}")
        c.metric("Train / test rows", f"{m['Train Samples']:,} / {m['Test Samples']:,}")
        d.metric("Trees used", m["Best Iteration"])
        importance = model.feature_importance().iloc[::-1]
        chart(go.Figure(go.Bar(x=importance.values, y=importance.index, orientation="h", marker_color=BLUE)),
              "Feature importance (split count)")

with tabs[3]:
    window = st.slider("Estimation window (days)", 126, 504, 252, 21)
    recent = prices.pct_change(fill_method=None).tail(window).dropna(axis=1)
    cap = st.slider("Max weight per asset (Black-Litterman and Max Sharpe)", 0.1, 1.0, 0.35, 0.05)
    if recent.shape[1] < 2:
        st.warning("Not enough complete history in this window.")
    else:
        cov, mu = recent.cov() * 252, recent.mean() * 252
        methods = {
            "Equal weight": lambda: pd.Series(1 / len(cov), index=cov.index),
            "Risk parity": lambda: PortfolioOptimizer.risk_parity(cov),
            "HRP": lambda: PortfolioOptimizer.hierarchical_risk_parity(recent),
            "Black-Litterman": None,
            "Max Sharpe": lambda: PortfolioOptimizer.max_sharpe(mu, cov, cap),
        }
        st.markdown("**Black-Litterman view** (optional)")
        a, b = st.columns(2)
        asset = a.selectbox("Asset", ["No view"] + list(cov.index))
        view = b.slider("Expected annual return (%)", -30, 50, 10) / 100
        views = {} if asset == "No view" else {"view": ([asset], view)}
        methods["Black-Litterman"] = lambda: BlackLittermanModel(max_weight=cap).run(cov, views=views)["weights"]
        weights = {}
        for label, method in methods.items():
            try:
                weights[label] = method()
            except Exception as error:  # solver failure: report it, never substitute another method
                st.warning(f"{label}: {error}")
        fig = go.Figure([go.Bar(name=n, x=w.reindex(cov.index).index, y=w.reindex(cov.index) * 100)
                         for n, w in weights.items()])
        chart(fig, "Weights (%)", height=380, barmode="group")
        st.dataframe((pd.DataFrame(weights) * 100).style.format("{:.1f}%"), width="stretch")
        st.caption("In-sample estimates on the window above; they are not a performance forecast.")

with tabs[4]:
    regimes = RegimeDetector.detect_regimes(benchmark)
    latest = regimes.iloc[-1]
    st.subheader(f"Current regime: {latest.idxmax().replace('_', ' ') if latest.any() else 'Not enough history'}")
    st.caption(f"{benchmark_ticker}: price vs 200-day average, and 63-day volatility vs its 1-year median.")
    wealth = (1 + strategy).cumprod()
    if not wealth.empty:
        drawdown = (wealth / wealth.cummax().clip(lower=1) - 1) * 100
        chart(go.Figure(go.Scatter(x=drawdown.index, y=drawdown, fill="tozeroy", line=dict(color=RED))),
              "Strategy drawdown (%)")
        classified = regimes[regimes.any(axis=1)]
        labels = classified.idxmax(axis=1).reindex(strategy.index).shift(1)  # regime known before the day
        by_regime = strategy.groupby(labels).agg(["count", "mean", "std"])
        if not by_regime.empty:
            by_regime = pd.DataFrame({"Days": by_regime["count"],
                                      "Annualised return (%)": by_regime["mean"] * 25200,
                                      "Annualised volatility (%)": by_regime["std"] * 252**0.5 * 100})
            st.dataframe(by_regime.style.format("{:.1f}"), width="stretch")

with tabs[5]:
    st.write("Every 3 months, the factor mix with the best Sharpe over the previous 12 months is chosen "
             "(your sidebar mix is one candidate), then traded on the next 3 months.")
    if st.button("Run walk-forward", type="primary"):
        with st.spinner("Running..."):
            extra = {"Your sidebar mix": mix} if sum(mix.values()) > 0 else {}
            walk = WalkForwardValidator(cost_model=costs).run_walk_forward(prices, candidate_strategies(extra), volume)
        if walk["returns"].empty:
            st.warning("Not enough history. Choose an earlier start date.")
        else:
            oos = walk["returns"]
            metric_row(calculate_performance_metrics(oos), HEADLINE)
            lines({"Walk-forward": capital * (1 + oos).cumprod(),
                   benchmark_ticker: capital * (1 + benchmark.pct_change().loc[oos.index].fillna(0)).cumprod()},
                  "Out-of-sample equity ($)")
            st.dataframe(walk["selections"], width="stretch", hide_index=True)
