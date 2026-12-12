import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.providers import DataProvider
from factors.library import MultiFactorEngine, RegimeDetector
from factors.ic_analysis import ICAnalyzer
from backtest.engine import VectorizedBacktester, TransactionCostModel, calculate_performance_metrics
from backtest.walk_forward import WalkForwardValidator
from portfolio.optimizers import PortfolioOptimizer
from portfolio.black_litterman import BlackLittermanModel

try:
    from factors.ml_alpha import MLAlphaModel, AlphaEnsemble
    HAS_ML = True
except ImportError:
    HAS_ML = False

st.set_page_config(page_title="Quant Research Workbench", page_icon="⚡", layout="wide")

st.title("⚡ Quant Research Workbench")
st.markdown("Institutional Multi-Factor Engine, IC Research Lab, ML Alpha, Regime Detection, Portfolio Optimizers & Walk-Forward Validation.")

# Sidebar Configuration
st.sidebar.header("🛠️ Strategy & Data Config")
ticker_input = st.sidebar.text_input("Universe Tickers", "AAPL, MSFT, GOOGL, AMZN, JNJ, XOM, JPM, PG, SPY")
tickers = [t.strip().upper() for t in ticker_input.split(",")]
start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2021-01-01"))

st.sidebar.subheader("Multi-Factor Alpha Weights")
w_mom = st.sidebar.slider("Momentum Weight", 0.0, 1.0, 0.4)
w_vol = st.sidebar.slider("Low Volatility Weight", 0.0, 1.0, 0.3)
w_trend = st.sidebar.slider("Trend Following Weight", 0.0, 1.0, 0.3)

st.sidebar.subheader("Trading Cost Frictions")
commission_bps = st.sidebar.slider("Commission (bps)", 0.0, 5.0, 1.0)
spread_bps = st.sidebar.slider("Spread (bps)", 0.0, 10.0, 2.0)

@st.cache_data
def load_market_data(tickers, start_date):
    prices = DataProvider.fetch_universe_data(tickers, start_date=str(start_date))
    volume = DataProvider.fetch_volume(tickers, start_date=str(start_date))
    return prices, volume

with st.spinner("Downloading OHLCV price history..."):
    prices, volume = load_market_data(tickers, start_date)

if prices.empty:
    st.error("No data fetched. Please check ticker symbols.")
else:
    # Compute Multi-Factor Signal
    factor_weights = {"momentum": w_mom, "low_vol": w_vol, "trend": w_trend}
    composite_z = MultiFactorEngine.composite_factor(prices, factor_weights)

    # Portfolio Construction
    target_weights = composite_z.clip(lower=0.0)
    target_weights = target_weights.div(target_weights.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    target_weights = target_weights.resample('ME').last().reindex(prices.index).ffill().fillna(0.0)

    # Run Backtest
    cost_model = TransactionCostModel(commission_bps=commission_bps, spread_bps=spread_bps)
    bt = VectorizedBacktester(initial_capital=1_000_000.0, cost_model=cost_model)
    res_std = bt.run(prices, target_weights, volume)
    metrics_std = calculate_performance_metrics(res_std["returns"])

    returns_df = prices.pct_change()

    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📈 Backtest Performance",
        "🧪 Factor Research Lab (IC)",
        "🤖 ML Alpha",
        "⚖️ Portfolio Optimizer",
        "🔍 Regime & Risk Analytics",
        "🛡️ Out-Of-Sample Walk-Forward"
    ])

    # ------------------------------------------------------------------
    with tab1:
        st.subheader("In-Sample Strategy Performance")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("CAGR", f"{metrics_std['CAGR (%)']:.2f}%")
        c2.metric("Sharpe Ratio", f"{metrics_std['Sharpe Ratio']:.2f}")
        c3.metric("Sortino Ratio", f"{metrics_std['Sortino Ratio']:.2f}")
        c4.metric("Max Drawdown", f"{metrics_std['Max Drawdown (%)']:.2f}%")
        c5.metric("Calmar Ratio", f"{metrics_std['Calmar Ratio']:.2f}")

        fig_eq = px.line(res_std["equity_curve"], title="Multi-Factor Portfolio Growth ($1M Starting)")
        fig_eq.update_layout(xaxis_title="Date", yaxis_title="Portfolio Value ($)")
        st.plotly_chart(fig_eq, use_container_width=True)

        st.caption(f"Total turnover: {res_std['turnover'].sum():.1f}x | Total costs paid: ${res_std['costs'].sum():,.0f}")

    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Factor Research Lab — Information Coefficient Analysis")
        st.caption("IC measures the cross-sectional correlation between a factor's scores and subsequent returns. |IC| > 0.05 is generally considered meaningful.")

        factor_options = {
            "Momentum (12-1)": MultiFactorEngine.momentum(prices, lookback=252, skip=21),
            "Short-Term Reversal (5d)": MultiFactorEngine.short_term_reversal(prices, lookback=5),
            "Low Volatility (63d)": MultiFactorEngine.low_volatility(prices, lookback=63),
            "Trend Following (50/200)": MultiFactorEngine.trend_following(prices, fast=50, slow=200),
            "Composite (sidebar weights)": composite_z,
        }
        chosen = st.selectbox("Factor to Analyze", list(factor_options.keys()))
        fwd_horizon = st.select_slider("IC Horizon (days)", options=[1, 5, 10, 21, 42, 63], value=5)

        factor_df = factor_options[chosen]
        ic_series = ICAnalyzer.compute_ic(factor_df, returns_df, horizon=fwd_horizon)
        ic_stats = ICAnalyzer.ic_summary(ic_series)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("IC Mean", f"{ic_stats.get('IC Mean', 0):.4f}")
        m2.metric("IC IR (ann.)", f"{ic_stats.get('IC IR (ann.)', 0):.2f}")
        m3.metric("% Positive Days", f"{ic_stats.get('IC % Positive', 0):.1f}%")
        m4.metric("IC T-Stat ≈", f"{ic_stats.get('IC Mean', 0) / (ic_stats.get('IC Std', 1e-9) + 1e-9) * np.sqrt(len(ic_series)):.1f}")

        fig_ic = px.line(ic_series.rolling(21).mean(), title=f"21d Rolling IC — {chosen} @ {fwd_horizon}d horizon")
        fig_ic.add_hline(y=0, line_dash="dot", line_color="red")
        fig_ic.update_layout(xaxis_title="Date", yaxis_title="IC (Spearman)")
        st.plotly_chart(fig_ic, use_container_width=True)

        col_decay, col_quint = st.columns(2)

        with col_decay:
            st.markdown("**IC Decay Across Horizons** (does the signal persist?)")
            decay = ICAnalyzer.ic_decay(factor_df, returns_df)
            fig_decay = px.bar(
                decay.reset_index(), x="Horizon", y="IC Mean",
                title="Signal Strength vs Horizon", text_auto=".4f"
            )
            st.plotly_chart(fig_decay, use_container_width=True)

        with col_quint:
            st.markdown("**Quintile Spread** (top basket minus bottom basket, per period)")
            quint = ICAnalyzer.quintile_analysis(factor_df, returns_df, horizon=fwd_horizon)
            if quint:
                fig_q = px.bar(
                    quint["mean_returns"].reset_index(),
                    x="index", y="Mean Forward Return",
                    title=f"Mean Fwd Return by Quintile ({fwd_horizon}d)",
                    color="Mean Forward Return"
                )
                fig_q.update_layout(xaxis_title="Quintile (Q1=Low factor, Q5=High factor)")
                st.plotly_chart(fig_q, use_container_width=True)
                sign = "long high / short low" if quint["long_short_spread"] > 0 else "long low / short high"
                st.success(f"Q5–Q1 spread: {quint['long_short_spread']*100:.3f}% per {fwd_horizon}d — factor direction: {sign}")
            else:
                st.warning("Universe too small for quintile analysis (need ≥15 tickers).")

    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Machine Learning Alpha — LightGBM Cross-Sectional Ranker")
        if not HAS_ML:
            st.error("LightGBM not installed. Run: pip install lightgbm scikit-learn")
        else:
            st.caption("Gradient-boosted trees learn which feature combinations predicted 21-day forward returns. Chronological split — no shuffling, no lookahead.")
            ml_btn = st.button("🚀 Train ML Alpha Model", type="primary")

            if ml_btn or "ml_trained" in st.session_state:
                with st.spinner("Building features & training LightGBM..."):
                    try:
                        ml = MLAlphaModel()
                        X, y = MLAlphaModel.build_dataset(prices, forward_horizon=21, volume=volume)
                        val_metrics = ml.train(X, y)

                        st.session_state["ml_trained"] = True

                        vm1, vm2, vm3, vm4 = st.columns(4)
                        vm1.metric("Validation Pearson IC", f"{val_metrics['Validation Pearson IC']:.4f}")
                        vm2.metric("Validation Rank IC", f"{val_metrics['Validation Rank IC']:.4f}")
                        vm3.metric("Train Samples", f"{val_metrics['Train Samples']:,}")
                        vm4.metric("Best Iteration", f"{val_metrics['Best Iteration']}")

                        imp = ml.feature_importance()
                        fig_imp = px.bar(
                            x=imp.values, y=imp.index, orientation="h",
                            title="Feature Importance (split gain)",
                            labels={"x": "Importance", "y": "Feature"}
                        )
                        st.plotly_chart(fig_imp, use_container_width=True)

                        # Latest ML alpha scores
                        feats = MLAlphaModel.build_features(prices, volume)
                        X_frames = [fdf.stack().rename(fn) for fn, fdf in feats.items()]
                        X_latest = pd.concat(X_frames, axis=1).iloc[[-1]].dropna()
                        if not X_latest.empty:
                            pred = ml.predict(X_latest)
                            scores = pd.Series(pred[0], index=X_latest.columns)
                            fig_pred = px.bar(
                                x=scores.index, y=scores.values,
                                title="Latest ML Alpha Score per Ticker (higher = bullish 21d)",
                                color=scores.values
                            )
                            st.plotly_chart(fig_pred, use_container_width=True)
                    except Exception as e:
                        st.error(f"ML training failed: {e}")

    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Portfolio Construction — Optimizer Comparison")
        est_window = st.slider("Estimation window (days)", 126, 504, 252)
        est_returns = returns_df.tail(est_window)
        cov = est_returns.cov()
        mu = est_returns.mean() * 252

        opt_tab_eq, opt_tab_rp, opt_tab_hrp, opt_tab_bl, opt_tab_ms = st.tabs(
            ["Equal Weight", "Risk Parity", "HRP", "Black-Litterman", "Max Sharpe"]
        )

        def show_weights(w_series, title):
            fig = px.pie(
                values=w_series.values, names=w_series.index,
                title=title, hole=0.35
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(w_series.sort_values(ascending=False).to_frame("Weight"))

        with opt_tab_eq:
            show_weights(pd.Series(1.0 / len(cov), index=cov.index), "Equal Weight Allocation")

        with opt_tab_rp:
            show_weights(PortfolioOptimizer.risk_parity(cov), "Risk Parity (Inverse Vol)")

        with opt_tab_hrp:
            show_weights(PortfolioOptimizer.hierarchical_risk_parity(est_returns), "Hierarchical Risk Parity")

        with opt_tab_bl:
            bl = BlackLittermanModel()
            bl_views = st.text_input(
                "BL Views (format: TICKER:expected_return%, ...)",
                "AAPL:15, MSFT:12",
                help="E.g. AAPL:15 means you believe AAPL returns 15% annually"
            )
            views = {}
            try:
                for pair in bl_views.split(","):
                    if ":" in pair:
                        t, r = pair.split(":")
                        if t.strip() in cov.index:
                            views[t.strip()] = ([t.strip()], float(r.strip()) / 100.0)
            except ValueError:
                st.warning("Could not parse views; running with equilibrium only.")

            bl_res = bl.run(cov, views=views)

            cbl1, cbl2 = st.columns(2)
            with cbl1:
                fig_bl_w = px.pie(
                    values=bl_res["weights"].values, names=bl_res["weights"].index,
                    title="Black-Litterman Posterior Weights", hole=0.35
                )
                st.plotly_chart(fig_bl_w, use_container_width=True)
            with cbl2:
                bl_cmp = pd.DataFrame({
                    "Implied (Equilibrium)": bl_res["implied_returns"],
                    "Posterior (w/ Views)": bl_res["posterior_returns"]
                }) * 100
                fig_bl_r = px.bar(bl_cmp, barmode="group", title="Expected Returns: Equilibrium vs Posterior (%)")
                st.plotly_chart(fig_bl_r, use_container_width=True)

        with opt_tab_ms:
            show_weights(PortfolioOptimizer.max_sharpe(mu, cov, max_weight=0.30), "Max Sharpe (Mean-Variance)")

    # ------------------------------------------------------------------
    with tab5:
        st.subheader("Market Regime Classification & Portfolio Risk")
        spy_prices = prices["SPY"] if "SPY" in prices.columns else prices.iloc[:, 0]
        regimes = RegimeDetector.detect_regimes(spy_prices)

        st.write("Current Market Regime:")
        latest_r = regimes.iloc[-1]
        active_r = [col for col in latest_r.index if latest_r[col]]
        st.success(f"Market Condition: **{active_r[0] if active_r else 'Neutral'}**")

        # Regime timeline as a colored strip
        regime_codes = regimes.astype(int)
        regime_map = {0: "Bull_LowVol", 1: "Bull_HighVol", 2: "Bear_LowVol", 3: "Bear_HighVol"}
        active_series = pd.Series(
            np.where(regime_codes["Bull_LowVol"], 0,
                     np.where(regime_codes["Bull_HighVol"], 1,
                              np.where(regime_codes["Bear_LowVol"], 2, 3))),
            index=regimes.index
        )
        fig_reg = px.scatter(
            x=active_series.index, y=[1] * len(active_series), color=active_series.map(regime_map),
            title="Regime Timeline", category_orders={"color": list(regime_map.values())}
        )
        fig_reg.update_layout(showlegend=True, yaxis_visible=False, height=200)
        st.plotly_chart(fig_reg, use_container_width=True)

        cum_ret = (1.0 + res_std["returns"]).cumprod()
        drawdown = (cum_ret - cum_ret.cummax()) / cum_ret.cummax() * 100
        fig_dd = px.area(drawdown, title="Under-Water Drawdown Profile (%)", labels={"value": "Drawdown %"})
        st.plotly_chart(fig_dd, use_container_width=True)

    # ------------------------------------------------------------------
    with tab6:
        st.subheader("Out-Of-Sample Walk-Forward Validation")
        st.info("Walk-Forward testing trains on rolling 12-month windows and tests strictly on subsequent 3-month out-of-sample windows to prevent overfitting.")

        if st.button("Run Walk-Forward Validation"):
            with st.spinner("Executing out-of-sample simulation..."):
                def weight_builder(price_df):
                    comp = MultiFactorEngine.composite_factor(price_df, factor_weights)
                    w = comp.clip(lower=0.0)
                    w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
                    return w.resample('ME').last().reindex(price_df.index).ffill().fillna(0.0)

                wf = WalkForwardValidator(train_months=12, test_months=3, cost_model=cost_model)
                res_wf = wf.run_walk_forward(prices, weight_builder, volume)

                if not res_wf["returns"].empty:
                    metrics_wf = calculate_performance_metrics(res_wf["returns"])

                    w1, w2, w3, w4 = st.columns(4)
                    w1.metric("OOS CAGR", f"{metrics_wf['CAGR (%)']:.2f}%")
                    w2.metric("OOS Sharpe", f"{metrics_wf['Sharpe Ratio']:.2f}")
                    w3.metric("OOS Max Drawdown", f"{metrics_wf['Max Drawdown (%)']:.2f}%")
                    w4.metric("OOS Calmar", f"{metrics_wf['Calmar Ratio']:.2f}")

                    fig_wf = px.line(res_wf["equity_curve"], title="Out-Of-Sample Walk-Forward Equity Curve")
                    st.plotly_chart(fig_wf, use_container_width=True)
                else:
                    st.warning("Not enough date history for walk-forward splits. Try starting from an earlier date.")
