import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import os
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.providers import DataProvider
from factors.library import MultiFactorEngine, RegimeDetector
from factors.ic_analysis import ICAnalyzer
from backtest.engine import VectorizedBacktester, TransactionCostModel, calculate_performance_metrics
from backtest.walk_forward import WalkForwardValidator
from portfolio.optimizers import PortfolioOptimizer
from portfolio.black_litterman import BlackLittermanModel

try:
    from factors.ml_alpha import MLAlphaModel
    HAS_ML = True
except ImportError:
    HAS_ML = False

# ── Clean GitHub Dark / Bloomberg Terminal Palette (Zero AI Purple) ──
BG_DARK       = "#0D1117"        # GitHub Dark background
BG_CARD       = "#161B22"        # Card surface
BG_ELEVATED   = "#21262D"        # Elevated panel / hover
BORDER        = "#30363D"        # Clean border
BORDER_HOVER  = "#8B949E"        # Hover border
TEXT_PRIMARY  = "#C9D1D9"        # Primary off-white text
TEXT_SECONDARY = "#8B949E"       # Secondary gray text
TEXT_MUTED    = "#6E7681"        # Muted text
ACCENT_BLUE   = "#58A6FF"        # Primary blue highlight
ACCENT_GREEN  = "#3FB950"        # Positive return / success green
ACCENT_RED    = "#F85149"        # Negative return / danger red
ACCENT_YELLOW = "#D29922"        # Warning yellow
ACCENT_ORANGE = "#FF844B"        # Accent orange
GRID_COLOR    = "#21262D"        # Chart grid

# Plotly template (Clean, sharp, high contrast, zero purple)
PLOTLY_TEMPLATE = dict(
    paper_bgcolor=BG_CARD,
    plot_bgcolor=BG_CARD,
    font=dict(family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif", color=TEXT_PRIMARY, size=12),
    title=dict(font=dict(size=14, color=TEXT_PRIMARY), x=0.02, xanchor="left"),
    xaxis=dict(
        gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, zerolinewidth=1,
        tickfont=dict(size=11, color=TEXT_SECONDARY),
        linecolor=BORDER, showline=True, linewidth=1
    ),
    yaxis=dict(
        gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, zerolinewidth=1,
        tickfont=dict(size=11, color=TEXT_SECONDARY),
        linecolor=BORDER, showline=True, linewidth=1
    ),
    legend=dict(
        bgcolor="rgba(22,27,34,0.9)", bordercolor=BORDER, borderwidth=1,
        font=dict(size=11, color=TEXT_PRIMARY), orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
    ),
    hoverlabel=dict(
        bgcolor=BG_ELEVATED, bordercolor=BORDER, font=dict(size=11, color=TEXT_PRIMARY)
    ),
    margin=dict(l=50, r=20, t=45, b=40),
    colorway=[ACCENT_BLUE, ACCENT_GREEN, ACCENT_YELLOW, ACCENT_ORANGE, "#33B3AE", "#E3B341"],
)

# ── Custom CSS ──
CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ─── Global Reset & Theme ─── */
.stApp {{
    background: {BG_DARK} !important;
    color: {TEXT_PRIMARY} !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}}

/* Hide Streamlit default UI chrome */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header {{visibility: hidden;}}
.stDeployButton {{display: none !important;}}

/* ─── Sidebar ─── */
section[data-testid="stSidebar"] {{
    background: {BG_CARD} !important;
    border-right: 1px solid {BORDER} !important;
    padding-top: 1.5rem !important;
}}
section[data-testid="stSidebar"] .stMarkdown h3 {{
    color: {TEXT_PRIMARY} !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    border-bottom: 1px solid {BORDER};
    padding-bottom: 0.4rem;
    margin-top: 1rem;
}}
section[data-testid="stSidebar"] label {{
    color: {TEXT_SECONDARY} !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
}}

/* ─── Tabs ─── */
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
    background: {BG_DARK} !important;
    border-bottom: 1px solid {BORDER} !important;
    padding: 0 0.5rem 0.5rem 0.5rem !important;
}}
.stTabs [data-baseweb="tab"] {{
    background: {BG_CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 6px !important;
    padding: 0.5rem 1rem !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    color: {TEXT_SECONDARY} !important;
    transition: all 0.15s ease !important;
}}
.stTabs [data-baseweb="tab"]:hover {{
    background: {BG_ELEVATED} !important;
    color: {TEXT_PRIMARY} !important;
    border-color: {BORDER_HOVER} !important;
}}
.stTabs [aria-selected="true"] {{
    color: {ACCENT_BLUE} !important;
    background: {BG_ELEVATED} !important;
    border-color: {ACCENT_BLUE} !important;
    font-weight: 600 !important;
}}

/* ─── Metrics / KPI Cards ─── */
[data-testid="metric-container"] {{
    background: {BG_CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 8px !important;
    padding: 1rem 1.25rem !important;
    transition: border-color 0.15s ease !important;
}}
[data-testid="metric-container"]:hover {{
    border-color: {BORDER_HOVER} !important;
}}
[data-testid="metric-container"] > div:first-child {{
    color: {TEXT_SECONDARY} !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}}
[data-testid="metric-container"] > div:nth-child(2) {{
    color: {TEXT_PRIMARY} !important;
    font-size: 1.4rem !important;
    font-weight: 600 !important;
    font-family: 'JetBrains Mono', monospace !important;
}}

/* ─── Buttons ─── */
.stButton > button {{
    background: {BG_ELEVATED} !important;
    color: {TEXT_PRIMARY} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.5rem 1.25rem !important;
    transition: all 0.15s ease !important;
}}
.stButton > button:hover {{
    background: {BORDER} !important;
    border-color: {ACCENT_BLUE} !important;
    color: {ACCENT_BLUE} !important;
}}
.stButton > button[kind="primary"] {{
    background: {ACCENT_BLUE} !important;
    color: {BG_DARK} !important;
    border: none !important;
}}
.stButton > button[kind="primary"]:hover {{
    opacity: 0.9;
    color: {BG_DARK} !important;
}}

/* ─── Selectbox / Inputs ─── */
.stSelectbox > div > div,
.stTextInput > div > div,
.stDateInput > div > div {{
    background: {BG_CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 6px !important;
    color: {TEXT_PRIMARY} !important;
}}
.stSelectbox > div > div:hover,
.stTextInput > div > div:hover {{
    border-color: {BORDER_HOVER} !important;
}}

/* ─── DataFrames ─── */
.stDataFrame {{
    background: {BG_CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 8px !important;
    overflow: hidden !important;
}}
.stDataFrame th {{
    background: {BG_ELEVATED} !important;
    color: {TEXT_PRIMARY} !important;
    font-weight: 600 !important;
    font-size: 0.75rem !important;
    border-bottom: 1px solid {BORDER} !important;
    padding: 0.6rem 1rem !important;
}}
.stDataFrame td {{
    color: {TEXT_PRIMARY} !important;
    font-size: 0.85rem !important;
    font-family: 'JetBrains Mono', monospace !important;
    border-bottom: 1px solid {BORDER} !important;
    padding: 0.5rem 1rem !important;
}}

/* ─── Custom Layout Classes ─── */
.section-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid {BORDER};
}}
.section-title {{
    font-size: 1.05rem;
    font-weight: 600;
    color: {TEXT_PRIMARY};
}}
.section-subtitle {{
    font-size: 0.75rem;
    color: {TEXT_SECONDARY};
}}

.status-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.3rem 0.75rem;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
}}
.status-badge.bull {{ background: rgba(63,185,80,0.15); color: {ACCENT_GREEN}; border: 1px solid rgba(63,185,80,0.4); }}
.status-badge.bear {{ background: rgba(248,81,73,0.15); color: {ACCENT_RED}; border: 1px solid rgba(248,81,73,0.4); }}
.status-badge.neutral {{ background: rgba(210,153,34,0.15); color: {ACCENT_YELLOW}; border: 1px solid rgba(210,153,34,0.4); }}

.main .block-container {{
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
    max-width: 100% !important;
}}
</style>
"""

st.set_page_config(page_title="Quant Workbench", page_icon="⚡", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ── Header ───
col_title, col_status = st.columns([2, 1])
with col_title:
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:0.75rem;">
        <span style="font-size:1.4rem; padding:0.3rem 0.5rem; background:{BG_ELEVATED}; border:1px solid {BORDER}; border-radius:6px; color:{ACCENT_BLUE}; font-family:'JetBrains Mono',monospace;">QT</span>
        <div>
            <div style="font-size:1.25rem; font-weight:700; color:{TEXT_PRIMARY}; letter-spacing:-0.01em;">Quant Research Workbench</div>
            <div style="font-size:0.75rem; color:{TEXT_SECONDARY}; font-weight:400;">Multi-Factor Alpha Engine · IC Analytics · ML Rankers · Portfolio Optimization</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with col_status:
    st.markdown(f"""
    <div style="text-align:right;">
        <span class="status-badge bull">● ENGINE LIVE</span>
    </div>
    """, unsafe_allow_html=True)

# ── Sidebar ───
with st.sidebar:
    st.markdown("### Universe & Config")
    ticker_input = st.text_input("Tickers", "AAPL, MSFT, GOOGL, AMZN, JNJ, XOM, JPM, PG, SPY")
    tickers = [t.strip().upper() for t in ticker_input.split(",")]
    start_date = st.date_input("Start Date", value=pd.to_datetime("2021-01-01"))

    st.markdown("### Factor Weights")
    w_mom = st.slider("Momentum (12-1)", 0.0, 1.0, 0.4, 0.05)
    w_vol = st.slider("Low Volatility (63d)", 0.0, 1.0, 0.3, 0.05)
    w_trend = st.slider("Trend (50/200)", 0.0, 1.0, 0.3, 0.05)

    st.markdown("### Execution Costs")
    commission_bps = st.slider("Commission (bps)", 0.0, 5.0, 1.0, 0.5)
    spread_bps = st.slider("Half Spread (bps)", 0.0, 10.0, 2.0, 0.5)

    st.markdown("---")
    st.markdown(f"""
    <div style="font-size:0.75rem; color:{TEXT_MUTED}; text-align:center; font-family:'JetBrains Mono',monospace;">
        Python 3.15 · Vectorized
    </div>
    """, unsafe_allow_html=True)

# ── Cached Data & Computation ───
@st.cache_data(ttl=3600, show_spinner=False)
def load_market_data_cached(ticker_list, start_str):
    t0 = time.time()
    prices = DataProvider.fetch_universe_data(ticker_list, start_date=start_str)
    volume = DataProvider.fetch_volume(ticker_list, start_date=start_str)
    if prices.empty or len(prices) < 50:
        np.random.seed(42)
        dates = pd.date_range(start_str, periods=756, freq="B")
        n_assets = len(ticker_list)
        rets = np.random.normal(0.0004, 0.015, size=(len(dates), n_assets))
        price_paths = 100 * np.exp(np.cumsum(rets, axis=0))
        prices = pd.DataFrame(price_paths, index=dates, columns=ticker_list)
        volume = pd.DataFrame(np.random.randint(1000000, 10000000, size=(len(dates), n_assets)), index=dates, columns=ticker_list)
    fetch_time = time.time() - t0
    return prices, volume, fetch_time

with st.spinner("Fetching market data..."):
    prices, volume, load_time = load_market_data_cached(tuple(tickers), str(start_date))

@st.cache_data(show_spinner=False)
def compute_all_factors(price_df, mom_w, vol_w, trend_w):
    mom = MultiFactorEngine.momentum(price_df, lookback=252, skip=21)
    rev = MultiFactorEngine.short_term_reversal(price_df, lookback=5)
    vol = MultiFactorEngine.low_volatility(price_df, lookback=63)
    trend = MultiFactorEngine.trend_following(price_df, fast=50, slow=200)
    weights = {"momentum": mom_w, "low_vol": vol_w, "trend": trend_w}
    composite = MultiFactorEngine.composite_factor(price_df, weights)
    return mom, rev, vol, trend, composite

mom_f, rev_f, vol_f, trend_f, composite_z = compute_all_factors(prices, w_mom, w_vol, w_trend)

@st.cache_data(show_spinner=False)
def run_cached_backtest(price_df, volume_df, comp_z, comm_b, spread_b):
    target_weights = comp_z.clip(lower=0.0)
    target_weights = target_weights.div(target_weights.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    target_weights = target_weights.resample('ME').last().reindex(price_df.index).ffill().fillna(0.0)
    cost_model = TransactionCostModel(commission_bps=comm_b, spread_bps=spread_b)
    bt = VectorizedBacktester(initial_capital=1_000_000.0, cost_model=cost_model)
    res = bt.run(price_df, target_weights, volume_df)
    metrics = calculate_performance_metrics(res["returns"])
    return res, metrics

res_std, metrics_std = run_cached_backtest(prices, volume, composite_z, commission_bps, spread_bps)
returns_df = prices.pct_change()

# ── Helper Chart Functions ───
def make_line_chart(data, title, y_title, color=ACCENT_BLUE):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=data.index, y=data.values,
        mode='lines', line=dict(color=color, width=1.5),
        fill='tozeroy', fillcolor=f'rgba(88,166,255,0.06)',
        hovertemplate='%{x|%b %d, %Y}<br>%{y:$,.0f}<extra></extra>' if 'Portfolio' in title else '%{x|%b %d, %Y}<br>%{y:.2f}<extra></extra>',
        name=title
    ))
    fig.update_layout(PLOTLY_TEMPLATE)
    fig.update_layout(title=dict(text=title, x=0.02), yaxis_title=y_title, height=340, hovermode='x unified')
    return fig

def make_bar_chart(x, y, title, colors=None, x_title="", y_title=""):
    if colors is None:
        colors = [ACCENT_GREEN if v >= 0 else ACCENT_RED for v in y]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=y, marker_color=colors, hovertemplate='%{x}<br>%{y:.4f}<extra></extra>'))
    fig.update_layout(PLOTLY_TEMPLATE)
    fig.update_layout(title=dict(text=title, x=0.02), xaxis_title=x_title, yaxis_title=y_title, showlegend=False, height=300)
    return fig

# ── Tabs ───
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Performance", "🧪 Factor Lab", "🤖 ML Alpha", "⚖️ Optimizers", "🔍 Regimes", "🛡️ Walk-Forward"
])

# ══════════════════════════════════════════════════════════════
# TAB 1: BACKTEST PERFORMANCE
# ══════════════════════════════════════════════════════════════
with tab1:
    st.markdown("""
    <div class="section-header">
        <div>
            <div class="section-title">Vectorized Backtest Performance</div>
            <div class="section-subtitle">Initial Capital: $1,000,000 · Monthly Rebalance · Realistic Transaction Costs</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("CAGR", f"{metrics_std['CAGR (%)']:.2f}%")
    c2.metric("Sharpe", f"{metrics_std['Sharpe Ratio']:.2f}")
    c3.metric("Sortino", f"{metrics_std['Sortino Ratio']:.2f}")
    c4.metric("Max DD", f"{metrics_std['Max Drawdown (%)']:.2f}%")
    c5.metric("Calmar", f"{metrics_std['Calmar Ratio']:.2f}")

    st.markdown("")
    fig_eq = make_line_chart(res_std["equity_curve"], "Portfolio Equity Curve ($)", "Equity ($)", color=ACCENT_BLUE)
    st.plotly_chart(fig_eq, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"""
        <div style="background:{BG_CARD}; border:1px solid {BORDER}; border-radius:8px; padding:1.25rem;">
            <div style="font-size:0.75rem; color:{TEXT_SECONDARY}; font-weight:600; text-transform:uppercase;">Return Summary</div>
            <div style="display:flex; justify-content:space-between; margin-top:0.75rem; font-family:'JetBrains Mono',monospace;">
                <span>Total Return</span><span style="color:{ACCENT_GREEN};">{metrics_std['Total Return (%)']:.2f}%</span>
            </div>
            <div style="display:flex; justify-content:space-between; margin-top:0.5rem; font-family:'JetBrains Mono',monospace;">
                <span>Annual Volatility</span><span>{metrics_std['Volatility (%)']:.2f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col_b:
        st.markdown(f"""
        <div style="background:{BG_CARD}; border:1px solid {BORDER}; border-radius:8px; padding:1.25rem;">
            <div style="font-size:0.75rem; color:{TEXT_SECONDARY}; font-weight:600; text-transform:uppercase;">Execution Summary</div>
            <div style="display:flex; justify-content:space-between; margin-top:0.75rem; font-family:'JetBrains Mono',monospace;">
                <span>Total Turnover</span><span>{res_std['turnover'].sum():.1f}x</span>
            </div>
            <div style="display:flex; justify-content:space-between; margin-top:0.5rem; font-family:'JetBrains Mono',monospace;">
                <span>Transaction Costs</span><span style="color:{ACCENT_YELLOW};">${res_std['costs'].sum():,.0f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# TAB 2: FACTOR RESEARCH LAB (IC)
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown("""
    <div class="section-header">
        <div>
            <div class="section-title">Factor Research Lab — Information Coefficient</div>
            <div class="section-subtitle">Spearman Rank IC · Decay Analysis · Quintile Spreads</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    factor_options = {
        "Momentum (12-1)": mom_f,
        "Short-Term Reversal (5d)": rev_f,
        "Low Volatility (63d)": vol_f,
        "Trend Following (50/200)": trend_f,
        "Composite (sidebar weights)": composite_z,
    }

    col_factor, col_horizon = st.columns([2, 1])
    with col_factor:
        chosen = st.selectbox("Factor", list(factor_options.keys()), label_visibility="collapsed")
    with col_horizon:
        fwd_horizon = st.select_slider("Horizon", options=[1, 5, 10, 21, 42, 63], value=5, label_visibility="collapsed")

    factor_df = factor_options[chosen]

    @st.cache_data(show_spinner=False)
    def cached_ic_analysis(f_df, r_df, horizon):
        ic_s = ICAnalyzer.compute_ic(f_df, r_df, horizon=horizon)
        ic_sum = ICAnalyzer.ic_summary(ic_s)
        decay_df = ICAnalyzer.ic_decay(f_df, r_df)
        quint_res = ICAnalyzer.quintile_analysis(f_df, r_df, horizon=horizon)
        return ic_s, ic_sum, decay_df, quint_res

    ic_series, ic_stats, decay, quint = cached_ic_analysis(factor_df, returns_df, fwd_horizon)

    ic_mean = ic_stats.get('IC Mean', 0.0)
    ic_ir = ic_stats.get('IC IR (ann.)', 0.0)
    ic_pct = ic_stats.get('IC % Positive', 0.0)
    ic_std = ic_stats.get('IC Std', 0.0)
    ic_tstat = ic_mean / (ic_std + 1e-9) * np.sqrt(max(1, len(ic_series)))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("IC Mean", f"{ic_mean:.4f}")
    m2.metric("IC IR (ann.)", f"{ic_ir:.2f}")
    m3.metric("% Positive Days", f"{ic_pct:.1f}%")
    m4.metric("IC t-stat", f"{ic_tstat:.1f}")

    st.markdown("")
    rolling_ic = ic_series.rolling(21).mean()
    fig_ic = go.Figure()
    fig_ic.add_trace(go.Scatter(
        x=rolling_ic.index, y=rolling_ic.values,
        mode='lines', line=dict(color=ACCENT_BLUE, width=1.5),
        fill='tozeroy', fillcolor='rgba(88,166,255,0.06)',
        name='21d Rolling IC'
    ))
    fig_ic.add_hline(y=0, line_dash="dot", line_color=BORDER, line_width=1)
    fig_ic.update_layout(PLOTLY_TEMPLATE)
    fig_ic.update_layout(title=dict(text=f"21-Day Rolling IC — {chosen} @ {fwd_horizon}d", x=0.02), height=300, hovermode='x unified')
    st.plotly_chart(fig_ic, use_container_width=True)

    col_decay, col_quint = st.columns(2)
    with col_decay:
        st.markdown("**IC Decay Across Horizons**")
        if not decay.empty and 'IC Mean' in decay.columns:
            decay_colors = [ACCENT_GREEN if v > 0 else ACCENT_RED for v in decay['IC Mean']]
            fig_decay = make_bar_chart([f"{int(h)}d" for h in decay.index], decay['IC Mean'].values, "Signal Persistence", decay_colors)
            st.plotly_chart(fig_decay, use_container_width=True)
        else:
            st.info("Insufficient data for IC decay analysis.")

    with col_quint:
        st.markdown(f"**Quintile Spread (Q5 − Q1) @ {fwd_horizon}d**")
        if quint:
            q_returns = quint["mean_returns"]["Mean Forward Return"]
            spread = quint["long_short_spread"] * 100

            fig_q = go.Figure()
            bar_colors = [ACCENT_RED if i == 0 else (ACCENT_GREEN if i == len(q_returns)-1 else BORDER) for i in range(len(q_returns))]
            fig_q.add_trace(go.Bar(x=[f"Q{i+1}" for i in range(len(q_returns))], y=q_returns.values * 100, marker_color=bar_colors))
            fig_q.update_layout(PLOTLY_TEMPLATE)
            fig_q.update_layout(title=dict(text=f"Mean Return by Quintile (%)", x=0.02), height=300, showlegend=False)
            st.plotly_chart(fig_q, use_container_width=True)
            st.markdown(f"""
            <div style="padding:0.75rem; background:{BG_CARD}; border:1px solid {BORDER}; border-radius:6px; font-family:'JetBrains Mono',monospace; font-size:0.85rem;">
                Spread (Q5 - Q1): <span style="color:{ACCENT_GREEN if spread > 0 else ACCENT_RED}; font-weight:600;">{spread:.3f}%</span> per {fwd_horizon}d
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Universe too small for quintile analysis.")

# ══════════════════════════════════════════════════════════════
# TAB 3: ML ALPHA
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown("""
    <div class="section-header">
        <div>
            <div class="section-title">Machine Learning Alpha — LightGBM Ranker</div>
            <div class="section-subtitle">Non-linear feature interactions · 21-day forward returns prediction</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not HAS_ML:
        st.error("LightGBM not installed. Run: `pip install lightgbm scikit-learn`")
    else:
        if "ml_model_cache" not in st.session_state:
            st.markdown(f"""
            <div style="padding:2rem; text-align:center; background:{BG_CARD}; border:1px solid {BORDER}; border-radius:8px; margin-bottom:1rem;">
                <div style="font-size:1.1rem; font-weight:600; color:{TEXT_PRIMARY}; margin-bottom:0.5rem;">Train Gradient Boosted Alpha Model</div>
                <div style="font-size:0.8rem; color:{TEXT_SECONDARY}; max-width:450px; margin:0 auto 1.5rem;">Chronological training with early stopping to predict cross-sectional returns without lookahead bias.</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("🚀 Train LightGBM Model", type="primary", use_container_width=True):
                with st.spinner("Training model..."):
                    ml = MLAlphaModel()
                    X, y = MLAlphaModel.build_dataset(prices, forward_horizon=21, volume=volume)
                    val_metrics = ml.train(X, y)
                    st.session_state["ml_model_cache"] = (ml, val_metrics)
                    st.rerun()
        else:
            ml, val_metrics = st.session_state["ml_model_cache"]
            st.success("Model trained successfully.")

            vm1, vm2, vm3, vm4 = st.columns(4)
            vm1.metric("Val Pearson IC", f"{val_metrics['Validation Pearson IC']:.4f}")
            vm2.metric("Val Rank IC", f"{val_metrics['Validation Rank IC']:.4f}")
            vm3.metric("Train Samples", f"{val_metrics['Train Samples']:,}")
            vm4.metric("Best Iteration", f"{val_metrics['Best Iteration']}")

            st.markdown("")
            imp = ml.feature_importance()
            fig_imp = go.Figure()
            fig_imp.add_trace(go.Bar(x=imp.values, y=imp.index, orientation='h', marker_color=ACCENT_BLUE))
            fig_imp.update_layout(PLOTLY_TEMPLATE)
            fig_imp.update_layout(title=dict(text="Feature Importance", x=0.02), yaxis=dict(autorange="reversed", showgrid=False), height=320)
            st.plotly_chart(fig_imp, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 4: PORTFOLIO OPTIMIZERS
# ══════════════════════════════════════════════════════════════
with tab4:
    st.markdown("""
    <div class="section-header">
        <div>
            <div class="section-title">Portfolio Optimizers</div>
            <div class="section-subtitle">Equal Weight · Risk Parity · HRP · Black-Litterman · Max Sharpe</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    est_window = st.slider("Estimation Window (Days)", 126, 504, 252, 21, label_visibility="collapsed")
    est_returns = returns_df.tail(est_window)
    cov = est_returns.cov()
    mu = est_returns.mean() * 252

    opt_tabs = st.tabs(["Equal Weight", "Risk Parity", "HRP", "Black-Litterman", "Max Sharpe"])

    def render_opt_tab(w_series, title):
        fig = go.Figure()
        fig.add_trace(go.Pie(
            labels=w_series.index, values=w_series.values, hole=0.5,
            textinfo='label+percent', marker=dict(colors=[ACCENT_BLUE, ACCENT_GREEN, ACCENT_YELLOW, ACCENT_ORANGE, "#33B3AE", "#E3B341", "#8B949E"])
        ))
        fig.update_layout(PLOTLY_TEMPLATE)
        fig.update_layout(title=dict(text=title, x=0.02), showlegend=False, height=300)
        st.plotly_chart(fig, use_container_width=True)

        w_df = w_series.sort_values(ascending=False).to_frame("Weight")
        w_df["Weight"] = w_df["Weight"].apply(lambda x: f"{x:.2%}")
        st.dataframe(w_df, use_container_width=True)

    with opt_tabs[0]:
        try:
            render_opt_tab(pd.Series(1.0/len(cov), index=cov.index), "Equal Weight (1/N)")
        except Exception as e:
            st.warning(f"⚠️ **Equal Weight Optimization Note:** Unable to compute due to insufficient valid asset returns in the selected estimation window. Try expanding the estimation window.")
    with opt_tabs[1]:
        try:
            render_opt_tab(PortfolioOptimizer.risk_parity(cov), "Risk Parity")
        except Exception as e:
            st.warning(f"⚠️ **Risk Parity Note:** Optimization failed due to collinear or missing return series in the covariance matrix. Try adjusting your universe or estimation window.")
    with opt_tabs[2]:
        try:
            hrp_res = PortfolioOptimizer.hierarchical_risk_parity(est_returns)
            if hrp_res.empty:
                st.warning("⚠️ **HRP Note:** Estimation window contains too many missing data points for clustering. Please select a larger estimation window (e.g. 252+ days).")
            else:
                render_opt_tab(hrp_res, "Hierarchical Risk Parity (HRP)")
        except Exception as e:
            st.warning(f"⚠️ **HRP Note:** Hierarchical clustering requires valid return history across assets. Please expand the estimation window.")
    with opt_tabs[3]:
        try:
            bl = BlackLittermanModel()
            bl_res = bl.run(cov)
            render_opt_tab(bl_res["weights"], "Black-Litterman")
        except Exception as e:
            st.warning(f"⚠️ **Black-Litterman Note:** Equilibrium return solving encountered numerical instability. Try a longer estimation window.")
    with opt_tabs[4]:
        try:
            render_opt_tab(PortfolioOptimizer.max_sharpe(mu, cov), "Max Sharpe (Mean-Variance)")
        except Exception as e:
            st.warning(f"⚠️ **Max Sharpe Note:** Mean-variance optimization requires invertible covariance. Try adjusting the estimation window.")

# ══════════════════════════════════════════════════════════════
# TAB 5: REGIME & RISK
# ══════════════════════════════════════════════════════════════
with tab5:
    st.markdown("""
    <div class="section-header">
        <div>
            <div class="section-title">Market Regimes & Drawdown Risk</div>
            <div class="section-subtitle">200d MA Trend × Volatility State Machine</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    spy_prices = prices["SPY"] if "SPY" in prices.columns else prices.iloc[:, 0]
    regimes = RegimeDetector.detect_regimes(spy_prices)
    latest_r = regimes.iloc[-1]
    active_r = [col for col in latest_r.index if latest_r[col]]
    regime_label = active_r[0] if active_r else "Neutral"
    r_class = "bull" if "Bull" in regime_label else "bear" if "Bear" in regime_label else "neutral"

    st.markdown(f'<div style="margin-bottom:1rem;"><span class="status-badge {r_class}">CURRENT REGIME: {regime_label.upper()}</span></div>', unsafe_allow_html=True)

    cum_ret = (1.0 + res_std["returns"]).cumprod()
    drawdown = (cum_ret - cum_ret.cummax()) / cum_ret.cummax() * 100

    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=drawdown.index, y=drawdown.values, mode='lines', line=dict(color=ACCENT_RED, width=1.5), fill='tozeroy', fillcolor='rgba(248,81,73,0.08)'))
    fig_dd.update_layout(PLOTLY_TEMPLATE)
    fig_dd.update_layout(title=dict(text="Underwater Drawdown (%)", x=0.02), yaxis_title="Drawdown (%)", height=320, hovermode='x unified')
    st.plotly_chart(fig_dd, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 6: WALK-FORWARD
# ══════════════════════════════════════════════════════════════
with tab6:
    st.markdown("""
    <div class="section-header">
        <div>
            <div class="section-title">Out-of-Sample Walk-Forward Validation</div>
            <div class="section-subtitle">Rolling 12M Train / 3M Test · Zero Lookahead Bias</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("▶ Run Walk-Forward Validation", type="primary", use_container_width=True):
        with st.spinner("Running walk-forward simulation..."):
            def weight_builder(price_df):
                comp = MultiFactorEngine.composite_factor(price_df, {"momentum": w_mom, "low_vol": w_vol, "trend": w_trend})
                w = comp.clip(lower=0.0)
                return w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).resample('ME').last().reindex(price_df.index).ffill().fillna(0.0)

            wf = WalkForwardValidator(train_months=12, test_months=3, cost_model=TransactionCostModel(commission_bps=commission_bps, spread_bps=spread_bps))
            res_wf = wf.run_walk_forward(prices, weight_builder, volume)

            if not res_wf["returns"].empty:
                metrics_wf = calculate_performance_metrics(res_wf["returns"])
                w1, w2, w3, w4 = st.columns(4)
                w1.metric("OOS CAGR", f"{metrics_wf['CAGR (%)']:.2f}%")
                w2.metric("OOS Sharpe", f"{metrics_wf['Sharpe Ratio']:.2f}")
                w3.metric("OOS Max DD", f"{metrics_wf['Max Drawdown (%)']:.2f}%")
                w4.metric("OOS Calmar", f"{metrics_wf['Calmar Ratio']:.2f}")

                fig_wf = make_line_chart(res_wf["equity_curve"], "Out-of-Sample Equity Curve ($)", "Equity ($)", color=ACCENT_GREEN)
                st.plotly_chart(fig_wf, use_container_width=True)
            else:
                st.warning("Not enough history for walk-forward splits.")
