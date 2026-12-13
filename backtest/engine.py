"""Daily backtester with drifting weights and size-aware transaction costs."""
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd


class TransactionCostModel:
    """Commission + half the bid-ask spread + square-root market impact."""

    def __init__(self, commission_bps: float = 1.0, spread_bps: float = 2.0, impact_coeff: float = 0.1):
        self.commission = commission_bps / 10_000.0
        self.half_spread = 0.5 * spread_bps / 10_000.0  # spread_bps is the FULL bid-ask spread
        self.impact_coeff = impact_coeff

    def calculate_costs(self, trades, participation=0.0, sigma=0.0):
        """Cost as a fraction of portfolio value.

        trades: traded weight. participation: trade value / average daily dollar volume.
        sigma: daily return volatility. Impact per unit traded is coeff * sigma * sqrt(participation).
        """
        impact = self.impact_coeff * sigma * np.sqrt(np.clip(participation, 0.0, 1.0))
        return np.abs(trades) * (self.commission + self.half_spread + impact)


class VectorizedBacktester:
    """Backtest sparse rebalance targets.

    Each row of ``weights`` is a target decided at that day's close and filled at
    that close; it starts earning on the next day. Dates without a row are not
    traded, so positions drift with prices. Uninvested cash earns zero.
    """

    def __init__(self, initial_capital: float = 1_000_000.0, cost_model: Optional[TransactionCostModel] = None):
        self.initial_capital = initial_capital
        self.cost_model = cost_model or TransactionCostModel()

    def run(
        self, prices: pd.DataFrame, weights: pd.DataFrame, volume: Optional[pd.DataFrame] = None
    ) -> Dict[str, Union[pd.Series, pd.DataFrame]]:
        prices = prices.sort_index().ffill().dropna(how="all")
        targets = weights.reindex(index=prices.index, columns=prices.columns)
        is_rebalance = targets.notna().any(axis=1).to_numpy()
        targets = targets.fillna(0.0).to_numpy()

        returns_df = prices.pct_change(fill_method=None)
        returns = returns_df.fillna(0.0).to_numpy()
        # Liquidity and volatility use only data known before the trading day
        sigma = returns_df.rolling(20, min_periods=2).std().shift(1).fillna(0.0).to_numpy()
        if volume is not None and not volume.empty:
            dollar = volume.reindex(index=prices.index, columns=prices.columns) * prices
            adv = dollar.rolling(20, min_periods=1).mean().shift(1).to_numpy()
        else:
            adv = np.full(returns.shape, np.nan)

        n_days, n_assets = returns.shape
        held = np.zeros(n_assets)
        equity = self.initial_capital
        net, gross, costs, turnover = (np.zeros(n_days) for _ in range(4))
        held_history = np.zeros((n_days, n_assets))

        for t in range(n_days):
            if t > 0 and is_rebalance[t - 1]:
                trades = targets[t - 1] - held
                with np.errstate(divide="ignore", invalid="ignore"):
                    participation = np.nan_to_num(np.abs(trades) * equity / adv[t], posinf=1.0)
                costs[t] = self.cost_model.calculate_costs(trades, participation, sigma[t]).sum()
                turnover[t] = np.abs(trades).sum()
                held = targets[t - 1].copy()

            held_history[t] = held
            gross[t] = held @ returns[t]
            net[t] = gross[t] - costs[t]
            held = held * (1.0 + returns[t]) / (1.0 + gross[t])
            equity *= 1.0 + net[t]

        def series(values):
            return pd.Series(values, index=prices.index)

        return {
            "returns": series(net),
            "gross_returns": series(gross),
            "equity_curve": series(self.initial_capital * np.cumprod(1.0 + net)),
            "turnover": series(turnover),
            "costs": series(costs),  # fraction of portfolio value, per day
            "weights": pd.DataFrame(held_history, index=prices.index, columns=prices.columns),
        }


def trim_to_first_trade(result: Dict) -> pd.Series:
    """Net returns from the first trade on, so factor warm-up does not dilute metrics."""
    traded = result["turnover"] > 0
    if not traded.any():
        return result["returns"].iloc[0:0]
    return result["returns"].loc[traded.idxmax():]


def calculate_performance_metrics(returns: pd.Series, risk_free_rate: float = 0.02) -> Dict[str, float]:
    """Annualised performance and risk metrics from daily returns."""
    keys = ["Total Return (%)", "CAGR (%)", "Volatility (%)", "Sharpe Ratio",
            "Sortino Ratio", "Max Drawdown (%)", "Calmar Ratio"]
    if len(returns) < 2:
        return dict.fromkeys(keys, 0.0)

    daily_rf = (1.0 + risk_free_rate) ** (1.0 / 252.0) - 1.0
    excess = returns - daily_rf
    wealth = (1.0 + returns).cumprod()
    total_return = wealth.iloc[-1] - 1.0
    cagr = max(1.0 + total_return, 0.0) ** (252.0 / len(returns)) - 1.0
    volatility = returns.std() * np.sqrt(252.0)
    sharpe = excess.mean() * 252.0 / volatility if volatility > 1e-12 else 0.0
    downside = np.sqrt((np.minimum(excess, 0.0) ** 2).mean() * 252.0)
    sortino = excess.mean() * 252.0 / downside if downside > 1e-12 else 0.0
    # The starting capital counts as the first peak
    max_drawdown = (wealth / wealth.cummax().clip(lower=1.0) - 1.0).min()
    calmar = cagr / abs(max_drawdown) if max_drawdown < 0 else 0.0

    values = [total_return * 100, cagr * 100, volatility * 100, sharpe, sortino, max_drawdown * 100, calmar]
    return {k: float(v) for k, v in zip(keys, values)}
