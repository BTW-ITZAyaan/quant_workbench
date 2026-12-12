import numpy as np
import pandas as pd
from typing import Dict, Union, Optional

class TransactionCostModel:
    """Models realistic trading friction: fixed fees, proportional spread, and market impact."""
    def __init__(self, commission_bps: float = 1.0, spread_bps: float = 2.0, impact_coeff: float = 0.1):
        self.commission_bps = commission_bps / 10000.0
        self.spread_bps = spread_bps / 10000.0
        self.impact_coeff = impact_coeff

    def calculate_costs(self, turnover: pd.DataFrame, prices: pd.DataFrame, volume: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Calculate total transaction costs in currency/return units."""
        # Proportional cost = commission + half spread
        prop_cost = turnover.abs() * (self.commission_bps + 0.5 * self.spread_bps)

        # Market impact model: impact ~ coeff * sigma * sqrt(trade_value / ADV)
        # Simplified linear impact approximation for vectorized engine
        impact_cost = pd.DataFrame(0.0, index=turnover.index, columns=turnover.columns)
        if volume is not None and not volume.empty:
            participation = turnover.abs() * prices / (volume * prices + 1e-8)
            impact_cost = turnover.abs() * self.impact_coeff * np.sqrt(participation.clip(0, 1))

        return prop_cost + impact_cost


class VectorizedBacktester:
    """High-performance vectorized backtesting engine with realistic costs and risk constraints."""
    def __init__(self, initial_capital: float = 1_000_000.0, cost_model: Optional[TransactionCostModel] = None):
        self.initial_capital = initial_capital
        self.cost_model = cost_model or TransactionCostModel()

    def run(self, prices: pd.DataFrame, weights: pd.DataFrame, volume: Optional[pd.DataFrame] = None) -> Dict[str, Union[pd.Series, pd.DataFrame]]:
        """Run backtest given daily asset prices and target portfolio weights."""
        # Align indices
        prices = prices.sort_index().ffill().dropna(how='all')
        weights = weights.reindex(prices.index).ffill().fillna(0.0)

        # Calculate asset returns
        returns = prices.pct_change().fillna(0.0)

        # Turnover is absolute change in target weights
        # Shift weights by 1 day to simulate execution at close/open of rebalance day
        exec_weights = weights.shift(1).fillna(0.0)
        turnover = (exec_weights - exec_weights.shift(1)).fillna(exec_weights)

        # Transaction costs
        costs = self.cost_model.calculate_costs(turnover, prices, volume)
        total_costs = costs.sum(axis=1)

        # Strategy gross returns = sum of (weight * asset return)
        gross_strategy_returns = (exec_weights * returns).sum(axis=1)

        # Net strategy returns after transaction costs (normalized by capital)
        net_strategy_returns = gross_strategy_returns - total_costs

        # Equity curve
        equity_curve = self.initial_capital * (1.0 + net_strategy_returns).cumprod()

        return {
            "returns": net_strategy_returns,
            "gross_returns": gross_strategy_returns,
            "equity_curve": equity_curve,
            "turnover": turnover.abs().sum(axis=1),
            "costs": total_costs,
            "weights": exec_weights
        }


def calculate_performance_metrics(returns: pd.Series, risk_free_rate: float = 0.02) -> Dict[str, float]:
    """Calculate institutional-grade performance and risk metrics."""
    daily_rf = (1.0 + risk_free_rate) ** (1.0 / 252.0) - 1.0
    excess_returns = returns - daily_rf

    total_return = (1.0 + returns).prod() - 1.0
    days = len(returns)
    cagr = (1.0 + total_return) ** (252.0 / max(days, 1)) - 1.0

    volatility = returns.std() * np.sqrt(252.0)
    sharpe = (excess_returns.mean() * 252.0) / (volatility + 1e-8)

    # Sortino ratio (downside deviation)
    downside_returns = returns[returns < 0.0]
    downside_vol = downside_returns.std() * np.sqrt(252.0) if len(downside_returns) > 0 else 1e-8
    sortino = (excess_returns.mean() * 252.0) / (downside_vol + 1e-8)

    # Max Drawdown
    cum_returns = (1.0 + returns).cumprod()
    rolling_max = cum_returns.cummax()
    drawdowns = (cum_returns - rolling_max) / rolling_max
    max_drawdown = drawdowns.min()

    calmar = abs(cagr / (max_drawdown + 1e-8)) if max_drawdown != 0 else 0.0

    return {
        "Total Return (%)": float(total_return * 100),
        "CAGR (%)": float(cagr * 100),
        "Volatility (%)": float(volatility * 100),
        "Sharpe Ratio": float(sharpe),
        "Sortino Ratio": float(sortino),
        "Max Drawdown (%)": float(max_drawdown * 100),
        "Calmar Ratio": float(calmar)
    }
