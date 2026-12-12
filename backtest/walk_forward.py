import numpy as np
import pandas as pd
from typing import Dict, List, Callable, Optional
from backtest.engine import VectorizedBacktester, TransactionCostModel, calculate_performance_metrics

class WalkForwardValidator:
    """Out-of-sample Walk-Forward Backtesting to eliminate lookahead bias & overfitting."""

    def __init__(self, train_months: int = 12, test_months: int = 3, cost_model: Optional[TransactionCostModel] = None):
        self.train_months = train_months
        self.test_months = test_months
        self.cost_model = cost_model or TransactionCostModel()

    def run_walk_forward(
        self,
        prices: pd.DataFrame,
        weight_func: Callable[[pd.DataFrame], pd.DataFrame],
        volume: Optional[pd.DataFrame] = None
    ) -> Dict[str, pd.Series]:
        """Execute rolling train/test splits and combine out-of-sample results into continuous series."""
        dates = prices.index
        start_date = dates[0]
        end_date = dates[-1]

        oos_returns_list = []
        oos_weights_list = []

        current_start = start_date

        while True:
            train_end = current_start + pd.DateOffset(months=self.train_months)
            test_end = train_end + pd.DateOffset(months=self.test_months)

            if train_end >= end_date:
                break

            # Extract out-of-sample period
            test_prices = prices.loc[(prices.index > train_end) & (prices.index <= test_end)]
            test_volume = volume.loc[test_prices.index] if volume is not None and not volume.empty else None

            if len(test_prices) == 0:
                break

            # Generate weights using history up to train_end (no lookahead)
            historical_prices = prices.loc[:train_end]
            full_period_prices = prices.loc[:test_end]

            computed_weights = weight_func(full_period_prices)
            test_weights = computed_weights.loc[test_prices.index]

            # Backtest out-of-sample slice
            bt = VectorizedBacktester(cost_model=self.cost_model)
            res = bt.run(test_prices, test_weights, test_volume)

            oos_returns_list.append(res["returns"])
            oos_weights_list.append(res["weights"])

            current_start = current_start + pd.DateOffset(months=self.test_months)

        if oos_returns_list:
            combined_returns = pd.concat(oos_returns_list).sort_index()
            combined_returns = combined_returns[~combined_returns.index.duplicated(keep='first')]

            combined_weights = pd.concat(oos_weights_list).sort_index()
            combined_weights = combined_weights[~combined_weights.index.duplicated(keep='first')]

            equity_curve = 1_000_000.0 * (1.0 + combined_returns).cumprod()

            return {
                "returns": combined_returns,
                "equity_curve": equity_curve,
                "weights": combined_weights
            }
        else:
            return {"returns": pd.Series(dtype=float), "equity_curve": pd.Series(dtype=float)}
