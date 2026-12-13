"""Walk-forward validation: choose on the train window, trade the next test window."""
from typing import Callable, Dict, Optional, Union

import pandas as pd

from backtest.engine import (
    TransactionCostModel,
    VectorizedBacktester,
    calculate_performance_metrics,
    trim_to_first_trade,
)

WeightFunc = Callable[[pd.DataFrame], pd.DataFrame]


class WalkForwardValidator:
    def __init__(self, train_months: int = 12, test_months: int = 3, cost_model: Optional[TransactionCostModel] = None):
        self.train_months = train_months
        self.test_months = test_months
        self.cost_model = cost_model or TransactionCostModel()

    def run_walk_forward(
        self,
        prices: pd.DataFrame,
        strategies: Union[WeightFunc, Dict[str, WeightFunc]],
        volume: Optional[pd.DataFrame] = None,
    ) -> Dict:
        """For each window, pick the strategy with the best train-window Sharpe.

        Each strategy maps a price history to sparse rebalance targets. It is only
        ever given prices up to the end of the current test window, and must be
        causal (the target on date d may use prices up to d only).
        """
        if callable(strategies):
            strategies = {"strategy": strategies}

        bt = VectorizedBacktester(cost_model=self.cost_model)
        dates = prices.index
        oos_targets, selections = [], []
        first_signal_day = None
        k = 0
        while True:
            start = dates[0] + pd.DateOffset(months=k * self.test_months)
            train_end = start + pd.DateOffset(months=self.train_months)
            test_end = train_end + pd.DateOffset(months=self.test_months)
            if train_end >= dates[-1]:
                break
            k += 1

            history = prices.loc[:test_end]
            targets = {name: func(history) for name, func in strategies.items()}
            train_prices = prices.loc[start:train_end]
            scores = {}
            for name, target in targets.items():
                result = bt.run(train_prices, target.loc[start:train_end], volume)
                traded = trim_to_first_trade(result)
                enough = len(traded) > 20
                scores[name] = calculate_performance_metrics(traded)["Sharpe Ratio"] if enough else float("-inf")
            best = max(scores, key=scores.get)

            signal_day = train_prices.index[-1]
            chosen = targets[best]
            current = chosen.loc[:signal_day].tail(1)
            current.index = pd.DatetimeIndex([signal_day] * len(current))
            later = chosen.loc[(chosen.index > signal_day) & (chosen.index <= test_end)]
            oos_targets.append(pd.concat([current, later]))
            first_signal_day = first_signal_day or signal_day
            selections.append({"Test start": prices.index[prices.index > train_end][0].date(),
                               "Selected": best, "Train Sharpe": scores[best]})

        if not oos_targets:
            empty = pd.Series(dtype=float)
            return {"returns": empty, "equity_curve": empty, "selections": pd.DataFrame()}

        combined = pd.concat(oos_targets)
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        # One continuous backtest: no artificial liquidation between windows
        result = bt.run(prices.loc[first_signal_day:], combined, volume)
        returns = result["returns"].iloc[1:]
        return {
            "returns": returns,
            "equity_curve": bt.initial_capital * (1.0 + returns).cumprod(),
            "weights": result["weights"].iloc[1:],
            "selections": pd.DataFrame(selections),
        }
