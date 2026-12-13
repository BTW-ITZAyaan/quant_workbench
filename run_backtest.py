"""Command-line research run.  Use --demo to run offline on synthetic data."""
import argparse
import sys

from backtest.engine import (
    TransactionCostModel,
    VectorizedBacktester,
    calculate_performance_metrics,
    trim_to_first_trade,
)
from backtest.walk_forward import WalkForwardValidator
from data.providers import DataProvider
from factors.library import MultiFactorEngine, RegimeDetector
from strategies import CANDIDATE_MIXES, candidate_strategies, factor_targets

UNIVERSE = ["AAPL", "MSFT", "GOOGL", "AMZN", "JNJ", "XOM", "JPM", "PG"]
BENCHMARK = "SPY"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="use synthetic data")
    parser.add_argument("--start", default="2019-01-01")
    args = parser.parse_args()

    fetch = DataProvider.synthetic if args.demo else DataProvider.fetch
    data, volume = fetch(UNIVERSE + [BENCHMARK], args.start)
    if BENCHMARK not in data or len(data) < 300:
        sys.exit("Market data unavailable or too short. Retry later, or run with --demo.")
    benchmark, prices = data[BENCHMARK], data.drop(columns=BENCHMARK)
    volume = volume[prices.columns]
    if args.demo:
        print("*** SYNTHETIC DEMO DATA: these results say nothing about real markets ***")

    regimes = RegimeDetector.detect_regimes(benchmark).iloc[-1]
    print(f"Market regime: {regimes.idxmax() if regimes.any() else 'Unknown'}")

    costs = TransactionCostModel()
    bt = VectorizedBacktester(cost_model=costs)
    mix = CANDIDATE_MIXES["Balanced"]
    full = trim_to_first_trade(bt.run(prices, factor_targets(prices, mix), volume))
    walk = WalkForwardValidator(cost_model=costs).run_walk_forward(prices, candidate_strategies(), volume)
    oos = walk["returns"]

    # Compare every column over the same dates
    start = max(full.index[0], oos.index[0])
    equal = MultiFactorEngine.monthly_targets(prices.notna().astype(float))
    columns = {
        "Fixed mix": full.loc[start:],
        "Walk-forward": oos.loc[start:],
        "Equal weight": bt.run(prices, equal, volume)["returns"].loc[start:],
        BENCHMARK: benchmark.pct_change().loc[start:],
    }
    metrics = {name: calculate_performance_metrics(r) for name, r in columns.items()}
    print(f"\nPeriod: {start.date()} to {prices.index[-1].date()}")
    print(f"{'Metric':20s}" + "".join(f"{name:>15s}" for name in columns))
    for key in metrics["Fixed mix"]:
        print(f"{key:20s}" + "".join(f"{metrics[name][key]:15.2f}" for name in columns))


if __name__ == "__main__":
    main()
