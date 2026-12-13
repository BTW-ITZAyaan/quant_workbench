"""Factor mixes shared by the command line and the dashboard."""
from functools import partial
from typing import Dict

import pandas as pd

from factors.library import MultiFactorEngine

CANDIDATE_MIXES = {
    "Balanced": {"momentum": 0.4, "low_vol": 0.3, "trend": 0.3},
    "Momentum": {"momentum": 1.0},
    "Low volatility": {"low_vol": 1.0},
    "Trend": {"trend": 1.0},
    "Reversal": {"reversal": 1.0},
}


def factor_targets(prices: pd.DataFrame, mix: Dict[str, float]) -> pd.DataFrame:
    return MultiFactorEngine.monthly_targets(MultiFactorEngine.composite_factor(prices, mix))


def candidate_strategies(extra: Dict[str, Dict[str, float]] = None):
    mixes = {**CANDIDATE_MIXES, **(extra or {})}
    return {name: partial(factor_targets, mix=mix) for name, mix in mixes.items()}
