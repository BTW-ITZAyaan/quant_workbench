import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional

class MultiFactorEngine:
    """Advanced factor pipeline: momentum, value, quality, volatility, & regime-based signals."""

    @staticmethod
    def momentum(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
        """Cross-sectional momentum: Return over [t-lookback, t-skip]."""
        return prices.shift(skip).pct_change(lookback - skip)

    @staticmethod
    def short_term_reversal(prices: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
        """Short-term reversal (negative recent return)."""
        return -prices.pct_change(lookback)

    @staticmethod
    def low_volatility(prices: pd.DataFrame, lookback: int = 63) -> pd.DataFrame:
        """Idiosyncratic volatility factor (lower vol = higher factor score)."""
        daily_ret = prices.pct_change()
        vol = daily_ret.rolling(lookback).std() * np.sqrt(252)
        return -vol

    @staticmethod
    def trend_following(prices: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.DataFrame:
        """Moving Average Crossover trend signal."""
        fast_ma = prices.rolling(fast).mean()
        slow_ma = prices.rolling(slow).mean()
        return (fast_ma - slow_ma) / (slow_ma + 1e-8)

    @staticmethod
    def winsorize_zscore(factor_df: pd.DataFrame, n_std: float = 3.0) -> pd.DataFrame:
        """Cross-sectional z-score normalization with winsorization."""
        mean = factor_df.mean(axis=1)
        std = factor_df.std(axis=1)
        upper = mean + n_std * std
        lower = mean - n_std * std
        winsorized = factor_df.clip(lower=lower, upper=upper, axis=0)

        cs_mean = winsorized.mean(axis=1)
        cs_std = winsorized.std(axis=1)
        zscored = (winsorized.sub(cs_mean, axis=0)).div(cs_std + 1e-8, axis=0)
        return zscored.fillna(0.0)

    @classmethod
    def composite_factor(cls, prices: pd.DataFrame, weights: Dict[str, float]) -> pd.DataFrame:
        """Combine multiple normalized factors into a single master alpha score."""
        factors = {
            "momentum": cls.winsorize_zscore(cls.momentum(prices)),
            "reversal": cls.winsorize_zscore(cls.short_term_reversal(prices)),
            "low_vol": cls.winsorize_zscore(cls.low_volatility(prices)),
            "trend": cls.winsorize_zscore(cls.trend_following(prices))
        }

        composite = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        total_weight = sum(weights.values())

        for fname, weight in weights.items():
            if fname in factors:
                composite += (weight / total_weight) * factors[fname]

        return cls.winsorize_zscore(composite)


class RegimeDetector:
    """Market Volatility & Trend Regime Classifier."""

    @staticmethod
    def detect_regimes(benchmark_prices: pd.Series, lookback: int = 63) -> pd.DataFrame:
        """Classify market into 4 regimes: Bull-LowVol, Bull-HighVol, Bear-LowVol, Bear-HighVol."""
        ret = benchmark_prices.pct_change()
        vol = ret.rolling(lookback).std() * np.sqrt(252)
        vol_median = vol.rolling(252, min_periods=63).median()

        ma200 = benchmark_prices.rolling(200).mean()
        trend = benchmark_prices > ma200

        high_vol = vol > vol_median

        regimes = pd.DataFrame(index=benchmark_prices.index)
        regimes["Bull_LowVol"] = trend & (~high_vol)
        regimes["Bull_HighVol"] = trend & high_vol
        regimes["Bear_LowVol"] = (~trend) & (~high_vol)
        regimes["Bear_HighVol"] = (~trend) & high_vol

        return regimes.fillna(False)
