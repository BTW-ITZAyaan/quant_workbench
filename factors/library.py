"""Price-based factors, the composite signal, rebalance targets and regimes."""
from typing import Dict

import numpy as np
import pandas as pd


class MultiFactorEngine:
    """Momentum, short-term reversal, low volatility and trend factors."""

    @staticmethod
    def momentum(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
        """Return over [t-lookback, t-skip]."""
        return prices.shift(skip).pct_change(lookback - skip, fill_method=None)

    @staticmethod
    def short_term_reversal(prices: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
        return -prices.pct_change(lookback, fill_method=None)

    @staticmethod
    def low_volatility(prices: pd.DataFrame, lookback: int = 63) -> pd.DataFrame:
        """Negative total volatility: calmer assets score higher."""
        return -prices.pct_change(fill_method=None).rolling(lookback).std() * np.sqrt(252)

    @staticmethod
    def trend_following(prices: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.DataFrame:
        slow_ma = prices.rolling(slow).mean()
        return prices.rolling(fast).mean() / slow_ma - 1.0

    @staticmethod
    def winsorize_zscore(factor_df: pd.DataFrame, n_std: float = 3.0) -> pd.DataFrame:
        """Cross-sectional winsorisation then z-score. Missing values become neutral (0)."""
        mean, std = factor_df.mean(axis=1), factor_df.std(axis=1)
        clipped = factor_df.clip(lower=mean - n_std * std, upper=mean + n_std * std, axis=0)
        z = clipped.sub(clipped.mean(axis=1), axis=0).div(clipped.std(axis=1) + 1e-8, axis=0)
        return z.fillna(0.0)

    @classmethod
    def composite_factor(cls, prices: pd.DataFrame, weights: Dict[str, float]) -> pd.DataFrame:
        builders = {
            "momentum": cls.momentum,
            "reversal": cls.short_term_reversal,
            "low_vol": cls.low_volatility,
            "trend": cls.trend_following,
        }
        unknown = set(weights) - set(builders)
        if unknown:
            raise ValueError(f"Unknown factors: {sorted(unknown)}")

        composite = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        total = sum(weights.values())
        if total <= 0:
            return composite
        for name, weight in weights.items():
            if weight:
                composite += (weight / total) * cls.winsorize_zscore(builders[name](prices))
        return cls.winsorize_zscore(composite)

    @staticmethod
    def monthly_targets(scores: pd.DataFrame) -> pd.DataFrame:
        """Long-only weights proportional to positive scores, on each month's last trading day."""
        dates = scores.index
        if len(dates) == 0:
            return scores
        month = dates.to_period("M")
        # The final row counts only if no business day is left in its month
        closes_month = dates[-1] + pd.offsets.BDay(1) > dates[-1] + pd.offsets.MonthEnd(0)
        is_last = np.append(month[:-1] != month[1:], closes_month)
        positive = scores.loc[is_last].clip(lower=0.0)
        total = positive.sum(axis=1)
        # Stay uninvested (no row) until at least one asset has a positive score
        started = (total > 0).cummax()
        return positive.div(total.replace(0, np.nan), axis=0).fillna(0.0).loc[started]


class RegimeDetector:
    """200-day trend x 63-day volatility classifier."""

    @staticmethod
    def detect_regimes(benchmark_prices: pd.Series, lookback: int = 63) -> pd.DataFrame:
        vol = benchmark_prices.pct_change(fill_method=None).rolling(lookback).std() * np.sqrt(252)
        vol_median = vol.rolling(252, min_periods=63).median()
        ma200 = benchmark_prices.rolling(200).mean()

        known = ma200.notna() & vol_median.notna()  # warm-up days are left unclassified
        trend = benchmark_prices > ma200
        high_vol = vol > vol_median
        return pd.DataFrame({
            "Bull_LowVol": known & trend & ~high_vol,
            "Bull_HighVol": known & trend & high_vol,
            "Bear_LowVol": known & ~trend & ~high_vol,
            "Bear_HighVol": known & ~trend & high_vol,
        })
