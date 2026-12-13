"""Information Coefficient research on h-day forward returns."""
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


class ICAnalyzer:
    @staticmethod
    def forward_returns(prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
        """Return from close t to close t+horizon, indexed at t."""
        return prices.shift(-horizon) / prices - 1.0

    @staticmethod
    def compute_ic(factor_df: pd.DataFrame, prices: pd.DataFrame, horizon: int = 1,
                   method: str = "spearman") -> pd.Series:
        fwd = ICAnalyzer.forward_returns(prices, horizon)
        factor, fwd = factor_df.align(fwd, join="inner")
        # Rank only the assets that have both values on that date
        valid = factor.notna() & fwd.notna()
        factor, fwd = factor.where(valid), fwd.where(valid)
        if method == "spearman":
            factor, fwd = factor.rank(axis=1), fwd.rank(axis=1)
        enough = (valid.sum(axis=1) >= 3) & (factor.std(axis=1) > 0) & (fwd.std(axis=1) > 0)
        if not enough.any():
            return pd.Series(dtype=float)
        return factor.loc[enough].corrwith(fwd.loc[enough], axis=1).dropna()

    @staticmethod
    def ic_summary(ic: pd.Series, horizon: int = 1) -> Dict[str, float]:
        """Overlapping h-day windows are not independent, so IR and t-stat use n / h."""
        keys = ["IC Mean", "IC Std", "IC IR (ann.)", "IC t-stat", "IC % Positive", "IC Max", "IC Min"]
        if len(ic) < 2:
            return dict.fromkeys(keys, 0.0)
        mean, std = ic.mean(), ic.std()
        ratio = mean / std if std > 1e-12 else 0.0
        values = [mean, std, ratio * np.sqrt(252 / horizon), ratio * np.sqrt(len(ic) / horizon),
                  (ic > 0).mean() * 100, ic.max(), ic.min()]
        return {k: float(v) for k, v in zip(keys, values)}

    @staticmethod
    def ic_decay(factor_df: pd.DataFrame, prices: pd.DataFrame,
                 horizons: Optional[List[int]] = None) -> pd.DataFrame:
        rows = []
        for h in horizons or [1, 5, 10, 21, 42, 63]:
            summary = ICAnalyzer.ic_summary(ICAnalyzer.compute_ic(factor_df, prices, h), h)
            rows.append({**summary, "Horizon": h})
        return pd.DataFrame(rows).set_index("Horizon")

    @staticmethod
    def quantile_analysis(factor_df: pd.DataFrame, prices: pd.DataFrame, horizon: int = 1,
                          n_quantiles: int = 5) -> Dict:
        """Mean h-day forward return per factor bucket and the top-minus-bottom spread."""
        fwd = ICAnalyzer.forward_returns(prices, horizon)
        rows = []
        for date in factor_df.index.intersection(fwd.index):
            pair = pd.concat([factor_df.loc[date], fwd.loc[date]], axis=1, keys=["f", "r"]).dropna()
            if len(pair) < n_quantiles or pair["f"].nunique() < 2:
                continue
            bins = pd.qcut(pair["f"].rank(method="first"), n_quantiles, labels=False)
            rows.append(pair["r"].groupby(bins).mean())
        if not rows:
            return {}
        means = pd.DataFrame(rows).mean().sort_index()
        means.index = [f"Q{int(i) + 1}" for i in means.index]
        return {"mean_returns": means.to_frame("Mean Forward Return"),
                "long_short_spread": float(means.iloc[-1] - means.iloc[0])}
