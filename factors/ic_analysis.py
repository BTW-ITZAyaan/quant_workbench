import numpy as np
import pandas as pd
from typing import Dict, Tuple, List

class ICAnalyzer:
    """Information Coefficient Analysis for factor evaluation and decay measurement (Optimized/Vectorized)."""

    @staticmethod
    def compute_ic(
        factor_df: pd.DataFrame,
        forward_returns: pd.DataFrame,
        horizon: int = 1,
        method: str = 'spearman'
    ) -> pd.Series:
        """Compute IC time series between factor and forward returns efficiently."""
        fwd = forward_returns.shift(-horizon)
        # Align indices
        common_dates = factor_df.index.intersection(fwd.index)
        if len(common_dates) == 0:
            return pd.Series(dtype=float)

        f_sub = factor_df.loc[common_dates]
        r_sub = fwd.loc[common_dates]

        if method == 'spearman':
            f_vals = f_sub.rank(axis=1)
            r_vals = r_sub.rank(axis=1)
        else:
            f_vals = f_sub
            r_vals = r_sub

        # Vectorized row-wise correlation across common dates
        ic_s = f_vals.corrwith(r_vals, axis=1)
        return ic_s.dropna()

    @staticmethod
    def ic_summary(ic: pd.Series) -> Dict[str, float]:
        """Summary statistics for IC series."""
        # Always ensure 'IC Mean' key exists even if ic series is empty
        if len(ic) == 0:
            return {
                "IC Mean": 0.0,
                "IC Std": 0.0,
                "IC IR (ann.)": 0.0,
                "IC % Positive": 0.0,
                "IC Max": 0.0,
                "IC Min": 0.0
            }

        ic_mean = ic.mean()
        ic_std = ic.std()
        ic_ir = ic_mean / (ic_std + 1e-8) * np.sqrt(252)
        ic_positive = (ic > 0).mean()

        return {
            "IC Mean": float(ic_mean),
            "IC Std": float(ic_std),
            "IC IR (ann.)": float(ic_ir),
            "IC % Positive": float(ic_positive * 100),
            "IC Max": float(ic.max()),
            "IC Min": float(ic.min())
        }

    @staticmethod
    def ic_decay(
        factor_df: pd.DataFrame,
        forward_returns: pd.DataFrame,
        horizons: List[int] = None
    ) -> pd.DataFrame:
        """Measure IC decay across multiple forward horizons."""
        if horizons is None:
            horizons = [1, 5, 10, 21, 42, 63]

        results = []
        for h in horizons:
            ic = ICAnalyzer.compute_ic(factor_df, forward_returns, horizon=h)
            summary = ICAnalyzer.ic_summary(ic)
            summary['Horizon'] = h
            results.append(summary)

        return pd.DataFrame(results).set_index('Horizon')

    @staticmethod
    def quintile_analysis(
        factor_df: pd.DataFrame,
        forward_returns: pd.DataFrame,
        horizon: int = 1,
        n_quantiles: int = 5
    ) -> Dict[str, pd.DataFrame]:
        """Long-short quintile spread analysis."""
        fwd = forward_returns.shift(-horizon)
        common_dates = factor_df.index.intersection(fwd.index)

        quantile_returns = []
        for date in common_dates:
            f_row = factor_df.loc[date].dropna()
            r_row = fwd.loc[date].dropna()
            common = f_row.index.intersection(r_row.index)

            if len(common) < n_quantiles * 2:
                continue

            f_clean = f_row[common]
            r_clean = r_row[common]

            ranks = f_clean.rank(method='first')
            try:
                bins = pd.qcut(ranks, n_quantiles, labels=False, duplicates='drop')
                q_returns = r_clean.groupby(bins).mean()
                quantile_returns.append(q_returns)
            except Exception:
                continue

        if not quantile_returns:
            return {}

        qdf = pd.DataFrame(quantile_returns).mean()
        qdf.index = [f"Q{i+1}" for i in qdf.index]

        ls_spread = qdf.iloc[-1] - qdf.iloc[0]

        return {
            "mean_returns": qdf.to_frame("Mean Forward Return"),
            "long_short_spread": float(ls_spread)
        }

    @staticmethod
    def factor_crowding(
        factor_df: pd.DataFrame,
        returns_df: pd.DataFrame,
        window: int = 63
    ) -> pd.Series:
        """Estimate factor crowding."""
        z_factor = (factor_df - factor_df.rolling(window).mean()) / (factor_df.rolling(window).std() + 1e-8)
        past_perf = returns_df.rolling(window).apply(lambda x: (1+x).prod()-1).shift(1)

        common_dates = z_factor.index.intersection(past_perf.index)
        crowding = []
        for date in common_dates:
            z_row = z_factor.loc[date].dropna()
            p_row = past_perf.loc[date].dropna()
            common = z_row.index.intersection(p_row.index)
            if len(common) > 5:
                corr = z_row[common].corr(p_row[common], method='spearman')
                crowding.append((date, corr))

        if not crowding:
            return pd.Series(dtype=float)
        return pd.DataFrame(crowding, columns=['date', 'crowding']).set_index('date')['crowding']


class FactorResearchReport:
    """Generate comprehensive factor research report."""

    @staticmethod
    def generate_report(
        factor_name: str,
        factor_df: pd.DataFrame,
        returns: pd.DataFrame
    ) -> Dict:
        ic_1d = ICAnalyzer.compute_ic(factor_df, returns, horizon=1)
        ic_5d = ICAnalyzer.compute_ic(factor_df, returns, horizon=5)
        ic_21d = ICAnalyzer.compute_ic(factor_df, returns, horizon=21)

        decay = ICAnalyzer.ic_decay(factor_df, returns)
        quintile = ICAnalyzer.quintile_analysis(factor_df, returns, horizon=1)
        crowding = ICAnalyzer.factor_crowding(factor_df, returns)

        return {
            "factor_name": factor_name,
            "ic_1d": ICAnalyzer.ic_summary(ic_1d),
            "ic_5d": ICAnalyzer.ic_summary(ic_5d),
            "ic_21d": ICAnalyzer.ic_summary(ic_21d),
            "decay_table": decay,
            "quintile": quintile,
            "crowding": crowding
        }
