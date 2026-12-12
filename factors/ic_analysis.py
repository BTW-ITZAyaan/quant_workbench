import numpy as np
import pandas as pd
from typing import Dict, Tuple, List

class ICAnalyzer:
    """Information Coefficient Analysis for factor evaluation and decay measurement."""

    @staticmethod
    def compute_ic(
        factor_df: pd.DataFrame,
        forward_returns: pd.DataFrame,
        horizon: int = 1,
        method: str = 'spearman'
    ) -> pd.Series:
        """Compute IC time series between factor and forward returns."""
        fwd = forward_returns.shift(-horizon)

        ic_values = []
        for date in factor_df.index:
            if date in fwd.index:
                f_row = factor_df.loc[date].dropna()
                r_row = fwd.loc[date].dropna()
                common = f_row.index.intersection(r_row.index)
                if len(common) >= 3:
                    corr = f_row[common].corr(r_row[common], method=method)
                    ic_values.append((date, corr))
                else:
                    ic_values.append((date, np.nan))
            else:
                ic_values.append((date, np.nan))

        return pd.DataFrame(ic_values, columns=['date', 'ic']).set_index('date')['ic'].dropna()

    @staticmethod
    def ic_summary(ic_series: pd.Series) -> Dict[str, float]:
        """Summary statistics for IC series."""
        ic = ic_series.dropna()
        if len(ic) == 0:
            return {}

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

        quantile_returns = []
        for date in factor_df.index:
            if date not in fwd.index:
                continue
            f_row = factor_df.loc[date].dropna()
            r_row = fwd.loc[date].dropna()
            common = f_row.index.intersection(r_row.index)

            if len(common) < n_quantiles * 3:
                continue

            f_clean = f_row[common]
            r_clean = r_row[common]

            # Rank and assign quantiles
            ranks = f_clean.rank(method='first')
            bins = pd.qcut(ranks, n_quantiles, labels=False, duplicates='drop')

            q_returns = r_clean.groupby(bins).mean()
            quantile_returns.append(q_returns)

        if not quantile_returns:
            return {}

        qdf = pd.DataFrame(quantile_returns).mean()
        qdf.index = [f"Q{i+1}" for i in qdf.index]

        # Long-short spread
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
        """Estimate factor crowding via correlation of factor weights with forward returns."""
        # Rolling z-score of factor
        z_factor = (factor_df - factor_df.rolling(window).mean()) / (factor_df.rolling(window).std() + 1e-8)

        # Crowding proxy: how much factor z-score aligns with past performance
        # High crowding = factor has been working recently = more people in the trade
        past_perf = returns_df.rolling(window).apply(lambda x: (1+x).prod()-1).shift(1)

        crowding = []
        for date in z_factor.index:
            if date in past_perf.index:
                z_row = z_factor.loc[date].dropna()
                p_row = past_perf.loc[date].dropna()
                common = z_row.index.intersection(p_row.index)
                if len(common) > 10:
                    corr = z_row[common].corr(p_row[common], method='spearman')
                    crowding.append((date, corr))

        return pd.DataFrame(crowding, columns=['date', 'crowding']).set_index('date')['crowding']


class FactorResearchReport:
    """Generate comprehensive factor research report."""

    @staticmethod
    def generate_report(
        factor_name: str,
        factor_df: pd.DataFrame,
        returns: pd.DataFrame
    ) -> Dict:
        """Full IC, decay, quintile, and crowding analysis."""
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
