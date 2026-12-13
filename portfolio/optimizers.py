"""Risk Parity, Hierarchical Risk Parity and Max Sharpe."""
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

from portfolio.constraints import solve_long_only


class PortfolioOptimizer:
    @staticmethod
    def risk_parity(cov_matrix: pd.DataFrame) -> pd.Series:
        """Equal risk contribution, via the convex form 0.5 x'Cx - mean(log x)."""
        cov = cov_matrix.to_numpy()
        n = len(cov)
        cov = cov / np.mean(np.diag(cov))  # scale does not change the weights
        x0 = 1.0 / np.sqrt(np.diag(cov))
        result = minimize(
            lambda x: 0.5 * x @ cov @ x - np.log(x).sum() / n,
            x0 / np.sqrt(n),
            jac=lambda x: cov @ x - 1.0 / (n * x),
            method="L-BFGS-B", bounds=[(1e-9, None)] * n, options={"ftol": 1e-14, "gtol": 1e-10},
        )
        return pd.Series(result.x / result.x.sum(), index=cov_matrix.index)

    @staticmethod
    def max_sharpe(expected_returns: pd.Series, cov_matrix: pd.DataFrame, max_weight: float = 0.35,
                   risk_free_rate: float = 0.02) -> pd.Series:
        """Long-only maximum Sharpe ratio. expected_returns and cov_matrix must be annualised."""
        mu = expected_returns.to_numpy() - risk_free_rate
        cov = cov_matrix.to_numpy()
        w = solve_long_only(lambda w: -(w @ mu) / np.sqrt(w @ cov @ w + 1e-12), len(mu), max_weight)
        return pd.Series(w, index=expected_returns.index)

    @staticmethod
    def hierarchical_risk_parity(returns: pd.DataFrame) -> pd.Series:
        """Lopez de Prado's HRP: cluster, order, then split risk by recursive bisection."""
        clean = returns.dropna(how="all", axis=1).dropna(how="all", axis=0)
        n = clean.shape[1]
        if n == 0:
            return pd.Series(dtype=float)
        if n == 1:
            return pd.Series([1.0], index=clean.columns)

        cov = clean.cov().fillna(0.0)
        corr = clean.corr().fillna(0.0)
        dist = np.sqrt(0.5 * np.clip(1.0 - corr.to_numpy(), 0.0, 2.0))
        np.fill_diagonal(dist, 0.0)
        link = sch.linkage(squareform(dist, checks=False), method="single")
        order = corr.index[sch.leaves_list(link)].tolist()

        def cluster_variance(items):
            block = cov.loc[items, items].to_numpy()
            inverse = 1.0 / (np.diag(block) + 1e-12)
            w = inverse / inverse.sum()
            return w @ block @ w

        weights = pd.Series(1.0, index=order)
        clusters = [order]
        while clusters:
            items = clusters.pop()
            if len(items) < 2:
                continue
            left, right = items[: len(items) // 2], items[len(items) // 2:]
            v_left, v_right = cluster_variance(left), cluster_variance(right)
            alpha = 1.0 - v_left / (v_left + v_right) if v_left + v_right > 0 else 0.5
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            clusters += [left, right]
        return weights / weights.sum()
