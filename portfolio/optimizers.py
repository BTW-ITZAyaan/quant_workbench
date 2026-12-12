import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch

try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False

class PortfolioOptimizer:
    """Institutional portfolio construction methods: Risk Parity, HRP, Mean-Variance."""

    @staticmethod
    def risk_parity(cov_matrix: pd.DataFrame) -> pd.Series:
        """Equal Risk Contribution (Risk Parity) portfolio weights."""
        n = len(cov_matrix)
        cov = cov_matrix.values

        # Inverse volatility (simpler risk parity approximation)
        inv_vol = 1.0 / np.sqrt(np.diag(cov) + 1e-8)
        weights = inv_vol / np.sum(inv_vol)

        # If cvxpy available, refine with iterative risk parity
        if HAS_CVXPY:
            try:
                w = cp.Variable(n)
                risk = cp.quad_form(w, cov)
                objective = cp.Minimize(cp.sum_squares(w * (cov @ w) / risk - 1.0 / n))
                constraints = [w >= 0.0, cp.sum(w) == 1.0]
                prob = cp.Problem(objective, constraints)
                prob.solve(solver=cp.ECOS)
                if w.value is not None:
                    weights = np.maximum(w.value, 0.0)
                    weights /= np.sum(weights)
            except Exception:
                pass

        return pd.Series(weights, index=cov_matrix.index)

    @staticmethod
    def hierarchical_risk_parity(returns: pd.DataFrame) -> pd.Series:
        """Hierarchical Risk Parity (HRP) using tree clustering."""
        # Clean returns and drop empty columns
        clean_ret = returns.dropna(how='all', axis=1).dropna(how='all', axis=0)
        n_assets = clean_ret.shape[1]

        # Edge cases: 0 or 1 asset
        if n_assets == 0:
            return pd.Series(dtype=float)
        if n_assets == 1:
            return pd.Series([1.0], index=clean_ret.columns)

        corr = clean_ret.corr().fillna(0.0)
        dist = np.sqrt(0.5 * np.clip(1.0 - corr.values, 0.0, 2.0))

        # Condense distance matrix
        from scipy.spatial.distance import squareform
        condensed_dist = squareform(dist, checks=False)

        if len(condensed_dist) == 0:
            return pd.Series(1.0 / n_assets, index=clean_ret.columns)

        link = sch.linkage(condensed_dist, method='ward')
        sort_ix = sch.leaves_list(link)
        sort_ix = corr.index[sort_ix].tolist()

        def get_quasi_diag(link):
            link = link.astype(int)
            sort_ix = [link[-1, 0], link[-1, 1]]
            num_items = link[-1, 3]
            while sort_ix[0] >= num_items:
                sort_ix = [link[sort_ix[0] - num_items, 0], link[sort_ix[0] - num_items, 1]] + sort_ix[1:]
            while sort_ix[1] >= num_items:
                sort_ix = sort_ix[:1] + [link[sort_ix[1] - num_items, 0], link[sort_ix[1] - num_items, 1]]
            return sort_ix

        def get_cluster_var(cov, cluster_items):
            cov_slice = cov.loc[cluster_items, cluster_items]
            inv_diag = 1.0 / np.diag(cov_slice)
            par = inv_diag / np.sum(inv_diag)
            return np.dot(par, np.dot(cov_slice, par))

        def recursive_bisection(cov, sort_ix):
            weights = pd.Series(1.0, index=sort_ix)
            cluster_items = [sort_ix]
            while len(cluster_items) > 0:
                cluster_items = [i[j:k] for i in cluster_items for j, k in ((0, len(i) // 2), (len(i) // 2, len(i))) if len(i) > 1]
                for i in range(0, len(cluster_items), 2):
                    c1, c2 = cluster_items[i], cluster_items[i+1]
                    v1 = get_cluster_var(cov, c1)
                    v2 = get_cluster_var(cov, c2)
                    alpha = 1 - v1 / (v1 + v2)
                    weights[c1] *= alpha
                    weights[c2] *= (1 - alpha)
            return weights

        cov = clean_ret.cov().fillna(0.0)
        hrp_weights = recursive_bisection(cov, sort_ix)
        total_w = hrp_weights.sum()
        if total_w == 0 or np.isnan(total_w):
            return pd.Series(1.0 / n_assets, index=clean_ret.columns)
        return hrp_weights / total_w

    @staticmethod
    def max_sharpe(expected_returns: pd.Series, cov_matrix: pd.DataFrame, max_weight: float = 0.2) -> pd.Series:
        """Markowitz Maximum Sharpe Ratio portfolio with weight constraints."""
        n = len(expected_returns)

        if HAS_CVXPY:
            try:
                mu = expected_returns.values
                cov = cov_matrix.values

                w = cp.Variable(n)
                k = cp.Variable()

                objective = cp.Minimize(cp.quad_form(w, cov))
                constraints = [
                    cp.sum(w) == k,
                    mu @ w == 1.0,
                    w >= 0.0,
                    w <= max_weight * k,
                    k == 1.0
                ]

                prob = cp.Problem(objective, constraints)
                prob.solve(solver=cp.ECOS)
                if w.value is not None:
                    weights = np.maximum(w.value, 0.0)
                    weights /= np.sum(weights)
                    return pd.Series(weights, index=expected_returns.index)
            except Exception:
                pass

        # Fallback: Inverse volatility weighted by expected returns
        vol = np.sqrt(np.diag(cov_matrix.values) + 1e-8)
        weights = expected_returns.values / vol
        weights = np.maximum(weights, 0.0)
        weights = np.minimum(weights, max_weight)
        weights /= np.sum(weights)
        return pd.Series(weights, index=expected_returns.index)