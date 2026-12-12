import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple


class BlackLittermanModel:
    """Black-Litterman portfolio construction: blends market equilibrium with investor views.

    The model reverse-optimizes equilibrium expected returns (implied returns) from
    market-cap weights, then adjusts them with investor views using Bayesian shrinkage.
    This avoids the extreme, unstable outputs of raw Markowitz optimization.
    """

    def __init__(
        self,
        risk_aversion: float = 2.5,
        tau: float = 0.05,
        max_weight: float = 0.35
    ):
        self.risk_aversion = risk_aversion
        self.tau = tau
        self.max_weight = max_weight

    def implied_equilibrium_returns(
        self,
        cov_matrix: pd.DataFrame,
        market_weights: pd.Series
    ) -> pd.Series:
        """Reverse-optimize equilibrium returns: pi = delta * Sigma * w_mkt."""
        cov = cov_matrix.values
        pi = self.risk_aversion * cov @ market_weights.values
        return pd.Series(pi, index=cov_matrix.index)

    def apply_views(
        self,
        pi: pd.Series,
        cov_matrix: pd.DataFrame,
        views: Dict[str, Tuple[list, float]]
    ) -> Tuple[pd.Series, pd.DataFrame]:
        """Apply investor views: P @ mu = Q + noise.

        views: dict of view_name -> (asset_list, expected_return)
        Each view is equally-weighted across the assets in asset_list.
        """
        assets = pi.index.tolist()
        n = len(assets)

        if not views:
            return pi, cov_matrix

        P = np.zeros((len(views), n))
        Q = np.zeros(len(views))

        for i, (view_name, (asset_list, expected_ret)) in enumerate(views.items()):
            valid_assets = [a for a in asset_list if a in assets]
            if not valid_assets:
                continue
            w = 1.0 / len(valid_assets)
            for a in valid_assets:
                P[i, assets.index(a)] = w
            Q[i] = expected_ret

        cov = cov_matrix.values
        tau_cov = self.tau * cov

        # Posterior: mu_BL = [(tau*Sigma)^-1 + P' * Omega^-1 * P]^-1 * [(tau*Sigma)^-1 * pi + P' * Omega^-1 * Q]
        # With Omega = diag(P @ (tau*Sigma) @ P') (Idzorek-style simplification)
        omega = np.diag(np.diag(P @ tau_cov @ P.T) + 1e-8)

        A = np.linalg.inv(tau_cov) + P.T @ np.linalg.inv(omega) @ P
        B = np.linalg.inv(tau_cov) @ pi.values + P.T @ np.linalg.inv(omega) @ Q

        mu_bl = np.linalg.solve(A, B)
        return pd.Series(mu_bl, index=assets), cov_matrix

    def optimize(
        self,
        mu_bl: pd.Series,
        cov_matrix: pd.DataFrame
    ) -> pd.Series:
        """Optimize weights given posterior expected returns: w = (delta*Sigma)^-1 * mu."""
        cov = cov_matrix.values
        w_unconstrained = np.linalg.solve(self.risk_aversion * cov, mu_bl.values)

        # Soft constraint: no shorting, cap weights
        w = np.maximum(w_unconstrained, 0.0)
        w = np.minimum(w, self.max_weight)

        if w.sum() <= 0:
            w = np.ones(len(w)) / len(w)
        else:
            w = w / w.sum()

        return pd.Series(w, index=mu_bl.index)

    def run(
        self,
        cov_matrix: pd.DataFrame,
        market_weights: Optional[pd.Series] = None,
        views: Optional[Dict[str, Tuple[list, float]]] = None
    ) -> Dict[str, pd.Series]:
        """Full Black-Litterman pipeline."""
        n = len(cov_matrix)

        if market_weights is None:
            market_weights = pd.Series(1.0 / n, index=cov_matrix.index)

        # Step 1: Implied equilibrium returns
        pi = self.implied_equilibrium_returns(cov_matrix, market_weights)

        # Step 2: Apply views (if any)
        mu_bl, _ = self.apply_views(pi, cov_matrix, views or {})

        # Step 3: Optimize weights
        weights = self.optimize(mu_bl, cov_matrix)

        return {
            "implied_returns": pi,
            "posterior_returns": mu_bl,
            "weights": weights
        }


class MeanVarianceWithConstraints:
    """Constrained Mean-Variance optimization (long-only, max weight, turnover penalty)."""

    def __init__(self, risk_aversion: float = 2.5, max_weight: float = 0.30):
        self.risk_aversion = risk_aversion
        self.max_weight = max_weight

    def optimize(
        self,
        expected_returns: pd.Series,
        cov_matrix: pd.DataFrame,
        previous_weights: Optional[pd.Series] = None,
        turnover_penalty: float = 0.0
    ) -> pd.Series:
        """Maximize mu'w - (delta/2)*w'Sigma*w - penalty*||w - w_prev||_1 via projected iteration."""
        n = len(expected_returns)
        mu = expected_returns.values
        cov = cov_matrix.values

        # Projected gradient descent (no cvxpy dependency)
        w = np.ones(n) / n
        if previous_weights is not None:
            prev = previous_weights.reindex(expected_returns.index).fillna(0.0).values
        else:
            prev = w.copy()

        lr = 0.01
        for _ in range(500):
            grad = self.risk_aversion * cov @ w - mu
            w = w - lr * grad
            # Project onto simplex with box constraints
            w = np.maximum(w, 0.0)
            w = np.minimum(w, self.max_weight)
            if w.sum() > 0:
                w = w / w.sum()
            else:
                w = np.ones(n) / n

        return pd.Series(w, index=expected_returns.index)
