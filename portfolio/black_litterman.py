from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from portfolio.constraints import solve_long_only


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

        rows, targets = [], []
        for asset_list, expected_ret in views.values():
            valid = [a for a in asset_list if a in assets]
            if not valid:
                continue
            row = np.zeros(n)
            row[[assets.index(a) for a in valid]] = 1.0 / len(valid)
            rows.append(row)
            targets.append(expected_ret)
        if not rows:
            return pi, cov_matrix
        P, Q = np.array(rows), np.array(targets)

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
        """Long-only, capped mean-variance weights on the posterior returns."""
        cov, mu = cov_matrix.to_numpy(), mu_bl.to_numpy()
        w = solve_long_only(lambda w: 0.5 * self.risk_aversion * w @ cov @ w - w @ mu,
                            len(mu), self.max_weight)
        return pd.Series(w, index=mu_bl.index)

    def run(
        self,
        cov_matrix: pd.DataFrame,
        market_weights: Optional[pd.Series] = None,
        views: Optional[Dict[str, Tuple[list, float]]] = None
    ) -> Dict[str, pd.Series]:
        """Full pipeline. cov_matrix and view returns must use the same (annual) units."""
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
