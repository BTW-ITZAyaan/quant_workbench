"""Shared long-only, fully-invested, capped-weight solver."""
import numpy as np
from scipy.optimize import minimize


def solve_long_only(objective, n: int, max_weight: float = 1.0, start=None) -> np.ndarray:
    """Minimise objective(w) subject to sum(w) = 1 and 0 <= w <= cap.

    A cap too tight to be fully invested is relaxed to 1/n.
    """
    cap = max(max_weight, 1.0 / n)
    x0 = np.full(n, 1.0 / n) if start is None else start
    result = minimize(objective, x0, method="SLSQP", bounds=[(0.0, cap)] * n,
                      constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                      options={"maxiter": 1000, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"Optimisation did not converge: {result.message}")
    w = np.clip(result.x, 0.0, cap)
    return w / w.sum()
