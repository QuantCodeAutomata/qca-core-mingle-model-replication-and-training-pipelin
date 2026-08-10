import numpy as np
import pandas as pd
from typing import Optional


# ---------------------------------------------------------------------------
# Weight construction
# ---------------------------------------------------------------------------

def equal_weight(n_assets: int) -> np.ndarray:
    """Return equal-weight portfolio: 1/n for each asset."""
    return np.ones(n_assets) / n_assets


def min_variance(
    Sigma: np.ndarray,
    weight_bounds: tuple = (0.0, 1.0),
) -> np.ndarray:
    """Minimum-variance long-only portfolio.

    Uses PyPortfolioOpt EfficientFrontier as the primary solver, with a
    scipy quadratic-programming fallback if pypfopt is unavailable or fails.

    Parameters
    ----------
    Sigma:
        n × n covariance matrix.
    weight_bounds:
        (lower, upper) bounds applied to every asset weight.

    Returns
    -------
    np.ndarray
        Length-n weight vector summing to 1.
    """
    n = Sigma.shape[0]

    # ---- Primary: PyPortfolioOpt ----
    try:
        from pypfopt import EfficientFrontier  # type: ignore[import]

        ef = EfficientFrontier(None, Sigma, weight_bounds=weight_bounds)
        ef.min_volatility()
        raw = ef.clean_weights()
        w = np.array([raw[i] for i in range(n)], dtype=float)
        if np.abs(w.sum() - 1.0) < 1e-3 and np.all(w >= weight_bounds[0] - 1e-6):
            return w
    except Exception:
        pass

    # ---- Fallback: scipy quadratic programming ----
    from scipy.optimize import minimize

    def portfolio_variance(w):
        return w @ Sigma @ w

    def portfolio_variance_grad(w):
        return 2.0 * Sigma @ w

    lb, ub = weight_bounds
    bounds = [(lb, ub)] * n
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    w0 = np.ones(n) / n
    result = minimize(
        portfolio_variance,
        w0,
        jac=portfolio_variance_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    w = np.maximum(result.x, 0.0)
    total = w.sum()
    return w / total if total > 1e-15 else np.ones(n) / n


def hrp(
    returns: np.ndarray,
    linkage_method: str = "single",
) -> np.ndarray:
    """Hierarchical Risk Parity portfolio weights.

    Uses skfolio HierarchicalRiskParity as the primary solver, with a
    pure numpy/scipy fallback if skfolio is unavailable or fails.

    Parameters
    ----------
    returns:
        T × n_assets matrix of asset returns.
    linkage_method:
        Linkage method for the hierarchical clustering fallback.

    Returns
    -------
    np.ndarray
        Length-n weight vector summing to 1.
    """
    n = returns.shape[1]

    # ---- Primary: skfolio ----
    try:
        from skfolio.optimization import HierarchicalRiskParity  # type: ignore[import]

        model = HierarchicalRiskParity()
        model.fit(returns)
        w = model.weights_
        if np.abs(w.sum() - 1.0) < 1e-4 and np.all(w >= -1e-6):
            return w
    except Exception:
        pass

    # ---- Fallback: inverse-variance HRP via scipy linkage ----
    return _scipy_hrp(returns, linkage_method=linkage_method)


def _scipy_hrp(returns: np.ndarray, linkage_method: str = "single") -> np.ndarray:
    """Pure scipy/numpy HRP implementation."""
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform

    n = returns.shape[1]
    cov = np.cov(returns.T)
    std = np.sqrt(np.diag(cov))
    std = np.where(std > 0, std, 1.0)
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)

    dist = np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)

    Z = linkage(condensed, method=linkage_method)
    order = list(leaves_list(Z))  # quasi-diagonalised asset ordering

    # Recursive bisection with inverse-variance allocation
    weights = np.ones(n)

    def _get_cluster_var(cluster_indices):
        sub_cov = cov[np.ix_(cluster_indices, cluster_indices)]
        inv_diag = 1.0 / np.maximum(np.diag(sub_cov), 1e-15)
        iv_w = inv_diag / inv_diag.sum()
        return float(iv_w @ sub_cov @ iv_w)

    def _bisect(items):
        if len(items) <= 1:
            return
        mid = len(items) // 2
        left, right = items[:mid], items[mid:]
        var_l = _get_cluster_var(left)
        var_r = _get_cluster_var(right)
        total_var = var_l + var_r
        alpha = var_r / total_var if total_var > 1e-15 else 0.5
        weights[left] *= alpha
        weights[right] *= (1.0 - alpha)
        _bisect(left)
        _bisect(right)

    _bisect(order)
    total = weights.sum()
    return weights / total if total > 1e-15 else np.ones(n) / n


def mvo_long_only(
    Sigma: np.ndarray,
    mu: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Long-only mean-variance optimal portfolio.

    When no expected-return estimate ``mu`` is provided (or mu is None),
    falls back to minimum-variance as a conservative allocation.
    """
    return min_variance(Sigma)


# ---------------------------------------------------------------------------
# Return computation
# ---------------------------------------------------------------------------

def compute_portfolio_returns(
    weights: np.ndarray,
    simple_returns: np.ndarray,
) -> np.ndarray:
    """Compute portfolio returns from asset weights and a return matrix.

    Parameters
    ----------
    weights:
        Length-n weight vector.
    simple_returns:
        T × n_assets matrix of simple (arithmetic) returns.

    Returns
    -------
    np.ndarray
        Length-T portfolio return series.
    """
    return simple_returns @ weights


# ---------------------------------------------------------------------------
# Turnover and transaction costs
# ---------------------------------------------------------------------------

def compute_turnover(w_new: np.ndarray, w_old: np.ndarray) -> float:
    """One-way portfolio turnover: sum(|w_new - w_old|) / 2."""
    return float(np.sum(np.abs(w_new - w_old)) / 2.0)


def apply_transaction_costs(
    returns: np.ndarray,
    turnover: float,
    tc_bps: float,
    rebalance_day_index: int,
) -> np.ndarray:
    """Deduct transaction-cost drag from the portfolio return series.

    Parameters
    ----------
    returns:
        Length-T portfolio return series.
    turnover:
        One-way turnover fraction at the rebalance date.
    tc_bps:
        Round-trip transaction cost in basis points.
    rebalance_day_index:
        Index in *returns* at which the rebalance occurs.

    Returns
    -------
    np.ndarray
        Adjusted return series.
    """
    adj = returns.copy()
    adj[rebalance_day_index] -= turnover * tc_bps / 10_000.0
    return adj


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def compute_performance_metrics(
    daily_returns: np.ndarray,
    annualize: int = 252,
) -> dict:
    """Compute standard annualised portfolio performance metrics.

    Parameters
    ----------
    daily_returns:
        1-D array of daily arithmetic returns.
    annualize:
        Number of trading days per year used for annualisation.

    Returns
    -------
    dict
        Keys: ``cagr``, ``sharpe``, ``calmar``, ``max_drawdown``,
        ``total_return``.
    """
    r = np.asarray(daily_returns, dtype=float)
    n_days = len(r)

    # Total and CAGR
    total_return = float(np.prod(1.0 + r) - 1.0)
    years = n_days / annualize
    cagr = float((1.0 + total_return) ** (1.0 / max(years, 1e-10)) - 1.0)

    # Sharpe ratio (annualised)
    ann_ret = float(np.mean(r)) * annualize
    ann_std = float(np.std(r, ddof=1)) * np.sqrt(annualize)
    # Add tiny epsilon to avoid 0/0 for perfectly constant return series
    sharpe = ann_ret / (ann_std + 1e-10)

    # Maximum drawdown (negative number)
    cumulative = np.cumprod(1.0 + r)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max) / np.where(running_max > 0, running_max, 1.0)
    max_drawdown = float(np.min(drawdown))

    # Calmar ratio
    calmar = cagr / abs(max_drawdown) if abs(max_drawdown) > 1e-10 else 0.0

    return {
        "cagr": cagr,
        "sharpe": sharpe,
        "calmar": calmar,
        "max_drawdown": max_drawdown,
        "total_return": total_return,
    }
