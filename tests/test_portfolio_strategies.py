import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.portfolio.strategies import (
    equal_weight,
    min_variance,
    compute_portfolio_returns,
    compute_turnover,
    compute_performance_metrics,
)


def test_equal_weight():
    w = equal_weight(10)
    assert abs(w.sum() - 1.0) < 1e-10
    assert np.allclose(w, 0.1)


def test_min_variance_long_only():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 20))
    Sigma = A.T @ A / 20 + np.eye(20) * 0.01
    w = min_variance(Sigma)
    assert abs(w.sum() - 1.0) < 1e-4 and np.all(w >= -1e-6)


def test_portfolio_returns_shape():
    w = np.array([0.5, 0.5])
    r = np.array([[0.01, -0.01], [0.02, 0.0], [-0.01, 0.03]])
    assert compute_portfolio_returns(w, r).shape == (3,)


def test_turnover_zero():
    w = np.array([0.25] * 4)
    assert compute_turnover(w, w) == 0.0


def test_performance_keys():
    r = np.random.default_rng(0).standard_normal(252) * 0.01
    m = compute_performance_metrics(r)
    assert all(k in m for k in ['cagr', 'sharpe', 'calmar', 'max_drawdown', 'total_return'])


def test_positive_sharpe():
    r = np.full(252, 0.001)
    m = compute_performance_metrics(r)
    assert m['sharpe'] > 0
