import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.math_utils import (
    exponential_decay_matrix,
    weighted_svd,
    stiefel_projection,
    rbf_graph_init,
    soft_threshold,
    sym_proj,
    ensure_psd,
    condition_number_2norm,
)


def test_exponential_decay_matrix_shape():
    Omega = exponential_decay_matrix(10)
    assert Omega.shape == (10, 10)


def test_exponential_decay_matrix_most_recent_weight():
    Omega = exponential_decay_matrix(10, 0.997)
    assert abs(Omega[9, 9] - 1.0) < 1e-10


def test_stiefel_projection_orthonormality():
    rng = np.random.default_rng(0)
    M = rng.standard_normal((10, 3))
    Q = stiefel_projection(M)
    np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1e-10)


def test_rbf_graph_symmetry():
    rng = np.random.default_rng(0)
    B = rng.standard_normal((8, 3))
    W = rbf_graph_init(B)
    assert np.allclose(W, W.T)


def test_rbf_graph_zero_diagonal():
    B = np.random.default_rng(0).standard_normal((8, 3))
    W = rbf_graph_init(B)
    assert np.allclose(np.diag(W), 0)


def test_rbf_graph_nonnegative():
    B = np.random.default_rng(0).standard_normal((8, 3))
    W = rbf_graph_init(B)
    assert np.all(W >= 0)


def test_soft_threshold_zeroing():
    x = np.array([0.5, -0.3, 0.1, -0.05])
    r = soft_threshold(x, 0.2)
    assert r[2] == 0.0 and r[3] == 0.0 and r[0] > 0 and r[1] < 0


def test_ensure_psd_nonneg_eigenvalues():
    A = np.array([[1.0, -2.0], [-2.0, 1.0]])
    S = ensure_psd(A)
    assert np.all(np.linalg.eigvalsh(S) >= -1e-10)


def test_condition_number_positive():
    S = np.eye(5) * 2
    cn = condition_number_2norm(S)
    assert cn > 0 and abs(cn - 1.0) < 1e-8


def test_weighted_svd_reconstruction():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((10, 50))
    Omega = exponential_decay_matrix(50)
    B, F, _ = weighted_svd(X, Omega, k=3)
    assert B.shape == (10, 3)
    assert F.shape == (3, 50)
