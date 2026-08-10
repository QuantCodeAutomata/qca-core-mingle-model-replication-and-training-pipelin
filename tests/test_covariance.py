import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.mingle.covariance import sample_covariance, factor_covariance, representation_covariance


def test_sample_cov_symmetric():
    X = np.random.default_rng(42).standard_normal((20, 100))
    S = sample_covariance(X)
    assert np.allclose(S, S.T)


def test_sample_cov_psd():
    X = np.random.default_rng(42).standard_normal((20, 100))
    S = sample_covariance(X)
    assert np.all(np.linalg.eigvalsh(S) >= -1e-10)


def test_factor_cov_shape():
    X = np.random.default_rng(42).standard_normal((15, 80))
    Sb, B, F = factor_covariance(X, k=3)
    assert Sb.shape == (15, 15) and B.shape == (15, 3)


def test_factor_cov_symmetric():
    X = np.random.default_rng(42).standard_normal((15, 80))
    Sb, _, _ = factor_covariance(X, k=3)
    assert np.allclose(Sb, Sb.T)


def test_repr_cov_psd():
    rng = np.random.default_rng(42)
    p, T, k = 10, 60, 3
    B = np.linalg.qr(rng.standard_normal((p, k)))[0]
    F = rng.standard_normal((k, T)) * 0.01
    X = B @ F + rng.standard_normal((p, T)) * 0.005
    Sr, _, _ = representation_covariance(B, F, X)
    assert np.all(np.linalg.eigvalsh(Sr) >= -1e-8)
