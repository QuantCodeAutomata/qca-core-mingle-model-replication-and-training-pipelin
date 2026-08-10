import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.mingle.model import MINGLEConfig, MINGLEModel
from src.utils.math_utils import exponential_decay_matrix


def make_small_problem(p=10, T=50, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((p, T)) * 0.01
    return X, exponential_decay_matrix(T)


def test_mingle_convergence():
    X, Omega = make_small_problem()
    state = MINGLEModel(MINGLEConfig(k=3, max_iter=30)).fit(X, Omega)
    assert state.B.shape == (10, 3)
    assert state.F.shape == (3, 50)
    assert state.W.shape == (10, 10)
    assert len(state.obj_history) > 0


def test_mingle_graph_constraints():
    X, Omega = make_small_problem()
    state = MINGLEModel(MINGLEConfig(k=3, max_iter=30)).fit(X, Omega)
    W = state.W
    assert np.allclose(W, W.T, atol=1e-6)
    assert np.all(W >= -1e-8)
    assert np.allclose(np.diag(W), 0, atol=1e-8)


def test_objective_finite():
    X, Omega = make_small_problem()
    state = MINGLEModel(MINGLEConfig(k=3, max_iter=20)).fit(X, Omega)
    assert all(np.isfinite(o) for o in state.obj_history)


def test_mingle_edge_case_small_T():
    X, Omega = make_small_problem(p=6, T=15)
    state = MINGLEModel(MINGLEConfig(k=2, max_iter=10)).fit(X, Omega)
    assert state.B is not None


def test_mingle_covariance_psd():
    X, Omega = make_small_problem()
    state = MINGLEModel(MINGLEConfig(k=3, max_iter=30)).fit(X, Omega)
    from src.mingle.covariance import representation_covariance
    Sigma_R, _, _ = representation_covariance(state.B, state.F, X, Omega)
    assert np.all(np.linalg.eigvalsh(Sigma_R) >= -1e-8)
