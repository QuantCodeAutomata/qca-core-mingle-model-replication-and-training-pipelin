import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.mingle.adaptive_cutv import (
    adaptive_cutv,
    contagion_cut_weights,
    equal_weight_within_leaves,
    covariance_to_similarity,
)


def make_block_cov(n_blocks=3, block_size=5, seed=42):
    rng = np.random.default_rng(seed)
    n = n_blocks * block_size
    Sigma = np.eye(n) * 0.01
    for b in range(n_blocks):
        idx = slice(b * block_size, (b + 1) * block_size)
        bl = rng.random((block_size, block_size))
        Sigma[idx, idx] = bl @ bl.T + np.eye(block_size)
    return Sigma


def test_adaptive_cutv_returns_C_clusters():
    Sigma = make_block_cov(4, 5)
    leaves, _ = adaptive_cutv(Sigma, C=4)
    assert len(leaves) == 4


def test_adaptive_cutv_covers_all_assets():
    Sigma = make_block_cov(4, 5)
    leaves, _ = adaptive_cutv(Sigma, C=4)
    assert sorted([a for l in leaves for a in l]) == list(range(20))


def test_equal_weight_sums():
    leaves = [[0, 1, 2], [3, 4], [5]]
    w = equal_weight_within_leaves(leaves, 6)
    assert abs(w.sum() - 1.0) < 1e-8 and np.all(w >= 0)


def test_contagion_cut_sums():
    rng = np.random.default_rng(0)
    W_g = np.abs(rng.standard_normal((7, 7)))
    W_g = (W_g + W_g.T) / 2
    np.fill_diagonal(W_g, 0)
    w = contagion_cut_weights([[0, 1, 2], [3, 4], [5, 6]], W_g, 7)
    assert abs(w.sum() - 1.0) < 1e-8


def test_similarity_matrix():
    Sigma = np.array([[4.0, 1.0], [1.0, 9.0]])
    S = covariance_to_similarity(Sigma)
    assert S.shape == (2, 2)
    np.testing.assert_allclose(S[0, 1], abs(1.0 / (2.0 * 3.0)), atol=1e-8)
