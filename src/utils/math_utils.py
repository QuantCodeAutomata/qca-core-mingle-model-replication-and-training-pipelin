"""Mathematical utilities for MINGLE.

Provides matrix operations, graph initialisation helpers, and linear-algebra
primitives used throughout the ADMM solver.
"""

from typing import Tuple

import numpy as np
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------------------
# Exponential decay weighting
# ---------------------------------------------------------------------------

def exponential_decay_matrix(T: int, omega: float = 0.997) -> np.ndarray:
    """Build a T×T diagonal exponential-decay weight matrix Ω.

    The most-recent observation (index T-1) receives weight ``omega^0 = 1``
    and earlier observations receive geometrically decreasing weights.

    Parameters
    ----------
    T:
        Number of time steps.
    omega:
        Decay factor in (0, 1].

    Returns
    -------
    np.ndarray
        T×T diagonal matrix where ``Ω[t, t] = omega^(T-1-t)``.
    """
    exponents = np.arange(T - 1, -1, -1, dtype=float)  # T-1, T-2, ..., 0
    weights = omega ** exponents
    return np.diag(weights)


# ---------------------------------------------------------------------------
# Weighted SVD (initialisation)
# ---------------------------------------------------------------------------

def weighted_svd(
    X: np.ndarray,
    Omega: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a rank-k weighted SVD of X with weight matrix Ω.

    Solves ``X Ω^{1/2} = U S V^T``, then returns

    * ``B0 = U[:, :k]``  — n_assets × k loading matrix (Stiefel-orthonormal)
    * ``F0 = S[:k,:k] @ V[:, :k].T @ Ω^{-1/2}``  — k × T factor matrix
    * ``Omega``  — the original diagonal weight matrix (passed through for
      downstream convenience)

    Parameters
    ----------
    X:
        n_assets × T data matrix of (log) returns.
    Omega:
        T × T diagonal weight matrix (e.g. from :func:`exponential_decay_matrix`).
    k:
        Number of factors to retain.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(B0, F0, Omega)``
    """
    omega_diag = np.diag(Omega)
    omega_sqrt = np.sqrt(np.maximum(omega_diag, 0.0))
    omega_neg_sqrt = np.where(omega_sqrt > 0, 1.0 / omega_sqrt, 0.0)

    Omega_sqrt = np.diag(omega_sqrt)
    Omega_neg_sqrt = np.diag(omega_neg_sqrt)

    XW = X @ Omega_sqrt  # n_assets × T

    U, s, Vt = np.linalg.svd(XW, full_matrices=False)

    B0 = U[:, :k]  # n_assets × k

    S_k = np.diag(s[:k])          # k × k
    V_k = Vt[:k, :].T             # T × k

    F0 = S_k @ V_k.T @ Omega_neg_sqrt  # k × T

    return B0, F0, Omega


# ---------------------------------------------------------------------------
# Stiefel manifold projection
# ---------------------------------------------------------------------------

def stiefel_projection(M: np.ndarray) -> np.ndarray:
    """Project a matrix onto the Stiefel manifold via polar decomposition.

    For an n × k matrix M, returns Q = U @ Vt where M = U S Vt.

    Parameters
    ----------
    M:
        n × k matrix to project.

    Returns
    -------
    np.ndarray
        n × k matrix with orthonormal columns (Q^T Q = I_k).
    """
    U, _s, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


# ---------------------------------------------------------------------------
# RBF graph initialisation
# ---------------------------------------------------------------------------

def rbf_graph_init(
    B: np.ndarray,
    zero_diagonal: bool = True,
) -> np.ndarray:
    """Initialise a similarity graph via the RBF (Gaussian) kernel.

    Given an n × k loading matrix B, computes

        w_{ij} = exp(-||b_i - b_j||^2 / (2 * σ̂^2))

    where σ̂² is the *median* pairwise squared distance (bandwidth heuristic).

    Parameters
    ----------
    B:
        n × k matrix whose rows are asset feature vectors.
    zero_diagonal:
        If True (default) the diagonal is set to zero so assets are not
        self-connected.

    Returns
    -------
    np.ndarray
        n × n symmetric non-negative weight matrix.
    """
    sq_dists = cdist(B, B, metric="sqeuclidean")  # n × n

    # Bandwidth: median of all pairwise squared distances (exclude diagonal)
    mask = ~np.eye(B.shape[0], dtype=bool)
    sigma2 = float(np.median(sq_dists[mask]))
    if sigma2 <= 0.0:
        sigma2 = 1.0  # fallback to avoid division by zero

    W = np.exp(-sq_dists / (2.0 * sigma2))

    # Symmetrize (should already be symmetric, but enforce numerically)
    W = (W + W.T) / 2.0

    if zero_diagonal:
        np.fill_diagonal(W, 0.0)

    return W


# ---------------------------------------------------------------------------
# Soft-thresholding (ℓ1 proximal)
# ---------------------------------------------------------------------------

def soft_threshold(X: np.ndarray, threshold: float) -> np.ndarray:
    """Apply the soft-thresholding (shrinkage) operator element-wise.

    ``soft_threshold(x, τ) = sign(x) * max(|x| - τ, 0)``

    Parameters
    ----------
    X:
        Input array.
    threshold:
        Non-negative shrinkage threshold τ.

    Returns
    -------
    np.ndarray
        Thresholded array of the same shape as X.
    """
    return np.sign(X) * np.maximum(np.abs(X) - threshold, 0.0)


# ---------------------------------------------------------------------------
# Symmetrisation
# ---------------------------------------------------------------------------

def sym_proj(A: np.ndarray) -> np.ndarray:
    """Project a square matrix onto the space of symmetric matrices.

    Parameters
    ----------
    A:
        Square matrix.

    Returns
    -------
    np.ndarray
        ``(A + A.T) / 2``
    """
    return (A + A.T) / 2.0


# ---------------------------------------------------------------------------
# PSD correction
# ---------------------------------------------------------------------------

def ensure_psd(Sigma: np.ndarray, jitter: float = 1e-8) -> np.ndarray:
    """Ensure a symmetric matrix is positive semi-definite.

    Clips negative eigenvalues to zero and adds a small jitter to the diagonal.

    Parameters
    ----------
    Sigma:
        Symmetric matrix (n × n).
    jitter:
        Small positive value added to every diagonal entry after eigen-clipping.

    Returns
    -------
    np.ndarray
        PSD matrix of the same shape.
    """
    Sigma = sym_proj(Sigma)
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    eigvals = np.maximum(eigvals, 0.0)
    result = eigvecs @ np.diag(eigvals) @ eigvecs.T
    result += jitter * np.eye(Sigma.shape[0])
    return result


# ---------------------------------------------------------------------------
# Condition number
# ---------------------------------------------------------------------------

def condition_number_2norm(Sigma: np.ndarray) -> float:
    """Compute the 2-norm condition number of a symmetric PSD matrix.

    Returns the ratio of the largest to the smallest *positive* eigenvalue.
    Returns ``np.inf`` if all eigenvalues are non-positive.

    Parameters
    ----------
    Sigma:
        Symmetric PSD matrix.

    Returns
    -------
    float
        Spectral condition number λ_max / λ_min (among positive eigenvalues).
    """
    eigvals = np.linalg.eigvalsh(Sigma)
    pos = eigvals[eigvals > 0.0]
    if pos.size == 0:
        return float(np.inf)
    return float(pos[-1] / pos[0])
