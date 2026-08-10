"""Covariance estimation utilities for MINGLE.

Provides sample, factor-model, and MINGLE representation covariance estimators,
all supporting optional exponential-decay weighting via a diagonal Ω matrix.
"""

from typing import Optional, Tuple

import numpy as np

from src.utils.math_utils import ensure_psd, sym_proj, weighted_svd


def sample_covariance(
    X: np.ndarray,
    Omega: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute the (optionally weighted) sample covariance matrix.

    Parameters
    ----------
    X:
        n_assets × T matrix of (log) returns.
    Omega:
        T × T diagonal weight matrix.  When ``None``, all observations receive
        equal weight.

    Returns
    -------
    np.ndarray
        n_assets × n_assets symmetric PSD covariance matrix.
    """
    n, T = X.shape

    if Omega is not None:
        w = np.diag(Omega)
        w_sum = w.sum()
        if w_sum <= 0:
            raise ValueError("Omega weights must sum to a positive value.")
        w_norm = w / w_sum
        mean_x = X @ w_norm  # n,
        Xc = X - mean_x[:, None]
        S = Xc @ np.diag(w_norm) @ Xc.T
    else:
        mean_x = X.mean(axis=1)
        Xc = X - mean_x[:, None]
        S = Xc @ Xc.T / T

    S = sym_proj(S)
    return ensure_psd(S)


def factor_covariance(
    X: np.ndarray,
    k: int,
    Omega: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a rank-k factor-model covariance via weighted SVD.

    Fits the model X ≈ B F where B is n × k (Stiefel) and F is k × T, then
    constructs the structured covariance Σ = B Σ_F Bᵀ + Ψ.

    Parameters
    ----------
    X:
        n_assets × T return matrix.
    k:
        Number of latent factors.
    Omega:
        T × T diagonal weight matrix.  Defaults to the identity.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(Sigma, B, F)`` where

        * ``Sigma`` — n × n structured covariance (PSD).
        * ``B``     — n × k loading matrix (columns orthonormal).
        * ``F``     — k × T factor-return matrix.
    """
    n, T = X.shape
    if Omega is None:
        Omega = np.eye(T)

    B, F, _ = weighted_svd(X, Omega, k)

    omega_diag = np.diag(Omega)
    w_sum = omega_diag.sum()
    weights = omega_diag / w_sum

    # Factor covariance (k × k)
    Sigma_F = F @ np.diag(weights) @ F.T

    # Idiosyncratic variances (diagonal)
    residuals = X - B @ F
    psi_vec = np.diag(residuals @ np.diag(omega_diag) @ residuals.T) / w_sum
    Psi = np.diag(psi_vec)

    Sigma = B @ Sigma_F @ B.T + Psi
    Sigma = ensure_psd(Sigma)

    return Sigma, B, F


def representation_covariance(
    B: np.ndarray,
    F: np.ndarray,
    X: np.ndarray,
    Omega: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the representation covariance from pre-fitted MINGLE factors.

    Given MINGLE outputs B and F, constructs the structured covariance estimate

        Σ_R = B Σ_F Bᵀ + Ψ

    Parameters
    ----------
    B:
        n_assets × k loading matrix from MINGLE.
    F:
        k × T factor-return matrix from MINGLE.
    X:
        n_assets × T return matrix (used to estimate residual variances).
    Omega:
        T × T diagonal weight matrix.  Defaults to the identity.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(Sigma_R, Sigma_F, Psi)`` where

        * ``Sigma_R`` — n × n total covariance (PSD).
        * ``Sigma_F`` — k × k factor covariance.
        * ``Psi``     — n × n diagonal idiosyncratic covariance.
    """
    n, T = X.shape
    if Omega is None:
        Omega = np.eye(T)

    omega_diag = np.diag(Omega)
    w_sum = omega_diag.sum()
    weights = omega_diag / w_sum

    Sigma_F = F @ np.diag(weights) @ F.T

    residuals = X - B @ F
    psi_vec = np.diag(residuals @ np.diag(omega_diag) @ residuals.T) / w_sum
    Psi = np.diag(psi_vec)

    Sigma_R = B @ Sigma_F @ B.T + Psi
    Sigma_R = ensure_psd(Sigma_R)

    return Sigma_R, Sigma_F, Psi
