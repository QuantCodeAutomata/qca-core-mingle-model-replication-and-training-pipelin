"""MINGLE: Manifold-Informed Graph-regularised Low-rank Estimation.

Full ADMM solver for the MINGLE objective with all constraints enforced via
augmented Lagrangian splitting.
"""

import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.spatial.distance import cdist

from src.utils.math_utils import (
    ensure_psd,
    rbf_graph_init,
    soft_threshold,
    stiefel_projection,
    weighted_svd,
)


# ---------------------------------------------------------------------------
# Configuration and state dataclasses
# ---------------------------------------------------------------------------

@dataclass
class MINGLEConfig:
    """Hyper-parameters for the MINGLE ADMM solver.

    Attributes
    ----------
    k:
        Number of latent factors.
    lambda_:
        Graph-Laplacian regularisation weight.
    alpha:
        Sparsity (ℓ1) penalty on V.
    beta:
        Log-barrier weight encouraging large row-sums d.
    delta:
        Off-diagonal F-covariance penalty weight.
    omega:
        Exponential decay factor for the time-weighting matrix Ω.
    rho_B:
        ADMM penalty for the B = Q constraint.
    rho_W:
        ADMM penalty for the W = V constraint.
    rho_d:
        ADMM penalty for the d = W @ 1 constraint.
    epsilon:
        Small constant inside the log barrier log(d + ε).
    max_iter:
        Maximum number of ADMM iterations.
    tol_primal:
        Convergence tolerance for primal residuals.
    tol_dual:
        Convergence tolerance for dual residuals.
    step_size_F:
        Gradient step size for the F-update.
    """

    k: int = 6
    lambda_: float = 0.1
    alpha: float = 2.2
    beta: float = 3.0
    delta: float = 1.0
    omega: float = 0.997
    rho_B: float = 1.0
    rho_W: float = 1.0
    rho_d: float = 1.0
    epsilon: float = 1e-6
    max_iter: int = 200
    tol_primal: float = 1e-4
    tol_dual: float = 1e-4
    step_size_F: float = 0.01


@dataclass
class MINGLEState:
    """Output state of the MINGLE solver.

    Attributes
    ----------
    B:
        n_assets × k loading matrix.
    F:
        k × T factor-return matrix.
    W:
        n_assets × n_assets graph weight matrix (non-negative, symmetric, zero-diagonal).
    d:
        n_assets-length row-sum vector (d ≈ W @ 1).
    Q:
        n_assets × k Stiefel-manifold iterate (Q^T Q = I).
    V:
        n_assets × n_assets sparse graph variable (V ≈ W).
    Y_B:
        Dual variable for B = Q.
    Y_W:
        Dual variable for W = V.
    Y_d:
        Dual variable for W @ 1 = d.
    obj_history:
        Objective value recorded every 10 iterations.
    primal_res_history:
        Maximum primal residual per iteration.
    dual_res_history:
        Maximum dual residual per iteration.
    converged:
        Whether the solver met both convergence tolerances.
    n_iter:
        Number of ADMM iterations performed.
    runtime:
        Wall-clock time in seconds.
    """

    B: np.ndarray
    F: np.ndarray
    W: np.ndarray
    d: np.ndarray
    Q: np.ndarray
    V: np.ndarray
    Y_B: np.ndarray
    Y_W: np.ndarray
    Y_d: np.ndarray
    obj_history: list = field(default_factory=list)
    primal_res_history: list = field(default_factory=list)
    dual_res_history: list = field(default_factory=list)
    converged: bool = False
    n_iter: int = 0
    runtime: float = 0.0


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _offdiag(M: np.ndarray) -> np.ndarray:
    """Return M with its diagonal zeroed out."""
    return M - np.diag(np.diag(M))


def _objective(
    X: np.ndarray,
    B: np.ndarray,
    F: np.ndarray,
    W: np.ndarray,
    V: np.ndarray,
    d: np.ndarray,
    D_B: np.ndarray,
    Omega: np.ndarray,
    lambda_: float,
    alpha: float,
    beta: float,
    delta: float,
    eps: float,
) -> float:
    """Compute the MINGLE primal objective value."""
    R = X - B @ F
    fidelity = float(np.trace(R @ Omega @ R.T))
    graph = float(lambda_ * np.sum(W * D_B))
    sparsity = float(alpha * np.sum(np.abs(V)))
    log_barrier = float(-beta * np.sum(np.log(d + eps)))
    G = _offdiag(F @ Omega @ F.T)
    offdiag_pen = float(delta * np.linalg.norm(G, "fro") ** 2)
    return fidelity + graph + sparsity + log_barrier + offdiag_pen


# ---------------------------------------------------------------------------
# Main model class
# ---------------------------------------------------------------------------

class MINGLEModel:
    """Manifold-Informed Graph-regularised Low-rank Estimator.

    Solves the MINGLE optimisation problem via ADMM:

        min_{B,F,W,d,Q,V}
            ||X − BF||²_Ω
          + λ · Σ_{ij} w_{ij} ||b_i − b_j||²
          + α · ||V||₁
          − β · 1ᵀ log(d + ε)
          + δ · ||offdiag(F Ω Fᵀ)||²_F

        s.t.  Qᵀ Q = I_k,   Q = B,
              V ≥ 0 symmetric zero-diagonal,   W = V,
              d = W 1

    where ||A||²_Ω = tr(A Ω Aᵀ).

    Parameters
    ----------
    config:
        :class:`MINGLEConfig` instance.  Defaults to the standard parameters.
    """

    def __init__(self, config: Optional[MINGLEConfig] = None) -> None:
        self.config = config or MINGLEConfig()

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, Omega: np.ndarray) -> MINGLEState:
        """Run the MINGLE ADMM algorithm.

        Parameters
        ----------
        X:
            n_assets × T matrix of (log) returns.
        Omega:
            T × T diagonal exponential-decay weight matrix.

        Returns
        -------
        MINGLEState
            Full solver state including converged variables and diagnostics.
        """
        cfg = self.config
        t_start = time.perf_counter()

        n, T = X.shape
        k = cfg.k
        eps = cfg.epsilon
        ones_n = np.ones(n)
        ones_T = np.ones(T)

        omega_diag = np.diag(Omega)

        # ---- Initialisation ----
        B, F, _ = weighted_svd(X, Omega, k)
        W = rbf_graph_init(B, zero_diagonal=True)
        Q = B.copy()
        V = W.copy()
        d = W @ ones_n
        d = np.maximum(d, eps)

        Y_B = np.zeros((n, k))
        Y_W = np.zeros((n, n))
        Y_d = np.zeros(n)

        obj_history: list[float] = []
        primal_res_history: list[float] = []
        dual_res_history: list[float] = []
        converged = False
        n_iter = cfg.max_iter

        # ---- ADMM iterations ----
        for it in range(cfg.max_iter):
            Q_prev = Q.copy()
            V_prev = V.copy()
            d_prev = d.copy()

            # ----------------------------------------------------------------
            # (a) F-update: gradient step
            # grad_F = -2 Bᵀ R Ω + 4δ offdiag(F Ω Fᵀ) F Ω
            # ----------------------------------------------------------------
            R = X - B @ F
            G_off = _offdiag(F @ Omega @ F.T)
            grad_F = -2.0 * (B.T @ R) @ Omega + 4.0 * cfg.delta * G_off @ F @ Omega
            F = F - cfg.step_size_F * grad_F
            F = np.clip(F, -1e3, 1e3)

            # ----------------------------------------------------------------
            # (b) B-update: gradient step with Lipschitz-based step size
            # grad_B = -2 R Ω Fᵀ + 2λ L B + ρ_B(B − Q + Y_B/ρ_B)
            # ----------------------------------------------------------------
            R = X - B @ F
            FOFT = F @ Omega @ F.T   # k × k
            L_graph = np.diag(W @ ones_n) - W  # graph Laplacian n × n

            # Lipschitz constant for grad_B
            lip_B = (
                2.0 * float(np.linalg.norm(FOFT, 2))
                + 2.0 * cfg.lambda_ * float(np.linalg.norm(L_graph, 2))
                + cfg.rho_B
            )
            step_B = 1.0 / max(lip_B, 1e-10)

            grad_B = (
                -2.0 * R @ Omega @ F.T
                + 2.0 * cfg.lambda_ * L_graph @ B
                + cfg.rho_B * (B - Q + Y_B / cfg.rho_B)
            )
            B = B - step_B * grad_B

            # ----------------------------------------------------------------
            # (c) Q-update: projection onto Stiefel manifold
            # ----------------------------------------------------------------
            Q = stiefel_projection(B + Y_B / cfg.rho_B)

            # ----------------------------------------------------------------
            # (d) W-update: exact row-wise solve via Sherman-Morrison
            #
            # Subproblem: min_W rho_W/2 ||W-v_hat||^2 + rho_d/2 ||W@1-q||^2
            #                         + lambda <W, D_B>
            # KKT per row i: (rho_W I + rho_d 11^T) w_i = rhs_i
            # A^{-1} = (1/rho_W) I - rho_d / (rho_W (rho_W + n rho_d)) 11^T
            # ----------------------------------------------------------------
            D_B = cdist(B, B, metric="sqeuclidean")  # n × n
            v_hat = V - Y_W / cfg.rho_W
            q = d - Y_d / cfg.rho_d  # row-sum target

            # RHS of the per-row linear system
            RHS = cfg.rho_W * v_hat + cfg.rho_d * np.outer(q, ones_n) - cfg.lambda_ * D_B

            # Row sums of RHS (for the Sherman-Morrison rank-1 correction)
            s = RHS.sum(axis=1)  # n

            # Exact unconstrained solution (treating rows independently)
            denom_sm = cfg.rho_W * (cfg.rho_W + n * cfg.rho_d)
            W_row = RHS / cfg.rho_W - (cfg.rho_d / denom_sm) * np.outer(s, ones_n)

            # Symmetrize by averaging the row-i and row-j solutions
            W = (W_row + W_row.T) / 2.0
            W = np.maximum(W, 0.0)
            np.fill_diagonal(W, 0.0)
            W = (W + W.T) / 2.0

            # ----------------------------------------------------------------
            # (e) d-update: solve quadratic ρ d² + ρ(ε−c)d − ρcε − β = 0
            # ----------------------------------------------------------------
            c_d2 = W @ ones_n + Y_d / cfg.rho_d
            b_coef = cfg.rho_d * (eps - c_d2)
            c_coef = -(cfg.rho_d * c_d2 * eps + cfg.beta)
            discriminant = b_coef ** 2 - 4.0 * cfg.rho_d * c_coef
            d = (-b_coef + np.sqrt(np.maximum(discriminant, 0.0))) / (2.0 * cfg.rho_d)
            d = np.maximum(d, eps)

            # ----------------------------------------------------------------
            # (f) V-update: soft thresholding → non-negative, symmetric, zero-diag
            # ----------------------------------------------------------------
            V = soft_threshold(W + Y_W / cfg.rho_W, cfg.alpha / cfg.rho_W)
            V = np.maximum(V, 0.0)
            np.fill_diagonal(V, 0.0)
            V = (V + V.T) / 2.0

            # ----------------------------------------------------------------
            # (g) Dual updates
            # ----------------------------------------------------------------
            Y_B = Y_B + cfg.rho_B * (B - Q)
            Y_W = Y_W + cfg.rho_W * (W - V)
            Y_d = Y_d + cfg.rho_d * (W @ ones_n - d)

            # ----------------------------------------------------------------
            # Residuals and convergence
            # ----------------------------------------------------------------
            primal_B = float(np.linalg.norm(B - Q, "fro"))
            primal_W = float(np.linalg.norm(W - V, "fro"))
            primal_d = float(np.linalg.norm(W @ ones_n - d))
            primal_res = max(primal_B, primal_W, primal_d)

            dual_B = cfg.rho_B * float(np.linalg.norm(Q - Q_prev, "fro"))
            dual_V = cfg.rho_W * float(np.linalg.norm(V - V_prev, "fro"))
            dual_d = cfg.rho_d * float(np.linalg.norm(d - d_prev))
            dual_res = max(dual_B, dual_V, dual_d)

            primal_res_history.append(primal_res)
            dual_res_history.append(dual_res)

            if (it + 1) % 10 == 0:
                obj = _objective(
                    X, B, F, W, V, d, D_B, Omega,
                    cfg.lambda_, cfg.alpha, cfg.beta, cfg.delta, eps,
                )
                obj_history.append(obj)

            if primal_res < cfg.tol_primal and dual_res < cfg.tol_dual:
                converged = True
                n_iter = it + 1
                break

        runtime = time.perf_counter() - t_start

        return MINGLEState(
            B=B,
            F=F,
            W=W,
            d=d,
            Q=Q,
            V=V,
            Y_B=Y_B,
            Y_W=Y_W,
            Y_d=Y_d,
            obj_history=obj_history,
            primal_res_history=primal_res_history,
            dual_res_history=dual_res_history,
            converged=converged,
            n_iter=n_iter,
            runtime=runtime,
        )

    # ------------------------------------------------------------------
    # Representation covariance
    # ------------------------------------------------------------------

    def compute_representation_covariance(
        self,
        state: MINGLEState,
        X: np.ndarray,
        Omega: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct the MINGLE factor-model covariance decomposition.

        Computes the structured covariance estimate

            Σ_R = B Σ_F Bᵀ + Ψ

        where Σ_F is the exponentially-weighted factor covariance and Ψ is a
        diagonal idiosyncratic variance matrix.

        Parameters
        ----------
        state:
            Converged :class:`MINGLEState` returned by :meth:`fit`.
        X:
            n_assets × T return matrix (same data used in :meth:`fit`).
        Omega:
            T × T diagonal weight matrix (same as used in :meth:`fit`).

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            ``(Sigma_R, Sigma_F, Psi)`` where

            * ``Sigma_R`` — n × n total covariance (PSD).
            * ``Sigma_F`` — k × k factor covariance.
            * ``Psi``     — n × n diagonal idiosyncratic covariance.
        """
        B, F = state.B, state.F
        omega_diag = np.diag(Omega)
        weights = omega_diag / omega_diag.sum()

        # Exponentially-weighted factor covariance  (k × k)
        Sigma_F = F @ np.diag(weights) @ F.T

        # Weighted idiosyncratic variances
        residuals = X - B @ F  # n × T
        psi_vec = np.diag(residuals @ np.diag(omega_diag) @ residuals.T) / omega_diag.sum()
        Psi = np.diag(psi_vec)

        Sigma_R = B @ Sigma_F @ B.T + Psi
        Sigma_R = ensure_psd(Sigma_R)

        return Sigma_R, Sigma_F, Psi
