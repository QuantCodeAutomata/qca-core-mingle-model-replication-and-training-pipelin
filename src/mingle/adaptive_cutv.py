"""Adaptive CutV hierarchical spectral-clustering and portfolio weighting.

Implements the recursive Fiedler-bisection (CutV) algorithm that splits an
asset universe into exactly C leaf clusters by iteratively bisecting the leaf
whose sub-graph has the smallest algebraic connectivity (Fiedler value).

Reference portfolio-weighting strategies are also provided:
equal-weight within leaves, contagion-cut weights, and equal capital allocation
across leaves.
"""

from typing import Optional, Tuple

import numpy as np
from scipy.linalg import eigh


# ---------------------------------------------------------------------------
# Covariance → similarity
# ---------------------------------------------------------------------------

def covariance_to_similarity(
    Sigma: np.ndarray,
    method: str = "abs_corr",
) -> np.ndarray:
    """Convert a covariance matrix to a pairwise-similarity matrix.

    Parameters
    ----------
    Sigma:
        n × n positive semi-definite covariance matrix.
    method:
        Conversion method.  Currently only ``'abs_corr'`` is supported, which
        returns the absolute correlation matrix |corr(Σ)|.

    Returns
    -------
    np.ndarray
        n × n non-negative symmetric similarity matrix with ones on the diagonal.

    Raises
    ------
    ValueError
        If an unsupported method is requested.
    """
    if method != "abs_corr":
        raise ValueError(f"Unsupported similarity method: '{method}'.  Use 'abs_corr'.")

    std = np.sqrt(np.maximum(np.diag(Sigma), 0.0))
    # Avoid division by zero for zero-variance assets
    std = np.where(std > 0, std, 1.0)
    outer_std = np.outer(std, std)
    corr = Sigma / outer_std
    # Clip to [-1, 1] for numerical safety
    corr = np.clip(corr, -1.0, 1.0)
    return np.abs(corr)


# ---------------------------------------------------------------------------
# Adaptive CutV
# ---------------------------------------------------------------------------

def adaptive_cutv(
    Sigma: np.ndarray,
    C: int = 24,
    asset_indices: Optional[list] = None,
) -> Tuple[list, list]:
    """Partition assets into exactly C leaf clusters via adaptive Fiedler bisection.

    The algorithm:
    1. Converts Σ to a similarity graph W = |corr(Σ)|.
    2. Starts with a single root cluster containing all assets.
    3. At each step it selects the leaf with the smallest Fiedler value
       (2nd-smallest eigenvalue of the sub-graph Laplacian) and bisects it
       by the sign of the Fiedler vector.
    4. Clusters of size < 2 are not eligible for splitting.
    5. Terminates when exactly C leaves exist.

    Parameters
    ----------
    Sigma:
        n × n covariance matrix.
    C:
        Target number of leaf clusters.
    asset_indices:
        Optional list of integer asset indices.  Defaults to ``list(range(n))``.

    Returns
    -------
    tuple[list[list[int]], list[int]]
        ``(leaves, eig_indices)`` where

        * ``leaves``      — list of C lists, each containing the asset indices
          in that leaf cluster.
        * ``eig_indices`` — list of C eigenvalue indices used for each split
          (always 1, the Fiedler index within each sub-problem).
    """
    n = Sigma.shape[0]
    if asset_indices is None:
        asset_indices = list(range(n))

    W_full = covariance_to_similarity(Sigma, method="abs_corr")

    leaves: list[list[int]] = [list(asset_indices)]
    eig_indices: list[int] = []

    while len(leaves) < C:
        # Find the leaf with the smallest Fiedler value (most "splittable")
        best_leaf_idx = None
        best_fiedler = np.inf

        for idx, cluster in enumerate(leaves):
            if len(cluster) < 2:
                continue

            sub_W = W_full[np.ix_(cluster, cluster)]
            deg = sub_W.sum(axis=1)
            sub_L = np.diag(deg) - sub_W

            # Compute two smallest eigenvalues of the sub-Laplacian
            try:
                eigvals = eigh(sub_L, eigvals_only=True, subset_by_index=[0, 1])
            except Exception:
                continue

            fiedler_val = eigvals[1] if len(eigvals) > 1 else np.inf
            if fiedler_val < best_fiedler:
                best_fiedler = fiedler_val
                best_leaf_idx = idx

        if best_leaf_idx is None:
            # No more splittable leaves — cannot reach C clusters
            break

        cluster = leaves[best_leaf_idx]
        sub_W = W_full[np.ix_(cluster, cluster)]
        deg = sub_W.sum(axis=1)
        sub_L = np.diag(deg) - sub_W

        # Compute the Fiedler vector (eigenvector for 2nd-smallest eigenvalue)
        _, eigvecs = eigh(sub_L, subset_by_index=[0, 1])
        fiedler_vec = eigvecs[:, 1]

        left = [cluster[i] for i, v in enumerate(fiedler_vec) if v <= 0.0]
        right = [cluster[i] for i, v in enumerate(fiedler_vec) if v > 0.0]

        # Ensure both halves are non-empty
        if not left or not right:
            # Fall back: put the first half in left
            mid = max(len(cluster) // 2, 1)
            left = cluster[:mid]
            right = cluster[mid:]

        leaves.pop(best_leaf_idx)
        leaves.insert(best_leaf_idx, left)
        leaves.insert(best_leaf_idx + 1, right)
        eig_indices.append(1)  # Fiedler index is always 1 in the sub-problem

    return leaves, eig_indices


# ---------------------------------------------------------------------------
# Portfolio weighting utilities
# ---------------------------------------------------------------------------

def compute_leaf_capital_allocation(
    leaf_clusters: list,
    Sigma: np.ndarray,
) -> np.ndarray:
    """Allocate equal capital (1/C) across all leaf clusters.

    Parameters
    ----------
    leaf_clusters:
        List of C leaf cluster index lists.
    Sigma:
        n × n covariance matrix (not used in the equal-weight allocation but
        included for interface consistency).

    Returns
    -------
    np.ndarray
        Length-C array of leaf capital weights summing to 1.
    """
    C = len(leaf_clusters)
    return np.full(C, 1.0 / C)


def equal_weight_within_leaves(
    leaf_clusters: list,
    n_assets: int,
    leaf_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute a portfolio that is equal-weighted within each leaf cluster.

    Parameters
    ----------
    leaf_clusters:
        List of leaf cluster index lists (from :func:`adaptive_cutv`).
    n_assets:
        Total number of assets.
    leaf_weights:
        Length-C array of capital allocated to each leaf.  Defaults to
        uniform allocation (1/C per leaf).

    Returns
    -------
    np.ndarray
        Length-n_assets portfolio weight vector summing to 1.
    """
    C = len(leaf_clusters)
    if leaf_weights is None:
        leaf_weights = np.full(C, 1.0 / C)

    weights = np.zeros(n_assets)
    for lw, cluster in zip(leaf_weights, leaf_clusters):
        if len(cluster) == 0:
            continue
        per_asset = lw / len(cluster)
        for idx in cluster:
            weights[idx] = per_asset

    return weights


def contagion_cut_weights(
    leaf_clusters: list,
    W_graph: np.ndarray,
    n_assets: int,
    leaf_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute portfolio weights that down-weight highly connected assets.

    Within each leaf cluster C_ℓ, asset i receives a contagion score

        d_i^C = Σ_{j ∈ C_ℓ} w_{ij}

    and is assigned inverse-score weight s_i = 1 / max(d_i^C, ε), normalised
    to sum to the leaf capital.

    Parameters
    ----------
    leaf_clusters:
        List of leaf cluster index lists.
    W_graph:
        n × n non-negative symmetric graph weight matrix (e.g. from MINGLE).
    n_assets:
        Total number of assets.
    leaf_weights:
        Length-C capital per leaf.  Defaults to uniform 1/C.

    Returns
    -------
    np.ndarray
        Length-n_assets portfolio weight vector summing to 1.
    """
    C = len(leaf_clusters)
    if leaf_weights is None:
        leaf_weights = np.full(C, 1.0 / C)

    weights = np.zeros(n_assets)
    eps = 1e-10

    for lw, cluster in zip(leaf_weights, leaf_clusters):
        if len(cluster) == 0:
            continue

        cluster_arr = np.array(cluster)
        sub_W = W_graph[np.ix_(cluster_arr, cluster_arr)]

        # Contagion degree for each asset within this leaf
        d_contagion = sub_W.sum(axis=1)  # shape: (|C_ℓ|,)
        scores = 1.0 / np.maximum(d_contagion, eps)
        scores_sum = scores.sum()

        if scores_sum <= 0:
            norm_scores = np.full(len(cluster), 1.0 / len(cluster))
        else:
            norm_scores = scores / scores_sum

        for local_i, global_i in enumerate(cluster):
            weights[global_i] = lw * norm_scores[local_i]

    return weights
