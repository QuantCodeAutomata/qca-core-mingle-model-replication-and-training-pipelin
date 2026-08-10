"""
Experiment 5: Noise-based ablation study of coupling, low-rank structure,
and factor decorrelation.

Methods compared:
  - Proposed:   full MINGLE (k=6, lambda=0.1, alpha=2.2, beta=3.0, delta=1.0)
  - Decoupled:  MINGLE with lambda=0 (removes factor-graph coupling)
  - No-Decorr:  MINGLE with delta=0 (removes factor decorrelation penalty)
  - No-LR:      MINGLE with k=1 (minimal rank — paper's formulation unspecified;
                this reconstruction uses k=1 to remove low-rank structure)

Implementation notes:
- Using 10 seeds (reduced from paper's 100 for computational feasibility)
- No-LR uses k=1 as an approximation (paper does not fully specify this ablation)
- Noise variances: 0.01 (low), 0.10 (medium), 0.25 (high)
- Paired t-test: scipy.stats.ttest_rel (seed-wise pairing)
- Sharpe ratio computed using CutV on each method's Sigma_R

Paper expectations:
  - Proposed > all ablations at all noise levels (p < 0.001)
  - Decoupled: significantly worse at low/medium noise, borderline at high noise
  - No-LR, No-Decorr: significantly worse at all levels
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import compute_log_returns, get_synthetic_panel
from src.mingle.adaptive_cutv import (
    adaptive_cutv,
    compute_leaf_capital_allocation,
    equal_weight_within_leaves,
)
from src.mingle.covariance import representation_covariance, sample_covariance
from src.mingle.model import MINGLEConfig, MINGLEModel
from src.portfolio.strategies import compute_performance_metrics, equal_weight
from src.utils.math_utils import ensure_psd, exponential_decay_matrix

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK_DAYS = 504
N_SEEDS = 10  # Reduced from 100; document this
NOISE_VARIANCES = [0.01, 0.10, 0.25]
CutV_C = 6  # Small for speed

BASE_CONFIG = MINGLEConfig(
    k=6, lambda_=0.1, alpha=2.2, beta=3.0, delta=1.0, omega=0.997,
    rho_B=1.0, rho_W=1.0, rho_d=1.0, epsilon=1e-6, max_iter=80,
    tol_primal=1e-3, tol_dual=1e-3,
)

ABLATION_CONFIGS = {
    "Proposed": BASE_CONFIG,
    "Decoupled": MINGLEConfig(
        k=6, lambda_=0.0,  # factor-graph coupling removed
        alpha=2.2, beta=3.0, delta=1.0, omega=0.997,
        rho_B=1.0, rho_W=1.0, rho_d=1.0, epsilon=1e-6, max_iter=80,
        tol_primal=1e-3, tol_dual=1e-3,
    ),
    "No-Decorr": MINGLEConfig(
        k=6, lambda_=0.1, alpha=2.2, beta=3.0, delta=0.0,  # decorrelation penalty removed
        omega=0.997, rho_B=1.0, rho_W=1.0, rho_d=1.0, epsilon=1e-6, max_iter=80,
        tol_primal=1e-3, tol_dual=1e-3,
    ),
    "No-LR": MINGLEConfig(
        k=1,  # minimal rank — approximation for No-LR ablation (paper unspecified)
        lambda_=0.1, alpha=2.2, beta=3.0, delta=1.0, omega=0.997,
        rho_B=1.0, rho_W=1.0, rho_d=1.0, epsilon=1e-6, max_iter=80,
        tol_primal=1e-3, tol_dual=1e-3,
    ),
}


def compute_sharpe_from_sigma(Sigma_R: np.ndarray, X_test: np.ndarray) -> float:
    """
    Compute out-of-sample Sharpe using CutV on Sigma_R, applied to X_test returns.

    Parameters
    ----------
    Sigma_R : np.ndarray  (p x p)
    X_test  : np.ndarray  (p x T_test), clean test returns

    Returns
    -------
    float: annualized Sharpe ratio
    """
    n = Sigma_R.shape[0]
    C = min(CutV_C, n // 2)
    try:
        leaves, _ = adaptive_cutv(Sigma_R, C=C)
        leaf_weights = compute_leaf_capital_allocation(leaves, Sigma_R)
        weights = equal_weight_within_leaves(leaves, n, leaf_weights)
    except Exception:
        weights = equal_weight(n)

    # Portfolio daily returns: X_test is p x T_test
    port_rets = X_test.T @ weights  # T_test
    if len(port_rets) < 5 or np.std(port_rets) < 1e-12:
        return 0.0
    sharpe = np.mean(port_rets) / (np.std(port_rets, ddof=1) + 1e-12) * np.sqrt(252)
    return float(np.clip(sharpe, -10, 10))  # clip extreme values


def run_single_ablation(
    X_clean: np.ndarray,
    X_test: np.ndarray,
    Omega: np.ndarray,
    noise_var: float,
    seed: int,
) -> dict[str, float]:
    """
    Run all 4 ablation methods on the same corrupted training data.

    Parameters
    ----------
    X_clean : np.ndarray (p x T) — clean training returns
    X_test  : np.ndarray (p x T_test) — clean test returns
    Omega   : np.ndarray (T x T) — decay matrix
    noise_var : float — noise variance
    seed      : int — RNG seed

    Returns
    -------
    dict mapping method name -> Sharpe ratio
    """
    rng = np.random.default_rng(seed)
    E = rng.standard_normal(X_clean.shape) * np.sqrt(noise_var)
    X_noisy = X_clean + E

    results = {}
    for name, config in ABLATION_CONFIGS.items():
        try:
            model = MINGLEModel(config)
            state = model.fit(X_noisy, Omega)
            Sigma_R, _, _ = representation_covariance(state.B, state.F, X_noisy, Omega)
            Sigma_R = ensure_psd(Sigma_R)
            sharpe = compute_sharpe_from_sigma(Sigma_R, X_test)
        except Exception as err:
            print(f"      [{name} seed={seed} noise={noise_var:.2f}] FAILED: {err}")
            sharpe = np.nan
        results[name] = sharpe
    return results


def run_exp5(
    n_assets: int = 20,
    n_days: int = 1200,
    seed_data: int = 0,
    n_seeds: int = N_SEEDS,
) -> dict:
    """
    Run noise-based ablation study.

    Note: Uses n_seeds=10 (reduced from paper's 100 for computational feasibility).
    No-LR ablation uses k=1 (paper's exact formulation unspecified).

    Returns
    -------
    dict with Sharpe distributions, paired t-tests, and plots.
    """
    print(f"[Exp5] Starting ablation study: {n_seeds} seeds x {len(NOISE_VARIANCES)} noise levels x {len(ABLATION_CONFIGS)} methods")
    print(f"[Exp5] n_assets={n_assets}, data seed={seed_data}")
    print(f"[Exp5] NOTE: Using {n_seeds} seeds (paper uses 100). No-LR uses k=1 (paper unspecified).")

    # Generate clean price data once
    prices = get_synthetic_panel(n_assets, n_days, seed_data)
    log_returns = compute_log_returns(prices)
    all_X = log_returns.values.T  # p x N_total

    # Use a single training/test split for reproducibility
    # Training: first LOOKBACK_DAYS, Test: next ~60 days
    T_train = min(LOOKBACK_DAYS, all_X.shape[1] - 60)
    T_test = min(60, all_X.shape[1] - T_train)
    X_clean = all_X[:, :T_train]
    X_test = all_X[:, T_train:T_train + T_test]
    Omega = exponential_decay_matrix(T_train, BASE_CONFIG.omega)

    print(f"[Exp5] Training window: {T_train} days | Test window: {T_test} days | Assets: {n_assets}")

    all_rows = []
    for noise_var in NOISE_VARIANCES:
        print(f"\n[Exp5] === Noise variance: {noise_var:.2f} ===")
        for s in range(n_seeds):
            row = run_single_ablation(X_clean, X_test, Omega, noise_var, seed=s)
            row["noise_var"] = noise_var
            row["seed"] = s
            all_rows.append(row)
            methods_str = " | ".join(f"{m}={row[m]:.3f}" for m in ABLATION_CONFIGS if m in row)
            print(f"  Seed {s:3d}: {methods_str}")

    results_df = pd.DataFrame(all_rows)
    results_df.to_csv(RESULTS_DIR / "exp5_ablation_sharpe.csv", index=False)
    print(f"\n[Exp5] Saved exp5_ablation_sharpe.csv")

    # --- Paired t-tests ---
    test_rows = []
    for noise_var in NOISE_VARIANCES:
        sub = results_df[results_df["noise_var"] == noise_var].dropna()
        proposed = sub["Proposed"].values
        for method in ["Decoupled", "No-Decorr", "No-LR"]:
            if method not in sub.columns:
                continue
            other = sub[method].values
            # Only use seeds where both have values
            valid = ~(np.isnan(proposed) | np.isnan(other))
            if valid.sum() < 3:
                continue
            t_stat, p_val = stats.ttest_rel(proposed[valid], other[valid])
            mean_diff = np.mean(proposed[valid] - other[valid])
            test_rows.append({
                "noise_var": noise_var,
                "comparison": f"Proposed vs {method}",
                "n_seeds": valid.sum(),
                "mean_Proposed": np.mean(proposed[valid]),
                "mean_other": np.mean(other[valid]),
                "mean_diff": mean_diff,
                "t_stat": t_stat,
                "p_value": p_val,
                "significant_0.05": p_val < 0.05,
                "significant_0.001": p_val < 0.001,
            })

    t_df = pd.DataFrame(test_rows)
    t_df.to_csv(RESULTS_DIR / "exp5_paired_tests.csv", index=False)
    print("[Exp5] Saved exp5_paired_tests.csv")

    # Print test summary
    print("\n[Exp5] === Paired t-tests (Proposed vs ablations) ===")
    print(t_df[["noise_var", "comparison", "mean_diff", "t_stat", "p_value", "significant_0.05"]].to_string(index=False))

    # --- Summary by noise level ---
    print("\n[Exp5] === Mean Sharpe by method and noise level ===")
    summary = results_df.groupby("noise_var")[list(ABLATION_CONFIGS.keys())].mean()
    print(summary.to_string())

    # --- Plots ---
    _plot_ablation_boxplots(results_df, RESULTS_DIR / "exp5_ablation_boxplots.png")

    return {
        "results_df": results_df,
        "t_df": t_df,
        "summary": summary,
    }


def _plot_ablation_boxplots(results_df: pd.DataFrame, path: Path) -> None:
    """Boxplots of Sharpe distributions by method and noise level."""
    methods = list(ABLATION_CONFIGS.keys())
    n_noise = len(NOISE_VARIANCES)
    fig, axes = plt.subplots(1, n_noise, figsize=(5 * n_noise, 6), sharey=True)
    if n_noise == 1:
        axes = [axes]

    palette = {"Proposed": "steelblue", "Decoupled": "firebrick", "No-Decorr": "darkorange", "No-LR": "seagreen"}

    for ax, noise_var in zip(axes, NOISE_VARIANCES):
        sub = results_df[results_df["noise_var"] == noise_var][methods]
        sub_melt = sub.melt(var_name="Method", value_name="Sharpe")
        sns.boxplot(data=sub_melt, x="Method", y="Sharpe", ax=ax, palette=palette, order=methods)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"Noise σ²={noise_var}")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, alpha=0.3, axis="y")

    axes[0].set_ylabel("Annualized Sharpe Ratio")
    plt.suptitle("Ablation Study: Sharpe Distributions by Method and Noise Level\n(10 seeds; No-LR uses k=1)", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Exp5] Saved {path.name}")


if __name__ == "__main__":
    run_exp5()
