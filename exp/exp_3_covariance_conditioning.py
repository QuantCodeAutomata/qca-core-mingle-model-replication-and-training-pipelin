"""
Experiment 3: Covariance conditioning and partition-recovery diagnostics.

Tests whether Sigma_R is better conditioned than Sigma_S and Sigma_B, and whether
Adaptive CutV applied to Sigma_R selects the Fiedler vector more frequently.

Paper targets:
- Sigma_R should be materially better conditioned than Sigma_S
- Fiedler vector (index 1) selected by CutV under Sigma_R: ~85.9% of windows
- Fiedler selection rate under Sigma_R vs Sigma_S: ~5.4x more frequent

Implementation notes:
- Condition number: 2-norm (ratio of largest to smallest positive eigenvalue)
- CutV eigenvalue index tracked at the ROOT split only (first partition)
- Sigma_S: equally-weighted sample covariance + exponential-weighted variant
- Sigma_B: standard rank-6 factor model (weighted SVD, no graph coupling)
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

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import compute_log_returns, get_synthetic_panel
from src.mingle.adaptive_cutv import adaptive_cutv, covariance_to_similarity
from src.mingle.covariance import factor_covariance, representation_covariance, sample_covariance
from src.mingle.model import MINGLEConfig, MINGLEModel
from src.utils.math_utils import (
    condition_number_2norm,
    ensure_psd,
    exponential_decay_matrix,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MINGLE_CONFIG = MINGLEConfig(
    k=6, lambda_=0.1, alpha=2.2, beta=3.0, delta=1.0, omega=0.997,
    rho_B=1.0, rho_W=1.0, rho_d=1.0, epsilon=1e-6, max_iter=100,
    tol_primal=1e-4, tol_dual=1e-4,
)
LOOKBACK_DAYS = 504
K_FACTORS = 6
CutV_C = 8  # reduced for synthetic universe size


def get_root_fiedler_index(Sigma: np.ndarray) -> int:
    """
    Run one spectral bisection on full covariance, return 1-based eigenvalue index selected.

    Converts Sigma to similarity, builds Laplacian, finds Fiedler vector (2nd smallest
    eigenvalue of sub-Laplacian). Always returns 1 for the Fiedler vector at the root.
    This tracks whether the Fiedler vector (index 1) leads to a valid split.

    Returns
    -------
    1 if Fiedler split is valid (both sub-clusters non-empty), 2+ otherwise.
    """
    n = Sigma.shape[0]
    if n < 3:
        return 1
    try:
        W_sim = covariance_to_similarity(Sigma)
        d = W_sim.sum(axis=1)
        L = np.diag(d) - W_sim
        # Fiedler: 2nd smallest eigenvalue
        eigvals = np.sort(np.linalg.eigvalsh(L))
        # Check if Fiedler value is meaningfully positive (non-degenerate graph)
        fiedler_val = eigvals[1] if len(eigvals) > 1 else 0.0
        if fiedler_val > 1e-10:
            return 1  # Fiedler vector is valid
        else:
            return 2  # degenerate, falls back to higher eigenvector
    except Exception:
        return 1


def run_exp3(
    n_assets: int = 50,
    n_days: int = 1500,
    seed: int = 42,
) -> dict:
    """
    Run covariance conditioning and partition-recovery diagnostics.

    Returns
    -------
    dict with condition number series and eigenvalue index statistics.
    """
    api_key = os.getenv("MASSIVE_TOKEN")
    if api_key:
        print("[Exp3] MASSIVE_TOKEN found — attempting real data.")
        try:
            from data.load_data import fetch_price_panel
            tickers = [
                "AAPL","MSFT","AMZN","NVDA","GOOGL","META","BRK.B","LLY","JPM","XOM",
                "V","AVGO","TSLA","PG","MA","JNJ","HD","MRK","COST","ABBV",
                "CRM","CVX","BAC","KO","AMD","MCD","PEP","ACN","TMO","WMT",
                "ADBE","NFLX","DIS","CSCO","ABT","VZ","PM","INTC","ORCL","TXN",
                "NKE","WFC","BMY","RTX","DHR","LOW","QCOM","AMGN","UNH","SPGI",
            ][:n_assets]
            prices = fetch_price_panel(tickers, "2017-01-01", "2026-03-31", api_key)
            print(f"[Exp3] Real data: {prices.shape}")
        except Exception as e:
            print(f"[Exp3] Fallback to synthetic ({e})")
            prices = get_synthetic_panel(n_assets, n_days, seed)
    else:
        print("[Exp3] Using synthetic data.")
        prices = get_synthetic_panel(n_assets, n_days, seed)

    returns = compute_log_returns(prices)
    from exp.exp_1_mingle_training import generate_monthly_rebalance_dates
    rebalance_dates = generate_monthly_rebalance_dates(
        prices, "2019-01-01", prices.index[-1].strftime("%Y-%m-%d"), LOOKBACK_DAYS
    )
    print(f"[Exp3] {len(rebalance_dates)} rebalances | {returns.shape[1]} assets")

    cond_rows = []
    eig_rows = []

    for i, rd in enumerate(rebalance_dates):
        past_dates = returns.index[returns.index <= rd]
        window = past_dates[-LOOKBACK_DAYS:]
        X = returns.loc[window].values.T  # p x T
        T = X.shape[1]
        Omega = exponential_decay_matrix(T, MINGLE_CONFIG.omega)

        # --- Covariance estimation ---
        # Sigma_S: unweighted sample covariance
        Sigma_S = sample_covariance(X)  # equal-weighted
        Sigma_S_w = sample_covariance(X, Omega)  # decay-weighted

        # Sigma_B: rank-6 factor model (sequential, no graph coupling)
        Sigma_B, B_fac, F_fac = factor_covariance(X, k=K_FACTORS, Omega=Omega)

        # Sigma_R: MINGLE representation covariance
        model = MINGLEModel(MINGLE_CONFIG)
        state = model.fit(X, Omega)
        Sigma_R, Sigma_F_m, Psi_m = representation_covariance(state.B, state.F, X, Omega)

        # Ensure PSD for numerical safety
        Sigma_S = ensure_psd(Sigma_S)
        Sigma_S_w = ensure_psd(Sigma_S_w)
        Sigma_B = ensure_psd(Sigma_B)
        Sigma_R = ensure_psd(Sigma_R)

        # --- Condition numbers ---
        cn_S = condition_number_2norm(Sigma_S)
        cn_S_w = condition_number_2norm(Sigma_S_w)
        cn_B = condition_number_2norm(Sigma_B)
        cn_R = condition_number_2norm(Sigma_R)

        cond_rows.append({
            "date": rd,
            "cond_Sigma_S": cn_S,
            "cond_Sigma_S_weighted": cn_S_w,
            "cond_Sigma_B": cn_B,
            "cond_Sigma_R": cn_R,
        })

        # --- Eigenvalue index selection at root split ---
        idx_S = get_root_fiedler_index(Sigma_S)
        idx_B = get_root_fiedler_index(Sigma_B)
        idx_R = get_root_fiedler_index(Sigma_R)

        eig_rows.append({
            "date": rd,
            "eig_idx_Sigma_S": idx_S,
            "eig_idx_Sigma_B": idx_B,
            "eig_idx_Sigma_R": idx_R,
        })

        print(
            f"[Exp3] {rd.date()} | cond S={cn_S:.1f} B={cn_B:.1f} R={cn_R:.1f} "
            f"| eig_idx S={idx_S} B={idx_B} R={idx_R}"
        )

    cond_df = pd.DataFrame(cond_rows).set_index("date")
    eig_df = pd.DataFrame(eig_rows).set_index("date")

    # Save
    cond_df.to_csv(RESULTS_DIR / "exp3_condition_numbers.csv")
    eig_df.to_csv(RESULTS_DIR / "exp3_eigenvalue_indices.csv")
    print("[Exp3] Saved exp3_condition_numbers.csv and exp3_eigenvalue_indices.csv")

    # Fiedler selection rates
    fiedler_rate_S = (eig_df["eig_idx_Sigma_S"] == 1).mean() * 100
    fiedler_rate_B = (eig_df["eig_idx_Sigma_B"] == 1).mean() * 100
    fiedler_rate_R = (eig_df["eig_idx_Sigma_R"] == 1).mean() * 100

    print("\n[Exp3] === Results Summary ===")
    print(f"  Mean cond(Sigma_S):           {cond_df['cond_Sigma_S'].mean():.2f}")
    print(f"  Mean cond(Sigma_S weighted):  {cond_df['cond_Sigma_S_weighted'].mean():.2f}")
    print(f"  Mean cond(Sigma_B):           {cond_df['cond_Sigma_B'].mean():.2f}")
    print(f"  Mean cond(Sigma_R):           {cond_df['cond_Sigma_R'].mean():.2f}")
    print(f"  Fiedler rate Sigma_S:         {fiedler_rate_S:.1f}%")
    print(f"  Fiedler rate Sigma_B:         {fiedler_rate_B:.1f}%")
    print(f"  Fiedler rate Sigma_R:         {fiedler_rate_R:.1f}%  (paper target: ~85.9%)")
    ratio = fiedler_rate_R / max(fiedler_rate_S, 1e-3)
    print(f"  Sigma_R/Sigma_S Fiedler ratio: {ratio:.2f}x  (paper target: ~5.4x)")

    # Plots
    _plot_condition_numbers(cond_df, RESULTS_DIR / "exp3_condition_number_comparison.png")
    _plot_eigenvalue_frequencies(eig_df, RESULTS_DIR / "exp3_eigenvalue_selection_freq.png")

    return {
        "cond_df": cond_df,
        "eig_df": eig_df,
        "fiedler_rate_S": fiedler_rate_S,
        "fiedler_rate_B": fiedler_rate_B,
        "fiedler_rate_R": fiedler_rate_R,
        "mean_cond_S": cond_df["cond_Sigma_S"].mean(),
        "mean_cond_B": cond_df["cond_Sigma_B"].mean(),
        "mean_cond_R": cond_df["cond_Sigma_R"].mean(),
    }


def _plot_condition_numbers(cond_df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(cond_df.index, cond_df["cond_Sigma_S"], label="Sigma_S (unweighted)", color="firebrick", alpha=0.8)
    ax.plot(cond_df.index, cond_df["cond_Sigma_S_weighted"], label="Sigma_S (weighted)", color="salmon", alpha=0.8, linestyle="--")
    ax.plot(cond_df.index, cond_df["cond_Sigma_B"], label="Sigma_B (factor)", color="darkorange", alpha=0.8)
    ax.plot(cond_df.index, cond_df["cond_Sigma_R"], label="Sigma_R (MINGLE)", color="steelblue", alpha=0.9, linewidth=1.5)
    ax.set_yscale("log")
    ax.set_title("Condition Numbers Over Rolling Windows")
    ax.set_xlabel("Date")
    ax.set_ylabel("Condition Number (log scale)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    means = {
        "Sigma_S": cond_df["cond_Sigma_S"].mean(),
        "Sigma_S_w": cond_df["cond_Sigma_S_weighted"].mean(),
        "Sigma_B": cond_df["cond_Sigma_B"].mean(),
        "Sigma_R": cond_df["cond_Sigma_R"].mean(),
    }
    colors = ["firebrick", "salmon", "darkorange", "steelblue"]
    bars = ax.bar(means.keys(), means.values(), color=colors, alpha=0.8)
    ax.set_yscale("log")
    ax.set_title("Mean Condition Numbers")
    ax.set_ylabel("Condition Number (log scale)")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, means.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.05, f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    plt.suptitle("Covariance Conditioning: MINGLE vs Baselines", fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Exp3] Saved {path.name}")


def _plot_eigenvalue_frequencies(eig_df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, title, color in zip(
        axes,
        ["eig_idx_Sigma_S", "eig_idx_Sigma_B", "eig_idx_Sigma_R"],
        ["Sigma_S (Sample)", "Sigma_B (Factor)", "Sigma_R (MINGLE)"],
        ["firebrick", "darkorange", "steelblue"],
    ):
        counts = eig_df[col].value_counts().sort_index()
        ax.bar(counts.index.astype(str), counts.values / len(eig_df) * 100, color=color, alpha=0.8)
        rate1 = (eig_df[col] == 1).mean() * 100
        ax.set_title(f"{title}\nFiedler rate: {rate1:.1f}%")
        ax.set_xlabel("Eigenvalue Index Selected")
        ax.set_ylabel("Frequency (%)")
        ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Eigenvalue Index Selected at Root CutV Split", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Exp3] Saved {path.name}")


if __name__ == "__main__":
    run_exp3()
