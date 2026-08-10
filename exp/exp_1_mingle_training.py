"""
Experiment 1: Core MINGLE model replication and training pipeline validation.

Rolling monthly training from Jan 2019 to Mar 2026 using 2-year trailing windows.
Outputs: monthly B, F, W, d, Sigma_R, convergence diagnostics.

Implementation notes:
- Uses synthetic data (n_assets=50) when MASSIVE_TOKEN not set
- Paper parameters: k=6, lambda=0.1, alpha=2.2, beta=3.0, delta=1.0, omega=0.997
- Omega[t,t] = omega^(T-1-t); most recent observation has weight 1.0
- ADMM penalties rho_B=rho_W=rho_d=1.0 (not specified in paper)
"""

import os
import sys
import time
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import compute_log_returns, get_synthetic_panel
from src.mingle.covariance import representation_covariance, sample_covariance
from src.mingle.model import MINGLEConfig, MINGLEModel
from src.utils.math_utils import condition_number_2norm, exponential_decay_matrix

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Paper-specified parameters
MINGLE_CONFIG = MINGLEConfig(
    k=6,
    lambda_=0.1,
    alpha=2.2,
    beta=3.0,
    delta=1.0,
    omega=0.997,
    rho_B=1.0,
    rho_W=1.0,
    rho_d=1.0,
    epsilon=1e-6,
    max_iter=200,
    tol_primal=1e-4,
    tol_dual=1e-4,
)
LOOKBACK_DAYS = 504  # ~2 years of trading days


def generate_monthly_rebalance_dates(
    prices: pd.DataFrame, start_date: str, end_date: str, lookback_days: int
) -> list[pd.Timestamp]:
    """Return month-end business dates in [start_date, end_date] that have >= lookback_days history."""
    dates = prices.index
    rebalance = pd.date_range(start=start_date, end=end_date, freq="BME")
    valid = []
    for d in rebalance:
        d = dates[dates <= d].max() if len(dates[dates <= d]) > 0 else None
        if d is None:
            continue
        past = dates[dates <= d]
        if len(past) >= lookback_days:
            valid.append(d)
    return valid


def run_single_window(
    X: np.ndarray, Omega: np.ndarray, config: MINGLEConfig, rebalance_date: pd.Timestamp
) -> dict:
    """Fit MINGLE on one training window and return diagnostics."""
    model = MINGLEModel(config)
    state = model.fit(X, Omega)
    Sigma_R, Sigma_F, Psi = model.compute_representation_covariance(state, X, Omega)
    Sigma_S = sample_covariance(X, Omega)

    # Constraint checks
    BtB = state.B.T @ state.B
    orthonormality_err = float(np.linalg.norm(BtB - np.eye(config.k), "fro"))
    W_sym_err = float(np.max(np.abs(state.W - state.W.T)))
    W_neg = float(np.min(state.W))
    W_diag_err = float(np.max(np.abs(np.diag(state.W))))
    d_consistency = float(np.linalg.norm(state.W @ np.ones(X.shape[0]) - state.d))

    # Condition numbers
    cn_R = condition_number_2norm(Sigma_R)
    cn_S = condition_number_2norm(Sigma_S)

    return {
        "date": rebalance_date,
        "n_iter": state.n_iter,
        "converged": state.converged,
        "runtime_s": state.runtime,
        "final_obj": state.obj_history[-1] if state.obj_history else np.nan,
        "final_primal_res": state.primal_res_history[-1] if state.primal_res_history else np.nan,
        "final_dual_res": state.dual_res_history[-1] if state.dual_res_history else np.nan,
        "orthonormality_err": orthonormality_err,
        "W_symmetry_err": W_sym_err,
        "W_min_value": W_neg,
        "W_diag_err": W_diag_err,
        "degree_consistency_err": d_consistency,
        "cond_Sigma_R": cn_R,
        "cond_Sigma_S": cn_S,
        "Sigma_R_min_eig": float(np.linalg.eigvalsh(Sigma_R).min()),
        "state": state,
    }


def run_exp1(
    n_assets: int = 50,
    n_days: int = 1500,
    seed: int = 42,
    config: Optional[MINGLEConfig] = None,
) -> dict:
    """
    Run the full rolling MINGLE training pipeline.

    Parameters
    ----------
    n_assets : int
        Number of assets for synthetic data fallback.
    n_days : int
        Total days of synthetic price history.
    seed : int
        Random seed for synthetic data.
    config : MINGLEConfig, optional
        Override default paper parameters.

    Returns
    -------
    dict with summary statistics and monthly results.
    """
    if config is None:
        config = MINGLE_CONFIG

    # --- Data loading ---
    prices: pd.DataFrame
    api_key = os.getenv("MASSIVE_TOKEN")
    if api_key:
        print("[Exp1] MASSIVE_TOKEN found — attempting real data fetch.")
        try:
            from data.load_data import fetch_price_panel
            # S&P 100 proxy tickers (first 50 for speed)
            SP100 = [
                "AAPL","MSFT","AMZN","NVDA","GOOGL","META","BRK.B","LLY","JPM","XOM",
                "V","AVGO","TSLA","PG","MA","JNJ","HD","MRK","COST","ABBV",
                "CRM","CVX","BAC","KO","AMD","MCD","PEP","ACN","TMO","WMT",
                "ADBE","NFLX","DIS","CSCO","ABT","VZ","PM","INTC","ORCL","TXN",
                "NKE","WFC","BMY","RTX","DHR","LOW","QCOM","AMGN","UNH","SPGI",
            ]
            tickers = SP100[:n_assets]
            prices = fetch_price_panel(tickers, "2017-01-01", "2026-03-31", api_key)
            print(f"[Exp1] Real data fetched: {prices.shape}")
        except Exception as e:
            print(f"[Exp1] Real data fetch failed ({e}), falling back to synthetic.")
            prices = get_synthetic_panel(n_assets, n_days, seed)
    else:
        print("[Exp1] No MASSIVE_TOKEN — using synthetic data.")
        prices = get_synthetic_panel(n_assets, n_days, seed)

    returns = compute_log_returns(prices)
    print(f"[Exp1] Return panel: {returns.shape[0]} days x {returns.shape[1]} assets")

    # --- Monthly rebalance dates ---
    start = "2019-01-01"
    end = prices.index[-1].strftime("%Y-%m-%d")
    rebalance_dates = generate_monthly_rebalance_dates(prices, start, end, LOOKBACK_DAYS)
    print(f"[Exp1] {len(rebalance_dates)} rebalance dates from {rebalance_dates[0].date()} to {rebalance_dates[-1].date()}")

    convergence_rows = []
    constraint_rows = []
    last_state = None

    for i, rd in enumerate(rebalance_dates):
        # Extract trailing 2-year window
        past_dates = returns.index[returns.index <= rd]
        window = past_dates[-LOOKBACK_DAYS:]
        X = returns.loc[window].values.T  # p x T
        T = X.shape[1]
        Omega = exponential_decay_matrix(T, config.omega)

        print(f"[Exp1] Window {i+1}/{len(rebalance_dates)} | {rd.date()} | T={T}", end=" ")
        result = run_single_window(X, Omega, config, rd)
        last_state = result["state"]
        print(f"| iters={result['n_iter']} conv={result['converged']} obj={result['final_obj']:.4f}")

        convergence_rows.append({
            "date": result["date"],
            "n_iter": result["n_iter"],
            "converged": result["converged"],
            "runtime_s": result["runtime_s"],
            "final_obj": result["final_obj"],
            "final_primal_res": result["final_primal_res"],
            "final_dual_res": result["final_dual_res"],
            "cond_Sigma_R": result["cond_Sigma_R"],
            "cond_Sigma_S": result["cond_Sigma_S"],
            "Sigma_R_min_eig": result["Sigma_R_min_eig"],
        })
        constraint_rows.append({
            "date": result["date"],
            "orthonormality_err": result["orthonormality_err"],
            "W_symmetry_err": result["W_symmetry_err"],
            "W_min_value": result["W_min_value"],
            "W_diag_err": result["W_diag_err"],
            "degree_consistency_err": result["degree_consistency_err"],
        })

    conv_df = pd.DataFrame(convergence_rows).set_index("date")
    const_df = pd.DataFrame(constraint_rows).set_index("date")

    # --- Save CSVs ---
    conv_df.to_csv(RESULTS_DIR / "exp1_convergence.csv")
    const_df.to_csv(RESULTS_DIR / "exp1_constraint_checks.csv")
    print(f"[Exp1] Saved exp1_convergence.csv and exp1_constraint_checks.csv")

    # --- Plots ---
    _plot_convergence(last_state, RESULTS_DIR / "exp1_convergence.png")
    _plot_condition_numbers(conv_df, RESULTS_DIR / "exp1_condition_numbers.png")

    summary = {
        "n_rebalances": len(rebalance_dates),
        "pct_converged": conv_df["converged"].mean() * 100,
        "mean_iters": conv_df["n_iter"].mean(),
        "mean_runtime_s": conv_df["runtime_s"].mean(),
        "mean_cond_R": conv_df["cond_Sigma_R"].mean(),
        "mean_cond_S": conv_df["cond_Sigma_S"].mean(),
        "mean_ortho_err": const_df["orthonormality_err"].mean(),
        "mean_W_sym_err": const_df["W_symmetry_err"].mean(),
        "mean_deg_consistency_err": const_df["degree_consistency_err"].mean(),
        "conv_df": conv_df,
        "const_df": const_df,
    }

    print("\n[Exp1] === Summary ===")
    print(f"  Rebalances:      {summary['n_rebalances']}")
    print(f"  Converged:       {summary['pct_converged']:.1f}%")
    print(f"  Mean iters:      {summary['mean_iters']:.1f}")
    print(f"  Mean runtime:    {summary['mean_runtime_s']:.2f}s")
    print(f"  Mean cond(R):    {summary['mean_cond_R']:.2f}")
    print(f"  Mean cond(S):    {summary['mean_cond_S']:.2f}")
    print(f"  Mean ortho err:  {summary['mean_ortho_err']:.6f}")
    print(f"  Mean W sym err:  {summary['mean_W_sym_err']:.2e}")
    print(f"  Mean deg err:    {summary['mean_deg_consistency_err']:.6f}")

    return summary


def _plot_convergence(state, path: Path) -> None:
    """Plot objective and residuals over ADMM iterations for last window."""
    if state is None or not state.obj_history:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    iters = list(range(len(state.obj_history)))

    axes[0].plot(iters, state.obj_history, color="steelblue")
    axes[0].set_title("Objective value")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Objective")
    axes[0].grid(True, alpha=0.3)

    if state.primal_res_history:
        p_iters = list(range(len(state.primal_res_history)))
        axes[1].semilogy(p_iters, state.primal_res_history, color="firebrick", label="Primal")
        axes[1].semilogy(p_iters, state.dual_res_history, color="darkorange", label="Dual")
        axes[1].set_title("ADMM Residuals")
        axes[1].set_xlabel("Iteration")
        axes[1].set_ylabel("Residual (log scale)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    # Eigenvalue spectrum of last B
    BtB = state.B.T @ state.B
    eigvals = np.linalg.eigvalsh(BtB)[::-1]
    axes[2].bar(range(len(eigvals)), eigvals, color="seagreen")
    axes[2].axhline(1.0, color="red", linestyle="--", alpha=0.7, label="Target=1")
    axes[2].set_title("B^T B eigenvalues (should be ~1)")
    axes[2].set_xlabel("Index")
    axes[2].set_ylabel("Eigenvalue")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("MINGLE ADMM Training Diagnostics (Last Window)", fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Exp1] Saved {path.name}")


def _plot_condition_numbers(conv_df: pd.DataFrame, path: Path) -> None:
    """Plot condition numbers of Sigma_R vs Sigma_S over time."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(conv_df.index, conv_df["cond_Sigma_S"], label="Sample Cov (Sigma_S)", color="firebrick", alpha=0.8)
    ax.plot(conv_df.index, conv_df["cond_Sigma_R"], label="MINGLE Rep. Cov (Sigma_R)", color="steelblue", alpha=0.8)
    ax.set_yscale("log")
    ax.set_title("Condition Numbers: Sigma_R vs Sigma_S over Rolling Windows")
    ax.set_xlabel("Rebalance Date")
    ax.set_ylabel("Condition Number (log scale)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Exp1] Saved {path.name}")


if __name__ == "__main__":
    run_exp1()
