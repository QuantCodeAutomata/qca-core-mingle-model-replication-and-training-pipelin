"""
Experiment 2: Graph interpretability and temporal stability of the learned
exposure-similarity network.

Tests whether the MINGLE graph aligns with sector structure and exhibits
temporal persistence (NMI between consecutive monthly partitions).

Implementation notes:
- Synthetic GICS labels (6 sectors, cyclic assignment) when real labels unavailable
- VIX regimes: Calm < 15, 15 <= Elevated < 25, Crisis >= 25
- Benchmark co-movement graph: |absolute sample correlation|
- Graph sector-alignment ratio = mean within-sector weight / mean between-sector weight
- Reported paper targets: within/between ~5.30 vs 2.42 (calm), ~4.49 vs 1.64 (elevated)
- Temporal NMI target: ~0.768 between consecutive monthly partitions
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
from sklearn.metrics import normalized_mutual_info_score

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import compute_log_returns, get_synthetic_panel
from src.mingle.covariance import sample_covariance
from src.mingle.model import MINGLEConfig, MINGLEModel
from src.mingle.adaptive_cutv import adaptive_cutv
from src.utils.math_utils import exponential_decay_matrix

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MINGLE_CONFIG = MINGLEConfig(
    k=6, lambda_=0.1, alpha=2.2, beta=3.0, delta=1.0, omega=0.997,
    rho_B=1.0, rho_W=1.0, rho_d=1.0, epsilon=1e-6, max_iter=100,
    tol_primal=1e-4, tol_dual=1e-4,
)
LOOKBACK_DAYS = 504
N_SECTORS = 6
# VIX regime thresholds (paper does not specify; these are standard conventions)
VIX_CALM = 15.0
VIX_ELEVATED = 25.0
CutV_C = 8  # reduced from 24 for small synthetic universe


def assign_synthetic_sectors(n_assets: int, n_sectors: int = 6) -> np.ndarray:
    """Cyclic sector assignment: asset i -> sector i % n_sectors."""
    return np.array([i % n_sectors for i in range(n_assets)])


def compute_sector_alignment_ratio(W: np.ndarray, sectors: np.ndarray) -> tuple[float, float]:
    """
    Compute within- and between-sector mean edge weights.

    Returns
    -------
    (within_mean, between_mean)
    """
    n = len(sectors)
    within_vals, between_vals = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if sectors[i] == sectors[j]:
                within_vals.append(W[i, j])
            else:
                between_vals.append(W[i, j])
    wm = np.mean(within_vals) if within_vals else 0.0
    bm = np.mean(between_vals) if between_vals else 1e-10
    return float(wm), float(bm)


def absolute_correlation_graph(X: np.ndarray) -> np.ndarray:
    """Benchmark co-movement graph: |sample correlation|, zero diagonal."""
    Sigma = sample_covariance(X)
    std = np.sqrt(np.diag(Sigma))
    std = np.where(std < 1e-10, 1e-10, std)
    corr = Sigma / np.outer(std, std)
    W_bench = np.abs(corr)
    np.fill_diagonal(W_bench, 0.0)
    return W_bench


def generate_synthetic_vix(n_dates: int, seed: int = 0) -> np.ndarray:
    """Synthetic VIX series oscillating through regimes."""
    rng = np.random.default_rng(seed)
    base = 18.0 + 8.0 * np.sin(np.linspace(0, 4 * np.pi, n_dates))
    noise = rng.standard_normal(n_dates) * 2.0
    return np.clip(base + noise, 10.0, 60.0)


def classify_vix_regime(vix_value: float) -> str:
    if vix_value < VIX_CALM:
        return "Calm"
    elif vix_value < VIX_ELEVATED:
        return "Elevated"
    else:
        return "Crisis"


def run_exp2(
    n_assets: int = 50,
    n_days: int = 1500,
    seed: int = 42,
) -> dict:
    """
    Run graph interpretability and temporal stability experiment.

    Returns
    -------
    dict with summary statistics.
    """
    api_key = os.getenv("MASSIVE_TOKEN")
    if api_key:
        print("[Exp2] MASSIVE_TOKEN found — attempting real data.")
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
            print(f"[Exp2] Real data: {prices.shape}")
        except Exception as e:
            print(f"[Exp2] Fallback to synthetic ({e})")
            prices = get_synthetic_panel(n_assets, n_days, seed)
    else:
        print("[Exp2] Using synthetic data.")
        prices = get_synthetic_panel(n_assets, n_days, seed)

    returns = compute_log_returns(prices)
    n_assets_actual = returns.shape[1]
    sectors = assign_synthetic_sectors(n_assets_actual, N_SECTORS)

    # Monthly rebalance dates
    all_dates = returns.index
    from exp.exp_1_mingle_training import generate_monthly_rebalance_dates
    rebalance_dates = generate_monthly_rebalance_dates(prices, "2019-01-01", prices.index[-1].strftime("%Y-%m-%d"), LOOKBACK_DAYS)
    print(f"[Exp2] {len(rebalance_dates)} rebalances | {n_assets_actual} assets | {N_SECTORS} synthetic sectors")

    # Synthetic VIX
    vix_series = generate_synthetic_vix(len(rebalance_dates), seed=seed)

    sector_ratio_rows = []
    partitions_mingle = []
    partitions_bench = []
    first_W_mingle = None
    first_W_bench = None
    first_sectors = None

    for i, rd in enumerate(rebalance_dates):
        past_dates = returns.index[returns.index <= rd]
        window = past_dates[-LOOKBACK_DAYS:]
        X = returns.loc[window].values.T  # p x T
        T = X.shape[1]
        Omega = exponential_decay_matrix(T, MINGLE_CONFIG.omega)

        # MINGLE model
        model = MINGLEModel(MINGLE_CONFIG)
        state = model.fit(X, Omega)
        W_mingle = state.W.copy()

        # Benchmark: |correlation|
        W_bench = absolute_correlation_graph(X)

        if i == 0:
            first_W_mingle = W_mingle
            first_W_bench = W_bench
            first_sectors = sectors.copy()

        # Sector alignment ratios
        wm_m, bm_m = compute_sector_alignment_ratio(W_mingle, sectors)
        wm_b, bm_b = compute_sector_alignment_ratio(W_bench, sectors)
        vix_val = vix_series[i]
        regime = classify_vix_regime(vix_val)

        sector_ratio_rows.append({
            "date": rd,
            "regime": regime,
            "vix": vix_val,
            "mingle_within": wm_m,
            "mingle_between": bm_m,
            "mingle_ratio": wm_m / max(bm_m, 1e-10),
            "bench_within": wm_b,
            "bench_between": bm_b,
            "bench_ratio": wm_b / max(bm_b, 1e-10),
        })

        # CutV partitions for NMI
        from src.mingle.covariance import representation_covariance
        Sigma_R, _, _ = representation_covariance(state.B, state.F, X, Omega)
        Sigma_S = sample_covariance(X, Omega)
        C_use = min(CutV_C, n_assets_actual // 2)
        try:
            leaves_m, _ = adaptive_cutv(Sigma_R, C=C_use)
            leaves_b, _ = adaptive_cutv(Sigma_S, C=C_use)
            labels_m = np.zeros(n_assets_actual, dtype=int)
            labels_b = np.zeros(n_assets_actual, dtype=int)
            for ci, leaf in enumerate(leaves_m):
                for a in leaf:
                    labels_m[a] = ci
            for ci, leaf in enumerate(leaves_b):
                for a in leaf:
                    labels_b[a] = ci
            partitions_mingle.append(labels_m)
            partitions_bench.append(labels_b)
        except Exception as e:
            print(f"[Exp2] CutV failed at {rd.date()}: {e}")
            if partitions_mingle:
                partitions_mingle.append(partitions_mingle[-1].copy())
                partitions_bench.append(partitions_bench[-1].copy())

        print(f"[Exp2] {rd.date()} | regime={regime} | MINGLE ratio={wm_m/max(bm_m,1e-10):.2f} | Bench ratio={wm_b/max(bm_b,1e-10):.2f}")

    # NMI computation
    nmi_rows = []
    for i in range(1, len(partitions_mingle)):
        nmi_m = normalized_mutual_info_score(partitions_mingle[i - 1], partitions_mingle[i])
        nmi_b = normalized_mutual_info_score(partitions_bench[i - 1], partitions_bench[i])
        nmi_rows.append({
            "date": rebalance_dates[i],
            "nmi_mingle": nmi_m,
            "nmi_bench": nmi_b,
        })

    sector_df = pd.DataFrame(sector_ratio_rows).set_index("date")
    nmi_df = pd.DataFrame(nmi_rows).set_index("date") if nmi_rows else pd.DataFrame()

    # Save
    sector_df.to_csv(RESULTS_DIR / "exp2_sector_ratios.csv")
    nmi_df.to_csv(RESULTS_DIR / "exp2_nmi_series.csv")
    print(f"[Exp2] Saved exp2_sector_ratios.csv and exp2_nmi_series.csv")

    # Plots
    _plot_graph_heatmaps(first_W_mingle, first_W_bench, first_sectors, RESULTS_DIR / "exp2_graph_heatmap.png")
    _plot_nmi_over_time(nmi_df, RESULTS_DIR / "exp2_nmi_over_time.png")

    # Summary by regime
    summary_regime = sector_df.groupby("regime")[["mingle_ratio", "bench_ratio"]].mean()
    print("\n[Exp2] === Sector alignment ratio by regime ===")
    print(summary_regime.to_string())
    mean_nmi = nmi_df["nmi_mingle"].mean() if not nmi_df.empty else np.nan
    print(f"\n[Exp2] Mean consecutive NMI (MINGLE): {mean_nmi:.4f}  (paper target: ~0.768)")

    return {
        "sector_df": sector_df,
        "nmi_df": nmi_df,
        "summary_regime": summary_regime,
        "mean_nmi_mingle": mean_nmi,
        "mean_nmi_bench": nmi_df["nmi_bench"].mean() if not nmi_df.empty else np.nan,
    }


def _plot_graph_heatmaps(W_mingle, W_bench, sectors, path: Path) -> None:
    """Heatmap of MINGLE vs benchmark graph, reordered by sector."""
    if W_mingle is None:
        return
    order = np.argsort(sectors)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, W, title in zip(axes, [W_mingle[np.ix_(order, order)], W_bench[np.ix_(order, order)]],
                             ["MINGLE Graph (sector-ordered)", "Benchmark |Corr| Graph (sector-ordered)"]):
        sns.heatmap(W, ax=ax, cmap="viridis", vmin=0, xticklabels=False, yticklabels=False, cbar=True)
        ax.set_title(title)
        # Add sector boundary lines
        counts = np.bincount(sectors[order])
        boundaries = np.cumsum(counts)[:-1]
        for b in boundaries:
            ax.axhline(b, color="red", lw=0.8, alpha=0.7)
            ax.axvline(b, color="red", lw=0.8, alpha=0.7)
    plt.suptitle("Graph Heatmaps Reordered by Sector (Red lines = sector boundaries)", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Exp2] Saved {path.name}")


def _plot_nmi_over_time(nmi_df: pd.DataFrame, path: Path) -> None:
    """Plot NMI time series for MINGLE and benchmark partitions."""
    if nmi_df.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(nmi_df.index, nmi_df["nmi_mingle"], label="MINGLE partition NMI", color="steelblue", marker="o", markersize=3)
    ax.plot(nmi_df.index, nmi_df["nmi_bench"], label="Benchmark partition NMI", color="firebrick", marker="s", markersize=3, alpha=0.7)
    ax.axhline(nmi_df["nmi_mingle"].mean(), color="steelblue", linestyle="--", alpha=0.5, label=f"MINGLE mean = {nmi_df['nmi_mingle'].mean():.3f}")
    ax.set_ylim(0, 1.05)
    ax.set_title("Temporal NMI Between Consecutive Monthly Partitions")
    ax.set_xlabel("Date")
    ax.set_ylabel("NMI")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Exp2] Saved {path.name}")


if __name__ == "__main__":
    run_exp2()
