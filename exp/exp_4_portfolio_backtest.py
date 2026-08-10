"""
Experiment 4: Out-of-sample portfolio backtest across allocators, covariance
inputs, transaction costs, and VIX regimes.

Strategies:
  A. Equal Weight (EW)
  B. MVO (min-variance long-only)
  C. HRP
  D. CutV on Sigma_S
  E. CutV on Sigma_B
  F. CutV on Sigma_R  (paper's main claim)
  G. Contagion Cut    (paper's best reported strategy)

Transaction costs: 0, 10, 20, 50 bps
TC convention: cost = tc_bps/10000 * sum(|w_new - w_old|) / 2

VIX regimes (thresholds not in paper; standard conventions used):
  Calm:     VIX < 15
  Elevated: 15 <= VIX < 25
  Crisis:   VIX >= 25

Expected ordering (0 bps): Contagion Cut > CutV(Sigma_R) > CutV(Sigma_S/B) > EW/HRP > MVO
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
from src.mingle.adaptive_cutv import (
    adaptive_cutv,
    compute_leaf_capital_allocation,
    contagion_cut_weights,
    equal_weight_within_leaves,
)
from src.mingle.covariance import factor_covariance, representation_covariance, sample_covariance
from src.mingle.model import MINGLEConfig, MINGLEModel
from src.portfolio.strategies import (
    compute_performance_metrics,
    compute_turnover,
    equal_weight,
    hrp,
    min_variance,
)
from src.utils.math_utils import ensure_psd, exponential_decay_matrix

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MINGLE_CONFIG = MINGLEConfig(
    k=6, lambda_=0.1, alpha=2.2, beta=3.0, delta=1.0, omega=0.997,
    rho_B=1.0, rho_W=1.0, rho_d=1.0, epsilon=1e-6, max_iter=100,
    tol_primal=1e-4, tol_dual=1e-4,
)
LOOKBACK_DAYS = 504
K_FACTORS = 6
TC_BPS_LIST = [0, 10, 20, 50]
CutV_C = 8  # reduced for synthetic universe; paper uses C=24 with 300 assets
VIX_CALM = 15.0
VIX_ELEVATED = 25.0


def build_cutv_weights(Sigma: np.ndarray, W_graph: np.ndarray | None, n_assets: int, contagion: bool = False) -> np.ndarray:
    """Build portfolio weights using Adaptive CutV, optionally with Contagion Cut."""
    C = min(CutV_C, n_assets // 2)
    try:
        leaves, _ = adaptive_cutv(Sigma, C=C)
        leaf_weights = compute_leaf_capital_allocation(leaves, Sigma)
        if contagion and W_graph is not None:
            return contagion_cut_weights(leaves, W_graph, n_assets, leaf_weights)
        else:
            return equal_weight_within_leaves(leaves, n_assets, leaf_weights)
    except Exception as e:
        print(f"    [CutV failed: {e}] — using equal weight fallback")
        return equal_weight(n_assets)


def generate_synthetic_vix(dates: pd.DatetimeIndex, seed: int = 0) -> pd.Series:
    """Synthetic VIX series oscillating through regimes."""
    rng = np.random.default_rng(seed)
    n = len(dates)
    base = 18.0 + 8.0 * np.sin(np.linspace(0, 4 * np.pi, n))
    noise = rng.standard_normal(n) * 2.0
    vix = np.clip(base + noise, 10.0, 60.0)
    return pd.Series(vix, index=dates, name="VIX")


def classify_regime(vix: float) -> str:
    if vix < VIX_CALM:
        return "Calm"
    elif vix < VIX_ELEVATED:
        return "Elevated"
    else:
        return "Crisis"


def run_exp4(
    n_assets: int = 30,
    n_days: int = 1500,
    seed: int = 42,
) -> dict:
    """
    Run full out-of-sample portfolio backtest across strategies and TC levels.

    Returns
    -------
    dict with performance tables, cumulative return series, and regime analysis.
    """
    api_key = os.getenv("MASSIVE_TOKEN")
    if api_key:
        print("[Exp4] MASSIVE_TOKEN found — attempting real data.")
        try:
            from data.load_data import fetch_price_panel
            tickers = [
                "AAPL","MSFT","AMZN","NVDA","GOOGL","META","BRK.B","LLY","JPM","XOM",
                "V","AVGO","TSLA","PG","MA","JNJ","HD","MRK","COST","ABBV",
                "CRM","CVX","BAC","KO","AMD","MCD","PEP","ACN","TMO","WMT",
            ][:n_assets]
            prices = fetch_price_panel(tickers, "2017-01-01", "2026-03-31", api_key)
            print(f"[Exp4] Real data: {prices.shape}")
        except Exception as e:
            print(f"[Exp4] Fallback to synthetic ({e})")
            prices = get_synthetic_panel(n_assets, n_days, seed)
    else:
        print("[Exp4] Using synthetic data.")
        prices = get_synthetic_panel(n_assets, n_days, seed)

    simple_returns = prices.pct_change().dropna()
    log_returns = compute_log_returns(prices)

    from exp.exp_1_mingle_training import generate_monthly_rebalance_dates
    rebalance_dates = generate_monthly_rebalance_dates(
        prices, "2019-01-01", prices.index[-1].strftime("%Y-%m-%d"), LOOKBACK_DAYS
    )
    print(f"[Exp4] {len(rebalance_dates)} rebalances | {prices.shape[1]} assets")

    # Synthetic VIX for all trading days in out-of-sample period
    oos_start = rebalance_dates[0]
    oos_dates = simple_returns.index[simple_returns.index >= oos_start]
    vix_series = generate_synthetic_vix(oos_dates, seed=seed)

    # Strategy names
    strategies = ["EW", "MVO", "HRP", "CutV_S", "CutV_B", "CutV_R", "ContagionCut"]

    # Store: for each strategy, daily returns dict {tc_bps: pd.Series}
    daily_returns_all: dict[str, dict[int, list]] = {s: {tc: [] for tc in TC_BPS_LIST} for s in strategies}
    dates_all: list = []
    weight_prev: dict[str, np.ndarray] = {}
    turnover_all: dict[str, list] = {s: [] for s in strategies}

    n_assets_actual = prices.shape[1]

    for i, rd in enumerate(rebalance_dates):
        # Training window
        past_log = log_returns.index[log_returns.index <= rd]
        window_log = past_log[-LOOKBACK_DAYS:]
        X = log_returns.loc[window_log].values.T  # p x T
        T = X.shape[1]
        Omega = exponential_decay_matrix(T, MINGLE_CONFIG.omega)

        # Holding period: current rebalance to next
        next_rd = rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else simple_returns.index[-1]
        holding = simple_returns.index[(simple_returns.index > rd) & (simple_returns.index <= next_rd)]
        if len(holding) == 0:
            continue
        R_hold = simple_returns.loc[holding].values  # T_hold x p

        # --- Covariance matrices ---
        Sigma_S = ensure_psd(sample_covariance(X, Omega))
        Sigma_B, _, _ = factor_covariance(X, k=K_FACTORS, Omega=Omega)
        Sigma_B = ensure_psd(Sigma_B)

        model = MINGLEModel(MINGLE_CONFIG)
        state = model.fit(X, Omega)
        Sigma_R, _, _ = representation_covariance(state.B, state.F, X, Omega)
        Sigma_R = ensure_psd(Sigma_R)
        W_graph = state.W

        # --- Portfolio weights ---
        weights = {}
        weights["EW"] = equal_weight(n_assets_actual)

        try:
            weights["MVO"] = min_variance(Sigma_R)
        except Exception:
            weights["MVO"] = equal_weight(n_assets_actual)

        try:
            X_ret = log_returns.loc[window_log].values  # T x p
            weights["HRP"] = hrp(X_ret)
        except Exception:
            weights["HRP"] = equal_weight(n_assets_actual)

        weights["CutV_S"] = build_cutv_weights(Sigma_S, None, n_assets_actual, contagion=False)
        weights["CutV_B"] = build_cutv_weights(Sigma_B, None, n_assets_actual, contagion=False)
        weights["CutV_R"] = build_cutv_weights(Sigma_R, None, n_assets_actual, contagion=False)
        weights["ContagionCut"] = build_cutv_weights(Sigma_R, W_graph, n_assets_actual, contagion=True)

        # --- PnL accumulation ---
        for s in strategies:
            w_new = weights[s]
            w_old = weight_prev.get(s, np.zeros(n_assets_actual))
            to = compute_turnover(w_new, w_old)
            turnover_all[s].append(to)
            weight_prev[s] = w_new.copy()

            # Portfolio daily returns over holding period
            port_rets = R_hold @ w_new  # T_hold

            for tc in TC_BPS_LIST:
                cost = to * tc / 10000
                adjusted = port_rets.copy()
                if len(adjusted) > 0:
                    adjusted[0] -= cost
                daily_returns_all[s][tc].extend(adjusted.tolist())

        dates_all.extend(holding.tolist())
        print(f"[Exp4] {rd.date()} | EW={weights['EW'].sum():.2f} CutV_R max={weights['CutV_R'].max():.3f}")

    # Convert to DataFrames
    date_index = pd.DatetimeIndex(dates_all)
    rets_frames: dict[str, dict[int, pd.Series]] = {}
    for s in strategies:
        rets_frames[s] = {}
        for tc in TC_BPS_LIST:
            arr = np.array(daily_returns_all[s][tc])
            if len(arr) > 0:
                rets_frames[s][tc] = pd.Series(arr, index=date_index[:len(arr)], name=s)

    # Compute performance metrics for all strategies x TC
    perf_rows = []
    for s in strategies:
        for tc in TC_BPS_LIST:
            if s not in rets_frames or tc not in rets_frames[s] or len(rets_frames[s][tc]) == 0:
                continue
            r = rets_frames[s][tc].values
            m = compute_performance_metrics(r)
            perf_rows.append({
                "strategy": s,
                "tc_bps": tc,
                **m,
            })

    perf_df = pd.DataFrame(perf_rows)
    perf_df.to_csv(RESULTS_DIR / "exp4_performance_table.csv", index=False)

    # Cumulative returns
    cum_rows = []
    for s in strategies:
        if s in rets_frames and 0 in rets_frames[s]:
            cum = (1 + rets_frames[s][0]).cumprod()
            cum.name = s
            cum_rows.append(cum)
    cum_df = pd.concat(cum_rows, axis=1).dropna() if cum_rows else pd.DataFrame()
    cum_df.to_csv(RESULTS_DIR / "exp4_cumulative_returns.csv")

    # Regime analysis
    regime_rows = []
    for s in strategies:
        if s not in rets_frames or 0 not in rets_frames[s]:
            continue
        r_series = rets_frames[s][0]
        # Align with VIX
        r_aligned = r_series.reindex(oos_dates).dropna()
        vix_aligned = vix_series.reindex(r_aligned.index).dropna()
        common = r_aligned.index.intersection(vix_aligned.index)
        if len(common) == 0:
            continue
        r_c = r_aligned.loc[common].values
        vix_c = vix_aligned.loc[common].values
        for regime, vix_lo, vix_hi in [("Calm", 0, VIX_CALM), ("Elevated", VIX_CALM, VIX_ELEVATED), ("Crisis", VIX_ELEVATED, 999)]:
            mask = (vix_c >= vix_lo) & (vix_c < vix_hi)
            r_reg = r_c[mask]
            if len(r_reg) < 20:
                sharpe_reg = np.nan
            else:
                sharpe_reg = np.mean(r_reg) / (np.std(r_reg, ddof=1) + 1e-10) * np.sqrt(252)
            regime_rows.append({"strategy": s, "regime": regime, "sharpe": sharpe_reg, "n_days": mask.sum()})

    regime_df = pd.DataFrame(regime_rows)
    regime_df.to_csv(RESULTS_DIR / "exp4_performance_by_regime.csv", index=False)

    # Plots
    _plot_cumulative_returns(cum_df, vix_series, RESULTS_DIR / "exp4_cumulative_returns.png")
    _plot_sharpe_by_regime(regime_df, RESULTS_DIR / "exp4_sharpe_by_regime.png")
    _plot_performance_vs_tc(perf_df, RESULTS_DIR / "exp4_sharpe_vs_tc.png")

    # Print summary table
    print("\n[Exp4] === Performance Table (0 bps) ===")
    t0 = perf_df[perf_df["tc_bps"] == 0][["strategy", "cagr", "sharpe", "calmar", "max_drawdown"]].set_index("strategy")
    print(t0.to_string())

    print("\n[Exp4] === Mean Sharpe by Regime ===")
    pivot = regime_df.pivot(index="strategy", columns="regime", values="sharpe")
    print(pivot.to_string())

    return {
        "perf_df": perf_df,
        "cum_df": cum_df,
        "regime_df": regime_df,
        "rets_frames": rets_frames,
    }


def _plot_cumulative_returns(cum_df: pd.DataFrame, vix_series: pd.Series, path: Path) -> None:
    if cum_df.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(cum_df.columns)))
    for col, c in zip(cum_df.columns, colors):
        ax.plot(cum_df.index, cum_df[col], label=col, color=c, alpha=0.85)
    ax.set_title("Cumulative NAV (0 bps Transaction Costs)")
    ax.set_ylabel("Portfolio Value (starting $1)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    # VIX regime shading
    common_dates = vix_series.index.intersection(cum_df.index)
    if len(common_dates) > 0:
        vix_c = vix_series.reindex(common_dates)
        crisis_mask = vix_c >= VIX_ELEVATED
        elevated_mask = (vix_c >= VIX_CALM) & (vix_c < VIX_ELEVATED)
        for mask, color, label in [(crisis_mask, "red", "Crisis"), (elevated_mask, "orange", "Elevated")]:
            start = None
            for d, v in zip(common_dates, mask):
                if v and start is None:
                    start = d
                elif not v and start is not None:
                    ax.axvspan(start, d, alpha=0.1, color=color, label=label if start == common_dates[mask][0] else "")
                    start = None
            if start is not None:
                ax.axvspan(start, common_dates[-1], alpha=0.1, color=color)

    ax2 = axes[1]
    vix_plot = vix_series.reindex(cum_df.index).dropna()
    ax2.fill_between(vix_plot.index, vix_plot.values, alpha=0.6, color="gray")
    ax2.axhline(VIX_CALM, color="orange", linestyle="--", alpha=0.7)
    ax2.axhline(VIX_ELEVATED, color="red", linestyle="--", alpha=0.7)
    ax2.set_ylabel("VIX")
    ax2.set_title("VIX (orange=Elevated threshold, red=Crisis threshold)")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Exp4] Saved {path.name}")


def _plot_sharpe_by_regime(regime_df: pd.DataFrame, path: Path) -> None:
    if regime_df.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    pivot = regime_df.pivot(index="strategy", columns="regime", values="sharpe")
    pivot.plot(kind="bar", ax=ax, colormap="RdYlGn", alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Sharpe Ratio by VIX Regime and Strategy (0 bps)")
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Annualized Sharpe Ratio")
    ax.legend(title="Regime")
    ax.grid(True, alpha=0.3, axis="y")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Exp4] Saved {path.name}")


def _plot_performance_vs_tc(perf_df: pd.DataFrame, path: Path) -> None:
    if perf_df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric, ylabel in zip(axes, ["cagr", "sharpe", "calmar"], ["CAGR", "Sharpe", "Calmar"]):
        for s in perf_df["strategy"].unique():
            sub = perf_df[perf_df["strategy"] == s].sort_values("tc_bps")
            ax.plot(sub["tc_bps"], sub[metric], marker="o", label=s, markersize=4)
        ax.set_title(f"{ylabel} vs Transaction Cost")
        ax.set_xlabel("TC (bps)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    plt.suptitle("Portfolio Performance vs Transaction Costs", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Exp4] Saved {path.name}")


if __name__ == "__main__":
    run_exp4()
