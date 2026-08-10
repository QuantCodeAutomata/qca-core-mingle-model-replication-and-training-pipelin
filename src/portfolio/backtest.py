"""Rolling-window portfolio backtester for MINGLE replication experiments.

Supports multiple transaction-cost scenarios and arbitrary strategy callables.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.portfolio.strategies import (
    apply_transaction_costs,
    compute_performance_metrics,
    compute_portfolio_returns,
    compute_turnover,
)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    """Backtest output for a single strategy / tc_bps combination.

    Attributes
    ----------
    strategy_name:
        Human-readable strategy identifier.
    tc_bps:
        Round-trip transaction cost used (basis points).
    daily_returns:
        Date-indexed daily portfolio return series.
    weights_history:
        Date-indexed DataFrame of portfolio weights at each rebalance date.
    turnover_history:
        Date-indexed one-way turnover at each rebalance date.
    metrics:
        Dict of annualised performance metrics (cagr, sharpe, calmar,
        max_drawdown, total_return).
    """

    strategy_name: str
    tc_bps: float
    daily_returns: pd.Series
    weights_history: pd.DataFrame
    turnover_history: pd.Series
    metrics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------

class PortfolioBacktester:
    """Rolling-window portfolio backtester.

    For each rebalance date the backtester:

    1. Extracts the *lookback_years* × 252 historical return window.
    2. Calls ``strategy_fn`` with the covariance estimate and raw returns.
    3. Applies the resulting weights over the holding period until the next
       rebalance.
    4. Deducts transaction costs and stores the net daily returns.

    Parameters
    ----------
    prices:
        Date-indexed close price DataFrame (dates × assets).
    rebalance_dates:
        List of dates on which to rebalance.
    lookback_years:
        Number of years of history to pass to the strategy.
    tc_bps_list:
        List of round-trip transaction costs (in bps) to evaluate.
        Defaults to ``[0, 10, 50]``.
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        rebalance_dates: list,
        lookback_years: int = 2,
        tc_bps_list: Optional[list] = None,
    ) -> None:
        self.prices = prices.sort_index()
        self.rebalance_dates = sorted(rebalance_dates)
        self.lookback_years = lookback_years
        self.tc_bps_list = tc_bps_list if tc_bps_list is not None else [0, 10, 50]

        # Pre-compute simple returns aligned to price index
        self._log_returns: pd.DataFrame = np.log(self.prices / self.prices.shift(1)).dropna()
        self._simple_returns: pd.DataFrame = np.exp(self._log_returns) - 1.0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(
        self,
        strategy_fn: Callable,
        strategy_name: str,
    ) -> dict:
        """Run a strategy across all rebalance dates and tc_bps scenarios.

        Parameters
        ----------
        strategy_fn:
            Callable with signature ``fn(Sigma, returns) -> np.ndarray``
            returning a length-n weight vector.  ``Sigma`` is the sample
            covariance (n × n) and ``returns`` is the T × n lookback window.
        strategy_name:
            Human-readable name stored in each :class:`BacktestResult`.

        Returns
        -------
        dict
            Mapping from ``tc_bps`` (float) to :class:`BacktestResult`.
        """
        lookback_days = int(self.lookback_years * 252)
        n_assets = self.prices.shape[1]
        all_dates = self._simple_returns.index

        # ---- Collect weights and holding-period slices per rebalance date ----
        weight_records: list = []
        period_slices: list = []  # (start_date, end_date, weights, prev_weights)
        prev_weights = np.ones(n_assets) / n_assets

        for i, reb_date in enumerate(self.rebalance_dates):
            # Lookback window ending at reb_date (exclusive of reb_date itself
            # so we don't peek into future)
            window_end = all_dates[all_dates < reb_date]
            if len(window_end) < lookback_days:
                continue
            window = window_end[-lookback_days:]
            ret_window = self._simple_returns.loc[window].values  # (T, n)

            # Covariance from the lookback window
            Sigma = np.cov(ret_window.T) + 1e-6 * np.eye(n_assets)

            try:
                w = strategy_fn(Sigma, ret_window)
                w = np.asarray(w, dtype=float)
                w = np.maximum(w, 0.0)
                total = w.sum()
                if total > 1e-10:
                    w /= total
                else:
                    w = np.ones(n_assets) / n_assets
            except Exception:
                w = np.ones(n_assets) / n_assets

            # Holding period: from reb_date up to (not including) next reb_date
            next_reb = (
                self.rebalance_dates[i + 1]
                if i + 1 < len(self.rebalance_dates)
                else all_dates[-1]
            )
            hold_dates = all_dates[(all_dates >= reb_date) & (all_dates < next_reb)]

            weight_records.append((reb_date, w))
            period_slices.append((hold_dates, w, prev_weights))
            prev_weights = w.copy()

        if not weight_records:
            empty = pd.Series(dtype=float)
            return {
                tc: BacktestResult(
                    strategy_name=strategy_name,
                    tc_bps=float(tc),
                    daily_returns=empty,
                    weights_history=pd.DataFrame(),
                    turnover_history=pd.Series(dtype=float),
                    metrics={},
                )
                for tc in self.tc_bps_list
            }

        # ---- Build daily returns across all periods ----
        all_period_returns: list = []
        turnover_records: list = []

        for hold_dates, w, w_prev in period_slices:
            if len(hold_dates) == 0:
                continue
            period_ret = self._simple_returns.loc[hold_dates].values  # (T_hold, n)
            port_ret = period_ret @ w  # (T_hold,)
            to = compute_turnover(w, w_prev)
            turnover_records.append((hold_dates[0], to))
            all_period_returns.append(
                pd.Series(port_ret, index=hold_dates, name="returns")
            )

        if not all_period_returns:
            empty = pd.Series(dtype=float)
            return {
                tc: BacktestResult(
                    strategy_name=strategy_name,
                    tc_bps=float(tc),
                    daily_returns=empty,
                    weights_history=pd.DataFrame(),
                    turnover_history=pd.Series(dtype=float),
                    metrics={},
                )
                for tc in self.tc_bps_list
            }

        gross_returns = pd.concat(all_period_returns).sort_index()

        # ---- Weights history ----
        weights_history = pd.DataFrame(
            {str(d): w for d, w in weight_records},
            index=self.prices.columns,
        ).T

        turnover_series = pd.Series(
            {d: to for d, to in turnover_records}, name="turnover"
        )

        # ---- Apply each tc scenario ----
        results: dict = {}
        for tc_bps in self.tc_bps_list:
            # Deduct TC on the first day of each holding period
            adj_returns = gross_returns.copy()
            for (hold_date, to) in turnover_records:
                if hold_date in adj_returns.index:
                    loc = adj_returns.index.get_loc(hold_date)
                    adj_returns.iloc[loc] -= to * tc_bps / 10_000.0

            metrics = compute_performance_metrics(adj_returns.values)
            results[float(tc_bps)] = BacktestResult(
                strategy_name=strategy_name,
                tc_bps=float(tc_bps),
                daily_returns=adj_returns,
                weights_history=weights_history,
                turnover_history=turnover_series,
                metrics=metrics,
            )

        return results
