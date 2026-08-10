"""Data abstraction layer for MINGLE.

Supports fetching price data from the Massive API, loading from CSV,
and generating synthetic GBM panels for testing.
"""

import os
import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def fetch_price_panel(
    tickers: list[str],
    start: str,
    end: str,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch daily close prices from the Massive API and build a date-aligned panel.

    Parameters
    ----------
    tickers:
        List of asset ticker symbols.
    start:
        Start date string in 'YYYY-MM-DD' format.
    end:
        End date string in 'YYYY-MM-DD' format.
    api_key:
        Massive API key. Falls back to the ``MASSIVE_TOKEN`` environment variable.

    Returns
    -------
    pd.DataFrame
        Date-indexed DataFrame (dates × assets) of close prices, forward-filled
        with leading NaN rows dropped.
    """
    from massive import RESTClient  # type: ignore[import]

    resolved_key = api_key or os.getenv("MASSIVE_TOKEN")
    if not resolved_key:
        raise ValueError(
            "No API key provided and MASSIVE_TOKEN environment variable is not set."
        )

    client = RESTClient(api_key=resolved_key)
    frames: dict[str, pd.Series] = {}

    for ticker in tickers:
        try:
            aggs = client.list_aggs(
                ticker,
                multiplier=1,
                timespan="day",
                from_=start,
                to=end,
                limit=50000,
            )
            records = list(aggs)
            if not records:
                logger.warning("No data returned for ticker %s", ticker)
                continue

            dates = pd.to_datetime([r.timestamp for r in records], unit="ms", utc=True)
            closes = [r.close for r in records]
            series = pd.Series(closes, index=dates.normalize(), name=ticker)
            series = series[~series.index.duplicated(keep="last")].sort_index()
            frames[ticker] = series

        except Exception as exc:
            logger.warning("Failed to fetch %s: %s", ticker, exc)

    if not frames:
        raise RuntimeError("No data fetched for any of the requested tickers.")

    panel = pd.DataFrame(frames)
    panel = panel.sort_index().ffill()
    # Drop rows that are still all-NaN (leading rows before any ticker has data)
    panel = panel.dropna(how="all")
    return panel


def load_csv_panel(path: str) -> pd.DataFrame:
    """Load a price panel from a CSV file.

    The CSV is expected to have a date column (parseable by pandas) as the index
    and one column per asset.

    Parameters
    ----------
    path:
        Filesystem path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Date-indexed close price panel, forward-filled with leading NaN rows dropped.
    """
    panel = pd.read_csv(path, index_col=0, parse_dates=True)
    panel = panel.sort_index().ffill()
    panel = panel.dropna(how="all")
    return panel


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns from a price panel.

    Parameters
    ----------
    prices:
        Date-indexed DataFrame of close prices (dates × assets).

    Returns
    -------
    pd.DataFrame
        Log return panel with the same columns; the first row is dropped because
        it would be NaN.
    """
    log_returns = np.log(prices / prices.shift(1)).dropna(how="all")
    return log_returns


def get_synthetic_panel(
    n_assets: int = 50,
    n_days: int = 504,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic close-price panel via geometric Brownian motion.

    Parameters
    ----------
    n_assets:
        Number of simulated assets.
    n_days:
        Number of trading days to simulate.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Date-indexed DataFrame (n_days × n_assets) of simulated close prices
        starting from 2020-01-02.
    """
    rng = np.random.default_rng(seed)

    # Low-rank factor structure: k=5 latent factors
    k = 5
    mu = 0.0
    dt = 1.0 / 252.0

    # Factor loadings: n_assets x k
    B = rng.standard_normal((n_assets, k))
    B /= np.linalg.norm(B, axis=1, keepdims=True)

    # Factor covariance: k x k (positive definite)
    A = rng.standard_normal((k, k))
    factor_cov = (A @ A.T) / k * 0.04  # annualised ~4% factor vol per component

    # Idiosyncratic vol (annualised 10–30%)
    idio_vol = rng.uniform(0.10, 0.30, size=n_assets) * np.sqrt(dt)

    # Simulate factor paths
    factor_shocks = rng.multivariate_normal(
        np.zeros(k), factor_cov * dt, size=n_days
    )  # (n_days, k)
    idio_shocks = rng.standard_normal((n_days, n_assets)) * idio_vol

    log_rets = mu * dt + factor_shocks @ B.T + idio_shocks  # (n_days, n_assets)

    prices = np.exp(np.cumsum(log_rets, axis=0))  # start near 1.0
    dates = pd.bdate_range(start="2020-01-02", periods=n_days)
    tickers = [f"SYN{i:03d}" for i in range(n_assets)]

    return pd.DataFrame(prices, index=dates, columns=tickers)
