"""Prepare price panels and returns."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

# The price source uses this value as a placeholder for missing/invalid prices.
PRICE_SENTINEL = 999999.9999


def pivot_adjusted_close(prices: pd.DataFrame) -> pd.DataFrame:
    """Pivot long prices into a panel of adjusted close prices.

    Args:
        prices: Long frame with `date`, `symbol` and `adjusted_close` columns.

    Returns:
        Panel with dates as rows and symbols as columns, sorted by date. Empty if `prices`
        is empty.
    """
    if prices.empty:
        return pd.DataFrame(index=pd.Index([], name="date"))
    wide = prices.pivot(index="date", columns="symbol", values="adjusted_close")
    wide.index.name = "date"
    wide.columns.name = "symbol"
    return wide.sort_index()


def clean_panel(wide: pd.DataFrame) -> pd.DataFrame:
    """Drop sentinel prices and fill small gaps.

    Fills one leading day and interior gaps.

    Args:
        wide: Price panel with dates as rows and symbols as columns.

    Returns:
        Panel of the same shape with `PRICE_SENTINEL` replaced by NaN and small gaps filled.
    """
    return wide.replace(PRICE_SENTINEL, np.nan).bfill(limit=1).ffill(limit_area="inside")


def to_returns(wide: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily returns of a cleaned panel, treating zero prices as missing.

    Args:
        wide: Cleaned price panel with dates as rows and symbols as columns.

    Returns:
        Daily returns without the first date.
    """
    filled = wide.replace(0, np.nan).ffill(limit_area="inside")
    returns = filled.pct_change().iloc[1:, :]
    returns.index.name = wide.index.name
    returns.columns.name = wide.columns.name
    return returns


def backtest_returns(
    prices: pd.DataFrame,
    symbols: Sequence[str],
    benchmarks: Sequence[str],
) -> pd.DataFrame:
    """Calculate daily returns for benchmarks followed by symbols.

    Zero-volume rows in `prices` are set to NaN in place. Gaps in the returns become 0.

    Args:
        prices: Long frame with `date`, `symbol`, `volume` and `adjusted_close` columns.
        symbols: Portfolio symbols to include.
        benchmarks: Benchmark symbols, placed before `symbols` in the output.

    Returns:
        Daily returns with dates as rows and benchmarks then symbols as columns.
    """
    columns = [*benchmarks, *symbols]
    # Exclude zero-volume prices to avoid spurious price jumps, such as those seen
    # for SFD_OLD
    prices.loc[prices["volume"] == 0, "adjusted_close"] = np.nan

    wide = pivot_adjusted_close(prices[prices["symbol"].isin(columns)])

    # Example: ANG 1/1 - 12/31/2021
    # Data contains date/pricing gaps -> 337.01 - 0 - 333
    returns = (
        wide.reindex(columns=columns).replace(0, np.nan).ffill().pct_change().iloc[1:, :].fillna(0)
    )
    returns.index.name = "date"
    returns.columns.name = "symbol"
    return returns
