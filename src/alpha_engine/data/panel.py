"""Prepare price panels and returns."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

# The price source uses this value as a placeholder for missing/invalid prices.
PRICE_SENTINEL = 999999.9999


def pivot_adjusted_close(prices: pd.DataFrame) -> pd.DataFrame:
    """Long prices -> date x symbol adjusted-close panel."""
    if prices.empty:
        return pd.DataFrame(index=pd.Index([], name="date"))
    wide = prices.pivot(index="date", columns="symbol", values="adjusted_close")
    wide.index.name = "date"
    wide.columns.name = "symbol"
    return wide.sort_index()


def clean_panel(wide: pd.DataFrame) -> pd.DataFrame:
    """Drop sentinel prices and fill small gaps (one leading day, interior gaps)."""
    return wide.replace(PRICE_SENTINEL, np.nan).bfill(limit=1).ffill(limit_area="inside")


def to_returns(wide: pd.DataFrame) -> pd.DataFrame:
    """Daily returns of a cleaned panel; zero prices are treated as missing."""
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
    """Daily returns for `benchmarks` followed by `symbols`; gaps become 0 return."""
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
