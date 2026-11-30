"""Select the training universe and calculate returns."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_engine.data.panel import clean_panel, pivot_adjusted_close, to_returns


def select_symbols(
    prices: pd.DataFrame,
    panel: pd.DataFrame,
    target_symbol_count: int,
) -> list[str]:
    """Select the most liquid symbols that pass the quality filters.

    A symbol is dropped when it has fewer observations than the typical symbol, its
    daily-return volatility is at least 1, its 90th-percentile dollar volume is below its
    average, or it has more than 25 days of zero volume. The survivors are ranked by
    average dollar volume, because market cap is unavailable.

    Args:
        prices: Long frame of the candidate symbols' prices that `panel` was built from.
        panel: Cleaned adjusted-close panel with dates as rows and symbols as columns.
        target_symbol_count: Number of symbols to select.

    Returns:
        The selected symbols.

    Raises:
        ValueError: If the number of selected symbols differs from `target_symbol_count`,
            for example when too few symbols pass the filters or the cutoff ties.
    """
    counts = panel.count()
    complete_symbols = counts.index[counts >= counts.mode().iloc[0]]

    candidates = prices.loc[prices["symbol"].isin(panel.columns)].sort_values(["symbol", "date"])
    dollar_volume = candidates["close"] * candidates["volume"]
    by_symbol = candidates.assign(
        dollar_volume=dollar_volume,
        daily_return=candidates.groupby("symbol")["adjusted_close"].pct_change(),
    ).groupby("symbol")

    avg_dollar_volume = by_symbol["dollar_volume"].mean()
    volatility = by_symbol["daily_return"].std()
    q90_dollar_volume = by_symbol["dollar_volume"].quantile(q=0.90)

    zero_volume_days = candidates["volume"].eq(0).astype(int).groupby(candidates["symbol"]).sum()

    excluded = (
        set(volatility.index[volatility >= 1])
        | set(q90_dollar_volume.index[q90_dollar_volume < avg_dollar_volume])
        | set(zero_volume_days.index[zero_volume_days > 25])
    )
    eligible = complete_symbols[~complete_symbols.isin(excluded)]
    avg_dollar_volume = avg_dollar_volume.loc[eligible]

    selected_count = min(target_symbol_count, len(avg_dollar_volume))
    threshold = avg_dollar_volume.quantile(1 - selected_count / len(avg_dollar_volume))
    symbols = avg_dollar_volume.loc[avg_dollar_volume >= threshold].index.tolist()

    if len(symbols) != target_symbol_count:
        raise ValueError(f"Expected {target_symbol_count} symbols, but found {len(symbols)}")
    return [str(symbol) for symbol in symbols]


def training_returns(
    prices: pd.DataFrame,
    target_symbol_count: int,
    exclude_symbols: Sequence[str] = (),
) -> pd.DataFrame:
    """Calculate daily returns of the selected training universe.

    Args:
        prices: Long frame of training prices.
        target_symbol_count: Number of symbols to select.
        exclude_symbols: Symbols that never enter the universe, such as the benchmark ETFs.

    Returns:
        Daily returns with dates as rows and the selected symbols as columns.

    Raises:
        ValueError: If `select_symbols` cannot find exactly `target_symbol_count` symbols.
    """
    candidates = prices.loc[~prices["symbol"].isin(exclude_symbols)]
    # Exclude zero-volume prices to avoid spurious price jumps, such as those seen
    # for SFD_OLD
    candidates.loc[candidates["volume"] == 0, "adjusted_close"] = np.nan
    panel = clean_panel(pivot_adjusted_close(candidates))
    symbols = select_symbols(candidates, panel, target_symbol_count)
    return to_returns(panel.reindex(columns=symbols))
