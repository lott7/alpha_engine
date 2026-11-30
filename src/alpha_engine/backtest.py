"""Calculate portfolio and benchmark returns."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def run_backtest(
    weights: pd.Series,
    returns: pd.DataFrame,
    benchmarks: Sequence[str],
) -> pd.DataFrame:
    """Compute cumulative growth of 1 for the weighted portfolio and each benchmark.

    Args:
        weights: Portfolio weights indexed by symbol.
        returns: Daily returns with dates as rows and symbols as columns. Must contain
            every weight symbol and every benchmark.
        benchmarks: Benchmark symbols to track alongside the portfolio.

    Returns:
        Cumulative growth indexed by date, with a `strategy` column for the portfolio and
        one column per benchmark.

    Raises:
        ValueError: If `returns` lacks a weight symbol or benchmark column.
    """
    missing = [s for s in [*weights.index, *benchmarks] if s not in returns.columns]
    if missing:
        raise ValueError(f"returns is missing columns: {missing[:5]}")

    strategy_returns = returns[list(weights.index)].to_numpy() @ weights.to_numpy(dtype=float)
    cumulative = pd.DataFrame(index=returns.index)
    cumulative["strategy"] = np.cumprod(1 + strategy_returns)
    for symbol in benchmarks:
        cumulative[symbol] = (1 + returns[symbol]).cumprod()
    return cumulative
