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
    """Cumulative growth of 1 for the weighted portfolio ("strategy") and each benchmark.

    `returns` is a date x symbol frame of daily returns containing the weight
    symbols and the benchmarks.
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
