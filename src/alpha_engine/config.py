"""Configure backtest runs and their date windows."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass

ETF_SYMBOLS: tuple[str, ...] = ("IWV", "SPY", "QQQ")


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Define one backtest sweep.

    Attributes:
        test_years: Calendar years to test.
        ranks: Eigenvector ranks to run for each year.
        top_n: Number of positions held in each portfolio.
        target_symbol_count: Size of the symbol universe selected for each training window.
        benchmarks: ETF symbols reported next to each strategy.
        strategies: Names of the strategies to run.
        periods_per_year: Periods per year used to annualize returns. None means each test
            window already spans one year, so returns are not annualized further.
        sharpe_periods_per_year: Trading periods per year used to annualize the Sharpe ratio.
    """

    test_years: Sequence[int] = range(2025, 2026)
    ranks: Sequence[int] = range(26)
    top_n: int = 20
    target_symbol_count: int = 2000
    benchmarks: tuple[str, ...] = ETF_SYMBOLS
    strategies: tuple[str, ...] = ("cov_eigh",)
    periods_per_year: float | None = None
    sharpe_periods_per_year: int = 252


def train_window(test_year: int) -> tuple[dt.date, dt.date]:
    """Return the training window for a test year.

    The window spans one year and ends (exclusive) on 1 December before the test year.

    Args:
        test_year: Calendar year to be tested.

    Returns:
        Start (inclusive) and end (exclusive) dates of the training window.
    """
    return dt.date(test_year - 2, 12, 1), dt.date(test_year - 1, 12, 1)


def backtest_window(test_year: int) -> tuple[dt.date, dt.date]:
    """Return the test window for a test year.

    Args:
        test_year: Calendar year to be tested.

    Returns:
        First day of the year (inclusive) and first day of the next year (exclusive).
    """
    return dt.date(test_year, 1, 1), dt.date(test_year + 1, 1, 1)
