"""Configure backtest runs and their date windows."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass

ETF_SYMBOLS: tuple[str, ...] = ("IWV", "SPY", "QQQ")


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Everything that defines one backtest sweep.

    `periods_per_year=None` means each test window already spans one year, so
    returns are not annualized further. Set a number to compound the window
    return to a yearly rate.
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
    """One year of training data ending (exclusive) on 1 Dec before the test year."""
    return dt.date(test_year - 2, 12, 1), dt.date(test_year - 1, 12, 1)


def backtest_window(test_year: int) -> tuple[dt.date, dt.date]:
    """The test calendar year, end exclusive."""
    return dt.date(test_year, 1, 1), dt.date(test_year + 1, 1, 1)
