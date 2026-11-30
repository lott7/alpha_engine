"""Calculate backtest performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_return(cumulative: pd.Series, periods_per_year: float | None = None) -> float:
    """Return of a cumulative-growth series, optionally annualized.

    With `periods_per_year=None` the series is taken to span one year already, so
    the result is simply `total growth - 1`. Otherwise the total growth is
    compounded to a yearly rate from the number of periods observed.
    """
    periods = len(cumulative)
    if periods == 0:
        return float("nan")
    total = float(cumulative.iloc[-1])
    if periods_per_year is None:
        return total - 1.0
    return float(total ** (periods_per_year / periods) - 1.0)


def daily_returns_from_cumulative(cumulative: pd.Series) -> pd.Series:
    """Convert cumulative growth into daily returns."""
    daily = cumulative.pct_change()
    daily.iloc[0] = cumulative.iloc[0] - 1.0
    return daily


def sharpe_ratio(cumulative: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized Sharpe ratio (zero risk-free rate) from a cumulative-growth series."""
    if len(cumulative) == 0:
        return float("nan")
    daily = daily_returns_from_cumulative(cumulative).dropna()
    volatility = float(daily.std(ddof=0))
    if np.isclose(volatility, 0.0):
        return float("nan")
    return float(np.sqrt(periods_per_year) * daily.mean() / volatility)
