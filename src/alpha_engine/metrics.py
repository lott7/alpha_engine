"""Calculate backtest performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_return(cumulative: pd.Series, periods_per_year: float | None = None) -> float:
    """Calculate the return of a cumulative-growth series, optionally annualized.

    Args:
        cumulative: Cumulative growth of 1, one value per period.
        periods_per_year: Periods in a year, used to compound the total growth to a yearly
            rate from the number of periods observed. None means the series already spans
            one year, so the result is `total growth - 1`.

    Returns:
        The return as a fraction, or NaN if the series is empty.
    """
    periods = len(cumulative)
    if periods == 0:
        return float("nan")
    total = float(cumulative.iloc[-1])
    if periods_per_year is None:
        return total - 1.0
    return float(total ** (periods_per_year / periods) - 1.0)


def daily_returns_from_cumulative(cumulative: pd.Series) -> pd.Series:
    """Convert cumulative growth into daily returns.

    Args:
        cumulative: Cumulative growth of 1, one value per day. Must not be empty.

    Returns:
        Daily returns. The first value is the growth since the start, `cumulative[0] - 1`.
    """
    daily = cumulative.pct_change()
    daily.iloc[0] = cumulative.iloc[0] - 1.0
    return daily


def sharpe_ratio(cumulative: pd.Series, periods_per_year: int = 252) -> float:
    """Calculate the annualized Sharpe ratio from a cumulative-growth series.

    The risk-free rate is zero and the volatility is the population standard deviation.

    Args:
        cumulative: Cumulative growth of 1, one value per day.
        periods_per_year: Trading periods per year used to annualize.

    Returns:
        The Sharpe ratio, or NaN if the series is empty or has no volatility.
    """
    if len(cumulative) == 0:
        return float("nan")
    daily = daily_returns_from_cumulative(cumulative).dropna()
    volatility = float(daily.std(ddof=0))
    if np.isclose(volatility, 0.0):
        return float("nan")
    return float(np.sqrt(periods_per_year) * daily.mean() / volatility)
