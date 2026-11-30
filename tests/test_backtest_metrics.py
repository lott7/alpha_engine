from __future__ import annotations

import math

import pandas as pd
import pytest

from alpha_engine.backtest import run_backtest
from alpha_engine.metrics import annualized_return, sharpe_ratio


def test_run_backtest_compounds_strategy_and_benchmark_returns() -> None:
    returns = pd.DataFrame(
        {"SPY": [0.01, 0.02], "AAA": [0.10, 0.00], "BBB": [0.00, 0.10]},
        index=pd.Index(pd.to_datetime(["2025-01-02", "2025-01-03"]), name="date"),
    )
    weights = pd.Series({"AAA": 0.5, "BBB": 0.5})

    cumulative = run_backtest(weights, returns, ["SPY"])

    assert list(cumulative.columns) == ["strategy", "SPY"]
    assert cumulative["strategy"].tolist() == pytest.approx([1.05, 1.05 * 1.05])
    assert cumulative["SPY"].tolist() == pytest.approx([1.01, 1.01 * 1.02])
    assert cumulative.index.equals(returns.index)


def test_run_backtest_reports_missing_columns() -> None:
    returns = pd.DataFrame({"SPY": [0.01]})
    with pytest.raises(ValueError, match="missing columns"):
        run_backtest(pd.Series({"AAA": 1.0}), returns, ["SPY"])
    with pytest.raises(ValueError, match="missing columns"):
        run_backtest(pd.Series({"AAA": 1.0}), pd.DataFrame({"AAA": [0.1]}), ["SPY"])


def test_annualized_return_of_a_one_year_window_is_the_total_return() -> None:
    cumulative = pd.Series([1.01, 1.05, 1.20])
    assert annualized_return(cumulative) == pytest.approx(0.20)


def test_annualized_return_compounds_when_periods_per_year_is_given() -> None:
    cumulative = pd.Series([1.0] * 125 + [1.21])  # 126 periods, half a year
    assert annualized_return(cumulative, periods_per_year=252) == pytest.approx(1.21**2 - 1)


def test_annualized_return_of_nothing_is_nan() -> None:
    assert math.isnan(annualized_return(pd.Series(dtype=float)))


def test_sharpe_ratio_matches_the_daily_formula() -> None:
    daily = pd.Series([0.01, -0.01, 0.02, 0.0])
    cumulative = (1 + daily).cumprod()
    expected = math.sqrt(252) * daily.mean() / daily.std(ddof=0)
    assert sharpe_ratio(cumulative) == pytest.approx(expected)
    assert sharpe_ratio(cumulative, periods_per_year=12) == pytest.approx(
        math.sqrt(12) * daily.mean() / daily.std(ddof=0)
    )


def test_sharpe_ratio_is_nan_without_volatility_or_data() -> None:
    assert math.isnan(sharpe_ratio(pd.Series([1.0, 1.0, 1.0])))
    assert math.isnan(sharpe_ratio(pd.Series(dtype=float)))
