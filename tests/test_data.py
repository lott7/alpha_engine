from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from alpha_engine.config import RunConfig, backtest_window, train_window
from alpha_engine.data import (
    PRICE_SENTINEL,
    backtest_returns,
    clean_panel,
    load_prices,
    pivot_adjusted_close,
    select_symbols,
    to_returns,
    training_returns,
)

PriceFactory = Callable[..., pd.DataFrame]


def test_windows_follow_the_test_year() -> None:
    assert train_window(2025) == (dt.date(2023, 12, 1), dt.date(2024, 12, 1))
    assert backtest_window(2025) == (dt.date(2025, 1, 1), dt.date(2026, 1, 1))


def test_run_config_defaults() -> None:
    config = RunConfig()
    assert config.periods_per_year is None
    assert config.benchmarks == ("IWV", "SPY", "QQQ")
    assert list(config.ranks) == list(range(26))


def test_pivot_adjusted_close_builds_a_sorted_date_by_symbol_panel() -> None:
    prices = pd.DataFrame(
        {
            "symbol": ["B", "A", "A", "B"],
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-03"]),
            "adjusted_close": [20.0, 11.0, 10.0, 21.0],
        }
    )
    wide = pivot_adjusted_close(prices)
    assert list(wide.columns) == ["A", "B"]
    assert wide.index.is_monotonic_increasing
    assert wide.loc["2024-01-03", "A"] == 11.0
    assert wide.index.name == "date"
    assert wide.columns.name == "symbol"


def test_pivot_adjusted_close_of_empty_prices_is_empty() -> None:
    assert pivot_adjusted_close(pd.DataFrame()).empty


def test_clean_panel_drops_sentinel_and_fills_small_gaps() -> None:
    wide = pd.DataFrame(
        {
            "A": [np.nan, 10.0, PRICE_SENTINEL, 12.0, np.nan],
            "B": [np.nan, np.nan, 5.0, 6.0, 7.0],
        }
    )
    cleaned = clean_panel(wide)
    assert cleaned["A"].tolist()[:4] == [
        10.0,
        10.0,
        12.0,
        12.0,
    ]  # back-fill runs before forward-fill
    assert np.isnan(cleaned["A"].iloc[4])  # trailing gaps stay empty
    assert np.isnan(cleaned["B"].iloc[0])  # only one leading day is back-filled
    assert cleaned["B"].iloc[1] == 5.0


def test_to_returns_treats_zero_prices_as_missing() -> None:
    wide = pd.DataFrame({"A": [100.0, 0.0, 110.0]})
    returns = to_returns(wide)
    assert returns["A"].tolist() == pytest.approx([0.0, 0.1])


def test_backtest_returns_orders_benchmarks_first_and_fills_gaps_with_zero() -> None:
    dates = pd.bdate_range("2025-01-01", periods=3)
    prices = pd.DataFrame(
        {
            "symbol": ["SPY"] * 3 + ["AAA"] * 2 + ["OTHER"] * 3,
            "date": [*dates, *dates[:2], *dates],
            "adjusted_close": [100.0, 101.0, 102.0, 10.0, 11.0, 1.0, 1.0, 1.0],
            "volume": [100] * 8,
        }
    )
    returns = backtest_returns(prices, ["AAA", "MISSING"], ["SPY"])
    assert list(returns.columns) == ["SPY", "AAA", "MISSING"]
    assert len(returns) == 2
    assert returns["AAA"].tolist() == pytest.approx([0.1, 0.0])
    assert (returns["MISSING"] == 0).all()


def _universe_prices(make_prices: PriceFactory) -> pd.DataFrame:
    normal = {f"S{i}": 1_000.0 * (i + 1) for i in range(8)}
    others = {"VOLATILE": 5_000.0, "SPIKY": 5_000.0, "SHORT": 5_000.0, "SPY": 1e6}
    prices = make_prices({**normal, **others}, "2024-01-01", "2024-02-09")
    volatile = prices["symbol"] == "VOLATILE"
    prices.loc[volatile, "adjusted_close"] = np.where(np.arange(volatile.sum()) % 2 == 0, 1.0, 10.0)
    spiky = prices["symbol"] == "SPIKY"
    prices.loc[spiky & (prices["date"] == prices["date"].min()), "volume"] = 1e9
    short = (prices["symbol"] == "SHORT") & (prices["date"] < "2024-01-10")
    return prices.loc[~short]


def test_select_symbols_applies_quality_filters_and_ranks_by_dollar_volume(
    make_prices: PriceFactory,
) -> None:
    prices = _universe_prices(make_prices)
    candidates = prices.loc[prices["symbol"] != "SPY"]
    panel = clean_panel(pivot_adjusted_close(candidates))

    symbols = select_symbols(candidates, panel, target_symbol_count=5)

    assert sorted(symbols) == ["S3", "S4", "S5", "S6", "S7"]


def test_select_symbols_raises_when_the_target_cannot_be_met(make_prices: PriceFactory) -> None:
    prices = _universe_prices(make_prices)
    candidates = prices.loc[prices["symbol"] != "SPY"]
    panel = clean_panel(pivot_adjusted_close(candidates))

    with pytest.raises(ValueError, match="Expected 20 symbols"):
        select_symbols(candidates, panel, target_symbol_count=20)


def test_training_returns_excludes_benchmarks_and_returns_selected_symbols(
    make_prices: PriceFactory,
) -> None:
    returns = training_returns(_universe_prices(make_prices), 5, exclude_symbols=["SPY"])
    assert sorted(returns.columns) == ["S3", "S4", "S5", "S6", "S7"]
    assert not returns.isna().any().any()


def test_load_prices_queries_the_requested_window(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = MagicMock()
    connection = engine.connect.return_value.__enter__.return_value
    frame = pd.DataFrame({"symbol": ["A"], "date": [pd.Timestamp("2024-01-02")]})
    calls: list[dict[str, object]] = []

    def fake_read_sql(query: object, conn: object, **kwargs: object) -> pd.DataFrame:
        assert conn is connection
        calls.append(dict(kwargs))
        return frame

    monkeypatch.setattr(pd, "read_sql", fake_read_sql)
    result = load_prices(dt.date(2024, 1, 1), dt.date(2025, 1, 1), engine)

    assert result is frame
    assert calls[0]["params"] == {
        "start_date": dt.date(2024, 1, 1),
        "end_date": dt.date(2025, 1, 1),
    }
    assert calls[0]["parse_dates"] == ["date"]
