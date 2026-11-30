from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from alpha_engine import pipeline
from alpha_engine.config import RunConfig
from alpha_engine.pipeline import replay_run, run_sweep, run_year
from alpha_engine.results import COLUMNS, parse_weights
from alpha_engine.strategies import base
from util.db import NO_INT

PriceFactory = Callable[..., pd.DataFrame]

BENCHMARKS = ("IWV", "SPY", "QQQ")


@pytest.fixture
def market(make_prices: PriceFactory, monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    symbols = {f"S{i}": 1_000.0 * (i + 1) for i in range(15)}
    symbols.update({benchmark: 1e6 for benchmark in BENCHMARKS})
    prices = make_prices(symbols, "2023-11-01", "2026-01-30")

    def fake_load_prices(start: dt.date, end: dt.date, engine: object) -> pd.DataFrame:
        in_window = (prices["date"] >= pd.Timestamp(start)) & (prices["date"] < pd.Timestamp(end))
        return prices.loc[in_window]

    monkeypatch.setattr(pipeline, "load_prices", fake_load_prices)
    return prices


@pytest.fixture
def config() -> RunConfig:
    return RunConfig(
        test_years=(2025,),
        ranks=range(3),
        top_n=10,
        target_symbol_count=12,
        strategies=("cov_eigh", "pca"),
    )


def test_run_year_returns_benchmark_rows_and_one_row_per_strategy_rank(
    market: pd.DataFrame, config: RunConfig
) -> None:
    rows = run_year(config, 2025, MagicMock())

    assert list(rows.columns) == COLUMNS
    benchmarks = rows[rows["benchmark"] != "-"]
    strategies = rows[rows["benchmark"] == "-"]
    assert sorted(benchmarks["benchmark"]) == sorted(BENCHMARKS)
    assert sorted(strategies.loc[strategies["strategy"] == "cov_eigh", "rank"]) == [0, 1, 2]
    assert strategies.loc[strategies["strategy"] == "pca", "rank"].tolist() == [NO_INT]
    assert benchmarks["train_start"].isna().all()
    assert benchmarks["weights"].isna().all()
    assert strategies["train_start"].notna().all()


def test_run_year_metrics_follow_the_one_year_annualization_default(
    market: pd.DataFrame, config: RunConfig
) -> None:
    rows = run_year(config, 2025, MagicMock())

    in_year = (market["date"] >= "2025-01-01") & (market["date"] < "2026-01-01")
    spy = market[(market["symbol"] == "SPY") & in_year]
    expected = spy["adjusted_close"].iloc[-1] / spy["adjusted_close"].iloc[0] - 1
    actual = rows.loc[rows["benchmark"] == "SPY", "annualized_return"].iloc[0]
    assert actual == pytest.approx(expected)


def test_run_year_weights_are_valid_portfolios(market: pd.DataFrame, config: RunConfig) -> None:
    rows = run_year(config, 2025, MagicMock())

    for weights_json in rows["weights"].dropna():
        weights = parse_weights(weights_json)
        assert len(weights) == config.top_n
        assert weights.sum() == pytest.approx(1.0)
        assert (weights <= 0.10 + 1e-6).all()


def test_run_year_skips_a_year_that_cannot_be_loaded(
    market: pd.DataFrame, config: RunConfig, caplog: pytest.LogCaptureFixture
) -> None:
    rows = run_year(config, 2030, MagicMock())

    assert rows.empty
    assert list(rows.columns) == COLUMNS
    assert "Year 2030 skipped" in caplog.text


def test_run_year_keeps_going_after_a_failing_rank_or_strategy(
    market: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class FailsOnRankOne:
        name = "flaky"
        uses_rank = True

        def fit(self, returns: pd.DataFrame) -> pd.DataFrame:
            return returns

        def weights(self, model: pd.DataFrame, rank: int) -> pd.Series:
            if rank == 1:
                raise RuntimeError("bad rank")
            return pd.Series(1.0, index=model.columns)

    class FailsToFit:
        name = "broken"
        uses_rank = True

        def fit(self, returns: pd.DataFrame) -> None:
            raise RuntimeError("cannot fit")

        def weights(self, model: None, rank: int) -> pd.Series:
            raise AssertionError("not reached")

    monkeypatch.setitem(base._REGISTRY, "flaky", FailsOnRankOne())
    monkeypatch.setitem(base._REGISTRY, "broken", FailsToFit())
    config = RunConfig(
        test_years=(2025,),
        ranks=range(3),
        top_n=10,
        target_symbol_count=12,
        strategies=("broken", "flaky"),
    )

    rows = run_year(config, 2025, MagicMock())

    flaky = rows[rows["strategy"] == "flaky"]
    assert sorted(flaky["rank"]) == [0, 2]
    assert not (rows["strategy"] == "broken").any()
    assert "bad rank" in caplog.text
    assert "fit failed" in caplog.text


def test_run_sweep_concatenates_years_and_saves_each_year(
    market: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    table_cls = MagicMock()
    monkeypatch.setattr(pipeline, "BacktestResultsTable", table_cls)
    engine = MagicMock()
    sweep_config = RunConfig(
        test_years=(2025, 2030),
        ranks=range(2),
        top_n=10,
        target_symbol_count=12,
    )

    results = run_sweep(sweep_config, engine, save=True)

    assert set(results["test_year"]) == {2025}
    table_cls.assert_called_once_with(engine, create_if_missing=True)
    (saved,), _ = table_cls.return_value.upsert.call_args
    assert len(saved) == len(results)
    table_cls.return_value.upsert.assert_called_once()


def test_run_sweep_does_not_touch_the_table_by_default(
    market: pd.DataFrame, config: RunConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    table_cls = MagicMock()
    monkeypatch.setattr(pipeline, "BacktestResultsTable", table_cls)

    run_sweep(config, MagicMock())

    table_cls.assert_not_called()


def test_run_sweep_of_nothing_returns_an_empty_frame(market: pd.DataFrame) -> None:
    results = run_sweep(RunConfig(test_years=(2030,)), MagicMock())
    assert results.empty
    assert list(results.columns) == COLUMNS


def test_replay_run_rebuilds_the_stored_cumulative_curve(
    market: pd.DataFrame, config: RunConfig
) -> None:
    rows = run_year(config, 2025, MagicMock())
    stored = rows[rows["strategy"] == "cov_eigh"].iloc[0]

    cumulative = replay_run(stored, MagicMock())

    assert list(cumulative.columns) == ["strategy", *BENCHMARKS]
    assert cumulative["strategy"].iloc[-1] - 1 == pytest.approx(stored["annualized_return"])
    assert np.isfinite(cumulative.to_numpy()).all()


def test_replay_run_rejects_benchmark_rows(market: pd.DataFrame, config: RunConfig) -> None:
    rows = run_year(config, 2025, MagicMock())
    benchmark = rows[rows["benchmark"] == "SPY"].iloc[0]

    with pytest.raises(ValueError, match="no weights"):
        replay_run(benchmark, MagicMock())
