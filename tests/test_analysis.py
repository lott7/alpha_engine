from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from alpha_engine.analysis import (
    best_rank_per_year,
    excess_vs_benchmark,
    pivot_metric,
    split_results,
    weight_concentration,
)
from alpha_engine.results import benchmark_row, decode_results, results_frame, strategy_row


def _window(year: int) -> tuple[dt.date, dt.date]:
    return dt.date(year, 1, 1), dt.date(year + 1, 1, 1)


@pytest.fixture
def results() -> pd.DataFrame:
    rows = []
    for year, benchmark_return in ((2024, 0.10), (2025, 0.05)):
        rows.append(
            benchmark_row(
                benchmark="SPY",
                test_year=year,
                test_window=_window(year),
                annualized_return=benchmark_return,
                sharpe_ratio=0.5,
            )
        )
        for rank, (ret, sharpe) in enumerate([(0.20, 1.0), (0.30, 0.8), (0.00, 1.5)]):
            rows.append(
                strategy_row(
                    strategy="cov_eigh",
                    test_year=year,
                    rank=rank,
                    top_n=20,
                    target_symbol_count=2000,
                    train_window=_window(year - 2),
                    test_window=_window(year),
                    annualized_return=ret + (year - 2024) / 100,
                    sharpe_ratio=sharpe,
                    weights=pd.Series({"AAA": 0.7, "BBB": 0.3})
                    if rank == 0
                    else pd.Series({"AAA": 1.0}),
                )
            )
    stored = results_frame(rows)
    stored["strategy"] = stored["strategy"].str.upper()
    stored["benchmark"] = stored["benchmark"].str.upper()
    return decode_results(stored)


def test_split_results_separates_strategy_and_benchmark_rows(results: pd.DataFrame) -> None:
    strategies, benchmarks = split_results(results)
    assert len(strategies) == 6
    assert len(benchmarks) == 2
    assert strategies["benchmark"].isna().all()
    assert benchmarks["strategy"].isna().all()


def test_pivot_metric_is_year_by_rank(results: pd.DataFrame) -> None:
    strategies, _ = split_results(results)
    table = pivot_metric(strategies, "annualized_return", strategy="cov_eigh")
    assert list(table.index) == [2024, 2025]
    assert list(table.columns) == [0, 1, 2]
    assert table.loc[2025, 1] == pytest.approx(0.31)


def test_best_rank_per_year_picks_the_highest_metric(results: pd.DataFrame) -> None:
    strategies, _ = split_results(results)
    best = best_rank_per_year(strategies, "sharpe_ratio")
    assert best["test_year"].tolist() == [2024, 2025]
    assert best["rank"].tolist() == [2, 2]
    assert best["sharpe_ratio"].tolist() == [1.5, 1.5]


def test_excess_vs_benchmark_joins_on_test_year(results: pd.DataFrame) -> None:
    strategies, benchmarks = split_results(results)
    excess = excess_vs_benchmark(strategies, benchmarks, "spy")
    row = excess[(excess["test_year"] == 2025) & (excess["rank"] == 1)].iloc[0]
    assert row["benchmark_annualized_return"] == pytest.approx(0.05)
    assert row["excess_annualized_return"] == pytest.approx(0.31 - 0.05)
    assert len(excess) == 6


def test_weight_concentration_summarizes_stored_weights(results: pd.DataFrame) -> None:
    strategies, _ = split_results(results)
    concentration = weight_concentration(strategies)
    rank0 = concentration[concentration["rank"] == 0].iloc[0]
    rank1 = concentration[concentration["rank"] == 1].iloc[0]
    assert rank0["n_positions"] == 2
    assert rank0["max_weight"] == pytest.approx(0.7)
    assert rank0["hhi"] == pytest.approx(0.58)
    assert rank1["hhi"] == pytest.approx(1.0)
