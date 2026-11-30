from __future__ import annotations

import datetime as dt
from unittest.mock import MagicMock

import pandas as pd
import pytest
from util.db import NO_BENCHMARK, NO_INT, NO_STRATEGY, BacktestResultsTable

from alpha_engine import results as results_module
from alpha_engine.results import (
    COLUMNS,
    benchmark_row,
    decode_results,
    load_results,
    parse_weights,
    results_frame,
    save_results,
    strategy_row,
    weights_to_json,
)

TRAIN = (dt.date(2023, 12, 1), dt.date(2024, 12, 1))
TEST = (dt.date(2025, 1, 1), dt.date(2026, 1, 1))


def _strategy_row(rank: int | None = 2, **overrides: object) -> dict[str, object]:
    row = strategy_row(
        strategy="cov_eigh",
        test_year=2025,
        rank=rank,
        top_n=20,
        target_symbol_count=2000,
        train_window=TRAIN,
        test_window=TEST,
        annualized_return=0.12,
        sharpe_ratio=1.1,
        weights=pd.Series({"AAA": 0.4, "BBB": 0.6}),
    )
    row.update(overrides)
    return row


def _benchmark_row() -> dict[str, object]:
    return benchmark_row(
        benchmark="SPY",
        test_year=2025,
        test_window=TEST,
        annualized_return=0.1,
        sharpe_ratio=0.9,
    )


def test_weights_round_trip_through_json_sorted_by_weight() -> None:
    weights = pd.Series({"AAA": 0.4, "BBB": 0.6})
    encoded = weights_to_json(weights)
    assert encoded == '{"BBB": 0.6, "AAA": 0.4}'
    assert parse_weights(encoded).to_dict() == weights.to_dict()


def test_parse_weights_of_null_is_empty() -> None:
    assert parse_weights(None).empty
    assert parse_weights(pd.NA).empty


def test_rows_use_sentinels_for_keys_that_do_not_apply() -> None:
    strategy, benchmark, rankless = _strategy_row(), _benchmark_row(), _strategy_row(rank=None)

    assert strategy["benchmark"] == NO_BENCHMARK
    assert benchmark["strategy"] == NO_STRATEGY
    assert [benchmark[k] for k in ("rank", "top_n", "target_symbol_count")] == [NO_INT] * 3
    assert benchmark["train_start"] is None and benchmark["weights"] is None
    assert rankless["rank"] == NO_INT
    assert strategy["lambda_fac"] == 0.0
    assert benchmark["lambda_fac"] == -1.0
    assert strategy["performance_attr"] is None


def test_result_rows_pass_the_util_table_validation() -> None:
    frame = results_frame([_strategy_row(), _strategy_row(rank=None), _benchmark_row()])
    batch = BacktestResultsTable(MagicMock())._stamp_and_validate(frame)
    assert len(batch.rows) == 3
    assert list(frame.columns) == COLUMNS


def test_empty_results_frame_keeps_the_columns() -> None:
    assert list(results_frame([]).columns) == COLUMNS


def test_decode_results_restores_nulls_and_drops_audit_columns() -> None:
    stored = results_frame([_strategy_row(), _benchmark_row()])
    stored["strategy"] = stored["strategy"].str.upper()
    stored["audit_created_at"] = pd.Timestamp("2026-01-01")

    decoded = decode_results(stored)

    assert list(decoded.columns) == COLUMNS
    strategy = decoded.loc[decoded["benchmark"].isna()].iloc[0]
    benchmark = decoded.loc[decoded["strategy"].isna()].iloc[0]
    assert strategy["strategy"] == "COV_EIGH"
    assert strategy["rank"] == 2
    assert pd.isna(benchmark["rank"]) and pd.isna(benchmark["top_n"])
    assert pd.isna(benchmark["lambda_fac"])
    assert strategy["lambda_fac"] == 0.0
    assert benchmark["benchmark"] == "SPY"
    assert pd.isna(benchmark["train_start"])
    assert decoded["test_start"].iloc[0] == pd.Timestamp("2025-01-01")


def test_save_results_upserts_into_the_util_table(monkeypatch: pytest.MonkeyPatch) -> None:
    table_cls = MagicMock()
    monkeypatch.setattr(results_module, "BacktestResultsTable", table_cls)
    engine = MagicMock()
    frame = results_frame([_benchmark_row(), _strategy_row()])
    assert frame["weights"].notna().iloc[0]  # rows with weights come first

    save_results(frame.iloc[::-1], engine)

    table_cls.assert_called_once_with(engine, create_if_missing=True)
    (saved,), _ = table_cls.return_value.upsert.call_args
    pd.testing.assert_frame_equal(saved, frame)


def test_load_results_filters_by_year_and_uppercases_strings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table_cls = MagicMock()
    stored = results_frame([_strategy_row()])
    table_cls.return_value.read_date_range.return_value = stored
    monkeypatch.setattr(results_module, "BacktestResultsTable", table_cls)

    loaded = load_results(
        MagicMock(),
        start_year=2024,
        end_year=2025,
        filters={"strategy": "cov_eigh", "benchmark": ["spy", "iwv"]},
    )

    table_cls.return_value.read_date_range.assert_called_once_with(
        "test_start",
        dt.date(2024, 1, 1),
        dt.date(2025, 12, 31),
        filters={"strategy": "COV_EIGH", "benchmark": ["SPY", "IWV"]},
    )
    assert len(loaded) == 1
