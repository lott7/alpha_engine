"""Build, store and load backtest results."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.engine import Engine
from util.db import NO_BENCHMARK, NO_INT, NO_STRATEGY, BacktestResultsTable, get_sql_engine

from alpha_engine.portfolio import EQUAL_WEIGHT_PENALTY

COLUMNS = [
    "strategy",
    "benchmark",
    "test_year",
    "rank",
    "top_n",
    "target_symbol_count",
    "train_start",
    "train_end",
    "test_start",
    "test_end",
    "annualized_return",
    "sharpe_ratio",
    "lambda_fac",
    "weights",
    "performance_attr",
]
_DATE_COLUMNS = ["train_start", "train_end", "test_start", "test_end"]
_INT_COLUMNS = ["rank", "top_n", "target_symbol_count"]


def strategy_row(
    *,
    strategy: str,
    test_year: int,
    rank: int | None,
    top_n: int,
    target_symbol_count: int,
    train_window: tuple[dt.date, dt.date],
    test_window: tuple[dt.date, dt.date],
    annualized_return: float,
    sharpe_ratio: float,
    weights: pd.Series,
) -> dict[str, Any]:
    """Build one result row for a strategy run.

    Args:
        strategy: Strategy name.
        test_year: Calendar year that was tested.
        rank: Eigenvector rank used. None marks strategies that do not depend on rank.
        top_n: Number of positions held.
        target_symbol_count: Size of the symbol universe used for training.
        train_window: Start (inclusive) and end (exclusive) dates of the training data.
        test_window: Start (inclusive) and end (exclusive) dates of the test period.
        annualized_return: Return over the test period as a fraction.
        sharpe_ratio: Annualized Sharpe ratio over the test period.
        weights: Portfolio weights indexed by symbol. Stored as JSON.

    Returns:
        Row keyed by `COLUMNS`, with sentinels in the benchmark column.
    """
    return {
        "strategy": strategy,
        "benchmark": NO_BENCHMARK,
        "test_year": test_year,
        "rank": NO_INT if rank is None else rank,
        "top_n": top_n,
        "target_symbol_count": target_symbol_count,
        "train_start": train_window[0],
        "train_end": train_window[1],
        "test_start": test_window[0],
        "test_end": test_window[1],
        "annualized_return": annualized_return,
        "sharpe_ratio": sharpe_ratio,
        "lambda_fac": EQUAL_WEIGHT_PENALTY,
        "weights": weights_to_json(weights),
        "performance_attr": None,
    }


def benchmark_row(
    *,
    benchmark: str,
    test_year: int,
    test_window: tuple[dt.date, dt.date],
    annualized_return: float,
    sharpe_ratio: float,
) -> dict[str, Any]:
    """Build one result row for a benchmark and test year.

    Args:
        benchmark: Benchmark symbol.
        test_year: Calendar year that was tested.
        test_window: Start (inclusive) and end (exclusive) dates of the test period.
        annualized_return: Return over the test period as a fraction.
        sharpe_ratio: Annualized Sharpe ratio over the test period.

    Returns:
        Row keyed by `COLUMNS`, with sentinels in the strategy and integer columns.
    """
    return {
        "strategy": NO_STRATEGY,
        "benchmark": benchmark,
        "test_year": test_year,
        "rank": NO_INT,
        "top_n": NO_INT,
        "target_symbol_count": NO_INT,
        "train_start": None,
        "train_end": None,
        "test_start": test_window[0],
        "test_end": test_window[1],
        "annualized_return": annualized_return,
        "sharpe_ratio": sharpe_ratio,
        "lambda_fac": float(NO_INT),
        "weights": None,
        "performance_attr": None,
    }


def results_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a results frame with weighted rows first.

    Args:
        rows: Rows from `strategy_row` and `benchmark_row`.

    Returns:
        Frame with the columns in `COLUMNS` and a fresh integer index.
    """
    return _weights_first(pd.DataFrame(rows, columns=COLUMNS))


def _weights_first(results: pd.DataFrame) -> pd.DataFrame:
    """Order rows with weights first (stable).

    pyodbc's fast_executemany sizes string parameter buffers from the first row, so a
    NULL `weights` there makes it truncate the longer values of later rows.

    Args:
        results: Results frame with a `weights` column.

    Returns:
        Reordered frame with a fresh integer index.
    """
    order = np.argsort(results["weights"].isna().to_numpy(), kind="stable")
    return results.iloc[order].reset_index(drop=True)


def weights_to_json(weights: pd.Series) -> str:
    """Serialize weights to a JSON object in descending order.

    Args:
        weights: Portfolio weights indexed by symbol.

    Returns:
        JSON object mapping symbol to weight, largest weight first.
    """
    ordered = weights.sort_values(ascending=False)
    return json.dumps({str(symbol): float(weight) for symbol, weight in ordered.items()})


def parse_weights(weights_json: str | None) -> pd.Series:
    """Parse the JSON produced by `weights_to_json`.

    Args:
        weights_json: JSON object mapping symbol to weight. None or NaN means no weights.

    Returns:
        Weights indexed by symbol, or an empty Series when there are no weights.
    """
    if weights_json is None or pd.isna(weights_json):
        return pd.Series(dtype=float)
    return pd.Series(json.loads(weights_json), dtype=float)


def save_results(results: pd.DataFrame, engine: Engine | None = None) -> None:
    """Upsert result rows, keyed on the table's primary key so reruns are idempotent.

    The table is created if it does not exist.

    Args:
        results: Result rows, for example from `run_sweep`.
        engine: Database engine. None creates one with `get_sql_engine`.
    """
    table = BacktestResultsTable(engine or get_sql_engine(), create_if_missing=True)
    table.upsert(_weights_first(results))


def load_results(
    engine: Engine | None = None,
    *,
    start_year: int | None = None,
    end_year: int | None = None,
    filters: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Read stored results with sentinels turned back into NULLs.

    String filters (`strategy`, `benchmark`) are uppercased because the table stores them
    that way.

    Args:
        engine: Database engine. None creates one with `get_sql_engine`.
        start_year: First test year to include, inclusive. None means no lower bound.
        end_year: Last test year to include, inclusive. None means no upper bound.
        filters: Column name to required value, or to a collection of allowed values.

    Returns:
        Decoded results sorted by test year, benchmark, strategy and rank.
    """
    table = BacktestResultsTable(engine or get_sql_engine())
    normalized = {key: _upper(value) for key, value in (filters or {}).items()}
    raw = table.read_date_range(
        "test_start",
        dt.date(start_year, 1, 1) if start_year is not None else None,
        dt.date(end_year, 12, 31) if end_year is not None else None,
        filters=normalized or None,
    )
    return decode_results(raw)


def decode_results(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop audit columns, restore NULLs for sentinels and parse the date columns.

    Args:
        raw: Rows as read from the results table.

    Returns:
        Frame with the columns in `COLUMNS`, sorted by test year, benchmark, strategy and
        rank.
    """
    df = raw[COLUMNS].copy()
    for column in _DATE_COLUMNS:
        df[column] = pd.to_datetime(df[column])
    df["strategy"] = df["strategy"].where(df["strategy"] != NO_STRATEGY, None)
    df["benchmark"] = df["benchmark"].where(df["benchmark"] != NO_BENCHMARK, None)
    for column in _INT_COLUMNS:
        df[column] = df[column].where(df[column] != NO_INT).astype("Int64")
    df["lambda_fac"] = df["lambda_fac"].where(df["lambda_fac"] != NO_INT, None)
    return df.sort_values(["test_year", "benchmark", "strategy", "rank"], na_position="last")


def _upper(value: Any) -> Any:
    if isinstance(value, str):
        return value.upper()
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_upper(item) for item in value]
    return value
