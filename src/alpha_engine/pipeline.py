"""Run and replay backtest sweeps."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine
from util.db import BacktestResultsTable, get_sql_engine

from alpha_engine.backtest import run_backtest
from alpha_engine.config import ETF_SYMBOLS, RunConfig, backtest_window, train_window
from alpha_engine.data import backtest_returns, load_prices, training_returns
from alpha_engine.metrics import annualized_return, sharpe_ratio
from alpha_engine.portfolio import build_portfolio
from alpha_engine.results import (
    benchmark_row,
    parse_weights,
    results_frame,
    strategy_row,
)
from alpha_engine.strategies import get_strategy

logger = logging.getLogger(__name__)


def run_sweep(
    config: RunConfig,
    engine: Engine | None = None,
    *,
    save: bool = False,
) -> pd.DataFrame:
    """Run every test year of `config` and return the result rows.

    With `save=True` each year's rows are upserted as soon as the year finishes,
    so an interrupted sweep keeps its completed years.
    """
    engine = engine or get_sql_engine()
    table = BacktestResultsTable(engine, create_if_missing=True) if save else None

    frames: list[pd.DataFrame] = []
    for test_year in config.test_years:
        logger.info("Running test year %s", test_year)
        year_rows = run_year(config, test_year, engine)
        if not year_rows.empty:
            frames.append(year_rows)
            if table is not None:
                table.upsert(year_rows)

    if not frames:
        return results_frame([])
    return pd.concat(frames, ignore_index=True)


def run_year(config: RunConfig, test_year: int, engine: Engine) -> pd.DataFrame:
    """Benchmark rows plus one row per strategy and rank for one test year.

    A failure is logged and skips only the part it belongs to (the whole year
    when loading fails, one strategy or rank otherwise).
    """
    train = train_window(test_year)
    test = backtest_window(test_year)

    try:
        train_returns = training_returns(
            load_prices(*train, engine),
            config.target_symbol_count,
            exclude_symbols=config.benchmarks,
        )
        test_returns = backtest_returns(
            load_prices(*test, engine),
            list(train_returns.columns),
            config.benchmarks,
        )
    except Exception:
        logger.exception("Year %s skipped: could not load data", test_year)
        return results_frame([])

    rows: list[dict[str, Any]] = []
    for benchmark in config.benchmarks:
        cumulative = (1 + test_returns[benchmark]).cumprod()
        rows.append(
            benchmark_row(
                benchmark=benchmark,
                test_year=test_year,
                test_window=test,
                annualized_return=annualized_return(cumulative, config.periods_per_year),
                sharpe_ratio=sharpe_ratio(cumulative, config.sharpe_periods_per_year),
            )
        )

    for strategy_name in config.strategies:
        strategy = get_strategy(strategy_name)
        try:
            model = strategy.fit(train_returns)
        except Exception:
            logger.exception("Year %s, strategy %s skipped: fit failed", test_year, strategy_name)
            continue

        for rank in config.ranks if strategy.uses_rank else (None,):
            try:
                weights = build_portfolio(
                    strategy.weights(model, 0 if rank is None else rank),
                    top_n=config.top_n,
                )
                cumulative = run_backtest(weights, test_returns, config.benchmarks)["strategy"]
                rows.append(
                    strategy_row(
                        strategy=strategy_name,
                        test_year=test_year,
                        rank=rank,
                        top_n=config.top_n,
                        target_symbol_count=config.target_symbol_count,
                        train_window=train,
                        test_window=test,
                        annualized_return=annualized_return(cumulative, config.periods_per_year),
                        sharpe_ratio=sharpe_ratio(cumulative, config.sharpe_periods_per_year),
                        weights=weights,
                    )
                )
            except Exception:
                logger.exception(
                    "Year %s, strategy %s, rank %s skipped", test_year, strategy_name, rank
                )

    return results_frame(rows)


def replay_run(
    result_row: pd.Series,
    engine: Engine | None = None,
    benchmarks: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Recompute the cumulative-return curves of a stored strategy row.

    Loads the row's test window and applies its stored weights; used for plotting.
    """
    engine = engine or get_sql_engine()
    weights = parse_weights(result_row["weights"])
    if weights.empty:
        raise ValueError("Row has no weights; pick a strategy row, not a benchmark row")

    active_benchmarks = benchmarks or ETF_SYMBOLS
    prices = load_prices(
        pd.Timestamp(result_row["test_start"]).date(),
        pd.Timestamp(result_row["test_end"]).date(),
        engine,
    )
    returns = backtest_returns(prices, list(weights.index), active_benchmarks)
    return run_backtest(weights, returns, active_benchmarks)
