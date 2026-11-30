"""Analyze stored backtest results."""

from __future__ import annotations

import pandas as pd

from alpha_engine.results import parse_weights


def split_results(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split loaded results into strategy rows and benchmark rows.

    Args:
        results: Loaded results table. Benchmark rows have a non-null `benchmark` column.

    Returns:
        A copy of the strategy rows and a copy of the benchmark rows, in that order.
    """
    is_benchmark = results["benchmark"].notna()
    return results.loc[~is_benchmark].copy(), results.loc[is_benchmark].copy()


def _for_strategy(strategy_rows: pd.DataFrame, strategy: str | None) -> pd.DataFrame:
    if strategy is None:
        return strategy_rows
    return strategy_rows.loc[strategy_rows["strategy"].str.upper() == strategy.upper()]


def pivot_metric(
    strategy_rows: pd.DataFrame,
    metric: str = "annualized_return",
    strategy: str | None = None,
) -> pd.DataFrame:
    """Pivot `metric` into a table with test years as rows and ranks as columns.

    Args:
        strategy_rows: Strategy rows from `split_results`.
        metric: Name of the column to pivot.
        strategy: Strategy name to keep, matched case-insensitively. None keeps all rows.

    Returns:
        Table indexed by test year with one column per rank.
    """
    rows = _for_strategy(strategy_rows, strategy)
    return rows.pivot_table(index="test_year", columns="rank", values=metric, aggfunc="first")


def best_rank_per_year(
    strategy_rows: pd.DataFrame,
    metric: str = "sharpe_ratio",
    strategy: str | None = None,
) -> pd.DataFrame:
    """Select the rank with the highest `metric` for every strategy and test year.

    Args:
        strategy_rows: Strategy rows from `split_results`.
        metric: Name of the column to maximize. Rows where it is missing are ignored.
        strategy: Strategy name to keep, matched case-insensitively. None keeps all rows.

    Returns:
        One row per strategy and test year with the columns `strategy`, `test_year`,
        `rank` and `metric`.
    """
    rows = _for_strategy(strategy_rows, strategy).dropna(subset=[metric])
    best = rows.groupby(["strategy", "test_year"])[metric].idxmax()
    return rows.loc[best.to_numpy(), ["strategy", "test_year", "rank", metric]].reset_index(
        drop=True
    )


def excess_vs_benchmark(
    strategy_rows: pd.DataFrame,
    benchmark_rows: pd.DataFrame,
    benchmark: str,
    metric: str = "annualized_return",
) -> pd.DataFrame:
    """Compare strategy rows with a benchmark's `metric` for the same test year.

    Args:
        strategy_rows: Strategy rows from `split_results`.
        benchmark_rows: Benchmark rows from `split_results`.
        benchmark: Benchmark symbol to compare against, matched case-insensitively.
        metric: Name of the column to compare.

    Returns:
        Strategy rows that have a benchmark row in the same year, with the added columns
        `benchmark_<metric>` and `excess_<metric>` (strategy minus benchmark).
    """
    chosen = benchmark_rows.loc[
        benchmark_rows["benchmark"].str.upper() == benchmark.upper(), ["test_year", metric]
    ].rename(columns={metric: f"benchmark_{metric}"})
    merged = strategy_rows[["strategy", "test_year", "rank", metric]].merge(
        chosen, on="test_year", how="inner"
    )
    merged[f"excess_{metric}"] = merged[metric] - merged[f"benchmark_{metric}"]
    return merged


def weight_concentration(strategy_rows: pd.DataFrame) -> pd.DataFrame:
    """Measure position count, largest weight and Herfindahl index per strategy row.

    Args:
        strategy_rows: Strategy rows from `split_results`, including the `weights` column.

    Returns:
        One row per input row with `strategy`, `test_year`, `rank`, `n_positions`,
        `max_weight` and `hhi`. The weight statistics are NaN when a row has no positions.
    """
    records = []
    for _, row in strategy_rows.iterrows():
        weights = parse_weights(row["weights"])
        records.append(
            {
                "strategy": row["strategy"],
                "test_year": row["test_year"],
                "rank": row["rank"],
                "n_positions": len(weights),
                "max_weight": float(weights.max()) if len(weights) else float("nan"),
                "hhi": float((weights**2).sum()) if len(weights) else float("nan"),
            }
        )
    return pd.DataFrame(
        records,
        columns=["strategy", "test_year", "rank", "n_positions", "max_weight", "hhi"],
    )
