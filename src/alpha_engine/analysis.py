"""Analyze stored backtest results."""

from __future__ import annotations

import pandas as pd

from alpha_engine.results import parse_weights


def split_results(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split loaded results into (strategy rows, benchmark rows)."""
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
    """Test year (rows) x rank (columns) table of `metric`."""
    rows = _for_strategy(strategy_rows, strategy)
    return rows.pivot_table(index="test_year", columns="rank", values=metric, aggfunc="first")


def best_rank_per_year(
    strategy_rows: pd.DataFrame,
    metric: str = "sharpe_ratio",
    strategy: str | None = None,
) -> pd.DataFrame:
    """For every strategy and test year, the row with the highest `metric`."""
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
    """Strategy rows with the benchmark's `metric` for the same year and the difference."""
    chosen = benchmark_rows.loc[
        benchmark_rows["benchmark"].str.upper() == benchmark.upper(), ["test_year", metric]
    ].rename(columns={metric: f"benchmark_{metric}"})
    merged = strategy_rows[["strategy", "test_year", "rank", metric]].merge(
        chosen, on="test_year", how="inner"
    )
    merged[f"excess_{metric}"] = merged[metric] - merged[f"benchmark_{metric}"]
    return merged


def weight_concentration(strategy_rows: pd.DataFrame) -> pd.DataFrame:
    """Position count, largest weight and Herfindahl index per stored strategy row."""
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
