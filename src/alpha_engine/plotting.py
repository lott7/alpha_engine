"""Plot backtest results and portfolio weights."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from sklearn.decomposition import PCA  # pyright: ignore[reportMissingTypeStubs]
from sklearn.preprocessing import StandardScaler


def _axes(ax: Axes | None, figsize: tuple[float, float] = (12, 7)) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def plot_cumulative(
    cumulative: pd.DataFrame,
    *,
    title: str = "Strategy vs. Benchmark Returns",
    ax: Axes | None = None,
) -> Axes:
    """Plot cumulative growth of the strategy and benchmarks.

    Args:
        cumulative: Cumulative growth indexed by date, one column per series, as returned
            by `run_backtest`.
        title: Axes title.
        ax: Axes to draw on. None creates a new figure.

    Returns:
        The axes drawn on.
    """
    ax = _axes(ax)
    for column in cumulative.columns:
        ax.plot(cumulative.index, cumulative[column], label=column)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45)
    return ax


def plot_heatmap(
    table: pd.DataFrame,
    *,
    title: str = "",
    ax: Axes | None = None,
) -> Axes:
    """Plot a heatmap of a year by rank table.

    Args:
        table: Table such as the output of `analysis.pivot_metric`, with test years as
            rows and ranks as columns.
        title: Axes title.
        ax: Axes to draw on. None creates a new figure.

    Returns:
        The axes drawn on.
    """
    ax = _axes(ax)
    image = ax.imshow(table.to_numpy(dtype=float), aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(table.columns)), [str(c) for c in table.columns])
    ax.set_yticks(range(len(table.index)), [str(i) for i in table.index])
    ax.set_xlabel(str(table.columns.name or "rank"))
    ax.set_ylabel(str(table.index.name or "test_year"))
    ax.set_title(title)
    ax.figure.colorbar(image, ax=ax)
    return ax


def plot_metric_by_rank(
    strategy_rows: pd.DataFrame,
    metric: str = "annualized_return",
    *,
    ax: Axes | None = None,
) -> Axes:
    """Plot one line per test year showing `metric` against rank.

    Args:
        strategy_rows: Strategy rows with `test_year` and `rank` columns.
        metric: Name of the column to plot.
        ax: Axes to draw on. None creates a new figure.

    Returns:
        The axes drawn on.
    """
    ax = _axes(ax)
    for year, rows in strategy_rows.groupby("test_year"):
        rows = rows.sort_values("rank")
        ax.plot(rows["rank"].astype(float), rows[metric].astype(float), marker="o", label=str(year))
    ax.set_xlabel("rank")
    ax.set_ylabel(metric)
    ax.legend(title="test_year")
    ax.grid(True, alpha=0.3)
    return ax


def plot_yearly_series(
    series: pd.Series,
    *,
    title: str = "",
    ax: Axes | None = None,
) -> Axes:
    """Plot a bar chart of a series indexed by test year.

    Args:
        series: Values indexed by test year, for example excess return over a benchmark.
        title: Axes title.
        ax: Axes to draw on. None creates a new figure.

    Returns:
        The axes drawn on.
    """
    ax = _axes(ax)
    ax.bar([str(i) for i in series.index], series.to_numpy(dtype=float))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y", alpha=0.3)
    return ax


def plot_top_weights(weights: pd.Series, n: int = 20, *, ax: Axes | None = None) -> Axes:
    """Plot a horizontal bar chart of the largest portfolio weights.

    Args:
        weights: Portfolio weights indexed by symbol.
        n: Number of largest weights to show.
        ax: Axes to draw on. None creates a new figure.

    Returns:
        The axes drawn on.
    """
    ax = _axes(ax, figsize=(8, 6))
    top = weights.sort_values(ascending=False).iloc[:n].iloc[::-1]
    ax.barh([str(symbol) for symbol in top.index], top.to_numpy(dtype=float))
    ax.set_xlabel("weight")
    return ax


def plot_pca_scree(returns: pd.DataFrame, *, ax: Axes | None = None) -> Axes:
    """Plot cumulative explained variance of the standardized returns.

    This is a diagnostic with reference lines at 70% and 90%.

    Args:
        returns: Daily returns with dates as rows and symbols as columns.
        ax: Axes to draw on. None creates a new figure.

    Returns:
        The axes drawn on.
    """
    ax = _axes(ax, figsize=(8, 5))
    pca = PCA().fit(StandardScaler().fit_transform(returns))
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    ax.plot(range(1, len(cumulative) + 1), cumulative)
    ax.axhline(0.70, color="red", linestyle="--", label="70%")
    ax.axhline(0.90, color="orange", linestyle="--", label="90%")
    ax.set_xlabel("Number of PCs")
    ax.set_ylabel("Cumulative explained variance")
    ax.legend()
    return ax
