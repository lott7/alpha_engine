from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from alpha_engine.plotting import (
    plot_cumulative,
    plot_heatmap,
    plot_metric_by_rank,
    plot_pca_scree,
    plot_top_weights,
    plot_yearly_series,
)


@pytest.fixture(autouse=True)
def _close_figures() -> None:
    yield
    plt.close("all")


def test_plot_cumulative_draws_one_line_per_column() -> None:
    index = pd.bdate_range("2025-01-01", periods=5)
    cumulative = pd.DataFrame(
        {"strategy": np.linspace(1, 1.2, 5), "SPY": np.linspace(1, 1.1, 5)}, index=index
    )

    ax = plot_cumulative(cumulative, title="Run")

    assert isinstance(ax, Axes)
    assert len(ax.lines) == 2
    assert ax.get_title() == "Run"


def test_plot_heatmap_labels_axes_from_the_table() -> None:
    table = pd.DataFrame(
        [[0.1, 0.2], [0.3, 0.4]],
        index=pd.Index([2024, 2025], name="test_year"),
        columns=pd.Index([0, 1], name="rank"),
    )
    ax = plot_heatmap(table, title="Return")
    assert ax.get_xlabel() == "rank"
    assert ax.get_ylabel() == "test_year"
    assert [t.get_text() for t in ax.get_yticklabels()] == ["2024", "2025"]


def test_plot_metric_by_rank_draws_one_line_per_year() -> None:
    rows = pd.DataFrame(
        {
            "test_year": [2024, 2024, 2025, 2025],
            "rank": pd.array([0, 1, 0, 1], dtype="Int64"),
            "sharpe_ratio": [1.0, 0.5, 0.2, 0.9],
        }
    )
    ax = plot_metric_by_rank(rows, "sharpe_ratio")
    assert len(ax.lines) == 2


def test_plot_yearly_series_and_top_weights() -> None:
    bars = plot_yearly_series(pd.Series([0.1, -0.05], index=[2024, 2025]), title="Excess")
    assert len(bars.patches) == 2

    weights = pd.Series({f"S{i}": 1 / 30 for i in range(30)})
    ax = plot_top_weights(weights, n=10)
    assert len(ax.patches) == 10


def test_plot_pca_scree_reaches_full_variance() -> None:
    returns = pd.DataFrame(np.random.default_rng(0).normal(size=(50, 4)))
    ax = plot_pca_scree(returns)
    assert ax.lines[0].get_ydata()[-1] == pytest.approx(1.0)
