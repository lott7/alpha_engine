# alpha_engine

Backtest pipeline for eigen-portfolio strategies on EOD equity data (populated by `eodhd_client`). Each sweep trains on one year of data, backtests on the following calendar year against ETF benchmarks, and stores the results in the `backtest_results` table (defined in `util`).

Package management is handled by [uv](https://github.com/astral-sh/uv) (Astral). The project uses a shared virtual environment at `%USERPROFILE%\.venvs\py313`, not a per-project venv, with `util` installed editable:

```
source ~/.venvs/py313/Scripts/activate
```

## Flow

```
RunConfig
  -> train_window / backtest_window per test year
  -> data.load_prices (SQL) -> pivot + clean -> select_symbols -> training returns
  -> benchmark rows (one per ETF and year)
  -> for each strategy: fit once, then per rank:
       weights -> portfolio.build_portfolio (top_n, capped) -> backtest -> metrics -> result row
  -> results.save_results (util BacktestResultsTable)
  -> results.load_results -> analysis / plotting
```

`pipeline.run_sweep` is the only orchestrator. A failure while loading a year skips that year, and a failing strategy or rank skips only itself; both are logged and produce no row.

## Package layout

- `config.py`: `RunConfig` (years, ranks, `top_n`, symbol count, benchmarks, strategies, annualization) and the train/test windows.
- `data/`: `loader.py` (`load_prices`), `panel.py` (pivot, clean, returns), `universe.py` (`select_symbols`, `training_returns`).
- `strategies/`: `Strategy` protocol and registry; `cov_eigh` (correlation-matrix eigenvectors, rank selects the eigenvector) and `pca` (loading scores, rank-independent so it runs once per year). Add a strategy by implementing `fit` / `weights` and calling `register`.
- `portfolio.py`: top-`n` selection and the long-only capped weight optimizer (10% cap).
- `backtest.py`, `metrics.py`: cumulative returns, `annualized_return`, `sharpe_ratio`.
- `pipeline.py`: `run_sweep`, `run_year`, `replay_run` (recompute a stored run's cumulative curve from its weights).
- `results.py`: result rows, `save_results`, `load_results`, `parse_weights`.
- `analysis.py`: year x rank pivots, best rank per year, excess over a benchmark, weight concentration.
- `plotting.py`: matplotlib plots (they return axes; call `plt.show()` yourself).
- `maintenance/archive.py`: `archive_us_equities_tickers(...)` moves all `dbo.us_equities` rows for a ticker subset into `dbo.us_equities_archived` and marks `dbo.us_tickers.archived = 1` in one transaction.
- `notebooks/`: `backtest.ipynb` (run a sweep), `analysis.ipynb` (read and plot). `v0_*.ipynb` are copies of the notebooks from before the rebuild; they use the old modules.

## Results table

One row per strategy run and one row per benchmark and test year. Primary key columns cannot be NULL, so key columns that do not apply hold sentinels (`-` for text, `-1` for numbers); `load_results` turns them back into NULLs. `strategy` and `benchmark` are stored uppercase.

| | strategy row | benchmark row |
|---|---|---|
| `strategy` | e.g. `COV_EIGH` | NULL |
| `benchmark` | NULL | e.g. `SPY` |
| `rank`, `top_n`, `target_symbol_count` | values (`rank` is NULL for rank-independent strategies) | NULL |
| `train_start`, `train_end` | training window | NULL |
| `lambda_fac` | equal-weight penalty used by the optimizer | NULL |
| `weights` | JSON `{ticker: weight}` | NULL |
| `performance_attr` | NULL | NULL |

`annualized_return` is the plain window return when `RunConfig.periods_per_year` is `None` (each test window is one year already); set a number to compound it to a yearly rate.

## Example

```python
from alpha_engine import RunConfig, load_results, run_sweep, save_results
from alpha_engine.analysis import pivot_metric, split_results

results = run_sweep(RunConfig(test_years=range(2020, 2026), ranks=range(10)))
save_results(results)

strategies, benchmarks = split_results(load_results())
pivot_metric(strategies, "sharpe_ratio")
```
