"""Backtest pipeline for eigen-portfolio strategies on EOD equity data.

Flow: `run_sweep(RunConfig(...))` -> result rows -> `save_results` (util table)
-> `load_results` -> `analysis` / `plotting`.
"""

from alpha_engine.config import ETF_SYMBOLS, RunConfig, backtest_window, train_window
from alpha_engine.pipeline import replay_run, run_sweep
from alpha_engine.results import load_results, save_results

__all__ = [
    "ETF_SYMBOLS",
    "RunConfig",
    "backtest_window",
    "load_results",
    "replay_run",
    "run_sweep",
    "save_results",
    "train_window",
]
