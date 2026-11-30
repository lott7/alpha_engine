"""Define the strategy protocol and registry."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pandas as pd


class Strategy(Protocol):
    """A strategy is fitted once per training window, then asked for weights per rank.

    `uses_rank=False` strategies produce the same weights for every rank, so the
    pipeline runs them once.
    """

    name: str
    uses_rank: bool

    def fit(self, returns: pd.DataFrame) -> Any:
        """Fit a model to training returns."""
        ...

    def weights(self, model: Any, rank: int) -> pd.Series:
        """Calculate weights for a fitted model and rank."""
        ...


_REGISTRY: dict[str, Strategy] = {}


def register(strategy: Strategy) -> Strategy:
    """Register a strategy by name."""
    _REGISTRY[strategy.name] = strategy
    return strategy


def get_strategy(name: str) -> Strategy:
    """Look up a registered strategy."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"Unknown strategy {name!r}; available: {sorted(_REGISTRY)}") from None


def available_strategies() -> list[str]:
    """List registered strategy names."""
    return sorted(_REGISTRY)


def validate_returns(returns: pd.DataFrame) -> None:
    """Reject empty or non-finite training returns."""
    if returns.empty:
        raise ValueError("returns must not be empty")
    if returns.shape[1] == 0:
        raise ValueError("returns must contain at least one symbol column")
    if returns.isna().any().any():
        raise ValueError("returns must not contain NaN values")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("returns must contain only finite values")
