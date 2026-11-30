"""Define the strategy protocol and registry."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pandas as pd


class Strategy(Protocol):
    """Fit once per training window, then produce weights for each rank.

    Strategies with `uses_rank=False` produce the same weights for every rank, so the
    pipeline runs them once.

    Attributes:
        name: Registry name of the strategy.
        uses_rank: Whether the weights depend on the rank.
    """

    name: str
    uses_rank: bool

    def fit(self, returns: pd.DataFrame) -> Any:
        """Fit a model to training returns.

        Args:
            returns: Daily returns with dates as rows and symbols as columns.

        Returns:
            The fitted model, passed back to `weights`.
        """
        ...

    def weights(self, model: Any, rank: int) -> pd.Series:
        """Calculate weights for a fitted model and rank.

        Args:
            model: Model returned by `fit`.
            rank: Rank to calculate weights for. Ignored if `uses_rank` is False.

        Returns:
            Raw weights indexed by symbol.
        """
        ...


_REGISTRY: dict[str, Strategy] = {}


def register(strategy: Strategy) -> Strategy:
    """Register a strategy under its name, replacing any earlier one with that name.

    Args:
        strategy: Strategy to register.

    Returns:
        The same strategy.
    """
    _REGISTRY[strategy.name] = strategy
    return strategy


def get_strategy(name: str) -> Strategy:
    """Look up a registered strategy.

    Args:
        name: Registry name of the strategy.

    Returns:
        The registered strategy.

    Raises:
        KeyError: If no strategy is registered under `name`.
    """
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"Unknown strategy {name!r}; available: {sorted(_REGISTRY)}") from None


def available_strategies() -> list[str]:
    """List registered strategy names.

    Returns:
        Registered names in alphabetical order.
    """
    return sorted(_REGISTRY)


def validate_returns(returns: pd.DataFrame) -> None:
    """Reject empty or non-finite training returns.

    Args:
        returns: Daily returns with dates as rows and symbols as columns.

    Raises:
        ValueError: If `returns` is empty, has no symbol columns, or contains NaN or
            infinite values.
    """
    if returns.empty:
        raise ValueError("returns must not be empty")
    if returns.shape[1] == 0:
        raise ValueError("returns must contain at least one symbol column")
    if returns.isna().any().any():
        raise ValueError("returns must not contain NaN values")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("returns must contain only finite values")
