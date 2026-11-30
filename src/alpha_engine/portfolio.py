"""Select and optimize portfolio weights."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd
from cvxpy.atoms.affine.sum import Sum
from cvxpy.atoms.sum_squares import sum_squares

MAX_POSITION_WEIGHT = 0.10
# Pulls the optimized weights toward equal weighting.
EQUAL_WEIGHT_PENALTY = 0.0  # 5.0


def build_portfolio(
    raw_weights: pd.Series,
    top_n: int = 20,
    max_weight: float = MAX_POSITION_WEIGHT,
) -> pd.Series:
    """Keep the `top_n` largest raw weights and turn them into long-only capped weights."""
    if top_n <= 0:
        raise ValueError("top_n must be greater than 0")

    selected = raw_weights.sort_values(ascending=False).iloc[:top_n]
    if np.isclose(float(selected.sum()), 0.0):
        raise ValueError("selected weights sum to zero")

    weights = optimize_portfolio_weights(selected, max_weight=max_weight)
    weights.name = "port_wt"
    return weights


def optimize_portfolio_weights(
    target_weights: pd.Series,
    max_weight: float = MAX_POSITION_WEIGHT,
) -> pd.Series:
    """Project weights onto long-only capped weights while staying close to the target."""
    if target_weights.empty:
        raise ValueError("target_weights must not be empty")
    if max_weight <= 0 or max_weight > 1:
        raise ValueError("max_weight must be between 0 and 1")
    if len(target_weights) * max_weight < 1:
        raise ValueError("max_weight is infeasible for the number of selected positions")

    n = len(target_weights)
    weights = cp.Variable(n)
    objective = cp.Minimize(
        sum_squares(weights - target_weights.to_numpy(dtype=float))
        + EQUAL_WEIGHT_PENALTY * sum_squares(weights - 1.0 / n)
    )
    problem = cp.Problem(objective, [Sum(weights) == 1, weights <= max_weight, weights >= 0])
    problem.solve(  # type: ignore[no-untyped-call]
        solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_feas=1e-10, tol_gap_rel=1e-10
    )

    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise ValueError(f"weight optimization failed with status: {problem.status}")

    return pd.Series(
        np.asarray(weights.value, dtype=float).reshape(-1),
        index=target_weights.index,
        dtype=float,
    )
