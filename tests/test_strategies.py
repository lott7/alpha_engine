from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_engine.portfolio import build_portfolio, optimize_portfolio_weights
from alpha_engine.strategies import (
    CovEigh,
    PcaScores,
    available_strategies,
    get_strategy,
)


@pytest.fixture
def returns() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(60, 4)), columns=list("ABCD"))


def test_registry_contains_the_ported_strategies() -> None:
    assert available_strategies() == ["cov_eigh", "pca"]
    assert isinstance(get_strategy("cov_eigh"), CovEigh)
    assert isinstance(get_strategy("pca"), PcaScores)


def test_unknown_strategy_lists_the_available_ones() -> None:
    with pytest.raises(KeyError, match="cov_eigh"):
        get_strategy("nope")


def test_cov_eigh_weights_are_normalized_eigenvector_loadings(returns: pd.DataFrame) -> None:
    strategy = CovEigh()
    model = strategy.fit(returns)

    standardized = (returns - returns.mean()) / returns.std()
    eigenvalues, eigenvectors = np.linalg.eigh(standardized.cov().to_numpy())
    order = np.argsort(eigenvalues)[::-1]

    for rank in range(4):
        expected = eigenvectors[:, order[rank]] / eigenvectors[:, order[rank]].sum()
        weights = strategy.weights(model, rank)
        assert list(weights.index) == list("ABCD")
        assert weights.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(weights.to_numpy(), expected)


def test_cov_eigh_is_fitted_once_and_ranks_select_columns(returns: pd.DataFrame) -> None:
    strategy = CovEigh()
    model = strategy.fit(returns)
    assert strategy.uses_rank
    assert not strategy.weights(model, 0).equals(strategy.weights(model, 1))


@pytest.mark.parametrize("strategy", [CovEigh(), PcaScores()])
def test_strategies_reject_invalid_returns(strategy: CovEigh | PcaScores) -> None:
    with pytest.raises(ValueError, match="empty"):
        strategy.fit(pd.DataFrame())
    with pytest.raises(ValueError, match="NaN"):
        strategy.fit(pd.DataFrame({"A": [0.1, np.nan, 0.2]}))
    with pytest.raises(ValueError, match="finite"):
        strategy.fit(pd.DataFrame({"A": [0.1, np.inf, 0.2]}))


def test_pca_scores_are_non_negative_and_independent_of_rank(returns: pd.DataFrame) -> None:
    strategy = PcaScores()
    model = strategy.fit(returns)

    assert not strategy.uses_rank
    assert list(model.index) == list("ABCD")
    assert (model >= 0).all()
    assert strategy.weights(model, 0) is strategy.weights(model, 7)


def test_build_portfolio_keeps_top_n_with_capped_long_only_weights() -> None:
    raw = pd.Series({f"S{i}": float(30 - i) for i in range(30)})

    weights = build_portfolio(raw, top_n=12)

    assert list(weights.index) == [f"S{i}" for i in range(12)]
    assert weights.sum() == pytest.approx(1.0)
    assert (weights >= -1e-6).all()  # solver tolerance
    assert (weights <= 0.10 + 1e-6).all()


def test_build_portfolio_caps_an_overweight_position() -> None:
    raw = pd.Series([100.0] + [1.0] * 14, index=[f"S{i}" for i in range(15)])
    weights = build_portfolio(raw, top_n=15)
    assert weights["S0"] == pytest.approx(0.10, abs=1e-6)


def test_build_portfolio_rejects_bad_inputs() -> None:
    raw = pd.Series({"A": 1.0, "B": 2.0, "C": 3.0})
    with pytest.raises(ValueError, match="top_n"):
        build_portfolio(raw, top_n=0)
    with pytest.raises(ValueError, match="infeasible"):
        build_portfolio(raw, top_n=3)  # three positions cannot reach 100% under a 10% cap
    with pytest.raises(ValueError, match="sum to zero"):
        build_portfolio(pd.Series([1.0, -1.0]), top_n=2)


def test_optimize_portfolio_weights_validates_arguments() -> None:
    with pytest.raises(ValueError, match="empty"):
        optimize_portfolio_weights(pd.Series(dtype=float))
    with pytest.raises(ValueError, match="between 0 and 1"):
        optimize_portfolio_weights(pd.Series([1.0]), max_weight=1.5)
