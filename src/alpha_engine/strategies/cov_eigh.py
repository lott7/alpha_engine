"""Build portfolios from correlation eigenvectors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_engine.strategies.base import register, validate_returns


class CovEigh:
    """Eigenvectors of the correlation matrix, ranked by eigenvalue with rank 0 the largest."""

    name = "cov_eigh"
    uses_rank = True

    def fit(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Calculate the eigenvectors of the correlation matrix of the returns.

        Args:
            returns: Training returns with dates as rows and symbols as columns.

        Returns:
            Eigenvectors as columns ordered by descending eigenvalue, indexed by symbol.

        Raises:
            ValueError: If `returns` is empty or has NaN or infinite values.
        """
        validate_returns(returns)
        standardized = (returns - returns.mean()) / returns.std()
        eigenvalues, eigenvectors = np.linalg.eigh(standardized.cov().to_numpy())
        order = np.argsort(eigenvalues)[::-1]
        return pd.DataFrame(eigenvectors[:, order], index=returns.columns)

    def weights(self, model: pd.DataFrame, rank: int) -> pd.Series:
        """Normalize the eigenvector at the requested rank so it sums to 1.

        Args:
            model: Eigenvectors returned by `fit`.
            rank: Zero-based column of `model`, where 0 is the largest eigenvalue.

        Returns:
            Normalized loadings indexed by symbol.
        """
        loadings = model.iloc[:, rank]
        return pd.Series(loadings / loadings.sum(), index=loadings.index, dtype=float)


register(CovEigh())
