"""Build portfolios from correlation eigenvectors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_engine.strategies.base import register, validate_returns


class CovEigh:
    """Eigenvectors of the correlation matrix, ranked by eigenvalue (rank 0 = largest)."""

    name = "cov_eigh"
    uses_rank = True

    def fit(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Return the eigenvectors as columns ordered by descending eigenvalue."""
        validate_returns(returns)
        standardized = (returns - returns.mean()) / returns.std()
        eigenvalues, eigenvectors = np.linalg.eigh(standardized.cov().to_numpy())
        order = np.argsort(eigenvalues)[::-1]
        return pd.DataFrame(eigenvectors[:, order], index=returns.columns)

    def weights(self, model: pd.DataFrame, rank: int) -> pd.Series:
        """Normalize the eigenvector at the requested rank."""
        loadings = model.iloc[:, rank]
        return pd.Series(loadings / loadings.sum(), index=loadings.index, dtype=float)


register(CovEigh())
