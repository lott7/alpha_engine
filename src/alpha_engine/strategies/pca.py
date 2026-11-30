"""Score portfolio constituents with principal components."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA  # pyright: ignore[reportMissingTypeStubs]
from sklearn.preprocessing import StandardScaler

from alpha_engine.strategies.base import register, validate_returns

# Components are kept up to and including the first one explaining less than this.
MIN_COMPONENT_VARIANCE = 0.01


class PcaScores:
    """Stock importance across the leading principal components.

    The score is the norm of a stock's loadings over the kept components, so it is
    always non-negative. It does not depend on rank, so the pipeline runs it once.
    """

    name = "pca"
    uses_rank = False

    def fit(self, returns: pd.DataFrame) -> pd.Series:
        """Calculate constituent scores from training returns.

        Args:
            returns: Training returns with dates as rows and symbols as columns.

        Returns:
            Scores indexed by symbol.

        Raises:
            ValueError: If `returns` is empty or has NaN or infinite values.
        """
        validate_returns(returns)
        pca = PCA().fit(StandardScaler().fit_transform(returns))

        small = np.flatnonzero(pca.explained_variance_ratio_ < MIN_COMPONENT_VARIANCE)
        n_components = int(small[0]) + 1 if small.size else len(pca.explained_variance_ratio_)

        loadings = pca.components_[:n_components]
        return pd.Series(np.sqrt(np.sum(loadings**2, axis=0)), index=returns.columns, dtype=float)

    def weights(self, model: pd.Series, rank: int) -> pd.Series:
        """Return the rank-independent constituent scores.

        Args:
            model: Scores returned by `fit`.
            rank: Ignored, because the scores do not depend on rank.

        Returns:
            The scores in `model`.
        """
        return model


register(PcaScores())
