from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
import pytest

PriceFactory = Callable[..., pd.DataFrame]


@pytest.fixture
def make_prices() -> PriceFactory:
    """Build a long price frame (symbol, date, close, adjusted_close, volume).

    `symbols` maps each symbol to its base daily volume. Prices follow a seeded
    random walk; volume cycles over ten days so the 90th percentile of dollar
    volume sits above the average (the universe filter keeps such symbols).
    """

    def _make(symbols: Mapping[str, float], start: str, end: str, seed: int = 0) -> pd.DataFrame:
        dates = pd.bdate_range(start, end)
        frames = []
        for offset, (symbol, base_volume) in enumerate(symbols.items()):
            rng = np.random.default_rng(seed + offset)
            close = 100 * np.cumprod(1 + rng.normal(0.0002, 0.003, len(dates)))
            frames.append(
                pd.DataFrame(
                    {
                        "symbol": symbol,
                        "date": dates,
                        "close": close,
                        "adjusted_close": close,
                        "volume": base_volume * (1 + 0.01 * (np.arange(len(dates)) % 10)),
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    return _make
