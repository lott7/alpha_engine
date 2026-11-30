"""Load equity prices from the database."""

from __future__ import annotations

import datetime as dt

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine


def load_prices(start_date: dt.date, end_date: dt.date, engine: Engine) -> pd.DataFrame:
    """Load daily prices for a half-open date range.

    Args:
        start_date: First date to include.
        end_date: First date to exclude.
        engine: Database engine.

    Returns:
        Long frame with `symbol`, `date`, `close`, `adjusted_close` and `volume` columns,
        ordered by symbol and date.
    """
    query = text(
        """
        SELECT symbol, date, [close], adjusted_close, volume
        FROM dbo.us_equities
        WHERE date >= :start_date
            AND date <  :end_date
        ORDER BY symbol, date;
        """
    )
    with engine.connect() as conn:
        return pd.read_sql(
            query,
            conn,
            parse_dates=["date"],
            params={"start_date": start_date, "end_date": end_date},
        )
