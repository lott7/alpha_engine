"""Load equity prices from the database."""

from __future__ import annotations

import datetime as dt

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine


def load_prices(start_date: dt.date, end_date: dt.date, engine: Engine) -> pd.DataFrame:
    """Load daily prices with `start_date <= date < end_date` as a long frame."""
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
