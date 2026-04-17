"""Load daily candles from Project 1 PostgreSQL into pandas."""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
from sqlalchemy import create_engine, text

from src.config import CONFIG, get_database_url

logger = logging.getLogger(__name__)


def load_candles(
    tickers: list[str] | tuple[str, ...] | None = None,
    start_date: date | None = None,
) -> pd.DataFrame:
    """Load OHLCV candles for given tickers from DB, sorted by (secid, trade_date).

    Returned columns:
        secid, trade_date (datetime64), open, high, low, close, volume, value
    """
    tickers = tuple(tickers) if tickers is not None else CONFIG.tickers
    start_date = start_date if start_date is not None else CONFIG.data_start

    engine = create_engine(get_database_url())
    query = text(
        """
        SELECT secid, trade_date, open, high, low, close, volume, value
        FROM daily_candles
        WHERE secid = ANY(:tickers)
          AND trade_date >= :start_date
        ORDER BY secid, trade_date
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"tickers": list(tickers), "start_date": start_date})

    numeric_cols = ["open", "high", "low", "close", "volume", "value"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    logger.info("Loaded %d rows for %d tickers", len(df), df["secid"].nunique())
    return df
