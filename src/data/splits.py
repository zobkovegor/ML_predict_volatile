"""Time-series splits: train/val/test and expanding-window CV."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.config import CONFIG


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def chronological_split(
    df: pd.DataFrame,
    train_end: date | None = None,
    val_end: date | None = None,
    date_col: str = "trade_date",
) -> TimeSplit:
    """Split by trade_date into train / val / test.

    - train: trade_date <= train_end
    - val:   train_end < trade_date <= val_end
    - test:  trade_date > val_end
    """
    train_end = train_end if train_end is not None else CONFIG.train_end
    val_end = val_end if val_end is not None else CONFIG.val_end
    if train_end >= val_end:
        raise ValueError("train_end must be < val_end")

    dates = pd.to_datetime(df[date_col])
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    train = df.loc[dates <= train_end_ts].copy()
    val = df.loc[(dates > train_end_ts) & (dates <= val_end_ts)].copy()
    test = df.loc[dates > val_end_ts].copy()
    return TimeSplit(train=train, val=val, test=test)


def expanding_window_folds(
    df: pd.DataFrame,
    n_folds: int = 3,
    val_months: int = 6,
    date_col: str = "trade_date",
    min_train_years: float = 3.0,
) -> Iterator[tuple[pd.Index, pd.Index]]:
    """Yield (train_idx, val_idx) pairs for expanding-window CV.

    Each fold uses all dates up to a cutoff for training, then `val_months`
    of subsequent dates for validation. Folds advance by `val_months`.
    """
    dates = pd.to_datetime(df[date_col]).sort_values()
    start = dates.min()
    end = dates.max()
    min_train_end = start + pd.DateOffset(years=int(min_train_years * 12) // 12,
                                          months=int((min_train_years * 12) % 12))

    last_val_end = end
    cutoffs: list[pd.Timestamp] = []
    for k in range(n_folds, 0, -1):
        val_end = last_val_end - pd.DateOffset(months=val_months * (n_folds - k))
        val_start = val_end - pd.DateOffset(months=val_months)
        if val_start <= min_train_end:
            continue
        cutoffs.append(val_start)
    cutoffs = sorted(cutoffs)

    df_dates = pd.to_datetime(df[date_col])
    for cutoff in cutoffs:
        val_end = cutoff + pd.DateOffset(months=val_months)
        train_idx = df.index[df_dates <= cutoff]
        val_idx = df.index[(df_dates > cutoff) & (df_dates <= val_end)]
        if len(train_idx) == 0 or len(val_idx) == 0:
            continue
        yield train_idx, val_idx
