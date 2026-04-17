"""Tests for time-series splits: no overlap, chronology, expanding window correctness."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.data.splits import chronological_split, expanding_window_folds


def _mk_df() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", "2025-12-31", freq="B")
    return pd.DataFrame(
        {"trade_date": dates, "secid": ["X"] * len(dates), "x": np.arange(len(dates))}
    )


def test_chronological_split_respects_boundaries() -> None:
    df = _mk_df()
    split = chronological_split(df, train_end=date(2023, 12, 31), val_end=date(2024, 12, 31))
    assert split.train["trade_date"].max() <= pd.Timestamp("2023-12-31")
    assert split.val["trade_date"].min() > pd.Timestamp("2023-12-31")
    assert split.val["trade_date"].max() <= pd.Timestamp("2024-12-31")
    assert split.test["trade_date"].min() > pd.Timestamp("2024-12-31")
    assert len(split.train) + len(split.val) + len(split.test) == len(df)


def test_chronological_split_no_overlap() -> None:
    df = _mk_df()
    split = chronological_split(df, train_end=date(2023, 12, 31), val_end=date(2024, 12, 31))
    # No date shared across any pair.
    train_d = set(split.train["trade_date"].astype(str))
    val_d = set(split.val["trade_date"].astype(str))
    test_d = set(split.test["trade_date"].astype(str))
    assert not (train_d & val_d)
    assert not (val_d & test_d)
    assert not (train_d & test_d)


def test_expanding_window_folds_monotonic() -> None:
    df = _mk_df()
    folds = list(expanding_window_folds(df, n_folds=3, val_months=6))
    assert len(folds) >= 1
    prev_train_end = pd.Timestamp("1900-01-01")
    for train_idx, val_idx in folds:
        assert len(train_idx) > 0 and len(val_idx) > 0
        train_max = df.loc[train_idx, "trade_date"].max()
        val_min = df.loc[val_idx, "trade_date"].min()
        val_max = df.loc[val_idx, "trade_date"].max()
        # Train precedes val; train grows monotonically.
        assert train_max < val_min
        assert train_max >= prev_train_end
        prev_train_end = train_max
        # Val length bounded by val_months.
        assert (val_max - val_min).days <= 6 * 31 + 5
