"""Tests for feature engineering: target direction, leakage guard, shape."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.engineering import FEATURE_COLUMNS, build_features


def _synthetic_candles(n: int = 300, n_tickers: int = 2, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    frames = []
    for t, sec in enumerate(["AAA", "BBB"][:n_tickers]):
        base = 100.0 + t * 50.0
        rets = rng.normal(0, 0.02, size=n)
        close = base * np.exp(np.cumsum(rets))
        high = close * (1 + np.abs(rng.normal(0, 0.005, size=n)))
        low = close * (1 - np.abs(rng.normal(0, 0.005, size=n)))
        open_ = close * (1 + rng.normal(0, 0.002, size=n))
        vol = rng.integers(1_000, 100_000, size=n)
        frames.append(
            pd.DataFrame(
                {"secid": sec, "trade_date": dates, "open": open_, "high": high, "low": low,
                 "close": close, "volume": vol}
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_target_uses_future_return() -> None:
    """If close doubles from day t to t+1, target at row t must equal |ln 2|."""
    dates = pd.date_range("2020-01-01", periods=5, freq="B")
    df = pd.DataFrame({
        "secid": "X", "trade_date": dates,
        "open": [1, 1, 1, 1, 1], "high": [1, 1, 1, 1, 1],
        "low":  [1, 1, 1, 1, 1], "close":[1, 2, 4, 8, 16], "volume": [10]*5,
    })
    feat = build_features(df)
    # log_return at t uses close(t)/close(t-1); target at t = |log_return(t+1)|.
    # All returns here are ln(2). Every target value that survives NaN filtering must be ≈ ln(2).
    np.testing.assert_allclose(feat["target"], np.log(2.0), atol=1e-9)


def test_no_leakage_future_changes_dont_affect_past_features() -> None:
    """If we perturb candles after index t, features at t must not change."""
    base = _synthetic_candles()
    feat_base = build_features(base).sort_values(["secid", "trade_date"]).reset_index(drop=True)

    perturbed = base.copy()
    # Pick a ticker and mangle the last 20% of rows.
    cutoff_q = perturbed["trade_date"].quantile(0.8)
    mask = (perturbed["secid"] == "AAA") & (perturbed["trade_date"] >= cutoff_q)
    perturbed.loc[mask, "close"] *= 3.0
    perturbed.loc[mask, "high"] *= 3.0
    perturbed.loc[mask, "low"] *= 3.0
    perturbed.loc[mask, "volume"] = 999_999
    feat_pert = (
        build_features(perturbed).sort_values(["secid", "trade_date"]).reset_index(drop=True)
    )

    # Rows before the perturbation window for ticker AAA must be identical.
    # target at t uses log_return(t+1), so target can change one step before the cutoff.
    cutoff = base.loc[mask, "trade_date"].min()
    safe_cutoff = cutoff - pd.Timedelta(days=3)
    left = feat_base[(feat_base["secid"] == "AAA") & (feat_base["trade_date"] < safe_cutoff)]
    right = feat_pert[(feat_pert["secid"] == "AAA") & (feat_pert["trade_date"] < safe_cutoff)]
    pd.testing.assert_frame_equal(
        left.reset_index(drop=True),
        right.reset_index(drop=True),
    )


def test_feature_columns_all_present() -> None:
    df = _synthetic_candles()
    feat = build_features(df)
    assert set(FEATURE_COLUMNS).issubset(feat.columns)
    assert "target" in feat.columns
    assert not feat[FEATURE_COLUMNS].isna().any().any()
    assert not feat["target"].isna().any()
