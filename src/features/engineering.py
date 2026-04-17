"""Per-ticker feature engineering for volatility forecasting.

All rolling/lag features use only information available up to day t.
Target = |log_return(t+1)| — strictly future, computed via shift(-1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Raw OHLCV + secid columns expected on input
REQUIRED_COLS = {"secid", "trade_date", "open", "high", "low", "close", "volume"}

CATEGORICAL_FEATURES: list[str] = ["secid", "day_of_week", "month"]


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window, min_periods=window).mean()
    avg_loss = loss.rolling(window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def _bollinger_width(close: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    ma = close.rolling(window, min_periods=window).mean()
    sd = close.rolling(window, min_periods=window).std()
    upper = ma + num_std * sd
    lower = ma - num_std * sd
    return (upper - lower) / ma


def _build_one(df: pd.DataFrame) -> pd.DataFrame:
    """Build features for a single ticker's time series (sorted by trade_date)."""
    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    log_return = np.log(close / close.shift(1))
    df["log_return"] = log_return

    # Target: |log_return(t+1)| — uses shift(-1) (looks one day into the future).
    df["target"] = log_return.shift(-1).abs()

    # Lag returns (momentum) — all shift(+k), no leakage.
    for k in (1, 2, 3, 5, 10):
        df[f"log_return_lag_{k}"] = log_return.shift(k)

    # Realized volatility over rolling windows of past log-returns (up to t).
    for w in (5, 10, 21):
        df[f"rv_{w}"] = log_return.rolling(w, min_periods=w).std()

    # Technical indicators (past only).
    df["rsi_14"] = _rsi(close, 14)
    df["bollinger_width_20"] = _bollinger_width(close, 20)
    df["atr_14"] = _atr(high, low, close, 14)

    # Volume features.
    vol_ma_20 = volume.rolling(20, min_periods=20).mean()
    df["volume_ratio_5"] = volume / vol_ma_20.replace(0.0, np.nan)
    df["log_volume"] = np.log(volume.replace(0.0, np.nan))

    # Calendar features.
    trade_date = pd.to_datetime(df["trade_date"])
    df["day_of_week"] = trade_date.dt.dayofweek.astype("int16")
    df["month"] = trade_date.dt.month.astype("int16")
    df["is_month_end"] = trade_date.dt.is_month_end.astype("int8")

    return df


FEATURE_COLUMNS: list[str] = [
    "log_return_lag_1", "log_return_lag_2", "log_return_lag_3",
    "log_return_lag_5", "log_return_lag_10",
    "rv_5", "rv_10", "rv_21",
    "rsi_14", "bollinger_width_20", "atr_14",
    "volume_ratio_5", "log_volume",
    "day_of_week", "month", "is_month_end",
    "secid",
]


def build_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Build full feature matrix across all tickers.

    Returns a DataFrame with `trade_date`, `secid`, feature columns, `log_return`, `target`.
    Rows with NaN in target or any feature are dropped, so the output is model-ready.
    """
    missing = REQUIRED_COLS - set(candles.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    parts: list[pd.DataFrame] = []
    for secid, grp in candles.groupby("secid", sort=False):
        parts.append(_build_one(grp))
    feat = pd.concat(parts, ignore_index=True)

    feat["secid"] = feat["secid"].astype("category")

    keep = ["trade_date", "log_return", "target", *FEATURE_COLUMNS]
    feat = feat[keep]
    feat = feat.dropna(subset=["target", *FEATURE_COLUMNS]).reset_index(drop=True)
    return feat
